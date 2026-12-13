"""Run the checked-in CPU and dense CuPy TM functions on identical inputs."""

import argparse
import csv
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from time import perf_counter

import numpy as np


SOURCE = Path(__file__).resolve().parent
DATA = SOURCE.parents[1] / "generate_workload" / "spike_generator" / "spiking_data"
BIN_MS = 5  # Source data is sampled at 1 kHz.
TEMPLATE_SAMPLES = 5000
RETENTION = (100, 50, 25)


def case_name(retention):
    return f"retained_{retention:03d}"


def prepare():
    with np.load(DATA / "spikes_BUMP_max.npz") as archive:
        spikes = archive["input"]
    if spikes.shape != (10000, 65) or not np.isin(spikes, (0, 1)).all():
        raise ValueError("Expected the original binary 10,000-sample, 65-neuron BUMP_max input")

    # One mask makes the retained spike sets nested across the three cases.
    ranks = np.random.default_rng(0).random(spikes.shape)
    spike_count = np.count_nonzero(spikes)
    for retention in RETENTION:
        case = Path(case_name(retention))
        case.mkdir()
        retained = (spikes * (ranks < retention / 100)).astype(np.int32)
        np.save(case / "new_total_spike_mat.npy", np.ascontiguousarray(retained.T))

        counts = retained.reshape(-1, BIN_MS, spikes.shape[1]).sum(axis=1)
        active = np.count_nonzero(counts, axis=1)
        metadata = {
            "target_retention_pct": retention,
            "actual_retention_pct": 100 * np.count_nonzero(retained) / spike_count,
            "active_bin_pct": 100 * float(active.sum() / counts.size),
            "active_neurons_per_bin": float(active.mean()),
        }
        (case / "input.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"{case}: {metadata['active_bin_pct']:.2f}% active neuron-bin pairs")


def measure(backend, repeats, profile=False):
    root = Path.cwd()
    if backend == "cpu":
        sys.path.insert(0, str(root / "cpu_build"))
        module = runpy.run_path(str(SOURCE / "cpu" / "TemplateMatching.py"))
    else:
        module = runpy.run_path(str(SOURCE / "gpu" / "TemplateMatching_gpu.py"))
    dtype = np.uint32 if backend == "cpu" else np.int32
    templates, _ = module["load_templates"](DATA / "templates_BUMP.npz", TEMPLATE_SAMPLES)
    templates = np.asarray(templates, dtype=dtype)
    template_ids = np.arange(len(templates))
    templates = templates.reshape(len(templates), 65, -1, BIN_MS)

    for retention in (100,) if profile else RETENTION:
        case = root / case_name(retention)
        os.chdir(case)
        spikes = np.load("new_total_spike_mat.npy", mmap_mode="r")
        bin_count = spikes.shape[1] // BIN_MS
        times = []
        warmups = 0 if profile else 1
        print(f"\n{backend.upper()} {retention}% retained ({warmups} warmup, {repeats} measured)")
        for iteration in range(warmups + repeats):
            start = perf_counter()
            event_list_s = None
            if backend == "cpu":
                # Sample-major construction matches the CPU benchmark's ID-list order.
                sample_bins = spikes.T.reshape(bin_count, BIN_MS, spikes.shape[0])
                events = [np.nonzero(samples)[1].astype(np.uint32) for samples in sample_bins]
                event_list_s = perf_counter() - start
                scores, _, _, _, elapsed = module["template_matching_cpu"](
                    events, templates, BIN_MS, template_ids, 1, 0.0, iteration, None
                )
            else:
                scores, _, _, _, elapsed = module["template_matching_gpu_realtime"](
                    templates, BIN_MS, template_ids, False, 1, spikes.shape[1], bin_count
                )
            workload_s = perf_counter() - start
            if iteration >= warmups:
                times.append({"loop_s": elapsed, "prepared_input_to_scores_s": workload_s,
                              "cpu_event_list_s": event_list_s})
                print(f"Measured run {len(times)}: {elapsed:.6f} s loop, {workload_s:.6f} s to scores")

        if not profile:
            expected_shape = (len(templates), bin_count - TEMPLATE_SAMPLES // BIN_MS + 1)
            if scores.shape != expected_shape:
                raise ValueError(f"{case.name}: {backend} score shape {scores.shape} != {expected_shape}")
            np.save(f"{backend}_scores.npy", scores)
            Path(f"{backend}_seconds.json").write_text(json.dumps(times) + "\n")
        del spikes
        os.chdir(root)


def summarize():
    summary_rows = []
    timing_rows = []
    for retention in RETENTION:
        case = Path(case_name(retention))
        metadata = json.loads((case / "input.json").read_text())
        cpu = np.load(case / "cpu_scores.npy")
        gpu = np.load(case / "gpu_scores.npy")
        np.testing.assert_allclose(cpu, gpu, atol=1e-8, rtol=1e-5, equal_nan=True,
                                   err_msg=f"CPU/GPU mismatch for {retention}% retention")
        finite = np.isfinite(cpu)
        max_error = float(np.max(np.abs(cpu[finite] - gpu[finite])))

        medians = {}
        for backend in ("cpu", "gpu"):
            times = json.loads((case / f"{backend}_seconds.json").read_text())
            for metric in ("loop_s", "prepared_input_to_scores_s"):
                medians[f"{backend}_median_{metric}"] = median(t[metric] for t in times)
            if backend == "cpu":
                medians["cpu_median_event_list_s"] = median(t["cpu_event_list_s"] for t in times)
            timing_rows.extend({"target_retention_pct": retention, "backend": backend,
                                "repeat": repeat, **timing}
                               for repeat, timing in enumerate(times, start=1))

        summary_rows.append({**metadata, **medians,
                             "gpu_over_cpu_loop_time": medians["gpu_median_loop_s"] / medians["cpu_median_loop_s"],
                             "score_count": int(finite.sum()), "max_abs_score_error": max_error})

    for filename, rows in (("summary.csv", summary_rows), ("timings.csv", timing_rows)):
        with open(filename, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print("\nRetention   Active bins   CPU median   GPU median   Finite scores matched")
    for row in summary_rows:
        print(f"{row['target_retention_pct']:>8}% {row['active_bin_pct']:>12.2f}%"
              f" {row['cpu_median_loop_s']:>10.4f} s {row['gpu_median_loop_s']:>10.4f} s"
              f" {row['score_count']:>21,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "cpu", "gpu", "summarize", "profile"))
    parser.add_argument("repeats", nargs="?", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "summarize":
        summarize()
    elif args.stage == "profile":
        measure("gpu", repeats=1, profile=True)
    else:
        measure(args.stage, args.repeats)


if __name__ == "__main__":
    main()
