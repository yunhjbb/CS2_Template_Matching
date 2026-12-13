"""Check repeatability, CPU thread scaling, and CUDA launch granularity for TM."""

import argparse
from collections import defaultdict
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
VARIANTS = ("dense", "sparse")
CASE_FIELDS = ("case", "bin_ms", "retention_pct", "seed", "active_bin_pct", "windows")
CONFIG_FIELDS = (*CASE_FIELDS, "backend", "cpu_threads", "windows_per_launch", "launches")
METRICS = ("cpu_event_list_ms", "common_gpu_ms", "compaction_gpu_ms", "score_stage_ms", "input_to_scores_ms")
TIMING_FIELDS = (*CONFIG_FIELDS, "repeat", *METRICS)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "cpu", "gpu", "summarize"))
    parser.add_argument("--recording", choices=("max", "mid", "min"), default="max",
                        help="Activity cohort produced by the NeuroLobe spike generator")
    parser.add_argument("--bin-widths", nargs="+", type=int, choices=(5, 25, 250), default=[5, 25, 250])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="Seeds for 25%% retention")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1 or min(args.seeds) < 0:
        parser.error("warmups and repeats must be positive and seeds must be non-negative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.bin_widths)) != len(args.bin_widths):
        parser.error("seeds and bin widths must be unique")
    return args


def prepare(args):
    from run_cuda_sweep import bin_inputs, load_workload, reference

    spikes, templates = load_workload(args.recording)
    neuron_ids = np.arange(spikes.shape[1])
    cases = []
    for seed, retention in [(args.seeds[0], 100), *((seed, 25) for seed in args.seeds)]:
        rng = np.random.default_rng(seed)
        rng.permutation(spikes.shape[1])  # Match the earlier sweep's random stream.
        ranks = rng.random(spikes.shape)
        for width in args.bin_widths:
            case_id = f"bin{width}_original" if retention == 100 else f"bin{width}_keep25_seed{seed}"
            binned, weights = bin_inputs(spikes, templates, ranks, neuron_ids, width, retention)
            dot, scores = reference(binned, weights)
            np.savez(f"{case_id}.npz", binned=binned, weights=weights, dot=dot, scores=scores)
            cases.append({"case": case_id, "bin_ms": width, "retention_pct": retention,
                          "seed": "" if retention == 100 else seed, "windows": scores.shape[1],
                          "active_bin_pct": 100 * np.count_nonzero(binned) / binned.size})
            print(f"Prepared {case_id} ({scores.shape[1]} output windows)")
    Path("cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    Path("input_recording.txt").write_text(f"BUMP_{args.recording}\n")


def cases():
    return json.loads(Path("cases.json").read_text())


def load_case(case):
    with np.load(f"{case['case']}.npz") as dataset:
        return tuple(dataset[key] for key in ("binned", "weights", "dot", "scores"))


def open_csv(stream, fields):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer


def cpu(args):
    sys.path.insert(0, str(Path.cwd() / "cpu_build"))
    run_cpu = runpy.run_path(str(SOURCE / "cpu" / "TemplateMatching.py"))["template_matching_cpu"]
    available = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), len(os.sched_getaffinity(0)))
    candidates = [n for n in (1, 2, 4) if n <= available]
    print(f"CPU OpenMP candidates: {candidates}")
    with open("cpu_timings.csv", "w", newline="") as stream:
        writer = open_csv(stream, TIMING_FIELDS)
        for case in cases():
            binned, weights, _, expected = load_case(case)
            neuron_ids = np.arange(binned.shape[1], dtype=np.uint32)
            template_ids = np.arange(len(weights))
            for iteration in range(args.warmups + args.repeats):
                order = candidates if iteration % 2 == 0 else candidates[::-1]
                for threads in order:
                    start = perf_counter()
                    events = [np.repeat(neuron_ids, counts) for counts in binned]
                    events_ms = (perf_counter() - start) * 1000
                    # The CPU routine expects [template, neuron, bin, sample]. Its inner
                    # loop sees one pre-binned count per template cell here.
                    cpu_weights = np.ascontiguousarray(weights.transpose(0, 2, 1)[..., None], dtype=np.uint32)
                    scores, _, _, _, loop_s = run_cpu(events, cpu_weights, case["bin_ms"], template_ids,
                                                       threads, 0.0, iteration, None)
                    total_ms = (perf_counter() - start) * 1000
                    np.testing.assert_allclose(scores, expected, rtol=5e-5, atol=5e-8, equal_nan=True,
                                               err_msg=f"{case['case']} CPU {threads} threads")
                    if iteration >= args.warmups:
                        writer.writerow({**case, "backend": "cpu", "cpu_threads": threads,
                                         "repeat": iteration - args.warmups + 1, "cpu_event_list_ms": events_ms,
                                         "score_stage_ms": 1000 * loop_s, "input_to_scores_ms": total_ms})
            stream.flush()
            print(f"Validated CPU: {case['case']}")


def gpu(args):
    import cupy as cp
    from run_cuda_sweep import measure

    print(f"GPU: {cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']}")
    module = cp.RawModule(code=(SOURCE / "tm_window_scores.cu").read_text(), options=("--std=c++17",))
    kernels = {variant: module.get_function(f"{variant}_scores") for variant in VARIANTS}
    with open("gpu_timings.csv", "w", newline="") as stream:
        writer = open_csv(stream, TIMING_FIELDS)
        for case in cases():
            binned, weights, expected_dot, expected_scores = load_case(case)
            windows = case["windows"]
            batches = [(str(size), size) for size in (1, 32) if size < windows]
            batches.append(("all", windows))
            configurations = [(variant, label, size) for label, size in batches for variant in VARIANTS]
            for iteration in range(args.warmups + args.repeats):
                order = configurations if iteration % 2 == 0 else configurations[::-1]
                for variant, label, size in order:
                    dot, scores, timing = measure(kernels[variant], variant, binned, weights, batch_windows=size)
                    np.testing.assert_array_equal(dot, expected_dot, err_msg=f"{case['case']} {variant}/{label} dot")
                    np.testing.assert_allclose(scores, expected_scores, rtol=1e-5, atol=1e-8, equal_nan=True,
                                               err_msg=f"{case['case']} {variant}/{label} scores")
                    if iteration >= args.warmups:
                        timing["score_stage_ms"] = timing.pop("score_kernel_ms")
                        writer.writerow({**case, "backend": variant, "windows_per_launch": label,
                                         "launches": (windows + size - 1) // size,
                                         "repeat": iteration - args.warmups + 1, **timing})
            stream.flush()
            print(f"Validated GPU launch sweep: {case['case']}")


def summarize(args):
    records = defaultdict(list)
    for filename in ("cpu_timings.csv", "gpu_timings.csv"):
        with open(filename, newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[field] for field in ("case", "backend", "cpu_threads", "windows_per_launch"))
                records[key].append(row)

    variants_by_case = defaultdict(list)
    with open("variant_summary.csv", "w", newline="") as stream:
        summary_metrics = tuple(f"median_{name}" for name in METRICS)
        writer = open_csv(stream, (*CONFIG_FIELDS, *summary_metrics))
        for samples in records.values():
            if len(samples) != args.repeats:
                raise ValueError(f"Incomplete measurements: {samples[0]['case']} {samples[0]['backend']}")
            row = {name: samples[0][name] for name in CONFIG_FIELDS}
            for name in METRICS:
                row[f"median_{name}"] = median(float(s[name]) for s in samples) if samples[0][name] else ""
            writer.writerow(row)
            variants_by_case[row["case"]].append(row)

    delta_fields = ("fastest_cpu_threads", "cpu_ms", "dense_all_ms", "sparse_all_ms",
                    "sparse_vs_cpu_speedup", "sparse_vs_dense_speedup")
    with open("comparison.csv", "w", newline="") as stream:
        writer = open_csv(stream, (*CASE_FIELDS, *delta_fields))
        for case in cases():
            variants = variants_by_case[case["case"]]
            base = min((r for r in variants if r["backend"] == "cpu"), key=lambda r: r["median_input_to_scores_ms"])
            batched = {r["backend"]: r["median_input_to_scores_ms"] for r in variants if r["windows_per_launch"] == "all"}
            cpu_ms = base["median_input_to_scores_ms"]
            sparse_ms = batched["sparse"]
            writer.writerow({**case, "fastest_cpu_threads": base["cpu_threads"], "cpu_ms": cpu_ms,
                             "dense_all_ms": batched["dense"], "sparse_all_ms": sparse_ms,
                             "sparse_vs_cpu_speedup": cpu_ms / sparse_ms,
                             "sparse_vs_dense_speedup": batched["dense"] / sparse_ms})
            print(f"{case['case']}: CPU {cpu_ms:.3f} ms | dense CUDA {batched['dense']:.3f} ms"
                  f" | sparse CUDA {sparse_ms:.3f} ms, all windows batched")


if __name__ == "__main__":
    settings = arguments()
    {"prepare": prepare, "cpu": cpu, "gpu": gpu, "summarize": summarize}[settings.stage](settings)
