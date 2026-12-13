"""Measure GPU-only ablations of TM statistics fusion and event packing."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np

from run_cuda_sweep import METRICS, SOURCE, THREADS, measure


VARIANTS = ("dense", "sparse", "dense_fused", "sparse_fused", "sparse_fused_scan")
WARP_VARIANTS = ("dense_fused_warp", "sparse_fused_scan_warp")
TILED_VARIANT = "sparse_fused_scan_tiled"
TILED_ORIGINAL_LAYOUT = "sparse_fused_scan_tiled_original_layout"
TEMPLATE_TILE = 16  # Must match template_tile in fused_scores_tiled.
FIELDS = ("case", "bin_ms", "retention_pct", "seed", "active_bin_pct", "windows", "variant")


def prepare_gpu_buffers(weights):
    w = cp.asarray(weights)
    templates = len(w)
    sums = cp.empty(templates, dtype=cp.int64)
    variance = cp.empty_like(sums)
    return w, sums, variance


def submit_template_stats(kernels, w, sums, variance):
    templates, width, neurons = w.shape
    kernels["template_stats"]((templates,), (THREADS,), (w, np.int32(width * neurons), sums, variance))


def transposed_weights(weights):
    return cp.ascontiguousarray(weights.reshape(len(weights), -1).T)


def compact_scan(kernels, x):
    # Keep the count and offsets on device using a fixed-capacity event buffer.
    offsets = cp.cumsum(x.ravel() != 0, dtype=cp.int32)
    events = cp.empty(x.size, dtype=cp.int32)
    kernels["scatter_events"](((x.size + THREADS - 1) // THREADS,), (THREADS,),
                              (x, offsets, np.int32(x.size), events))
    return events, offsets


def measure_fused(kernels, mode, binned, weights, cached=None, kernel="fused_scores"):
    start, stats_end, packed, score_start, score_end = (cp.cuda.Event() for _ in range(5))
    templates, width, neurons = weights.shape
    windows = binned.shape[0] - width + 1
    tiled = kernel.startswith("fused_scores_tiled")
    cpu_start = perf_counter()
    x = cp.asarray(binned)
    w, sums, variance = prepare_gpu_buffers(weights) if cached is None else cached
    start.record()
    if cached is None:
        submit_template_stats(kernels, w, sums, variance)
        if kernel == "fused_scores_tiled":
            w = transposed_weights(w)
    stats_end.record()

    if mode == 0:
        events = offsets = x
    elif mode == 1:
        events = cp.flatnonzero(x).astype(cp.int32)
        boundaries = cp.arange(x.shape[0] + 1, dtype=cp.int32) * neurons
        offsets = cp.searchsorted(events, boundaries, side="left").astype(cp.int32)
    else:
        events, offsets = compact_scan(kernels, x)
    packed.record()

    dot = cp.empty((templates, windows), dtype=cp.int32)
    scores = cp.empty((templates, windows), dtype=cp.float32)
    score_start.record()
    template_blocks = (templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE if tiled else templates
    kernels[kernel]((windows, template_blocks), (THREADS,),
                    (x, w, events, offsets, sums, variance, np.int32(neurons), np.int32(width),
                     np.int32(windows), np.int32(templates if tiled else mode), dot, scores))
    score_end.record()
    result = scores.get()
    wall_ms = (perf_counter() - cpu_start) * 1000
    return dot.get(), result, {
        "common_gpu_ms": cp.cuda.get_elapsed_time(start, stats_end),
        "compaction_gpu_ms": cp.cuda.get_elapsed_time(stats_end, packed) if mode else 0.0,
        "score_kernel_ms": cp.cuda.get_elapsed_time(score_start, score_end),
        "input_to_scores_ms": wall_ms,
    }


def load_kernels(filename, names):
    module = cp.RawModule(code=(SOURCE / filename).read_text(), options=("--std=c++17",))
    return {name: module.get_function(name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", help="Measure only these prepared cases")
    parser.add_argument("--variants", nargs="+", choices=(*VARIANTS, *WARP_VARIANTS, TILED_VARIANT,
                                                          TILED_ORIGINAL_LAYOUT), default=VARIANTS)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmups and repeats must both be positive")
    cases = json.loads((args.prepared / "cases.json").read_text())
    if args.cases:
        names = {case["case"] for case in cases}
        unknown = set(args.cases) - names
        if unknown:
            parser.error("unknown prepared cases: " + ", ".join(sorted(unknown)))
        cases = [case for case in cases if case["case"] in args.cases]
    variants = tuple(dict.fromkeys(args.variants))
    print(f"{args} | GPU {cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']}")
    baseline = load_kernels("tm_window_scores.cu", ("dense_scores", "sparse_scores"))
    fused = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events", "fused_scores",
                                               "fused_scores_warp", "fused_scores_tiled",
                                               "fused_scores_tiled_original_layout"))
    mode = {"dense_fused": 0, "sparse_fused": 1, "sparse_fused_scan": 2,
            "dense_fused_warp": 0, "sparse_fused_scan_warp": 2, TILED_VARIANT: 2, TILED_ORIGINAL_LAYOUT: 2}
    alternate_kernels = {name: "fused_scores_warp" for name in WARP_VARIANTS}
    alternate_kernels[TILED_VARIANT] = "fused_scores_tiled"
    alternate_kernels[TILED_ORIGINAL_LAYOUT] = "fused_scores_tiled_original_layout"

    with open("timings.csv", "w", newline="") as raw, open("summary.csv", "w", newline="") as summary:
        raw_csv = csv.DictWriter(raw, fieldnames=(*FIELDS, "repeat", *METRICS))
        summary_csv = csv.DictWriter(summary, fieldnames=(*FIELDS, *(f"median_{m}" for m in METRICS),
                                                            "finite_scores", "max_abs_score_error"))
        raw_csv.writeheader()
        summary_csv.writeheader()
        for case in cases:
            with np.load(args.prepared / f"{case['case']}.npz") as archive:
                binned, weights, expected_dot, expected = (archive[key] for key in ("binned", "weights", "dot", "scores"))
            max_count = max(int(binned.max()), int(weights.max()))
            if weights[0].size * max_count ** 2 > np.iinfo(np.int32).max:
                raise OverflowError(f"{case['case']}: a fused reduction could exceed int32")
            values = {variant: [] for variant in variants}
            errors = dict.fromkeys(variants, 0.0)
            finite = np.isfinite(expected)
            for iteration in range(args.warmups + args.repeats):
                # Rotate variant order to distribute stream warmup and clock drift.
                order = iteration % len(variants)
                for variant in variants[order:] + variants[:order]:
                    if variant in mode:
                        kernel = alternate_kernels.get(variant, "fused_scores")
                        dot, scores, times = measure_fused(fused, mode[variant], binned, weights, kernel=kernel)
                    else:
                        dot, scores, times = measure(baseline[f"{variant}_scores"], variant, binned, weights)
                    label = f"{case['case']} {variant}"
                    np.testing.assert_array_equal(dot, expected_dot, err_msg=label)
                    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-8, equal_nan=True, err_msg=label)
                    if iteration >= args.warmups:
                        values[variant].append(times)
                        error = np.max(np.abs(scores[finite] - expected[finite]), initial=0.0)
                        errors[variant] = max(errors[variant], float(error))
                        raw_csv.writerow({**case, "variant": variant,
                                          "repeat": iteration - args.warmups + 1, **times})

            medians = {}
            for variant, runs in values.items():
                stats = {f"median_{name}": median(r[name] for r in runs) for name in METRICS}
                medians[variant] = stats["median_input_to_scores_ms"]
                summary_csv.writerow({**case, "variant": variant, **stats, "finite_scores": int(finite.sum()),
                                      "max_abs_score_error": errors[variant]})
            raw.flush()
            summary.flush()
            print(f"Validated {case['case']}: " + ", ".join(f"{k} {v:.3f} ms" for k, v in medians.items()))


if __name__ == "__main__":
    main()
