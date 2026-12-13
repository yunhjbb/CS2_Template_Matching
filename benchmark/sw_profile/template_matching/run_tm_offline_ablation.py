"""Measure matched fused CUDA variants using dense, window CSR, or shared events."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
from statistics import median
from time import perf_counter_ns

import cupy as cp
import numpy as np

from run_tm_cublas_baseline import normalize, pack_csr_windows
from run_tm_fusion import (
    SOURCE,
    TEMPLATE_TILE,
    THREADS,
    compact_scan,
    load_kernels,
    prepare_gpu_buffers,
    submit_template_stats,
    transposed_weights,
)


VARIANTS = {
    "fusion_dense": "fused_scores_tiled_dense",
    "fusion_window_csr": "fused_scores_tiled_csr",
    "fusion_shared_events": "fused_scores_tiled_original_layout",
    "fusion_shared_events_transposed": "fused_scores_tiled",
}
FIELDS = ("input_to_scores_ms", "event_preparation_ms", "score_kernel_ms")
ZERO_KERNELS = ("dense_v1_dot_only", "dense_window_stats")
ZERO_VARIANTS = ("neurolobe_gpu", "zero_dense_v1")


def measure(kernels, binned, weights, cache, variant):
    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    start_prep, end_prep, start_score, end_score = (cp.cuda.Event() for _ in range(4))
    w, sums, variance = cache
    start = perf_counter_ns()
    x = cp.asarray(binned)
    start_prep.record()
    dense = variant in ("fusion_dense", "fusion_dense_v1")
    original_v1 = variant == "fusion_dense_v1"
    if dense:
        values = columns = offsets = x
    elif variant == "fusion_window_csr":
        values, columns, offsets = pack_csr_windows(kernels, x, width, cp.int32)
    else:
        values = x
        columns, offsets = compact_scan(kernels, x)
    end_prep.record()
    dots = cp.empty((templates, windows), dtype=cp.int32)
    scores = cp.empty((templates, windows), dtype=cp.float32)
    blocks = (windows, templates if original_v1 else (templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE)
    start_score.record()
    kernel = "fused_scores" if original_v1 else VARIANTS[variant]
    kernels[kernel](blocks, (THREADS,),
        (values, w, columns, offsets, sums, variance, np.int32(neurons), np.int32(width),
         np.int32(windows), np.int32(0 if original_v1 else templates), dots, scores))
    end_score.record()
    result = scores.get()
    total = (perf_counter_ns() - start) / 1e6
    return dots.get(), result, {
        "input_to_scores_ms": total,
        "event_preparation_ms": 0.0 if dense else cp.cuda.get_elapsed_time(start_prep, end_prep),
        "score_kernel_ms": cp.cuda.get_elapsed_time(start_score, end_score),
    }


def measure_zero(kernels, binned, weights, cache, tiled=False):
    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    w, template_sums, template_variance = cache
    start_compute, end_compute = cp.cuda.Event(), cp.cuda.Event()
    start = perf_counter_ns()
    x = cp.asarray(binned)
    dots = cp.empty((templates, windows), dtype=cp.int32)
    # Preserve V1's work distribution, including per-template copies of window statistics.
    sums = cp.empty((windows,) if tiled else dots.shape, dtype=cp.int64)
    squares = cp.empty_like(sums)
    blocks = (windows, templates)
    start_compute.record()
    if tiled:
        tiles = (templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE
        kernels["dense_tiled_dot_only"]((windows, tiles), (THREADS,),
            (x, w, np.int32(neurons), np.int32(width), np.int32(windows), np.int32(templates), dots))
        kernels["dense_tiled_window_stats"]((windows,), (THREADS,),
            (x, np.int32(neurons), np.int32(width), sums, squares))
    else:
        kernels["dense_v1_dot_only"](blocks, (THREADS,),
            (x, w, np.int32(neurons), np.int32(width), np.int32(windows), dots))
        kernels["dense_window_stats"](blocks, (THREADS,), (x, np.int32(neurons), np.int32(width), sums, squares))
    scores = normalize(dots, sums, squares, template_sums[:, None], template_variance[:, None],
                       np.int32(neurons * width))
    end_compute.record()
    result = scores.get()
    total = (perf_counter_ns() - start) / 1e6
    return dots.get(), result, {
        "input_to_scores_ms": total,
        "event_preparation_ms": 0.0,
        "score_kernel_ms": cp.cuda.get_elapsed_time(start_compute, end_compute),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["bin5_original"])
    parser.add_argument("--warmups", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=12)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--include-zero", action="store_true",
                            help="Include a split tiled dense control in the offline ablation")
    comparison.add_argument("--zero-vs-naive", action="store_true",
                            help="Compare only fully split CUDA and NeuroLobe GPU")
    comparison.add_argument("--zero-vs-fused", action="store_true",
                            help="Compare fully split and fused CUDA with the original Dense V1 layout")
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmups and repeats must be positive")

    if args.zero_vs_naive:
        from run_tm_offline_three_way import public_gpu_cached, public_gpu_template_cache
        names = ZERO_KERNELS
        variants = ZERO_VARIANTS
    elif args.zero_vs_fused:
        names = (*ZERO_KERNELS, "fused_scores")
        variants = ("zero_dense_v1", "fusion_dense_v1")
    else:
        names = tuple(VARIANTS.values())
        variants = tuple(VARIANTS)
        if args.include_zero:
            names += ("dense_tiled_dot_only", "dense_tiled_window_stats")
            variants = ("zero_tiled_dense", *variants)
    kernels = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events", *names))
    gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "node": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": gpu.decode() if isinstance(gpu, bytes) else gpu, "cupy": cp.__version__,
        "warmups": args.warmups, "repeats": args.repeats, "variants": variants, "block_threads": THREADS,
        "templates_per_block": 1 if variants[0] in ZERO_VARIANTS else TEMPLATE_TILE,
        "timing": "prepared binned host input to host scores; cached template weights and statistics",
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (Path(__file__), SOURCE / "tm_fused_scores.cu", SOURCE / "run_tm_fusion.py",
                     SOURCE / "run_tm_cublas_baseline.py")},
        "cases": {},
    }
    if args.zero_vs_naive:
        for name in ("run_tm_offline_three_way.py", "gpu/TemplateMatching_gpu.py"):
            metadata["sources"][name] = hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
    with ((args.output / "timings.csv").open("w", newline="") as timing,
          (args.output / "summary.csv").open("w", newline="") as summary):
        raw = csv.DictWriter(timing, fieldnames=("case", "variant", "repeat", *FIELDS))
        report = csv.DictWriter(summary, fieldnames=("case", "variant", "repeats",
                               *(f"median_{key}" for key in FIELDS), "scores", "max_abs_score_error"))
        raw.writeheader()
        report.writeheader()
        for case in args.cases:
            fixture = args.prepared / f"{case}.npz"
            with np.load(fixture) as archive:
                binned, weights, want_dots, want_scores = (archive[k] for k in ("binned", "weights", "dot", "scores"))
            maximum_count = max(int(binned.max()), int(weights.max()))
            if weights[0].size * maximum_count ** 2 > np.iinfo(np.int32).max:
                raise OverflowError(f"{case}: scoring accumulators could exceed int32")

            cache = prepare_gpu_buffers(weights)
            submit_template_stats(kernels, *cache)
            if args.zero_vs_naive:
                public_cache = public_gpu_template_cache(cp, weights)
            elif "fusion_shared_events_transposed" in variants:
                tiled = (transposed_weights(cache[0]), *cache[1:])
            cp.cuda.get_current_stream().synchronize()
            samples = {variant: [] for variant in variants}
            errors = dict.fromkeys(variants, 0.0)
            finite = np.isfinite(want_scores)
            metadata["cases"][case] = hashlib.sha256(fixture.read_bytes()).hexdigest()
            for i in range(args.warmups + args.repeats):
                shift = i % len(variants)
                for variant in variants[shift:] + variants[:shift]:
                    if variant == "neurolobe_gpu":
                        start = perf_counter_ns()
                        scores = public_gpu_cached(cp, binned, public_cache)
                        metrics = {"input_to_scores_ms": (perf_counter_ns() - start) / 1e6,
                                   "event_preparation_ms": 0.0, "score_kernel_ms": float("nan")}
                    else:
                        if variant in ("zero_dense_v1", "zero_tiled_dense"):
                            dots, scores, metrics = measure_zero(
                                kernels, binned, weights, cache, tiled=variant == "zero_tiled_dense")
                        else:
                            weights_cache = tiled if variant == "fusion_shared_events_transposed" else cache
                            dots, scores, metrics = measure(kernels, binned, weights, weights_cache, variant)
                        np.testing.assert_array_equal(dots, want_dots, err_msg=f"{case} {variant}")
                    np.testing.assert_allclose(scores, want_scores, rtol=1e-5, atol=1e-8, equal_nan=True,
                                               err_msg=f"{case} {variant}")
                    if i >= args.warmups:
                        errors[variant] = max(errors[variant], np.max(np.abs(scores[finite] - want_scores[finite]),
                                                                    initial=0.0))
                        samples[variant].append(metrics)
                        raw.writerow(dict(case=case, variant=variant, repeat=i - args.warmups + 1, **metrics))
            for variant, readings in samples.items():
                medians = {f"median_{key}": median(r[key] for r in readings) for key in FIELDS}
                report.writerow(dict(case=case, variant=variant, repeats=len(readings), scores=want_scores.size,
                                     max_abs_score_error=errors[variant], **medians))
                print(f"{case} {variant}: {medians['median_input_to_scores_ms']:.3f} ms "
                      f"({want_scores.size:,} verified scores × {len(readings)})")
            timing.flush()
            summary.flush()
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
