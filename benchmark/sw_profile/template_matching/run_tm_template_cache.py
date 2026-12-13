"""Measure offline TM when template preparation is reused for successive inputs."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def load_cases(prepared, width):
    cases = {}
    for tag in ("original", "keep25_seed0"):
        with np.load(prepared / f"bin{width}_{tag}.npz") as source:
            cases[tag] = tuple(source[key] for key in ("binned", "weights", "dot", "scores"))
    np.testing.assert_array_equal(cases["original"][1], cases["keep25_seed0"][1])
    return cases


def cpu_backend(width, binned, weights):
    from scipy import fft
    from threadpoolctl import threadpool_limits
    from run_tm_cpu_reference_bench import blas_weights, dot_blas, dot_fft, fft_weights, measure, template_moments

    cpu_count = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), len(os.sched_getaffinity(0)))
    threads = min(2 if width == 25 else 4, cpu_count)
    dimension = weights[0].size
    method = dot_fft if width == 5 else dot_blas
    with threadpool_limits(limits=threads, user_api="blas"):
        measure(method, binned, weights, threads)  # Initialize FFT and BLAS worker pools.
        start = perf_counter()
        if width == 5:
            fft_length = fft.next_fast_len(len(binned) + weights.shape[1] - 1, real=True)
            packed = fft_weights(weights, fft_length, threads)
        else:
            packed = blas_weights(binned, weights, dimension)
        cache = (packed, *template_moments(weights, dimension))
        setup_ms = (perf_counter() - start) * 1000

    def run(counts, cached):
        with threadpool_limits(limits=threads, user_api="blas"):
            dots, scores, _, total_ms = measure(method, counts, weights, threads, cache if cached else None)
        return dots, scores, total_ms

    return f"{method.__name__}_{threads}", setup_ms, run


def gpu_backend(width, binned, weights):
    import cupy as cp
    from run_tm_fusion import load_kernels, measure_fused, prepare_gpu_buffers, submit_template_stats

    kernels = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events", "fused_scores"))
    mode = 2 if width == 5 else 0
    measure_fused(kernels, mode, binned, weights)  # Compile before timing template setup.
    start = perf_counter()
    cache = prepare_gpu_buffers(weights)
    submit_template_stats(kernels, *cache)
    cp.cuda.get_current_stream().synchronize()
    setup_ms = (perf_counter() - start) * 1000

    def run(counts, cached):
        dots, scores, timing = measure_fused(kernels, mode, counts, weights, cache if cached else None)
        return dots, scores, timing["input_to_scores_ms"]

    return "sparse_fused_scan" if mode else "dense_fused", setup_ms, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "gpu"))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--bin-widths", nargs="+", type=int, choices=(5, 25, 250), default=(5, 25, 250))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    config = cpu_backend if args.backend == "cpu" else gpu_backend
    fields = ("bin_ms", "case", "backend", "variant", "cached_template")
    with open(f"{args.backend}_timings.csv", "w", newline="") as raw, open(f"{args.backend}_summary.csv", "w", newline="") as summary:
        timing_writer = csv.DictWriter(raw, fieldnames=(*fields, "repeat", "input_to_scores_ms"))
        summary_writer = csv.DictWriter(summary, fieldnames=(*fields, "one_time_setup_ms", "median_input_to_scores_ms"))
        timing_writer.writeheader()
        summary_writer.writeheader()
        for width in args.bin_widths:
            cases = load_cases(args.prepared, width)
            binned, weights, _, _ = cases["original"]
            variant, setup_ms, run = config(width, binned, weights)
            results = {(tag, cached): [] for tag in cases for cached in (False, True)}
            data = list(cases.items())
            for iteration in range(args.repeats + 1):
                for tag, (counts, _, expected_dot, expected_scores) in data:
                    modes = (False, True) if iteration % 2 == 0 else (True, False)
                    for cached in modes:
                        dot, scores, elapsed = run(counts, cached)
                        np.testing.assert_array_equal(dot, expected_dot)
                        np.testing.assert_allclose(scores, expected_scores, rtol=1e-5, atol=1e-8, equal_nan=True)
                        if iteration > 0:
                            results[tag, cached].append(elapsed)
                            timing_writer.writerow(dict(bin_ms=width, case=tag, backend=args.backend, variant=variant,
                                                        cached_template=cached, repeat=iteration, input_to_scores_ms=elapsed))
            for (tag, cached), timings in results.items():
                time_ms = median(timings)
                summary_writer.writerow(dict(bin_ms=width, case=tag, backend=args.backend, variant=variant,
                                             cached_template=cached, one_time_setup_ms=setup_ms if cached else 0,
                                             median_input_to_scores_ms=time_ms))
                print(f"{args.backend} {width} ms {tag} cached={cached}: {time_ms:.3f} ms")
            raw.flush()
            summary.flush()


if __name__ == "__main__":
    main()
