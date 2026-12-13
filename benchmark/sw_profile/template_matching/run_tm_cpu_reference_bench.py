"""Validate and time vectorized CPU TM with packed BLAS and FFT correlation."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy import fft
from threadpoolctl import threadpool_limits


def blas_weights(input_counts, weights, dimension):
    max_product_sum = dimension * int(input_counts.max()) * int(weights.max())
    # All inputs are nonnegative integers, so a sufficiently small dot is exact in FP32.
    dtype = np.float32 if max_product_sum <= 2 ** 24 else np.float64
    return weights.reshape(len(weights), dimension).astype(dtype)


def dot_blas(input_counts, weights, window_count, dimension, threads, cached=None):
    width = weights.shape[1]
    matrix = blas_weights(input_counts, weights, dimension) if cached is None else cached
    windows = np.lib.stride_tricks.sliding_window_view(input_counts, width, axis=0).transpose(0, 2, 1)
    output = np.empty((len(weights), window_count), dtype=np.int32)
    for start in range(0, window_count, 128):
        stop = min(start + 128, window_count)
        packed = np.ascontiguousarray(windows[start:stop], dtype=matrix.dtype).reshape(stop - start, dimension)
        output[:, start:stop] = matrix @ packed.T
    return output


def fft_weights(weights, length, threads):
    return fft.rfft(weights[:, ::-1, :].astype(np.float64), n=length, axis=1, workers=threads)


def dot_fft(input_counts, weights, window_count, dimension, threads, cached=None):
    width = weights.shape[1]
    length = fft.next_fast_len(input_counts.shape[0] + width - 1, real=True)
    spectrum = fft.rfft(input_counts.astype(np.float64), n=length, axis=0, workers=threads)
    template = fft_weights(weights, length, threads) if cached is None else cached
    combined = np.einsum("fn,kfn->kf", spectrum, template)
    correlation = fft.irfft(combined, n=length, axis=1, workers=threads)
    # The exact result is integer; validate this rounded FFT result independently.
    return np.rint(correlation[:, width - 1:width - 1 + window_count]).astype(np.int32)


def window_moments(input_counts, width):
    values = input_counts.sum(axis=1, dtype=np.int64)
    squares = np.square(input_counts, dtype=np.int64).sum(axis=1, dtype=np.int64)
    moments = np.empty((2, len(values) + 1), dtype=np.int64)
    moments[:, 0] = 0
    np.cumsum((values, squares), axis=1, out=moments[:, 1:])
    return moments[:, width:] - moments[:, :-width]


def template_moments(weights, dimension):
    totals = weights.sum(axis=(1, 2), dtype=np.int64)
    squares = np.square(weights, dtype=np.int64).sum(axis=(1, 2), dtype=np.int64)
    return totals, dimension * squares - totals ** 2


def measure(method, input_counts, weights, threads, cached=None):
    width = weights.shape[1]
    window_count = len(input_counts) - width + 1
    dimension = width * input_counts.shape[1]
    start = perf_counter()
    dot = method(input_counts, weights, window_count, dimension, threads, cached[0] if cached is not None else None)
    after_dot = perf_counter()
    s2, s3 = window_moments(input_counts, width)
    t, template_variance = template_moments(weights, dimension) if cached is None else cached[1:]
    input_variance = dimension * s3 - s2 ** 2
    denominator = template_variance[:, None].astype(np.float64) * input_variance
    numerator = dimension * dot.astype(np.float64) - t[:, None] * s2
    scores = np.full(dot.shape, np.nan, dtype=np.float32)
    np.divide(numerator ** 2, denominator, where=denominator > 0, out=scores)
    return dot, scores, (after_dot - start) * 1000, (perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmups and repeats must be positive")
    available = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), len(os.sched_getaffinity(0)))
    methods = {"blas": dot_blas, "fft": dot_fft}
    configurations = [(name, threads) for threads in (1, 2, 4) if threads <= available for name in methods]
    print(f"CPU candidates: {configurations}")
    cases = json.loads((args.prepared / "cases.json").read_text())

    with open("timings.csv", "w", newline="") as raw, open("summary.csv", "w", newline="") as summary:
        fields = ("case", "bin_ms", "retention_pct", "seed", "windows", "method", "threads")
        raw_csv = csv.DictWriter(raw, fieldnames=(*fields, "repeat", "dot_ms", "input_to_scores_ms"))
        summary_csv = csv.DictWriter(summary, fieldnames=(*fields, "median_dot_ms", "median_input_to_scores_ms"))
        raw_csv.writeheader()
        summary_csv.writeheader()
        for case in cases:
            with np.load(args.prepared / f"{case['case']}.npz") as archive:
                binned, weights, expected_dot, expected = (archive[k] for k in ("binned", "weights", "dot", "scores"))
            results = {}
            for name, threads in configurations:
                label = {k: case[k] for k in fields[:5]}
                label.update(method=name, threads=threads)
                samples = []
                with threadpool_limits(limits=threads, user_api="blas"):
                    for iteration in range(args.warmups + args.repeats):
                        dot, scores, dot_ms, total_ms = measure(methods[name], binned, weights, threads)
                        np.testing.assert_array_equal(dot, expected_dot, err_msg=str(label))
                        np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-8, equal_nan=True, err_msg=str(label))
                        if iteration >= args.warmups:
                            samples.append((dot_ms, total_ms))
                            raw_csv.writerow({**label, "repeat": iteration - args.warmups + 1,
                                              "dot_ms": dot_ms, "input_to_scores_ms": total_ms})
                dot_median, total_median = (median(item) for item in zip(*samples))
                summary_csv.writerow({**label, "median_dot_ms": dot_median,
                                      "median_input_to_scores_ms": total_median})
                results[(name, threads)] = total_median
            raw.flush()
            summary.flush()
            fastest = min(results, key=results.get)
            print(f"Validated {case['case']}: {fastest[0]} with {fastest[1]} threads, {results[fastest]:.3f} ms")


if __name__ == "__main__":
    main()
