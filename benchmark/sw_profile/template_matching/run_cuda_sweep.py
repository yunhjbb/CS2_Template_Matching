"""Compare dense and active-input CUDA TM on batched windows from Area2_Bump."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import cupy as cp
import numpy as np


SOURCE = Path(__file__).resolve().parent
DATA = SOURCE.parents[1] / "generate_workload" / "spike_generator" / "spiking_data"
TEMPLATE_SAMPLES = 5000
THREADS = 128  # Must match block_size in tm_window_scores.cu.
VARIANTS = ("dense", "sparse")
METRICS = ("common_gpu_ms", "compaction_gpu_ms", "score_kernel_ms", "input_to_scores_ms")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neurons", nargs="+", type=int, choices=(16, 32, 65), default=[16, 32, 65])
    parser.add_argument("--bin-widths", nargs="+", type=int, choices=(5, 25, 250), default=[5, 25, 250],
                        help="TM bin widths in milliseconds")
    parser.add_argument("--retention", nargs="+", type=float, choices=(100, 50, 25, 12.5),
                        default=[100, 50, 25, 12.5], help="Percent of original spikes to retain")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1 or args.seed < 0:
        parser.error("warmups and repeats must be positive and seed must be non-negative")
    return args


def load_workload(recording="max"):
    with np.load(DATA / f"spikes_BUMP_{recording}.npz") as archive:
        spikes = archive["input"]
    if spikes.shape != (10000, 65) or not np.isin(spikes, (0, 1)).all():
        raise ValueError(f"Expected binary 10,000-sample, 65-neuron input for BUMP_{recording}")
    with np.load(DATA / "templates_BUMP.npz", allow_pickle=True) as archive:
        # Repository loaders use the dictionary's insertion order and first 5 seconds.
        templates = np.stack([value[:TEMPLATE_SAMPLES] for value in archive["template"].item().values()])
    if (templates.shape != (16, TEMPLATE_SAMPLES, 65) or not np.isfinite(templates).all()
            or np.any(templates < 0) or not np.equal(templates, np.floor(templates)).all()):
        raise ValueError("Expected 16 nonnegative integer-valued templates with 65 neurons")
    return spikes, templates.astype(np.int32)


def bin_inputs(spikes, templates, random_ranks, neuron_ids, bin_width, retention):
    retained = np.where(random_ranks[:, neuron_ids] < retention / 100, spikes[:, neuron_ids], 0)
    neurons = len(neuron_ids)
    binned = retained.reshape(-1, bin_width, neurons).sum(axis=1, dtype=np.int32)
    weights = templates[:, :, neuron_ids].reshape(len(templates), -1, bin_width, neurons)
    weights = weights.sum(axis=2, dtype=np.int32)
    return np.ascontiguousarray(binned), np.ascontiguousarray(weights)


def reference(binned, weights):
    """Direct CPU dot products and FP64 Pearson statistics, with bounded scratch space."""
    templates, width, neurons = weights.shape
    windows = np.lib.stride_tricks.sliding_window_view(binned, width, axis=0)
    windows = windows.transpose(0, 2, 1)  # [window, relative time, neuron]
    dimension = width * neurons
    matrix = weights.reshape(templates, dimension).astype(np.float64)
    template_sum = matrix.sum(axis=1)
    template_var = dimension * np.square(matrix).sum(axis=1) - template_sum ** 2

    products = np.empty((templates, len(windows)), dtype=np.int32)
    scores = np.full(products.shape, np.nan, dtype=np.float64)
    for start in range(0, len(windows), 32):
        stop = min(start + 32, len(windows))
        chunk = windows[start:stop].reshape(stop - start, dimension).astype(np.float64)
        dot = matrix @ chunk.T
        sums = chunk.sum(axis=1)
        variance = dimension * np.square(chunk).sum(axis=1) - sums ** 2
        numerator = dimension * dot - template_sum[:, None] * sums
        denominator = template_var[:, None] * variance
        products[:, start:stop] = dot.astype(np.int32)
        np.divide(numerator ** 2, denominator, out=scores[:, start:stop], where=denominator > 0)
    return products, scores


def window_sum(values, width):
    prefix = cp.empty(values.size + 1, dtype=cp.int64)
    prefix[0] = 0
    cp.cumsum(values, dtype=cp.int64, out=prefix[1:])
    return prefix[width:] - prefix[:-width]


def measure(kernel, variant, binned, weights, batch_windows=None):
    common_start, common_end, compact_end, score_start, score_end = (cp.cuda.Event() for _ in range(5))
    templates, width, neurons = weights.shape
    dimension = width * neurons
    windows = binned.shape[0] - width + 1
    host_start = perf_counter()
    x = cp.asarray(binned)
    w = cp.asarray(weights)

    common_start.record()
    s2 = window_sum(x.sum(axis=1, dtype=cp.int64), width)
    s3 = window_sum((x * x).sum(axis=1, dtype=cp.int64), width)
    t_sum = w.sum(axis=(1, 2), dtype=cp.int64)
    t_variance = dimension * (w * w).sum(axis=(1, 2), dtype=cp.int64) - t_sum ** 2
    common_end.record()

    if variant == "sparse":
        events = cp.flatnonzero(x).astype(cp.int32)
        boundaries = cp.arange(x.shape[0] + 1, dtype=cp.int32) * neurons
        offsets = cp.searchsorted(events, boundaries, side="left").astype(cp.int32)
    else:
        # Dense specialization does not read the event arguments.
        events = offsets = x
    compact_end.record()

    dot = cp.empty((templates, windows), dtype=cp.int32)
    scores = cp.empty((templates, windows), dtype=cp.float32)
    batch_windows = windows if batch_windows is None else min(batch_windows, windows)
    kernel_inputs = (x, w, events, offsets, s2, s3, t_sum, t_variance,
                     np.int32(neurons), np.int32(width), np.int32(windows))
    score_start.record()
    for offset in range(0, windows, batch_windows):
        count = min(batch_windows, windows - offset)
        kernel((count, templates), (THREADS,), (*kernel_inputs, np.int32(offset), dot, scores))
    score_end.record()
    host_scores = scores.get()
    wall_ms = (perf_counter() - host_start) * 1000

    timing = {
        "common_gpu_ms": cp.cuda.get_elapsed_time(common_start, common_end),
        "compaction_gpu_ms": cp.cuda.get_elapsed_time(common_end, compact_end) if variant == "sparse" else 0.0,
        "score_kernel_ms": cp.cuda.get_elapsed_time(score_start, score_end),
        "input_to_scores_ms": wall_ms,
    }
    # The debug-only copy used for validation is outside the timing boundary.
    return dot.get(), host_scores, timing


def compare_case(kernels, binned, weights, expected, args, label):
    times = {variant: [] for variant in VARIANTS}
    max_errors = {variant: 0.0 for variant in VARIANTS}
    expected_dot, expected_scores = expected
    finite = np.isfinite(expected_scores)
    for iteration in range(args.warmups + args.repeats):
        # Alternate order to reduce systematic cache/clock bias between variants.
        order = VARIANTS if iteration % 2 == 0 else VARIANTS[::-1]
        for variant in order:
            dot, scores, timing = measure(kernels[variant], variant, binned, weights)
            np.testing.assert_array_equal(dot, expected_dot, err_msg=f"{label} {variant} dot products")
            np.testing.assert_allclose(scores, expected_scores, rtol=1e-5, atol=1e-8, equal_nan=True,
                                       err_msg=f"{label} {variant} scores")
            if iteration >= args.warmups:
                times[variant].append(timing)
                error = np.max(np.abs(scores[finite] - expected_scores[finite]), initial=0.0)
                max_errors[variant] = max(max_errors[variant], float(error))
    return times, max_errors


def main():
    args = arguments()
    print(f"Configuration: {args}")
    print(f"GPU: {cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']}")
    module = cp.RawModule(code=(SOURCE / "tm_window_scores.cu").read_text(), options=("--std=c++17",))
    kernels = {variant: module.get_function(f"{variant}_scores") for variant in VARIANTS}
    spikes, templates = load_workload()
    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(spikes.shape[1])
    ranks = rng.random(spikes.shape)

    fields = ("neurons", "bin_ms", "retention_pct", "actual_retention_pct", "active_bin_pct", "windows")
    summary_fields = (*fields, *(f"{variant}_median_{metric}" for variant in VARIANTS for metric in METRICS),
                      "sparse_kernel_speedup", "sparse_input_to_scores_speedup", "finite_scores", "max_abs_score_error")
    with open("timings.csv", "w", newline="") as raw, open("summary.csv", "w", newline="") as summary:
        raw_writer = csv.DictWriter(raw, fieldnames=(*fields, "variant", "repeat", *METRICS))
        summary_writer = csv.DictWriter(summary, fieldnames=summary_fields)
        raw_writer.writeheader()
        summary_writer.writeheader()
        for neurons, bin_width, retention in product(args.neurons, args.bin_widths, args.retention):
            ids = np.sort(permutation[:neurons])
            binned, weights = bin_inputs(spikes, templates, ranks, ids, bin_width, retention)
            label = f"{neurons} neurons, {bin_width} ms, {retention:g}% retained"
            bound = weights.shape[1] * neurons * int(binned.max()) * int(weights.max())
            if bound > np.iinfo(np.int32).max:
                raise OverflowError(f"{label}: CUDA product sum could exceed int32")
            expected = reference(binned, weights)
            fields_for_case = {
                "neurons": neurons, "bin_ms": bin_width, "retention_pct": retention,
                "actual_retention_pct": 100 * int(binned.sum()) / np.count_nonzero(spikes[:, ids]),
                "active_bin_pct": 100 * np.count_nonzero(binned) / binned.size,
                "windows": expected[1].shape[1],
            }
            times, errors = compare_case(kernels, binned, weights, expected, args, label)
            medians = {f"{variant}_median_{metric}": median(run[metric] for run in times[variant])
                       for variant in VARIANTS for metric in METRICS}
            kernel_speedup = medians["dense_median_score_kernel_ms"] / medians["sparse_median_score_kernel_ms"]
            end_to_end_speedup = medians["dense_median_input_to_scores_ms"] / medians["sparse_median_input_to_scores_ms"]
            summary_writer.writerow({**fields_for_case, **medians, "sparse_kernel_speedup": kernel_speedup,
                                     "sparse_input_to_scores_speedup": end_to_end_speedup,
                                     "finite_scores": np.isfinite(expected[1]).sum(),
                                     "max_abs_score_error": max(errors.values())})
            for variant, runs in times.items():
                for repeat, timing in enumerate(runs, start=1):
                    raw_writer.writerow({**fields_for_case, "variant": variant, "repeat": repeat, **timing})
            raw.flush()
            summary.flush()
            print(f"{label}: {fields_for_case['active_bin_pct']:.2f}% active,"
                  f" sparse speedup {kernel_speedup:.2f}x kernel / {end_to_end_speedup:.2f}x input to scores")


if __name__ == "__main__":
    main()
