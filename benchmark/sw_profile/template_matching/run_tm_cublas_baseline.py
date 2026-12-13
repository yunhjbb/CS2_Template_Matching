"""Compare CuPy library baselines with the fixed-template fused CUDA paths."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter, time_ns

import cupy as cp
import numpy as np
from cupyx import cusparse
from cupyx.scipy.sparse import csr_matrix

from run_cuda_sweep import THREADS, window_sum
from run_tm_fusion import (
    TILED_VARIANT,
    compact_scan,
    load_kernels,
    measure_fused,
    prepare_gpu_buffers,
    submit_template_stats,
    transposed_weights,
)


normalize = cp.ElementwiseKernel(
    "T dot, int64 s2, int64 s3, int64 template_sum, int64 template_var, int32 dimension", "float32 score",
    """
    const double sum = static_cast<double>(s2);
    const double variance = dimension * static_cast<double>(s3) - sum * sum;
    const double denominator = static_cast<double>(template_var) * variance;
    const double numerator = dimension * static_cast<double>(dot) - template_sum * sum;
    score = denominator > 0 ? static_cast<float>(numerator * numerator / denominator)
                            : __int_as_float(0x7fc00000);
    """,
    "tm_normalize_cublas",
)

fill_csr_windows = cp.ElementwiseKernel(
    "raw int32 input, raw int32 events, raw int32 bin_offsets, raw int32 row_offsets, int32 neurons, int32 width",
    "raw int32 columns, raw T values",
    f"""
    const int row = i / {THREADS};
    const int first = bin_offsets[row];
    const int count = bin_offsets[row + width] - first;
    for (int j = i % {THREADS}; j < count; j += {THREADS}) {{
        const int cell = events[first + j];
        const int pos = row_offsets[row] + j;
        columns[pos] = cell - row * neurons;
        values[pos] = input[cell];
    }}
    """,
    "tm_fill_csr_windows",
)


def prepare_blas(weights, binned):
    dimension = weights[0].size
    maximum = dimension * int(binned.max()) * int(weights.max())
    # Nonnegative integer dot products remain exact when every partial is representable.
    dtype = cp.float32 if maximum <= 2 ** 24 else cp.float64
    w = cp.asarray(weights)
    sums = w.sum(axis=(1, 2), dtype=cp.int64)
    t3 = (w.astype(cp.int64) ** 2).sum(axis=(1, 2), dtype=cp.int64)
    return w.reshape(len(weights), dimension).astype(dtype), sums, dimension * t3 - sums ** 2


def measure_blas(binned, weights, cached, pack_width, variant):
    matrix, t_sum, t_variance = cached
    templates, width, neurons = weights.shape
    dimension = width * neurons
    begin, end = cp.cuda.Event(), cp.cuda.Event()
    host_start = perf_counter()
    x = cp.asarray(binned)
    s2 = window_sum(x.sum(axis=1, dtype=cp.int64), width)
    s3 = window_sum((x.astype(cp.int64) ** 2).sum(axis=1, dtype=cp.int64), width)
    windows = cp.lib.stride_tricks.sliding_window_view(x, width, axis=0).transpose(0, 2, 1)
    length = len(windows)
    window_major = variant == "cublas_window_major"
    dot = cp.empty((length, templates) if window_major else (templates, length), dtype=matrix.dtype)
    begin.record()
    for start in range(0, length, pack_width):
        stop = min(start + pack_width, length)
        packed = cp.ascontiguousarray(windows[start:stop], dtype=matrix.dtype).reshape(stop - start, dimension)
        if window_major:
            cp.matmul(packed, matrix.T, out=dot[start:stop])
        elif variant == "cublas_template_major" and pack_width >= length:
            dot = matrix @ packed.T
        else:
            dot[:, start:stop] = matrix @ packed.T
    end.record()

    output = dot.T if window_major else dot
    if variant == "cublas_original":
        numerator = dimension * output.astype(cp.float64) - t_sum[:, None] * s2
        denominator = t_variance[:, None].astype(cp.float64) * (dimension * s3 - s2 ** 2)
        safe = cp.where(denominator > 0, denominator, 1)
        scores = cp.full(output.shape, cp.nan, dtype=cp.float32)
        scores[:] = cp.where(denominator > 0, numerator ** 2 / safe, cp.nan)
    else:
        scores = normalize(output, s2, s3, t_sum[:, None], t_variance[:, None], np.int32(dimension))
    host_scores = scores.get()
    total_ms = (perf_counter() - host_start) * 1000
    return output.get().astype(np.int32), host_scores, cp.cuda.get_elapsed_time(begin, end), total_ms


def pack_csr_windows(kernels, x, width, value_dtype):
    bins, neurons = x.shape
    windows = bins - width + 1
    dimension = width * neurons
    if windows * dimension > np.iinfo(np.int32).max:
        raise OverflowError("CSR window offsets could exceed int32")
    events, cumulative = compact_scan(kernels, x)
    bin_offsets = cp.empty(bins + 1, dtype=cp.int32)
    bin_offsets[0] = 0
    bin_offsets[1:] = cumulative[neurons - 1::neurons]
    row_offsets = cp.empty(windows + 1, dtype=cp.int32)
    row_offsets[0] = 0
    cp.cumsum(bin_offsets[width:] - bin_offsets[:-width], dtype=cp.int32, out=row_offsets[1:])
    entries = int(row_offsets[-1])
    columns = cp.empty(entries, dtype=cp.int32)
    values = cp.empty(entries, dtype=value_dtype)
    fill_csr_windows(x, events, bin_offsets, row_offsets, np.int32(neurons), np.int32(width),
                     columns, values, size=windows * THREADS)
    return values, columns, row_offsets


def measure_csr(kernels, binned, weights, cached, *, host_start=None):
    matrix, t_sum, t_variance = cached
    _, width, neurons = weights.shape
    dimension = width * neurons
    windows = len(binned) - width + 1
    start, packed, multiplied = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
    if host_start is None:
        host_start = perf_counter()
    x = cp.asarray(binned)
    s2 = window_sum(x.sum(axis=1, dtype=cp.int64), width)
    s3 = window_sum((x.astype(cp.int64) ** 2).sum(axis=1, dtype=cp.int64), width)
    start.record()
    values, columns, row_offsets = pack_csr_windows(kernels, x, width, matrix.dtype)
    sparse_windows = csr_matrix((values, columns, row_offsets), shape=(windows, dimension))
    # Prefix-scan scatter yields unique increasing cell indices within each row.
    sparse_windows.has_canonical_format = True
    packed.record()
    output = cusparse.spmm(sparse_windows, matrix.T).T
    multiplied.record()
    scores = normalize(output, s2, s3, t_sum[:, None], t_variance[:, None], np.int32(dimension)).get()
    total_ms = (perf_counter() - host_start) * 1000
    timings = {
        "score_stage_ms": cp.cuda.get_elapsed_time(start, multiplied),
        "input_to_scores_ms": total_ms,
        "csr_pack_ms": cp.cuda.get_elapsed_time(start, packed),
        "csr_spmm_ms": cp.cuda.get_elapsed_time(packed, multiplied),
    }
    return output.get().astype(np.int32), scores, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--bin-widths", nargs="+", type=int, choices=(5, 25, 250), default=(5, 25, 250))
    parser.add_argument("--warmups", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--include-cusparse", action="store_true", help="Also pack active input windows into CSR for cuSPARSE")
    parser.add_argument("--include-tiled", action="store_true", help="Also measure the template-tiled sparse CUDA kernel")
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("--warmups and --repeats must be positive")
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    print(f"{args} | GPU {device.decode() if isinstance(device, bytes) else device} | CuPy {cp.__version__}")
    kernels = ("template_stats", "scatter_events", "fused_scores")
    if args.include_tiled:
        kernels += ("fused_scores_tiled",)
    fused = load_kernels("tm_fused_scores.cu", kernels)
    fields = ("bin_ms", "case", "variant", "pack_windows")
    metrics = ("score_stage_ms", "input_to_scores_ms", "csr_pack_ms", "csr_spmm_ms")
    with open("timings.csv", "w", newline="") as raw, open("summary.csv", "w", newline="") as summary:
        writer = csv.DictWriter(raw, fieldnames=(*fields, "repeat", "result_unix_ns", *metrics))
        report = csv.DictWriter(summary, fieldnames=(*fields, *(f"median_{name}" for name in metrics)))
        writer.writeheader()
        report.writeheader()
        for width in args.bin_widths:
            for case in ("original", "keep25_seed0"):
                with np.load(args.prepared / f"bin{width}_{case}.npz") as archive:
                    binned, weights, expected_dot, expected = (archive[key] for key in ("binned", "weights", "dot", "scores"))
                template_cache = prepare_gpu_buffers(weights)
                submit_template_stats(fused, *template_cache)
                blas_cache = prepare_blas(weights, binned)
                cp.cuda.get_current_stream().synchronize()
                windows = expected.shape[1]
                configs = [("dense_fused", ""), ("sparse_fused_scan", "")]
                sizes = (windows, *(size for size in (32, 128) if size < windows))
                for variant in ("cublas_original", "cublas_template_major", "cublas_window_major"):
                    configs.extend((variant, size) for size in sizes)
                if args.include_cusparse:
                    configs.append(("cusparse_csr", windows))
                if args.include_tiled:
                    configs.append((TILED_VARIANT, ""))
                    tiled_cache = (transposed_weights(template_cache[0]), *template_cache[1:])
                samples = {config: [] for config in configs}
                for iteration in range(args.repeats + args.warmups):
                    order = configs if iteration % 2 == 0 else configs[::-1]
                    for variant, pack in order:
                        if variant.startswith("cublas_"):
                            dot, scores, stage, total = measure_blas(binned, weights, blas_cache, pack, variant)
                            timing = {"score_stage_ms": stage, "input_to_scores_ms": total}
                        elif variant == "cusparse_csr":
                            dot, scores, timing = measure_csr(fused, binned, weights, blas_cache)
                        else:
                            mode = 0 if variant == "dense_fused" else 2
                            cache = tiled_cache if variant == TILED_VARIANT else template_cache
                            kernel = "fused_scores_tiled" if variant == TILED_VARIANT else "fused_scores"
                            dot, scores, timing = measure_fused(fused, mode, binned, weights, cached=cache, kernel=kernel)
                            timing = {"score_stage_ms": timing["score_kernel_ms"],
                                      "input_to_scores_ms": timing["input_to_scores_ms"]}
                        label = dict(bin_ms=width, case=case, variant=variant, pack_windows=pack)
                        completed_at = time_ns()
                        np.testing.assert_array_equal(dot, expected_dot, err_msg=str(label))
                        np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-8, equal_nan=True, err_msg=str(label))
                        if iteration >= args.warmups:
                            samples[variant, pack].append(timing)
                            writer.writerow({**label, "repeat": iteration - args.warmups + 1,
                                             "result_unix_ns": completed_at, **timing})
                for (variant, pack), times in samples.items():
                    medians = {f"median_{name}": median(sample[name] for sample in times)
                               for name in times[0]}
                    report.writerow(dict(bin_ms=width, case=case, variant=variant, pack_windows=pack,
                                         **medians))
                    print(f"Validated {width} ms {case} {variant} {pack}: "
                          f"{medians['median_input_to_scores_ms']:.3f} ms")
                raw.flush()
                summary.flush()


if __name__ == "__main__":
    main()
