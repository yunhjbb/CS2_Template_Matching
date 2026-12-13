"""Compare offline template matching implementations from raw RAM inputs."""

import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
from statistics import median
import subprocess
import sys
from time import perf_counter, perf_counter_ns

import numpy as np

from run_baseline_experiments import BIN_MS, DATA, SOURCE, TEMPLATE_SAMPLES


CPU_SOURCE = SOURCE / "cpu"
GPU_SOURCE = SOURCE / "gpu" / "TemplateMatching_gpu.py"
UPSTREAM_REVISION = "873cbf86f1468b7f9172d508a7ec5b6e8ac39dd5"
VARIANTS = ("neurolobe_cpu", "neurolobe_gpu", "our_sparse_gpu")
FIVE_VARIANTS = ("neurolobe_cpu", "neurolobe_gpu", "dense_gpu", "cusparse_gpu", "our_sparse_gpu")


def public_cpu_template_cache(weights):
    template_major = np.ascontiguousarray(weights.transpose(0, 2, 1), dtype=np.uint32)
    dimension = weights.shape[1] * weights.shape[2]
    totals = template_major.sum(axis=(1, 2), dtype=np.uint64)
    squares = (template_major ** 2).sum(axis=(1, 2), dtype=np.uint64)
    variance = dimension * squares.astype(np.float64) - totals.astype(np.float64) ** 2
    return (template_major, np.full(len(weights), dimension, dtype=np.float32),
            totals.astype(np.float32), variance.astype(np.float32))


def public_cpu_cached(step, binned, cache):
    weights, c1, c2, c3 = cache
    templates, neurons, width = weights.shape
    neuron_ids = np.arange(neurons, dtype=np.uint32)
    events = [np.repeat(neuron_ids, frame) for frame in binned]
    spike_hist = np.zeros((neurons, width + 1), dtype=np.uint32)
    partials = np.zeros((templates, width), dtype=np.uint)
    dot = np.zeros(width, dtype=np.uint)
    s2 = np.zeros(1, dtype=np.uint32)
    s3 = np.zeros(1, dtype=np.uint32)
    scores = np.zeros((templates, len(binned) - width + 1), dtype=np.float32)
    for tick, event in enumerate(events):
        step(np.array(event, dtype=np.uint32), spike_hist, partials, weights, c1, c2, c3, dot, s2, s3,
             scores, tick, templates, neurons, BIN_MS, width, 1)
    return scores


def cpu_worker(directory, cached):
    sys.path.insert(0, str(directory))
    cpu = runpy.run_path(str(directory / "TemplateMatching.py"))["template_matching_cpu"]
    with np.load(directory / "inputs.npz") as archive:
        expected = archive["expected"]
        if cached:
            binned = archive["binned"]
            cache = public_cpu_template_cache(archive["weights"])
        else:
            spikes, templates = archive["spikes"], archive["templates"]
    if cached:
        from correlate import template_matching_cpu_sparse_inner as step
    else:
        template_ids = np.arange(len(templates))
    while sys.stdin.readline():
        start = perf_counter_ns()
        if cached:
            scores = public_cpu_cached(step, binned, cache)
        else:
            batches = spikes.transpose(1, 2, 0)
            events = [np.nonzero(samples)[1].astype(np.uint32) for samples in batches]
            weights = templates.astype(np.uint32)
            with redirect_stdout(sys.stderr):
                scores, _, _, _, _ = cpu(events, weights, BIN_MS, template_ids, 1, 0.0, 0, None)
        ms = (perf_counter_ns() - start) / 1e6
        row = check(scores, expected, ms, "neurolobe_cpu")
        print(json.dumps(row), flush=True)


def check(scores, expected, ms, variant):
    np.testing.assert_allclose(scores, expected, rtol=5e-5, atol=5e-8, equal_nan=True, err_msg=variant)
    finite = np.isfinite(expected)
    return {"elapsed_ms": ms, "scores": int(finite.sum()),
            "max_abs_error": float(np.max(np.abs(scores[finite] - expected[finite]), initial=0.0))}


def build_public_cpu(repo, out, python, revision=UPSTREAM_REVISION):
    directory = out / "cpu_source"
    directory.mkdir()
    for name in ("TemplateMatching.py", "correlate.pyx", "setup.py"):
        source = subprocess.check_output(
            ["git", "show", f"{revision}:{(CPU_SOURCE / name).relative_to(repo)}"], cwd=repo)
        (directory / name).write_bytes(source)
    cython = directory / "correlate.pyx"
    source = cython.read_text()
    assert source.count("if t_shift > 0:") == 1
    cython.write_text(source.replace("if t_shift > 0:", "if t_shift >= 0:", 1))
    with (out / "cpu_build.log").open("w") as report:
        subprocess.run([python, "setup.py", "build_ext", "--inplace"], cwd=directory,
                       stdout=report, stderr=subprocess.STDOUT, check=True)
    return directory


def public_gpu_template_cache(cp, weights):
    # Preserve the public batch path's layout and dtypes after binning.
    template_major = cp.asarray(np.ascontiguousarray(weights.transpose(0, 2, 1)[..., None])).sum(axis=3)
    dimension = weights.shape[1] * weights.shape[2]
    c1 = dimension * cp.ones(len(weights))
    c2 = template_major.sum(axis=(1, 2), dtype=cp.int32)
    c3 = c1 * (template_major ** 2).sum(axis=(1, 2), dtype=cp.int32) - c2 ** 2
    return template_major, c1, c2, c3


def public_gpu_cached(cp, binned, cache):
    # This is the scoring body of template_matching_gpu_static after binning and template setup.
    weights, c1, c2, c3 = cache
    templates, neurons, width = weights.shape
    windows = len(binned) - width + 1
    spike = cp.asarray(np.broadcast_to(binned.T, (templates, neurons, len(binned))), order="C")
    spike_squared = spike ** 2
    strides = spike.strides
    shape = (windows, templates, neurons, width)
    view_strides = (strides[2], strides[0], strides[1], strides[2])
    as_strided = cp.lib.stride_tricks.as_strided
    target = as_strided(spike, shape=shape, strides=view_strides)
    target_squared = as_strided(spike_squared, shape=shape, strides=view_strides)
    s1 = (weights * target).sum(axis=(2, 3), dtype=cp.int32)
    s2 = target.sum(axis=(2, 3), dtype=cp.int32)
    s3 = target_squared.sum(axis=(2, 3), dtype=cp.int32)
    scores = ((c1 * s1 - c2 * s2) ** 2) / (c3 * (c1 * s3 - s2 ** 2))
    return scores.T.get()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-worker", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--cpu-python", type=Path)
    parser.add_argument("--five-way", action="store_true", help="Include Dense CUDA and cuSPARSE")
    parser.add_argument("--cached-templates", action="store_true", help="Time binned input with cached templates")
    parser.add_argument("--include-cufft", action="store_true", help="Add cuFFT to the cached offline comparison")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.cpu_worker:
        cpu_worker(args.cpu_worker, args.cached_templates)
        return
    if not all((args.output, args.prepared, args.cpu_python)) or min(args.warmups, args.repeats) < 1:
        parser.error("supply --output, --prepared, --cpu-python and positive warmups/repeats")
    if args.include_cufft and not (args.five_way and args.cached_templates):
        parser.error("--include-cufft requires --five-way and --cached-templates")

    import cupy as cp
    from run_tm_fusion import (THREADS, TEMPLATE_TILE, compact_scan, load_kernels, measure_fused, prepare_gpu_buffers,
                               submit_template_stats, transposed_weights)
    if args.five_way:
        from run_tm_cublas_baseline import measure_csr, prepare_blas
    if args.include_cufft:
        from run_cuda_sweep import window_sum
        from run_tm_cublas_baseline import normalize
        from scipy.fft import next_fast_len

    repo = SOURCE.parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    gpu = runpy.run_path(str(GPU_SOURCE))
    cpu_dir = build_public_cpu(repo, out, str(args.cpu_python))
    raw = gpu["load_data"](DATA / "spikes_BUMP_max.npz")
    templates, template_neurons = gpu["load_templates"](DATA / "templates_BUMP.npz", TEMPLATE_SAMPLES)
    templates = np.ascontiguousarray(templates, dtype=np.int32).reshape(len(templates), raw.shape[0], -1, BIN_MS)
    assert all(np.array_equal(ids, np.arange(raw.shape[0])) for ids in template_neurons)
    spikes = np.ascontiguousarray(raw, dtype=np.int32).reshape(raw.shape[0], -1, BIN_MS)
    with np.load(args.prepared / "bin5_original.npz") as archive:
        binned, weights, expected_dot, expected = (archive[k] for k in ("binned", "weights", "dot", "scores"))
    np.testing.assert_array_equal(spikes.sum(axis=2, dtype=np.int32).T, binned)
    np.testing.assert_array_equal(templates.sum(axis=3, dtype=np.int32).transpose(0, 2, 1), weights)
    if args.cached_templates:
        np.savez_compressed(cpu_dir / "inputs.npz", binned=binned, weights=weights, expected=expected)
    else:
        np.savez_compressed(cpu_dir / "inputs.npz", spikes=spikes, templates=templates, expected=expected)

    template_ids = np.arange(len(weights))
    count, width, neurons = weights.shape
    windows = expected.shape[1]
    kernels = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events", "fused_scores_tiled",
                                               "fused_scores"))
    if args.cached_templates:
        public_cache = public_gpu_template_cache(cp, weights)
        dense_cache = prepare_gpu_buffers(weights)
        submit_template_stats(kernels, *dense_cache)
        sparse_cache = (transposed_weights(dense_cache[0]), *dense_cache[1:])
        if args.five_way:
            csr_cache = prepare_blas(weights, binned)
        if args.include_cufft:
            fft_length = next_fast_len(len(binned) + width - 1, real=True)
            fft_precision = csr_cache[0].dtype
            reversed_templates = cp.ascontiguousarray(dense_cache[0].transpose(0, 2, 1)[:, :, ::-1],
                                                       dtype=fft_precision)
            fft_cache = cp.ascontiguousarray(cp.fft.rfft(reversed_templates, n=fft_length).transpose(2, 1, 0))
        cp.cuda.get_current_stream().synchronize()

    def public_gpu():
        start = perf_counter_ns()
        if args.cached_templates:
            scores = public_gpu_cached(cp, binned, public_cache)
        else:
            inputs = np.broadcast_to(spikes, (count, *spikes.shape))
            scores, _, _, _ = gpu["template_matching_gpu_static"](inputs, templates, BIN_MS, template_ids)
        return scores, (perf_counter_ns() - start) / 1e6

    def bin_on_gpu():
        x = cp.ascontiguousarray(cp.asarray(spikes).sum(axis=2, dtype=cp.int32).T)
        w = cp.ascontiguousarray(cp.asarray(templates).sum(axis=3, dtype=cp.int32).transpose(0, 2, 1))
        return x, w

    def library_gpu():
        if args.cached_templates:
            dot, scores, timings = measure_csr(kernels, binned, weights, csr_cache)
        else:
            start = perf_counter()
            x, w = bin_on_gpu()
            cached = prepare_blas(w, x)
            dot, scores, timings = measure_csr(kernels, x, w, cached, host_start=start)
        np.testing.assert_array_equal(dot, expected_dot)
        return scores, timings["input_to_scores_ms"]

    def fft_gpu():
        start = perf_counter_ns()
        x = cp.asarray(binned)
        signal = cp.ascontiguousarray(x.T, dtype=fft_precision)
        spectrum = cp.fft.rfft(signal, n=fft_length)
        # Sum neuron products in frequency space before one inverse FFT per template.
        combined = cp.matmul(cp.ascontiguousarray(spectrum.T)[:, None, :], fft_cache)[:, 0, :]
        correlation = cp.fft.irfft(cp.ascontiguousarray(combined.T), n=fft_length)
        dot = cp.rint(correlation[:, width - 1:width - 1 + windows]).astype(cp.int32)
        sums = window_sum(x.sum(axis=1, dtype=cp.int64), width)
        squares = window_sum(cp.square(x, dtype=cp.int64).sum(axis=1, dtype=cp.int64), width)
        scores = normalize(dot, sums, squares, dense_cache[1][:, None], dense_cache[2][:, None],
                           np.int32(width * neurons)).get()
        ms = (perf_counter_ns() - start) / 1e6
        np.testing.assert_array_equal(dot.get(), expected_dot)
        return scores, ms

    def project_gpu(sparse):
        if args.cached_templates:
            kernel = "fused_scores_tiled" if sparse else "fused_scores"
            dot, result, timings = measure_fused(kernels, 2 if sparse else 0, binned, weights,
                                                cached=sparse_cache if sparse else dense_cache, kernel=kernel)
            np.testing.assert_array_equal(dot, expected_dot)
            return result, timings["input_to_scores_ms"]
        start = perf_counter_ns()
        x, w_raw = bin_on_gpu()
        w, sums, variance = prepare_gpu_buffers(w_raw)
        submit_template_stats(kernels, w, sums, variance)
        if sparse:
            w = transposed_weights(w)
            events, offsets = compact_scan(kernels, x)
            kernel = kernels["fused_scores_tiled"]
            blocks = (count + TEMPLATE_TILE - 1) // TEMPLATE_TILE
            mode = count
        else:
            events = offsets = x
            kernel = kernels["fused_scores"]
            blocks = count
            mode = 0
        dot = cp.empty((count, windows), dtype=cp.int32)
        scores = cp.empty((count, windows), dtype=cp.float32)
        kernel((windows, blocks), (THREADS,),
            (x, w, events, offsets, sums, variance, np.int32(neurons), np.int32(width), np.int32(windows),
             np.int32(mode), dot, scores))
        result = scores.get()
        ms = (perf_counter_ns() - start) / 1e6
        np.testing.assert_array_equal(dot.get(), expected_dot)
        return result, ms

    variants = FIVE_VARIANTS if args.five_way else VARIANTS
    gpu_runs = {"neurolobe_gpu": public_gpu, "dense_gpu": lambda: project_gpu(False),
                "cusparse_gpu": library_gpu, "our_sparse_gpu": lambda: project_gpu(True)}
    if args.include_cufft:
        variants += ("cufft_gpu",)
        gpu_runs["cufft_gpu"] = fft_gpu
    sources = [Path(__file__), GPU_SOURCE, SOURCE / "tm_fused_scores.cu", cpu_dir / "correlate.pyx"]
    if args.five_way:
        sources.append(SOURCE / "run_tm_cublas_baseline.py")
    if args.cached_templates:
        sources.append(SOURCE / "run_tm_fusion.py")
    metadata = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "cpu_patch": "if t_shift > 0: -> if t_shift >= 0:; computes the first valid window",
        "public_cpu_threads": 1,
        "public_gpu_function": ("template_matching_gpu_static scoring body with cached template quantities"
                                if args.cached_templates else "template_matching_gpu_static"),
        "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "gpu_model": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        "cupy": cp.__version__, "warmups": args.warmups, "repeats": args.repeats, "variants": variants,
        "bin_ms": BIN_MS, "raw_input_shape": spikes.shape, "templates": count, "scores": expected.size,
        "fixture_sha256": hashlib.sha256((args.prepared / "bin5_original.npz").read_bytes()).hexdigest(),
        "timing": ("binned host input to host scores; templates cached, input packing and transfers included"
                   if args.cached_templates else
                   "raw host arrays to host scores; includes format preparation, GPU transfers and template setup"),
        "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    if args.include_cufft:
        metadata["cufft"] = {"fft_length": fft_length, "precision": str(fft_precision),
                             "template_spectrum_cached": True}
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    stats = {v: [] for v in variants}
    cmd = [str(args.cpu_python), "-u", str(Path(__file__).resolve()), "--cpu-worker", str(cpu_dir)]
    if args.cached_templates:
        cmd.append("--cached-templates")
    with (out / "cpu.log").open("w") as cpu_log, (out / "timings.csv").open("w", newline="") as file:
        with subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=cpu_log) as worker:
            try:
                writer = csv.DictWriter(file, fieldnames=("repeat", "variant", "elapsed_ms", "scores", "max_abs_error"))
                writer.writeheader()
                for i in range(args.warmups + args.repeats):
                    phase = i - args.warmups + 1
                    shift = i % len(variants)
                    for variant in variants[shift:] + variants[:shift]:
                        if variant == "neurolobe_cpu":
                            worker.stdin.write("run\n")
                            worker.stdin.flush()
                            reply = worker.stdout.readline()
                            if not reply:
                                raise RuntimeError(f"CPU worker failed; see {out / 'cpu.log'}")
                            row = json.loads(reply)
                        else:
                            scores, ms = gpu_runs[variant]()
                            row = check(scores, expected, ms, variant)
                        print(f"{phase=}: {variant} {row['elapsed_ms']:.3f} ms ({row['scores']:,} verified scores)")
                        if phase > 0:
                            writer.writerow({"repeat": phase, "variant": variant, **row})
                            file.flush()
                            stats[variant].append(row)
            finally:
                worker.stdin.close()
                worker.wait()
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("variant", "repeats", "median_ms", "min_ms", "max_ms", "scores", "max_abs_error"))
        for variant, rows in stats.items():
            times = [row["elapsed_ms"] for row in rows]
            writer.writerow((variant, len(times), median(times), min(times), max(times),
                             rows[0]["scores"], max(row["max_abs_error"] for row in rows)))


if __name__ == "__main__":
    main()
