"""Check empty/constant windows, multi-spike bins, and ring rollover."""

import argparse
from pathlib import Path
import runpy
import sys

import numpy as np

from run_tm_streaming import (
    CPU_TAIL_MODES,
    ONLINE_VARIANTS,
    SOURCE,
    VARIANTS,
    load_cpu_tail,
    load_native_cpu,
    load_stream_kernels,
    replay_cpu,
    replay_cpu_native,
    replay_cpu_tail,
    replay_gpu,
)


def examples():
    templates = np.array([[[1, 0, 0, 2], [0, 2, 0, 1], [3, 0, 1, 0]], np.ones((3, 4))], dtype=np.int32)
    zero = np.zeros((8, 4), dtype=np.int32)
    impulses = zero.copy()
    impulses[0, 0], impulses[2, 1], impulses[4, 3], impulses[-1, 2] = 2, 3, 4, 2
    rng = np.random.default_rng(0)
    rollover = rng.integers(0, 4, size=(137, 7), dtype=np.int32)
    long_templates = rng.integers(0, 4, size=(2, 129, 7), dtype=np.int32)
    return (("all_zero", zero, templates), ("constant_input", np.ones_like(zero), templates),
            ("multi_spike", impulses, templates), ("width_one", impulses, templates[:, :1, :].copy()),
            ("ring_rollover", rollover, long_templates))


def random_examples(case_count, seed):
    rng = np.random.default_rng(seed)
    widths = (1, 2, 3, 127, 128, 129, 255, 256, 257)
    neuron_counts = (1, 2, 31, 32, 33, 65, 129)
    for index in range(case_count):
        width = widths[index % len(widths)]
        neurons = neuron_counts[index % len(neuron_counts)]
        templates = int(rng.integers(1, 17))
        duration = width + int(rng.integers(0, 12))
        counts = rng.integers(0, 6, size=(duration, neurons), dtype=np.int32)
        if index % 2 == 0:
            counts[rng.random(counts.shape) < 0.8] = 0
        weights = rng.integers(0, 6, size=(templates, width, neurons), dtype=np.int32)
        if index % 3 == 0:
            weights[-1].fill(1)
        yield f"random_{index:03d}_n{neurons}_w{width}_k{templates}", counts, weights


def reference(counts, weights):
    width = weights.shape[1]
    windows = [counts[start:start + width].ravel() for start in range(len(counts) - width + 1)]
    dots = np.empty((len(weights), len(windows)), dtype=np.int32)
    scores = np.full(dots.shape, np.nan, dtype=np.float64)
    for k, template in enumerate(weights):
        pattern = template.ravel()
        for j, window in enumerate(windows):
            dots[k, j] = np.dot(pattern.astype(np.int64), window.astype(np.int64))
            if np.ptp(pattern) and np.ptp(window):
                scores[k, j] = np.corrcoef(pattern, window)[0, 1] ** 2
    return dots, scores


def check(label, got_dot, got_scores, expected_dot, expected_scores):
    np.testing.assert_array_equal(got_dot, expected_dot, err_msg=label)
    np.testing.assert_allclose(got_scores, expected_scores, atol=5e-8, rtol=5e-5,
                               equal_nan=True, err_msg=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--cpu-build", type=Path, help="Use the CPU extension built by the streaming benchmark")
    backend.add_argument("--cpu-native-library", type=Path, help="Use the optimized C++ CPU library")
    backend.add_argument("--cpu-tail-library", type=Path, help="Check native and sparse-template CPU replay")
    backend.add_argument("--cpu-offline", action="store_true", help="Check BLAS and FFT CPU implementations")
    backend.add_argument("--gpu-csr", action="store_true", help="Check the cuSPARSE input packing and scores")
    backend.add_argument("--gpu-online", action="store_true", help="Check the three GPU paths from the online comparison")
    backend.add_argument("--gpu-packets", action="store_true", help="Check periodic GPU release and carried events")
    backend.add_argument("--gpu-persistent-library", type=Path, help="Check persistent GPU frame exchange")
    parser.add_argument("--random-cases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.random_cases < 0 or args.seed < 0:
        parser.error("--random-cases and --seed must be nonnegative")
    if args.cpu_native_library is not None:
        native_step = load_native_cpu(args.cpu_native_library)
    elif args.cpu_tail_library is not None:
        native_replay = load_cpu_tail(args.cpu_tail_library)
    elif args.cpu_offline:
        from run_tm_cpu_reference_bench import dot_blas, dot_fft, measure as measure_offline
    elif args.gpu_csr:
        from run_tm_cublas_baseline import measure_csr, prepare_blas
        from run_tm_fusion import load_kernels

        fused = load_kernels("tm_fused_scores.cu", ("scatter_events",))
    elif args.gpu_online:
        streaming = load_stream_kernels()
    elif args.gpu_packets:
        from run_tm_online_packet import GpuPacket, replay
        from run_tm_online_policy import score_groups
    elif args.gpu_persistent_library is not None:
        from tm_online_persistent import load_mailbox, replay_persistent

        streaming = load_stream_kernels()
        mailbox = load_mailbox(args.gpu_persistent_library)
    elif args.cpu_build is None:
        from run_cuda_sweep import measure
        from run_tm_fusion import load_kernels, measure_fused

        streaming = load_stream_kernels()
        batch = load_kernels("tm_window_scores.cu", ("dense_scores", "sparse_scores"))
        fused = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events", "fused_scores",
                                                   "fused_scores_warp", "fused_scores_tiled",
                                                   "fused_scores_tiled_original_layout"))
    else:
        sys.path.insert(0, str(args.cpu_build.resolve()))
        from correlate import template_matching_cpu_sparse_inner
        run_cpu = runpy.run_path(str(SOURCE / "cpu" / "TemplateMatching.py"))["template_matching_cpu"]

    fixtures = (*examples(), *random_examples(args.random_cases, args.seed))
    if args.gpu_csr or args.gpu_online:
        _, impulses, templates = examples()[2]
        fixtures += (("csr_float64_accumulation", impulses * 2048, templates * 2048),)
    if args.cpu_tail_library is not None:
        _, impulses, templates = examples()[2]
        fixtures += (("cpu_compact_fallback", impulses * 128, templates * 128),)
    if not any((args.cpu_build, args.cpu_native_library, args.cpu_offline, args.gpu_csr)):
        _, impulses, templates = examples()[2]
        fixtures += (("many_templates", impulses, np.tile(templates, (9, 1, 1))),)
    for case_index, (name, binned, weights) in enumerate(fixtures):
        expected = reference(binned, weights)
        if args.cpu_native_library is not None:
            dot, scores, _ = replay_cpu_native(native_step, binned, weights, 1)
            check(f"{name} CPU native", dot, scores, *expected)
        elif args.cpu_tail_library is not None:
            for variant in CPU_TAIL_MODES:
                dot, scores, _ = replay_cpu_tail(native_replay, binned, weights, variant)
                check(f"{name} {variant}", dot, scores, *expected)
        elif args.cpu_offline:
            for method in (dot_blas, dot_fft):
                dots, scores, _, _ = measure_offline(method, binned, weights, 1)
                check(f"{name} {method.__name__}", dots, scores, *expected)
        elif args.gpu_csr:
            cache = prepare_blas(weights, binned)
            dots, scores, _ = measure_csr(fused, binned, weights, cache)
            check(f"{name} cuSPARSE CSR", dots, scores, *expected)
        elif args.gpu_online:
            for variant in ONLINE_VARIANTS[1:]:
                dot, scores, _ = replay_gpu(streaming, binned, weights, variant)
                check(f"{name} {variant}", dot, scores, *expected)
        elif args.gpu_packets:
            width = weights.shape[1]
            for size in (1, 4, 13):
                groups = tuple(score_groups(len(binned), width, size))
                for sparse, carry, device_carry in ((False, False, False), (True, False, False),
                                                   (True, True, False), (True, False, True)):
                    engine = GpuPacket(weights, size, groups, sparse, exact_dots=True, carry=carry,
                                       device_carry=device_carry)
                    replay(engine, binned, *expected, groups, width, None, 0, "every", True)
        elif args.gpu_persistent_library is not None:
            for variant in ("persistent_sparse", "persistent_tiled",
                            "persistent_coordinated_sparse", "persistent_coordinated_tiled",
                            "persistent_cached_tiled", "persistent_vector_tiled"):
                dot, scores, _ = replay_persistent(streaming, binned, weights, variant, mailbox)
                check(f"{name} {variant}", dot, scores, *expected)
        elif args.cpu_build is not None:
            dot, scores, _ = replay_cpu(template_matching_cpu_sparse_inner, binned, weights, 1, 5)
            check(f"{name} CPU", dot, scores, *expected)
            ids = np.arange(binned.shape[1], dtype=np.uint32)
            events = [np.repeat(ids, counts) for counts in binned]
            cpu_weights = np.ascontiguousarray(weights.transpose(0, 2, 1)[..., None], dtype=np.uint32)
            scores, *_ = run_cpu(events, cpu_weights, 5, np.arange(len(weights)), 1, 0.0, 0, None)
            np.testing.assert_allclose(scores, expected[1], atol=5e-8, rtol=5e-5, equal_nan=True,
                                       err_msg=f"{name} CPU offline")
        else:
            for variant in VARIANTS:
                dot, scores, _ = replay_gpu(streaming, binned, weights, variant)
                check(f"{name} stream {variant}", dot, scores, *expected)
            for variant in ("dense", "sparse"):
                dot, scores, _ = measure(batch[f"{variant}_scores"], variant, binned, weights,
                                         batch_windows=1 + case_index % 7)
                check(f"{name} batch {variant}", dot, scores, *expected)
            for mode in (0, 1, 2):
                dot, scores, _ = measure_fused(fused, mode, binned, weights)
                check(f"{name} fused batch {mode}", dot, scores, *expected)
            for mode in (0, 2):
                dot, scores, _ = measure_fused(fused, mode, binned, weights, kernel="fused_scores_warp")
                check(f"{name} fused batch warp {mode}", dot, scores, *expected)
            for kernel in ("fused_scores_tiled", "fused_scores_tiled_original_layout"):
                dot, scores, _ = measure_fused(fused, 2, binned, weights, kernel=kernel)
                check(f"{name} {kernel}", dot, scores, *expected)
        print(f"Validated {name}")


if __name__ == "__main__":
    main()
