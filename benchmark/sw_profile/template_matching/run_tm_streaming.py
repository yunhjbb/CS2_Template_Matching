"""Replay live TM bin arrivals with resident GPU templates and past state only."""

import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter_ns, process_time_ns, sleep

import numpy as np


SOURCE = Path(__file__).resolve().parent
DEFAULT_CASES = ("bin5_original", "bin5_keep25_seed0", "bin25_original", "bin250_original")
VARIANTS = ("dense", "sparse", "dense_fused", "sparse_fused", "dense_graph", "sparse_graph")
ONLINE_VARIANTS = ("cpu_native_2", "dense_graph", "cusparse_graph", "tiled_sparse_graph")
EXPERIMENTAL_GPU_VARIANTS = ("cusparse_graph", "packed_sparse_graph", "tiled_sparse_graph", "persistent_sparse", "persistent_tiled",
                             "persistent_coordinated_sparse", "persistent_coordinated_tiled",
                             "persistent_cached_tiled", "persistent_vector_tiled",
                             "split_dense_graph", "tiled_sparse_original_graph")
THREADS = 128
# Keep these in sync with tiled_online_frame.
TEMPLATE_TILE, DELAY_TILE = 16, 32


def load_stream_kernels():
    import cupy as cp

    specialized = {"dense_fused": "fused_frame<false,false>", "sparse_fused": "fused_frame<true,false>",
                   "dense_graph": "fused_frame<false,true>", "sparse_graph": "fused_frame<true,true>"}
    specialized.update({"library_f32": "library_online_frame<float>",
                        "library_f64": "library_online_frame<double>",
                        "dense_graph_stats": "fused_frame<false,true,1>",
                        "dense_graph_dots": "fused_frame<false,true,2>",
                        "dense_graph_score": "fused_frame<false,true,3>",
                        "tiled_online_frame": "tiled_online_frame<true>",
                        "tiled_online_frame_original": "tiled_online_frame<false>",
                        "persistent_sparse": "persistent_online<false,false,false,false>",
                        "persistent_tiled": "persistent_online<true,false,false,false>",
                        "persistent_coordinated_sparse": "persistent_online<false,true,false,false>",
                        "persistent_coordinated_tiled": "persistent_online<true,true,false,false>",
                        "persistent_cached_tiled": "persistent_online<true,true,true,false>",
                        "persistent_vector_tiled": "persistent_online<true,true,true,true>"})
    module = cp.RawModule(code=(SOURCE / "tm_streaming.cu").read_text(), options=("--std=c++17",),
                          name_expressions=tuple(specialized.values()))
    names = ("ingest_frame", "update_partials", "finish_frame", "advance_tick",
             "packed_online_frame")
    kernels = {name: module.get_function(name) for name in names}
    kernels.update({name: module.get_function(expression) for name, expression in specialized.items()})
    return kernels


def pinned_array(size, dtype):
    import cupy as cp

    dtype = np.dtype(dtype)
    allocation = cp.cuda.alloc_pinned_memory(size * dtype.itemsize)
    return np.frombuffer(allocation, dtype=dtype, count=size)


def make_state(weights, fused):
    import cupy as cp

    templates, width, neurons = weights.shape
    dimension = width * neurons
    t_sum = weights.sum(axis=(1, 2), dtype=np.int64)
    t_squares = np.square(weights, dtype=np.int64).sum(axis=(1, 2), dtype=np.int64)
    copies = templates if fused else 1
    return (cp.asarray(np.ascontiguousarray(weights[:, ::-1, :].transpose(0, 2, 1))),
            cp.asarray(t_sum), cp.asarray(dimension * t_squares - t_sum ** 2),
            cp.zeros((templates, width), dtype=cp.int32), cp.zeros((copies, 2 * width), dtype=cp.int64),
            cp.zeros((copies, 2), dtype=cp.int64))


def wait_for_frame(epoch, tick, interval_ns, spin_us):
    if interval_ns is None:
        return None
    arrival = epoch + tick * interval_ns
    wait = arrival - perf_counter_ns() - spin_us * 1000
    if wait > 0:
        sleep(wait / 1e9)
    if spin_us:
        while perf_counter_ns() < arrival:
            pass
    return arrival


def frame_timing(window, target, interval_ns, start, done):
    return {"window": window, "service_us": (done - start) / 1000,
            "arrival_to_score_us": "" if target is None else (done - target) / 1000,
            "host_start_lag_us": "" if target is None else (start - target) / 1000,
            "deadline_missed": "" if target is None else int(done > target + interval_ns)}


def format_frame_timings(timestamps, interval_ns):
    # Keep per-frame dictionaries and their GC pressure outside the arrival loop.
    return [frame_timing(window, target if interval_ns is not None else None, interval_ns, start, done)
            for window, (target, start, done) in enumerate(timestamps.tolist())]


def load_case(path, name):
    with np.load(path / f"{name}.npz") as archive:
        binned, weights, dots, scores = (archive[key] for key in ("binned", "weights", "dot", "scores"))
    if (binned.ndim != 2 or weights.ndim != 3 or not binned.size or not weights.size
            or binned.shape[1] != weights.shape[2] or len(binned) < weights.shape[1]):
        raise ValueError(f"{name}: incompatible input and template shapes")
    if (binned.dtype != np.int32 or weights.dtype != np.int32
            or not binned.flags.c_contiguous or not weights.flags.c_contiguous
            or binned.min() < 0 or weights.min() < 0):
        raise ValueError(f"{name}: expected contiguous, nonnegative int32 spike and template counts")
    shape = (len(weights), len(binned) - weights.shape[1] + 1)
    if dots.shape != shape or scores.shape != shape:
        raise ValueError(f"{name}: reference output dimensions must be {shape}")
    if len(weights) > 32 or weights[0].size * int(binned.max()) * int(weights.max()) > np.iinfo(np.int32).max:
        raise ValueError(f"{name}: template count or product range exceeds the streaming kernel limits")
    return binned, weights, dots, scores


def replay_gpu(kernels, binned, weights, variant, interval_ms=None, spin_us=0, profile=False):
    import cupy as cp

    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    dimensions = np.int32(neurons), np.int32(width), np.int32(templates)
    gpu_neurons, gpu_width, gpu_templates = dimensions
    sparse = np.int32(variant.startswith("sparse"))
    use_graph = variant.endswith("_graph")
    fused = use_graph or variant.endswith("_fused")
    tiled = variant in ("tiled_sparse_graph", "tiled_sparse_original_graph")
    transposed = variant == "tiled_sparse_graph"
    packed = variant == "packed_sparse_graph"
    library = None
    # Four initialized guard indices permit the fused kernel's vectorized shared loads.
    shared_bytes = (neurons + 4) * np.dtype(np.int32).itemsize if sparse or tiled else 0
    stream = cp.cuda.Stream(non_blocking=True)
    host_frame = pinned_array(neurons, np.int32)
    host_score = pinned_array(templates, np.float32)
    if packed:
        from tm_online_cusparse import pack_active_frame

        host_indices = pinned_array(neurons, np.int32)
        host_values = pinned_array(neurons, np.int32)
        host_indices.fill(0)
        host_values.fill(0)
    with stream:
        reversed_weights, weights_sum, weights_var, partials, history, totals = make_state(weights, fused)
        frame = cp.empty(neurons, dtype=cp.int32)
        active = cp.empty(neurons, dtype=cp.int32)
        active_count = cp.empty(1, dtype=cp.int32)
        scores = cp.zeros(templates, dtype=cp.float32)
        dots = cp.empty((windows, templates), dtype=cp.int32)
        if use_graph:
            tick_device = cp.zeros(1, dtype=cp.int32)
            if variant == "cusparse_graph":
                from tm_online_cusparse import OnlineSpMM

                library = OnlineSpMM(binned, weights, pinned_array, stream)
                library.indices_host[:] = np.arange(neurons, dtype=np.int32)
                library.values_host.fill(0)
                library_kernel = kernels["library_f32" if library.dtype == np.float32 else "library_f64"]
            elif tiled:
                tiled_weights = (cp.ascontiguousarray(reversed_weights.transpose(1, 2, 0))
                                 if transposed else reversed_weights)
                tiled_kernel = kernels["tiled_online_frame" if transposed else "tiled_online_frame_original"]
                grid = ((width + DELAY_TILE - 1) // DELAY_TILE,
                        (templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE)
            graph_args = (frame, reversed_weights, gpu_neurons, gpu_width, gpu_templates, np.int32(0), np.int32(0),
                          tick_device, history, totals, weights_sum, weights_var, partials, dots, scores)
            update_state = (gpu_neurons, gpu_width, gpu_templates, tick_device, history, totals,
                            weights_sum, weights_var, partials, dots, scores)

            def submit_frame(count):
                if library is not None:
                    library.submit(count)
                    library_kernel((templates,), (THREADS,), (frame, library.increments, *update_state))
                elif packed:
                    if count:
                        for device, host in ((active, host_indices), (frame, host_values)):
                            cp.cuda.runtime.memcpyAsync(device.data.ptr, host.ctypes.data, count * host.itemsize,
                                                        cp.cuda.runtime.memcpyHostToDevice, stream.ptr)
                    kernels["packed_online_frame"]((templates,), (THREADS,),
                        (frame, active, np.int32(count), reversed_weights, *update_state))
                elif tiled:
                    tiled_kernel(grid, (THREADS,), (frame, tiled_weights, *update_state), shared_mem=shared_bytes)
                elif variant == "split_dense_graph":
                    for stage in ("dense_graph_stats", "dense_graph_dots", "dense_graph_score"):
                        kernels[stage]((templates,), (THREADS,), graph_args)
                else:
                    kernels[variant]((templates,), (THREADS,), graph_args, shared_mem=shared_bytes)

            # Resolve CUDA and library launches before capture.
            frame.fill(0)
            submit_frame(1 if library is not None or packed else 0)
            kernels["advance_tick"]((1,), (1,), (tick_device,))
            for state_array in (tick_device, history, totals, partials, scores):
                state_array.fill(0)
    stream.synchronize()

    if use_graph:
        graphs = []
        host_frame.fill(0)
        with stream:
            for count in range(neurons + 1 if library is not None or packed else 1):
                stream.begin_capture()
                if not packed:
                    cp.cuda.runtime.memcpyAsync(frame.data.ptr, host_frame.ctypes.data, frame.nbytes,
                                                cp.cuda.runtime.memcpyHostToDevice, stream.ptr)
                submit_frame(count)
                kernels["advance_tick"]((1,), (1,), (tick_device,))
                cp.cuda.runtime.memcpyAsync(host_score.ctypes.data, scores.data.ptr, scores.nbytes,
                                            cp.cuda.runtime.memcpyDeviceToHost, stream.ptr)
                graphs.append(stream.end_capture())
                # Instantiate every graph before timing, including rare active counts.
                tick_device.fill(0)
                graphs[-1].launch(stream)
            for state_array in (tick_device, history, totals, partials, scores):
                state_array.fill(0)
        stream.synchronize()

    host_scores = np.empty((windows, templates), dtype=np.float32)
    timestamps = np.empty((windows, 3), dtype=np.int64)
    interval_ns = int(interval_ms * 1_000_000) if interval_ms is not None else None
    if profile:
        cp.cuda.profiler.start()
    epoch = perf_counter_ns()
    with stream:
        for tick in range(len(binned)):
            slot = np.int32(tick % width)
            window = tick - width + 1
            target = wait_for_frame(epoch, tick, interval_ns, spin_us)

            start = perf_counter_ns()
            if profile:
                cp.cuda.nvtx.RangePush("prepare_host_frame")
            if packed:
                count = pack_active_frame(binned[tick], host_indices, host_values)
            else:
                np.copyto(host_frame, binned[tick])
                count = library.pack(host_frame) if library is not None else 0
            if profile:
                cp.cuda.nvtx.RangePop()
            if use_graph:
                graphs[count].launch(stream)
            elif fused:
                frame.set(host_frame, stream=stream)
                kernels[variant]((templates,), (THREADS,),
                    (frame, reversed_weights, gpu_neurons, gpu_width, gpu_templates, slot, np.int32(window),
                     frame, history, totals, weights_sum, weights_var, partials, dots, scores),
                    shared_mem=shared_bytes)
            else:
                frame.set(host_frame, stream=stream)
                kernels["ingest_frame"]((1,), (1,),
                    (frame, gpu_neurons, gpu_width, slot, sparse, active, active_count, history, totals))
                kernels["update_partials"](((width + THREADS - 1) // THREADS, templates), (THREADS,),
                    (frame, reversed_weights, active, active_count, gpu_neurons, gpu_width, slot, sparse, partials))
                kernels["finish_frame"]((1,), (32,),
                    (gpu_templates, gpu_width, gpu_neurons, slot, np.int32(window), weights_sum,
                     weights_var, totals, partials, dots, scores))
            if window >= 0 and not use_graph:
                scores.get(out=host_score, stream=stream, blocking=False)
            stream.synchronize()
            done = perf_counter_ns()

            if window >= 0:
                host_scores[window] = host_score
                timestamps[window] = target or 0, start, done
    if profile:
        cp.cuda.profiler.stop()
    # Dot products are used for validation, and this bulk copy is outside all frame timings.
    return dots.get().T, host_scores.T, format_frame_timings(timestamps, interval_ns)


def replay_cpu(inner, binned, weights, threads, bin_width, interval_ms=None, spin_us=0):
    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    ids = np.arange(neurons, dtype=np.uint32)
    cpu_weights = np.ascontiguousarray(weights.transpose(0, 2, 1), dtype=np.uint32)
    c1 = np.full(templates, width * neurons, dtype=np.float32)
    sums = weights.sum(axis=(1, 2), dtype=np.int64)
    c2 = sums.astype(np.float32)
    squares = np.square(weights, dtype=np.int64).sum(axis=(1, 2), dtype=np.int64)
    c3 = (width * neurons * squares - sums ** 2).astype(np.float32)
    spike_hist = np.zeros((neurons, width + 1), dtype=np.uint32)
    dots_hist = np.zeros((templates, width), dtype=np.uint)
    s1 = np.zeros(templates, dtype=np.uint)
    s2 = np.zeros(1, dtype=np.uint32)
    s3 = np.zeros(1, dtype=np.uint32)
    scores = np.empty((templates, windows), dtype=np.float32)
    dots = np.empty((templates, windows), dtype=np.int32)

    timestamps = np.empty((windows, 3), dtype=np.int64)
    interval_ns = int(interval_ms * 1_000_000) if interval_ms is not None else None
    epoch = perf_counter_ns()
    for tick in range(len(binned)):
        window = tick - width + 1
        target = wait_for_frame(epoch, tick, interval_ns, spin_us)
        start = perf_counter_ns()
        events = np.repeat(ids, binned[tick])
        inner(events, spike_hist, dots_hist, cpu_weights, c1, c2, c3, s1, s2, s3, scores,
              tick, templates, neurons, bin_width, width, threads)
        done = perf_counter_ns()
        if window >= 0:
            dots[:, window] = s1
            timestamps[window] = target or 0, start, done
    return dots, scores, format_frame_timings(timestamps, interval_ns)


def load_native_cpu(path):
    frame = ctypes.CDLL(str(path.resolve())).tm_cpu_frame
    frame.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6
    frame.restype = None
    return frame


def load_cpu_tail(path):
    replay = ctypes.CDLL(str(path.resolve())).tm_cpu_tail_replay
    replay.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 4 + [ctypes.c_int64] * 2 + [ctypes.c_int]
    replay.restype = None
    return replay


def native_state(weights):
    templates, width, neurons = weights.shape
    reversed_weights = np.ascontiguousarray(weights[:, ::-1, :].transpose(0, 2, 1))
    active = np.empty(neurons, dtype=np.int32)
    history = np.zeros(2 * width, dtype=np.int64)
    totals = np.zeros(2, dtype=np.int64)
    weight_sum = weights.sum(axis=(1, 2), dtype=np.int64)
    squares = np.square(weights, dtype=np.int64).sum(axis=(1, 2), dtype=np.int64)
    weight_variance = neurons * width * squares - weight_sum ** 2
    partials = np.zeros((templates, width), dtype=np.int32)
    frame_dots = np.empty(templates, dtype=np.int32)
    frame_scores = np.empty(templates, dtype=np.float32)
    return reversed_weights, active, history, totals, weight_sum, weight_variance, partials, frame_dots, frame_scores


def replay_cpu_native(step, binned, weights, threads, interval_ms=None, spin_us=0):
    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    state = native_state(weights)
    frame_dots, frame_scores = state[-2:]
    state_pointers = tuple(a.ctypes.data for a in state)
    dots = np.empty((windows, templates), dtype=np.int32)
    scores = np.empty((windows, templates), dtype=np.float32)

    timestamps = np.empty((windows, 3), dtype=np.int64)
    interval_ns = int(interval_ms * 1_000_000) if interval_ms is not None else None
    epoch = perf_counter_ns()
    for tick in range(len(binned)):
        window = tick - width + 1
        target = wait_for_frame(epoch, tick, interval_ns, spin_us)
        start = perf_counter_ns()
        step(binned[tick].ctypes.data, *state_pointers, neurons, width, templates, tick % width, window >= 0, threads)
        done = perf_counter_ns()
        if window >= 0:
            dots[window] = frame_dots
            scores[window] = frame_scores
            timestamps[window] = target or 0, start, done
    return dots.T, scores.T, format_frame_timings(timestamps, interval_ns)


CPU_TAIL_MODES = {"cpu_tail_dense": 0, "cpu_tail_sparse": 1, "cpu_tail_compact": 2,
                  "cpu_tail_resident_pair": 3}


def replay_cpu_tail(replay, binned, weights, variant, interval_ms=None, spin_us=0):
    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    dots = np.empty((windows, templates), dtype=np.int32)
    scores = np.empty((windows, templates), dtype=np.float32)
    timestamps = np.empty((windows, 3), dtype=np.int64)
    state = native_state(weights)
    weight_sum = state[4]
    interval_ns = int(interval_ms * 1_000_000) if interval_ms is not None else None
    mode = CPU_TAIL_MODES[variant]
    if mode == 3 and templates < 2:
        mode = 2
    if mode >= 2:
        # Every partial is bounded by the sum of one template times the maximum input count.
        limit = np.iinfo(np.uint16).max
        if (width * templates > limit + 1 or int(weights.max()) > limit
                or int(binned.max()) * int(weight_sum.max()) > limit):
            mode = 4 if mode == 3 else 1
    arrays = (binned, *state, dots, scores, timestamps)
    replay(*(a.ctypes.data for a in arrays), len(binned), neurons, width, templates,
           interval_ns or 0, spin_us * 1000, mode)
    return dots.T, scores.T, format_frame_timings(timestamps, interval_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "cpu", "cpu_native", "online_compare"), default="cuda")
    parser.add_argument("--cpu-native-library", type=Path)
    parser.add_argument("--gpu-variants", nargs="+", choices=(*VARIANTS, *EXPERIMENTAL_GPU_VARIANTS), default=VARIANTS)
    parser.add_argument("--compare-selected", action="store_true",
                        help="Use the selected CPU thread counts and GPU variants in online_compare")
    parser.add_argument("--cpu-tail-variants", nargs="+", choices=CPU_TAIL_MODES,
                        default=[], help="Add native low-latency CPU variants to online_compare")
    parser.add_argument("--cpu-threads", nargs="+", type=int, default=[1])
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--paced", action="store_true", help="Schedule frames at their original bin interval")
    parser.add_argument("--spin-us", type=int, default=0, help="Busy-wait only this long at the end of each paced wait")
    parser.add_argument("--persistent-poll-ns", type=int, default=800)
    parser.add_argument("--persistent-delay-tile", type=int, default=DELAY_TILE)
    parser.add_argument("--profile-replay", action="store_true", help="Mark a single measured CUDA replay for Nsight")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.spin_us < 0 or (args.spin_us and not args.paced):
        parser.error("--spin-us must be nonnegative and may only be used with --paced")
    if not 0 <= args.persistent_poll_ns <= 1_000_000 or not 1 <= args.persistent_delay_tile <= 2**31 - 1:
        parser.error("persistent poll must be in [0, 1000000] ns and delay tile must be a positive int32")
    if args.profile_replay and (args.backend != "cuda" or args.repeats != 1
                                or len(args.cases) != 1 or len(args.gpu_variants) != 1):
        parser.error("--profile-replay requires one CUDA case, one variant and --repeats 1")
    if args.backend in ("cpu_native", "online_compare") and args.cpu_native_library is None:
        parser.error(f"{args.backend} requires --cpu-native-library")
    if args.backend == "online_compare" and (int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) < 2
                                             or len(os.sched_getaffinity(0)) < 2):
        parser.error("online_compare requires at least two allocated CPU cores")
    if args.compare_selected and args.backend != "online_compare":
        parser.error("--compare-selected requires online_compare")
    if args.cpu_tail_variants and not args.compare_selected:
        parser.error("--cpu-tail-variants requires --compare-selected")
    if args.compare_selected:
        available = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), len(os.sched_getaffinity(0)))
        if any(not 1 <= threads <= available for threads in args.cpu_threads):
            parser.error(f"CPU thread count must be in [1, {available}]")

    by_name = {case["case"]: case for case in json.loads((args.prepared / "cases.json").read_text())}
    provenance = {"arguments": vars(args), "hostname": socket.gethostname(), "python": sys.version.split()[0],
                  "numpy": np.__version__, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                  "cpu_affinity": sorted(os.sched_getaffinity(0)), "sources": {}}
    source_paths = [Path(__file__)]
    if args.backend in ("cuda", "online_compare"):
        import cupy as cp

        kernels = load_stream_kernels()
        if args.compare_selected:
            variants = tuple(dict.fromkeys([*(f"cpu_native_{threads}" for threads in args.cpu_threads),
                                             *args.cpu_tail_variants, *args.gpu_variants]))
        else:
            variants = ONLINE_VARIANTS if args.backend == "online_compare" else args.gpu_variants
        gpu_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
        provenance["gpu"] = gpu_name.decode() if isinstance(gpu_name, bytes) else gpu_name
        provenance["cupy"] = cp.__version__
        provenance["cuda_driver_version"] = cp.cuda.runtime.driverGetVersion()
        source_paths.append(SOURCE / "tm_streaming.cu")
        if any(v in variants for v in ("cusparse_graph", "packed_sparse_graph")):
            source_paths.append(SOURCE / "tm_online_cusparse.py")
        if any(variant.startswith("persistent_") for variant in variants):
            from tm_online_persistent import load_mailbox, replay_persistent

            if args.cpu_native_library is None:
                parser.error("persistent GPU paths require --cpu-native-library for the host mailbox")
            if args.profile_replay:
                parser.error("--profile-replay supports the graph and direct-launch GPU paths")
            mailbox = load_mailbox(args.cpu_native_library)
            source_paths.extend(SOURCE / name for name in ("tm_online_persistent.py", "tm_online_mailbox.cpp"))
        if args.backend == "online_compare":
            native_step = load_native_cpu(args.cpu_native_library)
            if args.cpu_tail_variants:
                native_replay = load_cpu_tail(args.cpu_native_library)
            source_paths.append(SOURCE / "tm_streaming_cpu.cpp")
            provenance["openmp"] = {name: os.environ.get(name) for name in
                                    ("OMP_DYNAMIC", "OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY")}
        print(f"{args} | GPU {provenance['gpu']}")
    else:
        available = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")), len(os.sched_getaffinity(0)))
        if any(threads < 1 or threads > available for threads in args.cpu_threads):
            parser.error(f"CPU thread count must be in [1, {available}]")
        provenance["openmp"] = {
            name: os.environ.get(name)
            for name in ("OMP_DYNAMIC", "OMP_WAIT_POLICY", "OMP_PLACES", "OMP_PROC_BIND",
                         "GOMP_SPINCOUNT", "GOMP_CPU_AFFINITY")
        }
        if args.backend == "cpu":
            sys.path.insert(0, str(args.output / "cpu_build"))
            import correlate
            source_paths.append(args.output / "cpu_build" / "correlate.pyx")
        else:
            native_step = load_native_cpu(args.cpu_native_library)
            source_paths.append(SOURCE / "tm_streaming_cpu.cpp")
        cpu_threads = {f"{args.backend}_{n}": n for n in args.cpu_threads}
        variants = tuple(cpu_threads)
        print(args)
    for path in source_paths:
        provenance["sources"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "run_metadata.json").write_text(json.dumps(provenance, default=str, indent=2) + "\n")
    with ((args.output / "timings.csv").open("w", newline="") as raw,
          (args.output / "summary.csv").open("w", newline="") as summary,
          (args.output / "replay_resources.csv").open("w", newline="") as resources):
        fields = ("case", "bin_ms", "retention_pct", "variant", "paced", "spin_us")
        metrics = ("window", "service_us", "arrival_to_score_us", "host_start_lag_us", "deadline_missed")
        raw_csv = csv.DictWriter(raw, fieldnames=(*fields, "repeat", *metrics))
        sum_csv = csv.DictWriter(summary, fieldnames=(*fields, "samples", "p50_service_us", "p95_service_us",
                                                    "p99_service_us", "max_service_us", "p99_arrival_to_score_us",
                                                    "p999_arrival_to_score_us", "max_arrival_to_score_us",
                                                    "p99_host_start_lag_us", "missed_deadlines"))
        resource_csv = csv.DictWriter(resources, fieldnames=(*fields, "repeat", "replay_wall_ms", "replay_cpu_ms"))
        raw_csv.writeheader()
        sum_csv.writeheader()
        resource_csv.writeheader()
        for name in args.cases:
            case = by_name[name]
            if args.spin_us >= case["bin_ms"] * 1000:
                parser.error("--spin-us must be less than each selected bin width")
            case_labels = {"case": name, "bin_ms": case["bin_ms"], "retention_pct": case["retention_pct"],
                           "paced": args.paced, "spin_us": args.spin_us}
            binned, weights, expected_dot, expected = load_case(args.prepared, name)
            samples = {variant: [] for variant in variants}
            for iteration in range(args.repeats + 1):
                order = variants if iteration % 2 == 0 else variants[::-1]
                if args.backend == "online_compare" and iteration:
                    shift = (iteration - 1) % len(variants)
                    order = variants[shift:] + variants[:shift]
                    if (iteration - 1) // len(variants) % 2:
                        order = order[::-1]
                for variant in order:
                    interval = case["bin_ms"] if args.paced and iteration > 0 else None
                    cpu_start = process_time_ns()
                    wall_start = perf_counter_ns()
                    if args.backend == "online_compare" and variant.startswith("cpu_native_"):
                        threads = int(variant.rsplit("_", 1)[-1])
                        dot, scores, timings = replay_cpu_native(native_step, binned, weights, threads,
                                                                 interval, args.spin_us)
                    elif variant in args.cpu_tail_variants:
                        dot, scores, timings = replay_cpu_tail(native_replay, binned, weights, variant,
                                                               interval, args.spin_us)
                    elif args.backend in ("cuda", "online_compare") and variant.startswith("persistent_"):
                        dot, scores, timings = replay_persistent(kernels, binned, weights, variant, mailbox,
                                                                  interval, args.spin_us, args.persistent_poll_ns,
                                                                  args.persistent_delay_tile)
                    elif args.backend in ("cuda", "online_compare"):
                        dot, scores, timings = replay_gpu(kernels, binned, weights, variant, interval, args.spin_us,
                                                          profile=args.profile_replay and iteration > 0)
                    elif args.backend == "cpu":
                        dot, scores, timings = replay_cpu(correlate.template_matching_cpu_sparse_inner,
                                                          binned, weights, cpu_threads[variant], case["bin_ms"],
                                                          interval, args.spin_us)
                    else:
                        dot, scores, timings = replay_cpu_native(native_step, binned, weights, cpu_threads[variant],
                                                                 interval, args.spin_us)
                    wall_ms = (perf_counter_ns() - wall_start) / 1e6
                    cpu_ms = (process_time_ns() - cpu_start) / 1e6
                    np.testing.assert_array_equal(dot, expected_dot, err_msg=f"{name} {variant} dot")
                    np.testing.assert_allclose(scores, expected, rtol=5e-5, atol=5e-8, equal_nan=True,
                                               err_msg=f"{name} {variant} scores")
                    if iteration > 0:
                        samples[variant].extend(timings)
                        labels = {**case_labels, "variant": variant, "repeat": iteration}
                        raw_csv.writerows({**labels, **timing} for timing in timings)
                        resource_csv.writerow({**labels, "replay_wall_ms": wall_ms, "replay_cpu_ms": cpu_ms})
                        if args.backend == "online_compare":
                            raw.flush()
                            resources.flush()
                            print(f"Validated {name} {variant} repeat {iteration}")
            for variant, readings in samples.items():
                service = [t["service_us"] for t in readings]
                arrivals = [t["arrival_to_score_us"] for t in readings] if args.paced else []
                p50, p95, p99 = np.percentile(service, (50, 95, 99))
                sum_csv.writerow({**case_labels, "variant": variant, "samples": len(readings),
                                  "p50_service_us": p50, "p95_service_us": p95, "p99_service_us": p99,
                                  "max_service_us": max(service),
                                  "p99_arrival_to_score_us": np.percentile(arrivals, 99) if arrivals else "",
                                  "p999_arrival_to_score_us": np.percentile(arrivals, 99.9) if arrivals else "",
                                  "max_arrival_to_score_us": max(arrivals) if arrivals else "",
                                  "p99_host_start_lag_us": np.percentile([t["host_start_lag_us"] for t in readings], 99) if arrivals else "",
                                  "missed_deadlines": sum(t["deadline_missed"] for t in readings) if arrivals else ""})
                print(f"Validated {name} {variant}: service p50 {p50:.1f} us, p99 {p99:.1f} us")
            raw.flush()
            summary.flush()
            resources.flush()


if __name__ == "__main__":
    main()
