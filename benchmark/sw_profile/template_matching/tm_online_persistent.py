"""Submit one causal bin at a time to resident CUDA blocks."""

from contextlib import contextmanager
import ctypes
from time import perf_counter_ns

import numpy as np

from run_tm_streaming import DELAY_TILE, TEMPLATE_TILE, THREADS, format_frame_timings, make_state, wait_for_frame


@contextmanager
def mapped_array(cp, shape, dtype):
    from cuda.pathfinder import load_nvidia_dynamic_lib

    dtype = np.dtype(dtype)
    size = int(np.prod(shape)) * dtype.itemsize
    runtime = cp.cuda.runtime
    address = runtime.hostAlloc(size, runtime.hostAllocMapped)
    try:
        get_pointer = ctypes.CDLL(load_nvidia_dynamic_lib("cudart").abs_path).cudaHostGetDevicePointer
        get_pointer.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
        get_pointer.restype = ctypes.c_int
        device = ctypes.c_void_p()
        status = get_pointer(ctypes.byref(device), address, 0)
        if status:
            raise RuntimeError(f"cudaHostGetDevicePointer failed with status {status}")
        owner = (ctypes.c_char * size).from_address(address)
        host = np.frombuffer(owner, dtype=dtype).reshape(shape)
        host.fill(0)
        memory = cp.cuda.UnownedMemory(device.value, size, owner)
        array = cp.ndarray(shape, dtype=dtype, memptr=cp.cuda.MemoryPointer(memory, 0))
        yield host, array
    finally:
        runtime.freeHost(address)


def load_mailbox(path):
    library = ctypes.CDLL(str(path.resolve()))
    exchange = library.tm_online_exchange
    exchange.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_int64)
    exchange.restype = ctypes.c_int
    stop = library.tm_online_stop
    stop.argtypes = (ctypes.c_void_p,)
    stop.restype = None
    return exchange, stop


def replay_persistent(kernels, binned, weights, variant, mailbox, interval_ms=None, spin_us=0,
                      poll_ns=800, delay_tile=DELAY_TILE):
    import cupy as cp

    templates, width, neurons = weights.shape
    windows = len(binned) - width + 1
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    sms = int(props["multiProcessorCount"])
    tiled = variant.endswith("_tiled")
    cached = variant in ("persistent_cached_tiled", "persistent_vector_tiled")
    coordinated = "coordinated" in variant or cached
    shared_bytes = (2 * neurons + 4) * np.dtype(np.int32).itemsize
    if tiled:
        groups = (templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE
        maximum_blocks = max(1, sms // groups)
        minimum_tile = (width + maximum_blocks - 1) // maximum_blocks
        delay_tile = min(width, max(delay_tile, minimum_tile))
        if cached:
            if weights.max() > np.iinfo(np.uint8).max:
                raise ValueError("Cached kernel requires template counts that fit in uint8")
            static_bytes = 2 * np.dtype(np.int32).itemsize
            maximum_tile = (int(props["sharedMemPerBlock"]) - shared_bytes - static_bytes) // (neurons * TEMPLATE_TILE)
            if minimum_tile > maximum_tile:
                raise ValueError("Cached template tiles cannot all be resident on this GPU")
            delay_tile = min(delay_tile, maximum_tile)
            shared_bytes += neurons * delay_tile * TEMPLATE_TILE
        grid = ((width + delay_tile - 1) // delay_tile, groups)
    else:
        grid = (templates,)
    blocks = int(np.prod(grid))
    if blocks > sms:
        raise ValueError(f"Persistent replay needs {blocks} resident blocks, GPU has {sms} SMs")

    stream = cp.cuda.Stream(non_blocking=True)
    exchange, stop = mailbox
    acknowledgements = 1 if coordinated else blocks
    idle_cycles = np.uint64(2 * int(props["clockRate"]) * 1000)
    with (mapped_array(cp, (neurons,), np.int32) as (host_frame, incoming),
          mapped_array(cp, (1,), np.uint32) as (host_command, command),
          mapped_array(cp, (acknowledgements,), np.uint32) as (host_completed, completed),
          mapped_array(cp, (templates,), np.float32) as (host_scores, mapped_scores)):
        with stream:
            layout, sums, variance, partials, history, totals = make_state(weights, fused=True)
            if tiled:
                layout = cp.ascontiguousarray(layout.transpose(1, 2, 0),
                                             dtype=cp.uint8 if cached else cp.int32)
            dots = cp.empty((windows, templates), dtype=cp.int32)
            result = cp.empty(templates, dtype=cp.float32)
            device_frame = cp.empty(neurons, dtype=cp.int32)
            device_ticket = cp.zeros(1, dtype=cp.uint32)
            device_completed = cp.zeros(1, dtype=cp.uint32)
        stream.synchronize()
        host_output = np.empty((windows, templates), dtype=np.float32)
        timestamps = np.empty((windows, 3), dtype=np.int64)
        interval_ns = int(interval_ms * 1_000_000) if interval_ms is not None else None
        command_address, completed_address = host_command.ctypes.data, host_completed.ctypes.data
        args = (incoming, command, completed, mapped_scores, device_frame, device_ticket, device_completed,
                layout, np.int32(neurons), np.int32(width),
                np.int32(templates), np.int32(len(binned)), np.int32(delay_tile), idle_cycles,
                np.uint32(poll_ns), history,
                totals, sums, variance, partials, dots, result)

        with stream:
            kernels[variant](grid, (THREADS,), args, shared_mem=shared_bytes)
        try:
            epoch = perf_counter_ns()
            for tick, frame in enumerate(binned):
                target = wait_for_frame(epoch, tick, interval_ns, spin_us)
                start = perf_counter_ns()
                np.copyto(host_frame, frame)
                if not exchange(command_address, completed_address, acknowledgements, tick + 1, 3_000_000_000):
                    raise TimeoutError(f"{variant}: CUDA blocks did not acknowledge bin {tick}")
                done = perf_counter_ns()
                if tick >= width - 1:
                    window = tick - width + 1
                    host_output[window] = host_scores
                    timestamps[window] = target or 0, start, done
        finally:
            stop(command_address)
            stream.synchronize()
    return dots.get().T, host_output.T, format_frame_timings(timestamps, interval_ns)
