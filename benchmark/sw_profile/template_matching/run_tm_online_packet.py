"""Deliver all exact scores in periodic packets using the existing kernels."""

import argparse
from bisect import bisect_left
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from run_tm_online_policy import CpuReplay, score_groups
from tm_online_query import QueryWindow
from run_tm_streaming import SOURCE, load_case, load_native_cpu, pinned_array, wait_for_frame


DEFAULT_VARIANTS = ("cpu_eager", "cpu_grouped", "dense_packet", "sparse_packet")
VARIANTS = (*DEFAULT_VARIANTS, "sparse_carried_packet", "sparse_device_packet", "cpu_blas", "cpu_fft")


class CpuPacket(CpuReplay):
    def __init__(self, step, weights, size, threads, eager):
        super().__init__(step, weights, size, threads, eager)
        self.packet_scores = np.empty((size, self.templates), dtype=np.float32)
        self.packet_dots = np.empty((size, self.templates), dtype=np.int32)
        self.pending = None

    def update_packet(self, frame, offset, tick):
        ready = tick >= self.width - 1
        self.update(frame, tick, ready)
        if ready:
            self.packet_scores[offset] = self.state[-1]
            self.packet_dots[offset] = self.state[-2]

    def ingest(self, frame, offset, tick):
        if self.eager:
            self.update_packet(frame, offset, tick)
        else:
            self.frames[offset] = frame

    def ingest_packet(self, frames, start, stop):
        if self.eager:
            for offset, (frame, tick) in enumerate(zip(frames, range(start, stop))):
                self.update_packet(frame, offset, tick)
        else:
            # An already contiguous host packet can be scored in place.
            self.pending = frames

    def submit(self, start, stop):
        if not self.eager:
            frames = self.frames if self.pending is None else self.pending
            for offset, (frame, tick) in enumerate(zip(frames, range(start, stop))):
                self.update_packet(frame, offset, tick)
            self.pending = None

    def read(self, start, stop):
        valid = slice(max(0, self.width - 1 - start), stop - start)
        return self.packet_scores[valid], self.packet_dots[valid]


class CpuBatchPacket(QueryWindow):
    def __init__(self, binned, weights, size, groups, threads, method):
        super().__init__(weights, extra=size - 1)
        from scipy import fft
        from run_tm_cpu_reference_bench import blas_weights, dot_blas, dot_fft, fft_weights, measure, template_moments

        self.weights = weights
        self.threads = threads
        self.measure = measure
        self.method = dot_blas if method == "cpu_blas" else dot_fft
        dimension = self.width * self.neurons
        moments = template_moments(weights, dimension)
        counts = {stop - max(start, self.width - 1) for start, stop in groups if stop >= self.width}
        if method == "cpu_blas":
            matrix = blas_weights(binned, weights, dimension)
            self.cache = {count: (matrix, *moments) for count in counts}
        else:
            lengths = {count: fft.next_fast_len(2 * self.width + count - 2, real=True) for count in counts}
            spectra = {length: fft_weights(weights, length, threads) for length in set(lengths.values())}
            self.cache = {count: (spectra[length], *moments) for count, length in lengths.items()}

    def ingest(self, frame, offset, tick):
        super().ingest(frame, offset, tick, False)

    def ingest_packet(self, frames, start, stop):
        slot = start % self.capacity
        split = min(len(frames), self.capacity - slot)
        self.history[slot:slot + split] = frames[:split]
        self.history[slot + self.capacity:slot + self.capacity + split] = frames[:split]
        remainder = len(frames) - split
        if remainder:
            self.history[:remainder] = frames[split:]
            self.history[self.capacity:self.capacity + remainder] = frames[split:]

    def submit(self, start, stop):
        if stop >= self.width:
            count = stop - max(start, self.width - 1)
            data = self.window(stop, self.width + count - 1)
            self.packet_dots, self.packet_scores, _, _ = self.measure(
                self.method, data, self.weights, self.threads, self.cache[count])

    def read(self, start, stop):
        return self.packet_scores.T, self.packet_dots.T


class GpuPacket:
    def __init__(self, weights, size, groups, sparse, exact_dots, carry=False, device_carry=False):
        import cupy as cp

        from run_tm_fusion import (TEMPLATE_TILE, THREADS, load_kernels, prepare_gpu_buffers,
                                   submit_template_stats, transposed_weights)

        self.templates, self.width, neurons = weights.shape
        self.event_history = None
        if carry:
            from tm_packet_event_history import PacketEventHistory

            self.event_history = PacketEventHistory(self.width + size - 1, neurons)
        self.prefill = pinned_array(self.width * neurons, np.int32).reshape(self.width, neurons)
        self.arrivals = pinned_array(size * neurons, np.int32).reshape(size, neurons)
        self.prefill.fill(0)
        self.arrivals.fill(0)
        self.host_scores = pinned_array(size * self.templates, np.float32)
        self.exact_dots = exact_dots
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pool = cp.cuda.MemoryPool()
        self.schedule = {}
        self.plans = {}
        with self.stream:
            kernels = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events",
                                                         "fused_scores", "fused_scores_tiled"))
            layout, weight_sum, weight_var = prepare_gpu_buffers(weights)
            submit_template_stats(kernels, layout, weight_sum, weight_var)
            if sparse:
                layout = transposed_weights(layout)
                scorer = kernels["fused_scores_tiled"]
                blocks = (self.templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE
            else:
                scorer = kernels["fused_scores"]
                blocks = self.templates
            histories = [cp.zeros((self.width + size - 1, neurons), dtype=cp.int32) for _ in range(2)]
            if device_carry:
                from tm_packet_device_history import DeviceEventPlan

                histories_of_events = [(cp.empty(history.size, dtype=cp.int32),
                                        cp.zeros(history.size, dtype=cp.int32)) for history in histories]
            previous = None
            for start, stop in groups:
                if stop < self.width:
                    continue
                count = stop - max(start, self.width - 1)
                source, previous_count = previous if previous is not None else (1, 0)
                key = (source, previous_count, count)
                self.schedule[stop] = key
                previous = (1 - source, count)
                if key in self.plans:
                    continue
                data = histories[1 - source][:self.width + count - 1]
                dots = cp.empty((self.templates, count), dtype=cp.int32)
                scores = cp.empty_like(dots, dtype=cp.float32)
                mask = boundaries = event_plan = None
                tiers = (0,)
                if device_carry:
                    event_plan = DeviceEventPlan(data, histories_of_events[source], histories_of_events[1 - source],
                                                 previous_count, count, neurons, kernels["scatter_events"])
                    events, offsets = event_plan.events, event_plan.offsets
                elif sparse:
                    offsets = cp.zeros(data.size, dtype=cp.int32)
                    events = cp.empty_like(offsets)
                    if carry:
                        boundaries = cp.empty(len(data), dtype=cp.int32)
                        tiers = tuple(sorted({min(1 << power, data.size)
                                              for power in range(7, max(7, data.size.bit_length()) + 1)}))
                    else:
                        mask = cp.empty(data.size, dtype=cp.bool_)
                else:
                    events = offsets = data
                row_bytes = data.strides[0]

                def submit(tier):
                    memcpy = cp.cuda.runtime.memcpyAsync
                    if previous_count:
                        retained_bytes = (self.width - 1) * row_bytes
                        if retained_bytes:
                            memcpy(data.data.ptr, histories[source].data.ptr + previous_count * row_bytes,
                                   retained_bytes, cp.cuda.runtime.memcpyDeviceToDevice, self.stream.ptr)
                        memcpy(data.data.ptr + retained_bytes, self.arrivals.ctypes.data, count * row_bytes,
                               cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                    else:
                        memcpy(data.data.ptr, self.prefill.ctypes.data, data.nbytes,
                               cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                    if device_carry:
                        event_plan.submit()
                    elif carry:
                        memcpy(boundaries.data.ptr, self.event_history.host_boundaries.ctypes.data,
                               boundaries.nbytes, cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                        memcpy(events.data.ptr, self.event_history.host_events.ctypes.data,
                               tier * events.itemsize, cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                        # The existing scorer only reads the inclusive end of each bin.
                        offsets.reshape(data.shape)[:, -1] = boundaries
                    elif sparse:
                        cp.not_equal(data.ravel(), 0, out=mask)
                        cp.cumsum(mask, dtype=cp.int32, out=offsets)
                        kernels["scatter_events"](((data.size + THREADS - 1) // THREADS,), (THREADS,),
                                                  (data, offsets, np.int32(data.size), events))
                    scorer((count, blocks), (THREADS,),
                           (data, layout, events, offsets, weight_sum, weight_var,
                            np.int32(neurons), np.int32(self.width), np.int32(count),
                            np.int32(self.templates if sparse else 0), dots, scores))
                    memcpy(self.host_scores.ctypes.data, scores.data.ptr, scores.nbytes,
                           cp.cuda.runtime.memcpyDeviceToHost, self.stream.ptr)

                graphs = []
                with cp.cuda.using_allocator(self.pool.malloc):
                    submit(tiers[0])
                    self.stream.synchronize()
                    for tier in tiers:
                        self.stream.begin_capture()
                        submit(tier)
                        graph = self.stream.end_capture()
                        graph.launch(self.stream)
                        graphs.append(graph)
                self.plans[key] = (tiers, graphs, dots, data, scores, events, offsets, mask, boundaries, event_plan)
        self.stream.synchronize()
        self.device_state = (layout, weight_sum, weight_var, histories)

    def ingest(self, frame, offset, tick):
        if self.event_history is not None:
            self.event_history.append(frame, tick)
        if tick < self.width:
            self.prefill[tick] = frame
        else:
            self.arrivals[offset] = frame

    def ingest_packet(self, frames, start, stop):
        if self.event_history is not None:
            for frame, tick in zip(frames, range(start, stop)):
                self.event_history.append(frame, tick)
        if stop <= self.width:
            self.prefill[start:stop] = frames
        else:
            self.arrivals[:stop - start] = frames

    def submit(self, start, stop):
        if stop >= self.width:
            key = self.schedule[stop]
            tiers, graphs = self.plans[key][:2]
            variant = 0
            if self.event_history is not None:
                rows = self.width + key[-1] - 1
                active = self.event_history.prepare(stop - rows, rows)
                variant = bisect_left(tiers, active)
            graphs[variant].launch(self.stream)
            self.stream.synchronize()

    def read(self, start, stop):
        key = self.schedule[stop]
        count = key[-1]
        scores = self.host_scores[:count * self.templates].reshape(self.templates, count).T
        dots = self.plans[key][2].get().T if self.exact_dots else None
        return scores, dots


def replay(engine, binned, expected_dots, expected, groups, width, interval, spin, spin_when, verify,
           arrivals="periodic"):
    output = np.empty(expected.T.shape, dtype=np.float32)
    dots = np.empty(expected_dots.T.shape, dtype=np.int32) if verify else None
    packets = np.empty((sum(stop >= width for _, stop in groups), 6), dtype=np.int64)
    row = 0
    cpu_start = process_time_ns()
    epoch = perf_counter_ns()
    for start, stop in groups:
        work = 0
        if arrivals == "vector-packet":
            wait_for_frame(epoch, stop - 1, interval, spin if spin_when == "every" or stop >= width else 0)
            first_started = started = perf_counter_ns()
            engine.ingest_packet(binned[start:stop], start, stop)
        else:
            for tick in range(start, stop):
                publish = stop >= width and tick == stop - 1
                arrival = stop - 1 if arrivals == "packet" else tick
                wait_for_frame(epoch, arrival, interval, spin if spin_when == "every" or publish else 0)
                started = perf_counter_ns()
                if tick == start:
                    first_started = started
                engine.ingest(binned[tick], tick - start, tick)
                if tick < stop - 1:
                    work += perf_counter_ns() - started
        engine.submit(start, stop)
        done = perf_counter_ns()
        if stop >= width:
            first = max(start - width + 1, 0)
            end = stop - width + 1
            scores, window_dots = engine.read(start, stop)
            output[first:end] = scores
            if verify:
                dots[first:end] = window_dots
            service_start = started if arrivals == "periodic" else first_started
            packets[row] = first, end, service_start, done, work + done - started, epoch
            row += 1
    cpu_ms = (process_time_ns() - cpu_start) / 1e6
    if verify:
        np.testing.assert_array_equal(dots.T, expected_dots)
    np.testing.assert_allclose(output.T, expected, rtol=5e-5, atol=5e-8, equal_nan=True)
    return packets, cpu_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-library", type=Path, required=True)
    parser.add_argument("--case", default="bin5_original")
    parser.add_argument("--group-sizes", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=DEFAULT_VARIANTS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--spin-us", type=int, default=200)
    parser.add_argument("--spin-when", choices=("every", "publish"), default="every")
    parser.add_argument("--arrivals", choices=("periodic", "packet", "vector-packet"), default="periodic",
                        help="Deliver bins individually, or deliver each packet at its last bin")
    parser.add_argument("--unpaced", action="store_true")
    args = parser.parse_args()
    if min(*args.group_sizes, args.repeats, args.threads) < 1 or args.spin_us < 0:
        parser.error("sizes, repeats and threads must be positive, and spin-us must be nonnegative")
    if args.threads > min(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), len(os.sched_getaffinity(0))):
        parser.error("--threads exceeds allocated cores")
    cases = json.loads((args.prepared / "cases.json").read_text())
    case = next((row for row in cases if row["case"] == args.case), None)
    if case is None:
        parser.error(f"unknown prepared case {args.case}")
    binned, weights, expected_dots, expected = load_case(args.prepared, args.case)
    interval = None if args.unpaced else case["bin_ms"] * 1_000_000
    width = weights.shape[1]
    cpu = load_native_cpu(args.cpu_library)
    args.output.mkdir(parents=True, exist_ok=True)
    device = None
    if any(not variant.startswith("cpu") for variant in args.variants):
        import cupy as cp

        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    metadata = {"args": vars(args), "gpu": device.decode() if isinstance(device, bytes) else device,
                "node": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"),
                "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__), SOURCE / "run_tm_online_policy.py", SOURCE / "run_tm_streaming.py",
                    SOURCE / "tm_fused_scores.cu", SOURCE / "tm_streaming_cpu.cpp",
                    SOURCE / "tm_packet_event_history.py", SOURCE / "tm_packet_device_history.py",
                    SOURCE / "run_tm_cpu_reference_bench.py", SOURCE / "tm_online_query.py")}}
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    configs = list(dict.fromkeys((size, variant) for size in args.group_sizes for variant in args.variants))
    samples = {config: [] for config in configs}
    cpu_times = {config: [] for config in configs}
    raw_fields = ("group_bins", "variant", "repeat", "first_window", "stop_window",
                  "service_us", "group_work_us", "last_arrival_us", "oldest_arrival_us")
    summary_fields = ("group_bins", "period_ms", "variant", "packets_per_replay", "score_frames_per_replay",
                      "p50_service_us", "p99_service_us", "p999_arrival_to_score_us", "p99_oldest_arrival_us",
                      "p999_actual_arrival_to_score_us", "mean_work_us_per_score_frame", "median_process_cpu_ms")
    with ((args.output / "timings.csv").open("w", newline="") as raw,
          (args.output / "summary.csv").open("w", newline="") as summary):
        writer = csv.DictWriter(raw, fieldnames=raw_fields)
        report = csv.DictWriter(summary, fieldnames=summary_fields)
        writer.writeheader()
        report.writeheader()
        for iteration in range(args.repeats + 1):
            for size, variant in configs if iteration % 2 else reversed(configs):
                groups = tuple(score_groups(len(binned), width, size))
                batched_cpu = variant in ("cpu_blas", "cpu_fft")
                if batched_cpu:
                    from threadpoolctl import threadpool_limits

                    limits = threadpool_limits(limits=args.threads, user_api="blas")
                else:
                    limits = nullcontext()
                with limits:
                    if batched_cpu:
                        engine = CpuBatchPacket(binned, weights, size, groups, args.threads, variant)
                    elif variant.startswith("cpu"):
                        engine = CpuPacket(cpu, weights, size, args.threads, variant == "cpu_eager")
                    else:
                        engine = GpuPacket(weights, size, groups, variant.startswith("sparse"), iteration == 0,
                                           carry=variant == "sparse_carried_packet",
                                           device_carry=variant == "sparse_device_packet")
                    times, cpu_ms = replay(engine, binned, expected_dots, expected, groups, width,
                                           interval if iteration else None, args.spin_us, args.spin_when,
                                           iteration == 0, arrivals=args.arrivals)
                if not iteration:
                    continue
                first, end, started, done, work, epoch = times.T
                if interval is None:
                    last = oldest = np.full(len(first), np.nan)
                    ages = actual_ages = np.full(expected.shape[1], np.nan)
                else:
                    last = (done - (epoch + (end + width - 2) * interval)) / 1000
                    oldest = last + (end - first - 1) * interval / 1000
                    emission = np.repeat(done, end - first)
                    arrivals = epoch[0] + (np.arange(expected.shape[1]) + width - 1) * interval
                    ages = (emission - arrivals) / 1000
                    actual_ages = ages if args.arrivals == "periodic" else np.repeat(last, end - first)
                metrics = np.column_stack(((done - started) / 1000, work / 1000, last, oldest))
                samples[size, variant].append((metrics, ages, actual_ages))
                cpu_times[size, variant].append(cpu_ms)
                for lo, hi, vals in zip(first, end, metrics):
                    writer.writerow(dict(group_bins=size, variant=variant, repeat=iteration,
                                         first_window=lo, stop_window=hi, **dict(zip(raw_fields[5:], vals))))
                raw.flush()
                print(f"Validated {variant} group={size} repeat={iteration}: {len(first)} packets, "
                      f"p50 {np.median(metrics[:, 0]):.1f} us", flush=True)
        for (size, variant), runs in samples.items():
            service, work, last, oldest = np.concatenate([metrics for metrics, _, _ in runs]).T
            all_ages = np.concatenate([ages for _, ages, _ in runs])
            actual_ages = np.concatenate([ages for _, _, ages in runs])
            report.writerow(dict(group_bins=size, period_ms=size * case["bin_ms"], variant=variant,
                                 packets_per_replay=len(runs[0][0]), score_frames_per_replay=expected.shape[1],
                                 p50_service_us=np.median(service), p99_service_us=np.percentile(service, 99),
                                 p999_arrival_to_score_us=np.percentile(all_ages, 99.9) if interval else "",
                                 p999_actual_arrival_to_score_us=np.percentile(actual_ages, 99.9) if interval else "",
                                 p99_oldest_arrival_us=np.percentile(oldest, 99) if interval else "",
                                 mean_work_us_per_score_frame=work.sum() / len(all_ages),
                                 median_process_cpu_ms=np.median(cpu_times[size, variant])))


if __name__ == "__main__":
    main()
