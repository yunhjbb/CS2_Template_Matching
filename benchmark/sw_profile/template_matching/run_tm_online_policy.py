"""Compare causal score schedules with the existing CPU and GPU kernels."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from run_tm_streaming import (
    DELAY_TILE,
    SOURCE,
    TEMPLATE_TILE,
    THREADS,
    load_case,
    load_native_cpu,
    load_stream_kernels,
    make_state,
    native_state,
    pinned_array,
    wait_for_frame,
)


DEFAULT_VARIANTS = ("cpu_eager", "cpu_grouped", "dense_grouped", "sparse_grouped")
VARIANTS = (*DEFAULT_VARIANTS, "dense_eager", "sparse_eager", "cpu_query", "dense_query", "sparse_query")


def score_groups(total, width, size):
    # Anchor all schedules at the first valid score and deliver any final remainder.
    for start, end in ((0, width), (width, total)):
        for offset in range(start, end, size):
            yield offset, min(offset + size, end)


class CpuReplay:
    def __init__(self, step, weights, size, threads, eager):
        self.step, self.threads, self.eager = step, threads, eager
        self.templates, self.width, self.neurons = weights.shape
        self.frames = np.empty((size, self.neurons), dtype=np.int32)
        self.state = native_state(weights)
        self.pointers = tuple(array.ctypes.data for array in self.state)
        self.score = self.state[-1]

    def ingest(self, frame, offset, tick, last):
        if self.eager:
            self.update(frame, tick, last and tick >= self.width - 1)
        else:
            self.frames[offset] = frame

    def update(self, frame, tick, ready):
        self.step(frame.ctypes.data, *self.pointers, self.neurons, self.width, self.templates,
                  tick % self.width, ready, self.threads)

    def submit(self, start, stop):
        if not self.eager:
            for offset, tick in enumerate(range(start, stop)):
                self.update(self.frames[offset], tick, tick == stop - 1 and tick >= self.width - 1)

    def dots(self, windows):
        return self.recorded_dots.T

    def start(self, outputs):
        self.recorded_dots = np.empty((outputs, self.templates), dtype=np.int32)

    def record(self, index):
        self.recorded_dots[index] = self.state[-2]


class GpuReplay:
    def __init__(self, kernels, weights, sizes, windows, tiled, eager):
        import cupy as cp

        self.stream = cp.cuda.Stream(non_blocking=True)
        self.eager = eager
        templates, width, neurons = weights.shape
        dimensions = tuple(map(np.int32, (neurons, width, templates)))
        size = max(sizes)
        self.frames = pinned_array(size * neurons, np.int32).reshape(size, neurons)
        self.score = pinned_array(templates, np.float32)
        self.frames.fill(0)
        self.graphs = {}
        with self.stream:
            layout, weight_sum, weight_var, partials, history, totals = make_state(weights, fused=True)
            device_frames = cp.zeros((size, neurons), dtype=cp.int32)
            tick = cp.zeros(1, dtype=cp.int32)
            device_score = cp.zeros(templates, dtype=cp.float32)
            self.device_dots = cp.empty((max(windows, size), templates), dtype=cp.int32)
            if tiled:
                layout = cp.ascontiguousarray(layout.transpose(1, 2, 0))
                grid = ((width + DELAY_TILE - 1) // DELAY_TILE, (templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE)
                kernel = kernels["tiled_online_frame"]
                shared = (neurons + 4) * np.dtype(np.int32).itemsize
                prefix = dimensions
            else:
                grid = (templates,)
                kernel = kernels["dense_graph"]
                shared = 0
                prefix = (*dimensions, np.int32(0), np.int32(0))
            tail = (tick, history, totals, weight_sum, weight_var, partials, self.device_dots, device_score)

            def step(index):
                kernel(grid, (THREADS,), (device_frames[index], layout, *prefix, *tail), shared_mem=shared)
                kernels["advance_tick"]((1,), (1,), (tick,))

            def clear_state():
                for array in (tick, history, totals, partials, device_score):
                    array.fill(0)

            step(0)
            if eager:
                plans = {(offset, 1, offset == count - 1)
                         for count in sizes for offset in range(count)}
            else:
                plans = {(0, count, True) for count in sizes}
            for offset, count, publish in sorted(plans):
                clear_state()
                self.stream.begin_capture()
                row_bytes = self.frames.strides[0]
                cp.cuda.runtime.memcpyAsync(device_frames.data.ptr + offset * row_bytes,
                                            self.frames.ctypes.data + offset * row_bytes,
                                            count * row_bytes, cp.cuda.runtime.memcpyHostToDevice,
                                            self.stream.ptr)
                for index in range(offset, offset + count):
                    step(index)
                if publish:
                    cp.cuda.runtime.memcpyAsync(self.score.ctypes.data, device_score.data.ptr, device_score.nbytes,
                                                cp.cuda.runtime.memcpyDeviceToHost, self.stream.ptr)
                graph = self.stream.end_capture()
                self.graphs[offset, count, publish] = graph
                graph.launch(self.stream)
            clear_state()
        self.stream.synchronize()
        # Graph arguments must stay alive for the entire replay.
        self.device_state = (device_frames, layout, *tail)

    def ingest(self, frame, offset, tick, last):
        self.frames[offset] = frame
        if self.eager:
            self.graphs[offset, 1, last].launch(self.stream)

    def submit(self, start, stop):
        if not self.eager:
            self.graphs[0, stop - start, True].launch(self.stream)
        self.stream.synchronize()

    def dots(self, windows):
        return self.device_dots.get()[windows].T

    def start(self, outputs):
        pass

    def record(self, index):
        pass


def replay(engine, binned, width, groups, interval_ns, spin_us):
    # Allocate all measurement storage before the first arrival.
    planned = [(start, stop) for start, stop in groups if stop >= width]
    output = np.empty((len(planned), len(engine.score)), dtype=np.float32)
    timestamps = np.empty((len(planned), 5), dtype=np.int64)
    engine.start(len(planned))
    row = 0
    cpu_start = process_time_ns()
    epoch = perf_counter_ns()
    for start, stop in groups:
        work = 0
        for tick in range(start, stop):
            target = wait_for_frame(epoch, tick, interval_ns, spin_us)
            service_start = perf_counter_ns()
            engine.ingest(binned[tick], tick - start, tick, tick == stop - 1)
            if tick < stop - 1:
                work += perf_counter_ns() - service_start
        engine.submit(start, stop)
        done = perf_counter_ns()
        if stop >= width:
            output[row] = engine.score
            timestamps[row] = stop - width, target or 0, service_start, done, work + done - service_start
            engine.record(row)
            row += 1
    cpu_ms = (process_time_ns() - cpu_start) / 1e6
    return engine.dots(timestamps[:, 0]), output.T, timestamps, cpu_ms


def evaluate_peaks(expected, output, windows, bin_ms, threshold):
    if threshold is None:
        return 0, 0, []
    detected = 0
    total = 0
    delays = []
    for full, sampled in zip(expected, output):
        above = np.isfinite(full) & (full >= threshold)
        limits = np.flatnonzero(np.diff(np.r_[False, above, False]))
        for first, stop in limits.reshape(-1, 2):
            total += 1
            index = np.searchsorted(windows, first)
            if index < len(windows) and windows[index] < stop and sampled[index] >= threshold:
                detected += 1
                delays.append((windows[index] - first) * bin_ms)
    return total, detected, delays


def main():
    import cupy as cp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-library", type=Path, required=True)
    parser.add_argument("--case", default="bin5_original")
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=DEFAULT_VARIANTS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--spin-us", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--unpaced", action="store_true")
    args = parser.parse_args()
    if min(*args.group_sizes, args.repeats, args.threads) < 1 or args.spin_us < 0:
        parser.error("group sizes, repeats and threads must be positive and spin-us must be nonnegative")
    if args.threads > min(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), len(os.sched_getaffinity(0))):
        parser.error("--threads exceeds allocated cores")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    cases = json.loads((args.prepared / "cases.json").read_text())
    case = next((case for case in cases if case["case"] == args.case), None)
    if case is None:
        parser.error(f"unknown prepared case {args.case}")
    bin_ms = case["bin_ms"]
    binned, weights, expected_dots, expected = load_case(args.prepared, args.case)
    _, width, _ = weights.shape
    kernels = load_stream_kernels()
    native = load_native_cpu(args.cpu_library)
    args.output.mkdir(parents=True, exist_ok=True)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    metadata = {"args": vars(args), "node": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"),
                "gpu": device.decode() if isinstance(device, bytes) else device, "cupy": cp.__version__,
                "affinity": sorted(os.sched_getaffinity(0)), "bin_ms": bin_ms,
                "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                    Path(__file__), SOURCE / "run_tm_streaming.py", SOURCE / "tm_streaming.cu",
                    SOURCE / "tm_streaming_cpu.cpp", SOURCE / "tm_online_query.py", SOURCE / "tm_fused_scores.cu")}}
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    timed_interval = None if args.unpaced else bin_ms * 1_000_000
    configs = list(dict.fromkeys((size, variant) for size in args.group_sizes for variant in args.variants))
    samples = {config: [] for config in configs}
    cpu_times = {config: [] for config in configs}
    quality = {}
    raw_fields = ("group_bins", "variant", "repeat", "window", "service_us", "group_work_us",
                  "last_arrival_us", "oldest_arrival_us")
    sum_fields = ("group_bins", "period_ms", "variant", "outputs", "outputs_per_replay", "submissions_per_replay",
                  "scoring_updates_per_replay",
                  "p50_service_us", "p99_service_us", "p999_last_arrival_us", "p99_oldest_arrival_us",
                  "mean_group_work_us", "median_process_cpu_ms", "threshold", "reference_intervals",
                  "detected_intervals", "max_detection_delay_ms")
    with ((args.output / "timings.csv").open("w", newline="") as raw,
          (args.output / "summary.csv").open("w", newline="") as summary):
        writer = csv.DictWriter(raw, fieldnames=raw_fields)
        report = csv.DictWriter(summary, fieldnames=sum_fields)
        writer.writeheader()
        report.writeheader()
        for iteration in range(args.repeats + 1):
            for size, variant in configs if iteration % 2 else reversed(configs):
                groups = tuple(score_groups(len(binned), width, size))
                if variant.endswith("_query"):
                    from tm_online_query import CpuQuery, GpuQuery

                    if variant == "cpu_query":
                        engine = CpuQuery(binned, weights, args.threads)
                    else:
                        engine = GpuQuery(weights, sparse=variant == "sparse_query", verify=iteration == 0)
                elif variant.startswith("cpu"):
                    engine = CpuReplay(native, weights, size, args.threads, eager=variant == "cpu_eager")
                else:
                    engine = GpuReplay(kernels, weights, {stop - start for start, stop in groups},
                                       expected.shape[1], tiled=variant.startswith("sparse"),
                                       eager=variant.endswith("_eager"))
                dots, scores, times, cpu_ms = replay(
                    engine, binned, width, groups, timed_interval if iteration else None, args.spin_us)
                window, target, start, done, work = times.T
                label = f"{args.case} {variant} group={size} repeat={iteration}"
                if dots is not None:
                    np.testing.assert_array_equal(dots, expected_dots[:, window], err_msg=label)
                np.testing.assert_allclose(scores, expected[:, window], rtol=5e-5, atol=5e-8,
                                           equal_nan=True, err_msg=label)
                if not iteration:
                    quality[size, variant] = evaluate_peaks(expected, scores, window, bin_ms, args.threshold)
                    continue
                starts = np.array([max(first, width - 1) for first, stop in groups if stop >= width])
                last = (done - target) / 1000 if timed_interval is not None else np.full(len(times), np.nan)
                oldest = last + (window + width - 1 - starts) * bin_ms * 1000
                metrics = np.column_stack(((done - start) / 1000, work / 1000, last, oldest))
                samples[size, variant].append(metrics)
                cpu_times[size, variant].append(cpu_ms)
                for win, values in zip(window, metrics):
                    writer.writerow(dict(group_bins=size, variant=variant, repeat=iteration, window=win,
                                         **dict(zip(raw_fields[4:], values))))
                raw.flush()
                print(f"Validated {label}: {len(times)} outputs; p50 {np.median(metrics[:, 0]):.1f} us", flush=True)
        for (size, variant), runs in samples.items():
            merged = np.concatenate(runs)
            service, work, last, oldest = merged.T
            total, detected, delays = quality[size, variant]
            if variant.endswith("_query"):
                submissions = updates = len(runs[0])
            else:
                updates = len(binned)
                submissions = (len(binned) if variant.endswith("_eager") else
                               sum(1 for _ in score_groups(len(binned), width, size)))
            report.writerow(dict(group_bins=size, period_ms=size * bin_ms, variant=variant, outputs=len(merged),
                                 outputs_per_replay=len(runs[0]),
                                 submissions_per_replay=submissions, scoring_updates_per_replay=updates,
                                 p50_service_us=np.median(service), p99_service_us=np.percentile(service, 99),
                                 p999_last_arrival_us=np.percentile(last, 99.9) if timed_interval else "",
                                 p99_oldest_arrival_us=np.percentile(oldest, 99) if timed_interval else "",
                                 mean_group_work_us=np.mean(work),
                                 median_process_cpu_ms=np.median(cpu_times[size, variant]),
                                 threshold=args.threshold, reference_intervals=total, detected_intervals=detected,
                                 max_detection_delay_ms=max(delays, default="")))


if __name__ == "__main__":
    main()
