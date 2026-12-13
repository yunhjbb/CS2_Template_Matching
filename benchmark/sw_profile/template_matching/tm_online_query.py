"""Score only the requested windows using the existing batch kernels."""

import numpy as np

from run_tm_streaming import TEMPLATE_TILE, THREADS, pinned_array


class QueryWindow:
    def __init__(self, weights, extra=0):
        self.templates, self.width, self.neurons = weights.shape
        self.capacity = self.width + extra
        self.history = np.empty((2 * self.capacity, self.neurons), dtype=np.int32)

    def ingest(self, frame, offset, tick, last):
        slot = tick % self.capacity
        self.history[slot] = frame
        self.history[slot + self.capacity] = frame

    def window(self, stop, rows=None):
        rows = self.width if rows is None else rows
        slot = (stop - rows) % self.capacity
        return self.history[slot:slot + rows]


class CpuQuery(QueryWindow):
    def __init__(self, binned, weights, threads):
        super().__init__(weights)
        from threadpoolctl import ThreadpoolController

        # Every intermediate in the chosen floating-point dot remains an exact integer.
        bound = weights[0].size * int(binned.max()) * int(weights.max())
        dtype = np.float32 if bound <= 2**24 else np.float64
        self.matrix = np.ascontiguousarray(weights.reshape(len(weights), -1).T, dtype=dtype)
        flattened = weights.reshape(len(weights), -1)
        self.dimension = flattened.shape[1]
        self.template_sum = flattened.sum(axis=1, dtype=np.int64)
        squares = np.square(flattened, dtype=np.int64).sum(axis=1, dtype=np.int64)
        self.template_variance = self.dimension * squares - self.template_sum**2
        self.score = np.empty(self.templates, dtype=np.float32)
        self.dot = np.empty(self.templates, dtype=np.int32)
        self.blas = ThreadpoolController().limit(limits=threads, user_api="blas")

    def submit(self, start, stop):
        if stop < self.width:
            return
        flat = self.window(stop).ravel()
        active = np.flatnonzero(flat)
        values = flat[active]
        self.dot[:] = values.astype(self.matrix.dtype) @ self.matrix[active]
        moment = values.sum(dtype=np.int64)
        squares = np.square(values, dtype=np.int64).sum(dtype=np.int64)
        numerator = self.dimension * self.dot.astype(np.float64) - self.template_sum * moment
        denominator = self.template_variance.astype(np.float64) * (self.dimension * squares - moment**2)
        self.score.fill(np.nan)
        np.divide(np.square(numerator), denominator, out=self.score, where=denominator > 0)

    def start(self, outputs):
        self.recorded_dots = np.empty((outputs, self.templates), dtype=np.int32)

    def record(self, index):
        self.recorded_dots[index] = self.dot

    def dots(self, windows):
        self.blas.restore_original_limits()
        return self.recorded_dots.T


class GpuQuery(QueryWindow):
    def __init__(self, weights, sparse, verify):
        import cupy as cp

        from run_tm_fusion import load_kernels, prepare_gpu_buffers, submit_template_stats, transposed_weights

        super().__init__(weights)
        self.verify = verify
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pool = cp.cuda.MemoryPool()
        self.upload = pinned_array(self.width * self.neurons, np.int32).reshape(self.width, self.neurons)
        self.upload.fill(0)
        self.score = pinned_array(self.templates, np.float32)
        with self.stream:
            fused = load_kernels("tm_fused_scores.cu", ("template_stats", "scatter_events", "fused_scores",
                                                       "fused_scores_tiled"))
            layout, weight_sum, weight_variance = prepare_gpu_buffers(weights)
            submit_template_stats(fused, layout, weight_sum, weight_variance)
            data = cp.empty(self.upload.shape, dtype=cp.int32)
            dots = cp.empty(self.templates, dtype=cp.int32)
            scores = cp.empty(self.templates, dtype=cp.float32)
            if sparse:
                layout = transposed_weights(layout)
                mask = cp.empty(data.size, dtype=cp.bool_)
                events = cp.empty(data.size, dtype=cp.int32)
                offsets = cp.empty_like(events)
                kernel = fused["fused_scores_tiled"]
                blocks = (self.templates + TEMPLATE_TILE - 1) // TEMPLATE_TILE
            else:
                events = offsets = data
                kernel = fused["fused_scores"]
                blocks = self.templates

            def submit():
                cp.cuda.runtime.memcpyAsync(data.data.ptr, self.upload.ctypes.data, data.nbytes,
                                            cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                if sparse:
                    cp.not_equal(data.ravel(), 0, out=mask)
                    cp.cumsum(mask, dtype=cp.int32, out=offsets)
                    fused["scatter_events"](((data.size + THREADS - 1) // THREADS,), (THREADS,),
                                            (data, offsets, np.int32(data.size), events))
                kernel((1, blocks), (THREADS,),
                       (data, layout, events, offsets, weight_sum, weight_variance,
                        np.int32(self.neurons), np.int32(self.width), np.int32(1),
                        np.int32(self.templates if sparse else 0), dots, scores))
                cp.cuda.runtime.memcpyAsync(self.score.ctypes.data, scores.data.ptr, scores.nbytes,
                                            cp.cuda.runtime.memcpyDeviceToHost, self.stream.ptr)

            # Keep the scan's warm scratch allocations resident through graph replay.
            with cp.cuda.using_allocator(self.pool.malloc):
                submit()
                self.stream.synchronize()
                self.stream.begin_capture()
                submit()
                self.graph = self.stream.end_capture()
            self.graph.launch(self.stream)
        self.stream.synchronize()
        self.dot = dots
        self.device_state = (data, layout, events, offsets, weight_sum, weight_variance, scores,
                             mask if sparse else None)

    def submit(self, start, stop):
        if stop >= self.width:
            np.copyto(self.upload, self.window(stop))
            self.graph.launch(self.stream)
            self.stream.synchronize()

    def start(self, outputs):
        if self.verify:
            self.recorded_dots = np.empty((outputs, self.templates), dtype=np.int32)

    def record(self, index):
        if self.verify:
            self.recorded_dots[index] = self.dot.get()

    def dots(self, windows):
        return self.recorded_dots.T if self.verify else None
