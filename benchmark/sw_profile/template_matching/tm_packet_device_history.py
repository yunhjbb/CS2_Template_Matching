"""Keep online packet event lists and bin boundaries on the device."""

import cupy as cp
import numpy as np

from run_tm_streaming import THREADS


carry_positions = cp.ElementwiseKernel(
    "raw int32 past_events, raw int32 past_offsets, raw int32 fresh_events, raw int32 fresh_offsets, "
    "int32 drop_cells, int32 past_cells, int32 fresh_cells",
    "raw int32 events",
    """
    const int base = past_offsets[drop_cells - 1];
    const int kept = past_offsets[past_cells - 1] - base;
    const int total = kept + fresh_offsets[fresh_cells - 1];
    if (i < kept) {
        events[i] = past_events[base + i] - drop_cells;
    } else if (i < total) {
        events[i] = fresh_events[i - kept] + past_cells - drop_cells;
    }
    """,
    "tm_carry_packet_positions",
)

carry_boundaries = cp.ElementwiseKernel(
    "raw int32 past_offsets, raw int32 fresh_offsets, int32 drop_rows, int32 past_rows, int32 neurons",
    "raw int32 offsets",
    """
    const int base = past_offsets[drop_rows * neurons - 1];
    const int kept_rows = past_rows - drop_rows;
    int count;
    if (i < kept_rows) {
        count = past_offsets[(i + drop_rows + 1) * neurons - 1] - base;
    } else {
        const int kept = past_offsets[past_rows * neurons - 1] - base;
        count = kept + fresh_offsets[(i - kept_rows + 1) * neurons - 1];
    }
    offsets[(i + 1) * neurons - 1] = count;
    """,
    "tm_carry_packet_boundaries",
)


class DeviceEventPlan:
    def __init__(self, data, source, destination, previous_count, new_count, neurons, scatter):
        self.data = data
        self.source = source
        self.events, self.offsets = destination
        self.previous_count = previous_count
        self.neurons = neurons
        self.scatter = scatter
        self.fresh = data[-new_count:] if previous_count else data
        self.mask = cp.empty(self.fresh.size, dtype=cp.bool_)
        if previous_count:
            self.fresh_events = cp.empty(self.fresh.size, dtype=cp.int32)
            self.fresh_offsets = cp.empty_like(self.fresh_events)
        else:
            self.fresh_events, self.fresh_offsets = self.events, self.offsets

    def submit(self):
        cp.not_equal(self.fresh.ravel(), 0, out=self.mask)
        cp.cumsum(self.mask, dtype=cp.int32, out=self.fresh_offsets[:self.fresh.size])
        cells = self.fresh.size
        self.scatter(((cells + THREADS - 1) // THREADS,), (THREADS,),
                     (self.fresh, self.fresh_offsets, np.int32(cells), self.fresh_events))
        if self.previous_count:
            past_events, past_offsets = self.source
            drop = self.previous_count
            retained_rows = len(self.data) - len(self.fresh)
            past_rows = retained_rows + drop
            carry_positions(past_events, past_offsets, self.fresh_events, self.fresh_offsets,
                            np.int32(drop * self.neurons), np.int32(past_rows * self.neurons),
                            np.int32(cells), self.events, size=self.data.size)
            carry_boundaries(past_offsets, self.fresh_offsets, np.int32(drop), np.int32(past_rows),
                             np.int32(self.neurons), self.offsets, size=len(self.data))
