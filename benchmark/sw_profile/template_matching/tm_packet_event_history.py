"""Carry packed event positions across online packet boundaries."""

import numpy as np

from run_tm_streaming import pinned_array


class PacketEventHistory:
    def __init__(self, rows, neurons):
        self.neurons = neurons
        self.max_events = rows * neurons
        self.boundary_capacity = rows + 1  # Keep the boundary preceding the oldest bin.
        self.ring = np.empty(2 * self.max_events, dtype=np.int64)
        self.cumulative = np.empty(2 * self.boundary_capacity, dtype=np.int64)
        self.host_events = pinned_array(self.max_events, np.int32)
        self.host_boundaries = pinned_array(rows, np.int32)
        self.host_events.fill(0)
        self.host_boundaries.fill(0)
        self.cursor = 0

    def append(self, frame, tick):
        positions = np.flatnonzero(frame) + tick * self.neurons
        start = self.cursor % self.max_events
        count = len(positions)
        if count:
            first = min(count, self.max_events - start)
            self.ring[start:start + first] = positions[:first]
            mirror = start + self.max_events
            self.ring[mirror:mirror + first] = positions[:first]
            if first < count:
                tail = count - first
                self.ring[:tail] = positions[first:]
                self.ring[self.max_events:self.max_events + tail] = positions[first:]
        self.cursor += count
        slot = tick % self.boundary_capacity
        self.cumulative[slot] = self.cursor
        self.cumulative[slot + self.boundary_capacity] = self.cursor

    def prepare(self, first, rows):
        base = int(self.cumulative[(first - 1) % self.boundary_capacity]) if first else 0
        slot = first % self.boundary_capacity
        np.subtract(self.cumulative[slot:slot + rows], base, out=self.host_boundaries[:rows],
                    casting="unsafe")
        count = self.cursor - base
        start = base % self.max_events
        np.subtract(self.ring[start:start + count], first * self.neurons, out=self.host_events[:count],
                    casting="unsafe")
        return count
