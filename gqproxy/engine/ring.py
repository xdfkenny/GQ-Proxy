"""Per-station ring of the ratios GlobalQuake logs for every sample.

BetterAnalysis logs, for each sample, short/long, medium/long and special/long
(Java keeps them as floats) into a ring that holds the last few minutes. The
P-wave picker later walks that ring backwards from an event's trigger.

Times are not stored per entry: every logged run belongs to one record and the
time of its k-th sample is ``record_start + (long)(k * 1000 / fs)``, exactly as
GlobalQuake computes it, so the ring only keeps one small run descriptor per
record.
"""
from __future__ import annotations

import numpy as np


class LogRing:
    def __init__(self, capacity: int, length: int):
        self.length = int(length)
        self.ratio = np.zeros((capacity, self.length), dtype=np.float32)
        self.medium = np.zeros((capacity, self.length), dtype=np.float32)
        self.special = np.zeros((capacity, self.length), dtype=np.float32)
        self.total = np.zeros(capacity, dtype=np.int64)      # entries ever written per station
        self.count = np.zeros(capacity, dtype=np.int64)      # entries still valid (<= length)
        self.runs: list[list[tuple[int, int, int, int]]] = [[] for _ in range(capacity)]

    def resize(self, capacity: int) -> None:
        if capacity <= len(self.total):
            return
        old = len(self.total)
        for name in ("ratio", "medium", "special"):
            arr = getattr(self, name)
            grown = np.zeros((capacity, self.length), dtype=arr.dtype)
            grown[:old] = arr
            setattr(self, name, grown)
        for name in ("total", "count"):
            arr = getattr(self, name)
            grown = np.zeros(capacity, dtype=arr.dtype)
            grown[:old] = arr
            setattr(self, name, grown)
        self.runs += [[] for _ in range(capacity - old)]

    def append(self, stations: np.ndarray, offsets: np.ndarray, ratio: np.ndarray, medium: np.ndarray,
               special: np.ndarray) -> None:
        """Write one block per station. ``ratio`` etc. are (n, maxlen) with one column per sample;
        ``offsets`` says how many columns are valid for each station."""
        n, maxlen = ratio.shape
        if n == 0:
            return
        cols = np.arange(maxlen)
        valid = cols[None, :] < offsets[:, None]
        pos = (self.total[stations][:, None] + cols[None, :]) % self.length
        rows = np.repeat(stations, offsets)
        flat_pos = pos[valid]
        self.ratio[rows, flat_pos] = ratio[valid]
        self.medium[rows, flat_pos] = medium[valid]
        self.special[rows, flat_pos] = special[valid]
        self.total[stations] += offsets
        self.count[stations] = np.minimum(self.count[stations] + offsets, self.length)

    def add_run(self, station: int, abs_start: int, rec_start_ms: int, k0: int, length: int) -> None:
        runs = self.runs[station]
        runs.append((abs_start, rec_start_ms, k0, length))
        # forget runs that have been overwritten
        oldest = self.total[station] - self.count[station]
        while len(runs) > 1 and runs[0][0] + runs[0][3] <= oldest:
            runs.pop(0)

    def oldest(self, station: int) -> int:
        return int(self.total[station] - self.count[station])

    def times(self, station: int, first: int, period_ms: float) -> np.ndarray:
        """Times of entries ``first .. total-1`` of a station (newest run first lookup)."""
        n = int(self.total[station] - first)
        out = np.empty(n, dtype=np.int64)
        filled = n
        for abs_start, rec_start, k0, length in reversed(self.runs[station]):
            if abs_start + length <= first:
                break
            lo = max(abs_start, first)
            hi = min(abs_start + length, first + n)
            if hi <= lo:
                continue
            k = k0 + (np.arange(lo, hi) - abs_start)
            out[lo - first: hi - first] = rec_start + (k * period_ms).astype(np.int64)
            filled -= hi - lo
            if abs_start <= first:
                break
        return out

    def window(self, station: int, period_ms: float):
        """(times, ratio, medium, special) of every valid entry, oldest first."""
        if self.count[station] == 0:
            z = np.zeros(0)
            return z.astype(np.int64), z, z, z
        first = self.oldest(station)
        last = int(self.total[station])
        idx = np.arange(first, last) % self.length
        return (self.times(station, first, period_ms), self.ratio[station, idx].astype(float),
                self.medium[station, idx].astype(float), self.special[station, idx].astype(float))
