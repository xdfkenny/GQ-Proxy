"""The latest three-axis samples of one phone node, for the single-station (E3WS) fast path.

The engine analyses the vertical axis only; E3WS needs all three components of the last
ten seconds around a pick (7 s before the P arrival + 3 s after it). This keeps them as
the node sends them: int32 micro-m/s^2, at the node's own rate, in contiguous batches.

A rate change, a gap or a new hello resets the ring: what is kept is one continuous run
of samples, so a window is either covered completely or not returned at all.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class AxisRing:
    """A few seconds of x, y, z for one node, addressable by epoch milliseconds."""

    def __init__(self, seconds: float = 20.0) -> None:
        self.seconds = float(seconds)
        self.rate = 0.0
        self.chunks: deque[tuple[int, np.ndarray]] = deque()   # (start_ms, n x 3 int32)
        self._start_ms = 0
        self._end_ms = 0

    def reset(self) -> None:
        self.chunks.clear()
        self.rate = 0.0
        self._start_ms = 0
        self._end_ms = 0

    def extent(self) -> tuple[int, int] | None:
        """(first sample ms, end ms) of what is kept, or None when empty."""
        if not self.chunks:
            return None
        return self._start_ms, self._end_ms

    def add(self, start_ms: int, rate: float, samples: np.ndarray) -> None:
        """One batch: n x 3 samples whose first one is at ``start_ms``, at ``rate`` Hz."""
        rate = float(rate)
        if rate <= 0.0 or len(samples) == 0:
            return
        # The phone reports the measured rate of each batch rounded to 0.01 Hz (100.0, 99.9,
        # 100.1...). That is the same stream, not a rate change: only a real change (a different
        # sensor rate) resets the ring, or every batch would throw away the history.
        if self.rate and abs(rate - self.rate) > max(0.5, self.rate * 0.02):
            self.reset()
        if not self.chunks:
            self.rate = rate
            self._start_ms = int(start_ms)
        self.chunks.append((int(start_ms), np.asarray(samples, dtype=np.int32)))
        self._end_ms = int(start_ms + len(samples) * 1000.0 / rate)
        self._trim()

    def _trim(self) -> None:
        keep_ms = int(self.seconds * 1000.0)
        while len(self.chunks) > 1:
            start_ms, samples = self.chunks[0]
            end_ms = start_ms + len(samples) * 1000.0 / self.rate
            if self._end_ms - end_ms >= keep_ms:
                self.chunks.popleft()
                self._start_ms = int(self.chunks[0][0])
            else:
                break
        if self.chunks:
            self._start_ms = int(self.chunks[0][0])

    def window(self, start_ms: int, end_ms: int):
        """The x, y, z samples covering [start_ms, end_ms), or None if not covered whole.

        Arrays are int32 micro-m/s^2 at ``self.rate``; their first sample is the one nearest
        ``start_ms`` and they are contiguous (the gap guard of the phone server feeds this)."""
        if not self.chunks or self.rate <= 0.0 or end_ms <= start_ms:
            return None
        if start_ms < self._start_ms or end_ms > self._end_ms:
            return None
        wanted = int(round((end_ms - start_ms) * self.rate / 1000.0))
        if wanted <= 0:
            return None
        pieces = []
        for chunk_start, samples in self.chunks:
            chunk_end = chunk_start + len(samples) * 1000.0 / self.rate
            if chunk_end <= start_ms or chunk_start >= end_ms:
                continue
            lo = max(0, int(round((start_ms - chunk_start) * self.rate / 1000.0)))
            hi = min(len(samples), int(round((end_ms - chunk_start) * self.rate / 1000.0)))
            if hi > lo:
                pieces.append(samples[lo:hi])
        if not pieces:
            return None
        whole = np.concatenate(pieces)
        if len(whole) < wanted:                       # a hole inside the range: not usable
            return None
        whole = whole[:wanted]
        return whole[:, 0].copy(), whole[:, 1].copy(), whole[:, 2].copy()
