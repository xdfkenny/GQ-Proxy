"""Tells when the event loop stopped turning, and what it was doing then.

The loop reads every source, answers the clients and broadcasts the intensities. Whatever
keeps it for more than a moment holds back the reading of every socket at once, and the
biggest servers drop a client that stops reading: IRIS went twice in eighteen minutes on a
healthy machine on 2026-12-09, the second time while every other source was rescanning.

A coroutine counts its wake-ups; a thread watches the counter. When it has not moved for
``STALL_S`` the thread photographs the loop's Python stack and logs where it stands, every
two seconds for as long as it stands there. ``lag_ms()`` gives the worst lateness of a
wake-up since the previous call: what the dashboard shows.
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
import traceback

BEAT_S = 0.2
STALL_S = 1.0


class LoopWatch:
    def __init__(self, log):
        self.log = log
        self._beats = 0
        self._max_lag = 0.0
        self._worst = 0.0
        self._lock = threading.Lock()

    @property
    def worst_ms(self) -> float:
        with self._lock:
            return round(self._worst * 1000, 1)

    def lag_ms(self) -> float:
        """The worst lateness of a wake-up since the last call, in ms."""
        with self._lock:
            value, self._max_lag = self._max_lag, 0.0
        return round(value * 1000, 1)

    async def run(self) -> None:
        """In the loop itself: a wake-up every BEAT_S, as light as a timer."""
        threading.Thread(target=self._watch, args=(threading.get_ident(),),
                         name="loop watch", daemon=True).start()
        while True:
            await asyncio.sleep(BEAT_S)
            self._beats += 1

    def _watch(self, loop_thread: int) -> None:
        seen = self._beats
        moved = time.monotonic()
        reported = 0.0
        while True:
            time.sleep(BEAT_S)
            now = time.monotonic()
            if self._beats != seen:
                seen = self._beats
                lag = max(0.0, now - moved - BEAT_S)
                moved = now
                with self._lock:
                    self._max_lag = max(self._max_lag, lag)
                    self._worst = max(self._worst, lag)
                continue
            stuck = now - moved
            if stuck >= STALL_S and now - reported >= 2.0:
                reported = now
                self.log(f"[loop] {stuck:.1f} s without a wake-up; it stands in: {self._where(loop_thread)}")

    @staticmethod
    def _where(thread: int) -> str:
        frame = sys._current_frames().get(thread)
        if frame is None:
            return "(the loop's frame is gone)"
        names = []
        for item in traceback.extract_stack(frame)[-6:]:
            names.append(f"{item.filename.rsplit('/', 1)[-1]}:{item.lineno} {item.name}")
        return " <- ".join(names)
