"""Where the proxy's memory goes.

    every half hour   a ``[mem]`` line in the log: the resident size, and which types of object
                      gained instances since the line before (a leak that is a Python object is
                      a type that only goes up; numpy arrays and what a C library keeps are not
                      objects and show only as the size climbing with nothing listed)
    SIGUSR2           a census of the objects alive: the types with the most instances, the
                      numpy memory by size, the biggest containers
    SIGUSR1           the census, then tracemalloc for GQPROXY_PROFILE_SECONDS (180 by default)
                      and the lines whose allocations grew the most meanwhile

**SIGUSR1 is refused unless GQPROXY_ALLOW_TRACEMALLOC is set in the environment.** Tracing
every allocation of this process is not a slowdown but a stop: on 2026-12-11 two 180-second
windows each kept the event loop from waking for about 104 seconds. For those two minutes the
proxy read no socket, the biggest servers dropped it, and 2,700 stations were gone until a
restart. The census holds every tracked object in a list for a moment and is harmless; the
half-hourly line walks the objects on a worker thread.
"""
from __future__ import annotations

import collections
import gc
import os
import sys
import threading
import tracemalloc

from .utils import process_memory_mb

TOP = 25
FRAMES = 12


def _label(obj) -> str:
    cls = type(obj)
    module = cls.__module__
    return cls.__name__ if module == "builtins" else f"{module}.{cls.__qualname__}"


def _bucket(size: int) -> str:
    if size < 16:
        return str(size)
    for edge in (64, 256, 1024, 4096, 16384, 65536, 262144, 1 << 20, 1 << 24):
        if size < edge:
            return f"<{edge}"
    return ">=16M"


def _sample(container) -> str:
    """What the first entries of a big list, dict or set look like."""
    try:
        first = next(iter(container))
    except (StopIteration, RuntimeError):
        return ""
    if isinstance(container, dict):
        value = container[first]
        return f"{_label(first)} -> {_label(value)}"
    return _label(first)


def census(top: int = TOP) -> list[str]:
    """Lines: the object types with the most instances, the numpy memory by size, and the
    biggest containers with a hint of what they hold."""
    objects = gc.get_objects()
    counts: collections.Counter = collections.Counter()
    arrays: collections.Counter = collections.Counter()
    array_count = 0
    biggest = []
    for obj in objects:
        kind = type(obj).__name__
        counts[_label(obj)] += 1
        if kind == "ndarray":
            array_count += 1
            arrays[f"{obj.dtype} x {_bucket(obj.size)}"] += obj.nbytes
        elif kind in ("list", "dict", "set"):
            size = len(obj)
            if size >= 20000:
                biggest.append((size, kind, _sample(obj)))
    lines = [f"[mem]   {len(objects):,} objects tracked by the collector, "
             f"{array_count:,} numpy arrays, {sum(arrays.values()) / 2 ** 20:,.0f} MB of array data"]
    for name, count in counts.most_common(top):
        lines.append(f"[mem]   {count:>12,}  {name}")
    lines.append("[mem]   numpy memory:")
    for name, size in arrays.most_common(12):
        lines.append(f"[mem]   {size / 2 ** 20:>10,.1f} MB  {name}")
    lines.append("[mem]   biggest containers:")
    for size, kind, sample in sorted(biggest, reverse=True)[:12]:
        lines.append(f"[mem]   {size:>12,}  {kind} of {sample}")
    return lines


def counts() -> collections.Counter:
    """Instances of every type the collector tracks. A leak that is a Python object is a type
    whose count only goes up; this is what the periodic line compares, so that the log says
    which one without anybody having to look at the right moment."""
    found: collections.Counter = collections.Counter()
    for obj in gc.get_objects():
        found[_label(obj)] += 1
    return found


class MemoryProbe:
    """Runs one thing at a time in its own thread: the proxy's own threads keep running."""

    def __init__(self, log):
        self.log = log
        self._busy = threading.Lock()
        self._seen: collections.Counter | None = None
        self._blocks = 0
        self._state = threading.Lock()

    def growth(self) -> str:
        """For the periodic line: the types that gained the most instances since the last call,
        and how many blocks Python holds more. numpy arrays and anything a C library keeps are
        not objects the collector tracks: when the resident size climbs and nothing is listed
        here, that is where to look."""
        now, blocks = counts(), sys.getallocatedblocks()
        with self._state:
            seen, blocks_before = self._seen, self._blocks
            self._seen, self._blocks = now, blocks
        if seen is None:
            return f"{sum(now.values()):,} objects counted; the next line says what grew"
        grown = sorted(((now[k] - seen.get(k, 0), k) for k in now), reverse=True)
        top = [f"{g:+,} {k}" for g, k in grown if g > 0 and now[k] >= 100][:8]
        return (f"blocks {blocks - blocks_before:+,}; " + (", ".join(top) if top else "no type grew"))

    def census(self, title: str = "census") -> bool:
        return self._start(self._census, title)

    def window(self, seconds: float) -> bool:
        """Census, then tracemalloc for ``seconds`` and the allocation sites that grew.

        Refused unless GQPROXY_ALLOW_TRACEMALLOC is set: see the top of this file."""
        if not os.environ.get("GQPROXY_ALLOW_TRACEMALLOC"):
            self.log("[mem] tracemalloc window refused: on 2026-12-11 a 180 s window stopped the "
                     "event loop for 104 s and the servers dropped the proxy. The census (SIGUSR2) "
                     "and the half-hourly line are safe; set GQPROXY_ALLOW_TRACEMALLOC=1 to insist.")
            return False
        return self._start(self._window, seconds)

    def _start(self, work, *args) -> bool:
        if not self._busy.acquire(blocking=False):
            self.log("[mem] a memory probe is already running")
            return False
        threading.Thread(target=self._run, args=(work, *args), name="memory probe", daemon=True).start()
        return True

    def _run(self, work, *args) -> None:
        try:
            work(*args)
        except Exception as e:  # noqa: BLE001  (a diagnosis must never take the proxy down)
            self.log(f"[mem] probe failed: {e!r}")
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            self._busy.release()

    def _report(self, title: str) -> None:
        resident, footprint = process_memory_mb()
        self.log(f"[mem] {title}: resident {resident:,.0f} MB, with swap {footprint:,.0f} MB\n"
                 + "\n".join(census()))

    def _census(self, title: str) -> None:
        self._report(title)

    def _window(self, seconds: float) -> None:
        self._report(f"window of {seconds:.0f} s starts")
        tracemalloc.start(FRAMES)
        before_resident, before_footprint = process_memory_mb()
        before = tracemalloc.take_snapshot()
        traced_before = tracemalloc.get_traced_memory()[0]
        threading.Event().wait(seconds)
        after = tracemalloc.take_snapshot()
        traced_after = tracemalloc.get_traced_memory()[0]
        after_resident, after_footprint = process_memory_mb()
        tracemalloc.stop()
        grown = after_footprint - before_footprint
        traced = (traced_after - traced_before) / 2 ** 20
        if grown < 8:
            note = "  (too little growth in the window to tell anything: try again later)"
        elif traced < 0.8 * grown:
            note = "  <- most of the growth is not a Python allocation (a C library, or the collector is not tracking it)"
        else:
            note = ""
        self.log(f"[mem] window over: process {grown:+,.1f} MB (the tracer's own bookkeeping included), "
                 f"Python allocations net {traced:+,.1f} MB{note}")
        self.log("[mem]   growth by line (MB, new allocations, file:line):")
        for index, stat in enumerate([s for s in after.compare_to(before, "lineno") if s.size_diff > 0][:TOP]):
            frame = stat.traceback[0]
            location = f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}"
            self.log(f"[mem]   {stat.size_diff / 2 ** 20:>8,.2f}  {stat.count_diff:>+9,}  {location}")
            if index < 8:
                for depth in range(1, min(len(stat.traceback), 6)):
                    frame = stat.traceback[depth]
                    self.log(f"[mem]   {'':>8}             <- {frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}")
        self._report(f"window of {seconds:.0f} s ends")
