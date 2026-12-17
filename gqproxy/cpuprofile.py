"""What the engine's threads spend their time on, sampled on request.

    GET /api/profile?seconds=30     sample the stacks of the engine, locator and loop threads
    GET /api/profile                the last report, as text

A sampling profiler in a hundred lines: a thread photographs the Python stack of each of those
threads fifty times a second and counts where each one stands. It cannot see inside compiled
code (the detector, numpy, ctypes), only the Python line that called it, and it takes the
interpreter for some ten microseconds a shot, so it leaves what it measures almost alone.
Catches like "the cluster pass takes 830 ms with 16,000 events" are answered by this, not by
reading code: on 2026-12-10 the engine's picking fell a minute behind during a sequence and
nothing said which function was responsible.
"""
from __future__ import annotations

import collections
import sys
import threading
import time

INTERVAL_S = 0.02
THREADS = ("gq-engine", "gq-locator", "MainThread")
TOP = 14


def _wanted(name: str) -> bool:
    return name in THREADS


def _in_ours(filename: str) -> bool:
    return "gqproxy" in filename


class CpuProbe:
    def __init__(self, log):
        self.log = log
        self.last = "no profile taken yet"
        self._busy = threading.Lock()

    def start(self, seconds: float) -> bool:
        if not 0 < seconds <= 600:
            raise ValueError("seconds must be 1 to 600")
        if not self._busy.acquire(blocking=False):
            return False
        threading.Thread(target=self._run, args=(float(seconds),), name="cpu probe", daemon=True).start()
        return True

    def _run(self, seconds: float) -> None:
        try:
            report = self._sample(seconds)
            self.last = report
            for line in report.splitlines():
                self.log("[cpu]" + (" " + line if line else ""))
        except Exception as e:  # noqa: BLE001  (a diagnosis must never take the proxy down)
            self.log(f"[cpu] profile failed: {e!r}")
        finally:
            self._busy.release()

    def _sample(self, seconds: float) -> str:
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        own: dict = collections.defaultdict(collections.Counter)
        inclusive: dict = collections.defaultdict(collections.Counter)
        samples = collections.Counter()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for ident, frame in sys._current_frames().items():
                name = names.get(ident)
                if name is None or not _wanted(name):
                    continue
                samples[name] += 1
                seen, top = set(), None
                while frame is not None:
                    code = frame.f_code
                    if _in_ours(code.co_filename):
                        place = f"{code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno} {code.co_name}"
                        if top is None:
                            top = place
                        if place not in seen:
                            seen.add(place)
                            inclusive[name][place] += 1
                    frame = frame.f_back
                own[name][top or "(no line of ours: compiled code or a wait)"] += 1
            time.sleep(INTERVAL_S)
        lines = [f"{seconds:.0f} s sampled, {1 / INTERVAL_S:.0f} times a second"]
        for name in THREADS:
            total = samples[name]
            if not total:
                lines.append(f"{name}: not running")
                continue
            lines.append(f"{name}: {total} samples"
                         + (f"  ({100 * total / (seconds / INTERVAL_S):.0f}% of them were taken)" if name != "gq-engine" else ""))
            lines.append("   own time (the line it stands on)          |  in the stack (who called it)")
            own_top = own[name].most_common(TOP)
            incl_top = inclusive[name].most_common(TOP)
            for index in range(TOP):
                left = (f"{100 * own_top[index][1] / total:5.1f}%  {own_top[index][0][:52]}" if index < len(own_top)
                        else "")
                right = (f"{100 * incl_top[index][1] / total:5.1f}%  {incl_top[index][0][:52]}" if index < len(incl_top)
                         else "")
                lines.append(f"   {left:<66s} |  {right}")
        return "\n".join(lines)
