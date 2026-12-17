"""Every removal path keeps what the clients saw: a local quake that had a solution is archived
before it leaves the live set, whatever removed it (expiry, a rejected solution, a cluster that
decayed). Regression for the M4.9 near Caracas of 2026-12-10, which was broadcast and then lost.

    python tests/test_archive_on_remove.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.engine.earthquakes import EarthquakeAnalysis   # noqa: E402


class FakeArchive:
    def __init__(self) -> None:
        self.saved: list[tuple] = []

    def archive_quake(self, eq, save: bool = True):
        self.saved.append((eq, save))


class FakeCtx:
    def __init__(self) -> None:
        self.earthquakes: list = []
        self.events: list = []
        self.logs: list = []
        self.archive = FakeArchive()

    def log(self, message: str) -> None:
        self.logs.append(message)

    def fire(self, kind: str, payload) -> None:
        self.events.append((kind, payload))


def make_analysis(ctx):
    analysis = object.__new__(EarthquakeAnalysis)     # no engine, no locator needed here
    analysis.ctx = ctx
    return analysis


def make_quake(source: str = "local", origin: int = 1_796_937_790_000):
    return SimpleNamespace(source=source, origin=origin, uuid="u-1")


def make_cluster(eq, previous=None, last_valid=None):
    return SimpleNamespace(earthquake=eq, previous=previous, last_valid=last_valid,
                           reset_anchor=lambda: None)


def check(name: str, condition: bool) -> bool:
    print(("ok    " if condition else "FAIL  ") + name)
    return condition


def main() -> int:
    ok = True

    # 1. a rejected solution: archived (save=False, the tick flushes) and then removed
    ctx = FakeCtx()
    analysis = make_analysis(ctx)
    eq = make_quake()
    ctx.earthquakes.append(eq)
    cluster = make_cluster(eq, previous=object(), last_valid=object())
    analysis.remove_quake(cluster, eq)
    ok &= check("remove_quake archives the last solution",
                [e for e, _ in ctx.archive.saved] == [eq] and ctx.archive.saved[0][1] is False)
    ok &= check("remove_quake still removes and announces the quake",
                eq not in ctx.earthquakes and ("quake_remove", eq) in ctx.events)
    ok &= check("remove_quake clears the cluster",
                cluster.earthquake is None and cluster.last_valid is None)

    # 2. a quake that never had a solution is not archived (nothing to keep, no M0 at 0,0)
    ctx = FakeCtx()
    analysis = make_analysis(ctx)
    eq = make_quake(origin=0)
    ctx.earthquakes.append(eq)
    analysis.remove_quake(make_cluster(eq), eq)
    ok &= check("a quake without a solution is not archived", ctx.archive.saved == [])

    # 3. non-local quakes are not touched: the archive already has them
    ctx = FakeCtx()
    analysis = make_analysis(ctx)
    eq = make_quake(source="upstream")
    analysis.remove_quake(make_cluster(eq), eq)
    ok &= check("an upstream quake is not archived twice", ctx.archive.saved == [])

    # 4. expiry goes through the same gate
    ctx = FakeCtx()
    analysis = make_analysis(ctx)
    eq = make_quake()
    ctx.earthquakes.append(eq)
    analysis.should_remove = lambda *_a, **_k: True     # it is old enough
    analysis.second(1_796_937_900_000)
    ok &= check("an expired quake is archived before removal",
                [e for e, _ in ctx.archive.saved] == [eq] and eq not in ctx.earthquakes)

    # 5. a failed save never blocks the removal, and says so
    class BrokenArchive(FakeArchive):
        def archive_quake(self, eq, save: bool = True):
            raise OSError("disk full")

    ctx = FakeCtx()
    ctx.archive = BrokenArchive()
    analysis = make_analysis(ctx)
    eq = make_quake()
    ctx.earthquakes.append(eq)
    analysis.remove_quake(make_cluster(eq), eq)
    ok &= check("a failed archive keeps the removal and logs it",
                eq not in ctx.earthquakes and any("archive of" in m for m in ctx.logs))

    # 6. the uncertainty reject log is rate limited: one line a minute, with the count
    ctx = FakeCtx()
    analysis = make_analysis(ctx)
    analysis._uncertainty_last = 0.0
    analysis._uncertainty_suppressed = 0
    clock = [1000.0]
    import gqproxy.engine.earthquakes as mod
    real_monotonic = mod.time.monotonic
    mod.time.monotonic = lambda: clock[0]
    try:
        hyp = SimpleNamespace(location_uncertainty=9999.0)
        analysis._log_uncertainty(hyp)
        for _ in range(5):
            clock[0] += 1.0
            analysis._log_uncertainty(hyp)
        clock[0] += 60.0
        analysis._log_uncertainty(hyp)
    finally:
        mod.time.monotonic = real_monotonic
    ok &= check("uncertainty rejects log twice for seven calls over a minute",
                len(ctx.logs) == 2 and "more in the last minute" in ctx.logs[1])
    ok &= check("the suppressed count is reported", ctx.logs[1].startswith("location uncertainty"))

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
