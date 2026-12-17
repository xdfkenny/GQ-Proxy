"""The C scan_area must find the same hypocenter as the numpy one, and much faster.

Run:  python tests/test_native_locator.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import gqproxy.engine.hypocenter as hypo  # noqa: E402
from gqproxy.engine.travel import TravelTable  # noqa: E402
import bench_locator as bench  # noqa: E402

FAILED = []


def check(cond: bool, what: str) -> None:
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        FAILED.append(what)


def scan(locator, events, lat0, lon0):
    t0 = time.perf_counter()
    hyp = locator.scan_area(events, 2500.0, 4000, lat0, lon0, 7)
    return hyp, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    table = TravelTable.load()
    coords = bench.load_stations()
    print(f"{len(coords):,} station coordinates, table {table.p.shape}, native state {hypo._NATIVE_STATE}")
    check(hypo.native_locator() is not None, "the native locator library loaded")
    lat0, lon0 = 34.05, -117.20          # a dense area, so the picks are realistic
    for count, seed in ((6, 1), (15, 2), (30, 3)):
        events = bench.picks(table, coords, lat0, lon0, 10.0, count, seed)
        native = hypo.Locator(table, hypo.FinderSettings(resolution=40.0))
        native_h, native_ms = scan(native, events, lat0, lon0)
        numpy = hypo.Locator(table, hypo.FinderSettings(resolution=40.0))
        numpy._native_best_at_points = lambda *args: None       # force the numpy path
        numpy_h, numpy_ms = scan(numpy, events, lat0, lon0)
        same = (abs(native_h.lat - numpy_h.lat) < 1e-6 and abs(native_h.lon - numpy_h.lon) < 1e-6
                and abs(native_h.depth - numpy_h.depth) < 1e-6 and native_h.correct == numpy_h.correct
                and abs(native_h.origin - numpy_h.origin) <= 1
                and abs(native_h.err - numpy_h.err) <= max(1e-6, abs(numpy_h.err) * 1e-9))
        check(same, f"{count:2d} picks: same solution "
                    f"(native {native_h.lat:.4f},{native_h.lon:.4f} d{native_h.depth:.1f} c{native_h.correct}; "
                    f"numpy {numpy_h.lat:.4f},{numpy_h.lon:.4f} d{numpy_h.depth:.1f} c{numpy_h.correct})")
        print(f"      {count:2d} picks: native {native_ms:7.1f} ms | numpy {numpy_ms:7.1f} ms "
              f"({numpy_ms / max(native_ms, 1e-9):.1f}x)")
    print("RESULT:", "PASS" if not FAILED else f"FAIL ({len(FAILED)} failed)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
