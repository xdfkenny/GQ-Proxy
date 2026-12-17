"""How long the hypocenter search takes, per piece, for a few pick counts and resolutions.

    python -I tools/bench_locator.py

Picks are synthesized around a point from real station coordinates (the inventory cache), with
TauP-free travel times from the engine's own table plus some noise, so the search converges the
way it does with a real earthquake. Figures in milliseconds.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gqproxy.engine.hypocenter as hypo  # noqa: E402
from gqproxy.engine.geo import great_circle_distance as gcd  # noqa: E402
from gqproxy.engine.geo import to_angle  # noqa: E402
from gqproxy.engine.travel import TravelTable  # noqa: E402

CACHE = ROOT / "stations" / "inventory.json"
# A snapshot is checked in so the locator benchmark and its test run on a fresh clone.
FIXTURE = ROOT / "tests" / "fixtures" / "inventory.json"


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000.0


def load_stations() -> np.ndarray:
    path = CACHE if CACHE.exists() else FIXTURE
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("channels") or data.get("stations") or data
    out = []
    for row in (rows.values() if isinstance(rows, dict) else rows):
        if isinstance(row, dict):
            lat, lon, alt = row.get("lat"), row.get("lon"), row.get("alt", 0.0)
        else:
            lat, lon, alt = row[4], row[5], row[6]
        if lat is not None and lon is not None:
            out.append((float(lat), float(lon), float(alt or 0.0)))
    return np.array(out)


def picks(table: TravelTable, coords: np.ndarray, lat0: float, lon0: float, depth: float, count: int, seed: int):
    rng = np.random.default_rng(seed)
    dist = gcd(lat0, lon0, coords[:, 0], coords[:, 1])
    near = np.argsort(dist)[:max(count * 40, 200)]
    travel = np.asarray(table.p_wave(depth, to_angle(dist[near])))
    near = near[travel >= 0][:count]
    origin = 1_700_000_000_000
    out = []
    for k in near:
        t = (float(table.p_wave(depth, float(to_angle(dist[k])))) + coords[k, 2] / 6000.0) * 1000.0
        out.append(hypo.PickedEvent(int(origin + t + rng.uniform(-250, 250)), float(coords[k, 0]), float(coords[k, 1]),
                                    float(coords[k, 2]), 100.0))
    return out


class Previous:                                   # a good previous solution: the search starts near the anchor
    correct_events, correctness = 60, 0.95


def main() -> None:
    if len(sys.argv) > 1:
        hypo.set_threads(int(sys.argv[1]))            # threads of the candidate grid (4 by default)
    if len(sys.argv) > 2:
        sys.setswitchinterval(float(sys.argv[2]))     # the interpreter's thread switch interval, in seconds
    table = TravelTable.load()
    coords = load_stations()
    print(f"{len(coords)} station coordinates; table {table.p.shape}; threads {hypo.THREADS}")
    print(f"{'res':>4} {'picks':>5} | {'far search':>10} {'near search':>11} | {'refresh':>7} {'depth int':>9} "
          f"{'polygons':>8} | {'one full location':>18}")
    for res in (40.0, 26.0, 12.0):
        locator = hypo.Locator(table, hypo.FinderSettings(resolution=res))
        for count in (6, 15, 30, 60):
            events = picks(table, coords, 10.5, -66.9, 120.0, count, 1)
            far, far_ms = timed(locator.run_finder, events, 12.5, -68.9, None, True)
            near, near_ms = timed(locator.run_finder, events, far.lat, far.lon, Previous(), True)
            _r, refresh_ms = timed(locator.refresh, events, near)
            _d, depth_ms = timed(locator.depth_interval, events, near)
            _p, poly_ms = timed(locator.polygon_intervals, events, near)
            print(f"{res:>4.0f} {count:>5} | {far_ms:>10.0f} {near_ms:>11.0f} | {refresh_ms:>7.0f} {depth_ms:>9.0f} "
                  f"{poly_ms:>8.0f} | {near_ms + refresh_ms + depth_ms + poly_ms:>18.0f}")


if __name__ == "__main__":
    main()
