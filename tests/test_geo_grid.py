"""The nearest-vertex search by cells must give what brute force gives, and cost a fraction of it.

    python tests/test_geo_grid.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.geo import (EARTH_RADIUS, Regions, _PolygonSet, geological_distance, get_max_pga,  # noqa: E402
                                great_circle_distance)

FAILED = []


def check(cond: bool, what: str) -> None:
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        FAILED.append(what)


def brute_force(polygons: _PolygonSet, lat: float, lon: float, gcd_mode: bool, depth: float):
    la, lo = polygons.raw_lats.astype(float), polygons.raw_lons.astype(float)
    d = great_circle_distance(la, lo, lat, lon) if gcd_mode else geological_distance(lat, lon, -depth, la, lo, 0.0)
    i = int(np.argmin(d))
    return float(d[i]), i


def main() -> int:
    regions = Regions(ROOT / "data" / "geo_cache.npz")
    rnd = np.random.default_rng(20261210)
    print("--- the same vertex as brute force ---")
    worst_ms = 0.0
    for name in ("uhd", "md"):
        polygons = getattr(regions, name)
        n = len(polygons.raw_lats)
        # 400 points all over the globe, plus the awkward ones: poles, the antimeridian, far from any land
        lat = np.concatenate((rnd.uniform(-89.9, 89.9, 400), [89.99, -89.99, 0.0, 48.88, -23.35, 54.0, -54.0]))
        lon = np.concatenate((rnd.uniform(-180.0, 180.0, 400), [10.0, 10.0, 179.999, -123.4, -132.0, 179.99, -179.99]))
        lat[0], lon[0] = 10.48304, -66.88477
        mismatches = 0
        for la, lo in zip(lat, lon):
            for gcd_mode in (True, False):
                for depth in (10.0, 300.0):
                    distance, region, _pla, _plo = polygons.nearest(float(la), float(lo), gcd_mode, depth)
                    want_d, want_i = brute_force(polygons, float(la), float(lo), gcd_mode, depth)
                    same = (abs(distance - want_d) <= 1e-7 * max(1.0, want_d)
                            and region == polygons.names[int(np.searchsorted(polygons.offsets, want_i, side="right") - 1)])
                    if not same:
                        mismatches += 1
                        if mismatches <= 3:
                            print(f"      {la:.3f},{lo:.3f} gcd={gcd_mode} depth={depth}: got {distance} {region}, "
                                  f"brute force {want_d} index {want_i}")
        check(mismatches == 0, f"{name}: {len(lat) * 4} lookups agree with brute force over {n:,} vertices ({mismatches} differ)")
        started = time.perf_counter()                   # the search alone: brute force is only there to compare
        for la, lo in zip(lat, lon):
            for gcd_mode in (True, False):
                polygons.nearest(float(la), float(lo), gcd_mode, 10.0)
        took = (time.perf_counter() - started) / (len(lat) * 2) * 1000
        worst_ms = max(worst_ms, took)
        print(f"      {took:.3f} ms per lookup on this PC")
    check(worst_ms < 2.0, f"a lookup stays far below brute force's 24 ms ({worst_ms:.3f} ms)")

    print("--- what it is for ---")
    started = time.perf_counter()
    for _ in range(50):
        get_max_pga(regions, -15.0, -150.0, 10.0, 5.0)
    ocean = (time.perf_counter() - started) / 50 * 1000
    value = get_max_pga(regions, -15.0, -150.0, 10.0, 5.0)
    check(abs(value - 1.4077) < 1e-3 and ocean < 2.0, f"max PGA in the middle of the Pacific: {value:.4f} in {ocean:.2f} ms")
    print("RESULT:", "PASS" if not FAILED else f"FAIL ({len(FAILED)} failed)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
