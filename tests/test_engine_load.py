"""The engine's load with many stations: that the cheaper ways of doing three things give the
same results as the plain ones.

  * the picks chosen for a location (the farthest-first selection, vectorised),
  * the neighbour lists recomputed a slice per tick and only where stations were added,
  * the confidence polygons that give up when the solution is unconstrained.

Run:  python tests/test_engine_load.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.engine import Engine  # noqa: E402
from gqproxy.engine.earthquakes import EarthquakeAnalysis  # noqa: E402
from gqproxy.engine.geo import great_circle_distance as gcd  # noqa: E402
from gqproxy.engine.hypocenter import (CONFIDENCE_POLYGON_EDGES, LOCATION_UNCERTAINTY_STOP, FinderSettings,  # noqa: E402
                                       Locator, MAX_EVENTS, PickedEvent)
from gqproxy.engine.stations import MAX_NEARBY_DIST  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, what: str) -> None:
    if not cond:
        FAILS.append(what)
    print(("ok    " if cond else "FAIL  ") + what)


def selection_as_in_globalquake(events, selected):
    """The selection as it was done pick by pick (EarthquakeAnalysis.findGoodEvents)."""
    while len(selected) < MAX_EVENTS:
        max_dist = 0.0
        furthest = None
        for event in events:
            if event in selected:
                continue
            closest = min(float(gcd(event.lat, event.lon, e.lat, e.lon)) for e in selected)
            if closest > max_dist:
                max_dist = closest
                furthest = event
        if furthest is None:
            break
        selected.append(furthest)
        if len(selected) == len(events):
            break


def test_pick_selection() -> None:
    rng = np.random.default_rng(3)
    for count in (5, 60, 61, 300):
        events = []
        for _ in range(count):
            lat, lon = float(rng.uniform(-70, 70)), float(rng.uniform(-180, 180))
            events.append(PickedEvent(int(rng.integers(0, 10**9)), lat, lon, 0.0, float(rng.uniform(1, 900))))
        events[0], events[1] = PickedEvent(5, 10.0, 20.0, 0.0, 1.0), PickedEvent(6, 10.0, 20.0, 0.0, 2.0)  # twins
        order = sorted(events, key=lambda p: p.max_ratio)
        reference = [order[0]]
        selection_as_in_globalquake(order, reference)
        got = [order[0]]
        EarthquakeAnalysis.find_good_events(order, got)
        check(got == reference, f"{count} picks: the same {len(got)} are selected, in the same order")


def neighbours(engine: Engine) -> list:
    return [[(s.lat, s.lon, d, a) for s, d, a in station.nearby] for station in engine.stations]


def coordinates(seed: int, count: int):
    rng = np.random.default_rng(seed)
    return [(float(rng.uniform(-60, 70)), float(rng.uniform(-180, 180))) for _ in range(count)]


def add(engine: Engine, coords, first: int) -> None:
    for k, (lat, lon) in enumerate(coords):
        engine.add_station("XX", f"S{first + k:05d}", "BHZ", "", lat, lon, 100.0, 1e9, "VELOCITY")


def finish_passes(engine: Engine) -> int:
    """Run the sliced pass to its end, as the engine ticks would."""
    engine._last_rebuild = engine._last_station_add = 0.0     # skip the "let the list settle" waits
    calls = 0
    while engine._neighbour_queue is not None or engine._dirty_stations:
        engine.rebuild_if_needed()
        calls += 1
        assert calls < 100000
    return calls


def test_neighbour_pass() -> None:
    first = coordinates(1, 500)
    later = coordinates(2, 40)
    engine = Engine({"archive": str(ROOT / "tmp" / "archive_load_test.json")})
    add(engine, first, 0)
    add(engine, later, 1000)
    engine.rebuild_if_needed(force=True)
    whole = neighbours(engine)

    # the same stations, this time the first 500 with a full pass and the other 40 with a sliced one
    sliced = Engine({"archive": str(ROOT / "tmp" / "archive_load_test.json")})
    add(sliced, first, 0)
    sliced.rebuild_if_needed(force=True)
    add(sliced, later, 1000)
    calls = finish_passes(sliced)
    piecewise = neighbours(sliced)
    check(whole == piecewise, f"neighbour lists: added in slices, the same as all at once ({calls} slices)")
    visited = sliced.stats["neighbours_pending"]
    check(sliced._neighbour_queue is None and visited == 0, "the pass ends and nothing is left pending")

    # one more station far from everything: only the lists of the stations within 4000 km of it
    # are recomputed, the rest are left as they are
    import gqproxy.engine.engine as engine_module
    real_fill = engine_module.fill_nearby
    recomputed = []
    engine_module.fill_nearby = lambda stations, lat, lon, i: (recomputed.append(i), real_fill(stations, lat, lon, i))[1]
    try:
        add(sliced, [(89.0, 12.0)], 2000)
        finish_passes(sliced)
    finally:
        engine_module.fill_nearby = real_fill
    reach = {s.sid for s in sliced.stations if float(gcd(s.lat, s.lon, 89.0, 12.0)) <= MAX_NEARBY_DIST}
    check(0 < len(recomputed) < len(sliced.stations) / 4 and set(recomputed) == reach,
          f"a station at the pole: the {len(recomputed)} lists within reach are recomputed, not all {len(sliced.stations)}")
    check(sliced._neighbour_done and sliced._neighbour_queue is None, "and the pass is over")

    # each slice is short: that is the point of slicing
    add(sliced, coordinates(4, 600), 3000)
    sliced._last_rebuild = sliced._last_station_add = 0.0
    longest, slices = 0.0, 0
    while sliced._neighbour_queue is not None or sliced._dirty_stations:
        t0 = time.perf_counter()
        sliced.rebuild_if_needed()
        longest = max(longest, time.perf_counter() - t0)
        slices += 1
    check(longest < 0.08, f"640 new stations: no slice takes long ({longest * 1000:.0f} ms at most, {slices} slices)")
    check(slices > 1, "...and the work really was split")


def test_unconstrained_polygons() -> None:
    engine = Engine({"archive": str(ROOT / "tmp" / "archive_load_test.json")})
    locator = Locator(engine.travel, FinderSettings())
    rng = np.random.default_rng(5)

    def quakes():
        picks = []
        for _ in range(6):
            lat, lon = float(rng.uniform(-50, 50)), float(rng.uniform(-170, 170))
            picks.append(PickedEvent(1_000_000_000_000 + int(rng.integers(0, 600_000)), lat, lon, 0.0, 50.0))
        return picks

    # six picks scattered over the globe: nothing locates them
    picks = quakes()
    best = locator.run_finder(picks, 0.0, 0.0, None, True)
    t0 = time.perf_counter()
    polygons = locator.polygon_intervals(picks, best)
    took = time.perf_counter() - t0
    check(polygons is None, f"an unconstrained solution is given up at once ({took * 1000:.0f} ms)")
    placeholder = locator.unbounded_polygons()
    check(len(placeholder) == 4 and max(placeholder[-1][2]) >= LOCATION_UNCERTAINTY_STOP
          and len(placeholder[-1][2]) == CONFIDENCE_POLYGON_EDGES,
          "and gets polygons that reach past the limit, so it is rejected as before")

    # a real earthquake: all four polygons are computed, the innermost unchanged
    lat0, lon0, depth = 10.5, -66.5, 10.0
    rng = np.random.default_rng(6)
    picks = []
    for _ in range(20):
        bearing = float(rng.uniform(0, 360))
        radius = 20.0 + 900.0 * float(rng.uniform()) ** 0.7
        lat = lat0 + radius / 111.0 * np.cos(np.radians(bearing))
        lon = lon0 + radius / (111.0 * np.cos(np.radians(lat0))) * np.sin(np.radians(bearing))
        travel = float(engine.travel.p_wave(depth, radius / 40082.0 * 360.0))
        picks.append(PickedEvent(1_000_000_000_000 + int(travel * 1000) + int(rng.integers(-200, 200)),
                                 float(lat), float(lon), 0.0, 80.0))
    best = locator.run_finder(picks, lat0, lon0, None, True)
    polygons = locator.polygon_intervals(picks, best)
    mul = 80.0 / (len(picks) ** 2 + 8.0) + 0.9
    check(polygons is not None and len(polygons) == 4, "a well constrained solution keeps its four polygons")
    inner = locator.polygon_interval(picks, best, 1.25 * mul)
    check(polygons is not None and polygons[-1] == inner, "the innermost one is the same as computed on its own")
    check(polygons is not None and polygons[-1][0] == CONFIDENCE_POLYGON_EDGES and all(
        polygons[i][2] == locator.polygon_interval(picks, best, factor * mul)[2]
        for i, factor in enumerate((3.0, 2.0, 1.5))), "and so are the other three, outermost first")
    check(polygons is not None and max(polygons[-1][2]) < 90.0, f"with a small uncertainty ({max(polygons[-1][2]):.1f} km)")


class _Station:
    def __init__(self, lat, lon, alt, kind, latest):
        self.lat, self.lon, self.alt, self.input, self.latest_log_time = lat, lon, alt, kind, latest


class _Event:
    def __init__(self, station, p_wave, ratio, velocities, using_ratio, valid=True):
        self.st, self.p_wave, self.max_ratio, self.using_ratio, self.valid = station, p_wave, ratio, using_ratio, valid
        self.max_velocity = max(velocities.values())
        self.velocities = velocities

    def max_velocity_of(self, mtype):
        return self.velocities[mtype]


def assign_magnitude_one_by_one(analysis, loc, assign, good_events, mtype):
    """assignMagnitude as it was written first: station by station (the reference)."""
    from gqproxy.engine.earthquakes import (NO_MAGNITUDE, get_depth_correction, get_magnitude, get_magnitude_by_accelerometer,
                                            get_magnitude_by_ratio, select_magnitude)
    from gqproxy.engine.geo import geological_distance, to_angle
    from gqproxy.engine.hypocenter import ACCELERATION, MagnitudeReading
    from gqproxy.engine.travel import NO_ARRIVAL
    mags = []
    table = analysis.ctx.travel
    for event in good_events:
        if not event.valid or event.max_velocity < 0 or event.max_ratio < 0:
            continue
        st = event.st
        dist_gc = float(gcd(loc.lat, loc.lon, st.lat, st.lon))
        dist_ge = float(geological_distance(loc.lat, loc.lon, -loc.depth, st.lat, st.lon, st.alt / 1000.0))
        s_raw = float(table.s_wave(loc.depth, to_angle(dist_gc)))
        expected_s = int(loc.origin + s_raw * 1000)
        last_record = st.latest_log_time
        mul = 0.95 if (s_raw == NO_ARRIVAL or last_record > expected_s + 8000) else max(1, 3 - dist_gc / 400)
        max_velocity = event.max_velocity_of(mtype)
        accelerometer = st.input == ACCELERATION
        if event.using_ratio:
            magnitude = float(get_magnitude_by_ratio(dist_ge, event.max_ratio * mul))
        elif accelerometer:
            magnitude = float(get_magnitude_by_accelerometer(dist_ge, max_velocity * mul))
        else:
            magnitude = float(get_magnitude(dist_ge, max_velocity * mul))
        magnitude -= get_depth_correction(loc.depth)
        mags.append(MagnitudeReading(magnitude, dist_gc, last_record - event.p_wave, st.input))
    if not mags:
        assign.magnitude, assign.mags, assign.magnitude_type = NO_MAGNITUDE, [], mtype
        return
    mags.sort(key=lambda m: m.event_age)
    age_limit = max(2000, min(16000, mags[int(len(mags) * 0.25 - 1)].event_age))
    while len(mags) > 4 and mags[0].event_age < age_limit:
        mags.pop(0)
    assign.mags = mags
    assign.magnitude = float(select_magnitude(mags))
    assign.magnitude_type = mtype


def test_magnitude() -> None:
    """The magnitudes solved all at once are the magnitudes solved pick by pick."""
    from gqproxy.engine.earthquakes import DEFAULT, LOW_FREQ, ULTRA_LOW_FREQ, EarthquakeAnalysis
    from gqproxy.engine.hypocenter import Hypocenter

    engine = Engine({"archive": str(ROOT / "tmp" / "archive_load_test.json")})
    analysis = EarthquakeAnalysis(engine)
    rng = np.random.default_rng(11)
    lat0, lon0, origin = 10.5, -66.5, 1_700_000_000_000
    events = []
    for k in range(300):
        radius = 10.0 + 3000.0 * float(rng.uniform()) ** 1.5
        bearing = float(rng.uniform(0, 360))
        lat = lat0 + radius / 111.0 * np.cos(np.radians(bearing))
        lon = lon0 + radius / (111.0 * np.cos(np.radians(lat0))) * np.sin(np.radians(bearing))
        travel = float(engine.travel.p_wave(30.0, radius / 40082.0 * 360.0))
        kind = ("VELOCITY", "ACCELERATION", "DISPLACEMENT", "UNKNOWN")[(k * 7 + k // 11) % 4]
        station = _Station(lat, lon, float(rng.uniform(0, 3000)), kind,
                           origin + int(travel * 1000) + int(rng.integers(0, 400_000)))
        velocities = {name: float(rng.uniform(1e-4, 50.0)) for name in (DEFAULT, LOW_FREQ, ULTRA_LOW_FREQ)}
        events.append(_Event(station, origin + int(travel * 1000) + int(rng.integers(-500, 500)),
                             float(rng.uniform(3, 4000.0)), velocities, bool(k % 3), valid=(k % 13 != 0)))
    events[5].max_velocity = -1.0                         # set aside: no velocity
    loc = Hypocenter.__new__(Hypocenter)
    loc.lat, loc.lon, loc.depth, loc.origin = lat0, lon0, 30.0, origin
    slowest = 0.0
    for mtype in (DEFAULT, LOW_FREQ, ULTRA_LOW_FREQ):
        reference = Hypocenter.__new__(Hypocenter)
        assign_magnitude_one_by_one(analysis, loc, reference, events, mtype)
        assign = Hypocenter.__new__(Hypocenter)
        t0 = time.perf_counter()
        analysis.assign_magnitude(loc, assign, events, mtype)
        took = (time.perf_counter() - t0) * 1000.0
        slowest = max(slowest, took)
        same = (len(assign.mags) == len(reference.mags) and all(
            abs(a.magnitude - b.magnitude) < 1e-6 and abs(a.distance - b.distance) < 1e-6 and a.event_age == b.event_age
            and a.input_type == b.input_type for a, b in zip(assign.mags, reference.mags))
            and abs(assign.magnitude - reference.magnitude) < 1e-6 and assign.magnitude_type == mtype)
        check(same, f"{mtype}: the same {len(assign.mags)} magnitude readings and the same magnitude "
                    f"({assign.magnitude:.3f}) as pick by pick, in {took:.0f} ms")
    check(slowest < 4000.0, f"and quickly: the slowest of the three in under four seconds ({slowest:.0f} ms)")


def main() -> int:
    for name, test in [("pick selection", test_pick_selection), ("neighbour pass", test_neighbour_pass),
                       ("unconstrained polygons", test_unconstrained_polygons), ("magnitude", test_magnitude)]:
        print(f"--- {name} ---")
        try:
            test()
        except Exception as e:  # noqa: BLE001
            FAILS.append(f"{name}: {type(e).__name__}: {e}")
            print("FAIL  ", name, "raised", repr(e))
    print(f"RESULT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} failed)")
    for what in FAILS:
        print("   -", what)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
