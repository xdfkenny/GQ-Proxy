"""The clustering and the earthquake analysis, before and after they were made faster for
thousands of stations, on the same synthetic data: every decision must be the same.

The reference is the code as it was on 2026-12-06 before the change (tests/reference/). The
scene has two earthquakes in 300 s, one of them small and far, and spurious bursts on a
dozen stations, so that there are picks without a cluster, clusters that die, S waves to
flag and steal, and earthquakes to revise.

    python tests/test_cluster_diff.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import gqproxy.engine  # noqa: E402,F401  (the reference modules import relative to this package)
from gqproxy.engine.engine import Engine  # noqa: E402
from gqproxy.engine.geo import gcd_to_geo, great_circle_distance as gcd, move_on_globe  # noqa: E402
from gqproxy.engine.intensity import get_intensity, get_ratio  # noqa: E402
from tests.test_engine_sim import FS, LEAD_S, T0, TAIL_S, make_waveform  # noqa: E402

REFERENCE = ROOT / "tests" / "reference"
FAILS: list[str] = []


def check(cond: bool, what: str) -> None:
    if not cond:
        FAILS.append(what)
    print(("ok    " if cond else "FAIL  ") + what, flush=True)


def load(name: str):
    """A module of the engine as it was, imported next to the current ones."""
    spec = importlib.util.spec_from_file_location(f"gqproxy.engine._before_{name}", REFERENCE / f"{name}_before_20261206.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


QUAKES = [  # (origin s, magnitude, latitude, longitude, depth km)
    (100.0, 5.6, 10.4, -66.9, 12.0),
    (141.0, 5.2, 12.0, -69.4, 10.0),    # 430 km away, 40 s later, while the first one is still being revised
]
CENTRE = (10.9, -67.8)
SECONDS = int(LEAD_S + TAIL_S) - 5
_TABLE = None


def TravelTable_load():
    global _TABLE
    if _TABLE is None:
        from gqproxy.engine.travel import TravelTable
        _TABLE = TravelTable.load()
    return _TABLE



def wave(rnd, p_arr_s: float, s_arr_s: float, ratio: float, intensity: float, with_p: bool = True):
    """tests/test_engine_sim.make_waveform, with the P burst left out for the stations meant to
    pick the S wave alone (there the P is too weak to be seen and the S looks like a pick)."""
    n = int((LEAD_S + TAIL_S) * FS)
    t = np.arange(n) / FS
    noise = np.zeros(n)
    for _ in range(24):
        f = rnd.uniform(2.0, 5.0)
        noise += np.sin(2 * np.pi * f * t + rnd.uniform(0, 2 * np.pi))
    noise /= 12.0
    noise *= 4.0 / max(np.abs(noise).mean(), 1e-9)
    amp_p = ratio * 4.0 * 0.35
    amp_s = ratio * 4.0 * 1.0
    p = np.where(t >= p_arr_s, np.sin(2 * np.pi * 3.3 * t) * amp_p * np.exp(-(t - p_arr_s) * 0.12), 0.0)
    s = np.where(t >= s_arr_s, np.sin(2 * np.pi * 2.2 * t) * amp_s * np.exp(-(t - s_arr_s) * 0.08), 0.0)
    return noise + (p if with_p else 0.0) + s


def scene(seed: int):
    """(position, samples, sensitivity, S only): the same for every run of a seed."""
    rnd = np.random.default_rng(seed)
    table = TravelTable_load()
    out = []
    for i in range(190):
        dist = 15 + 700 * np.sqrt(rnd.uniform())
        lat, lon = move_on_globe(CENTRE[0], CENTRE[1], dist, rnd.uniform(0, 360))
        alt = rnd.uniform(0, 2000)
        s_only = dist > 250 and i % 5 == 1                 # the far stations that only pick the S
        samples = np.zeros(int((LEAD_S + TAIL_S) * FS))
        sensitivity = 1e9
        for origin, mag, qlat, qlon, depth in QUAKES:
            gap = float(gcd(qlat, qlon, lat, lon))
            angle = gap / 40082.0 * 360.0
            p, s = float(table.p_wave(depth, angle)), float(table.s_wave(depth, angle))
            dist_geo = float(gcd_to_geo(gap))
            intensity = float(get_intensity(mag, dist_geo))
            samples += wave(rnd, LEAD_S + origin - 100.0 + p, LEAD_S + origin - 100.0 + s,
                            float(get_ratio(mag, dist_geo)), intensity, with_p=not s_only)
            sensitivity = min(sensitivity, 1e9 * (get_ratio(mag, dist_geo) * 4.0) / max(intensity, 1e-9))
        if i % 9 == 4:                                       # some twenty stations with a spurious burst
            at = int(rnd.uniform(5, SECONDS - 15) * FS)
            length = int(4 * FS)
            t = np.arange(length) / FS
            samples[at:at + length] += np.sin(2 * np.pi * 4.3 * t) * rnd.uniform(25, 70) * np.exp(-t * 1.5)
        out.append(((float(lat), float(lon), alt), samples + 1234.0, sensitivity, s_only))
    return out


def picture(engine: Engine) -> dict:
    """Everything the analysis decided, in a comparable form."""
    clusters = []
    for cluster in engine.cluster_analysis.clusters:
        clusters.append((cluster.level, tuple(sorted((st.sid, ev.id) for st, ev in cluster.assigned.items()))))
    quakes = sorted((round(q.lat, 9), round(q.lon, 9), round(q.depth, 9), round(q.mag, 9), q.origin, q.revision_id)
                    for q in engine.earthquakes)
    flags = []
    for station in engine.stations:
        for event in station.events:
            flags.append((station.sid, event.id, bool(event.valid), bool(event.is_s_wave),
                          None if event.cluster is None else "in"))
    return {"clusters": sorted(clusters), "quakes": quakes, "flags": sorted(flags)}


def play(data, before) -> tuple:
    """Feed the scene to an engine with the analysis of today (``before`` None) or of before."""
    engine = Engine({"archive": str(ROOT / "tmp" / "archive_cluster_diff.json"), "background_search": False})
    if before is not None:
        engine.cluster_analysis = before[0].ClusterAnalysis(engine)
        engine.earthquake_analysis = before[1].EarthquakeAnalysis(engine, False)
    fired = []
    clock = [T0]
    engine.add_listener(lambda kind, payload: fired.append((kind, clock[0])))
    stations = []
    for i, ((lat, lon, alt), samples, sensitivity, _s_only) in enumerate(data):
        st = engine.add_station("AM", f"S{i:03d}", "EHZ", "00", lat, lon, alt, sensitivity, "VELOCITY", "sim")
        engine.attach(st, FS)
        stations.append((st, samples))
    engine.rebuild_if_needed(force=True)
    t_start = T0 - int(LEAD_S * 1000)
    began = time.perf_counter()
    for sec in range(SECONDS):
        now = t_start + (sec + 1) * 1000 + 3000
        clock[0] = now
        for st, samples in stations:
            engine.feed(st, t_start + sec * 1000, samples[sec * 100:(sec + 1) * 100], FS)
        engine.tick_100ms(now)
        if sec % 3 == 0:
            engine.tick_300ms(now)
        if sec % 10 == 0:
            engine.tick_1s(now)
    return picture(engine), fired, time.perf_counter() - began


def main() -> int:
    before = (load("cluster"), load("earthquakes"))
    for seed in (3, 11, 29):
        data = scene(seed)
        new, new_fired, new_took = play(data, None)
        old, old_fired, old_took = play(data, before)
        same_events = new_fired == old_fired
        same = new == old
        picked = len(new["flags"])
        with_cluster = sum(1 for flag in new["flags"] if flag[4] == "in")
        s_waves = sum(1 for flag in new["flags"] if flag[3])
        print(f"--- scene {seed}: {picked} picks, {with_cluster} in a cluster, {s_waves} flagged as S; "
              f"{len(new['clusters'])} clusters and {len(new['quakes'])} earthquakes at the end; "
              f"before {old_took:.1f} s, now {new_took:.1f} s")
        if not same:
            for key in ("clusters", "quakes", "flags"):
                if new[key] != old[key]:
                    a, b = new[key], old[key]
                    diff_a = [x for x in a if x not in b][:3]
                    diff_b = [x for x in b if x not in a][:3]
                    print(f"   {key} differ: only now {diff_a}\n{' ' * 18}only before {diff_b}")
        if not same_events:
            kinds_new = [k for k, _t in new_fired]
            kinds_old = [k for k, _t in old_fired]
            print(f"   events: now {dict((k, kinds_new.count(k)) for k in sorted(set(kinds_new)))}; "
                  f"before {dict((k, kinds_old.count(k)) for k in sorted(set(kinds_old)))}")
        check(same_events, f"scene {seed}: the same things happen at the same moments")
        check(same, f"scene {seed}: the same clusters, earthquakes and pick flags at the end")
        counts = {kind: sum(1 for k, _t in new_fired if k == kind) for kind in ("quake_create", "quake_update", "cluster_create")}
        check(counts["quake_create"] == 1 and counts["quake_update"] >= 5 and counts["cluster_create"] >= 1
              and with_cluster > 100 and s_waves > 3 and len(new["flags"]) - with_cluster >= 5,
              f"scene {seed}: the scene exercises it all ({counts}, {s_waves} S waves flagged, "
              f"{len(new['flags']) - with_cluster} picks without a cluster)")
    print(f"RESULT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} failed)")
    for what in FAILS:
        print("   -", what)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
