"""The two detector implementations (the compiled one and the numpy one) must agree everywhere.

tests/test_detector.py checks both against the original class sample by sample, but with
one-sample records. Here a multi-station synthetic earthquake is split into one-second records
and fed to an Engine built on each implementation; every station's analysis state and every
event are compared after each simulated second, and so is the located earthquake.

Run:  python tests/test_detector_modes.py [magnitude] [stations]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine import native_engine  # noqa: E402
from gqproxy.engine.engine import Engine  # noqa: E402
from gqproxy.engine.geo import gcd_to_geo, move_on_globe  # noqa: E402
from gqproxy.engine.geo import great_circle_distance as gcd  # noqa: E402
from gqproxy.engine.intensity import get_intensity, get_ratio  # noqa: E402
from tests.test_engine_sim import FS, LEAD_S, T0, TAIL_S, make_waveform  # noqa: E402

EVENT_FIELDS = ("start", "end", "valid", "p_wave", "updates_count", "max_ratio", "max_velocity",
                "max_velocity_low", "max_velocity_ultra", "ultra_stepped", "next_p_wave_calc", "first_log_time")


def scenario(mag: float, n_stations: int, seed: int, table):
    """(station description, samples) of one synthetic earthquake network."""
    rnd = np.random.default_rng(seed)
    lat0, lon0, depth0 = 10.5, -66.5, 10.0
    out = []
    for i in range(n_stations):
        dist = 20 + 580 * np.sqrt(rnd.uniform())
        ang = rnd.uniform(0, 360)
        lat, lon = move_on_globe(lat0, lon0, dist, ang)
        alt = rnd.uniform(0, 1500)
        angle = float((gcd(lat0, lon0, lat, lon) / 40082.0) * 360.0)
        p = float(table.p_wave(depth0, angle))
        s = float(table.s_wave(depth0, angle))
        dist_geo = float(gcd_to_geo(float(gcd(lat0, lon0, lat, lon))))
        # every kind of station input, so the velocity formulas of all of them are compared
        kind = ("VELOCITY", "ACCELERATION", "DISPLACEMENT", "UNKNOWN")[i % 4]
        sensitivity = float(1e9 * 0.1 * (1 + (i % 3)) * (1 if kind != "ACCELERATION" else 2500))
        samples, _sens = make_waveform(rnd, LEAD_S + p, LEAD_S + s, float(get_ratio(mag, dist_geo)),
                                       float(get_intensity(mag, dist_geo)))
        out.append((f"SIM{i:03d}", "00" if i % 5 else "", float(lat), float(lon), alt, sensitivity, kind, samples))
    return out


def run(mode: str, network, archive: Path):
    library = native_engine._lib
    native_engine._lib = library if mode == "native" else False
    try:
        # the search on the engine thread: the two detectors are compared tick by tick, and a
        # search that happens to finish at another moment would locate the earthquake differently
        engine = Engine({"archive": str(archive), "background_search": False})
        stations = []
        for name, loc, lat, lon, alt, sensitivity, kind, samples in network:
            st = engine.add_station("AM", name, "EHZ", loc, lat, lon, alt, sensitivity, kind, "sim")
            engine.attach(st, FS)
            stations.append((st, samples))
        engine.rebuild_if_needed(force=True)
        t_start = T0 - int(LEAD_S * 1000)
        seconds = int(LEAD_S + TAIL_S)
        snapshots = []
        for sec in range(seconds):
            now = t_start + (sec + 1) * 1000 + 3000
            for st, samples in stations:
                engine.feed(st, t_start + sec * 1000, samples[sec * 100:(sec + 1) * 100], FS)
            engine.tick_100ms(now)
            if sec % 3 == 0:
                engine.tick_300ms(now)
            if sec % 10 == 0:
                engine.tick_1s(now)
            state = []
            for st, _samples in stations:
                bank, row = st.bank, st.row
                events = [tuple(getattr(e, f) for f in EVENT_FIELDS) for e in st.events]
                state.append((int(bank.status[row]), float(bank.max_ratio[row]), float(bank.max_velocity[row]),
                              int(bank.latest_log[row]), int(bank.num_records[row]), events))
            snapshots.append(state)
        quakes = sorted((round(q.lat, 9), round(q.lon, 9), round(q.depth, 6), round(q.mag, 9), int(q.origin))
                        for q in engine.earthquakes)
        return snapshots, quakes
    finally:
        native_engine._lib = library


def main() -> int:
    if not native_engine.available():
        print("the compiled detector is not built; nothing to compare")
        return 0
    mag = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    network = scenario(mag, n, 7, Engine({}).travel)
    compiled, quakes_a = run("native", network, ROOT / "tmp" / "archive_modes_a.json")
    numpy_, quakes_b = run("numpy", network, ROOT / "tmp" / "archive_modes_b.json")
    fails: list[str] = []
    checked = 0
    for sec, (a, b) in enumerate(zip(compiled, numpy_)):
        for i, (sa, sb) in enumerate(zip(a, b)):
            for name, va, vb in zip(("status", "max_ratio", "max_velocity", "latest_log", "num_records"), sa[:5], sb[:5]):
                checked += 1
                if va != vb and len(fails) < 30:
                    fails.append(f"t+{sec}s station {i} {name}: compiled {va!r} != numpy {vb!r}")
            checked += 1
            if sa[5] != sb[5] and len(fails) < 30:
                diff = []
                for x, y in zip(sa[5], sb[5]):
                    diff.append([(EVENT_FIELDS[k], xv, yv) for k, (xv, yv) in enumerate(zip(x, y)) if xv != yv])
                fails.append(f"t+{sec}s station {i}: {len(sa[5])} vs {len(sb[5])} events; differing fields "
                             f"{diff}")
    checked += 1
    if quakes_a != quakes_b:
        fails.append(f"located earthquakes differ: compiled {quakes_a} != numpy {quakes_b}")
    print(f"{n} stations, {len(compiled)} seconds compared: {checked} checks, {len(fails)} differences")
    for line in fails[:30]:
        print("   " + line[:600])
    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
