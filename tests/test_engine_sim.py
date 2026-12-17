"""End-to-end check of the local detection engine on a synthetic earthquake.

Waveforms are built for many stations from TauP travel times and GlobalQuake's own
intensity relations (a P burst, a larger S burst, band-limited noise), split into
one-second records and fed to the Engine with its real tick cadence. The engine
must raise a cluster, locate the earthquake near the true epicentre and estimate
its magnitude.

Run:  python tests/test_engine_sim.py [magnitude] [stations]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.engine import Engine  # noqa: E402
from gqproxy.engine.geo import calculate_angle, gcd_to_geo, great_circle_distance as gcd  # noqa: E402
from gqproxy.engine.intensity import get_intensity, get_ratio  # noqa: E402
from gqproxy.engine.travel import TravelTable  # noqa: E402

FS = 100.0
T0 = 1_700_000_000_000            # true origin time (ms)
LEAD_S = 100.0                     # noise before the event
TAIL_S = 110.0


def make_waveform(rnd, p_arr_s: float, s_arr_s: float, ratio: float, intensity: float):
    """(samples, sensitivity): band-limited noise, a P burst and an S burst with the amplitudes
    GlobalQuake expects for the given ratio and intensity."""
    n = int((LEAD_S + TAIL_S) * FS)
    t = np.arange(n) / FS
    # band-limited noise (2-5 Hz) whose mean absolute value is NOISE
    noise = np.zeros(n)
    for _ in range(24):
        f = rnd.uniform(2.0, 5.0)
        noise += np.sin(2 * np.pi * f * t + rnd.uniform(0, 2 * np.pi))
    noise /= 12.0
    noise *= 4.0 / max(np.abs(noise).mean(), 1e-9)
    # GlobalQuake's getRatio(mag, dist) is the ratio of the whole event: the S phase carries most
    # of it, the P phase about a third. Codas decay slowly, as real ones do (a burst that dies
    # within a second or two is discarded as a spike by the detector).
    amp_p = ratio * 4.0 * 0.35
    amp_s = ratio * 4.0 * 1.0
    p = np.where(t >= p_arr_s, np.sin(2 * np.pi * 3.3 * t) * amp_p * np.exp(-(t - p_arr_s) * 0.12), 0.0)
    s = np.where(t >= s_arr_s, np.sin(2 * np.pi * 2.2 * t) * amp_s * np.exp(-(t - s_arr_s) * 0.08), 0.0)
    x = noise + p + s
    x += 1234.0                                     # DC offset, as real counts have
    # WaveformTransformator: velocity = filtered * 1e9 / sensitivity, so pick a sensitivity that
    # makes the largest phase match the expected intensity
    sensitivity = 1e9 * amp_s / max(intensity, 1e-9)
    return np.round(x).astype(np.int32), sensitivity


def run(mag: float = 5.0, n_stations: int = 60, seed: int = 7, verbose: bool = True,
        background: bool = False) -> dict:
    rnd = np.random.default_rng(seed)
    engine = Engine({"archive": str(ROOT / "tmp" / "archive_sim.json"), "background_search": background})
    table = engine.travel
    lat0, lon0, depth0 = 10.5, -66.5, 10.0
    fired = []
    engine.add_listener(lambda kind, payload: fired.append((kind, SIM_NOW[0], payload)))
    SIM_NOW = [T0]

    stations = []
    for i in range(n_stations):
        dist = 20 + 580 * np.sqrt(rnd.uniform())
        ang = rnd.uniform(0, 360)
        from gqproxy.engine.geo import move_on_globe
        lat, lon = move_on_globe(lat0, lon0, dist, ang)
        alt = rnd.uniform(0, 1500)
        angle = float((gcd(lat0, lon0, lat, lon) / 40082.0) * 360.0)
        p = float(table.p_wave(depth0, angle))
        s = float(table.s_wave(depth0, angle))
        dist_geo = float(gcd_to_geo(float(gcd(lat0, lon0, lat, lon))))
        samples, sens = make_waveform(rnd, LEAD_S + p, LEAD_S + s, float(get_ratio(mag, dist_geo)),
                                      float(get_intensity(mag, dist_geo)))
        st = engine.add_station("AM", f"SIM{i:03d}", "EHZ", "00", float(lat), float(lon), alt, sens, "VELOCITY", "sim")
        engine.attach(st, FS)
        stations.append((st, samples, dist))
    engine.rebuild_if_needed(force=True)

    t_start = T0 - int(LEAD_S * 1000)
    seconds = int(LEAD_S + TAIL_S)
    first_event_ms = None
    for sec in range(seconds):
        now = t_start + (sec + 1) * 1000 + 3000                # records reach the engine ~3 s late
        SIM_NOW[0] = now
        for st, samples, _d in stations:
            engine.feed(st, t_start + sec * 1000, samples[sec * 100:(sec + 1) * 100], FS)
        engine.tick_100ms(now)
        if sec % 3 == 0:
            engine.tick_300ms(now)
        if background:
            # the search runs on its own thread; let it answer before the next second of the simulation
            analysis = engine.earthquake_analysis
            deadline = time.monotonic() + 20.0
            while analysis.pending and time.monotonic() < deadline:
                time.sleep(0.002)
                analysis.collect()
        if sec % 10 == 0:
            engine.tick_1s(now)
        if first_event_ms is None and any(k == "quake_create" for k, _t, _p in fired):
            first_event_ms = now
    kinds = [k for k, _t, _p in fired]
    quakes = engine.earthquakes
    result = {"clusters": len(engine.cluster_analysis.clusters), "kinds": kinds, "quakes": len(quakes)}
    ok = bool(quakes)
    if ok:
        q = max(quakes, key=lambda e: e.mag)
        err_km = float(gcd(q.lat, q.lon, lat0, lon0))
        hyp = q.cluster.last_valid
        result.update(lat=q.lat, lon=q.lon, depth=q.depth, mag=q.mag, origin_error_s=(q.origin - T0) / 1000.0,
                      err_km=err_km, quality=hyp.quality.summary if hyp and hyp.quality else None,
                      correct=hyp.correct_events if hyp else None, used=hyp.used_events if hyp else None,
                      pga=engine.quake_info(q)["max_pga"],
                      latency_s=None if first_event_ms is None else (first_event_ms - T0) / 1000.0)
        # a sensible solution: close to the truth, right magnitude, right time
        ok = err_km < 60 and abs(q.mag - mag) < 1.2 and abs(q.origin - T0) < 15_000
    if verbose:
        print(f"M{mag} with {n_stations} stations: clusters={result['clusters']} quakes={result['quakes']} "
              f"events fired: {dict((k, kinds.count(k)) for k in sorted(set(kinds)))}")
        if quakes:
            print(f"   located {result['err_km']:.1f} km from the truth, depth {result['depth']:.1f} km (true {depth0}), "
                  f"magnitude {result['mag']:.2f} (true {mag}), origin {result['origin_error_s']:+.1f} s, "
                  f"quality {result['quality']}, {result['correct']}/{result['used']} picks fit, "
                  f"PGA {result['pga']:.3f}, first alarm {result['latency_s']} s after the origin")
        for line in engine.log_lines:
            if "error" in line or "fail" in line:
                print("   " + line)
    return dict(result, ok=ok)


def main() -> int:
    mag = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    t0 = time.time()
    res = run(mag, n)
    print(f"simulation took {time.time() - t0:.1f}s")
    print("--- the same earthquake with the search on its own thread ---")
    t0 = time.time()
    back = run(mag, n, background=True)
    print(f"simulation took {time.time() - t0:.1f}s")
    same = res["ok"] and back["ok"] and all(
        abs(res[k] - back[k]) < 1e-9 for k in ("lat", "lon", "depth", "mag", "origin_error_s", "correct", "used"))
    print(f"{'ok    ' if same else 'FAIL  '} the located earthquake is the same in both modes")
    print("RESULT:", "PASS" if res["ok"] and back["ok"] and same else "FAIL")
    return 0 if res["ok"] and back["ok"] and same else 1


if __name__ == "__main__":
    sys.exit(main())
