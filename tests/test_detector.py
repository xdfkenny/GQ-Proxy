"""Compare the vectorised detector with GlobalQuake's real BetterAnalysis, sample by sample.

tests/fixtures/ref/analysis_<fs>.txt are produced by tools/gqjava/GQAnalysis.java: the original class
fed with synthetic signals (noise, a P-like arrival after 80 s, a coda and a second
arrival) for five station types: velocity, accelerometer, unknown sensitivity,
displacement and a strongly amplified one. Every sample's internal state is dumped.

Run:  python tests/test_detector.py [fs ...]      (default 100 40 20)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.detector import INIT, StationBank  # noqa: E402
from tests.test_engine_math import java_random  # noqa: E402

REF = ROOT / "tests" / "fixtures" / "ref"
START = 1_700_000_000_000
SIGNAL_SECONDS = 130
# 20, 40 and 100 sps use the coefficients the client's iirj built, so every value must be exactly equal
TOLERANCE = 0.0


def signal(fs: float, rnd: np.ndarray, amp: float, dc: float) -> np.ndarray:
    """GQAnalysis.signal, then the per-station amplitude and offset, rounded like (int) Math.round."""
    n = int(round(fs * SIGNAL_SECONDS))
    t = np.arange(n) / fs
    s = (rnd - 0.5) * 60
    on1 = (t >= 80) & (t < 84)
    on2 = (t >= 84) & (t < 112)
    on3 = (t >= 116) & (t < 119)
    s = s + np.where(on1, np.sin(2 * np.pi * 3.3 * t) * 1800 * np.exp(-(t - 80) * 0.9)
                     + np.sin(2 * np.pi * 0.7 * t) * 500 * np.exp(-(t - 80) * 0.5), 0.0)
    s = s + np.where(on2, np.sin(2 * np.pi * 2.4 * t) * 120 * np.exp(-(t - 84) * 0.08), 0.0)
    s = s + np.where(on3, np.sin(2 * np.pi * 4.1 * t) * 350 * np.exp(-(t - 116) * 1.5), 0.0)
    return np.floor(s * amp + dc + 0.5)          # (int) Math.round(double) = floor(x + 0.5)


def parse_ref(fs: int):
    stations, samples, secs, evlines = [], {}, {}, []
    for l in (REF / f"analysis_{fs}.txt").read_text(encoding="utf-8").splitlines():
        w = l.split()
        if not w:
            continue
        if w[0] == "ST":
            stations.append({"sens": float(w[2]), "input": w[3], "amp": float(w[4].split("=")[1]),
                             "dc": float(w[5].split("=")[1])})
        elif w[0] == "S":
            s, i = int(w[1]), int(w[2])
            rec = {"time": int(w[3]), "status": int(w[4])}
            for name, v in zip(("short", "medium", "third", "long", "special", "offset", "max_ratio",
                                "max_velocity", "event_timer"), w[5:14]):
                rec[name] = float(v)
            if len(w) > 14:
                assert w[14] == "E"
                e = w[15:]
                rec["ev"] = {"start": int(e[0]), "end": int(e[1]), "valid": e[2] == "true", "p_wave": int(e[3]),
                             "max_ratio": float(e[4]), "max_velocity": float(e[5]), "low": float(e[6]),
                             "ultra": float(e[7]), "updates": int(e[8])}
            samples.setdefault(s, {})[i] = rec
        elif w[0] == "SEC":
            secs[(int(w[1]), int(w[2]))] = float(w[3])
        elif w[0] == "EV":
            evlines.append(w)
    return stations, samples, secs, evlines


def run(fs: int, verbose: bool = True, mode: str | None = None) -> int:
    stations, ref, ref_secs, evlines = parse_ref(fs)
    period = 1000.0 / fs
    n = int(round(fs * SIGNAL_SECONDS))
    bank = StationBank(float(fs), log_seconds=200.0, store_minutes=5.0)
    mode = mode or ("native" if bank.native else "numpy")
    idx = [bank.add_station({"id": f"ST{s}", "sensitivity": st["sens"], "input": st["input"]})
           for s, st in enumerate(stations)]
    rnd = java_random(4242, len(stations) * n)
    sig = [signal(fs, rnd[s * n:(s + 1) * n], st["amp"], st["dc"]).astype(np.int32) for s, st in enumerate(stations)]
    got: dict[int, list] = {s: [] for s in range(len(stations))}
    fails: list[str] = []
    checked = [0]
    mine_sec = {}

    def snap(r, t, g):
        i = int(g.ids[r])
        rec = {"time": int(t), "status": int(g.status[r]), "short": float(g.short[r]), "medium": float(g.medium[r]),
               "third": float(g.third[r]), "long": float(g.long[r]), "special": float(g.special[r]),
               "offset": float(g.offset[r]), "max_ratio": float(g.max_ratio[r]),
               "max_velocity": float(g.max_velocity[r]), "event_timer": int(g.event_timer[r])}
        if g.has_ev[r]:
            rec["ev"] = {"start": int(g.ev_start[r]), "end": int(g.ev_end[r]), "valid": bool(g.ev_valid[r]),
                         "p_wave": int(g.ev_pwave[r]), "max_ratio": float(g.ev_maxratio[r]),
                         "max_velocity": float(g.ev_maxvel[r]), "low": float(g.ev_maxvel_low[r]),
                         "ultra": float(g.ev_maxvel_ultra[r]), "updates": int(g.ev_updates[r])}
        got[i].append(rec)

    def trace(kind, k, g, c, t, alive=None):
        rows = range(c) if alive is None else [r for r in range(c) if alive[r]]
        for r in rows:
            snap(r, t[r], g)

    def native_trace(kind, station, a, _c, _t):
        """the same snapshot, read from the compiled detector's station and event structures"""
        rec = {"time": int(a.sample_time), "status": int(a.status), "short": a.short_avg, "medium": a.medium_avg,
               "third": a.third_avg, "long": a.long_avg, "special": a.special_avg, "offset": a.initial_offset,
               "max_ratio": a.max_ratio, "max_velocity": a.max_velocity, "event_timer": int(a.event_timer)}
        if a.n_events:
            bank._rebind()                   # the event table grows while the record is being analysed
            e = bank.nb.events[a.events[0]]
            rec["ev"] = {"start": e.start, "end": e.end, "valid": e.valid != 0, "p_wave": e.p_wave,
                         "max_ratio": e.max_ratio, "max_velocity": e.max_velocity, "low": e.max_velocity_low,
                         "ultra": e.max_velocity_ultra, "updates": e.updates_count}
        got[station].append(rec)

    bank.trace = native_trace if mode == "native" else trace
    t0 = time.time()
    for i in range(n):
        t = START + int(i * period)
        now = START + int((i + 1) * period) + 2000
        for s in range(len(stations)):
            bank.feed(idx[s], t, sig[s][i:i + 1])
        bank.tick(now)
        if i % int(round(fs)) == 0 and i > 0:        # the one-second maintenance, as the Java harness does
            bank.second(t)
            m60 = bank.max_ratio_60s()
            for s in range(len(stations)):
                mine_sec[(s, t)] = float(m60[idx[s]])
    elapsed = time.time() - t0

    worst = [0.0, ""]        # largest relative deviation seen, and where

    def cmp(where, a, b, label=""):
        """Discrete values must be equal; floats may deviate by TOLERANCE (the filter coefficients
        are derived analytically here, so they differ from iirj's in their last bits)."""
        checked[0] += 1
        if isinstance(b, float):
            ok = a == b
            if not ok:
                relative = abs(a - b) / abs(b)
                if relative > worst[0]:
                    worst[0] = relative
                    worst[1] = f"{where} {label}: {a!r} vs {b!r}"
                ok = relative <= TOLERANCE
        else:
            ok = a == b
        if not ok and len(fails) < 400:
            fails.append(f"{where} {label}: python {a!r} != java {b!r}")

    for s in range(len(stations)):
        # the very first sample only builds the filters; GlobalQuake reports it as INIT with zeroed state
        mine = [{"time": START, "status": INIT, "short": 0.0, "medium": 0.0, "third": 0.0, "long": 0.0,
                 "special": 0.0, "offset": 0.0, "max_ratio": 0.0, "max_velocity": 0.0, "event_timer": 0}] + got[s]
        if len(mine) != len(ref[s]):
            fails.append(f"station {s}: {len(mine)} samples traced, java has {len(ref[s])}")
        for i, (m, r) in enumerate(zip(mine, [ref[s][k] for k in sorted(ref[s])])):
            where = f"st{s} i={i}"
            cmp(where, m["time"], r["time"], label="time")
            cmp(where, m["status"], r["status"], label="status")
            for name in ("short", "medium", "third", "long", "special", "offset"):
                cmp(where, m[name], r[name], label=name)
            cmp(where, m["max_ratio"], r["max_ratio"], label="max_ratio")
            cmp(where, m["max_velocity"], r["max_velocity"], label="max_velocity")
            cmp(where, m["event_timer"], r["event_timer"], label="event_timer")
            if "ev" in r or "ev" in m:
                if "ev" not in m or "ev" not in r:
                    cmp(where, "ev" in m, "ev" in r, label="has event")
                    continue
                me, re_ = m["ev"], r["ev"]
                for name in ("start", "end", "valid", "p_wave", "updates"):
                    cmp(where, me[name], re_[name], label="event." + name)
                for name, key in (("max_ratio", "max_ratio"), ("max_velocity", "max_velocity"), ("low", "low"),
                                  ("ultra", "ultra")):
                    cmp(where, me[name], re_[key], label="event." + name)
    for (s, t), v in ref_secs.items():
        cmp(f"st{s} SEC t={t}", mine_sec.get((s, t), float("nan")), v, label="maxRatio60S")
    if mode == "native":
        # the Python event lists must mirror what the compiled detector holds once the journal is applied
        for s in range(len(stations)):
            a = bank.nb.stations[idx[s]]
            table = bank.nb.events
            held = [table[k] for k in a.events[:a.n_events]]        # the compiled detector's list, newest first
            mine = bank.events[idx[s]]
            cmp(f"st{s} event list", [e.start for e in mine], [e.start for e in held], label="events")
            cmp(f"st{s} live events", all(e.live is not None for e in mine), True, label="live")
    bank.close()

    kinds = {}
    for w in evlines:
        kinds[w[2]] = kinds.get(w[2], 0) + 1
    if verbose:
        print(f"fs={fs} [{mode}]: {checked[0]} checks, {len(fails)} mismatches, "
              f"java events: {kinds}, {elapsed:.1f}s ({n} ticks); worst relative deviation {worst[0]:.1e} "
              f"({worst[1]})")
        for f in fails[:12]:
            print("   " + f)
    return len(fails)


def main() -> int:
    from gqproxy.engine import native_engine
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    modes = [a[2:] for a in sys.argv[1:] if a.startswith("--")]
    rates = [int(a) for a in args] or [100, 40, 20]
    # both implementations are compared with the original class: the compiled one and the numpy one
    available = native_engine.available()
    modes = modes or (["native", "numpy"] if available else ["numpy"])
    library = native_engine._lib
    bad = 0
    for mode in modes:
        native_engine._lib = library if (mode == "native" and available) else False
        for fs in rates:
            bad += run(fs, mode=mode)
    native_engine._lib = library
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad} mismatches)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
