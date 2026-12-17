"""Check the ported engine math against values computed by the original Java code.

Reference files in tmp/ref are produced by tools/gqjava/GQRef.java running the last
public GlobalQuake sources plus iirj 1.7 (the filter library shipped with the client).
Regenerate them with:  tools/gqjava/ref.sh

Run:  python tests/test_engine_math.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine import geo, intensity  # noqa: E402
from gqproxy.engine.filters import BANDS, BiquadBank, cascade_response, design_bandpass, filter_signal  # noqa: E402
from gqproxy.engine.travel import NO_ARRIVAL, TravelTable  # noqa: E402

REF = ROOT / "tests" / "fixtures" / "ref"
failures: list[str] = []
counts = {"ok": 0, "skip": 0}


def check(label, mine, ref, rtol=1e-9, atol=1e-12):
    if str(ref) == "err":                    # the Java call itself threw (table edge overflow)
        counts["skip"] += 1
        return
    mine = float(mine)
    ref = float(ref)
    if math.isnan(ref) or math.isnan(mine):
        ok = math.isnan(ref) and math.isnan(mine)
    elif ref == 0 or mine == 0:
        ok = abs(mine - ref) <= atol
    else:
        ok = abs(mine - ref) <= atol + rtol * abs(ref)
    if ok:
        counts["ok"] += 1
    else:
        failures.append(f"{label}: python {mine!r} != java {ref!r}")


def lines(name):
    p = REF / name
    if not p.exists():
        raise SystemExit(f"missing reference file {p}: run tools/gqjava/ref.sh")
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("Picked up")]


def ref_travel(tt: TravelTable):
    for l in lines("travel.txt"):
        w = l.split()
        if w[0] not in ("T", "R"):
            continue
        d, a = float(w[1]), float(w[2])
        vals = dict(x.split("=") for x in w[3:])
        check(f"P({d},{a})", tt.p_wave(d, a), vals["P"])
        check(f"Pf({d},{a})", tt.p_wave_fast(d, a), vals["Pf"])
        check(f"S({d},{a})", tt.s_wave(d, a), vals["S"])
        check(f"PKP({d},{a})", tt.pkp_wave(d, a), vals["PKP"])
        check(f"PKIKP({d},{a})", tt.pkikp_wave(d, a), vals["PKIKP"])


def ref_intensity():
    for l in lines("intensity.txt"):
        w = l.split()
        if w[0] == "I":
            m, d = float(w[1]), float(w[2])
            vals = dict(x.split("=") for x in w[3:])
            check(f"ratio({m},{d})", intensity.get_ratio(m, d), vals["ratio"])
            check(f"intensity({m},{d})", intensity.get_intensity(m, d), vals["int"], rtol=1e-9, atol=1e-9)
            check(f"acc({m},{d})", intensity.get_intensity_accelerometers(m, d), vals["acc"], rtol=1e-9, atol=1e-9)
        elif w[0] == "M":
            d, v = float(w[1]), float(w[2])
            vals = dict(x.split("=") for x in w[3:])
            check(f"getMagnitude({d},{v})", intensity.get_magnitude(d, v), vals["m"], rtol=0, atol=2e-6)
            check(f"getMagnitudeByRatio({d},{v})", intensity.get_magnitude_by_ratio(d, v), vals["mr"], rtol=0, atol=2e-6)
            check(f"getMagnitudeByAccelerometer({d},{v})", intensity.get_magnitude_by_accelerometer(d, v), vals["ma"], rtol=0, atol=2e-6)
        elif w[0] == "DC":
            check(f"depthCorrection({w[1]})", geo.depth_correction(float(w[1])), w[2])


def ref_geo():
    for l in lines("geo.txt"):
        w = l.split()
        if w[0] == "G":
            a, b, c, d, e, f = map(float, w[1:7])
            vals = dict(x.split("=") for x in w[7:])
            check(f"gcd({a},{b},{d},{e})", geo.great_circle_distance(a, b, d, e), vals["gcd"])
            check(f"angle({a},{b},{d},{e})", geo.calculate_angle(a, b, d, e), vals["ang"])
            check(f"geodist({a},{b},{c},{d},{e},{f})", geo.geological_distance(a, b, c, d, e, f), vals["geo"])
        elif w[0] == "MV":
            la, lo, dist, ang = map(float, w[1:5])
            r = geo.move_on_globe(la, lo, dist, ang)
            check(f"move lat({la},{lo},{dist},{ang})", r[0], w[6])
            check(f"move lon({la},{lo},{dist},{ang})", r[1], w[7])
        elif w[0] == "CG":
            check(f"gcdToGeo({w[1]})", geo.gcd_to_geo(float(w[1])), w[2])
        elif w[0] == "PGA":
            m, d, dep = map(float, w[1:4])
            check(f"pgaFunction({m},{d},{dep})", geo.pga_function(m, d, dep), w[4])


def java_random(seed: int, n: int) -> np.ndarray:
    """java.util.Random(seed).nextDouble(), n times (two LCG steps per value)."""
    mask = (1 << 48) - 1
    state = (seed ^ 0x5DEECE66D) & mask

    def nxt(bits):
        nonlocal state
        state = (state * 0x5DEECE66D + 0xB) & mask
        return state >> (48 - bits)

    return np.array([((nxt(26) << 27) + nxt(27)) * 2.0 ** -53 for _ in range(n)])


def ref_filters():
    for l in lines("filtercoef.txt"):
        w = l.split()
        if w[0] == "FR":
            fs, bi = float(w[1]), int(w[2])
            lo, hi = list(BANDS.values())[bi]
            sos = design_bandpass(3, fs, lo, hi)
            for part in [p.split() for p in " ".join(w[3:]).split(";")]:
                if len(part) != 3:
                    continue
                hz, re, im = map(float, part)
                h = cascade_response(sos, 2 * math.pi * hz / fs)
                check(f"H({fs:g},{bi},{hz:g}Hz).re", h.real, re, rtol=1e-7, atol=1e-9)
                check(f"H({fs:g},{bi},{hz:g}Hz).im", h.imag, im, rtol=1e-7, atol=1e-9)
        elif w[0] == "C":
            fs, bi = float(w[1]), int(w[2])
            lo, hi = list(BANDS.values())[bi]
            sos = design_bandpass(3, fs, lo, hi)
            if len(sos) != int(w[3].split("=")[1]):
                failures.append(f"fs={fs:g} band {bi}: {len(sos)} sections, iirj has {w[3]}")
    # filtered test signals: the iirj cascade exactly as WaveformTransformator drives it
    for fs in (20, 40, 100):
        blocks, cur = {}, None
        for l in lines(f"filter_{fs}.txt"):
            w = l.split()
            if w[0] == "F":
                cur = int(w[2])
                blocks[cur] = []
            elif w[0] == "S":
                blocks[cur].append((int(w[1]), float(w[2]), float(w[3]), float(w[4])))
        n = int(round(fs * 30))
        t = np.arange(n) / fs
        # Java creates Random(777) once, so band 1 and 2 continue the same sequence
        rnd = java_random(777, 3 * n)
        on = (t > 10) & (t < 16)
        burst = np.where(on, np.sin(2 * np.pi * 3.3 * t) * 4000 * np.exp(-(t - 10) * 0.7)
                         + np.sin(2 * np.pi * 0.2 * t) * 9000, 0.0)
        for bi, samples in blocks.items():
            x = (rnd[bi * n:(bi + 1) * n] - 0.5) * 60 + burst + 12345.678
            lo, hi = list(BANDS.values())[bi]
            y = filter_signal(design_bandpass(3, fs, lo, hi), x)
            last = cur_v = integ = deriv = 0.0
            got = {}
            for i in range(n):
                last = cur_v
                cur_v = y[i]
                integ = (integ + cur_v / fs) * 0.999
                deriv = (cur_v - last) * fs
                got[i] = (cur_v, integ, deriv)
            # measured agreement with iirj: band 0 (2-5 Hz, drives detection) <= 1e-9 relative;
            # the low and ultra-low bands are numerically ill-conditioned, so coefficients that
            # differ in the last bits grow to ~1e-4 relative on near-zero values
            rtol, atol = ((1e-8, 1e-6), (1e-4, 1e-5), (1e-3, 1e-2))[bi]
            for i, cv, vi, dv in samples:
                check(f"filter fs={fs} band={bi} i={i} value", got[i][0], cv, rtol=rtol, atol=atol)
                check(f"filter fs={fs} band={bi} i={i} integrated", got[i][1], vi, rtol=rtol, atol=atol)
                check(f"filter fs={fs} band={bi} i={i} derived", got[i][2], dv, rtol=rtol, atol=atol * 100)
        # the vectorised bank must equal the scalar cascade, for several stations at once
        ref_out = [filter_signal(design_bandpass(3, fs, lo, hi), x[:400]) for lo, hi in BANDS.values()]
        bank = BiquadBank(fs, 2)
        outs = np.empty((400, 3))
        bank = BiquadBank(fs, 2)
        for i in range(400):
            outs[i] = bank.process(np.array([x[i], x[i] * 0.5]))[:, 0]
        err = float(np.max(np.abs(outs - np.stack(ref_out, 1))))
        check(f"bank fs={fs} equals scalar cascade", err, 0.0, rtol=0, atol=1e-5)
        # station 1 sees half the input: a linear filter, so its output is half too
        bank = BiquadBank(fs, 2)
        outs = np.stack([bank.process(np.array([0.0, x[i]]))[:, 1] for i in range(400)])
        err = float(np.max(np.abs(outs - np.stack(ref_out, 1))))
        check(f"bank fs={fs} stations are independent", err, 0.0, rtol=0, atol=1e-5)


def ref_regions():
    cache = ROOT / "data" / "geo_cache.npz"
    if not cache.exists():
        print("geo cache missing: run tools/build_geo_cache.py (region checks skipped)")
        counts["skip"] += 80
        return
    t0 = time.time()
    reg = geo.Regions(cache)
    print(f"geo cache loaded in {time.time() - t0:.2f}s")
    wrong = 0
    for l in lines("region.txt"):
        if not l.startswith("REG "):
            continue
        left, region, extended, ocean, shore = [p.strip() for p in l[4:].split("|")]
        lat, lon = map(float, left.split())
        mine = reg.get_region(lat, lon)
        if mine != region:
            wrong += 1
            failures.append(f"region({lat},{lon}): python {mine!r} != java {region!r}")
        else:
            counts["ok"] += 1
        check(f"shoreline({lat},{lon})", reg.shoreline_distance(lat, lon), shore, rtol=1e-6, atol=1e-3)
    for l in lines("pga.txt"):
        if not l.startswith("MPGA "):
            continue
        lat, lon, dep, mag = map(float, l[5:].split()[:4])
        check(f"maxPGA({lat},{lon},{dep},{mag})", geo.get_max_pga(reg, lat, lon, dep, mag), l.split()[-1], rtol=1e-6, atol=1e-9)


def main() -> int:
    t0 = time.time()
    tt = TravelTable.load()
    print(f"travel table loaded in {time.time() - t0:.2f}s")
    ref_travel(tt)
    ref_intensity()
    ref_geo()
    ref_filters()
    ref_regions()
    print(f"checks OK: {counts['ok']}, skipped (Java itself throws): {counts['skip']}, failed: {len(failures)}")
    for f in failures[:25]:
        print("  " + f)
    if len(failures) > 25:
        print(f"  ... and {len(failures) - 25} more")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
