"""Compare the ported hypocenter search with GlobalQuake's real EarthquakeAnalysis.

tests/fixtures/ref/locate_*.txt come from tools/gqjava/GQLocate.java: the original search run on
synthetic earthquakes (stations around a true epicentre, TauP travel times plus noise and
outliers), including the confidence intervals, magnitude selection and quality classes.

Run:  python tests/test_locator.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.hypocenter import (DEFAULT, DISPLACEMENT, VELOCITY, FinderSettings, Hypocenter, Locator,  # noqa: E402
                                       MagnitudeReading, PreliminaryHypocenter, Quality, PickedEvent, select_magnitude)
from gqproxy.engine.geo import great_circle_distance  # noqa: E402
from gqproxy.engine.travel import TravelTable  # noqa: E402
from tests.test_engine_math import java_random  # noqa: E402

REF = ROOT / "tests" / "fixtures" / "ref"
TYPES = ("UNKNOWN", "ACCELERATION", "VELOCITY", "DISPLACEMENT")


def parse(name: str) -> dict:
    out = {"events": [], "polys": [], "mags": [], "quality": []}
    for l in (REF / name).read_text(encoding="utf-8").splitlines():
        w = l.split()
        if not w:
            continue
        if w[0] == "SET":
            out["set"] = w[1:]
        elif w[0] == "ROOT":
            out["root"] = (float(w[1]), float(w[2]))
        elif w[0] == "EVENT":
            out["events"].append(PickedEvent(int(w[5]), float(w[2]), float(w[3]), float(w[4]), float(w[6])))
        elif w[0].startswith("FIND"):
            out["find_far" if "far=true" in w[1] else "find_near"] = [float(x) for x in w[2:]]
        elif w[0] == "POST":
            out["post"] = [float(x) for x in w[1:]]
        elif w[0] == "DEPTH":
            out["depth"] = (float(w[1]), float(w[2]))
        elif w[0] == "POLY":
            parts = [p.strip().split() for p in " ".join(w[5:]).split(";")]
            out["polys"].append((int(w[1]), float(w[2]), int(w[3]), int(w[4]), [float(p[0]) for p in parts if p]))
        elif w[0] == "MAG":
            body = " ".join(w[1:])
            left, res = body.split("=>")
            for item in left.split(";"):
                item = item.strip()
                if not item:
                    continue
                a = item.split()
                out["mags"].append((MagnitudeReading(float(a[0]), float(a[1]), int(a[2]), a[3]), float(res)))
            out["mag_results"] = out.get("mag_results", []) + [float(res)]
        elif w[0] == "QUALITY":
            out["quality"].append([int(x) for x in w[1:]])
    return out


def run(name: str, table: TravelTable, verbose=True) -> int:
    ref = parse(name)
    n, noise, outliers = int(ref["set"][1]), float(ref["set"][6]), int(ref["set"][7])
    events = ref["events"]                # the reference lists every synthetic arrival
    assert len(events) == n
    fails = []
    loc = Locator(table, FinderSettings())
    root = ref["root"]
    t0 = time.time()
    far = loc.run_finder(events, root[0], root[1], None, True)
    t_far = time.time() - t0
    near = loc.run_finder(events, root[0], root[1], None, False)
    t_near = time.time() - t0 - t_far

    def cmp(label, mine, refv, tol=1e-6):
        if mine is None:
            fails.append(f"{name} {label}: python found nothing, java {refv}")
            return
        if not (abs(mine - refv) <= tol * max(1.0, abs(refv))):
            fails.append(f"{name} {label}: python {mine!r} != java {refv!r}")

    for label, hyp, refv in (("FIND far", far, ref["find_far"]), ("FIND near", near, ref["find_near"])):
        cmp(label + ".lat", hyp.lat, refv[0], 1e-7)
        cmp(label + ".lon", hyp.lon, refv[1], 1e-7)
        cmp(label + ".depth", hyp.depth, refv[2], 1e-9)
        if hyp.origin != int(refv[3]):
            fails.append(f"{name} {label}.origin: {hyp.origin} != {int(refv[3])}")
        cmp(label + ".err", hyp.err, refv[4], 1e-6)
        if hyp.correct != int(refv[5]):
            fails.append(f"{name} {label}.correct: {hyp.correct} != {int(refv[5])}")
    loc.refresh(events, near)
    cmp("POST.lat", near.lat, ref["post"][0], 1e-7)
    cmp("POST.err", near.err, ref["post"][4], 1e-6)
    if near.correct != int(ref["post"][5]):
        fails.append(f"{name} POST.correct {near.correct} != {int(ref['post'][5])}")
    lo, hi = loc.depth_interval(events, near)
    cmp("DEPTH.min", lo, ref["depth"][0], 1e-9)
    cmp("DEPTH.max", hi, ref["depth"][1], 1e-9)
    polys = loc.polygon_intervals(events, near)
    if len(polys) != len(ref["polys"]):
        fails.append(f"{name}: {len(polys)} polygons, java {len(ref['polys'])}")
    for k, (mine, refp) in enumerate(zip(polys, ref["polys"])):
        if mine[0] != refp[0]:
            fails.append(f"{name} POLY{k}.n {mine[0]} != {refp[0]}")
        worst = max((abs(a - b) for a, b in zip(mine[2], refp[4])), default=0.0)
        if worst > 1e-6:
            fails.append(f"{name} POLY{k}: lengths differ by up to {worst:.3f} km")
        if mine[3] != refp[2] or mine[4] != refp[3]:
            fails.append(f"{name} POLY{k} origins {mine[3:]} != {refp[2:4]}")
    if verbose:
        true = ref["set"]
        err_km = float(great_circle_distance(far.lat, far.lon, float(true[2]), float(true[3])))
        print(f"{name}: {n} arrivals, noise {noise:.0f} ms, {outliers/10:.1f}% outliers -> "
              f"located {err_km:.1f} km from the truth, depth {far.depth:.1f} (true {float(true[4]):.1f}), "
              f"{far.correct}/{n} correct; far search {t_far*1000:.0f} ms, near {t_near*1000:.0f} ms; "
              f"{len(fails)} mismatches")
        for f in fails[:8]:
            print("   " + f)
    return len(fails)


def main() -> int:
    table = TravelTable.load()
    bad = 0
    for name in ("locate_a.txt", "locate_b.txt", "locate_c.txt"):
        bad += run(name, table)
    # magnitude selection and quality classes against the Java dumps
    mags, quality = [], []
    for name in ("locate_a.txt", "locate_b.txt", "locate_c.txt"):
        ref = parse(name)
        # readings of consecutive tests share one result value; split on each new "=>" line
        text = (REF / name).read_text(encoding="utf-8").splitlines()
        for l in text:
            if l.startswith("MAG"):
                body, res = l[3:].split("=>")
                items = [i.split() for i in body.split(";") if i.strip()]
                mags.append(([MagnitudeReading(float(a[0]), float(a[1]), int(a[2]), a[3]) for a in items], float(res)))
            elif l.startswith("QUALITY"):
                quality.append([int(x) for x in l.split()[1:]])
    for k, (readings, result) in enumerate(mags):
        mine = select_magnitude(list(readings))
        if not (abs(mine - result) <= 1e-6 or (math.isnan(mine) and math.isnan(result))):
            bad += 1
            print(f"MAG #{k}: python {mine} != java {result}")
    # the quality inputs are the fixed cases of GQLocate.java; only the resulting classes are dumped
    cases = ((0.5, 5, 2, 3, 20, 95), (3.5, 30, 40, 20, 9, 70), (25, 120, 70, 80, 4, 40), (1.0, 7.5, 11.9, 12.1, 7, 55.1))
    for k, classes in enumerate(quality):
        q = Quality(*cases[k % len(cases)])        # every reference file repeats the same four cases
        mine = [q.summary, q.quality_origin.quality_class, q.quality_depth.quality_class, q.quality_ns.quality_class,
                q.quality_ew.quality_class, q.quality_stations.quality_class, q.quality_percentage.quality_class]
        if mine != classes:
            bad += 1
            print(f"QUALITY #{k}: python {mine} != java {classes}")
    print(f"magnitude selection: {len(mags)} lists, quality classes: {len(quality)} cases")
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad} mismatches)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
