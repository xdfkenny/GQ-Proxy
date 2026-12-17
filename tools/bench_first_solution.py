"""How long a FIRST solution takes (no previous hypocenter), native vs numpy, per pick count."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import gqproxy.engine.hypocenter as hypo  # noqa: E402
from gqproxy.engine.earthquakes import EarthquakeAnalysis  # noqa: E402
from gqproxy.engine.travel import TravelTable  # noqa: E402
import bench_locator as bench  # noqa: E402

table = TravelTable.load()
coords = bench.load_stations()


class Ctx:
    def __init__(self, travel):
        self.travel = travel

    def note(self, *args):
        pass

    def log(self, *args):
        pass


print(f"native state: {hypo._NATIVE_STATE}")
for count, seed in ((5, 1), (6, 1), (10, 2), (15, 2), (30, 3), (60, 4)):
    events = bench.picks(table, coords, 34.05, -117.20, 10.0, count, seed)
    locator = hypo.Locator(table, hypo.FinderSettings(resolution=40.0))
    t0 = time.perf_counter()
    hyp = locator.run_finder(events, 34.05, -117.20, None, True)
    native_ms = (time.perf_counter() - t0) * 1000
    locator2 = hypo.Locator(table, hypo.FinderSettings(resolution=40.0))
    locator2._native_best_at_points = lambda *args: None
    t0 = time.perf_counter()
    hyp2 = locator2.run_finder(events, 34.05, -117.20, None, True)
    numpy_ms = (time.perf_counter() - t0) * 1000
    same = abs(hyp.lat - hyp2.lat) < 1e-6 and abs(hyp.lon - hyp2.lon) < 1e-6
    locator3 = EarthquakeAnalysis(Ctx(table), background=False)
    locator3.testing = True
    t0 = time.perf_counter()
    locator3.search(events, 34.05, -117.20, None)
    search_ms = (time.perf_counter() - t0) * 1000
    print(f"{count:2d} picks | native {native_ms:7.1f} ms | numpy {numpy_ms:8.1f} ms | "
          f"{numpy_ms / max(native_ms, 1e-9):4.1f}x | same {same} | full search {search_ms:7.1f} ms | "
          f"({hyp.lat:.3f},{hyp.lon:.3f} d{hyp.depth:.0f} c{hyp.correct})")
