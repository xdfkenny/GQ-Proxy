"""The E3WS candidate seeds the locator: a recent estimate near a cluster is its first guess."""
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.engine.engine import Engine  # noqa: E402
from gqproxy.engine.earthquakes import EarthquakeAnalysis  # noqa: E402
from gqproxy.engine.hypocenter import FinderSettings  # noqa: E402

checks = 0


def check(condition, message):
    global checks
    checks += 1
    assert condition, message


def bare_engine():
    """An Engine without its __init__: only the hint board is used here."""
    engine = object.__new__(Engine)
    engine._hints = deque(maxlen=8)
    engine._hints_lock = threading.Lock()
    return engine


now = int(time.time() * 1000)

# --- a fresh hint near the cluster is returned, newest first --------------------------
engine = bare_engine()
engine.note_hint(10.5, -66.9, 4.5, now - 1000)
engine.note_hint(10.6, -66.8, 4.8, now - 500)
hint = engine.hint_for(10.48, -66.88, now)
check(hint is not None and abs(hint[0] - 10.6) < 1e-9 and abs(hint[1] + 66.8) < 1e-9,
      f"the newest nearby hint wins: {hint}")
check(hint[2] == 4.8, "the hint carries its magnitude")

# --- far away: no hint ----------------------------------------------------------------
check(engine.hint_for(0.0, 0.0, now) is None, "a hint 1,000 km away is not this cluster's")

# --- old: no hint ---------------------------------------------------------------------
engine = bare_engine()
engine.note_hint(10.5, -66.9, 4.5, now - 120_000)
check(engine.hint_for(10.48, -66.88, now) is None, "a two-minute-old hint is stale")

# --- the locator starts at the hint ----------------------------------------------------
class Ctx:
    travel = None

    def __init__(self, seeded):
        self.seeded = seeded

    def hint_for(self, lat, lon):
        return self.seeded


def captured_start(seeded):
    analysis = EarthquakeAnalysis(Ctx(seeded), background=False)
    captured = {}
    analysis.search = lambda selected, lat0, lon0, previous: captured.update(lat0=lat0, lon0=lon0)
    cluster = SimpleNamespace(anchor_lat=10.48, anchor_lon=-66.88, previous=None)
    analysis.find_hypocenter([], cluster, FinderSettings())
    return captured


seeded = captured_start((10.9, -66.5, 4.5, now))
check(abs(seeded["lat0"] - 10.9) < 1e-9 and abs(seeded["lon0"] + 66.5) < 1e-9,
      f"the first search starts at the E3WS epicenter: {seeded}")
plain = captured_start(None)
check(abs(plain["lat0"] - 10.48) < 1e-9 and abs(plain["lon0"] + 66.88) < 1e-9,
      f"without a hint it starts at the cluster anchor: {plain}")

print(f"locator hint: {checks} checks passed")
