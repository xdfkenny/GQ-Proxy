"""The picks the engine announces for the phone nodes are the new ones, and each once.

Regression for 2026-12-10: nothing drained the banks' lists of new events, so the phone's
first pick was announced again every tick (the node was asked to record every 20 s for an
hour) and every pick since the start stayed in memory with its arrays.

    python tests/test_announce_picks.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.engine.detector import StationBank   # noqa: E402
from gqproxy.engine.engine import Engine   # noqa: E402


class Bank:
    """What the pass needs of a station bank: the real list and the real drain."""

    def __init__(self) -> None:
        self.new_events: list = []

    drain_new = StationBank.drain_new


def pick(net: str, sta: str):
    return SimpleNamespace(st=SimpleNamespace(net=net, sta=sta))


fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


engine = object.__new__(Engine)                 # no travel table needed: only the two attributes
engine.banks = {"50": Bank(), "190": Bank()}
engine.listeners = []
engine.logs = []
engine.log = engine.logs.append
heard: list = []
engine.add_listener(lambda kind, event: heard.append((kind, event.st.sta)))

fifty, idle = engine.banks["50"], engine.banks["190"]
fifty.new_events += [pick("AM", "R1818"), pick("VR", "HOME1"), pick("VR", "HOME1")]
idle.new_events += [pick("IU", "ANMO"), pick("VR", "HOME1")]
Engine.announce_picks(engine)
check("the phones' new picks are announced, each bank's in order",
      heard == [("station_pick", "HOME1"), ("station_pick", "HOME1"), ("station_pick", "HOME1")], str(heard))
Engine.announce_picks(engine)
Engine.announce_picks(engine)
check("and never again on the next passes", len(heard) == 3, str(heard))
check("the banks keep nothing of it", fifty.drain_new() == [] and idle.drain_new() == [])

fifty.new_events.append(pick("VR", "HOME1"))
fifty.new_events.append(pick("AM", "R0E8D"))
Engine.announce_picks(engine)
check("a pick that comes later is announced once", heard.count(("station_pick", "HOME1")) == 4 and len(heard) == 4)

fifty.new_events.append(pick("VR", "HOME1"))
engine.add_listener(lambda kind, event: 1 / 0)               # a listener that fails
Engine.announce_picks(engine)
check("a listener that fails does not stop the others", heard.count(("station_pick", "HOME1")) == 5)
check("nor the draining: the pick is not announced a sixth time on the next pass",
      (Engine.announce_picks(engine), heard.count(("station_pick", "HOME1")) == 5)[1])
check("and the failure is written to the log", len(engine.logs) == 1 and "ZeroDivisionError" in engine.logs[0], str(engine.logs))

print(f"RESULT test_announce_picks: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
