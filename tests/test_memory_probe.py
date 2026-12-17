"""The periodic memory line says by itself which types of object grew: the probe keeps the
counts of one line to the next.

    python tests/test_memory_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.memory import MemoryProbe, census, counts  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


class Kept:
    """Something the collector tracks, with a name of its own."""


class Vanishing:
    pass


probe = MemoryProbe(lambda message: None)
first = probe.growth()
check("the first call only counts", "counted" in first and "no type grew" not in first, first)
kept = [Kept() for _ in range(1200)]           # still alive when the next line comes
for _ in range(50_000):
        Vanishing()                            # gone before it
second = probe.growth()
check("the type that gained instances is named, with how many", "+1,200 tests.test_memory_probe.Kept" in second
      or ("1,200" in second and "Kept" in second), second)
check("a type that only lived between the lines is not reported", "Vanishing" not in second, second)
kept.clear()
third = probe.growth()
check("one that lost instances is not growth either", "Kept" not in third and ("no type grew" in third or third.count(",") < 3), third)
check("the blocks Python holds are reported as a difference", "blocks " in third and third.split("blocks ")[1].strip()[:1] in "+-", third)
check("every line reads as one line", all("\n" not in line for line in (first, second, third)))
check("a type with fewer than 100 instances is left out of the list", "Kept" not in probe.growth())
tiny = [Kept() for _ in range(7)]
check("...even when it is the only thing that grew", "Kept" not in probe.growth())
del tiny
check("counts() sees the types of the proxy and everything, not a top", counts()["function"] > 100 and counts()["gqproxy.memory.MemoryProbe"] >= 1)
lines = census()
check("the census on request still reads as before", lines[0].startswith("[mem]   ") and "objects tracked by the collector" in lines[0])

print(f"RESULT test_memory_probe: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
