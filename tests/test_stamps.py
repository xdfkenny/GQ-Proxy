"""parse_time_ms() answers what its strptime() formats answer, without asking them.

Every stream line of every server goes through it at each discovery; IRIS alone brings 44,561,
in a shape none of the formats read, and each of those cost five strptime() calls.

Run:  python tests/test_stamps.py
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.inventory import _parse_time_ms_strptime, parse_time_ms  # noqa: E402

FAILED = []


def check(cond: bool, what: str) -> None:
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        FAILED.append(what)


def main() -> int:
    print("--- fixed cases ---")
    cases = ["2026/12/10 04:19:23.123", "2026/12/10 04:19:23", "2026-12-10 04:19:23.5", "2026-12-10 04:19:23",
             "2026-12-10T04:19:23", "1999/01/01 00:00:00.001", "2026/02/29 23:59:59.999", "2026/13/01 00:00:00",
             "2026/02/30 00:00:00", "2026/12/10 24:00:00", "2026/12/10 04:19:60", "", None, "garbage",
             "2026/12/10 04:19", "  2026/12/10 04:19:23.123  ", "2026/12/10 04:19:23.123456", "2026-1-2 3:4:5",
             "2026-12-10T04:33:09.850000Z", "2026/12/10T04:19:23", "2026/12-10 04:19:23", "2026/12/10   04:19:23",
             "2026/12/10 04:19:23 UTC", "1979.12.20 10:44:22", "1984-7-11T15:37:22.5"]
    differing = [case for case in cases if parse_time_ms(case) != _parse_time_ms_strptime(case)]
    check(not differing, f"{len(cases)} fixed cases answer exactly as strptime() ({differing})")
    check(parse_time_ms("2026/12/10 04:19:23.123") == 1796876363123, "a stamp of the fleet is read to the millisecond")
    check(parse_time_ms("2026-12-10T04:33:09.850000Z") == 0, "IRIS's shape stays unread, as it always was")

    print("--- randomised against strptime() ---")
    rnd = random.Random(7)
    far = near = 0
    for _ in range(6000):
        year, month, day = rnd.randint(1971, 2099), rnd.randint(0, 13), rnd.randint(0, 31)
        hour, minute, second = rnd.randint(0, 24), rnd.randint(0, 61), rnd.randint(0, 61)
        first, second_sep = rnd.choice("/--."), rnd.choice("/--.")
        stamp = (f"{year:04d}{first}{month}{second_sep}{day}{rnd.choice([' ', ' ', 'T', '  '])}"
                 f"{hour}:{minute}:{second}{rnd.choice(['', '.5', '.123', '.123456', 'Z', '.850000Z', '.001', '.007', '.999'])}")
        quick, slow = parse_time_ms(stamp), _parse_time_ms_strptime(stamp)
        if abs(quick - slow) > 1:
            far += 1
            print(f"      {stamp!r}: quick {quick}, strptime() {slow}")
        near += quick != slow
    check(far == 0, f"6000 stamps after 1970 answer as strptime() ({far} differ)")
    print(f"      ({near} of them differ by one millisecond: the float cut of the old way)")
    print(f"RESULT: {'PASS' if not FAILED else f'FAIL ({len(FAILED)} failed)'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
