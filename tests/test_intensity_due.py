"""The station intensity round tells the clients about a station when something they show has
changed. The data delay is the delicate one: the client grows it by itself between two updates
and calls a station without data after five minutes, and it moves by seconds every round (that
alone was 94 of every 100 updates: a fifth of the loop thread).

    python tests/test_intensity_due.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.nativeserver import DELAY_TOLERANCE_S, intensity_due   # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def play(statuses: list[tuple], every: float = 1.0) -> list[tuple[float, tuple]]:
    """Rounds one after another (``every`` seconds apart); returns (time, status) of each update."""
    heard, heard_at, sent = None, 0.0, []
    for number, status in enumerate(statuses):
        clock = number * every
        if intensity_due(heard, *status, 0.0 if heard is None else clock - heard_at):
            heard, heard_at = (*status, clock), clock
            sent.append((clock, status))
    return sent


steady = (False, True, 2.0, 4)

check("a station never heard of is told at once", len(play([steady])) == 1)
check("the intensity is told exactly, the first time it moves",
      play([steady, (False, True, 2.001, 4)])[1][0] == 1.0)
check("event mode is told at once, on and off",
      [t for t, _ in play([steady, (True, True, 2.0, 4), (False, True, 2.0, 4), steady])] == [0.0, 1.0, 2.0])
check("data that stops being displayable is told", play([steady, (False, False, 2.0, 4), steady])[1][0] == 1.0)
check("a delay that jumps is told", play([steady, (False, True, 2.0, 40)])[1][0] == 1.0)
check("a delay that has hardly moved is not", len(play([steady, (False, True, 2.0, 5), (False, True, 2.0, 3)])) == 1)

# what the proxy sent for one station in thirty seconds, on 2026-12-10: intensity and event
# mode still, the delay jumping about (the client heard all twenty-one)
observed = [3, 4, 1, 3, 4, 5, 2, 3, 5, 6, 4, 5, 6, 4, 5, 8, 9, 8, 2, 3, 5]
sent = play([(False, True, 1.475, d) for d in observed])
check(f"that jitter is {len(sent)} updates in 21 rounds, not 21", len(sent) <= 2, str([t for t, _ in sent]))

# a station whose delay does not move at all: the client's figure grows by itself
hour = play([steady] * 3600)
gaps = [b - a for (a, _), (b, _) in zip(hour, hour[1:])]
check(f"it is told again every {min(gaps):.0f} to {max(gaps):.0f} s, so the client is never left alone",
      max(gaps) <= DELAY_TOLERANCE_S + 1.5, f"gaps {min(gaps):.1f}..{max(gaps):.1f}")
check("what the client shows never runs more than the tolerance past the truth",
      max(4 + gap for gap in gaps) <= 4 + DELAY_TOLERANCE_S + 1.5)

# a station a long way behind, and one at the edge of what the client still calls data
for true in (60, 200, 290):
    sent = play([(False, True, 2.0, true)] * 3600)
    gaps = [b - a for (a, _), (b, _) in zip(sent, sent[1:])]
    check(f"a station {true} s behind is told every {min(gaps):.0f} to {max(gaps):.0f} s",
          max(gaps) <= DELAY_TOLERANCE_S + 1.5, f"gaps {min(gaps):.1f}..{max(gaps):.1f}")
    check(f"  ...so the client, growing the figure by itself, shows at most {true + max(gaps):.0f} s and never takes it for one without data",
          true + max(gaps) < 300)

random.seed(20261210)
delays = [random.uniform(1, 9) for _ in range(8000)]
history: list = [None] * 8000
told = 0
for _ in range(60):
    for i in range(8000):
        delays[i] = min(12.0, max(0.0, delays[i] + random.uniform(-3, 3)))    # the jitter the proxy showed
        if intensity_due(history[i], False, True, 2.0, int(delays[i]), 0.0 if history[i] is None else 1.0):
            history[i] = (False, True, 2.0, int(delays[i]), 0.0)
            told += 1
share = 100 * told / (60 * 8000)
check(f"eight thousand jittering stations: {share:.0f} % of them are told in a round (were 75 %)", share <= 15)
print(f"      {told / 60:.0f} stations a second, {told / 60 / 64:.0f} packets")

# the same rule for every station at once (what the proxy runs) must decide exactly as the one
# above, round after round, with everything happening at once: jitter, intensities that move
# or stop being numbers, event mode, displayable data, stations far behind, negative delays
import math

import numpy as np

from gqproxy.nativeserver import Heard   # noqa: E402

random.seed(7)
COUNT, SIZE = 60, 100                     # station indexes used; the snapshot's arrays are larger
event_mode = np.zeros(SIZE, dtype=bool)
displayable = np.ones(SIZE, dtype=bool)
ratio = np.full(SIZE, 2.0)
delay_ms = np.full(SIZE, 4000.0)
one_by_one: dict = {}
together = Heard()
rounds = mismatches = told_together = 0
for tick in range(900):
    clock = float(tick)
    for i in random.sample(range(COUNT), 7):
        roll = random.random()
        if roll < 0.25:
            ratio[i] = max(0.0, ratio[i] + random.uniform(-1, 1))
        elif roll < 0.33:
            ratio[i] = float("nan") if random.random() < 0.5 else float("inf")
        elif roll < 0.45:
            event_mode[i] = not event_mode[i]
        elif roll < 0.55:
            displayable[i] = not displayable[i]
        else:
            delay_ms[i] = random.choice([random.uniform(-2000, 9000), random.uniform(59000, 61000), random.uniform(289000, 299000)])
    for i in range(COUNT):
        delay_ms[i] += random.uniform(-1500, 1500)
    index = np.array([i for i in range(COUNT) if i not in (3, 17)] + [-1, SIZE + 5], dtype=np.int64)
    index = index[(index >= 0) & (index < len(ratio))]
    rows, intensity, late, event = together.due(index, event_mode, displayable, ratio, delay_ms, clock)
    got = {int(row): (float(intensity[k]), int(late[k]), bool(event[k])) for k, row in enumerate(rows)}
    wanted = {}
    for i in index.tolist():
        status = (bool(event_mode[i]), bool(displayable[i]), round(float(ratio[i]), 3), int(delay_ms[i]) // 1000)
        previous = one_by_one.get(i)
        if intensity_due(previous, *status, 0.0 if previous is None else clock - previous[4]):
            one_by_one[i] = (*status, clock)
            wanted[i] = (status[2], status[3], status[0])
    rounds += 1
    told_together += len(got)

    def close(a, b) -> bool:               # intensity, delay, event mode: a NaN intensity equals another
        return ((math.isnan(a[0]) and math.isnan(b[0])) or a[0] == b[0]) and a[1:] == b[1:]

    if not (got.keys() == wanted.keys() and all(close(got[k], wanted[k]) for k in got)):
        mismatches += 1
        if mismatches <= 3:
            print(f"   round {tick}: together {sorted(got.items())[:4]}\n            one by one {sorted(wanted.items())[:4]}")
check(f"{rounds} rounds side by side decide the same ({told_together} tellings)", mismatches == 0)
check("an index outside the snapshot's arrays never gets a slot", bool(np.isnan(together.when[SIZE:]).all()))
check("a station left out of a round is not told in it", 3 not in got and 17 not in got)

print(f"RESULT test_intensity_due: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
