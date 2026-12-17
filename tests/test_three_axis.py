"""Tests for the three-axis ring used by the single-station (E3WS) fast path."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gqproxy.three_axis import AxisRing  # noqa: E402

checks = 0


def check(condition, message):
    global checks
    checks += 1
    assert condition, message


def batch(start_ms, rate, n):
    samples = np.array([[i, i + 1, i + 2] for i in range(n)], dtype=np.int32)
    return start_ms, rate, samples


# --- contiguous batches at 100 Hz, a whole window is returned -------------------------
ring = AxisRing(seconds=20)
t0 = 1_700_000_000_000
ring.add(*batch(t0, 100.0, 500))                       # 5 s
ring.add(*batch(t0 + 5000, 100.0, 500))                # next 5 s
ring.add(*batch(t0 + 10000, 100.0, 500))               # next 5 s
x, y, z = ring.window(t0 + 2000, t0 + 5000)
check(len(x) == 300, f"300 samples expected, got {len(x)}")
check(x[0] == 200 and z[0] == 202, f"window starts at the right sample: {x[0]}, {z[0]}")
check(x[-1] == 499, f"window ends at the right sample: {x[-1]}")

# --- a window that is not covered whole is refused -----------------------------------
check(ring.window(t0 - 100, t0 + 1000) is None, "before the ring starts: no window")
check(ring.window(t0 + 1000, t0 + 16000) is None, "past the ring end: no window")

# --- trimming keeps at most `seconds` of samples -------------------------------------
ring = AxisRing(seconds=2)
ring.add(*batch(t0, 100.0, 100))
ring.add(*batch(t0 + 1000, 100.0, 100))
ring.add(*batch(t0 + 2000, 100.0, 100))
first, end = ring.extent()
check(end - first <= 2100, f"ring trimmed to ~2 s, kept {end - first} ms")
check(ring.window(t0 + 1000, t0 + 3000) is not None, "the last two seconds are still there")

# --- the measured rate wobbles by hundredths: the ring must not reset -----------------
ring = AxisRing(seconds=20)
ring.add(*batch(t0, 100.0, 500))
ring.add(*batch(t0 + 5000, 100.1, 500))
ring.add(*batch(t0 + 10000, 99.9, 500))
check(ring.window(t0, t0 + 15000) is not None,
      "a 0.1 Hz wobble in the measured rate is not a rate change")

# --- a rate change resets the ring ---------------------------------------------------
ring = AxisRing()
ring.add(*batch(t0, 100.0, 100))
ring.add(*batch(t0 + 1000, 50.0, 50))
check(ring.extent() == (t0 + 1000, t0 + 2000), f"rate change resets: {ring.extent()}")
check(ring.window(t0, t0 + 1000) is None, "old samples are gone after a rate change")

# --- a gap inside the requested range is refused -------------------------------------
ring = AxisRing()
ring.add(*batch(t0, 100.0, 100))
ring.add(*batch(t0 + 1100, 100.0, 100))               # 100 ms hole
check(ring.window(t0, t0 + 2000) is None, "a hole is not a window")
check(ring.window(t0, t0 + 1000) is not None, "the piece without the hole is fine")

# --- fractional rates: 50 Hz samples every 20 ms -------------------------------------
ring = AxisRing()
ring.add(*batch(t0, 50.0, 100))                        # 2 s
check(ring.window(t0, t0 + 2000) is not None, "50 Hz window")
check(len(ring.window(t0, t0 + 2000)[0]) == 100, "100 samples at 50 Hz")

# --- reset on demand -----------------------------------------------------------------
ring.reset()
check(ring.extent() is None and ring.window(t0, t0 + 1000) is None, "reset empties the ring")

print(f"three_axis: {checks} checks passed")
