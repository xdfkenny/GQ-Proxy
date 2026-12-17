"""Event (one detection on one station) and GlobalQuake's P-wave picker."""
from __future__ import annotations

import numpy as np

MIN_EVENT_DIFF = 3000                       # ms
RECALCULATE_P_WAVE_THRESHOLDS = (16.0, 32.0, 64.0, 128.0, 512.0, 2048.0)
SPECIAL_PERCENTILE = (0.08, 0.12, 0.18, 0.24, 0.32, 0.40, 0.48)
SLOW_THRESHOLD_MULTIPLIERS = (1.12, 1.5, 1.9, 2.2, 2.4, 2.5, 2.6)
MAX_DOUBLE = float.fromhex("0x1.fffffffffffffp+1023")


class Event:
    """GlobalQuake's Event. Times are epoch milliseconds; ``end`` 0 means still running.

    With the compiled detector (``live`` set) the changing fields are read straight from the
    library's event table; with the numpy detector they are kept in this object.
    """
    __slots__ = ("station", "start", "first_log_time", "cluster", "using_ratio", "id", "st", "is_s_wave", "live",
                 "_end", "_p_wave", "_max_ratio", "_valid", "_updates_count", "_next_p_wave_calc",
                 "has_buffer", "_max_velocity", "_max_velocity_low", "_max_velocity_ultra", "_ultra_stepped",
                 "_around")

    def __init__(self, station: int, start: int, first_log_time: int, using_ratio: bool, live=None):
        self.station = station
        self.start = start
        self.first_log_time = first_log_time
        self.cluster = None
        self.is_s_wave = False
        self.using_ratio = using_ratio
        self.id = f"{station}:{start}"
        self._around = None                # the free picks around it when it was last tried as a cluster seed
        self.st = None                    # the Station analysing it (set by the bank)
        self.live = live                  # native_engine.Event when the compiled detector owns this event
        self.has_buffer = True            # removeBuffer() (the 1-second maintenance) ends the re-picking
        if live is None:
            self.end = 0
            self.p_wave = 0
            self.max_ratio = 0.0
            self.valid = True
            self.updates_count = 1
            self.next_p_wave_calc = -1
            self.max_velocity = self.max_velocity_low = self.max_velocity_ultra = 0.0
            self.ultra_stepped = 0.0

    @property
    def end(self) -> int:
        live = self.live
        return live.end if live is not None else self._end

    @end.setter
    def end(self, value: int) -> None:
        if self.live is not None:
            self.live.end = value
        else:
            self._end = value

    @property
    def p_wave(self) -> int:
        live = self.live
        return live.p_wave if live is not None else self._p_wave

    @p_wave.setter
    def p_wave(self, value: int) -> None:
        if self.live is not None:
            self.live.p_wave = value
        else:
            self._p_wave = value

    @property
    def valid(self) -> bool:
        live = self.live
        return live.valid != 0 if live is not None else self._valid

    @valid.setter
    def valid(self, value: bool) -> None:
        if self.live is not None:
            self.live.valid = 1 if value else 0
        else:
            self._valid = bool(value)

    @property
    def updates_count(self) -> int:
        live = self.live
        return live.updates_count if live is not None else self._updates_count

    @updates_count.setter
    def updates_count(self, value: int) -> None:
        if self.live is not None:
            self.live.updates_count = value
        else:
            self._updates_count = value

    @property
    def next_p_wave_calc(self) -> int:
        live = self.live
        return live.next_p_wave_calc if live is not None else self._next_p_wave_calc

    @next_p_wave_calc.setter
    def next_p_wave_calc(self, value: int) -> None:
        if self.live is not None:
            self.live.next_p_wave_calc = value
        else:
            self._next_p_wave_calc = value

    @property
    def max_ratio(self) -> float:
        live = self.live
        return live.max_ratio if live is not None else self._max_ratio

    @max_ratio.setter
    def max_ratio(self, value: float) -> None:
        if self.live is not None:
            self.live.max_ratio = value
        else:
            self._max_ratio = value

    @property
    def max_velocity(self) -> float:
        live = self.live
        return live.max_velocity if live is not None else self._max_velocity

    @max_velocity.setter
    def max_velocity(self, value: float) -> None:
        if self.live is not None:
            self.live.max_velocity = value
        else:
            self._max_velocity = value

    @property
    def max_velocity_low(self) -> float:
        live = self.live
        return live.max_velocity_low if live is not None else self._max_velocity_low

    @max_velocity_low.setter
    def max_velocity_low(self, value: float) -> None:
        if self.live is not None:
            self.live.max_velocity_low = value
        else:
            self._max_velocity_low = value

    @property
    def max_velocity_ultra(self) -> float:
        live = self.live
        return live.max_velocity_ultra if live is not None else self._max_velocity_ultra

    @max_velocity_ultra.setter
    def max_velocity_ultra(self, value: float) -> None:
        if self.live is not None:
            self.live.max_velocity_ultra = value
        else:
            self._max_velocity_ultra = value

    @property
    def ultra_stepped(self) -> float:
        live = self.live
        return live.ultra_stepped if live is not None else self._ultra_stepped

    @ultra_stepped.setter
    def ultra_stepped(self, value: float) -> None:
        if self.live is not None:
            self.live.ultra_stepped = value
        else:
            self._ultra_stepped = value

    @property
    def has_ended(self) -> bool:
        return self.end != 0

    def max_velocity_of(self, magnitude_type: str) -> float:
        if magnitude_type == "LOW_FREQ":
            return self.max_velocity_low
        if magnitude_type == "ULTRA_LOW_FREQ":
            return self.max_velocity_ultra
        return self.max_velocity

    def __repr__(self):
        return (f"Event(st={self.station}, start={self.start}, end={self.end}, p={self.p_wave}, "
                f"ratio={self.max_ratio:.1f}, valid={self.valid})")


def closest_index(times: np.ndarray, time_ms: int) -> int:
    """WaveformBuffer.getClosestIndex: binary search returning the first entry whose time is
    greater than the target (quirks of the original included)."""
    low, high = 0, len(times) - 1
    while high - low > 1:
        mid = (low + high) // 2
        if times[mid] > time_ms:
            high = mid
        else:
            low = mid
    return high


def find_p_wave(times: np.ndarray, ratio: np.ndarray, medium: np.ndarray, special: np.ndarray,
                start: int, level: int) -> int:
    """Event.findPWaveMethod1 on a station's valid log window (oldest first). Returns ms or -1.
    ``level`` is GlobalQuake's nextPWaveCalc after its increment: 0 for the first pick."""
    if len(times) == 0:
        return -1
    if level == 0:
        # Java: 60.0 / 0 is +Infinity, (long) of which is Long.MAX_VALUE: no look-back limit
        look_back = start - (2 ** 63 - 1)
    else:
        look_back = start - int((60.0 / level) * 1000)
    # forward pass from the look-back point up to the trigger
    i0 = closest_index(times, look_back)
    n = len(times)
    up = times[i0:n]
    take = up <= start
    m = int(take.sum())
    slows = np.sort(medium[i0:i0 + m])
    spec = special[i0:i0 + m]
    pos = spec > 0
    if pos.any():
        max_special = float(spec[pos].max())
        min_special = float(spec[pos].min())
    else:
        max_special, min_special = -MAX_DOUBLE, MAX_DOUBLE
    max_special = max(min_special * 5.0, max_special)
    if m == 0:
        return -1
    slow15 = float(slows[int((m - 1) * 0.175)])
    mul = SPECIAL_PERCENTILE[level] * 1.1
    special_threshold = max_special * mul + (1 - mul) * min_special
    slow_mul = SLOW_THRESHOLD_MULTIPLIERS[level]
    # backwards from the trigger: first sample where both the ratio and the envelope are quiet
    i1 = closest_index(times, start)
    lo = max(1, int(np.searchsorted(times, look_back, side="left")))     # index != oldest slot
    if i1 < lo:
        return -1
    seg_r = ratio[lo:i1 + 1]
    seg_s = special[lo:i1 + 1]
    seg_t = times[lo:i1 + 1]
    ok = (seg_t <= start) & (seg_r <= slow15 * (slow_mul * 1.25)) & (seg_s <= special_threshold)
    hits = np.nonzero(ok)[0]
    return int(seg_t[hits[-1]]) if hits.size else -1


def check_validity(events: list, event: Event) -> None:
    """Event.checkValidity: two events of one station picked less than 3 s apart invalidate the later."""
    for other in events:
        if other is event:
            continue
        if abs(event.p_wave - other.p_wave) < MIN_EVENT_DIFF:
            bad = event if event.start > other.start else other
            bad.valid = False
