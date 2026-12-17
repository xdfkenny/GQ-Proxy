"""Per-station earthquake detection, a vectorised port of GlobalQuake's BetterAnalysis.

GlobalQuake runs one ``BetterAnalysis`` per station, sample by sample:

  * three Butterworth band-passes (2-5 Hz, 0.4-5 Hz, 0.01-5 Hz)
  * running averages of the 2-5 Hz signal with time constants 0.5 s ("short"),
    6 s ("medium"), 30 s ("third") and 200 s ("long", only updated while quiet)
  * an event triggers when short/long exceeds 4.75 x 1.3 (or x 2.05) and
    short/third exceeds 3
  * the event ends after 7 s once the medium average decays, or is discarded
    when it fades within 7.5 s
  * the P arrival is picked by walking backwards from the trigger until both
    the short/long ratio and the peak envelope fall below adaptive thresholds

Doing that in pure Python is far too slow for thousands of 100 sps stations, so
:class:`StationBank` processes every station that shares a sample rate in
lock-step: one loop over the samples, numpy arrays across stations. The
arithmetic per station is kept identical to the original (same operations, same
order); tests/test_detector.py checks it sample by sample against the real Java
class. The only deliberate deviation: when an event runs for the 5-minute
maximum, the reset is applied at the end of the current record instead of in
the middle of it (the station restarts its 14 s initialisation either way).
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from . import native_engine
from .events import (RECALCULATE_P_WAVE_THRESHOLDS, Event, check_validity, closest_index, find_p_wave)
from .filters import BANDS, BiquadBank, design_bandpass
from .ring import LogRing

INIT, IDLE, EVENT = 0, 1, 2                 # AnalysisStatus byte constants
EVENT_THRESHOLD = 4.75
EVENT_END_DURATION = 7.0                    # s
EVENT_EXTENSION_TIME = 90                   # s
EVENT_TOO_LONG_DURATION = 5 * 60.0          # s
EVENT_STORE_TIME = 40 * 60.0                # s
GAP_THRESHOLD = 1000                        # ms
TICK_BUDGET_S = 0.15                       # of picking per call of tick(): what is left goes to the next calls
TICK_BUDGET_BURST_S = 0.40                 # ...after a reconnection, when every station brings a backlog at once
DEFAULT_SENSITIVITY = 1e9
INTERVAL_MAX_GAP = 5000                     # ms
INTERVAL_STORAGE_TIME = 30 * 60_000         # ms
RATIO_HISTORY_SECONDS = 60

VELOCITY, ACCELERATION, DISPLACEMENT = 0, 1, 2       # WaveformTransformator.getVelocity modes
_MODE = {"VELOCITY": VELOCITY, "ACCELERATION": ACCELERATION, "DISPLACEMENT": DISPLACEMENT,
         "UNKNOWN": VELOCITY}
_THRESHOLDS = np.array(RECALCULATE_P_WAVE_THRESHOLDS + (math.inf,))


def velocity_factor(sensitivity: float) -> float:
    """A sensitivity below 10 is replaced by the default (factor 1), as WaveformTransformator does."""
    return DEFAULT_SENSITIVITY / sensitivity if sensitivity >= 10 else 1.0


def sensitivity_valid(meta: dict) -> bool:
    return meta.get("input", "UNKNOWN") != "UNKNOWN" and meta.get("sensitivity", -1) > 0


_GROUP_EXTRA = ("log_ok",)
_SCALARS = ("short", "medium", "third", "long", "special", "offset", "off_sum", "off_cnt", "ratio_sum",
            "ratio_cnt", "progress", "event_timer", "max_ratio", "max_velocity", "max_reset", "status",
            "integ", "lastv", "latest_log", "iv_end", "iv_state", "factor", "mode")
_EV_KEYS = ("ev_start", "ev_end", "ev_valid", "ev_pwave", "ev_maxratio", "ev_maxvel", "ev_maxvel_low",
            "ev_maxvel_ultra", "ev_ultra_stepped", "ev_updates", "ev_nextcalc", "ev_firstlog", "has_ev")


class _Group:
    """State of some stations gathered into contiguous arrays for one pass (attribute names
    mirror the bank's arrays)."""
    pass


class StationBank:
    """All stations with one sample rate, analysed in lock-step.

    With the compiled detector (native/gqanalysis.c) every record is handed to the library, which
    runs GlobalQuake's own per-station analysis, and the per-station arrays of this class are
    views of its memory. Without it the numpy implementation below is used; both are checked
    against the original class by tests/test_detector.py.
    """

    def __init__(self, fs: float, log_seconds: float = 200.0, store_minutes: float = 5.0, wait_ms: int = 3000):
        self.fs = float(fs)
        self.period = 1000.0 / self.fs
        self.n = 0
        self.cap = 0
        self.native = native_engine.available()
        # the compiled detector picks on each event's own copy of the log (like the original), so the
        # station log only has to reach back 90 s; the numpy one picks on the station log itself
        self.log_seconds = float(log_seconds)
        self.log_len = max(1, int(math.ceil((log_seconds if self.native else max(log_seconds, 300.0)) * self.fs)))
        self.store_ms = int(store_minutes * 60_000)
        self.wait_ms = wait_ms
        self.d_short = self.fs * 0.5
        self.d_medium = self.fs * 6.0
        self.d_third = self.fs * 30.0
        self.d_special = self.fs * 40.0
        self.d_long = self.fs * 200.0
        self.init_a = 4000 * 0.001 * self.fs
        self.init_b = (10 * 1000 + 4000) * 0.001 * self.fs
        self.init_transition = int(math.floor(self.init_b)) + 1     # first progress value past INIT
        self._trace = None                   # optional trace hook used by tests (see the trace property)
        self.nb = None                       # native_engine.NativeBank when the compiled detector is in use
        self.sos = (np.concatenate([design_bandpass(3, self.fs, lo, hi) for lo, hi in BANDS.values()])
                    if self.native else None)          # the three band-passes of WaveformTransformator
        self._alloc(16)
        self.ring = LogRing(16, self.log_len)
        self.queue: list[list] = []
        self.next_expected: list = []         # per station: start of the next expected record, or None
        self.meta: list = []
        self.events: list[list] = []          # per station, newest first
        self.latest_event: list = []          # the newest Event of each station (or None)
        self.extra_open: list[list] = []      # older events whose log is still open (numpy detector)
        self.intervals: list[deque] = []
        self.with_events: set[int] = set()
        self.queued: set[int] = set()         # stations with records waiting
        self.set_aside = {"duplicate": 0, "waiting": 0, "out_of_order": 0, "too_old": 0}   # why records were not analysed
        self.event_objs: dict[int, Event] = {}    # compiled detector: live events by index in its event table
        self.new_events: list[Event] = []
        self.resets: list[int] = []
        self._pending: list = []
        self.objs: list = []                # Station wrapper of each row (set by the engine)
        if self.native:
            self.nb = native_engine.NativeBank(self.fs, max(1, round(log_seconds)), int(round(store_minutes * 60)))
            self._rebind(force=True)

    def close(self) -> None:
        if self.nb is not None:
            self.nb.set_trace(None)
            self.nb.close()
            self.nb = None

    # ------------------------------------------------------------------ sizing
    def _alloc(self, cap: int) -> None:
        f = lambda dt=np.float64: np.zeros(cap, dtype=dt)  # noqa: E731
        new = {
            "short": f(), "medium": f(), "third": f(), "long": f(), "special": f(), "offset": f(),
            "off_sum": f(), "off_cnt": f(np.int64), "ratio_sum": f(), "ratio_cnt": f(np.int64),
            "progress": f(np.int64), "event_timer": f(np.int64), "max_ratio": f(), "max_velocity": f(),
            "max_reset": f(bool), "status": np.full(cap, INIT, dtype=np.int8),
            "integ": np.zeros((cap, 3)), "lastv": np.zeros((cap, 3)), "latest_log": f(np.int64),
            "last_record": f(np.int64), "num_records": f(np.int64), "disabled": f(bool), "started": f(bool),
            "iv_end": f(np.int64), "iv_state": f(bool), "factor": f(), "mode": f(np.int8),
            "ev_start": f(np.int64), "ev_end": f(np.int64), "ev_valid": f(bool), "ev_pwave": f(np.int64),
            "ev_maxratio": f(), "ev_maxvel": f(), "ev_maxvel_low": f(), "ev_maxvel_ultra": f(),
            "ev_ultra_stepped": f(), "ev_updates": f(np.int32), "ev_nextcalc": f(np.int32),
            "ev_firstlog": f(np.int64), "has_ev": f(bool),
            "hist": np.zeros((cap, RATIO_HISTORY_SECONDS - 1)), "hist_pos": f(np.int64), "hist_len": f(np.int64),
        }
        if self.cap:
            for k, v in new.items():
                v[: self.cap] = getattr(self, k)
            if not self.native:
                self.bank.resize(cap)
        elif not self.native:
            self.bank = BiquadBank(self.fs, cap)
        for k, v in new.items():
            setattr(self, k, v)
        self.cap = cap
        if self.native:
            self._rebind(force=True)

    def _rebind(self, force: bool = False) -> None:
        """Point the per-station arrays at the compiled detector's state; after its tables grew, the
        live events are re-pointed as well."""
        if self.nb is None:                   # the arrays are being created before the compiled bank exists
            return
        moved = self.nb.refresh()
        if not (moved or force):
            return
        view = self.nb.view
        self.status, self.max_ratio, self.max_velocity = view["status"], view["max_ratio"], view["max_velocity"]
        self.latest_log, self.num_records = view["latest_log_time"], view["num_records"]
        self.hist, self.hist_len, self.hist_pos = view["hist"], view["hist_len"], view["hist_pos"]
        if moved and self.event_objs:
            events = self.nb.events                # the event table moved: re-point every live event
            for index, event in self.event_objs.items():
                event.live = events[index]

    def add_station(self, meta: dict) -> int:
        """Register a station (dict with sensitivity, input, lat, lon, alt, id ...); returns its index."""
        if self.n == self.cap:
            self._alloc(max(16, self.cap * 2))
            self.ring.resize(self.cap)
        i = self.n
        self.n += 1
        self.meta.append(meta)
        self.events.append([])
        self.latest_event.append(None)
        self.extra_open.append([])
        self.queue.append([])
        self.next_expected.append(None)
        self.intervals.append(deque())
        self.disabled[i] = bool(meta.get("disabled", False))
        self.factor[i] = velocity_factor(meta.get("sensitivity", -1))
        self.objs.append(meta.get("station"))
        self.mode[i] = _MODE.get(meta.get("input", "UNKNOWN"), VELOCITY)
        if self.native:
            self.nb.add(meta.get("sensitivity", -1), int(self.mode[i]), sensitivity_valid(meta), self.disabled[i],
                        self.sos, 3)
            self._rebind(force=True)           # the compiled station table has just grown
        return i

    @property
    def trace(self):
        """Test hook: fn(kind, k, group, count, times) after every sample of the numpy detector, or
        fn("native", station, analysis_structure, None, None) after every sample of the compiled one."""
        return self._trace

    @trace.setter
    def trace(self, callback) -> None:
        self._trace = callback
        if self.native and self.nb is not None:
            self.nb.set_trace(None if callback is None else
                              (lambda station, analysis: callback("native", station, analysis, None, None)))

    # ------------------------------------------------------------------- input
    def feed(self, i: int, start_ms: int, samples) -> None:
        """Queue the decoded samples of one miniSEED record for station ``i``."""
        # the compiled detector takes the int32 counts as they come; the numpy one works in float64
        self.queue[i].append((int(start_ms), samples if self.native else np.asarray(samples, dtype=np.float64)))
        self.queued.add(i)

    def reset_station(self, i: int, time_ms: int) -> None:
        """BetterAnalysis.reset(): back to INIT; open events are ended badly."""
        if self.native:
            self.nb.reset(i)
            self.resets.append(i)
            return
        self.status[i] = INIT
        self.progress[i] = 0
        self.off_sum[i] = 0.0
        self.off_cnt[i] = 0
        self.ratio_sum[i] = 0.0
        self.ratio_cnt[i] = 0
        self.max_ratio[i] = 0.0
        self.max_velocity[i] = 0.0
        self.max_reset[i] = False
        self.latest_log[i] = 0
        self.num_records[i] = 0
        self.integ[i] = 0.0
        self.lastv[i] = 0.0
        self.short[i] = self.medium[i] = self.third[i] = self.long[i] = self.special[i] = 0.0
        self.bank.reset(i)
        self._report(i, time_ms, False)
        for e in self.events[i]:
            if not e.has_ended:
                e.valid = False
        self.extra_open[i].clear()
        self.resets.append(i)

    # --------------------------------------------------- station state helpers
    def _report(self, i: int, time_ms: int, state: bool) -> None:
        """AbstractStation.reportState for one station."""
        iv = self.intervals[i]
        while iv and iv[0][1] < time_ms - INTERVAL_STORAGE_TIME:
            iv.popleft()
        if iv and time_ms - self.iv_end[i] <= INTERVAL_MAX_GAP and iv[-1][2] == state:
            s, _e, st = iv[-1]
            iv[-1] = (s, time_ms, st)
        else:
            iv.append((time_ms, time_ms, state))
        self.iv_end[i] = time_ms
        self.iv_state[i] = state

    def state_at(self, i: int, time_ms: int) -> bool | None:
        """AbstractStation.getStateAt: True (ACTIVE), False (INACTIVE) or None (UNKNOWN)."""
        if self.native:
            return self.nb.state_at(i, time_ms)
        for s, e, st in self.intervals[i]:
            if s <= time_ms < e:
                return st
        return None

    def event_at(self, i: int, time_ms: int, tolerance: int) -> Event | None:
        """AbstractStation.getEventAt."""
        if self.native:
            return self.event_objs.get(self.nb.event_index_at(i, time_ms, tolerance))
        for e in self.events[i]:
            if not e.valid:
                continue
            if time_ms >= e.p_wave - tolerance and (not e.has_ended or time_ms < e.end - tolerance):
                return e
        return None

    def max_ratio_60s(self) -> np.ndarray:
        """AbstractStation.getMaxRatio60S for every station."""
        out = np.zeros(self.n)
        for i in range(self.n):
            ln = int(self.hist_len[i])
            if ln:
                out[i] = self.hist[i, :ln].max()
        return out

    def in_event_mode(self) -> np.ndarray:
        """GlobalStation.isInEventMode per station: the newest event is valid and still running."""
        return (self.status[: self.n] == EVENT) & self.ev_valid[: self.n] & (self.ev_end[: self.n] == 0)

    def second(self, now_ms: int) -> None:
        """The 1-second maintenance: 60 s ratio history and expired events."""
        if self.native:
            self.nb.second(now_ms)             # expired events reach this class through the journal
            self._sync_journal()
            return
        has = self.max_ratio[: self.n] > 0
        for i in np.nonzero(has)[0]:
            i = int(i)
            pos = int(self.hist_pos[i])
            self.hist[i, pos] = self.max_ratio[i]
            self.hist_pos[i] = (pos + 1) % (RATIO_HISTORY_SECONDS - 1)
            self.hist_len[i] = min(RATIO_HISTORY_SECONDS - 1, self.hist_len[i] + 1)
            self.max_reset[i] = True
        for i in list(self.with_events):
            evs = self.events[i]
            keep = []
            for e in evs:
                if e.has_ended or not e.valid:
                    e.has_buffer = False        # removeBuffer(): no more P picks, maxima go on for 90 s
                    if not e.valid or now_ms - e.end >= EVENT_STORE_TIME * 1000:
                        continue
                keep.append(e)
            if len(keep) != len(evs):
                self.events[i] = keep
                self.extra_open[i] = [e for e in self.extra_open[i] if e in keep]
                if not keep:
                    self.latest_event[i] = None
                    self.has_ev[i] = False
                    self.with_events.discard(i)
                elif self.latest_event[i] not in keep:
                    # getLatestEvent() is simply the newest remaining event
                    self._load_latest(i, keep[0])

    # ------------------------------------------------------------------ records
    def _record_ready(self, i: int, start_ms: int, now_ms: int) -> int:
        """GlobalStation.analyse: 1 when the record can be analysed, 0 when a record is missing
        (it stays queued for a later tick), -1 when it was a duplicate and has been dropped."""
        exp = self.next_expected[i]
        if exp is None or abs(start_ms - exp) < 60:
            return 1
        if start_ms < exp:
            self.queue[i].pop(0)               # duplicate or overlap: discard
            self.set_aside["duplicate"] += 1
            return -1
        q = self.queue[i]
        last_end = q[-1][0] + int((len(q[-1][1]) - 1) * self.period)
        if (last_end - start_ms) > 60_000 or now_ms - start_ms > self.wait_ms:
            return 1
        self.set_aside["waiting"] += 1
        return 0

    def _accept(self, i: int, start_ms: int, samples: np.ndarray, now_ms: int) -> None:
        """Analysis.analyse + GlobalStation.isTimeValid: queue an accepted record for the lock-step pass."""
        n = len(samples)
        self.next_expected[i] = start_ms + int(n * self.period)
        if self.status[i] != INIT:
            self.num_records[i] += 1
        end_ms = start_ms + int((n - 1) * self.period)
        if not (end_ms >= self.last_record[i] and end_ms <= now_ms + 60_000):
            self.set_aside["out_of_order"] += 1
            return
        if not (now_ms - self.store_ms < start_ms < now_ms + 16_000):
            self.set_aside["too_old"] += 1
            return
        if self.last_record[i] != 0 and start_ms - self.last_record[i] > GAP_THRESHOLD:
            self.reset_station(i, start_ms)
        self.last_record[i] = end_ms
        self._pending.append((i, start_ms, samples, now_ms))

    def tick(self, now_ms: int) -> int:
        """Process every queued record that is ready. Call about every 100 ms.

        With more waiting than ``TICK_BUDGET_S`` of picking (a reconnection brings thousands of
        stations back at once: ``TICK_BUDGET_BURST_S`` then) the rest is left for the following
        calls, in the same order: doing it all here held the whole engine loop for seconds, and
        the clustering and the picking of everything else with it. The budget is generous on
        purpose: ten calls a second must still cover what the stations bring in a second."""
        if self.native:
            self._sync_journal()               # events expired by second() since the last tick
        self._pending = []
        rounds = 0
        waiting = sum(len(self.queue[i]) for i in self.queued)
        burst = waiting >= 5 * max(1, len(self.queued))  # five records or more per station: a backlog
        stop_at = time.perf_counter() + (TICK_BUDGET_BURST_S if burst else TICK_BUDGET_S)
        while rounds < 20:
            count = 0
            for i in list(self.queued):
                q = self.queue[i]
                while q:
                    start_ms, samples = q[0]
                    ready = self._record_ready(i, start_ms, now_ms)
                    if ready > 0:
                        q.pop(0)
                        count += 1
                        if self.native:
                            self._accept_native(i, start_ms, samples, now_ms)
                        else:
                            self._accept(i, start_ms, samples, now_ms)
                        break                   # one record per station and round
                    if ready == 0:
                        break                   # a record is missing: try again on a later tick
                    # a duplicate was dropped: look at what follows it
                if not q:
                    self.queued.discard(i)
                if count and time.perf_counter() >= stop_at:
                    break
            if not self.native and self._pending:
                self._run(self._pending)
                self._pending = []
            if not count or time.perf_counter() >= stop_at:
                break
            rounds += 1
        if self.native:
            self._sync_journal()
        return rounds

    # ------------------------------------------------------------ compiled detector
    def _accept_native(self, i: int, start_ms: int, samples: np.ndarray, now_ms: int) -> None:
        """Analysis.analyse + GlobalStation.isTimeValid for the compiled detector."""
        n = len(samples)
        self.next_expected[i] = start_ms + int(n * self.period)
        station = self.nb.stations[i]
        if station.status != INIT:
            station.num_records += 1
        end_ms = start_ms + int((n - 1) * self.period)
        if not (end_ms >= self.last_record[i] and end_ms <= now_ms + 60_000):
            self.set_aside["out_of_order"] += 1
            return
        if not (now_ms - self.store_ms < start_ms < now_ms + 16_000):
            self.set_aside["too_old"] += 1
            return
        if self.last_record[i] != 0 and start_ms - self.last_record[i] > GAP_THRESHOLD:
            self.reset_station(i, start_ms)
        self.last_record[i] = end_ms
        if self.nb.next(i, samples, start_ms, now_ms) & native_engine.FLAG_RESET:
            self.resets.append(i)
        self._sync_newest(i)

    def _sync_newest(self, i: int) -> None:
        """Keep the newest event's summary of station ``i`` current (in_event_mode and the like)."""
        station = self.nb.stations[i]
        if station.n_events:
            self._rebind()                  # the event table may have grown while the record was analysed
            station = self.nb.stations[i]
            event = self.nb.events[station.events[0]]
            self.has_ev[i] = True
            self.ev_valid[i] = event.valid != 0
            self.ev_end[i] = event.end
        elif self.has_ev[i]:
            self.has_ev[i] = False
            self.ev_valid[i] = False

    def _sync_journal(self) -> None:
        """Create the Python Events the compiled detector created; drop the ones it removed."""
        self._rebind()                        # an event table that grew is re-pointed first
        journal = self.nb.journal()
        if not len(journal):
            return
        for station, kind, index in journal.tolist():
            if kind == 0:
                live = self.nb.events[index]
                event = Event(station, live.start, live.first_log_time, bool(live.using_ratio), live)
                event.st = self.objs[station]
                self.event_objs[index] = event
                self.events[station].insert(0, event)
                self.latest_event[station] = event
                self.with_events.add(station)
                self.new_events.append(event)
            else:
                event = self.event_objs.pop(index, None)
                if event is None:
                    continue
                remaining = [e for e in self.events[station] if e is not event]
                self.events[station] = remaining
                if remaining:
                    self.latest_event[station] = remaining[0]
                else:
                    self.latest_event[station] = None
                    self.with_events.discard(station)

    # ---------------------------------------------------------------- lock-step
    def _gather(self, ids: np.ndarray) -> _Group:
        g = _Group()
        g.ids = ids
        g.n = len(ids)
        for k in _SCALARS:
            setattr(g, k, getattr(self, k)[ids])
        for k in _EV_KEYS:
            setattr(g, k, getattr(self, k)[ids])
        g.w1 = self.bank.w1[:, :, ids].copy()
        g.w2 = self.bank.w2[:, :, ids].copy()
        return g

    def _scatter(self, g: _Group) -> None:
        ids = g.ids
        for k in _SCALARS:
            getattr(self, k)[ids] = getattr(g, k)
        for k in _EV_KEYS:
            getattr(self, k)[ids] = getattr(g, k)
        self.bank.w1[:, :, ids] = g.w1
        self.bank.w2[:, :, ids] = g.w2

    def _filter_rows(self, g: _Group, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Advance the three band-passes one sample for the given rows; returns (3, len(rows))."""
        b, a1, a2, gain = self.bank.b, self.bank.a1, self.bank.a2, self.bank.gain
        w1 = g.w1[:, :, rows].copy()
        w2 = g.w2[:, :, rows].copy()
        xx = np.broadcast_to(x, (3, rows.size))
        for k in range(self.bank.sections):
            u1, u2 = w1[k], w2[k]
            w = xx - a1[k] * u1
            w -= a2[k] * u2
            y = b[k, :, 0] * w
            y += b[k, :, 1] * u1
            y += b[k, :, 2] * u2
            y *= gain[k]
            u2[...] = u1
            u1[...] = w
            xx = y
        g.w1[:, :, rows] = w1
        g.w2[:, :, rows] = w2
        return xx

    def _feed(self, g: _Group, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """WaveformTransformator.accept() for some rows: filter, and keep the integrator and
        previous-value state that getVelocity() needs (these run during INIT as well)."""
        y = self._filter_rows(g, x, rows)
        g.integ[rows] = (g.integ[rows] + y.T / self.fs) * 0.999
        g.lastv[rows] = y.T
        return y

    def _run(self, items: list) -> None:
        """One lock-step round over one accepted record per station."""
        n = len(items)
        lens = np.fromiter((len(it[2]) for it in items), dtype=np.int64, count=n)
        starts = np.fromiter((it[1] for it in items), dtype=np.int64, count=n)
        nows = np.fromiter((it[3] for it in items), dtype=np.int64, count=n)
        ids = np.fromiter((it[0] for it in items), dtype=np.int64, count=n)
        # the very first sample of a station only builds the filters and is consumed
        k0 = np.where(self.started[ids], 0, 1).astype(np.int64)
        for r in np.nonzero(k0)[0]:
            i = int(ids[r])
            self.reset_station(i, int(starts[r]))
            self.started[i] = True
        avail = lens - k0
        # sample k of a record is dated start + k * period, so the first analysed one is one sample later
        first = starts + (k0 * self.period).astype(np.int64)
        ends = starts + ((lens - 1) * self.period).astype(np.int64)
        log_ok = (ends - nows < 10_000) & (nows - starts < self.store_ms) & (avail > 0)
        X = np.zeros((n, int(avail.max())), dtype=np.float64)
        for r in range(n):
            X[r, : avail[r]] = items[r][2][k0[r]:]
        prog = self.progress[ids]
        # samples still owed to INIT: the ones up to the end of its second phase plus the transition sample
        init_len = np.where(self.status[ids] == INIT, np.clip(self.init_transition + 1 - prog, 0, avail), 0)
        init_len = init_len.astype(np.int64)
        if (init_len > 0).any():
            rows = np.nonzero(init_len > 0)[0]
            self._init_pass(self._gather(ids[rows]), X[rows], first[rows], prog[rows], init_len[rows])
        main_len = avail - init_len
        if (main_len > 0).any():
            rows = np.nonzero(main_len > 0)[0]
            order = rows[np.argsort(-main_len[rows], kind="stable")]   # rows leave from the tail
            self._main_pass(self._gather(ids[order]), X[order], first[order], init_len[order],
                            main_len[order], log_ok[order])

    # ------------------------------------------------------------------ INIT
    def _init_pass(self, g: _Group, X: np.ndarray, starts: np.ndarray, prog: np.ndarray,
                   il: np.ndarray) -> None:
        """GlobalQuake's initialisation: 4 s to learn the DC offset (the filters start after 1 s),
        then 10 s to settle the long average, then IDLE."""
        n, A, B = g.n, self.init_a, self.init_b
        allrows = np.arange(n)
        for r in range(n):
            self._report(int(g.ids[r]), int(starts[r]), False)
        for k in range(int(il.max())):
            alive = k < il
            if not alive.any():
                break
            p = prog + k
            x = X[:, k]
            t = starts + int(k * self.period)        # Java: (long) (i * (1000.0 / fs))
            ph1 = alive & (p <= A)
            ph2 = alive & ~ph1 & (p <= B)
            tr = alive & (p > B)
            g.off_sum[ph1] += x[ph1]
            g.off_cnt[ph1] += 1
            feed = alive & ~tr & ((p >= A * 0.25) | ph2)
            if feed.any():
                rows = allrows[feed]
                mean = g.off_sum[rows] / np.maximum(g.off_cnt[rows], 1)
                y0 = np.abs(self._feed(g, x[rows] - mean, rows)[0])
                m = ph2[rows]
                g.long[rows[m]] += (y0[m] - g.long[rows[m]]) / self.d_medium
                m = ph1[rows]
                g.ratio_sum[rows[m]] += y0[m]
                g.ratio_cnt[rows[m]] += 1
                g.long[rows[m]] = g.ratio_sum[rows[m]] / g.ratio_cnt[rows[m]]
            if tr.any():
                r = allrows[tr]
                lng = g.long[r].copy()
                g.offset[r] = g.off_sum[r] / g.off_cnt[r]
                g.short[r] = lng
                g.medium[r] = lng
                g.third[r] = lng
                g.special[r] = lng * 2.5
                g.long[r] = lng * 0.75
                g.status[r] = IDLE
            g.progress[alive] = p[alive] + 1
            g.latest_log[alive] = t[alive]
            g.iv_end[alive] = t[alive]
            if self.trace:
                self.trace("init", k, g, n, t, alive)
        self._scatter(g)
        for r in range(n):
            self._close_interval(int(g.ids[r]), int(starts[r] + ((int(il[r]) - 1) * self.period)))

    def _close_interval(self, i: int, time_ms: int) -> None:
        iv = self.intervals[i]
        if iv:
            s, _e, st = iv[-1]
            iv[-1] = (s, max(time_ms, s), st)

    # ------------------------------------------------------------------ main
    def _main_pass(self, g: _Group, X: np.ndarray, starts: np.ndarray, off: np.ndarray, ml: np.ndarray,
                   log_ok: np.ndarray) -> None:
        n = g.n
        steps = int(ml.max())
        b, a1, a2, gain, sections = self.bank.b, self.bank.a1, self.bank.a2, self.bank.gain, self.bank.sections
        # put main sample k of every row in column k
        cols = np.clip(np.arange(steps)[None, :] + off[:, None], 0, X.shape[1] - 1)
        Xm = np.take_along_axis(X, cols, axis=1)
        w1, w2 = g.w1, g.w2
        p_hi = EVENT_THRESHOLD * 1.3
        p_hi2 = EVENT_THRESHOLD * 2.05
        g.log_ok = log_ok
        g.starts = starts            # time of the first main sample and its column, for the pick
        g.offsets = off
        store_log = bool(log_ok.any())
        if store_log:
            l_ratio = np.zeros((steps, n), dtype=np.float32)
            l_medium = np.zeros((steps, n), dtype=np.float32)
            l_special = np.zeros((steps, n), dtype=np.float32)
        counts = np.searchsorted(-ml, -np.arange(steps), side="right")     # rows with ml > k, per step
        disabled = self.disabled[g.ids]
        too_long = np.zeros(n, dtype=bool)
        for k in range(steps):
            c = int(counts[k])
            xx = np.broadcast_to(Xm[:c, k] - g.offset[:c], (3, c))       # Xm is (stations, steps)
            for s in range(sections):
                u1, u2 = w1[s, :, :c], w2[s, :, :c]
                w = xx - a1[s] * u1
                w -= a2[s] * u2
                y = b[s, :, 0] * w
                y += b[s, :, 1] * u1
                y += b[s, :, 2] * u2
                y *= gain[s]
                u2[...] = u1
                u1[...] = w
                xx = y
            y0, y1, y2 = xx
            lastv = g.lastv[:c].copy()                            # valueDerived uses the previous value
            g.integ[:c] = (g.integ[:c] + xx.T / self.fs) * 0.999  # valueIntegrated
            g.lastv[:c] = xx.T                                    # lastValue
            t = starts[:c] + ((off[:c] + k) * self.period).astype(np.int64)
            short, medium, third = g.short[:c], g.medium[:c], g.third[:c]
            lng, special = g.long[:c], g.special[:c]
            absf = np.abs(y0)
            short -= (short - absf) / self.d_short
            medium -= (medium - absf) / self.d_medium
            third -= (third - absf) / self.d_third
            decay = special - (special - absf) / self.d_special
            np.copyto(special, np.where(absf > special, absf, decay))
            quiet = short / lng < 4.0                 # the long average only follows while quiet
            lng[quiet] -= (lng[quiet] - absf[quiet]) / self.d_long
            ratio = short / lng                         # GlobalQuake computes the ratio after that update
            g.latest_log[:c] = t

            # --- trigger
            trig = (g.status[:c] == IDLE) & ~disabled[:c] & (short / third > 3.0) & (
                ((ratio >= p_hi) & (t - g.event_timer[:c] > 200))
                | ((ratio >= p_hi2) & (t - g.event_timer[:c] > 100)))
            for r in np.nonzero(trig)[0]:
                self._start_event(g, int(r), int(t[r]))

            # --- event life cycle
            ev = g.status[:c] == EVENT
            e2 = np.zeros(c, dtype=bool)
            if ev.any():
                tfs = t - g.ev_start[:c]
                e1 = ev & (tfs >= int(EVENT_END_DURATION * 1000)) & (medium < third * 0.95)
                e3 = ev & ~e1 & (tfs >= 1000) & (((tfs < 7500) & (short < lng * 1.25)) | (short < medium * 0.12))
                e2 = ev & ~e1 & ~e3 & (tfs >= int(EVENT_TOO_LONG_DURATION * 1000))
                if e1.any():
                    g.status[:c][e1] = IDLE
                    g.ev_end[:c][e1] = t[e1]
                    g.ev_updates[:c][e1] += 1
                if e3.any():
                    g.status[:c][e3] = IDLE
                    g.ev_valid[:c][e3] = False
                too_long[:c][e2] = True

            # --- velocities (WaveformTransformator.getVelocity for each band)
            v0, v1, v2 = (self._velocity(g, band, y, lastv, c) for band, y in enumerate((y0, y1, y2)))
            np.maximum(g.max_velocity[:c], v0, out=g.max_velocity[:c])
            hit = (ratio > g.max_ratio[:c]) | g.max_reset[:c]
            if hit.any():
                g.max_ratio[:c][hit] = ratio[hit] * 1.25
                hr = hit & g.max_reset[:c]
                g.max_velocity[:c][hr] = v0[hr]
                g.max_reset[:c][hit] = False
            q = ratio < EVENT_THRESHOLD
            g.event_timer[:c][q] = t[q]

            # --- logging (station ring)
            if store_log:
                # logged as float ratios of float values, like WaveformBuffer.log()
                l_ratio[k, :c] = short.astype(np.float32) / lng.astype(np.float32)
                l_medium[k, :c] = medium.astype(np.float32) / lng.astype(np.float32)
                l_special[k, :c] = special.astype(np.float32) / lng.astype(np.float32)

            # --- logging into every open event (the station log already holds this sample in GlobalQuake)
            if store_log:
                self._log_events(g, c, k, t, ratio, v0, v1, v2, l_ratio, l_medium, l_special)
                self._log_extra(g, c, k, t, ratio, v0, v1, v2, l_ratio, l_medium, l_special)

            # --- ACTIVE state interval: a new one after a gap of more than 5 s or after INACTIVE
            newiv = (t - g.iv_end[:c] > INTERVAL_MAX_GAP) | ~g.iv_state[:c]
            g.iv_end[:c] = t
            g.iv_state[:c] = True
            if newiv.any():
                for r in np.nonzero(newiv)[0]:
                    self.intervals[int(g.ids[r])].append((int(t[r]), int(t[r]), True))
            if self.trace:
                self.trace("main", k, g, c, t)
        self._scatter(g)
        if store_log:
            self.ring.append(g.ids[log_ok], ml[log_ok], l_ratio.T[log_ok], l_medium.T[log_ok], l_special.T[log_ok])
            for r in np.nonzero(log_ok)[0]:
                r = int(r)
                self.ring.add_run(int(g.ids[r]), int(self.ring.total[g.ids[r]] - ml[r]), int(starts[r]),
                                  int(off[r]), int(ml[r]))
        for r in range(n):
            i = int(g.ids[r])
            self._sync_latest(g, r)
            self._close_interval(i, int(starts[r] + ((int(off[r]) + int(ml[r]) - 1) * self.period)))
            if too_long[r]:
                self.reset_station(i, int(starts[r] + ((int(off[r]) + int(ml[r]) - 1) * self.period)))

    def _velocity(self, g: _Group, band: int, y: np.ndarray, lastv: np.ndarray, c: int) -> np.ndarray:
        """Math.abs(waveform.getVelocity()) for every row of one band."""
        f = g.factor[:c]
        out = np.abs(y) * f                                      # default (velocity / unknown)
        mode = g.mode[:c]
        acc = mode == ACCELERATION
        if acc.any():
            out[acc] = np.abs(g.integ[:c][acc, band]) * f[acc]
        dis = mode == DISPLACEMENT
        if dis.any():
            out[dis] = np.abs((y[dis] - lastv[dis, band]) * self.fs) * f[dis]
        return out

    # ------------------------------------------------------------- event logic
    def _start_event(self, g: _Group, r: int, t: int) -> None:
        """A trigger: extract the last 90 s of the station log and open a new event."""
        i = int(g.ids[r])
        first = self._extract_first_time(i, t)
        if first is None:
            return                                  # WaveformBuffer.extract(...) would be empty
        if g.has_ev[r]:
            self._sync_latest(g, r)          # the fast arrays still hold the previous newest event
        ev = Event(i, t, first, not sensitivity_valid(self.meta[i]))
        ev.st = self.objs[i]
        older = self.events[i][0] if self.events[i] else None
        if older is not None and older.valid and (not older.has_ended or t - older.end < 90_000):
            if older not in self.extra_open[i]:
                self.extra_open[i].append(older)
        self.events[i].insert(0, ev)
        self.latest_event[i] = ev
        self.with_events.add(i)
        g.has_ev[r] = True
        g.ev_start[r] = t
        g.ev_end[r] = 0
        g.ev_valid[r] = True
        g.ev_pwave[r] = 0
        g.ev_maxratio[r] = 0.0
        g.ev_maxvel[r] = g.ev_maxvel_low[r] = g.ev_maxvel_ultra[r] = 0.0
        g.ev_ultra_stepped[r] = 0.0
        g.ev_updates[r] = 1
        g.ev_nextcalc[r] = -1
        g.ev_firstlog[r] = first
        g.status[r] = EVENT
        self.new_events.append(ev)

    def _log_events(self, g: _Group, c: int, k: int, t: np.ndarray, ratio: np.ndarray, v0: np.ndarray,
                    v1: np.ndarray, v2: np.ndarray, l_ratio: np.ndarray, l_medium: np.ndarray,
                    l_special: np.ndarray) -> None:
        """Event.log for every station whose newest event is valid and not ended for 90 s.

        The samples logged earlier in the record being analysed (columns 0..k) are not in the
        station ring yet, so they are passed to the pick along with the current one."""
        openm = g.has_ev[:c] & g.ev_valid[:c] & g.log_ok[:c] & ((g.ev_end[:c] == 0) | (t - g.ev_end[:c] < 90_000))
        if not openm.any():
            return
        mr = g.ev_maxratio[:c]
        np.maximum(mr, ratio, out=mr, where=openm)
        np.maximum(g.ev_maxvel[:c], v0, out=g.ev_maxvel[:c], where=openm)
        np.maximum(g.ev_maxvel_low[:c], v1, out=g.ev_maxvel_low[:c], where=openm)
        np.maximum(g.ev_maxvel_ultra[:c], v2, out=g.ev_maxvel_ultra[:c], where=openm)
        st = g.ev_ultra_stepped[:c]
        inc = openm & (v2 > st)
        g.ev_updates[:c][inc & (st != 0)] += 1
        st[inc] = v2[inc] * 1.75
        nxt = g.ev_nextcalc[:c]
        thr = np.where(nxt < 0, -1.0, _THRESHOLDS[np.clip(nxt, 0, 6)])
        # the pick is recalculated on every logged sample whose max ratio has passed the next threshold
        cand = openm & (nxt <= len(RECALCULATE_P_WAVE_THRESHOLDS) - 1) & (
            (g.ev_start[:c] - g.ev_firstlog[:c]) >= 65_000) & (mr >= thr)
        for r in np.nonzero(cand)[0]:
            r = int(r)
            g.ev_nextcalc[r] += 1
            newest = self.latest_event[int(g.ids[r])]
            if newest is not None and newest.has_buffer:
                self._pick(g, r, int(g.ev_nextcalc[r]),
                           (l_ratio[:k + 1, r], l_medium[:k + 1, r], l_special[:k + 1, r]))

    def _log_extra(self, g: _Group, c: int, k: int, t: np.ndarray, ratio: np.ndarray, v0: np.ndarray,
                   v1: np.ndarray, v2: np.ndarray, l_ratio: np.ndarray, l_medium: np.ndarray,
                   l_special: np.ndarray) -> None:
        """Event.log for the older events of these stations that are still open."""
        for r in range(c):
            lst = self.extra_open[int(g.ids[r])]
            if not lst or not g.log_ok[r]:
                continue
            tr = int(t[r])
            for e in lst:
                if not e.valid or (e.has_ended and tr - e.end >= 90_000):
                    continue
                if ratio[r] > e.max_ratio:
                    e.max_ratio = float(ratio[r])
                if v0[r] > e.max_velocity:
                    e.max_velocity = float(v0[r])
                if v1[r] > e.max_velocity_low:
                    e.max_velocity_low = float(v1[r])
                if v2[r] > e.max_velocity_ultra:
                    e.max_velocity_ultra = float(v2[r])
                if v2[r] > e.ultra_stepped:
                    if e.ultra_stepped != 0:
                        e.updates_count += 1
                    e.ultra_stepped = float(v2[r]) * 1.75
                if e.start - e.first_log_time >= 65_000 and e.next_p_wave_calc <= len(RECALCULATE_P_WAVE_THRESHOLDS) - 1:
                    threshold = -1.0 if e.next_p_wave_calc < 0 else _THRESHOLDS[e.next_p_wave_calc]
                    if e.max_ratio >= threshold:
                        e.next_p_wave_calc += 1
                        if e.has_buffer:
                            self._pick(g, r, e.next_p_wave_calc,
                                       (l_ratio[:k + 1, r], l_medium[:k + 1, r], l_special[:k + 1, r]), event=e)

    def _extract_first_time(self, i: int, t: int) -> int | None:
        """WaveformBuffer.extract(t - 90 s, t): time of its oldest entry, or None if it would be empty."""
        times, _r, _m, _s = self.ring.window(i, self.period)
        if len(times) == 0:
            return None
        c = closest_index(times, t - int(EVENT_EXTENSION_TIME * 1000))
        return int(times[c]) if times[c] <= t else None

    def _load_latest(self, i: int, e: Event) -> None:
        """Make ``e`` the newest event of station ``i`` in the fast arrays."""
        self.latest_event[i] = e
        self.has_ev[i] = True
        self.ev_start[i] = e.start
        self.ev_end[i] = e.end
        self.ev_valid[i] = e.valid
        self.ev_pwave[i] = e.p_wave
        self.ev_maxratio[i] = e.max_ratio
        self.ev_maxvel[i] = e.max_velocity
        self.ev_maxvel_low[i] = e.max_velocity_low
        self.ev_maxvel_ultra[i] = e.max_velocity_ultra
        self.ev_ultra_stepped[i] = e.ultra_stepped
        self.ev_updates[i] = e.updates_count
        self.ev_nextcalc[i] = e.next_p_wave_calc
        self.ev_firstlog[i] = e.first_log_time

    def _sync_latest(self, g: _Group, r: int) -> None:
        """Copy the newest event's fast arrays into its Event object."""
        if not g.has_ev[r]:
            return
        e = self.latest_event[int(g.ids[r])]
        if e is None:
            return
        e.end = int(g.ev_end[r])
        e.valid = bool(g.ev_valid[r])
        e.p_wave = int(g.ev_pwave[r])
        e.max_ratio = float(g.ev_maxratio[r])
        e.max_velocity = float(g.ev_maxvel[r])
        e.max_velocity_low = float(g.ev_maxvel_low[r])
        e.max_velocity_ultra = float(g.ev_maxvel_ultra[r])
        e.ultra_stepped = float(g.ev_ultra_stepped[r])
        e.updates_count = int(g.ev_updates[r])
        e.next_p_wave_calc = int(g.ev_nextcalc[r])

    def _pick(self, g: _Group, r: int, level: int, logged, event: Event | None = None) -> None:
        """Event.setpWave(findPWaveMethod1(level)) followed by checkValidity.

        ``logged`` holds the ratios logged in the record being analysed, up to and including the
        sample being logged right now (three arrays indexed by the record's main steps). Without
        ``event`` the station's newest event is picked: its state lives in the fast arrays."""
        i = int(g.ids[r])
        newest = self.latest_event[i]
        if newest is None:
            return
        if event is None:
            self._sync_latest(g, r)
            e = newest
            start, first = int(g.ev_start[r]), int(g.ev_firstlog[r])
        else:
            e = event
            start, first = e.start, e.first_log_time
        times, ratio, medium, special = self.ring.window(i, self.period)
        # GlobalQuake picks on the event's own buffer, which starts at the first log entry extracted
        # 90 s before the trigger (Event.firstLogTime), not on the station's whole log
        if len(times) and times[0] < first:
            cut = int(np.searchsorted(times, first, side="left"))
            times, ratio, medium, special = times[cut:], ratio[cut:], medium[cut:], special[cut:]
        if len(logged[0]):
            steps = len(logged[0])
            pending = g.starts[r] + ((g.offsets[r] + np.arange(steps)) * self.period).astype(np.int64)
            times = np.concatenate((times, pending))
            ratio = np.concatenate((ratio, logged[0]))
            medium = np.concatenate((medium, logged[1]))
            special = np.concatenate((special, logged[2]))
        new = find_p_wave(times, ratio, medium, special, start, level)
        if event is None:
            if new != int(g.ev_pwave[r]):
                g.ev_updates[r] += 1
            g.ev_pwave[r] = new
            self._sync_latest(g, r)
        else:
            if new != e.p_wave:
                e.updates_count += 1
            e.p_wave = new
        check_validity(self.events[i], e)
        g.ev_valid[r] = bool(newest.valid)      # checkValidity may have invalidated the newest event

    def drain_new(self) -> list[Event]:
        """Events created since the last call."""
        out = self.new_events
        self.new_events = []
        return out
