"""ctypes bindings for native/gqanalysis.c, the per-station detection compiled.

The C module is the port of GlobalQuake's BetterAnalysis / WaveformTransformator / Event /
WaveformBuffer and of the station bookkeeping of AbstractStation; the structures below mirror
its own (the sizes are checked when the library is loaded), so Python reads the state of every
station and event straight from its memory. :class:`engine.detector.StationBank` uses it when the
library is present and falls back to the numpy implementation otherwise; tests/test_detector.py
checks both against the original class.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

c = ctypes
GQ_INIT, GQ_IDLE, GQ_EVENT = 0, 1, 2          # AnalysisStatus
FLAG_NEW_EVENT, FLAG_RESET = 1, 2             # bits returned by gq_bank_next()
HIST = 59                                     # slots of the 60-second ratio history
VELOCITY, ACCELERATION, DISPLACEMENT = 0, 1, 2


class Section(c.Structure):
    _fields_ = [(name, c.c_double) for name in ("b0", "b1", "b2", "a1", "a2", "gain")]


class Transformator(c.Structure):
    _fields_ = [("sec", Section * 3), ("w1", c.c_double * 3), ("w2", c.c_double * 3),
                ("sensitivity", c.c_double), ("sample_rate", c.c_double),
                ("last_value", c.c_double), ("current_value", c.c_double),
                ("value_integrated", c.c_double), ("value_derived", c.c_double),
                ("sections", c.c_int32), ("input_type", c.c_int32)]


class Event(c.Structure):
    _fields_ = [("start", c.c_int64), ("end", c.c_int64), ("p_wave", c.c_int64),
                ("first_log_time", c.c_int64),
                ("max_ratio", c.c_double), ("max_velocity", c.c_double),
                ("max_velocity_low", c.c_double), ("max_velocity_ultra", c.c_double),
                ("ultra_stepped", c.c_double),
                ("updates_count", c.c_int32), ("next_p_wave_calc", c.c_int32),
                ("valid", c.c_int8), ("using_ratio", c.c_int8), ("has_buffer", c.c_int8),
                ("log", c.c_void_p)]


class WaveBuffer(c.Structure):
    _fields_ = [("times", c.c_void_p), ("ratio", c.c_void_p), ("medium", c.c_void_p),
                ("special", c.c_void_p), ("size", c.c_int32), ("next", c.c_int32), ("oldest", c.c_int32),
                ("last_log", c.c_int64), ("time_ref", c.c_int64)]


class Analysis(c.Structure):
    _fields_ = [("def", Transformator), ("low", Transformator), ("ultra", Transformator),
                ("init_offset_sum", c.c_double), ("init_ratio_sum", c.c_double),
                ("long_avg", c.c_double), ("medium_avg", c.c_double), ("short_avg", c.c_double),
                ("special_avg", c.c_double), ("third_avg", c.c_double), ("initial_offset", c.c_double),
                ("max_ratio", c.c_double), ("max_velocity", c.c_double),
                ("init_progress", c.c_int64), ("event_timer", c.c_int64), ("latest_log_time", c.c_int64),
                ("num_records", c.c_int64), ("init_offset_cnt", c.c_int32), ("init_ratio_cnt", c.c_int32),
                ("status", c.c_int8), ("max_ratio_reset", c.c_int8), ("started", c.c_int8),
                ("disabled", c.c_int8), ("sensitivity_valid", c.c_int8), ("n_events", c.c_int32),
                ("hist", c.c_double * HIST), ("hist_len", c.c_int32), ("hist_pos", c.c_int32),
                ("sample_time", c.c_int64),            # time of the sample being analysed (tracing)
                ("log", WaveBuffer), ("events", c.POINTER(c.c_int32)), ("cap_events", c.c_int32),
                ("intervals", c.c_void_p), ("n_intervals", c.c_int32), ("cap_intervals", c.c_int32)]


TRACE = c.CFUNCTYPE(None, c.c_int32, c.c_void_p)
_SCALARS = {"status": "i1", "max_ratio": "f8", "max_velocity": "f8", "latest_log_time": "i8", "num_records": "i8",
            "hist": "(59,)f8", "hist_len": "i4", "hist_pos": "i4"}
STATION_DTYPE = np.dtype({"names": list(_SCALARS), "formats": list(_SCALARS.values()),
                          "offsets": [getattr(Analysis, name).offset for name in _SCALARS],
                          "itemsize": c.sizeof(Analysis)})

_lib = None          # None = not tried yet, False = unavailable, otherwise the loaded library


def _load():
    dll = Path(__file__).resolve().parent.parent / "_native" / ("gqanalysis.dll" if os.name == "nt" else "gqanalysis.so")
    if os.environ.get("GQPROXY_NO_NATIVE") or not dll.exists():
        return False
    try:
        lib = c.CDLL(str(dll))
        bank, i32, i64, dbl, ptr = c.c_void_p, c.c_int32, c.c_int64, c.c_double, c.c_void_p
        signatures = {
            "gq_bank_create": ([dbl, i32, i32], ptr), "gq_bank_destroy": ([bank], None),
            "gq_bank_add": ([bank, dbl, i32, i32, i32, ptr, i32], i32),
            "gq_bank_next": ([bank, i32, ptr, i32, i64, i64], i32),
            "gq_bank_reset": ([bank, i32], None), "gq_bank_second": ([bank, i64], None),
            "gq_bank_state_at": ([bank, i32, i64], i32), "gq_bank_event_at": ([bank, i32, i64, i64], i32),
            "gq_bank_analysis_ptr": ([bank], ptr), "gq_bank_events_ptr": ([bank], ptr),
            "gq_bank_count": ([bank], i32), "gq_bank_capacity": ([bank], i32),
            "gq_bank_event_capacity": ([bank], i32), "gq_bank_version": ([bank], i32),
            "gq_bank_journal": ([bank], c.POINTER(i32)), "gq_bank_journal_count": ([bank], i32),
            "gq_journal_clear": ([bank], None), "gq_bank_set_trace": ([bank, TRACE], None),
            "gq_sizeof_transformator": ([], c.c_size_t), "gq_sizeof_event": ([], c.c_size_t),
            "gq_sizeof_analysis": ([], c.c_size_t), "gq_offset_hist": ([], c.c_size_t),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes = arguments
            function.restype = result
        # the structures above must be the ones the library was built with
        if (lib.gq_sizeof_transformator() != c.sizeof(Transformator) or lib.gq_sizeof_event() != c.sizeof(Event)
                or lib.gq_sizeof_analysis() != c.sizeof(Analysis) or lib.gq_offset_hist() != Analysis.hist.offset):
            return False
        return lib
    except (OSError, AttributeError, ValueError, TypeError):
        return False


def available() -> bool:
    """True when the compiled detector is in use."""
    global _lib
    if _lib is None:
        _lib = _load()
    return _lib is not False


class NativeBank:
    """One compiled bank: every station of a sample rate, as gq_bank in the C module."""

    def __init__(self, fs: float, log_seconds: int, store_minutes: int):
        global _lib
        if _lib is None:
            _lib = _load()
        if _lib is False:
            raise RuntimeError("the compiled detector is not available")
        self.lib = _lib
        self.fs = fs
        self.ptr = self.lib.gq_bank_create(fs, log_seconds, store_minutes)
        if not self.ptr:
            raise MemoryError("gq_bank_create failed")
        self.cap = self.event_cap = self.version = -1
        self.stations = None                   # ctypes array of Analysis over the C table
        self.events = None                     # ctypes array of Event over the C table
        self.view = None                       # numpy view of the scalar state of every station
        self._trace = None
        self.refresh()

    def close(self) -> None:
        if self.ptr:
            self.lib.gq_bank_destroy(self.ptr)
            self.ptr = None

    def add(self, sensitivity: float, input_type: int, sensitivity_valid: bool, disabled: bool,
            sos: np.ndarray, sections: int) -> int:
        """Register a station; ``sos`` holds the three band-passes (sections rows of 6 values each)."""
        coefficients = np.ascontiguousarray(sos, dtype=np.float64)
        index = self.lib.gq_bank_add(self.ptr, float(sensitivity), int(input_type), int(sensitivity_valid),
                                     int(disabled), coefficients.ctypes.data, sections)
        if index < 0:
            raise MemoryError("gq_bank_add failed")
        self.refresh()
        return index

    def refresh(self) -> bool:
        """Re-bind the views after the C tables grew; True when they moved."""
        lib = self.lib
        version = lib.gq_bank_version(self.ptr)
        if version == self.version:
            return False
        self.version = version
        self.cap = lib.gq_bank_capacity(self.ptr)
        self.event_cap = lib.gq_bank_event_capacity(self.ptr)
        stations = lib.gq_bank_analysis_ptr(self.ptr)
        self.stations = (Analysis * self.cap).from_address(stations) if self.cap else (Analysis * 0)()
        events = lib.gq_bank_events_ptr(self.ptr)
        self.events = (Event * self.event_cap).from_address(events) if self.event_cap else (Event * 0)()
        self.view = np.frombuffer(self.stations, dtype=STATION_DTYPE, count=self.cap)
        return True

    def event(self, index: int) -> Event:
        return self.events[index]

    def next(self, station: int, samples: np.ndarray, start_ms: int, now_ms: int) -> int:
        """Analyse one record (int32 samples); returns FLAG_NEW_EVENT | FLAG_RESET bits."""
        if samples.dtype != np.int32 or not samples.flags.c_contiguous:
            samples = np.ascontiguousarray(samples, dtype=np.int32)
        return self.lib.gq_bank_next(self.ptr, station, samples.ctypes.data, len(samples), int(start_ms), int(now_ms))

    def reset(self, station: int) -> None:
        self.lib.gq_bank_reset(self.ptr, station)

    def second(self, now_ms: int) -> None:
        self.lib.gq_bank_second(self.ptr, int(now_ms))

    def state_at(self, station: int, time_ms: int) -> bool | None:
        """AbstractStation.getStateAt(): True active, False inactive, None unknown."""
        state = self.lib.gq_bank_state_at(self.ptr, station, int(time_ms))
        return None if state < 0 else state == 1

    def event_index_at(self, station: int, time_ms: int, tolerance: int) -> int:
        """AbstractStation.getEventAt() as an index in the event table, or -1."""
        return self.lib.gq_bank_event_at(self.ptr, station, int(time_ms), int(tolerance))

    def journal(self) -> np.ndarray:
        """Events created or removed since the last call: an (n, 3) int32 array of (station, kind, index),
        kind 0 created and 1 removed."""
        count = self.lib.gq_bank_journal_count(self.ptr)
        if not count:
            return np.zeros((0, 3), dtype=np.int32)
        pointer = self.lib.gq_bank_journal(self.ptr)
        entries = np.ctypeslib.as_array(c.cast(pointer, c.POINTER(c.c_int32)), shape=(count, 2))
        out = np.empty((count, 3), dtype=np.int32)
        out[:, 0] = entries[:, 0] >> 2                  # station
        out[:, 1] = entries[:, 0] & 3                   # kind
        out[:, 2] = entries[:, 1]                       # index in the event table
        self.lib.gq_journal_clear(self.ptr)
        return out

    def set_trace(self, callback) -> None:
        """Call ``callback(station_index, Analysis)`` after every sample (tests only; very slow)."""
        if callback is None:
            self.lib.gq_bank_set_trace(self.ptr, c.cast(None, TRACE))
            self._trace = None
            return
        def hook(station, _address):
            callback(station, self.stations[station])

        self._trace = TRACE(hook)
        self.lib.gq_bank_set_trace(self.ptr, self._trace)
