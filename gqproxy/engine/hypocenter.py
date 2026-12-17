"""Hypocenter search, arrival tests and quality, ported from GlobalQuake's EarthquakeAnalysis.

GlobalQuake locates an earthquake with a nested grid search: a spiral of candidate
points around an anchor, a ternary search on depth at each point, and the median
of the per-station origin times as the origin. A candidate is scored by its
number of "correct" arrivals (within the P-wave inaccuracy threshold) and the
summed squared error of the others.

:class:`Locator` runs the same algorithm vectorised over candidate points with
numpy, and reproduces GlobalQuake's confidence regions (depth interval and the
nested polygons drawn around an epicentre) and its quality classes. It is
checked against the original in tests/test_locator.py.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geo import EARTH_CIRCUMFERENCE, gcd_to_geo, great_circle_distance as gcd, move_on_globe, to_angle
from .intensity import get_intensity, get_ratio
from .travel import MAX_DEPTH, NO_ARRIVAL, TravelTable

P_WAVE_INACCURACY = 1800.0          # ms   (Settings.pWaveInaccuracyThreshold)
CORRECTNESS_THRESHOLD = 50.0        # %    (Settings.hypocenterCorrectThreshold)
RESOLUTION = 40.0                   #      (Settings.hypocenterDetectionResolution, CPU)
MIN_STATIONS = 5                    #      (Settings.minimumStationsForEEW)
MAX_EVENTS = 60                     #      (Settings.maxEvents)
REDUCE_ITERATIONS, REDUCE_LIMIT, REDUCE_AMOUNT = 2, 12, 0.2      # HypocsSettings
LOCATION_UNCERTAINTY_LIMIT = 90.0
LOCATION_UNCERTAINTY_STOP = 2 * LOCATION_UNCERTAINTY_LIMIT    # km: past this the confidence walk is given up
QUADRANTS = 26
MIN_RATIO = 16.0
NO_MAGNITUDE = -999.0
PHI = 1.61803398875
MAX_DOUBLE = sys.float_info.max
UNKNOWN_ORIGIN = np.iinfo(np.int64).min
DEPTH_ITERS_POLYGONS = 12
CONFIDENCE_POLYGON_EDGES, CONFIDENCE_POLYGON_STEP = 64, 10.0
CONFIDENCE_POLYGON_MIN_STEP, CONFIDENCE_POLYGON_MAX_DIST = 0.25, 5000.0
CONFIDENCE_LEVEL = 1.2
OBVIOUS_CORRECT_MAX_DISTANCE = 1000
OBVIOUS_CORRECT_RATIO_THRESHOLD = 256.0
OBVIOUS_CORRECT_MIN_TOTAL = 8
OBVIOUS_CORRECT_THRESHOLD = 0.30
OBVIOUS_CORRECT_DELETE_THRESHOLD = 0.20
MAG_AGE_MIN, MAG_TARGET = 4, 42
VELOCITY, ACCELERATION, DISPLACEMENT, UNKNOWN = "VELOCITY", "ACCELERATION", "DISPLACEMENT", "UNKNOWN"
DEFAULT, LOW_FREQ, ULTRA_LOW_FREQ = "DEFAULT", "LOW_FREQ", "ULTRA_LOW_FREQ"
QUALITY_CLASSES = ("S", "A", "B", "C", "D")      # QualityClass ordinals
THREADS = 1              # worker threads for the candidate grid (0 or 1 = single-threaded). Four did not
                         # make the search faster (4,724 against 4,582 ms for twelve locations on the
                         # i3: Python threads share one interpreter), and every one of them slowed the
                         # picking tick, which gives the interpreter up for each compiled call and
                         # queues to get it back: 190 times slower with five such threads (2026-12-10)
CHUNK = 1500             # minimum candidates per thread
_POOL = None


def set_threads(n: int) -> None:
    global THREADS, _POOL
    THREADS = max(0, int(n))
    if _POOL is not None:
        _POOL.shutdown(wait=False)          # its worker threads would keep the process alive
    _POOL = ThreadPoolExecutor(max(1, THREADS)) if THREADS > 1 else None


def stop_threads() -> None:
    """Release the worker threads (they are not daemon threads)."""
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False)
        _POOL = None


set_threads(THREADS)


# --------------------------------------------------------------- native search
_NATIVE = None
_NATIVE_STATE = "unloaded"          # unloaded | loaded | missing | disabled


def native_locator():
    """The C scan_area library, or None when it was not built (the numpy path stays).

    native/locator.c does the per-candidate depth search and median; called through ctypes,
    which releases the GIL, so the locator no longer competes with the engine thread for the
    interpreter. Set GQPROXY_NATIVE_LOCATOR=0 to force the numpy implementation."""
    global _NATIVE, _NATIVE_STATE
    if _NATIVE_STATE != "unloaded":
        return _NATIVE
    if os.environ.get("GQPROXY_NATIVE_LOCATOR", "1") == "0":
        _NATIVE_STATE = "disabled"
        return None
    name = "locator.dll" if sys.platform == "win32" else "locator.so"
    path = Path(__file__).resolve().parent.parent / "_native" / name
    pointer = ctypes.POINTER
    double, int64, cfloat, cint = ctypes.c_double, ctypes.c_int64, ctypes.c_float, ctypes.c_int
    try:
        lib = ctypes.CDLL(str(path))
        lib.scan_area.argtypes = [cint, cint, cint, double,
                                  pointer(double), pointer(double),      # candidate lat, lon
                                  pointer(double), pointer(double), pointer(double),   # event lat, lon, corr
                                  pointer(int64),                        # p_wave
                                  pointer(cfloat), cint, cint,           # table, nx, ny
                                  pointer(double), pointer(double), pointer(int64), pointer(double)]
        lib.scan_area.restype = None
    except (OSError, AttributeError):
        _NATIVE_STATE = "missing"
        return None
    _NATIVE = lib
    _NATIVE_STATE = "loaded"
    return lib


def elevation_correction(elevation):
    """EarthquakeAnalysis.getElevationCorrection (elevation in metres)."""
    return elevation / 6000.0


def heuristic(correct, err):
    """EarthquakeAnalysis.calculateHeuristic = correct^2 / err^2 (0/0 is NaN, as in Java)."""
    c = np.asarray(correct, dtype=np.float64)
    e = np.asarray(err, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (c * c) / (e * e)


@dataclass
class FinderSettings:
    p_wave_inaccuracy: float = P_WAVE_INACCURACY
    correctness_threshold: float = CORRECTNESS_THRESHOLD
    resolution: float = RESOLUTION
    min_stations: int = MIN_STATIONS


class PickedEvent:
    __slots__ = ("p_wave", "lat", "lon", "elevation", "max_ratio")

    def __init__(self, p_wave: int, lat: float, lon: float, elevation: float, max_ratio: float):
        self.p_wave, self.lat, self.lon, self.elevation, self.max_ratio = int(p_wave), lat, lon, elevation, max_ratio


@dataclass
class MagnitudeReading:
    magnitude: float
    distance: float
    event_age: int
    input_type: str


@dataclass
class ObviousArrivalsInfo:
    total: int = 0
    wrong: int = 0

    @property
    def pct(self) -> float:
        return (self.total - self.wrong) / self.total


@dataclass
class QualityCriteria:
    thresholds: tuple
    value: float
    smaller_better: bool

    @property
    def quality_class(self) -> int:
        result = 0
        for threshold in self.thresholds:
            if (self.value > threshold) if self.smaller_better else (self.value < threshold):
                result += 1
        return min(len(QUALITY_CLASSES) - 1, result)


@dataclass
class Quality:
    err_origin: float
    err_depth: float
    err_ns: float
    err_ew: float
    stations: int
    pct: float

    def __post_init__(self):
        loc = (5.0, 12.0, 24.0, 60.0)
        self.quality_origin = QualityCriteria((1.2, 3.0, 9.0, 20.0), self.err_origin, True)
        self.quality_depth = QualityCriteria((8.0, 20.0, 40.0, 100.0), self.err_depth, True)
        self.quality_ns = QualityCriteria(loc, self.err_ns, True)
        self.quality_ew = QualityCriteria(loc, self.err_ew, True)
        self.quality_stations = QualityCriteria((12.0, 10.0, 8.0, 6.0), self.stations, False)
        self.quality_percentage = QualityCriteria((90.0, 80.0, 65.0, 55.0), self.pct, False)
        self.summary = max(self.quality_depth.quality_class, self.quality_origin.quality_class,
                           self.quality_ns.quality_class, self.quality_ew.quality_class, self.quality_stations.quality_class)


class PreliminaryHypocenter:
    __slots__ = ("lat", "lon", "depth", "origin", "err", "correct")

    def __init__(self, lat: float = 0.0, lon: float = 0.0, depth: float = 0.0, origin: int = 0,
                 err: float = 0.0, correct: int = 0):
        self.lat, self.lon, self.depth, self.origin, self.err, self.correct = lat, lon, depth, int(origin), err, int(correct)

    def __repr__(self):
        return (f"Hypocenter({self.lat:.4f}, {self.lon:.4f}, {self.depth:.1f} km, origin={self.origin}, "
                f"correct={self.correct}, err={self.err:.3f})")


class Hypocenter(PreliminaryHypocenter):
    __slots__ = ("total_err", "correct_events", "used_events", "reduced_events", "total_events", "magnitude", "mags",
                 "obvious", "depth_interval", "polygons", "depth_uncertainty", "location_uncertainty", "depth_fixed",
                 "quality", "magnitude_type")

    def __init__(self, pre: PreliminaryHypocenter, depth_interval, polygons):
        super().__init__(pre.lat, pre.lon, pre.depth, pre.origin, pre.err, pre.correct)
        self.total_err = pre.err
        self.correct_events = pre.correct
        self.used_events = 0
        self.reduced_events = 0
        self.total_events = 0
        self.magnitude = 0.0
        self.mags: list[MagnitudeReading] = []
        self.obvious: ObviousArrivalsInfo | None = None
        self.depth_interval = depth_interval             # (min_depth, max_depth)
        self.polygons = polygons                         # [(n, offset, lengths, min_origin, max_origin)]
        self.depth_uncertainty = 0.0
        self.location_uncertainty = 0.0
        self.depth_fixed = False
        self.quality: Quality | None = None
        self.magnitude_type = DEFAULT

    @property
    def correctness(self) -> float:
        return self.correct_events / self.used_events

    @property
    def wrong_event_count(self) -> int:
        return self.used_events - self.correct_events

    def calculate_quality(self) -> None:
        """Hypocenter.calculateQuality."""
        last = self.polygons[-1]
        err_origin = (last[4] - last[3]) / 1000.0
        err_depth = self.depth_interval[1] - self.depth_interval[0]
        err_ns = err_ew = 0.0
        for i in range(last[0]):
            ang = last[1] + (i / last[0]) * 360.0
            length = last[2][i]
            if int((ang + 360.0 - 45.0) / 90) % 2 == 1:
                err_ns = max(err_ns, length)
            else:
                err_ew = max(err_ew, length)
        self.quality = Quality(err_origin, err_depth, err_ns, err_ew, self.used_events, self.correctness * 100.0)

    def magnitude_update(self, other: "Hypocenter") -> None:
        self.used_events = other.used_events
        self.correct_events = other.correct_events
        self.reduced_events = other.reduced_events
        self.total_events = other.total_events
        self.magnitude = other.magnitude
        self.mags = other.mags
        self.magnitude_type = other.magnitude_type


# ---------------------------------------------------------------- arrival tests

def could_be_arrival(lat, lon, elevation, p_wave, q_lat, q_lon, q_depth, q_origin, q_mag, consider_intensity,
                     increasing_p_window, p_wave_only, table: TravelTable) -> bool:
    """ClusterAnalysis.couldBeArrival."""
    actual = p_wave - q_origin
    dist = float(gcd(q_lat, q_lon, lat, lon))
    angle = float(to_angle(dist))
    if consider_intensity and float(get_ratio(q_mag, gcd_to_geo(dist))) < 3.0:
        return False
    corr = elevation_correction(elevation)
    raw = float(table.p_wave(q_depth, angle))
    if raw >= 0:
        expected = int((raw + corr) * 1000)
        limit = max(10000, 1000 + expected * 0.01) if increasing_p_window else P_WAVE_INACCURACY
        if abs(expected - actual) < limit:
            return True
    if p_wave_only:
        return False
    raw = float(table.pkp_wave(q_depth, angle))
    if raw >= 0:
        expected = int((raw + corr) * 1000)
        if abs(expected - actual) < max(6000, expected * 0.005):
            return True
    raw = float(table.pkikp_wave(q_depth, angle))
    if raw >= 0 and angle > 100:
        expected = int((raw + corr) * 1000)
        if abs(expected - actual) < max(6000, expected * 0.005):
            return True
    return False


def arrival_mask(lats, lons, elevations, p_waves, q_lat, q_lon, q_depth, q_origin, q_mag, consider_intensity,
                 increasing_p_window, p_wave_only, table: TravelTable) -> np.ndarray:
    """Vectorised ClusterAnalysis.couldBeArrival over many candidate events."""
    actual = np.asarray(p_waves, dtype=np.int64) - q_origin
    dist = gcd(q_lat, q_lon, lats, lons)
    angle = to_angle(dist)
    ok = np.ones(len(angle), dtype=bool)
    if consider_intensity:
        ok &= np.asarray(get_ratio(q_mag, gcd_to_geo(dist))) >= 3.0
    corr = elevation_correction(np.asarray(elevations, dtype=float))
    raw = np.asarray(table.p_wave(q_depth, angle))
    good = raw >= 0
    expected = np.where(good, (raw + corr) * 1000.0, 0.0).astype(np.int64)
    limit = (np.maximum(10000, 1000 + expected * 0.01) if increasing_p_window
             else np.full(len(angle), P_WAVE_INACCURACY))
    result = good & (np.abs(expected - actual) < limit)
    if p_wave_only:
        return ok & result
    raw = np.asarray(table.pkp_wave(q_depth, angle))
    good = raw >= 0
    expected = np.where(good, (raw + corr) * 1000.0, 0.0).astype(np.int64)
    result |= good & (np.abs(expected - actual) < np.maximum(6000, expected * 0.005))
    raw = np.asarray(table.pkikp_wave(q_depth, angle))
    good = (raw >= 0) & (angle > 100)
    expected = np.where(good, (raw + corr) * 1000.0, 0.0).astype(np.int64)
    result |= good & (np.abs(expected - actual) < np.maximum(6000, expected * 0.005))
    return ok & result


def could_be_s_arrival(lat, lon, elevation, p_wave, q_lat, q_lon, q_depth, q_origin, q_mag, table: TravelTable) -> bool:
    """ClusterAnalysis.couldBeSArrival."""
    actual = p_wave - q_origin
    dist = float(gcd(q_lat, q_lon, lat, lon))
    angle = float(to_angle(dist))
    if float(get_intensity(q_mag, gcd_to_geo(dist))) < 3.0:
        return False
    raw = float(table.s_wave(q_depth, angle))
    if raw >= 0:
        expected = int((raw + elevation_correction(elevation) * 1.5) * 1000)
        diff = actual - expected
        return diff > -2000 - expected * 0.03 and diff < 6000 + expected * 0.05
    return False


def select_first(c1, e1, c2, e2):
    """EarthquakeAnalysis.selectBetterHypocenter, elementwise: True where the first one wins."""
    c1, c2 = np.asarray(c1), np.asarray(c2)
    h1, h2 = heuristic(c1, e1), heuristic(c2, e2)
    first = c1 > (c2 * 1.3).astype(np.int64)
    second = c2 > (c1 * 1.3).astype(np.int64)
    return first | (~second & (h1 > h2))


# --------------------------------------------------------------------- search

class Locator:
    def __init__(self, table: TravelTable, settings: FinderSettings | None = None):
        self.table = table
        self.settings = settings or FinderSettings()

    def _evaluate(self, depth: np.ndarray, angle: np.ndarray, corr: np.ndarray, p_waves: np.ndarray):
        """EarthquakeAnalysis.analyseHypocenter for every row of ``angle``, each at its own depth.
        Returns (correct, err, origin) per row."""
        tt = self.table.p_wave_lookup(np.asarray(depth, dtype=float)[:, None], angle)
        unknown = tt == NO_ARRIVAL
        origin = p_waves[None, :] - np.where(unknown, 0.0, (tt + corr[None, :]) * 1000.0).astype(np.int64)
        origin[unknown] = UNKNOWN_ORIGIN
        # origin = median of the per-station origins (Java sorts; selecting is equivalent and faster)
        k = (origin.shape[1] - 1) // 2
        if origin.shape[1] > 1:
            best_origin = np.partition(origin, k, axis=1)[:, k]
        else:
            best_origin = origin[:, 0]
        bad = best_origin == UNKNOWN_ORIGIN
        diff = np.abs(origin - best_origin[:, None]).astype(float)
        thr = self.settings.p_wave_inaccuracy
        close = diff < thr
        acc = close.sum(axis=1)
        e = np.where(close, diff, (diff - thr) * 0.2 + thr) / 1000.0
        err = (e * e).sum(axis=1)
        return np.where(bad, 0, acc), np.where(bad, MAX_DOUBLE, err), best_origin

    def _depth_search(self, angle: np.ndarray, corr: np.ndarray, p_waves: np.ndarray, depth_iterations: int):
        """getBestAtDepth for every row of ``angle``: ternary search over 0..750 km plus 0 and 10 km.
        Returns per row (correct, err, origin, depth)."""
        P = angle.shape[0]
        lower = np.zeros(P)
        upper = np.full(P, MAX_DEPTH)
        rng = upper - lower
        h1 = self._evaluate(lower + rng * (1 / 3.0), angle, corr, p_waves)       # "upperHypocenter"
        h2 = self._evaluate(lower + rng * (2 / 3.0), angle, corr, p_waves)       # "lowerHypocenter"
        b_c, b_e, b_o = np.zeros(P, dtype=np.int64), np.full(P, np.inf), np.zeros(P, dtype=np.int64)
        b_d = np.zeros(P)
        for _ in range(depth_iterations):
            go_up = select_first(h1[0], h1[1], h2[0], h2[1])
            h1, h2 = h2, h1                                   # Java swaps its two references
            upper = np.where(go_up, (upper + lower) / 2.0, upper)
            lower = np.where(go_up, lower, (upper + lower) / 2.0)
            # rows going up probe the upper third of their new range, the others the lower third
            depth = np.where(go_up, lower + (upper - lower) / 3.0, lower + (upper - lower) * (2 / 3.0))
            c, e, o = self._evaluate(depth, angle, corr, p_waves)
            h1 = (np.where(go_up, c, h1[0]), np.where(go_up, e, h1[1]), np.where(go_up, o, h1[2]))
            h2 = (np.where(go_up, h2[0], c), np.where(go_up, h2[1], e), np.where(go_up, h2[2], o))
            win = select_first(c, e, b_c, b_e)
            b_c[win], b_e[win], b_o[win], b_d[win] = c[win], e[win], o[win], depth[win]
        for extra in (0.0, 10.0):
            c, e, o = self._evaluate(np.full(P, extra), angle, corr, p_waves)
            win = select_first(c, e, b_c, b_e)
            b_c[win], b_e[win], b_o[win] = c[win], e[win], o[win]
            b_d[win] = extra
        return b_c, b_e, b_o, b_d

    @staticmethod
    def _event_arrays(events):
        ev_lat = np.array([e.lat for e in events], dtype=float)
        ev_lon = np.array([e.lon for e in events], dtype=float)
        corr = elevation_correction(np.array([e.elevation for e in events], dtype=float))
        p_waves = np.array([e.p_wave for e in events], dtype=np.int64)
        return ev_lat, ev_lon, corr, p_waves

    def best_at_points(self, lat, lon, events, depth_iterations):
        ev_lat, ev_lon, corr, p_waves = self._event_arrays(events)
        angle = to_angle(gcd(np.asarray(lat, dtype=float)[:, None], np.asarray(lon, dtype=float)[:, None],
                             ev_lat[None, :], ev_lon[None, :]))
        P = angle.shape[0]
        workers = min(THREADS, max(1, P // CHUNK)) if _POOL is not None else 1
        if workers <= 1:
            return self._depth_search(angle, corr, p_waves, depth_iterations)
        # every candidate point is independent: evaluate blocks of them in parallel (numpy releases the GIL)
        blocks = np.array_split(np.arange(P), workers)
        parts = list(_POOL.map(lambda b: self._depth_search(angle[b], corr, p_waves, depth_iterations), blocks))
        return tuple(np.concatenate([part[k] for part in parts]) for k in range(4))

    def _native_best_at_points(self, lat, lon, events, depth_iterations: int):
        """best_at_points through native/locator.c, or None when the library is absent."""
        lib = native_locator()
        if lib is None or not events:
            return None
        ev_lat, ev_lon, corr, p_waves = self._event_arrays(events)
        lat = np.ascontiguousarray(lat, dtype=np.float64)
        lon = np.ascontiguousarray(lon, dtype=np.float64)
        ev_lat = np.ascontiguousarray(ev_lat, dtype=np.float64)
        ev_lon = np.ascontiguousarray(ev_lon, dtype=np.float64)
        corr = np.ascontiguousarray(corr, dtype=np.float64)
        p_waves = np.ascontiguousarray(p_waves, dtype=np.int64)
        n = len(lat)
        out_c = np.empty(n, dtype=np.float64)
        out_e = np.empty(n, dtype=np.float64)
        out_o = np.empty(n, dtype=np.int64)
        out_d = np.empty(n, dtype=np.float64)
        pointer = ctypes.POINTER
        double, int64, cfloat = ctypes.c_double, ctypes.c_int64, ctypes.c_float
        lib.scan_area(
            n, len(events), int(depth_iterations), float(self.settings.p_wave_inaccuracy),
            lat.ctypes.data_as(pointer(double)), lon.ctypes.data_as(pointer(double)),
            ev_lat.ctypes.data_as(pointer(double)), ev_lon.ctypes.data_as(pointer(double)),
            corr.ctypes.data_as(pointer(double)), p_waves.ctypes.data_as(pointer(int64)),
            self.table.p.ctypes.data_as(pointer(cfloat)), self.table.p.shape[0], self.table.p.shape[1],
            out_c.ctypes.data_as(pointer(double)), out_e.ctypes.data_as(pointer(double)),
            out_o.ctypes.data_as(pointer(int64)), out_d.ctypes.data_as(pointer(double)))
        return out_c, out_e, out_o, out_d

    def scan_area(self, events, max_dist: float, points: int, lat0: float, lon0: float, depth_iterations: int):
        """EarthquakeAnalysis.scanArea: a spiral of ``points`` candidates around (lat0, lon0)."""
        if points <= 0 or not events:
            return None
        c = max_dist / math.sqrt(points)
        n = np.arange(points, dtype=np.float64)
        lat, lon = move_on_globe(lat0, lon0, np.sqrt(n) * c, 360.0 / (PHI * PHI) * n)
        native = self._native_best_at_points(lat, lon, events, depth_iterations)
        b_c, b_e, b_o, b_d = native if native is not None else self.best_at_points(lat, lon, events, depth_iterations)
        # fold the candidates in order (as the Java stream does); plain Python is fastest here
        cs = b_c.tolist()
        with np.errstate(divide="ignore", invalid="ignore"):
            hs = ((b_c.astype(float) * b_c) / (b_e * b_e)).tolist()
        bi, bc, bh = -1, 0, 0.0
        for i in range(points):
            ci = cs[i]
            if ci > int(bc * 1.3):
                bi, bc, bh = i, ci, hs[i]
            elif not bc > int(ci * 1.3) and hs[i] > bh:
                bi, bc, bh = i, ci, hs[i]
        if bi < 0:
            return None
        return PreliminaryHypocenter(float(lat[bi]), float(lon[bi]), float(b_d[bi]), int(b_o[bi]),
                                     float(b_e[bi]), int(b_c[bi]))

    @staticmethod
    def better(h1: PreliminaryHypocenter | None, h2: PreliminaryHypocenter | None):
        if h1 is None:
            return h2
        if h2 is None:
            return h1
        return h1 if bool(select_first(h1.correct, h1.err, h2.correct, h2.err)) else h2

    def run_finder(self, events, lat0: float, lon0: float, previous: Hypocenter | None, far: bool):
        """EarthquakeAnalysis.runHypocenterFinder (CPU path)."""
        if not events:
            return None
        res = self.settings.resolution
        iterations_difference = int(round((res - 40.0) / 14.0))
        universal = (res * res + 600) / 2200.0
        point_mul = universal * universal * 0.33
        best = None
        _lat, _lon = lat0, lon0
        if far and (previous is None or previous.correct_events < 24 or previous.correctness < 0.8):
            best = self.scan_area(events, 90.0 / 360.0 * EARTH_CIRCUMFERENCE, int(40000 * point_mul), _lat, _lon,
                                  6 + iterations_difference)
            _lat, _lon = best.lat, best.lon
        if previous is None or previous.correct_events < 42 or previous.correctness < 0.9:
            hyp = self.scan_area(events, 2500.0, int(20000 * point_mul), _lat, _lon, 7 + iterations_difference)
        else:
            hyp = self.scan_area(events, 1000.0, int(10000 * point_mul), _lat, _lon, 7 + iterations_difference)
        best = self.better(hyp, best)
        _lat, _lon = best.lat, best.lon
        hyp = self.scan_area(events, 100.0, int(4000 * point_mul), _lat, _lon, 8 + iterations_difference)
        best = self.better(hyp, best)
        _lat, _lon = best.lat, best.lon
        hyp = self.scan_area(events, 10.0, int(4000 * point_mul), _lat, _lon, 10 + iterations_difference)
        best = self.better(hyp, best)
        return best

    # -- steps of postProcess --------------------------------------------------
    def refresh(self, events, best: PreliminaryHypocenter) -> None:
        """Recount correct stations and error with a full depth search around the found point."""
        c, e, _o, _d = self.best_at_points(np.array([best.lat]), np.array([best.lon]), events, DEPTH_ITERS_POLYGONS)
        best.correct, best.err = int(c[0]), float(e[0])

    def depth_interval(self, events, best: PreliminaryHypocenter):
        """calculateDepthConfidenceInterval: (min depth, max depth) of the acceptable range."""
        ev_lat, ev_lon, corr, p_waves = self._event_arrays(events)
        angle = to_angle(gcd(best.lat, best.lon, ev_lat, ev_lon))
        um = (self.settings.resolution ** 2 + 600) / 2200.0
        depths = np.arange(0.0, MAX_DEPTH, 1.0 / um)
        c, e, _o = self._evaluate(depths, np.broadcast_to(angle, (len(depths), len(angle))), corr, p_waves)
        limit = float(heuristic(best.correct, best.err)) / CONFIDENCE_LEVEL
        good = heuristic(c, e) > limit
        upper = depths[good & (depths < best.depth)]
        lower = depths[good & (depths > best.depth)]
        return (float(upper.min()) if upper.size else best.depth, float(lower.max()) if lower.size else best.depth)

    def polygon_intervals(self, events, best: PreliminaryHypocenter) -> list[tuple] | None:
        """calculatePolygonConfidenceIntervals: the nested confidence polygons, outermost first.

        The innermost one is walked first, and its rays give up at ``LOCATION_UNCERTAINTY_STOP``:
        a solution whose innermost region reaches that far is rejected by the caller (the limit
        is half of that), and walking all four regions out to the 5000 km edge costs five
        seconds for every noisy cluster. None is returned when that happens."""
        n = len(events)
        mul = 80.0 / (n * n + 8.0) + 0.9
        inner = self.polygon_interval(events, best, 1.25 * mul, stop=LOCATION_UNCERTAINTY_STOP)
        if inner is None:
            return None
        return [self.polygon_interval(events, best, factor * mul) for factor in (3.0, 2.0, 1.5)] + [inner]

    @staticmethod
    def unbounded_polygons() -> list[tuple]:
        """What a solution whose confidence region runs past ``LOCATION_UNCERTAINTY_STOP`` gets:
        four polygons that reach that far, so the caller rejects it as it would have."""
        rays = CONFIDENCE_POLYGON_EDGES
        return [(rays, 0.0, [LOCATION_UNCERTAINTY_STOP] * rays, 0, 0) for _ in range(4)]

    def polygon_interval(self, events, best: PreliminaryHypocenter, threshold: float,
                         stop: float | None = None) -> tuple | None:
        """calculatePolygonConfidenceInterval: walk outwards along 64 rays until the solution degrades.
        With ``stop``, None is returned as soon as a ray is still good that far from the centre."""
        rays = CONFIDENCE_POLYGON_EDGES
        ang = np.arange(rays) / rays * 360.0
        dist = np.full(rays, CONFIDENCE_POLYGON_STEP)
        step = np.full(rays, CONFIDENCE_POLYGON_STEP)
        min_o = np.full(rays, np.iinfo(np.int64).max, dtype=np.int64)
        max_o = np.full(rays, np.iinfo(np.int64).min, dtype=np.int64)
        limit = float(heuristic(best.correct, best.err)) / threshold
        active = (step > CONFIDENCE_POLYGON_MIN_STEP) & (dist < CONFIDENCE_POLYGON_MAX_DIST)
        while active.any():
            idx = np.nonzero(active)[0]
            lat, lon = move_on_globe(best.lat, best.lon, dist[idx], ang[idx])
            c, e, o, _d = self.best_at_points(lat, lon, events, DEPTH_ITERS_POLYGONS)
            valid = heuristic(c, e) > limit
            grew = idx[valid]
            dist[grew] += step[grew]
            if stop is not None and (dist >= stop).any():
                return None                          # good at least up to ``stop`` minus one step: far past the limit
            max_o[grew] = np.maximum(max_o[grew], o[valid])
            min_o[grew] = np.minimum(min_o[grew], o[valid])
            shrank = idx[~valid]
            step[shrank] /= 2.0
            dist[shrank] -= step[shrank]
            active = (step > CONFIDENCE_POLYGON_MIN_STEP) & (dist < CONFIDENCE_POLYGON_MAX_DIST)
        seen_min = min_o != np.iinfo(np.int64).max
        seen_max = max_o != np.iinfo(np.int64).min
        lo = int(min_o[seen_min].min()) if seen_min.any() else 0
        hi = int(max_o[seen_max].max()) if seen_max.any() else 0
        return (rays, 0.0, [float(x) for x in dist], lo, hi)


# ------------------------------------------------------------------ magnitudes

def select_magnitude(mags: list[MagnitudeReading]) -> float:
    """EarthquakeAnalysis.selectMagnitude: the median of the closest 42 usable readings."""
    if not mags:
        return NO_MAGNITUDE
    chosen = [m for m in sorted(mags, key=lambda m: m.distance)
              if 90 < m.distance < 2000 and m.input_type == VELOCITY]
    for m in sorted(mags, key=lambda m: m.distance):
        if 90 < m.distance < 2000 and m.input_type == VELOCITY:
            continue
        if len(chosen) < MAG_TARGET:
            chosen.append(m)
        else:
            break
    chosen.sort(key=lambda m: m.magnitude)
    return chosen[int((len(chosen) - 1) * 0.5)].magnitude
