"""The detection engine: stations, per-station pickers, clustering and location.

This is the local counterpart of GlobalQuakeServer's runtime. It owns

  * the station list (each station is analysed by the StationBank of its sample rate),
  * the cluster analysis and the earthquake analysis (ported from GlobalQuake),
  * the archive of past earthquakes,

and runs three periodic tasks like the original (GlobalQuakeRuntime):

  * every 100 ms: feed queued records through the station pickers
  * every 300 ms: cluster the picks, locate the clusters
  * every 1 s:    60-second ratio history, expire events and earthquakes, save the archive

Results leave the engine as events (``fire``) and as snapshots for clients.
"""
from __future__ import annotations

import math
import threading
import time
import traceback
import uuid as _uuid
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .archive import EarthquakeArchive
from .cluster import Cluster, ClusterAnalysis, Earthquake, now_ms
from .detector import StationBank, velocity_factor
from .earthquakes import EarthquakeAnalysis
from .geo import Regions, get_max_pga, great_circle_distance as gcd
from .hypocenter import set_threads
from .stations import MAX_NEARBY_DIST, Station, fill_nearby
from .travel import TravelTable

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULTS = {
    "travel_table": str(ROOT / "data" / "travel_table.dat"),
    "geo_cache": str(ROOT / "data" / "geo_cache.npz"),
    "archive": str(ROOT / "data" / "archive.json"),
    "log_seconds": 92.0,             # per-station log; picks use each event's own copy (GlobalQuake extracts 90 s)
    "store_minutes": 5.0,            # GlobalQuake: logsStoreTimeMinutes
    "threads": 1,                    # worker threads of the hypocenter search: they share one interpreter, so
                                     # more than one only slows the picking (see hypocenter.THREADS)
    "background_search": True,       # search on a worker thread; the picking never waits for it
    "max_archived": 2000,            # local + upstream + 48 h of USGS and StationView circles
}

NEIGHBOUR_SLICE_MS = 20.0            # of neighbour-list work per engine tick


def nominal_rate(fs: float) -> float:
    """The sample rate a picker bank is keyed by.

    Recorders do not all agree on what "200 Hz" is: their records say 196.75, 199.55, 200.17
    or 200.87. Keyed by those numbers exactly, the engine made a bank of its own for each one
    (180 banks seventeen minutes after a start, each with a ring, its filters and a compiled
    detector, and none of them ever freed), and a station whose records disagreed hopped
    between banks, its analysis reset at every record. A bank is keyed by the round rate a
    declared one stands for: from 16 Hz on, the nearest multiple of 10 Hz when it is within
    2 % of it (they all are 200), otherwise the nearest whole number (62.5 is 62); from 2 Hz
    on, the nearest whole number within 2 % (4.096 stays what it is); below that the rate to
    a thousandth, where the jitter of a recorder is smaller than that.
    """
    fs = float(fs)
    nearest = round(fs)
    if fs >= 16.0:
        ten = float(round(fs / 10.0) * 10)
        if ten and abs(fs - ten) <= 0.02 * fs:
            return ten
        return float(nearest)
    if fs >= 2.0 and abs(fs - nearest) <= 0.02 * fs:
        return float(nearest)
    return round(fs, 3)


class Engine:
    def __init__(self, config: dict | None = None):
        cfg = dict(DEFAULTS)
        cfg.update({k: v for k, v in (config or {}).items() if v is not None})
        self.cfg = cfg
        self.log_lines: deque = deque(maxlen=400)
        self.sink = None                        # fn(line): the app's log file, when it has one
        t0 = time.time()
        self.travel = TravelTable.load(cfg["travel_table"])
        self.regions = Regions(Path(cfg["geo_cache"]))
        self.load_seconds = time.time() - t0
        set_threads(cfg["threads"])

        self.stations: list[Station] = []
        self.by_key: dict[str, Station] = {}
        self.banks: dict[float, StationBank] = {}
        self.earthquakes: list[Earthquake] = []
        self.cluster_analysis = ClusterAnalysis(self)
        self.earthquake_analysis = EarthquakeAnalysis(self, bool(cfg["background_search"]))
        self.archive = EarthquakeArchive(Path(cfg["archive"]), self, int(cfg["max_archived"]))
        self.listeners: list = []                 # fn(kind, payload) called in the engine thread
        self.indexing = _uuid.uuid4()
        self.lock = threading.RLock()
        self.station_lat = np.zeros(0)
        self.station_lon = np.zeros(0)
        self._dirty_stations = True
        self._new_station_ids: list[int] = []    # added since the neighbour lists were last completed
        self._neighbour_queue: deque | None = None   # indices still to recompute in the pass under way
        self._fresh_queue: deque | None = None   # ...after the new stations still to scan for them
        self._affected: np.ndarray | None = None
        self._neighbour_done = False             # every station has its list at least once
        self._bank_index: dict | None = None     # bank -> (rows, station indexes) of its stations
        self._last_rebuild = 0.0
        self._last_station_add = 0.0
        self.snapshot: dict = {}
        self.inbox: deque = deque()           # records handed over by other threads, drained by the engine thread
        self.stats = {"ticks": 0, "tick_ms_max": 0.0, "records": 0, "rebuilds": 0, "inbox_peak": 0,
                      "banks": 0}
        self._recent: dict = defaultdict(deque)   # stat -> [(clock, value)]: the last minute only
        self._recent_lock = threading.Lock()      # the engine thread appends, the dashboard reads
        self._hints: deque = deque(maxlen=8)      # single-station (E3WS) epicenters, for the locator's first guess
        self._hints_lock = threading.Lock()

    # ------------------------------------------------------------- load
    def note(self, stat: str, value: float) -> None:
        """Remember one measurement for a minute, for the recent load figures."""
        now = time.monotonic()
        with self._recent_lock:
            recent = self._recent[stat]
            recent.append((now, value))
            while recent and now - recent[0][0] > 60.0:
                recent.popleft()

    def recent(self) -> dict:
        """The load of the last minute, unlike ``stats`` whose maxima are since start-up:
        the figures to watch when stations are added."""
        now = time.monotonic()
        with self._recent_lock:                  # a private copy: the engine thread goes on appending
            seen = {stat: list(recent) for stat, recent in self._recent.items()}
        out = {}
        for stat, recent in seen.items():
            fresh = [value for clock, value in recent if now - clock <= 60.0]
            if fresh:
                unit = "" if stat == "inbox" else "_ms"      # the inbox figure is a number of records
                out[f"{stat}_recent_max{unit}"] = round(max(fresh), 1)
                out[f"{stat}_avg{unit}"] = round(sum(fresh) / len(fresh), 1)
            if stat == "locate":
                out["locations_per_min"] = len(fresh)
        records = seen.get("records", [])
        span = (now - records[0][0]) if len(records) > 1 else 60.0
        out["records_per_sec"] = round(len(records) / span, 1) if len(records) > 1 else 0.0
        return out

    # ------------------------------------------------------------- hints
    def note_hint(self, lat: float, lon: float, magnitude: float, at_ms: int | None = None) -> None:
        """Remember a single-station (E3WS) epicenter. The locator's first search starts there
        when a cluster forms near it, instead of at the cluster's root: one station's estimate
        is a better first guess than the average of its picks, and the warning circle exists
        before the multi-station solution does."""
        at = int(at_ms if at_ms is not None else time.time() * 1000)
        with self._hints_lock:
            self._hints.append((at, float(lat), float(lon), float(magnitude)))

    def hint_for(self, lat: float, lon: float, at_ms: int | None = None,
                 max_km: float = 300.0, max_age_ms: int = 60_000):
        """The most recent E3WS epicenter near (lat, lon), or None. (lat, lon, magnitude, at_ms)."""
        now = int(at_ms if at_ms is not None else time.time() * 1000)
        with self._hints_lock:
            fresh = [hint for hint in self._hints if 0 <= now - hint[0] <= max_age_ms]
        for at, hint_lat, hint_lon, magnitude in reversed(fresh):
            if float(gcd(lat, lon, hint_lat, hint_lon)) <= max_km:
                return hint_lat, hint_lon, magnitude, at
        return None

    # ------------------------------------------------------------- plumbing
    def log(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        self.log_lines.append(line)
        print(line, flush=True)
        if self.sink is not None:
            self.sink(line)

    def add_listener(self, fn) -> None:
        self.listeners.append(fn)

    def fire(self, kind: str, payload) -> None:
        for fn in list(self.listeners):
            try:
                fn(kind, payload)
            except Exception as e:                 # a listener must never break the engine
                self.log(f"listener error on {kind}: {e!r}")

    # ------------------------------------------------------------- stations
    def add_station(self, net: str, sta: str, cha: str, loc: str, lat: float, lon: float, alt: float,
                   sensitivity: float = -1, input_type: str = "UNKNOWN", source: str = "") -> Station:
        """Register an analysis channel; returns the Station (existing one if already known)."""
        key = f"{net}.{sta}.{loc}.{cha}"
        with self.lock:
            st = self.by_key.get(key)
            if st is None:
                st = Station(len(self.stations), net, sta, cha, loc, lat, lon, alt, sensitivity, input_type, source)
                st.index = st.sid
                self.stations.append(st)
                self.by_key[key] = st
                self._dirty_stations = True
                self._bank_index = None
                self._new_station_ids.append(st.sid)
                self._last_station_add = time.time()
            elif source and not st.source:
                st.source = source
            return st

    def bank_for(self, fs: float) -> StationBank:
        """The picker bank of a sample rate, taken as the nominal one it is (see nominal_rate)."""
        fs = nominal_rate(fs)
        bank = self.banks.get(fs)
        if bank is None:
            bank = StationBank(fs, log_seconds=float(self.cfg["log_seconds"]),
                               store_minutes=float(self.cfg["store_minutes"]))
            self.banks[fs] = bank
            self.stats["banks"] = len(self.banks)
            self.log(f"picker bank for {fs:g} Hz ({len(self.banks)} now)")
        return bank

    def attach(self, station: Station, fs: float, start_ms: int = 0) -> StationBank:
        """Bind a station to the picker bank of its sample rate: to the row it used before when
        it has one there (a station that changed its rate and came back), otherwise a new one."""
        if station.bank is not None:
            return station.bank
        bank = self.bank_for(fs)
        station.bank = bank
        self._bank_index = None
        station.row = station.rows.get(bank.fs, -1)
        if station.row < 0:
            station.row = bank.add_station({"id": station.key, "sensitivity": station.sensitivity,
                                            "input": station.input, "station": station,
                                            "disabled": station.disabled})
            station.rows[bank.fs] = station.row
        else:
            bank.reset_station(station.row, start_ms)     # what the row remembers is from another visit
        bank.objs[station.row] = station
        return bank

    def submit(self, station: Station, start_ms: int, samples, fs: float) -> None:
        """Queue one decoded record from any thread; the engine thread feeds it to the picker."""
        self.inbox.append((station, int(start_ms), samples, float(fs)))

    def drain_inbox(self) -> int:
        """Feed every queued record (engine thread only)."""
        count = len(self.inbox)
        if count > self.stats["inbox_peak"]:
            self.stats["inbox_peak"] = count
        self.note("inbox", count)
        while self.inbox:
            station, start_ms, samples, fs = self.inbox.popleft()
            self.feed(station, start_ms, samples, fs)
        return count

    def feed(self, station: Station, start_ms: int, samples, fs: float) -> None:
        """Hand one decoded record to the station's picker (engine thread only: it may attach the station)."""
        nominal = nominal_rate(fs)
        if station.bank is None or station.bank.fs != nominal:
            with self.lock:
                if station.bank is not None:      # the station changed its sample rate: start over
                    station.bank.reset_station(station.row, start_ms)
                    station.bank = None
                self.attach(station, nominal, start_ms)
        station.bank.feed(station.row, start_ms, samples)
        self.stats["records"] += 1
        self.note("records", 1)

    def request_rebuild(self) -> None:
        """Say that stations were added: the engine thread recomputes the neighbour lists at its
        next tick. For callers on other threads (the ingest loop, the phone node server)."""
        with self.lock:
            self._dirty_stations = True

    def rebuild_if_needed(self, force: bool = False) -> None:
        """Bring the neighbour lists up to date (engine thread only).

        ``force`` recomputes every station at once (start-up, tests). Otherwise the work is done
        in slices of ``NEIGHBOUR_SLICE_MS`` per call, so the picking never waits: with 7,000
        stations a full pass is 4 to 12 s of work. Only the stations that may have changed are
        visited again: the ones within 4000 km of a station added since the last pass, and the
        new ones themselves.
        """
        if force:
            with self.lock:
                self._start_neighbour_pass(all_stations=True)
                self._neighbour_slice(None)
            return
        if self._neighbour_queue is not None:      # a pass is under way
            self._neighbour_slice(NEIGHBOUR_SLICE_MS)
            return
        if not self._dirty_stations:
            return
        # the neighbour lists take a moment with thousands of stations: wait for the list to settle,
        # then rebuild at most every 10 s (the original rebuilds when its station list changes)
        if time.time() - self._last_rebuild < 10.0 or time.time() - self._last_station_add < 3.0:
            return
        with self.lock:
            self._start_neighbour_pass(all_stations=not self._neighbour_done)
        self._neighbour_slice(NEIGHBOUR_SLICE_MS)

    def _start_neighbour_pass(self, all_stations: bool) -> None:
        """Index the stations for the clients and queue the ones whose neighbour list to recompute."""
        self.station_lat = np.array([s.lat for s in self.stations], dtype=float)
        self.station_lon = np.array([s.lon for s in self.stations], dtype=float)
        self._last_rebuild = time.time()
        self._dirty_stations = False
        self._bank_index = None
        self.indexing = _uuid.uuid4()
        for i, s in enumerate(self.stations):
            s.index = i
        if all_stations:
            self._fresh_queue = deque()           # nothing to scan: every station is recomputed
            self._affected = None
            self._neighbour_queue = deque(range(len(self.stations)))
        else:
            self._fresh_queue = deque(i for i in self._new_station_ids if 0 <= i < len(self.stations))
            self._affected = np.zeros(len(self.stations), dtype=bool)
            self._affected[list(self._fresh_queue)] = True       # the new stations themselves
            self._neighbour_queue = deque()
        self._new_station_ids = []
        self.stats["rebuilds"] += 1

    def _neighbour_slice(self, budget_ms: float | None) -> None:
        """A slice of the pass under way: with ``None`` all that is left, else at most ``budget_ms``
        of work. First the stations added since the last pass are scanned for the ones within
        4000 km of them, then the neighbour lists are recomputed. The clients are told when the
        pass is over."""
        fresh, queue = self._fresh_queue, self._neighbour_queue
        if fresh is None or queue is None:
            return
        end = time.perf_counter() + (1e9 if budget_ms is None else budget_ms) / 1000.0
        stations, lat, lon = self.stations, self.station_lat, self.station_lon
        while time.perf_counter() < end:
            if fresh:
                i = fresh.popleft()
                self._affected |= gcd(lat[i], lon[i], lat, lon) <= MAX_NEARBY_DIST
            elif queue:
                fill_nearby(stations, lat, lon, queue.popleft())
            elif self._affected is None:
                break
            else:                                   # the scan is over: these are the ones to recompute
                queue.extend(int(k) for k in np.nonzero(self._affected)[0])
                self._affected = None
        left = len(fresh) + len(queue) + (int(self._affected.sum()) if self._affected is not None else 0)
        self.stats["neighbours_pending"] = left
        if not fresh and not queue and self._affected is None:
            self._neighbour_queue = None
            self._neighbour_done = True
            self.fire("stations_changed", None)

    # ---------------------------------------------------------------- ticks
    def tick_100ms(self, t: int) -> float:
        t0 = time.perf_counter()
        for bank in self.banks.values():
            bank.tick(t)
        if self.earthquake_analysis.background:
            self.earthquake_analysis.collect()     # a hypocenter search finished meanwhile
        return (time.perf_counter() - t0) * 1000.0

    def announce_picks(self) -> None:
        """The new picks of the phone nodes to the listeners, before the cluster pass: from the
        moment the picker sees a P wave on a phone, that phone keeps what its sensor saw (see
        phone_server). Stations of every other network are not announced: there are thousands of
        picks a minute of those, and nobody waits for them.

        This is what drains the banks' lists of new events. Nothing else did (the cluster pass
        reads the lists each station keeps): every pick since the start stayed referenced there,
        with its arrays, and this method kept announcing the phone's old picks again every tick
        (2026-12-10: one phone asked to record every 20 s for an hour over a single old pick)."""
        for bank in self.banks.values():
            for event in bank.drain_new():
                station = event.st
                if station is not None and station.net == "VR":
                    self.fire("station_pick", event)

    def tick_300ms(self, t: int) -> float:
        t0 = time.perf_counter()
        self.rebuild_if_needed()
        spent = time.perf_counter()
        self.stats["300_rebuild_ms"] = round((spent - t0) * 1000, 1)
        self.note("rebuild", (spent - t0) * 1000)
        self.announce_picks()
        self.cluster_analysis.run(t)
        spent2 = time.perf_counter()
        self.stats["300_cluster_ms"] = round((spent2 - spent) * 1000, 1)
        self.note("cluster", (spent2 - spent) * 1000)
        self.earthquake_analysis.run(t)
        spent3 = time.perf_counter()
        self.stats["300_quake_ms"] = round((spent3 - spent2) * 1000, 1)
        self.note("quake", (spent3 - spent2) * 1000)
        return (time.perf_counter() - t0) * 1000.0

    def tick_1s(self, t: int) -> float:
        t0 = time.perf_counter()
        for bank in self.banks.values():
            bank.second(t)
        self.earthquake_analysis.second(t)
        self.archive.flush(t)
        self.build_snapshot(t)
        return (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------- snapshots
    def bank_indices(self) -> dict:
        """Per bank: the rows and the station indexes of its stations. Scanning every station for
        every bank (dozens of them, twice a second with the snapshot) was a tenth of the engine
        thread with eight thousand stations; the lists are kept while the station list stands still."""
        if self._bank_index is None:
            rows: dict = defaultdict(list)
            cols: dict = defaultdict(list)
            for station in self.stations:
                if station.bank is not None and station.row >= 0:
                    rows[station.bank].append(station.row)
                    cols[station.bank].append(station.sid)
            self._bank_index = {bank: (rows[bank], cols[bank]) for bank in self.banks.values() if rows[bank]}
        return self._bank_index

    def station_states(self) -> dict:
        """Per-station state for clients: 60 s max ratio, event mode, data delay."""
        n = len(self.stations)
        ratio = np.zeros(n)
        event_mode = np.zeros(n, dtype=bool)
        delay = np.full(n, -1, dtype=np.int64)
        t = now_ms()
        for bank, (rows, cols) in self.bank_indices().items():
            ratio[cols] = bank.max_ratio_60s()[rows]
            event_mode[cols] = bank.in_event_mode()[rows]
            last = bank.last_record[rows]
            delay[cols] = np.where(last == 0, -1, t - last)
        return {"ratio": ratio, "event_mode": event_mode, "delay_ms": delay}

    def build_snapshot(self, t: int) -> dict:
        """Immutable view for the network thread, rebuilt once a second."""
        with self.lock:
            states = self.station_states()
            displayable = np.zeros(len(self.stations), dtype=bool)
            for bank, (rows, cols) in self.bank_indices().items():
                displayable[cols] = ((states["delay_ms"][cols] >= 0) & (states["delay_ms"][cols] < 5 * 60_000)
                                     & (bank.num_records[rows] >= 3))
            self.snapshot = {
                "indexing": self.indexing,
                "stations": list(self.stations),
                "ratio": states["ratio"],
                "event_mode": states["event_mode"],
                "delay_ms": states["delay_ms"],
                "displayable": displayable,
                "earthquakes": list(self.earthquakes),
                "clusters": list(self.cluster_analysis.clusters),
                "archive": list(self.archive.quakes),
                "time_ms": t,
            }
        return self.snapshot

    def bank_health(self, now: int | None = None) -> dict:
        """Per sample-rate bank: how many stations have recent data, what is queued for the pickers
        and which records were set aside. This tells a station that is silent because nothing
        comes from one that is silent because the engine cannot keep up."""
        now = now_ms() if now is None else now
        out = {}
        for fs, bank in self.banks.items():
            if not bank.n:
                continue
            last = bank.last_record[:bank.n]
            has = last > 0
            out[f"{fs:g}"] = {
                "stations": int(bank.n),
                "live": int((has & (now - last <= 60_000)).sum()),
                "silent": int((has & (now - last > 60_000)).sum()),
                "never": int((~has).sum()),
                "queued_stations": len(bank.queued),
                "queued_records": sum(len(bank.queue[i]) for i in bank.queued),
                "set_aside": dict(bank.set_aside),
            }
        return out

    # ---------------------------------------------------------------- info
    def quake_info(self, eq: Earthquake) -> dict:
        """Everything the client shows for one earthquake."""
        cluster = eq.cluster
        hyp = cluster.last_valid
        prev = cluster.previous
        out = {
            "uuid": eq.uuid, "lat": eq.lat, "lon": eq.lon, "depth": eq.depth, "origin": eq.origin,
            "magnitude": eq.mag, "region": eq.region, "revision": eq.revision_id,
            "last_update": eq.last_update, "source": eq.source,
            "max_pga": get_max_pga(self.regions, eq.lat, eq.lon, eq.depth, eq.mag) if hyp is not None else 0.0,
            "cluster": (cluster.uuid, cluster.anchor_lat, cluster.anchor_lon, cluster.level),
            "quality": None, "polygons": None, "counts": None, "mags": None, "fixed_depth": False,
        }
        if hyp is None:
            return out
        out["quality"] = hyp.quality
        out["fixed_depth"] = hyp.depth_fixed
        out["polygons"] = hyp.polygons
        out["counts"] = (hyp.total_events, hyp.used_events, hyp.reduced_events, hyp.correct_events)
        out["mags"] = [m.magnitude for m in hyp.mags]
        out["_hyp"] = hyp
        out["_previous"] = prev
        return out


class EngineThread(threading.Thread):
    """Runs the engine's periodic work in its own thread, as GlobalQuake's scheduled executors do:
    queued records and the station pickers every 100 ms, clustering and location every 300 ms, the
    one-second maintenance every second. The network loop only ever calls Engine.submit()."""

    def __init__(self, engine: Engine, stop: threading.Event | None = None):
        super().__init__(name="gq-engine", daemon=True)
        self.engine = engine
        self.stop_event = stop or threading.Event()

    def run(self) -> None:
        last = {100: 0, 300: 0, 1000: 0}
        previous = time.perf_counter()
        while not self.stop_event.is_set():
            t = now_ms()
            loop_t0 = time.perf_counter()
            self.engine.note("loop", (loop_t0 - previous) * 1000.0)     # how often the picking really runs
            previous = loop_t0
            self.engine.stats["loop_alive"] = round(time.time(), 3)      # watchdog: overwritten every loop
            self.engine.stats["loop_where"] = "start"
            try:
                spent = time.perf_counter()
                self.engine.stats["loop_where"] = "drain"
                self.engine.drain_inbox()
                drained = (time.perf_counter() - spent) * 1000
                self.engine.stats["drain_ms"] = round(drained, 1)
                self.engine.note("drain", drained)
                for period, tick in ((100, self.engine.tick_100ms), (300, self.engine.tick_300ms),
                                     (1000, self.engine.tick_1s)):
                    if t - last[period] >= period:
                        spent = time.perf_counter()
                        self.engine.stats["loop_where"] = f"tick{period}"
                        tick(t)
                        took = (time.perf_counter() - spent) * 1000
                        stats = self.engine.stats
                        stats[f"tick_{period}_ms_max"] = round(max(took, stats.get(f"tick_{period}_ms_max", 0.0)), 1)
                        self.engine.note(f"tick_{period}", took)
                        last[period] = t
            except Exception as e:  # noqa: BLE001  (the engine must keep running; report and go on)
                self.engine.log("engine thread error: %r\n%s" % (e, traceback.format_exc()[-800:]))
            self.stop_event.wait(0.02)

    def stop(self) -> None:
        self.stop_event.set()
        self.engine.earthquake_analysis.close()
