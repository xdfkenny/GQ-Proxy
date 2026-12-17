"""Earthquake location, magnitude and life cycle, ported from GlobalQuake's EarthquakeAnalysis.

Every few hundred milliseconds each cluster with P-wave picks is processed:

  * the picks are spread out (at most 60, the farthest ones first)
  * a hypocenter search runs (see hypocenter.py), then again on the best-fitting
    subset once there are more than 12 picks
  * confidence regions and quality are computed, and the magnitude is taken
    as the median of per-station magnitude estimates
  * the solution is accepted only if enough picks fit (>= 50 %, >= 5 stations)
    and it is at least as good as the previous revision; otherwise the
    earthquake is removed (or only its magnitude refreshed)

Earthquakes are archived when they get old. The archive is kept as JSON.

The search is the expensive step: tenths of a second to several seconds with many
picks, and several clusters are active at once with thousands of stations. Done on
the engine thread it stopped the picking for that long, so in ``background`` mode it
runs on a worker thread over a copy of the picks, and the engine thread applies the
result at its next tick (:meth:`EarthquakeAnalysis.collect`). One search per cluster
is in flight at a time; everything that touches live engine state stays on the engine
thread.
"""
from __future__ import annotations

import math
import queue
import threading
import time

import numpy as np

from .cluster import Cluster, Earthquake, now_ms
from .geo import calculate_angle, gcd_to_geo, geological_distance, great_circle_distance as gcd, to_angle
from .hypocenter import (ACCELERATION, DEFAULT, LOW_FREQ, LOCATION_UNCERTAINTY_LIMIT, LOCATION_UNCERTAINTY_STOP,
                         ULTRA_LOW_FREQ, UNKNOWN_ORIGIN, Hypocenter, Locator, MAX_EVENTS, MagnitudeReading,
                         MIN_RATIO, NO_MAGNITUDE, ObviousArrivalsInfo, PickedEvent, PreliminaryHypocenter,
                         QUADRANTS, REDUCE_AMOUNT, REDUCE_ITERATIONS, REDUCE_LIMIT, FinderSettings, arrival_mask,
                         select_magnitude)
from .intensity import get_magnitude, get_magnitude_by_accelerometer, get_magnitude_by_ratio, get_ratio
from .travel import NO_ARRIVAL

STORE_TABLE = (3, 3, 3, 3, 3, 3, 5, 6, 8, 16, 30, 30, 30, 40, 40, 40)   # minutes, by magnitude step
REDUCE_REVISIONS = True
SEARCH_STALE_S = 30.0            # a search the worker has not answered in this long is written off


class _Previous:
    """What the search reads of the previous solution: a copy, so the worker never touches the original."""

    __slots__ = ("correct_events", "correctness")

    def __init__(self, previous):
        self.correct_events = previous.correct_events
        self.correctness = previous.correctness


class _Job:
    __slots__ = ("cluster", "selected", "lat0", "lon0", "previous", "settings", "sent")

    def __init__(self, cluster, selected, settings, lat0: float | None = None, lon0: float | None = None):
        self.cluster = cluster
        self.selected = selected
        self.lat0 = cluster.anchor_lat if lat0 is None else lat0
        self.lon0 = cluster.anchor_lon if lon0 is None else lon0
        previous = cluster.previous
        self.previous = None if previous is None else _Previous(previous)
        self.settings = settings
        self.sent = time.monotonic()


def get_depth_correction(depth: float) -> float:
    """EarthquakeAnalysis.getDepthCorrection."""
    return math.log10(depth + 160.0) - math.log10(160.0)


class EarthquakeAnalysis:
    def __init__(self, ctx, background: bool = False):
        self.ctx = ctx
        self.locator = Locator(ctx.travel, FinderSettings())
        self.testing = False
        self.searches = 0
        self.search_ms = 0.0
        # the search on a worker thread (see the module docstring)
        self.background = bool(background)
        self.pending: dict = {}              # cluster -> the search in flight (engine thread only)
        self.jobs: queue.PriorityQueue = queue.PriorityQueue()
        self._sequence = 0                       # to keep the order among jobs of the same size
        self.results: queue.SimpleQueue = queue.SimpleQueue()
        self.worker: threading.Thread | None = None
        # rejected solutions log one line a minute with the count behind it: every cluster with
        # a shaky solution lands here and it was ~250 lines an hour of real log
        self._uncertainty_last = 0.0
        self._uncertainty_suppressed = 0

    # ------------------------------------------------------------------ run
    def run(self, time_ms: int) -> None:
        if self.background:
            self.collect()
            stale = time.monotonic() - SEARCH_STALE_S
            for cluster, job in list(self.pending.items()):    # a search the worker never answered
                if job.sent < stale:
                    del self.pending[cluster]
                    self.ctx.log(f"hypocenter search of {cluster} was not answered: tried again")
        for cluster in list(self.ctx.cluster_analysis.clusters):
            try:
                t0 = time.perf_counter()
                self.process_cluster(cluster, self.create_list_of_picked_events(cluster))
                self.ctx.note("prepare", (time.perf_counter() - t0) * 1000.0)
            except Exception as e:                      # never let one cluster stop the others
                self.ctx.log(f"earthquake analysis failed for {cluster}: {e!r}")

    def _timed(self, stat: str, fn, *args):
        """One step of the post-processing, with its time remembered (the load figures)."""
        t0 = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.ctx.note(stat, (time.perf_counter() - t0) * 1000.0)

    def collect(self) -> int:
        """Apply the searches finished since the last call (engine thread only). Returns how many."""
        applied = 0
        while True:
            try:
                job, outcome = self.results.get_nowait()
            except queue.Empty:
                return applied
            self.pending.pop(job.cluster, None)
            cluster = job.cluster
            if cluster not in self.ctx.cluster_analysis.clusters:
                continue                               # the cluster is gone: nothing to locate any more
            if isinstance(outcome, Exception):
                self.ctx.log(f"hypocenter search of {cluster} failed: {outcome!r}")
                continue
            try:
                if outcome is not None:
                    best, keep, confidence = outcome
                    correct = [job.selected[k] for k in keep]
                    self._timed("post", self.post_process, job.selected, correct, cluster, best, job.settings, confidence)
                    applied += 1
            except Exception as e:                      # never let one cluster stop the others
                self.ctx.log(f"earthquake analysis failed for {cluster}: {e!r}")

    def close(self) -> None:
        """End the worker thread (engine thread only, at shut-down)."""
        if self.worker is not None:
            self.jobs.put((0, 0, None))
            self.worker = None

    def _work(self) -> None:
        """The worker: one search at a time, the cluster with the most picks first. A search
        takes seconds on a small CPU and noisy clusters keep coming; an earthquake gathers its
        picks quickly and must not wait behind them."""
        while True:
            _priority, _order, job = self.jobs.get()
            if job is None:
                return
            try:
                outcome = self.search(job.selected, job.lat0, job.lon0, job.previous)
            except Exception as e:  # noqa: BLE001
                outcome = e
            self.results.put((job, outcome))

    @staticmethod
    def create_list_of_picked_events(cluster: Cluster) -> list[PickedEvent]:
        out = []
        for event in cluster.assigned.values():
            if event.valid and not event.is_s_wave:
                out.append(PickedEvent(event.p_wave, event.st.lat, event.st.lon, event.st.alt, event.max_ratio))
        return out

    def process_cluster(self, cluster: Cluster, picked: list[PickedEvent]) -> None:
        if not picked:
            return
        if self.background and cluster in self.pending:
            return                                     # its previous search is still running
        eq = cluster.earthquake
        # recalculate only when the number of picks grew by some 20 %
        if eq is not None and REDUCE_REVISIONS:
            if len(picked) <= eq.next_report_event_count:
                return
            eq.next_report_event_count = int(len(picked) * 1.2)
        if cluster.last_epicenter_update * (1.1 if REDUCE_REVISIONS else 1.0) >= cluster.update_count:
            return
        cluster.last_epicenter_update = cluster.update_count
        self.preprocess(cluster, picked)

    def preprocess(self, cluster: Cluster, picked: list[PickedEvent]) -> None:
        picked.sort(key=lambda p: p.max_ratio)
        if picked[-1].max_ratio < MIN_RATIO:            # nothing stronger than the minimum: abort
            return
        settings = self.locator.settings
        if len(picked) < settings.min_stations:
            return
        selected = [picked[0]]
        self.find_good_events(picked, selected)
        self.find_hypocenter(selected, cluster, settings)

    @staticmethod
    def find_good_events(events: list[PickedEvent], selected: list[PickedEvent]) -> None:
        """Keep adding the pick that is farthest from the ones already selected.

        The distance of every pick to its closest selected one is kept in an array and lowered
        as picks are selected: two vector operations per added pick, where testing each pair again
        costs hundreds of thousands of calls for a cluster of a few hundred picks."""
        n = len(events)
        lat = np.array([e.lat for e in events])
        lon = np.array([e.lon for e in events])
        taken = np.zeros(n, dtype=bool)
        first = selected[0]
        taken[events.index(first)] = True
        closest = gcd(lat, lon, first.lat, first.lon)
        while len(selected) < MAX_EVENTS and len(selected) < n:
            closest[taken] = -1.0
            k = int(np.argmax(closest))             # the first of the farthest, as the walk over the list had it
            if closest[k] <= 0.0:
                break
            taken[k] = True
            selected.append(events[k])
            closest = np.minimum(closest, gcd(lat, lon, events[k].lat, events[k].lon))

    def find_hypocenter(self, selected: list[PickedEvent], cluster: Cluster, settings: FinderSettings) -> None:
        lat0, lon0 = cluster.anchor_lat, cluster.anchor_lon
        hint_for = getattr(self.ctx, "hint_for", None)
        if hint_for is not None:
            seeded = hint_for(lat0, lon0)
            if seeded is not None:               # a recent E3WS estimate near this cluster: start there
                lat0, lon0 = seeded[0], seeded[1]
        if not self.background:
            outcome = self.search(selected, lat0, lon0, cluster.previous)
            if outcome is None:
                return
            best, keep, confidence = outcome
            self._timed("post", self.post_process, selected, [selected[k] for k in keep], cluster, best, settings,
                        confidence)
            return
        if self.worker is None:
            self.worker = threading.Thread(target=self._work, name="gq-locator", daemon=True)
            self.worker.start()
        job = _Job(cluster, selected, settings, lat0, lon0)
        self.pending[cluster] = job                 # process_cluster lets the cluster be until it is answered
        self._sequence += 1
        self.jobs.put((-len(selected), self._sequence, job))

    def search(self, selected: list[PickedEvent], lat0: float, lon0: float, previous):
        """findHypocenter without the post-processing, so that it can run away from the engine
        thread: the search, then up to two more on the picks that fit best, then the confidence
        regions of the solution (the other expensive part: tenths of a second each on a small CPU,
        and several clusters are located in a busy minute).

        Returns the best solution, the indices into ``selected`` of the picks kept and the
        solution's (depth interval, polygons), or None."""
        t0 = time.perf_counter()
        correct = list(selected)
        position = {id(event): k for k, event in enumerate(selected)}
        best = self.locator.run_finder(correct, lat0, lon0, previous, True)
        if best is None:
            return None
        best2 = best
        for _ in range(REDUCE_ITERATIONS):
            if len(correct) > REDUCE_LIMIT:
                residuals = self.calculate_residuals(best, correct)
                target = len(residuals) - int(max(1, (len(residuals) - REDUCE_LIMIT) * REDUCE_AMOUNT))
                ranked = sorted(residuals.items(), key=lambda kv: kv[1])
                while len(ranked) > target:
                    ranked.pop()
                correct = [k for k, _v in ranked]
                best2 = self.locator.run_finder(correct, lat0, lon0, previous, False)
        if best2 is None:
            return None
        self.locator.refresh(correct, best2)
        depth_interval = self.locator.depth_interval(correct, best2)
        polygons = self.locator.polygon_intervals(correct, best2)
        took = time.perf_counter() - t0
        self.searches += 1
        self.search_ms += took
        self.ctx.note("locate", took * 1000.0)
        return best2, [position[id(k)] for k in correct], (depth_interval, polygons)

    def calculate_residuals(self, hypocenter: PreliminaryHypocenter, events: list[PickedEvent]) -> dict:
        """Travel-time residual (ms) of every pick that has a P arrival at the candidate hypocenter."""
        result = {}
        for event in events:
            actual = event.p_wave - hypocenter.origin
            dist = float(gcd(hypocenter.lat, hypocenter.lon, event.lat, event.lon))
            raw = float(self.ctx.travel.p_wave(hypocenter.depth, to_angle(dist)))
            if raw >= 0:
                expected = int((raw + event.elevation / 6000.0) * 1000)
                result[event] = abs(expected - actual)
        return result

    def post_process(self, selected: list[PickedEvent], correct: list[PickedEvent], cluster: Cluster,
                     best: PreliminaryHypocenter, settings: FinderSettings, confidence: tuple) -> None:
        """What needs the live engine (magnitude, the stations that should have picked, the
        earthquake's life cycle); ``confidence`` is (depth interval, polygons), found with the search."""
        depth_interval, polygons = confidence
        if polygons is None:                # the confidence region is unbounded: rejected below, see the locator
            polygons = self.locator.unbounded_polygons()
        hyp = Hypocenter(best, depth_interval, polygons)
        if hyp.correct_events == 0 or hyp.total_err == float.fromhex("0x1.fffffffffffffp+1023"):
            self.ctx.log("absurd hypocenter")
            return
        hyp.used_events = len(selected)
        hyp.reduced_events = len(correct)
        hyp.total_events = len(cluster.assigned)
        hyp.correct_events = self.calculate_actual_correct_events(selected, hyp)
        hyp.calculate_quality()
        self._timed("magnitude", self.calculate_magnitude, cluster, hyp, hyp)
        self._timed("obvious", self.calculate_obvious_arrivals, hyp)
        if not self.testing and hyp.magnitude == NO_MAGNITUDE:
            return
        if hyp.depth > 750.0 - 5.0:                    # too deep: probably a core phase
            if cluster.earthquake is not None:
                self.update_magnitude_only(cluster, hyp)
            return
        if not self.check_uncertainty(hyp, correct):
            if cluster.earthquake is not None:
                self.update_magnitude_only(cluster, hyp)
            return
        obvious_pct = 1.0
        if hyp.obvious is not None and hyp.obvious.total > 8:
            obvious_pct = hyp.obvious.pct
        pct = 100 * hyp.correctness
        valid = pct >= settings.correctness_threshold and hyp.correct_events >= settings.min_stations and obvious_pct >= 0.30
        if not valid:
            remove = (pct < settings.correctness_threshold * 0.75 or hyp.correct_events < settings.min_stations * 0.75
                      or obvious_pct < 0.20)
            eq = cluster.earthquake
            if remove and eq is not None:
                self.remove_quake(cluster, eq)
            return
        result = self.check_conditions(selected, hyp, cluster.previous, cluster, settings)
        if result == "OK":
            self.update_hypocenter(cluster, hyp)
        elif result != "NULL":
            self.update_magnitude_only(cluster, hyp)

    def calculate_actual_correct_events(self, events: list[PickedEvent], hyp: Hypocenter) -> int:
        """How many of the selected picks fit the hypocenter (P, PKP or PKIKP)."""
        return int(arrival_mask(np.array([e.lat for e in events]), np.array([e.lon for e in events]),
                               np.array([e.elevation for e in events], dtype=float),
                               np.array([e.p_wave for e in events], dtype=np.int64),
                               hyp.lat, hyp.lon, hyp.depth, hyp.origin, hyp.magnitude, False, False, False,
                               self.ctx.travel).sum())

    def calculate_obvious_arrivals(self, hyp: Hypocenter) -> None:
        """Stations close to the hypocenter that should have picked the P wave: did they?"""
        total = wrong = 0
        stations = self.ctx.stations
        if not stations:
            hyp.obvious = ObviousArrivalsInfo(0, 0)
            return
        lat = self.ctx.station_lat
        lon = self.ctx.station_lon
        dist = gcd(hyp.lat, hyp.lon, lat, lon)
        near = np.nonzero(dist <= 1000)[0]
        if near.size:
            angle = to_angle(dist[near])
            raw = np.asarray(self.ctx.travel.p_wave(hyp.depth, angle))
            ratio = np.asarray(get_ratio(hyp.magnitude, gcd_to_geo(dist[near])))
            corr = np.array([stations[k].alt for k in near], dtype=float) / 6000.0
            expected = hyp.origin + np.where(raw >= 0, (raw + corr) * 1000.0, 0.0).astype(np.int64)
            for j, k in enumerate(near):
                if raw[j] < 0 or ratio[j] < 256.0:
                    continue
                st = stations[k]
                if st.state_at(int(expected[j])) is not True:
                    continue
                total += 1
                if st.event_at(int(expected[j]), 20_000) is None:
                    wrong += 1
        hyp.obvious = ObviousArrivalsInfo(total, wrong)

    # ----------------------------------------------------------- uncertainty
    def check_uncertainty(self, hyp: Hypocenter, events: list[PickedEvent]) -> bool:
        hyp.depth_uncertainty = hyp.depth_interval[1] - hyp.depth_interval[0]
        hyp.location_uncertainty = max(hyp.polygons[-1][2]) if hyp.polygons[-1][2] else 0.0
        if hyp.location_uncertainty > LOCATION_UNCERTAINTY_LIMIT:
            self._log_uncertainty(hyp)
            return False
        if hyp.depth_uncertainty > 200.0 or (hyp.depth_uncertainty > 20.0
                                             and hyp.depth_interval[0] <= 10.0 and hyp.depth_interval[1] >= 10.0):
            self.fix_depth(hyp, 10.0, events)
        return True

    def _log_uncertainty(self, hyp: Hypocenter) -> None:
        """One line a minute, with how many rejects it stands for."""
        now = time.monotonic()
        if now - self._uncertainty_last < 60.0:
            self._uncertainty_suppressed += 1
            return
        suppressed = self._uncertainty_suppressed
        self._uncertainty_last = now
        self._uncertainty_suppressed = 0
        detail = (f"is over {LOCATION_UNCERTAINTY_STOP:.0f} km"
                  if hyp.location_uncertainty >= LOCATION_UNCERTAINTY_STOP
                  else f"{hyp.location_uncertainty:.1f}")
        suffix = f" (+{suppressed} more in the last minute)" if suppressed else ""
        self.ctx.log(f"location uncertainty {detail}: too high{suffix}")

    def fix_depth(self, hyp: Hypocenter, depth: float, events: list[PickedEvent]) -> None:
        hyp.depth = depth
        hyp.depth_fixed = True
        origins = []
        for event in events:
            dist = float(gcd(event.lat, event.lon, hyp.lat, hyp.lon))
            travel = float(self.ctx.travel.p_wave(depth, to_angle(dist)))
            if travel < 0:
                continue
            travel += event.elevation / 6000.0
            origins.append(event.p_wave - int(travel * 1000))
        if not origins:
            return
        origins.sort()
        hyp.origin = origins[(len(origins) - 1) // 2]

    def check_conditions(self, events: list[PickedEvent], best: Hypocenter, previous, cluster: Cluster,
                         settings: FinderSettings) -> str:
        if best.correct_events < settings.min_stations:
            return "NOT_ENOUGH_CORRECT_STATIONS"
        if self.check_quadrants(best, events) < 2.0:
            return "TOO_SHALLOW_ANGLE"
        if previous is not None:
            if best.quality.summary > previous.quality.summary:
                return "PREVIOUS_WAS_BETTER_QUALITY"
            if best.quality.summary < previous.quality.summary:
                return "OK"
        return "OK"

    @staticmethod
    def check_quadrants(hyp: Hypocenter, events: list[PickedEvent]) -> float:
        qua = [0] * QUADRANTS
        good = 0.0
        for event in events:
            angle = float(calculate_angle(hyp.lat, hyp.lon, event.lat, event.lon))
            q = int((angle * QUADRANTS) / 360.0)
            if qua[q] == 0:
                good += 0.5
            if qua[q] == 1:
                good += 0.5
            qua[q] += 1
        return good

    # ------------------------------------------------------------- magnitude
    def calculate_magnitude(self, cluster: Cluster, location: Hypocenter, assign: Hypocenter) -> None:
        assign.magnitude = NO_MAGNITUDE
        assign.mags = []
        good = list(cluster.assigned.values())
        if not good:
            return
        self.assign_magnitude(location, assign, good, DEFAULT)
        if assign.magnitude > 4.0:
            self.assign_magnitude(location, assign, good, LOW_FREQ)
        if assign.magnitude > 6.5:
            mgl = assign.magnitude
            self.assign_magnitude(location, assign, good, ULTRA_LOW_FREQ)
            pct = min(1.0, (assign.magnitude - 6.0) * 1.25)
            assign.magnitude = mgl * (1 - pct) + assign.magnitude * pct

    def assign_magnitude(self, loc: Hypocenter, assign: Hypocenter, good_events: list, mtype: str) -> None:
        """The magnitude estimate of every usable pick, all at once.

        Each relation is inverted by bisection, up to 400 numpy steps: station by station that
        is a second for a cluster of a few hundred picks, and far more for the thousands of
        picks a mass reconnection produces, all of it on the engine thread. Solved together,
        the steps are shared: the same answer for every station, in a fraction of the time."""
        usable = [event for event in good_events
                  if event.valid and event.max_velocity >= 0 and event.max_ratio >= 0]
        if not usable:
            assign.magnitude = NO_MAGNITUDE
            assign.mags = []
            assign.magnitude_type = mtype
            return
        table = self.ctx.travel
        lat = np.array([event.st.lat for event in usable], dtype=float)
        lon = np.array([event.st.lon for event in usable], dtype=float)
        alt = np.array([event.st.alt for event in usable], dtype=float)
        dist_gc = gcd(loc.lat, loc.lon, lat, lon)
        dist_ge = geological_distance(loc.lat, loc.lon, -loc.depth, lat, lon, alt / 1000.0)
        s_raw = np.asarray(table.s_wave(loc.depth, to_angle(dist_gc)), dtype=float)
        expected_s = (loc.origin + s_raw * 1000).astype(np.int64)
        last_record = np.array([event.st.latest_log_time for event in usable], dtype=np.int64)
        mul = np.where((s_raw == NO_ARRIVAL) | (last_record > expected_s + 8000), 0.95,
                       np.maximum(1.0, 3.0 - dist_gc / 400.0))
        max_velocity = np.array([event.max_velocity_of(mtype) for event in usable], dtype=float)
        max_ratio = np.array([event.max_ratio for event in usable], dtype=float)
        using_ratio = np.array([bool(event.using_ratio) for event in usable])
        accelerometer = np.array([event.st.input == ACCELERATION for event in usable])
        magnitude = np.zeros(len(usable))
        chosen = using_ratio
        if chosen.any():
            magnitude[chosen] = get_magnitude_by_ratio(dist_ge[chosen], max_ratio[chosen] * mul[chosen])
        chosen = ~using_ratio & accelerometer
        if chosen.any():
            magnitude[chosen] = get_magnitude_by_accelerometer(dist_ge[chosen], max_velocity[chosen] * mul[chosen])
        chosen = ~using_ratio & ~accelerometer
        if chosen.any():
            magnitude[chosen] = get_magnitude(dist_ge[chosen], max_velocity[chosen] * mul[chosen])
        magnitude -= get_depth_correction(loc.depth)
        mags = [MagnitudeReading(float(magnitude[k]), float(dist_gc[k]), int(last_record[k]) - event.p_wave, event.st.input)
                for k, event in enumerate(usable)]
        if not mags:
            assign.magnitude = NO_MAGNITUDE
            assign.mags = []
            assign.magnitude_type = mtype
            return
        mags.sort(key=lambda m: m.event_age)
        age_limit = max(2000, min(16000, mags[int(len(mags) * 0.25 - 1)].event_age))
        while len(mags) > 4 and mags[0].event_age < age_limit:
            mags.pop(0)
        assign.mags = mags
        assign.magnitude = float(select_magnitude(mags))
        assign.magnitude_type = mtype

    # ------------------------------------------------------------ life cycle
    def update_hypocenter(self, cluster: Cluster, best: Hypocenter, time_ms: int | None = None) -> None:
        t = time_ms if time_ms is not None else now_ms()
        cluster.update_anchor(best)
        cluster.revision_id += 1
        cluster.previous = best
        cluster.last_valid = best
        if cluster.earthquake is None:
            eq = Earthquake(cluster, self.ctx, t, source="local")
            self._log_latency(cluster, best, t)
            if not self.testing:
                self.ctx.earthquakes.append(eq)
                self.ctx.fire("quake_create", eq)
            cluster.earthquake = eq
        else:
            cluster.earthquake.update(self.ctx, t)
            if not self.testing:
                self.ctx.fire("quake_update", (cluster.earthquake, best))

    def _log_latency(self, cluster: Cluster, best: Hypocenter, solution_ms: int) -> None:
        """The warning chain of this first solution, and the blind radius it implies."""
        log = getattr(self.ctx, "log", None)
        picks = [event.p_wave for event in cluster.assigned.values() if getattr(event, "p_wave", 0)]
        if log is None or not picks or not best.origin or best.origin == UNKNOWN_ORIGIN:
            return
        from .latency import stages
        chain = stages(min(picks), cluster.created_ms, solution_ms, best.origin)
        log(f"[latency] Cluster#{cluster.cid}: first pick {chain['pick_to_cluster_ms']} ms to cluster, "
            f"{chain['cluster_to_solution_ms']} ms to solution, origin to solution "
            f"{chain['origin_to_solution_ms']} ms -> blind radius {chain['blind_radius_km']:.0f} km")

    def update_magnitude_only(self, cluster: Cluster, best: Hypocenter) -> None:
        eq = cluster.earthquake
        if eq is not None and cluster.previous is not None:
            # magnitudes from the new picks, but at the previous (trusted) location
            self._timed("magnitude", self.calculate_magnitude, cluster, cluster.previous, best)
            if not self.testing and best.magnitude == NO_MAGNITUDE:
                return
            cluster.revision_id += 1
            cluster.previous.magnitude_update(best)
            if not self.testing:
                self.ctx.fire("quake_update", (eq, cluster.previous))

    def archive_local_quake(self, eq: Earthquake, reason: str) -> None:
        """Keep the last solution of a local quake that is leaving the live set.

        A quake the clients already saw is history: whether it expires, a later pick set is
        rejected, or its cluster decays below CLUSTER_MIN_SIZE, it must reach the archive
        instead of vanishing. On 2026-12-10 the M4.9 near Caracas was broadcast to the clients
        and then lost from both the live list and the archive because a removal path skipped
        this (reported in the build review; see ``remove_quake`` and ``ClusterAnalysis``).
        """
        if eq.source != "local" or eq.origin <= 0:
            return                       # never had a solution: nothing worth keeping
        try:
            self.ctx.archive.archive_quake(eq, save=False)   # the engine flushes it each tick
        except Exception as e:           # noqa: BLE001 - a failed save must not block the removal
            self.ctx.log(f"archive of {eq} ({reason}) failed: {e!r}")
            return
        self.ctx.fire("quake_archive", eq)

    def remove_quake(self, cluster: Cluster, eq: Earthquake) -> None:
        self.archive_local_quake(eq, "solution rejected")
        if eq in self.ctx.earthquakes:
            self.ctx.earthquakes.remove(eq)
        self.ctx.fire("quake_remove", eq)
        cluster.earthquake = None
        cluster.previous = None
        cluster.last_valid = None
        cluster.reset_anchor()

    def should_remove(self, earthquake: Earthquake, margin_seconds: int, time_ms: int | None = None) -> bool:
        t = time_ms if time_ms is not None else now_ms()
        idx = max(0, min(len(STORE_TABLE) - 1, int((earthquake.mag + get_depth_correction(earthquake.depth)) * 2.0)))
        store_minutes = STORE_TABLE[idx] - margin_seconds / 60.0
        return (t - earthquake.origin > int(store_minutes) * 60 * 1000
                and t - earthquake.last_update > 0.25 * store_minutes * 60 * 1000)

    def second(self, time_ms: int | None = None) -> None:
        t = time_ms if time_ms is not None else now_ms()
        for earthquake in list(self.ctx.earthquakes):
            if earthquake.source == "local" and self.should_remove(earthquake, 0, t):
                self.archive_local_quake(earthquake, "expired")
                if earthquake in self.ctx.earthquakes:
                    self.ctx.earthquakes.remove(earthquake)
