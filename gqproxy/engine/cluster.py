"""Clustering of station detections, ported from GlobalQuake's ClusterAnalysis.

A Cluster groups the P-wave picks of nearby stations whose arrival times are
consistent with a common source. As more stations join, the cluster's "level"
rises (0-4) from how strong the detections are and how far apart the stations
are, which is what the client shows as a growing warning circle before an
earthquake has been located. Once a cluster has a located earthquake, the
analysis keeps deciding which picks really belong to it: S waves picked as P
are flagged and stolen back, and clusters that describe the same earthquake
are merged.

Every rule below mirrors the original; see ClusterAnalysis.java.
"""
from __future__ import annotations

import uuid as _uuid
from datetime import datetime, timezone

import numpy as np

from .geo import calculate_angle, gcd_to_geo, great_circle_distance as gcd
from .hypocenter import NO_ARRIVAL, arrival_mask, could_be_arrival, could_be_s_arrival, elevation_correction
from .intensity import get_intensity, get_ratio
from .stations import Station

MERGE_THRESHOLD = 0.54
CLUSTER_MIN_SIZE = 4                 # HypocsSettings clusterMinSize
NONE = -999.0
MAX_LEVEL = 4


def now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


class Cluster:
    __slots__ = ("uuid", "assigned", "root_lat", "root_lon", "anchor_lat", "anchor_lon", "level", "update_count",
                 "last_update", "created_ms", "earthquake", "previous", "last_valid", "revision_id",
                 "last_epicenter_update", "last_level", "last_last_update", "cid")

    _next_id = 0

    def __init__(self, time_ms: int | None = None):
        self.uuid = _uuid.uuid4()
        self.assigned: dict[Station, object] = {}        # station -> its Event in this cluster
        self.root_lat = self.root_lon = NONE
        self.anchor_lat = self.anchor_lon = NONE
        self.level = 0
        self.update_count = 0
        self.last_update = time_ms if time_ms is not None else now_ms()
        self.created_ms = self.last_update             # for the latency chain (engine/latency.py)
        self.earthquake = None
        self.previous = None                             # Hypocenter of the latest revision
        self.last_valid = None
        self.revision_id = 0
        self.last_epicenter_update = 0
        self.last_level = -1
        self.last_last_update = -1
        Cluster._next_id += 1
        self.cid = Cluster._next_id

    def contains(self, station: Station) -> bool:
        return station in self.assigned

    def tick(self, time_ms: int) -> None:
        if self.check_for_updates():
            self.calculate_root(self.anchor_lat == NONE)
            self.calculate_level()
            self.last_update = time_ms

    def check_for_updates(self) -> bool:
        upd = sum(e.updates_count for e in self.assigned.values())
        changed = upd != self.update_count
        self.update_count = upd
        return changed

    def calculate_level(self) -> None:
        """Level 0-4 from how many picks are strong and how spread the stations are."""
        dist_sum = 0.0
        n = 0
        lvl = [0, 0, 0, 0]
        for e in self.assigned.values():
            if not e.valid:
                continue
            dist_sum += float(gcd(self.root_lat, self.root_lon, e.st.lat, e.st.lon))
            n += 1
            if e.max_ratio >= 64:
                lvl[0] += 1
            if e.max_ratio >= 1000:
                lvl[1] += 1
            if e.max_ratio >= 10000:
                lvl[2] += 1
            if e.max_ratio >= 50000:
                lvl[3] += 1
        dist_avg = dist_sum / n if n else 0.0
        level = 0
        if (lvl[0] >= 7 or lvl[1] >= 4) and dist_avg > 10:
            level = 1
        if (lvl[1] >= 7 or lvl[2] >= 3) and dist_avg > 25:
            level = 2
        if (lvl[2] >= 5 or lvl[3] >= 3) and dist_avg > 50:
            level = 3
        if lvl[3] >= 4 and dist_avg > 75:
            level = 4
        self.level = level

    def calculate_root(self, use_as_anchor: bool) -> None:
        n = 0
        sum_lat = sum_sin = sum_cos = 0.0
        for e in self.assigned.values():
            if not e.valid:
                continue
            lon = np.radians(e.st.lon)
            sum_lat += e.st.lat
            sum_sin += np.sin(lon)
            sum_cos += np.cos(lon)
            n += 1
        if n > 0:
            self.root_lat = sum_lat / n
            self.root_lon = float(np.degrees(np.arctan2(sum_sin / n, sum_cos / n)))
            if self.root_lon < -180:
                self.root_lon += 360
            elif self.root_lon > 180:
                self.root_lon -= 360
            if use_as_anchor:
                self.anchor_lat, self.anchor_lon = self.root_lat, self.root_lon

    def update_anchor(self, hypocenter) -> None:
        self.anchor_lat, self.anchor_lon = hypocenter.lat, hypocenter.lon

    def reset_anchor(self) -> None:
        self.anchor_lat, self.anchor_lon = self.root_lat, self.root_lon

    def __repr__(self):
        return (f"Cluster#{self.cid}({len(self.assigned)} events, level {self.level}, "
                f"root {self.root_lat:.2f},{self.root_lon:.2f})")


class Earthquake:
    __slots__ = ("uuid", "cluster", "region", "last_update", "created_at", "last_lat", "last_lon",
                 "next_report_event_count", "wrong", "source")

    def __init__(self, cluster: Cluster, ctx, time_ms: int | None = None, uid=None, source: str = "local"):
        self.cluster = cluster
        self.uuid = uid or _uuid.uuid4()
        self.source = source
        self.next_report_event_count = 0
        self.wrong = False
        self.region = ctx.regions.get_region(self.lat, self.lon)
        self.last_lat, self.last_lon = self.lat, self.lon
        t = time_ms if time_ms is not None else now_ms()
        self.last_update = t
        self.created_at = t

    @property
    def mag(self) -> float:
        hyp = self.cluster.last_valid
        return 0.0 if hyp is None else hyp.magnitude

    @property
    def revision_id(self) -> int:
        return 0 if self.cluster.last_valid is None else self.cluster.revision_id

    @property
    def last_update_ms(self) -> int:
        return self.last_update

    @property
    def depth(self) -> float:
        hyp = self.cluster.last_valid
        return 0.0 if hyp is None else hyp.depth

    @property
    def lat(self) -> float:
        hyp = self.cluster.last_valid
        return 0.0 if hyp is None else hyp.lat

    @property
    def lon(self) -> float:
        hyp = self.cluster.last_valid
        return 0.0 if hyp is None else hyp.lon

    @property
    def origin(self) -> int:
        hyp = self.cluster.last_valid
        return 0 if hyp is None else hyp.origin

    @property
    def hypocenter(self):
        return self.cluster.previous

    def update(self, ctx, time_ms: int) -> None:
        if self.lat != self.last_lat or self.lon != self.last_lon:
            self.region = ctx.regions.get_region(self.lat, self.lon)
        self.last_lat, self.last_lon = self.lat, self.lon
        self.last_update = time_ms

    def __repr__(self):
        return f"Earthquake(M{self.mag:.1f} {self.lat:.2f},{self.lon:.2f} {self.region!r})"


class ClusterAnalysis:
    def __init__(self, ctx):
        self.ctx = ctx
        self.clusters: list[Cluster] = []
        self._arrays_cache: tuple | None = None   # the events of the pass with their coordinates and times
        self._free: dict = {}                     # station -> its picks that may still join a cluster

    # ------------------------------------------------------------- helpers
    def _events(self) -> list:
        """Every event of every station, in station order then newest first."""
        out = []
        for st in self.ctx.stations:
            if st.bank is not None and st.events:
                out.extend(st.events)
        return out

    def _arrays(self) -> tuple:
        """``_events()`` with the coordinates of their stations and their pick times, as arrays.

        Several phases of a pass look at every event; with thousands of stations that is tens
        of thousands of them, and building the arrays once per pass instead of once per phase
        and per located earthquake is most of the difference."""
        if self._arrays_cache is None:
            events = self._events()
            self._arrays_cache = (events,
                                  np.array([e.st.lat for e in events], dtype=float),
                                  np.array([e.st.lon for e in events], dtype=float),
                                  np.array([e.st.alt for e in events], dtype=float),
                                  np.array([e.p_wave for e in events], dtype=np.int64))
        return self._arrays_cache

    @staticmethod
    def _s_mask(lat, lon, elev, p, hyp, table) -> np.ndarray:
        """Vectorised ClusterAnalysis.couldBeSArrival (over the arrays of ``_arrays``)."""
        actual = p - hyp.origin
        dist = gcd(hyp.lat, hyp.lon, lat, lon)
        angle = (dist / 40082.0) * 360.0
        ok = np.asarray(get_intensity(hyp.magnitude, gcd_to_geo(dist))) >= 3.0
        raw = np.asarray(table.s_wave(hyp.depth, angle))
        good = raw >= 0
        expected = np.where(good, (raw + elevation_correction(elev) * 1.5) * 1000.0, 0.0).astype(np.int64)
        diff = actual - expected
        with np.errstate(invalid="ignore"):
            ok &= good & (diff > -2000 - expected * 0.03) & (diff < 6000 + expected * 0.05)
        return ok

    @staticmethod
    def is_free(event) -> bool:
        """A pick that may still join a cluster: a valid P pick that has none."""
        return event.valid and not event.is_s_wave and event.p_wave > 0 and event.cluster is None

    def _free_events(self) -> dict:
        """The free picks of every station that has any, in the station's own order. Listed once
        per pass: looking for them station by station, in every cluster and for every pick that
        has no cluster yet, was most of the cost of a pass with thousands of stations."""
        free = {}
        is_free = self.is_free
        for st in self.ctx.stations:
            events = st.events
            if st.bank is None or not events:
                continue
            picks = [event for event in events if is_free(event)]
            if picks:
                free[st] = picks
        return free

    # ---------------------------------------------------------------- run
    def run(self, time_ms: int) -> None:
        self._arrays_cache = None
        self.clear_s_waves()
        self.mark_s_waves()
        self._free = self._free_events()      # after the S waves are flagged: that is when being free last changes
        self.expand_existing_clusters()
        self.create_new_clusters()
        self.steal_events()
        self.merge_clusters()
        self.update_clusters(time_ms)

    def _located(self):
        return [(c, c.earthquake) for c in self.clusters if c.earthquake is not None]

    def clear_s_waves(self) -> None:
        events, lat, lon, elev, p = self._arrays()
        if not events:
            return
        table = self.ctx.travel
        for cluster, eq in self._located():
            hyp = self._hyp(eq)
            s_ok = self._s_mask(lat, lon, elev, p, hyp, table)
            p_ok = arrival_mask(lat, lon, elev, p, hyp.lat, hyp.lon, hyp.depth, hyp.origin, hyp.magnitude,
                                True, False, True, table)
            clear = (~s_ok) | p_ok
            for e in [events[k] for k in np.nonzero(clear)[0]]:
                if e.valid and e.is_s_wave:
                    e.is_s_wave = False

    def mark_s_waves(self) -> None:
        events, lat, lon, elev, p = self._arrays()
        if not events:
            return
        table = self.ctx.travel
        for cluster, eq in self._located():
            hyp = self._hyp(eq)
            s_ok = self._s_mask(lat, lon, elev, p, hyp, table)
            p_ok = arrival_mask(lat, lon, elev, p, hyp.lat, hyp.lon, hyp.depth, hyp.origin, hyp.magnitude,
                                True, False, True, table)
            mark = s_ok & (~p_ok)
            for e in [events[k] for k in np.nonzero(mark)[0]]:
                if e.valid and not e.is_s_wave:
                    e.is_s_wave = True

    @staticmethod
    def _hyp(eq: Earthquake):
        return eq.cluster.last_valid

    # ------------------------------------------------------------ expansion
    def expand_existing_clusters(self) -> None:
        for c in list(self.clusters):
            self.expand_cluster(c)

    @staticmethod
    def potential_arrival(ev, e, dist: float) -> bool:
        if (e.valid and ev.valid and not ev.is_s_wave and not e.is_s_wave and ev.p_wave > 0
                and ev.cluster is None):
            reach = int((dist * 1000.0) / 5.0)
            if e.p_wave - reach - 2500 <= ev.p_wave <= e.p_wave + reach + 2500:
                return True
        return False

    def expand_cluster(self, cluster: Cluster) -> None:
        if cluster.earthquake is not None and cluster.previous is not None and cluster.previous.correct_events > 7:
            self.expand_p_waves(cluster)
        free = self._free
        todo = list(cluster.assigned.values())
        while todo:
            new_events = []
            for e in todo:
                # (the picks of each neighbour that could join are in the list made for this pass;
                # they are checked again, since the pass keeps assigning them)
                if not (e.valid and not e.is_s_wave):
                    continue
                for st, dist, _ang in e.st.nearby:
                    if st in cluster.assigned or any(ne.st is st for ne in new_events):
                        continue
                    reach = int((dist * 1000.0) / 5.0)
                    for ev in free.get(st, ()):
                        if (ev.cluster is None and self.is_free(ev)
                                and e.p_wave - reach - 2500 <= ev.p_wave <= e.p_wave + reach + 2500):
                            new_events.append(ev)
                            break
            for event in new_events:
                if event.st not in cluster.assigned:
                    cluster.assigned[event.st] = event
                    event.cluster = cluster
            todo = new_events

    def expand_p_waves(self, cluster: Cluster) -> None:
        """Every pick of the world that fits the located earthquake joins its cluster.

        The test is the vectorised couldBeArrival over all of them at once: one call, where
        calling it pick by pick cost a tenth of a millisecond each, tens of thousands of times
        per pass and per earthquake."""
        eq = cluster.earthquake
        hyp = self._hyp(eq)
        events, stations = [], []
        for st in self.ctx.stations:
            if st.bank is None or st in cluster.assigned or not st.events:
                continue
            for event in st.events:
                if event.valid and not event.is_s_wave:
                    events.append(event)
                    stations.append(st)
        if not events:
            return
        table = self.ctx.travel
        mask = arrival_mask(np.array([e.st.lat for e in events]), np.array([e.st.lon for e in events]),
                            np.array([e.st.alt for e in events], dtype=float),
                            np.array([e.p_wave for e in events], dtype=np.int64),
                            hyp.lat, hyp.lon, hyp.depth, hyp.origin, hyp.magnitude, True, True, False, table)
        for k in np.nonzero(mask)[0]:
            st = stations[k]
            if st not in cluster.assigned:               # the first of its picks that fits
                cluster.assigned[st] = events[k]
                events[k].cluster = cluster

    # ------------------------------------------------------------ creation
    def create_new_clusters(self, time_ms: int | None = None) -> None:
        free = self._free
        for st in self.ctx.stations:
            picks = free.get(st)
            if not picks:
                continue
            nearby = st.nearby
            for event in picks:
                if not self.is_free(event):              # (it may have joined a cluster in this pass)
                    continue
                # Whether a pick starts a cluster depends only on the free picks of the stations
                # around it: when they are the same ones as last time, the answer is the same
                seen = []
                for close, _dist, _ang in nearby:
                    seen.append(tuple(map(id, free[close])) if close in free else None)
                seen = tuple(seen)
                if seen == event._around:
                    continue
                event._around = seen
                valid_events = [event]
                for close, dist, _ang in nearby:
                    reach = int((dist * 1000.0) / 5.0)
                    for e in free.get(close, ()):
                        if (e.cluster is None and self.is_free(e)
                                and event.p_wave - reach - 2500 <= e.p_wave <= event.p_wave + reach + 2500):
                            valid_events.append(e)
                            break
                if len(valid_events) >= CLUSTER_MIN_SIZE:
                    self.expand_cluster(self.create_cluster(valid_events, time_ms))

    def create_cluster(self, valid_events: list, time_ms: int | None = None) -> Cluster:
        t = time_ms if time_ms is not None else now_ms()
        cluster = Cluster(t)
        for ev in valid_events:
            if ev.st not in cluster.assigned:
                cluster.assigned[ev.st] = ev
                ev.cluster = cluster
                cluster.last_update = t
        cluster.calculate_root(True)
        self.clusters.append(cluster)
        self.ctx.fire("cluster_create", cluster)
        return cluster

    # -------------------------------------------------------------- stealing
    def steal_events(self) -> None:
        events, lat, lon, elev, p = self._arrays()
        located = self._located()
        if not events or not located:
            return
        table = self.ctx.travel
        best: dict[int, tuple] = {}          # id(event) -> (cluster, event, expected intensity)
        for cluster, eq in located:
            hyp = self._hyp(eq)
            not_p = ~arrival_mask(lat, lon, elev, p, hyp.lat, hyp.lon, hyp.depth, hyp.origin, hyp.magnitude,
                                  True, False, True, table)
            dist = gcd(hyp.lat, hyp.lon, lat, lon)
            expected = np.asarray(get_intensity(hyp.magnitude, gcd_to_geo(dist)))
            for k in np.nonzero(not_p)[0]:
                e = events[k]
                if not (e.valid and e.is_s_wave):
                    continue
                old = best.get(id(e))
                if old is None or expected[k] > old[2]:
                    best[id(e)] = (cluster, e, expected[k])
        for cluster, e, _exp in best.values():
            st = e.st
            if st not in cluster.assigned:
                if e.cluster is not None:
                    e.cluster.assigned.pop(st, None)
                e.cluster = cluster
                cluster.assigned[st] = e

    # -------------------------------------------------------------- merging
    def can_merge(self, earthquake: Earthquake, cluster: Cluster) -> bool:
        if cluster.earthquake is not None and cluster.previous is not None:
            that_correct = cluster.previous.correct_events
            dist = float(gcd(earthquake.lat, earthquake.lon, cluster.earthquake.lat, cluster.earthquake.lon))
            if dist > 6000 / (1 + that_correct * 0.2):
                return False
        hyp = self._hyp(earthquake)
        events = list(cluster.assigned.values())
        if not events:
            return False
        mask = arrival_mask(np.array([e.st.lat for e in events]), np.array([e.st.lon for e in events]),
                           np.array([e.st.alt for e in events], dtype=float), np.array([e.p_wave for e in events], dtype=np.int64),
                           hyp.lat, hyp.lon, hyp.depth, hyp.origin, hyp.magnitude, True, True, True, self.ctx.travel)
        return int(mask.sum()) / len(events) > MERGE_THRESHOLD

    def merge_clusters(self) -> None:
        for earthquake in list(self.ctx.earthquakes):
            to_merge = [c for c in self.clusters if c is not earthquake.cluster and self.can_merge(earthquake, c)]
            if to_merge:
                self.merge(earthquake, to_merge)

    def merge(self, earthquake: Earthquake, to_merge: list[Cluster]) -> None:
        target = earthquake.cluster
        for cluster in to_merge:
            for st, event in list(cluster.assigned.items()):
                if st not in target.assigned:
                    target.assigned[st] = event
                    event.cluster = target
            other = cluster.earthquake
            if other is not None:
                target_quake = target.earthquake if target is not None else None
                if target_quake is None or target_quake.origin <= 0:
                    # nobody else will keep this solution: the surviving cluster has none
                    self.ctx.earthquake_analysis.archive_local_quake(
                        other, "merged into a cluster without a solution")
                if other in self.ctx.earthquakes:
                    self.ctx.earthquakes.remove(other)
                self.ctx.fire("quake_remove", other)
        for cluster in to_merge:
            if cluster in self.clusters:
                self.clusters.remove(cluster)

    # -------------------------------------------------------------- update
    def update_clusters(self, time_ms: int) -> None:
        remove, remove_badly = [], []
        for cluster in self.clusters:
            active = 0
            minimum = int(max(2, len(cluster.assigned) * 0.12))
            for st, event in list(cluster.assigned.items()):
                if not event.valid or event.is_s_wave:
                    event.cluster = None
                    del cluster.assigned[st]
                elif not event.has_ended:
                    active += 1
            eq = cluster.earthquake
            not_enough = len(cluster.assigned) < CLUSTER_MIN_SIZE
            eq_removed = eq is not None and self.ctx.earthquake_analysis.should_remove(eq, 0, time_ms)
            too_old = eq is None and active < minimum and time_ms - cluster.last_update > 2 * 60_000
            if not_enough or eq_removed or too_old:
                remove.append(cluster)
                if not_enough:
                    remove_badly.append(cluster)
            else:
                cluster.tick(time_ms)
                if cluster.level != cluster.last_level or cluster.last_last_update != cluster.last_update:
                    self.ctx.fire("cluster_level_up", cluster)
                    cluster.last_level = cluster.level
                    cluster.last_last_update = cluster.last_update
        for cluster in remove_badly:
            eq = cluster.earthquake
            if eq is not None:
                # the cluster decayed below CLUSTER_MIN_SIZE: archive the solution before the
                # quake leaves the live set, or a real detection disappears without a trace
                self.ctx.earthquake_analysis.archive_local_quake(eq, "cluster below the minimum")
                if eq in self.ctx.earthquakes:
                    self.ctx.earthquakes.remove(eq)
                self.ctx.fire("quake_remove", eq)
        for cluster in remove:
            if cluster in self.clusters:
                self.clusters.remove(cluster)

    def reset(self) -> None:
        self.clusters.clear()
