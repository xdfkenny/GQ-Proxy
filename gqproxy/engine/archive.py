"""Archive of past earthquakes (GlobalQuake's EarthquakeArchive), kept as JSON on disk."""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from .geo import get_max_pga, same_event

FILE_HEAD = '{"version": 1, "quakes": ['
# what the status says of an archived quake
BRIEF = ("uuid", "lat", "lon", "depth", "magnitude", "origin", "region", "source")


@dataclass
class ArchivedQuake:
    uuid: str
    lat: float
    lon: float
    depth: float
    magnitude: float
    origin: int
    quality: int | None                 # QualityClass ordinal (0 = S ... 4 = D), or None
    final_update: int
    region: str
    max_pga: float = 0.0
    events: list = field(default_factory=list)      # [[lat, lon, max_ratio, p_wave], ...]
    source: str = "local"                           # local | upstream | usgs


class EarthquakeArchive:
    def __init__(self, path: Path | None, ctx, max_quakes: int = 100):
        self.path = Path(path) if path else None
        self.ctx = ctx
        self.max_quakes = max_quakes
        self.quakes: list[ArchivedQuake] = []
        self.by_uuid: dict[str, ArchivedQuake] = {}
        self.lock = threading.RLock()
        self.dirty = False
        # each quake as text, made once: the whole of it for the file, the short form for the
        # status. Keyed by uuid and rebuilt from the list on every use, so nothing lingers in
        # here that is not archived any more.
        self._full: dict[str, str] = {}
        self._brief: dict[str, str] = {}
        self.load()

    # ------------------------------------------------------------------ disk
    def load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for d in data.get("quakes", []):
                q = ArchivedQuake(**{k: v for k, v in d.items() if k in ArchivedQuake.__dataclass_fields__})
                self.quakes.append(q)
                self.by_uuid[q.uuid] = q
            self.quakes.sort(key=lambda q: -q.origin)
        except (OSError, ValueError, TypeError) as e:
            self.ctx.log(f"archive could not be read, starting empty: {e!r}")
            self.quakes.clear()
            self.by_uuid.clear()

    def _texts(self, cache: dict[str, str], names, **options) -> list[str]:
        """The lock held: the quakes as JSON text, in order, each made the first time only."""
        kept: dict[str, str] = {}
        pieces: list[str] = []
        for q in self.quakes:
            piece = cache.get(q.uuid)
            if piece is None:
                piece = json.dumps({name: getattr(q, name) for name in names}, **options)
            kept[q.uuid] = piece
            pieces.append(piece)
        cache.clear()
        cache.update(kept)
        return pieces

    def save(self) -> None:
        if not self.path:
            self.dirty = False
            return
        # the whole save under the lock: the engine thread and the catalogue poller both save,
        # and two of them shared one temp file ("could not be saved: PermissionError /
        # FileNotFoundError", a few times in every long run)
        #
        # The file is written from text that is already made. Every earthquake that enters the
        # archive is saved at once, and turning two thousand of them into dictionaries again
        # for each of those was more than a second of the engine's thread at a time (the loop
        # watch caught it on 2026-12-10); in a sequence that is a save per aftershock.
        with self.lock:
            body = FILE_HEAD + ", ".join(self._texts(self._full, ArchivedQuake.__dataclass_fields__)) + "]}"
            tmp = self.path.with_suffix(".tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(body, encoding="utf-8")
                os.replace(tmp, self.path)
                self.dirty = False
            except OSError as e:
                self.ctx.log(f"archive could not be saved: {e!r}")

    def status_text(self) -> str:
        """The archived quakes as a JSON list, in the short form the status has always given.
        The status is asked for every few seconds and this is nearly all of its answer."""
        with self.lock:
            pieces = self._texts(self._brief, BRIEF, ensure_ascii=False, default=str)
        return "[" + ", ".join(pieces) + "]"

    def flush(self, _now: int) -> None:
        if self.dirty:
            self.save()

    # ---------------------------------------------------------------- memory
    def add(self, q: ArchivedQuake, save: bool = True) -> None:
        with self.lock:
            old = self.by_uuid.get(q.uuid)
            if old is not None:
                self.quakes.remove(old)
            # the same uuid may come back revised: its text is made again
            self._full.pop(q.uuid, None)
            self._brief.pop(q.uuid, None)
            self.quakes.insert(0, q)
            self.by_uuid[q.uuid] = q
            self.quakes.sort(key=lambda x: -x.origin)
            while len(self.quakes) > self.max_quakes:
                last = self.quakes.pop()
                self.by_uuid.pop(last.uuid, None)
        self.dirty = True
        if save:
            self.save()

    def prune(self, keep) -> int:
        """Drop entries for which keep(q) is False; returns how many went away."""
        with self.lock:
            drop = [q for q in self.quakes if not keep(q)]
            for q in drop:
                self.quakes.remove(q)
                self.by_uuid.pop(q.uuid, None)
        if drop:
            self.dirty = True
            self.save()
        return len(drop)

    def dedupe(self) -> int:
        """One entry per earthquake: near-duplicates (<120 s, <150 km) are dropped, keeping
        the highest-ranked source (the local solution first, then the public server's,
        then the catalogues). Runs once at startup; afterwards every writer avoids
        duplicates itself."""
        priority = ("local", "upstream", "rshake", "usgs")
        rank = {s: i for i, s in enumerate(priority)}
        with self.lock:
            ordered = sorted(self.quakes, key=lambda q: (rank.get(q.source, 9), -q.origin))
            keep: list[ArchivedQuake] = []
            for q in ordered:
                if any(same_event(q.lat, q.lon, q.origin, o.lat, o.lon, o.origin) for o in keep):
                    continue
                keep.append(q)
            drop = len(self.quakes) - len(keep)
            self.quakes = keep
            self.by_uuid = {q.uuid: q for q in keep}
        if drop:
            self.dirty = True
            self.save()
        return drop

    def archive_quake(self, earthquake, save: bool = True) -> ArchivedQuake:
        """ArchiveQuake(earthquake): what remains of an earthquake once it is too old to show live."""
        cluster = earthquake.cluster
        hyp = cluster.last_valid
        quality = hyp.quality.summary if hyp is not None and hyp.quality is not None else None
        q = ArchivedQuake(
            uuid=str(earthquake.uuid), lat=earthquake.lat, lon=earthquake.lon, depth=earthquake.depth,
            magnitude=earthquake.mag, origin=earthquake.origin, quality=quality,
            final_update=earthquake.last_update, region=earthquake.region,
            max_pga=get_max_pga(self.ctx.regions, earthquake.lat, earthquake.lon, earthquake.depth, earthquake.mag),
            source="local")
        for event in cluster.assigned.values():
            if event.valid:
                q.events.append([event.st.lat, event.st.lon, event.max_ratio, event.p_wave])
        # a catalogue or upstream entry for the same quake would draw a second circle:
        # the local solution replaces it
        with self.lock:
            for other in list(self.quakes):
                if other.source != "local" and \
                        same_event(q.lat, q.lon, q.origin, other.lat, other.lon, other.origin):
                    self.quakes.remove(other)
                    self.by_uuid.pop(other.uuid, None)
        self.add(q, save)
        self.ctx.fire("archived_add", q)
        return q
