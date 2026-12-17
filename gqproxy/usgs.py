"""Earthquake catalogues as archived quakes: the grey circles the client draws
for past earthquakes, fed from real catalogues instead of only what the local
engine and the public server have detected.

Two feeds, polled in the same cycle:

* **USGS** fdsnws-event (geojson, last max_age_hours, minmagnitude) — the
  reviewed global catalogue.
* **RaspberryShake StationView** (`https://stationview.raspberryshake.org/events/query`)
  — their aggregator of *national* agency solutions (USGS, EMSC, GNS, SGC,
  AFAD, Geoscience Australia, IPGP, ...), far more complete for small regional
  events. A POST body like ``otime>=2026,11,23,0,0,0,0 and mag>=1.5`` (CAPS-style
  UTC dates) returns ``{"seiscomp": {"events": [...], "lastUpdate": token}}``;
  the token enables incremental polls (``updated>token``).

Each event becomes an ArchivedQuake(source="usgs"|"rshake") in the engine
archive. New events are broadcast to the connected clients (the client ignores
a uuid it already has, so repeats are harmless) and everything is re-sent on
join with the rest of the archive. Events near an entry that is already stored
(another catalogue's solution of the same quake, or another agency's) are
skipped, so each earthquake draws one circle.
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid as _uuid
from datetime import datetime, timezone

import numpy as np

from .engine.archive import ArchivedQuake
from .engine.geo import get_max_pga, great_circle_distance
from .utils import now_ms

# a fixed namespace so the same catalogue event always maps to the same uuid,
# across polls, restarts and proxy reinstalls
USGS_NS = _uuid.UUID("b6a1e6a0-9dbe-4a52-9b7a-6f2f45c0f0b1")

RS_QUERY_URL = "https://stationview.raspberryshake.org/events/query"

NEAR_TIME_MS = 120_000          # same event if origins differ by less than this
NEAR_DIST_KM = 150.0            # ...and epicentres are closer than this
DEPTH_MIN, DEPTH_MAX = 0.0, 700.0


def _caps_date(ms: int) -> str:
    """The CAPS/StationView UTC date format: Y,M,d,H,M,S,ms."""
    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return f"{dt.year},{dt.month},{dt.day},{dt.hour},{dt.minute},{dt.second},{dt.microsecond // 1000}"


def _iso_to_ms(value) -> int:
    try:
        return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000)
    except (TypeError, ValueError):
        return now_ms()


class UsgsEvents:
    def __init__(self, engine, config: dict, log=None):
        self.engine = engine
        self.config = config.get("usgs", {})
        self.log = log or (lambda message: print(message, flush=True))
        self.min_magnitude = float(self.config.get("min_magnitude", 1.5))
        self.poll_seconds = float(self.config.get("poll_seconds", 120.0))
        self.max_age_hours = float(self.config.get("max_age_hours", 48.0))
        rs = self.config.get("rshake", {})
        self.rs_enabled = bool(rs.get("enabled", True))
        self.rs_min_magnitude = float(rs.get("min_magnitude", 1.5))
        self.rs_token: str | None = None       # StationView lastUpdate continuation token
        self.tasks: list[asyncio.Task] = []
        self.status_text = "idle"
        self.detail = ""
        self.known: set[str] = set()           # uuids this poller has already processed
        self.added = 0
        self.updated = 0
        self.skipped_near = 0
        self.rs_seen = 0
        self.rs_agencies: dict[str, int] = {}
        self.last_fetch = 0.0
        self.last_error = ""

    # ------------------------------------------------------------------ fetch
    def _fetch_sync(self, url: str, body: str | None = None) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "GQ-Proxy/1.0 (personal local use)"})
        if body is not None:
            request.data = body.encode("utf-8")
            request.add_header("Content-Type", "text/plain")
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.read()

    def _feed_url(self) -> str:
        start = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime((now_ms() - int(self.max_age_hours * 3600_000)) / 1000))
        query = urllib.parse.urlencode({
            "format": "geojson", "starttime": start,
            "minmagnitude": self.min_magnitude, "orderby": "time-asc"})
        return f"https://earthquake.usgs.gov/fdsnws/event/1/query?{query}"

    def _rs_body(self) -> str:
        """The StationView query: full window on the first poll, incremental after."""
        mag = f"mag>={self.rs_min_magnitude:g}"
        if self.rs_token:
            return f"{mag} and updated>{self.rs_token}"
        start = _caps_date(now_ms() - int(self.max_age_hours * 3600_000))
        return f"otime>={start} and {mag}"

    # --------------------------------------------------------------- conversion
    def _make(self, *, event_id: str, lat, lon, depth, mag, origin, final_update,
              region: str, source: str) -> ArchivedQuake | None:
        if not event_id or lat is None or lon is None or mag is None:
            return None
        try:
            lat, lon = float(lat), float(lon)
        except (TypeError, ValueError):
            return None
        try:
            mag = float(mag)
        except (TypeError, ValueError):
            return None
        depth = min(max(float(depth or 0.0), DEPTH_MIN), DEPTH_MAX)
        return ArchivedQuake(
            uuid=str(_uuid.uuid5(USGS_NS, event_id)), lat=lat, lon=lon, depth=depth,
            magnitude=mag, origin=origin, quality=4,          # QualityClass D: passes the default filter
            final_update=final_update, region=region or "",
            max_pga=get_max_pga(self.engine.regions, lat, lon, depth, mag),
            source=source)

    def _from_usgs(self, feature: dict) -> ArchivedQuake | None:
        props = feature.get("properties") or {}
        if (props.get("type") or "earthquake") != "earthquake":
            return None
        if props.get("mag") is not None and float(props["mag"]) < self.min_magnitude:
            return None
        coords = (feature.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 3:
            return None
        return self._make(
            event_id=str(feature.get("id") or ""), lat=coords[1], lon=coords[0], depth=coords[2],
            mag=props.get("mag"),
            origin=int(props["time"]) if props.get("time") is not None else now_ms(),
            final_update=int(props["updated"]) if props.get("updated") is not None else now_ms(),
            region=self.engine.regions.get_region(float(coords[1]), float(coords[0])) or (props.get("place") or ""),
            source="usgs")

    def _from_rshake(self, ev: dict) -> ArchivedQuake | None:
        event_id = str(ev.get("eventID") or "")
        if not event_id:
            return None
        return self._make(
            event_id="rs:" + event_id, lat=ev.get("lat"), lon=ev.get("lon"),
            depth=ev.get("depth"), mag=ev.get("mag"),
            origin=_iso_to_ms(ev.get("otime")), final_update=_iso_to_ms(ev.get("updated")),
            region=str(ev.get("region") or ""), source="rshake")

    # ------------------------------------------------------------------- ingest
    async def _ingest(self, events, make, chunk: int = 16) -> tuple[int, int]:
        """Returns (new, updated).

        The catalogue is walked in short stretches with a breather between them. It was one
        synchronous loop on the event loop, and at a start that loop held it for 25 s (688
        earthquakes of the RaspberryShake catalogue), during which no socket was read and the
        biggest servers dropped the proxy.

        What is already archived is compared as whole arrays. It was one Python distance per
        stored earthquake for every candidate, two thousand of them by now: 30 ms each, for
        each of those 688."""
        archive = self.engine.archive
        stored = list(archive.quakes)
        columns: tuple = ()                       # (lat, lon, origin) of ``stored``, built when needed

        def table() -> tuple:
            nonlocal columns
            if not columns:
                columns = (np.array([q.lat for q in stored]), np.array([q.lon for q in stored]),
                           np.array([q.origin for q in stored], dtype=np.int64))
            return columns

        new = updated = 0
        for index, event in enumerate(events):
            q = make(event)
            if q is not None:
                self.known.add(q.uuid)
                old = archive.by_uuid.get(q.uuid)
                if old is not None:
                    if (old.magnitude, old.origin, old.final_update) != (q.magnitude, q.origin, q.final_update):
                        archive.add(q)                  # revision; connected clients keep their copy
                        updated += 1
                elif self._near_known(q, stored, table()):
                    self.skipped_near += 1
                else:
                    archive.add(q)
                    self.engine.fire("archived_add", q)  # broadcast to connected clients
                    new += 1
                    stored.append(q)
                    columns = ()
            if index % chunk == chunk - 1:
                await asyncio.sleep(0)                  # the sources are read meanwhile
        return new, updated

    @staticmethod
    def _near_known(q: ArchivedQuake, stored: list, columns: tuple) -> bool:
        """Another stored entry already represents this earthquake (any catalogue)."""
        if not stored:
            return False
        lat, lon, origin = columns
        near = ((np.abs(origin - q.origin) <= NEAR_TIME_MS)
                & (great_circle_distance(lat, lon, q.lat, q.lon) <= NEAR_DIST_KM))
        for i in np.flatnonzero(near):
            if stored[i].uuid != q.uuid:
                return True
        return False

    def _prune(self) -> int:
        cutoff = now_ms() - int(self.max_age_hours * 3600_000)
        return self.engine.archive.prune(
            lambda q: not (q.source in ("usgs", "rshake", "upstream", "eas") and q.origin < cutoff))

    # ------------------------------------------------------------------- cycles
    async def _cycle_usgs(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            body = await loop.run_in_executor(None, self._fetch_sync, self._feed_url())
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.log(f"[usgs] fetch failed: {type(e).__name__}: {e}")
            self.last_error = f"usgs: {e}"
            return
        self.last_fetch = time.time()
        self.last_error = ""
        new, updated = await self._ingest(json.loads(body.decode("utf-8")).get("features") or [],
                                          self._from_usgs)
        self.added += new
        self.updated += updated

    async def _cycle_rshake(self) -> None:
        if not self.rs_enabled:
            return
        loop = asyncio.get_running_loop()
        body_text = self._rs_body()
        try:
            body = await loop.run_in_executor(None, self._fetch_sync, RS_QUERY_URL, body_text)
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.rs_token = None                        # the token may have gone stale
            self.log(f"[rshake] fetch failed: {type(e).__name__}: {e}")
            self.last_error = f"rshake: {e}"
            return
        self.last_fetch = time.time()
        self.last_error = ""
        sc = (json.loads(body.decode("utf-8")).get("seiscomp") or {})
        token = sc.get("lastUpdate")
        if token:
            self.rs_token = str(token)
        events = sc.get("events") or []
        self.rs_seen = len(events)
        new, updated = await self._ingest(events, self._from_rshake)
        self.added += new
        self.updated += updated
        for e in events:
            agency = str(e.get("agency") or "?")
            self.rs_agencies[agency] = self.rs_agencies.get(agency, 0) + 1
        pruned = self._prune()
        if new or updated or pruned:
            self.log(f"[usgs] {new} new, {updated} revised, {pruned} expired archived quakes")

    async def _run(self) -> None:
        await asyncio.sleep(2.0)                        # let the upstream link settle first
        first = True
        while True:
            try:
                await self._cycle_usgs()
                await self._cycle_rshake()
                if first:                               # clean leftovers of older versions
                    first = False
                    dropped = self.engine.archive.dedupe()
                    if dropped:
                        self.log(f"[usgs] startup dedupe removed {dropped} duplicate archived quakes")
            except asyncio.CancelledError:
                raise
            except Exception as e:                     # noqa: BLE001 - the poller must survive anything
                self.status_text = "feed error"
                self.detail = f"{type(e).__name__}: {e}"
                self.log(f"[usgs] feed error: {type(e).__name__}: {e}")
            self.status_text = "running"
            self.detail = f"{len(self.known)} events seen"
            await asyncio.sleep(self.poll_seconds)

    # --------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        if self.config.get("enabled", True):
            self.tasks = [asyncio.create_task(self._run(), name="usgs")]

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()

    def status(self) -> dict:
        agencies = sorted(self.rs_agencies.items(), key=lambda kv: -kv[1])
        return {"name": "Catalogues (USGS + StationView)", "status": self.status_text,
                "detail": self.detail[:160], "min_magnitude": self.min_magnitude,
                "added": self.added, "revised": self.updated,
                "skipped_near_known": self.skipped_near,
                "rshake": {"enabled": self.rs_enabled, "min_magnitude": self.rs_min_magnitude,
                           "last_batch": self.rs_seen, "agencies": dict(agencies[:12]),
                           "incremental": self.rs_token is not None},
                "last_fetch_s_ago": round(time.time() - self.last_fetch) if self.last_fetch else None,
                "error": self.last_error[:120]}
