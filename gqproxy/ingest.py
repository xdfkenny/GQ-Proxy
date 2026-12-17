"""Ingest: the live stations of every data source, selected and fed to the detection engine.

Sources are SeedLink servers (gqproxy.seedlink) and RaspberryShake's CAPS service (gqproxy.caps).
At start-up every source is asked for its stream list (INFO STREAMS / info streams), the station
metadata of what is live is fetched where missing (gqproxy.inventory), one channel per station is
chosen with GlobalQuake's rules, and every source is then read continuously. A station served by
several sources is taken from one of them (the first in the configuration).

Everything here runs on the asyncio loop; the engine only ever receives Engine.submit() calls and
runs in its own thread. The last few records of every station are kept so a client that opens a
station monitor gets some history at once.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .caps import CapsClient, now_ms
from .engine.detector import native_engine
from .fastmseed import decode_samples
from .inventory import LIVE_WINDOW_MS, Channel, Inventory, Stream, is_supported, parse_info_streams
from .mseed import parse_record
from .seedlink import SeedLinkClient, SeedLinkError
from .ws import WebSocketError

def _rescan_in(seconds: float) -> float:
    """When a source looks for new stations again: anywhere within RESCAN_JITTER of its wait."""
    return seconds * random.uniform(*RESCAN_JITTER)


DISCOVERY_CONCURRENCY = 8
RESCAN_SECONDS = 900                   # reconnect and look for stations that appeared
RESCAN_MAX_SECONDS = 4 * 3600          # ...less and less often while nothing new turns up
# The metadata (where the stations of a network are) is fetched before the first selection and
# at every later look at the sources: one network after another, each service asked with a
# timeout of three minutes. On 2026-12-11 one service that did not answer kept the start
# waiting for ten minutes, with no station analysed meanwhile. It is waited for this long;
# then the proxy goes on with what is cached and the rest is added while it arrives.
METADATA_BUDGET_S = 20.0
RESCAN_JITTER = (0.5, 1.5)             # ...spread over half again to one and a half times the wait: sources
                                       # that connected together would all open a new connection in the same
                                       # second, every fifteen minutes, and the biggest servers dropped the
                                       # proxy while it was busy with that wave
BACKOFF_START, BACKOFF_MAX = 5.0, 60.0
STABLE_CONNECTION_S = 120.0              # only a connection that lasted this long starts the back-off over.
                                        # One that the far end closes at once keeps the wait growing, instead
                                        # of a reopening (and its 2,800 subscribed streams) every few seconds
CONNECT_BACKOFF_MAX = 600.0              # ...but one that does not even answer is tried again after ten minutes
                                        # at most: twelve dead servers were asked three times each, every minute,
                                        # for a whole day
FAILOVER_GRACE_S = 180.0                # a source must be down this long before others take its stations
GIVE_BACK_AFTER_S = 600.0              # ...and be back for this long before the others give them back: a source
                                      # that comes and goes would otherwise have them reconnect at every change
BOOT_GRACE_S = 300.0                   # at start-up a source still connecting is not "down" before this
FAILOVER_STUCK_S = 900.0               # ...unless nothing has worked for this long, whatever it is doing
SELECTING_AFTER_S = 10.0               # a connection open at least this long is a selection in progress, not a failed try
# a big server can stay connected and deliver almost nothing (IRIS does): its health is judged
# against how much it delivered at its best in this run, never against what it should deliver
HEALTH_CHECK_S = 120.0
HEALTH_MIN_STATIONS = 50               # ...of big sources that take blocks, where a new connection is cheap
HEALTH_FRACTION = 0.25                 # below a quarter of its best for one check: a new connection
HEALTH_QUIET_S = 600.0                 # ...at most this often
FRESH_WINDOW_MS = 90_000               # a station is current with a record in this time
FEEDER_TAKEOVER_MS = 30_000            # a second source takes a station over after this much silence
# a server that answers a selection with OK but then sends one station out of many is of the kind
# that has to confirm each station with its own DATA (gqproxy.seedlink); it is found by watching
# the first records of a connection
VERIFY_SECONDS = 90.0
VERIFY_MIN_STATIONS = 5                # too few selected and one station may be all there is
VERIFY_MAX_STATIONS = 400              # the big servers are all of the other kind (see seedlink.py)
VERIFY_MIN_RECORDS = 3                 # slow channels send a record every few minutes: no verdict then
REFRESH_RETRY_S = 60.0                 # a replacement connection that could not be made: tried again then
CAPS_IDLE_SECONDS = 60.0               # RaspberryShake's service: this long without a record means the connection died
STEP_FOR_S = 6 * 3600.0                # how long a server that timed out on command blocks is taken one command at a time


@dataclass
class SourceState:
    name: str
    kind: str                            # seedlink | caps
    host: str
    status: str = "idle"                 # idle / connecting / running / reconnecting / empty
    detail: str = ""
    streams: int = 0                     # channels selected
    refused: int = 0                     # channels the server would not give
    records: int = 0
    bytes: int = 0
    last_record_ms: int = 0
    connects: int = 0
    errors: int = 0
    rate: float = 0.0                    # records per second
    dropped: dict = field(default_factory=dict)
    _stamp: float = field(default=0.0, repr=False)
    _count: int = field(default=0, repr=False)
    # set by the fail-over coordinator: reconnect as soon as possible to change the selection.
    # A counter, not a flag: the reader notes it before selecting and compares afterwards,
    # so a request that arrives in the middle of a selection is never lost or served twice.
    reselects: int = field(default=0, repr=False)
    running_since: float = field(default=0.0, repr=False)    # monotonic, since it last started running
    down_since: float = field(default=0.0, repr=False)       # monotonic, when its current outage began (0: none)
    opened_at: float = field(default=0.0, repr=False)        # monotonic, when its connection was opened (0: none)
    rescan_after: float = field(default=RESCAN_SECONDS, repr=False)   # how long before looking for new stations
    # how its commands are taken: in blocks, or one at a time (see gqproxy.seedlink)
    block_failures: int = field(default=0, repr=False)      # blocks that timed out in a row
    classic: bool = field(default=False, repr=False)        # answers one command at a time: learned, kept between runs
    step_until: float = field(default=0.0, repr=False)      # wall clock until when it is selected that way
    best_fresh: int = field(default=0, repr=False)          # the most stations it had current in this run
    last_refresh: float = field(default=0.0, repr=False)    # monotonic, when its connection was last replaced
    wake: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def request_reselect(self) -> None:
        self.reselects += 1
        self.wake.set()

    def count(self, record: bytes) -> None:
        self.records += 1
        self.bytes += len(record)
        self._count += 1
        now = time.monotonic()
        if now - self._stamp >= 5.0:
            self.rate = self._count / max(now - self._stamp, 1e-6)
            self._stamp, self._count = now, 0

    def snapshot(self) -> dict:
        # a stale rate is worse than none: a connection that died silently showed 600 records/s for hours
        fresh = time.monotonic() - self._stamp < 10.0
        return {"name": self.name, "kind": self.kind, "host": self.host, "status": self.status,
                "detail": self.detail, "streams": self.streams, "refused": self.refused,
                "records": self.records, "bytes": self.bytes, "rate": round(self.rate, 1) if fresh else 0.0,
                "last_record_ms": self.last_record_ms, "connects": self.connects, "errors": self.errors,
                "dropped": dict(self.dropped)}


class MonitorCache:
    """The last records of every analysed station, for clients that open a station monitor."""

    def __init__(self, depth: int = 12):
        self.depth = max(1, int(depth))
        self.data: dict = defaultdict(lambda: deque(maxlen=self.depth))
        self.watchers: dict = defaultdict(list)       # (net, sta) -> [callables (record bytes)]
        self.watching = 0

    def add(self, key: tuple, start_ms: int, record: bytes) -> None:
        if record is None:
            return
        if key in self.watchers:
            for notify in list(self.watchers[key]):
                notify(record)
        if self.depth > 0 and key not in self.watchers:
            self.data[key].append((start_ms, record))

    def history(self, key: tuple) -> list:
        return list(self.data.get(key, ()))

    def watch(self, key: tuple, notify) -> None:
        self.watchers[key].append(notify)
        self.watching += 1
        self.data.pop(key, None)

    def unwatch(self, key: tuple, notify) -> None:
        watchers = self.watchers.get(key)
        if watchers and notify in watchers:
            watchers.remove(notify)
            self.watching -= 1
            if not watchers:
                del self.watchers[key]


class Ingestor:
    def __init__(self, engine, inventory: Inventory, config: dict, log=None):
        self.engine = engine
        self.inventory = inventory
        self.cfg = config
        self.log = log or (lambda message: print(message, flush=True))
        self.registry: dict = {}                 # (net, sta) -> the engine's Station (one channel per station)
        self.channel: dict = {}                  # (net, sta) -> the Channel analysed
        self.assignment: dict = defaultdict(list)    # source name -> [(net, sta, loc, cha)] to select there
        self.served_by: dict = {}                # (net, sta) -> source name
        self.sources: dict[str, SourceState] = {}
        self.monitors = MonitorCache(config.get("monitors", {}).get("records_per_station", 12))
        self.dropped: Counter = Counter()          # global reasons (kept for the status view)
        self.accepted = 0
        self.tasks: list = []
        self.running = False
        self.started_ms = 0
        self.priority: dict = {}
        self.lock = asyncio.Lock()               # station registration (one source at a time)
        self.skipped: dict = {}
        # fail-over between sources
        self.serves: dict = defaultdict(set)     # source -> the channel keys it listed on its last INFO STREAMS
        self.taken_over: dict = defaultdict(set)  # source -> channel keys it holds for a source that is down
        self.stranded: set = set()               # channel keys whose source is down and nobody was asked yet
        self.covered: set = set()                # down sources whose stations were already handed around
        # only one source feeds a station at a time
        self.feeder: dict = {}                   # (net, sta) -> the source whose records are analysed
        self.feeder_seen_ms: dict = {}
        # what was learned about how each server takes its commands (data/seedlink_modes.json)
        self.modes_file = Path(config.get("_root", ".")) / "data" / "seedlink_modes.json"
        self.started_mono = time.monotonic()

    # ------------------------------------------------------------------ set-up
    async def _bounded(self, work, what: str):
        """Wait for ``work`` (a coroutine that asks the metadata services) at most
        METADATA_BUDGET_S. Returns its result, or None when it is still running: what is cached
        is enough to go on, the stations that get their metadata later are taken at the next
        look, and the fetch itself goes on in the background."""
        task = asyncio.ensure_future(work)
        done, _pending = await asyncio.wait({task}, timeout=METADATA_BUDGET_S)
        if not done:
            self.log(f"[ingest] {what} is still being fetched after {METADATA_BUDGET_S:.0f} s: "
                     "going on with what is cached")
        return task.result() if done else None

    async def start(self) -> None:
        self.started_ms = now_ms()
        self.running = True
        seedlinks = [s for s in self.cfg.get("seedlink", []) if s.get("enabled", True)]
        for order, source in enumerate(seedlinks):
            self.priority[source["name"]] = (float(source.get("priority", 0)), order)
            self.sources[source["name"]] = SourceState(source["name"], "seedlink", f"{source['host']}:{source['port']}")
        shake = dict(self.cfg.get("raspberryshake", {}))
        if shake.get("enabled", True):
            self.priority.setdefault("RaspberryShake", (float(shake.get("priority", -10)), len(seedlinks)))
            self.sources["RaspberryShake"] = SourceState("RaspberryShake", "caps", shake.get("url", ""))
        learned = self.load_modes()
        if learned:
            self.log(f"[ingest] {learned} servers are known to answer one command at a time")

        # 1. what every source serves
        limit = asyncio.Semaphore(DISCOVERY_CONCURRENCY)

        async def discover(source: dict) -> list[Stream]:
            async with limit:
                state = self.sources[source["name"]]
                client = SeedLinkClient(source["host"], source["port"], source.get("timeout", 90))
                try:
                    await client.connect()
                    streams = parse_info_streams(await client.info("STREAMS"))
                    for stream in streams:
                        stream.source = source["name"]
                    return streams
                finally:
                    await client.close()

        async def guarded(source: dict) -> list[Stream]:
            try:
                return await discover(source)
            except (SeedLinkError, OSError, asyncio.TimeoutError) as e:
                state = self.sources[source["name"]]
                state.status, state.detail = "reconnecting", str(e)[:200]
                return []

        found = await asyncio.gather(*(guarded(source) for source in seedlinks))
        streams = [stream for group in found for stream in group]
        if "RaspberryShake" in self.sources:
            try:
                streams.extend(await self._shake_streams())
            except (WebSocketError, OSError, asyncio.TimeoutError) as e:
                self.sources["RaspberryShake"].status = "reconnecting"
                self.sources["RaspberryShake"].detail = str(e)[:200]
        self.log(f"[ingest] {len(streams)} streams announced by {len(self.sources)} sources")
        for stream in streams:
            self.serves[stream.source].add(stream.key)

        # 2. the metadata of what is live
        now = now_ms()
        live = [s for s in streams if is_supported(s.cha) and not (s.end_ms and now - s.end_ms > LIVE_WINDOW_MS)]
        await self._bounded(self.inventory.ensure({s.net for s in live}), "the metadata of the live networks")
        self.inventory.save()
        for line in self.inventory.log:
            self.log("[ingest] " + line)
        self.inventory.log.clear()

        # 3. one channel per station, from one source
        chosen, serving, self.skipped = self.inventory.select(streams)
        for key, channel in sorted(chosen.items()):
            best = min(serving[key], key=lambda s: (self.priority.get(s.source, (1e9, 0)), s.end_ms == 0))
            self._register(channel, best.source)
        for name, state in self.sources.items():
            state.streams = len(self.assignment.get(name, ()))
        counts = Counter(self.served_by.values())
        self.log(f"[ingest] {len(self.registry)} stations to analyse " +
                 ", ".join(f"{name} {count}" for name, count in counts.most_common()) +
                 (f"; skipped {self.skipped}" if self.skipped else ""))
        self._log_unmatched(streams, now)

        # 4. read them, and meanwhile look in the other metadata services for the stations the
        #    first one did not know (a network downloaded from IRIS is often a fraction of it)
        for source in seedlinks:
            self.tasks.append(asyncio.create_task(self._run_seedlink(source), name=f"seedlink:{source['name']}"))
        if "RaspberryShake" in self.sources:
            self.tasks.append(asyncio.create_task(self._run_caps(shake), name="caps:RaspberryShake"))
        self.tasks.append(asyncio.create_task(self._coordinate(), name="ingest:failover"))
        self.tasks.append(asyncio.create_task(self._recover(streams), name="ingest:metadata"))

    async def _recover(self, streams: list[Stream]) -> None:
        """The metadata of the live stations that have none, asked to the other services while the
        sources are already being read (see Inventory.complete); what it recovers is asked from
        its servers at once, with no gap in what they are sending (the reader opens the new
        connection before dropping the old one)."""
        try:
            for _round in range(8):                       # one more service per network and round
                left = [stream for stream in streams
                        if is_supported(stream.cha) and self.inventory.match(stream) is None]
                if not left or not await self._bounded(self.inventory.complete(left),
                                                       "the second opinions of the metadata"):
                    break
            self.inventory.save()
            for line in self.inventory.log:
                self.log("[ingest] " + line)
            self.inventory.log.clear()
            by_source: dict = defaultdict(list)
            for stream in streams:
                by_source[stream.source].append(stream)
            for source, group in by_source.items():
                if source in self.sources and await self._adopt(source, group):
                    self.sources[source].request_reselect()
            self._log_unmatched(streams, now_ms())
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001  (the sources are running: this only adds stations)
            self.log(f"[ingest] looking for more metadata failed: {e!r}")

    def _log_unmatched(self, streams: list[Stream], now: int) -> None:
        """Where the live stations that could not be analysed come from, by source and network:
        the list to work from when looking for stations to recover."""
        reason = Counter()
        for stream in streams:
            if not is_supported(stream.cha) or (stream.end_ms and now - stream.end_ms > LIVE_WINDOW_MS):
                continue
            if self.inventory.match(stream) is None:
                reason[(stream.source, stream.net)] += 1
        if not reason:
            return
        self.log("[ingest] live stations without metadata: " +
                 ", ".join(f"{source}:{net} {n}" for (source, net), n in reason.most_common(24)))

    async def stop(self) -> None:
        self.running = False
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()

    def _register(self, channel: Channel, source: str) -> bool:
        station_key = (channel.net, channel.sta)
        if station_key in self.registry:
            return False
        # distance filter: the GlobalQuake client analyses every station it is
        # served (its own detector runs client-side), and a weak laptop cannot
        # chew the whole planet - so only stations near home are analysed.
        # Global M5+ events still arrive through the upstream/archive relays.
        a = self.cfg.get("analysis") or {}
        max_km = float(a.get("max_km") or 0)
        if max_km > 0:
            from .engine.geo import great_circle_distance as _gcd
            d_km = _gcd(float(a.get("home_lat", 10.48304)), float(a.get("home_lon", -66.88477)),
                        channel.lat, channel.lon)
            if d_km > max_km:
                return False
        station = self.engine.add_station(channel.net, channel.sta, channel.cha, channel.loc, channel.lat,
                                          channel.lon, channel.alt, channel.sensitivity, channel.input_type, source)
        self.registry[station_key] = station
        self.channel[station_key] = channel
        self.served_by[station_key] = source
        self.assignment[source].append(channel.key)
        return True

    async def _adopt(self, source: str, streams: list[Stream]) -> int:
        """Register stations this source serves that are not analysed yet (first seen later)."""
        now = now_ms()
        fresh = [s for s in streams if (s.net, s.sta) not in self.registry and is_supported(s.cha)
                 and not (s.end_ms and now - s.end_ms > LIVE_WINDOW_MS)]
        if not fresh:
            return 0
        async with self.lock:
            fresh = [s for s in fresh if (s.net, s.sta) not in self.registry]
            if not fresh:
                return 0
            await self._bounded(self.inventory.ensure({s.net for s in fresh}), "the metadata of the new stations")
            left = [stream for stream in fresh if self.inventory.match(stream) is None]
            if left:
                # one more service per network: the rest at the next look
                await self._bounded(self.inventory.complete(left), "the second opinions of the metadata")
            chosen, serving, _ = self.inventory.select(fresh)
            added = 0
            for key, channel in sorted(chosen.items()):
                stream = serving[key][0]
                stream.source = source
                if self._register(channel, source):
                    added += 1
            if added:
                self.inventory.save()
                self.sources[source].streams = len(self.assignment.get(source, ()))
                self.log(f"[ingest] {source}: {added} new stations")
            return added

    async def _shake_streams(self) -> list[Stream]:
        shake = self.cfg.get("raspberryshake", {})
        client = CapsClient(shake.get("url"), shake.get("user"), shake.get("password"))
        try:
            await client.connect()
            listing = await client.streams()
        finally:
            await client.close()
        return self._shake_listing(listing)

    @staticmethod
    def _shake_listing(listing: dict) -> list[Stream]:
        now = now_ms()
        out = []
        for name, (_start, end) in listing.items():
            parts = name.split(".")
            if len(parts) != 4 or not parts[0]:
                continue
            out.append(Stream(parts[0].upper(), parts[1].upper(), parts[2], parts[3].upper(), int(end),
                               "RaspberryShake"))
        return out

    # ------------------------------------------------------------------- loops
    async def _open(self, source: dict, pipelined: bool) -> dict:
        """Connect to a SeedLink server and select what this source takes from it now.

        Returns the session: the client with its selection made but not started, what was
        selected, and what the reader needs to know about it. Raises SeedLinkError when the
        server cannot be reached or does not answer. The selection may be behind a change the
        coordinator asked for while it was being made (minutes, command by command): it is kept,
        and the reader makes another connection at once rather than throw the work away."""
        name = source["name"]
        state = self.sources[name]
        client = SeedLinkClient(source["host"], source["port"], source.get("timeout", 90))
        try:
            server, organization = await client.connect()
            state.detail = f"{server} ({organization})"
            state.connects += 1
            state.opened_at = time.monotonic()
            seen = state.reselects                      # what the selection has to take into account
            streams = parse_info_streams(await client.info("STREAMS"))
            self.serves[name] = {s.key for s in streams}
            added = await self._adopt(name, streams)
            wanted = self._selection(name, streams)
            refused, last = [], None
            if wanted:
                last = None                             # the last station the server accepted: the one a
                try:                                    # server that keeps only the last selection would send
                    refused = await client.select(wanted, pipelined=pipelined)
                except SeedLinkError as e:
                    if str(e) != "pipelining not supported":
                        raise
                    self.blocks_failed(name)             # one command at a time from now on
                    raise
                if pipelined:
                    self.blocks_worked(name)
                bad = {(net, sta) for net, sta, _loc, _cha, _reply in refused}
                last = next(((net, sta) for net, sta, _loc, _cha in reversed(wanted) if (net, sta) not in bad), None)
            return {"client": client, "wanted": wanted, "refused": refused, "last": last, "added": added,
                    "seen": seen, "pipelined": pipelined}
        except BaseException:
            await client.close()
            raise

    async def _refresh(self, source: dict, pipelined: bool) -> dict | None:
        """A replacement connection for a source whose stream is still running, made and selected
        while the old one keeps delivering: looking for new stations, a change of selection or a
        change in the way of selecting costs no gap.

        None when it could not be made: the old connection simply goes on. A server that cannot
        be reached this minute is no reason to drop the connection it already gave (IRIS answers
        one connection attempt in three)."""
        name = source["name"]
        try:
            fresh = await self._open(source, pipelined)
            if not fresh["wanted"]:
                await fresh["client"].close()
                self.log(f"[ingest] {name}: nothing left to read on a new connection; keeping the current one")
                return None
            await fresh["client"].start(confirmed=not fresh["pipelined"])
            return fresh
        except asyncio.CancelledError:
            raise
        except (SeedLinkError, OSError, asyncio.TimeoutError) as e:
            self.log(f"[ingest] {name}: no new connection for now ({e}); keeping the one it has")
            return None

    async def _run_seedlink(self, source: dict) -> None:
        name = source["name"]
        state = self.sources[name]
        delay = BACKOFF_START
        while self.running:
            session = None
            unreachable = False
            opened = 0.0
            try:
                state.status = "connecting"
                session = await self._open(source, self.use_pipelined(name))
                if not session["wanted"]:
                    state.status = "empty"
                    state.detail = "no analysable station on this server"
                    state.down_since = 0.0               # connected: not an outage, there is just nothing to read
                    self.log(f"[ingest] {name}: nothing to read on this server")
                    state.rescan_after = min(state.rescan_after * 2, RESCAN_MAX_SECONDS)
                    state.wake.clear()
                    try:
                        await asyncio.wait_for(state.wake.wait(), state.rescan_after)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await session["client"].start(confirmed=not session["pipelined"])
                    state.streams = len(session["wanted"])
                    state.refused = len(session["refused"])
                    state.status = "running"
                    state.down_since = 0.0               # the outage, if there was one, is over
                    opened = time.monotonic()
                    await self._read(source, session)     # only returns when the stream is over
            except asyncio.CancelledError:
                raise
            except (SeedLinkError, OSError, asyncio.TimeoutError) as e:
                state.errors += 1
                state.status = "reconnecting"
                state.detail = str(e)[:200]
                state.opened_at = 0.0
                if not state.down_since:                 # dated from the first failure of this outage
                    state.down_since = time.monotonic()
                if opened and time.monotonic() - opened >= STABLE_CONNECTION_S:
                    delay = BACKOFF_START                 # a working connection: start the back-off over
                self.log(f"[ingest] {name}: {e}")
                unreachable = str(e).startswith("cannot connect")
            finally:
                if session is not None:                 # the connection the reader ended on
                    await session["client"].close()
            if not self.running:
                break
            await asyncio.sleep(delay)
            delay = min(delay * 2, CONNECT_BACKOFF_MAX if unreachable else BACKOFF_MAX)

    def _selection(self, name: str, streams: list[Stream]) -> list[tuple]:
        """The channels to select on a server: its own stations, plus the stations of a source
        that is down when this server carries exactly the same channel, so one server's
        outage does not silence them. The extra ones are remembered to hand them back."""
        own = list(self.assignment.get(name, ()))
        extra = []
        stranded = self.stranded.difference(own)
        if stranded:
            now = now_ms()
            for stream in streams:
                if stream.key in stranded:
                    stranded.discard(stream.key)
                    if is_supported(stream.cha) and not (stream.end_ms and now - stream.end_ms > LIVE_WINDOW_MS):
                        extra.append(stream.key)
        self.taken_over[name] = set(extra)
        return own + extra

    async def _coordinate(self) -> None:
        while self.running:
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                raise
            if not self.running:
                break
            self.failover_step(time.monotonic())

    def failover_step(self, now: float) -> list[str]:
        """Hand the stations of a source that is down to the servers that carry them too.

        A station served by several servers is taken from one of them. When that one has
        been failing for ``FAILOVER_GRACE_S``, every other server that listed the same
        channel is asked to reconnect and select it, and to give it back once the first one
        is running again. Records are attributed to a single source per station
        (``on_record``), so a station selected in two places is still analysed once.

        Returns the sources that were asked to change their selection, to take stations
        over or to give them back.
        """
        asked: list[str] = []
        ask: set = set()
        for name, state in self.sources.items():
            if state.status in ("running", "empty"):
                if not state.running_since:
                    state.running_since = now
                if name in self.covered and now - state.running_since >= GIVE_BACK_AFTER_S:
                    self.covered.discard(name)               # back in service, and for good: its stations return to it
                    self.stranded.difference_update(self.assignment.get(name, ()))
                    for holder, keys in self.taken_over.items():
                        if keys.intersection(self.assignment.get(name, ())):
                            ask.add(holder)
                continue
            state.running_since = 0.0
        for name, state in self.sources.items():
            if not state.down_since or name in self.covered:
                continue
            if not (state.connects or now - self.started_mono >= BOOT_GRACE_S):
                continue                               # yet to connect for the first time: no outage yet
            outage = now - state.down_since
            # a connection open for a while is a selection in progress (command by command it takes
            # minutes): that is work, not failure. Anything else not running is failing, and the
            # attempts in between do not start the outage over.
            selecting = (state.status == "connecting" and state.opened_at
                         and now - state.opened_at >= SELECTING_AFTER_S)
            if outage < FAILOVER_GRACE_S or (selecting and outage < FAILOVER_STUCK_S):
                continue
            self.covered.add(name)
            keys = set(self.assignment.get(name, ()))
            holders = [other for other in self.sources
                       if other != name and other != "RaspberryShake" and self.serves[other] & keys]
            if not holders:
                continue
            self.stranded.update(keys)
            ask.update(holders)
            self.log(f"[ingest] {name} is down: {len(keys)} stations offered to " + ", ".join(holders))
        for holder in ask:                                 # each holder once, however many sources it covers
            self.sources[holder].request_reselect()
            asked.append(holder)
        return asked

    async def _read(self, source: dict, session: dict) -> None:
        """Keep a source streaming for as long as its server lets it.

        Raises when the stream ends by itself. Everything else (looking for new stations, a
        change of selection asked by the coordinator, a change in the way of selecting) is done
        by opening the new connection first and only then dropping the old one, so the stations
        never wait for it.

        On a connection selected in blocks, the first ``VERIFY_SECONDS`` also tell whether the
        server took the selection: when of many stations it sends only the last one it accepted,
        it keeps just the last station it was asked for, and the source is switched to the
        command-by-command selection (``blocks_failed``).
        """
        name = source["name"]
        state = self.sources[name]
        client = session["client"]
        seen, pipelined, last = session["seen"], session["pipelined"], session["last"]
        stations: set | None = set() if (pipelined and VERIFY_MIN_STATIONS <= len(session["wanted"])
                                         <= VERIFY_MAX_STATIONS) else None
        check_at = time.monotonic() + VERIFY_SECONDS if stations is not None else None
        health_at = self._health_in(pipelined, session["wanted"])
        base_records = state.records
        deadline = time.monotonic() + _rescan_in(state.rescan_after)
        pump = asyncio.ensure_future(self._pump(name, client, stations))
        waker = asyncio.ensure_future(state.wake.wait())
        refresh: asyncio.Task | None = None
        reselecting = False
        retry_at = 0.0                               # when a new connection may be tried again after one failed
        try:
            while True:
                now = time.monotonic()
                if refresh is None and now >= retry_at and (state.reselects != seen or now >= deadline):
                    reselecting = state.reselects != seen
                    refresh = asyncio.ensure_future(self._refresh(source, self.use_pipelined(name)))
                waiting = {pump, waker} if refresh is None else {pump, waker, refresh}
                until = deadline if check_at is None else min(deadline, check_at)
                if health_at is not None:
                    until = min(until, health_at)
                if retry_at:
                    until = min(until, retry_at)
                await asyncio.wait(waiting, timeout=max(0.0, until - time.monotonic()),
                                   return_when=asyncio.FIRST_COMPLETED)
                if pump.done():
                    pump.result()                        # re-raises the error that ended the stream
                    raise SeedLinkError(f"{client.host}: the data stream ended")
                if waker.done():                         # only the wake-up: what counts is the counter
                    waker.cancel()
                    state.wake.clear()
                    waker = asyncio.ensure_future(state.wake.wait())
                if refresh is not None and refresh.done():
                    task, refresh = refresh, None
                    if task.cancelled():
                        continue
                    fresh = task.result()
                    if fresh is None:                    # could not be made: the old connection goes on
                        deadline = time.monotonic() + REFRESH_RETRY_S
                        retry_at = deadline
                        continue
                    old_pump = pump
                    waker.cancel()
                    await client.close()                 # closing the socket ends the old pump with an error of its own
                    await asyncio.wait({old_pump}, timeout=5.0)
                    if old_pump.done() and not old_pump.cancelled():
                        old_pump.exception()
                    session.update(fresh)                # the caller closes the connection the reader ends on
                    client, seen, pipelined, last = fresh["client"], fresh["seen"], fresh["pipelined"], fresh["last"]
                    state.streams = len(fresh["wanted"])
                    state.refused = len(fresh["refused"])
                    state.rescan_after = (RESCAN_SECONDS if fresh["added"]
                                          else min(state.rescan_after * 2, RESCAN_MAX_SECONDS))
                    deadline = time.monotonic() + _rescan_in(state.rescan_after)
                    stations = set() if (pipelined and VERIFY_MIN_STATIONS <= len(fresh["wanted"])
                                         <= VERIFY_MAX_STATIONS) else None
                    check_at = time.monotonic() + VERIFY_SECONDS if stations is not None else None
                    health_at = self._health_in(pipelined, fresh["wanted"])
                    state.last_refresh = time.monotonic()
                    base_records = state.records
                    retry_at = 0.0
                    state.wake.clear()
                    pump = asyncio.ensure_future(self._pump(name, client, stations))
                    waker = asyncio.ensure_future(state.wake.wait())
                    self.log(f"[ingest] {name}: {'changing the selection' if reselecting else 'rescanning the station list'}"
                             + (f"; {fresh['added']} new stations" if fresh["added"] else ""))
                    reselecting = False
                now = time.monotonic()
                if check_at is not None and now >= check_at:
                    check_at = None                      # one verdict per connection
                    if (last is not None and stations == {last}
                            and state.records - base_records >= VERIFY_MIN_RECORDS):
                        state.block_failures = 2
                        self.blocks_failed(name)
                        deadline = now                   # a new connection, selected command by command
                        self.log(f"[ingest] {name}: it sends only {last[0]}.{last[1]} of {len(session['wanted'])} "
                                 "selected stations: selecting again, one command at a time")
                if health_at is not None and now >= health_at:
                    health_at = now + HEALTH_CHECK_S
                    fresh = self._fresh_stations(name)
                    state.best_fresh = max(state.best_fresh, fresh)
                    if (fresh < HEALTH_FRACTION * state.best_fresh and refresh is None
                            and now - state.last_refresh >= HEALTH_QUIET_S):
                        # connected, and almost nothing current: a new connection, made while this
                        # one goes on (retry_at still gates how soon after a failed try)
                        deadline = now
                        if now >= retry_at:
                            self.log(f"[ingest] {name}: only {fresh} of its {state.best_fresh} usual stations "
                                     "are current; making a new connection")

        finally:
            waker.cancel()
            if refresh is not None:
                refresh.cancel()
                await asyncio.wait({refresh}, timeout=5.0)
            await client.close()                       # closing the socket ends a running pump with an error of its own
            if not pump.done():
                await asyncio.wait({pump}, timeout=5.0)
            if pump.done() and not pump.cancelled():
                pump.exception()

    def _health_in(self, pipelined: bool, wanted: list) -> float | None:
        """When to judge a session's health next (None: never for this one)."""
        return (time.monotonic() + HEALTH_CHECK_S
                if pipelined and len(wanted) >= HEALTH_MIN_STATIONS else None)

    def _fresh_stations(self, name: str) -> int:
        """How many of a source's stations got a record in the last ``FRESH_WINDOW_MS``. A look
        into the engine's arrays from this thread: a count for a judgement, not a lock."""
        now = now_ms()
        count = 0
        for key in self.assignment.get(name, ()):
            station = self.registry.get(key[:2])
            bank = station.bank if station is not None else None
            if bank is not None and station.row >= 0:
                last = int(bank.last_record[station.row])
                if last and now - last <= FRESH_WINDOW_MS:
                    count += 1
        return count

    # ------------------------------------------------- how a server takes commands
    def use_pipelined(self, name: str) -> bool:
        """Whether to send this server's commands in blocks now. One that timed out on blocks
        twice in a row is taken one command at a time for six hours, then tried with blocks again:
        a single late answer (GEONET had one while every source was connecting at once) must not
        leave a server of 450 stations selecting them one by one for good."""
        state = self.sources[name]
        return not state.classic or time.time() >= state.step_until

    def blocks_failed(self, name: str) -> None:
        state = self.sources[name]
        state.block_failures += 1
        if state.classic or state.block_failures >= 2:
            if not state.classic:
                self.log(f"[ingest] {name}: answers one command at a time")
            state.classic, state.step_until = True, time.time() + STEP_FOR_S
            self.save_modes()

    def blocks_worked(self, name: str) -> None:
        state = self.sources[name]
        state.block_failures = 0
        if state.classic:                               # it was given another chance and took it
            self.log(f"[ingest] {name}: takes blocks of commands again")
            state.classic, state.step_until = False, 0.0
            self.save_modes()

    def load_modes(self) -> int:
        """What was learned about the servers in earlier runs; returns how many were recognised."""
        if self.modes_file is None or not self.modes_file.exists():
            return 0
        try:
            known = json.loads(self.modes_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        loaded = 0
        for host, row in known.items():
            state = next((s for s in self.sources.values() if s.host == host), None)
            if state is not None and isinstance(row, dict) and row.get("classic"):
                state.classic = True
                state.step_until = float(row.get("until", 0.0))
                loaded += 1
        return loaded

    def save_modes(self) -> None:
        if self.modes_file is None:
            return
        try:
            self.modes_file.parent.mkdir(parents=True, exist_ok=True)
            rows = {state.host: {"classic": True, "until": state.step_until}
                    for state in self.sources.values() if state.classic}
            temporary = self.modes_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            temporary.replace(self.modes_file)
        except OSError as e:  # noqa: BLE001
            self.log(f"[ingest] the way each server takes commands could not be saved: {e}")

    async def _pump(self, name: str, client: SeedLinkClient, stations: set | None = None) -> None:
        async for record in client.records():
            key = self.on_record(name, record)
            if stations is not None and key is not None:
                stations.add(key)

    async def _run_caps(self, shake: dict) -> None:
        name = "RaspberryShake"
        state = self.sources[name]
        per_connection = max(1, int(shake.get("streams_per_connection", 1500)))
        delay = BACKOFF_START
        while self.running:
            clients: list[CapsClient] = []
            opened = 0.0
            try:
                state.status = "connecting"
                # the first connection both lists the streams and stays as the first reader, so the
                # service sees as few logins as possible
                first = CapsClient(shake.get("url"), shake.get("user"), shake.get("password"))
                await first.connect()
                clients.append(first)
                listing = await first.streams()
                if state.connects == 0:
                    await self._adopt(name, self._shake_listing(listing))
                wanted = [f"{net}.{sta}.{loc}.{cha}" for net, sta, loc, cha in self.assignment.get(name, ())]
                state.streams = len(wanted)
                start = now_ms() - 5000
                for offset in range(0, len(wanted), per_connection):
                    client = clients[0] if not clients[0].ids and offset == 0 else CapsClient(
                        shake.get("url"), shake.get("user"), shake.get("password"))
                    if client not in clients:
                        await client.connect()
                        clients.append(client)
                    await client.subscribe(wanted[offset:offset + per_connection], start)
                state.detail = f"{len(clients)} connection(s)"
                state.connects += 1
                state.status = "running"
                state.down_since = 0.0
                state.opened_at = time.monotonic()
                opened = state.opened_at
                idle = float(shake.get("idle_seconds", CAPS_IDLE_SECONDS))

                async def read(client: CapsClient) -> None:
                    async for record in client.records(idle):
                        self.on_record(name, record)

                # one reader per connection; the first one that ends takes the others down with it
                readers = [asyncio.ensure_future(read(client)) for client in clients]
                try:
                    await asyncio.wait(readers, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for reader in readers:
                        reader.cancel()
                for reader in readers:
                    if reader.done() and not reader.cancelled() and reader.exception() is not None:
                        raise reader.exception()             # the reason it ended: say that, not "closed"
                raise WebSocketError("the server closed the stream")
            except asyncio.CancelledError:
                raise
            except (WebSocketError, OSError, asyncio.TimeoutError) as e:
                state.errors += 1
                state.status = "reconnecting"
                state.detail = str(e)[:200]
                state.opened_at = 0.0
                if not state.down_since:                 # dated from the first failure of this outage
                    state.down_since = time.monotonic()
                if opened and time.monotonic() - opened >= STABLE_CONNECTION_S:
                    delay = BACKOFF_START                 # a working connection: start the back-off over
                # One that fell right after it was opened does not. On 2026-12-11 the service
                # closed the connection thirty seconds in, 129 times in a row, and every
                # reopening had subscribed the 2,800 streams again five seconds later: the
                # back-off only ever starts over on a connection that held.
                if "password" in str(e):
                    delay = max(delay, 300.0)          # the shared account may be rate limited
                self.log(f"[ingest] {name}: {e}")
            finally:
                for client in clients:
                    await client.close()
            if not self.running:
                break
            await asyncio.sleep(delay)
            delay = min(delay * 2, BACKOFF_MAX)

    # ------------------------------------------------------------------ records
    def on_record(self, source: str, record: bytes) -> tuple | None:
        """One miniSEED record from a source: decode it and hand it to its station.

        Returns the station's key when the record could be read, None when it could not.
        """
        state = self.sources[source]
        state.count(record)
        info = parse_record(record)
        if info is None or not info.valid:
            state.dropped["malformed record"] = state.dropped.get("malformed record", 0) + 1
            return None
        key = (info.net, info.sta)
        station = self.registry.get(key)
        if station is None:
            state.dropped["station not analysed"] = state.dropped.get("station not analysed", 0) + 1
            return key
        if info.cha != self.channel[key].cha:
            state.dropped["other channel of the station"] = state.dropped.get("other channel of the station", 0) + 1
            return key
        # One source feeds a station at a time. A second source that also carries it is
        # ignored while the first is delivering, and takes over once the first has been
        # silent for a while (or at once when it is the station's usual source).
        feeder = self.feeder.get(key)
        if feeder is not None and feeder != source:
            silent = now_ms() - self.feeder_seen_ms.get(key, 0)
            if source != self.served_by.get(key) and silent < FEEDER_TAKEOVER_MS:
                state.dropped["second copy of a station"] = state.dropped.get("second copy of a station", 0) + 1
                return key
        self.feeder[key] = source
        self.feeder_seen_ms[key] = now_ms()
        if info.nsamp <= 0:
            state.dropped["empty record"] = state.dropped.get("empty record", 0) + 1
            return key
        samples = decode_samples(info)
        if samples is None:
            state.dropped["undecodable record"] = state.dropped.get("undecodable record", 0) + 1
            if state.dropped.get("undecodable record", 0) <= 2:
                self.log(f"[ingest] {source}: undecodable {info.net}.{info.sta}.{info.loc}.{info.cha} "
                         f"encoding {info.encoding}, nsamp {info.nsamp}, {len(record)} bytes")
            return key
        self.sources[source].last_record_ms = now_ms()
        self.accepted += 1
        self.monitors.add(key, info.start_ms, record)
        # the sample rate as the client's library sees it: a float
        self.engine.submit(station, info.start_ms, samples, float(np.float32(info.sample_rate)))
        return key

    # ------------------------------------------------------------------- status
    def health(self) -> dict:
        """Per source: how many of the stations it owns are delivering, and for the rest,
        whether they ever did. This is the number to watch when adding stations: a source
        can be \"running\" while most of its stations stay silent."""
        now = now_ms()
        per = {name: {"assigned": 0, "live": 0, "silent": 0, "never": 0} for name in self.sources}
        totals = Counter()
        for key, station in self.registry.items():
            owner = self.served_by.get(key)
            bank = station.bank
            last = int(bank.last_record[station.row]) if bank is not None and station.row >= 0 else 0
            if last and now - last <= 60_000:
                kind = "live"
            elif last:
                kind = "silent"
            else:
                kind = "never"
            if owner in per:
                per[owner]["assigned"] += 1
                per[owner][kind] += 1
            totals[kind] += 1
        sources = []
        for name, state in sorted(self.sources.items(), key=lambda kv: -per[kv[0]]["assigned"]):
            row = per[name]
            row["covering"] = len(self.taken_over.get(name, ()))
            row["name"] = name
            row["status"] = state.status
            sources.append(row)
        return {
            "stations": sum(totals.values()),
            "live": totals["live"],            # a record in the last 60 s
            "silent": totals["silent"],        # data at some point, none in the last 60 s
            "never": totals["never"],          # selected, but no record ever arrived
            "sources": sources,
            "skipped_streams": self.skipped,
        }

    def status(self) -> dict:
        with_data = 0
        now = now_ms()
        delays = []
        snapshot = self.engine.snapshot
        for station in self.registry.values():
            bank = station.bank
            if bank is not None and station.row >= 0:
                last = int(bank.last_record[station.row])
                if last:
                    with_data += 1
                    delays.append(now - last)
        return {
            "sources": [state.snapshot() for state in self.sources.values()],
            "stations": len(self.registry),
            "stations_with_data": with_data,
            "median_delay_ms": float(np.median(delays)) if delays else None,
            "records_accepted": self.accepted,
            "records_dropped": dict(self.dropped),
            "skipped_streams": self.skipped,
            "detector": "compiled" if native_engine.available() else "numpy",
            "engine": dict(self.engine.stats),
            "snapshot": snapshot,
        }
