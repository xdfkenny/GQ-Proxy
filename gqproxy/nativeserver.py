"""The native protocol server: what the GlobalQuake 1.1.2 client connects to.

It mirrors the reference server (gqserver's GQServerSocket + DataService): a Java
ObjectOutputStream per client, one station-intensity broadcast per second (only stations whose
status changed, at most 64 per packet), earthquake and cluster packets as the engine fires them,
and the client's requests — station list, earthquakes, archive, and station monitors (a history
of records followed by the live stream, at most 16 per client).

The engine runs in its own thread; its events cross into this asyncio server through a queue and
call_soon_threadsafe, and everything the clients are shown is taken from the immutable snapshot
the engine rebuilds every second.
"""
from __future__ import annotations

import asyncio
import queue
import threading
import time
import uuid as _uuid
from collections import deque

import numpy as np

import gqproxy.gqwire as wire
from gqproxy.engine.archive import ArchivedQuake
from gqproxy.engine.geo import same_event
from gqproxy.gqwire import PacketReader
from gqproxy.jser import JavaWriter, SerError
from gqproxy.utils import now_ms

COMPAT_VERSION = wire.COMPAT_VERSION
CHUNK = 64                      # StationInfoData / StationIntensityData per packet
MAX_CLIENTS = 64
WATCHDOG_MS = 60_000            # drop a client whose heartbeat is older (the client beats every 10 s)
DATA_REQUESTS_MAX = 16          # station monitors per client
DELAY_TOLERANCE_S = 10           # the delay the client shows for a station is kept this close to the truth
DELAY_EXPIRY_S = 240             # ...and never let it grow past this: the client says "no data" at 300
RATE_LIMITS = {                 # packets per minute, as in the retained server class
    "HeartbeatPacket": 13, "StationsRequestPacket": 32, "EarthquakesRequestPacket": 20,
    "EarthquakeRequestPacket": 128, "ArchivedQuakesRequestPacket": 12, "DataRequestPacket": 60,
}


def identifier(net: str, sta: str, cha: str, loc: str) -> str:
    """How the client names a station: "NET STA CHA LOC", upper case, empty location when --."""
    return f"{net.upper()} {sta.upper()} {cha.upper()} {'' if loc in ('--',) else loc.upper()}"


def intensity_due(previous, event: bool, shown: bool, intensity: float, late: int, age: float) -> bool:
    """Must the clients hear about this station? ``previous`` is what they heard last, as
    ``(event mode, displayable, intensity, delay in s, when)``, or None; ``age`` is the seconds
    since then.

    What the reference server compares: event mode, displayable data and the 60 s ratio, told
    at once and exactly. The data delay is different. The client does not show the number as it
    comes: it keeps the moment of the station's last data (now minus the delay, taken when the
    packet arrives) and grows the delay by itself from there, and calls a station without data
    once it passes five minutes. So a station has to be heard of again from time to time, and
    in between its delay is compared with what the client is showing. Comparing it plainly sent
    every station almost every second (listen to the proxy on 2026-12-10: 94 of every 100
    updates carried nothing but a delay that had moved by a second or three: six thousand
    stations a second, a fifth of the loop thread).
    """
    if previous is None or previous[:3] != (event, shown, intensity):
        return True
    on_screen = previous[3] + age
    if abs(late - on_screen) > DELAY_TOLERANCE_S:
        return True
    # one that is already far behind must not be left to cross the client's five-minute line
    return on_screen >= DELAY_EXPIRY_S and age >= DELAY_TOLERANCE_S / 2


class Heard:
    """What the clients heard last about every station: [intensity_due] for all of them at once.

    One by one, eight thousand stations took most of the once-a-second round on the server
    (90 ms a second once the delay had stopped being news); as arrays it is a few.
    """

    def __init__(self) -> None:
        self.event = np.zeros(0, dtype=bool)
        self.shown = np.zeros(0, dtype=bool)
        self.intensity = np.zeros(0)            # NaN: nothing heard yet (and a ratio that is not a number)
        self.delay = np.full(0, np.nan)         # seconds
        self.when = np.full(0, np.nan)          # time.monotonic() of the last telling; NaN: never

    def _fit(self, size: int) -> None:
        if size <= self.when.size:
            return
        grown = max(size, 2 * self.when.size, 1024)

        def wider(old, fill):
            new = np.full(grown, fill, dtype=old.dtype)
            new[:old.size] = old
            return new

        self.event = wider(self.event, False)
        self.shown = wider(self.shown, False)
        self.intensity = wider(self.intensity, np.nan)
        self.delay = wider(self.delay, np.nan)
        self.when = wider(self.when, np.nan)

    def due(self, index, event_mode, displayable, ratio, delay, now: float):
        """The stations to tell now, and the learning of them. ``index`` holds the stations'
        indexes (the caller leaves out the ones outside the snapshot's arrays); returns
        ``(index, intensity, delay in s, event mode)`` of those the clients must hear about."""
        if index.size == 0:
            return index, index.astype(float), index.astype(np.int64), index.astype(bool)
        self._fit(int(index.max()) + 1)
        event = np.asarray(event_mode)[index].astype(bool)
        shown = np.asarray(displayable)[index].astype(bool)
        intensity = np.round(np.asarray(ratio)[index].astype(np.float64), 3)
        late = np.trunc(np.asarray(delay)[index].astype(np.float64)).astype(np.int64) // 1000
        when = self.when[index]
        age = now - when
        on_screen = self.delay[index] + age
        same = ~np.isnan(when) & (event == self.event[index]) & (shown == self.shown[index]) \
            & (intensity == self.intensity[index])
        tell = ~same | (np.abs(late - on_screen) > DELAY_TOLERANCE_S) \
            | ((on_screen >= DELAY_EXPIRY_S) & (age >= DELAY_TOLERANCE_S / 2))
        rows = index[tell]
        self.event[rows] = event[tell]
        self.shown[rows] = shown[tell]
        self.intensity[rows] = intensity[tell]
        self.delay[rows] = late[tell]
        self.when[rows] = now
        return rows, intensity[tell], late[tell], event[tell]


class Client:
    def __init__(self, server, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.server = server
        self.reader = reader
        self.writer = writer
        self.out = JavaWriter()
        self.id = id(self) % 100000
        self.config = (True, True)            # (earthquakeData, stationData) from the handshake
        self.last_heartbeat = now_ms()
        self.last_send = time.time()
        self.counters: dict = {}
        self.data_requests: dict = {}         # identifier -> (uuid, station index, notify callable)
        self.closing = False
        self.reader_data: PacketReader | None = None   # whatever followed the handshake
        self.log_lines: deque = deque(maxlen=50)

    # ------------------------------------------------------------------ output
    async def send(self, packet) -> None:
        if self.closing:
            return
        try:
            data = self.out.write_packet(packet)
        except SerError as e:
            # the buffer is rolled back by the writer; drop the packet, keep the stream clean
            self.log(f"packet dropped (unserializable): {e!r}")
            return
        try:
            self.writer.write(data)
            await self.writer.drain()
            self.last_send = time.time()
        except (ConnectionError, OSError, RuntimeError) as e:
            self.log(f"connection lost: {e!r}")
            self.closing = True

    def log(self, message: str) -> None:
        self.log_lines.append(f"[{time.strftime('%H:%M:%S')}] {message}")

    # ------------------------------------------------------------------ limits
    def allow(self, name: str) -> bool:
        minute = int(time.time() / 60)
        if self.counters.get("_minute") != minute:
            self.counters = {"_minute": minute}
        used = self.counters.get(name, 0) + 1
        self.counters[name] = used
        return used <= RATE_LIMITS.get(name, 10_000)


class NativeServer:
    def __init__(self, engine, ingest, config: dict, log=None):
        self.engine = engine
        self.ingest = ingest
        self.config = config
        self.log = log or (lambda message: print(message, flush=True))
        self.host = config["listen"]["host"]
        self.port = int(config["listen"]["port"])
        self.server: asyncio.AbstractServer | None = None
        self.clients: list[Client] = []
        self.instance_id = _uuid.uuid4()
        self.upstream = None                  # set by the app for upstream monitor relaying
        self.upstream_monitors: dict = {}     # request uuid -> (client, identifier)
        self._upstream_live: dict = {}        # relayed upstream quake uuid -> (lat, lon, origin)
        self.events: queue.Queue = queue.Queue(maxsize=100_000)
        self._heard = Heard()                   # the last station status the clients were told
        self._pump: asyncio.Event | None = None
        self._tasks: list = []
        self._by_identifier: dict = {}
        self.started_ms = 0
        # what the once-a-second intensity round costs, since the start: in a quiet minute
        # it was a sixth of the loop thread's time (profile of 2026-12-10)
        self.intensity = {"ticks": 0, "changed": 0, "packets": 0, "seconds": 0.0}

    def health(self) -> dict:
        """The intensity round's figures: how many stations changed, how many packets went
        out, and how long the loop thread spent on it."""
        out = dict(self.intensity)
        out["clients"] = sum(1 for client in self.clients if not client.closing)
        return out

    # ------------------------------------------------------------------- start
    async def start(self) -> None:
        self.started_ms = now_ms()
        self._pump = asyncio.Event()
        self.server = await asyncio.start_server(self._accept, self.host, self.port)
        self.engine.add_listener(self._on_engine_event)
        self._tasks = [asyncio.create_task(self._tick(), name="native:tick"),
                       asyncio.create_task(self._watchdog(), name="native:watchdog")]
        self.log(f"[native] listening on {self.host}:{self.port} "
                 f"(instance {self.instance_id}, compat {COMPAT_VERSION})")

    async def stop(self) -> None:
        for client in list(self.clients):
            await self._drop(client, "Server closed")
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    # ------------------------------------------------------------- engine side
    def _on_engine_event(self, kind: str, payload) -> None:
        """Engine thread: hand the event to the asyncio loop."""
        try:
            self.events.put_nowait((kind, payload))
        except queue.Full:
            return
        pump = self._pump
        if pump is not None:
            def nudge():
                pump.set()
            try:
                asyncio.get_running_loop().call_soon_threadsafe(nudge)
            except RuntimeError:
                pass

    async def _tick(self) -> None:
        """Consume engine events and broadcast the once-a-second station intensities."""
        while True:
            try:
                await asyncio.wait_for(self._pump.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            self._pump.clear()
            while True:
                try:
                    kind, payload = self.events.get_nowait()
                except queue.Empty:
                    break
                try:
                    await self._handle_event(kind, payload)
                except Exception as e:  # noqa: BLE001
                    self.log(f"[native] event {kind} failed: {e!r}")
            try:
                await self._broadcast_intensities()
            except Exception as e:  # noqa: BLE001  (the tick must outlive a bad round: it is the clients' heartbeat)
                self.log(f"[native] intensity round failed: {e!r}")

    async def _handle_event(self, kind: str, payload) -> None:
        if kind in ("quake_create", "quake_update"):
            quake = payload[0] if kind == "quake_update" else payload
            await self._broadcast(self._quake_packet(quake), earthquake_data=True)
            if kind == "quake_create":
                # the public server's solution of this same quake may have been relayed
                # already: one earthquake, one marker — the local solution replaces it
                for uq_uuid, (ulat, ulon, uorigin) in list(self._upstream_live.items()):
                    if same_event(quake.lat, quake.lon, quake.origin, ulat, ulon, uorigin,
                                  max_dt_ms=180_000):
                        self._upstream_live.pop(uq_uuid, None)
                        await self._broadcast(wire.earthquake_check(_uuid.UUID(uq_uuid),
                                                                    wire.EARTHQUAKE_REMOVED),
                                              earthquake_data=True)
                        self.log(f"[native] upstream duplicate of a local quake removed "
                                 f"({quake.mag:.1f} at {quake.lat:.2f},{quake.lon:.2f})")
        elif kind == "quake_remove":
            await self._broadcast(wire.earthquake_check(payload.uuid, wire.EARTHQUAKE_REMOVED),
                                  earthquake_data=True)
        elif kind == "quake_archive":
            quake = payload
            await self._broadcast(wire.earthquake_check(quake.uuid, wire.EARTHQUAKE_REMOVED),
                                  earthquake_data=True)
            archived = self.engine.archive.by_uuid.get(quake.uuid)
            if archived is not None:
                await self._broadcast(self._archived_packet(archived), earthquake_data=True)
        elif kind == "archived_add":
            await self._broadcast(self._archived_packet(payload), earthquake_data=True)
        elif kind == "cluster_level_up":
            cluster = payload
            await self._broadcast(wire.cluster_packet(cluster.uuid, cluster.anchor_lat, cluster.anchor_lon,
                                                      cluster.level), earthquake_data=True)
        # stations_changed needs nothing: the new indexing UUID reaches the clients
        # through the intensity packets, and then they ask for the list themselves

    # ------------------------------------------------------------- broadcasts
    async def _broadcast(self, packet, earthquake_data: bool = False, station_data: bool = False) -> None:
        """To every client, or only to those who asked for that kind of data. One client's failure
        never stops the others."""
        for client in list(self.clients):
            if client.closing:
                continue
            if earthquake_data and not client.config[0]:
                continue
            if station_data and not client.config[1]:
                continue
            try:
                await client.send(packet)
            except Exception as e:  # noqa: BLE001
                self.log(f"broadcast to client #{client.id} failed: {e!r}")

    async def _broadcast_intensities(self) -> None:
        clock = time.perf_counter()
        try:
            await self._intensity_round()
        finally:
            figures = self.intensity
            figures["ticks"] += 1
            figures["seconds"] += time.perf_counter() - clock

    async def _intensity_round(self) -> None:
        snapshot = self.engine.snapshot
        stations = snapshot.get("stations")
        if not stations:
            return
        ratio = snapshot["ratio"]
        event_mode = snapshot["event_mode"]
        delay = snapshot["delay_ms"]
        displayable = snapshot["displayable"]
        index = np.fromiter((station.index for station in stations if station.index is not None), dtype=np.int64)
        index = index[(index >= 0) & (index < len(ratio))]
        # what the reference server compares: event mode, displayable data and the 60 s ratio,
        # plus the data delay the 1.1.2 client also shows (loosely: see intensity_due)
        rows, intensity, late, event = self._heard.due(index, event_mode, displayable, ratio, delay, time.monotonic())
        changed = [wire.station_intensity(int(rows[k]), float(intensity[k]), float(max(int(late[k]), 0)),
                                          bool(event[k])) for k in range(rows.size)]
        recipients = [client for client in list(self.clients) if not client.closing and client.config[1]]
        self.intensity["changed"] += len(changed)
        if not recipients:
            return
        if changed:
            for start in range(0, len(changed), CHUNK):
                await self._broadcast(wire.stations_intensity(self.engine.indexing, changed[start:start + CHUNK]),
                                      station_data=True)
                self.intensity["packets"] += 1
        else:
            # nothing changed anywhere: keep the client's 60 s socket read timeout happy
            stale = [client for client in recipients if time.time() - client.last_send > 25]
            if stale:
                packet = wire.stations_intensity(self.engine.indexing, [])
                for client in stale:
                    await client.send(packet)

    # ---------------------------------------------------------------- packets
    def _quake_packet(self, quake):
        info = self.engine.quake_info(quake)
        hyp = info.get("_hyp")
        quality = None
        depth_interval = None
        polygons = None
        counts = None
        mags = None
        if hyp is not None:
            if hyp.quality is not None:
                quality = (hyp.quality.err_origin, hyp.quality.err_depth, hyp.quality.err_ns, hyp.quality.err_ew,
                           hyp.quality.stations, hyp.quality.pct)
            if hyp.depth_interval is not None:
                depth_interval = (hyp.depth_interval[0], hyp.depth_interval[1])
            if hyp.polygons:
                polygons = [(p[0], p[1], list(p[2])) for p in hyp.polygons]
            counts = (hyp.total_events, hyp.reduced_events, hyp.used_events, hyp.correct_events)
            mags = [m.magnitude for m in hyp.mags]
        return wire.hypocenter_packet(
            uuid_=quake.uuid, revision=info["revision"], lat=info["lat"], lon=info["lon"], depth=info["depth"],
            origin=info["origin"], magnitude=info["magnitude"], last_update=info["last_update"],
            fixed_depth=info["fixed_depth"], region=info["region"] or "", max_pga=info["max_pga"],
            quality=quality, depth_interval=depth_interval, polygons=polygons, counts=counts, mags=mags,
            cluster=(info["cluster"][0], info["cluster"][1], info["cluster"][2], info["cluster"][3]))

    def _archived_packet(self, archived):
        return wire.archived_quake_packet(
            uuid_=archived.uuid, lat=archived.lat, lon=archived.lon, depth=archived.depth,
            magnitude=archived.magnitude, origin=archived.origin, quality_id=archived.quality or 4,
            final_update=archived.final_update, region=archived.region or "", max_pga=archived.max_pga,
            events=[(e[0], e[1], e[2], e[3]) for e in archived.events])

    async def _send_station_list(self, client: Client) -> None:
        snapshot = self.engine.snapshot
        stations = snapshot.get("stations")
        if not stations:
            await client.send(wire.stations_info(self.engine.indexing, []))
            return
        ratio = snapshot["ratio"]
        event_mode = snapshot["event_mode"]
        self._by_identifier = {}
        chunk = []
        for station in stations:
            index = station.index
            if index is None or index < 0 or index >= len(ratio):
                continue
            self._by_identifier[identifier(station.net, station.sta, station.cha, station.loc)] = station
            chunk.append(wire.station_info(
                index, station.lat, station.lon, station.alt, station.net, station.sta, station.cha,
                station.loc, now_ms(), float(ratio[index]), bool(event_mode[index]), station.sensitivity,
                station.input))
            if len(chunk) >= CHUNK:
                await client.send(wire.stations_info(self.engine.indexing, chunk))
                chunk = []
        await client.send(wire.stations_info(self.engine.indexing, chunk))    # < CHUNK ends the transfer

    # ---------------------------------------------------------------- clients
    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        self.log(f"[native] connection from {peer}")
        client = Client(self, reader, writer)
        try:
            await self._handshake(client)
        except Exception as e:  # noqa: BLE001
            self.log(f"[native] handshake with {peer} failed: {e!r}")
            writer.close()
            return
        self.clients.append(client)
        self.log(f"[native] client #{client.id} from {peer} joined "
                 f"({len(self.clients)} connected, earthquakeData={client.config[0]}, "
                 f"stationData={client.config[1]})")
        try:
            await self._read_loop(client)
        finally:
            await self._drop(client, "connection ended")

    async def _handshake(self, client: Client) -> None:
        # the ObjectOutputStream header goes out the moment the socket is accepted: the client
        # builds its ObjectInputStream before sending anything
        client.out.start()
        client.writer.write(client.out.getvalue())
        client.out.clear()
        await client.writer.drain()
        reader = PacketReader()
        packet = None
        deadline = time.time() + 30
        while packet is None and time.time() < deadline:
            data = await asyncio.wait_for(client.reader.read(65536), 30)
            if not data:
                raise ValueError("connection closed before the handshake")
            reader.push(data)
            while True:
                try:
                    packet = reader.pop()
                except ValueError as e:
                    raise ValueError(f"not the client's protocol: {e}") from None
                break              # incomplete packets wait for the next socket read
        if packet is None:
            raise ValueError("no handshake packet arrived in time")
        name, fields = packet
        if name != "HandshakePacket":
            raise ValueError(f"first packet is {name}")
        version = fields["compatVersion"]
        config = fields["clientConfig"]                      # a decoded JObject
        client.config = (bool(config["earthquakeData"]), bool(config["stationData"]))
        if version != COMPAT_VERSION:
            await client.send(wire.termination("Your client version is not compatible with the server!"))
            raise ValueError(f"compat {version} != {COMPAT_VERSION}")
        if len(self.clients) >= MAX_CLIENTS:
            await client.send(wire.termination("Server is full!"))
            raise ValueError("server full")
        await client.send(wire.handshake_successful(self.instance_id))
        # one intensity packet right away: it tells the client the current indexing UUID, which
        # makes it ask for the station list
        await client.send(wire.stations_intensity(self.engine.indexing, []))
        client.reader_data = reader                     # keep any packet that followed the handshake

    async def _read_loop(self, client: Client) -> None:
        reader = client.reader_data or PacketReader()
        client.reader_data = None
        while not client.closing:
            try:
                data = await asyncio.wait_for(client.reader.read(65536), 90)
            except (asyncio.TimeoutError, ConnectionError, OSError):
                return
            if not data:
                return
            reader.push(data)
            while True:
                try:
                    item = reader.pop()
                except ValueError as e:
                    client.log(f"unreadable packet: {e}")
                    return
                if item is None:
                    break
                name, fields = item
                try:
                    await self._process(client, name, fields)
                except Exception as e:  # noqa: BLE001
                    client.log(f"error handling {name}: {e!r}")
            if client.closing:
                return

    async def _process(self, client: Client, name: str, fields) -> None:
        if name == "HeartbeatPacket":
            client.last_heartbeat = now_ms()
            return
        if not client.allow(name):
            client.log(f"{name} over the rate limit; ignoring")
            return
        if name == "StationsRequestPacket":
            await self._send_station_list(client)
        elif name == "EarthquakesRequestPacket":
            for quake in list(self.engine.earthquakes):
                await client.send(wire.earthquake_check(quake.uuid, quake.revision_id))
        elif name == "EarthquakeRequestPacket":
            wanted = fields["uuid"]
            if hasattr(wanted, "u"):
                wanted = wanted.u
            for quake in list(self.engine.earthquakes):
                if quake.uuid == wanted:
                    await client.send(self._quake_packet(quake))
                    break
        elif name == "ArchivedQuakesRequestPacket":
            for archived in list(self.engine.archive.quakes):
                await client.send(self._archived_packet(archived))
        elif name == "DataRequestPacket":
            await self._data_request(client, fields)
        else:
            client.log(f"unexpected packet {name}")

    # ---------------------------------------------------------------- monitors
    async def _data_request(self, client: Client, fields) -> None:
        station_id = fields["station"].strip()
        request_uuid = fields["dataRequestUuid"]          # already a Python uuid.UUID
        if hasattr(request_uuid, "u"):
            request_uuid = request_uuid.u
        cancel = bool(fields["cancel"])
        station = self._by_identifier.get(station_id)
        if station is None:
            for candidate in self.engine.snapshot.get("stations", []):
                if identifier(candidate.net, candidate.sta, candidate.cha, candidate.loc) == station_id:
                    station = candidate
                    break
        if cancel:
            active = client.data_requests.pop(station_id, None)
            if active is not None:
                if active[2] is not None and station is not None and self.ingest is not None:
                    self.ingest.monitors.unwatch((station.net, station.sta), active[2])
                elif self.upstream is not None:
                    self.upstream.data_request(station_id, request_uuid, True)
                    self.upstream_monitors.pop(request_uuid, None)
            return
        if station_id in client.data_requests or len(client.data_requests) >= DATA_REQUESTS_MAX:
            client.log(f"too many data requests ({len(client.data_requests)}); ignoring {station_id}")
            return
        if station is None or not hasattr(station, "net"):
            # an upstream-only station: forward the request and relay what comes back
            if self.upstream is None or not self.upstream.data_request(station_id, request_uuid, False):
                client.log(f"data request for unknown station {station_id!r}")
                return
            client.data_requests[station_id] = (request_uuid, station_id)
            self.upstream_monitors[request_uuid] = (client, station_id)
            self.log(f"monitoring {station_id} upstream (request {request_uuid})")
            return
        index = station.index if station.index is not None else 0
        pending: list = []

        def notify(record) -> None:
            if record is not None:
                pending.append(record)

        if self.ingest is not None:
            self.ingest.monitors.watch((station.net, station.sta), notify)
        client.data_requests[station_id] = (request_uuid, index, notify)
        if self.ingest is not None:
            for _start, record in self.ingest.monitors.history((station.net, station.sta)):
                await client.send(wire.data_record(request_uuid, index, record))
        # then flush whatever arrived while the history was being sent
        while pending and not client.closing:
            await client.send(wire.data_record(request_uuid, index, pending.pop(0)))

        async def stream() -> None:
            while station_id in client.data_requests and not client.closing:
                while pending and not client.closing:
                    await client.send(wire.data_record(request_uuid, index, pending.pop(0)))
                await asyncio.sleep(0.05)

        client.log(f"monitoring {station_id} (request {request_uuid})")
        asyncio.get_running_loop().create_task(stream())     # noqa: RUF006

    def relay_upstream_record(self, request_uuid, _station_index: int, data: bytes) -> None:
        """A record the upstream server sent for one of our forwarded station monitors."""
        entry = self.upstream_monitors.get(request_uuid)
        if entry is None:
            return
        client, _station_id = entry
        if not client.closing:
            asyncio.get_running_loop().create_task(client.send(wire.data_record(request_uuid, -1, data)))

    def relay_upstream_quake(self, fields) -> None:
        """The upstream server's earthquake, passed through with its own uuid/revision.
        A quake the local engine already detects (or detects moments later, handled in
        _handle_event) is not relayed: one earthquake, one marker — the local solution."""
        data = fields.get("data") or {}
        try:
            lat, lon, origin = float(data.get("lat")), float(data.get("lon")), int(data.get("origin") or 0)
        except (TypeError, ValueError):
            lat, lon, origin = None, None, 0
        if lat is not None and origin:
            local = [q for q in self.engine.earthquakes
                     if same_event(lat, lon, origin, q.lat, q.lon, q.origin, max_dt_ms=180_000)]
            if local:
                self.log(f"[upstream] quake M{data.get('magnitude')} matches a local detection "
                         f"({local[0].mag:.1f} at {local[0].lat:.2f},{local[0].lon:.2f}) - not relayed")
                return
        try:
            packet = wire.HypocenterDataPacket(data=fields["data"],
                                               advancedHypocenterData=fields["advancedHypocenterData"],
                                               clusterData=fields["clusterData"])
            if lat is not None and origin:
                self._upstream_live[str(data.get("uuid"))] = (lat, lon, origin)
                if len(self._upstream_live) > 400:     # keep only the recent hour
                    cutoff = now_ms() - 3_600_000
                    self._upstream_live = {u: v for u, v in self._upstream_live.items() if v[2] >= cutoff}
            asyncio.get_running_loop().create_task(self._broadcast(packet, earthquake_data=True))
        except Exception as e:  # noqa: BLE001
            self.log(f"[upstream] quake relay failed: {e!r}")

    def relay_upstream_quake_remove(self, quake_uuid) -> None:
        asyncio.get_running_loop().create_task(
            self._broadcast(wire.earthquake_check(quake_uuid, wire.EARTHQUAKE_REMOVED), earthquake_data=True))

    def relay_upstream_packet(self, name: str, fields) -> None:
        """Cluster and archive packets of the upstream view, re-wrapped with their own spec."""
        if name == "ArchivedQuakePacket":
            self.store_upstream_archive(fields)
            return
        spec = wire.BY_SIMPLE_NAME.get(name)
        if spec is None or name not in wire.SERVER_BOUND:
            return
        try:
            asyncio.get_running_loop().create_task(
                self._broadcast(spec(**{k: v for k, v in fields.items()}), earthquake_data=True))
        except Exception as e:  # noqa: BLE001
            self.log(f"[upstream] relay of {name} failed: {e!r}")

    def store_upstream_archive(self, fields) -> None:
        """Keep an upstream archived quake in the local archive (source="upstream"): it is
        broadcast to the connected clients from there, it survives re-connects, and the
        catalogue poller can skip events the public server already covers. A quake the
        archive already represents (local solution or a catalogue entry) is skipped."""
        try:
            data = fields["archivedQuakeData"]
            if any(same_event(data["lat"], data["lon"], data["origin"], o.lat, o.lon, o.origin)
                   for o in self.engine.archive.quakes):
                return
            q = ArchivedQuake(
                uuid=str(data["uuid"]), lat=data["lat"], lon=data["lon"], depth=data["depth"],
                magnitude=data["magnitude"], origin=data["origin"], quality=int(data["qualityID"]),
                final_update=data["finalUpdateMillis"], region=data.get("region") or "",
                max_pga=data.get("maxPGA") or 0.0, source="upstream")
            for entry in fields.get("archivedEventDataList") or []:
                if isinstance(entry, dict):
                    q.events.append([entry["lat"], entry["lon"], entry["maxRatio"], entry["pWave"]])
            fresh = q.uuid not in self.engine.archive.by_uuid
            self.engine.archive.add(q)
            if fresh:
                self.engine.fire("archived_add", q)
        except Exception as e:  # noqa: BLE001
            self.log(f"[upstream] archive store failed: {e!r}")

    # --------------------------------------------------------------- lifecycle
    async def _watchdog(self) -> None:
        while True:
            await asyncio.sleep(10)
            for client in list(self.clients):
                if client.closing or now_ms() - client.last_heartbeat > WATCHDOG_MS:
                    await self._drop(client, "timeout")

    async def _drop(self, client: Client, reason: str) -> None:
        if client in self.clients:
            self.clients.remove(client)
        client.closing = True
        for station_id, active in list(client.data_requests.items()):
            if self.ingest is not None:
                station = self._by_identifier.get(station_id)
                if station is not None:
                    self.ingest.monitors.unwatch((station.net, station.sta), active[2])
        for uuid_value, (owner, identifier_name) in list(self.upstream_monitors.items()):
            if owner is client:
                del self.upstream_monitors[uuid_value]
                if self.upstream is not None:
                    try:
                        self.upstream.data_request(identifier_name, uuid_value, True)
                    except RuntimeError:
                        pass
        client.data_requests.clear()
        try:
            client.writer.close()
        except Exception:  # noqa: BLE001
            pass
        for line in client.log_lines:
            self.log(f"[native] client #{client.id} {line}")
        self.log(f"[native] client #{client.id} left ({reason}); {len(self.clients)} connected")
