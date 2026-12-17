"""A client of the public GlobalQuake server (server.globalquake.net:38000).

The proxy behaves exactly like a normal GlobalQuake client: it handshakes, asks for the station
list, the current earthquakes and the archive, keeps the heartbeats going, and passes everything
through to the local clients as *upstream* data (station entries and quakes flagged
"upstream"). Station monitors of upstream stations stream their records here, too.

With this link the local proxy serves the union of the public server's view and the locally
analysed one, and a locally detected earthquake that the public server also sees can be matched.
"""
from __future__ import annotations

import asyncio
import time
import uuid as _uuid

import gqproxy.gqwire as wire
from gqproxy.gqwire import PacketReader
from gqproxy.jser import JavaWriter
from gqproxy.utils import now_ms

COMPAT_VERSION = wire.COMPAT_VERSION
READ_TIMEOUT = 90


class UpstreamLink:
    def __init__(self, engine, ingest, config: dict, log=None):
        self.engine = engine
        self.ingest = ingest
        self.config = config
        self.log = log or (lambda message: print(message, flush=True))
        self.host = config["upstream"]["host"]
        self.port = int(config["upstream"]["port"])
        self.reader = None
        self.writer = None
        self.out = JavaWriter()
        self.status_text = "idle"
        self.detail = ""
        self.stations: dict = {}                 # identifier -> dict for the status view
        self.quakes: list = []                   # (uuid, revision) known upstream
        self.instance = _uuid.uuid4()            # a stable client identity on the upstream side
        self.tasks: list = []
        self.on_station_list = None              # hooks the app wires into the local server
        self.on_quake = None
        self.on_quake_remove = None
        self.on_record = None
        self.on_packet = None

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        if not self.config["upstream"].get("enabled", True):
            self.status_text = "disabled"
            return
        self.tasks = [asyncio.create_task(self._run(), name="upstream")]

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()
        await self._close()

    async def _close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:  # noqa: BLE001
                pass
            self.writer = None

    def status(self) -> dict:
        return {"name": f"{self.host}:{self.port}", "status": self.status_text, "detail": self.detail[:160],
                "stations": len(self.stations), "quakes": len(self.quakes)}

    # -------------------------------------------------------------------- link
    async def _run(self) -> None:
        delay = 5.0
        while True:
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except (ConnectionError, OSError, asyncio.TimeoutError, ValueError, RuntimeError) as e:
                self.status_text = "reconnecting"
                self.detail = str(e)[:160]
                self.log(f"[upstream] {type(e).__name__}: {e}")
            await self._close()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 300.0)

    async def _session(self) -> None:
        self.status_text = "connecting"
        self.reader, self.writer = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), 20)
        self.out = JavaWriter()
        self.out.start()                    # the ObjectOutputStream header
        self._send(wire.HandshakePacket(
            compatVersion=COMPAT_VERSION,
            clientConfig=wire.ServerClientConfig(earthquakeData=True, stationData=True)))
        # like the real client: the handshake reply comes first, then the requests
        reader = PacketReader()
        name, fields = await self._read_packet(reader)
        if name == "TerminationPacket":
            raise RuntimeError(f"the upstream server terminated the link: {fields.get('cause')}")
        if name != "HandshakeSuccessfulPacket":
            raise RuntimeError(f"unexpected upstream handshake reply: {name}")
        self.status_text = "running"
        self.detail = ""
        self._send(wire.StationsRequestPacket())
        self._send(wire.EarthquakesRequestPacket())
        self._send(wire.ArchivedQuakesRequestPacket())
        delay = 5.0
        last_data = time.time()
        last_beat = 0.0
        while True:
            try:
                # a MB at a time: a packet that is not whole yet is decoded again from its
                # start after every read, and the station list (0.3 MB, four thousand stations)
                # read in 64 KB pieces was decoded six times over on the loop thread
                data = await asyncio.wait_for(self.reader.read(1 << 20), 30)
            except asyncio.TimeoutError:
                if time.time() - last_data > READ_TIMEOUT:
                    raise RuntimeError("no data from the upstream server for 90 s")
                continue
            if not data:
                raise RuntimeError("the upstream server closed the connection")
            last_data = time.time()
            if time.time() - last_beat >= 10:
                last_beat = time.time()
                self._send(wire.HeartbeatPacket())
            reader.push(data)
            while True:
                try:
                    item = reader.pop()
                except ValueError as e:
                    raise RuntimeError(f"unreadable upstream packet: {e}") from None
                if item is None:
                    break
                name, fields = item
                self._handle(name, fields)
                if name == "TerminationPacket":
                    raise RuntimeError(f"the upstream server terminated the link: {fields.get('cause')}")

    async def _read_packet(self, reader: PacketReader):
        """The next complete upstream packet (waits for socket data when needed)."""
        while True:
            data = await asyncio.wait_for(self.reader.read(65536), READ_TIMEOUT)
            if not data:
                raise RuntimeError("the upstream server closed the connection")
            reader.push(data)
            while True:
                try:
                    item = reader.pop()
                except ValueError as e:
                    raise RuntimeError(f"unreadable upstream packet: {e}") from None
                if item is not None:
                    return item
                break              # incomplete: wait for the next socket read

    def _send(self, packet) -> None:
        """Queue one packet; the transport drains in the background (the client socket is small)."""
        try:
            self.writer.write(self.out.write_packet(packet))
        except (ConnectionError, OSError) as e:
            raise RuntimeError(f"write to the upstream server failed: {e}") from None

    def _handle(self, name: str, fields) -> None:
        if name == "StationsInfoPacket":
            fresh = False
            for entry in fields["stationInfoDataList"]:
                identifier = " ".join([entry["network"].strip().upper(), entry["station"].strip().upper(),
                                       entry["channel"].strip().upper(), entry["location"].strip().upper()])
                sensor = entry["sensorType"]
                sensor_name = sensor.name if hasattr(sensor, "name") else "UNKNOWN"
                self.stations[identifier] = {
                    "index": entry["index"], "lat": entry["lat"], "lon": entry["lon"], "alt": entry["alt"],
                    "net": entry["network"].strip().upper(), "sta": entry["station"].strip().upper(),
                    "cha": entry["channel"].strip().upper(), "loc": entry["location"].strip().upper(),
                    "sensitivity": entry["sensitivity"], "input": str(sensor_name),
                    "time_ms": entry["time"], "max_intensity": entry["maxIntensity"],
                    "event_mode": entry["eventMode"], "upstream": True}
                fresh = True
            if fresh and self.on_station_list is not None:
                self.on_station_list()
        elif name == "StationsIntensityPacket":
            pass                        # upstream stations without local data stay "no data" locally
        elif name == "HypocenterDataPacket":
            self.quakes.append(fields["data"]["uuid"])
            self.log(f"[upstream] earthquake M{fields['data']['magnitude']:.1f} "
                     f"at {fields['data']['lat']:.2f},{fields['data']['lon']:.2f}")
            if self.on_quake is not None:
                self.on_quake(fields)
        elif name == "EarthquakeCheckPacket":
            info = fields["info"]
            if info["revisionID"] == wire.EARTHQUAKE_REMOVED:
                self.quakes = [u for u in self.quakes if str(u) != str(info["uuid"])]
                if self.on_quake_remove is not None:
                    self.on_quake_remove(info["uuid"])
            else:
                self._send(wire.EarthquakeRequestPacket(uuid=info["uuid"]))
        elif name == "DataRecordPacket":
            if self.on_record is not None:
                self.on_record(fields["dataRequestUUID"], fields["stationIndex"], bytes(fields["data"]))
        elif name in ("ArchivedQuakePacket", "ClusterPacket", "ClusterRemovePacket"):
            if self.on_packet is not None:
                self.on_packet(name, fields)

    def data_request(self, identifier: str, request_uuid, cancel: bool) -> bool:
        """Ask the upstream server for a station's records (its station monitors)."""
        if identifier not in self.stations:
            return False
        self._send(wire.data_request(request_uuid, identifier, cancel))
        return True
