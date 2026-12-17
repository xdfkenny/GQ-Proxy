"""Ingest of VREM-S phone sensor nodes (LAN WebSocket, JSON protocol).

Each phone node connects to ws://<this host>:<phone.port>/ and speaks:

  -> {"type":"hello","node":"HOME1","lat":10.48,"lon":-66.88,"alt":900,
      "rate":50,"sensitivity":1000000}
      registers (or refreshes) the station VR.<node>.--.HNZ. The node code is
      the user-entered station name (3-5 chars); coordinates come from the
      phone's GPS fix shown on its setup screen.

  -> {"type":"batch","start_ms":<epoch ms of first sample>,"rate":50,"n":50,
      "acc":[x0,y0,z0, x1,y1,z1, ...]}
      raw three-axis accelerometer samples, integers in micro-m/s^2. Only the
      vertical (Z) axis is fed to the engine, as channel HNZ. The sensitivity
      on the station (1e6 counts per m/s^2) matches this scaling.

  <- {"type":"ok"} / {"type":"err","detail":...} on protocol problems.

  <- {"type":"trigger","reason":"pick"|"cluster"|"quake", ...}
      the proxy asks the node to write down what its sensor is seeing: its picker saw a P
      wave on this very node, or a cluster or an earthquake was located near it.

  -> {"type":"event","name":...,"size":...,"seq":<0..n-1>,"n":...,"data":"<base64>"}
      a record in pieces (see phone_events.py for the file); kept whole under
      data/phone_events/<node>/ once the last piece arrives.
  <- {"type":"event_saved","name":...} / {"type":"event_rejected","name":...,"detail":...}

The vertical-only choice mirrors the engine's one-channel-per-station model
(the X/Y axes stay on the phone and are a later phase). Samples cross into
`Engine.submit` exactly like every other source, so the detector, the station
table served to GlobalQuake and the dashboard need no new code paths beyond
the SourceState shown per node.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import struct
import time
from pathlib import Path

import numpy as np

from . import phone_events
from .engine.archive import ArchivedQuake
from .engine.geo import get_max_pga
from .engine.geo import great_circle_distance as gcd
from .e3ws import E3wsFastPath
from .inventory import Channel
from .ingest import SourceState
from .three_axis import AxisRing
from .utils import now_ms

OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
NODE_RE = re.compile(r"^[A-Z0-9]{3,5}$")
RATE_MIN, RATE_MAX = 20.0, 250.0
GAP_MS = 5_000                      # drop batches that jump further than this
DEFAULT_SENSITIVITY = 1_000_000     # counts per m/s^2 (micro-m/s^2 integers)

# records the nodes send (phone_events.py)
EVENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
EVENT_MAX_BYTES = 4 * 1024 * 1024
EVENT_CHUNK_MAX = 64 * 1024
EVENT_MAX_CHUNKS = 2000
EVENT_MAX_OPEN = 2                  # records a node may have half-sent at once
EVENT_INCOMING_S = 600              # pieces of a record that never completed are dropped after this
# when the proxy asks a node to record
TRIGGER_QUIET_S = 20.0              # a second ask in this time is one record still being written
TRIGGER_CLUSTER_KM = 200.0
TRIGGER_QUAKE_KM = 300.0
TRIGGER_BIG_KM, TRIGGER_BIG_MAG = 1500.0, 5.5

# fixed namespace so a Google Earthquake-Alert event always maps to the same uuid
EAS_NS = __import__("uuid").UUID("f4d3c2a1-7b8e-4c5d-9e2f-1a3b5d7f9e11")
EAS_KEEP_MS = 6 * 3600_000          # ignore alerts older than this

# the geophysically sane world
LAT_RANGE = (-90.0, 90.0)
LON_RANGE = (-180.0, 180.0)
ALT_RANGE = (-500.0, 9000.0)


class _ProtocolError(Exception):
    pass


class _PhoneConnection:
    """One connected node: framing, hello handling and batch accounting."""

    def __init__(self, server: "PhoneServer", reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter):
        self.server = server
        self.reader, self.writer = reader, writer
        self.node: str | None = None
        self.source: str | None = None
        self.state: SourceState | None = None
        self.station = None
        self.last_end_ms = 0
        self.lat = self.lon = 0.0     # where the node is, for "near it" triggers
        self.last_trigger = 0.0       # monotonic: when the proxy last asked it to record
        self.axis = AxisRing(seconds=40.0)   # x, y, z for the E3WS fast path; the detector's P
                                             # can be 10-15 s older than the announced event

    # ---------------------------------------------------------------- framing
    async def _recv_frame(self) -> tuple[int, bytes]:
        opcode: int | None = None
        buf = bytearray()
        while True:
            head = await self.reader.readexactly(2)
            fin, op = head[0] & 0x80, head[0] & 0x0F
            masked, n = head[1] & 0x80, head[1] & 0x7F
            if n == 126:
                n = struct.unpack("!H", await self.reader.readexactly(2))[0]
            elif n == 127:
                n = struct.unpack("!Q", await self.reader.readexactly(8))[0]
            mask = await self.reader.readexactly(4) if masked else None
            payload = await self.reader.readexactly(n) if n else b""
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if op == OP_PING:
                await self._send_frame(0x8A, payload)
                continue
            if op == OP_PONG:
                continue
            if op == OP_CLOSE:
                return OP_CLOSE, payload
            if op in (OP_TEXT, OP_BINARY):
                opcode = op
            buf += payload                       # CONT frames append to the message
            if fin:
                return opcode or OP_BINARY, bytes(buf)

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        b0 = 0x80 | opcode
        n = len(payload)
        if n < 126:
            head = struct.pack("!BB", b0, n)
        elif n < 65536:
            head = struct.pack("!BBH", b0, 126, n)
        else:
            head = struct.pack("!BBQ", b0, 127, n)
        self.writer.write(head + payload)
        await self.writer.drain()

    async def send_json(self, obj: dict) -> None:
        await self._send_frame(OP_TEXT, json.dumps(obj).encode())

    # ---------------------------------------------------------------- handshake
    async def accept(self) -> None:
        request = bytearray()
        while b"\r\n\r\n" not in request:
            line = await asyncio.wait_for(self.reader.readline(), 20)
            if not line:
                raise _ProtocolError("closed during handshake")
            request += line
        headers = {}
        for line in request.decode("latin-1").split("\r\n"):
            if ":" in line:
                k, _, v = line.partition(":")
                headers[k.strip().lower()] = v.strip()
        key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.writer.write((
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode())
        await self.writer.drain()

    # ---------------------------------------------------------------- session
    async def run(self) -> None:
        while True:
            op, payload = await self._recv_frame()
            if op == OP_CLOSE:
                return
            if op != OP_TEXT:
                continue
            try:
                msg = json.loads(payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                await self.send_json({"type": "err", "detail": f"bad json: {e}"})
                continue
            kind = msg.get("type")
            if kind == "hello":
                await self._hello(msg)
            elif kind == "batch":
                await self._batch(msg)
            elif kind == "eas":
                await self._eas(msg)
            elif kind == "eas_raw":
                await self._eas_raw(msg)
            elif kind == "event":
                await self._event_chunk(msg)
            elif kind == "ping":
                await self.send_json({"type": "ok", "time_ms": now_ms()})
            else:
                await self.send_json({"type": "err", "detail": f"unknown type {kind!r}"})

    async def _hello(self, msg: dict) -> None:
        node = str(msg.get("node", "")).upper()
        if not NODE_RE.match(node):
            await self.send_json({"type": "err", "detail": "node must be 3-5 chars A-Z0-9"})
            return
        try:
            lat, lon, alt = float(msg["lat"]), float(msg["lon"]), float(msg.get("alt", 0.0))
            rate = float(msg.get("rate", 50.0))
            sensitivity = float(msg.get("sensitivity", DEFAULT_SENSITIVITY))
        except (KeyError, TypeError, ValueError) as e:
            await self.send_json({"type": "err", "detail": f"bad hello numbers: {e}"})
            return
        if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]
                and ALT_RANGE[0] <= alt <= ALT_RANGE[1] and RATE_MIN <= rate <= RATE_MAX):
            await self.send_json({"type": "err", "detail": "coordinates/rate out of range"})
            return

        self.node = node
        self.source = f"phone:{node}"
        self.lat, self.lon = lat, lon
        self.axis.reset()                    # a new hello: the previous run's samples are not this one's
        previous = self.server.nodes.get(node)
        if previous is not None and previous is not self:
            previous.close()                 # a node that came back on a new socket: the old one is gone
        self.server.nodes[node] = self
        if self.source not in self.server.ingest.sources:
            self.server.ingest.sources[self.source] = SourceState(self.source, "phone", self.writer.get_extra_info("peername") or "")
        state = self.server.ingest.sources[self.source]
        state.status, state.detail = "running", f"VR.{node}"
        self.state = state

        station_key = ("VR", node)
        registry = self.server.ingest.registry
        self.station = registry.get(station_key)
        if self.station is None:
            channel = Channel("VR", node, "", "HNZ", lat, lon, alt, rate, sensitivity,
                              "ACCELERATION", "phone accelerometer (VREM-S)")
            self.server.ingest._register(channel, self.source)
            self.server.ingest.inventory.add(channel)
            self.server.engine.request_rebuild()
            # _register inserted the engine station into the registry under this key
            self.station = self.server.ingest.registry[station_key]
            self.server.log(f"[phone] station VR.{node} registered "
                            f"({lat:.4f}, {lon:.4f}, {alt:.0f} m, {rate:g} Hz)")
        else:
            self.server.log(f"[phone] VR.{node} re-connected")
        self.last_end_ms = 0
        # "events": this proxy takes the node's records (an older one answers "unknown type")
        await self.send_json({"type": "ok", "station": f"VR.{node}.--.HNZ", "events": True})

    async def _event_chunk(self, msg: dict) -> None:
        """One piece of a record. The pieces are held in memory until the last one arrives, then
        the whole record is written under data/phone_events/<node>/ and acknowledged; anything
        wrong with a piece is answered with the name, so the node can drop it instead of
        sending it forever."""
        if self.node is None:
            await self.send_json({"type": "err", "detail": "send hello first"})
            return
        name = str(msg.get("name", ""))
        try:
            size, seq, count = int(msg["size"]), int(msg["seq"]), int(msg["n"])
            data = base64.b64decode(msg.get("data", ""), validate=True)
        except (KeyError, TypeError, ValueError) as e:
            await self.send_json({"type": "event_rejected", "name": name, "detail": f"bad piece: {e}"})
            return
        if (not EVENT_NAME_RE.match(name) or not 0 < size <= EVENT_MAX_BYTES
                or not 0 < count <= EVENT_MAX_CHUNKS or not 0 <= seq < count or len(data) > EVENT_CHUNK_MAX):
            await self.send_json({"type": "event_rejected", "name": name, "detail": "piece out of bounds"})
            return
        self.server._purge_incoming()
        key = (self.node, name)
        part = self.server.incoming.get(key)
        if part is None:
            if sum(1 for other in self.server.incoming if other[0] == self.node) >= EVENT_MAX_OPEN:
                await self.send_json({"type": "event_rejected", "name": name, "detail": "too many records at once"})
                return
            part = self.server.incoming[key] = {"size": size, "count": count, "chunks": {}, "at": time.monotonic()}
        part["chunks"][seq] = data
        if len(part["chunks"]) < part["count"]:
            return
        blob = b"".join(part["chunks"][i] for i in range(part["count"]))
        del self.server.incoming[key]
        if len(blob) != part["size"]:
            await self.send_json({"type": "event_rejected", "name": name, "detail": "size does not match"})
            return
        try:
            header, records = phone_events.decode(blob)
            path = self.server.events_dir / self.node / name
            path.parent.mkdir(parents=True, exist_ok=True)
            # off the loop: a node's disk write must not hold back the reading of the sources
            await asyncio.get_running_loop().run_in_executor(None, path.write_bytes, blob)
        except Exception as e:  # noqa: BLE001 - one bad record must not hurt the node's stream
            await self.send_json({"type": "event_rejected", "name": name, "detail": f"not a record: {e}"})
            return
        info = phone_events.summary(header, records)
        self.state.dropped["records"] = self.state.dropped.get("records", 0) + 1
        self.server.log(f"[phone] {self.node}: record {name} saved ({info.get('samples')} samples, "
                        f"peak {info.get('peak_m_s2')} m/s^2, reason {header.get('reason')})")
        await self.send_json({"type": "event_saved", "name": name})

    async def _batch(self, msg: dict) -> None:
        if self.station is None:
            await self.send_json({"type": "err", "detail": "send hello first"})
            return
        try:
            start_ms = int(msg["start_ms"])
            rate = float(msg["rate"])
            acc = msg["acc"]
        except (KeyError, TypeError, ValueError) as e:
            await self.send_json({"type": "err", "detail": f"bad batch: {e}"})
            return
        n = len(acc)
        if n < 3 or n % 3 or n > 3 * 60 * 250:
            await self.send_json({"type": "err", "detail": "acc must be a flat 3-axis sample list"})
            return
        if not self.last_end_ms:
            self.last_end_ms = start_ms
        elif start_ms > self.last_end_ms + GAP_MS or start_ms + n // 3 * 1000.0 / max(rate, 1) < self.last_end_ms:
            # a hole bigger than the gap guard, or backwards time: drop, force re-anchor
            self.last_end_ms = 0
            self.axis.reset()
            await self.send_json({"type": "err", "detail": "gap detected - re-anchor on next batch"})
            return
        try:
            arr = np.asarray(acc, dtype=np.float64).reshape(-1, 3)
        except ValueError:
            await self.send_json({"type": "err", "detail": "acc reshape failed"})
            return
        z = arr[:, 2]
        if not np.isfinite(z).all():
            await self.send_json({"type": "err", "detail": "non-finite samples"})
            return
        self.axis.add(start_ms, rate, np.rint(arr).astype(np.int32))
        self.last_end_ms = start_ms + int(len(z) * 1000.0 / max(rate, 1.0))
        self.server.engine.submit(self.station, start_ms, np.int32(np.rint(z)), rate)
        if self.state is not None:
            self.state.records += len(z)
            self.state.bytes += n * 4
            self.state.last_record_ms = now_ms()
            self.state.rate = rate

    def close(self) -> None:
        if self.state is not None and self.state.status == "running":
            self.state.status, self.state.detail = "idle", "disconnected"
        try:
            self.writer.close()
        except Exception:
            pass

    # ------------------------------------------------------------------- EAS
    # Google's Android Earthquake Alerts (SafetyHub) runs its own detector on
    # this region's phones. A rooted phone can read what Google's detector
    # concluded and hand it here: the fastest possible in-country detection
    # line, arriving as archived quakes with source "eas" (the same grey
    # circles the USGS/RaspberryShake catalogues draw, labelled by origin).

    async def _eas(self, msg: dict) -> None:
        """Structured Google EAS alerts: explicit lat/lon/mag/origin per event."""
        events = msg.get("events") or []
        added = 0
        now = now_ms()
        for ev in events:
            if not isinstance(ev, dict):
                continue
            try:
                lat = float(ev["lat"]); lon = float(ev["lon"])
                mag = float(ev.get("mag", 0.0)); origin = int(ev["time_ms"])
                depth = float(ev.get("depth", 10.0))
            except (KeyError, TypeError, ValueError):
                continue
            if origin < now - EAS_KEEP_MS or not (LAT_RANGE[0] <= lat <= LAT_RANGE[1]
                                                  and LON_RANGE[0] <= lon <= LON_RANGE[1]):
                continue
            event_id = str(ev.get("id") or f"eas-{origin}-{lat:.2f}-{lon:.2f}")
            q = ArchivedQuake(
                uuid=str(__import__("uuid").uuid5(EAS_NS, event_id)), lat=lat, lon=lon,
                depth=depth, magnitude=mag, origin=origin, quality=4, final_update=now,
                region=str(ev.get("place") or "Google EAS (phone)"),
                max_pga=get_max_pga(self.server.engine.regions, lat, lon, depth, mag),
                source="eas")
            if q.uuid in self.server.engine.archive.by_uuid:
                continue
            self.server.engine.archive.add(q)
            self.server.engine.fire("archived_add", q)
            added += 1
        if added:
            self.server.log(f"[phone] {self.node}: {added} Google EAS event(s) into the archive")
        await self.send_json({"type": "ok", "eas_added": added})

    async def _eas_raw(self, msg: dict) -> None:
        """Unparsed evidence from a SafetyHub/clearcut store we have not decoded yet.

        CLEARB64 lines carry base64 of Google Play services' own pending
        SeismicDataCollection telemetry (the Earthquake Alerts detector's queue,
        read off the device before Google gets it). They are archived verbatim
        under data/eas/ for protobuf decoding and their double-precision fields
        are logged, since those include the detector's coordinates.
        """
        lines = msg.get("lines") or []
        for line in lines[:80]:
            text = str(line)
            if text.startswith("CLEARB64 "):
                await self._archive_clearcut(text)
                continue
            self.server.log(f"[phone eas:{self.node}] {text[:200]}")
        promoted = 0
        for row in msg.get("rows") or []:
            if not isinstance(row, dict):
                continue
            low = {k.lower(): v for k, v in row.items()}
            try:
                lat = float(low.get("lat") or low.get("latitude"))
                lon = float(low.get("lon") or low.get("longitude"))
                mag = float(low.get("mag") or low.get("magnitude") or 0.0)
                origin = int(float(low.get("time_ms") or low.get("time") or low.get("otime") or 0))
                depth = float(low.get("depth") or 10.0)
            except (TypeError, ValueError):
                continue
            if origin < now_ms() - EAS_KEEP_MS:
                continue
            event_id = str(low.get("id") or f"eas-{origin}-{lat:.2f}-{lon:.2f}")
            q = ArchivedQuake(
                uuid=str(__import__("uuid").uuid5(EAS_NS, event_id)), lat=lat, lon=lon,
                depth=depth, magnitude=mag, origin=origin, quality=4,
                final_update=now_ms(), region="Google EAS (phone)",
                max_pga=get_max_pga(self.server.engine.regions, lat, lon, depth, mag), source="eas")
            if q.uuid not in self.server.engine.archive.by_uuid:
                self.server.engine.archive.add(q)
                self.server.engine.fire("archived_add", q)
                promoted += 1
        if promoted:
            self.server.log(f"[phone] {self.node}: {promoted} EAS row(s) promoted to the archive")
        await self.send_json({"type": "ok", "promoted": promoted})

    async def _archive_clearcut(self, text: str) -> None:
        import base64 as _b64
        out_dir = Path(self.server.cfg.get("_root", ".")) / "data" / "eas"
        out_dir.mkdir(parents=True, exist_ok=True)
        name = "?"
        declared = -1
        blob = b""
        try:
            with open(out_dir / "received.log", "a") as fh:
                fh.write(f"frame: {text[:60]} (total {len(text)} chars)\n")
            # line: "CLEARB64 <name> [len=<N> recv=<M>] <base64>" — the base64
            # itself never contains spaces, so it is everything after the last
            # whitespace-separated metadata token
            parts = text.split(" ")
            name = parts[1]
            declared = -1
            b64_start = 2
            if parts[2].startswith("len="):
                declared = int(parts[2].split("=")[1])
                b64_start = 4 if parts[3].startswith("recv=") else 3
            b64 = "".join(parts[b64_start:])
            blob = _b64.b64decode(b64)
        except Exception as e:
            with open(out_dir / "received.log", "a") as fh:
                fh.write(f"decode failed for {name}: {type(e).__name__}: {e}\n")
            self.server.log(f"[phone eas] clearcut decode failed: {e}")
            return
        out = out_dir / name
        # always overwrite: the device appends to its queue files, so the
        # newest harvest is strictly more complete than a previous one
        out.write_bytes(blob)
        with open(out_dir / "received.log", "a") as fh:
            fh.write(f"{name}: declared={declared} decoded={len(blob)}\n")
        # the doubles in these protobufs are the detector's own numbers
        # (coordinates, magnitudes): log the plausible ones for schema tuning
        entries = blob.count(b"SeismicDataCollection")
        doubles = []
        for off in range(0, len(blob) - 8):
            v = struct.unpack("<d", blob[off:off + 8])[0]
            if math.isfinite(v) and 1e-4 < abs(v) < 1e6:
                # only keep values that look like coordinates/magnitudes
                if 25 <= v <= 50 or -85 <= v <= -55 or 1 <= v <= 10:
                    doubles.append(round(v, 4))
        self.server.log(f"[phone eas] clearcut {name}: {len(blob)} B, "
                        f"{entries} SeismicDataCollection, doubles: {doubles[:16]}")


class PhoneServer:
    """Accepts VREM-S node connections on its own port, next to the dashboard."""

    def __init__(self, engine, ingest, config: dict, log=lambda m: print(m, flush=True)):
        self.engine = engine
        self.ingest = ingest
        self.cfg = dict(config.get("phone", {}))
        self.log = log
        self.host = str(self.cfg.get("host", "127.0.0.1"))
        self.port = int(self.cfg.get("port", 8721))
        self._server: asyncio.AbstractServer | None = None
        self.nodes: dict[str, _PhoneConnection] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.events_dir = Path(config.get("_root", ".")) / "data" / "phone_events"
        self.incoming: dict = {}       # (node, name) -> the pieces of a record that is still arriving
        self.e3ws = E3wsFastPath(engine, self, config.get("e3ws", {}), log) \
            if config.get("e3ws", {}).get("enabled") else None

    async def start(self) -> None:
        if not self.cfg.get("enabled", True):
            self.log("[phone] disabled by config")
            return
        self.loop = asyncio.get_running_loop()
        self._server = await asyncio.start_server(self._on_connect, self.host, self.port)
        self.log(f"[phone] node ingest on ws://{self.host}:{self.port}/ (net VR, channel HNZ); "
                 f"records under {self.events_dir}")

    def _purge_incoming(self) -> None:
        cutoff = time.monotonic() - EVENT_INCOMING_S
        for key, part in list(self.incoming.items()):
            if part["at"] < cutoff:
                del self.incoming[key]

    # --------------------------------------------------------------- records
    def on_engine_event(self, kind: str, payload) -> None:
        """Called in the engine thread. Asks the nodes that may be feeling it to write a record:
        the picker saw a P wave on that very node, or a cluster or an earthquake came up near
        it. An M4.6 under Caracas on 2026-12-10 left nothing behind but the live stream; with
        three stations alive within 300 km the network's first solution took 105 s, and the
        seconds that matter are the first ten."""
        loop = self.loop
        if loop is None:
            return
        try:
            asks = []
            if kind == "station_pick":
                station = payload.st
                conn = self.nodes.get(station.sta) if station is not None else None
                if conn is not None:
                    asks.append((conn, {"type": "trigger", "reason": "pick", "t_ms": int(payload.start)}))
                    if self.e3ws is not None:
                        self.e3ws.pick(conn, payload)
            elif kind in ("cluster_create", "cluster_level_up"):
                cluster = payload
                for conn in list(self.nodes.values()):
                    distance = gcd(cluster.anchor_lat, cluster.anchor_lon, conn.lat, conn.lon)
                    if distance <= TRIGGER_CLUSTER_KM:
                        asks.append((conn, {"type": "trigger", "reason": "cluster", "level": int(cluster.level),
                                           "dist_km": round(distance, 1)}))
            elif kind in ("quake_create", "quake_update"):
                quake = payload[0] if kind == "quake_update" else payload
                for conn in list(self.nodes.values()):
                    distance = gcd(quake.lat, quake.lon, conn.lat, conn.lon)
                    if distance <= TRIGGER_QUAKE_KM or (distance <= TRIGGER_BIG_KM and quake.mag >= TRIGGER_BIG_MAG):
                        asks.append((conn, {"type": "trigger", "reason": "quake", "mag": round(quake.mag, 2),
                                           "depth": round(float(quake.depth), 1), "origin": int(quake.origin),
                                           "dist_km": round(distance, 1)}))
        except Exception as e:  # noqa: BLE001 - a trigger is a courtesy to the node, never more
            self.log(f"[phone] trigger ({kind}) not sent: {e!r}")
            return
        for conn, message in asks:
            loop.call_soon_threadsafe(self._ask, conn, message)

    def _ask(self, conn: _PhoneConnection, message: dict, force: bool = False) -> None:
        asyncio.ensure_future(self._send_trigger(conn, message, force))

    async def _send_trigger(self, conn: _PhoneConnection, message: dict, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - conn.last_trigger < TRIGGER_QUIET_S:
            return                               # a record is already being written
        conn.last_trigger = now
        try:
            await conn.send_json(message)
            self.log(f"[phone] {conn.node}: asked to record ({message.get('reason')})")
        except (OSError, RuntimeError) as e:
            self.log(f"[phone] {conn.node}: could not ask to record: {e!r}")

    def trigger(self, node: str, message: dict) -> bool:
        """Ask a node to record from outside the engine (the dashboard, a test)."""
        conn = self.nodes.get(node)
        if conn is None or self.loop is None:
            return False
        self.loop.call_soon_threadsafe(self._ask, conn, message, True)
        return True

    def records(self, limit: int = 40) -> list[dict]:
        """The records kept, newest first: node, name, size, time."""
        rows = []
        if self.events_dir.is_dir():
            for path in self.events_dir.glob("*/*"):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                rows.append({"node": path.parent.name, "name": path.name, "bytes": stat.st_size,
                             "modified_ms": int(stat.st_mtime * 1000)})
        rows.sort(key=lambda row: -row["modified_ms"])
        return rows[:limit]

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = writer.get_extra_info("peername")
        conn = _PhoneConnection(self, reader, writer)
        try:
            await conn.accept()
        except (_ProtocolError, asyncio.TimeoutError, OSError, asyncio.IncompleteReadError):
            writer.close()
            return
        try:
            await conn.run()
        except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError):
            pass
        except Exception as e:                        # a bad node must not hurt the proxy
            self.log(f"[phone] connection {peer} failed: {type(e).__name__}: {e}")
        finally:
            if conn.node and self.nodes.get(conn.node) is conn:
                del self.nodes[conn.node]
            conn.close()
