"""Phone records on the proxy: a node's record arrives in pieces, is written whole and
acknowledged; a pick or a quake near a node makes the proxy ask it to record.

Run:  python tests/test_phone_events.py
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy import phone_events  # noqa: E402
from gqproxy.phone_server import PhoneServer  # noqa: E402

FAILED = []


def check(cond: bool, what: str) -> None:
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        FAILED.append(what)


class Registry(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class Inventory:
    def add(self, channel) -> None:
        pass


class Ingest:
    def __init__(self):
        self.sources = {}
        self.registry = Registry()
        self.inventory = Inventory()

    def _register(self, channel, source) -> None:
        self.registry[(channel.net, channel.sta)] = f"station {channel.sta}"


class Station:
    net, sta = "VR", "HOME1"

    def __init__(self):
        self.lat, self.lon = 10.48, -66.88


class Engine:
    def __init__(self):
        self.regions = None
        self.requests = 0

    def request_rebuild(self) -> None:
        self.requests += 1

    def submit(self, *args) -> None:
        pass


class FiringEngine(Engine):
    """An engine that also records what the fast path publishes."""

    def __init__(self):
        super().__init__()
        self.fired = []

    def fire(self, kind, payload) -> None:
        self.fired.append((kind, payload))


# ---------------------------------------------------------------- a tiny client (asyncio, on the same loop as the server)
async def ws_connect(port: int):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    key = "dGhlIHNhbXBsZSBub25jZQ=="
    lines = [f"GET / HTTP/1.1", f"Host: 127.0.0.1:{port}", "Upgrade: websocket", "Connection: Upgrade",
             f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13", "", ""]
    writer.write("\r\n".join(lines).encode())
    await writer.drain()
    resp = b""
    while b"\r\n\r\n" not in resp:
        resp += await asyncio.wait_for(reader.read(4096), 10)
    assert b" 101 " in resp.split(b"\r\n")[0], resp[:200]
    return reader, writer


async def ws_send(writer, text: str) -> None:
    payload = text.encode()
    mask = os.urandom(4)
    head = bytes([0x81])
    n = len(payload)
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 65536:
        head += bytes([0x80 | 126]) + struct.pack("!H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack("!Q", n)
    writer.write(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
    await writer.drain()


async def ws_recv(reader) -> dict:
    async def exact(n: int) -> bytes:
        return await asyncio.wait_for(reader.readexactly(n), 10)
    b0, b1 = await exact(2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack("!H", await exact(2))[0]
    elif n == 127:
        n = struct.unpack("!Q", await exact(8))[0]
    masked, data = b1 & 0x80, await exact(n)
    if masked:
        mask = await exact(4)
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    assert b0 & 0x0F == 1, "a text frame"
    return json.loads(data.decode())


async def nothing(reader) -> None:
    """Give the loop time to deliver, then make sure the server sent nothing."""
    await asyncio.sleep(0.1)
    try:
        await asyncio.wait_for(reader.read(1), 0.3)
    except asyncio.TimeoutError:
        return
    raise AssertionError("the server sent a message it should not have")


def record(node: str, reason: str, samples: int = 300) -> tuple[dict, np.ndarray]:
    """Half a minute of a 50 Hz signal with a shake in the middle, in the record's units."""
    t0 = 1_793_000_000_000
    t = t0 + np.arange(samples) * 20
    burst = np.exp(-((np.arange(samples) - samples // 2) / 12.0) ** 2)
    wave = np.sin(np.arange(samples) * 0.9) * burst
    x = np.rint((wave * 1.5) * phone_events.SCALE).astype(np.int64)        # 1.5 m/s^2 of shaking
    y = np.zeros(samples, dtype=np.int64)
    z = np.full(samples, int(9.81 * phone_events.SCALE), dtype=np.int64)
    header = {"node": node, "lat": 10.48, "lon": -66.88, "trigger_ms": int(t0 + samples // 2 * 20),
              "reason": reason, "rate": 50, "n": samples, "pre_ms": 3000, "post_ms": 3000, "app": "test"}
    return header, np.column_stack((t, x, y, z))


async def send_record(writer, header: dict, data: np.ndarray, name: str, piece: int = 12_000) -> int:
    blob = phone_events.encode(header, data)
    count = (len(blob) + piece - 1) // piece
    for seq in range(count):
        chunk = blob[seq * piece:(seq + 1) * piece]
        await ws_send(writer, json.dumps({"type": "event", "name": name, "size": len(blob), "seq": seq, "n": count,
                                         "data": base64.b64encode(chunk).decode()}))
    return count


async def scenario(root: str) -> None:
    lines = []
    server = PhoneServer(Engine(), Ingest(), {"phone": {"host": "127.0.0.1", "port": 0}, "_root": root},
                         log=lines.append)
    await server.start()
    port = server._server.sockets[0].getsockname()[1]
    reader, writer = await ws_connect(port)
    await ws_send(writer, json.dumps({"type": "hello", "node": "HOME1", "lat": 10.48, "lon": -66.88, "alt": 900, "rate": 50}))
    hello = await ws_recv(reader)
    check(hello.get("type") == "ok" and hello.get("events") is True, "the hello says this proxy takes records")

    header, data = record("HOME1", "shake")
    name = "E_HOME1_20261210_172123_123_shake.vrev"
    await send_record(writer, header, data, name)
    answer = await ws_recv(reader)
    saved = Path(root) / "data" / "phone_events" / "HOME1" / name
    check(answer == {"type": "event_saved", "name": name} and saved.exists(), "a record in pieces is written whole and acknowledged")
    back_header, back_data = phone_events.read(saved)
    check(all(np.array_equal(back_data[k], data[:, i]) for i, k in enumerate("txyz")), "what comes back is what was sent")
    info = phone_events.summary(back_header, back_data)
    check(1.0 < info["peak_m_s2"] < 2.0 and abs(info["peak_after_trigger_ms"]) <= 40 and 45 < info["rate"] < 55,
          f"the summary reads the shake (peak {info['peak_m_s2']} m/s^2, {info['peak_after_trigger_ms']} ms after the trigger, {info['rate']} Hz)")
    check(any("record E_HOME1" in line for line in lines), "and says so in the log")

    await ws_send(writer, json.dumps({"type": "event", "name": "../evil", "size": 10, "seq": 0, "n": 1, "data": "AAAA"}))
    answer = await ws_recv(reader)
    check(answer.get("type") == "event_rejected", "a name that leaves its folder is refused")
    await ws_send(writer, json.dumps({"type": "event", "name": "E_bad.vrev", "size": 9999, "seq": 0, "n": 1, "data": base64.b64encode(b"12345678").decode()}))
    answer = await ws_recv(reader)
    check(answer.get("type") == "event_rejected" and "size" in answer.get("detail", ""), "a record whose size does not match is refused")

    # the engine's thread asks: the picker saw a P wave on this node
    class Pick:
        st = Station()
        start = 1_793_000_000_000
    server.on_engine_event("station_pick", Pick())
    await asyncio.sleep(0.05)
    trigger = await ws_recv(reader)
    check(trigger.get("type") == "trigger" and trigger.get("reason") == "pick" and trigger.get("t_ms") == Pick.start,
          "a pick on the node reaches it as a trigger")

    class Quake:
        lat, lon, depth, origin, mag = 10.70, -66.70, 10.0, Pick.start, 4.6

    # a quake right after the pick: the node is already recording, so nothing more is sent
    server.on_engine_event("quake_create", Quake())
    server.on_engine_event("quake_update", (Quake(), None))
    await nothing(reader)
    check(True, "a quake that follows a pick within the quiet period sends no second ask")

    # later, the quiet period over: the same quake asks once for the two events
    server.nodes["HOME1"].last_trigger = 0.0
    server.on_engine_event("quake_create", Quake())
    server.on_engine_event("quake_update", (Quake(), None))
    trigger = await ws_recv(reader)
    check(trigger.get("reason") == "quake" and trigger.get("mag") == 4.6 and 25 < trigger.get("dist_km", 0) < 40,
          f"a quake within 300 km asks for a record, once ({trigger})")
    await nothing(reader)

    class Far:
        lat, lon, depth, origin, mag = -30.0, -70.0, 10.0, Pick.start, 4.0
    server.nodes["HOME1"].last_trigger = 0.0
    quiet = server.nodes["HOME1"].last_trigger
    server.on_engine_event("quake_create", Far())
    server.on_engine_event("cluster_create", type("C", (), {"anchor_lat": 60.0, "anchor_lon": 20.0, "level": 1})())
    await nothing(reader)
    check(server.nodes["HOME1"].last_trigger == quiet, "a small quake 3,000 km away, or a cluster far away, does not")

    listed = server.records()
    check(listed and listed[0]["name"] == name and listed[0]["node"] == "HOME1", "the record is listed newest first")
    check(server.trigger("NOPE", {"type": "trigger"}) is False, "asking a node that is not there fails cleanly")
    writer.close()
    server._server.close()
    await server._server.wait_closed()


class Sidecar(BaseHTTPRequestHandler):
    """Stands in for the E3WS service: answers every /source with a fixed earthquake."""

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        answer = {"magnitude": 4.6, "distance_km": 55.0, "depth_km": 20.0, "baz_deg": -30.0,
                  "lat": 10.9, "lon": -66.5, "p_ms": request["p_ms"], "pick_prob": 0.3, "took_ms": 50}
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


async def scenario_e3ws(root: str) -> None:
    """A phone pick goes through the ring and the E3WS path and comes back as a candidate."""
    lines = []
    engine = FiringEngine()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Sidecar)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        config = {"phone": {"host": "127.0.0.1", "port": 0},
                  "e3ws": {"enabled": True, "url": f"http://127.0.0.1:{httpd.server_address[1]}/source",
                           "min_magnitude": 3.0, "max_wait_s": 2.0, "timeout_s": 5.0},
                  "_root": root}
        server = PhoneServer(engine, Ingest(), config, log=lines.append)
        await server.start()
        port = server._server.sockets[0].getsockname()[1]
        reader, writer = await ws_connect(port)
        now = int(time.time() * 1000)
        await ws_send(writer, json.dumps({"type": "hello", "node": "HOME1", "lat": 10.48, "lon": -66.88,
                                          "alt": 900, "rate": 100}))
        await ws_recv(reader)
        n = 1600                                   # 16 s at 100 Hz: covers P-10 s .. P+5 s for P = now-6 s
        acc = [0] * (n * 3)
        await ws_send(writer, json.dumps({"type": "batch", "start_ms": now - 16000, "rate": 100, "n": n, "acc": acc}))
        await asyncio.sleep(0.1)

        class Pick:
            st = Station()
            p_wave = now - 6000
            start = now - 6000

        server.on_engine_event("station_pick", Pick())
        for _ in range(30):
            if engine.fired:
                break
            await asyncio.sleep(0.1)
        check(bool(engine.fired), "a phone pick reaches the E3WS path and comes back as a candidate")
        if engine.fired:
            kind, candidate = engine.fired[0]
            check(kind == "cluster_level_up" and abs(candidate.anchor_lat - 10.9) < 1e-9
                  and abs(candidate.anchor_lon + 66.5) < 1e-9, "the candidate is at the sidecar's epicenter")
        writer.close()
        server._server.close()
        await server._server.wait_closed()
    finally:
        httpd.shutdown()
        httpd.server_close()


def main() -> int:
    print("--- the file of a record ---")
    header, data = record("T1", "test")
    blob = phone_events.encode(header, data)
    back_header, back_data = phone_events.decode(blob)
    check(back_header == header and len(back_data) == len(data) and int(back_data["t"][7]) == int(data[7, 0]),
          f"round trip of {len(blob):,} bytes")
    try:
        phone_events.decode(b"not this")
        check(False, "something else is refused")
    except ValueError:
        check(True, "something else is refused")
    print("--- a node, the proxy and the engine's thread ---")
    with tempfile.TemporaryDirectory(prefix="gqphone-") as root:
        asyncio.run(scenario(root))
    print("--- a phone pick and the E3WS fast path ---")
    with tempfile.TemporaryDirectory(prefix="gqphone-") as root:
        asyncio.run(scenario_e3ws(root))
    print("RESULT:", "PASS" if not FAILED else f"FAIL ({len(FAILED)} failed)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
