"""Client of RaspberryShake's CAPS server (data in near real time over WebSocket, port 443).

The SeedLink port of data.raspberryshake.org (18000) is blocked on some networks; the CAPS
endpoint is not. After `hello` and `auth`, `info streams` lists every channel with the time of its
last record, and

    begin request
    time YYYY,MM,dd,HH,mm,ss:
    stream add AM.STA.LOC.CHA
    ...
    end

streams those channels from that time onwards (an open end). The records arrive in binary
messages of back-to-back frames [int16 id][int32 length][miniSEED record].

    client = CapsClient()
    await client.connect()
    live = await client.streams()
    await client.subscribe(names, start_ms)
    async for record in client.records():
        ...

Terms of the service: personal use, no redistribution of the real-time data ("Data powered by
Raspberry Shake").
"""
from __future__ import annotations

import asyncio
import json
import struct
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

from .ws import OP_BINARY, OP_CLOSE, OP_TEXT, WebSocketClient, WebSocketError

DEFAULT_URL = "wss://data.raspberryshake.org/caps/"
DEFAULT_USER, DEFAULT_PASSWORD = "swarm", "ujHsN9qbYiTAx69H"     # the public Swarm credentials


class CapsClient:
    def __init__(self, url: str = DEFAULT_URL, user: str | None = None, password: str | None = None,
                 timeout: float = 30.0):
        parsed = urlparse(url or DEFAULT_URL)
        self.host = parsed.hostname or "data.raspberryshake.org"
        self.port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        self.path = parsed.path or "/caps/"
        self.user = user or DEFAULT_USER           # the public Swarm credentials when none are given
        self.password = password or DEFAULT_PASSWORD
        self.timeout = timeout
        self.ws: WebSocketClient | None = None
        self.ids: dict[int, str] = {}            # request id -> stream name

    async def connect(self) -> str:
        self.ws = WebSocketClient(self.host, self.port, self.path, tls=self.port != 80,
                                  subprotocols=["caps"], user=self.user, password=self.password,
                                  timeout=self.timeout)
        await self.ws.connect()
        await self.ws.send("hello")
        opcode, data = await self.ws.recv()
        await self.ws.send(f"auth {self.user} {self.password}")
        return data.decode("utf-8", "replace") if opcode == OP_TEXT else ""

    async def close(self) -> None:
        if self.ws is not None:
            try:
                await self.ws.send("bye")
            except Exception:  # noqa: BLE001
                pass
            await self.ws.close()
            self.ws = None

    async def streams(self) -> dict[str, tuple[int, int]]:
        """Stream name -> (time of the first record, time of the last one), both epoch ms. Earlier
        replies (the authentication's) are skipped."""
        await self.ws.send("info streams")
        while True:
            opcode, data = await self.ws.recv()
            if opcode == OP_CLOSE:
                raise WebSocketError(f"CAPS refused the stream list: {data[:160]!r}")
            if opcode != OP_TEXT:
                continue
            try:
                message = json.loads(data)
            except ValueError:
                continue
            if "STREAMS" in message:
                return {name: (int(span[0]), int(span[1])) for name, span in message["STREAMS"].items()
                        if len(span) >= 2}
            if str(message.get("STATUS", {}).get("MSG", "")).upper().startswith("ERROR"):
                raise WebSocketError(f"CAPS: {data[:160]!r}")

    async def subscribe(self, names: list[str], start_ms: int) -> None:
        """Stream the given channels from start_ms on."""
        start = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
        block = f"begin request\ntime {start.strftime('%Y,%m,%d,%H,%M,%S')}:\n"
        block += "".join(f"stream add {name}\n" for name in names) + "end"
        await self.ws.send(block)

    async def records(self, idle: float | None = None):
        """miniSEED records as they arrive; ends with WebSocketError when the connection is lost or,
        with ``idle``, when no *record* has come for that many seconds.

        Idleness is counted in records, not in messages. The socket of a paused stream stays
        busy with frames that carry no record, and a watchdog that only waited for silence
        watched one such connection for twenty minutes while it said "running"."""
        last = time.monotonic()
        while True:
            try:
                if idle is None:
                    opcode, data = await self.ws.recv()
                else:
                    left = idle - (time.monotonic() - last)
                    if left <= 0:
                        raise WebSocketError(f"no record from CAPS for {idle:.0f} s")
                    opcode, data = await asyncio.wait_for(self.ws.recv(), left)
            except asyncio.TimeoutError:
                raise WebSocketError(f"no record from CAPS for {idle:.0f} s") from None
            if opcode == OP_CLOSE:
                raise WebSocketError("CAPS closed the connection")
            if opcode == OP_TEXT:
                text = data.decode("utf-8", "replace")
                try:
                    message = json.loads(text)
                except ValueError:
                    continue
                if "REQUESTS" in message:
                    request = message["REQUESTS"]
                    self.ids[int(request["ID"])] = request.get("SID", "")
                elif message.get("STATUS", {}).get("MSG", "").upper().startswith("ERROR"):
                    raise WebSocketError(f"CAPS: {text[:200]}")
                continue
            if opcode != OP_BINARY:
                continue
            offset = 0
            while offset + 6 <= len(data):
                _identifier, length = struct.unpack_from("<hi", data, offset)
                if length <= 0 or offset + 6 + length > len(data):
                    break
                yield data[offset + 6: offset + 6 + length]
                last = time.monotonic()
                offset += 6 + length


def caps_time(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y,%m,%d,%H,%M,%S")


def now_ms() -> int:
    return int(time.time() * 1000)
