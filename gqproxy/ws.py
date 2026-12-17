"""Minimal RFC 6455 WebSocket client (stdlib + asyncio only).

Supports what the proxy needs: text/binary frames, fragmentation, ping/pong,
close handshake, TLS, basic-auth via the Authorization header and subprotocols.
"""
from __future__ import annotations

import asyncio
import base64
import os
import ssl
import struct

OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA


class WebSocketError(Exception):
    pass


class WebSocketClient:
    def __init__(self, host: str, port: int = 443, path: str = "/", *, tls: bool = True,
                 headers: dict | None = None, subprotocols: list[str] | None = None,
                 user: str | None = None, password: str | None = None, timeout: float = 20.0):
        self.host, self.port, self.path, self.tls = host, port, path, tls
        self.headers = dict(headers or {})
        self.subprotocols = list(subprotocols or [])
        if user is not None:
            tok = base64.b64encode(f"{user}:{password or ''}".encode()).decode()
            self.headers["Authorization"] = f"Basic {tok}"
        self.timeout = timeout
        self.protocol: str | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._send_lock = asyncio.Lock()
        self.closed = False

    async def connect(self) -> None:
        ctx = ssl.create_default_context() if self.tls else None
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, ssl=ctx, server_hostname=self.host if self.tls else None),
            self.timeout)
        self._reader, self._writer = reader, writer
        key = base64.b64encode(os.urandom(16)).decode()
        lines = [f"GET {self.path} HTTP/1.1", f"Host: {self.host}" + ("" if self.tls and self.port == 443 else f":{self.port}"),
                 "Upgrade: websocket", "Connection: Upgrade",
                 f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"]
        if self.subprotocols:
            lines.append("Sec-WebSocket-Protocol: " + ", ".join(self.subprotocols))
        for k, v in self.headers.items():
            lines.append(f"{k}: {v}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
        await asyncio.wait_for(writer.drain(), self.timeout)
        status = (await asyncio.wait_for(reader.readline(), self.timeout)).decode("latin-1")
        if " 101 " not in status:
            body = await reader.read(2000)
            writer.close()
            raise WebSocketError(f"upgrade refused: {status.strip()} {body[:200]!r}")
        while True:
            line = (await asyncio.wait_for(reader.readline(), self.timeout)).decode("latin-1")
            if line in ("\r\n", "\n", ""):
                break
            k, _, v = line.partition(":")
            if k.strip().lower() == "sec-websocket-protocol":
                self.protocol = v.strip()
        if self.subprotocols and self.protocol not in self.subprotocols:
            raise WebSocketError(f"server picked unsupported subprotocol {self.protocol!r}")

    # ------------------------------------------------------------------ send
    def _frame(self, opcode: int, payload: bytes, fin: bool = True) -> bytes:
        b0 = (0x80 if fin else 0) | opcode
        n = len(payload)
        mask = os.urandom(4)
        if n < 126:
            head = struct.pack("!BB", b0, 0x80 | n)
        elif n < 65536:
            head = struct.pack("!BBH", b0, 0x80 | 126, n)
        else:
            head = struct.pack("!BBQ", b0, 0x80 | 127, n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return head + mask + masked

    async def _send_raw(self, opcode: int, payload: bytes) -> None:
        if self.closed or self._writer is None:
            raise WebSocketError("socket closed")
        async with self._send_lock:
            try:
                self._writer.write(self._frame(opcode, payload))
                await asyncio.wait_for(self._writer.drain(), self.timeout)
            except OSError as e:
                self.closed = True
                raise WebSocketError(f"send failed: {e}") from None

    async def send(self, data) -> None:
        if isinstance(data, str):
            await self._send_raw(OP_TEXT, data.encode())
        else:
            await self._send_raw(OP_BINARY, bytes(data))

    # ------------------------------------------------------------------ recv
    async def _read(self, n: int) -> bytes:
        return await asyncio.wait_for(self._reader.readexactly(n), self.timeout)

    async def recv(self, timeout: float | None = None) -> tuple[int, bytes]:
        """Next data message as (opcode, payload). Transparently answers pings."""
        old = self.timeout
        if timeout is not None:
            self.timeout = timeout
        try:
            opcode, buf = None, bytearray()
            while True:
                if self.closed or self._reader is None:
                    raise WebSocketError("socket closed")
                try:
                    b0, b1 = await self._read(2)
                except (asyncio.IncompleteReadError, OSError):
                    # on Windows a dropped connection often surfaces as OSError(22)
                    self.closed = True
                    raise WebSocketError("connection lost") from None
                fin, op = b0 & 0x80, b0 & 0x0F
                masked, n = b1 & 0x80, b1 & 0x7F
                if n == 126:
                    n = struct.unpack("!H", await self._read(2))[0]
                elif n == 127:
                    n = struct.unpack("!Q", await self._read(8))[0]
                if masked:
                    await self._read(4)
                payload = await self._read(n) if n else b""
                if op == OP_PING:
                    await self._send_raw(OP_PONG, payload)
                    continue
                if op == OP_PONG:
                    continue
                if op == OP_CLOSE:
                    self.closed = True
                    try:
                        await self._send_raw(OP_CLOSE, payload[:2])
                    except Exception:
                        pass
                    return (OP_CLOSE, payload)
                if op in (OP_TEXT, OP_BINARY, OP_CONT):
                    if op != OP_CONT:
                        opcode = op
                    buf += payload
                    if fin:
                        return (opcode, bytes(buf))
                    continue
        except asyncio.TimeoutError:
            raise
        finally:
            self.timeout = old

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self._writer is not None:
                code = struct.pack("!H", 1000)
                self._writer.write(self._frame(OP_CLOSE, code))
                await asyncio.wait_for(self._writer.drain(), 5)
                self._writer.close()
        except Exception:
            pass
