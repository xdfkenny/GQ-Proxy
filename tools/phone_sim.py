"""Fake VREM-S phone node: registers and streams batches like the real app.

    python tools/phone_sim.py [host] [port] [NODE] [seconds]

Streams a plausible 50 Hz vertical signal (quiet noise with occasional
detections, both far below and above the engine's P-wave thresholds), so the
ingest path - hello, registration, batch accounting, engine submission - can
be exercised without an Android device.
"""
from __future__ import annotations

import json
import math
import socket
import sys
import time

HOST = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
PORT = int(sys.argv[2] if len(sys.argv) > 2 else 8721)
NODE = (sys.argv[3] if len(sys.argv) > 3 else "TEST1").upper()
SECONDS = float(sys.argv[4] if len(sys.argv) > 4 else 30)

RATE = 50
MS = 1000 // RATE            # 20 ms per sample
SCALE = 1_000_000            # micro-m/s^2 counts


def ws_connect(host: str, port: int) -> socket.socket:
    s = socket.create_connection((host, port), timeout=15)
    key = "dGhlIHNhbXBsZSBub25jZQ=="          # any 16-byte-base64; value irrelevant
    s.sendall((f"GET / HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
               "Sec-WebSocket-Version: 13\r\n\r\n").encode())
    resp = b""
    while b"\r\n\r\n" not in resp:
        c = s.recv(4096)
        if not c:
            raise SystemExit("closed during handshake")
        resp += c
    if b"101" not in resp.split(b"\r\n", 1)[0]:
        raise SystemExit(f"handshake refused: {resp[:200]!r}")
    return s


def ws_send(s: socket.socket, text: str) -> None:
    payload = text.encode()
    head = bytearray([0x81])
    n = len(payload)
    mask = b"\x00\x00\x00\x00"                 # zero mask is legal and simplest
    if n < 126:
        head.append(0x80 | n)
    elif n < 65536:
        head += bytes([0x80 | 126]) + n.to_bytes(2, "big")
    else:
        head += bytes([0x80 | 127]) + n.to_bytes(8, "big")
    s.sendall(bytes(head) + mask + payload)


def ws_recv(s: socket.socket, timeout: float = 5.0) -> str:
    s.settimeout(timeout)
    hdr = s.recv(2)
    if len(hdr) < 2:
        return ""
    n = hdr[1] & 0x7F
    if n == 126:
        n = int.from_bytes(s.recv(2), "big")
    elif n == 127:
        n = int.from_bytes(s.recv(8), "big")
    data = b""
    while len(data) < n:
        c = s.recv(n - len(data))
        if not c:
            break
        data += c
    return data.decode("utf-8", "replace")


def main() -> None:
    s = ws_connect(HOST, PORT)
    hello = {"type": "hello", "node": NODE, "lat": 10.483, "lon": -66.885, "alt": 900.0,
             "rate": RATE, "sensitivity": SCALE}
    ws_send(s, json.dumps(hello))
    reply = ws_recv(s)
    print("hello ->", reply)

    start_ms = int(time.time() * 1000)
    t0 = time.time()
    sent_batches = 0
    while time.time() - t0 < SECONDS:
        base = start_ms + sent_batches * 50 * MS
        acc = []
        for i in range(50):
            t = (sent_batches * 50 + i) * MS / 1000.0
            # quiet microseism plus a synthetic shake every 15 s (a window of
            # ~2 s of strong motion, like an S-wave arriving)
            level = 300_000
            if 15 <= t % 20 < 17:
                level = 4_000_000
            z = level * 0.05 * math.sin(2 * math.pi * 1.2 * t) \
                + level * math.sin(2 * math.pi * 6.0 * t) * (0.05 if 15 <= t % 20 < 17 else 0.01)
            acc += [int(50_000 * math.sin(t)), int(-30_000 * math.cos(t)), int(round(z))]
        ws_send(s, json.dumps({"type": "batch", "start_ms": base, "rate": RATE, "n": 50, "acc": acc}))
        sent_batches += 1
        # read any server reply without blocking the stream
        s.settimeout(0)
        try:
            while True:
                reply = ws_recv(s, 0.05)
                if not reply:
                    break
                if "err" in reply:
                    print("server:", reply)
        except (socket.timeout, OSError):
            pass
        time.sleep(MS / 1000.0)
    s.close()
    print(f"sent {sent_batches} batches ({sent_batches * 50} samples) over {SECONDS:.0f}s")


if __name__ == "__main__":
    main()
