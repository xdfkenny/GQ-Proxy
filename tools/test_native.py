"""End-to-end test of the native protocol server with the real GlobalQuake client classes.

Starts the engine with one synthetic station, runs the native server on a free port, and drives it
with a Java client built from the client's own classes (tmp/gq112_jar): handshake, station list,
intensity updates, earthquake and archive lists, and a station monitor whose records the Java side
decodes with ObjectInputStream — the same code path the real client uses.

Usage: python tools/test_native.py
"""
from __future__ import annotations

import asyncio
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.engine import Engine, EngineThread  # noqa: E402
from gqproxy.ingest import MonitorCache  # noqa: E402
from gqproxy.nativeserver import NativeServer  # noqa: E402

PORT = 38123
JAVA_CLIENT = ROOT / "tools" / "gqjava" / "NativeTestClient.java"
NET, STA, CHA, LOC = "AM", "R1818", "EHZ", "00"


def mini_record(start_ms: int, samples: np.ndarray) -> bytes:
    """A small INT16 miniSEED record: valid for the client's decoder and trivial to build."""
    from datetime import datetime, timezone
    moment = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
    day = (moment - moment.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)).days + 1
    header = bytearray(48)
    header[0:6] = b"%06d" % (start_ms % 1_000_000)
    header[6:7] = b"D"
    header[8:13] = f"{STA:<5}".encode()
    header[13:15] = LOC.encode()
    header[15:18] = CHA.encode()
    header[18:20] = NET.encode()
    struct.pack_into(">HHBBBBH", header, 20, moment.year, day, moment.hour, moment.minute, moment.second, 0,
                     int(moment.microsecond / 100))
    struct.pack_into(">H", header, 30, len(samples))
    struct.pack_into(">hh", header, 32, 100, 1)
    header[39] = 1
    struct.pack_into(">HH", header, 44, 64, 48)
    blockette = bytearray(8)
    blockette[0:2] = bytes([10, 0])
    blockette[4] = 1                 # INT16 encoding
    blockette[5] = 1                 # big endian
    blockette[6] = 9                 # 512-byte records
    clipped = np.clip(samples, -32768, 32767).astype(">i2").tobytes()
    return bytes(header) + bytes(blockette) + clipped + bytes(512 - 64 - len(clipped))
    return bytes(header) + bytes(blockette) + clipped + b"" * (512 - 64 - len(clipped))


class IngestStub:
    def __init__(self):
        self.monitors = MonitorCache(12)


async def serve(stop: threading.Event) -> tuple[NativeServer, Engine]:
    engine = Engine({"archive": str(ROOT / "tmp" / "archive_native_test.json")})
    station = engine.add_station(NET, STA, CHA, LOC, 10.48, -66.83, 850.0, 399650000.0, "VELOCITY", "test")
    engine.rebuild_if_needed(force=True)
    engine.build_snapshot(int(time.time() * 1000))
    thread = EngineThread(engine, stop)
    thread.start()
    fs = 100.0
    engine.attach(station, fs)
    stub = IngestStub()

    def feed() -> None:
        start = int(time.time() * 1000) - 2000
        rng = np.random.default_rng(1)
        while not stop.is_set():
            now = int(time.time() * 1000)
            while start < now - 1500:
                samples = rng.integers(-500, 500, 100, dtype=np.int32)
                engine.submit(station, start, samples, fs)
                stub.monitors.add((NET, STA), start, mini_record(start, samples))
                start += 1000
            time.sleep(0.2)

    threading.Thread(target=feed, daemon=True).start()
    server = NativeServer(engine, stub, {"listen": {"host": "127.0.0.1", "port": PORT}},
                          log=lambda message: print(message, flush=True))
    await server.start()
    await asyncio.sleep(0.2)
    return server, engine


def run_java() -> int:
    jar = ROOT / "tmp" / "gq112_jar" / "gq112_classes.jar"
    out = ROOT / "tools" / "gqjava" / "out"
    out.mkdir(exist_ok=True)
    javac = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot\bin\javac.exe"
    java = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot\bin\java.exe"
    env = {**os.environ, "JAVA_TOOL_OPTIONS": ""}
    compiled = subprocess.run([javac, "-encoding", "UTF-8", "-nowarn", "-cp", str(jar), "-d", str(out),
                               str(JAVA_CLIENT)], capture_output=True, text=True, timeout=120, env=env)
    if compiled.returncode:
        print("compile failed:\n" + compiled.stderr[-2000:])
        return 1
    result = subprocess.run([java, "-cp", rf"{out};{jar}", "NativeTestClient", "127.0.0.1", str(PORT)],
                            capture_output=True, text=True, timeout=180, env=env)
    print(result.stdout)
    if result.returncode:
        print(result.stderr[-2000:])
    return result.returncode


async def main() -> int:
    stop = threading.Event()
    server, engine = await serve(stop)
    try:
        code = await asyncio.to_thread(run_java)
    finally:
        await server.stop()
        stop.set()
        await asyncio.sleep(0.5)
    return code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
