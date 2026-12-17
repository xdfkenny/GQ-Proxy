"""Fail-over between two SeedLink servers, with the real ingest loop and two fake servers.

One server carries a station that the other one has too. When the first goes away, the
second must take the station over once and then stay connected; when the first is back
for good, the second must give it back once. In production the second server reconnected
every second instead (a request left its wake-up event set), which emptied it.

    python tests/test_failover_live.py
"""
from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gqproxy.ingest as ingest  # noqa: E402

ingest.RESCAN_JITTER = (1.0, 1.0)       # this test counts seconds: a rescan comes exactly when told
from gqproxy.inventory import Channel  # noqa: E402

FAILS: list[str] = []
SHARED = ("XX", "S1", "00", "HHZ")
OWN_A = [("XX", f"A{i}", "00", "HHZ") for i in range(5)]
OWN_B = [("XX", f"B{i}", "00", "HHZ") for i in range(5)]


def check(cond: bool, what: str) -> None:
    if not cond:
        FAILS.append(what)
    print(("ok    " if cond else "FAIL  ") + what, flush=True)


def info_document(keys) -> list[bytes]:
    """The stream list of ``keys`` as SeedLink INFO packets: 512-byte records whose text starts at
    byte 64; every packet but the last carries "*" as its sequence, the last one two spaces."""
    now = datetime.now(timezone.utc).strftime("%Y/%m/%d %H:%M:%S")
    stations = {}
    for net, sta, loc, cha in keys:
        stations.setdefault((net, sta), []).append((loc, cha))
    xml = '<?xml version="1.0"?><seedlink software="fake">'
    for (net, sta), streams in stations.items():
        xml += f'<station name="{sta}" network="{net}">'
        xml += "".join(f'<stream seedname="{cha}" location="{loc or "--"}" end_time="{now}"/>' for loc, cha in streams)
        xml += "</station>"
    xml += "</seedlink>"
    text = xml.encode()
    packets = []
    for start in range(0, len(text), 400):
        chunk = text[start:start + 400]
        last = start + 400 >= len(text)
        packets.append(b"SLINFO" + (b"  " if last else b" *") + bytes(64) + chunk + bytes(512 - 64 - len(chunk)))
    return packets


class Server:
    """A multi-station SeedLink server: every station selected, one DATA starts them all."""

    def __init__(self, keys) -> None:
        self.keys = list(keys)
        self.listener = None
        self.writers: list = []
        self._buffer = b""

    async def start(self, port: int) -> None:
        self.listener = await asyncio.start_server(self.serve, "127.0.0.1", port)

    def stop(self) -> None:
        if self.listener is not None:
            self.listener.close()
            self.listener = None
        for writer in self.writers:
            writer.close()
        self.writers = []

    def handle(self, line: bytes, writer, selected: list, active: dict):
        """One command of one connection: its stations are ``selected`` until DATA starts ``active``."""
        if line.startswith(b"INFO"):
            for packet in info_document(self.keys):
                writer.write(packet)
            return None
        if line.startswith(b"STATION"):
            station, network = line[8:].decode().split()
            selected.append((network, station))
            return b"OK"
        if line.startswith(b"SELECT"):
            return b"OK"
        if line == b"DATA":
            for key in selected:
                active[key] = True
            return b"OK"
        return None                                      # END, HELLO is answered elsewhere

    async def serve(self, reader, writer) -> None:
        self.writers.append(writer)
        selected: list = []
        active: dict = {}
        sender = asyncio.ensure_future(self.send(writer, active))
        try:
            await reader.readline()
            writer.write(b"SeedLink v3.3 (fake) :: SLPROTO:3.1\r\nTest\r\n")
            await writer.drain()
            while True:
                chunk = await reader.read(4096)
                if not chunk:
                    break
                self._buffer += chunk
                lines = self._buffer.split(b"\r\n")
                self._buffer = lines.pop()
                for line in lines:
                    reply = self.handle(line, writer, selected, active)
                    if reply is not None:
                        writer.write(reply + b"\r\n")
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            sender.cancel()
            if writer in self.writers:
                self.writers.remove(writer)

    @staticmethod
    async def send(writer, active: dict) -> None:
        await asyncio.sleep(0.2)                          # after the handshake
        while True:
            for net, sta in list(active):
                name = f"{net}.{sta}".ljust(8)
                writer.write(b"SL000001" + name.encode().ljust(512, b"."))
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                return
            await asyncio.sleep(0.05)


async def until(condition, seconds: float, message: str) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        await asyncio.sleep(0.1)
    print("   (timed out waiting for:", message + ")", flush=True)
    return False


async def quiet_for(obj: ingest.Ingestor, names: list[str], seconds: float) -> tuple:
    """Let the sources run for a while; returns whether any of them reconnected meanwhile."""
    before = {name: (obj.sources[name].connects, obj.sources[name].reselects) for name in names}
    end = time.monotonic() + seconds
    reconnects = {name: 0 for name in names}
    while time.monotonic() < end:
        for name in names:
            now = (obj.sources[name].connects, obj.sources[name].reselects)
            if now != before[name]:
                reconnects[name] += now[0] - before[name][0]
                before[name] = now
        await asyncio.sleep(0.2)
    return reconnects, {name: obj.sources[name].status for name in names}


async def scenario() -> dict:
    out = {}
    server_a, server_b = Server([SHARED] + OWN_A), Server([SHARED] + OWN_B)
    await server_b.start(0)
    port_b = server_b.listener.sockets[0].getsockname()[1]
    await server_a.start(0)
    port_a = server_a.listener.sockets[0].getsockname()[1]

    obj = ingest.Ingestor.__new__(ingest.Ingestor)
    logs: list = []
    obj.log = lambda message: (logs.append(message), print("        >", message, flush=True))[1]
    obj.running = True
    obj.cfg = {}
    obj.sources = {"A": ingest.SourceState("A", "seedlink", "a"), "B": ingest.SourceState("B", "seedlink", "b")}
    obj.assignment = {"A": [SHARED] + OWN_A, "B": OWN_B}
    obj.serves, obj.taken_over = {}, {}
    obj.stranded, obj.covered = set(), set()
    obj.modes_file = None
    obj.feeder, obj.feeder_seen_ms, obj.served_by, obj.feeder = {}, {}, {}, {}
    obj.registry, obj.channel = {}, {}
    for key in [SHARED] + OWN_A + OWN_B:
        obj.registry[key[:2]] = object()
        obj.channel[key[:2]] = Channel(*key, 10.0, -66.0, 0.0)
    obj.served_by.update({key[:2]: "A" for key in [SHARED] + OWN_A})
    obj.served_by.update({key[:2]: "B" for key in OWN_B})
    obj.lock = asyncio.Lock()
    obj.started_mono = time.monotonic() - 1000.0        # long since start-up
    fed: list = []
    def note(source, record):
        station = record[:5].decode().strip(".")
        fed.append((source, station, time.monotonic()))
        return station
    obj.on_record = note
    tasks = [asyncio.ensure_future(obj._run_seedlink({"name": name, "host": "127.0.0.1", "port": port, "timeout": 5}))
             for name, port in (("A", port_a), ("B", port_b))]
    tasks.append(asyncio.ensure_future(obj._coordinate()))
    try:
        await until(lambda: obj.sources["A"].status == obj.sources["B"].status == "running" and fed, 10, "both running")
        await asyncio.sleep(1.0)
        out["fed_a"] = sorted({station for source, station, _t in fed if station == "XX.S1" and source == "A"})
        out["fed_b"] = sorted({station for source, station, _t in fed if station == "XX.S1" and source == "B"})
        base = {name: obj.sources[name].connects for name in ("A", "B")}

        # A goes away for good as far as B knows
        server_a.stop()
        await until(lambda: "B" in [n for n in ("B",)] and obj.taken_over.get("B") == {SHARED}, 20, "B asked to take S1 over")
        out["asked_once"] = obj.sources["B"].reselects
        await until(lambda: obj.sources["B"].status == "running" and obj.sources["B"].connects > base["B"], 20, "B back with S1")
        await asyncio.sleep(1.5)
        out["after_take"] = (obj.sources["B"].connects, obj.taken_over.get("B"),
                             sorted({s for source, s, _t in fed if s == "XX.S1"}))
        fed.clear()
        out["quiet_take"] = await quiet_for(obj, ["B"], 6.0)
        out["b_feeds_s1"] = [source for source, station, _t in fed if station == "XX.S1"][:1]
        out["a_status"] = obj.sources["A"].status

        # A is back
        server_a = Server([SHARED] + OWN_A)
        await server_a.start(port_a)
        await until(lambda: obj.sources["A"].status == "running", 20, "A running again")
        await until(lambda: obj.sources["B"].connects > out["after_take"][0] and not obj.taken_over.get("B"), 20, "B gave S1 back")
        await asyncio.sleep(1.5)
        out["after_back"] = (obj.sources["A"].connects, obj.sources["B"].connects, obj.taken_over.get("B"))
        out["quiet_back"] = await quiet_for(obj, ["A", "B"], 6.0)
        fed.clear()
        await asyncio.sleep(1.0)
        out["who_feeds_s1"] = sorted({source for source, station, _t in fed if station == "XX.S1"})

        # a planned rescan of B: the new connection is made while the old one keeps streaming
        obj.sources["B"].rescan_after = 0.4             # counted from its next connection
        obj.sources["B"].request_reselect()             # served at once: a new connection, the old one dropped after
        await until(lambda: obj.sources["B"].connects > out["after_back"][1] + 1, 10, "B after the request")
        before = obj.sources["B"].connects
        fed.clear()
        await until(lambda: obj.sources["B"].connects > before and any("B: rescanning the station list" in line
                                                                       for line in logs), 10, "B rescanned")
        await asyncio.sleep(0.6)
        b_times = [t for source, _station, t in fed if source == "B"]
        out["rescan"] = (obj.sources["B"].status, len(b_times), max((b - a for a, b in zip(b_times, b_times[1:])), default=9.9))
    finally:
        obj.running = False
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        server_a.stop()
        server_b.stop()
    return out


def main() -> int:
    import gqproxy.seedlink as seedlink
    saved = (ingest.FAILOVER_GRACE_S, ingest.GIVE_BACK_AFTER_S, ingest.BACKOFF_START, ingest.BACKOFF_MAX,
             seedlink.ADDRESS_TIMEOUT, seedlink.ADDRESS_ROUNDS)
    ingest.FAILOVER_GRACE_S, ingest.GIVE_BACK_AFTER_S = 2.0, 2.0
    ingest.BACKOFF_START, ingest.BACKOFF_MAX = 0.2, 1.0
    seedlink.ADDRESS_TIMEOUT, seedlink.ADDRESS_ROUNDS = 2.0, 1
    try:
        out = asyncio.run(scenario())
    finally:
        (ingest.FAILOVER_GRACE_S, ingest.GIVE_BACK_AFTER_S, ingest.BACKOFF_START, ingest.BACKOFF_MAX) = saved[:4]
        seedlink.ADDRESS_TIMEOUT, seedlink.ADDRESS_ROUNDS = saved[4], saved[5]
    for name, value in out.items():
        print(f"   {name}: {value}")
    check(out["fed_a"] == ["XX.S1"] and not out["fed_b"], "at first the first server feeds the shared station")
    check(out["asked_once"] == 1, f"the second server is asked to take it over once ({out['asked_once']} requests)")
    check(out["after_take"][1] == {SHARED}, "and holds it")
    check(out["quiet_take"][0] == {"B": 0} and out["quiet_take"][1] == {"B": "running"},
          f"then stays connected: no reconnect in six seconds ({out['quiet_take']})")
    check(out["b_feeds_s1"] == ["B"], "and it is the one feeding the station")
    check(out["after_back"][2] in (set(), None) and out["quiet_back"][0] == {"A": 0, "B": 0}
          and out["quiet_back"][1] == {"A": "running", "B": "running"},
          f"the first server back for good: the station is returned once and both stay put ({out['after_back']}, {out['quiet_back']})")
    check(out["who_feeds_s1"] == ["A"], f"and the first server feeds it again ({out['who_feeds_s1']})")
    check(out["rescan"][0] == "running" and out["rescan"][1] > 20 and out["rescan"][2] < 0.3,
          f"a planned rescan costs no gap: the source stays running and keeps sending ({out['rescan']})")
    print(f"RESULT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} failed)")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
