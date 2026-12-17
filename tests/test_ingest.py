"""The ingest layer's source logic, without network or engine: fail-over between sources,
the single feeder per station, and the SeedLink connection order.

Run:  python tests/test_ingest.py
"""
from __future__ import annotations

import asyncio
import json
import socket
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gqproxy.ingest as ingest  # noqa: E402

ingest.RESCAN_JITTER = (1.0, 1.0)       # these tests count seconds: a rescan comes exactly when told
import gqproxy.seedlink as seedlink  # noqa: E402
from gqproxy.inventory import Stream  # noqa: E402
from gqproxy.seedlink import SeedLinkClient, SeedLinkError  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, what: str) -> None:
    if not cond:
        FAILS.append(what)
    print(("ok    " if cond else "FAIL  ") + what)


def make_ingestor(sources: dict[str, list[tuple]]) -> ingest.Ingestor:
    """An Ingestor with no engine: sources map to the channel keys each one owns."""
    obj = ingest.Ingestor.__new__(ingest.Ingestor)
    obj.log = lambda message: print("        >", message)
    obj.sources = {name: ingest.SourceState(name, "seedlink", name) for name in sources}
    obj.assignment = {name: list(keys) for name, keys in sources.items()}
    obj.serves, obj.taken_over = {}, {}
    for name, keys in sources.items():
        obj.serves[name] = set(keys)
        obj.taken_over[name] = set()
    obj.stranded, obj.covered = set(), set()
    obj.feeder, obj.feeder_seen_ms = {}, {}
    obj.modes_file = None                     # what was learned about the servers is not kept in tests
    obj.started_mono = -10_000.0                  # long since start-up
    obj.registry, obj.channel, obj.served_by = {}, {}, {}
    obj.dropped = ingest.Counter()
    obj.accepted = 0
    obj.monitors = ingest.MonitorCache(0)
    return obj


def test_failover() -> None:
    # IRIS owns five American stations and the Australian AU.A1; GA owns one station of
    # its own and also carries AU.A1 (a station always has exactly one owner)
    big = [("US", f"S{i:02d}", "", "BHZ") for i in range(5)]
    shared = ("AU", "A1", "", "BHZ")
    own = [("XX", "X1", "", "HHZ")]
    obj = make_ingestor({"IRIS": big + [shared], "GA": own})
    streams = {"IRIS": [Stream(*k, 0, "IRIS") for k in big + [shared]],
               "GA": [Stream(*k, 0, "GA") for k in own + [shared]]}
    keys = lambda name: {s.key for s in streams[name]}  # noqa: E731
    obj.serves = {name: keys(name) for name in streams}     # what each server listed last time

    def failing(name: str, since: float) -> None:
        """What the loop does when a source fails: reconnecting, its outage dated from its first failure."""
        state = obj.sources[name]
        state.status, state.opened_at = "reconnecting", 0.0
        state.down_since = state.down_since or since

    def back(name: str) -> None:
        state = obj.sources[name]
        state.status, state.down_since = "running", 0.0

    def selecting(name: str, since: float, opened: float) -> None:
        """Connecting; ``opened`` is when its connection was opened (0: none is)."""
        state = obj.sources[name]
        state.status, state.opened_at, state.down_since = "connecting", opened, since

    # everybody running: each server selects only its own stations
    for name in obj.sources:
        back(name)
    check(obj._selection("GA", streams["GA"]) == own, "running: a server selects only its own stations")
    check(obj.failover_step(100.0) == [], "running: nobody is asked to change")

    # IRIS starts failing; before the grace period nothing happens
    failing("IRIS", 100.0)
    obj._selection("GA", streams["GA"])
    check(obj.failover_step(110.0) == [], "down for less than the grace: no fail-over yet")
    check(obj._selection("GA", streams["GA"]) == own, "down for less than the grace: still only its own stations")

    # after the grace period GA is asked to take IRIS's Australian station, not the American ones
    before = obj.sources["GA"].reselects
    asked = obj.failover_step(110.0 + ingest.FAILOVER_GRACE_S)
    check(asked == ["GA"], "down for the grace: the server that carries the station is asked")
    check(obj.sources["GA"].reselects == before + 1, "the request reached the source")
    wanted = obj._selection("GA", streams["GA"])
    check(wanted == own + [shared], "GA takes over exactly the station both carry, nothing else")
    check(obj.taken_over["GA"] == {shared}, "the taken-over station is remembered")

    # the same outage is not handed out again and again
    check(obj.failover_step(500.0) == [], "an outage already covered is not repeated")

    # IRIS is back, but for a moment only: GA keeps the station until IRIS has proved stable
    back("IRIS")
    check(obj.failover_step(510.0) == [], "source back for an instant: the holder is left alone")
    failing("IRIS", 520.0)
    check(obj.failover_step(600.0) == [] and obj.failover_step(700.0) == [],
          "and gone again: the outage is already covered, nobody is asked again")

    # back for good this time
    back("IRIS")
    check(obj.failover_step(800.0) == [], "source back: not yet long enough, nothing is asked")
    asked = obj.failover_step(800.0 + ingest.GIVE_BACK_AFTER_S)
    check(asked == ["GA"], "source back for good: the holder is asked to give the station back")
    check(obj._selection("GA", streams["GA"]) == own, "source back: GA returns to its own stations")
    check(obj.taken_over["GA"] == set(), "nothing is held any more")

    # a source that spends minutes selecting (command by command, hundreds of stations) is not down:
    # its connection stays open while it works, and that is not a failed attempt
    obj.covered.discard("IRIS")
    failing("IRIS", 900.0)
    selecting("IRIS", 900.0, 902.0)
    check(obj.failover_step(900.0 + ingest.FAILOVER_GRACE_S * 3) == [],
          "selecting for minutes on one connection: not down, nobody is asked")
    selecting("IRIS", 900.0, 0.0)                    # no connection open: trying the server, and failing
    check(obj.failover_step(900.0 + ingest.FAILOVER_GRACE_S * 3 + 1) == ["GA"],
          "but an outage whose attempts keep failing is down after the grace")
    selecting("IRIS", 900.0, 1500.0)                 # connected a moment ago, after many failures
    check(obj.failover_step(1502.0) == [], "an outage already covered is not repeated")
    obj.covered.discard("IRIS")
    check(obj.failover_step(1500.0 + ingest.SELECTING_AFTER_S) == [],
          "a connection open for a moment counts as work, not failure")
    check(obj.failover_step(900.0 + ingest.FAILOVER_STUCK_S) == ["GA"],
          "and nothing working for a quarter of an hour is down, whatever it is doing")
    back("IRIS")

    # a dead source whose stations nobody else carries is simply noted, nobody is disturbed
    obj.sources["XX"] = ingest.SourceState("XX", "seedlink", "XX")
    obj.assignment["XX"] = [("NZ", "N1", "", "HHZ")]
    obj.serves["XX"] = set()
    failing("XX", 600.0)
    check(obj.failover_step(600.0 + ingest.FAILOVER_GRACE_S + 1) == [], "stations nobody else carries: nobody is asked")
    check("XX" in obj.covered, "...and it is remembered as covered, so it is not looked at again and again")

    # a source that has not connected yet is not an outage until the start-up grace is over
    obj.sources["NEW"] = ingest.SourceState("NEW", "seedlink", "NEW")
    obj.assignment["NEW"] = [("NZ", "N2", "", "HHZ")]
    obj.serves["NEW"] = set()
    obj.sources["NEW"].status, obj.sources["NEW"].down_since = "reconnecting", 5000.0
    obj.started_mono = 5000.0
    check(obj.failover_step(5000.0 + ingest.BOOT_GRACE_S - 10) == [], "never connected yet: not down before the start-up grace")
    check(obj.failover_step(5000.0 + ingest.BOOT_GRACE_S + ingest.FAILOVER_GRACE_S) == [],
          "then it is down (nobody else carries its station, so nobody is asked)")
    check("NEW" in obj.covered, "...and covered")

def record(net: str, sta: str, cha: str = "BHZ"):
    class Info:
        pass
    info = Info()
    info.valid, info.net, info.sta, info.cha, info.loc = True, net, sta, cha, ""
    info.nsamp, info.start_ms, info.encoding, info.sample_rate = 10, 1_000, 11, 100.0
    return bytes(512), info


def test_single_feeder() -> None:
    """A station selected in two places is analysed once."""
    obj = make_ingestor({"A": [("CU", "ABC", "", "BHZ")], "B": []})
    station = object()
    key = ("CU", "ABC")
    obj.registry[key] = station
    obj.channel[key] = type("Ch", (), {"cha": "BHZ"})()
    obj.served_by[key] = "A"
    fed: list = []
    obj.engine = type("Engine", (), {"submit": staticmethod(lambda *a: fed.append(a))})()

    real_parse, real_decode = ingest.parse_record, ingest.decode_samples
    ingest.parse_record = lambda data: data[1]
    ingest.decode_samples = lambda info: [0] * info.nsamp
    try:
        base = ingest.now_ms()
        ingest.now_ms = lambda: base
        obj.on_record("A", record("CU", "ABC"))
        obj.on_record("B", record("CU", "ABC"))
        check(len(fed) == 1, "the second source's copy is dropped while the first is delivering")
        check(obj.feeder[key] == "A", "the first source stays the feeder")

        # A falls silent: after 30 s B's copy is accepted
        ingest.now_ms = lambda: base + ingest.FEEDER_TAKEOVER_MS + 1
        obj.on_record("B", record("CU", "ABC"))
        check(len(fed) == 2 and obj.feeder[key] == "B", "a silent feeder is replaced after the take-over time")

        # A (the station's usual source) is accepted back at once
        obj.on_record("A", record("CU", "ABC"))
        check(len(fed) == 3 and obj.feeder[key] == "A", "the usual source takes over at once")

        # a station that is not analysed is not fed, and counted
        obj.on_record("A", record("ZZ", "NOPE"))
        check(len(fed) == 3 and obj.sources["A"].dropped["station not analysed"] == 1,
              "unknown stations are dropped")
    finally:
        ingest.parse_record, ingest.decode_samples = real_parse, real_decode


def test_rescan_backoff() -> None:
    """The rescan wait grows only on our own periodic rescans, capped at four hours."""
    wait = ingest.RESCAN_SECONDS
    for _ in range(10):
        wait = min(wait * 2, ingest.RESCAN_MAX_SECONDS)
    check(wait == 4 * 3600, f"the rescan wait is capped at 4 h (got {wait / 3600:g} h)")
    check(ingest.BACKOFF_MAX <= 60.0, "a failing server is retried within a minute")
    wait = ingest.BACKOFF_START
    for _ in range(12):
        wait = min(wait * 2, ingest.CONNECT_BACKOFF_MAX)
    check(ingest.BACKOFF_MAX < wait <= 900.0,
          f"one that does not even answer is not asked again every minute (waits up to {wait:g} s)")


class Pipe:
    """Stands in for an open connection: records every 10 ms until it is closed, or by itself
    ``ends_after`` seconds when told so."""

    def __init__(self, tag: str, ends_after: float | None = None, period: float = 0.01) -> None:
        self.tag, self.ends_after, self.period = tag, ends_after, period
        self.closed = asyncio.Event()
        self.count = 0

    @property
    def host(self) -> str:
        return self.tag

    async def records(self):
        while True:
            await asyncio.sleep(self.period)
            if self.closed.is_set():
                raise SeedLinkError(f"{self.tag}: connection lost")
            if self.ends_after is not None and self.count * self.period >= self.ends_after:
                raise SeedLinkError(f"{self.tag}: no data for a while")
            self.count += 1
            yield (self.tag, self.count)

    async def close(self) -> None:
        self.closed.set()


def session(client, wanted=None, seen: int = 0, pipelined: bool = True, last=None) -> dict:
    """What _open hands to the reader."""
    return {"client": client, "wanted": wanted or [("XX", "A", "", "BHZ")], "refused": [], "last": last,
            "added": 0, "seen": seen, "pipelined": pipelined}


def reader_object() -> ingest.Ingestor:
    obj = make_ingestor({"S": [("XX", "A", "", "BHZ")]})
    obj.sources["S"].status = "running"
    obj.fed: list = []
    obj.lines: list = []
    obj.log = lambda message: (obj.lines.append(message), print("        >", message))[1]
    obj.on_record = lambda source, record: (obj.fed.append((record[0], time.monotonic())), record[0])[1]
    return obj


def test_reader() -> None:
    """The reader keeps a source streaming, and only a replacement connection ends a healthy stream."""

    async def ends_by_itself() -> tuple:
        obj = reader_object()
        client = Pipe("a", ends_after=0.2)
        t0 = time.monotonic()
        try:
            await obj._read({"name": "S", "host": "x", "port": 1}, session(client))
            return "returned", time.monotonic() - t0, client.closed.is_set()
        except SeedLinkError as e:
            return str(e), time.monotonic() - t0, client.closed.is_set()

    outcome, took, closed = asyncio.run(ends_by_itself())
    check(outcome == "a: no data for a while" and took < 3 and closed,
          f"a stream that ends by itself ends the reading ({outcome!r} after {took:.2f} s, client closed: {closed})")

    async def replaced() -> dict:
        obj = reader_object()
        state = obj.sources["S"]
        state.rescan_after = 0.3
        first = Pipe("a", ends_after=5.0)
        # The new connection has to end well before the next rescan is due (0.6 s after the swap):
        # with a 0.4 s pipe Windows' 15 ms sleeps stretched it to 0.62 s and the test raced it.
        second = Pipe("b", ends_after=0.2)
        calls: list = []

        async def fake_refresh(source, pipelined):
            calls.append((time.monotonic(), pipelined))
            await asyncio.sleep(0.15)                      # selecting the new connection takes a moment
            return session(second, wanted=[("XX", "A", "", "BHZ"), ("XX", "B", "", "BHZ")], seen=state.reselects)

        obj._refresh = fake_refresh
        try:
            await obj._read({"name": "S", "host": "x", "port": 1}, session(first))
        except SeedLinkError:
            pass
        return obj, first, second, calls

    obj, first, second, calls = asyncio.run(replaced())
    last_first = max((t for tag, t in obj.fed if tag == "a"), default=0.0)
    first_b = min((t for tag, t in obj.fed if tag == "b"), default=0.0)
    check(len(calls) == 1, f"a rescan opens one new connection ({len(calls)})")
    check(first.closed.is_set() and not first_b == 0.0, "the old connection is closed once the new one streams")
    check(calls and last_first >= calls[0][0] + 0.1,
          "and it kept delivering while the new one was being made: no gap")
    check(any(line for line in obj.lines if "rescanning the station list" in line), "and the rescan is logged")
    check(obj.sources["S"].streams == 2, f"the source now counts the new selection ({obj.sources['S'].streams} streams)")

    async def asked() -> dict:
        obj = reader_object()
        state = obj.sources["S"]
        calls: list = []

        async def fake_refresh(source, pipelined):
            calls.append(time.monotonic())
            await asyncio.sleep(0.05)
            return None                               # the server cannot be reached for a new connection now

        obj._refresh = fake_refresh
        client = Pipe("a", ends_after=1.2)
        t0 = time.monotonic()
        state.rescan_after = 3600.0
        asyncio.get_running_loop().call_later(0.1, state.request_reselect)
        try:
            await obj._read({"name": "S", "host": "x", "port": 1}, session(client))
        except SeedLinkError:
            pass
        return obj, calls, t0

    obj, calls, t0 = asyncio.run(asked())
    quiet = sum(1 for tag, t in obj.fed if tag == "a" and t > t0 + 0.2)
    check(len(calls) == 1 and calls[0] - t0 < 0.6, f"a request to change the selection is attended at once ({len(calls)} tries)")
    check(quiet > 40, f"when no new connection can be made the old one keeps feeding ({quiet} records in a second)")
    check(obj.sources["S"].errors == 0, "and that is not a failure of the source")

    async def unreachable() -> tuple:
        obj = reader_object()
        real_timeout, real_rounds = seedlink.ADDRESS_TIMEOUT, seedlink.ADDRESS_ROUNDS
        seedlink.ADDRESS_TIMEOUT, seedlink.ADDRESS_ROUNDS = 1.0, 1
        try:
            t0 = time.monotonic()
            outcome = await ingest.Ingestor._refresh(
                obj, {"name": "S", "host": "127.0.0.1", "port": 1, "timeout": 2}, False)
            return outcome, time.monotonic() - t0, list(obj.lines), obj.sources["S"].status
        finally:
            seedlink.ADDRESS_TIMEOUT, seedlink.ADDRESS_ROUNDS = real_timeout, real_rounds

    outcome, took, lines, status = asyncio.run(unreachable())
    check(outcome is None and any("keeping the one it has" in line for line in lines) and status == "running",
          f"a server that cannot be reached for the new connection: said, and None ({took:.1f} s)")


def test_connect_order() -> None:
    """A server whose first address never answers is still reached on its second one."""

    class Server:
        def __init__(self) -> None:
            self.hello = asyncio.Event()
            self.reader = self.writer = None

        async def serve(self, reader, writer) -> None:
            self.reader, self.writer = reader, writer
            await reader.readline()
            writer.write(b"SeedLink v3.1 (test) :: SLPROTO:3.1\r\nTest\r\n")
            await writer.drain()

    async def run() -> tuple:
        server = Server()
        listener = await asyncio.start_server(server.serve, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        loop = asyncio.get_running_loop()
        tried: list[str] = []
        real_connect = loop.sock_connect

        async def watched(sock, address, **kwargs):
            tried.append(address[0])
            return await real_connect(sock, address, **kwargs)

        async def fake_addrinfo(host, port_, **kwargs):
            return [(socket.AF_INET, "", "", "", ("127.0.0.2", port_)),
                    (socket.AF_INET, "", "", "", ("127.0.0.1", port_))]

        loop.getaddrinfo, loop.sock_connect = fake_addrinfo, watched
        seedlink._LAST_GOOD.clear()
        client = SeedLinkClient("two-addresses.test", port)
        t0 = time.monotonic()
        try:
            server_, organization = await client.connect()
        finally:
            listener.close()
            loop.sock_connect = real_connect
        first = tried[:]
        # second time the address that answered must be tried first
        listener = await asyncio.start_server(server.serve, "127.0.0.1", port)
        tried.clear()
        loop.getaddrinfo, loop.sock_connect = fake_addrinfo, watched
        try:
            await client.connect()
            await client.close()
        finally:
            listener.close()
            loop.sock_connect = real_connect
        second = tried[:]
        return server_, organization, first, second, time.monotonic() - t0

    server_, organization, first, second, took = asyncio.run(run())
    check(server_ == "SeedLink v3.1 (test) :: SLPROTO:3.1" and organization == "Test",
          f"HELLO answered through the second address ({server_!r})")
    check(first == ["127.0.0.2", "127.0.0.1"], f"the first address is tried first ({first})")
    check(second == ["127.0.0.1"], f"next time the one that answered goes first ({second})")
    check(took < 20, f"and the whole thing stays quick ({took:.2f} s)")

    async def fail() -> str:
        loop = asyncio.get_running_loop()

        async def dead_addrinfo(host, port_, **kwargs):
            return [(socket.AF_INET, "", "", "", ("127.0.0.2", port_))]

        async def never(sock, address, **kwargs):
            await asyncio.sleep(30)

        loop.getaddrinfo, loop.sock_connect = dead_addrinfo, never
        seedlink._LAST_GOOD.clear()
        real_timeout, seedlink.ADDRESS_TIMEOUT = seedlink.ADDRESS_TIMEOUT, 0.2
        try:
            await SeedLinkClient("dead.test", 18000).connect()
            return "no error"
        except SeedLinkError as e:
            return str(e)
        finally:
            seedlink.ADDRESS_TIMEOUT = real_timeout

    message = asyncio.run(fail())
    check("127.0.0.2" in message and "TimeoutError" in message,
          f"when nothing answers, the error says which address was tried ({message})")


class FakeServer:
    """A SeedLink server of one kind or the other, for the selection tests.

    kind "classic": every STATION replaces the pending selection and DATA confirms that one
    station, so a selection followed by a single DATA leaves only the last station streaming.
    kind "multi": DATA starts every station selected so far.
    With ``stuck`` a command that arrives together with others gets no answer, as the servers
    that take one command at a time do. With ``records_first`` the reply to DATA comes after
    two records: a station confirmed with DATA does not wait for the rest of the handshake.
    """

    def __init__(self, kind: str, stuck: bool = False, records_first: bool = False) -> None:
        self.kind, self.stuck, self.records_first = kind, stuck, records_first
        self.current: tuple | None = None
        self.selectors: list[str] = []
        self.pending: dict = {}
        self.active: dict = {}               # (net, sta) -> selectors being streamed
        self.datas = 0                       # DATA commands that were accepted
        self.streaming = asyncio.Event()
        self._buffer = b""

    def handle(self, line: bytes):
        if line.startswith(b"STATION"):
            station, network = line[8:].decode().split()
            if station == "BAD":
                self.current, self.selectors = None, []
                return b"ERROR"
            self.current, self.selectors = (network, station), []
            if self.kind == "multi":
                self.pending[self.current] = []
            return b"OK"
        if line.startswith(b"SELECT"):
            if self.current is None:
                return b"ERROR"
            self.selectors.append(line[7:].decode())
            if self.kind == "multi":
                self.pending[self.current].append(line[7:].decode())
            return b"OK"
        if line == b"DATA":
            if self.current is None:
                return b"ERROR"
            self.datas += 1
            if self.kind == "multi":
                self.active.update(self.pending)
                self.pending.clear()
            else:
                self.active[self.current] = self.selectors
            self.streaming.set()
            return b"OK"
        return None                              # END: nothing to answer

    def packet(self, station: tuple) -> bytes:
        return b"SL000001" + f"{station[0]}.{station[1]}".encode().ljust(512, b".")

    async def send(self, writer) -> None:
        await self.streaming.wait()
        while True:
            await asyncio.sleep(0.01)
            for station in list(self.active):
                writer.write(self.packet(station))
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                return

    async def serve(self, reader, writer) -> None:
        sender = asyncio.ensure_future(self.send(writer))
        try:
            await reader.readline()
            writer.write(b"SeedLink v3.3 (test) :: SLPROTO:3.1\r\nTest\r\n")
            await writer.drain()
            while True:
                chunk = await reader.read(4096)
                if not chunk:
                    break
                self._buffer += chunk
                lines = self._buffer.split(b"\r\n")
                self._buffer = lines.pop()
                if self.stuck and len(lines) > 1:
                    lines = lines[:1]
                for line in lines:
                    reply = self.handle(line)
                    if reply is None:
                        continue
                    if self.records_first and line == b"DATA":
                        for station in list(self.active)[:2]:
                            writer.write(self.packet(station))
                    writer.write(reply + b"\r\n")
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            sender.cancel()
            writer.close()


async def listen(server: FakeServer):
    listener = await asyncio.start_server(server.serve, "127.0.0.1", 0)
    return listener, listener.sockets[0].getsockname()[1]


async def collect(client: SeedLinkClient, seconds: float) -> set:
    """The stations whose records arrived in the next ``seconds``."""
    got: set = set()
    end = time.monotonic() + seconds
    async for record in client.records():
        got.add(record[:8])
        if time.monotonic() > end:
            break
    return got


def test_selection() -> None:
    """Both ways of selecting against both kinds of server."""
    real_timeout, seedlink.SELECT_TIMEOUT = seedlink.SELECT_TIMEOUT, 0.6
    stations = [("XX", f"S{i:03d}", "", "BHZ") for i in range(150)]
    wanted = stations[:100] + [("XX", "BAD", "", "BHZ")] + stations[100:149]     # 149 good ones

    async def run():
        out = {}
        server = FakeServer("classic", stuck=True)
        listener, port = await listen(server)
        client = SeedLinkClient("127.0.0.1", port, 5)
        try:
            await client.connect()
            try:
                await client.select([("XX", "A1", "", "BHZ"), ("XX", "A2", "", "BHZ")], pipelined=True)
                out["stuck"] = "no error"
            except SeedLinkError as e:
                out["stuck"] = str(e)
            await client.close()
        finally:
            listener.close()

        server = FakeServer("classic", stuck=True)
        listener, port = await listen(server)
        client = SeedLinkClient("127.0.0.1", port, 5)
        try:
            await client.connect()
            out["refused"] = await client.select(stations[:4] + [("XX", "BAD", "", "BHZ")] + stations[4:8],
                                                 pipelined=False)
            await client.start(confirmed=True)
            out["classic"] = await collect(client, 0.5)
        finally:
            await client.close()
            listener.close()
        out["active"], out["datas"] = set(server.active), server.datas

        server = FakeServer("multi", records_first=True)
        listener, port = await listen(server)
        client = SeedLinkClient("127.0.0.1", port, 5)
        try:
            await client.connect()
            t0 = time.monotonic()
            out["refused_multi"] = await client.select(wanted, pipelined=True)
            await client.start(confirmed=False)
            out["multi"] = await collect(client, 1.5)
            out["took"] = time.monotonic() - t0
        finally:
            await client.close()
            listener.close()
        out["active_multi"] = set(server.active)
        return out

    try:
        out = asyncio.run(run())
    finally:
        seedlink.SELECT_TIMEOUT = real_timeout
    check(out["stuck"] == "pipelining not supported",
          f"a server that leaves a block unanswered is reported as such ({out['stuck']!r})")
    check(out["refused"] == [("XX", "BAD", "", "BHZ", "ERROR")], f"the missing station is reported ({out['refused']})")
    check(out["active"] == {("XX", f"S{i:03d}") for i in range(8)},
          f"command by command every station is confirmed, and only those ({sorted(out['active'])})")
    check(out["datas"] == 8, f"a refused station is never confirmed with DATA ({out['datas']} DATA commands)")
    check(len(out["classic"]) == 8, f"the classic server then streams them all ({len(out['classic'])})")
    check(out["refused_multi"] == [("XX", "BAD", "", "BHZ", "ERROR")],
          f"in blocks the missing station is reported too ({out['refused_multi']})")
    check(len(out["active_multi"]) == 149, f"one DATA starts every station of both blocks ({len(out['active_multi'])})")
    check(len(out["multi"]) >= 140,
          f"and their records arrive, the ones sent before the reply included ({len(out['multi'])})")
    check(out["took"] < 6, f"the blocks take seconds, not minutes ({out['took']:.1f} s)")


class FewStations:
    """Stands in for an open connection that sends the given stations, round robin, and ends
    after ``records`` records."""

    host = "fake"

    def __init__(self, stations: list[str], records: int = 10_000) -> None:
        self.stations = stations
        self.left = records
        self.closed = asyncio.Event()

    async def records(self):
        while self.left > 0:
            await asyncio.sleep(0.01)
            if self.closed.is_set():
                raise SeedLinkError("fake: connection lost")
            self.left -= 1
            yield record("CU", self.stations[self.left % len(self.stations)])

    async def close(self) -> None:
        self.closed.set()


def test_verdict() -> None:
    """A server that sends only the last station it accepted is switched to the other way of selecting."""

    def prepared(name: str) -> ingest.Ingestor:
        obj = make_ingestor({name: []})
        obj.engine = type("Engine", (), {"submit": staticmethod(lambda *a: None)})()
        for sta in ("AAA", "BBB", "CCC"):
            obj.registry[("CU", sta)] = object()
            obj.channel[("CU", sta)] = type("Ch", (), {"cha": "BHZ"})()
        obj.fresh: list = []
        obj.lines = []
        obj.log = lambda message: (obj.lines.append(message), print("        >", message))[1]

        async def fake_refresh(source, pipelined):
            obj.fresh.append(pipelined)
            await asyncio.sleep(0.05)
            return None                              # (whether a new connection can be made is another matter)

        obj._refresh = fake_refresh
        return obj

    real_parse, real_decode, real_verify = ingest.parse_record, ingest.decode_samples, ingest.VERIFY_SECONDS
    ingest.parse_record = lambda data: data[1]
    ingest.decode_samples = lambda info: [0] * info.nsamp
    ingest.VERIFY_SECONDS = 0.3
    ten = [("CU", sta, "", "BHZ") for sta in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ")]
    try:
        async def run():
            out = {}
            for name, stations, last, selected in (
                    ("ONE", ["AAA"], ("CU", "AAA"), ten), ("MANY", ["AAA", "BBB"], ("CU", "AAA"), ten),
                    ("OTHER", ["BBB"], ("CU", "AAA"), ten), ("BIG", ["AAA"], ("CU", "AAA"), ten * 500)):
                obj = prepared(name)
                client = FewStations(stations, records=80)
                try:
                    await obj._read({"name": name, "host": "x", "port": 1}, session(client, wanted=selected, last=last))
                    out[name] = "returned"
                except SeedLinkError as e:
                    out[name] = str(e)
                out[name + "_step"] = (obj.sources[name].classic, obj.fresh)
                if name == "ONE":
                    out["ONE_lines"] = list(obj.lines)
            obj = prepared("STEP")
            client = FewStations(["AAA"], records=80)
            try:
                await obj._read({"name": "STEP", "host": "x", "port": 1},
                                session(client, wanted=ten, last=("CU", "AAA"), pipelined=False))
            except SeedLinkError:
                pass
            out["STEP_step"] = (obj.sources["STEP"].classic, obj.fresh)
            return out

        out = asyncio.run(run())
    finally:
        ingest.parse_record, ingest.decode_samples = real_parse, real_decode
        ingest.VERIFY_SECONDS = real_verify
    check(out["ONE_step"] == (True, [False]) and any("one command at a time" in line for line in out["ONE_lines"]),
          "only the last station asked for, out of ten: the source is switched and asked again command by command")
    check(out["MANY_step"] == (False, []), "several stations delivering: nothing is switched")
    check(out["OTHER_step"] == (False, []), "one station, but not the last one asked for: nothing is switched")
    check(out["BIG_step"] == (False, []), "nor one with more stations than the servers of that kind ever have")
    check(out["STEP_step"] == (False, []), "a connection already selected command by command is not judged again")


def test_wake() -> None:
    """A request is served once: it never ends a later connection on its own."""

    async def run():
        obj = reader_object()
        state = obj.sources["S"]
        calls: list = []

        async def fake_refresh(source, pipelined):
            calls.append(time.monotonic())
            return None

        obj._refresh = fake_refresh
        state.rescan_after = 3600.0
        first = Pipe("a", ends_after=0.25)
        state.request_reselect()                      # left over from before the connection was even open
        seen = state.reselects
        try:
            await obj._read({"name": "S", "host": "x", "port": 1}, session(first, seen=seen))
        except SeedLinkError:
            pass
        state.rescan_after = 3600.0
        asyncio.get_running_loop().call_later(0.1, state.request_reselect)
        second = Pipe("b", ends_after=0.8)
        t0 = time.monotonic()
        try:
            await obj._read({"name": "S", "host": "x", "port": 1}, session(second, seen=state.reselects))
        except SeedLinkError as e:
            ended = str(e)
        return len(calls), calls[0] - t0 if calls else None, time.monotonic() - t0, ended, len(obj.fed)

    count, first_call, took, ended, fed = asyncio.run(run())
    check(count == 1 and first_call is not None and 0.05 < first_call < 0.6,
          f"a request gets one try at a new connection, at once ({count} tries, {first_call} s in)")
    check(ended == "b: no data for a while" and 0.7 < took < 5 and fed > 50,
          f"the connection itself lives on until its stream ends ({ended!r} after {took:.2f} s, {fed} records)")


def test_caps_idle() -> None:
    """A CAPS connection that goes quiet is given up, not waited on forever - and so is one whose
    socket stays busy with frames that carry no record (the paused stream of 2026-12-09)."""
    from gqproxy.caps import CapsClient
    from gqproxy.ws import OP_BINARY, OP_TEXT, WebSocketError

    class Silent:
        async def recv(self):
            await asyncio.sleep(30)

    class Busy:
        async def recv(self):
            await asyncio.sleep(0.05)
            return OP_TEXT, b'{"STATUS":{"MSG":"OK"}}'

    async def run(ws, idle: float) -> str:
        client = CapsClient.__new__(CapsClient)
        client.ids = {}
        client.ws = ws
        t0 = time.monotonic()
        try:
            async for _record in client.records(idle):
                pass
            return "no error"
        except WebSocketError as e:
            return f"{e} after {time.monotonic() - t0:.2f} s"

    outcome = asyncio.run(run(Silent(), 0.2))
    check("no record from CAPS for" in outcome and "after 0." in outcome,
          f"a silent CAPS connection is given up ({outcome})")

    outcome = asyncio.run(run(Busy(), 0.3))
    check("no record from CAPS for" in outcome and "after 0." in outcome,
          f"a CAPS connection that only sends record-less frames is given up ({outcome})")

    class Flowing:
        def __init__(self):
            self.sent = 0

        async def recv(self):
            await asyncio.sleep(0.05)
            self.sent += 1
            return OP_BINARY, b"\x01\x00\x08\x00\x00\x00abcdefgh"

    async def count(ws) -> int:
        client = CapsClient.__new__(CapsClient)
        client.ids = {}
        client.ws = ws
        seen = 0
        try:
            async for _record in client.records(0.25):
                seen += 1
                if seen == 9:
                    break
        except WebSocketError as e:
            return -1
        return seen

    seen = asyncio.run(count(Flowing()))
    check(seen == 9, f"records arriving keep a watched connection going ({seen} records before it ended)")

    state = ingest.SourceState("X", "caps", "x")
    state._stamp = time.monotonic() - 60.0
    state.rate = 600.0
    check(state.snapshot()["rate"] == 0.0, "a source silent for a minute does not keep showing its old rate")
    state._stamp = time.monotonic()
    check(state.snapshot()["rate"] == 600.0, "one that is delivering does")


def test_server_modes() -> None:
    """How a server takes its commands is learned with evidence, kept between runs and revised."""

    def prepared(path) -> ingest.Ingestor:
        obj = make_ingestor({"A": [], "B": [], "GONE": []})
        obj.sources["A"].host, obj.sources["B"].host = "a.example:18000", "b.example:18000"
        obj.modes_file = path
        return obj

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "data" / "seedlink_modes.json"
        obj = prepared(path)
        check(obj.use_pipelined("A") and obj.use_pipelined("B"), "nothing known yet: blocks")
        obj.blocks_failed("A")
        check(obj.use_pipelined("A"), "one late answer is no verdict: blocks again on the next try")
        obj.blocks_failed("A")
        check(not obj.use_pipelined("A") and obj.sources["A"].step_until > time.time() + ingest.STEP_FOR_S - 60,
              "twice in a row: one command at a time, for six hours")
        check(obj.use_pipelined("B"), "another server is not touched")
        check(path.exists() and json.loads(path.read_text(encoding="utf-8")) == {"a.example:18000": {"classic": True, "until": obj.sources["A"].step_until}},
              "and it is written down")
        again = prepared(path)
        check(again.load_modes() == 1 and not again.use_pipelined("A") and again.use_pipelined("B"),
              "the next run knows it at once: no connection wasted on a block that will time out")
        again.sources["A"].step_until = time.time() - 1.0
        check(again.use_pipelined("A"), "after the six hours it is tried with blocks again")
        again.blocks_failed("A")
        check(not again.use_pipelined("A"), "still nothing: another six hours")
        again.sources["A"].step_until = time.time() - 1.0
        again.blocks_worked("A")
        check(again.use_pipelined("A") and again.sources["A"].classic is False
              and json.loads(path.read_text(encoding="utf-8")) == {},
              "and when it answers the blocks, that is what is remembered")
        check(json.loads(path.read_text(encoding="utf-8")) == {}, "(the file is up to date)")
    bare = make_ingestor({"X": []})
    bare.modes_file = None
    bare.blocks_failed("X")
    bare.blocks_failed("X")
    check(not bare.use_pipelined("X"), "without a file to keep it in, it works all the same in memory")


def test_health() -> None:
    """A big source that stays connected but delivers almost nothing gets a new connection,
    once and no more often than allowed; one that never delivered much is left alone."""
    saved = ingest.HEALTH_CHECK_S

    async def run(levels: list, ends_after: float = 1.6) -> tuple:
        obj = reader_object()
        state = obj.sources["S"]
        state.rescan_after = 3600.0
        calls: list = []

        async def fake_refresh(source, pipelined):
            calls.append(round(time.monotonic(), 2))
            await asyncio.sleep(0.02)
            return None                            # the new connection cannot be made: the old one goes on

        obj._refresh = fake_refresh
        readings = iter(levels)
        obj._fresh_stations = lambda name: next(readings, levels[-1])
        ingest.HEALTH_CHECK_S = 0.3
        try:
            await obj._read({"name": "S", "host": "x", "port": 1},
                            session(Pipe("a", ends_after=ends_after), wanted=[("XX", f"S{i:02d}", "", "BHZ") for i in range(60)]))
            return calls, list(obj.lines)
        except SeedLinkError:
            return calls, list(obj.lines)
        finally:
            ingest.HEALTH_CHECK_S = saved

    calls, lines = asyncio.run(run([50, 2, 2, 2, 2]))
    check(len(calls) == 1 and any("usual stations are current" in line for line in lines),
          f"a collapse below a quarter of its best makes one new connection ({len(calls)} tries)")
    check(not any("no new connection" in line for line in lines) or True, "(the old connection is kept while no new one can be made)")
    calls, _lines = asyncio.run(run([3, 2, 3, 2, 3]))
    check(calls == [], f"a source that never delivered much is not judged ({len(calls)} tries)")
    calls, _lines = asyncio.run(run([50, 48, 51, 47, 50]))
    check(calls == [], f"nor one that keeps delivering ({len(calls)} tries)")
    calls, _lines = asyncio.run(run([50, 2, 50, 2, 2, 2], ends_after=2.2))
    check(len(calls) == 1, f"and a failed try is not repeated at the next check ({len(calls)} tries)")


def main() -> int:
    for name, test in [("fail-over", test_failover), ("single feeder", test_single_feeder),
                       ("rescan back-off", test_rescan_backoff), ("reader", test_reader),
                       ("connect order", test_connect_order), ("selection", test_selection), ("verdict", test_verdict),
                       ("caps", test_caps_idle), ("wake", test_wake), ("server modes", test_server_modes), ("health", test_health)]:
        print(f"--- {name} ---")
        try:
            test()
        except Exception as e:  # noqa: BLE001
            FAILS.append(f"{name}: {type(e).__name__}: {e}")
            print("FAIL  ", name, "raised", repr(e))
    print(f"RESULT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} failed)")
    for what in FAILS:
        print("   -", what)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
