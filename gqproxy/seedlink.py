"""SeedLink client (protocol v3): station information, channel selection and continuous reading.

The handshake is the one GlobalQuake uses (HELLO, STATION + SELECT per channel, DATA, END),
in one of two ways, because servers differ in what a STATION command does to the ones before it:

  * the multi-station servers (IRIS, GEONET, GEOfon) keep every station selected and start them
    all with one DATA at the end. The commands go in blocks and the replies are read afterwards,
    since a server answers one command per round trip and waiting ~250 ms for each of thousands
    of stations would take half an hour. Some servers (the SeedLink 3.3 of 2020-2022) leave the
    replies of a block in their output buffer until more input arrives; that shows up as a reply
    timeout ("pipelining not supported") and the caller reconnects and selects command by command;
  * the classic servers (TexNet, IPGP, BGR, ORFEUS, ICGC...) replace the selection with every
    STATION command: they answer OK to all of them and then send only the last station. Each one
    has to be confirmed with its own DATA, which costs three round trips per station.

Which way a server needs is found by using it: the ingest layer watches the first records of a
connection and switches a server that sends one station out of many to the second way.

    client = SeedLinkClient("link.geonet.org.nz", 18000)
    await client.connect()
    xml = await client.info("STREAMS")
    failed = await client.select([("NZ", "ABC", "10", "EHZ"), ...])
    await client.start()                # start(confirmed=True) after a command-by-command selection
    async for record in client.records():
        ...

A channel without location code is selected by its code alone ("SELECT BHZ"); the "--BHZ" form is
refused by several servers.

A station confirmed with DATA does not wait for the others, so records may arrive while the
handshake is still going on; replies and records are therefore told apart by the same reader
(a frame is a packet when it starts with "SL" and a line otherwise). Several DATA commands in one
write get a single answer from some servers (GEONET), which is why they are never sent that way.
"""
from __future__ import annotations

import asyncio
import socket
from collections import deque

from .mseed import parse_record

RECORD_SIZE = 512
PACKET_SIZE = 8 + RECORD_SIZE
SELECT_CHUNK = 100                       # stations per block of commands when pipelining
ADDRESS_TIMEOUT = 8.0                    # per address: the tries that succeed do so within a few retransmits
ADDRESS_ROUNDS = 3                      # every address this many times before giving the host up for now:
                                        # rtserve.earthscope.org answers one SYN in three
SELECT_TIMEOUT = 20.0                    # for the replies to a block of commands

# (host, port) -> the address that answered last time. A host often has several
# addresses and not all of them answer, so the one that worked goes first.
_LAST_GOOD: dict[tuple[str, int], tuple] = {}


class SeedLinkError(Exception):
    pass


class SeedLinkClient:
    def __init__(self, host: str, port: int = 18000, timeout: float = 90.0):
        self.host, self.port, self.timeout = host, int(port), float(timeout)
        self.server = self.organization = ""
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._buffer = bytearray()
        self._pending: deque[bytes] = deque()      # records that arrived while a reply was expected
        self.closed = True

    # ----------------------------------------------------------------- session
    async def connect(self) -> tuple[str, str]:
        """Open the session: the TCP connection, then HELLO.

        A host usually resolves to several addresses and some of them never answer: one of
        the two of rtserve.earthscope.org drops most attempts, and ``asyncio.open_connection``
        gives up on the whole host when the first address times out, so a server that is up
        was reported as down. Every address is tried on its own instead, the one that
        answered the last time first, and the error names the addresses that were tried.
        """
        loop = asyncio.get_running_loop()
        try:
            infos = await asyncio.wait_for(loop.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM), 15.0)
        except (OSError, asyncio.TimeoutError) as e:
            raise SeedLinkError(f"cannot resolve {self.host}: {e!r}") from None
        addresses = list(dict.fromkeys((info[0], info[4]) for info in infos))
        if not addresses:
            raise SeedLinkError(f"{self.host} has no address")
        good = _LAST_GOOD.get((self.host, self.port))
        if good in addresses:
            addresses.remove(good)
            addresses.insert(0, good)

        failures = []
        for _round in range(ADDRESS_ROUNDS):
            for family, address in addresses:
                raw_socket = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
                raw_socket.setblocking(False)
                try:
                    await asyncio.wait_for(loop.sock_connect(raw_socket, (address[0], self.port)), ADDRESS_TIMEOUT)
                except (OSError, asyncio.TimeoutError) as e:
                    raw_socket.close()
                    failures.append(f"{address[0]} ({type(e).__name__})")
                    continue
                self._reader, self._writer = await asyncio.open_connection(sock=raw_socket)
                _LAST_GOOD[(self.host, self.port)] = (family, address)
                break
            else:
                continue
            break
        else:
            raise SeedLinkError(f"cannot connect to {self.host}:{self.port} ({len(failures)} tries): "
                                + ", ".join(dict.fromkeys(failures)))
        self.closed = False
        self._buffer.clear()
        self._pending.clear()
        try:
            self._writer.write(b"HELLO\r\n")
            await self._writer.drain()
            self.server = (await self._line()).decode("ascii", "replace")
            self.organization = (await self._line()).decode("ascii", "replace")
        except (asyncio.IncompleteReadError, OSError, asyncio.TimeoutError) as e:
            await self.close()
            raise SeedLinkError(f"{self.host}:{self.port} did not answer HELLO: {e!r}") from None
        return self.server, self.organization

    async def close(self) -> None:
        self.closed = True
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:  # noqa: BLE001
                pass
            self._writer = None

    # ------------------------------------------------------------------ framing
    def _parse(self) -> tuple | None:
        """The next complete frame in the buffer, or None when it has not arrived in full."""
        buf = self._buffer
        if buf[:2] == b"SL":                           # a packet: 8-byte header, then the record
            if len(buf) < PACKET_SIZE:
                return None
            header, record = bytes(buf[:8]), bytes(buf[8:PACKET_SIZE])
            del buf[:PACKET_SIZE]
            return ("info" if header[:6] == b"SLINFO" else "record", header, record)
        end = buf.find(b"\n")
        if end < 0:
            if len(buf) > 64 * 1024:
                raise SeedLinkError(f"{self.host}: {len(buf)} bytes that are neither a reply nor a packet")
            return None
        line = bytes(buf[:end]).rstrip(b"\r")
        del buf[:end + 1]
        return "line", line, None

    async def _frame(self, timeout: float) -> tuple:
        """("line", text, None), ("record", header, record) or ("info", header, record).

        Raises asyncio.TimeoutError when nothing complete arrives within ``timeout`` and
        IncompleteReadError when the server closes the connection.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            frame = self._parse()
            if frame is not None:
                return frame
            left = deadline - loop.time()
            if left <= 0:
                raise asyncio.TimeoutError
            data = await asyncio.wait_for(self._reader.read(65536), left)
            if not data:
                raise asyncio.IncompleteReadError(b"", None)
            self._buffer += data

    async def _line(self, timeout: float | None = None) -> bytes:
        """A command reply; records that come before it are kept for the reader."""
        while True:
            kind, line, record = await self._frame(timeout or self.timeout)
            if kind == "line":
                return line
            if kind == "record":
                self._pending.append(record)

    async def _packet(self) -> bytes:
        """The next data record; INFO packets and stray lines are skipped."""
        while True:
            if self._pending:
                return self._pending.popleft()
            kind, _header, record = await self._frame(self.timeout)
            if kind == "record":
                return record

    # --------------------------------------------------------------------- INFO
    async def info(self, what: str = "STREAMS") -> str:
        """An INFO document (STREAMS: every channel the server serves, with its last record time)."""
        self._writer.write(f"INFO {what}\r\n".encode())
        await self._writer.drain()
        parts: list[bytes] = []
        while True:
            try:
                kind, header, record = await self._frame(self.timeout)
            except (asyncio.IncompleteReadError, OSError) as e:
                raise SeedLinkError(f"{self.host}: connection lost during INFO {what}") from e
            if kind != "info":
                if kind == "record":
                    self._pending.append(record)
                continue
            parsed = parse_record(record)
            parts.append(record[parsed.data_offset if parsed else 64:].split(b"\x00")[0])
            if header[6:8] == b"  ":                 # the terminating packet carries the end of the document
                break
        return b"".join(parts).decode("utf-8", "replace")

    # ---------------------------------------------------------------- selection
    async def _exchange(self, commands: list[str], timeout: float | None = None) -> list[bytes]:
        """Send commands in one write and read one reply each."""
        self._writer.write("".join(f"{command}\r\n" for command in commands).encode())
        await self._writer.drain()
        return [await self._line(timeout) for _ in commands]

    @staticmethod
    def _refused(net: str, sta: str, selectors: list[str], replies: list[bytes]) -> tuple:
        selector = selectors[0]
        reply = next((r for r in replies if r != b"OK"), replies[-1])
        return (net, sta, selector[:-3] if len(selector) > 3 else "", selector[-3:], reply.decode("ascii", "replace"))

    async def select(self, streams, pipelined: bool = True) -> list[tuple]:
        """Select channels; returns the (net, sta, loc, cha, reply) the server refused.

        Two ways, for two kinds of server (see the module docstring):

        * ``pipelined``: the STATION and SELECT commands of all the stations go in blocks and
          the replies are read afterwards. Nothing is confirmed here; ``start`` sends one DATA
          for everybody, which is what the multi-station servers (IRIS, GEONET, GEOfon) expect.
        * command by command: every station is confirmed with its own DATA as soon as it is
          accepted. Three round trips per station, so it is for the servers that answer one
          command at a time and keep only the last station otherwise (TexNet, IPGP, BGR...).
          It also works on the multi-station ones, just slowly.
        """
        wanted: dict[tuple, list[str]] = {}
        for net, sta, loc, cha in streams:
            selector = f"{loc}{cha}" if loc and loc.strip() else cha
            selectors = wanted.setdefault((net, sta), [])
            if selector not in selectors:
                selectors.append(selector)
        refused = []
        stations = list(wanted)
        if not pipelined:                       # one round trip per command, never two together
            for net, sta in stations:
                selectors = wanted[(net, sta)]
                replies = []
                try:
                    replies.append((await self._exchange([f"STATION {sta} {net}"]))[0])
                    for selector in selectors:
                        replies.append((await self._exchange([f"SELECT {selector}"]))[0])
                    if all(reply == b"OK" for reply in replies):
                        replies.append((await self._exchange(["DATA"]))[0])
                except (asyncio.IncompleteReadError, OSError, asyncio.TimeoutError) as e:
                    raise SeedLinkError(f"{self.host}: connection lost while selecting stations ({e!r})") from e
                if not all(reply == b"OK" for reply in replies):
                    refused.append(self._refused(net, sta, selectors, replies))
            return refused
        for start in range(0, len(stations), SELECT_CHUNK):
            block = stations[start:start + SELECT_CHUNK]
            commands = []
            for net, sta in block:
                commands.append(f"STATION {sta} {net}")
                commands.extend(f"SELECT {selector}" for selector in wanted[(net, sta)])
            try:
                replies = await self._exchange(commands, SELECT_TIMEOUT)
            except asyncio.TimeoutError:
                raise SeedLinkError("pipelining not supported") from None
            except (asyncio.IncompleteReadError, OSError) as e:
                raise SeedLinkError(f"{self.host}: connection lost while selecting stations ({e!r})") from e
            position = 0
            for net, sta in block:
                mine = replies[position:position + 1 + len(wanted[(net, sta)])]
                position += len(mine)
                if not all(reply == b"OK" for reply in mine):
                    refused.append(self._refused(net, sta, wanted[(net, sta)], mine))
        return refused

    async def start(self, confirmed: bool = False) -> None:
        """End the handshake: DATA for every station selected, then END.

        ``confirmed``: the stations were selected command by command and each already got its
        DATA, so only END remains.
        """
        if not confirmed:
            self._writer.write(b"DATA\r\n")
            await self._writer.drain()
            reply = await self._line()
            if reply != b"OK":
                raise SeedLinkError(f"{self.host}: DATA answered {reply!r}")
        self._writer.write(b"END\r\n")
        await self._writer.drain()

    # ------------------------------------------------------------------- reading
    async def records(self):
        """miniSEED records as they arrive; ends with SeedLinkError when the connection is lost or idle."""
        idle = 0
        while True:
            try:
                record = await self._packet()
            except asyncio.TimeoutError:
                idle += 1
                if idle >= 2:
                    raise SeedLinkError(f"{self.host}: no data for {int(self.timeout * 1.5)} s")
                continue
            except (asyncio.IncompleteReadError, OSError) as e:
                raise SeedLinkError(f"{self.host}: connection lost ({e!r})") from e
            idle = 0
            yield record
