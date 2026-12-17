"""A connection the far end keeps closing does not get a reopening every few seconds.

On 2026-12-11, from 04:40 to 06:02 local, the RaspberryShake service closed the proxy's
connection thirty seconds after it opened, 129 times in a row. Every reopening had subscribed
the 2,800 streams again, because the wait before a retry started over as soon as a connection
was up. It now starts over only on a connection that held for STABLE_CONNECTION_S.

    python tests/test_reconnect_backoff.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gqproxy.ingest as ingest  # noqa: E402
from gqproxy.ingest import Ingestor  # noqa: E402
from gqproxy.ws import WebSocketError  # noqa: E402

fails: list[str] = []
REAL_SLEEP = asyncio.sleep


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


class FakeCaps:
    """The RaspberryShake service: accepts everything, and drops the connection `life` s later."""

    life = 0.0

    def __init__(self, *args, **kwargs):
        self.ids: list = []

    async def connect(self) -> None:
        pass

    async def streams(self):
        return []

    async def subscribe(self, wanted, start) -> None:
        self.ids = list(wanted)

    async def close(self) -> None:
        pass

    async def records(self, idle: float):
        loop = asyncio.get_running_loop()
        until = loop.time() + type(self).life
        while loop.time() < until:
            await REAL_SLEEP(0.01)
        raise WebSocketError("connection lost")
        yield                                      # never reached: this is an async generator


async def play(life: float, rounds: int) -> list:
    """Run the RaspberryShake loop against the fake service; the wait before each retry."""
    FakeCaps.life = life
    ing = Ingestor.__new__(Ingestor)
    ing.running = True
    state = SimpleNamespace(status="idle", detail="", streams=0, connects=1, down_since=0.0, opened_at=0.0, errors=0)
    ing.sources = {"RaspberryShake": state}
    ing.assignment = {"RaspberryShake": [("AM", "S1", "", "EHZ"), ("AM", "S2", "", "EHZ")]}
    ing.log = lambda message: None
    waits: list = []

    async def quick(delay: float) -> None:
        waits.append(delay)
        if len(waits) >= rounds:
            ing.running = False
        await REAL_SLEEP(0)

    with mock.patch.object(ingest, "CapsClient", FakeCaps), mock.patch.object(ingest, "STABLE_CONNECTION_S", 0.2), \
            mock.patch.object(ingest.asyncio, "sleep", quick):
        try:
            await asyncio.wait_for(ing._run_caps({"url": "wss://nowhere/caps/", "streams_per_connection": 1500}), 30)
        except asyncio.TimeoutError:
            pass
    return waits


short = asyncio.run(play(0.05, 6))
check("a connection closed at once: the wait keeps growing instead of starting over",
      short == [5, 10, 20, 40, 60, 60], str(short))
held = asyncio.run(play(0.35, 4))
check("a connection that held: every retry starts from the shortest wait", held == [5, 5, 5, 5], str(held))
check("the threshold is two minutes", ingest.STABLE_CONNECTION_S == 120.0)
check("both source loops start the wait over only on a connection that held",
      ingest.__file__ and "if opened and time.monotonic() - opened >= STABLE_CONNECTION_S:" in
      Path(ingest.__file__).read_text(encoding="utf-8") and
      Path(ingest.__file__).read_text(encoding="utf-8").count("if opened and time.monotonic() - opened >= STABLE_CONNECTION_S:") == 2)

print(f"RESULT test_reconnect_backoff: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
