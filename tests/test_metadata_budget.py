"""The proxy does not wait on the metadata services to start, nor to take new stations.

On 2026-12-11 one metadata service that did not answer kept the start waiting for more than ten
minutes: a network not fetched for a day is asked for again, each service with a timeout of three
minutes, one network after another, and no station was analysed meanwhile.

    python tests/test_metadata_budget.py
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gqproxy.ingest as ingest  # noqa: E402
from gqproxy.ingest import Ingestor  # noqa: E402

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


ing = Ingestor.__new__(Ingestor)               # only the two attributes the method uses
lines: list[str] = []
ing.log = lines.append
BUDGET = ingest.METADATA_BUDGET_S


async def scenario(delay: float, work_seconds: float) -> tuple:
    """`_bounded` on a coroutine that takes `work_seconds`; returns (seconds waited, result, lines)."""
    lines.clear()

    async def work():
        await asyncio.sleep(work_seconds)
        return 42

    ingest.METADATA_BUDGET_S = delay
    began = time.monotonic()
    result = await ing._bounded(work(), "the metadata of the live networks")
    return time.monotonic() - began, result, list(lines)


waited, result, logged = asyncio.run(scenario(5.0, 0.05))
check("work that finishes in time is waited for and its result given back", result == 42 and waited < 1 and logged == [],
      f"{waited:.2f} s, {result}, {logged}")


async def slow_one() -> tuple:
    lines.clear()
    ingest.METADATA_BUDGET_S = 0.3
    began = time.monotonic()
    result = await ing._bounded(asyncio.sleep(30, result=7), "the metadata of the live networks")
    return time.monotonic() - began, result


async def main() -> None:
    task = asyncio.ensure_future(slow_one())
    waited, result = await task
    return waited, result


loop = asyncio.new_event_loop()
waited, result = loop.run_until_complete(main())
check("work that does not finish is left after the budget: the caller goes on, with no result",
      0.25 <= waited <= 1.0 and result is None, f"{waited:.2f} s, {result}")
check("and a line says so, naming what is still being fetched",
      len(lines) == 1 and "still being fetched after 0 s" in lines[0] and "the metadata of the live networks" in lines[0], str(lines))
pending = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task(loop) and not t.done()]
check("the fetch itself is still running in the background", len(pending) == 1, str(len(pending)))
for task in pending:
    task.cancel()
loop.run_until_complete(asyncio.sleep(0.05))
loop.close()

source = (ROOT / "gqproxy" / "ingest.py").read_text(encoding="utf-8")
check("nothing waits on the metadata services without the budget any more",
      "await self.inventory.ensure(" not in source and "await self.inventory.complete(" not in source)
check("the budget is the one chosen for that day (twenty seconds; the tests below change it in passing)",
      isinstance(BUDGET, float) and BUDGET == 20.0, str(BUDGET))

print(f"RESULT test_metadata_budget: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
