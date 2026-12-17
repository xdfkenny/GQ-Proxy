"""Run only the data layer and the engine for a while, printing what arrives.

Used to check the sources, the station selection and the detector load without the servers:

    python tools/run_ingest.py [seconds] [--no-shake] [--seedlink NAME ...]
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gqproxy.config import load_config  # noqa: E402
from gqproxy.engine.engine import Engine, EngineThread  # noqa: E402
from gqproxy.ingest import Ingestor  # noqa: E402
from gqproxy.inventory import Inventory  # noqa: E402
from gqproxy.utils import process_memory_mb  # noqa: E402


async def main() -> None:
    seconds = 120.0
    names = []
    no_shake = False
    args = sys.argv[1:]
    while args:
        arg = args.pop(0)
        if arg == "--no-shake":
            no_shake = True
        elif arg == "--seedlink":
            names.append(args.pop(0))
        else:
            seconds = float(arg)
    config = load_config()
    if names:
        for source in config["seedlink"]:
            source["enabled"] = source["name"] in names
    if no_shake:
        config["raspberryshake"]["enabled"] = False
    inventory = Inventory(ROOT / "stations" / "inventory.json", config["inventory"]["sources"],
                          config["inventory"]["refresh_hours"])
    print(f"inventory cache: {inventory.load()} channels", flush=True)
    engine = Engine(config["engine"])
    engine.add_listener(lambda kind, payload: engine.log(f"event: {kind}"))
    thread = EngineThread(engine)
    thread.start()
    ingest = Ingestor(engine, inventory, config)
    t0 = time.time()
    await ingest.start()
    print(f"[run] sources started in {time.time() - t0:.0f} s", flush=True)
    try:
        await asyncio.sleep(seconds)
    finally:
        status = ingest.status()
        await ingest.stop()
        thread.stop()
        thread.join(5)
        engine.archive.flush(int(time.time() * 1000))
    print("\n=== sources")
    for state in status["sources"]:
        age = (status and int(time.time() * 1000) - state["last_record_ms"]) / 1000 if state["last_record_ms"] else None
        print(f"  {state['name']:34s} {state['status']:12s} streams {state['streams']:5d} refused {state['refused']:4d} "
              f"records {state['records']:8d} ({state['rate']:6.1f}/s) {state['bytes'] / 1e6:8.2f} MB "
              f"last record {age if age is None else round(age)} s ago  {state['detail'][:70]}"
              + (f" dropped {state['dropped']}" if state["dropped"] else ""))
    print(f"\n=== stations {status['stations']}, with data {status['stations_with_data']}, "
          f"median delay {status['median_delay_ms']} ms; accepted {status['records_accepted']}, "
          f"dropped {status['records_dropped']}")
    print(f"=== engine stats {status['engine']}")
    if "loop_alive" in status["engine"]:
        import time as _t
        print(f"=== engine thread last loop finished {(_t.time() - status['engine']['loop_alive']):.1f} s ago "
              f"(was in {status['engine'].get('loop_where')}); inbox now {len(engine.inbox)}")
    import time as _t
    print(f"=== per-bank queues: " + str({fs: sum(len(b.queue[r]) for r in b.queued) for fs, b in engine.banks.items() if b.queued}))
    print(f"=== skipped streams {status['skipped_streams']}")
    print(f"=== earthquakes {len(engine.earthquakes)}, clusters {len(engine.cluster_analysis.clusters)}")
    rates = {}
    for bank in engine.banks.values():
        rates[bank.fs] = (bank.n, int((bank.status[:bank.n] != 0).sum()), int((bank.status[:bank.n] == 2).sum()))
    print(f"=== detector banks (sample rate: stations, past initialisation, in event): {rates}")
    resident, commit = process_memory_mb()
    print(f"=== process memory: {resident:.0f} MB resident, {commit:.0f} MB committed")
    for line in list(engine.log_lines)[-30:]:
        if "event:" not in line or "quake" in line:
            print("   ", line)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
