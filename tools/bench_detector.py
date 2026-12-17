"""Throughput of the per-station detector: N stations at one sample rate, records of a given length
arriving in G staggered phases (the worst case is every station on its own phase).

Usage: python tools/bench_detector.py [stations] [fs] [record_s] [phases] [seconds]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.detector import StationBank  # noqa: E402

T0 = 1_700_000_000_000
LAG_MS = 1500                      # a record reaches the proxy this long after its last sample


def bench(stations: int, fs: float, record_s: float, phases: int, seconds: float) -> None:
    bank = StationBank(fs, log_seconds=200.0, store_minutes=5.0)
    rng = np.random.default_rng(1)
    n = int(round(fs * record_s))
    rec_ms = int(round(record_s * 1000))
    ids = [bank.add_station({"id": f"S{i}", "sensitivity": 1e9, "input": "VELOCITY"}) for i in range(stations)]
    noise = np.clip(rng.normal(0, 30, (stations, n + 2)), -2**31, 2**31 - 1).astype(np.int32)   # decoded counts
    next_k = [0] * phases                       # records delivered so far per phase
    cpu = fed = 0.0
    idle_cpu = 0.0
    steps = idle_steps = 0
    longest = 0.0
    total_ms = int(seconds * 1000)
    for tick in range(0, total_ms, 100):
        now = T0 + tick + 2000
        t0 = time.process_time()
        for p in range(phases):
            phase_ms = p * rec_ms // phases
            while next_k[p] * rec_ms + phase_ms + rec_ms + LAG_MS <= now - T0:
                start = T0 + next_k[p] * rec_ms + phase_ms
                for i in range(p, stations, phases):
                    bank.feed(ids[i], start, noise[i, :n])
                    fed += 1
                    steps += n
                next_k[p] += 1
        bank.tick(now)
        longest = max(longest, time.process_time() - t0)   # longest the network loop would be blocked
        if tick % 1000 == 0:
            bank.second(now)
        dt = time.process_time() - t0
        cpu += dt
        if tick >= 16_000:
            idle_cpu += dt
            idle_steps = steps
    measured = max(seconds - 16.0, 1.0)
    engine = "compiled" if bank.native else "numpy"
    print(f"[{engine}] {stations:5d} stations  fs={fs:g}  record {record_s:g} s  phases={phases:3d}: "
          f"{100 * idle_cpu / measured:6.1f}% of one core once running ({fed / seconds:,.0f} records/s, "
          f"{steps / seconds:,.0f} samples/s, {1e6 * idle_cpu / max(idle_steps, 1):.3f} us per sample, "
          f"longest tick {longest * 1000:.0f} ms)")


if __name__ == "__main__":
    a = sys.argv[1:]
    stations = int(a[0]) if a else 1000
    fs = float(a[1]) if len(a) > 1 else 100.0
    record_s = float(a[2]) if len(a) > 2 else 1.0
    phases = int(a[3]) if len(a) > 3 else 1
    seconds = float(a[4]) if len(a) > 4 else 20.0
    bench(stations, fs, record_s, phases, seconds)
