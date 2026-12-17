"""Tests for the E3WS fast path: window payload, gating and the candidate circle."""
import asyncio
import base64
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gqproxy.e3ws import E3wsFastPath, payload_for  # noqa: E402
from gqproxy.three_axis import AxisRing  # noqa: E402

checks = 0


def check(condition, message):
    global checks
    checks += 1
    assert condition, message


class FakeEngine:
    def __init__(self):
        self.fired = []
        self.hints = []

    def fire(self, kind, payload):
        self.fired.append((kind, payload))

    def note_hint(self, lat, lon, magnitude, at_ms):
        self.hints.append((lat, lon, magnitude, at_ms))


class FakePhone:
    def __init__(self, loop):
        self.loop = loop
        self.lines = []

    def log(self, message):
        self.lines.append(message)


def make_connection(p_wave, seconds=20.0, rate=100.0, start_early_ms=10_000):
    ring = AxisRing(seconds=seconds)
    start = p_wave - start_early_ms
    n = int((start_early_ms + 5_000) * rate / 1000.0)
    samples = np.stack([np.arange(n), np.arange(n) + 1, np.arange(n) + 2], axis=1).astype(np.int32)
    ring.add(start, rate, samples)
    station = SimpleNamespace(lat=10.48, lon=-66.88, net="VR", sta="HOME1")
    return SimpleNamespace(node="HOME1", station=station, lat=10.48, lon=-66.88, axis=ring)


class FakePath(E3wsFastPath):
    def __init__(self, *args, answer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.answer = answer
        self.payloads = []

    def _post(self, payload):
        self.payloads.append(payload)
        return self.answer


def good_answer(**overrides):
    answer = {"magnitude": 4.6, "distance_km": 55.0, "depth_km": 20.0, "baz_deg": -30.0,
              "lat": 10.9, "lon": -66.5, "p_ms": 0, "pick_prob": 0.2, "took_ms": 900}
    answer.update(overrides)
    return answer


def run_case(answer, p_shift=0, wait=0.1):
    loop = asyncio.new_event_loop()
    engine, phone = FakeEngine(), FakePhone(loop)
    path = FakePath(engine, phone, {"enabled": True, "min_magnitude": 3.0, "max_wait_s": wait}, phone.log,
                    answer=dict(answer, p_ms=int(time.time() * 1000) - 3000 + p_shift) if answer else None)
    p_wave = int(time.time() * 1000) - 3000
    conn = make_connection(p_wave)
    return engine, phone, path, conn, p_wave


engine, phone, path, conn, p_wave = run_case(good_answer())
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(path._estimate(conn, p_wave))
check(len(engine.fired) == 1, f"one candidate expected, got {engine.fired}")
kind, candidate = engine.fired[0]
check(kind == "cluster_level_up", f"candidate fired as cluster_level_up: {kind}")
check(abs(candidate.anchor_lat - 10.9) < 1e-9 and abs(candidate.anchor_lon + 66.5) < 1e-9,
      f"candidate at the estimated epicenter: {candidate.anchor_lat},{candidate.anchor_lon}")
check(candidate.level == 1, "level 1 by default")
check(engine.hints and abs(engine.hints[0][0] - 10.9) < 1e-9 and engine.hints[0][2] == 4.6,
      "the candidate also seeds the locator (note_hint)")
check(len(path.payloads) == 1, "the sidecar was called once")
payload = path.payloads[0]
for key in ("x", "y", "z"):
    raw = base64.b64decode(payload[key])
    check(len(raw) == 1500 * 4, f"{key}: 1500 int32 samples, got {len(raw)} bytes")
check(payload["rate"] == 100.0 and payload["p_ms"] == p_wave, "payload carries rate and pick")
check(payload["station"] == "VR.HOME1" and abs(payload["lat"] - 10.48) < 1e-9, "payload carries the station")

# --- below the magnitude floor: nothing is published ---------------------------------
engine, phone, path, conn, p_wave = run_case(good_answer(magnitude=2.1))
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(path._estimate(conn, p_wave))
check(not engine.fired, "a weak estimate is not a candidate")
check(any("below the candidate floor" in line for line in phone.lines), "and the log says why")

# --- the PICK moved too far: not trusted ---------------------------------------------
engine, phone, path, conn, p_wave = run_case(good_answer(), p_shift=2500)
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(path._estimate(conn, p_wave))
check(not engine.fired, "a PICK that jumped 2.5 s is not trusted")

# --- the ring does not cover the window: no post -------------------------------------
engine, phone, path, conn, p_wave = run_case(good_answer(), wait=0.2)
conn.axis.reset()
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(path._estimate(conn, p_wave))
check(not path.payloads and not engine.fired, "no window, no request, no candidate")

# --- the detector announces the event before its P time exists: wait for it ----------
class LatePick:
    def __init__(self, p_wave, delay_s):
        self._p, self._t0, self._delay = p_wave, time.monotonic(), delay_s

    @property
    def p_wave(self):
        return self._p if time.monotonic() - self._t0 >= self._delay else 0


engine, phone, path, conn, p_wave = run_case(good_answer(), wait=0.2)
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(path._from_event(conn, LatePick(p_wave, 0.2)))
check(len(engine.fired) == 1, "a P time that arrives a moment later is still used")
check(engine.fired and engine.fired[0][0] == "cluster_level_up", "and the candidate is published")

engine, phone, path, conn, p_wave = run_case(good_answer(), wait=0.1)
path.pick_wait_s = 0.3
loop = asyncio.new_event_loop()
asyncio.set_event_loop(loop)
loop.run_until_complete(path._from_event(conn, LatePick(p_wave, 60.0)))
check(not engine.fired and any("set no P time" in line for line in phone.lines),
      "an event whose P never arrives is dropped with a log line")

# --- payload_for uses the connection's coordinates ------------------------------------
conn = make_connection(int(time.time() * 1000))
window = conn.axis.window(conn.axis.extent()[0], conn.axis.extent()[0] + 1000)
payload = payload_for(conn, int(time.time() * 1000), conn.axis.extent()[0], window)
check(payload["station"] == "VR.HOME1" and payload["lon"] == -66.88, "payload_for: station and longitude")

print(f"e3ws fast path: {checks} checks passed")
