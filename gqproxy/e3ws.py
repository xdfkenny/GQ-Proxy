"""The single-station fast path: a phone pick, E3WS's source estimate, a candidate circle.

When the native detector picks a P wave on a phone node, the proxy already has (or is about
to have) 15 s of that node's three axes around the pick. This sends them to the E3WS sidecar
(its own interpreter and xgboost 1.6.1, see tools/e3ws_service.py) and, if the answer is a
credible earthquake, publishes a candidate warning circle at the estimated epicenter — before
the multi-station cluster has four picks and five stations, which is what makes the blind
zone of a thin network the whole country.

The sidecar refines the P with the E3WS PICK model, reads MAG/DIS/DEP/BAZ from 3 s of P and
returns the epicenter. Here we only gate on the obvious: a refined P that stayed near the
native one, a finite epicenter and a magnitude floor.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import time
import urllib.request
import uuid

import numpy as np

WINDOW_BEFORE_MS = 10_000          # 7 s before the P + the PICK window's 4 s before it
WINDOW_AFTER_MS = 5_000            # 3 s after the P + room for the PICK to move it
MAX_PICK_AGE_MS = 20_000           # older than this and the node's ring no longer covers it
P_TOLERANCE_MS = 1_500             # how far the refined P may move from the native one


class Candidate:
    """The minimum a cluster needs to become a warning circle on the clients.

    The nativeserver broadcasts it as a cluster packet; the phone server asks the nodes near
    it to record. It is not in the engine's cluster list: the real cluster, when it forms,
    keeps its own uuid and replaces the circle with the located quake."""

    def __init__(self, lat: float, lon: float, level: int = 1) -> None:
        self.uuid = uuid.uuid4()
        self.anchor_lat = float(lat)
        self.anchor_lon = float(lon)
        self.level = int(level)
        self.assigned: dict = {}


class E3wsFastPath:
    def __init__(self, engine, phone, config: dict, log) -> None:
        self.engine = engine
        self.phone = phone
        self.log = log
        self.enabled = bool(config.get("enabled", False))
        self.url = str(config.get("url", "http://127.0.0.1:8799")).rstrip("/") + "/source"
        self.min_magnitude = float(config.get("min_magnitude", 3.0))
        self.max_wait_s = float(config.get("max_wait_s", 8.0))
        self.pick_wait_s = float(config.get("pick_wait_s", 5.0))
        self.level = int(config.get("level", 1))
        self.timeout_s = float(config.get("timeout_s", 20.0))

    # ---------------------------------------------------------------- trigger
    def pick(self, connection, event) -> None:
        """Called in the engine thread when the phone's detector creates an event.

        The detector announces the event before its P picker has computed the arrival
        (``p_wave`` is 0 at creation and set on a later tick), so the wait happens in the
        loop: the HZ window cannot be cut before the P is known."""
        if not self.enabled:
            return
        loop = getattr(self.phone, "loop", None)
        if loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._from_event(connection, event), loop)

    async def _from_event(self, connection, event) -> None:
        deadline = time.monotonic() + self.pick_wait_s
        while time.monotonic() < deadline:
            p_wave = int(getattr(event, "p_wave", 0) or 0)
            if p_wave:
                age = int(time.time() * 1000) - p_wave
                if age < -2000 or age > MAX_PICK_AGE_MS:
                    self.log(f"[e3ws] {connection.node}: pick is {age} ms from now; no estimate")
                    return
                await self._estimate(connection, p_wave)
                return
            await asyncio.sleep(0.1)
        self.log(f"[e3ws] {connection.node}: the picker set no P time in {self.pick_wait_s:g} s; no estimate")

    async def _estimate(self, connection, p_wave: int) -> None:
        try:
            start_ms = p_wave - WINDOW_BEFORE_MS
            end_ms = p_wave + WINDOW_AFTER_MS
            deadline = time.monotonic() + self.max_wait_s
            while time.monotonic() < deadline:
                extent = connection.axis.extent()
                if extent is not None and extent[0] <= start_ms and extent[1] >= end_ms:
                    break
                if extent is not None and extent[1] >= end_ms and extent[0] > start_ms:
                    self.log(f"[e3ws] {connection.node}: the ring starts after the P window; no estimate")
                    return
                await asyncio.sleep(0.2)
            window = connection.axis.window(start_ms, end_ms)
            if window is None:
                self.log(f"[e3ws] {connection.node}: the P window never arrived whole; no estimate")
                return
            payload = payload_for(connection, p_wave, start_ms, window)
            answer = await asyncio.get_running_loop().run_in_executor(None, self._post, payload)
            if answer is None:
                return
            self._publish(connection, p_wave, answer)
        except Exception as exc:  # noqa: BLE001 - the fast path must never break the phone ingest
            self.log(f"[e3ws] {getattr(connection, 'node', '?')}: estimate failed: {exc!r}")

    def _post(self, payload: dict):
        body = json.dumps(payload).encode()
        request = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as reply:
                answer = json.load(reply)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[e3ws] sidecar at {self.url} failed: {type(exc).__name__}: {exc}")
            return None
        if not isinstance(answer, dict) or "error" in answer:
            self.log(f"[e3ws] sidecar answered an error: {str(answer)[:200]}")
            return None
        return answer

    def _publish(self, connection, p_wave: int, answer: dict) -> None:
        try:
            magnitude = float(answer["magnitude"])
            distance = float(answer["distance_km"])
            depth = float(answer["depth_km"])
            baz = float(answer["baz_deg"])
            lat, lon = float(answer["lat"]), float(answer["lon"])
            refined = int(answer.get("p_ms", p_wave))
        except (KeyError, TypeError, ValueError) as exc:
            self.log(f"[e3ws] {connection.node}: malformed answer: {exc!r}")
            return
        if not all(math.isfinite(v) for v in (magnitude, distance, depth, baz, lat, lon)):
            return
        shift = refined - p_wave
        if abs(shift) > P_TOLERANCE_MS:
            self.log(f"[e3ws] {connection.node}: PICK moved the onset {shift:+d} ms; not trusting it")
            return
        if magnitude < self.min_magnitude:
            self.log(f"[e3ws] {connection.node}: M{magnitude:.1f} at {distance:.0f} km is below the "
                     f"candidate floor (M{self.min_magnitude:.1f}); not published")
            return
        candidate = Candidate(lat, lon, self.level)
        self.log(f"[e3ws] {connection.node}: M{magnitude:.1f}, {distance:.0f} km, depth {depth:.0f} km, "
                 f"baz {baz:+.0f} deg -> candidate at {lat:.3f},{lon:.3f} (PICK {shift:+d} ms, "
                 f"{answer.get('took_ms', '?')} ms)")
        note = getattr(self.engine, "note_hint", None)
        if note is not None:
            note(lat, lon, magnitude, int(time.time() * 1000))
        self.engine.fire("cluster_level_up", candidate)


def payload_for(connection, p_wave: int, start_ms: int, window) -> dict:
    """The sidecar request: station, coordinates, rate and the three axes as base64 int32."""
    station = getattr(connection, "station", None)
    lat = float(getattr(station, "lat", getattr(connection, "lat", 0.0)))
    lon = float(getattr(station, "lon", getattr(connection, "lon", 0.0)))
    x, y, z = window
    return {
        "station": f"VR.{getattr(connection, 'node', '?')}",
        "lat": lat, "lon": lon,
        "rate": float(connection.axis.rate),
        "start_ms": int(start_ms), "p_ms": int(p_wave),
        "x": base64.b64encode(np.asarray(x, dtype="<i4").tobytes()).decode(),
        "y": base64.b64encode(np.asarray(y, dtype="<i4").tobytes()).decode(),
        "z": base64.b64encode(np.asarray(z, dtype="<i4").tobytes()).decode(),
    }
