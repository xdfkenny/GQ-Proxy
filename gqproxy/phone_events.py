"""Records of what a phone node's sensor saw around a detection.

A VREM-S node keeps its last seconds of raw three-axis acceleration and, when its own sensor
shows a strong movement or when the proxy tells it to, writes them down as one file:

    magic   8 bytes  "VREVEVT1"
    header  uint32 little-endian length, then that many bytes of UTF-8 JSON
    data    n records of 20 bytes: int64 epoch ms, int32 x, int32 y, int32 z: the
            acceleration in micro-m/s^2 (1e6 counts per m/s^2), in the sensor's axes

The header says node, lat, lon, alt, trigger_ms (the moment the record was asked for), reason
("shake": the phone's own sensor moved; "pick": the proxy's picker saw a P wave on this node;
"cluster", "quake": the proxy saw or located something nearby; "test": asked by hand), rate,
n, pre_ms, post_ms, peak (m/s^2: the largest departure from the resting acceleration in the
record) and app (the VREM-S version that wrote it).

Why it exists: on 2026-12-10 an M4.6 struck 25 km from Caracas. Three stations were alive
within 300 km, the network needed 105 s for a first solution, and what the phones in the city
measured in those seconds went with the live stream. The records are what there is to work
with afterwards.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"VREVEVT1"
HEADER_MAX = 16_384
RECORD = np.dtype([("t", "<i8"), ("x", "<i4"), ("y", "<i4"), ("z", "<i4")])   # 20 bytes
SCALE = 1_000_000.0                      # counts per m/s^2


def encode(header: dict, data: np.ndarray) -> bytes:
    """The file for one record; ``data`` is either an (n, 4) array of t, x, y, z or already
    in the record's own form, in both cases in the record's own units."""
    blob = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(blob) > HEADER_MAX:
        raise ValueError("header too long")
    if data.dtype == RECORD:
        records = data
    else:
        columns = np.asarray(data)
        if columns.ndim != 2 or columns.shape[1] != 4:
            raise ValueError("the data must be n rows of t, x, y, z")
        records = np.empty(len(columns), dtype=RECORD)
        for index, name in enumerate("txyz"):
            records[name] = columns[:, index]
    return MAGIC + struct.pack("<I", len(blob)) + blob + records.tobytes()


def decode(blob: bytes) -> tuple[dict, np.ndarray]:
    if len(blob) < 12 or blob[:8] != MAGIC:
        raise ValueError("not a VREM event record")
    (length,) = struct.unpack_from("<I", blob, 8)
    if not 0 < length <= HEADER_MAX or 12 + length > len(blob):
        raise ValueError("bad header length")
    header = json.loads(blob[12:12 + length].decode("utf-8"))
    rest = len(blob) - 12 - length
    if rest % RECORD.itemsize:
        raise ValueError("data is not a whole number of records")
    data = np.frombuffer(blob, dtype=RECORD, count=rest // RECORD.itemsize, offset=12 + length)
    return header, data


def read(path) -> tuple[dict, np.ndarray]:
    return decode(Path(path).read_bytes())


def summary(header: dict, data: np.ndarray) -> dict:
    """What the record holds, in physical units."""
    out = {"node": header.get("node"), "reason": header.get("reason"), "samples": int(len(data)),
           "app": header.get("app")}
    if not len(data):
        return out
    t = data["t"].astype(np.int64)
    acc = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64) / SCALE
    # the resting acceleration: gravity and the phone's own offset, taken from the first
    # seconds, as the detector on the phone does
    base = acc[: max(1, min(len(acc), 100))].mean(axis=0)
    rest = acc - base
    mag = np.sqrt((rest ** 2).sum(axis=1))
    peak = int(mag.argmax())
    seconds = (t[-1] - t[0]) / 1000.0
    out.update({
        "start_ms": int(t[0]), "end_ms": int(t[-1]), "seconds": round(seconds, 2),
        "rate": round((len(t) - 1) / seconds, 1) if seconds > 0 else 0.0,
        "peak_ms": int(t[peak]), "peak_m_s2": round(float(mag[peak]), 3),
        "peak_after_trigger_ms": int(t[peak]) - int(header.get("trigger_ms") or t[peak]),
        "axis_peaks_m_s2": [round(float(v), 3) for v in np.abs(rest).max(axis=0)],
        "strong_seconds": round(float((t[mag > 0.1 * mag[peak]][-1] - t[mag > 0.1 * mag[peak]][0]) / 1000.0), 2),
        "baseline_m_s2": round(float(np.sqrt((base ** 2).sum())), 3),
    })
    return out
