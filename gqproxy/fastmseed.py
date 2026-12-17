"""Fast miniSEED v2 sample decoders (Steim1, Steim2, INT16/24/32, CDSN, SRO), vectorised with numpy.

Thousands of stations deliver several records per second each, so decoding has
to cost tens of microseconds per record: every field a word can hold is
extracted at once and the frame's nibbles select the right ones.

The result is what the GlobalQuake client's library (seedCodec 1.2.0, called by
seisFile's DataRecord.decompress()) returns, including its corner cases:
  * in Steim records the first value of the first data word is the difference
    to the previous record, not a sample: the samples are X0 followed by the
    running sum of the remaining differences;
  * words with an undefined nibble / dnib combination contribute nothing;
  * a record holding fewer values than its header claims samples is rejected
    (None), surplus values are ignored;
  * floating point records yield no integer samples (getAsInt() returns null
    there), so they are rejected too.
tests/test_mseed.py compares the output with the library, on real records and
on random ones.
"""
from __future__ import annotations

import numpy as np

from . import native
from .mseed import (DE_ASCII, DE_CDSN, DE_FLOAT32, DE_FLOAT64, DE_INT16, DE_INT16_OLD, DE_INT24, DE_INT32,  # noqa: F401
                    DE_SRO, DE_STEIM1, DE_STEIM2, RecordInfo, parse_record, record_length, split_records)  # noqa: F401

# nibble i describes word i of a frame; word 0 is the header word that holds the nibbles
_NIBBLE_SHIFT = np.array([30 - 2 * i for i in range(16)], dtype=np.int32)[None, :]
_SLOT = np.arange(7, dtype=np.int32)[None, None, :]

# (right shift, bit width) of every value a data word can hold
_FIELDS_STEIM1 = ((24, 8), (16, 8), (8, 8), (0, 8), (16, 16), (0, 16), (0, 32))
_FIELDS_STEIM2 = ((0, 30), (15, 15), (0, 15), (20, 10), (10, 10), (0, 10),
                  (24, 6), (18, 6), (12, 6), (6, 6), (0, 6),
                  (25, 5), (20, 5), (15, 5), (10, 5), (5, 5), (0, 5),
                  (24, 4), (20, 4), (16, 4), (12, 4), (8, 4), (4, 4), (0, 4),
                  (24, 8), (16, 8), (8, 8), (0, 8),
                  (0, 32))
_WHOLE_WORD = {1: 6, 2: 28}
_CDSN_SHIFT = np.array([0, 2, 4, 7], dtype=np.int32)

_TABLES: dict = {}


def _tables(steim: int, swap: bool):
    """Per (nibble, dnib): which fields a word holds and how many of them."""
    key = (steim, swap)
    tables = _TABLES.get(key)
    if tables is not None:
        return tables
    if steim == 1:
        # little-endian records: four bytes and the two 16-bit differences come out in reverse order
        layouts = {1: [3, 2, 1, 0] if swap else [0, 1, 2, 3], 2: [5, 4] if swap else [4, 5], 3: [6]}
    else:
        # little-endian records: the four bytes come out in reverse order (they are read one by one)
        layouts = {1: [27, 26, 25, 24] if swap else [24, 25, 26, 27],
                   2: {1: [0], 2: [1, 2], 3: [3, 4, 5]},
                   3: {0: [6, 7, 8, 9, 10], 1: [11, 12, 13, 14, 15, 16], 2: list(range(17, 24))}}
    slots = np.zeros((8, 4, 7), dtype=np.intp)
    count = np.zeros((8, 4), dtype=np.int32)
    for nibble in (1, 2, 3):
        for dnib in range(4):
            layout = layouts[nibble]
            if isinstance(layout, dict):
                layout = layout.get(dnib, [])
            count[nibble, dnib] = len(layout)
            slots[nibble, dnib, :len(layout)] = layout
            # rows 4..7 stand for the first three words of the first frame, where a zero nibble makes a word a plain value
            count[4 + nibble, dnib] = len(layout)
            slots[4 + nibble, dnib] = slots[nibble, dnib]
    for dnib in range(4):
        count[4, dnib] = 1
        slots[4, dnib, 0] = _WHOLE_WORD[steim]
    shift = np.array([f[0] for f in (_FIELDS_STEIM1 if steim == 1 else _FIELDS_STEIM2)], dtype=np.int32)[None, None, :]
    mask = np.array([-1 if f[1] == 32 else (1 << f[1]) - 1 for f in (_FIELDS_STEIM1 if steim == 1 else _FIELDS_STEIM2)],
                    dtype=np.int32)[None, None, :]
    sign = np.array([0 if f[1] == 32 else 1 << (f[1] - 1) for f in (_FIELDS_STEIM1 if steim == 1 else _FIELDS_STEIM2)],
                    dtype=np.int32)[None, None, :]
    tables = _TABLES[key] = (slots, count, shift, mask, sign)
    return tables


def _steim_values(block: np.ndarray, steim: int, swap: bool):
    """Every value of ``block`` (records x bytes, the byte count a multiple of 64) in stream order.

    Returns the values, how many belong to each frame, the number of records and the frames per record.
    """
    records, length = block.shape
    frames = length // 64
    slots, count, shift, mask, sign = _tables(steim, swap)
    words = block.view("<i4" if swap else ">i4").reshape(records * frames, 16).astype(np.int32)
    nibble = (words[:, :1] >> _NIBBLE_SHIFT) & 3
    first = np.arange(0, records * frames, frames)
    nibble[first, :3] |= 4
    dnib = (words >> 30) & 3
    values = ((words[:, :, None] >> shift) & mask) ^ sign
    values -= sign
    candidates = np.take_along_axis(values, slots[nibble, dnib], axis=2)
    keep = _SLOT < count[nibble, dnib][:, :, None]
    return candidates[keep], keep.sum(axis=(1, 2)), records, frames


def _steim_finish(values, per_frame, records, frames, nsamps) -> list:
    """Integrate the values of every record; None where the library throws."""
    per_frame = per_frame.reshape(records, frames)
    bounds = np.concatenate(([0], np.cumsum(per_frame.sum(axis=1))))
    out = []
    for r in range(records):
        segment = values[bounds[r]:bounds[r + 1]]
        wanted = nsamps[r]
        if per_frame[r, 0] < 4 or len(segment) - 3 < wanted:
            out.append(None)
            continue
        rest = segment[3:]
        samples = np.cumsum(rest[:wanted], dtype=np.int32)
        samples += segment[1:2] - rest[0:1]          # int32 arithmetic wraps like Java's int
        out.append(samples)
    return out


def decode_steim(data: bytes, nsamp: int, steim: int, swap: bool = False) -> np.ndarray | None:
    """Samples of one Steim record body (int32), or None when the library would reject it."""
    if nsamp <= 0 or len(data) == 0 or len(data) % 64:
        return None
    if native.available():
        return native.decode_steim(data, nsamp, steim, swap)
    return _decode_steim_numpy(data, nsamp, steim, swap)


def _decode_steim_numpy(data: bytes, nsamp: int, steim: int, swap: bool = False) -> np.ndarray | None:
    values, per_frame, _, _ = _steim_values(np.frombuffer(data, dtype=np.uint8).reshape(1, len(data)), steim, swap)
    if per_frame[0] < 4 or len(values) - 3 < nsamp:
        return None
    rest = values[3:]
    samples = np.cumsum(rest[:nsamp], dtype=np.int32)
    samples += values[1:2] - rest[0:1]              # int32 arithmetic wraps like Java's int
    return samples


def decode_steim1_fast(data: bytes, nsamp: int, swap: bool = False) -> np.ndarray | None:
    return decode_steim(data, nsamp, 1, swap)


def decode_steim2_fast(data: bytes, nsamp: int, swap: bool = False) -> np.ndarray | None:
    return decode_steim(data, nsamp, 2, swap)


decode_steim1 = decode_steim1_fast
decode_steim2 = decode_steim2_fast


def decode_steim_batch(bodies: list[bytes], nsamps: list[int], steim: int, swap: bool = False) -> list:
    """Decode several Steim record bodies of equal length (a multiple of 64) in one vectorised pass."""
    if not bodies:
        return []
    block = np.frombuffer(b"".join(bodies), dtype=np.uint8).reshape(len(bodies), len(bodies[0]))
    values, per_frame, records, frames = _steim_values(block, steim, swap)
    return _steim_finish(values, per_frame, records, frames, nsamps)


def _shorts(data: bytes, n: int, swap: bool) -> np.ndarray | None:
    """16-bit values as int32, read like the library's bytesToShort()."""
    if len(data) < 2 * n:
        return None
    if not swap:
        return np.frombuffer(data, dtype=">i2", count=n).astype(np.int32)
    b = np.frombuffer(data, dtype=np.uint8, count=2 * n).reshape(n, 2).astype(np.int32)
    # the library adds both bytes before shifting them when swapping, so the low byte is always zero
    return ((b[:, 0] + b[:, 1]) & 0xFF).astype(np.int8).astype(np.int32) << 8


def _decode_plain(encoding: int, data: bytes, n: int, swap: bool) -> np.ndarray | None:
    order = "<" if swap else ">"
    if encoding in (DE_INT16, DE_INT16_OLD):
        return _shorts(data, n, swap)
    if encoding == DE_INT32:
        if len(data) < 4 * n:
            return None
        return np.frombuffer(data, dtype=order + "i4", count=n).astype(np.int32)
    if encoding == DE_INT24:
        if len(data) < 3 * n:
            return None
        b = np.frombuffer(data, dtype=np.int8, count=3 * n).reshape(n, 3).astype(np.int32)
        if swap:
            b = b[:, ::-1]
        return (b[:, 0] << 16) + ((b[:, 1] & 0xFF) << 8) + (b[:, 2] & 0xFF)
    if encoding == DE_CDSN:
        s = _shorts(data, n, swap)
        if s is None:
            return None
        return np.left_shift((s & 0x3FFF) - 8191, _CDSN_SHIFT[(s >> 14) & 3])
    if encoding == DE_SRO:
        if len(data) < 2 * n:
            return None
        b = np.frombuffer(data, dtype=np.int8, count=2 * n).reshape(n, 2).astype(np.int32)
        j = ((b[:, 0] & 0xF) << 8) | (b[:, 1] & 0xFF)
        j = np.where(j >= 2048, j - 4096, j)
        return np.left_shift(j, (10 - ((b[:, 0] & 0xF0) >> 4)) & 31)
    return None      # ASCII, floats (no integer samples), unknown


def _decodable(info: RecordInfo) -> bool:
    return info.nsamp > 0 and info.valid and info.data_offset < len(info.raw)


def decode_samples(info: RecordInfo) -> np.ndarray | None:
    """Samples of one record as int32, or None where the client's library would fail (the record is then dropped)."""
    if not _decodable(info):
        return None
    data = info.raw[info.data_offset:]
    if info.encoding in (DE_STEIM1, DE_STEIM2):
        return decode_steim(data, info.nsamp, 1 if info.encoding == DE_STEIM1 else 2, info.little_endian)
    return _decode_plain(info.encoding, data, info.nsamp, info.little_endian)


def decode_many(infos: list[RecordInfo]) -> list[np.ndarray | None]:
    """decode_samples() for a batch; without the native library the Steim records are decoded in one vectorised pass."""
    if native.available():
        return [decode_samples(info) for info in infos]
    out: list = [None] * len(infos)
    groups: dict = {}
    for i, info in enumerate(infos):
        if not _decodable(info):
            continue
        data = info.raw[info.data_offset:]
        if info.encoding in (DE_STEIM1, DE_STEIM2):
            if len(data) % 64 == 0:
                groups.setdefault((info.encoding, len(data), info.little_endian), []).append(i)
        else:
            out[i] = _decode_plain(info.encoding, data, info.nsamp, info.little_endian)
    for (encoding, _, swap), ids in groups.items():
        steim = 1 if encoding == DE_STEIM1 else 2
        decoded = decode_steim_batch([infos[i].raw[infos[i].data_offset:] for i in ids], [infos[i].nsamp for i in ids],
                                     steim, swap)
        for i, samples in zip(ids, decoded):
            out[i] = samples
    return out
