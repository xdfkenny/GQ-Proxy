"""miniSEED v2 record parsing (fixed header, blockettes 100 and 1000).

Only parsing lives here; the sample decoders are in fastmseed.py. Records are
forwarded to the client verbatim by the proxy, this module just tells the data
layer which station a record belongs to and when its samples start.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import datetime, timezone

# data encoding formats (blockette 1000, field 3); the numbers the client's library handles are the ones decoded
DE_ASCII = 0
DE_INT16 = 1
DE_INT24 = 2
DE_INT32 = 3
DE_FLOAT32 = 4
DE_FLOAT64 = 5
DE_STEIM1 = 10
DE_STEIM2 = 11
DE_CDSN = 16
DE_SRO = 30
DE_INT16_OLD = 32

_FIXED = struct.Struct(">6scB5s2s3s2sHHBBBxHHhhBBBBiHH")
_BLOCKETTE_HEAD = struct.Struct(">HH")
_FLOAT = struct.Struct(">f")
_MS_PER_DAY = 86400000


@dataclass
class RecordInfo:
    net: str
    sta: str
    loc: str
    cha: str
    start_ms: int            # time of the first sample, Unix milliseconds
    nsamp: int
    sample_rate: float
    encoding: int            # -1 when the record carries no blockette 1000
    reclen: int
    data_offset: int
    little_endian: bool = False
    valid: bool = True       # False when the start time is not a usable date
    raw: bytes = field(repr=False, default=b"")

    @property
    def key(self) -> str:
        return f"{self.net}.{self.sta}"

    @property
    def cha_key(self) -> str:
        return f"{self.loc or '--'}.{self.cha}"

    @property
    def seed_id(self) -> str:
        """NET.STA.LOC.CHA with an empty location kept empty."""
        return f"{self.net}.{self.sta}.{self.loc}.{self.cha}"

    @property
    def start(self) -> datetime:
        return datetime.fromtimestamp(self.start_ms / 1000.0, tz=timezone.utc)

    @property
    def last_sample_ms(self) -> int:
        """Time of the last sample: start + (nsamp - 1) / rate."""
        if self.nsamp and self.sample_rate > 0:
            return self.start_ms + int((self.nsamp - 1) / self.sample_rate * 1000.0)
        return self.start_ms

    @property
    def end_ms(self) -> int:
        """Start time of the following record: start + nsamp / rate."""
        if self.nsamp and self.sample_rate > 0:
            return self.start_ms + int(self.nsamp / self.sample_rate * 1000.0)
        return self.start_ms

    @property
    def end(self) -> datetime:
        return datetime.fromtimestamp(self.end_ms / 1000.0, tz=timezone.utc)

    @property
    def last_sample(self) -> datetime:
        return datetime.fromtimestamp(self.last_sample_ms / 1000.0, tz=timezone.utc)


def _days_from_civil(y: int, m: int, d: int) -> int:
    """Days between 1970-01-01 and the given proleptic Gregorian date."""
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def btime_to_ms(year: int, day: int, hour: int, minute: int, sec: int, fract: int) -> int | None:
    """Start time in Unix ms from the fixed header fields, or None when the date is not usable.

    ``fract`` is in 0.0001 s units; the result keeps whole milliseconds like
    ``Instant.toEpochMilli()`` in the client.
    """
    if year < 1970 or year > 2100 or day < 1 or hour > 23 or minute > 59 or sec > 59:
        return None
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    if day > (366 if leap else 365):
        return None
    days = _days_from_civil(year, 1, 1) + day - 1
    return days * _MS_PER_DAY + ((hour * 60 + minute) * 60 + sec) * 1000 + fract // 10


def _header_rate(factor: int, multiplier: int) -> float:
    """Sample rate from the header factor / multiplier (SEED: a multiplier of 0 means 1)."""
    if factor == 0:
        return 0.0
    m = multiplier if multiplier != 0 else 1
    rate = abs(factor) if factor > 0 else 1.0 / abs(factor)
    return rate * (m if m > 0 else 1.0 / abs(m))


def parse_record(rec: bytes) -> RecordInfo | None:
    if len(rec) < 48:
        return None
    try:
        (_seq, _indicator, _reserved, sta, loc, cha, net, year, day, hour, minute, sec,
         fract, nsamp, factor, multiplier, _activity, _io, _quality, nblk,
         _time_correction, data_offset, blockette_offset) = _FIXED.unpack_from(rec)
        start_ms = btime_to_ms(year, day, hour, minute, sec, fract)
        rate = _header_rate(factor, multiplier)
        encoding, word_order, reclen = -1, 1, 512
        offset, seen = blockette_offset, 0
        # walk the blockette chain: 1000 gives the encoding, 100 an exact sample rate
        while nblk > seen and 48 <= offset <= len(rec) - 8 and seen < 32:
            btype, nxt = _BLOCKETTE_HEAD.unpack_from(rec, offset)
            if btype == 1000:
                encoding, word_order, reclen_byte = rec[offset + 4], rec[offset + 5], rec[offset + 6]
                reclen = 1 << reclen_byte if reclen_byte < 24 else 512
            elif btype == 100:
                rate = _FLOAT.unpack_from(rec, offset + 4)[0]
            seen += 1
            if nxt <= offset:
                break
            offset = nxt
        if data_offset == 0:
            data_offset = 64
        valid = start_ms is not None
        return RecordInfo(
            net=net.decode("ascii", "replace").strip(), sta=sta.decode("ascii", "replace").strip(),
            loc=loc.decode("ascii", "replace").strip(), cha=cha.decode("ascii", "replace").strip(),
            start_ms=start_ms or 0, nsamp=nsamp, sample_rate=rate, encoding=encoding, reclen=reclen,
            data_offset=data_offset, little_endian=word_order == 0, valid=valid, raw=rec)
    except (struct.error, IndexError):
        return None


def record_length(rec: bytes, default_reclen: int = 512) -> int:
    """Length of the record that starts at rec[0], from its blockette 1000."""
    try:
        nblk, offset = rec[39], struct.unpack_from(">H", rec, 46)[0]
        seen = 0
        while nblk > seen and 48 <= offset <= len(rec) - 8 and seen < 32:
            btype, nxt = _BLOCKETTE_HEAD.unpack_from(rec, offset)
            if btype == 1000:
                exponent = rec[offset + 6]
                return 1 << exponent if exponent < 24 else default_reclen
            seen += 1
            if nxt <= offset:
                break
            offset = nxt
    except (struct.error, IndexError):
        pass
    return default_reclen


def split_records(buf: bytes, default_reclen: int = 512) -> list[bytes]:
    """Split a stream of back-to-back miniSEED records (e.g. an FDSN response body)."""
    out = []
    i = 0
    n = len(buf)
    while i + 48 <= n:
        reclen = record_length(buf[i:i + 512], default_reclen)
        if reclen < 64 or reclen > 65536 or i + reclen > n:
            break
        out.append(buf[i:i + reclen])
        i += reclen
    return out
