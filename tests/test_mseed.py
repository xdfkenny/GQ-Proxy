"""Compare the Python miniSEED decoders with seisFile / seedCodec (the client's libraries).

1. Real records: tests/fixtures/records were captured live from a dozen SeedLink servers and FDSN
   services with tools/capture_records.py; tools/gqjava/ref.sh decodes them with seisFile
   into tests/fixtures/ref/decode.txt (every sample, start time, time of the last sample).
2. Random records: tests/fixtures/ref/random.txt holds thousands of frames of random bits decoded by
   seedCodec itself (tools/gqjava/GQRandom.java), covering every nibble / dnib combination,
   both byte orders, the other integer encodings and the rejected records.

Run:  python tests/test_mseed.py
"""
from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.fastmseed import decode_many, decode_samples, decode_steim  # noqa: E402
from gqproxy.mseed import parse_record  # noqa: E402

REF = ROOT / "tests" / "fixtures" / "ref"
NAMES = {0: "ASCII", 1: "INT16", 2: "INT24", 3: "INT32", 4: "FLOAT32", 5: "FLOAT64", 10: "Steim1", 11: "Steim2",
         16: "CDSN", 30: "SRO", 32: "INT16-old"}


def real_records() -> tuple[int, int]:
    """Real records; returns (checked, failures)."""
    path = REF / "decode.txt"
    if not path.exists():
        print(f"missing {path}: run tools/capture_records.py and then tools/gqjava/ref.sh")
        return 0, 1
    fails = checked = 0
    encodings: dict = {}
    single = batched = 0.0
    files: dict[str, bytes] = {}
    infos, expected_all = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.split()
        if not w or w[0] != "DEC":
            continue
        name, index = w[1], int(w[2].lstrip("#"))
        keys = ("enc", "fs", "nsamp", "start", "last", "next", "len", "size")
        fields = {kv.split("=")[0]: kv.split("=")[1] for kv in w if kv.split("=")[0] in keys}
        start, last, nxt, nsamp = int(fields["start"]), int(fields["last"]), int(fields["next"]), int(fields["nsamp"])
        expected = np.array([int(x) for x in line.split(":")[1].split()], dtype=np.int64)
        blob = files.setdefault(name, (ROOT / "tests" / "fixtures" / "records" / name).read_bytes())
        off = 0
        for k in range(index + 1):
            (length,) = struct.unpack_from(">I", blob, off)
            off += 4
            if k == index:
                rec = blob[off:off + length]
            off += length
        info = parse_record(rec)
        if info is None:
            fails += 1
            print(f"{name} #{index}: parse_record failed")
            continue
        checked += 1
        encodings[info.encoding] = encodings.get(info.encoding, 0) + 1
        t0 = time.perf_counter()
        mine = decode_samples(info)
        single += time.perf_counter() - t0
        infos.append(info)
        expected_all.append((f"{name} #{index} {info.net}.{info.sta}.{info.cha}.{info.loc or '--'} "
                             f"({NAMES.get(info.encoding, info.encoding)})", expected, start, last, nxt))
    t0 = time.perf_counter()
    many = decode_many(infos)
    batched = time.perf_counter() - t0
    for info, mine, (where, expected, start, last, nxt) in zip(infos, many, expected_all):
        nsamp = info.nsamp
        problems = []
        if mine is None or len(mine) != nsamp:
            fails += 1
            print(f"{where}: python {'None' if mine is None else len(mine)} samples, seisFile {nsamp}")
            continue
        mine = mine.astype(np.int64)
        if not np.array_equal(mine, expected):
            k = int(np.nonzero(mine != expected)[0][0])
            problems.append(f"samples differ (first at {k}: {mine[k]} vs {expected[k]})")
        if info.start_ms != start:
            problems.append(f"start {info.start_ms} vs {start}")
        if info.last_sample_ms != last:
            problems.append(f"last sample {info.last_sample_ms} vs {last}")
        if info.end_ms != nxt:
            problems.append(f"next record start {info.end_ms} vs {nxt}")
        if problems:
            fails += 1
            print(f"{where}: " + "; ".join(problems))
    if checked:
        kinds = ", ".join(f"{NAMES.get(k, k)} x {v}" for k, v in sorted(encodings.items()))
        print(f"real records: {checked} checked ({kinds}), {fails} mismatches; "
              f"{1e6 * single / checked:.0f} us per record one by one, {1e6 * batched / checked:.0f} us in a batch")
    return checked, fails


def random_records() -> tuple[int, int]:
    path = REF / "random.txt"
    if not path.exists():
        print(f"missing {path}: run tools/gqjava/ref.sh")
        return 0, 1
    fails = checked = 0
    kinds: dict = {}
    shown = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.split()
        if not w or w[0] != "RND":
            continue
        if len(w) < 6:
            w.append("")                      # empty data: no hex digits
        encoding, nsamp, swap, outcome = int(w[1]), int(w[2]), w[3] == "1", w[4]
        data = bytes.fromhex(w[5])
        expected = np.array([int(x) for x in line.split(":")[1].split()], dtype=np.int64) if ":" in line else None
        if nsamp == 0:
            # nothing to feed either way (the library may return an empty array or fail)
            checked += 1
            continue
        mine = (decode_steim(data, nsamp, 1 if encoding == 10 else 2, swap) if encoding in (10, 11)
                else decode_samples(_fake(encoding, nsamp, data, swap)))
        kinds[encoding] = kinds.get(encoding, 0) + 1
        checked += 1
        if outcome == "ERR":
            if mine is not None:
                fails += 1
                if shown < 15:
                    shown += 1
                    print(f"random {NAMES.get(encoding, encoding)} nsamp={nsamp} swap={swap}: python returned {len(mine)} "
                          f"samples, the library rejects the record")
            continue
        if mine is None or expected is None or not np.array_equal(mine.astype(np.int64), expected):
            fails += 1
            if shown < 15:
                shown += 1
                if mine is None:
                    got = "None"
                else:
                    bad = np.nonzero(mine.astype(np.int64) != expected)[0]
                    got = (f"{len(mine)} samples vs {len(expected)}" if len(mine) != len(expected) else
                           f"first difference at {int(bad[0])}: {mine[int(bad[0])]} vs {expected[int(bad[0])]} "
                           f"(frames {len(data) // 64})")
                print(f"random {NAMES.get(encoding, encoding)} nsamp={nsamp} swap={swap}: python {got}")
    print(f"random records: {checked} checked ({', '.join(f'{NAMES.get(k, k)} x {v}' for k, v in sorted(kinds.items()))}), "
          f"{fails} mismatches")
    return checked, fails


def _fake(encoding: int, nsamp: int, data: bytes, swap: bool):
    from gqproxy.mseed import RecordInfo
    return RecordInfo(net="XX", sta="TEST", loc="", cha="HHZ", start_ms=0, nsamp=nsamp, sample_rate=100.0,
                      encoding=encoding, reclen=64 + len(data), data_offset=64, little_endian=swap, raw=b"\0" * 64 + data)


def main() -> int:
    from gqproxy import native
    # both implementations are compared with the library: the compiled one and the numpy fallback
    paths = ["numpy"] if not native.available() else ["native", "numpy"]
    state = native._state
    checked = fails = 0
    for path in paths:
        native._state = state if path == "native" else False
        print(f"--- {path} implementation")
        count, bad = real_records()
        checked += count
        fails += bad
        count, bad = random_records()
        checked += count
        fails += bad
    native._state = state
    print(f"records checked: {checked}, mismatches: {fails}")
    print("RESULT:", "PASS" if fails == 0 and checked else "FAIL")
    return 0 if fails == 0 and checked else 1


if __name__ == "__main__":
    sys.exit(main())
