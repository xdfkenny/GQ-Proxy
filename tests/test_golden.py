"""Byte-for-byte check of gqproxy.jser against the JVM.

The golden files in tests/fixtures/golden were written by ObjectOutputStream using the real
GlobalQuake 1.1.2 classes (tools/gqjava/GQTool.java golden). The same
deterministic samples are rebuilt here with the Python writer and must match
exactly; every file is also read back with the Python reader.

Run:  python tests/test_golden.py
"""
from __future__ import annotations

import struct
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy import gqwire as W  # noqa: E402
from gqproxy.jser import (Truncated, JArray, JEnum, JEnumValue, JFloat, JList, JObj, JUUID,  # noqa: E402
                          JDouble, JLong, JavaReader, JavaWriter, JObject, mutf8_decode, mutf8_encode)

GOLDEN = ROOT / "tests" / "fixtures" / "golden"
M64 = (1 << 64) - 1


class Builder:
    """Mirror of GQTool.build(): same values in the same sequence-number order."""

    LIST_ELEMENTS = {
        "AdvancedHypocenterData": "@Float",
        "PolygonConfidenceIntervalData": "@Float",
        "LocationConfidenceIntervalData": W.PolygonConfidenceIntervalData.desc,
        "ArchivedQuakePacket": W.ArchivedEventData.desc,
        "StationsInfoPacket": W.StationInfoData.desc,
        "StationsIntensityPacket": W.StationIntensityData.desc,
    }

    def __init__(self):
        self.seq = 0

    def nxt(self):
        v = self.seq
        self.seq += 1
        return v

    def build(self, ty, owner=None):
        n = self.nxt()
        if ty == "I":
            return -1000 - n * 7
        if ty == "J":
            return -900_000_000_000 - n * 1_000_003
        if ty == "F":
            return struct.unpack(">f", struct.pack(">f", -0.25 - n * 1.5))[0]
        if ty == "B":          # (byte) (-n - 1)
            return ((-n - 1 + 128) % 256) - 128
        if ty == "D":
            return -0.125 - n * 2.25
        if ty == "Z":
            return (n & 1) == 1
        if ty == W.STRING_T:
            return f's{n} ñ 中文 😀 "quote" back\\slash'
        if ty == W.UUID_T:
            return JUUID(uuid.UUID(int=(((0x0123456789ABCDEF + n) & M64) << 64) | ((0xFEDCBA9876543210 + n * 0x101) & M64)))
        if ty == "@Float":
            return JFloat(struct.unpack(">f", struct.pack(">f", -0.25 - self.nxt() * 1.5))[0])
        if ty == W.INPUT_TYPE_T:
            return JEnum(W.INPUT_TYPE, W.INPUT_TYPES[n % len(W.INPUT_TYPES)])
        if ty == W.BYTES_T:
            return JArray("B", bytes(((i * 31 + n) & 0xFF) for i in range(512)))
        if ty == W.LIST_T:
            elem = self.LIST_ELEMENTS[owner]
            items = [self.build(elem, None if elem == "@Float" else W.BY_DESC[elem].rel.rsplit(".", 1)[-1])
                     for _ in range(3)]
            return JList(items)
        spec = W.BY_DESC[ty]
        return spec(**{name: self.build(t, spec.rel.rsplit(".", 1)[-1]) for name, t in spec.components})


def java_bytes(obj) -> bytes:
    w = JavaWriter()
    w.start()
    w.write_object(obj)
    return w.getvalue()


def plain(v):
    """Expected Python value of a builder output, as the reader should return it."""
    if isinstance(v, JUUID):
        return v.u
    if isinstance(v, (JFloat, JDouble, JLong)):
        return v.v
    if isinstance(v, JEnum):
        return JEnumValue(v.cd.name, v.name)
    if isinstance(v, JArray):
        return np.frombuffer(bytes(v.data), dtype=">i1") if v.code == "B" else np.asarray(v.data)
    if isinstance(v, JList):
        return [plain(x) for x in v.items]
    if isinstance(v, list):
        return [plain(x) for x in v]
    if isinstance(v, JObj):
        return {k: plain(x) for k, x in v.values.items()}
    return v


def expected_tree(v):
    if isinstance(v, JObj):
        return {k: expected_tree(x) for k, x in v.values.items()}
    if isinstance(v, JList):
        return [expected_tree(x) for x in v.items]
    if isinstance(v, list):
        return [expected_tree(x) for x in v]
    return plain(v)


def actual_tree(o):
    if isinstance(o, JObject):
        return {k: actual_tree(x) for k, x in o.fields.items()}
    if isinstance(o, list):
        return [actual_tree(x) for x in o]
    return o


def same(a, b, path="root") -> list:
    """Deep comparison that reports every differing leaf."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        if set(a) != set(b):
            out.append(f"{path}: field sets differ {sorted(set(a) ^ set(b))}")
        for k in a:
            if k in b:
                out += same(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += same(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if isinstance(a, bytes):
            a = np.frombuffer(a, dtype=">i1")
        if isinstance(b, bytes):
            b = np.frombuffer(b, dtype=">i1")
        if a.shape == b.shape and np.array_equal(a, b):
            return []
        return [f"{path}: array contents differ"]
    if isinstance(a, uuid.UUID) or isinstance(b, uuid.UUID):
        return [] if isinstance(a, uuid.UUID) and isinstance(b, uuid.UUID) and a == b else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if a is b else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, float) and isinstance(b, float):
        return [] if (a == b or (np.isnan(a) and np.isnan(b))) else [f"{path}: {a!r} != {b!r}"]
    return [] if type(a) is type(b) and a == b else [f"{path}: {a!r} ({type(a).__name__}) != {b!r} ({type(b).__name__})"]


def main() -> int:
    files = sorted(GOLDEN.glob("*.bin"))
    if not files:
        print("no golden files: run GQTool golden first")
        return 2
    byte_fail = read_fail = 0
    checked = 0
    for f in files:
        data = f.read_bytes()
        name = f.stem
        if name.endswith("_unmod"):
            continue
        b = Builder()
        if name.startswith("jdk_"):
            kind = name[4:]
            if kind == "ArrayList":
                obj = JList([JFloat(1.5), JFloat(-2.5), JFloat(3.25)])
            elif kind == "unmodList":
                obj = JList([JFloat(1.5), JFloat(-2.5), JFloat(3.25)])
            elif kind == "nested":
                obj = [JList([JFloat(1.5), JFloat(-2.5), JFloat(3.25)]), "x"]
            elif kind == "UUID":
                obj = JUUID(uuid.UUID(int=(0x0123456789ABCDEF << 64) | 0xFEDCBA9876543210))
            elif kind == "Float":
                obj = JFloat(1.5)
            elif kind == "String":
                obj = "hello ñ 中文"
            elif kind == "LongString":
                obj = "x" * 70000
            elif kind == "Enum":
                obj = JEnum(W.INPUT_TYPE, "VELOCITY")
            elif kind == "HashMap":
                continue          # the writer never produces HashMaps; read-only below
            else:
                continue
            # jdk_unmodList / jdk_nested are JDK-21 container shapes the writer does not emit
            if kind in ("unmodList", "nested"):
                continue
        elif name == "InputType":
            obj = JEnum(W.INPUT_TYPE, "UNKNOWN")          # n = 0 -> first constant
        else:
            spec = W.BY_SIMPLE_NAME[name]
            obj = b.build(spec.desc, spec.rel.rsplit(".", 1)[-1])
        checked += 1
        try:
            mine = java_bytes(obj)
        except Exception as e:
            byte_fail += 1
            print(f"WRITE ERROR {name}: {type(e).__name__}: {e}")
            continue
        if mine != data:
            byte_fail += 1
            k = next((i for i, (x, y) in enumerate(zip(mine, data)) if x != y), min(len(mine), len(data)))
            print(f"BYTE MISMATCH {name}: python {len(mine)} B, java {len(data)} B, first diff at {k:#x}: "
                  f"{mine[k:k + 12].hex(' ')} vs {data[k:k + 12].hex(' ')}")
    print(f"byte-identical: {checked - byte_fail}/{checked}")

    # ---- read back everything, including the shapes the writer does not emit
    for f in files:
        data = f.read_bytes()
        name = f.stem
        try:
            r = JavaReader(data)
            r.read_header()
            got = r.read_object()
            if r.p != len(data):
                raise ValueError(f"{len(data) - r.p} trailing bytes")
        except Exception as e:
            read_fail += 1
            print(f"READ ERROR {name}: {type(e).__name__}: {e}")
            continue
        if name.startswith("jdk_"):
            continue
        if name.startswith("InputType"):
            assert got == JEnumValue("net.globalquake.utils.InputType", "UNKNOWN"), got
            continue
        b = Builder()
        spec = W.BY_SIMPLE_NAME[name.replace("_unmod", "")]
        exp = expected_tree(b.build(spec.desc, spec.rel.rsplit(".", 1)[-1]))
        diffs = same(exp, actual_tree(got))
        if diffs:
            read_fail += 1
            print(f"READ MISMATCH {name}: {diffs[:4]}")

    # ---- the JDK container shapes the reader must understand
    r = JavaReader((GOLDEN / "jdk_unmodList.bin").read_bytes())
    r.read_header()
    assert r.read_object() == [1.5, -2.5, 3.25], "unmodifiable list"
    r = JavaReader((GOLDEN / "jdk_nested.bin").read_bytes())
    r.read_header()
    assert r.read_object() == [[1.5, -2.5, 3.25], "x"], "nested list"
    r = JavaReader((GOLDEN / "jdk_HashMap.bin").read_bytes())
    r.read_header()
    assert r.read_object() == {"a": 1.0, "b": 2.0}, "HashMap"
    r = JavaReader((GOLDEN / "jdk_LongString.bin").read_bytes())
    r.read_header()
    assert r.read_object() == "x" * 70000, "long string"

    # ---- the real server's own bytes (captured by the user's earlier project, JDK 17 forms)
    real = Path(r"D:\dev\vrem-monitor\gq_java\server_reply.bin")
    if real.exists():
        r = JavaReader(real.read_bytes())
        r.read_header()
        first = r.read_object()
        assert first.simple == "HandshakeSuccessfulPacket" and isinstance(first["instanceID"], uuid.UUID), first
        entries, indexing, packets = [], set(), 0
        while True:
            try:
                pkt = r.read_object()
            except Truncated:          # the capture ends mid-packet: it was cut by hand
                break
            assert pkt.simple == "StationsIntensityPacket", pkt
            assert isinstance(pkt["stationsIndexing"], uuid.UUID), pkt["stationsIndexing"]
            assert isinstance(pkt["intensities"], list), pkt["intensities"]
            indexing.add(pkt["stationsIndexing"])
            entries += pkt["intensities"]
            packets += 1
        for e in entries:
            assert e.simple == "StationIntensityData", e
            assert set(e.fields) == {"index", "maxIntensity", "delayS", "eventMode"}, e.fields
            assert isinstance(e["index"], int) and isinstance(e["eventMode"], bool), e
        assert packets >= 3 and len(indexing) == 1 and entries, (packets, indexing)
        print(f"real server capture decoded: handshake + {packets} StationsIntensityPackets, {len(entries)} entries "
              f"(first: {dict(entries[0].fields)}), one stationsIndexing UUID")

    # ---- modified UTF-8 corner cases
    for s in ["", "ascii", "nul\x00byte", "ñ中文", "emoji 😀 pair", "\x00\x00", "a\x00😀"]:
        assert mutf8_decode(mutf8_encode(s)) == s, repr(s)
    assert mutf8_encode("\x00") == b"\xc0\x80"
    assert mutf8_encode("😀") == b"\xed\xa0\xbd\xed\xb8\x80"

    # ---- incremental reader used on the socket
    pr = W.PacketReader()
    w = W.PacketWriter()
    stream = w.encode(W.HeartbeatPacket()) + w.encode(W.HeartbeatPacket())
    pr.push(stream[:5])
    assert pr.pop() is None
    pr.push(stream[5:])
    assert pr.pop()[0] == "HeartbeatPacket" and pr.pop()[0] == "HeartbeatPacket" and pr.pop() is None

    print(f"read-back OK: {len(files) - read_fail}/{len(files)}")
    return 0 if (byte_fail == 0 and read_fail == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
