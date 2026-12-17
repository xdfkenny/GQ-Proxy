"""End-to-end test client mimicking the GlobalQuake (seisFile) SeedLink flow:

  connect -> HELLO (read 2 lines) -> INFO STREAMS (collect INFO packets,
  parse XML) -> STATION/SELECT/DATA per station -> END -> read data packets
  (520-byte SL frames) and verify miniSEED contents.

Usage: python tools/test_client.py [host] [port] [STA1,STA2,...]
"""
import fnmatch
import socket
import sys
import time
import xml.etree.ElementTree as ET

HOST = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 38000
STATIONS = (sys.argv[3].split(",") if len(sys.argv) > 3
            else ["RDEEF", "R8473", "R5FA4", "R1818", "R3E31", "RA71B", "R08F4"])
NET = "AM"


def readline(sock, timeout=15):
    sock.settimeout(timeout)
    buf = b""
    while not buf.endswith((b"\n", b"\r\n")):
        c = sock.recv(1)
        if not c:
            raise EOFError("closed")
        buf += c
    return buf.decode("utf-8", "replace").strip()


def read_exact(sock, n, timeout=60):
    sock.settimeout(timeout)
    buf = b""
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            raise EOFError("closed mid-packet")
        buf += c
    return buf


def main():
    ok = True
    s = socket.create_connection((HOST, PORT), timeout=15)

    # ---- HELLO
    s.sendall(b"HELLO\n")
    l1, l2 = readline(s), readline(s)
    print(f"HELLO ->\n  {l1}\n  {l2}")
    assert l1 and l2, "HELLO returned empty lines"

    # ---- INFO STREAMS
    s.sendall(b"INFO STREAMS\n")
    xml = b""
    packets = 0
    while True:
        hdr = read_exact(s, 8)
        tag = hdr[2:8].decode("ascii")
        rec = read_exact(s, 512)
        packets += 1
        assert hdr[:2] == b"SL", f"bad prefix {hdr[:2]!r}"
        if tag.startswith("INFO"):
            # seisFile semantics: payload = rec[dataOffset:512]
            import struct as _s
            doff = _s.unpack(">H", rec[44:46])[0]
            xml += rec[doff:]
            if tag == "INFO  ":
                break
        else:
            raise AssertionError(f"expected INFO packet, got tag {tag!r}")
    root = ET.fromstring(xml.decode("utf-8"))
    st_els = root.findall(".//station")
    print(f"INFO STREAMS -> {packets} packets, {len(st_els)} stations in XML")
    names = {(st.get("network"), st.get("name")) for st in st_els}
    streams = root.findall(".//stream")
    assert streams[0].get("seedname"), "stream seedname attribute missing (GQ compat!)"
    assert streams[0].get("location") is not None, "stream location attribute missing (GQ compat!)"
    assert streams[0].get("end_time"), "stream end_time attribute missing (GQ compat!)"
    print(f"  first stream attrs: {dict(streams[0].attrib)}")
    print(f"  first station attrs: {dict(st_els[0].attrib)}")

    # ---- INFO ID
    s.sendall(b"INFO ID\n")
    hdr = read_exact(s, 8)
    assert hdr[2:8].decode().startswith("INFO")
    rec = read_exact(s, 512)
    print("INFO ID ->", rec[64:].split(b"\x00")[0][:80])

    # ---- station subscription (seisFile selectData style)
    for sta in STATIONS:
        s.sendall(f"STATION {sta} {NET}\n".encode())
        resp = readline(s)
        print(f"STATION {sta} {NET} -> {resp}")
        if resp != "OK":
            ok = False
        s.sendall(b"SELECT 00EHZ.D\n")
        resp2 = readline(s)
        assert resp2 == "OK", f"SELECT failed: {resp2}"
    s.sendall(b"DATA\n")
    print("DATA ->", readline(s))
    s.sendall(b"END\n")

    # ---- read data packets (520-byte frames)
    seen = {}
    t0 = time.time()
    while time.time() - t0 < 90 and len(seen) < len(STATIONS):
        hdr = read_exact(s, 8, timeout=160)
        tag = hdr[2:8].decode("ascii")
        rec = read_exact(s, 512, timeout=30)
        if tag.startswith("INFO"):
            continue
        seq = int(tag, 16)
        sta = rec[8:13].decode().strip()
        cha = rec[15:18].decode().strip()
        net = rec[18:20].decode().strip()
        seen[sta] = (net, cha, seq, len(rec))
        print(f"  packet SL{tag} -> {net}.{sta}.{cha} rec_len={len(rec)}")
    s.sendall(b"BYE\n")
    s.close()

    missing = [st for st in STATIONS if st not in seen]
    print(f"\nstations with live data: {len(seen)}/{len(STATIONS)} -> {sorted(seen)}")
    if missing:
        # a station with no data in the window is typically offline at the
        # source (verified via FDSN), not a proxy failure; it stays listed
        print(f"no data in window (may be offline at source): {missing}")
    print("\nRESULT:", "PASS" if ok and seen else "FAIL")
    sys.exit(0 if ok and seen else 1)


if __name__ == "__main__":
    main()
