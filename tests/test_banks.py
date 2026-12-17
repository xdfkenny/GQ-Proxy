"""One picker bank per nominal sample rate.

The jitter a recorder declares around a round rate must not multiply the banks. Keyed by the
exact numbers, the proxy on the server had 180 banks seventeen minutes after a start and
9.5 GB of memory after twenty hours (2026-12-09), and stations hopped between banks with
their analysis reset at every record.

Run:  python tests/test_banks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gqproxy.engine.engine import Engine, nominal_rate  # noqa: E402

FAILED = []


def check(cond: bool, what: str) -> None:
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        FAILED.append(what)


def main() -> int:
    print("--- the nominal rate of a declared one ---")
    for declared, want in ((200.0, 200.0), (199.55, 200.0), (200.17, 200.0), (200.87, 200.0), (196.75, 200.0), (62.5, 62.0), (125.0, 125.0), (99.9, 100.0),
                           (40.0, 40.0), (40.01, 40.0), (100.0, 100.0), (500.0, 500.0), (20.0, 20.0),
                           (9.98, 10.0), (4.096, 4.096), (1.25, 1.25), (0.3125, 0.312), (0.1, 0.1), (0.0, 0.0)):
        got = nominal_rate(declared)
        check(got == want, f"{declared:g} Hz is banked as {want:g} ({got:g})")

    print("--- six stations that each declare 200 Hz their own way ---")
    engine = Engine({"archive": str(ROOT / "tmp" / "archive_banks.json"), "background_search": False})
    declared = [199.55, 200.17, 200.03, 196.75, 200.87, 199.45]
    stations = [engine.add_station("XX", f"S{i}", "BHZ", "", 10.0 + 0.01 * i, -66.0, 0.0, 1e5, "VELOCITY", "t")
                for i in range(len(declared))]
    t0 = 1_700_000_000_000
    for st, rate in zip(stations, declared):
        engine.feed(st, t0, np.zeros(200, dtype=np.int32), rate)
    first = [(st.bank, st.row) for st in stations]
    for sec in range(1, 20):
        for st, rate in zip(stations, declared):
            engine.feed(st, t0 + sec * 1000, np.zeros(200, dtype=np.int32), rate)
    check(len(engine.banks) == 1, f"nineteen records from six recorders make one bank ({len(engine.banks)})")
    check(all((st.bank, st.row) == kept for st, kept in zip(stations, first)),
          "and no station ever left the bank it started in")
    check(list(engine.banks) == [200.0], f"the bank is the 200 Hz one ({list(engine.banks)})")
    check(engine.stats["banks"] == len(engine.banks), "the bank count is part of the engine's figures")

    print("--- a station that really changes its rate ---")
    st = stations[0]
    bank200, row200 = st.bank, st.row
    engine.feed(st, t0 + 20_000, np.zeros(100, dtype=np.int32), 100.0)
    check(st.bank.fs == 100.0, f"100 Hz goes to the 100 Hz bank ({st.bank.fs:g})")
    engine.feed(st, t0 + 21_000, np.zeros(100, dtype=np.int32), 100.02)
    check(st.bank.fs == 100.0 and st.row == stations[0].row, "and stays there while the recorder keeps saying 100.02")
    engine.feed(st, t0 + 22_000, np.zeros(200, dtype=np.int32), 199.6)
    check(st.bank is bank200 and st.row == row200, "back at 200 Hz it gets its old row in the old bank, not a second one")
    check(bank200.n == len([s for s in stations if s.bank is bank200]) or bank200.n <= len(stations),
          f"no row is left behind for every visit ({bank200.n} rows in the 200 Hz bank)")

    print("RESULT:", "PASS" if not FAILED else f"FAIL ({len(FAILED)} failed)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
