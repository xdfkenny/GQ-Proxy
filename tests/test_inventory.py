"""The inventory's second opinions: stations the first metadata service did not know are asked
to the others, and placed from the federated catalogue when nobody has them.

    python tests/test_inventory.py
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gqproxy.inventory as inventory_module  # noqa: E402
from gqproxy.inventory import Channel, Inventory, Stream  # noqa: E402

FAILS: list[str] = []
IRIS, BGR, GEOFON, RESIF, SLOW = ("https://iris.example/", "https://bgr.example/", "https://geofon.example/",
                                  "https://resif.example/", "https://slow.example/")
SOURCES = [{"url": IRIS}, {"url": GEOFON}, {"url": RESIF}, {"url": BGR, "networks": ["GR", "TH"]}]


def check(cond: bool, what: str) -> None:
    if not cond:
        FAILS.append(what)
    print(("ok    " if cond else "FAIL  ") + what)


def channel(net, sta, cha="HHZ", lat=10.0):
    return Channel(net, sta, "00", cha, lat, -66.0, 100.0, 100.0, 1e9, "VELOCITY", "test")


# what each service knows: the German network is declared for BGR; of the Dutch one the first
# general service knows one station, the second three, and nobody the fourth
KNOWS = {
    IRIS: {"NL": [channel("NL", "DBN", lat=12.0)]},
    GEOFON: {"NL": [channel("NL", "DBN", lat=12.0), channel("NL", "HARK", lat=12.5), channel("NL", "GOPS", lat=12.6)]},
    RESIF: {},
    BGR: {"GR": [channel("GR", "BFO"), channel("GR", "AHRW", lat=10.5), channel("GR", "ASSE", lat=10.6)],
          "TH": [channel("TH", "MOB1", lat=11.0)]},
}
def place(net, sta, lat):
    """What the federated catalogue gives: a station's coordinates, no channel at all."""
    return Channel(net, sta, "", "", lat, -66.0, 100.0, -1.0, -1.0, "UNKNOWN", "")


PLACES = {"NL": [place("NL", "DBN", 12.0), place("NL", "MILA", 12.7)], "TH": []}
ASKED: list = []


def fake_download(self, url, networks):
    ASKED.append((url, tuple(networks)))
    if url == SLOW:
        raise OSError("timed out")
    return [channel for net in networks for channel in KNOWS.get(url, {}).get(net, [])]


def fake_places(net):
    return PLACES.get(net, [])


def build(path: Path, sources=None) -> Inventory:
    return Inventory(path, sources or SOURCES, 24.0)


def stream(net, sta, cha="HHZ"):
    return Stream(net, sta, "00", cha, int(time.time() * 1000))


def test_second_opinions() -> None:
    real = (Inventory._download, Inventory._download_places)
    Inventory._download, Inventory._download_places = fake_download, staticmethod(fake_places)
    try:
        inv = build(Path(tempfile.mkdtemp()) / "inventory.json")

        async def run():
            out = {}
            await inv.ensure({"GR", "TH", "NL"})
            out["first"] = {net: sorted(sta for (n, sta) in inv.by_station if n == net) for net in ("GR", "TH", "NL")}
            live = [stream("NL", "DBN"), stream("NL", "HARK"), stream("NL", "GOPS"), stream("NL", "MILA")]
            out["unmatched_after_first"] = sorted(s.sta for s in live if inv.match(s) is None)
            ASKED.clear()
            out["round1"] = await inv.complete(live)
            out["asked_round1"] = list(ASKED)
            out["unmatched_after_round1"] = sorted(s.sta for s in live if inv.match(s) is None)
            ASKED.clear()
            out["round2"] = await inv.complete(live)
            out["asked_round2"] = list(ASKED)
            out["unmatched_after_round2"] = sorted(s.sta for s in live if inv.match(s) is None)
            out["round3"] = await inv.complete(live)
            placed = inv.match(stream("NL", "MILA"))
            out["mila"] = ((round(placed.lat, 1), placed.sample_rate, placed.sensitivity, placed.input_type)
                           if placed else None)
            out["hark"] = inv.match(stream("NL", "HARK")).sample_rate
            inv.save()
            again = build(inv.path)
            again.load()
            out["persisted"] = (sorted(again.tried.get("NL", {})), "NL" in again.placed, again.origin.get("NL"),
                                again.biggest.get("NL"), len(again.channels))
            ASKED.clear()
            out["round_after_restart"] = await again.complete(live)
            out["asked_after_restart"] = len(ASKED)
            out["empty"] = await again.complete([stream("NL", "DBN")])
            return out

        out = asyncio.run(run())
    finally:
        Inventory._download, Inventory._download_places = real

    check(out["first"] == {"GR": ["AHRW", "ASSE", "BFO"], "TH": ["MOB1"], "NL": ["DBN"]},
          f"the service declared for a network is asked first; the others take what the first one has ({out['first']})")
    check(out["unmatched_after_first"] == ["GOPS", "HARK", "MILA"],
          f"and the rest of the network arrives live with nothing to match ({out['unmatched_after_first']})")
    check(out["round1"] == 2 and out["asked_round1"] == [(GEOFON, ("NL",))],
          f"a second opinion goes to the services not asked yet, the first one last ({out['asked_round1']})")
    check(out["unmatched_after_round1"] == ["MILA"], f"which knows the stations the first one lacked ({out['unmatched_after_round1']})")
    check(out["round2"] == 1 and out["asked_round2"] == [(RESIF, ("NL",))]
          and out["unmatched_after_round2"] == [] and out["round3"] == 0,
          "the rest are asked too, and the last station is placed from the federated catalogue")
    check(out["mila"] == (12.7, -1.0, -1.0, "UNKNOWN"), f"placed with its coordinates and nothing else ({out['mila']})")
    check(out["hark"] == 100.0, "while a station the services described keeps its sample rate")
    tried, placed, origin, biggest, channels = out["persisted"]
    check(tried == sorted([GEOFON, IRIS, RESIF]) and placed and origin == GEOFON and biggest == 3 and channels == 8,
          f"what was asked, what was placed and who knows most survive a restart ({tried}, {origin}, {biggest}, {channels})")
    check(out["round_after_restart"] == 0 and out["asked_after_restart"] == 0 and out["empty"] == 0,
          "so that nothing is asked again the same day")

    # a station known only by another channel: its coordinates, and nothing claimed about the channel
    inv = build(Path(tempfile.mkdtemp()) / "inventory.json")
    inv.add(Channel("GR", "BUG", "00", "BHZ", 10.1, -66.0, 100.0, 20.0, 5e8, "VELOCITY", "x"))
    got = inv.match(stream("GR", "BUG", cha="HHZ"))
    check(got is not None and got.cha == "HHZ" and round(got.lat, 1) == 10.1 and got.sample_rate == -1.0
          and got.sensitivity == -1.0,
          f"a station known by another channel is matched by its coordinates ({got})")
    check(inv.match(stream("GR", "NOPE")) is None, "an unknown station still has no metadata")


def test_failures() -> None:
    """A service that fails is asked again in an hour, not tomorrow."""
    real = Inventory._download
    Inventory._download = fake_download
    try:
        inv = build(Path(tempfile.mkdtemp()) / "inventory.json", SOURCES + [{"url": SLOW, "networks": ["NL"]}])

        async def run():
            await inv.ensure({"NL"})
            return (inv.tried["NL"][IRIS] - inv.tried["NL"][SLOW]) - (inv.refresh_ms - inventory_module.FAIL_RETRY_MS)

        gap = asyncio.run(run())
    finally:
        Inventory._download = real
    check(abs(gap) < 5000, f"a failed service is remembered for an hour, the others for a day (gap {gap} ms)")


def main() -> int:
    for name, test in [("second opinions", test_second_opinions), ("failures", test_failures)]:
        print(f"--- {name} ---")
        try:
            test()
        except Exception as e:  # noqa: BLE001
            FAILS.append(f"{name}: {type(e).__name__}: {e}")
            print("FAIL  ", name, "raised", repr(e))
    print(f"RESULT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} failed)")
    for what in FAILS:
        print("   -", what)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
