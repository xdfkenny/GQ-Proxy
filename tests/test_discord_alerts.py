"""The Discord alert bridge follows vrem-ingest's alerting, and says what it was told to say.

vrem-ingest (D:\\dev\\vrem-monitor) is the reference: when that tree is on the machine its own
engine is run next to this one on the same earthquakes, and the two must agree exactly. Without
it those checks are SKIPPED and say so: a green run that never compared is not a comparison.

Nothing here reaches Discord: the channel is talked to through a webhook of its own, and every
command is run with the real webhook kept out of sight.

    python tests/test_discord_alerts.py
"""
from __future__ import annotations

import asyncio
import calendar
import dataclasses
import http.server
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid as _uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

TMP = Path(tempfile.mkdtemp(prefix="gq_alerts_"))
os.environ["GQPROXY_ALERTS_DATA"] = str(TMP)
os.environ["GQPROXY_DISCORD_WEBHOOK"] = "disabled"            # a webhook the bridge refuses: nothing is ever posted
for name in ("GQPROXY_STATUS_URL", "GQPROXY_ALERTS_CONFIG", "GQPROXY_GQ_HOST", "GQPROXY_GQ_PORT"):
    os.environ.pop(name, None)
import discord_alerts as bridge  # noqa: E402
import gqproxy.gqwire as wire  # noqa: E402
from gqproxy.gqwire import PacketReader  # noqa: E402
from gqproxy.jser import JavaWriter  # noqa: E402

assert bridge.DATA == TMP and bridge.read_webhook() is None, "the test must not see a real webhook"
HOME_LAT, HOME_LON = 10.48304, -66.88477
LOCAL_RULES = ("damaging-nearby", "felt-nearby", "strong-nearby", "moderate-nearby")
SHARED_RULES = LOCAL_RULES + ("well-observed",)
fails: list[str] = []
skipped: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(' -- ' + detail) if detail and not ok else ''}")
    if not ok:
        fails.append(name)


def skip(name: str, why: str) -> None:
    print(f"SKIP {name}: {why}")
    skipped.append(name)


def section(number: int, title: str) -> None:
    print(f"\n=== {number}: {title} ===")


def raises(fn) -> type | None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - the type is the answer
        return type(exc)
    return None


class Recorder(bridge.Channel):
    """A channel that keeps what it was asked to send, or raises if told to."""

    def __init__(self, name: str = "recorder", broken: bool = False) -> None:
        self.name = name
        self.broken = broken
        self.got: list[bridge.Alert] = []                 # of this recorder, not of the class

    def send(self, alert: bridge.Alert) -> bool:
        if self.broken:
            raise RuntimeError("this channel is broken on purpose")
        self.got.append(alert)
        return True


def engine(rules=None, **kw) -> bridge.AlertEngine:
    kw.setdefault("ref_lat", HOME_LAT)
    kw.setdefault("ref_lon", HOME_LON)
    return bridge.AlertEngine(rules=rules, **kw)


def quake(magnitude: float, km: float, depth: float = 10.0, age_s: float = 2.0, source: str = "globalquake",
          stations: int | None = 25, region: str = "Somewhere", north: bool = False) -> bridge.Event:
    """An earthquake `km` from the reference point on its meridian, south of it unless `north`.

    Two of these are one earthquake for the engine when they are within 150 km and two minutes
    of each other: another earthquake in a test has to be far from the last one, or later."""
    return bridge.Event(source=source, source_id=str(_uuid.uuid4()),
                        origin_ms=int(time.time() * 1000 - age_s * 1000), magnitude=magnitude,
                        lat=HOME_LAT + (km / 111.0 if north else -km / 111.0), lon=HOME_LON, depth_km=depth,
                        region=region, station_count=stations)


def defaults(**cfg_kw) -> list:
    return bridge.wire_rules([bridge.replace(r) for r in bridge.DEFAULT_RULES], bridge.Config(**cfg_kw))


def wired(**cfg_kw) -> list:
    """The defaults under a config, every channel replaced by one recorder, no cooldown."""
    return [bridge.replace(r, cooldown_s=0.0, channels=["recorder"]) for r in defaults(**cfg_kw)]


def log_lines(path: Path | None = None) -> list[dict]:
    return [json.loads(line) for line in (path or bridge.JSONL_LOG).read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- #
section(1, "the felt-intensity model and the rule table are vrem-ingest's")
VREM_INGEST = Path(r"D:\dev\vrem-monitor")
reference = None
if (VREM_INGEST / "vrem_ingest" / "alert.py").is_file():
    sys.path.insert(0, str(VREM_INGEST))
    try:
        from vrem_ingest import alert as reference  # noqa: E402
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        skip("vrem-ingest parity", f"cannot import it: {type(exc).__name__}: {exc}")
else:
    skip("vrem-ingest parity", f"{VREM_INGEST} is not on this machine")
if reference is not None:
    grid = [(m, d, r) for m in (3.0, 3.5, 4.3, 4.9, 5.8, 7.1, 9.0) for d in (0.0, 5.0, 10.0, 35.0, 120.0, 200.0)
            for r in (5.0, 20.0, 26.0, 150.0, 400.0, 1000.0, 3000.0)]
    check(f"estimate_mmi agrees on {len(grid)} magnitude/depth/distance combinations",
          all(bridge.estimate_mmi(m, d, r) == reference.estimate_mmi(m, d, r) for m, d, r in grid))
    check("estimate_pga_gal agrees",
          all(bridge.estimate_pga_gal(m, r) == reference.estimate_pga_gal(m, r) for m in (4.0, 6.5) for r in (0.3, 30.0, 900.0)))
    values = [0.0, 0.05, 0.5, 1.67, 5.0, 19.0, 60.0, 200.0, 900.0, 5000.0]
    check("pga_to_mmi agrees", all(bridge.pga_to_mmi(v) == reference.pga_to_mmi(v) for v in values))
    check("s_wave_eta_s agrees",
          bridge.s_wave_eta_s(27.0, 1_000_000, 1_004.0) == reference.s_wave_eta_s(27.0, 1_000_000, 1_004.0))
    check("and the PGA in g is the number the MMI was computed from",
          all(abs(bridge.pga_to_mmi(bridge.pga_here_g(m, d, r, 1.3) * 980.665) - bridge.estimate_mmi(m, d, r)) < 1e-9
              for m, d, r in grid))
    check("the two examples of vrem-ingest's README come out of its own model",
          reference.estimate_mmi(4.3, 6.0, 26.0) >= 3.0 and reference.estimate_mmi(4.9, 10.0, 1400.0) < 2.0)
    theirs = {r.name: r for r in reference.DEFAULT_RULES}
    ours = {r.name: r for r in bridge.DEFAULT_RULES}
    fields = ("kind", "min_magnitude", "max_distance_km", "min_mmi", "min_station_count", "sources", "cooldown_s", "severity")
    check("the four local rules, well-observed and source-down carry vrem-ingest's thresholds, severities and cooldowns",
          all(all(getattr(ours[n], f) == getattr(theirs[n], f) for f in fields) for n in SHARED_RULES + ("source-down",)))

    class Silent(reference.Channel):
        name = "silent"

        def send(self, alert):
            return True

    ref_engine = reference.AlertEngine(
        rules=[dataclasses.replace(r, cooldown_s=0.0, channels=["silent"]) for r in reference.DEFAULT_RULES],
        ref_lat=HOME_LAT, ref_lon=HOME_LON, ref_label="Caracas")
    ref_engine.add_channel(Silent())
    our_engine = engine([bridge.replace(r, cooldown_s=0.0, channels=["recorder"]) for r in bridge.DEFAULT_RULES
                         if r.name in SHARED_RULES], ref_label="Caracas")
    our_engine.add_channel(Recorder())
    random.seed(20261210)
    disagreements: list = []
    for _ in range(3000):
        ev = quake(round(random.uniform(2.5, 9.5), 1), round(random.uniform(1, 3000), 1), round(random.uniform(0, 250), 1),
                   stations=random.choice([None, 3, 9, 40]), source=random.choice(["globalquake", "catalogue"]))
        theirs_fired = ref_engine.on_event(reference.Event(
            source=ev.source, source_id=ev.source_id, origin_ms=ev.origin_ms, magnitude=ev.magnitude, lat=ev.lat,
            lon=ev.lon, depth_km=ev.depth_km, region=ev.region, max_pga_g=0.0, station_count=ev.station_count))
        # each one an earthquake of its own: the merge of one earthquake's reports is the
        # bridge's (vrem-ingest merges in its source) and has its own checks in section 4
        our_engine.earthquakes.clear()
        ours_fired = our_engine.on_event(ev)
        if ([(a.rule, a.severity, a.title, a.body) for a in theirs_fired]
                != [(a.rule, a.severity, a.title, a.body) for a in ours_fired]):
            disagreements.append((ev.magnitude, ev.depth_km, ev.station_count, ev.source,
                                  [a.rule for a in theirs_fired], [a.rule for a in ours_fired]))
    check("on 3,000 random earthquakes both engines fire the same rules, severities, titles and bodies",
          not disagreements, str(disagreements[:2]))

# --------------------------------------------------------------------------- #
section(2, "the gate is the intensity here, not the magnitude")
e = engine(wired())
e.add_channel(Recorder())
far = e.on_event(quake(4.9, 1400.0, 10.0, region="Panama"))
check("a M4.9 in Panama, 1,400 km away (MMI I), is no alert", [a.rule for a in far if a.severity != "info"] == [],
      str([a.rule for a in far]))
near = e.on_event(quake(4.3, 26.0, 6.0, region="Naiguata", north=True))
check("a shallow M4.3 at Naiguata, 26 km (MMI IV), alerts", [a.rule for a in near if a.severity != "info"] != [],
      str([a.rule for a in near]))
check("once, as the tier vrem-ingest gives it: moderate and felt both match, it keeps the higher magnitude rule",
      [a.rule for a in near if a.severity != "info"] == ["moderate-nearby"] and near[0].severity == "warning",
      str([a.rule for a in near]))
check("a M3.0 next door is under every rule", e.on_event(quake(3.0, 30.0, age_s=400)) == [])
check("a quake the engine has no magnitude for (0.0) is nothing", e.on_event(quake(0.0, 30.0, age_s=550)) == [])

# --------------------------------------------------------------------------- #
section(3, "one earthquake, one message")
e = engine(wired())
e.add_channel(Recorder())
fired = e.on_event(quake(5.8, 27.0, 12.0, region="Near Coast of Venezuela"))
local = [a.rule for a in fired if a.severity != "info"]
check(f"several tiers match a M5.8 at 27 km; one local alert is dispatched ({local})", len(local) == 1,
      str([a.rule for a in fired]))
check("the one vrem-ingest picks, by its own order: magnitude threshold, then MMI", local == ["strong-nearby"])
check("the informational rules may co-fire",
      sorted(a.rule for a in fired if a.severity == "info") == ["major-worldwide", "well-observed"])
check("info never goes to Discord", all("discord" not in r.channels for r in defaults() if r.severity == "info"))
check("critical and warning do, and the two outage rules",
      all("discord" in r.channels for r in defaults() if r.severity in ("warning", "critical")))

# --------------------------------------------------------------------------- #
section(4, "cooldowns are per rule, and an earthquake is told once whatever its reports call it")
e = engine([bridge.replace(r) for r in defaults()])
e.add_channel(Recorder())
first = e.on_event(quake(6.2, 150.0))
again = e.on_event(quake(6.2, 150.0))
check("the same earthquake, told again, is not news", [a.rule for a in first] != [] and again == [],
      f"{[a.rule for a in first]} then {[a.rule for a in again]}")
higher = e.on_event(quake(6.0, 30.0, north=True))
check("another earthquake at once, of a tier of its own, fires (its cooldown is its own)",
      any(a.rule == "damaging-nearby" and a.severity == "critical" for a in higher), str([a.rule for a in higher]))
e.last_fired["major-worldwide"] = 0.0
e.last_fired["well-observed"] = 0.0
worldwide = e.on_event(quake(5.2, 2500.0))
check("and the informational rules are cooled separately from the local ones",
      [a.rule for a in worldwide] == ["well-observed", "major-worldwide"], str([a.rule for a in worldwide]))
e = engine([bridge.replace(r, cooldown_s=0.0, channels=["recorder"]) for r in defaults() if r.name in LOCAL_RULES])
e.add_channel(Recorder())
smaller = e.on_event(quake(4.6, 60.0))
bigger = e.on_event(quake(5.6, 60.0, age_s=150))
check("once the cooldown is over a second earthquake (here: two and a half minutes later) is a new alert, "
      "and the bigger one is the harsher rule",
      len(smaller) == 1 and len(bigger) == 1 and bigger[0].severity == "critical" and smaller[0].severity == "warning",
      f"{[(a.rule, a.severity) for a in smaller]} / {[(a.rule, a.severity) for a in bigger]}")

e = engine([bridge.replace(r) for r in defaults()])
e.add_channel(Recorder())
origin = int(time.time() * 1000)


def report(who: str, magnitude: float, km: float, source: str = "globalquake", when: int = origin) -> bridge.Event:
    return bridge.Event(source=source, source_id=who, origin_ms=when, magnitude=magnitude, lat=HOME_LAT - km / 111.0,
                        lon=HOME_LON, depth_km=12.0, region="Near Coast of Venezuela", station_count=25)


ours = e.on_event(report("ours", 6.2, 150.0))
check("the proxy's own solution alerts, critically", ours[0].rule == "strong-nearby" and ours[0].severity == "critical")
check("a revision of it says nothing while the news is no harsher", e.on_event(report("ours", 6.3, 151.0)) == [])
check("the public server's report of it (another id, the same origin) says nothing",
      e.on_event(report("theirs", 6.1, 152.0, source="catalogue")) == [])
check("the catalogue's report of it says nothing either", e.on_event(report("usgs", 6.0, 149.0, source="catalogue")) == [])
aftershock = e.on_event(report("aftershock", 5.6, 150.0, when=origin + 130_000))
check("a report three minutes off in origin is another earthquake (vrem-ingest's two minutes) and is evaluated",
      [a.rule for a in aftershock if a.severity != "info"] == ["moderate-nearby"], str([a.rule for a in aftershock]))
e = engine([bridge.replace(r) for r in defaults()])
e.add_channel(Recorder())
check("a first report that matches no rule is silent", e.on_event(report("ours", 3.8, 60.0)) == [])
warning = e.on_event(report("ours", 4.6, 60.0))
check("the next report, now worth a warning, speaks", [a.rule for a in warning if a.severity != "info"] == ["moderate-nearby"],
      str([a.rule for a in warning]))
check("another report of it that is still only a warning says nothing", e.on_event(report("theirs", 4.7, 61.0)) == [])
harsher = e.on_event(report("ours", 5.9, 60.0))
check("one that turns critical speaks: harsher news than what went out",
      [a.rule for a in harsher if a.severity != "info"] == ["strong-nearby"], str([a.rule for a in harsher]))
check("and once told critically, nothing more is told of it", e.on_event(report("ours", 6.1, 60.0)) == [])

# --------------------------------------------------------------------------- #
section(5, "an old event is not news")
e = engine(wired())
e.add_channel(Recorder())
check("eleven minutes old: nothing (a start replays nothing)", e.on_event(quake(6.5, 50.0, age_s=660)) == [])
check("two minutes old: still an alert", len(e.on_event(quake(6.5, 50.0, age_s=120))) >= 1)
check("the default gate is vrem-ingest's ten minutes",
      bridge.Config().max_event_age_s == 600.0 and (reference is None or reference.AlertEngine().max_event_age_s == 600.0))

# --------------------------------------------------------------------------- #
section(6, "no reference point: a distance rule stays silent")
e = engine(wired(), ref_lat=None, ref_lon=None)
e.add_channel(Recorder())
fired = e.on_event(quake(6.0, 50.0, stations=30))
check("nothing with a distance or an intensity fires", [a.rule for a in fired] == ["well-observed", "major-worldwide"],
      str([a.rule for a in fired]))
e = engine([bridge.replace(r, enabled=False) for r in wired()])
e.add_channel(Recorder())
check("a disabled rule never fires", e.on_event(quake(7.0, 20.0)) == [])

# --------------------------------------------------------------------------- #
section(7, "a channel that fails never silences the others, and the record says what each did")
e = engine([bridge.replace(r, cooldown_s=0.0, channels=["discord", "recorder", "log"]) for r in defaults()])
broken, good = Recorder("discord", broken=True), Recorder()
e.add_channel(broken)
e.add_channel(good)
e.add_channel(bridge.LogChannel())
fired = e.on_event(quake(5.8, 27.0, 12.0))[0]
check("the others are asked although the first one broke", len(good.got) >= 1 and len(broken.got) == 0,
      f"{len(good.got)} asked of the recorder, {len(broken.got)} of the broken one")
check("the delivery record names the channel that failed and the log that ran last",
      fired.delivered == {"discord": False, "recorder": True, "log": True}, str(fired.delivered))
check("that is a delivery only because something got through", e.delivery_failures == 0)
check("the JSONL log holds the alert with the delivery record as it stood before the log wrote, and says it was no test",
      any(l["rule"] == fired.rule and l["delivered"] == {k: v for k, v in fired.delivered.items() if k != "log"}
          and l["synthetic"] is False for l in log_lines()),
      str([(l["rule"], l["delivered"]) for l in log_lines()][-2:]))
e = engine([bridge.replace(r, cooldown_s=0.0, channels=["nothing"]) for r in defaults() if r.name == "felt-nearby"])
e.add_channel(Recorder())
fired = e.on_event(quake(4.3, 26.0, 6.0))[0]
check("a channel nobody registered is a failed delivery, recorded and counted",
      fired.delivered == {"nothing": False} and e.delivery_failures == 1, str(fired.delivered))

# --------------------------------------------------------------------------- #
section(8, "the config over the defaults")
check("alerting off: everything goes to the log only", all(r.channels == ["log"] for r in defaults(alerts_enabled=False)))
check("no discord in alert_channels: nothing is sent", all("discord" not in r.channels for r in defaults(alert_channels=["log"])))
named = {r.name: r for r in defaults(discord_rules=["major-worldwide"])}
check("a rule named in discord_rules goes to Discord too, and the others without a distance do not",
      "discord" in named["major-worldwide"].channels and "discord" not in named["well-observed"].channels)
over = {r.name: r for r in defaults(rule_overrides={"felt-nearby": {"enabled": False}, "source-down": {"channels": ["log"]}})}
check("an override disables a rule or rewrites its channels",
      over["felt-nearby"].enabled is False and over["source-down"].channels == ["log"])
cfg_file = TMP / "alerts.json"
cfg_file.write_text(json.dumps({"ref_label": "Caracas", "site_factor": 1.6, "nonsense": 1, "discord_rules": ["major-worldwide"]}),
                    encoding="utf-8")
cfg = bridge.load_config(str(cfg_file))
check("the file is read, unknown keys ignored", cfg.site_factor == 1.6 and cfg.discord_rules == ["major-worldwide"])
os.environ["GQPROXY_STATUS_URL"] = "http://gqproxy:8720/api/status"
try:
    check("in the container the proxy's name comes from the compose's status URL",
          bridge.load_config(str(cfg_file)).gq_host == "gqproxy")
finally:
    os.environ.pop("GQPROXY_STATUS_URL")
cfg_file.write_text("{not json", encoding="utf-8")
check("a config that is not JSON stops with a reason", raises(lambda: bridge.load_config(str(cfg_file))) is SystemExit)
os.environ.pop("GQPROXY_DISCORD_WEBHOOK")
try:
    check("no webhook configured says so instead of failing later", bridge.read_webhook() is None)
    bridge.WEBHOOK_FILE.write_text("https://example.test/not-discord\n", encoding="utf-8")
    check("an address that is not a Discord webhook is refused", bridge.read_webhook() is None)
    bridge.WEBHOOK_FILE.write_text("https://discord.com/api/webhooks/1/token\n", encoding="utf-8")
    check("the webhook file is read", bridge.read_webhook() == "https://discord.com/api/webhooks/1/token")
finally:
    bridge.WEBHOOK_FILE.unlink(missing_ok=True)
    os.environ["GQPROXY_DISCORD_WEBHOOK"] = "disabled"

# --------------------------------------------------------------------------- #
section(9, "the proxy's packets become earthquakes")


def encode(packet) -> bytes:
    out = JavaWriter()
    out.start()
    return out.write_packet(packet)


def decode(blob: bytes) -> tuple:
    """As the link reads it: the stream's four-byte header on its own, the rest after."""
    reader = PacketReader()
    reader.push(blob[:4])
    partial = reader.pop()
    reader.push(blob[4:])
    return partial, reader.pop()


uid = _uuid.uuid4()
packet = wire.hypocenter_packet(
    uuid_=uid, revision=3, lat=10.55, lon=-66.70, depth=12.0, origin=1_797_000_000_000, magnitude=5.8,
    last_update=1_797_000_005_000, fixed_depth=False, region="Near Coast of Venezuela", max_pga=0.0,
    quality=(1.0, 2.0, 3.0, 4.0, 25, 80.0), depth_interval=(5.0, 20.0), polygons=[], counts=(30, 25, 25, 24),
    mags=[5.7, 5.9], cluster=(_uuid.uuid4(), 10.55, -66.70, 3))
partial, (name, fields) = decode(encode(packet))
check("a packet that is not whole yet decodes to nothing, then to itself once it is",
      partial is None and name == "HypocenterDataPacket")
ev = bridge.event_from_packet(name, fields)
# the wire carries 32-bit floats: 5.8 comes back as 5.800000190734863
check("a hypocenter packet carries the earthquake and its station count",
      (ev.source, ev.source_id, round(ev.magnitude, 4), round(ev.lat, 4), round(ev.lon, 4), ev.depth_km, ev.origin_ms,
       ev.region, ev.station_count)
      == ("globalquake", str(uid), 5.8, 10.55, -66.7, 12.0, 1_797_000_000_000, "Near Coast of Venezuela", 25), str(ev))
_, (name, fields) = decode(encode(wire.archived_quake_packet(
    uuid_=uid, lat=10.7, lon=-66.9, depth=10.0, magnitude=4.6, origin=1_797_000_000_000, quality_id=4,
    final_update=1_797_000_000_000, region="19 km ENE of Caraballeda", max_pga=0.0)))
ev = bridge.event_from_packet(name, fields)
check("an archived packet is a catalogue earthquake, with no station count",
      (name, ev.source, round(ev.magnitude, 4), ev.region, ev.station_count)
      == ("ArchivedQuakePacket", "catalogue", 4.6, "19 km ENE of Caraballeda", None), str(ev))
_, (name, fields) = decode(encode(wire.cluster_packet(_uuid.uuid4(), 10.5, -66.9, 2)))
check("any other packet is no earthquake", bridge.event_from_packet(name, fields) is None)
bare = bridge.event_from_packet("HypocenterDataPacket", {
    "data": {"uuid": "x", "lat": 1.0, "lon": 2.0, "depth": 3.0, "origin": 5, "magnitude": 4.0}, "advancedHypocenterData": None})
check("a hypocenter without its advanced data still is one",
      bare is not None and bare.station_count is None and bare.depth_km == 3.0)

# --------------------------------------------------------------------------- #
section(10, "the link to the proxy, against a proxy of our own")


class FakeProxy:
    """Speaks GlobalQuake's protocol just enough: the handshake, then given packets, then it closes."""

    def __init__(self, packets: list, hold_s: float = 0.6) -> None:
        self.packets = packets
        self.hold_s = hold_s
        self.connections = 0

    async def handle(self, reader, writer) -> None:
        self.connections += 1
        await reader.read(4096)                          # the client's handshake
        out = JavaWriter()
        out.start()
        writer.write(out.write_packet(wire.handshake_successful(_uuid.uuid4())))
        for packet in self.packets:
            writer.write(out.write_packet(packet))
        await writer.drain()
        await asyncio.sleep(self.hold_s)
        writer.close()


async def serve(packets: list, hold_s: float = 0.6):
    fake = FakeProxy(packets, hold_s)
    server = await asyncio.start_server(fake.handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], fake


class KeepServing:
    """A fake proxy that stays up in a thread of its own while a command runs against it."""

    def __init__(self, packets: list) -> None:
        self.loop = asyncio.new_event_loop()
        self.server, self.port, self.fake = self.loop.run_until_complete(serve(packets))
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.loop.close()


live = wire.hypocenter_packet(
    uuid_=uid, revision=0, lat=HOME_LAT - 27 / 111.0, lon=HOME_LON, depth=12.0, origin=int(time.time() * 1000), magnitude=5.8,
    last_update=int(time.time() * 1000), fixed_depth=False, region="Near Coast of Venezuela", max_pga=0.0, cluster=(uid, 10.5, -66.9, 1))


async def listen(seconds: float, packets: list, hold_s: float) -> tuple:
    """Run the link against a fake proxy for `seconds`; the proxy closes after `hold_s`."""
    server, port, fake = await serve(packets, hold_s)
    got: list = []

    def handle(name: str, fields: dict) -> None:
        ev = bridge.event_from_packet(name, fields)
        if ev is not None:
            got.append(ev)

    link = bridge.ProxyLink("127.0.0.1", port, handle)
    task = asyncio.ensure_future(link.run())
    await asyncio.sleep(seconds)
    connected = link.connected            # before the cancel: cancelling runs the link's own cleanup
    task.cancel()
    server.close()
    await server.wait_closed()
    return got, fake, link, connected


got, fake, _link, connected = asyncio.run(listen(1.0, [live], hold_s=5.0))
check("the link shakes hands and hands the earthquake to the bridge, even when it comes in the same read as the reply",
      len(got) == 1 and round(got[0].magnitude, 4) == 5.8 and connected and fake.connections == 1,
      f"{len(got)} events, {fake.connections} connections, connected {connected}")
_, fake, _link, _connected = asyncio.run(listen(4.6, [], hold_s=0.6))
check("when the proxy closes, the link comes back on its own (a second connection within five seconds)",
      fake.connections >= 2, f"{fake.connections} connections")


async def answered() -> str:
    server, port, _ = await serve([])
    try:
        return await bridge.handshake_once("127.0.0.1", port)
    finally:
        server.close()
        await server.wait_closed()


check("`--check` is answered by a proxy that speaks the protocol",
      asyncio.run(answered()).startswith("HandshakeSuccessfulPacket"))
check("and refused by a port where nothing listens",
      asyncio.run(bridge.handshake_once("127.0.0.1", 9)).startswith("no answer"))

# --------------------------------------------------------------------------- #
section(11, "the message is the one that was laid out")
TOLD = calendar.timegm((2026, 12, 10, 22, 12, 0))
sample = bridge.Alert(rule="damaging-nearby", severity="critical", title="M5.8 Near Coast of Venezuela",
                     body="globalquake: M5.8 ...", t=TOLD, source="globalquake", magnitude=5.8, distance_km=27.0,
                     mmi=6.1, mmi_level=6, eta_s=8.0, region="Near Coast of Venezuela", depth_km=12.0,
                     station_count=25, pga_here_g=0.18, ref_label="Caracas")
payload = bridge.discord_payload(sample)
embed = payload["embeds"][0]
check("the line of action", payload["content"] == "@here **EARTHQUAKE EARLY WARNING — TAKE ACTION**", payload["content"])
check("the username", payload["username"] == "VREM EEW Monitor")
check("the title", embed["title"] == "🚨 M5.8 — Near Coast of Venezuela (27 km from Caracas)", embed["title"])
check("the protective instruction",
      embed["description"] == "**DROP, COVER, and HOLD ON.**\nProtect your head and neck. "
                              "Stay away from glass, exterior walls, and heavy objects.")
check("the colour", embed["color"] == 16214110)
check("the six fields, in order, inline",
      [c["name"] for c in embed["fields"]] == ["Estimated Intensity", "S-Wave Arrival", "Peak Ground Accel.",
                                              "Magnitude & Depth", "Distance", "Source / Stations"]
      and all(c["inline"] for c in embed["fields"]))
check("what they say",
      [c["value"] for c in embed["fields"]] == ["**MMI VI** (Strong)", "**+8s**", "**0.18 g**", "M5.8 · 12 km depth",
                                                 "27 km from Caracas", "`globalquake` · 25 stations"],
      str([c["value"] for c in embed["fields"]]))
check("the footer", embed["footer"]["text"] == "vrem-ingest · rule: damaging-nearby · severity: critical")
check("the timestamp", embed["timestamp"] == "2026-12-10T22:12:00.000Z", embed["timestamp"])
check("the mention is allowed through", payload["allowed_mentions"] == {"parse": ["everyone"]})
check("the pictograms are attached and drawn in the embed, and the file is the one that was given",
      payload["attachments"] == [{"id": 0, "filename": bridge.PICTOGRAMS.name, "description": bridge.PICTOGRAMS_ALT}]
      and embed["image"] == {"url": f"attachment://{bridge.PICTOGRAMS.name}"} and bridge.PICTOGRAMS.is_file()
      and bridge.PICTOGRAMS.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
warn = bridge.discord_payload(dataclasses.replace(sample, rule="felt-nearby", severity="warning", eta_s=-4.0))
check("a warning asks nobody: no @here, no allowed mention, another colour, the conditional instruction",
      "@here" not in warn["content"] and "allowed_mentions" not in warn and warn["embeds"][0]["color"] != 16214110
      and warn["embeds"][0]["description"].startswith("**If shaking starts") and warn["embeds"][0]["fields"][1]["value"] == "**-4s**")
test = bridge.discord_payload(dataclasses.replace(sample, synthetic=True))
check("a test shows the mention but may ping nobody",
      "TEST ALERT" in test["content"] and "@here" in test["content"] and test["allowed_mentions"] == {"parse": []})
down = bridge.discord_payload(bridge.Alert(rule="source-down", severity="warning", title="globalquake is error",
                                           body="Data source globalquake reported error: x.", source="globalquake"))
check("a source outage has no earthquake fields and no pictograms",
      down["embeds"][0]["fields"] == [{"name": "Source / Stations", "value": "`globalquake`", "inline": True}]
      and "image" not in down["embeds"][0] and down["attachments"] == [] and "@here" not in down["content"])
check("the level is the one the estimate reached",
      [bridge.mmi_level_reached(v) for v in (0.4, 3.8, 6.54, 6.99, 7.0, 12)] == [1, 3, 6, 6, 7, 10])
estimate = engine(wired()).on_event(quake(5.8, 27.0, 12.0))[0]
check("what the bridge computes for the example's earthquake: MMI VI reached, a quarter of a g",
      (estimate.mmi_level, estimate.pga_here_g) == (6, 0.2538), f"{estimate.mmi_level}, {estimate.pga_here_g}")
check("a record with no figures still makes a message", "title" in bridge.discord_payload(bridge.replace(sample, severity="info"))["embeds"][0])

# --------------------------------------------------------------------------- #
section(12, "the post carries the pictograms under the message, and takes Discord's answers")


class Hook(http.server.BaseHTTPRequestHandler):
    answers: list = []
    bodies: list = []

    def do_POST(self):  # noqa: N802 - the name http.server calls
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        Hook.bodies.append((self.headers.get("Content-Type", ""), body))
        status = Hook.answers.pop(0) if Hook.answers else 204
        if status == 429:
            payload = json.dumps({"retry_after": 60}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


httpd = http.server.HTTPServer(("127.0.0.1", 0), Hook)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
hook = f"http://127.0.0.1:{httpd.server_port}/hook"
channel = bridge.DiscordChannel(hook)
Hook.answers.clear()
Hook.bodies.clear()
check("an alert goes out as one multipart post", channel.send(sample) is True and len(Hook.bodies) == 1)
kind, body = Hook.bodies[-1]
boundary = re.search(r"boundary=(\S+)", kind).group(1)
parts = [p for p in body.split(f"--{boundary}".encode()) if b"Content-Disposition" in p]
check("it has two parts: the message and the file", len(parts) == 2)
sent = json.loads(parts[0].split(b"\r\n\r\n", 1)[1][:-2])
picture = parts[1].split(b"\r\n\r\n", 1)[1][:-2]
check("the message is the payload, and the file is the pictograms, byte for byte",
      sent == payload and picture == bridge.PICTOGRAMS.read_bytes()
      and f'name="files[0]"; filename="{bridge.PICTOGRAMS.name}"'.encode() in parts[1])
Hook.answers.append(429)
check("a rate limit is waited for and tried once more", channel.send(sample) is True and len(Hook.bodies) == 3)
Hook.answers.append(400)
check("any other refusal is not delivered", channel.send(sample) is False)
check("a webhook that is not there is not delivered", bridge.DiscordChannel("http://127.0.0.1:9/x").send(sample) is False)
count = len(Hook.bodies)
check("a dry run decides and sends nothing", bridge.DiscordChannel(hook, post=False).send(sample) is True and len(Hook.bodies) == count)
plain = bridge.discord_payload(dataclasses.replace(sample, severity="info"))
channel.send(dataclasses.replace(sample, severity="info"))
check("a message without the picture is plain JSON",
      len(Hook.bodies) == count + 1 and Hook.bodies[-1][0] == "application/json" and json.loads(Hook.bodies[-1][1]) == plain)
httpd.shutdown()

# --------------------------------------------------------------------------- #
section(13, "the commands, with the real webhook kept out of the way")
CLI_DATA = TMP / "cli"
env = dict(os.environ, PYTHONIOENCODING="utf-8", GQPROXY_ALERTS_DATA=str(CLI_DATA), GQPROXY_DISCORD_WEBHOOK="disabled")


def cli(*args: str, webhook: str = "disabled") -> tuple[int, str]:
    out = subprocess.run([sys.executable, "-u", str(ROOT / "tools" / "discord_alerts.py"), *args], capture_output=True,
                         text=True, encoding="utf-8", errors="replace", env={**env, "GQPROXY_DISCORD_WEBHOOK": webhook},
                         cwd=str(ROOT), timeout=90)
    return out.returncode, out.stdout + out.stderr


code, out = cli("--rules")
check("`--rules` prints the table",
      code == 0 and all(f"{name:18}" in out for name in LOCAL_RULES + ("well-observed", "major-worldwide", "source-down", "feed-down")))
code, out = cli("--check")
check("`--check` without a webhook exits 1 and says where to put it", code == 1 and "webhook.txt" in out, out[-300:])
hold = KeepServing([])
try:
    code, out = cli("--check", "--gq", f"127.0.0.1:{hold.port}", webhook="https://discord.com/api/webhooks/0/none")
    check("`--check` against a proxy that answers exits 0 (it never posts)", code == 0 and "answers the handshake" in out, out[-300:])
finally:
    hold.stop()
code, out = cli("--check", "--gq", "127.0.0.1:9", webhook="https://discord.com/api/webhooks/0/none")
check("`--check` against nothing exits 2", code == 2 and "does not answer" in out)
code, out = cli("--test-alert", "no-such-rule")
check("`--test-alert` with an unknown rule exits 1 and lists the rules", code == 1 and "felt-nearby" in out)
code, out = cli("--test-alert", "felt-nearby")
last = log_lines(CLI_DATA / "discord_alerts.jsonl")[-1]
check("`--test-alert felt-nearby` fires it and logs it as a test, and exits 2 saying Discord could not be delivered",
      code == 2 and last["rule"] == "felt-nearby" and last["synthetic"] is True
      and "delivered: ['log']" in out and "failed: ['discord']" in out, out[-300:])
code, out = cli("--test-alert", "source-down")
check("`--test-alert source-down` fires the source rule (same verdict: no webhook here)",
      code == 2 and "source-down" in out and "failed: ['discord']" in out, out[-300:])
for rule in LOCAL_RULES + ("well-observed", "major-worldwide"):
    code, out = cli("--test-alert", rule)
    check(f"`--test-alert {rule}` fires it: its synthetic event meets the rule (vrem-ingest's own M6.0 a degree away "
          "does not reach MMI 5.5)", f"firing rule '{rule}'" in out and "did not fire" not in out, out[-200:])
no_home = TMP / "no_home.json"
no_home.write_text(json.dumps({"ref_lat": None, "ref_lon": None}), encoding="utf-8")
code, out = cli("--test-alert", "damaging-nearby", "--config", str(no_home))
check("a rule that needs a reference point is not fired without one, and says why",
      code == 1 and "needs a reference point" in out, out[-200:])
code, out = cli("--status")
check("`--status` reads the log back and marks the tests", code == 0 and "[TEST]" in out and "felt-nearby" in out, out[-300:])
hold = KeepServing([live])
try:
    code, out = cli("--dry-run", "--seconds", "2", "--gq", f"127.0.0.1:{hold.port}")
finally:
    hold.stop()
lines = [l for l in log_lines(CLI_DATA / "discord_alerts.jsonl") if l["synthetic"] is False]
check("a dry run against a proxy: connected, the earthquake evaluated, nothing posted",
      code == 0 and "dry run, not sent" in out and "connected to the proxy" in out and any(l["rule"] == "strong-nearby" for l in lines),
      out[-400:])
check("the commands wrote their logs where they were told to, not into the tree's data folder",
      (CLI_DATA / "discord_alerts.jsonl").is_file() and not (ROOT / "data" / "discord_alerts.jsonl").exists())

# --------------------------------------------------------------------------- #
section(14, "a source of the proxy that stops delivering is told, once per outage")
# the night of 2026-12-11: the RaspberryShake service closed the connection 129 times between
# 04:40 and 06:02, 2,800 stations (the two near Caracas among them) were not analysed for
# 82 minutes, and nothing said so
e = engine([r for r in defaults() if r.kind == "feed"])
e.add_channel(Recorder())
T0 = 1_000_000.0


def look(live: int, seconds: float, status: str = "running") -> list:
    return e.on_feeds([{"name": "RaspberryShake", "status": status, "detail": "connection lost",
                        "assigned": 2807, "live": live},
                       {"name": "RESIF (France)", "status": "reconnecting", "detail": "cannot connect",
                        "assigned": 30, "live": 0}], now=T0 + seconds)


check("a source that delivers is nothing", look(2790, 0) == [])
check("one minute without delivering is nothing yet", look(4, 60, "reconnecting") == [])
check("its status saying \"running\" while it reconnects does not count as delivering", look(9, 150, "running") == [])
fired = look(4, 370, "reconnecting")
check("after five minutes it is told, as a warning, with its stations and for how long",
      len(fired) == 1 and fired[0].rule == "feed-down" and fired[0].severity == "warning"
      and fired[0].station_count == 4 and fired[0].stations_assigned == 2807 and fired[0].outage_min >= 5,
      str([(a.rule, a.severity) for a in fired]))
check("and told once per outage, however long it lasts",
      look(4, 400, "reconnecting") == [] and look(4, 3000, "reconnecting") == [])
check("a source that never delivered fifty stations in this run is never missed (the servers nobody can reach)",
      all(a.source != "RESIF (France)" for a in look(4, 3700, "reconnecting")))
check("when it delivers again the outage is over, and the next one is told five minutes later",
      look(2795, 3100) == [] and look(4, 3100 + 280, "reconnecting") == []      # the clock starts at this look
      and look(4, 3100 + 280 + 200, "reconnecting") == []
      and len(look(4, 3100 + 280 + 310, "reconnecting")) == 1, str([(a.rule, a.outage_min) for a in look(4, 9999)]))
feed_message = bridge.discord_payload(fired[0])
check("its message asks nobody and carries no pictograms: the stations, and for how long",
      "@here" not in feed_message.get("content", "") and "allowed_mentions" not in feed_message
      and feed_message["attachments"] == []
      and [(c["name"], c["value"]) for c in feed_message["embeds"][0]["fields"]]
      == [("Stations", "4 of 2807 live"), ("Not delivering", "for 5 min")],
      str(feed_message["embeds"][0]["fields"]))
check("and says what it is in the line of content", "is not delivering" in feed_message.get("content", ""))
e.reset_feeds()
check("after a restart of the proxy nothing is missed until a source has delivered again",
      look(4, 4000, "reconnecting") == [] and look(2800, 4100) == [] and look(4, 4100 + 60, "reconnecting") == []
      and len(look(4, 4100 + 60 + 310, "reconnecting")) == 1)
check("the rule goes to Discord with the others", "discord" in next(r for r in defaults() if r.kind == "feed").channels)
check("it is one of the default rules", any(r.name == "feed-down" and r.kind == "feed" and r.down_after_s == 300.0
                                            for r in bridge.DEFAULT_RULES))


class Sources(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = json.dumps({"stations": 8160, "sources": [{"name": "IRIS / EarthScope DMC", "status": "running",
                                                         "assigned": 3916, "live": 3713}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


served = http.server.HTTPServer(("127.0.0.1", 0), Sources)
threading.Thread(target=served.serve_forever, daemon=True).start()
check("the sources are read from the proxy's small per-source answer",
      bridge.fetch_sources(f"http://127.0.0.1:{served.server_port}/api/sources")
      == [{"name": "IRIS / EarthScope DMC", "status": "running", "assigned": 3916, "live": 3713}])
served.shutdown()
code, out = cli("--test-alert", "feed-down")
last = log_lines(CLI_DATA / "discord_alerts.jsonl")[-1]
check("`--test-alert feed-down` fires it on a made-up outage (no webhook here: exit 2)",
      code == 2 and last["rule"] == "feed-down" and last["synthetic"] is True and last["stations_assigned"] == 2807
      and "did not fire" not in out, out[-300:])

print(f"\n{len(fails)} failed, {len(skipped)} skipped")
print(f"RESULT test_discord_alerts: {'PASS' if not fails else 'FAIL ' + ', '.join(fails)}"
      + (f" (skipped: {', '.join(skipped)})" if skipped else ""))
sys.exit(1 if fails else 0)
