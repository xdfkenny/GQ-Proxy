"""Discord alert bridge: the proxy's earthquakes -> the Discord webhook, by the rule table of
vrem-ingest (D:\\dev\\vrem-monitor).

The alerting is vrem-ingest's engine (vrem_ingest/alert.py), so an earthquake behaves the same
here as on the PC's banner:

* the gate is the estimated intensity where you are, not the epicentral magnitude: a M4.9 in
  Panamá (1,400 km, MMI I) does not post, a shallow M4.3 at Naiguatá (26 km, MMI IV) does;
* the rules are explicit (`--rules` prints them), each with a severity, and of the rules one
  earthquake matches only the most severe is dispatched: one earthquake, one message;
* cooldowns are per rule; an event older than ten minutes is not news, so a start replays
  nothing; a distance rule stays silent when there is no reference point;
* every alert is written as a JSON line with what each channel answered, and a channel that
  fails never stops the others;
* it can be verified without an earthquake: `--check`, `--rules`, `--test-alert <rule>`.

The earthquakes arrive the moment the proxy has them, over GlobalQuake's own protocol (port
38000). The bridge used to poll /api/status every three seconds: up to three seconds held back,
and a tenth of a second of the proxy's single interpreter spent on every poll.

On Discord: critical posts with @here, warning posts without a mention, info stays in the log.
Where a GlobalQuake window exists (a PC running the client) its screenshot follows as a second
message: the alert goes out first, and a stuck window cannot hold it back.

    python tools/discord_alerts.py                       run
    python tools/discord_alerts.py --check               proxy and webhook reachable
    python tools/discord_alerts.py --rules               the rule table
    python tools/discord_alerts.py --test-alert felt-nearby
    python tools/discord_alerts.py --status              the last alerts from the log
    python tools/discord_alerts.py --dry-run --seconds 60  ...deciding, logging, not posting
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid as _uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import gqproxy.gqwire as wire  # noqa: E402  (the proxy's own codec for GlobalQuake's protocol)
from gqproxy.gqwire import PacketReader  # noqa: E402
from gqproxy.jser import JavaWriter, JObject  # noqa: E402

# where the logs and the webhook live: the mounted data folder in the container, data/ here.
# $GQPROXY_ALERTS_DATA moves it (the tests keep the real log and webhook out of their way).
DATA = Path(os.environ.get("GQPROXY_ALERTS_DATA") or ROOT / "data")
TEXT_LOG = DATA / "discord_alerts.log"
JSONL_LOG = DATA / "discord_alerts.jsonl"
WEBHOOK_FILE = DATA / "discord_webhook.txt"
USER_AGENT = "VREM-EEW/2.0 (seismic alert bridge)"

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    ref_lat: float | None = 10.48304       # Caracas, GlobalQuake's own home default
    ref_lon: float | None = -66.88477
    ref_label: str = "Caracas"
    site_factor: float = 1.3               # 1.0 rock, 1.3-1.6 Caracas sediments
    max_event_age_s: float = 600.0
    alerts_enabled: bool = True            # off: every rule goes to the log only
    alert_channels: list[str] = field(default_factory=lambda: ["log", "discord"])
    # rules without a distance that also go to Discord (info rules stay in the log otherwise)
    discord_rules: list[str] = field(default_factory=list)
    rule_overrides: dict = field(default_factory=dict)    # rule name -> {"enabled": ..., "channels": [...]}
    source_down_after_s: float = 120.0     # the link lost this long before Discord is told
    screenshots: bool = True               # the GlobalQuake window follows the alert where there is one
    gq_host: str = "127.0.0.1"
    gq_port: int = 38000
    # the proxy's per-source health, for the feed rules: where to read it (default: the proxy's
    # dashboard on the host of the GlobalQuake port) and how often
    sources_url: str = ""
    feed_poll_s: float = 30.0


def load_config(path: str | None = None) -> Config:
    """The config file if there is one (the argument, then $GQPROXY_ALERTS_CONFIG, then
    data/discord_alerts.json), with the environment over it. A missing file is the defaults."""
    file = path or os.environ.get("GQPROXY_ALERTS_CONFIG") or str(DATA / "discord_alerts.json")
    values: dict = {}
    if os.path.isfile(file):
        try:
            values = json.loads(Path(file).read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot read config {file}: {exc}")
    known = {k: v for k, v in values.items() if k in Config.__dataclass_fields__}
    unknown = sorted(set(values) - set(known))
    if unknown:
        print(f"config: ignoring unknown keys {unknown}")
    cfg = Config(**known)
    # the container's compose names the proxy by the status URL it used to poll
    status_url = os.environ.get("GQPROXY_STATUS_URL", "")
    if status_url:
        host = urllib.parse.urlsplit(status_url).hostname
        if host:
            cfg.gq_host = host
    cfg.gq_host = os.environ.get("GQPROXY_GQ_HOST", cfg.gq_host)
    cfg.gq_port = int(os.environ.get("GQPROXY_GQ_PORT", cfg.gq_port))
    if file and os.path.isfile(file):
        print(f"config: {file}")
    return cfg


def read_webhook() -> str | None:
    """The Discord webhook: $GQPROXY_DISCORD_WEBHOOK, else data/discord_webhook.txt."""
    url = (os.environ.get("GQPROXY_DISCORD_WEBHOOK") or "").strip()
    if not url and WEBHOOK_FILE.exists():
        url = WEBHOOK_FILE.read_text(encoding="utf-8").strip()
    return url if url.startswith("https://discord.com/api/webhooks/") else None


# --------------------------------------------------------------------------- #
# log
# --------------------------------------------------------------------------- #
def log(message: str) -> None:
    """One line to stdout and to the text log: the bridge runs hidden, so the file is the
    only way to see why a send failed."""
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        with open(TEXT_LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# rules
# --------------------------------------------------------------------------- #
@dataclass
class Rule:
    """One alert condition. All specified thresholds must be met (AND)."""
    name: str
    kind: str = "event"              # event | source | feed
    enabled: bool = True
    min_magnitude: float | None = None
    max_distance_km: float | None = None   # from the configured reference point
    # Estimated MMI at the reference point: the gate that stops a distant M4.9 from waking
    # anyone. The epicentre magnitude says nothing about what the ground does where you are.
    min_mmi: float | None = None
    min_station_count: int | None = None
    sources: list[str] = field(default_factory=list)   # empty = any
    source: str | None = None        # for source rules
    # for feed rules (the proxy's own sources): a source that once delivered this many live
    # stations, and now delivers to less than a quarter of its best for this long
    min_feed_stations: int = 50
    down_after_s: float = 300.0
    cooldown_s: float = 900.0
    severity: str = "info"           # info | warning | critical
    channels: list[str] = field(default_factory=list)

    def describe(self) -> str:
        if self.kind == "source":
            return f"source {self.source} unhealthy"
        if self.kind == "feed":
            return (f"one of the proxy's sources that once delivered >={self.min_feed_stations} stations "
                    f"delivers to under a quarter of its stations for {self.down_after_s:g} s")
        bits = []
        if self.min_magnitude is not None:
            bits.append(f"M>={self.min_magnitude:g}")
        if self.max_distance_km is not None:
            bits.append(f"within {self.max_distance_km:g} km")
        if self.min_mmi is not None:
            bits.append(f"MMI>={self.min_mmi:g} here")
        if self.min_station_count is not None:
            bits.append(f">={self.min_station_count} stations")
        if self.sources:
            bits.append("or".join(self.sources))
        return "event " + ", ".join(bits or ["any"])


# --------------------------------------------------------------------------- #
# felt-intensity model: vrem-ingest's, unchanged
# --------------------------------------------------------------------------- #
# Point-source, log-linear GMPE (Joyner-Boore form), tuned for shallow northern-Venezuela
# crust so that M5.0 @ 20 km ~= 0.10 g (MMI VI), M4.3 @ 25 km ~= MMI IV and M4.9 @ 1000 km is
# below MMI I. The same constants as vrem_ingest/alert.py; tests/test_discord_alerts.py holds
# the two copies together whenever that tree is on the machine.
_GMPE_A, _GMPE_B, _GMPE_C, _GMPE_K = 0.406, 0.6, 1.05, 0.002

# USGS ShakeMap median PGA (%g) -> MMI, converted to gal.
_MMI_TABLE = [
    (1, 0.17 * 9.80665), (2, 0.17 * 9.80665), (3, 1.4 * 9.80665),
    (4, 3.9 * 9.80665), (5, 9.2 * 9.80665), (6, 18 * 9.80665),
    (7, 34 * 9.80665), (8, 65 * 9.80665), (9, 124 * 9.80665),
    (10, 250 * 9.80665),
]


def estimate_pga_gal(magnitude: float, hypocentral_km: float, site_factor: float = 1.0) -> float:
    r = max(hypocentral_km, 0.5)
    log10_pga = (_GMPE_A + _GMPE_B * magnitude - _GMPE_C * math.log10(r) - _GMPE_K * r)
    return 10 ** log10_pga * site_factor


def pga_to_mmi(pga_gal: float) -> float:
    if pga_gal <= 0:
        return 0.0
    x = math.log10(pga_gal)
    first = _MMI_TABLE[0]
    if pga_gal <= first[1]:
        return max(0.0, x - math.log10(first[1]) + 1.0)
    for i in range(1, len(_MMI_TABLE)):
        lo, hi = _MMI_TABLE[i - 1], _MMI_TABLE[i]
        if pga_gal <= hi[1]:
            t = (x - math.log10(lo[1])) / (math.log10(hi[1]) - math.log10(lo[1]))
            return lo[0] + t * (hi[0] - lo[0])
    return float(_MMI_TABLE[-1][0])


def estimate_mmi(magnitude: float, depth_km: float, distance_km: float, site_factor: float = 1.3) -> float:
    """Estimated MMI at the reference point (site amplification included)."""
    depth = max(depth_km if depth_km and depth_km > 0 else 10.0, 3.0)
    hypo = math.hypot(max(distance_km, 0.0), depth)
    return pga_to_mmi(estimate_pga_gal(magnitude, hypo, site_factor))


def s_wave_eta_s(distance_km: float, origin_ms: int, now: float) -> float | None:
    """Seconds until the S-wave reaches the reference point (negative = passed)."""
    if not origin_ms:
        return None
    return distance_km / 3.5 - (now - origin_ms / 1000.0)


def pga_here_g(magnitude: float, depth_km: float, distance_km: float, site_factor: float) -> float:
    """The model's PGA at the reference point, in g: the number the MMI above was computed
    from, so the message's two fields always agree."""
    depth = max(depth_km if depth_km and depth_km > 0 else 10.0, 3.0)
    return estimate_pga_gal(magnitude, math.hypot(max(distance_km, 0.0), depth), site_factor) / 980.665


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


# Two reports this close in time and space are one earthquake: vrem-ingest's merge rule.
SAME_ORIGIN_MS = 120_000
SAME_QUAKE_KM = 150.0


# --------------------------------------------------------------------------- #
# rules of the channel
# --------------------------------------------------------------------------- #
# The four local rules are vrem-ingest's, with the same thresholds, severities and cooldowns.
# The two that follow have no distance and are information: they stay in the log unless the
# config names them in `discord_rules`. `major-worldwide` is what the bridge posted until
# 2026-12-10 (M5+ anywhere); by vrem-ingest's standard a quake nobody feels here is not an alert.
DEFAULT_RULES: list[Rule] = [
    Rule(name="damaging-nearby", kind="event", min_magnitude=4.5, max_distance_km=250.0,
         min_mmi=5.5, cooldown_s=1800, severity="critical", channels=["log", "discord"]),
    Rule(name="felt-nearby", kind="event", min_magnitude=3.5, max_distance_km=400.0,
         min_mmi=3.0, cooldown_s=900, severity="warning", channels=["log", "discord"]),
    Rule(name="strong-nearby", kind="event", min_magnitude=5.0, max_distance_km=500.0,
         min_mmi=2.5, cooldown_s=1800, severity="critical", channels=["log", "discord"]),
    Rule(name="moderate-nearby", kind="event", min_magnitude=4.0, max_distance_km=300.0,
         min_mmi=3.0, cooldown_s=900, severity="warning", channels=["log", "discord"]),
    Rule(name="well-observed", kind="event", min_magnitude=4.5, min_station_count=8,
         sources=["globalquake"], cooldown_s=1800, severity="info", channels=["log"]),
    Rule(name="major-worldwide", kind="event", min_magnitude=5.0,
         cooldown_s=1800, severity="info", channels=["log"]),
    # vrem-ingest keeps this in the log because its dashboard shows outages; Discord is the
    # only place this bridge can say that it has gone blind
    Rule(name="source-down", kind="source", source="globalquake", cooldown_s=3600,
         severity="warning", channels=["log", "discord"]),
    # The same rule for the proxy's own sources. On 2026-12-11 the RaspberryShake service
    # closed the proxy's connection 129 times between 04:40 and 06:02: about 2,800 stations,
    # the two near Caracas among them, were not analysed for 82 minutes and nothing said so.
    # "Not delivering" is not the source's status (it flaps while it reconnects): it is
    # delivering to less than a quarter of the stations it had live at its best in this run.
    Rule(name="feed-down", kind="feed", min_feed_stations=50, down_after_s=300.0, cooldown_s=3600,
         severity="warning", channels=["log", "discord"]),
]


def wire_rules(rules: list[Rule], cfg: Config) -> list[Rule]:
    """The config over the defaults, as vrem-ingest's supervisor does it: with alerting off
    everything is logged only; `alert_channels` replaces the channels of the local rules, and
    Discord takes warnings and above; rules without a distance keep the log unless named."""
    wired: list[Rule] = []
    for rule in rules:
        channels = ["log"]
        if cfg.alerts_enabled and "discord" in cfg.alert_channels:
            if rule.kind in ("source", "feed"):
                channels.append("discord")
            elif rule.max_distance_km is not None and rule.severity in ("warning", "critical"):
                channels.append("discord")
            elif rule.name in cfg.discord_rules:
                channels.append("discord")
        rule = replace(rule, channels=channels)
        override = cfg.rule_overrides.get(rule.name)
        if override:
            rule = replace(rule, enabled=bool(override.get("enabled", rule.enabled)),
                           channels=list(override.get("channels", rule.channels)))
        wired.append(rule)
    return wired


# --------------------------------------------------------------------------- #
# alert record
# --------------------------------------------------------------------------- #
@dataclass
class Alert:
    rule: str
    severity: str
    title: str
    body: str
    t: float = field(default_factory=time.time)
    source: str | None = None
    magnitude: float | None = None
    distance_km: float | None = None
    pga_g: float | None = None
    mmi: float | None = None          # estimated intensity at the reference point
    eta_s: float | None = None        # seconds until the S-wave (negative = passed)
    delivered: dict = field(default_factory=dict)
    synthetic: bool = False           # a --test-alert run: there was no earthquake
    event_id: str | None = None       # the proxy's uuid of the earthquake
    # what the Discord message shows as fields; vrem-ingest carries these in its body only
    region: str = ""
    depth_km: float | None = None
    station_count: int | None = None
    pga_here_g: float | None = None   # the model's PGA at the reference point, in g
    mmi_level: int | None = None      # the whole Modified Mercalli level nearest to the estimate
    ref_label: str = ""
    # for a feed rule: the stations of the source, and for how long it has not been delivering
    stations_assigned: int | None = None
    outage_min: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# event
# --------------------------------------------------------------------------- #
@dataclass
class Event:
    """One earthquake as the proxy announces it."""
    source: str                       # globalquake (a live solution) | catalogue (an archived one)
    source_id: str                    # the proxy's uuid
    origin_ms: int
    magnitude: float
    lat: float
    lon: float
    depth_km: float
    region: str
    station_count: int | None = None


def _plain(value):
    """Decoded protocol values as plain Python: nested objects as dicts, uuids as text."""
    if isinstance(value, JObject):
        return {key: _plain(item) for key, item in value.fields.items()}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, _uuid.UUID):
        return str(value)
    return value


def event_from_packet(name: str, fields: dict) -> Event | None:
    """The earthquake in a packet of the proxy, or None when it carries none."""
    if name == "HypocenterDataPacket":
        packet = _plain(fields)
        data = packet.get("data") or {}
        advanced = packet.get("advancedHypocenterData") or {}
        quality = advanced.get("qualityData") or {}
        count = advanced.get("stationCountData") or {}
        stations = quality.get("stations", count.get("used"))
        return _event("globalquake", data, stations)
    if name == "ArchivedQuakePacket":
        packet = _plain(fields)
        return _event("catalogue", packet.get("archivedQuakeData") or {}, None)
    return None


def _event(source: str, data: dict, stations) -> Event | None:
    try:
        magnitude, lat, lon = float(data["magnitude"]), float(data["lat"]), float(data["lon"])
        origin = int(data["origin"])
    except (KeyError, TypeError, ValueError):
        return None
    stations = int(stations) if isinstance(stations, (int, float)) and not isinstance(stations, bool) else None
    return Event(source=source, source_id=str(data.get("uuid") or ""), origin_ms=origin, magnitude=magnitude,
                 lat=lat, lon=lon, depth_km=float(data.get("depth") or 0.0),
                 region=str(data.get("region") or "unknown area"), station_count=stations)


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #
class AlertEngine:
    """vrem-ingest's engine for events and source health. It has no shaking rules: this
    bridge sits on a server, not on the phone that feels the quake."""

    def __init__(self, rules: list[Rule] | None = None, ref_lat: float | None = None,
                 ref_lon: float | None = None, ref_label: str = "reference point",
                 max_event_age_s: float = 600.0, site_factor: float = 1.3) -> None:
        self.rules = rules if rules is not None else list(DEFAULT_RULES)
        self.ref_lat, self.ref_lon = ref_lat, ref_lon
        self.ref_label = ref_label
        self.max_event_age_s = max_event_age_s
        self.site_factor = site_factor
        self.channels: dict[str, object] = {}
        self.lock = threading.RLock()
        self.last_fired: dict[str, float] = {}
        self.history: list[Alert] = []
        self.earthquakes: dict[str, dict] = {}     # what has been told of each earthquake
        self.feeds: dict[str, dict] = {}           # each proxy source: its best, its outage, what was told
        self.delivery_failures = 0

    def add_channel(self, channel) -> None:
        self.channels[getattr(channel, "name", type(channel).__name__)] = channel

    def available_channels(self) -> list[str]:
        return sorted(self.channels)

    # -- rule matching ---------------------------------------------------- #
    def _distance(self, ev: Event) -> float | None:
        if self.ref_lat is None or self.ref_lon is None:
            return None
        return haversine_km(self.ref_lat, self.ref_lon, ev.lat, ev.lon)

    def _matches(self, rule: Rule, ev: Event, distance: float | None, mmi: float | None = None) -> bool:
        if not rule.enabled:
            return False
        if rule.sources and ev.source not in rule.sources:
            return False
        if rule.min_magnitude is not None and ev.magnitude < rule.min_magnitude:
            return False
        if rule.max_distance_km is not None:
            # No reference point configured means the rule cannot be evaluated.
            # Not firing is the safe choice; firing on unknown distance is not.
            if distance is None:
                return False
            if distance > rule.max_distance_km:
                return False
        if rule.min_mmi is not None:
            # Same logic: without a reference point there is no intensity to estimate, so the
            # rule stays silent rather than guessing.
            if mmi is None or mmi < rule.min_mmi:
                return False
        if rule.min_station_count is not None:
            if ev.station_count is None or ev.station_count < rule.min_station_count:
                return False
        return True

    def _cooldown_ok(self, rule: Rule) -> bool:
        last = self.last_fired.get(rule.name)
        return last is None or (time.time() - last) >= rule.cooldown_s

    def _told_of(self, ev: Event) -> dict:
        """What has been told of this earthquake so far.

        vrem-ingest merges the reports of one earthquake before they reach its engine: two
        within two minutes and 150 km are one quake. The proxy tells of one earthquake up to
        three times through this one link, under three ids (its own solution, the public
        server's, a catalogue's), besides its own revisions. Without the same merge here, each
        report that arrived while the first rule was cooling took the tier below it: one
        earthquake, three messages, the later ones claiming less than the first."""
        for told in reversed(list(self.earthquakes.values())):
            if told["source_id"] == ev.source_id or (
                    abs(told["origin_ms"] - ev.origin_ms) <= SAME_ORIGIN_MS
                    and haversine_km(told["lat"], told["lon"], ev.lat, ev.lon) <= SAME_QUAKE_KM):
                return told
        return None

    # -- entry points ----------------------------------------------------- #
    def on_event(self, ev: Event, synthetic: bool = False) -> list[Alert]:
        fired: list[Alert] = []
        # Catch-up and delayed feeds deliver events after the fact. Alerting on them would
        # turn a restart into a burst of stale "earthquake" pushes; they belong in the record,
        # not on a phone at 3 a.m.
        if ev.origin_ms:
            age = time.time() - ev.origin_ms / 1000.0
            if age > self.max_event_age_s:
                return fired
        distance = self._distance(ev)
        mmi = None
        if distance is not None and ev.magnitude:
            mmi = estimate_mmi(ev.magnitude, ev.depth_km, distance, self.site_factor)
        eta = s_wave_eta_s(distance, ev.origin_ms, time.time()) if distance is not None else None

        matched: list[Rule] = []
        for rule in self.rules:
            if rule.kind != "event" or not self._matches(rule, ev, distance, mmi):
                continue
            if not self._cooldown_ok(rule):
                continue
            matched.append(rule)

        # One earthquake, one notification. Several tiers can match the same event (felt /
        # moderate / strong); dispatching all of them would put four messages on the channel
        # for the same quake. Keep the most severe local rule. Distance-less rules (the
        # informational feed) are informational and may still co-fire.
        rank = {"info": 0, "warning": 1, "critical": 2}
        local = [r for r in matched if r.max_distance_km is not None]
        others = [r for r in matched if r.max_distance_km is None]
        if local:
            best = max(local, key=lambda r: (rank.get(r.severity, 0), r.min_magnitude or 0, r.min_mmi or 0))
            local = [best]

        # ...and once per earthquake, whatever the proxy's reports and revisions call it. A
        # later report speaks only when it is harsher news than what went out.
        told = self._told_of(ev)
        if told is None:
            told = {"source_id": ev.source_id, "origin_ms": ev.origin_ms, "lat": ev.lat, "lon": ev.lon,
                    "rank": -1, "info": False}
            self.earthquakes[ev.source_id or f"{ev.origin_ms}-{ev.lat}-{ev.lon}"] = told
            del list(self.earthquakes)[:-200]
        if local and told["rank"] >= rank[local[0].severity]:
            local = []
        if told["info"]:
            others = []

        for rule in local + others:
            where = f"{ev.region}"
            if distance is not None:
                where += f", {distance:.0f} km from {self.ref_label}"
            sta = f", {ev.station_count} stations" if ev.station_count else ""
            felt = f", MMI {mmi:.1f} here" if mmi is not None else ""
            lead = (f", S-wave {eta:+.0f}s" if eta is not None else "")
            alert = Alert(
                rule=rule.name, severity=rule.severity,
                title=f"M{ev.magnitude:.1f} {ev.region}",
                body=f"{ev.source}: M{ev.magnitude:.1f} at {ev.depth_km:.0f} km depth, "
                     f"{where}{sta}{felt}{lead}. Detected {time.strftime('%H:%M:%S')}.",
                source=ev.source, magnitude=ev.magnitude,
                distance_km=round(distance, 1) if distance is not None else None,
                mmi=round(mmi, 1) if mmi is not None else None,
                eta_s=round(eta, 1) if eta is not None else None,
                synthetic=synthetic, event_id=ev.source_id or None,
                region=ev.region, depth_km=ev.depth_km, station_count=ev.station_count,
                ref_label=self.ref_label,
                mmi_level=mmi_level_reached(mmi) if mmi is not None else None,
                pga_here_g=(round(pga_here_g(ev.magnitude, ev.depth_km, distance, self.site_factor), 4)
                            if distance is not None and ev.magnitude else None),
            )
            self._dispatch(rule, alert)
            fired.append(alert)
        if local:
            told["rank"] = max(told["rank"], rank[local[0].severity])
        if others:
            told["info"] = True
        return fired

    def on_source_state(self, source: str, state: str, detail: str = "", synthetic: bool = False) -> list[Alert]:
        fired: list[Alert] = []
        healthy = state in ("ok", "connected")
        for rule in self.rules:
            if rule.kind != "source" or not rule.enabled or rule.source != source:
                continue
            if healthy:
                # recovering is not itself an alert, but it clears the cooldown
                self.last_fired.pop(rule.name, None)
                continue
            if not self._cooldown_ok(rule):
                continue
            alert = Alert(
                rule=rule.name, severity=rule.severity,
                title=f"{source} is {state}",
                body=f"Data source {source} reported {state}" + (f": {detail}" if detail else "")
                     + ". Values may be incomplete.",
                source=source, synthetic=synthetic,
            )
            self._dispatch(rule, alert)
            fired.append(alert)
        return fired

    def reset_feeds(self) -> None:
        """Forget what the sources delivered: the proxy has just started again, and every
        source is low for its first minutes without that being an outage."""
        self.feeds = {}

    def on_feeds(self, feeds: list[dict], now: float | None = None, synthetic: bool = False) -> list[Alert]:
        """One look at the proxy's sources (`/api/sources`: name, status, detail, assigned, live).
        A source that once delivered `min_feed_stations` live stations and delivers to less
        than a quarter of its best for `down_after_s` is told, once per outage; when it
        delivers again the outage is over and the cooldown with it."""
        now = time.time() if now is None else now
        fired: list[Alert] = []
        for rule in self.rules:
            if rule.kind != "feed" or not rule.enabled:
                continue
            for feed in feeds:
                name = str(feed.get("name") or "")
                live, assigned = int(feed.get("live") or 0), int(feed.get("assigned") or 0)
                if not name:
                    continue
                state = self.feeds.setdefault(name, {"best": 0, "since": None, "told": False})
                state["best"] = max(state["best"], live)
                if state["best"] < rule.min_feed_stations:
                    continue                        # never delivered enough in this run: nothing to miss
                key = f"{rule.name}:{name}"
                if live * 4 >= state["best"]:
                    if state["since"] is not None:
                        log(f"[feed] {name} delivers again ({live} of its {state['best']} best stations live)")
                    state["since"], state["told"] = None, False
                    self.last_fired.pop(key, None)  # recovering is not an alert, but it clears the cooldown
                    continue
                if state["since"] is None:
                    state["since"] = now
                    continue
                down_min = (now - state["since"]) / 60.0
                if down_min * 60 < rule.down_after_s or state["told"]:
                    continue
                last = self.last_fired.get(key)
                if last is not None and now - last < rule.cooldown_s:
                    continue
                state["told"] = True
                state_name = str(feed.get("status") or "?")
                detail = str(feed.get("detail") or "")[:120]
                alert = Alert(
                    rule=rule.name, severity=rule.severity,
                    title=f"{name} is not delivering",
                    body=f"Source {name} has delivered to fewer than a quarter of its stations for "
                         f"{down_min:.0f} min ({live} of {assigned} stations live; {state_name}"
                         + (f": {detail}" if detail else "") + ")."
                         " Those stations are not being analysed meanwhile. Values may be incomplete.",
                    source=name, station_count=live, stations_assigned=assigned,
                    outage_min=down_min, synthetic=synthetic,
                )
                self._dispatch(rule, alert)
                fired.append(alert)
        return fired

    # -- delivery --------------------------------------------------------- #
    def _dispatch(self, rule: Rule, alert: Alert) -> None:
        self.last_fired[rule.name] = time.time()
        results: dict[str, bool] = {}
        targets = list(rule.channels or ["log"])
        # Log last: the log line serialises `alert.delivered`, so writing it before the push
        # channels would always record an empty delivery map.
        if "log" in targets:
            targets = [t for t in targets if t != "log"] + ["log"]
        for name in targets:
            channel = self.channels.get(name)
            if channel is None:
                # vrem-ingest's record leaves this out; a channel that was asked for and is
                # not there belongs in it as much as one that failed
                results[name] = False
            else:
                try:
                    results[name] = bool(channel.send(alert))
                except Exception as exc:  # noqa: BLE001 - one broken channel must not silence the rest
                    log(f"[alert] channel {name} raised: {exc!r}")
                    results[name] = False
            # Update as we go: the log channel serialises this map and runs last, so it must
            # already reflect the push result by the time it writes.
            alert.delivered = dict(results)
        if not any(results.values()):
            self.delivery_failures += 1
        with self.lock:
            self.history.append(alert)
            del self.history[:-200]

    def recent(self, limit: int = 50) -> list[dict]:
        with self.lock:
            return [a.to_dict() for a in self.history[-limit:]][::-1]

    def status(self) -> dict:
        with self.lock:
            return {
                "rules": [{**asdict(r), "description": r.describe(), "last_fired": self.last_fired.get(r.name)}
                          for r in self.rules],
                "channels": self.available_channels(),
                "alerts": len(self.history),
                "delivery_failures": self.delivery_failures,
            }


# --------------------------------------------------------------------------- #
# channels
# --------------------------------------------------------------------------- #
class Channel:
    name = "base"

    def send(self, alert: Alert) -> bool:
        raise NotImplementedError


class LogChannel(Channel):
    """`[alert] {json}` on stdout and in the text log, and the same line in the JSONL file."""
    name = "log"

    def send(self, alert: Alert) -> bool:
        line = json.dumps(alert.to_dict(), ensure_ascii=False)
        log(f"[alert] {line}")
        try:
            DATA.mkdir(parents=True, exist_ok=True)
            with open(JSONL_LOG, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:
            log(f"[alert] log file failed: {exc}")
            return False
        return True


# The colours of vrem-ingest's banner: coral for what can hurt you.
SEVERITY_COLOUR = {"critical": 0xF7685E, "warning": 0xF7A94B, "info": 0x5B7FA6}

# Drop, Cover and Hold On, labelled in English and Chinese, drawn under the figures of every
# alert that asks something of you.
PICTOGRAMS = Path(__file__).resolve().parent / "vrem-pictograms-horizontal-labeled.png"
PICTOGRAMS_ALT = "Drop, Cover and Hold On: three pictograms, labelled in English and Chinese"

# What each Modified Mercalli level is called (USGS ShakeMap's words).
MMI_ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
MMI_WORDS = ["Not felt", "Not felt", "Weak", "Weak", "Light", "Moderate", "Strong", "Very strong",
             "Severe", "Violent", "Extreme"]

# What the message asks, by severity. A critical is the one that interrupts: it is the only
# one that mentions everyone.
ACTION = {
    "critical": "@here **EARTHQUAKE EARLY WARNING — TAKE ACTION**",
    "warning": "**Earthquake nearby — shaking possible here**",
    "info": "**Earthquake detected**",
}
ADVICE = {
    "critical": "**DROP, COVER, and HOLD ON.**\n"
                "Protect your head and neck. Stay away from glass, exterior walls, and heavy objects.",
    "warning": "**If shaking starts: DROP, COVER, and HOLD ON.**\n"
               "Stay away from glass, exterior walls, and heavy objects. Do not run outside.",
    "info": "Detected by the network. Not expected to be felt here.",
}


def mmi_level_reached(mmi: float) -> int:
    """The whole Modified Mercalli level the estimate has reached, 1 to 10: the one below,
    never the one it approaches. 6.5 is VI until the estimate is 7. Taken from the estimate
    itself, never from the rounded one in the record."""
    return min(10, max(1, int(mmi)))


def iso_millis(epoch_s: float) -> str:
    seconds = int(epoch_s)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{int(round((epoch_s - seconds) * 1000)) % 1000:03d}Z"


def discord_payload(alert: Alert) -> dict:
    """The message as it was laid out on 2026-12-10: a line of action, then one embed with the
    protective instruction, six figures and the Drop-Cover-Hold pictograms under them."""
    earthquake = alert.magnitude is not None
    severity = alert.severity if alert.severity in ACTION else "info"
    title = alert.title
    if earthquake:
        title = f"🚨 M{alert.magnitude:.1f} — {alert.region}"
        if alert.distance_km is not None:
            title += f" ({alert.distance_km:.0f} km from {alert.ref_label})"
    description = ADVICE[severity] if earthquake else alert.body

    def cell(name: str, value: str) -> dict:
        return {"name": name, "value": value, "inline": True}

    cells: list[dict] = []
    if alert.mmi is not None:
        level = alert.mmi_level or mmi_level_reached(alert.mmi)
        cells.append(cell("Estimated Intensity", f"**MMI {MMI_ROMAN[level]}** ({MMI_WORDS[level]})"))
    if alert.eta_s is not None:
        cells.append(cell("S-Wave Arrival", f"**{alert.eta_s:+.0f}s**"))
    if alert.pga_here_g is not None:
        cells.append(cell("Peak Ground Accel.", f"**{alert.pga_here_g:.2f} g**"))
    if earthquake:
        depth = f" · {alert.depth_km:.0f} km depth" if alert.depth_km is not None else ""
        cells.append(cell("Magnitude & Depth", f"M{alert.magnitude:.1f}{depth}"))
    if alert.distance_km is not None:
        cells.append(cell("Distance", f"{alert.distance_km:.0f} km from {alert.ref_label}"))
    if alert.stations_assigned is not None:        # a feed rule: the source's stations, and for how long
        cells.append(cell("Stations", f"{alert.station_count or 0} of {alert.stations_assigned} live"))
        if alert.outage_min is not None:
            cells.append(cell("Not delivering", f"for {alert.outage_min:.0f} min"))
    elif alert.source:
        stations = f" · {alert.station_count} stations" if alert.station_count else ""
        cells.append(cell("Source / Stations", f"`{alert.source}`{stations}"))

    embed: dict = {"title": title, "description": description, "color": SEVERITY_COLOUR[severity],
                   "footer": {"text": f"vrem-ingest · rule: {alert.rule} · severity: {severity}"},
                   "timestamp": iso_millis(alert.t)}
    if cells:
        embed["fields"] = cells
    payload: dict = {"username": "VREM EEW Monitor", "attachments": []}
    content = ACTION[severity] if earthquake else f"⚠️ **{alert.title}**"
    if alert.synthetic:
        # shown as it would go out, but nobody is pinged by a test
        payload["allowed_mentions"] = {"parse": []}
        content = "🧪 **TEST ALERT — this is not an earthquake** " + content
    elif severity == "critical":
        payload["allowed_mentions"] = {"parse": ["everyone"]}
    if content:
        payload["content"] = content
    if earthquake and severity in ("warning", "critical") and PICTOGRAMS.is_file():
        embed["image"] = {"url": f"attachment://{PICTOGRAMS.name}"}
        payload["attachments"] = [{"id": 0, "filename": PICTOGRAMS.name, "description": PICTOGRAMS_ALT}]
    payload["embeds"] = [embed]
    return payload


def multipart(payload: dict, filename: str, data: bytes) -> tuple[bytes, str]:
    """The message with a file under it: `payload_json`, then `files[0]`, as a webhook takes."""
    boundary = "----vremboundary42"
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
            f"Content-Type: application/json\r\n\r\n").encode("utf-8")
    file = (f'--{boundary}\r\nContent-Disposition: form-data; name="files[0]"; filename="{filename}"\r\n'
            f"Content-Type: image/png\r\n\r\n").encode("utf-8")
    body = (head + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\r\n"
            + file + data + b"\r\n" + f"--{boundary}--\r\n".encode("utf-8"))
    return body, f"multipart/form-data; boundary={boundary}"


class DiscordChannel(Channel):
    """The webhook. A post that is rate limited waits for the time Discord asks and tries once
    more; anything else is logged with Discord's answer and counts as not delivered."""

    name = "discord"

    def __init__(self, webhook: str, post: bool = True, screenshot: Callable[[Alert], None] | None = None,
                 timeout: float = 15.0) -> None:
        self.webhook = webhook
        self.post = post
        self.screenshot = screenshot
        self.timeout = timeout

    def send(self, alert: Alert) -> bool:
        payload = discord_payload(alert)
        if not self.post:
            shown = {**payload, "attachments": [a["filename"] for a in payload["attachments"]]}
            log(f"[alert] discord (dry run, not sent): {json.dumps(shown, ensure_ascii=False)[:400]}")
            return True
        try:
            status = self._send_payload(payload)
        except urllib.error.HTTPError as exc:
            log(f"discord post FAILED {exc.code}: {exc.read()[:300].decode('utf-8', 'replace')}")
            return False
        except (urllib.error.URLError, OSError) as exc:
            log(f"discord post FAILED: {exc}")
            return False
        log(f"discord post: {status}")
        if self.screenshot is not None and not alert.synthetic and alert.severity != "info":
            self.screenshot(alert)
        return True

    def _request(self, payload: dict) -> urllib.request.Request:
        data = PICTOGRAMS.read_bytes() if payload["attachments"] else b""
        if data:
            body, content_type = multipart(payload, PICTOGRAMS.name, data)
        else:
            if payload["attachments"]:
                log(f"the pictograms are missing ({PICTOGRAMS}): sent without the image")
                payload["embeds"][0].pop("image", None)
                payload["attachments"] = []
            body, content_type = json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json"
        req = urllib.request.Request(self.webhook, data=body, method="POST")
        req.add_header("Content-Type", content_type)
        req.add_header("User-Agent", USER_AGENT)
        return req

    def _send_payload(self, payload: dict) -> int:
        try:
            with urllib.request.urlopen(self._request(payload), timeout=self.timeout) as reply:
                return reply.status
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            body = exc.read()
            try:
                retry_ms = float(json.loads(body.decode("utf-8", "replace")).get("retry_after", 1000))
            except ValueError:
                retry_ms = 1000
            log(f"discord rate limited: waiting {retry_ms / 1000:.1f} s")
            time.sleep(min(max(retry_ms, 500) / 1000, 10))
            with urllib.request.urlopen(self._request(payload), timeout=self.timeout) as reply:
                return reply.status
# --------------------------------------------------------------------------- #
# the GlobalQuake window, where there is one
# --------------------------------------------------------------------------- #
def _gq_rect() -> tuple[int, int, int, int] | None:
    """The GlobalQuake window rectangle (restored first if minimized)."""
    try:
        import ctypes
        from ctypes import wintypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        user32 = ctypes.windll.user32
        hwnd = None

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(h, _l):
            nonlocal hwnd
            n = user32.GetWindowTextLengthW(h)
            b = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, b, n + 1)
            if user32.IsWindowVisible(h) and "GlobalQuake" in b.value:
                hwnd = h
                return False
            return True

        user32.EnumWindows(cb, 0)
        if not hwnd:
            return None
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)
            time.sleep(1.0)
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        return r.left, r.top, r.right, r.bottom
    except Exception:  # noqa: BLE001 - a window that cannot be found is no reason to stop
        return None


def capture_gq_window(path: str) -> bool:
    """Screenshot the GlobalQuake window.

    Backend order, most reliable first:
      1. dxcam (DirectX Desktop Duplication) - sees GPU-composed frames
         (Java/OpenGL, fullscreen), which GDI never does;
      2. win_shot.py (PrintWindow / top-most screen copy) as fallback.
    A screenshot is only accepted when a fresh, non-trivial PNG appeared.

    Off Windows there is no GlobalQuake window: the alert went out already, text-only.
    """
    import subprocess
    if sys.platform != "win32":
        return False
    rect = _gq_rect()
    if rect is None:
        log("no visible GlobalQuake window found")
        return False
    out = Path(path)
    if out.exists():
        out.unlink()
    dx = Path(__file__).resolve().parent / "dx_shot.py"
    try:
        subprocess.run([sys.executable, str(dx), *(str(v) for v in rect), str(out)],
                       capture_output=True, timeout=30, cwd=str(dx.parent))
    except (subprocess.TimeoutExpired, OSError) as e:
        log(f"dxcam capture failed: {type(e).__name__}: {e}")
    if out.exists() and out.stat().st_size > 30_000:
        return True
    shotter = Path(__file__).resolve().parent / "win_shot.py"
    try:
        subprocess.run([sys.executable, str(shotter), "GlobalQuake", str(out)],
                       capture_output=True, timeout=30, cwd=str(shotter.parent))
    except (subprocess.TimeoutExpired, OSError) as e:
        log(f"win_shot capture failed: {type(e).__name__}: {e}")
    if out.exists() and out.stat().st_size > 30_000:
        return True
    log("capture produced no usable frame")
    return False


def post_screenshot(webhook: str, alert: Alert, png: Path) -> None:
    """The window as a second message. It is a picture, not an alert: no mention."""
    payload = {"username": "VREM EEW Monitor", "content": f"GlobalQuake al momento del aviso — {alert.title}",
               "allowed_mentions": {"parse": []}, "attachments": [{"id": 0, "filename": png.name}]}
    body, content_type = multipart(payload, png.name, png.read_bytes())
    req = urllib.request.Request(webhook, data=body, method="POST")
    req.add_header("Content-Type", content_type)
    req.add_header("User-Agent", USER_AGENT)
    try:
        with urllib.request.urlopen(req, timeout=30) as reply:
            log(f"discord screenshot: {reply.status}")
    except urllib.error.HTTPError as exc:
        log(f"discord screenshot FAILED {exc.code}: {exc.read()[:300].decode('utf-8', 'replace')}")
    except (urllib.error.URLError, OSError) as exc:
        log(f"discord screenshot FAILED: {exc}")


def screenshot_after(webhook: str) -> Callable[[Alert], None]:
    """A screenshot of the GlobalQuake window a moment after the alert, on a thread of its
    own: the client's cinema mode needs a beat to swing onto the earthquake, and a stuck
    window must not hold back the next alert."""
    shots = ThreadPoolExecutor(max_workers=1, thread_name_prefix="screenshot")

    def follow(alert: Alert) -> None:
        def work() -> None:
            time.sleep(2.0)
            png = DATA / "gq_screenshot.png"
            if capture_gq_window(str(png)):
                post_screenshot(webhook, alert, png)
        shots.submit(work)
    return follow


# --------------------------------------------------------------------------- #
# the source: the proxy, over GlobalQuake's protocol
# --------------------------------------------------------------------------- #
def _set_keepalive(sock) -> None:
    """Keep-alive probes after a minute idle, every ten seconds, six times: where the system
    allows it, a peer that stopped answering is noticed in about two minutes."""
    import socket
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        return
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 6)):
        option = getattr(socket, name, None)
        if option is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, option, value)
            except OSError:
                pass


class ProxyLink:
    """One connection to the proxy's GlobalQuake port, asked for earthquake data only.

    Reconnects on its own (3 s doubling to 60 s, as vrem-ingest's GlobalQuake source does) and
    beats every ten seconds: the proxy drops a client whose heartbeat is a minute old. A client
    asked for earthquakes alone hears nothing while the planet is quiet, so silence is no test
    of this link; the socket's keep-alive is, and so is a heartbeat that cannot be written.
    """

    def __init__(self, host: str, port: int, on_packet: Callable[[str, dict], None]) -> None:
        self.host, self.port = host, port
        self.on_packet = on_packet
        self.connected = False
        self.detail = ""

    async def run(self) -> None:
        delay = 3.0
        while True:
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the link must outlive any failure
                self.detail = f"{type(exc).__name__}: {exc}"
            self.connected = False
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)

    async def open(self) -> tuple:
        """Connect and shake hands. Returns (reader, writer, out, packets, reply fields):
        `packets` is the decoder the reply came through, kept because the reply and an
        earthquake can arrive in one read, and that earthquake must not be lost with the
        handshake. Raises on any failure, with the socket closed."""
        reader, writer = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), 20)
        try:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                _set_keepalive(sock)
            out = JavaWriter()
            out.start()                    # the ObjectOutputStream header
            writer.write(out.write_packet(wire.HandshakePacket(
                compatVersion=wire.COMPAT_VERSION,
                clientConfig=wire.ServerClientConfig(earthquakeData=True, stationData=False))))
            await writer.drain()
            packets = PacketReader()
            name, fields = await self._read_packet(reader, packets, 20)
            if name == "TerminationPacket":
                raise RuntimeError(f"the proxy terminated the link: {fields.get('cause')}")
            if name != "HandshakeSuccessfulPacket":
                raise RuntimeError(f"unexpected handshake reply: {name}")
            return reader, writer, out, packets, fields
        except BaseException:
            writer.close()
            raise

    def _deliver(self, packets: PacketReader) -> None:
        """Everything decoded so far to the bridge."""
        while True:
            item = packets.pop()
            if item is None:
                return
            name, fields = item
            if name == "TerminationPacket":
                raise RuntimeError(f"the proxy terminated the link: {fields.get('cause')}")
            self.on_packet(name, fields)

    async def _session(self) -> None:
        reader, writer, out, packets, reply = await self.open()
        self.connected = True
        self.detail = ""
        log(f"connected to the proxy {self.host}:{self.port} (instance {reply.get('instanceID')})")
        beating = asyncio.ensure_future(self._beat(writer, out))
        try:
            self._deliver(packets)
            while True:
                # a MB at a time: a packet that is not whole yet is decoded again from its
                # start after every read
                data = await reader.read(1 << 20)
                if not data:
                    raise RuntimeError("the proxy closed the connection")
                packets.push(data)
                self._deliver(packets)
        finally:
            beating.cancel()
            self.connected = False
            writer.close()

    @staticmethod
    async def _beat(writer: asyncio.StreamWriter, out: JavaWriter) -> None:
        while True:
            await asyncio.sleep(10.0)
            writer.write(out.write_packet(wire.HeartbeatPacket()))
            await writer.drain()

    @staticmethod
    async def _read_packet(reader: asyncio.StreamReader, packets: PacketReader, timeout: float):
        """The next complete packet (waits for socket data when needed). The first read usually
        brings only the stream's four-byte header: then there is nothing to decode yet and the
        next read is what is waited for, never another try on the same bytes."""
        while True:
            data = await asyncio.wait_for(reader.read(1 << 20), timeout)
            if not data:
                raise RuntimeError("the proxy closed the connection")
            packets.push(data)
            item = packets.pop()
            if item is not None:
                return item


async def handshake_once(host: str, port: int) -> str:
    """`--check`: connect, shake hands, close. Returns what the proxy answered."""
    link = ProxyLink(host, port, lambda name, fields: None)
    try:
        _reader, writer, _out, _packets, fields = await link.open()
    except Exception as exc:  # noqa: BLE001 - the answer is the check's result
        return f"no answer ({type(exc).__name__}: {exc})"
    writer.close()
    return f"HandshakeSuccessfulPacket (instance {fields.get('instanceID')})"


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
DRY_RUN_WEBHOOK = "https://discord.com/api/webhooks/0/not-configured"


def build_engine(cfg: Config, webhook: str | None, post: bool = True) -> AlertEngine:
    """The engine with its channels. With `post` off (a dry run) the Discord channel is there
    and writes down what it would have sent, webhook or not: a dry run is to see the messages.
    Without a webhook otherwise there is no Discord channel: the rules decide, the log records,
    and whatever the rules asked Discord for is recorded as not delivered."""
    engine = AlertEngine(rules=wire_rules([replace(r) for r in DEFAULT_RULES], cfg), ref_lat=cfg.ref_lat,
                         ref_lon=cfg.ref_lon, ref_label=cfg.ref_label, max_event_age_s=cfg.max_event_age_s,
                         site_factor=cfg.site_factor)
    engine.add_channel(LogChannel())
    if webhook or not post:
        # a GlobalQuake window exists only where the client runs: a PC, never the server
        shots = sys.platform == "win32" and webhook is not None and cfg.screenshots
        engine.add_channel(DiscordChannel(webhook or DRY_RUN_WEBHOOK, post=post,
                                          screenshot=screenshot_after(webhook) if shots else None))
    return engine


async def run(cfg: Config, webhook: str | None, dry_run: bool = False, seconds: float = 0.0) -> int:
    """Watch the proxy until stopped. The engine runs on one worker thread, so alerts go out
    in the order the earthquakes come and a slow Discord never holds back the reading."""
    if webhook is None:
        log("no webhook configured: put the Discord webhook URL in data/discord_webhook.txt "
            "(or $GQPROXY_DISCORD_WEBHOOK); the rules are being logged only")
    engine = build_engine(cfg, webhook, post=not dry_run)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alert")
    loop = asyncio.get_running_loop()
    down_since: float | None = None
    told = False
    # $GQPROXY_ALERTS_TRACE: every packet the proxy sends, written down. To see a link work
    # when no earthquake is around: the catalogues alone send several packets a minute.
    trace = bool(os.environ.get("GQPROXY_ALERTS_TRACE"))

    def handle(name: str, fields: dict) -> None:
        ev = event_from_packet(name, fields)
        if trace:
            log(f"[link] {name}" + (f": M{ev.magnitude:.1f} {ev.source} {ev.region}" if ev is not None else ""))
        if ev is not None:
            asyncio.ensure_future(loop.run_in_executor(worker, engine.on_event, ev))

    link = ProxyLink(cfg.gq_host, cfg.gq_port, handle)
    link_task = asyncio.ensure_future(link.run())
    log(f"watching the proxy {cfg.gq_host}:{cfg.gq_port} for earthquakes"
        + (" (dry run: nothing is posted)" if dry_run else ""))
    log(f"reference point {cfg.ref_label} ({cfg.ref_lat}, {cfg.ref_lon}); rules: "
        + ", ".join(r.name for r in engine.rules))

    async def watch_source() -> None:
        # vrem-ingest tells at once that GlobalQuake stopped; its dashboard shows outages.
        # Here a redeploy of the proxy is a minute of silence several times a day, so Discord
        # is told only when the link has been down for a while.
        nonlocal down_since, told
        while True:
            await asyncio.sleep(5.0)
            now = time.time()
            if link.connected:
                if down_since is not None:
                    log("the link to the proxy is back")
                    engine.reset_feeds()          # a proxy that comes back is low on every source for a while
                down_since, told = None, False
                engine.on_source_state("globalquake", "connected")
                continue
            down_since = down_since if down_since is not None else now
            if not told and now - down_since >= cfg.source_down_after_s:
                told = True
                asyncio.ensure_future(loop.run_in_executor(
                    worker, engine.on_source_state, "globalquake", "error", link.detail or "no link"))
    watcher = asyncio.ensure_future(watch_source())
    # The proxy's own sources, for the feed rules. This is the only thing the bridge asks the
    # proxy's dashboard for: a small answer (about ten KB) every half minute, read on a worker
    # so that the earthquakes keep being read meanwhile.
    sources_url = cfg.sources_url or f"http://{cfg.gq_host}:8720/api/sources"

    async def watch_feeds() -> None:
        failures = 0
        while True:
            await asyncio.sleep(cfg.feed_poll_s)
            if not link.connected:
                continue                   # the proxy is not there: the link's own rule speaks of that
            try:
                feeds = await loop.run_in_executor(None, fetch_sources, sources_url)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                failures += 1
                if failures in (1, 10, 100) or failures % 500 == 0:
                    log(f"[feed] cannot read the proxy's sources ({exc}); {failures} tries")
                continue
            failures = 0
            asyncio.ensure_future(loop.run_in_executor(worker, engine.on_feeds, feeds))

    feeds_task = asyncio.ensure_future(watch_feeds())
    try:
        if seconds:
            await asyncio.sleep(seconds)
        else:
            await asyncio.Event().wait()
    finally:
        feeds_task.cancel()
        watcher.cancel()
        link_task.cancel()
        worker.shutdown(wait=False)
    return 0


def fetch_sources(url: str) -> list:
    """`/api/sources` of the proxy: its sources with the stations each one has assigned and live."""
    with urllib.request.urlopen(url, timeout=10) as reply:
        answer = json.load(reply)
    return list(answer.get("sources") or [])


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def print_rules(rules: list[Rule]) -> None:
    print(f"{'rule':18} {'severity':9} {'cooldown':9} {'channels':16} fires when")
    for rule in rules:
        print(f"{rule.name:18} {rule.severity:9} {rule.cooldown_s:>7.0f}s  {','.join(rule.channels):16} "
              f"{rule.describe()}{'' if rule.enabled else '  (disabled)'}")


def check(cfg: Config, webhook: str | None) -> int:
    """The webhook is configured and the proxy answers the handshake. Exit 1: no webhook;
    exit 2: no proxy."""
    print(f"reference point {cfg.ref_label} ({cfg.ref_lat}, {cfg.ref_lon}); "
          f"proxy {cfg.gq_host}:{cfg.gq_port}")
    print(f"webhook: {'configured' if webhook else 'MISSING'}")
    print_rules(wire_rules([replace(r) for r in DEFAULT_RULES], cfg))
    if webhook is None:
        print("check FAILED: put the Discord webhook URL in data/discord_webhook.txt "
              "(or $GQPROXY_DISCORD_WEBHOOK)")
        return 1
    answer = asyncio.run(handshake_once(cfg.gq_host, cfg.gq_port))
    if not answer.startswith("HandshakeSuccessfulPacket"):
        print(f"check FAILED: the proxy at {cfg.gq_host}:{cfg.gq_port} does not answer the handshake: {answer}")
        return 2
    print(f"proxy {cfg.gq_host}:{cfg.gq_port} answers the handshake: {answer}")
    return 0


def synthetic_event(cfg: Config, rule: Rule) -> Event | None:
    """An earthquake that meets `rule`: the test is for the channels, not for the thresholds
    (those have their own tests). vrem-ingest's own self-test event, a M6.0 one degree north
    of the reference point, is MMI IV there and so never reached its `damaging-nearby`; here the
    event is as close as the rule allows and as big as it asks. None when the rule needs a
    reference point and there is none: the engine would be right to stay silent."""
    if rule.kind != "event":
        return None
    if rule.max_distance_km is not None or rule.min_mmi is not None:
        if cfg.ref_lat is None or cfg.ref_lon is None:
            return None
    km = 27.0 if rule.max_distance_km is None or rule.max_distance_km >= 54.0 else rule.max_distance_km / 2.0
    magnitude = max(6.0, rule.min_magnitude or 0.0)
    while rule.min_mmi is not None and magnitude < 8.5 \
            and estimate_mmi(magnitude, 10.0, km, cfg.site_factor) < rule.min_mmi:
        magnitude += 0.5
    return Event(source="globalquake", source_id=f"selftest-{int(time.time())}", magnitude=round(magnitude, 1),
                 lat=(cfg.ref_lat if cfg.ref_lat is not None else 10.48) + km / 111.0,
                 lon=cfg.ref_lon if cfg.ref_lon is not None else -66.88,
                 depth_km=10.0, region="ALERT SELF-TEST", origin_ms=int(time.time() * 1000),
                 station_count=max(12, rule.min_station_count or 0))


def test_alert(cfg: Config, webhook: str | None, rule_name: str) -> int:
    """Fire one rule now, through the real channels, on a synthetic event. Exit 0: every
    channel took it; 1: no such rule, or it cannot be shown (a rule that needs a reference
    point without one); 2: a channel failed."""
    engine = build_engine(cfg, webhook)
    rule = next((r for r in engine.rules if r.name == rule_name), None)
    if rule is None:
        print(f"no rule named {rule_name!r}; the rules are: {', '.join(r.name for r in engine.rules)}")
        return 1
    engine.rules = [rule]
    print(f"firing rule {rule.name!r} ({rule.describe()})")
    print(f"channels: {rule.channels}  configured: {engine.available_channels()}")
    if rule.kind == "source":
        fired = engine.on_source_state(rule.source, "error", "ALERT SELF-TEST", synthetic=True)
    elif rule.kind == "feed":
        # a source that delivered 2,807 stations and, ten minutes later, to four of them
        base = time.time()
        engine.on_feeds([{"name": "ALERT SELF-TEST", "status": "running", "detail": "", "assigned": 2807, "live": 2807}],
                        now=base - 700)
        engine.on_feeds([{"name": "ALERT SELF-TEST", "status": "reconnecting", "detail": "connection lost",
                          "assigned": 2807, "live": 4}], now=base - 400)
        fired = engine.on_feeds([{"name": "ALERT SELF-TEST", "status": "reconnecting", "detail": "connection lost",
                                  "assigned": 2807, "live": 4}], now=base, synthetic=True)
    else:
        ev = synthetic_event(cfg, rule)
        if ev is None:
            print("the rule needs a reference point (ref_lat, ref_lon) and none is configured: it would be wrong to fire it")
            return 1
        fired = engine.on_event(ev, synthetic=True)
    if not fired:
        print("the rule did not fire on the synthetic event")
        return 1
    delivered = fired[0].delivered
    ok = [name for name, good in delivered.items() if good]
    bad = [name for name, good in delivered.items() if not good]
    print(f"delivered: {ok or 'none'}")
    print(f"failed: {bad or 'none'}")
    return 2 if bad else 0


def show_status(limit: int = 10) -> int:
    """The last alerts from the JSONL log (the running bridge's own memory is not reachable)."""
    if not JSONL_LOG.exists():
        print(f"no alerts logged yet ({JSONL_LOG})")
        return 0
    lines = JSONL_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    for line in reversed(lines):
        try:
            alert = json.loads(line)
        except ValueError:
            continue
        when = time.strftime("%m-%d %H:%M:%S", time.localtime(alert.get("t", 0)))
        print(f"{when}  {alert.get('severity', '?'):8} {alert.get('rule', '?'):18} {alert.get('title', '')}"
              + ("  [TEST]" if alert.get("synthetic") else "")
              + f"  delivered: {alert.get('delivered')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="discord_alerts.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", help="config file (default: $GQPROXY_ALERTS_CONFIG, then data/discord_alerts.json)")
    parser.add_argument("--gq", metavar="HOST:PORT", help="the proxy's GlobalQuake port (default: from the environment, else 127.0.0.1:38000)")
    parser.add_argument("--check", action="store_true", help="proxy and webhook reachable, then exit")
    parser.add_argument("--rules", action="store_true", help="print the rule table, then exit")
    parser.add_argument("--test-alert", metavar="RULE", help="fire one rule now on a synthetic event, real channels")
    parser.add_argument("--status", action="store_true", help="the last alerts from the log")
    parser.add_argument("--dry-run", action="store_true", help="decide and log, post nothing")
    parser.add_argument("--seconds", type=float, default=0.0, help="run this long, then exit (0: until stopped)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.gq:
        host, _, port = args.gq.rpartition(":")
        cfg.gq_host, cfg.gq_port = host or args.gq, int(port) if port else 38000
    webhook = read_webhook()
    if args.check:
        return check(cfg, webhook)
    if args.rules:
        print_rules(wire_rules([replace(r) for r in DEFAULT_RULES], cfg))
        return 0
    if args.test_alert:
        return test_alert(cfg, webhook, args.test_alert)
    if args.status:
        return show_status()
    return asyncio.run(run(cfg, webhook, dry_run=args.dry_run, seconds=args.seconds))


if __name__ == "__main__":
    sys.exit(main())
