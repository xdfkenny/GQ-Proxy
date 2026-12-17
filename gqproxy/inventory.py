"""Station metadata: which channels exist, where, with what sensor — and which of them to analyse.

GlobalQuake builds a station database from an FDSN station web service (level=channel, vertical
channels only) and then asks every SeedLink server (INFO STREAMS) which of those channels are
live. The same is done here:

  * supported channels are vertical (third character Z), with band code E, S, H, B, C or A and
    instrument code H, L, G, M, N or C — GlobalQuake's SUPPORTED_BANDS / SUPPORTED_INSTRUMENTS;
  * a stream is live when its last record is recent (GlobalQuake allows 24 h; here 30 min);
  * a stream whose location code is unknown still counts if the station has that channel at
    another location (its metadata is reused), as GlobalQuake does;
  * of the live channels of a station, the one with the lowest sample rate is analysed.

Metadata is cached in stations/inventory.json and refreshed from the configured FDSN services
(EarthScope/IRIS first, then others for the networks IRIS does not hold, such as RaspberryShake's
AM or GeoNet's NZ).
"""
from __future__ import annotations

import asyncio
import fnmatch
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

FEDCATALOG = "https://service.iris.edu/irisws/fedcatalog/1/query"     # station coordinates of last resort
SUPPORTED_BANDS = "ESHBCA"
SUPPORTED_INSTRUMENTS = "HLGMNC"
LIVE_WINDOW_MS = 30 * 60_000              # a stream whose last record is older than this is not taken
USER_AGENT = "GQ-Proxy/1.0 (personal GlobalQuake replacement)"
HTTP_TIMEOUT = 180
EXTRA_CERTS = Path(__file__).resolve().parent / "extra_certs.pem"   # intermediates a service forgets to send


def _context() -> ssl.SSLContext:
    """The default TLS verification, plus the intermediates of extra_certs.pem: a service that
    sends the wrong one along with its certificate (ayiti.unice.fr does) cannot be verified
    otherwise, on Linux at least. Each of them chains up to a root the system already trusts."""
    context = ssl.create_default_context()
    if EXTRA_CERTS.exists():
        try:
            context.load_verify_locations(cafile=str(EXTRA_CERTS))
        except (OSError, ssl.SSLError):
            pass
    return context
FAIL_RETRY_MS = 3600_000                    # a service that failed for a network is asked again after an hour
COMPLETE_CONCURRENCY = 4                   # networks asked in parallel for a second opinion

# GlobalQuake's unit table (lower case): input type, and the factor that brings the sensitivity to metres
UNITS = {
    "m": ("DISPLACEMENT", 1.0), "nm": ("DISPLACEMENT", 1e9), "mm": ("DISPLACEMENT", 1e3),
    "m/s": ("VELOCITY", 1.0), "nm/s": ("VELOCITY", 1e9), "mm/s": ("VELOCITY", 1e3),
    "m/s**2": ("ACCELERATION", 1.0), "1m/s**2": ("ACCELERATION", 1.0),
    "nm/s**2": ("ACCELERATION", 1e9), "mm/s**2": ("ACCELERATION", 1e3),
}


def is_supported(code: str) -> bool:
    return len(code) == 3 and code[2] == "Z" and code[0] in SUPPORTED_BANDS and code[1] in SUPPORTED_INSTRUMENTS


@dataclass
class Channel:
    net: str
    sta: str
    loc: str
    cha: str
    lat: float
    lon: float
    alt: float
    sample_rate: float = -1.0            # Hz, from the metadata (-1 unknown)
    sensitivity: float = -1.0            # counts per input unit (-1 unknown)
    input_type: str = "UNKNOWN"          # VELOCITY / ACCELERATION / DISPLACEMENT / UNKNOWN
    sensor: str = ""

    @property
    def key(self) -> tuple:
        return (self.net, self.sta, self.loc, self.cha)

    def row(self) -> list:
        return [self.net, self.sta, self.loc, self.cha, self.lat, self.lon, self.alt, self.sample_rate,
                self.sensitivity, self.input_type, self.sensor]


@dataclass
class Stream:
    """One channel a data source is serving."""
    net: str
    sta: str
    loc: str
    cha: str
    end_ms: int = 0                      # time of its last record (0 when unknown)
    source: str = ""

    @property
    def key(self) -> tuple:
        return (self.net, self.sta, self.loc, self.cha)


_STAMP = re.compile(r"(\d{4})([-/])(\d{1,2})([-/])(\d{1,2})([T ])(\d{1,2}):(\d{1,2}):(\d{1,2})(?:\.(\d{1,6}))?")
# what any of the five strptime() formats below could match at most (they allow the fields of this
# shape and nothing around it): anything else is 0 without asking them
_SHAPE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:\s+|T)\d{1,2}:\d{1,2}:\d{1,2}(?:\.\d{1,6})?")


def parse_time_ms(text: str) -> int:
    """Epoch ms of a "YYYY/MM/DD HH:MM:SS[.fff]" (or dashed) UTC stamp; 0 when it cannot be read.

    The same answers the five strptime() formats below give, decided quickly. Every stream line
    of every server goes through here at each discovery, and strptime() asks the locale for its
    configuration on every call: more than a second of event loop for the 44,561 lines of IRIS,
    whose "2026-12-10T04:33:09.850000Z" none of the formats reads, with no socket read meanwhile.
    """
    text = (text or "").strip()
    match = _STAMP.fullmatch(text)
    if match is None:
        return _parse_time_ms_strptime(text) if _SHAPE.fullmatch(text) else 0
    year, first, month, second, day, middle, hour, minute, second_of_day, fraction = match.groups()
    if first != second or (middle == "T" and (first == "/" or fraction)):
        return _parse_time_ms_strptime(text)      # a mix the formats do not hold: strptime() says no
    try:
        moment = datetime(int(year), int(month), int(day), int(hour), int(minute), int(second_of_day))
    except ValueError:
        return 0
    return (int(moment.replace(tzinfo=timezone.utc).timestamp()) * 1000
            + int((fraction or "0").ljust(6, "0")) // 1000)


def _parse_time_ms_strptime(text: str) -> int:
    text = (text or "").strip()
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S"):
        try:
            return int(datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp() * 1000)
        except ValueError:
            continue
    return 0


def parse_info_streams(xml_text: str) -> list[Stream]:
    """INFO STREAMS of a SeedLink server as streams (its XML carries no sample rates)."""
    out = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for station in root.iter("station"):
        net = (station.get("network") or "").strip().upper()
        sta = (station.get("name") or "").strip().upper()
        for node in station.iter("stream"):
            cha = (node.get("seedname") or "").strip().upper()
            if not sta or not cha:
                continue
            loc = (node.get("location") or "").strip()
            if loc == "--":
                loc = ""
            out.append(Stream(net, sta, loc, cha, parse_time_ms(node.get("end_time") or "")))
    return out


def parse_station_text(text: str, url: str) -> list[Channel]:
    """Channels from an FDSN station service answer in text format."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith("#"):
        return []
    columns = [name.strip().lower() for name in lines[0][1:].split("|")]
    if "network" not in columns or "channel" not in columns:
        return []
    out = []
    now = time.time()
    for line in lines[1:]:
        parts = line.split("|")
        if len(parts) < len(columns):
            parts += [""] * (len(columns) - len(parts))
        row = dict(zip(columns, (part.strip() for part in parts)))
        start = parse_time_ms(row.get("starttime", ""))
        end = parse_time_ms(row.get("endtime", ""))
        if start > now * 1000 + 86400_000 or (end and end < now * 1000):
            continue                         # not open today
        units = row.get("scaleunits", "").lower()
        input_type, factor = UNITS.get(units, ("UNKNOWN", 1.0))
        try:
            sensitivity = float(row.get("scale") or "nan") * factor
            if sensitivity != sensitivity or sensitivity <= 0:
                sensitivity = -1.0
        except ValueError:
            sensitivity = -1.0
        try:
            rate = float(row.get("samplerate") or "nan")
            if rate != rate or rate <= 0:
                rate = -1.0
        except ValueError:
            rate = -1.0
        try:
            out.append(Channel(row["network"].upper(), row["station"].upper(), row.get("location", ""),
                               row["channel"].upper(), float(row["latitude"]), float(row["longitude"]),
                               float(row.get("elevation") or 0.0), rate, sensitivity, input_type,
                               row.get("sensordescription", "")))
        except (KeyError, ValueError):
            continue
    return out


class Inventory:
    """Everything known about stations, with a JSON cache and FDSN downloads for what is missing."""

    def __init__(self, path: Path, sources: list[dict], refresh_hours: float = 24.0):
        self.path = Path(path)
        self.sources = sources
        self.refresh_ms = refresh_hours * 3_600_000
        self.channels: dict[tuple, Channel] = {}
        self.by_station: dict[tuple, list[Channel]] = defaultdict(list)
        self.fetched: dict[str, int] = {}             # network -> when its metadata was downloaded
        self.origin: dict[str, str] = {}              # network -> the service that knows most of it
        self.biggest: dict[str, int] = {}             # network -> how many channels that service gave
        self.tried: dict[str, dict[str, int]] = {}    # network -> {service: when it was last asked}
        self.placed: dict[str, int] = {}              # network -> when the federated catalogue was asked to place it
        self.locks: dict[str, asyncio.Lock] = {}
        self.log: list[str] = []

    # ---------------------------------------------------------------- cache
    def load(self) -> int:
        if not self.path.exists():
            return 0
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.fetched = {k: int(v) for k, v in data.get("fetched", {}).items()}
            self.origin = {k: str(v) for k, v in data.get("origin", {}).items()}
            self.biggest = {k: int(v) for k, v in data.get("biggest", {}).items()}
            self.placed = {k: int(v) for k, v in data.get("placed", {}).items()}
            self.tried = {net: {url: int(when) for url, when in asked.items()}
                          for net, asked in data.get("tried", {}).items()}
            for row in data.get("channels", []):
                self.add(Channel(*row))
        except (ValueError, TypeError, OSError) as e:
            self.log.append(f"inventory cache unreadable ({e}); rebuilding")
            self.channels.clear()
            self.by_station.clear()
            self.fetched = {}
            self.origin = {}
            self.biggest = {}
            self.tried = {}
            self.placed = {}
            return 0
        return len(self.channels)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fetched": self.fetched,
                "origin": self.origin, "biggest": self.biggest, "placed": self.placed, "tried": self.tried,
                "channels": [channel.row() for channel in self.channels.values()]}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        temporary.replace(self.path)

    def add(self, channel: Channel) -> Channel:
        known = self.channels.get(channel.key)
        if known is None:
            self.channels[channel.key] = channel
            self.by_station[(channel.net, channel.sta)].append(channel)
            return channel
        # a second source: fill in what the first one lacked
        if known.sensitivity < 0 < channel.sensitivity:
            known.sensitivity, known.input_type = channel.sensitivity, channel.input_type
        if known.sample_rate < 0 < channel.sample_rate:
            known.sample_rate = channel.sample_rate
        if not known.sensor:
            known.sensor = channel.sensor
        if not known.lat and not known.lon and (channel.lat or channel.lon):
            known.lat, known.lon, known.alt = channel.lat, channel.lon, channel.alt
        return known

    # ------------------------------------------------------------- downloads
    def missing(self, networks) -> list[str]:
        now = time.time() * 1000
        return sorted({net.upper() for net in networks if net and now - self.fetched.get(net.upper(), 0) > self.refresh_ms})

    async def ensure(self, networks) -> int:
        """Download the metadata of every network that is not cached; returns the number of channels added."""
        added = 0
        for net in self.missing(networks):
            lock = self.locks.setdefault(net, asyncio.Lock())
            async with lock:
                if net not in self.missing([net]):
                    continue
                added += await self.fetch_network(net)
        return added

    def _sources_for(self, net: str) -> list[str]:
        """The services to ask for a network: the one that knows most of it, then those declared
        for this network, then the general ones."""
        urls = [s["url"] for s in self.sources if not s.get("networks") or net in s["networks"]]
        specific = [s["url"] for s in self.sources if s.get("networks") and net in s["networks"]]
        known = [self.origin[net]] if self.origin.get(net) in urls else []
        return list(dict.fromkeys(known + specific + urls))

    async def fetch_network(self, net: str) -> int:
        self.tried[net] = {}                                # a new round: every service may be asked again
        for url in self._sources_for(net):
            added = await self._ask(net, url)
            if added:
                self.log.append(f"inventory: {net}: {added} vertical channels from {url}")
                return added
        self.fetched[net] = int(time.time() * 1000)          # do not hammer the services for a dead network
        return await self._places(net)

    async def complete(self, streams) -> int:
        """Ask the other services about the live ``streams`` that still have no metadata.

        A network is downloaded from the first service that answers, and that service often
        knows only part of it: IRIS has one station of the German GR (BGR has 97) and four of
        the Greek HL (NOA has 140). The rest of such networks kept arriving live on the servers
        with nothing to match, for good. Here every network with unmatched stations gets one
        more service per call, and when they are all spent its stations are placed from the
        federated catalogue, which at least knows where they are. Returns the channels added."""
        now = time.time() * 1000
        left: dict[str, list] = {}
        for stream in streams:
            if self.match(stream) is None:
                left.setdefault(stream.net.upper(), []).append(stream)
        if not left:
            return 0
        limit = asyncio.Semaphore(COMPLETE_CONCURRENCY)

        async def one(net: str) -> int:
            async with limit:
                async with self.locks.setdefault(net, asyncio.Lock()):
                    if all(self.match(stream) is not None for stream in left[net]):
                        return 0                         # filled in by another call meanwhile
                    return await self._second_opinion(net, now)

        return sum(await asyncio.gather(*(one(net) for net in sorted(left))))

    async def _second_opinion(self, net: str, now: float) -> int:
        urls = self._sources_for(net)
        if self.origin.get(net) in urls and len(urls) > 1:
            urls.append(urls.pop(urls.index(self.origin[net])))   # the service that answered first goes last
        for url in urls:
            if now - self.tried.get(net, {}).get(url, 0) <= self.refresh_ms:
                continue                                  # asked within the day already
            added = await self._ask(net, url)
            if added:
                self.log.append(f"inventory: {net}: {added} more channels from {url}")
                return added
        if now - self.placed.get(net, 0) <= self.refresh_ms:
            return 0
        self.log.append(f"inventory: {net}: no service has these stations; placing them from the federated catalogue")
        return await self._places(net)

    async def _ask(self, net: str, url: str) -> int:
        """One query to one service; remembers when it was asked and which service knows most."""
        asked = self.tried.setdefault(net, {})
        asked[url] = int(time.time() * 1000)
        try:
            rows = await asyncio.get_running_loop().run_in_executor(None, self._download, url, [net])
        except Exception as e:                               # noqa: BLE001  (any failure: try the next service)
            asked[url] -= self.refresh_ms - FAIL_RETRY_MS     # ...and asked again in an hour, not in a day
            self.log.append(f"inventory: {net} from {url}: {type(e).__name__}: {e}")
            return 0
        if not rows:
            return 0
        before = len(self.channels)
        for channel in rows:
            self.add(channel)
        self.fetched[net] = int(time.time() * 1000)
        if len(rows) >= self.biggest.get(net, 0):
            self.biggest[net], self.origin[net] = len(rows), url
        return len(self.channels) - before

    async def _places(self, net: str) -> int:
        """Last resort: station coordinates from the IRIS federated catalogue (no sample rate or
        sensitivity is known then, so magnitudes come from the signal ratio)."""
        self.placed[net] = int(time.time() * 1000)
        try:
            places = await asyncio.get_running_loop().run_in_executor(None, self._download_places, net)
        except Exception as e:                               # noqa: BLE001
            self.log.append(f"inventory: no metadata found for network {net} ({type(e).__name__})")
            return 0
        before = len(self.channels)
        for channel in places:
            if (channel.net, channel.sta) not in self.by_station:
                self.add(channel)                         # only what nobody described yet
        if places:
            self.log.append(f"inventory: {net}: only the coordinates of {len(places)} stations are known")
        else:
            self.log.append(f"inventory: no metadata found for network {net}")
        return len(self.channels) - before

    @staticmethod
    def _download_places(net: str) -> list[Channel]:
        query = {"net": net, "cha": "??Z", "level": "station", "format": "text"}
        request = urllib.request.Request(FEDCATALOG + "?" + urllib.parse.urlencode(query),
                                         headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT, context=_context()) as response:
            text = response.read().decode("utf-8", "replace")
        out = []
        now = time.time() * 1000
        for line in text.splitlines():
            parts = [part.strip() for part in line.split("|")]
            if len(parts) < 8 or line.startswith("#"):
                continue
            end = parse_time_ms(parts[7])
            if end and end < now:
                continue
            try:
                out.append(Channel(parts[0].upper(), parts[1].upper(), "", "", float(parts[2]), float(parts[3]),
                                   float(parts[4]), -1.0, -1.0, "UNKNOWN", parts[5]))
            except ValueError:
                continue
        return out

    def _download(self, url: str, networks: list[str]) -> list[Channel]:
        """One FDSN station query; networks are split when the service refuses too much data."""
        query = {"net": ",".join(networks), "level": "channel", "channel": "??Z", "format": "text", "endafter":
                 datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")}
        text = self._get(url, query)
        if text is None:                                     # the service does not know `endafter`
            del query["endafter"]
            text = self._get(url, query)
            if text is None:
                raise RuntimeError(f"{url} refuses the station query")
        if text.lstrip().startswith("#") or not text.strip():
            return parse_station_text(text, url)
        if len(networks) > 1:
            middle = len(networks) // 2
            return self._download(url, networks[:middle]) + self._download(url, networks[middle:])
        raise RuntimeError(f"{url}: {text.strip()[:120]}")

    @staticmethod
    def _get(url: str, query: dict) -> str | None:
        """GET <url>query?...; the text body, "" for an empty (204) answer, None for HTTP 400."""
        base = url if url.endswith("/") else url + "/"
        target = base + "query?" + urllib.parse.urlencode(query)
        request = urllib.request.Request(target, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT, context=_context()) as response:
                return response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):              # 204: no data; 404: the network is unknown to this service
                return ""
            if e.code == 400:
                return None
            body = e.read().decode("utf-8", "replace") if e.fp else ""
            raise RuntimeError(f"HTTP {e.code}: {body.strip()[:200]}")

    # -------------------------------------------------------------- selection
    def select(self, streams: list[Stream], preferred: dict | None = None):
        """The channel to analyse for each station among the live streams of every source.

        ``preferred`` maps (net, sta) to (loc, cha): a channel already used elsewhere (the native
        server's list) wins over the lowest-sample-rate rule when it is live here too.
        Returns ({key: Channel}, {key: [Stream, ...]}, {reason: count}); the streams are those of
        every source serving the chosen channel, so the ingest layer can pick one of them.
        """
        now = time.time() * 1000
        best: dict[tuple, tuple] = {}
        skipped: dict[str, int] = defaultdict(int)
        for stream in streams:
            if not is_supported(stream.cha):
                skipped["unsupported channel"] += 1
                continue
            if stream.end_ms and now - stream.end_ms > LIVE_WINDOW_MS:
                skipped["not live"] += 1
                continue
            channel = self.match(stream)
            if channel is None:
                skipped["no metadata"] += 1
                continue
            station = (stream.net, stream.sta)
            want = (preferred or {}).get(station)
            wanted = want is not None and (stream.loc, stream.cha) == want
            # lowest sample rate, as GlobalQuake; then the usual location codes first
            rank = (0 if wanted else 1, channel.sample_rate if channel.sample_rate > 0 else 1e9,
                    stream.loc != "00", stream.loc != "")
            if station not in best or rank < best[station][0]:
                best[station] = (rank, channel, stream)
        chosen, serving = {}, defaultdict(list)
        for station, (_rank, channel, stream) in sorted(best.items()):
            chosen[channel.key] = channel
            serving[channel.key].append(stream)
        for stream in streams:                    # another source serving exactly the chosen channel
            if stream.key in chosen and not any(s is stream for s in serving[stream.key]):
                serving[stream.key].append(stream)
        return chosen, dict(serving), dict(skipped)

    def match(self, stream: Stream) -> Channel | None:
        """The metadata of a stream: the exact channel, else the same channel at another location
        (its metadata is reused for the stream's location code, as GlobalQuake does), else — when the
        server only reports a channel pattern such as "EH" — the station's channel that fits it, and
        as a last resort the station's coordinates alone."""
        channel = self.channels.get(stream.key)
        if channel is not None:
            return channel
        station = self.by_station.get((stream.net, stream.sta), [])
        same = [c for c in station if c.cha == stream.cha]
        if not same and any(wild in stream.cha for wild in "?*"):
            pattern = stream.cha.ljust(3, "?")
            same = [c for c in station if fnmatch.fnmatchcase(c.cha, pattern)]
        if not same:
            # no such channel: the station's coordinates alone. They are the same for all its
            # channels, so any entry of it will do (a coordinate-only one from the federated
            # catalogue, or the description of a channel it had at another time); nothing is
            # known then of the sample rate or the sensitivity, and magnitudes come from the ratio
            place = next((c for c in station if not c.cha), None) or (station[0] if station else None)
            if place is None:
                return None
            return Channel(stream.net, stream.sta, stream.loc, stream.cha, place.lat, place.lon, place.alt,
                           -1.0, -1.0, "UNKNOWN", place.sensor)
        other = sorted(same, key=lambda c: c.loc)[0]
        return Channel(stream.net, stream.sta, stream.loc, other.cha, other.lat, other.lon, other.alt,
                       other.sample_rate, other.sensitivity, other.input_type, other.sensor)


def describe(channel: Channel) -> str:
    return f"{channel.net}.{channel.sta}.{channel.loc or '--'}.{channel.cha}"
