"""Stations of the detection engine and GlobalQuake's "nearby stations" relation."""
from __future__ import annotations

import numpy as np

from .geo import calculate_angle, great_circle_distance as gcd
from .detector import EVENT

RAYS, STATIONS_PER_RAY, MAX_NEARBY_DIST = 9, 3, 4000.0     # GlobalStationManager


class Station:
    """One analysed channel (GlobalQuake's AbstractStation). Coordinates in degrees, elevation in metres."""
    __slots__ = ("sid", "net", "sta", "cha", "loc", "lat", "lon", "alt", "sensitivity", "input", "bank", "row",
                 "rows", "nearby", "disabled", "source", "index")

    def __init__(self, sid: int, net: str, sta: str, cha: str, loc: str, lat: float, lon: float, alt: float,
                 sensitivity: float, input_type: str, source: str = ""):
        self.sid = sid
        self.net, self.sta, self.cha, self.loc = net.upper(), sta.upper(), cha.upper(), loc
        self.lat, self.lon, self.alt = float(lat), float(lon), float(alt or 0.0)
        self.sensitivity = float(sensitivity or -1)
        self.input = input_type or "UNKNOWN"
        self.bank = None                 # StationBank analysing it
        self.row = -1                    # its row in that bank
        self.rows: dict[float, int] = {} # its row in every bank whose rate it ever had
        self.nearby: list[tuple["Station", float, float]] = []      # (station, dist km, bearing)
        self.disabled = False
        self.source = source
        self.index = -1                 # wire index given to clients

    @property
    def identifier(self) -> str:
        return f"{self.net} {self.sta} {self.cha} {self.loc}"

    @property
    def key(self) -> str:
        return f"{self.net}.{self.sta}.{self.loc}.{self.cha}"

    @property
    def events(self) -> list:
        return self.bank.events[self.row] if self.bank is not None and self.row >= 0 else []

    @property
    def latest_event(self):
        return self.bank.latest_event[self.row] if self.bank is not None and self.row >= 0 else None

    @property
    def in_event_mode(self) -> bool:
        """GlobalStation.isInEventMode: the newest event is valid and still running."""
        return (self.bank is not None and self.row >= 0
                and bool(self.bank.status[self.row] == EVENT and self.bank.ev_valid[self.row]
                         and self.bank.ev_end[self.row] == 0))

    @property
    def max_ratio_60s(self) -> float:
        if self.bank is None or self.row < 0:
            return 0.0
        ln = int(self.bank.hist_len[self.row])
        return float(self.bank.hist[self.row, :ln].max()) if ln else 0.0

    def delay_ms(self, now_ms: int) -> int:
        """GlobalStation.getDelayMS: age of the newest record, or -1 without data."""
        if self.bank is None or self.row < 0:
            return -1
        last = int(self.bank.last_record[self.row])
        return -1 if last == 0 else now_ms - last

    def has_data(self, now_ms: int) -> bool:
        if self.bank is None or self.row < 0:
            return False
        last = int(self.bank.last_record[self.row])
        return last != 0 and now_ms - last < 5 * 60_000

    def has_displayable_data(self, now_ms: int) -> bool:
        """GlobalStation.hasDisplayableData: recent data and at least 3 records since INIT."""
        return (self.has_data(now_ms) and self.bank is not None and self.row >= 0
                and int(self.bank.num_records[self.row]) >= 3)

    def state_at(self, time_ms: int) -> bool | None:
        return self.bank.state_at(self.row, time_ms) if self.bank is not None and self.row >= 0 else None

    def event_at(self, time_ms: int, tolerance: int):
        return self.bank.event_at(self.row, time_ms, tolerance) if self.bank is not None and self.row >= 0 else None

    @property
    def latest_log_time(self) -> int:
        return int(self.bank.latest_log[self.row]) if self.bank is not None and self.row >= 0 else 0

    def sensitivity_valid(self) -> bool:
        return self.input != "UNKNOWN" and self.sensitivity > 0

    def __repr__(self):
        return f"Station({self.identifier}, {self.lat:.3f},{self.lon:.3f})"


def compute_nearby(stations: list[Station]) -> None:
    """GlobalStationManager.createListOfClosestStations for every station, all at once (tests, start-up).
    The engine loop uses :func:`fill_nearby` station by station, a slice per tick."""
    lat = np.array([s.lat for s in stations])
    lon = np.array([s.lon for s in stations])
    for i in range(len(stations)):
        fill_nearby(stations, lat, lon, i)


def fill_nearby(stations: list[Station], lat, lon, i: int) -> None:
    """GlobalStationManager.createListOfClosestStations for station ``i``: up to 3 nearest stations in
    each of 9 direction sectors (within 4000 km, only one beyond 1000 km per sector).

    Each candidate belongs to the three neighbouring sectors of its direction. Within a sector the
    candidates are taken in order of distance: ones new to the result count towards the three, and
    the walk stops at the first candidate beyond 1000 km whether or not it was new. That is why
    only the candidates within 1000 km are walked here and, when none of them filled the sector,
    the single nearest one beyond: the result is the same as walking every candidate out to
    4000 km, for a fraction of the work when thousands of stations lie within that radius."""
    st = stations[i]
    dist = gcd(st.lat, st.lon, lat, lon)
    cand = dist <= MAX_NEARBY_DIST
    cand[i] = False
    index = np.nonzero(cand)[0]
    if index.size == 0:
        st.nearby = []
        return
    order = np.argsort(dist[index], kind="stable")        # nearest first
    index = index[order]
    d = dist[index]
    ang = calculate_angle(st.lat, st.lon, lat[index], lon[index])
    ray = ((ang / 360.0) * (RAYS - 1.0)).astype(np.int64) % RAYS
    close = int(np.searchsorted(d, 1000.0, side="right"))      # d[:close] are the ones within 1000 km
    chosen: list = []
    seen: set[int] = set()
    for q in range(RAYS):
        member = (ray == q) | (ray == (q + 1) % RAYS) | (ray == (q - 1) % RAYS)
        count = 0
        for k in np.nonzero(member[:close])[0].tolist():       # already in order of distance
            j = int(index[k])
            if j not in seen:
                seen.add(j)
                chosen.append((stations[j], float(d[k]), float(ang[k])))
                count += 1
            if count >= STATIONS_PER_RAY:
                break
        else:
            beyond = np.nonzero(member & (d > 1000.0))[0]
            if beyond.size:                                    # the first candidate beyond 1000 km, then stop
                k = int(beyond[0])
                j = int(index[k])
                if j not in seen:
                    seen.add(j)
                    chosen.append((stations[j], float(d[k]), float(ang[k])))
    st.nearby = chosen
