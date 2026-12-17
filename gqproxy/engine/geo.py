"""Geography and region naming, ported from GlobalQuake's GeoUtils and Regions.

Everything GlobalQuake computes about distance, direction, PGA and the
human-readable region of an earthquake goes through these functions; the
constants and formulas are kept identical so magnitudes and region names match.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EARTH_RADIUS = 6379.0            # km (GlobalQuake's value, not the mean Earth radius)
EARTH_CIRCUMFERENCE = 40082.0    # km
UNKNOWN_REGION = "Unknown Region"
GRID_STEP = 2.0                  # degrees a side: the cells of the nearest-vertex search (_VertexGrid)

# GlobalQuake: Regions.fetchName tries these GeoJSON properties, in order
NAME_KEYS = ("name_long", "name", "NAME_2", "NAME_1", "NAME", "name_l")


# ------------------------------------------------------------------ distances

def great_circle_distance(lat1, lon1, lat2, lon2):
    """Haversine great-circle distance in km (vectorized)."""
    p1, l1, p2, l2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return EARTH_RADIUS * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


gcd = great_circle_distance


def calculate_angle(lat1, lon1, lat2, lon2):
    """Initial bearing in degrees, 0..360 (vectorized)."""
    p1, l1, p2, l2 = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    dl = l2 - l1
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0      # same expression as Java


def geological_distance(lat1, lon1, alt1, lat2, lon2, alt2):
    """Straight-line (chord) distance in km between two points given an altitude
    relative to the surface (negative below it). Vectorized."""
    r1 = np.asarray(alt1) + EARTH_RADIUS
    r2 = np.asarray(alt2) + EARTH_RADIUS
    p1, l1 = np.radians(lat1), np.radians(lon1)
    p2, l2 = np.radians(lat2), np.radians(lon2)
    x1 = np.sin(l1) * r1 * np.cos(p1)
    z1 = -np.cos(l1) * r1 * np.cos(p1)
    y1 = np.sin(p1) * r1
    x2 = np.sin(l2) * r2 * np.cos(p2)
    z2 = -np.cos(l2) * r2 * np.cos(p2)
    y2 = np.sin(p2) * r2
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)


def move_on_globe(lat, lon, distance, angle):
    """Destination (lat, lon) after travelling ``distance`` km along heading ``angle``."""
    delta = np.asarray(distance) / EARTH_RADIUS
    theta, phi, gamma = np.radians(lat), np.radians(lon), np.radians(angle)
    c_theta, s_theta = np.cos(theta), np.sin(theta)
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_delta, s_delta = np.cos(delta), np.sin(delta)
    c_gamma, s_gamma = np.cos(gamma), np.sin(gamma)
    x = c_delta * c_theta * c_phi - s_delta * (s_theta * c_phi * c_gamma + s_phi * s_gamma)
    y = c_delta * c_theta * s_phi - s_delta * (s_theta * s_phi * c_gamma - c_phi * s_gamma)
    z = s_delta * c_theta * c_gamma + c_delta * s_theta
    return np.degrees(np.arcsin(np.clip(z, -1, 1))), np.degrees(np.arctan2(y, x))


def gcd_to_geo(dist):
    """Great-circle distance (km) converted to the chord distance GlobalQuake uses for magnitudes."""
    dist = np.asarray(dist, dtype=float)
    return geological_distance(0.0, 0.0, 0.0, 0.0, (360 * dist) / EARTH_CIRCUMFERENCE, 0.0)


def to_angle(km):
    """Central angle in degrees for a great-circle distance in km."""
    return (np.asarray(km) / EARTH_CIRCUMFERENCE) * 360.0


# ------------------------------------------------------------------------ PGA

def depth_correction(depth):
    return np.log10(np.asarray(depth) + 160.0) - math.log10(160.0)


def pga_function_gen2(mag, dist_km):
    return 10.0 ** (np.asarray(mag) * 0.575) / (0.36 * np.asarray(dist_km) ** (1.25 + np.asarray(mag) / 22.0) + 10)


def pga_function(mag, dist_km, depth):
    mag = np.asarray(mag)
    return pga_function_gen2(mag + 0.4 * depth_correction(depth),
                             np.asarray(dist_km) / (1.0 + 0.75 * depth_correction(depth)))


# -------------------------------------------------------------------- regions

class _VertexGrid:
    """The vertices of a polygon set by cell, for the nearest-vertex search.

    Brute force walked all 545,273 vertices of the land map for every lookup: 24 ms each, and
    25 s of event loop for a catalogue of 688 earthquakes, during which no socket was read.
    Here the vertices are grouped in GRID_STEP by GRID_STEP cells with the box they occupy on
    the sphere. A cell whose box is farther than the best vertex found so far cannot hold a
    closer one and is never opened. The vertex found is the one brute force finds, the first
    of the closest ones included; a point near a coast costs microseconds, one in the middle
    of an ocean a fraction of a millisecond.
    """

    def __init__(self, lats: np.ndarray, lons: np.ndarray, step: float = GRID_STEP):
        self.la, self.lo = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
        p, l = np.radians(self.la), np.radians(self.lo)
        self.p, self.l, self.cp = p, l, np.cos(p)
        # geological_distance() from a point to a vertex on the surface, component by component
        gx, gy, gz = np.sin(l) * np.cos(p), np.sin(p), -np.cos(l) * np.cos(p)
        self.gx, self.gy, self.gz = gx, gy, gz
        self.step = step
        self.rows, self.cols = int(round(180.0 / step)), int(round(360.0 / step))
        row = np.clip(np.floor((self.la + 90.0) / step), 0, self.rows - 1).astype(np.int64)
        col = np.floor((self.lo + 180.0) / step).astype(np.int64) % self.cols
        keys = row * self.cols + col
        self.order = np.argsort(keys, kind="stable")
        ordered = keys[self.order]
        self.starts = np.concatenate(([0], np.flatnonzero(np.diff(ordered)) + 1, [len(ordered)]))
        xyz = np.column_stack((gx, gy, gz))[self.order]
        self.box_lo = np.minimum.reduceat(xyz, self.starts[:-1], axis=0) * EARTH_RADIUS
        self.box_hi = np.maximum.reduceat(xyz, self.starts[:-1], axis=0) * EARTH_RADIUS

    def _distances(self, idx: np.ndarray, p1, l1, gcd_mode: bool, depth: float) -> np.ndarray:
        if gcd_mode:
            a = np.sin((self.p[idx] - p1) / 2) ** 2 + np.cos(p1) * self.cp[idx] * np.sin((self.l[idx] - l1) / 2) ** 2
            return EARTH_RADIUS * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        r1, r2 = -depth + EARTH_RADIUS, 0.0 + EARTH_RADIUS
        x1, y1, z1 = np.sin(l1) * r1 * np.cos(p1), np.sin(p1) * r1, -np.cos(l1) * r1 * np.cos(p1)
        x2, y2, z2 = self.gx[idx] * r2, self.gy[idx] * r2, self.gz[idx] * r2
        return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)

    def nearest(self, lat: float, lon: float, gcd_mode: bool, depth: float) -> int:
        """Index of the closest vertex in the set's own arrays, or -1 when it has none."""
        if not len(self.order):
            return -1
        p1, l1 = np.radians(lat), np.radians(lon)
        if gcd_mode:
            point = np.array((np.sin(l1) * np.cos(p1), np.sin(p1), -np.cos(l1) * np.cos(p1))) * EARTH_RADIUS
        else:
            r1 = -depth + EARTH_RADIUS
            point = np.array((np.sin(l1) * r1 * np.cos(p1), np.sin(p1) * r1, -np.cos(l1) * r1 * np.cos(p1)))
        gap = np.maximum(self.box_lo - point, point - self.box_hi)        # beyond the box on each axis
        gap = np.maximum(gap, 0.0)
        lower = np.sqrt((gap ** 2).sum(axis=1))                           # no vertex of the cell is nearer
        best, best_i = np.inf, -1
        unopened = np.ones(len(self.starts) - 1, dtype=bool)
        while True:
            # the first round opens the closest box alone; after that, every box that could still
            # hold something nearer than what has been found, until none can
            cand = np.flatnonzero(unopened & (lower <= best)) if best_i >= 0 else np.array([int(np.argmin(lower))])
            if not len(cand):
                break
            unopened[cand] = False
            idx = np.concatenate([self.order[self.starts[c]:self.starts[c + 1]] for c in cand])
            d = self._distances(idx, p1, l1, gcd_mode, depth)
            closest = int(idx[d == d.min()].min())
            nearest = float(d.min())
            if nearest < best or (nearest == best and closest < best_i):
                best, best_i = nearest, closest
        return best_i


class _PolygonSet:
    """Named polygons of one GeoJSON dataset: only the outer ring of each polygon is kept."""

    def __init__(self, names: list[str], bounds: np.ndarray, offsets: np.ndarray,
                 lats: np.ndarray, lons: np.ndarray, raw_lats: np.ndarray, raw_lons: np.ndarray):
        self.names = names
        self.bounds = bounds          # [n, 4] as (min_lon, min_lat, max_lon, max_lat) ... stored (minx, miny, maxx, maxy)
        self.offsets = offsets        # path i uses lats[offsets[i]:offsets[i+1]]
        self.lats, self.lons = lats, lons
        self.raw_lats, self.raw_lons = raw_lats, raw_lons   # every polygon, for nearest-vertex searches
        self._grid: _VertexGrid | None = None

    def __len__(self):
        return len(self.names)

    def contains(self, lon: float, lat: float):
        """Name of the first region whose polygon contains the point, else None (Java Path2D even-odd rule)."""
        b = self.bounds
        cand = np.nonzero((b[:, 0] <= lon) & (b[:, 2] >= lon) & (b[:, 1] <= lat) & (b[:, 3] >= lat))[0]
        for i in cand:
            a, z = self.offsets[i], self.offsets[i + 1]
            x, y = self.lons[a:z].astype(float), self.lats[a:z].astype(float)
            x1, y1, x2, y2 = x[:-1], y[:-1], x[1:], y[1:]
            lo = np.minimum(y1, y2)
            hi = np.maximum(y1, y2)
            cross = (lat >= lo) & (lat < hi) & (lon < (x2 - x1) * (lat - lo) / np.where(hi == lo, 1.0, hi - lo) + x1)
            if cross.sum() % 2 == 1:
                return self.names[i]
        return None

    def nearest(self, lat: float, lon: float, gcd_mode: bool = True, depth: float = 10.0):
        """(distance, name, lat, lon) of the closest polygon vertex."""
        if self._grid is None:
            self._grid = _VertexGrid(self.raw_lats, self.raw_lons)
        i = self._grid.nearest(lat, lon, gcd_mode, depth)
        la, lo = self._grid.la, self._grid.lo
        if i < 0:
            i = 0
        owner = int(np.searchsorted(self.offsets, i, side="right") - 1)
        d = self._grid._distances(np.array([i]), np.radians(lat), np.radians(lon), gcd_mode, depth)[0]
        return float(d), self.names[owner], float(la[i]), float(lo[i])


def _first_name(props: dict) -> str | None:
    for k in NAME_KEYS:
        v = props.get(k)
        if v is not None:
            return v
    return None


def _outer(poly) -> list:
    """Outer ring of one GeoJSON polygon. A few tiny islands are stored with one nesting
    level less (``[[lon, lat]]``); like Java's reader, take that as a one-vertex ring."""
    if not poly:
        return []
    ring = poly[0]
    if ring and not isinstance(ring[0], (list, tuple)):
        ring = [ring]
    return ring


def _ring(obj) -> list:
    """All outer rings of a feature's geometry (holes are ignored, as in GlobalQuake)."""
    geom = obj.get("geometry") if isinstance(obj, dict) else None
    if geom is None and isinstance(obj, dict):
        geom = obj
    if not isinstance(geom, dict):
        return []
    t = geom.get("type")
    c = geom.get("coordinates")
    if t == "Polygon" and c:
        return [_outer(c)]
    if t == "MultiPolygon" and c:
        return [r for r in (_outer(poly) for poly in c) if r]
    return []


def _parse_geojson(text: str, remove: set[str]):
    """→ (names, rings) keeping GlobalQuake's structure: one Region per feature, one ring per polygon."""
    doc = json.loads(text)
    names, rings = [], []
    for f in doc.get("features", []):
        name = _first_name(f.get("properties") or {})
        if name is None or name in remove:
            continue
        rs = [r for r in _ring(f) if r]
        if rs:
            names.append(name)
            rings.append(rs)
    return names, rings


def build_geo_cache(jar_dir: Path, out_file: Path) -> None:
    """Convert the polygon GeoJSON files into one compact cache (run once; tools/build_geo_cache.py)."""
    sets = {
        "MD": ("polygons/countriesMD.json", set()),
        "HD": ("polygons/countriesHD.json", set()),
        "UHD": ("polygons/countriesUHD.json", set()),
        "HDFiltered": ("polygons/countriesHD.json", {"United States", "New Zealand", "Japan"}),
        "UHDFiltered": ("polygons/countriesUHD.json", {"United States", "Japan", "New Zealand"}),
        "US": ("polygons_converted/us-albers.geojson", {"Alaska", "Hawaii"}),
        "AK": ("polygons_converted/AK-02-alaska-counties.geojson", set()),
        "JP": ("polygons_converted/jp-prefectures.geojson", set()),
        "NZ": ("polygons_converted/new-zealand-districts.geojson", set()),
        "HW": ("polygons_converted/hawaii-countries.geojson", set()),
        "IT": ("polygons_converted/italy_provinces.geojson", set()),
        "Search": ("polygons_converted/region_dataset.geojson", set()),
    }
    out = {}
    for key, (rel, remove) in sets.items():
        path = jar_dir / rel
        if not path.exists():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8")
        names, regions = _parse_geojson(text, remove)
        del text
        flat_names, bnds, offs, la, lo = [], [], [0], [], []
        raw_la, raw_lo = [], []
        for name, rings in zip(names, regions):
            for ring in rings:
                arr = np.asarray(ring, dtype=np.float64)[:, :2].reshape(-1, 2)
                lons32, lats32 = arr[:, 0].astype(np.float32), arr[:, 1].astype(np.float32)
                lo.append(lons32)
                la.append(lats32)
                offs.append(offs[-1] + len(arr))
                bnds.append([arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()])
                flat_names.append(name)
                if key == "MD" or key == "UHD":
                    raw_lo.append(lons32)          # GlobalQuake keeps polygon vertices as float
                    raw_la.append(lats32)
        out[f"{key}_names"] = np.array(flat_names, dtype=object)
        out[f"{key}_bounds"] = np.asarray(bnds, dtype=float)
        out[f"{key}_offsets"] = np.asarray(offs, dtype=np.int64)
        out[f"{key}_lats"] = np.concatenate(la)
        out[f"{key}_lons"] = np.concatenate(lo)
        out[f"{key}_rawlats"] = np.concatenate(raw_la) if raw_la else np.zeros(0)
        out[f"{key}_rawlons"] = np.concatenate(raw_lo) if raw_lo else np.zeros(0)
        print(f"  {key}: {len(flat_names)} polygons, {offs[-1]} vertices")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, **out)


class Regions:
    """GlobalQuake's Regions: country / sub-national naming and distance to the coast."""

    def __init__(self, cache: Path):
        z = np.load(cache, allow_pickle=True)
        self._sets = {}
        for key in ("MD", "HD", "UHD", "HDFiltered", "UHDFiltered", "US", "AK", "JP", "NZ", "HW", "IT", "Search"):
            self._sets[key] = _PolygonSet(
                [str(n) for n in z[f"{key}_names"]], z[f"{key}_bounds"], z[f"{key}_offsets"],
                z[f"{key}_lats"], z[f"{key}_lons"], z[f"{key}_rawlats"], z[f"{key}_rawlons"])
        self.md = self._sets["MD"]
        self.uhd = self._sets["UHD"]
        self.search = self._sets["Search"]
        self._local = [self._sets[k] for k in ("US", "AK", "JP", "NZ", "HW", "IT")]
        self._cache: dict[tuple[float, float], str] = {}

    def get_extended_name(self, lat: float, lon: float) -> str | None:
        """Sub-national name if known (region dataset, US states, Japan, NZ, Hawaii, Italy), else the country."""
        for s in [self.search] + self._local:
            n = s.contains(lon, lat)
            if n is not None:
                return n
        return self.uhd.contains(lon, lat)

    def get_region(self, lat: float, lon: float) -> str:
        """The region string shown for an earthquake."""
        key = (round(lat, 3), round(lon, 3))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        name = self._compute_region(lat, lon)
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = name
        return name

    def _compute_region(self, lat: float, lon: float) -> str:
        ext = self.get_extended_name(lat, lon)
        if ext is not None:
            return ext
        dist, closest, c_lat, c_lon = self.md.nearest(lat, lon, gcd_mode=True)
        if closest is None:
            return UNKNOWN_REGION
        ext2 = self.get_extended_name(c_lat, c_lon)
        name = ext2 if ext2 is not None else closest
        if dist < 200:
            return "Near The Coast Of " + name
        if dist < 1500:
            return "Offshore " + closest
        return "In the middle of nowhere"

    def shoreline_distance(self, lat: float, lon: float) -> float:
        if self.get_extended_name(lat, lon) is not None:
            return 0.0
        return self.md.nearest(lat, lon, gcd_mode=True)[0]

    def ocean_distance(self, lat: float, lon: float, gcd_mode: bool, depth: float) -> float:
        """GlobalQuake's getOceanDistance: ``depth`` when on land, else the distance to the nearest
        land vertex of the UHD country polygons (geological distance from the hypocentre)."""
        if self.uhd.contains(lon, lat) is not None:
            return depth
        if not len(self.uhd.raw_lats):
            return float("inf")
        return self.uhd.nearest(lat, lon, gcd_mode=gcd_mode, depth=depth)[0]


def get_max_pga(regions: Regions, lat, lon, depth, mag) -> float:
    dist = regions.ocean_distance(lat, lon, False, depth)
    return float(pga_function(mag, dist, depth))


def same_event(lat1, lon1, t1, lat2, lon2, t2, max_dt_ms: int = 120_000, max_km: float = 150.0) -> bool:
    """Do two solutions (ours, the public server's, a catalogue's) describe the same earthquake?
    Origins within max_dt_ms and epicentres within max_km."""
    try:
        if abs(int(t1) - int(t2)) > max_dt_ms:
            return False
        return great_circle_distance(float(lat1), float(lon1), float(lat2), float(lon2)) <= max_km
    except (TypeError, ValueError):
        return False
