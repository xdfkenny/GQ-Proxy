"""Seismic travel times: GlobalQuake's precomputed TauP (iasp91) tables.

GlobalQuake ships ``travel_table/travel_table.dat``, a Java-serialized object holding
four ``float[][]`` tables indexed by [depth 0..750 km step 1][angular distance].
The file is read directly with the project's Java serialization reader, so the
numbers are the very same ones the original engine uses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..jser import JavaReader, JObject

MAX_DEPTH = 750.0
ANG_RESOLUTION = 0.1
NO_ARRIVAL = -999.0
P_S_MIN_ANGLE, P_S_MAX_ANGLE = 0.0, 150.0
PKIKP_MIN_ANGLE, PKIKP_MAX_ANGLE = 0.0, 180.0
PKP_MIN_ANGLE, PKP_MAX_ANGLE = 140.0, 180.0

DEFAULT_TABLE = Path(__file__).resolve().parent.parent.parent / "data" / "travel_table.dat"


class TravelTable:
    def __init__(self, p: np.ndarray, s: np.ndarray, pkp: np.ndarray, pkikp: np.ndarray):
        self.p = np.ascontiguousarray(p, dtype=np.float32)
        self.s = np.ascontiguousarray(s, dtype=np.float32)
        self.pkp = np.ascontiguousarray(pkp, dtype=np.float32)
        self.pkikp = np.ascontiguousarray(pkikp, dtype=np.float32)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_TABLE) -> "TravelTable":
        obj = JavaReader(Path(path).read_bytes())
        obj.read_header()
        t = obj.read_object()
        if not isinstance(t, JObject) or not t.name.endswith("TauPTravelTable"):
            raise ValueError(f"{path} is not a TauPTravelTable")
        f = t.fields

        def arr(name):
            return np.stack([np.asarray(r, dtype=np.float32) for r in f[name]])

        return cls(arr("p_travel_table"), arr("s_travel_table"), arr("pkp_travel_table"), arr("pkikp_travel_table"))

    # ------------------------------------------------------------- interpolation
    @staticmethod
    def _interp(table: np.ndarray, min_ang: float, max_ang: float, depth, angle, fast: bool):
        """GlobalQuake's interpolateWaves (bilinear, NO_ARRIVAL aware) — vectorized."""
        depth = np.asarray(depth, dtype=float)
        angle = np.asarray(angle, dtype=float)
        nx, ny = table.shape
        x = (depth / MAX_DEPTH) * (nx - 1)
        y = ((angle - min_ang) / (max_ang - min_ang)) * (ny - 1)
        inside = (x >= 0) & (y >= 0) & (x <= nx - 1) & (y <= ny - 1)
        xc = np.where(inside, x, 0.0)
        yc = np.where(inside, y, 0.0)
        x0 = xc.astype(np.int64)
        y0 = yc.astype(np.int64)
        x1 = np.where(x0 == nx - 1, x0, x0 + 1)
        y1 = np.where(y0 == ny - 1, y0, y0 + 1)
        if fast:
            x1 = x0 + 1
            y1 = y0 + 1
            x1 = np.minimum(x1, nx - 1)
            y1 = np.minimum(y1, ny - 1)
        q11 = table[x0, y0].astype(float)
        q21 = table[x1, y0].astype(float)
        q12 = table[x0, y1].astype(float)
        q22 = table[x1, y1].astype(float)
        bad = ~inside
        if not fast:
            bad |= (q11 < 0) | (q21 < 0) | (q12 < 0) | (q22 < 0)
        tx = np.where(x0 == x1, 0.0, xc - x0)
        ty = np.where(y0 == y1, 0.0, yc - y0)
        out = (1 - tx) * (1 - ty) * q11 + tx * (1 - ty) * q21 + (1 - tx) * ty * q12 + tx * ty * q22
        out = np.where(bad, NO_ARRIVAL, out)
        return out[()] if out.ndim == 0 else out

    def p_wave(self, depth, angle):
        return self._interp(self.p, P_S_MIN_ANGLE, P_S_MAX_ANGLE, depth, angle, False)

    def p_wave_fast(self, depth, angle):
        return self._interp(self.p, P_S_MIN_ANGLE, P_S_MAX_ANGLE, depth, angle, True)

    def s_wave(self, depth, angle):
        return self._interp(self.s, P_S_MIN_ANGLE, P_S_MAX_ANGLE, depth, angle, False)

    def pkp_wave(self, depth, angle):
        return self._interp(self.pkp, PKP_MIN_ANGLE, PKP_MAX_ANGLE, depth, angle, False)

    def pkikp_wave(self, depth, angle):
        return self._interp(self.pkikp, PKIKP_MIN_ANGLE, PKIKP_MAX_ANGLE, depth, angle, False)

    # ------------------------------------------------------------ fast path
    def _corners(self) -> np.ndarray:
        """P table as (depth index, angle index, 4 bilinear corner values in double), neighbouring
        index clamped at the edges. Built once; lets the hypocenter search fetch a cell with one gather."""
        c = getattr(self, "_corners_cache", None)
        if c is None:
            nx, ny = self.p.shape
            t = self.p.astype(np.float64)
            c = np.empty((nx, ny, 4), dtype=np.float64)
            # corner order: [x0,y0], [x0+1,y0], [x0,y0+1], [x0+1,y0+1] with x = depth, y = angle
            c[:, :, 0] = t
            c[:-1, :, 1] = t[1:, :]                  # next depth
            c[-1, :, 1] = t[-1, :]
            c[:, :-1, 2] = t[:, 1:]                  # next angle
            c[:, -1, 2] = t[:, -1]
            c[:-1, :-1, 3] = t[1:, 1:]
            c[:, -1, 3] = c[:, -1, 1]                # at the angle edge q22 == q21
            c[-1, :, 3] = c[-1, :, 2]                # at the depth edge q22 == q12
            self._corners_cache = c
        return c

    def p_wave_lookup(self, depth, angle):
        """Same values as p_wave_fast() ( getPWaveTravelTimeFast ), optimised for big arrays.
        ``depth`` and ``angle`` broadcast against each other."""
        depth = np.asarray(depth, dtype=float)
        angle = np.asarray(angle, dtype=float)
        nx, ny = self.p.shape
        x = (depth / MAX_DEPTH) * (nx - 1)
        y = ((angle - P_S_MIN_ANGLE) / (P_S_MAX_ANGLE - P_S_MIN_ANGLE)) * (ny - 1)
        inside = (x >= 0) & (y >= 0) & (x <= nx - 1) & (y <= ny - 1)
        x = np.where(inside, x, 0.0)
        y = np.where(inside, y, 0.0)
        x0 = x.astype(np.int64)
        y0 = y.astype(np.int64)
        tx, ty = x - x0, y - y0
        q = self._corners()[x0, y0]
        out = ((1 - tx) * (1 - ty)) * q[..., 0] + (tx * (1 - ty)) * q[..., 1]             + ((1 - tx) * ty) * q[..., 2] + (tx * ty) * q[..., 3]
        return np.where(inside, out, NO_ARRIVAL)

    def max_p_time(self) -> float:
        return float(self.p[0, -1])
