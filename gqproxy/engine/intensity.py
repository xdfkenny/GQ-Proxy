"""Intensity and magnitude relations, ported from GlobalQuake's IntensityTable.

GlobalQuake estimates magnitude station by station: it predicts the "intensity"
(a ratio-like quantity or a ground velocity) that a given magnitude produces at a
given distance, and inverts that relation numerically. The formulas are empirical
and kept exactly as published, including the binary search that inverts them.
"""
from __future__ import annotations

import math

import numpy as np

NO_MAGNITUDE = -999.0
_MAG_LO, _MAG_HI, _EPS = -2.0, 10.0, 1e-6


def get_ratio(mag, dist):
    """Expected station ratio for ``mag`` at ``dist`` km (geological distance)."""
    mag = np.asarray(mag, dtype=float)
    dist = np.asarray(dist, dtype=float)
    mag = 1.2 * mag - 0.022 * mag * mag - 1
    dist = np.where(dist > 1200, 1200 + np.power(dist - 1200, 0.4) * 22.0, dist)
    return (15 ** (mag * 0.92 + 4.0)) / (5 * np.power(dist, 2.1 + 0.07 * mag) + 1000 + 1 * 5 ** mag)


def get_intensity(mag, dist):
    """Expected ground velocity (GlobalQuake's intensity) for ``mag`` at ``dist`` km.
    Negative distances make Java return NaN; numpy is told to do the same."""
    mag = np.asarray(mag, dtype=float)
    dist = np.asarray(dist, dtype=float)
    with np.errstate(invalid="ignore"):
        limit = np.where(mag > 7.5, 1200 + (mag - 7.5) * 500, 1200)
        mag = np.where(mag > 9, mag * (1 + 0.2 * np.power(mag - 9, 2.5)), mag)
        mag = 1.25 * mag - 0.9 - 0.0004 * mag * mag * mag
        dist = np.where(dist > limit, limit + np.power(dist - limit, 0.4) * 22, dist)
        base = dist + 1000 / np.power(mag + 3.0, 3)
        with np.errstate(divide="ignore"):
            powed = np.power(base, 2.0 + 0.110 * mag)
        return ((15 ** (mag * 0.92 + 4.0))
                / (5 * powed + 2000 + 5 * np.power(6.0, mag))) / 0.07


def get_intensity_accelerometers(mag, dist):
    mag = np.asarray(mag, dtype=float)
    dist = np.asarray(dist, dtype=float)
    mag = np.where(mag > 9, mag * (1 + 0.2 * np.power(mag - 9, 2.5)), mag)
    mag = 1.25 * mag - 0.9
    dist = np.where(dist > 3000, 3000 + np.power(dist - 3000, 0.4) * 22, dist)
    base = dist + 1000 / np.power(mag + 3.0, 3)
    with np.errstate(invalid="ignore"):
        powed = np.power(base, 2.0 + 0.122 * mag)
    return ((15 ** (mag * 0.92 + 4.0))
            / (5 * powed + 2000 + 5 * np.power(4.5, mag))) / 0.07


def find_magnitude(intensity, fn) -> np.ndarray:
    """GlobalQuake's findMagnitude: bisection on the monotone relation ``fn``, vectorized.
    A scalar input gives a scalar out."""
    target = np.asarray(intensity, dtype=float)
    scalar = target.ndim == 0
    target = np.atleast_1d(target).astype(float)
    low = np.full(target.shape, _MAG_LO)
    high = np.full(target.shape, _MAG_HI)
    done = np.zeros(target.shape, dtype=bool)      # low > high: bisection ended without an exact hit
    found = np.zeros(target.shape, dtype=bool)
    result = np.zeros(target.shape)
    for _ in range(400):
        active = ~done & ~found & (low <= high)
        if not active.any():
            break
        mid = np.where(active, low + (high - low) / 2, low)
        cur = np.asarray(fn(mid), dtype=float)
        hit = active & (np.abs(cur - target) < _EPS)
        result[hit] = mid[hit]
        found |= hit
        up = active & ~hit & (cur < target)
        low = np.where(up, mid + _EPS, low)
        high = np.where(active & ~hit & ~up, mid - _EPS, high)
        done |= low > high
    result = np.where(found, result, low)
    return result[0] if scalar else result


def get_magnitude(dist, intensity):
    return find_magnitude(intensity, lambda m: get_intensity(m, dist))


def get_magnitude_by_ratio(dist, intensity):
    return find_magnitude(intensity, lambda m: get_ratio(m, dist))


def get_magnitude_by_accelerometer(dist, intensity):
    return find_magnitude(intensity, lambda m: get_intensity_accelerometers(m, dist))
