"""Butterworth band-pass filters identical to iirj's, which GlobalQuake uses.

GlobalQuake filters every station with three 3rd-order Butterworth band-passes
(2-5 Hz, 0.4-5 Hz and 0.01-5 Hz) built with the ``iirj`` library, in Direct Form II.
At the common sample rates the coefficients are the ones the library itself built
(coefficients.py); for anything else this module derives the same cascade of
biquads analytically:

    Butterworth low-pass prototype (poles on the unit circle)
      -> low-pass to band-pass transformation with pre-warped band edges
      -> bilinear transform per second-order section

Both are verified against iirj itself in tests/test_engine_math.py (frequency
response for many sample rates, and filtered test signals).
"""
from __future__ import annotations

import math

import numpy as np

from .coefficients import COEFFICIENTS

BANDS = {
    # name: (min Hz, max Hz)  — GlobalQuake BetterAnalysis
    "default": (2.0, 5.0),
    "low": (0.4, 5.0),
    "ultra_low": (0.01, 5.0),
}
DC, NYQUIST = 1.0, -1.0          # zero locations on the unit circle (z = +1 / z = -1)


def design_bandpass(order: int, fs: float, f1: float, f2: float) -> np.ndarray:
    """Cascade of second-order sections as an array of shape (sections, 6):
    [b0, b1, b2, a1, a2, gain]; a0 is normalised to 1 and the whole gain sits in the
    first section. Sections are ordered low-pass-like, high-pass-like, then band-pass."""
    exact = COEFFICIENTS.get((float(fs), (float(f1), float(f2)))) if order == 3 else None
    if exact is not None:
        return np.array([row + (1.0,) for row in exact], dtype=np.float64)
    # pre-warp the band edges: s = (1 - z^-1) / (1 + z^-1), hence w = tan(pi f / fs)
    w1 = math.tan(math.pi * f1 / fs)
    w2 = math.tan(math.pi * f2 / fs)
    wn2 = w1 * w2
    bw = w2 - w1

    n = order
    real_section = None                      # poles of the section born from the real prototype pole
    pairs = []                               # (lower pole pair, upper pole pair) per conjugate prototype pair
    for k in range(1, n + 1):
        p = np.exp(1j * math.pi * (2 * k + n - 1) / (2 * n))
        if p.imag < 0:
            continue                            # each conjugate pair is handled once
        c = bw * p / 2
        r = np.sqrt(c * c - wn2 + 0j)
        p1, p2 = c + r, c - r
        if abs(p.imag) < 1e-12:
            # real prototype pole: two real poles, or a conjugate pair when c^2 < wn^2
            real_section = (p1, np.conj(p1)) if abs(p1.imag) > 1e-12 else (p1.real, p2.real)
        else:
            lo, hi = sorted((p1, p2), key=abs)
            pairs.append(((lo, np.conj(lo)), (hi, np.conj(hi))))
    if (2 * len(pairs) + (1 if real_section else 0)) != n:
        raise ValueError("unexpected pole structure")
    pairs.sort(key=lambda h: abs(h[0][0]))

    # zeros: n at DC and n at Nyquist. The real-pole section takes one of each; every
    # lower pole pair takes two Nyquist zeros and every upper pair two DC zeros.
    plan = []
    for lo_poles, hi_poles in pairs:
        plan.append((lo_poles, (NYQUIST, NYQUIST)))
        plan.append((hi_poles, (DC, DC)))
    if real_section:
        plan.append((real_section, (DC, NYQUIST)))

    sos = np.zeros((len(plan), 6))
    for i, ((p1, p2), zeros) in enumerate(plan):
        # denominator (s - p1)(s - p2) = s^2 - (p1 + p2) s + p1 p2, with s = (1 - q) / (1 + q), q = z^-1:
        # multiply by (1 + q)^2  ->  [1 - sp + pp] + [-2 + 2 pp] q + [1 + sp + pp] q^2
        sp, pp = p1 + p2, p1 * p2
        a0 = 1 - sp + pp
        a1 = -2 + 2 * pp
        a2 = 1 + sp + pp
        # numerator from the digital zeros: a zero at z0 contributes (1 - z0^-1 q)
        num = np.array([1.0 + 0j])
        for z0 in zeros:
            num = np.convolve(num, [1.0, -1.0 / z0])
        num = np.concatenate([np.zeros(3 - len(num)), num])
        sos[i, 0] = float(np.real(num[0] / a0))
        sos[i, 1] = float(np.real(num[1] / a0))
        sos[i, 2] = float(np.real(num[2] / a0))
        sos[i, 3] = float(np.real(a1 / a0))
        sos[i, 4] = float(np.real(a2 / a0))
        sos[i, 5] = 1.0
    # The low-pass -> band-pass transformation s -> (s^2 + wn^2) / (bw s) gives the product of the
    # numerators a factor bw^n; like iirj it is placed in the first (low-pass-like) section.
    sos[0, 0:3] *= bw ** n
    # No further normalisation: the Butterworth prototype has unity gain at DC, so the band-pass
    # has unity gain at the geometric centre of the pre-warped band, exactly like iirj
    # (which is why iirj shows 0.7071 at both band edges and ~1 at the centre).
    return sos


def cascade_response(sos: np.ndarray, w):
    """Complex frequency response of a cascade at (array of) angular frequencies w."""
    wa = np.atleast_1d(np.asarray(w, dtype=float))
    z = np.exp(-1j * wa)[:, None]                                   # (F, 1)
    num = sos[None, :, 0] + sos[None, :, 1] * z + sos[None, :, 2] * z * z
    den = 1 + sos[None, :, 3] * z + sos[None, :, 4] * z * z
    h = np.prod(sos[None, :, 5] * num / den, axis=1)                # (F,)
    return h[0] if np.ndim(w) == 0 else h


def filter_signal(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Reference (scalar, per-sample) Direct Form II filtering of one signal."""
    y = np.empty(len(x))
    w1 = np.zeros(len(sos))
    w2 = np.zeros(len(sos))
    for i, v in enumerate(x):
        xx = v
        for k, (b0, b1, b2, a1, a2, g) in enumerate(sos):
            w = xx - a1 * w1[k] - a2 * w2[k]
            xx = g * (b0 * w + b1 * w1[k] + b2 * w2[k])
            w2[k] = w1[k]
            w1[k] = w
        y[i] = xx
    return y


class BiquadBank:
    """The three GlobalQuake band-passes applied together to many signals.

    Signals are laid out as (3 bands, N stations); every band of every station has its
    own filter state. One call to :meth:`process` advances all of them by one sample.
    """

    def __init__(self, fs: float, n: int, order: int = 3):
        self.fs = float(fs)
        self.n = int(n)
        self.sos = [design_bandpass(order, fs, lo, hi) for lo, hi in BANDS.values()]
        self.sections = len(self.sos[0])
        s = np.stack(self.sos)                                     # (3, sections, 6)
        self.b = np.transpose(s[:, :, 0:3], (1, 0, 2))[:, :, :, None]   # (sections, 3, 3, 1)
        self.a1 = np.transpose(s[:, :, 3], (1, 0))[:, :, None]          # (sections, 3, 1)
        self.a2 = np.transpose(s[:, :, 4], (1, 0))[:, :, None]
        self.gain = np.transpose(s[:, :, 5], (1, 0))[:, :, None]
        self.reset()

    def reset(self, idx=None):
        """Zero the filter state of all stations, or only of the given station indices."""
        if idx is None or not hasattr(self, "w1") or self.w1.shape[-1] != self.n:
            self.w1 = np.zeros((self.sections, 3, self.n))
            self.w2 = np.zeros((self.sections, 3, self.n))
        else:
            self.w1[:, :, idx] = 0.0
            self.w2[:, :, idx] = 0.0

    def resize(self, n: int):
        if n == self.n:
            return
        w1 = np.zeros((self.sections, 3, n))
        w2 = np.zeros((self.sections, 3, n))
        m = min(n, self.n)
        w1[:, :, :m] = self.w1[:, :, :m]
        w2[:, :, :m] = self.w2[:, :, :m]
        self.w1, self.w2, self.n = w1, w2, n

    def process(self, x: np.ndarray) -> np.ndarray:
        """One sample step: ``x`` has shape (N,); returns the three filtered values, shape (3, N)."""
        xx = np.broadcast_to(x, (3, self.n))
        for k in range(self.sections):
            w1, w2 = self.w1[k], self.w2[k]
            w = xx - self.a1[k] * w1
            w -= self.a2[k] * w2
            y = self.b[k, :, 0] * w
            y += self.b[k, :, 1] * w1
            y += self.b[k, :, 2] * w2
            y *= self.gain[k]
            w2[...] = w1           # Direct Form II: w2 <- old w1, w1 <- w
            w1[...] = w
            xx = y
        return xx
