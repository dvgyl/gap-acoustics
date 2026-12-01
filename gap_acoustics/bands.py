"""Third-octave bands (base 10, IEC 61260-1) and band averages.

The exact centre of band n is 1000 x 10^(n/10) Hz. Its edges are the centre
times 10^(-1/20) and 10^(+1/20). A band average of tau uses 25 frequencies
spaced evenly in log f (the mid-points of 25 equal parts of the band), so
each part of the band has the same weight, as with pink noise.
"""
from __future__ import annotations

import numpy as np

__all__ = ["NOMINAL", "centres", "nominal", "band_points", "band_average", "band_R"]

NOMINAL = (
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000,
)
_INDEX = {f: n for f, n in zip(NOMINAL, range(-17, 14))}


def centres(f_min: float = 100.0, f_max: float = 5000.0) -> np.ndarray:
    """Exact centres of the bands whose nominal centres lie in [f_min, f_max]."""
    return np.array([1000.0 * 10 ** (_INDEX[f] / 10.0) for f in NOMINAL if f_min <= f <= f_max])


def nominal(f_min: float = 100.0, f_max: float = 5000.0) -> np.ndarray:
    """Nominal centres (100, 125, 160, ...) in [f_min, f_max]."""
    return np.array([f for f in NOMINAL if f_min <= f <= f_max], float)


def _exact(fc) -> np.ndarray:
    """Exact centres for nominal or exact input centres."""
    fc = np.atleast_1d(np.asarray(fc, float))
    n = np.round(10.0 * np.log10(fc / 1000.0))
    return 1000.0 * 10 ** (n / 10.0)


def band_points(fc, n: int = 25) -> np.ndarray:
    """Array (bands, n) of the frequencies used to average each band."""
    c = _exact(fc)
    t = (np.arange(n) + 0.5) / n - 0.5          # -0.5 ... 0.5 of a band
    return c[:, None] * 10 ** (0.1 * t[None, :])


def band_average(fun, fc, n: int = 25) -> np.ndarray:
    """Mean of fun(f) over each band. `fun` takes an array of frequencies."""
    pts = band_points(fc, n)
    vals = np.asarray(fun(pts.ravel()), float).reshape(pts.shape)
    return vals.mean(axis=1)


def band_R(tau_fun, fc, n: int = 25) -> np.ndarray:
    """Band sound reduction index -10 log10(mean tau) in dB."""
    return -10.0 * np.log10(band_average(tau_fun, fc, n))
