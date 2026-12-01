"""Door leaf models, the door with gaps in parallel, and single-number ratings.

tau_total = tau_leaf + sum over gaps of amount_j A_leak,j / S
R         = -10 log10(tau_total), averaged per third-octave band.
The leaf and the gaps radiate with no phase relation (diffuse field, band averages).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from . import bands
from .air import Air
from .incidence import leak_area
from .shapes import Door, HoleGap, SlitGap

__all__ = [
    "MassLawLeaf", "MeasuredLeaf", "leaf_for_Rw", "door_tau", "door_R",
    "rating_Rw", "rating_STC", "spectrum_terms",
    "RW_BANDS", "RW_REFERENCE", "STC_BANDS", "STC_CONTOUR",
]


# ---------------------------------------------------------------- leaf models

@dataclass(frozen=True)
class MassLawLeaf:
    """Single leaf: field-incidence mass law with a coincidence dip (Sharp 1978).

    f < f_c/2:  R = 20 log10(m f) - 47 dB    (m in kg/m2, f in Hz)
    f >= f_c:   R = 20 log10(m f) - 47 + 5.5 + 10 log10(2 eta f / (pi f_c))
    between:    a straight line in log f.
    critical_frequency None gives the mass law at all frequencies.
    Source of the form: Sharp, Noise Control Eng. 11, 53 (1978), as given in
    Bies and Hansen, Engineering Noise Control [page data unverified].
    """

    surface_mass: float
    critical_frequency: float | None = None
    loss_factor: float = 0.01

    def _mass(self, f):
        return 20.0 * np.log10(self.surface_mass * np.asarray(f, float)) - 47.0

    def R(self, f, air: Air = Air()):
        f = np.asarray(f, float)
        Rm = self._mass(f)
        fc = self.critical_frequency
        if fc is None:
            return Rm
        above = lambda x: self._mass(x) + 5.5 + 10.0 * np.log10(2.0 * self.loss_factor * x / (np.pi * fc))
        lo, hi = self._mass(fc / 2.0), above(fc)
        t = np.log(f / (fc / 2.0)) / np.log(2.0)
        mid = lo + (hi - lo) * t
        return np.where(f < fc / 2.0, Rm, np.where(f >= fc, above(f), mid))

    def tau(self, f, air: Air = Air()):
        return 10.0 ** (-self.R(f, air) / 10.0)


@dataclass(frozen=True)
class MeasuredLeaf:
    """A measured R curve: linear in log f between the points, constant beyond the ends."""

    freqs: tuple
    R_dB: tuple

    def __post_init__(self) -> None:
        object.__setattr__(self, "freqs", tuple(float(x) for x in self.freqs))
        object.__setattr__(self, "R_dB", tuple(float(x) for x in self.R_dB))
        if len(self.freqs) != len(self.R_dB) or len(self.freqs) < 2:
            raise ValueError("MeasuredLeaf needs two or more (f, R) pairs of equal length")

    def R(self, f, air: Air = Air()):
        return np.interp(np.log(np.asarray(f, float)), np.log(self.freqs), self.R_dB)

    def tau(self, f, air: Air = Air()):
        return 10.0 ** (-self.R(f, air) / 10.0)


# ---------------------------------------------------------------- the door

def door_tau(door: Door, f, air: Air = Air(), lossy: bool = True, max_angle: float = 90.0,
             level: str = "tl", **options):
    """tau_total(f) of the leaf with its gaps in parallel, at single frequencies."""
    f = np.asarray(f, float)
    tau = door.leaf.tau(f, air) if hasattr(door.leaf, "tau") else 10.0 ** (-door.leaf.R(f, air) / 10.0)
    for gap, amount in door.gaps:
        tau = tau + amount * leak_area(gap, f, air, lossy, max_angle, level, **options) / door.area
    return tau


def door_R(door: Door, f_bands, air: Air = Air(), lossy: bool = True, max_angle: float = 90.0,
           level: str = "tl", n: int = 25, **options):
    """Third-octave band R of the door: -10 log10 of the band mean of tau_total.

    f_bands: band centres (nominal or exact). n frequencies per band.
    """
    return bands.band_R(lambda f: door_tau(door, f, air, lossy, max_angle, level, **options), f_bands, n)


def leaf_for_Rw(Rw: int, critical_frequency: float | None = None, loss_factor: float = 0.01,
                air: Air = Air()) -> MassLawLeaf:
    """The lightest MassLawLeaf whose band R (100 to 3150 Hz) gives this R_w."""
    def rating(logm):
        leaf = MassLawLeaf(float(np.exp(logm)), critical_frequency, loss_factor)
        return rating_Rw(bands.band_R(lambda f: leaf.tau(f, air), RW_BANDS), RW_BANDS)

    lo, hi = np.log(0.01), np.log(1e5)
    if rating(hi) < Rw:
        raise ValueError(f"no leaf below 1e5 kg/m2 reaches R_w = {Rw}")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rating(mid) < Rw else (lo, mid)
    return MassLawLeaf(float(np.exp(hi)), critical_frequency, loss_factor)


# ---------------------------------------------------------------- ratings

RW_BANDS = np.array([100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150], float)
RW_REFERENCE = np.array([33, 36, 39, 42, 45, 48, 51, 52, 53, 54, 55, 56, 56, 56, 56, 56], float)
# ISO 717-1, Table 4: sound level spectra for the spectrum adaptation terms C and C_tr
_SPECTRUM_C = np.array([-29, -26, -23, -21, -19, -17, -15, -13, -12, -11, -10, -9, -9, -9, -9, -9], float)
_SPECTRUM_CTR = np.array([-20, -20, -18, -16, -15, -14, -13, -12, -11, -9, -8, -9, -10, -11, -13, -15], float)

STC_BANDS = np.array([125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000], float)
STC_CONTOUR = np.array([-16, -13, -10, -7, -4, -1, 0, 1, 2, 3, 4, 4, 4, 4, 4, 4], float)


def _pick(R, bands_in, wanted, name):
    """The 16 values of R at the nominal bands `wanted`."""
    R = np.asarray(R, float)
    if bands_in is None:
        if R.size != wanted.size:
            raise ValueError(f"{name} needs {wanted.size} band values from {wanted[0]:g} to {wanted[-1]:g} Hz")
        return R
    nom = np.array([min(bands.NOMINAL, key=lambda x: abs(np.log(x / b))) for b in np.asarray(bands_in, float)])
    out = []
    for w in wanted:
        hit = np.nonzero(nom == w)[0]
        if hit.size == 0:
            raise ValueError(f"{name} needs the band {w:g} Hz")
        out.append(R[hit[0]])
    return np.array(out)


def _round_half_up(x, step):
    return np.floor(np.asarray(x, float) / step + 0.5) * step


def rating_Rw(R, bands_in=None) -> int:
    """Weighted sound reduction index R_w (ISO 717-1, third-octave bands 100 to 3150 Hz).

    The data are first rounded to 0.1 dB (ISO 717-1/Amd.1:2006). The reference
    curve moves in 1 dB steps; the largest shift whose sum of unfavourable
    deviations is at most 32.0 dB sets R_w, the shifted value at 500 Hz.
    Checked against the worked example of ISO 717-1:1996/Amd.1:2006, Table C.1
    (R_w = 30 dB, C = -2 dB, C_tr = -3 dB); see tests/test_core.py.
    """
    R = _round_half_up(_pick(R, bands_in, RW_BANDS, "rating_Rw"), 0.1)
    shift = int(np.ceil(R.max() - RW_REFERENCE.min())) + 1
    while np.clip(RW_REFERENCE + shift - R, 0.0, None).sum() > 32.0 + 1e-9:
        shift -= 1
    return int(52 + shift)


def spectrum_terms(R, bands_in=None) -> tuple[int, int]:
    """Spectrum adaptation terms (C, C_tr) of ISO 717-1 for 100 to 3150 Hz.

    X_Aj = -10 lg sum 10^((L_ij - R_i)/10), rounded to an integer; C_j = X_Aj - R_w.
    """
    R = _round_half_up(_pick(R, bands_in, RW_BANDS, "spectrum_terms"), 0.1)
    rw = rating_Rw(R)
    out = []
    for L in (_SPECTRUM_C, _SPECTRUM_CTR):
        xa = -10.0 * np.log10(np.sum(10.0 ** ((L - R) / 10.0)))
        out.append(int(_round_half_up(xa, 1.0)) - rw)
    return out[0], out[1]


def rating_STC(R, bands_in=None) -> int:
    """Sound transmission class STC (ASTM E413, third-octave bands 125 to 4000 Hz).

    The data are first rounded to whole dB (ASTM E413-16). The contour moves in
    1 dB steps; the highest contour with a sum of deficiencies of at most 32 dB
    and no deficiency above 8 dB sets STC, the contour value at 500 Hz.
    Checked against US Gypsum test USG-241-ST (STC 50, two deficiencies of 8 dB,
    sum 29), as reproduced in "Determination of Sound Transmission Class",
    Montana State University course EELE 417; see tests/test_core.py.
    """
    R = _round_half_up(_pick(R, bands_in, STC_BANDS, "rating_STC"), 1.0)
    stc = int(np.ceil(R.max() - STC_CONTOUR.min())) + 1
    while True:
        dev = np.clip(STC_CONTOUR + stc - R, 0.0, None)
        if dev.sum() <= 32.0 and dev.max() <= 8.0:
            return stc
        stc -= 1
