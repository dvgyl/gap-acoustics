"""Sound in a narrow channel: the low-reduced-frequency model.

The walls are rigid, no-slip and isothermal. The channel is much narrower
than the wavelength, so the pressure is uniform across it. The formulas
hold for any ratio of the channel size to the boundary-layer thickness.
Time convention exp(+i omega t), so Im k_s < 0 in a lossy channel.

shape "slit": a gap between two parallel walls; `size` is the width w.
shape "tube": a round tube; `size` is the radius a.

References: Kirchhoff 1868; Tijdeman, J. Sound Vib. 39, 1 (1975);
Stinson, J. Acoust. Soc. Am. 89, 550 (1991).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special

from .air import Air

__all__ = [
    "F", "rho_eff", "C_eff", "k_s", "properties", "area", "Z_c", "series_impedance",
    "thin_layer_k_s", "low_frequency_series_impedance", "friction_inertia_crossing",
]

_SHAPES = ("slit", "tube")


def _check(shape: str) -> None:
    if shape not in _SHAPES:
        raise ValueError(f"shape must be 'slit' or 'tube', got {shape!r}")


def area(size, shape: str = "slit"):
    """Cross-section: per metre of length for a slit (w), per tube (pi a^2)."""
    _check(shape)
    size = np.asarray(size, float)
    return size if shape == "slit" else np.pi * size**2


def _tanh_over(x):
    """tanh(x)/x for complex x, finite for large |x| and exact near 0."""
    x = np.asarray(x, complex)
    small = np.abs(x) < 1e-4
    xs = np.where(small, 1.0, x)
    big = xs.real > 20.0
    th = np.where(big, 1.0, np.tanh(np.where(big, 0.0, xs)))
    out = th / xs
    return np.where(small, 1.0 - x**2 / 3.0, out)


def _bessel_ratio(z):
    """2 J1(z) / (z J0(z)) for complex z, with scaled Bessel functions."""
    z = np.asarray(z, complex)
    small = np.abs(z) < 1e-4
    zs = np.where(small, 1.0, z)
    out = 2.0 * special.jve(1, zs) / (zs * special.jve(0, zs))
    return np.where(small, 1.0 + z**2 / 8.0, out)


def F(size, f, air: Air = Air(), shape: str = "slit", field: str = "v"):
    """Cross-section mean of the boundary-layer function, viscous ('v') or thermal ('t').

    slit: F = tanh(kappa w/2) / (kappa w/2), kappa = (1 + i)/delta.
    tube: F = 2 J1(kappa a) / (kappa a J0(kappa a)), kappa = (1 - i)/delta.
    F tends to 1 in a very narrow channel and to 0 in a wide one.
    """
    _check(shape)
    delta = air.delta_v(f) if field == "v" else air.delta_t(f)
    size = np.asarray(size, float)
    if shape == "slit":
        return _tanh_over((1.0 + 1.0j) / delta * size / 2.0)
    return _bessel_ratio((1.0 - 1.0j) / delta * size)


def rho_eff(size, f, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """Effective density rho0 / (1 - F_v)."""
    if not lossy:
        return np.full(np.broadcast(np.asarray(size), np.asarray(f)).shape, air.rho0, complex)
    return air.rho0 / (1.0 - F(size, f, air, shape, "v"))


def C_eff(size, f, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """Effective compressibility [1 + (gamma - 1) F_t] / (rho0 c0^2)."""
    rc2 = air.rho0 * air.c0**2
    if not lossy:
        return np.full(np.broadcast(np.asarray(size), np.asarray(f)).shape, 1.0 / rc2, complex)
    return (1.0 + (air.gamma - 1.0) * F(size, f, air, shape, "t")) / rc2


def k_s(size, f, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """Wavenumber along the channel, omega sqrt(rho_eff C_eff), with Im k_s <= 0."""
    return properties(size, f, air, shape, lossy)[2]


def properties(size, f, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """(rho_eff, C_eff, k_s) in one call."""
    r = rho_eff(size, f, air, shape, lossy)
    c = C_eff(size, f, air, shape, lossy)
    ks = air.omega(f) * np.sqrt(r * c)   # principal root: Re > 0, Im <= 0
    return r, c, ks


def Z_c(size, f, ky=0.0, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """Characteristic impedance omega rho_eff / (k_z area): pressure over volume velocity.

    For a slit the volume velocity is per metre of slit length and k_z = sqrt(k_s^2 - k_y^2).
    """
    r, _, ks = properties(size, f, air, shape, lossy)
    kz = np.sqrt(ks**2 - np.asarray(ky, float) ** 2 + 0j)
    return air.omega(f) * r / (kz * area(size, shape))


def series_impedance(size, f, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """Pressure drop per unit depth per unit volume velocity: i omega rho_eff / area."""
    return 1j * air.omega(f) * rho_eff(size, f, air, shape, lossy) / area(size, shape)


def thin_layer_k_s(size, f, air: Air = Air()):
    """Limit for size >> delta_v: k [1 + (1 - i) delta_eff / (2 size)] (slit: w, tube: a)."""
    return air.k(f) * (1.0 + (1.0 - 1.0j) * air.delta_eff(f) / (2.0 * np.asarray(size, float)))


def low_frequency_series_impedance(size, f, air: Air = Air(), shape: str = "slit"):
    """Limit for size << delta_v (Poiseuille flow).

    slit: 12 mu / w^3 + i omega (6/5) rho0 / w        (per metre of slit length)
    tube: 8 mu / (pi a^4) + i omega (4/3) rho0 / (pi a^2)
    """
    _check(shape)
    size = np.asarray(size, float)
    w = air.omega(f)
    if shape == "slit":
        return 12.0 * air.mu / size**3 + 1j * w * 1.2 * air.rho0 / size
    return 8.0 * air.mu / (np.pi * size**4) + 1j * w * (4.0 / 3.0) * air.rho0 / (np.pi * size**2)


def friction_inertia_crossing(shape: str = "slit") -> float:
    """Ratio size / delta_v at which friction equals inertia (Re = Im of the series impedance).

    The result does not depend on frequency. Slit: about 2.25 (the low-frequency
    expansion gives sqrt(5) = 2.236).
    """
    _check(shape)
    air = Air()
    f = 1000.0
    dv = float(air.delta_v(f))

    def g(ratio):
        z = series_impedance(ratio * dv, f, air, shape)
        return float(z.real - z.imag)

    return optimize.brentq(g, 0.5, 20.0, xtol=1e-12)
