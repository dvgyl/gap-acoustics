"""Radiation impedance of the mouths of an opening in a large rigid wall.

Every impedance is pressure divided by volume velocity: per metre of slit
length for a slit, per hole for a hole. Time convention exp(+i omega t).
The thermoviscous loss on the outer wall faces is neglected.
"""
from __future__ import annotations

import numpy as np
from scipy import special

from .air import Air

__all__ = [
    "EULER_GAMMA", "slit_end_correction", "slit_impedance", "disc_impedance",
    "disc_end_correction", "disc_directivity", "row_impedance",
    "slit_array_impedance", "disc_mutual_impedance", "disc_impedance_near_planes",
]

EULER_GAMMA = 0.5772156649015329
# End correction of a tube in an infinite flange (Norris and Sheng,
# J. Sound Vib. 135, 85 (1989)): 0.8216 a.
FLANGED_TUBE_END = 0.8216
_PISTON_END = 8.0 / (3.0 * np.pi)   # uniform-velocity piston: 0.8488 a


def slit_end_correction(width, k_perp, model: str = "exact"):
    """Added length of one mouth of a slit in a large wall, for k_perp w << 1.

    exact:    (w/pi) [ln(pi / (k_perp w)) + 1 - gamma_E]   (matched asymptotics;
              Brandao, Holley and Schnitzer 2020, Eq. 3.32)
    gomperts: (w/pi) [ln(8 / (k_perp w)) - gamma_E]         (Gomperts 1964)
    """
    w = np.asarray(width, float)
    kw = np.asarray(k_perp, float) * w
    if model == "exact":
        return w / np.pi * (np.log(np.pi / kw) + 1.0 - EULER_GAMMA)
    if model == "gomperts":
        return w / np.pi * (np.log(8.0 / kw) - EULER_GAMMA)
    raise ValueError(f"model must be 'exact' or 'gomperts', got {model!r}")


def slit_impedance(width, f, s=0.0, air: Air = Air(), mount: str = "mid", model: str = "exact"):
    """Radiation impedance of one slit mouth, per metre of slit length.

    mid:  omega rho0 / 2 + i omega rho0 Delta(w) / w. The real part does not
          depend on the angle.
    edge: the slit lies along a rigid floor. By the mirror rule it is one
          half of a mid-wall slit of width 2w, so Z = 2 Z_mid(2w).
    """
    k_perp = air.k(f) * np.sqrt(1.0 - np.asarray(s, float) ** 2)
    w = np.asarray(width, float)
    if mount == "edge":
        return 2.0 * slit_impedance(2.0 * w, f, s, air, "mid", model)
    if mount != "mid":
        raise ValueError(f"mount must be 'mid' or 'edge', got {mount!r}")
    om = air.omega(f) * air.rho0
    return 0.5 * om + 1j * om * slit_end_correction(w, k_perp, model) / w


def disc_end_correction(radius):
    """Added length of one mouth of a round hole in a large wall, k a << 1."""
    return FLANGED_TUBE_END * np.asarray(radius, float)


def disc_impedance(radius, f, air: Air = Air()):
    """Radiation impedance of one mouth of a round hole in a large wall.

    Resistance of a baffled piston, rho0 c0 [1 - J1(2ka)/(ka)] / (pi a^2), which is
    rho0 c0 k^2 / (2 pi) for small k a. Reactance of the baffled piston,
    scaled so that its low-frequency end correction is 0.8216 a.
    """
    a = np.asarray(radius, float)
    x = 2.0 * air.k(f) * a
    xs = np.where(x < 1e-6, 1e-6, x)
    r1 = np.where(x < 1e-3, x**2 / 8.0, 1.0 - 2.0 * special.j1(xs) / xs)
    x1 = np.where(x < 1e-3, 4.0 * x / (3.0 * np.pi), 2.0 * special.struve(1, xs) / xs)
    scale = FLANGED_TUBE_END / _PISTON_END
    return air.Z0 / (np.pi * a**2) * (r1 + 1j * scale * x1)


def disc_directivity(radius, f, sin_theta, air: Air = Air()):
    """Mean blocked pressure on a disc over 2 p_i: 2 J1(x)/x, x = k a sin(theta)."""
    x = air.k(f) * np.asarray(radius, float) * np.asarray(sin_theta, float)
    xs = np.where(np.abs(x) < 1e-6, 1.0, x)
    return np.where(np.abs(x) < 1e-6, 1.0 - x**2 / 8.0, 2.0 * special.j1(xs) / xs)


def row_impedance(radius, pitch, f, s=0.0, air: Air = Air()):
    """Radiation impedance of one hole in an infinite row of holes along y.

    The row is driven with the phase exp(-i k s y). Neighbours act as point
    sources in the wall: Z = Z_disc + sum over j != 0 of
    i omega rho0 exp(-i k |y_j|) exp(-i k s y_j) / (2 pi |y_j|),
    summed in closed form with -ln(1 - exp(-i x)) = sum exp(-i j x) / j.
    For pitch -> 0 the resistance per metre tends to omega rho0 / 2, the slit value.
    """
    k = air.k(f)
    p = np.asarray(pitch, float)
    s = np.asarray(s, float)
    lat = np.log(1.0 - np.exp(-1j * k * (1.0 + s) * p)) + np.log(1.0 - np.exp(-1j * k * (1.0 - s) * p))
    return disc_impedance(radius, f, air) - 1j * air.omega(f) * air.rho0 / (2.0 * np.pi * p) * lat


def slit_array_impedance(width, pitch, f, s=0.0, kx=0.0, air: Air = Air(), n_orders: int = 4000):
    """Radiation impedance of one mouth in an infinite array of parallel slits, per metre of slit length.

    The slits are `pitch` apart (centre to centre) across their width. The array is
    driven with the phase exp(-i kx x) across the slits and exp(-i k s y) along them.
    Uniform velocity over each mouth, sum over the diffraction orders |n| <= n_orders:
        Z = (omega rho0 / pitch) sum_n sinc^2(beta_n w / 2) / k_z,n,
        beta_n = kx + 2 pi n / pitch,   k_z,n = sqrt(k^2 (1 - s^2) - beta_n^2), Im k_z,n <= 0.
    For a pitch much larger than the wavelength the real part tends to omega rho0 / 2,
    the value of one slit. Where an order grazes the wall (k_z,n = 0) the impedance is
    infinite; avoid these frequencies.
    """
    w = np.asarray(width, float)[..., None]
    p = np.asarray(pitch, float)[..., None]
    k = np.asarray(air.k(f), float)[..., None]
    sa = np.asarray(s, float)[..., None]
    kxa = np.asarray(kx, float)[..., None]
    n = np.arange(-n_orders, n_orders + 1)
    beta = kxa + 2.0 * np.pi * n / p
    kz = np.sqrt((k**2 * (1.0 - sa**2) - beta**2).astype(complex))
    kz = np.where(kz.imag > 0, -kz, kz)
    x = beta * w / 2.0
    tiny = np.abs(x) < 1e-12
    sinc2 = np.where(tiny, 1.0, np.sin(x) / np.where(tiny, 1.0, x)) ** 2
    out = air.omega(f) * air.rho0 / np.asarray(pitch, float) * np.sum(sinc2 / kz, axis=-1)
    return complex(out) if np.ndim(out) == 0 else out


def disc_mutual_impedance(radius, distance, f, air: Air = Air()):
    """Mutual radiation impedance of two equal round mouths in one large wall, `distance` apart.

    Mean pressure on one mouth per volume velocity of the other. Point-source form
    i omega rho0 exp(-i k r) / (2 pi r), times the directivity 2 J1(ka)/(ka) of each
    mouth at grazing angle. Valid for a distance of two radii or more.
    """
    r = np.asarray(distance, float)
    d = disc_directivity(radius, f, 1.0, air)
    return 1j * air.omega(f) * air.rho0 * np.exp(-1j * air.k(f) * r) / (2.0 * np.pi * r) * d**2


def disc_impedance_near_planes(radius, f, air: Air = Air(), distances=()):
    """Radiation impedance of a round mouth near one or two rigid planes at right angles to the wall.

    distances: the distance from the hole centre to each plane, for example (h,) for a
    hole above a rigid floor, or (h1, h2) for a hole in the corner of the floor and a
    side wall. Each plane adds an image mouth (two planes add three), so the resistance
    doubles per plane when the distances are much smaller than the wavelength. With the
    same planes on both sides of the wall, the channel form
    A_leak = (4 pi / k^2) 4 R1 R2 |Y21|^2 gives the diffuse-field leak area.
    """
    h = [float(x) for x in distances]
    if len(h) > 2:
        raise ValueError("give at most two distances (two planes at right angles)")
    if any(x < radius for x in h):
        raise ValueError("each distance must be at least the radius")
    images = [2.0 * x for x in h]
    if len(h) == 2:
        images.append(2.0 * float(np.hypot(h[0], h[1])))
    z = disc_impedance(radius, f, air)
    for r in images:
        z = z + disc_mutual_impedance(radius, r, f, air)
    return z
