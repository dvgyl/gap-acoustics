"""Radiation of a strip aperture in a rigid wall: the half-space operator in cross modes.

The aperture is 0 < x < w at the wall z = 0. A normal velocity v(x) out of the
aperture makes the pressure (Rayleigh integral, time factor exp(+i omega t))

    p(x) = (omega rho0 / 2) integral H0^(2)(kappa |x - x'|) v(x') dx'

with kappa = k_perp, the wavenumber across the strip. kappa is real for a
radiating wave and -i |kappa| for a wave that is evanescent along the strip.
The velocity is expanded in the cross modes cos(j pi x / w).
"""
from __future__ import annotations

import numpy as np
from scipy import special

from .quad import correlation_moments, gauss01, gauss01_log

_TWO_I_PI = 2j / np.pi


def n_quad(n_modes: int) -> int:
    """Gauss nodes for the modal integrals of `n_modes` cross modes."""
    return 4 * n_modes + 32


def modal_integrals(kappa_w: complex, n_modes: int) -> np.ndarray:
    """J_ij = integral_0^1 integral_0^1 cos(i pi x) cos(j pi x') H0^(2)(kappa_w |x - x'|) dx dx'.

    The dimensional modal integral over a strip of width w is w^2 J_ij. The
    double integral is reduced to one integral over t = |x - x'| (see
    quad.correlation_moments). The logarithmic singularity of H0^(2) at t = 0
    is split off, H0^(2)(z t) = -(2i/pi) ln(t) J0(z t) + smooth, and the ln(t)
    part is integrated with a product rule, so the result is exact to rounding
    for a smooth remainder. For |kappa_w| > 2 the log rule covers [0, 2/|kappa_w|]
    and a plain rule the rest.
    """
    kw = complex(kappa_w)
    if kw == 0:
        raise ValueError("kappa_w = 0 (grazing incidence along the slit) has no finite end correction")
    nq = n_quad(n_modes)
    t0 = 1.0 if abs(kw) <= 2.0 else 2.0 / abs(kw)
    s, ws = gauss01(nq)
    lam = gauss01_log(nq)
    z = kw * t0 * s
    J0 = special.jv(0, z)
    # on [0, t0]: ln(t) = ln(t0) + ln(s); the regular part keeps H + (2i/pi) ln(s) J0
    regular = special.hankel2(0, z) + _TWO_I_PI * np.log(s) * J0
    t = [t0 * s]
    kern = [t0 * (ws * regular - _TWO_I_PI * lam * J0)]
    if t0 < 1.0:
        u, wu = gauss01(nq)
        tf = t0 + (1.0 - t0) * u
        t.append(tf)
        kern.append((1.0 - t0) * wu * special.hankel2(0, kw * tf))
    return correlation_moments(np.concatenate(kern), np.concatenate(t), n_modes)


def half_space_matrix(kappa: complex, w: float, n_modes: int, omega_rho: float) -> np.ndarray:
    """Galerkin matrix Z_ij = integral cos_i p dx per velocity amplitude of cos_j, wall in mid position."""
    return 0.5 * omega_rho * w**2 * modal_integrals(kappa * w, n_modes)


def edge_matrix(kappa: complex, w: float, n_modes: int, omega_rho: float) -> np.ndarray:
    """The same operator for an aperture along a rigid floor at x = 0 (quarter space).

    The floor adds the image kernel H0^(2)(kappa |x + x'|). The even extension of
    cos(j pi x / w) to -w < x < w is the mode 2j of a strip of width 2w, so
    Z_ij = (omega rho / 2) * (1/2) (-1)^(i+j) (2w)^2 J_(2i,2j)(2 kappa w).
    """
    big = modal_integrals(2.0 * kappa * w, 2 * n_modes - 1)
    idx = 2 * np.arange(n_modes)
    sign = (-1.0) ** (idx[:, None] // 2 + idx[None, :] // 2)
    return 0.5 * omega_rho * 2.0 * w**2 * sign * big[np.ix_(idx, idx)]


def exterior_matrix(mount: str, kappa: complex, w: float, n_modes: int, omega_rho: float) -> np.ndarray:
    if mount == "mid":
        return half_space_matrix(kappa, w, n_modes, omega_rho)
    if mount == "edge":
        return edge_matrix(kappa, w, n_modes, omega_rho)
    raise ValueError(f"unknown mount {mount!r}")


def piston_strip_closed_form(kappa_w):
    """J_00 in closed form: 2 integral_0^1 (1 - t) H0^(2)(z t) dt with z = kappa_w (real, positive; arrays allowed).

    Uses integral_0^z H0^(2) = z H0^(2)(z) + (pi z / 2)[H1^(2)(z) S0(z) - H0^(2)(z) S1(z)],
    with Struve functions S, and integral_0^z t H0^(2)(t) dt = z H1^(2)(z) - 2i/pi.
    The plane-mode mouth impedance of a uniform piston strip is (omega rho0 / 2) J_00.
    """
    z = np.real(np.asarray(kappa_w, dtype=complex))
    h0, h1 = special.hankel2(0, z), special.hankel2(1, z)
    int_h0 = z * h0 + 0.5 * np.pi * z * (h1 * special.struve(0, z) - h0 * special.struve(1, z))
    int_th0 = z * h1 - _TWO_I_PI
    return 2.0 / z * int_h0 - 2.0 / z**2 * int_th0
