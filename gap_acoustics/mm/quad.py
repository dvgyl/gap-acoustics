"""Quadrature rules and closed-form overlap integrals of cosines."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre


@lru_cache(maxsize=None)
def gauss01(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@lru_cache(maxsize=None)
def gauss01_log(n: int) -> np.ndarray:
    """Weights lam on the nodes of gauss01(n) with sum(lam g(t)) = integral_0^1 ln(t) g(t) dt.

    Product integration: g is expanded in shifted Legendre polynomials P_m(2t - 1),
    and integral_0^1 ln(t) P_m dt is -1 for m = 0 and (-1)^(m+1) / (m (m + 1)) for m >= 1.
    The rule is exact when g is a polynomial of degree below n.
    """
    t, w = gauss01(n)
    m = np.arange(n)
    mom = np.empty(n)
    mom[0] = -1.0
    mom[1:] = (-1.0) ** (m[1:] + 1) / (m[1:] * (m[1:] + 1.0))
    P = legendre.legvander(2.0 * t - 1.0, n - 1)          # P[k, m] = P_m(2 t_k - 1)
    return w * (P @ ((2.0 * m + 1.0) * mom))


def int_cos(c, phi, T):
    """integral_0^T cos(c x + phi) dx, stable at c = 0."""
    return T * np.cos(phi + 0.5 * c * T) * np.sinc(c * T / (2.0 * np.pi))


def cos_overlap(alpha, beta, delta, T):
    """integral_0^T cos(alpha (x + delta)) cos(beta x) dx, for broadcast arrays."""
    phi = alpha * delta
    return 0.5 * (int_cos(alpha - beta, phi, T) + int_cos(alpha + beta, phi, T))


def correlation_moments(kw: np.ndarray, t: np.ndarray, n_modes: int) -> np.ndarray:
    """J_mn = integral_0^1 K(t) c_mn(t) dt from O(n_modes) moments of K.

    With S_m = integral K sin(m pi t) dt and C_m = integral K (1 - t) cos(m pi t) dt:
      m != n:  c_mn = (1 + (-1)^(m+n)) [n sin(n pi t) - m sin(m pi t)] / ((m^2 - n^2) pi)
      m = n:   c_mm = (1 - t) cos(m pi t) - sin(m pi t) / (m pi)   (m >= 1),   c_00 = 2 (1 - t)
    kw: the kernel values times the quadrature weights at the nodes t.
    """
    m = np.arange(n_modes)
    arg = np.pi * np.outer(m, t)
    S = np.sin(arg) @ kw
    C = (np.cos(arg) * (1.0 - t)) @ kw
    mm, nn = np.meshgrid(m, m, indexing="ij")
    even = (mm + nn) % 2 == 0
    den = np.where(mm == nn, 1.0, (mm**2 - nn**2) * np.pi)
    J = np.where(even & (mm != nn), 2.0 * (nn * S[nn] - mm * S[mm]) / den, 0.0)
    diag = C[1:] - S[1:] / (np.pi * m[1:])
    J[m[1:], m[1:]] = diag
    J[0, 0] = 2.0 * C[0]
    return J


def cos_correlation(i, j, t):
    """c_ij(t) = integral_0^(1-t) [cos(i pi (x+t)) cos(j pi x) + cos(i pi x) cos(j pi (x+t))] dx.

    With it, integral_0^1 integral_0^1 cos(i pi x) cos(j pi x') K(|x - x'|) dx dx'
    = integral_0^1 K(t) c_ij(t) dt for any kernel K.
    """
    a, b = np.pi * i, np.pi * j
    T = 1.0 - t
    return cos_overlap(a, b, t, T) + cos_overlap(b, a, t, T)
