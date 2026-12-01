"""Mode matching for a round hole, alone or in an infinite row along y.

Inside the tube the pressure is a sum of the axisymmetric modes
psi_n = J0(alpha_n r / a), alpha_0 = 0 and alpha_n the zeros of J1. Mode 0 is
the plane mode with the thermoviscous tube functions. The higher modes are
lossless. On the wall, the transform of a mode over its disc is

    D_n(kappa) = integral psi_n exp(i kappa . r) dA = 2 pi a^2 g_n(kappa a),
    g_0(x) = J1(x) / x,   g_n(x) = x J0(alpha_n) J1(x) / (x^2 - alpha_n^2).

Exterior Galerkin matrix of one disc in a rigid wall (exp(+i omega t)):

    Z_mn = omega rho0 integral d^2k / (2 pi)^2 D_m D_n / gamma,   gamma = sqrt(k^2 - k_t^2), Im <= 0.

A row of pitch p, driven with the phase exp(-i k_y y), replaces the k_y
integral by the sum over the diffraction orders k_y + 2 pi q / p, divided by p.
Two evaluations of the row are used:

- "orders": the sum over the orders with |k_yq| < K, plus the orders beyond K
  as an integral (a radial integral with the weight of the strip |k_y| > K).
  Exact; the number of orders grows as K p / pi.
- "lattice": the single disc plus the sum over the neighbours of the mutual
  impedance. The far-field part (i omega rho0 / 2 pi) exp(-i k r) / r D_m(k) D_n(k)
  is summed in closed form with -ln(1 - exp(-i x)) = sum exp(-i j x) / j; the
  rest decays as (a/r)^3 and is integrated over both discs for the nearest
  neighbours. Fast for a sparse row.

Only axisymmetric modes are used, so the row coupling is a Galerkin
approximation that is exact for a single hole.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import special

from .quad import gauss01
from .slit2d import csqrt


@lru_cache(maxsize=None)
def alphas(n_modes: int) -> np.ndarray:
    return np.concatenate([[0.0], special.jn_zeros(1, n_modes - 1)]) if n_modes > 1 else np.zeros(1)


def g(x, n_modes: int) -> np.ndarray:
    """g_n(x) for n < n_modes, shape (n_modes,) + x.shape. Real x >= 0."""
    x = np.asarray(x, float)
    al = alphas(n_modes)
    j1 = special.j1(x)
    xs = np.where(x < 1e-8, 1.0, x)
    out = np.empty((n_modes,) + x.shape)
    out[0] = np.where(x < 1e-8, 0.5 - x**2 / 16.0, j1 / xs)
    for n in range(1, n_modes):
        a = al[n]
        j0a = special.j0(a)
        den = x**2 - a**2
        near = np.abs(den) < 1e-6 * a**2
        val = x * j0a * j1 / np.where(near, 1.0, den)
        out[n] = np.where(near, 0.5 * j0a**2, val)
    return out


def norms(n_modes: int) -> np.ndarray:
    """integral psi_n^2 dA / (pi a^2)."""
    al = alphas(n_modes)
    return np.where(al == 0.0, 1.0, special.j0(al) ** 2)


def _radial_nodes(ka: float, x_max: float):
    """Nodes and weights for integral_0^inf x F(x) / csqrt(ka^2 - x^2) dx, F smooth.

    [0, ka]: x = ka sin(t); [ka, 2 ka]: x = ka cosh(t); then panels of width 1.
    Returns (x, weight) with the factor x / csqrt(...) already in the weight.
    """
    t, wt = gauss01(24)
    th = 0.5 * np.pi * t
    x1 = ka * np.sin(th)
    w1 = ka * np.sin(th) * 0.5 * np.pi * wt + 0j            # x dx / sqrt = ka sin(th) dth
    T = np.arccosh(2.0)
    x2 = ka * np.cosh(T * t)
    w2 = 1j * ka * np.cosh(T * t) * T * wt                  # x dx / csqrt = i x dt
    lo = 2.0 * ka
    edges = [lo] + [v for v in np.arange(np.floor(lo) + 1.0, x_max + 1e-9, 1.0)]
    if edges[-1] < x_max:
        edges.append(x_max)
    xs, ws = [], []
    u, wu = gauss01(16)
    for a, b in zip(edges[:-1], edges[1:]):
        xx = a + (b - a) * u
        xs.append(xx)
        ws.append((b - a) * wu * xx / csqrt(ka**2 - xx**2))
    x3 = np.concatenate(xs)
    w3 = np.concatenate(ws)
    return np.concatenate([x1, x2, x3]), np.concatenate([w1, w2, w3])


def _tail(n_modes: int, x_max: float) -> np.ndarray:
    """integral_X^inf x g_m g_n / csqrt(-x^2) dx ~ i c_m c_n / (2 pi X^2), c_0 = 1, c_n = J0(alpha_n)."""
    c = np.where(alphas(n_modes) == 0.0, 1.0, special.j0(alphas(n_modes)))
    return 1j * np.outer(c, c) / (2.0 * np.pi * x_max**2)


def single_disc(ka: float, n_modes: int, x_max: float = 400.0) -> np.ndarray:
    """Z_mn / (omega rho0 2 pi a^3) = integral_0^inf x g_m(x) g_n(x) / csqrt(ka^2 - x^2) dx."""
    x, w = _radial_nodes(ka, x_max)
    G = g(x, n_modes)
    return (G * w) @ G.T + _tail(n_modes, x_max)


def _strip_weight(x: np.ndarray, eta: float) -> np.ndarray:
    """Share of the circle of radius x that lies in |k_y a| > eta: 1 - (2/pi) arcsin(eta / x) for x > eta."""
    return np.where(x > eta, 1.0 - 2.0 / np.pi * np.arcsin(np.minimum(eta / np.where(x > 0, x, 1.0), 1.0)), 0.0)


def row_orders(ka: float, kya: float, pa: float, n_modes: int, eta_max: float = 60.0, xi_max: float = 100.0) -> np.ndarray:
    """Row matrix by the sum over diffraction orders, scaled as in single_disc.

    Z_mn / (omega rho0 2 pi a^3) = (1 / pa) sum_q integral dxi g_m g_n / csqrt(ka^2 - xi^2 - eta_q^2)
    over the orders eta_q = kya + 2 pi q / pa with |eta_q| < E, E halfway between two orders,
    plus the orders beyond E as the radial integral with the strip weight.
    """
    h = 2.0 * np.pi / pa
    q0 = np.floor((eta_max - kya) / h)
    E = kya + (q0 + 0.5) * h
    E = abs(E) if abs(E) > ka else abs(E) + h
    q = np.arange(int(np.ceil((-E - kya) / h)), int(np.floor((E - kya) / h)) + 1)
    eta = kya + q * h
    eta = eta[np.abs(eta) < E]
    acc = np.zeros((n_modes, n_modes), dtype=complex)
    t, wt = gauss01(24)
    u, wu = gauss01(10)
    for e in eta:
        qq = ka**2 - e**2
        parts = []
        if qq > 0.0:
            r = np.sqrt(qq)
            th = 0.5 * np.pi * t
            parts.append((r * np.sin(th), 0.5 * np.pi * wt + 0j))              # dxi / sqrt = dth
            T = np.arccosh(2.0)
            parts.append((r * np.cosh(T * t), 1j * T * wt))                    # dxi / csqrt = i dt
            lo = 2.0 * r
        else:
            lo = 0.0
            r = np.sqrt(-qq)
            T = np.arcsinh(2.0) if r > 0 else 0.0
            if r > 0:
                parts.append((r * np.sinh(T * t), 1j * T * wt))                # dxi / csqrt = i dt
                lo = r * np.sinh(T)
        # Near grazing (r -> 0) the integrand is about i / xi from 2 r to 1: geometric panels there.
        near = lo * 2.0 ** np.arange(1, int(np.log2(0.5 / lo)) + 1) if 0.0 < lo < 0.25 else []
        edges = np.concatenate([[lo], near, np.arange(np.floor(lo) + 1.0, xi_max, 1.0), [xi_max]])
        a, b = edges[:-1, None], edges[1:, None]
        xx = (a + (b - a) * u).ravel()
        ww = ((b - a) * wu).ravel() / csqrt(qq - xx**2)
        parts.append((xx, ww))
        xi = np.concatenate([p[0] for p in parts])
        wgt = np.concatenate([p[1] for p in parts])
        G = g(np.sqrt(xi**2 + e**2), n_modes)
        acc += 2.0 * (G * wgt) @ G.T                                             # both signs of xi
        acc += _xi_tail(n_modes, xi_max, e)
    orders = acc / pa
    x, w = _radial_nodes(ka, xi_max)
    G = g(x, n_modes)
    tail = (G * (w * _strip_weight(x, E))) @ G.T + _tail(n_modes, xi_max)
    return orders + tail


def _xi_tail(n_modes: int, xi_max: float, eta: float) -> np.ndarray:
    """2 integral_X^inf g_m g_n / csqrt(-xi^2 - eta^2) dxi, from the mean of J1^2."""
    c = np.where(alphas(n_modes) == 0.0, 1.0, special.j0(alphas(n_modes)))
    return 2.0 * 1j * np.outer(c, c) / (3.0 * np.pi * xi_max**3)


@lru_cache(maxsize=256)
def _disc_points(n_r: int = 14, n_th: int = 24):
    """Quadrature on the unit disc: points (x, y), weights, radius."""
    r, wr = gauss01(n_r)
    th = 2.0 * np.pi * np.arange(n_th) / n_th
    R, TH = np.meshgrid(r, th, indexing="ij")
    W = (wr * r)[:, None] * (2.0 * np.pi / n_th) * np.ones_like(TH)
    return (R * np.cos(TH)).ravel(), (R * np.sin(TH)).ravel(), W.ravel(), R.ravel()


def mutual_remainder(ka: float, ra: float, n_modes: int) -> np.ndarray:
    """(M(r) - M_far(r)) / (omega rho0 2 pi a^3) for two discs at centre distance r = ra * a.

    M_mn(r) = (i omega rho0 / 2 pi) integral integral psi_m psi_n exp(-i k R) / R dA dA',
    M_far = (i omega rho0 / 2 pi) exp(-i k r) / r D_m(k) D_n(k).
    """
    x, y, w, R = _disc_points()
    psi = special.j0(np.outer(alphas(n_modes), R))                # (n, P)
    dx = x[:, None] - x[None, :]
    dy = ra + y[None, :] - y[:, None]
    dist = np.sqrt(dx**2 + dy**2)
    ker = np.exp(-1j * ka * dist) / dist
    full = (psi * w) @ ker @ (psi * w).T                            # in units of a^3
    gk = g(np.asarray(ka), n_modes)
    far = np.exp(-1j * ka * ra) / ra * np.outer(gk, gk) * (2.0 * np.pi) ** 2
    return 1j / (2.0 * np.pi) * (full - far) / (2.0 * np.pi)


def _moments(ka: float, n_modes: int):
    """Unit-disc moments A_n = 2 pi g_n(ka), A_n' = dA_n/d(ka) and B_n = integral psi_n x^2 exp(-i ka y) dA."""
    r, wr = gauss01(48)
    psi = special.j0(np.outer(alphas(n_modes), r))
    A = 2.0 * np.pi * g(np.asarray(ka), n_modes)
    dA = -2.0 * np.pi * (psi * (wr * r**2 * special.j1(ka * r))).sum(axis=1)
    x = ka * r
    j1x = np.where(x < 1e-8, 0.5, special.j1(x) / np.where(x < 1e-8, 1.0, x))
    B = 2.0 * np.pi * (psi * (wr * r**3 * j1x)).sum(axis=1)
    return A, dA, B


def _second_order(ka: float, n_modes: int) -> np.ndarray:
    """T_mn: the mutual impedance is (i/2pi) exp(-i ka r)/r [A_m A_n + T_mn / r + O(1/r^2)] in unit-disc terms.

    From R = r + dy + dx^2 / (2r) and 1/R = (1 - dy/r)/r with d = rho_2 - rho_1:
    T = -(i ka / 2)(A_m B_n + B_m A_n) - i d(A_m A_n)/d(ka).
    """
    A, dA, B = _moments(ka, n_modes)
    return -0.5j * ka * (np.outer(A, B) + np.outer(B, A)) - 1j * (np.outer(dA, A) + np.outer(A, dA))


@lru_cache(maxsize=512)
def _lattice_remainders(ka: float, pa: float, n_modes: int, n_near: int) -> np.ndarray:
    """mutual_remainder minus its 1/r^2 term, for neighbours l = 1 .. n_near (decays as 1/l^3)."""
    T = _second_order(ka, n_modes)
    out = []
    for l in range(1, n_near + 1):
        ra = l * pa
        nxt = 1j / (2.0 * np.pi) * np.exp(-1j * ka * ra) / ra**2 * T / (2.0 * np.pi)
        out.append(mutual_remainder(ka, ra, n_modes) - nxt)
    return np.asarray(out)


def row_lattice(ka: float, kya: float, pa: float, n_modes: int, n_near: int = 12) -> np.ndarray:
    """Row matrix from the single disc and the lattice sum, scaled as in single_disc.

    The 1/r and 1/r^2 terms of the mutual impedance are summed in closed form
    (logarithm and dilogarithm Li2(z) = spence(1 - z)); the rest is summed over
    n_near neighbours on each side.
    """
    gk = g(np.asarray(ka), n_modes)
    # 1 - z for z = exp(-i (ka +- kya) pa); expm1 keeps 1 - z accurate near grazing (kya -> ka)
    wp, wm = -np.expm1(-1j * (ka + kya) * pa), -np.expm1(-1j * (ka - kya) * pa)
    lat1 = -(np.log(wp) + np.log(wm)) / pa
    lat2 = (special.spence(wp) + special.spence(wm)) / pa**2
    far = 1j * lat1 * np.outer(gk, gk)
    second = 1j / (2.0 * np.pi) * lat2 * _second_order(ka, n_modes) / (2.0 * np.pi)
    rem = _lattice_remainders(float(ka), float(pa), n_modes, n_near)
    cosl = 2.0 * np.cos(kya * pa * np.arange(1, n_near + 1))
    return _single_disc_cached(float(ka), n_modes) + far + second + np.tensordot(cosl, rem, axes=1)


@lru_cache(maxsize=512)
def _single_disc_cached(ka: float, n_modes: int) -> np.ndarray:
    return single_disc(ka, n_modes)


def tube_blocks(ka: float, ksa: complex, rho_ratio: complex, da: float, n_modes: int):
    """Modal terms a_n, b_n of the tube (as in slit2d.segment_blocks), over omega rho0 a.

    ksa = k_s a and rho_ratio = rho_eff / rho0 belong to the plane mode; da = depth / a.
    """
    al = alphas(n_modes)
    beta = csqrt(ka**2 - al**2)                       # beta a
    zc = 1.0 / beta + 0j                              # Zc / (omega rho0 a)
    beta[0] = complex(ksa)
    zc[0] = rho_ratio / complex(ksa)
    E = np.exp(-1j * beta * da)
    den = 1.0 - E**2
    return zc * (1.0 + E**2) / den, -2.0 * zc * E / den


def solve(radius: float, depth: float, k: float, omega_rho: float, ksa: complex, rho_ratio: complex,
          kt: float, ext: np.ndarray, n_modes: int):
    """Velocity coefficients at both mouths for p_i = 1 Pa; ext is the exterior matrix scaled as in single_disc.

    kt: wavenumber of the incident wave along the wall (k sin(theta) for one hole,
    k s along a row). Returns (u1, u2, Zext) with Zext in Pa per (m/s) per m^2.
    """
    a = radius
    zext = omega_rho * 2.0 * np.pi * a**3 * ext
    A, B = tube_blocks(k * a, ksa, rho_ratio, depth / a, n_modes)
    nrm = np.pi * a**2 * norms(n_modes)
    da = np.diag(nrm * omega_rho * a * A)
    db = np.diag(nrm * omega_rho * a * B)
    K = np.block([[zext + da, db], [db, zext + da]])
    F = np.zeros(2 * n_modes, dtype=complex)
    F[:n_modes] = 2.0 * 2.0 * np.pi * a**2 * g(np.asarray(kt * a), n_modes)
    u = np.linalg.solve(K, F)
    return u[:n_modes], u[n_modes:], zext


def mouth_impedance(ka: float, n_modes: int) -> complex:
    """Plane-mode impedance of a flanged semi-infinite tube, over rho0 c0 / (pi a^2).

    The higher modes decay into the tube and are eliminated (Schur complement).
    Its imaginary part is k Delta, with Delta the end correction.
    """
    S = 2.0 * single_disc(ka, n_modes)            # Z / (omega rho0 pi a^3)
    al = alphas(n_modes)
    nrm = norms(n_modes)
    K = S.copy()
    j = np.arange(1, n_modes)
    K[j, j] += nrm[1:] / csqrt(ka**2 - al[1:] ** 2)
    schur = K[0, 0] - K[0, 1:] @ np.linalg.solve(K[1:, 1:], K[1:, 0])
    # Z_plane per volume velocity = schur omega rho0 pi a^3 / (pi a^2)^2 = schur * ka * rho0 c0 / (pi a^2)
    return complex(schur) * ka
