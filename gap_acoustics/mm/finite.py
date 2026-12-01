"""Slit of finite length L between rigid end walls (y = 0 and y = L).

Inside the slit the pressure is uniform across the width (plane mode in x)
and is a sum of the modes c_m(y) = cos(m pi y / L) along the slit. Without a
width change along y, each mode is one transmission line with k_y = m pi / L.
If the width w(y) changes along the slit, the modes couple inside the slit
too (Galerkin projection of the low-reduced-frequency equations).

The two mouths couple the modes through the radiation operator of the mouth
rectangle. Its kernel, for a velocity that is uniform across the local width,
is the pressure averaged over the strip per unit flux,

    K(u) = (i omega rho0 / (2 pi w^2)) integral_0^w integral_0^w exp(-i k R) / R dx dx',
    R = sqrt((x - x')^2 + u^2),

which is exact for the uniform profile and has a logarithmic singularity at
u = 0. Two local terms complete it: the change of the singular part with the
local width, (i omega rho0 / pi) ln(w_ref / w(y)), and the difference between
the true cross profile of the mouth flow and the uniform one, taken from the
two-dimensional mode matching (`slit2d.mouth_impedance`).

Unknowns: the flux amplitudes Q_m (volume velocity per metre, q(y) = sum Q_m c_m)
at every interface. Projected pressures f_m = integral p c_m dy. The system is
complex symmetric, as in `slit2d`.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg

from .. import channel, incidence
from ..air import Air
from .quad import correlation_moments, gauss01, gauss01_log
from .slit2d import MOUNT_DRIVE, csqrt, mouth_impedance, step_correction
from .strip import modal_integrals, piston_strip_closed_form



def strip_kernel_regular(u, w: float, k: float) -> np.ndarray:
    """strip_kernel(u) + w ln(u): smooth at u = 0."""
    u = np.asarray(u, float)
    s0 = w * np.log(w + np.sqrt(w**2 + u**2)) - np.sqrt(w**2 + u**2) + u
    x, g = gauss01(24)
    t = w * x
    R = np.sqrt(t[None, :] ** 2 + u[..., None] ** 2)
    s1 = (np.expm1(-1j * k * R) / R * (w - t)) @ (w * g)
    return s0 + s1


def strip_kernel(u, w: float, k: float) -> np.ndarray:
    """K(u) * pi w^2 / (i omega rho0) = integral_0^w (w - t) exp(-i k R) / R dt, R = sqrt(t^2 + u^2), u > 0.

    The static part is w asinh(w/u) - sqrt(w^2 + u^2) + u; the rest, with
    exp(-i k R) - 1, is smooth and is integrated by Gauss rule.
    """
    return strip_kernel_regular(u, w, k) - w * np.log(np.asarray(u, float))


@lru_cache(maxsize=32)
def _panels(L: float, w: float, k: float, n_modes: int) -> tuple[np.ndarray, float]:
    """Panel edges in t = u / L on (t1, 1]: geometric from t1 = 4 w / L, then short enough for the oscillation."""
    t1 = min(4.0 * w / L, 0.5)
    h_max = np.pi / (k * L + 2.0 * np.pi * n_modes) * 2.0
    edges = [t1]
    while edges[-1] < 1.0:
        step = min(edges[-1], h_max)
        edges.append(min(1.0, edges[-1] + step))
    return np.asarray(edges), t1


def exterior_matrix(L: float, w: float, k: float, omega_rho: float, n_modes: int, mount: str) -> np.ndarray:
    """Galerkin matrix of the strip kernel for the uniform profile: f_m = sum Z_mn Q_n."""
    if mount == "edge":
        return 2.0 * exterior_matrix(L, 2.0 * w, k, omega_rho, n_modes, "mid")
    edges, t1 = _panels(L, w, k, n_modes)
    # near panel [0, t1]: K = -w ln(u) + regular part, ln(u) = ln(L t1) + ln(s)
    s, ws = gauss01(48)
    lam = gauss01_log(48)
    tn = t1 * s
    reg = strip_kernel_regular(L * tn, w, k) - w * np.log(L * t1)
    kw_near = t1 * (ws * reg - w * lam)
    # far panels
    x, g = gauss01(16)
    a, b = edges[:-1, None], edges[1:, None]
    tf = (a + (b - a) * x[None, :]).ravel()
    kw_far = ((b - a) * g[None, :]).ravel() * strip_kernel(L * tf, w, k)
    J = correlation_moments(np.concatenate([kw_near, kw_far]), np.concatenate([tn, tf]), n_modes)
    # the correlation over [0, L] is L c(u / L), and du = L dt
    return (1j * omega_rho / (np.pi * w**2)) * L**2 * J


def x_profile_correction(kappa_w: complex, mount: str, n_x: int = 16) -> complex:
    """Mouth impedance of the exact cross profile minus that of the uniform profile, over omega rho0.

    Both impedances have the same logarithmic divergence at kappa w -> 0, so the
    difference has a finite limit. It is evaluated at |kappa w| >= 1e-6.
    """
    if mount == "edge":
        return 2.0 * x_profile_correction(2.0 * kappa_w, "mid", n_x)
    kw = complex(kappa_w)
    if abs(kw) < 1e-6:
        kw = 1e-6 if kw == 0 else 1e-6 * kw / abs(kw)
    return mouth_impedance(kw, n_x) - 0.5 * modal_integrals(kw, 1)[0, 0]


def drive(L: float, ky: float, n_modes: int) -> np.ndarray:
    """integral_0^L cos(m pi y / L) exp(-i ky y) dy for m = 0 .. n_modes - 1."""
    m = np.arange(n_modes)
    km = m * np.pi / L

    def e(alpha):   # integral_0^L exp(i alpha y) dy
        return L * np.exp(0.5j * alpha * L) * np.sinc(alpha * L / (2.0 * np.pi))

    return 0.5 * (e(km - ky) + e(-km - ky))


@dataclass(frozen=True)
class Profile:
    """Width along the slit: widths at Gauss nodes y (for a uniform slit, one value)."""

    y: np.ndarray
    weight: np.ndarray
    width: np.ndarray

    @property
    def uniform(self) -> bool:
        return self.width.size == 1

    @property
    def reference(self) -> float:
        return float(self.width[0]) if self.uniform else float(np.exp(np.sum(self.weight * np.log(self.width)) / np.sum(self.weight)))


def profile(width, L: float, n_modes: int) -> Profile:
    """A uniform width (float) or a callable w(y), sampled at enough Gauss nodes for n_modes."""
    if callable(width):
        n_pan = max(8, n_modes // 2)
        x, g = gauss01(16)
        edges = np.linspace(0.0, L, n_pan + 1)
        y = (edges[:-1, None] + np.diff(edges)[:, None] * x[None, :]).ravel()
        wt = (np.diff(edges)[:, None] * g[None, :]).ravel()
        wy = np.asarray([width(v) for v in y], float)
        if np.any(wy <= 0.0):
            raise ValueError("the width must be positive along the whole slit; split a slit that closes")
        return Profile(y, wt, wy)
    return Profile(np.empty(0), np.empty(0), np.asarray([float(width)]))


def gram(pr: Profile, L: float, n_modes: int, fun) -> np.ndarray:
    """G_mn = integral_0^L c_m c_n fun(w(y)) dy."""
    m = np.arange(n_modes)
    if pr.uniform:
        return np.diag(fun(pr.width[0]) * L * np.where(m == 0, 1.0, 0.5))
    c = np.cos(np.outer(m, pr.y) * np.pi / L)
    return (c * (pr.weight * fun(pr.width))) @ c.T


def gram_d(pr: Profile, L: float, n_modes: int, fun) -> np.ndarray:
    """G_mn = integral_0^L c_m' c_n' fun(w(y)) dy."""
    m = np.arange(n_modes)
    km = m * np.pi / L
    if pr.uniform:
        return np.diag(fun(pr.width[0]) * L * km**2 * np.where(m == 0, 0.0, 0.5))
    sd = -km[:, None] * np.sin(np.outer(km, pr.y))
    return (sd * (pr.weight * fun(pr.width))) @ sd.T


def segment_impedance(pr: Profile, depth: float, L: float, f: float, air: Air, lossy: bool, n_modes: int):
    """Diagonal and coupling blocks (Za, Zb) of one segment: f(0) = Za Q0 + Zb Q1, f(l) = -Zb Q0 - Za Q1.

    Coupled-mode transmission line A P'' + (C - B) P = 0 with
    A = <c c w / rho_eff>, B = <c' c' w / rho_eff>, C = omega^2 <c c w C_eff>.
    """
    om = float(air.omega(f))

    def a_fun(w):
        return w / channel.rho_eff(w, f, air, "slit", lossy)

    def c_fun(w):
        return om**2 * w * channel.C_eff(w, f, air, "slit", lossy)

    A = gram(pr, L, n_modes, a_fun)
    B = gram_d(pr, L, n_modes, a_fun)
    C = gram(pr, L, n_modes, c_fun)
    lam = L * np.where(np.arange(n_modes) == 0, 1.0, 0.5)
    if pr.uniform:
        K = csqrt(np.diag(C - B) / np.diag(A))
        D = np.diag(A)
        E = np.exp(-1j * K * depth)
        den = 1.0 - E**2
        Za = np.diag(om * lam**2 * (1.0 + E**2) / den / (K * D))
        Zb = np.diag(-om * lam**2 * 2.0 * E / den / (K * D))
        return Za, Zb
    # Coupled modes. The eigenvectors of the pencil (C - B, A) can be almost
    # parallel (condition number up to 1e8 for a long slit), so the segment is
    # written with one matrix function instead: T = tan(sqrt(N) h) / sqrt(N),
    # N = A^-1 (C - B), h = depth / 2. With Zs = Za + Zb and Zd = Za - Zb,
    #   Zs = i omega Lam T A^-1 Lam,   Zd = -i omega Lam ((C - B) T)^-1 Lam.
    H = C - B
    T = _tan_ratio(linalg.solve(A, H), 0.5 * depth)
    G = linalg.solve(A.T, T.T).T                    # T A^-1, symmetric
    HT = H @ T                                      # symmetric
    G = 0.5 * (G + G.T)
    HT = 0.5 * (HT + HT.T)
    Zs = 1j * om * lam[:, None] * G * lam[None, :]
    Zd = -1j * om * lam[:, None] * linalg.inv(HT) * lam[None, :]
    Zd = 0.5 * (Zd + Zd.T)
    return 0.5 * (Zs + Zd), 0.5 * (Zs - Zd)


def _tan_ratio(N: np.ndarray, h: float) -> np.ndarray:
    """tan(sqrt(N) h) / sqrt(N) for a square matrix N, without eigenvectors.

    A Taylor series at h / 2^j with ||N|| (h / 2^j)^2 <= 1/4, then j steps of
    tan(2x) = 2 tan(x) / (1 - tan(x)^2), which is T(2h) = 2 T (I - N T^2)^-1.
    An evanescent mode has tan -> -i, where each step is a contraction.
    """
    n = N.shape[0]
    eye = np.eye(n)
    nrm = np.linalg.norm(N, 1) * h * h
    j = max(0, int(np.ceil(0.5 * np.log2(nrm / 0.25)))) if nrm > 0.25 else 0
    h0 = h / 2.0**j
    X = N * h0 * h0
    c = eye.astype(complex)              # cos(sqrt(X))
    s = eye.astype(complex)              # sin(sqrt(X)) / sqrt(X)
    term = eye.astype(complex)
    for m in range(1, 12):
        term = -term @ X
        c = c + term / _FACT[2 * m]
        s = s + term / _FACT[2 * m + 1]
    T = h0 * linalg.solve(c, s)
    for _ in range(j):
        T = linalg.solve(eye - N @ T @ T, 2.0 * T)
    return T


_FACT = np.cumprod(np.concatenate([[1.0], np.arange(1.0, 30.0)]))


@dataclass
class FiniteSolution:
    K: np.ndarray          # system matrix
    n_iface: int
    n_modes: int
    z1: np.ndarray         # exterior matrix at mouth 1
    z2: np.ndarray         # exterior matrix at mouth 2

    def transfer(self) -> np.ndarray:
        """Y: flux amplitudes at mouth 2 per generalized blocked force at mouth 1."""
        M = self.n_modes
        rhs = np.zeros((self.K.shape[0], M), dtype=complex)
        rhs[:M] = np.eye(M)
        return linalg.solve(self.K, rhs)[-M:]


def assemble(segments, L: float, f: float, air: Air, lossy: bool, n_modes: int, mount: str, n_x: int = 16) -> FiniteSolution:
    """System for a cascade of segments, each (profile, depth). Width steps carry the junction correction."""
    k = float(air.k(f))
    om_rho = float(air.omega(f)) * air.rho0
    M = n_modes
    S = len(segments)
    K = np.zeros(((S + 1) * M, (S + 1) * M), dtype=complex)
    lam = L * np.where(np.arange(M) == 0, 1.0, 0.5)

    def blk(i, j):
        return slice(i * M, (i + 1) * M), slice(j * M, (j + 1) * M)

    for s, (pr, depth) in enumerate(segments):
        Za, Zb = segment_impedance(pr, depth, L, f, air, lossy, M)
        K[blk(s, s)] += Za
        K[blk(s + 1, s + 1)] += Za
        K[blk(s, s + 1)] += Zb
        K[blk(s + 1, s)] += Zb.T
    for s in range(1, S):
        wa, wb = segments[s - 1][0].reference, segments[s][0].reference
        if wa != wb:
            wn, ww = min(wa, wb), max(wa, wb)
            dj = step_correction(ww, wn, 0.0, 16).real
            K[blk(s, s)] += np.diag(lam * 1j * om_rho * dj / wn)

    def mouth(pr: Profile) -> np.ndarray:
        # The cross-profile correction is taken at k_perp = k for all modes: between
        # the modes it changes by O((k w)^2) of a term that is about 1 % of the reactance.
        w_ref = pr.reference
        z = exterior_matrix(L, w_ref, k, om_rho, M, mount)
        z = z + np.diag(lam * om_rho * x_profile_correction(k * w_ref, mount, n_x))
        if not pr.uniform:
            scale = 2.0 if mount == "edge" else 1.0
            z = z + gram(pr, L, M, lambda w: scale * 1j * om_rho / np.pi * np.log(w_ref / w))
        return z

    p1, p2 = segments[0][0], segments[-1][0]
    z1 = mouth(p1)
    z2 = z1 if p2 is p1 or (p1.uniform and p2.uniform and p1.reference == p2.reference) else mouth(p2)
    K[blk(0, 0)] += z1
    K[blk(S, S)] += z2
    return FiniteSolution(K, S + 1, M, z1, z2)


def n_modes_for(L: float, k: float) -> int:
    """Modes along the slit: all radiating ones (m pi / L < k) and a margin of evanescent ones."""
    return int(np.ceil(1.5 * k * L / np.pi)) + 12


def sigma(sol: FiniteSolution, L: float, k: float, s: float, air: Air, mount: str) -> float:
    """Transmission cross-section per metre of slit for one plane wave with k_y = k s."""
    pb, waves = MOUNT_DRIVE[mount]
    F = np.zeros(sol.K.shape[0], dtype=complex)
    F[: sol.n_modes] = pb * drive(L, k * s, sol.n_modes)
    Q = linalg.solve(sol.K, F)[-sol.n_modes:]
    power = 0.5 * float(np.real(np.conj(Q) @ sol.z2 @ Q))
    return power * 2.0 * air.Z0 / waves / L


def leak_area(sol: FiniteSolution, k: float) -> float:
    """Diffuse-field leak area (m2) from the channel form (16 pi / k^2) tr(R1 Y^H R2 Y)."""
    Y = sol.transfer()
    R1 = sol.z1.real
    R2 = sol.z2.real
    return float(16.0 * np.pi / k**2 * np.real(np.trace(R1 @ Y.conj().T @ R2 @ Y)))


def infinite_leak_area(width: float, depth: float, f: float, air: Air, lossy: bool, mount: str,
                       rtol: float = 1e-7) -> float:
    """Leak area per metre of the infinite slit in the same model: (4 / k) integral_0^1 T(s) ds.

    T = 4 R1 R2 |Y21|^2 with the plane-mode line of the slit and the mouth
    impedance omega rho0 [J_00(k_perp w) / 2 + correction] (mid) or its mirror
    form 2 Z_mid(2w) (edge). s = sin(theta), integrated in theta.
    """
    k = float(air.k(f))
    om = float(air.omega(f))
    om_rho = om * air.rho0
    dx = x_profile_correction(k * width, mount)
    rho, _, ks = channel.properties(width, f, air, "slit", lossy)

    def T(theta):
        s = np.sin(theta)
        kp = k * np.cos(theta)
        if mount == "edge":
            Z = om_rho * (piston_strip_closed_form(2.0 * kp * width) + dx)
        else:
            Z = om_rho * (0.5 * piston_strip_closed_form(kp * width) + dx)
        kz = csqrt(ks**2 - (k * s) ** 2)
        zc = om * rho / (kz * width)
        A = np.cos(kz * depth)
        B = 1j * zc * np.sin(kz * depth)
        C = 1j * np.sin(kz * depth) / zc
        y21 = 1.0 / (A * Z + B + Z * (C * Z + A))
        return 4.0 * Z.real**2 * np.abs(y21) ** 2 * np.cos(theta)

    return 4.0 / k * incidence.integrate_adaptive(T, np.linspace(0.0, 0.5 * np.pi, 65), rtol)
