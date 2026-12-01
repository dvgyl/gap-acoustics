"""Transmission-line network of a gap: segments, side branches, junctions.

The state at a depth z is (p, q): pressure and volume velocity (per metre of
slit length for a slit). A 2x2 transfer matrix T maps the state at the far
end to the state at the near end: (p1, q1) = T (p2, q2). The matrices are
numpy arrays of shape (..., 2, 2), so one call handles many frequencies
and angles at once.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import channel
from .air import Air
from .shapes import Branch, HoleGap, SlitGap

__all__ = [
    "segment_matrix", "shunt_matrix", "series_matrix", "cascade",
    "junction_end_correction", "junctions", "groove_end_correction", "branch_admittance", "gap_matrix",
    "gap_matrix_scaled",
]


def _mat(a, b, c, d):
    a, b, c, d = np.broadcast_arrays(*(np.asarray(v, complex) for v in (a, b, c, d)))
    return np.stack([np.stack([a, b], -1), np.stack([c, d], -1)], -2)


def _sinc(x):
    """sin(x)/x for complex x."""
    x = np.asarray(x, complex)
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    return np.where(small, 1.0 - x**2 / 6.0, np.sin(xs) / xs)


def segment_matrix(size, length, f, ky=0.0, air: Air = Air(), shape: str = "slit", lossy: bool = True):
    """Uniform channel of `length`:  [[cos, i Z_c sin], [i sin / Z_c, cos]] (k_z l).

    Z_c = omega rho_eff / (k_z area), k_z = sqrt(k_s^2 - k_y^2). The form below
    stays finite at k_z = 0 (a lossless slit at grazing incidence). When
    |Im k_z| l is very large the entries overflow; `gap_matrix_scaled` avoids that.
    """
    T, scale = _segment_scaled(size, length, f, ky, air, shape, lossy)
    return T * np.exp(scale)[..., None, None]


# Above this attenuation |Im k_z l| a segment is stored as exp(scale) times a bounded matrix.
_SCALE_FROM = 30.0
# A running product is renormalized when an entry exceeds this size.
_RENORM_AT = 1e150


def _segment_scaled(size, length, f, ky, air, shape, lossy):
    """(T, scale) with segment_matrix = exp(scale) T. scale is 0 unless |Im k_z l| > _SCALE_FROM."""
    r, _, ks = channel.properties(size, f, air, shape, lossy)
    kz = np.sqrt(ks**2 - np.asarray(ky, float) ** 2 + 0j)
    A = channel.area(size, shape)
    m = air.omega(f) * r / A          # omega rho_eff / area = Z_c k_z
    x = kz * length
    att = np.abs(x.imag)
    big = att > _SCALE_FROM
    scale = np.where(big, att, 0.0)
    if not big.any():
        cos = np.cos(x)
        return _mat(cos, 1j * m * length * _sinc(x), 1j * kz * np.sin(x) / m, cos), scale
    # exp(+-i x - |Im x|) are bounded by 1, so cos and sin divided by exp(|Im x|) cannot overflow
    xb, xs = np.where(big, x, 1.0), np.where(big, 0.0, x)
    e1, e2 = np.exp(1j * xb - scale), np.exp(-1j * xb - scale)
    cos = np.where(big, 0.5 * (e1 + e2), np.cos(xs))
    sin = np.where(big, (e1 - e2) / 2j, np.sin(xs))
    sinc = np.where(big, sin / xb, _sinc(xs))
    return _mat(cos, 1j * m * length * sinc, 1j * kz * sin / m, cos), scale


def _product(a, b):
    """Product of two scaled matrices (T, scale), renormalized when the entries grow large."""
    T = a[0] @ b[0]
    scale = a[1] + b[1]
    size = np.max(np.abs(T), axis=(-2, -1))
    if np.any(size > _RENORM_AT):
        big = np.isfinite(size) & (size > _RENORM_AT)
        norm = np.where(big, size, 1.0)
        T = T / norm[..., None, None]
        scale = scale + np.log(norm)
    return T, scale


def _power(a, n: int):
    """(T, scale) to the power n >= 1, by repeated squaring."""
    out = None
    while n:
        if n & 1:
            out = a if out is None else _product(out, a)
        n >>= 1
        if n:
            a = _product(a, a)
    return out


def shunt_matrix(Y):
    """A shunt admittance Y (side branch): [[1, 0], [Y, 1]]."""
    Y = np.asarray(Y, complex)
    return _mat(np.ones_like(Y), np.zeros_like(Y), Y, np.ones_like(Y))


def series_matrix(Z):
    """A series impedance Z (junction inertance): [[1, Z], [0, 1]]."""
    Z = np.asarray(Z, complex)
    return _mat(np.ones_like(Z), Z, np.zeros_like(Z), np.ones_like(Z))


def cascade(mats):
    """Product T1 T2 ... Tn of transfer matrices, in order from side 1 to side 2."""
    out = None
    for m in mats:
        out = m if out is None else out @ m
    return out


_JUNCTION_METHODS = ("exact", "bound")


def junction_end_correction(w_narrow: float, w_wide: float, method: str = "bound") -> float:
    """Added length (on the narrow side) of a flush step from width w_narrow to w_wide.

    Low-frequency limit. method "exact": mode matching (level 2), the value that
    `gap_matrix` uses. method "bound": the uniform-velocity estimate below, which
    is 2.5% to 16% too high; it stays the default of this function for comparison.
    """
    if method not in _JUNCTION_METHODS:
        raise ValueError(f"method must be one of {_JUNCTION_METHODS}, got {method!r}")
    w_narrow, w_wide = sorted((float(w_narrow), float(w_wide)))
    if w_narrow >= w_wide:
        return 0.0
    return _exact_junction(w_narrow, w_wide) if method == "exact" else _bound_junction(w_narrow, w_wide)


@lru_cache(maxsize=4096)
def _exact_junction(w_narrow: float, w_wide: float) -> float:
    # Imported here: modematch imports incidence, which imports this module.
    from . import modematch
    return modematch.junction_end_correction(w_narrow, w_wide, "wall")


@lru_cache(maxsize=4096)
def _bound_junction(w_narrow: float, w_wide: float) -> float:
    """Uniform velocity in the narrow channel, cross modes cos(n pi x / w_wide) in the wide one.

    Delta = (2 w_narrow / pi^3) sum_n sin^2(n pi alpha) / (n^3 alpha^2), alpha = w_narrow / w_wide.
    For alpha -> 0 the value tends to (2 w_narrow / pi) ln(1/alpha): the flow leaves
    the narrow channel into a quarter plane.
    """
    alpha = w_narrow / w_wide
    n = np.arange(1, 200001, dtype=float)
    terms = np.sin(n * np.pi * alpha) ** 2 / (n**3 * alpha**2)
    tail = 1.0 / (4.0 * alpha**2 * n[-1] ** 2)      # mean of sin^2 is 1/2
    return float(2.0 * w_narrow / np.pi**3 * (terms.sum() + tail))


def junctions(gap: SlitGap, method: str = "exact") -> tuple[float, ...]:
    """Junction end corrections of `gap`, one per interface, for SlitGap(..., junctions=...).

    Use method "bound" to run level 1 with the old uniform-velocity estimate.
    """
    segs = gap.segments
    return tuple(junction_end_correction(a.width, b.width, method) for a, b in zip(segs[:-1], segs[1:]))


def _bracket(kw):
    """coth(x) - 1/x, with its small-x limit x/3."""
    kw = np.asarray(kw, float)
    small = kw < 1e-3
    kws = np.where(small, 1.0, kw)
    return np.where(small, kw / 3.0, 1.0 / np.tanh(kws) - 1.0 / kws)


def _sinc2(x):
    x = np.asarray(x, float)
    xs = np.where(x == 0, 1.0, x)
    return np.where(x == 0, 1.0, (np.sin(xs) / xs) ** 2)


@lru_cache(maxsize=4096)
def groove_end_correction(b: float, w: float, pitch: float | None = None) -> float:
    """Added length at the mouth of a groove of opening b in one wall of a gap of width w.

    The grooves form a row of period `pitch` along the gap (None = one groove).
    Uniform velocity over the groove mouth; the field in the gap is a sum of
    periodic modes cos(kappa_m z) cosh(kappa_m (w - x)). The plane part of each
    mode (the term 1/(kappa_m w)) is removed, because the cascade of gap
    segments between the grooves already carries it:
    Delta = b sum_m 2 sinc^2(kappa_m b/2) / (pitch kappa_m) [coth(kappa_m w) - 1/(kappa_m w)].
    One groove: the sum becomes (b/pi) integral_0^inf sinc^2(t/2) / t [coth(t w/b) - b/(t w)] dt.
    """
    if pitch is None:
        # Gauss-Legendre between the zeros t = 2 pi j of sinc, graded towards t = 0
        edges = np.concatenate([[0.0], 2.0 * np.pi * np.logspace(-7, 0, 29), 2.0 * np.pi * np.arange(2, 401)])
        x, wt = np.polynomial.legendre.leggauss(16)
        a, c = edges[:-1, None], edges[1:, None]
        t = 0.5 * (a + c) + 0.5 * (c - a) * x[None, :]
        val = np.sum(0.5 * (c - a) * wt[None, :] * _sinc2(t / 2.0) / t * _bracket(t * w / b))
        val += 1.0 / edges[-1] ** 2          # tail, where sinc^2(t/2)/t averages 2/t^3
        return float(b / np.pi * val)
    m = np.arange(1, 200001, dtype=float)
    km = 2.0 * np.pi * m / pitch
    terms = 2.0 * _sinc2(km * b / 2.0) / (pitch * km) * _bracket(km * w)
    return float(b * terms.sum())


def branch_admittance(br: Branch, gap_width: float, f, ky=0.0, air: Air = Air(), lossy: bool = True):
    """Admittance of one groove of `br`, per metre of edge length (no count factor).

    Closed groove of depth h: Y_in = i tan(k_x h) / Z_c,b, with
    k_x = sqrt(k_s,b^2 - k_y^2) for a continuous groove and k_x = k_s,b for a
    segmented one. The mouth adds the inertance i omega rho0 Delta / b.
    """
    r, _, ks = channel.properties(br.width, f, air, "slit", lossy)
    kx = np.sqrt(ks**2 - np.asarray(ky, float) ** 2 + 0j) if br.continuous else ks
    omr = air.omega(f) * r
    y_in = 1j * np.tan(kx * br.depth) * kx * br.width / omr
    pitch = br.spacing if br.count > 1 else None
    z_mouth = 1j * air.omega(f) * air.rho0 * groove_end_correction(br.width, gap_width, pitch) / br.width
    return y_in / (1.0 + z_mouth * y_in)


def _shunt_groups(gap: SlitGap):
    """One group per branch: [z_first, n, pitch, branch, multiplier], sorted by z.

    A spaced comb is one group of n grooves at the given pitch. A point shunt
    is one group with n = 1 that carries all `count` grooves.
    """
    depth = gap.depth
    groups = []
    for br in gap.branches:
        zs = br.centres(depth)
        half = 0.5 * br.width if br.spacing else 0.0
        if zs[0] - half < -1e-12 * depth or zs[-1] + half > depth * (1.0 + 1e-12):
            raise ValueError(f"branch {br} does not fit inside the gap depth {depth}")
        if br.spacing is None:
            groups.append([zs[0], 1, 0.0, br, br.count])
        else:
            groups.append([zs[0], br.count, br.spacing, br, 1])
    groups.sort(key=lambda g: g[0])
    for g, h in zip(groups, groups[1:]):
        if g[0] + (g[1] - 1) * g[2] > h[0]:
            raise ValueError("two branches overlap along the gap depth")
    return groups


def gap_matrix(gap, f, ky=0.0, air: Air = Air(), lossy: bool = True):
    """Transfer matrix of the whole gap from the mouth on side 1 to the mouth on side 2.

    A comb of n grooves at pitch p is Y (S_p Y)^(n-1), with Y the shunt of one
    groove and S_p the gap segment between two grooves. The entries overflow
    for a gap that attenuates very strongly; `gap_matrix_scaled` avoids that.
    """
    T, scale = gap_matrix_scaled(gap, f, ky, air, lossy)
    return T * np.exp(scale)[..., None, None]


def gap_matrix_scaled(gap, f, ky=0.0, air: Air = Air(), lossy: bool = True):
    """(T, scale): the gap_matrix is exp(scale) T, and T stays finite.

    scale is 0 unless the gap attenuates very strongly (|Im k_z| d above 30 in a segment).
    """
    if isinstance(gap, HoleGap):
        return _segment_scaled(gap.radius, gap.depth, f, 0.0, air, "tube", lossy)
    if not isinstance(gap, SlitGap):
        raise TypeError(f"level 1 handles SlitGap and HoleGap, not {type(gap).__name__}")

    groups = _shunt_groups(gap)
    bounds = np.cumsum([0.0] + [s.depth for s in gap.segments])
    om_rho = air.omega(f) * air.rho0
    segment = lambda width, length: _segment_scaled(width, length, f, ky, air, "slit", lossy)
    plain = lambda M: (M, 0.0)
    mats = []
    for i, seg in enumerate(gap.segments):
        z0, z1 = bounds[i], bounds[i + 1]
        if i > 0:
            prev = gap.segments[i - 1]
            given = gap.junctions[i - 1] if gap.junctions else None
            if given is not None or prev.width != seg.width:
                wn = min(prev.width, seg.width)
                dj = given if given is not None else junction_end_correction(wn, max(prev.width, seg.width), "exact")
                mats.append(plain(series_matrix(1j * om_rho * dj / wn)))
        z = z0
        last = i == len(gap.segments) - 1
        inside = (lambda zz: zz <= z1 * (1 + 1e-12)) if last else (lambda zz: zz < z1)
        while groups and inside(groups[0][0]):
            zf, n, p, br, mult = groups[0]
            n_in = n if p == 0.0 else min(n, sum(1 for j in range(n) if inside(zf + j * p)))
            if zf > z:
                mats.append(segment(seg.width, zf - z))
            sh = plain(shunt_matrix(mult * branch_admittance(br, seg.width, f, ky, air, lossy)))
            if n_in > 1:
                cell = _product(segment(seg.width, p), sh)
                sh = _product(sh, _power(cell, n_in - 1))
            mats.append(sh)
            z = zf + (n_in - 1) * p
            if n_in < n:
                groups[0] = [zf + n_in * p, n - n_in, p, br, mult]
                break
            groups.pop(0)
        if z1 > z:
            mats.append(segment(seg.width, z1 - z))
    out = mats[0]
    for m in mats[1:]:
        out = _product(out, m)
    T, scale = out
    return T, np.broadcast_to(np.asarray(scale, float), T.shape[:-2])
