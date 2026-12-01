"""Level 1 ("tl"): plane-wave and diffuse-field transmission of a gap.

sigma      transmission cross-section for one plane wave: transmitted power
           divided by the incident intensity. Metres (per metre of slit
           length) for a SlitGap, square metres for a HoleGap.
tau        sigma divided by the open area (w for a slit, pi a^2 for a hole).
leak_area  tau_diffuse times the open area.

Directions: s is the fraction of the incident wavevector along the slit (or
along a row of holes); for a single hole, s is the sine of the angle from
the normal.
"""
from __future__ import annotations

import numpy as np

from . import channel, levels, network, radiation
from .air import Air
from .shapes import HoleGap, SlitGap

__all__ = [
    "sigma_tl", "tau_diffuse", "leak_area", "leak_area_channel", "transfer_admittance",
    "integrate_adaptive", "tau_diffuse_closed_form", "critical_width", "attenuation_width",
]


# ---------------------------------------------------------------- one plane wave

# Grazing incidence (s = 1) gives k_perp = 0 and an infinite end correction.
# The limit of sigma is 0; evaluate at s <= S_MAX instead.
S_MAX = 1.0 - 1e-12

def _mouths(gap, f, s, air, end_correction, sx=0.0):
    """Source and load impedances of the two mouths, and the drive factor.

    The drive factor g sets sigma = g rho0 c0 Re(Z2) |Y21|^2 |D|^2, where
    Y21 = q2 / p_b is the volume velocity out per blocked pressure p_b = 2 p_i D.
    """
    if isinstance(gap, HoleGap):
        if gap.pitch is not None:
            z = radiation.row_impedance(gap.radius, gap.pitch, f, s, air)
            return z, z, 4.0, 1.0
        if gap.mount == "mid":
            z = radiation.disc_impedance(gap.radius, f, air)
            return z, z, 4.0, radiation.disc_directivity(gap.radius, f, s, air)
        # Images in the rigid planes. g = 8 pi Re(Z1) / (k^2 rho0 c0) is the mean drive over
        # the wave and its images; it keeps the angle integral equal to the channel form.
        z = radiation.disc_impedance_near_planes(gap.radius, f, air, gap.plane_distances)
        g = 8.0 * np.pi * z.real / (air.k(f) ** 2 * air.Z0)
        return z, z, g, 1.0
    w1, w2 = gap.segments[0].width, gap.segments[-1].width
    if gap.pitch is not None:
        kx = air.k(f) * sx
        z1 = radiation.slit_array_impedance(w1, gap.pitch, f, s, kx, air)
        z2 = radiation.slit_array_impedance(w2, gap.pitch, f, s, kx, air)
        return z1, z2, 4.0, network._sinc(kx * w1 / 2.0).real
    z1 = radiation.slit_impedance(w1, f, s, air, gap.mount, end_correction)
    z2 = radiation.slit_impedance(w2, f, s, air, gap.mount, end_correction)
    # At a floor each wave comes with its mirror image, which doubles the
    # blocked pressure. The factor 8 is the mean over the wave and its image.
    return z1, z2, (8.0 if gap.mount == "edge" else 4.0), 1.0


def _directions(gap, f, s, sx):
    f = np.asarray(f, float)
    s = np.minimum(np.abs(np.asarray(s, float)), S_MAX)
    if np.any(sx != 0.0):
        if not (isinstance(gap, SlitGap) and gap.pitch is not None):
            raise ValueError("sx is used only by a slit array (SlitGap with a pitch)")
        if np.any(s**2 + np.asarray(sx, float) ** 2 > 1.0):
            raise ValueError("s^2 + sx^2 must not exceed 1")
    return f, s


def _solve(gap, f, s, air, lossy, end_correction, sx):
    """(Y21, Z1, Z2, g, D) for one direction, with f and s already checked."""
    ky = air.k(f) * s if isinstance(gap, SlitGap) else 0.0
    # T = exp(scale) T_s: a strongly attenuating gap gives Y21 -> 0 instead of an overflow
    T, scale = network.gap_matrix_scaled(gap, f, ky, air, lossy)
    z1, z2, g, d = _mouths(gap, f, s, air, end_correction, sx)
    A, B, C, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]
    den = A * z2 + B + z1 * (C * z2 + D)
    return np.exp(-scale) / den, z1, z2, g, d


def transfer_admittance(gap, f, s=0.0, air: Air = Air(), lossy: bool = True, end_correction: str = "exact",
                        sx: float = 0.0):
    """(Y21, Z1, Z2): volume velocity out of mouth 2 per blocked pressure at mouth 1."""
    f, s = _directions(gap, f, s, sx)
    return _solve(gap, f, s, air, lossy, end_correction, sx)[:3]


def sigma_tl(gap, f, s=0.0, air: Air = Air(), lossy: bool = True, end_correction: str = "exact",
             sx: float = 0.0):
    """Transmission cross-section for one plane wave (level 1).

    q_out = p_b / (A Z2 + B + Z1 (C Z2 + D)) with the blocked pressure p_b = 2 p_i,
    sigma = rho0 c0 omega rho0 |q_out|^2 / (2 |p_i|^2) for a mid-wall slit.
    end_correction: "exact" or "gomperts" (single slits only).
    sx: for a slit array only, the fraction of the incident wavevector across
    the slits (s is the fraction along them). sigma is then per slit.
    A HoleGap at an edge or in a corner gives the mean over the wave and its
    images, which does not depend on the angle.
    """
    f, s = _directions(gap, f, s, sx)
    y21, z1, z2, g, d = _solve(gap, f, s, air, lossy, end_correction, sx)
    out = g * air.Z0 * z2.real * np.abs(y21) ** 2 * np.abs(d) ** 2
    return float(out) if out.ndim == 0 else out


levels.register("tl", sigma_tl, vectorized=True)


# ---------------------------------------------------------------- integration

_XGK = np.array([
    -0.991455371120812639206854697526329, -0.949107912342758524526189684047851,
    -0.864864423359769072789712788640926, -0.741531185599394439863864773280788,
    -0.586087235467691130294144845693013, -0.405845151377397166906606412076961,
    -0.207784955007898467600689403773245, 0.0,
    0.207784955007898467600689403773245, 0.405845151377397166906606412076961,
    0.586087235467691130294144845693013, 0.741531185599394439863864773280788,
    0.864864423359769072789712788640926, 0.949107912342758524526189684047851,
    0.991455371120812639206854697526329])
_WGK = np.array([
    0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
    0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
    0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
    0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
    0.204432940075298892414161999234649, 0.190350578064785409913256402421014,
    0.169004726639267902826583426598550, 0.140653259715525918745189590510238,
    0.104790010322250183839876322541518, 0.063092092629978553290700663189204,
    0.022935322010529224963732008058970])
_WG = np.array([
    0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
    0.381830050505118944950369775488975, 0.417959183673469387755102040816327,
    0.381830050505118944950369775488975, 0.279705391489276667901467771423780,
    0.129484966168869693270611432679082])


def integrate_batch(fun, breakpoints, rtol: float = 1e-4, atol: float = 0.0, max_iter: int = 60):
    """Several integrals at once: integral i runs over [breakpoints[i][0], breakpoints[i][-1]].

    fun(i, x) takes an integer array i (which integral) and an array x of the
    same shape. Adaptive Gauss-Kronrod (7, 15): each iteration evaluates all
    open panels of all integrals in one call, then splits every panel whose
    error estimate is above its share (by length) of the tolerance.
    An integral also stops when the sum of the error estimates of all its
    panels is within the tolerance. Without this rule, round-off noise near a
    very sharp peak (a lossless slit of a few nm) splits panels without end.
    Put breakpoints at and near sharp peaks.
    """
    groups = [np.unique(np.asarray(bp, float)) for bp in breakpoints]
    n = len(groups)
    a = np.concatenate([e[:-1] for e in groups])
    b = np.concatenate([e[1:] for e in groups])
    gid = np.concatenate([np.full(len(e) - 1, i) for i, e in enumerate(groups)])
    span = np.array([max(e[-1] - e[0], 1e-300) for e in groups])
    done = np.zeros(n)
    done_err = np.zeros(n)
    rest = np.zeros(n)
    for _ in range(max_iter):
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        x = mid[:, None] + half[:, None] * _XGK[None, :]
        gi = np.broadcast_to(gid[:, None], x.shape)
        y = np.asarray(fun(gi.ravel(), x.ravel()), float).reshape(x.shape)
        if not np.isfinite(y).all():
            bad = x[~np.isfinite(y)][0]
            raise FloatingPointError(f"integrand is not finite at x = {bad!r}")
        ik = half * (y @ _WGK)
        ig = half * (y[:, 1::2] @ _WG)
        err = np.abs(ik - ig)
        est = done + np.bincount(gid, ik, n)
        tol = np.maximum(atol, rtol * np.abs(est))
        total_ok = done_err + np.bincount(gid, err, n) <= tol
        ok = (err <= tol[gid] * (b - a) / span[gid]) | total_ok[gid]
        done += np.bincount(gid[ok], ik[ok], n)
        done_err += np.bincount(gid[ok], err[ok], n)
        rest = np.bincount(gid[~ok], ik[~ok], n)
        if ok.all():
            return done
        a, b, gid = a[~ok], b[~ok], gid[~ok]
        m = 0.5 * (a + b)
        a, b, gid = np.concatenate([a, m]), np.concatenate([m, b]), np.concatenate([gid, gid])
    return done + rest


def integrate_adaptive(fun, breakpoints, rtol: float = 1e-4, atol: float = 0.0, max_iter: int = 60) -> float:
    """One integral of a vectorized fun(x) over [breakpoints[0], breakpoints[-1]]."""
    return float(integrate_batch(lambda i, x: fun(x), [breakpoints], rtol, atol, max_iter)[0])


def _resonance_breakpoints(gap, f, air, lossy, s_max):
    """Points in s at and around the predicted slit resonances."""
    pts = [0.0, s_max]
    if not isinstance(gap, SlitGap):
        return pts
    k = float(air.k(f))
    w = gap.width
    d = gap.depth
    dv = float(air.delta_eff(f)) if lossy else 0.0
    slow = float(np.real(channel.k_s(w, f, air, "slit", lossy))) ** 2 - k**2
    for n in range(1, 400):
        # resonance: k_z d_eff = n pi, with k_z^2 = k_perp^2 + Re(k_s)^2 - k^2
        kz = n * np.pi / d
        kperp2 = kz**2 - slow
        for _ in range(3):
            kp = np.sqrt(max(kperp2, 1e-6 * k**2))
            delta = radiation.slit_end_correction(w, min(kp, 0.999 * k), "exact")
            kz = n * np.pi / (d + 2.0 * delta)
            kperp2 = kz**2 - slow
        if kperp2 >= k**2:
            break
        if kperp2 <= 0.0:
            continue
        kperp = np.sqrt(kperp2)
        q_inv = 2.0 * w / d * (kz / k) ** 2 + dv / w
        half = 0.5 * kz * q_inv * kz / kperp
        for m in (-30.0, -10.0, -3.0, -1.0, -0.3, 0.0, 0.3, 1.0, 3.0, 10.0, 30.0):
            kp = kperp + m * half
            if 0.0 < kp < k:
                sv = np.sqrt(1.0 - (kp / k) ** 2)
                if sv < s_max:
                    pts.append(sv)
    return pts


def _field_weight(s, s_max):
    """Share of the directions with along-slit fraction s that lie within max_angle."""
    if s_max >= 1.0:
        return np.ones_like(s)
    mu_m = np.sqrt(1.0 - s_max**2)
    r = np.sqrt(np.clip(1.0 - s**2, 0.0, None))
    ratio = np.where(r > mu_m, mu_m / np.where(r > 0, r, 1.0), 1.0)
    return np.where(r > mu_m, 1.0 - 2.0 / np.pi * np.arcsin(ratio), 0.0)


def _angles(max_angle):
    """(s_max, mu_min, sin^2 of the largest angle) for a limit `max_angle` in degrees."""
    if max_angle >= 90.0:
        return 1.0, 0.0, 1.0
    th = np.radians(max_angle)
    return float(np.sin(th)), float(np.cos(th)), float(np.sin(th)) ** 2


def _slit_breakpoints(gap, freqs, air, lossy, s_max):
    return [np.concatenate([_resonance_breakpoints(gap, fi, air, lossy, s_max), np.linspace(0.0, s_max, 9)])
            for fi in freqs]


def _no_array(gap):
    if isinstance(gap, SlitGap) and gap.pitch is not None:
        raise NotImplementedError("the diffuse field of a slit array needs a two-dimensional angle "
                                  "integral (the array depends on sx); use sigma for one direction")


def _open_area(gap) -> float:
    return gap.area if isinstance(gap, HoleGap) else gap.width


def leak_area(gap, f, air: Air = Air(), lossy: bool = True, max_angle: float = 90.0,
              level: str = "tl", rtol: float = 1e-4, **options):
    """Diffuse-field leak area tau_d x open area, by the angle integral.

    SlitGap with length None: m2 per metre of slit length. SlitGap with a
    length: m2 for that length. HoleGap: m2 per hole.
    max_angle < 90 gives field incidence (for example 78 degrees): the
    integral and the incident power both stop at that angle from the normal.
    """
    _no_array(gap)
    fa = np.asarray(f, float)
    fl = fa.ravel()
    s_max, mu_min, sin2 = _angles(max_angle)
    if isinstance(gap, HoleGap) and gap.pitch is None:
        # tau_d A = (2 / sin2) integral over mu = cos(theta) of sigma
        fun = lambda i, mu: levels.sigma(gap, fl[i], np.sqrt(1.0 - mu**2), air, lossy, level, **options)
        bps = [np.linspace(mu_min, 1.0, 5)] * fl.size
    else:
        # dOmega = ds dpsi; the share of psi within max_angle is _field_weight
        fun = lambda i, s: levels.sigma(gap, fl[i], s, air, lossy, level, **options) * _field_weight(s, s_max)
        bps = _slit_breakpoints(gap, fl, air, lossy, s_max)
    out = 2.0 * integrate_batch(fun, bps, rtol) / sin2
    if isinstance(gap, SlitGap) and gap.length is not None:
        out = out * gap.length
    out = out.reshape(fa.shape)
    return float(out) if out.ndim == 0 else out


def tau_diffuse(gap, f, air: Air = Air(), lossy: bool = True, max_angle: float = 90.0,
                level: str = "tl", rtol: float = 1e-4, **options):
    """Diffuse-field transmission coefficient: transmitted power over the power on the open area.

    sigma_d = 2 * integral_0^1 sigma(s) ds and tau_d = sigma_d / w for a slit.
    """
    la = leak_area(gap, f, air, lossy, max_angle, level, rtol, **options)
    if isinstance(gap, SlitGap) and gap.length is not None:
        la = la / gap.length
    return la / _open_area(gap)


def leak_area_channel(gap, f, air: Air = Air(), lossy: bool = True, rtol: float = 1e-4, **options):
    """Diffuse leak area from the channel form (level 1), no angle integral.

    A_leak = (4 pi / k^2) trace[4 R1 Y21^H R2 Y21], with R1, R2 the radiation
    resistances of the mouths and Y21 the transfer admittance from the blocked
    pressure on side 1 to the volume velocity out of side 2. Each term
    T = 4 R1 R2 |Y21|^2 lies between 0 and 1 and is the transmission factor of
    one radiation channel, so A_leak = (lambda^2 / pi) sum T.
    Hole: one channel. Slit: the channels are the wavenumbers k_y along the
    slit, and the trace per metre is integral dk_y / (2 pi), which gives
    A_leak = (4 / k) integral_0^1 T(s) ds per metre (2 / lambda channels per metre on each side).
    """
    _no_array(gap)
    fa = np.asarray(f, float)
    fl = fa.ravel()
    k = air.k(fl)

    def T(fi, s):
        y21, z1, z2 = transfer_admittance(gap, fi, s, air, lossy, **options)
        return 4.0 * z1.real * z2.real * np.abs(y21) ** 2

    if isinstance(gap, HoleGap):
        if gap.pitch is not None:
            raise NotImplementedError("channel form of a row of holes is not implemented")
        out = 4.0 * np.pi / k**2 * T(fl, 0.0)
    else:
        val = integrate_batch(lambda i, s: T(fl[i], s), _slit_breakpoints(gap, fl, air, lossy, 1.0), rtol)
        out = 4.0 / k * val * (gap.length if gap.length is not None else 1.0)
    out = np.asarray(out).reshape(fa.shape)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------- closed forms

def tau_diffuse_closed_form(width, depth, f, air: Air = Air(), lossy: bool = True, n_max: int | None = None):
    """Resonant part of tau_d of a long straight mid-wall slit (closed form).

    The same function as laws.tau_diffuse_law, which states the law and its range:
    tau_d = sum over n of G_n / [1 + (w_c,n / w)^2]. n_max is kept for old calls; the
    law sums every mode with X_n > 1.
    """
    from . import laws   # laws imports this module
    return laws.tau_diffuse_law(width, depth, f, air, lossy)


def critical_width(depth, f, n: int = 1, X=1.0, air: Air = Air()):
    """w_c,n = sqrt(delta_eff d / 2) X_n: wall loss equals radiation loss."""
    return np.sqrt(air.delta_eff(f) * np.asarray(depth, float) / 2.0) * np.asarray(X, float)


def attenuation_width(depth, f, air: Air = Air()):
    """w_att = (k d / 2) delta_eff. Below it |Im k_s| d > 1 and the standing wave dies."""
    return air.k(f) * np.asarray(depth, float) / 2.0 * air.delta_eff(f)
