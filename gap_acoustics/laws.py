"""Closed-form laws for a long, straight slit in the middle of a large wall.

The laws are asymptotes of the level-1 model. Each law states the range
where it holds. The studies in `studies/` test every law against the exact
model inside that range.

Symbols (SI units):
    w        slit width,  d  slit depth,  f  frequency
    k_s      wavenumber in the lossy slit (channel.k_s); Re(k_s) > k
    d_eff    d + 2 Delta, with Delta the end correction at the angle where mode n resonates
    X_n      Re(k_s) d_eff / (n pi). X_n = 1 at the n-th resonance at normal incidence.
             Without loss Re(k_s) = k, so X_n = f / f_n.
    w_c,n    sqrt(delta_eff d / 2) X_n: wall loss equals radiation loss
    w_att    (k d / 2) delta_eff: |Im k_s| d = 1 (thin-layer form)
    G_n      4 / [n X_n^2 sqrt(X_n^2 - 1)] for X_n > 1, else 0

Diffuse-field leak law (resonant part):
    tau_d = sum_n G_n / [1 + (w_c,n / w)^2]

Breach law. A gap of length L in a leaf of area S and transmission tau_leaf
reduces R by dR when the leak area per metre A_leak meets
    A_leak L = eps tau_leaf S,   eps = 10^(dR/10) - 1.
In each asymptotic regime A_leak = c w^p, which gives w = (eps tau_leaf S / (c L))^(1/p):
    "below"              f below f_1, no loss:   c = (2 lambda / pi) / d_eff^2,  p = 2
    "resonant_lossless"  f above f_1, no loss:   c = sum_n G_n,               p = 1
    "resonant_thin"      f above f_1, real air,  c = sum_n G_n / w_c,n^2,     p = 3
                         w_att << w << w_c
For a band, c and tau_leaf are band means, because the band R is the
logarithm of the band mean of tau.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from . import channel, radiation
from .air import Air
from .incidence import attenuation_width, critical_width

__all__ = [
    "MUCH", "FRICTION_RATIO", "ONSET", "SUB_RESONANT", "LOSS_FREE", "LAWS",
    "critical_width", "attenuation_width", "friction_width",
    "effective_depth", "X_n", "resonance_frequency", "critical_width_curve", "critical_width_at_resonance",
    "G_term", "G", "diffuse_terms", "tau_diffuse_law",
    "breach_epsilon", "leak_coefficient", "leak_area_law", "breach_width_law", "law_in_range",
]

# "a >> b" is read as a >= MUCH * b in every range check.
MUCH = 3.0
# Friction equals inertia in a slit at w = 2.25 delta_v (claim C4, border iii).
FRICTION_RATIO = 2.25
# Resonant laws hold for X_n >= ONSET. Closer to X_n = 1 the line width cuts the
# 1/sqrt(X_n^2 - 1) onset (claim C3 states its test range as 1.1 < X_1 < 1.4).
ONSET = 1.1
# The law "below" neglects the factor (x / sin x)^2, x = pi X_1. At X_1 = 1/3 this
# changes the breach width by 17 %, inside the 25 % criterion of claim C5.
SUB_RESONANT = 1.0 / 3.0
# Below f_1 the wall loss changes the breach width by about delta_v / w.
# The lossless law "below" applies to real air only for w >= LOSS_FREE delta_v (10 %).
LOSS_FREE = 10.0

LAWS = ("below", "resonant_lossless", "resonant_thin")
_POWER = {"below": 2, "resonant_lossless": 1, "resonant_thin": 3}


def friction_width(f, air: Air = Air()):
    """2.25 delta_v: below f_1, friction exceeds inertia in narrower slits."""
    return FRICTION_RATIO * air.delta_v(f)


# ---------------------------------------------------------------- resonance

def _re_ks(width, f, air, lossy):
    return np.real(channel.k_s(width, f, air, "slit", lossy))


def effective_depth(width, depth, f, n: int = 1, air: Air = Air(), lossy: bool = True):
    """d + 2 Delta, with Delta at the incidence angle where mode n resonates.

    At that angle k_z = n pi / d_eff and k_y^2 = Re(k_s)^2 - k_z^2, so
    k_perp^2 = k^2 - k_y^2. Below the resonance (X_n < 1) the angle is normal
    incidence, k_perp = k. Arrays broadcast.
    """
    w, d, f = np.broadcast_arrays(*(np.asarray(v, float) for v in (width, depth, f)))
    k = air.k(f)
    ks = _re_ks(w, f, air, lossy)
    deff = d.copy()
    for _ in range(8):
        kzn = n * np.pi / deff
        kperp = np.sqrt(np.clip(k**2 - ks**2 + kzn**2, (1e-3 * k) ** 2, k**2))
        deff = d + 2.0 * radiation.slit_end_correction(w, kperp)
    return deff


def X_n(width, depth, f, n: int = 1, air: Air = Air(), lossy: bool = True):
    """Re(k_s) d_eff / (n pi) (row A1 of the agreement). Without loss: f / f_n."""
    deff = effective_depth(width, depth, f, n, air, lossy)
    return _re_ks(width, f, air, lossy) * deff / (n * np.pi)


def resonance_frequency(width, depth, n: int = 1, air: Air = Air(), lossy: bool = True):
    """f_n: the frequency where X_n = 1, the n-th resonance at normal incidence."""
    def one(w, d):
        guess = n * air.c0 / (2.0 * d)
        # A very narrow lossy slit slows the wave so much that f_n falls far below the guess.
        return optimize.brentq(lambda f: float(X_n(w, d, f, n, air, lossy)) - 1.0,
                               1e-3 * guess, 2.0 * guess, xtol=1e-9 * guess)

    out = np.vectorize(one, otypes=[float])(width, depth)
    return float(out) if out.ndim == 0 else out


def critical_width_curve(depth, f, n: int = 1, air: Air = Air()):
    """The border w = w_c,n(w, f) in the (f, w) plane, where X_n depends on w.

    Solves w = sqrt(delta_eff d / 2) X_n(w, f) by iteration. Meaningful where X_n > 1.
    """
    d, f = np.broadcast_arrays(np.asarray(depth, float), np.asarray(f, float))
    scale = np.sqrt(air.delta_eff(f) * d / 2.0)
    w = scale * X_n(1e-3, d, f, n, air, lossy=False)
    for _ in range(50):
        new = scale * X_n(w, d, f, n, air, lossy=True)
        if np.all(np.abs(new / w - 1.0) < 1e-12):
            break
        w = new
    return new


def critical_width_at_resonance(depth, n: int = 1, air: Air = Air()):
    """w_c,n at the normal-incidence resonance of a slit of that width (X_n = 1)."""
    def one(d):
        w = np.sqrt(float(air.delta_eff(n * air.c0 / (2.0 * d))) * d / 2.0)
        for _ in range(50):
            f = resonance_frequency(w, d, n, air, lossy=True)
            new = np.sqrt(float(air.delta_eff(f)) * d / 2.0)
            if abs(new / w - 1.0) < 1e-12:
                break
            w = new
        return new

    out = np.vectorize(one, otypes=[float])(depth)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------- diffuse law

def G_term(X, n: int = 1):
    """4 / [n X^2 sqrt(X^2 - 1)] for X > 1, else 0."""
    X = np.asarray(X, float)
    above = X > 1.0
    Xs = np.where(above, X, 2.0)
    return np.where(above, 4.0 / (n * Xs**2 * np.sqrt(Xs**2 - 1.0)), 0.0)


def G(X1):
    """Lossless curve G(X_1) = sum_n G_n(X_1 / n). Its area per resonance is 4 in X_1."""
    X1 = np.asarray(X1, float)
    out = np.zeros_like(X1)
    for n in range(1, int(np.ceil(np.max(X1, initial=1.0))) + 1):
        out = out + G_term(X1 / n, n)
    return out


def diffuse_terms(width, depth, f, air: Air = Air(), lossy: bool = True):
    """Terms of the leak law, one row per mode n = 1 ... N.

    Returns a dict of arrays with shape (N,) + broadcast shape:
    n, X (X_n), G (G_n), wc (w_c,n), loss (1 / [1 + (w_c,n / w)^2], or 1 without loss).
    """
    w, d, f = np.broadcast_arrays(*(np.asarray(v, float) for v in (width, depth, f)))
    X1 = X_n(w, d, f, 1, air, lossy)
    N = max(1, int(np.ceil(np.max(X1, initial=1.0))) + 1)
    rows = {"n": [], "X": [], "G": [], "wc": [], "loss": []}
    scale = np.sqrt(air.delta_eff(f) * d / 2.0)
    for n in range(1, N + 1):
        X = X1 if n == 1 else X_n(w, d, f, n, air, lossy)
        wc = scale * X
        rows["n"].append(np.full(w.shape, n))
        rows["X"].append(X)
        rows["G"].append(G_term(X, n))
        rows["wc"].append(wc)
        rows["loss"].append(1.0 / (1.0 + (wc / w) ** 2) if lossy else np.ones(w.shape))
    return {key: np.stack(val) for key, val in rows.items()}


def tau_diffuse_law(width, depth, f, air: Air = Air(), lossy: bool = True):
    """Resonant part of tau_d (claim C3): sum_n G_n / [1 + (w_c,n / w)^2].

    Range: X_n >= ONSET for the modes that count, w >> w_att, k w < 0.5.
    """
    t = diffuse_terms(width, depth, f, air, lossy)
    out = np.sum(t["G"] * t["loss"], axis=0)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------- breach law

def breach_epsilon(dR: float = 1.0) -> float:
    """eps = 10^(dR/10) - 1: the leak power over the leaf power at a loss of dR dB."""
    return 10.0 ** (dR / 10.0) - 1.0


def leak_coefficient(law: str, width, depth, f, air: Air = Air()):
    """(c, p) of the asymptote A_leak = c w^p (leak area per metre of slit, m^2/m)."""
    if law == "below":
        deff = effective_depth(width, depth, f, 1, air, lossy=False)
        return 2.0 * air.wavelength(f) / np.pi / deff**2, 2
    if law == "resonant_lossless":
        t = diffuse_terms(width, depth, f, air, lossy=False)
        return np.sum(t["G"], axis=0), 1
    if law == "resonant_thin":
        t = diffuse_terms(width, depth, f, air, lossy=True)
        return np.sum(t["G"] / t["wc"] ** 2, axis=0), 3
    raise ValueError(f"law must be one of {LAWS}, got {law!r}")


def leak_area_law(law: str, width, depth, f, air: Air = Air()):
    """A_leak = c w^p of one asymptote, m^2 per metre of slit."""
    c, p = leak_coefficient(law, width, depth, f, air)
    return c * np.asarray(width, float) ** p


def breach_width_law(law: str, tau_leaf, area: float, length: float, depth: float, f,
                     air: Air = Air(), dR: float = 1.0):
    """Gap width at which a door loses dR dB, from one asymptote.

    f: the frequencies of one band (1-D). tau_leaf: the leaf transmission at
    those frequencies (or one value). The band means of c and tau_leaf enter
    w = (eps <tau_leaf> S / (<c> L))^(1/p). c depends weakly on w (through
    d_eff and Re(k_s)), so the width is found by iteration.
    Returns nan if <c> = 0 (a resonant law in a band below f_1).
    """
    f = np.atleast_1d(np.asarray(f, float))
    target = breach_epsilon(dR) * float(np.mean(np.broadcast_to(tau_leaf, f.shape))) * area / length
    p = _POWER[law]
    w = 1e-4
    for _ in range(100):
        c = float(np.mean(leak_coefficient(law, w, depth, f, air)[0]))
        if c <= 0.0:
            return float("nan")
        new = (target / c) ** (1.0 / p)
        if abs(new / w - 1.0) < 1e-12:
            return new
        w = new
    return w


def law_in_range(law: str, width: float, depth: float, f, air: Air = Air(), lossy: bool = True) -> bool:
    """True if `law` is inside its stated range for this width and all frequencies f.

    below:              X_1 <= SUB_RESONANT; with loss also w >= LOSS_FREE delta_v.
    resonant_lossless:  no loss; X_1 >= ONSET; no mode has ONSET > X_n >= 1.
    resonant_thin:      real air; the same onset rule; and, for each mode that
                        counts, MUCH w_att <= w <= w_c,n / MUCH (row A2).
    Every condition must hold at every frequency in f.
    """
    f = np.atleast_1d(np.asarray(f, float))
    if law == "below":
        ok = np.all(X_n(width, depth, f, 1, air, lossy) <= SUB_RESONANT)
        if lossy:
            ok = ok and np.all(width >= LOSS_FREE * air.delta_v(f))
        return bool(ok)
    if law not in LAWS:
        raise ValueError(f"law must be one of {LAWS}, got {law!r}")
    if (law == "resonant_lossless") == lossy:
        return False
    t = diffuse_terms(width, depth, f, air, lossy)
    if not np.all(t["X"][0] >= ONSET):
        return False
    if np.any((t["X"] >= 1.0) & (t["X"] < ONSET)):
        return False
    if law == "resonant_thin":
        counts = t["X"] >= ONSET
        if not np.all(width >= MUCH * attenuation_width(depth, f, air)):
            return False
        if not np.all(np.where(counts, width <= t["wc"] / MUCH, True)):
            return False
    return True
