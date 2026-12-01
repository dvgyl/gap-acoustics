"""The decibel budget of a side treatment in a gap (level 1, transmission line).

A side treatment is a groove, a comb of grooves, a pocket or any other closed
cavity that opens into the gap. It does not change the steady flow resistance
r of the gap or the widths of its two mouths. For one direction of incidence,
the insertion loss IL of such a treatment obeys an exact sum rule:

    integral from 0 to infinity of IL d(lambda) = B = (20 / ln 10) pi^2 c0 tau_0     (dB m)
    tau_0 = sum over cavities of C_i R_i (r - R_i) / r                              (s)

C_i is the compliance of cavity i at zero frequency, gamma V_i / (rho0 c0^2)
(isothermal), and R_i is the part of r between mouth 1 and cavity i. tau_0 is
the Elmore delay of the resistance-compliance ladder. Without viscosity r = 0,
so B = 0: a side cavity gains in some bands exactly what it loses in others.

The law does not hold for a change of r or of a mouth width: the integral then
diverges. If r and the mouths stay the same but the series inertance changes
by Delta L, tau_0 gains Delta L / r; `elmore_delay(gap, ref)` includes that term.

Main functions:
    flow_resistance(gap)              r, Pa s/m2 per metre of edge
    elmore_delay(gap, ref=None)       tau_0, s
    budget_db_m(gap, ref=None)        B, dB m
    insertion_loss(gap, ref, f, s)    IL at one angle, dB (any solver level)
    wavelength_integral(f, il)        integral of sampled IL over the wavelength, dB m
    il_integral(gap, ref, s, lossy)   full-axis integral with gain, loss and band parts
    audio_band_share(gap, ref, s)     the part of B between 20 Hz and 20 kHz
    diffuse_il_integral(gap, ref)     the same integral for the diffuse-field IL

`ref=None` means the same gap without its branches. Time convention exp(+i omega t).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import incidence, levels, network
from .air import Air
from .shapes import Branch, HoleGap, SlitGap

__all__ = [
    "DB_PER_NEPER", "Cavity", "ILIntegral",
    "flow_resistance", "series_inertance", "cavities", "elmore_delay", "budget_db_m",
    "branch_compliance", "insertion_loss", "wavelength_integral", "il_integral",
    "audio_band_share", "diffuse_insertion_loss", "diffuse_il_integral", "angle_mean_il_integral",
    "angle_spread_db",
]

DB_PER_NEPER = 20.0 / np.log(10.0)       # 8.686 dB per neper of amplitude
AUDIO_BAND = (20.0, 20000.0)
TERMINATIONS = ("wall", "duct")
_CHUNK = 65536                            # frequencies per call, to bound the memory


# ---------------------------------------------------------------- zero-frequency network

def _bare(gap: SlitGap) -> SlitGap:
    return replace(gap, branches=())


def _check_slit(gap) -> None:
    if not isinstance(gap, SlitGap):
        raise TypeError(f"the budget is defined for a SlitGap, not {type(gap).__name__}")
    if gap.pitch is not None:
        raise NotImplementedError("a slit array has a finite mouth resistance at zero frequency; "
                                  "the budget formulas here assume single mouths")


def flow_resistance(gap, air: Air = Air()) -> float:
    """Steady (Poiseuille) flow resistance: pressure difference over volume flow.

    SlitGap: sum of 12 mu l / w^3 over the segments, per metre of edge (Pa s/m2).
    HoleGap: 8 mu l / (pi a^4) (Pa s/m3). Mouths and junctions add no steady resistance.
    """
    if isinstance(gap, HoleGap):
        return float(8.0 * air.mu * gap.depth / (np.pi * gap.radius**4))
    return float(sum(12.0 * air.mu * s.depth / s.width**3 for s in gap.segments))


def _junction_lengths(gap: SlitGap) -> list[tuple[float, float]]:
    """(added length, narrow width) of each junction, with the same rule as network.gap_matrix."""
    out = []
    for i in range(1, len(gap.segments)):
        prev, seg = gap.segments[i - 1], gap.segments[i]
        given = gap.junctions[i - 1] if gap.junctions else None
        if given is not None or prev.width != seg.width:
            wn = min(prev.width, seg.width)
            dj = given if given is not None else network.junction_end_correction(wn, max(prev.width, seg.width), "exact")
            out.append((float(dj), wn))
    return out


def series_inertance(gap: SlitGap, air: Air = Air()) -> float:
    """Low-frequency series inertance of the gap without mouths, kg/m2 per metre of edge.

    Poiseuille flow gives (6/5) rho0 l / w per segment. Each junction adds rho0 Delta / w_narrow.
    """
    _check_slit(gap)
    seg = sum(1.2 * air.rho0 * s.depth / s.width for s in gap.segments)
    return float(seg + sum(air.rho0 * dj / wn for dj, wn in _junction_lengths(gap)))


@dataclass(frozen=True)
class Cavity:
    """One groove (or a point shunt of `count` grooves) at zero frequency.

    z  depth coordinate of the groove centre, m
    C  compliance, m2/Pa per metre of edge
    R  flow resistance between mouth 1 and the groove, Pa s/m2
    """

    z: float
    C: float
    R: float


def _resistance_at(gap: SlitGap, z: float, air: Air) -> float:
    """Flow resistance from mouth 1 to depth z."""
    out, z0 = 0.0, 0.0
    for s in gap.segments:
        part = min(max(z - z0, 0.0), s.depth)
        out += 12.0 * air.mu * part / s.width**3
        z0 += s.depth
    return out


def _zero_frequency_compliance(br: Branch, air: Air, lossy: bool, s: float) -> float:
    """Compliance of one groove at zero frequency.

    Lossy model: the groove is isothermal and the along-edge flow is blocked by
    friction, so C = gamma V / (rho0 c0^2) at every angle. Lossless model: C is
    adiabatic, V / (rho0 c0^2), times (1 - s^2) for a continuous groove.
    """
    vol = br.width * br.depth
    rc2 = air.rho0 * air.c0**2
    if lossy:
        return air.gamma * vol / rc2
    return vol / rc2 * ((1.0 - s * s) if br.continuous else 1.0)


def cavities(gap: SlitGap, air: Air = Air(), lossy: bool = True, s: float = 0.0) -> tuple[Cavity, ...]:
    """The cavities of the gap's branches, with their compliance and position in the ladder.

    A spaced comb gives one Cavity per groove. A point shunt gives one Cavity with
    `count` times the compliance of one groove.
    """
    _check_slit(gap)
    out = []
    for br in gap.branches:
        c = _zero_frequency_compliance(br, air, lossy, s)
        zs = br.centres(gap.depth)
        mult = br.count if br.spacing is None else 1
        for z in zs:
            out.append(Cavity(float(z), mult * c, _resistance_at(gap, z, air)))
    return tuple(out)


def _gap_self_delay(gap: SlitGap, air: Air) -> float:
    """Elmore delay of the gap's own distributed (isothermal) compliance, s."""
    r = flow_resistance(gap, air)
    out, Ra = 0.0, 0.0
    for s in gap.segments:
        rho = 12.0 * air.mu / s.width**3          # resistance per metre of depth
        Rb = Ra + rho * s.depth
        c = air.gamma * s.width / (air.rho0 * air.c0**2)
        out += c / (r * rho) * (r * (Rb**2 - Ra**2) / 2.0 - (Rb**3 - Ra**3) / 3.0)
        Ra = Rb
    return out


def _low_frequency_delay(gap: SlitGap, air: Air) -> float:
    """First-order delay of Y21 at zero frequency without the mouth terms: L/r + Elmore sum."""
    r = flow_resistance(gap, air)
    branches = sum(c.C * c.R * (r - c.R) / r for c in cavities(gap, air))
    return series_inertance(gap, air) / r + _gap_self_delay(gap, air) + branches


def _same_frame(gap: SlitGap, ref: SlitGap, air: Air) -> None:
    """Raise if ref and gap differ in r, mouth widths, mount or depth: the integral then diverges."""
    _check_slit(ref)
    r, r_ref = flow_resistance(gap, air), flow_resistance(ref, air)
    problems = []
    if abs(r - r_ref) > 1e-9 * r_ref:
        problems.append(f"flow resistance {r:.6g} against {r_ref:.6g}")
    for name, a, b in (("mouth 1", gap.segments[0].width, ref.segments[0].width),
                       ("mouth 2", gap.segments[-1].width, ref.segments[-1].width),
                       ("depth", gap.depth, ref.depth)):
        if abs(a - b) > 1e-12 * max(a, b):
            problems.append(f"{name} {a:.6g} against {b:.6g}")
    if gap.mount != ref.mount:
        problems.append(f"mount {gap.mount} against {ref.mount}")
    if problems:
        raise ValueError("the budget law needs the same flow resistance, mouths, mount and depth "
                         "(otherwise the integral diverges or tau_inf is not 0): " + "; ".join(problems))


def elmore_delay(gap: SlitGap, ref: SlitGap | None = None, air: Air = Air(), lossy: bool = True,
                 s: float = 0.0, termination: str = "wall") -> float:
    """tau_0: the delay that the treatment adds to Y21 at zero frequency, s.

    ref None: the treatment is the set of branches of `gap`, and
        tau_0 = sum over cavities of C_i Z_i, Z_i = R_L R_R / (R_L + R_R),
    with R_L = R_i and R_R = r - R_i for a gap in a wall (termination "wall"),
    or R_L = Z0 / w1 + R_i and R_R = Z0 / w2 + r - R_i for a duct with matched
    ends (termination "duct", normal incidence only). In the lossless model the
    wall value is 0 and the duct value uses the adiabatic compliance.

    ref given (wall, lossy only): tau_0 = T(gap) - T(ref), with T = L / r plus
    the Elmore delay of every compliance, the gap's own air included. This adds
    Delta L / r for a change of the series inertance. ref must have the same r,
    mouth widths, mount and depth.
    """
    _check_slit(gap)
    if termination not in TERMINATIONS:
        raise ValueError(f"termination must be one of {TERMINATIONS}, got {termination!r}")
    if ref is not None:
        if termination != "wall" or not lossy:
            raise ValueError("elmore_delay with a ref needs termination 'wall' and the lossy model")
        _same_frame(gap, ref, air)
        return _low_frequency_delay(gap, air) - _low_frequency_delay(ref, air)
    r = flow_resistance(gap, air) if lossy else 0.0
    cavs = cavities(gap, air, lossy, s)
    if not lossy:
        cavs = tuple(replace(c, R=0.0) for c in cavs)
    if termination == "duct":
        if s != 0.0:
            raise ValueError("the duct termination is defined for normal incidence (s = 0)")
        return _ladder_delay(cavs, r, air.Z0 / gap.segments[0].width, air.Z0 / gap.segments[-1].width)
    return _ladder_delay(cavs, r)


def _ladder_delay(cavs, r: float, z1: float = 0.0, z2: float = 0.0) -> float:
    """sum of C_i R_L R_R / (R_L + R_R), with R_L = z1 + R_i and R_R = z2 + r - R_i."""
    tau = 0.0
    for c in cavs:
        RL, RR = z1 + c.R, z2 + (r - c.R)
        if RL + RR > 0.0:
            tau += c.C * RL * RR / (RL + RR)
    return tau


def budget_db_m(gap: SlitGap, ref: SlitGap | None = None, air: Air = Air(), lossy: bool = True,
                s: float = 0.0, termination: str = "wall") -> float:
    """B = (20 / ln 10) pi^2 c0 tau_0, the integral of IL over the wavelength, dB m.

    Arguments as in `elmore_delay`. For a single cavity in a uniform gap at mid
    depth, B = 360 (nu / c0) l V / x^3 in real air.
    """
    return float(DB_PER_NEPER * np.pi**2 * air.c0 * elmore_delay(gap, ref, air, lossy, s, termination))


def branch_compliance(br: Branch, gap_width: float, f, s: float = 0.0, air: Air = Air(),
                      lossy: bool = True):
    """Effective compliance Im(Y) / omega of all `count` grooves of a branch at frequency f, m2/Pa.

    Divide by V / (rho0 c0^2) to compare with the adiabatic value. At f -> 0 the
    lossy model gives gamma (isothermal); in the audio band a millimetre groove
    gives about 1, times (1 - s^2) if it is continuous.
    """
    f = np.asarray(f, float)
    y = network.branch_admittance(br, gap_width, f, air.k(f) * s, air, lossy)
    return br.count * y.imag / air.omega(f)


# ---------------------------------------------------------------- insertion loss

def _duct_y21(gap: SlitGap, f, s, air: Air, lossy: bool):
    """Y21 of the gap as a section of a duct with matched (reflection-free) ends."""
    if np.any(np.asarray(s) != 0.0):
        raise ValueError("the duct termination is defined for normal incidence (s = 0)")
    T, scale = network.gap_matrix_scaled(gap, f, 0.0, air, lossy)
    z1, z2 = air.Z0 / gap.segments[0].width, air.Z0 / gap.segments[-1].width
    A, B, C, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]
    return np.exp(-scale) / (A * z2 + B + z1 * (C * z2 + D))


def _ln_abs_y21(gap, f, s, air, lossy, termination, options):
    """ln |Y21| on a 1-D frequency array, in chunks."""
    f, s = np.broadcast_arrays(np.atleast_1d(np.asarray(f, float)), np.asarray(s, float))
    out = np.empty(f.shape)
    flat_f, flat_s, flat_o = f.ravel(), s.ravel(), out.ravel()
    for i in range(0, flat_f.size, _CHUNK):
        fi, si = flat_f[i:i + _CHUNK], flat_s[i:i + _CHUNK]
        if termination == "duct":
            y = _duct_y21(gap, fi, si, air, lossy)
        else:
            y = incidence.transfer_admittance(gap, fi, si, air, lossy, **options)[0]
        a = np.abs(y)
        if not np.all(np.isfinite(a) & (a > 0.0)):
            raise FloatingPointError("Y21 underflowed or is not finite; narrow the frequency range")
        flat_o[i:i + _CHUNK] = np.log(a)
    return out


def insertion_loss(gap, ref=None, f=1000.0, s=0.0, air: Air = Air(), lossy: bool = True,
                   level: str = "tl", termination: str = "wall", **options):
    """Insertion loss of the treatment for one plane wave: -20 log10 |Y21(gap) / Y21(ref)|, dB.

    Positive IL means that the treated gap transmits less. ref None: the same gap
    without branches. level "tl" uses the transfer admittance of level 1. Any other
    level uses 10 log10(sigma(ref) / sigma(gap)), which is the same quantity when
    the two gaps have the same mouths. termination "duct" (level 1 only) puts the
    gap between two matched duct ends instead of in a wall.
    """
    if ref is None:
        ref = _bare(gap)
    shape = np.broadcast(np.asarray(f), np.asarray(s)).shape
    if level == "tl":
        il = -DB_PER_NEPER * (_ln_abs_y21(gap, f, s, air, lossy, termination, options)
                              - _ln_abs_y21(ref, f, s, air, lossy, termination, options))
    else:
        if termination != "wall":
            raise ValueError("termination 'duct' is available at level 'tl' only")
        il = 10.0 * np.log10(np.asarray(levels.sigma(ref, f, s, air, lossy, level, **options), float)
                             / np.asarray(levels.sigma(gap, f, s, air, lossy, level, **options), float))
    il = np.reshape(il, shape)
    return float(il) if il.ndim == 0 else il


def wavelength_integral(f, il, air: Air = Air()) -> float:
    """Integral of sampled IL over the wavelength, dB m.

    f must increase. The rule is the trapezoid in ln f of IL c0 / f, because
    d(lambda) = -lambda d(ln f). Use it for IL from any solver level, for example
    150 log-spaced points from 50 Hz to 20 kHz at level 3.
    """
    f = np.asarray(f, float)
    il = np.asarray(il, float)
    if f.ndim != 1 or np.any(np.diff(f) <= 0.0):
        raise ValueError("f must be a one-dimensional increasing array")
    return float(np.trapezoid(il * air.c0 / f, np.log(f)))


@dataclass(frozen=True)
class ILIntegral:
    """Result of `il_integral`. All areas in dB m.

    total   integral of IL d(lambda) over [f_min, f_max]
    gain    integral of max(IL, 0): the gain area
    loss    integral of min(IL, 0): the loss area (negative)
    budget  B predicted by `budget_db_m` for the same model (0 when lossless)
    parts   one dict per range between consecutive `edges`: f_lo, f_hi (Hz), total, gain, loss
    """

    total: float
    gain: float
    loss: float
    budget: float
    parts: tuple[dict, ...]
    f_min: float
    f_max: float
    n: int

    def as_dict(self) -> dict:
        return {"total": self.total, "gain": self.gain, "loss": self.loss, "budget": self.budget,
                "parts": list(self.parts), "f_min": self.f_min, "f_max": self.f_max, "n": self.n}


def _grid(f_min, f_max, n, edges):
    lf = np.linspace(np.log(f_min), np.log(f_max), n)
    inner = [np.log(e) for e in edges if f_min < e < f_max]
    return np.unique(np.concatenate([lf, inner]))


def il_integral(gap: SlitGap, ref: SlitGap | None = None, s: float = 0.0, lossy: bool = True,
                air: Air = Air(), f_min: float = 1e-2, f_max: float = 3e7, n: int = 400001,
                edges=AUDIO_BAND, termination: str = "wall", **options) -> ILIntegral:
    """Integral of IL d(lambda) at one angle on n log-spaced frequencies (level 1).

    The default range 0.01 Hz to 30 MHz holds the whole axis for door gaps: the
    parts outside it are below 1e-4 dB m in the cases tested. `edges` (Hz) split
    the axis into parts, by default below 20 Hz, 20 Hz to 20 kHz, above 20 kHz.
    ref None: the same gap without branches. ref must have the same r, mouths,
    mount and depth; otherwise the integral diverges (ValueError).
    """
    _check_slit(gap)
    ref = _bare(gap) if ref is None else ref
    _check_slit(ref)
    if _bare(gap) == _bare(ref):            # the two differ only in their branches
        budget = (budget_db_m(gap, None, air, lossy, s, termination)
                  - budget_db_m(ref, None, air, lossy, s, termination))
    elif termination == "wall" and lossy:
        budget = budget_db_m(gap, ref, air)  # raises unless r, mouths, mount and depth agree
    else:
        raise ValueError("a ref that differs in more than its branches needs termination 'wall' "
                         "and the lossy model (without loss r = 0 and the integral diverges)")
    lf = _grid(f_min, f_max, n, edges)
    f = np.exp(lf)
    il = insertion_loss(gap, ref, f, s, air, lossy, "tl", termination, **options)
    w = air.c0 / f
    cols = (il * w, np.clip(il, 0.0, None) * w, np.clip(il, None, 0.0) * w)
    cum = [np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(lf))]) for c in cols]
    cuts = [0] + [int(np.searchsorted(lf, np.log(e))) for e in edges if f_min < e < f_max] + [lf.size - 1]
    parts = tuple({"f_lo": float(f[a]), "f_hi": float(f[b]),
                   "total": float(cum[0][b] - cum[0][a]),
                   "gain": float(cum[1][b] - cum[1][a]),
                   "loss": float(cum[2][b] - cum[2][a])} for a, b in zip(cuts[:-1], cuts[1:]))
    return ILIntegral(float(cum[0][-1]), float(cum[1][-1]), float(cum[2][-1]), budget, parts,
                      float(f[0]), float(f[-1]), int(f.size))


def audio_band_share(gap: SlitGap, ref: SlitGap | None = None, s: float = 0.0, air: Air = Air(),
                     band=AUDIO_BAND, f_min: float = 1e-5, n: int = 524041, **kwargs) -> dict:
    """How much of the budget lies in the audio band (real air, one angle).

    B uses the isothermal compliance, which holds only far below the audio band.
    Returns B, the numerical integral and its parts below, in and above `band`
    (dB m), the share in_band / B, and B_adiabatic: the budget with the
    adiabatic compliance V / (rho0 c0^2), times (1 - s^2) for a continuous groove.
    B_adiabatic sets the corner frequency in the band; it is a guide, not a sum rule.
    The default f_min = 1e-5 Hz (42 000 points per decade) keeps the part below
    f_min under 1e-3 dB m for a 0.05 mm gap.
    """
    ref = _bare(gap) if ref is None else ref
    if _bare(gap) != _bare(ref):
        raise ValueError("audio_band_share needs a ref that differs from gap only in its branches")
    res = il_integral(gap, ref, s, True, air, f_min=f_min, n=n, edges=band, **kwargs)
    below, inside, above = (p["total"] for p in res.parts)
    r = flow_resistance(gap, air)
    tau_ad = (_ladder_delay(cavities(gap, air, False, s), r) - _ladder_delay(cavities(ref, air, False, s), r))
    return {"B": res.budget, "integral": res.total, "below": below, "in_band": inside, "above": above,
            "share_in_band": inside / res.budget if res.budget else float("nan"),
            "B_adiabatic": float(DB_PER_NEPER * np.pi**2 * air.c0 * tau_ad), "band": tuple(band),
            "f_min": res.f_min, "f_max": res.f_max, "n": res.n}


# ---------------------------------------------------------------- diffuse field

def diffuse_insertion_loss(gap, ref=None, f=1000.0, air: Air = Air(), lossy: bool = True,
                           rtol: float = 3e-4, **options):
    """Diffuse-field insertion loss 10 log10(A_leak(ref) / A_leak(gap)), dB (level 1 angle integral)."""
    if ref is None:
        ref = _bare(gap)
    a_ref = incidence.leak_area(ref, f, air, lossy, rtol=rtol, **options)
    a_gap = incidence.leak_area(gap, f, air, lossy, rtol=rtol, **options)
    return 10.0 * np.log10(np.asarray(a_ref) / np.asarray(a_gap))


def diffuse_il_integral(gap, ref=None, air: Air = Air(), lossy: bool = True, f_min: float = 20.0,
                        f_max: float = 60e3, n: int = 1500, rtol: float = 3e-4, **options) -> dict:
    """Integral of the diffuse-field IL over the wavelength, f_min to f_max, dB m.

    The one-angle law gives "integral <= B" for the diffuse field only where the
    bare gap transmits the same at every angle (the friction regime), by Jensen's
    inequality. Check that with `angle_spread_db`.
    """
    f = np.exp(np.linspace(np.log(f_min), np.log(f_max), n))
    il = np.asarray(diffuse_insertion_loss(gap, ref, f, air, lossy, rtol, **options), float)
    w = air.c0 / f
    lf = np.log(f)
    return {"total": float(np.trapezoid(il * w, lf)),
            "gain": float(np.trapezoid(np.clip(il, 0.0, None) * w, lf)),
            "loss": float(np.trapezoid(np.clip(il, None, 0.0) * w, lf)),
            "f_min": f_min, "f_max": f_max, "n": n, "rtol": rtol}


def angle_mean_il_integral(gap, ref=None, air: Air = Air(), lossy: bool = True, f_min: float = 20.0,
                           f_max: float = 60e3, n: int = 1500, n_angles: int = 64) -> float:
    """Mean over the angle (uniform in s, as in the diffuse field) of the one-angle integral, dB m.

    Same frequency grid as `diffuse_il_integral`. If the bare gap transmits the
    same at every angle, Jensen's inequality gives diffuse integral <= this value.
    """
    if ref is None:
        ref = _bare(gap)
    x, wt = np.polynomial.legendre.leggauss(n_angles)
    s, wt = 0.5 * (x + 1.0), 0.5 * wt
    f = np.exp(np.linspace(np.log(f_min), np.log(f_max), n))
    il = insertion_loss(gap, ref, f[:, None], s[None, :], air, lossy)
    return wavelength_integral(f, il @ wt, air)


def angle_spread_db(gap, f, air: Air = Air(), lossy: bool = True, s=None):
    """Spread of the bare transmission over the angle: 10 log10(max_s sigma / min_s sigma), dB.

    s defaults to 0, 0.1, ..., 0.9, 0.95, 0.99. A small spread at every frequency
    marks the friction regime, where the diffuse-field bound holds.
    """
    s = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]) if s is None else np.asarray(s, float)
    f = np.atleast_1d(np.asarray(f, float))
    sig = incidence.sigma_tl(gap, f[:, None], s[None, :], air, lossy)
    out = 10.0 * np.log10(sig.max(axis=1) / sig.min(axis=1))
    return out
