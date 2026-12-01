"""The decibel budget of an open channel for any termination (level 1).

An opening joins two spaces. Each mouth radiates into a large wall (one
opening), into an array of equal openings (a slotted panel), or into a duct.
Compare a treated opening with a reference opening that has the same transfer
admittance at zero frequency, Y21(0) = 1 / (r + 2 Z_inf), and the same
shortest path. For one plane wave, IL = -20 log10 |h| with
h = Y21(treated) / Y21(reference) obeys

    integral from 0 to infinity of IL d(lambda) = (20 / ln 10) pi^2 c0 (tau_0 - sum of tau_n)

tau_0, the static delay, is the first-order term of ln(1/h) at zero frequency.
For a ladder of resistances, inertances and compliances it is

    tau_0 = [Delta L + sum over cavities of C_i (Z_inf + R_i)(Z_inf + r - R_i)] / (r + 2 Z_inf)

R_i is the flow resistance between mouth 1 and cavity i, and C_i is the
cavity compliance at zero frequency: gamma V / (rho0 c0^2) in real air
(isothermal), V / (rho0 c0^2) in ideal air (adiabatic). Z_inf is the mouth
resistance at zero frequency: rho0 c0 / (A cos theta) for an array with the
wall area A per opening at the angle theta (the projected area), rho0 c0 / A
for a duct of cross-section A, and 0 for one opening in a large wall.
tau_n = 4 |Im omega_n| / |omega_n|^2 for each mirror pair of zeros of the
treated Y21 in the causal half-plane (2 |Im omega_n| / |omega_n|^2 for a zero
on the imaginary axis). One path gives no zeros; two paths can.

One cavity of volume V at the point of equal resistance (xi = 1/2) gives

    B = prefactor (V / A) (1 + Pi),   Pi = r A cos(theta) / (2 rho0 c0),

with the prefactor (20 / ln 10) pi^2 gamma / 2: 60.0 dB m in real air (zero
frequency, isothermal) and 42.9 dB m in ideal air (adiabatic). At any other
xi the bracket loses (1 - 2 xi)^2 Pi^2 / (1 + Pi).

Openings: SlitGap (one slit, or an array with SlitGap.pitch), HoleGap,
TubeHole (a round hole with closed side tubes) and Paths (channels in
parallel between two slit mouths). `area` puts a single opening in a duct of
that cross-section (m for a slit, m2 for a hole) with reflection-free ends.

Main functions:
    static_delay(gap, ref, area, s, sx)          tau_0, s
    budget_general_db_m(gap, ref, area, s, sx)   B = (20 / ln 10) pi^2 c0 tau_0, dB m
    one_cavity_budget_db_m(V, r, area, xi)       the closed form above, dB m
    insertion_loss_general(gap, ref, f, ...)     IL for one plane wave, dB
    il_integral_general(gap, ref, f, ...)        integral of IL d(lambda) with gain, loss and band parts
    two_path_zero_sum(paths)                     sum of tau_n for two lossless uniform channels

Time convention exp(+i omega t); the causal half-plane is Im omega < 0.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import optimize, special

from . import budget as bd
from . import channel, network, radiation
from .air import Air
from .shapes import HoleGap, SlitGap

__all__ = [
    "DB_PER_NEPER", "AUDIO_BAND", "SideTube", "TubeHole", "Paths", "LowFrequency",
    "prefactor_db_m", "wall_resistance", "pi_number", "one_cavity_budget_db_m",
    "zero_frequency_resistance", "low_frequency", "static_delay", "budget_general_db_m",
    "default_reference", "single_channel_reference",
    "array_orders", "array_mouth_impedance", "strip_impedance", "mouth_impedances",
    "side_tube_admittance", "loaded_y21", "insertion_loss_general", "log_grid", "il_integral_general",
    "two_path_zero_sum",
]

DB_PER_NEPER = bd.DB_PER_NEPER
AUDIO_BAND = (20.0, 20000.0)
F_EXACT = 2e5             # Hz: the array sum keeps every order that propagates below this frequency
_EXTRA_ORDERS = 64        # evanescent orders kept in the sum before the analytic rest
_ELEMENTS = 4_000_000     # frequencies x orders per call, to bound the memory
_CHUNK = 65536            # frequencies per call of the network


# ---------------------------------------------------------------- openings

@dataclass(frozen=True)
class SideTube:
    """`count` closed side tubes of `radius` and `length` at the fraction `position` of the hole depth."""

    radius: float
    length: float
    position: float = 0.5
    count: int = 1

    def __post_init__(self) -> None:
        if not (self.radius > 0.0 and self.length > 0.0):
            raise ValueError("SideTube.radius and SideTube.length must be positive")
        if not 0.0 <= self.position <= 1.0:
            raise ValueError("SideTube.position is a fraction of the hole depth")
        if int(self.count) != self.count or self.count < 1:
            raise ValueError("SideTube.count must be a positive integer")


@dataclass(frozen=True)
class TubeHole:
    """A round hole with closed side tubes. Each tube opens into the hole wall (a point shunt)."""

    hole: HoleGap
    tubes: tuple[SideTube, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tubes", tuple(self.tubes))


@dataclass(frozen=True)
class Paths:
    """Channels in parallel between two equal slit mouths of width `mouth` (per metre of length).

    channels  SlitGaps; only their segments and branches are used.
    pitch     None: one opening in a large wall. Otherwise the opening is one of
              an array with this pitch; pitch = mouth is a duct of width `mouth`.

    In a wall the mouths are uniform-velocity strips (`strip_impedance`), which is
    positive-real at every frequency.
    """

    channels: tuple[SlitGap, ...]
    mouth: float
    pitch: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "channels", tuple(self.channels))
        if not self.channels:
            raise ValueError("Paths needs at least one channel")
        if self.pitch is not None and self.pitch < self.mouth:
            raise ValueError("Paths.pitch must be at least the mouth width")

    @property
    def depth(self) -> float:
        """The shortest path between the mouths."""
        return min(c.depth for c in self.channels)


def default_reference(opening):
    """The same opening without its side cavities. Paths need an explicit reference."""
    if isinstance(opening, SlitGap):
        return replace(opening, branches=())
    if isinstance(opening, TubeHole):
        return replace(opening, tubes=())
    if isinstance(opening, HoleGap):
        return opening
    raise ValueError(f"give a reference for {type(opening).__name__}")


def _slit_pitch(opening) -> float | None:
    """Pitch of a slit array, or None. A row of holes has no zero-frequency resistance."""
    if isinstance(opening, (SlitGap, Paths)):
        return opening.pitch
    return None


def _hole(opening) -> HoleGap:
    return opening.hole if isinstance(opening, TubeHole) else opening


def _frame(opening, area):
    """What sets the mouth impedances. Two openings with the same frame share them."""
    if isinstance(opening, SlitGap):
        return ("slit", opening.segments[0].width, opening.segments[-1].width, opening.mount, opening.pitch, area)
    if isinstance(opening, Paths):
        return ("paths", opening.mouth, opening.pitch, area)
    h = _hole(opening)
    return ("hole", h.radius, h.pitch, h.mount, h.offset, area)


def _check_termination(opening, area, s, sx) -> None:
    if area is not None:
        if _slit_pitch(opening) is not None:
            raise ValueError("an array has the wall area of its pitch; do not give `area`")
        if s != 0.0 or sx != 0.0:
            raise ValueError("a duct termination (`area`) is defined for normal incidence")
        if isinstance(opening, SlitGap) and opening.mount != "mid":
            raise ValueError("a duct termination needs mount 'mid'")
        if isinstance(opening, (HoleGap, TubeHole)) and (_hole(opening).pitch is not None or _hole(opening).mount != "mid"):
            raise ValueError("a duct termination needs one hole with mount 'mid'")
    if sx != 0.0 and _slit_pitch(opening) is None:
        raise ValueError("sx is defined only for a slit array (SlitGap or Paths with a pitch)")
    if s * s + sx * sx >= 1.0:
        raise ValueError("s^2 + sx^2 must be below 1")


# ---------------------------------------------------------------- closed forms

def prefactor_db_m(air: Air = Air(), lossy: bool = True) -> float:
    """(20 / ln 10) pi^2 gamma / 2: B per unit of V / A for one cavity at xi = 1/2 and Pi = 0.

    lossy True: compliance at zero frequency (isothermal), 60.0 dB m for air.
    lossy False: adiabatic compliance (ideal air), 42.9 dB m.
    """
    g = air.gamma if lossy else 1.0
    return float(DB_PER_NEPER * np.pi**2 * g / 2.0)


def wall_resistance(area, cos_theta: float = 1.0, air: Air = Air()) -> float:
    """Z_inf = rho0 c0 / (A cos theta). area None or inf (one opening in a wall) gives 0."""
    if area is None or np.isinf(area):
        return 0.0
    return float(air.Z0 / (area * cos_theta))


def pi_number(r: float, area, cos_theta: float = 1.0, air: Air = Air()) -> float:
    """Pi = r A cos(theta) / (2 rho0 c0): flow resistance over the wave resistance of the wall area."""
    if area is None or np.isinf(area):
        return float("inf")
    return float(r * area * cos_theta / (2.0 * air.Z0))


def one_cavity_budget_db_m(volume: float, r: float, area=None, xi: float = 0.5, cos_theta: float = 1.0,
                           air: Air = Air(), lossy: bool = True) -> float:
    """B of one cavity of volume V at the fraction xi of r (closed form), dB m.

    tau_0 = C [(r + 2Z) / 4 - (1/2 - xi)^2 r^2 / (r + 2Z)], Z = rho0 c0 / (A cos theta).
    At xi = 1/2 this is prefactor (V / A cos theta) (1 + Pi). lossy False sets r = 0
    and uses the adiabatic compliance.
    """
    rc2 = air.rho0 * air.c0**2
    C = (air.gamma if lossy else 1.0) * volume / rc2
    R = r if lossy else 0.0
    z = wall_resistance(area, cos_theta, air)
    tot = R + 2.0 * z
    if tot == 0.0:
        return 0.0
    tau = C * (tot / 4.0 - (0.5 - xi) ** 2 * R**2 / tot)
    return float(DB_PER_NEPER * np.pi**2 * air.c0 * tau)


def zero_frequency_resistance(opening, area=None, s: float = 0.0, sx: float = 0.0, air: Air = Air()) -> float:
    """Z_inf: the resistance of each mouth at zero frequency (Pa s/m2 per metre, or Pa s/m3).

    Slit array: rho0 c0 / (pitch cos theta), cos theta = sqrt(1 - s^2 - sx^2).
    Duct (`area`): rho0 c0 / area. One opening or a row of holes in a wall: 0.
    """
    _check_termination(opening, area, s, sx)
    p = _slit_pitch(opening)
    if p is not None:
        return wall_resistance(p, float(np.sqrt(1.0 - s * s - sx * sx)), air)
    return wall_resistance(area, 1.0, air)


# ---------------------------------------------------------------- zero-frequency network

@dataclass(frozen=True)
class LowFrequency:
    """Chain matrix to first order at zero frequency, with p = i omega:

        T = [[1 + p A1, B0 + p B1], [p C1, 1 + p D1]]

    B0 is the flow resistance, C1 the total compliance. A passive network without
    a shunt conductance has this form.
    """

    A1: float = 0.0
    B0: float = 0.0
    B1: float = 0.0
    C1: float = 0.0
    D1: float = 0.0

    def then(self, o: "LowFrequency") -> "LowFrequency":
        """This network followed by `o` (the matrix product)."""
        return LowFrequency(A1=self.A1 + o.A1 + self.B0 * o.C1,
                            B0=self.B0 + o.B0,
                            B1=self.A1 * o.B0 + o.B1 + self.B1 + self.B0 * o.D1,
                            C1=self.C1 + o.C1,
                            D1=self.C1 * o.B0 + self.D1 + o.D1)

    def parallel(self, o: "LowFrequency") -> "LowFrequency":
        """This network and `o` between the same two ports (the admittance matrices add)."""
        S = self.B0 + o.B0
        if S > 0.0:
            return LowFrequency(A1=(self.A1 * o.B0 + o.A1 * self.B0) / S,
                                B0=self.B0 * o.B0 / S,
                                B1=(self.B1 * o.B0**2 + o.B1 * self.B0**2) / S**2,
                                C1=self.C1 + o.C1,
                                D1=(self.D1 * o.B0 + o.D1 * self.B0) / S)
        # Both lossless: A and D are even in p, so A1 = D1 = 0, and the inertances combine in parallel.
        if any(abs(v) > 0.0 for v in (self.A1, self.D1, o.A1, o.D1)):
            raise ValueError("a network without resistance must have A1 = D1 = 0")
        return LowFrequency(B1=self.B1 * o.B1 / (self.B1 + o.B1), C1=self.C1 + o.C1)

    def resistance(self, z1: float, z2: float) -> float:
        """1 / Y21 at zero frequency with the mouth resistances z1, z2."""
        return self.B0 + z1 + z2

    def first_order(self, z1: float, z2: float) -> float:
        """Coefficient of p in 1 / Y21, without the mouth inertances (they cancel in h)."""
        return self.A1 * z2 + self.B1 + z1 * self.C1 * z2 + z1 * self.D1


def _line(size: float, shape: str, length: float, air: Air, lossy: bool, s: float = 0.0) -> LowFrequency:
    """A uniform channel. Real air: Poiseuille resistance and inertance, isothermal compliance.

    A1 = D1 = r c l^2 / 2, B0 = r l, B1 = m l + r^2 c l^3 / 6, C1 = c l (per metre r, m, c).
    Ideal air: r = 0, m = rho0 / area, c = area (1 - s^2) / (rho0 c0^2) for a slit at along-slit fraction s.
    """
    area = float(channel.area(size, shape))
    rc2 = air.rho0 * air.c0**2
    if lossy:
        z = complex(channel.low_frequency_series_impedance(size, 1.0, air, shape))
        r, m = z.real, z.imag / float(air.omega(1.0))
        c = air.gamma * area / rc2
    else:
        r, m = 0.0, air.rho0 / area
        c = area * ((1.0 - s * s) if shape == "slit" else 1.0) / rc2
    a = r * c * length**2 / 2.0
    return LowFrequency(A1=a, B0=r * length, B1=m * length + r * r * c * length**3 / 6.0, C1=c * length, D1=a)


def _slit_low_frequency(gap: SlitGap, air: Air, lossy: bool, s: float) -> LowFrequency:
    """The ladder of a SlitGap: segments, junction inertances, and one shunt per groove."""
    cavs = sorted(bd.cavities(replace(gap, pitch=None, mount="mid"), air, lossy, s), key=lambda c: c.z)
    out = LowFrequency()
    z0, k = 0.0, 0
    for i, seg in enumerate(gap.segments):
        if i > 0:
            prev = gap.segments[i - 1]
            given = gap.junctions[i - 1] if gap.junctions else None
            if given is not None or prev.width != seg.width:
                wn, ww = min(prev.width, seg.width), max(prev.width, seg.width)
                dj = given if given is not None else network.junction_end_correction(wn, ww, "exact")
                out = out.then(LowFrequency(B1=air.rho0 * dj / wn))
        z_end = z0 + seg.depth
        last = i == len(gap.segments) - 1
        z = z0
        while k < len(cavs) and (cavs[k].z < z_end or (last and cavs[k].z <= z_end * (1.0 + 1e-12))):
            zc = min(max(cavs[k].z, z), z_end)
            if zc > z:
                out = out.then(_line(seg.width, "slit", zc - z, air, lossy, s))
            out = out.then(LowFrequency(C1=cavs[k].C))
            z, k = zc, k + 1
        if z_end > z:
            out = out.then(_line(seg.width, "slit", z_end - z, air, lossy, s))
        z0 = z_end
    return out


def _tube_volume_compliance(t: SideTube, air: Air, lossy: bool) -> float:
    return t.count * (air.gamma if lossy else 1.0) * np.pi * t.radius**2 * t.length / (air.rho0 * air.c0**2)


def _tube_hole_low_frequency(th: TubeHole, air: Air, lossy: bool) -> LowFrequency:
    a, d = th.hole.radius, th.hole.depth
    out, z = LowFrequency(), 0.0
    for t in sorted(th.tubes, key=lambda t: t.position):
        zt = t.position * d
        if zt > z:
            out = out.then(_line(a, "tube", zt - z, air, lossy))
        out = out.then(LowFrequency(C1=_tube_volume_compliance(t, air, lossy)))
        z = max(z, zt)
    if d > z:
        out = out.then(_line(a, "tube", d - z, air, lossy))
    return out


def low_frequency(opening, air: Air = Air(), lossy: bool = True, s: float = 0.0) -> LowFrequency:
    """The first-order chain matrix of the opening between its mouths (no mouth impedances)."""
    if isinstance(opening, SlitGap):
        return _slit_low_frequency(opening, air, lossy, s)
    if isinstance(opening, TubeHole):
        return _tube_hole_low_frequency(opening, air, lossy)
    if isinstance(opening, HoleGap):
        return _tube_hole_low_frequency(TubeHole(opening), air, lossy)
    if isinstance(opening, Paths):
        out = None
        for c in opening.channels:
            lf = _slit_low_frequency(c, air, lossy, s)
            out = lf if out is None else out.parallel(lf)
        return out
    raise TypeError(f"no low-frequency model for {type(opening).__name__}")


def static_delay(gap, ref=None, area=None, s: float = 0.0, sx: float = 0.0, air: Air = Air(),
                 lossy: bool = True) -> float:
    """tau_0: the delay that the treatment adds to Y21 at zero frequency, s.

    tau_0 = [first-order term of 1/Y21 (treated) - same (reference)] / (r + 2 Z_inf).
    The mouth inertances cancel. ref None: `default_reference(gap)`. The two must have
    the same Y21(0), otherwise the integral of IL diverges (ValueError). In ideal air
    with Z_inf = 0 they must also have the same inertance; tau_0 is then 0.
    """
    ref = default_reference(gap) if ref is None else ref
    if _frame(gap, area) != _frame(ref, area):
        raise ValueError("the treated and the reference opening must have the same mouths")
    z = zero_frequency_resistance(gap, area, s, sx, air)
    lt, lr = low_frequency(gap, air, lossy, s), low_frequency(ref, air, lossy, s)
    Rt, Rr = lt.resistance(z, z), lr.resistance(z, z)
    if abs(Rt - Rr) > 1e-9 * max(Rt, Rr):
        raise ValueError(f"Y21(0) differs: 1/Y21(0) = {Rt:.6g} against {Rr:.6g}; the integral diverges")
    nt, nr = lt.first_order(z, z), lr.first_order(z, z)
    if Rt == 0.0:
        if abs(nt - nr) <= 1e-9 * max(abs(nt), abs(nr)):
            return 0.0
        raise ValueError("without resistance (ideal air, no mouth resistance) the reference needs the "
                         f"same inertance: {nt:.6g} against {nr:.6g}; the integral diverges")
    return float((nt - nr) / Rt)


def budget_general_db_m(gap, ref=None, area=None, s: float = 0.0, sx: float = 0.0, air: Air = Air(),
                        lossy: bool = True) -> float:
    """B = (20 / ln 10) pi^2 c0 tau_0 (dB m). Arguments as in `static_delay`."""
    return float(DB_PER_NEPER * np.pi**2 * air.c0 * static_delay(gap, ref, area, s, sx, air, lossy))


def single_channel_reference(paths: Paths, air: Air = Air(), lossy: bool = True) -> Paths:
    """One uniform channel along the shortest path with the same Y21(0) as `paths`.

    Real air: the same flow resistance r. Ideal air: the same inertance (needed when
    Z_inf = 0). The mouths stay the same.
    """
    lf = low_frequency(paths, air, lossy)
    d = paths.depth
    if lossy:
        w = (12.0 * air.mu * d / lf.B0) ** (1.0 / 3.0)
    else:
        w = air.rho0 * d / lf.B1
    return Paths((SlitGap.straight(w, d),), paths.mouth, paths.pitch)


# ---------------------------------------------------------------- mouth impedances

def array_orders(pitch: float, f_exact: float = F_EXACT, air: Air = Air()) -> int:
    """Orders |n| <= N of the array sum: all that propagate below f_exact, plus 64 evanescent ones."""
    return int(np.ceil(pitch * f_exact / air.c0)) + _EXTRA_ORDERS


def _tail_integral(xc: float) -> float:
    """integral from xc to infinity of sin^2(x) / x^3 dx."""
    _, ci = special.sici(2.0 * xc)
    return float(np.sin(xc) ** 2 / (2.0 * xc**2) + np.sin(2.0 * xc) / (2.0 * xc) - ci)


def array_mouth_impedance(width: float, pitch: float, f, s: float = 0.0, sx: float = 0.0, air: Air = Air(),
                          n_orders: int | None = None):
    """Mouth impedance of one slit in an array (per metre), with the rest of the order sum.

    `radiation.slit_array_impedance` over |n| <= N, plus the orders |n| > N as an
    inertance: i omega rho0 / pi times the integral from x_c to infinity of
    sin^2 x / x^3 dx, x_c = pi (N + 1/2) width / pitch (midpoint rule; each such
    order is evanescent below N c0 / pitch). Each term is positive-real, so the sum
    is too. At zero frequency the real part is rho0 c0 / (pitch cos theta).
    """
    N = array_orders(pitch, F_EXACT, air) if n_orders is None else int(n_orders)
    fa = np.asarray(f, float)
    flat = np.atleast_1d(fa).ravel()
    out = np.empty(flat.shape, complex)
    step = max(1, _ELEMENTS // (2 * N + 1))
    for i in range(0, flat.size, step):
        fi = flat[i:i + step]
        z = np.atleast_1d(radiation.slit_array_impedance(width, pitch, fi, s, air.k(fi) * sx, air, N))
        bad = ~np.isfinite(z)
        if bad.any():                   # an order grazes the wall exactly: move by a tiny step
            fb = fi[bad] * (1.0 + 1e-9)
            z[bad] = radiation.slit_array_impedance(width, pitch, fb, s, air.k(fb) * sx, air, N)
        out[i:i + step] = z
    out = out + 1j * air.omega(flat) * air.rho0 / np.pi * _tail_integral(np.pi * (N + 0.5) * width / pitch)
    out = out.reshape(fa.shape)
    return complex(out) if out.ndim == 0 else out


def _int_h0(x):
    """integral from 0 to x of H0^(2)(t) dt and of t H0^(2)(t) dt, H0^(2) = J0 - i Y0."""
    j0, j1, y0, y1 = special.j0(x), special.j1(x), special.y0(x), special.y1(x)
    s0, s1 = special.struve(0, x), special.struve(1, x)
    int_j = x * j0 + 0.5 * np.pi * x * (j1 * s0 - j0 * s1)
    int_y = x * y0 + 0.5 * np.pi * x * (y1 * s0 - y0 * s1)
    return int_j - 1j * int_y, x * j1 - 1j * (x * y1 + 2.0 / np.pi)


def strip_impedance(width: float, f, s: float = 0.0, air: Air = Air()):
    """Radiation impedance of a uniform-velocity strip of `width` in a large wall, per metre of length.

    Z = (omega rho0 / w^2) integral from 0 to w of (w - u) H0^(2)(k_perp u) du,
    k_perp = k sqrt(1 - s^2). It is the exact impedance of a physical radiator, so it is
    positive-real at every frequency. For k w << 1: Re Z = omega rho0 / 2 and the end
    correction is (w / pi) [ln(2 / (k_perp w)) + 3/2 - gamma_E].
    """
    fa = np.asarray(f, float)
    kp = air.k(fa) * np.sqrt(1.0 - s * s)
    x = kp * width
    small = x < 1e-4
    xs = np.where(small, 1.0, x)
    i0, i1 = _int_h0(xs)
    big = air.omega(fa) * air.rho0 / xs**2 * (xs * i0 - i1)
    # series for small x: Re = omega rho0 / 2, Im from the log form of Y0
    lead = air.omega(fa) * air.rho0 * (0.5 + 1j / np.pi * (np.log(2.0 / np.where(small, x, 1.0))
                                                            - radiation.EULER_GAMMA + 1.5))
    out = np.where(small, lead, big)
    return complex(out) if np.ndim(out) == 0 else out


def mouth_impedances(opening, f, area=None, s: float = 0.0, sx: float = 0.0, air: Air = Air(),
                     n_orders: int | None = None):
    """(Z1, Z2): radiation impedances of the two mouths at the frequencies f.

    area given: a duct with reflection-free ends, Z = rho0 c0 / area.
    SlitGap: one slit (`radiation.slit_impedance`) or an array (`array_mouth_impedance`).
    Paths: strips in a wall (`strip_impedance`) or an array.
    HoleGap or TubeHole: a disc, a row of holes, or a disc near rigid planes.
    """
    _check_termination(opening, area, s, sx)
    fa = np.asarray(f, float)
    if area is not None:
        z = np.full(fa.shape, air.Z0 / area, complex)
        return z, z
    if isinstance(opening, (SlitGap, Paths)):
        if isinstance(opening, SlitGap):
            w1, w2, mount = opening.segments[0].width, opening.segments[-1].width, opening.mount
        else:
            w1 = w2 = opening.mouth
            mount = "mid"
        p = opening.pitch
        if p is not None:
            z1 = array_mouth_impedance(w1, p, fa, s, sx, air, n_orders)
            z2 = z1 if w2 == w1 else array_mouth_impedance(w2, p, fa, s, sx, air, n_orders)
        elif isinstance(opening, Paths):
            z1 = z2 = strip_impedance(w1, fa, s, air)
        else:
            z1 = radiation.slit_impedance(w1, fa, s, air, mount)
            z2 = z1 if w2 == w1 else radiation.slit_impedance(w2, fa, s, air, mount)
        return z1, z2
    h = _hole(opening)
    if h.pitch is not None:
        z = radiation.row_impedance(h.radius, h.pitch, fa, s, air)
    elif h.mount == "mid":
        z = radiation.disc_impedance(h.radius, fa, air)
    else:
        z = radiation.disc_impedance_near_planes(h.radius, fa, air, h.plane_distances)
    return z, z


# ---------------------------------------------------------------- transfer admittance

def _tan(x):
    """tan for complex x, without overflow for large |Im x| (the limit is i sign(Im x))."""
    x = np.asarray(x, complex)
    big = np.abs(x.imag) > 20.0
    return np.where(big, 1j * np.sign(x.imag), np.tan(np.where(big, 0.0, x)))


def side_tube_admittance(t: SideTube, f, air: Air = Air(), lossy: bool = True):
    """Admittance of `count` closed side tubes (m3/(Pa s)), with the flanged end correction 0.8216 a at the mouth."""
    r, _, ks = channel.properties(t.radius, f, air, "tube", lossy)
    S = np.pi * t.radius**2
    y_in = 1j * _tan(ks * t.length) * ks * S / (air.omega(f) * r)
    z_m = 1j * air.omega(f) * air.rho0 * radiation.FLANGED_TUBE_END * t.radius / S
    return t.count * y_in / (1.0 + z_m * y_in)


def _tube_hole_chain(th: TubeHole, f, air: Air, lossy: bool):
    a, d = th.hole.radius, th.hole.depth
    T, z = None, 0.0
    mats = []
    for t in sorted(th.tubes, key=lambda t: t.position):
        zt = t.position * d
        if zt > z:
            mats.append(network.segment_matrix(a, zt - z, f, 0.0, air, "tube", lossy))
        mats.append(network.shunt_matrix(side_tube_admittance(t, f, air, lossy)))
        z = max(z, zt)
    if d > z:
        mats.append(network.segment_matrix(a, d - z, f, 0.0, air, "tube", lossy))
    for m in mats:
        T = m if T is None else T @ m
    return T


def _loaded_chain(T, scale, z1, z2):
    A, B, C, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]
    return np.exp(-scale) / (A * z2 + B + z1 * (C * z2 + D))


def _loaded_y21_chunk(opening, f, z1, z2, s, air, lossy):
    if isinstance(opening, SlitGap):
        T, scale = network.gap_matrix_scaled(opening, f, air.k(f) * s, air, lossy)
        return _loaded_chain(T, scale, z1, z2)
    if isinstance(opening, (HoleGap, TubeHole)):
        th = opening if isinstance(opening, TubeHole) else TubeHole(opening)
        return _loaded_chain(_tube_hole_chain(th, f, air, lossy), 0.0, z1, z2)
    if isinstance(opening, Paths):
        mats = [network.gap_matrix_scaled(c, f, air.k(f) * s, air, lossy) for c in opening.channels]
        if all(not np.any(sc) for _, sc in mats):
            # Chain form of the parallel connection. It stays accurate at low frequency,
            # where y11, y22 and -y21 are large and nearly equal.
            T = mats[0][0]
            for U, _ in mats[1:]:
                (A, B), (C, D) = (T[..., 0, 0], T[..., 0, 1]), (T[..., 1, 0], T[..., 1, 1])
                (a, b), (c, d) = (U[..., 0, 0], U[..., 0, 1]), (U[..., 1, 0], U[..., 1, 1])
                S = B + b
                T = np.stack([np.stack([(A * b + a * B) / S, B * b / S], -1),
                              np.stack([C + c + (A - a) * (d - D) / S, (D * b + d * B) / S], -1)], -2)
            return _loaded_chain(T, 0.0, z1, z2)
        # Admittance form: safe when a channel attenuates very strongly.
        y11 = y22 = y21 = 0.0
        for T, scale in mats:
            A, B, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 1]
            y11, y22, y21 = y11 + D / B, y22 + A / B, y21 - np.exp(-scale) / B
        return -y21 / ((1.0 + z1 * y11) * (1.0 + z2 * y22) - z1 * z2 * y21 * y21)
    raise TypeError(f"no level-1 model for {type(opening).__name__}")


def loaded_y21(opening, f, mouths, s: float = 0.0, air: Air = Air(), lossy: bool = True):
    """Y21 = volume velocity out of mouth 2 per blocked pressure at mouth 1, with mouths = (Z1, Z2)."""
    f = np.atleast_1d(np.asarray(f, float))
    z1, z2 = (np.broadcast_to(np.asarray(z, complex), f.shape) for z in mouths)
    out = np.empty(f.shape, complex)
    for i in range(0, f.size, _CHUNK):
        sl = slice(i, i + _CHUNK)
        out[sl] = _loaded_y21_chunk(opening, f[sl], z1[sl], z2[sl], s, air, lossy)
    return out


def insertion_loss_general(gap, ref=None, f=1000.0, area=None, s: float = 0.0, sx: float = 0.0,
                           air: Air = Air(), lossy: bool = True, mouths=None, n_orders: int | None = None):
    """IL = -20 log10 |Y21(gap) / Y21(ref)| for one plane wave, dB. ref None: `default_reference`.

    mouths: (Z1, Z2) on the frequencies f, to reuse them; the two openings must have
    the same mouths.
    """
    ref = default_reference(gap) if ref is None else ref
    if _frame(gap, area) != _frame(ref, area):
        raise ValueError("the treated and the reference opening must have the same mouths")
    fa = np.atleast_1d(np.asarray(f, float))
    if mouths is None:
        mouths = mouth_impedances(gap, fa, area, s, sx, air, n_orders)
    yt = np.abs(loaded_y21(gap, fa, mouths, s, air, lossy))
    yr = np.abs(loaded_y21(ref, fa, mouths, s, air, lossy))
    if not (np.all(np.isfinite(yt) & (yt > 0)) and np.all(np.isfinite(yr) & (yr > 0))):
        raise FloatingPointError("Y21 is zero or not finite on the grid")
    il = -DB_PER_NEPER * (np.log(yt) - np.log(yr))
    return float(il[0]) if np.ndim(f) == 0 else il.reshape(np.shape(f))


def log_grid(f_min: float, f_max: float, n: int, edges=AUDIO_BAND) -> np.ndarray:
    """n log-spaced frequencies from f_min to f_max, with the edges inserted."""
    lf = np.linspace(np.log(f_min), np.log(f_max), n)
    inner = [np.log(e) for e in edges if f_min < e < f_max]
    return np.exp(np.unique(np.concatenate([lf, inner])))


def il_integral_general(gap, ref=None, f=None, area=None, s: float = 0.0, sx: float = 0.0, air: Air = Air(),
                        lossy: bool = True, edges=AUDIO_BAND, mouths=None, n_orders: int | None = None,
                        budget: bool = True) -> dict:
    """Integral of IL d(lambda) on the frequencies f (trapezoid in ln f), dB m.

    Returns total, gain (area of IL > 0), loss (area of IL < 0, negative), il_min (dB),
    parts between the edges (below, inside, above for the audio band), and the
    formula B (`budget_general_db_m`) when budget is True. f must contain the edges
    (`log_grid` does that).
    """
    f = log_grid(1e-2, 3e7, 400001, edges) if f is None else np.asarray(f, float)
    il = insertion_loss_general(gap, ref, f, area, s, sx, air, lossy, mouths, n_orders)
    lf = np.log(f)
    w = air.c0 / f
    cols = (il * w, np.clip(il, 0.0, None) * w, np.clip(il, None, 0.0) * w)
    cum = [np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(lf))]) for c in cols]
    cuts = [0] + [int(np.searchsorted(lf, np.log(e) - 1e-12)) for e in edges if f[0] < e < f[-1]] + [lf.size - 1]
    parts = [{"f_lo": float(f[a]), "f_hi": float(f[b]), "total": float(cum[0][b] - cum[0][a]),
              "gain": float(cum[1][b] - cum[1][a]), "loss": float(cum[2][b] - cum[2][a])}
             for a, b in zip(cuts[:-1], cuts[1:])]
    out = {"total": float(cum[0][-1]), "gain": float(cum[1][-1]), "loss": float(cum[2][-1]),
           "il_min": float(il.min()), "il_max": float(il.max()), "parts": parts,
           "f_min": float(f[0]), "f_max": float(f[-1]), "n": int(f.size)}
    if budget:
        out["budget"] = budget_general_db_m(gap, ref, area, s, sx, air, lossy)
    return out


# ---------------------------------------------------------------- zeros of two lossless paths

def _two_uniform_channels(paths: Paths):
    if len(paths.channels) != 2:
        raise ValueError("two_path_zero_sum needs exactly two channels")
    for c in paths.channels:
        if len(c.segments) != 1 or c.branches:
            raise ValueError("two_path_zero_sum needs uniform channels without branches")
    (c1, c2) = sorted(paths.channels, key=lambda c: c.depth)
    return c1.width, c1.depth, c2.width, c2.depth


def _g(x, a, b):
    return np.sin(x) + a * np.sin(b * x)


def _dg(x, a, b):
    return np.cos(x) + a * b * np.cos(b * x)


def _winding(fun, pts) -> float:
    """Number of turns of fun around 0 along the closed polygon pts."""
    v = fun(pts)
    return float(np.sum(np.angle(np.roll(v, -1) / v)) / (2.0 * np.pi))


def _box_boundary(x0, x1, y0, y1, h):
    def seg(p, q):
        n = max(2, int(np.ceil(abs(q - p) / h)))
        return p + (q - p) * np.arange(n) / n
    return np.concatenate([seg(complex(x0, y0), complex(x1, y0)), seg(complex(x1, y0), complex(x1, y1)),
                           seg(complex(x1, y1), complex(x0, y1)), seg(complex(x0, y1), complex(x0, y0))])


def _newton(z, a, b, iters: int = 80):
    for _ in range(iters):
        dz = _g(z, a, b) / _dg(z, a, b)
        z = z - np.where(np.isfinite(dz), dz, 0.0)
    return z


def _distinct(z, tol: float = 1e-6):
    """The values of z without repeats (two values closer than tol are one zero)."""
    out = []
    for v in np.sort_complex(np.asarray(z, complex)):
        if not any(abs(v - u) < tol for u in out[-4:]):
            out.append(v)
    return np.array(out, complex)


def two_path_zero_sum(paths: Paths, x_max: float = 4000.0, air: Air = Air(), box: float = 2.0 * np.pi,
                      h: float = 2e-3) -> dict:
    """Sum of tau_n over the zeros of Y21 in the causal half-plane: two lossless uniform channels.

    Y21 = 0 where w1 sin(k d2) + w2 sin(k d1) = 0 (d1 <= d2). With x = k d1, a = w1 / w2 and
    b = d2 / d1 this is g(x) = sin x + a sin(b x) = 0. The zeros do not depend on the mouths.
    a >= 1: every zero is real (a sin(b x) changes sign between its extrema, which gives as
    many real zeros as g has in all), so the sum is 0.
    a < 1: the zeros with Re x in (0, x_max] and Im x < 0 are counted by the argument
    principle in boxes of width `box` (all zeros, minus the real ones, halved), and found
    by Newton's method from a grid of starts. Each zero gives 4 |Im x| d1 / (c0 |x|^2)
    (one term per mirror pair x, -conj(x)); g has no zero on the imaginary axis except 0.
    The tail beyond x_max is estimated as 4 d1 rho <|Im x|> / (c0 x_max), with the density
    rho and the mean |Im x| of the zeros in (x_max / 2, x_max].

    Returns tau (s, up to x_max), tau_tail (s), deficit_db_m ((20 / ln 10) pi^2 c0 (tau + tau_tail)),
    the number of zeros found and the number counted.
    """
    w1, d1, w2, d2 = _two_uniform_channels(paths)
    a, b = w1 / w2, d2 / d1
    base = {"a": a, "b": b, "d1": d1, "x_max": x_max}
    if a >= 1.0 or b == 1.0:
        return dict(base, tau=0.0, tau_tail=0.0, deficit_db_m=0.0, n_found=0, n_counted=0, all_real=True,
                    zeros_first=[])
    y_top = optimize.brentq(lambda y: a * np.sinh(b * y) - np.cosh(y), 1e-12, np.log(8.0 / a) / (b - 1.0) + 2.0)
    Y = 1.05 * y_top + 0.05                     # no zero has |Im x| > y_top
    yy = np.linspace(-Y, Y, 4001)

    def clear(xs):
        """Move a vertical side to the right until it passes no zero closely."""
        for _ in range(50):
            if np.min(np.abs(_g(xs + 1j * yy, a, b))) > 1e-3:
                return xs
            xs += 0.0137 * box
        raise RuntimeError("no clear side for the argument principle")

    found, counted, mismatch = [], 0, []
    x1 = clear(0.25 * min(np.pi / b, np.pi))    # keep the zero at x = 0 outside
    while x1 < x_max:
        x0, x1 = x1, clear(min(x1 + box, x_max))
        total = _winding(lambda z: _g(z, a, b), _box_boundary(x0, x1, -Y, Y, h))
        n_total = int(round(total))
        xr = np.linspace(x0, x1, int(np.ceil((x1 - x0) / (0.2 * h))) + 1)
        gr = _g(xr, a, b)
        n_real = int(np.sum(np.sign(gr[1:]) != np.sign(gr[:-1])))
        n_lhp = (n_total - n_real) // 2
        counted += n_lhp
        zs = np.zeros(0, complex)
        for dx, ny in ((0.05, 6), (0.01, 20)):
            starts = (np.arange(x0, x1, dx)[:, None] - 1j * Y * (np.arange(1, ny + 1) / (ny + 1))[None, :]).ravel()
            with np.errstate(all="ignore"):          # starts far from a zero may diverge; they are dropped
                z = _newton(starts, a, b)
                ok = (np.abs(_g(z, a, b)) < 1e-10) & (z.imag < -1e-9) & (z.real > x0) & (z.real <= x1)
            zs = _distinct(z[ok])
            if zs.size >= n_lhp:
                break
        if zs.size != n_lhp or abs(total - n_total) > 0.05 or (n_total - n_real) % 2:
            mismatch.append({"x0": float(x0), "x1": float(x1), "winding": total, "real": n_real,
                             "counted": n_lhp, "found": int(zs.size)})
        found.extend(zs.tolist())
    zs = np.array(found, complex)
    x_end = float(x1)                           # the last side may lie a little beyond x_max
    terms = 4.0 * np.abs(zs.imag) * d1 / (air.c0 * np.abs(zs) ** 2)
    late = zs[zs.real > 0.5 * x_end]
    tail = 4.0 * d1 * np.sum(np.abs(late.imag)) / (0.5 * x_end) / (air.c0 * x_end) if late.size else 0.0
    tau = float(terms.sum())
    return dict(base, x_end=x_end, tau=tau, tau_tail=float(tail),
                deficit_db_m=float(DB_PER_NEPER * np.pi**2 * air.c0 * (tau + tail)),
                n_found=int(zs.size), n_counted=int(counted), box_mismatch=mismatch, all_real=False,
                y_bound=float(y_top), zeros_first=[[float(z.real), float(z.imag)] for z in zs[:10]])
