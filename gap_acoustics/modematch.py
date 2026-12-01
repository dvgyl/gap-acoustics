"""Level 2 ("mm"): mode matching.

Importing this module registers the level "mm", so

    levels.sigma(gap, f, s, air, lossy, level="mm")

gives the same quantity as level 1, with the same conventions (see
`incidence`): metres per metre of slit for a SlitGap, square metres per hole
for a HoleGap; at a floor (mount "edge") the incident wave and its floor
image are counted together.

What level 2 computes

- SlitGap, length None: cross modes cos(j pi x / w) in each segment, the
  half-space operator with the kernel H0^(2)(k_perp |x - x'|) at the mouths
  (quarter space at a floor), and exact width steps. Segments share the wall
  x = 0 (a flush step), as in level 1. The plane mode uses the thermoviscous
  channel functions; the higher modes are lossless.
- SlitGap with a length L: modes cos(m pi y / L) along the slit, coupled
  through the radiation operator of the mouth rectangle (see `mm.finite`).
  sigma is per metre of slit.
- HoleGap: axisymmetric tube modes J0(alpha_n r / a); one hole in a large
  wall, or an infinite row along y (pitch), by the sum over diffraction
  orders or by the lattice sum (see `mm.holes`).
- Branches (grooves) are not modelled at this level.

Helpers for other work packages

- end_correction, mouth_impedance: the exact slit mouth (compare
  radiation.slit_end_correction and radiation.slit_impedance).
- junction_end_correction, junctions: exact width steps, in the form of
  SlitGap.junctions, so level 1 can use them.
- finite_slit_leak_area, finite_slit_sigma: a slit of finite length; the
  width may change along the slit (a callable w(y)).
- infinite_slit_leak_area: the same model for L -> infinity.
- hole_end_correction, row_impedance: the exact flanged hole and the
  radiation impedance of one hole in a row (compare radiation.row_impedance).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import channel, incidence, levels
from .air import Air
from .mm import finite, holes, slit2d
from .shapes import HoleGap, SlitGap

__all__ = [
    "sigma_mm", "end_correction", "mouth_impedance", "junction_end_correction", "junctions",
    "finite_slit_sigma", "finite_slit_leak_area", "infinite_slit_leak_area",
    "hole_end_correction", "row_impedance",
]

N_SLIT = 16      # cross modes in the narrowest segment
N_HOLE = 8       # radial modes in a hole
_RICHARDSON = 2.0 ** (4.0 / 3.0) - 1.0   # the edge singularity r^(-1/3) gives errors ~ n^(-4/3)


def _plane_mode(f: float, air: Air, lossy: bool, shape: str = "slit"):
    def pm(width: float):
        rho, _, ks = channel.properties(width, f, air, shape, lossy)
        return complex(ks), complex(rho)
    return pm


def _parts(gap: SlitGap, n_modes: int) -> list[slit2d.Part]:
    w_min = gap.width
    return [slit2d.Part(s.width, s.depth, 0.0, int(np.ceil(n_modes * s.width / w_min))) for s in gap.segments]


# ---------------------------------------------------------------- sigma

def _sigma_slit(gap: SlitGap, f: float, s: float, air: Air, lossy: bool, n_modes: int) -> float:
    med = slit2d.medium(f, s, air, _plane_mode(f, air, lossy))
    blocked, waves = slit2d.MOUNT_DRIVE[gap.mount]
    sol = slit2d.solve(_parts(gap, n_modes), med, gap.mount, blocked)
    return sol.power_out * 2.0 * air.Z0 / waves


@lru_cache(maxsize=64)
def _finite_system(gap: SlitGap, f: float, air: Air, lossy: bool, n_y: int | None) -> finite.FiniteSolution:
    k = float(air.k(f))
    M = n_y or finite.n_modes_for(gap.length, k)
    segs = [(finite.profile(s.width, gap.length, M), s.depth) for s in gap.segments]
    return finite.assemble(segs, gap.length, f, air, lossy, M, gap.mount)


@lru_cache(maxsize=256)
def _hole_exterior(ka: float, kya: float, pa: float | None, n_modes: int, method: str) -> np.ndarray:
    if pa is None:
        return holes.single_disc(ka, n_modes)
    if method == "auto":
        method = "orders" if pa < 4.0 else "lattice"
    if method == "orders":
        return holes.row_orders(ka, kya, pa, n_modes)
    if method == "lattice":
        return holes.row_lattice(ka, kya, pa, n_modes)
    raise ValueError(f"method must be 'auto', 'orders' or 'lattice', got {method!r}")


def _sigma_hole(gap: HoleGap, f: float, s: float, air: Air, lossy: bool, n_modes: int, method: str) -> float:
    k = float(air.k(f))
    a = gap.radius
    rho, _, ks = channel.properties(a, f, air, "tube", lossy)
    pa = None if gap.pitch is None else gap.pitch / a
    ext = _hole_exterior(k * a, k * s * a, pa, n_modes, method)
    _, u2, zext = holes.solve(a, gap.depth, k, float(air.omega(f)) * air.rho0, complex(ks) * a,
                              complex(rho) / air.rho0, k * s, ext, n_modes)
    power = 0.5 * float(np.real(np.conj(u2) @ zext @ u2))
    return power * 2.0 * air.Z0


def sigma_mm(gap, f, s=0.0, air: Air = Air(), lossy: bool = True, n_modes: int | None = None,
             method: str = "auto", n_y: int | None = None) -> float:
    """Transmission cross-section for one plane wave (level 2).

    s: fraction of the incident wavevector along the slit or the row of holes
    (for one hole, the sine of the angle from the normal). The wavevector has
    no component across the slit.
    n_modes: cross modes in the narrowest segment (default 16), or radial modes
    of a hole (default 8). n_y: modes along a finite slit (default: all
    radiating ones and 12 more). method: row of holes, "orders", "lattice" or
    "auto" (orders below pitch / radius = 4).
    """
    # s = 1 (grazing) gives k_perp = 0: the limit of sigma is 0. Evaluate at |s| <= S_MAX, as level 1 does.
    f, s = float(f), float(np.clip(float(s), -incidence.S_MAX, incidence.S_MAX))
    if isinstance(gap, HoleGap):
        return _sigma_hole(gap, f, s, air, lossy, n_modes or N_HOLE, method)
    if not isinstance(gap, SlitGap):
        raise TypeError(f"level 2 handles SlitGap and HoleGap, not {type(gap).__name__}")
    if gap.branches:
        raise NotImplementedError("level 2 does not model branches (grooves); use level 1 or 3")
    if gap.length is None:
        return _sigma_slit(gap, f, s, air, lossy, n_modes or N_SLIT)
    sol = _finite_system(gap, f, air, lossy, n_y)
    return finite.sigma(sol, gap.length, float(air.k(f)), s, air, gap.mount)


levels.register("mm", sigma_mm)


# ---------------------------------------------------------------- slit mouth and steps

def _extrapolate(fun, n: int, extrapolate: bool) -> complex:
    if not extrapolate:
        return fun(n)
    lo, hi = fun(n), fun(2 * n)
    return hi + (hi - lo) / _RICHARDSON


def mouth_impedance(width: float, f: float, s: float = 0.0, air: Air = Air(), mount: str = "mid",
                    n_modes: int = 32, extrapolate: bool = True) -> complex:
    """Radiation impedance of one slit mouth, pressure per volume velocity per metre (Pa s / m^2).

    Plane mode of a semi-infinite channel; the higher channel modes are
    eliminated. With extrapolate, the values for n_modes and 2 n_modes are
    combined (Richardson, error ~ n^(-4/3)). Compare radiation.slit_impedance.
    """
    kw = float(air.k(f)) * np.sqrt(1.0 - s * s) * width
    if mount == "edge":
        z = _extrapolate(lambda n: 2.0 * slit2d.mouth_impedance(2.0 * kw, n), n_modes, extrapolate)
    else:
        z = _extrapolate(lambda n: slit2d.mouth_impedance(kw, n), n_modes, extrapolate)
    return complex(z) * float(air.omega(f)) * air.rho0


def end_correction(width: float, f: float, s: float = 0.0, air: Air = Air(), mount: str = "mid",
                   n_modes: int = 32, extrapolate: bool = True) -> float:
    """End correction Delta (m) of one slit mouth: Im(Z) = omega rho0 Delta / w.

    At a floor ("edge") this equals the mid-wall value of width 2 w.
    Compare radiation.slit_end_correction.
    """
    z = mouth_impedance(width, f, s, air, mount, n_modes, extrapolate)
    return float(z.imag * width / (float(air.omega(f)) * air.rho0))


def junction_end_correction(w_narrow: float, w_wide: float, align: str = "wall", f: float | None = None,
                            air: Air = Air(), n_modes: int = 32, extrapolate: bool = True) -> float:
    """End correction (m, added to the narrow side) of a step from w_narrow to w_wide.

    align "wall": both channels share one wall (the flush step of level 1).
    align "centre": the narrow channel lies in the middle of the wide one.
    f None gives the low-frequency limit. Compare network.junction_end_correction,
    which is an upper bound for the flush step.
    """
    if w_narrow > w_wide:
        w_narrow, w_wide = w_wide, w_narrow
    if w_narrow == w_wide:
        return 0.0
    offsets = {"wall": 0.0, "centre": 0.5 * (w_wide - w_narrow)}
    if align not in offsets:
        raise ValueError(f"align must be 'wall' or 'centre', got {align!r}")
    offset = offsets[align]
    k = 0.0 if f is None else float(air.k(f))
    return float(np.real(_extrapolate(lambda n: slit2d.step_correction(w_wide, w_narrow, offset, n, k),
                                      n_modes, extrapolate)))


def junctions(gap: SlitGap, f: float | None = None, air: Air = Air()) -> tuple[float, ...]:
    """Exact junction end corrections of a SlitGap, for SlitGap(..., junctions=...)."""
    segs = gap.segments
    return tuple(junction_end_correction(a.width, b.width, "wall", f, air) for a, b in zip(segs[:-1], segs[1:]))


# ---------------------------------------------------------------- finite slit

def _finite(width, depth, length, f, air, lossy, mount, n_y):
    k = float(air.k(f))
    M = n_y or finite.n_modes_for(length, k)
    pr = finite.profile(width, length, M)
    return finite.assemble([(pr, depth)], length, f, air, lossy, M, mount), k


def finite_slit_leak_area(width, depth: float, length: float, f: float, air: Air = Air(), lossy: bool = True,
                          mount: str = "mid", n_y: int | None = None) -> float:
    """Diffuse-field leak area (m2) of a slit of finite length, by the channel form.

    width: a float, or a callable w(y) for 0 <= y <= length (a gap whose width
    changes along the door edge; it must stay positive). The rigid end walls
    are at y = 0 and y = length. Valid for length >> width.
    """
    sol, k = _finite(width, depth, length, float(f), air, lossy, mount, n_y)
    return finite.leak_area(sol, k)


def finite_slit_sigma(width, depth: float, length: float, f: float, s: float = 0.0, air: Air = Air(),
                      lossy: bool = True, mount: str = "mid", n_y: int | None = None) -> float:
    """Transmission cross-section per metre of a finite slit for one plane wave (k_y = k s)."""
    sol, k = _finite(width, depth, length, float(f), air, lossy, mount, n_y)
    return finite.sigma(sol, length, k, float(s), air, mount)


def infinite_slit_leak_area(width: float, depth: float, f: float, air: Air = Air(), lossy: bool = True,
                            mount: str = "mid", rtol: float = 1e-7) -> float:
    """Diffuse-field leak area per metre (m2/m) of an infinite slit, in the model of the finite slit.

    The plane mode in x with the exact mouth impedance: the uniform-piston
    strip in closed form plus the cross-profile correction of the mode matching.
    This is the limit length -> infinity of finite_slit_leak_area / length.
    """
    return finite.infinite_leak_area(width, depth, float(f), air, lossy, mount, rtol)


# ---------------------------------------------------------------- holes

def hole_end_correction(radius: float, f: float | None = None, air: Air = Air(), n_modes: int = 24,
                        extrapolate: bool = True) -> float:
    """End correction (m) of a round hole in a large wall (flanged mouth). f None: low-frequency limit."""
    ka = 1e-4 if f is None else float(air.k(f)) * radius
    z = _extrapolate(lambda n: holes.mouth_impedance(ka, n), n_modes, extrapolate)
    return float(np.imag(z) / ka * radius)


def row_impedance(radius: float, pitch: float | None, f: float, s: float = 0.0, air: Air = Air(),
                  n_modes: int = N_HOLE, method: str = "auto") -> complex:
    """Radiation impedance of one mouth of a hole in a row (Pa s / m^3, per hole).

    Plane mode of a semi-infinite tube, the higher tube modes eliminated.
    pitch None gives one hole. Compare radiation.row_impedance and radiation.disc_impedance.
    """
    k = float(air.k(f))
    a = radius
    pa = None if pitch is None else pitch / a
    ext = 2.0 * _hole_exterior(k * a, k * s * a, pa, n_modes, method)    # Z / (omega rho0 pi a^3)
    al = holes.alphas(n_modes)
    K = ext.copy()
    j = np.arange(1, n_modes)
    K[j, j] += holes.norms(n_modes)[1:] / slit2d.csqrt((k * a) ** 2 - al[1:] ** 2)
    schur = K[0, 0] - K[0, 1:] @ np.linalg.solve(K[1:, 1:], K[1:, 0])
    return complex(schur) * float(air.omega(f)) * air.rho0 * np.pi * a**3 / (np.pi * a**2) ** 2
