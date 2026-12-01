"""Mode matching for a slit that is uniform along the door edge (two-dimensional cross-section).

Geometry: segments of width w_s and depth l_s follow each other along z. Inside
segment s the pressure is a sum of cross modes cos(j pi (x - o_s) / w_s). Mode
0 is the plane mode and uses the thermoviscous channel functions. The higher
modes are lossless. The exterior on each side is the half-space operator of
`strip` (or the quarter-space operator for a gap along a floor).

Unknowns: the normal velocity on each interface (mouth 1, every width step,
mouth 2), expanded in the modes of the narrower neighbour, whose cross-section
is the aperture. Projection of pressure continuity on the same modes gives one
complex symmetric system (a Galerkin method), so reciprocity holds exactly.
Time factor exp(+i omega t). Incident wave: a blocked pressure that is uniform
across the mouth (the wavevector has no component across the slit).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..air import Air
from .quad import cos_overlap
from .strip import exterior_matrix


# blocked pressure per incident pressure, and incident waves per direction. At a
# floor the wave and its floor image arrive together (as in level 1).
MOUNT_DRIVE = {"mid": (2.0, 1.0), "edge": (4.0, 2.0)}


def csqrt(z):
    """Square root with Im <= 0: outgoing or decaying for exp(+i omega t).

    The sign is chosen on the result, so a signed zero in Im(z) cannot move
    a real root to the wrong side of the branch cut.
    """
    r = np.sqrt(np.asarray(z, dtype=complex))
    return np.where(r.imag > 0.0, -r, r)


@dataclass(frozen=True)
class Part:
    """One segment as the solver sees it: width, depth, offset of its first wall, number of modes."""

    width: float
    depth: float
    offset: float
    n: int


@dataclass(frozen=True)
class Medium:
    """Frequency data shared by all segments."""

    omega: float
    k: float
    ky: float
    rho0: float
    plane_mode: object        # callable width -> (k_s, rho_eff) of the plane mode


def mode_data(part: Part, med: Medium) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axial wavenumber, characteristic impedance (pressure per velocity) and norm of each mode."""
    j = np.arange(part.n)
    beta = csqrt(med.k**2 - med.ky**2 - (j * np.pi / part.width) ** 2)
    zc = np.empty(part.n, dtype=complex)
    if part.n > 1:
        zc[1:] = med.omega * med.rho0 / beta[1:]
    k_s, rho_eff = med.plane_mode(part.width)
    beta[0] = csqrt(k_s**2 - med.ky**2)
    zc[0] = med.omega * rho_eff / beta[0]
    norm = part.width * np.where(j == 0, 1.0, 0.5)
    return beta, zc, norm


def segment_blocks(part: Part, med: Medium) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagonal and coupling terms a_j / n_j and b_j / n_j of one segment.

    With velocities along +z at both ends, the modal impedance matrix of the
    segment is [[a, -b], [b, -a]] with a = Zc (1 + E^2) / (1 - E^2),
    b = -2 Zc E / (1 - E^2) and E = exp(-i beta l). |E| <= 1, so the form is
    stable for strongly evanescent modes.
    """
    beta, zc, norm = mode_data(part, med)
    E = np.exp(-1j * beta * part.depth)
    den = 1.0 - E**2
    a = zc * (1.0 + E**2) / den
    b = -2.0 * zc * E / den
    return a / norm, b / norm, norm


def overlap(part: Part, ap: Part) -> np.ndarray:
    """W_jk = integral over the aperture of cos_j(segment) cos_k(aperture) dx."""
    if ap.offset < part.offset - 1e-15 or ap.offset + ap.width > part.offset + part.width + 1e-15:
        raise ValueError("an aperture must lie inside both neighbouring segments")
    j = np.arange(part.n)[:, None]
    k = np.arange(ap.n)[None, :]
    return cos_overlap(j * np.pi / part.width, k * np.pi / ap.width, ap.offset - part.offset, ap.width)


def apertures(parts: list[Part]) -> list[Part]:
    """The aperture of each interface: the segment itself at a mouth, the narrower neighbour at a step."""
    aps = [parts[0]]
    for left, right in zip(parts[:-1], parts[1:]):
        aps.append(right if right.width < left.width else left)
    aps.append(parts[-1])
    return aps


@dataclass
class Solution:
    u: list[np.ndarray]          # velocity coefficients on each interface (along +z)
    apertures: list[Part]
    z_out: np.ndarray            # exterior matrix on side 2
    z_in: np.ndarray             # exterior matrix on side 1
    force: np.ndarray            # projected blocked pressure on side 1

    @property
    def power_out(self) -> float:
        """Power per metre of slit into side 2, for p_i = 1 Pa."""
        u = self.u[-1]
        return 0.5 * float(np.real(np.conj(u) @ self.z_out @ u))

    @property
    def power_in(self) -> float:
        """Power per metre of slit that leaves side 1 through mouth 1, for p_i = 1 Pa."""
        u = self.u[0]
        p = self.force - self.z_in @ u
        return 0.5 * float(np.real(np.conj(u) @ p))

    @property
    def flux_out(self) -> complex:
        """Volume velocity per metre of slit out of mouth 2 (only the plane mode carries flux)."""
        return complex(self.apertures[-1].width * self.u[-1][0])


def solve(parts: list[Part], med: Medium, mount: str = "mid", blocked: float = 2.0) -> Solution:
    """Assemble and solve the Galerkin system for an incident wave with p_i = 1 Pa on side 1.

    blocked: blocked pressure at mouth 1 per incident pressure (2 in a wall, 4 at a floor
    when the wave and its floor image are counted together).
    """
    aps = apertures(parts)
    sizes = [ap.n for ap in aps]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    K = np.zeros((starts[-1], starts[-1]), dtype=complex)

    def blk(i, j):
        return slice(starts[i], starts[i + 1]), slice(starts[j], starts[j + 1])

    for s, part in enumerate(parts):
        a_n, b_n, _ = segment_blocks(part, med)
        WL, WR = overlap(part, aps[s]), overlap(part, aps[s + 1])
        K[blk(s, s)] += WL.T @ (a_n[:, None] * WL)
        K[blk(s + 1, s + 1)] += WR.T @ (a_n[:, None] * WR)
        C = WL.T @ (b_n[:, None] * WR)
        K[blk(s, s + 1)] += C
        K[blk(s + 1, s)] += C.T

    kappa = csqrt(med.k**2 - med.ky**2)
    om_rho = med.omega * med.rho0
    z_in = exterior_matrix(mount, kappa, aps[0].width, aps[0].n, om_rho)
    z_out = exterior_matrix(mount, kappa, aps[-1].width, aps[-1].n, om_rho)
    K[blk(0, 0)] += z_in
    K[blk(len(aps) - 1, len(aps) - 1)] += z_out

    force = np.zeros(aps[0].n, dtype=complex)
    force[0] = blocked * aps[0].width
    F = np.zeros(starts[-1], dtype=complex)
    F[: aps[0].n] = force
    u = np.linalg.solve(K, F)
    return Solution([u[starts[i]: starts[i + 1]] for i in range(len(aps))], aps, z_out, z_in, force)


def mouth_impedance(kappa_w: complex, n: int, mount: str = "mid") -> complex:
    """Plane-mode impedance of the mouth of a semi-infinite lossless channel, over omega rho0.

    Pressure per volume velocity per metre of slit, divided by omega rho0. The
    higher channel modes decay into the channel; eliminating them (Schur
    complement) leaves the load that the plane mode sees. The result depends
    only on kappa w, with kappa the wavenumber across the slit outside, and
    equals 1/2 + i Delta / w for a mid-wall mouth with k w << 1.
    """
    w = 1.0
    zext = exterior_matrix(mount, complex(kappa_w), w, n, 1.0)
    j = np.arange(1, n)
    beta = csqrt(complex(kappa_w) ** 2 - (j * np.pi) ** 2)
    K = zext.copy()
    K[j, j] += 0.5 * w / beta          # n_j Zc_j with omega rho0 = 1
    schur = K[0, 0] - K[0, 1:] @ np.linalg.solve(K[1:, 1:], K[1:, 0])
    return complex(schur) / w


def step_correction(w_wide: float, w_narrow: float, offset: float, n_narrow: int, k: float = 0.0) -> complex:
    """End correction of a width step, in metres of the narrow channel (complex at k > 0).

    Semi-infinite wide channel (0 < x < w_wide) joined to a semi-infinite narrow
    channel (offset < x < offset + w_narrow). The plane-mode pressure jump is
    p_wide - p_narrow = i omega rho0 (Delta / w_narrow) q, with q the volume
    velocity per metre. The wide channel uses n_narrow * w_wide / w_narrow modes.
    """
    n_wide = int(np.ceil(n_narrow * w_wide / w_narrow)) + 1
    A = Part(w_wide, 1.0, 0.0, n_wide)
    B = Part(w_narrow, 1.0, offset, n_narrow)
    W = overlap(A, B)[1:]                                   # wide modes j >= 1
    jA = np.arange(1, n_wide)
    zA = 1.0 / csqrt(k**2 - (jA * np.pi / w_wide) ** 2)      # Zc / (omega rho0)
    M = W.T @ ((zA / (0.5 * w_wide))[:, None] * W)
    jB = np.arange(1, n_narrow)
    zB = 1.0 / csqrt(k**2 - (jB * np.pi / w_narrow) ** 2)
    M[jB, jB] += 0.5 * w_narrow * zB
    schur = M[0, 0] - M[0, 1:] @ np.linalg.solve(M[1:, 1:], M[1:, 0])
    return complex(schur) / (1j * w_narrow)


def medium(f: float, s: float, air: Air, plane_mode) -> Medium:
    k = float(air.k(f))
    return Medium(omega=float(air.omega(f)), k=k, ky=k * s, rho0=air.rho0, plane_mode=plane_mode)
