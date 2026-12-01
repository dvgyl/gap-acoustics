"""Level 3: sequential linearized Navier-Stokes (SLNS), finite elements.

Method of Kampinga, Wijnant and de Boer (2011). Fields vary as exp(+i omega t)
and as exp(-i k_y y) along the slit. Three scalar problems are solved on the
two-dimensional cross-section (x, z), with second-order triangles:

    Laplacian(Psi_v) - kappa_v^2 Psi_v = -kappa_v^2,   Psi_v = 0 on no-slip walls
    Laplacian(Psi_h) - kappa_t^2 Psi_h = -kappa_t^2,   Psi_h = 0 on isothermal walls
    div(Psi_v grad p) - k_y^2 Psi_v p + k^2 [gamma - (gamma - 1) Psi_h] p = 0

with kappa_v^2 = i omega / nu and kappa_t^2 = i omega Pr / nu. The particle
velocity is v = -Psi_v grad p / (i omega rho0). Far from walls Psi = 1, and
the pressure equation is the Helmholtz equation with k_perp^2 = k^2 - k_y^2.
In a uniform slit the cross-section averages of Psi_v and Psi_h are
1 - F(kappa_v) and 1 - F(kappa_t) (a test checks this sign convention).

Walls: walls="gap" makes only the walls inside the gap no-slip and
isothermal; the outer wall faces are slip and adiabatic, as in level 1.
walls="all" makes the outer faces no-slip and isothermal too.

Exterior, two methods:
- "pml": the exteriors are meshed inside a box that reaches `box` beyond the
  mouths, surrounded by a perfectly matched layer. The complex stretching
  scales with 1/k_perp, so that every angle sees the same decay.
- "operator": the exteriors are not meshed. Each mouth carries the exact
  half-plane operator (module `halfspace`). The outer faces are lossless.

Drive: a plane wave of unit amplitude falls on side 1. Its blocked field on
the rigid face is p_b = 2 cos(k_perp (z - z_face)). On side 1 the unknown is
the scattered field p - p_b, elsewhere the total field p; the jump p_b on the
mouth enters as a lift.

Result: sigma = transmitted power per metre of slit / incident intensity
(metres). For a round hole (axisymmetric mesh, normal incidence only) it is
the transmission cross-section in m^2.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from skfem import Basis, ElementTriP2

from .. import levels
from ..air import Air
from ..shapes import HoleGap, SlitGap
from . import geometry
from .assemble import bilinear, element_data, interpolate, linear
from .halfspace import MouthOperator
from .linsolve import Factor
from .mesh import EXT1, EXT2, GAP, FemMesh, Layout, Sizing, build_mesh

__all__ = ["Options", "Solution", "SlnsModel", "OperatorModel", "model", "solve", "sigma_slns",
           "stretch", "lu"]

ELEMENT = ElementTriP2()
INTORDER = 5
DECAY_LAYERS = 14.0   # field functions are solved within this many boundary-layer thicknesses of a wall


def lu(A) -> Factor:
    """Sparse LU factorization used by all finite element solvers."""
    return Factor(A)


@dataclass(frozen=True)
class Options:
    """Numerical options of level 3.

    method      "pml", "operator", or "auto": the operator when k_perp * box < kbox_switch
                (near grazing incidence, where the PML fails test V11), else the PML.
    walls       "gap" or "all" (see the module text).
    box         distance from a mouth to the PML (m).
    pml         PML thickness (m).
    pml_decay   a normally incident wave decays by exp(-pml_decay) across the PML.
    refine      divides every element size (2 halves the mesh size).
    wall_cells  cells per viscous boundary-layer thickness at a wall.
    far_cells   cells per wavelength outside the channels.
    align       segment alignment of a slit: "centre" or "wall".
    kbox_switch used by method "auto".
    """

    method: str = "pml"
    walls: str = "gap"
    box: float = 20e-3
    pml: float = 10e-3
    pml_decay: float = 8.0
    refine: float = 1.0
    wall_cells: float = 4.0
    far_cells: float = 12.0
    align: str = "centre"
    kbox_switch: float = 0.1


@dataclass
class Solution:
    """Result of one solve, for an incident wave of unit pressure amplitude.

    Powers are in W per metre of slit (W for a hole).
    """

    f: float
    s: float
    sigma: float          # transmitted power / incident intensity
    W_t: float            # power that reaches the far field of side 2
    W_ext: float          # power taken from the incident field (extinction)
    W_1: float            # power scattered back into side 1
    W_gap: float          # power dissipated inside the gap
    W_2: float            # power that crosses the mouth on side 2
    intensity: float      # incident intensity |p_i|^2 / (2 rho0 c0)
    ndofs: int
    seconds: float        # time of this solve (one angle)
    setup_seconds: float  # mesh and field functions (once per frequency)
    method: str
    p: np.ndarray | None = field(default=None, repr=False)

    @property
    def balance(self) -> float:
        """Relative error of W_ext = W_1 + W_gap + W_2."""
        return (self.W_ext - self.W_1 - self.W_gap - self.W_2) / self.W_ext


def stretch(u, lo, hi, L, a_over_k, has_lo, has_hi):
    """PML along one axis: stretching factor s(u) and stretched coordinate.

    Outside [lo, hi] the coordinate becomes u -+ i a_over_k t^3, t = distance / L.
    """
    u = np.asarray(u, dtype=float)
    s = np.ones(u.shape, dtype=complex)
    ut = u.astype(complex)
    if L <= 0:
        return s, ut
    if has_hi:
        m = u > hi
        t = (u[m] - hi) / L
        s[m] = 1.0 - 3j * a_over_k * t**2 / L
        ut[m] = u[m] - 1j * a_over_k * t**3
    if has_lo:
        m = u < lo
        t = (lo - u[m]) / L
        s[m] = 1.0 - 3j * a_over_k * t**2 / L
        ut[m] = u[m] + 1j * a_over_k * t**3
    return s, ut


def _wall_distance(fm: FemMesh, facets: np.ndarray, points: np.ndarray, spacing: float) -> np.ndarray:
    """Distance from points (2, n) to the nearest of the wall facets (sampled at `spacing`)."""
    p = fm.mesh.p
    v = fm.mesh.facets[:, facets]
    a, b = p[:, v[0]], p[:, v[1]]
    L = np.linalg.norm(b - a, axis=0)
    n = np.maximum(2, np.ceil(L / spacing).astype(int) + 1)
    samples = [a[:, i, None] + (b - a)[:, i, None] * np.linspace(0, 1, n[i])[None, :] for i in range(a.shape[1])]
    tree = cKDTree(np.hstack(samples).T)
    d, _ = tree.query(points.T)
    return d


class SlnsModel:
    """Mesh and field functions of one geometry at one frequency. Solves for any angle."""

    def __init__(self, layout: Layout, f: float, air: Air = Air(), lossy: bool = True,
                 opts: Options = Options()):
        t0 = time.perf_counter()
        self.layout, self.f, self.air, self.lossy, self.opts = layout, float(f), air, lossy, opts
        self.omega = 2 * np.pi * self.f
        self.k = self.omega / air.c0
        self.gamma = air.gamma
        lam = air.c0 / self.f
        dv = float(air.delta_v(self.f))
        gap_rects = [r for r in layout.rects if r.region == "gap"]
        if gap_rects:
            feature = min(min(r.x1 - r.x0, r.z1 - r.z0) for r in gap_rects)
        else:
            feature = float(np.min(np.diff(sorted(layout.fine_x))))
        h_wall = min(dv / opts.wall_cells, feature / 40.0) if lossy else feature / 40.0
        h_far = min(lam / opts.far_cells, opts.box / 4.0)
        self.fm = build_mesh(layout, Sizing(h_wall, h_far).refined(opts.refine))
        mesh = self.fm.mesh
        self.basis = Basis(mesh, ELEMENT, intorder=INTORDER)
        self.N = self.basis.N
        self.groups: dict[tuple[str, bool], object] = {}
        for name, reg in (("ext1", EXT1), ("gap", GAP), ("ext2", EXT2)):
            for pml in (False, True):
                idx = self.fm.elements(region=reg, pml=pml)
                if idx.size:
                    self.groups[(name, pml)] = element_data(
                        Basis(mesh, ELEMENT, intorder=INTORDER, elements=idx))
        if lossy:
            walls = self.fm.facets["gap_wall"]
            if opts.walls == "all":
                walls = np.concatenate([walls, self.fm.facets["face"]])
            elif opts.walls != "gap":
                raise ValueError(f"walls must be 'gap' or 'all', got {opts.walls!r}")
            nu, Pr = air.nu, air.Pr
            dt = dv / np.sqrt(Pr)
            self.psi_v = self._field_function(1j * self.omega / nu, walls, dv)
            self.psi_h = self._field_function(1j * self.omega * Pr / nu, walls, dt)
        else:
            self.psi_v = np.ones(self.N, dtype=complex)
            self.psi_h = np.ones(self.N, dtype=complex)
        self.psi_q = {key: (interpolate(ed, self.psi_v), interpolate(ed, self.psi_h))
                      for key, ed in self.groups.items()}
        self.setup_seconds = time.perf_counter() - t0

    # ------------------------------------------------------------ field functions
    def _field_function(self, kappa2: complex, wall_facets: np.ndarray, delta: float) -> np.ndarray:
        """Psi = 1 - Phi with Laplacian(Phi) - kappa2 Phi = 0, Phi = 1 on the walls.

        Phi decays as exp(-n / delta) from a wall, so it is solved only on the
        elements within DECAY_LAYERS * delta of a wall (Phi = 0 beyond).
        """
        fm = self.fm
        mesh = fm.mesh
        cent = mesh.p[:, mesh.t].mean(axis=1)
        reach = DECAY_LAYERS * delta
        dist = _wall_distance(fm, wall_facets, cent, 0.5 * delta)
        diam = np.max(np.linalg.norm(mesh.p[:, mesh.t] - cent[:, None, :], axis=0), axis=0)
        near = np.nonzero(dist < reach + diam)[0]
        ed = element_data(Basis(mesh, ELEMENT, intorder=INTORDER, elements=near))
        wr = ed.x if self.layout.axisymmetric else 1.0
        A = bilinear(ed, ed, [(wr, "x", "x"), (wr, "z", "z"), (wr * kappa2, "v", "v")])
        zone = np.unique(ed.dofs)
        outside = np.setdiff1d(np.arange(self.N), zone)
        far_elems = np.setdiff1d(np.arange(mesh.t.shape[1]), near)
        rim = np.intersect1d(zone, np.unique(self.basis.element_dofs[:, far_elems])) if far_elems.size else np.array([], int)
        wall = self.basis.get_dofs(wall_facets).flatten()
        phi = np.zeros(self.N, dtype=complex)
        phi[wall] = 1.0
        fixed = np.union1d(wall, rim)
        free = np.setdiff1d(zone, fixed)
        A = A.tocsr()
        rhs = -(A[free][:, fixed] @ phi[fixed])
        phi[free] = lu(A[free][:, free]).solve(rhs)
        phi[outside] = 0.0
        return 1.0 - phi

    # ------------------------------------------------------------ pressure forms
    def pml_params(self, k_perp: float) -> dict:
        lay = self.layout
        x_lo, x_hi, z_lo, z_hi = lay.box
        a_over_k = self.opts.pml_decay / k_perp
        sides = lay.pml_sides
        return dict(x=(x_lo, x_hi, lay.pml, a_over_k, "x_lo" in sides, "x_hi" in sides),
                    z=(z_lo, z_hi, lay.pml, a_over_k, "z_lo" in sides, "z_hi" in sides))

    def coefs(self, ed, pp):
        """PML factors s_x, s_z and the radial weight at the quadrature points."""
        sx, xt = stretch(ed.x, *pp["x"])
        sz, _ = stretch(ed.z, *pp["z"])
        wr = xt if self.layout.axisymmetric else 1.0
        return sx, sz, wr

    def matrix(self, key, ky2: float, pp) -> sp.csr_matrix:
        """Pressure form on one element group."""
        ed = self.groups[key]
        Pv, Ph = self.psi_q[key]
        sx, sz, wr = self.coefs(ed, pp)
        ky2_e = np.where(self.fm.segmented[ed.tind], 0.0, ky2)[:, None]
        g, k2 = self.gamma, self.k**2
        c0 = wr * sx * sz * (Pv * ky2_e - k2 * (g - (g - 1.0) * Ph))
        return bilinear(ed, ed, [(wr * Pv * sz / sx, "x", "x"), (wr * Pv * sx / sz, "z", "z"), (c0, "v", "v")])

    def blocked(self, k_perp: float):
        """Blocked field on side 1 and its z derivative (functions of z)."""
        e = self.layout.exterior("ext1")
        if e.axis != "z":
            raise NotImplementedError("the face of side 1 must be normal to z")
        zf = e.face
        return (lambda z: 2.0 * np.cos(k_perp * (z - zf)),
                lambda z: -2.0 * k_perp * np.sin(k_perp * (z - zf)))

    @property
    def intensity(self) -> float:
        """Incident intensity of the unit wave.

        With a rigid floor on side 1 (a mirror plane), the wave with k_x = 0 is
        the limit of a coherent pair (a wave and its floor reflection, each of
        amplitude 1/2), whose intensity is half that of one unit wave. Then
        sigma_edge(w) = sigma_mid(2w), the mirror rule of level 1, and the
        diffuse-field doubling of the mean-square pressure at the floor holds.
        """
        base = 1.0 / (2.0 * self.air.rho0 * self.air.c0)
        try:
            mirror = self.layout.exterior("ext1").mirror is not None
        except KeyError:
            mirror = False
        return 0.5 * base if mirror else base

    # ------------------------------------------------------------ solve
    def solve(self, s: float = 0.0, keep_field: bool = False) -> Solution:
        t0 = time.perf_counter()
        if self.layout.axisymmetric and s != 0.0:
            raise ValueError("the axisymmetric model takes normal incidence only (s = 0)")
        k, k2, g = self.k, self.k**2, self.gamma
        ky2 = (k * s) ** 2
        k_perp = k * np.sqrt(max(1.0 - s * s, 1e-12))
        pp = self.pml_params(k_perp)
        mats = {key: self.matrix(key, ky2, pp) for key in self.groups}
        K = sum(mats.values())
        A1 = sum(m for (name, _), m in mats.items() if name == "ext1")

        pb, dpb = self.blocked(k_perp)
        mouth1 = self.basis.get_dofs(self.fm.facets["mouth1"]).flatten()
        Bhat = np.zeros(self.N, dtype=complex)
        Bhat[mouth1] = pb(self.basis.doflocs[1, mouth1])
        # source where Psi differs from 1 on side 1: -a_Delta(p_b, q)
        F = np.zeros(self.N, dtype=complex)
        if self.lossy:
            for key, ed in self.groups.items():
                if key[0] != "ext1":
                    continue
                Pv, Ph = self.psi_q[key]
                sx, sz, wr = self.coefs(ed, pp)
                dP, dH = Pv - 1.0, Ph - 1.0
                F += linear(ed, [(wr * dP * sx / sz * dpb(ed.z), "z"),
                                 (wr * sx * sz * (dP * ky2 + k2 * (g - 1.0) * dH) * pb(ed.z), "v")])
        rhs = A1 @ Bhat - F

        D = self.basis.get_dofs(self.fm.facets["outer"]).flatten()
        I = np.setdiff1d(np.arange(self.N), D)
        X = np.zeros(self.N, dtype=complex)
        X[I] = lu(K[I][:, I]).solve(rhs[I])

        scale = 1.0 / (2.0 * self.omega * self.air.rho0)
        if self.layout.axisymmetric:
            scale *= 2.0 * np.pi
        Phi = X - Bhat

        def absorbed(Y, M):
            return scale * float(np.imag(np.conj(Y) @ (M @ Y)))

        W1 = sum(absorbed(Phi, m) for (n, _), m in mats.items() if n == "ext1")
        Wg = sum(absorbed(X, m) for (n, _), m in mats.items() if n == "gap")
        W2 = sum(absorbed(X, m) for (n, _), m in mats.items() if n == "ext2")
        Wt = sum(absorbed(X, m) for (n, pml), m in mats.items() if n == "ext2" and pml)
        # extinction: work of the blocked field on the scattered field
        Wext = -scale * float(np.imag(np.conj(Bhat) @ (A1 @ Phi) + np.conj(X) @ F))
        return Solution(self.f, s, Wt / self.intensity, Wt, Wext, W1, Wg, W2, self.intensity,
                        self.N, time.perf_counter() - t0, self.setup_seconds, "pml",
                        X if keep_field else None)


class OperatorModel(SlnsModel):
    """Level 3 with the exact half-plane operator on the mouths (exteriors not meshed)."""

    def __init__(self, layout: Layout, f: float, air: Air = Air(), lossy: bool = True,
                 opts: Options = Options()):
        if layout.axisymmetric:
            raise NotImplementedError("the half-plane operator is implemented for slits only")
        super().__init__(geometry.gap_only(layout), f, air, lossy, opts)

    def solve(self, s: float = 0.0, keep_field: bool = False) -> Solution:
        t0 = time.perf_counter()
        k = self.k
        ky2 = (k * s) ** 2
        k_perp = k * np.sqrt(max(1.0 - s * s, 1e-12))
        A = sum(self.matrix(key, ky2, self.pml_params(k_perp)) for key in self.groups)
        pb, _ = self.blocked(k_perp)
        K = A.tolil()
        rhs = np.zeros(self.N, dtype=complex)
        ops = {}
        for side in (1, 2):
            op = MouthOperator(self.fm, self.basis, self.fm.facets[f"mouth{side}"],
                               self.layout.exterior(f"ext{side}"), k_perp)
            op.c = op.blocked_load(pb) if side == 1 else np.zeros(op.nf, dtype=complex)
            # Schur complement of lambda = G^-1 (B p - c):  A p - B^T lambda = 0
            S = op.B.T @ np.linalg.solve(op.G, op.B)
            ix = np.ix_(op.dofs, op.dofs)
            K[ix] = K[ix].toarray() - S
            rhs[op.dofs] -= op.B.T @ np.linalg.solve(op.G, op.c)
            ops[side] = op
        X = lu(K.tocsr()).solve(rhs)
        rw = self.air.rho0 * self.omega
        out = {}
        for side, op in ops.items():
            lam = np.linalg.solve(op.G, op.B @ X[op.dofs] - op.c)
            vn = -lam / (1j * rw)        # velocity out of the gap, per facet
            out[side] = (lam, vn)
        scale = 1.0 / (2.0 * self.omega * self.air.rho0)
        Wg = scale * float(np.imag(np.conj(X) @ (A @ X)))
        op2 = ops[2]
        Wt = 0.5 * float(np.real(np.sum(np.conj(out[2][1]) * (op2.B @ X[op2.dofs]))))
        op1 = ops[1]
        lam1, vn1 = out[1]
        W1 = 0.5 * float(np.real(np.sum(np.conj(vn1) * (op1.G @ lam1))))
        Wext = -0.5 * float(np.real(np.sum(np.conj(vn1) * op1.c)))
        return Solution(self.f, s, Wt / self.intensity, Wt, Wext, W1, Wg, Wt, self.intensity,
                        self.N, time.perf_counter() - t0, self.setup_seconds, "operator",
                        X if keep_field else None)


def piston_impedance(width: float, f: float, s: float = 0.0, air: Air = Air(), **options):
    """Radiation impedance of a uniform piston strip in a rigid wall (test V11).

    Returns (Z_fem, Z_exact): mean pressure on the strip divided by its volume
    velocity per unit length, from the PML exterior of level 3 and from the
    exact double integral of the half-plane Green function.
    """
    from .halfspace import strip_impedance

    opts = replace(Options(), **options)
    lay = geometry.piston_layout(width, box=opts.box, pml=opts.pml)
    m = SlnsModel(lay, f, air, lossy=False, opts=opts)
    k_perp = m.k * np.sqrt(1.0 - s * s)
    pp = m.pml_params(k_perp)
    K = sum(m.matrix(key, (m.k * s) ** 2, pp) for key in m.groups)
    fm = m.fm
    face = fm.facets["face"]
    mid = fm.mesh.p[0, fm.mesh.facets[:, face]].mean(axis=0)
    piston = face[np.abs(mid) < 0.5 * width]
    op = MouthOperator(fm, m.basis, piston, lay.exterior("ext1"), k_perp)
    V = 1.0                                   # piston velocity into the fluid (-z)
    rw = air.rho0 * m.omega
    load = np.zeros(m.N, dtype=complex)
    load[op.dofs] = op.B.sum(axis=0) * (1j * rw * V)   # a(p, q) = Int dp/dz q over the piston
    D = m.basis.get_dofs(fm.facets["outer"]).flatten()
    I = np.setdiff1d(np.arange(m.N), D)
    X = np.zeros(m.N, dtype=complex)
    X[I] = lu(K[I][:, I]).solve(load[I])
    p_mean = np.sum(op.B @ X[op.dofs]) / width
    return p_mean / (V * width), strip_impedance(k_perp, width, air.rho0, m.omega)


def layout_of(gap, opts: Options) -> Layout:
    """Rectangle layout of a gap shape (a Layout is returned unchanged)."""
    if isinstance(gap, Layout):
        return gap
    if isinstance(gap, SlitGap):
        return geometry.slit_layout(gap, box=opts.box, pml=opts.pml, align=opts.align)
    if isinstance(gap, HoleGap):
        return geometry.hole_layout(gap, box=opts.box, pml=opts.pml)
    raise TypeError(f"level 3 cannot model {type(gap).__name__}")


def _method(gap, f, s, air: Air, opts: Options) -> str:
    """Exterior method for one frequency and angle ("pml" or "operator")."""
    method = opts.method
    if method == "auto":
        k_perp = 2 * np.pi * f / air.c0 * np.sqrt(max(1.0 - s * s, 0.0))
        grazing = k_perp * opts.box < opts.kbox_switch and isinstance(gap, SlitGap)
        method = "operator" if grazing and opts.walls == "gap" else "pml"
    if method not in ("pml", "operator"):
        raise ValueError(f"unknown method {opts.method!r}")
    return method


def model(gap, f, air: Air = Air(), lossy: bool = True, s: float = 0.0, **options) -> SlnsModel:
    """Build the level-3 model for these arguments (mesh and field functions)."""
    opts = replace(Options(), **options)
    cls = OperatorModel if _method(gap, f, s, air, opts) == "operator" else SlnsModel
    return cls(layout_of(gap, opts), f, air, lossy, opts)


def solve(gap, f, s: float = 0.0, air: Air = Air(), lossy: bool = True, keep_field: bool = False,
          **options) -> Solution:
    """Solve level 3 for one frequency and one angle. Options: see `Options`."""
    return model(gap, f, air, lossy, s, **options).solve(s, keep_field=keep_field)


def sigma_slns(gap, f, s=0.0, air: Air = Air(), lossy: bool = True, **options):
    """Transmission cross-section at level 3 (m per m of slit, or m^2 for a hole).

    f and s broadcast. The mesh and the field functions are built once per
    frequency (and per exterior method) and reused for every angle.
    """
    opts = replace(Options(), **options)
    fb, sb = np.broadcast_arrays(np.asarray(f, float), np.asarray(s, float))
    out = np.empty(fb.shape)
    order = sorted(np.ndindex(fb.shape), key=lambda i: fb[i])
    models: dict[tuple[float, str], SlnsModel] = {}
    for idx in order:
        fv, sv = float(fb[idx]), float(sb[idx])
        key = (fv, _method(gap, fv, sv, air, opts))
        if key not in models:
            models = {k: m for k, m in models.items() if k[0] == fv}   # keep one frequency in memory
            models[key] = model(gap, fv, air, lossy, sv, **options)
        out[idx] = models[key].solve(sv).sigma
    return float(out) if out.ndim == 0 else out


levels.register("slns", sigma_slns, vectorized=True)
