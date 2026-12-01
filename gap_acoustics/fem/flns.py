"""Level 4: full linearized Navier-Stokes (LNS), finite elements. Benchmark only.

Unknowns on the cross-section (x, z), fields exp(+i omega t), normal incidence
(k_y = 0), scaled to pressure units:

    V = rho0 c0 v (velocity, second-order triangles, two components)
    P = p          (pressure, first-order triangles: Taylor-Hood pair)
    T = rho0 c_p tau (temperature tau, second-order triangles)

Equations, with k = omega / c0, l_v = nu / c0, l_h = nu / (Pr c0) and the
Stokes hypothesis (no bulk viscosity):

    i k V + grad P - l_v div tau(V) = 0,     tau(V) = grad V + grad V^T - (2/3) div V I
    i k (gamma P - (gamma - 1) T) + div V = 0
    i k (T - P) - l_h Laplacian T = 0

All walls are no-slip and isothermal (V = 0, T = 0), the outer wall faces
included. The exteriors are meshed inside a box with a perfectly matched
layer, as in level 3. The energy equation is weighted by (gamma - 1), so the
real part of the form, divided by 2 rho0 c0, is the absorbed power.

Drive: a plane wave of unit amplitude falls on side 1. Its blocked field over
the infinite no-slip isothermal face (incident and reflected acoustic waves
plus the thermal mode) is computed exactly in one dimension. On side 1 the
unknown is the scattered field; the jump on the mouth enters as a lift, and
the traction and heat flux of the blocked field on the mouth as a load.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from skfem import Basis, ElementTriP1, ElementTriP2

from .. import levels
from ..air import Air
from ..shapes import SlitGap
from . import geometry
from .assemble import bilinear, element_data, interpolate_grad
from .mesh import EXT1, EXT2, GAP, Layout, Sizing, build_mesh
from .slns import lu, stretch

__all__ = ["Options", "Solution", "FlnsModel", "blocked_field", "solve", "sigma_flns"]

P2, P1 = ElementTriP2(), ElementTriP1()
INTORDER = 5


@dataclass(frozen=True)
class Options:
    """Numerical options of level 4 (see slns.Options for the meaning)."""

    box: float = 15e-3
    pml: float = 10e-3
    pml_decay: float = 8.0
    refine: float = 1.0
    wall_cells: float = 4.0
    far_cells: float = 12.0
    align: str = "centre"


@dataclass
class Solution:
    """Result of one solve for an incident wave of unit pressure amplitude (powers in W/m)."""

    f: float
    sigma: float
    W_t: float            # power into the PML of side 2
    W_1: float            # power absorbed on side 1 (scattered field: PML and face loss)
    W_gap: float          # power dissipated inside the gap (volume integral)
    W_2: float            # power absorbed on side 2 (PML and face loss)
    W_in: float           # line integral of the energy flux into the gap through mouth 1
    W_out: float          # line integral of the energy flux out of the gap through mouth 2
    intensity: float
    ndofs: int
    seconds: float
    fields: dict | None = field(default=None, repr=False)

    @property
    def absorbed_check(self) -> float:
        """Relative difference between (W_in - W_out) and the dissipation in the gap (test V9)."""
        return (self.W_in - self.W_out - self.W_gap) / self.W_gap


def _modes(k, lv, lh, gamma):
    """Wavenumbers of the acoustic and thermal plane modes exp(-i K z), and the mode vectors."""
    a, b = 4.0 / 3.0 * lv, lh
    coeffs = [b + 1j * k * gamma * a * b, 1j * k - k**2 * (gamma * b + a), -1j * k**3]
    X = np.roots(coeffs)
    Xa = X[np.argmin(np.abs(X - k**2))]
    Xt = X[np.argmax(np.abs(X - k**2))]
    Ka = np.sqrt(Xa)
    Ka = Ka if Ka.real > 0 else -Ka
    Kt = np.sqrt(Xt)
    Kt = Kt if Kt.imag > 0 else -Kt

    def vec(K):
        X2 = K * K
        return np.array([1j * K / (1j * k + a * X2), 1.0, 1j * k / (1j * k + b * X2)])  # (V, P, T)

    return Ka, Kt, vec


def blocked_field(k, lv, lh, gamma):
    """Blocked field over a no-slip isothermal face at zeta = 0, fluid at zeta < 0.

    Returns a function zeta -> (V_z, P, T, dV_z/dzeta, dT/dzeta) for an incident
    acoustic wave of unit pressure amplitude at the face.
    """
    Ka, Kt, vec = _modes(k, lv, lh, gamma)
    ua, ur, ut = vec(Ka), vec(-Ka), vec(Kt)
    M = np.array([[ur[0], ut[0]], [ur[2], ut[2]]])
    R, C = np.linalg.solve(M, -np.array([ua[0], ua[2]]))
    Ks = np.array([Ka, -Ka, Kt])
    amps = np.array([1.0, R, C])
    U = np.array([ua, ur, ut]).T          # (3 components, 3 modes)

    def fieldfun(zeta):
        zeta = np.asarray(zeta, dtype=float)
        e = amps[:, None] * np.exp(-1j * Ks[:, None] * zeta.ravel()[None, :])     # (modes, n)
        val = U @ e
        der = U @ (e * (-1j * Ks[:, None]))
        sh = zeta.shape
        return (val[0].reshape(sh), val[1].reshape(sh), val[2].reshape(sh),
                der[0].reshape(sh), der[2].reshape(sh))

    fieldfun.R = R
    fieldfun.modes = (Ka, Kt)
    return fieldfun


class FlnsModel:
    """Level-4 model of one geometry at one frequency (normal incidence)."""

    def __init__(self, layout: Layout, f: float, air: Air = Air(), opts: Options = Options()):
        t0 = time.perf_counter()
        if layout.axisymmetric:
            raise NotImplementedError("level 4 is implemented for slits only")
        self.layout, self.f, self.air, self.opts = layout, float(f), air, opts
        self.omega = 2 * np.pi * self.f
        self.k = self.omega / air.c0
        self.lv = air.nu / air.c0
        self.lh = air.nu / (air.Pr * air.c0)
        self.gamma = air.gamma
        lam = air.c0 / self.f
        dv = float(air.delta_v(self.f))
        gap_rects = [r for r in layout.rects if r.region == "gap"]
        feature = min(min(r.x1 - r.x0, r.z1 - r.z0) for r in gap_rects)
        h_wall = min(dv / opts.wall_cells, feature / 40.0)
        h_far = min(lam / opts.far_cells, opts.box / 4.0)
        self.fm = build_mesh(layout, Sizing(h_wall, h_far).refined(opts.refine))
        mesh = self.fm.mesh
        self.b2 = Basis(mesh, P2, intorder=INTORDER)
        self.b1 = Basis(mesh, P1, intorder=INTORDER)
        self.N2, self.N1 = self.b2.N, self.b1.N
        # global layout: Vx, Vz, P, T
        self.off = {"Vx": 0, "Vz": self.N2, "P": 2 * self.N2, "T": 2 * self.N2 + self.N1}
        self.N = 3 * self.N2 + self.N1
        self.groups = {}
        for name, reg in (("ext1", EXT1), ("gap", GAP), ("ext2", EXT2)):
            for pml in (False, True):
                idx = self.fm.elements(region=reg, pml=pml)
                if idx.size:
                    self.groups[(name, pml)] = (
                        element_data(Basis(mesh, P2, intorder=INTORDER, elements=idx)),
                        element_data(Basis(mesh, P1, intorder=INTORDER, elements=idx)))
        self.setup_seconds = time.perf_counter() - t0

    def _pml(self, e2):
        lay = self.layout
        x_lo, x_hi, z_lo, z_hi = lay.box
        a = self.opts.pml_decay / self.k
        sx, _ = stretch(e2.x, x_lo, x_hi, lay.pml, a, "x_lo" in lay.pml_sides, "x_hi" in lay.pml_sides)
        sz, _ = stretch(e2.z, z_lo, z_hi, lay.pml, a, "z_lo" in lay.pml_sides, "z_hi" in lay.pml_sides)
        return sx, sz

    def matrix(self, key) -> sp.csr_matrix:
        """The LNS form on one element group, as a block matrix over (Vx, Vz, P, T)."""
        e2, e1 = self.groups[key]
        sx, sz = self._pml(e2)
        J = sx * sz
        ik, g, lv, lh = 1j * self.k, self.gamma, self.lv, self.lh
        B = {}
        # momentum
        B["Vx", "Vx"] = bilinear(e2, e2, [(J * ik, "v", "v"), (lv * J * (4 / 3) / sx**2, "x", "x"),
                                          (lv * J / sz**2, "z", "z")])
        B["Vz", "Vz"] = bilinear(e2, e2, [(J * ik, "v", "v"), (lv * J * (4 / 3) / sz**2, "z", "z"),
                                          (lv * J / sx**2, "x", "x")])
        c = lv * J / (sx * sz)
        B["Vx", "Vz"] = bilinear(e2, e2, [(-(2 / 3) * c, "x", "z"), (c, "z", "x")])
        B["Vz", "Vx"] = bilinear(e2, e2, [(-(2 / 3) * c, "z", "x"), (c, "x", "z")])
        B["Vx", "P"] = bilinear(e2, e1, [(-J / sx, "x", "v")])
        B["Vz", "P"] = bilinear(e2, e1, [(-J / sz, "z", "v")])
        # continuity
        B["P", "Vx"] = bilinear(e1, e2, [(J / sx, "v", "x")])
        B["P", "Vz"] = bilinear(e1, e2, [(J / sz, "v", "z")])
        B["P", "P"] = bilinear(e1, e1, [(J * ik * g, "v", "v")])
        B["P", "T"] = bilinear(e1, e2, [(-J * ik * (g - 1), "v", "v")])
        # energy, weighted by (gamma - 1)
        B["T", "T"] = bilinear(e2, e2, [((g - 1) * J * ik, "v", "v"), ((g - 1) * lh * J / sx**2, "x", "x"),
                                        ((g - 1) * lh * J / sz**2, "z", "z")])
        B["T", "P"] = bilinear(e2, e1, [(-(g - 1) * J * ik, "v", "v")])
        names = ["Vx", "Vz", "P", "T"]
        return sp.bmat([[B.get((r, c_)) for c_ in names] for r in names], format="csr")

    def _dofs(self, facets, names=("Vx", "Vz", "T")):
        d2 = self.b2.get_dofs(facets).flatten()
        out = [self.off[n] + d2 for n in names if n != "P"]
        if "P" in names:
            out.append(self.off["P"] + self.b1.get_dofs(facets).flatten())
        return np.concatenate(out) if out else np.array([], int)

    def _wall_dofs(self, slip: bool) -> np.ndarray:
        """Constrained dofs: walls (no-slip, isothermal, or slip if `slip`) and the PML end."""
        fac = self.fm.facets
        walls = np.concatenate([fac["gap_wall"], fac["face"]])
        out = [self._dofs(fac["outer"])]
        if not slip:
            out.append(self._dofs(walls))
        else:
            # slip and adiabatic: only the normal velocity is zero
            p = self.fm.mesh.p[:, self.fm.mesh.facets[:, walls]]
            vertical = np.abs(p[0, 1] - p[0, 0]) < np.abs(p[1, 1] - p[1, 0])
            out.append(self._dofs(walls[vertical], ("Vx",)))
            out.append(self._dofs(walls[~vertical], ("Vz",)))
        return np.unique(np.concatenate(out))

    def solve(self, keep_fields: bool = False, slip: bool = False) -> Solution:
        """Solve for the unit incident wave. slip=True makes every wall slip and adiabatic (a test case)."""
        t0 = time.perf_counter()
        mats = {key: self.matrix(key) for key in self.groups}
        K = sum(mats.values())
        A1 = sum(m for (n, _), m in mats.items() if n == "ext1")
        ext = self.layout.exterior("ext1")
        if ext.axis != "z" or ext.sign != -1:
            raise NotImplementedError("side 1 must be the half-space below a face normal to z")
        bf = blocked_field(self.k, self.lv, self.lh, self.gamma)
        Vb, Pb, Tb, dVb, dTb = bf(0.0)
        # lift: only the pressure of the blocked field is non-zero on the face
        m1 = self.fm.facets["mouth1"]
        pd = self.off["P"] + self.b1.get_dofs(m1).flatten()
        Bhat = np.zeros(self.N, dtype=complex)
        Bhat[pd] = Pb
        # load: -(traction and heat flux of the blocked field through mouth 1, normal +z)
        tz = -Pb + self.lv * (4.0 / 3.0) * dVb
        qz = (self.gamma - 1.0) * self.lh * dTb
        mesh = self.fm.mesh
        load = np.zeros(self.N, dtype=complex)
        nd, fd = self.b2.nodal_dofs[0], self.b2.facet_dofs[0]
        v = mesh.facets[:, m1]
        h = np.linalg.norm(mesh.p[:, v[1]] - mesh.p[:, v[0]], axis=0)
        for comp, val in (("Vz", tz), ("T", qz)):
            o = self.off[comp]
            np.add.at(load, o + nd[v[0]], val * h / 6)
            np.add.at(load, o + nd[v[1]], val * h / 6)
            np.add.at(load, o + fd[m1], val * 2 * h / 3)
        rhs = A1 @ Bhat - load

        D = self._wall_dofs(slip)
        I = np.setdiff1d(np.arange(self.N), D)
        X = np.zeros(self.N, dtype=complex)
        X[I] = lu(K[I][:, I]).solve(rhs[I])

        scale = 1.0 / (2.0 * self.air.rho0 * self.air.c0)
        Phi = X - Bhat

        def absorbed(Y, M):
            return scale * float(np.real(np.conj(Y) @ (M @ Y)))

        W1 = sum(absorbed(Phi, m) for (n, _), m in mats.items() if n == "ext1")
        Wg = sum(absorbed(X, m) for (n, _), m in mats.items() if n == "gap")
        W2 = sum(absorbed(X, m) for (n, _), m in mats.items() if n == "ext2")
        Wt = sum(absorbed(X, m) for (n, pml), m in mats.items() if n == "ext2" and pml)
        Wd = self.dissipation(X, "gap")
        W_in = self.mouth_flux(X, 1)
        W_out = self.mouth_flux(X, 2)
        intensity = 1.0 / (2.0 * self.air.rho0 * self.air.c0)
        fields = None
        if keep_fields:
            fields = {n: X[self.off[n]:self.off[n] + (self.N1 if n == "P" else self.N2)]
                      for n in ("Vx", "Vz", "P", "T")}
        return Solution(self.f, Wt / intensity, Wt, W1, Wd, W2, W_in, W_out, intensity, self.N,
                        time.perf_counter() - t0, fields)

    def _split(self, X):
        o, N2, N1 = self.off, self.N2, self.N1
        return (X[o["Vx"]:o["Vx"] + N2], X[o["Vz"]:o["Vz"] + N2], X[o["P"]:o["P"] + N1], X[o["T"]:o["T"] + N2])

    def dissipation(self, X, region: str) -> float:
        """Volume integral of the viscous and thermal dissipation (W/m) in a non-PML region."""
        e2, _ = self.groups[(region, False)]
        Vx, Vz, _, T = self._split(X)
        ax, az = interpolate_grad(e2, Vx)
        bx, bz = interpolate_grad(e2, Vz)
        tx, tz = interpolate_grad(e2, T)
        div = ax + bz
        txx = 2 * ax - (2 / 3) * div
        tzz = 2 * bz - (2 / 3) * div
        txz = az + bx
        visc = np.real(txx * np.conj(ax) + tzz * np.conj(bz) + txz * np.conj(az + bx))
        therm = np.abs(tx) ** 2 + np.abs(tz) ** 2
        dens = self.lv * visc + (self.gamma - 1.0) * self.lh * therm
        return float(np.sum(dens * e2.dx)) / (2.0 * self.air.rho0 * self.air.c0)

    def mouth_flux(self, X, side: int, n: int = 4001) -> float:
        """Line integral of (1/2) Re(p conj(v_n)) over a mouth, n into side 2 (W/m).

        The viscous and conductive parts of the energy flux are smaller by a
        factor of order k nu / c0 and are left out.
        """
        Vx, Vz, P, _ = self._split(X)
        m = self.fm.facets[f"mouth{side}"]
        pts = self.fm.mesh.p[:, self.fm.mesh.facets[:, m]]
        ext = self.layout.exterior(f"ext{side}")
        ax = 0 if ext.axis == "x" else 1
        along = 1 - ax
        lo, hi = pts[along].min(), pts[along].max()
        t = np.linspace(lo, hi, n)
        xy = np.zeros((2, n))
        xy[along] = t
        xy[ax] = ext.face
        xy[ax] -= ext.sign * 1e-9          # probe just inside the gap
        Pp = self.b1.probes(xy) @ P
        Vn = self.b2.probes(xy) @ (Vz if ax == 1 else Vx)   # positive along +axis: side 1 -> side 2
        flux = 0.5 * np.real(Pp * np.conj(Vn)) / (self.air.rho0 * self.air.c0)
        return float(np.trapezoid(flux, t))


def layout_of(gap, opts: Options) -> Layout:
    if isinstance(gap, Layout):
        return gap
    if isinstance(gap, SlitGap):
        return geometry.slit_layout(gap, box=opts.box, pml=opts.pml, align=opts.align)
    raise TypeError(f"level 4 cannot model {type(gap).__name__}")


def solve(gap, f, air: Air = Air(), keep_fields: bool = False, **options) -> Solution:
    """Solve level 4 for one frequency at normal incidence. Options: see `Options`."""
    opts = replace(Options(), **options)
    return FlnsModel(layout_of(gap, opts), f, air, opts).solve(keep_fields)


@levels.register("flns")
def sigma_flns(gap, f, s=0.0, air: Air = Air(), lossy: bool = True, **options) -> float:
    """Transmission cross-section at level 4 (normal incidence only, always lossy)."""
    if s != 0.0:
        raise ValueError("level 4 takes normal incidence only (s = 0)")
    if not lossy:
        raise ValueError("level 4 is the full viscous model; use level 3 with lossy=False")
    return solve(gap, f, air, **options).sigma
