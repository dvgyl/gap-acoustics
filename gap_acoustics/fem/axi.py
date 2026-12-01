"""Axisymmetric openings in a rigid baffle or a tube with lossless leads.

The axial origin is the upstream face. Distances are in metres. A cell
has a through passage, a radial neck and an annular chamber in the wall.
The leads in the duct have radius equal to the outer passage radius.
"""
from dataclasses import dataclass, replace

import numpy as np
from skfem import Basis, BilinearForm, ElementTriP2, FacetBasis, LinearForm, asm
from skfem.helpers import dot, grad

from ..air import Air
from .mesh import Exterior, Layout, Rect, Sizing, build_mesh
from .slns import Options, SlnsModel, lu


@dataclass(frozen=True)
class Cell:
    """Radii of the passage and radial chamber dimensions."""

    inner: float
    outer: float
    neck_length: float
    neck_width: float
    chamber_depth: float
    chamber_width: float

    @property
    def chamber_radius(self):
        return self.outer + self.neck_length + self.chamber_depth

    @property
    def volume(self):
        root = self.outer + self.neck_length
        return np.pi * ((root**2 - self.outer**2) * self.neck_width
                        + (self.chamber_radius**2 - root**2) * self.chamber_width)


@dataclass(frozen=True)
class Window:
    depth: float
    cells: tuple[Cell, ...]

    def __post_init__(self):
        if not self.cells or self.depth <= 0:
            raise ValueError("Specify a positive wall depth and at least one passage.")
        last = 0.
        for i, c in enumerate(self.cells):
            if not (0 <= last <= c.inner < c.outer and 0 < c.neck_width <= c.chamber_width < self.depth
                    and c.neck_length > 0 and c.chamber_depth > 0):
                raise ValueError("Check the cell dimensions and the radial order.")
            last = c.chamber_radius
            if i + 1 < len(self.cells) and last >= self.cells[i + 1].inner:
                raise ValueError("Leave a solid wall between adjacent cells.")

    @property
    def radius(self):
        return self.cells[-1].outer

    def layout(self, setting, loaded, opts):
        if setting not in ("wall", "duct"):
            raise ValueError("Select wall or duct.")
        d = self.depth
        rects = []
        for c in self.cells:
            rects.append(Rect(c.inner, c.outer, 0., d, "gap"))
            if loaded:
                root = c.outer + c.neck_length
                for r0, r1, width in ((c.outer, root, c.neck_width),
                                      (root, c.chamber_radius, c.chamber_width)):
                    rects.append(Rect(r0, r1, (d-width)/2, (d+width)/2, "gap"))
        radial = tuple(sorted({v for b in rects for v in (b.x0, b.x1) if v > 0}))
        axial = tuple(sorted({v for b in rects for v in (b.z0, b.z1)}))
        wall = setting == "wall"
        # The chamber can extend outside the duct leads within the baffle.
        r = max(radial) + opts.box if wall else self.radius
        edge = r + (opts.pml if wall else 0.)
        rects.extend((Rect(0., edge, -opts.box-opts.pml, 0., "ext1"),
                      Rect(0., edge, d, d+opts.box+opts.pml, "ext2")))
        sides = ("z_lo", "z_hi") + (("x_hi",) if wall else ())
        return Layout(tuple(rects), (0., r, -opts.box, d+opts.box), opts.pml, sides,
                      (Exterior("ext1", "z", 0., -1), Exterior("ext2", "z", d, 1)),
                      radial, axial, axisymmetric=True)


def solve(window, f, *, setting="wall", loaded=True, lossy=False, air=Air(), opts=None):
    """Return the power balance and downstream volume flux per unit blocked pressure."""
    if f <= 0:
        raise ValueError("The frequency must be positive.")
    if opts is None:
        length = max(2*window.radius, 0.16*air.c0/f)
        opts = Options(box=length, pml=length, refine=0.65)
    model = SlnsModel(window.layout(setting, loaded, opts), f, air, lossy, opts)
    sol = model.solve(keep_field=True)
    mouth = model.basis.get_dofs(model.fm.facets["mouth2"]).flatten()
    # The exterior reaction gives the weak normal flux with the radial measure.
    pp = model.pml_params(model.k)
    reaction = sum((model.matrix(key, 0., pp) @ sol.p)[mouth].sum()
                   for key in model.groups if key[0] == "ext2")
    y21 = np.pi * reaction / (1j * model.omega * air.rho0)
    sol.p = None
    return sol, y21


@LinearForm
def _area(v, w):
    return 2*np.pi*w.x[0]*v


def piston(radius, f, *, air=Air(), refine=0.8):
    """Prescribe uniform velocity on a baffled disc. Return pressure per volume flux."""
    length = max(1.5*radius, 0.18*air.c0/f)
    opts = Options(box=length, pml=length, refine=refine)
    edge = radius + length
    layout = Layout((Rect(0., edge+length, -2*length, 0., "ext1"),),
                    (0., edge, -length, 0.), length, ("z_lo", "x_hi"),
                    (Exterior("ext1", "z", 0., -1),), (0., radius), (0.,), True)
    model = SlnsModel(layout, f, air, False, opts)
    face = model.fm.facets["face"]
    mid = model.fm.mesh.p[:, model.fm.mesh.facets[:, face]].mean(axis=1)
    disk = face[(mid[0] < radius) & np.isclose(mid[1], 0.)]
    weights = asm(_area, FacetBasis(model.fm.mesh, ElementTriP2(), facets=disk))
    pp = model.pml_params(model.k)
    matrix = sum(model.matrix(key, 0., pp) for key in model.groups)
    fixed = model.basis.get_dofs(model.fm.facets["outer"]).flatten()
    free = np.setdiff1d(np.arange(model.N), fixed)
    p = lu(matrix[free][:, free]).solve(1j*model.omega*air.rho0*weights[free]/(2*np.pi))
    return (weights[free] @ p) / weights.sum()**2


@BilinearForm
def _kinetic(u, v, w):
    return 2*np.pi*w.x[0]*dot(grad(u), grad(v))


@BilinearForm
def _monopole(u, v, w):
    radius2 = np.sum(w.x**2, axis=0)
    return 2*np.pi*w.x[0]*np.sum(w.x*w.n, axis=0)*u*v/radius2


def conductivity(window, *, loaded=False, box_radii=16., refine=1.):
    """Compute Rayleigh conductivity from axisymmetric potential flow.

    Reflection symmetry halves the domain. A monopole Robin condition on
    the distant box represents the remaining half-space. Increase box_radii
    and refine independently to test the two discretization errors.
    """
    if box_radii <= 1 or refine <= 0:
        raise ValueError("Use a box larger than the aperture and a positive refinement.")
    edge = box_radii * max(c.chamber_radius for c in window.cells)
    layout = window.layout("wall", loaded, Options(box=edge, pml=edge))
    d = window.depth
    rects = tuple(Rect(b.x0, b.x1, b.z0-d/2, 0., "gap")
                  for b in layout.rects if b.region == "gap")
    rects += (Rect(0., edge, -edge-d/2, -d/2, "ext1"),)
    lay = Layout(rects, (0., edge, -edge-d/2, 0.), 0., (), (),
                 layout.fine_x, tuple(b.z0 for b in rects[:-1]), True)
    fm = build_mesh(lay, Sizing(window.radius/80, edge/8).refined(refine))
    mesh = fm.mesh
    basis = Basis(mesh, ElementTriP2())
    far = mesh.facets_satisfying(lambda x: np.isclose(x[0], edge) | np.isclose(x[1], -edge-d/2),
                                 boundaries_only=True)
    bc = mesh.facets_satisfying(lambda x: np.isclose(x[1], 0.), boundaries_only=True)
    matrix = (asm(_kinetic, basis)
              + asm(_monopole, FacetBasis(mesh, ElementTriP2(), facets=far))).tocsr()
    mid = basis.get_dofs(bc).flatten()
    free = np.setdiff1d(np.arange(basis.N), mid)
    phi = np.full(basis.N, .5)
    from scipy.sparse.linalg import spsolve
    phi[free] = spsolve(matrix[free][:, free], -(matrix[free][:, mid] @ phi[mid]))
    return float((matrix @ phi)[mid].sum())


def static_fields(window, frequencies=(.0001, .001, .01, 5.), *, loaded=True,
                  setting="duct", air=Air(), refine=.65, box_radii=5.):
    """Solve the bounded Stokes problem and its thermoviscous perturbation.

    Both ports have a uniform normal stress. In the duct each port also
    has the regular plane-wave resistance. The pressure-release option
    terminates at the mouths and omits access resistance and exterior mass.
    The wall option includes finite reservoirs with distant stress ports.
    The heat flux at each terminal is zero. Solid walls are isothermal.
    """
    from scipy.sparse import bmat, csr_matrix
    from scipy.sparse.linalg import spsolve
    from skfem import ElementTriP1, ElementVector
    from .geometry import gap_only

    if setting not in ("duct", "pressure_release", "wall"):
        raise ValueError("Select duct, pressure_release or wall.")
    if not air.thermal:
        raise ValueError("The mixed field calculation requires thermally conducting air.")
    length = box_radii*window.radius
    edge = max(c.chamber_radius for c in window.cells)+length
    base = window.layout("wall", loaded, Options(box=length, pml=0.))
    lay = gap_only(base)
    scale = min(c.outer-c.inner for c in window.cells)
    hfar = scale/2
    if setting == "wall":
        # Truncate both reservoirs on identical surfaces for each comparison.
        rects = tuple(replace(r, x1=edge) if r.region != "gap" else r for r in base.rects)
        lay = replace(base, rects=rects, box=(0., edge, -length, window.depth+length), pml_sides=())
        hfar = max(length/4, hfar)
    fm = build_mesh(lay, Sizing(scale/30., hfar).refined(refine))
    walls = fm.facets["gap_wall"]
    ports = [fm.facets[f"mouth{i}"] for i in (1, 2)]
    if setting == "wall":
        ports = [fm.mesh.facets_satisfying(
            lambda x: (sgn*(x[1]-face) > 0) & (np.isclose(x[0], edge) | np.isclose(x[1], face+sgn*length)),
            boundaries_only=True) for sgn, face in ((-1, 0.), (1, window.depth))]
        walls = np.r_[walls, np.setdiff1d(fm.facets["face"], np.concatenate(ports))]
    vel = Basis(fm.mesh, ElementVector(ElementTriP2()), intorder=5)
    scalar = Basis(fm.mesh, ElementTriP1(), intorder=5)

    def div(u, r):
        return u.grad[0, 0]+u.grad[1, 1]+u[0]/r

    @BilinearForm
    def visc(u, v, w):
        r = w.x[0]
        strain = (u.grad[0, 0]*v.grad[0, 0] + u.grad[1, 1]*v.grad[1, 1]
                  + u[0]*v[0]/r**2 + .5*(u.grad[0, 1]+u.grad[1, 0])*(v.grad[0, 1]+v.grad[1, 0]))
        return 4*np.pi*r*air.mu*(strain-div(u, r)*div(v, r)/3)

    @BilinearForm
    def continuity(u, q, w):
        return 2*np.pi*w.x[0]*div(u, w.x[0])*q

    @BilinearForm
    def inertia(u, v, w):
        return 2*np.pi*w.x[0]*air.rho0*dot(u, v)

    @BilinearForm
    def mass(p, q, w):
        return 2*np.pi*w.x[0]*p*q

    @LinearForm
    def axial_flux(v, w):
        return 2*np.pi*w.x[0]*dot(w.n, v)

    fixed_u = np.union1d(vel.get_dofs(walls).flatten(),
                         vel.get_dofs(fm.facets["axis"]).all(["u^1"]))
    free = np.setdiff1d(np.arange(vel.N), fixed_u)
    heat = np.setdiff1d(np.arange(scalar.N), scalar.get_dofs(walls).flatten())
    qport = [sign*asm(axial_flux, FacetBasis(fm.mesh, vel.elem, facets=port))[free]
             for sign, port in zip((-1., 1.), ports)]
    A = asm(visc, vel).tocsr()[free][:, free]
    Z = air.Z0/(np.pi*window.radius**2) if setting == "duct" else 0.
    for q in qport:
        sparse_q = csr_matrix(q[None, :])
        A += Z*(sparse_q.T @ sparse_q)
    G = asm(continuity, vel, scalar).tocsr()[:, free]
    M = asm(inertia, vel).tocsr()[free][:, free]
    P = asm(mass, scalar).tocsr()
    cp = air.gamma*air.p_atm/((air.gamma-1)*air.rho0*air.T_kelvin)
    conduction = air.mu*cp/air.Pr*asm(_kinetic, scalar).tocsr()[heat][:, heat]
    n = len(free)
    rhs = np.r_[qport[0], np.zeros(scalar.N)]
    stokes = bmat([[A, -G.T], [G, None]], format="csc")
    x = spsolve(stokes, rhs)
    u, phi = x[:n], x[n:]
    q0 = qport[1] @ u
    r = 1/q0
    inertance = (u @ (M @ u))/q0**2
    storage = phi @ (P @ (1-phi))/air.p_atm
    tau = inertance/r + r*storage
    slope = []
    for f in frequencies:
        s = 2j*np.pi*f
        matrix = bmat([[A+s*M, -G.T, None],
                       [G, s*P/air.p_atm, -s*P[:, heat]/air.T_kelvin],
                       [None, -s*P[heat], conduction+s*air.rho0*cp*P[heat][:, heat]]], format="csc")
        sol = spsolve(matrix, np.r_[rhs, np.zeros(len(heat))])
        y = qport[1] @ sol[:n]
        slope.append({"f_hz": f, "y21": [y.real, y.imag], "phase_delay_s": -np.angle(y/q0)/s.imag})
    return {"r_total_pa_s_m3": r, "inertance_kg_m4": inertance, "volume_storage_m3_pa": storage,
            "tau_s": tau, "phase": slope, "dofs": n+scalar.N+len(heat),
            "flux_residual": abs((qport[0]-qport[1]) @ u)/q0}


class HalfCellModes:
    """Neumann-to-pressure map of one symmetric half cell in ideal air.

    The quadratic finite element eigenvectors span the discrete pressure
    space. Even and odd fields have separate midplane boundary conditions.
    The physical port flux is constant on each of several annuli.
    """
    def __init__(self, cell, depth, loaded, ports, refine):
        from scipy.linalg import eigh
        from skfem import MeshTri
        from .mesh import graded_nodes

        a = cell.outer
        d = depth/2
        rb = a+cell.neck_length
        segments = [(cell.inner, a, 0., d)]
        if loaded:
            segments.extend([(a, rb, d-cell.neck_width/2, d),
                             (rb, cell.chamber_radius, d-cell.chamber_width/2, d)])
        # Cluster flux basis edges at the lips, where the velocity is singular.
        t = (1-np.cos(np.linspace(0., np.pi, ports+1)))/2
        self.edges = cell.inner+(a-cell.inner)*t
        self.area = np.pi*np.diff(self.edges**2)
        def axis(p):
            b = sorted({r[i] for r in segments for i in (p, p+1)})
            if p == 0:
                b = sorted(set(b) | set(self.edges))
                # Computed endpoints can differ from the geometry by one ulp.
                b = list(np.unique(np.round(b, 13)))
            h = .003/refine
            return graded_nodes(b, np.minimum(h, .0008/refine)*np.ones(len(b)),
                                h*np.ones(len(b)-1), .45)
        mesh = MeshTri.init_tensor(axis(0), axis(2))
        x, z = mesh.p[:, mesh.t].mean(axis=1)
        inside = np.zeros_like(x, bool)
        for r0, r1, z0, z1 in segments:
            inside |= (x > r0) & (x < r1) & (z > z0) & (z < z1)
        mesh = mesh.remove_elements(np.flatnonzero(~inside))
        elem = ElementTriP2()
        basis = Basis(mesh, elem)
        mass = asm(_acoustic_mass, basis).toarray()
        stiff = asm(_kinetic, basis).toarray()
        port = []
        for lo, hi, area in zip(self.edges[:-1], self.edges[1:], self.area):
            facets = mesh.facets_satisfying(lambda x: np.isclose(x[1], 0.) & (lo < x[0]) & (x[0] < hi),
                                            boundaries_only=True)
            port.append(asm(_area, FacetBasis(mesh, elem, facets=facets))/area)
        port = np.array(port).T
        fixed = basis.get_dofs(mesh.facets_satisfying(lambda x: np.isclose(x[1], d))).flatten()
        self.modes = []
        for odd in (False, True):
            free = np.setdiff1d(np.arange(basis.N), fixed if odd else [])
            if len(free) > 3000:
                raise ValueError("Reduce the cell mesh size in degrees of freedom.")
            ev, modes = eigh(stiff[np.ix_(free, free)], mass[np.ix_(free, free)], driver="gvd")
            trace = modes.T @ port[free]
            if not odd:
                ev[0] = 0.
                trace[0] = 1/np.sqrt(mass.sum())
            self.modes.append((ev, (trace[:, :, None]*trace[:, None, :]).reshape(len(ev), -1)))

    def impedance(self, f, odd, air):
        ev, residues = self.modes[odd]
        k = 2*np.pi*f/air.c0
        return ((1j*2*np.pi*f*air.rho0)[:, None]/(ev[None, :]-k[:, None]**2)
                @ residues).reshape(len(f), len(self.area), len(self.area))


@BilinearForm
def _acoustic_mass(u, v, w):
    return 2*np.pi*w.x[0]*u*v


def _disc_overlap(t, a, b):
    """Area common to two discs at centre separation t."""
    if min(a, b) <= 0:
        return np.zeros_like(t)
    inside = t <= abs(a-b)
    lens = (~inside) & (t < a+b)
    out = np.where(inside, np.pi*min(a, b)**2, 0.)
    d = t[lens]
    u, v = (d*d+a*a-b*b)/(2*d*a), (d*d+b*b-a*a)/(2*d*b)
    delta = ((a+b)**2-d*d)*(d*d-(a-b)**2)
    out[lens] = a*a*np.arccos(np.clip(u, -1., 1.))+b*b*np.arccos(np.clip(v, -1., 1.))-.5*np.sqrt(delta)
    return out


def annular_radiation(f, bands, setting, air=Air(), duct_modes=220):
    """Galerkin impedance of coaxial annuli in a half-space or rigid lead."""
    from scipy import special
    from ..mm.quad import gauss01
    f = np.asarray(f)
    k = 2*np.pi*f/air.c0
    bands = np.asarray(bands)
    area = np.pi*(bands[:, 1]**2-bands[:, 0]**2)
    m = len(area)
    if setting == "duct":
        radius = max(bands[:, 1])
        roots = special.jn_zeros(1, duct_modes)
        beta = roots/radius
        b = bands[..., None]
        proj = (2*np.pi*np.diff(b*special.j1(b*beta), axis=1)[:, 0]/(area[:, None]*beta))
        proj /= np.sqrt(np.pi*radius**2)*special.j0(roots)
        proj = np.c_[np.full(m, 1/np.sqrt(np.pi*radius**2)), proj]
        kz = np.sqrt((k[:, None]**2-np.r_[0., beta]**2).astype(complex))
        kz = np.where(kz.imag > 0, -kz, kz)
        return ((2*np.pi*f*air.rho0)[:, None]/kz @
                (proj[:, None]*proj[None, :]).reshape(m*m, -1).T).reshape(-1, m, m)
    if setting != "wall":
        raise ValueError("Select wall or duct.")
    # Integrate over the distance between source and receiver. Each ring
    # overlap is a signed sum of four disc overlaps.
    radii = np.unique(bands)
    edges = np.unique(np.round(np.r_[abs(radii[:, None]-radii).ravel(),
                                     (radii[:, None]+radii).ravel()], 13))
    points, weights = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        t, wt = gauss01(max(12, int((hi-lo)*max(abs(k)))+4))
        # The cosine substitution removes square roots at tangency.
        points.extend(lo+(hi-lo)*(1-np.cos(np.pi*t))/2)
        weights.extend(wt*(hi-lo)*np.pi/2*np.sin(np.pi*t))
    distance = np.array(points)
    overlap = {(a, b): _disc_overlap(distance, a, b) for a in radii for b in radii if a <= b}
    def lens(a, b):
        return overlap[min(a, b), max(a, b)]
    kernel = np.empty((len(distance), m, m))
    for i, (a0, a1) in enumerate(bands):
        for j, (b0, b1) in enumerate(bands[:i+1]):
            values = (lens(a1, b1)-lens(a0, b1)-lens(a1, b0)+lens(a0, b0))/(area[i]*area[j])
            kernel[:, i, j] = kernel[:, j, i] = values
    kernel = np.asarray(weights)[:, None]*kernel.reshape(len(distance), -1)
    out = np.empty((len(f), m, m), complex)
    for i in range(0, len(f), 128):
        sl = slice(i, i+128)
        ft = np.exp(-1j*k[sl, None]*distance) @ kernel
        out[sl] = (2j*np.pi*f[sl, None]*air.rho0*ft).reshape(-1, m, m)
    return out


def modal_transfer(window, f, setting, *, ports=5, refine=.8, air=Air(), return_flux=False):
    """On-axis flux ratio for the loaded and bare ideal-air windows."""
    f = np.asarray(f)
    if f.ndim != 1 or f.size == 0 or np.any(f.real <= 0) or np.any(f.imag > 0):
        raise ValueError("Supply a vector of positive frequencies.")
    cells = [[HalfCellModes(c, window.depth, loaded, ports, refine) for c in window.cells]
             for loaded in (False, True)]
    bands = np.concatenate([np.column_stack((c.edges[:-1], c.edges[1:])) for c in cells[0]])
    q = [[], []]
    # Bound the exterior and interior matrix storage for wide frequency grids.
    for offset in range(0, len(f), 512):
        ff = f[offset:offset+512]
        z = annular_radiation(ff, bands, setting, air)
        for side, config in enumerate(cells):
            flows = []
            for odd in (False, True):
                m = z.copy()
                for i, cell in enumerate(config):
                    sl = slice(i*ports, (i+1)*ports)
                    m[:, sl, sl] += cell.impedance(ff, odd, air)
                v = np.linalg.solve(m, np.ones((*m.shape[:2], 1)))
                flows.append(v.sum(axis=1)[:, 0])
            q[side].extend((flows[1]-flows[0])/2)
    q = np.asarray(q)
    return q if return_flux else q[1]/q[0]
