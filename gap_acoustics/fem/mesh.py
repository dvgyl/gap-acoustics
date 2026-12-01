"""Structured, graded triangle meshes for unions of rectangles.

Every gap geometry of this project is a union of axis-aligned rectangles in
the cross-section (x across the gap, z through the wall). The mesh is a
tensor-product grid. Its lines pass through every rectangle edge. Next to a
wall or a corner a cell has the size `h_wall`. Away from them the size grows
linearly (growth factor `growth` per cell) up to a cap: 1/`gap_cells` of the
channel width inside a channel, `h_far` outside. Each grid cell in the fluid
is split into two right triangles.

A perfectly matched layer (PML) of thickness `pml` surrounds a rectangular
physical box. The PML is part of the mesh; the solvers add the complex
stretching.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from skfem import MeshTri

__all__ = ["Rect", "Exterior", "Layout", "Sizing", "FemMesh", "graded_nodes", "build_mesh"]

GAP, EXT1, EXT2 = 0, 1, 2
_REGION_CODE = {"gap": GAP, "ext1": EXT1, "ext2": EXT2}


@dataclass(frozen=True)
class Rect:
    """One fluid rectangle [x0, x1] x [z0, z1].

    region      "gap" (inside the wall), "ext1" (side 1, the incident side) or
                "ext2" (side 2).
    segmented   True inside the cells of a segmented groove: k_y = 0 there.
    """

    x0: float
    x1: float
    z0: float
    z1: float
    region: str
    segmented: bool = False

    def __post_init__(self) -> None:
        if not (self.x1 > self.x0 and self.z1 > self.z0):
            raise ValueError(f"empty rectangle {self}")
        if self.region not in _REGION_CODE:
            raise ValueError(f"unknown region {self.region!r}")


@dataclass(frozen=True)
class Exterior:
    """The flat wall face that holds the mouth of one side.

    axis    "z": the face is the line z = `face`; "x": the line x = `face`.
    sign    +1 if the fluid lies on the side of increasing coordinate, else -1.
    mirror  None for a half-plane. Otherwise the coordinate along the face of
            a second rigid wall normal to the face (a floor or a corner),
            which acts as a mirror.
    """

    region: str
    axis: str
    face: float
    sign: int
    mirror: float | None = None


@dataclass(frozen=True)
class Layout:
    """A geometry ready to mesh.

    rects        the fluid rectangles (they may touch but not overlap).
    box          (x_lo, x_hi, z_lo, z_hi) of the physical region; the PML lies
                 outside it.
    pml          PML thickness.
    pml_sides    which of ("x_lo", "x_hi", "z_lo", "z_hi") carry a PML.
    exteriors    one Exterior for "ext1" and one for "ext2".
    fine_x       x coordinates of wall lines (cell size h_wall there).
    fine_z       z coordinates of wall lines.
    axisymmetric True: x is the radius, and x = 0 is the axis.
    """

    rects: tuple[Rect, ...]
    box: tuple[float, float, float, float]
    pml: float
    pml_sides: tuple[str, ...]
    exteriors: tuple[Exterior, ...]
    fine_x: tuple[float, ...]
    fine_z: tuple[float, ...]
    axisymmetric: bool = False

    def exterior(self, region: str) -> Exterior:
        for e in self.exteriors:
            if e.region == region:
                return e
        raise KeyError(region)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Outer limits of the mesh, PML included."""
        x_lo, x_hi, z_lo, z_hi = self.box
        L = self.pml
        return (x_lo - L * ("x_lo" in self.pml_sides), x_hi + L * ("x_hi" in self.pml_sides),
                z_lo - L * ("z_lo" in self.pml_sides), z_hi + L * ("z_hi" in self.pml_sides))


@dataclass(frozen=True)
class Sizing:
    """Target cell sizes.

    h_wall     size at wall lines and corners.
    h_far      largest size outside the channels.
    growth     linear growth of the size per unit distance (0.2 = 20 % per cell).
    gap_cells  a channel of width b has cells no larger than b / gap_cells.
    pml_cells  number of cells across the PML.
    """

    h_wall: float
    h_far: float
    growth: float = 0.2
    gap_cells: int = 8
    pml_cells: int = 12

    def refined(self, factor: float) -> "Sizing":
        """All sizes divided by `factor` (factor 2 halves every element)."""
        return Sizing(self.h_wall / factor, self.h_far / factor, self.growth / factor,
                      int(round(self.gap_cells * factor)), int(round(self.pml_cells * factor)))


def _interval_nodes(a: float, b: float, ha: float, hb: float, hmax: float, g: float) -> np.ndarray:
    """Nodes on [a, b]: size ha at a, hb at b, growing by g per unit length, capped at hmax."""
    L = b - a
    ha, hb = min(ha, hmax), min(hb, hmax)

    def size(x):
        return np.minimum(np.minimum(hmax, ha + g * (x - a)), hb + g * (b - x))

    lo = min(ha, hb) / 20.0
    s = np.concatenate([a + np.geomspace(lo, L, 600), b - np.geomspace(lo, L, 600),
                        np.linspace(a, b, 600), [a, b]])
    s = np.unique(np.clip(s, a, b))
    inv = 1.0 / size(s)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(s))])
    n = max(1, int(np.ceil(cum[-1] - 1e-6)))
    nodes = np.interp(np.linspace(0.0, cum[-1], n + 1), cum, s)
    nodes[0], nodes[-1] = a, b
    return nodes


def graded_nodes(anchors, sizes, caps, growth: float) -> np.ndarray:
    """1D grid through sorted `anchors` with the cell size `sizes[i]` at each anchor.

    `caps[i]` is the largest cell size in the interval [anchors[i], anchors[i+1]].
    """
    out = [np.array([anchors[0]])]
    for i in range(len(anchors) - 1):
        nodes = _interval_nodes(anchors[i], anchors[i + 1], sizes[i], sizes[i + 1], caps[i], growth)
        out.append(nodes[1:])
    return np.concatenate(out)


def _axis_grid(layout: Layout, sz: Sizing, axis: int) -> np.ndarray:
    """Grid lines along x (axis 0) or z (axis 1)."""
    lo_name, hi_name = ("x_lo", "x_hi") if axis == 0 else ("z_lo", "z_hi")
    ext_lo, ext_hi = (layout.extent[0], layout.extent[1]) if axis == 0 else (layout.extent[2], layout.extent[3])
    box_lo, box_hi = (layout.box[0], layout.box[1]) if axis == 0 else (layout.box[2], layout.box[3])
    fine = layout.fine_x if axis == 0 else layout.fine_z
    h_pml = layout.pml / sz.pml_cells

    pts: dict[float, float] = {}

    def add(x, h):
        x = float(x)
        for key in pts:
            if abs(key - x) < 1e-12:
                pts[key] = min(pts[key], h)
                return
        pts[x] = h

    for r in layout.rects:
        a, b = (r.x0, r.x1) if axis == 0 else (r.z0, r.z1)
        add(a, sz.h_far)
        add(b, sz.h_far)
    for x in fine:
        add(x, sz.h_wall)
    add(ext_lo, h_pml if lo_name in layout.pml_sides else sz.h_far)
    add(ext_hi, h_pml if hi_name in layout.pml_sides else sz.h_far)
    if lo_name in layout.pml_sides:
        add(box_lo, min(sz.h_far, h_pml))
    if hi_name in layout.pml_sides:
        add(box_hi, min(sz.h_far, h_pml))
    anchors = np.array(sorted(pts))
    sizes = np.array([pts[a] for a in anchors])

    caps = []
    for i in range(len(anchors) - 1):
        a, b = anchors[i], anchors[i + 1]
        m = 0.5 * (a + b)
        if (lo_name in layout.pml_sides and m < box_lo) or (hi_name in layout.pml_sides and m > box_hi):
            caps.append(h_pml)
            continue
        cap = sz.h_far
        for r in layout.rects:
            lo, hi = (r.x0, r.x1) if axis == 0 else (r.z0, r.z1)
            if r.region == "gap" and lo <= m <= hi:
                cap = min(cap, (hi - lo) / sz.gap_cells)
        caps.append(cap)
    return graded_nodes(anchors, sizes, np.array(caps), sz.growth)


@dataclass
class FemMesh:
    """A mesh with the labels that the solvers need."""

    mesh: MeshTri
    layout: Layout
    sizing: Sizing
    region: np.ndarray           # per element: 0 gap, 1 ext1, 2 ext2
    segmented: np.ndarray        # per element: True inside a segmented groove
    in_pml: np.ndarray           # per element: True inside the PML
    facets: dict = field(default_factory=dict)   # name -> facet indices

    def elements(self, *, region: int | None = None, pml: bool | None = None) -> np.ndarray:
        mask = np.ones(self.mesh.t.shape[1], dtype=bool)
        if region is not None:
            mask &= self.region == region
        if pml is not None:
            mask &= self.in_pml == pml
        return np.nonzero(mask)[0]

    @property
    def nelements(self) -> int:
        return self.mesh.t.shape[1]


def build_mesh(layout: Layout, sizing: Sizing) -> FemMesh:
    """Mesh `layout` with the cell sizes of `sizing`."""
    xs = _axis_grid(layout, sizing, 0)
    zs = _axis_grid(layout, sizing, 1)
    nx, nz = len(xs) - 1, len(zs) - 1
    xc = 0.5 * (xs[1:] + xs[:-1])
    zc = 0.5 * (zs[1:] + zs[:-1])
    XC, ZC = np.meshgrid(xc, zc, indexing="ij")

    fluid = np.zeros((nx, nz), dtype=bool)
    region = np.full((nx, nz), -1, dtype=int)
    seg = np.zeros((nx, nz), dtype=bool)
    for r in layout.rects:
        inside = (XC > r.x0) & (XC < r.x1) & (ZC > r.z0) & (ZC < r.z1)
        fluid |= inside
        region[inside] = _REGION_CODE[r.region]
        seg[inside] = r.segmented

    # vertices used by fluid cells
    used = np.zeros((nx + 1, nz + 1), dtype=bool)
    for di in (0, 1):
        for dj in (0, 1):
            used[di:nx + di, dj:nz + dj] |= fluid
    vid = -np.ones((nx + 1, nz + 1), dtype=int)
    vid[used] = np.arange(used.sum())
    VX, VZ = np.meshgrid(xs, zs, indexing="ij")
    p = np.vstack([VX[used], VZ[used]])

    # a vertex is on the boundary if one of its four cells is not fluid
    padded = np.zeros((nx + 2, nz + 2), dtype=bool)
    padded[1:-1, 1:-1] = fluid
    allfluid = padded[:-1, :-1] & padded[1:, :-1] & padded[:-1, 1:] & padded[1:, 1:]
    on_bnd = used & ~allfluid

    I, J = np.nonzero(fluid)
    v00, v10 = vid[I, J], vid[I + 1, J]
    v11, v01 = vid[I + 1, J + 1], vid[I, J + 1]
    b00, b10, b11, b01 = on_bnd[I, J], on_bnd[I + 1, J], on_bnd[I + 1, J + 1], on_bnd[I, J + 1]
    # diagonal v00-v11 unless that gives a triangle with three boundary vertices
    bad_a = (b00 & b10 & b11) | (b00 & b11 & b01)
    bad_b = (b00 & b10 & b01) | (b10 & b11 & b01)
    use_b = bad_a & ~bad_b
    t1 = np.where(use_b, np.vstack([v00, v10, v01]), np.vstack([v00, v10, v11]))
    t2 = np.where(use_b, np.vstack([v10, v11, v01]), np.vstack([v00, v11, v01]))
    t = np.hstack([t1, t2])
    reg = np.concatenate([region[I, J], region[I, J]])
    sg = np.concatenate([seg[I, J], seg[I, J]])

    mesh = MeshTri(p, t)
    cent = p[:, mesh.t].mean(axis=1)
    x_lo, x_hi, z_lo, z_hi = layout.box
    in_pml = np.zeros(mesh.t.shape[1], dtype=bool)
    if "x_lo" in layout.pml_sides:
        in_pml |= cent[0] < x_lo
    if "x_hi" in layout.pml_sides:
        in_pml |= cent[0] > x_hi
    if "z_lo" in layout.pml_sides:
        in_pml |= cent[1] < z_lo
    if "z_hi" in layout.pml_sides:
        in_pml |= cent[1] > z_hi
    in_pml &= reg != GAP

    fm = FemMesh(mesh, layout, sizing, reg, sg, in_pml)
    _label_facets(fm)
    return fm


def _label_facets(fm: FemMesh) -> None:
    mesh, layout = fm.mesh, fm.layout
    f2t = mesh.f2t
    mid = mesh.p[:, mesh.facets].mean(axis=1)
    bnd = np.nonzero(f2t[1] == -1)[0]
    ex = layout.extent
    tol = 1e-9 * max(ex[1] - ex[0], ex[3] - ex[2])
    outer = np.zeros(bnd.size, dtype=bool)
    for side, idx, val in (("x_lo", 0, ex[0]), ("x_hi", 0, ex[1]), ("z_lo", 1, ex[2]), ("z_hi", 1, ex[3])):
        if side in layout.pml_sides:
            outer |= np.abs(mid[idx, bnd] - val) < tol
    axis = np.zeros(bnd.size, dtype=bool)
    if layout.axisymmetric:
        axis = np.abs(mid[0, bnd]) < tol
    reg_b = fm.region[f2t[0, bnd]]
    wall = ~outer & ~axis
    # without meshed exteriors, a mouth is a gap boundary facet on the face line of its exterior
    open_mouth = {}
    has_ext = {int(c) for c in np.unique(fm.region)}
    for k, code in ((1, EXT1), (2, EXT2)):
        try:
            e = layout.exterior(f"ext{k}")
        except KeyError:
            open_mouth[k] = np.zeros(bnd.size, dtype=bool)
            continue
        on_face = np.abs(mid[0 if e.axis == "x" else 1, bnd] - e.face) < tol
        open_mouth[k] = on_face & (reg_b == GAP) & (code not in has_ext)
    is_mouth = open_mouth[1] | open_mouth[2]
    fm.facets["outer"] = bnd[outer]
    fm.facets["axis"] = bnd[axis]
    fm.facets["gap_wall"] = bnd[wall & (reg_b == GAP) & ~is_mouth]
    fm.facets["face"] = bnd[wall & (reg_b != GAP)]

    inner = np.nonzero(f2t[1] >= 0)[0]
    ra, rb = fm.region[f2t[0, inner]], fm.region[f2t[1, inner]]
    for k, code in ((1, EXT1), (2, EXT2)):
        m = ((ra == GAP) & (rb == code)) | ((rb == GAP) & (ra == code))
        fm.facets[f"mouth{k}"] = np.concatenate([inner[m], bnd[open_mouth[k]]])
    pml_in = fm.in_pml
    m = pml_in[f2t[0, inner]] != pml_in[f2t[1, inner]]
    fm.facets["pml_interface"] = inner[m]
