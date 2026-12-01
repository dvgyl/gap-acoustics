"""Rectangle layouts of the gap shapes for the finite element solvers.

Conventions (all lengths in metres):

- Slit gaps (SlitGap): side 1 (the incident side) is the half-space z < 0,
  side 2 is z > depth. The segments are stacked along z from side 1 to
  side 2. "mid" mount: every segment is centred on x = 0, unless
  align="wall", which puts the -x wall of every segment at x = 0.
  "edge" mount: a rigid floor is the plane x = 0, and the gap is 0 < x < w.
  A Branch is a groove (or a comb of grooves) cut into the +x wall.
- L-shaped gap (`l_gap`): the clearance channel (width `clearance`, length
  `depth`) runs along z from side 1. At z = depth it turns into the narrow
  channel (width `opening`, length `stop`) between the leaf face and the
  stop face, which runs along +x. Side 2 is the quarter-space beyond the
  edge of the stop: x > stop, z > depth.
- Round hole (HoleGap, axisymmetric): x is the radius.

The physical box reaches `box` beyond each mouth. A PML of thickness `pml`
surrounds it.
"""
from __future__ import annotations

from ..shapes import HoleGap, SlitGap
from .mesh import Exterior, Layout, Rect

__all__ = ["slit_layout", "l_gap_layout", "hole_layout", "piston_layout", "open_channel_layout", "gap_only"]


def _segment_rects(gap: SlitGap, align: str):
    rects = []
    z = 0.0
    edge = gap.mount == "edge"
    for seg in gap.segments:
        if edge or align == "wall":
            x0, x1 = 0.0, seg.width
        elif align == "centre":
            x0, x1 = -0.5 * seg.width, 0.5 * seg.width
        else:
            raise ValueError(f"align must be 'centre' or 'wall', got {align!r}")
        rects.append(Rect(x0, x1, z, z + seg.depth, "gap"))
        z += seg.depth
    return rects


def _groove_rects(gap: SlitGap, seg_rects):
    rects = []
    d = gap.depth
    for br in gap.branches:
        for zc in br.centres(d):
            z0, z1 = zc - 0.5 * br.width, zc + 0.5 * br.width
            host = [r for r in seg_rects if r.z0 - 1e-12 <= z0 and z1 <= r.z1 + 1e-12]
            if not host:
                raise ValueError("a groove must lie inside one segment of the gap")
            x0 = host[0].x1
            rects.append(Rect(x0, x0 + br.depth, z0, z1, "gap", segmented=not br.continuous))
    return rects


def slit_layout(gap: SlitGap, *, box: float = 20e-3, pml: float = 10e-3, align: str = "centre") -> Layout:
    """Layout of a slit gap with both exteriors (PML method)."""
    if gap.length is not None:
        raise NotImplementedError("the finite element levels treat infinite slits only")
    segs = _segment_rects(gap, align)
    grooves = _groove_rects(gap, segs)
    gap_rects = segs + grooves
    d = gap.depth
    first, last = segs[0], segs[-1]
    edge = gap.mount == "edge"
    x_lo = 0.0 if edge else min(min(r.x0 for r in gap_rects), min(first.x0, last.x0) - box)
    x_hi = max(max(r.x1 for r in gap_rects), max(first.x1, last.x1) + box)
    z_lo, z_hi = -box, d + box
    sides = ("x_hi", "z_lo", "z_hi") if edge else ("x_lo", "x_hi", "z_lo", "z_hi")
    X0 = x_lo if edge else x_lo - pml
    X1 = x_hi + pml
    rects = tuple(gap_rects) + (Rect(X0, X1, z_lo - pml, 0.0, "ext1"), Rect(X0, X1, d, z_hi + pml, "ext2"))
    mirror = 0.0 if edge else None
    ext = (Exterior("ext1", "z", 0.0, -1, mirror), Exterior("ext2", "z", d, +1, mirror))
    fine_x = sorted({r.x0 for r in gap_rects} | {r.x1 for r in gap_rects})
    fine_z = sorted({r.z0 for r in gap_rects} | {r.z1 for r in gap_rects})
    return Layout(rects, (x_lo, x_hi, z_lo, z_hi), pml, sides, ext, tuple(fine_x), tuple(fine_z))


def l_gap_layout(clearance: float, depth: float, opening: float, stop: float, *,
                 box: float = 20e-3, pml: float = 10e-3) -> Layout:
    """Layout of the L-shaped gap of a door that is not fully shut (see module text)."""
    if stop <= clearance:
        raise ValueError("the stop must be longer than the clearance")
    c, d, g, S = clearance, depth, opening, stop
    gap_rects = [Rect(0.0, c, 0.0, d, "gap"), Rect(0.0, S, d, d + g, "gap")]
    x_lo, x_hi = 0.5 * c - box, S + box
    z_lo, z_hi = -box, d + box
    rects = tuple(gap_rects) + (Rect(x_lo - pml, x_hi + pml, z_lo - pml, 0.0, "ext1"),
                                Rect(S, x_hi + pml, d, z_hi + pml, "ext2"))
    ext = (Exterior("ext1", "z", 0.0, -1, None), Exterior("ext2", "x", S, +1, d))
    return Layout(rects, (x_lo, x_hi, z_lo, z_hi), pml, ("x_lo", "x_hi", "z_lo", "z_hi"), ext,
                  (0.0, c, S), (0.0, d, d + g))


def hole_layout(hole: HoleGap, *, box: float = 20e-3, pml: float = 10e-3) -> Layout:
    """Axisymmetric layout of one round hole (x is the radius)."""
    if hole.pitch is not None:
        raise NotImplementedError("a row of holes is not axisymmetric")
    a, d = hole.radius, hole.depth
    R = a + box
    rects = (Rect(0.0, a, 0.0, d, "gap"), Rect(0.0, R + pml, -box - pml, 0.0, "ext1"),
             Rect(0.0, R + pml, d, d + box + pml, "ext2"))
    ext = (Exterior("ext1", "z", 0.0, -1, None), Exterior("ext2", "z", d, +1, None))
    return Layout(rects, (0.0, R, -box, d + box), pml, ("x_hi", "z_lo", "z_hi"), ext,
                  (a,), (0.0, d), axisymmetric=True)


def piston_layout(width: float, *, box: float = 20e-3, pml: float = 10e-3) -> Layout:
    """Half-space z < 0 above a rigid wall; a piston strip |x| < width/2 sits in the wall."""
    w = width
    x_lo, x_hi = -0.5 * w - box, 0.5 * w + box
    rects = (Rect(x_lo - pml, x_hi + pml, -box - pml, 0.0, "ext1"),)
    ext = (Exterior("ext1", "z", 0.0, -1, None),)
    return Layout(rects, (x_lo, x_hi, -box, 0.0), pml, ("x_lo", "x_hi", "z_lo"), ext,
                  (-0.5 * w, 0.5 * w), (0.0,))


def open_channel_layout(width: float, depth: float, *, box: float = 20e-3, pml: float = 10e-3) -> Layout:
    """A "gap" as wide as the whole box, between two side walls |x| = width/2 (a drive test).

    With slip side walls and normal incidence the whole incident wave passes,
    so sigma = width exactly (lossless) or nearly (bulk losses only).
    """
    a = 0.5 * width
    rects = (Rect(-a, a, 0.0, depth, "gap"), Rect(-a, a, -box - pml, 0.0, "ext1"),
             Rect(-a, a, depth, depth + box + pml, "ext2"))
    ext = (Exterior("ext1", "z", 0.0, -1, None), Exterior("ext2", "z", depth, +1, None))
    return Layout(rects, (-a, a, -box, depth + box), pml, ("z_lo", "z_hi"), ext, (-a, a), (0.0, depth))


def gap_only(layout: Layout) -> Layout:
    """The same geometry without exteriors (for the exact half-space operator)."""
    gap_rects = tuple(r for r in layout.rects if r.region == "gap")
    x_lo = min(r.x0 for r in gap_rects)
    x_hi = max(r.x1 for r in gap_rects)
    z_lo = min(r.z0 for r in gap_rects)
    z_hi = max(r.z1 for r in gap_rects)
    return Layout(gap_rects, (x_lo, x_hi, z_lo, z_hi), 0.0, (), layout.exteriors,
                  layout.fine_x, layout.fine_z, layout.axisymmetric)
