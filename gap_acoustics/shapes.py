"""Geometry of the openings. Every solver level reads these shapes.

All lengths are in metres. Coordinates of a slit cross-section:
x across the gap (the width), z through the wall (the depth, from the
mouth on side 1 to the mouth on side 2), y along the door edge (the length).
All shapes are frozen, so they can serve as dictionary keys.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .air import Air

__all__ = ["Air", "Segment", "Branch", "SlitGap", "HoleGap", "Door"]

_REL_TOL = 1e-9


def _positive(name: str, value: float) -> None:
    if not value > 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")


@dataclass(frozen=True)
class Segment:
    """One uniform part of a slit: `width` across the gap, `depth` through the wall."""

    width: float
    depth: float

    def __post_init__(self) -> None:
        _positive("Segment.width", self.width)
        _positive("Segment.depth", self.depth)


@dataclass(frozen=True)
class Branch:
    """A closed side groove, or a comb of equal grooves, in one wall of a slit.

    width       opening of one groove, measured along the gap depth z.
    depth       depth of the groove, measured into the wall (x).
    count       number of equal grooves.
    position    depth coordinate of the centre of the comb, as a fraction of
                the total gap depth (0 = mouth on side 1, 1 = mouth on side 2).
    continuous  True: each groove runs along the whole door edge and shares
                the wavenumber k_y of the gap. False: thin walls split each
                groove into cells along the edge, so k_y = 0 inside a cell.
    pitch       centre-to-centre spacing of the grooves along z.
    septum      thickness of the wall between two neighbouring grooves,
                so pitch = width + septum.

    Give `pitch` or `septum`. If you give both, they must agree. If you give
    neither, the `count` grooves act as one point shunt at `position`.
    """

    width: float
    depth: float
    count: int = 1
    position: float = 0.5
    continuous: bool = True
    pitch: float | None = None
    septum: float | None = None

    def __post_init__(self) -> None:
        _positive("Branch.width", self.width)
        _positive("Branch.depth", self.depth)
        if int(self.count) != self.count or self.count < 1:
            raise ValueError(f"Branch.count must be a positive integer, got {self.count!r}")
        if not 0.0 <= self.position <= 1.0:
            raise ValueError(f"Branch.position is a fraction of the depth, got {self.position!r}")
        if self.septum is not None and self.septum < 0.0:
            raise ValueError(f"Branch.septum must not be negative, got {self.septum!r}")
        if self.pitch is not None:
            if self.pitch < self.width * (1.0 - _REL_TOL):
                raise ValueError("Branch.pitch must be at least Branch.width")
            if self.septum is not None and abs(self.width + self.septum - self.pitch) > _REL_TOL * self.pitch:
                raise ValueError("Branch.pitch must equal Branch.width + Branch.septum")

    @property
    def spacing(self) -> float | None:
        """Centre-to-centre spacing along z, or None for a point shunt."""
        if self.pitch is not None:
            return self.pitch
        if self.septum is not None:
            return self.width + self.septum
        return None

    @property
    def extent(self) -> float:
        """Length along z that the comb occupies (0 for a point shunt)."""
        p = self.spacing
        return 0.0 if p is None else (self.count - 1) * p + self.width

    def centres(self, total_depth: float) -> tuple[float, ...]:
        """z coordinate of each groove centre. A point shunt gives one value."""
        zc = self.position * total_depth
        p = self.spacing
        if p is None:
            return (zc,)
        return tuple(zc + (j - 0.5 * (self.count - 1)) * p for j in range(self.count))


@dataclass(frozen=True)
class SlitGap:
    """A gap that is uniform along the door edge (a two-dimensional cross-section).

    segments   the parts of the gap in order from side 1 to side 2.
    branches   side grooves or combs.
    mount      "mid": the gap is in the middle of a large wall.
               "edge": the gap lies along a rigid floor (mirror rule).
    length     length of the gap along the edge. None = infinite. Level 1
               treats a finite slit as a part of an infinite slit.
    junctions  optional end correction (m, added to the narrower side) at each
               interface between two segments. None for an entry, or an empty
               tuple, uses the exact low-frequency value from mode matching.
               network.junctions(gap, "bound") gives the old upper bound.
    pitch      None for one slit. Otherwise the slit is one of an infinite
               array of equal parallel slits in a mid-wall, `pitch` apart
               (centre to centre, across the width). Level 1 only.
    """

    segments: tuple[Segment, ...]
    branches: tuple[Branch, ...] = ()
    mount: str = "mid"
    length: float | None = None
    junctions: tuple[float | None, ...] = ()
    pitch: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        object.__setattr__(self, "branches", tuple(self.branches))
        object.__setattr__(self, "junctions", tuple(self.junctions))
        if not self.segments:
            raise ValueError("SlitGap needs at least one Segment")
        if self.mount not in ("mid", "edge"):
            raise ValueError(f"SlitGap.mount must be 'mid' or 'edge', got {self.mount!r}")
        if self.length is not None:
            _positive("SlitGap.length", self.length)
        if self.junctions and len(self.junctions) != len(self.segments) - 1:
            raise ValueError("SlitGap.junctions needs one entry per interface between segments")
        if self.pitch is not None:
            if self.pitch < max(s.width for s in (self.segments[0], self.segments[-1])):
                raise ValueError("SlitGap.pitch must be at least the width of each mouth")
            if self.mount != "mid":
                raise ValueError("a slit array (SlitGap.pitch) must have mount 'mid'")

    @classmethod
    def straight(cls, width: float, depth: float, **kwargs: Any) -> "SlitGap":
        """A uniform slit, for example SlitGap.straight(2e-3, 40e-3)."""
        return cls(segments=(Segment(width, depth),), **kwargs)

    @classmethod
    def tapered(cls, width_1: float, width_2: float, depth: float, n: int = 50, **kwargs: Any) -> "SlitGap":
        """A gap whose width changes linearly from width_1 (side 1) to width_2 (side 2).

        n thin segments with the local width at their centres. The width
        changes smoothly, so the junctions carry no added length.
        """
        widths = [width_1 + (width_2 - width_1) * (j + 0.5) / n for j in range(n)]
        return cls(segments=tuple(Segment(w, depth / n) for w in widths),
                   junctions=(0.0,) * (n - 1), **kwargs)

    @property
    def depth(self) -> float:
        """Total depth through the wall."""
        return sum(s.depth for s in self.segments)

    @property
    def width(self) -> float:
        """Width of the narrowest segment. The open area per metre of length."""
        return min(s.width for s in self.segments)


@dataclass(frozen=True)
class HoleGap:
    """A round hole of `radius` through a wall of thickness `depth`.

    pitch: None for one hole. Otherwise the hole is one of an infinite row of
    equal holes along y, with this centre-to-centre spacing.
    mount: "mid" for a hole in the middle of a large wall. "edge": the hole is
    near one rigid plane at right angles to the wall (a floor). "corner": near
    two such planes (a floor and a side wall). The planes are on both sides of
    the wall. Level 1 only.
    offset: distance from the hole centre to each plane. None = the radius
    (the hole touches the planes).
    """

    radius: float
    depth: float
    pitch: float | None = None
    mount: str = "mid"
    offset: float | None = None

    def __post_init__(self) -> None:
        _positive("HoleGap.radius", self.radius)
        _positive("HoleGap.depth", self.depth)
        if self.pitch is not None and self.pitch < 2.0 * self.radius:
            raise ValueError("HoleGap.pitch must be at least the hole diameter")
        if self.mount not in ("mid", "edge", "corner"):
            raise ValueError(f"HoleGap.mount must be 'mid', 'edge' or 'corner', got {self.mount!r}")
        if self.mount != "mid" and self.pitch is not None:
            raise ValueError("a row of holes (HoleGap.pitch) must have mount 'mid'")
        if self.offset is not None and self.offset < self.radius:
            raise ValueError("HoleGap.offset must be at least the radius")

    @property
    def plane_distances(self) -> tuple[float, ...]:
        """Distance from the hole centre to each rigid plane: () mid, (h,) edge, (h, h) corner."""
        h = self.radius if self.offset is None else self.offset
        return {"mid": (), "edge": (h,), "corner": (h, h)}[self.mount]

    @property
    def area(self) -> float:
        """Open area of one hole."""
        from math import pi
        return pi * self.radius**2


@dataclass(frozen=True)
class Door:
    """A door leaf of `area` (m2) with gaps in parallel.

    gaps: pairs (gap, amount). For a SlitGap with length None, amount is the
    gap length in metres. For a HoleGap, or a SlitGap with a length, amount is
    the number of such openings.
    leaf: a leaf model from `partition` (any object with a method R(f, air)).
    """

    area: float
    gaps: tuple[tuple[object, float], ...]
    leaf: Any

    def __post_init__(self) -> None:
        _positive("Door.area", self.area)
        object.__setattr__(self, "gaps", tuple((g, float(n)) for g, n in self.gaps))
