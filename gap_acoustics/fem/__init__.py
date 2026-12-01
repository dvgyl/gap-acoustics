"""Finite element levels 3 and 4 (cross-section of a gap that is uniform along its length).

Level 3, `slns`: sequential linearized Navier-Stokes. Two scalar problems give
the viscous and thermal field functions, then one scalar pressure equation is
solved with k_y as a parameter. The exterior is a perfectly matched layer
(default) or the exact half-plane operator on the mouths. Slits, stepped and
L-shaped gaps, grooves and combs, gaps at a floor, and (axisymmetric) round
holes.

Level 4, `flns`: full linearized Navier-Stokes (velocity, pressure,
temperature), no-slip isothermal walls everywhere, normal incidence only.
Used as a benchmark for levels 1 and 3.

Both register with `gap_acoustics.levels`:

    from gap_acoustics import SlitGap, levels
    levels.sigma(SlitGap.straight(1e-3, 40e-3), 3000.0, 0.3, level="slns")

Meshes are structured and graded (`mesh`), built from rectangle layouts
(`geometry`). Requires scikit-fem (requirements-fem.txt).
"""
