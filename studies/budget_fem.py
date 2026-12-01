"""Full-wave check of the budget law of an open channel at levels 3 and 4 (tests T30, T31 and the zero count).

The law (`gap_acoustics.budget_general`): compare a treated opening with a
reference that has the same transfer admittance Y21 at zero frequency. With
h = Y21(treated) / Y21(reference) and IL = -20 log10 |h|, the integral of IL
over the wavelength is (20 / ln 10) pi^2 c0 tau_0, less a term for each zero
of the treated Y21 in the causal half-plane. In ideal air, one slit in a large
wall has tau_0 = 0. A slit between rigid side walls p apart (an array of pitch
p at normal incidence) has the volume term 42.9 dB m x V / p (adiabatic).

Designs: the gap 2 mm x 40 mm (mid-wall) with one groove 2 x 22 mm at mid
depth, and with the comb of 16 grooves 0.15 x 22 mm (pitch 0.3 mm) at mid
depth. Ideal air: level 3 with lossy=False (slip walls, no heat exchange);
level 4 with slip, adiabatic walls (its bulk terms stay).

Y21 at levels 3 and 4 is the volume velocity U2 out of mouth 2 for the unit
incident wave (blocked pressure 2). Level 3: the consistent flux of the finite
element solution, -(1 / i omega rho0) times the sum of (A_gap p) over the
unknowns of mouth 2 (A_gap: the pressure form on the gap elements). Level 4:
the integral of the normal velocity over mouth 2.

Reference: a straight slit 40 mm deep. Its width is set so that |Y21| at
50 Hz in the wall equals that of the treated gap (a groove mouth lowers the
series inertance; without this the wall integral diverges). The same width
is used in the ducts. Level 4 has its own mesh and so its own inertance: its
reference is matched at level 4 by the same rule (the level-3 width gives
IL = -0.32 dB at 50 Hz for the comb at level 4; that run is kept as "as run").
At 50 Hz the cavity compliance still
adds a term of order omega^2 C L (about 2e-4) to |Y21|, so a second reference
is matched at 5 Hz, closer to the condition Y21(0) of the law (labelled; the
tests use the 50 Hz reference of the plan). A third reference, the plain 2 mm
slit, shows the size of the series-inertance term.

Settings
  wall      one slit in a large wall; exact half-plane operator on the mouths.
  duct:P    the slit centred between rigid side walls P mm apart. PML at both
            duct ends; box 2.5 P (at least 20 mm), PML 20 mm with decay 16.
            Band: 50 Hz to the last grid point below 0.95 c0/p. The first
            symmetric cross mode cuts on at c0/p (the mouth field is symmetric).
            duct:2 is the duct of the gap width (figure F22 panel a only; the
            reference is the plain duct, because a wider slit does not fit).

Frequencies: the 200 log-spaced points of the plan (50 Hz to 40 kHz), and
added points: bisection in ln f between two neighbours whose IL differs by
more than 3 dB or whose arg h differs by more than pi/2, at most 8 halvings
of the base step. This rule was fixed from level 1 before any level-3 run.
On the 200 points alone, level 1 misses its own dense band integral by
0.076 dB m (groove) and 0.061 dB m (comb) in the wall, because in ideal air
the zeros of Y21 lie on the real axis and give sharp peaks: level 1 itself
then fails the 5% rule of T30 (5.1% and 6.4%; dense grid 0.4% and 1.9%).
With the rule, level 1 is within 0.0044 dB m of its dense value in every setting.

Tests (T30 and T31 as fixed in the plan; the "resolved" parts were added
after the level-1 sampling check and before the level-3 runs)
  T30  wall: |band integral| below 5% of the gross gain at level 3 (on the
       200 points as fixed; "resolved" on the refined grid), and level 4
       within 0.1 dB m of level 3 on 40 log-spaced points. If the width
       change of the reference is above 5%, the test is "not clean".
  T31  duct, p = 10 and 40 mm: band integral positive and within 10% of
       level 1 over the same band. Level 3 on the refined grid against
       level 1 on a dense grid; both on the 200 points as well.
  zeros  on the refined grid: the winding of arg h over the band (-1 for
       each mirror pair of zeros in the causal half-plane). A step of arg h
       near pi at the finest step is a zero (dip of |h|; counts +pi, the side
       to which loss moves a cavity zero) or a pole (peak of |h|; -pi). If a
       step cannot be classified, the count is "not resolved". This happens
       for the comb: its 16 grooves give a band of coupled modes at
       3.75 to 3.89 kHz with poles about 1 Hz apart.
  contour  a direct count: Y21 of the treated gap is analytic in the causal
       half-plane, so its winding along a rectangle there is the number of
       its zeros inside (argument principle). Level 3 at complex frequency
       (the pressure form and the half-plane operator are analytic in k), on
       Re f = 3.6 to 4.2 kHz, Im f = -300 to -2 Hz, for both designs. The
       moments of the contour give first estimates of the zeros; Newton
       iteration on Y21 at complex f locates them, and each located zero
       gives its term tau_n = 4 |Im w_n| / |w_n|^2 of the law.

Level 4: the base mesh needs 184 000 (groove) and 0.8 to 1.06 million (comb)
unknowns, 2.5 to 12 GB. Slip walls have no boundary layer, so the wall cell
size is the level-3 ideal-air rule (feature / 40), and the mesh is scaled by
refine 0.8 (groove) and 0.35 (comb) to stay below 150 000 unknowns (2 GB).
Level 3 on the same meshes (PML exterior) separates the mesh from the level.

Solver: near a resonance of the lossless comb the solution is large against
the load, and round-off alone gives a relative residual of eps |A| |x| / |b|,
up to 1.1e-8 (the solver asks for 1e-9; GMRES and more refinement steps do
not lower it). Such a solve is repeated and accepted when its normwise
backward error is below 1e-12 (measured: about 2e-16); the item stores both
numbers ("solver_retry").

Run:  python -m studies.budget_fem job   (resumable; about 1.5 h on 2 processes; a new run
                                         starts from the items of results/budget_fem.json)
      python -m studies budget_fem       (assemble from the stored items)
Writes results/budget_fem.json (tests T30, T31; figure F22 panel a).
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import resource
import sys
import time
from dataclasses import replace

import numpy as np
from scipy import optimize

from gap_acoustics import Air, Branch, SlitGap
from gap_acoustics import budget_general as bg
from studies import RESULTS, to_jsonable, write_result

NAME = "budget_fem"
AIR = Air()
GAP_W, GAP_D = 2e-3, 40e-3
DESIGNS = {"groove": Branch(2e-3, 22e-3, count=1, position=0.5),
           "comb": Branch(0.15e-3, 22e-3, count=16, position=0.5, pitch=0.3e-3)}
BAND = (50.0, 40000.0)
F200 = tuple(float(v) for v in np.geomspace(*BAND, 200))
F40 = tuple(float(v) for v in np.geomspace(*BAND, 40))
STEP = float(np.log(F200[1] / F200[0]))
REFINE_RULE = {"dil_db": 3.0, "dphase_rad": float(np.pi / 2), "max_halvings": 8}
MATCH_F = 50.0
MATCH_F_LOW = 5.0           # second reference, closer to the condition Y21(0) of the law
SETTINGS = {"wall": ("groove", "comb"), "duct:10": ("groove", "comb"), "duct:40": ("groove", "comb"),
            "duct:2": ("groove",)}
CUTON_SHARE = 0.95
DUCT_PML = {"pml": 20e-3, "pml_decay": 16.0, "min_box": 20e-3, "box_per_pitch": 2.5}
L4 = {"refine": {"groove": 0.8, "comb": 0.35}, "box": 15e-3, "pml": 10e-3, "wall_cells": 1e-9}
T30 = {"rel_gain": 0.05, "level4_abs_db_m": 0.1, "max_width_change": 0.05}
T31 = {"rel_level1": 0.10}
ZERO_JUMP = 0.9 * np.pi
PROCESSES = 2
# Contour in the complex frequency plane around the first groove resonance (wall, level 3).
# The top edge stays 2 Hz below the real axis, so zeros on (or within 2 Hz of) the axis are outside.
CONTOUR = {"re_hz": (3600.0, 4200.0), "im_hz": (-300.0, -2.0), "init_step_hz": 10.0,
           "dphase_rad": float(np.pi / 4), "dlog": 0.5, "min_step_hz": 0.02, "designs": ("groove", "comb")}
DENSE_N = 100001


# ---------------------------------------------------------------- geometry

def treated(design: str, pitch: float | None = None) -> SlitGap:
    return SlitGap.straight(GAP_W, GAP_D, branches=(DESIGNS[design],), pitch=pitch)


def straight(width: float, pitch: float | None = None) -> SlitGap:
    return SlitGap.straight(width, GAP_D, pitch=pitch)


def build(kind: str, width: float | None) -> SlitGap:
    return straight(width) if kind == "straight" else treated(kind)


def pitch_of(setting: str) -> float | None:
    return None if setting == "wall" else float(setting.split(":")[1]) * 1e-3


def band_top(setting: str) -> float:
    """Last frequency of the band of a setting (Hz)."""
    p = pitch_of(setting)
    if p is None or p <= GAP_W:
        return BAND[1]
    return max(f for f in F200 if f <= CUTON_SHARE * AIR.c0 / p)


def duct_layout(gap: SlitGap, pitch: float, box: float, pml: float):
    """The slit centred between rigid side walls |x| = pitch/2; PML only at the two duct ends."""
    from gap_acoustics.fem import geometry
    from gap_acoustics.fem.mesh import Exterior, Layout, Rect
    base = geometry.slit_layout(gap, box=box, pml=pml)
    gap_rects = tuple(r for r in base.rects if r.region == "gap")
    d, a = gap.depth, 0.5 * pitch
    rects = gap_rects + (Rect(-a, a, -box - pml, 0.0, "ext1"), Rect(-a, a, d, d + box + pml, "ext2"))
    ext = (Exterior("ext1", "z", 0.0, -1, None), Exterior("ext2", "z", d, +1, None))
    return Layout(rects, (-a, a, -box, d + box), pml, ("z_lo", "z_hi"), ext, base.fine_x, base.fine_z)


# ---------------------------------------------------------------- solves

def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def level3_model(gap: SlitGap, setting: str, f: float, refine: float = 1.0):
    """Level-3 model in ideal air for one setting (see the module text)."""
    from gap_acoustics.fem import slns
    p = pitch_of(setting)
    if p is None and refine == 1.0:
        return slns.model(gap, f, AIR, False, 0.0, method="operator")
    if p is None:
        opts = slns.Options(refine=refine, box=L4["box"], pml=L4["pml"])
        return slns.SlnsModel(slns.layout_of(gap, opts), f, AIR, False, opts)
    box = max(DUCT_PML["min_box"], DUCT_PML["box_per_pitch"] * p)
    opts = slns.Options(box=box, pml=DUCT_PML["pml"], pml_decay=DUCT_PML["pml_decay"], refine=refine)
    return slns.SlnsModel(duct_layout(gap, p, box, DUCT_PML["pml"]), f, AIR, False, opts)


def level3_u2(m, X) -> complex:
    """Volume velocity out of mouth 2 (m^2/s per m) from the consistent flux of the gap elements."""
    pp = m.pml_params(m.k)
    A = sum(m.matrix(key, 0.0, pp) for key in m.groups if key[0] == "gap")
    dofs = np.unique(m.basis.get_dofs(m.fm.facets["mouth2"]).flatten())
    return complex(-np.sum((A @ X)[dofs]) / (1j * m.omega * AIR.rho0))


def solve_level3(gap: SlitGap, setting: str, f: float, refine: float = 1.0) -> dict:
    t0 = time.perf_counter()
    m = level3_model(gap, setting, f, refine)
    sol = m.solve(0.0, keep_field=True)
    u2 = level3_u2(m, sol.p)
    out = {"U2": [u2.real, u2.imag], "sigma": sol.sigma, "ndofs": int(m.N),
           "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb()}
    del m, sol
    gc.collect()
    return out


def solve_level3_complex(gap: SlitGap, fc: complex) -> dict:
    """U2 of the treated gap in the wall at the complex frequency fc (Hz), level 3, ideal air.

    The mesh is that of Re fc. The pressure form and the exact half-plane operator are
    analytic in k, so the solve of OperatorModel is repeated with the complex k. In the
    causal half-plane (Im fc < 0) the outgoing kernel H0^(2)(k r) decays, and Y21 of a
    passive gap has no pole there.
    """
    from scipy.sparse import csr_matrix

    from gap_acoustics.fem import slns
    from gap_acoustics.fem.halfspace import MouthOperator
    t0 = time.perf_counter()
    m = slns.model(gap, float(fc.real), AIR, False, 0.0, method="operator")
    m.omega = 2.0 * np.pi * complex(fc)
    m.k = m.omega / AIR.c0
    k = m.k
    A = sum(m.matrix(key, 0.0, m.pml_params(k)) for key in m.groups)
    pb, _ = m.blocked(k)
    K = A.tolil()
    rhs = np.zeros(m.N, dtype=complex)
    for side in (1, 2):
        op = MouthOperator(m.fm, m.basis, m.fm.facets[f"mouth{side}"], m.layout.exterior(f"ext{side}"), k)
        c = op.blocked_load(pb) if side == 1 else np.zeros(op.nf, dtype=complex)
        S = op.B.T @ np.linalg.solve(op.G, op.B)
        ix = np.ix_(op.dofs, op.dofs)
        K[ix] = K[ix].toarray() - S
        rhs[op.dofs] -= op.B.T @ np.linalg.solve(op.G, c)
    X = slns.lu(csr_matrix(K)).solve(rhs)
    u2 = level3_u2(m, X)
    out = {"U2": [u2.real, u2.imag], "ndofs": int(m.N), "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb()}
    del m, K, A, X
    gc.collect()
    return out


def level4_u2(m, fields, n: int = 4001) -> complex:
    """Integral of the normal velocity over mouth 2, just inside the gap (m^2/s per m)."""
    fm = m.fm
    fac = fm.facets["mouth2"]
    pts = fm.mesh.p[:, fm.mesh.facets[:, fac]]
    face = m.layout.exterior("ext2").face
    t = np.linspace(pts[0].min(), pts[0].max(), n)
    xy = np.vstack([t, np.full(n, face - 1e-9)])
    vz = m.b2.probes(xy) @ fields["Vz"] / AIR.Z0
    return complex(np.trapezoid(vz, t))


def solve_level4(gap: SlitGap, f: float, refine: float) -> dict:
    from gap_acoustics.fem import flns
    t0 = time.perf_counter()
    opts = flns.Options(refine=refine, box=L4["box"], pml=L4["pml"], wall_cells=L4["wall_cells"])
    m = flns.FlnsModel(flns.layout_of(gap, opts), f, AIR, opts)
    sol = m.solve(keep_fields=True, slip=True)
    u2 = level4_u2(m, sol.fields)
    out = {"U2": [u2.real, u2.imag], "sigma": sol.sigma, "W_gap_over_W_t": sol.W_gap / sol.W_t,
           "ndofs": int(m.N), "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb()}
    del m, sol
    gc.collect()
    return out


def match_width(design: str, f_match: float = MATCH_F) -> dict:
    """Width of the straight reference with the same |Y21| at f_match in the wall (level 3, ideal air)."""
    t0 = time.perf_counter()
    target = solve_level3(treated(design), "wall", f_match)
    ut = complex(*target["U2"])
    calls = []

    def g(w):
        r = solve_level3(straight(w), "wall", f_match)
        calls.append((w, r["U2"]))
        return float(np.log(abs(complex(*r["U2"])) / abs(ut)))

    w = optimize.brentq(g, GAP_W, 1.1 * GAP_W, xtol=1e-14, rtol=1e-14, maxiter=200)
    ur = complex(*solve_level3(straight(w), "wall", f_match)["U2"])
    return {"design": design, "width_m": w, "width_change": w / GAP_W - 1.0, "f_hz": f_match,
            "U2_treated": [ut.real, ut.imag], "U2_reference": [ur.real, ur.imag],
            "il_at_match_db": float(-20.0 * np.log10(abs(ut / ur))),
            "phase_at_match_rad": float(np.angle(ut / ur)), "solves": len(calls) + 2,
            "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb()}


def match_width_level4(design: str) -> dict:
    """Width of the straight reference with the same |Y21| at 50 Hz at level 4 (its own mesh rule)."""
    t0 = time.perf_counter()
    r = L4["refine"][design]
    ut = complex(*solve_level4(treated(design), MATCH_F, r)["U2"])
    calls = []

    def g(w):
        u = complex(*solve_level4(straight(w), MATCH_F, r)["U2"])
        calls.append(w)
        return float(np.log(abs(u) / abs(ut)))

    w = optimize.brentq(g, 0.99 * GAP_W, 1.1 * GAP_W, xtol=1e-12, rtol=1e-12, maxiter=100)
    ur = complex(*solve_level4(straight(w), MATCH_F, r)["U2"])
    return {"design": design, "level": 4, "refine": r, "width_m": w, "width_change": w / GAP_W - 1.0,
            "f_hz": MATCH_F, "il_at_match_db": float(-20.0 * np.log10(abs(ut / ur))),
            "solves": len(calls) + 2, "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb()}


def work(item):
    """One item: ("match", design, f_match) or (level, setting, kind, width, f, refine)."""
    if item[0] == "match":
        return repr(item), to_jsonable(match_width(item[1], item[2]))
    if item[0] == "match4":
        return repr(item), to_jsonable(match_width_level4(item[1]))
    if item[0] == "cplx":
        fc = complex(item[2], item[3])
        try:
            val = solve_level3_complex(treated(item[1]), fc)
        except RuntimeError as err:
            if "sparse solve" not in str(err):
                raise
            with _backward_error_check() as ctx:
                val = solve_level3_complex(treated(item[1]), fc)
            val["solver_retry"] = {"first_error": str(err), "max_relative_residual": ctx.max_residual,
                                   "max_backward_error": ctx.max_backward_error}
        return repr(item), to_jsonable(val)
    level, setting, kind, width, f, refine = item
    gap = build(kind, width)
    solve = solve_level3 if level == 3 else (lambda g, s, fr, r: solve_level4(g, fr, r))
    try:
        val = solve(gap, setting, f, refine)
    except RuntimeError as err:
        if "sparse solve" not in str(err):
            raise
        # The residual check of the solver (relative residual below 1e-9) failed. Near a
        # resonance of the lossless comb the solution is large against the load, and round-off
        # alone gives a relative residual of eps |A| |x| / |b| (up to 1e-8). Repeat the same
        # solve and accept it when the normwise backward error is below BACKWARD_ERROR.
        try:
            with _backward_error_check() as ctx:
                val = solve(gap, setting, f, refine)
        except RuntimeError as err2:
            raise RuntimeError(f"{item!r}: {err2}") from err2
        val["solver_retry"] = {"first_error": str(err), "max_relative_residual": ctx.max_residual,
                               "max_backward_error": ctx.max_backward_error}
    return repr(item), to_jsonable(val)


BACKWARD_ERROR = 1e-12


class _backward_error_check:
    """The solver's LU solve (2 refinement steps), accepted by the normwise backward error (context manager).

    backward error = |b - A x|_inf / (|A|_inf |x|_inf + |b|_inf) (Rigal and Gaches).
    """

    def __enter__(self):
        import scipy.sparse.linalg as spla

        from gap_acoustics.fem import flns, linsolve, slns
        outer = self
        self.max_residual = 0.0
        self.max_backward_error = 0.0

        class Checked(linsolve.Factor):
            def solve(self, b, steps: int = 2):
                b = np.asarray(b, dtype=complex)
                x = self.lu.solve(b)
                for _ in range(steps):
                    x = x + self.lu.solve(b - self.A @ x)
                r = b - self.A @ x
                nb = np.linalg.norm(b)
                self.residual = float(np.linalg.norm(r) / nb) if nb > 0 else 0.0
                be = float(np.linalg.norm(r, np.inf) / (spla.norm(self.A, np.inf) * np.linalg.norm(x, np.inf)
                                                        + np.linalg.norm(b, np.inf)))
                outer.max_residual = max(outer.max_residual, self.residual)
                outer.max_backward_error = max(outer.max_backward_error, be)
                if not (self.residual < linsolve.MAX_RESIDUAL or be < BACKWARD_ERROR):
                    raise RuntimeError(f"sparse solve: relative residual {self.residual:.1e}, "
                                       f"backward error {be:.1e}")
                return x

        self.saved = (slns.lu, flns.lu)
        slns.lu = flns.lu = Checked
        return self

    def __exit__(self, *exc):
        from gap_acoustics.fem import flns, slns
        slns.lu, flns.lu = self.saved
        return False


# ---------------------------------------------------------------- the plan of items

def _partial():
    """(path, items) of the partial file. Without it, the items of an earlier result seed it."""
    path = RESULTS / f"{NAME}.partial.jsonl"
    done = {}
    old = RESULTS / f"{NAME}.json"
    if not path.exists() and old.exists():
        with open(old) as fh:
            items = json.load(fh)["data"].get("items") or {}
        path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in items.items()))
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                k, v = json.loads(line)
                done[k] = v
            except ValueError:
                pass      # a line cut short by an interruption
        path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    return path, done


def _refs(setting: str, design: str, widths: dict) -> dict:
    """Reference slits of one sweep: name -> (kind, width)."""
    out = {"plain": ("straight", GAP_W)}
    if setting != "duct:2":
        out = {"matched": ("straight", widths[design]), "matched_5hz": ("straight", widths[design + "@5hz"])} | out
    return out


def _primary(setting: str) -> str:
    return "plain" if setting == "duct:2" else "matched"


def _l3(setting, kind, width, f, refine=1.0):
    return (3, setting, kind, width, float(f), refine)


def sweep_items(setting: str, design: str, widths: dict, freqs) -> list:
    geoms = [(design, None)] + list(_refs(setting, design, widths).values())
    return [_l3(setting, k, w, f) for f in freqs for (k, w) in geoms]


def _u2(done, item):
    v = done.get(repr(item))
    return None if v is None else complex(*v["U2"])


def sweep_h(done, setting, design, widths, freqs, ref="primary"):
    """h = U2(treated) / U2(reference) on freqs, or None if an item is missing."""
    name = _primary(setting) if ref == "primary" else ref
    kind, width = _refs(setting, design, widths)[name]
    out = []
    for f in freqs:
        a, b = _u2(done, _l3(setting, design, None, f)), _u2(done, _l3(setting, kind, width, f))
        if a is None or b is None:
            return None
        out.append(a / b)
    return np.array(out)


def new_points(f, h, f_lo, f_hi) -> list:
    """Frequencies to add between neighbours in [f_lo, f_hi] (the refinement rule)."""
    f = np.asarray(f, float)
    il = -20.0 * np.log10(np.abs(h))
    ph = np.angle(h)
    lf = np.log(f)
    tiny = STEP / 2 ** REFINE_RULE["max_halvings"] * 1.01
    out = []
    for i in range(f.size - 1):
        if f[i] < f_lo or f[i + 1] > f_hi or lf[i + 1] - lf[i] < tiny:
            continue
        dph = np.angle(np.exp(1j * (ph[i + 1] - ph[i])))
        if abs(il[i + 1] - il[i]) > REFINE_RULE["dil_db"] or abs(dph) > REFINE_RULE["dphase_rad"]:
            out.append(float(np.exp(0.5 * (lf[i] + lf[i + 1]))))
    return out


def adaptive_grid(done, setting, design, widths):
    """(frequencies so far, complete): the refined grid of one sweep, as far as the stored items reach."""
    top = band_top(setting)
    f = sorted(v for v in F200 if v <= top)
    while True:
        h = sweep_h(done, setting, design, widths, f)
        if h is None:
            return f, False
        add = new_points(f, h, BAND[0], top)
        if not add:
            return f, True
        f = sorted(f + add)


def extra_f22_freqs(setting: str) -> list:
    """Points above the band of duct:40 (to 40 kHz), for the figure only."""
    top = band_top(setting)
    return [f for f in F200 if f > top] if setting == "duct:40" else []


def contour_start() -> list:
    """Points of the rectangle, counter-clockwise, in complex frequency (Hz); the loop closes."""
    (lo, hi), (bot, top) = CONTOUR["re_hz"], CONTOUR["im_hz"]
    st = CONTOUR["init_step_hz"]

    def line(a, b):
        n = max(2, int(np.ceil(abs(b - a) / st)) + 1)
        return [a + (b - a) * t for t in np.linspace(0.0, 1.0, n)][:-1]

    return (line(complex(lo, bot), complex(hi, bot)) + line(complex(hi, bot), complex(hi, top))
            + line(complex(hi, top), complex(lo, top)) + line(complex(lo, top), complex(lo, bot)))


def _cplx_item(design, z):
    return ("cplx", design, float(z.real), float(z.imag))


def contour_points(done, design):
    """(points so far, values or None, complete): the contour refined as far as the stored items reach."""
    pts = contour_start()
    while True:
        vals = [done.get(repr(_cplx_item(design, z))) for z in pts]
        if any(v is None for v in vals):
            return pts, None, False
        y = np.array([complex(*v["U2"]) for v in vals])
        new = []
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            dph = abs(np.angle(y[j] / y[i]))
            dlog = abs(np.log(abs(y[j]) / abs(y[i])))
            if (dph > CONTOUR["dphase_rad"] or dlog > CONTOUR["dlog"]) and abs(pts[j] - pts[i]) > CONTOUR["min_step_hz"]:
                new.append(i)
        if not new:
            return pts, y, True
        out = []
        for i, z in enumerate(pts):
            out.append(z)
            if i in new:
                out.append(0.5 * (z + pts[(i + 1) % len(pts)]))
        pts = out


NEWTON = {"step_hz": 0.01, "tol_hz": 1e-3, "max_iter": 15}


def edge_starts(pts, y) -> list:
    """Starts 1 Hz below each dip of |Y21| along the top edge (a zero close to the edge shows as a dip)."""
    z, a = np.asarray(pts, complex), np.abs(np.asarray(y))
    top = np.nonzero(np.isclose(z.imag, CONTOUR["im_hz"][1]))[0]
    top = top[np.argsort(z[top].real)]
    return [complex(z[i].real, CONTOUR["im_hz"][1] - 1.0) for i0, i, i1 in zip(top[:-2], top[1:-1], top[2:])
            if a[i] < a[i0] and a[i] < a[i1]]


def newton_tracks(done, design, roots) -> tuple[list, list]:
    """Newton iteration on Y21(f) at complex f from each start; (tracks, missing items).

    The derivative is the difference quotient over a real step of 0.01 Hz (Y21 is analytic).
    The starts are the moment estimates of the contour, moved below the axis (Im f <= -2.5 Hz),
    and the dips of |Y21| along the top edge.
    """
    tracks, need = [], []
    for r in roots:
        z = complex(float(r.real), float(min(-2.5, -abs(r.imag))))
        path = [z]
        status = "running"
        for _ in range(NEWTON["max_iter"]):
            a = done.get(repr(_cplx_item(design, z)))
            b = done.get(repr(_cplx_item(design, z + NEWTON["step_hz"])))
            if a is None or b is None:
                need += [_cplx_item(design, z), _cplx_item(design, z + NEWTON["step_hz"])]
                break
            ya, yb = complex(*a["U2"]), complex(*b["U2"])
            z_new = z - ya * NEWTON["step_hz"] / (yb - ya)
            z_new = complex(float(z_new.real), float(z_new.imag))
            path.append(z_new)
            if abs(z_new - z) < NEWTON["tol_hz"]:
                status = "converged"
                z = z_new
                break
            z = z_new
        else:
            status = "not converged"
        tracks.append({"start_hz": [path[0].real, path[0].imag], "zero_hz": [z.real, z.imag],
                       "iterations": len(path) - 1, "status": status})
    return tracks, need


def plan(done) -> dict:
    """All items that the stored results call for now, and whether the plan is complete."""
    items = [("match", d, fm) for d in DESIGNS for fm in (MATCH_F, MATCH_F_LOW)]
    widths = {}
    for d in DESIGNS:
        for fm, name in ((MATCH_F, d), (MATCH_F_LOW, d + "@5hz")):
            v = done.get(repr(("match", d, fm)))
            if v is not None:
                widths[name] = v["width_m"]
    if len(widths) < 2 * len(DESIGNS):
        return {"items": items, "widths": widths, "complete": False}
    complete = True
    grids = {}
    for setting, designs in SETTINGS.items():
        for d in designs:
            f, ok = adaptive_grid(done, setting, d, widths)
            grids[(setting, d)] = f
            complete &= ok
            items += sweep_items(setting, d, widths, f)
    items += sweep_items("duct:40", "groove", widths, extra_f22_freqs("duct:40"))
    for d in DESIGNS:
        r = L4["refine"][d]
        for f in F40:
            for kind, w in ((d, None), ("straight", widths[d])):
                items += [_l3("wall", kind, w, f), _l3("wall", kind, w, f, r), (4, "wall", kind, w, f, r)]
    widths4 = {}
    for d in DESIGNS:
        items.append(("match4", d))
        v = done.get(repr(("match4", d)))
        if v is None:
            complete = False
            continue
        widths4[d] = v["width_m"]
        items += [(4, "wall", "straight", v["width_m"], f, L4["refine"][d]) for f in F40]
    contours, newton = {}, {}
    for d in CONTOUR["designs"]:
        pts, y, ok = contour_points(done, d)
        contours[d] = (pts, y)
        complete &= ok
        items += [_cplx_item(d, z) for z in pts]
        if ok:
            c = contour_count(pts, y)
            roots = [complex(*z) for z in c.get("zeros_hz", [])] if c["n_zeros"] > 0 else []
            if roots:
                roots += edge_starts(pts, y)
            tracks, need = newton_tracks(done, d, roots)
            newton[d] = tracks
            items += need
            complete &= not need
    items = list(dict.fromkeys(items))
    complete &= all(repr(it) in done for it in items)
    return {"items": items, "widths": widths, "widths4": widths4, "grids": grids, "contours": contours,
            "newton": newton, "complete": complete}


def job() -> None:
    """Run every missing item (2 processes), then write the result. Resumable."""
    t0 = time.perf_counter()
    while True:
        path, done = _partial()
        pl = plan(done)
        missing = [it for it in pl["items"] if repr(it) not in done]
        print(f"{NAME}: {len(pl['items']) - len(missing)} of {len(pl['items'])} items done, "
              f"{len(missing)} to run, elapsed {time.perf_counter() - t0:.0f} s", flush=True)
        if not missing:
            break
        # Heavy items (the comb, level 4) each run in a fresh process, so that memory kept by
        # earlier solves does not add up (2 GB per job); light items share their processes.
        heavy = [it for it in missing if it[0] in ("match", "match4", 4) or it[1] == "comb" or it[2] == "comb"]
        heavy_set = set(heavy)
        light = [it for it in missing if it not in heavy_set]
        import studies.budget_fem as me       # the workers import the function by its module name
        ctx = mp.get_context("spawn")
        with open(path, "a") as fh:
            for batch, per_child in ((heavy, 1), (light, 50)):
                if not batch:
                    continue
                with ctx.Pool(PROCESSES, maxtasksperchild=per_child) as pool:
                    for n, (key, val) in enumerate(pool.imap_unordered(me.work, batch, chunksize=1)):
                        done[key] = val
                        fh.write(json.dumps([key, val]) + "\n")
                        fh.flush()
                        if n % 25 == 0 or key.startswith("('match'"):
                            print(f"  [{n + 1}/{len(batch)}] {key}: {val.get('seconds', 0):.1f} s, "
                                  f"peak {val.get('peak_mb', 0):.0f} MB, elapsed {time.perf_counter() - t0:.0f} s",
                                  flush=True)
    run()


# ---------------------------------------------------------------- analysis

def band_integral(f, il) -> dict:
    """Integral of IL d(lambda) over the band of f (trapezoid in ln f), with the gain and loss areas (dB m)."""
    f = np.asarray(f, float)
    il = np.asarray(il, float)
    w = AIR.c0 / f
    lf = np.log(f)
    tot = float(np.trapezoid(il * w, lf))
    gain = float(np.trapezoid(np.clip(il, 0.0, None) * w, lf))
    loss = float(np.trapezoid(np.clip(il, None, 0.0) * w, lf))
    return {"total": tot, "gain": gain, "loss": loss, "n": int(f.size), "f_lo": float(f[0]), "f_hi": float(f[-1])}


def zero_count(f, h) -> dict:
    """Zeros of the treated Y21 from the phase of h on a refined grid.

    A step of arg h near pi that stays at the finest step is a zero or a pole of h
    within that step. A dip of |h| (both ends of the step below their outer
    neighbours) is a zero on the real axis: its sign change shows as +-pi plus the
    smooth change s of the step, and the sign follows s, not the zero. Loss moves a
    cavity zero to the non-causal side (Im omega > 0), which turns the phase by +pi:
    use pi + s. A peak of |h| is a pole of the treated Y21; passive poles lie on the
    non-causal side and turn the phase by -pi: keep the step. With these rules, the
    winding of arg h over the band is -1 for each mirror pair of zeros in the causal
    half-plane. If a step cannot be classified, or a fast step is not at the finest
    level, the count is "not resolved".
    """
    f = np.asarray(f, float)
    lf = np.log(f)
    h = np.asarray(h)
    a = np.abs(h)
    d = np.angle(h[1:] / h[:-1])
    finest = np.diff(lf) < STEP / 2 ** REFINE_RULE["max_halvings"] * 1.01
    fast = (np.abs(d) > ZERO_JUMP) & finest
    unresolved = (np.abs(d) > REFINE_RULE["dphase_rad"]) & ~fast
    kind = np.full(d.size, "", dtype=object)
    for i in np.nonzero(fast)[0]:
        if i == 0 or i + 2 >= a.size:
            kind[i] = "ambiguous"
            continue
        inner, outer = (a[i], a[i + 1]), (a[i - 1], a[i + 2])
        if max(inner) < min(outer):
            kind[i] = "zero"
        elif min(inner) > max(outer):
            kind[i] = "pole"
        else:
            kind[i] = "ambiguous"
    zero = kind == "zero"
    step = np.where(zero, np.pi + (d - np.pi * np.sign(d)), d)
    winding = float(np.sum(step) / (2.0 * np.pi))
    n_amb = int(np.sum(kind == "ambiguous"))
    resolved = n_amb == 0 and int(unresolved.sum()) == 0 and abs(winding - round(winding)) < 0.25
    mid = lambda m: [float(np.sqrt(f[i] * f[i + 1])) for i in np.nonzero(m)[0]]
    return {"real_axis_zeros_hz": mid(zero), "n_real_axis": int(zero.sum()),
            "fast_poles_hz": mid(kind == "pole"), "ambiguous_steps_hz": mid(kind == "ambiguous"),
            "n_unresolved_steps": int(unresolved.sum()), "winding": winding, "resolved": bool(resolved),
            "causal_pairs": int(-round(winding)) if resolved else None,
            "phase_start_rad": float(np.angle(h[0])), "phase_end_rad": float(np.sum(step) + np.angle(h[0]))}


def level1_block(setting: str, design: str, f_points) -> dict:
    """Level 1 in ideal air on the same points, on a dense grid of the band, and over the full axis."""
    p = pitch_of(setting)
    g1 = treated(design, p)
    r1 = bg.default_reference(g1)
    top = band_top(setting)
    il_pts = bg.insertion_loss_general(g1, r1, np.asarray(f_points), lossy=False, air=AIR)
    dense = np.geomspace(BAND[0], top, DENSE_N)
    il_dense = bg.insertion_loss_general(g1, r1, dense, lossy=False, air=AIR)
    edges = tuple(sorted({BAND[0], top, BAND[1]}))
    full = bg.il_integral_general(g1, r1, bg.log_grid(1e-2, 3e7, 400001, edges), lossy=False, air=AIR, edges=edges)
    V = DESIGNS[design].count * DESIGNS[design].width * DESIGNS[design].depth
    return {"il_db": il_pts, "dense": band_integral(dense, il_dense), "full_axis": full,
            "formula_db_m": full["budget"], "volume_m2": V,
            "one_cavity_adiabatic_db_m": bg.one_cavity_budget_db_m(V, 0.0, p, air=AIR, lossy=False),
            "prefactor_adiabatic_db_m": bg.prefactor_db_m(AIR, False), "prefactor_isothermal_db_m": bg.prefactor_db_m(AIR, True),
            "static_delay_s": bg.static_delay(g1, r1, air=AIR, lossy=False)}


def sweep_block(done, setting, design, widths, freqs) -> dict:
    top = band_top(setting)
    fb = [f for f in freqs if f <= top]
    g200 = [f for f in F200 if f <= top]
    h = sweep_h(done, setting, design, widths, fb)
    il = -20.0 * np.log10(np.abs(h))
    h200 = sweep_h(done, setting, design, widths, g200)
    il200 = -20.0 * np.log10(np.abs(h200))
    hp = sweep_h(done, setting, design, widths, fb, ref="plain")
    l1 = level1_block(setting, design, fb)
    il1_200 = bg.insertion_loss_general(treated(design, pitch_of(setting)), bg.default_reference(treated(design, pitch_of(setting))),
                                        np.asarray(g200), lossy=False, air=AIR)
    w = 2.0 * np.pi * np.asarray(fb[:2])
    low = {}
    if setting != "duct:2":
        h5 = sweep_h(done, setting, design, widths, fb, ref="matched_5hz")
        il5 = -20.0 * np.log10(np.abs(h5))
        low = {"il_matched_5hz_db": il5, "matched_5hz_resolved": band_integral(fb, il5),
               "static_delay_matched_5hz_s": [float(-np.angle(h5[i]) / w[i]) for i in range(2)]}
    return low | {"setting": setting, "design": design, "pitch_m": pitch_of(setting), "band_hz": [BAND[0], top],
            "reference": _primary(setting), "f_hz": fb, "il_db": il, "phase_rad": np.angle(h),
            "il_plain_ref_db": -20.0 * np.log10(np.abs(hp)),
            "resolved": band_integral(fb, il), "grid200": band_integral(g200, il200),
            "plain_ref_resolved": band_integral(fb, -20.0 * np.log10(np.abs(hp))),
            "static_delay_from_phase_s": [float(-np.angle(h[i]) / w[i]) for i in range(2)],
            "static_delay_plain_ref_s": [float(-np.angle(hp[i]) / w[i]) for i in range(2)],
            "level1": l1 | {"grid200": band_integral(g200, il1_200), "on_level3_points": band_integral(fb, l1["il_db"])},
            "zeros": zero_count(fb, h),
            "max_ndofs": max(done[repr(_l3(setting, design, None, f))]["ndofs"] for f in fb),
            "max_peak_mb": max(done[repr(_l3(setting, k, wd, f))]["peak_mb"] for f in fb
                               for k, wd in [(design, None)] + list(_refs(setting, design, widths).values())),
            "sigma_vs_u2_il_max_diff_db": _sigma_check(done, setting, design, widths, fb)}


def _sigma_check(done, setting, design, widths, fb) -> float:
    """Largest difference between IL from the U2 ratio and IL from the power ratio."""
    kind, width = _refs(setting, design, widths)[_primary(setting)]
    out = 0.0
    for f in fb:
        a, b = done[repr(_l3(setting, design, None, f))], done[repr(_l3(setting, kind, width, f))]
        il_u = -20.0 * np.log10(abs(complex(*a["U2"]) / complex(*b["U2"])))
        il_s = -10.0 * np.log10(a["sigma"] / b["sigma"])
        out = max(out, abs(il_u - il_s))
    return out


def level4_block(done, design, widths, widths4) -> dict:
    """Level 4 against level 3 on 40 points. Primary: each level with its own matched reference
    (|Y21| equal at 50 Hz, the rule of the plan); also as run, with the level-3 width at level 4."""
    r = L4["refine"][design]
    w3, w4 = widths[design], widths4[design]

    def il(level, refine, w):
        hs = []
        for f in F40:
            a = done[repr((level, "wall", design, None, f, refine))]
            b = done[repr((level, "wall", "straight", w, f, refine))]
            hs.append(complex(*a["U2"]) / complex(*b["U2"]))
        return -20.0 * np.log10(np.abs(np.array(hs)))

    il4, il4_run, il3, il3m = il(4, r, w4), il(4, r, w3), il(3, 1.0, w3), il(3, r, w3)
    b4, b4_run, b3, b3m = (band_integral(F40, x) for x in (il4, il4_run, il3, il3m))
    rows4 = [done[repr((4, "wall", k, wd, f, r))] for f in F40 for k, wd in ((design, None), ("straight", w4), ("straight", w3))]
    m4 = done[repr(("match4", design))]
    return {"refine": r, "f_hz": list(F40), "width_level4_m": w4, "width_change_level4": m4["width_change"],
            "il_level4_db": il4, "il_level4_as_run_db": il4_run, "il_level3_db": il3, "il_level3_same_mesh_db": il3m,
            "level4": b4, "level4_as_run": b4_run, "level3": b3, "level3_same_mesh": b3m,
            "difference_db_m": b4["total"] - b3["total"],
            "difference_as_run_db_m": b4_run["total"] - b3["total"],
            "difference_same_mesh_db_m": b4["total"] - b3m["total"],
            "max_abs_il_difference_db": float(np.max(np.abs(il4 - il3))),
            "il_level4_at_50hz_db": float(il4[0]), "il_level4_as_run_at_50hz_db": float(il4_run[0]),
            "max_ndofs": max(x["ndofs"] for x in rows4), "max_peak_mb": max(x["peak_mb"] for x in rows4),
            "max_W_gap_over_W_t": max(x["W_gap_over_W_t"] for x in rows4),
            "pass": bool(abs(b4["total"] - b3["total"]) <= T30["level4_abs_db_m"]),
            "pass_as_run": bool(abs(b4_run["total"] - b3["total"]) <= T30["level4_abs_db_m"])}


def contour_count(pts, y) -> dict:
    """Zeros of the treated Y21 inside the contour (argument principle) and their positions.

    Y21 of a passive gap has no pole in the causal half-plane, so the winding of Y21 along
    the closed counter-clockwise contour is the number N of zeros inside. The power sums of
    the zeros follow from s_k = z0^k N - (k / 2 pi i) * integral of z^(k-1) log Y dz (log Y
    continuous along the loop, z0 the first point); Newton's identities give the zeros.
    Each zero z (Hz) adds tau = 4 |Im w| / |w|^2 (w = 2 pi z) to the zero sum of the law.
    """
    z = np.asarray(pts, complex)
    y = np.asarray(y, complex)
    zz = np.append(z, z[0])
    yy = np.append(y, y[0])
    dph = np.angle(yy[1:] / yy[:-1])
    n_float = float(np.sum(dph) / (2.0 * np.pi))
    n = int(round(n_float))
    out = {"n_points": int(z.size), "winding": n_float, "n_zeros": n,
           "max_phase_step_rad": float(np.max(np.abs(dph))), "rectangle_hz": CONTOUR}
    if n <= 0:
        return out | {"zeros_hz": [], "tau_sum_s": 0.0, "deficit_db_m": 0.0}
    zc = 0.5 * (CONTOUR["re_hz"][0] + CONTOUR["re_hz"][1]) + 0.5j * (CONTOUR["im_hz"][0] + CONTOUR["im_hz"][1])
    R = 0.5 * (CONTOUR["re_hz"][1] - CONTOUR["re_hz"][0])
    u = (zz - zc) / R
    L = np.log(np.abs(yy)) + 1j * np.concatenate([[np.angle(yy[0])], np.angle(yy[0]) + np.cumsum(dph)])
    du = np.diff(u)
    psum = []
    for k in range(1, n + 1):
        g = u ** (k - 1) * L
        integral = np.sum(0.5 * (g[1:] + g[:-1]) * du)
        psum.append(u[0] ** k * n - k * integral / (2j * np.pi))
    e = [1.0 + 0j]
    for k in range(1, n + 1):
        e.append(sum((-1) ** (i - 1) * e[k - i] * psum[i - 1] for i in range(1, k + 1)) / k)
    coeffs = [(-1) ** k * e[k] for k in range(n + 1)]
    roots = zc + R * np.roots(coeffs)
    w = 2.0 * np.pi * roots
    tau = 4.0 * np.abs(w.imag) / np.abs(w) ** 2
    return out | {"zeros_hz": [[float(r.real), float(r.imag)] for r in roots], "tau_s": tau,
                  "tau_sum_s": float(np.sum(tau)),
                  "deficit_db_m": float(-bg.DB_PER_NEPER * np.pi**2 * AIR.c0 * np.sum(tau))}


def verdict(ok: bool) -> str:
    return "pass" if ok else "fail"


def t30(sw, l4, match, match5) -> dict:
    r200 = abs(sw["grid200"]["total"]) / sw["grid200"]["gain"]
    rres = abs(sw["resolved"]["total"]) / sw["resolved"]["gain"]
    clean = abs(match["width_change"]) <= T30["max_width_change"]
    fixed_ok = r200 < T30["rel_gain"] and l4["pass"]
    return {"criterion": "|band integral| < 5% of the gross gain at level 3 (50 Hz to 40 kHz, 200 points), "
                         "and level 4 within 0.1 dB m of level 3 (40 points); width change above 5%: not clean",
            "width_change": match["width_change"], "clean": bool(clean),
            "grid200": {"total_db_m": sw["grid200"]["total"], "gain_db_m": sw["grid200"]["gain"],
                        "ratio": r200, "pass": bool(r200 < T30["rel_gain"])},
            "resolved": {"total_db_m": sw["resolved"]["total"], "gain_db_m": sw["resolved"]["gain"],
                         "n_points": sw["resolved"]["n"], "ratio": rres, "pass": bool(rres < T30["rel_gain"])},
            "level4": {"difference_db_m": l4["difference_db_m"], "pass": l4["pass"],
                       "width_change_level4": l4["width_change_level4"],
                       "difference_as_run_db_m": l4["difference_as_run_db_m"], "pass_as_run": l4["pass_as_run"]},
            "matched_5hz": {"width_change": match5["width_change"],
                            "resolved_total_db_m": sw["matched_5hz_resolved"]["total"],
                            "resolved_ratio": abs(sw["matched_5hz_resolved"]["total"]) / sw["matched_5hz_resolved"]["gain"]},
            "level1_dense_band_db_m": sw["level1"]["dense"]["total"],
            "level1_full_axis_db_m": sw["level1"]["full_axis"]["total"],
            "result": verdict(fixed_ok) if clean else "not clean",
            "result_resolved": verdict(rres < T30["rel_gain"] and l4["pass"]) if clean else "not clean"}


def t31(sw) -> dict:
    i3, i1 = sw["resolved"]["total"], sw["level1"]["dense"]["total"]
    j3, j1 = sw["grid200"]["total"], sw["level1"]["grid200"]["total"]
    rel = abs(i3 - i1) / abs(i1)
    rel200 = abs(j3 - j1) / abs(j1)
    return {"criterion": "band integral in the duct positive and within 10% of level 1 over the same band",
            "band_hz": sw["band_hz"], "level3_db_m": i3, "level1_db_m": i1, "relative_difference": rel,
            "positive": bool(i3 > 0.0), "within_10pct": bool(rel <= T31["rel_level1"]),
            "grid200": {"level3_db_m": j3, "level1_db_m": j1, "relative_difference": rel200},
            "level1_full_axis_db_m": sw["level1"]["full_axis"]["total"],
            "level1_full_axis_parts": sw["level1"]["full_axis"]["parts"],
            "formula_adiabatic_db_m": sw["level1"]["formula_db_m"],
            "share_of_formula_in_band_level1": i1 / sw["level1"]["formula_db_m"],
            "plain_reference_level3_db_m": sw["plain_ref_resolved"]["total"],
            "matched_5hz_level3_db_m": sw["matched_5hz_resolved"]["total"],
            "static_delay_level3_s": sw["static_delay_from_phase_s"][0],
            "static_delay_level3_matched_5hz_s": sw["static_delay_matched_5hz_s"][0],
            "static_delay_level1_s": sw["level1"]["static_delay_s"],
            "result": verdict(i3 > 0.0 and rel <= T31["rel_level1"])}


def f22a(sweeps, done, widths) -> dict:
    """Figure F22 panel a: the groove in a duct (p = 2 mm), an array (p = 40 mm) and a wall."""
    out = {}
    for setting, label in (("duct:2", "duct"), ("duct:40", "array_40mm"), ("wall", "wall")):
        sw = sweeps[f"{setting}|groove"]
        f = list(sw["f_hz"])
        il = list(sw["il_db"])
        extra = extra_f22_freqs(setting)
        flag = [False] * len(f)
        if extra:
            h = sweep_h(done, setting, "groove", widths, extra)
            il += list(-20.0 * np.log10(np.abs(h)))
            f += extra
            flag += [True] * len(extra)
        p = pitch_of(setting)
        g1 = treated("groove", p)
        il1 = bg.insertion_loss_general(g1, bg.default_reference(g1), np.asarray(f), lossy=False, air=AIR)
        line_f = np.geomspace(20.0, 1e5, 2000)
        line = bg.insertion_loss_general(g1, bg.default_reference(g1), line_f, lossy=False, air=AIR)
        out[label] = {"setting": setting, "f_hz": f, "wavelength_m": [AIR.c0 / v for v in f], "il_level3_db": il,
                      "il_level1_db": il1, "above_cross_mode": flag,
                      "level1_line": {"f_hz": line_f, "wavelength_m": AIR.c0 / line_f, "il_db": line},
                      "level1_full_axis": {k: sw["level1"]["full_axis"][k] for k in ("total", "gain", "loss")},
                      "level3_band": sw["resolved"], "band_hz": sw["band_hz"]}
    out["note"] = ("Level-3 points (ideal air) on the level-1 lines. Areas: level 1 over the full axis "
                   "(0.94, 0.047, 0.000 dB m with the adiabatic prefactor). Points of the 40 mm array above "
                   "0.95 c0/p (above_cross_mode) are outside the band of test T31; points near a cross-mode "
                   "cut-on (c0/p, 2 c0/p, ...) are less accurate (PML at grazing).")
    return out


def assemble(done) -> dict:
    pl = plan(done)
    widths, grids = pl["widths"], pl["grids"]
    match = {d: done[repr(("match", d, MATCH_F))] for d in DESIGNS}
    match5 = {d: done[repr(("match", d, MATCH_F_LOW))] for d in DESIGNS}
    sweeps = {f"{s}|{d}": sweep_block(done, s, d, widths, grids[(s, d)]) for s, ds in SETTINGS.items() for d in ds}
    l4 = {d: level4_block(done, d, widths, pl["widths4"]) for d in DESIGNS}
    contours = {d: contour_count(*pl["contours"][d]) for d in CONTOUR["designs"]}
    for d, c in contours.items():
        sw = sweeps[f"wall|{d}"]
        f, il3, il1 = np.asarray(sw["f_hz"]), np.asarray(sw["il_db"]), np.asarray(sw["level1"]["il_db"])
        m = (f >= 3600.0) & (f <= 4200.0)
        c["level3_minus_level1_3600_4200_hz_db_m"] = band_integral(f[m], il3[m])["total"] - band_integral(f[m], il1[m])["total"]
        c["level3_minus_level1_band_db_m"] = sw["resolved"]["total"] - sw["level1"]["dense"]["total"]
        c["zeros_from_moments_hz"] = c.pop("zeros_hz", [])
        c.pop("tau_s", None), c.pop("tau_sum_s", None), c.pop("deficit_db_m", None)
        tracks = pl["newton"].get(d, [])
        (lo, hi), (bot, top) = CONTOUR["re_hz"], CONTOUR["im_hz"]
        inside = []
        for tr in tracks:
            z = complex(*tr["zero_hz"])
            tr["inside"] = bool(tr["status"] == "converged" and lo < z.real < hi and bot < z.imag < top)
            if tr["inside"] and all(abs(z - q) > 0.05 for q in inside):
                inside.append(z)
        w = 2.0 * np.pi * np.array(inside, complex)
        tau = 4.0 * np.abs(w.imag) / np.abs(w) ** 2 if inside else np.array([])
        c["newton"] = tracks
        c["zeros_hz"] = [[z.real, z.imag] for z in inside]
        c["n_zeros_located"] = len(inside)
        c["tau_s"] = tau
        c["tau_sum_s"] = float(np.sum(tau))
        c["deficit_db_m"] = float(-bg.DB_PER_NEPER * np.pi**2 * AIR.c0 * np.sum(tau))
    tests = {"T30": {d: t30(sweeps[f"wall|{d}"], l4[d], match[d], match5[d]) for d in DESIGNS},
             "T31": {f"{d}|{s}": t31(sweeps[f"{s}|{d}"]) for s in ("duct:10", "duct:40") for d in DESIGNS}}
    tests["T30"]["result"] = ("not clean" if any(v["result"] == "not clean" for v in tests["T30"].values())
                              else verdict(all(v["result"] == "pass" for v in tests["T30"].values())))
    tests["T30"]["result_resolved"] = verdict(all(v["result_resolved"] == "pass" for k, v in tests["T30"].items()
                                                  if isinstance(v, dict)))
    tests["T31"]["result"] = verdict(all(v["result"] == "pass" for v in tests["T31"].values()))
    zeros = {k: sw["zeros"] for k, sw in sweeps.items()}
    rows = [v for k, v in done.items() if not k.startswith(("('match'", "('match4'"))]
    return {"complete": True, "widths": match, "widths_5hz": match5, "sweeps": sweeps, "level4": l4, "tests": tests,
            "zeros": zeros, "contour_zeros": contours,
            "F22a": f22a(sweeps, done, widths),
            "cost": {"items": len(rows), "solver_seconds": sum(v["seconds"] for v in rows),
                     "max_peak_mb": max(v["peak_mb"] for v in rows), "max_ndofs": max(v["ndofs"] for v in rows)},
            "items": done}


def _inputs() -> dict:
    return {"gap": {"width_m": GAP_W, "depth_m": GAP_D}, "designs": DESIGNS, "band_hz": BAND, "n_grid": len(F200),
            "n_level4": len(F40), "refine_rule": REFINE_RULE, "match_f_hz": MATCH_F, "match_f_low_hz": MATCH_F_LOW,
            "settings": SETTINGS,
            "cut_on_share": CUTON_SHARE, "duct_exterior": DUCT_PML, "level3_wall": "exact half-plane operator",
            "level4": L4, "ideal_air": "level 3 lossy=False; level 4 slip, adiabatic walls",
            "T30": T30, "T31": T31, "zero_jump_rad": ZERO_JUMP, "contour": CONTOUR,
            "solver_retry": "a solve whose relative residual is above 1e-9 is repeated and accepted when its "
                            f"normwise backward error is below {BACKWARD_ERROR:g} (both stored per item)"}


def run():
    """Assemble results/budget_fem.json from the stored items (partial file or the earlier result)."""
    path = RESULTS / f"{NAME}.partial.jsonl"
    done = None
    if path.exists():
        _, done = _partial()
    else:
        old = RESULTS / f"{NAME}.json"
        if old.exists():
            with open(old) as fh:
                done = json.load(fh)["data"].get("items")
    if not done or not plan(done)["complete"]:
        n = len(done) if done else 0
        status = {"complete": False, "status": f"running or stopped: {n} items stored; run python -m studies.budget_fem job",
                  "tests": {"T30": {"result": "not run"}, "T31": {"result": "not run"}}}
        write_result(NAME, status, _inputs(), AIR)
        return status
    data = assemble(done)
    write_result(NAME, data, _inputs(), AIR)
    path.unlink(missing_ok=True)
    return data


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "job":
        job()
    else:
        run()
