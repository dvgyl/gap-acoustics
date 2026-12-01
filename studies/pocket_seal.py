"""C10: the pocket seal. Two tight lands with a pocket between them.

Known practice: a slit coupled to a damped cavity (Ringger and Hartmann 1989)
and double seals with an air space between them. The decibel budget (claim C9,
`gap_acoustics.budget`) explains why such a pocket works only when the lands
are tight, and it sizes the pocket.

Geometry (per metre of door edge)
  land     clearance x (0.05 to 0.3 mm); the narrow parts have the total
           length l (12, 24 or 40 mm), so the steady flow resistance is
           r = 12 mu l / x^3.
  pocket   cross-section V = b h (20 to 200 mm^2), b along the wall depth,
           h = 10 mm into the frame (quarter-wave resonance near 8.6 kHz,
           above the 5 kHz band). It opens between the two narrow parts, where
           the share xi (0.25, 0.5, 0.75) of r lies on the source side. It is
           continuous along the edge or divided into cells.
  r kept   the pocket mouth adds b to the wall depth, so r is the r of the bare
           land of length l (agreement row D1). Level 1 treats the pocket as a
           point shunt: SlitGap.straight(x, l, branches=(Branch(b, h, position=xi),)).
           Level 3 meshes the true geometry (`level3_gap`, depth l + b).
  retrofit a pocket cut into an existing land of depth l leaves only l - b of
           narrow land, so r falls. This case is stored separately
           (`retrofit_gap`): its low-frequency cost is 20 log10((l - b) / l).

Quantities
  f_c      corner frequency with the adiabatic compliance (row D6):
           f_c = 1 / (2 pi r C_ad xi (1 - xi)), C_ad = V / (rho0 c0^2), which is
           2 / (pi r C_ad) at mid depth. A continuous pocket at angle s has
           C_ad (1 - s^2).
  B        the budget (dB m), and its share in 20 Hz to 20 kHz (row D2).
  IL       band insertion loss of the pocket against the bare land: normal
           incidence, s = 0.6, and diffuse field; third-octave bands.
  door     reference door of study `breach` (leaf area and gap length). Leaves
           with a flat R of 30, 40, 50 dB give the 1 dB breach width in each
           band. Mass-law leaves with R_w 30, 40, 50 give R_w and STC.
  harm     door R without the pocket minus door R with the pocket, at the same
           clearance; its largest value over the bands 100 to 5000 Hz.

Rules and tests (fixed before the runs)
  free of harm   for a leaf class: harm <= 1 dB at every clearance of X_GRID up
                 to 0.3 mm (the studied range), in every band 100 to 5000 Hz.
  best pocket    among the pockets (l, V, xi, cells or continuous) that are free
                 of harm for the 40 dB leaf: the largest of min(ratio 2 kHz,
                 ratio 4 kHz), where ratio = breach width with the pocket over
                 breach width without it. The designs are also judged by their
                 worst band, R_w and STC.
  T7  one-pole law: for every cell design with x <= 2 delta_v(f_c), the
      normal-incidence band IL is within 1.5 dB of the band mean of
      10 log10(1 + (f / f_c)^2) in every band whose centre lies in [f_c, 4 f_c].
  T8  the best pocket has a ratio >= 1.5 in the 2 and 4 kHz bands (40 dB leaf)
      at level 1, and for the same design at level 3. If no pocket is free of
      harm, the result is "no pocket is free of harm at this clearance"; the
      table `T8_per_clearance` then gives, for each clearance, the pockets that
      are free of harm up to that clearance.
  Level 3: the breach width is moved by the level-3 to level-1 ratio of the
      diffuse band leak at the level-1 breach width, with the local exponent
      p = d ln A / d ln x: x3 = x1 (A1 / A3)^(1/p). Band means use 5
      Gauss-Legendre points in log f at both levels. The level-3 runs are made
      by `python -m studies.groove level3`, which reads `level3_requests` from
      this file and stores its results in results/groove.json.

Run:  python -m studies pocket_seal   (level 1, a few minutes; level-3 parts
      are filled in when results/groove.json holds the level-3 runs)
Writes results/pocket_seal.json (figures F18 and F19).
"""
from __future__ import annotations

import json
import time
from itertools import product

import numpy as np
from scipy import optimize

from gap_acoustics import Air, Branch, Segment, SlitGap, bands, leaf_for_Rw, leak_area, rating_Rw, rating_STC
from gap_acoustics import budget as bd
from gap_acoustics.incidence import sigma_tl, transfer_admittance
from studies import RESULTS, write_result
from studies.breach import AREA, GAP_LENGTH

NAME = "pocket_seal"
AIR = Air()

X_STUDY = (0.05e-3, 0.10e-3, 0.15e-3, 0.20e-3, 0.30e-3)
LANDS = (12e-3, 24e-3, 40e-3)
AREAS = (20e-6, 40e-6, 80e-6, 120e-6, 200e-6)
POCKET_DEPTH = 10e-3
POSITIONS = (0.25, 0.5, 0.75)
CONTINUOUS = (False, True)              # cells first
S_OBLIQUE = 0.6

BANDS = bands.nominal(100.0, 5000.0)
ALL_BANDS = bands.nominal(20.0, 20000.0)
N_BAND = 25
LEAF_FLAT_DB = (30.0, 40.0, 50.0)
LEAF_RW = (30, 40, 50)
DR = 1.0                                 # breach criterion, dB of door R against the sealed leaf
HARM_DB = 1.0                            # the rule: no band loses more than this
X_GRID = tuple(sorted({float(v) for v in np.round(np.geomspace(0.02e-3, 1.5e-3, 37), 10)} | set(X_STUDY)))
X_HARM_MAX = max(X_STUDY)
AUDIO_N = 131011                         # points of the full-axis integral for the audio-band share

T7 = {"tolerance_dB": 1.5, "span": 4.0, "max_x_over_delta_v": 2.0, "angle_s": 0.0}
T8 = {"leaf_dB": 40.0, "bands_hz": (2000.0, 4000.0), "min_ratio": 1.5}
F18_FAMILY = {"land_m": 24e-3, "area_m2": 40e-6, "position": 0.5}   # the 4 x 10 mm pocket of the plan
F18_X = (0.05e-3, 0.1e-3, 0.2e-3)
L3_X = (0.05e-3, 0.1e-3, 0.2e-3)        # level-3 sweeps of the selected pocket (with group "groove")
L3_GL = 5                               # Gauss-Legendre points per band for the level-3 diffuse check
T8_THRESHOLD_MARGIN = 1.1               # threshold item at 1.1 x 1.5 x the bare breach width (see t8_level3)


# ---------------------------------------------------------------- geometry

def pocket_width(area: float) -> float:
    """Opening b of the pocket along the wall depth, for the pocket depth h = POCKET_DEPTH."""
    return area / POCKET_DEPTH


def bare_gap(x: float, land: float) -> SlitGap:
    return SlitGap.straight(x, land)


def pocket_gap(x: float, land: float, area: float, position: float, continuous: bool = False) -> SlitGap:
    """Level-1 model: the pocket as a point shunt between narrow lands of total length `land`."""
    return SlitGap.straight(x, land, branches=(Branch(pocket_width(area), POCKET_DEPTH, count=1,
                                                      position=position, continuous=continuous),))


def level3_gap(x: float, land: float, area: float, position: float, continuous: bool = False) -> SlitGap:
    """True geometry for level 3: the pocket mouth (width b) lies between the two narrow parts.

    The wall depth is land + b. The groove is cut into the +x wall over
    [xi land, xi land + b], so the narrow land keeps the length `land` and r is kept.
    """
    b = pocket_width(area)
    depth = land + b
    return SlitGap.straight(x, depth, branches=(Branch(b, POCKET_DEPTH, count=1,
                                                       position=(position * land + 0.5 * b) / depth,
                                                       continuous=continuous),))


def retrofit_gap(x: float, land: float, area: float, position: float, continuous: bool = False):
    """A pocket cut into an existing land of depth `land` (centre at position * land). None if it does not fit."""
    b = pocket_width(area)
    lo, hi = position * land - 0.5 * b, (1.0 - position) * land - 0.5 * b
    if lo <= 0.0 or hi <= 0.0:
        return None
    return SlitGap.straight(x, land - b, branches=(Branch(b, POCKET_DEPTH, count=1, position=lo / (land - b),
                                                          continuous=continuous),))


def spec(gap: SlitGap) -> dict:
    """JSON form of a SlitGap (inverse of `build`)."""
    return {"segments": [[s.width, s.depth] for s in gap.segments],
            "branches": [{"width": b.width, "depth": b.depth, "count": b.count, "position": b.position,
                          "continuous": b.continuous, "pitch": b.pitch} for b in gap.branches]}


def build(sp: dict) -> SlitGap:
    return SlitGap(tuple(Segment(w, d) for w, d in sp["segments"]),
                   branches=tuple(Branch(**b) for b in sp["branches"]))


def family_key(land, area, position, continuous) -> str:
    return f"l={land * 1e3:g}mm V={area * 1e6:g}mm2 xi={position:g} {'continuous' if continuous else 'cells'}"


# ---------------------------------------------------------------- physics helpers

def corner_frequency(x, land, area, position, s=0.0, continuous=False, adiabatic=True) -> float:
    """f_c = 1 / (2 pi r C xi (1 - xi)); C adiabatic V / (rho0 c0^2) (row D6) or isothermal gamma times that."""
    r = 12.0 * AIR.mu * land / x**3
    c = area / (AIR.rho0 * AIR.c0**2) * (1.0 if adiabatic else AIR.gamma)
    if continuous and adiabatic:
        c *= 1.0 - s * s
    return float(1.0 / (2.0 * np.pi * r * c * position * (1.0 - position)))


def one_pole_band(fc_bands, f_c) -> np.ndarray:
    """Band mean of the one-pole law: -10 log10(mean of 1 / (1 + (f / f_c)^2))."""
    return -10.0 * np.log10(bands.band_average(lambda f: 1.0 / (1.0 + (f / f_c) ** 2), fc_bands, N_BAND))


def band_il_angle(gap, ref, fc_bands, s) -> np.ndarray:
    """Band IL at one angle: 10 log10(mean |Y21_ref|^2 / mean |Y21_gap|^2)."""
    pts = bands.band_points(fc_bands, N_BAND)
    yb = transfer_admittance(ref, pts.ravel(), s, AIR, True)[0].reshape(pts.shape)
    yt = transfer_admittance(gap, pts.ravel(), s, AIR, True)[0].reshape(pts.shape)
    return 10.0 * np.log10(np.mean(np.abs(yb) ** 2, axis=1) / np.mean(np.abs(yt) ** 2, axis=1))


_PTS = bands.band_points(BANDS, N_BAND)


def band_leak(gap) -> np.ndarray:
    """Diffuse leak area per metre (m^2/m), band means over BANDS."""
    return leak_area(gap, _PTS.ravel(), AIR, True).reshape(_PTS.shape).mean(axis=1)


def band_leak_one(gap, j: int) -> float:
    return float(np.mean(leak_area(gap, _PTS[j], AIR, True)))


def tau_flat(R_dB: float) -> float:
    return 10.0 ** (-R_dB / 10.0)


def door_R(tau_leaf, leak) -> np.ndarray:
    """Door R per band: -10 log10(tau_leaf + L A / S)."""
    return -10.0 * np.log10(np.asarray(tau_leaf) + GAP_LENGTH * np.asarray(leak) / AREA)


_LEAVES = {rw: leaf_for_Rw(rw, air=AIR) for rw in LEAF_RW}
_LEAF_TAU = {rw: bands.band_average(lambda f, lf=lf: lf.tau(f, AIR), BANDS, N_BAND) for rw, lf in _LEAVES.items()}


def ratings(rw: int, leak) -> dict:
    R = door_R(_LEAF_TAU[rw], leak)
    return {"Rw": rating_Rw(R, BANDS), "STC": rating_STC(R, BANDS)}


# ---------------------------------------------------------------- breach widths

def _target(R_leaf: float) -> float:
    """Leak area per metre at which the door loses DR dB against the sealed leaf."""
    return (10.0 ** (DR / 10.0) - 1.0) * tau_flat(R_leaf) * AREA / GAP_LENGTH


def breach_width(table: np.ndarray, gap_of_x, j: int, R_leaf: float) -> dict:
    """First clearance of X_GRID range at which the band leak reaches the target, refined by brentq.

    table: (len(X_GRID), len(BANDS)) band leaks. Returns width (m) or None, with a flag.
    """
    t = _target(R_leaf)
    col = table[:, j]
    above = np.nonzero(col >= t)[0]
    if above.size == 0:
        return {"width_m": None, "flag": f"no breach below {X_GRID[-1] * 1e3:g} mm", "lower_bound_m": X_GRID[-1]}
    i = int(above[0])
    if i == 0:
        return {"width_m": None, "flag": f"breach below {X_GRID[0] * 1e3:g} mm", "upper_bound_m": X_GRID[0]}
    g = lambda lx: np.log(band_leak_one(gap_of_x(np.exp(lx)), j) / t)
    lx = optimize.brentq(g, np.log(X_GRID[i - 1]), np.log(X_GRID[i]), xtol=1e-4)
    x = float(np.exp(lx))
    # local exponent p = d ln A / d ln x (used to move the width by a level-3 correction)
    h = 0.01
    p = (np.log(band_leak_one(gap_of_x(x * np.exp(h)), j)) - np.log(band_leak_one(gap_of_x(x * np.exp(-h)), j))) / (2 * h)
    return {"width_m": x, "flag": None, "exponent_p": float(p)}


def width_value(b: dict) -> tuple[float, bool]:
    """(value, exact): a width, or its bound when there is no breach in the search range."""
    if b["width_m"] is not None:
        return b["width_m"], True
    return b.get("lower_bound_m", b.get("upper_bound_m")), False


# ---------------------------------------------------------------- the search

def families():
    return [dict(land=l, area=v, position=p, continuous=c)
            for l, v, p, c in product(LANDS, AREAS, POSITIONS, CONTINUOUS)]


def level1_tables():
    """Band leak tables on X_GRID: bare land for each l, and each pocket family."""
    t0 = time.perf_counter()
    bare = {l: np.array([band_leak(bare_gap(x, l)) for x in X_GRID]) for l in LANDS}
    fam = {}
    for n, fm in enumerate(families()):
        fam[family_key(**fm)] = np.array([band_leak(pocket_gap(x, **fm)) for x in X_GRID])
        if (n + 1) % 15 == 0:
            print(f"  leak tables: {n + 1} of {len(families())} families ({time.perf_counter() - t0:.0f} s)", flush=True)
    return bare, fam


def harm_table(bare_tab, pocket_tab, R_leaf):
    """harm (dB) at each clearance of X_GRID: max over bands of R_bare - R_pocket, and the band of the maximum."""
    tl = tau_flat(R_leaf)
    d = door_R(tl, bare_tab) - door_R(tl, pocket_tab)
    return d.max(axis=1), BANDS[np.argmax(d, axis=1)], d


def family_record(fm, bare_tab, tab, bare_breach):
    key = family_key(**fm)
    gap_of_x = lambda x: pocket_gap(x, **fm)
    rec = {"key": key, "land_m": fm["land"], "area_m2": fm["area"], "pocket_b_m": pocket_width(fm["area"]),
           "pocket_h_m": POCKET_DEPTH, "position": fm["position"], "continuous": fm["continuous"],
           "wall_depth_m": fm["land"] + pocket_width(fm["area"]), "harm": {}, "breach": {}, "ratio": {}}
    in_range = np.array(X_GRID) <= X_HARM_MAX * (1 + 1e-9)
    for R_leaf in LEAF_FLAT_DB:
        hmax, hband, _ = harm_table(bare_tab, tab, R_leaf)
        worst = int(np.argmax(np.where(in_range, hmax, -np.inf)))
        free_up_to = None
        for i, x in enumerate(X_GRID):
            if not in_range[i]:
                break
            if hmax[i] > HARM_DB:
                break
            free_up_to = x
        rec["harm"][f"{R_leaf:g}"] = {
            "at_study_x": {f"{x * 1e3:g}": {"harm_dB": float(hmax[X_GRID.index(x)]), "band_hz": float(hband[X_GRID.index(x)])}
                           for x in X_STUDY},
            "max_dB_up_to_0p3mm": float(hmax[worst]), "max_at_x_m": X_GRID[worst], "max_band_hz": float(hband[worst]),
            "free_of_harm": bool(hmax[worst] <= HARM_DB), "free_of_harm_up_to_x_m": free_up_to}
        rec["breach"][f"{R_leaf:g}"], rec["ratio"][f"{R_leaf:g}"] = {}, {}
        for band in T8["bands_hz"]:
            j = int(np.nonzero(BANDS == band)[0][0])
            b = breach_width(tab, gap_of_x, j, R_leaf)
            rec["breach"][f"{R_leaf:g}"][f"{band:g}"] = b
            vp, ep = width_value(b)
            vb, eb = width_value(bare_breach[f"{R_leaf:g}"][j])
            rec["ratio"][f"{R_leaf:g}"][f"{band:g}"] = {"ratio": vp / vb, "exact": bool(ep and eb),
                                                       "note": None if (ep and eb) else "bound (no breach in the search range)"}
    r40 = rec["ratio"][f"{T8['leaf_dB']:g}"]
    rec["min_ratio_T8"] = float(min(r40[f"{b:g}"]["ratio"] for b in T8["bands_hz"]))
    return rec


def all_band_breach(table, gap_of_x):
    return {f"{R:g}": [breach_width(table, gap_of_x, j, R) for j in range(len(BANDS))] for R in LEAF_FLAT_DB}


# ---------------------------------------------------------------- per-design records

def design_record(x, fm, bare_tab_row, tab_row):
    gap = pocket_gap(x, **fm)
    ref = bare_gap(x, fm["land"])
    land, area, pos, cont = fm["land"], fm["area"], fm["position"], fm["continuous"]
    fc = corner_frequency(x, land, area, pos)
    fc_s = corner_frequency(x, land, area, pos, S_OBLIQUE, cont)
    il_d = 10.0 * np.log10(bare_tab_row / tab_row)
    il_0 = band_il_angle(gap, ref, BANDS, 0.0)
    il_6 = band_il_angle(gap, ref, BANDS, S_OBLIQUE)
    a0 = bd.audio_band_share(gap, s=0.0, air=AIR, n=AUDIO_N)
    a6 = bd.audio_band_share(gap, s=S_OBLIQUE, air=AIR, n=AUDIO_N)
    rec = {"x_m": x, **{k: fm[k] for k in ("land", "area", "position", "continuous")},
           "family": family_key(**fm), "r_Pa_s_m2": bd.flow_resistance(gap, AIR),
           "f_c_hz": fc, "f_c_hz_s0p6": fc_s, "f_c_isothermal_hz": corner_frequency(x, land, area, pos, adiabatic=False),
           "x_over_delta_v_at_f_c": float(x / AIR.delta_v(fc)),
           "B_dB_m": bd.budget_db_m(gap, air=AIR),
           "audio_share_s0": {k: a0[k] for k in ("B", "integral", "below", "in_band", "above", "share_in_band", "B_adiabatic")},
           "audio_share_s0p6": {k: a6[k] for k in ("B", "integral", "below", "in_band", "above", "share_in_band", "B_adiabatic")},
           "il_diffuse_dB": il_d, "il_normal_dB": il_0, "il_s0p6_dB": il_6,
           "worst_band_diffuse": {"il_dB": float(il_d.min()), "band_hz": float(BANDS[np.argmin(il_d)])},
           "best_band_diffuse": {"il_dB": float(il_d.max()), "band_hz": float(BANDS[np.argmax(il_d)])},
           "door": {}}
    for R in LEAF_FLAT_DB:
        tl = tau_flat(R)
        dR = door_R(tl, bare_tab_row) - door_R(tl, tab_row)
        rec["door"][f"flat_{R:g}"] = {"harm_dB": float(dR.max()), "harm_band_hz": float(BANDS[np.argmax(dR)]),
                                      "gain_dB": float(-dR.min()), "gain_band_hz": float(BANDS[np.argmin(dR)])}
    for rw in LEAF_RW:
        b, p = ratings(rw, bare_tab_row), ratings(rw, tab_row)
        rec["door"][f"Rw{rw}"] = {"Rw_bare": b["Rw"], "Rw_pocket": p["Rw"], "dRw": p["Rw"] - b["Rw"],
                                  "STC_bare": b["STC"], "STC_pocket": p["STC"], "dSTC": p["STC"] - b["STC"]}
    return rec


def t7_test(design_recs):
    """One-pole law against the normal-incidence band IL (cells), bands 20 Hz to 20 kHz."""
    rows = []
    for d in design_recs:
        if d["continuous"]:
            continue
        x, fc = d["x_m"], d["f_c_hz"]
        if x > T7["max_x_over_delta_v"] * float(AIR.delta_v(fc)):
            continue
        centres = bands.centres(20.0, 20000.0)
        use = (centres >= fc) & (centres <= T7["span"] * fc)
        if not use.any():
            continue
        fcb = ALL_BANDS[use]
        gap = pocket_gap(x, d["land"], d["area"], d["position"], False)
        il = band_il_angle(gap, bare_gap(x, d["land"]), fcb, 0.0)
        law = one_pole_band(fcb, fc)
        err = il - law
        k = int(np.argmax(np.abs(err)))
        rows.append({"x_m": x, "family": d["family"], "f_c_hz": fc, "x_over_delta_v_at_f_c": float(x / AIR.delta_v(fc)),
                     "x_over_delta_v_at_4f_c": float(x / AIR.delta_v(T7["span"] * fc)),
                     "bands_hz": fcb, "il_dB": il, "law_dB": law,
                     "max_abs_error_dB": float(abs(err[k])), "at_band_hz": float(fcb[k])})
    worst = max(rows, key=lambda r: r["max_abs_error_dB"]) if rows else None
    n_fail = sum(r["max_abs_error_dB"] > T7["tolerance_dB"] for r in rows)
    # labelled breakdown (not the test): largest error against x / delta_v at f_c
    edges = (0.0, 0.5, 1.0, 1.5, 2.0)
    by_ratio = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in rows if lo < r["x_over_delta_v_at_f_c"] <= hi]
        by_ratio.append({"x_over_delta_v_from": lo, "to": hi, "n": len(sel),
                         "max_abs_error_dB": max((r["max_abs_error_dB"] for r in sel), default=None),
                         "n_above_tolerance": sum(r["max_abs_error_dB"] > T7["tolerance_dB"] for r in sel)})
    return {"criterion": "normal-incidence band IL within 1.5 dB of the one-pole law in every band with centre in "
                         "[f_c, 4 f_c], for every cell design with x <= 2 delta_v(f_c); f_c with C_ad (row D6)",
            "n_designs": len(rows), "n_fail": int(n_fail), "pass": bool(rows) and n_fail == 0,
            "max_abs_error_dB": None if worst is None else worst["max_abs_error_dB"],
            "worst": None if worst is None else {k: worst[k] for k in ("x_m", "family", "f_c_hz", "x_over_delta_v_at_f_c",
                                                                       "at_band_hz", "max_abs_error_dB")},
            "breakdown_by_x_over_delta_v_at_f_c": by_ratio,
            "rows": rows}


# ---------------------------------------------------------------- level 3

def level3_requests(selected: dict) -> dict:
    """Runs that the level-3 job (`python -m studies.groove level3`) makes for this study."""
    fm = {k: selected[k] for k in ("land", "area", "position", "continuous")}
    f18 = dict(land=F18_FAMILY["land_m"], area=F18_FAMILY["area_m2"], position=F18_FAMILY["position"], continuous=False)
    fams = [fm] + ([f18] if f18 != fm else [])
    sweeps, refs = [], {}
    bare_id = lambda x, land: f"bare l={land * 1e3:g}mm x={x * 1e3:g}mm"
    for f in fams:
        for x in L3_X:
            sweeps.append({"id": f"pocket {family_key(**f)} x={x * 1e3:g}mm", "gap": spec(level3_gap(x, **f)),
                           "ref": bare_id(x, f["land"]), "angles": [0.0, S_OBLIQUE], "level1_gap": spec(pocket_gap(x, **f)),
                           "level1_ref": spec(bare_gap(x, f["land"])), "x_m": x, "family": family_key(**f)})
            refs[bare_id(x, f["land"])] = {"id": bare_id(x, f["land"]), "gap": spec(bare_gap(x, f["land"])), "ref": None,
                                           "angles": [0.0, S_OBLIQUE], "x_m": x}
    sweeps += list(refs.values())
    # the other layout (continuous or cells) of the selected middle design at the oblique angle (claim C10c at level 3)
    x = L3_X[1]
    other = dict(fm, continuous=not fm["continuous"])
    sweeps.append({"id": f"pocket {family_key(**other)} x={x * 1e3:g}mm", "gap": spec(level3_gap(x, **other)),
                   "ref": bare_id(x, fm["land"]), "angles": [S_OBLIQUE], "level1_gap": spec(pocket_gap(x, **other)),
                   "level1_ref": spec(bare_gap(x, fm["land"])), "x_m": x, "family": family_key(**other)})
    diffuse = []
    for band in T8["bands_hz"]:
        # no level-1 breach of the pocket in the search range: test the pocket at the threshold clearance instead
        wb, wp = (selected["breach_T8"][k][f"{band:g}"] for k in ("bare", "pocket"))
        if wp["width_m"] is None and wb["width_m"] is not None:
            x = T8_THRESHOLD_MARGIN * T8["min_ratio"] * wb["width_m"]
            diffuse.append({"id": f"T8 pocket threshold {band:g}Hz", "gap": spec(level3_gap(x, **fm)),
                            "level1_gap": spec(pocket_gap(x, **fm)), "x_m": x, "band_hz": band, "gl_points": L3_GL})
    for kind in ("bare", "pocket"):
        for band in T8["bands_hz"]:
            w = selected["breach_T8"][kind][f"{band:g}"]
            if w["width_m"] is None:
                continue
            x = w["width_m"]
            g = bare_gap(x, fm["land"]) if kind == "bare" else level3_gap(x, **fm)
            g1 = bare_gap(x, fm["land"]) if kind == "bare" else pocket_gap(x, **fm)
            diffuse.append({"id": f"T8 {kind} {band:g}Hz", "gap": spec(g), "level1_gap": spec(g1), "x_m": x,
                            "band_hz": band, "gl_points": L3_GL})
    return {"family": family_key(**fm), "sweeps": sweeps, "diffuse": diffuse}


def gl_points(band: float):
    """(frequencies, weights) of a band mean: Gauss-Legendre in log f; the weights sum to 1."""
    c = float(bands.centres(band, band)[0])
    u, w = np.polynomial.legendre.leggauss(L3_GL)
    return c * 10.0 ** (0.05 * u), 0.5 * w


def read_level3():
    """Level-3 block of results/groove.json, or None."""
    path = RESULTS / "groove.json"
    if not path.exists():
        return None
    with open(path) as fh:
        l3 = json.load(fh)["data"].get("level3")
    return l3 if l3 and l3.get("complete") else None


def t8_level3(selected, requests, l3):
    """Breach-width ratio at level 3 for the selected pocket, by the local-exponent correction."""
    if l3 is None:
        return {"status": "pending: run python -m studies.groove level3", "pass": None}
    by_id = {d["id"]: d for d in l3.get("diffuse", [])}
    out, ok = {}, True
    for band in T8["bands_hz"]:
        row = {}
        for kind in ("bare", "pocket"):
            item = by_id.get(f"T8 {kind} {band:g}Hz")
            w1 = selected["breach_T8"][kind][f"{band:g}"]
            if item is None or w1["width_m"] is None:
                row[kind] = {"width_level1_m": w1["width_m"], "width_level3_m": None,
                             "note": "no level-3 item (no breach in the search range at level 1)"}
                continue
            if item["gap"] != [r for r in requests["diffuse"] if r["id"] == item["id"]][0]["gap"]:
                row[kind] = {"note": "stale level-3 item (geometry changed); rerun the level-3 job"}
                ok = False
                continue
            ratio = item["leak_level3_m2_per_m"] / item["leak_level1_m2_per_m"]
            p = w1["exponent_p"]
            row[kind] = {"width_level1_m": w1["width_m"], "exponent_p": p, "leak_ratio_level3_to_level1": ratio,
                         "width_level3_m": w1["width_m"] * ratio ** (-1.0 / p)}
        thr = by_id.get(f"T8 pocket threshold {band:g}Hz")
        if all(row.get(k, {}).get("width_level3_m") for k in ("bare", "pocket")):
            row["ratio_level3"] = row["pocket"]["width_level3_m"] / row["bare"]["width_level3_m"]
            row["ratio_level1"] = row["pocket"]["width_level1_m"] / row["bare"]["width_level1_m"]
            row["pass"] = bool(row["ratio_level3"] >= T8["min_ratio"])
        elif thr is not None and row.get("bare", {}).get("width_level3_m"):
            # The pocket has no level-1 breach below the search limit. If its level-3 band leak at the threshold
            # clearance x_thr stays below the target, its level-3 breach width is above x_thr (first crossing), so
            # ratio_level3 >= x_thr / (level-3 bare width). The 25-point band leak is the level-1 value times the
            # level-3 to level-1 ratio of the 5-point Gauss-Legendre band means.
            j = int(np.nonzero(BANDS == band)[0][0])
            x_thr = thr["x_m"]
            a1 = band_leak_one(pocket_gap(x_thr, **{k: selected[k] for k in ("land", "area", "position", "continuous")}), j)
            a3 = a1 * thr["leak_level3_m2_per_m"] / thr["leak_level1_m2_per_m"]
            below = a3 <= _target(T8["leaf_dB"])
            bound = x_thr / row["bare"]["width_level3_m"]
            row["pocket"] = {"width_level1_m": None, "threshold_x_m": x_thr, "leak_level3_over_target": a3 / _target(T8["leaf_dB"]),
                             "note": "no level-1 breach below the search limit; level-3 leak at the threshold clearance"}
            row["ratio_level3_lower_bound"] = bound if below else None
            row["pass"] = bool(below and bound >= T8["min_ratio"]) if below else None
            if not below:
                row["note"] = "level-3 leak at the threshold clearance is above the target: inconclusive"
        else:
            vb = selected["breach_T8"]["bare"][f"{band:g}"]
            vp = selected["breach_T8"]["pocket"][f"{band:g}"]
            row["pass"] = None
            row["note"] = ("pocket has no breach below the search limit at level 1; level 3 not run for it"
                           if vp["width_m"] is None and vb["width_m"] is not None else row.get("note"))
        out[f"{band:g}"] = row
        ok = ok and row["pass"] is not False
    passes = [out[f"{b:g}"]["pass"] for b in T8["bands_hz"]]
    return {"status": "done", "design": selected["key"], "selection": selected["why"], "bands": out,
            "pass": (all(p is True for p in passes) if all(p is not None for p in passes) else
                     (False if any(p is False for p in passes) else None))}


def level3_sweeps(requests, l3):
    """Level-3 band IL of the pocket sweeps next to level 1 (bands 100 to 5000 Hz with level-3 points)."""
    if l3 is None:
        return None
    sw = {s["id"]: s for s in l3.get("sweeps", [])}
    out = []
    for r in requests["sweeps"]:
        if r["ref"] is None or r["id"] not in sw or r["ref"] not in sw:
            continue
        g, ref = sw[r["id"]], sw[r["ref"]]
        f = np.asarray(g["f_hz"])
        rows = {}
        for s in r["angles"]:
            ks = f"{s:g}"
            sg, sr = np.asarray(g["sigma"][ks]), np.asarray(ref["sigma"][ks])
            g1 = sigma_tl(build(r["level1_gap"]), f, s, AIR, True)
            r1 = sigma_tl(build(r["level1_ref"]), f, s, AIR, True)
            lo, hi = BANDS * 10 ** -0.05, BANDS * 10 ** 0.05
            band = []
            for b, a, c in zip(BANDS, lo, hi):
                m = (f >= a) & (f < c)
                if m.sum() == 0:
                    continue
                band.append({"band_hz": float(b), "n_points": int(m.sum()),
                             "il_level3_dB": float(10 * np.log10(sr[m].mean() / sg[m].mean())),
                             "il_level1_dB": float(10 * np.log10(r1[m].mean() / g1[m].mean()))})
            rows[ks] = band
        out.append({"id": r["id"], "family": r["family"], "x_m": r["x_m"], "bands": rows})
    return out


# ---------------------------------------------------------------- figures

def figure_F18(fam_sel):
    """IL against frequency for the F18 family (and the selected family): normal, diffuse continuous, diffuse cells, one-pole law."""
    f = np.exp(np.linspace(np.log(20.0), np.log(20000.0), 160))
    f18 = dict(land=F18_FAMILY["land_m"], area=F18_FAMILY["area_m2"], position=F18_FAMILY["position"])
    out = []
    for name, fm in (("F18 family (pocket 4 x 10 mm, land 24 mm, mid depth)", f18), ("selected family", fam_sel)):
        for x in F18_X:
            land, area, pos = fm["land"], fm["area"], fm["position"]
            ref = bare_gap(x, land)
            cells, cont = pocket_gap(x, land, area, pos, False), pocket_gap(x, land, area, pos, True)
            a_ref = leak_area(ref, f, AIR, True)
            out.append({"curve": name, "x_m": x, "land_m": land, "area_m2": area, "position": pos,
                        "f_c_hz": corner_frequency(x, land, area, pos),
                        "x_over_delta_v_at_f_c": float(x / AIR.delta_v(corner_frequency(x, land, area, pos))),
                        "f_hz": f, "il_normal_dB": bd.insertion_loss(cells, ref, f, 0.0, AIR),
                        "il_diffuse_cells_dB": 10 * np.log10(a_ref / leak_area(cells, f, AIR, True)),
                        "il_diffuse_continuous_dB": 10 * np.log10(a_ref / leak_area(cont, f, AIR, True)),
                        "one_pole_dB": 10 * np.log10(1 + (f / corner_frequency(x, land, area, pos)) ** 2)})
    return out


def figure_F19(bare_breach, sel_breach, f18_breach, sel_key):
    def rows(b):
        return {R: [{"band_hz": float(BANDS[j]), "width_m": v["width_m"], "flag": v["flag"]} for j, v in enumerate(b[R])]
                for R in b}
    return {"bands_hz": BANDS, "without_pocket": rows(bare_breach), "selected_pocket": rows(sel_breach),
            "selected_family": sel_key, "F18_family_pocket": rows(f18_breach),
            "note": "1 dB breach width of the reference door (flat leaf R in every band), diffuse field, level 1"}


def retrofit_rows(fm):
    """A pocket cut into an existing land of depth l: diffuse band IL against the bare land of depth l."""
    out = []
    for x in X_STUDY:
        g = retrofit_gap(x, fm["land"], fm["area"], fm["position"], fm["continuous"])
        if g is None:
            out.append({"x_m": x, "fits": False})
            continue
        ref = bare_gap(x, fm["land"])
        il = 10 * np.log10(band_leak(ref) / band_leak(g))
        out.append({"x_m": x, "fits": True, "il_diffuse_dB": il, "worst_band_dB": float(il.min()),
                    "worst_band_hz": float(BANDS[np.argmin(il)]),
                    "low_frequency_limit_dB": float(20 * np.log10((fm["land"] - pocket_width(fm["area"])) / fm["land"]))})
    return out


# ---------------------------------------------------------------- run

def run():
    t0 = time.perf_counter()
    bare_tab, fam_tab = level1_tables()
    print(f"  tables done ({time.perf_counter() - t0:.0f} s)", flush=True)
    bare_breach = {l: all_band_breach(bare_tab[l], lambda x, l=l: bare_gap(x, l)) for l in LANDS}
    print(f"  bare breach widths done ({time.perf_counter() - t0:.0f} s)", flush=True)

    fams = [family_record(fm, bare_tab[fm["land"]], fam_tab[family_key(**fm)], bare_breach[fm["land"]]) for fm in families()]
    print(f"  family records done ({time.perf_counter() - t0:.0f} s)", flush=True)
    designs = []
    for fm in families():
        tab = fam_tab[family_key(**fm)]
        for x in X_STUDY:
            i = X_GRID.index(x)
            designs.append(design_record(x, fm, bare_tab[fm["land"]][i], tab[i]))
    print(f"  design records done ({time.perf_counter() - t0:.0f} s)", flush=True)

    # best pocket under the rule
    leaf = f"{T8['leaf_dB']:g}"
    free = [f for f in fams if f["harm"][leaf]["free_of_harm"]]
    best = max(free, key=lambda f: f["min_ratio_T8"]) if free else None
    per_x = []
    for x in X_STUDY:
        up_to = [f for f in fams if (f["harm"][leaf]["free_of_harm_up_to_x_m"] or 0.0) >= x * (1 - 1e-9)]
        at = [f for f in fams if f["harm"][leaf]["at_study_x"][f"{x * 1e3:g}"]["harm_dB"] <= HARM_DB]
        b_up = max(up_to, key=lambda f: f["min_ratio_T8"]) if up_to else None
        b_at = max(at, key=lambda f: f["min_ratio_T8"]) if at else None
        per_land = {}
        for l in LANDS:
            c = [f for f in up_to if f["land_m"] == l]
            b = max(c, key=lambda f: f["min_ratio_T8"]) if c else None
            per_land[f"{l * 1e3:g}"] = None if b is None else {"family": b["key"], "min_ratio": b["min_ratio_T8"],
                                                               "ratio": b["ratio"][leaf], "wall_depth_m": b["wall_depth_m"]}
        per_x.append({"x_m": x, "n_free_up_to_x": len(up_to), "n_free_at_x": len(at), "best_free_up_to_x_per_land": per_land,
                      "best_free_up_to_x": None if b_up is None else {"family": b_up["key"], "min_ratio": b_up["min_ratio_T8"],
                                                                      "ratio": b_up["ratio"][leaf]},
                      "best_free_at_x_only": None if b_at is None else {"family": b_at["key"], "min_ratio": b_at["min_ratio_T8"],
                                                                        "ratio": b_at["ratio"][leaf]},
                      "verdict": (("a pocket free of harm up to this clearance has ratio >= 1.5" if b_up and b_up["min_ratio_T8"] >= T8["min_ratio"]
                                   else "no pocket is free of harm at this clearance with ratio >= 1.5")
                                  if b_up else "no pocket is free of harm at this clearance")})
    # the family for level 3 and the figures: the T8 best, else the best free of harm up to the largest clearance
    if best is not None:
        sel, why = best, "best pocket free of harm up to 0.3 mm (40 dB leaf)"
    else:
        cand = [p for p in per_x if p["best_free_up_to_x"]]
        if cand:
            key = cand[-1]["best_free_up_to_x"]["family"]
            sel, why = next(f for f in fams if f["key"] == key), f"best pocket free of harm up to {cand[-1]['x_m'] * 1e3:g} mm"
        else:
            sel = next(f for f in fams if f["land_m"] == F18_FAMILY["land_m"] and f["area_m2"] == F18_FAMILY["area_m2"]
                       and f["position"] == F18_FAMILY["position"] and not f["continuous"])
            why = "no pocket is free of harm; the F18 family is used"
    sel_fm = dict(land=sel["land_m"], area=sel["area_m2"], position=sel["position"], continuous=sel["continuous"])
    sel_breach = all_band_breach(fam_tab[sel["key"]], lambda x: pocket_gap(x, **sel_fm))
    f18_fm = dict(land=F18_FAMILY["land_m"], area=F18_FAMILY["area_m2"], position=F18_FAMILY["position"], continuous=False)
    f18_breach = all_band_breach(fam_tab[family_key(**f18_fm)], lambda x: pocket_gap(x, **f18_fm))
    j = {b: int(np.nonzero(BANDS == b)[0][0]) for b in T8["bands_hz"]}
    selected = {**sel_fm, "key": sel["key"], "why": why,
                "breach_T8": {"bare": {f"{b:g}": bare_breach[sel_fm["land"]][leaf][j[b]] for b in T8["bands_hz"]},
                              "pocket": {f"{b:g}": sel_breach[leaf][j[b]] for b in T8["bands_hz"]}}}
    requests = level3_requests(selected)
    l3 = read_level3()
    t8_l1 = {"criterion": "best pocket free of harm (40 dB leaf, all clearances up to 0.3 mm): ratio of breach widths >= 1.5 "
                          "in the 2 and 4 kHz bands",
             "n_families": len(fams), "n_free_of_harm": len(free),
             "best": None if best is None else {"family": best["key"], "ratio": best["ratio"][leaf],
                                                "min_ratio": best["min_ratio_T8"], "harm": best["harm"][leaf]},
             "pass": False if best is None else bool(best["min_ratio_T8"] >= T8["min_ratio"]),
             "result": ("a pocket passes" if best is not None and best["min_ratio_T8"] >= T8["min_ratio"] else
                        "no pocket is free of harm at these clearances" if best is None else
                        "the best pocket free of harm gains less than the ratio 1.5")}
    t8_l3 = t8_level3(selected, requests, l3)
    tests = {"T7": t7_test(designs), "T8_level1": t8_l1, "T8_level3": t8_l3,
             "T8_per_clearance": per_x}
    tests["T8"] = {"pass": (t8_l1["pass"] and t8_l3["pass"]) if (t8_l1["pass"] is not None and t8_l3["pass"] is not None)
                   else (False if False in (t8_l1["pass"], t8_l3["pass"]) else None),
                   "result": t8_l1["result"]}
    print(f"  T7 pass = {tests['T7']['pass']} (max error {tests['T7']['max_abs_error_dB']}), "
          f"T8 level 1 = {t8_l1['pass']} ({t8_l1['result']}), T8 level 3 = {t8_l3['pass']}", flush=True)

    data = {
        "context": ("A slit coupled to a damped cavity is known practice (Ringger and Hartmann 1989; double seals with an "
                    "air space). The decibel budget explains it and sizes it: the gain needs a tight land (friction "
                    "regime), and B = (20/ln 10) pi^2 c0 r C xi (1 - xi)."),
        "conventions": {"land": "total length of the narrow parts; r = 12 mu l / x^3 is kept (row D1)",
                        "pocket": f"b = V / h along the wall depth, h = {POCKET_DEPTH * 1e3:g} mm into the frame",
                        "harm": "door R without the pocket minus door R with it, same clearance; max over bands 100-5000 Hz",
                        "free_of_harm": f"harm <= {HARM_DB:g} dB at every clearance of X_GRID up to {X_HARM_MAX * 1e3:g} mm"},
        "door": {"area_m2": AREA, "gap_length_m": GAP_LENGTH, "leaf_flat_dB": LEAF_FLAT_DB,
                 "leaf_mass_law_Rw": {str(k): v.surface_mass for k, v in _LEAVES.items()}},
        "bare_breach": {f"{l * 1e3:g}": bare_breach[l] for l in LANDS},
        "families": fams, "designs": designs,
        "selected": selected, "level3_requests": requests,
        "level3_sweeps": level3_sweeps(requests, l3),
        "retrofit": {"selected": retrofit_rows(sel_fm), "F18_family": retrofit_rows(f18_fm)},
        "tests": tests,
        "F18": figure_F18(sel_fm), "F19": figure_F19(bare_breach[sel_fm["land"]], sel_breach, f18_breach, sel["key"]),
        "headline": headline(tests, selected, designs, fams),
    }
    inputs = {"x_study_m": X_STUDY, "lands_m": LANDS, "areas_m2": AREAS, "pocket_depth_m": POCKET_DEPTH,
              "positions": POSITIONS, "continuous": CONTINUOUS, "bands_hz": BANDS, "points_per_band": N_BAND,
              "x_grid_m": X_GRID, "harm_rule_dB": HARM_DB, "breach_dB": DR, "s_oblique": S_OBLIQUE,
              "audio_share_points": AUDIO_N, "T7": T7, "T8": T8, "F18_family": F18_FAMILY, "level3_x_m": L3_X,
              "level3_gl_points": L3_GL, "level3_source": "results/groove.json, data.level3 (python -m studies.groove level3)"}
    path = write_result(NAME, data, inputs, AIR)
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


def headline(tests, selected, designs, fams):
    leaf = f"{T8['leaf_dB']:g}"
    sel = next(f for f in fams if f["key"] == selected["key"])
    d_sel = [d for d in designs if d["family"] == selected["key"]]
    return {"selected_family": selected["key"], "why": selected["why"],
            "ratio_2k_4k_leaf40": sel["ratio"][leaf], "harm_leaf40": sel["harm"][leaf],
            "per_clearance": [{"x_m": d["x_m"], "f_c_hz": d["f_c_hz"], "B_dB_m": d["B_dB_m"],
                               "B_in_band_share_s0": d["audio_share_s0"]["share_in_band"],
                               "worst_band_diffuse": d["worst_band_diffuse"], "door_Rw40": d["door"]["Rw40"]}
                              for d in d_sel],
            "T7_pass": tests["T7"]["pass"], "T8_level1_pass": tests["T8_level1"]["pass"],
            "T8_level3_pass": tests["T8_level3"]["pass"], "T8_result": tests["T8_level1"]["result"]}


if __name__ == "__main__":
    run()
