"""D8: grooves and combs in a door gap (claims C7a to C7c), and the level-3 runs of studies groove and pocket_seal.

Gap: 2 mm wide, 40 mm deep, mid-wall. Every groove is 22 mm deep (into the
wall). A comb is a row of equal grooves spaced along the gap depth (A4).
Prior art: a slit coupled to a damped cavity (Ringger and Hartmann 1989),
damped side resonators in slits (Field and Fricke; Jimenez et al. 2017), and
the moved passband (Jimenez 2017, Sumaya-Martinez 2026). Ours: a comb damped by
its own boundary layers, its price in the decibel budget, and the diffuse test.

Level 1 (this study)
  lossless groove   2 mm x 22 mm at d/2, model without loss.
  one lossy groove  width 0.15, 0.25, 0.5, 1, 2 mm at d/2, continuous and in cells.
  three combs       C8 (8 x 0.3 mm), C16 (16 x 0.15 mm, the round-1 comb),
                    C40 (40 x 0.1 mm); pitch = 2 x width; at d/2; continuous and in cells.
  second mode       two combs of 8 x 0.15 mm at d/4 and 3d/4 against C16 at d/2.
  map (F13)         width 0.1 to 0.3 mm, 4 to 40 grooves, at d/2.
  Every treatment carries its full-axis integral of IL d(lambda) and its band
  table (`gap_acoustics.budget.il_integral`, normal incidence).
  Door: the reference door of study `breach` (2 mm at the sides and the top,
  5 mm at the floor), with the comb in the 2 mm gaps; also with the floor gap sealed.

Level 3 (`python -m studies.groove level3`, a resumable job of about one hour)
  150 log-spaced frequencies from 50 Hz to 20 kHz, s = 0 and 0.6: the bare gap,
  C16, C16 in cells (s = 0.6 only), and the pocket designs that
  results/pocket_seal.json requests (`level3_requests`). The lossless groove and
  the lossless bare gap on 25 points per band from 1 to 8 kHz. The diffuse
  band leaks that pocket_seal requests for test T8. Checks of the exterior
  method and the mesh. Exterior: the exact half-plane operator on the mouths
  (the comb mesh with a PML needs more than 2 GB). Each (geometry, frequency)
  is one line of results/groove.partial.jsonl; a stopped job continues. At
  the end the job writes results/groove.json, removes the partial file, and
  reruns pocket_seal and door_outcome.

Tests (fixed before the runs)
  C7a  lossless groove: net gain over 1 to 8 kHz at most 2 dB. Net gain =
       10 log10(sum over the bands 1 to 8 kHz of the band-mean transmission of the
       bare gap / the same for the gap with the groove) (pink noise). Level 1
       diffuse, and level 3 (lossless) at s = 0 and 0.6. The mean of the band
       IL in dB is stored next to it.
  C7b  C16, level 1, diffuse: at least 10 dB in the two bands whose centres lie
       above f_1 of the bare gap (normal incidence), and at most 4 dB of loss in
       every band from 100 Hz up to f_1.
  T9   C16 at level 3: falsified if the band gain is below 6 dB in either of
       those two bands, at s = 0 or at s = 0.6 (band mean of sigma over the
       level-3 points in the band).
  C7c  continuous against cells: falsified if the continuous comb beats the
       comb in cells by more than 3 dB in any band. Level 1 diffuse (three
       combs, bands 50 Hz to 10 kHz) and level 3 (C16, s = 0.6, bands with
       level-3 points).
  T6   the budget check of study budget: integral of IL d(lambda) from 50 Hz to 20 kHz at
       level 3 against level 1 on the same 150 frequencies, C16 and the three
       pockets, s = 0 and 0.6: within 0.1 dB m or 10 % of the level-1 gain area,
       whichever is larger. IL at level 3 is 10 log10(sigma3(ref) / sigma3(gap)),
       the quantity of budget.insertion_loss(level="slns"). The pocket reference
       has the same r (the pocket mouth adds depth; row D1). For C16 the level-3
       grooves remove the gap wall over 2.4 mm, which lowers r by at most 6 %;
       the level-1 size of that effect is stored.

Run:  python -m studies groove            (level 1 plus any stored level-3 runs)
      python -m studies.groove level3     (the level-3 job)
Writes results/groove.json (figures F12, F13, F14).
"""
from __future__ import annotations

import gc
import json
import resource
import sys
import time

import numpy as np
from scipy import integrate

from gap_acoustics import Air, Branch, Door, SlitGap, bands, door_R, leaf_for_Rw, leak_area, rating_Rw, rating_STC
from gap_acoustics import budget as bd
from gap_acoustics.incidence import sigma_tl
from gap_acoustics.partition import RW_BANDS, STC_BANDS
from studies import RESULTS, to_jsonable, write_result
from studies.breach import AREA, REFERENCE_CLEARANCE

NAME = "groove"
AIR = Air()
GAP_W, GAP_D = 2e-3, 40e-3
GROOVE_DEPTH = 22e-3
S_OBLIQUE = 0.6
N_BAND = 25
BANDS = bands.nominal(50.0, 10000.0)
DOOR_BANDS = bands.nominal(100.0, 5000.0)
IL_GRID = {"f_min": 1e-2, "f_max": 3e7, "n": 400001}      # the grid of tests T1 and T2 of study budget
C7A_BANDS = bands.nominal(1000.0, 8000.0)
C7A_MAX_DB = 2.0
C7B = {"min_gain_dB": 10.0, "max_loss_dB": 4.0, "from_hz": 100.0}
T9_MIN_DB = 6.0
C7C_MAX_DB = 3.0
T6 = {"abs_dB_m": 0.1, "rel_gain": 0.1}
ONE_GROOVE_WIDTHS = (0.15e-3, 0.25e-3, 0.5e-3, 1e-3, 2e-3)
MAP_WIDTHS = (0.1e-3, 0.15e-3, 0.2e-3, 0.3e-3)
MAP_COUNTS = (4, 8, 16, 32, 40)
LEAF_RW = (20, 30, 40)

F3 = tuple(float(v) for v in np.geomspace(50.0, 20000.0, 150))     # level-3 frequencies
L3_LOSSLESS_F = tuple(float(v) for v in bands.band_points(C7A_BANDS, N_BAND).ravel())
L3_OPTIONS = {"method": "operator"}
S3_MAX = 0.97                     # level-3 angle integral up to this s; level 1 gives the rest
RTOL3 = 1e-3


def bare() -> SlitGap:
    return SlitGap.straight(GAP_W, GAP_D)


def comb_branch(width, count, continuous=True, position=0.5) -> Branch:
    return Branch(width, GROOVE_DEPTH, count=count, position=position, continuous=continuous, pitch=2.0 * width)


def with_branches(*brs) -> SlitGap:
    return SlitGap.straight(GAP_W, GAP_D, branches=tuple(brs))


COMBS = {"C8": (0.3e-3, 8), "C16": (0.15e-3, 16), "C40": (0.1e-3, 40)}
LOSSLESS_GROOVE = Branch(2e-3, GROOVE_DEPTH, count=1, position=0.5, continuous=True)


def comb(name, continuous=True) -> SlitGap:
    w, n = COMBS[name]
    return with_branches(comb_branch(w, n, continuous))


# ---------------------------------------------------------------- level-1 helpers

def first_resonance() -> float:
    """f_1 of the bare gap at normal incidence: the peak of sigma between 3 and 5 kHz."""
    f = np.linspace(3000.0, 5000.0, 4001)
    s = sigma_tl(bare(), f, 0.0, AIR, True)
    i = int(np.argmax(s))
    g = np.linspace(f[i - 1], f[i + 1], 2001)
    return float(g[np.argmax(sigma_tl(bare(), g, 0.0, AIR, True))])


def band_mean_leak(gap, fc, lossy=True) -> np.ndarray:
    pts = bands.band_points(fc, N_BAND)
    return leak_area(gap, pts.ravel(), AIR, lossy).reshape(pts.shape).mean(axis=1)


def band_mean_sigma(gap, fc, s, lossy=True) -> np.ndarray:
    pts = bands.band_points(fc, N_BAND)
    return sigma_tl(gap, pts.ravel(), s, AIR, lossy).reshape(pts.shape).mean(axis=1)


def band_il(gap, ref, fc, s=None, lossy=True) -> np.ndarray:
    """Band IL (dB): diffuse (s None) or at one angle; band means of the transmission."""
    if s is None:
        return 10.0 * np.log10(band_mean_leak(ref, fc, lossy) / band_mean_leak(gap, fc, lossy))
    return 10.0 * np.log10(band_mean_sigma(ref, fc, s, lossy) / band_mean_sigma(gap, fc, s, lossy))


def net_gain(t_ref, t_gap) -> dict:
    """Net gain over a set of bands: pink-noise sum, and the mean of the band IL in dB."""
    t_ref, t_gap = np.asarray(t_ref), np.asarray(t_gap)
    return {"pink_dB": float(10 * np.log10(t_ref.sum() / t_gap.sum())),
            "mean_band_dB": float(np.mean(10 * np.log10(t_ref / t_gap)))}


def budget_table(gap, lossy=True, s=0.0) -> dict:
    """Full-axis integral of IL d(lambda) with gain and loss areas, and the band table (normal incidence)."""
    fc = bands.centres(50.0, 20000.0)
    edges = sorted(set(np.round(np.concatenate([fc * 10 ** -0.05, fc * 10 ** 0.05]), 9)))
    res = bd.il_integral(gap, None, s, lossy, AIR, edges=edges, **IL_GRID)
    il = band_il(gap, bd._bare(gap), bands.nominal(50.0, 20000.0), s, lossy)
    parts = res.parts                                    # below, band 1 ... band n, above
    table = [{"band_hz": float(b), "il_dB": float(i), "integral_dB_m": float(p["total"])}
             for b, i, p in zip(bands.nominal(50.0, 20000.0), il, parts[1:-1])]
    return {"total_dB_m": res.total, "gain_dB_m": res.gain, "loss_dB_m": res.loss, "B_dB_m": res.budget,
            "below_50Hz_band_dB_m": parts[0]["total"], "above_20kHz_band_dB_m": parts[-1]["total"],
            "lossy": lossy, "s": s, "band_table": table}


def treatment(gap, lossy=True) -> dict:
    """Band IL (normal, s = 0.6, diffuse) over BANDS and the budget table."""
    ref = bd._bare(gap)
    return {"il_normal_dB": band_il(gap, ref, BANDS, 0.0, lossy), "il_s0p6_dB": band_il(gap, ref, BANDS, S_OBLIQUE, lossy),
            "il_diffuse_dB": band_il(gap, ref, BANDS, None, lossy), "budget": budget_table(gap, lossy)}


# ---------------------------------------------------------------- level-1 parts

def lossless_groove(f1):
    g = with_branches(LOSSLESS_GROOVE)
    out = {"groove": {"width_m": 2e-3, "depth_m": GROOVE_DEPTH, "position": 0.5, "continuous": True},
           "lossless": treatment(g, False), "real_air": treatment(g, True)}
    r_bare = -10 * np.log10(band_mean_leak(bare(), BANDS, False) / GAP_W)
    r_g = -10 * np.log10(band_mean_leak(g, BANDS, False) / GAP_W)
    r_bare_l = -10 * np.log10(band_mean_leak(bare(), BANDS, True) / GAP_W)
    r_g_l = -10 * np.log10(band_mean_leak(g, BANDS, True) / GAP_W)
    worst = lambda r: {"R_slit_dB": float(r.min()), "band_hz": float(BANDS[np.argmin(r)])}
    out["R_slit"] = {"bands_hz": BANDS, "bare_lossless": r_bare, "groove_lossless": r_g,
                     "bare_real_air": r_bare_l, "groove_real_air": r_g_l,
                     "worst_band": {"bare_lossless": worst(r_bare), "groove_lossless": worst(r_g),
                                    "bare_real_air": worst(r_bare_l), "groove_real_air": worst(r_g_l)}}
    c7a = {"diffuse": net_gain(band_mean_leak(bare(), C7A_BANDS, False), band_mean_leak(g, C7A_BANDS, False))}
    for s in (0.0, S_OBLIQUE):
        c7a[f"s={s:g}"] = net_gain(band_mean_sigma(bare(), C7A_BANDS, s, False), band_mean_sigma(g, C7A_BANDS, s, False))
    out["C7a_level1"] = {**c7a, "pass": bool(all(v["pink_dB"] <= C7A_MAX_DB for v in c7a.values()))}
    return out


def one_grooves():
    rows = []
    for w in ONE_GROOVE_WIDTHS:
        for cont in (True, False):
            g = with_branches(Branch(w, GROOVE_DEPTH, count=1, position=0.5, continuous=cont))
            t = treatment(g, True)
            rows.append({"width_m": w, "continuous": cont, **t,
                         "worst_band_diffuse": {"il_dB": float(t["il_diffuse_dB"].min()),
                                                "band_hz": float(BANDS[np.argmin(t["il_diffuse_dB"])])},
                         "best_band_diffuse": {"il_dB": float(t["il_diffuse_dB"].max()),
                                               "band_hz": float(BANDS[np.argmax(t["il_diffuse_dB"])])}})
    return rows


def c7b_check(il_diffuse, f1):
    centres = bands.centres(50.0, 10000.0)
    above = [i for i, c in enumerate(centres) if c > f1][:2]
    below = [i for i, c in enumerate(centres) if c < f1 and BANDS[i] >= C7B["from_hz"]]
    gains = {f"{BANDS[i]:g}": float(il_diffuse[i]) for i in above}
    worst_loss = float(-min(il_diffuse[i] for i in below))
    return {"bands_above_f1_hz": [float(BANDS[i]) for i in above], "gain_dB": gains,
            "worst_loss_below_f1_dB": worst_loss, "worst_loss_band_hz": float(BANDS[below[int(np.argmin([il_diffuse[i] for i in below]))]]),
            "pass": bool(all(v >= C7B["min_gain_dB"] for v in gains.values()) and worst_loss <= C7B["max_loss_dB"])}


def combs(f1):
    out = {}
    for name, (w, n) in COMBS.items():
        cont, cells = treatment(comb(name, True), True), treatment(comb(name, False), True)
        diff = cont["il_diffuse_dB"] - cells["il_diffuse_dB"]
        k = int(np.argmax(diff))
        out[name] = {"width_m": w, "count": n, "pitch_m": 2 * w, "depth_m": GROOVE_DEPTH, "position": 0.5,
                     "open_length_m": n * w, "extent_m": (n - 1) * 2 * w + w,
                     "continuous": cont, "cells": cells,
                     "C7b_level1_continuous": c7b_check(cont["il_diffuse_dB"], f1),
                     "C7b_level1_cells": c7b_check(cells["il_diffuse_dB"], f1),
                     "C7c_level1": {"max_continuous_minus_cells_dB": float(diff[k]), "band_hz": float(BANDS[k]),
                                    "pass": bool(diff[k] <= C7C_MAX_DB)}}
    return out


def second_mode():
    half = lambda pos: Branch(0.15e-3, GROOVE_DEPTH, count=8, position=pos, continuous=True, pitch=0.3e-3)
    g2 = with_branches(half(0.25), half(0.75))
    g1 = comb("C16")
    f2 = 2.0 * first_resonance()
    return {"f2_estimate_hz": f2, "quarter_points": treatment(g2, True), "mid_point_C16": treatment(g1, True),
            "note": "two combs of 8 x 0.15 mm at d/4 and 3d/4 (pressure maxima of the second gap mode) against C16 at d/2"}


def comb_map(f1):
    centres = bands.centres(50.0, 10000.0)
    above = [i for i, c in enumerate(centres) if c > f1][:2]
    below = [i for i, c in enumerate(centres) if c < f1 and BANDS[i] >= C7B["from_hz"]]
    ref_leak = band_mean_leak(bare(), BANDS)
    rows = []
    for w in MAP_WIDTHS:
        for n in MAP_COUNTS:
            if (n - 1) * 2 * w + w > GAP_D:
                continue
            g = with_branches(comb_branch(w, n))
            il = 10 * np.log10(ref_leak / band_mean_leak(g, BANDS))
            rows.append({"width_m": w, "count": n, "gain_dB": {f"{BANDS[i]:g}": float(il[i]) for i in above},
                         "worst_loss_below_f1_dB": float(-min(il[i] for i in below)), "B_dB_m": bd.budget_db_m(g, air=AIR)})
    return {"bands_above_f1_hz": [float(BANDS[i]) for i in above], "rows": rows,
            "note": "level 1, diffuse field, continuous combs at d/2, pitch = 2 x width"}


# ---------------------------------------------------------------- door

def door_case(jamb_gap, Rw, floor=True):
    leaf = leaf_for_Rw(Rw, air=AIR)
    gaps = []
    for w, length, mount in REFERENCE_CLEARANCE:
        if mount == "edge":
            if floor:
                gaps.append((SlitGap.straight(w, GAP_D, mount="edge"), length))
        else:
            gaps.append((jamb_gap if jamb_gap is not None else SlitGap.straight(w, GAP_D), length))
    R = door_R(Door(AREA, tuple(gaps), leaf), DOOR_BANDS, air=AIR)
    return {"R_dB": R, "Rw": rating_Rw(R, DOOR_BANDS), "STC": rating_STC(R, DOOR_BANDS)}


def door_table():
    """Reference door: gaps as in study breach; the jamb and head gaps with and without each comb."""
    for w, _, mount in REFERENCE_CLEARANCE:
        if mount == "mid" and abs(w - GAP_W) > 1e-12:
            raise ValueError("the comb study assumes 2 mm jamb gaps, as in the reference door")
    out = {}
    cases = {"bare": None}
    for name in COMBS:
        cases[f"{name} continuous"] = comb(name, True)
        cases[f"{name} cells"] = comb(name, False)
    for floor in (True, False):
        tag = "floor gap open" if floor else "floor sealed"
        out[tag] = {}
        for rw in LEAF_RW:
            base = door_case(None, rw, floor)
            out[tag][f"Rw{rw}"] = {}
            for name, g in cases.items():
                d = base if g is None else door_case(g, rw, floor)
                out[tag][f"Rw{rw}"][name] = {"Rw": d["Rw"], "STC": d["STC"], "dRw": d["Rw"] - base["Rw"],
                                             "dSTC": d["STC"] - base["STC"], "R_dB": d["R_dB"],
                                             "worst_band_change_dB": float(np.min(d["R_dB"] - base["R_dB"]))}
    # best comb: largest dSTC with the floor sealed (R_w 40 leaf), then dR_w, then the smaller worst-band loss
    rank = out["floor sealed"]["Rw40"]
    best = max((k for k in rank if k != "bare"),
               key=lambda k: (rank[k]["dSTC"], rank[k]["dRw"], rank[k]["worst_band_change_dB"]))
    return {"bands_hz": DOOR_BANDS, "cases": out, "best_comb": best,
            "rule": "best comb: largest dSTC of the door with the floor sealed and an R_w 40 leaf, then dR_w, "
                    "then the smaller worst-band loss"}


# ---------------------------------------------------------------- level 3: the job

def _pocket_requests():
    path = RESULTS / "pocket_seal.json"
    if not path.exists():
        raise FileNotFoundError("results/pocket_seal.json is missing: run python -m studies pocket_seal first")
    with open(path) as fh:
        return json.load(fh)["data"]["level3_requests"]


def level3_plan():
    """Geometries and items of the level-3 job."""
    from studies.pocket_seal import build, spec
    req = _pocket_requests()
    sweeps = [{"id": "bare 2mm", "gap": spec(bare()), "ref": None, "angles": [0.0, S_OBLIQUE]},
              {"id": "C16", "gap": spec(comb("C16", True)), "ref": "bare 2mm", "angles": [0.0, S_OBLIQUE],
               "level1_gap": spec(comb("C16", True)), "level1_ref": spec(bare())},
              {"id": "C16 cells", "gap": spec(comb("C16", False)), "ref": "bare 2mm", "angles": [S_OBLIQUE],
               "level1_gap": spec(comb("C16", False)), "level1_ref": spec(bare())}]
    sweeps += [dict(r, group="pocket") for r in req["sweeps"]]
    lossless = [{"id": "bare 2mm lossless", "gap": spec(bare()), "angles": [0.0, S_OBLIQUE]},
                {"id": "groove 2x22 lossless", "gap": spec(with_branches(LOSSLESS_GROOVE)), "angles": [0.0, S_OBLIQUE]}]
    diffuse = req["diffuse"]
    items = []
    for sw in sweeps:
        items += [("sweep", sw["id"], f) for f in F3]
    for sw in lossless:
        items += [("lossless", sw["id"], f) for f in L3_LOSSLESS_F]
    from studies.pocket_seal import gl_points
    for d in diffuse:
        items += [("diffuse", d["id"], float(f)) for f in gl_points(d["band_hz"])[0]]
    items += [("check", "exterior", 0.0), ("check", "mesh", 0.0)]
    return {"sweeps": sweeps, "lossless": lossless, "diffuse": diffuse, "items": items, "build": build}


def _key(kind, gid, f):
    return f"{kind}|{gid}|{f:.9g}"


def _peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def sweep_item(gap, f, angles, lossy):
    from gap_acoustics.fem import slns
    t0 = time.perf_counter()
    m = slns.model(gap, f, AIR, lossy, 0.0, **L3_OPTIONS)
    out = {"f_hz": f, "ndofs": int(m.N)}
    for s in angles:
        sol = m.solve(float(s))
        out[f"{s:g}"] = {"sigma": sol.sigma, "balance": sol.balance}
    out["seconds"] = time.perf_counter() - t0
    out["peak_mb"] = _peak_mb()
    del m
    gc.collect()
    return out


def diffuse_item(gap, gap1, f):
    """Diffuse leak per metre at level 3: adaptive integral over s in [0, S3_MAX], level-1 tail."""
    from gap_acoustics.fem import slns
    t0 = time.perf_counter()
    m = slns.model(gap, f, AIR, True, 0.0, **L3_OPTIONS)
    samples = []

    def sig(s):
        sol = m.solve(float(s))
        samples.append((float(s), sol.sigma, sol.balance))
        return sol.sigma

    val, err, info = integrate.quad_vec(sig, 0.0, S3_MAX, epsrel=RTOL3, quadrature="gk15", full_output=True, limit=200)
    tail = integrate.quad(lambda s: float(sigma_tl(gap1, f, s, AIR, True)), S3_MAX, 1.0, epsrel=1e-8, limit=200)[0]
    out = {"f_hz": f, "leak_level3_m2_per_m": 2.0 * (float(val) + tail), "level1_tail": 2.0 * tail,
           "leak_level1_m2_per_m": float(leak_area(gap1, f, AIR, True)), "error_estimate": 2.0 * float(err),
           "n_solves": int(info.neval), "converged": bool(info.success),
           "max_abs_balance": max(abs(b) for _, _, b in samples), "ndofs": int(m.N),
           "seconds": time.perf_counter() - t0, "peak_mb": _peak_mb()}
    del m
    gc.collect()
    return out


def check_item(which, plan):
    """Exterior: PML against the operator. Mesh: refine 1.5 (pocket, bare gap) and 0.75 (C16)."""
    from gap_acoustics.fem import slns
    from studies.pocket_seal import build
    rows = []
    pocket = next(s for s in plan["sweeps"] if s.get("group") == "pocket" and s["ref"] is not None)
    cases = [("bare 2mm", bare()), (pocket["id"], build(pocket["gap"]))]
    if which == "exterior":
        for name, g in cases:
            for f in (500.0, 4000.0, 15000.0):
                a = slns.model(g, f, AIR, True, 0.0, method="operator")
                b = slns.model(g, f, AIR, True, 0.0, method="pml")
                for s in (0.0, S_OBLIQUE):
                    sa, sb = a.solve(s).sigma, b.solve(s).sigma
                    rows.append({"case": name, "f_hz": f, "s": s, "sigma_operator": sa, "sigma_pml": sb,
                                 "difference_dB": float(10 * np.log10(sa / sb))})
                del a, b
                gc.collect()
    else:
        mesh_cases = [(cases[0][0], cases[0][1], 1.5), (cases[1][0], cases[1][1], 1.5), ("C16", comb("C16"), 0.75)]
        for name, g, refine in mesh_cases:
            for f in (1000.0, 4000.0):
                a = slns.model(g, f, AIR, True, 0.0, **L3_OPTIONS)
                b = slns.model(g, f, AIR, True, 0.0, refine=refine, **L3_OPTIONS)
                for s in (0.0, S_OBLIQUE):
                    sa, sb = a.solve(s).sigma, b.solve(s).sigma
                    rows.append({"case": name, "f_hz": f, "s": s, "refine": refine, "ndofs": [int(a.N), int(b.N)],
                                 "sigma_default": sa, "sigma_refined": sb, "difference_dB": float(10 * np.log10(sa / sb))})
                del a, b
                gc.collect()
    return {"rows": rows, "max_abs_difference_dB": max(abs(r["difference_dB"]) for r in rows), "peak_mb": _peak_mb()}


def _partial():
    path = RESULTS / f"{NAME}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                k, v = json.loads(line)
                done[k] = v
            except ValueError:
                pass
        path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    return path, done


def level3_job():
    """Run every missing level-3 item, then write the results.

    The plan is read again after each pass, so items that pocket_seal adds while
    the job runs are also done before the results are written.
    """
    t0 = time.perf_counter()
    while True:
        plan = level3_plan()
        build = plan["build"]
        geo = {s["id"]: s for s in plan["sweeps"] + plan["lossless"]}
        dif = {d["id"]: d for d in plan["diffuse"]}
        path, done = _partial()
        todo = plan["items"]
        missing = [it for it in todo if _key(*it) not in done]
        print(f"level 3: {len(todo) - len(missing)} of {len(todo)} items done", flush=True)
        if not missing:
            break
        with open(path, "a") as fh:
            for n, (kind, gid, f) in enumerate(missing):
                key = _key(kind, gid, f)
                if kind == "sweep":
                    val = sweep_item(build(geo[gid]["gap"]), f, geo[gid]["angles"], True)
                elif kind == "lossless":
                    val = sweep_item(build(geo[gid]["gap"]), f, geo[gid]["angles"], False)
                elif kind == "diffuse":
                    val = diffuse_item(build(dif[gid]["gap"]), build(dif[gid]["level1_gap"]), f)
                else:
                    val = check_item(gid, plan)
                val = to_jsonable(val)
                done[key] = val
                fh.write(json.dumps([key, val]) + "\n")
                fh.flush()
                if n % 10 == 0 or kind in ("diffuse", "check"):
                    print(f"  [{n + 1}/{len(missing)}] {kind} {gid} f={f:.0f}: {val.get('seconds', 0):.1f} s, "
                          f"peak {val.get('peak_mb', 0):.0f} MB, elapsed {time.perf_counter() - t0:.0f} s", flush=True)
    run()
    from studies import door_outcome, pocket_seal
    pocket_seal.run()
    door_outcome.run()


def assemble_level3(plan, done) -> dict:
    """Level-3 block for groove.json from the finished items."""
    sweeps = []
    for sw in plan["sweeps"]:
        rows = [done[_key("sweep", sw["id"], f)] for f in F3]
        sweeps.append({k: sw[k] for k in sw if k != "group"} | {
            "group": sw.get("group", "groove"), "f_hz": list(F3),
            "sigma": {f"{s:g}": [r[f"{s:g}"]["sigma"] for r in rows] for s in sw["angles"]},
            "max_abs_balance": max(abs(r[f"{s:g}"]["balance"]) for r in rows for s in sw["angles"]),
            "ndofs": max(r["ndofs"] for r in rows), "seconds": sum(r["seconds"] for r in rows),
            "peak_mb": max(r["peak_mb"] for r in rows)})
    lossless = []
    for sw in plan["lossless"]:
        rows = [done[_key("lossless", sw["id"], f)] for f in L3_LOSSLESS_F]
        lossless.append({**sw, "f_hz": list(L3_LOSSLESS_F),
                         "sigma": {f"{s:g}": [r[f"{s:g}"]["sigma"] for r in rows] for s in sw["angles"]},
                         "max_abs_balance": max(abs(r[f"{s:g}"]["balance"]) for r in rows for s in sw["angles"])})
    from studies.pocket_seal import gl_points
    diffuse = []
    for d in plan["diffuse"]:
        fs, ws = gl_points(d["band_hz"])
        rows = [done[_key("diffuse", d["id"], float(f))] for f in fs]
        diffuse.append({**d, "leak_level3_m2_per_m": float(sum(w * r["leak_level3_m2_per_m"] for w, r in zip(ws, rows))),
                        "leak_level1_m2_per_m": float(sum(w * r["leak_level1_m2_per_m"] for w, r in zip(ws, rows))),
                        "items": rows, "all_converged": all(r["converged"] for r in rows),
                        "max_relative_error_estimate": max(r["error_estimate"] / r["leak_level3_m2_per_m"] for r in rows)})
    checks = {w: done[_key("check", w, 0.0)] for w in ("exterior", "mesh")}
    return {"complete": True, "frequencies_hz": list(F3), "options": L3_OPTIONS, "sweeps": sweeps,
            "lossless": lossless, "diffuse": diffuse, "checks": checks,
            "peak_mb": max([s["peak_mb"] for s in sweeps] + [r["peak_mb"] for d in diffuse for r in d["items"]]),
            "solver_seconds": sum(s["seconds"] for s in sweeps)}


def load_level3():
    """(level-3 block, partial path to remove after the save or None)."""
    path = RESULTS / f"{NAME}.partial.jsonl"
    if path.exists():
        try:
            plan = level3_plan()
        except FileNotFoundError:
            plan = None
        _, done = _partial()
        if plan is not None and all(_key(*it) in done for it in plan["items"]):
            return assemble_level3(plan, done), path
        return {"complete": False, "status": f"running or stopped: {len(done)} of "
                                             f"{len(plan['items']) if plan else '?'} items"}, None
    old = RESULTS / f"{NAME}.json"
    if old.exists():
        with open(old) as fh:
            l3 = json.load(fh)["data"].get("level3")
        if l3 and l3.get("complete"):
            return l3, None
    return {"complete": False, "status": "pending: run python -m studies.groove level3"}, None


# ---------------------------------------------------------------- level-3 tests

def _band_means(f, sig, fc):
    f = np.asarray(f)
    out = []
    for b in fc:
        c = float(bands.centres(b, b)[0])
        m = (f >= c * 10 ** -0.05) & (f < c * 10 ** 0.05)
        out.append(float(np.mean(np.asarray(sig)[m])) if m.any() else np.nan)
    return np.array(out)


def level3_tests(l3, f1):
    from studies.pocket_seal import build
    if not l3.get("complete"):
        return {"status": l3.get("status"), "T6": {"pass": None}, "T9": {"pass": None}, "C7a": {"pass": None},
                "C7c": {"pass": None}, "C7b": {"pass": None}}
    sw = {s["id"]: s for s in l3["sweeps"]}
    f = np.asarray(l3["frequencies_hz"])
    fine = np.exp(np.linspace(np.log(f[0]), np.log(f[-1]), 20001))
    # T6
    t6 = []
    for s in l3["sweeps"]:
        if s["ref"] is None or len(s["angles"]) < 2:      # the reference gaps and the one-angle variants
            continue
        ref = sw[s["ref"]]
        g1, r1 = build(s["level1_gap"]), build(s["level1_ref"])
        for a in s["angles"]:
            ka = f"{a:g}"
            il3 = 10 * np.log10(np.asarray(ref["sigma"][ka]) / np.asarray(s["sigma"][ka]))
            il1 = bd.insertion_loss(g1, r1, f, a, AIR)
            il1_fine = bd.insertion_loss(g1, r1, fine, a, AIR)
            i3, i1 = bd.wavelength_integral(f, il3, AIR), bd.wavelength_integral(f, il1, AIR)
            gain = bd.wavelength_integral(f, np.clip(il1, 0, None), AIR)
            tol = max(T6["abs_dB_m"], T6["rel_gain"] * gain)
            t6.append({"design": s["id"], "s": a, "integral_level3_dB_m": i3, "integral_level1_dB_m": i1,
                       "difference_dB_m": i3 - i1, "level1_gain_area_dB_m": gain, "tolerance_dB_m": tol,
                       "level1_fine_grid_dB_m": bd.wavelength_integral(fine, il1_fine, AIR),
                       "level3_gain_dB_m": bd.wavelength_integral(f, np.clip(il3, 0, None), AIR),
                       "level3_loss_dB_m": bd.wavelength_integral(f, np.clip(il3, None, 0), AIR),
                       "B_full_axis_dB_m": bd.budget_db_m(g1, air=AIR) if g1.branches else None,
                       "max_abs_il_difference_dB": float(np.max(np.abs(il3 - il1))),
                       # info, not the test: a constant IL offset at the lowest frequency is a change of r
                       # (friction regime: IL = 20 log10(r3 / r1)); long wavelengths weight it strongly
                       "info_il_difference_at_lowest_f_dB": float(il3[0] - il1[0]),
                       "info_r3_over_r1_estimate": float(10 ** ((il3[0] - il1[0]) / 20)),
                       "info_difference_below_200Hz_dB_m": bd.wavelength_integral(f[f <= 200.0], (il3 - il1)[f <= 200.0], AIR),
                       "pass": bool(abs(i3 - i1) <= tol)})
    # the r cut of C16 at level 3 (upper bound): bare gap shortened by the open groove length, level 1, 50 Hz
    w, n = COMBS["C16"]
    r_cut = {"r_ratio_bound": (GAP_D - n * w) / GAP_D,
             "il_at_50Hz_dB": [float(bd.insertion_loss(SlitGap.straight(GAP_W, GAP_D - n * w), bare(), 50.0, a, AIR))
                               for a in (0.0, S_OBLIQUE)]}
    # T9 and C7b at level 3
    c16, b2, c16c = sw["C16"], sw["bare 2mm"], sw["C16 cells"]
    centres = bands.centres(50.0, 20000.0)
    above = [i for i, c in enumerate(centres) if c > f1][:2]
    nom = bands.nominal(50.0, 20000.0)
    below = [i for i, c in enumerate(centres) if c < f1 and nom[i] >= C7B["from_hz"]]
    t9, c7b = {}, {}
    for a in (0.0, S_OBLIQUE):
        ka = f"{a:g}"
        il = 10 * np.log10(_band_means(f, b2["sigma"][ka], nom) / _band_means(f, c16["sigma"][ka], nom))
        il1 = 10 * np.log10(_band_means(f, sigma_tl(bare(), f, a, AIR, True), nom)
                            / _band_means(f, sigma_tl(comb("C16"), f, a, AIR, True), nom))
        t9[ka] = {"gain_level3_dB": {f"{nom[i]:g}": float(il[i]) for i in above},
                  "gain_level1_same_points_dB": {f"{nom[i]:g}": float(il1[i]) for i in above},
                  "info_mean_of_the_two_bands_level3_dB": float(np.mean([il[i] for i in above])),
                  "info_largest_band_gain_level3": {"band_hz": float(nom[int(np.nanargmax(il))]), "gain_dB": float(np.nanmax(il))},
                  "info_band_il_level3_dB": {f"{nom[i]:g}": float(il[i]) for i in range(len(nom)) if np.isfinite(il[i])},
                  "info_band_il_level1_same_points_dB": {f"{nom[i]:g}": float(il1[i]) for i in range(len(nom)) if np.isfinite(il1[i])},
                  "points_per_band": {f"{nom[i]:g}": int(np.sum((f >= centres[i] * 10 ** -0.05) & (f < centres[i] * 10 ** 0.05)))
                                      for i in above}}
        valid = [i for i in below if np.isfinite(il[i])]
        c7b[ka] = {"worst_loss_below_f1_dB": float(-min(il[i] for i in valid)),
                   "band_hz": float(nom[valid[int(np.argmin([il[i] for i in valid]))]])}
    t9_pass = all(v >= T9_MIN_DB for r in t9.values() for v in r["gain_level3_dB"].values())
    c7b_pass = t9_pass and all(r["worst_loss_below_f1_dB"] <= C7B["max_loss_dB"] for r in c7b.values()) and \
        all(v >= C7B["min_gain_dB"] for r in t9.values() for v in r["gain_level3_dB"].values())
    # C7c at level 3
    ka = f"{S_OBLIQUE:g}"
    il_c = 10 * np.log10(_band_means(f, b2["sigma"][ka], nom) / _band_means(f, c16["sigma"][ka], nom))
    il_s = 10 * np.log10(_band_means(f, b2["sigma"][ka], nom) / _band_means(f, c16c["sigma"][ka], nom))
    diff = il_c - il_s
    k = int(np.nanargmax(diff))
    c7c = {"s": S_OBLIQUE, "bands_hz": nom, "il_continuous_dB": il_c, "il_cells_dB": il_s,
           "max_continuous_minus_cells_dB": float(diff[k]), "band_hz": float(nom[k]),
           "pass": bool(np.nanmax(diff) <= C7C_MAX_DB)}
    # C7a at level 3 (lossless)
    ll = {s["id"]: s for s in l3["lossless"]}
    c7a = {}
    for a in (0.0, S_OBLIQUE):
        ka = f"{a:g}"
        sb = np.asarray(ll["bare 2mm lossless"]["sigma"][ka]).reshape(len(C7A_BANDS), N_BAND).mean(axis=1)
        sg = np.asarray(ll["groove 2x22 lossless"]["sigma"][ka]).reshape(len(C7A_BANDS), N_BAND).mean(axis=1)
        sb1 = band_mean_sigma(bare(), C7A_BANDS, a, False)
        sg1 = band_mean_sigma(with_branches(LOSSLESS_GROOVE), C7A_BANDS, a, False)
        c7a[ka] = {"level3": net_gain(sb, sg), "level1": net_gain(sb1, sg1),
                   "band_il_level3_dB": 10 * np.log10(sb / sg), "band_il_level1_dB": 10 * np.log10(sb1 / sg1),
                   "bands_hz": C7A_BANDS}
    return {"status": "done",
            "T6": {"rows": t6, "pass": all(r["pass"] for r in t6), "C16_r_cut": r_cut,
                   "criterion": "level-3 integral within max(0.1 dB m, 10 % of the level-1 gain area) of level 1, 50 Hz to 20 kHz"},
            "T9": {"rows": t9, "pass": bool(t9_pass), "criterion": "C16 level-3 band gain >= 6 dB in both bands above f_1, s = 0 and 0.6"},
            "C7b": {"loss_below_f1": c7b, "pass": bool(c7b_pass),
                    "criterion": "level 3: >= 10 dB in both bands above f_1 and <= 4 dB loss below, s = 0 and 0.6"},
            "C7c": c7c,
            "C7a": {"rows": c7a, "pass": all(v["level3"]["pink_dB"] <= C7A_MAX_DB for v in c7a.values()),
                    "criterion": "lossless level 3: pink-noise net gain over 1 to 8 kHz <= 2 dB, s = 0 and 0.6"}}


# ---------------------------------------------------------------- figures

def figure_F12():
    f = np.exp(np.linspace(np.log(500.0), np.log(10000.0), 300))
    rs = lambda g, lossy: -10 * np.log10(leak_area(g, f, AIR, lossy) / GAP_W)
    return {"f_hz": f, "R_slit_bare_real_air_dB": rs(bare(), True), "R_slit_bare_lossless_dB": rs(bare(), False),
            "R_slit_groove_lossless_dB": rs(with_branches(LOSSLESS_GROOVE), False),
            "R_slit_C16_real_air_dB": rs(comb("C16"), True), "R_slit_C16_cells_real_air_dB": rs(comb("C16", False), True),
            "note": "diffuse field, level 1; R_slit = -10 log10(tau_d)"}


def figure_F14(cmb):
    return {"bands_hz": BANDS, **{name: {"continuous_dB": c["continuous"]["il_diffuse_dB"], "cells_dB": c["cells"]["il_diffuse_dB"]}
                                  for name, c in cmb.items()}, "note": "diffuse band IL, level 1"}


# ---------------------------------------------------------------- run

def run():
    t0 = time.perf_counter()
    f1 = first_resonance()
    lg = lossless_groove(f1)
    og = one_grooves()
    cmb = combs(f1)
    sm = second_mode()
    mp = comb_map(f1)
    door = door_table()
    print(f"  level 1 done ({time.perf_counter() - t0:.0f} s)", flush=True)
    l3, partial = load_level3()
    t3 = level3_tests(l3, f1)
    c16 = cmb["C16"]
    tests = {
        "C7a": {"level1": lg["C7a_level1"], "level3": t3["C7a"],
                "pass": None if t3["C7a"]["pass"] is None else bool(lg["C7a_level1"]["pass"] and t3["C7a"]["pass"])},
        "C7b": {"level1": c16["C7b_level1_continuous"], "level3": t3["C7b"],
                "pass": c16["C7b_level1_continuous"]["pass"] if t3["C7b"]["pass"] is None
                else bool(c16["C7b_level1_continuous"]["pass"] and t3["C7b"]["pass"])},
        "T9": t3["T9"],
        "C7c": {"level1": {k: v["C7c_level1"] for k, v in cmb.items()}, "level3": t3["C7c"],
                "pass": (all(v["C7c_level1"]["pass"] for v in cmb.values())
                         and (t3["C7c"]["pass"] is not False))},
        "T6": t3["T6"],
    }
    data = {"f1_bare_normal_hz": f1, "gap": {"width_m": GAP_W, "depth_m": GAP_D},
            "lossless_groove": lg, "one_groove": og, "combs": cmb, "second_mode": sm, "F13_map": mp,
            "door": door, "best_comb": {"name": door["best_comb"], **_comb_spec(door["best_comb"])},
            "level3": l3, "level3_tests": t3, "tests": tests,
            "F12": figure_F12(), "F14": figure_F14(cmb), "headline": headline(tests, cmb, lg, door)}
    inputs = {"bands_hz": BANDS, "points_per_band": N_BAND, "il_grid": IL_GRID, "one_groove_widths_m": ONE_GROOVE_WIDTHS,
              "combs": COMBS, "groove_depth_m": GROOVE_DEPTH, "map_widths_m": MAP_WIDTHS, "map_counts": MAP_COUNTS,
              "leaf_Rw": LEAF_RW, "C7a": {"bands_hz": C7A_BANDS, "max_dB": C7A_MAX_DB}, "C7b": C7B, "T9_min_dB": T9_MIN_DB,
              "C7c_max_dB": C7C_MAX_DB, "T6": T6, "level3_frequencies_hz": F3, "level3_options": L3_OPTIONS,
              "level3_s_max_diffuse": S3_MAX, "level3_rtol": RTOL3}
    path = write_result(NAME, data, inputs, AIR)
    if partial is not None:
        partial.unlink(missing_ok=True)
    for k, v in tests.items():
        print(f"  {k}: pass = {v.get('pass')}")
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


def _comb_spec(name):
    base, layout = name.split()
    w, n = COMBS[base]
    return {"width_m": w, "count": n, "pitch_m": 2 * w, "depth_m": GROOVE_DEPTH, "position": 0.5,
            "continuous": layout == "continuous"}


def headline(tests, cmb, lg, door):
    c16 = cmb["C16"]
    return {"C16_diffuse_gain_above_f1_dB": c16["C7b_level1_continuous"]["gain_dB"],
            "C16_worst_loss_below_f1_dB": c16["C7b_level1_continuous"]["worst_loss_below_f1_dB"],
            "C16_full_axis_dB_m": {k: c16["continuous"]["budget"][k] for k in ("total_dB_m", "gain_dB_m", "loss_dB_m", "B_dB_m")},
            "lossless_groove_worst_band": lg["R_slit"]["worst_band"],
            "lossless_groove_full_axis_dB_m": lg["lossless"]["budget"]["total_dB_m"],
            "best_comb": door["best_comb"],
            "door_best_comb": {tag: door["cases"][tag]["Rw40"][door["best_comb"]] | {"R_dB": None}
                               for tag in door["cases"]},
            "tests": {k: v.get("pass") for k, v in tests.items()}}


if __name__ == "__main__":
    if sys.argv[1:] == ["level3"]:
        level3_job()
    else:
        run()
