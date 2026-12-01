"""D6: a gap whose width changes along its length (claim C6d).

Three width profiles w(y) along a slit of length L = 1 m and depth d = 40 mm,
all with the same open area (mean width w_mean):

  wedge    w = w_mean [1 + b (2 y / L - 1)]        b = 1: from 0 to 2 w_mean
  sine     w = w_mean [1 + b cos(2 pi y / L)]
  contact  the leaf touches the frame over the fraction phi of the length at
           one end; the rest is a uniform gap of width w_mean / (1 - phi)

Non-uniformity: the coefficient of variation c_v = std(w) / w_mean.

Jensen rule of claim C6d. The local leak per metre grows as w^p, so the extra
leak of a profile is 10 log10 M_p with M_p = mean(w^p) / w_mean^p:
  below the first resonance (mass controlled)       p = 2
  above it, without loss                            p = 1 (no extra leak)
  above it, real air, with w_att << w << w_c (A2)   p = 3
The full wedge (b = 1) gives M_2 = 4/3 (+1.25 dB) and M_3 = 2 (+3.01 dB).

Two models of the same profile:
  local theory  A_leak = integral of A'(w(y)) dy, with A' the leak area per metre
                of an infinite slit (level 1);
  level 2       the finite slit of `modematch.finite_slit_leak_area` (modes along
                the slit, coupled by the width change and by the mouths).
Each model is compared with its own uniform slit of the same open area.

Test (claim C6d, fixed before the run): the level-2 wedge differs from the rule
by at most 0.5 dB, at +1.25 dB below the resonance, at +3.01 dB in the viscous
resonant regime inside w_att << w << w_c, and at 0 dB without loss.
A level-2 point counts only if a second run with 16 more modes along the slit
changes it by less than 0.05 dB (see `CONVERGENCE_DB`).

Writes results/uneven_gap.json (figure F9).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
from scipy import linalg

from gap_acoustics import Air, SlitGap, bands, laws, leak_area
from gap_acoustics import modematch as mm
from gap_acoustics.incidence import attenuation_width
from gap_acoustics.mm import finite
from studies import write_result

NAME = "uneven_gap"
AIR = Air()
DEPTH = 0.04
LENGTH = 1.0
POINTS_PER_BAND = 9
CRITERION_DB = 0.5
CONVERGENCE_DB = 0.05
EXTRA_MODES = 16
WEDGE_TEST_B = 0.99          # level 2 needs w > 0 everywhere; b = 0.99 leaves 1 % at the closed end
N_LOCAL = 400                # Gauss points of the local integral
W_FLOOR = 0.5e-6             # the local integral skips narrower parts: their leak per metre falls at least
                             # as w^6 (viscous flow), and the channel functions overflow below about 0.1 um

REGIMES = {
    "below_resonance": {"band_Hz": 1000.0, "w_mean": 1e-3, "lossy": True, "power": 2},
    "resonant_lossless": {"band_Hz": 5000.0, "w_mean": 1e-3, "lossy": False, "power": 1},
    "resonant_viscous": {"band_Hz": 5000.0, "w_mean": 0.3e-3, "lossy": True, "power": 3},
}
PROFILE_PARAMS = {
    "wedge": np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]),
    "sine": np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]),
    "contact": np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
}
SWEEP_WIDTHS = np.geomspace(20e-6, 3e-3, 15)
SWEEP_B = 0.9


# ---------------------------------------------------------------- profiles

def profile(kind: str, b: float, w_mean: float, L: float = LENGTH):
    """(w(y) callable or None, open length, width of the open part for 'contact')."""
    if kind == "wedge":
        return (lambda y: w_mean * (1.0 + b * (2.0 * y / L - 1.0))), L
    if kind == "sine":
        return (lambda y: w_mean * (1.0 + b * np.cos(2.0 * np.pi * y / L))), L
    if kind == "contact":
        return None, (1.0 - b) * L
    raise ValueError(kind)


def coefficient_of_variation(kind: str, b: float) -> float:
    if kind == "wedge":
        return b / np.sqrt(3.0)
    if kind == "sine":
        return b / np.sqrt(2.0)
    return float(np.sqrt(b / (1.0 - b)))


def moment(kind: str, b: float, p: int) -> float:
    """M_p = mean(w^p) / w_mean^p of the profile."""
    if kind == "contact":
        return (1.0 - b) ** (1 - p)
    x, g = np.polynomial.legendre.leggauss(64)
    t = 0.5 * (x + 1.0)
    w = 0.5 * g
    if kind == "wedge":
        u = 1.0 + b * (2.0 * t - 1.0)
    else:
        u = 1.0 + b * np.cos(2.0 * np.pi * t)
    return float(np.sum(w * u**p))


def jensen_dB(kind: str, b: float, power: int) -> float:
    return float(10.0 * np.log10(moment(kind, b, power)))


# ---------------------------------------------------------------- models

def local_leak(kind, b, w_mean, freqs, lossy):
    """Local theory: band mean of integral A'(w(y)) dy, m^2 (level 1 per metre)."""
    freqs = np.asarray(freqs, float)
    if kind == "contact":
        w = w_mean / (1.0 - b)
        return (1.0 - b) * LENGTH * float(np.mean(leak_area(SlitGap.straight(w, DEPTH), freqs, AIR, lossy)))
    fn, _ = profile(kind, b, w_mean)
    x, g = np.polynomial.legendre.leggauss(N_LOCAL)
    y = 0.5 * LENGTH * (x + 1.0)
    wy = fn(y)
    keep = wy > W_FLOOR
    tot = 0.0
    for wi, gi in zip(wy[keep], g[keep]):
        tot += 0.5 * LENGTH * gi * float(np.mean(leak_area(SlitGap.straight(float(wi), DEPTH), freqs, AIR, lossy)))
    return tot


def _finite(kind, b, w_mean, f, lossy, n_y):
    if kind == "contact":
        return mm.finite_slit_leak_area(w_mean / (1.0 - b), DEPTH, (1.0 - b) * LENGTH, f, AIR, lossy, n_y=n_y)
    fn, _ = profile(kind, b, w_mean)
    width = w_mean if b == 0.0 else fn
    return mm.finite_slit_leak_area(width, DEPTH, LENGTH, f, AIR, lossy, n_y=n_y)


def level2_leak(kind, b, w_mean, freqs, lossy):
    """(band mean of the level-2 leak area, largest change in dB with EXTRA_MODES more modes)."""
    vals, worst = [], 0.0
    for f in np.asarray(freqs, float):
        L_open = (1.0 - b) * LENGTH if kind == "contact" else LENGTH
        n0 = finite.n_modes_for(L_open, float(AIR.k(f)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", linalg.LinAlgWarning)
            a1 = _finite(kind, b, w_mean, f, lossy, n0)
            a2 = _finite(kind, b, w_mean, f, lossy, n0 + EXTRA_MODES)
        vals.append(a1)
        worst = max(worst, abs(10.0 * np.log10(a2 / a1)) if a1 > 0 and a2 > 0 else np.inf)
    return float(np.mean(vals)), float(worst)


def regime_borders(fc, w_mean, lossy):
    """w_att, w_c,1 (with X_1 of the mean width), 2.25 delta_v and X_1 at the band centre."""
    X1 = float(laws.X_n(w_mean, DEPTH, fc, 1, AIR, lossy))
    return {"w_att_m": float(attenuation_width(DEPTH, fc, AIR)),
            "w_c1_m": float(np.sqrt(AIR.delta_eff(fc) * DEPTH / 2.0) * X1),
            "friction_width_m": float(laws.friction_width(fc, AIR)), "X1": X1}


# ---------------------------------------------------------------- figure F9

def figure_F9():
    out = {}
    for rname, r in REGIMES.items():
        pts = bands.band_points([r["band_Hz"]], POINTS_PER_BAND)[0]
        lossy, w_mean, p = r["lossy"], r["w_mean"], r["power"]
        ref_loc = local_leak("wedge", 0.0, w_mean, pts, lossy)
        ref_l2, ref_conv = level2_leak("wedge", 0.0, w_mean, pts, lossy)
        reg = {"band_Hz": r["band_Hz"], "w_mean_m": w_mean, "lossy": lossy, "jensen_power": p,
               "borders": regime_borders(r["band_Hz"], w_mean, lossy), "profiles": {}}
        for kind, params in PROFILE_PARAMS.items():
            rows = {"param": params, "cv": [], "jensen_dB": [], "local_dB": [], "level2_dB": [],
                    "level2_convergence_dB": [], "level2_converged": []}
            for b in params:
                t0 = time.perf_counter()
                loc = local_leak(kind, float(b), w_mean, pts, lossy)
                l2, conv = level2_leak(kind, float(b), w_mean, pts, lossy)
                conv = max(conv, ref_conv)
                rows["cv"].append(coefficient_of_variation(kind, float(b)))
                rows["jensen_dB"].append(jensen_dB(kind, float(b), p))
                rows["local_dB"].append(10.0 * np.log10(loc / ref_loc))
                rows["level2_dB"].append(10.0 * np.log10(l2 / ref_l2))
                rows["level2_convergence_dB"].append(conv)
                rows["level2_converged"].append(bool(conv < CONVERGENCE_DB))
                print(f"  F9 {rname} {kind} {b:.2f}: local {rows['local_dB'][-1]:+.2f} dB, "
                      f"level 2 {rows['level2_dB'][-1]:+.2f} dB, Jensen {rows['jensen_dB'][-1]:+.2f} dB "
                      f"({time.perf_counter() - t0:.1f} s)")
            reg["profiles"][kind] = rows
        out[rname] = reg
    return out


def check_C6d(f9):
    """The rule for the wedge from 0 to 2 w_mean, against level 2 at b = WEDGE_TEST_B."""
    rule = {"below_resonance": 10 * np.log10(4.0 / 3.0), "resonant_lossless": 0.0,
            "resonant_viscous": 10 * np.log10(2.0)}
    rows = []
    for rname, reg in f9.items():
        w = reg["profiles"]["wedge"]
        i = int(np.nonzero(np.isclose(w["param"], WEDGE_TEST_B))[0][0])
        bd = reg["borders"]
        w_lo, w_hi = (1 - WEDGE_TEST_B) * reg["w_mean_m"], (1 + WEDGE_TEST_B) * reg["w_mean_m"]
        inside = None
        if rname == "resonant_viscous":
            inside = bool(bd["w_att_m"] < reg["w_mean_m"] < bd["w_c1_m"])
        diff = w["level2_dB"][i] - rule[rname]
        rows.append({
            "regime": rname, "rule_dB": float(rule[rname]), "level2_dB": w["level2_dB"][i],
            "local_dB_same_b": w["local_dB"][i], "jensen_dB_same_b": w["jensen_dB"][i],
            "diff_dB": float(diff), "converged": w["level2_converged"][i],
            "width_range_m": [w_lo, w_hi], "w_mean_inside_window": inside,
            "pass": bool(abs(diff) <= CRITERION_DB and w["level2_converged"][i]),
        })
    return {"statement": "wedge from 0 to 2 w: +1.25 dB below resonance, 0 dB lossless resonant, "
                         "+3 dB viscous resonant (only for w_att << w << w_c, row A2)",
            "criterion_dB": CRITERION_DB, "test_b": WEDGE_TEST_B, "rows": rows,
            "pass": bool(all(r["pass"] for r in rows))}


# ---------------------------------------------------------------- the window of the w^3 rule (A2)

def window_sweep():
    """Extra leak of the wedge against the mean width, in the bands 1 kHz and 5 kHz, real air."""
    out = {}
    for fc in (1000.0, 5000.0):
        pts = bands.band_points([fc], POINTS_PER_BAND)[0]
        rows = {"w_mean_m": SWEEP_WIDTHS, "local_full_wedge_dB": [], "local_dB": [], "level2_dB": [],
                "level2_converged": [], "b": SWEEP_B,
                "jensen_p2_dB": jensen_dB("wedge", SWEEP_B, 2), "jensen_p3_dB": jensen_dB("wedge", SWEEP_B, 3),
                "jensen_full_p2_dB": 10 * np.log10(4 / 3), "jensen_full_p3_dB": 10 * np.log10(2.0),
                "borders": []}
        for w in SWEEP_WIDTHS:
            w = float(w)
            ref = local_leak("wedge", 0.0, w, pts, True)
            rows["local_full_wedge_dB"].append(10 * np.log10(local_leak("wedge", 1.0, w, pts, True) / ref))
            rows["local_dB"].append(10 * np.log10(local_leak("wedge", SWEEP_B, w, pts, True) / ref))
            r2, c2 = level2_leak("wedge", 0.0, w, pts, True)
            a2, c1 = level2_leak("wedge", SWEEP_B, w, pts, True)
            rows["level2_dB"].append(10 * np.log10(a2 / r2) if a2 > 0 and r2 > 0 else None)
            rows["level2_converged"].append(bool(max(c1, c2) < CONVERGENCE_DB))
            rows["borders"].append(regime_borders(fc, w, True))
        out[f"{fc:g}"] = rows
        print(f"  window sweep {fc:g} Hz done")
    return out


def summarize_window(sweep):
    """Where the full-wedge rules hold (local theory within 0.5 dB of +1.25 and +3.01 dB)."""
    out = {}
    for key, rule in (("1000", 10 * np.log10(4 / 3)), ("5000", 10 * np.log10(2.0))):
        s = sweep[key]
        w = np.asarray(s["w_mean_m"])
        d = np.asarray(s["local_full_wedge_dB"])
        ok = np.abs(d - rule) <= CRITERION_DB
        bd = s["borders"]
        out[key] = {
            "rule_dB": float(rule), "widths_within_0.5dB_m": w[ok],
            "w_att_m": [b["w_att_m"] for b in bd], "w_c1_m": [b["w_c1_m"] for b in bd],
            "extra_dB_at_smallest_width": float(d[0]), "smallest_width_m": float(w[0]),
            "extra_dB_at_largest_width": float(d[-1]),
        }
    return out


def findings(c6d, f9, win):
    out = []
    for r in c6d["rows"]:
        out.append(f"Wedge 0 to 2w, {r['regime'].replace('_', ' ')}: level 2 gives {r['level2_dB']:+.2f} dB, "
                   f"the rule {r['rule_dB']:+.2f} dB ({'pass' if r['pass'] else 'FAIL'}, "
                   f"criterion {c6d['criterion_dB']} dB).")
    w5 = win["5000"]
    out.append(f"In the 5 kHz band the full wedge leaks {w5['extra_dB_at_smallest_width'] * 1:+.1f} dB more than a "
               f"uniform gap at a mean width of {w5['smallest_width_m'] * 1e6:.0f} um (below w_att), and "
               f"{w5['extra_dB_at_largest_width']:+.2f} dB at 3 mm (above w_c).")
    c = f9["resonant_viscous"]["profiles"]["contact"]
    out.append(f"Contact over {c['param'][-1] * 100:.0f} % of the length (c_v = {c['cv'][-1]:.2f}) in the viscous "
               f"resonant regime: {c['level2_dB'][-1]:+.2f} dB at level 2, Jensen {c['jensen_dB'][-1]:+.2f} dB.")
    return out


def run():
    t0 = time.perf_counter()
    f9 = figure_F9()
    c6d = check_C6d(f9)
    print(f"  C6d done ({time.perf_counter() - t0:.0f} s)")
    win = window_sweep()
    data = {"F9": f9, "C6d": c6d, "window_sweep": win, "window_summary": summarize_window(win),
            "falsification": {"C6d": c6d["pass"]}}
    data["findings"] = findings(c6d, f9, data["window_summary"])
    inputs = {"depth_m": DEPTH, "length_m": LENGTH, "points_per_band": POINTS_PER_BAND, "regimes": REGIMES,
              "profile_params": PROFILE_PARAMS, "criterion_dB": CRITERION_DB, "convergence_dB": CONVERGENCE_DB,
              "extra_modes": EXTRA_MODES, "wedge_test_b": WEDGE_TEST_B, "sweep_widths_m": SWEEP_WIDTHS,
              "sweep_b": SWEEP_B}
    path = write_result(NAME, data, inputs, AIR)
    for line in data["findings"]:
        print("  " + line)
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


if __name__ == "__main__":
    run()
