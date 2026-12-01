"""A gap at a rigid floor against the same gap in the middle of a wall.

Mirror rule (mount "edge"): the gap of width w at a floor is one half of a
mid-wall slit of width 2w. Its mouths radiate into a quarter-space, so the
radiation resistance per metre doubles (omega rho0 instead of omega rho0 / 2),
while the wall loss stays that of the true width w.

Two statements are checked:
1. Below the first resonance the floor gap transmits about 6 dB more than the
   mid-wall gap in a diffuse field (levels 1 and 2). The plan said 3 dB.
2. The critical width at a floor is w_c / sqrt(2). Reason: the radiation
   quality factor halves, Q_r = d / (4 w) instead of d / (2 w), and Q_v = w / delta_eff
   is unchanged, so Q_r = Q_v at w^2 = delta_eff d / 4. Test: the width at which
   the resonant peak at normal incidence falls to 1/4 of the lossless peak
   (wall loss = radiation loss), for both mounts, level 1, with a level-2 check.

Writes results/floor_gap.json.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import optimize

from gap_acoustics import Air, SlitGap, bands, laws, leak_area, levels
from gap_acoustics import modematch as mm
from studies import write_result

NAME = "floor_gap"
AIR = Air()
DEPTH = 0.04
WIDTHS_BELOW = (0.25e-3, 0.5e-3, 1e-3, 2e-3, 5e-3)
BANDS_BELOW = bands.nominal(250.0, 2000.0)
N_BAND = 9
WIDTHS_PEAK = np.geomspace(0.2e-3, 6e-3, 31)
LEVEL2_SPOT = (0.6e-3, 1e-3, 2e-3)
CRIT_TOL = 0.05            # w*_edge / w*_mid within 5 % of 1/sqrt(2)


def gap(w, mount):
    return SlitGap.straight(w, DEPTH, mount=mount)


def below_resonance():
    """Band leak areas per metre, floor against mid-wall, levels 1 and 2 (plane-mode level 2)."""
    pts = bands.band_points(BANDS_BELOW, N_BAND)
    out = {"bands_Hz": BANDS_BELOW, "widths_m": WIDTHS_BELOW, "level1_dB": {}, "level2_dB": {}}
    for w in WIDTHS_BELOW:
        key = f"{w * 1e3:g}"
        l1 = {m: np.asarray(leak_area(gap(w, m), pts.ravel(), AIR), float).reshape(pts.shape).mean(axis=1)
              for m in ("mid", "edge")}
        l2 = {m: np.array([[mm.infinite_slit_leak_area(w, DEPTH, f, AIR, True, m) for f in row] for row in pts]).mean(axis=1)
              for m in ("mid", "edge")}
        out["level1_dB"][key] = 10 * np.log10(l1["edge"] / l1["mid"])
        out["level2_dB"][key] = 10 * np.log10(l2["edge"] / l2["mid"])
    allv = np.concatenate([np.asarray(v) for v in out["level1_dB"].values()])
    out["level1_range_dB"] = [float(allv.min()), float(allv.max())]
    allv2 = np.concatenate([np.asarray(v) for v in out["level2_dB"].values()])
    out["level2_range_dB"] = [float(allv2.min()), float(allv2.max())]
    # one point with the full level-2 mode matching and its own angle integral
    f = 1000.0
    # level 2 raises an error at exact grazing incidence (s = 1); stop 1e-4 degrees short of it
    full = {m: leak_area(gap(1e-3, m), f, AIR, max_angle=90.0 - 1e-4, level="mm", rtol=1e-5) for m in ("mid", "edge")}
    out["level2_full_1mm_1kHz_dB"] = float(10 * np.log10(full["edge"] / full["mid"]))
    return out


def peak(w, mount, lossy, level="tl"):
    """Largest sigma at normal incidence near the first resonance, and its frequency."""
    f1 = float(laws.resonance_frequency(w, DEPTH, 1, AIR, False))
    g = gap(w, mount)
    grid = np.linspace(0.6 * f1, 1.25 * f1, 66)
    v = np.asarray(levels.sigma(g, grid, 0.0, AIR, lossy, level), float)
    i = int(np.argmax(v))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(lambda f: -levels.sigma(g, f, 0.0, AIR, lossy, level), bounds=(lo, hi),
                                   method="bounded", options={"xatol": 0.2})
    return float(res.x), float(-res.fun)


def critical_width():
    out = {"widths_m": WIDTHS_PEAK, "mounts": {}}
    for mount in ("mid", "edge"):
        ratio, fpk = [], []
        for w in WIDTHS_PEAK:
            fr, pr = peak(float(w), mount, True)
            _, pl = peak(float(w), mount, False)
            ratio.append(pr / pl)
            fpk.append(fr)
        ratio = np.array(ratio)
        j = int(np.nonzero(ratio > 0.25)[0][0])
        lw = np.interp(np.log(0.25), np.log(ratio[j - 1:j + 1]), np.log(WIDTHS_PEAK[j - 1:j + 1]))
        w_star = float(np.exp(lw))
        f_star = float(np.exp(np.interp(lw, np.log(WIDTHS_PEAK), np.log(fpk))))
        out["mounts"][mount] = {"peak_ratio": ratio, "f_peak_Hz": np.array(fpk), "w_star_m": w_star,
                                "f_at_w_star_Hz": f_star}
    mid, edge = out["mounts"]["mid"], out["mounts"]["edge"]
    out["w_star_edge_over_mid"] = edge["w_star_m"] / mid["w_star_m"]
    out["prediction"] = 1.0 / np.sqrt(2.0)
    out["rel_error"] = out["w_star_edge_over_mid"] / out["prediction"] - 1.0
    out["pass"] = bool(abs(out["rel_error"]) <= CRIT_TOL)
    out["criterion"] = f"w*_edge / w*_mid within {CRIT_TOL:.0%} of 1/sqrt(2)"
    # the formula w_c = sqrt(delta_eff d / 2) X_1 at the peak frequency of w*_mid
    f = mid["f_at_w_star_Hz"]
    X1 = float(laws.X_n(mid["w_star_m"], DEPTH, f, 1, AIR, True))
    out["w_c_formula_mid_m"] = float(np.sqrt(AIR.delta_eff(f) * DEPTH / 2.0) * X1)
    out["w_star_mid_over_formula"] = mid["w_star_m"] / out["w_c_formula_mid_m"]
    spot = []
    for w in LEVEL2_SPOT:
        row = {"width_m": w}
        for mount in ("mid", "edge"):
            row[f"ratio_level1_{mount}"] = peak(w, mount, True)[1] / peak(w, mount, False)[1]
            row[f"ratio_level2_{mount}"] = peak(w, mount, True, "mm")[1] / peak(w, mount, False, "mm")[1]
        spot.append(row)
    out["level2_spot_check"] = spot
    return out


def run():
    t0 = time.perf_counter()
    below = below_resonance()
    print(f"  below resonance done ({time.perf_counter() - t0:.0f} s)")
    crit = critical_width()
    print(f"  critical width done ({time.perf_counter() - t0:.0f} s)")
    findings = [
        f"Below the first resonance (bands 250 Hz to 2 kHz, w = 0.25 to 5 mm) a gap at a floor transmits "
        f"{below['level1_range_dB'][0]:.1f} to {below['level1_range_dB'][1]:.1f} dB more than the same gap mid-wall "
        f"(level 1); level 2: {below['level2_range_dB'][0]:.1f} to {below['level2_range_dB'][1]:.1f} dB.",
        f"The critical width at a floor is {crit['w_star_edge_over_mid']:.3f} times the mid-wall value "
        f"(1/sqrt(2) = {crit['prediction']:.3f}; {'pass' if crit['pass'] else 'FAIL'}, {crit['criterion']}).",
        f"Mid-wall critical width from the peak ratio: {crit['mounts']['mid']['w_star_m'] * 1e3:.3f} mm; formula "
        f"sqrt(delta_eff d / 2) X_1: {crit['w_c_formula_mid_m'] * 1e3:.3f} mm.",
    ]
    data = {"below_resonance": below, "critical_width": crit, "findings": findings,
            "falsification": {"floor_critical_width_over_sqrt2": crit["pass"]}}
    inputs = {"depth_m": DEPTH, "widths_below_m": WIDTHS_BELOW, "bands_below_Hz": BANDS_BELOW,
              "points_per_band": N_BAND, "widths_peak_m": WIDTHS_PEAK, "level2_spot_m": LEVEL2_SPOT,
              "criterion_rel": CRIT_TOL}
    path = write_result(NAME, data, inputs, AIR)
    for line in findings:
        print("  " + line)
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


if __name__ == "__main__":
    run()
