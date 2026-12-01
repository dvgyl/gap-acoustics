"""Validation E2: round tubes, Gomperts 1965 (Acustica 15, 191).

Data: brass tubes 528 mm long, plane wave at normal incidence.
- Fig. 6: measured R_min at the first ten resonances, d = 4.4, 9.3, 29.4 mm.
- Fig. 5: measured R_a against K = k a for d = 29.4 mm (comparison only).
- Fig. 7: Gomperts' calculated R at the first resonance against l and d
  (viscous loss only), with the "dangerous diameter" arrow at l = 22 cm.
- Fig. 8: the wall without aperture, used for the arrow.

Model: level 1, HoleGap, tau = sigma(s = 0) / (pi a^2), R = -10 log10 tau.
R_min of resonance n = -10 log10 of the largest tau near the n-th resonance.
Three versions: full (viscous + thermal), viscous only (gamma - 1 set to 0 in
the channel compressibility, the physics of Gomperts' formula), lossless.
Air at 20 degC. No fitted parameter.

Criteria (plan section 6.1, E2), fixed before the comparison:
- Fig. 6: every digitized peak within 3 dB of the full model (the paper's own
  largest deviation); the viscous-only and lossless results are given beside it.
- Fig. 7: the viscous-only model reproduces the contours: mean absolute
  difference <= 1 dB over all digitized contour points. The full model is given too.
- Fig. 7 arrow: at each digitized arrow tip the viscous-only model gives a level
  drop Delta R within 1 dB of the 1 dB that defines the arrow.

Run from the project folder: python studies/validate_E2.py
"""
from __future__ import annotations

import numpy as np

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
NAME = "validate_E2"
AIR = ga.Air(20.0)
VISC = ga.Air(20.0, thermal=False)
VERSIONS = {"full": (AIR, True), "viscous_only": (VISC, True), "lossless": (AIR, False)}


def tau_normal(hole, f, air, lossy):
    return np.asarray(ga.sigma(hole, f, 0.0, air, lossy)) / (np.pi * hole.radius**2)


def f_res(hole, n, air):
    return n * air.c0 / (2.0 * (hole.depth + 2 * 0.8216 * hole.radius))


def rmin(hole, n, air, lossy):
    """-10 log10 of the largest tau near resonance n (searched over +-35 % of the mode spacing)."""
    fn, df = f_res(hole, n, air), f_res(hole, 1, air)
    fp = V.peak_frequency(lambda f: tau_normal(hole, f, air, lossy), fn - 0.35 * df, fn + 0.35 * df, n=300)
    return float(-10 * np.log10(tau_normal(hole, fp, air, lossy))), fp


def fig6(meta):
    cond = meta["figures"]["fig6"]["conditions"]
    l = cond["l_mm"] * 1e-3
    rows = V.load_csv("E2_fig6.csv")
    res, worst = [], {}
    for r in rows:
        d = float(r["series"][1:-2]) * 1e-3
        hole = ga.HoleGap(d / 2, l)
        n = int(r["n"])
        meas = r["Rmin_dB_A"] if np.isfinite(r["Rmin_dB_A"]) else r["Rmin_dB_B"]
        item = dict(series=r["series"], n=n, R_meas_dB=meas,
                    digitizing_diff_dB=(r["Rmin_dB_A"] - r["Rmin_dB_B"]))
        for v, (air, lossy) in VERSIONS.items():
            R, fp = rmin(hole, n, air, lossy)
            item[f"R_{v}_dB"] = R
            item[f"err_{v}_dB"] = R - meas
            if v == "full":
                item["f_peak_Hz"] = fp
        res.append(item)
    errs = {v: V.errors([x[f"R_{v}_dB"] for x in res], [x["R_meas_dB"] for x in res]) for v in VERSIONS}
    per = {}
    for s in sorted({x["series"] for x in res}):
        sub = [x for x in res if x["series"] == s]
        per[s] = {v: V.errors([x[f"R_{v}_dB"] for x in sub], [x["R_meas_dB"] for x in sub]) for v in VERSIONS}
    dig = V.digitizing_error([r["Rmin_dB_A"] for r in rows], [r["Rmin_dB_B"] for r in rows])
    crit = V.criterion("E2-fig6-peaks", "Fig. 6: every digitized R_min within 3 dB of the full model",
                       errs["full"]["max_abs"], 3.0, errs["full"]["max_abs"] <= 3.0,
                       n_points=len(res), n_outside_3dB=sum(abs(x["err_full_dB"]) > 3.0 for x in res),
                       viscous_only_max_abs=errs["viscous_only"]["max_abs"],
                       lossless_max_abs=errs["lossless"]["max_abs"])
    return dict(points=res, errors=errs, errors_per_series=per, digitizing_error_dB=dig), [crit]


def fig5(meta):
    cond = meta["figures"]["fig5"]["conditions"]
    a = cond["d_mm"] / 2 * 1e-3
    hole = ga.HoleGap(a, cond["l_mm"] * 1e-3)
    rows = V.load_csv("E2_fig5.csv")
    K = np.array([r["K_A"] for r in rows])
    f = K * AIR.c0 / (2 * np.pi * a)
    meas = np.array([r["Ra_dB_A"] for r in rows])
    out = dict(K=K, f_Hz=f, R_meas_dB=meas,
               digitizing_error_dB=V.digitizing_error(meas, [r["Ra_dB_B"] for r in rows]),
               note="comparison only; the resonance lines are steep, so a small shift in K gives a large "
                    "difference in R")
    for v, (air, lossy) in VERSIONS.items():
        Rm = -10 * np.log10(tau_normal(hole, f, air, lossy))
        out[f"R_{v}_dB"] = Rm
        out[f"error_{v}"] = V.errors(Rm, meas)
    return out


def r_first(l, d, air, lossy):
    return rmin(ga.HoleGap(d / 2, l), 1, air, lossy)


def fig7(meta):
    rows = V.load_csv("E2_fig7.csv")
    pts = []
    for r in rows:
        l, d = r["l_cm_A"] * 1e-2, r["d_cm_A"] * 1e-2
        item = dict(R_label_dB=r["R_contour_dB"], l_cm=r["l_cm_A"], d_cm=r["d_cm_A"],
                    d_cm_B=r["d_cm_B"], l_cm_B=r["l_cm_B"])
        for v, (air, lossy) in VERSIONS.items():
            if v == "lossless":
                continue
            R, fp = r_first(l, d, air, lossy)
            item[f"R_{v}_dB"] = R
            item[f"diff_{v}_dB"] = R - r["R_contour_dB"]
            if v == "viscous_only":
                RB, _ = r_first(r["l_cm_B"] * 1e-2, r["d_cm_B"] * 1e-2, air, lossy)
                item["diff_viscous_only_passB_dB"] = RB - r["R_contour_dB"]
                item["ka_at_f1"] = float(2 * np.pi * fp / air.c0 * d / 2)
        pts.append(item)
    e_v = V.errors([p["R_viscous_only_dB"] for p in pts], [p["R_label_dB"] for p in pts])
    e_vB = V.errors([p["R_label_dB"] + p["diff_viscous_only_passB_dB"] for p in pts],
                    [p["R_label_dB"] for p in pts])
    e_f = V.errors([p["R_full_dB"] for p in pts], [p["R_label_dB"] for p in pts])
    within = float(np.mean([abs(p["diff_viscous_only_dB"]) <= 1.0 for p in pts]))
    crit = V.criterion("E2-fig7-contours", "Fig. 7: viscous-only model reproduces the contours, mean absolute "
                       "difference <= 1 dB", e_v["mae"], 1.0, e_v["mae"] <= 1.0,
                       value_B=e_vB["mae"], pass_B=e_vB["mae"] <= 1.0, max_abs=e_v["max_abs"],
                       share_within_1dB=within, full_model_mae=e_f["mae"], full_model_mean=e_f["mean"])
    return dict(points=pts, errors_viscous_only=e_v, errors_viscous_only_passB=e_vB, errors_full=e_f), [crit]


def wall_R(f_Hz):
    rows = V.load_csv("E2_fig8.csv")
    fk = np.array([r["f_kHz"] for r in rows]) * 1e3
    R = np.array([r["R_wall_dB_A"] for r in rows])
    return float(np.interp(np.log(f_Hz), np.log(fk), R))


def delta_R(d, l, area, factor, air, lossy):
    """Level drop of the wall at the first resonance of a hole of diameter d (Gomperts' rule).

    factor: diffuse-field multiplier of tau_normal (Gomperts: -3 dB mid-wall -> 2, -9 dB corner -> 8).
    """
    hole = ga.HoleGap(d / 2, l)
    R, fp = rmin(hole, 1, air, lossy)
    tau_a = factor * 10 ** (-R / 10)
    tau_w = 10 ** (-wall_R(fp) / 10)
    return float(10 * np.log10(1 + hole.area * tau_a / (area * tau_w))), fp


def dangerous_d(l, area, factor, air, lossy):
    from scipy import optimize
    g = lambda d: delta_R(d, l, area, factor, air, lossy)[0] - 1.0
    return float(optimize.brentq(g, 0.5e-3, 3e-2, xtol=1e-6))


def arrow(meta):
    info = meta["figures"]["fig7"]["dangerous_diameter"]
    l = info["l_cm"] * 1e-2
    area = meta["figures"]["fig8"]["conditions"]["wall_area_m2"]
    tips_A = meta["digitizing"]["fig7"]["arrow_tips_d_cm_A"]
    tips_B = meta["digitizing"]["fig7"]["arrow_tips_d_cm_B"]
    corr = info["diffuse_correction_dB"]
    cases = {"middle": (max(tips_A), max(tips_B), 10 ** (-corr["middle"] / 10)),
             "corner": (min(tips_A), min(tips_B), 10 ** (-corr["corner"] / 10))}
    out, crit = {}, []
    for case, (dA, dB, factor) in cases.items():
        item = dict(tip_d_mm_A=dA * 10, tip_d_mm_B=dB * 10, tau_factor=factor)
        for v, (air, lossy) in VERSIONS.items():
            if v == "lossless":
                continue
            dR, fp = delta_R(dA * 1e-2, l, area, factor, air, lossy)
            item[f"deltaR_at_tip_{v}_dB"] = dR
            item[f"f1_{v}_Hz"] = fp
            item[f"R_wall_at_f1_{v}_dB"] = wall_R(fp)
            item[f"dangerous_d_{v}_mm"] = dangerous_d(l, area, factor, air, lossy) * 1e3
        item["deltaR_at_tip_viscous_only_passB_dB"] = delta_R(dB * 1e-2, l, area, factor, VISC, True)[0]
        out[case] = item
        v = item["deltaR_at_tip_viscous_only_dB"]
        crit.append(V.criterion(f"E2-fig7-arrow-{case}", f"Fig. 7 arrow ({case} of the wall): Delta R of the "
                                "viscous-only model at the digitized tip within 1 dB of 1 dB",
                                v, [0.0, 2.0], abs(v - 1.0) <= 1.0,
                                value_B=item["deltaR_at_tip_viscous_only_passB_dB"],
                                full_model=item["deltaR_at_tip_full_dB"],
                                dangerous_d_mm_model=item["dangerous_d_viscous_only_mm"],
                                tip_d_mm=item["tip_d_mm_A"]))
    return out, crit


def main():
    meta = V.load_yaml("E2.yaml")
    r6, c6 = fig6(meta)
    r7, c7 = fig7(meta)
    ra, ca = arrow(meta)
    r5 = fig5(meta)
    criteria = c6 + c7 + ca
    out = dict(
        study=NAME,
        question="Does the tube model reproduce Gomperts' measured resonance levels and his design graph?",
        code_version=V.code_version(__file__),
        air=AIR.as_dict(),
        inputs=V.inputs("E2.yaml", "E2_fig5.csv", "E2_fig6.csv", "E2_fig7.csv", "E2_fig8.csv"),
        model="level 1 (tl), HoleGap, normal incidence; versions full, viscous_only (thermal term off), lossless",
        assumptions=meta.get("assumptions", {}),
        criteria=criteria,
        summary=V.summary(criteria),
        results=dict(fig6=r6, fig5=r5, fig7=r7, arrow=ra),
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, criteria)
    return out


if __name__ == "__main__":
    main()
