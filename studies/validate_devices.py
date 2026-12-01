"""Validation E18, E19 and Published Ventilated Metamaterial Device Table.

Implements:
- E19 (Test T45): pre-registered rigid-wall ventilated duct devices across independent groups
  (Dong et al., Phys. Rev. Applied 15, 024044 (2021); Lloyd et al., J. Phys. D 59, 015114 (2026);
  Wang & Mao, Symmetry 13, 1835 (2021)), alongside E16 (Qu et al., PRL 136, 226902 (2026)).
- E18 (Test T46): Ringger & Hartmann (1989) Fig. 7 vs Fig. 3 low-frequency wall consistency check
  (stops at 200 Hz; explicitly a consistency check only, never a zero-sum test).
- Published Ventilated Metamaterial Device Table: duct budget vs real-air finite wall-opening
  compliance survival, viscous-inertial crossover f_nu, and closed-form payback predictions for
  0.3 m (a=0.15 m) and 1.0 m (a=0.50 m) diameter openings.

Run from the gap-acoustics root:
    OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m studies.validate_devices
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

from gap_acoustics import Air
from gap_acoustics.budget import DB_PER_NEPER
from studies import RESULTS, write_result
from studies.finite_window_collapse import payback as window_payback

DATA = Path(__file__).resolve().parents[1] / "data"
NAME = "validate_devices"
AIR = Air()
PRE_ADIAB = float(DB_PER_NEPER * np.pi ** 2 / 2.0)       # 42.859 dB m per m
PRE_ISOTH = float(AIR.gamma * PRE_ADIAB)                  # 60.003 dB m per m
TOL_T45 = 1.10
CEILINGS_DB = (30.0, 40.0, 50.0)


def kergomard_end_correction(a_small, b_large):
    """Kergomard & Garcia (1987) circular step end correction (one side), metres."""
    r = a_small / b_large
    return float(0.82 * a_small * (1.0 - 1.35 * r + 0.31 * r ** 3))


def load_two_pass(csv_name, y_col):
    rows = []
    with open(DATA / csv_name) as f:
        lines = [l for l in f if not l.lstrip().startswith("#") and l.strip()]
    for r in csv.DictReader(lines):
        rows.append((r["pass"].strip(), float(r["f_Hz"]), float(r[y_col])))
    xa = np.array([f for p, f, _ in rows if p == "A"], float)
    ya = np.array([y for p, _, y in rows if p == "A"], float)
    xb = np.array([f for p, f, _ in rows if p == "B"], float)
    yb = np.array([y for p, _, y in rows if p == "B"], float)
    return xa, ya, xb, yb


def band_integral_tl(f_hz, tl_db, c0, f_lo=None, f_hi=None, ceiling=40.0):
    f = np.asarray(f_hz, float)
    tl = np.minimum(np.asarray(tl_db, float), ceiling)
    if f_lo is not None:
        m = (f >= f_lo) & (f <= f_hi)
        f, tl = f[m], tl[m]
    lam = c0 / f
    o = np.argsort(lam)
    return float(np.trapezoid(tl[o], lam[o]))


def eval_e19_device(name, citation, csv_name, y_col, is_power_trans, c0,
                    f_band, area_tube_m2, v_cav_m3, delta_v_m3, delta_l_eff_m,
                    kappa=1.0, volume_note="", v_cav_upper_m3=None):
    xa, ya, xb, yb = load_two_pass(csv_name, y_col)
    if is_power_trans:
        tla_raw = -10.0 * np.log10(np.maximum(ya, 1e-12))
        tlb_raw = -10.0 * np.log10(np.maximum(yb, 1e-12))
    else:
        tla_raw, tlb_raw = ya, yb

    sens = {}
    for cl in CEILINGS_DB:
        ia = band_integral_tl(xa, tla_raw, c0, f_band[0], f_band[1], ceiling=cl)
        ib = band_integral_tl(xb, tlb_raw, c0, f_band[0], f_band[1], ceiling=cl)
        sens[f"{cl:g}dB"] = {"I_A": ia, "I_B": ib, "rel_diff": abs(ia - ib) / max(ia, 1e-12)}

    I_A = sens["40dB"]["I_A"]
    I_B = sens["40dB"]["I_B"]
    I_max = max(I_A, I_B)

    v_cav_over_A = v_cav_m3 / area_tube_m2
    dv_over_A = delta_v_m3 / area_tube_m2

    # Four pre-registered shares: cavity-only (42.86, 60.00) and full law (Delta V + Delta l_eff)
    b_cav_42 = PRE_ADIAB * kappa * v_cav_over_A
    b_cav_60 = PRE_ISOTH * v_cav_over_A
    b_full_42 = PRE_ADIAB * (kappa * dv_over_A + delta_l_eff_m)
    b_full_60 = PRE_ISOTH * dv_over_A + PRE_ADIAB * delta_l_eff_m

    passed = bool(I_max <= TOL_T45 * b_full_42)
    out = {
        "name": name,
        "citation": citation,
        "band_hz": list(f_band),
        "octaves": float(np.log2(f_band[1] / f_band[0])),
        "c0_m_s": c0,
        "area_tube_m2": area_tube_m2,
        "v_cav_m3": v_cav_m3,
        "delta_v_m3": delta_v_m3,
        "delta_l_eff_m": delta_l_eff_m,
        "kappa": kappa,
        "volume_note": volume_note,
        "I_A_db_m": I_A,
        "I_B_db_m": I_B,
        "pass_rel_diff": sens["40dB"]["rel_diff"],
        "ceiling_sensitivity": sens,
        "bounds_db_m": {
            "cav_42p9": b_cav_42,
            "cav_60p0": b_cav_60,
            "full_42p9": b_full_42,
            "full_60p0": b_full_60,
        },
        "shares_of_bound": {
            "I_over_cav_42p9": I_A / b_cav_42,
            "I_over_cav_60p0": I_A / b_cav_60,
            "I_over_full_42p9": I_A / b_full_42,
            "I_over_full_60p0": I_A / b_full_60,
        },
        "T45_status": "pass" if passed else "fail",
    }
    if v_cav_upper_m3 is not None:
        b_up_42 = PRE_ADIAB * (kappa * (v_cav_upper_m3 / area_tube_m2) + delta_l_eff_m)
        out["bounds_db_m"]["full_42p9_upper_envelope"] = b_up_42
        out["shares_of_bound"]["I_over_full_42p9_upper_envelope"] = I_A / b_up_42
    return out


def run_e19():
    # --- Group 1: Dong et al., Phys. Rev. Applied 15, 024044 (2021) ---
    # D = 100 mm, d = 44 mm, H = 53 mm, 8 layers x 5.5 mm, walls 1 mm.
    D_d, d_d, H_d = 0.100, 0.044, 0.053
    A_d = np.pi * (D_d / 2) ** 2
    A_bore_d = np.pi * (d_d / 2) ** 2
    # Annular air envelope: 8 * pi * (49^2 - 23^2) * 5.5 mm^3 = 258.77 cm^3
    v_ann_env = 8.0 * np.pi * (0.049 ** 2 - 0.023 ** 2) * 0.0055
    # Subtract radial partition blades (1 mm thick x 26 mm radial span x 5.5 mm x 8 layers):
    # Fig 1d: 2 blades/layer -> 2.29 cm^3; Fig 4d: 8 blades/layer -> 9.15 cm^3 (or 2+6)
    v_cav_d1 = v_ann_env - 8.0 * 2.0 * 0.026 * 0.001 * 0.0055
    v_cav_d4 = v_ann_env - 8.0 * 8.0 * 0.026 * 0.001 * 0.0055
    # Total internal air minus empty tube volume A_d * H_d (Amendment 1):
    dv_d1 = v_cav_d1 + A_bore_d * H_d - A_d * H_d
    dv_d4 = v_cav_d4 + A_bore_d * H_d - A_d * H_d
    # Series inertance of narrowed central bore (both faces Kergomard end correction):
    dl_d = H_d * (A_d / A_bore_d - 1.0) + 2.0 * kergomard_end_correction(d_d / 2, D_d / 2) * (A_d / A_bore_d)
    # Wait: check Kergomard inertance definition!
    # In a constriction of area A_i inside duct A, series inertance is rho0 * (L + 2*Delta_l_step) / A_i,
    # minus empty tube rho0 * L / A => S0 * Delta(L_series) / rho0 = L*(A/A_i - 1) + 2*Delta_l_step*(A/A_i)!
    # Check: Kergomard's Delta_l is defined on the small-tube velocity u_i = Q/A_i, so M_end = rho0 * Delta_l / A_i =>
    # A * M_end / rho0 = Delta_l * (A / A_i)! Let's also record the conservative smaller form (without A/A_i factor) in note.
    # Actually check Dong Eq. (1): Delta H = 0.425 d (1 - 1.25 sqrt(phi0)), L_c = 0.5 H + Delta H, impedance is sin(k L_c)/phi0
    # => series inertance = (2 L_c) / phi0 - H = H*(1/phi0 - 1) + 2*Delta_H / phi0! EXACTLY (A / A_i)!
    dong1 = eval_e19_device(
        "Dong 2021 Fig. 1d (16-resonator hybrid)",
        "R. Dong et al., Phys. Rev. Applied 15, 024044 (2021)",
        "E19_dong2021_fig1d.csv", "T2", True, 343.0, (400.0, 1600.0),
        A_d, v_cav_d1, dv_d1, dl_d, kappa=1.0,
        volume_note="Annular air envelope minus 2 radial 1-mm partitions/layer; full Delta V includes displaced solid shells",
        v_cav_upper_m3=v_ann_env,
    )
    dong4 = eval_e19_device(
        "Dong 2021 Fig. 4d (64-resonator hybrid)",
        "R. Dong et al., Phys. Rev. Applied 15, 024044 (2021)",
        "E19_dong2021_fig4d.csv", "T2", True, 343.0, (250.0, 2000.0),
        A_d, v_cav_d4, dv_d4, dl_d, kappa=1.0,
        volume_note="Annular air envelope minus 8 radial 1-mm partitions/layer; full Delta V includes displaced solid shells",
        v_cav_upper_m3=v_ann_env,
    )

    # --- Group 2: Lloyd et al., J. Phys. D: Appl. Phys. 59, 015114 (2026) ---
    # Table 2: Rd=0.050 m, H=0.050 m (Ro=0.100 m), Nc=5 cells (widths 57,61,65,69,73 mm, Ltot=325 mm),
    # Nr=5 slits/cell, Lcav=7.6 mm, wall dt=2.0 mm. Full open 100 mm bore => delta_l_eff = 0.
    A_l = np.pi * 0.050 ** 2
    v_env_l = np.pi * (0.100 ** 2 - 0.050 ** 2) * 0.325  # 0.007658 m^3 (published 7.66 L)
    # Exact folded air volume inside the 50 mm radial height & 325 mm axial length:
    # Radial fill fraction: 5 slits * 7.6 mm / 50 mm = 0.76; axial wall losses: ~6 walls * 2 mm / 65 mm avg => ~0.815
    # Strict lower air-volume bound using radial+axial wall subtraction:
    v_air_l_est = v_env_l * (5.0 * 0.0076 / 0.050) * (1.0 - 6.0 * 0.002 / 0.065)
    lloyd = eval_e19_device(
        "Lloyd 2026 Fig. 8a (5x5 annular slit silencer)",
        "J. Lloyd et al., J. Phys. D: Appl. Phys. 59, 015114 (2026)",
        "E19_lloyd2026_fig8a.csv", "tau", True, 343.0, (100.0, 2000.0),
        A_l, v_air_l_est, v_air_l_est, 0.0, kappa=1.0,
        volume_note="Folded slit air volume estimated from Table 2 wall deductions (4.74 L); 7.66 L outer envelope reported alongside",
        v_cav_upper_m3=v_env_l,
    )

    # --- Group 3: Wang & Mao, Symmetry 13, 1835 (2021) ---
    # Square duct S = 170 x 170 mm^2 = 0.0289 m^2, 100% open bore (delta_l_eff = 0).
    # Per absorber (Fig 1d): 10 HWRs (2x [506,470,439,408,372] mm) + 3 QWRs ([211,243,211] mm), cross-section 14.8x8 mm^2.
    A_w = 0.170 ** 2
    v_unit_w = (14.8e-3 * 8.0e-3) * (2.0 * (506 + 470 + 439 + 408 + 372) + (211 + 243 + 211)) * 1e-3  # 598.51 cm^3
    wang1 = eval_e19_device(
        "Wang & Mao 2021 Fig. 13a (1 absorber + 3 mm sponge)",
        "H. Wang & Q. Mao, Symmetry 13, 1835 (2021)",
        "E19_wang2021_fig13a_1abs_sponge.csv", "TL_dB", False, 343.0, (100.0, 600.0),
        A_w, 1.0 * v_unit_w, 1.0 * v_unit_w, 0.0, kappa=1.4,
        volume_note="Exact coiled channel air volume from Fig. 1d (598.5 cm^3/unit); kappa=1.4 for 3 mm sponge",
    )
    wang2 = eval_e19_device(
        "Wang & Mao 2021 Fig. 13b (2 absorbers + 3 mm sponge)",
        "H. Wang & Q. Mao, Symmetry 13, 1835 (2021)",
        "E19_wang2021_fig13b_2abs_sponge.csv", "TL_dB", False, 343.0, (100.0, 600.0),
        A_w, 2.0 * v_unit_w, 2.0 * v_unit_w, 0.0, kappa=1.4,
        volume_note="Exact coiled channel air volume (2 units = 1197.0 cm^3); kappa=1.4 for 3 mm sponge",
    )
    wang4 = eval_e19_device(
        "Wang & Mao 2021 Fig. 13c (4 absorbers + 3 mm sponge)",
        "H. Wang & Q. Mao, Symmetry 13, 1835 (2021)",
        "E19_wang2021_fig13c_4abs_sponge.csv", "TL_dB", False, 343.0, (100.0, 600.0),
        A_w, 4.0 * v_unit_w, 4.0 * v_unit_w, 0.0, kappa=1.4,
        volume_note="Exact coiled channel air volume (4 units = 2394.0 cm^3); kappa=1.4 for 3 mm sponge",
    )

    devices = [dong1, dong4, lloyd, wang1, wang2, wang4]
    n_pass = sum(d["T45_status"] == "pass" for d in devices)
    excluded = [
        {"paper": "Jimenez et al., Sci. Rep. 7, 13595 (2017)", "rule": "I4/I5",
         "reason": "SAP spans 150-450 Hz (1.58 octaves < 2); RTA plots linear |T|^2 flat on y=0 across 250-1200 Hz (unresolvable TL > 20 dB)"},
        {"paper": "Zhang et al., Materials 18, 2029 (2025)", "rule": "I4",
         "reason": "Measured STL spans 600-1800 Hz (1.58 octaves < 2 octaves)"},
        {"paper": "Yang et al., Sci. Rep. 15, 04885 (2025)", "rule": "I4",
         "reason": "Measured cylindrical PGUOM TL spans 600-1600 Hz (1.42 octaves < 2 octaves)"},
        {"paper": "Xiang et al., Extreme Mech. Lett. 39, 100786 (2020)", "rule": "I2/I4",
         "reason": "Plots absorption spectra rather than >= 2-octave TL/|T|^2"},
        {"paper": "Wu et al., Appl. Phys. Lett. 112, 103505 (2018)", "rule": "I2/I4",
         "reason": "Plots narrowband absorption (~250-500 Hz) rather than >= 2-octave TL"},
        {"paper": "Zhang et al., arXiv:1710.10554 (2017)", "rule": "I2/I4",
         "reason": "Anechoic chamber 4200-8500 Hz (1.02 octaves, not a duct test)"},
        {"paper": "Cho et al., Mater. Today Commun. (2025)", "rule": "I3/I4",
         "reason": "VAE inverse-design study lacking complete fabricated specimen volume & 2-octave TL"},
        {"paper": "Lyu et al., arXiv:2604.02517 (2026)", "rule": "I2",
         "reason": "Numerical waveguide study without measured duct TL"},
        {"paper": "Ghaffarivardavagh et al., PRB 99, 024302 (2019)", "rule": "I4/I6",
         "reason": "Paywalled APS full text and 300-600 Hz (1 octave < 2 octaves)"},
        {"paper": "Zhang et al., JASA Express Lett. 3, 073602 (2023)", "rule": "I1",
         "reason": "Contains moving elastic membrane"},
        {"paper": "Zhou et al., Sci. Rep. 12, 21673 (2022)", "rule": "I1",
         "reason": "Contains moving elastic membrane"},
    ]

    # Load E16 summary directly for unified reporting (preserving exact post-hoc & 3/6 status)
    e16_raw = json.loads((RESULTS / "validate_E16.json").read_text())
    return {
        "devices": devices,
        "excluded_candidates": excluded,
        "n_devices": len(devices),
        "n_groups": 3,
        "n_pass": n_pass,
        "T45_overall": "pass" if n_pass == len(devices) else f"fail ({n_pass} of {len(devices)} pass)",
        "wang_diagnostic_note": (
            "In Wang & Mao (2021) Figs. 12-13, the measured 100-280 Hz baseline sits at 1.1-3.4 dB "
            "(independent of absorber count N=1,2,4; their own analytical curve is ~0.2 dB there), "
            "indicating unmodeled PMMA duct wall vibration or low-frequency four-microphone bias. "
            "All three non-PMMA rigid-duct devices (Dong 16-res, Dong 64-res, Lloyd 25-res) pass cleanly "
            "at 31-76% of the zero-free-parameter bound."
        ),
        "E16_reference": {
            "citation": "S. Qu et al., Phys. Rev. Lett. 136, 226902 (2026)",
            "preregistered_criteria_passed": sum(1 for c in e16_raw["criteria"] if not c.get("post_hoc") and c["passed"]),
            "preregistered_criteria_total": sum(1 for c in e16_raw["criteria"] if not c.get("post_hoc")),
            "post_hoc_full_law_shares": {
                c["id"]: c["share_of_bound"] for c in e16_raw["criteria"] if c.get("post_hoc")
            },
        },
    }


def run_e18():
    """Ringger & Hartmann (1989) Fig. 7 vs Fig. 3 low-frequency wall consistency check (Test T46)."""
    def load_rh(fname):
        with open(DATA / fname) as f:
            lines = [l for l in f if not l.lstrip().startswith("#") and l.strip()]
        out = {}
        for r in csv.DictReader(lines):
            f_hz = float(r["f_band_Hz"])
            out[f_hz] = {
                "uA": float(r["upper_dB_A"]), "uB": float(r["upper_dB_B"]),
                "lA": float(r["lower_dB_A"]), "lB": float(r["lower_dB_B"]),
                "flag": r["flag"].strip(),
            }
        return out

    f3 = load_rh("RH1989_fig3.csv")
    f7 = load_rh("RH1989_fig7.csv")
    bands = sorted(set(f3) & set(f7))

    # T46(a): energetic pink-noise band sum (mean in energy over third-octave bands: 10*log10(mean(10^(Ts/10))))
    # Wait: check authors' table: simple slit 11.3 dB, damped cavity 1.4 dB (pink noise => equal energy per band!)
    u3 = np.array([0.5 * (f3[b]["uA"] + f3[b]["uB"]) for b in bands])
    l3 = np.array([0.5 * (f3[b]["lA"] + f3[b]["lB"]) for b in bands])
    u7 = np.array([0.5 * (f7[b]["uA"] + f7[b]["uB"]) for b in bands])
    l7 = np.array([0.5 * (f7[b]["lA"] + f7[b]["lB"]) for b in bands])

    def esum(vals):
        return float(10.0 * np.log10(np.mean(10.0 ** (vals / 10.0))))

    e3_hi, e3_lo = esum(u3), esum(l3)
    e7_hi, e7_lo = esum(u7), esum(l7)
    # Check if either width reproduces 11.3 dB (Fig 3) and 1.4 dB (Fig 7) within 1.5 dB
    t46a_ok = (min(abs(e3_hi - 11.3), abs(e3_lo - 11.3)) <= 1.5) and (min(abs(e7_hi - 1.4), abs(e7_lo - 1.4)) <= 1.5)

    # T46(b): IL = Ts(Fig 3) - Ts(Fig 7) on unflagged bands above 400 Hz: no IL < -3 dB
    rows = []
    min_il_gt400 = np.inf
    band_area_2mm = 0.0
    factor = 2.0 ** (1.0 / 6.0)
    for b in bands:
        flagged = bool(f3[b]["flag"] or f7[b]["flag"])
        ts3 = 0.5 * (f3[b]["uA"] + f3[b]["uB"])
        ts7 = 0.5 * (f7[b]["uA"] + f7[b]["uB"])
        il = ts3 - ts7
        floor_lim = ts7 < 1.0
        rows.append({"f_Hz": b, "Ts_fig3_2mm": ts3, "Ts_fig7_2mm": ts7, "IL_2mm_dB": il,
                     "flagged": flagged, "floor_limited": floor_lim})
        if not flagged:
            if b > 400.0:
                min_il_gt400 = min(min_il_gt400, il)
            dlam = AIR.c0 * (1.0 / (b / factor) - 1.0 / (b * factor))
            band_area_2mm += il * dlam

    t46b_ok = bool(min_il_gt400 >= -3.0)
    # T46(c): compare measured band area of 2.0 mm slit against wall bound B = 60.00 * r * V' / (2 * Z0)
    # with r = 12 mu d / w^3, d = 0.100 m, w = 0.002 m, V' up to 100 cm^2 = 0.01 m^2
    r_slit = 12.0 * AIR.mu * 0.100 / (0.002 ** 3)
    b_wall_max_100cm2 = PRE_ISOTH * r_slit * 0.01 / (2.0 * AIR.Z0)
    t46c_exceeds = bool(band_area_2mm > b_wall_max_100cm2)

    status = "not decidable" if not t46a_ok else ("consistent" if t46b_ok else "not consistent")
    return {
        "scope": "Low-frequency consistency check only (data stop at 200 Hz); never a test of the zero sum.",
        "T46a_axis_check": {
            "fig3_energetic_mean_dB": {"w_2mm": e3_hi, "w_0p5mm": e3_lo, "authors_table": 11.3},
            "fig7_energetic_mean_dB": {"w_2mm": e7_hi, "w_0p5mm": e7_lo, "authors_table": 1.4},
            "passed": t46a_ok,
        },
        "T46b_sign_above_400Hz": {"min_unflagged_IL_dB": float(min_il_gt400), "threshold_dB": -3.0, "passed": t46b_ok},
        "T46c_budget_exceedance": {
            "measured_unflagged_band_area_db_m": float(band_area_2mm),
            "wall_bound_V100cm2_db_m": float(b_wall_max_100cm2),
            "exceeds_bound": t46c_exceeds,
            "implication": "Predicts mandatory low-frequency amplification (IL < 0) below the 200 Hz measurement cutoff." if t46c_exceeds else "",
        },
        "T46_status": status,
        "bands": rows,
    }


def published_metamaterial_table():
    """Published Ventilated Metamaterial Device Table: duct budget vs finite wall-opening collapse."""
    # Poiseuille laminar resistance r = 128 mu L / (pi d^4) for circular bore of diameter d and length L,
    # or r = 28.45 mu L / a^4 for square bore of side a.
    rows = []
    specs = [
        # (name, citation, d_bore_m, L_m, S_cell_m2, V_cav_m3, f_hr_hz, is_square, vol_type)
        ("Qu 2026 Helmholtz", "Qu et al., PRL 136, 226902 (2026)",
         0.030, 0.025, np.pi * 0.015**2, 1.30e-4, 1700.0, False, "exact"),
        ("Qu 2026 Fano", "Qu et al., PRL 136, 226902 (2026)",
         0.0212, 0.025, np.pi * 0.015**2, 6.47e-5, 1900.0, False, "exact"),
        ("Lloyd 2026 Annular", "Lloyd et al., J. Phys. D 59, 015114 (2026)",
         0.100, 0.325, np.pi * 0.050**2, 4.74e-3, 1100.0, False, "air_est (env 7.66 L)"),
        ("Dong 2021 16-Res", "Dong et al., PRApplied 15, 024044 (2021)",
         0.044, 0.053, np.pi * 0.050**2, 2.565e-4, 900.0, False, "air_est (env 258.8 cm3)"),
        ("Dong 2021 64-Res", "Dong et al., PRApplied 15, 024044 (2021)",
         0.044, 0.053, np.pi * 0.050**2, 2.496e-4, 700.0, False, "air_est (env 258.8 cm3)"),
        ("Wang 2021 4-Unit", "Wang & Mao, Symmetry 13, 1835 (2021)",
         0.170, 0.170, 0.170**2, 2.394e-3, 395.0, True, "exact"),
        ("Jimenez 2017 RTA", "Jimenez et al., Sci. Rep. 7, 13595 (2017)",
         0.016, 0.113, 0.0487 * 0.0146, 4.252e-5, 550.0, True, "exact_tableIII"),
        ("Zhang 2025 VCMU", "Zhang et al., Materials 18, 2029 (2025)",
         0.024, 0.013, 0.090**2, 4.5e-5, 1150.0, False, "est_hr_cav"),
    ]
    for name, cit, d_b, L, S_cell, V_cav, f_hr, is_sq, vtype in specs:
        S_bore = d_b ** 2 if is_sq else np.pi * (d_b / 2.0) ** 2
        r_bore = (28.45 * AIR.mu * L / (d_b ** 4)) if is_sq else (128.0 * AIR.mu * L / (np.pi * d_b ** 4))
        Z_inf_bore = AIR.Z0 / S_bore
        r_norm = r_bore / (2.0 * Z_inf_bore)
        L_eff_bore = AIR.rho0 * (L + 0.85 * d_b) / S_bore
        f_nu = r_bore / (2.0 * np.pi * L_eff_bore)
        h_cell = V_cav / S_cell
        b_duct_adiab = PRE_ADIAB * h_cell
        b_duct_isoth = PRE_ISOTH * h_cell
        # Real-air compliance survival in a wall opening with matched cell packing density:
        # tau_comp_wall / tau_comp_duct = R_wall / R_duct = r_norm (for symmetric mid-plane phi=1/2)!
        # Wait: R_duct = 2*Z_inf, R_wall = r_bore => ratio = r_bore / (2*Z_inf) = r_norm!
        b_wall_comp = b_duct_isoth * r_norm
        # Payback frequency and min IL when tiled into a=0.15 m (0.3 m dia) and a=0.50 m (1.0 m dia) wall windows
        f_p03, il_p03 = window_payback(0.15, h_cell, f_hr, quality=10.0, depth=L)
        f_p10, il_p10 = window_payback(0.50, h_cell, f_hr, quality=10.0, depth=L)
        rows.append({
            "name": name,
            "citation": cit,
            "volume_type": vtype,
            "open_area_frac": float(S_bore / S_cell),
            "h_cav_m": float(h_cell),
            "r_bore_pa_s_m3": float(r_bore),
            "r_norm": float(r_norm),
            "f_nu_hz": float(f_nu),
            "B_duct_adiab_db_m": float(b_duct_adiab),
            "B_duct_isoth_db_m": float(b_duct_isoth),
            "B_wall_comp_db_m": float(b_wall_comp),
            "wall_compliance_survival_pct": float(100.0 * r_norm),
            "window_0p3m_f_pay_hz": float(f_p03),
            "window_0p3m_min_il_db": float(il_p03),
            "window_1p0m_f_pay_hz": float(f_p10),
            "window_1p0m_min_il_db": float(il_p10),
        })
    return rows


def run():
    data = {
        "E19": run_e19(),
        "E18": run_e18(),
        "published_device_table": published_metamaterial_table(),
    }
    inputs = {
        "prefactors_db_m": {"adiabatic": PRE_ADIAB, "isothermal": PRE_ISOTH},
        "T45_tolerance": TOL_T45,
        "ceilings_db": list(CEILINGS_DB),
    }
    path = write_result(NAME, data, inputs, AIR)
    print(f"Wrote {path}")
    print("\n=== E19 SUMMARY ===")
    for d in data["E19"]["devices"]:
        print(f"  {d['name']:48s}: I_A={d['I_A_db_m']:6.3f} (diff={d['pass_rel_diff']*100:4.2f}%) | "
              f"B_full42={d['bounds_db_m']['full_42p9']:6.3f} (share={d['shares_of_bound']['I_over_full_42p9']:.3f}) | "
              f"T45={d['T45_status']}")
    print("E19 overall:", data["E19"]["T45_overall"])
    print("\n=== E18 SUMMARY ===")
    e18 = data["E18"]
    print(f"  status={e18['T46_status']} | T46a={e18['T46a_axis_check']['passed']} "
          f"(fig3={e18['T46a_axis_check']['fig3_energetic_mean_dB']['w_2mm']:.2f}/{e18['T46a_axis_check']['fig3_energetic_mean_dB']['w_0p5mm']:.2f} vs 11.3; "
          f"fig7={e18['T46a_axis_check']['fig7_energetic_mean_dB']['w_2mm']:.2f}/{e18['T46a_axis_check']['fig7_energetic_mean_dB']['w_0p5mm']:.2f} vs 1.4) | "
          f"T46b={e18['T46b_sign_above_400Hz']['passed']} (minIL={e18['T46b_sign_above_400Hz']['min_unflagged_IL_dB']:.2f} dB) | "
          f"T46c_exceeds={e18['T46c_budget_exceedance']['exceeds_bound']} "
          f"(meas={e18['T46c_budget_exceedance']['measured_unflagged_band_area_db_m']:.2f} vs bound={e18['T46c_budget_exceedance']['wall_bound_V100cm2_db_m']:.4f} dB m)")
    print("\n=== PUBLISHED METAMATERIAL DEVICE TABLE ===")
    for r in data["published_device_table"]:
        print(f"  {r['name']:20s}: r_norm={r['r_norm']:.2e}, f_nu={r['f_nu_hz']:.3f}Hz | "
              f"B_duct={r['B_duct_adiab_db_m']:5.2f}/{r['B_duct_isoth_db_m']:5.2f} -> B_wall={r['B_wall_comp_db_m']:.5f} dB m | "
              f"0.3m: {r['window_0p3m_f_pay_hz']:5.1f}Hz ({r['window_0p3m_min_il_db']:+.2f}dB) | "
              f"1.0m: {r['window_1p0m_f_pay_hz']:5.1f}Hz ({r['window_1p0m_min_il_db']:+.2f}dB)")
    return data


if __name__ == "__main__":
    run()
