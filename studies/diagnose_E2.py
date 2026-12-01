"""Diagnosis E2: why the full model misses Gomperts' narrow tubes (Fig. 6).

validate_E2 found that the full model (viscous and thermal wall loss) gives a
minimum transmission loss R_min up to 5.5 dB higher than Gomperts measured for
the tubes of 4.4 and 9.3 mm, and that a viscous-only model fits better. This
study looks for the cause. It changes nothing in the model and fits nothing:
each scale factor below is a diagnostic, and no prediction uses it.

1. Gomperts' own formula (eq. 9 to 11) uses the damping of Ingerslev and
   Nielsen. Their factor 1/sqrt(2) on the wall resistance replaces the correct
   factor 1/2 (the mean of cos^2 over the standing wave). The result is sqrt(2)
   times the viscous loss, within 5 % of the viscous plus thermal loss.
2. Decomposition of each point: full model, Gomperts' eq. 9, his drawn line
   (digitized, data/E2_fig6_lines.csv), his measured point.
3. A scan of the thermal fraction theta (gamma - 1 multiplied by theta). The
   ratio of thermal to viscous loss is a property of air, so a missing thermal
   term would shift the narrow tubes by about the same amount.
4. Other hypotheses for the narrow-tube offset: a receiving noise floor, an
   error in the diameter.
5. An independent test of the thermal boundary layer: the resonance
   frequencies of E1 (Ward et al. 2015) against theta.
6. Sensitivities: temperature, Gomperts' viscosity, Prandtl number, brass wall,
   end correction, Gomperts' room method (diffuse source, microphone on axis),
   and the place of the plug that closed the tube while he measured the incident
   pressure (his Fig. 2 puts it on the source side; the far end is tested).
7. Fig. 7 and its arrow with the full model. These are post-hoc results: the
   stored FAILs of validate_E2 stay, because the viscous-only premise of those
   criteria was wrong (item 1).
8. Gomperts' rule for a hole at an edge or in a corner (3 dB per plane) against
   image mouths in the rigid planes, for the damped holes of the Fig. 7 arrow.

Run from the project folder: python studies/diagnose_E2.py
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, special

try:
    from . import validate_common as V
    from . import validate_E1 as E1
    from . import validate_E2 as E2
except ImportError:
    import validate_common as V
    import validate_E1 as E1
    import validate_E2 as E2

ga = V.ga
from gap_acoustics import air as air_module  # noqa: E402

NAME = "diagnose_E2"
AIR = ga.Air(20.0)
GOMPERTS_NU = 1.56e-5          # m2/s, kinematic viscosity stated by Gomperts (section 2)
L_TUBE = 0.528                 # m
SERIES_D = {"d4.4mm": 4.4e-3, "d9.3mm": 9.3e-3, "d29.4mm": 29.4e-3}
THETAS = np.round(np.arange(-2.0, 1.501, 0.1), 2)
E1_THETAS = np.round(np.arange(0.0, 1.501, 0.25), 2)

# Handbook values for the wall check (order of magnitude only).
BRASS = dict(k_W_mK=109.0, rho_kg_m3=8530.0, c_J_kgK=380.0, wall_mm=1.2)
AIR_CONDUCTIVITY = 0.0257      # W/(m K) at 20 degC
AIR_CP = 1005.0                # J/(kg K)


@dataclass(frozen=True)
class DiagAir(ga.Air):
    """Air with diagnostic scale factors. Never used for a prediction.

    theta     gamma - 1 in the thermal term is multiplied by theta (1 = real air, 0 = viscous only).
    nu_scale  factor on the kinematic viscosity.
    prandtl   Prandtl number of the thermal boundary layer.
    """

    theta: float = 1.0
    nu_scale: float = 1.0
    prandtl: float = air_module.PRANDTL

    @property
    def gamma(self) -> float:
        return 1.0 + self.theta * (air_module.GAMMA - 1.0)

    @property
    def Pr(self) -> float:
        return self.prandtl

    @property
    def nu(self) -> float:
        return self.mu / self.rho0 * self.nu_scale

    def delta_t(self, f):
        return self.delta_v(f) / np.sqrt(self.prandtl)


def stored_validate_E2() -> dict:
    """results/validate_E2.json; the validation runs first if the file is missing."""
    path = V.RESULTS / "validate_E2.json"
    if not path.exists():
        E2.main()
    return json.loads(path.read_text())


# ---------------------------------------------------------------- Gomperts' formula
def gomperts_K(d, n, l=L_TUBE):
    """K = k a at resonance n in Gomperts' formula: l + 2 alpha = n lambda / 2, alpha = pi a / 4."""
    a = d / 2
    return n * np.pi * a / (l + np.pi * a / 2)


def gomperts_eq9(d, K, l=L_TUBE, nu=GOMPERTS_NU, c=AIR.c0):
    """R_min = -10 log10(2 D / K^2) of Gomperts' eq. 9 to 11 (Ingerslev-Nielsen damping).

    R_i / (2 R_rad) = (l + pi a / 2) sqrt(nu) c / (a^3 omega^1.5), D = 1 / (1 + R_i / (2 R_rad))^2.
    """
    a = d / 2
    omega = c * np.asarray(K, float) / a
    ratio = (l + np.pi * a / 2) * np.sqrt(nu) * c / (a**3 * omega**1.5)
    return -10 * np.log10(2 / (1 + ratio) ** 2 / np.asarray(K, float) ** 2)


def loss_factors(air):
    """Equivalent wall resistance at a half-wave resonance, in units of the correct viscous value R' l / 2."""
    thermal = 1.0 + (air.gamma - 1.0) / np.sqrt(air.Pr)
    return dict(viscous_correct=1.0, ingerslev_nielsen=float(np.sqrt(2.0)), viscous_plus_thermal=float(thermal),
                ingerslev_nielsen_over_full=float(np.sqrt(2.0) / thermal),
                note="thin-layer values; Ingerslev-Nielsen use R' l / sqrt(2), the cos^2 mean of the standing "
                     "wave gives R' l / 2, the thermal layer adds (gamma - 1) / sqrt(Pr) of the viscous loss")


# ---------------------------------------------------------------- data
def measured_points():
    out = []
    for r in V.load_csv("E2_fig6.csv"):
        meas = r["Rmin_dB_A"] if np.isfinite(r["Rmin_dB_A"]) else r["Rmin_dB_B"]
        out.append(dict(series=r["series"], n=int(r["n"]), d=SERIES_D[r["series"]], R_meas_dB=float(meas)))
    return out


def drawn_lines():
    """Gomperts' calculated lines of Fig. 6: series -> (logK_A, R_A, logK_B, R_B), sorted."""
    rows = [r for r in V.load_csv("E2_fig6_lines.csv") if r["series"] in SERIES_D]
    out = {}
    for s in SERIES_D:
        sub = sorted((r for r in rows if r["series"] == s), key=lambda r: r["K_A"])
        out[s] = (np.log([r["K_A"] for r in sub]), np.array([r["Rline_dB_A"] for r in sub]),
                  np.log([r["K_B"] for r in sub]), np.array([r["Rline_dB_B"] for r in sub]))
    return out


def line_at(lines, series, K, which="A"):
    lk, R = (lines[series][0], lines[series][1]) if which == "A" else (lines[series][2], lines[series][3])
    x = np.log(K)
    return float(np.interp(x, lk, R)) if lk[0] <= x <= lk[-1] else float("nan")


def dash_dot_check():
    rows = [r for r in V.load_csv("E2_fig6_lines.csv") if r["series"] == "nodamping"]
    return V.errors([r["Rline_dB_A"] for r in rows], [r["Rline_dB_B"] for r in rows])


def model_R(p, air, d=None):
    hole = ga.HoleGap((d or p["d"]) / 2, L_TUBE)
    return E2.rmin(hole, p["n"], air, True)[0]


def series_means(points, key):
    return {s: float(np.mean([p[key] for p in points if p["series"] == s])) for s in SERIES_D}


# ---------------------------------------------------------------- 2. decomposition
def decomposition(points, lines):
    rows = []
    for p in points:
        K = gomperts_K(p["d"], p["n"])
        row = dict(series=p["series"], n=p["n"], K=K, R_meas_dB=p["R_meas_dB"],
                   R_full_dB=model_R(p, AIR), R_viscous_only_dB=model_R(p, ga.Air(20.0, thermal=False)),
                   R_eq9_dB=float(gomperts_eq9(p["d"], K)), R_line_dB=line_at(lines, p["series"], K),
                   R_line_B_dB=line_at(lines, p["series"], K, "B"))
        row["full_minus_eq9"] = row["R_full_dB"] - row["R_eq9_dB"]
        row["eq9_minus_line"] = row["R_eq9_dB"] - row["R_line_dB"]
        row["line_minus_meas"] = row["R_line_dB"] - row["R_meas_dB"]
        row["eq9_minus_meas"] = row["R_eq9_dB"] - row["R_meas_dB"]
        row["full_minus_meas"] = row["R_full_dB"] - row["R_meas_dB"]
        row["viscous_only_minus_meas"] = row["R_viscous_only_dB"] - row["R_meas_dB"]
        rows.append(row)
    summ = {}
    for s in SERIES_D:
        sub = [r for r in rows if r["series"] == s]
        summ[s] = {k: V.errors([r[k] for r in sub], np.zeros(len(sub)))
                   for k in ("full_minus_eq9", "eq9_minus_line", "line_minus_meas", "eq9_minus_meas",
                             "full_minus_meas", "viscous_only_minus_meas")}
        summ[s]["n_eq9_outside_3dB"] = int(sum(abs(r["eq9_minus_meas"]) > 3.0 for r in sub))
        summ[s]["n_line_outside_3dB"] = int(sum(np.isfinite(r["line_minus_meas"]) and abs(r["line_minus_meas"]) > 3.0
                                                for r in sub))
        summ[s]["n_full_outside_3dB"] = int(sum(abs(r["full_minus_meas"]) > 3.0 for r in sub))
    lines = [r for r in rows if np.isfinite(r["R_line_dB"])]
    line_AB = V.digitizing_error([r["R_line_dB"] for r in lines], [r["R_line_B_dB"] for r in lines])
    return dict(points=rows, per_series=summ, line_digitizing_A_minus_B=line_AB,
                axis_check_dash_dot=dash_dot_check())


# ---------------------------------------------------------------- 3. thermal fraction scan
def theta_scan(points):
    table = []
    for th in THETAS:
        air = DiagAir(20.0, theta=float(th))
        res = [model_R(p, air) - p["R_meas_dB"] for p in points]
        means = {s: float(np.mean([r for r, p in zip(res, points) if p["series"] == s])) for s in SERIES_D}
        table.append(dict(theta=float(th), mean_model_minus_meas=means,
                          spread_of_series_means=max(means.values()) - min(means.values()),
                          rms_all=float(np.sqrt(np.mean(np.square(res))))))
    best_rms = min(table, key=lambda t: t["rms_all"])
    best_spread = min(table, key=lambda t: t["spread_of_series_means"])
    at = {float(t["theta"]): t for t in table}
    return dict(table=table, theta_min_rms=best_rms["theta"], theta_min_spread=best_spread["theta"],
                spread_at_theta_1=at[1.0]["spread_of_series_means"], spread_at_theta_0=at[0.0]["spread_of_series_means"],
                min_spread=best_spread["spread_of_series_means"],
                note="diagnostic only; theta multiplies gamma - 1 in the thermal term")


# ---------------------------------------------------------------- 4. other hypotheses
def noise_floor_test(dec):
    """Receiving noise floor common to all tubes at one frequency (same resonance number n).

    From the 4.4 mm excess E (full model minus measured, dB) at each n: N/S_4.4 = 10^(E/10) - 1.
    The same floor N at the 9.3 mm tube, whose signal S_9.3 is larger (model), predicts its excess.
    Coherent pure tones, read at their maximum: E = 20 log10(1 + sqrt(N/S)).
    """
    rows = []
    for n in range(3, 11):
        a = next((r for r in dec["points"] if r["series"] == "d4.4mm" and r["n"] == n), None)
        b = next((r for r in dec["points"] if r["series"] == "d9.3mm" and r["n"] == n), None)
        if a is None or b is None:
            continue
        S_a = 10 ** (-a["R_full_dB"] / 10) * np.pi * (SERIES_D["d4.4mm"] / 2) ** 2
        S_b = 10 ** (-b["R_full_dB"] / 10) * np.pi * (SERIES_D["d9.3mm"] / 2) ** 2
        Ea, Eb = a["full_minus_meas"], b["full_minus_meas"]
        if Ea <= 0:
            continue
        nsr_inc = (10 ** (Ea / 10) - 1) * S_a / S_b
        nsr_coh = ((10 ** (Ea / 20) - 1) ** 2) * S_a / S_b
        rows.append(dict(n=n, excess_4p4_dB=Ea, excess_9p3_measured_dB=Eb,
                         signal_9p3_over_4p4_dB=float(10 * np.log10(S_b / S_a)),
                         excess_9p3_predicted_incoherent_dB=float(10 * np.log10(1 + nsr_inc)),
                         excess_9p3_predicted_coherent_max_dB=float(20 * np.log10(1 + np.sqrt(nsr_coh)))))
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    return dict(rows=rows, mean_excess_9p3_measured_dB=mean("excess_9p3_measured_dB"),
                mean_excess_9p3_predicted_incoherent_dB=mean("excess_9p3_predicted_incoherent_dB"),
                mean_excess_9p3_predicted_coherent_max_dB=mean("excess_9p3_predicted_coherent_max_dB"),
                mean_signal_9p3_over_4p4_dB=mean("signal_9p3_over_4p4_dB"))


def diameter_offset(points):
    """True diameter that makes the full model meet the series mean.

    Gomperts converts the measured level ratio with the nominal radius (his eq. 14), so the
    published R = R_true(a_true) + 20 log10(a_nominal / a_true).
    """
    out = {}
    for s, d0 in SERIES_D.items():
        sub = [p for p in points if p["series"] == s]

        def g(dd):
            d = d0 + dd
            return float(np.mean([model_R(p, AIR, d) + 20 * np.log10(d0 / d) - p["R_meas_dB"] for p in sub]))

        try:
            dd = optimize.brentq(g, -0.3 * d0, 0.4 * d0, xtol=1e-6)
        except ValueError:
            dd = float("nan")
        out[s] = dict(delta_d_mm=dd * 1e3, relative=dd / d0)
    return out


# ---------------------------------------------------------------- 5. E1 against theta
def e1_theta():
    meta = V.load_yaml("E1.yaml")
    rows = []
    for th in E1_THETAS:
        item = dict(theta=float(th))
        for fig in ("fig4", "fig7"):
            c = meta["figures"][fig]["conditions"]
            air = DiagAir(c["air_T_celsius"], theta=float(th))
            data = [r for r in V.load_csv(meta["figures"][fig]["file"]) if r["series"] == "measured"]
            w = np.array([r["w_mm_A"] for r in data]) * 1e-3
            f = np.array([r["f_kHz_A"] for r in data]) * 1e3
            d = c["plate_thickness_mm"] * 1e-3
            if fig == "fig4":
                fm = np.array([E1.single_slit_peak(x, d, air, True) for x in w])
            else:
                fm = np.array([E1.array_peak(x, d, x + c["period_minus_width_mm"] * 1e-3, air, True) for x in w])
            rel = (fm - f) / f
            item[f"{fig}_rms_rel"] = float(np.sqrt(np.mean(rel**2)))
            item[f"{fig}_mean_rel"] = float(rel.mean())
        rows.append(item)
    best = {}
    for fig in ("fig4", "fig7"):
        th = np.array([r["theta"] for r in rows])
        ms = np.array([r[f"{fig}_rms_rel"] ** 2 for r in rows])
        c2, c1, _ = np.polyfit(th, ms, 2)
        best[fig] = float(-c1 / (2 * c2))
    return dict(table=rows, theta_min_rms=best, criterion_rms_rel=0.01,
                note="diagnostic only: E1 measures the slowing of sound in the slit, which the thermal layer "
                     "raises through the same function F_t that gives the thermal loss")


# ---------------------------------------------------------------- 6. sensitivities
def sensitivities(points):
    narrow = [p for p in points if p["series"] in ("d4.4mm", "d9.3mm")]
    base = {p["series"] + str(p["n"]): model_R(p, AIR) for p in narrow}
    cases = {
        "T_15C": ga.Air(15.0), "T_25C": ga.Air(25.0),
        "nu_gomperts_1.56e-5": DiagAir(20.0, nu_scale=GOMPERTS_NU / AIR.nu),
        "Pr_0.713": DiagAir(20.0, prandtl=0.713),
    }
    out = {}
    for name, air in cases.items():
        dR = [model_R(p, air) - base[p["series"] + str(p["n"])] for p in narrow]
        out[name] = dict(mean_change_dB=float(np.mean(dR)), max_abs_change_dB=float(np.max(np.abs(dR))))
    # end correction: Gomperts pi/4 a against 0.8216 a moves f_n by 2 (0.8216 - pi/4) a / (l + 1.64 a)
    a = SERIES_D["d29.4mm"] / 2
    out["end_correction_relative_f_shift_29.4mm"] = float(2 * (0.8216 - np.pi / 4) * a / (L_TUBE + 1.6432 * a))
    # brass wall: a solid of finite effusivity e lowers the thermal term by about e_air / (e_air + e_wall)
    e_air = np.sqrt(AIR_CONDUCTIVITY * AIR.rho0 * AIR_CP)
    e_brass = np.sqrt(BRASS["k_W_mK"] * BRASS["rho_kg_m3"] * BRASS["c_J_kgK"])
    kappa = BRASS["k_W_mK"] / (BRASS["rho_kg_m3"] * BRASS["c_J_kgK"])
    out["brass_wall"] = dict(effusivity_air=float(e_air), effusivity_brass=float(e_brass),
                             thermal_term_reduction=float(e_air / (e_air + e_brass)),
                             thermal_depth_in_brass_mm_at_300Hz=float(np.sqrt(2 * kappa / (2 * np.pi * 300)) * 1e3),
                             wall_mm=BRASS["wall_mm"])
    return out


def room_method_check():
    """Gomperts' set-up: diffuse field at the source side, one microphone on the axis at the receiving side.

    drive: mean-square blocked pressure averaged over the mouth in a diffuse field, over its value at a
           point, = mean of sin(k r)/(k r) over pairs of points of the disc;
    axis:  true radiated power over the power estimated from the on-axis pressure with a hemisphere,
           = R1(2ka) / ((ka)^2 / 2), R1(x) = 1 - 2 J1(x) / x.
    Gomperts' eq. 14 gives the normal-incidence q exactly when drive / axis = 1.
    """
    rows = []
    for K in (0.1, 0.3, 0.5, 0.84):
        def pdf(r):    # distance between two random points in a unit disc
            return 4 * r / np.pi * (np.arccos(r / 2) - r / 2 * np.sqrt(1 - r**2 / 4))
        drive = integrate.quad(lambda r: pdf(r) * np.sinc(K * r / np.pi), 0, 2, limit=200)[0]
        x = 2 * K
        axis = (1 - 2 * special.j1(x) / x) / (K**2 / 2)
        rows.append(dict(K=K, drive_ratio=drive, power_ratio_axis=float(axis), drive_over_axis=float(drive / axis)))
    return rows


def corner_factor():
    """Diffuse-field gain of a hole at an edge or in a corner, against Gomperts' rule (3 dB per plane).

    Image mouths in the rigid planes (radiation.disc_impedance_near_planes, hole touching the
    planes) on both sides of the wall, and the channel form A_leak = (4 pi / k^2) 4 R1 R2 |Y21|^2
    at the first resonance. Geometry of the Fig. 7 arrow: l = 22 cm, the two digitized tips.
    """
    from gap_acoustics import network, radiation

    stored = stored_validate_E2()["results"]["arrow"]
    l = 0.22
    out = []
    for case in ("middle", "corner"):
        a = stored[case]["tip_d_mm_A"] * 1e-3 / 2
        hole = ga.HoleGap(a, l)

        def leak(f, dist, lossy=True):
            T = network.gap_matrix(hole, f, 0.0, AIR, lossy)
            z = radiation.disc_impedance_near_planes(a, f, AIR, dist)
            y = 1.0 / (T[0, 0] * z + T[0, 1] + z * (T[1, 0] * z + T[1, 1]))
            return float(4 * np.pi / AIR.k(f) ** 2 * 4 * z.real**2 * abs(y) ** 2)

        f1 = AIR.c0 / (2 * (l + 2 * 0.8216 * a))
        row = dict(tip=case, d_mm=2 * a * 1e3)
        for label, dist in (("mid", ()), ("edge", (a,)), ("corner", (a, a))):
            fs = np.linspace(0.85 * f1, 1.05 * f1, 801)
            row[f"peak_leak_{label}_m2"] = max(leak(f, dist) for f in fs)
            row[f"peak_leak_{label}_lossless_m2"] = max(leak(f, dist, False) for f in fs)
        for label in ("edge", "corner"):
            row[f"gain_{label}_dB"] = float(10 * np.log10(row[f"peak_leak_{label}_m2"] / row["peak_leak_mid_m2"]))
            row[f"gain_{label}_lossless_dB"] = float(10 * np.log10(row[f"peak_leak_{label}_lossless_m2"]
                                                                  / row["peak_leak_mid_lossless_m2"]))
        row["gomperts_rule_gain_edge_dB"] = 3.0
        row["gomperts_rule_gain_corner_dB"] = 6.0
        out.append(row)
    return out


def plug_check(dec):
    """Where was the plaster plug while Gomperts measured the incident pressure p_w?

    His Fig. 2 marks gypsum (plaster) at the wall of the reverberation room and plasticine at the
    wall of the anechoic room, so the plug closed the source-side mouth and p_w is the blocked
    pressure. This function tests the other reading of the text: a plug at the far end. Then the
    pressure at the open mouth is p_blocked Z_in / (Z_in + Z_rad), with Z_in = A / C of the tube
    closed at the far end, and the level error of p_w at each resonance of Fig. 6 (frequency of the
    full model) is 20 log10 |Z_in / (Z_in + Z_rad)|. A large error for the wide tube, whose data
    agree with both calculations, rules that reading out.
    """
    from gap_acoustics import network, radiation

    out = {}
    for s, d in SERIES_D.items():
        errs = []
        for p in measured_points():
            if p["series"] != s:
                continue
            hole = ga.HoleGap(d / 2, L_TUBE)
            f = E2.rmin(hole, p["n"], AIR, True)[1]
            T = network.gap_matrix(hole, f, 0.0, AIR, True)
            zin = T[0, 0] / T[1, 0]
            zr = radiation.disc_impedance(d / 2, f, AIR)
            errs.append(float(20 * np.log10(abs(zin / (zin + zr)))))
        out[s] = dict(max_abs_dB=float(np.max(np.abs(errs))), mean_dB=float(np.mean(errs)))
    return out


# ---------------------------------------------------------------- 7. Fig. 7 post hoc
def fig7_posthoc():
    stored = stored_validate_E2()
    r7 = stored["results"]["fig7"]
    ar = stored["results"]["arrow"]
    pts = V.load_csv("E2_fig7.csv")
    eq9 = [float(gomperts_eq9(r["d_cm_A"] * 1e-2, gomperts_K(r["d_cm_A"] * 1e-2, 1, r["l_cm_A"] * 1e-2),
                              r["l_cm_A"] * 1e-2)) for r in pts]
    eq9_err = V.errors(eq9, [r["R_contour_dB"] for r in pts])
    reason = ("post hoc: validate_E2 set the Fig. 7 criteria on the viscous-only model before the run. "
              "Gomperts' eq. 9 uses the Ingerslev-Nielsen damping, which is within 5 % of the viscous plus "
              "thermal loss (results.ingerslev_nielsen), so the full model is the right model for his graph. "
              "The stored FAILs of validate_E2 stay.")
    crit = [V.criterion("E2-fig7-contours-full-posthoc", "POST HOC: Fig. 7, full model reproduces the contours, "
                        "mean absolute difference <= 1 dB", r7["errors_full"]["mae"], 1.0,
                        r7["errors_full"]["mae"] <= 1.0, post_hoc=True, reason=reason,
                        gomperts_eq9_vs_digitized_mae=eq9_err["mae"])]
    for case in ("middle", "corner"):
        v = ar[case]["deltaR_at_tip_full_dB"]
        crit.append(V.criterion(f"E2-fig7-arrow-{case}-full-posthoc", f"POST HOC: Fig. 7 arrow ({case}), Delta R "
                                "of the full model at the digitized tip within 1 dB of 1 dB", v, [0.0, 2.0],
                                abs(v - 1.0) <= 1.0, post_hoc=True, reason=reason,
                                dangerous_d_mm_full=ar[case]["dangerous_d_full_mm"],
                                tip_d_mm=ar[case]["tip_d_mm_A"]))
    return dict(gomperts_eq9_vs_digitized=eq9_err, full_model=r7["errors_full"],
                viscous_only=r7["errors_viscous_only"]), crit


# ---------------------------------------------------------------- main
def main():
    points = measured_points()
    lines = drawn_lines()
    dec = decomposition(points, lines)
    scan = theta_scan(points)
    noise = noise_floor_test(dec)
    diam = diameter_offset(points)
    e1 = e1_theta()
    sens = sensitivities(points)
    method = room_method_check()
    f7, crit = fig7_posthoc()
    corner = corner_factor()
    plug = plug_check(dec)
    ps = dec["per_series"]
    findings = dict(
        ingerslev_nielsen_over_full=loss_factors(AIR)["ingerslev_nielsen_over_full"],
        line_minus_meas_mean_dB={s: ps[s]["line_minus_meas"]["mean"] for s in SERIES_D},
        line_minus_meas_max_abs_dB={s: ps[s]["line_minus_meas"]["max_abs"] for s in SERIES_D},
        eq9_minus_meas_max_abs_dB={s: ps[s]["eq9_minus_meas"]["max_abs"] for s in SERIES_D},
        full_minus_eq9_mean_dB={s: ps[s]["full_minus_eq9"]["mean"] for s in SERIES_D},
        eq9_minus_line_mean_dB={s: ps[s]["eq9_minus_line"]["mean"] for s in SERIES_D},
        full_minus_meas_mean_dB={s: ps[s]["full_minus_meas"]["mean"] for s in SERIES_D},
        viscous_only_minus_meas_mean_dB={s: ps[s]["viscous_only_minus_meas"]["mean"] for s in SERIES_D},
        theta_min_spread=scan["theta_min_spread"], min_spread_dB=scan["min_spread"],
        spread_theta_1_dB=scan["spread_at_theta_1"], spread_theta_0_dB=scan["spread_at_theta_0"],
        e1_rms_theta_1=next(r for r in e1["table"] if r["theta"] == 1.0),
        e1_rms_theta_0=next(r for r in e1["table"] if r["theta"] == 0.0),
        e1_theta_min_rms=e1["theta_min_rms"],
        noise_floor_9p3_predicted_dB=noise["mean_excess_9p3_predicted_incoherent_dB"],
        noise_floor_9p3_predicted_coherent_dB=noise["mean_excess_9p3_predicted_coherent_max_dB"],
        noise_floor_9p3_measured_dB=noise["mean_excess_9p3_measured_dB"],
        diameter_offset_mm={s: diam[s]["delta_d_mm"] for s in SERIES_D},
        far_end_plug_error_max_abs_dB={k: v["max_abs_dB"] for k, v in plug.items()},
        corner_gain_dB={r["tip"]: dict(edge=r["gain_edge_dB"], corner=r["gain_corner_dB"],
                                       corner_lossless=r["gain_corner_lossless_dB"]) for r in corner},
    )
    out = dict(
        study=NAME,
        question="Why does the full model over-predict R_min of Gomperts' narrow tubes, and is the thermal "
                 "wall loss at fault?",
        code_version=V.code_version(__file__),
        air=AIR.as_dict(),
        inputs=V.inputs("E2.yaml", "E2_fig6.csv", "E2_fig6_lines.csv", "E2_fig7.csv", "E1.yaml", "E1_fig4.csv",
                        "E1_fig7.csv"),
        constants=dict(gomperts_nu=GOMPERTS_NU, tube_length_m=L_TUBE, brass=BRASS),
        findings=findings,
        criteria_post_hoc=crit,
        summary_post_hoc=V.summary(crit),
        results=dict(ingerslev_nielsen=loss_factors(AIR), decomposition=dec, theta_scan=scan,
                     noise_floor_test=noise, diameter_offset=diam, e1_theta=e1, sensitivities=sens,
                     room_method=method, plug=plug, fig7=f7, corner_factor=corner),
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, crit)
    for k, v in findings.items():
        print(f"{k}: {v}")
    return out


run = main

if __name__ == "__main__":
    main()
