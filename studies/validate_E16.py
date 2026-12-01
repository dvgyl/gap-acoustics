"""Validation E16 and E17: the budget law against published measurements.

E16: Qu et al. 2026 measured |T|^2 of three resonators in a duct of 3 cm diameter
(a foam liner, a Helmholtz resonator, a Fano resonator), 100 to 6680 Hz. The empty duct
transmits fully, so the insertion loss of a device is its TL = -10 log10 |T|^2.
E17: the wall case. No usable published data set was found (data/E17.yaml).

The law for a duct (A = duct area S0, flow resistance r = 0, Z_inf = rho0 c0 / A):

    integral of IL d(lambda) = B = (20 / ln 10) (pi^2 / 2) [kappa V / A + L (rho_eff(0)/rho0 - 1)]

V is the added cavity volume, L the sample length. kappa = 1 for an adiabatic cavity
(42.9 dB m x V/A) and kappa = gamma for an isothermal one (60.0 dB m x V/A, the true
zero-frequency value). The second term is the series inertance of a narrowed channel.

Tests, fixed before the comparison (no parameter is fitted):
- T32a (each device): the measured band integral is not above 60.0 dB m x V/A plus 10 %.
- T32b (each device): the measured band integral is not above 42.9 dB m x V/A plus 10 %
  (the audio-band, adiabatic bound).
- T33 (E17): stored as "no published test", with the reasons (keys no_published_test, verdict).
Added after the data were seen, labelled post hoc: T32c, the band integral against the full
law with the inertance term, with the static values that the paper states.

Run from the project folder: python studies/validate_E16.py
"""
from __future__ import annotations

import numpy as np

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
from gap_acoustics.air import GAMMA  # noqa: E402
from gap_acoustics.budget import DB_PER_NEPER  # noqa: E402

NAME = "validate_E16"
DEVICES = ("foam", "helmholtz", "fano")
TOLERANCE = 0.10                       # T32: bound plus 10 %
CEILINGS_DB = (30.0, 40.0, 50.0, 60.0)  # sensitivity of the TL ceiling
T2_FLOOR = 1e-12                       # only to avoid log(0); the ceiling acts first
MATCH_HZ = 10.0                        # pass A and B points are the same if closer (grid step 30 Hz)
PRE_ADIABATIC = DB_PER_NEPER * np.pi ** 2 / 2    # 42.86 dB m per (V/A)
PRE_ISOTHERMAL = GAMMA * PRE_ADIABATIC            # 60.00 dB m per (V/A)


# ---------------------------------------------------------------- law
def law_budget(volume_over_area, length=0.0, rho_ratio=1.0, kappa=1.0):
    """B (dB m) of a duct insert: (20/ln 10)(pi^2/2)[kappa V/A + L (rho_eff(0)/rho0 - 1)]."""
    return float(PRE_ADIABATIC * (kappa * volume_over_area + length * (rho_ratio - 1.0)))


def law_budget_from_xi(xi0, length):
    """The same law in the variables of Qu et al.: xi(0) = K0/Keff(0) + rho_eff(0)/rho0, adiabatic.

    The empty duct has xi(0) = 2; only the excess over it is a budget.
    """
    return float(PRE_ADIABATIC * length * (xi0 - 2.0))


# ---------------------------------------------------------------- integrals
def integral_over_wavelength(lam, tl):
    """Trapezoidal integral of TL over the wavelength, dB m. Points are sorted by wavelength."""
    lam, tl = np.asarray(lam, float), np.asarray(tl, float)
    o = np.argsort(lam)
    return float(np.trapezoid(tl[o], lam[o]))


def tl_from_t2(t2, ceiling=None):
    tl = -10.0 * np.log10(np.maximum(np.asarray(t2, float), T2_FLOOR))
    return tl if ceiling is None else np.minimum(tl, ceiling)


def low_frequency_part(f, tl, c0, n=4):
    """Estimate of the integral from 0 Hz to the first point f1, dB m.

    At low frequency TL = a f^2 for a duct insert, so the integral from 0 to f1 over the
    wavelength is a c0 f1 = TL(f1) lambda(f1). a is a least-squares fit to the first n points.
    """
    f, tl = np.asarray(f, float), np.asarray(tl, float)
    o = np.argsort(f)[:n]
    a = float(np.sum(tl[o] * f[o] ** 2) / np.sum(f[o] ** 4))
    return dict(a_dB_per_Hz2=a, f1_Hz=float(f[o][0]), integral_dB_m=a * c0 * float(f[o][0]),
                fit_rms_dB=float(np.sqrt(np.mean((a * f[o] ** 2 - tl[o]) ** 2))))


# ---------------------------------------------------------------- data
def load_device(name, device, cols):
    rows = [r for r in V.load_csv(name) if r["device"] == device]
    return {c: np.array([r[c] for r in rows], float) for c in cols}


def device_data(dev, c0, length):
    a = load_device("E16_fig3d.csv", dev, ("f_Hz", "T2"))
    b = load_device("E16_figS12.csv", dev, ("L_over_lambda", "TL_dB", "above_frame"))
    c = load_device("E16_figS13.csv", dev, ("f_Hz", "T2"))
    s = load_device("E16_fig3d_sim.csv", dev, ("f_Hz", "T2"))
    a["lam"] = c0 / a["f_Hz"]
    b["lam"] = length / b["L_over_lambda"]
    b["f_Hz"] = c0 / b["lam"]              # only to apply the same band; the integral needs no c0
    c["lam"] = c0 / c["f_Hz"]
    s["lam"] = c0 / s["f_Hz"]
    return a, b, c, s


def band_mask(f, band):
    return (f >= band[0] - 1.0) & (f <= band[1] + 1.0)


def pass_difference(a, b):
    """TL of pass A minus TL of pass B at the same points (matched by frequency), TL < 35 dB."""
    d = []
    for i, f in enumerate(a["f_Hz"]):
        j = int(np.argmin(np.abs(b["f_Hz"] - f)))
        tla = float(tl_from_t2(a["T2"][i]))
        if abs(b["f_Hz"][j] - f) < MATCH_HZ and b["TL_dB"][j] < 35.0 and tla < 35.0:
            d.append(tla - b["TL_dB"][j])
    out = V.digitizing_error(d, np.zeros(len(d)))
    out["rule"] = f"points matched by frequency (within {MATCH_HZ:g} Hz), both TL below 35 dB"
    return out


# ---------------------------------------------------------------- study
def study_device(dev, meta, geo, band):
    c0, length = geo["c0_m_s"], geo["sample_length_m"]
    area = np.pi * geo["duct_diameter_m"] ** 2 / 4
    a, b, c, s = device_data(dev, c0, length)
    vol = meta["added_volume_m3"]
    vol_source = "stated"
    if vol is None:
        vol = (meta["K0_over_Keff0"] - 1.0) * area * length
        vol_source = "derived: (K0/Keff(0) - 1) S0 L"
    voa = vol / area
    ceiling = 40.0

    def band_integrals(p, tl_of):
        m = band_mask(p["f_Hz"], band)
        return {f"{cl:g}dB": integral_over_wavelength(p["lam"][m], tl_of(p, cl)[m]) for cl in CEILINGS_DB}

    ia = band_integrals(a, lambda p, cl: tl_from_t2(p["T2"], cl))
    ib = band_integrals(b, lambda p, cl: np.minimum(p["TL_dB"], cl))
    ic = band_integrals(c, lambda p, cl: tl_from_t2(p["T2"], cl))
    key = f"{ceiling:g}dB"
    full_a = integral_over_wavelength(a["lam"], tl_from_t2(a["T2"], ceiling))   # all points, to 6680 Hz
    i_meas = ia[key]

    bounds = dict(
        adiabatic_42p9_V_over_A=law_budget(voa),
        isothermal_60p0_V_over_A=law_budget(voa, kappa=GAMMA),
        law_with_inertance_adiabatic=law_budget(voa, length, meta["rho_eff0_over_rho0"]),
        law_with_inertance_isothermal=law_budget(voa, length, meta["rho_eff0_over_rho0"], kappa=GAMMA),
        law_from_xi0_theory=law_budget_from_xi(meta["xi0_theory"], length),
        law_from_xi0_simulated=law_budget_from_xi(meta["xi0_simulated"], length),
    )
    # the bound of the full law for the process that the paper states for this device
    kappa = GAMMA if meta["process"] == "isothermal" else 1.0
    bounds["law_with_inertance_stated_process"] = law_budget(voa, length, meta["rho_eff0_over_rho0"], kappa)
    shares = {k: i_meas / v for k, v in bounds.items()}

    # context: below the band (measured TL ~ f^2) and the authors' simulation
    low = low_frequency_part(a["f_Hz"], tl_from_t2(a["T2"]), c0)
    ms = band_mask(s["f_Hz"], band)
    sim_tl = tl_from_t2(s["T2"], ceiling)
    sim_low = low_frequency_part(s["f_Hz"], tl_from_t2(s["T2"]), c0)
    sim = dict(band_integral_dB_m=integral_over_wavelength(s["lam"][ms], sim_tl[ms]),
               below_band_integral_dB_m=integral_over_wavelength(s["lam"][s["f_Hz"] <= band[0] + 1.0],
                                                                 sim_tl[s["f_Hz"] <= band[0] + 1.0])
               + sim_low["integral_dB_m"],
               lowest_f_Hz=float(s["f_Hz"].min()), highest_f_Hz=float(s["f_Hz"].max()))
    sim["to_highest_f_dB_m"] = sim["band_integral_dB_m"] + sim["below_band_integral_dB_m"]
    sim["band_share_of_0_to_highest_f"] = sim["band_integral_dB_m"] / sim["to_highest_f_dB_m"]

    porosity = meta.get("foam_porosity")
    sens = dict(
        tl_ceiling=dict(pass_A=ia, pass_B=ib, check_C=ic),
        to_6680Hz_all_points_dB_m=full_a,
        c0_pm1pct_dB_m=[i_meas * 0.99, i_meas * 1.01],
    )
    if porosity is not None:
        sens["fluid_volume_porosity"] = dict(porosity=porosity,
                                             isothermal_60p0_V_over_A=law_budget(voa * porosity, kappa=GAMMA),
                                             share=i_meas / law_budget(voa * porosity, kappa=GAMMA))
    print(f"E16 {dev:9s} V/A={voa:.4f} m  band integral A {i_meas:.4f}  B {ib[key]:.4f}  C {ic[key]:.4f} dB m | "
          f"42.9 V/A {bounds['adiabatic_42p9_V_over_A']:.3f} ({shares['adiabatic_42p9_V_over_A']:.3f})  "
          f"60.0 V/A {bounds['isothermal_60p0_V_over_A']:.3f} ({shares['isothermal_60p0_V_over_A']:.3f})  "
          f"law {bounds['law_with_inertance_stated_process']:.3f} "
          f"({shares['law_with_inertance_stated_process']:.3f})", flush=True)
    return dict(
        device=dev, label=meta["label"], process_stated=meta["process"],
        added_volume_m3=vol, volume_source=vol_source, duct_area_m2=area, V_over_A_m=voa,
        n_points=dict(pass_A=int(a["f_Hz"].size), pass_B=int(b["TL_dB"].size), check_C=int(c["f_Hz"].size)),
        band_Hz=list(band), tl_ceiling_dB=ceiling,
        band_integral_dB_m=dict(pass_A=i_meas, pass_B=ib[key], check_C=ic[key]),
        digitizing_error_dB_m=dict(A_minus_B=i_meas - ib[key], A_minus_C=i_meas - ic[key],
                                   relative_A_minus_B=(i_meas - ib[key]) / i_meas),
        pointwise_A_minus_B_dB=pass_difference(a, b),
        bounds_dB_m=bounds, share_of_bound=shares,
        below_band=dict(measured_f2_extrapolation=low,
                        band_plus_below_share_of_42p9_V_over_A=(i_meas + low["integral_dB_m"])
                        / bounds["adiabatic_42p9_V_over_A"],
                        band_plus_below_share_of_law_stated_process=(i_meas + low["integral_dB_m"])
                        / bounds["law_with_inertance_stated_process"]),
        simulation_context=sim, sensitivity=sens,
    )


def status(passed):
    return "pass" if passed else "fail"


def main():
    meta = V.load_yaml("E16.yaml")
    e17 = V.load_yaml("E17.yaml")
    geo = meta["geometry"]
    band = meta["experiment"]["band_Hz"]
    res = {dev: study_device(dev, meta["devices"][dev], geo, band) for dev in DEVICES}

    crit = []
    for dev, r in res.items():
        i_meas = r["band_integral_dB_m"]["pass_A"]
        for cid, key, text in (
                ("T32a", "isothermal_60p0_V_over_A", "not above 60.0 dB m x V/A plus 10 % (zero-frequency bound)"),
                ("T32b", "adiabatic_42p9_V_over_A", "not above 42.9 dB m x V/A plus 10 % (audio-band, adiabatic bound)")):
            thr = (1 + TOLERANCE) * r["bounds_dB_m"][key]
            c = V.criterion(f"{cid}-{dev}", f"E16 {r['label']}: band integral of the measured TL {text}",
                            i_meas, thr, i_meas <= thr, share_of_bound=r["share_of_bound"][key],
                            value_passB=r["band_integral_dB_m"]["pass_B"],
                            pass_B=r["band_integral_dB_m"]["pass_B"] <= thr)
            c["status"] = status(c["passed"])
            crit.append(c)
    # post hoc: the full law with the inertance term and the process that the paper states
    post_hoc = []
    for dev, r in res.items():
        i_meas = r["band_integral_dB_m"]["pass_A"]
        thr = (1 + TOLERANCE) * r["bounds_dB_m"]["law_with_inertance_stated_process"]
        c = V.criterion(f"T32c-{dev}", f"E16 {r['label']}, post hoc: band integral not above the full law "
                        "(volume term with the stated process, plus the inertance term) plus 10 %",
                        i_meas, thr, i_meas <= thr,
                        share_of_bound=r["share_of_bound"]["law_with_inertance_stated_process"])
        c["status"] = status(c["passed"])
        c["post_hoc"] = ("Added after T32a failed for the Fano resonator. The law of the plan (section 3.2, "
                         "tau_0) contains the series-inertance term; criteria T32a and T32b keep only V/A.")
        post_hoc.append(c)
    t33 = dict(id="T33", status="no published test", passed=None,
               criterion="E17, wall case: (a) a band below or above the tuned band with IL below -1 dB; "
                         "(b) the sum of IL x band width in wavelength within +-25 % of the gross gain from zero",
               value=None, threshold=None,
               reasons={k: v["reasons"] if "reasons" in v else v.get("note") for k, v in e17["candidates"].items()},
               to_supply_by_a_person=[v["citation"] for v in e17["candidates"].values() if v["usable"] is not False])
    e16b = dict(id="T32-E16b", status="no published test", passed=None, citation=meta["E16b"]["citation"],
                reasons=meta["E16b"]["reasons"])
    t32_all = [c for c in crit if c["id"].startswith("T32")]
    out = dict(
        study=NAME,
        question="Does the integral of the measured insertion loss over the wavelength stay within the budget law, "
                 "for published duct (E16) and wall (E17) measurements?",
        code_version=V.code_version(__file__),
        air=dict(c0_m_s=geo["c0_m_s"], c0_source=geo["c0_source"], gamma=GAMMA,
                 note="The prefactors do not depend on c0; the measured integral is proportional to c0 (+-1 % "
                      "for 15 to 30 degC is in the sensitivity)."),
        inputs=V.inputs("E16.yaml", "E17.yaml", "E16_fig3d.csv", "E16_figS12.csv", "E16_figS13.csv",
                        "E16_fig3d_sim.csv"),
        law=dict(formula="B = (20/ln 10)(pi^2/2)[kappa V/A + L (rho_eff(0)/rho0 - 1)], duct, r = 0",
                 prefactor_adiabatic_dB_m=PRE_ADIABATIC, prefactor_isothermal_dB_m=PRE_ISOTHERMAL,
                 tolerance=TOLERANCE),
        criteria=crit + post_hoc,
        no_published_test=[e16b, t33],
        verdict=dict(
            T32=dict(status=status(all(c["passed"] for c in t32_all)),
                     failed=[c["id"] for c in t32_all if not c["passed"]],
                     post_hoc_full_law=status(all(c["passed"] for c in post_hoc)),
                     E16b="no published test"),
            T33=dict(status="no published test")),
        summary=dict(V.summary(crit + post_hoc), n_fixed_before=len(t32_all),
                     passed_fixed_before=sum(c["passed"] for c in t32_all),
                     post_hoc_passed=sum(c["passed"] for c in post_hoc), post_hoc_n=len(post_hoc),
                     no_published_test=["T32-E16b", "T33"]),
        results=res,
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, crit + post_hoc)
    print(f"[NO TEST] {NAME} T32-E16b: {e16b['status']}\n[NO TEST] {NAME} T33: {t33['status']}")
    return out


if __name__ == "__main__":
    main()
