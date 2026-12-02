"""Write paper/numbers_extra.tex and paper/device_table.tex from results/*.json.

Run from the project root: python paper/make_tables.py
numbers.tex belongs to make_figures.py. This script adds the values that main.tex
needs and numbers.tex does not hold. No value is typed by hand.
The finite-band values come from results/finite_band/*.json.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent / "results"

# The hexagonal array that the text quotes as the meter-scale example.
METER_SCALE_N = 127

SHORT_NAMES = {
    "Qu 2026 Helmholtz": r"Helmholtz \cite{Qu2026}",
    "Qu 2026 Fano": r"Fano \cite{Qu2026}",
    "Lloyd 2026 Annular": r"Annular \cite{Lloyd2026}",
    "Dong 2021 16-Res": r"Hybrid-16 \cite{Dong2021}",
    "Dong 2021 64-Res": r"Hybrid-64 \cite{Dong2021}",
    "Wang 2021 4-Unit": r"Coiled \cite{Wang2021}",
    "Jimenez 2017 RTA": r"Rainbow \cite{Jimenez2017SR}",
    "Zhang 2025 VCMU": r"Composite \cite{Zhang2025}",
}


def load(name):
    return json.loads((RESULTS / name).read_text())


def sci(value, digits=1):
    """LaTeX form of value as m x 10^e."""
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / 10 ** exponent
    return f"{mantissa:.{digits}f}\\times10^{{{exponent}}}"


def sci_up(value, digits=1):
    """LaTeX form of |value| as m x 10^e, with the mantissa rounded up."""
    exponent = math.floor(math.log10(abs(value)))
    mantissa = math.ceil(abs(value) / 10 ** exponent * 10 ** digits) / 10 ** digits
    return f"{mantissa:.{digits}f}\\times10^{{{exponent}}}"


def floor_to(value, digits):
    """Round value down, so that an 'at least' statement stays true."""
    return f"{math.floor(value * 10 ** digits) / 10 ** digits:.{digits}f}"


def finite_band_macros():
    """Macros for the finite-band, nested-domain, array-size, and limit results."""
    def fb(name):
        return load(f"finite_band/{name}.json")

    domain = max((r for r in fb("r1_domain") if r["n"] == 1), key=lambda r: r["refine"])

    field = fb("r1_field")
    three = field["3"]["bands"][0]
    f1, f2 = three["band_hz"]
    c0 = fb("r2_arrays")["air"]["c0"]
    band_width_m = c0 * (1 / f1 - 1 / f2)
    zeros = {n: field[n]["zeros_hz"][0][0] for n in ("2", "3")}

    strict = fb("r2_strict_band")
    num, den = map(int, strict["certified_inverse_gain_less_than"].split("/"))
    assert strict["inverse_gain_upper_rounded_up"] < num / den
    assert strict["band_hz"] == [f1, f2]

    window = fb("r2_window")
    assert window["band_hz"] == [f1, f2]

    cross = fb("r2_array_crossover")
    rows = cross["rows"]
    mid = next(r for r in rows if r["n"] == METER_SCALE_N)
    mid_band = next(g for g in fb("r2_arrays")["geometry"] if g["n"] == mid["n"])["subband"][1]
    half = {c["observable"]: c["first_at_or_above"] for c in cross["first_crossings"]
            if c["denominator"] == "periodic_audio"}
    below, above = [r for r in rows if r["D"] <= 1.0][-1], [r for r in rows if r["D"] > 1.0][0]
    arch_share = below["audio_percent"][1] + (above["audio_percent"][1] - below["audio_percent"][1]) * (
        1.0 - below["D"]) / (above["D"] - below["D"])
    solver_err = max(max(r["direct_vs_fft_max_db"]) for r in fb("r2_solver_check"))

    limits = fb("r1_limits")
    peaks = [r for r in limits["networks"]["weak_peak"] if r["storage_s"] >= 0.1]
    slit = limits["slit"]["resistive"][0]

    return {
        "DomStaticGain": f"{domain['static_gain_db']:.5f}",
        "DomCertGain": f"{domain['certified_gain_db']:.5f}",
        "DomCertPct": f"{domain['certified_gain_db'] / domain['static_gain_db'] * 100:.0f}",
        "BandLoHz": f"{f1}",
        "BandHiHz": f"{f2}",
        "BandThreeUpper": f"{three['power_upper']:.4f}",
        "BandThreeDirect": f"{three['power_direct']:.4f}",
        "BandThreePeak": floor_to(-three["power_upper"] / band_width_m, 2),
        "BandThreeErr": sci_up(three["power_error"], 0),
        "ZeroTwoHz": f"{zeros['2']:.0f}",
        "ZeroThreeHz": f"{zeros['3']:.0f}",
        "BandStrictGain": f"{num / den:.3f}",
        "BandStrictDb": floor_to(-20 * math.log10(num / den), 2),
        "BandStrictIntervals": f"{strict['num_intervals']}",
        "BandBranchRes": f"{strict['sufficient_branch_resistance_normalized']}",
        "BandFemArea": f"{window['quadrature'][-1]['area'][1]:.4f}",
        "ArrNmax": f"{rows[-1]['n']}",
        "ArrDmax": f"{rows[-1]['D']:.2f}",
        "ArrMidN": f"{mid['n']}",
        "ArrMidD": f"{mid['D']:.2f}",
        "ArrMidFluxPct": f"{mid['audio_percent'][0]:.1f}",
        "ArrMidPowerPct": f"{mid['audio_percent'][1]:.1f}",
        "ArrMidBand": f"{mid_band:.3f}",
        "ArrHalfPowerN": f"{half['power']['n']}",
        "ArrHalfPowerD": f"{half['power']['D']:.2f}",
        "ArrHalfFluxN": f"{half['flux']['n']}",
        "ArrHalfFluxD": f"{half['flux']['D']:.2f}",
        "ArrArchMaxPct": f"{math.ceil(arch_share)}",
        "ArrSolverErr": sci_up(solver_err, 0),
        "ExtSignedMax": sci_up(max(abs(row[1]) for row in fb("r1_exterior")["shells"])),
        "LimStopFloor": floor_to(min(r["min_band_db"] for r in peaks), 1),
        "LimPeakHi": f"{max(-r['minimum_db'] for r in peaks):.2f}",
        "LimPeakLo": f"{min(-r['minimum_db'] for r in peaks):.4f}",
        "SlitFpPred": f"{slit['prediction']:.4f}",
        "SlitFpQuad": f"{slit['cutoffs'][-1]['regularized']:.4f}",
    }


def device_rows(table):
    rows = []
    for r in table:
        rows.append(" & ".join([
            SHORT_NAMES[r["name"]],
            f"{r['r_norm'] * 1e5:.2f}",
            f"{r['B_duct_isoth_db_m']:.2f}",
            f"{r['B_wall_comp_db_m'] * 1e4:.2f}",
            f"{r['window_0p3m_f_pay_hz']:.0f}/{r['window_1p0m_f_pay_hz']:.0f}",
            f"${r['window_0p3m_min_il_db']:.1f}$/${r['window_1p0m_min_il_db']:.1f}$",
        ]) + r" \\")
    return rows


def main():
    fwc = load("finite_window_collapse.json")
    dev = load("validate_devices.json")
    e16 = load("validate_E16.json")
    data = fwc["data"]
    air = fwc["air"]
    table = dev["data"]["published_device_table"]
    e19 = dev["data"]["E19"]

    def wide(n, setting):
        return [r for r in data["wideband_ideal"]
                if r["n"] == n and r["setting"] == setting and r["mesh_refine"] == 1.0][0]

    cell = fwc["inputs"]["windows"][0]["cells"][0]
    duct = data["fields"]["duct"]
    tau_err = max(abs(duct[k]["phase"][0]["phase_delay_s"] / duct[k]["tau_s"] - 1) for k in ("bare", "loaded"))
    res = data["reservoir"]
    fine = res[-1]["bare_loaded"][0]
    f_nu = fine["r_total_pa_s_m3"] / (2 * math.pi * fine["inertance_kg_m4"])
    z_inf = air["rho0"] * air["c0"] / (math.pi * cell["outer"] ** 2)
    discs = {d["n"]: d for d in data["discs"]}
    checks = {c["quality"]: c for c in data["payback_parameter_checks"] if c["depth_m"] == 0.025}
    rows_pb = data["payback"]["rows"]
    visc = data["wideband_thermoviscous_duct"]
    lap = data["laplace"][-1]
    wall1 = wide(1, "wall")
    cuts = wall1["cutoff_integrals_db_m"]
    wang = [d for d in e19["devices"] if d["T45_status"] == "fail"]
    wang_shares = [d["shares_of_bound"]["I_over_full_42p9"] for d in wang]
    crit = {c["id"]: c for c in e16["criteria"]}

    arch = [r for r in rows_pb if 0.1 <= r[0] <= 0.6]
    res_pair = res[-1]["bare_loaded"]

    macros = {
        "PaybackArchAmin": f"{min(r[0] for r in arch):.2f}",
        "PaybackArchAmax": f"{max(r[0] for r in arch):.2f}",
        "PaybackArchFmin": f"{min(r[2] for r in arch):.0f}",
        "PaybackArchFmax": f"{max(r[2] for r in arch):.0f}",
        "ResDeltaRPct": f"{abs(res_pair[1]['r_total_pa_s_m3'] / res_pair[0]['r_total_pa_s_m3'] - 1) * 100:.2f}",
        "ResRnormInverse": sci(2 * z_inf / fine["r_total_pa_s_m3"], 0),
        "FemDeltaKPct": f"{abs(lap['loaded_m'] / lap['bare_m'] - 1) * 100:.2f}",
        "FemBoreRadiusMm": f"{cell['outer'] * 1e3:.0f}",
        "FemDepthMm": f"{fwc['inputs']['windows'][0]['depth'] * 1e3:.0f}",
        "FemNeckMm": f"{cell['neck_width'] * 1e3:.0f}",
        "FemChamberDepthMm": f"{cell['chamber_depth'] * 1e3:.0f}",
        "FemChamberWidthMm": f"{cell['chamber_width'] * 1e3:.0f}",
        "FemVolumeCc": f"{wide(1, 'duct')['adiabatic_volume_term_db_m'] / 42.86314729961156 * math.pi * cell['outer'] ** 2 * 1e6:.1f}",
        "FemFmaxKhz": f"{wall1['f_hz_range'][1] / 1e3:.0f}",
        "NOneWallCutoffSpread": f"{max(abs(v) for v in cuts.values()):.3f}",
        "NOneWallStaticIL": f"{lap['static_il_db']:.3f}",
        "NOneWallStaticPred": f"{lap['s6_static_term_db_m']:.4f}",
        "NOneWallGain": f"{wall1['normalized']['gain_db_m']:.2f}",
        "NTwoDuctInt": f"{wide(2, 'duct')['normalized']['integral_db_m']:.3f}",
        "NTwoDuctPred": f"{wide(2, 'duct')['adiabatic_volume_term_db_m']:.3f}",
        "NThreeDuctInt": f"{wide(3, 'duct')['normalized']['integral_db_m']:.3f}",
        "NThreeDuctPred": f"{wide(3, 'duct')['adiabatic_volume_term_db_m']:.3f}",
        "FieldTauRelErr": sci(tau_err),
        "ViscDuctIntCoarse": f"{visc[0]['discrete_integral']['integral_db_m']:.2f}",
        "ViscDuctAudio": f"{visc[-1]['discrete_integral']['audio_db_m']:.2f}",
        "ResR": f"{fine['r_total_pa_s_m3']:.1f}",
        "ResLeff": f"{fine['inertance_kg_m4']:.0f}",
        "ResRnorm": sci(fine["r_total_pa_s_m3"] / (2 * z_inf)),
        "ResLambdaNuKm": f"{air['c0'] / f_nu / 1e3:.1f}",
        "ResBwallFullMin": f"{min(r['normalized_static_term_db_m'] for r in res):.1f}",
        "ResBwallFullMax": f"{max(r['normalized_static_term_db_m'] for r in res):.1f}",
        "DiscSevenRedPct": f"{discs[7]['audio_reduction_vs_periodic_audio_pct']:.1f}",
        "DiscNineteenRedPct": f"{discs[19]['audio_reduction_vs_periodic_audio_pct']:.1f}",
        "DiscFullAxisMax": sci(max(abs(d["on_axis"]["integral_db_m"]) for d in data["discs"]), 0),
        "DiscPeriodicDC": f"{data['periodic']['full_axis_from_dc_db_m']:.3f}",
        "DiscNmax": f"{max(discs)}",
        "DiscOneMinIL": f"{discs[1]['on_axis']['min_il_db']:.1f}",
        "DiscOneFpay": f"{discs[1]['on_axis']['f_pay_hz']:.0f}",
        "DiscThirtySevenMinIL": f"{discs[37]['on_axis']['min_il_db']:.1f}",
        "DiscThirtySevenFpay": f"{discs[37]['on_axis']['f_pay_hz']:.0f}",
        "DiscPitchMm": f"{fwc['inputs']['triangular_pitch_m'] * 1e3:.0f}",
        "DiscVolumeCc": f"{fwc['inputs']['shunt_volume_m3'] * 1e6:.0f}",
        "DiscTuningHz": f"{fwc['inputs']['tuning_hz']:.0f}",
        "DiscQ": f"{fwc['inputs']['quality']:.0f}",
        "SlitMaxAbs": sci(max(abs(s["on_axis_plus_leading_tail_db_m"]) for s in data["slits"]), 0),
        "SlitNmax": f"{max(s['n'] for s in data['slits'])}",
        "PaybackN": f"{len(rows_pb)}",
        "PaybackAminMm": f"{min(r[0] for r in rows_pb) * 1e3:.0f}",
        "PaybackAmaxM": f"{max(r[0] for r in rows_pb):.0f}",
        "PaybackFhrMin": f"{min(r[1] for r in rows_pb):.0f}",
        "PaybackFhrMax": f"{max(r[1] for r in rows_pb):.0f}",
        "PaybackHcavM": f"{data['payback']['effective_cavity_depth_m']:.3f}",
        "PaybackQOneMinIL": f"{checks[1.0]['min_il_db']:.1f}",
        "PaybackQHundredMinIL": f"{checks[100.0]['min_il_db']:.1f}",
        "TabRnormMin": sci(min(r["r_norm"] for r in table)),
        "TabRnormMax": sci(max(r["r_norm"] for r in table)),
        "TabFnuMin": f"{min(r['f_nu_hz'] for r in table):.3f}",
        "TabFnuMax": f"{max(r['f_nu_hz'] for r in table):.2f}",
        "TabFpaySmallMin": f"{min(r['window_0p3m_f_pay_hz'] for r in table):.0f}",
        "TabFpaySmallMax": f"{max(r['window_0p3m_f_pay_hz'] for r in table):.0f}",
        "TabFpayLargeMin": f"{min(r['window_1p0m_f_pay_hz'] for r in table):.0f}",
        "TabFpayLargeMax": f"{max(r['window_1p0m_f_pay_hz'] for r in table):.0f}",
        "TabN": f"{len(table)}",
        "EOneSixFixedN": f"{e16['summary']['n_fixed_before']}",
        "EOneSixFixedPass": f"{e16['summary']['passed_fixed_before']}",
        "EOneSixFanoCavShare": f"{crit['T32b-fano']['share_of_bound'] * 100:.0f}",
        "EOneSixFoamCavShare": f"{crit['T32b-foam']['share_of_bound'] * 100:.0f}",
        "EOneSixBandLo": f"{e16['results']['foam']['band_Hz'][0]}",
        "EOneSixBandHi": f"{e16['results']['foam']['band_Hz'][1]}",
        "ENineteenN": f"{e19['n_devices']}",
        "ENineteenPass": f"{e19['n_pass']}",
        "ENineteenGroups": f"{e19['n_groups']}",
        "ENineteenWangMin": f"{min(wang_shares):.1f}",
        "ENineteenWangMax": f"{max(wang_shares):.1f}",
        "ENineteenTolPct": f"{(dev['inputs']['T45_tolerance'] - 1) * 100:.0f}",
    }
    macros.update(finite_band_macros())
    lines = ["% Auto-generated from results/*.json by paper/make_tables.py. DO NOT HAND-EDIT."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "numbers_extra.tex").write_text("\n".join(lines) + "\n")
    rows = ["% Auto-generated from results/validate_devices.json by paper/make_tables.py. DO NOT HAND-EDIT."]
    rows += device_rows(table)
    (OUT / "device_table.tex").write_text("\n".join(rows) + "\n")
    print(f"Wrote {len(macros)} macros and {len(table)} table rows")


if __name__ == "__main__":
    main()
