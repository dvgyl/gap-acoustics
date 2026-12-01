"""Write paper/numbers_extra.tex and paper/device_table.tex from results/*.json.

Run from the project root: python paper/make_tables.py
numbers.tex belongs to make_figures.py. This script adds the values that main.tex
needs and numbers.tex does not hold. No value is typed by hand.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent / "results"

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
    lines = ["% Auto-generated from results/*.json by paper/make_tables.py. DO NOT HAND-EDIT."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (OUT / "numbers_extra.tex").write_text("\n".join(lines) + "\n")
    rows = ["% Auto-generated from results/validate_devices.json by paper/make_tables.py. DO NOT HAND-EDIT."]
    rows += device_rows(table)
    (OUT / "device_table.tex").write_text("\n".join(rows) + "\n")
    print(f"Wrote {len(macros)} macros and {len(table)} table rows")


if __name__ == "__main__":
    main()
