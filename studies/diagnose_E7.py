"""Diagnosis E7: the gap at the floor in Kim's field data (doors with a bottom slit).

validate_E7 found that the floor mount (mount="edge") under-predicts the
measured rating by 3.4 dB, and the mid-wall mount fits (0.76 dB). This study
asks two questions. It fits nothing.

1. Does the floor model count a gain twice? The floor doubles the blocked
   pressure (excitation, g = 8 against 4) and doubles the radiation resistance
   (Z = 2 Z_mid(2w)). Reciprocity ties the two: the angle integral and the
   channel form (4 R1 R2 |Y21|^2, which has no excitation factor) must agree.
   Level 2 must agree as well.
2. Is the comparison right? Kim measured the level difference Dp between two
   points 1 m from the door (heights 0.5, 1.2 and 1.9 m), not the sound
   reduction index R. validate_E7 uses the sealed-door Dp as the leaf R and adds
   the slit as A_leak / S, as Kim did with Gomperts' formula. That is correct only
   if Dp = R. In a receiving room with absorption area A,
       10^(-Dp/10) = W G / (4 I),   G = G_direct + 4 / A  (per watt, at the microphones),
   so the sealed door gives 10^(-Dp_s/10) = tau_leaf S G_leaf / 4, and the slit adds
   L A_leak G_slit / 4, not L A_leak / S. This study computes G for the
   measurement geometry and repeats the comparison for a range of A.

Assumptions (Kim does not give them): A is the same in all bands and
buildings; the source room is diffuse at the door; the microphones are on the
centre line of the door. Kim gives no receiving volume; the range used
for A follows from Kim's reverberation times and an assumed volume range.

Run from the project folder: python studies/diagnose_E7.py
"""
from __future__ import annotations

import json

import numpy as np

try:
    from . import validate_common as V
    from . import validate_E7 as E7
except ImportError:
    import validate_common as V
    import validate_E7 as E7

ga = V.ga
from gap_acoustics import bands, modematch  # noqa: E402
from gap_acoustics.partition import RW_BANDS  # noqa: E402

NAME = "diagnose_E7"
AIR = ga.Air(20.0)
MIC_HEIGHTS = (0.5, 1.2, 1.9)       # m, Kim section 2.3
MIC_DISTANCE = 1.0                  # m from the door
T_RECEIVING = (0.70, 1.19)          # s at 500 Hz, Kim section 2.3
VOLUME_ASSUMED = (30.0, 100.0)      # m3, corridor and living room (assumption; Kim gives no volume)
A_GRID = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0)
TABLE_BANDS = bands.nominal(100, 5000)
LEAF_OF = {"D": "D", "H1": "H", "H2": "H", "S": "S", "P": "P"}


# ---------------------------------------------------------------- 1. no double count
def reciprocity_check():
    """Angle integral (g = 8) against the channel form (no g) and against level 2, floor mount."""
    rows = []
    for w, d in ((9.5e-3, 36e-3), (2.27e-3, 40e-3), (1e-3, 40e-3)):
        for f in (125.0, 500.0, 2000.0):
            edge = ga.SlitGap.straight(w, d, mount="edge")
            mid = ga.SlitGap.straight(w, d)
            la = ga.leak_area(edge, f, AIR)
            lc = ga.leak_area_channel(edge, f, AIR)
            l2 = modematch.infinite_slit_leak_area(w, d, f, AIR, mount="edge")
            lm = ga.leak_area(mid, f, AIR)
            k = float(AIR.k(f))
            deff = lambda width: d + 2 * float(ga.radiation.slit_end_correction(width, k, "exact"))
            rows.append(dict(w_mm=w * 1e3, d_mm=d * 1e3, f_Hz=f,
                             angle_over_channel=la / lc, level1_over_level2=la / l2,
                             edge_gain_dB=float(10 * np.log10(la / lm)),
                             low_frequency_formula_dB=float(10 * np.log10(4 * (deff(w) / deff(2 * w)) ** 2))))
    return rows


# ---------------------------------------------------------------- measurement geometry
def g_direct(leaf_w, leaf_h, slit_q, leaf_mode):
    """Direct-field factor G (p^2 / (rho0 c0) per watt) averaged over the three microphones.

    leaf: uniform incoherent area source; "isotropic" = baffled point sources (2 / (4 pi r^2)),
          "lambert" = cos(theta) / (pi r^2).
    slit: uniform incoherent line source on the floor, slit_q / (4 pi r^2) (4 at the floor corner).
    """
    xs = np.linspace(-leaf_w / 2, leaf_w / 2, 181)
    ys = np.linspace(0.0, leaf_h, 301)
    X, Y = np.meshgrid(xs, ys)
    gl, gs = [], []
    for h in MIC_HEIGHTS:
        r2 = X**2 + (Y - h) ** 2 + MIC_DISTANCE**2
        if leaf_mode == "isotropic":
            el = 2.0 / (4 * np.pi * r2)
        else:
            el = MIC_DISTANCE / np.sqrt(r2) / (np.pi * r2)
        gl.append(float(np.trapezoid(np.trapezoid(el, xs, axis=1), ys)) / (leaf_w * leaf_h))
        rs = xs**2 + h**2 + MIC_DISTANCE**2
        gs.append(float(np.trapezoid(slit_q / (4 * np.pi * rs), xs)) / leaf_w)
    return float(np.mean(gl)), float(np.mean(gs))


# ---------------------------------------------------------------- groups and band quantities
def groups():
    t1 = {r["apt"]: r for r in V.load_csv("E7_table1.csv") if r["position"] == "lower part"}
    t2 = {r["apt"]: r for r in V.load_csv("E7_table2.csv")}
    t3 = {r["apt"]: r for r in V.load_csv("E7_table3.csv")}
    f6 = V.load_csv("E7_fig6.csv")
    w6 = np.array([r["w_mm_A"] if np.isfinite(r["w_mm_A"]) else r["w_mm_B"] for r in f6])
    widths = {k: t1[k]["w_avg_mm"] for k in ("D", "S", "P", "H1")}
    widths["H2"] = float(np.mean(w6[w6 < 3.2]))        # as validate_E7
    leaves, _, _ = E7.leaf_curves()
    out = {}
    for g in ("D", "H1", "H2", "S", "P"):
        dims = t2[g]
        f_leaf, R_leaf = leaves[LEAF_OF[g]]
        leaf = ga.MeasuredLeaf(tuple(f_leaf), tuple(R_leaf))
        L = dims["leaf_width_mm"] / 1e3
        H = dims["leaf_height_mm"] / 1e3
        item = dict(n_doors=int(t3[g]["n_doors"]), w=widths[g] * 1e-3, d=dims["thickness_max_mm"] * 1e-3,
                    L=L, H=H, S=L * H, Dpw_meas=t3[g]["Dpw_with_slit_dB"],
                    tau_leaf_band=bands.band_average(lambda f: leaf.tau(f, AIR), RW_BANDS))
        for mount in ("mid", "edge"):
            gap = ga.SlitGap.straight(item["w"], item["d"], mount=mount)
            item[f"leak_band_{mount}"] = L * bands.band_average(lambda f: ga.leak_area(gap, f, AIR), RW_BANDS)
        out[g] = item
    return out


def rating(item, mount, weight):
    """Rating of the door when the slit enters as weight x L A_leak (weight 1/S: validate_E7)."""
    tau = item["tau_leaf_band"] + weight * item[f"leak_band_{mount}"]
    return ga.rating_Rw(-10 * np.log10(tau), RW_BANDS)


def deviations(gr, mount, weights):
    n = np.array([gr[g]["n_doors"] for g in gr])
    dev = np.array([rating(gr[g], mount, weights[g]) - gr[g]["Dpw_meas"] for g in gr], float)
    return dict(per_group={g: float(v) for g, v in zip(gr, dev)}, mean=float(np.sum(n * dev) / n.sum()),
                mean_abs=float(np.sum(n * np.abs(dev)) / n.sum()))


def room_term_study(gr):
    """Rating deviation against the receiving absorption area A, for both mounts and both leaf radiators."""
    path = V.RESULTS / "validate_E7.json"
    if not path.exists():
        E7.main()
    stored = json.loads(path.read_text())["results"]["deviations"]
    check = dict(edge=deviations(gr, "edge", {g: 1 / gr[g]["S"] for g in gr}),
                 mid=deviations(gr, "mid", {g: 1 / gr[g]["S"] for g in gr}))
    check["matches_validate_E7"] = bool(abs(check["edge"]["mean_abs"] - stored["model"]["mean_abs"]) < 1e-9 and
                                        abs(check["mid"]["mean_abs"] - stored["model_mid"]["mean_abs"]) < 1e-9)
    table = []
    for A in A_GRID:
        row = dict(A_m2=A)
        for mount, q in (("edge", 4.0), ("mid", 2.0)):
            weights, rel = {}, []
            for g, it in gr.items():
                gl, gs = g_direct(it["L"], it["H"], q, "isotropic")
                weights[g] = (gs + 4 / A) / 4
                rel.append(10 * np.log10((gs + 4 / A) / (gl + 4 / A)))
            dv = deviations(gr, mount, weights)
            row[f"{mount}_mean_dB"] = dv["mean"]
            row[f"{mount}_mean_abs_dB"] = dv["mean_abs"]
            row[f"{mount}_per_group_dB"] = dv["per_group"]
            row[f"{mount}_slit_over_leaf_G_dB_mean"] = float(np.mean(rel))
        # C = Dp - R of the leaf; the leaf radiator model changes it a little (the ratings do not use it)
        for leaf_mode in ("isotropic", "lambert"):
            row[f"C_leaf_dB_mean_{leaf_mode}"] = float(np.mean(
                [10 * np.log10(4 / (it["S"] * (g_direct(it["L"], it["H"], 4.0, leaf_mode)[0] + 4 / A)))
                 for it in gr.values()]))
        table.append(row)
    A_lo = 0.161 * VOLUME_ASSUMED[0] / T_RECEIVING[1]
    A_hi = 0.161 * VOLUME_ASSUMED[1] / T_RECEIVING[0]
    zero = {}
    Av = np.array([r["A_m2"] for r in table])
    for mount in ("edge", "mid"):
        mv = np.array([r[f"{mount}_mean_dB"] for r in table])
        # the deviation rises with A (a larger room term weakens the slit path)
        order = np.argsort(mv, kind="stable")
        zero[mount] = float(np.interp(0.0, mv[order], Av[order])) if mv.min() <= 0.0 <= mv.max() else None
    return dict(validate_E7_reproduced=check, table=table, A_for_zero_mean_deviation_m2=zero,
                A_plausible_m2=[A_lo, A_hi],
                A_plausible_basis=f"A = 0.161 V / T, T = {T_RECEIVING} s (Kim), V = {VOLUME_ASSUMED} m3 (assumed)")


def slope_study(gr, A_edge, A_range):
    """Rating change per mm of slit width (reference door of validate_E7), with the room term.

    Published: -0.7288 dB/mm (Kim Fig. 6); the criterion of validate_E7 is +-30 %.
    """
    f6 = V.load_csv("E7_fig6.csv")
    w6 = np.array([r["w_mm_A"] if np.isfinite(r["w_mm_A"]) else r["w_mm_B"] for r in f6])
    pub = V.load_yaml("E7.yaml")["figures"]["fig6"]["published_fit"]["slope_dB_per_mm"]
    leaves, _, _ = E7.leaf_curves()
    counts = {"D": gr["D"]["n_doors"], "H": gr["H1"]["n_doors"] + gr["H2"]["n_doors"], "S": gr["S"]["n_doors"],
              "P": gr["P"]["n_doors"]}
    tau_mean = sum(counts[s] * 10 ** (-leaves[s][1] / 10) for s in counts) / sum(counts.values())
    f = leaves["D"][0]
    leaf = ga.MeasuredLeaf(tuple(f), tuple(-10 * np.log10(tau_mean)))
    n = {g: gr[g]["n_doors"] for g in gr}
    ref = {k: sum(n[g] * gr[g][k] for g in gr) / sum(n.values()) for k in ("L", "H", "d")}
    S = ref["L"] * ref["H"]
    tau_leaf = bands.band_average(lambda x: leaf.tau(x, AIR), RW_BANDS)
    leak = {m: [ref["L"] * bands.band_average(lambda x: ga.leak_area(ga.SlitGap.straight(w * 1e-3, ref["d"], mount=m),
                                                                      x, AIR), RW_BANDS) for w in w6]
            for m in ("mid", "edge")}
    out = dict(published=pub, rows=[])
    for label, A in (("validate_E7 (weight 1/S)", None), ("A for zero mean, edge", A_edge),
                     ("A plausible low", A_range[0]), ("A plausible high", A_range[1])):
        row = dict(case=label, A_m2=A)
        for m, q in (("edge", 4.0), ("mid", 2.0)):
            wgt = 1 / S if A is None else (g_direct(ref["L"], ref["H"], q, "isotropic")[1] + 4 / A) / 4
            ratings = [ga.rating_Rw(-10 * np.log10(tau_leaf + wgt * lk), RW_BANDS) for lk in leak[m]]
            sl = float(np.polyfit(w6, ratings, 1)[0])
            row[f"{m}_slope"] = sl
            row[f"{m}_ratio"] = sl / pub
        out["rows"].append(row)
    return out


# ---------------------------------------------------------------- per band
def band_table():
    """Apparent slit leak area from Kim's Fig. 4 and Fig. 5, against both mounts, per band.

    apparent = S (10^(-Dp_open/10) - 10^(-Dp_sealed/10)) / L. It equals the true leak area times
    S G_slit / 4 (item 2 of the module text), which is 1 only if Dp = R.
    """
    leaves, _, _ = E7.leaf_curves()
    rows5 = V.load_csv("E7_fig5.csv")
    t1 = {r["apt"]: r for r in V.load_csv("E7_table1.csv") if r["position"] == "lower part"}
    t2 = {r["apt"]: r for r in V.load_csv("E7_table2.csv")}
    out = {}
    for g in ("D", "H1", "S", "P"):
        sub = [r for r in rows5 if r["series"] == f"{g}_with_slit_mean"]
        f = np.array([r["f_band_Hz"] for r in sub])
        dp_open = np.array([r["Dp_dB_A"] if np.isfinite(r["Dp_dB_A"]) else r["Dp_dB_B"] for r in sub])
        fl, Rl = leaves[LEAF_OF[g]]
        dp_sealed = np.interp(np.log(f), np.log(fl), Rl)
        sel = (f >= TABLE_BANDS[0]) & (f <= TABLE_BANDS[-1])
        f, dp_open, dp_sealed = f[sel], dp_open[sel], dp_sealed[sel]
        w = t1[g]["w_avg_mm"] * 1e-3
        d = t2[g]["thickness_max_mm"] * 1e-3
        L = t2[g]["leaf_width_mm"] / 1e3
        S = L * t2[g]["leaf_height_mm"] / 1e3
        apparent = S * (10 ** (-dp_open / 10) - 10 ** (-dp_sealed / 10)) / L
        model = {m: bands.band_average(lambda x: ga.leak_area(ga.SlitGap.straight(w, d, mount=m), x, AIR), f, n=9)
                 for m in ("mid", "edge")}
        ratio = {m: np.where(apparent > 0, 10 * np.log10(np.clip(apparent, 1e-30, None) / model[m]), np.nan)
                 for m in model}
        low = f <= 2500
        out[g] = dict(bands_Hz=f, Dp_open_dB=dp_open, Dp_sealed_dB=dp_sealed,
                      apparent_over_mid_dB=ratio["mid"], apparent_over_edge_dB=ratio["edge"],
                      edge_over_mid_dB=10 * np.log10(model["edge"] / model["mid"]),
                      mean_100_2500_apparent_over_mid_dB=float(np.nanmean(ratio["mid"][low])),
                      mean_100_2500_apparent_over_edge_dB=float(np.nanmean(ratio["edge"][low])),
                      mean_100_2500_edge_over_mid_dB=float(np.mean(10 * np.log10(model["edge"][low] / model["mid"][low]))))
    return out


def main():
    rec = reciprocity_check()
    gr = groups()
    room = room_term_study(gr)
    tab = band_table()
    lo, hi = room["A_plausible_m2"]
    in_range = [r for r in room["table"] if lo <= r["A_m2"] <= hi]
    slope = slope_study(gr, room["A_for_zero_mean_deviation_m2"]["edge"], room["A_plausible_m2"])
    findings = dict(
        max_angle_over_channel_error=float(max(abs(r["angle_over_channel"] - 1) for r in rec)),
        max_level1_over_level2_error=float(max(abs(r["level1_over_level2"] - 1) for r in rec)),
        validate_E7_reproduced=room["validate_E7_reproduced"]["matches_validate_E7"],
        A_for_zero_mean_deviation_m2=room["A_for_zero_mean_deviation_m2"],
        A_plausible_m2=room["A_plausible_m2"],
        edge_mean_abs_dB_in_plausible_A=[min(r["edge_mean_abs_dB"] for r in in_range),
                                         max(r["edge_mean_abs_dB"] for r in in_range)],
        mid_mean_abs_dB_in_plausible_A=[min(r["mid_mean_abs_dB"] for r in in_range),
                                        max(r["mid_mean_abs_dB"] for r in in_range)],
        edge_mean_dB_in_plausible_A=[min(r["edge_mean_dB"] for r in in_range), max(r["edge_mean_dB"] for r in in_range)],
        mid_mean_dB_in_plausible_A=[min(r["mid_mean_dB"] for r in in_range), max(r["mid_mean_dB"] for r in in_range)],
        C_leaf_dB_in_plausible_A=[min(min(r["C_leaf_dB_mean_isotropic"], r["C_leaf_dB_mean_lambert"]) for r in in_range),
                                  max(max(r["C_leaf_dB_mean_isotropic"], r["C_leaf_dB_mean_lambert"]) for r in in_range)],
        slit_over_leaf_G_dB_in_plausible_A=[min(r["edge_slit_over_leaf_G_dB_mean"] for r in in_range),
                                            max(r["edge_slit_over_leaf_G_dB_mean"] for r in in_range)],
        slope_dB_per_mm=slope,
        band_mean_100_2500_apparent_over_mid_dB={g: v["mean_100_2500_apparent_over_mid_dB"] for g, v in tab.items()},
        band_mean_100_2500_edge_over_mid_dB={g: v["mean_100_2500_edge_over_mid_dB"] for g, v in tab.items()},
    )
    out = dict(
        study=NAME,
        question="Does the floor model count a gain twice, or does the comparison with Kim's field data miss a "
                 "room term?",
        code_version=V.code_version(__file__),
        air=AIR.as_dict(),
        inputs=V.inputs("E7.yaml", "E7_fig4.csv", "E7_fig5.csv", "E7_fig6.csv", "E7_table1.csv", "E7_table2.csv",
                        "E7_table3.csv"),
        assumptions=dict(mic_heights_m=MIC_HEIGHTS, mic_distance_m=MIC_DISTANCE, T_receiving_s=T_RECEIVING,
                         volume_assumed_m3=VOLUME_ASSUMED,
                         notes="A constant over bands; diffuse source room; microphones on the door centre line"),
        findings=findings,
        results=dict(reciprocity=rec, room_term=room, bands=tab, slope=slope),
    )
    V.write_result(NAME, out)
    for k, v in findings.items():
        print(f"{k}: {v}")
    return out


run = main

if __name__ == "__main__":
    main()
