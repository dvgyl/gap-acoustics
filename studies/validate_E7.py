"""Validation E7: interior doors with a slit at the bottom, field data (Kim 2012).

Data: 30 doors in four apartment buildings (D, H, S, P). In-situ level
difference Dp between two points, rated as Dp,w (similar to ISO 717-1).
- Fig. 4: Dp of the sealed doors per building: used as the leaf path.
- Table 1: mean slit width per building; Table 2: door size and thickness;
  Table 3: mean Dp,w of the sealed doors and of the doors with the slit.
- Fig. 6: Dp,w of each door against its slit width; published slope -0.7288 dB/mm.

Model: level 1. The door = the measured sealed curve of its building
(MeasuredLeaf) in parallel with one bottom slit of the leaf width,
SlitGap.straight(w, thickness, mount="edge") (the slit lies on the floor),
diffuse field, third-octave band mean. Rating with rating_Rw (100 to 3150 Hz).
Air at 20 degC. No fitted parameter. This is field data, not laboratory data.

Criteria (plan section 6.1, E7), fixed before the comparison:
- the predicted rating is within 2 dB of the measured Dp,w on average: the
  door-count-weighted mean absolute deviation over the five groups of Table 3;
- the change of the rating per millimetre of slit width is within 30 % of the
  published -0.7288 dB/mm (Fig. 6), for a reference door with the mean leaf of
  all buildings, evaluated at the digitized slit widths of Fig. 6.

Post hoc (added after the comparison; the criteria above and their stored
pass or fail do not change): Kim measured the level difference Dp, not R. In a
receiving room with absorption area A, the slit enters with the weight
G_slit / 4 = (G_direct + 4 / A) / 4 instead of 1 / S (studies/diagnose_E7.py).
Kim gives no room volume, so "criteria_post_hoc" repeats both criteria with this
room term over the plausible range of A and reports where each passes.

Run from the project folder: python studies/validate_E7.py
"""
from __future__ import annotations

import numpy as np

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
from gap_acoustics.partition import RW_BANDS  # noqa: E402

NAME = "validate_E7"
AIR = ga.Air(20.0)


def leaf_curves():
    """Sealed-door curve of each building from Fig. 4. Value = pass A, else line pass L, else pass B.

    A band hidden for all methods is filled by linear interpolation in log f (counted).
    """
    rows = V.load_csv("E7_fig4.csv")
    out, filled, source = {}, {}, {}
    for s in ("D", "H", "S", "P"):
        sub = [r for r in rows if r["series"] == f"{s}_sealed"]
        f = np.array([r["f_band_Hz"] for r in sub])
        v, src = [], []
        for r in sub:
            for key, tag in (("Dp_dB_A", "A"), ("Dp_dB_L", "L"), ("Dp_dB_B", "B")):
                if np.isfinite(r[key]):
                    v.append(r[key])
                    src.append(tag)
                    break
            else:
                v.append(np.nan)
                src.append("interp")
        v = np.array(v)
        ok = np.isfinite(v)
        v[~ok] = np.interp(np.log(f[~ok]), np.log(f[ok]), v[ok])
        out[s] = (f, v)
        filled[s] = int((~ok).sum())
        source[s] = src
    return out, filled, source


def rating(leaf_f, leaf_R, w, depth, leaf_w, leaf_h, lossy=True, mount="edge"):
    leaf = ga.MeasuredLeaf(tuple(leaf_f), tuple(leaf_R))
    gap = ga.SlitGap.straight(w, depth, mount=mount)
    door = ga.Door(area=leaf_w * leaf_h, gaps=((gap, leaf_w),), leaf=leaf)
    R = ga.door_R(door, RW_BANDS, AIR, lossy)
    return ga.rating_Rw(R, RW_BANDS), R


def main():
    meta = V.load_yaml("E7.yaml")
    pub = meta["figures"]["fig6"]["published_fit"]
    t1 = {r["apt"]: r for r in V.load_csv("E7_table1.csv") if r["position"] == "lower part"}
    t2 = {r["apt"]: r for r in V.load_csv("E7_table2.csv")}
    t3 = {r["apt"]: r for r in V.load_csv("E7_table3.csv")}
    f6 = V.load_csv("E7_fig6.csv")
    w6 = np.array([r["w_mm_A"] if np.isfinite(r["w_mm_A"]) else r["w_mm_B"] for r in f6])
    dp6 = np.array([r["Dpw_dB_A"] if np.isfinite(r["Dpw_dB_A"]) else r["Dpw_dB_B"] for r in f6])
    leaves, filled, source = leaf_curves()
    leaf_of = {"D": "D", "H1": "H", "H2": "H", "S": "S", "P": "P"}
    widths = {k: t1[k]["w_avg_mm"] for k in ("D", "S", "P", "H1")}
    widths["H2"] = float(np.mean(w6[w6 < 3.2]))   # only the H2 doors have slits below 3.2 mm (Tables 1 and 3)

    # ---------------- groups of Table 3
    groups = {}
    for g in ("D", "H1", "H2", "S", "P"):
        f, Rl = leaves[leaf_of[g]]
        dims = t2[g]
        item = dict(n_doors=int(t3[g]["n_doors"]), slit_width_mm=widths[g], depth_mm=dims["thickness_max_mm"],
                    leaf_m=[dims["leaf_width_mm"] / 1e3, dims["leaf_height_mm"] / 1e3],
                    Dpw_meas_dB=t3[g]["Dpw_with_slit_dB"], Dpw_sealed_meas_dB=t3[g]["Dpw_sealed_dB"],
                    Rw_leaf_only_dB=ga.rating_Rw(np.interp(np.log(RW_BANDS), np.log(f), Rl), RW_BANDS))
        for label, lossy, mount in (("model", True, "edge"), ("lossless", False, "edge"), ("model_mid", True, "mid")):
            rw, R = rating(f, Rl, widths[g] * 1e-3, dims["thickness_max_mm"] * 1e-3, dims["leaf_width_mm"] / 1e3,
                           dims["leaf_height_mm"] / 1e3, lossy, mount)
            item[f"Rw_{label}_dB"] = rw
            item[f"dev_{label}_dB"] = rw - item["Dpw_meas_dB"]
            if label == "model":
                item["R_model_bands_dB"] = R
        groups[g] = item
    n = np.array([groups[g]["n_doors"] for g in groups])

    def wmean(key, absolute):
        v = np.array([groups[g][key] for g in groups], float)
        return float(np.sum(n * (np.abs(v) if absolute else v)) / n.sum())

    dev = {lab: dict(mean_abs=wmean(f"dev_{lab}_dB", True), mean=wmean(f"dev_{lab}_dB", False))
           for lab in ("model", "lossless", "model_mid")}

    # ---------------- slope against slit width (reference door)
    counts = {"D": groups["D"]["n_doors"], "H": groups["H1"]["n_doors"] + groups["H2"]["n_doors"],
              "S": groups["S"]["n_doors"], "P": groups["P"]["n_doors"]}
    f = leaves["D"][0]
    tau_mean = sum(counts[s] * 10 ** (-leaves[s][1] / 10) for s in counts) / sum(counts.values())
    R_ref = -10 * np.log10(tau_mean)
    ref = dict(leaf_w=wmean_dim(t2, groups, "leaf_width_mm") / 1e3, leaf_h=wmean_dim(t2, groups, "leaf_height_mm") / 1e3,
               depth=wmean_dim(t2, groups, "thickness_max_mm") / 1e3)
    slopes = {}
    pred = {}
    for label, lossy in (("model", True), ("lossless", False)):
        p = np.array([rating(f, R_ref, w * 1e-3, ref["depth"], ref["leaf_w"], ref["leaf_h"], lossy)[0] for w in w6])
        pred[label] = p
        slopes[label] = float(np.polyfit(w6, p, 1)[0])
    sens = {}
    for s in ("D", "H", "S", "P"):
        p = np.array([rating(f, leaves[s][1], w * 1e-3, ref["depth"], ref["leaf_w"], ref["leaf_h"])[0] for w in w6])
        sens[s] = float(np.polyfit(w6, p, 1)[0])
    meas_slope = float(np.polyfit(w6, np.round(dp6), 1)[0])
    ratio = slopes["model"] / pub["slope_dB_per_mm"]
    crit = [
        V.criterion("E7-rating-mean", "door-count-weighted mean absolute deviation of the predicted rating from "
                    "the measured Dp,w (Table 3 groups) <= 2 dB", dev["model"]["mean_abs"], 2.0,
                    dev["model"]["mean_abs"] <= 2.0, mean_signed=dev["model"]["mean"],
                    lossless_mean_abs=dev["lossless"]["mean_abs"], mid_mount_mean_abs=dev["model_mid"]["mean_abs"],
                    gomperts_text=meta["figures"]["fig9"]["text_mean_deviation_dB"]),
        V.criterion("E7-slope", "rating change per mm of slit width within 30 % of the published -0.7288 dB/mm",
                    slopes["model"], [0.7 * pub["slope_dB_per_mm"], 1.3 * pub["slope_dB_per_mm"]],
                    abs(ratio - 1.0) <= 0.3, ratio=ratio, lossless_slope=slopes["lossless"],
                    slope_per_building_leaf=sens, digitized_measured_slope=meas_slope),
    ]
    post_hoc = room_term_post_hoc(f, R_ref, ref, w6, pub["slope_dB_per_mm"])
    dig = {
        "fig6_w_mm": V.digitizing_error([r["w_mm_A"] for r in f6], [r["w_mm_B"] for r in f6]),
        "fig6_Dpw_dB": V.digitizing_error([r["Dpw_dB_A"] for r in f6], [r["Dpw_dB_B"] for r in f6]),
        "fig4_A_minus_B_dB": V.digitizing_error([r["Dp_dB_A"] for r in V.load_csv("E7_fig4.csv")],
                                                [r["Dp_dB_B"] for r in V.load_csv("E7_fig4.csv")]),
        "fig4_A_minus_L_dB": V.digitizing_error([r["Dp_dB_A"] for r in V.load_csv("E7_fig4.csv")],
                                                [r["Dp_dB_L"] for r in V.load_csv("E7_fig4.csv")]),
        "fig4_bands_interpolated": filled,
        "fig6_points": int(len(f6)),
        "fig6_note": "29 of 30 doors resolved; one point is hidden in a cluster near w = 9.5 to 10 mm, 23 dB",
    }
    out = dict(
        study=NAME,
        question="Does the door model (measured leaf + slit at the floor) predict the field ratings of 30 doors?",
        code_version=V.code_version(__file__),
        air=AIR.as_dict(),
        inputs=V.inputs("E7.yaml", "E7_fig4.csv", "E7_fig5.csv", "E7_fig6.csv", "E7_table1.csv", "E7_table2.csv",
                        "E7_table3.csv"),
        model="level 1 (tl): MeasuredLeaf (sealed Dp of Fig. 4) + SlitGap(w, thickness, mount edge) of the leaf "
              "width; tau_diffuse; band mean; rating_Rw. Field data: Dp is not R.",
        criteria=crit,
        summary=V.summary(crit),
        criteria_post_hoc=post_hoc["criteria"],
        summary_post_hoc=V.summary(post_hoc["criteria"]),
        post_hoc_note=post_hoc["note"],
        results=dict(room_term_post_hoc=post_hoc["table"], groups=groups, deviations=dev, slope=dict(model=slopes["model"], lossless=slopes["lossless"],
                                                               published=pub["slope_dB_per_mm"],
                                                               widths_mm=w6, rating_model=pred["model"],
                                                               rating_lossless=pred["lossless"],
                                                               Dpw_meas_digitized=dp6, reference_door=ref),
                     leaf_source_per_band=source, digitizing=dig),
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, crit)
    V.print_criteria(NAME + " (post hoc, room term)", post_hoc["criteria"])
    return out


def room_term_post_hoc(f_leaf, R_ref, ref, w6, published_slope):
    """Both criteria again, with the receiving-room term, for each plausible absorption area A.

    The slit weight is (G_direct + 4 / A) / 4 per watt, with G_direct of the slit at the
    floor corner (diagnose_E7.g_direct). A is not fitted: the range follows from Kim's
    reverberation times and an assumed receiving volume (diagnose_E7.VOLUME_ASSUMED).
    """
    try:
        from . import diagnose_E7 as D7
    except ImportError:
        import diagnose_E7 as D7
    from gap_acoustics import bands

    A_lo = 0.161 * D7.VOLUME_ASSUMED[0] / D7.T_RECEIVING[1]
    A_hi = 0.161 * D7.VOLUME_ASSUMED[1] / D7.T_RECEIVING[0]
    A_values = sorted({A_lo, A_hi, *(A for A in D7.A_GRID if A_lo <= A <= A_hi)})
    gr = D7.groups()
    leaf = ga.MeasuredLeaf(tuple(f_leaf), tuple(R_ref))
    door = {"tau_leaf_band": bands.band_average(lambda x: leaf.tau(x, AIR), RW_BANDS)}
    leak = [ref["leaf_w"] * bands.band_average(
        lambda x: ga.leak_area(ga.SlitGap.straight(w * 1e-3, ref["depth"], mount="edge"), x, AIR), RW_BANDS)
        for w in w6]
    g_ref = D7.g_direct(ref["leaf_w"], ref["leaf_h"], 4.0, "isotropic")[1]
    table = []
    for A in A_values:
        row = {"A_m2": A}
        for mount, q in (("edge", 4.0), ("mid", 2.0)):
            weights = {g: (D7.g_direct(it["L"], it["H"], q, "isotropic")[1] + 4 / A) / 4 for g, it in gr.items()}
            dev = D7.deviations(gr, mount, weights)
            row[f"{mount}_mean_abs_dB"] = dev["mean_abs"]
            row[f"{mount}_mean_dB"] = dev["mean"]
        ratings = [D7.rating({**door, "leak_band_edge": lk}, "edge", (g_ref + 4 / A) / 4) for lk in leak]
        row["edge_slope_dB_per_mm"] = float(np.polyfit(w6, ratings, 1)[0])
        row["edge_slope_ratio"] = row["edge_slope_dB_per_mm"] / published_slope
        table.append(row)

    def where(ok):
        return [r["A_m2"] for r in table if ok(r)]

    mae = [r["edge_mean_abs_dB"] for r in table]
    ratio = [r["edge_slope_ratio"] for r in table]
    crit = [
        V.criterion("E7-rating-mean-room-term", "post hoc: E7-rating-mean with the receiving-room term, floor "
                    "mount, for every plausible A", [min(mae), max(mae)], 2.0, max(mae) <= 2.0,
                    passes_for_A_m2=where(lambda r: r["edge_mean_abs_dB"] <= 2.0),
                    mid_mount_mean_abs_range=[min(r["mid_mean_abs_dB"] for r in table),
                                              max(r["mid_mean_abs_dB"] for r in table)],
                    mid_mount_passes_for_A_m2=where(lambda r: r["mid_mean_abs_dB"] <= 2.0)),
        V.criterion("E7-slope-room-term", "post hoc: E7-slope with the receiving-room term, floor mount, "
                    "for every plausible A", [min(ratio), max(ratio)], [0.7, 1.3],
                    all(abs(x - 1.0) <= 0.3 for x in ratio),
                    passes_for_A_m2=where(lambda r: abs(r["edge_slope_ratio"] - 1.0) <= 0.3)),
    ]
    note = ("post hoc, after the comparison: the stored criteria treat the field level difference Dp as R. "
            f"With the room term, A = {A_lo:.2f} to {A_hi:.2f} m2 (0.161 V / T, T = {D7.T_RECEIVING} s from Kim, "
            f"V = {D7.VOLUME_ASSUMED} m3 assumed). The original criteria and their pass or fail are unchanged.")
    return {"criteria": crit, "table": table, "note": note, "A_plausible_m2": [A_lo, A_hi]}


def wmean_dim(t2, groups, key):
    n = {g: groups[g]["n_doors"] for g in groups}
    return float(sum(n[g] * t2[g][key] for g in n) / sum(n.values()))


if __name__ == "__main__":
    main()
