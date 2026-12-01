"""Validation E15: 15 slits 500 mm long in a diffuse field, narrow-band spectra to 12 kHz.

Data: Oldham, Zhao, Sharples and Kula, 12th AIVC Conference, Ottawa (1991).
- Fig. 4: the difference between the predicted (lossless Gomperts-Kihlman) and
  the measured minimum transmission loss at the fundamental resonance, 15 slits
  (d = 50.8, 76.2, 152.4 mm; w = 1, 1.5, 3, 6, 10 mm). Positive = the measured
  dip is shallower ("deficit").
- Figs. 2 and 3: measured and predicted TL spectra, 0 to 12.5 kHz, of the
  3 mm slits (Fig. 2; the 152.4 mm panel says 3.2 mm) and the 1 mm slits (Fig. 3).
Measured quantity: TL = -10 log10(tau), tau per open area w l, diffuse incidence.

Models, with no fitted parameter, air at 20 degC (the paper gives no temperature):
- level 1: infinite mid-wall slit, tau_diffuse to 90 degrees;
- level 2: finite slit of the true length 500 mm, finite_slit_leak_area / (w l);
- each in real air (lossy) and with no loss;
- the Gomperts-Kihlman formula, Eq. (2) of the paper, m = 8, n = 1 (the paper
  does not state m and n; the study checks them against the drawn predicted curves).

Tests, fixed before the comparison (validation plan, tests T18 to T20):
- T18 (Fig. 4): rms of (model deficit - measured deficit) over the 15 slits
  <= 3 dB with no offset; model = level 2, real air, true length. The rms after
  one constant offset, and the same two numbers for the lossless model and for
  "loss only on the Gomperts-Kihlman peak", are reported next to it.
- T19 (Fig. 3): the measured first peak (TL dip) of the 1 mm slits with
  d = 76.2 and 152.4 mm is skewed to high frequency: the half-width above the
  minimum is at least 1.5 times the half-width below it (half-width at TL_min + 3 dB).
- T20 (Figs. 2 and 3): mean absolute error from 1 to 12 kHz; for each of the
  three 1 mm slits the full model (level 2, real air) has a smaller error than
  the Gomperts-Kihlman formula.

Run from the project folder: python studies/validate_E15.py
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
from gap_acoustics import modematch  # noqa: E402

NAME = "validate_E15"
LENGTH = 0.5                  # m, slit length (text, p. 311)
GK_M, GK_N = 8.0, 1.0         # Gomperts-Kihlman constants: diffuse field, slit in the middle of a wall
T18_LIMIT = 3.0               # dB
T19_RATIO = 1.5
T19_LEVEL = 3.0               # dB above the TL minimum: half power of tau
T20_BAND = (1.0, 12.0)        # kHz
C_WINDOW = 343.0              # m/s, only to place the window of the measured first resonance


# ---------------------------------------------------------------- models
def tl_gk(f, w, d, c0, m=GK_M, n=GK_N):
    """TL (dB) of a slit by Gomperts and Kihlman, Eq. (2) of Oldham et al. 1991 (lossless)."""
    K = 2 * np.pi * np.asarray(f, float) / c0 * w
    L = d / w
    e = (np.log(8.0 / K) - np.euler_gamma) / np.pi
    num = m * K * np.cos(K * e) ** 2
    den = 2 * n ** 2 * (np.sin(K * (L + 2 * e)) ** 2 / np.cos(K * e) ** 2
                        + K ** 2 / (2 * n ** 2) * (1 + np.cos(K * (L + 2 * e)) * np.cos(K * L)))
    return -10 * np.log10(num / den)


def tl_model(kind, w, d, f, air):
    """TL (dB) of one model at the frequencies f (Hz). kind: L1/L2 + _lossy/_lossless, or GK."""
    f = np.atleast_1d(np.asarray(f, float))
    if kind == "GK":
        return tl_gk(f, w, d, air.c0)
    level, loss = kind.split("_")
    lossy = loss == "lossy"
    if level == "L1":
        tau = np.asarray(ga.tau_diffuse(ga.SlitGap.straight(w, d, mount="mid"), f, air, lossy), float)
    else:
        tau = np.array([modematch.finite_slit_leak_area(w, d, LENGTH, fi, air, lossy, mount="mid")
                        for fi in f]) / (w * LENGTH)
    return -10 * np.log10(tau)


MODELS = ("L2_lossy", "L2_lossless", "L1_lossy", "L1_lossless", "GK")


def gk_first_resonance(w, d, c0):
    """Frequency of the first TL minimum of the Gomperts-Kihlman formula (Hz)."""
    f0 = c0 / (2 * d)
    f = np.linspace(0.3 * f0, 1.2 * f0, 4001)
    i = int(np.argmin(tl_gk(f, w, d, c0)))
    r = optimize.minimize_scalar(lambda x: float(tl_gk(np.array([x]), w, d, c0)[0]),
                                 bounds=(f[max(i - 1, 0)], f[min(i + 1, f.size - 1)]), method="bounded",
                                 options=dict(xatol=1e-4))
    return float(r.x)


def model_minimum(kind, w, d, air, f1, n=161):
    """Lowest TL of a model in [0.7, 1.5] f1 (around the first resonance), refined by a bounded search."""
    f = np.linspace(0.7 * f1, 1.5 * f1, n)
    tl = tl_model(kind, w, d, f, air)
    i = int(np.argmin(tl))
    r = optimize.minimize_scalar(lambda x: float(tl_model(kind, w, d, [x], air)[0]),
                                 bounds=(f[max(i - 1, 0)], f[min(i + 1, n - 1)]), method="bounded",
                                 options=dict(xatol=1e-3 * f1 / n))
    return dict(f_Hz=float(r.x), TL_dB=float(r.fun), at_window_edge=bool(i in (0, n - 1)))


# ---------------------------------------------------------------- peak shape
def half_widths(f, tl, lo, hi, level=T19_LEVEL):
    """Half-widths of a TL dip: from the minimum in [lo, hi] out to TL_min + level, on each side.

    f in kHz, sorted; nan values are skipped. A side that does not reach the
    level inside [lo, hi] gives None (the ratio is then not defined).
    """
    f, tl = np.asarray(f, float), np.asarray(tl, float)
    ok = np.isfinite(tl) & (f >= lo) & (f <= hi)
    f, tl = f[ok], tl[ok]
    i = int(np.argmin(tl))
    t0 = tl[i] + level

    def cross(step):
        j = i
        while 0 <= j + step < f.size:
            if tl[j + step] >= t0:
                a, b = j, j + step
                return float(f[a] + (t0 - tl[a]) * (f[b] - f[a]) / (tl[b] - tl[a]))
            j += step
        return None

    f_lo, f_hi = cross(-1), cross(+1)
    below = None if f_lo is None else float(f[i] - f_lo)
    above = None if f_hi is None else float(f_hi - f[i])
    ratio = None if (below is None or above is None or below == 0) else above / below
    return dict(f_min_kHz=float(f[i]), TL_min_dB=float(tl[i]), level_dB=level, f_lo_kHz=f_lo, f_hi_kHz=f_hi,
                half_width_below_kHz=below, half_width_above_kHz=above, ratio_above_below=ratio)


def measured_window(d_mm):
    f0 = C_WINDOW / (2 * d_mm * 1e-3) / 1e3
    return 0.6 * f0, 1.4 * f0


# ---------------------------------------------------------------- data
def load_spectra():
    """{(fig, d, w): dict(f_kHz, meas_A, meas_B, pred_A, pred_B)} on the 20 Hz grid."""
    out = {}
    for fig in ("fig2", "fig3"):
        for r in V.load_csv(f"E15_{fig}.csv"):
            key = (fig, r["depth_mm"], r["width_mm"])
            s = out.setdefault(key, {})
            s.setdefault(r["curve"], {})[round(r["f_kHz"], 4)] = (r["TL_dB_A"], r["TL_dB_B"])
    res = {}
    for key, s in out.items():
        grid = sorted(set(s["measured"]) | set(s["predicted"]))
        f = np.array(grid)
        g = lambda c, k: np.array([s[c].get(x, (np.nan, np.nan))[k] for x in grid])  # noqa: E731
        res[key] = dict(f_kHz=f, meas_A=g("measured", 0), meas_B=g("measured", 1),
                        pred_A=g("predicted", 0), pred_B=g("predicted", 1))
    return res


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


# ---------------------------------------------------------------- tests
def t18(fig4, air):
    rows = []
    for r in fig4:
        d, w = r["depth_mm"] * 1e-3, r["width_mm"] * 1e-3
        f1 = gk_first_resonance(w, d, air.c0)
        gk_min = float(tl_gk(np.array([f1]), w, d, air.c0)[0])
        mins = {k: model_minimum(k, w, d, air, f1) for k in MODELS if k != "GK"}
        rho = float(air.delta_eff(f1)) * d / (2 * w * w)
        row = dict(depth_mm=r["depth_mm"], width_mm=r["width_mm"], width_nominal_mm=r["width_nominal_mm"],
                   L=d / w, L_plotted=r["L_plot_A"], measured_deficit_dB=r["dTL_dB_A"],
                   measured_deficit_passB_dB=r["dTL_dB_B"], f1_GK_Hz=f1, TL_min_GK_dB=gk_min, rho=rho,
                   model_minimum=mins,
                   deficit_dB={k: v["TL_dB"] - gk_min for k, v in mins.items()})
        row["deficit_dB"]["loss_only_on_GK"] = 20 * np.log10(1 + rho)
        row["deficit_dB"]["closed_form_C14"] = 5 * np.log10(d / (2 * w)) - 1.02 + 15 * np.log10(1 + rho)
        rows.append(row)
        print(f"T18 d={r['depth_mm']:6.1f} w={r['width_mm']:4.1f} measured {r['dTL_dB_A']:6.2f} | "
              + " ".join(f"{k} {v:6.2f}" for k, v in row["deficit_dB"].items()), flush=True)
    meas = np.array([r["measured_deficit_dB"] for r in rows])
    meas_b = np.array([r["measured_deficit_passB_dB"] for r in rows])
    stats = {}
    for k in rows[0]["deficit_dB"]:
        e = np.array([r["deficit_dB"][k] for r in rows]) - meas
        stats[k] = dict(mean_dB=float(e.mean()), rms_dB=rms(e), rms_after_offset_dB=float(e.std()),
                        max_abs_dB=float(np.abs(e).max()),
                        rms_passB_dB=rms(np.array([r["deficit_dB"][k] for r in rows]) - meas_b))
    # sensitivity to the assignment of the two tie groups (equal nominal d/w): every swap
    ties = {}
    for i, r in enumerate(fig4):
        if isinstance(r["tie_group"], str):     # empty cells load as nan
            ties.setdefault(r["tie_group"], []).append(i)
    model = np.array([r["deficit_dB"]["L2_lossy"] for r in rows])
    swaps = {}
    for mask in range(2 ** len(ties)):
        m = meas.copy()
        names = []
        for bit, (g, idx) in enumerate(sorted(ties.items())):
            if mask >> bit & 1:
                m[idx] = m[idx[::-1]]
                names.append(g)
        swaps["swapped: " + (", ".join(names) or "none")] = dict(rms_dB=rms(model - m),
                                                                 rms_after_offset_dB=float((model - m).std()))
    stats["L2_lossy"]["tie_assignment_sensitivity"] = swaps
    narrow = [i for i, r in enumerate(rows) if r["width_mm"] <= 1.5]
    wide = [i for i, r in enumerate(rows) if r["width_mm"] >= 6.0]
    for k in list(stats):
        e = np.array([rows[i]["deficit_dB"][k] for i in range(len(rows))]) - meas
        stats[k]["narrow_w_le_1p5_mean_dB"] = float(e[narrow].mean())
        stats[k]["narrow_w_le_1p5_rms_dB"] = rms(e[narrow])
        stats[k]["wide_w_ge_6_mean_dB"] = float(e[wide].mean())
    return rows, stats


def t19(spec, air):
    out = {}
    for d_mm in (76.2, 152.4):
        s = spec[("fig3", d_mm, 1.0)]
        lo, hi = measured_window(d_mm)
        res = dict(window_kHz=[lo, hi])
        for tag in ("A", "B"):
            res[f"measured_{tag}"] = half_widths(s["f_kHz"], s[f"meas_{tag}"], lo, hi)
            res[f"measured_{tag}_sensitivity"] = {f"{lv:g}dB": half_widths(s["f_kHz"], s[f"meas_{tag}"], lo, hi, lv)
                                                  for lv in (2.0, 4.0, 6.0)}
        # the models on a fine grid, same window and rule (context; not part of the criterion)
        ff = np.linspace(lo, hi, 801)
        res["models"] = {k: half_widths(ff, tl_model(k, 1e-3, d_mm * 1e-3, ff * 1e3, air), lo, hi)
                         for k in MODELS}
        res["models_on_measured_grid"] = {
            k: half_widths(s["f_kHz"], tl_model(k, 1e-3, d_mm * 1e-3, s["f_kHz"] * 1e3, air), lo, hi)
            for k in ("L2_lossy", "GK")}
        out[f"d{d_mm:g}_w1"] = res
        ra = res["measured_A"]["ratio_above_below"]
        print(f"T19 d={d_mm}: measured ratio A={ra} B={res['measured_B']['ratio_above_below']} | "
              + " ".join(f"{k} {v['ratio_above_below']}" for k, v in res["models"].items()), flush=True)
    return out


def t20(spec, air):
    out = {}
    for (fig, d_mm, w_mm), s in sorted(spec.items()):
        f = s["f_kHz"]
        sel = (f >= T20_BAND[0]) & (f <= T20_BAND[1]) & np.isfinite(s["meas_A"])
        fk = f[sel]
        model = {k: tl_model(k, w_mm * 1e-3, d_mm * 1e-3, fk * 1e3, air) for k in MODELS}
        res = dict(fig=fig, depth_mm=d_mm, width_mm=w_mm, n=int(sel.sum()), f_kHz=fk,
                   measured_A=s["meas_A"][sel], model_TL_dB=model)
        for tag in ("A", "B"):
            m = s[f"meas_{tag}"][sel]
            res[f"errors_{tag}"] = {k: V.errors(v, m) for k, v in model.items()}
        # the drawn predicted curve against our Gomperts-Kihlman formula, where the curve is gentle
        pred = s["pred_A"][sel]
        slope = np.abs(np.gradient(model["GK"], fk))
        ok = np.isfinite(pred) & (slope < 10.0)
        res["drawn_predicted_check"] = dict(
            n=int(ok.sum()), rule="points where |dTL/df| of Eq. (2) < 10 dB/kHz",
            m8_n1=V.errors(model["GK"][ok], pred[ok]),
            m4_n1=V.errors(tl_gk(fk[ok] * 1e3, w_mm * 1e-3, d_mm * 1e-3, air.c0, m=4.0), pred[ok]))
        out[f"{fig}_d{d_mm:g}_w{w_mm:g}"] = res
        e = res["errors_A"]
        print(f"T20 {fig} d={d_mm} w={w_mm}: MAE " + " ".join(f"{k} {v['mae']:.2f}" for k, v in e.items())
              + f" | drawn GK check mean {res['drawn_predicted_check']['m8_n1']['mean']:+.2f}", flush=True)
    # one constant offset per figure, reported next to the raw error
    for fig in ("fig2", "fig3"):
        keys = [k for k in out if out[k]["fig"] == fig]
        for k_model in MODELS:
            diffs = np.concatenate([out[k]["model_TL_dB"][k_model] - out[k]["measured_A"] for k in keys])
            off = float(np.mean(diffs))
            for k in keys:
                dd = out[k]["model_TL_dB"][k_model] - out[k]["measured_A"] - off
                out[k].setdefault("mae_after_figure_offset", {})[k_model] = dict(offset_dB=off,
                                                                                 mae=float(np.mean(np.abs(dd))))
    return out


def main():
    meta = V.load_yaml("E15.yaml")
    air = ga.Air(20.0)
    fig4 = V.load_csv("E15_fig4.csv")
    spec = load_spectra()

    rows18, stats18 = t18(fig4, air)
    res19 = t19(spec, air)
    res20 = t20(spec, air)

    s = stats18["L2_lossy"]
    one_mm = [k for k in res20 if res20[k]["width_mm"] == 1.0]
    t20_detail = {k: dict(model_mae=res20[k]["errors_A"]["L2_lossy"]["mae"], gk_mae=res20[k]["errors_A"]["GK"]["mae"],
                          model_mae_passB=res20[k]["errors_B"]["L2_lossy"]["mae"],
                          gk_mae_passB=res20[k]["errors_B"]["GK"]["mae"]) for k in one_mm}
    t19_vals = {k: v["measured_A"]["ratio_above_below"] for k, v in res19.items()}
    t19_pass = all(r is not None and r >= T19_RATIO for r in t19_vals.values())
    t19_pass_b = all(v["measured_B"]["ratio_above_below"] is not None
                     and v["measured_B"]["ratio_above_below"] >= T19_RATIO for v in res19.values())
    crit = [
        V.criterion("T18-fig4-deficit", "Fig. 4, 15 slits: rms of (model - measured) peak deficit <= 3 dB with no "
                    "offset; model = level 2, real air, length 500 mm",
                    s["rms_dB"], T18_LIMIT, s["rms_dB"] <= T18_LIMIT,
                    value_passB=s["rms_passB_dB"], mean_error_dB=s["mean_dB"],
                    rms_after_one_offset_dB=s["rms_after_offset_dB"],
                    lossless_L2=dict(rms_dB=stats18["L2_lossless"]["rms_dB"],
                                     rms_after_offset_dB=stats18["L2_lossless"]["rms_after_offset_dB"]),
                    loss_only_on_GK=dict(rms_dB=stats18["loss_only_on_GK"]["rms_dB"],
                                         rms_after_offset_dB=stats18["loss_only_on_GK"]["rms_after_offset_dB"]),
                    level1_lossy=dict(rms_dB=stats18["L1_lossy"]["rms_dB"],
                                      rms_after_offset_dB=stats18["L1_lossy"]["rms_after_offset_dB"])),
        V.criterion("T19-fig3-peak-skew", "Fig. 3, 1 mm slits with d = 76.2 and 152.4 mm: measured first TL dip "
                    "skewed to high frequency, half-width above >= 1.5 x half-width below (at TL_min + 3 dB)",
                    t19_vals, T19_RATIO, t19_pass,
                    value_passB={k: v["measured_B"]["ratio_above_below"] for k, v in res19.items()},
                    pass_B=t19_pass_b,
                    model_ratios={k: {m: v["models"][m]["ratio_above_below"] for m in MODELS}
                                  for k, v in res19.items()}),
        V.criterion("T20-fig23-spectra", "Figs. 2 and 3, 1 to 12 kHz: mean absolute error of the full model "
                    "(level 2, real air) smaller than that of Gomperts-Kihlman for each 1 mm slit",
                    {k: v["model_mae"] for k, v in t20_detail.items()},
                    {k: v["gk_mae"] for k, v in t20_detail.items()},
                    all(v["model_mae"] < v["gk_mae"] for v in t20_detail.values()),
                    pass_B=all(v["model_mae_passB"] < v["gk_mae_passB"] for v in t20_detail.values()),
                    all_six_slits={k: {m: res20[k]["errors_A"][m]["mae"] for m in MODELS} for k in res20}),
    ]
    out = dict(
        study=NAME,
        question="Do the level-1 and level-2 models explain the peak deficit, the peak shape and the spectra of "
                 "15 slits measured in a diffuse field (Oldham et al. 1991)?",
        code_version=V.code_version(__file__),
        air=air.as_dict(),
        inputs=V.inputs("E15.yaml", "E15_fig2.csv", "E15_fig3.csv", "E15_fig4.csv"),
        conditions=dict(length_m=LENGTH, mount="mid", gk_constants=dict(m=GK_M, n=GK_N),
                        temperature_note="20 degC assumed; the paper gives no temperature",
                        width_152p4_3mm="3.2 mm, as printed in the Fig. 2 panel"),
        models=dict(L1="level 1, infinite mid-wall slit, tau_diffuse to 90 degrees",
                    L2="level 2, finite slit 500 mm, finite_slit_leak_area / (w l)",
                    GK="Gomperts-Kihlman, Eq. (2) of the paper, m = 8, n = 1",
                    deficit="TL minimum of the model in [0.7, 1.5] f1_GK minus the TL minimum of GK",
                    loss_only_on_GK="20 log10(1 + rho), rho = delta_eff(f1) d / (2 w^2)",
                    closed_form_C14="5 log10(d / 2w) - 1.02 + 15 log10(1 + rho)"),
        criteria=crit,
        summary=V.summary(crit),
        results=dict(
            T18=dict(rows=rows18, stats=stats18,
                     digitizing_error_dB=V.digitizing_error([r["dTL_dB_A"] for r in fig4],
                                                            [r["dTL_dB_B"] for r in fig4]),
                     fig4_vs_spectra={k: dict(fig4_deficit_dB=next(r["dTL_dB_A"] for r in fig4
                                                                   if r["depth_mm"] == v["depth_mm"]
                                                                   and r["width_mm"] == v["width_mm"]),
                                              spectra_deficit_dB=v["first_resonance_A"]["deficit_dB"])
                                      for k, v in meta["digitizing"]["spectra"].items()}),
            T19=res19,
            T20={k: {kk: vv for kk, vv in v.items() if kk not in ("f_kHz", "measured_A", "model_TL_dB")}
                 for k, v in res20.items()},
            spectra_digitizing_error_dB={k: dict(rms=v["measured_rms_diff_dB"], max_abs=v["measured_max_abs_diff_dB"])
                                         for k, v in meta["digitizing"]["spectra"].items()},
        ),
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, crit)
    return out


if __name__ == "__main__":
    main()
