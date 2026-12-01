"""D2: the diffuse-field leak law (claim C3) against the exact angle integral.

Level 1 with the exact channel functions. Depths 20, 40 and 80 mm, widths
0.1 to 8 mm. Writes results/diffuse_law.json with the data of figures F2
(tau_d against f/f_1 without loss, on the curve G) and F3 (tau_d / G against
w / w_c,1 for all depths, widths and frequencies, with the fitted exponent).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from gap_acoustics import Air, SlitGap, bands, laws, sigma, tau_diffuse
from gap_acoustics.incidence import integrate_adaptive
from studies import write_result

AIR = Air()
DEPTHS = (0.02, 0.04, 0.08)
WIDTHS = tuple(float(w) for w in np.geomspace(0.1e-3, 8e-3, 14))
X_TEST = (1.12, 1.16, 1.20, 1.24, 1.28, 1.32, 1.36)    # strictly inside 1.1 < X_1 < 1.4
X_SHOW = (1.5, 1.7, 1.9)                               # outside the test range, for the figure
F2_DEPTH = 0.04
F2_WIDTHS = (0.1e-3, 0.25e-3, 0.5e-3, 1e-3, 2e-3, 4e-3, 8e-3)
NARROW_KW = 0.5            # narrow-channel limit of the level-1 model
CRIT_DB = 1.0              # claim C3: closed form within 1 dB
EXPONENT, EXPONENT_TOL = -1.0, 0.15
HEADLINE_DEPTH = 0.04
HEADLINE_F = (100.0, 10000.0)


def db(a, b):
    return 10.0 * np.log10(np.asarray(a, float) / np.asarray(b, float))


def freq_at_X(w, d, X1, lossy):
    """Frequency where X_1 (row A1) equals X1."""
    guess = X1 * AIR.c0 / (2.0 * d)
    return optimize.brentq(lambda f: float(laws.X_n(w, d, f, 1, AIR, lossy)) - X1,
                           0.2 * guess, 5.0 * guess, xtol=1e-10 * guess)


def law_points():
    """Exact tau_d and the closed form on the grid (depth, width, X_1), with and without loss."""
    rows = []
    for d in DEPTHS:
        for w in WIDTHS:
            g = SlitGap.straight(w, d)
            xs = np.array(X_TEST + X_SHOW)
            for lossy in (True, False):
                f = np.array([freq_at_X(w, d, x, lossy) for x in xs])
                exact = np.asarray(tau_diffuse(g, f, AIR, lossy))
                law = np.asarray(laws.tau_diffuse_law(w, d, f, AIR, lossy))
                t = laws.diffuse_terms(w, d, f, AIR, lossy)
                watt = laws.attenuation_width(d, f, AIR)
                for i, x in enumerate(xs):
                    rows.append({
                        "depth_m": d, "width_m": w, "lossy": lossy, "X1": float(t["X"][0][i]),
                        "f_hz": float(f[i]), "tau_exact": float(exact[i]), "tau_law": float(law[i]),
                        "G": float(t["G"][0][i]), "wc1_m": float(t["wc"][0][i]),
                        "watt_m": float(watt[i]), "kw": float(AIR.k(f[i]) * w),
                        "diff_dB": float(db(exact[i], law[i])),
                        "in_test_range": bool(1.1 < x < 1.4),
                    })
    return rows


def _worst(sel):
    if not sel:
        return None, None
    r = max(sel, key=lambda r: abs(r["diff_dB"]))
    return abs(r["diff_dB"]), {k: r[k] for k in ("depth_m", "width_m", "X1", "f_hz", "diff_dB")}


def _by_bin(sel, key, edges):
    """Largest |difference| in each bin of key(row), and the number of points."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = [r for r in sel if lo <= key(r) < hi]
        v, _ = _worst(part)
        out.append({"from": lo, "to": hi, "n_points": len(part), "max_abs_dB": v})
    return out


def _test(claim, test, sel, extra=None):
    v, where = _worst(sel)
    rec = {"claim": claim, "test": test, "criterion": f"|difference| <= {CRIT_DB} dB", "max_abs_dB": v,
           "n_points": len(sel), "n_fail": sum(abs(r["diff_dB"]) > CRIT_DB for r in sel), "worst": where,
           "pass": bool(v is not None and v <= CRIT_DB)}
    rec["by_width_over_depth"] = _by_bin(sel, lambda r: r["width_m"] / r["depth_m"], [0.0, 0.025, 0.05, 0.1, 0.2, 0.5])
    rec["by_X1"] = _by_bin(sel, lambda r: r["X1"], [1.1, 1.15, 1.2, 1.3, 1.4])
    return {**rec, **(extra or {})}


def verdicts(rows):
    """Falsification tests of claim C3 (with rows A1 and A2 of the agreement)."""
    valid = [r for r in rows if r["in_test_range"] and r["kw"] < NARROW_KW]
    out = {}
    out["C3_closed_form_w_ge_wc"] = _test(
        "C3", "closed form against the angle integral, real air, 1.1 < X_1 < 1.4, w >= w_c,1, k w < 0.5",
        [r for r in valid if r["lossy"] and r["width_m"] >= r["wc1_m"]])
    sel = [r for r in valid if r["lossy"] and laws.MUCH * r["watt_m"] <= r["width_m"] < r["wc1_m"]]
    out["C3_closed_form_watt_to_wc"] = _test(
        "C3 (row A2)", "closed form against the angle integral, real air, 1.1 < X_1 < 1.4, 3 w_att <= w < w_c,1, k w < 0.5",
        sel, {"by_width_over_watt": _by_bin(sel, lambda r: r["width_m"] / r["watt_m"], [3.0, 4.0, 5.0, 7.0, 10.0, 1e9])})
    out["C3a_lossless_one_curve"] = _test(
        "C3a", "no loss: angle integral against G(X_1) for all widths, 1.1 < X_1 < 1.4, k w < 0.5",
        [r for r in valid if not r["lossy"]])

    fit = fit_exponent([r for r in valid if r["lossy"] and r["width_m"] >= laws.MUCH * r["watt_m"]])
    out["C3b_exponent"] = {
        "claim": "C3b", "test": "fit tau_d / G = [1 + (w_c,1/w)^2]^p, real air, 1.1 < X_1 < 1.4, w >= 3 w_att, k w < 0.5",
        "criterion": f"p within {EXPONENT} +- {EXPONENT_TOL}", **fit,
        "pass": bool(abs(fit["p"] - EXPONENT) <= EXPONENT_TOL)}
    return out


def fit_exponent(sel):
    """Least squares of ln(tau_d / G) = p ln(1 + x^-2), x = w / w_c,1."""
    x = np.array([r["width_m"] / r["wc1_m"] for r in sel])
    y = np.log(np.array([r["tau_exact"] / r["G"] for r in sel]))
    u = np.log1p(x**-2)
    p = float(np.sum(u * y) / np.sum(u * u))
    res = y - p * u
    se = float(np.sqrt(np.sum(res**2) / (len(y) - 1) / np.sum(u * u)))
    return {"p": p, "p_standard_error": se, "n_points": len(sel), "rms_residual_dB": float(10 / np.log(10) * np.sqrt(np.mean(res**2)))}


def figure_F2():
    """tau_d against X_1 = f/f_1 without loss (and with loss) for seven widths, d = 40 mm."""
    base = np.linspace(0.2, 3.0, 281)
    near = np.concatenate([n + np.array([-1e-2, -3e-3, -1e-3, 0, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2]) for n in (1, 2, 3)])
    X = np.unique(np.concatenate([base, near]))
    X = X[(X > 0.0) & (X <= 3.0)]
    curves = []
    for w in F2_WIDTHS:
        g = SlitGap.straight(w, F2_DEPTH)
        f1 = laws.resonance_frequency(w, F2_DEPTH, 1, AIR, lossy=False)
        f = X * f1
        curves.append({
            "width_m": w, "f1_lossless_hz": f1,
            "tau_lossless": tau_diffuse(g, f, AIR, False),
            "tau_real_air": tau_diffuse(g, f, AIR, True),
            "kw_max": float(AIR.k(f[-1]) * w),
        })
    Xg = np.unique(np.concatenate([X, 1.0 + np.geomspace(1e-5, 1e-2, 30), 2.0 + np.geomspace(1e-5, 1e-2, 30)]))
    return {"depth_m": F2_DEPTH, "X1": X, "curves": curves, "G_curve": {"X1": Xg, "G": laws.G(Xg)},
            "note": "X1 = f / f_1 with the lossless f_1 of each width. tau_real_air is on the same frequencies."}


def figure_F3(rows):
    """Every lossy point: x = w / w_c,1 and y = tau_d / G, with the law 1 / (1 + x^-2)."""
    sel = [r for r in rows if r["lossy"]]
    xl = np.geomspace(0.03, 30.0, 200)
    return {
        "points": [{"depth_m": r["depth_m"], "width_m": r["width_m"], "X1": r["X1"], "f_hz": r["f_hz"],
                    "x": r["width_m"] / r["wc1_m"], "y": r["tau_exact"] / r["G"],
                    "w_over_watt": r["width_m"] / r["watt_m"], "kw": r["kw"],
                    "in_test_range": r["in_test_range"], "in_fit": bool(r["in_test_range"] and r["kw"] < NARROW_KW
                                                                         and r["width_m"] >= laws.MUCH * r["watt_m"])}
                   for r in sel],
        "law_curve": {"x": xl, "y": 1.0 / (1.0 + xl**-2)},
    }


def area_check():
    """Claim C3c: the area under the first resonance (in X_1) equals that of twice normal incidence.

    No loss, w = 0.1 mm, d = 40 mm. Diffuse: integral of tau_d over 0 < X_1 < 1.9 plus the
    closed-form tail of G_1 above 1.9. Twice normal incidence: integral of 2 sigma(0)/w over
    the same range. The closed form gives 4 per resonance.
    """
    w, d, top = 0.1e-3, 0.04, 1.9
    g = SlitGap.straight(w, d)
    f1 = laws.resonance_frequency(w, d, 1, AIR, lossy=False)
    bp = [1e-3, 0.5, 0.9, 0.99, 0.995, 0.999, 1.0, 1.0005, 1.001, 1.002, 1.005, 1.01, 1.03, 1.1, 1.5, top]
    diffuse = integrate_adaptive(lambda X: tau_diffuse(g, X * f1, AIR, False), bp, rtol=1e-6)
    normal = integrate_adaptive(lambda X: 2.0 * sigma(g, X * f1, 0.0, AIR, lossy=False) / w, bp, rtol=1e-6)
    tail = 4.0 * (1.0 - np.sqrt(top**2 - 1.0) / top)
    total = diffuse + tail
    return {"claim": "C3c", "test": "area in X_1 under the first resonance: diffuse field against twice normal incidence, no loss, w = 0.1 mm, d = 40 mm",
            "diffuse_area": total, "diffuse_area_numeric_part": diffuse, "closed_form_tail_above_1p9": tail,
            "twice_normal_area": normal, "difference_dB": float(db(total, normal)),
            "criterion": None, "pass": None, "note": "The plan gives no numerical criterion for C3c. The closed form gives 4 plus the sub-resonant background."}


def _max_over_f(g, lossy):
    """(f, tau_d) at the largest tau_d over HEADLINE_F, inside k w < 0.5."""
    f = np.geomspace(*HEADLINE_F, 1201)
    ok = AIR.k(f) * g.width < NARROW_KW
    t = np.where(ok, tau_diffuse(g, f, AIR, lossy), np.nan)
    i = int(np.nanargmax(t))
    lo, hi = f[max(i - 1, 0)], f[min(i + 1, f.size - 1)]
    res = optimize.minimize_scalar(lambda x: -tau_diffuse(g, x, AIR, lossy), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-3})
    return float(res.x), float(-res.fun)


def headline():
    """The largest tau_d (transmitted power over the power on the open area), d = 40 mm, w = 0.1 to 8 mm.

    Single frequencies and third-octave band means (100 Hz to 10 kHz), k w < 0.5.
    """
    widths = np.geomspace(0.1e-3, 8e-3, 41)
    fc = bands.nominal(*HEADLINE_F)
    pts = bands.band_points(fc)
    out = {"depth_m": HEADLINE_DEPTH, "widths_m": widths}
    for lossy, key in ((True, "real_air"), (False, "lossless")):
        single, band = [], []
        for w in widths:
            g = SlitGap.straight(float(w), HEADLINE_DEPTH)
            single.append(_max_over_f(g, lossy))
            okb = AIR.k(pts.max(axis=1)) * w < NARROW_KW
            tb = np.asarray(tau_diffuse(g, pts.ravel(), AIR, lossy)).reshape(pts.shape).mean(axis=1)
            tb = np.where(okb, tb, np.nan)
            j = int(np.nanargmax(tb))
            band.append((float(fc[j]), float(tb[j])))
        i = int(np.argmax([t for _, t in single]))
        j = int(np.argmax([t for _, t in band]))
        out[key] = {
            "single_max_tau_d": [t for _, t in single], "single_f_hz": [f for f, _ in single],
            "band_max_tau_d": [t for _, t in band], "band_hz": [b for b, _ in band],
            "largest_single": {"tau_d": single[i][1], "width_m": float(widths[i]), "f_hz": single[i][0]},
            "largest_band": {"tau_d_band": band[j][1], "width_m": float(widths[j]), "band_hz": band[j][0]},
        }
    out["note"] = ("Without loss the single-frequency maximum grows without limit as w -> 0, because only the "
                   "line width cuts the onset at f_1; quote the band value for ideal air.")
    return out


def run():
    rows = law_points()
    data = {
        "points": rows,
        "verdicts": {**verdicts(rows), "C3c_area": area_check()},
        "F2": figure_F2(),
        "F3": figure_F3(rows),
        "headline": headline(),
    }
    inputs = {"depths_m": DEPTHS, "widths_m": WIDTHS, "X1_test": X_TEST, "X1_show": X_SHOW,
              "level": "tl", "max_angle_deg": 90.0, "narrow_kw_limit": NARROW_KW, "much": laws.MUCH,
              "X1_definition": "Re(k_s) d_eff / pi (row A1); without loss k d_eff / pi = f / f_1"}
    write_result("diffuse_law", data, inputs, AIR)
    for k, v in data["verdicts"].items():
        print(f"  {k}: pass={v['pass']}")


if __name__ == "__main__":
    run()
