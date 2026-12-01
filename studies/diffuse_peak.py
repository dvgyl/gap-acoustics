"""C14 and the onset law: the peak of the diffuse-field spectrum of a long slit.

A narrow-band measurement in a diffuse field gives the largest
transmission near the first resonance. Two forms of one law give it.

Onset law. Near the resonance one plane wave sees a line of height H
(sigma at normal incidence, m per m), half-width Gamma at half power (Hz)
and centre f0 + b s^2 (s: fraction of the wavevector along the slit). The
angle integral of the line is

    tau_diff(f) = (pi H / w) sqrt(Gamma / b) Re[(x + i)^(-1/2)],   x = (f - f0) / Gamma.

Its largest value is at x = 1/sqrt(3), where Re[(x + i)^(-1/2)] = R_MAX = 0.80593.

C14 (closed form). With the line of a slit, H = (lambda_1/pi) (1+rho)^-2,
Gamma = f_1 w (1+rho) / d_eff and b = f_1 / 2, the peak is

    tau_peak = I_MAX (2 lambda_1 / (pi w)) sqrt(2 w / d_eff) (1 + rho)^(-3/2),
    rho = delta_eff d / (2 w^2) at the first resonance f_1,  I_MAX = (pi/2) R_MAX = 1.26595.

The two forms are the same law (agreement row F2). This study shows the
identity numerically and tests both against level 1 for depths 24, 40, 80 mm
and widths 0.25 to 8 mm, with and without loss (test T22). The onset law
takes H, Gamma and b from level-1 spectra for one plane wave; C14 takes
them from the formulas above.

T22 has three parts:
  absolute peak  C14 against the level-1 peak: without loss within 0.5 dB
                 for w <= 2 mm; with loss within 1 dB for rho <= 4.
  loss ratio     the level-1 ratio of the lossy and lossless peaks against
                 (1 + rho)^(-3/2): within 1 dB for rho <= 4.
  narrow line    the exponent of the peak against the total line width at a
                 fixed geometry, from a scaled viscosity (a model switch): -3/2
                 for a narrow line (criterion of this study, set before the
                 run: within 0.1 for Gamma/f0 from 0.006 to 0.015), and how
                 it steepens at larger Gamma/f0.
The table of the three exponents (one angle -2, diffuse peak -3/2, diffuse
band above the peak -1) is measured the same way.

Test T14 (claim C12, the Abel law) is here too: the direct angle integral
against the transform of the normal-incidence spectrum,
    A_leak(k) = (4 / k^2) integral_0^k T0(kappa) kappa dkappa / sqrt(k^2 - kappa^2),
for three gap shapes. With loss, T0 is computed with the boundary layers of
the frequency of k (the viscosity scaled by kappa / k).

Writes results/diffuse_peak.json.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize

from gap_acoustics import Air, Branch, Segment, SlitGap, bands, laws, leak_area, sigma_tl, tau_diffuse
from gap_acoustics.incidence import integrate_adaptive, transfer_admittance
from studies import write_result

NAME = "diffuse_peak"
AIR = Air()
R_MAX = (3.0 / 4.0) ** 0.25 * np.sqrt(3.0) / 2.0    # max of Re[(x + i)^(-1/2)], at x = 1/sqrt(3)
I_MAX = np.pi / 2.0 * R_MAX
X_PEAK = 1.0 / np.sqrt(3.0)
DEPTHS = (0.024, 0.04, 0.08)
WIDTHS = (8e-3, 4e-3, 2e-3, 1e-3, 0.7e-3, 0.5e-3, 0.35e-3, 0.25e-3)
S_CURV = 0.05                       # angle at which the curvature b is measured
RTOL = 1e-6                         # angle integral of level 1
ONSET_X = np.linspace(-1.0, 1.5, 41)
EXCESS_S = (0.0, 0.3, 0.6, 1.0)     # angle ranges of the excess of the onset law
LINE_S = (0.2, 0.4, 0.6)            # angles at which H(s) and the bend of f_res(s) are given
T22 = {"lossless_max_dB": 0.5, "lossless_max_width_m": 2e-3, "lossy_max_dB": 1.0, "max_rho": 4.0,
       "ratio_max_dB": 1.0, "narrow_gamma_over_f0": (0.006, 0.015), "narrow_slope": -1.5, "narrow_slope_tol": 0.1}
# Loss scaling at fixed geometry: the viscosity is scaled so that rho(f1) takes these values.
SCALING_GEOMETRIES = ({"label": "narrow line", "depth_m": 0.08, "width_m": 0.5e-3},
                      {"label": "medium line", "depth_m": 0.04, "width_m": 1e-3},
                      {"label": "door width", "depth_m": 0.04, "width_m": 2e-3})
RHO_TARGETS = tuple(float(r) for r in np.geomspace(0.02, 40.0, 23))
X_ABOVE = 1.3                       # the diffuse band above the peak: f = X_ABOVE f1 (lossless f1)
FIT_MIN_RHO = 0.3                   # width sweep fit of the exponent (round 3), real air
# T14
ABEL_WIDTHS = (0.1e-3, 0.3e-3, 1e-3, 2e-3)
ABEL_F = bands.centres(250.0, 8000.0)
ABEL_MIN_WIDTH_LOSSY = 0.3e-3
T14 = {"lossless_max_dB": 0.05, "lossy_max_dB": 0.5, "lossy_min_width_m": ABEL_MIN_WIDTH_LOSSY}


@dataclass(frozen=True)
class ScaledAir(Air):
    """Air with the viscosity scaled by `loss_scale` (a model switch for the loss checks).

    Both boundary layers scale as sqrt(loss_scale). The density and the speed of sound do not change.
    """

    loss_scale: float = 1.0

    @property
    def mu(self) -> float:
        return super().mu * self.loss_scale

    def as_dict(self) -> dict:
        return {**super().as_dict(), "loss_scale": self.loss_scale}


# ---------------------------------------------------------------- the two forms of the law

def onset_shape(x):
    """Re[(x + i)^(-1/2)]: the angle integral of a narrow Lorentzian line, divided by pi/2."""
    return np.real(1.0 / np.sqrt(np.asarray(x, float) + 1j))


def c14_shape(a):
    """I(a) of claim C14: (pi/2) sqrt((sqrt(a^2 + 1) + a) / (2 (a^2 + 1)))."""
    a = np.asarray(a, float)
    return np.pi / 2.0 * np.sqrt((np.sqrt(a * a + 1.0) + a) / (2.0 * (a * a + 1.0)))


def onset_law(f, f0, H, gamma, b, width):
    """tau_diff(f) of the onset law."""
    return np.pi * H / width * np.sqrt(gamma / b) * onset_shape((np.asarray(f, float) - f0) / gamma)


def onset_peak(H, gamma, b, width):
    return np.pi * H / width * np.sqrt(gamma / b) * R_MAX


def c14(width, depth, lossy, air: Air = AIR):
    """Closed form C14 and the slit line parameters (H, Gamma, b) that turn the onset law into it."""
    f1 = laws.resonance_frequency(width, depth, 1, air, lossy)
    deff = float(laws.effective_depth(width, depth, f1, 1, air, lossy))
    lam1 = air.c0 / f1
    rho = float(air.delta_eff(f1)) * depth / (2.0 * width**2) if lossy else 0.0
    tau = I_MAX * (2.0 * lam1 / (np.pi * width)) * np.sqrt(2.0 * width / deff) * (1.0 + rho) ** -1.5
    return {"f1_hz": f1, "lambda1_m": lam1, "d_eff_m": deff, "rho": rho, "tau_peak": tau,
            "line": {"H_m": lam1 / np.pi / (1.0 + rho) ** 2, "gamma_hz": f1 * width * (1.0 + rho) / deff, "b_hz": f1 / 2.0}}


def identity_check():
    """The two forms agree: shape functions, the angle integral, and C14 from the onset law."""
    a = np.linspace(-6.0, 6.0, 2401)
    shape = float(np.max(np.abs(c14_shape(a) - np.pi / 2.0 * onset_shape(a))))
    quad = []
    for x in (-2.0, -0.5, 0.0, X_PEAK, 1.0, 3.0):
        val = integrate.quad(lambda u: 1.0 / (1.0 + (x - u * u) ** 2), 0.0, np.inf, limit=400, epsabs=1e-13)[0]
        quad.append({"x": x, "integral": val, "law": float(np.pi / 2.0 * onset_shape(x))})
    peak = optimize.minimize_scalar(lambda x: -onset_shape(x), bounds=(0.0, 2.0), method="bounded",
                                    options={"xatol": 1e-10})
    slits = []
    for d in DEPTHS:
        for w in (0.5e-3, 2e-3):
            for lossy in (False, True):
                c = c14(w, d, lossy)
                ln = c["line"]
                via_onset = onset_peak(ln["H_m"], ln["gamma_hz"], ln["b_hz"], w)
                slits.append({"depth_m": d, "width_m": w, "lossy": lossy, "c14": c["tau_peak"], "onset_law": via_onset,
                              "relative_difference": via_onset / c["tau_peak"] - 1.0})
    return {"max_abs_shape_difference": shape, "angle_integral": quad,
            "max_abs_angle_integral_error": max(abs(q["integral"] - q["law"]) for q in quad),
            "x_peak": float(peak.x), "x_peak_law": X_PEAK, "R_max": float(-peak.fun), "R_max_law": R_MAX,
            "I_max": I_MAX, "I_max_claim": 1.266, "slits": slits,
            "max_abs_slit_difference": max(abs(s["relative_difference"]) for s in slits)}


# ---------------------------------------------------------------- level 1

def _maximum(fun, lo, hi, n=401):
    """(x, value, interior) of the largest value of a vectorized fun on [lo, hi]."""
    grid = np.linspace(lo, hi, n)
    v = np.asarray(fun(grid), float)
    i = int(np.argmax(v))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, n - 1)]
    res = optimize.minimize_scalar(lambda x: -float(np.asarray(fun(np.array([x])), float)[0]), bounds=(a, b),
                                   method="bounded", options={"xatol": 1e-9 * hi})
    return float(res.x), float(-res.fun), bool(0 < i < n - 1)


def line(gap, f_guess, s, air, lossy):
    """Resonance of one plane wave: centre f_r (Hz), height H (m), half-width at half power (Hz)."""
    fun = lambda f: sigma_tl(gap, f, s, air, lossy)  # noqa: E731
    fr, H, interior = _maximum(fun, 0.5 * f_guess, 1.5 * f_guess, 801)
    half = lambda f: float(sigma_tl(gap, f, s, air, lossy)) - H / 2.0  # noqa: E731
    grid = np.linspace(0.3 * fr, fr, 701)
    below = grid[np.asarray(fun(grid)) < H / 2.0]
    grid_hi = np.linspace(fr, 1.8 * fr, 801)
    above = grid_hi[np.asarray(fun(grid_hi)) < H / 2.0]
    if not interior or below.size == 0 or above.size == 0:
        return {"f_hz": fr, "H_m": H, "gamma_hz": None, "interior": interior}
    lo = optimize.brentq(half, below[-1], fr, xtol=1e-10 * fr)
    hi = optimize.brentq(half, fr, above[0], xtol=1e-10 * fr)
    return {"f_hz": fr, "H_m": H, "gamma_hz": 0.5 * (hi - lo), "interior": interior, "half_power_hz": [lo, hi]}


def diffuse_peak_level1(gap, f0, gamma, air, lossy):
    """Largest tau_diffuse near the first resonance (single frequencies)."""
    fun = lambda f: tau_diffuse(gap, f, air, lossy, rtol=RTOL)  # noqa: E731
    lo, hi = max(f0 - 2.0 * gamma, 0.5 * f0), f0 + 6.0 * gamma
    fp, tp, interior = _maximum(fun, lo, hi, 61)
    if not interior:            # a broad line: widen the window once
        fp, tp, interior = _maximum(fun, max(f0 - 4.0 * gamma, 0.3 * f0), f0 + 12.0 * gamma, 121)
    return fp, tp, interior


def case(width, depth, lossy, air: Air = AIR, details: bool = True):
    """Level 1 against the onset law and C14 for one slit."""
    gap = SlitGap.straight(width, depth)
    c = c14(width, depth, lossy, air)
    ln0 = line(gap, c["f1_hz"], 0.0, air, lossy)
    out = {"width_m": width, "depth_m": depth, "lossy": lossy, "c14": c, "line_s0": ln0,
           "kw_at_f1": float(air.k(c["f1_hz"]) * width)}
    if ln0["gamma_hz"] is None:
        out["status"] = "no clean line at normal incidence"
        return out
    f0, H, G = ln0["f_hz"], ln0["H_m"], ln0["gamma_hz"]
    fs = _maximum(lambda f: sigma_tl(gap, f, S_CURV, air, lossy), f0 - 2.0 * G, f0 + 2.0 * G, 401)[0]
    b = (fs - f0) / S_CURV**2
    fp, tp, interior = diffuse_peak_level1(gap, f0, G, air, lossy)
    tau_onset = onset_peak(H, G, b, width)
    out.update({"f0_hz": f0, "H_m": H, "gamma_hz": G, "gamma_over_f0": G / f0, "b_hz": b,
                "level1_peak": {"f_hz": fp, "tau": tp, "x": (fp - f0) / G, "interior": interior},
                "onset_law_peak": tau_onset,
                "error_dB": {"c14": 10 * np.log10(c["tau_peak"] / tp), "onset_law": 10 * np.log10(tau_onset / tp)},
                "line_vs_closed_form": {"H": H / c["line"]["H_m"], "gamma": G / c["line"]["gamma_hz"], "b": b / c["line"]["b_hz"]},
                "status": "ok"})
    if details:
        f = f0 + G * ONSET_X
        exact = np.asarray(tau_diffuse(gap, f, air, lossy, rtol=RTOL))
        err = 10 * np.log10(onset_law(f, f0, H, G, b, width) / exact)
        out["onset_curve"] = {"x": ONSET_X, "max_abs_error_dB": float(np.max(np.abs(err))), "error_dB": err}
        out["angle_dependence"] = angle_dependence(gap, ln0, b, fp, air, lossy)
    return out


def angle_dependence(gap, ln0, b, fp, air, lossy):
    """Why the onset law sits high at door widths: H(s), the bend of f_res(s), and where the excess lies."""
    f0, H, G = ln0["f_hz"], ln0["H_m"], ln0["gamma_hz"]
    lines = []
    for s in LINE_S:
        ln = line(gap, f0 / np.sqrt(1.0 - s * s), s, air, lossy)
        lines.append({"s": s, "H_over_H0": ln["H_m"] / H, "shift_over_b_s2": (ln["f_hz"] - f0) / (b * s * s),
                      "gamma_over_gamma0": None if ln["gamma_hz"] is None else ln["gamma_hz"] / G})
    # The angle integrand at the level-1 peak frequency: exact sigma(s) against the line of the onset law.
    x = (fp - f0) / G
    u = lambda s: s * np.sqrt(b / G)  # noqa: E731
    model = lambda s: H / (1.0 + (x - u(s) ** 2) ** 2)  # noqa: E731
    excess = []
    for lo, hi in zip(EXCESS_S[:-1], EXCESS_S[1:]):
        ex = integrate.quad(lambda s: float(sigma_tl(gap, fp, s, air, lossy)), lo, hi, limit=400, epsrel=1e-8)[0]
        mo = integrate.quad(model, lo, hi, limit=400, epsrel=1e-10)[0]
        excess.append({"s_range": [lo, hi], "exact": 2.0 * ex, "onset_line": 2.0 * mo})
    beyond = integrate.quad(model, 1.0, np.inf, limit=400, epsrel=1e-10)[0]
    excess.append({"s_range": [1.0, None], "exact": 0.0, "onset_line": 2.0 * beyond})
    return {"lines": lines, "integral_by_angle_m": excess,
            "note": "integral of sigma over s at the level-1 peak frequency (times 2), exact and onset-law line"}


def sweep():
    rows = []
    for d in DEPTHS:
        for w in WIDTHS:
            for lossy in (False, True):
                rows.append(case(w, d, lossy))
            print(f"  peak: d = {d * 1e3:g} mm, w = {w * 1e3:g} mm", flush=True)
    return rows


# ---------------------------------------------------------------- exponents at a fixed geometry

def loss_scaling(geom):
    """Three quantities against the loss at a fixed geometry, from a scaled viscosity."""
    w, d = geom["width_m"], geom["depth_m"]
    gap = SlitGap.straight(w, d)
    f1_real = laws.resonance_frequency(w, d, 1, AIR, True)
    rho_real = float(AIR.delta_eff(f1_real)) * d / (2.0 * w**2)
    f_above = X_ABOVE * laws.resonance_frequency(w, d, 1, AIR, False)
    rows = []
    for target in RHO_TARGETS:
        air = ScaledAir(loss_scale=(target / rho_real) ** 2)
        c = c14(w, d, True, air)
        ln0 = line(gap, c["f1_hz"], 0.0, air, True)
        if ln0["gamma_hz"] is None:
            continue
        fp, tp, interior = diffuse_peak_level1(gap, ln0["f_hz"], ln0["gamma_hz"], air, True)
        terms = laws.diffuse_terms(w, d, f_above, air, True)
        rows.append({"loss_scale": air.loss_scale, "rho_f1": c["rho"], "gamma_over_f0": ln0["gamma_hz"] / ln0["f_hz"],
                     "gamma_hz": ln0["gamma_hz"], "H_m": ln0["H_m"], "tau_peak": tp, "peak_interior": interior,
                     "tau_above": float(tau_diffuse(gap, f_above, air, True, rtol=RTOL)),
                     "rho_above": float((terms["wc"][0] / w) ** 2), "X1_above": float(terms["X"][0])})
    print(f"  loss scaling: {geom['label']}", flush=True)
    return {**geom, "f_above_hz": f_above, "rho_real_air": rho_real, "rows": rows,
            "local_slopes": local_slopes(rows)}


def _slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def local_slopes(rows):
    """d ln(quantity) / d ln(abscissa) between neighbouring loss scales."""
    out = []
    for a, b in zip(rows[:-1], rows[1:]):
        g = np.sqrt(a["gamma_over_f0"] * b["gamma_over_f0"])
        dl = lambda key, x: np.log(b[key] / a[key]) / np.log(x(b) / x(a))  # noqa: E731
        one_plus = lambda key: (lambda r: 1.0 + r[key])  # noqa: E731
        out.append({"gamma_over_f0": float(g),
                    "peak_vs_gamma": float(dl("tau_peak", lambda r: r["gamma_hz"])),
                    "peak_vs_one_plus_rho": float(dl("tau_peak", one_plus("rho_f1"))),
                    "H_vs_one_plus_rho": float(dl("H_m", one_plus("rho_f1"))),
                    "above_vs_one_plus_rho": float(dl("tau_above", one_plus("rho_above")))})
    return out


def fit_in_range(rows, lo, hi):
    sel = [r for r in rows if lo <= r["gamma_over_f0"] <= hi]
    if len(sel) < 2:
        return None
    one = lambda key: [1.0 + r[key] for r in sel]  # noqa: E731
    return {"n": len(sel), "gamma_over_f0": [lo, hi],
            "peak_vs_gamma": _slope([r["gamma_hz"] for r in sel], [r["tau_peak"] for r in sel]),
            "peak_vs_one_plus_rho": _slope(one("rho_f1"), [r["tau_peak"] for r in sel]),
            "H_vs_one_plus_rho": _slope(one("rho_f1"), [r["H_m"] for r in sel]),
            "above_vs_one_plus_rho": _slope(one("rho_above"), [r["tau_above"] for r in sel])}


def exponent_table(scaling):
    narrow = fit_in_range(scaling[0]["rows"], *T22["narrow_gamma_over_f0"])
    door = fit_in_range(scaling[2]["rows"], 0.05, 0.2)
    rows = [("one plane wave, peak (C2)", -2.0, "H_vs_one_plus_rho"),
            ("diffuse field, peak (C14)", -1.5, "peak_vs_one_plus_rho"),
            ("diffuse field, band above the peak (C3b), X1 = 1.3", -1.0, "above_vs_one_plus_rho")]
    return [{"quantity": q, "law": law,
             "narrow_line": None if narrow is None else narrow[key],
             "door_width": None if door is None else door[key]} for q, law, key in rows]


def width_sweep_fit(rows):
    """Round-3 fit: the loss ratio of the peak against 1 + rho over the widths (real air, rho > 0.3)."""
    out = {}
    for d in DEPTHS:
        pairs = []
        for w in WIDTHS:
            a = next(r for r in rows if r["depth_m"] == d and r["width_m"] == w and not r["lossy"])
            b = next(r for r in rows if r["depth_m"] == d and r["width_m"] == w and r["lossy"])
            if a["status"] == "ok" and b["status"] == "ok" and b["c14"]["rho"] > FIT_MIN_RHO:
                pairs.append((1.0 + b["c14"]["rho"], a["level1_peak"]["tau"] / b["level1_peak"]["tau"]))
        out[f"{d * 1e3:g}mm"] = None if len(pairs) < 2 else {"n": len(pairs), "exponent": _slope(*zip(*pairs))}
    return out


# ---------------------------------------------------------------- T22

def t22(rows, scaling):
    ok = [r for r in rows if r["status"] == "ok"]
    ll = [r for r in ok if not r["lossy"] and r["width_m"] <= T22["lossless_max_width_m"]]
    ly = [r for r in ok if r["lossy"] and r["c14"]["rho"] <= T22["max_rho"]]
    ratios = []
    for r in ok:
        if r["lossy"] and r["c14"]["rho"] <= T22["max_rho"]:
            a = next((q for q in ok if not q["lossy"] and q["width_m"] == r["width_m"] and q["depth_m"] == r["depth_m"]), None)
            if a is None:
                continue
            measured = 10 * np.log10(r["level1_peak"]["tau"] / a["level1_peak"]["tau"])
            law = -15.0 * np.log10(1.0 + r["c14"]["rho"])
            ratios.append({"depth_m": r["depth_m"], "width_m": r["width_m"], "rho": r["c14"]["rho"],
                           "level1_dB": measured, "law_dB": law, "error_dB": law - measured})
    worst = lambda sel, key: max(sel, key=lambda r: abs(r["error_dB"][key]))  # noqa: E731

    def part(sel, key, limit):
        w = worst(sel, key)
        by_depth = {f"{d * 1e3:g}mm": max(abs(r["error_dB"][key]) for r in sel if r["depth_m"] == d)
                    for d in DEPTHS if any(r["depth_m"] == d for r in sel)}
        return {"max_abs_error_dB": abs(w["error_dB"][key]), "worst": {"depth_m": w["depth_m"], "width_m": w["width_m"],
                                                                       "error_dB": w["error_dB"][key]},
                "n": len(sel), "by_depth": by_depth, "pass": abs(w["error_dB"][key]) <= limit}

    def span(sel, key):
        return [min(r["error_dB"][key] for r in sel), max(r["error_dB"][key] for r in sel)] if sel else None

    door = [r for r in ok if r["gamma_over_f0"] >= 0.05]
    door_valid = [r for r in door if r["c14"]["rho"] <= T22["max_rho"] and r["kw_at_f1"] <= 0.5]
    ly2 = [r for r in ly if r["width_m"] <= T22["lossless_max_width_m"]]
    wr = max(ratios, key=lambda r: abs(r["error_dB"]))
    narrow = fit_in_range(scaling[0]["rows"], *T22["narrow_gamma_over_f0"])
    narrow_pass = narrow is not None and abs(narrow["peak_vs_gamma"] - T22["narrow_slope"]) <= T22["narrow_slope_tol"]
    return {
        "claim": "C14 and the onset law (F2)",
        "absolute_peak": {
            "lossless_c14": {**part(ll, "c14", T22["lossless_max_dB"]), "criterion": "within 0.5 dB for w <= 2 mm"},
            "lossy_c14": {**part(ly, "c14", T22["lossy_max_dB"]), "criterion": "within 1 dB for rho <= 4"},
            "lossy_c14_w_le_2mm": part(ly2, "c14", T22["lossy_max_dB"]),
            "lossless_onset_law": part(ll, "onset_law", T22["lossless_max_dB"]),
            "lossy_onset_law": part(ly, "onset_law", T22["lossy_max_dB"]),
            "lossy_onset_law_w_le_2mm": part(ly2, "onset_law", T22["lossy_max_dB"]),
            "door_widths_gamma_over_f0_ge_0.05": {
                "c14_error_dB": span(door, "c14"), "onset_law_error_dB": span(door, "onset_law"), "n": len(door),
                "with_rho_le_4_and_kw_le_0.5": {"c14_error_dB": span(door_valid, "c14"),
                                                "onset_law_error_dB": span(door_valid, "onset_law"), "n": len(door_valid)}}},
        "loss_ratio": {"criterion": "level-1 ratio of the lossy and lossless peaks against -15 log10(1 + rho), within 1 dB for rho <= 4",
                       "rows": ratios, "max_abs_error_dB": abs(wr["error_dB"]), "worst": wr,
                       "pass": abs(wr["error_dB"]) <= T22["ratio_max_dB"]},
        "narrow_line": {"criterion": "slope of the peak against Gamma at a fixed geometry (scaled viscosity), "
                                     "Gamma/f0 from 0.006 to 0.015: within 0.1 of -1.5 (set by this study before the run)",
                        "fit": narrow, "pass": narrow_pass,
                        "steepening": [{"gamma_over_f0": s["gamma_over_f0"], "slope": s["peak_vs_gamma"]}
                                       for g in scaling for s in g["local_slopes"]]},
        "fitted_exponent_width_sweep": width_sweep_fit(rows),
        "pass": None}


# ---------------------------------------------------------------- T14: the Abel law

def abel_shapes(width):
    """Straight slit, a stepped gap (clearance 2 mm x 40 mm, then w x 12 mm), and a slit with a groove."""
    stepped = SlitGap.straight(2e-3, 52e-3) if width >= 2e-3 else SlitGap((Segment(2e-3, 40e-3), Segment(width, 12e-3)))
    return {"straight": SlitGap.straight(width, 40e-3), "stepped": stepped,
            "groove": SlitGap.straight(width, 40e-3, branches=(Branch(2e-3, 22e-3),))}


def t0(gap, kappa, f, lossy, layers="f"):
    """Channel transmission at normal incidence for wavenumbers kappa.

    layers "f" (claim C12): the boundary layers of the frequency f of the diffuse field. They
    depend on omega / nu, so scaling the viscosity by f_kappa / f keeps them at their values
    for f while the wave has the wavenumber kappa. layers "own": the layers of f_kappa.
    """
    f_kappa = np.atleast_1d(np.asarray(kappa, float)) * AIR.c0 / (2.0 * np.pi)
    if lossy and layers == "own":
        y, z1, z2 = transfer_admittance(gap, f_kappa, 0.0, AIR, True)
    elif lossy:
        parts = [transfer_admittance(gap, fk, 0.0, ScaledAir(loss_scale=float(fk / f)), True) for fk in f_kappa]
        y, z1, z2 = (np.array([p[i] for p in parts]) for i in range(3))
    else:
        y, z1, z2 = transfer_admittance(gap, f_kappa, 0.0, AIR, False)
    return 4.0 * np.real(z1) * np.real(z2) * np.abs(y) ** 2


def abel_leak(gap, f, lossy, rtol=1e-6, layers="f"):
    """A_leak per metre from the Abel transform, in the form (4/k) integral_0^(pi/2) T0(k sin phi) sin phi dphi."""
    k = float(AIR.k(f))
    phi = np.linspace(1e-6, np.pi / 2.0, 2001)
    vals = t0(gap, k * np.sin(phi), f, lossy, layers)
    peaks = [phi[i] for i in range(1, len(phi) - 1) if vals[i] >= vals[i - 1] and vals[i] > vals[i + 1]]
    step = phi[1] - phi[0]
    bps = sorted({0.0, np.pi / 2.0, *[min(max(p + m * step, 0.0), np.pi / 2.0) for p in peaks for m in (-4, -1, 0, 1, 4)]})
    fun = lambda x: t0(gap, k * np.sin(x), f, lossy, layers) * np.sin(x)  # noqa: E731
    return 4.0 / k * integrate_adaptive(fun, bps, rtol)


def abel_check(widths=ABEL_WIDTHS, freqs=ABEL_F):
    rows = []
    for w in widths:
        for name, gap in abel_shapes(w).items():
            for lossy in (False, True):
                direct = np.asarray(leak_area(gap, freqs, AIR, lossy, rtol=1e-6), float)
                abel = np.array([abel_leak(gap, f, lossy) for f in freqs])
                err = 10 * np.log10(abel / direct)
                row = {"shape": name, "width_m": w, "lossy": lossy, "f_hz": freqs, "direct_m2_per_m": direct,
                       "abel_m2_per_m": abel, "error_dB": err, "max_abs_error_dB": float(np.max(np.abs(err))),
                       "max_abs_error_up_to_2kHz_dB": float(np.max(np.abs(err[freqs <= 2000.0])))}
                if lossy:
                    own = np.array([abel_leak(gap, f, True, layers="own") for f in freqs])
                    row["own_layers_error_dB"] = 10 * np.log10(own / direct)
                    row["own_layers_max_abs_error_dB"] = float(np.max(np.abs(row["own_layers_error_dB"])))
                rows.append(row)
    ll = max(r["max_abs_error_dB"] for r in rows if not r["lossy"])
    lossy_rows = [r for r in rows if r["lossy"] and r["width_m"] >= T14["lossy_min_width_m"]]
    ly = max(r["max_abs_error_dB"] for r in lossy_rows)
    below = [r["max_abs_error_dB"] for r in rows if r["lossy"] and r["width_m"] < T14["lossy_min_width_m"]]
    return {"claim": "C12", "test": "direct angle integral (level 1) against the Abel transform of the normal-incidence spectrum, 3 shapes",
            "criterion": "within 0.05 dB without loss; within 0.5 dB with loss for w >= 0.3 mm",
            "shapes": "straight w x 40 mm; stepped 2 x 40 mm then w x 12 mm; straight w x 40 mm with a continuous groove 2 x 22 mm at mid-depth",
            "rows": rows, "max_abs_error_lossless_dB": ll, "max_abs_error_lossy_dB": ly,
            "max_abs_error_lossy_below_0.3mm_dB": max(below) if below else None,
            "max_abs_error_lossy_up_to_2kHz_dB": max(r["max_abs_error_up_to_2kHz_dB"] for r in lossy_rows),
            "max_abs_error_lossy_own_layers_dB": max(r["own_layers_max_abs_error_dB"] for r in lossy_rows),
            "worst_lossy": max(({"shape": r["shape"], "width_m": r["width_m"], "f_hz": float(r["f_hz"][i]), "error_dB": float(r["error_dB"][i])}
                                for r in lossy_rows for i in range(len(r["f_hz"]))), key=lambda v: abs(v["error_dB"])),
            "pass": bool(ll <= T14["lossless_max_dB"] and ly <= T14["lossy_max_dB"])}


# ---------------------------------------------------------------- run

def headline(rows, t, table, ident, t14):
    def err(d, w, lossy):
        r = next(r for r in rows if r["depth_m"] == d and r["width_m"] == w and r["lossy"] == lossy)
        return r["error_dB"] if r["status"] == "ok" else None
    return {"identity_max_relative_difference": ident["max_abs_slit_difference"],
            "c14_error_40mm_dB": {f"{w * 1e3:g}mm {'lossy' if L else 'lossless'}": err(0.04, w, L)["c14"]
                                  for w in WIDTHS for L in (False, True) if err(0.04, w, L)},
            "T22_absolute_lossless_pass": t["absolute_peak"]["lossless_c14"]["pass"],
            "T22_absolute_lossy_pass": t["absolute_peak"]["lossy_c14"]["pass"],
            "T22_loss_ratio_pass": t["loss_ratio"]["pass"], "T22_narrow_line_pass": t["narrow_line"]["pass"],
            "narrow_line_slope": None if t["narrow_line"]["fit"] is None else t["narrow_line"]["fit"]["peak_vs_gamma"],
            "exponents": {r["quantity"]: {"law": r["law"], "narrow_line": r["narrow_line"], "door_width": r["door_width"]}
                          for r in table},
            "T14_pass": t14["pass"]}


def run():
    ident = identity_check()
    rows = sweep()
    scaling = [loss_scaling(g) for g in SCALING_GEOMETRIES]
    t = t22(rows, scaling)
    parts = (t["absolute_peak"]["lossless_c14"]["pass"], t["absolute_peak"]["lossy_c14"]["pass"],
             t["loss_ratio"]["pass"], t["narrow_line"]["pass"])
    t["pass"] = all(parts)
    table = exponent_table(scaling)
    t14 = abel_check()
    print("  T14 done", flush=True)
    data = {"identity": ident, "cases": rows, "loss_scaling": scaling, "exponent_table": table,
            "tests": {"T22": t, "T14": t14}}
    data["headline"] = headline(rows, t, table, ident, t14)
    inputs = {"depths_m": DEPTHS, "widths_m": WIDTHS, "s_curvature": S_CURV, "rtol": RTOL, "onset_x": ONSET_X,
              "T22": T22, "scaling_geometries": SCALING_GEOMETRIES, "rho_targets": RHO_TARGETS, "x_above": X_ABOVE,
              "fit_min_rho": FIT_MIN_RHO, "T14": T14, "abel_widths_m": ABEL_WIDTHS, "abel_f_hz": ABEL_F,
              "level": "tl", "mount": "mid", "max_angle_deg": 90.0,
              "loss_scaling": "ScaledAir: viscosity times loss_scale (both boundary layers scale as its square root)"}
    path = write_result(NAME, data, inputs, AIR)
    for k in ("lossless_c14", "lossy_c14"):
        v = t["absolute_peak"][k]
        print(f"  T22 {k}: max {v['max_abs_error_dB']:.3f} dB, pass = {v['pass']}")
    print(f"  T22 loss ratio: max {t['loss_ratio']['max_abs_error_dB']:.3f} dB, pass = {t['loss_ratio']['pass']}")
    print(f"  T22 narrow line: {t['narrow_line']['fit']}, pass = {t['narrow_line']['pass']}")
    print(f"  T14: lossless {t14['max_abs_error_lossless_dB']:.4f} dB, lossy {t14['max_abs_error_lossy_dB']:.3f} dB, pass = {t14['pass']}")
    print(f"  wrote {path}")
    return data


if __name__ == "__main__":
    run()
