"""Validation E1: resonance frequency of a narrow slit against slit width.

Data: Ward et al. 2015, as replotted by Brandao, Holley and Schnitzer 2020
(arXiv:2006.04276), Fig. 4 (single slit, plate 35 mm) and Fig. 7 (slit array,
plate 19.8 mm, period w + 2.91 mm). Air at 20 degC. No fitted parameter.

Model: the fundamental resonance is the frequency of the largest transmission
at normal incidence.
- Fig. 4: level 1 of the library, sigma(SlitGap.straight(w, d), f).
- Fig. 7: the library has no periodic slit array. This study couples the
  library's channel model (network.segment_matrix) to the radiation impedance
  of a periodic array of slits, computed here (see `array_mouth_impedance`).

Criteria (plan section 6.1, E1):
- root-mean-square relative frequency error <= 1 %, with no fit;
- for w <= 1 mm the error of the lossless model is at least 3 times larger.

Run from the project folder: python studies/validate_E1.py
"""
from __future__ import annotations

import numpy as np

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
from gap_acoustics import network  # noqa: E402

NAME = "validate_E1"


def single_slit_peak(w, d, air, lossy):
    gap = ga.SlitGap.straight(w, d)
    f0 = air.c0 / (2 * d)
    return V.peak_frequency(lambda f: ga.sigma(gap, f, 0.0, air, lossy), 0.70 * f0, 1.02 * f0)


def array_mouth_impedance(w, period, f, air, n_orders=4000):
    """Radiation impedance of one slit mouth in an infinite periodic array, normal incidence.

    Pressure over volume velocity per metre of slit length, for a uniform
    velocity across the mouth:
        Z = (rho0 c0 / D) sum_n sinc^2(n pi w / D) k / k_z,n ,
        k_z,n = sqrt(k^2 - (2 pi n / D)^2), with -i sqrt(...) for evanescent orders
    (time convention exp(+i omega t), so evanescent orders add mass).
    """
    k = air.k(f)
    n = np.arange(-n_orders, n_orders + 1)
    x = n * np.pi * w / period
    sinc2 = np.where(n == 0, 1.0, np.sin(x) / np.where(n == 0, 1.0, x)) ** 2
    kx = 2 * np.pi * n / period
    prop = np.abs(kx) < k
    kz = np.where(prop, np.sqrt(np.abs(k**2 - kx**2)), -1j * np.sqrt(np.abs(kx**2 - k**2)))
    return air.Z0 / period * np.sum(sinc2 * k / kz)


def array_transmission(w, d, period, f, air, lossy):
    """Power transmission coefficient of the slit array (per period), normal incidence."""
    T = network.segment_matrix(w, d, f, 0.0, air, "slit", lossy)
    A, B, C, D = T[0, 0], T[0, 1], T[1, 0], T[1, 1]
    z = array_mouth_impedance(w, period, f, air)
    q = 2.0 / (A * z + B + z * (C * z + D))          # incident pressure amplitude 1
    return float(z.real * abs(q) ** 2 * air.Z0 / period)


def array_peak(w, d, period, air, lossy):
    f0 = air.c0 / (2 * d)
    fun = lambda fs: np.array([array_transmission(w, d, period, fi, air, lossy) for fi in np.atleast_1d(fs)])
    return V.peak_frequency(fun, 0.80 * f0, 1.02 * f0, n=300)


def compare(rows, model, cond):
    """Model resonance for each point; errors for passes A and B, lossy and lossless."""
    w_a = np.array([r["w_mm_A"] for r in rows]) * 1e-3
    f_a = np.array([r["f_kHz_A"] for r in rows]) * 1e3
    w_b = np.array([r["w_mm_B"] for r in rows]) * 1e-3
    f_b = np.array([r["f_kHz_B"] for r in rows]) * 1e3
    out = {}
    for label, lossy in (("lossy", True), ("lossless", False)):
        fa = np.array([model(w, lossy) for w in w_a])
        fb = np.array([model(w, lossy) for w in w_b])
        rel_a = (fa - f_a) / f_a
        rel_b = (fb - f_b) / f_b
        small = w_a <= 1e-3 + 1e-12
        out[label] = dict(
            f_model_Hz=fa, rel_error_A=rel_a,
            rms_rel_A=float(np.sqrt(np.mean(rel_a**2))), rms_rel_B=float(np.sqrt(np.mean(rel_b**2))),
            mean_rel_A=float(rel_a.mean()), mean_rel_B=float(rel_b.mean()),
            rms_rel_A_w_le_1mm=float(np.sqrt(np.mean(rel_a[small] ** 2))),
            rms_rel_B_w_le_1mm=float(np.sqrt(np.mean(rel_b[small] ** 2))),
        )
    out["w_mm"] = w_a * 1e3
    out["f_meas_Hz"] = f_a
    out["digitizing_error"] = dict(
        f_rel=V.digitizing_error(f_a / f_b - 1.0, np.zeros_like(f_a)),
        w_mm=V.digitizing_error(w_a * 1e3, w_b * 1e3),
        model_rms_rel_A_minus_B=out["lossy"]["rms_rel_A"] - out["lossy"]["rms_rel_B"],
    )
    return out


def main():
    meta = V.load_yaml("E1.yaml")
    air = ga.Air(meta["figures"]["fig4"]["conditions"]["air_T_celsius"])
    results, criteria = {}, []
    figs = {
        "fig4": lambda c: (lambda w, lossy: single_slit_peak(w, c["plate_thickness_mm"] * 1e-3, air, lossy)),
        "fig7": lambda c: (lambda w, lossy: array_peak(w, c["plate_thickness_mm"] * 1e-3,
                                                       w + c["period_minus_width_mm"] * 1e-3, air, lossy)),
    }
    for fig, make in figs.items():
        cond = meta["figures"][fig]["conditions"]
        rows = [r for r in V.load_csv(meta["figures"][fig]["file"]) if r["series"] == "measured"]
        res = compare(rows, make(cond), cond)
        results[fig] = res
        L, N = res["lossy"], res["lossless"]
        criteria.append(V.criterion(
            f"E1-{fig}-rms", f"{fig}: rms relative resonance-frequency error <= 1 % (no fit)",
            L["rms_rel_A"], 0.01, L["rms_rel_A"] <= 0.01,
            pass_B=L["rms_rel_B"] <= 0.01, value_B=L["rms_rel_B"], lossless_value=N["rms_rel_A"]))
        ratio = N["rms_rel_A_w_le_1mm"] / L["rms_rel_A_w_le_1mm"]
        ratio_b = N["rms_rel_B_w_le_1mm"] / L["rms_rel_B_w_le_1mm"]
        criteria.append(V.criterion(
            f"E1-{fig}-lossless-ratio", f"{fig}: lossless rms error / model rms error >= 3 for w <= 1 mm",
            ratio, 3.0, ratio >= 3.0, value_B=ratio_b, pass_B=ratio_b >= 3.0,
            model_rms_rel=L["rms_rel_A_w_le_1mm"], lossless_rms_rel=N["rms_rel_A_w_le_1mm"]))
    out = dict(
        study=NAME,
        question="Does the model predict the measured slit resonance frequency against width with no fit?",
        code_version=V.code_version(__file__),
        air=air.as_dict(),
        inputs=V.inputs("E1.yaml", "E1_fig4.csv", "E1_fig7.csv"),
        conditions={k: meta["figures"][k]["conditions"] for k in ("fig4", "fig7")},
        model=dict(
            fig4="level 1 (tl), sigma at normal incidence, peak frequency",
            fig7="library channel model + periodic-array mouth impedance of this study, peak of the "
                 "transmission coefficient at normal incidence",
        ),
        criteria=criteria,
        summary=V.summary(criteria),
        results=results,
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, criteria)
    return out


if __name__ == "__main__":
    main()
