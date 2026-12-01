"""Diagnosis E8: the shallow resonance dip of Asakura's deep slit (6 mm x 100 mm, 1.8 m long).

validate_E8 found the resonance bands right (1.6 and 3.15 kHz) but the level
wrong: above 1.25 kHz the measured TL is up to 6.9 dB higher than the model.
This study tests the explanations that the task names, and one more. It fits
nothing; the loss factor in item 4 is a diagnostic.

1. Finite length: level 2, finite_slit_leak_area with L = 1.8 m, against level 1
   (infinite slit).
2. Band averaging: 25 and 9 points per band, and the band centre alone.
3. Incidence: diffuse to 90 degrees, field incidence to 78 degrees, normal incidence.
4. Wall loss: the boundary-layer loss is scaled by a factor (through the
   viscosity, delta ~ sqrt(nu)) until the 1.6 kHz band meets the measurement.
5. The authors' own 2-D simulation (Fig. 3, normal incidence) at the same bands.

Run from the project folder: python studies/diagnose_E8.py
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

try:
    from . import validate_common as V
    from .diagnose_E2 import DiagAir
except ImportError:
    import validate_common as V
    from diagnose_E2 import DiagAir

ga = V.ga
from gap_acoustics import bands, modematch  # noqa: E402

NAME = "diagnose_E8"
AIR = ga.Air(20.0)
FC = bands.nominal(100, 5000)
DIP_BAND = 1600.0


def measured():
    rows = [r for r in V.load_csv("E8_fig5.csv") if r["series"] == "TypeA"]
    return np.array([r["f_band_Hz"] for r in rows]), np.array([r["TL_dB_A"] for r in rows])


def fdtd():
    rows = V.load_csv("E8_fig3.csv")
    return np.array([r["f_band_Hz"] for r in rows]), np.array([r["TLn_dB_A"] for r in rows])


def band_R_of(fun, n):
    return bands.band_R(fun, FC, n) if n > 1 else -10 * np.log10(np.asarray(fun(bands._exact(FC)), float))


def variants(w, d, L):
    gap = ga.SlitGap.straight(w, d)
    area = w * L
    tau_inf = lambda f, air=AIR, ang=90.0: ga.tau_diffuse(gap, f, air, True, ang)
    tau_fin = lambda f: np.array([modematch.finite_slit_leak_area(w, d, L, fi, AIR) for fi in np.atleast_1d(f)]) / area
    return {
        "level1_diffuse_n25": band_R_of(tau_inf, 25),
        "level1_diffuse_n9": band_R_of(tau_inf, 9),
        "level1_diffuse_centre": band_R_of(tau_inf, 1),
        "level2_finite_L_n9": band_R_of(tau_fin, 9),
        "level1_field78_n25": band_R_of(lambda f: tau_inf(f, AIR, 78.0), 25),
        "level1_normal_n25": band_R_of(lambda f: np.asarray(ga.sigma(gap, f, 0.0, AIR, True)) / w, 25),
    }


def loss_factor_for_dip(w, d, R_target):
    """Factor on the boundary-layer thickness that brings the 1.6 kHz band to the measured TL."""
    gap = ga.SlitGap.straight(w, d)
    i = int(np.argmin(np.abs(FC - DIP_BAND)))

    def R_band(scale):
        air = DiagAir(20.0, nu_scale=scale**2)
        return float(bands.band_R(lambda f: ga.tau_diffuse(gap, f, air, True), FC[i:i + 1], 9)[0])

    g = lambda ls: R_band(np.exp(ls)) - R_target
    ls = optimize.brentq(g, 0.0, np.log(400.0), xtol=1e-3)
    return dict(delta_factor=float(np.exp(ls)), R_band_at_factor_1=R_band(1.0), R_target=R_target)


def main():
    meta = V.load_yaml("E8.yaml")
    cond = meta["figures"]["fig5"]["conditions"]
    w, d, L = cond["width_mm"] * 1e-3, cond["depth_mm"] * 1e-3, cond["length_m"]
    fm, Rm = measured()
    ff, Rf = fdtd()
    var = variants(w, d, L)
    idx = np.searchsorted(FC, fm)
    hi = fm >= 1250
    lo = fm < 1250
    err = {k: dict(all=V.errors(v[idx], Rm), above_1250Hz=V.errors(v[idx][hi], Rm[hi]),
                   below_1250Hz=V.errors(v[idx][lo], Rm[lo])) for k, v in var.items()}
    i_dip = int(np.argmin(np.abs(fm - DIP_BAND)))
    fd = dict(bands_Hz=ff, TLn_dB=Rf, at_dip_band=float(Rf[np.argmin(np.abs(ff - DIP_BAND))]))
    loss = loss_factor_for_dip(w, d, float(Rm[i_dip]))
    k = np.argmin(np.abs(FC - DIP_BAND))
    findings = dict(
        measured_dip_band_dB=float(Rm[i_dip]),
        model_dip_band_dB={kk: float(v[k]) for kk, v in var.items()},
        finite_minus_infinite_max_abs_dB=float(np.max(np.abs(var["level2_finite_L_n9"] - var["level1_diffuse_n9"]))),
        n25_minus_n9_max_abs_dB=float(np.max(np.abs(var["level1_diffuse_n25"] - var["level1_diffuse_n9"]))),
        fdtd_dip_band_dB=fd["at_dip_band"],
        mean_error_above_1250Hz_dB={kk: e["above_1250Hz"]["mean"] for kk, e in err.items()},
        mean_error_below_1250Hz_dB={kk: e["below_1250Hz"]["mean"] for kk, e in err.items()},
        boundary_layer_factor_for_dip=loss["delta_factor"],
    )
    out = dict(
        study=NAME,
        question="Does the finite slit length, the band averaging or the incidence explain the shallow measured "
                 "dip of Asakura's slit?",
        code_version=V.code_version(__file__),
        air=AIR.as_dict(),
        inputs=V.inputs("E8.yaml", "E8_fig3.csv", "E8_fig5.csv"),
        conditions=cond,
        findings=findings,
        results=dict(bands_Hz=FC, model_R_dB=var, measured=dict(bands_Hz=fm, TL_dB=Rm), errors=err, fdtd_fig3=fd,
                     loss_factor=loss),
    )
    V.write_result(NAME, out)
    for kk, v in findings.items():
        print(f"{kk}: {v}")
    return out


run = main

if __name__ == "__main__":
    main()
