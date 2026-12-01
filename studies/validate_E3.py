"""Validation E3: diffuse-field sound reduction of slits measured in laboratories.

Data: Griffin, ICSV25 2018.
- Fig. 3: slit 2 mm x 50 mm, mid-wall, three laboratories (Trompette et al. 2009,
  Gomperts and Kihlman 1967, Kim and An 2009), with the lossless Gomperts and
  Mechel predictions printed in the same figure.
- Fig. 2: slit 1.5 mm x 75 mm in a corner, lengths 3.8, 6.8 and 9.8 m (Uris et al. 2004).

Model: level 1, R = -10 log10(band mean of tau_diffuse), third-octave bands,
diffuse field to 90 degrees (field incidence to 78 degrees is given too).
The corner slit uses mount = "edge" (mirror rule). Level 1 treats the slit as
part of an infinite slit, so the slit length does not enter. Air at 20 degC.

Criteria (plan section 6.1, E3, and agreement A8):
- per laboratory: mean absolute error from 250 to 3150 Hz <= 3.3 dB;
- per laboratory: at the resonance band our error is smaller than the error
  of both printed lossless models;
- the spread between the laboratories is given next to our error.

Run from the project folder: python studies/validate_E3.py
"""
from __future__ import annotations

import numpy as np

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
from gap_acoustics import bands, radiation  # noqa: E402

NAME = "validate_E3"
LO, HI = 250.0, 3150.0


def model_R(gap, fc, air, lossy, max_angle=90.0):
    return bands.band_R(lambda f: ga.tau_diffuse(gap, f, air, lossy, max_angle), fc)


def series(rows, name):
    r = [x for x in rows if x["series"] == name]
    return (np.array([x["f_band_Hz"] for x in r]), np.array([x["R_dB_A"] for x in r]),
            np.array([x["R_dB_B"] for x in r]))


def resonance_band(w, d, air, mount):
    """Third-octave band (nominal) that holds the first lossless resonance at normal incidence."""
    k = lambda f: float(air.k(f))
    f1 = air.c0 / (2 * d)
    for _ in range(20):
        wr = 2 * w if mount == "edge" else w
        deff = d + 2 * float(radiation.slit_end_correction(wr, k(f1), "exact"))
        f1 = air.c0 / (2 * deff)
    nom = bands.nominal(20, 20000)
    exact = bands.centres(20, 20000)
    return float(nom[np.argmin(np.abs(np.log(exact / f1)))]), f1


def evaluate(fig, meta, air):
    info = meta["figures"][fig]
    cond = info["conditions"]
    w, d = cond["width_mm"] * 1e-3, cond["depth_mm"] * 1e-3
    mount = "edge" if cond["mount"] == "corner" else "mid"
    gap = ga.SlitGap.straight(w, d, mount=mount)
    rows = V.load_csv(info["file"])
    fc = np.array(sorted({r["f_band_Hz"] for r in rows}))
    R = {
        "lossy": model_R(gap, fc, air, True),
        "lossless": model_R(gap, fc, air, False),
        "lossy_78deg": model_R(gap, fc, air, True, 78.0),
        "lossless_78deg": model_R(gap, fc, air, False, 78.0),
    }
    rband, f1 = resonance_band(w, d, air, mount)
    labs = [s for s in dict.fromkeys(r["series"] for r in rows) if not s.startswith("pred_")]
    preds = [s for s in dict.fromkeys(r["series"] for r in rows) if s.startswith("pred_")]
    out = dict(conditions=cond, mount=mount, bands_Hz=fc, model_R_dB=R, resonance_band_Hz=rband,
               f1_lossless_normal_Hz=f1, labs={}, printed_models={})
    for p in preds:
        f, ra, rb = series(rows, p)
        out["printed_models"][p] = dict(bands_Hz=f, R_dB=ra, digitizing_error_dB=V.digitizing_error(ra, rb))
    crit = []
    rng = (fc >= LO) & (fc <= HI)
    lab_vals = {}
    for lab in labs:
        f, ra, rb = series(rows, lab)
        idx = np.searchsorted(fc, f)
        sel = (f >= LO) & (f <= HI)
        lab_vals[lab] = dict(zip(f, ra))
        res = dict(bands_Hz=f, R_meas_dB=ra, digitizing_error_dB=V.digitizing_error(ra, rb))
        for key, Rm in R.items():
            res[f"error_{key}"] = V.errors(Rm[idx][sel], ra[sel])
            res[f"error_{key}_passB"] = V.errors(Rm[idx][sel], rb[sel])
        for p in preds:
            fp, rp, _ = series(rows, p)
            pm = dict(zip(fp, rp))
            res[f"error_{p}"] = V.errors(np.array([pm.get(x, np.nan) for x in f[sel]]), ra[sel])
        # resonance band
        rb_err = {}
        if rband in f:
            j = int(np.nonzero(f == rband)[0][0])
            rb_err["model_lossy"] = float(abs(R["lossy"][idx[j]] - ra[j]))
            rb_err["model_lossless"] = float(abs(R["lossless"][idx[j]] - ra[j]))
            for p in preds:
                fp, rp, _ = series(rows, p)
                rb_err[p] = float(abs(rp[np.nonzero(fp == rband)[0][0]] - ra[j]))
        res["resonance_band_abs_error_dB"] = rb_err
        out["labs"][lab] = res
        mae = res["error_lossy"]["mae"]
        crit.append(V.criterion(
            f"E3-{fig}-{lab}-mae", f"{fig} {lab}: mean absolute error 250-3150 Hz <= 3.3 dB",
            mae, 3.3, mae <= 3.3, value_B=res["error_lossy_passB"]["mae"],
            pass_B=res["error_lossy_passB"]["mae"] <= 3.3,
            lossless_model_mae=res["error_lossless"]["mae"],
            printed_lossless_mae={p: res[f"error_{p}"]["mae"] for p in preds}))
        if preds and rb_err:
            better = all(rb_err["model_lossy"] < rb_err[p] for p in preds)
            crit.append(V.criterion(
                f"E3-{fig}-{lab}-resonance", f"{fig} {lab}: error at the resonance band "
                f"({rband:g} Hz) smaller than both printed lossless models",
                rb_err["model_lossy"], {p: rb_err[p] for p in preds}, better,
                own_lossless_error=rb_err["model_lossless"]))
    # spread between laboratories (or between lengths)
    spread = []
    for fb in fc[rng]:
        vals = [v[fb] for v in lab_vals.values() if fb in v]
        if len(vals) >= 2:
            spread.append((fb, max(vals) - min(vals), len(vals)))
    sp = np.array([s[1] for s in spread])
    out["spread_between_series"] = dict(
        bands_Hz=[s[0] for s in spread], range_dB=sp, n_series=[s[2] for s in spread],
        mean_range_dB=float(sp.mean()) if sp.size else None,
        range_at_resonance_band_dB=next((s[1] for s in spread if s[0] == rband), None),
        note="range = largest minus smallest measured value in the band")
    return out, crit


def main():
    meta = V.load_yaml("E3.yaml")
    air = ga.Air(20.0)
    results, criteria = {}, []
    for fig in ("fig3", "fig2"):
        res, crit = evaluate(fig, meta, air)
        results[fig] = res
        criteria += crit
    out = dict(
        study=NAME,
        question="Does the model reproduce laboratory diffuse-field data of slits within the laboratory scatter?",
        code_version=V.code_version(__file__),
        air=air.as_dict(),
        inputs=V.inputs("E3.yaml", "E3_fig2.csv", "E3_fig3.csv"),
        model="level 1 (tl), tau_diffuse to 90 degrees, third-octave band mean of tau, no fit; "
              "corner slit = mount edge; slit length not used by level 1",
        criteria=criteria,
        summary=V.summary(criteria),
        results=results,
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, criteria)
    return out


if __name__ == "__main__":
    main()
