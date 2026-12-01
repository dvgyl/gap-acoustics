"""Validation E8: a deep slit, 6 mm x 100 mm, measured from a reverberation room.

Data: Asakura et al., Acoust. Sci. Technol. 30, 147 (2009).
- Fig. 5: measured transmission loss TL of the empty slit (Type A), length 1.8 m,
  scanning intensity from a reverberation room to an anechoic room.
- Fig. 3: the authors' 2-D FDTD calculation of the normal-incidence TL (a model,
  used here as a check of the resonance bands only).

Model: level 1, mid-wall slit, R = -10 log10(band mean of tau_diffuse), third-octave
bands, air at 20 degC. No fitted parameter. Level 1 ignores the finite length.

Criteria (plan section 6.1, E8), fixed before the comparison:
- resonance bands: the bands of the local minima of R between 1 and 4 kHz are the
  same in the model and in the measurement;
- level: every measured band of Type A is within 3 dB of the model (the strict
  reading of "level within 3 dB"); the mean absolute error is given too.
The lined types D3 and E3 are not a validation; they are not compared.

Run from the project folder: python studies/validate_E8.py
"""
from __future__ import annotations

import numpy as np

try:
    from . import validate_common as V
except ImportError:
    import validate_common as V

ga = V.ga
from gap_acoustics import bands  # noqa: E402

NAME = "validate_E8"


def local_minima(f, R, lo=1000.0, hi=4000.0):
    """Bands in [lo, hi] whose R is lower than both neighbours."""
    out = []
    for i in range(1, len(f) - 1):
        if lo <= f[i] <= hi and R[i] < R[i - 1] and R[i] < R[i + 1]:
            out.append(float(f[i]))
    return out


def main():
    meta = V.load_yaml("E8.yaml")
    cond = meta["figures"]["fig5"]["conditions"]
    air = ga.Air(20.0)
    gap = ga.SlitGap.straight(cond["width_mm"] * 1e-3, cond["depth_mm"] * 1e-3, mount="mid")
    rows5 = [r for r in V.load_csv("E8_fig5.csv") if r["series"] == "TypeA"]
    f5 = np.array([r["f_band_Hz"] for r in rows5])
    ra = np.array([r["TL_dB_A"] for r in rows5])
    rb = np.array([r["TL_dB_B"] for r in rows5])
    rows3 = V.load_csv("E8_fig3.csv")
    f3 = np.array([r["f_band_Hz"] for r in rows3])
    r3 = np.array([r["TLn_dB_A"] for r in rows3])

    fc = bands.nominal(80, 6300)
    R = {
        "lossy": bands.band_R(lambda f: ga.tau_diffuse(gap, f, air, True), fc),
        "lossless": bands.band_R(lambda f: ga.tau_diffuse(gap, f, air, False), fc),
        "lossy_78deg": bands.band_R(lambda f: ga.tau_diffuse(gap, f, air, True, 78.0), fc),
        "normal_lossy": bands.band_R(lambda f: ga.sigma(gap, f, 0.0, air, True) / gap.width, fc),
        "normal_lossless": bands.band_R(lambda f: ga.sigma(gap, f, 0.0, air, False) / gap.width, fc),
    }
    idx5 = np.searchsorted(fc, f5)
    idx3 = np.searchsorted(fc, f3)
    err = {k: V.errors(v[idx5], ra) for k, v in R.items()}
    err_b = {k: V.errors(v[idx5], rb) for k, v in R.items()}
    meas_min = local_minima(f5, ra)
    model_min = {k: local_minima(fc, v) for k, v in R.items()}
    fdtd_min = local_minima(f3, r3)
    crit = [
        V.criterion("E8-fig5-resonance-bands", "Type A: bands of the local minima of R from 1 to 4 kHz are the "
                    "same in the model (diffuse) and the measurement",
                    model_min["lossy"], meas_min, model_min["lossy"] == meas_min,
                    lossless_model=model_min["lossless"], fdtd_fig3=fdtd_min),
        V.criterion("E8-fig5-level-max", "Type A: every measured band within 3 dB of the model (diffuse)",
                    err["lossy"]["max_abs"], 3.0, err["lossy"]["max_abs"] <= 3.0,
                    value_B=err_b["lossy"]["max_abs"], pass_B=err_b["lossy"]["max_abs"] <= 3.0,
                    mae=err["lossy"]["mae"], lossless_max_abs=err["lossless"]["max_abs"],
                    lossless_mae=err["lossless"]["mae"]),
    ]
    out = dict(
        study=NAME,
        question="Does the model place the resonance bands of a 100 mm deep slit and match its measured level?",
        code_version=V.code_version(__file__),
        air=air.as_dict(),
        inputs=V.inputs("E8.yaml", "E8_fig3.csv", "E8_fig5.csv"),
        conditions=cond,
        model="level 1 (tl), mid-wall slit, tau_diffuse to 90 degrees, third-octave band mean, no fit",
        criteria=crit,
        summary=V.summary(crit),
        results=dict(
            bands_Hz=fc, model_R_dB=R,
            measured=dict(bands_Hz=f5, TL_dB=ra, digitizing_error_dB=V.digitizing_error(ra, rb)),
            errors_vs_measured=err, errors_vs_measured_passB=err_b,
            local_minima_1_to_4kHz=dict(measured=meas_min, model=model_min, fdtd_fig3=fdtd_min),
            fdtd_fig3=dict(bands_Hz=f3, TLn_dB=r3,
                           digitizing_error_dB=V.digitizing_error(r3, [r["TLn_dB_B"] for r in rows3]),
                           model_normal_lossy_minus_fdtd=V.errors(R["normal_lossy"][idx3], r3),
                           model_normal_lossless_minus_fdtd=V.errors(R["normal_lossless"][idx3], r3)),
        ),
    )
    V.write_result(NAME, out)
    V.print_criteria(NAME, crit)
    return out


if __name__ == "__main__":
    main()
