"""A slit of constant width with a rectangular bend (Ringger and Hartmann 1989, Figs. 3 and 4).

The measurement (data/RH1989.yaml): slits of width 0.5 to 2 mm in a rig of
100 mm beams. Straight slit: 100 mm deep between two beams. Bent slit: the
same slit ends on a third beam centred under the joint, so the gap turns into
two horizontal legs of about 50 mm (a T), each with an exit at a side face of
the third beam. The microphone is 5 mm from one exit. The quantity Ts is the
level at the microphone minus the level at a reference beam.

The text of the paper says that the peak and the dip of the bent slit "occur
at higher frequencies". This study reads the figures and models both cases.

Models (level 1, plane mode in every channel, real air):
  straight  w x 100 mm, flat mouths on both sides.
  T         w x 100 mm, then two legs w x l in parallel; each leg exit
            radiates into a quarter-space (the beam corner; the mouth
            impedance of a slit at a floor, mount "edge"). The T-junction adds
            no inertance at this level.
  L         one leg only (the other side closed), the same corner exit.
Observables, both diffuse-field averages over the incidence on side 1:
  leak area per metre  A' = 2 integral_0^1 sigma(s) ds;
  microphone level     <|p_mic|^2> / <p_room^2> = |G|^2 2 integral_0^1 |Y_exit(s)|^2 ds,
                       with G = (omega rho0 / 2) H0(k_perp r) at a flat exit and
                       omega rho0 H0(k_perp r) at a corner exit, r = 5 mm.
The reference-beam term D0 is not modelled, so only differences between the
bent and the straight slit are compared (it cancels), and only from 630 Hz
to 5 kHz (above 5 kHz the paper says D0 depends on the slit).

Level 3 (true L-bend, normal incidence, `fem.geometry.l_gap_layout`) checks
the L model; it runs unless STUDY_LEVEL3=0.

Writes results/bent_slit.json.
"""
from __future__ import annotations

import csv
import os
import time

import numpy as np
from scipy import special

from gap_acoustics import Air, bands, network, radiation
from gap_acoustics.incidence import integrate_batch
from studies import DATA, write_result

NAME = "bent_slit"
AIR = Air()
DEPTH = 0.100
LEG = 0.050
LEGS_SWEEP = (0.025, 0.050, 0.075, 0.100)
WIDTHS = (0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3)
R_MIC = 5e-3
BANDS = bands.nominal(200.0, 10000.0)
N_BAND = 25
COMPARE = (630.0, 5000.0)
LEVEL3 = os.environ.get("STUDY_LEVEL3", "1") not in ("", "0")
S_BP = np.concatenate([np.linspace(0.0, 0.9, 37), 1.0 - np.geomspace(1e-12, 0.1, 16)])


# ---------------------------------------------------------------- level-1 models

def _seg(w, length, f, ky, lossy=True):
    return network.segment_matrix(w, length, f, ky, AIR, "slit", lossy)


def _abcd(T):
    return T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]


def exit_flow(shape, w, f, s, leg=LEG, lossy=True):
    """(Y_exit, z_exit, n_exits): volume velocity out of one exit per blocked pressure on side 1."""
    f = np.asarray(f, float)
    s = np.asarray(s, float)
    ky = AIR.k(f) * s
    z1 = radiation.slit_impedance(w, f, s, AIR, "mid")
    A, B, C, D = _abcd(_seg(w, DEPTH, f, ky, lossy))
    if shape == "straight":
        z2 = z1
        return 1.0 / (A * z2 + B + z1 * (C * z2 + D)), z2, 1
    ze = radiation.slit_impedance(w, f, s, AIR, "edge")
    a, b, c, d = _abcd(_seg(w, leg, f, ky, lossy))
    n = 2 if shape == "T" else 1
    z_leg = (a * ze + b) / (c * ze + d)          # input impedance of one leg with its exit
    zl = z_leg / n
    q_junction = 1.0 / (A * zl + B + z1 * (C * zl + D))
    q_exit = q_junction / n / (c * ze + d)
    return q_exit, ze, n


def _diffuse(fun, freqs):
    """2 integral_0^1 fun(f, s) ds for every f."""
    fl = np.atleast_1d(np.asarray(freqs, float))
    return 2.0 * integrate_batch(lambda i, s: fun(fl[i], s), [S_BP] * fl.size, 1e-5)


def leak_per_metre(shape, w, freqs, leg=LEG):
    """Diffuse leak area per metre: sigma = 4 n rho0 c Re(z_exit) |Y_exit|^2."""
    def sig(f, s):
        y, ze, n = exit_flow(shape, w, f, s, leg)
        return 4.0 * n * AIR.Z0 * np.real(ze) * np.abs(y) ** 2
    return _diffuse(sig, freqs)


def mic_level(shape, w, freqs, leg=LEG, r=R_MIC):
    """<|p_mic|^2> / <p_room^2> at distance r from one exit (flat exit: straight; corner: T and L)."""
    def msq(f, s):
        y, _, _ = exit_flow(shape, w, f, s, leg)
        kp = AIR.k(f) * np.sqrt(np.clip(1.0 - s * s, 1e-24, None))
        g = (1.0 if shape == "straight" else 2.0) * 0.5 * AIR.omega(f) * AIR.rho0
        return np.abs(g * special.hankel2(0, kp * r) * y) ** 2
    return _diffuse(msq, freqs)


def band_dB(fun, shape, w, leg=LEG):
    pts = bands.band_points(BANDS, N_BAND)
    v = np.asarray(fun(shape, w, pts.ravel(), leg)).reshape(pts.shape).mean(axis=1)
    return 10.0 * np.log10(v)


# ---------------------------------------------------------------- features

def features(f, v, lo=800.0, hi=8000.0, prominence=1.0):
    """First peak, the dip after it, and the next peak, from band values between lo and hi.

    The first peak is the first local maximum at or above lo that stands at least
    `prominence` dB above the next local minimum. None where no such peak exists.
    """
    f = np.asarray(f, float)
    v = np.asarray(v, float)
    idx = [i for i in range(len(f)) if lo <= f[i] <= hi]

    def walk(i, up):
        while i + 1 <= idx[-1] and (v[i + 1] >= v[i] if up else v[i + 1] <= v[i]):
            i += 1
        return i

    i = idx[0]
    while i < idx[-1]:
        p1 = walk(i, True)
        d = walk(p1, False)
        if v[p1] - v[d] >= prominence:
            p2 = walk(d, True)
            return {"peak1_band_Hz": float(f[p1]), "peak1_dB": float(v[p1]), "dip_band_Hz": float(f[d]),
                    "dip_dB": float(v[d]), "peak2_band_Hz": float(f[p2]), "peak2_dB": float(v[p2]),
                    "peak1_minus_dip_dB": float(v[p1] - v[d])}
        i = max(d, p1 + 1)
    return {"peak1_band_Hz": None, "peak1_dB": None, "dip_band_Hz": None, "dip_dB": None,
            "peak2_band_Hz": None, "peak2_dB": None, "peak1_minus_dip_dB": None}


def load_measured():
    out = {}
    for fig in ("fig3", "fig4"):
        rows = []
        with open(DATA / f"RH1989_{fig}.csv") as fh:
            for r in csv.reader(line for line in fh if not line.startswith("#")):
                if r[0] == "f_band_Hz":
                    continue
                rows.append(r)
        f = np.array([float(r[0]) for r in rows])
        ok = np.array([not r[5].strip() for r in rows])
        out[fig] = {"f": f, "upper": np.array([float(r[2]) for r in rows]),
                    "lower": np.array([float(r[4]) for r in rows]), "ok": ok}
    return out


# ---------------------------------------------------------------- comparison

def compare(meas, model):
    """Bent minus straight, measured against the T and L models, for w = 2.0 mm (upper) and 0.5 mm (lower)."""
    f = meas["fig3"]["f"]
    if not np.allclose(f, meas["fig4"]["f"]) or not np.allclose(f, BANDS):
        raise ValueError("band mismatch between the data files and the model bands")
    sel = (f >= COMPARE[0]) & (f <= COMPARE[1]) & meas["fig3"]["ok"] & meas["fig4"]["ok"]
    out = {"bands_Hz": f[sel], "range_Hz": COMPARE}
    for env, w in (("upper", 2.0e-3), ("lower", 0.5e-3)):
        d_meas = meas["fig4"][env][sel] - meas["fig3"][env][sel]
        row = {"width_m": w, "measured_dB": d_meas}
        for shape in ("T", "L"):
            d_mod = model["mic_band_dB"][shape][f"{w * 1e3:g}"][sel] - model["mic_band_dB"]["straight"][f"{w * 1e3:g}"][sel]
            err = d_mod - d_meas
            row[shape] = {"model_dB": d_mod, "error_dB": err, "mean_error_dB": float(err.mean()),
                          "rms_error_dB": float(np.sqrt(np.mean(err**2)))}
        out[env] = row
    return out


def level3_L(w=1.0e-3):
    """Level 3 against the level-1 L model, normal incidence, near the first resonance of the L-bend."""
    if not LEVEL3:
        return {"run": False, "reason": "STUDY_LEVEL3=0"}
    try:
        from gap_acoustics.fem import geometry, slns
    except Exception as exc:
        return {"run": False, "reason": f"level 3 not available: {exc!r}"}
    lay = geometry.l_gap_layout(w, DEPTH, w, LEG + w)
    freqs = np.array([600.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0, 1400.0, 2000.0, 2500.0])
    t0 = time.perf_counter()
    l3 = []
    for fr in freqs:
        l3.append(slns.solve(lay, fr, 0.0, AIR, True).sigma)
        print(f"  level 3 L-bend {fr:.0f} Hz ({time.perf_counter() - t0:.0f} s)")
    y, ze, n = exit_flow("L", w, freqs, 0.0, LEG + 0.5 * w)
    l1 = 4.0 * n * AIR.Z0 * np.real(ze) * np.abs(y) ** 2
    l3 = np.array(l3)
    return {"run": True, "width_m": w, "leg_m": LEG, "f_Hz": freqs, "sigma_level3": l3, "sigma_level1_L": l1,
            "diff_dB": 10 * np.log10(l1 / l3), "seconds": time.perf_counter() - t0,
            "note": "level 1 uses the leg length to the centre line of the vertical channel (LEG + w/2)"}


def first_resonance(shape, w, leg=LEG):
    """Frequency of the first maximum of the normal-incidence sigma (level 1), Hz."""
    f = np.geomspace(500.0, 3000.0, 801)
    y, ze, n = exit_flow(shape, w, f, 0.0, leg)
    s = n * np.real(ze) * np.abs(y) ** 2
    return float(f[int(np.argmax(s))])


def run():
    t0 = time.perf_counter()
    meas = load_measured()
    model = {"bands_Hz": BANDS, "mic_band_dB": {}, "leak_band_dB_re_w": {}, "first_resonance_Hz": {}}
    for shape in ("straight", "T", "L"):
        model["mic_band_dB"][shape] = {}
        model["leak_band_dB_re_w"][shape] = {}
        model["first_resonance_Hz"][shape] = {}
        for w in WIDTHS:
            key = f"{w * 1e3:g}"
            model["mic_band_dB"][shape][key] = band_dB(mic_level, shape, w)
            model["leak_band_dB_re_w"][shape][key] = band_dB(lambda sh, ww, f, l: leak_per_metre(sh, ww, f, l) / ww, shape, w)
            model["first_resonance_Hz"][shape][key] = first_resonance(shape, w)
    print(f"  models done ({time.perf_counter() - t0:.0f} s)")
    sweep = {"leg_m": LEGS_SWEEP, "T_first_resonance_Hz": [first_resonance("T", 1e-3, l) for l in LEGS_SWEEP],
             "L_first_resonance_Hz": [first_resonance("L", 1e-3, l) for l in LEGS_SWEEP]}
    feats = {}
    for fig, label in (("fig3", "straight"), ("fig4", "bent")):
        m = meas[fig]
        feats[f"measured_{label}"] = {env: features(m["f"][m["ok"]], m[env][m["ok"]]) for env in ("upper", "lower")}
    for shape in ("straight", "T", "L"):
        feats[f"model_{shape}"] = {"upper": features(BANDS, model["mic_band_dB"][shape]["2"]),
                                   "lower": features(BANDS, model["mic_band_dB"][shape]["0.5"])}
    cmp_ = compare(meas, model)
    l3 = level3_L()
    ms, mb = feats["measured_straight"]["upper"], feats["measured_bent"]["upper"]
    mt = feats["model_T"]["upper"]
    mst = feats["model_straight"]["upper"]
    verdict = {
        "paper_text": "peak and dip at higher frequencies for the bent slit",
        "figure_reading": "first peak in a lower band for the bent slit" if mb["peak1_band_Hz"] < ms["peak1_band_Hz"]
        else "first peak in the same or a higher band for the bent slit",
        "measured_peak1_band_straight_Hz": ms["peak1_band_Hz"], "measured_peak1_band_bent_Hz": mb["peak1_band_Hz"],
        "measured_dip_band_straight_Hz": ms["dip_band_Hz"], "measured_dip_band_bent_Hz": mb["dip_band_Hz"],
        "model_peak1_band_straight_Hz": mst["peak1_band_Hz"], "model_peak1_band_T_Hz": mt["peak1_band_Hz"],
        "model_moves_peak_down": bool(mt["peak1_band_Hz"] < mst["peak1_band_Hz"]),
        "figure_moves_peak_down": bool(mb["peak1_band_Hz"] < ms["peak1_band_Hz"]),
    }
    data = {"measured": {k: {kk: vv for kk, vv in v.items()} for k, v in meas.items()}, "model": model,
            "leg_sweep": sweep, "features": feats, "bent_minus_straight": cmp_, "level3_L": l3, "verdict": verdict}
    data["findings"] = findings(verdict, feats, cmp_, model, l3)
    inputs = {"depth_m": DEPTH, "leg_m": LEG, "widths_m": WIDTHS, "mic_distance_m": R_MIC, "bands_Hz": BANDS,
              "points_per_band": N_BAND, "compare_range_Hz": COMPARE, "level3": LEVEL3,
              "data": ["RH1989.yaml", "RH1989_fig3.csv", "RH1989_fig4.csv"]}
    path = write_result(NAME, data, inputs, AIR)
    for line in data["findings"]:
        print("  " + line)
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


def findings(v, feats, cmp_, model, l3):
    out = [
        f"Measured (Ringger and Hartmann, Figs. 3 and 4, w = 2 mm): the first peak is in the "
        f"{v['measured_peak1_band_straight_Hz']:g} Hz band for the straight slit and in the "
        f"{v['measured_peak1_band_bent_Hz']:g} Hz band for the bent slit; the dip is at "
        f"{v['measured_dip_band_straight_Hz']:g} Hz and {v['measured_dip_band_bent_Hz']:g} Hz.",
        f"Model: the first resonance (normal incidence, w = 1 mm) is at "
        f"{model['first_resonance_Hz']['straight']['1']:.0f} Hz for the straight slit and "
        f"{model['first_resonance_Hz']['T']['1']:.0f} Hz for the T-shaped bent slit "
        f"({model['first_resonance_Hz']['L']['1']:.0f} Hz with one leg). The longer path lowers it.",
        f"Bent minus straight, 630 Hz to 5 kHz, w = 2 mm: model error T {cmp_['upper']['T']['mean_error_dB']:+.1f} dB "
        f"mean ({cmp_['upper']['T']['rms_error_dB']:.1f} dB RMS), L {cmp_['upper']['L']['mean_error_dB']:+.1f} dB "
        f"({cmp_['upper']['L']['rms_error_dB']:.1f} dB RMS); w = 0.5 mm: T {cmp_['lower']['T']['mean_error_dB']:+.1f} dB, "
        f"L {cmp_['lower']['L']['mean_error_dB']:+.1f} dB. Both models put the bent slit too low: the measured "
        f"bent slit is louder in every band.",
        "The paper's sentence that the peak and the dip of the bent slit occur at higher frequencies does not "
        "match its own Fig. 4: the first peak is lower and the dip is in the same band.",
    ]
    if l3.get("run"):
        out.append(f"Level 3 (true L-bend, w = 1 mm) against the level-1 L model at normal incidence: "
                   f"{np.min(l3['diff_dB']):+.1f} to {np.max(l3['diff_dB']):+.1f} dB.")
    return out


if __name__ == "__main__":
    run()
