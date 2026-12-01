"""D1: the width paradox (claim C2). Peak cross-section of a slit at normal incidence.

Level 1, d = 40 mm, w = 0.1 to 8 mm, without loss and in real air. Writes
results/width_paradox.json with the data of figure F1 (peak sigma x pi/lambda
against w, the peak law and the mark at w_c). Levels 3 and 4 have a slot in
the file. The study fills it from results/benchmark_flns.json when that file exists.
"""
from __future__ import annotations

import json

import numpy as np
from scipy import optimize

from gap_acoustics import Air, SlitGap, laws, sigma
from studies import RESULTS, write_result

AIR = Air()
DEPTH = 0.04
WIDTHS = tuple(float(w) for w in np.geomspace(0.1e-3, 8e-3, 31))
NARROW_KW = 0.5
LOSSLESS_DB = 0.3            # claim C2: lossless peak within 0.3 dB of lambda/pi
LAW_DB = 1.0                 # claim C2: lossy peak within 1 dB of the peak law for w >= 2 w_c
BENCHMARK = "benchmark_flns.json"


def db(a, b=1.0):
    return 10.0 * np.log10(np.asarray(a, float) / np.asarray(b, float))


def peak(w, lossy):
    """Largest sigma pi / lambda near the first resonance, normal incidence.

    Returns (f_peak, ratio, interior). interior is False if the largest value
    lies at an end of the search window (no resonance peak).
    """
    g = SlitGap.straight(w, DEPTH)
    f1 = laws.resonance_frequency(w, DEPTH, 1, AIR, lossy)
    fun = lambda f: sigma(g, f, 0.0, AIR, lossy) * np.pi / AIR.wavelength(f)
    fs = np.linspace(0.5 * f1, 1.5 * f1, 1601)
    v = fun(fs)
    i = int(np.argmax(v))
    if i in (0, fs.size - 1):
        return float(fs[i]), float(v[i]), False
    res = optimize.minimize_scalar(lambda f: -fun(f), bounds=(fs[i - 1], fs[i + 1]), method="bounded",
                                   options={"xatol": 1e-6 * f1})
    return float(res.x), float(-res.fun), True


def peak_law(w, f):
    """(lambda/pi) [1 + (w_c,1/w)^2]^(-2) over lambda/pi, with X_1 from Re(k_s) at f (row A1)."""
    X = laws.X_n(w, DEPTH, f, 1, AIR, lossy=True)
    wc = laws.critical_width(DEPTH, f, 1, X, AIR)
    return float((1.0 + (wc / w) ** 2) ** -2), float(wc)


def level1():
    rows = []
    for w in WIDTHS:
        f0, p0, ok0 = peak(w, lossy=False)
        f1, p1, ok1 = peak(w, lossy=True)
        law, wc = peak_law(w, f1)
        rows.append({
            "width_m": w,
            "lossless": {"f_peak_hz": f0, "peak_ratio": p0, "interior_peak": ok0, "kw": float(AIR.k(f0) * w),
                         "lambda_over_pi_m": float(AIR.wavelength(f0) / np.pi)},
            "real_air": {"f_peak_hz": f1, "peak_ratio": p1, "interior_peak": ok1, "kw": float(AIR.k(f1) * w),
                         "peak_law": law, "wc_at_peak_m": wc, "diff_dB": float(db(p1, law)),
                         "w_over_watt": float(w / laws.attenuation_width(DEPTH, f1, AIR))},
        })
    return rows


def law_curve():
    """The peak law on a fine width grid, each width at its own lossy f_1 (X_1 = 1)."""
    w = np.geomspace(0.05e-3, 10e-3, 200)
    f1 = laws.resonance_frequency(w, DEPTH, 1, AIR, lossy=True)
    wc = laws.critical_width(DEPTH, f1, 1, 1.0, AIR)
    return {"width_m": w, "f1_hz": f1, "peak_law": (1.0 + (wc / w) ** 2) ** -2, "wc_m": wc}


def verdicts(rows, higher):
    valid = [r for r in rows if r["lossless"]["kw"] < NARROW_KW]
    dev = [abs(float(db(r["lossless"]["peak_ratio"]))) for r in valid]
    i = int(np.argmax(dev))
    out = {"C2_lossless_level1": {
        "claim": "C2", "level": "tl",
        "test": "no loss: peak sigma within 0.3 dB of lambda/pi, normal incidence, d = 40 mm, k w < 0.5",
        "criterion": f"|difference| <= {LOSSLESS_DB} dB", "max_abs_dB": dev[i], "worst_width_m": valid[i]["width_m"],
        "n_points": len(valid), "pass": bool(max(dev) <= LOSSLESS_DB)}}
    sel = [r for r in rows if r["width_m"] >= 2.0 * r["real_air"]["wc_at_peak_m"] and r["real_air"]["kw"] < NARROW_KW]
    dev = [abs(r["real_air"]["diff_dB"]) for r in sel]
    out["C2_peak_law_level1"] = {
        "claim": "C2", "level": "tl",
        "test": "real air: peak sigma against (lambda/pi)[1 + (w_c/w)^2]^-2 for w >= 2 w_c, k w < 0.5. "
                "The claim names level 4 for this test; level 1 is the model the law comes from.",
        "criterion": f"|difference| <= {LAW_DB} dB", "max_abs_dB": max(dev) if dev else None,
        "n_points": len(sel), "pass": bool(dev and max(dev) <= LAW_DB)}
    out["C2_peak_law_level4"] = higher["verdict"]
    return out


def _peak_point(w, peak, level):
    """One higher-level peak as a point of figure F1, with the peak law at its frequency."""
    f, s = peak["f"], peak["sigma"]
    ratio = s * np.pi / float(AIR.wavelength(f))
    law, wc = peak_law(w, f)
    return {"level": level, "width_m": w, "f_peak_hz": f, "peak_ratio": ratio, "peak_law": law,
            "wc_at_peak_m": wc, "w_over_wc": w / wc, "diff_dB": float(db(ratio, law))}


def higher_levels():
    """Level-3 (slns) and level-4 (flns) peaks of the straight slits, from the benchmark of WP3.

    Its level-3 peak comes from three points around the peak (or, while those are
    missing, from the golden search with the exact mouth operator). Its level-4 peak
    exists once the three level-4 points are done. The "extras" of the benchmark add a
    4 mm slit (real air) and a lossless 2 mm slit (slip, adiabatic walls).
    """
    path = RESULTS / BENCHMARK
    verdict = {"claim": "C2", "level": "flns",
               "test": "full linearized Navier-Stokes peak against the peak law for w >= 2 w_c (1 dB), "
                       "and the lossless solver within 0.3 dB of lambda/pi",
               "criterion": f"|difference| <= {LAW_DB} dB (lossy), <= {LOSSLESS_DB} dB (lossless)", "pass": None}
    if not path.exists():
        return {"source": None, "slns": [], "flns": [],
                "verdict": {**verdict, "status": f"pending: results/{BENCHMARK} does not exist"}}
    doc = json.loads(path.read_text())
    slns, flns, lossless = [], [], []
    for case in doc["data"]["cases"] + doc["data"].get("extras", []):
        if case["kind"] != "slit" or case["depth"] != DEPTH:
            continue
        if not case.get("lossy", True):
            if (case.get("level4_peak") or {}).get("f"):
                f, s = case["level4_peak"]["f"], case["level4_peak"]["sigma"]
                ratio = s * np.pi / float(AIR.wavelength(f))
                lossless.append({"level": "flns", "walls": "slip, adiabatic", "width_m": case["width"],
                                 "f_peak_hz": f, "peak_ratio": ratio, "kw": float(AIR.k(f) * case["width"]),
                                 "diff_dB": float(db(ratio))})
            continue
        key3 = "level3_peak" if (case.get("level3_peak") or {}).get("f") else "level3_peak_operator"
        if (case.get(key3) or {}).get("f"):
            slns.append({**_peak_point(case["width"], case[key3], "slns"), "source": key3})
        if (case.get("level4_peak") or {}).get("f"):
            flns.append({**_peak_point(case["width"], case["level4_peak"], "flns"), "source": "level4_peak"})
    sel = [p for p in flns if p["w_over_wc"] >= 2.0 and AIR.k(p["f_peak_hz"]) * p["width_m"] < NARROW_KW]
    dev = [abs(p["diff_dB"]) for p in sel]
    sel0 = [p for p in lossless if p["kw"] < NARROW_KW]
    dev0 = [abs(p["diff_dB"]) for p in sel0]
    if dev:
        verdict["pass"] = bool(max(dev) <= LAW_DB) and (not dev0 or max(dev0) <= LOSSLESS_DB)
        verdict["max_abs_dB"] = max(dev)
    widths = sorted(p["width_m"] for p in flns)
    nearest = max(flns, key=lambda p: p["w_over_wc"]) if flns else None
    verdict.update({
        "nearest_level4_case": None if nearest is None else
        {k: nearest[k] for k in ("width_m", "w_over_wc", "peak_ratio", "peak_law", "diff_dB")},
        "n_points": len(sel),
        "status": ("evaluated on the lossy part" if dev else
                   "not evaluable: no level-4 peak with w >= 2 w_c " + (f"(level-4 peaks exist for w = {widths} m)" if widths
                                                                         else "(no level-4 peak finished yet)")),
        "lossless_part": ({"pass": bool(max(dev0) <= LOSSLESS_DB), "max_abs_dB": max(dev0), "n_points": len(sel0),
                           "criterion": f"|peak sigma pi / lambda| within {LOSSLESS_DB} dB of 1"} if dev0 else
                          "not evaluated: the benchmark has no lossless level-4 case"),
        "lossy_part": ({"pass": bool(max(dev) <= LAW_DB), "max_abs_dB": max(dev), "n_points": len(sel),
                        "widths_m": [p["width_m"] for p in sel]} if dev else None),
        "benchmark_complete": bool(doc["data"].get("complete")),
        "benchmark_created_utc": doc.get("created_utc"),
    })
    return {"source": f"results/{BENCHMARK}", "slns": slns, "flns": flns, "flns_lossless": lossless,
            "verdict": verdict}


def run():
    rows = level1()
    higher = higher_levels()
    wc_mark = laws.critical_width_at_resonance(DEPTH, 1, AIR)
    w2 = SlitGap.straight(2e-3, DEPTH)
    f2 = laws.resonance_frequency(2e-3, DEPTH, 1, AIR, lossy=False)
    data = {
        "level1": rows,
        "law_curve": law_curve(),
        "wc_mark": {"wc_m": wc_mark, "f1_hz": laws.resonance_frequency(wc_mark, DEPTH, 1, AIR, lossy=True),
                    "meaning": "w_c,1 = sqrt(delta_eff d / 2) at the lossy f_1 of a slit of that width"},
        "levels_3_4": higher,
        "verdicts": verdicts(rows, higher),
        "headline": {
            "lambda_over_pi_at_f1_2mm_m": float(AIR.wavelength(f2) / np.pi),
            "f1_lossless_2mm_hz": f2,
            "peak_ratio_real_air_2mm": peak(2e-3, lossy=True)[1],
            "wc_m": wc_mark,
            "delta_v_at_4kHz_m": float(AIR.delta_v(4000.0)),
            "sigma_2mm_peak_real_air_m": float(sigma(w2, peak(2e-3, lossy=True)[0], 0.0, AIR, True)),
        },
    }
    inputs = {"depth_m": DEPTH, "widths_m": WIDTHS, "incidence": "normal", "level": "tl",
              "search_window": "0.5 f_1 to 1.5 f_1", "X1_definition": "Re(k_s) d_eff / pi (row A1)"}
    write_result("width_paradox", data, inputs, AIR)
    for k, v in data["verdicts"].items():
        print(f"  {k}: pass={v['pass']}")


if __name__ == "__main__":
    run()
