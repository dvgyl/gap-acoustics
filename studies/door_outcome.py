"""D9 and C8: the reference door, sealed, with its gaps, with the best comb, and with a pocket seal.

Reference door (study `breach`): leaf 0.9 m x 2.1 m, 40 mm thick; 2 mm gaps at
the sides and the top (mid-wall) and a 5 mm gap at the floor. Mass-law leaves
of R_w 20, 30, 40 and 50 dB (`leaf_for_Rw`). Level 1, diffuse field,
third-octave bands 100 Hz to 5 kHz (R_w from 100 to 3150 Hz, STC from 125 to
4000 Hz).

Doors
  sealed            the leaf alone.
  gaps              the reference gaps.
  gaps + comb       the best comb of study `groove` in the 2 mm gaps (the floor gap stays).
  floor sealed      the same two cases with the floor gap closed (a threshold seal),
                    where the 2 mm gaps control the leak.
  tight land        the perimeter gap of study `pocket_seal` (GAP_LENGTH of study
                    breach) as a land of clearance x of the selected pocket
                    family, without and with its pocket, x = 0.05 to 0.3 mm.

C8: the model predicts the fall of R_w with the gap width and agrees with field
data (Kim 2012, set E7). This study does not repeat the comparison. It reads
the stored criteria of results/validate_E7.json (pass or fail as stored, and
the labelled post-hoc block with the receiving-room term) and adds the
predicted R_w and STC of the reference door against a uniform gap width.

Run:  python -m studies door_outcome   (after groove and pocket_seal)
Writes results/door_outcome.json (figure F15).
"""
from __future__ import annotations

import json

import numpy as np

from gap_acoustics import Air, Door, SlitGap, bands, door_R, leaf_for_Rw, rating_Rw, rating_STC, spectrum_terms
from studies import RESULTS, write_result
from studies.breach import AREA, GAP_LENGTH, REFERENCE_CLEARANCE

NAME = "door_outcome"
AIR = Air()
DEPTH = 0.04
BANDS = bands.nominal(100.0, 5000.0)
LEAF_RW = (20, 30, 40, 50)
UNIFORM_WIDTHS = (0.0, 0.05e-3, 0.1e-3, 0.2e-3, 0.3e-3, 0.5e-3, 1e-3, 2e-3, 3e-3, 5e-3)


def _read(name):
    path = RESULTS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"results/{name}.json is missing: run python -m studies {name} first")
    with open(path) as fh:
        return json.load(fh)


def rate(R) -> dict:
    c, ctr = spectrum_terms(R, BANDS)
    return {"R_dB": R, "Rw": rating_Rw(R, BANDS), "C": c, "C_tr": ctr, "STC": rating_STC(R, BANDS)}


def door(gaps, Rw) -> dict:
    leaf = leaf_for_Rw(Rw, air=AIR)
    if not gaps:
        return rate(-10.0 * np.log10(bands.band_average(lambda f: leaf.tau(f, AIR), BANDS)))
    return rate(door_R(Door(AREA, tuple(gaps), leaf), BANDS, air=AIR))


def reference_gaps(jamb=None, floor=True):
    out = []
    for w, length, mount in REFERENCE_CLEARANCE:
        if mount == "edge":
            if floor:
                out.append((SlitGap.straight(w, DEPTH, mount="edge"), length))
        else:
            out.append((jamb if jamb is not None else SlitGap.straight(w, DEPTH), length))
    return out


def c8_status() -> dict:
    e7 = _read("validate_E7")
    return {"source": "results/validate_E7.json (study validate_E7; not recomputed here)",
            "criteria": [{k: c.get(k) for k in ("id", "criterion", "value", "threshold", "passed")} for c in e7["criteria"]],
            "summary": e7["summary"],
            "criteria_post_hoc": [{k: c.get(k) for k in ("id", "criterion", "value", "threshold", "passed", "passes_for_A_m2")}
                                  for c in e7["criteria_post_hoc"]],
            "summary_post_hoc": e7["summary_post_hoc"], "post_hoc_note": e7["post_hoc_note"],
            "pass": bool(e7["summary"]["passed"] == e7["summary"]["n"]),
            "pass_post_hoc": bool(e7["summary_post_hoc"]["passed"] == e7["summary_post_hoc"]["n"])}


def run():
    from studies.groove import GAP_D, GAP_W, comb_branch
    from studies.pocket_seal import X_STUDY, bare_gap, pocket_gap

    groove = _read("groove")["data"]
    pocket = _read("pocket_seal")["data"]
    bc = groove["best_comb"]
    if abs(bc["depth_m"] - 22e-3) > 1e-12 or GAP_D != DEPTH:
        raise ValueError("unexpected comb geometry")
    comb_gap = SlitGap.straight(GAP_W, GAP_D, branches=(comb_branch(bc["width_m"], bc["count"], bc["continuous"]),))
    sel = pocket["selected"]
    fam = dict(land=sel["land"], area=sel["area"], position=sel["position"], continuous=sel["continuous"])

    out = {}
    for rw in LEAF_RW:
        row = {"sealed": door([], rw),
               "gaps": door(reference_gaps(), rw),
               "gaps_and_comb": door(reference_gaps(comb_gap), rw),
               "floor_sealed_gaps": door(reference_gaps(floor=False), rw),
               "floor_sealed_gaps_and_comb": door(reference_gaps(comb_gap, floor=False), rw),
               "tight_land": {}}
        for x in X_STUDY:
            k = f"{x * 1e3:g}"
            a = door([(bare_gap(x, fam["land"]), GAP_LENGTH)], rw)
            b = door([(pocket_gap(x, **fam), GAP_LENGTH)], rw)
            row["tight_land"][k] = {"x_m": x, "without_pocket": a, "with_pocket": b,
                                    "dRw": b["Rw"] - a["Rw"], "dSTC": b["STC"] - a["STC"],
                                    "harm_dB": float(np.max(np.asarray(a["R_dB"]) - np.asarray(b["R_dB"]))),
                                    "worst_band_hz": float(BANDS[int(np.argmax(np.asarray(a["R_dB"]) - np.asarray(b["R_dB"])))])}
        out[f"Rw{rw}"] = row
    curve = {}
    for rw in (30, 40):
        rows = []
        for w in UNIFORM_WIDTHS:
            d = door([] if w == 0.0 else [(SlitGap.straight(w, DEPTH), GAP_LENGTH)], rw)
            rows.append({"width_m": w, "Rw": d["Rw"], "STC": d["STC"]})
        curve[f"Rw{rw}"] = rows
    summary = {f"Rw{rw}": {k: {"Rw": out[f"Rw{rw}"][k]["Rw"], "STC": out[f"Rw{rw}"][k]["STC"]}
                           for k in ("sealed", "gaps", "gaps_and_comb", "floor_sealed_gaps", "floor_sealed_gaps_and_comb")}
               for rw in LEAF_RW}
    data = {"bands_hz": BANDS, "doors": out, "summary": summary,
            "best_comb": bc, "pocket_family": sel["key"], "pocket_selection": sel["why"],
            "Rw_against_uniform_gap": curve, "C8": c8_status(),
            "F15": {"leaf_Rw": 40, "bands_hz": BANDS,
                    **{k: out["Rw40"][k]["R_dB"] for k in ("sealed", "gaps", "gaps_and_comb",
                                                           "floor_sealed_gaps", "floor_sealed_gaps_and_comb")},
                    "tight_land_0p2mm_without_pocket": out["Rw40"]["tight_land"]["0.2"]["without_pocket"]["R_dB"],
                    "tight_land_0p2mm_with_pocket": out["Rw40"]["tight_land"]["0.2"]["with_pocket"]["R_dB"]}}
    inputs = {"leaf_Rw": LEAF_RW, "bands_hz": BANDS, "reference_clearance": REFERENCE_CLEARANCE, "door_area_m2": AREA,
              "perimeter_gap_length_m": GAP_LENGTH, "depth_m": DEPTH, "uniform_widths_m": UNIFORM_WIDTHS,
              "sources": ["results/groove.json (best_comb)", "results/pocket_seal.json (selected)",
                          "results/validate_E7.json (C8)"]}
    path = write_result(NAME, data, inputs, AIR)
    for rw in LEAF_RW:
        s = summary[f"Rw{rw}"]
        print(f"  leaf R_w {rw}: " + ", ".join(f"{k} {v['Rw']}/{v['STC']}" for k, v in s.items()))
    print(f"  C8 pass as stored = {data['C8']['pass']}; wrote {path}")
    return data


if __name__ == "__main__":
    run()
