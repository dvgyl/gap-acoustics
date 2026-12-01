"""D4: the breach law (claim C5). How small must a gap be before it stops to matter?

The exact breach width is the gap width at which a door loses 1 dB of its
band sound reduction index, from the full channel model (level 1, angle
integral). Leaves with a flat R of 20, 30, 40 and 50 dB in every band,
third-octave bands 100 Hz to 10 kHz, without loss and in real air. The three
closed forms of claim C5 are asymptotes. Each is tested against the exact
width only inside its stated range (row A2).

Also the R(f) curves of the reference door with uniform gaps of 0 to 3 mm and
with the clearances of the reference door, with R_w, C, C_tr and STC.
Writes results/breach.json (figures F5 and F6 and the table of claim C5).
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

from gap_acoustics import Air, Door, SlitGap, bands, door_R, laws, leaf_for_Rw, leak_area, rating_Rw, rating_STC, spectrum_terms
from gap_acoustics.partition import RW_BANDS, STC_BANDS
from studies import write_result

AIR = Air()
DEPTH = 0.04
LEAF_WIDTH, LEAF_HEIGHT = 0.9, 2.1
AREA = LEAF_WIDTH * LEAF_HEIGHT
# Gap length: the full perimeter of the 0.9 m x 2.1 m leaf, 6.0 m.
GAP_LENGTH = 2.0 * (LEAF_WIDTH + LEAF_HEIGHT)
DR = 1.0                          # breach criterion, dB
LEAF_FLAT_DB = (20.0, 30.0, 40.0, 50.0)
BANDS = bands.nominal(100.0, 10000.0)
# Search range of the breach width, m. Without loss the model runs down to 15 nm.
# In real air a width below about 0.1 um overflows the channel functions
# (|Im k_s| d > 700), and the breach widths are far above 1 um.
W_MIN = {False: 3e-8, True: 1e-6}
W_MAX = 2e-2
GRID = 30                         # widths per search range, to bracket the first crossing
CRIT = 0.25                       # claim C5: closed form within 25 % of the exact width
TABLE = ((30.0, 1000.0), (30.0, 4000.0), (40.0, 1000.0), (40.0, 4000.0), (50.0, 1000.0), (50.0, 4000.0))
F6_WIDTHS = (0.0, 0.1e-3, 0.3e-3, 1e-3, 2e-3, 3e-3)
F6_LEAF_RW = (20, 30, 40, 50)
# Reference door of the plan: 2 mm at the sides and the top (mid-wall), 5 mm at the bottom (at the floor).
REFERENCE_CLEARANCE = ((2e-3, 2 * LEAF_HEIGHT + LEAF_WIDTH, "mid"), (5e-3, LEAF_WIDTH, "edge"))


def band_leak(w, pts, lossy):
    """Band mean of the leak area per metre of slit, m^2/m."""
    return float(np.mean(leak_area(SlitGap.straight(w, DEPTH), pts, AIR, lossy)))


def exact_breach(pts, lossy, targets):
    """Smallest width with (band leak area per metre) x L / S = target, for each target eps x tau_leaf.

    A log-spaced grid brackets the first crossing; brentq refines it in ln w.
    Returns (widths, monotonic), width None where the target lies outside the search range.
    """
    lw = np.linspace(np.log(W_MIN[lossy]), np.log(W_MAX), GRID)
    leak = np.array([band_leak(np.exp(x), pts, lossy) for x in lw]) * GAP_LENGTH / AREA
    monotonic = bool(np.all(np.diff(leak) > 0.0))
    out = []
    for t in targets:
        above = np.nonzero(leak >= t)[0]
        if above.size == 0 or above[0] == 0:
            out.append(None)
            continue
        i = above[0]
        g = lambda x: np.log(band_leak(np.exp(x), pts, lossy) * GAP_LENGTH / AREA / t)
        out.append(float(np.exp(optimize.brentq(g, lw[i - 1], lw[i], xtol=1e-9))))
    return out, monotonic


def breach_grid():
    eps = laws.breach_epsilon(DR)
    taus = [10.0 ** (-R / 10.0) for R in LEAF_FLAT_DB]
    rows = []
    for fc, pts in zip(BANDS, bands.band_points(BANDS)):
        for lossy in (False, True):
            widths, mono = exact_breach(pts, lossy, [eps * t for t in taus])
            for R, tau, w in zip(LEAF_FLAT_DB, taus, widths):
                row = {"band_hz": float(fc), "leaf_R_dB": R, "lossy": lossy, "width_m": w,
                       "monotonic_leak": mono, "delta_v_m": float(AIR.delta_v(fc)),
                       "X1_band": None if w is None else
                       [float(laws.X_n(w, DEPTH, f, 1, AIR, lossy)) for f in (pts[0], pts[-1])],
                       "laws": {}}
                if w is not None:
                    row["kw"] = float(AIR.k(pts[-1]) * w)
                    row["width_over_delta_v"] = w / row["delta_v_m"]
                for law in laws.LAWS:
                    wl = laws.breach_width_law(law, tau, AREA, GAP_LENGTH, DEPTH, pts, AIR, DR)
                    ok = w is not None and np.isfinite(wl) and laws.law_in_range(law, w, DEPTH, pts, AIR, lossy)
                    row["laws"][law] = {"width_m": wl if np.isfinite(wl) else None, "in_range": bool(ok),
                                        "error": (wl / w - 1.0) if (w and np.isfinite(wl)) else None}
                rows.append(row)
    return rows


def verdicts(rows):
    out = {}
    for law in laws.LAWS:
        sel = [r for r in rows if r["laws"][law]["in_range"]]
        errs = [r["laws"][law]["error"] for r in sel]
        worst = max(sel, key=lambda r: abs(r["laws"][law]["error"])) if sel else None
        out[f"C5_{law}"] = {
            "claim": "C5", "law": law, "test": f"closed form '{law}' against the exact breach width (1 dB) inside its stated range",
            "range": RANGES[law], "criterion": f"|w_law / w_exact - 1| <= {CRIT}",
            "n_points": len(sel), "max_abs_error": max(abs(e) for e in errs) if errs else None,
            "worst": None if worst is None else {"band_hz": worst["band_hz"], "leaf_R_dB": worst["leaf_R_dB"],
                                                 "lossy": worst["lossy"], "width_m": worst["width_m"],
                                                 "error": worst["laws"][law]["error"]},
            "pass": (bool(max(abs(e) for e in errs) <= CRIT) if errs else None),
            "note": None if errs else "no band of the grid lies inside the stated range"}
    return out


RANGES = {
    "below": f"X_1 <= {laws.SUB_RESONANT:.3f} over the whole band; in real air also w >= {laws.LOSS_FREE:g} delta_v",
    "resonant_lossless": f"no loss; X_1 >= {laws.ONSET} over the whole band; no mode with {laws.ONSET} > X_n >= 1 in the band",
    "resonant_thin": f"real air; the same onset rule; {laws.MUCH:g} w_att <= w <= w_c,n / {laws.MUCH:g} for every mode that counts (row A2)",
}


def table(rows):
    """The table of claim C5, recomputed."""
    out = []
    for R, fc in TABLE:
        pick = {r["lossy"]: r["width_m"] for r in rows if r["leaf_R_dB"] == R and r["band_hz"] == fc}
        out.append({"leaf_R_dB": R, "band_hz": fc, "width_lossless_m": pick[False], "width_real_air_m": pick[True]})
    return out


def figure_F5(rows):
    curves = []
    for R in LEAF_FLAT_DB:
        for lossy in (False, True):
            sel = [r for r in rows if r["leaf_R_dB"] == R and r["lossy"] == lossy]
            curves.append({"leaf_R_dB": R, "lossy": lossy, "band_hz": [r["band_hz"] for r in sel],
                           "width_m": [r["width_m"] for r in sel],
                           "laws": {law: {"width_m": [r["laws"][law]["width_m"] for r in sel],
                                          "in_range": [r["laws"][law]["in_range"] for r in sel]} for law in laws.LAWS}})
    dv = AIR.delta_v(BANDS)
    return {"curves": curves, "band_hz": BANDS, "delta_v_m": dv, "two_delta_v_m": 2.0 * dv, "five_delta_v_m": 5.0 * dv}


def figure_F6():
    """R(f) of the reference door: uniform mid-wall gaps, and the reference clearances."""
    fc = BANDS
    rw_sel = np.isin(fc, RW_BANDS)
    stc_sel = np.isin(fc, STC_BANDS)
    cases = [{"label": f"w = {w * 1e3:g} mm", "gaps": () if w == 0.0 else ((SlitGap.straight(w, DEPTH), GAP_LENGTH),),
              "width_m": w} for w in F6_WIDTHS]
    cases.append({"label": "reference clearances", "width_m": None,
                  "gaps": tuple((SlitGap.straight(w, DEPTH, mount=m), L) for w, L, m in REFERENCE_CLEARANCE)})
    out = []
    for Rw in F6_LEAF_RW:
        leaf = leaf_for_Rw(Rw, air=AIR)
        for case in cases:
            R = door_R(Door(AREA, case["gaps"], leaf), fc, AIR)
            C, Ctr = spectrum_terms(R[rw_sel], fc[rw_sel])
            out.append({"leaf_Rw_dB": Rw, "leaf_surface_mass": leaf.surface_mass, "label": case["label"],
                        "width_m": case["width_m"], "band_hz": fc, "R_dB": R,
                        "Rw": rating_Rw(R[rw_sel], fc[rw_sel]), "C": C, "Ctr": Ctr,
                        "STC": rating_STC(R[stc_sel], fc[stc_sel])})
    return {"curves": out, "gap_length_m": GAP_LENGTH, "area_m2": AREA,
            "reference_clearances": [{"width_m": w, "length_m": L, "mount": m} for w, L, m in REFERENCE_CLEARANCE],
            "leaf_model": "MassLawLeaf (field-incidence mass law, no coincidence dip), the lightest leaf with this R_w",
            "note": "The floor gap uses the mirror rule (mount 'edge'), which work package WP6 still has to confirm with level 2."}


def headline(rows, f6):
    def pick(R, fc, lossy):
        return next(r["width_m"] for r in rows if r["leaf_R_dB"] == R and r["band_hz"] == fc and r["lossy"] == lossy)

    lossless, real = pick(40.0, 4000.0, False), pick(40.0, 4000.0, True)
    ratio = {}
    for R in LEAF_FLAT_DB:
        v = [r["width_over_delta_v"] for r in rows if r["lossy"] and r["leaf_R_dB"] == R and r["width_m"]]
        ratio[f"{R:g}"] = {"min": min(v), "max": max(v)}
    door40 = next(c for c in f6["curves"] if c["leaf_Rw_dB"] == 40 and c["width_m"] == 2e-3)
    i4k = list(door40["band_hz"]).index(4000.0)
    sealed40 = next(c for c in f6["curves"] if c["leaf_Rw_dB"] == 40 and c["width_m"] == 0.0)
    return {
        "breach_40dB_4kHz_lossless_m": lossless,
        "breach_40dB_4kHz_real_air_m": real,
        "breach_40dB_4kHz_ratio_real_over_lossless": real / lossless,
        "breach_40dB_4kHz_real_air_over_delta_v": real / float(AIR.delta_v(4000.0)),
        "real_air_breach_over_delta_v_by_leaf_R": ratio,
        "door_Rw40_2mm_gap_R_4kHz_dB": float(door40["R_dB"][i4k]),
        "door_Rw40_sealed_R_4kHz_dB": float(sealed40["R_dB"][i4k]),
        "door_Rw40_2mm_gap_Rw_STC": [door40["Rw"], door40["STC"]],
        "door_Rw40_sealed_Rw_STC": [sealed40["Rw"], sealed40["STC"]],
    }


def run():
    rows = breach_grid()
    f6 = figure_F6()
    data = {
        "breach": rows,
        "verdicts": verdicts(rows),
        "table_C5": table(rows),
        "F5": figure_F5(rows),
        "F6": f6,
        "headline": headline(rows, f6),
    }
    inputs = {"depth_m": DEPTH, "area_m2": AREA, "gap_length_m": GAP_LENGTH, "delta_R_dB": DR,
              "leaf_R_flat_dB": LEAF_FLAT_DB, "bands_hz": BANDS, "points_per_band": 25,
              "search_range_m": {"lossless": [W_MIN[False], W_MAX], "real_air": [W_MIN[True], W_MAX]}, "mount": "mid", "level": "tl", "max_angle_deg": 90.0,
              "ranges": RANGES, "much": laws.MUCH,
              "leaf_class_meaning": "breach: a leaf with this R in every band (as in the table of claim C5); "
                                    "F6: a mass-law leaf with this R_w"}
    write_result("breach", data, inputs, AIR)
    for k, v in data["verdicts"].items():
        print(f"  {k}: pass={v['pass']} n={v['n_points']} max={v['max_abs_error']}")


if __name__ == "__main__":
    run()
