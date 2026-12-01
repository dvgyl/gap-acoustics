"""The practical door rule in rating terms.

How wide may the gaps around a door be before its single-number ratings fall
by 1 dB? Door: leaf 0.9 m x 2.1 m (S = 1.89 m2), perimeter 6.0 m, gap depth
40 mm, mass-law leaves with R_w 30, 40 and 50 (`leaf_for_Rw`, no coincidence
dip), real air, level 1 (angle integral, band mean of tau, 25 points per band).

The ratings are the unrounded `rw_continuous` and `stc_continuous` of
`studies.ajar_door`. `leaf_for_Rw` builds the lightest leaf that just reaches
its integer R_w, so the integer R_w falls at any gap at all.

Gap cases (w_mean = the mean width):
  mid_wall     a uniform gap of width w along all 6.0 m, mid-wall mount.
  floor        the bottom edge (0.9 m) at the floor (mount "edge", mirror rule),
               the other 5.1 m mid-wall, all of width w.
  wedge        every edge is a wedge: its width grows linearly from 0 to
               2 w_mean along it (a leaf hung out of square).
  floor_wedge  the wedge on every edge, with the bottom edge at the floor.
The wedge uses the local theory (integral of the leak per metre of the local
width, as `studies.uneven_gap.local_leak`). In that theory only the spread of
widths along each mount counts, so the result does not depend on where the
widest point is. A wedge width is given at its mean and at its widest point.

Parts of the result:
  rating_widths          the 1 dB widths of R_w and STC, the loss at 0.1 mm,
                         and the widths for a level error of +-3 and +-4 dB.
  rule_0p1mm             in which cases 0.1 mm keeps both ratings within 1 dB.
  ideal_air_mid_wall     the mid-wall 1 dB widths without boundary layers.
  door_4kHz_band            the 1 dB width of each door in its 4 kHz band, real
                         and ideal air.
  sensitivity            how a level error moves the tolerable width in four
                         regimes (friction w^6, the 40 dB / 4 kHz headline,
                         resonant w^3, plug w^2 below the resonance).
  validation_direction   for each validation criterion, whether the model
                         over- or under-predicts the transmitted sound, what it
                         is compared with, and the count of the failed criteria
                         that compare the full model with a measurement.
  error_rerun            the 0.1 mm rule again with every gap leaking e dB more,
                         for e = 3.0 dB and the two largest measured
                         under-predictions (series mean and single point), read
                         from validation_direction.
  thick_door             the mid-wall R_w and STC widths of a 54 mm deep gap,
                         ideal and real air, and the pre-set flag on the R_w 40 door.

Level error e (dB): the real gap leaks e dB more than the model. A positive e
makes the tolerable width smaller.

Writes results/door_rule.json.
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy import interpolate, optimize

from gap_acoustics import Air, SlitGap, bands, laws, leaf_for_Rw, leak_area
from studies import RESULTS, write_result
from studies.ajar_door import rw_continuous, stc_continuous

NAME = "door_rule"
AIR = Air()
DEPTH = 0.04
THICK_DEPTH = 0.054                          # a thicker door: f_1 near the 3.15 kHz band, inside R_w
THICK_FLAG_RATIO = 2.0                       # pre-set: real over ideal in R_w >= 2 for the R_w 40 door
ROUND_ERROR_DB = 3.0                         # the round error of the rerun; the two others come from the data
LEAF_W, LEAF_H = 0.9, 2.1
AREA = LEAF_W * LEAF_H
PERIMETER = 2.0 * (LEAF_W + LEAF_H)          # 6.0 m
FLOOR_LENGTH = LEAF_W
DOOR_RW = (30, 40, 50)
RATINGS = ("Rw", "STC")
CASES = {"mid_wall": (False, False), "floor": (True, False), "wedge": (False, True), "floor_wedge": (True, True)}
DR = 1.0                                     # dB, the rule
EPS = laws.breach_epsilon(DR)
RULE_WIDTH = 0.1e-3                          # the 0.1 mm rule
ERRORS_DB = (-4.0, -3.0, 3.0, 4.0)
RATING_BANDS = bands.nominal(100.0, 4000.0)  # R_w uses 100 to 3150 Hz, STC 125 to 4000 Hz
N_BAND = 25
PTS = bands.band_points(RATING_BANDS, N_BAND)
FREQS = PTS.ravel()
# Width tables, m. Below 0.5 um the real-air channel functions overflow and the leak (w^6) is negligible.
TABLE = {True: np.geomspace(0.5e-6, 6e-3, 241), False: np.geomspace(2e-8, 6e-3, 281)}
N_WEDGE = 96                                 # Gauss points across a wedge
SEARCH = {True: np.geomspace(1e-6, 3e-3, 61), False: np.geomspace(3e-8, 3e-3, 76)}
# Flat-leaf breach widths (as studies.breach): search range per air model.
FLAT_SEARCH = {True: (1e-6, 2e-2), False: (1.5e-8, 2e-2)}
NO_BIAS_DB = 0.5                             # |model - reference| below this: no clear bias
SLOPE_STEP = 0.01                            # step in ln w for the local slope


# ---------------------------------------------------------------- leak tables

class LeakTable:
    """Leak area per metre (m^2/m) at the band points, as a cubic spline in (ln w, ln A')."""

    def __init__(self, mount: str, lossy: bool, depth: float = DEPTH):
        self.mount, self.lossy, self.depth = mount, lossy, depth
        self.w = TABLE[lossy]
        tab = np.array([self.direct(float(w)) for w in self.w])
        self.spline = interpolate.CubicSpline(np.log(self.w), np.log(np.maximum(tab, 1e-300)), axis=0)

    def direct(self, w):
        return np.asarray(leak_area(SlitGap.straight(w, self.depth, mount=self.mount), FREQS, AIR, self.lossy), float)

    def uniform(self, w):
        """Leak per metre of a uniform gap of width w, shape (n_freqs,)."""
        if w > self.w[-1]:
            raise ValueError(f"width {w:g} m beyond the table")
        if w < self.w[0]:
            return np.zeros(FREQS.size)
        return np.exp(self.spline(np.log(w)))

    def wedge(self, w_mean, n=N_WEDGE):
        """Mean leak per metre of a wedge from 0 to 2 w_mean: integral_0^1 A'(2 w_mean u) du."""
        x, g = np.polynomial.legendre.leggauss(n)
        u, g = 0.5 * (x + 1.0), 0.5 * g
        w = 2.0 * w_mean * u
        if w[-1] > self.w[-1]:
            raise ValueError(f"width {w[-1]:g} m beyond the table")
        keep = w >= self.w[0]
        vals = np.exp(self.spline(np.log(w[keep])))
        return g[keep] @ vals

    def interp_error_dB(self):
        """Largest band-point error of the spline against direct evaluation, at widths between nodes."""
        mids = np.sqrt(self.w[:-1] * self.w[1:])
        pick = mids[np.linspace(len(mids) // 8, len(mids) - 1, 6).astype(int)]
        return max(float(np.max(np.abs(10 * np.log10(self.uniform(float(w)) / self.direct(float(w)))))) for w in pick)


def make_tables():
    return {(True, "mid"): LeakTable("mid", True), (True, "edge"): LeakTable("edge", True),
            (False, "mid"): LeakTable("mid", False)}


def case_leak(tables, case, w_mean, lossy=True):
    """Total leak area of the door (m^2) at the band points for a gap case of mean width w_mean."""
    floor, wedge = CASES[case]
    per_metre = (lambda t: t.wedge(w_mean)) if wedge else (lambda t: t.uniform(w_mean))
    mid_length = PERIMETER - FLOOR_LENGTH if floor else PERIMETER
    total = mid_length * per_metre(tables[(lossy, "mid")])
    if floor:
        total = total + FLOOR_LENGTH * per_metre(tables[(lossy, "edge")])
    return total


# ---------------------------------------------------------------- ratings

class RatedDoor:
    """A mass-law door of class R_w with gaps: band R and the unrounded ratings."""

    def __init__(self, Rw: int):
        self.Rw = Rw
        self.leaf = leaf_for_Rw(Rw, air=AIR)
        self.tau_leaf = self.leaf.tau(FREQS, AIR)
        self.sealed = self.ratings(np.zeros(FREQS.size))

    def ratings(self, total_leak, gain=1.0):
        tau = self.tau_leaf + gain * total_leak / AREA
        R = -10.0 * np.log10(tau.reshape(PTS.shape).mean(axis=1))
        return {"Rw": rw_continuous(R[:16]), "STC": stc_continuous(R[1:]), "R": R}


def first_crossing(fun, grid):
    """Smallest x on the log grid with fun(x) <= 0, refined by brentq in ln x. (x or None, monotonic).

    None when no grid point crosses, or when the first grid point already has fun <= 0 (below the range).
    """
    vals = np.array([fun(float(x)) for x in grid])
    hit = np.nonzero(vals <= 0.0)[0]
    monotonic = bool(np.all(np.diff(vals) <= 1e-12))
    if hit.size == 0 or hit[0] == 0:
        return None, monotonic
    j = int(hit[0])
    x = optimize.brentq(lambda t: fun(float(np.exp(t))), np.log(grid[j - 1]), np.log(grid[j]), xtol=1e-10)
    return float(np.exp(x)), monotonic


def rating_width(door, tables, case, which, lossy=True, error_dB=0.0):
    """Smallest mean width (m) at which the unrounded rating falls DR below the sealed value."""
    target = door.sealed[which] - DR
    gain = 10.0 ** (error_dB / 10.0)
    return first_crossing(lambda w: door.ratings(case_leak(tables, case, w, lossy), gain)[which] - target,
                          SEARCH[lossy])


def rating_loss(door, tables, case, w_mean, gain=1.0):
    r = door.ratings(case_leak(tables, case, w_mean), gain)
    return {k: door.sealed[k] - r[k] for k in RATINGS}


def rating_widths(tables, doors):
    out, flags = {}, []
    for Rw, door in doors.items():
        d = {"leaf_surface_mass_kg_m2": door.leaf.surface_mass, "Rw_cont_sealed": door.sealed["Rw"],
             "STC_cont_sealed": door.sealed["STC"], "R_sealed_band_dB": door.sealed["R"], "cases": {}}
        for case, (_, wedge) in CASES.items():
            loss_mean = rating_loss(door, tables, case, RULE_WIDTH)
            loss_widest = rating_loss(door, tables, case, RULE_WIDTH / 2.0) if wedge else loss_mean
            c = {}
            for which in RATINGS:
                w, mono = rating_width(door, tables, case, which)
                flags.append(mono)
                sens = [rating_width(door, tables, case, which, error_dB=e)[0] for e in ERRORS_DB]
                c[which] = {
                    "width_mean_m": w, "width_widest_m": (2.0 * w if wedge else w),
                    "loss_at_0p1mm_mean_dB": loss_mean[which],
                    "loss_at_0p1mm_widest_dB": loss_widest[which],
                    "within_1dB_at_0p1mm_mean": bool(loss_mean[which] <= DR),
                    "within_1dB_at_0p1mm_widest": bool(loss_widest[which] <= DR),
                    "sensitivity": {"error_dB": ERRORS_DB, "width_mean_m": sens,
                                    "change": [s / w - 1.0 for s in sens]},
                }
            d["cases"][case] = c
        out[f"Rw{Rw}"] = d
        print(f"  ratings, R_w {Rw} door: " + ", ".join(
            f"{case} {d['cases'][case]['Rw']['width_mean_m'] * 1e3:.3f}/{d['cases'][case]['STC']['width_mean_m'] * 1e3:.3f} mm"
            for case in CASES))
    return out, bool(all(flags))


def rule_statement(rw):
    """Which (door, case, rating) keep the loss within 1 dB at 0.1 mm."""
    holds, fails = [], []
    for door, d in rw.items():
        for case, c in d["cases"].items():
            for which in RATINGS:
                item = {"door": door, "case": case, "rating": which, "loss_dB": c[which]["loss_at_0p1mm_mean_dB"],
                        "width_1dB_mean_m": c[which]["width_mean_m"]}
                (holds if c[which]["within_1dB_at_0p1mm_mean"] else fails).append(item)
    widest_all = all(c[w]["within_1dB_at_0p1mm_widest"] for d in rw.values() for c in d["cases"].values() for w in RATINGS)
    if fails:
        text = ("With a mean gap of 0.1 mm both ratings stay within 1 dB in every case except "
                + "; ".join(f"{f['door'].replace('Rw', 'R_w ')} {f['case'].replace('_', ' ')} {f['rating']} "
                            f"({f['loss_dB']:.2f} dB, 1 dB at {f['width_1dB_mean_m'] * 1e3:.3f} mm)" for f in fails) + ".")
    else:
        text = "With a mean gap of 0.1 mm both ratings stay within 1 dB in every case."
    text += (" If 0.1 mm is the widest point of the wedge, every case holds." if widest_all
             else " Some cases fail even when 0.1 mm is the widest point of the wedge.")
    return {"holds": holds, "fails": fails, "all_hold_if_0p1mm_is_widest_point": bool(widest_all), "statement": text}


def ideal_air_mid_wall(tables, doors, rw_real):
    out = {}
    for Rw, door in doors.items():
        d = {}
        for which in RATINGS:
            w, _ = rating_width(door, tables, "mid_wall", which, lossy=False)
            real = rw_real[f"Rw{Rw}"]["cases"]["mid_wall"][which]["width_mean_m"]
            d[which] = {"width_ideal_m": w, "width_real_m": real, "real_over_ideal": real / w}
        out[f"Rw{Rw}"] = d
    return out


# ---------------------------------------------------------------- one band

def band_leak(w, pts, lossy, mount="mid"):
    """Band mean of the leak area per metre (m^2/m), direct evaluation."""
    return float(np.mean(leak_area(SlitGap.straight(w, DEPTH, mount=mount), pts, AIR, lossy)))


def band_width(target, pts, lossy):
    """Smallest w with band_leak(w) >= target (m^2/m): first crossing on a log grid, then brentq."""
    lo, hi = FLAT_SEARCH[lossy]
    w, _ = first_crossing(lambda w: np.log(target / max(band_leak(w, pts, lossy), 1e-300)), np.geomspace(lo, hi, 60))
    return w


def local_slope(w, pts, lossy=True):
    """d ln(band leak) / d ln w at w."""
    a = band_leak(w * np.exp(SLOPE_STEP), pts, lossy)
    b = band_leak(w * np.exp(-SLOPE_STEP), pts, lossy)
    return float(np.log(a / b) / (2.0 * SLOPE_STEP))


def flat_width(fc, leaf_R, lossy=True, length=PERIMETER, error_dB=0.0):
    """1 dB breach width (m) of a flat leaf of R dB in the band fc, gap of this length (as studies.breach)."""
    pts = bands.band_points([fc], N_BAND)[0]
    target = EPS * 10.0 ** (-leaf_R / 10.0) * AREA / length / 10.0 ** (error_dB / 10.0)
    return band_width(target, pts, lossy)


def door_4kHz_band(doors):
    """Each door's own 1 dB width in its 4 kHz band (uniform mid-wall gap, 6.0 m), real and ideal air."""
    i4k = list(RATING_BANDS).index(4000.0)
    pts = PTS[i4k]
    out = {}
    for Rw, door in doors.items():
        tau_leaf = door.tau_leaf.reshape(PTS.shape)[i4k]
        target = EPS * float(np.mean(tau_leaf)) * AREA / PERIMETER
        real, ideal = band_width(target, pts, True), band_width(target, pts, False)
        R0 = float(door.sealed["R"][i4k])
        R01 = -10.0 * np.log10(np.mean(tau_leaf + PERIMETER * np.asarray(
            leak_area(SlitGap.straight(RULE_WIDTH, DEPTH), pts, AIR, True)) / AREA))
        out[f"Rw{Rw}"] = {"band_hz": 4000.0, "R_sealed_4kHz_dB": R0, "width_1dB_real_air_m": real,
                          "width_1dB_ideal_air_m": ideal, "real_over_ideal": None if ideal is None else real / ideal,
                          "ideal_note": None if ideal is not None else
                          f"below {FLAT_SEARCH[False][0]:g} m, the lower end of the ideal-air model",
                          "loss_at_0p1mm_real_air_dB": R0 - float(R01)}
    return {"reference_door": "Rw40", "doors": out, "gap": "uniform, mid-wall, along the whole perimeter"}


# ---------------------------------------------------------------- sensitivity

def power_law_change(p):
    """Width change for a leak that grows as w^p: w(e) / w(0) - 1 = 10^(-e / (10 p)) - 1."""
    return [10.0 ** (-e / (10.0 * p)) - 1.0 for e in ERRORS_DB]


def flat_case(fc, leaf_R, with_ideal=False, length=PERIMETER):
    pts = bands.band_points([fc], N_BAND)[0]
    w0 = flat_width(fc, leaf_R, length=length)
    ws = [flat_width(fc, leaf_R, length=length, error_dB=e) for e in ERRORS_DB]
    out = {"band_hz": fc, "leaf_R_dB": leaf_R, "gap_length_m": length, "width_m": w0, "local_slope": local_slope(w0, pts),
           "width_with_error_m": ws, "change": [w / w0 - 1.0 for w in ws],
           "change_power_law_local_slope": power_law_change(local_slope(w0, pts))}
    if with_ideal:
        wi = flat_width(fc, leaf_R, lossy=False, length=length)
        out.update({"width_ideal_air_m": wi, "real_over_ideal": w0 / wi,
                    "real_over_ideal_with_error": [w / wi for w in ws]})
    return out


def breach_json_length():
    """Gap length of results/breach.json (the source of the band headline), or None."""
    try:
        with open(RESULTS / "breach.json") as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        return None, None
    return doc["inputs"]["gap_length_m"], doc["data"]["headline"]


def breach_json_check(at_length):
    """The 40 dB / 4 kHz width at the gap length of results/breach.json, against its stored value."""
    L, head = breach_json_length()
    if L is None:
        return {"available": False}
    stored = head["breach_40dB_4kHz_real_air_m"]
    mine = at_length["headline_40dB_4kHz"]["width_m"]
    return {"available": True, "breach_json_gap_length_m": L, "breach_json_width_m": stored,
            "this_study_width_m": mine, "rel_difference": mine / stored - 1.0}


def sensitivity(rw):
    reg = {
        "friction_w6": {"power": 6, "change_power_law": power_law_change(6),
                        "flat_50dB_4kHz": flat_case(4000.0, 50.0)},
        "headline_40dB_4kHz": flat_case(4000.0, 40.0, with_ideal=True),
        "resonant_w3": {"power": 3, "change_power_law": power_law_change(3),
                        "flat_20dB_4kHz": flat_case(4000.0, 20.0), "flat_30dB_4kHz": flat_case(4000.0, 30.0)},
        "plug_w2": {"power": 2, "change_power_law": power_law_change(2),
                    "flat_30dB_1kHz": flat_case(1000.0, 30.0), "flat_40dB_1kHz": flat_case(1000.0, 40.0)},
    }
    L, _ = breach_json_length()
    at_breach = None
    if L is not None:
        at_breach = {"gap_length_m": L, "headline_40dB_4kHz": flat_case(4000.0, 40.0, with_ideal=True, length=L),
                     "flat_50dB_4kHz": flat_case(4000.0, 50.0, length=L)}
    ratings = {"error_dB": ERRORS_DB,
               "note": "change of the 1 dB width, smallest and largest over the four cases and R_w and STC; "
                       "per case under rating_widths"}
    for door, d in list(rw.items()) + [("all", None)]:
        pool = [d] if d else list(rw.values())
        ch = {e: [x for dd in pool for c in dd["cases"].values() for which in RATINGS
                  for ee, x in zip(ERRORS_DB, c[which]["sensitivity"]["change"]) if ee == e] for e in ERRORS_DB}
        ratings[door] = {"change_min": [min(ch[e]) for e in ERRORS_DB], "change_max": [max(ch[e]) for e in ERRORS_DB]}
    return {"error_dB": ERRORS_DB, "definition": "e: the real gap leaks e dB more than the model; change = w(e) / w(0) - 1",
            "regimes": reg, "at_breach_json_gap_length": at_breach, "ratings": ratings,
            "breach_json_check": breach_json_check(at_breach) if at_breach else {"available": False}}


# ---------------------------------------------------------------- validation misses

def _load(name):
    with open(RESULTS / f"{name}.json") as fh:
        return json.load(fh)


def _get(doc, path):
    x = doc
    for k in path.split("/"):
        x = x[int(k)] if isinstance(x, list) else x[k]
    return x


def _crit(doc, cid, post_hoc=False):
    pool = doc.get("criteria_post_hoc", []) if post_hoc else doc["criteria"]
    return next(c for c in pool if c["id"] == cid)


def _direction(model_minus_ref_dB):
    """R or TL of the model minus the reference: positive means the model transmits less."""
    if model_minus_ref_dB is None:
        return "no level"
    if abs(model_minus_ref_dB) < NO_BIAS_DB:
        return f"no clear bias (below {NO_BIAS_DB:g} dB)"
    if model_minus_ref_dB > 0:
        return "model under-predicts the transmitted sound"
    if model_minus_ref_dB < 0:
        return "model over-predicts the transmitted sound"
    return "no bias"


COMPARED = {"measured": "measured", "graph": "calculated graph",
            "no_room": "measured level difference, no room term",
            "room": "measured level difference, post-hoc room term"}


def _row(data_set, cid, passed, quantity, value, source, post_hoc=False, reference="measured", note=None,
         direction=None, compared="measured", statistic="mean"):
    """One comparison. `compared` is a COMPARED key. `statistic`: mean, worst point, single band, or none."""
    return {"data_set": data_set, "criterion": cid, "passed": passed, "post_hoc": post_hoc,
            "reference": reference, "compared_with": COMPARED[compared], "statistic": statistic,
            "quantity": quantity, "model_minus_reference_dB": value,
            "direction": direction or _direction(value if isinstance(value, (int, float)) else None),
            "source": source, "note": note}


def _signed_band(model_bands, model_R, meas_bands, meas_R, band):
    i = list(model_bands).index(band)
    j = list(meas_bands).index(band)
    return float(model_R[i] - meas_R[j])


def _worst_band(model_bands, model_R, meas_bands, meas_R):
    """(band, model - measured) of the largest absolute difference over the measured bands."""
    best = None
    for fb, r in zip(meas_bands, meas_R):
        if fb in model_bands:
            d = float(model_R[list(model_bands).index(fb)] - r)
            if best is None or abs(d) > abs(best[1]):
                best = (fb, d)
    return best


def validation_direction():
    rows = []
    # E1: resonance frequency, not a level
    e1 = _load("validate_E1")
    for fig in ("fig4", "fig7"):
        for cid, model in ((f"E1-{fig}-rms", "lossy"), (f"E1-{fig}-lossless-ratio", "lossless")):
            m = _get(e1, f"results/{fig}/{model}/mean_rel_A")
            rows.append(_row("E1", cid, _crit(e1, cid)["passed"], f"mean relative error of the resonance frequency, "
                             f"{'real-air' if model == 'lossy' else 'lossless'} model (model / measured - 1)",
                             None, f"validate_E1.json: results/{fig}/{model}/mean_rel_A",
                             direction=f"no level; model frequency {'higher' if m > 0 else 'lower'} by {abs(m) * 100:.2f} %",
                             note={"mean_rel": m}, statistic="none"))
    # E2: Gomperts' tubes (measured R_min) and his design graph (a calculation)
    e2 = _load("validate_E2")
    d2 = _load("diagnose_E2")
    pts = _get(e2, "results/fig6/points")
    worst = max(pts, key=lambda p: abs(p["err_full_dB"]))
    for s in ("d4.4mm", "d9.3mm", "d29.4mm"):
        v = _get(e2, f"results/fig6/errors_per_series/{s}/full/mean")
        rows.append(_row("E2", "E2-fig6-peaks", _crit(e2, "E2-fig6-peaks")["passed"],
                         f"R_min, full model minus measured, mean over the {s} tube", v,
                         f"validate_E2.json: results/fig6/errors_per_series/{s}/full/mean"))
    rows.append(_row("E2", "E2-fig6-peaks", _crit(e2, "E2-fig6-peaks")["passed"],
                     "R_min, full model minus measured, worst point", worst["err_full_dB"],
                     "validate_E2.json: results/fig6/points (largest |err_full_dB|)", note={"series": worst["series"]},
                     statistic="worst point"))
    rows.append(_row("E2", "E2-fig7-contours", _crit(e2, "E2-fig7-contours")["passed"],
                     "R of the viscous-only model minus Gomperts' contour label, mean",
                     _get(e2, "results/fig7/errors_viscous_only/mean"),
                     "validate_E2.json: results/fig7/errors_viscous_only/mean", reference="Gomperts' calculation",
                     compared="graph"))
    rows.append(_row("E2", "E2-fig7-contours-full-posthoc", _crit(d2, "E2-fig7-contours-full-posthoc", True)["passed"],
                     "R of the full model minus Gomperts' contour label, mean",
                     _get(e2, "results/fig7/errors_full/mean"), "validate_E2.json: results/fig7/errors_full/mean",
                     post_hoc=True, reference="Gomperts' calculation", compared="graph"))
    for where in ("middle", "corner"):
        for cid, key, ph in ((f"E2-fig7-arrow-{where}", "deltaR_at_tip_viscous_only_dB", False),
                             (f"E2-fig7-arrow-{where}-full-posthoc", "deltaR_at_tip_full_dB", True)):
            dr = _get(e2, f"results/arrow/{where}/{key}")
            # A larger loss of the wall than the 1 dB of the arrow: the model transmits more.
            rows.append(_row("E2", cid, _crit(d2 if ph else e2, cid, ph)["passed"],
                             "loss of the wall at the arrow tip, model minus Gomperts' 1 dB (sign inverted to R)",
                             -(dr - 1.0), f"validate_E2.json: results/arrow/{where}/{key}", post_hoc=ph,
                             reference="Gomperts' calculation", note={"deltaR_model_dB": dr}, compared="graph",
                             statistic="single point"))
    # E3: laboratory slits
    e3 = _load("validate_E3")
    for fig in ("fig3", "fig2"):
        res = _get(e3, f"results/{fig}")
        for lab, L in res["labs"].items():
            cid = f"E3-{fig}-{lab}-mae"
            rows.append(_row("E3", cid, _crit(e3, cid)["passed"], "band R, model minus measured, mean 250 to 3150 Hz",
                             L["error_lossy"]["mean"], f"validate_E3.json: results/{fig}/labs/{lab}/error_lossy/mean"))
            cid = f"E3-{fig}-{lab}-resonance"
            if any(c["id"] == cid for c in e3["criteria"]):
                rb = res["resonance_band_Hz"]
                v = _signed_band(res["bands_Hz"], res["model_R_dB"]["lossy"], L["bands_Hz"], L["R_meas_dB"], rb)
                rows.append(_row("E3", cid, _crit(e3, cid)["passed"], f"band R at {rb:g} Hz, model minus measured", v,
                                 f"validate_E3.json: results/{fig}/model_R_dB/lossy and labs/{lab}/R_meas_dB at {rb:g} Hz",
                                 statistic="single band"))
    # E7: field ratings of 30 doors
    e7 = _load("validate_E7")
    rows.append(_row("E7", "E7-rating-mean", _crit(e7, "E7-rating-mean")["passed"],
                     "rating, model R_w minus measured D_p,w, door-weighted mean",
                     _crit(e7, "E7-rating-mean")["mean_signed"], "validate_E7.json: criteria E7-rating-mean/mean_signed",
                     compared="no_room"))
    ratio = _crit(e7, "E7-slope")["ratio"]
    rows.append(_row("E7", "E7-slope", _crit(e7, "E7-slope")["passed"],
                     "rating change per mm of width, model over published", None,
                     "validate_E7.json: criteria E7-slope/ratio",
                     direction=f"model over-predicts the growth of the transmitted sound with width (slope x {ratio:.2f})",
                     note={"ratio": ratio}, compared="no_room", statistic="none"))
    room = _get(e7, "results/room_term_post_hoc")
    lo, hi = min(r["edge_mean_dB"] for r in room), max(r["edge_mean_dB"] for r in room)
    rows.append(_row("E7", "E7-rating-mean-room-term", _crit(e7, "E7-rating-mean-room-term", True)["passed"],
                     "rating, model minus measured with the receiving-room term, mean, over the plausible A", [lo, hi],
                     "validate_E7.json: results/room_term_post_hoc/*/edge_mean_dB", post_hoc=True,
                     direction="sign depends on the assumed room absorption A" if lo < 0 < hi else _direction(lo),
                     note={"A_m2": [r["A_m2"] for r in room]}, compared="room"))
    sl = [r["edge_slope_ratio"] for r in room]
    rows.append(_row("E7", "E7-slope-room-term", _crit(e7, "E7-slope-room-term", True)["passed"],
                     "slope ratio, model over published, with the room term, over the plausible A", None,
                     "validate_E7.json: results/room_term_post_hoc/*/edge_slope_ratio", post_hoc=True,
                     direction=f"slope x {min(sl):.2f} to x {max(sl):.2f}", note={"ratio_range": [min(sl), max(sl)]},
                     compared="room", statistic="none"))
    # E8: 100 mm deep slit
    e8 = _load("validate_E8")
    d8 = _load("diagnose_E8")
    rows.append(_row("E8", "E8-fig5-resonance-bands", _crit(e8, "E8-fig5-resonance-bands")["passed"],
                     "bands of the local minima", None, "validate_E8.json: criteria E8-fig5-resonance-bands",
                     direction="no level; same bands", statistic="none"))
    m = _get(e8, "results/measured")
    fb, d = _worst_band(_get(e8, "results/bands_Hz"), _get(e8, "results/model_R_dB/lossy"), m["bands_Hz"], m["TL_dB"])
    rows.append(_row("E8", "E8-fig5-level-max", _crit(e8, "E8-fig5-level-max")["passed"],
                     f"band R, model minus measured, worst band ({fb:g} Hz)", d,
                     "validate_E8.json: results/model_R_dB/lossy and results/measured/TL_dB", statistic="worst point"))
    rows.append(_row("E8", "E8-fig5-level-max", _crit(e8, "E8-fig5-level-max")["passed"],
                     "band R, model minus measured, mean over all bands", _get(e8, "results/errors_vs_measured/lossy/mean"),
                     "validate_E8.json: results/errors_vs_measured/lossy/mean"))
    rows.append(_row("E8", "E8-fig5-level-max", _crit(e8, "E8-fig5-level-max")["passed"],
                     "band R, model minus measured, mean above 1250 Hz (diagnosis)",
                     _get(d8, "findings/mean_error_above_1250Hz_dB/level1_diffuse_n25"),
                     "diagnose_E8.json: findings/mean_error_above_1250Hz_dB/level1_diffuse_n25"))
    # E15: Oldham's 15 slits
    e15 = _load("validate_E15")
    st = _get(e15, "results/T18/stats/L2_lossy")
    for q, key in (("all 15 slits", "mean_dB"), ("w <= 1.5 mm", "narrow_w_le_1p5_mean_dB"), ("w >= 6 mm", "wide_w_ge_6_mean_dB")):
        rows.append(_row("E15", "T18-fig4-deficit", _crit(e15, "T18-fig4-deficit")["passed"],
                         f"TL minimum at the first resonance, model minus measured, mean, {q}", st[key],
                         f"validate_E15.json: results/T18/stats/L2_lossy/{key}"))
    rows.append(_row("E15", "T19-fig3-peak-skew", _crit(e15, "T19-fig3-peak-skew")["passed"],
                     "shape of the measured peak", None, "validate_E15.json: criteria T19-fig3-peak-skew",
                     direction="no level; a test of the measured shape", statistic="none"))
    for k in _crit(e15, "T20-fig23-spectra")["value"]:
        rows.append(_row("E15", "T20-fig23-spectra", _crit(e15, "T20-fig23-spectra")["passed"],
                         f"TL 1 to 12 kHz, model minus measured, mean, {k}",
                         _get(e15, f"results/T20/{k}/errors_A/L2_lossy/mean"),
                         f"validate_E15.json: results/T20/{k}/errors_A/L2_lossy/mean"))
    # E16: the budget law (an upper bound on the attenuation), counted separately
    e16 = _load("validate_E16")
    budget = []
    for c in e16["criteria"]:
        share = c["share_of_bound"]
        budget.append({"data_set": "E16", "criterion": c["id"], "passed": c["passed"], "post_hoc": "post_hoc" in c,
                       "quantity": "band integral of the measured TL over the bound", "share_of_bound": share,
                       "direction": (f"measured attenuation above the bound by {(share - 1) * 100:.0f} %" if share > 1
                                     else f"measured attenuation at {share * 100:.0f} % of the bound"),
                       "source": f"validate_E16.json: criteria {c['id']}/share_of_bound"})
    failed = {}
    for r in rows:
        if not r["passed"] and not r["post_hoc"] and r["criterion"] not in failed:
            failed[r["criterion"]] = {"data_set": r["data_set"], "direction": r["direction"],
                                      "model_minus_reference_dB": r["model_minus_reference_dB"], "quantity": r["quantity"],
                                      "compared_with": r["compared_with"]}
    return {"convention": "model_minus_reference_dB is R (or TL, or rating) of the model minus the reference. "
                          "Positive: the model transmits less than the reference (it under-predicts the transmitted "
                          "sound). Negative: it transmits more. Below 0.5 dB: no clear bias.",
            "rows": rows, "budget_rows": budget, "failed_stored_criteria": failed,
            "against_measurements": against_measurements(rows, failed),
            "measured_errors": measured_errors(rows),
            "not_covered": "the bent slit (results/bent_slit.json) is not a validation data set and is not in this table"}


def against_measurements(rows, failed):
    """Direction of the failed stored criteria that compare the full model with a measurement.

    Left out: criteria against a calculated graph and level differences without the room
    term. The post-hoc room-term row is reported on its own, because its sign depends on the room.
    """
    kept = {k: v for k, v in failed.items() if v["compared_with"] == COMPARED["measured"]}
    left_out = {k: v["compared_with"] for k, v in failed.items() if k not in kept}
    less = sorted(k for k, v in kept.items() if "under-predicts" in v["direction"])
    more = sorted(k for k, v in kept.items() if "over-predicts" in v["direction"])
    unbiased = sorted(k for k, v in kept.items() if "no clear bias" in v["direction"])
    room = [r for r in rows if r["compared_with"] == COMPARED["room"] and isinstance(r["model_minus_reference_dB"], list)]
    return {"definition": "failed stored criteria whose first row compares the full model with a measurement; "
                          "'leaks less' = the model under-predicts the transmitted sound",
            "n_failed_stored": len(failed), "n_left_out": len(left_out), "left_out": left_out,
            "n_kept": len(kept), "n_directional": len(less) + len(more),
            "model_leaks_less": less, "model_leaks_more": more, "no_clear_bias": unbiased,
            "n_less": len(less), "n_more": len(more), "n_no_clear_bias": len(unbiased),
            "room_dependent": [{"criterion": r["criterion"], "range_dB": r["model_minus_reference_dB"],
                                "direction": r["direction"]} for r in room]}


def measured_errors(rows):
    """The two largest measured under-predictions (dB): a series mean and a single point.

    From the stored criteria (not post hoc) that compare the full model with a measurement.
    """
    meas = [r for r in rows if r["compared_with"] == COMPARED["measured"] and not r["post_hoc"]
            and isinstance(r["model_minus_reference_dB"], (int, float))]
    mean = max((r for r in meas if r["statistic"] == "mean"), key=lambda r: r["model_minus_reference_dB"])
    point = max((r for r in meas if r["statistic"] in ("worst point", "single band")),
                key=lambda r: r["model_minus_reference_dB"])
    pick = lambda r: {"dB": r["model_minus_reference_dB"], "criterion": r["criterion"],  # noqa: E731
                      "quantity": r["quantity"], "source": r["source"]}
    return {"largest_series_mean": pick(mean), "worst_single_point": pick(point)}


def error_list(vd):
    """(name, e in dB) of the error rerun: the round 3.0 dB, then the measured mean and point."""
    me = vd["measured_errors"]
    return [("round", ROUND_ERROR_DB), ("largest_series_mean", me["largest_series_mean"]["dB"]),
            ("worst_single_point", me["worst_single_point"]["dB"])]


def error_rerun(tables, doors, errors):
    """The 0.1 mm rule with every gap leaking e dB more: 24 shut-door cases and the widest-point rule."""
    out = {"definition": "every gap leaks e dB more than the model; a case holds if 0.1 mm (mean width, or widest "
                         "point of a wedge) keeps the unrounded rating within 1 dB of the sealed door",
           "errors": []}
    for name, e in [("none", 0.0)] + list(errors):
        g = 10.0 ** (e / 10.0)
        cases, fails, fails_widest = [], [], []
        for Rw, door in doors.items():
            for case, (_, wedge) in CASES.items():
                lm = rating_loss(door, tables, case, RULE_WIDTH, g)
                lw = rating_loss(door, tables, case, RULE_WIDTH / 2.0, g) if wedge else lm
                for which in RATINGS:
                    w = rating_width(door, tables, case, which, error_dB=e)[0] if e else None
                    item = {"door": f"Rw{Rw}", "case": case, "rating": which, "loss_mean_dB": lm[which],
                            "loss_widest_dB": lw[which], "holds_mean": bool(lm[which] <= DR),
                            "holds_widest": bool(lw[which] <= DR), "width_1dB_mean_m": w}
                    cases.append(item)
                    if not item["holds_mean"]:
                        fails.append(f"Rw{Rw} {case} {which}")
                    if not item["holds_widest"]:
                        fails_widest.append(f"Rw{Rw} {case} {which}")
        rw_all = [Rw for Rw in doors if all(c["holds_mean"] for c in cases if c["door"] == f"Rw{Rw}")]
        robust = 0
        for Rw in sorted(doors):
            if Rw not in rw_all:
                break
            robust = Rw
        uniform = [c for c in cases if c["case"] in ("mid_wall", "floor")]
        out["errors"].append({
            "name": name, "error_dB": e, "n_cases": len(cases),
            "n_hold": sum(c["holds_mean"] for c in cases), "fails": fails,
            "n_hold_widest_point": sum(c["holds_widest"] for c in cases), "fails_widest_point": fails_widest,
            "n_uniform": len(uniform), "n_uniform_hold": sum(c["holds_mean"] for c in uniform),
            "all_hold_up_to_Rw": robust or None, "cases": cases})
        print(f"  error {e:+.2f} dB: {out['errors'][-1]['n_hold']} of {len(cases)} hold; widest point "
              f"{out['errors'][-1]['n_hold_widest_point']}; all up to R_w {robust}")
    worst = out["errors"][-1]
    out["preset_flag"] = {
        "statement": "every case up to R_w 40 holds at the worst measured point (expected before the run)",
        "error_dB": worst["error_dB"],
        "verdict": bool(all(c["holds_mean"] for c in worst["cases"] if c["door"] in ("Rw30", "Rw40")))}
    return out


def thick_door(doors):
    """Mid-wall R_w and STC widths of a 54 mm deep gap, ideal and real air, with the pre-set R_w 40 flag."""
    t = {(True, "mid"): LeakTable("mid", True, THICK_DEPTH), (False, "mid"): LeakTable("mid", False, THICK_DEPTH)}
    out = {"depth_m": THICK_DEPTH, "case": "mid_wall",
           "f1_normal_real_air_hz": float(laws.resonance_frequency(2e-3, THICK_DEPTH, 1, AIR, True)),
           "f1_note": "first resonance of a 2 mm gap of this depth at normal incidence, real air",
           "spline_error_dB": max(tt.interp_error_dB() for tt in t.values()), "doors": {}}
    for Rw, door in doors.items():
        d = {}
        for which in RATINGS:
            real, _ = rating_width(door, t, "mid_wall", which, lossy=True)
            ideal, _ = rating_width(door, t, "mid_wall", which, lossy=False)
            d[which] = {"width_real_m": real, "width_ideal_m": ideal,
                        "real_over_ideal": None if not (real and ideal) else real / ideal}
        out["doors"][f"Rw{Rw}"] = d
    r = out["doors"]["Rw40"]["Rw"]["real_over_ideal"]
    out["preset_flag"] = {"statement": f"real over ideal in R_w at least {THICK_FLAG_RATIO:g} for the R_w 40 door",
                          "threshold": THICK_FLAG_RATIO, "value": r, "verdict": bool(r is not None and r >= THICK_FLAG_RATIO),
                          "meaning": "true: a thicker door brings the gap resonance, and with it the boundary "
                                     "layers, into the R_w range"}
    return out


# ---------------------------------------------------------------- findings

def _mm(x):
    return f"{x * 1e3:.3g} mm"


def _pct(lo, hi):
    return f"{lo * 100:+.0f} % to {hi * 100:+.0f} %"


def findings(data):
    rw, s3, sens = data["rating_widths"], data["door_4kHz_band"], data["sensitivity"]
    out = {}
    for door in rw:
        c = rw[door]["cases"]
        out[f"rating_widths.{door}"] = (
            f"{door.replace('Rw', 'R_w ')} door (1 dB of R_w / STC): mid-wall {_mm(c['mid_wall']['Rw']['width_mean_m'])} / "
            f"{_mm(c['mid_wall']['STC']['width_mean_m'])}; floor {_mm(c['floor']['Rw']['width_mean_m'])} / "
            f"{_mm(c['floor']['STC']['width_mean_m'])}; wedge (mean) {_mm(c['wedge']['Rw']['width_mean_m'])} / "
            f"{_mm(c['wedge']['STC']['width_mean_m'])}; floor plus wedge (mean) "
            f"{_mm(c['floor_wedge']['Rw']['width_mean_m'])} / {_mm(c['floor_wedge']['STC']['width_mean_m'])}.")
    out["rule_0p1mm"] = data["rule_0p1mm"]["statement"]
    d = s3["doors"]["Rw40"]
    out["door_4kHz_band"] = (f"The R_w 40 door ({d['R_sealed_4kHz_dB']:.1f} dB at 4 kHz) loses 1 dB in its 4 kHz band "
                          f"at {_mm(d['width_1dB_real_air_m'])} in real air and at "
                          f"{d['width_1dB_ideal_air_m'] * 1e6:.2g} um in ideal air ({d['real_over_ideal']:.0f} times); "
                          f"0.1 mm costs it {d['loss_at_0p1mm_real_air_dB']:.2f} dB there.")
    r = sens["regimes"]
    i3m, i3p, i4m, i4p = (ERRORS_DB.index(e) for e in (-3.0, 3.0, -4.0, 4.0))
    f6 = r["friction_w6"]
    out["sensitivity.friction_w6"] = (f"Friction regime (leak as w^6): +-3 dB moves the width by "
                                      f"{_pct(f6['change_power_law'][i3p], f6['change_power_law'][i3m])}; the 50 dB, 4 kHz "
                                      f"width {_mm(f6['flat_50dB_4kHz']['width_m'])} moves by "
                                      f"{_pct(f6['flat_50dB_4kHz']['change'][i3p], f6['flat_50dB_4kHz']['change'][i3m])}.")
    h = r["headline_40dB_4kHz"]
    out["sensitivity.headline_40dB_4kHz"] = (
        f"The 40 dB, 4 kHz width {_mm(h['width_m'])} (local slope w^{h['local_slope']:.2f}) moves by "
        f"{_pct(h['change'][i3p], h['change'][i3m])} for +-3 dB and {_pct(h['change'][i4p], h['change'][i4m])} for +-4 dB; "
        f"the factor {h['real_over_ideal']:.0f} over ideal air stays between {h['real_over_ideal_with_error'][i4p]:.0f} "
        f"and {h['real_over_ideal_with_error'][i4m]:.0f}.")
    for key, cases in (("resonant_w3", ("flat_20dB_4kHz", "flat_30dB_4kHz")), ("plug_w2", ("flat_30dB_1kHz", "flat_40dB_1kHz"))):
        g = r[key]
        out[f"sensitivity.{key}"] = (f"{'Resonant regime (w^3)' if key == 'resonant_w3' else 'Plug regime below the resonance (w^2)'}, "
                                     f"+-3 dB (+-4 dB): "
                                     + "; ".join(f"{g[c]['leaf_R_dB']:g} dB at {g[c]['band_hz'] / 1e3:g} kHz "
                                                 f"({_mm(g[c]['width_m'])}, slope w^{g[c]['local_slope']:.2f}) "
                                                 f"{_pct(g[c]['change'][i3p], g[c]['change'][i3m])} "
                                                 f"({_pct(g[c]['change'][i4p], g[c]['change'][i4m])})" for c in cases)
                                     + f"; pure w^{g['power']} {_pct(g['change_power_law'][i3p], g['change_power_law'][i3m])}.")
    rt = sens["ratings"]
    out["sensitivity.ratings"] = "Rating widths, +-3 dB (+-4 dB): " + "; ".join(
        f"{door.replace('Rw', 'R_w ')} door {_pct(rt[door]['change_min'][i3p], rt[door]['change_max'][i3m])} "
        f"({_pct(rt[door]['change_min'][i4p], rt[door]['change_max'][i4m])})" for door in rw) + "."
    ab = sens["at_breach_json_gap_length"]
    if ab:
        h = ab["headline_40dB_4kHz"]
        out["sensitivity.at_breach_json_gap_length"] = (
            f"At the {ab['gap_length_m']:g} m gap of the band headline: 40 dB, 4 kHz width {_mm(h['width_m'])} "
            f"(slope w^{h['local_slope']:.2f}), {_pct(h['change'][i3p], h['change'][i3m])} for +-3 dB, "
            f"{_pct(h['change'][i4p], h['change'][i4m])} for +-4 dB, factor {h['real_over_ideal']:.0f} between "
            f"{h['real_over_ideal_with_error'][i4p]:.0f} and {h['real_over_ideal_with_error'][i4m]:.0f}; 50 dB, 4 kHz "
            f"{_mm(ab['flat_50dB_4kHz']['width_m'])}, {_pct(ab['flat_50dB_4kHz']['change'][i3p], ab['flat_50dB_4kHz']['change'][i3m])}.")
    ia = data["ideal_air_mid_wall"]
    out["ideal_air_mid_wall"] = "Mid-wall 1 dB widths, ideal air to real air: " + "; ".join(
        f"{door.replace('Rw', 'R_w ')} R_w {_mm(v['Rw']['width_ideal_m'])} to {_mm(v['Rw']['width_real_m'])}, "
        f"STC {_mm(v['STC']['width_ideal_m'])} to {_mm(v['STC']['width_real_m'])} ({v['STC']['real_over_ideal']:.0f} times)"
        for door, v in ia.items()) + "."
    fl = data["validation_direction"]["failed_stored_criteria"]
    over = [k for k, v in fl.items() if "over-predicts" in v["direction"]]
    under = [k for k, v in fl.items() if "under-predicts" in v["direction"]]
    out["validation_direction"] = (f"Of {len(fl)} failed stored criteria, the model transmits more than the reference in "
                                   f"{len(over)} ({', '.join(over)}) and less in {len(under)} ({', '.join(under)})")
    rest = [k for k in fl if k not in over and k not in under]
    if rest:
        out["validation_direction"] += "; " + ", ".join(f"{k}: {fl[k]['direction']}" for k in rest)
    out["validation_direction"] += "."
    am = data["validation_direction"]["against_measurements"]
    out["against_measurements"] = (
        f"Of {am['n_kept']} failed criteria against a measurement ({am['n_left_out']} left out: calculated graph or no "
        f"room term), the model leaks less in {am['n_less']}, more in {am['n_more']}, no clear bias in "
        f"{am['n_no_clear_bias']}; " + "; ".join(f"{r['criterion']} {r['range_dB'][0]:+.2f} to {r['range_dB'][1]:+.2f} dB "
                                                  f"({r['direction']})" for r in am["room_dependent"]) + ".")
    er = data["error_rerun"]
    out["error_rerun"] = "; ".join(
        f"{x['error_dB']:+.2f} dB: {x['n_hold']} of {x['n_cases']} hold (widest point {x['n_hold_widest_point']}), "
        f"all up to R_w {x['all_hold_up_to_Rw']}" for x in er["errors"]) + (
        f". Pre-set flag ({er['preset_flag']['statement']}): {er['preset_flag']['verdict']}.")
    td = data["thick_door"]
    out["thick_door"] = (f"{td['depth_m'] * 1e3:g} mm gap (f_1 {td['f1_normal_real_air_hz']:.0f} Hz), mid-wall, ideal to real "
                         "air: " + "; ".join(
                             f"{k.replace('Rw', 'R_w ')} R_w {_mm(v['Rw']['width_ideal_m'])} to {_mm(v['Rw']['width_real_m'])} "
                             f"({v['Rw']['real_over_ideal']:.1f} times), STC {_mm(v['STC']['width_ideal_m'])} to "
                             f"{_mm(v['STC']['width_real_m'])} ({v['STC']['real_over_ideal']:.1f} times)"
                             for k, v in td["doors"].items())
                         + f". Pre-set flag ({td['preset_flag']['statement']}): {td['preset_flag']['verdict']}.")
    return out


# ---------------------------------------------------------------- run

def run():
    t0 = time.perf_counter()
    tables = make_tables()
    interp = {f"{'real' if k[0] else 'ideal'}_{k[1]}": t.interp_error_dB() for k, t in tables.items()}
    t = tables[(True, "mid")]
    wedge_quad = float(np.max(np.abs(10 * np.log10(t.wedge(0.2e-3, 2 * N_WEDGE) / t.wedge(0.2e-3)))))
    print(f"  tables done ({time.perf_counter() - t0:.0f} s); spline error {max(interp.values()):.2e} dB")
    doors = {Rw: RatedDoor(Rw) for Rw in DOOR_RW}
    rw, monotonic = rating_widths(tables, doors)
    data = {"rating_widths": rw, "rule_0p1mm": rule_statement(rw),
            "ideal_air_mid_wall": ideal_air_mid_wall(tables, doors, rw)}
    print(f"  ratings done ({time.perf_counter() - t0:.0f} s)")
    data["door_4kHz_band"] = door_4kHz_band(doors)
    data["sensitivity"] = sensitivity(rw)
    print(f"  sensitivity done ({time.perf_counter() - t0:.0f} s)")
    data["validation_direction"] = validation_direction()
    data["error_rerun"] = error_rerun(tables, doors, error_list(data["validation_direction"]))
    print(f"  error rerun done ({time.perf_counter() - t0:.0f} s)")
    data["thick_door"] = thick_door(doors)
    print(f"  thick door done ({time.perf_counter() - t0:.0f} s)")
    data["numerics"] = {"spline_error_dB": interp, "wedge_quadrature_change_dB": wedge_quad,
                        "ratings_monotonic_on_search_grid": monotonic}
    data["findings"] = findings(data)
    inputs = {"depth_m": DEPTH, "leaf_m": [LEAF_W, LEAF_H], "area_m2": AREA, "perimeter_m": PERIMETER,
              "floor_length_m": FLOOR_LENGTH, "door_Rw": DOOR_RW, "cases": {k: {"floor": f, "wedge": w} for k, (f, w) in CASES.items()},
              "delta_rating_dB": DR, "rule_width_m": RULE_WIDTH, "errors_dB": ERRORS_DB,
              "round_error_dB": ROUND_ERROR_DB, "thick_depth_m": THICK_DEPTH, "thick_flag_ratio": THICK_FLAG_RATIO, "rating_bands_hz": RATING_BANDS,
              "points_per_band": N_BAND, "table_widths_m": {"real_air": [TABLE[True][0], TABLE[True][-1], TABLE[True].size],
                                                            "ideal_air": [TABLE[False][0], TABLE[False][-1], TABLE[False].size]},
              "wedge_gauss_points": N_WEDGE, "level": "tl", "max_angle_deg": 90.0,
              "leaf_model": "MassLawLeaf (field-incidence mass law, no coincidence dip), the lightest leaf with this R_w",
              "ratings": "rw_continuous and stc_continuous (studies.ajar_door), sealed door as reference",
              "floor_mount": "mirror rule (mount 'edge')", "wedge_model": "local theory, each edge from 0 to 2 w_mean"}
    path = write_result(NAME, data, inputs, AIR)
    for k, line in data["findings"].items():
        print(f"  [{k}] {line}")
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


if __name__ == "__main__":
    run()
