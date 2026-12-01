"""D7: the door that is not fully shut (claim C6e).

When the leaf does not close against the stop, the gap is L-shaped: the
clearance (width c = 2 mm) runs through the leaf thickness (d = 40 mm) along the
leaf edge, then turns into the narrow opening x between the leaf face and the
stop face (12 mm long). Claim C6e: the clearance acts as a quarter-wave
resonator that is closed at the narrow part, with its resonance near
c0 / (4 d), about 2.1 kHz, half the frequency of a straight gap.
Falsified if the two-dimensional finite element model (level 3) shows no peak
within 15 % of c0 / (4 d) for x <= c / 5.

Models
  level 1  the L-gap straightened into a stepped slit (clearance, then the
           opening), with the exact junction end corrections of level 2
           (`modematch.junctions`). Exit "flat": the opening radiates into a
           half-space (the leaf face with a small stop). Exit "corner": it
           radiates into a quarter-space (the leaf face and the side of the
           stop), the geometry of the level-3 layout.
  level 2  the same straightened gap by mode matching (normal incidence only).
  level 3  the true L-shaped gap (`fem.geometry.l_gap_layout`), normal
           incidence (see STUDY_LEVEL3 below).

Door (as study D4): leaf 0.9 m x 2.1 m, mass-law leaves with R_w = 20, 30,
40 and 50 dB (`leaf_for_Rw`, the same leaves as study door_rule). The stop runs along the sides and the top
(5.1 m), and the bottom is sealed. Variants: the bottom open with the 5 mm
floor gap of the reference door, and a leaf that turns about its hinges (x at
the latch side, a wedge from 0 to x along the top, the hinge side closed).

F10 also has the 2 mm stop opening, the reference of test T10 (study
shut_louder). F10 stores every L-gap with both exits. F11 and the error rerun
use the corner exit, because level 3 of the true L-shape lies closest to it;
the flat exit is stored as a sensitivity (`F11_flat_exit`,
`error_rerun_flat_exit`). The error rerun repeats the 1 dB widths with every
gap leaking e dB more, for the errors of results/door_rule.json.

Control (`straight_control`): straight gaps along the same 5.1 m, 40 mm deep
(the leaf) and 12 mm deep (the stop land, flat and corner exit). Their 1 dB
widths split the ratio of the straight-gap width to the ajar width into three
factors: the shorter land, the corner exit, and the quarter-wave boost of the
2 mm clearance.

Level 3 is slow. STUDY_LEVEL3=keep (the default) reuses the stored level-3 block
of results/ajar_door.json when its geometry is the same; STUDY_LEVEL3=1 runs it
again; STUDY_LEVEL3=0 leaves it out.

Writes results/ajar_door.json (figures F10 and F11).
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache

import numpy as np
from scipy import optimize

from gap_acoustics import Air, Segment, SlitGap, bands, leaf_for_Rw, leak_area, levels, network, radiation, rating_Rw, rating_STC
from gap_acoustics.partition import RW_REFERENCE, STC_CONTOUR
from gap_acoustics import modematch as mm
from gap_acoustics.incidence import integrate_batch
from studies import RESULTS, write_result

NAME = "ajar_door"
AIR = Air()
CLEARANCE = 2e-3
LEAF = 0.04
STOP = 12e-3
F_QW = AIR.c0 / (4.0 * LEAF)                 # c0 / (4 d), claim C6e
WINDOW = 0.15
X_TEST = (0.05e-3, 0.1e-3, 0.2e-3, 0.3e-3, 0.4e-3)  # x <= c / 5
X_F10 = (0.05e-3, 0.1e-3, 0.3e-3, 1e-3, 2e-3, 3e-3)
X_GRID = np.geomspace(0.01e-3, 5e-3, 43)
F_FINE = np.geomspace(200.0, 10000.0, 241)
BANDS = bands.nominal(100.0, 10000.0)
RATING_BANDS = bands.nominal(100.0, 4000.0)
N_BAND = 25
LEAF_W, LEAF_H = 0.9, 2.1
AREA = LEAF_W * LEAF_H
STOP_LENGTH = 2 * LEAF_H + LEAF_W            # sides and top
FLOOR_GAP = (5e-3, LEAF_W)                   # reference door: 5 mm at the floor
LEAF_CLASSES = (20, 30, 40, 50)
ERROR_CLASSES = (30, 40, 50)                 # R_w of the doors in the error rerun and the corner-exit check
ERROR_VARIANTS = ("sealed_bottom", "hinged")
RULE_X = 0.1e-3                              # the 0.1 mm rule of study door_rule
BREACH_DB = (1, 5)
LEVEL3 = os.environ.get("STUDY_LEVEL3", "keep").strip().lower()   # "keep", "1" or "0"


# ---------------------------------------------------------------- the gap

@lru_cache(maxsize=512)
def l_gap(x: float, exact_junction: bool = True) -> SlitGap:
    """Clearance (c x d) then opening (x x stop), straightened, from side 1 to side 2."""
    g = SlitGap((Segment(CLEARANCE, LEAF), Segment(x, STOP)))
    if exact_junction:
        g = SlitGap(g.segments, junctions=mm.junctions(g))
    return g


def straight_gap() -> SlitGap:
    return SlitGap.straight(CLEARANCE, LEAF)


@lru_cache(maxsize=512)
def straight_leaf(x: float) -> SlitGap:
    """Control: a straight gap of width x through the leaf (40 mm deep)."""
    return SlitGap.straight(x, LEAF)


@lru_cache(maxsize=512)
def straight_land(x: float) -> SlitGap:
    """Control: a straight gap of width x through the stop land only (12 mm deep)."""
    return SlitGap.straight(x, STOP)


def _mouths(gap, f, s, exit_):
    z1 = radiation.slit_impedance(gap.segments[0].width, f, s, AIR, "mid")
    z2 = radiation.slit_impedance(gap.segments[-1].width, f, s, AIR, "edge" if exit_ == "corner" else "mid")
    return z1, z2


def _y21(gap, f, s, lossy, exit_):
    f = np.asarray(f, float)
    s = np.asarray(s, float)
    T = network.gap_matrix(gap, f, AIR.k(f) * s, AIR, lossy)
    z1, z2 = _mouths(gap, f, s, exit_)
    A, B, C, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1]
    return 1.0 / (A * z2 + B + z1 * (C * z2 + D)), z1, z2


def sigma_normal(gap, f, lossy=True, exit_="flat"):
    """Cross-section per metre at normal incidence from side 1 (m): 4 rho0 c Re(z2) |Y21|^2."""
    y, _, z2 = _y21(gap, f, 0.0, lossy, exit_)
    return 4.0 * AIR.Z0 * np.real(z2) * np.abs(y) ** 2


def leak_per_metre(gap, f, lossy=True, exit_="flat", method="auto"):
    """Diffuse leak area per metre (m^2/m).

    Exit "flat" uses `leak_area` (angle integral) unless method="channel". Exit
    "corner" and method="channel" use the channel form (4 / k) integral_0^1 4 R1 R2 |Y21|^2 ds.
    """
    if exit_ == "flat" and method != "channel":
        return np.asarray(leak_area(gap, f, AIR, lossy), float)
    fl = np.atleast_1d(np.asarray(f, float))

    def T(i, s):
        y, z1, z2 = _y21(gap, fl[i], s, lossy, exit_)
        return 4.0 * np.real(z1) * np.real(z2) * np.abs(y) ** 2

    s_bp = np.concatenate([np.linspace(0.0, 0.9, 37), 1.0 - np.geomspace(1e-12, 0.1, 16)])
    val = integrate_batch(T, [s_bp] * fl.size, 1e-5)
    out = 4.0 / AIR.k(fl) * val
    return out.reshape(np.shape(f)) if np.ndim(f) else float(out[0])


def first_peak(fun, lo=800.0, hi=3500.0):
    """Frequency and value of the largest maximum of fun(f) in [lo, hi]."""
    grid = np.geomspace(lo, hi, 161)
    v = np.asarray(fun(grid), float)
    i = int(np.argmax(v))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(lambda f: -float(np.asarray(fun(np.array([f])), float)[0]),
                                   bounds=(a, b), method="bounded", options={"xatol": 0.5})
    return float(res.x), float(-res.fun), bool(0 < i < len(grid) - 1)


# ---------------------------------------------------------------- F10

def figure_F10():
    pts = bands.band_points(BANDS, N_BAND)
    out = {"f_Hz": F_FINE, "bands_Hz": BANDS, "x_m": X_F10, "series": {}}

    def entry(gap, label, open_w, corner=True):
        A_fine = leak_per_metre(gap, F_FINE)
        A_band = leak_per_metre(gap, pts.ravel()).reshape(pts.shape).mean(axis=1)
        e = {"label": label, "open_width_m": open_w,
             "leak_per_m_fine": A_fine, "R_slit_fine": -10 * np.log10(A_fine / open_w),
             "R_ref_clearance_fine": -10 * np.log10(A_fine / CLEARANCE),
             "leak_per_m_band": A_band, "R_slit_band": -10 * np.log10(A_band / open_w),
             "R_ref_clearance_band": -10 * np.log10(A_band / CLEARANCE),
             "sigma_normal_fine": sigma_normal(gap, F_FINE)}
        if corner:
            A_fine_c = leak_per_metre(gap, F_FINE, exit_="corner")
            A_band_c = leak_per_metre(gap, pts.ravel(), exit_="corner").reshape(pts.shape).mean(axis=1)
            e.update({"leak_per_m_fine_corner_exit": A_fine_c,
                      "R_ref_clearance_fine_corner_exit": -10 * np.log10(A_fine_c / CLEARANCE),
                      "leak_per_m_band_corner_exit": A_band_c,
                      "R_ref_clearance_band_corner_exit": -10 * np.log10(A_band_c / CLEARANCE)})
        return e

    # The straight gap has no stop, so it has no corner exit.
    s = out["series"]["straight"] = entry(straight_gap(), "straight gap 2 mm x 40 mm (no stop)", CLEARANCE, False)
    for x in X_F10:
        g = l_gap(x)
        e = entry(g, f"L-gap, opening {x * 1e3:g} mm", g.width)
        # how much less the L-gap leaks than the straight gap, per band (dB, positive = less)
        e["cut_vs_straight_band"] = e["R_ref_clearance_band"] - s["R_ref_clearance_band"]
        e["cut_vs_straight_band_corner_exit"] = e["R_ref_clearance_band_corner_exit"] - s["R_ref_clearance_band"]
        out["series"][f"x_{x * 1e3:g}mm"] = {"x_m": x, **e}
    out["reference"] = "R_ref_clearance_*: -10 log10(leak per metre / 2 mm clearance), one reference for every curve"
    return out


# ---------------------------------------------------------------- C6e

def check_C6e_level12():
    rows = []
    f1_straight = first_peak(lambda f: sigma_normal(straight_gap(), f), 2000.0, 6000.0)[0]
    for x in X_TEST:
        g = l_gap(x)
        r = {"x_m": x}
        for key, fun in (
            ("level1_normal_flat", lambda f, g=g: sigma_normal(g, f)),
            ("level1_normal_corner", lambda f, g=g: sigma_normal(g, f, exit_="corner")),
            ("level1_diffuse_flat", lambda f, g=g: leak_per_metre(g, f)),
            ("level1_normal_no_junction", lambda f, x=x: sigma_normal(l_gap(x, False), f)),
            ("level2_normal_flat", lambda f, g=g: np.array([levels.sigma(g, fi, 0.0, AIR, True, "mm") for fi in f])),
        ):
            lo, hi = (1200.0, 3000.0) if key.startswith("level2") else (800.0, 3500.0)
            fp, v, interior = first_peak(fun, lo, hi)
            r[key] = {"f_peak_Hz": fp, "peak": v, "interior": interior,
                      "rel_to_c0_over_4d": fp / F_QW - 1.0, "within_15pct": bool(abs(fp / F_QW - 1.0) <= WINDOW)}
        rows.append(r)
    return {"c0_over_4d_Hz": F_QW, "window": WINDOW, "straight_gap_f1_normal_Hz": f1_straight, "rows": rows}


def stored_level3():
    """The level-3 block of the stored result, if its geometry equals this study's; else None."""
    try:
        with open(RESULTS / f"{NAME}.json") as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        return None
    inp, l3 = doc.get("inputs", {}), doc.get("data", {}).get("level3", {})
    same = all(inp.get(k) == v for k, v in (("clearance_m", CLEARANCE), ("leaf_thickness_m", LEAF), ("stop_m", STOP)))
    if not (same and l3.get("run")):
        return None
    note = str(inp.get("level3", ""))
    return {**l3, "kept_from": note[len("kept from "):] if note.startswith("kept from ") else doc.get("created_utc")}


def level3_points():
    """Level 3: normal-incidence sigma of the true L-gap near the quarter-wave peak."""
    if LEVEL3 in ("", "0"):
        return {"run": False, "reason": "STUDY_LEVEL3=0"}
    if LEVEL3 == "keep":
        kept = stored_level3()
        if kept is not None:
            print(f"  level 3 kept from the result of {kept['kept_from']}")
            return kept
    try:
        from gap_acoustics.fem import geometry, slns
    except Exception as exc:
        return {"run": False, "reason": f"level 3 not available: {exc!r}"}
    out = {"run": True, "rows": []}
    for x in (0.1e-3, 0.2e-3, 0.4e-3):
        lay = geometry.l_gap_layout(CLEARANCE, LEAF, x, STOP)
        freqs = np.linspace(0.8 * F_QW, 1.2 * F_QW, 9)
        t0 = time.perf_counter()
        sig = np.array([slns.solve(lay, f, 0.0, AIR, True).sigma for f in freqs])
        i = int(np.argmax(sig))
        # parabola through the three points around the maximum, in log sigma
        if 0 < i < len(freqs) - 1:
            c = np.polyfit(freqs[i - 1:i + 2], np.log(sig[i - 1:i + 2]), 2)
            fp = float(-c[1] / (2 * c[0]))
        else:
            fp = float(freqs[i])
        l1 = sigma_normal(l_gap(x), freqs, exit_="corner")
        out["rows"].append({"x_m": x, "f_Hz": freqs, "sigma_level3": sig, "sigma_level1_corner": l1,
                            "f_peak_level3_Hz": fp, "interior": bool(0 < i < len(freqs) - 1),
                            "within_15pct": bool(abs(fp / F_QW - 1.0) <= WINDOW),
                            "seconds": time.perf_counter() - t0})
        print(f"  level 3, x = {x * 1e3:g} mm: peak {fp:.0f} Hz ({time.perf_counter() - t0:.0f} s)")
    return out


# ---------------------------------------------------------------- F11: the door

def _leaves():
    return {Rw: leaf_for_Rw(Rw, air=AIR) for Rw in LEAF_CLASSES}


def _band_R(tau_pts):
    return -10.0 * np.log10(np.asarray(tau_pts).mean(axis=1))


class DoorModel:
    """Band R and ratings of the reference door with a gap of opening x along the stop.

    gap(x) gives the gap: the L-gap (default) or a straight control gap. The leak area
    per metre is tabulated on a grid of x and interpolated in log x
    (`interp_error_dB` records the largest error against direct evaluations).
    """

    X_TABLE = np.geomspace(1e-6, 5e-3, 64)

    def __init__(self, exit_="flat", gap=l_gap):
        self.exit = exit_
        self.gap = gap
        self.pts = bands.band_points(RATING_BANDS, N_BAND)
        self.f = self.pts.ravel()
        self.leaves = _leaves()
        self.tau_leaf = {Rw: leaf.tau(self.f, AIR) for Rw, leaf in self.leaves.items()}
        self.floor = FLOOR_GAP[1] * np.asarray(leak_area(SlitGap.straight(FLOOR_GAP[0], LEAF, mount="edge"),
                                                         self.f, AIR), float)
        tab = np.array([leak_per_metre(gap(float(x)), self.f, exit_=exit_) for x in self.X_TABLE])
        self.log_table = np.log(np.maximum(tab, 1e-300))
        checks = [0.033e-3, 0.27e-3, 1.7e-3]
        self.interp_error_dB = max(
            float(np.max(np.abs(10 * np.log10(self.leak(x) / leak_per_metre(gap(x), self.f, exit_=exit_)))))
            for x in checks)

    def leak(self, x):
        """Leak area per metre of the gap at the band points (this model's exit), interpolated in log x."""
        lx = np.log(self.X_TABLE)
        t = np.log(max(float(x), self.X_TABLE[0]))
        j = int(np.clip(np.searchsorted(lx, t) - 1, 0, len(lx) - 2))
        a = (t - lx[j]) / (lx[j + 1] - lx[j])
        return np.exp((1 - a) * self.log_table[j] + a * self.log_table[j + 1])

    def hinged_leak(self, x, n=24):
        """Total leak area (m^2) of a leaf turned about its hinges: x at the latch, a wedge along the top."""
        u, g = np.polynomial.legendre.leggauss(n)
        u = 0.5 * (u + 1.0)
        g = 0.5 * g
        top = sum(gi * self.leak(x * ui) for ui, gi in zip(u, g)) * LEAF_W
        return LEAF_H * self.leak(x) + top

    def ratings(self, Rw, total_leak, gain=1.0):
        """Band R and the ratings: integer (standards) and unrounded (for the breach points).

        gain: every gap leaks this factor more (the error rerun)."""
        tau = self.tau_leaf[Rw] + gain * total_leak / AREA
        R = _band_R(tau.reshape(self.pts.shape))
        return {"Rw": rating_Rw(R, RATING_BANDS), "STC": rating_STC(R, RATING_BANDS),
                "Rw_cont": rw_continuous(R[:16]), "STC_cont": stc_continuous(R[1:]), "R": R}

    def variant_leak(self, variant, x):
        if variant == "sealed_bottom":
            return STOP_LENGTH * self.leak(x)
        if variant == "open_bottom":
            return STOP_LENGTH * self.leak(x) + self.floor
        if variant == "hinged":
            return self.hinged_leak(x)
        raise ValueError(variant)

    def baseline(self, variant, Rw, gain=1.0):
        extra = self.floor if variant == "open_bottom" else 0.0
        return self.ratings(Rw, np.zeros_like(self.f) + extra, gain)


def rw_continuous(R16):
    """Unrounded R_w: 52 + s, where s is the real shift of the ISO 717-1 reference curve at which the
    sum of unfavourable deviations is 32 dB (bands 100 to 3150 Hz)."""
    R16 = np.asarray(R16, float)
    g = lambda sh: np.clip(RW_REFERENCE + sh - R16, 0.0, None).sum() - 32.0  # noqa: E731
    lo = float(np.min(R16 - RW_REFERENCE))
    return 52.0 + optimize.brentq(g, lo, lo + 40.0, xtol=1e-9)


def stc_continuous(R16):
    """Unrounded STC: the highest real contour shift with a deficiency sum of at most 32 dB and no
    deficiency above 8 dB (bands 125 to 4000 Hz)."""
    R16 = np.asarray(R16, float)
    g = lambda c: np.clip(STC_CONTOUR + c - R16, 0.0, None).sum() - 32.0  # noqa: E731
    lo = float(np.min(R16 - STC_CONTOUR))
    return min(optimize.brentq(g, lo, lo + 40.0, xtol=1e-9), lo + 8.0)


# The leaves of `leaf_for_Rw` are the lightest that reach their class, so the integer R_w falls by
# 1 dB with any gap at all. The breach points therefore use the unrounded ratings.
def breach_point(model, variant, Rw, which, drop, gain=1.0):
    """Smallest x (m) at which the unrounded rating falls by `drop` dB from the value at x = 0."""
    key = f"{which}_cont"
    base = model.baseline(variant, Rw, gain)[key]

    def fallen(x):
        return model.ratings(Rw, model.variant_leak(variant, x), gain)[key] <= base - drop

    flags = [fallen(x) for x in X_GRID]
    if not any(flags):
        return None
    j = flags.index(True)
    if j == 0:
        return float(X_GRID[0])
    lo, hi = np.log(X_GRID[j - 1]), np.log(X_GRID[j])
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if fallen(np.exp(mid)) else (mid, hi)
    return float(np.exp(hi))


def figure_F11(model):
    out = {"exit": model.exit, "x_m": X_GRID, "leaf_area_m2": AREA, "stop_length_m": STOP_LENGTH,
           "table_interp_error_dB": model.interp_error_dB,
           "leaf_model": "MassLawLeaf (mass law, no coincidence dip), the lightest leaf with this R_w",
           "breach_definition": "smallest x at which the unrounded R_w (or STC) is 1 dB (5 dB) below its value at x = 0",
           "variants": {}}
    for variant in ("sealed_bottom", "open_bottom", "hinged"):
        v = {}
        for Rw in LEAF_CLASSES:
            b0 = model.baseline(variant, Rw)
            rw0, stc0, R0 = b0["Rw"], b0["STC"], b0["R"]
            rw, stc, rwc, stcc = [], [], [], []
            for x in X_GRID:
                r = model.ratings(Rw, model.variant_leak(variant, x))
                rw.append(r["Rw"])
                stc.append(r["STC"])
                rwc.append(r["Rw_cont"])
                stcc.append(r["STC_cont"])
            br = {f"{which}_{d}dB_m": breach_point(model, variant, Rw, which, d)
                  for which in ("Rw", "STC") for d in BREACH_DB}
            curves = {}
            if variant == "sealed_bottom":
                for x in (0.1e-3, 0.3e-3, 1e-3, 3e-3):
                    curves[f"{x * 1e3:g}mm"] = model.ratings(Rw, model.variant_leak(variant, x))["R"]
            v[str(Rw)] = {"Rw_x0": rw0, "STC_x0": stc0, "Rw_cont_x0": b0["Rw_cont"], "STC_cont_x0": b0["STC_cont"],
                          "R_x0_band": R0, "Rw": rw, "STC": stc, "Rw_cont": rwc, "STC_cont": stcc,
                          "breach": br, "R_band_examples": curves}
        out["variants"][variant] = v
        print(f"  F11 ({model.exit} exit) {variant} done")
    out["rating_bands_Hz"] = RATING_BANDS
    return out


def exit_sensitivity(corner, flat):
    """Corner-exit breach widths over flat-exit breach widths, for every variant, class and drop."""
    out = {"definition": "breach width with the corner exit (F11) over the width with the flat exit (F11_flat_exit)",
           "variants": {}}
    for variant, vc in corner["variants"].items():
        out["variants"][variant] = {}
        for Rw, c in vc.items():
            f = flat["variants"][variant][Rw]["breach"]
            out["variants"][variant][Rw] = {k: (c["breach"][k] / f[k] if c["breach"][k] and f[k] else None)
                                            for k in c["breach"]}
    return out


CONTROL_GAPS = (("leaf_40mm_flat", "straight gap through the 40 mm leaf, mid-wall mouths", "flat", straight_leaf),
                ("land_12mm_flat", "straight gap through the 12 mm stop land, mid-wall mouths", "flat", straight_land),
                ("land_12mm_corner", "straight gap through the 12 mm stop land, corner exit", "corner", straight_land))


def straight_control(f11):
    """1 dB widths of straight control gaps along the same stop length, and the three cause factors.

    factor land:   leaf_40mm_flat / land_12mm_flat     (the narrow part is only the 12 mm land)
    factor corner: land_12mm_flat / land_12mm_corner   (the opening radiates into a corner)
    factor qw:     land_12mm_corner / ajar (F11)       (the 2 mm clearance in front resonates)
    Their product is the straight 40 mm width over the ajar width."""
    out = {"variant": "sealed_bottom", "stop_length_m": STOP_LENGTH, "rule_x_m": RULE_X,
           "definition": "smallest gap width that lowers the unrounded rating by 1 dB, gap along the sides and top",
           "gaps": {}, "factors": {}}
    models = {}
    for name, label, exit_, gap in CONTROL_GAPS:
        m = models[name] = DoorModel(exit_, gap)
        out["gaps"][name] = {"label": label, "exit": exit_, "table_interp_error_dB": m.interp_error_dB,
                             **{str(Rw): {f"{which}_1dB_m": breach_point(m, "sealed_bottom", Rw, which, 1)
                                          for which in ("Rw", "STC")} for Rw in ERROR_CLASSES}}
    G = out["gaps"]
    for Rw in map(str, ERROR_CLASSES):
        out["factors"][Rw] = {}
        for which in ("Rw", "STC"):
            k = f"{which}_1dB_m"
            w40, w12f, w12c = G["leaf_40mm_flat"][Rw][k], G["land_12mm_flat"][Rw][k], G["land_12mm_corner"][Rw][k]
            wa = f11["variants"]["sealed_bottom"][Rw]["breach"][k]
            out["factors"][Rw][which] = {"land": w40 / w12f, "corner": w12f / w12c, "qw": w12c / wa, "total": w40 / wa}
    # the quarter-wave boost per band: ajar L-gap against the bare 12 mm land, both with the corner exit, at x = 0.1 mm
    pts = bands.band_points(RATING_BANDS, N_BAND)
    la = leak_per_metre(l_gap(RULE_X), pts.ravel(), exit_="corner").reshape(pts.shape).mean(axis=1)
    lb = leak_per_metre(straight_land(RULE_X), pts.ravel(), exit_="corner").reshape(pts.shape).mean(axis=1)
    out["qw_boost_at_rule_x"] = {"bands_Hz": RATING_BANDS, "dB": 10 * np.log10(la / lb),
                                 "definition": "band leak of the L-gap over the bare 12 mm land, corner exit, x = 0.1 mm"}
    print("  straight control done")
    return out


def stored_errors():
    """(name, e in dB) of the error rerun of results/door_rule.json, or None if that part is missing."""
    try:
        with open(RESULTS / "door_rule.json") as fh:
            er = json.load(fh)["data"]["error_rerun"]
    except (FileNotFoundError, KeyError):
        return None
    return [(x["name"], x["error_dB"]) for x in er["errors"] if x["name"] != "none"]


def error_rerun(errors, model):
    """1 dB widths and the loss at a 0.1 mm stop opening with every gap leaking e dB more."""
    if errors is None:
        return {"run": False, "reason": "results/door_rule.json has no error_rerun part; run door_rule first"}
    out = {"run": True, "exit": model.exit, "source": "results/door_rule.json data.error_rerun.errors", "rule_x_m": RULE_X,
           "definition": "every gap leaks e dB more; widths are the smallest stop openings that lower the unrounded "
                         "rating by 1 dB from its value at x = 0 (with the same error)", "errors": []}
    for name, e in [("none", 0.0)] + list(errors):
        g = 10.0 ** (e / 10.0)
        rows = []
        for variant in ERROR_VARIANTS:
            for Rw in ERROR_CLASSES:
                base = model.baseline(variant, Rw, g)
                at = model.ratings(Rw, model.variant_leak(variant, RULE_X), g)
                for which in ("Rw", "STC"):
                    loss = base[f"{which}_cont"] - at[f"{which}_cont"]
                    rows.append({"variant": variant, "door": f"Rw{Rw}", "rating": which,
                                 "width_1dB_m": breach_point(model, variant, Rw, which, 1, g),
                                 "loss_at_0p1mm_dB": loss, "holds_at_0p1mm": bool(loss <= 1.0)})
        out["errors"].append({"name": name, "error_dB": e, "n_cases": len(rows),
                              "n_hold_at_0p1mm": sum(r["holds_at_0p1mm"] for r in rows), "cases": rows})
        print(f"  ajar error {e:+.2f} dB ({model.exit} exit): {out['errors'][-1]['n_hold_at_0p1mm']} of {len(rows)} hold at 0.1 mm")
    return out


# ---------------------------------------------------------------- findings

def level3_vs_level1(l3):
    """Peak of the stored level-3 points against the level-1 peaks of both exits (dB, normal incidence).

    Level 3 is the largest of its stored points, so the true level-3 peak can only be higher."""
    if not l3.get("run"):
        return {"run": False}
    rows = []
    for row in l3["rows"]:
        g = l_gap(row["x_m"])
        p3 = float(np.max(row["sigma_level3"]))
        pc = first_peak(lambda f: sigma_normal(g, f, exit_="corner"))[1]
        pf = first_peak(lambda f: sigma_normal(g, f))[1]
        rows.append({"x_m": row["x_m"], "peak_level3": p3, "peak_level1_corner": pc, "peak_level1_flat": pf,
                     "l3_over_corner_dB": 10 * np.log10(p3 / pc), "l3_over_flat_dB": 10 * np.log10(p3 / pf)})
    return {"run": True, "rows": rows}


def findings(f10, c6e, f11, l3):
    out = []
    r = c6e["rows"][2]
    out.append(f"With x = {r['x_m'] * 1e3:g} mm the first transmission peak (level 1, normal incidence) is at "
               f"{r['level1_normal_flat']['f_peak_Hz']:.0f} Hz; c0/(4d) = {c6e['c0_over_4d_Hz']:.0f} Hz; "
               f"the straight 2 mm gap peaks at {c6e['straight_gap_f1_normal_Hz']:.0f} Hz.")
    if l3.get("run"):
        ok = all(row["within_15pct"] for row in l3["rows"])
        out.append(f"Level 3 (true L-shape): peaks at "
                   + ", ".join(f"{row['f_peak_level3_Hz']:.0f} Hz (x = {row['x_m'] * 1e3:g} mm)" for row in l3["rows"])
                   + f"; claim C6e {'passes' if ok else 'FAILS'}.")
    v = f11["variants"]["sealed_bottom"]
    for Rw in LEAF_CLASSES:
        b = v[str(Rw)]["breach"]
        fmt = lambda m: "not reached" if m is None else f"{m * 1e3:.3g} mm"
        out.append(f"R_w {Rw} dB door ({f11['exit']} exit): R_w drops by 1 dB at x = {fmt(b['Rw_1dB_m'])} and by 5 dB at "
                   f"x = {fmt(b['Rw_5dB_m'])}; STC by 1 dB at {fmt(b['STC_1dB_m'])}, by 5 dB at {fmt(b['STC_5dB_m'])}.")
    return out


def run():
    t0 = time.perf_counter()
    f10 = figure_F10()
    print(f"  F10 done ({time.perf_counter() - t0:.0f} s)")
    c6e = check_C6e_level12()
    print(f"  C6e levels 1, 2 done ({time.perf_counter() - t0:.0f} s)")
    corner, flat = DoorModel("corner"), DoorModel("flat")
    f11 = figure_F11(corner)
    f11_flat = figure_F11(flat)
    print(f"  F11 done ({time.perf_counter() - t0:.0f} s)")
    control = straight_control(f11)
    errors = stored_errors()
    errs = error_rerun(errors, corner)
    errs_flat = error_rerun(errors, flat)
    print(f"  control and error reruns done ({time.perf_counter() - t0:.0f} s)")
    l3 = level3_points()
    kept_from = l3.pop("kept_from", None)       # recorded in the inputs; the stored block stays as it was
    if l3.get("run"):
        status = all(row["within_15pct"] for row in l3["rows"])
    else:
        status = None
    data = {"F10": f10, "C6e": c6e, "F11": f11, "F11_flat_exit": f11_flat,
            "exit_sensitivity": exit_sensitivity(f11, f11_flat), "straight_control": control,
            "error_rerun": errs, "error_rerun_flat_exit": errs_flat, "level3": l3,
            "level3_vs_level1": level3_vs_level1(l3),
            "falsification": {"C6e": status,
                              "C6e_note": "the criterion needs level 3; levels 1 and 2 are supporting evidence"
                              if status is None else "level 3 evaluated"}}
    data["findings"] = findings(f10, c6e, f11, l3)
    inputs = {"clearance_m": CLEARANCE, "leaf_thickness_m": LEAF, "stop_m": STOP, "x_test_m": X_TEST,
              "x_f10_m": X_F10, "x_grid_m": X_GRID, "f_fine_Hz": F_FINE, "points_per_band": N_BAND,
              "leaf_m": [LEAF_W, LEAF_H], "stop_length_m": STOP_LENGTH, "floor_gap": FLOOR_GAP,
              "leaf_classes_Rw": LEAF_CLASSES, "breach_dB": BREACH_DB,
              "level3": f"kept from {kept_from}" if kept_from else LEVEL3,
              "headline_exit": "corner",
              "error_classes_Rw": ERROR_CLASSES, "error_variants": ERROR_VARIANTS, "rule_x_m": RULE_X,
              "errors_dB": None if errs.get("run") is False else [x["error_dB"] for x in errs["errors"]]}
    path = write_result(NAME, data, inputs, AIR)
    for line in data["findings"]:
        print("  " + line)
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


if __name__ == "__main__":
    run()
