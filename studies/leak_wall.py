"""C13 and C13f: the leak wall, the friction law and the sixth-root breach law.

A straight slit in real air, level 1 (angle integral). The door is the
reference door of study `breach` (leaf 0.9 m x 2.1 m, a gap along the whole
6.0 m perimeter, a leaf with the same R in every band), and the breach widths
come from its search `breach.exact_breach`.

C13a  The exponent map p(w, f) = d ln A_leak / d ln w. p = 2 in the mass
      regime. Below about two boundary layers p rises steeply: the leak meets a wall.
C13b  The friction law. In the friction regime the gap is a pure resistance
      r = 12 mu d / w^3 per metre, and A_leak = omega c0 w^6 / (36 nu^2 d^2)
      per metre (test T12).
C13c, C13d  1 dB breach widths in third-octave bands for leaves of 20 to
      70 dB, depths 12, 24, 40 and 80 mm, and three mountings: all 6.0 m
      mid-wall, 0.9 m at the floor (the bottom edge) and 5.1 m mid-wall,
      and all 6.0 m at the floor (test T13, and the depth exponent).
      Also the loss in each band at w = 0.10 mm (50 dB leaf) and 0.07 mm (60 dB leaf).
C13f  The sixth-root breach law, from C13b:
          w = [36 eps tau_leaf (S/L) d^2 nu^2 / (c0 omega)]^(1/6),
      against the exact width, bands 250 Hz to 4 kHz (test T21). It needs
      the friction regime: w_att < w < 2.25 delta_v.

Writes results/leak_wall.json (figure F21).
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from gap_acoustics import Air, SlitGap, bands, laws, leak_area
from studies import breach, write_result

NAME = "leak_wall"
AIR = Air()
AREA, LENGTH, DR = breach.AREA, breach.GAP_LENGTH, breach.DR
FLOOR_LENGTH = breach.LEAF_WIDTH         # the bottom edge of the leaf, 0.9 m
MOUNTINGS = {"mid": (("mid", LENGTH),),
             "floor_0.9m": (("mid", LENGTH - FLOOR_LENGTH), ("edge", FLOOR_LENGTH)),
             "floor_all": (("edge", LENGTH),)}
DEPTHS = (0.012, 0.024, 0.04, 0.08)
DEPTH = 0.04
LEAVES = tuple(float(R) for R in range(20, 75, 5))      # flat leaf R, dB
BANDS = bands.nominal(250.0, 4000.0)
T13_BANDS = bands.nominal(500.0, 4000.0)
T13 = {"depth_m": DEPTH, "mounting": "mid", "min_width_m": {50.0: 0.1e-3, 60.0: 0.07e-3}}
T21 = {"depth_m": DEPTH, "mounting": "mid", "leaves_dB": (50.0, 60.0), "max_abs_error": 0.10,
       "bands_hz": tuple(BANDS), "round3_bands_hz": tuple(bands.nominal(250.0, 2000.0))}
FIXED_WIDTH = ((0.10e-3, 50.0), (0.07e-3, 60.0))        # the 0.1 mm rule with three mountings
# Exponent map and friction law (single frequencies)
MAP_W = np.geomspace(0.01e-3, 4e-3, 81)
MAP_F = bands.centres(125.0, 5000.0)
C13A_F = 1000.0
C13A_W = (0.3e-3, 0.2e-3, 0.12e-3, 0.08e-3, 0.05e-3, 0.03e-3)
P_LEVELS = (3.0, 4.0, 6.0)
T12 = {"f_hz": 250.0, "depths_m": (0.024, 0.04), "w_over_delta_v": tuple(np.linspace(0.5, 1.0, 11)), "max_abs_error": 0.05}
FRICTION_TABLE = {"f_hz": (250.0, 1000.0), "depths_m": (0.024, 0.04), "w_over_delta_v": (0.5, 0.75, 1.0, 1.5, 2.0)}
F21_BANDS = (500.0, 1000.0, 2000.0, 4000.0)


# ---------------------------------------------------------------- laws

def friction_leak_area(width, depth, f, air: Air = AIR):
    """Friction law (C13b): A_leak = omega c0 w^6 / (36 nu^2 d^2), m^2 per metre of slit."""
    return air.omega(f) * air.c0 * np.asarray(width, float) ** 6 / (36.0 * air.nu**2 * depth**2)


def sixth_root_width(tau_leaf, depth, f, area=AREA, length=LENGTH, dR=DR, air: Air = AIR):
    """Breach width of the friction law (C13f), for the band frequencies f.

    The band mean of the friction leak is c0 w^6 <omega> / (36 nu^2 d^2), so
    w = [36 eps <tau_leaf> (S/L) d^2 nu^2 / (c0 <omega>)]^(1/6).
    """
    f = np.atleast_1d(np.asarray(f, float))
    tau = float(np.mean(np.broadcast_to(tau_leaf, f.shape)))
    omega = float(np.mean(air.omega(f)))
    return (36.0 * laws.breach_epsilon(dR) * tau * (area / length) * depth**2 * air.nu**2 / (air.c0 * omega)) ** (1.0 / 6.0)


# ---------------------------------------------------------------- the breach search of study `breach`

@contextmanager
def door_gap(depth, mounting):
    """Make `breach.exact_breach` search this gap: a depth and a mounting of the 6.0 m.

    `breach.exact_breach` reads the module function `breach.band_leak` and
    multiplies it by GAP_LENGTH / AREA, with depth 40 mm and all of the gap
    mid-wall. This replaces that function while the block runs, so the search
    itself is not copied.
    """
    def band_leak(w, pts, lossy):
        return sum(L * float(np.mean(leak_area(SlitGap.straight(w, depth, mount=m), pts, AIR, lossy)))
                   for m, L in MOUNTINGS[mounting]) / LENGTH

    original = breach.band_leak
    breach.band_leak = band_leak
    try:
        yield
    finally:
        breach.band_leak = original


def band_leak(width, depth, mounting, pts):
    """Leak area of the 6.0 m of gap, band mean, m^2."""
    return sum(L * float(np.mean(leak_area(SlitGap.straight(width, depth, mount=m), pts, AIR)))
               for m, L in MOUNTINGS[mounting])


def breach_grid():
    """Exact 1 dB breach widths: one row per (depth, mounting, band, leaf)."""
    eps = laws.breach_epsilon(DR)
    rows = []
    for depth in DEPTHS:
        for mounting in MOUNTINGS:
            with door_gap(depth, mounting):
                for fc, pts in zip(BANDS, bands.band_points(BANDS)):
                    widths, mono = breach.exact_breach(pts, True, [eps * 10.0 ** (-R / 10.0) for R in LEAVES])
                    for R, w in zip(LEAVES, widths):
                        rows.append({"depth_m": depth, "mounting": mounting, "band_hz": float(fc), "leaf_R_dB": R,
                                     "width_m": w, "monotonic_leak": mono})
            print(f"  breach widths: d = {depth * 1e3:g} mm, {mounting}", flush=True)
    return rows


def pick(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return out


def width(rows, depth, mounting, band, R):
    return pick(rows, depth_m=depth, mounting=mounting, band_hz=band, leaf_R_dB=R)[0]["width_m"]


# ---------------------------------------------------------------- C13a, C13b

def exponent_map():
    """p(w, f) = d ln A / d ln w on a log grid of w, single frequencies, every depth."""
    out = {"width_m": MAP_W, "f_hz": MAP_F, "delta_v_m": AIR.delta_v(MAP_F), "maps": {}}
    lw = np.log(MAP_W)
    for depth in DEPTHS:
        A = np.array([leak_area(SlitGap.straight(w, depth), MAP_F, AIR) for w in MAP_W])   # (w, f)
        # A very narrow, deep gap attenuates so strongly that level 1 returns 0: no exponent there.
        p = np.gradient(np.log(np.where(A > 0.0, A, np.nan)), lw, axis=0)
        walls = {}
        for level in P_LEVELS:
            ws = []
            for j in range(len(MAP_F)):
                col = p[:, j]
                # the largest width at which p reaches `level` (scanning down from the mass regime)
                idx = [i for i in range(len(MAP_W) - 1, 0, -1) if col[i] < level <= col[i - 1]]
                if not idx:
                    ws.append(None)
                    continue
                i = idx[0]
                t = (level - col[i]) / (col[i - 1] - col[i])
                ws.append(float(np.exp(lw[i] + t * (lw[i - 1] - lw[i]))))
            walls[f"p={level:g}"] = {"width_m": ws,
                                     "width_over_delta_v": [None if v is None else v / float(AIR.delta_v(f))
                                                            for v, f in zip(ws, MAP_F)]}
        out["maps"][f"{depth * 1e3:g}mm"] = {"leak_m2_per_m": A, "p": p, "wall": walls}
    return out


def local_exponent(width, depth, f, h=0.005):
    """d ln A / d ln w by a central difference of step h in ln w."""
    a, b = (float(leak_area(SlitGap.straight(width * np.exp(t), depth), f, AIR)) for t in (h, -h))
    return float(np.log(a / b) / (2.0 * h))


def check_C13a():
    return {"depth_m": DEPTH, "f_hz": C13A_F, "claim_p": {"0.3": 2, "0.2": 3, "0.12": 5, "0.08": 6, "0.05": 8, "0.03": 11},
            "rows": [{"width_m": w, "width_over_delta_v": w / float(AIR.delta_v(C13A_F)),
                      "p": local_exponent(w, DEPTH, C13A_F)} for w in C13A_W]}


def friction_ratio(depth, f, w_over_dv):
    w = w_over_dv * float(AIR.delta_v(f))
    return float(leak_area(SlitGap.straight(w, depth), f, AIR)) / float(friction_leak_area(w, depth, f))


def check_T12():
    rows = [{"depth_m": d, "w_over_delta_v": float(x), "ratio_exact_over_law": friction_ratio(d, T12["f_hz"], x)}
            for d in T12["depths_m"] for x in T12["w_over_delta_v"]]
    worst = max(rows, key=lambda r: abs(r["ratio_exact_over_law"] - 1.0))
    table = [{"f_hz": f, "depth_m": d, "w_over_delta_v": x, "ratio_exact_over_law": friction_ratio(d, f, x)}
             for f in FRICTION_TABLE["f_hz"] for d in FRICTION_TABLE["depths_m"] for x in FRICTION_TABLE["w_over_delta_v"]]
    return {"claim": "C13b", "test": "exact leak (level 1) against omega c0 w^6 / (36 nu^2 d^2), 250 Hz, d = 24 and 40 mm",
            "criterion": f"|ratio - 1| <= {T12['max_abs_error']} for 0.5 <= w/delta_v <= 1.0",
            "rows": rows, "worst": worst, "max_abs_error": abs(worst["ratio_exact_over_law"] - 1.0),
            "pass": abs(worst["ratio_exact_over_law"] - 1.0) <= T12["max_abs_error"], "table": table}


# ---------------------------------------------------------------- C13c, C13d, T13

def check_T13(rows):
    out = {}
    for R, wmin in T13["min_width_m"].items():
        sel = [r for r in pick(rows, depth_m=DEPTH, mounting="mid", leaf_R_dB=R) if r["band_hz"] in T13_BANDS]
        worst = min(sel, key=lambda r: r["width_m"])
        out[f"{R:g}dB"] = {"min_width_m": worst["width_m"], "worst_band_hz": worst["band_hz"], "limit_m": wmin,
                           "pass": worst["width_m"] >= wmin,
                           "by_band_m": {f"{r['band_hz']:g}": r["width_m"] for r in sel}}
    return {"claim": "C13d", "test": "1 dB breach width, third-octave bands 500 Hz to 4 kHz, d = 40 mm, all mid-wall",
            "criterion": "not below 0.1 mm for a 50 dB leaf and not below 0.07 mm for a 60 dB leaf, in any band",
            "leaves": out, "pass": all(v["pass"] for v in out.values()), "depth_scaling": depth_scaling(rows),
            "worst_band_by_depth_and_mounting": worst_bands(rows)}


def depth_scaling(rows):
    """Exponent q of w ~ d^q (least squares over the 4 depths), for each mounting, leaf and band."""
    out = {}
    ld = np.log(DEPTHS)
    for mounting in MOUNTINGS:
        for R in (40.0, 50.0, 60.0):
            q = {}
            for b in T13_BANDS:
                lw = np.log([width(rows, d, mounting, b, R) for d in DEPTHS])
                q[f"{b:g}"] = float(np.polyfit(ld, lw, 1)[0])
            out[f"{mounting} {R:g}dB"] = {"by_band": q, "min": min(q.values()), "max": max(q.values())}
    return out


def worst_bands(rows):
    """Smallest breach width over the bands 500 Hz to 4 kHz, for 50 and 60 dB leaves."""
    out = []
    for depth in DEPTHS:
        for mounting in MOUNTINGS:
            for R in (50.0, 60.0):
                sel = [r for r in pick(rows, depth_m=depth, mounting=mounting, leaf_R_dB=R) if r["band_hz"] in T13_BANDS]
                worst = min(sel, key=lambda r: r["width_m"])
                out.append({"depth_m": depth, "mounting": mounting, "leaf_R_dB": R,
                            "min_width_m": worst["width_m"], "band_hz": worst["band_hz"],
                            "width_4000_m": width(rows, depth, mounting, 4000.0, R)})
    return out


def fixed_width_loss():
    """Loss of the door (dB) in each band at a fixed gap width, for the three mountings (d = 40 mm)."""
    pts = bands.band_points(T13_BANDS)
    out = []
    for w, R in FIXED_WIDTH:
        tau = 10.0 ** (-R / 10.0)
        for mounting in MOUNTINGS:
            loss = [10.0 * np.log10(1.0 + band_leak(w, DEPTH, mounting, p) / (tau * AREA)) for p in pts]
            i = int(np.argmax(loss))
            out.append({"width_m": w, "leaf_R_dB": R, "mounting": mounting, "loss_dB_by_band": loss,
                        "worst_band_hz": float(T13_BANDS[i]), "worst_loss_dB": float(loss[i]),
                        "below_1dB": bool(loss[i] < DR)})
    return {"bands_hz": T13_BANDS, "depth_m": DEPTH, "rows": out}


def per_10dB(rows):
    """C13c: ratio of breach widths for each 10 dB of leaf, d = 40 mm, mid-wall."""
    out = {}
    for b in BANDS:
        out[f"{b:g}"] = {f"{R:g}-{R + 10:g}": width(rows, DEPTH, "mid", b, R + 10.0) / width(rows, DEPTH, "mid", b, R)
                         for R in LEAVES if R + 10.0 in LEAVES}
    return out


# ---------------------------------------------------------------- C13f, T21

def inside_window(table):
    """The largest error of the law where w_att < w < 2.25 delta_v, and the share of rows there within 10 %."""
    sel = [r for r in table if r["in_friction_window"]]
    worst = max(sel, key=lambda r: abs(r["error"]))
    return {"n": len(sel), "max_abs_error": abs(worst["error"]), "worst": worst,
            "share_within_10pct": sum(abs(r["error"]) <= T21["max_abs_error"] for r in sel) / len(sel),
            "outside_n": len(table) - len(sel),
            "outside_share_within_10pct": sum(abs(r["error"]) <= T21["max_abs_error"] for r in table
                                              if not r["in_friction_window"]) / max(len(table) - len(sel), 1)}


def sixth_root(rows):
    pts_all = bands.band_points(BANDS)
    table = []
    for b, pts in zip(BANDS, pts_all):
        fc = float(bands.centres(b, b)[0])
        dv, watt = float(AIR.delta_v(fc)), float(laws.attenuation_width(DEPTH, fc, AIR))
        for R in LEAVES:
            w = width(rows, DEPTH, "mid", float(b), R)
            wl = sixth_root_width(10.0 ** (-R / 10.0), DEPTH, pts)
            table.append({"band_hz": float(b), "leaf_R_dB": R, "width_exact_m": w, "width_law_m": wl,
                          "error": wl / w - 1.0, "width_over_delta_v": w / dv, "width_over_w_att": w / watt,
                          "in_friction_window": bool(watt < w < laws.FRICTION_RATIO * dv)})
    sel = [r for r in table if r["leaf_R_dB"] in T21["leaves_dB"]]
    worst = max(sel, key=lambda r: abs(r["error"]))
    sel3 = [r for r in sel if r["band_hz"] in T21["round3_bands_hz"]]
    worst3 = max(sel3, key=lambda r: abs(r["error"]))
    ranges = {}
    for b in BANDS:
        ok = [r["leaf_R_dB"] for r in table if r["band_hz"] == b and abs(r["error"]) < T21["max_abs_error"]]
        ranges[f"{b:g}"] = {"leaf_R_dB_within_10pct": ok, "min": min(ok) if ok else None, "max": max(ok) if ok else None}
    errors = {f"{R:g}dB": {f"{r['band_hz']:g}": r["error"] for r in table if r["leaf_R_dB"] == R} for R in LEAVES}
    test = {"claim": "C13f", "test": "sixth-root law against the exact 1 dB breach width, d = 40 mm, mid-wall, "
                                     "third-octave bands 250 Hz to 4 kHz (agreement row F3)",
            "criterion": f"|w_law / w_exact - 1| <= {T21['max_abs_error']} for leaves of 50 and 60 dB",
            "max_abs_error": abs(worst["error"]), "worst": worst, "pass": abs(worst["error"]) <= T21["max_abs_error"],
            "round3_range_250_to_2000": {"max_abs_error": abs(worst3["error"]), "worst": worst3,
                                         "pass": abs(worst3["error"]) <= T21["max_abs_error"]},
            "borders": "the law needs the friction regime: w_att < w < 2.25 delta_v (delta_v and w_att at the band centre)",
            "inside_window": inside_window(table),
            "leaf_40dB_errors": errors["40dB"], "leaf_70dB_errors": errors["70dB"]}
    return {"table": table, "errors_by_leaf": errors, "leaf_range_within_10pct": ranges}, test


# ---------------------------------------------------------------- F21

def figure_F21(rows):
    curves = {}
    for b in F21_BANDS:
        pts = bands.band_points([b])[0]
        w = [width(rows, DEPTH, "mid", b, R) for R in LEAVES]
        curves[f"{b:g}"] = {"width_m": w,
                            "sixth_root_law_m": [sixth_root_width(10.0 ** (-R / 10.0), DEPTH, pts) for R in LEAVES],
                            "delta_v_m": float(AIR.delta_v(b)), "friction_limit_m": float(laws.friction_width(b, AIR)),
                            "w_att_m": float(laws.attenuation_width(DEPTH, b, AIR))}
    return {"leaf_R_dB": LEAVES, "depth_m": DEPTH, "mounting": "mid", "bands": curves,
            "slope_per_10dB": {"mass_regime": 10.0 ** (-0.5), "friction_wall": 10.0 ** (-1.0 / 6.0)}}


def headline(rows, t12, t13, t21, fixed, c13c):
    w = lambda d, m, b, R: width(rows, d, m, b, R)  # noqa: E731
    fx = {f"{r['mounting']} {r['width_m'] * 1e3:g}mm {r['leaf_R_dB']:g}dB": {"worst_loss_dB": r["worst_loss_dB"], "band_hz": r["worst_band_hz"]}
          for r in fixed["rows"]}
    return {"T12_pass": t12["pass"], "T13_pass": t13["pass"], "T21_pass": t21["pass"],
            "breach_50dB_4kHz_m": {"40mm mid": w(0.04, "mid", 4000.0, 50.0), "24mm mid": w(0.024, "mid", 4000.0, 50.0),
                                   "12mm mid": w(0.012, "mid", 4000.0, 50.0), "40mm floor_all": w(0.04, "floor_all", 4000.0, 50.0),
                                   "12mm floor_all": w(0.012, "floor_all", 4000.0, 50.0),
                                   "40mm floor_0.9m": w(0.04, "floor_0.9m", 4000.0, 50.0)},
            "min_breach_40mm_mid_500_4000_m": {k: v["min_width_m"] for k, v in t13["leaves"].items()},
            "fixed_width_worst_loss": fx,
            "per_10dB_ratio_2kHz": c13c["2000"],
            "depth_exponent_mid_50dB": [t13["depth_scaling"]["mid 50dB"]["min"], t13["depth_scaling"]["mid 50dB"]["max"]],
            "sixth_root_max_abs_error_50_60dB": t21["max_abs_error"]}


def run():
    rows = breach_grid()
    emap = exponent_map()
    c13a = check_C13a()
    t12 = check_T12()
    t13 = check_T13(rows)
    fixed = fixed_width_loss()
    c13c = per_10dB(rows)
    six, t21 = sixth_root(rows)
    data = {"breach": rows, "exponent_map": emap, "C13a": c13a, "per_10dB": c13c, "fixed_width_loss": fixed,
            "sixth_root": six, "F21": figure_F21(rows),
            "tests": {"T12": t12, "T13": t13, "T21": t21}}
    data["headline"] = headline(rows, t12, t13, t21, fixed, c13c)
    inputs = {"area_m2": AREA, "gap_length_m": LENGTH, "delta_R_dB": DR, "floor_length_m": FLOOR_LENGTH,
              "mountings": {k: [{"mount": m, "length_m": L} for m, L in v] for k, v in MOUNTINGS.items()},
              "depths_m": DEPTHS, "leaf_R_flat_dB": LEAVES, "bands_hz": BANDS, "points_per_band": 25,
              "breach_search": "studies.breach.exact_breach", "level": "tl", "lossy": True, "max_angle_deg": 90.0,
              "map_width_m": [float(MAP_W[0]), float(MAP_W[-1]), len(MAP_W)], "map_f_hz": MAP_F,
              "T12": T12, "T13": T13, "T21": T21, "fixed_width": FIXED_WIDTH}
    path = write_result(NAME, data, inputs, AIR)
    for k, v in data["tests"].items():
        print(f"  {k}: pass = {v['pass']}")
    print(f"  wrote {path}")
    return data


if __name__ == "__main__":
    run()
