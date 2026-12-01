"""The decibel budget of an open channel for any termination (level 1).

For a treated opening and a reference with the same Y21(0) = 1 / (r + 2 Z_inf),

    integral of IL d(lambda) over the whole axis = (20 / ln 10) pi^2 c0 (tau_0 - sum of tau_n),

with Z_inf = rho0 c0 / (A cos theta) for an array with the wall area A per
opening, 0 for one opening in a wall, and the zero term tau_n for zeros of the
treated Y21 in the causal half-plane (`gap_acoustics.budget_general`).

Tests (criteria fixed before the run; the result file stores them under inputs.plan):
  T27 (S3, S4)  20 random round holes with 1 to 3 closed side tubes, in a wall.
                Ideal air: |integral| < 0.5% of the gross gain.
                Real air: |integral - B| <= 1% of B + 0.5% of the gross gain.
  T28 (S1, S2)  12 slit arrays (pitch from the gap width to 5 m) and one slit of each
                of the 4 gaps; real and ideal air; normal incidence and sx = 0.5
                (30 degrees across the slits) with the projected area A cos(theta).
                |integral - S1| <= 1% of S1 + 0.5% of the gross gain.
                Ducts (pitch = gap width), ideal air, normal incidence: IL >= -0.05 dB
                at every frequency of the grid.
  T29 (S5)      10 two-path designs (5 in a wall, 5 in a duct), ideal and real air.
                (i) integral <= B + 0.5% of the gross gain.
                (ii) ideal air, complex zeros: |integral - (B - Z)| <= 2% of |B - Z|,
                Z = the zero sum; all zeros real: |integral - B| <= 0.5% of the gross gain.

Also, for every design: B with the zero-frequency (isothermal) and the adiabatic
compliance, and the parts of the integral below 20 Hz, in 20 Hz to 20 kHz and
above. The data of figure F22, five reference holes and three marked devices
(a comb in a 2 mm gap, a pocket in a 0.1 mm land, a ventilation slot).

Run:  python -m studies budget_general     (resumable: results/budget_general.partial.jsonl)
Writes results/budget_general.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import special

from gap_acoustics import Air, Branch, HoleGap, SlitGap
from gap_acoustics import budget as bd
from gap_acoustics import budget_general as bg
from studies import RESULTS, code_version, to_jsonable, write_result

NAME = "budget_general"
SEED_HOLES = 20261201
SEED_PATHS = 20261202

# ---------------------------------------------------------------- plan (fixed before the run)

GRID_HOLE = (1e-3, 3e7, 400001)       # f_min, f_max (Hz), points: holes and single slits
GRID_ARRAY = (1e-3, 3e6, 360001)      # slit arrays and ducts
GRID_PATHS = (1e-3, 3e7, 1300001)     # two paths (sharp lines in ideal air)
GRID_CURVE = (50.0, 50e3, 3001)       # IL curves of F22(a)
EDGES = bg.AUDIO_BAND
X_MAX = 4000.0                        # zeros with Re(k d1) up to this value; the rest by a tail estimate

T27_REL_GAIN = 0.005
T27_REL_B = 0.01
T28_REL_S1, T28_REL_GAIN = 0.01, 0.005
T28_DUCT_MIN_IL = -0.05
T29_REL_GAIN = 0.005
T29_REL_ZERO = 0.02

N_HOLES = 20
HOLE_RANGES = {
    "radius_m": (0.2e-3, 20e-3, "log-uniform"),
    "depth_m": (10e-3, 200e-3, "log-uniform"),
    "tubes": (1, 3, "integer; each tube has its own position, radius and length"),
    "position": (0.2, 0.8, "uniform"),
    "tube_radius_m": (0.2e-3, 5e-3, "log-uniform, at most 0.45 min(xi, 1 - xi) depth"),
    "tube_length_m": (5e-3, 100e-3, "log-uniform"),
    "spacing": "the tube mouths do not overlap along the depth (redraw)",
}

GROOVES_4 = {"width": 0.5e-3, "depth": 22e-3, "count": 4, "position": 0.5}
GAPS = {
    "G1": {"width": 2e-3, "depth": 40e-3, "branches": [{"width": 2e-3, "depth": 22e-3, "count": 1, "position": 0.5}],
           "note": "the slit and groove of F22(a)"},
    "G2": {"width": 1e-3, "depth": 40e-3, "branches": [GROOVES_4]},
    "G3": {"width": 0.3e-3, "depth": 40e-3, "branches": [GROOVES_4]},
    "G4": {"width": 0.15e-3, "depth": 40e-3, "branches": [GROOVES_4]},
}
ARRAYS = [("G1", 2e-3), ("G1", 40e-3), ("G1", 1.0), ("G1", 5.0),
          ("G2", 1e-3), ("G2", 20e-3), ("G2", 0.2),
          ("G3", 0.3e-3), ("G3", 20e-3), ("G3", 0.2),
          ("G4", 20e-3), ("G4", 5.0)]
SINGLES = ["G1", "G2", "G3", "G4"]
DIRECTIONS = {"normal": 0.0, "oblique": 0.5}    # sx = sin(theta) across the slits; theta = 30 degrees

N_PATHS = 10
PATH_RANGES = {
    "d1_m": (20e-3, 60e-3, "uniform; the short path"),
    "b": (1.3, 3.5, "uniform; d2 = b d1"),
    "w2_m": (0.5e-3, 2e-3, "log-uniform; the long path"),
    "a": "w1 = a w2; designs 0 and 5: a log-uniform in (1, 2), all zeros real; others: a log-uniform in (0.1, 0.9)",
    "mouth_m": 4e-3,
    "termination": "designs 0 to 4: one opening in a wall (strip mouths); 5 to 9: a duct of the mouth width",
    "references": "one uniform channel along the short path: real air, the same r; ideal air, the same inertance",
}

DEVICES = {
    "comb_2mm_door_gap": {"width": 2e-3, "depth": 40e-3,
                          "branches": [{"width": 0.15e-3, "depth": 22e-3, "count": 16, "position": 0.5,
                                        "pitch": 0.3e-3, "continuous": True}],
                          "note": "the comb of study budget (16 grooves 0.15 x 22 mm) in a 2 mm x 40 mm door gap"},
    "pocket_0p1mm_land": {"width": 0.1e-3, "depth": 40e-3,
                          "branches": [{"width": 20e-3, "depth": 10e-3, "count": 1, "position": 0.5,
                                        "continuous": False}],
                          "note": "the selected pocket of study pocket_seal (l = 40 mm, V = 200 mm2, xi = 0.5, "
                                  "cells) at a clearance of 0.1 mm"},
    "ventilation_slot": {"width": 12e-3, "depth": 100e-3,
                         "branches": [{"width": 12e-3, "depth": 50e-3, "count": 2, "position": 0.5}],
                         "note": "an example defined here: a 12 mm x 100 mm slot with two quarter-wave grooves "
                                 "12 x 50 mm at mid depth"},
}

REFERENCE_HOLES = [   # five cases of an earlier independent script (radius, depth, xi, tube radius, length, count)
    {"name": "a10_d100_4x5x60", "radius": 10e-3, "depth": 100e-3, "xi": 0.5, "tube": (5e-3, 60e-3, 4)},
    {"name": "a2_d40_2x2x20", "radius": 2e-3, "depth": 40e-3, "xi": 0.5, "tube": (2e-3, 20e-3, 2)},
    {"name": "a0p5_d40_2x2x20", "radius": 0.5e-3, "depth": 40e-3, "xi": 0.5, "tube": (2e-3, 20e-3, 2)},
    {"name": "a0p2_d40_2x2x20", "radius": 0.2e-3, "depth": 40e-3, "xi": 0.5, "tube": (2e-3, 20e-3, 2)},
    {"name": "a0p2_d40_2x2x20_xi0p2", "radius": 0.2e-3, "depth": 40e-3, "xi": 0.2, "tube": (2e-3, 20e-3, 2)},
]

F22A = [("duct", 2e-3), ("array_20w", 40e-3), ("wall", None)]
DIAGNOSIS_FACTOR = 4                  # a failed T27 case is also run on a grid with this many times the points
MAP_PI = (1e-5, 1e5, 201)


# ---------------------------------------------------------------- designs

def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def hole_designs():
    rng = np.random.default_rng(SEED_HOLES)
    out = []
    for i in range(N_HOLES):
        a = _loguniform(rng, *HOLE_RANGES["radius_m"][:2])
        d = _loguniform(rng, *HOLE_RANGES["depth_m"][:2])
        n = int(rng.integers(1, 4))
        for _ in range(10000):
            tubes = []
            for _ in range(n):
                xi = float(rng.uniform(*HOLE_RANGES["position"][:2]))
                cap = 0.45 * min(xi, 1.0 - xi) * d
                ab = min(_loguniform(rng, *HOLE_RANGES["tube_radius_m"][:2]), cap)
                hb = _loguniform(rng, *HOLE_RANGES["tube_length_m"][:2])
                tubes.append({"radius": ab, "length": hb, "position": xi, "count": 1})
            spans = sorted((t["position"] * d - t["radius"], t["position"] * d + t["radius"]) for t in tubes)
            if all(p[1] < q[0] for p, q in zip(spans, spans[1:])):
                break
        else:
            raise RuntimeError("no hole design fits")
        out.append({"id": i, "radius": a, "depth": d, "tubes": tubes})
    return out


def path_designs():
    rng = np.random.default_rng(SEED_PATHS)
    out = []
    for i in range(N_PATHS):
        d1 = float(rng.uniform(*PATH_RANGES["d1_m"][:2]))
        b = float(rng.uniform(*PATH_RANGES["b"][:2]))
        w2 = _loguniform(rng, *PATH_RANGES["w2_m"][:2])
        a = _loguniform(rng, 1.0, 2.0) if i in (0, 5) else _loguniform(rng, 0.1, 0.9)
        out.append({"id": i, "w1": a * w2, "d1": d1, "w2": w2, "d2": b * d1, "mouth": PATH_RANGES["mouth_m"],
                    "termination": "wall" if i < 5 else "duct"})
    return out


def build_hole(spec) -> bg.TubeHole:
    return bg.TubeHole(HoleGap(spec["radius"], spec["depth"]),
                       tuple(bg.SideTube(t["radius"], t["length"], t["position"], t["count"]) for t in spec["tubes"]))


def build_slit(spec, pitch=None) -> SlitGap:
    brs = tuple(Branch(b["width"], b["depth"], count=b["count"], position=b["position"],
                       continuous=b.get("continuous", True), pitch=b.get("pitch")) for b in spec["branches"])
    return SlitGap.straight(spec["width"], spec["depth"], branches=brs, pitch=pitch)


def build_paths(spec) -> bg.Paths:
    return bg.Paths((SlitGap.straight(spec["w1"], spec["d1"]), SlitGap.straight(spec["w2"], spec["d2"])),
                    spec["mouth"])


def slit_volume(spec) -> float:
    return float(sum(b["count"] * b["width"] * b["depth"] for b in spec["branches"]))


# ---------------------------------------------------------------- items

def _parts(res):
    below, inside, above = (p["total"] for p in res["parts"])
    return {"below_20Hz": below, "in_20Hz_20kHz": inside, "above_20kHz": above}


def _summary(res):
    """The integral result without the per-part gain and loss, plus the three parts."""
    out = {k: res[k] for k in ("total", "gain", "loss", "il_min", "il_max", "n", "f_min", "f_max")}
    if "budget" in res:
        out["budget"] = res["budget"]
    out.update(_parts(res))
    return out


def hole_item(spec, air):
    th = build_hole(spec)
    a, d = spec["radius"], spec["depth"]
    r = bd.flow_resistance(HoleGap(a, d), air)
    rc2 = air.rho0 * air.c0**2
    # the wall formula written out: sum of C_j R_j (r - R_j) / r, with C_j isothermal
    tau_direct = sum(air.gamma * np.pi * t["radius"] ** 2 * t["length"] / rc2 * t["position"] * (1 - t["position"]) * r
                     for t in spec["tubes"])
    f = bg.log_grid(*GRID_HOLE, EDGES)
    out = {"id": spec["id"], "r": r, "volume": float(sum(np.pi * t["radius"] ** 2 * t["length"] for t in spec["tubes"])),
           "B_wall_direct": float(bg.DB_PER_NEPER * np.pi**2 * air.c0 * tau_direct)}
    for setting, area in (("wall", None), ("duct", np.pi * a * a)):
        mouths = bg.mouth_impedances(th, f, area=area, air=air)
        out[setting] = {"area": area, "Z_inf": bg.wall_resistance(area, 1.0, air)}
        for key, lossy in (("ideal", False), ("real", True)):
            out[setting][key] = _summary(bg.il_integral_general(th, None, f, area=area, air=air, lossy=lossy,
                                                                mouths=mouths, edges=EDGES))
    return out


def piston_impedance(radius, f, air):
    """Baffled piston without the scaled reactance (analytic in the causal half-plane), for the diagnosis."""
    x = 2.0 * air.k(f) * radius
    return air.Z0 / (np.pi * radius**2) * (1.0 - 2.0 * special.j1(x) / x + 2j * special.struve(1, x) / x)


def t27_diagnosis_item(spec, air):
    """A failed T27 case again: on a denser grid, and with the unscaled piston mouth. T27 itself is not changed."""
    th = build_hole(spec)
    out = {"id": spec["id"], "grid_points_factor": DIAGNOSIS_FACTOR}
    for name, n in (("plan_grid", GRID_HOLE[2]), ("dense_grid", DIAGNOSIS_FACTOR * (GRID_HOLE[2] - 1) + 1)):
        f = bg.log_grid(GRID_HOLE[0], GRID_HOLE[1], n, EDGES)
        for mouth, m in (("library_disc", bg.mouth_impedances(th, f, air=air)),
                         ("unscaled_piston", (piston_impedance(spec["radius"], f, air),) * 2)):
            res = _summary(bg.il_integral_general(th, None, f, air=air, lossy=False, mouths=m, edges=EDGES))
            res["ratio"] = abs(res["total"]) / res["gain"]
            out[f"{name}:{mouth}"] = res
    return out


def reference_hole_item(case, air):
    ab, hb, n = case["tube"]
    th = bg.TubeHole(HoleGap(case["radius"], case["depth"]), (bg.SideTube(ab, hb, case["xi"], n),))
    f = bg.log_grid(*GRID_HOLE, EDGES)
    out = {"name": case["name"]}
    for setting, area in (("wall", None), ("duct", np.pi * case["radius"] ** 2)):
        mouths = bg.mouth_impedances(th, f, area=area, air=air)
        out[setting] = {k: _summary(bg.il_integral_general(th, None, f, area=area, air=air, lossy=lossy,
                                                           mouths=mouths, edges=EDGES))
                        for k, lossy in (("ideal", False), ("real", True))}
    return out


def slit_item(gap_key, pitch, direction, air):
    spec = GAPS[gap_key]
    gap = build_slit(spec, pitch)
    sx = DIRECTIONS[direction]
    cos_t = float(np.sqrt(1.0 - sx * sx))
    grid = GRID_ARRAY if pitch is not None else GRID_HOLE
    f = bg.log_grid(*grid, EDGES)
    n_orders = bg.array_orders(pitch, bg.F_EXACT, air) if pitch is not None else None
    mouths = bg.mouth_impedances(gap, f, sx=sx, air=air, n_orders=n_orders)
    V = slit_volume(spec)
    r = bd.flow_resistance(SlitGap.straight(spec["width"], spec["depth"]), air)
    out = {"gap": gap_key, "pitch": pitch, "direction": direction, "sx": sx, "cos_theta": cos_t,
           "n_orders": n_orders, "volume": V, "r": r,
           "Z_inf": bg.zero_frequency_resistance(gap, None, 0.0, sx, air),
           "Pi": bg.pi_number(r, pitch, cos_t, air)}
    for key, lossy in (("ideal", False), ("real", True)):
        res = _summary(bg.il_integral_general(gap, None, f, sx=sx, air=air, lossy=lossy, mouths=mouths, edges=EDGES))
        res["S1"] = bg.one_cavity_budget_db_m(V, r, pitch, 0.5, cos_t, air, lossy)
        out[key] = res
    return out


def paths_item(spec, air):
    P = build_paths(spec)
    area = spec["mouth"] if spec["termination"] == "duct" else None
    f = bg.log_grid(*GRID_PATHS, EDGES)
    mouths = bg.mouth_impedances(P, f, area=area, air=air)
    out = {"id": spec["id"], "termination": spec["termination"], "Z_inf": bg.wall_resistance(area, 1.0, air)}
    for key, lossy in (("ideal", False), ("real", True)):
        ref = bg.single_channel_reference(P, air, lossy)
        res = _summary(bg.il_integral_general(P, ref, f, area=area, air=air, lossy=lossy, mouths=mouths,
                                              edges=EDGES))
        res["reference_width"] = ref.channels[0].width
        out[key] = res
    zs = bg.two_path_zero_sum(P, X_MAX, air)
    x_fmax = 2.0 * np.pi * GRID_PATHS[1] * min(spec["d1"], spec["d2"]) / air.c0
    zs["deficit_beyond_f_max_db_m"] = float(bg.DB_PER_NEPER * np.pi**2 * air.c0 * zs["tau_tail"]
                                            * zs.get("x_end", X_MAX) / x_fmax)
    out["zeros"] = zs
    return out


def device_item(name, air):
    spec = DEVICES[name]
    w = spec["width"]
    V = slit_volume(spec)
    r = bd.flow_resistance(SlitGap.straight(w, spec["depth"]), air)
    out = {"name": name, "width": w, "volume": V, "r": r, "Pi_tube": bg.pi_number(r, w, 1.0, air)}
    for setting, pitch in (("duct", w), ("wall", None)):
        gap = build_slit(spec, pitch)
        f = bg.log_grid(*(GRID_ARRAY if pitch else GRID_HOLE), EDGES)
        mouths = bg.mouth_impedances(gap, f, air=air)
        out[setting] = {k: _summary(bg.il_integral_general(gap, None, f, air=air, lossy=lossy, mouths=mouths,
                                                           edges=EDGES))
                        for k, lossy in (("ideal", False), ("real", True))}
    return out


def f22a_item(air):
    spec = GAPS["G1"]
    f = np.exp(np.linspace(np.log(GRID_CURVE[0]), np.log(GRID_CURVE[1]), GRID_CURVE[2]))
    out = {"f_hz": f, "wavelength_m": air.c0 / f, "settings": {}}
    for name, pitch in F22A:
        gap = build_slit(spec, pitch)
        mouths = bg.mouth_impedances(gap, f, air=air)
        out["settings"][name] = {"pitch": pitch,
                                 **{k: bg.insertion_loss_general(gap, None, f, air=air, lossy=lossy, mouths=mouths)
                                    for k, lossy in (("il_ideal_db", False), ("il_real_db", True))}}
    return out


# ---------------------------------------------------------------- resumable store

class Partial:
    """Finished items in results/<name>.partial.jsonl, valid for one fingerprint of the inputs and code."""

    def __init__(self, path: Path, fingerprint: str):
        self.path, self.fp, self.done = path, fingerprint, {}
        if path.exists():
            lines = path.read_text().splitlines()
            if lines and json.loads(lines[0]).get("fingerprint") == fingerprint:
                for line in lines[1:]:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        break                      # a line cut by a restart
                    self.done[rec["key"]] = rec["value"]
        if not self.done:
            path.write_text(json.dumps({"fingerprint": fingerprint}) + "\n")

    def get(self, key, fun):
        if key not in self.done:
            t0 = time.perf_counter()
            value = to_jsonable(fun())
            with self.path.open("a") as fh:
                fh.write(json.dumps({"key": key, "value": value}) + "\n")
            self.done[key] = value
            print(f"  {key} ({time.perf_counter() - t0:.1f} s)", flush=True)
        return self.done[key]

    def remove(self):
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- tests and figure data

def _test(name, claim, criterion, cases):
    passed = all(c["passed"] for c in cases)
    return {"test": name, "claim": claim, "criterion": criterion, "passed": bool(passed),
            "n_cases": len(cases), "n_failed": sum(not c["passed"] for c in cases), "cases": cases}


def t27(holes):
    cases = []
    for h in holes:
        i, rl = h["wall"]["ideal"], h["wall"]["real"]
        tol = T27_REL_B * abs(rl["budget"]) + T27_REL_GAIN * rl["gain"]
        ok_i = abs(i["total"]) < T27_REL_GAIN * i["gain"]
        ok_r = abs(rl["total"] - rl["budget"]) <= tol
        cases.append({"id": h["id"], "ideal_integral": i["total"], "ideal_gross_gain": i["gain"],
                      "ideal_ratio": abs(i["total"]) / i["gain"] if i["gain"] else None, "ideal_passed": bool(ok_i),
                      "real_integral": rl["total"], "real_B": rl["budget"], "real_B_direct": h["B_wall_direct"],
                      "real_gross_gain": rl["gain"], "real_error": rl["total"] - rl["budget"],
                      "real_tolerance": tol, "real_passed": bool(ok_r), "passed": bool(ok_i and ok_r)})
    return _test("T27", "S3, S4: round hole with side tubes in a wall",
                 "ideal air: |integral| < 0.5% of the gross gain; real air: |integral - B| <= 1% of B + 0.5% of "
                 "the gross gain", cases)


def t28(slits):
    cases = []
    for s in slits:
        for key in ("ideal", "real"):
            res = s[key]
            tol = T28_REL_S1 * abs(res["S1"]) + T28_REL_GAIN * res["gain"]
            ok = abs(res["total"] - res["S1"]) <= tol
            case = {"gap": s["gap"], "pitch": s["pitch"], "direction": s["direction"], "air": key,
                    "integral": res["total"], "S1": res["S1"], "B_general": res["budget"],
                    "gross_gain": res["gain"], "error": res["total"] - res["S1"], "tolerance": tol,
                    "Pi": s["Pi"] if key == "real" else 0.0}
            duct = s["pitch"] is not None and abs(s["pitch"] - GAPS[s["gap"]]["width"]) < 1e-12
            if duct and key == "ideal" and s["direction"] == "normal":
                case["duct_il_min_db"] = res["il_min"]
                case["duct_passed"] = bool(res["il_min"] >= T28_DUCT_MIN_IL)
                ok = ok and case["duct_passed"]
            case["passed"] = bool(ok)
            cases.append(case)
    return _test("T28", "S1, S2: slit arrays from a duct to one slit, with A cos(theta) at oblique incidence",
                 "|integral - S1| <= 1% of S1 + 0.5% of the gross gain; ducts (pitch = gap width), ideal air, "
                 "normal incidence: IL >= -0.05 dB at every grid frequency", cases)


def t29(paths):
    cases = []
    for p in paths:
        z = p["zeros"]
        Z = z["deficit_db_m"]
        for key in ("ideal", "real"):
            res = p[key]
            ok_i = res["total"] <= res["budget"] + T29_REL_GAIN * res["gain"]
            case = {"id": p["id"], "termination": p["termination"], "air": key, "integral": res["total"],
                    "B": res["budget"], "gross_gain": res["gain"], "excess_over_B": res["total"] - res["budget"],
                    "tolerance_i": T29_REL_GAIN * res["gain"], "passed_i": bool(ok_i)}
            ok = ok_i
            if key == "ideal":
                expected = res["budget"] - Z
                if z["all_real"]:
                    tol = T29_REL_GAIN * res["gain"]
                    ok_ii = abs(res["total"] - res["budget"]) <= tol
                else:
                    tol = T29_REL_ZERO * abs(expected)
                    ok_ii = abs(res["total"] - expected) <= tol
                case.update({"zero_sum": Z, "zeros_found": z["n_found"], "zeros_counted": z["n_counted"],
                             "all_zeros_real": z["all_real"], "B_less_zero_sum": expected,
                             "error_ii": res["total"] - expected,
                             "rel_error_ii": (res["total"] - expected) / expected if expected else None,
                             "tolerance_ii": tol, "passed_ii": bool(ok_ii)})
                ok = ok and ok_ii
            case["passed"] = bool(ok)
            cases.append(case)
    return _test("T29", "S5: a second path only costs",
                 "(i) integral <= B + 0.5% of the gross gain; (ii) ideal air: |integral - (B - Z)| <= 2% of "
                 "|B - Z| (complex zeros), |integral - B| <= 0.5% of the gross gain (all zeros real)", cases)


def f22b(holes, slits, paths, devices, ref_holes):
    rows = []

    def add(kind, ident, setting, air_key, res, formula, extra=None):
        rows.append({"kind": kind, "id": ident, "setting": setting, "air": air_key, "integral": res["total"],
                     "formula": formula, "gross_gain": res["gain"], **(extra or {})})

    for h in holes:
        for setting in ("wall", "duct"):
            for k in ("ideal", "real"):
                add("hole", h["id"], setting, k, h[setting][k], h[setting][k]["budget"])
    for s in slits:
        setting = "wall" if s["pitch"] is None else ("duct" if abs(s["pitch"] - GAPS[s["gap"]]["width"]) < 1e-12
                                                     else "array")
        for k in ("ideal", "real"):
            add("slit", f"{s['gap']} p={s['pitch']}", setting, k, s[k], s[k]["S1"],
                {"direction": s["direction"]})
    for p in paths:
        for k in ("ideal", "real"):
            extra = {"two_path": True}
            if k == "ideal":
                extra["formula_less_zero_sum"] = p[k]["budget"] - p["zeros"]["deficit_db_m"]
            add("two_path", p["id"], p["termination"], k, p[k], p[k]["budget"], extra)
    for d in devices:
        for setting in ("duct", "wall"):
            for k in ("ideal", "real"):
                add("device", d["name"], setting, k, d[setting][k], d[setting][k]["budget"])
    for h in ref_holes:
        for setting in ("wall", "duct"):
            for k in ("ideal", "real"):
                add("reference_hole", h["name"], setting, k, h[setting][k], h[setting][k]["budget"])
    return {"rows": rows,
            "note": "log-log needs formula > 0: wall cases in ideal air have formula 0, and two-path designs can "
                    "have a negative formula (in real air the reference with the same r can have a larger "
                    "inertance); such rows stay off the diagonal. For two-path designs in ideal air, join "
                    "(formula, integral) to (formula, formula_less_zero_sum)."}


def f22c(slits, devices, air):
    pre_r, pre_i = bg.prefactor_db_m(air, True), bg.prefactor_db_m(air, False)
    pis = np.logspace(np.log10(MAP_PI[0]), np.log10(MAP_PI[1]), MAP_PI[2])
    pts = []
    for s in slits:
        if s["pitch"] is None:
            continue
        unit_r = pre_r * s["volume"] / (s["pitch"] * s["cos_theta"])
        unit_i = pre_i * s["volume"] / (s["pitch"] * s["cos_theta"])
        pts.append({"gap": s["gap"], "pitch": s["pitch"], "direction": s["direction"], "Pi": s["Pi"],
                    "y_real": s["real"]["total"] / unit_r, "y_formula": 1.0 + s["Pi"],
                    "y_ideal_at_Pi_0": s["ideal"]["total"] / unit_i})
    marks = []
    for d in devices:
        unit = pre_r * d["volume"] / d["width"]
        marks.append({"name": d["name"], "note": DEVICES[d["name"]]["note"], "Pi_tube": d["Pi_tube"],
                      "y_duct": d["duct"]["real"]["total"] / unit, "y_duct_formula": d["duct"]["real"]["budget"] / unit,
                      "y_wall": d["wall"]["real"]["total"] / unit, "y_wall_formula": d["wall"]["real"]["budget"] / unit,
                      "wall_share_of_duct": d["wall"]["real"]["total"] / d["duct"]["real"]["total"],
                      "B_duct_real": d["duct"]["real"]["total"], "B_wall_real": d["wall"]["real"]["total"],
                      "wall_in_band_20Hz_20kHz": d["wall"]["real"]["in_20Hz_20kHz"]})
    return {"axes": "x = Pi = r A cos(theta) / (2 rho0 c0); y = B / (prefactor V / (A cos theta)), prefactor "
                    f"{pre_r:.4f} dB m (real air, zero frequency)",
            "curve": {"Pi": pis, "one_plus_Pi": 1.0 + pis, "wall_line_Pi": pis},
            "array_points": pts, "devices": marks,
            "device_convention": "A = the gap width (a duct of the device's own width, as in a tube test). "
                                 "y_duct lies on 1 + Pi; the same device in a wall (A infinite) gives "
                                 "y_wall = Pi, the line of the wall limit; wall_share_of_duct = Pi / (1 + Pi)."}


# ---------------------------------------------------------------- run

def plan_inputs(air):
    return {
        "seeds": {"holes": SEED_HOLES, "paths": SEED_PATHS},
        "plan": {
            "T27": {"designs": "hole_designs", "criterion": {"ideal_rel_gain": T27_REL_GAIN,
                                                             "real_rel_B": T27_REL_B, "real_rel_gain": T27_REL_GAIN}},
            "T28": {"criterion": {"rel_S1": T28_REL_S1, "rel_gain": T28_REL_GAIN, "duct_min_il_db": T28_DUCT_MIN_IL},
                    "S1": "prefactor (V / (A cos theta)) (1 + Pi), Pi = r A cos(theta) / (2 rho0 c0) (R4-1)",
                    "duct": "pitch = gap width; the IL rule uses every grid frequency, which is stricter than "
                            "band means",
                    "one_slit": "only normal incidence: the level-1 one-slit model does not depend on sx"},
            "T29": {"criterion": {"rel_gain": T29_REL_GAIN, "rel_zero_sum": T29_REL_ZERO},
                    "zero_sum": f"zeros with Re(k d1) <= {X_MAX}, plus a tail estimate (tau_tail)",
                    "rule_all_real": "a design with all zeros real has Z = 0; part (ii) then uses 0.5% of the "
                                     "gross gain (2% of 0 cannot be met)"},
        },
        "hole_ranges": HOLE_RANGES, "hole_designs": hole_designs(),
        "gaps": GAPS, "arrays": ARRAYS, "singles": SINGLES, "directions_sx": DIRECTIONS,
        "path_ranges": PATH_RANGES, "path_designs": path_designs(),
        "devices": DEVICES, "reference_holes": REFERENCE_HOLES,
        "grids": {"holes_and_single_slits": GRID_HOLE, "arrays": GRID_ARRAY, "paths": GRID_PATHS,
                  "F22a_curves": GRID_CURVE, "edges_hz": EDGES},
        "array_mouth": {"f_exact_hz": bg.F_EXACT, "rule": "orders |n| <= ceil(pitch f_exact / c0) + 64, the rest "
                                                         "as an inertance (array_mouth_impedance)"},
        "prefactors_db_m": {"zero_frequency_isothermal": bg.prefactor_db_m(air, True),
                            "adiabatic_ideal_air": bg.prefactor_db_m(air, False)},
        "F22a": F22A, "map_Pi": MAP_PI,
    }


def headline(t27_, t28_, t29_, slits, ref_holes, f22a_vals, devices):
    def find(gap, pitch, direction):
        return next(s for s in slits if s["gap"] == gap and s["pitch"] == pitch and s["direction"] == direction)

    r28 = t28_["cases"]
    h10 = next(h for h in ref_holes if h["name"] == "a10_d100_4x5x60")
    return {
        "T27_passed": t27_["passed"], "T28_passed": t28_["passed"], "T29_passed": t29_["passed"],
        "T27_worst_ideal_ratio": max(c["ideal_ratio"] for c in t27_["cases"]),
        "T27_worst_real_error_over_tolerance": max(abs(c["real_error"]) / c["real_tolerance"] for c in t27_["cases"]),
        "T28_worst_error_over_tolerance": max(abs(c["error"]) / c["tolerance"] for c in r28),
        "T29_worst_rel_error_ii": max(abs(c["rel_error_ii"]) for c in t29_["cases"]
                                      if c["air"] == "ideal" and c.get("rel_error_ii") is not None),
        "T29_max_excess_over_B_real": max(c["excess_over_B"] for c in t29_["cases"] if c["air"] == "real"),
        "T27_failed_ids": [c["id"] for c in t27_["cases"] if not c["passed"]],
        "T27_diagnosis_ratio": {str(d["id"]): {k: v["ratio"] for k, v in d.items() if isinstance(v, dict)}
                                for d in t27_["diagnosis"]["cases"]},
        "R4_1_array_40mm_oblique": {k: find("G1", 40e-3, "oblique")[k] for k in ("ideal", "real")},
        "R4_2_hole_10mm_duct_real": h10["duct"]["real"], "R4_2_hole_10mm_duct_ideal": h10["duct"]["ideal"],
        "F22a": f22a_vals,
        "devices": {d["name"]: {"Pi_tube": d["Pi_tube"], "B_duct_real": d["duct"]["real"]["total"],
                                "B_wall_real": d["wall"]["real"]["total"],
                                "B_wall_real_in_band": d["wall"]["real"]["in_20Hz_20kHz"]} for d in devices},
    }


def run():
    air = Air()
    inputs = plan_inputs(air)
    h = hashlib.sha256(json.dumps(to_jsonable(inputs), sort_keys=True).encode())
    h.update(code_version()["source_sha256"].encode())
    h.update(Path(__file__).read_bytes())
    store = Partial(RESULTS / f"{NAME}.partial.jsonl", h.hexdigest())

    slits = [store.get(f"slit:{g}:{p}:{d}", lambda g=g, p=p, d=d: slit_item(g, p, d, air))
             for g, p in ARRAYS for d in DIRECTIONS]
    slits += [store.get(f"slit:{g}:None:normal", lambda g=g: slit_item(g, None, "normal", air)) for g in SINGLES]
    holes = [store.get(f"hole:{s['id']}", lambda s=s: hole_item(s, air)) for s in inputs["hole_designs"]]
    paths = [store.get(f"paths:{s['id']}", lambda s=s: paths_item(s, air)) for s in inputs["path_designs"]]
    devices = [store.get(f"device:{n}", lambda n=n: device_item(n, air)) for n in DEVICES]
    ref_holes = [store.get(f"reference_hole:{c['name']}", lambda c=c: reference_hole_item(c, air))
                 for c in REFERENCE_HOLES]
    curves = store.get("F22a_curves", lambda: f22a_item(air))

    t27_, t28_, t29_ = t27(holes), t28(slits), t29(paths)
    failed = [c["id"] for c in t27_["cases"] if not c["passed"]]
    t27_["diagnosis"] = {
        "rule": "each failed case again, ideal air: the plan grid and a grid with DIAGNOSIS_FACTOR times the "
                "points, each with the library disc mouth and with the unscaled baffled piston. The verdict of "
                "T27 stays as computed on the plan grid.",
        "cases": [store.get(f"T27_diagnosis:{i}", lambda i=i: t27_diagnosis_item(inputs["hole_designs"][i], air))
                  for i in failed]}
    pre_r, pre_i = bg.prefactor_db_m(air, True), bg.prefactor_db_m(air, False)
    f22a_vals = {}
    for name, pitch in F22A:
        s = next(x for x in slits if x["gap"] == "G1" and x["pitch"] == pitch and x["direction"] == "normal")
        f22a_vals[name] = {"pitch": pitch,
                           "ideal": {k: s["ideal"][k] for k in ("total", "gain", "loss")},
                           "ideal_formula_42p9": s["ideal"]["S1"],
                           "real": {k: s["real"][k] for k in ("total", "gain", "loss", "below_20Hz",
                                                              "in_20Hz_20kHz", "above_20kHz")},
                           "real_formula_60p0": s["real"]["S1"],
                           "real_share_below_20Hz": (s["real"]["below_20Hz"] / s["real"]["total"]
                                                     if s["real"]["total"] else None)}
    data = {
        "prefactors_db_m": {"zero_frequency_isothermal": pre_r, "adiabatic_ideal_air": pre_i},
        "tests": {"T27": t27_, "T28": t28_, "T29": t29_},
        "holes": holes, "slits": slits, "paths": paths, "devices": devices, "reference_holes": ref_holes,
        "F22": {"a": {"values": f22a_vals, "curves": curves,
                      "labels": "ideal air: formula 42.9 dB m x V/A (adiabatic); real air: the full-axis value, "
                                "with its part below 20 Hz"},
                "b": f22b(holes, slits, paths, devices, ref_holes),
                "c": f22c(slits, devices, air)},
    }
    data["headline"] = headline(t27_, t28_, t29_, slits, ref_holes, f22a_vals, devices)
    write_result(NAME, data, inputs, air)
    store.remove()
    for k, t in data["tests"].items():
        print(f"{k}: {'pass' if t['passed'] else 'FAIL'} ({t['n_cases']} cases, {t['n_failed']} failed)")


if __name__ == "__main__":
    run()
