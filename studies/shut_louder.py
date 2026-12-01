"""C11: a door that is pushed further shut can leak more.

Gap (the geometry of study ajar_door): the clearance, 2 mm wide and 40 mm deep,
along the leaf edge, then the stop land, with opening x and 12 mm long. At
x = 2 mm the gap is a straight slit of 52 mm (level 1) or an L of constant
width (level 3).

Claim C11: in the 2.5 kHz band the diffuse leak rises by about 3.3 dB when x
goes from 2 mm to 1 mm. In the 2 kHz band it changes by less than 1 dB from
x = 2 mm to 0.3 mm. Reason: the stop land turns the half-wave resonance of
the gap into a quarter-wave resonance, which moves down into these bands.

Models (real air, diffuse field, third-octave band means of the leak area per metre):
  level 1  the gap straightened, with exact junctions (`ajar_door.l_gap`).
           Exit "flat" (the model of the claim) and exit "corner" (the exit
           of the level-3 layout). x from 0.03 to 2 mm in 20 steps, and the
           values of the claim's table. Bands 500 Hz to 5 kHz, 25 points each.
  level 3  the true L (`fem.geometry.l_gap_layout`), 5 values of x, bands
           1.6 to 4 kHz. Band mean: 5 Gauss-Legendre points in log f (at
           level 1 this rule is within 0.02 dB of the 25-point mean). Angle
           integral: adaptive Gauss-Kronrod in s from 0 to S3_MAX, and the
           rest (S3_MAX to 1) from level 1. Each (x, f) is one item of
           results/shut_louder.partial.jsonl, so a stopped run continues.

Tests (fixed before the runs):
  T10  level 3, 2.5 kHz band: the leak at x = 1 mm is at least 1.5 dB above
       the leak at x = 2 mm. If it fails, give the largest rise that level 3
       shows in any band.
  T11  level 3, 2 kHz band: the leak at x = 0.3 mm differs from the leak at
       x = 2 mm by less than 3 dB.
The claim stands only if T10 passes at level 3.

Run:  python -m studies shut_louder              (levels 1 and 3, hours)
      STUDY_LEVEL3=0 python -m studies shut_louder (level 1 only, about a minute)
Writes results/shut_louder.json (figure F20).
"""
from __future__ import annotations

import json
import os
import resource
import time

import numpy as np
from scipy import integrate

from gap_acoustics import Air, bands, leak_area
from studies import RESULTS, read_result, to_jsonable, write_result
from studies.ajar_door import CLEARANCE, LEAF, STOP, _y21, first_peak, l_gap, leak_per_metre, sigma_normal

NAME = "shut_louder"
AIR = Air()
X_GRID = tuple(float(x) for x in np.geomspace(0.03e-3, 2e-3, 20))
X_TABLE = (2e-3, 1e-3, 0.5e-3, 0.3e-3, 0.2e-3, 0.1e-3, 0.05e-3)   # the rows of the claim's table
BANDS = bands.nominal(500.0, 5000.0)
N_BAND = 25

L3_X = (2e-3, 1e-3, 0.5e-3, 0.3e-3, 0.1e-3)
L3_BANDS = (1600.0, 2000.0, 2500.0, 3150.0, 4000.0)
L3_GL = 5                       # Gauss-Legendre points per band, uniform in log f
S3_MAX = 0.97                   # level 3 up to this s; level 1 gives the rest (about 1 % of the leak)
RTOL3 = 1e-3                    # relative tolerance of the level-3 angle integral
MESH_CHECK = {"x_m": (1e-3, 0.1e-3), "band_hz": 2500.0, "s": (0.0, 0.5), "refine": 1.5}
LEVEL3 = os.environ.get("STUDY_LEVEL3", "1") not in ("", "0")

F20_BANDS = (2000.0, 2500.0, 3150.0)
T10 = {"band_hz": 2500.0, "x_m": 1e-3, "ref_x_m": 2e-3, "min_rise_dB": 1.5}
T11 = {"band_hz": 2000.0, "x_m": 0.3e-3, "ref_x_m": 2e-3, "max_abs_change_dB": 3.0}


def db(a, b):
    return float(10.0 * np.log10(a / b))


# ---------------------------------------------------------------- level 1

def sigma_corner(x, f, s):
    """Level-1 sigma (m) of the straightened gap with the corner exit, for one plane wave."""
    y, _, z2 = _y21(l_gap(x), f, s, True, "corner")
    return 4.0 * AIR.Z0 * np.real(z2) * np.abs(y) ** 2


def level1():
    pts = bands.band_points(BANDS, N_BAND)
    xs = sorted(set(X_GRID) | set(X_TABLE))
    out = {"x_m": xs, "bands_hz": BANDS, "flat": [], "corner": [], "resonance_hz": {}}
    for x in xs:
        g = l_gap(x)
        out["flat"].append(np.asarray(leak_area(g, pts.ravel(), AIR), float).reshape(pts.shape).mean(axis=1))
        out["corner"].append(leak_per_metre(g, pts.ravel(), exit_="corner").reshape(pts.shape).mean(axis=1))
        out["resonance_hz"][f"{x:.6g}"] = {
            exit_: first_peak(lambda f, g=g, e=exit_: sigma_normal(g, f, exit_=e), 1000.0, 4500.0)[0]
            for exit_ in ("flat", "corner")}
    out["flat"] = np.array(out["flat"])
    out["corner"] = np.array(out["corner"])
    return out


def band_value(l1, exit_, x, band):
    i = l1["x_m"].index(x)
    j = list(l1["bands_hz"]).index(band)
    return float(l1[exit_][i, j])


def table_mm2(l1):
    """The claim's table: leak area in mm^2 per metre, exit 'flat', bands 1 to 4 kHz."""
    cols = [b for b in l1["bands_hz"] if 1000.0 <= b <= 4000.0]
    return {"bands_hz": cols, "rows": [{"x_m": x, "leak_mm2_per_m": [band_value(l1, "flat", x, b) * 1e6 for b in cols]}
                                       for x in X_TABLE]}


# ---------------------------------------------------------------- level 3

def gl_points(band):
    """(frequencies, weights) of the band mean: Gauss-Legendre in log f, weights sum to 1."""
    c = float(bands.centres(band, band)[0])
    u, w = np.polynomial.legendre.leggauss(L3_GL)
    return c * 10.0 ** (0.05 * u), 0.5 * w


def level3_item(x, f):
    """Leak area per metre (m^2/m) of the true L at one frequency, by the angle integral."""
    from gap_acoustics.fem import geometry, slns

    t0 = time.perf_counter()
    model = slns.model(geometry.l_gap_layout(CLEARANCE, LEAF, x, STOP), f, AIR, True, 0.0)
    samples = []

    def sig(s):
        sol = model.solve(float(s))
        samples.append((float(s), sol.sigma, sol.balance))
        return sol.sigma

    # Breakpoint at the level-1 resonance angle (k_perp at the normal-incidence peak).
    f_r = first_peak(lambda ff: sigma_normal(l_gap(x), ff, exit_="corner"), 1000.0, 4500.0)[0]
    s_r = float(np.sqrt(1.0 - (f_r / f) ** 2)) if f > f_r else None
    points = [s_r] if s_r is not None and 0.0 < s_r < S3_MAX else None
    val, err, info = integrate.quad_vec(sig, 0.0, S3_MAX, epsrel=RTOL3, points=points, quadrature="gk15",
                                        full_output=True, limit=200)
    tail = integrate.quad(lambda s: float(sigma_corner(x, f, s)), S3_MAX, 1.0, epsrel=1e-8, limit=200)[0]
    level1_corner = float(leak_per_metre(l_gap(x), np.array([f]), exit_="corner")[0])
    samples.sort()
    return {"x_m": x, "f_hz": f, "leak_m2_per_m": 2.0 * float(val) + 2.0 * tail,
            "level3_part": 2.0 * float(val), "level1_tail": 2.0 * tail, "error_estimate": 2.0 * float(err),
            "n_solves": int(info.neval), "converged": bool(info.success),
            "max_abs_balance": max(abs(b) for _, _, b in samples), "level1_corner_m2_per_m": level1_corner,
            "level1_resonance_hz": f_r, "breakpoint_s": s_r, "ndofs": int(model.N),
            "samples_s_sigma": [[s, v] for s, v, _ in samples], "seconds": time.perf_counter() - t0,
            "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def mesh_item():
    """sigma at refine 1 and 1.5 for two openings, 2.5 kHz band centre, two angles."""
    from gap_acoustics.fem import geometry, slns

    f = float(bands.centres(MESH_CHECK["band_hz"], MESH_CHECK["band_hz"])[0])
    rows = []
    for x in MESH_CHECK["x_m"]:
        lay = geometry.l_gap_layout(CLEARANCE, LEAF, x, STOP)
        coarse = slns.model(lay, f, AIR, True, 0.0)
        fine = slns.model(lay, f, AIR, True, 0.0, refine=MESH_CHECK["refine"])
        for s in MESH_CHECK["s"]:
            a, b = coarse.solve(s).sigma, fine.solve(s).sigma
            rows.append({"x_m": x, "f_hz": f, "s": s, "sigma_refine_1": a, "sigma_refine_fine": b,
                         "difference_dB": db(a, b), "ndofs": [int(coarse.N), int(fine.N)]})
        del coarse, fine
    return {"refine": MESH_CHECK["refine"], "rows": rows,
            "max_abs_difference_dB": max(abs(r["difference_dB"]) for r in rows)}


def _key(x, f):
    return f"x={x:.6g} f={f:.6g}"


def level3_todo():
    """(x, f) items, the items of tests T10 and T11 first."""
    first = [(2e-3, 2500.0), (1e-3, 2500.0), (2e-3, 2000.0), (0.3e-3, 2000.0)]
    rest = [(x, b) for b in (2500.0, 2000.0, 3150.0, 1600.0, 4000.0) for x in L3_X]
    order = first + [p for p in rest if p not in first]
    return [(x, float(f)) for x, b in order for f in gl_points(b)[0]]


def level3_inputs() -> dict:
    """The inputs that define the level-3 items."""
    return {"level3_x_m": L3_X, "level3_bands_hz": L3_BANDS, "level3_points_per_band": L3_GL,
            "level3_s_max": S3_MAX, "level3_rtol": RTOL3, "level3_mesh_check": MESH_CHECK}


def _previous_items() -> dict:
    """Level-3 items of an earlier final result with the same level-3 inputs.

    The final save removes the partial file. With this, a new run of the study
    reuses the stored items and does not solve them again.
    """
    try:
        doc = read_result(NAME)
    except (OSError, ValueError):
        return {}
    l3 = doc["data"].get("level3")
    if not l3 or any(doc["inputs"].get(k) != to_jsonable(v) for k, v in level3_inputs().items()):
        return {}
    done = {_key(it["x_m"], it["f_hz"]): it for it in l3["items"]}
    done["mesh"] = l3["mesh_check"]
    return done


def _partial():
    """(path, finished items) of the partial file, or of an earlier final result. A line cut by a stop is dropped."""
    path = RESULTS / f"{NAME}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                key, value = json.loads(line)
                done[key] = value
            except ValueError:
                pass
    else:
        done = _previous_items()
    path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    return path, done


def level3():
    path, done = _partial()
    todo = level3_todo()
    print(f"  level 3: {sum(_key(x, f) in done for x, f in todo)} of {len(todo)} items from an earlier run", flush=True)
    with open(path, "a") as fh:
        def record(key, fun):
            if key not in done:
                done[key] = to_jsonable(fun())
                fh.write(json.dumps([key, done[key]]) + "\n")
                fh.flush()
            return done[key]

        for n, (x, f) in enumerate(todo):
            item = record(_key(x, f), lambda: level3_item(x, f))
            print(f"  level 3 [{n + 1}/{len(todo)}] x = {x * 1e3:g} mm, f = {f:.0f} Hz: "
                  f"{item['n_solves']} solves, {item['seconds']:.0f} s", flush=True)
        mesh = record("mesh", mesh_item)
    band = {}
    for x in L3_X:
        for b in L3_BANDS:
            fs, ws = gl_points(b)
            items = [done[_key(x, float(f))] for f in fs]
            band[(x, b)] = {"leak_m2_per_m": float(sum(w * it["leak_m2_per_m"] for w, it in zip(ws, items))),
                            "level1_corner_same_rule": float(sum(w * it["level1_corner_m2_per_m"] for w, it in zip(ws, items))),
                            "level1_tail_share": float(sum(w * it["level1_tail"] for w, it in zip(ws, items))
                                                       / sum(w * it["leak_m2_per_m"] for w, it in zip(ws, items)))}
    items = [done[_key(x, f)] for x, f in todo]
    return {"band": band, "items": items, "mesh_check": mesh,
            "max_relative_error_estimate": max(it["error_estimate"] / it["leak_m2_per_m"] for it in items),
            "max_abs_balance": max(it["max_abs_balance"] for it in items),
            "all_converged": all(it["converged"] for it in items),
            "n_solves": sum(it["n_solves"] for it in items),
            "peak_mb": max(it["peak_mb"] for it in items)}, path


def gl_check(l1):
    """Level 1, corner exit: the 5-point band rule against the 25-point band mean (dB)."""
    out = {}
    for x in L3_X:
        for b in L3_BANDS:
            fs, ws = gl_points(b)
            gl = float(np.sum(ws * leak_per_metre(l_gap(x), fs, exit_="corner")))
            out[f"x={x * 1e3:g}mm band={b:g}"] = db(gl, band_value(l1, "corner", x, b))
    return {"rows": out, "max_abs_dB": max(abs(v) for v in out.values())}


# ---------------------------------------------------------------- tests and figure

def rise(get, x, ref, band):
    return db(get(x, band), get(ref, band))


def tests(l1, l3):
    out = {}
    getters = {"level1_flat": lambda x, b: band_value(l1, "flat", x, b),
               "level1_corner": lambda x, b: band_value(l1, "corner", x, b)}
    if l3 is not None:
        getters["level3"] = lambda x, b: l3["band"][(x, b)]["leak_m2_per_m"]
    for model, get in getters.items():
        r10 = rise(get, T10["x_m"], T10["ref_x_m"], T10["band_hz"])
        r11 = rise(get, T11["x_m"], T11["ref_x_m"], T11["band_hz"])
        out[f"T10_{model}"] = {"rise_dB": r10, "pass": r10 >= T10["min_rise_dB"]}
        out[f"T11_{model}"] = {"change_dB": r11, "pass": abs(r11) < T11["max_abs_change_dB"]}
    t10 = {"claim": "C11", "test": "level 3, 2.5 kHz band: leak at x = 1 mm over leak at x = 2 mm",
           "criterion": f"rise >= {T10['min_rise_dB']} dB", **T10}
    t11 = {"claim": "C11", "test": "level 3, 2 kHz band: leak at x = 0.3 mm against x = 2 mm",
           "criterion": f"|change| < {T11['max_abs_change_dB']} dB", **T11}
    if l3 is None:
        t10.update(rise_dB=None, pass_=None, status="not evaluated: level 3 not run")
        t11.update(change_dB=None, pass_=None, status="not evaluated: level 3 not run")
    else:
        t10.update(rise_dB=out["T10_level3"]["rise_dB"], pass_=out["T10_level3"]["pass"], status="evaluated")
        t11.update(change_dB=out["T11_level3"]["change_dB"], pass_=out["T11_level3"]["pass"], status="evaluated")
        get = getters["level3"]
        rises = {f"{b:g}": rise(get, 1e-3, 2e-3, b) for b in L3_BANDS}
        best = max(((x, b, rise(get, x, 2e-3, b)) for x in L3_X if x < 2e-3 for b in L3_BANDS), key=lambda t: t[2])
        t10["level3_rise_2mm_to_1mm_by_band_dB"] = rises
        t10["level3_largest_rise_any_band"] = {"x_m": best[0], "band_hz": best[1], "rise_dB": best[2]}
    for t in (t10, t11):
        t["pass"] = t.pop("pass_")
    return {"T10": t10, "T11": t11, "by_model": out}


def figure_F20(l1, l3):
    """Leak in the 2, 2.5 and 3.15 kHz bands against x, levels 1 and 3, also in dB re x = 2 mm."""
    out = {"bands_hz": F20_BANDS, "level1": {"x_m": l1["x_m"]}, "level3": None}
    for exit_ in ("flat", "corner"):
        curves = {}
        for b in F20_BANDS:
            v = np.array([band_value(l1, exit_, x, b) for x in l1["x_m"]])
            curves[f"{b:g}"] = {"leak_m2_per_m": v, "dB_re_2mm": 10 * np.log10(v / band_value(l1, exit_, 2e-3, b))}
        out["level1"][exit_] = curves
    if l3 is not None:
        curves = {}
        for b in F20_BANDS:
            v = np.array([l3["band"][(x, b)]["leak_m2_per_m"] for x in L3_X])
            curves[f"{b:g}"] = {"leak_m2_per_m": v, "dB_re_2mm": 10 * np.log10(v / v[0]),
                                "level1_corner_same_rule_m2_per_m": [l3["band"][(x, b)]["level1_corner_same_rule"] for x in L3_X]}
        out["level3"] = {"x_m": L3_X, **curves}
    return out


def headline(t):
    t10, t11 = t["T10"], t["T11"]
    return {"rise_2500_x2_to_1mm_level1_flat_dB": t["by_model"]["T10_level1_flat"]["rise_dB"],
            "rise_2500_x2_to_1mm_level1_corner_dB": t["by_model"]["T10_level1_corner"]["rise_dB"],
            "rise_2500_x2_to_1mm_level3_dB": t10["rise_dB"],
            "change_2000_x2_to_0p3mm_level1_flat_dB": t["by_model"]["T11_level1_flat"]["change_dB"],
            "change_2000_x2_to_0p3mm_level3_dB": t11["change_dB"],
            "T10_pass": t10["pass"], "T11_pass": t11["pass"],
            "claim_supported_at_level3": bool(t10["pass"]) if t10["pass"] is not None else None}


def run():
    t0 = time.perf_counter()
    l1 = level1()
    print(f"  level 1 done ({time.perf_counter() - t0:.0f} s)", flush=True)
    l3, partial = (level3() if LEVEL3 else (None, None))
    t = tests(l1, l3)
    data = {"level1": l1, "table_C11": table_mm2(l1), "level1_band_rule_check": gl_check(l1),
            "level3": None if l3 is None else {**l3, "band": [{"x_m": x, "band_hz": b, **v} for (x, b), v in l3["band"].items()]},
            "tests": t, "F20": figure_F20(l1, l3), "headline": headline(t)}
    inputs = {"clearance_m": CLEARANCE, "leaf_thickness_m": LEAF, "stop_m": STOP, "x_grid_m": X_GRID,
              "x_table_m": X_TABLE, "bands_hz": BANDS, "points_per_band": N_BAND, "level1_junctions": "exact (mode matching)",
              "level3": LEVEL3, **level3_inputs(), "level3_layout": "fem.geometry.l_gap_layout (exit into a quarter-space)",
              "diffuse_field": "all angles (90 degrees), A = 2 integral_0^1 sigma ds"}
    path = write_result(NAME, data, inputs, AIR)
    if partial is not None:
        partial.unlink(missing_ok=True)
    for k in ("T10", "T11"):
        v = t[k]
        print(f"  {k}: {v['status']}, pass = {v['pass']}, value = {v.get('rise_dB', v.get('change_dB'))}")
    print(f"  wrote {path} ({time.perf_counter() - t0:.0f} s)")
    return data


if __name__ == "__main__":
    run()
