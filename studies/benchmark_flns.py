"""Level-4 benchmark: full linearized Navier-Stokes against levels 3 and 1.

Cases, normal incidence, wall depth 40 mm: straight slits of width 0.25,
0.5, 1 and 2 mm, and one L-shaped gap (clearance 2 mm along the 40 mm leaf
edge, then an opening of 0.4 mm along a 12 mm stop).

For each case the study finds the first resonance peak with level 3, then
solves level 4 at three frequencies around it (a parabola in log sigma gives
the level-4 peak) and at three frequencies across the band. Every point also
stores levels 3 and 1 at the same frequency (level 1 for straight slits only).

At the end, one case is solved at its peak on two meshes, the second with
every element halved (in a smaller box, so that it fits in memory).

Level 4 is slow. The study writes the result file after every level-4 solve
and, when it runs again, reuses the stored level-4 points that have the same
options. "complete" in the file tells whether all points are done.

Two later additions run separately and keep every stored point:

    python -m studies.benchmark_flns extras   # data["extras"] in benchmark_flns.json
    python -m studies.benchmark_flns refine   # results/benchmark_flns_refine.json

"extras": a lossless 2 mm slit (slip, adiabatic walls) and a 4 mm slit, each at
its peak (three level-4 points around the level-3 peak), for the peak-law test
of width_paradox. "refine": the level-4 points whose stored energy check (V9)
fails, solved again with every element halved, and with only the wall elements
halved. It does not replace the stored V9 result. A solve with more than
MAX_UNKNOWNS unknowns needs more than the 2 GB memory budget of a job; it is
recorded as skipped unless the environment variable GAP_FEM_LARGE=1 is set. Both append each finished item to results/<name>.partial.jsonl and
skip finished items when they run again.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time

import numpy as np

from gap_acoustics import Air, SlitGap, levels
from gap_acoustics.fem import flns, geometry, slns
from studies import RESULTS, read_result, to_jsonable, write_result

NAME = "benchmark_flns"
DEPTH = 40e-3
WIDTHS = (2e-3, 1e-3, 0.5e-3, 0.25e-3)
L_GAP = dict(clearance=2e-3, depth=DEPTH, opening=0.4e-3, stop=12e-3)
BAND = (1000.0, 2500.0, 5000.0)       # frequencies across the band (Hz)
PEAK_STEP = 0.01                      # level-4 points at f3 * (1 -+ PEAK_STEP)
LEVEL3_OPTIONS: dict = {}             # level-3 defaults: PML, walls "gap"
LEVEL4_OPTIONS = {"box": 15e-3}
MESH_CHECK_CASE = "slit_2mm"          # level-4 case solved again with every element halved
MESH_CHECK_BOX = 10e-3
EXTRA_CASES = (
    dict(name="slit_2mm_lossless", kind="slit", width=2e-3, depth=DEPTH, lossy=False),
    dict(name="slit_4mm", kind="slit", width=4e-3, depth=DEPTH, lossy=True),
)
V9_LIMIT = 0.01                       # test V9: |absorbed_check| <= 1 %
REFINEMENTS = {                       # level-4 options of each refinement
    "all_elements_halved": {"refine": 2.0},
    "wall_elements_halved": {"wall_cells": 8.0},
}
REFINE_NAME = "benchmark_flns_refine"
# Peak resident memory: 165 582 unknowns 1.9 GB, 188 687 unknowns 3.1 GB, 515 631 unknowns 5.4 GB.
# The stored refinement was made with 220 000 (its inputs say so); later runs use this value.
MAX_UNKNOWNS = 170_000


def _cases():
    out = [dict(name=f"slit_{w * 1e3:g}mm", kind="slit", width=w, depth=DEPTH) for w in WIDTHS]
    out.append(dict(name="l_gap", kind="l_gap", width=L_GAP["opening"], depth=DEPTH, l_gap=L_GAP))
    return out


def _geometry(case, box):
    if case["kind"] == "slit":
        return SlitGap.straight(case["width"], case["depth"])
    return geometry.l_gap_layout(**case["l_gap"], box=box, pml=10e-3)


def _level3(case, f, air, lossy=True, **extra):
    opts = {**LEVEL3_OPTIONS, **extra}
    g = _geometry(case, opts.get("box", 20e-3))
    sol = slns.solve(g, f, 0.0, air, lossy, **opts)
    return {"sigma": sol.sigma, "ndofs": sol.ndofs, "seconds": sol.seconds + sol.setup_seconds,
            "balance": sol.balance}


def _level1(case, f, air, lossy=True):
    if case["kind"] != "slit":
        return None
    g = SlitGap.straight(case["width"], case["depth"])
    return {"sigma": float(levels.sigma(g, f, 0.0, air, lossy, level="tl"))}


def _level4(case, f, air, slip=False, **extra):
    """Level 4 at one frequency. slip=True: slip, adiabatic walls (the lossless case)."""
    opts = flns.Options(**{**LEVEL4_OPTIONS, **extra})
    g = _geometry(case, opts.box)
    t0 = time.perf_counter()
    model = flns.FlnsModel(flns.layout_of(g, opts), f, air, opts)
    sol = model.solve(slip=slip)
    return {"sigma": sol.sigma, "absorbed_check": sol.absorbed_check, "W_in": sol.W_in,
            "W_out": sol.W_out, "W_gap": sol.W_gap, "W_t": sol.W_t, "ndofs": sol.ndofs,
            "seconds": time.perf_counter() - t0, "load_average": os.getloadavg()[0]}


def _peak3(case, air, lossy=True):
    """First resonance peak at level 3 with the exact operator: coarse scan, then golden search."""
    from scipy.optimize import minimize_scalar

    g_op = _geometry(case, 20e-3)
    if case["kind"] == "slit":
        f_est = air.c0 / (2 * (case["depth"] + 1.2 * case["width"]))
        scan = np.linspace(0.8 * f_est, 1.1 * f_est, 31)
    else:
        scan = np.linspace(1000.0, 4000.0, 61)
    vals = [slns.solve(g_op, f, 0.0, air, lossy, method="operator").sigma for f in scan]
    i = int(np.clip(np.argmax(vals), 1, len(scan) - 2))
    res = minimize_scalar(lambda f: -np.log(slns.solve(g_op, f, 0.0, air, lossy, method="operator").sigma),
                          bracket=(scan[i - 1], scan[i], scan[i + 1]), tol=1e-4)
    return float(res.x), float(np.exp(-res.fun))


def _parabola_peak(fs, sig):
    """Vertex of the parabola through (f, log sigma)."""
    c = np.polyfit(np.asarray(fs) / fs[1] - 1.0, np.log(sig), 2)
    if c[0] >= 0:
        return None, None
    x = -c[1] / (2 * c[0])
    return float(fs[1] * (1 + x)), float(np.exp(np.polyval(c, x)))


def _point_inputs() -> dict:
    """The inputs that define the stored points."""
    return {"cases": _cases(), "band_hz": list(BAND),
            "peak_step": PEAK_STEP, "level3_options": LEVEL3_OPTIONS, "level4_options": LEVEL4_OPTIONS}


def _same_inputs(stored: dict) -> bool:
    """True if a stored file was made with the inputs of this study (computed peaks ignored)."""
    now = to_jsonable(_point_inputs())
    old = stored.get("cases", [])
    if len(old) != len(now["cases"]):
        return False
    same_cases = all({k: o.get(k) for k in n} == n for n, o in zip(now["cases"], old))
    return same_cases and all(stored.get(k) == v for k, v in now.items() if k != "cases")


def _save(cases, air, complete, mesh_check=None, points_from=None, extras=None):
    """Write the result file. points_from: provenance of points reused from an earlier run.

    extras: the extra cases (see run_extras). None keeps the extras already in the file.
    """
    inputs = {**_point_inputs(), "incidence": "normal",
              "mesh_check_case": MESH_CHECK_CASE, "mesh_check_box": MESH_CHECK_BOX}
    data = {"complete": complete, "cases": cases, "level4_mesh_check": mesh_check}
    if points_from:
        data["points_from"] = points_from
    if extras is None and (RESULTS / f"{NAME}.json").exists():
        extras = read_result(NAME)["data"].get("extras")
    if extras is not None:
        data["extras"] = extras
        inputs.update({"extra_cases": list(EXTRA_CASES), "extra_peak_step": PEAK_STEP})
    write_result(NAME, data, inputs, air)


def _mesh_check(cases, air):
    """Level 4 at the level-3 peak of one case on two meshes, the second with every element halved.

    Both meshes use the box MESH_CHECK_BOX, smaller than in the benchmark, so
    that the halved mesh fits in memory. Tests V10 (peak) and V9 (absorbed power).
    """
    case = next(c for c in cases if c["name"] == MESH_CHECK_CASE)
    f = case["points"][1]["f"]                 # the level-3 peak frequency
    g = _geometry(case, MESH_CHECK_BOX)
    out = {"case": case["name"], "f": f, "box": MESH_CHECK_BOX, "meshes": []}
    for refine in (1.0, 2.0):
        opts = flns.Options(**{**LEVEL4_OPTIONS, "box": MESH_CHECK_BOX}, refine=refine)
        t0 = time.perf_counter()
        sol = flns.FlnsModel(flns.layout_of(g, opts), f, air, opts).solve()
        out["meshes"].append({"refine": refine, "sigma": sol.sigma, "ndofs": sol.ndofs,
                              "absorbed_check": sol.absorbed_check, "seconds": time.perf_counter() - t0})
    s1, s2 = out["meshes"][0]["sigma"], out["meshes"][1]["sigma"]
    out["change_db"] = float(10 * np.log10(s2 / s1))
    return out


def run(max_hours: float | None = None):
    air = Air()
    t_start = time.perf_counter()
    old, mesh_check, reused, provenance = {}, None, None, None
    if (RESULTS / f"{NAME}.json").exists():
        doc = read_result(NAME)
        if doc["inputs"].get("level4_options") == LEVEL4_OPTIONS:
            for c in doc["data"]["cases"]:
                for r in c["points"]:
                    if r.get("level4"):
                        old[(c["name"], round(r["f"], 6))] = r["level4"]
            mc = doc["data"].get("level4_mesh_check")
            if mc and mc.get("case") == MESH_CHECK_CASE and mc.get("box") == MESH_CHECK_BOX:
                mesh_check = mc
        # all points stored with the same inputs: reuse them and only finish what is missing
        same = _same_inputs(doc["inputs"])
        if same and all(r.get("level4") for c in doc["data"]["cases"] for r in c["points"]):
            reused = doc["data"]["cases"]
            provenance = doc["data"].get("points_from") or {
                "created_utc": doc["created_utc"], "source_sha256": doc["code_version"]["source_sha256"]}
    if reused is not None:
        cases = reused
        print("reusing all stored points", flush=True)
    else:
        cases = []
        for case in _cases():
            f3, s3 = _peak3(case, air)
            case["level3_peak_operator"] = {"f": f3, "sigma": s3}
            fs = [f3 * (1 - PEAK_STEP), f3, f3 * (1 + PEAK_STEP)] + list(BAND)
            pts = []
            for f in fs:
                k = 2 * np.pi * f / air.c0
                pts.append({"f": float(f), "kw": float(k * case["width"]),
                            "role": "peak" if f in fs[:3] else "band",
                            "level1": _level1(case, f, air), "level3": _level3(case, f, air),
                            "level3_walls_all": _level3(case, f, air, walls="all"),
                            "level4": old.get((case["name"], round(float(f), 6)))})
            case["points"] = pts
            cases.append(case)
            print(f"{case['name']}: level-3 peak {f3:.1f} Hz", flush=True)
        _save(cases, air, False)

    # level 4: peaks first, then the band
    order = [(c, r) for role in ("peak", "band") for c in cases for r in c["points"] if r["role"] == role]
    for case, r in order:
        if r["level4"] is None:
            if max_hours is not None and time.perf_counter() - t_start > 3600 * max_hours:
                break
            r["level4"] = _level4(case, r["f"], air)
            print(f"{case['name']} f={r['f']:.1f}: level 4 sigma={r['level4']['sigma']:.4e} "
                  f"level 3 {r['level3']['sigma']:.4e} ({r['level4']['seconds']:.0f} s)", flush=True)
        _finish(case)
        _save(cases, air, False, mesh_check, provenance)
    for case in cases:
        _finish(case)
    done = all(p["level4"] for c in cases for p in c["points"])
    _save(cases, air, False, mesh_check, provenance)
    if done and mesh_check is None:
        mesh_check = _mesh_check(cases, air)
        print(f"level-4 mesh check: {mesh_check['change_db']:+.4f} dB", flush=True)
    _save(cases, air, done and mesh_check is not None, mesh_check, provenance)


def _finish(case):
    """Peaks of levels 4, 3 and 1 from the three points around the level-3 peak."""
    pk = [r for r in case["points"] if r["role"] == "peak"]
    fs = [r["f"] for r in pk]
    f3, s3 = _parabola_peak(fs, [r["level3"]["sigma"] for r in pk])
    case["level3_peak"] = {"f": f3, "sigma": s3}
    if all(r["level4"] for r in pk):
        f4, s4 = _parabola_peak(fs, [r["level4"]["sigma"] for r in pk])
        case["level4_peak"] = {"f": f4, "sigma": s4}
    if case["kind"] == "slit":
        f1, s1 = _parabola_peak(fs, [r["level1"]["sigma"] for r in pk])
        case["level1_peak"] = {"f": f1, "sigma": s1}


# ---------------------------------------------------------------- resumable additions

def _partial(name):
    """(path, finished items) of results/<name>.partial.jsonl. A cut last line is dropped."""
    path = RESULTS / f"{name}.partial.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                key, value = json.loads(line)
                done[key] = value
            except ValueError:
                pass
        path.write_text("".join(json.dumps([k, v]) + "\n" for k, v in done.items()))
    return path, done


def _record(path, done, key, fun):
    """done[key], computed by fun() and appended to the partial file if it is new.

    A value with the key "skipped" is not stored, so a later run tries it again.
    """
    if key in done:
        return done[key]
    value = to_jsonable(fun())
    if isinstance(value, dict) and "skipped" in value:
        print(f"{key}: skipped", flush=True)
        return value
    done[key] = value
    with open(path, "a") as fh:
        fh.write(json.dumps([key, value]) + "\n")
    print(f"{key}: done", flush=True)
    return value


def _peak_mb() -> float:
    """Peak resident memory of this process (macOS reports bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run_extras():
    """Lossless 2 mm and lossy 4 mm slits at their peaks: levels 1, 3 and 4 at three points each."""
    air = Air()
    path, done = _partial(NAME)
    extras = []
    for spec in EXTRA_CASES:
        case = dict(spec)
        lossy = case["lossy"]
        f3, s3 = _record(path, done, f"{case['name']}:peak3", lambda: _peak3(case, air, lossy))
        case["level3_peak_operator"] = {"f": f3, "sigma": s3}
        pts = []
        for j, f in enumerate((f3 * (1 - PEAK_STEP), f3, f3 * (1 + PEAK_STEP))):
            def point(f=f):
                l4 = _level4(case, f, air, slip=not lossy)
                return {"f": float(f), "kw": float(air.k(f) * case["width"]), "role": "peak",
                        "level1": _level1(case, f, air, lossy), "level3": _level3(case, f, air, lossy),
                        "level4": {**l4, "walls": "no-slip, isothermal" if lossy else "slip, adiabatic"},
                        "peak_memory_mb": _peak_mb()}
            pts.append(_record(path, done, f"{case['name']}:point{j}", point))
        case["points"] = pts
        _finish(case)
        extras.append(case)
    doc = read_result(NAME)
    d = doc["data"]
    provenance = d.get("points_from") or {"created_utc": doc["created_utc"],
                                          "source_sha256": doc["code_version"]["source_sha256"]}
    _save(d["cases"], air, d["complete"], d.get("level4_mesh_check"), provenance, extras)
    path.unlink(missing_ok=True)
    for c in extras:
        print(c["name"], "level-4 peak", c.get("level4_peak"), flush=True)


def _refined(case, f, air, options):
    """Level 4 with extra options, or a 'skipped' record if the model is above MAX_UNKNOWNS."""
    opts = flns.Options(**{**LEVEL4_OPTIONS, **options})
    model = flns.FlnsModel(flns.layout_of(_geometry(case, opts.box), opts), f, air, opts)
    if model.N > MAX_UNKNOWNS and os.environ.get("GAP_FEM_LARGE", "") in ("", "0"):
        return {"skipped": f"{model.N} unknowns: above the memory budget (MAX_UNKNOWNS = {MAX_UNKNOWNS}); "
                           "set GAP_FEM_LARGE=1 to run it", "ndofs": model.N}
    del model
    return {**_level4(case, f, air, **options), "peak_memory_mb": _peak_mb()}


def run_refine():
    """The stored level-4 points that fail V9, solved again on finer meshes (a labelled refinement)."""
    air = Air()
    doc = read_result(NAME)
    if doc["inputs"].get("level4_options") != LEVEL4_OPTIONS:
        raise RuntimeError("the stored benchmark was made with other level-4 options")
    todo = [(c, r) for c in doc["data"]["cases"] for r in c["points"]
            if r.get("level4") and abs(r["level4"]["absorbed_check"]) > V9_LIMIT]
    path, done = _partial(REFINE_NAME)
    rows = []
    for case, r in todo:
        old = r["level4"]
        row = {"case": case["name"], "f": r["f"], "role": r["role"],
               "stored": {k: old[k] for k in ("sigma", "absorbed_check", "ndofs")}}
        for label, options in REFINEMENTS.items():
            key = f"{label}:{case['name']}:{r['f']:.6f}"
            new = _record(path, done, key, lambda: _refined(case, r["f"], air, options))
            if "skipped" not in new:
                new = {**new, "sigma_change_db": float(10 * np.log10(new["sigma"] / old["sigma"])),
                       "passes_V9": bool(abs(new["absorbed_check"]) <= V9_LIMIT)}
            row[label] = new
        rows.append(row)
    data = {"label": "mesh refinement of the level-4 points that fail the stored V9 energy check; "
                     "the stored V9 result in benchmark_flns.json is not changed",
            "v9_limit": V9_LIMIT, "refinements": REFINEMENTS, "points": rows,
            "benchmark_source": {"created_utc": doc["created_utc"],
                                 "source_sha256": doc["code_version"]["source_sha256"]}}
    inputs = {"refinements": REFINEMENTS, "level4_options": LEVEL4_OPTIONS, "incidence": "normal",
              "max_unknowns": MAX_UNKNOWNS,
              "selection": f"stored level-4 points with |absorbed_check| > {V9_LIMIT}"}
    write_result(REFINE_NAME, data, inputs, air)
    path.unlink(missing_ok=True)
    for row in rows:
        print(row["case"], round(row["f"], 1), "stored", row["stored"]["absorbed_check"],
              {k: row[k].get("absorbed_check", row[k].get("skipped")) for k in REFINEMENTS}, flush=True)


if __name__ == "__main__":
    {"extras": run_extras, "refine": run_refine}.get(sys.argv[1] if len(sys.argv) > 1 else "", run)()
