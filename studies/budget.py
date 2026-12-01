"""The decibel budget of side treatments (claim C9), level 1.

For one direction of incidence, a side cavity (groove, comb, pocket) that keeps
the flow resistance r and the mouth widths of a gap obeys

    integral of IL d(lambda) over the whole axis = B = (20 / ln 10) pi^2 c0 tau_0,
    tau_0 = sum over cavities of C_i R_i (r - R_i) / r      (C_i isothermal).

Tests (criteria fixed before the run):
  T1  lossless model: |integral| < 0.5% of the gross gain, 30 random designs.
  T2  lossy model: |integral - B| < 1% of B + 0.5% of the gross gain, same designs.
  T3  tau_0 from the phase of h at 1e-4 Hz against the sum formula, within 1%,
      for every design with 2 or more cavities and 3 stepped-gap cases.
  T4  diffuse field, 20 Hz to 60 kHz: integral <= B + 0.05 dB m for 10 designs in the
      friction regime (|IL| lambda-weighted angle spread of the bare gap <= 1 dB).
      The resonant counterexample (a segmented 0.4 x 22 mm groove tuned to f_1 in a
      2 mm gap) is stored as a finding.
  T5  continuous groove, lossless model at 1 Hz: compliance ratio C(s) / C(0)
      against 1 - s^2 within 0.1% at s = 0.3, 0.6, 0.8.

Also: the door comb of results/door_outcome.json (C40, 40 grooves) at one angle
in real air (gross gain, loss, total, B) and its diffuse integral from 20 Hz to
60 kHz; the band table and IL curves of the 16-groove comb (figure F16), the
integral against B for all designs (figure F17), the duct value (C9e), the
part of B in the audio band (20 Hz to 20 kHz), and two extra cases with an
equal r: a series mass (tau_0 gains Delta L / r) and a land moved along the gap.

The design lists come from fixed seeds and are written into the result file.
The run is resumable: each finished item goes to results/budget.partial.jsonl.

Writes results/budget.json.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import optimize

from gap_acoustics import Air, Branch, Segment, SlitGap, bands, laws, network
from gap_acoustics import budget as bd
from gap_acoustics.incidence import transfer_admittance
from studies import RESULTS, code_version, to_jsonable, write_result

NAME = "budget"
SEED_DESIGNS = 20261130
SEED_FRICTION = 20261131
N_DESIGNS = 30
N_FRICTION_CANDIDATES = 30
N_FRICTION = 10
S_VALUES = (0.0, 0.5, 0.8)

DESIGN_RANGES = {
    "gap_width_m": (0.1e-3, 3e-3, "log-uniform"),
    "gap_depth_m": (20e-3, 60e-3, "uniform"),
    "branches": (1, 3, "integer"),
    "branch_width_m": (0.1e-3, 4e-3, "log-uniform"),
    "branch_depth_m": (5e-3, 30e-3, "uniform"),
    "branch_position": (0.2, 0.8, "uniform"),
    "comb": "probability 0.5 of a spaced comb of 2 to 6 grooves, septum uniform 0.1 to 1 mm; else one groove",
    "s": "S_VALUES[i % 3]",
    "continuous": "(i // 3) % 2 == 0 (continuous grooves) else cells",
}
FRICTION_RANGES = dict(DESIGN_RANGES, gap_width_m=(0.03e-3, 0.1e-3, "log-uniform"),
                       gap_depth_m=(12e-3, 40e-3, "uniform"), s="diffuse field",
                       continuous="i % 2 == 0 (continuous grooves) else cells")

GRID = {"f_min": 1e-2, "f_max": 3e7, "n": 400001}         # T1, T2
DIFFUSE = {"f_min": 20.0, "f_max": 60e3, "n": 1500, "rtol": 3e-4, "n_angles": 64}
FRICTION_SPREAD_DB = 1.0
TAU_F = (1e-4, 1e-3)                                      # Hz, for the phase slope of h

T1_REL = 0.005
T2_REL_B, T2_REL_GAIN = 0.01, 0.005
T3_REL = 0.01
T4_MARGIN = 0.05
T5_REL = 0.001


# ---------------------------------------------------------------- designs

def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _fits(brs, depth):
    """True if every branch lies inside the gap and no two branches overlap (physical extents)."""
    spans = []
    for b in brs:
        ext = b["width"] if b["count"] == 1 else (b["count"] - 1) * b["pitch"] + b["width"]
        zc = b["position"] * depth
        spans.append((zc - ext / 2.0, zc + ext / 2.0))
    spans.sort()
    if spans[0][0] < 0.0 or spans[-1][1] > depth:
        return False
    return all(a[1] < b[0] for a, b in zip(spans, spans[1:]))


def _draw(rng, ranges, continuous):
    w = _loguniform(rng, *ranges["gap_width_m"][:2])
    d = float(rng.uniform(*ranges["gap_depth_m"][:2]))
    nb = int(rng.integers(1, 4))
    for _ in range(10000):
        brs = []
        for _ in range(nb):
            b = _loguniform(rng, *ranges["branch_width_m"][:2])
            h = float(rng.uniform(*ranges["branch_depth_m"][:2]))
            pos = float(rng.uniform(*ranges["branch_position"][:2]))
            if rng.random() < 0.5:
                count, pitch = 1, None
            else:
                count, pitch = int(rng.integers(2, 7)), b + float(rng.uniform(0.1e-3, 1e-3))
            brs.append({"width": b, "depth": h, "count": count, "position": pos, "pitch": pitch,
                        "continuous": continuous})
        if _fits(brs, d):
            return {"width": w, "depth": d, "branches": brs}
    raise RuntimeError("no design fits")


def design_list():
    rng = np.random.default_rng(SEED_DESIGNS)
    out = []
    for i in range(N_DESIGNS):
        spec = _draw(rng, DESIGN_RANGES, (i // 3) % 2 == 0)
        out.append({"id": i, "s": S_VALUES[i % 3], **spec})
    return out


def friction_candidates():
    rng = np.random.default_rng(SEED_FRICTION)
    return [{"id": i, **_draw(rng, FRICTION_RANGES, i % 2 == 0)} for i in range(N_FRICTION_CANDIDATES)]


def build(spec) -> SlitGap:
    brs = tuple(Branch(b["width"], b["depth"], count=b["count"], position=b["position"],
                       continuous=b["continuous"], pitch=b["pitch"]) for b in spec["branches"])
    return SlitGap.straight(spec["width"], spec["depth"], branches=brs)


COMB = {"width": 2e-3, "depth": 40e-3,
        "branches": [{"width": 0.15e-3, "depth": 22e-3, "count": 16, "position": 0.5, "pitch": 0.3e-3,
                      "continuous": True}]}
COMB_GROUPS = ((50, 2000), (2500, 5000), (6300, 20000))   # nominal third-octave bands
COUNTEREXAMPLE = {"width": 2e-3, "depth": 40e-3,
                  "branches": [{"width": 0.4e-3, "depth": 22e-3, "count": 1, "position": 0.5, "pitch": None,
                                "continuous": False}]}
POCKET_NARROW = {"width": 0.05e-3, "depth": 24e-3,
             "branches": [{"width": 4e-3, "depth": 10e-3, "count": 1, "position": 0.5, "pitch": None,
                           "continuous": True}]}


def stepped_cases():
    """T3: cavities in a gap with a narrow land (the R_i are not linear in z)."""
    land = (Segment(2e-3, 25e-3), Segment(0.3e-3, 12e-3), Segment(2e-3, 15e-3))
    two = SlitGap(land, branches=(Branch(2e-3, 10e-3, position=0.3), Branch(1e-3, 8e-3, position=0.55)))
    three = SlitGap(land, branches=(Branch(2e-3, 10e-3, position=0.2), Branch(0.5e-3, 6e-3, position=0.55),
                                    Branch(1e-3, 12e-3, position=0.85, continuous=False)))
    comb = SlitGap((Segment(0.5e-3, 20e-3), Segment(0.2e-3, 10e-3), Segment(0.5e-3, 20e-3)),
                   branches=(Branch(0.3e-3, 15e-3, count=5, pitch=0.8e-3, position=0.2),
                             Branch(3e-3, 20e-3, position=0.75)))
    return {"stepped_two": two, "stepped_three": three, "stepped_comb_and_pocket": comb}


def equal_r_cases():
    """Extra cases with the same r, mouths and depth: a series mass, and a land moved along the gap."""
    ref_j = SlitGap.straight(0.3e-3, 40e-3)
    mass = SlitGap((Segment(0.3e-3, 20e-3), Segment(0.3e-3, 20e-3)), junctions=(2e-3,))
    ref_l = SlitGap((Segment(2e-3, 15e-3), Segment(0.3e-3, 10e-3), Segment(2e-3, 15e-3)))
    moved = SlitGap((Segment(2e-3, 5e-3), Segment(0.3e-3, 10e-3), Segment(2e-3, 25e-3)))
    return {"series_mass_2mm": (mass, ref_j), "land_moved": (moved, ref_l)}


# ---------------------------------------------------------------- one item each

def tau_numeric(gap, ref, s, air):
    """tau_0 from the phase of h = Y21(gap) / Y21(ref) at the frequencies TAU_F."""
    out = []
    for f in TAU_F:
        h = transfer_admittance(gap, f, s, air, True)[0] / transfer_admittance(ref, f, s, air, True)[0]
        out.append(float(-np.angle(h) / (2.0 * np.pi * f)))
    return out


def design_item(spec, air):
    gap = build(spec)
    s = spec["s"]
    lossless = bd.il_integral(gap, None, s, False, air, **GRID)
    lossy = bd.il_integral(gap, None, s, True, air, **GRID)
    tau_f = bd.elmore_delay(gap, None, air)
    tau_n = tau_numeric(gap, bd._bare(gap), s, air)
    share = bd.audio_band_share(gap, None, s, air)
    n_cav = len(bd.cavities(gap, air))
    return {
        "id": spec["id"], "s": s, "n_cavities": n_cav,
        "r": bd.flow_resistance(gap, air), "tau_0": tau_f, "tau_numeric": tau_n,
        "tau_rel_error": tau_n[0] / tau_f - 1.0,
        "B": lossy.budget, "lossless": lossless.as_dict(), "lossy": lossy.as_dict(),
        "T1_error": abs(lossless.total) / lossless.gain,
        "T2_error": abs(lossy.total - lossy.budget), "T2_tolerance": T2_REL_B * lossy.budget + T2_REL_GAIN * lossy.gain,
        "audio": share,
    }


def stepped_item(gap, air):
    tau_f = bd.elmore_delay(gap, None, air)
    tau_n = tau_numeric(gap, bd._bare(gap), 0.3, air)
    res = bd.il_integral(gap, None, 0.3, True, air, **GRID)
    return {"tau_0": tau_f, "tau_numeric": tau_n, "tau_rel_error": tau_n[0] / tau_f - 1.0,
            "n_cavities": len(bd.cavities(gap, air)), "s": 0.3, "lossy": res.as_dict()}


def equal_r_item(gap, ref, air):
    tau_f = bd.elmore_delay(gap, ref, air)
    tau_n = tau_numeric(gap, ref, 0.0, air)
    res = bd.il_integral(gap, ref, 0.0, True, air, **GRID)
    dL = bd.series_inertance(gap, air) - bd.series_inertance(ref, air)
    return {"tau_0": tau_f, "tau_numeric": tau_n, "tau_rel_error": tau_n[0] / tau_f - 1.0,
            "delta_L": dL, "delta_L_over_r": dL / bd.flow_resistance(ref, air),
            "r": bd.flow_resistance(ref, air), "lossy": res.as_dict(),
            "rel_error_vs_B": res.total / res.budget - 1.0}


def comb_item(air):
    gap = build(COMB)
    fc = bands.centres(50, 20000)
    lo, hi = fc * 10 ** -0.05, fc * 10 ** 0.05
    edges = sorted(set(np.round(np.concatenate([lo, hi]), 9)))
    res = bd.il_integral(gap, None, 0.0, True, air, edges=edges, **GRID)
    lossless = bd.il_integral(gap, None, 0.0, False, air, **GRID)
    pts = bands.band_points(fc, 101)
    yb = transfer_admittance(bd._bare(gap), pts.ravel(), 0.0, air, True)[0].reshape(pts.shape)
    yt = transfer_admittance(gap, pts.ravel(), 0.0, air, True)[0].reshape(pts.shape)
    il_band = 10.0 * np.log10(np.mean(np.abs(yb) ** 2, axis=1) / np.mean(np.abs(yt) ** 2, axis=1))
    parts = res.parts                                     # below, band 1, ..., band n, above
    band_int = [p["total"] for p in parts[1:-1]]
    table = [{"nominal_hz": float(nom), "centre_hz": float(c), "il_db": float(i), "integral_db_m": float(b)}
             for nom, c, i, b in zip(bands.nominal(50, 20000), fc, il_band, band_int)]
    runs, start = [], 0
    for k in range(1, len(table) + 1):
        if k == len(table) or np.sign(table[k]["integral_db_m"]) != np.sign(table[start]["integral_db_m"]):
            runs.append({"from_band_hz": table[start]["nominal_hz"], "to_band_hz": table[k - 1]["nominal_hz"],
                         "integral_db_m": float(sum(t["integral_db_m"] for t in table[start:k]))})
            start = k
    groups = [{"from_band_hz": lo, "to_band_hz": hi,
               "integral_db_m": float(sum(t["integral_db_m"] for t in table if lo <= t["nominal_hz"] <= hi))}
              for lo, hi in COMB_GROUPS]
    f = np.exp(np.linspace(np.log(20.0), np.log(200e3), 3000))
    curve_lossy = bd.insertion_loss(gap, None, f, 0.0, air, True)
    curve_lossless = bd.insertion_loss(gap, None, f, 0.0, air, False)
    win = lambda il: {"gain": bd.wavelength_integral(f, np.clip(il, 0, None), air),
                      "loss": bd.wavelength_integral(f, np.clip(il, None, 0), air)}
    return {
        "lossy": {k: v for k, v in res.as_dict().items() if k != "parts"},
        "lossless": {k: v for k, v in lossless.as_dict().items() if k != "parts"},
        "below_lowest_band_db_m": parts[0]["total"], "above_highest_band_db_m": parts[-1]["total"],
        "band_table": table, "sign_runs": runs, "band_groups": groups,
        "F16": {"f_hz": f, "wavelength_m": air.c0 / f, "il_lossy_db": curve_lossy, "il_lossless_db": curve_lossless,
                "window_hz": [20.0, 200e3], "window_lossy": win(curve_lossy), "window_lossless": win(curve_lossless)},
    }


def door_comb_spec():
    """The door comb of results/door_outcome.json (best_comb) in the gap of results/groove.json."""
    with open(RESULTS / "door_outcome.json") as fh:
        c = json.load(fh)["data"]["best_comb"]
    with open(RESULTS / "groove.json") as fh:
        g = json.load(fh)["data"]["gap"]
    return {"name": c["name"], "width": g["width_m"], "depth": g["depth_m"],
            "branches": [{"width": c["width_m"], "depth": c["depth_m"], "count": c["count"], "position": c["position"],
                          "pitch": c["pitch_m"], "continuous": c["continuous"]}]}


def door_comb_item(spec, air):
    """One-angle (normal incidence) real-air budget and the diffuse integral of the door comb."""
    gap = build(spec)
    one = bd.il_integral(gap, None, 0.0, True, air, **GRID)
    d = bd.diffuse_il_integral(gap, None, air, True, DIFFUSE["f_min"], DIFFUSE["f_max"], DIFFUSE["n"], DIFFUSE["rtol"])
    sw, smax = _weighted_spread(gap, air)
    return {"one_angle": {k: v for k, v in one.as_dict().items() if k != "parts"}, "B": one.budget,
            "diffuse": d, "diffuse_over_B": d["total"] / one.budget, "weighted_spread_db": sw, "max_spread_db": smax,
            "friction_regime": sw <= FRICTION_SPREAD_DB}


def duct_item(air):
    gap = build(COMB)
    out = {}
    for lossy in (False, True):
        wall = bd.il_integral(gap, None, 0.0, lossy, air, **GRID)
        duct = bd.il_integral(gap, None, 0.0, lossy, air, termination="duct", **GRID)
        out["lossy" if lossy else "lossless"] = {
            "wall_integral": wall.total, "wall_B": wall.budget,
            "duct_integral": duct.total, "duct_B": duct.budget, "duct_gain": duct.gain, "duct_loss": duct.loss}
    vol = sum(b["count"] * b["width"] * b["depth"] for b in COMB["branches"])
    out["C9e_formula_db_m"] = float(bd.DB_PER_NEPER * np.pi**2 * air.gamma * vol / (2.0 * COMB["width"]))
    out["C9e_formula"] = "(20 / ln 10) pi^2 gamma V / (2 w)"
    return out


def compliance_item(air):
    """T5, and the isothermal and adiabatic regimes of the groove compliance."""
    groove = Branch(2e-3, 22e-3)
    t5 = []
    c0 = float(bd.branch_compliance(groove, 2e-3, 1.0, 0.0, air, False))
    for s in (0.3, 0.6, 0.8):
        ratio = float(bd.branch_compliance(groove, 2e-3, 1.0, s, air, False)) / c0
        t5.append({"s": s, "ratio": ratio, "one_minus_s2": 1 - s * s, "rel_error": ratio / (1 - s * s) - 1.0})
    freqs = [1e-3, 1e-1, 1.0, 10.0, 20.0, 100.0, 1000.0]
    regimes = {}
    for name, br, w in (("groove_2x22mm_in_2mm_gap", groove, 2e-3),
                        ("pocket_4x10mm_in_0.05mm_gap", Branch(4e-3, 10e-3), 0.05e-3)):
        c_ad = br.width * br.depth / (air.rho0 * air.c0**2)
        c_s0 = bd.branch_compliance(br, w, freqs, 0.0, air, True)
        c_s6 = bd.branch_compliance(br, w, freqs, 0.6, air, True)
        regimes[name] = {"f_hz": freqs, "C_over_C_adiabatic_s0": c_s0 / c_ad,
                         "ratio_s0.6_over_s0": c_s6 / c_s0, "one_minus_s2": 0.64}
    return {"T5_lossless_1Hz": t5, "lossy_regimes": regimes}


def pocket_item(air):
    gap = build(POCKET_NARROW)
    return {"s0.6": bd.audio_band_share(gap, None, 0.6, air), "s0": bd.audio_band_share(gap, None, 0.0, air),
            "f_c_isothermal_hz_s0.6": 1.0 / (2 * np.pi * bd.elmore_delay(gap, None, air))}


def _weighted_spread(gap, air):
    f = np.exp(np.linspace(np.log(DIFFUSE["f_min"]), np.log(DIFFUSE["f_max"]), DIFFUSE["n"] // 5))
    il0 = bd.insertion_loss(gap, None, f, 0.0, air, True)
    sp = bd.angle_spread_db(bd._bare(gap), f, air, True)
    wt = np.abs(il0) * air.c0 / f
    return float(np.trapezoid(wt * sp, np.log(f)) / np.trapezoid(wt, np.log(f))), float(sp.max())


def diffuse_item(spec, air):
    gap = build(spec)
    sw, smax = _weighted_spread(gap, air)
    d = bd.diffuse_il_integral(gap, None, air, True, DIFFUSE["f_min"], DIFFUSE["f_max"], DIFFUSE["n"], DIFFUSE["rtol"])
    m = bd.angle_mean_il_integral(gap, None, air, True, DIFFUSE["f_min"], DIFFUSE["f_max"], DIFFUSE["n"],
                                  DIFFUSE["n_angles"])
    B = bd.budget_db_m(gap, None, air)
    return {"weighted_spread_db": sw, "max_spread_db": smax, "friction_regime": sw <= FRICTION_SPREAD_DB,
            "B": B, "diffuse": d, "angle_mean_one_angle": m, "excess_over_B": d["total"] - B}


def counterexample_item(air):
    out = diffuse_item(COUNTEREXAMPLE, air)
    br = COUNTEREXAMPLE["branches"][0]
    delta = network.groove_end_correction(br["width"], COUNTEREXAMPLE["width"], None)
    k = lambda f: float(air.k(f))
    g = lambda f: 1.0 - k(f) * delta * np.tan(k(f) * br["depth"])
    f_hi = air.c0 / (4.0 * br["depth"]) * 0.999999
    out["groove_resonance_hz"] = optimize.brentq(g, f_hi * 0.5, f_hi)
    out["gap_f1_hz_lossless"] = laws.resonance_frequency(COUNTEREXAMPLE["width"], COUNTEREXAMPLE["depth"], 1, air, False)
    out["gap_f1_hz_lossy"] = laws.resonance_frequency(COUNTEREXAMPLE["width"], COUNTEREXAMPLE["depth"], 1, air, True)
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


# ---------------------------------------------------------------- run

def _test(name, claim, criterion, cases, passed):
    return {"test": name, "claim": claim, "criterion": criterion, "passed": bool(passed), "cases": cases}


def run():
    air = Air()
    designs = design_list()
    candidates = friction_candidates()
    inputs = {
        "seeds": {"designs": SEED_DESIGNS, "friction_candidates": SEED_FRICTION},
        "design_ranges": DESIGN_RANGES, "friction_ranges": FRICTION_RANGES,
        "designs": designs, "friction_candidates": candidates,
        "comb": COMB, "counterexample": COUNTEREXAMPLE, "pocket_narrow_gap": POCKET_NARROW,
        "door_comb": door_comb_spec(),
        "grid_T1_T2": GRID, "diffuse": DIFFUSE, "friction_rule": f"|IL| lambda-weighted angle spread of the bare "
        f"gap <= {FRICTION_SPREAD_DB} dB (normal-incidence IL, 20 Hz to 60 kHz, s = 0 to 0.99); "
        f"T4 uses the first {N_FRICTION} candidates that meet it",
        "tau_phase_frequencies_hz": TAU_F,
        "criteria": {"T1": T1_REL, "T2": [T2_REL_B, T2_REL_GAIN], "T3": T3_REL, "T4_db_m": T4_MARGIN, "T5": T5_REL},
    }
    h = hashlib.sha256(json.dumps(to_jsonable(inputs), sort_keys=True).encode())
    h.update(code_version()["source_sha256"].encode())
    h.update(Path(__file__).read_bytes())
    store = Partial(RESULTS / f"{NAME}.partial.jsonl", h.hexdigest())

    rows = [store.get(f"design:{d['id']}", lambda d=d: design_item(d, air)) for d in designs]
    stepped = {k: store.get(f"stepped:{k}", lambda g=g: stepped_item(g, air)) for k, g in stepped_cases().items()}
    extra = {k: store.get(f"equal_r:{k}", lambda p=p: equal_r_item(*p, air)) for k, p in equal_r_cases().items()}
    comb = store.get("comb", lambda: comb_item(air))
    duct = store.get("duct", lambda: duct_item(air))
    compl = store.get("compliance", lambda: compliance_item(air))
    pocket = store.get("pocket_narrow_gap", lambda: pocket_item(air))
    diff = [dict(id=c["id"], **store.get(f"friction:{c['id']}", lambda c=c: diffuse_item(c, air))) for c in candidates]
    counter = store.get("counterexample", lambda: counterexample_item(air))
    door_comb = store.get("door_comb", lambda: door_comb_item(inputs["door_comb"], air))

    # ---- tests
    t1 = [{"id": r["id"], "integral": r["lossless"]["total"], "gross_gain": r["lossless"]["gain"],
           "ratio": r["T1_error"]} for r in rows]
    t2 = [{"id": r["id"], "integral": r["lossy"]["total"], "B": r["B"], "gross_gain": r["lossy"]["gain"],
           "error": r["T2_error"], "tolerance": r["T2_tolerance"]} for r in rows]
    t3 = [{"case": f"design {r['id']}", "n_cavities": r["n_cavities"], "rel_error": r["tau_rel_error"]}
          for r in rows if r["n_cavities"] >= 2]
    t3 += [{"case": k, "n_cavities": v["n_cavities"], "rel_error": v["tau_rel_error"]} for k, v in stepped.items()]
    friction = [d for d in diff if d["friction_regime"]][:N_FRICTION]
    t4 = [{"id": d["id"], "diffuse": d["diffuse"]["total"], "B": d["B"], "excess": d["excess_over_B"],
           "weighted_spread_db": d["weighted_spread_db"]} for d in friction]
    t5 = compl["T5_lossless_1Hz"]
    tests = {
        "T1": _test("T1", "C9a", f"|integral| < {T1_REL:.1%} of the gross gain, lossless", t1,
                    all(c["ratio"] < T1_REL for c in t1)),
        "T2": _test("T2", "C9b", "|integral - B| < 1% of B + 0.5% of the gross gain, lossy", t2,
                    all(c["error"] < c["tolerance"] for c in t2)),
        "T3": _test("T3", "C9b", f"|tau_0 (phase) / tau_0 (sum) - 1| < {T3_REL:.0%}", t3,
                    all(abs(c["rel_error"]) < T3_REL for c in t3)),
        "T4": _test("T4", "C9, diffuse field, friction regime only", f"diffuse integral <= B + {T4_MARGIN} dB m",
                    t4, len(t4) == N_FRICTION and all(c["excess"] <= T4_MARGIN for c in t4)),
        "T5": _test("T5", "C10c", f"|ratio / (1 - s^2) - 1| < {T5_REL:.1%}, lossless, 1 Hz", t5,
                    all(abs(c["rel_error"]) < T5_REL for c in t5)),
    }
    for t in tests.values():
        t["n_cases"] = len(t["cases"])
    tests["T1"]["worst"] = max(c["ratio"] for c in t1)
    tests["T2"]["worst_error_over_tolerance"] = max(c["error"] / c["tolerance"] for c in t2)
    tests["T3"]["worst"] = max(abs(c["rel_error"]) for c in t3)
    tests["T4"]["worst_excess"] = max(c["excess"] for c in t4) if t4 else None
    tests["T5"]["worst"] = max(abs(c["rel_error"]) for c in t5)

    # in_band / B means something only where B is most of the IL (a small loss area)
    gain_only = [r for r in rows if -r["lossy"]["loss"] < 0.1 * r["lossy"]["gain"]]
    shares = [r["audio"]["share_in_band"] for r in gain_only]
    data = {
        "tests": tests,
        "designs": rows,
        "F17": {"id": [r["id"] for r in rows], "B": [r["B"] for r in rows],
                "integral_lossy": [r["lossy"]["total"] for r in rows],
                "gross_gain_lossy": [r["lossy"]["gain"] for r in rows],
                "integral_lossless": [r["lossless"]["total"] for r in rows],
                "gross_gain_lossless": [r["lossless"]["gain"] for r in rows]},
        "stepped": stepped,
        "equal_r": extra,
        "comb": comb,
        "door_comb": door_comb,
        "duct_C9e": duct,
        "compliance": compl,
        "audio_band": {"pocket_narrow_gap": pocket,
                       "designs_share_in_band": {
                           "rule": "designs whose loss area is below 10% of their gain area (lossy, full axis)",
                           "ids": [r["id"] for r in gain_only], "min": min(shares),
                           "median": float(np.median(shares)), "max": max(shares)}},
        "diffuse": {"candidates": diff, "T4_ids": [d["id"] for d in friction],
                    "resonant_counterexample": counter,
                    "resonant_counterexample_keys": {
                        "total_db_m": counter["diffuse"]["total"], "B_db_m": counter["B"],
                        "gross_gain_db_m": counter["diffuse"]["gain"],
                        "factor_total_over_B": counter["diffuse"]["total"] / counter["B"],
                        "excess_over_gross_gain": counter["excess_over_B"] / counter["diffuse"]["gain"]},
                    "finding": "Outside the friction regime the diffuse integral can exceed B: the counterexample "
                               "gives diffuse_total > B, and also above the angle mean of the one-angle integrals."},
    }
    write_result(NAME, data, inputs, air)
    store.remove()
    for k, t in tests.items():
        print(f"{k}: {'pass' if t['passed'] else 'FAIL'} ({t['n_cases']} cases)")
    c = comb["lossy"]
    print(f"comb, real air: gain {c['gain']:+.4f}  loss {c['loss']:+.4f}  total {c['total']:+.5f}  B {c['budget']:.5f} dB m")
    print(f"counterexample: diffuse {counter['diffuse']['total']:+.4f}  B {counter['B']:.4f} dB m")
    o, d = door_comb["one_angle"], door_comb["diffuse"]
    print(f"door comb, one angle: gain {o['gain']:+.4f}  loss {o['loss']:+.4f}  total {o['total']:+.5f}  "
          f"B {o['budget']:.5f} dB m; diffuse {d['total']:+.4f} (gain {d['gain']:+.3f}, loss {d['loss']:+.3f}) dB m")


if __name__ == "__main__":
    run()
