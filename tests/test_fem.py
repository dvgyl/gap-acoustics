"""Tests of the finite element levels 3 (SLNS) and 4 (full LNS).

V7   levels 1, 3 and 4 agree for the straight slit.
V9   energy balance (lossless, level 3) and absorbed power against the
     volume dissipation (lossy, level 4).
V10  halving the element size changes the resonance peak by less than 0.1 dB.
V11  the exterior method reproduces the impedance of a piston strip.
Other checks: the sign convention of the field functions, the drive (a
channel with no wall), PML against the exact operator, the mirror rule, and
the lossless resonance of a round hole.

Level-4 solves are slow. The level-3 against level-4 part of V7 reads
results/benchmark_flns.json (written by studies/benchmark_flns.py).

Run:        python -m unittest tests.test_fem
Slow tests: GAP_SLOW=1 python -m unittest tests.test_fem   (three live level-4 and mesh solves)
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from gap_acoustics import Air, HoleGap, SlitGap, channel, levels
from gap_acoustics.fem import flns, geometry, halfspace, slns

AIR = Air()
RESULTS = Path(__file__).resolve().parent.parent / "results"
SLOW = os.environ.get("GAP_SLOW", "") not in ("", "0")


def db(a, b):
    return 10.0 * np.log10(a / b)


class FieldFunctions(unittest.TestCase):
    def test_cross_section_averages_equal_one_minus_F(self):
        """Uniform slit: averages of Psi_v and Psi_h across the width are 1 - F(kappa_v), 1 - F(kappa_t)."""
        w, f = 0.5e-3, 1000.0
        m = slns.model(SlitGap.straight(w, 40e-3), f, AIR, lossy=True)
        xs = np.linspace(-w / 2, w / 2, 4001)
        probes = m.basis.probes(np.vstack([xs, np.full_like(xs, 20e-3)]))
        for psi, fld in ((m.psi_v, "v"), (m.psi_h, "t")):
            avg = np.trapezoid(probes @ psi, xs) / w
            ref = 1.0 - channel.F(w, f, AIR, field=fld)
            self.assertLess(abs(avg - ref) / abs(ref), 2e-3, (fld, avg, ref))


class Drive(unittest.TestCase):
    def test_channel_without_wall_transmits_everything(self):
        """A gap as wide as the box, slip side walls, lossless: sigma equals the width."""
        lay = geometry.open_channel_layout(2e-3, 40e-3, box=10e-3)
        for f in (1000.0, 3850.0):
            sol = slns.SlnsModel(lay, f, AIR, lossy=False).solve(0.0)
            self.assertAlmostEqual(sol.sigma / 2e-3, 1.0, delta=2e-4)

    @unittest.skipUnless(SLOW, "slow: set GAP_SLOW=1")
    def test_channel_without_wall_level4(self):
        """Level 4 with slip adiabatic walls: the blocked-field lift and load pass the whole wave."""
        lay = geometry.open_channel_layout(2e-3, 40e-3, box=10e-3)
        sol = flns.FlnsModel(lay, 3850.0, AIR, flns.Options(box=10e-3)).solve(slip=True)
        self.assertAlmostEqual(sol.sigma / 2e-3, 1.0, delta=1e-3)


class V9Energy(unittest.TestCase):
    def test_lossless_balance(self):
        """Lossless: extinction = scattered + transmitted, to 1e-8; no power lost in the gap."""
        gap = SlitGap.straight(1e-3, 40e-3)
        for method in ("pml", "operator"):
            for s in (0.0, 0.7):
                sol = slns.solve(gap, 3600.0, s, AIR, lossy=False, method=method)
                self.assertLess(abs(sol.balance), 1e-8, (method, s))
                self.assertLess(abs(sol.W_gap) / sol.W_ext, 1e-8, (method, s))
                self.assertGreater(sol.W_t, 0.0)

    def test_lossy_balance_level3(self):
        """Lossy: extinction = scattered + dissipated + transmitted, to 1e-8."""
        sol = slns.solve(SlitGap.straight(0.5e-3, 40e-3), 3600.0, 0.3, AIR, lossy=True)
        self.assertLess(abs(sol.balance), 1e-8)
        self.assertGreater(sol.W_gap, 0.0)

    @unittest.skipUnless(SLOW, "slow: set GAP_SLOW=1")
    def test_lossy_absorbed_power_level4_live(self):
        """Level 4, small case: flux in minus flux out of the gap equals the volume dissipation within 1 %."""
        sol = flns.solve(SlitGap.straight(0.5e-3, 40e-3), 3000.0, AIR, box=5e-3)
        self.assertLess(abs(sol.absorbed_check), 0.01)
        self.assertGreater(sol.W_gap, 0.0)

    @unittest.expectedFailure
    def test_lossy_absorbed_power_level4(self):
        """Level 4, every stored benchmark point: absorbed power equals the volume dissipation within 1 %.

        Known FAIL, kept as stored: 3 of 30 points are above 1 % (2.0, 1.6 and 1.08 %).
        test_refined_points_pass shows that finer meshes bring them inside the limit.
        """
        doc = _benchmark()
        checks = [r["level4"]["absorbed_check"] for case in doc["data"]["cases"]
                  for r in case["points"] if r.get("level4")]
        self.assertTrue(checks, "no level-4 points stored")
        self.assertLess(max(abs(c) for c in checks), 0.01, checks)

    def test_refined_points_pass(self):
        """The failing stored points, on finer meshes (results/benchmark_flns_refine.json), are within 1 %."""
        path = RESULTS / "benchmark_flns_refine.json"
        if not path.exists():
            self.skipTest("run: python -m studies.benchmark_flns refine")
        doc = json.loads(path.read_text())
        failing = {(c["name"], round(r["f"], 6)) for c in _benchmark()["data"]["cases"] for r in c["points"]
                   if r.get("level4") and abs(r["level4"]["absorbed_check"]) > 0.01}
        points = doc["data"]["points"]
        self.assertEqual({(p["case"], round(p["f"], 6)) for p in points}, failing)
        for p in points:
            runs = [v for k, v in p.items() if k.endswith("_halved") and "skipped" not in v]
            self.assertTrue(runs, p["case"])
            for v in runs:
                self.assertLess(abs(v["absorbed_check"]), 0.01, (p["case"], p["f"]))
                self.assertLess(abs(v["sigma_change_db"]), 0.01, (p["case"], p["f"]))


class V11Radiation(unittest.TestCase):
    def test_pml_piston_strip(self):
        """PML exterior: impedance of a uniform piston strip within 0.5 % (real and imaginary parts)."""
        for w, f, s in ((0.25e-3, 4000.0, 0.0), (2e-3, 4000.0, 0.9), (1e-3, 8000.0, 0.99), (1e-3, 1000.0, 0.5)):
            zf, ze = slns.piston_impedance(w, f, s, AIR)
            self.assertLess(abs(zf.real - ze.real) / ze.real, 5e-3, (w, f, s))
            self.assertLess(abs(zf.imag - ze.imag) / abs(ze.imag), 5e-3, (w, f, s))

    def test_operator_piston_strip(self):
        """Exact operator: the discrete operator of a split strip sums to the exact strip impedance."""
        w, f = 1e-3, 3000.0
        k = AIR.k(f)
        edges = np.linspace(-w / 2, w / 2, 21)
        G = halfspace.pair_integrals(k, edges[:-1], edges[1:])
        Z_split = AIR.rho0 * 2 * np.pi * f / (2 * w**2) * G.sum()
        Z_exact = halfspace.strip_impedance(k, w, AIR.rho0, 2 * np.pi * f)
        self.assertLess(abs(Z_split - Z_exact) / abs(Z_exact), 1e-6)
        # small k w: Z = omega rho0 / 2 + i (omega rho0 / pi) [ln(2 / (k w)) - gamma_E + 3/2]
        orw = AIR.rho0 * 2 * np.pi * f
        Z_asym = orw / 2 + 1j * orw / np.pi * (np.log(2 / (k * w)) - halfspace.EULER_GAMMA + 1.5)
        self.assertLess(abs(Z_exact - Z_asym) / abs(Z_exact), (k * w) ** 2)

    def test_auto_uses_operator_near_grazing(self):
        """At grazing incidence the PML fails V11; method 'auto' switches to the exact operator."""
        gap = SlitGap.straight(1e-3, 40e-3)
        self.assertIsInstance(slns.model(gap, 500.0, AIR, False, 0.99, method="auto"), slns.OperatorModel)
        self.assertNotIsInstance(slns.model(gap, 4000.0, AIR, False, 0.5, method="auto"), slns.OperatorModel)


class Methods(unittest.TestCase):
    def test_pml_equals_operator(self):
        """Lossy slit at oblique incidence: the two exterior methods agree within 0.02 dB."""
        gap = SlitGap.straight(1e-3, 40e-3)
        for f, s in ((2000.0, 0.6), (4400.0, 0.4)):
            a = slns.solve(gap, f, s, AIR, True, method="pml").sigma
            b = slns.solve(gap, f, s, AIR, True, method="operator").sigma
            self.assertLess(abs(db(a, b)), 0.02, (f, s))

    def test_mirror_rule_for_a_gap_at_the_floor(self):
        """Lossless: a gap of width w at a rigid floor has the sigma of a mid-wall gap of width 2w."""
        for f in (700.0, 3000.0):
            e = slns.solve(SlitGap.straight(1e-3, 40e-3, mount="edge"), f, 0.3, AIR, False, method="operator").sigma
            m = slns.solve(SlitGap.straight(2e-3, 40e-3), f, 0.3, AIR, False, method="operator").sigma
            self.assertLess(abs(e / m - 1.0), 1e-3, f)

    def test_hole_lossless_peak(self):
        """Round hole, axisymmetric, lossless: peak cross-section within 1 % of lambda^2 / (2 pi)."""
        hole = HoleGap(2e-3, 40e-3)
        f0 = AIR.c0 / (2 * (40e-3 + 2 * 0.82 * 2e-3))
        res = minimize_scalar(lambda f: -slns.solve(hole, f, 0.0, AIR, lossy=False).sigma,
                              bracket=(0.995 * f0, f0, 1.005 * f0), tol=1e-4)
        lam = AIR.c0 / res.x
        self.assertLess(abs(-res.fun / (lam**2 / (2 * np.pi)) - 1.0), 0.01)


def _peak(gap, method, lossy=True, **options):
    """Frequency and value of the first resonance peak of sigma at normal incidence (level 3)."""
    def neg_log(f):
        return -np.log(slns.solve(gap, f, 0.0, AIR, lossy, method=method, **options).sigma)

    f1 = AIR.c0 / (2 * (gap.depth + 2 * 0.6 * gap.width))
    scan = np.linspace(0.75 * f1, 1.05 * f1, 16)
    i = int(np.clip(np.argmin([neg_log(f) for f in scan]), 1, scan.size - 2))
    res = minimize_scalar(neg_log, bracket=(scan[i - 1], scan[i], scan[i + 1]), tol=1e-4)
    return res.x, float(np.exp(-res.fun))


class V10Convergence(unittest.TestCase):
    @unittest.skipUnless(SLOW, "slow: set GAP_SLOW=1")
    def test_halved_mesh_changes_peak_by_less_than_0p1_dB(self):
        """Level 3, lossy 0.5 mm slit: the peak changes by less than 0.1 dB when every element is halved."""
        gap = SlitGap.straight(0.5e-3, 40e-3)
        f, _ = _peak(gap, "operator")
        for method in ("operator", "pml"):
            a = slns.solve(gap, f, 0.0, AIR, True, method=method).sigma
            b = slns.solve(gap, f, 0.0, AIR, True, method=method, refine=2.0).sigma
            self.assertLess(abs(db(a, b)), 0.1, (method, db(a, b)))

    def test_level4_halved_mesh(self):
        """Level 4 (stored by the benchmark): the peak changes by less than 0.1 dB with every element halved."""
        check = _benchmark()["data"].get("level4_mesh_check")
        if not check:
            self.skipTest("the benchmark has not run the level-4 mesh check yet")
        self.assertLess(abs(check["change_db"]), 0.1, check)


def _benchmark():
    path = RESULTS / "benchmark_flns.json"
    if not path.exists():
        raise unittest.SkipTest("results/benchmark_flns.json is missing; run python -m studies benchmark_flns")
    with open(path) as fh:
        return json.load(fh)


class V7Levels(unittest.TestCase):
    def test_level1_against_level3(self):
        """Level 1 within 0.5 dB of level 3 for k w < 0.3 (straight slits, normal incidence)."""
        fs = (800.0, 2500.0, 3700.0, 3850.0, 6000.0)
        for w in (0.25e-3, 1e-3, 2e-3):
            gap = SlitGap.straight(w, 40e-3)
            for f in fs:
                if AIR.k(f) * w >= 0.3:
                    continue
                s1 = levels.sigma(gap, f, 0.0, AIR, True, level="tl")
                s3 = slns.solve(gap, f, 0.0, AIR, True, method="operator").sigma
                self.assertLess(abs(db(s1, s3)), 0.5, (w, f))

    def test_stored_benchmark(self):
        """Stored benchmark: level 3 within 0.3 dB of level 4, level 1 within 0.5 dB of level 3."""
        doc = _benchmark()
        n = 0
        for case in doc["data"]["cases"]:
            for r in case["points"]:
                if not r.get("level4"):
                    continue
                n += 1
                self.assertLess(abs(db(r["level3"]["sigma"], r["level4"]["sigma"])), 0.3, (case["name"], r["f"]))
                if case["kind"] == "slit" and r["kw"] < 0.3:
                    self.assertLess(abs(db(r["level1"]["sigma"], r["level3"]["sigma"])), 0.5, (case["name"], r["f"]))
        self.assertGreater(n, 0)

    def test_stored_level3_matches_current_code(self):
        """The stored level-3 values equal a fresh computation (the file is not stale)."""
        doc = _benchmark()
        case = doc["data"]["cases"][0]
        r = case["points"][0]
        gap = SlitGap.straight(case["width"], case["depth"])
        s3 = slns.solve(gap, r["f"], 0.0, AIR, True, **doc["inputs"]["level3_options"]).sigma
        self.assertLess(abs(db(s3, r["level3"]["sigma"])), 1e-3)


if __name__ == "__main__":
    unittest.main()
