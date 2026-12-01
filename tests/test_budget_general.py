"""Tests of the general decibel budget (gap_acoustics.budget_general).

Run from the project folder:  python -m unittest tests.test_budget_general
The full tests T27 to T29 run in the study:  python -m studies budget_general
"""
from __future__ import annotations

import json
import unittest
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

from gap_acoustics import Air, Branch, HoleGap, Segment, SlitGap, radiation
from gap_acoustics import budget as bd
from gap_acoustics import budget_general as bg
from gap_acoustics.incidence import transfer_admittance

AIR = Air()
RESULT = Path(__file__).resolve().parent.parent / "results" / "budget_general.json"

GROOVE = SlitGap.straight(2e-3, 40e-3, branches=(Branch(2e-3, 22e-3),))          # the slit of F22(a)
COMB = SlitGap.straight(2e-3, 40e-3, branches=(Branch(0.15e-3, 22e-3, count=16, pitch=0.3e-3),))
STEPPED = SlitGap((Segment(1e-3, 20e-3), Segment(0.3e-3, 10e-3), Segment(1e-3, 10e-3)),
                  branches=(Branch(1e-3, 10e-3, position=0.3), Branch(0.5e-3, 8e-3, count=3, pitch=1e-3, position=0.8)))
HOLE = bg.TubeHole(HoleGap(0.5e-3, 40e-3), (bg.SideTube(2e-3, 20e-3, 0.3, 2), bg.SideTube(1e-3, 30e-3, 0.7)))
PATHS = bg.Paths((SlitGap.straight(0.5e-3, 40e-3), SlitGap.straight(1e-3, 90e-3)), 2e-3)


def tau_phase(gap, ref, f, area=None, sx=0.0, lossy=True):
    """-arg(h) / omega at one low frequency: the delay of the full level-1 model."""
    m = bg.mouth_impedances(gap, np.array([f]), area=area, sx=sx, air=AIR)
    h = bg.loaded_y21(gap, [f], m, 0.0, AIR, lossy) / bg.loaded_y21(ref, [f], m, 0.0, AIR, lossy)
    return float(-np.angle(h[0]) / (2.0 * np.pi * f))


class ClosedForms(unittest.TestCase):
    def test_prefactors(self):
        self.assertAlmostEqual(bg.prefactor_db_m(AIR, True), 60.0, delta=0.05)
        self.assertAlmostEqual(bg.prefactor_db_m(AIR, False), 42.9, delta=0.05)
        self.assertAlmostEqual(bg.prefactor_db_m(AIR, True) / bg.prefactor_db_m(AIR, False), AIR.gamma, places=12)

    def test_one_cavity_at_equal_resistance(self):
        V, r, A = 44e-6, 1000.0, 40e-3
        for cos_t in (1.0, np.sqrt(0.75)):
            Pi = bg.pi_number(r, A, cos_t, AIR)
            want = bg.prefactor_db_m(AIR, True) * V / (A * cos_t) * (1.0 + Pi)
            self.assertAlmostEqual(bg.one_cavity_budget_db_m(V, r, A, 0.5, cos_t, AIR) / want, 1.0, places=12)
            want_i = bg.prefactor_db_m(AIR, False) * V / (A * cos_t)
            self.assertAlmostEqual(bg.one_cavity_budget_db_m(V, r, A, 0.5, cos_t, AIR, False) / want_i, 1.0, places=12)

    def test_general_position_and_wall_limit(self):
        """A general xi multiplies by [(1 + Pi) - (1 - 2 xi)^2 Pi^2 / (1 + Pi)] / (1 + Pi)."""
        V, r, A = 44e-6, 5e4, 20e-3
        Pi = bg.pi_number(r, A, 1.0, AIR)
        base = bg.prefactor_db_m(AIR, True) * V / A
        for xi in (0.2, 0.35, 0.8):
            want = base * ((1 + Pi) - (1 - 2 * xi) ** 2 * Pi**2 / (1 + Pi))
            self.assertAlmostEqual(bg.one_cavity_budget_db_m(V, r, A, xi, 1.0, AIR) / want, 1.0, places=12)
        # one opening in a wall: B = 30 dB m r V / (rho0 c0) x 4 xi (1 - xi)
        thirty = bg.prefactor_db_m(AIR, True) / 2.0
        for xi in (0.5, 0.3):
            want = thirty * r * V / AIR.Z0 * 4 * xi * (1 - xi)
            self.assertAlmostEqual(bg.one_cavity_budget_db_m(V, r, None, xi, 1.0, AIR) / want, 1.0, places=12)
        self.assertEqual(bg.one_cavity_budget_db_m(V, r, None, 0.5, 1.0, AIR, lossy=False), 0.0)


class StaticDelay(unittest.TestCase):
    def test_wall_equals_wp9(self):
        for g in (COMB, STEPPED, GROOVE):
            self.assertAlmostEqual(bg.static_delay(g, air=AIR) / bd.elmore_delay(g, air=AIR), 1.0, places=9)
        self.assertEqual(bg.static_delay(GROOVE, air=AIR, lossy=False), 0.0)

    def test_duct_equals_wp9(self):
        want = bd.budget_db_m(COMB, termination="duct")
        self.assertAlmostEqual(bg.budget_general_db_m(replace(COMB, pitch=2e-3)) / want, 1.0, places=9)
        self.assertAlmostEqual(bg.budget_general_db_m(COMB, area=2e-3) / want, 1.0, places=9)
        want_i = bd.budget_db_m(COMB, lossy=False, termination="duct")
        self.assertAlmostEqual(bg.budget_general_db_m(COMB, area=2e-3, lossy=False) / want_i, 1.0, places=9)

    def test_array_uses_projected_area(self):
        """Z_inf = rho0 c0 / (A cos theta) at oblique incidence across the slits."""
        r = bd.flow_resistance(SlitGap.straight(2e-3, 40e-3))
        for p in (2e-3, 40e-3, 1.0):
            for sx in (0.0, 0.5):
                g, ct = replace(GROOVE, pitch=p), np.sqrt(1 - sx * sx)
                for lossy in (True, False):
                    want = bg.one_cavity_budget_db_m(44e-6, r, p, 0.5, ct, AIR, lossy)
                    self.assertAlmostEqual(bg.budget_general_db_m(g, sx=sx, lossy=lossy) / want, 1.0, places=9)
        # the groove in an array with a 40 mm pitch at 30 degrees, with A cos(theta)
        g = replace(GROOVE, pitch=40e-3)
        self.assertAlmostEqual(bg.budget_general_db_m(g, sx=0.5, lossy=False), 0.05444, delta=1e-5)
        self.assertAlmostEqual(bg.budget_general_db_m(g, sx=0.5), 0.07970, delta=1e-5)

    def test_refuses_a_divergent_reference(self):
        narrow = SlitGap.straight(1.9e-3, 40e-3)
        with self.assertRaises(ValueError):
            bg.static_delay(GROOVE, replace(GROOVE, segments=(Segment(1.9e-3, 40e-3),), branches=()))
        with self.assertRaises(ValueError):
            bg.static_delay(PATHS, bg.Paths((narrow,), 2e-3), lossy=False)
        with self.assertRaises(ValueError):
            bg.static_delay(GROOVE, None, area=1e-3, sx=0.5)

    def test_equals_phase_of_the_full_model(self):
        """tau_0 from the zero-frequency algebra against -arg(h) / omega of the level-1 model."""
        cases = [(replace(STEPPED, pitch=20e-3), None, None, 0.5, True, 1e-3),
                 (HOLE, None, None, 0.0, True, 1e-4),
                 (HOLE, None, 2e-6, 0.0, True, 1e-4),
                 (PATHS, bg.single_channel_reference(PATHS, AIR, True), None, 0.0, True, 1e-2),
                 (PATHS, bg.single_channel_reference(PATHS, AIR, True), 2e-3, 0.0, True, 1e-2),
                 (PATHS, bg.single_channel_reference(PATHS, AIR, False), 2e-3, 0.0, False, 1e-2)]
        for gap, ref, area, sx, lossy, f in cases:
            ref = bg.default_reference(gap) if ref is None else ref
            want = bg.static_delay(gap, ref, area, 0.0, sx, AIR, lossy)
            self.assertAlmostEqual(tau_phase(gap, ref, f, area, sx, lossy) / want, 1.0, delta=1e-4)

    def test_reference_of_two_paths(self):
        ref = bg.single_channel_reference(PATHS, AIR, True)
        self.assertAlmostEqual(bg.low_frequency(ref, AIR).B0 / bg.low_frequency(PATHS, AIR).B0, 1.0, places=12)
        ref = bg.single_channel_reference(PATHS, AIR, False)
        self.assertAlmostEqual(bg.low_frequency(ref, AIR, False).B1 / bg.low_frequency(PATHS, AIR, False).B1,
                               1.0, places=12)
        self.assertEqual(ref.depth, 40e-3)
        self.assertEqual(bg.static_delay(PATHS, ref, lossy=False), 0.0)


class Mouths(unittest.TestCase):
    def test_array_zero_frequency_resistance(self):
        for p in (2e-3, 40e-3, 5.0):
            for sx in (0.0, 0.5):
                z = bg.array_mouth_impedance(2e-3, p, 1e-3, 0.0, sx, AIR)
                self.assertAlmostEqual(z.real / bg.wall_resistance(p, np.sqrt(1 - sx * sx), AIR), 1.0, places=6)

    def test_duct_pitch(self):
        z = bg.array_mouth_impedance(2e-3, 2e-3, np.array([1.0, 1e3, 3e4]), air=AIR)
        np.testing.assert_allclose(z.real, AIR.Z0 / 2e-3, rtol=1e-12)
        self.assertLess(np.max(np.abs(z.imag)) / (AIR.Z0 / 2e-3), 1e-4)

    def test_rest_of_the_order_sum(self):
        """The orders beyond N, as an inertance, against a sum with 4 N orders (audio band).

        The rest is about 1% of the reactance here, so 1e-3 detects a missing or wrong rest.
        """
        f = np.array([100.0, 3000.0, 2e4])
        for p, w in ((1.0, 2e-3), (0.2, 0.3e-3)):
            n = bg.array_orders(p)
            a = bg.array_mouth_impedance(w, p, f, 0.0, 0.5, AIR)
            b = bg.array_mouth_impedance(w, p, f, 0.0, 0.5, AIR, n_orders=4 * n)
            self.assertLess(np.max(np.abs(a / b - 1)), 1e-3)

    def test_strip_impedance(self):
        f = np.array([1.0, 100.0, 1e3])
        z = bg.strip_impedance(2e-3, f, 0.0, AIR)
        np.testing.assert_allclose(z.real, AIR.omega(f) * AIR.rho0 / 2.0, rtol=1e-3)
        kw = AIR.k(f) * 2e-3
        dl = 2e-3 / np.pi * (np.log(2.0 / kw) + 1.5 - radiation.EULER_GAMMA)
        np.testing.assert_allclose(z.imag, AIR.omega(f) * AIR.rho0 * dl / 2e-3, rtol=1e-3)
        hi = bg.strip_impedance(2e-3, 3e7, 0.0, AIR)
        self.assertAlmostEqual(hi.real / (AIR.Z0 / 2e-3), 1.0, delta=1e-3)
        grid = np.exp(np.linspace(np.log(1e-2), np.log(3e7), 2001))
        self.assertTrue(np.all(bg.strip_impedance(2e-3, grid, 0.3, AIR).real > 0.0))


class Network(unittest.TestCase):
    def test_same_y21_as_the_library(self):
        f = np.exp(np.linspace(np.log(10.0), np.log(1e5), 9))
        for gap, sx in ((STEPPED, 0.0), (replace(STEPPED, pitch=20e-3), 0.3)):
            y, z1, z2 = transfer_admittance(gap, f, 0.0, AIR, True, sx=sx)
            np.testing.assert_allclose(bg.loaded_y21(gap, f, (z1, z2), 0.0, AIR, True), y, rtol=1e-12)

    def test_paths_forms_agree(self):
        """Chain form of the parallel connection against the admittance form, ideal and real air."""
        f = np.exp(np.linspace(np.log(10.0), np.log(1e6), 11))
        m = bg.mouth_impedances(PATHS, f, air=AIR)
        for lossy in (False, True):
            y11 = y22 = y21 = 0.0
            from gap_acoustics import network
            for c in PATHS.channels:
                T, sc = network.gap_matrix_scaled(c, f, 0.0, AIR, lossy)
                A, B, D = T[..., 0, 0], T[..., 0, 1], T[..., 1, 1]
                y11, y22, y21 = y11 + D / B, y22 + A / B, y21 - np.exp(-sc) / B
            want = -y21 / ((1 + m[0] * y11) * (1 + m[1] * y22) - m[0] * m[1] * y21**2)
            np.testing.assert_allclose(bg.loaded_y21(PATHS, f, m, 0.0, AIR, lossy), want, rtol=1e-10)

    def test_one_channel_paths_is_a_slit(self):
        f = np.exp(np.linspace(np.log(10.0), np.log(1e5), 7))
        g = SlitGap.straight(2e-3, 40e-3)
        m = bg.mouth_impedances(bg.Paths((g,), 2e-3), f, air=AIR)
        np.testing.assert_allclose(bg.loaded_y21(bg.Paths((g,), 2e-3), f, m, 0.0, AIR, True),
                                   bg.loaded_y21(g, f, m, 0.0, AIR, True), rtol=1e-12)


class Zeros(unittest.TestCase):
    def test_known_case(self):
        """1 x 40 mm and 2 x 100 mm: 637 zeros up to Re(k d1) = 4000, sum 2.009 dB m (an earlier independent script)."""
        p = bg.Paths((SlitGap.straight(1e-3, 40e-3), SlitGap.straight(2e-3, 100e-3)), 2e-3)
        z = bg.two_path_zero_sum(p, 4000.0, AIR)
        self.assertEqual(z["n_found"], z["n_counted"])
        self.assertEqual(z["box_mismatch"], [])
        self.assertEqual(z["n_found"], 637)
        self.assertAlmostEqual(z["deficit_db_m"], 2.009, delta=2e-3)

    def test_wider_short_path_has_real_zeros_only(self):
        p = bg.Paths((SlitGap.straight(2e-3, 40e-3), SlitGap.straight(1e-3, 100e-3)), 2e-3)
        z = bg.two_path_zero_sum(p)
        self.assertTrue(z["all_real"])
        self.assertEqual(z["deficit_db_m"], 0.0)


class Integrals(unittest.TestCase):
    """Short grids; the study uses denser ones."""

    def test_hole_in_a_wall(self):
        f = bg.log_grid(1e-3, 3e7, 100001)
        m = bg.mouth_impedances(HOLE, f, air=AIR)
        ideal = bg.il_integral_general(HOLE, None, f, air=AIR, lossy=False, mouths=m)
        self.assertLess(abs(ideal["total"]), 0.005 * ideal["gain"])
        real = bg.il_integral_general(HOLE, None, f, air=AIR, lossy=True, mouths=m)
        self.assertLess(abs(real["total"] - real["budget"]), 0.01 * real["budget"] + 0.005 * real["gain"])
        self.assertAlmostEqual(sum(p["total"] for p in real["parts"]), real["total"], places=9)

    def test_array_at_30_degrees(self):
        g = replace(GROOVE, pitch=40e-3)
        f = bg.log_grid(1e-3, 3e6, 40001)
        m = bg.mouth_impedances(g, f, sx=0.5, air=AIR)
        res = bg.il_integral_general(g, None, f, sx=0.5, air=AIR, lossy=False, mouths=m)
        self.assertLess(abs(res["total"] - res["budget"]), 0.01 * res["budget"] + 0.005 * res["gain"])
        self.assertGreater(abs(res["total"] - 0.04715), 0.004)     # A without cos(theta) is clearly worse

    def test_duct_never_amplifies_in_ideal_air(self):
        g = replace(GROOVE, pitch=2e-3)
        f = bg.log_grid(1e-1, 3e6, 20001)
        il = bg.insertion_loss_general(g, None, f, air=AIR, lossy=False)
        self.assertGreater(il.min(), -1e-9)

    def test_two_paths_lose_the_zero_sum(self):
        p = bg.Paths((SlitGap.straight(1e-3, 40e-3), SlitGap.straight(2e-3, 100e-3)), 2e-3)
        ref = bg.single_channel_reference(p, AIR, False)
        f = bg.log_grid(1e-3, 3e7, 400001)
        res = bg.il_integral_general(p, ref, f, air=AIR, lossy=False)
        z = bg.two_path_zero_sum(p, 4000.0, AIR)
        self.assertLess(abs(res["total"] + z["deficit_db_m"]), 0.02 * z["deficit_db_m"])


class StoredResult(unittest.TestCase):
    """Checks of results/budget_general.json, when the study has run."""

    @classmethod
    def setUpClass(cls):
        if not RESULT.exists():
            raise unittest.SkipTest("results/budget_general.json not written yet")
        cls.doc = json.loads(RESULT.read_text())

    def test_tests_are_stored_with_their_criteria(self):
        tests = self.doc["data"]["tests"]
        self.assertEqual(sorted(tests), ["T27", "T28", "T29"])
        for t in tests.values():
            self.assertIsInstance(t["passed"], bool)
            self.assertEqual(t["passed"], all(c["passed"] for c in t["cases"]))
            self.assertTrue(t["criterion"])
        self.assertEqual(tests["T27"]["n_cases"], 20)
        self.assertEqual(tests["T29"]["n_cases"], 20)
        plan = self.doc["inputs"]["plan"]
        self.assertEqual(plan["T28"]["criterion"]["rel_S1"], 0.01)

    def test_formula_is_reproduced(self):
        """The stored wall budget of hole design 0 equals a fresh computation."""
        from studies.budget_general import build_hole
        spec = self.doc["inputs"]["hole_designs"][0]
        stored = self.doc["data"]["holes"][0]["wall"]["real"]["budget"]
        self.assertAlmostEqual(bg.budget_general_db_m(build_hole(spec), air=AIR) / stored, 1.0, places=9)


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)
    unittest.main()
