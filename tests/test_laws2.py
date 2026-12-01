"""Tests of the small laws: C11 (shut_louder), C13 (leak_wall), C14 and the onset law (diffuse_peak), C12 (Abel law).

Each test checks a law against the model, or checks that a stored verdict
(T10 to T14, T21, T22) agrees with the stored numbers and the stated criterion.
A failed claim is a stored result, not a failed test: the tests check that
each verdict was evaluated correctly.

Run from the project folder:  python -m unittest tests.test_laws2
"""
from __future__ import annotations

import unittest

import numpy as np
from scipy import integrate

from gap_acoustics import Air, SlitGap, bands, laws, leak_area
from studies import breach, read_result
from studies import diffuse_peak as dp
from studies import leak_wall as lw
from studies import shut_louder as sl

AIR = Air()


def db(a, b):
    return float(10.0 * np.log10(a / b))


class ShutLouder(unittest.TestCase):
    """C11: tests T10 and T11."""

    @classmethod
    def setUpClass(cls):
        cls.doc = read_result("shut_louder")
        cls.data = cls.doc["data"]

    def test_open_stop_is_a_straight_slit(self):
        """At x = 2 mm the stop land has the clearance width: the gap is a straight slit of 52 mm."""
        f = np.array([1500.0, 3000.0])
        a = leak_area(sl.l_gap(2e-3), f, AIR)
        b = leak_area(SlitGap.straight(2e-3, 52e-3), f, AIR)
        self.assertLess(np.max(np.abs(a / b - 1.0)), 1e-6)

    def test_stored_level1_matches_the_code(self):
        """One band of the stored level-1 sweep, recomputed."""
        l1 = self.data["level1"]
        i, j = l1["x_m"].index(1e-3), l1["bands_hz"].index(2500.0)
        pts = bands.band_points([2500.0])[0]
        self.assertAlmostEqual(np.mean(leak_area(sl.l_gap(1e-3), pts, AIR)) / l1["flat"][i][j], 1.0, delta=1e-6)

    def test_level1_reproduces_the_claim(self):
        """Exit 'flat' is the model of the claim: about +3.3 dB at 2.5 kHz and under 1 dB at 2 kHz."""
        t = self.data["tests"]["by_model"]
        self.assertAlmostEqual(t["T10_level1_flat"]["rise_dB"], 3.3, delta=0.1)
        self.assertLess(abs(t["T11_level1_flat"]["change_dB"]), 1.0)

    def test_band_rule_of_level3(self):
        """The 5-point band rule of level 3 is within 0.05 dB of the 25-point band mean at level 1."""
        self.assertLess(self.data["level1_band_rule_check"]["max_abs_dB"], 0.05)

    def test_T10_T11_evaluated(self):
        """Both tests are evaluated at level 3, and each verdict follows from the stored band values."""
        t = self.data["tests"]
        self.assertEqual(t["T10"]["status"], "evaluated", "level 3 has not run: python -m studies shut_louder")
        band = {(r["x_m"], r["band_hz"]): r["leak_m2_per_m"] for r in self.data["level3"]["band"]}
        r10 = db(band[(1e-3, 2500.0)], band[(2e-3, 2500.0)])
        r11 = db(band[(0.3e-3, 2000.0)], band[(2e-3, 2000.0)])
        self.assertAlmostEqual(t["T10"]["rise_dB"], r10, places=9)
        self.assertAlmostEqual(t["T11"]["change_dB"], r11, places=9)
        self.assertEqual(t["T10"]["pass"], r10 >= 1.5)
        self.assertEqual(t["T11"]["pass"], abs(r11) < 3.0)
        self.assertEqual(self.data["headline"]["claim_supported_at_level3"], t["T10"]["pass"])

    def test_level3_numerics(self):
        """Every angle integral converged, the energy balance holds, the level-1 tail is small, the mesh is fine."""
        l3 = self.data["level3"]
        self.assertTrue(l3["all_converged"])
        self.assertLess(l3["max_relative_error_estimate"], 1e-2)
        self.assertLess(l3["max_abs_balance"], 1e-6)
        self.assertLess(max(r["level1_tail_share"] for r in l3["band"]), 0.03)
        self.assertLess(l3["mesh_check"]["max_abs_difference_dB"], 0.5)


class LeakWall(unittest.TestCase):
    """C13 and C13f: tests T12, T13 and T21."""

    @classmethod
    def setUpClass(cls):
        cls.data = read_result("leak_wall")["data"]

    def test_friction_law_is_poiseuille(self):
        """A_leak = (4/k) (omega rho0 / r)^2 with r = 12 mu d / w^3 (claim C13b)."""
        w, d, f = 0.05e-3, 0.04, 500.0
        r = 12.0 * AIR.mu * d / w**3
        expected = 4.0 / AIR.k(f) * (AIR.omega(f) * AIR.rho0 / r) ** 2
        self.assertAlmostEqual(float(lw.friction_leak_area(w, d, f)) / float(expected), 1.0, places=12)

    def test_friction_law_near_one_boundary_layer(self):
        """T12 at one point, live: 250 Hz, d = 40 mm, w = 0.75 delta_v."""
        self.assertAlmostEqual(lw.friction_ratio(0.04, 250.0, 0.75), 1.0, delta=0.05)

    def test_sixth_root_inverts_the_friction_law(self):
        pts = bands.band_points([1000.0])[0]
        tau = 1e-5
        w = lw.sixth_root_width(tau, 0.04, pts)
        leak = float(np.mean(lw.friction_leak_area(w, 0.04, pts)))
        self.assertAlmostEqual(leak * lw.LENGTH / lw.AREA / (laws.breach_epsilon(1.0) * tau), 1.0, places=10)

    def test_door_gap_uses_and_restores_the_breach_search(self):
        """Inside the block the search of study breach sees the new gap; after it, the original function is back."""
        pts = bands.band_points([2000.0])[0]
        target = [laws.breach_epsilon(1.0) * 1e-5]
        original = breach.band_leak
        plain = breach.exact_breach(pts, True, target)[0][0]
        with lw.door_gap(0.04, "mid"):
            same = breach.exact_breach(pts, True, target)[0][0]
        with lw.door_gap(0.04, "floor_all"):
            floor = breach.exact_breach(pts, True, target)[0][0]
        self.assertIs(breach.band_leak, original)
        self.assertAlmostEqual(same / plain, 1.0, places=9)
        self.assertLess(floor, plain)

    def test_C13a_exponents(self):
        """The leak meets a wall: p rises from about 2 at 0.3 mm to about 11 at 0.03 mm (1 kHz, d = 40 mm)."""
        p = [r["p"] for r in self.data["C13a"]["rows"]]
        self.assertTrue(all(a < b for a, b in zip(p, p[1:])))
        self.assertLess(abs(p[0] - 2.0), 0.5)
        self.assertGreater(p[-1], 10.0)

    def test_verdicts_follow_the_numbers(self):
        t = self.data["tests"]
        self.assertEqual(t["T12"]["pass"], t["T12"]["max_abs_error"] <= 0.05)
        for R, v in t["T13"]["leaves"].items():
            self.assertEqual(v["pass"], v["min_width_m"] >= v["limit_m"], R)
            self.assertEqual(v["min_width_m"], min(v["by_band_m"].values()))
        self.assertEqual(t["T13"]["pass"], all(v["pass"] for v in t["T13"]["leaves"].values()))
        errs = [r["error"] for r in self.data["sixth_root"]["table"] if r["leaf_R_dB"] in (50.0, 60.0)]
        self.assertAlmostEqual(t["T21"]["max_abs_error"], max(abs(e) for e in errs), places=12)
        self.assertEqual(t["T21"]["pass"], t["T21"]["max_abs_error"] <= 0.10)

    def test_stored_breach_width_matches_the_code(self):
        """The 50 dB breach width at 4 kHz, d = 40 mm, mid-wall, recomputed."""
        pts = bands.band_points([4000.0])[0]
        w = breach.exact_breach(pts, True, [laws.breach_epsilon(1.0) * 1e-5])[0][0]
        self.assertAlmostEqual(w / self.data["headline"]["breach_50dB_4kHz_m"]["40mm mid"], 1.0, delta=1e-6)

    def test_gap_is_the_full_perimeter(self):
        """Each mounting covers the whole 6.0 m perimeter of the 0.9 m x 2.1 m leaf; the floor part is the 0.9 m bottom edge."""
        self.assertEqual(lw.LENGTH, 6.0)
        self.assertEqual(lw.FLOOR_LENGTH, 0.9)
        for name, parts in lw.MOUNTINGS.items():
            self.assertAlmostEqual(sum(L for _, L in parts), 6.0, places=12, msg=name)
        self.assertEqual(read_result("leak_wall")["inputs"]["gap_length_m"], 6.0)

    def test_mounting_order(self):
        """A floor mount leaks more: the loss at a fixed width grows from mid-wall to 0.9 m to all at the floor."""
        rows = self.data["fixed_width_loss"]["rows"]
        for w in {r["width_m"] for r in rows}:
            loss = {r["mounting"]: r["worst_loss_dB"] for r in rows if r["width_m"] == w}
            self.assertLess(loss["mid"], loss["floor_0.9m"])
            self.assertLess(loss["floor_0.9m"], loss["floor_all"])


class DiffusePeak(unittest.TestCase):
    """C14 and the onset law (test T22)."""

    @classmethod
    def setUpClass(cls):
        cls.data = read_result("diffuse_peak")["data"]

    def test_shape_functions_are_equal(self):
        a = np.linspace(-5.0, 5.0, 1001)
        self.assertLess(np.max(np.abs(dp.c14_shape(a) - np.pi / 2.0 * dp.onset_shape(a))), 1e-14)

    def test_angle_integral_of_a_line(self):
        """integral_0^inf du / (1 + (x - u^2)^2) = (pi/2) Re[(x + i)^(-1/2)]."""
        for x in (-1.0, 0.0, 0.7, 2.5):
            val = integrate.quad(lambda u: 1.0 / (1.0 + (x - u * u) ** 2), 0.0, np.inf, limit=400, epsabs=1e-13)[0]
            self.assertAlmostEqual(val, np.pi / 2.0 * float(dp.onset_shape(x)), places=9)

    def test_peak_of_the_shape(self):
        self.assertAlmostEqual(dp.I_MAX, 1.26595, places=5)
        self.assertAlmostEqual(float(dp.onset_shape(dp.X_PEAK)), dp.R_MAX, places=14)
        self.assertLess(float(dp.onset_shape(dp.X_PEAK * 1.01)), dp.R_MAX)
        self.assertLess(float(dp.onset_shape(dp.X_PEAK * 0.99)), dp.R_MAX)

    def test_c14_is_the_onset_law_with_slit_lines(self):
        for w, lossy in ((0.5e-3, True), (2e-3, False)):
            c = dp.c14(w, 0.04, lossy)
            ln = c["line"]
            self.assertAlmostEqual(dp.onset_peak(ln["H_m"], ln["gamma_hz"], ln["b_hz"], w) / c["tau_peak"], 1.0, places=12)

    def test_scaled_air(self):
        air = dp.ScaledAir(loss_scale=4.0)
        self.assertAlmostEqual(float(air.delta_v(1000.0) / AIR.delta_v(1000.0)), 2.0, places=12)
        self.assertEqual(air.c0, AIR.c0)
        self.assertEqual(air.rho0, AIR.rho0)

    def test_stored_case_matches_the_code(self):
        """Level-1 peak of the 0.5 mm, 40 mm lossy slit, recomputed."""
        stored = next(r for r in self.data["cases"] if r["depth_m"] == 0.04 and r["width_m"] == 0.5e-3 and r["lossy"])
        live = dp.case(0.5e-3, 0.04, True, details=False)
        self.assertAlmostEqual(live["level1_peak"]["tau"] / stored["level1_peak"]["tau"], 1.0, delta=1e-5)

    def test_T22_verdicts_follow_the_numbers(self):
        t = self.data["tests"]["T22"]
        ap = t["absolute_peak"]
        self.assertEqual(ap["lossless_c14"]["pass"], ap["lossless_c14"]["max_abs_error_dB"] <= 0.5)
        self.assertEqual(ap["lossy_c14"]["pass"], ap["lossy_c14"]["max_abs_error_dB"] <= 1.0)
        self.assertEqual(t["loss_ratio"]["pass"], t["loss_ratio"]["max_abs_error_dB"] <= 1.0)
        self.assertEqual(t["narrow_line"]["pass"], abs(t["narrow_line"]["fit"]["peak_vs_gamma"] + 1.5) <= 0.1)
        self.assertEqual(t["pass"], all((ap["lossless_c14"]["pass"], ap["lossy_c14"]["pass"],
                                         t["loss_ratio"]["pass"], t["narrow_line"]["pass"])))

    def test_three_exponents_for_a_narrow_line(self):
        """-2 at one angle, -3/2 at the diffuse peak, -1 above it (within 0.05 for the narrow line)."""
        for row in self.data["exponent_table"]:
            self.assertAlmostEqual(row["narrow_line"], row["law"], delta=0.05, msg=row["quantity"])

    def test_the_exponent_steepens_with_the_line_width(self):
        steep = sorted((s["gamma_over_f0"], s["slope"]) for s in self.data["tests"]["T22"]["narrow_line"]["steepening"])
        narrow = [s for g, s in steep if g < 0.01]
        broad = [s for g, s in steep if g > 0.08]
        self.assertLess(max(broad), min(narrow))


class AbelLaw(unittest.TestCase):
    """C12: test T14."""

    def test_lossless_transform_live(self):
        """Without loss the diffuse leak is the Abel transform of the normal-incidence spectrum."""
        for name, gap in dp.abel_shapes(1e-3).items():
            for f in (1000.0, 5000.0):
                direct = float(leak_area(gap, f, AIR, False, rtol=1e-6))
                self.assertLess(abs(db(dp.abel_leak(gap, f, False), direct)), 0.05, (name, f))

    def test_lossy_transform_below_the_resonance_live(self):
        """With loss the transform holds below the first resonance (1 kHz, 1 mm slit)."""
        gap = dp.abel_shapes(1e-3)["straight"]
        self.assertLess(abs(db(dp.abel_leak(gap, 1000.0, True), float(leak_area(gap, 1000.0, AIR, True, rtol=1e-6)))), 0.5)

    def test_stored_verdict(self):
        t = read_result("diffuse_peak")["data"]["tests"]["T14"]
        ll = max(r["max_abs_error_dB"] for r in t["rows"] if not r["lossy"])
        ly = max(r["max_abs_error_dB"] for r in t["rows"] if r["lossy"] and r["width_m"] >= 0.3e-3)
        self.assertAlmostEqual(t["max_abs_error_lossless_dB"], ll, places=12)
        self.assertAlmostEqual(t["max_abs_error_lossy_dB"], ly, places=12)
        self.assertEqual(t["pass"], ll <= 0.05 and ly <= 0.5)


if __name__ == "__main__":
    unittest.main()
