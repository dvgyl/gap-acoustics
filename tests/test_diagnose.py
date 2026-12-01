"""Tests of the validation diagnosis (studies/diagnose_*.py) and of the library parts it added.

Run from the project folder: python -m unittest tests.test_diagnose
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "studies"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gap_acoustics as ga  # noqa: E402
from gap_acoustics import channel, radiation  # noqa: E402

import diagnose_E2 as D2  # noqa: E402
import validate_E1 as E1  # noqa: E402
import validate_E2 as E2  # noqa: E402

AIR = ga.Air()
VISC = ga.Air(thermal=False)


class ViscousOnlySwitch(unittest.TestCase):
    def test_switch_removes_only_the_thermal_term(self):
        self.assertEqual(VISC.gamma, 1.0)
        self.assertEqual(VISC.c0, AIR.c0)
        self.assertAlmostEqual(float(VISC.delta_eff(1000.0)), float(VISC.delta_v(1000.0)), places=15)
        self.assertAlmostEqual(float(AIR.delta_eff(1000.0) / AIR.delta_v(1000.0)), 1 + 0.4 / np.sqrt(0.707), places=12)
        np.testing.assert_allclose(channel.rho_eff(1e-3, 1000.0, VISC), channel.rho_eff(1e-3, 1000.0, AIR))
        np.testing.assert_allclose(channel.C_eff(1e-3, 1000.0, VISC), 1 / (AIR.rho0 * AIR.c0**2))
        self.assertFalse(VISC.as_dict()["thermal"])
        self.assertTrue(AIR.as_dict()["thermal"])

    def test_thin_layer_loss_ratio(self):
        # tube radius 30 boundary layers: the thermal layer adds (gamma - 1)/sqrt(Pr) of the viscous loss
        f = 1000.0
        a = 30 * float(AIR.delta_v(f))
        im_full = -channel.k_s(a, f, AIR, "tube").imag
        im_visc = -channel.k_s(a, f, VISC, "tube").imag
        self.assertAlmostEqual(im_full / im_visc, 1 + 0.4 / np.sqrt(0.707), delta=0.03)


class GompertsFormula(unittest.TestCase):
    def test_ingerslev_nielsen_is_close_to_the_full_loss(self):
        lf = D2.loss_factors(AIR)
        self.assertAlmostEqual(lf["ingerslev_nielsen"], np.sqrt(2), places=12)
        self.assertGreater(lf["ingerslev_nielsen_over_full"], 0.95)
        self.assertLess(lf["ingerslev_nielsen_over_full"], 0.97)

    def test_eq9_follows_the_full_model_not_the_viscous_one(self):
        d = 4.4e-3
        hole = ga.HoleGap(d / 2, D2.L_TUBE)
        for n in (3, 6, 10):
            eq9 = float(D2.gomperts_eq9(d, D2.gomperts_K(d, n)))
            full = E2.rmin(hole, n, AIR, True)[0]
            visc = E2.rmin(hole, n, VISC, True)[0]
            self.assertLess(abs(full - eq9), 1.0)
            self.assertGreater(eq9 - visc, 2.5)

    def test_room_method_measures_the_normal_incidence_value(self):
        for row in D2.room_method_check():
            self.assertAlmostEqual(row["drive_over_axis"], 1.0, places=6)

    def test_drawn_line_axis_check(self):
        rows = [r for r in E2.V.load_csv("E2_fig6_lines.csv") if r["series"] == "nodamping"]
        diff = np.array([r["Rline_dB_A"] - r["Rline_dB_B"] for r in rows])
        self.assertGreater(len(diff), 30)
        self.assertLess(abs(diff.mean()), 0.3)


class FloorMount(unittest.TestCase):
    def test_no_double_count(self):
        # the excitation factor of the angle integral must equal what reciprocity gives
        for w, f in ((9.5e-3, 500.0), (1e-3, 2000.0)):
            g = ga.SlitGap.straight(w, 40e-3, mount="edge")
            self.assertAlmostEqual(ga.leak_area(g, f, AIR) / ga.leak_area_channel(g, f, AIR), 1.0, places=6)

    def test_gain_below_resonance(self):
        w, d, f = 1e-3, 40e-3, 250.0
        edge = ga.leak_area(ga.SlitGap.straight(w, d, mount="edge"), f, AIR)
        mid = ga.leak_area(ga.SlitGap.straight(w, d), f, AIR)
        self.assertGreater(10 * np.log10(edge / mid), 5.0)
        self.assertLess(10 * np.log10(edge / mid), 6.0)


class SlitArray(unittest.TestCase):
    def test_matches_the_E1_study_at_normal_incidence(self):
        for w, p, f in ((0.5e-3, 3.41e-3, 7400.0), (1.5e-3, 4.41e-3, 8000.0)):
            self.assertAlmostEqual(abs(E1.array_mouth_impedance(w, p, f, AIR) / radiation.slit_array_impedance(w, p, f)
                                       - 1), 0.0, places=10)

    def test_wide_pitch_tends_to_one_slit(self):
        # The grazing order makes the sum swing with the pitch; its mean over one
        # wavelength of pitch tends to the single slit.
        f, w = 1000.0, 1e-3
        lam = AIR.c0 / f
        for s in (0.0, 0.5):
            pitches = (20.025 + 0.05 * np.arange(20)) * lam / np.sqrt(1 - s**2)
            z = np.mean([radiation.slit_array_impedance(w, p, f, s=s, n_orders=40000).real for p in pitches])
            self.assertAlmostEqual(z / radiation.slit_impedance(w, f, s, AIR).real, 1.0, delta=0.02)

    def test_closed_array_is_mass_like(self):
        z = radiation.slit_array_impedance(0.5e-3, 3e-3, 2000.0)
        self.assertGreater(z.imag, 0.0)


class HoleNearPlanes(unittest.TestCase):
    def test_resistance_doubles_per_plane(self):
        a = 2e-3
        z0 = radiation.disc_impedance(a, 200.0, AIR).real
        for planes, factor in (((a,), 2.0), ((a, a), 4.0)):
            self.assertAlmostEqual(radiation.disc_impedance_near_planes(a, 200.0, AIR, planes).real / z0, factor,
                                   delta=0.01)
        self.assertEqual(radiation.disc_impedance_near_planes(a, 200.0, AIR, ()), radiation.disc_impedance(a, 200.0, AIR))

    def test_bad_distance(self):
        with self.assertRaises(ValueError):
            radiation.disc_impedance_near_planes(2e-3, 200.0, AIR, (1e-3,))
        with self.assertRaises(ValueError):
            radiation.disc_impedance_near_planes(2e-3, 200.0, AIR, (3e-3, 3e-3, 3e-3))


class StoredResults(unittest.TestCase):
    """Consistency of the stored diagnosis results (skipped when a study has not run)."""

    def load(self, name):
        p = ROOT / "results" / f"{name}.json"
        if not p.exists():
            self.skipTest(f"{name}.json missing")
        return json.loads(p.read_text())

    def test_E2(self):
        r = self.load("diagnose_E2")["findings"]
        self.assertLess(r["e1_rms_theta_1"]["fig4_rms_rel"], 0.01)
        self.assertGreater(r["e1_rms_theta_0"]["fig4_rms_rel"], 0.01)
        self.assertLess(r["theta_min_spread"], 0.0)          # the narrow tubes agree only with a negative loss

    def test_E7(self):
        r = self.load("diagnose_E7")["findings"]
        self.assertTrue(r["validate_E7_reproduced"])
        lo, hi = r["A_plausible_m2"]
        self.assertTrue(lo <= r["A_for_zero_mean_deviation_m2"]["edge"] <= hi)
        self.assertLess(r["max_angle_over_channel_error"], 1e-9)

    def test_E8(self):
        r = self.load("diagnose_E8")["findings"]
        dip = r["model_dip_band_dB"]
        self.assertLess(abs(dip["level2_finite_L_n9"] - dip["level1_diffuse_n9"]), 0.5)
        self.assertGreater(r["boundary_layer_factor_for_dip"], 5.0)


if __name__ == "__main__":
    unittest.main()
