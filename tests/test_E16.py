"""Tests of the E16 and E17 data sets and of studies/validate_E16.py.

Run from the project folder: python -m unittest tests.test_E16
The tests read the data files and the stored result; they need no model run.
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

import validate_common as V  # noqa: E402
import validate_E16 as E  # noqa: E402

META = V.load_yaml("E16.yaml")
GEO = META["geometry"]


def result():
    return json.loads((V.RESULTS / "validate_E16.json").read_text())


class Data(unittest.TestCase):
    def test_pass_a_has_221_points_on_a_30_hz_grid(self):
        for dev in E.DEVICES:
            a = E.load_device("E16_fig3d.csv", dev, ("f_Hz", "T2"))
            f = np.sort(a["f_Hz"])
            self.assertEqual(f.size, 221)
            self.assertAlmostEqual(f[0], 100.0, delta=0.5)
            # 30 Hz steps; one 10 Hz step at 1990 -> 2000 Hz, where the microphone spacing changes
            steps = np.diff(f)
            odd = np.flatnonzero(np.abs(steps - 30.0) > 0.2)
            self.assertEqual(len(odd), 1)
            self.assertAlmostEqual(f[odd[0] + 1], 2000.0, delta=0.5)
            self.assertAlmostEqual(steps[odd[0]], 10.0, delta=0.2)
            self.assertTrue(np.all((a["T2"] > -1e-3) & (a["T2"] <= 1.0)))

    def test_pass_b_axis_gives_the_authors_sound_speed(self):
        # pass B carries its own wavelength axis; its first point is the 100 Hz point of pass A
        for dev in E.DEVICES:
            b = E.load_device("E16_figS12.csv", dev, ("L_over_lambda",))
            c0 = 100.0 * GEO["sample_length_m"] / b["L_over_lambda"].min()
            self.assertAlmostEqual(c0, GEO["c0_m_s"], delta=0.5)

    def test_two_passes_agree_point_by_point(self):
        for dev in E.DEVICES:
            a, b, _, _ = E.device_data(dev, GEO["c0_m_s"], GEO["sample_length_m"])
            d = E.pass_difference(a, b)
            self.assertGreater(d["n"], 200)
            self.assertLess(d["rms"], 0.05)
            self.assertLess(d["max_abs"], 0.3)

    def test_only_the_deep_stop_band_is_missing_in_pass_b(self):
        for dev in E.DEVICES:
            a, b, _, _ = E.device_data(dev, GEO["c0_m_s"], GEO["sample_length_m"])
            missing = [f for f in a["f_Hz"] if np.min(np.abs(b["f_Hz"] - f)) > E.MATCH_HZ]
            tl = E.tl_from_t2([a["T2"][list(a["f_Hz"]).index(f)] for f in missing])
            self.assertTrue(np.all(tl > 38.0), (dev, missing, tl))


class Law(unittest.TestCase):
    def test_prefactors(self):
        self.assertAlmostEqual(E.PRE_ADIABATIC, 42.86, delta=0.01)
        self.assertAlmostEqual(E.PRE_ISOTHERMAL, 60.0, delta=0.01)

    def test_law_in_the_variables_of_the_paper(self):
        # xi(0) = K0/Keff(0) + rho_eff(0)/rho0 with V = (K0/Keff(0) - 1) S0 L gives the same budget
        L = GEO["sample_length_m"]
        for k, rho in ((8.32, 1.0), (4.66, 4.66), (2.0, 3.0)):
            self.assertAlmostEqual(E.law_budget((k - 1) * L, L, rho), E.law_budget_from_xi(k + rho, L), places=10)

    def test_empty_duct_has_no_budget(self):
        self.assertEqual(E.law_budget_from_xi(2.0, 0.025), 0.0)


class Integrals(unittest.TestCase):
    def test_trapezoid_is_exact_for_a_linear_tl_in_any_order(self):
        lam = np.array([0.3, 0.1, 2.0, 0.7])
        self.assertAlmostEqual(E.integral_over_wavelength(lam, 2.0 + lam), 2.0 * 1.9 + (4.0 - 0.01) / 2, places=12)

    def test_low_frequency_part_of_a_pure_f2_law(self):
        a, c0, f = 3e-6, 343.0, np.array([100.0, 130.0, 160.0, 190.0])
        out = E.low_frequency_part(f, a * f ** 2, c0)
        self.assertAlmostEqual(out["integral_dB_m"], a * c0 * 100.0, places=12)
        self.assertLess(out["fit_rms_dB"], 1e-12)

    def test_ceiling_caps_tl(self):
        self.assertEqual(float(E.tl_from_t2(0.0, 40.0)), 40.0)
        self.assertAlmostEqual(float(E.tl_from_t2(0.1)), 10.0)


class StoredResult(unittest.TestCase):
    def setUp(self):
        self.r = result()

    def test_inputs_match_the_data_files(self):
        for name, h in self.r["inputs"].items():
            self.assertEqual(h, V.sha256(V.DATA / name), name)

    def test_every_device_has_t32a_and_t32b_with_a_consistent_status(self):
        crit = {c["id"]: c for c in self.r["criteria"]}
        for dev in E.DEVICES:
            for t in ("T32a", "T32b", "T32c"):
                c = crit[f"{t}-{dev}"]
                self.assertEqual(c["passed"], c["value"] <= c["threshold"])
                self.assertEqual(c["status"], "pass" if c["passed"] else "fail")

    def test_failures_stay_visible(self):
        scored = [c for c in self.r["criteria"] if c["id"][:4] in ("T32a", "T32b")]
        failed = sorted(c["id"] for c in scored if not c["passed"])
        self.assertEqual(sorted(self.r["verdict"]["T32"]["failed"]), failed)
        self.assertEqual(self.r["verdict"]["T32"]["status"], "fail" if failed else "pass")

    def test_post_hoc_rows_are_labelled(self):
        for c in self.r["criteria"]:
            if c["id"].startswith("T32c"):
                self.assertIn("post_hoc", c)

    def test_no_published_test_rows(self):
        self.assertTrue(all(isinstance(c["passed"], bool) for c in self.r["criteria"]))
        self.assertEqual(self.r["summary"]["n"], len(self.r["criteria"]))
        crit = {c["id"]: c for c in self.r["no_published_test"]}
        self.assertEqual(crit["T33"]["status"], "no published test")
        self.assertEqual(crit["T32-E16b"]["status"], "no published test")
        self.assertEqual(self.r["verdict"]["T33"]["status"], "no published test")
        e17 = V.load_yaml("E17.yaml")
        self.assertEqual(e17["status"], "no published test")
        self.assertFalse(any(v["usable"] is True for v in e17["candidates"].values()))

    def test_stored_integrals_follow_from_the_data(self):
        band = META["experiment"]["band_Hz"]
        for dev in E.DEVICES:
            fresh = E.study_device(dev, META["devices"][dev], GEO, band)
            stored = self.r["results"][dev]
            for k in ("pass_A", "pass_B", "check_C"):
                self.assertAlmostEqual(fresh["band_integral_dB_m"][k], stored["band_integral_dB_m"][k], places=9)
            self.assertAlmostEqual(fresh["V_over_A_m"], stored["V_over_A_m"], places=12)

    def test_passes_agree_on_the_integral(self):
        for dev in E.DEVICES:
            d = self.r["results"][dev]["digitizing_error_dB_m"]
            self.assertLess(abs(d["relative_A_minus_B"]), 0.01)


if __name__ == "__main__":
    unittest.main()
