"""Tests of the E15 data set (Oldham et al. 1991) and of studies/validate_E15.py.

Run from the project folder: python -m unittest tests.test_E15
The tests read the data files and the stored result; they run only cheap model calls.
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "studies"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gap_acoustics as ga  # noqa: E402
import validate_common as V  # noqa: E402
import validate_E15 as E  # noqa: E402

AIR = ga.Air(20.0)


class Fig4Data(unittest.TestCase):
    def setUp(self):
        self.rows = V.load_csv("E15_fig4.csv")

    def test_fifteen_distinct_slits(self):
        self.assertEqual(len(self.rows), 15)
        slits = {(r["depth_mm"], r["width_nominal_mm"]) for r in self.rows}
        self.assertEqual(slits, {(d, w) for d in (50.8, 76.2, 152.4) for w in (1.0, 1.5, 3.0, 6.0, 10.0)})

    def test_two_passes_agree(self):
        d = V.digitizing_error([r["dTL_dB_A"] for r in self.rows], [r["dTL_dB_B"] for r in self.rows])
        self.assertLess(d["max_abs"], 0.2)

    def test_plotted_order_follows_depth_over_width(self):
        # sorted by the plotted L, the true d/w never decreases (ties may come in either order)
        rows = sorted(self.rows, key=lambda r: r["L_plot_A"])
        L = [round(r["depth_mm"] / r["width_mm"], 6) for r in rows]
        self.assertEqual(L, sorted(L))

    def test_tie_groups_take_the_deficit_of_their_spectrum(self):
        meta = V.load_yaml("E15.yaml")["digitizing"]["spectra"]
        for r in self.rows:
            key = f"fig3_d{r['depth_mm']:g}_w{r['width_mm']:g}" if r["width_mm"] == 1.0 else \
                f"fig2_d{r['depth_mm']:g}_w{r['width_mm']:g}"
            if isinstance(r["tie_group"], str) and key in meta:
                spec = meta[key]["first_resonance_A"]["deficit_dB"]
                others = [o["dTL_dB_A"] for o in self.rows if o["tie_group"] == r["tie_group"] and o is not r]
                self.assertTrue(all(abs(r["dTL_dB_A"] - spec) < abs(x - spec) for x in others))


class SpectraData(unittest.TestCase):
    def setUp(self):
        self.spec = E.load_spectra()

    def test_six_slits_cover_1_to_12_kHz(self):
        self.assertEqual(len(self.spec), 6)
        for key, s in self.spec.items():
            sel = (s["f_kHz"] >= 1.0) & (s["f_kHz"] <= 12.0)
            frac = np.isfinite(s["meas_A"][sel]).mean()
            self.assertGreater(frac, 0.97, key)

    def test_two_passes_agree(self):
        for key, s in self.spec.items():
            d = V.digitizing_error(s["meas_A"], s["meas_B"])
            self.assertLess(d["rms"], 0.4, key)

    def test_gk_formula_reproduces_the_drawn_predicted_curves(self):
        # The authors' dash-dot curves follow Eq. (2) with m = 8, n = 1; m = 4 is 3 dB off.
        for (fig, d, w), s in self.spec.items():
            f = s["f_kHz"]
            gk = E.tl_gk(f * 1e3, w * 1e-3, d * 1e-3, AIR.c0)
            ok = np.isfinite(s["pred_A"]) & (np.abs(np.gradient(gk, f)) < 10.0)
            self.assertGreater(ok.sum(), 50)
            err = gk[ok] - s["pred_A"][ok]
            self.assertLess(abs(err.mean()), 0.6, (fig, d, w))
            err4 = E.tl_gk(f[ok] * 1e3, w * 1e-3, d * 1e-3, AIR.c0, m=4.0) - s["pred_A"][ok]
            self.assertGreater(err4.mean(), 2.5)


class PeakShape(unittest.TestCase):
    def test_symmetric_dip_gives_ratio_one(self):
        f = np.linspace(0.5, 1.5, 2001)
        tl = 10 * np.log10(1 + ((f - 1.0) / 0.05) ** 2)
        r = E.half_widths(f, tl, 0.6, 1.4)
        self.assertAlmostEqual(r["ratio_above_below"], 1.0, places=2)
        self.assertAlmostEqual(r["half_width_below_kHz"], 0.05, places=3)

    def test_skewed_dip_gives_its_ratio(self):
        f = np.linspace(0.5, 1.5, 4001)
        g = np.where(f < 1.0, 0.05, 0.10)
        tl = 10 * np.log10(1 + ((f - 1.0) / g) ** 2)
        self.assertAlmostEqual(E.half_widths(f, tl, 0.6, 1.4)["ratio_above_below"], 2.0, places=2)

    def test_gk_dip_is_symmetric_and_the_diffuse_dip_is_not(self):
        f = np.linspace(1.35, 3.15, 801)
        gk = E.half_widths(f, E.tl_model("GK", 1e-3, 76.2e-3, f * 1e3, AIR), 1.35, 3.15)
        l1 = E.half_widths(f, E.tl_model("L1_lossy", 1e-3, 76.2e-3, f * 1e3, AIR), 1.35, 3.15)
        self.assertLess(abs(gk["ratio_above_below"] - 1.0), 0.15)
        self.assertGreater(l1["ratio_above_below"], 1.5)


class Models(unittest.TestCase):
    def test_level2_approaches_level1_for_a_long_slit_above_resonance(self):
        f = np.array([5000.0, 9000.0])
        l1 = E.tl_model("L1_lossy", 1e-3, 152.4e-3, f, AIR)
        l2 = E.tl_model("L2_lossy", 1e-3, 152.4e-3, f, AIR)
        np.testing.assert_allclose(l2, l1, atol=0.6)

    def test_gk_first_resonance_is_its_lowest_tl(self):
        f1 = E.gk_first_resonance(1e-3, 152.4e-3, AIR.c0)
        f = np.linspace(0.7 * f1, 1.5 * f1, 2001)
        self.assertAlmostEqual(f[np.argmin(E.tl_gk(f, 1e-3, 152.4e-3, AIR.c0))], f1, delta=1.0)


class StoredResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = json.loads((ROOT / "results" / "validate_E15.json").read_text())

    def test_inputs_are_the_current_data_files(self):
        self.assertEqual(self.r["inputs"], V.inputs("E15.yaml", "E15_fig2.csv", "E15_fig3.csv", "E15_fig4.csv"))

    def test_each_test_has_a_flag_that_matches_its_numbers(self):
        c = {x["id"]: x for x in self.r["criteria"]}
        self.assertEqual(set(c), {"T18-fig4-deficit", "T19-fig3-peak-skew", "T20-fig23-spectra"})
        t18 = c["T18-fig4-deficit"]
        self.assertEqual(t18["passed"], t18["value"] <= t18["threshold"])
        t19 = c["T19-fig3-peak-skew"]
        self.assertEqual(t19["passed"], all(v >= t19["threshold"] for v in t19["value"].values()))
        t20 = c["T20-fig23-spectra"]
        self.assertEqual(t20["passed"], all(t20["value"][k] < t20["threshold"][k] for k in t20["value"]))
        self.assertEqual(self.r["summary"]["failed"], [k for k, v in c.items() if not v["passed"]])

    def test_t18_rms_follows_from_the_stored_rows(self):
        rows = self.r["results"]["T18"]["rows"]
        e = np.array([x["deficit_dB"]["L2_lossy"] - x["measured_deficit_dB"] for x in rows])
        self.assertEqual(len(rows), 15)
        self.assertAlmostEqual(self.r["criteria"][0]["value"], float(np.sqrt(np.mean(e ** 2))), places=9)

    def test_t19_ratios_follow_from_the_data(self):
        spec = E.load_spectra()
        stored = self.r["criteria"][1]["value"]
        for d in (76.2, 152.4):
            s = spec[("fig3", d, 1.0)]
            lo, hi = E.measured_window(d)
            r = E.half_widths(s["f_kHz"], s["meas_A"], lo, hi)
            self.assertAlmostEqual(stored[f"d{d:g}_w1"], r["ratio_above_below"], places=9)

    def test_no_nan_in_criteria(self):
        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, float):
                self.assertTrue(math.isfinite(x))
        walk(self.r["criteria"])


if __name__ == "__main__":
    unittest.main()
