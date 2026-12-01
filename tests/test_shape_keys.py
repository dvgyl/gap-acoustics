"""Tests of the ideal-air shape series and shape keys (equal_area) and of the ajar door (ajar_door):
the corner-exit headline, the flat-exit sensitivity, F10 on one reference, the straight control and the error rerun.

Run from the project folder:  python -m unittest tests.test_shape_keys
"""
from __future__ import annotations

import json
import unittest

import numpy as np

from gap_acoustics import bands
from gap_acoustics import modematch as mm
from studies import RESULTS
from studies import ajar_door as aj
from studies import equal_area as ea


def load(name):
    with open(RESULTS / f"{name}.json") as fh:
        return json.load(fh)


class EqualAreaIdealAir(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load("equal_area")["data"]
        cls.b = cls.d["F7"]["bands"]
        cls.k = cls.d["shape_keys"]

    def test_ideal_band_value_with_direct_model(self):
        """0.5 mm x 1.8 m slit, 4 kHz band, ideal air at level 2: band mean of the direct model."""
        i = self.b["bands_Hz"].index(4000.0)
        pts = bands.band_points([4000.0], self.b["points_per_band"])[0]
        direct = np.mean([mm.finite_slit_leak_area(0.5e-3, ea.DEPTH, 1.8, f, ea.AIR, lossy=False) for f in pts])
        self.assertAlmostEqual(self.b["series"]["slit_0.5mm_1.8m"]["ideal_m2"][i] / direct, 1.0, places=9)

    def test_boundary_layers_only_lower_the_slit_leak_at_4k(self):
        for name, r in self.k["slits_real_over_ideal_4k"].items():
            self.assertLess(r, 1.0, name)
        r = self.k["slits_real_over_ideal_4k"]
        self.assertLess(r["slit_0.5mm_1.8m"], r["slit_1mm_0.9m"])
        self.assertLess(r["slit_1mm_0.9m"], r["slit_3mm_0.3m"])

    def test_keys_follow_the_band_series(self):
        P = {k: np.asarray(v["preferred_m2"]) for k, v in self.b["series"].items()}
        fb = self.b["bands_Hz"]
        self.assertEqual(self.k["hole_peak_band_hz"], fb[int(np.argmax(P["hole_1"]))])
        lo, hi = fb.index(self.k["hole_leaks_most_from_hz"]), fb.index(self.k["hole_leaks_most_to_hz"])
        for j in range(lo, hi + 1):
            self.assertEqual(max(P, key=lambda n: P[n][j]), "hole_1")
        self.assertNotEqual(max(P, key=lambda n: P[n][lo - 1]), "hole_1")
        self.assertTrue(fb[lo - 1] < self.k["hole_over_short_slit_crossing_hz"] < fb[lo + 1])
        T = self.d["row_channels"]["rows"]["holes_100"]["T_lossy"]
        self.assertAlmostEqual(self.k["row100_T_max_real"], max(T), places=12)


class AjarDoorParts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load("ajar_door")["data"]

    def test_f10_has_the_2mm_stop_opening(self):
        xs = [s["x_m"] for k, s in self.d["F10"]["series"].items() if k != "straight"]
        self.assertIn(2e-3, xs)
        self.assertEqual(xs, sorted(xs))

    def test_rw50_is_stricter_than_rw40(self):
        v = self.d["F11"]["variants"]
        for variant in ("sealed_bottom", "hinged"):
            self.assertLess(v[variant]["50"]["breach"]["Rw_1dB_m"], v[variant]["40"]["breach"]["Rw_1dB_m"])

    @staticmethod
    def _rw_drop(gap, w, exit_, Rw=40):
        """Drop of the unrounded R_w when the gap of width w runs along the stop (direct model, no table)."""
        m = aj.DoorModel.__new__(aj.DoorModel)
        m.pts = bands.band_points(aj.RATING_BANDS, aj.N_BAND)
        m.f = m.pts.ravel()
        m.tau_leaf = {Rw: aj.leaf_for_Rw(Rw, air=aj.AIR).tau(m.f, aj.AIR)}
        leak = aj.STOP_LENGTH * aj.leak_per_metre(gap(w), m.f, exit_=exit_)
        return m.ratings(Rw, np.zeros_like(m.f))["Rw_cont"] - m.ratings(Rw, leak)["Rw_cont"]

    def test_headline_uses_the_corner_exit(self):
        """R_w 40, sealed bottom: the stored F11 width lowers the unrounded R_w by 1 dB with the corner exit."""
        self.assertEqual(self.d["F11"]["exit"], "corner")
        self.assertEqual(self.d["F11_flat_exit"]["exit"], "flat")
        w = self.d["F11"]["variants"]["sealed_bottom"]["40"]["breach"]["Rw_1dB_m"]
        self.assertAlmostEqual(self._rw_drop(aj.l_gap, w, "corner"), 1.0, delta=0.02)   # table and bisection step

    def test_corner_exit_is_stricter_than_the_flat_exit(self):
        s = self.d["exit_sensitivity"]["variants"]["sealed_bottom"]
        for Rw in ("30", "40", "50"):
            c = self.d["F11"]["variants"]["sealed_bottom"][Rw]["breach"]["Rw_1dB_m"]
            f = self.d["F11_flat_exit"]["variants"]["sealed_bottom"][Rw]["breach"]["Rw_1dB_m"]
            self.assertLess(c, f)
            self.assertAlmostEqual(s[Rw]["Rw_1dB_m"], c / f, places=12)

    def test_level3_lies_closer_to_the_corner_exit(self):
        """The stored level-3 block is kept, and its peak is nearer the corner exit than the flat exit."""
        self.assertTrue(self.d["level3"]["run"])
        for row, cmp in zip(self.d["level3"]["rows"], self.d["level3_vs_level1"]["rows"]):
            self.assertEqual(row["x_m"], cmp["x_m"])
            self.assertAlmostEqual(cmp["peak_level3"], max(row["sigma_level3"]), places=15)
            self.assertLess(abs(cmp["l3_over_corner_dB"]), 1.0)
            self.assertGreater(cmp["l3_over_flat_dB"], 2.0)

    def test_f10_stores_both_exits_against_one_clearance(self):
        F = self.d["F10"]
        st = np.asarray(F["series"]["straight"]["R_ref_clearance_band"])
        for k, s in F["series"].items():
            if k == "straight":
                self.assertNotIn("leak_per_m_fine_corner_exit", s)
                continue
            A = np.asarray(s["leak_per_m_fine_corner_exit"])
            self.assertEqual(len(A), len(F["f_Hz"]))
            np.testing.assert_allclose(s["R_ref_clearance_fine_corner_exit"], -10 * np.log10(A / aj.CLEARANCE), rtol=1e-12)
            np.testing.assert_allclose(s["cut_vs_straight_band_corner_exit"],
                                       np.asarray(s["R_ref_clearance_band_corner_exit"]) - st, atol=1e-9)
        # the nearly shut door leaks less than the open straight gap in every band from 2 kHz up
        s = F["series"]["x_0.1mm"]
        b = F["bands_Hz"]
        for band in (2000.0, 2500.0, 3150.0, 4000.0):
            self.assertGreater(s["cut_vs_straight_band_corner_exit"][b.index(band)], 0.0)

    def test_control_factors_multiply_to_the_total(self):
        c = self.d["straight_control"]
        self.assertEqual(c["stop_length_m"], aj.STOP_LENGTH)
        for Rw, f in c["factors"].items():
            for which, x in f.items():
                self.assertAlmostEqual(x["land"] * x["corner"] * x["qw"], x["total"], places=10)
                for k in ("land", "corner", "qw"):
                    self.assertGreater(x[k], 1.0, f"{Rw} {which} {k}")

    def test_control_width_with_direct_model(self):
        """R_w 40: the stored 12 mm corner-exit control width lowers the unrounded R_w by 1 dB."""
        w = self.d["straight_control"]["gaps"]["land_12mm_corner"]["40"]["Rw_1dB_m"]
        self.assertAlmostEqual(self._rw_drop(aj.straight_land, w, "corner"), 1.0, delta=0.02)

    def test_error_rerun_reads_door_rule(self):
        stored = [x["error_dB"] for x in load("door_rule")["data"]["error_rerun"]["errors"]]
        for key, exit_ in (("error_rerun", "corner"), ("error_rerun_flat_exit", "flat")):
            er = self.d[key]
            self.assertTrue(er["run"])
            self.assertEqual(er["exit"], exit_)
            self.assertEqual([x["error_dB"] for x in er["errors"]], stored)
            for e0, e1 in zip(er["errors"], er["errors"][1:]):
                for a, b in zip(e0["cases"], e1["cases"]):
                    if a["width_1dB_m"] and b["width_1dB_m"]:
                        self.assertLessEqual(b["width_1dB_m"], a["width_1dB_m"] * (1 + 1e-9))

    def test_error_rerun_widths_equal_f11_at_zero_error(self):
        none = next(e for e in self.d["error_rerun"]["errors"] if e["name"] == "none")
        for c in none["cases"]:
            w = self.d["F11"]["variants"][c["variant"]][c["door"][2:]]["breach"][f"{c['rating']}_1dB_m"]
            self.assertAlmostEqual(c["width_1dB_m"], w, places=12)


if __name__ == "__main__":
    unittest.main()
