"""Tests of the door rule study (rating-based gap widths, sensitivity, direction of the validation misses).

Run from the project folder:  python -m unittest tests.test_door_rule
The study itself:             python -m studies door_rule
The checks below evaluate the channel model directly, without the spline tables of the study.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
from scipy import interpolate

from gap_acoustics import SlitGap, bands, leak_area
from studies import door_rule as dr

RESULT = Path(__file__).resolve().parent.parent / "results" / "door_rule.json"
VALIDATION_SETS = ("E1", "E2", "E3", "E7", "E8", "E15")


def load():
    with open(RESULT) as fh:
        return json.load(fh)


def direct_leak(w, mount, freqs=dr.FREQS, lossy=True):
    return np.asarray(leak_area(SlitGap.straight(w, dr.DEPTH, mount=mount), freqs, dr.AIR, lossy), float)


class Units(unittest.TestCase):
    def test_wedge_of_a_power_law_gives_the_jensen_factor(self):
        """For A' = w^p the wedge from 0 to 2 w gives 2^p / (p + 1) times the uniform gap (M_3 = 2)."""
        for p in (2, 3, 6):
            t = dr.LeakTable.__new__(dr.LeakTable)
            t.w = np.geomspace(1e-9, 1.0, 50)
            t.spline = interpolate.CubicSpline(np.log(t.w), p * np.log(t.w)[:, None] * np.ones((1, 2)), axis=0)
            w = 1e-3
            self.assertAlmostEqual(float(t.wedge(w)[0] / t.uniform(w)[0]), 2**p / (p + 1), places=6)

    def test_first_crossing_reports_out_of_range(self):
        grid = np.geomspace(1.0, 10.0, 11)
        self.assertIsNone(dr.first_crossing(lambda x: -1.0, grid)[0])     # already crossed at the lower end
        self.assertIsNone(dr.first_crossing(lambda x: 1.0, grid)[0])      # never crosses
        x, mono = dr.first_crossing(lambda x: 3.0 - x, grid)
        self.assertAlmostEqual(x, 3.0, places=8)
        self.assertTrue(mono)

    def test_power_law_change(self):
        """+3 dB of leak on a w^6 law: width x 10^(-0.05); -3 dB: x 10^(0.05)."""
        ch = dict(zip(dr.ERRORS_DB, dr.power_law_change(6)))
        self.assertAlmostEqual(ch[3.0], 10 ** (-0.05) - 1, places=12)
        self.assertAlmostEqual(ch[-3.0], 10 ** 0.05 - 1, places=12)


class Result(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = load()
        cls.d = cls.doc["data"]

    def test_inputs(self):
        inp = self.doc["inputs"]
        self.assertAlmostEqual(inp["perimeter_m"], 6.0, places=12)
        self.assertAlmostEqual(inp["area_m2"], 1.89, places=12)
        self.assertEqual(inp["door_Rw"], [30, 40, 50])
        self.assertIn("code_version", self.doc)
        for part in ("rating_widths", "rule_0p1mm", "door_4kHz_band", "sensitivity", "validation_direction", "findings"):
            self.assertIn(part, self.d)

    def test_numerics(self):
        n = self.d["numerics"]
        self.assertLess(max(n["spline_error_dB"].values()), 0.01)
        self.assertLess(n["wedge_quadrature_change_dB"], 0.001)
        self.assertTrue(n["ratings_monotonic_on_search_grid"])

    def test_widths_are_ordered(self):
        """Floor and wedge leak more than the uniform mid-wall gap; heavier doors tolerate less."""
        rw = self.d["rating_widths"]
        for door in rw.values():
            c = door["cases"]
            for which in dr.RATINGS:
                w = {k: c[k][which]["width_mean_m"] for k in dr.CASES}
                self.assertLess(w["floor"], w["mid_wall"])
                self.assertLess(w["wedge"], w["mid_wall"])
                self.assertLess(w["floor_wedge"], min(w["floor"], w["wedge"]))
        for case in dr.CASES:
            for which in dr.RATINGS:
                ws = [rw[f"Rw{r}"]["cases"][case][which]["width_mean_m"] for r in dr.DOOR_RW]
                self.assertTrue(ws[0] > ws[1] > ws[2])

    def test_uniform_width_with_direct_model(self):
        """At the stored R_w 40 mid-wall widths the directly evaluated door loses 1 dB of R_w and of STC."""
        door = dr.RatedDoor(40)
        c = self.d["rating_widths"]["Rw40"]["cases"]["mid_wall"]
        for which in dr.RATINGS:
            w = c[which]["width_mean_m"]
            r = door.ratings(dr.PERIMETER * direct_leak(w, "mid"))
            self.assertAlmostEqual(door.sealed[which] - r[which], 1.0, delta=0.005)

    def test_floor_wedge_width_with_direct_model(self):
        """R_w 50 floor plus wedge, STC: an independent wedge integral of the direct model gives 1 dB."""
        door = dr.RatedDoor(50)
        w = self.d["rating_widths"]["Rw50"]["cases"]["floor_wedge"]["STC"]["width_mean_m"]
        x, g = np.polynomial.legendre.leggauss(40)
        u, g = 0.5 * (x + 1.0), 0.5 * g
        total = np.zeros(dr.FREQS.size)
        for ui, gi in zip(u, g):
            wi = 2.0 * w * ui
            if wi < 0.5e-6:
                continue
            total += gi * ((dr.PERIMETER - dr.FLOOR_LENGTH) * direct_leak(wi, "mid") + dr.FLOOR_LENGTH * direct_leak(wi, "edge"))
        self.assertAlmostEqual(door.sealed["STC"] - door.ratings(total)["STC"], 1.0, delta=0.01)

    def test_rule_statement_matches_the_widths(self):
        """A case fails the 0.1 mm rule exactly when its 1 dB mean width is below 0.1 mm."""
        rule = self.d["rule_0p1mm"]
        fails = {(f["door"], f["case"], f["rating"]) for f in rule["fails"]}
        expect = {(door, case, which) for door, v in self.d["rating_widths"].items() for case, c in v["cases"].items()
                  for which in dr.RATINGS if c[which]["width_mean_m"] < dr.RULE_WIDTH}
        self.assertEqual(fails, expect)
        self.assertEqual(len(rule["holds"]) + len(rule["fails"]), 3 * 4 * 2)

    def test_sensitivity_widths_meet_their_targets(self):
        """R_w 40 floor, R_w: with e = +3 dB of extra leak the door loses 1 dB at the stored width."""
        door = dr.RatedDoor(40)
        s = self.d["rating_widths"]["Rw40"]["cases"]["floor"]["Rw"]["sensitivity"]
        w = s["width_mean_m"][s["error_dB"].index(3.0)]
        leak = (dr.PERIMETER - dr.FLOOR_LENGTH) * direct_leak(w, "mid") + dr.FLOOR_LENGTH * direct_leak(w, "edge")
        self.assertAlmostEqual(door.sealed["Rw"] - door.ratings(leak, 10 ** 0.3)["Rw"], 1.0, delta=0.005)


class Slide3AndRegimes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()["data"]

    def test_R_w_40_door_loses_1dB_at_4kHz(self):
        s = self.d["door_4kHz_band"]["doors"]["Rw40"]
        door = dr.RatedDoor(40)
        i = list(dr.RATING_BANDS).index(4000.0)
        pts = dr.PTS[i]
        tau_leaf = door.tau_leaf.reshape(dr.PTS.shape)[i]
        for key, lossy in (("width_1dB_real_air_m", True), ("width_1dB_ideal_air_m", False)):
            tau = tau_leaf + dr.PERIMETER * direct_leak(s[key], "mid", pts, lossy) / dr.AREA
            loss = 10 * np.log10(np.mean(tau) / np.mean(tau_leaf))
            self.assertAlmostEqual(loss, 1.0, delta=1e-4)
        self.assertGreater(s["real_over_ideal"], 100.0)

    def test_flat_leaf_widths_meet_their_targets(self):
        """Each regime width with level error e: band leak x 10^(e/10) x L / S = eps tau_leaf."""
        reg = self.d["sensitivity"]["regimes"]
        cases = [reg["headline_40dB_4kHz"], reg["friction_w6"]["flat_50dB_4kHz"], reg["resonant_w3"]["flat_20dB_4kHz"],
                 reg["plug_w2"]["flat_30dB_1kHz"]]
        for c in cases:
            pts = bands.band_points([c["band_hz"]], dr.N_BAND)[0]
            for e, w in zip(dr.ERRORS_DB, c["width_with_error_m"]):
                lhs = dr.band_leak(w, pts, True) * 10 ** (e / 10) * c["gap_length_m"] / dr.AREA
                rhs = dr.EPS * 10 ** (-c["leaf_R_dB"] / 10)
                self.assertAlmostEqual(lhs / rhs, 1.0, delta=1e-6)

    def test_regime_slopes(self):
        reg = self.d["sensitivity"]["regimes"]
        self.assertGreater(reg["friction_w6"]["flat_50dB_4kHz"]["local_slope"], 5.5)
        self.assertTrue(4.0 < reg["headline_40dB_4kHz"]["local_slope"] < 5.5)
        self.assertTrue(2.5 < reg["resonant_w3"]["flat_30dB_4kHz"]["local_slope"] < 4.0)
        self.assertTrue(1.8 < reg["plug_w2"]["flat_30dB_1kHz"]["local_slope"] < 2.5)

    def test_breach_json_is_reproduced(self):
        chk = self.d["sensitivity"]["breach_json_check"]
        if not chk["available"]:
            self.skipTest("results/breach.json not present")
        self.assertLess(abs(chk["rel_difference"]), 1e-6)


class ValidationDirection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = load()["data"]["validation_direction"]
        cls.files = {s: dr._load(f"validate_{s}") for s in VALIDATION_SETS}

    def test_every_stored_criterion_has_a_row(self):
        stored = {c["id"] for f in self.files.values() for c in f["criteria"]}
        rows = {r["criterion"] for r in self.v["rows"] if not r["post_hoc"]}
        self.assertEqual(rows, stored)
        self.assertEqual(len(stored), 24)

    def test_failed_criteria_match_the_files(self):
        failed = {c["id"] for f in self.files.values() for c in f["criteria"] if not c["passed"]}
        self.assertEqual(set(self.v["failed_stored_criteria"]), failed)

    def test_sign_convention(self):
        rows = {(r["criterion"], r["quantity"]): r for r in self.v["rows"]}
        narrow = next(r for (c, q), r in rows.items() if c == "E2-fig6-peaks" and "d4.4mm" in q)
        self.assertGreater(narrow["model_minus_reference_dB"], 0.5)            # narrow tubes transmit more than the model
        self.assertIn("under-predicts", narrow["direction"])
        e7 = next(r for (c, q), r in rows.items() if c == "E7-rating-mean")
        self.assertLess(e7["model_minus_reference_dB"], -0.5)
        self.assertIn("over-predicts", e7["direction"])

    def test_budget_rows(self):
        e16 = dr._load("validate_E16")
        self.assertEqual(len(self.v["budget_rows"]), len(e16["criteria"]))
        for r in self.v["budget_rows"]:
            if not r["passed"]:
                self.assertGreater(r["share_of_bound"], 1.0)


class AgainstMeasurementsAndErrors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()["data"]
        cls.v = cls.d["validation_direction"]

    def test_direction_count_adds_up(self):
        am = self.v["against_measurements"]
        self.assertEqual(am["n_kept"] + am["n_left_out"], am["n_failed_stored"])
        self.assertEqual(am["n_less"] + am["n_more"] + am["n_no_clear_bias"], am["n_kept"])
        for cid, what in am["left_out"].items():
            self.assertNotEqual(what, dr.COMPARED["measured"])
        for cid in am["model_leaks_less"] + am["model_leaks_more"] + am["no_clear_bias"]:
            self.assertEqual(self.v["failed_stored_criteria"][cid]["compared_with"], dr.COMPARED["measured"])

    def test_calculated_graph_rows_are_not_measurements(self):
        for r in self.v["rows"]:
            if r["reference"] == "Gomperts' calculation":
                self.assertEqual(r["compared_with"], dr.COMPARED["graph"])

    def test_measured_errors_are_the_largest_rows(self):
        me = self.v["measured_errors"]
        meas = [r for r in self.v["rows"] if r["compared_with"] == dr.COMPARED["measured"] and not r["post_hoc"]
                and isinstance(r["model_minus_reference_dB"], (int, float))]
        self.assertAlmostEqual(me["largest_series_mean"]["dB"],
                               max(r["model_minus_reference_dB"] for r in meas if r["statistic"] == "mean"), places=12)
        self.assertGreaterEqual(me["worst_single_point"]["dB"], me["largest_series_mean"]["dB"])

    def test_error_rerun_uses_the_stored_errors(self):
        er = self.d["error_rerun"]
        self.assertEqual([x["error_dB"] for x in er["errors"][1:]],
                         [e for _, e in dr.error_list(self.v)])
        self.assertEqual(er["errors"][0]["n_hold"], len(self.d["rule_0p1mm"]["holds"]))
        for x in er["errors"]:
            self.assertEqual(x["n_cases"], 24)
        holds = [x["n_hold"] for x in er["errors"]]
        self.assertEqual(holds, sorted(holds, reverse=True))          # more leak never helps

    def test_error_rerun_case_with_direct_model(self):
        """R_w 50 mid-wall STC at the worst measured point: the direct model gives the stored loss at 0.1 mm."""
        x = self.d["error_rerun"]["errors"][-1]
        c = next(c for c in x["cases"] if c["door"] == "Rw50" and c["case"] == "mid_wall" and c["rating"] == "STC")
        door = dr.RatedDoor(50)
        r = door.ratings(dr.PERIMETER * direct_leak(dr.RULE_WIDTH, "mid"), 10 ** (x["error_dB"] / 10))
        self.assertAlmostEqual(door.sealed["STC"] - r["STC"], c["loss_mean_dB"], delta=0.005)

    def test_preset_flags_follow_the_numbers(self):
        er = self.d["error_rerun"]
        worst = er["errors"][-1]
        ok = all(c["holds_mean"] for c in worst["cases"] if c["door"] in ("Rw30", "Rw40"))
        self.assertEqual(er["preset_flag"]["verdict"], ok)
        td = self.d["thick_door"]
        self.assertEqual(td["preset_flag"]["verdict"], td["doors"]["Rw40"]["Rw"]["real_over_ideal"] >= dr.THICK_FLAG_RATIO)

    def test_thick_door_width_with_direct_model(self):
        """54 mm gap, R_w 40 door, real air: the stored R_w width loses 1 dB in the direct model."""
        w = self.d["thick_door"]["doors"]["Rw40"]["Rw"]["width_real_m"]
        door = dr.RatedDoor(40)
        leak = np.asarray(leak_area(SlitGap.straight(w, dr.THICK_DEPTH), dr.FREQS, dr.AIR, True), float)
        self.assertAlmostEqual(door.sealed["Rw"] - door.ratings(dr.PERIMETER * leak)["Rw"], 1.0, delta=0.005)
        self.assertLess(self.d["thick_door"]["f1_normal_real_air_hz"], 3150 * 2 ** (1 / 6))

if __name__ == "__main__":
    unittest.main()
