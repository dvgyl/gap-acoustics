"""Tests of the groove and comb study (claims C7a to C7c, tests T6 and T9) and of door_outcome.

Run from the project folder:  python -m unittest tests.test_groove
Slow check (one live level-3 solve against the stored value):
    GAP_SLOW=1 python -m unittest tests.test_groove
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from gap_acoustics import Air
from gap_acoustics import budget as bd
from gap_acoustics.incidence import sigma_tl
from studies import groove as gr

AIR = Air()
SLOW = os.environ.get("GAP_SLOW", "") not in ("", "0")
RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULT = RESULTS / "groove.json"
DOOR = RESULTS / "door_outcome.json"
FAST = {"f_min": 1e-2, "f_max": 3e7, "n": 100001}


def _level3():
    if not RESULT.exists():
        return None
    with open(RESULT) as fh:
        l3 = json.load(fh)["data"]["level3"]
    return l3 if l3.get("complete") else None


class Level1(unittest.TestCase):
    def test_first_resonance_of_the_bare_gap(self):
        self.assertTrue(3700.0 < gr.first_resonance() < 3900.0)

    def test_C7a_lossless_groove_has_no_net_gain(self):
        """Lossless groove: pink-noise net gain over 1 to 8 kHz at most 2 dB, diffuse and at two angles."""
        g = gr.with_branches(gr.LOSSLESS_GROOVE)
        diffuse = gr.net_gain(gr.band_mean_leak(gr.bare(), gr.C7A_BANDS, False), gr.band_mean_leak(g, gr.C7A_BANDS, False))
        self.assertLessEqual(diffuse["pink_dB"], gr.C7A_MAX_DB)
        for s in (0.0, 0.6):
            v = gr.net_gain(gr.band_mean_sigma(gr.bare(), gr.C7A_BANDS, s, False), gr.band_mean_sigma(g, gr.C7A_BANDS, s, False))
            self.assertLessEqual(v["pink_dB"], gr.C7A_MAX_DB)

    def test_lossless_groove_moves_the_worst_band_down(self):
        g = gr.with_branches(gr.LOSSLESS_GROOVE)
        fc = gr.BANDS
        r_b = -10 * np.log10(gr.band_mean_leak(gr.bare(), fc, False) / gr.GAP_W)
        r_g = -10 * np.log10(gr.band_mean_leak(g, fc, False) / gr.GAP_W)
        self.assertLess(fc[np.argmin(r_g)], fc[np.argmin(r_b)])
        self.assertLess(abs(r_g.min() - r_b.min()), 2.0)          # the passband is moved, not removed

    def test_lossless_full_axis_integral_is_zero(self):
        res = bd.il_integral(gr.with_branches(gr.LOSSLESS_GROOVE), None, 0.0, False, AIR, **FAST)
        self.assertLess(abs(res.total), 5e-3 * res.gain)

    def test_cells_equal_continuous_at_normal_incidence(self):
        f = np.geomspace(100.0, 10000.0, 50)
        a = sigma_tl(gr.comb("C16", True), f, 0.0, AIR, True)
        b = sigma_tl(gr.comb("C16", False), f, 0.0, AIR, True)
        np.testing.assert_allclose(a, b, rtol=1e-12)

    def test_comb_budget_is_tiny_for_a_2mm_gap(self):
        """C9b: B of the round-1 comb in a 2 mm gap is of order 0.004 dB m."""
        self.assertLess(bd.budget_db_m(gr.comb("C16"), air=AIR), 0.01)


@unittest.skipUnless(RESULT.exists(), "results/groove.json not written yet")
class StoredResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULT) as fh:
            cls.data = json.load(fh)["data"]

    def test_tests_are_stored(self):
        for k in ("C7a", "C7b", "C7c", "T6", "T9"):
            self.assertIn(k, self.data["tests"])
            self.assertIn("pass", self.data["tests"][k])

    def test_best_comb_follows_the_rule(self):
        rank = self.data["door"]["cases"]["floor sealed"]["Rw40"]
        best = max((k for k in rank if k != "bare"),
                   key=lambda k: (rank[k]["dSTC"], rank[k]["dRw"], rank[k]["worst_band_change_dB"]))
        self.assertEqual(self.data["door"]["best_comb"], best)

    def test_every_treatment_has_a_full_axis_integral(self):
        for c in self.data["combs"].values():
            for layout in ("continuous", "cells"):
                b = c[layout]["budget"]
                self.assertAlmostEqual(b["total_dB_m"], b["B_dB_m"], delta=0.01 * b["gain_dB_m"] + 1e-3)


@unittest.skipUnless(_level3() is not None, "level-3 runs not stored yet (python -m studies.groove level3)")
class StoredLevel3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULT) as fh:
            cls.data = json.load(fh)["data"]
        cls.l3 = cls.data["level3"]
        cls.sw = {s["id"]: s for s in cls.l3["sweeps"]}

    def test_T6_integrals_are_reproduced_from_the_stored_sigma(self):
        f = np.asarray(self.l3["frequencies_hz"])
        for row in self.data["tests"]["T6"]["rows"]:
            s = self.sw[row["design"]]
            ref = self.sw[s["ref"]]
            k = f"{row['s']:g}"
            il3 = 10 * np.log10(np.asarray(ref["sigma"][k]) / np.asarray(s["sigma"][k]))
            self.assertAlmostEqual(bd.wavelength_integral(f, il3, AIR), row["integral_level3_dB_m"], places=9)
            self.assertEqual(row["pass"], abs(row["difference_dB_m"]) <= row["tolerance_dB_m"])

    def test_T9_gain_is_reproduced_from_the_stored_sigma(self):
        f = np.asarray(self.l3["frequencies_hz"])
        for k, row in self.data["tests"]["T9"]["rows"].items():
            for band, gain in row["gain_level3_dB"].items():
                b = float(band)
                m = gr._band_means(f, self.sw["bare 2mm"]["sigma"][k], [b])[0] / gr._band_means(f, self.sw["C16"]["sigma"][k], [b])[0]
                self.assertAlmostEqual(10 * np.log10(m), gain, places=9)

    def test_energy_balance_of_the_level3_runs(self):
        for s in self.l3["sweeps"]:
            self.assertLess(s["max_abs_balance"], 1e-6)

    @unittest.skipUnless(SLOW, "slow: set GAP_SLOW=1")
    def test_one_level3_point_is_reproduced(self):
        from gap_acoustics.fem import slns
        s = self.sw["bare 2mm"]
        f = s["f_hz"][-1]
        val = slns.sigma_slns(gr.bare(), f, 0.0, AIR, True, **gr.L3_OPTIONS)
        self.assertAlmostEqual(val / s["sigma"]["0"][-1], 1.0, places=6)


@unittest.skipUnless(DOOR.exists(), "results/door_outcome.json not written yet")
class DoorOutcome(unittest.TestCase):
    def test_sealed_door_is_best_and_gaps_cost(self):
        with open(DOOR) as fh:
            d = json.load(fh)["data"]
        for rw, row in d["doors"].items():
            self.assertGreaterEqual(row["sealed"]["Rw"], row["gaps"]["Rw"])
            self.assertGreaterEqual(row["sealed"]["STC"], row["gaps"]["STC"])
        self.assertIn(d["C8"]["pass"], (True, False))


if __name__ == "__main__":
    unittest.main()
