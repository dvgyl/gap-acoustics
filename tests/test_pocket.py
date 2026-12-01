"""Tests of the pocket seal study (claim C10, tests T7 and T8).

Run from the project folder:  python -m unittest tests.test_pocket
The full search runs in the study: python -m studies pocket_seal
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from gap_acoustics import Air, bands
from gap_acoustics import budget as bd
from studies import pocket_seal as ps

AIR = Air()
RESULT = Path(__file__).resolve().parent.parent / "results" / "pocket_seal.json"


class Geometry(unittest.TestCase):
    def test_level3_geometry_keeps_the_narrow_land(self):
        """The pocket mouth adds b to the depth, so the narrow land (and r) stays `land`."""
        x, land, area, pos = 0.1e-3, 24e-3, 40e-6, 0.25
        g = ps.level3_gap(x, land, area, pos)
        (br,) = g.branches
        b = ps.pocket_width(area)
        self.assertAlmostEqual(br.width, b, places=15)
        self.assertAlmostEqual(g.depth - br.width, land, places=15)
        z0 = br.position * g.depth - 0.5 * br.width
        self.assertAlmostEqual(z0, pos * land, places=15)       # source-side land is xi * l

    def test_level1_model_has_the_same_r_as_the_bare_land(self):
        x, land = 0.1e-3, 24e-3
        self.assertAlmostEqual(bd.flow_resistance(ps.pocket_gap(x, land, 40e-6, 0.5), AIR),
                               bd.flow_resistance(ps.bare_gap(x, land), AIR), delta=1e-9)

    def test_retrofit_lowers_r_and_rejects_a_pocket_that_does_not_fit(self):
        x, land, area = 0.1e-3, 24e-3, 40e-6
        g = ps.retrofit_gap(x, land, area, 0.5)
        ratio = bd.flow_resistance(g, AIR) / bd.flow_resistance(ps.bare_gap(x, land), AIR)
        self.assertAlmostEqual(ratio, (land - ps.pocket_width(area)) / land, places=12)
        self.assertIsNone(ps.retrofit_gap(x, 12e-3, 200e-6, 0.5))      # b = 20 mm > 12 mm land

    def test_spec_round_trip(self):
        g = ps.level3_gap(0.05e-3, 12e-3, 120e-6, 0.75, continuous=True)
        self.assertEqual(ps.build(json.loads(json.dumps(ps.spec(g)))), g)


class Laws(unittest.TestCase):
    def test_corner_frequency_uses_the_adiabatic_ladder_delay(self):
        """f_c = 1 / (2 pi tau_ad); tau_ad from the library's adiabatic budget (row D6)."""
        x, land, area = 0.1e-3, 24e-3, 40e-6
        for pos in (0.25, 0.5):
            for cont, s in ((False, 0.6), (True, 0.6), (True, 0.0)):
                g = ps.pocket_gap(x, land, area, pos, cont)
                b_ad = bd.audio_band_share(g, s=s, air=AIR, n=2001)["B_adiabatic"]
                tau = b_ad / (bd.DB_PER_NEPER * np.pi**2 * AIR.c0)
                self.assertAlmostEqual(ps.corner_frequency(x, land, area, pos, s, cont) * 2 * np.pi * tau, 1.0, places=9)
        mid = ps.corner_frequency(x, land, area, 0.5)
        r, c = 12 * AIR.mu * land / x**3, area / (AIR.rho0 * AIR.c0**2)
        self.assertAlmostEqual(mid / (2 / (np.pi * r * c)), 1.0, places=12)

    def test_budget_closed_form_at_mid_depth(self):
        """B = (20 / ln 10) pi^2 3 gamma (nu / c0) l V / x^3 for one pocket at mid depth."""
        x, land, area = 0.1e-3, 24e-3, 40e-6
        B = bd.budget_db_m(ps.pocket_gap(x, land, area, 0.5), air=AIR)
        closed = bd.DB_PER_NEPER * np.pi**2 * 3 * AIR.gamma * AIR.nu / AIR.c0 * land * area / x**3
        self.assertAlmostEqual(B / closed, 1.0, places=9)

    def test_one_pole_law_in_the_friction_regime(self):
        """x = 0.05 mm, pocket 4 x 10 mm in cells, land 24 mm: within 1.5 dB from f_c to 4 f_c (T7)."""
        x, land, area = 0.05e-3, 24e-3, 40e-6
        fc = ps.corner_frequency(x, land, area, 0.5)
        self.assertLess(x, 2 * float(AIR.delta_v(fc)))
        c = bands.centres(20.0, 20000.0)
        use = (c >= fc) & (c <= 4 * fc)
        nom = bands.nominal(20.0, 20000.0)[use]
        il = ps.band_il_angle(ps.pocket_gap(x, land, area, 0.5), ps.bare_gap(x, land), nom, 0.0)
        self.assertLess(np.max(np.abs(il - ps.one_pole_band(nom, fc))), 1.5)


@unittest.skipUnless(RESULT.exists(), "results/pocket_seal.json not written yet")
class StoredResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RESULT) as fh:
            cls.doc = json.load(fh)
        cls.data = cls.doc["data"]

    def test_tests_are_stored_with_pass_or_fail(self):
        t = self.data["tests"]
        for k in ("T7", "T8_level1", "T8_level3", "T8", "T8_per_clearance"):
            self.assertIn(k, t)
        self.assertIn(t["T7"]["pass"], (True, False))
        self.assertIn(t["T8_level1"]["pass"], (True, False, None))
        self.assertEqual(len(t["T8_per_clearance"]), len(ps.X_STUDY))
        self.assertIn("source_sha256", self.doc["code_version"])

    def test_T7_rows_follow_the_criterion(self):
        t7 = self.data["tests"]["T7"]
        worst = max(r["max_abs_error_dB"] for r in t7["rows"])
        self.assertAlmostEqual(worst, t7["max_abs_error_dB"], places=12)
        self.assertEqual(t7["pass"], worst <= ps.T7["tolerance_dB"])
        for r in t7["rows"]:
            self.assertLessEqual(r["x_over_delta_v_at_f_c"], ps.T7["max_x_over_delta_v"] + 1e-12)

    def test_harm_of_one_design_is_reproduced(self):
        d = next(d for d in self.data["designs"] if abs(d["x_m"] - 0.2e-3) < 1e-12 and d["land"] == 24e-3
                 and d["area"] == 40e-6 and d["position"] == 0.5 and not d["continuous"])
        a_b = ps.band_leak(ps.bare_gap(0.2e-3, 24e-3))
        a_p = ps.band_leak(ps.pocket_gap(0.2e-3, 24e-3, 40e-6, 0.5, False))
        tl = ps.tau_flat(40.0)
        harm = float(np.max(ps.door_R(tl, a_b) - ps.door_R(tl, a_p)))
        self.assertAlmostEqual(harm, d["door"]["flat_40"]["harm_dB"], places=6)

    def test_stored_breach_width_meets_the_target(self):
        j = int(np.nonzero(ps.BANDS == 4000.0)[0][0])
        b = self.data["bare_breach"]["24"]["40"][j]
        self.assertIsNotNone(b["width_m"])
        leak = ps.band_leak_one(ps.bare_gap(b["width_m"], 24e-3), j)
        self.assertAlmostEqual(leak / ps._target(40.0), 1.0, delta=2e-3)

    def test_best_pocket_is_free_of_harm_or_absent(self):
        t8 = self.data["tests"]["T8_level1"]
        fams = {f["key"]: f for f in self.data["families"]}
        free = [f for f in fams.values() if f["harm"]["40"]["free_of_harm"]]
        self.assertEqual(t8["n_free_of_harm"], len(free))
        if t8["best"] is None:
            self.assertEqual(free, [])
        else:
            self.assertTrue(fams[t8["best"]["family"]]["harm"]["40"]["free_of_harm"])
            self.assertEqual(t8["best"]["min_ratio"], max(f["min_ratio_T8"] for f in free))

    def test_level3_correction_is_consistent(self):
        t = self.data["tests"]["T8_level3"]
        if t["status"] != "done":
            self.skipTest("level-3 runs not stored yet")
        for row in t["bands"].values():
            for kind in ("bare", "pocket"):
                r = row.get(kind, {})
                if r.get("width_level3_m"):
                    want = r["width_level1_m"] * r["leak_ratio_level3_to_level1"] ** (-1.0 / r["exponent_p"])
                    self.assertAlmostEqual(r["width_level3_m"] / want, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
