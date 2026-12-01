"""Unit tests for studies/validate_devices.py (E19, E18, and published device table)."""
import json
import unittest
from pathlib import Path

from studies import validate_devices as vd

RESULTS = Path(__file__).resolve().parents[1] / "results" / "validate_devices.json"


class ValidateDevicesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored = json.loads(RESULTS.read_text())
        cls.data = cls.stored["data"]

    def test_e19_coverage_and_pass_agreement(self):
        e19 = self.data["E19"]
        self.assertGreaterEqual(e19["n_devices"], 5)
        self.assertGreaterEqual(e19["n_groups"], 3)
        for dev in e19["devices"]:
            self.assertLess(dev["pass_rel_diff"], 0.03, dev["name"])
            self.assertGreaterEqual(dev["octaves"], 2.0 - 1e-6, dev["name"])
            self.assertIn(dev["T45_status"], ("pass", "fail"))

    def test_e19_failures_stay_visible(self):
        e19 = self.data["E19"]
        statuses = {d["name"]: d["T45_status"] for d in e19["devices"]}
        self.assertEqual(statuses["Dong 2021 Fig. 1d (16-resonator hybrid)"], "pass")
        self.assertEqual(statuses["Dong 2021 Fig. 4d (64-resonator hybrid)"], "pass")
        self.assertEqual(statuses["Lloyd 2026 Fig. 8a (5x5 annular slit silencer)"], "pass")
        # Wang & Mao PMMA tube low-frequency excess remains explicitly recorded as fail
        self.assertEqual(statuses["Wang & Mao 2021 Fig. 13a (1 absorber + 3 mm sponge)"], "fail")
        self.assertIn("fail", e19["T45_overall"])

    def test_e18_honest_scope_and_budget_exceedance(self):
        e18 = self.data["E18"]
        self.assertIn("200 Hz", e18["scope"])
        self.assertTrue(e18["T46b_sign_above_400Hz"]["passed"])
        self.assertTrue(e18["T46c_budget_exceedance"]["exceeds_bound"])

    def test_published_device_table_reproducible(self):
        fresh = vd.published_metamaterial_table()
        stored = self.data["published_device_table"]
        self.assertEqual(len(fresh), len(stored))
        for a, b in zip(fresh, stored):
            self.assertEqual(a["name"], b["name"])
            self.assertAlmostEqual(a["r_norm"], b["r_norm"], places=12)
            self.assertAlmostEqual(a["B_wall_comp_db_m"], b["B_wall_comp_db_m"], places=10)
            self.assertLess(a["wall_compliance_survival_pct"], 0.1)


if __name__ == "__main__":
    unittest.main()
