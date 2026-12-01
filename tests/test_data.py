"""Checks of the digitized validation data in data/ and of the validation result files.

These tests do not run the model. They check that each data set is complete,
that the two digitizing passes agree, that exact table values are read
correctly, and that each validation result stores every criterion with a
pass or fail flag.
"""
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studies"))
sys.path.insert(0, str(ROOT))

import validate_common as V  # noqa: E402


def finite(x):
    return isinstance(x, float) and math.isfinite(x)


def diffs(rows, a, b):
    return [r[a] - r[b] for r in rows if finite(r[a]) and finite(r[b])]


class TestYamlLoader(unittest.TestCase):
    def test_every_source_has_metadata(self):
        for sid in ("E1", "E2", "E3", "E7", "E8"):
            meta = V.load_yaml(f"{sid}.yaml")
            self.assertEqual(meta["id"], sid)
            self.assertIn("method", meta)
            self.assertIn("digitized_on", meta)
            self.assertTrue(meta["source"]["pdf_sha256"])
            for fig in meta["figures"].values():
                if isinstance(fig, dict) and "file" in fig:
                    self.assertTrue((V.DATA / fig["file"]).is_file(), fig["file"])

    def test_scalar_types(self):
        meta = V.load_yaml("E1.yaml")
        self.assertEqual(meta["figures"]["fig4"]["conditions"]["plate_thickness_mm"], 35.0)
        self.assertEqual(meta["figures"]["fig7"]["conditions"]["mode"], 1)


class TestE1(unittest.TestCase):
    def test_counts_and_passes(self):
        for name, n in (("E1_fig4.csv", 18), ("E1_fig7.csv", 11)):
            rows = V.load_csv(name)
            self.assertEqual(len(rows), n)
            d = [abs(r["f_kHz_A"] / r["f_kHz_B"] - 1) for r in rows]
            self.assertLess(max(d), 0.002)          # 0.2 % of the frequency
            self.assertLess(max(abs(x) for x in diffs(rows, "w_mm_A", "w_mm_B")), 0.01)

    def test_ranges(self):
        rows = V.load_csv("E1_fig4.csv")
        self.assertTrue(all(0.1 < r["w_mm_A"] < 2.0 and 4.0 < r["f_kHz_A"] < 4.6 for r in rows))


class TestE2(unittest.TestCase):
    def test_fig6(self):
        rows = V.load_csv("E2_fig6.csv")
        per = {}
        for r in rows:
            per[r["series"]] = per.get(r["series"], 0) + 1
        self.assertEqual(per, {"d4.4mm": 8, "d9.3mm": 8, "d29.4mm": 10})
        self.assertLess(max(abs(x) for x in diffs(rows, "Rmin_dB_A", "Rmin_dB_B")), 0.3)
        # resonance numbers lie within the first ten
        self.assertTrue(all(1 <= r["n"] <= 10 for r in rows))

    def test_fig7_and_arrow(self):
        rows = V.load_csv("E2_fig7.csv")
        self.assertGreater(len(rows), 60)
        d = [abs(math.log10(r["d_cm_A"] / r["d_cm_B"])) for r in rows]
        self.assertLess(max(d), 0.02)
        tips = V.load_yaml("E2.yaml")["digitizing"]["fig7"]["arrow_tips_d_cm_A"]
        self.assertEqual(len(tips), 2)
        self.assertTrue(0.3 < min(tips) < max(tips) < 0.6)

    def test_fig8_wall(self):
        rows = V.load_csv("E2_fig8.csv")
        R = [r["R_wall_dB_A"] for r in rows]
        self.assertTrue(all(30 < x < 60 for x in R))
        self.assertTrue(all(b >= a - 0.5 for a, b in zip(R, R[1:])))   # the wall line never falls


class TestE3(unittest.TestCase):
    def test_counts(self):
        rows = V.load_csv("E3_fig3.csv")
        per = {}
        for r in rows:
            per[r["series"]] = per.get(r["series"], 0) + 1
        self.assertEqual(per, {"Trompette2009": 14, "GompertsKihlman1967": 18, "KimAn2009": 16,
                               "pred_Mechel": 21, "pred_Gomperts": 21})
        rows2 = V.load_csv("E3_fig2.csv")
        self.assertEqual(len(rows2), 54)

    def test_passes_agree(self):
        for name in ("E3_fig2.csv", "E3_fig3.csv"):
            rows = [r for r in V.load_csv(name) if not r["series"].startswith("pred_")]
            self.assertLess(max(abs(x) for x in diffs(rows, "R_dB_A", "R_dB_B")), 0.3)


class TestE7(unittest.TestCase):
    def test_tables_exact(self):
        t3 = {r["apt"]: r for r in V.load_csv("E7_table3.csv")}
        self.assertEqual(t3["D"]["Dpw_with_slit_dB"], 21.5)
        self.assertEqual(t3["H2"]["Dpw_with_slit_dB"], 28.8)
        self.assertEqual(t3["S"]["n_doors"], 11)
        self.assertEqual(sum(r["n_doors"] for r in t3.values()), 30)
        t1 = [r for r in V.load_csv("E7_table1.csv") if r["position"] == "lower part"]
        self.assertEqual(len(t1), 7)
        self.assertEqual({r["apt"]: r["w_avg_mm"] for r in t1}["S"], 7.8)

    def test_figures(self):
        f4 = V.load_csv("E7_fig4.csv")
        self.assertEqual(len(f4), 76)
        hidden = [r for r in f4 if not any(finite(r[k]) for k in ("Dp_dB_A", "Dp_dB_B", "Dp_dB_L"))]
        self.assertLessEqual(len(hidden), 4)
        f5 = V.load_csv("E7_fig5.csv")
        self.assertEqual(len(f5), 76)
        self.assertLess(max(abs(x) for x in diffs(f5, "Dp_dB_A", "Dp_dB_B")), 0.2)
        f6 = V.load_csv("E7_fig6.csv")
        self.assertEqual(len(f6), 29)                      # 30 doors, one hidden in a cluster
        self.assertLess(max(abs(x) for x in diffs(f6, "Dpw_dB_A", "Dpw_dB_B")), 0.3)
        # ratings are whole decibels; the digitized values lie close to integers
        self.assertLess(max(abs(r["Dpw_dB_A"] - round(r["Dpw_dB_A"])) for r in f6), 0.35)


class TestE8(unittest.TestCase):
    def test_counts_and_passes(self):
        f5 = [r for r in V.load_csv("E8_fig5.csv") if r["series"] == "TypeA"]
        self.assertEqual(len(f5), 18)
        self.assertLess(max(abs(x) for x in diffs(f5, "TL_dB_A", "TL_dB_B")), 0.2)
        f3 = V.load_csv("E8_fig3.csv")
        self.assertEqual(len(f3), 17)
        self.assertLess(max(abs(x) for x in diffs(f3, "TLn_dB_A", "TLn_dB_B")), 0.2)


class TestResults(unittest.TestCase):
    """Each validation result that exists stores its criteria with a pass or fail flag."""

    def test_result_files(self):
        files = sorted(V.RESULTS.glob("validate_E*.json"))
        if not files:
            self.skipTest("no validation results yet; run the validate_E* studies")
        for p in files:
            r = json.loads(p.read_text())
            self.assertIn("code_version", r)
            self.assertIn("air", r)
            self.assertIn("inputs", r)
            self.assertTrue(r["criteria"], p.name)
            for c in r["criteria"]:
                self.assertIsInstance(c["passed"], bool)
            self.assertEqual(r["summary"]["n"], len(r["criteria"]))


if __name__ == "__main__":
    unittest.main()
