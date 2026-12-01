"""Tests of study budget_fem (tests T30 and T31 of the budget law at levels 3 and 4).

Run from the project folder:  python -m unittest tests.test_budget_fem
Slow check (live level-3 solves against stored items):
    GAP_SLOW=1 python -m unittest tests.test_budget_fem
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from gap_acoustics import Air
from gap_acoustics import budget_general as bg
from gap_acoustics.fem.halfspace import strip_impedance
from studies import budget_fem as bf

AIR = Air()
SLOW = os.environ.get("GAP_SLOW", "") not in ("", "0")
RESULT = Path(__file__).resolve().parent.parent / "results" / "budget_fem.json"
VERDICTS = {"pass", "fail", "not run", "not clean"}


def _data():
    if not RESULT.exists():
        return None
    with open(RESULT) as fh:
        data = json.load(fh)["data"]
    return data if data.get("complete") else None


def _refined(hfun):
    """The refinement rule of the study applied to a function h(f) on the 200-point grid."""
    f = list(bf.F200)
    while True:
        h = hfun(np.asarray(f))
        add = bf.new_points(f, h, bf.BAND[0], bf.BAND[1])
        if not add:
            return np.asarray(f), h
        f = sorted(f + add)


class Solvers(unittest.TestCase):
    def test_plain_duct_of_the_gap_width_passes_all_power(self):
        m = bf.level3_model(bf.straight(bf.GAP_W), "duct:2", 1000.0)
        self.assertAlmostEqual(m.solve(0.0).sigma / bf.GAP_W, 1.0, delta=1e-3)

    def test_mouth_flux_gives_the_power_radiated_into_the_wall(self):
        m = bf.level3_model(bf.straight(bf.GAP_W), "wall", 50.0)
        sol = m.solve(0.0, keep_field=True)
        u2 = bf.level3_u2(m, sol.p)
        z = strip_impedance(m.k, bf.GAP_W, AIR.rho0, m.omega)
        self.assertAlmostEqual(0.5 * abs(u2) ** 2 * z.real / sol.W_t, 1.0, delta=1e-4)

    def test_mouth_flux_gives_the_plane_wave_power_in_a_duct(self):
        p = 10e-3
        m = bf.level3_model(bf.straight(bf.GAP_W), "duct:10", 1000.0)
        sol = m.solve(0.0, keep_field=True)
        u2 = bf.level3_u2(m, sol.p)
        self.assertAlmostEqual(0.5 * abs(u2) ** 2 * AIR.Z0 / p / sol.W_t, 1.0, delta=1e-3)

    def test_matched_reference_of_the_groove(self):
        r = bf.match_width("groove")
        self.assertLess(abs(r["il_at_match_db"]), 1e-8)
        self.assertTrue(0.0 < r["width_change"] < bf.T30["max_width_change"])

    def test_band_top_lies_below_the_cross_mode(self):
        self.assertEqual(bf.band_top("wall"), bf.BAND[1])
        self.assertEqual(bf.band_top("duct:2"), bf.BAND[1])
        for s, p in (("duct:10", 10e-3), ("duct:40", 40e-3)):
            top = bf.band_top(s)
            self.assertLessEqual(top, bf.CUTON_SHARE * AIR.c0 / p)
            self.assertGreater(top, 0.9 * AIR.c0 / p)


class Grid(unittest.TestCase):
    def test_level1_needs_the_refined_grid(self):
        """Wall, ideal air: on the 200 points alone, level 1 fails the 5% rule of T30; on a dense grid it passes."""
        for d in bf.DESIGNS:
            g = bf.treated(d)
            ref = bg.default_reference(g)
            il200 = bg.insertion_loss_general(g, ref, np.asarray(bf.F200), lossy=False, air=AIR)
            dense = np.geomspace(*bf.BAND, 100001)
            ild = bg.insertion_loss_general(g, ref, dense, lossy=False, air=AIR)
            a, b = bf.band_integral(bf.F200, il200), bf.band_integral(dense, ild)
            self.assertGreater(abs(a["total"]) / a["gain"], bf.T30["rel_gain"], d)
            self.assertLess(abs(b["total"]) / b["gain"], bf.T30["rel_gain"], d)
            self.assertGreater(abs(a["total"] - b["total"]), 0.04, d)

            def h(f, g=g, ref=ref):
                mouths = bg.mouth_impedances(g, f, air=AIR)
                return bg.loaded_y21(g, f, mouths, air=AIR, lossy=False) / bg.loaded_y21(ref, f, mouths, air=AIR, lossy=False)

            f, hv = _refined(h)
            c = bf.band_integral(f, -20.0 * np.log10(np.abs(hv)))
            self.assertLess(abs(c["total"] - b["total"]), 0.005, d)

    def test_rule_stops_at_the_finest_step(self):
        f = np.asarray(bf.F200)
        h = np.where(f < 3000.0, 1.0, -1.0) + 0j          # a sign change that never smooths out
        fr, _ = _refined(lambda x: np.where(x < 3000.0, 1.0, -1.0) + 0j)
        steps = np.diff(np.log(fr))
        self.assertAlmostEqual(steps.min(), bf.STEP / 2 ** bf.REFINE_RULE["max_halvings"], delta=1e-12)
        self.assertEqual(len(bf.new_points(f, h, 4000.0, bf.BAND[1])), 0)


class Zeros(unittest.TestCase):
    """Synthetic h with known zeros and poles (fields exp(+i omega t); causal half-plane Im omega < 0)."""

    @staticmethod
    def _pair(f, fc, q):
        w, wc = 2 * np.pi * f, 2 * np.pi * fc * (1 + 0.5j / q)
        return (w - wc) * (w + np.conj(wc)) / (-abs(wc) ** 2)      # 1 at f = 0

    def test_causal_zero_pair_winds_once(self):
        hfun = lambda f: self._pair(f, 3000.0, -20.0) / self._pair(f, 3000.0, 15.0)   # zero below, pole above
        f, h = _refined(hfun)
        z = bf.zero_count(f, h)
        self.assertEqual(z["causal_pairs"], 1)
        self.assertEqual(z["n_real_axis"], 0)

    def test_noncausal_zero_pair_does_not_wind(self):
        hfun = lambda f: self._pair(f, 3000.0, 20.0) / self._pair(f, 2500.0, 15.0)
        f, h = _refined(hfun)
        self.assertEqual(bf.zero_count(f, h)["causal_pairs"], 0)

    def test_real_axis_zero_is_counted_but_not_causal(self):
        fz = 3000.0
        hfun = lambda f: (1 - (f / fz) ** 2) / self._pair(f, 2800.0, 10.0)
        f, h = _refined(hfun)
        z = bf.zero_count(f, h)
        self.assertEqual(z["n_real_axis"], 1)
        self.assertAlmostEqual(z["real_axis_zeros_hz"][0], fz, delta=1e-3 * fz)
        self.assertEqual(z["causal_pairs"], 0)

    def test_sharp_pole_is_not_taken_for_a_zero(self):
        """A pole far sharper than the finest step turns the phase by -pi; it must not count as a zero."""
        hfun = lambda f: self._pair(f, 3500.0, 20.0) / self._pair(f, 3000.0, 1e7)
        f, h = _refined(hfun)
        z = bf.zero_count(f, h)
        self.assertEqual(z["n_real_axis"], 0)
        self.assertEqual(len(z["fast_poles_hz"]), 1)
        self.assertEqual(z["causal_pairs"], 0)


class Contour(unittest.TestCase):
    @staticmethod
    def _count(zeros):
        def y(f):
            return np.prod([f - z for z in zeros]) * np.exp(-2j * np.pi * f * 1.2e-4) / (f - (3850 + 0.5j))

        done = {}
        while True:
            pts, vals, ok = bf.contour_points(done, "x")
            if ok:
                return bf.contour_count(pts, vals)
            for z in pts:
                v = y(z)
                done.setdefault(repr(bf._cplx_item("x", z)), {"U2": [v.real, v.imag]})

    def test_counts_and_places_zeros_inside(self):
        c = self._count([3870 - 40j, 3900 - 100j, 3700 - 5j])
        self.assertEqual(c["n_zeros"], 3)
        got = sorted((complex(*z) for z in c["zeros_hz"]), key=lambda v: v.real)
        for a, b in zip(got, sorted([3700 - 5j, 3870 - 40j, 3900 - 100j], key=lambda v: v.real)):
            self.assertLess(abs(a - b), 2.0)

    def test_ignores_zeros_on_and_above_the_axis_and_poles(self):
        self.assertEqual(self._count([3866 + 0.0j, 3866 + 0.3j, 4300 - 50j])["n_zeros"], 0)

    def test_complex_solve_equals_the_real_solve_on_the_axis(self):
        a = complex(*bf.solve_level3(bf.treated("groove"), "wall", 2000.0)["U2"])
        b = complex(*bf.solve_level3_complex(bf.treated("groove"), complex(2000.0, 0.0))["U2"])
        self.assertLess(abs(a - b) / abs(a), 1e-12)


@unittest.skipUnless(_data() is not None, "results/budget_fem.json not complete (python -m studies.budget_fem job)")
class Stored(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = _data()

    def test_tests_are_stored_with_a_verdict(self):
        t = self.d["tests"]
        self.assertIn(t["T30"]["result"], VERDICTS)
        self.assertIn(t["T31"]["result"], VERDICTS)
        for d in bf.DESIGNS:
            self.assertIn(t["T30"][d]["result"], VERDICTS)
            for s in ("duct:10", "duct:40"):
                self.assertIn(t["T31"][f"{d}|{s}"]["result"], VERDICTS)

    def test_verdicts_follow_from_the_stored_numbers(self):
        t = self.d["tests"]
        for d in bf.DESIGNS:
            v = t["T30"][d]
            r = abs(v["grid200"]["total_db_m"]) / v["grid200"]["gain_db_m"]
            self.assertAlmostEqual(r, v["grid200"]["ratio"], places=12)
            ok = r < bf.T30["rel_gain"] and abs(v["level4"]["difference_db_m"]) <= bf.T30["level4_abs_db_m"]
            clean = abs(v["width_change"]) <= bf.T30["max_width_change"]
            self.assertEqual(v["result"], ("pass" if ok else "fail") if clean else "not clean")
            for s in ("duct:10", "duct:40"):
                w = t["T31"][f"{d}|{s}"]
                ok = w["level3_db_m"] > 0 and abs(w["level3_db_m"] - w["level1_db_m"]) <= 0.1 * abs(w["level1_db_m"])
                self.assertEqual(w["result"], "pass" if ok else "fail")

    def test_band_integrals_follow_from_the_stored_points(self):
        for key, sw in self.d["sweeps"].items():
            b = bf.band_integral(sw["f_hz"], sw["il_db"])
            self.assertAlmostEqual(b["total"], sw["resolved"]["total"], places=12, msg=key)
            self.assertAlmostEqual(sw["f_hz"][-1], sw["band_hz"][1], places=6, msg=key)

    def test_refined_grid_resolves_level1(self):
        """Level 1 on the level-3 points is within 0.01 dB m of level 1 on a dense grid."""
        for key, sw in self.d["sweeps"].items():
            l1 = sw["level1"]
            self.assertLess(abs(l1["on_level3_points"]["total"] - l1["dense"]["total"]), 0.01, key)

    def test_reference_widths_and_match(self):
        for d in bf.DESIGNS:
            for m in (self.d["widths"][d], self.d["widths_5hz"][d]):
                self.assertLess(abs(m["il_at_match_db"]), 1e-8)
                self.assertLess(abs(m["width_change"]), bf.T30["max_width_change"])

    def test_level4_references_are_matched_at_each_level(self):
        for d, v in self.d["level4"].items():
            self.assertLess(abs(v["il_level4_at_50hz_db"]), 1e-6, d)
            self.assertLess(abs(v["width_change_level4"]), bf.T30["max_width_change"], d)

    def test_contour_counts_are_resolved(self):
        for d, c in self.d["contour_zeros"].items():
            self.assertLess(abs(c["winding"] - c["n_zeros"]), 0.05, d)
            self.assertLessEqual(c["max_phase_step_rad"], bf.CONTOUR["dphase_rad"] + 1e-12, d)
            self.assertEqual(len(c["zeros_hz"]), c["n_zeros"], d)
            for z in c["zeros_hz"]:
                self.assertLess(z[1], 0.0, d)        # inside the causal half-plane

    def test_level4_jobs_stay_within_the_memory_budget(self):
        for d, v in self.d["level4"].items():
            self.assertLess(v["max_ndofs"], 150000, d)
            self.assertLess(v["max_peak_mb"], 2048, d)
        self.assertLess(self.d["cost"]["max_peak_mb"], 2048)

    def test_figure_f22a_is_complete(self):
        f = self.d["F22a"]
        for k in ("duct", "array_40mm", "wall"):
            n = len(f[k]["f_hz"])
            self.assertGreater(n, 100)
            for col in ("wavelength_m", "il_level3_db", "il_level1_db", "above_cross_mode"):
                self.assertEqual(len(f[k][col]), n, (k, col))

    def test_level1_formula_in_ideal_air(self):
        """The duct sweeps carry the adiabatic volume term 42.9 dB m x V / p."""
        for key, sw in self.d["sweeps"].items():
            if sw["pitch_m"] is None:
                continue
            l1 = sw["level1"]
            pref = l1["prefactor_adiabatic_db_m"]
            self.assertAlmostEqual(pref, 42.86, delta=0.01)
            self.assertAlmostEqual(l1["formula_db_m"], pref * l1["volume_m2"] / sw["pitch_m"], delta=2e-3 * l1["formula_db_m"])

    @unittest.skipUnless(SLOW, "slow: set GAP_SLOW=1")
    def test_stored_items_repeat(self):
        items = self.d["items"]
        cases = [k for k in items if k.startswith("(3, 'wall', 'groove'")][:2] + \
                [k for k in items if k.startswith("(3, 'duct:10', 'comb'")][:1]
        for key in cases:
            item = eval(key, {"__builtins__": {}}, {"None": None})
            _, val = bf.work(item)
            a, b = complex(*val["U2"]), complex(*items[key]["U2"])
            self.assertLess(abs(a - b) / abs(b), 1e-8, key)


if __name__ == "__main__":
    unittest.main()
