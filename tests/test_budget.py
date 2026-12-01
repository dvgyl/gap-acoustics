"""Tests of the decibel budget (gap_acoustics.budget).

Run from the project folder:  python -m unittest tests.test_budget
The full tests T1 to T5 (30 designs, diffuse field) run in the study: python -m studies budget
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from gap_acoustics import Air, Branch, HoleGap, Segment, SlitGap
from gap_acoustics import budget as bd
from gap_acoustics.incidence import sigma_tl, transfer_admittance

AIR = Air()
RC2 = AIR.rho0 * AIR.c0**2
FAST = {"f_min": 1e-2, "f_max": 3e7, "n": 100001}          # a quarter of the study grid
RESULT = Path(__file__).resolve().parent.parent / "results" / "budget.json"


def tau_phase(gap, ref, s=0.0, f=1e-4):
    h = transfer_admittance(gap, f, s, AIR, True)[0] / transfer_admittance(ref, f, s, AIR, True)[0]
    return float(-np.angle(h) / (2.0 * np.pi * f))


class FlowResistance(unittest.TestCase):
    def test_uniform_and_stepped(self):
        mu = AIR.mu
        self.assertAlmostEqual(bd.flow_resistance(SlitGap.straight(0.5e-3, 40e-3)), 12 * mu * 0.04 / 0.5e-3**3,
                               delta=1e-9 * 12 * mu * 0.04 / 0.5e-3**3)
        g = SlitGap((Segment(2e-3, 30e-3), Segment(0.3e-3, 12e-3)))
        r = 12 * mu * (0.03 / 2e-3**3 + 0.012 / 0.3e-3**3)
        self.assertAlmostEqual(bd.flow_resistance(g) / r, 1.0, places=12)

    def test_hole(self):
        r = bd.flow_resistance(HoleGap(1e-3, 40e-3))
        self.assertAlmostEqual(r / (8 * AIR.mu * 0.04 / (np.pi * 1e-3**4)), 1.0, places=12)

    def test_matches_low_frequency_limit_of_the_model(self):
        """r is the zero-frequency value of 1 / Y21 of the bare gap (mouths have no steady resistance)."""
        g = SlitGap((Segment(1e-3, 20e-3), Segment(0.2e-3, 10e-3), Segment(1e-3, 10e-3)))
        y = transfer_admittance(g, 1e-5, 0.0, AIR, True)[0]
        self.assertLess(abs(1.0 / y.real / bd.flow_resistance(g) - 1.0), 1e-5)


class Cavities(unittest.TestCase):
    def test_spaced_comb_gives_one_cavity_per_groove(self):
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(0.15e-3, 22e-3, count=16, pitch=0.3e-3),))
        cav = bd.cavities(g)
        self.assertEqual(len(cav), 16)
        self.assertAlmostEqual(sum(c.C for c in cav) / (AIR.gamma * 16 * 0.15e-3 * 22e-3 / RC2), 1.0, places=12)
        self.assertAlmostEqual(np.mean([c.z for c in cav]), 0.02, places=12)

    def test_point_shunt_carries_the_count(self):
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(0.5e-3, 22e-3, count=8),))
        (c,) = bd.cavities(g)
        self.assertAlmostEqual(c.C / (AIR.gamma * 8 * 0.5e-3 * 22e-3 / RC2), 1.0, places=12)

    def test_lossless_compliance_is_adiabatic_with_angle_factor(self):
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(2e-3, 22e-3), Branch(1e-3, 10e-3, position=0.8,
                                                                                     continuous=False)))
        a, b = bd.cavities(g, lossy=False, s=0.6)
        self.assertAlmostEqual(a.C / (2e-3 * 22e-3 / RC2 * 0.64), 1.0, places=12)
        self.assertAlmostEqual(b.C / (1e-3 * 10e-3 / RC2), 1.0, places=12)


class ElmoreDelay(unittest.TestCase):
    def test_one_cavity_mid_depth_closed_form(self):
        """B = (20 / ln 10) pi^2 3 gamma (nu / c0) l V / x^3: about 360 (nu / c0) l V / x^3."""
        x, l, V = 0.2e-3, 40e-3, 4e-3 * 10e-3
        g = SlitGap.straight(x, l, branches=(Branch(4e-3, 10e-3),))
        closed = bd.DB_PER_NEPER * np.pi**2 * 3 * AIR.gamma * AIR.nu / AIR.c0 * l * V / x**3
        self.assertAlmostEqual(bd.budget_db_m(g) / closed, 1.0, places=12)
        self.assertAlmostEqual(bd.DB_PER_NEPER * np.pi**2 * 3 * AIR.gamma, 360.0, delta=0.1)

    def test_sum_formula_against_phase_slope(self):
        """Three cavities, one of them a spaced comb, in a gap with a narrow land (T3 in small)."""
        g = SlitGap((Segment(2e-3, 25e-3), Segment(0.3e-3, 12e-3), Segment(2e-3, 15e-3)),
                    branches=(Branch(2e-3, 10e-3, position=0.2), Branch(0.3e-3, 6e-3, count=4, pitch=0.6e-3,
                                                                          position=0.55),
                              Branch(1e-3, 12e-3, position=0.85, continuous=False)))
        tau = bd.elmore_delay(g)
        self.assertLess(abs(tau_phase(g, SlitGap(g.segments), 0.3) / tau - 1.0), 1e-4)

    def test_lossless_gap_has_zero_delay(self):
        g = SlitGap.straight(0.5e-3, 40e-3, branches=(Branch(2e-3, 22e-3),))
        self.assertEqual(bd.elmore_delay(g, lossy=False), 0.0)

    def test_series_mass_adds_delta_L_over_r(self):
        ref = SlitGap.straight(0.3e-3, 40e-3)
        g = SlitGap((Segment(0.3e-3, 20e-3), Segment(0.3e-3, 20e-3)), junctions=(2e-3,))
        expected = AIR.rho0 * 2e-3 / 0.3e-3 / bd.flow_resistance(ref)
        self.assertAlmostEqual(bd.elmore_delay(g, ref) / expected, 1.0, places=9)
        self.assertLess(abs(tau_phase(g, ref) / expected - 1.0), 1e-4)

    def test_duct_uses_the_matched_ends(self):
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(2e-3, 22e-3),))
        tau = bd.elmore_delay(g, lossy=False, termination="duct")
        self.assertAlmostEqual(tau / (2e-3 * 22e-3 / RC2 * AIR.Z0 / (2 * 2e-3)), 1.0, places=12)

    def test_ref_with_other_flow_resistance_is_refused(self):
        """A change of r makes the integral diverge, so the law does not apply."""
        g = SlitGap.straight(0.3e-3, 40e-3)
        for ref in (SlitGap.straight(0.4e-3, 40e-3), SlitGap.straight(0.3e-3, 40e-3, mount="edge")):
            with self.assertRaises(ValueError):
                bd.elmore_delay(g, ref)
            with self.assertRaises(ValueError):
                bd.il_integral(g, ref, n=1001)


class SumRule(unittest.TestCase):
    """The integral of IL over the wavelength on a grid four times coarser than the study's."""

    def test_lossless_side_cavity_has_zero_sum(self):
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(2e-3, 22e-3),))
        res = bd.il_integral(g, None, 0.0, False, **FAST)
        self.assertGreater(res.gain, 1.0)
        self.assertLess(abs(res.total), 0.005 * res.gain)
        self.assertEqual(res.budget, 0.0)

    def test_lossy_sum_equals_budget(self):
        for w, br, s in ((0.1e-3, Branch(0.5e-3, 22e-3, count=8), 0.0),
                         (2e-3, Branch(0.15e-3, 22e-3, count=16, pitch=0.3e-3), 0.6)):
            res = bd.il_integral(SlitGap.straight(w, 40e-3, branches=(br,)), None, s, True, **FAST)
            self.assertLess(abs(res.total - res.budget), 0.01 * res.budget + 0.005 * res.gain, w)

    def test_parts_add_up(self):
        g = SlitGap.straight(0.5e-3, 40e-3, branches=(Branch(0.5e-3, 22e-3, count=8),))
        res = bd.il_integral(g, None, 0.0, True, edges=(20.0, 2000.0, 20000.0), **FAST)
        self.assertEqual(len(res.parts), 4)
        self.assertAlmostEqual(sum(p["total"] for p in res.parts), res.total, places=10)
        self.assertAlmostEqual(res.parts[1]["f_lo"], 20.0, places=9)

    def test_duct_budget_is_large_without_viscosity(self):
        """C9e: the same cavity has a budget of order V / w in a duct and zero in a wall gap."""
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(0.15e-3, 22e-3, count=16, pitch=0.3e-3),))
        res = bd.il_integral(g, None, 0.0, False, termination="duct", **FAST)
        self.assertGreater(res.budget, 1.0)
        self.assertLess(abs(res.total / res.budget - 1.0), 0.002)


class Helpers(unittest.TestCase):
    def test_wavelength_integral_of_a_constant(self):
        f = np.exp(np.linspace(np.log(100.0), np.log(1000.0), 20001))
        val = bd.wavelength_integral(f, np.full(f.shape, 3.0))
        self.assertAlmostEqual(val / (3.0 * AIR.c0 * (1 / 100.0 - 1 / 1000.0)), 1.0, places=6)

    def test_insertion_loss_is_the_sigma_ratio(self):
        g = SlitGap.straight(1e-3, 40e-3, branches=(Branch(1e-3, 20e-3),))
        f = np.array([300.0, 2000.0, 5000.0])
        il = bd.insertion_loss(g, None, f, 0.4)
        ref = 10 * np.log10(sigma_tl(SlitGap.straight(1e-3, 40e-3), f, 0.4) / sigma_tl(g, f, 0.4))
        self.assertLess(np.abs(il - ref).max(), 1e-9)

    def test_insertion_loss_broadcasts(self):
        g = SlitGap.straight(1e-3, 40e-3, branches=(Branch(1e-3, 20e-3),))
        self.assertEqual(bd.insertion_loss(g, None, np.ones((3, 1)) * 1000.0, np.array([0.0, 0.5])).shape, (3, 2))
        self.assertIsInstance(bd.insertion_loss(g, None, 1000.0, 0.0), float)


class Compliance(unittest.TestCase):
    def test_T5_continuous_groove_loses_one_minus_s2(self):
        br = Branch(2e-3, 22e-3)
        c0 = bd.branch_compliance(br, 2e-3, 1.0, 0.0, AIR, False)
        for s in (0.3, 0.6, 0.8):
            ratio = bd.branch_compliance(br, 2e-3, 1.0, s, AIR, False) / c0
            self.assertLess(abs(ratio / (1 - s * s) - 1.0), 1e-3, s)

    def test_lossy_zero_frequency_is_isothermal_at_every_angle(self):
        br = Branch(2e-3, 22e-3)
        c_ad = 2e-3 * 22e-3 / RC2
        for s in (0.0, 0.8):
            self.assertLess(abs(bd.branch_compliance(br, 2e-3, 1e-4, s, AIR, True) / c_ad / AIR.gamma - 1), 1e-3)

    def test_audio_band_compliance_is_adiabatic(self):
        br = Branch(2e-3, 22e-3)
        c = bd.branch_compliance(br, 2e-3, 300.0, 0.0, AIR, True) / (2e-3 * 22e-3 / RC2)
        self.assertLess(abs(c - 1.0), 0.15)


class AudioBand(unittest.TestCase):
    def test_parts_and_budget(self):
        g = SlitGap.straight(0.2e-3, 24e-3, branches=(Branch(4e-3, 10e-3),))
        out = bd.audio_band_share(g, None, 0.6, n=200001)
        self.assertAlmostEqual(out["below"] + out["in_band"] + out["above"], out["integral"], places=9)
        self.assertLess(abs(out["integral"] / out["B"] - 1.0), 0.002)
        self.assertAlmostEqual(out["B_adiabatic"] / out["B"], 0.64 / AIR.gamma, places=9)


class DiffuseField(unittest.TestCase):
    def test_resonant_counterexample_exceeds_budget(self):
        """Outside the friction regime the diffuse integral can exceed B (a segmented groove tuned to f_1)."""
        g = SlitGap.straight(2e-3, 40e-3, branches=(Branch(0.4e-3, 22e-3, continuous=False),))
        d = bd.diffuse_il_integral(g, n=600)
        B = bd.budget_db_m(g)
        self.assertGreater(d["total"], B + 0.02)
        self.assertLess(bd.angle_mean_il_integral(g, n=600), d["total"])


@unittest.skipUnless(RESULT.exists(), "results/budget.json not written yet")
class ResultFile(unittest.TestCase):
    def test_tests_are_stored_and_design_0_reproduces(self):
        doc = json.loads(RESULT.read_text())
        for t in ("T1", "T2", "T3", "T4", "T5"):
            self.assertIn("passed", doc["data"]["tests"][t])
        from studies.budget import build
        spec = doc["inputs"]["designs"][0]
        res = bd.il_integral(build(spec), None, spec["s"], True, **doc["inputs"]["grid_T1_T2"])
        self.assertLess(abs(res.total / doc["data"]["designs"][0]["lossy"]["total"] - 1.0), 1e-6)



class DoorCombAndCounterexample(unittest.TestCase):
    def test_stored_door_comb_and_counterexample_keys(self):
        """The door comb meets the one-angle law (T2 tolerance); the counterexample factor is total over B."""
        import json
        from studies import RESULTS
        with open(RESULTS / "budget.json") as fh:
            d = json.load(fh)["data"]
        o = d["door_comb"]["one_angle"]
        self.assertLess(abs(o["total"] - o["budget"]), 0.01 * o["budget"] + 0.005 * o["gain"])
        self.assertAlmostEqual(d["door_comb"]["diffuse_over_B"], d["door_comb"]["diffuse"]["total"] / o["budget"], places=12)
        k = d["diffuse"]["resonant_counterexample_keys"]
        self.assertAlmostEqual(k["factor_total_over_B"], k["total_db_m"] / k["B_db_m"], places=12)
        self.assertGreater(k["factor_total_over_B"], 1.0)


if __name__ == "__main__":
    unittest.main()
