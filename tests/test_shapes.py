"""Tests of the shape studies: D5 (equal_area), D6 (uneven_gap), D7 (ajar_door), the bent slit and the floor gap.

Run:        python -m unittest tests.test_shapes
Slow tests: GAP_SLOW=1 python -m unittest tests.test_shapes

`LibraryDefects` keeps the small examples of two level-2 defects that are now
fixed, so that they cannot come back.
"""
from __future__ import annotations

import csv
import os
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gap_acoustics import Air, HoleGap, SlitGap, leak_area, levels  # noqa: E402
from gap_acoustics import modematch as mm  # noqa: E402
from studies import DATA  # noqa: E402
from studies import ajar_door as D7  # noqa: E402
from studies import bent_slit as BS  # noqa: E402
from studies import equal_area as D5  # noqa: E402
from studies import uneven_gap as D6  # noqa: E402

AIR = Air()
SLOW = os.environ.get("GAP_SLOW", "") not in ("", "0")


def db(a, b):
    return 10.0 * np.log10(a / b)


class FiniteRow(unittest.TestCase):
    """The finite row of holes of study D5 (tubes coupled by the disc radiation matrix)."""

    def test_channel_form_equals_angle_integral(self):
        row = D5.HoleRow(5.35e-3, 0.04, 0.09, 10)
        for f in (700.0, 3500.0):
            self.assertLess(abs(db(D5.row_leak_area_channel(row, f), D5.row_leak_area_angle(row, f))), 1e-6)

    def test_lossless_transmission_factors_are_at_most_one(self):
        row = D5.HoleRow(1.69e-3, 0.04, 0.018, 40)
        T = D5.row_channels(row, 4000.0, lossy=False)
        self.assertLessEqual(T.max(), 1.0 + 1e-9)
        self.assertGreater(T.min(), -1e-12)

    def test_open_channels_at_resonance_count_two_L_over_lambda(self):
        """Lossless 100-hole row at its resonance: the number of T_n > 1/2 is 2 L / lambda within 3."""
        row = D5.HoleRow(1.69e-3, 0.04, 0.018, 100)
        f = 4000.0
        T = D5.row_channels(row, f, lossy=False)
        self.assertLess(abs(np.sum(T > 0.5) - 2 * row.length / float(AIR.wavelength(f))), 3.0)

    def test_one_hole_row_equals_library_hole(self):
        a, d = 5e-3, 0.04
        row = D5.HoleRow(a, d, 1.0, 1)
        for f in (500.0, 3000.0):
            self.assertLess(abs(db(D5.row_leak_area_angle(row, f), leak_area(HoleGap(a, d), f, AIR))), 0.01)

    def test_dense_row_per_hole_matches_infinite_row(self):
        """The middle of a long finite row behaves as the infinite row of the library (within 0.5 dB per hole)."""
        a, d, p = 1.69e-3, 0.04, 0.018
        f = 2000.0
        fin = D5.row_leak_area_channel(D5.HoleRow(a, d, p, 100), f) / 100
        inf = leak_area(HoleGap(a, d, p), f, AIR)
        self.assertLess(abs(db(fin, inf)), 0.5)


class UnevenGapRule(unittest.TestCase):
    def test_moments_of_the_profiles(self):
        self.assertAlmostEqual(D6.moment("wedge", 1.0, 2), 4.0 / 3.0, places=10)
        self.assertAlmostEqual(D6.moment("wedge", 1.0, 3), 2.0, places=10)
        self.assertAlmostEqual(D6.moment("sine", 0.6, 2), 1.0 + 0.6**2 / 2, places=10)
        self.assertAlmostEqual(D6.moment("contact", 0.5, 3), 4.0, places=12)
        for kind, b in (("wedge", 0.7), ("sine", 0.7), ("contact", 0.3)):
            self.assertAlmostEqual(D6.moment(kind, b, 2), 1.0 + D6.coefficient_of_variation(kind, b) ** 2, places=10)

    def test_full_wedge_rules(self):
        self.assertAlmostEqual(D6.jensen_dB("wedge", 1.0, 2), 1.249, places=3)
        self.assertAlmostEqual(D6.jensen_dB("wedge", 1.0, 3), 3.010, places=3)

    def test_local_theory_of_a_uniform_gap_is_the_reference(self):
        f = np.array([4000.0, 5000.0])
        a = D6.local_leak("wedge", 0.0, 0.3e-3, f, True)
        b = D6.LENGTH * float(np.mean(leak_area(SlitGap.straight(0.3e-3, D6.DEPTH), f, AIR)))
        self.assertAlmostEqual(a / b, 1.0, places=9)

    @unittest.skipUnless(SLOW, "slow: set GAP_SLOW=1")
    def test_level2_wedge_viscous_regime(self):
        """Level 2, L = 1 m, 5 kHz band, w_mean = 0.3 mm: the wedge (b = 0.99) is within 0.5 dB of +3.01 dB."""
        from gap_acoustics import bands
        pts = bands.band_points([5000.0], 5)[0]
        ref, _ = D6.level2_leak("wedge", 0.0, 0.3e-3, pts, True)
        wed, conv = D6.level2_leak("wedge", 0.99, 0.3e-3, pts, True)
        self.assertLess(conv, D6.CONVERGENCE_DB)
        self.assertLess(abs(db(wed, ref) - 10 * np.log10(2.0)), 0.5)


class AjarDoor(unittest.TestCase):
    def test_channel_form_equals_angle_integral_for_the_L_gap(self):
        g = D7.l_gap(0.2e-3)
        f = np.array([1000.0, 2100.0, 4000.0])
        a = D7.leak_per_metre(g, f)
        c = D7.leak_per_metre(g, f, method="channel")
        self.assertLess(np.max(np.abs(db(c, a))), 0.02)

    def test_opening_as_wide_as_the_clearance_is_a_straight_gap(self):
        g = D7.l_gap(D7.CLEARANCE)
        s = SlitGap.straight(D7.CLEARANCE, D7.LEAF + D7.STOP)
        f = np.array([800.0, 3000.0])
        self.assertLess(np.max(np.abs(db(D7.leak_per_metre(g, f), leak_area(s, f, AIR)))), 1e-6)

    def test_corner_exit_doubles_the_leak_below_resonance(self):
        g = D7.l_gap(0.2e-3)
        r = db(D7.leak_per_metre(g, 500.0, exit_="corner"), D7.leak_per_metre(g, 500.0))
        self.assertGreater(r, 2.0)
        self.assertLess(r, 3.5)

    def test_unrounded_ratings_match_the_standards_on_a_shifted_reference_curve(self):
        from gap_acoustics import rating_Rw, rating_STC
        from gap_acoustics.partition import RW_REFERENCE, STC_CONTOUR
        R = RW_REFERENCE + 0.3                       # 16 bands at 0.3 dB above the reference curve
        self.assertAlmostEqual(D7.rw_continuous(R), 54.3, places=6)
        self.assertEqual(rating_Rw(R), 54)
        S = STC_CONTOUR + 50.3
        self.assertAlmostEqual(D7.stc_continuous(S), 52.3, places=6)
        self.assertEqual(rating_STC(S), 52)

    def test_quarter_wave_peak_level1(self):
        """Level 1, x = 0.2 mm: the first peak at normal incidence lies within 15 % of c0 / (4 d)."""
        fp, _, interior = D7.first_peak(lambda f: D7.sigma_normal(D7.l_gap(0.2e-3), f))
        self.assertTrue(interior)
        self.assertLess(abs(fp / D7.F_QW - 1.0), D7.WINDOW)


class BentSlit(unittest.TestCase):
    def test_lossless_transmission_factor_is_at_most_one(self):
        f = np.geomspace(300.0, 8000.0, 400)
        for shape in ("straight", "T", "L"):
            y, ze, n = BS.exit_flow(shape, 1e-3, f, 0.3, lossy=False)
            from gap_acoustics import radiation
            z1 = radiation.slit_impedance(1e-3, f, 0.3, AIR, "mid")
            T = 4.0 * np.real(z1) * n * np.real(ze) * np.abs(y) ** 2
            self.assertLessEqual(T.max(), 1.0 + 1e-9, shape)

    def test_straight_model_equals_library(self):
        f = np.array([700.0, 1600.0, 3000.0])
        a = BS.leak_per_metre("straight", 1e-3, f)
        b = leak_area(SlitGap.straight(1e-3, BS.DEPTH), f, AIR)
        self.assertLess(np.max(np.abs(db(a, b))), 0.02)

    def test_longer_path_lowers_the_first_resonance(self):
        self.assertLess(BS.first_resonance("T", 2e-3), BS.first_resonance("straight", 2e-3))
        self.assertLess(BS.first_resonance("L", 2e-3), BS.first_resonance("straight", 2e-3))

    def test_digitized_data_load_and_agree_between_passes(self):
        m = BS.load_measured()
        for fig in ("fig3", "fig4"):
            self.assertEqual(len(m[fig]["f"]), 18)
            with open(DATA / f"RH1989_{fig}.csv") as fh:
                rows = [r for r in csv.reader(line for line in fh if not line.startswith("#")) if r[0] != "f_band_Hz"]
            for r in rows:
                if not r[5].strip():
                    self.assertLess(abs(float(r[1]) - float(r[2])), 1.0)
                    self.assertLess(abs(float(r[3]) - float(r[4])), 1.0)


class LibraryDefects(unittest.TestCase):
    """Examples of two fixed level-2 defects."""

    def test_finite_slit_with_a_width_profile_is_stable_for_a_long_slit(self):
        """Wedge profile, L = 2 m, 5 kHz: the leak area must not depend on the mode count (it jumped by > 1 dB)."""
        L, wb = 2.0, 0.3e-3
        prof = lambda y: wb * (1.0 + 0.5 * (2.0 * y / L - 1.0))  # noqa: E731
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = mm.finite_slit_leak_area(prof, 0.04, L, 5000.0, AIR, n_y=80)
            b = mm.finite_slit_leak_area(prof, 0.04, L, 5000.0, AIR, n_y=100)
        self.assertLess(abs(db(a, b)), 0.05)

    def test_row_of_holes_is_finite_at_grazing_incidence(self):
        """Level-2 row (lattice method): sigma at s = 1 - 1e-16 must be finite (it was NaN)."""
        g = HoleGap(np.sqrt(9e-4 / (10 * np.pi)), 0.04, 0.09)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = levels.sigma(g, 794.3282347242813, 0.9999999999999999, AIR, level="mm")
        self.assertTrue(np.isfinite(v))


if __name__ == "__main__":
    unittest.main()
