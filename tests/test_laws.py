"""Tests of the closed-form laws (gap_acoustics.laws) against the exact level-1 model.

Run from the project folder:  python -m unittest tests.test_laws
"""
from __future__ import annotations

import unittest

import numpy as np
from scipy import integrate

from gap_acoustics import Air, SlitGap, bands, channel, laws, leak_area, sigma, tau_diffuse

AIR = Air()
D = 0.04


def db(a, b):
    return 10.0 * np.log10(np.asarray(a, float) / np.asarray(b, float))


class Resonance(unittest.TestCase):
    """X_n and f_n."""

    def test_lossless_X_is_f_over_f1(self):
        for w in (0.1e-3, 2e-3):
            f1 = laws.resonance_frequency(w, D, 1, AIR, lossy=False)
            f = f1 * np.array([1.05, 1.3, 1.9])
            self.assertLess(np.abs(laws.X_n(w, D, f, 1, AIR, lossy=False) / (f / f1) - 1.0).max(), 1e-9, w)

    def test_lossless_peak_at_f1(self):
        """The lossless normal-incidence peak lies at X_1 = 1, up to terms of order (k w)^2.

        The Gomperts end correction would move f_1 by 0.04 w / d, which this tolerance detects.
        """
        for w in (0.5e-3, 2e-3):
            g = SlitGap.straight(w, D)
            f1 = laws.resonance_frequency(w, D, 1, AIR, lossy=False)
            fs = f1 * np.linspace(0.995, 1.005, 20001)
            fp = fs[np.argmax(sigma(g, fs, 0.0, AIR, lossy=False) * fs)]
            self.assertLess(abs(fp / f1 - 1.0), 0.05 * float(AIR.k(f1) * w) ** 2, w)

    def test_lossy_resonance_is_lower(self):
        """The wall layer slows the wave, so the lossy f_1 lies below the lossless f_1."""
        for w in (0.2e-3, 1e-3):
            self.assertLess(laws.resonance_frequency(w, D, 1, AIR, True), laws.resonance_frequency(w, D, 1, AIR, False))

    def test_critical_width_fixed_points(self):
        wc = laws.critical_width_at_resonance(D, 1, AIR)
        f1 = laws.resonance_frequency(wc, D, 1, AIR, lossy=True)
        self.assertAlmostEqual(wc, float(np.sqrt(AIR.delta_eff(f1) * D / 2.0)), delta=1e-12)
        f = np.array([5000.0, 7000.0])
        w = laws.critical_width_curve(D, f, 1, AIR)
        X = laws.X_n(w, D, f, 1, AIR, True)
        self.assertLess(np.abs(w / (np.sqrt(AIR.delta_eff(f) * D / 2.0) * X) - 1.0).max(), 1e-10)


class Widths(unittest.TestCase):
    def test_friction_ratio(self):
        """Exact crossing of friction and inertia in the channel functions."""
        self.assertLess(abs(channel.friction_inertia_crossing("slit") / laws.FRICTION_RATIO - 1.0), 0.005)

    def test_attenuation_width_thin_layer_limit(self):
        """w_att uses the thin-layer Im k_s. Far above the boundary layer it is exact."""
        for f in (2000.0, 8000.0):
            w = 30.0 * AIR.delta_v(f)
            exact = abs(np.imag(channel.k_s(w, f, AIR))) * D
            thin = float(laws.attenuation_width(D, f, AIR)) / w
            self.assertLess(abs(exact / thin - 1.0), 0.05, f)


class DiffuseLaw(unittest.TestCase):
    """Claim C3 against the angle integral."""

    def test_G_area(self):
        """Each resonance carries the area 4 in X (claim C3c)."""
        val, _ = integrate.quad(lambda t: float(laws.G_term(1.0 + t * t, 1)) * 2.0 * t, 0.0, np.inf, limit=200)
        self.assertAlmostEqual(val, 4.0, places=6)

    def test_G_is_the_sum_of_terms(self):
        X = np.array([0.5, 1.2, 2.5, 3.7])
        ref = sum(laws.G_term(X / n, n) for n in range(1, 5))
        np.testing.assert_allclose(laws.G(X), ref, rtol=1e-12)

    def test_narrow_lossless_slit_is_exact(self):
        """For a narrow lossless slit the line is narrow and the closed form is exact."""
        for w in (1e-7, 1e-6):
            for d in (0.02, 0.08):
                f1 = laws.resonance_frequency(w, d, 1, AIR, lossy=False)
                f = f1 * np.array([1.15, 1.3, 1.6, 2.4, 3.3])
                diff = db(tau_diffuse(SlitGap.straight(w, d), f, AIR, False), laws.tau_diffuse_law(w, d, f, AIR, False))
                self.assertLess(np.abs(diff).max(), 0.02, (w, d))

    def test_lossy_within_1dB(self):
        """Claim C3 criterion inside its range: 1.1 < X_1 < 1.4, w >= w_c, w << d."""
        for w in (2e-3, 4e-3):
            f1 = laws.resonance_frequency(w, D, 1, AIR, lossy=True)
            f = f1 * np.array([1.15, 1.25, 1.35])
            self.assertTrue(np.all(w >= laws.diffuse_terms(w, D, f, AIR)["wc"][0]))
            diff = db(tau_diffuse(SlitGap.straight(w, D), f, AIR, True), laws.tau_diffuse_law(w, D, f, AIR, True))
            self.assertLess(np.abs(diff).max(), 1.0, w)

    def test_loss_factor_exponent(self):
        """At fixed X_1 the ratio of the lossy to the lossless law is 1 / (1 + (w_c/w)^2)."""
        t = laws.diffuse_terms(0.5e-3, D, 5000.0, AIR, True)
        self.assertAlmostEqual(float(t["loss"][0]), float(1.0 / (1.0 + (t["wc"][0] / 0.5e-3) ** 2)), places=14)


class BreachLaw(unittest.TestCase):
    """Claim C5 asymptotes against the exact leak area, inside their ranges."""

    @staticmethod
    def exact(w, f, lossy):
        return leak_area(SlitGap.straight(w, D), f, AIR, lossy)

    def test_below_is_the_low_frequency_limit(self):
        f = np.array([100.0, 200.0])
        for w in (1e-5, 1e-4):
            ratio = self.exact(w, f, False) / laws.leak_area_law("below", w, D, f, AIR)
            self.assertLess(np.abs(ratio - 1.0).max(), 0.02, w)

    def test_below_in_range(self):
        pts = bands.band_points([1000.0])[0]
        for w in (1e-5, 1e-4, 1e-3):
            self.assertTrue(laws.law_in_range("below", w, D, pts, AIR, lossy=False))
            ratio = np.mean(self.exact(w, pts, False)) / np.mean(laws.leak_area_law("below", w, D, pts, AIR))
            self.assertLess(abs(ratio ** -0.5 - 1.0), 0.25, w)

    def test_resonant_lossless_is_exact_for_narrow_slits(self):
        pts = bands.band_points([6300.0])[0]
        for w in (1e-7, 1e-6):
            self.assertTrue(laws.law_in_range("resonant_lossless", w, D, pts, AIR, lossy=False))
            ratio = np.mean(self.exact(w, pts, False)) / np.mean(laws.leak_area_law("resonant_lossless", w, D, pts, AIR))
            self.assertLess(abs(ratio - 1.0), 0.01, w)

    def test_resonant_thin_in_range(self):
        f = np.array([6300.0])
        for w in (0.3e-3, 0.4e-3):
            self.assertTrue(laws.law_in_range("resonant_thin", w, D, f, AIR, lossy=True), w)
            ratio = (self.exact(w, f, True) / laws.leak_area_law("resonant_thin", w, D, f, AIR)).item()
            self.assertLess(abs(ratio ** (-1.0 / 3.0) - 1.0), 0.25, w)

    def test_range_rules(self):
        pts = bands.band_points([3150.0])[0]
        self.assertFalse(laws.law_in_range("below", 1e-4, D, pts, AIR, lossy=False))
        self.assertFalse(laws.law_in_range("resonant_lossless", 1e-6, D, pts, AIR, lossy=False))
        self.assertFalse(laws.law_in_range("resonant_thin", 1e-6, D, pts, AIR, lossy=False))
        self.assertFalse(laws.law_in_range("below", 1e-4, D, bands.band_points([500.0])[0], AIR, lossy=True))

    def test_breach_width_law_inverts_the_leak_law(self):
        """Band mean of the leak law at the returned width meets eps <tau_leaf> S / L."""
        pts = bands.band_points([1000.0])[0]
        for law, lossy in (("below", False), ("resonant_thin", True)):
            p = pts if law == "below" else bands.band_points([6300.0])[0]
            w = laws.breach_width_law(law, 1e-4, 1.89, 6.0, D, p, AIR, 1.0)
            leak = np.mean(laws.leak_area_law(law, w, D, p, AIR))
            self.assertAlmostEqual(leak * 6.0 / (1.89 * 1e-4), laws.breach_epsilon(1.0), places=8)

    def test_exact_breach_width(self):
        """The study's exact solver against the narrow-slit resonant law (exact in that limit)."""
        from studies import breach

        pts = bands.band_points([6300.0])[0]
        tau = 10.0 ** (-4.0)
        (w,), _ = breach.exact_breach(pts, False, [laws.breach_epsilon(1.0) * tau])
        law = laws.breach_width_law("resonant_lossless", tau, breach.AREA, breach.GAP_LENGTH, D, pts, AIR)
        self.assertLess(abs(law / w - 1.0), 0.01)

    def test_gap_is_the_full_perimeter(self):
        """The reference door: leaf 0.9 m x 2.1 m, gap along the whole 6.0 m perimeter, in the code and the result file."""
        from studies import breach, read_result

        self.assertEqual(breach.GAP_LENGTH, 6.0)
        self.assertEqual(breach.AREA, 0.9 * 2.1)
        self.assertAlmostEqual(sum(L for _, L, _ in breach.REFERENCE_CLEARANCE), breach.GAP_LENGTH, places=12)
        self.assertEqual(read_result("breach")["inputs"]["gap_length_m"], breach.GAP_LENGTH)

    def test_stored_headline_matches_the_code(self):
        """The 40 dB, 4 kHz breach widths of results/breach.json, recomputed (real and ideal air)."""
        from studies import breach, read_result

        head = read_result("breach")["data"]["headline"]
        pts = bands.band_points([4000.0])[0]
        target = [laws.breach_epsilon(1.0) * 1e-4]
        real = breach.exact_breach(pts, True, target)[0][0]
        ideal = breach.exact_breach(pts, False, target)[0][0]
        self.assertAlmostEqual(real / head["breach_40dB_4kHz_real_air_m"], 1.0, delta=1e-6)
        self.assertAlmostEqual(ideal / head["breach_40dB_4kHz_lossless_m"], 1.0, delta=1e-6)
        self.assertAlmostEqual(head["breach_40dB_4kHz_ratio_real_over_lossless"], real / ideal, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
