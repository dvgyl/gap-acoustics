"""Tests of the level-1 library: V1, V2, V4, V5, V12, V13, V14, junctions, and support tests.

Run from the project folder:  python -m unittest discover -s tests
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import optimize

from gap_acoustics import (
    Air, Branch, Door, HoleGap, MassLawLeaf, Segment, SlitGap, bands, channel, door_R, incidence,
    laws, leak_area, levels, network, radiation, rating_Rw, rating_STC, sigma, spectrum_terms, tau_diffuse,
)
from gap_acoustics.incidence import leak_area_channel, sigma_tl

GOLDEN = json.loads((Path(__file__).parent / "golden_core.json").read_text())
AIR = Air()


def db(a, b):
    return 10.0 * np.log10(np.asarray(a) / np.asarray(b))


def peak(fun, f_lo, f_hi, n=2001):
    """(f, value) of the maximum of a smooth single-peaked fun(f) in [f_lo, f_hi]."""
    fs = np.linspace(f_lo, f_hi, n)
    i = int(np.argmax(fun(fs)))
    lo, hi = fs[max(i - 1, 0)], fs[min(i + 1, n - 1)]
    res = optimize.minimize_scalar(lambda f: -fun(f), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-6})
    return res.x, -res.fun


class V1ChannelFunctions(unittest.TestCase):
    """Thin-layer and low-frequency limits; friction equals inertia at 2.25 delta_v."""

    def test_thin_layer_limit(self):
        for shape in ("slit", "tube"):
            for f in (100.0, 1000.0, 8000.0):
                size = 300.0 * AIR.delta_v(f)
                exact = channel.k_s(size, f, AIR, shape)
                limit = channel.thin_layer_k_s(size, f, AIR)
                self.assertLess(abs(exact / limit - 1.0), 1e-3, (shape, f))

    def test_low_frequency_limit(self):
        for shape in ("slit", "tube"):
            for f in (100.0, 1000.0, 8000.0):
                size = 0.03 * AIR.delta_v(f)
                exact = channel.series_impedance(size, f, AIR, shape)
                limit = channel.low_frequency_series_impedance(size, f, AIR, shape)
                self.assertLess(abs(exact / limit - 1.0), 1e-3, (shape, f))

    def test_friction_equals_inertia(self):
        self.assertLess(abs(channel.friction_inertia_crossing("slit") / 2.25 - 1.0), 0.005)

    def test_lossless_switch(self):
        self.assertAlmostEqual(complex(channel.k_s(1e-4, 1000.0, AIR, lossy=False)), complex(AIR.k(1000.0)))


class V2LosslessPeak(unittest.TestCase):
    """Lossless slit, normal incidence: the peak of sigma is lambda/pi for every width."""

    def test_peak(self):
        for w in (0.25e-3, 0.5e-3, 1e-3, 2e-3, 4e-3):
            g = SlitGap.straight(w, 0.04)
            fun = lambda f: sigma(g, f, 0.0, AIR, lossy=False) * np.pi / AIR.wavelength(f)
            _, p = peak(fun, 3000.0, 4500.0)
            self.assertLess(abs(p - 1.0), 0.005, w)


class V4PeakLaw(unittest.TestCase):
    """Lossy peak = (lambda/pi) [1 + (w_c/w)^2]^(-2), with X from Re(k_s) (row A1)."""

    @staticmethod
    def peak_and_law(w, d=0.04):
        g = SlitGap.straight(w, d)
        fun = lambda f: sigma(g, f, 0.0, AIR) * np.pi / AIR.wavelength(f)
        fp, p = peak(fun, 3000.0, 4500.0)
        k = float(AIR.k(fp))
        deff = d + 2.0 * radiation.slit_end_correction(w, k)
        X = float(np.real(channel.k_s(w, fp, AIR))) * deff / np.pi
        wc = float(incidence.critical_width(d, fp, 1, X, AIR))
        return p, (1.0 + (wc / w) ** 2) ** -2, wc

    def test_law_within_0p3_dB(self):
        for w in (2.5e-3, 3e-3, 4e-3, 6e-3):
            p, law, wc = self.peak_and_law(w)
            self.assertGreaterEqual(w, 2.0 * wc)
            self.assertLess(abs(db(p, law)), 0.3, w)

    def test_table_two_decimals(self):
        ref = GOLDEN["V4_peak_table"]
        for w, rp, rl in zip(ref["width_m"], ref["peak_ratio"], ref["peak_law"]):
            p, law, _ = self.peak_and_law(w)
            self.assertEqual(round(p, 2), round(rp, 2), w)
            self.assertEqual(round(law, 2), round(rl, 2), w)


class V5ChannelForm(unittest.TestCase):
    """Angle integral against the channel form A = (4 pi / k^2) trace[4 R1 Y21^H R2 Y21]."""

    F = np.array([300.0, 1000.0, 3000.0, 3800.0, 4200.0, 6000.0, 9000.0])

    def test_slits(self):
        for g in (SlitGap.straight(2e-3, 0.04), SlitGap.straight(0.3e-3, 0.04),
                  SlitGap.straight(2e-3, 0.04, mount="edge"),
                  SlitGap((Segment(2e-3, 0.028), Segment(0.5e-3, 0.012)))):
            for lossy in (True, False):
                d = db(leak_area(g, self.F, AIR, lossy), leak_area_channel(g, self.F, AIR, lossy))
                self.assertLess(np.abs(d).max(), 0.05, (g, lossy))

    @staticmethod
    def hemisphere(g, f, panels):
        """(1/pi) x integral of sigma over the hemisphere, composite Gauss-Legendre in (theta, phi)."""
        x, w = np.polynomial.legendre.leggauss(8)

        def rule(a, b):
            e = np.linspace(a, b, panels + 1)
            h = 0.5 * np.diff(e)[:, None]
            return ((0.5 * (e[:-1] + e[1:]))[:, None] + h * x).ravel(), (h * w).ravel()

        th, wt = rule(0.0, np.pi / 2)
        ph, wp = rule(0.0, np.pi)           # phi in (0, pi); the other half is the mirror image
        T, P = np.meshgrid(th, ph, indexing="ij")
        s = np.sin(T) * np.cos(P)
        val = np.einsum("i,j,ij->", wt, wp, sigma_tl(g, f, s, AIR) * np.sin(T))
        return 2.0 * val / np.pi

    def test_slit_full_hemisphere(self):
        """The direct integral over the hemisphere, not only over s."""
        g = SlitGap.straight(2e-3, 0.04)
        for f in (1000.0, 4200.0):
            coarse, fine = self.hemisphere(g, f, 40), self.hemisphere(g, f, 80)
            self.assertLess(abs(db(coarse, fine)), 0.005, f)
            self.assertLess(abs(db(fine, leak_area_channel(g, f, AIR))), 0.05, f)

    def test_holes(self):
        for a in (1e-3, 5e-3, 15e-3):
            for lossy in (True, False):
                h = HoleGap(a, 0.04)
                d = db(leak_area(h, self.F, AIR, lossy), leak_area_channel(h, self.F, AIR, lossy))
                self.assertLess(np.abs(d).max(), 0.05, (a, lossy))


class V12Hole(unittest.TestCase):
    """Lossless hole: resonant cross-section lambda^2/(2 pi) for small k a; sub-resonant tau = 2 a^2 / d_eff^2.

    lambda^2/(2 pi) is the limit k a -> 0. A finite disc is slightly directive:
    its radiation resistance is 1 - J1(2 k a)/(k a) = (k a)^2/2 [1 - (k a)^2/6 + ...],
    so the on-axis peak is lambda^2/(2 pi) [1 + (k a)^2/6]: 1.8% too high at
    k a = 0.33. The 1% criterion therefore holds only for k a below about 0.24.
    """

    KA_MAX = 0.24

    def peak(self, a):
        h = HoleGap(a, 0.04)
        fun = lambda f: sigma(h, f, 0.0, AIR, lossy=False) * 2.0 * np.pi / AIR.wavelength(f) ** 2
        f0, p = peak(fun, 3000.0, 4500.0)
        return float(AIR.k(f0)) * a, p

    def test_resonant_cross_section(self):
        for a in (0.5e-3, 1e-3, 2e-3):
            ka, p = self.peak(a)
            self.assertLess(ka, self.KA_MAX, a)
            self.assertLess(abs(p - 1.0), 0.01, a)

    def test_directivity_excess(self):
        ka, p = self.peak(5e-3)
        self.assertGreater(ka, self.KA_MAX)
        self.assertLess(abs(p - (1.0 + ka**2 / 6.0)), 2e-3, ka)

    def test_sub_resonant(self):
        for a in (0.5e-3, 1e-3, 2e-3):
            h = HoleGap(a, 0.04)
            deff = 0.04 + 2.0 * radiation.disc_end_correction(a)
            tau = sigma(h, 50.0, 0.0, AIR, lossy=False) / h.area
            self.assertLess(abs(tau / (2.0 * a**2 / deff**2) - 1.0), 0.01, a)


class V13ReferenceTable(unittest.TestCase):
    """Bare 2 mm x 40 mm gap: third-octave R_slit from 500 Hz to 8 kHz."""

    def test_table(self):
        ref = GOLDEN["V13_band_R"]
        g = SlitGap.straight(ref["width_m"], ref["depth_m"])
        R = bands.band_R(lambda f: tau_diffuse(g, f, AIR), ref["bands_hz"])
        self.assertLess(np.abs(R - np.array(ref["R_dB"])).max(), ref["tolerance_dB"], np.round(R, 2))


def gomperts_tau(w, d, f, m=8.0, n=1.0, air=AIR):
    """Gomperts slit formula as printed in Kim, JAABE 11, 205 (2012), Eq. (1)."""
    K = air.k(f) * w
    X = d / w
    e = (np.log(8.0 / K) - 0.57722) / np.pi
    num = m * K * np.cos(K * e) ** 2
    den = 2.0 * n**2 * (np.sin(K * (X + 2 * e)) ** 2 / np.cos(K * e) ** 2
                        + K**2 / (2.0 * n**2) * (1.0 + np.cos(K * X) * np.cos(K * (X + 2 * e))))
    return num / den


class V14Gomperts(unittest.TestCase):
    """Level 1 with loss off, the Gomperts end correction and no angle shift (2 x normal incidence)."""

    def test_away_from_peaks(self):
        f = np.geomspace(100.0, 8000.0, 1500)
        for w in (0.5e-3, 1e-3, 2e-3):
            for d in (0.02, 0.04, 0.1):
                g = SlitGap.straight(w, d)
                tl = 2.0 * sigma(g, f, 0.0, AIR, lossy=False, end_correction="gomperts") / w
                K = AIR.k(f) * w
                phase = AIR.k(f) * (d + 2.0 * w * (np.log(8.0 / K) - 0.57722) / np.pi) / np.pi
                use = (np.abs(phase - np.round(phase)) > 0.15) & (K <= 0.5)
                diff = db(tl[use], gomperts_tau(w, d, f[use]))
                self.assertLess(np.abs(diff).max(), 0.3, (w, d))


class Junctions(unittest.TestCase):
    """Level 1 uses the exact (mode-matching) junction end correction of a width step."""

    STEPPED = (Segment(2e-3, 40e-3), Segment(0.5e-3, 12e-3))

    def test_default_is_exact(self):
        from gap_acoustics import modematch
        g = SlitGap(self.STEPPED)
        self.assertEqual(network.junctions(g), modematch.junctions(g))
        exact = sigma(SlitGap(self.STEPPED, junctions=modematch.junctions(g)), [500.0, 3000.0], 0.3)
        np.testing.assert_array_equal(sigma(g, [500.0, 3000.0], 0.3), exact)

    def test_bound_is_higher(self):
        for a in (0.1, 0.5, 0.9):
            ratio = network.junction_end_correction(a, 1.0, "bound") / network.junction_end_correction(a, 1.0, "exact")
            self.assertTrue(1.02 < ratio < 1.3, (a, ratio))

    def test_stepped_gap_agrees_with_level2(self):
        for mount in ("mid", "edge"):
            g = SlitGap(self.STEPPED, mount=mount)
            for f in (500.0, 2000.0, 5000.0):
                for s in (0.0, 0.5):
                    d = db(sigma(g, f, s), sigma(g, f, s, level="mm"))
                    self.assertLess(abs(d), 0.1, (mount, f, s))

    def test_exact_junction_matters(self):
        """A 2 mm to 8 mm step at low frequency: the exact value agrees with level 2, the bound does not."""
        g = SlitGap((Segment(2e-3, 10e-3), Segment(8e-3, 10e-3)))
        bound = SlitGap(g.segments, junctions=network.junctions(g, "bound"))
        for f in (200.0, 500.0):
            ref = sigma(g, f, level="mm")
            self.assertLess(abs(db(sigma(g, f), ref)), 0.01, f)
            self.assertGreater(abs(db(sigma(bound, f), ref)), 0.015, f)


class Ratings(unittest.TestCase):
    """R_w and STC against worked examples (sources in golden_core.json)."""

    def test_iso717_example(self):
        ex = GOLDEN["ISO717_example"]
        self.assertEqual(rating_Rw(ex["R_dB"], ex["bands_hz"]), ex["Rw"])
        self.assertEqual(spectrum_terms(ex["R_dB"], ex["bands_hz"]), (ex["C"], ex["Ctr"]))

    def test_stc_example(self):
        ex = GOLDEN["STC_example"]
        TL = np.array(ex["TL_dB"], float)
        self.assertEqual(rating_STC(TL, ex["bands_hz"]), ex["STC"])
        from gap_acoustics.partition import STC_CONTOUR
        deficiency = np.clip(STC_CONTOUR + ex["STC"] - TL, 0, None)
        self.assertEqual(deficiency.tolist(), ex["deficiencies_dB"])

    def test_door(self):
        """A sealed mass-law door against the same door with a gap."""
        leaf = MassLawLeaf(25.0)
        fc = bands.nominal(100, 5000)
        sealed = door_R(Door(1.89, (), leaf), fc)
        leaky = door_R(Door(1.89, ((SlitGap.straight(2e-3, 0.04), 5.8),), leaf), fc)
        self.assertTrue(np.all(leaky < sealed))
        self.assertGreater(rating_Rw(sealed, fc), rating_Rw(leaky, fc))


class Support(unittest.TestCase):
    def test_edge_mount_mirror(self):
        """Below resonance a gap at a floor passes 4 (d_eff,mid / d_eff,edge)^2 times more."""
        w, d, f = 1e-3, 0.04, 100.0
        k = float(AIR.k(f))
        mid = sigma(SlitGap.straight(w, d), f, 0.0, AIR, lossy=False)
        edge = sigma(SlitGap.straight(w, d, mount="edge"), f, 0.0, AIR, lossy=False)
        dm = d + 2 * radiation.slit_end_correction(w, k)
        de = d + 2 * radiation.slit_end_correction(2 * w, k)
        self.assertLess(abs(edge / mid / (4 * dm**2 / de**2) - 1.0), 0.01)

    def test_field_incidence_small_hole(self):
        """For an angle-independent sigma, field incidence to 78 deg gives 1/(1 + cos 78 deg) of diffuse."""
        h = HoleGap(0.2e-3, 0.01)
        f = 200.0
        ratio = tau_diffuse(h, f, AIR, max_angle=78.0) / tau_diffuse(h, f, AIR)
        self.assertLess(abs(ratio * (1.0 + np.cos(np.radians(78.0))) - 1.0), 1e-3)

    def test_comb_split_across_segments(self):
        br = Branch(0.15e-3, 0.022, count=16, pitch=0.3e-3)
        one = SlitGap.straight(2e-3, 0.04, branches=(br,))
        two = SlitGap((Segment(2e-3, 0.0182), Segment(2e-3, 0.0218)), branches=(br,))
        f = np.array([2000.0, 3150.0, 4000.0])
        np.testing.assert_allclose(sigma(one, f, 0.3), sigma(two, f, 0.3), rtol=1e-10)

    def test_comb_shapes(self):
        self.assertAlmostEqual(Branch(1e-4, 0.02, count=4, septum=2e-4).spacing, 3e-4, places=15)
        with self.assertRaises(ValueError):
            Branch(1e-4, 0.02, count=4, pitch=3e-4, septum=1e-4)
        too_long = SlitGap.straight(2e-3, 0.004, branches=(Branch(1e-4, 0.02, count=40, pitch=2e-4),))
        with self.assertRaises(ValueError):
            sigma(too_long, 1000.0)

    def test_levels_registry(self):
        calls = []

        def fake(gap, f, s=0.0, air=AIR, lossy=True, **kw):
            calls.append((f, s))
            return 2.0 * f + s

        levels.register("test-fake", fake)
        out = sigma(None, np.array([1.0, 2.0]), np.array([0.5, 0.25]), level="test-fake")
        np.testing.assert_allclose(out, [2.5, 4.25])
        self.assertEqual(len(calls), 2)
        with self.assertRaises(KeyError):
            levels.solver("no-such-level")

    def test_bands(self):
        pts = bands.band_points([1000.0], 25)
        self.assertAlmostEqual(np.exp(np.log(pts).mean()), 1000.0)
        self.assertLess(pts.max() / pts.min(), 10 ** 0.1)

    def test_result_writer(self):
        import studies

        with tempfile.TemporaryDirectory() as tmp:
            old = studies.RESULTS
            studies.RESULTS = Path(tmp)
            try:
                path = studies.write_result("demo", {"x": np.arange(3)}, {"w": 1e-3}, AIR)
                doc = json.loads(path.read_text())
            finally:
                studies.RESULTS = old
        self.assertEqual(doc["data"]["x"], [0, 1, 2])
        self.assertIn("source_sha256", doc["code_version"])
        self.assertEqual(doc["air"]["T_celsius"], 20.0)


class HoleMounts(unittest.TestCase):
    """HoleGap(mount="edge" | "corner"): image mouths in rigid planes on both sides of the wall."""

    def peaks(self, a, l):
        f1 = AIR.c0 / (2 * (l + 2 * radiation.FLANGED_TUBE_END * a))
        fs = np.linspace(0.85 * f1, 1.05 * f1, 801)
        return {m: leak_area_channel(HoleGap(a, l, mount=m), fs, AIR).max() for m in ("mid", "edge", "corner")}

    def test_corner_gain_of_damped_hole(self):
        """Damped hole l = 22 cm, d = 3.8 mm (Gomperts' arrow): corner gain 11.8 dB, as diagnose_E2.corner_factor."""
        stored = json.loads((Path(__file__).parents[1] / "results" / "diagnose_E2.json").read_text())
        row = next(r for r in stored["results"]["corner_factor"] if r["tip"] == "corner")
        p = self.peaks(row["d_mm"] * 1e-3 / 2, 0.22)
        corner, edge = db(p["corner"], p["mid"]), db(p["edge"], p["mid"])
        self.assertLess(abs(corner - 11.8), 0.05)
        self.assertLess(abs(corner - row["gain_corner_dB"]), 1e-6)
        self.assertLess(abs(edge - row["gain_edge_dB"]), 1e-6)

    def test_angle_integral_equals_channel_form(self):
        for mount in ("edge", "corner"):
            h = HoleGap(1.9e-3, 0.22, mount=mount, offset=3e-3)
            f = np.array([300.0, 750.0, 1500.0])
            np.testing.assert_allclose(leak_area(h, f, AIR), leak_area_channel(h, f, AIR), rtol=1e-9)

    def test_mid_mount_unchanged(self):
        self.assertEqual(sigma(HoleGap(2e-3, 0.04), 1000.0, 0.3), sigma(HoleGap(2e-3, 0.04, mount="mid"), 1000.0, 0.3))

    def test_checks(self):
        with self.assertRaises(ValueError):
            HoleGap(1e-3, 0.04, mount="floor")
        with self.assertRaises(ValueError):
            HoleGap(1e-3, 0.04, mount="edge", offset=0.5e-3)
        with self.assertRaises(ValueError):
            HoleGap(1e-3, 0.04, pitch=5e-3, mount="corner")
        with self.assertRaises(NotImplementedError):
            levels.sigma(HoleGap(1e-3, 0.04, mount="edge"), 1000.0, level="mm")


class SlitArray(unittest.TestCase):
    """SlitGap(pitch=p): one slit of an infinite array of parallel slits (radiation.slit_array_impedance)."""

    def test_lossless_peak_is_full_transmission(self):
        """Below the first grating order, the lossless resonance passes all the power on one period."""
        for p in (5e-3, 20e-3, 60e-3):
            g = SlitGap.straight(1e-3, 0.04, pitch=p)
            fs = np.linspace(3500.0, 4500.0, 201)
            _, top = peak(lambda f: sigma(g, f, 0.0, AIR, lossy=False), 3500.0, 4500.0, n=201)
            self.assertLess(abs(top / p - 1.0), 1e-6, p)
            self.assertTrue(np.all(sigma(g, fs, 0.0, AIR, lossy=True) < p))

    def test_open_wall(self):
        """pitch = width: no wall is left, so a lossless 'slit' passes everything at any frequency."""
        g = SlitGap.straight(2e-3, 0.04, pitch=2e-3)
        f = np.array([250.0, 1000.0, 4000.0, 9000.0])
        np.testing.assert_allclose(sigma(g, f, 0.0, AIR, lossy=False), 2e-3, rtol=1e-9)

    def test_oblique_and_checks(self):
        g = SlitGap.straight(1e-3, 0.04, pitch=20e-3)
        self.assertGreater(sigma(g, 2000.0, 0.3, AIR, sx=0.4), 0.0)
        with self.assertRaises(ValueError):
            sigma(g, 2000.0, 0.8, AIR, sx=0.8)
        with self.assertRaises(ValueError):
            sigma(SlitGap.straight(1e-3, 0.04), 2000.0, 0.0, AIR, sx=0.1)
        with self.assertRaises(ValueError):
            SlitGap.straight(1e-3, 0.04, pitch=0.5e-3)
        with self.assertRaises(ValueError):
            SlitGap.straight(1e-3, 0.04, pitch=5e-3, mount="edge")
        with self.assertRaises(NotImplementedError):
            leak_area(g, 1000.0, AIR)
        with self.assertRaises(NotImplementedError):
            levels.sigma(g, 1000.0, level="mm")


class ExtremeWidths(unittest.TestCase):
    """Widths far below the continuum limit (about 70 nm) must still return (found by WP5)."""

    def test_lossless_nanometre_slit_returns(self):
        import time

        t0 = time.perf_counter()
        out = tau_diffuse(SlitGap.straight(1e-8, 0.04), [7943.3], AIR, lossy=False)
        self.assertLess(time.perf_counter() - t0, 1.0)
        # the leak law: no loss, X_1 = 1.17, so tau_d is about G(X_1)
        self.assertLess(abs(out[0] / laws.G(7943.3 / laws.resonance_frequency(1e-8, 0.04, lossy=False)) - 1), 0.05)

    def test_strongly_attenuating_slit_gives_zero(self):
        """|Im k_s| d is about 1000: the transfer matrix overflows, but the transmission is 0."""
        f = bands.band_points([100.0])[0]
        g = SlitGap.straight(3e-8, 0.04)
        self.assertGreater(float(np.abs(channel.k_s(3e-8, f[0], AIR).imag)) * 0.04, 500.0)
        with np.errstate(over="raise", invalid="raise"):
            out = leak_area(g, f, AIR, True)
        self.assertTrue(np.all(out >= 0.0) and np.all(out < 1e-200))
        comb = SlitGap.straight(3e-8, 0.04, branches=(Branch(1e-4, 0.02, count=8, pitch=3e-4),))
        self.assertTrue(np.all(np.isfinite(leak_area(comb, f[:3], AIR))))

    def test_scaled_matrix_is_the_matrix(self):
        """Where both are finite, exp(scale) T_scaled equals the plain cascade."""
        g = SlitGap.tapered(3e-7, 9e-7, 0.04, n=8, branches=(Branch(1e-4, 0.02, count=4, pitch=3e-4),))
        f = np.array([100.0, 1000.0])
        T, scale = network.gap_matrix_scaled(g, f, 0.0, AIR)
        self.assertGreater(scale.max(), 30.0)
        np.testing.assert_allclose(T * np.exp(scale)[..., None, None], network.gap_matrix(g, f, 0.0, AIR), rtol=1e-12)
        ref = network.cascade([network.segment_matrix(s.width, s.depth, f, 0.0, AIR) for s in
                               SlitGap.tapered(3e-7, 9e-7, 0.04, n=8).segments])
        T2, s2 = network.gap_matrix_scaled(SlitGap.tapered(3e-7, 9e-7, 0.04, n=8), f, 0.0, AIR)
        np.testing.assert_allclose(T2 * np.exp(s2)[..., None, None], ref, rtol=1e-12)


class ClosedForm(unittest.TestCase):
    def test_closed_form_is_the_law(self):
        f = np.array([4500.0, 6000.0, 9000.0])
        for lossy in (False, True):
            np.testing.assert_array_equal(incidence.tau_diffuse_closed_form(2e-3, 0.04, f, AIR, lossy),
                                          laws.tau_diffuse_law(2e-3, 0.04, f, AIR, lossy))


if __name__ == "__main__":
    unittest.main()
