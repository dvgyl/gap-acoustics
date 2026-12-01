"""Tests of level 2 (mode matching): V6, V8, V11 of the plan, the end correction, steps and holes.

Run:      python -m unittest discover -s tests -p "test_modematch.py"
Regenerate the golden file (about 3 minutes):
          python tests/test_modematch.py --regen
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import scipy
from scipy import special

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gap_acoustics import Air, HoleGap, Segment, SlitGap, bands, channel, levels, network, radiation  # noqa: E402
from gap_acoustics import modematch as mm  # noqa: E402
from gap_acoustics.mm import finite, holes, slit2d, strip  # noqa: E402
from gap_acoustics.mm.quad import cos_correlation  # noqa: E402

GOLDEN = Path(__file__).with_name("golden_modematch.json")
AIR = Air()
EULER = np.euler_gamma

# The asymmetric gap of V8: a 2 mm clearance through a 40 mm leaf, then a 0.5 mm opening along a 12 mm stop.
L_GAP = SlitGap((Segment(2e-3, 40e-3), Segment(0.5e-3, 12e-3)))
STRAIGHT = SlitGap.straight(2e-3, 40e-3)


def plan_end_correction(w, kw):
    """Section 4.4: Delta = (w / pi) [ln(pi / (k w)) + 1 - gamma_E]."""
    return w / np.pi * (np.log(np.pi / kw) + 1.0 - EULER)


def symmetric_step(alpha):
    """Conformal-map end correction of a centred 2D step, over the narrow width (alpha = w_narrow / w_wide)."""
    return (((1 + alpha**2) / (2 * alpha)) * np.log((1 + alpha) / (1 - alpha)) - np.log(4 * alpha / (1 - alpha**2))) / np.pi


def transfer(gap, f, s, lossy, mount="mid"):
    """Volume velocity out of mouth 2 per unit incident pressure on side 1 (wavevector without x part)."""
    med = slit2d.medium(f, s, AIR, mm._plane_mode(f, AIR, lossy))
    return slit2d.solve(mm._parts(gap, mm.N_SLIT), med, mount).flux_out


def v6_table(mount, n_per_band, f_min=500.0, f_max=8000.0, rtol=1e-5):
    """Band R of a 2 mm x 40 mm slit: length 10 lambda (band centre) against the infinite slit."""
    w, d = 2e-3, 40e-3
    rows = []
    for c in bands.centres(f_min, f_max):
        L = 10.0 * AIR.c0 / c
        pts = bands.band_points([c], n_per_band)[0]
        fin = np.mean([mm.finite_slit_leak_area(w, d, L, f, AIR, True, mount) / L for f in pts])
        inf = np.mean([mm.infinite_slit_leak_area(w, d, f, AIR, True, mount, rtol) for f in pts])
        rows.append({"band": float(c), "length": L, "R_finite": -10 * np.log10(fin / w),
                     "R_infinite": -10 * np.log10(inf / w)})
    for r in rows:
        r["diff_dB"] = r["R_finite"] - r["R_infinite"]
    return rows


def end_correction_table():
    rows = []
    for kw in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        w = 1e-3
        f = kw / w * AIR.c0 / (2 * np.pi)
        exact = mm.end_correction(w, f, 0.0, AIR) / w
        piston = float(np.imag(0.5 * strip.modal_integrals(kw, 1)[0, 0]))
        plan = plan_end_correction(w, kw) / w
        gomperts = float(radiation.slit_end_correction(w, kw / w, "gomperts")) / w
        rows.append({"kw": kw, "level2": exact, "plan_4_4": plan, "rel_diff": (exact - plan) / plan,
                     "uniform_piston": piston, "gomperts": gomperts})
    return rows


def code_version():
    h = hashlib.sha256()
    for p in sorted((ROOT / "gap_acoustics" / "mm").glob("*.py")) + [ROOT / "gap_acoustics" / "modematch.py"]:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def timing():
    """Seconds per frequency of the main calls (the second call, with warm caches)."""
    out = {}

    def clock(name, fun):
        """Wall and CPU seconds for a new frequency, and for a new angle at the same frequency."""
        fun(1000.0, 0.3)
        row = {}
        for case, (f, s) in (("new_frequency", (1003.0, 0.3)), ("new_angle", (1003.0, 0.31))):
            t, c = time.perf_counter(), time.process_time()
            fun(f, s)
            row[case] = {"wall": time.perf_counter() - t, "cpu": time.process_time() - c}
        out[name] = row

    clock("sigma straight slit (16 cross modes)", lambda f, s: levels.sigma(STRAIGHT, f, s, level="mm"))
    clock("sigma stepped gap (16 + 64 cross modes)", lambda f, s: levels.sigma(L_GAP, f, s, level="mm"))
    clock("end_correction (32 and 64 modes, extrapolated)", lambda f, s: mm.end_correction(1e-3, f, s))
    clock("finite slit L = 3.4 m, sigma (43 modes)",
          lambda f, s: levels.sigma(SlitGap.straight(2e-3, 40e-3, length=3.432), f, s, level="mm"))
    clock("finite slit L = 3.4 m, diffuse leak area (no angle)",
          lambda f, s: mm.finite_slit_leak_area(2e-3, 40e-3, 3.432, f))
    clock("infinite slit diffuse leak area (angle integral)", lambda f, s: mm.infinite_slit_leak_area(2e-3, 40e-3, f))
    clock("one hole a = 5 mm (8 radial modes)", lambda f, s: levels.sigma(HoleGap(5e-3, 40e-3), f, s, level="mm"))
    clock("row of holes a = 2 mm, pitch 20 mm, lattice",
          lambda f, s: levels.sigma(HoleGap(2e-3, 40e-3, 20e-3), f, s, level="mm"))
    clock("row of holes a = 2 mm, pitch 6 mm, orders",
          lambda f, s: levels.sigma(HoleGap(2e-3, 40e-3, 6e-3), f, s, level="mm"))
    return out


SIGMA_SAMPLES = [
    ("straight mid lossy", STRAIGHT, 3850.0, 0.0, True),
    ("straight mid lossless", STRAIGHT, 3850.0, 0.6, False),
    ("straight edge lossy", SlitGap.straight(1e-3, 40e-3, mount="edge"), 2000.0, 0.3, True),
    ("L gap lossy", L_GAP, 2100.0, 0.5, True),
    ("finite slit L = 1 m", SlitGap.straight(2e-3, 40e-3, length=1.0), 3000.0, 0.4, True),
    ("one hole", HoleGap(5e-3, 40e-3), 3300.0, 0.3, True),
    ("row pitch 6 mm", HoleGap(2e-3, 40e-3, 6e-3), 3000.0, 0.5, True),
    ("row pitch 40 mm", HoleGap(2e-3, 40e-3, 40e-3), 6000.0, 0.2, True),
]


def sigma_samples():
    return {name: levels.sigma(g, f, s, AIR, lossy, level="mm") for name, g, f, s, lossy in SIGMA_SAMPLES}


def regenerate():
    data = {
        "meta": {"code_version": code_version(), "air": AIR.as_dict(), "numpy": np.__version__,
                 "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "end_correction": end_correction_table(),
        "junction_flush": [{"w_narrow": a, "w_wide": 1.0, "level2": mm.junction_end_correction(a, 1.0),
                            "level1_upper_bound": network.junction_end_correction(a, 1.0)} for a in (0.1, 0.25, 0.5, 0.75)],
        "hole_end_correction_over_a": mm.hole_end_correction(1.0),
        "sigma": sigma_samples(),
        "v6_test_mid": v6_table("mid", 5),
        "v6_full": {"mid": v6_table("mid", 25), "edge": v6_table("edge", 25)},
        "seconds_per_frequency": timing(),
    }
    fd, tmp = tempfile.mkstemp(dir=GOLDEN.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, GOLDEN)
    return data


def golden():
    return json.loads(GOLDEN.read_text())


class TestV11RadiationOperator(unittest.TestCase):
    """V11: a uniform piston strip against its analytic mouth impedance (within 0.5 %)."""

    def test_piston_strip_closed_form(self):
        for kw in (0.01, 0.1, 0.5, 1.0, 3.0):
            num = strip.modal_integrals(kw, 4)[0, 0]
            ref = strip.piston_strip_closed_form(kw)
            self.assertLess(abs(num - ref) / abs(ref), 1e-9, kw)

    def test_piston_strip_low_frequency_form(self):
        # omega rho0 / 2 + i (omega rho0 / pi) [ln(2 / (k w)) + 3/2 - gamma_E]
        for kw in (0.001, 0.01, 0.05):
            z = 0.5 * strip.modal_integrals(kw, 1)[0, 0]
            ref = 0.5 + 1j / np.pi * (np.log(2.0 / kw) + 1.5 - EULER)
            self.assertLess(abs(z - ref) / abs(ref), 5e-3, kw)

    def test_modal_integrals_against_direct_quadrature(self):
        from scipy import integrate
        for kw in (0.7, -3j):
            J = strip.modal_integrals(kw, 6)
            for i, j in ((1, 1), (2, 0), (3, 5)):
                def part(t, fun):
                    return fun(cos_correlation(i, j, t) * special.hankel2(0, kw * t))
                re = integrate.quad(part, 0, 1, args=(np.real,), limit=400, points=[1e-6, 1e-3])[0]
                im = integrate.quad(part, 0, 1, args=(np.imag,), limit=400, points=[1e-6, 1e-3])[0]
                self.assertLess(abs(J[i, j] - (re + 1j * im)), 1e-9)

    def test_disc_piston_closed_form(self):
        # Z / (omega rho0 2 pi a^3) of a uniform disc = [1 - J1(2ka)/(ka) + i S1(2ka)/(ka)] / (2 k a)
        for ka in (0.1, 0.5, 2.0):
            num = holes.single_disc(ka, 1)[0, 0]
            ref = (1 - special.j1(2 * ka) / ka + 1j * special.struve(1, 2 * ka) / ka) / (2 * ka)
            self.assertLess(abs(num - ref) / abs(ref), 1e-7, ka)


class TestEndCorrection(unittest.TestCase):
    """Done criterion: the end correction equals section 4.4 within 0.5 % for k w < 0.1."""

    def test_against_section_4_4(self):
        for kw in (0.001, 0.01, 0.03, 0.0999):
            w = 1e-3
            f = kw / w * AIR.c0 / (2 * np.pi)
            rel = mm.end_correction(w, f, 0.0, AIR) / plan_end_correction(w, kw) - 1.0
            self.assertLess(abs(rel), 5e-3, kw)

    def test_uniform_piston_fails_the_criterion(self):
        # The criterion detects a wrong mouth model: the uniform velocity is 1.2 % too long at k w = 0.1.
        kw = 0.0999
        piston = float(np.imag(0.5 * strip.modal_integrals(kw, 1)[0, 0]))
        self.assertGreater(piston / (plan_end_correction(1.0, kw)) - 1.0, 5e-3)

    def test_angle_enters_through_k_perp(self):
        w, f, s = 1e-3, 3000.0, 0.8
        a = mm.end_correction(w, f, s, AIR)
        b = mm.end_correction(w, f * np.sqrt(1 - s * s), 0.0, AIR)
        self.assertAlmostEqual(a / b, 1.0, places=12)

    def test_edge_mount_is_mirror_of_double_width(self):
        w, f = 1e-3, 2000.0
        self.assertAlmostEqual(mm.end_correction(w, f, 0.0, AIR, "edge") / mm.end_correction(2 * w, f, 0.0, AIR), 1.0, places=10)
        z = mm.mouth_impedance(w, f, 0.0, AIR, "edge") / (2 * mm.mouth_impedance(2 * w, f, 0.0, AIR))
        self.assertAlmostEqual(abs(z), 1.0, places=10)

    def test_radiation_resistance(self):
        w, f = 1e-3, 1000.0
        z = mm.mouth_impedance(w, f, 0.0, AIR)
        self.assertAlmostEqual(z.real / (0.5 * AIR.omega(f) * AIR.rho0), 1.0, places=4)


class TestJunctions(unittest.TestCase):
    def test_centred_step_against_conformal_map(self):
        for alpha in (0.1, 0.25, 0.5):
            num = mm.junction_end_correction(alpha, 1.0, "centre") / alpha
            self.assertLess(abs(num / symmetric_step(alpha) - 1.0), 1e-3, alpha)

    def test_flush_step_is_half_of_centred_double(self):
        # Mirror at the common wall: a flush step w -> W is half of a centred step 2w -> 2W,
        # so its end correction (on the narrow side, width w) equals that of the centred one.
        a = mm.junction_end_correction(0.25, 1.0, "wall")
        b = mm.junction_end_correction(0.5, 2.0, "centre")
        self.assertLess(abs(a / b - 1.0), 2e-3)

    def test_below_level1_upper_bound(self):
        for alpha in (0.1, 0.25, 0.5, 0.75):
            self.assertLess(mm.junction_end_correction(alpha, 1.0), network.junction_end_correction(alpha, 1.0))

    def test_junctions_fit_slitgap(self):
        j = mm.junctions(L_GAP)
        g = SlitGap(L_GAP.segments, junctions=j)
        self.assertEqual(len(g.junctions), 1)
        self.assertGreater(j[0], 0.0)


class TestV8Reciprocity(unittest.TestCase):
    """V8: exchange source and receiver side of an asymmetric gap; transmission equal within 1e-6."""

    def test_stepped_gap_transfer(self):
        rev = SlitGap(L_GAP.segments[::-1])
        for lossy in (False, True):
            for f in (800.0, 2100.0, 3000.0, 5000.0):
                for s in (0.0, 0.5):
                    a, b = transfer(L_GAP, f, s, lossy), transfer(rev, f, s, lossy)
                    self.assertLess(abs(a - b) / abs(a), 1e-6, (lossy, f, s))

    def test_stepped_gap_at_floor(self):
        g = SlitGap(L_GAP.segments, mount="edge")
        rev = SlitGap(L_GAP.segments[::-1], mount="edge")
        a, b = transfer(g, 2500.0, 0.3, True, "edge"), transfer(rev, 2500.0, 0.3, True, "edge")
        self.assertLess(abs(a - b) / abs(a), 1e-6)

    def test_power_of_one_wave_differs_at_order_kw2(self):
        # Reciprocity links plane-wave amplitudes, not the total power of one wave:
        # the wide mouth also radiates a weak dipole. The difference stays small.
        rev = SlitGap(L_GAP.segments[::-1])
        for f in (800.0, 5000.0):
            a = levels.sigma(L_GAP, f, 0.0, level="mm")
            b = levels.sigma(rev, f, 0.0, level="mm")
            self.assertLess(abs(a / b - 1.0), 5e-3)

    def test_finite_stepped_slit_is_symmetric(self):
        L, f = 1.2, 2500.0
        M = finite.n_modes_for(L, float(AIR.k(f)))
        segs = [(finite.profile(2e-3, L, M), 40e-3), (finite.profile(0.5e-3, L, M), 12e-3)]
        y_fwd = finite.assemble(segs, L, f, AIR, True, M, "mid").transfer()
        y_rev = finite.assemble(segs[::-1], L, f, AIR, True, M, "mid").transfer()
        self.assertLess(np.abs(y_fwd - y_rev.T).max() / np.abs(y_fwd).max(), 1e-6)

    def test_lossless_power_balance(self):
        med = slit2d.medium(3000.0, 0.4, AIR, mm._plane_mode(3000.0, AIR, False))
        sol = slit2d.solve(mm._parts(L_GAP, mm.N_SLIT), med)
        self.assertLess(abs(sol.power_in / sol.power_out - 1.0), 1e-10)


class TestV6FiniteSlit(unittest.TestCase):
    """V6: a slit of length 10 lambda against the infinite slit, within 0.5 dB in third-octave bands."""

    @classmethod
    def setUpClass(cls):
        cls.rows = v6_table("mid", 5)

    def test_criterion(self):
        worst = max(abs(r["diff_dB"]) for r in self.rows)
        self.assertLess(worst, 0.5)

    def test_matches_golden(self):
        ref = golden()["v6_test_mid"]
        for r, g in zip(self.rows, ref):
            self.assertAlmostEqual(r["diff_dB"], g["diff_dB"], places=4)

    def test_infinite_model_equals_cross_mode_solver(self):
        # The plane-mode model of the finite slit, for L -> infinity, against the full level-2 angle integral.
        from gap_acoustics import incidence
        f = 4000.0
        a = mm.infinite_slit_leak_area(2e-3, 40e-3, f)
        b = incidence.leak_area(STRAIGHT, f, level="mm", rtol=1e-4)
        self.assertLess(abs(10 * np.log10(a / b)), 0.02)

    def test_uniform_profile_equals_constant_callable(self):
        a = mm.finite_slit_leak_area(1e-3, 40e-3, 1.0, 2000.0)
        b = mm.finite_slit_leak_area(lambda y: 1e-3, 40e-3, 1.0, 2000.0)
        self.assertLess(abs(a / b - 1.0), 1e-8)


class TestFiniteSlitWithProfile(unittest.TestCase):
    """A wedge-shaped gap (width 0.15 to 0.45 mm) along a long slit, 5 kHz."""

    @staticmethod
    def wedge(L):
        return lambda y: 0.3e-3 * (1.0 + 0.5 * (2.0 * y / L - 1.0))

    def test_segment_matches_eigenvectors_when_they_are_well_conditioned(self):
        from scipy import linalg
        L, f, depth = 0.5, 5000.0, 0.04
        om = float(AIR.omega(f))
        M = finite.n_modes_for(L, float(AIR.k(f)))
        pr = finite.profile(self.wedge(L), L, M)
        Za, Zb = finite.segment_impedance(pr, depth, L, f, AIR, True, M)
        a_fun = lambda w: w / channel.rho_eff(w, f, AIR, "slit", True)  # noqa: E731
        A = finite.gram(pr, L, M, a_fun)
        H = finite.gram(pr, L, M, lambda w: om**2 * w * channel.C_eff(w, f, AIR, "slit", True)) - finite.gram_d(pr, L, M, a_fun)
        mu, V = linalg.eig(H, A)
        self.assertLess(np.linalg.cond(V), 100.0)
        K = slit2d.csqrt(mu)
        D = np.einsum("im,ij,jm->m", V, A, V)
        lam = L * np.where(np.arange(M) == 0, 1.0, 0.5)
        left = lam[:, None] * V
        za = om * (left * (-1j / np.tan(K * depth) / (K * D))) @ left.T
        zb = om * (left * (1j / np.sin(K * depth) / (K * D))) @ left.T
        self.assertLess(np.abs(Za - za).max() / np.abs(za).max(), 1e-10)
        self.assertLess(np.abs(Zb - zb).max() / np.abs(zb).max(), 1e-10)

    def test_converges_in_n_y_up_to_3_m(self):
        for L in (2.0, 3.0):
            k = float(AIR.k(5000.0))
            n0 = finite.n_modes_for(L, k)
            a = mm.finite_slit_leak_area(self.wedge(L), 0.04, L, 5000.0, n_y=n0)
            b = mm.finite_slit_leak_area(self.wedge(L), 0.04, L, 5000.0, n_y=n0 + 40)
            self.assertLess(abs(10 * np.log10(a / b)), 0.005, L)

    def test_long_wedge_tends_to_local_infinite_slit(self):
        # For a long slit the leak per metre tends to the mean of the infinite-slit value over w(y),
        # with an end effect like that of a uniform slit (-0.05 and -0.03 dB at 3 m).
        from gap_acoustics.mm.quad import gauss01
        L, f = 3.0, 5000.0
        x, g = gauss01(12)
        local = sum(gi * mm.infinite_slit_leak_area(self.wedge(1.0)(xi), 0.04, f) for xi, gi in zip(x, g))
        wedge = mm.finite_slit_leak_area(self.wedge(L), 0.04, L, f) / L
        self.assertLess(abs(10 * np.log10(wedge / local)), 0.1)


class TestGrazingIncidence(unittest.TestCase):
    """At s = 1 the level-2 solvers evaluate at s = incidence.S_MAX, as level 1 does."""

    def test_infinite_slit_at_s_1(self):
        from gap_acoustics import incidence
        a = levels.sigma(STRAIGHT, 1000.0, 1.0, level="mm")
        b = levels.sigma(STRAIGHT, 1000.0, incidence.S_MAX, level="mm")
        self.assertTrue(np.isfinite(a))
        self.assertEqual(a, b)
        self.assertLess(abs(10 * np.log10(a / levels.sigma(STRAIGHT, 1000.0, 1.0, level="tl"))), 0.05)

    def test_leak_area_of_a_slit_at_level_2(self):
        from gap_acoustics import incidence
        a = incidence.leak_area(STRAIGHT, 1000.0, level="mm")
        b = incidence.leak_area(STRAIGHT, 1000.0, level="tl")
        self.assertLess(abs(10 * np.log10(a / b)), 0.05)

    def test_row_methods_agree_near_grazing(self):
        # sigma falls as 1 / ln(1 / (1 - s)) near grazing; both methods must follow it.
        g = HoleGap(2e-3, 40e-3, 12e-3)
        for s in (0.999, 1.0 - 1e-7, 1.0):
            a = levels.sigma(g, 3000.0, s, level="mm", method="lattice")
            b = levels.sigma(g, 3000.0, s, level="mm", method="orders")
            self.assertTrue(np.isfinite(a))
            self.assertLess(abs(10 * np.log10(a / b)), 0.002, s)


class TestLevelConsistency(unittest.TestCase):
    def test_lossless_peak_is_lambda_over_pi(self):
        from scipy import optimize
        g = SlitGap.straight(2e-3, 40e-3)
        res = optimize.minimize_scalar(lambda f: -levels.sigma(g, f, 0.0, AIR, False, level="mm") * f / AIR.c0,
                                       bounds=(3600, 4100), method="bounded", options={"xatol": 1e-3})
        self.assertLess(abs(-res.fun * np.pi - 1.0), 5e-3)

    def test_level2_close_to_level1(self):
        for g in (STRAIGHT, SlitGap.straight(1e-3, 40e-3, mount="edge")):
            for f in (500.0, 2000.0, 3700.0, 6000.0):
                a = levels.sigma(g, f, 0.3, level="mm")
                b = levels.sigma(g, f, 0.3, level="tl")
                self.assertLess(abs(10 * np.log10(a / b)), 0.05, (g.mount, f))

    def test_hole_close_to_level1(self):
        g = HoleGap(5e-3, 40e-3)
        for f in (300.0, 1000.0, 3300.0):
            a = levels.sigma(g, f, 0.3, level="mm")
            b = levels.sigma(g, f, 0.3, level="tl")
            self.assertLess(abs(10 * np.log10(a / b)), 0.05, f)

    def test_branches_are_refused(self):
        from gap_acoustics import Branch
        g = SlitGap((Segment(2e-3, 40e-3),), branches=(Branch(0.2e-3, 20e-3),))
        with self.assertRaises(NotImplementedError):
            levels.sigma(g, 1000.0, level="mm")


class TestHoles(unittest.TestCase):
    def test_flanged_end_correction(self):
        # 0.8216 a for a tube in an infinite flange (Norris and Sheng 1989)
        self.assertLess(abs(mm.hole_end_correction(1.0) / 0.8216 - 1.0), 2e-4)

    def test_row_methods_agree(self):
        for ka, kya, pa in ((0.1, 0.03, 5.0), (0.3, 0.15, 6.0), (1.0, 0.2, 10.0)):
            A = holes.row_orders(ka, kya, pa, 6)
            B = holes.row_lattice(ka, kya, pa, 6)
            self.assertLess(np.abs(A - B).max() / np.abs(A).max(), 1e-4, pa)

    def test_dense_row_radiates_as_a_slit(self):
        # Below the first grating lobe the row radiates as a line: resistance per metre omega rho0 / 2.
        a, f = 2e-3, 1000.0
        pitch = 0.2 * AIR.c0 / f
        z = mm.row_impedance(a, pitch, f, 0.0, AIR)
        self.assertAlmostEqual(z.real * pitch / (0.5 * AIR.omega(f) * AIR.rho0), 1.0, places=3)

    def test_sparse_row_tends_to_one_hole(self):
        a, f = 2e-3, 1000.0
        far = mm.row_impedance(a, 2000 * a, f, 0.3, AIR)
        one = mm.row_impedance(a, None, f, 0.3, AIR)
        self.assertLess(abs(far.imag / one.imag - 1.0), 2e-3)


class TestGolden(unittest.TestCase):
    def test_sigma_values(self):
        ref = golden()["sigma"]
        for name, val in sigma_samples().items():
            self.assertLess(abs(val / ref[name] - 1.0), 1e-7, name)

    def test_end_correction_table(self):
        for row, ref in zip(end_correction_table(), golden()["end_correction"]):
            self.assertAlmostEqual(row["level2"], ref["level2"], places=9)


if __name__ == "__main__":
    if "--regen" in sys.argv:
        out = regenerate()
        print(json.dumps({k: out[k] for k in ("end_correction", "hole_end_correction_over_a", "seconds_per_frequency")}, indent=1))
    else:
        unittest.main()
