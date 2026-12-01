import unittest

import numpy as np

from gap_acoustics import Air, HoleGap
from gap_acoustics.fem import axi
from gap_acoustics.modematch import sigma_mm
from studies.budget_general import piston_impedance


AIR = Air()
WINDOW = axi.Window(.025, (axi.Cell(0., .015, .002, .002, .020, .016),))


class AxisymmetricFields(unittest.TestCase):
    def test_uniform_disc(self):
        for f in (600., 2500.):
            z = axi.piston(.015, f)
            ref = piston_impedance(.015, f, AIR)
            self.assertLess(abs(z.real/ref.real-1), .01)
            self.assertLess(abs(z.imag/ref.imag-1), .01)

    def test_matched_tube(self):
        sol, y = axi.solve(WINDOW, 1200., setting="duct", loaded=False)
        area = np.pi*WINDOW.radius**2
        ref = area*np.exp(-1j*AIR.k(1200.)*WINDOW.depth)/(2*AIR.Z0)
        self.assertLess(abs(y/ref-1), .01)
        self.assertLess(abs(sol.sigma/area-1), .01)
        self.assertLess(abs(sol.balance), 1e-8)

    def test_open_hole_against_mode_matching(self):
        f = 900.
        sol, _ = axi.solve(WINDOW, f, loaded=False)
        ref = sigma_mm(HoleGap(WINDOW.radius, WINDOW.depth), f, air=AIR, lossy=False, n_modes=12)
        self.assertLess(abs(sol.sigma/ref-1), .01)

    def test_dissipation(self):
        opts = axi.Options(box=.04, pml=.045, refine=.46)
        sol, y = axi.solve(WINDOW, 1200., setting="duct", lossy=True, opts=opts)
        self.assertGreater(sol.W_gap, 0.)
        self.assertGreater(sol.W_t, 0.)
        self.assertTrue(np.isfinite(y))
        self.assertLess(abs(sol.balance), 1e-8)

    def test_potential_flow(self):
        # Rayleigh's variational bounds for a cylindrical aperture.
        a, d = WINDOW.radius, WINDOW.depth
        K = axi.conductivity(WINDOW)
        self.assertLess(np.pi*a*a/(d + 16*a/(3*np.pi)), K)
        self.assertLess(K, np.pi*a*a/(d + np.pi*a/2))

    def test_disjoint_cells(self):
        with self.assertRaises(ValueError):
            axi.Window(WINDOW.depth, WINDOW.cells*2)

    def test_field_integral(self):
        result = axi.static_fields(WINDOW, (.0002,), refine=.45)
        slope = result["phase"][0]["phase_delay_s"]
        self.assertLess(abs(slope/result["tau_s"]-1), 1e-5)
        self.assertLess(result["flux_residual"], 1e-9)

    def test_annular_exterior(self):
        f = np.array([300., 3000., 9000.])
        z = axi.annular_radiation(f, [(0., .015)], "wall")[:, 0, 0]
        ref = piston_impedance(.015, f, AIR)
        np.testing.assert_allclose(z, ref, rtol=1e-6)

    def test_mutual_impedance(self):
        from gap_acoustics.mm import holes
        from studies.finite_window_collapse import mutual_disc
        sep = 3.
        for ka in (.3, 2.):
            directivity = holes.g(np.asarray(ka), 1)[0]*2
            far = .5j*ka*np.exp(-1j*ka*sep)*directivity**2/sep
            ref = far + 2*ka*holes.mutual_remainder(ka, sep, 1)[0, 0]
            self.assertLess(abs(mutual_disc(np.array([ka]), sep)[0]/ref-1), 2e-6)

    def test_physical_chamber_changes_conductivity(self):
        self.assertGreater(axi.conductivity(WINDOW, loaded=True),
                           axi.conductivity(WINDOW, loaded=False)*1.001)
