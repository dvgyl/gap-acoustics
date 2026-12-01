"""Properties of dry air at a given temperature and pressure.

The ideal-gas law gives the density and the speed of sound. Sutherland's law
gives the viscosity. The Prandtl number and the ratio of specific heats are
held constant: from 0 to 40 degC they change by less than 0.5 %.
At 20 degC: c0 = 343.2 m/s, rho0 = 1.204 kg/m3, nu = 1.506e-5 m2/s.

Air(thermal=False) is a model switch for comparisons: it removes the thermal
boundary layer (the heat exchange with the walls) and keeps the viscous one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_AIR = 287.05          # specific gas constant of dry air, J/(kg K)
GAMMA = 1.400           # ratio of specific heats
PRANDTL = 0.707         # Prandtl number
SUTHERLAND_MU_REF = 1.458e-6   # Sutherland constant, kg/(m s K^0.5)
SUTHERLAND_T = 110.4           # Sutherland temperature, K


@dataclass(frozen=True)
class Air:
    """Air at temperature `T_celsius` (degC) and pressure `p_atm` (Pa).

    thermal: True for real air. False removes the thermal boundary layer and
    keeps the viscous one ("viscous only"). The switch acts through `gamma`,
    which every solver level reads in its thermal term. The speed of sound
    does not change.
    """

    T_celsius: float = 20.0
    p_atm: float = 101325.0
    thermal: bool = True

    @property
    def T_kelvin(self) -> float:
        return self.T_celsius + 273.15

    @property
    def gamma(self) -> float:
        """Ratio of specific heats in the thermal term: 1.4, or 1 when thermal is False."""
        return GAMMA if self.thermal else 1.0

    @property
    def Pr(self) -> float:
        return PRANDTL

    @property
    def c0(self) -> float:
        """Speed of sound, m/s."""
        return float(np.sqrt(GAMMA * R_AIR * self.T_kelvin))

    @property
    def rho0(self) -> float:
        """Density, kg/m3."""
        return self.p_atm / (R_AIR * self.T_kelvin)

    @property
    def mu(self) -> float:
        """Dynamic viscosity, Pa s."""
        T = self.T_kelvin
        return SUTHERLAND_MU_REF * T**1.5 / (T + SUTHERLAND_T)

    @property
    def nu(self) -> float:
        """Kinematic viscosity, m2/s."""
        return self.mu / self.rho0

    @property
    def Z0(self) -> float:
        """Characteristic impedance rho0 c0, Pa s/m."""
        return self.rho0 * self.c0

    def omega(self, f):
        return 2.0 * np.pi * np.asarray(f, dtype=float)

    def k(self, f):
        """Wavenumber omega / c0, 1/m."""
        return self.omega(f) / self.c0

    def wavelength(self, f):
        return self.c0 / np.asarray(f, dtype=float)

    def delta_v(self, f):
        """Viscous boundary-layer thickness sqrt(2 nu / omega), m."""
        return np.sqrt(2.0 * self.nu / self.omega(f))

    def delta_t(self, f):
        """Thermal boundary-layer thickness delta_v / sqrt(Pr), m."""
        return self.delta_v(f) / np.sqrt(PRANDTL)

    def delta_eff(self, f):
        """delta_v + (gamma - 1) delta_t, about 1.47 delta_v (delta_v when thermal is False), m."""
        return self.delta_v(f) + (self.gamma - 1.0) * self.delta_t(f)

    def as_dict(self) -> dict:
        """All properties, for the header of a result file."""
        return {
            "T_celsius": self.T_celsius,
            "p_atm": self.p_atm,
            "c0": self.c0,
            "rho0": self.rho0,
            "mu": self.mu,
            "nu": self.nu,
            "Pr": self.Pr,
            "gamma": self.gamma,
            "thermal": self.thermal,
        }
