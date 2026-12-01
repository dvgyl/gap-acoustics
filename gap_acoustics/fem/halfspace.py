"""Exact operator of a rigid half-plane for a mouth line (two-dimensional).

On a flat rigid face with an opening, the pressure on the opening is

    p(t) = p_b(t) + (i/2) Int H0^(2)(k_perp |t - t'|) lambda(t') dt'

where p_b is the blocked pressure and lambda = Psi_v dp/dn is the flux that
leaves the gap (n points out of the gap). A rigid mirror plane normal to the
face at t = t_m (a floor, or the corner of a quarter-space) adds the term with
|t + t' - 2 t_m|. This is the Rayleigh integral with the Neumann Green
function of the half-plane, for fields exp(+i omega t).

lambda is piecewise constant on the mouth facets. The logarithmic part of the
kernel is integrated in closed form, the smooth rest by Gauss quadrature.
"""
from __future__ import annotations

import numpy as np
from scipy.special import hankel2

from .mesh import Exterior, FemMesh

__all__ = ["MouthOperator", "strip_impedance", "pair_integrals"]

_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
EULER_GAMMA = 0.5772156649015329


def _F2(u):
    """Second antiderivative of ln|u| (zero at u = 0)."""
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    m = u != 0
    out[m] = 0.5 * u[m] ** 2 * np.log(np.abs(u[m])) - 0.75 * u[m] ** 2
    return out


def _log_pair(a, b, c, d):
    """Int_a^b Int_c^d ln|t - t'| dt' dt (arrays broadcast)."""
    return _F2(b - c) - _F2(b - d) - _F2(a - c) + _F2(a - d)


def _smooth(k, r):
    """H0^(2)(k r) + (2i/pi) ln r, continuous at r = 0."""
    r = np.asarray(r, dtype=float)
    out = np.empty(r.shape, dtype=complex)
    small = r < 1e-14
    rr = r[~small]
    out[~small] = hankel2(0, k * rr) + (2j / np.pi) * np.log(rr)
    out[small] = 1.0 - (2j / np.pi) * (np.log(k / 2.0) + EULER_GAMMA)
    return out


def pair_integrals(k, lo, hi, lo2=None, hi2=None):
    """Matrix Int_{I_i} Int_{J_j} H0^(2)(k |t - t'|) dt' dt for intervals I = [lo, hi], J = [lo2, hi2]."""
    if lo2 is None:
        lo2, hi2 = lo, hi
    a, b = lo[:, None], hi[:, None]
    c, d = lo2[None, :], hi2[None, :]
    log_part = _log_pair(a, b, c, d)
    # Gauss points on each interval
    ti = 0.5 * (lo + hi)[:, None] + 0.5 * (hi - lo)[:, None] * _GL_X[None, :]
    tj = 0.5 * (lo2 + hi2)[:, None] + 0.5 * (hi2 - lo2)[:, None] * _GL_X[None, :]
    wi = 0.5 * (hi - lo)[:, None] * _GL_W[None, :]
    wj = 0.5 * (hi2 - lo2)[:, None] * _GL_W[None, :]
    r = np.abs(ti[:, None, :, None] - tj[None, :, None, :])
    sm = _smooth(k, r)
    smooth_part = np.einsum("ip,jq,ijpq->ij", wi, wj, sm)
    return -(2j / np.pi) * log_part + smooth_part


def strip_impedance(k, width, rho0, omega, n=1):
    """Exact radiation impedance of a uniform piston strip in a rigid wall.

    Mean pressure divided by volume velocity per unit length:
    Z = (omega rho0 / (2 w^2)) Int Int H0^(2)(k |x - x'|) dx dx'.
    """
    lo = np.array([-0.5 * width])
    hi = np.array([0.5 * width])
    I = pair_integrals(k, lo, hi)[0, 0]
    return omega * rho0 / (2.0 * width**2) * I


class MouthOperator:
    """Discrete half-plane operator for the mouth facets of one side.

    B  (nf x ndofs): B[k, j] = integral over facet k of the P2 basis function j.
    G  (nf x nf):    G[k, l] = (i/2) Int_k Int_l kernel.
    dofs:            the P2 dofs on the mouth.
    """

    def __init__(self, fm: FemMesh, basis, facets: np.ndarray, ext: Exterior, k_perp: float):
        mesh = fm.mesh
        along = 0 if ext.axis == "z" else 1
        v = mesh.facets[:, facets]
        t0, t1 = mesh.p[along, v[0]], mesh.p[along, v[1]]
        lo, hi = np.minimum(t0, t1), np.maximum(t0, t1)
        order = np.argsort(lo)
        facets, v, lo, hi = facets[order], v[:, order], lo[order], hi[order]
        self.nf = facets.size
        self.lo, self.hi = lo, hi
        nd = basis.nodal_dofs[0]
        fd = basis.facet_dofs[0]
        local = np.vstack([nd[v[0]], nd[v[1]], fd[facets]])
        self.dofs = np.unique(local)
        col = {d: i for i, d in enumerate(self.dofs)}
        h = hi - lo
        B = np.zeros((self.nf, self.dofs.size))
        for kf in range(self.nf):
            B[kf, col[local[0, kf]]] += h[kf] / 6.0
            B[kf, col[local[1, kf]]] += h[kf] / 6.0
            B[kf, col[local[2, kf]]] += 2.0 * h[kf] / 3.0
        self.B = B
        G = pair_integrals(k_perp, lo, hi)
        if ext.mirror is not None:
            tm = ext.mirror
            G = G + pair_integrals(k_perp, lo, hi, 2 * tm - hi, 2 * tm - lo)
        self.G = 0.5j * G
        self.ext = ext
        self.along = along

    def blocked_load(self, pb) -> np.ndarray:
        """c[k] = integral over facet k of the blocked pressure (a function of z)."""
        if self.ext.axis != "z":
            raise NotImplementedError
        return pb(np.full(self.nf, self.ext.face)) * (self.hi - self.lo)
