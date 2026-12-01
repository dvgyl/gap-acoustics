"""Vectorized assembly of complex forms with coefficients given at quadrature points.

A form is a list of terms (coef, test_kind, trial_kind). A kind is "v" (the
value of the basis function), "x" or "z" (a component of its gradient).
coef is an array of shape (elements, quadrature points). The assembled matrix
is sum over terms of  Int coef * test_kind(phi_i) * trial_kind(phi_j).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from skfem import Basis

__all__ = ["ElementData", "element_data", "bilinear", "linear", "interpolate", "interpolate_grad"]


@dataclass
class ElementData:
    """Basis values on the elements of one group, with their global dofs."""

    V: np.ndarray      # (nloc, nel, nq) values
    Gx: np.ndarray     # (nloc, nel, nq) d/dx
    Gz: np.ndarray     # (nloc, nel, nq) d/dz
    dx: np.ndarray     # (nel, nq) quadrature weights times Jacobian
    dofs: np.ndarray   # (nloc, nel) global dof numbers
    x: np.ndarray      # (nel, nq) coordinates of the quadrature points
    z: np.ndarray
    N: int             # number of global dofs
    tind: np.ndarray   # element numbers

    def kind(self, k: str) -> np.ndarray:
        return {"v": self.V, "x": self.Gx, "z": self.Gz}[k]


def element_data(basis: Basis) -> ElementData:
    nloc = basis.Nbfun
    V = np.array([np.asarray(basis.basis[i][0]) for i in range(nloc)])
    G = np.array([basis.basis[i][0].grad for i in range(nloc)])
    X = np.asarray(basis.global_coordinates())
    return ElementData(V, G[:, 0], G[:, 1], np.asarray(basis.dx), basis.element_dofs,
                       X[0], X[1], basis.N, np.asarray(basis.tind))


def bilinear(test: ElementData, trial: ElementData, terms) -> sp.csr_matrix:
    """Assemble sum over terms of Int coef * test_kind * trial_kind."""
    nt, nr = test.V.shape[0], trial.V.shape[0]
    nel = test.dx.shape[0]
    data = np.zeros((nt, nr, nel), dtype=complex)
    for coef, kt, kr in terms:
        w = np.broadcast_to(coef, test.dx.shape) * test.dx
        A, B = test.kind(kt), trial.kind(kr)
        data += np.einsum("ieq,jeq,eq->ije", A, B, w, optimize=True)
    rows = np.broadcast_to(test.dofs[:, None, :], data.shape)
    cols = np.broadcast_to(trial.dofs[None, :, :], data.shape)
    return sp.coo_matrix((data.ravel(), (rows.ravel(), cols.ravel())), shape=(test.N, trial.N)).tocsr()


def linear(test: ElementData, terms) -> np.ndarray:
    """Assemble sum over terms of Int coef * test_kind (terms are (coef, kind))."""
    out = np.zeros(test.N, dtype=complex)
    for coef, kt in terms:
        w = np.broadcast_to(coef, test.dx.shape) * test.dx
        vals = np.einsum("ieq,eq->ie", test.kind(kt), w)
        np.add.at(out, test.dofs.ravel(), vals.ravel())
    return out


def interpolate(ed: ElementData, u: np.ndarray) -> np.ndarray:
    """Values of the dof vector u at the quadrature points, shape (nel, nq)."""
    return np.einsum("ie,ieq->eq", u[ed.dofs], ed.V)


def interpolate_grad(ed: ElementData, u: np.ndarray):
    """Gradient components of u at the quadrature points."""
    ue = u[ed.dofs]
    return np.einsum("ie,ieq->eq", ue, ed.Gx), np.einsum("ie,ieq->eq", ue, ed.Gz)
