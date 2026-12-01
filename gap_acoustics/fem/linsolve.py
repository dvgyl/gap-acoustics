"""Sparse LU factorization for the finite element solvers.

SuperLU with the minimum-degree ordering of A^T + A and diagonal pivots
(symmetric mode). Partial pivoting is not used: in the level-4 matrices the
pressure diagonal is smaller than its couplings by a factor k h, so partial
pivoting would leave the fill-reducing order and the fill would grow by
orders of magnitude. Iterative refinement against the original matrix
repairs the accuracy, and the final residual is checked.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

__all__ = ["Factor", "MAX_RESIDUAL"]

MAX_RESIDUAL = 1e-9


class Factor:
    """LU factors of a square sparse matrix."""

    def __init__(self, A):
        self.A = A.tocsc()
        self.lu = spla.splu(self.A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=1e-3,
                            options=dict(SymmetricMode=True))
        self.residual = np.nan

    def solve(self, b, steps: int = 2) -> np.ndarray:
        b = np.asarray(b, dtype=complex)
        x = self.lu.solve(b)
        for _ in range(steps):
            x = x + self.lu.solve(b - self.A @ x)
        nb = np.linalg.norm(b)
        self.residual = float(np.linalg.norm(b - self.A @ x) / nb) if nb > 0 else 0.0
        if not self.residual < MAX_RESIDUAL:
            raise RuntimeError(f"sparse solve: relative residual {self.residual:.1e}")
        return x
