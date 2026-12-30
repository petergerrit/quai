"""Lower limit on delta that no base group and no orientation can beat.

A(g) = avg_c pi(c g c^dag) has the same trace as pi(g), and an operator norm is at
least |trace| / dimension. So for every finite group C and unitary V,

    delta(C, V g V^dag; t) >= max over irreps to order t of |chi(g)| / dim .

The adjoint alone gives (|tr g|^2 - 1) / (d^2 - 1).
"""
from __future__ import annotations

import numpy as np

from swiftbot.tools.qco_reduced import design_weights, weight_dim


def character(eigs: np.ndarray, weight) -> complex:
    """chi_weight at a gate with these eigenvalues (determinant 1), Dynkin labels,
    by the Jacobi-Trudi determinant; no trouble with repeated eigenvalues."""
    lam = np.cumsum(np.asarray(weight)[::-1])[::-1]
    n = int(lam[0]) + len(lam)
    h = np.zeros(n + 1, complex)
    h[0] = 1
    for x in eigs:
        for k in range(1, n + 1):
            h[k] += x * h[k - 1]
    m = [[h[l - i + j] if l - i + j >= 0 else 0 for j in range(len(lam))] for i, l in enumerate(lam)]
    return np.linalg.det(np.array(m, complex))


def trace_bound(g: np.ndarray, t: int) -> tuple[float, tuple[int, ...]]:
    """The limit at design order t and the irrep that sets it."""
    d = len(g)
    ev = np.linalg.eigvals(g)
    ev = ev / np.prod(ev) ** (1 / d)
    return max((abs(character(ev, w)) / weight_dim(w), tuple(w)) for w in design_weights(d, t))
