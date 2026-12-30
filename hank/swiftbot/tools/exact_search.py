"""Closest n-gate circuit to a target, exhaustively, in any dimension.

An n-gate circuit is A B c with A, B representatives of the a- and b-gate cosets
(a + b = n) and c in the free group C. For each target all products are compared
through |tr(U^dag A B c)|, so the smallest distance at n gates is exact.

Distance: sqrt(2 - 2|tr(U^dag W)| / d), which at d = 2 is the one in gate_count.py.
"""
from __future__ import annotations

import numpy as np

from swiftbot.tools.coset_growth import CosetGrowth


def split(counts: list[int], n: int) -> tuple[int, int]:
    """(a, b) with a + b = n among the stored levels: smallest total storage,
    and a >= b because only the right factors are expanded over C."""
    top = len(counts) - 1
    ok = [(a, n - a) for a in range(n + 1) if a <= top and n - a <= top]
    return min(ok, key=lambda s: (counts[s[0]] + counts[s[1]], s[1]))


class ExactSearch:
    def __init__(self, growth: CosetGrowth):
        self.levels = [x.astype(complex) for x in growth.levels]
        self.G, self.counts, self._right = growth.G, growth.counts, {}

    def pairs(self, n: int) -> float:
        a, b = split(self.counts, n)
        return float(self.counts[a]) * self.counts[b] * len(self.G)

    def right(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Real and imaginary parts of every B c, as rows."""
        if b not in self._right:
            d = self.G.shape[1]
            W = np.einsum("nij,mjk->nmik", self.levels[b], self.G).reshape(-1, d * d)
            self._right[b] = np.hstack([W.real, -W.imag]).astype(np.float32), \
                np.hstack([W.imag, W.real]).astype(np.float32)
        return self._right[b]

    def best(self, U: np.ndarray, n: int, part: tuple[int, int] = (0, 1),
             rows: int = 256, cols: int = 2048) -> float:
        """Smallest distance with exactly n gates; `part` = (i, k) covers one of
        k equal shares of the left factors."""
        a, b = split(self.counts, n)
        d = len(U)
        # tr(U^dag A W) = sum_ij (A^dag U)*_ij W_ij
        X = np.einsum("nji,jk->nik", self.levels[a][part[0]::part[1]].conj(), U)
        X = X.conj().reshape(-1, d * d)
        X = np.hstack([X.real, X.imag]).astype(np.float32)
        P, Q = self.right(b)
        top = 0.0
        for i in range(0, len(X), rows):
            x = X[i:i + rows]
            for j in range(0, len(P), cols):
                u, v = x @ P[j:j + cols].T, x @ Q[j:j + cols].T
                u *= u
                v *= v
                u += v
                top = max(top, float(u.max()))
        return float(np.sqrt(max(0.0, 2 - 2 * np.sqrt(top) / d)))
