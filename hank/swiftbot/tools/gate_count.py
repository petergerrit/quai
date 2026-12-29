"""Exact minimal number of extension gates needed to approximate a qubit unitary.

Base-group gates are free. A word with n extension gates is, up to a base-group
element on the right, a product of n conjugates c g^{+-1} c^dag, so U is within
eps of an n-gate word exactly when A^dag U is within eps of B c for some A with
n-b gates, B with b gates and c in C (any fixed split b). Storing every B c in a k-d
tree and trying every A is exhaustive: the first n with a hit is the true
minimum, not an upper bound.

SU(2) is treated as unit quaternions. The chordal distance, minimised over sign,
equals sqrt(2 - |tr(U^dag W)|) and the operator-norm distance up to phase.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from swiftbot.tools.generators import _su, generators, projective_closure


def quat(U: np.ndarray) -> np.ndarray:
    U = _su(np.asarray(U, complex))
    return np.array([U[0, 0].real, U[0, 0].imag, U[0, 1].real, U[0, 1].imag])


def _mul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Quaternion product matching the 2x2 matrix product, broadcasting."""
    a, b = p[..., 0] + 1j * p[..., 1], p[..., 2] + 1j * p[..., 3]
    c, d = q[..., 0] + 1j * q[..., 1], q[..., 2] + 1j * q[..., 3]
    x, y = a * c - b * d.conj(), a * d + b * c.conj()
    return np.stack([x.real, x.imag, y.real, y.imag], -1)


def _inv(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1, -1, -1])


class GateSet:
    """Words over a qubit base group and one extension gate.

    powers=False: each use of g or g^-1 costs one.
    powers=True:  each use of any power of g costs one (g of finite order),
                  as when every power has its own resource state.
    """

    def __init__(self, base: str, g: np.ndarray, powers: bool = False, max_order: int = 200):
        self.C = np.array([quat(c) for c in projective_closure(generators(base))])
        self._M = np.random.default_rng(1).normal(size=(3, 4, 4))
        q = quat(g)
        steps = [q, _inv(q)]
        if powers:
            steps, p = [], q
            while abs(abs(p[0]) - 1) > 1e-9:
                steps.append(p)
                p = _mul(p, q)
                if len(steps) > max_order:
                    raise ValueError("powers=True needs a gate of finite order")
        S = np.concatenate([_mul(_mul(self.C, s), _inv(self.C)) for s in steps])
        one = np.array([[1.0, 0, 0, 0]])
        self._seen = np.sort(self._key(one))
        self.S = self._new(S)
        self.levels = [one]
        self._trees: dict[int, cKDTree] = {}

    def _key(self, q: np.ndarray) -> np.ndarray:
        """Hash of the coset {+-q c}: a smooth function summed over C."""
        f = np.zeros((len(q), 3))
        for c in self.C:
            x = _mul(q, c)
            f += np.cos(np.einsum("ni,kij,nj->nk", x, self._M, x))
        r = np.round(f * 1e8).astype(np.int64)
        return r[:, 0] * 1_000_003 + r[:, 1] * 998_244_353 + r[:, 2] * 7_919

    def _new(self, q: np.ndarray) -> np.ndarray:
        """Drop repeated cosets. A missed repeat costs time, not correctness."""
        _, i = np.unique(self._key(q), return_index=True)
        return q[np.sort(i)]

    def level(self, n: int) -> np.ndarray:
        """One representative per coset needing exactly n gates."""
        while len(self.levels) <= n:
            if len(self.levels) == 1:
                q = self.S
            else:
                last = self.levels[-1]
                q = self._new(np.concatenate([_mul(s, last) for s in self.S]))
            k = self._key(q)
            keep = ~np.isin(k, self._seen)
            self._seen = np.concatenate([self._seen, k[keep]])
            self.levels.append(q[keep])
        return self.levels[n]

    def fits(self, n: int, cap: int) -> bool:
        """len(level(n)) <= cap, judged from the growth rate when the level is
        not built yet, so that an oversized level is never constructed."""
        while len(self.levels) <= n:
            L = [len(x) for x in self.levels]
            if len(L) > 2 and L[-1] * L[-1] / L[-2] > 1.1 * cap:
                return False
            self.level(len(L))
        return len(self.levels[n]) <= cap

    def tree(self, n: int) -> cKDTree:
        if n not in self._trees:
            B = self.level(n)
            self._trees[n] = cKDTree(np.concatenate([_mul(B, c) for c in self.C]))
        return self._trees[n]


def min_gate_counts(gs: GateSet, targets: Sequence[np.ndarray], eps: Sequence[float],
                    n_max: int, workers: int = 1, max_level: int = 5_000_000,
                    max_tree: int = 5_000_000,
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(counts[target, eps], best[target, n]). A count of -1 means that no word
    with at most n gates works, n being the last column of `best`."""
    U = np.array([quat(t) for t in targets])
    eps = np.asarray(eps, float)
    counts = np.full((len(U), len(eps)), -1)
    best, cur = [], np.full(len(U), 2.0)
    for n in range(n_max + 1):
        open_ = np.nonzero((counts < 0).any(1))[0]
        if not len(open_):
            break
        b = n - n // 2
        while not gs.fits(b, max_tree):
            b -= 1
        if not gs.fits(n - b, max_level):
            break
        A, tree = _inv(gs.level(n - b)), gs.tree(b)
        for i in open_:
            q = _mul(A, U[i])
            # bound just above the current best: only improvements matter
            d = tree.query(np.concatenate([q, -q]), distance_upper_bound=cur[i] + 1e-12,
                           workers=workers)[0].min()
            cur[i] = min(cur[i], d)
            counts[i, (counts[i] < 0) & (cur[i] <= eps + 1e-10)] = n
        best.append(cur.copy())
    return counts, np.array(best).T
