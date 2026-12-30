"""How many operations, modulo the free group C, need exactly n extension gates.

A circuit c0 g c1 g ... is counted up to a final element of C, so level n is the set
of cosets U C whose shortest circuit has n gates. The growth per level fixes the
best possible gate count, dim SU(d) * log(1/eps) / log(growth), whatever delta says.

A coset is recognised by a symmetric function of the rays {U x : x in C-orbit}; the
orbit is accepted only if it separates all cosets of C g C.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from swiftbot.tools.generators import _keys, projective_closure

TOL = 1e-9


def _su_all(A):
    return A / np.linalg.det(A)[:, None, None] ** (1 / A.shape[1])


def _orbit(G, x):
    y = G @ x
    i = np.abs(y).round(6).argmax(1)
    y = y * np.exp(-1j * np.angle(y[np.arange(len(y)), i]))[:, None]
    P = np.einsum("ni,nj->nij", y, y.conj()).reshape(len(y), -1)
    P = np.round(np.concatenate([P.real, P.imag], 1), 5) + 0.0
    return y[np.unique(P, axis=0, return_index=True)[1]]


def _distinct(K):
    """Indices of distinct rows, up to rounding."""
    i = np.unique(np.floor(K / 1e-7 + 0.37), axis=0, return_index=True)[1]
    pairs = cKDTree(K[i]).query_pairs(TOL, output_type="ndarray")
    keep = np.ones(len(i), bool)
    keep[pairs[:, 1]] = False
    return i[keep]


def first_step(G, g) -> int:
    """|C| / |C n g C g^-1|: cosets reached with one gate."""
    members = set(_keys(_su_all(G)))
    return len(G) // sum(k in members for k in _keys(_su_all(g.conj().T @ G @ g)))


class CosetGrowth:
    def __init__(self, gens, g, seed: int = 5):
        self.G, g = projective_closure(gens), np.asarray(g, complex)
        d, rng = len(g), np.random.default_rng(seed)
        self.m = first_step(self.G, g)
        q = rng.normal(size=(6, d)) + 1j * rng.normal(size=(6, d))
        self.q = q / np.linalg.norm(q, axis=1)[:, None]
        rays = []
        for c in self.G[rng.permutation(len(self.G))[:40]]:
            w, v = np.linalg.eig(c)
            if np.abs(np.subtract.outer(w, w) + 9 * np.eye(d)).min() > 1e-6:
                rays += list(v.T)
        for self.rays in sorted((_orbit(self.G, x) for x in rays[:48]), key=len):
            i = _distinct(self.key(self.G @ g))
            if len(i) == self.m and np.ptp(self.key(self.G[:50]), axis=0).max() < TOL:
                break
        else:
            raise RuntimeError("no orbit separates the cosets")
        self.step = (self.G @ g)[i]
        back = self.G @ g.conj().T
        self.back = back[_distinct(self.key(back))]
        one = np.eye(d, dtype=complex)[None]
        self.levels, self.keys = [one, self.step], [self.key(one), self.key(self.step)]

    def key(self, U):
        out = []
        for i in range(0, len(U), 4000):
            a = np.abs(np.einsum("qi,nij,oj->nqo", self.q.conj(), U[i:i + 4000], self.rays)) ** 2
            out.append(np.concatenate([(a**7).sum(2), (a**10).sum(2)], 1))
        return np.concatenate(out)

    @property
    def counts(self):
        return [len(x) for x in self.levels]

    def extend(self):
        """Add the next level exactly. An empty level means the group is finite."""
        if not self.counts[-1]:
            return
        d = self.step.shape[1]
        U = np.einsum("nij,mjk->nmik", self.levels[-1], self.step).reshape(-1, d, d)
        K = self.key(U)
        i = _distinct(K)
        i = i[cKDTree(np.concatenate(self.keys)).query(K[i])[0] > TOL]
        if not len(i):
            i = np.empty(0, int)
        self.levels.append(U[i])
        self.keys.append(K[i])

    @classmethod
    def of_set(cls, gens, gs, seed: int = 5) -> "CosetGrowth":
        """Growth when each circuit step may use any gate of the list `gs`."""
        parts = [cls(gens, g, seed) for g in gs]
        c = max(parts, key=lambda p: len(p.rays))
        step = np.concatenate([p.step for p in parts])
        i = _distinct(c.key(step))
        back = np.concatenate([p.back for p in parts])
        c.step, c.back = step[i], back[_distinct(c.key(back))]
        c.m, c.levels[1], c.keys[1] = len(i), c.step, c.key(c.step)
        return c

    def next_growth(self, samples: int = 400, seed: int = 9) -> tuple[float, float]:
        """Sampled growth to the next level: each product counts 1/(its parents)."""
        r, last = np.random.default_rng(seed), self.levels[-1]
        U = last[r.integers(len(last), size=samples)] @ self.step[r.integers(self.m, size=samples)]
        new = cKDTree(np.concatenate(self.keys)).query(self.key(U))[0] > TOL
        parents, w = cKDTree(self.keys[-1]), np.zeros(samples)
        for i in np.flatnonzero(new):
            w[i] = 1 / max(1, (parents.query(self.key(U[i] @ self.back))[0] < TOL).sum())
        return self.m * w.mean(), self.m * w.std() / samples**0.5
