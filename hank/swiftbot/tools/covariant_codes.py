"""Which block lengths can carry a code with a transversal finite group G of SU(d).

Logical and physical qudits carry the defining irrep lam of G or its conjugate:
g acts as g^{(x)a} (x) conj(g)^{(x)b} and implements g on the code. Encoders form
the multiplicity space Hom_G(lam, lam^a (x) lam*^b). If it is no larger than for the
whole of SU(d), every encoder is SU(d)-covariant and by Eastin-Knill the code cannot
detect every single-site error, so a larger multiplicity is necessary for distance 2.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from swiftbot.tools.generators import generators, projective_closure


def _closure(gens, cap: int = 60000) -> np.ndarray:
    """All elements of a matrix group, phases kept."""
    key = lambda A: [x.tobytes() for x in
                     (np.round(np.stack([A.real, A.imag], -1) * 1e5).astype(np.int64) + 0).reshape(len(A), -1)]
    F = np.eye(gens[0].shape[0], dtype=complex)[None]
    seen, parts = set(key(F)), [F]
    while len(F):
        new = []
        for g in gens:
            C = F @ g
            keep = [i for i, k in enumerate(key(C)) if not (k in seen or seen.add(k))]
            new.append(C[keep])
        if len(seen) > cap:
            raise ValueError(f"group exceeds {cap} elements")
        F = np.concatenate(new)
        parts.append(F)
    return np.concatenate(parts)


@lru_cache(maxsize=None)
def lift(group: str) -> np.ndarray:
    """The group as matrices with consistent phases, needed because lam^a lam*^b
    depends on them. For a perfect group this is the derived subgroup, whose centre
    may be smaller than Z_d (trivial for Sigma(168), +-1 for Sp(4,3) and 2.A7), so
    more site mixes are allowed than a - b = 1 mod d. Otherwise Z_d is adjoined."""
    gens = [np.asarray(g, complex) for g in generators(group)]
    G = projective_closure(gens)
    d, r = G.shape[1], np.random.default_rng(0)
    word = lambda: np.linalg.multi_dot([gens[i] for i in r.integers(len(gens), size=4)])      # short: rounding
    pairs = [(word(), word()) for _ in range(6)]
    D = _closure([a @ b @ a.conj().T @ b.conj().T for a, b in pairs], cap=d * len(G))
    u, _, v = np.linalg.svd(D)
    D = u @ v
    centre = np.isclose(np.abs(np.trace(D, axis1=1, axis2=2)), d).sum()
    if len(D) != centre * len(G):
        w = np.exp(2j * np.pi * np.arange(d) / d)
        G = G / np.linalg.det(G)[:, None, None] ** (1 / d)
        D = (w[:, None, None, None] * G).reshape(-1, d, d)
    return D


def traces(group: str) -> np.ndarray:
    return np.trace(lift(group), axis1=1, axis2=2)


def finite_multiplicity(tr: np.ndarray, d: int, a: int, b: int) -> int:
    """dim Hom_G(lam, lam^a lam*^b), from the traces of lift(G)."""
    x = (tr**a * tr.conj() ** (b + 1)).mean()
    assert abs(x - round(x.real)) < 1e-6
    return round(x.real)


@lru_cache(maxsize=None)
def _shapes(d: int, a: int, b: int) -> dict:
    """SU(d) irreps (as partitions with last part 0) in lam^a lam*^b."""
    if a == b == 0:
        return {(0,) * d: 1}
    out: dict = {}
    s = 1 if a else -1
    for mu, m in _shapes(d, a - 1, b).items() if a else _shapes(d, a, b - 1).items():
        for i in range(d):
            nu = list(mu)
            nu[i] += s
            if all(nu[j] >= nu[j + 1] for j in range(d - 1)):
                nu = tuple(x - nu[-1] for x in nu)
                out[nu] = out.get(nu, 0) + m
    return out


def su_multiplicity(d: int, a: int, b: int) -> int:
    return _shapes(d, a, b).get((1,) + (0,) * (d - 1), 0)


# --------------------------------------------------------------------------
# Numerical search for codes
# --------------------------------------------------------------------------

def _apply(ops, X):
    """Apply ops[k] to tensor axis k + 1 of X (axis 0 is a batch index)."""
    for k, M in enumerate(ops):
        X = np.moveaxis(np.tensordot(M, X, axes=(1, k + 1)), 0, k + 1)
    return X


def _project(sample, ops_of, shape, rng, tol):
    """Random vectors projected on the invariants of a group, by a product of
    averages (1 + g)/2 over random elements."""
    X = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    for k in range(400):
        Y = _apply(ops_of(sample(rng)), X)
        change = np.linalg.norm(Y - X) / np.linalg.norm(X)
        X = (X + Y) / 2
        small = small + 1 if k and change < tol else 0
        if small >= 6:
            return X
    raise ArithmeticError("projection did not converge")


class CovariantCodes:
    """Encoders for one logical qudit with g^a conj(g)^b acting as g.

    self.V[k, i] is logical state i of the k-th basis encoder; a code is a unit
    vector c, with logical states sum_k c_k V[k, i].
    """

    def __init__(self, group: str, a: int, b: int, size: int | None = None, seed: int = 0):
        G = lift(group)
        d = self.d = G.shape[1]
        self.G, self.a, self.n = G, a, a + b
        m = finite_multiplicity(np.trace(G, axis1=1, axis2=2), d, a, b)
        self.multiplicity, self.size = m, min(m, size or m)
        rng = np.random.default_rng(seed)
        sample = lambda r: G[r.integers(len(G))]
        X = _project(sample, lambda g: [g.conj()] + self.physical(g),
                     (self.size,) + (d,) * (self.n + 1), rng, 1e-12)
        q = np.linalg.qr(X.reshape(self.size, -1).T)[0].T * d**0.5
        self.V = q.reshape(self.size, d, -1)
        # invariant Hermitian operators, traceless on the logical qudit, on
        # (logical, site, site), for the three kinds of site pair
        self.forms = {}
        for s in {(p < a, r < a) for p in range(self.n) for r in range(p + 1, self.n)}:
            f = lambda g, s=s: [g, g.conj(), *(x for k in s for x in ((g, g.conj()) if k else (g.conj(), g)))]
            T = _project(sample, f, (12,) + (d,) * 6, rng, 1e-13)
            T -= np.einsum("kiiabcd->kabcd", T)[:, None, None] * np.eye(d)[None, :, :, None, None, None, None] / d
            T = T.transpose(0, 1, 3, 5, 2, 4, 6).reshape(12, d**3, d**3)
            T = np.concatenate([T + T.conj().transpose(0, 2, 1), 1j * (T - T.conj().transpose(0, 2, 1))])
            _, w, v = np.linalg.svd(np.concatenate([T.real, T.imag], 2).reshape(24, -1), full_matrices=False)
            v = v[w > 1e-6 * w[0]].reshape(-1, d**3, 2 * d**3)
            self.forms[s] = v[:, :, :d**3] + 1j * v[:, :, d**3:]

    def physical(self, g):
        return [g] * self.a + [g.conj()] * (self.n - self.a)

    def _sites(self, X, p, r):
        """X[k, i, ...] -> [k, (i, site p, site r), rest]."""
        d = self.d
        Y = X.reshape((len(X),) + (d,) * (self.n + 1))
        return np.moveaxis(Y, (p + 2, r + 2), (2, 3)).reshape(len(X), d**3, -1)

    def conditions(self, distance: int = 3) -> np.ndarray:
        """Hermitian forms F with c^dag F c = 0 for all F exactly when the code
        detects every error on up to distance - 1 sites (distance 2 or 3)."""
        d, out = self.d, []
        for p in range(self.n):
            for r in range(p + 1, self.n):
                Y = self._sites(self.V, p, r).reshape(self.size * d**3, -1)
                R = (Y.conj() @ Y.T).reshape(self.size, d**3, self.size, d**3)
                T = self.forms[p < self.a, r < self.a]
                if distance == 2:
                    # keep the part that acts trivially on one of the two sites
                    Q = T.reshape(-1, d, d, d, d, d, d)
                    t1 = np.einsum("kixyjzy->kixjz", Q)
                    t2 = np.einsum("kiyxjyz->kixjz", Q)
                    I = np.eye(d)
                    T = np.concatenate([np.einsum("kixjz,yw->kixyjzw", t1, I),
                                        np.einsum("kixjz,yw->kiyxjwz", t2, I)]).reshape(-1, d**3, d**3)
                out.append(np.einsum("axby,kxy->kab", R, T, optimize=True))
        F = np.concatenate(out)
        F = (F + F.conj().transpose(0, 2, 1)) / 2
        _, w, v = np.linalg.svd(np.concatenate([F.real, F.imag], 2).reshape(len(F), -1), full_matrices=False)
        v = v[w > 1e-8 * w[0]].reshape(-1, self.size, 2 * self.size)
        return v[:, :, :self.size] + 1j * v[:, :, self.size:]

    def solve(self, F: np.ndarray, starts: int = 20, seed: int = 0):
        """(c, residual, rank deficit of the equations at c), best over starts."""
        from scipy.optimize import least_squares
        m, rng, best = F.shape[1], np.random.default_rng(seed), (None, np.inf, None)
        c = lambda x: x[:m] + 1j * x[m:]
        fun = lambda x: np.append(np.einsum("a,kab,b->k", c(x).conj(), F, c(x), optimize=True).real, x @ x - 1)

        def jac(x):
            g = 2 * np.einsum("kab,b->ka", F, c(x))
            return np.vstack([np.hstack([g.real, g.imag]), 2 * x])
        for _ in range(starts):
            x = rng.normal(size=2 * m)
            s = least_squares(fun, x / np.linalg.norm(x), jac, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
            res = np.abs(s.fun).max()
            if res < best[1]:
                w = np.linalg.svd(jac(s.x), compute_uv=False)
                best = (c(s.x), res, len(F) + 1 - int((w > 1e-6 * w[0]).sum()))
            if res < 1e-12:
                break
        return best

    def check(self, c: np.ndarray) -> dict:
        """Direct test of the code, without the forms: worst violation of
        <i|E|j> = const delta_ij for one- and two-site errors, and of covariance."""
        d = self.d
        L = np.tensordot(c, self.V, axes=(0, 0))
        out = {"norm": np.abs(L.conj() @ L.T - np.eye(d)).max(), 1: 0.0, 2: 0.0}
        for p in range(self.n):
            for r in range(p + 1, self.n):
                Y = self._sites(L[None], p, r)[0]
                R = (Y.conj() @ Y.T).reshape(d, d * d, d, d * d)
                R = R - np.einsum("ixiy->xy", R)[None, :, None, :] * np.eye(d)[:, None, :, None] / d
                R1 = R.reshape(d, d, d, d, d, d)
                out[2] = max(out[2], np.abs(R).max())
                out[1] = max(out[1], np.abs(np.einsum("ixyjzy->ixjz", R1)).max(),
                             np.abs(np.einsum("iyxjyz->ixjz", R1)).max())
        for g in self.G[np.random.default_rng(1).integers(len(self.G), size=4)]:
            X = _apply(self.physical(g), L.reshape((d,) * (self.n + 1))).reshape(d, -1)
            out["norm"] = max(out["norm"], np.abs(X - g.T @ L).max())
        return out
