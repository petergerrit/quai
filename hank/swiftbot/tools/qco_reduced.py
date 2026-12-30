"""Symmetry-reduced evaluation of the t-design norm delta for (C, g).

The QCO kernel needs, for every irrep pi of PU(d) up to design order t,

    || (1/|C|) sum_{c in C} pi(c g c^-1) ||.

That average is the projection of pi(g) onto the commutant of pi(C). In a basis
adapted to C, pi restricted to C is a direct sum of rho (x) 1_{m_rho}, and by
Schur's lemma the average is a direct sum of 1_{d_rho} (x) M_rho with

    M_rho = (1/d_rho) sum_k E_{rho,k}^dag pi(g) E_{rho,k},

so only the small m_rho x m_rho blocks need a norm. The adapted basis depends on
(C, pi) alone and needs generators of C, never its element list.

pi(g) is applied without matrix exponentials: g is factored into diagonal phases
and rotations in adjacent planes (i, i+1), and each such rotation is block
diagonal with small blocks in the Gelfand-Tsetlin basis.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.sparse.csgraph import connected_components

QCO_DIR = Path(__file__).resolve().parents[2] / "qco-main_opt"
if str(QCO_DIR) not in sys.path:
    sys.path.insert(0, str(QCO_DIR))

from representation_optimized import suRepresentationOptimized as _SuRep  # noqa: E402


# --------------------------------------------------------------------------
# Irreps that enter at design order t
# --------------------------------------------------------------------------

def design_weights(d: int, t: int) -> list[tuple[int, ...]]:
    """Non-trivial PU(d) highest weights at design order t, one per
    complex-conjugate pair, ordered by dimension (same set as the QCO kernel)."""
    import scripts_optimized as S
    ws = [np.array(w) for w in S.t_design_weights(d, t)]
    ws = S.filter_mirror_weights([w for w in ws if _SuRep.is_projective(w)])
    out = [tuple(int(x) for x in w) for w in ws]
    return sorted(out, key=lambda w: (weight_dim(w), w))


def weight_dim(w: Sequence[int]) -> int:
    return int(_SuRep.weight_to_dim(w))


def weight_order(w: Sequence[int]) -> int:
    """Smallest design order t at which the PU(d) weight w appears: the sum of
    the positive entries of its zero-sum highest weight."""
    uw = _SuRep.unspecial_weight(w, sum_zero=True)
    return int(sum(x for x in uw if x > 0))


# --------------------------------------------------------------------------
# Applying pi(g)
# --------------------------------------------------------------------------

def factor_su(g: np.ndarray) -> tuple[list[tuple[np.ndarray, int, float]], np.ndarray]:
    """Factor unitary g as  D1^* R1^T D2^* R2^T ... D_final.

    Returns (steps, final_phases); each step is (phases, i, theta), where the
    elimination multiplied by diag(exp(i phases)) and then by the rotation
    [[cos, sin], [-sin, cos]] in the plane (i, i+1).
    """
    M = np.array(g, dtype=complex)
    d = M.shape[0]
    steps = []
    for j in range(d - 1):
        for i in range(d - 2, j - 1, -1):
            a, b = M[i, j], M[i + 1, j]
            if abs(b) < 1e-15:
                continue
            ph = np.zeros(d)
            ph[i] = -np.angle(a) if abs(a) > 1e-15 else 0.0
            ph[i + 1] = -np.angle(b)
            M = np.exp(1j * ph)[:, None] * M
            th = float(np.arctan2(abs(b), abs(a)))
            c, s = np.cos(th), np.sin(th)
            M[[i, i + 1]] = np.array([[c, s], [-s, c]]) @ M[[i, i + 1]]
            steps.append((ph, i, th))
    if np.abs(M - np.diag(np.diag(M))).max() > 1e-10:
        raise ValueError("matrix is not unitary")
    return steps, np.angle(np.diag(M))


class Irrep:
    """An SU(d) irrep that can be applied to vectors for arbitrary group elements."""

    def __init__(self, weight: Sequence[int]):
        rep = _SuRep(weight)
        self.weight, self.d, self.dim = tuple(weight), len(weight) + 1, rep.dim
        self.cartan = np.array(
            [rep.get_cartan_element(k).diagonal() for k in range(self.d)], dtype=float)
        self.planes = []
        for i in range(self.d - 1):
            E = rep.get_pos_simple_root(i + 1)      # pi(E_{i,i+1})
            K = (E - E.T).tocsr()                   # real antisymmetric
            n, lab = connected_components(K, directed=False)
            order = np.argsort(lab, kind="stable")
            sizes = np.bincount(lab, minlength=n)
            starts = np.concatenate([[0], np.cumsum(sizes)])
            groups = []
            for s in np.unique(sizes[sizes > 1]):
                idx = np.array([order[starts[c]:starts[c] + s]
                                for c in np.flatnonzero(sizes == s)])
                sub = np.stack([K[ix][:, ix].toarray() for ix in idx])
                lam, V = np.linalg.eigh(1j * sub)   # K = V diag(-i lam) V^dag
                groups.append((idx, lam, V))
            self.planes.append(groups)

    def _rotate(self, i: int, theta: float, X: np.ndarray) -> np.ndarray:
        """X <- exp(theta * pi(E_{i,i+1} - E_{i+1,i})) X, in place."""
        for idx, lam, V in self.planes[i]:
            R = ((V * np.exp(-1j * theta * lam)[:, None, :])
                 @ V.conj().transpose(0, 2, 1)).real
            if len(idx) == 1:
                ix = idx[0]
                X[ix] = R[0] @ X[ix]
            else:
                X[idx] = np.matmul(R, X[idx])
        return X

    def apply(self, g: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Return pi(g) X."""
        steps, final = factor_su(g)
        Y = np.exp(1j * (final @ self.cartan))[:, None] * X
        for ph, i, th in reversed(steps):
            Y = self._rotate(i, -th, Y)
            Y = np.exp(-1j * (ph @ self.cartan))[:, None] * Y
        return Y

    def matrix(self, g: np.ndarray) -> np.ndarray:
        return self.apply(g, np.eye(self.dim, dtype=complex))


# --------------------------------------------------------------------------
# Basis adapted to C
# --------------------------------------------------------------------------

class AdaptedBasis:
    """Splits an irrep of SU(d) into isotypic blocks of a finite group C.

    U has columns ordered block by block, and inside block (d_rho, m_rho) by
    k = 0..d_rho-1, so that U^dag pi(c) U = direct sum of rho(c) (x) 1_{m_rho}.
    """

    def __init__(self, irrep: Irrep, generators: Sequence[np.ndarray],
                 seed: int = 0, attempts: int = 4):
        self.irrep = irrep
        P = [irrep.matrix(g) for g in generators]
        problems = []
        for k in range(attempts):
            try:
                self.U, self.blocks = self._build(P, np.random.default_rng([seed, k]))
                self.residual = self._check(P)
                return
            except (ArithmeticError, np.linalg.LinAlgError) as exc:
                # LAPACK can fail to converge on these highly degenerate
                # matrices; another random group-algebra element is as good.
                problems.append(str(exc))
        raise RuntimeError(f"no adapted basis for weight {irrep.weight}: {problems}")

    @staticmethod
    def _build(P, rng):
        n = P[0].shape[0]
        # Generic Hermitian element of the group algebra: A_rho (x) 1_{m_rho}.
        A, W = np.zeros((n, n), complex), np.eye(n, dtype=complex)
        for _ in range(24):
            W = W @ P[rng.integers(len(P))]
            A += (rng.normal() + 1j * rng.normal()) * W
        A += A.conj().T
        ev, V = np.linalg.eigh(A)
        scale = np.abs(ev).max()
        gaps = np.diff(ev) / scale
        if np.any((gaps > 1e-11) & (gaps < 1e-8)):
            raise ArithmeticError("ambiguous eigenvalue gap")
        cuts = np.concatenate([[0], np.flatnonzero(gaps >= 1e-8) + 1, [n]])
        E = [V[:, a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        # A second generic element links the d_rho eigenspaces of each rho, and
        # aligns their bases, since E_j^dag B E_i = B_rho[j, i] * (unitary).
        cols, blocks, left = [], [], list(range(len(E)))
        while left:
            i = left.pop(0)
            m = E[i].shape[1]
            Y = E[i]
            Z = np.zeros_like(Y)
            for _ in range(24):
                Y = P[rng.integers(len(P))] @ Y
                Z = Z + (rng.normal() + 1j * rng.normal()) * Y
            aligned, rest = [E[i]], []
            for j in left:
                s = 0.0
                if E[j].shape[1] == m:
                    X = E[j].conj().T @ Z
                    s = np.linalg.norm(X) / np.sqrt(m)
                if s > 1e-7:
                    aligned.append(E[j] @ (X / s))
                else:
                    rest.append(j)
            left = rest
            cols += aligned
            blocks.append((len(aligned), m))
        return np.concatenate(cols, axis=1), blocks

    def _check(self, P) -> float:
        """Largest deviation of U^dag pi(c) U from rho(c) (x) 1. This also
        certifies that no block was split or merged incorrectly."""
        n = self.irrep.dim
        if sum(a * b for a, b in self.blocks) != n:
            raise ArithmeticError("block dimensions do not add up")
        worst = np.abs(self.U.conj().T @ self.U - np.eye(n)).max()
        for p in P:
            Q = self.U.conj().T @ p @ self.U
            o = 0
            for dr, m in self.blocks:
                s = slice(o, o + dr * m)
                q = Q[s, s].reshape(dr, m, dr, m)
                rho = np.einsum("aibi->ab", q) / m
                Q[s, s] -= np.kron(rho, np.eye(m))
                o += dr * m
            worst = max(worst, np.abs(Q).max())
        if worst > 1e-8:
            raise ArithmeticError(f"basis not adapted to C (residual {worst:.1e})")
        return float(worst)

    @property
    def commutant_dim(self) -> int:
        return sum(m * m for _, m in self.blocks)

    def norm(self, gates: Sequence[np.ndarray]) -> float:
        """|| average over gates g and over c in C of pi(c g c^-1) ||."""
        Y = sum(self.irrep.apply(g, self.U) for g in gates) / len(gates)
        best, o = 0.0, 0
        for dr, m in self.blocks:
            M = np.zeros((m, m), complex)
            for k in range(dr):
                s = slice(o + k * m, o + (k + 1) * m)
                M += self.U[:, s].conj().T @ Y[:, s]
            best = max(best, float(np.linalg.norm(M / dr, 2)))
            o += dr * m
        return best


def delta_by_weight(generators: Sequence[np.ndarray], extensions: Sequence, t: int,
                    ) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Norms for every weight (rows) and extension (columns) up to order t.

    Each extension is a d x d matrix, or a stack of matrices for a set-valued
    extension (whose members should include inverses only if intended).
    """
    d = np.asarray(generators[0]).shape[0]
    exts = [np.asarray(e, complex).reshape(-1, d, d) for e in extensions]
    ws = design_weights(d, t)
    out = np.empty((len(ws), len(exts)))
    for a, w in enumerate(ws):
        basis = AdaptedBasis(Irrep(w), generators)
        out[a] = [basis.norm(e) for e in exts]
    return ws, out


def delta_of_t(weights: Sequence[tuple[int, ...]], norms: np.ndarray, t: int) -> np.ndarray:
    """delta(t) from per-weight norms; raises if any required weight is absent."""
    need = design_weights(len(weights[0]) + 1, t)
    pos = {tuple(w): i for i, w in enumerate(weights)}
    missing = [w for w in need if w not in pos]
    if missing:
        raise ValueError(f"incomplete data at t={t}: missing {len(missing)} of "
                         f"{len(need)} representations, e.g. {missing[0]}")
    return np.asarray(norms)[[pos[w] for w in need]].max(axis=0)
