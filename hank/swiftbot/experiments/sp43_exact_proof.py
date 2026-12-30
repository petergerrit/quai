"""Exact (integer arithmetic) proof that the code of sp43_closed_form.py works.

    python -m swiftbot.experiments.sp43_exact_proof

Floating point only suggests the rational building blocks. Everything asserted afterwards is exact:
1. the six operators on lam x Sym^4 lam commute with generators of Sp(4,3) (arithmetic in Z[w], w^3 = 1);
2. the distance-3 conditions for all five kinds of site pair, as quadratic forms with integer coefficients;
3. they vanish on the family, modulo the cubic and the conic.
Integer matrix products use float64 with every partial sum bounded by 2^53, asserted below.
"""
import itertools

import numpy as np
import sympy as sp

from swiftbot.experiments import sp43_closed_form as S
from swiftbot.tools.generators import generators

OCC = list(itertools.combinations_with_replacement(range(4), 4))
MULT = np.array([len(set(itertools.permutations(o))) for o in OCC])
N = 45                                                            # common denominator of the blocks


def integer_blocks():
    """N sqrt(n_i n_j) K_ij for K = P64, P36, Qa, Qb, sqrt6 X, sqrt6 X^T, rounded to integers."""
    P1, P2, Qa, Qb, I, _, _ = S.pieces()
    w = np.sqrt(np.tile(MULT, 4))
    out = []
    for K in (P1, P2, Qa, Qb, 6**0.5 * I, 6**0.5 * I.conj().T):
        M = N * K * np.outer(w, w)
        R = np.round(M.real).astype(np.int64)
        assert np.abs(M - R).max() < 1e-8
        out.append(R)
    return np.array(out)


def eisenstein(g):
    """(p, q) integer matrices with 3 g = p + q w."""
    q = np.asarray(g).imag * 3 / (3**0.5 / 2)
    p = np.asarray(g).real * 3 + q / 2
    P, Q = np.round(p).astype(np.int64), np.round(q).astype(np.int64)
    assert max(np.abs(P - p).max(), np.abs(Q - q).max()) < 1e-6
    return P, Q


def mul(x, y):                                                    # (a + b w)(c + d w), w^2 = -1 - w
    (a, b), (c, d) = x, y
    return a * c - b * d, a * d + b * c - b * d


def dot(x, y):
    (a, b), (c, d) = x, y
    return a @ c - b @ d, a @ d + b @ c - b @ d


def sym4(g):
    """81 D(g): action on monomials, e_o -> sum_o' D[o', o] e_o', with e_o the symmetrised product."""
    D = [np.zeros((35, 35), dtype=np.int64) for _ in range(2)]
    ix = {o: k for k, o in enumerate(OCC)}
    for k, o in enumerate(OCC):
        for r in itertools.product(range(4), repeat=4):
            c = (1, 0)
            for i, j in zip(r, o):
                c = mul(c, (int(g[0][i, j]), int(g[1][i, j])))
            for t in (0, 1):
                D[t][ix[tuple(sorted(r))], k] += c[t]
    return D


def check_covariance(M):
    """K = D^(1/2) ... : with T = M/(n_i n_j) the symmetric tensor of K, and A(g) the monomial action,
    commuting means A (T n) = (T n) A, where T n = M / n_i (the map on monomial coordinates)."""
    n = np.tile(MULT, 4)
    L = 24 // n                                                  # 24 / n_i is an integer
    ok = True
    for g in generators("sp43"):
        G = eisenstein(g)
        # check unitarity of the integer form: g g^dag = 1
        c = (G[0] - G[1], -G[1])                                  # conjugate: w -> -1 - w
        u = dot(G, (c[0].T, c[1].T))
        ok &= (u[0] == 9 * np.eye(4, dtype=int)).all() and not u[1].any()
        a = sym4(G)
        k = lambda x, y: np.kron(x, y)
        A = (k(G[0], a[0]) - k(G[1], a[1]), k(G[0], a[1]) + k(G[1], a[0]) - k(G[1], a[1]))
        for m in M:
            # coordinates in monomials e_o = sum of the n distinct products: K maps e_j to sum_i (M_ij / n_i) e_i
            B = L[:, None] * m
            # action on e_o (sum of distinct products) = n_o * symmetrised: rescale columns/rows
            C = [x * n[None, :] for x in A]                       # image of e_o in symmetrised units
            C = [x * L[:, None] for x in C]                       # back to e units, times 24
            for x in C:
                ok &= not (x @ B - B @ x).any()
    return bool(ok)


def forms(M):
    """Integer quadratic forms f[m, n] with sum conj(z_m) z_n f = 0 the distance-3 conditions."""
    n = np.tile(MULT, 4)
    q = 576 // np.gcd(576, 1)
    t = M * (q // MULT[None, np.arange(140) % 35, None]) // 1
    t = (M * q) // (n[:, None] * n[None, :]) if ((M * q) % (n[:, None] * n[None, :]) == 0).all() else None
    assert t is not None
    ix = np.array([OCC.index(tuple(sorted(r))) for r in itertools.product(range(4), repeat=4)])
    full = t.reshape(6, 4, 35, 4, 35)[:, :, ix][:, :, :, :, ix].reshape((6, 4) + (4,) * 4 + (4,) + (4,) * 4).astype(np.float64)
    ax = dict(s4=1, s0=2, s1=3, l=6, c0=7, c1=8)
    rows = set()
    for a, b in [("s0", "s1"), ("s0", "s4"), ("s0", "c0"), ("s4", "c0"), ("c0", "c1")]:
        keep = [ax["l"], ax[a], ax[b]]
        V = full.transpose([0] + keep + [i for i in range(1, 11) if i not in keep]).reshape(6 * 64, -1)
        assert np.abs(V).max() ** 2 * V.shape[1] < 2**51
        R = np.rint(V @ V.T).astype(np.int64).reshape(6, 4, 16, 6, 4, 16).transpose(0, 3, 1, 4, 2, 5)
        tr = np.einsum("mniipq->mnpq", R)
        F = 4 * R - np.einsum("ij,mnpq->mnijpq", np.eye(4, dtype=np.int64), tr)
        F = F.reshape(36, -1).T
        F = F[F.any(1)]
        F //= np.gcd.reduce(F, axis=1)[:, None]
        rows |= {tuple(r) for r in np.unique(F, axis=0).tolist()}
    return sorted(rows)


def vanish(rows):
    """Exact reduction on the family: every row gives a real and an imaginary equation."""
    s = sp.symbols("s")                                           # 1/t
    va, vb, t = s * S.TA, s * S.TB, s * S.TAU
    re = [S.B + S.C1, S.A + S.X, S.A, S.B, sp.Integer(1), sp.Integer(1)]
    im = [vb + sp.Rational(9, 4) * t, t + va, va, vb, sp.Integer(0), sp.Integer(0)]
    basis = sp.Matrix(rows).rref()[0]
    basis = basis[: basis.rank(), :]
    k2 = sp.Poly(S.CONIC, S.A, S.B).coeff_monomial(S.A**2)
    prod = {}
    for m in range(6):
        for n in range(6):
            pr = []
            for e in (re[m] * re[n] + im[m] * im[n], re[m] * im[n] - im[m] * re[n]):
                p = sp.Poly(sp.expand(e), s)
                # s^2 = 1/tau: multiply even parts by tau, keep s^1 (its coefficient must vanish alone)
                ev = sp.expand(sum(c * (S.TAU if k == 0 else 1) for (k,), c in p.terms() if k % 2 == 0))
                od = sp.expand(sum(c for (k,), c in p.terms() if k % 2))
                pr += [S.red(ev), S.red(od)]
            prod[m, n] = pr
    bad = 0
    for i in range(basis.rows):
        for j in range(4):
            e = S.red(sum(basis[i, 6 * m + n] * prod[m, n][j] for m in range(6) for n in range(6)))
            k1 = sp.Poly(e, S.A, S.B).coeff_monomial(S.A**2)
            bad += S.red(e * k2 - S.CONIC * k1) != 0
    return basis.rows, bad


def main() -> None:
    M = integer_blocks()
    print("1. covariance under the generators, exact:", check_covariance(M))
    rows = forms(M)
    print(f"2. {len(rows)} distinct integer equations over all pairs")
    r, bad = vanish(rows)
    print(f"3. rank {r}; equations not vanishing on the family: {bad}")
    c = max(S.CUBIC.nroots(n=40))
    disc = sp.discriminant(S.CONIC.subs(S.A, -2), S.B).subs(S.X, c)
    print("4. real point at Re a = -2: tau =", sp.N(S.TAU.subs(S.X, c), 15), "discriminant =", sp.N(disc, 15), "(both must be > 0)")


if __name__ == "__main__":
    main()
