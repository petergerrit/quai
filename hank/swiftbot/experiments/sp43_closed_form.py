"""An exact ((9,4,3))_4 code with transversal Sp(4,3), symmetric under S_4 x S_4.

    python -m swiftbot.experiments.sp43_closed_form

Sites: five carry lam, four carry lam*. Asking that four of the five and all four conjugate
sites be permuted trivially leaves Hom_G(lam x Sym^4 lam, lam x Sym^4 lam), and
lam x Sym^4 lam = 64 + 36 + 20 + 20, so the encoder is
    E = z1 P64 + z2 P36 + a Qa + b Qb + sqrt6 (X + X^T),
Qa in Sym^5 lam, Qb in its complement, X the real isometry Qb -> Qa. With c the root 3.877...
of CUBIC the distance-3 conditions are solved by Re(z2-a) = c, Re(z1-b) = c1(c),
Im(z2-a) = t with t^2 = tau(c), Im(z1-b) = 9t/4, t Im a and t Im b affine in (Re a, Re b), and one
conic for (Re a, Re b): a one-parameter family.
"""
import itertools
from pathlib import Path

import numpy as np
import sympy as sp

from swiftbot.tools.covariant_codes import lift

X, A, B = sp.symbols("X A B")                                    # c, Re a, Re b
CUBIC = sp.Poly(1512 * X**3 + 19457 * X**2 - 60816 * X - 144864, X)


def field(r):
    """pslq relation r0 v + r1 + r2 c + r3 c^2 = 0, solved for v."""
    return -(r[1] + r[2] * X + r[3] * X**2) / sp.Integer(r[0])


C1 = field([4056, 54528, -14219, -1512])
TAU = field([-1521, -96888, 19312, 1503])
TA = field([-24526125, -229752456, 34370519, 3897936]) * A + field([8175375, 43223898, 1695598, -187488]) * B \
    + field([-24526125, 2381194644, -606412256, -49769289])       # t Im a
TB = field([24526125, -179119644, 31580756, 2981664]) * A + field([24526125, -229752456, 34370519, 3897936]) * B \
    + field([-24526125, -426548256, 125474594, 7931736])          # t Im b
ABS_A = field([19075875, -229752456, 58896644, 3897936]) * A + field([6358625, -43223898, -1695598, 187488]) * B \
    + field([-57227625, -5703650457, 1570533368, 102171267])      # |a|^2


def red(e):
    return sp.expand(sp.rem(sp.Poly(sp.expand(e), X, A, B), sp.Poly(CUBIC.as_expr(), X, A, B)).as_expr())


CONIC = red(TAU * A**2 + TA**2 - TAU * ABS_A)


def equations(u1, u2, ua, ub, v1, v2, va, vb):
    """The distance-3 conditions in the gauge x = y = sqrt6 (exact; coefficients read off from
    the numerical forms, which `main` compares again through the finished code)."""
    R = sp.Rational
    dot = lambda p, q, r, s: p * r + q * s
    aa, bb = dot(ua, va, ua, va), dot(ub, vb, ub, vb)
    a2 = dot(u2, v2, ua, va)
    return [
        dot(u1, v1, u1, v1) + R(27, 29) * a2 - R(54, 29) * (u2 - ua) - R(6, 29) * aa + R(5, 16) * bb + R(363, 232),
        dot(u1, v1, u2, v2) + dot(u1, v1, ua, va) / 3 + R(63, 232) * a2 + dot(u2, v2, ub, vb) / 8
        - R(271, 232) * (u2 - ua) - R(7, 116) * aa + R(7, 24) * dot(ua, va, ub, vb) + R(733, 232),
        dot(u1, v1, ub, vb) - R(297, 232) * a2 + R(333, 232) * (u2 - ua) + R(33, 116) * aa - R(11, 32) * bb + R(1677, 464),
        u1 - ub + R(135, 232) * a2 - R(357, 232) * (u2 - ua) - R(15, 116) * aa + R(477, 232),
        dot(u2, v2, u2, v2) + R(32, 29) * a2 - R(64, 29) * (u2 - ua) + R(9, 29) * aa + R(86, 29),
        u1 * v2 - u2 * v1 + (u1 * va - ua * v1) / 3 - (u2 * vb - ub * v2) / 8 - R(7, 24) * (ua * vb - ub * va)
        + R(9, 8) * (v2 - va),
        -v1 + vb + R(9, 4) * (v2 - va)]


def exact_check():
    """Every equation, times tau and with Im's written as (t Im)/t, vanishes modulo cubic and conic."""
    s = sp.symbols("s")                                           # s = 1/t
    va, vb, t = s * TA, s * TB, s * TAU
    out = []
    for e in equations(B + C1, A + X, A, B, vb + sp.Rational(9, 4) * t, t + va, va, vb):
        p = sp.Poly(sp.expand(e), s)
        q = sum(co * (s if k % 2 else TAU if k == 0 else 1) for (k,), co in p.terms())     # s^2 tau = 1
        r = sp.Integer(0)
        for co in sp.Poly(sp.expand(q), s).all_coeffs():
            co = red(co)
            lead = sp.Poly(CONIC, A, B, X)
            # co must be (element of K) * conic: compare after cross-multiplying the A^2 coefficients
            k1, k2 = sp.Poly(co, A, B).coeff_monomial(A**2), sp.Poly(CONIC, A, B).coeff_monomial(A**2)
            r += sp.Abs(red(co * k2 - CONIC * k1))
        out.append(r)
    return out


def coefficients(re_a: float, branch: int = 0):
    c = float(max(CUBIC.nroots()))
    f = lambda e, **k: float(e.subs({X: c, A: re_a, **k}))
    roots = np.roots([float(x) for x in sp.Poly(CONIC.subs({X: c, A: re_a}), B).all_coeffs()])
    assert abs(roots.imag).max() < 1e-12, "no real point of the conic here"
    rb, t = float(np.sort(roots.real)[branch]), f(TAU) ** 0.5
    g = lambda e: float(e.subs({X: c, A: re_a, B: rb})) / t
    a, b = re_a + 1j * g(TA), rb + 1j * g(TB)
    return b + f(C1) + 2.25j * t, a + c + 1j * t, a, b


def pieces():
    """Projectors of lam x Sym^4 lam (140-dim) and the isometry of Sym^4 into four sites."""
    G, S = lift("sp43"), np.zeros((256, 35))
    for k, o in enumerate(itertools.combinations_with_replacement(range(4), 4)):
        ps = set(itertools.permutations(o))
        for p in ps:
            S[np.ravel_multi_index(p, (4,) * 4), k] = len(ps) ** -0.5
    T = S.reshape(4, 4, 4, 4, 35)
    w, U = np.linalg.eigh(np.einsum("jabck,iabcl->ikjl", T, T).reshape(140, 140))
    S5 = U[:, w > 0.99] @ U[:, w > 0.99].T
    rng = np.random.default_rng(1)
    rep = lambda g: np.kron(g, S.T @ np.kron(np.kron(g, g), np.kron(g, g)) @ S)
    R = [rep(G[i]) for i in rng.integers(len(G), size=4)]
    Y = rng.normal(size=(140, 140)).astype(complex)
    Y = Y + Y.T
    for _ in range(3000):
        Z = (Y + sum(r @ Y @ r.conj().T + r.conj().T @ Y @ r for r in R)) / 9
        if abs(Z - Y).max() < 1e-15:
            break
        Y = Z
    w, U = np.linalg.eigh(Y)
    P = {}
    for ix in np.split(np.arange(140), np.where(np.diff(w) > 1e-8)[0] + 1):
        P.setdefault(len(ix), []).append(U[:, ix] @ U[:, ix].conj().T)
    assert sorted(P) == [20, 36, 64] and len(P[20]) == 2
    Qa, Qb = S5 - P[36][0], np.eye(140) - S5 - P[64][0]
    I = Qa @ P[20][0] @ Qb
    I /= np.sqrt(np.trace(I @ I.conj().T).real / 20)
    z = I.flat[abs(I).argmax()]
    return P[64][0], P[36][0], Qa, Qb, I * abs(z) / z, T, G


def violation(V, pairs):
    """Largest deviation of the reduced operators on the given site pairs from 1 (x) rho."""
    bad = 0.0
    for p in pairs:
        M = np.moveaxis(V, [0] + [q + 1 for q in p], range(3)).reshape(64, -1)
        R = (M @ M.conj().T).reshape(4, 16, 4, 16)
        bad = max(bad, abs(R - np.einsum("ij,kakb->iajb", np.eye(4), R) / 4).max())
    return bad


def encoder(z, parts, sign=1):
    """V[logical, nine sites], normalised to an isometry."""
    P1, P2, Qa, Qb, I, T, _ = parts
    E = z[0] * P1 + z[1] * P2 + z[2] * Qa + z[3] * Qb + sign * 6**0.5 * (I + I.conj().T)
    E = E * 2 / np.linalg.norm(E)
    return np.einsum("mikj,abcei,pqrsj->kabcempqrs", E.reshape(4, 35, 4, 35), T, T, optimize=True)


def covariance_error(V, g):
    L = V
    for s in range(9):
        L = np.moveaxis(np.tensordot(g if s < 5 else g.conj(), L, axes=(1, s + 1)), 0, s + 1)
    return abs(L - np.tensordot(g.T, V, axes=(1, 0))).max()


def main() -> None:
    print("exact residuals of the seven equations:", exact_check())
    parts, worst = pieces(), []
    z = coefficients(-2.0)
    V = encoder(z, parts)
    print("Re a = -2: z =", np.round(z, 12), "violation, all 36 pairs", violation(V, itertools.combinations(range(9), 2)),
          "covariance", covariance_error(V, parts[-1][777]), "sign flipped (must fail)",
          violation(encoder(z, parts, -1), [(0, 5)]))
    for re_a in np.linspace(-6, 1, 57):
        for br in (0, 1):
            try:
                z = coefficients(re_a, br)
            except AssertionError:
                continue
            worst.append((re_a, violation(encoder(z, parts), [(0, 1), (0, 4), (0, 5), (4, 5), (5, 6)])))
    print(len(worst), "points of the family, Re a from", worst[0][0], "to", worst[-1][0], "worst", max(w for _, w in worst))


if __name__ == "__main__":
    main()
