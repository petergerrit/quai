"""Is a finite group inside another one up to conjugation? Settled by an explicit unitary.

    python -m swiftbot.experiments.subgroup_check BIG SMALL [SMALL ...]

Random pairs of elements of BIG generate subgroups. One of the right order is compared with
SMALL by solving X a = phase x X for generators; traces alone do not separate, for example,
the two four-dimensional A5 groups. The number of subgroups tried without success is
reported: a "not found" is strong evidence, not a proof.
"""
import sys
import time

import numpy as np

from swiftbot.tools.generators import generators, projective_closure

tr = lambda M: np.abs(np.trace(M, axis1=-2, axis2=-1))
su = lambda M: M / np.linalg.det(M) ** (1 / len(M))


def intertwiner(F, a, b):
    """Unitary X and elements x, y of F with X a X^dag ~ x, X b X^dag ~ y, or None."""
    d = len(a)
    pick = lambda g: F[np.isclose(tr(F), tr(g)) & np.isclose(tr(F @ F), tr(g @ g))]
    ys, I, w = pick(b), np.eye(d), np.exp(2j * np.pi / d)
    A, B = su(a), su(b)
    for x in pick(a):
        ok = np.isclose(tr(x @ ys), tr(a @ b)) & np.isclose(tr(x @ x @ ys), tr(a @ a @ b)) & np.isclose(tr(x @ ys @ ys), tr(a @ b @ b))
        for y in ys[ok]:
            X0, Y = su(x), su(y)
            for p in range(d):
                for q in range(d):
                    K = np.r_[np.kron(I, A.T) - w**p * np.kron(X0, I), np.kron(I, B.T) - w**q * np.kron(Y, I)]
                    s, v = np.linalg.svd(K)[1:]
                    if s[-1] < 1e-9:
                        return v[-1].conj().reshape(d, d) * d**0.5
    return None


def main() -> None:
    big, *names = sys.argv[1:]
    G, r = projective_closure(generators(big)), np.random.default_rng(3)
    T = {n: projective_closure(generators(n)) for n in names}
    left, tried, t0 = set(names), {n: 0 for n in names}, time.time()
    while left and time.time() - t0 < 50:
        a, b = G[r.integers(len(G), size=2)]
        try:
            E = projective_closure([a, b], cap=max(len(T[n]) for n in left))
        except ValueError:
            continue
        if abs((tr(E) ** 2).mean() - 1) > 1e-6:          # reducible
            continue
        for n in [n for n in left if len(T[n]) == len(E) and np.allclose(np.sort(tr(T[n])), np.sort(tr(E)), atol=1e-6)]:
            tried[n] += 1
            X = intertwiner(T[n], a, b)
            if X is not None:
                Z = X @ E @ X.conj().T
                worst = max(len(a) - np.abs(np.einsum("nij,ij->n", T[n].conj(), z)).max() for z in Z)
                assert worst < 1e-9 and np.abs(X @ X.conj().T - np.eye(len(a))).max() < 1e-9
                left.discard(n)
                print(f"{n} IS in {big} (candidate {tried[n]}, every element matched to {worst:.0e})", flush=True)
    for n in sorted(left):
        print(f"{n} not found in {big}: {tried[n]} subgroups with the same order and |trace|, none conjugate")


if __name__ == "__main__":
    main()
