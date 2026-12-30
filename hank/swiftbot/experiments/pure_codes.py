"""Is there a *pure* distance-3 code with a transversal group? (needed for switching to a CSS code)

    python -m swiftbot.experiments.pure_codes GROUP A B [SECONDS]

If a unitary carries one code to another and every single-site error with it, the overlaps
<E_a L|E_b L> agree, that is all two-site marginals of the two codes agree. The stabiliser
codes [[7,1,3]]_3 used here are pure (marginals maximally mixed). For Sigma(168) and the qutrit
Clifford group a two-site marginal has one free number, the swap expectation (or its partial
transpose for a mixed pair), so purity adds one quadratic equation per pair of sites.
"""
import sys
import time

import numpy as np

from swiftbot.tools.covariant_codes import CovariantCodes


def swap_forms(C):
    d, m = C.d, C.size
    sw = np.eye(d * d).reshape(d, d, d, d).transpose(0, 1, 3, 2).reshape(d * d, d * d)
    om = np.outer(np.eye(d).ravel(), np.eye(d).ravel())
    V, out = C.V.reshape((m, d) + (d,) * C.n), []
    for p in range(C.n):
        for r in range(p + 1, C.n):
            Y = np.moveaxis(V, (p + 2, r + 2), (1, 2)).reshape(m, d * d, -1)
            O = sw if (p < C.a) == (r < C.a) else om
            A = np.einsum("kxz,xy,lyz->kl", Y.conj(), O, Y, optimize=True) / d - np.eye(m) / d
            out.append((A + A.conj().T) / 2)
    return np.array(out)


def main() -> None:
    group, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    sec, t0 = float(sys.argv[4]) if len(sys.argv) > 4 else 40, time.time()
    C = CovariantCodes(group, a, b)
    F, P = C.conditions(3), swap_forms(C)
    r = lambda X: int((np.linalg.svd(np.concatenate([X.real, X.imag], 2).reshape(len(X), -1), compute_uv=False) > 1e-8).sum())
    A = np.concatenate([F, P])
    rank, best, n = r(A), np.inf, 0
    while time.time() - t0 < sec:
        c, res, _ = C.solve(A, 1, seed=1000 + n)
        n += 1
        if res < best:
            best, keep = res, c
        if best < 1e-11:
            break
    print(f"{group} {a}+{b}: {C.size} encoders ({2 * C.size - 2} real unknowns), equations {r(F)}, with purity {rank}; "
          f"best residual {best:.1e} in {n} starts" + (f"  FOUND, violation {max(C.check(keep).values()):.0e}" if best < 1e-11 else ""), flush=True)


if __name__ == "__main__":
    main()
