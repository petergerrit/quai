"""Ideal-recovery error of random qutrit stabiliser codes [[n,1,3]]_3 under depolarising noise.

    python -m swiftbot.experiments.stabiliser_errors N [SECONDS] [SEED]

For Pauli noise only the probabilities q[s, l] of syndrome s with logical class l matter, and
they follow from one convolution per site. Petz recovery, as in code_errors.py, gives fidelity
sum_s sum_l q^2 / sum_l q; the best recovery gives sum_s max_l q.
"""
import json
import sys
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np

PAULI = np.array(list(product(range(3), repeat=2)))          # (x, z) on one site


def random_code(n, rng):
    """Rows of 2n trits (x | z): n - 1 commuting checks, then a logical pair."""
    J = np.block([[np.zeros((n, n), int), np.eye(n, dtype=int)], [-np.eye(n, dtype=int), np.zeros((n, n), int)]])
    rows = []                                               # hyperbolic pairs by symplectic Gram-Schmidt
    while len(rows) < n:
        a, b = rng.integers(0, 3, (2, 2 * n))
        for e, f in rows:
            for v in (a, b):
                ve, vf = v @ J @ e, v @ J @ f
                v[:] = (v + vf * -e * 1 + ve * f) % 3      # remove the components along the pair
        w = a @ J @ b % 3
        if w:
            rows.append((a, b * w % 3))                     # w is its own inverse mod 3
    checks = np.array([e for e, _ in rows[1:]])
    return np.vstack([checks, rows[0][0], rows[0][1]]), J


def labels(M, J, n):
    """Index of the (syndrome, class) shift of each Pauli on each site: shape (n, 9, n + 1)."""
    out = np.zeros((n, 9, n + 1), int)
    for k in range(n):
        for i, (x, z) in enumerate(PAULI):
            v = np.zeros(2 * n, int)
            v[k], v[n + k] = x, z
            out[k, i] = M @ J @ v % 3
    return out


def distance_at_least_3(L, n):
    ok = lambda v: v[: n - 1].any() or not v[n - 1:].any()
    return (all(ok(L[k, i]) for k in range(n) for i in range(1, 9)) and
            all(ok((L[k, i] + L[m, j]) % 3) for k, m in combinations(range(n), 2)
                for i in range(1, 9) for j in range(1, 9)))


def infidelity(L, n, p):
    q = np.zeros((3,) * (n + 1))
    q[(0,) * (n + 1)] = 1
    for k in range(n):
        q = sum((p / 9 + (1 - p if i == 0 else 0)) * np.roll(q, tuple(L[k, i]), axis=tuple(range(n + 1))) for i in range(9))
    q = q.reshape(-1, 9)
    s = q.sum(1)
    return 1 - ((q**2).sum(1)[s > 0] / s[s > 0]).sum(), 1 - q.max(1).sum()


def main() -> None:
    n, sec, seed = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 40, int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rng, t0, best, tried, ps = np.random.default_rng(seed), time.time(), [], 0, (1e-3, 1e-2, 3e-2, 0.1)
    while time.time() - t0 < sec:
        M, J = random_code(n, rng)
        G = M @ J @ M.T % 3
        assert not G[: n - 1].any() and G[n - 1, n] in (1, 2)
        L = labels(M, J, n)
        tried += 1
        if distance_at_least_3(L, n):
            best.append([x for p in ps for x in infidelity(L, n, p)])
    A = np.array(best)
    print(f"n={n}: {tried} random codes, {len(A)} with distance 3 or more")
    for i, p in enumerate(ps):
        x = A[:, 2 * i]
        print(f"  p={p:.0e} Petz: best {x.min():.3e} median {np.median(x):.3e} worst {x.max():.3e}   optimal recovery: best {A[:, 2 * i + 1].min():.3e}")
    out = Path(__file__).resolve().parents[2] / "sweep_runs/code_errors"
    (out / f"stabiliser_n{n}.json").write_text(json.dumps(dict(p=ps, tried=tried, petz_optimal=A.tolist())))


if __name__ == "__main__":
    main()
