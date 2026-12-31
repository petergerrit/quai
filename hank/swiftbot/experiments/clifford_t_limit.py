"""Independent check of delta(t) for Clifford + P(pi/4), and its limit 2 sqrt(2)/3.

    python -m swiftbot.experiments.clifford_t_limit [T]        (default 150; 500 takes a few minutes)

Up to phases Clifford + T acts on the tree with three branches per vertex: vertices are cosets of the Clifford group (rotation group S4), and T moves a vertex to one of its
3 = |S4 : D4| neighbours. The average of c T c^-1 over C therefore acts on S4-invariant vectors as A/3, A the adjacency operator of the tree, whose spectrum is [-2 sqrt 2, 2 sqrt 2].
Here: largest |eigenvalue| on the S4-invariant vectors of each spin j, from the eigenvectors of J_x alone. No code is shared with the kernel.
"""
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal

LIMIT = 2 * 2**0.5 / 3


def step(j):
    """0 if spin j has no invariant vector"""
    m = np.arange(-j, j + 1)
    w, V = eigh_tridiagonal(np.zeros(2 * j + 1), 0.5 * np.sqrt(j * (j + 1) - m[:-1] * m[1:]))
    q = m % 4 == 0                                                                # invariant under quarter turns about z, and about x:
    X = V[q][:, np.rint(w).astype(int) % 4 == 0]
    e, U = np.linalg.eigh(X @ X.T)
    U = U[:, e > 1 - 1e-7]
    if not U.shape[1]: return 0.0
    return abs(np.linalg.eigvalsh(U.T @ (np.where(m[q] // 4 % 2, -1.0, 1.0)[:, None] * U))).max()


def main() -> None:
    best, l24, l23 = 0.0, np.log(24), np.log(23)
    for j in range(1, int(sys.argv[1]) + 1 if len(sys.argv) > 1 else 151):
        d = step(j)
        assert d < LIMIT
        if d > best + 1e-9:
            best = d
            print(f"t = {j:3d}: delta {d:.6f}, Q_T {-l24 / np.log(d):.2f} (with log 23: {-l23 / np.log(d):.2f})", flush=True)
    print(f"limit    delta {LIMIT:.6f}, Q_T {-l24 / np.log(LIMIT):.2f} (with log 23: {-l23 / np.log(LIMIT):.2f})")


if __name__ == "__main__":
    main()
