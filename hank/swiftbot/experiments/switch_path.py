"""Continuous path of pure distance-3 codes from a Sigma(168) code to a CSS code.

    python -m swiftbot.experiments.switch_path CODE [SEED] [SECONDS] [MAXSTEP]

With MAXSTEP given (e.g. 0.05) it records, over all steps, the largest correction relative to the step and
the smallest cosine between successive tangent spaces: evidence that no step jumps to another branch.

A code is W[i, sites]. It is pure with distance 3 exactly when the reduced state of (logical
index, any two sites) is maximally mixed, for all 21 pairs. Along a path of such codes the
overlaps of all single-site errors stay fixed, so one unitary per step carries the code and all its
single-error spaces along (error-transparent switching in the sense of arXiv:2610.05189). The
path keeps the shared transversal S3. The CSS code has transversal Clifford and SUM gates.
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from swiftbot.experiments.code_errors import pauli_code
from swiftbot.tools.covariant_codes import lift

RUNS = Path(__file__).resolve().parents[2] / "sweep_runs"
N, D, PAIRS = 7, 3**7, list(combinations(range(7), 2))
CONJ = [False] * 4 + [True] * 3


def physical(g, X):
    T = X.reshape((3,) * 8)
    for k in range(N):
        T = np.moveaxis(np.tensordot(g.conj() if CONJ[k] else g, T, axes=(1, k + 1)), 0, k + 1)
    return T.reshape(3, D)


def twist(W, u):
    """The same code in a frame turned by u, on the sites and on the logical qutrit."""
    return u.conj() @ physical(u, W)                  # W_i -> sum_j conj(u)_ij (u...u) W_j


def css(rng):
    """X checks H, Z checks H diag(s), s = + on four sites, - on three, with H s = 0: transversal
    X, Z, F, S and SUM, with the conjugate on the last three sites."""
    s = np.array([1] * 4 + [2] * 3)
    while True:
        H = rng.integers(0, 3, (3, 7))
        cols = {tuple(c) for c in H.T} | {tuple(2 * c % 3) for c in H.T}
        if len(cols) == 14 and (0, 0, 0) not in cols and not (H @ s % 3).any() and not ((H * s) @ H.T % 3).any():
            o = np.zeros(7, int)
            W = pauli_code([(h, o) for h in H] + [(o, h * s % 3) for h in H], 7)
            break
    # logical basis: Z acts as diag(1, w, w^2), X as the shift
    w = np.exp(2j * np.pi / 3)
    X, Z = np.roll(np.eye(3), 1, 0).astype(complex), np.diag([1, w, w * w])
    Zl = W.conj() @ physical(Z, W).T
    ev, U = np.linalg.eig(Zl)
    order = [int(np.argmin(abs(ev - w**k))) for k in range(3)]
    W = np.linalg.qr(U[:, order])[0].T @ W
    Xl = W.conj() @ physical(X, W).T                    # monomial: fix phases so that it is the shift
    p = np.ones(3, complex)
    step = 1 if abs(Xl[1, 0]) > 0.5 else 2
    for k in (0, 1):
        a, b = (k * step) % 3, ((k + 1) * step) % 3
        p[b] = p[a] * Xl[b, a]
    return p[:, None] * W


def blocks(W):
    T = W.reshape((3,) * 8)
    return [np.moveaxis(T, (a + 1, b + 1), (1, 2)).reshape(27, -1) for a, b in PAIRS]


def residual(W):
    return np.array([Y @ Y.conj().T - np.eye(27) / 9 for Y in blocks(W)])


class Symmetric:
    """Real coordinates x for the S3-covariant W, and the derivative of the residual in them."""

    def __init__(self, gens):
        n = 3 * D
        maps = []
        for g in gens:                                     # signed permutations: W -> conj(g) (g...g) W
            E = np.arange(1, n + 1, dtype=float).reshape(3, D)
            maps.append(twist(E, g).real.round().astype(int).ravel())
        seen, rows = np.zeros(n, bool), []
        for k in range(n):
            if seen[k]:
                continue
            orb, todo, ok = {k: 1}, [k], True
            while todo:
                q = todo.pop()
                for m in maps:
                    t, sg = abs(m[q]) - 1, np.sign(m[q]) * orb[q]
                    if t not in orb:
                        orb[t] = sg
                        todo.append(t)
                    ok &= orb[t] == sg
            seen[list(orb)] = True
            if ok:
                v = np.zeros(n)
                v[list(orb)] = list(orb.values())
                rows.append(v / np.linalg.norm(v))
        self.B = np.array(rows)
        self.m = len(rows)
        T = self.B.reshape((self.m,) + (3,) * 8)
        self.pairs = [np.ascontiguousarray(np.moveaxis(T, (a + 2, b + 2), (2, 3)).reshape(self.m, 27, -1)) for a, b in PAIRS]

    def coords(self, W):
        z = self.B @ W.ravel()
        return np.concatenate([z.real, z.imag])

    def full(self, x):
        return ((x[:self.m] + 1j * x[self.m:]) @ self.B).reshape(3, D)

    def gram(self, W, r):
        """J^T J and J^T r for the residual r at W."""
        A, g = np.zeros((2 * self.m,) * 2), np.zeros(2 * self.m)
        iu = np.triu_indices(27)
        wt = np.where(iu[0] == iu[1], 1, 2**0.5)
        for V, y, q in zip(self.pairs, blocks(W), r):
            M = (V.reshape(-1, V.shape[2]) @ y.conj().T.real) + 1j * (V.reshape(-1, V.shape[2]) @ y.conj().T.imag)
            M = M.reshape(self.m, 27, 27)
            R, Im = M + M.conj().transpose(0, 2, 1), 1j * M - 1j * M.conj().transpose(0, 2, 1)
            J = np.concatenate([R[:, iu[0], iu[1]], Im[:, iu[0], iu[1]]]) * wt
            J = np.concatenate([J.real, J.imag], 1)
            t = q[iu] * wt
            A += J @ J.T
            g += J @ np.concatenate([t.real, t.imag])
        return A, g


CUT = 1e-7            # eigenvalues of J^T J below this are flat directions


def correct(S, x, steps=10):
    """Newton steps back to the pure codes; returns x, the error and the tangent space there."""
    for _ in range(steps):
        W = S.full(x)
        r = residual(W)
        A, g = S.gram(W, r)
        w, U = np.linalg.eigh(A)
        flat, e = w < CUT, np.abs(r).max()
        if e < 1e-12:
            break
        x = x - U[:, ~flat] @ ((U[:, ~flat].T @ g) / w[~flat])
    return x, e, U[:, flat], w


def s3(G):
    """(a, b): elements of order 3 and 2 generating S3, in a matrix group."""
    one = lambda M: np.abs(M - np.eye(3)).max() < 1e-9
    A = [g for g in G if one(g @ g @ g) and not one(g) and abs(np.trace(g)) < 1e-9]
    B = [g for g in G if one(g @ g) and abs(np.trace(g) + 1) < 1e-9]
    for a in A:
        for b in B:
            if one(a @ b @ a @ b):
                return a, b


def align(src, dst, rng):
    """u with u a u^dag = a', u b u^dag = b' for two copies of the same representation of S3."""
    (a, b), (c, d) = src, dst
    M = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    U = sum(y @ M @ x.conj().T for x, y in ((np.eye(3), np.eye(3)), (a, c), (a @ a, c @ c), (b, d), (a @ b, c @ d), (a @ a @ b, c @ c @ d)))
    p, _, q = np.linalg.svd(U)
    return p @ q


def trivial(S, W):
    """Rank of the S3-covariant changes of W made by one-site and logical unitaries."""
    H = [np.eye(3)] + [m for a in range(3) for b in range(a, 3) for m in
                       ([np.outer(np.eye(3)[a], np.eye(3)[b]) + np.outer(np.eye(3)[b], np.eye(3)[a])] if a == b else
                        [np.outer(np.eye(3)[a], np.eye(3)[b]) + np.outer(np.eye(3)[b], np.eye(3)[a]),
                         1j * np.outer(np.eye(3)[a], np.eye(3)[b]) - 1j * np.outer(np.eye(3)[b], np.eye(3)[a])])]
    T, out = W.reshape((3,) * 8), []
    X, P = np.roll(np.eye(3), 1, 0), -np.eye(3)[[0, 2, 1]]
    grp = [np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(P, b) for a in range(3) for b in range(2)]
    for k in range(8):
        for h in H:
            h = sum(g @ h @ g.T for g in grp) / 6           # S3-invariant part
            out.append(S.coords(1j * np.moveaxis(np.tensordot(h, T, axes=(1, k)), 0, k).reshape(3, D)))
    return int(np.linalg.matrix_rank(np.array(out), tol=1e-8))


def main() -> None:
    code, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sec, rng, t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 80, np.random.default_rng(seed), time.time()
    X = np.roll(np.eye(3), 1, 0).astype(complex)
    P = -np.eye(3)[[0, 2, 1]].astype(complex)
    A, T = np.load(RUNS / f"codes/{code}.npz")["logical"], css(rng)
    cov = lambda W, g: np.abs(np.abs(np.einsum("ij,ij->", g.conj(), W.conj() @ physical(g, W).T)) - 3)
    w = np.exp(2j * np.pi / 3)
    F = np.array([[w ** (i * j) for j in range(3)] for i in range(3)]) / 3**0.5
    print("CSS code: covariance defect", ["%.0e" % cov(T, g) for g in (X, P, np.diag([1, w, w * w]), F, np.diag([1, 1, w]))],
          "purity residual %.0e" % np.abs(residual(T)).max())
    u = align(s3(lift("S168")), (X, P), rng)
    W = twist(A, u)
    print("Sigma(168) code: S3 defect", ["%.0e" % cov(W, g) for g in (X, P)], "purity residual %.0e" % np.abs(residual(W)).max(), flush=True)
    ph = np.vdot(W, T)
    T = T * np.conj(ph) / abs(ph)
    S = Symmetric((X, P))
    x, goal = S.coords(W), S.coords(T)
    assert np.abs(S.full(x) - W).max() < 1e-9 and np.abs(S.full(goal) - T).max() < 1e-9
    x, e, Q, ev = correct(S, x)
    show = lambda ev: f"{int((ev < CUT).sum())} flat directions (next eigenvalue {ev[ev >= CUT].min():.1e})"
    # flat directions that only turn sites, the logical qutrit or the phase do not change the code
    print(f"{2 * S.m} real unknowns; at the Sigma(168) code {show(ev)}, {trivial(S, S.full(x))} of them trivial [{time.time() - t0:.0f} s]", flush=True)
    evT = correct(S, goal)[3]
    print(f"at the CSS code {show(evT)}, {trivial(S, T)} trivial; start distance {np.linalg.norm(goal - x):.3f}", flush=True)
    top = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
    h, k, bend, turn, stem = min(0.1, top), 0, 0.0, 1.0, f"{code}_{seed}" + ("_fine" if top < 0.3 else "")
    (RUNS / "switching").mkdir(exist_ok=True)
    while time.time() - t0 < sec:
        d = goal - x
        tan = Q @ (Q.T @ d)
        dist, move = np.linalg.norm(d), np.linalg.norm(tan)
        if move < 1e-5 * dist or dist < 1e-6:
            break
        while h > 1e-5:
            new, e, Qn, ev = correct(S, x + tan * min(h / move, 1))
            if e < 1e-11 and np.linalg.norm(new - x) < 3 * h and np.linalg.norm(goal - new) < dist:
                break
            h /= 2
        else:
            break
        off = (new - x) - tan * min(h / move, 1)
        bend = max(bend, np.linalg.norm(off) / min(h, move))
        if Qn.shape[1] == Q.shape[1]:                       # the start, a singular point too, has more flat directions
            turn = min(turn, np.linalg.svd(Q.T @ Qn, compute_uv=False)[-1])
        else:
            print(f"  step {k + 1}: flat directions {Q.shape[1]} -> {Qn.shape[1]}", flush=True)
        x, Q, k, h = new, Qn, k + 1, min(h * 1.3, top)
        if k % 5 == 0 or k < 3:
            np.savez_compressed(RUNS / f"switching/{stem}.npz", start=W, end=S.full(x), goal=T, distance=np.linalg.norm(goal - x))
            print(f"  step {k}: distance {np.linalg.norm(goal - x):.4f}, tangent part {move / dist:.3f}, step {h:.3f}, residual {e:.0e}, "
                  f"{Q.shape[1]} flat, correction/step <= {bend:.3f}, tangent cosine >= {turn:.3f} [{time.time() - t0:.0f} s]", flush=True)
    d = np.linalg.norm(goal - x)
    print(f"{'REACHED the CSS code' if d < 1e-5 else 'ended'}: distance {d:.2e} after {k} steps, tangent part {move / max(dist, 1e-99):.1e}, step {h:.1e} [{time.time() - t0:.0f} s]")
    np.savez_compressed(RUNS / f"switching/{stem}.npz", start=W, end=S.full(x), goal=T, distance=d)


if __name__ == "__main__":
    main()
