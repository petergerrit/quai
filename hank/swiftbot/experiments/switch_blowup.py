"""Last stretch of switch_path.py: into the CSS code, a singular point of the pure codes.

    python -m swiftbot.experiments.switch_blowup FILE.npz      (end and goal of switch_path)
    python -m swiftbot.experiments.switch_blowup FILE.npz start (the Sigma(168) end, also singular: 107 flat directions)
    python -m swiftbot.experiments.switch_blowup FILE.npz first [TOP] (the same end, from the point the walk itself reached in its first step; TOP = its largest step, 0.05 for the fine walks)
    python -m swiftbot.experiments.switch_blowup test [SEED]   (random direction, outward)

Write x = goal + s d. The residual is exactly quadratic, r = s J0 d + s^2 Q(d), so pure codes at
s > 0 are the solutions of G(d, s) = J0 d + s P_R Q(d) + P_C Q(d) = 0, P_R the projector on the range
of J0 and P_C = 1 - P_R. G makes sense at s = 0. If its derivative in d keeps the same rank for all s
in [0, s0], the solutions form a smooth path that ends at the CSS code itself.
"""
import sys
import time

import numpy as np

from swiftbot.experiments.switch_path import D, Symmetric, blocks, correct, css, residual

IU = np.triu_indices(27)
WT = np.where(IU[0] == IU[1], 1, 2**0.5)


def vec(M):
    t = M[..., IU[0], IU[1]] * WT
    return np.concatenate([t.real, t.imag], -1)


class Blowup:
    def __init__(self, S, goal):
        self.S = S
        self.J0 = self.cross(goal)                            # derivative of the residual at the goal
        w, U = np.linalg.eigh(self.J0.T @ self.J0)
        on = w > 1e-6
        self.gap, self.rank = (w[~on].max(), w[on].min()), int(on.sum())
        self.R = np.linalg.qr(self.J0 @ (U[:, on] / np.sqrt(w[on])))[0]
        self.K = U[:, ~on]

    def cross(self, x):
        """Matrix of e -> x e^dag + e x^dag over all pairs (derivative of Q at x)."""
        S, out = self.S, []
        for V, y in zip(S.pairs, blocks(S.full(x))):
            M = (V.reshape(-1, V.shape[2]) @ y.conj().T).reshape(S.m, 27, 27)
            H, I = M + M.conj().transpose(0, 2, 1), 1j * M - 1j * M.conj().transpose(0, 2, 1)
            out.append(np.concatenate([vec(H), vec(I)]).T)
        return np.concatenate(out)

    def correct(self, d, s, steps=15, tol=1e-12):
        for _ in range(steps):
            DQ = self.cross(d)
            q = DQ @ d / 2
            pr = lambda M: M - (1 - s) * (self.R @ (self.R.T @ M))      # P_C + s P_R
            G, A = self.J0 @ d + pr(q), self.J0 + pr(DQ)
            e = np.abs(G).max()
            w, U = np.linalg.eigh(A.T @ A)
            on = w > 1e-9 * max(1, w.max())
            if e < tol:
                break
            d = d - U[:, on] @ ((U[:, on].T @ (A.T @ G)) / w[on])
        return d, e, w


def main() -> None:
    t0 = time.time()
    X, P = np.roll(np.eye(3), 1, 0).astype(complex), -np.eye(3)[[0, 2, 1]].astype(complex)
    S = Symmetric((X, P))
    test = sys.argv[1] == "test"
    if test:
        rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
        T = css(rng)
        # the logical phase must make T covariant exactly, as in switch_path after alignment
        goal = S.coords(T)
    else:
        z, first_step = np.load(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "first"
        start = first_step or sys.argv[-1] == "start"
        T = z["start" if start else "goal"]
        goal = S.coords(T)
        if start:                                             # first step of the walk, made short
            goal, _, Q0, _ = correct(S, goal)
            far = Q0 @ (Q0.T @ (S.coords(z["goal"]) - goal))
            if first_step:                                    # same rule as in switch_path.main
                h, move, to = min(0.1, float(sys.argv[3]) if len(sys.argv) > 3 else 0.05), np.linalg.norm(far), S.coords(z["goal"])
                while True:
                    near, e, Q1, _ = correct(S, goal + far * min(h / move, 1))
                    if e < 1e-11 and np.linalg.norm(near - goal) < 3 * h and np.linalg.norm(to - near) < np.linalg.norm(to - goal):
                        break
                    h /= 2
                print(f"first step of the walk repeated, step length {h:.4f}")
            else:
                near, e, Q1, _ = correct(S, goal + 0.03 * far / np.linalg.norm(far), 30)
            print(f"start: {Q0.shape[1]} flat; point at {np.linalg.norm(near - goal):.4f}: {Q1.shape[1]} flat, error {e:.0e}")
    print(f"goal lies in the symmetric space to {np.abs(S.full(goal) - T).max():.0e}, purity {np.abs(residual(S.full(goal))).max():.0e}")
    B = Blowup(S, goal)
    print(f"rank of J0 {B.rank}, kernel {B.K.shape[1]}, eigenvalue gap {B.gap[0]:.0e} / {B.gap[1]:.1e} [{time.time() - t0:.0f} s]", flush=True)
    if test:
        d, s0 = B.K @ rng.normal(size=B.K.shape[1]), 0.0
        d /= np.linalg.norm(d)
        grid = np.linspace(0, 0.05, 6)
    else:
        d = (near if start else S.coords(z["end"])) - goal
        s0 = np.linalg.norm(d)
        d /= s0
        grid = s0 * np.array([1, .9, .8, .7, .6, .5, .4, .3, .2, .1, .05, .02, 0])
    first = d
    for s in grid:
        old = d
        d, e, w = B.correct(d, s, 60 if test and s == 0 else 15)
        small = np.sort(w)
        n = int((small < 1e-7).sum())
        print(f"  s = {s:.4f}: error {e:.0e}, |d| {np.linalg.norm(d):.4f}, moved {np.linalg.norm(d - old):.1e}, {n} flat "
              f"(eigenvalues {small[n - 1] if n else 0:.0e} | {small[n]:.1e} {small[min(n + 21, len(w) - 1)]:.1e}), "
              f"code purity {np.abs(residual(S.full(goal + s * d))).max():.0e} [{time.time() - t0:.0f} s]", flush=True)
    print(f"total change of direction {np.linalg.norm(d - first):.3f}")


if __name__ == "__main__":
    main()
