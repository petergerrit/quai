"""Path of pure distance-3 codes from a 2.A7 code to two Steane blocks, keeping the shared A6.

    python -m swiftbot.experiments.switch_a6 build ALIGN.npz OUT.npz     (basis and quadratic forms, minutes)
    python -m swiftbot.experiments.switch_a6 walk OUT.npz SEED [SECONDS]

ALIGN holds a, b in 2.A7, c, d in the two-qubit Clifford group and u with u a u^dag ~ c, u b u^dag ~ d (projective order
360). Seven ququarts, conj(g) on every site and g on the logical index. Codes covariant under A6 are the invariant
tensors of conj(g)^(x)8, i.e. the commutant of g^(x)4 (one invariant antisymmetric form J turns one into the other).
"""
import itertools
import sys
import time

import numpy as np

from swiftbot.tools.covariant_codes import CovariantCodes, _closure


def kron4(g):
    h = np.kron(g, g)
    return np.kron(h, h)


def commutant(reps, n, rng):
    """Orthogonal basis of the matrices commuting with every matrix in `reps(i)`, i < n."""
    dim = reps(0).shape[0]
    H = [rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)) for _ in range(2)]
    H[0] = H[0] + H[0].conj().T
    A = [np.zeros_like(h) for h in H]
    for i in range(n):
        r = reps(i)
        for k in (0, 1):
            A[k] += r @ H[k] @ r.conj().T / n
    w, U = np.linalg.eigh(A[0])
    spaces = [U[:, ix] for ix in np.split(np.arange(dim), np.where(np.diff(w) > 1e-7)[0] + 1)]
    out = []
    for P in spaces:
        for Q in spaces:
            B = P.conj().T @ A[1] @ Q
            if P is Q:
                out.append(P @ P.conj().T / P.shape[1] ** 0.5)
            elif P.shape == Q.shape and np.linalg.norm(B) > 1e-6:
                out.append(P @ B @ Q.conj().T / np.linalg.norm(B))
    return np.array(out)


def two_steane():
    H = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])
    S = np.zeros((2,) * 8)
    for i in range(2):
        for c in itertools.product(range(2), repeat=3):
            S[(i, *((np.array(c) @ H + i) % 2))] += 8**-0.5
    return np.einsum("iabcdefg,jhklmnop->ijahbkcldmenfogp", S, S).reshape((4,) * 8).astype(complex)


def turn(X, m):
    for k in range(8):
        X = np.moveaxis(np.tensordot(m, X, axes=(1, k)), 0, k)
    return X


def build(align, out):
    t0, rng, z = time.time(), np.random.default_rng(0), np.load(align)
    a, b, u = z["a"], z["b"], z["u"]
    K = _closure([a, b], cap=2000)
    J = np.linalg.svd(np.concatenate([np.kron(g, g) - np.eye(16) for g in (a, b)]))[2][-1].conj().reshape(4, 4)
    J = J / np.linalg.norm(J) * 2
    print(len(K), "elements; invariant form", max(abs(g @ J @ g.T - J).max() for g in (a, b)), flush=True)
    N = commutant(lambda i: kron4(K[i]), len(K), rng)
    V = np.array([(n @ kron4(J)).conj().reshape(-1) for n in N])            # invariant under conj(g)^8
    V /= np.linalg.norm(V, axis=1)[:, None]
    n = len(V)
    print(f"{n} invariant tensors, Gram error {abs(V.conj() @ V.T - np.eye(n)).max():.0e} [{time.time() - t0:.0f} s]", flush=True)
    goal = turn(two_steane(), u.T) / 2                                       # sites and logical carry conj(u)^dag
    C = CovariantCodes("s7f", 0, 7)
    F, starts = C.conditions(3), []
    from swiftbot.experiments.pure_codes import swap_forms
    F = np.concatenate([F, swap_forms(C)])
    for s in range(40):
        c, res, _ = C.solve(F, 1, seed=1000 + s)
        if res < 1e-11:
            starts.append((V.conj() @ np.tensordot(c, C.V, axes=(0, 0)).ravel()) / 2)
        if len(starts) == 6:
            break
    c1 = V.conj() @ goal.ravel()
    print("norm of the two-Steane code in this space", np.linalg.norm(c1), "2.A7 codes", [round(np.linalg.norm(s), 12) for s in starts], f"[{time.time() - t0:.0f} s]", flush=True)
    T = commutant(lambda i: np.kron(np.kron(K[i], K[i]), K[i]).conj(), len(K), rng)
    herm = np.concatenate([T + T.conj().transpose(0, 2, 1), 1j * (T - T.conj().transpose(0, 2, 1))])
    herm -= np.trace(herm, axis1=1, axis2=2)[:, None, None] * np.eye(64) / 64
    _, sv, v = np.linalg.svd(np.concatenate([herm.real, herm.imag], 2).reshape(len(herm), -1), full_matrices=False)
    v = v[sv > 1e-8].reshape(-1, 64, 128)
    herm = v[:, :, :64] + 1j * v[:, :, 64:]
    print(len(herm), "conditions per pair of sites", flush=True)
    forms, W = [], V.reshape((n,) + (4,) * 8)
    for p in itertools.combinations(range(1, 8), 2):
        Y = np.moveaxis(W, (1, p[0] + 1, p[1] + 1), (1, 2, 3)).reshape(n, 64, 1024)
        for h in herm:
            forms.append(Y.conj().reshape(n, -1) @ np.tensordot(Y, h, axes=(1, 1)).transpose(0, 2, 1).reshape(n, -1).T)
        print(f"  pair {p} [{time.time() - t0:.0f} s]", flush=True)
    forms = np.array(forms)
    q, sv, v = np.linalg.svd(np.concatenate([forms.real, forms.imag], 2).reshape(len(forms), -1), full_matrices=False)
    r = int((sv > 1e-9).sum())
    v = v[:r].reshape(r, n, 2 * n)
    np.savez_compressed(out, V=V.astype(np.complex128), forms=v[:, :, :n] + 1j * v[:, :, n:], goal=c1, starts=np.array(starts))
    print(f"{2 * n} real unknowns, {r} independent conditions [{time.time() - t0:.0f} s]")


class Quadrics:
    """Unit vectors x with x^T Q_k x = 0."""

    def __init__(self, forms):
        R, I = forms.real, forms.imag
        self.Q = np.concatenate([np.concatenate([R, -I], 2), np.concatenate([I, R], 2)], 1)
        self.Q = (self.Q + self.Q.transpose(0, 2, 1)) / 2

    def eval(self, x):
        g = self.Q @ x
        return np.append(g @ x, x @ x - 1), np.vstack([2 * g, 2 * x])

    def correct(self, x, steps=12, cut=1e-5):
        for _ in range(steps):
            r, J = self.eval(x)
            _, w, v = np.linalg.svd(J, full_matrices=True)
            k = int((w > cut).sum())
            e = abs(r).max()
            if e < 1e-13:
                break
            x = x - np.linalg.pinv(J, rcond=cut / w[0]) @ r
        return x, e, v[k:].T, w[k - 1]                              # x, error, tangent space, smallest nonzero singular value


def blow_up(P, base, near, label):
    """Follow d in x = base + s d from near to s = 0, as in switch_blowup.py."""
    J0 = P.eval(base)[1]
    U, w, _ = np.linalg.svd(J0, full_matrices=False)
    R = U[:, w > 1e-6]
    d = near - base
    s0 = np.linalg.norm(d)
    d, first, flats, worst = d / s0, d / s0, [], 0.0
    for s in s0 * np.append(np.linspace(1, 0.05, 20), [0.02, 0]):
        for _ in range(12):
            q = np.append((P.Q @ d) @ d, d @ d)
            DQ = np.vstack([2 * (P.Q @ d), 2 * d])
            pr = lambda M: M - (1 - s) * (R @ (R.T @ M))
            G, A = J0 @ d + pr(q), J0 + pr(DQ)
            sv = np.linalg.svd(A, compute_uv=False)
            if abs(G).max() < 1e-12:
                break
            d = d - np.linalg.pinv(A, rcond=1e-7) @ G
        worst = max(worst, abs(G).max())
        flats.append((len(d) - int((sv > 1e-7 * sv[0]).sum()), float(sv[sv > 1e-7 * sv[0]].min())))
    print(f"  {label}: base has {len(base) - R.shape[1]} flat directions; from s = {s0:.4f} to 0: error <= {worst:.0e}, flat directions "
          f"{sorted({f for f, _ in flats})}, smallest nonzero singular value {min(v for _, v in flats):.1e}, |d| {np.linalg.norm(d):.4f}, "
          f"direction changed by {np.linalg.norm(d - first):.3f}", flush=True)


def walk(file, seed, sec=50.0, top=0.05):
    t0, z, rng = time.time(), np.load(file), np.random.default_rng(seed)
    P, real = Quadrics(z["forms"]), lambda c: np.concatenate([c.real, c.imag])
    a, g = z["starts"][seed % len(z["starts"])], z["goal"]
    g = g * np.exp(1j * np.angle(np.vdot(g, a)))
    a, goal = real(a), real(g)
    print(f"{len(a)} real unknowns, {len(P.Q)} conditions; residuals start {abs(P.eval(a)[0]).max():.0e}, goal {abs(P.eval(goal)[0]).max():.0e}")
    x, e, Q, gap = P.correct(a)
    start = x
    print(f"flat directions: start {Q.shape[1]} (gap {gap:.1e}), goal {P.correct(goal)[2].shape[1]}; distance {np.linalg.norm(goal - x):.3f}", flush=True)
    h, k, bend, turn_, near = min(0.02, top), 0, 0.0, 1.0, None
    while time.time() - t0 < sec:
        d = goal - x
        t = Q @ (Q.T @ d)
        dist, move = np.linalg.norm(d), np.linalg.norm(t)
        if dist < 0.02 or move < 1e-4 * dist:
            break
        new = None
        while h > 1e-6:
            step = min(h, move)
            y, e, Qn, gap = P.correct(x + t * step / move)
            off = np.linalg.norm(y - x - t * step / move) / step
            if e < 1e-11 and off < 0.5 and np.linalg.norm(goal - y) < dist:
                new = y
                break
            h /= 2
        if new is None:
            break
        if near is None:
            near = new
        if Qn.shape[1] == Q.shape[1]:
            turn_ = min(turn_, np.linalg.svd(Q.T @ Qn, compute_uv=False)[-1])
        else:
            print(f"  step {k + 1}: flat directions {Q.shape[1]} -> {Qn.shape[1]}", flush=True)
        x, Q, k, bend, h = new, Qn, k + 1, max(bend, off), min(1.3 * h, top)
        if k % 40 == 0:
            print(f"  step {k}: distance {np.linalg.norm(goal - x):.4f}, tangent part {move / dist:.3f}, step {h:.4f}, {Q.shape[1]} flat, gap {gap:.1e}, "
                  f"correction/step <= {bend:.2f}, tangent cosine >= {turn_:.2f} [{time.time() - t0:.0f} s]", flush=True)
    dist = np.linalg.norm(goal - x)
    print(f"stopped after {k} steps: distance {dist:.4f}, tangent part {move / dist:.1e}, step {h:.1e}, correction/step <= {bend:.2f}, "
          f"tangent cosine >= {turn_:.2f} [{time.time() - t0:.0f} s]", flush=True)
    if near is not None and dist < 0.1:
        blow_up(P, start, near, "2.A7 end")
        blow_up(P, goal, x, "two-Steane end")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    else:
        walk(sys.argv[2], int(sys.argv[3]), *map(float, sys.argv[4:]))
