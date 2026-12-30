"""Entanglement infidelity of a distance-3 code under independent depolarising noise.

    python -m swiftbot.experiments.code_errors CODE [P ...]

CODE is a file in sweep_runs/codes (without .npz), or "five" / "seven" for the stabiliser
codes [[5,1,3]]_3 and [[7,1,3]]_3. Each site is replaced by the maximally mixed state with
probability p. Recovery is the Petz (transpose) map, whose infidelity is at most about
twice the optimum; it is a fixed matrix, not an efficient decoder. Everything is exact up
to rounding, and `lost` bounds what the eigenvalue cut-off can change.
"""
import json
import sys
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[2] / "sweep_runs"
P_LIST = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3]


def pauli_code(rows, n, d=3):
    """Code space of a stabiliser group given as rows (x | z); K = d expected."""
    w = np.exp(2j * np.pi / d)
    idx = np.array(list(product(range(d), repeat=n)))
    place = d ** np.arange(n)[::-1]
    rng = np.random.default_rng(0)
    v = rng.normal(size=(d, d**n)) + 1j * rng.normal(size=(d, d**n))
    for x, z in rows:
        to = ((idx + x) % d) @ place
        ph = w ** (idx @ z % d)
        # fix the phase so that the operator has order d and eigenvalue 1 (d odd)
        ph = ph * w ** (-((d + 1) // 2) * -(np.dot(x, z)) % d)
        out = v.copy()
        u = v
        for _ in range(d - 1):
            y = np.zeros_like(u)
            y[:, to] = u * ph
            u = y
            out = out + u
        v = out / d
    return np.linalg.qr(v.T)[0].T


def five():
    r = []
    for k in range(4):
        x, z = np.zeros(5, int), np.zeros(5, int)
        x[k], z[(k + 1) % 5], z[(k + 2) % 5], x[(k + 3) % 5] = 1, 1, 2, 2
        r.append((x, z))
    return pauli_code(r, 5)


def seven():
    """CSS code: X checks H, Z checks H diag(s) with signs s. The columns of H are seven
    different points of the projective plane, so no error of weight 1 or 2 commutes with it."""
    pts = [v for v in product(range(3), repeat=3) if any(v) and next(x for x in v if x) == 1]
    signs = np.array(list(product((1, 2), repeat=7)))
    for c in combinations(pts, 7):
        H = np.array(c).T
        pairs = np.array([H[i] * H[j] for i in range(3) for j in range(i, 3)])
        ok = ~(signs @ pairs.T % 3).any(1)
        if ok.any():
            o, s = np.zeros(7, int), signs[ok][0]
            return pauli_code([(h, o) for h in H] + [(o, h * s % 3) for h in H], 7)
    raise RuntimeError("no such code")


def load(name):
    if name in ("five", "seven"):
        return {"five": five, "seven": seven}[name]()
    return np.load(RUNS / f"codes/{name}.npz")["logical"]


def depolarise(X, p, d, n):
    for k in range(n):
        T = X.reshape(d**k, d, d ** (n - k - 1), d**k, d, d ** (n - k - 1))
        m = np.einsum("aibcid->abcd", T) / d
        T = (1 - p) * T
        for i in range(d):
            T[:, i, :, :, i, :] += p * m
        X = T.reshape(d**n, d**n)
    return X


def infidelity(L, p):
    K, D = L.shape
    n = round(np.log(D) / np.log(K))
    S = {(i, j): depolarise(np.outer(L[i], L[j].conj()), p, K, n) / K for i in range(K) for j in range(i, K)}
    w, U = np.linalg.eigh(sum(S[i, i] for i in range(K)))
    keep = w > 1e-12
    R = (U[:, keep] * w[keep] ** -0.25)                # B = R R^dag with B = N(rho)^(-1/2)
    F = 0.0
    for (i, j), s in S.items():
        F += (1 if i == j else 2) * np.linalg.norm(R.conj().T @ s @ R) ** 2
    return 1 - F / K, float(w[~keep].clip(0).sum())


def main() -> None:
    name, ps = sys.argv[1], [float(x) for x in sys.argv[2:]] or P_LIST
    L, out, t0 = load(name), [], time.time()
    assert np.abs(L.conj() @ L.T - np.eye(len(L))).max() < 1e-9
    d = len(L)
    for p in ps:
        e, lost = infidelity(L, p)
        bare = p * (1 - 1 / d**2)
        out.append(dict(p=p, infidelity=e, bare=bare, lost=lost))
        print(f"{name} p={p:.0e} infidelity {e:.3e} bare {bare:.3e} ratio {e / bare:.3f} "
              f"coefficient/p^2 {e / p**2:.2f} lost {lost:.0e} [{time.time() - t0:.0f} s]", flush=True)
        (RUNS / "code_errors").mkdir(exist_ok=True)
        (RUNS / f"code_errors/{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
