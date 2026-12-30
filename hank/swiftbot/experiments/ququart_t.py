"""Third-level (T-type) diagonal gates of the single-ququart Z_4 Clifford group.

    PYTHONPATH=. python swiftbot/experiments/ququart_t.py list
    PYTHONPATH=. python swiftbot/experiments/ququart_t.py GROUP CLASS [MAX_PRODUCTS]

GROUP is Z4 (the 768-element ququart Clifford group), clifford2, sp43 or s7f.
"""
import json
import sys
from pathlib import Path

import numpy as np

from swiftbot.tools.coset_growth import CosetGrowth
from swiftbot.tools.generators import _keys, _su, generators, projective_closure
from swiftbot.tools.qco_reduced import delta_by_weight, delta_of_t
from swiftbot.tools.trace_bound import trace_bound

HANK = Path(__file__).resolve().parents[2]
X = np.roll(np.eye(4), 1, 0).astype(complex)                        # |k> -> |k+1>
Z = np.diag([1, 1j, -1, -1j])
F = np.array([[1j ** (a * b) for b in range(4)] for a in range(4)]) / 2
S = np.diag([np.exp(1j * np.pi / 4 * k * k) for k in range(4)])
Z4 = [X, Z, F, S]
keys = lambda Ms: _keys(np.array([_su(M) for M in Ms]))


def third_level() -> list[np.ndarray]:
    """One gate per class C D C of the diagonal D with D X D^dag Clifford, D not Clifford.
    D X D^dag X^dag = diag(D_k / D_{k-1}) must be a diagonal Clifford element, whose
    entries, times a fourth root fixed by the product being 1, give D back."""
    G = projective_closure(Z4)
    C = set(keys(G))
    diag = [np.diag(g) for g in G if np.abs(g - np.diag(np.diag(g))).max() < 1e-9]
    found = {}
    for q in diag:
        for r in range(4):
            lam = np.prod(q) ** (-0.25) * 1j**r
            D = np.diag(np.cumprod(np.concatenate([[1], lam * q[1:]])))
            assert keys([D @ X @ D.conj().T])[0] in C
            found.setdefault(keys([D])[0], D)
    reps, seen = [], set()
    left = np.array(G)
    for k, D in found.items():
        if k in C or k in seen:
            continue
        reps.append(D)
        DG = keys(left @ D)                          # c D, then right cosets through C D C
        cos = {}
        for M, kk in zip(left @ D, DG):
            cos.setdefault(kk, M)
        for k2, E in found.items():
            if k2 not in seen and any(x in C for x in keys(np.einsum("nji,jk->nik", (left @ D).conj(), E))):
                seen.add(k2)
    print(f"Z4 Clifford group {len(G)}, diagonal Clifford {len(diag)}, third-level diagonal {len(found)}, "
          f"non-Clifford {sum(k not in C for k in found)}, classes {len(reps)}")
    return reps


def main() -> None:
    reps = third_level()
    if sys.argv[1] == "list":
        C2 = projective_closure(generators("clifford2"))
        K2 = set(keys(C2))
        P = [np.kron(A, B) for A, B in ((np.array([[0, 1], [1, 0]]), np.eye(2)), (np.eye(2), np.array([[0, 1], [1, 0]])))]
        for i, D in enumerate(reps):
            ph = np.angle(np.diag(D)) / (2 * np.pi)
            print(i, "phases/turn", np.round((ph - ph[0]) % 1, 5), "|tr|^2 %.4f" % abs(np.trace(D)) ** 2,
                  "| two-qubit Clifford:", keys([D])[0] in K2,
                  "| two-qubit third level:", all(k in K2 for k in keys([D @ p @ D.conj().T for p in P])))
        return
    group, i = sys.argv[1], sys.argv[2]
    cap = float(sys.argv[3]) if len(sys.argv) > 3 else 1e5
    gens = Z4 if group == "Z4" else generators(group)
    g = {"P": np.diag([np.exp(0.7j), 1, 1, 1]), "T1": np.kron(np.diag([1, np.exp(0.25j * np.pi)]), np.eye(2))}.get(i)
    g = reps[int(i)] if g is None else g
    V = np.load(HANK / f"sweep_runs/d4_aligned/al4_{group}.npz") if group in ("sp43", "s7f") else {"c0": [np.eye(4)]}
    V = np.concatenate([V[k] for k in V if k != "overlap"])
    out, ms = {}, set()
    for k, v in enumerate(V):                        # one copy for each different first step
        h = _su(v.conj().T @ g @ v)
        c = CosetGrowth(gens, h)
        if c.m in ms or c.m == 1:
            continue
        ms.add(c.m)
        while c.counts[-1] * c.m <= cap and len(c.counts) < 25:
            c.extend()
        r, e = c.next_growth(300)
        w, x = delta_by_weight(gens, [h], 3)
        d = float(delta_of_t(w, x, 3)[0])
        out[k] = dict(m=c.m, levels=c.counts, next=r, err=e, delta3=d, limit3=trace_bound(h, 3)[0])
        print(f"{group} gate {i} copy {k}: m={c.m} {c.counts[-4:]} last {c.counts[-1] / c.counts[-2]:.2f} "
              f"next {r:.2f}+-{e:.2f} delta(3) {d:.4f} limit {out[k]['limit3']:.4f}", flush=True)
    (HANK / f"sweep_runs/growth/ququart_{group}_{i}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
