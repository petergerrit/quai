"""The native ququart T gate and three qubit-style gates on all 18 d=4 groups, in copies
that sit inside the aligned two-qubit Clifford, Sp(4,3) or 2.A7 groups.

    PYTHONPATH=. python swiftbot/experiments/ququart_all.py GROUP [MAX_PRODUCTS]
"""
import json
import sys
from pathlib import Path

import numpy as np

from swiftbot.lq.panels import d4_main
from swiftbot.tools.coset_growth import CosetGrowth, first_step
from swiftbot.tools.generators import _su, generators, projective_closure

HANK = Path(__file__).resolve().parents[2]
# T4: |k> -> exp(2 pi i f_k) |k>, f = (0, 3, 12, 15)/16, from ququart_t.py;
# as two qubits this is S^-1 (x) P(3 pi/8), i.e. sqrt(T) on one qubit up to Clifford gates
T4 = _su(np.diag(np.exp(2j * np.pi * np.array([0, 3, 12, 15]) / 16)))
PARENT = {"s60": "clifford2", "s120x42": "clifford2", "s360x4": "clifford2",
          "s60x4": "s7f", "s168x4": "s7f", "s120x41": "sp43", "s720x4": "sp43"}


def frames(g):
    """V with V G V^dag the aligned copies of a large group."""
    if g not in ("sp43", "s7f"):
        return [np.eye(4)]
    z = np.load(HANK / f"sweep_runs/d4_aligned/al4_{g}.npz")
    return list(np.concatenate([z[k] for k in z if k != "overlap"]))


def spectrum(G):
    return tuple(sorted(np.abs(np.trace(G, axis1=1, axis2=2)).round(4)))


def copies(group, rng, n):
    """(generators, V): aligned copies, V G V^dag, of the group."""
    if group not in PARENT:
        gens = generators(group)
        if group in ("sp43", "s7f"):
            return [(gens, v) for v in frames(group)]
        C = projective_closure(generators("clifford2"))
        return [(gens, C[i]) for i in ([0] if group == "clifford2" else rng.integers(len(C), size=n))]
    P, want = projective_closure(generators(PARENT[group])), spectrum(projective_closure(generators(group)))
    while True:
        a, b = P[rng.integers(len(P), size=2)]
        try:
            H = projective_closure([a, b], cap=len(want) + 1)
        except Exception:
            continue
        if len(H) == len(want) and spectrum(H) == want:
            break
    fs = frames(PARENT[group])
    return [([a, b], fs[rng.integers(len(fs))] @ P[rng.integers(len(P))]) for _ in range(n)]


def main() -> None:
    group, cap = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3e4
    named = dict(d4_main())
    gates = {"T4": T4, "Tx1": named["Tx1"], "CS": named["CS"], "P(pi/4)": named["P(pi/4)"]}
    cs, out = copies(group, np.random.default_rng(3), 40), {}
    G = projective_closure(cs[0][0])
    for name, g in gates.items():
        kinds = {}
        for gens, V in cs:
            h = _su(V.conj().T @ g @ V)
            kinds.setdefault(first_step(G, h), h)
        res = []
        for m, h in sorted(kinds.items(), reverse=True)[:3]:
            if m == 1:
                continue
            c = CosetGrowth(cs[0][0], h)
            while c.counts[-1] and c.counts[-1] * c.m <= cap and len(c.counts) < 20:
                c.extend()
            r, e = c.next_growth(150) if c.counts[-1] else (0.0, 0.0)
            res.append(dict(m=m, levels=c.counts, next=r, err=e))
        out[name] = res
        print(f"{group:9s} {len(G):6d} {name:8s} " + "; ".join(
            f"m={o['m']} depth {len(o['levels']) - 1} next {o['next']:.1f}+-{o['err']:.1f}" for o in res), flush=True)
    (HANK / f"sweep_runs/growth/d4_{group}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
