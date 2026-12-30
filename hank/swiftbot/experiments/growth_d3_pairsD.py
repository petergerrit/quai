"""Best single D gate and best pair of D gates (signed ninth-root diagonals) on the
qutrit Clifford group or Sigma(360x3). Gates in one class C D C count as the same gate.

    PYTHONPATH=. python swiftbot/experiments/growth_d3_pairsD.py {S648|S1080}
"""
import json
import sys
from itertools import combinations
from math import log
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from swiftbot.lq.panels import haar, s1080_alignments
from swiftbot.tools.coset_growth import CosetGrowth, _distinct
from swiftbot.tools.generators import _keys, _su, generators, projective_closure


def main() -> None:
    group = sys.argv[1]
    V = s1080_alignments()[0] if group == "S1080" else np.eye(3)
    gens, G = generators(group), projective_closure(generators(group))
    keys = lambda Ms: _keys(np.array([_su(M) for M in Ms]))
    inside, cliff = set(keys(G)), set(keys(projective_closure(generators("S648"))))
    c = CosetGrowth(gens, haar(3, 1, 1)[0])                 # only for its fingerprint
    c0 = (c.levels[0], c.keys[0])
    z = np.exp(2j * np.pi * np.arange(18) / 18)
    E = [(0, a, b) for a in range(18) for b in range(18)]
    raw = [np.diag([1, z[a], z[b]]) for _, a, b in E]
    D = np.array([_su(V @ M @ V.conj().T) for M in raw])
    use = [i for i, k in enumerate(keys(D)) if k not in inside]
    use.sort(key=lambda i: (sum(e not in (0, 9) for e in E[i]), E[i]))
    own, free, classes = c.key(D[use]), np.ones(len(use), bool), []
    for n, i in enumerate(use):
        if free[n]:
            S = G @ D[i]
            K = c.key(S)
            j = _distinct(K)
            same = free & (cKDTree(K[j]).query(own)[0] < 1e-9)
            free &= ~same
            B = G @ D[i].conj().T
            classes.append(dict(exp=E[i], n=int(same.sum()), step=S[j], back=B[_distinct(c.key(B))],
                                clifford=keys([raw[i]])[0] in cliff))
    print(group, len(use), "gates in", len(classes), "classes, sizes m",
          sorted(len(x["step"]) for x in classes), flush=True)

    def growth(sel, cap, samples):
        c.step, c.back = (np.concatenate([x[k] for x in sel]) for k in ("step", "back"))
        c.m, c.levels, c.keys = len(c.step), [c0[0], c.step], [c0[1], c.key(c.step)]
        while c.counts[-1] and c.counts[-1] * c.m <= cap:
            c.extend()
        r, e = c.next_growth(samples) if c.counts[-1] else (0.0, 0.0)
        return dict(gates=[x["exp"] for x in sel], clifford=[x["clifford"] for x in sel], m=c.m,
                    levels=c.counts, next=r, err=e, saving=log(r) / log(6) if r > 1 else 0.0)
    cap = 3e4 if group == "S648" else 1e3
    out, top = {}, 6 if group == "S648" else 4
    for k in (1, 2):
        # growth never exceeds the first step, so small first steps can be skipped
        sets = sorted(combinations(classes, k), key=lambda s: -sum(len(x["step"]) for x in s))
        rows, total = [], len(sets)
        for s in sets:
            if rows and group == "S1080" and sum(len(x["step"]) for x in s) < max(r["next"] for r in rows) * 0.97:
                break
            rows.append(growth(s, cap, 100 if group == "S648" else 40))
        rows.sort(key=lambda r: -r["next"])
        rows[:top] = sorted((growth([x for x in classes if x["exp"] in r["gates"]], cap, 600) for r in rows[:top]),
                          key=lambda r: -r["next"])
        out[k] = rows
        print(f"{k} gate(s): {len(rows)} of {total} choices run; worst {rows[-1]['next']:.1f}, median {rows[len(rows) // 2]['next']:.1f}")
        for r in rows[:4]:
            print("  ", r["gates"], "Clifford" if any(r["clifford"]) else "", f"levels {r['levels']} next {r['next']:.1f}+-{r['err']:.1f} saving {r['saving']:.2f}", flush=True)
        best = [r for r in rows if not any(r["clifford"])][0]
        print("   best without Clifford diagonals", best["gates"], f"{best['next']:.1f}+-{best['err']:.1f} saving {best['saving']:.2f}", flush=True)
    p = Path(__file__).resolve().parents[2] / f"sweep_runs/growth/d3_pairsD_{group}.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
