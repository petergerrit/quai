"""The literature's qutrit R and D gates: R = diag(1, 1, -1) and D(a, b, c) =
diag(+-xi^a, +-xi^b, +-xi^c), xi = exp(2 pi i / 9). One representative per class C D C.

    PYTHONPATH=. python swiftbot/experiments/growth_d3_DR.py GROUP [MAX_PRODUCTS]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from swiftbot.lq.panels import haar, s1080_alignments
from swiftbot.tools.coset_growth import CosetGrowth, first_step
from swiftbot.tools.generators import _keys, _su, generators, projective_closure
from swiftbot.tools.trace_bound import trace_bound
from swiftbot.tools.qco_reduced import delta_by_weight, delta_of_t


def main() -> None:
    group, cap = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5e4
    C3 = projective_closure(generators("S648"))
    K = lambda Ms: _keys(np.array([_su(M) for M in Ms]))
    ck = set(K(C3))
    z = np.exp(2j * np.pi * np.arange(18) / 18)
    D = {k: M for M in (np.diag([1, a, b]) for a in z for b in z) for k in K([M])}
    exps = {k: tuple(int(round(np.angle(x) / (2 * np.pi / 18))) % 18 for x in np.diag(M)) for k, M in D.items()}
    todo = {k: M for k, M in D.items() if k not in ck}
    # diagonal gates in one class of the qutrit Clifford group: E^-1 c D Clifford for some c
    order = sorted(todo, key=lambda k: (sum(e not in (0, 9) for e in exps[k]), exps[k]))
    mats = np.array([todo[k] for k in order])
    fp = CosetGrowth(generators("S648"), haar(3, 1, 1)[0])      # fingerprints of cosets U C
    own, reps, free = fp.key(mats), [], np.ones(len(order), bool)
    for i, k in enumerate(order):
        if free[i]:                                 # cosets D C inside C mats[i] C
            same = free & (cKDTree(fp.key(C3 @ mats[i])).query(own)[0] < 1e-9)
            free &= ~same
            reps.append((exps[k], int(same.sum()), mats[i]))
    V = s1080_alignments()[0] if group == "S1080" else np.eye(3)
    gens, out = generators(group), {}
    print(group, "D set:", len(D), "modulo phase,", len(todo), "non-Clifford,", len(reps), "classes", flush=True)
    gs = [_su(V @ M @ V.conj().T) for _, _, M in reps]
    w, x = delta_by_weight(gens, gs, 5)
    delta = delta_of_t(w, x, 5)

    def grow(c):
        while c.counts[-1] and c.counts[-1] * c.m <= cap and len(c.counts) < 25:
            c.extend()
        r, s = c.next_growth(300) if c.counts[-1] else (0, 0)
        return dict(m=c.m, levels=c.counts, next=r, err=s)
    for (e, n, M), g, dl in zip(reps, gs, delta):
        name = "R" if e == (0, 0, 9) else "D"
        o = out[str(e)] = dict(name=name, members=n, delta5=float(dl), limit=trace_bound(g, 5)[0], **grow(CosetGrowth(gens, g)))
        print(f"{group} {name} exps/18 {e} ({n} in class) m={o['m']} {o['levels'][-3:]} next {o['next']:.2f}+-{o['err']:.2f} "
              f"delta(5) {dl:.4f} limit {o['limit']:.4f}", flush=True)
    if group == "S648":
        o = out["any D"] = grow(CosetGrowth.of_set(gens, gs))
        print(f"{group} any D gate m={o['m']} {o['levels'][-3:]} next {o['next']:.2f}+-{o['err']:.2f}", flush=True)
    (Path(__file__).resolve().parents[2] / f"sweep_runs/growth/d3_DR_{group}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
