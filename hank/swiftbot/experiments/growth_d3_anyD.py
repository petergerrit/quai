"""Growth when every step may use any gate of the qutrit D set (signed ninth-root
diagonals) that is not already in the base group.

    PYTHONPATH=. python swiftbot/experiments/growth_d3_anyD.py GROUP [COPY] [SAMPLES]
"""
import json
import sys
from math import log
from pathlib import Path

import numpy as np

from swiftbot.lq.panels import haar, s1080_alignments
from swiftbot.tools.coset_growth import CosetGrowth, _distinct
from swiftbot.tools.generators import _keys, _su, generators, projective_closure


def main() -> None:
    group, copy = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    V = s1080_alignments()[copy] if group == "S1080" else np.eye(3)
    gens = generators(group)
    c = CosetGrowth(gens, haar(3, 1, 1)[0])                 # only for its fingerprint
    inside = set(_keys(np.array([_su(g) for g in projective_closure(gens)])))
    z = np.exp(2j * np.pi * np.arange(18) / 18)
    D = np.array([_su(V @ np.diag([1, a, b]) @ V.conj().T) for a in z for b in z])
    D = D[[k not in inside for k in _keys(D)]]
    U = np.einsum("nij,mjk->nmik", c.G, D).reshape(-1, 3, 3)
    c.step = U[_distinct(c.key(U))]                         # the set is closed under inverses
    c.back, c.m = c.step, len(c.step)
    c.levels[1], c.keys[1] = c.step, c.key(c.step)
    if c.m**2 <= 5e4:
        c.extend()
    r, e = c.next_growth(samples)
    print(f"{group} copy {copy}: {len(D)} D gates, levels {c.counts}, next {r:.1f}+-{e:.1f}, "
          f"saving over Howard-Vala on the Clifford group {log(r) / log(6):.2f}", flush=True)
    p = Path(__file__).resolve().parents[2] / f"sweep_runs/growth/d3_anyD_{group}_{copy}.json"
    p.write_text(json.dumps(dict(gates=len(D), levels=c.counts, next=r, err=e), indent=1))


if __name__ == "__main__":
    main()
