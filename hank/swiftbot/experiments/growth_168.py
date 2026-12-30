"""Growth in distinct operations per gate on Sigma(168), in two natural frames.

Sigma(168) has no Pauli subgroup, so the named gates have no preferred orientation. Frames:
"z7", the stored basis (seven diagonal elements and the cyclic shift), and "s4", where an
S4 subgroup consists of signed permutation matrices.

    PYTHONPATH=. python swiftbot/experiments/growth_168.py
"""
import json
import sys
from pathlib import Path

import numpy as np

from swiftbot.lq.panels import get_panel
from swiftbot.tools.coset_growth import CosetGrowth
from swiftbot.tools.covariant_codes import lift
from swiftbot.tools.generators import generators

GATES = ["HV(1,1,0)", "U_S", "P(2pi/9)", "P(pi/9)", "P(pi/18)", "P(2pi/5)", "P(pi/4)", "haar000"]


def s4_frame() -> np.ndarray:
    """V with V^dag Sigma(168) V containing the 24 signed permutation matrices of det 1."""
    G = lift("S168")
    inv = [g for g in G if abs(np.trace(g) + 1) < 1e-9]           # involutions, eigenvalues 1,-1,-1
    com = lambda a, b: np.abs(a @ b - b @ a).max() < 1e-9
    same = lambda a, b: np.abs(a - b).max() < 1e-9
    a = inv[0]
    for b in inv[1:]:
        if not com(a, b):
            continue
        W = np.array([np.linalg.eigh((g + g.conj().T) / 2)[1][:, -1] for g in (a, b, a @ b)]).T
        for c in G:                                              # an order-3 element permuting the axes
            M = W.conj().T @ c @ W
            if abs(np.trace(c)) < 1e-9 and abs(abs(M[1, 0] * M[2, 1] * M[0, 2]) - 1) < 1e-9:
                V = W @ np.diag([1, M[1, 0], M[2, 1] * M[1, 0]])
                P = V.conj().T @ G @ V
                mono = [x for x in P if ((np.abs(x) > 1e-9).sum() == 3) and np.abs(x.imag).max() < 1e-9]
                if len(mono) == 24:
                    return V
    raise RuntimeError("no frame found")


def main() -> None:
    panel, V, out = dict(get_panel("d3_main")), s4_frame(), {}
    cap = float(sys.argv[1]) if len(sys.argv) > 1 else 5e4
    for frame, W in (("z7", np.eye(3)), ("s4", V)):
        for n in GATES if frame == "z7" else GATES[:-1]:
            c = CosetGrowth(generators("S168"), W @ panel[n] @ W.conj().T)
            while c.counts[-1] * c.m <= cap and len(c.counts) < 30:
                c.extend()
            r, e = c.next_growth(300)
            out[f"{n}@{frame}"] = dict(m=c.m, levels=c.counts, next=r, err=e)
            print(f"{frame} {n:10s} m={c.m:4d} {c.counts} next {r:.1f}+-{e:.1f}  law per gate {np.log(r) / 8:.3f}", flush=True)
    p = Path(__file__).resolve().parents[2] / "sweep_runs/growth/d3_S168.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
