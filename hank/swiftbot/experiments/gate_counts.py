"""Minimal extension-gate counts on the Sigma(36x3)/Sigma(72x3) target family.

    python -m swiftbot.experiments.gate_counts SET OUT [--theta 50] [--workers 1]

Replaces the ratio of mean distances at a capped search depth. A name ending in
"^k" charges one gate for any power of the extension.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from swiftbot.experiments.lamm_target_family import lamm_target_family
from swiftbot.lq.panels import d2_structured, haar
from swiftbot.tools.gate_count import GateSet, min_gate_counts
from swiftbot.tools.generators import _su

EPS = (1e-2, 1e-3, 1e-4)
SETS = {  # name: (base group, gate, any power costs one)
    "T": ("clifford", "P(pi/4)", False),
    "P(pi/8)": ("clifford", "P(pi/8)", False), "P(pi/8)^k": ("clifford", "P(pi/8)", True),
    "P(2pi/9)": ("clifford", "P(2pi/9)", False), "P(2pi/9)^k": ("clifford", "P(2pi/9)", True),
    "P(pi/9)": ("clifford", "P(pi/9)", False), "P(pi/18)": ("clifford", "P(pi/18)", False),
    "P(2pi/5)": ("clifford", "P(2pi/5)", False),
    "T24": ("clifford", "T24", False), "T12": ("hurwitz", "T12", False),
    "haar01538": ("clifford", "haar01538", False),
    "T60": ("BI", "T60", False), "BI+T12": ("BI", "T12", False),
}


def t60() -> np.ndarray:
    """Super-golden gate of the icosahedral group: rotation by pi about
    (1, 1, 2 + golden ratio), as in arXiv:2305.07023."""
    a = 2 + (1 + 5**0.5) / 2
    return _su(np.array([[a, 1 - 1j], [1 + 1j, -a]]))


def gate(name: str) -> np.ndarray:
    if name == "T60":
        return t60()
    return haar(2, 1539, 42)[1538] if name == "haar01538" else dict(d2_structured())[name]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=SETS)
    ap.add_argument("out", type=Path)
    ap.add_argument("--theta", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-level", type=int, default=5_000_000)
    ap.add_argument("--max-tree", type=int)
    ap.add_argument("--eps", type=float, nargs="+", default=EPS)
    a = ap.parse_args()
    t0 = time.time()
    base, g, powers = SETS[a.set]
    ts = lamm_target_family(n_theta=a.theta, variant="sigma72")
    n, best = min_gate_counts(GateSet(base, gate(g), powers), [t.matrix for t in ts], a.eps, 80,
                              workers=a.workers, max_level=a.max_level, max_tree=a.max_tree or a.max_level)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / (a.set.replace("/", "_") + ".npz")
    np.savez(f, set=a.set, eps=a.eps, labels=[t.label for t in ts],
             targets=np.array([t.matrix for t in ts]), counts=n, best=best)
    cont = np.array([t.label.startswith("cont") for t in ts])
    for j, e in enumerate(a.eps):
        for lab, m in (("discrete", ~cont), ("continuous", cont)):
            x = n[m, j]
            ok = x[x >= 0]
            print(f"{a.set:11s} eps {e:g} {lab:10s} {len(ok)}/{len(x)} solved, "
                  f"mean {ok.mean() if len(ok) else np.nan:.2f}, max {ok.max() if len(ok) else -1}, "
                  f"searched to n={best.shape[1] - 1}")
    print(f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
