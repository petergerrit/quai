"""Exact smallest distance at n extension gates for Haar-random targets, d = 3 and 4.

    python -m swiftbot.experiments.exact_counts "GROUP/GATE" OUT [--targets 60]
        [--pairs 2e11] [--cores 40]

Raises n until the number of products per target exceeds --pairs. Only g itself is
used, as in the growth tables; `inverse_free` says whether g^-1 is in C g C, in
which case allowing the inverse changes nothing.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from swiftbot.lq.panels import get_panel, haar
from swiftbot.tools.coset_growth import CosetGrowth, _distinct
from swiftbot.tools.exact_search import ExactSearch, split
from swiftbot.tools.generators import _su, generators

from scipy.spatial import cKDTree

S = None


def gate(group: str, name: str) -> np.ndarray:
    """The gate in the frame of the stored group; at d = 4 the aligned copy that
    reaches the most cosets with one gate."""
    d = 3 if group.startswith("S") else 4
    if group == "S1080" and not name.startswith("haar"):
        return dict(get_panel("s1080_aligned"))[name if "@" in name else name + "@0"]
    if group == "S168" and "@" in name:                      # frame "z7" (stored), "s4" or "generic"
        from swiftbot.experiments.growth_168 import s4_frame
        name, frame = name.split("@")
        V = {"z7": lambda: np.eye(3), "s4": s4_frame, "generic": lambda: haar(3, 1, 7)[0]}[frame]()
        return _su(V @ dict(get_panel("d3_main"))[name] @ V.conj().T)
    if d == 3:
        return dict(get_panel("d3_main"))[name]
    from swiftbot.experiments.ququart_all import T4, frames
    from swiftbot.tools.coset_growth import first_step
    from swiftbot.tools.generators import projective_closure
    g = T4 if name == "T4" else dict(get_panel("d4_main"))[name]
    if name.startswith("haar"):
        return g
    G, best = projective_closure(generators(group)), (0, None)
    for V in frames(group)[:60]:
        h = _su(V.conj().T @ g @ V)
        m = first_step(G, h)
        if m > best[0]:
            best = (m, h)
    return best[1]


def _one(job):
    U, n, part = job
    return S.best(U, n, part)


def main() -> None:
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("out", type=Path)
    ap.add_argument("--targets", type=int, default=60)
    ap.add_argument("--pairs", type=float, default=2e11)
    ap.add_argument("--store", type=float, default=2.5e7, help="largest stored B c list")
    ap.add_argument("--cores", type=int, default=40)
    a = ap.parse_args()
    group, name = a.set.split("/", 1)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / (a.set.replace("/", "__").replace("(", "").replace(")", "") + ".npz")
    g = gate(group, name)
    c = CosetGrowth(generators(group), g)
    inv = _distinct(np.concatenate([c.keys[1], c.key(c.back)]))
    free = len(inv) == c.m
    # grow while a level is cheap to hold as B c, up to the level the budget can use
    while True:
        r = c.next_growth(200)[0]
        k, N = c.counts[-1] * r, len(c.G)
        if k * N > a.store:
            if k * c.counts[-1] * N <= a.pairs:      # as a left factor only
                c.extend()
            break
        c.extend()
    S = ExactSearch(c)
    U = haar(len(g), a.targets, 2027)
    print(a.set, "cosets", c.counts, "group", len(c.G), "inverse free", free, flush=True)
    best, pairs, n = [], [], 0
    while n <= 2 * (len(c.counts) - 1) and S.pairs(n) <= a.pairs:
        t0, b = time.time(), split(c.counts, n)[1]
        S.right(b)
        k = a.cores if S.pairs(n) > 1e8 else 1
        with Pool(a.cores) as p:
            x = np.array(p.map(_one, [(u, n, (i, k)) for u in U for i in range(k)], chunksize=1))
        best.append(x.reshape(len(U), k).min(1))
        pairs.append(S.pairs(n))
        S._right = {k_: v for k_, v in S._right.items() if k_ >= b}
        print(f"n={n} pairs {pairs[-1]:.2e} median distance {np.median(best[-1]):.4f} "
              f"[{time.time() - t0:.0f} s]", flush=True)
        n += 1
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, set=a.set, best=np.array(best).T, pairs=pairs, counts=c.counts,
                 order=len(c.G), inverse_free=free, gate=g)
        tmp.rename(f)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
