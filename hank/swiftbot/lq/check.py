"""Checks for a new machine. `python -m swiftbot.lq.check NAME ARGS`

  refs OUT             known t=5 values, d=3 (runner output for *:d3_main:5)
  same OUT REFERENCE   runner output equals another machine's to 1e-10
  oldkernel            fixed old kernel vs reduced on one 729-dim representation
  bench GROUP PANEL WEIGHT  time and memory of one item, e.g. S1080 d3_main 10,10
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# t=5 deltas from the original kernel. HV labels are (z, gamma, eps).
REFS = {"HV(1,1,0)": dict(S216=.6764, S648=.6764, S1080=.6764),
        "HV(2,1,0)": dict(S216=.5000, S648=.5000, S1080=.5698),
        "U_S": dict(S108=.4488, S216=.2845, S648=.2845, S1080=.1948)}


def refs(out: str) -> None:
    from swiftbot.lq.results import collect, table
    res = collect(out)
    for ext, vals in REFS.items():
        for g, want in vals.items():
            got = next(r["delta"] for r in table(res, g, "d3_main", 5) if r["ext"] == ext)
            assert abs(got - want) < 6e-5, (ext, g, got, want)
            print(f"{g:6s} {ext:10s} {got:.4f} expected {want:.4f} ok")


def same(a: str, b: str) -> None:
    worst, n = 0.0, 0
    for p in sorted(Path(b).glob("*.npz")):
        x, y = np.load(Path(a) / p.name), np.load(p)
        assert list(x["names"]) == list(y["names"]), p.name
        worst, n = max(worst, float(np.abs(x["norms"] - y["norms"]).max())), n + 1
    assert n and worst < 1e-10, (n, worst)
    print(f"{n} files agree, largest difference {worst:.1e}")


def oldkernel() -> None:
    from swiftbot.lq.panels import haar
    from swiftbot.stages.s3_efficiency import _gates_path_for
    from swiftbot.tools import qco_reduced as Q
    from swiftbot.tools.generators import generators
    from swiftbot.tools.qco import read_norm_rows
    import scripts_optimized as S
    w, U = next(w for w in Q.design_weights(3, 8) if Q.weight_dim(w) == 729), haar(3, 1, 7)[0]
    tmp = Path(tempfile.mkdtemp())
    os.chdir(tmp)
    np.save("ext.npy", U)
    S.t_design_weights = lambda d, t: [w]
    t0 = time.time()
    S.sample_norms_optimized(1, "1", d=3, t=8, gates_path=str(_gates_path_for("S108", tmp)),
                             fixed_gate_matrix="ext.npy", pi_cache_dir=str(tmp / "pi"))
    f, = [p for p in tmp.glob("qcoG*.txt") if not p.stem.endswith("-gates")]
    old, = read_norm_rows(f)[1][0]
    t1 = time.time()
    new = Q.AdaptedBasis(Q.Irrep(w), generators("S108")).norm(U[None])
    print(f"weight {w}: old {old:.12f} ({t1 - t0:.0f} s) reduced {new:.12f} ({time.time() - t1:.1f} s)")
    assert abs(old - new) < 1e-10


def bench(group: str, panel: str, weight: str) -> None:
    from swiftbot.lq.run import item_name, run_item
    from swiftbot.tools.qco_reduced import weight_dim
    w = [int(x) for x in weight.split(",")]
    it = {"group": group, "panel": panel, "weight": w, "dim": weight_dim(w)}
    out = Path(tempfile.mkdtemp())
    run_item(it, out)
    z = np.load(out / item_name(it))
    print(f"BENCH {group} dim {it['dim']} threads {os.environ.get('OMP_NUM_THREADS')} "
          f"basis {z['seconds'][0]:.1f} s, {len(z['norms'])} extensions "
          f"{z['seconds'][1]:.1f} s, {float(z['rss_gb']):.2f} GB, residual {float(z['residual']):.0e}",
          flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
