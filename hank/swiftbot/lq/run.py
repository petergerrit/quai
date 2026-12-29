"""Resumable batch runner for the reduced QCO kernel.

One item is (group, panel, weight) and produces one .npz, written atomically, so
a killed job loses only the items in flight and a rerun skips finished ones.

    python -m swiftbot.lq.run plan  MANIFEST  GROUP:PANEL:T [GROUP:PANEL:T ...]
    python -m swiftbot.lq.run work  MANIFEST OUT [--cores N] [--mem-gb M]
                                    [--hours H] [--shard I/N]
    python -m swiftbot.lq.run status MANIFEST OUT
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

HANK = Path(__file__).resolve().parents[2]


def item_name(it: dict) -> str:
    w = "-".join(map(str, it["weight"]))
    return f"{it['group']}__{it['panel'].replace(':', '_')}__{w}.npz"


def mem_gb(dim: int) -> float:
    """Peak of one item: about ten dense complex dim x dim matrices."""
    return 0.4 + 10 * 16 * dim**2 / 1e9


def threads(dim: int) -> int:
    """One thread per item gives the best throughput on a full LQ1 node (40
    copies at dimension 1331: 61 s, against 2 x 38 s and 4 x 28 s for 2 and 4
    threads). More only so the largest items fit well inside an 8 h job."""
    return 1 if dim < 5500 else 4 if dim < 8000 else 10


def plan(manifest: Path, specs: list[str]) -> None:
    from swiftbot.tools.generators import CATALOGUE
    from swiftbot.tools.qco_reduced import design_weights, weight_dim
    items = []
    for s in specs:
        group, rest = s.split(":", 1)
        panel, t = rest.rsplit(":", 1)
        for w in design_weights(CATALOGUE[group].d, int(t)):
            items.append({"group": group, "panel": panel, "weight": w, "dim": weight_dim(w)})
    unique = {item_name(i): i for i in items}
    items = sorted(unique.values(), key=lambda i: -i["dim"])
    manifest.write_text("".join(json.dumps(i) + "\n" for i in items))
    print(f"{len(items)} items, largest dimension {items[0]['dim']}")


def load(manifest: Path) -> list[dict]:
    return [json.loads(x) for x in manifest.read_text().splitlines() if x]


def run_item(it: dict, out: Path) -> None:
    import numpy as np
    from swiftbot.lq.panels import get_panel
    from swiftbot.tools.generators import generators
    from swiftbot.tools.qco_reduced import AdaptedBasis, Irrep
    t0 = time.time()
    names, mats = zip(*get_panel(it["panel"]))
    basis = AdaptedBasis(Irrep(it["weight"]), generators(it["group"]))
    t1 = time.time()
    norms = np.array([basis.norm(m if m.ndim == 3 else m[None]) for m in mats])
    if not np.all((norms >= 0) & (norms <= 1 + 1e-9)):
        raise RuntimeError(f"norm outside [0, 1] for {it}")
    tmp = out / f".{item_name(it)}.{os.getpid()}.tmp"
    with tmp.open("wb") as f:
        np.savez(f, names=np.array(names), norms=norms, weight=np.array(it["weight"]),
                 group=it["group"], panel=it["panel"], dim=it["dim"],
                 blocks=np.array(basis.blocks), residual=basis.residual,
                 seconds=np.array([t1 - t0, time.time() - t1]),
                 rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    tmp.rename(out / item_name(it))


def work(manifest: Path, out: Path, cores: int, mem: float, hours: float,
         shard: tuple[int, int]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in load(manifest)[shard[0]::shard[1]] if not (out / item_name(i)).exists()]
    print(f"{len(todo)} items to do on {cores} cores, {mem:.0f} GB", flush=True)
    stop, running, failed = time.time() + 3600 * hours, [], 0
    while todo or running:
        for r in [r for r in running if r[0].poll() is not None]:
            running.remove(r)
            if r[0].returncode:
                failed += 1
                print(f"FAILED ({r[0].returncode}): {r[1]}", flush=True)
        if time.time() > stop:
            for p, *_ in running:
                p.terminate()
            for p, *_ in running:
                p.wait()
            print(f"time limit: {len(running)} interrupted, {len(todo)} not started", flush=True)
            return 3
        free_c = cores - sum(r[2] for r in running)
        free_m = mem - sum(r[3] for r in running)
        for it in todo:                              # largest that fits first
            c, m = min(threads(it["dim"]), cores), mem_gb(it["dim"])
            if c <= free_c and (m <= free_m or not running):
                env = dict(os.environ, **{k: str(c) for k in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
                p = subprocess.Popen([sys.executable, "-m", "swiftbot.lq.run", "item",
                                      json.dumps(it), str(out)], cwd=HANK, env=env)
                running.append((p, it, c, m))
                todo.remove(it)
                break
        else:
            time.sleep(0.2)
    print(f"done, {failed} failed", flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "work", "item", "status"))
    ap.add_argument("manifest")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--mem-gb", type=float, default=170)
    ap.add_argument("--hours", type=float, default=7.7)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(Path(a.manifest), a.rest)
    elif a.cmd == "item":
        run_item(json.loads(a.manifest), Path(a.rest[0]))
    elif a.cmd == "status":
        its = load(Path(a.manifest))
        n = sum((Path(a.rest[0]) / item_name(i)).exists() for i in its)
        print(f"{n}/{len(its)} items finished")
    else:
        i, n = map(int, a.shard.split("/"))
        return work(Path(a.manifest).resolve(), Path(a.rest[0]).resolve(), a.cores,
                    a.mem_gb, a.hours, (i, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
