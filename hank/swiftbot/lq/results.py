"""Collect runner output into delta(t), Q_T and the Kesten-McKay floor."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from swiftbot.lq.panels import get_panel
from swiftbot.tools.generators import CATALOGUE, orbit_size
from swiftbot.tools.qco import compute_qt, q_opt
from swiftbot.tools.qco_reduced import delta_of_t


def collect(out: str | Path) -> dict[tuple[str, str], tuple]:
    """{(group, panel): (extension names, weights, norms[weight, extension])}, from a folder of runner output or a file written by pack()"""
    if str(out).endswith(".npz"):
        z = np.load(out)
        return {tuple(k.split("|")): (tuple(z[f"names{i}"]), [tuple(int(x) for x in w) for w in z[f"weights{i}"]], z[f"norms{i}"].astype(float))
                for i, k in enumerate(z["keys"])}
    rows = defaultdict(list)
    for p in sorted(Path(out).glob("*.npz")):
        z = np.load(p)
        rows[str(z["group"]), str(z["panel"])].append(
            (tuple(int(x) for x in z["weight"]), z["norms"], tuple(z["names"])))
    res = {}
    for k, v in rows.items():
        if len({x[2] for x in v}) != 1:
            raise ValueError(f"{k}: files disagree on the extension list")
        res[k] = (v[0][2], [x[0] for x in v], np.array([x[1] for x in v]))
    return res


def pack(folder: str | Path, path: str | Path) -> None:
    """All results of a folder in one file. Panels with thousands of random extensions are stored in single precision (1e-7 relative)."""
    res, data = collect(folder), {}
    for i, (names, weights, norms) in enumerate(res.values()):
        data |= {f"names{i}": np.array(names), f"weights{i}": np.array(weights), f"norms{i}": norms.astype(np.float32) if len(names) > 1000 else norms}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, keys=np.array(["|".join(k) for k in res]), **data)


def table(res: dict, group: str, panel: str, t: int) -> list[dict]:
    """One row per extension; raises if any representation up to t is missing.

    `order` is |C/Z(C)| and sets Q_T and the floor. `orbit` is the number of
    distinct channels c g c^-1, smaller when g commutes with part of C (None for
    a set-valued extension).
    """
    names, weights, norms = res[group, panel]
    n = CATALOGUE[group].order
    gates = dict(get_panel(panel))
    return [{"group": group, "ext": str(e), "t": t, "delta": float(x), "order": n,
             "orbit": orbit_size(group, gates[str(e)]) if gates[str(e)].ndim == 2 else None,
             "Q_T": compute_qt(x, n), "Q_opt": q_opt(n)}
            for e, x in zip(names, delta_of_t(weights, norms, t))]
