"""Gate savings from the exact distances: how many reference gates reach the accuracy
that n gates of another set reach. Uses sweep_runs/exact and sweep_runs/exact_long."""
import json
from pathlib import Path

import numpy as np

HANK = Path(__file__).resolve().parents[2]


def load():
    out = {}
    for sub in ("exact", "exact_long"):
        for p in sorted((HANK / "sweep_runs" / sub).glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            z = np.load(p)
            k = str(z["set"])
            if k not in out or z["best"].shape[1] > out[k]["best"].shape[1]:
                out[k] = {x: z[x] for x in z.files}
    return out


def log_distance(z):
    """Mean over targets of log(best distance with at most n gates)."""
    return np.log(np.minimum.accumulate(z["best"], axis=1)).mean(0)


def reference_gates(ref, y):
    """Number of reference gates, interpolated, giving mean log distance y."""
    r = log_distance(ref)
    return float(np.interp(-y, -r, np.arange(len(r)))) if r[-1] <= y <= r[0] else np.nan


def growth(k):
    """Cosets gained per gate, from sweep_runs/growth (largest n reached there)."""
    group, name = k.split("/", 1)
    if name.startswith("haar"):
        return {"S648": 216, "S168": 168}[group]
    x = json.loads((HANK / f"sweep_runs/growth/d{3 if group[0] == 'S' else 4}_{group}.json").read_text())[name]
    return (x if isinstance(x, dict) else x[0])["next"]


def main() -> None:
    D, rng = load(), np.random.default_rng(0)
    for ref, d in (("S648/HV(1,1,0)", 3), ("clifford2/CS", 4), ("clifford2/Tx1", 4)):
        for k, z in D.items():
            if len(z["gate"]) != d or k == ref:
                continue
            m = min(len(z["best"]), len(D[ref]["best"]))
            row = []
            for n in range(1, z["best"].shape[1]):
                f = lambda i: reference_gates({"best": D[ref]["best"][i]}, log_distance({"best": z["best"][i]})[n]) / n
                boot = [f(rng.integers(m, size=m)) for _ in range(200)]
                row.append(f"n={n}: {f(np.arange(m)):.2f}+-{np.std(boot):.2f}")
            print(f"{ref:15s} per gate of {k:16s} ({m} targets)  " + "  ".join(row))
        print()
    # counting law: distance ~ (number of operations)^(-1/dim), dim = d^2 - 1, so
    # log distance falls by log(r) / dim per gate, r the measured growth per gate
    for d in (3, 4):
        for k, z in sorted(D.items()):
            if len(z["gate"]) != d or z["best"].shape[1] < 3:
                continue
            y = np.log(np.minimum.accumulate(z["best"], axis=1))
            n = y.shape[1] - 1
            s = (y[:, 1] - y[:, n]) / (n - 1)
            print(f"d={d} {k:16s} n=1..{n}: fall per gate {s.mean():.3f}+-{s.std() / len(s)**.5:.3f}, "
                  f"counting law {np.log(growth(k)) / (d * d - 1):.3f}")


if __name__ == "__main__":
    main()
