"""Search for a code with a transversal group and save it.

    python -m swiftbot.experiments.find_code GROUP A B DISTANCE [SIZE] [STARTS]

A sites carry the defining representation and B its conjugate. The file holds the
logical states as rows of `logical`, sites in order, first site most significant.
"""
import sys
from pathlib import Path

import numpy as np

from swiftbot.tools.covariant_codes import CovariantCodes


def main() -> None:
    group, (a, b, dist, *rest) = sys.argv[1], map(int, sys.argv[2:])
    C = CovariantCodes(group, a, b, rest[0] if rest else None)
    F = C.conditions(dist)
    c, res, deficit = C.solve(F, rest[1] if len(rest) > 1 else 20)
    chk = C.check(c)
    print(group, (a, b), "distance", dist, "encoders", C.multiplicity, "used", C.size,
          "equations", len(F), "residual %.1e" % res, "rank deficit", deficit, {k: float("%.1e" % v) for k, v in chk.items()})
    if res < 1e-11:
        p = Path(__file__).resolve().parents[2] / f"sweep_runs/codes/{group}_{a}_{b}_d{dist}.npz"
        np.savez_compressed(p, logical=np.tensordot(c, C.V, axes=(0, 0)), group=group, a=a, b=b, distance=dist)


if __name__ == "__main__":
    main()
