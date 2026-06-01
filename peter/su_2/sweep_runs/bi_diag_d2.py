import sys
import math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

import numpy as np
from swiftbot.stages import s3_efficiency as s3
from swiftbot.supervisor import ExtensionSpec
from swiftbot.kb.cache import Cache

# P_opt for BI (d=2, |C|=120)
P_OPT_BI = 2.81

# Angles from paper Table III (tab:bi_diag)
ANGLES = {
    "pi/4 (canonical T)": math.pi / 4,
    "pi/8": math.pi / 8,
    "2pi/9 (DSA target)": 2 * math.pi / 9,
    "pi/9": math.pi / 9,
    "pi/18": math.pi / 18,
    "2pi/5": 2 * math.pi / 5,
}

with Cache(Path("sweep_runs/bi_diag_d2.db"), run_id="bi-diag-t10") as cache:
    print("BI (|C|=120) with P(theta) at t=10, single-shot. P_opt = 2.81")
    print()
    print(f"{'theta':<24} {'delta':>10} {'Q_T':>10} {'Q_T/P_opt':>12}")
    print("-" * 60)

    for label, theta in ANGLES.items():
        spec = ExtensionSpec(
            kind="angle",
            params={"theta": theta},
            rationale=f"BI diag panel: {label}",
        )
        recs = s3.evaluate_extension(
            spec, "BI", t=10, sample_size=1,
            cache=cache, timeout_s=1800, verbose=False,
        )
        r = recs[0]
        qt_over_popt = r.qt / P_OPT_BI if r.qt else float('nan')
        print(f"{label:<24} {r.delta:>10.3f} {r.qt:>10.2f} {qt_over_popt:>12.2f}")
