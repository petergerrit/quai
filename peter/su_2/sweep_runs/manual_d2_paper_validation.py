"""Reproduce Table II (tab:d2_validation) from the paper at t=50.

Runs Clifford + P(π/4) and reports Q_T ≈ 51.91 (matching the Slowik et al.
reference value of ≈52).

Takes ~1-2 minutes on a single workstation for the single-shot evaluation.
"""
import sys
import math
from pathlib import Path

# Add the peter/utils directory to the Python path so swiftbot can be imported
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

from swiftbot.stages import s3_efficiency as s3
from swiftbot.supervisor import ExtensionSpec
from swiftbot.kb.cache import Cache


if __name__ == "__main__":
    spec = ExtensionSpec(
        kind="angle",
        params={"theta": math.pi / 4},
        rationale="P(π/4) canonical (paper Table II)",
    )
    
    db_path = Path("sweep_runs/d2_validation.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    with Cache(db_path, run_id="d2-paper-validation") as cache:
        recs = s3.evaluate_extension(
            spec, "clifford", t=50, sample_size=1,
            cache=cache, timeout_s=1800, verbose=False,
        )
        r = recs[0]
        print(f"Clifford + P(π/4): Q_T = {r.qt:.4f}  δ = {r.delta:.4f}")
        print("(Expected: Q_T ≈ 51.91 from paper Table II)")
