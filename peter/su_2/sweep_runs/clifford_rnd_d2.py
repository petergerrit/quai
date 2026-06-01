import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))

from swiftbot.stages import s3_efficiency as s3
from swiftbot.supervisor import ExtensionSpec
from swiftbot.kb.cache import Cache

spec = ExtensionSpec(
    kind="rnd",
    params={"desc": "d2_validation_clifford"},
    rationale="Clifford + Haar-SU(2) (paper Table II)",
)

with Cache(Path("sweep_runs/d2_validation.db"), run_id="clifford-rnd") as cache:
    recs = s3.evaluate_extension(
        spec, "clifford", t=50, sample_size=20,
        cache=cache, timeout_s=1800, verbose=False,
    )
    qts = np.array([r.qt for r in recs if r.qt is not None])
    print(f"Clifford + rnd: best Q_T = {qts.min():.4f} (paper: 3.79)")
