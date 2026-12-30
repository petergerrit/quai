"""Growth in distinct operations per extension gate at d=3.

    PYTHONPATH=. python swiftbot/experiments/growth_d3.py GROUP [MAX_PRODUCTS]
"""
import json
import sys
from pathlib import Path

from swiftbot.lq.panels import get_panel
from swiftbot.tools.coset_growth import CosetGrowth
from swiftbot.tools.generators import generators

GATES = ["HV(1,1,0)", "HV(1,1,1)", "HV(1,1,2)", "U_S", "P(2pi/9)", "P(pi/9)", "P(pi/18)", "P(2pi/5)", "P(pi/4)", "haar000"]


def main() -> None:
    group, cap = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2e5
    main_, al, out = dict(get_panel("d3_main")), dict(get_panel("s1080_aligned")), {}
    for n in GATES:
        # the usual gates on Sigma(360x3) need an aligned copy; U_S depends on which
        ks = range(6) if group == "S1080" and n == "U_S" else [0]
        for k in ks:
            g = al[f"{n}@{k}"] if group == "S1080" and not n.startswith("haar") else main_[n]
            c = CosetGrowth(generators(group), g)
            while c.counts[-1] * c.m <= cap and len(c.counts) < 30:
                c.extend()
            r, e = c.next_growth(400)
            tag = f"{n}@{k}" if len(ks) > 1 else n
            out[tag] = dict(m=c.m, levels=c.counts, next=r, err=e)
            print(f"{group} {tag:12s} m={c.m:4d} {c.counts[-4:]} last {c.counts[-1] / c.counts[-2]:.2f} next {r:.2f}+-{e:.2f}", flush=True)
    p = Path(__file__).resolve().parents[2] / f"sweep_runs/growth/d3_{group}.json"
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
