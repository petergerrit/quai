"""Distance-3 codes with extra symmetry under permuting sites, as candidates for closed forms.

    python -m swiftbot.experiments.symmetric_codes GROUP A B [STARTS] [pure]

"pure" adds the condition that all two-site marginals are maximally mixed (pure_codes.py).

For every subgroup K of S_A x S_B (up to conjugacy, from GAP) and every linear character of
K, the encoders on which K acts by that character form a small space; the distance-3
conditions are solved there. The smallest spaces with a solution are the candidates.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from swiftbot.tools.covariant_codes import CovariantCodes

RUNS = Path(__file__).resolve().parents[2] / "sweep_runs"
GAP = """
f := function(a,b) local G,c,g,i;
 G := Group(Concatenation(GeneratorsOfGroup(SymmetricGroup([1..a])), GeneratorsOfGroup(SymmetricGroup([a+1..a+b])), [()]));
 for c in ConjugacyClassesSubgroups(G) do g := Representative(c);
  if Size(g) > 1 then Print(Size(g), "|", List(SmallGeneratingSet(g), x -> List([1..a+b], i -> i^x)), "\\n"); fi; od; end;;
SizeScreen([4000,24]);; f(%d,%d); QUIT;
"""


def subgroups(a, b):
    r = subprocess.run(["gap", "-q"], input=GAP % (a, b), capture_output=True, text=True, timeout=600)
    out = []
    for line in r.stdout.splitlines():
        if "|" in line:
            o, g = line.split("|")
            out.append((int(o), [np.array(x) - 1 for x in json.loads(g)]))
    return sorted(out, key=lambda x: -x[0])


def joint_eigenspaces(Ms):
    """Subspaces on which every matrix acts as a scalar: [(eigenvalues, orthonormal basis)]."""
    spaces = [((), np.eye(len(Ms[0]), dtype=complex))]
    for M in Ms:
        lam = np.linalg.eigvals(M)
        lam = lam[np.unique(np.round(np.angle(lam) / (2 * np.pi) * 5040).astype(int) % 5040, return_index=True)[1]]
        new = []
        for tag, Q in spaces:
            for z in lam:
                s, v = np.linalg.svd(M @ Q - z * Q, full_matrices=True)[1:]
                s = np.append(s, np.zeros(Q.shape[1] - len(s)))
                N = v[s < 1e-8].conj().T
                if N.shape[1]:
                    new.append((tag + (complex(z),), Q @ N))
        spaces = new
    return spaces


def main() -> None:
    pure = sys.argv[-1] == "pure"
    group, (a, b, *rest) = sys.argv[1], map(int, sys.argv[2:len(sys.argv) - pure])
    starts, t0 = rest[0] if rest else 30, time.time()
    C = CovariantCodes(group, a, b)
    F, n, d, m = C.conditions(3), a + b, C.d, C.size
    if pure:
        from swiftbot.experiments.pure_codes import swap_forms
        F = np.concatenate([F, swap_forms(C)])
        group += "_pure"
    print(f"{group} {a}+{b}: {m} encoders, {len(F)} equations [{time.time() - t0:.0f} s]", flush=True)
    V = C.V.reshape((m, d) + (d,) * n)
    cache = {}

    def perm(g):
        k = tuple(g)
        if k not in cache:
            W = np.transpose(V, (0, 1) + tuple(int(x) + 2 for x in g)).reshape(m, -1)
            cache[k] = V.reshape(m, -1).conj() @ W.T / d
        return cache[k]
    found, tried = [], 0
    for order, gens in subgroups(a, b):
        for tag, Q in joint_eigenspaces([perm(g) for g in gens]):
            k = Q.shape[1]
            if k > 14 or any(f["dim"] < k and f["order"] >= order for f in found):
                continue
            tried += 1
            G = np.einsum("ai,kab,bj->kij", Q.conj(), F, Q, optimize=True)
            c, res, deficit = C.solve(G, 1 if k == 1 else starts)
            if res < 1e-11:
                x = Q @ c
                chk = C.check(x)
                bad = max(chk.values())
                found.append(dict(order=order, dim=k, deficit=deficit, worst=float(bad),
                                  gens=[g.tolist() for g in gens], characters=[[z.real, z.imag] for z in tag]))
                print(f"FOUND symmetry order {order}, {k} encoders, violation {bad:.0e}, generators "
                      f"{[(g + 1).tolist() for g in gens]} characters {np.round(tag, 3)} [{time.time() - t0:.0f} s]", flush=True)
                out = RUNS / "symmetric_codes"
                out.mkdir(exist_ok=True)
                stem = f"{group}_{a}_{b}_o{order}_k{k}_{len(found)}"
                np.savez_compressed(out / f"{stem}.npz", encoder=x, space=Q, coefficients=c,
                                    logical=np.tensordot(x, C.V, axes=(0, 0)) if d**n < 1e5 else 0)
                (out / f"{group}_{a}_{b}.json").write_text(json.dumps(found, indent=1))
    print(f"done: {tried} spaces tried, {len(found)} with a code [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
