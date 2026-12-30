"""Non-Clifford gates in one lattice gauge simulation: T alone against T plus one new gate.

    python -m swiftbot.experiments.lgt_cost

Input: published primitive costs A + B log2(1/eps) (arXiv:2612.19261, Tab. of pure-gauge costs and hopping costs; Sigma(216x3) from
arXiv:2611.08161). Every rotation there costs 1.15 log2(1/eps) + 9.2 T (repeat-until-success), so B/1.15 is the number of rotations and the
rest of A are T gates from Toffolis, which stay T whatever gate is added.
Benchmark of those papers: Kogut-Susskind, d = 3, 10^3 sites, 50 steps, one flavour, total synthesis error 1e-8 shared by all rotations.
Rotation cost of the other gates: exact ancilla-free minimal counts at eps = 1e-2..1e-4 (tab_gate_counts), continued linearly in
log(1/eps) to the required 1e-15..1e-17. That is an extrapolation, and none of them has a worked-out repeat-until-success method.
"""
import functools
import math

from swiftbot.experiments import hopping, kinetic, multiply, phase_gate, phase_gate_more, trace_gate

D, SITES, STEPS, EPS = 3, 1000, 50, 1e-8
LINKS = D * SITES * STEPS
SLOPE, CONST = 1.15, 9.2
# group: N, then (A, B) for multiplication, inversion, trace, Fourier transform, kinetic phase, staggered hopping
G = {
    "Q8": (2, 7, 7, (73.6, 9.2), (14, 0), (73.6, 9.2), (609.2, 64.4)),
    "BT": (2, 154, 28, (101.2, 12.65), (98, 48.3), (294.4, 36.8), (1071.6, 101.2)),
    "BO": (2, 392, 112, (350, 4.6), (216, 48.3), (588.8, 73.6), (2295.6, 193.2)),
    "Delta(27)": (3, 186, 76, (148.8, 4.45), (358.6, 43.7), (588.8, 73.6), (2647.6, 193.2)),
    "Delta(54)": (3, 196, 90, (1177.6, 147.2), (587, 46), (1177.6, 147.2), (5562.4, 312.8)),
    "Sigma(36x3)": (3, 308, 119, (378, 8.05), (1110.6, 55.2), (2355.2, 294.4), (13464.8, 441.6)),
    "Sigma(72x3)": (3, 1120, 637, (1414, 8.05), (5416.4, 71.3), (4710.4, 588.8), (18884.8, 441.6)),
    "Sigma(216x3)": (3, 2548, 2065, (30924, 17.25), (13597.2, 489.9), (330, 11.5), (58544, 897)),
}
PUBLISHED = {"Q8": (7.6e8, 2.6e9), "BT": (2.3e9, 5.3e9), "BO": (3.9e9, 9.7e9), "Delta(27)": (3.7e9, 9.6e9), "Delta(54)": (7.2e9, 1.8e10),
             "Sigma(36x3)": (1.0e10, 2.7e10), "Sigma(72x3)": (1.6e10, 3.6e10), "Sigma(216x3)": (3.7e10, 8.7e10)}
# ancilla-free counts for general angles at 1e-2, 1e-3, 1e-4
COUNTS = {"T": (17.3, 27.5, 38.4), "sqrt(T)": (7.7, 13.2, 18.2), "P(2pi/9)": (7.5, 12.5, 17.1), "T24": (4.6, 6.9, 9.1)}


def per_link(name, matter, grouped=False):
    """(A, B) per link and step; matter is None, 'S' or 'W'. The mass term is included per link. grouped: the new kinetic, trace and hopping circuits."""
    n, mul, inv, tr, ft, ph, hop = G[name]
    if grouped:
        ph, tr, hop, mul = new_gates(name)
        ft, inv = (0, 0), 0
    out = []
    for i in (0, 1):
        c = 2 * ft[i] + ph[i] + (D - 1) * (tr[i] / 2 + (3 * mul + 3 * inv if i == 0 else 0))
        one = (CONST, SLOPE)[i]
        comp = 2 * math.ceil(D / 2)
        if matter == "S":
            c += hop[i] + n * one / D
        if matter == "W":
            c += comp * (hop[i] + (4 * n if i == 0 else 0)) + comp * n * one / D
        out.append(c)
    return out


GROUPED = tuple(G)


@functools.lru_cache(None)
def new_gates(name):
    """(A, B) of the whole kinetic step (kinetic.py, no separate Fourier transform), the grouped trace gate, the hopping term of hopping.py and the
    T count of one multiplication (multiply.py; no inversions are needed, see loops.py)."""
    more = {k: phase_gate.cost(phase_gate_more.compute(*k)) for k in phase_gate_more.GATES}
    trace = more[name, "trace"] if (name, "trace") in more else phase_gate.cost(trace_gate.compute(name))
    return kinetic.cost(name)[0], trace, hopping.cost(name), multiply.cost(name)[0]


def improved(name):
    """(A, B) per link and step, pure gauge, new circuits, for the O(a^2)-improved Hamiltonian of arXiv:2203.02823 at its classical couplings (no bent
    loops): d - 1 rectangles per link (one trace gate and 10 multiplications each) and one two-link term (one kinetic step, 2 multiplications) on top."""
    ph, tr, _, mul = new_gates(name)
    a, b = per_link(name, None, True)
    return a + (D - 1) * (tr[0] + 10 * mul) + ph[0] + 2 * mul, b + (D - 1) * tr[1] + ph[1]


def total(a, b):
    return LINKS * (a + b * math.log2(LINKS * b / SLOPE / EPS))


def shares(name, matter, grouped=False):
    """Total T of the benchmark and the fraction spent in each primitive; 'tunable' = rotations whose angle depends on g and the step."""
    n, mul, inv, tr, ft, ph, hop = G[name]
    turn = ph[1]
    if grouped:
        ph, tr, hop, mul = new_gates(name)
        ft, inv, turn = (0, 0), 0, kinetic.cost(name)[1][1]
    a, b = per_link(name, matter, grouped)
    bits = math.log2(LINKS * b / SLOPE / EPS)
    tot, one = a + b * bits, CONST / SLOPE + bits
    s = {"multiply+invert": 3 * (D - 1) * (mul + inv), "Fourier": 2 * (ft[0] + ft[1] * bits), "phase" if not grouped else "kinetic": ph[0] + ph[1] * bits,
         "trace": (D - 1) / 2 * (tr[0] + tr[1] * bits)}
    s["matter"] = tot - sum(s.values())
    s["tunable"] = (turn + (D - 1) / 2 * tr[1]) * one
    return tot * LINKS, {k: v / tot for k, v in s.items()}


def rotation(gate, eps):
    c = COUNTS[gate]
    return c[2] + (c[2] - c[0]) / 2 * (-math.log10(eps) - 4)


def constant_missing():
    """Entries whose A is too small to contain 9.2 T per rotation, or is an exact multiple of 7 (Toffolis only)."""
    for name, (n, mul, inv, tr, ft, ph, hop) in G.items():
        for what, (a, b) in (("trace", tr), ("Fourier", ft), ("phase", ph), ("hopping", hop)):
            r, rest = b / SLOPE, a - CONST * b / SLOPE
            if abs(r - round(r)) > 1e-6 or rest < -1e-6 or (b and a % 7 == 0):
                print(f"  check {name} {what}: {a} + {b} log2: {r:.2f} rotations, {rest:.1f} T left after 9.2 T each")


# mixed qutrit-qubit circuits of arXiv:2611.08161: (T_(3), two-level qutrit rotations, exact qubit T, qubit R_Z, entanglers)
MIXED = {
    "Sigma(216x3)": dict(inv=(636, 0, 7, 0, 90), mul=(3169, 0, 3, 0, 200), ft=(471, 212, 2566, 28, 399), tr=(0, 0, 0, 264, 108),
                         ph=(0, 0, 238, 10, 12)),
    # Sigma(72x3): multiplication is the paper's inner block (gated on y_h, so an upper bound), inversion the inner stages of its
    # cost note, Fourier transform the levels up to X. Trace: the all-qubit circuit is used as a stand-in. Kinetic phase:
    # phase_gate.py, 10 Toffolis and 4 qubit R_Z, with the four qutrit value tests [p=1], [p=2], [q=0], [r=0] as 8 mixed entanglers.
    "Sigma(72x3)": dict(inv=(441, 0, 7, 0, 69), mul=(2974, 0, 3, 0, 179), ft=(294, 36, 716, 0, 126), tr=(0, 0, 1414, 7, 0),
                        ph=(0, 0, 70, 4, 8)),
}


def qutrit(name):
    n = dict(inv=3 * (D - 1), mul=3 * (D - 1), ft=2, tr=(D - 1) / 2, ph=1)
    t3, rot, tq, rz, ent = (sum(n[k] * MIXED[name][k][i] for k in n) for i in range(5))
    print(f"\n{name}, qutrit-qubit, pure gauge, per link and step: {t3:.0f} T_(3), {rot:.0f} two-level rotations, {tq:.0f} T, {rz:.0f} qubit R_Z, "
          f"{ent:.0f} entanglers")
    nat, syn = EPS / (LINKS * (rot + rz)), EPS / (LINKS * (t3 + rot + rz))
    r = lambda e: 3.2 + 5.139 * math.log(1 / e, 3)
    qt = lambda e: tq + rz * (SLOPE * math.log2(1 / e) + CONST)
    print(f"  R only:      {LINKS * (t3 + rot) * r(syn):.1e} R + {LINKS * qt(syn):.1e} T")
    for g, fall in (("T_(3) alone", 0.223), ("T_(3) and U_S", math.log(62) / 8)):
        c = math.log(1 / nat) / fall                              # counting law, extrapolated
        print(f"  {g:13s}: {LINKS * t3:.1e} exact T_(3) + {LINKS * rot * c:.1e} for two-level rotations ({c:.0f} each) + {LINKS * qt(nat):.1e} T "
              f"= {LINKS * (t3 + rot * c + qt(nat)):.1e}")
    for label, new in (("published kinetic phase", False), ("new circuits", True))[:2 if name in GROUPED else 1]:
        a, b = per_link(name, None, new)
        e = EPS / (LINKS * b / SLOPE)
        print(f"  all-qubit, {label}: {LINKS * (a + b * math.log2(1 / e)):.1e} T")


def main() -> None:
    print("Entries in the published table to check:")
    constant_missing()
    for matter, title in ((None, "pure gauge"), ("S", "staggered"), ("W", "Wilson")):
        print(f"\n{title}: total T with the published synthesis; factor = that total over the total with the new gate added (Toffolis stay T)")
        for name in G:
            a, b = per_link(name, matter)
            rot = b / SLOPE
            eps = EPS / (rot * LINKS)
            tof = a - CONST * rot
            t = SLOPE * math.log2(1 / eps) + CONST
            tot = tof + rot * t
            pub = f" (published {PUBLISHED[name]['SW'.index(matter)]:.1e})" if matter else ""
            print(f"  {name:13s} {tot * LINKS:.1e} T{pub}, rotations {rot * t / tot:4.0%} of it, {t:.0f} T each | "
                  + ", ".join(f"{g} {tot / (tof + rot * rotation(g, eps)):.2f}" for g in list(COUNTS)[1:])
                  + f" | against ancilla-free T: " + ", ".join(f"{(tof + rot * rotation('T', eps)) / (tof + rot * rotation(g, eps)):.2f}" for g in list(COUNTS)[1:]))
    print("\nFactor from one new gate when all new circuits are used")
    for matter in (None, "S", "W"):
        for name in GROUPED:
            a, b = per_link(name, matter, True)
            rot = b / SLOPE
            eps = EPS / (rot * LINKS)
            tof, t = a - CONST * rot, SLOPE * math.log2(1 / eps) + CONST
            print(f"  {str(matter):4s} {name:13s} " + ", ".join(f"{g} {(tof + rot * t) / (tof + rot * rotation(g, eps)):.2f}" for g in list(COUNTS)[1:]))
    print("\nShare of each primitive (matter = hopping and mass; tunable = phase and trace rotations, hopping counted as fixed)")
    for matter in (None, "S"):
        for name in G:
            for new in (False, True)[:2 if name in GROUPED else 1]:
                tot, sh = shares(name, matter, new)
                print(f"  {'staggered ' if matter else 'pure gauge'} {name:13s}{' new' if new else '':14s} {tot:.2e} T | "
                      + ", ".join(f"{k} {v:.0%}" for k, v in sh.items()) + f" -> aligning g and step gains at most {1 / (1 - sh['tunable']):.2f}x")
    print("\nPure gauge, new circuits: Kogut-Susskind and improved Hamiltonian (Sigma(216x3) improved, published: 6.8e10)")
    for name in G:
        x, y = total(*per_link(name, None, True)), total(*improved(name))
        print(f"  {name:13s} {x:.1e} {y:.1e} ({y / x:.1f}x)")
    for name in MIXED:
        qutrit(name)


if __name__ == "__main__":
    main()
