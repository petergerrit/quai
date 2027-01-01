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
SIDE = round(SITES**(1 / D))                                                  # sites along one direction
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
    "Sigma(72x3)": (3, 1120, 637, (1414, 8.05), (5416.4, 71.3), (4710.4, 588.8), (18890.8, 441.6)),
    "Sigma(216x3)": (3, 2548, 2065, (30924, 17.25), (13597.2, 489.9), (330, 11.5), (58544, 897)),
}
PUBLISHED = {"Q8": (7.6e8, 2.6e9), "BT": (2.3e9, 5.3e9), "BO": (3.9e9, 9.7e9), "Delta(27)": (3.7e9, 9.6e9), "Delta(54)": (7.2e9, 1.8e10),
             "Sigma(36x3)": (1.0e10, 2.7e10), "Sigma(72x3)": (1.6e10, 3.6e10), "Sigma(216x3)": (3.7e10, 8.7e10)}
# ancilla-free counts for general angles at 1e-2, 1e-3, 1e-4
COUNTS = {"T": (17.3, 27.5, 38.4), "sqrt(T)": (7.7, 13.2, 18.2), "P(2pi/9)": (7.5, 12.5, 17.1), "T24": (4.6, 6.9, 9.1)}


def per_link(name, matter, grouped=False):
    """(A, B) per link and step; matter is None, 'S', 'W' or 'W1' (Wilson with r = 1, see pure_fermions.py: two hopping components, spin rotations
    shared by the two links of a site in one direction). The mass term is included per link. grouped: the new kinetic, trace and hopping circuits."""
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
        if matter == "W1":
            c += comp / 2 * (hop[i] + (4 * n if i == 0 else 0)) + comp * n * one / D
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


def published_qutrit(name):
    """the published mixed circuits for the pure gauge theory, two-level rotations by the counting law (T_(3) and U_S)"""
    n = dict(inv=3 * (D - 1), mul=3 * (D - 1), ft=2, tr=(D - 1) / 2, ph=1)
    t3, rot, tq, rz, ent = (sum(n[k] * MIXED[name][k][i] for k in n) for i in range(5))
    eps = EPS / (LINKS * (rot + rz))
    c = math.log(1 / eps) / (math.log(62) / 8)
    return LINKS * (t3 + rot * c + tq + rz * (SLOPE * math.log2(1 / eps) + CONST)), LINKS * ent


@functools.lru_cache(None)
def mixed_gates(name):
    """counts (T_(3), T with Toffolis, rotations, mixed entanglers) of the circuits of mixed.py"""
    from swiftbot.experiments import mixed
    out = {}
    for kind, (build, _, _) in mixed.STEPS.items():
        x = build(name, 0.7).tally()
        out[kind] = (x["T3"], x["T"], x["rot"], x["E"])
    return out


def per_link_mixed(name, matter):
    """the same four counts per link and step; matter None, 'S', 'W', 'W1' or 'I' (pure gauge, improved Hamiltonian)"""
    g, n = mixed_gates(name), 3
    c = [g["kinetic"][i] + (D - 1) / 2 * g["trace"][i] + 3 * (D - 1) * g["multiply"][i] for i in range(4)]
    comp = 2 * math.ceil(D / 2)
    if matter == "I": c = [x + (D - 1) * (g["trace"][i] + 10 * g["multiply"][i]) + g["kinetic"][i] + 2 * g["multiply"][i] for i, x in enumerate(c)]
    if matter == "S": c = [x + g["hopping"][i] + (n / D if i == 2 else 0) for i, x in enumerate(c)]
    if matter == "W": c = [x + comp * (g["hopping"][i] + (4 * n if i == 1 else n / D if i == 2 else 0)) for i, x in enumerate(c)]
    if matter == "W1": c = [x + comp / 2 * (g["hopping"][i] + (4 * n if i == 1 else 0)) + (comp * n / D if i == 2 else 0) for i, x in enumerate(c)]
    return c


@functools.lru_cache(None)
def pure_gates(name):
    """counts (T_(3), diagonal, other synthesised one-qutrit gates, R) of the circuits of pure_qutrit.py and pure_fermions.py"""
    from swiftbot.experiments import pure_fermions, pure_qutrit
    out = {}
    for kind, (build, _, _) in pure_qutrit.STEPS.items():
        x = build(name, 0.7).tally()
        out[kind] = (x["T3"], x["diag"], x["other"], 0)
    out["hopping"] = pure_fermions.gates(name, False)
    return out


def per_link_pure(name, matter):
    """the same counts per link and step; matter None, 'S', 'W1' or 'I'. Mass term: two modes at a time through the free sum a + b: 2 diagonal gates per site, Wilson 6.
    With fermions also the strings through other sites (strings.py), which are not Clifford for mode qutrits."""
    g = pure_gates(name)
    c = [g["kinetic"][i] + (D - 1) / 2 * g["trace"][i] + 3 * (D - 1) * g["multiply"][i] for i in range(4)]
    if matter == "I": c = [x + (D - 1) * (g["trace"][i] + 10 * g["multiply"][i]) + g["kinetic"][i] + 2 * g["multiply"][i] for i, x in enumerate(c)]
    if matter == "S": c = [x + g["hopping"][i] + (0, 2, 0, 0)[i] / D for i, x in enumerate(c)]
    if matter == "W1":
        from swiftbot.experiments import pure_fermions
        c = [x + y + z / D for x, y, z in zip(c, pure_fermions.gates(name, True), (0, 6, 0, 0))]
    if matter in ("S", "W1"):
        from swiftbot.experiments import strings
        t3, r = strings.extra(12 if matter == "W1" else 3, matter == "W1", SIDE, erase=True)
        c = [c[0] + t3, c[1], c[2], c[3] + r]
    return c


FALL = {"T_(3)": 0.223, "U_S": math.log(62) / 8}                                  # ln(1/eps) gained per gate, optimal words (counting law)


R_FROM_T3 = 14                                                                     # AND of the two modes 3, kick 8, undo 3


def total_pure(name, matter, how):
    """All non-Clifford gates. how = 'U_S' or 'T_(3)': shortest words of that gate by the counting law, extrapolated, no algorithm known;
    'R': synthesis with a known algorithm, 3.2 + 5.139 log3(1/eps) metaplectic R per two-level rotation, two for a diagonal gate and six for any other.
    The R gates of the fermion signs count as one gate each; with T_(3) only, as 14 T_(3) and a borrowed state (|1> - |2>)/sqrt 2."""
    t3, dia, oth, r = per_link_pure(name, matter)
    t3 += r * (R_FROM_T3 if how == "T_(3)" else 1)
    if how == "R":
        n = 2 * dia + 6 * oth
        return LINKS * (t3 + n * (3.2 + 5.139 * math.log(LINKS * n / EPS, 3)))
    n = dia + oth
    return LINKS * (t3 + n * math.log(LINKS * n / EPS) / FALL[how])


def total_mixed(name, matter):
    t3, t, rot, _ = per_link_mixed(name, matter)
    return LINKS * (t3 + t + rot * (SLOPE * math.log2(LINKS * rot / EPS) + CONST))


def compare_pure():
    from swiftbot.experiments.pure_qutrit import NAMES
    print("\nPure qutrit circuits (pure_qutrit.py): total non-Clifford gates; synthesis with U_S or T_(3) at the counting law, or with R by a known algorithm")
    for matter, title in ((None, "pure"), ("S", "staggered"), ("W1", "Wilson r1"), ("I", "improved")):
        for name in NAMES:
            c = per_link_pure(name, matter)
            q = total(*improved(name)) if matter == "I" else total(*per_link(name, matter, True))
            v = [total_pure(name, matter, h) for h in ("U_S", "T_(3)", "R")]
            print(f"  {title:9s} {name:13s} per link {c[0]:.0f} T_(3), {c[1]:.1f} diagonal, {c[2]:.0f} other, {c[3]:.0f} R: U_S {v[0]:.2e}, T_(3) {v[1]:.2e}, R {v[2]:.2e} | "
                  f"mixed {total_mixed(name, matter):.2e} | qubit {q:.2e} | qubit/U_S {q / v[0]:.2f}, qubit/T_(3) {q / v[1]:.2f}, qubit/R {q / v[2]:.2f}")


def compare_mixed():
    from swiftbot.experiments.mixed import NAMES
    print("\nQutrit-qubit circuits of mixed.py against the qubit circuits, both new. T_(3) and T count the same; 'even' = cost of one mixed entangler, in T, at "
          "which\nboth are equal; T24 = both with that gate added for the rotations")
    for matter, title in ((None, "pure"), ("S", "staggered"), ("W", "Wilson"), ("W1", "Wilson r1"), ("I", "improved")):
        for name in NAMES:
            a, b = improved(name) if matter == "I" else per_link(name, matter, True)
            qubit, rq = total(a, b), b / SLOPE
            t3, t, rot, ent = per_link_mixed(name, matter)
            eps, eq = EPS / (LINKS * rot), EPS / (LINKS * rq)
            one = SLOPE * math.log2(1 / eps) + CONST
            tot = LINKS * (t3 + t + rot * one)
            q24, m24 = LINKS * (a - CONST * rq + rq * rotation("T24", eq)), LINKS * (t3 + t + rot * rotation("T24", eps))
            print(f"  {title:9s} {name:13s} per link {t3:.0f} T_(3), {t:.0f} T, {rot:.0f} rotations, {ent:.0f} E: {tot:.2e} + {LINKS * ent:.1e} E | qubits {qubit:.2e} "
                  f"({qubit / tot:.2f}x), even at {(qubit - tot) / LINKS / ent:.1f} T | T24: {m24:.2e}, qubits {q24:.2e} ({q24 / m24:.2f}x)")
    for name in MIXED:
        x, e = published_qutrit(name)
        print(f"  published qutrit-qubit circuits, {name}, pure gauge, T_(3), U_S and T: {x:.1e} + {e:.1e} E")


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
    compare_mixed()
    compare_pure()


if __name__ == "__main__":
    main()
