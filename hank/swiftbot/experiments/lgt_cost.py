"""Non-Clifford gates in one lattice gauge simulation: T alone against T plus one new gate.

    python -m swiftbot.experiments.lgt_cost

Input: published primitive costs A + B log2(1/eps) (arXiv:2612.19261, Tab. of pure-gauge costs and hopping costs; Sigma(216x3) from
arXiv:2611.08161). Every rotation there costs 1.15 log2(1/eps) + 9.2 T (repeat-until-success), so B/1.15 is the number of rotations and the
rest of A are T gates from Toffolis, which stay T whatever gate is added.
Benchmark of those papers: Kogut-Susskind, d = 3, 10^3 sites, 50 steps, one flavour, total synthesis error 1e-8 shared by all rotations.
Rotation cost of the other gates: exact ancilla-free minimal counts at eps = 1e-2..1e-4 (tab_gate_counts), continued linearly in
log(1/eps) to the required 1e-15..1e-17. That is an extrapolation, and none of them has a worked-out repeat-until-success method.
"""
import math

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


def per_link(name, matter):
    """(A, B) per link and step; matter is None, 'S' or 'W'. The mass term is included per link."""
    n, mul, inv, tr, ft, ph, hop = G[name]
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


def qutrit():
    """Sigma(216x3), mixed qutrit-qubit version, pure gauge: metaplectic R against a native qutrit T. Per primitive: T_(3) and two-level
    qutrit rotations (arXiv:2611.08161; R column / 5.139 = 636, 3169, 683 = 471 + 212)."""
    n = dict(inv=3 * (D - 1), mul=3 * (D - 1), ft=2)
    t3 = n["inv"] * 636 + n["mul"] * 3169 + n["ft"] * 471
    rot = n["ft"] * 212
    qub = n["ft"] * 2823.6 + 330 + (D - 1) / 2 * 2428.8 + n["inv"] * 7 + n["mul"] * 3
    qrot = n["ft"] * 28 + 10 + (D - 1) / 2 * 264
    eps = EPS / (LINKS * (t3 + rot + qrot))
    r = 3.2 + 5.139 * math.log(1 / eps, 3)
    eps2 = EPS / (LINKS * (rot + qrot))
    r2 = 3.2 + 5.139 * math.log(1 / eps2, 3)
    qt = qub + qrot * SLOPE * math.log2(1 / eps2)
    print(f"\nSigma(216x3), qutrit-qubit, pure gauge, per link and step: {t3} T_(3) + {rot} two-level rotations; qubit side {qt:.0f} T")
    print(f"  metaplectic R only: {r:.0f} R each, total {LINKS * (t3 + rot) * r:.1e} R (paper, with 6(d-1) multiplications: 1.3e12)")
    print(f"  T_(3) native: {LINKS * t3:.1e} T_(3), and {LINKS * rot * r2:.1e} R if only the two-level rotations use R")
    # the two-level rotations synthesised with qutrit gates, by the counting law (measured fall of log distance per gate)
    for gate, fall in (("T_(3) (Howard-Vala class)", 0.223), ("U_S, growth 62", math.log(62) / 8)):
        c = math.log(1 / eps2) / fall
        print(f"  two-level rotations with {gate}: {c:.0f} each, {LINKS * rot * c:.1e} in all; every non-Clifford gate "
              f"{LINKS * (t3 + rot * c + qt):.1e} (entanglers E not counted)")
    a, b = per_link("Sigma(216x3)", None)
    e = EPS / (LINKS * b / SLOPE)
    print(f"  all-qubit version: {LINKS * (a + b * math.log2(1 / e)):.1e} T")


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
    qutrit()


if __name__ == "__main__":
    main()
