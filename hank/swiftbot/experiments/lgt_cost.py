"""Non-Clifford cost of one lattice gauge Trotter step: T alone against T plus one new gate.

    python -m swiftbot.experiments.lgt_cost

Circuits: the published qubit primitives for Sigma(36x3) and Sigma(72x3) (inversion, multiplication, trace,
Fourier transform), whose cost is A T gates (from Toffolis) plus R rotations. The fast Fourier entries are those
papers' own estimates, not circuits. Rotation counts are read off the published slope 1.15 log2(1/eps) per rotation.
Rotation cost of each gate: exact minimal counts at eps = 1e-2..1e-4 (tab_gate_counts), extrapolated with the
counting law, slope 3 log(10)/log(r) gates per decade fitted here from the last decade; an extrapolation, not a result.
Toffolis still need T, so with a new gate g the cost is A T + R c_g(eps) g; break-even is the cost ratio g/T at which the
two totals agree. tau60 sits on the icosahedral group, which has no S gate or transversal CNOT, so it cannot replace the
Clifford circuits above; its row is a bound for comparison. "RUS" is repeat-until-success synthesis with T and an ancilla, which has no
worked-out counterpart for the other gates.
"""
import math

D, L, NT, EPS_T = 3, 10, 50, 1e-8
# (T gates, rotations) per primitive
CIRCUITS = {
    "Sigma(36x3)": dict(inv=(119, 0), mul=(308, 0), tr=(210, 7), ft=(0, 185897.5 / 1.15), fft=(147, 75 / 1.15)),
    "Sigma(72x3)": dict(inv=(637, 0), mul=(1120, 0), tr=(1414, 7), ft=(112, (186295.4) / 1.15), fft=(532, 515.2 / 1.15)),
}
PHASE = {"Sigma(36x3)": 0, "Sigma(72x3)": 294.4 / 1.15}        # U_phi, published only for Sigma(72x3); one per step
N_KS = dict(ft=2, tr=(D - 1) / 2, inv=3 * (D - 1), mul=6 * (D - 1))
N_I = dict(ft=4, tr=1.5 * (D - 1), inv=2 + 11 * (D - 1), mul=4 + 26 * (D - 1))
# general angles: counts at 1e-2, 1e-3, 1e-4
COUNTS = {"T": (17.3, 27.5, 38.4), "sqrt(T)": (7.7, 13.2, 18.2), "P(2pi/9)": (7.5, 12.5, 17.1), "T24": (4.6, 6.9, 9.1),
          "tau60": (3.0, 4.9, 6.8), "random": (3.8, 5.7, 7.6)}


def per_link(group, ham, fourier):
    c = CIRCUITS[group]
    A = sum(n * c[fourier if k == "ft" else k][0] for k, n in ham.items())
    R = sum(n * c[fourier if k == "ft" else k][1] for k, n in ham.items()) + PHASE[group]
    return A, R


def rotation(gate, eps):
    c = COUNTS[gate]
    slope = (c[2] - c[0]) / 2
    return c[2] + slope * (-math.log10(eps) - 4)


def main() -> None:
    links = D * L**D * NT
    for group in CIRCUITS:
        for hname, ham in (("KS", N_KS), ("improved", N_I)):
            for f in ("ft", "fft"):
                A, R = per_link(group, ham, f)
                eps = EPS_T / (R * links)
                rus = 1.15 * math.log2(1 / eps)
                tot = A + R * rotation("T", eps)
                print(f"\n{group} H_{hname} {f}: {A:.0f} T + {R:.0f} rotations per link and step; eps {eps:.1e}; rotations "
                      f"{R * rotation('T', eps) / tot:.0%} of T-only cost; per rotation T {rotation('T', eps):.0f}, repeat-until-success T {rus:.0f}")
                for g in list(COUNTS)[1:]:
                    c = rotation(g, eps)
                    print(f"   {g:9s} {c:5.1f} per rotation; all non-Clifford gates {tot / (A + R * c):4.1f}x fewer (vs RUS "
                          f"{(A + R * rus) / (A + R * c):4.1f}x); break-even {rotation('T', eps) / c:4.1f} T (vs RUS {rus / c:4.1f} T)")


if __name__ == "__main__":
    main()
