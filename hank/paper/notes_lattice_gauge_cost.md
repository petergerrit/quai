# Whole-simulation cost for lattice gauge theory (2026-12-30)

`experiments/lgt_cost.py`. Inputs: published primitive costs for eight groups, pure gauge and with staggered or Wilson fermions
(arXiv:2612.19261), and the mixed qutrit-qubit circuits for Sigma(216x3) (arXiv:2611.08161). Benchmark of those papers: Kogut-Susskind, d=3, 10^3 sites,
50 steps, one flavour, synthesis error 1e-8. The model reproduces all 16 published fermion totals. Replaces the first pass of the same day.

## Qubits: which extra gate helps

Total non-Clifford gates, published T-only over T plus one new gate (above 1 is a gain). Toffolis stay T.

| Matter | sqrt(T) | P(2pi/9) | T24 |
|---|---|---|---|
| pure gauge, eight groups | 0.88-0.94 | 0.95-0.97 | 1.27-1.86 |
| staggered | 0.88-0.93 | 0.95-0.97 | 1.30-1.89 |
| Wilson | 0.87-0.92 | 0.95-0.97 | 1.33-1.90 |

- The T baseline is repeat-until-success synthesis, 1.15 log2(1/eps) + 9.2 T. Against ancilla-free T the factors are 1.5-2.0, 1.6-2.2 and 2.0-4.4.
  No repeat-until-success method is known to us for the other gates, so the two columns bracket the answer.
- The gain is smallest for the largest groups, where Toffolis take half the cost (Sigma(216x3)).
- P(2pi/9) does not gain from root phases on qubits. The Sigma(72x3) transform has 62 rotations; 8 are cube-root phases, 30 belong to three qutrit
  Hadamards. (The other 24 were not classified.) Trace, kinetic and hopping rotations have generic angles.
- **The old claim that P(2pi/9) is the better gate for lattice gauge theory does not survive at this level.**

## Qutrits: the ninth-root gate is the natural one

Sigma(216x3), mixed version, pure gauge. The published 1.3e12 metaplectic R gates mostly synthesise one gate, T_(3) = R_Z^(1,2)(-4pi/9), which is
in the Howard-Vala class. With T_(3) native:
- 3.6e9 T_(3), used exactly; 4.3e9 qubit T;
- 6.4e7 two-level rotations left (212 per Fourier transform). By the counting law about 165 T_(3) each (1.1e10) or 72 U_S each (4.6e9).
- All non-Clifford gates: about 1.8e10 with T_(3) alone, 1.2e10 with T_(3) and U_S, against 2.1e10 T for the all-qubit version. The mixed entanglers
  (about 4e8) are extra. R needs 7.0e11 for the same circuit.
- So a set with two gates is best here: one that is exact on the arithmetic, one that is efficient on generic rotations. Q_T sees only the second.
- Estimate only: the counting law is measured at coarse accuracy and carried to 1e-16.

## Points about the published tables (for the authors)

- arXiv:2611.08161 uses 6(d-1) multiplications per link; arXiv:2612.19261 argues for 3(d-1). We use 3(d-1).
- Six entries of the primitive table in 2612.19261 look inconsistent with its own 9.2 T per rotation: constant apparently missing in BT Fourier, BO Fourier, BO
  trace, Sigma(36x3) trace, Sigma(72x3) trace; and Delta(27) trace has 4.45 log2 where four rotations give 4.6. Largest effect: about 5% on the BT staggered total.

## Not done

Qutrit version for Sigma(72x3) (its transform: 294 T_(3), 36 two-level rotations, 716 T; multiplication and inversion not yet counted) and for the hopping term.
