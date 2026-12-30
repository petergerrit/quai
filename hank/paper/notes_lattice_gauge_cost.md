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
  (4.0e8) are extra. R needs 7.0e11 for the same circuit.
- So a set with two gates is best here: one that is exact on the arithmetic, one that is efficient on generic rotations. Q_T sees only the second.
- Estimate only: the counting law is measured at coarse accuracy and carried to 1e-16.

## Qutrits: Sigma(72x3)

Counts from the mixed circuits in arXiv:2611.08161 and its cost notes: multiplication 2974 T_(3) (gated, so an upper bound), inversion 441, Fourier
transform 294 T_(3) and only 36 two-level rotations. Kinetic phase: the new circuit below. Stand-in: the all-qubit trace circuit.

| Pure gauge, all non-Clifford gates | Sigma(72x3) | Sigma(216x3) |
|---|---|---|
| all-qubit, published | 1.0e10 | 2.1e10 |
| all-qubit, grouped kinetic phase | 4.6e9 | 2.1e10 (already so) |
| qutrit-qubit, T_(3) alone | 5.4e9 | 1.8e10 |
| qutrit-qubit, T_(3) and U_S | 4.4e9 | 1.2e10 |
| qutrit-qubit, R only (R gates) | 6.1e11 | 7.0e11 |

- Half of the published Sigma(72x3) cost is the kinetic phase, charged 2^9 = 512 rotations. The circuit below replaces it.
- With that change the qutrit version no longer beats qubits clearly for Sigma(72x3) (4.4e9 against 4.6e9, within the uncertainty). For Sigma(216x3) the
  advantage is 1.7. T_(3) and T are counted as equal, which is an assumption: their preparation costs differ and are not known well.
- Entanglers not included: 2.6e8 and 4.0e8.

## Kinetic phase with grouped eigenvalues: explicit circuits (`experiments/phase_gate.py`)

The published gates use one rotation per register pattern. In the Fourier basis most states share one eigenvalue, so a few flags are enough.

| Group | Eigenvalues (states), units of g^2/2 | Published | New | Ancillas |
|---|---|---|---|---|
| Delta(27) | 24 (18), 27 (8), 0 (1) | 588.8 + 73.6 log2(1/eps) | 46.4 + 2.30 log2(1/eps): 4 Toffolis, 2 rotations | 2 |
| Delta(54) | 15 (18), 21 (18), 18 (16), 0 (1), 36 (1) | 1177.6 + 147.2 log2(1/eps) | 69.6 + 3.45 log2(1/eps): 6 Toffolis, 3 rotations | 3 |
| Sigma(36x3) | 18 (70), 12 (18), 24 (18), 0 (1), 36 (1) | 2355.2 + 294.4 log2(1/eps) | 83.6 + 3.45 log2(1/eps): 8 Toffolis, 3 rotations | 4 |
| Sigma(72x3) | 54 (140), 36 (18), 60 (54), 0 (1), 72 (3) | 4710.4 + 588.8 log2(1/eps) | 106.8 + 4.60 log2(1/eps): 10 Toffolis, 4 rotations | 5 |

- Checked with the Fourier transforms built numerically for arXiv:2611.08161: F^dag U_Ph F = exp(-i tau H_E) to 2e-14 for two values of tau; ancillas return
  to 0 for all register patterns. The Sigma(72x3) eigenvalues agree with the table in its primitive-gate paper.
- The register layout is that of arXiv:2611.08161. The irrep map printed in the older Sigma(72x3) paper is inconsistent (its block for the 8 has 4 states instead of 64); the
  cost notes of arXiv:2611.08161 say so too. A different layout that only differs by CNOTs costs nothing extra.
- For all four groups fewer rotations cannot give the eigenvalues, whatever bits they act on (all assignments tried).
- Toffolis are paid for twice, as in the published counts. Uncomputing by measurement would halve them.

| Benchmark total, T | pure gauge, published | grouped | staggered, published | grouped |
|---|---|---|---|---|
| Delta(27) | 1.7e9 | 1.1e9 (1.6x) | 3.7e9 | 3.0e9 (1.2x) |
| Delta(54) | 3.8e9 | 2.5e9 (1.5x) | 7.2e9 | 5.9e9 (1.2x) |
| Sigma(36x3) | 4.4e9 | 1.7e9 (2.6x) | 1.0e10 | 7.3e9 (1.4x) |
| Sigma(72x3) | 1.0e10 | 4.6e9 (2.2x) | 1.6e10 | 1.1e10 (1.5x) |

For Delta(54) the trace gate (128 rotations, 53% of the new pure-gauge total) is now the largest item; Re tr takes five values, so it should group the same way (not done).

## Choosing g and the Trotter step to align angles

Phase-gate angles scale as g^2 tau, trace-gate angles as tau/g^2, so both units can be chosen independently. Generic values all cost about the same; the cost drops only
when a unit is a multiple of 2pi/2^b and the angles in the gate have rational ratios (Sigma(36x3), Sigma(72x3) phase; not Sigma(216x3) or the BO trace).
Largest possible gain, if aligned rotations were free (hopping rotations counted as fixed):

| Group | pure gauge | staggered |
|---|---|---|
| Q8 | 10x | 1.3x |
| BT, BO | 1.5x | 1.2x |
| Delta(27), published / grouped phase | 1.7x / 1.06x | 1.2x / 1.02x |
| Delta(54), published / grouped phase | 3.3x / 2.2x | 1.6x / 1.3x |
| Sigma(36x3), published / grouped phase | 2.7x / 1.06x | 1.4x / 1.01x |
| Sigma(72x3), published / grouped phase | 2.2x / 1.02x | 1.5x / 1.01x |
| Sigma(216x3) | 1.01x | 1.01x |

So grouping gives nearly all of the gain for Delta(27), Sigma(36x3) and Sigma(72x3), at any g and tau. After it the Fourier transform is 71%, 68% and 59% of the
pure-gauge cost.

## Points about the published tables (for the authors)

- Multiplications: we use 3(d-1) per link, as in arXiv:2612.19261 (settled by the user, 2026-12-30).
- Small missing constants (9.2 T per rotation) in a few entries of the primitive table; at most about 5%, ignored by decision.

## Not done

Qutrit version of the hopping term; a qutrit trace circuit for Sigma(72x3); a grouped trace gate for Delta(54); grouped phase gates for BT and BO.
