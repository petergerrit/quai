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

### Six more gates (`experiments/phase_gate_more.py`)

| Gate | Values (states) | Rotations published -> new | New T count | Ancillas |
|---|---|---|---|---|
| Q8 phase | 6 (4), 8 (3), 0 (1) | 8 -> 2 | 46.4 + 2.30 log2(1/eps) | 2 |
| Q8 trace | 0 (6), +-2 (1 each) | 8 -> 2 | 32.4 + 2.30 log2(1/eps) | 1 |
| BT phase | 8 (9), 10 (8), 4 (4), 12 (2), 0 (1) | 32 -> 3 | 83.6 + 3.45 log2(1/eps) | 4 |
| BT trace | +-1 (8 each), 0 (6), +-2 (1 each) | 11 -> 3 | 69.6 + 3.45 log2(1/eps) | 3 |
| BO phase | 6 (20), 4, 8 (9 each), 6-+3 sqrt2 (4 each), 0, 12 (1 each) | 64 -> 4 | 106.8 + 4.60 log2(1/eps) | 5 |
| Delta(54) trace | 0 (24), 1/2 (18), -1 (9), -3/2 (2), 3 (1) | 128 -> 3 | 97.6 + 3.45 log2(1/eps) | 5 |

- Trace gates checked against Re tr of every group element; phase gates against F H_E F^dag with F built from explicit irreps (error at most 1e-14).
- For BT and BO the register layout is taken from the text of the fast-transform paper, not from its circuits. The order of the two 3's of BO is not clear there; the other
  order costs one or two more CNOTs and nothing else.

### Benchmark totals with all grouped gates

| T gates | pure gauge, published | grouped | staggered, published | grouped |
|---|---|---|---|---|
| Q8 | 1.7e8 | 6.0e7 (2.8x) | 7.6e8 | 6.4e8 (1.2x) |
| BT | 1.4e9 | 1.0e9 (1.4x) | 2.3e9 | 2.0e9 (1.2x) |
| BO | 2.0e9 | 1.4e9 (1.4x) | 3.9e9 | 3.3e9 (1.2x) |
| Delta(27) | 1.7e9 | 1.1e9 (1.6x) | 3.7e9 | 3.0e9 (1.2x) |
| Delta(54) | 3.8e9 | 1.2e9 (3.2x) | 7.2e9 | 4.5e9 (1.6x) |
| Sigma(36x3) | 4.4e9 | 1.7e9 (2.6x) | 1.0e10 | 7.3e9 (1.4x) |
| Sigma(72x3) | 1.0e10 | 4.6e9 (2.2x) | 1.6e10 | 1.1e10 (1.5x) |

- The Fourier transform is now 57-76% of the pure-gauge cost for all of these except Q8; with staggered fermions the hopping term is 48-90%.
- Gain from one extra gate on top of the grouped circuits: T24 1.17-1.80 (pure gauge), 1.32-1.86 (staggered), 1.40-1.89 (Wilson). sqrt(T) and P(2pi/9) still lose
  (0.87-0.98). So the conclusion of the first section stands, with somewhat smaller T24 gains for the larger groups.

## Hopping term without diagonalising the link (`experiments/hopping.py`)

exp(-i theta (psi1^dag U(g) psi2 + h.c.)) = W^dag hop W, with W = sum_g |g><g| (x) R(g) acting on the fermions of one site and hop independent of g. **Known**: this is
Eq. (67) of Zohar, Farace, Reznik, Cirac, "Digital lattice gauge theories", arXiv:1607.08121 (H_GM = U_W H_t U_W^dag; the paper treats finite groups too). That paper is not in the
bibliography of arXiv:2612.19261. New here, as far as we know: W written digit by digit for the ordered product that stores g, and its T count. No angle is computed from g, so the
colour and eigenvalue squish circuits disappear.

| Per link, staggered | published | new | rotations | ratio at log2(1/eps) = 53 |
|---|---|---|---|---|
| Q8 | 609 + 64.4 log2(1/eps) | 77 + 4.6 log2(1/eps) | 56 -> 4 | 12.5 |
| BT | 1072 + 101.2 | 219 + 18.4 | 88 -> 16 | 5.4 |
| BO | 2296 + 193.2 | 287 + 18.4 | 168 -> 16 | 9.9 |
| Delta(27) | 2648 + 193.2 | 297 + 16.1 | 168 -> 14 | 11.2 |
| Delta(54) | 5562 + 312.8 | 325 + 16.1 | 272 -> 14 | 18.8 |
| Sigma(36x3) | 13465 + 441.6 | 390 + 25.3 | 384 -> 22 | 21.3 |
| Sigma(72x3) | 18885 + 441.6 | 521 + 39.1 | 384 -> 34 | 16.3 |
| Sigma(216x3) | 58544 + 897 | 799 + 52.9 | 780 -> 46 | 29.4 |

- Checked: for every element of all eight groups the product of the fermionic gates equals the exact exponential (error at most 2e-15, one theta), and the controlled phases match on every
  digit and occupation value. The complete step (register, both sites and ancillas, 9 to 19 qubits) is also simulated as one circuit of X, CNOT, H, S, T, Toffoli and R_Z on a random state (`hopping_circuit.py`): error at most 2e-14 for all eight groups, ancillas return to 0, and the gates counted in the circuit equal the counts used here.
- Counting as published: Toffoli = 7 T, flags computed and uncomputed, 1.15 log2(1/eps) + 9.2 T per rotation. Counts are upper bounds (omega phases of p and q are not merged).
- Wilson fermions: one such term per spinor component, as in arXiv:2612.19261. Both assume the Jordan-Wigner strings between the sites cost only Clifford gates.

Benchmark totals with all new circuits (phase, trace, hopping), T gates:

| | staggered, published | new | Wilson, published | new |
|---|---|---|---|---|
| Q8 | 7.6e8 | 1.1e8 (6.8x) | 2.6e9 | 2.7e8 (9.5x) |
| BT | 2.3e9 | 1.2e9 (2.0x) | 5.3e9 | 1.7e9 (3.0x) |
| BO | 3.9e9 | 1.6e9 (2.5x) | 9.7e9 | 2.2e9 (4.5x) |
| Delta(27) | 3.7e9 | 1.3e9 (2.9x) | 9.6e9 | 1.8e9 (5.3x) |
| Delta(54) | 7.2e9 | 1.4e9 (5.2x) | 1.7e10 | 1.9e9 (9.0x) |
| Sigma(36x3) | 1.0e10 | 2.0e9 (5.1x) | 2.7e10 | 2.8e9 (9.7x) |
| Sigma(72x3) | 1.6e10 | 5.0e9 (3.3x) | 3.6e10 | 6.2e9 (5.8x) |
| Sigma(216x3) | 3.7e10 | 2.2e10 (1.7x) | 8.7e10 | 2.3e10 (3.7x) |

- With staggered fermions the hopping and mass terms fall to 3-15% of the total (Q8: 45%), and the Fourier transform is 51-65% (Q8: 4%).
- Gain from one extra gate on top: T24 1.20-1.81 (staggered), 1.29-1.82 (Wilson); sqrt(T) and P(2pi/9) still lose.
- The staggered and Wilson columns of the earlier tables in this file use the published hopping term.

## Kinetic step without the full Fourier transform (`experiments/kinetic.py`)

exp(-i tau H_E) = U^dag (phases) U needs a U that separates the *eigenvalues* of H_E, not all matrix elements of all irreps. For the SU(3) groups g = h q with h in Delta(27):
Fourier transform on p and q; for p != 0 the sum r + p q is the column index, on which q acts digit by digit as the 3x3 matrix itself; what is left of q carries only the irreps of the
small quotient (Z2, Z4, Q8, SL(2,3)). For p = 0 only the state p = q = r = 0 matters, except for Sigma(216x3), where the 8's split by a character of a Z3 (one more flagged cube-root
phase). For BT and BO the same holds with Q8 and its two-dimensional irrep. A qutrit Hadamard on two qubits costs 2 rotations and 4 T instead of 10 rotations; asking only "uniform state?" costs 1.

| Whole kinetic step per link | published (2 transforms + phase) | rotations | new | rotations | T, Toffolis | qubits | ratio at log2(1/eps) = 53 |
|---|---|---|---|---|---|---|---|
| Q8 | 102 + 9.2 log2(1/eps) | 8 | 46 + 2.3 log2(1/eps) | 2 | 0, 4 | 5 | 3.5 |
| BT | 490 + 133.4 log2(1/eps) | 116 | 220 + 5.8 log2(1/eps) | 5 | 34, 20 | 9 | 14.4 |
| BO | 1021 + 170.2 log2(1/eps) | 148 | 377 + 6.9 log2(1/eps) | 6 | 42, 40 | 15 | 13.5 |
| Delta(27) | 1306 + 161.0 log2(1/eps) | 140 | 156 + 9.2 log2(1/eps) | 8 | 12, 10 | 11 | 15.3 |
| Delta(54) | 2352 + 239.2 log2(1/eps) | 208 | 252 + 14.9 log2(1/eps) | 13 | 20, 16 | 10 | 14.4 |
| Sigma(36x3) | 4576 + 404.8 log2(1/eps) | 352 | 318 + 17.2 log2(1/eps) | 15 | 26, 22 | 13 | 21.1 |
| Sigma(72x3) | 15543 + 731.4 log2(1/eps) | 636 | 438 + 25.3 log2(1/eps) | 22 | 40, 28 | 16 | 30.5 |
| Sigma(216x3) | 27524 + 991.3 log2(1/eps) | 862 | 1397 + 50.6 log2(1/eps) | 44 | 82, 130 | 33 | 19.6 |

- Checked as complete circuits (register and ancillas, random state over all group elements) against exp(-i tau H_E) computed from the group: error at most 3e-14 for all eight groups, ancillas return to 0.
- The published transforms are not wrong; they do more. They are still needed wherever the irrep labels and matrix indices themselves are wanted. This step replaces them only inside exp(-i tau H_E).
- Upper bounds: neighbouring pieces were merged by hand, no optimiser was run, and flags are uncomputed with Toffolis.
- Not claimed as new without a literature check: the scheme is the usual induction along a normal subgroup, stopped early.

Benchmark totals with all new circuits (kinetic step, trace, hopping), T gates. **These replace the "grouped" and "new" totals above.**

| | pure gauge, published | new | staggered, published | new | Wilson, published | new |
|---|---|---|---|---|---|---|
| Q8 | 1.7e8 | 5.6e7 (3.0x) | 7.6e8 | 1.1e8 (7.1x) | 2.6e9 | 2.7e8 (9.6x) |
| BT | 1.4e9 | 2.7e8 (5.0x) | 2.3e9 | 4.5e8 (5.2x) | 5.3e9 | 9.9e8 (5.3x) |
| BO | 2.0e9 | 6.4e8 (3.1x) | 3.9e9 | 8.3e8 (4.7x) | 9.7e9 | 1.4e9 (6.9x) |
| Delta(27) | 1.7e9 | 3.8e8 (4.5x) | 3.7e9 | 5.5e8 (6.6x) | 9.6e9 | 1.1e9 (8.8x) |
| Delta(54) | 3.8e9 | 4.4e8 (8.6x) | 7.2e9 | 6.2e8 (11.6x) | 1.8e10 | 1.2e9 (14.9x) |
| Sigma(36x3) | 4.4e9 | 6.7e8 (6.5x) | 1.0e10 | 9.3e8 (10.7x) | 2.7e10 | 1.7e9 (15.7x) |
| Sigma(72x3) | 1.0e10 | 2.1e9 (4.8x) | 1.6e10 | 2.5e9 (6.6x) | 3.6e10 | 3.7e9 (9.8x) |
| Sigma(216x3) | 2.1e10 | 9.5e9 (2.2x) | 3.7e10 | 1.0e10 (3.7x) | 8.7e10 | 1.2e10 (7.4x) |

- Staggered shares now: multiplication and inversion 37-64% (Q8 12%), kinetic step 6-24%, trace 6-20% (Sigma(216x3) 47%, still the published circuit), hopping and mass 5-39% (Q8 47%).
  The next target is multiplication and inversion, then the Sigma(216x3) trace gate.
- Gain from one extra gate on top: T24 1.03-1.49 (pure gauge), 1.06-1.61 (staggered), 1.12-1.68 (Wilson); sqrt(T) and P(2pi/9) still lose (0.90-1.00). With good circuits Toffolis dominate, so
  the choice of the extra gate matters less for the large groups.
- The shares, T24 factors and alignment bounds in the earlier sections were computed with the published transforms. With the new kinetic step, aligning g and the step gains at most 1.55x (Q8) and
  1.03-1.15x (others) with staggered fermions, 3.0x (Q8) and 1.03-1.26x (others) in pure gauge.

## QASM files (`circuits/qasm`, written by `experiments/qasm.py`)

OpenQASM 2.0 with qelib1.inc for every circuit made here: kinetic step and hopping step (8 groups each), phase gates for use after the published transform (7), trace gates (Q8, BT, Delta(54)).
Each file is read back with the qiskit parser, simulated, and compared with the exact operator (error at most 3e-14) and with the gate counts used in the cost model.

## Choosing g and the Trotter step to align angles

Phase-gate angles scale as g^2 tau, trace-gate angles as tau/g^2, so both units can be chosen independently. Generic values all cost about the same; the cost drops only
when a unit is a multiple of 2pi/2^b and the angles in the gate have rational ratios (Sigma(36x3), Sigma(72x3) phase; not Sigma(216x3) or the BO trace).
Largest possible gain, if aligned rotations were free (hopping rotations counted as fixed):

| Group | pure gauge | staggered |
|---|---|---|
| Q8, published / grouped | 10x / 2.6x | 1.3x / 1.07x |
| BT, BO, published / grouped | 1.5x / 1.06x | 1.2x / 1.03x |
| Delta(27), published / grouped phase | 1.7x / 1.06x | 1.2x / 1.02x |
| Delta(54), published / grouped | 3.3x / 1.05x | 1.6x / 1.01x |
| Sigma(36x3), published / grouped phase | 2.7x / 1.06x | 1.4x / 1.01x |
| Sigma(72x3), published / grouped phase | 2.2x / 1.02x | 1.5x / 1.01x |
| Sigma(216x3) | 1.01x | 1.01x |

So grouping gives nearly all of the gain at any g and tau. Only pure-gauge Q8 keeps a real gain from alignment.

## Points about the published tables (for the authors)

- Multiplications: we use 3(d-1) per link, as in arXiv:2612.19261 (settled by the user, 2026-12-30).
- Small missing constants (9.2 T per rotation) in a few entries of the primitive table; at most about 5%, ignored by decision.

## Not done

Qutrit version of the hopping term; a qutrit trace circuit for Sigma(72x3); cheaper multiplication and inversion, now the largest item; a grouped trace gate for Sigma(216x3), BO,
Delta(27), Sigma(36x3) and Sigma(72x3); QASM for the published multiplication, inversion and trace gates.
