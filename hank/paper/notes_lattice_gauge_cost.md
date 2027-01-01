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

## Mixed qutrit-qubit circuits (`experiments/mixed.py`, files in `circuits/mixed`)

Registers with p, q, r, y on qutrits and s, t, u on qubits; all four gates for the five SU(3) groups. Cost model of arXiv:2611.08161: Clifford gates and the qutrit SUM are free,
T_(3) = diag(1, zeta, zeta^-1), zeta = e^(2 pi i/9). Each file is read back, simulated and compared with the exact operator (error at most 3e-14); the multiplication on all pairs.

| Per gate: T_(3) / T (Toffoli = 7) / rotations / mixed entanglers | multiply | kinetic step | trace | hopping |
|---|---|---|---|---|
| Delta(27) | 4 / 0 / 0 / 0 | 8 / 28 / 2 / 6 | 0 / 28 / 2 / 6 | 0 / 84 / 6 / 20 |
| Delta(54) | 4 / 0 / 0 / 2 | 8 / 42 / 3 / 8 | 8 / 56 / 4 / 6 | 0 / 112 / 6 / 20 |
| Sigma(36x3) | 8 / 7 / 0 / 3 | 20 / 70 / 3 / 12 | 8 / 98 / 4 / 18 | 20 / 28 / 6 / 64 |
| Sigma(72x3) | 8 / 14 / 0 / 5 | 26 / 112 / 4 / 20 | 8 / 140 / 4 / 18 | 26 / 28 / 6 / 72 |
| Sigma(216x3) | 24 / 49 / 0 / 9 | 44 / 562 / 10 / 42 | 8 / 336 / 10 / 30 | 44 / 28 / 6 / 72 |

Published for Sigma(216x3): multiplication 3169 T_(3), 200 entanglers, plus an inversion (636, 90); one Fourier transform 471 T_(3), 212 two-level rotations, 399 entanglers.

Why so short:
- k += a b (qutrits) takes 4 T_(3), not 30, from 24abc = (a+b+c)^3 - (a+b-c)^3 - (a-b+c)^3 - (-a+b+c)^3. For qudits of prime dimension above 3 a CCZ from 4 gates is known (arXiv:1902.05634). For
  qutrits we have not found it stated (arXiv:2204.00552 and 2204.13681 read; no systematic search). This alone would lower the published counts.
- Bit times qutrit takes one entangler and no T_(3): (-1)^c b - b = c b mod 3. A controlled swap of two qutrits is one entangler, because the swap is a sign of a - b.
- p + q r is invariant under the SL(2,3) part, so its phases cost two sums in total.
- On the column index V, X0 and X0 V are products of three quadratic phases S(a) H S(b) H^dag S(c) without extra phase, so the controlled matrices are exact. **The kinetic step has no rotation
  except those with the time step in the angle** (10 instead of 40 for Sigma(216x3)).

Total non-Clifford gates, all new circuits on both sides, T_(3) and T counted the same, entanglers separate:

| | pure: mixed / qubit | staggered | Wilson | improved pure | entanglers, pure | break-even, pure |
|---|---|---|---|---|---|---|
| Delta(27) | 5.0e7 / 2.0e8 (4.0x) | 1.3e8 / 3.8e8 (2.9x) | 3.8e8 / 9.1e8 (2.4x) | 1.4e8 / 6.7e8 (4.9x) | 1.8e6 | 84 T |
| Delta(54) | 8.7e7 / 2.9e8 (3.3x) | 1.7e8 / 4.6e8 (2.7x) | 4.4e8 / 1.0e9 (2.3x) | 2.3e8 / 8.9e8 (3.8x) | 3.9e6 | 51 T |
| Sigma(36x3) | 1.1e8 / 4.0e8 (3.7x) | 1.8e8 / 6.6e8 (3.6x) | 4.2e8 / 1.5e9 (3.5x) | 3.1e8 / 1.3e9 (4.2x) | 7.2e6 | 41 T |
| Sigma(72x3) | 1.4e8 / 6.2e8 (4.5x) | 2.1e8 / 1.0e9 (4.8x) | 4.6e8 / 2.2e9 (4.8x) | 3.9e8 / 2.1e9 (5.4x) | 1.0e7 | 47 T |
| Sigma(216x3) | 4.0e8 / 1.1e9 (2.8x) | 4.8e8 / 1.7e9 (3.4x) | 7.3e8 / 3.3e9 (4.5x) | 1.1e9 / 3.6e9 (3.1x) | 1.9e7 | 38 T |

Break-even: the cost of one mixed entangler, in T, at which the qubit version is as cheap (pure gauge).

**What this means for the gate-set paper.**
- Mixed qutrit-qubit for Sigma(216x3): 4.0e8; see the next section for pure qutrits. The old statement (T_(3) and U_S, 1.2e10, against 2.1e10 for qubits) described the published circuits and is replaced.
- **U_S has no use in the mixed circuits:** no two-level qutrit rotation is left. T_(3) is used exactly, for arithmetic. All remaining rotations are single-qubit ones with free angles, and a better qubit
  gate for them (T24) gains 1.3 to 1.8 on top.
- The application asks for exact arithmetic gates (T_(3), Toffoli) and one good gate for generic angles. Q_T describes only the second.
- Open assumptions: T_(3) and T cost the same; the entanglers have an exact fault-tolerant implementation (proposals exist, see "Measured uncomputation" below).
- T24 numbers continue counts measured at 1e-2..1e-4 to 1e-16, as before.

## Pure qutrit circuits (`experiments/pure_qutrit.py`, files in `circuits/pure_qutrit`)

Every wire is a qutrit, so there is one code and there are no mixed entanglers. All four gates, all five SU(3) groups; every file read back, simulated and compared with the exact operator (error at most 6e-12;
the multiplication on all pairs). Entries: T_(3) / one-qutrit gates that must be synthesised.

| | multiply | kinetic step | trace | hopping | qutrits (largest circuit) |
|---|---|---|---|---|---|
| Delta(27) | 4 / 0 | 38 / 1 | 30 / 1 | 386 / 3 | 27 |
| Delta(54) | 26 / 0 | 82 / 4 | 50 / 2 | 418 / 3 | 28 |
| Sigma(36x3) | 48 / 0 | 128 / 6 | 76 / 2 | 446 / 3 | 29 |
| Sigma(72x3) | 70 / 0 | 178 / 6 | 84 / 2 | 472 / 3 | 30 |
| Sigma(216x3) | 90 / 0 | 364 / 11 | 170 / 5 | 490 / 3 | 36 |

Why it works:
- Digits x = Z^s V_j^f D0^[y], V_j = D0^j V D0^-j: conjugation with D0 shifts j, and the coefficients of the shears are linear in j and F = (-1)^s f. A literal translation of the bits t, u would be much worse.
- Bits a, b: a b = 2(a+b)^2 + (a+b), 3 T_(3). A CNOT is not free on bits stored in qutrits (6 T_(3)); a two-level Hadamard contains sqrt(1/2) and is never exact, so it is synthesised.
- A synthesised diagonal gate has two free angles, so the eigenvalue classes need half as many gates as on qubits.
- Trace: x is conjugated to V^f Z^s or D0^[y] Z^s first; then the trace depends on one trit.
- Hopping (first version, replaced by the shorter one below): a site's eight colour states fit in two qutrits, and the link acts on them by the same exact circuit as in the kinetic step: no synthesis for the group element (22 qubit rotations before), 3 for the hop.

Total non-Clifford gates, pure gauge / staggered (staggered mixed and pure qutrit values are from the first version; current ones under "Shorter fermion circuits", strings included):

| | qubit | mixed (entanglers extra) | pure qutrit, U_S | pure qutrit, T_(3) only | pure qutrit, R by known algorithm |
|---|---|---|---|---|---|
| Delta(27) | 2.0e8 / 3.8e8 | 5.0e7 / 1.3e8 | 3.2e7 / 1.3e8 | 5.6e7 / 1.9e8 | 1.0e8 / 6.3e8 |
| Delta(54) | 2.9e8 / 4.6e8 | 8.7e7 / 1.7e8 | 9.9e7 / 2.0e8 | 1.7e8 / 3.2e8 | 5.2e8 / 1.1e9 |
| Sigma(36x3) | 4.0e8 / 6.6e8 | 1.1e8 / 2.7e8 | 1.5e8 / 2.5e8 | 2.5e8 / 4.0e8 | 8.5e8 / 1.4e9 |
| Sigma(72x3) | 6.2e8 / 1.0e9 | 1.4e8 / 3.8e8 | 1.8e8 / 2.8e8 | 2.8e8 / 4.3e8 | 8.8e8 / 1.4e9 |
| Sigma(216x3) | 1.1e9 / 1.7e9 | 4.0e8 / 6.5e8 | 3.2e8 / 4.3e8 | 5.2e8 / 6.8e8 | 1.5e9 / 2.1e9 |

**The answer depends on synthesis.**
- U_S and T_(3) columns: number of gates from the counting law, extrapolated to about 4e-15. No algorithm is known that finds such words at this precision. The qubit column uses a known method.
- With a known algorithm (R, 3.2 + 5.139 log3(1/eps) per two-level rotation; two per diagonal gate, six per other gate, an upper bound), pure qutrits beat qubits only for Delta(27) pure gauge and are
  0.5 to 0.8 times as good otherwise. Like for like at the counting-law level: qubits with T24 need 8.7e8 for Sigma(216x3) pure gauge, qutrits with U_S 3.2e8.
- So for qutrits a good generic gate matters: U_S instead of T_(3) saves 1.6x (Sigma(216x3)), and a synthesis algorithm for it is the missing piece.
- All columns count T, T_(3), U_S and R as equal, which is an assumption.

### Wilson fermions, r = 1 (`experiments/pure_fermions.py`, files in `circuits/pure_qutrit/wilson`)

- M = gamma^0 (i gamma^k - 1) has rank 2, so two of the four spinor components hop. At one site the forward link uses u_a and the backward link v_a, all orthogonal: the same spin rotation serves both, all links of
  one direction commute (checked numerically) and each site is rotated once before and once after them. The published count uses four components and four rotations per link, which also covers r != 1.
- Both savings hold for every architecture and are applied to all columns below. For qubits they give 1.5-1.6x over the four-component count, with the same new circuits. 
- Literature (searched 2026-12-30): **the two-component hop is known, cite it, do not claim it.** Classical lattice QCD uses it as the "spin projection trick" (arXiv:2112.14640, App. A: 1 +- gamma has two-dimensional
  eigenspaces). For quantum simulation, arXiv:1802.06704 (Sec. II C) uses r = 1 and a choice of gamma matrices in 1+1 dimensions to leave one of four hopping terms, and proposes the same strategy for higher dimensions. In
  its Eq. (6) every mode is in one hopping term only, so in 1+1 dimensions the links commute by inspection, though the paper does not say so in that section. Not found: a digital gate count that uses rank 2 in 3+1 dimensions, or
  the spin rotation shared by the forward and backward link. The second follows in one line from the first, so present it as an observation. A search cannot exclude other sources.
- Pure qutrit circuit: one mode per qutrit; three modes are packed into (k, c) for the group element, which is exact as before. The 45-degree spin rotations are free of synthesis for qubits (2 T each) but contain
  sqrt(1/2) on two levels, so qutrits must synthesise them: 12 of the 18 synthesised fermion gates per link.
- Checked on random 1, 2, 3 and 22 particle states of the 24 modes with random group elements, against determinants of the one-body matrix; not on the whole Fock space.

### Shorter fermion circuits for pure qutrits (2026-12-30; replaces the staggered and Wilson fermion counts above)

- Signs: (-1)^(a b) for two modes is one R = diag(1, 1, -1) on a + b, instead of 14 T_(3) and a borrowed state. R counts as one gate, like T, T_(3) and U_S (user, 2026-12-30: assume equal cost for now).
- Packing three modes into (k, c): 19 T_(3) instead of 49, with c = minus the missing colour for two particles. C^q and omega^p act on the modes and are Clifford, E^r is one product.
- Spinor order 2, 3, 1, 0 needs the fewest signs of the 48 orders tried.
- Per link: staggered 102 to 206 T_(3) + 10 R + 3 synthesised (before: 386 to 490 + 3). Wilson 276 to 484 T_(3) + 140 R + 18 synthesised (before: 1448 to 1656 + 18). Mass: 2 and 6 diagonal gates per site, no T_(3).
- With T_(3) only, an R costs 14 T_(3); then the first Wilson circuit (commit e925b75) is cheaper, 7.3e8 to 1.2e9.
- **Mixed circuits, same idea** (`mixed.packed_element`, the three Sigma groups): the three mode bits are packed into qutrits (k, c) with 16 entanglers and no T, where V and X0 are products of quadratic phases, so the group
  element needs no rotation (8 to 16 before). Hopping, T_(3) / T / rotations / entanglers: Sigma(36x3) 20 / 28 / 6 / 76 (before 0 / 104 / 14 / 20), Sigma(72x3) 26 / 28 / 6 / 84 (0 / 124 / 22 / 28), Sigma(216x3)
  44 / 28 / 6 / 84 (6 / 124 / 22 / 40); since 2026-12-31 12 entanglers fewer each (one stored flag in `pack`). Exact on all group elements and all occupations (error 7e-15). Worth it if an entangler costs less than 10, 20 and 25 T. For Delta(27) and Delta(54) the old circuit is kept: it has no such rotations.
- **With both sides reworked, pure qutrits with U_S and mixed circuits are close: neither wins everywhere.** Staggered: qutrit/mixed 0.64, 0.91, 1.2, 1.2, 0.80 in the order of the table; Wilson 1.2, 1.3, 1.5, 1.4, 1.04.
  Counting each mixed entangler as one gate adds at most about 11% to the mixed totals; it only tips the near tie for Sigma(216x3) Wilson (6.3e8 mixed, 6.1e8 qutrit). Mixed has the advantage that its rotations use a known algorithm; the U_S column does not.
- Qubit fermion circuits were not reworked: signs are Clifford there already, and the packing uses qutrit arithmetic.

Totals, non-Clifford gates:

| | staggered: qubit | mixed | U_S | T_(3) only | R | Wilson r = 1: qubit | mixed | U_S | T_(3) only | R |
|---|---|---|---|---|---|---|---|---|---|---|
| Delta(27) | 3.8e8 | 1.3e8 | 8.8e7 | 1.8e8 | 5.9e8 | 5.7e8 | 2.4e8 | 3.0e8 | 8.6e8 | 3.0e9 |
| Delta(54) | 4.6e8 | 1.7e8 | 1.6e8 | 3.0e8 | 1.0e9 | 6.7e8 | 2.8e8 | 3.8e8 | 9.9e8 | 3.5e9 |
| Sigma(36x3) | 6.6e8 | 1.8e8 | 2.2e8 | 3.8e8 | 1.4e9 | 9.5e8 | 2.8e8 | 4.4e8 | 1.1e9 | 3.8e9 |
| Sigma(72x3) | 1.0e9 | 2.1e8 | 2.5e8 | 4.2e8 | 1.4e9 | 1.4e9 | 3.2e8 | 4.8e8 | 1.1e9 | 3.8e9 |
| Sigma(216x3) | 1.7e9 | 4.8e8 | 3.9e8 | 6.6e8 | 2.1e9 | 2.2e9 | 5.9e8 | 6.2e8 | 1.4e9 | 4.5e9 |

Pure qutrit columns corrected on 2026-12-31: they now contain the Jordan-Wigner strings (next section), which raises them by 1-6%. Ratios quoted in the bullets above are from before that.

### Jordan-Wigner strings with mode qutrits (2026-12-31, `experiments/strings.py`)

Until now all columns took the strings through other sites as free. That holds for mode qubits (qubit and mixed circuits), where a parity is Clifford. It does not hold for mode qutrits: the sum mod 3 is free, the parity is not.

- Remedy: change the mode order between the directions, so that the links of the current direction join neighbours. The change of order is the sign (-1)^(sum of p p' over exchanged pairs of sites), p = parity of a site, and
  parities in a tree over the rows give it with a constant number of gates per site and a depth of order log(rows) + columns. Three changes bring back the first order: one per link and step.
- Cost per link, upper bound: staggered 15 T_(3) + 1.6 R, Wilson 42 T_(3) + 2.2 R (10 sites per direction, periodic; the link that closes a line needs the parity of the line). a xor b = 3 T_(3), erased by measurement.
- The sign of the exchange is checked as a circuit against a count over all pairs, on random occupations: up to the full 100 x 10 grid of a 10^3 lattice with 3 modes per site, and 4 x 2 with 12. Files: `circuits/pure_qutrit/signs`.
- Helper qutrits and depth: see "Pure qutrits" under "Fewer helper wires" below.
- **The trick is known, cite it:** Jiang et al., arXiv:1711.05395, Sec. V: a diagonal unitary Gamma with eigenvalues +-1 supplies the parities of the vertical hops on a square lattice of qubits, O(N) gates and O(sqrt N) depth
  (passage read). General reorderings: arXiv:2605.26041, arXiv:2510.05099 (abstract level only). arXiv:2509.08898 (read 2027-01-01) has exactly our exchange of rows and columns, the "2D reflection" of Fig. 3c, in O(1) depth on qubits with O(N) gates and
  ancillas, measurement and feed-forward, and any reordering in O(log N); arXiv:2510.05099: O(log^2 N) without ancillas. Neither treats qutrits or T counts. Cite 2509.08898 as the source of the exchange. Their constant depth rests on
  parities being Clifford; on mode qutrits an xor costs 3 T_(3), so it does not carry over directly and our depth is logarithmic in the rows.
  Ours is only the qutrit version and its T_(3) and R count; whether that has been written down before was not searched in depth.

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
small quotient (Z2, Z4, Q8, SL(2,3)). For p = 0 only the state p = q = r = 0 matters, except for Sigma(216x3), where the 8's split by a character of a Z3. For BT and BO the same holds with Q8 and its two-dimensional irrep. A qutrit Hadamard on two qubits costs 2 rotations and 4 T instead of 10 rotations; asking only "uniform state?" costs 1.

| Whole kinetic step per link | published (2 transforms + phase) | rotations | new | rotations | T, Toffolis | qubits | ratio at log2(1/eps) = 53 |
|---|---|---|---|---|---|---|---|
| Q8 | 102 + 9.2 log2(1/eps) | 8 | 46 + 2.3 log2(1/eps) | 2 | 0, 4 | 5 | 3.5 |
| BT | 490 + 133.4 log2(1/eps) | 116 | 220 + 5.8 log2(1/eps) | 5 | 34, 20 | 9 | 14.4 |
| BO | 1021 + 170.2 log2(1/eps) | 148 | 377 + 6.9 log2(1/eps) | 6 | 42, 40 | 15 | 13.5 |
| Delta(27) | 1306 + 161.0 log2(1/eps) | 140 | 156 + 9.2 log2(1/eps) | 8 | 12, 10 | 11 | 15.3 |
| Delta(54) | 2352 + 239.2 log2(1/eps) | 208 | 252 + 14.9 log2(1/eps) | 13 | 20, 16 | 10 | 14.4 |
| Sigma(36x3) | 4576 + 404.8 log2(1/eps) | 352 | 318 + 17.2 log2(1/eps) | 15 | 26, 22 | 13 | 21.1 |
| Sigma(72x3) | 15543 + 731.4 log2(1/eps) | 636 | 438 + 25.3 log2(1/eps) | 22 | 40, 28 | 16 | 30.5 |
| Sigma(216x3) | 27524 + 991.3 log2(1/eps) | 862 | 1164 + 46.0 log2(1/eps) | 40 | 82, 102 | 33 | 22.2 |

- Checked as complete circuits (register and ancillas, random state over all group elements) against exp(-i tau H_E) computed from the group: error at most 3e-14 for all eight groups, ancillas return to 0.
- The published transforms are not wrong; they do more. They are still needed wherever the irrep labels and matrix indices themselves are wanted. This step replaces them only inside exp(-i tau H_E).
- Upper bounds: neighbouring pieces were merged by hand, no optimiser was run, and flags are uncomputed with Toffolis.
- The scheme is the usual induction along a normal subgroup, stopped early; see the literature section below.

## Digits of the register

All circuits written here use D0 = exp(4 pi i/9) diag(1, w^2, w^2) (= C^-1 D) for the digit y and X0 = D0 V D0^-1 for u, instead of the D and X = D V D^-1 of arXiv:2611.08161. V, X0, D0 then
generate SL(2,3) acting on q, r without extra phases, which shortens the Sigma(216x3) kinetic step (130 -> 102 Toffolis, 44 -> 40 rotations), the multiplication and the trace. The group is the same;
**the circuits for Sigma(72x3) and Sigma(216x3) cannot be mixed with the published ones without a change of digits**, except the files in `circuits/qasm/phase`, which keep the published layout.

## Multiplication and trace (`experiments/multiply.py`, `experiments/trace_gate.py`)

| | multiplication, T: published | new (Toffolis) | inversion, published | trace, published | new | rotations |
|---|---|---|---|---|---|---|
| Q8 | 7 | 14 (2) | 7 | 73.6 + 9.2 log2(1/eps) | 32 + 2.30 log2(1/eps) | 2 |
| BT | 154 | 70 (10) | 28 | 101.2 + 12.65 log2(1/eps) | 70 + 3.45 log2(1/eps) | 3 |
| BO | 392 | 189 (27) | 112 | 350 + 4.6 log2(1/eps) | 163 + 4.60 log2(1/eps) | 4 |
| Delta(27) | 186 | 98 (14) | 76 | 148.8 + 4.45 log2(1/eps) | 60 + 2.30 log2(1/eps) | 2 |
| Delta(54) | 196 | 112 (16) | 90 | 1177.6 + 147.2 log2(1/eps) | 98 + 3.45 log2(1/eps) | 3 |
| Sigma(36x3) | 308 | 182 (26) | 119 | 378 + 8.05 log2(1/eps) | 233 + 4.60 log2(1/eps) | 4 |
| Sigma(72x3) | 1120 | 329 (47) | 637 | 1414 + 8.05 log2(1/eps) | 275 + 4.60 log2(1/eps) | 4 |
| Sigma(216x3) | 2548 | 483 (69) | 2065 | 30924 + 17.25 log2(1/eps) | 540 + 11.50 log2(1/eps) | 10 |

- Multiplication checked on every pair of elements (419904 for Sigma(216x3)), trace on every element (error at most 4e-15).
- For Q8 we need 2 Toffolis; the published 7 T correspond to one. We do not see how one is enough for our digits; not followed up. Multiplication plus inversion is 14 T either way.
- The Sigma(216x3) trace uses 40 ancillas here. With flags erased early and recomputed: 9 (section on fewer helper wires).

## No inversion gates (`experiments/loops.py`)

The multiplication gate run backwards is |g>|h> -> |g>|g^-1 h>: "invert, multiply, invert back" is one reversed multiplication, as subtraction is an adder run backwards. It puts the inverse on the left, and
tr(g1 g2 g3^-1 g4^-1) = tr((g4 g3)^-1 g1 g2). So: g4 onto g3, g1 onto g2, reversed g3 onto g2, trace gate, undo: 6 multiplications per plaquette, 3(d-1) per link, no inversions.
Published counts per link: 3(d-1) and 3(d-1) (arXiv:2612.19261), 6(d-1) and 3(d-1) (arXiv:2203.02823, arXiv:2611.08161).

Improved Hamiltonian (arXiv:2203.02823, classical couplings, so no bent loops):
- A closed loop of n links needs 2(n-1) multiplications: 10 for the 2x1 rectangle. Plaquette and rectangle multiply only neighbours in the chain 1..n, the connectivity assumed there.
- The two-link term is Eqs. (8), (9) of that paper: store U1 U2, kinetic step on link 1, undo. With the reversed multiplication it needs 2 multiplications, one kinetic step and no inversion.
- Checked: loops on 500 random link sets for all eight groups; the two-link term against exp(-i tau sum(1 - R1 L2)) for the six groups up to Sigma(36x3) (error at most 1e-14).

Benchmark totals with all new circuits (kinetic step, multiplication without inversion, trace, hopping), T gates. **These replace every "grouped" and "new" total above.**

| | pure gauge, published | new | staggered, published | new | Wilson, published | new | improved pure gauge, new |
|---|---|---|---|---|---|---|---|
| Q8 | 1.7e8 | 5.6e7 (3.0x) | 7.6e8 | 1.1e8 (7.1x) | 2.6e9 | 2.7e8 (9.6x) | 1.7e8 |
| BT | 1.4e9 | 1.7e8 (8.0x) | 2.3e9 | 3.5e8 (6.7x) | 5.3e9 | 8.9e8 (5.9x) | 5.5e8 |
| BO | 2.0e9 | 3.3e8 (6.0x) | 3.9e9 | 5.2e8 (7.5x) | 9.7e9 | 1.1e9 (8.8x) | 1.2e9 |
| Delta(27) | 1.7e9 | 2.0e8 (8.5x) | 3.7e9 | 3.8e8 (9.8x) | 9.6e9 | 9.1e8 (10.5x) | 6.7e8 |
| Delta(54) | 3.8e9 | 2.9e8 (13.4x) | 7.2e9 | 4.6e8 (15.5x) | 1.8e10 | 1.0e9 (17.2x) | 8.9e8 |
| Sigma(36x3) | 4.4e9 | 4.0e8 (10.8x) | 1.0e10 | 6.6e8 (15.1x) | 2.7e10 | 1.5e9 (18.6x) | 1.3e9 |
| Sigma(72x3) | 1.0e10 | 6.2e8 (16.1x) | 1.6e10 | 1.0e9 (16.4x) | 3.6e10 | 2.2e9 (16.5x) | 2.1e9 |
| Sigma(216x3) | 2.1e10 | 1.1e9 (18.8x) | 3.7e10 | 1.7e9 (22.5x) | 8.7e10 | 3.3e9 (26.2x) | 3.6e9 |

- Published improved Hamiltonian for Sigma(216x3): 6.8e10, so 19x less here. The improved Hamiltonian costs 3.0-3.6 times the Kogut-Susskind one with the new circuits.
- Staggered shares: multiplication 12-33%, kinetic step 21-32%, trace 7-20%, hopping and mass 32-50%. No single item dominates any more.
- Gain from one extra gate on top: T24 1.16-1.49 (pure gauge), 1.33-1.61 (staggered), 1.53-1.70 (Wilson); sqrt(T) and P(2pi/9) still lose (0.89-0.99).
- Aligning g and the step gains at most 1.09-1.55x with staggered fermions, 1.14-1.50x in pure gauge (Q8: 3.0x). The table in the next section uses the published transforms.
- "Published" totals use 3(d-1) multiplications and 3(d-1) inversions per link. Same T cost per Toffoli and rotation on both sides. The large ratios are for circuits that were never optimised for T count.

## What is known already (literature check, 2026-12-30)

- **Plaquette without inversions: known.** Gonzalez-Cuadra, Zache, Carrasco, Kraus, Zoller, arXiv:2203.15541, Eq. (6): six controlled multiplications, three of them daggered, one single-link gate, no inversion.
  The remark that U_x^dag gives the inversion is in Lamm, Lawrence, Yamauchi, arXiv:1903.08807, Sec. II. The primitive-gate papers list the inversion as a separate gate. Cite these; not a new result.
  Rectangle and two-link term without inversions: the two-link construction is arXiv:2203.02823 Eqs. (8), (9); dropping the inversions there is a direct consequence, not a separate claim.
- **Structure of the kinetic step: known.** Fourier transform of N, representation of N extended to G acting on the column index, then the transform of the quotient: this is Clifford theory / the little-group algorithm,
  as a circuit in Bruinsma, Posta, Stokvis, Grinko, Ozols, arXiv:2608.28573, Sec. 7 (nonabelian quotients allowed; discusses BT, BO and the SU(3) subgroups but gives no circuits for them). The factorisation with
  Weil operators as monomial matrices times small Fourier transforms is in Cheng, arXiv:2612.42441 (classical transforms, solvable groups).
- **Not found:** stopping the transform where the eigenvalues of H_E are already separated, or gate counts from doing so. Say "we are not aware of", not "first": titles, abstracts and passages of about 15 papers
  were checked, one planned search (irrep-label-only sampling) did not run, and citing lists were not followed.
- **Ours as far as we know:** the digit choice X0, D0, the explicit circuits and their counts. The hopping construction is arXiv:1607.08121 Eq. (67).

## QASM files (`circuits/qasm`, written by `experiments/qasm.py`)

OpenQASM 2.0 with qelib1.inc for every circuit made here: kinetic step, hopping step, multiplication and trace (8 groups each), phase gates for use after the published transform (7).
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

## Measured uncomputation, the two entanglers, qubits and depth (2026-12-31, `experiments/resources.py`)

The tables above pay 7 T per Toffoli, pay again for erasing, and count both mixed entanglers as one gate. That is the convention of the published counts, so those ratios stay. This section uses cheaper and more
honest rules for our own circuits, on all three architectures:

- Toffoli: 4 T (Jones, arXiv:1212.5069; Gidney, arXiv:1709.06648). A gate that always leaves its target in 0 is replaced by a measurement and a phase correction. Clifford, so free, for a b on bits and for a b, a^2 on trits.
  Which gates erase is found by running each circuit on a random superposition of all inputs (fermion modes of pure qutrits: random occupations).
- `e23` (a bit exchanges two levels of a qutrit) is the controlled charge conjugation L(C) up to qutrit shifts: one entangler.
- `e32` (qutrit value flips a qubit) is one L(C), 3 T_(3), measurements, and R = diag(1, 1, -1) half of the time if the target was not clean; erasing a flag is only that R. Checked for every outcome (`tests/test_resources.py`).
- T, T_(3) and R count one gate each, as before.

**The entangler exists in the literature as a proposal.** Sajith et al., arXiv:2505.18265: a qubit surface code is slid through a qutrit surface code, about d rounds, through the topological order D(S3); fault tolerance is argued for
local stochastic noise, circuit-level noise and a threshold are left open. Marecek and Lawrence, arXiv:2612.07095: which gates L(C) makes exactly, and a cost model. Huang et al., arXiv:2510.20890: lattice surgery through D(S3).
Chen et al., arXiv:2411.09697: L(C) between a Shor code and a qutrit code. (Relevant passages read, not every proof.) Price: in the model of arXiv:2612.07095 nine L(C) with five patches kept alive cost 18 times a native D4 CCZ gadget,
so 2 CCZ gadgets per L(C) with idle patches included; two patches for d rounds against three patches for d rounds would be 2/3. The error suppression in the non-Abelian phase is unknown, so give results as a function of the price.

Totals (T, T_(3), R; `tab_lgt_resources.tex`), mixed without the entanglers, and the price in T at which mixed and qubit circuits are equal:

| | pure: qubit | mixed | equal at | staggered: qubit | mixed | equal at | Wilson r = 1: qubit | mixed | equal at |
|---|---|---|---|---|---|---|---|---|---|
| Delta(27) | 1.5e8 | 4.7e7 | 112 | 3.1e8 | 1.2e8 | 55 | 4.9e8 | 2.3e8 | 47 |
| Delta(54) | 2.2e8 | 7.9e7 | 47 | 3.8e8 | 1.6e8 | 41 | 5.7e8 | 2.6e8 | 39 |
| Sigma(36x3) | 2.9e8 | 9.2e7 | 33 | 5.4e8 | 1.7e8 | 26 | 8.1e8 | 2.7e8 | 24 |
| Sigma(72x3) | 4.4e8 | 1.1e8 | 36 | 8.1e8 | 1.9e8 | 34 | 1.2e9 | 3.0e8 | 33 |
| Sigma(216x3) | 7.9e8 | 3.1e8 | 35 | 1.3e9 | 3.9e8 | 39 | 1.8e9 | 5.0e8 | 41 |

- Measured uncomputation saves the qubit circuits 7-45% (least with Wilson fermions, most for the improved Hamiltonian), the pure qutrit circuits (U_S) 7-20%. The mixed circuits still gain 3-23% although each `e32` now carries its T_(3).
- Including entanglers at 8 T each, Sigma(216x3): 4.2e8, 5.8e8, 7.6e8 (pure, staggered, Wilson), 1.9 to 2.4 times below qubits; at 20 T: 5.8e8, 8.5e8, 1.15e9, 1.4 to 1.6 times below.

Lattice, 10^3 sites, staggered (`resources.lattice`). Layers: one step, everything that commutes and does not overlap at once; a layer is one non-Clifford gate deep, rotations count as one layer here but take about 73 T one after the
other. Upper bounds: gates are placed as early as possible in the given order, no reordering. Wires in use at the same time, helpers reused as soon as they are 0:

| | state | serial helpers | parallel, all wires | layers, of them rotations |
|---|---|---|---|---|
| Delta(27) qubit | 21000 qubits | 5 | 36000 | 381, 94 |
| Delta(27) mixed | 3000 qubits, 9000 qutrits | 5 + 1 | 18000 + 12000 | 358, 44 |
| Sigma(36x3) qubit | 27000 | 17 | 42000 | 824, 150 |
| Sigma(36x3) mixed | 9000 + 9000 | 21 + 3 | 33000 + 12000 | 1107, 46 |
| Sigma(72x3) qubit | 30000 | 20 | 51000 | 1359, 229 |
| Sigma(72x3) mixed | 12000 + 9000 | 24 + 8 | 39000 + 27000 | 1251, 47 |
| Sigma(216x3) qubit | 36000 | 41 | 102000 | 1984, 311 |
| Sigma(216x3) mixed | 12000 + 12000 | 48 + 9 | 105000 + 33000 | 1869, 47 |

- The mixed circuits have 2 to 7 times fewer rotation layers; since a rotation is about 73 T deep, that dominates the depth. For the largest group they do not save wires when everything runs in parallel.
- These are logical wires. No code distance, routing or factories.

## One whole Trotter step (`experiments/trotter.py`, files in `circuits/trotter`)

All parts in one circuit with shared helper wires: kinetic steps, loop (multiplications, trace, multiplications undone), hopping with the Jordan-Wigner strings through other sites, staggered mass.

| | amplitudes | against the exact exponentials | gauge transformation of every site | error against exp(-iHt), 1, 2, 4, 8 steps |
|---|---|---|---|---|
| Q8, open plaquette, 4 sites, qubits | 286720 | 1e-14 | 2e-15 | 0.0379, 0.0189, 0.0094, 0.0047 |
| Delta(27), 2 sites, 2 links, qubits | 14580 | 1e-14 | 3e-15 | 0.0398, 0.0199, 0.0099, 0.0050 |
| Delta(27), the same, mixed | 14580 | 1e-14 | 3e-15 | the same |
| Delta(27), compact circuits, qubits and mixed | 14580 | 1e-14 | 3e-15 | the same |
| Delta(54), 2 sites, 2 links, qubits / mixed | 58320 | 3e-14 / 1e-14 | 3e-15 | 0.0361, 0.0180, 0.0090, 0.0045 |
| Sigma(36x3), the same, qubits / mixed | 233280 | 4e-14 / 8e-15 | 3e-15 | 0.0346, 0.0173, 0.0086, 0.0043 |
| Sigma(72x3), the same, qubits / mixed | 933120 | 6e-14 / 1e-14 | 4e-15 | 0.0447, 0.0223, 0.0111, 0.0056 |
| Sigma(216x3), compact circuits, qubits / mixed | 8398080 | 7e-14 / 1e-14 | 4e-15 | 0.0338, 0.0169, 0.0084, 0.0042 |

- Random states over all links at half filling. The circuits are read back from the files. The error halves with the step, so the pieces add up to the intended H, with consistent signs and link directions.
- The counts of the assembled circuits equal the sum of the parts used in the cost model.
- "Compact": kinetic step and trace gate from `circuits/compact`. The standard circuits of Sigma(216x3) need too many wires for the simulator (69 qubits; 87 bits of index for the mixed one).
- All five SU(3) groups are covered on all three architectures. BT, BO and Wilson fermions: below.

Pure qutrits and Wilson fermions (r = 1). "Triangle": 3 sites, links 0->1, 1->2, 0->2, so one string passes a site. "Circle": 2 sites, links 0->1 and 1->0 in the same direction k, which share the spin rotations of both sites; the
second link closes the line and has a string over 12 modes. "Ring": the two links have directions 1 and 2, no sharing.

| Case, particles | Amplitudes | Error, qubits / mixed / pure qutrits | Gauge | Error of 1, 2, 4, 8 steps, t = 0.2 | Wires in use: qubits / qubits + qutrits / qutrits |
|---|---|---|---|---|---|
| Delta(27) ring, staggered, 3 | 14580 | above / above / 3e-14 | 3e-15 | as above | - / - / 20 |
| Delta(54) ring, staggered, 3 | 58320 | above / above / 5e-14 | 3e-15 | as above | - / - / 28 |
| Sigma(36x3) ring, staggered, 3 | 233280 | above / above / 6e-14 | 3e-15 | as above | - / - / 31 |
| Sigma(72x3) ring, staggered, 3 | 933120 | above / above / 8e-14 | 4e-15 | as above | - / - / 34 |
| Sigma(216x3) ring, staggered, 3 | 8398080 | above / above / 1e-13 | 4e-15 | as above | - / - / 49 |
| Delta(27) triangle, staggered, 2 | 708588 | 2e-14 / 2e-14 / 4e-14 | 4e-15 | 0.0392, 0.0195, 0.0098, 0.0049 | 32 / 14+10 / 26 |
| Delta(27) ring, Wilson, 2 | 201204 | 6e-14 / 6e-14 / 6e-14 | 4e-15 | 0.0274, 0.0137, 0.0068, 0.0034 | 41 / 29+7 / 38 |
| Delta(27) circle, Wilson, k = 1, 2, 3, 2 | 201204 | 4e-14 / 4e-14 / 5e-14 | 4e-15 | 0.0259, 0.0129, 0.0064, 0.0032 | 41 / 29+7 / 41 |
| Delta(54) ring, Wilson, 1 | 69984 | 7e-14 / 7e-14 / 8e-14 | 3e-15 | 0.0192, 0.0096, 0.0048, 0.0024 | 43 / 33+7 / 46 |
| Sigma(36x3) ring, Wilson, 1 | 279936 | 9e-14 / 5e-14 (compact) / 1e-13 | 3e-15 | 0.0179, 0.0089, 0.0045, 0.0022 | 57 / 33+9 / 49 |
| Sigma(72x3) ring, Wilson, 1 | 1119744 | 1e-13 / 5e-14 (compact) / 1e-13 | 4e-15 | 0.0269, 0.0134, 0.0067, 0.0034 | 62 / 38+14 / 52 |

- With 1 or 2 particles, or pure qutrits, the plain gate counts are compared with the parts, because which gates only erase depends on the occupations that occur. They agree in every case, for pure qutrits after adding the strings.
- So checked as assembled circuits: the two-component Wilson hop, the sharing of spin rotations between the two links of a site, 2 T per spin rotation on qubits, signs between and across sites. Wilson steps were run with few
  particles (1 for the larger groups); the hopping terms themselves were checked with up to 22 particles before (pure qutrits) or on all occupations of one component (qubits, mixed).

## Fewer helper wires, and wires against depth (2026-12-31, `experiments/schedule.py`, files in `circuits/compact`)

Flags are erased as soon as the room is needed and computed again later. The order is found by beam search with a limit on the number of flags held; not proved optimal. Rule for the saved circuits: fewest wires with at most 10% more
gates (rotation 73 T, Toffoli 4, entangler 8 T). Every file is read back and compared with the exact operator on a random state over all group elements: error at most 3e-14, helpers return to 0.

Sigma(216x3), wires in use including the register; T depth has a rotation as 73 layers:

| | before | after | gates |
|---|---|---|---|
| kinetic, qubits | 33 qubits, 64 AND, T depth 2121 | 17 qubits, 72 AND, 2556 | +1% |
| trace, qubits | 52 qubits, 39 AND, 99 | 20 qubits, 53 AND, 776 | +6% |
| kinetic, mixed | 34 qubits + 11 qutrits, 47 AND, 29 entanglers, 404 | 13 + 11, 67 AND, 30 entanglers, 871 | +7% |
| trace, mixed | 51 + 5, 24 AND, 21 entanglers, 122 | 17 + 5, 42 AND, 21 entanglers, 795 | +7% |

One gate at a time, the helpers of a whole lattice step fall from 41 to 9 qubits, and from 48 qubits + 9 qutrits to 14 + 9. The other groups gain less, some nothing (json files in `circuits/compact`).

Parallel step, 10^3 sites, staggered, Sigma(216x3) (`python -m swiftbot.experiments.schedule curve qubit "Sigma(216x3)"`). "Batches" = gates that could run at once are done in so many groups; costs no gates.
Selected points of the curve; the state itself needs 36000 qubits, or 12000 qubits + 12000 qutrits:

| qubits | T depth | gates | how |
|---|---|---|---|
| 102000 | 24376 | | as before |
| 56500 | 24811 | +0.3% | compact kinetic step |
| 46250 | 27961 | +0.3% | and kinetic in 2 batches, trace in 2 |
| 41125 | 34261 | +0.3% | and kinetic in 4, trace in 4 |
| 39000 | 46309 | +1.0% | compact trace too, kinetic in 6, trace in 2 |

| mixed: qubits + qutrits | T depth | gates | how |
|---|---|---|---|
| 105000 + 33000 | 5253 | | as before |
| 36000 + 17250 | 6465 | 0 | old circuits, kinetic in 4 batches |
| 24000 + 16500 | 8813 | 0 | old circuits, kinetic in 8, trace in 2 |
| 19500 + 17250 | 10529 | +2.3% | compact kinetic step, kinetic in 4, trace in 4 |
| 15750 + 14625 | 24669 | +4.1% | both compact, kinetic in 8, all others in 2 |

- The kinetic step sets the size of the parallel schedule, not the trace gate: 3000 kinetic steps can run at once, but only 500 trace gates.
- Qubits: the compact kinetic step is nearly free. Mixed: batches alone do most of it, because the compact circuit loses its parallel rotations; it pays below about 50000 wires.
- At comparable points the mixed circuits need fewer wires and 3 to 4 times less depth than qubits (40500 wires at 8813 against 41125 at 34261). One qutrit is counted as one wire, an entangler as one layer.
- Logical wires only: no code distances, routing or factories.

### Pure qutrits (`experiments/schedule3.py`, files in `circuits/compact/pure`)

Same idea with sums mod 3. Every helper value is followed as a table over the register states that occur, so a value can be computed and erased in any way that gives the same table (also after the register has changed).
One helper wire can collect several products k += a b; it is erased with ONE measurement of k and a Clifford correction omega^(m a b) per product, one after the other, each when its factors are there. Random search with a limit on the
helper wires (up to about 25 minutes of processor time per limit), not proved optimal. Same rule: fewest wires with at most 10% more gates, a synthesised gate = 73. Errors after reading back the files: at most 5e-14, helpers return to 0.

| qutrits in use, with the register; T_(3); T depth | kinetic before | after | gates | trace before | after | gates |
|---|---|---|---|---|---|---|
| Delta(27) | 11; 23; 90 | 7; 32; 98 | +9% | 10; 15; 85 | 8; 21; 85 | +7% |
| Delta(54) | 18; 53; 257 | 9; 80; 347 | +8% | 15; 29; 99 | 10; 41; 178 | +7% |
| Sigma(36x3) | 20; 76; 274 | 12; 115; 359 | +8% | 19; 46; 116 | 12; 61; 194 | +8% |
| Sigma(72x3) | 22; 112; 299 | 14; 157; 397 | +8% | 20; 54; 124 | 13; 66; 203 | +6% |
| Sigma(216x3) | 36; 218; 521 | 17; 316; 914 | +10% | 35; 105; 152 | 20; 148; 497 | +9% |

Found but above the gate limit: Sigma(216x3) kinetic with 15 qutrits (+14%), 16 (+10.1%).

Parallel step, 10^3 sites, staggered, Sigma(216x3), selected points; the state itself needs 24000 qutrits. The fermion signs through other sites are included (below):

| qutrits | T depth | gates | how |
|---|---|---|---|
| 111000 | 4278 | | as before |
| 54000 | 4671 | +4.3% | compact kinetic step |
| 53000 | 5320 | 0 | old circuits, kinetic in 3 batches |
| 39000 | 5585 | +4.3% | compact kinetic step in 2 batches |
| 32000 | 8325 | +4.3% | compact, kinetic in 4, trace in 2 |

- Batches alone do as well as the compact circuit down to about 53000 wires; below that the compact kinetic step is needed.
- Against the mixed circuits at about the same number of wires: 38000 qutrits at depth 6499 and 19500 + 17250 wires at 10529. This counts a qutrit as one wire, T_(3) as one layer, and a synthesised qutrit gate as 73 layers like a qubit
  rotation. For the U_S words that is an assumption: no algorithm finds them.
- Fermion signs: m + 1 = 4 helper qutrits per site for staggered fermions, and at most 84 layers per direction on 10^3 sites, 252 of the 2982 layers of a step (2027-01-01: tree over the rows; row by row it was 390 per direction
  with the same gates and helpers). They run while nothing else does and do not set the number of wires. Wilson fermions: 96 layers per direction (was 444), next section.
- New in the counter (`resources.erasing`): erasing a sum is one measurement. It saves 3 to 6 T_(3) per multiplication for the four larger groups and 6 in the old Sigma(216x3) kinetic step. The totals table of the pure qutrit circuits
  counts without measurements and does not change; qubit and mixed numbers do not change either.
- Whole steps with these circuits: case "... ring pure compact" in `experiments/trotter.py`. Errors: Delta(27) 3e-14, Delta(54) 6e-14, Sigma(36x3) 7e-14, Sigma(72x3) 9e-14; 17, 20, 24, 27 qutrits at once instead of 20, 28, 31, 34; same Trotter errors. Sigma(216x3): 2e-13 on 8398080 amplitudes, 33 qutrits at once, 8681 gates, Trotter errors 0.0338, 0.0169, 0.0084, 0.0042.

### Wilson fermions, wires against depth (2026-12-31, `resources.lattice(..., matter="W1")`, `schedule curve ... W1`)

r = 1, 10^3 sites. Per direction: spin rotations of all sites, 2 rounds of links, spin rotations back. On mode qubits the two hopping components of a link run one after the other; on pure qutrits both are in one circuit (spin rotation: 4 N T per
site on qubits; 36 T_(3), 42 R, 6 synthesised gates on qutrits). Sigma(216x3), selected points; the state needs 45000 qubits, 21000 qubits + 12000 qutrits, or 33000 qutrits:

| | wires | T depth | gates | how |
|---|---|---|---|---|
| qubits | 111000 | 44884 | | old circuits, all at once |
| | 65500 | 45319 | +0.2% | compact kinetic step |
| | 54000 | 49657 | +0.2% | and kinetic in 2 batches, trace in 4 |
| | 48000 | 66817 | +0.7% | both compact, kinetic in 6, trace in 2 |
| mixed | 114000 + 33000 | 8625 | | old circuits, all at once |
| | 45000 + 17250 | 9837 | 0 | old circuits, kinetic in 4 |
| | 33000 + 16500 | 12185 | 0 | old circuits, kinetic in 8, trace in 2 |
| | 28500 + 17250 | 13901 | +1.7% | compact kinetic step, kinetic in 4, trace in 4 |
| pure qutrits | 120000 | 5520 | | old circuits, all at once |
| | 63000 | 5913 | +2.5% | compact kinetic step |
| | 48000 | 6827 | +2.5% | and kinetic in 2 |
| | 41000 | 9675 | +3.3% | kinetic in 4, trace in 2, parities inside the sites in 2 groups |

- At 48000 wires: qubits 66817 deep, pure qutrits 6827; mixed 12185 at 49500. Same caveats as above: one qutrit counts as one wire, synthesised qutrit gates are taken as deep as qubit rotations, an entangler is one layer.
- The qubit depth is set by rotations one after the other (587 rotation layers; 83 mixed, 24 pure qutrits).
- Parities for the signs on pure qutrits: 13 helpers per site (12 modes) if all are kept. Erasing those inside a site early costs 30 T_(3) per site and direction (+0.8% gates) and needs 1 + 10/b helpers per site (at least 3) with b groups.
  Checked as a circuit (`tests/test_strings.py`).
- Measured counts of the pure qutrit Wilson hops now use larger samples (100 to 200 states instead of 24, which missed up to 4 T_(3) per circuit, below 0.1% of the totals). They are then exactly core + 4 spin rotations.

### More whole steps (2026-12-31)

| Case, particles | Amplitudes | Error | Gauge | Error of 1, 2, 4, 8 steps, t = 0.2 |
|---|---|---|---|---|
| Q8 ring, staggered, 2, qubits | 384 | 6e-15 | 1e-15 | 0.0304, 0.0152, 0.0076, 0.0038 |
| BT ring, staggered, 2, qubits | 3456 | 2e-14 | 2e-15 | 0.0292, 0.0146, 0.0073, 0.0037 |
| BO ring, staggered, 2, qubits | 13824 | 3e-14 | 3e-15 | 0.0279, 0.0140, 0.0070, 0.0035 |
| BT triangle, staggered, 3, qubits | 276480 | 3e-14 | 3e-15 | 0.0294, 0.0147, 0.0073, 0.0037 |
| Q8 ring, Wilson, 2, qubits | 7680 | 4e-14 | 3e-15 | 0.0207, 0.0103, 0.0052, 0.0026 |
| BT ring, Wilson, 2, qubits | 69120 | 6e-14 | 3e-15 | 0.0190, 0.0095, 0.0047, 0.0024 |
| BO ring, Wilson, 2, qubits | 276480 | 7e-14 | 4e-15 | 0.0170, 0.0085, 0.0042, 0.0021 |
| Sigma(216x3) ring, Wilson, 2, qubits (compact) | 10077696 | 1e-13 | 4e-15 | 0.0170, 0.0085, 0.0043, 0.0021 |
| Sigma(216x3) ring, Wilson, 2, mixed (compact) | 10077696 | 4e-14 | 4e-15 | 0.0170, 0.0085, 0.0043, 0.0021 |
| Sigma(216x3) ring, Wilson, 2, pure qutrits (compact) | 10077696 | 2e-13 | 4e-15 | 0.0170, 0.0085, 0.0043, 0.0021 |

Sigma(216x3) Wilson ring, wires at once: 55 qubits; 44 qubits + 17 qutrits; 51 qutrits.

Counts equal the sum of the parts in every case.

## Not done

Fewer helper qutrits in the mixed kinetic step (7 for Sigma(216x3), unchanged); circuit optimiser runs.
