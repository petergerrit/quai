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
  The table compares unlike methods: measurement-assisted synthesis for T, our search counts (no measurement) for the new gate.
- **For sqrt(T) a measurement-assisted method is published** (second check of the referee round, 2027-01-01): fallback synthesis, Kliuchnikov, Lauter, Minko, Paetznick, Petit, arXiv:2203.10064, Tab. 1: on average
  0.42 log2(1/eps) + 2.68 gates per rotation with T, sqrt(T) and T^(3/2) counted one each; Clifford+T by the same method 1.03 log2(1/eps) + 5.75. With it the sqrt(T) column becomes 1.40-2.55, 1.45-2.62 and 1.49-2.67 against the T
  baseline above, and 1.31-2.21, 1.35-2.27 and 1.38-2.30 with the same method on both sides: **sqrt(T) gains if it costs as much as a T.** Two cautions. Our own counts take the powers of sqrt(T) by repetition (T^(3/2) is two gates),
  1.19 to 1.25 times more gates, so the factors are somewhat smaller in that counting (estimate, not run). And in the same table sqrt(T) at the price of four T gives no gain at all (3.03 against 3.02 log2(1/eps) without measurement,
  1.04 against 1.03 with). For P(2pi/9) and T24 no such method is known to us; there the two columns bracket the answer only if a measurement-assisted method would gain about as much as it does for T.
- The gain is smallest for the largest groups, where Toffolis take half the cost (Sigma(216x3)).
- P(2pi/9) gains almost nothing from root phases on qubits. The Sigma(72x3) transform has 62 rotations (arXiv:2611.08161, Tab. IX: 38, 2, 8 and 14 for the Delta(27), V^2, V and X levels); in the Delta(27) level 8 are cube-root
  phases (two omega^(qr) at 4 R_Z) and 30 belong to three qutrit Hadamards (3 T + 10 R_Z each, App. D there). The other 24 were not classified; the figures of that appendix show more cube-root phases among them. The table counts
  every rotation as generic. With the 16 cube-root phases per link done exactly (3 gates each) the pure-gauge entry is 1.05 for Delta(27) and 0.98-0.99 for the other SU(3) groups, and with fermions at most 0.99. Trace, kinetic and
  hopping rotations have generic angles.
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
- k += a b (qutrits) takes 4 T_(3), not 30, from 24abc = (a+b+c)^3 - (a+b-c)^3 - (a-b+c)^3 - (-a+b+c)^3. **Known, cite it, do not claim it:** Bocharov, Cui, Roetteler, Svore,
  arXiv:1512.03824, Sec. 5.3: omega^(ijk) from four P9 gates and Clifford gates (their Eq. (7) and their circuit for the doubly controlled Z), and |i, j, k> -> |i, j, k + i j> by a Hadamard on the target. P9 is T_(3) up to
  a Clifford gate. arXiv:2204.13681 (App. B) builds the same phase with 18 T; prime d > 3: arXiv:1902.05634. Ours is only its use in these circuits, against 30 T_(3) per ccsum in arXiv:2611.08161. This alone would lower the
  published counts. (Referee round of 2027-01-01; before, this line said we had not found it for qutrits.)
- Bit times qutrit takes one entangler and no T_(3): (-1)^c b - b = c b mod 3. A controlled swap of two qutrits is one entangler, because the swap is a sign of a - b.
- p + q r is invariant under the SL(2,3) part, so its phases cost two products k += a b in total (8 T_(3)).
- On the column index V, X0 and X0 V are products of three quadratic phases S(a) H S(b) H^dag S(c) without extra phase, so the controlled matrices are exact. **The kinetic step has no rotation
  except those with the time step in the angle** (10 instead of 40 for Sigma(216x3)).

Total non-Clifford gates, all new circuits on both sides, T_(3) and T counted the same, entanglers separate. The Wilson column is the four-component count (four hopping components and four spin rotations per link, as
published); the count with r = 1 and two components is in the totals under "Shorter fermion circuits":

| | pure: mixed / qubit | staggered | Wilson | improved pure | entanglers, pure | break-even, pure |
|---|---|---|---|---|---|---|
| Delta(27) | 5.0e7 / 2.0e8 (4.0x) | 1.3e8 / 3.8e8 (2.9x) | 3.8e8 / 9.1e8 (2.4x) | 1.4e8 / 6.7e8 (4.9x) | 1.8e6 | 84 T |
| Delta(54) | 8.7e7 / 2.9e8 (3.3x) | 1.7e8 / 4.6e8 (2.7x) | 4.4e8 / 1.0e9 (2.3x) | 2.3e8 / 8.9e8 (3.8x) | 3.9e6 | 51 T |
| Sigma(36x3) | 1.1e8 / 4.0e8 (3.7x) | 1.8e8 / 6.6e8 (3.6x) | 4.2e8 / 1.5e9 (3.5x) | 3.1e8 / 1.3e9 (4.2x) | 7.2e6 | 41 T |
| Sigma(72x3) | 1.4e8 / 6.2e8 (4.5x) | 2.1e8 / 1.0e9 (4.7x) | 4.6e8 / 2.2e9 (4.8x) | 3.9e8 / 2.1e9 (5.4x) | 1.0e7 | 47 T |
| Sigma(216x3) | 4.0e8 / 1.1e9 (2.8x) | 4.8e8 / 1.7e9 (3.4x) | 7.3e8 / 3.3e9 (4.5x) | 1.1e9 / 3.6e9 (3.1x) | 1.9e7 | 38 T |

Break-even: the cost of one mixed entangler, in T, at which the qubit version is as cheap (pure gauge).

**What this means for the gate-set paper.**
- Mixed qutrit-qubit for Sigma(216x3): 4.0e8; see the next section for pure qutrits. The old statement (T_(3) and U_S, 1.2e10, against 2.1e10 for qubits: our recount with 3(d-1) multiplications; the paper prints 2.3e10 with 6(d-1)) described the published circuits and is replaced.
- **U_S has no use in the mixed circuits:** no two-level qutrit rotation is left. T_(3) is used exactly, for arithmetic. All remaining rotations are single-qubit ones with free angles, and a better qubit
  gate for them (T24) gains 1.3 to 1.7 on top.
- The application asks for exact arithmetic gates (T_(3), Toffoli) and one good gate for generic angles. Q_T describes only the second.
- Open assumptions: T_(3) and T cost the same; the entanglers have an exact fault-tolerant implementation (proposals exist, see "Measured uncomputation" below).
- T24 numbers continue counts measured at 1e-2..1e-4 to 1e-16, as before.

## Pure qutrit circuits (`experiments/pure_qutrit.py`, files in `circuits/pure_qutrit`)

Every wire is a qutrit, so there is one code and there are no mixed entanglers. All four gates, all five SU(3) groups; every file read back, simulated and compared with the exact operator (error at most 6e-12;
the multiplication on all pairs). Entries: T_(3) / one-qutrit gates that must be synthesised.

| | multiply | kinetic step | trace | hopping | qutrits (largest circuit) |
|---|---|---|---|---|---|
| Delta(27) | 4 / 0 | 38 / 1 | 30 / 1 | 386 / 3 | 12 |
| Delta(54) | 26 / 0 | 82 / 4 | 50 / 2 | 418 / 3 | 18 |
| Sigma(36x3) | 48 / 0 | 128 / 6 | 76 / 2 | 446 / 3 | 20 |
| Sigma(72x3) | 70 / 0 | 178 / 6 | 84 / 2 | 472 / 3 | 22 |
| Sigma(216x3) | 90 / 0 | 364 / 11 | 170 / 5 | 490 / 3 | 36 |

Qutrits: wires of the largest of the four current files (with the first hopping circuit it was 27, 28, 29, 30, 36). One Wilson link file has 30, 33, 37, 39, 41.

Why it works:
- Digits x = Z^s V_j^f D0^[y], V_j = D0^j V D0^-j: conjugation with D0 shifts j, and the coefficients of the shears are linear in j and F = (-1)^s f. A literal translation of the bits t, u would be much worse.
- Bits a, b: a b = 2(a+b)^2 + (a+b), 3 T_(3). A CNOT is not free on bits stored in qutrits (6 T_(3): Bocharov, Roetteler, Svore, arXiv:1605.02756, as credited in arXiv:2603.04548, Lemma 4, which tabulates it with the AND at 3 T_(3)); a two-level Hadamard contains sqrt(1/2) and is never exact, so it is synthesised.
- A synthesised diagonal gate has two free angles, so the eigenvalue classes need half as many gates as on qubits.
- Trace: x is conjugated to V^f Z^s or D0^[y] Z^s first; then the trace depends on one trit.
- Hopping (first version, replaced by the shorter one below): a site's eight colour states fit in two qutrits, and the link acts on them by the same exact circuit as in the kinetic step: no synthesis for the group element (the mixed circuit before that had 8, 16 and 16 qubit rotations for it for the three Sigma groups and none for Delta(27) and Delta(54); 14, 22 and 22 with the 6 of the hop), 3 for the hop.

Total non-Clifford gates, pure gauge / staggered (staggered mixed and pure qutrit values are from the first version; current ones under "Shorter fermion circuits", strings included):

| | qubit | mixed (entanglers extra) | pure qutrit, U_S | pure qutrit, T_(3) only | pure qutrit, R by known algorithm |
|---|---|---|---|---|---|
| Delta(27) | 2.0e8 / 3.8e8 | 5.0e7 / 1.3e8 | 3.2e7 / 1.3e8 | 5.6e7 / 1.9e8 | 1.0e8 / 6.3e8 |
| Delta(54) | 2.9e8 / 4.6e8 | 8.7e7 / 1.7e8 | 9.9e7 / 2.0e8 | 1.7e8 / 3.2e8 | 5.2e8 / 1.1e9 |
| Sigma(36x3) | 4.0e8 / 6.6e8 | 1.1e8 / 2.7e8 | 1.5e8 / 2.5e8 | 2.5e8 / 4.0e8 | 8.5e8 / 1.4e9 |
| Sigma(72x3) | 6.2e8 / 1.0e9 | 1.4e8 / 3.8e8 | 1.8e8 / 2.8e8 | 2.8e8 / 4.3e8 | 8.8e8 / 1.4e9 |
| Sigma(216x3) | 1.1e9 / 1.7e9 | 4.0e8 / 6.5e8 | 3.2e8 / 4.3e8 | 5.2e8 / 6.8e8 | 1.5e9 / 2.1e9 |

**The answer depends on synthesis.**
- U_S and T_(3) columns: number of gates from the counting law, extrapolated to the precision per gate, 2e-15 to 3e-14 depending on group and matter (4e-15 for Sigma(216x3) pure gauge). No algorithm is known that finds such words at this precision. The qubit column uses a known method.
- With a known algorithm (R, 3.2 + 5.139 log3(1/eps) per two-level rotation; two per diagonal gate, six per other gate, an upper bound), pure qutrits beat qubits only for Delta(27) pure gauge and are
  0.44 to 0.8 times as good otherwise. Like for like at the counting-law level: qubits with T24 need 8.7e8 for Sigma(216x3) pure gauge, qutrits with U_S 3.2e8.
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

- Signs: (-1)^(a b) for two modes is one R = diag(1, 1, -1) on a + b, instead of 14 T_(3) and a borrowed state. Known, cite it: arXiv:2603.04548, App. D, Lemma 5 (the qubit CZ from one R by the same sum). R counts as one gate, like T, T_(3) and U_S (user, 2026-12-30: assume equal cost for now).
- Packing three modes into (k, c): 19 T_(3) instead of 49, with c = minus the missing colour for two particles. C^q and omega^p act on the modes and are Clifford, E^r is one product.
- Spinor order 2, 3, 1, 0: 140 R per link, tied with 3, 2, 0, 1; the other two orders in which the hopping modes of the two sites are neighbours need 158 (rerun 2027-01-01). The current code does not build orders with other modes
  in between, and the earlier statement "fewest of the 48 orders tried" has no record, so it is dropped.
- Per link: staggered 102 to 206 T_(3) + 10 R + 3 synthesised (before: 386 to 490 + 3). Wilson 276 to 484 T_(3) + 140 R + 18 synthesised (before: 1448 to 1656 + 18). Mass: 2 and 6 diagonal gates per site, no T_(3).
- With T_(3) only, an R costs 14 T_(3); then the first Wilson circuit (commit e925b75) is cheaper, 7.3e8 to 1.2e9 (strings not included).
- **Mixed circuits, same idea** (`mixed.packed_element`, the three Sigma groups): the three mode bits are packed into qutrits (k, c) with 13 entanglers and no T (16 before the stored flag of 2026-12-31), where V and X0 are products of quadratic phases, so the group
  element needs no rotation (8 to 16 before, without the 6 rotations of the hop). Hopping, T_(3) / T / rotations / entanglers: Sigma(36x3) 20 / 28 / 6 / 76 (before 0 / 104 / 14 / 20), Sigma(72x3) 26 / 28 / 6 / 84 (0 / 124 / 22 / 28), Sigma(216x3)
  44 / 28 / 6 / 84 (6 / 124 / 22 / 40); since 2026-12-31 12 entanglers fewer each (one stored flag in `pack`). Exact on all group elements and all occupations (error 7e-15). Worth it if an entangler costs less than 13, 26 and 35 T (10, 20 and 25 before the stored flag). For Delta(27) and Delta(54) the old circuit is kept: it has no such rotations.
- **With both sides reworked, pure qutrits with U_S and mixed circuits are close: neither wins everywhere.** Staggered: qutrit/mixed 0.68, 0.94, 1.17, 1.15, 0.81 in the order of the table; Wilson r = 1: 1.29, 1.36, 1.55, 1.51, 1.06 (current circuits, strings included).
  Counting each mixed entangler as one gate adds at most about 10% to the mixed totals (12% in the four-component Wilson count); it only tips the near tie for Sigma(216x3) Wilson (6.3e8 mixed, 6.2e8 qutrit). Mixed has the advantage that its rotations use a known algorithm; the U_S column does not.
- Qubit fermion circuits were not reworked: signs are Clifford there already, and the packing uses qutrit arithmetic.

Totals, non-Clifford gates:

| | staggered: qubit | mixed | U_S | T_(3) only | R | Wilson r = 1: qubit | mixed | U_S | T_(3) only | R |
|---|---|---|---|---|---|---|---|---|---|---|
| Delta(27) | 3.8e8 | 1.3e8 | 8.8e7 | 1.8e8 | 5.9e8 | 5.7e8 | 2.4e8 | 3.0e8 | 8.6e8 | 3.0e9 |
| Delta(54) | 4.6e8 | 1.7e8 | 1.6e8 | 3.0e8 | 1.0e9 | 6.7e8 | 2.8e8 | 3.8e8 | 9.9e8 | 3.5e9 |
| Sigma(36x3) | 6.6e8 | 1.8e8 | 2.2e8 | 3.8e8 | 1.4e9 | 9.5e8 | 2.8e8 | 4.4e8 | 1.1e9 | 3.8e9 |
| Sigma(72x3) | 1.0e9 | 2.1e8 | 2.5e8 | 4.2e8 | 1.4e9 | 1.4e9 | 3.2e8 | 4.8e8 | 1.1e9 | 3.8e9 |
| Sigma(216x3) | 1.7e9 | 4.8e8 | 3.9e8 | 6.6e8 | 2.1e9 | 2.2e9 | 5.9e8 | 6.2e8 | 1.4e9 | 4.5e9 |

Pure qutrit columns corrected on 2026-12-31: they now contain the Jordan-Wigner strings (next section), which raises the U_S and T_(3) columns by 1-6% and the R column by less than 1%. Ratios quoted in the bullets above are from before that unless they say otherwise.

### Jordan-Wigner strings with mode qutrits (2026-12-31, `experiments/strings.py`)

Until now all columns took the strings through other sites as free. That holds for mode qubits (qubit and mixed circuits), where a parity is Clifford. It does not hold for mode qutrits: the sum mod 3 is free, the parity is not.

- Remedy: change the mode order between the directions, so that the links of the current direction join neighbours. The change of order is the sign (-1)^(sum of p p' over exchanged pairs of sites), p = parity of a site, and
  parities in a tree over the rows give it with a constant number of gates per site and a depth of order log(rows) + columns. Three changes bring back the first order: one per link and step.
- Cost per link, upper bound: staggered 15 T_(3) + 1.6 R, Wilson 42 T_(3) + 2.2 R with the parities erased by measurement, as in the resources sections (10 sites per direction, periodic; the link that closes a line needs the
  parity of the line; a xor b = 3 T_(3)). The bound needs the site parities of the exchange to be kept until the closing links have hopped, with one tree per line over them: built and checked as a circuit in
  `experiments/closing_links.py` (second check, 2027-01-01; 100 x 10 sites: 13.4 T_(3) per site for 3 modes and 40.4 for 12, within the bounds 15 and 42; line parities, sign and clean helpers checked on random occupations, error 2e-12).
  The whole-step circuits of `trotter.py` do not share the parities: there the closing parity is taken from the modes, about 7 (staggered) and 29 (Wilson) T_(3) per site instead of at most 3. The totals table above pays again for erasing, like all its entries: 30 and 84 T_(3).
- The sign of the exchange is checked as a circuit against a count over all pairs, on random occupations: in the tests up to 16 x 4 sites with 3 modes per site and 2 x 3 with 12; when the files are written, 16 x 4 with 3 and 4 x 2 with 12;
  by hand (`strings.check(100, 10, 3)`, about 50 s, not in the tests) on the full 100 x 10 grid of a 10^3 lattice, error 1e-12, also for two-particle, sparse, dense and regular occupations (second check, 2027-01-01). A wrong sign circuit
  differs on at least a quarter of all occupations, so 200 random ones do not miss it. Files: `circuits/pure_qutrit/signs`.
- Helper qutrits and depth: see "Pure qutrits" under "Fewer helper wires" below.
- **The trick is known, cite it:** Jiang et al., arXiv:1711.05395, Sec. V: a diagonal unitary Gamma with eigenvalues +-1 supplies the parities of the vertical hops on a square lattice of qubits, O(N) gates and O(sqrt N) depth
  (passage read). General reorderings: arXiv:2605.26041, arXiv:2510.05099. arXiv:2509.08898 (read 2027-01-01) has exactly our exchange of rows and columns, the "2D reflection" of Fig. 3c, in O(1) depth on qubits with O(N) gates and
  ancillas, measurement and feed-forward, and any reordering in O(log N); arXiv:2510.05099: O(log^2 N) without ancillas. Neither treats qutrits; their reorderings are Clifford circuits. Aigner, Klaver, Lanthaler, Lechner, arXiv:2605.12600, turn the Jordan-Wigner order without ancillas, in depth O(sqrt N) on a square lattice of qubits (O(log N)
  on reconfigurable arrays), and extend it to d dimensions: on qubits the same depth scaling as ours. Cite 2509.08898 and 2605.12600 as the sources of the exchange. Their constant depth rests on
  parities being Clifford; on mode qutrits an xor costs 3 T_(3), so it does not carry over directly. Our depth is 6 layers per doubling of the rows plus 3 per column (67 layers for 100 x 10 sites with 3 modes), so on an L^3 lattice it grows like 3L.
  Ours is only the qutrit version and its T_(3) and R count.
- **Earlier qutrit versions, searched 2027-01-01: none found** (five web searches, four papers searched by keyword). Write "we are not aware of a previous qutrit version", not "first". Closest: arXiv:2603.04548 (Li, Yeh) computes
  the AND and OR of two bits held in qutrits with 3 T gates, the same count as our xor: cite it there. arXiv:2602.20661 has a modified Jordan-Wigner map for Z_N qudits with long strings, without gate counts. arXiv:2412.05616 and
  arXiv:2402.01243 map fermions to four-level systems, without magic counts.

## Kinetic phase with grouped eigenvalues: explicit circuits (`experiments/phase_gate.py`)

For the seven smaller groups the published tables (arXiv:2612.19261) count one rotation per register pattern. In the Fourier basis most states share one eigenvalue, so a few flags are enough. **This construction is known:** for
Sigma(216x3) the published gate (arXiv:2611.08161, subsection on U_Ph) already groups the eigenvalues: flags from 17 Toffolis, ten parity rotations, uncompute, 330 + 11.5 log2(1/eps). Here it is applied to the other seven groups.

| Group | Eigenvalues (states), units of g^2/2 | Published | New | Ancillas |
|---|---|---|---|---|
| Delta(27) | 24 (18), 27 (8), 0 (1) | 588.8 + 73.6 log2(1/eps) | 46.4 + 2.30 log2(1/eps): 4 Toffolis, 2 rotations | 2 |
| Delta(54) | 15 (18), 21 (18), 18 (16), 0 (1), 36 (1) | 1177.6 + 147.2 log2(1/eps) | 69.6 + 3.45 log2(1/eps): 6 Toffolis, 3 rotations | 3 |
| Sigma(36x3) | 18 (70), 12 (18), 24 (18), 0 (1), 36 (1) | 2355.2 + 294.4 log2(1/eps) | 83.6 + 3.45 log2(1/eps): 8 Toffolis, 3 rotations | 4 |
| Sigma(72x3) | 54 (140), 36 (18), 60 (54), 0 (1), 72 (3) | 4710.4 + 588.8 log2(1/eps) | 106.8 + 4.60 log2(1/eps): 10 Toffolis, 4 rotations | 5 |

- Checked with the Fourier transforms built numerically for arXiv:2611.08161: F^dag U_Ph F = exp(-i tau H_E) to 2e-14 for two values of tau; ancillas return
  to 0 for all register patterns. The Sigma(72x3) eigenvalues agree with the table in its primitive-gate paper (arXiv:2511.17437). The transforms are not in this repository (file `fft_sigma72_chain.npz` of the scripts of
  arXiv:2611.08161, sha256 f8374d16...43dd70a); `tests/test_phase_gate.py` runs this check when `FFT_SIGMA72_CHAIN` points to the file, and otherwise compares the eigenvalues only.
- The register layout is that of arXiv:2611.08161 (the 8 sits on the states with (q, r) != (0, 0), 64 states). The irrep map printed in arXiv:2511.17437 has a misprint: b = c != 0 where (b, c) != (0, 0) is meant, so read
  literally each 4 of Sigma(36x3) would get 4 states instead of 16 (likewise q = r != 0 in the block of the 8). A layout that differs from this one only by CNOT and X gates costs no T gates more (the gate is conjugated by them; tried on 20 random relabellings per group). Whether the layout of arXiv:2511.17437 is
  of this kind we could not determine from its printed map.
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
- For BT and BO the register layout is taken from the text of the fast-transform paper (arXiv:2408.00075), not from its circuits. **The order of the two 3's of BO, settled from the text (2027-01-01):** the transform applies
  the twiddle matrix to the power e and then the Fourier transform on e, so e = 0 holds the extension whose matrix for t is the twiddle matrix itself and e = 1 the one with -t. The paper's own layout for BT follows this rule
  (label d = 0 holds rho^1 and rho^4, whose u is the twiddle matrix), and for BO it gives the irreps in the order of their numbers: rho-bar_1, rho-bar_4, rho-bar_6 at e = 0 and rho-bar_2, rho-bar_5, rho-bar_7 at e = 1. On the
  3 the twiddle matrix is the t of rho-bar_6, printed with the minus sign: trace -1 on the six elements nearest the identity, so H_E = 8 there, and rho-bar_7 (the vector representation of the octahedral group) has 4.
  `phase_gate_more` now uses this order (8 at e = 0; before it had 4 there): two more CNOTs, same Toffolis and rotations, 7e-15 against F H_E F^dag in the tests. For the other order leave out the two CNOTs from X2 onto e.
  Checked: with j, k, t as printed and u as the inverse cyclic permutation, rho-bar_6 and rho-bar_7 are representations with these traces (all 48 x 48 products); with the printed u our check of the group law does not close,
  which may be a convention on our side and does not affect the traces. The circuit figures were not used for this: our gate-by-gate reading of them did not reproduce the transform (second check), so that reading cannot be trusted.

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

- The Fourier transform is now 57-76% of the pure-gauge cost for all of these except Q8; with staggered fermions hopping and mass are 48-90%.
- Gain from one extra gate on top of the grouped circuits: T24 1.17-1.80 (pure gauge), 1.32-1.86 (staggered), 1.40-1.89 (Wilson). sqrt(T) and P(2pi/9) still lose
  (0.87-0.98) in this comparison, which uses our search counts against repeat-until-success T; with the published fallback synthesis sqrt(T) gains (first section). So the conclusion of the first section stands, with somewhat smaller T24 gains for the larger groups.

## Hopping term without diagonalising the link (`experiments/hopping.py`)

exp(-i theta (psi1^dag U(g) psi2 + h.c.)) = W^dag hop W, with W = sum_g |g><g| (x) R(g) acting on the fermions of one site and hop independent of g. **Known**: this is
Eq. (67) of Zohar, Farace, Reznik, Cirac, "Digital lattice gauge theories", arXiv:1607.08121 (H_GM = U_W H_t U_W^dag; the paper treats finite groups too). That paper is not in the
bibliography of arXiv:2612.19261, which cites the follow-up by the same group (Bender, Zohar, Farace, Cirac, arXiv:1804.02082) in its introduction, in a list of work on the discrete subgroup approximation and not for this construction. New here, as far as we know: W written digit by digit for the ordered product that stores g, and its T count. No angle is computed from g, so the
colour and eigenvalue squish circuits disappear.

| Per link, staggered | published | new | rotations | ratio at log2(1/eps) = 53 |
|---|---|---|---|---|
| Q8 | 609 + 64.4 log2(1/eps) | 77 + 4.6 log2(1/eps) | 56 -> 4 | 12.5 |
| BT | 1072 + 101.2 | 219 + 18.4 | 88 -> 16 | 5.4 |
| BO | 2296 + 193.2 | 287 + 18.4 | 168 -> 16 | 9.9 |
| Delta(27) | 2648 + 193.2 | 297 + 16.1 | 168 -> 14 | 11.2 |
| Delta(54) | 5562 + 312.8 | 325 + 16.1 | 272 -> 14 | 18.8 |
| Sigma(36x3) | 13465 + 441.6 | 390 + 25.3 | 384 -> 22 | 21.3 |
| Sigma(72x3) | 18891 + 441.6 | 521 + 39.1 | 384 -> 34 | 16.3 |
| Sigma(216x3) | 58544 + 897 | 799 + 52.9 | 780 -> 46 | 29.4 |

- Checked: for every element of all eight groups the product of the fermionic gates equals the exact exponential (error at most 4e-15, one theta), and the controlled phases match on every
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
| Delta(54) | 7.2e9 | 1.4e9 (5.2x) | 1.8e10 | 1.9e9 (9.0x) |
| Sigma(36x3) | 1.0e10 | 2.0e9 (5.1x) | 2.7e10 | 2.8e9 (9.7x) |
| Sigma(72x3) | 1.6e10 | 5.0e9 (3.3x) | 3.6e10 | 6.2e9 (5.8x) |
| Sigma(216x3) | 3.7e10 | 2.2e10 (1.7x) | 8.7e10 | 2.3e10 (3.7x) |

- With staggered fermions the hopping and mass terms fall to 3-15% of the total (Q8: 45%), and the Fourier transform is 51-65% (Q8: 4%).
- Gain from one extra gate on top: T24 1.20-1.81 (staggered), 1.29-1.82 (Wilson); sqrt(T) and P(2pi/9) still lose in this comparison (for sqrt(T) with the published fallback synthesis see the first section).
- The staggered and Wilson columns of the earlier tables in this file use the published hopping term.

## Kinetic step without the full Fourier transform (`experiments/kinetic.py`)

exp(-i tau H_E) = U^dag (phases) U needs a U that separates the *eigenvalues* of H_E, not all matrix elements of all irreps. For the SU(3) groups g = h k with h = w^p C^q E^r in Delta(27) and k the product of the remaining digits:
Fourier transform on p and q; for p != 0 the sum r + p q is the column index, on which k acts digit by digit as the 3x3 matrix itself; what is left of k carries only the irreps of the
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

All circuits written here use D0 = exp(4 pi i/9) diag(1, w^2, w^2) (= C^-1 D) for the digit y and X0 = D0 V D0^-1 for u, instead of the D and X = D V D^-1 of arXiv:2611.08161. V and X0 then generate Q8, and V, X0, D0 a group of order 72
that contains the centre (D0^3 = w^2) and acts on (q, r) as SL(2,3), without extra phases on w^(2qr) C^q E^r; this shortens the Sigma(216x3) kinetic step (130 -> 102 Toffolis, 44 -> 40 rotations), the multiplication and the trace. The group is the same;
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
- For Q8 we need 2 Toffolis (14 T). The table of arXiv:2612.19261 lists 7 T for the Q8 multiplication, as inferable from the earlier papers; no circuit is printed there. With X, CNOT and Toffoli gates we find that two Toffolis
  are needed for every labelling of the eight elements by three bits (exhaustive over the 5040 labellings with the identity at 000, the others differ by X gates: with one Toffoli every output bit is affine plus a multiple of one
  product of two affine forms, and the product always has cubic terms or a quadratic part of rank 4; second check, 2027-01-01). A 7 T circuit of another kind is not excluded. One Toffoli is what the inversion needs;
  multiplication plus inversion is 14 T either way.
- The Sigma(216x3) trace uses 41 ancillas here. With flags erased early and recomputed: 9 (section on fewer helper wires).

## No inversion gates (`experiments/loops.py`)

The multiplication gate run backwards is |g>|h> -> |g>|g^-1 h>: "invert, multiply, invert back" is one reversed multiplication, as subtraction is an adder run backwards. It puts the inverse on the left, and
tr(g1 g2 g3^-1 g4^-1) = tr((g4 g3)^-1 g1 g2). So: g4 onto g3, g1 onto g2, reversed g3 onto g2, trace gate, undo: 6 multiplications per plaquette, 3(d-1) per link, no inversions.
Published counts per link: 3(d-1) and 3(d-1) (arXiv:2612.19261), 6(d-1) and 3(d-1) (arXiv:2203.02823, arXiv:2611.08161).

Improved Hamiltonian (arXiv:2203.02823, classical couplings, so no bent loops):
- A closed loop of n links needs 2(n-1) multiplications: 10 for the 2x1 rectangle. Plaquette and rectangle multiply only neighbours in the chain 1..n, the connectivity assumed there.
- The two-link term is Eqs. (8), (9) of that paper: store U1 U2, kinetic step on link 1, undo. With the reversed multiplication it needs 2 multiplications, one kinetic step and no inversion.
- Checked: loops on 500 random link sets for all eight groups; the two-link term against exp(-i tau sum(1 - R1 L2)) for the six groups up to Sigma(36x3) (error at most 2e-14).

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

- Published improved Hamiltonian for Sigma(216x3): 6.8e10 as printed, with 56 multiplications and 24 inversions per link (the 6(d-1) convention). Recounted like the table, with 28 multiplications: 5.7e10, so 16x less here
  (19x against the printed number). The improved Hamiltonian costs 3.0-3.6 times the Kogut-Susskind one with the new circuits.
- Staggered shares: multiplication 12-33%, kinetic step 21-32%, trace 7-20%, hopping and mass 32-50%. No single item dominates any more.
- Gain from one extra gate on top: T24 1.16-1.49 (pure gauge), 1.33-1.61 (staggered), 1.53-1.70 (Wilson); with our search counts against repeat-until-success T, sqrt(T) loses (0.89-0.96) and P(2pi/9) is at
  break-even within the uncertainty of the continuation (0.96-0.99 with the slope used here, 0.98-1.00 with the slope of the last decade). With the published fallback synthesis on both sides (first section) sqrt(T) gains
  1.18-1.58, 1.37-1.76 and 1.65-1.92.
- Aligning g and the step gains at most 1.09-1.55x with staggered fermions, 1.14-1.50x in pure gauge (Q8: 3.0x). The table in the section "Choosing g and the Trotter step to align angles" below is older: grouped phase gates, grouped trace gates for Q8, BT and Delta(54), with the published transforms and the published hopping.
- "Published" totals use 3(d-1) multiplications and 3(d-1) inversions per link. For Sigma(216x3) pure gauge the paper prints 2.3e10 with 6(d-1) multiplications; 2.1e10 is the recount. Same T cost per Toffoli and rotation on both sides. The large ratios are for circuits that were never optimised for T count.

## What is known already (literature check, 2026-12-30)

- **Plaquette without inversions: known.** Gonzalez-Cuadra, Zache, Carrasco, Kraus, Zoller, arXiv:2203.15541, Eq. (6): six controlled multiplications, three of them daggered, one single-link gate, no inversion.
  The remark that U_x^dag gives the inversion is in Lamm, Lawrence, Yamauchi, arXiv:1903.08807, Sec. II. The primitive-gate papers list the inversion as a separate gate. Cite these; not a new result.
  Rectangle and two-link term without inversions: the two-link construction is arXiv:2203.02823 Eqs. (8), (9); dropping the inversions there is a direct consequence, not a separate claim.
- **Structure of the kinetic step: known.** Fourier transform of N, representation of N extended to G acting on the column index, then the transform of the quotient: this is Clifford theory / the little-group algorithm,
  as a circuit in Bruinsma, Posta, Stokvis, Grinko, Ozols, arXiv:2608.28573, Sec. 7 (nonabelian quotients allowed when the representations of N extend to their inertia groups; worked out there for wreath products; its introduction names BT, BO and the SU(3) subgroups
  as previous work and gives no circuits for them). The factorisation of Weil operators into monomial matrices and small Fourier transforms is the Bruhat decomposition of the symplectic group; its use inside a group Fourier transform
  is in Cheng, arXiv:2612.42441 (classical transforms, solvable groups), which notes that the intertwining matrices of the published transforms for the groups of order 24 and 108 are of this form.
- **Kinetic phase with grouped eigenvalues: known.** Flags from Toffolis and one parity rotation per class of eigenvalues is the published gate for Sigma(216x3), arXiv:2611.08161. Ours: the circuits and counts for the seven
  smaller groups, and the check that fewer rotations cannot work (`phase_gate.fewest_rotations`).
- **k += a b on qutrits from 4 T_(3): known**, arXiv:1512.03824 (see the mixed circuits above).
- **Not found:** stopping the transform where the eigenvalues of H_E are already separated, or gate counts from doing so. Say "we are not aware of", not "first": titles, abstracts and passages of a limited set of papers
  were checked (no list was kept) and citing lists were not followed. Nearest related work (second check, 2027-01-01): Muchane, arXiv:2610.16827 (quantum character transform): exp(-i t T_f) for class-sum Hamiltonians, which include H_E,
  as a diagonal phase between two character transforms, but on class functions only and with the transform built from the full Fourier transform and a restriction step; Rathore and Zhou, arXiv:2610.05752 (abstract only): a character
  transform for S_n by Hamiltonian evolution without the group Fourier transform. arXiv:2405.12890 and arXiv:2309.07090 use the full Fourier gate.
- **Ours as far as we know:** the digit choice X0, D0, the explicit circuits and their counts. The hopping construction is arXiv:1607.08121 Eq. (67).

## QASM files (`circuits/qasm`, written by `experiments/qasm.py`)

OpenQASM 2.0 with qelib1.inc for every circuit made here: kinetic step, hopping step, multiplication and trace (8 groups each), phase gates for use after the published transform (7).
Each file is read back with the qiskit parser and simulated on one random input state (multiplication of Sigma(72x3) and Sigma(216x3): a superposition of 20000 random pairs; all pairs are checked on the circuit in memory by
`multiply.check`, and `test_files_are_current` tests that the file text equals that circuit); the result is compared with the exact one (error at most 3e-14) and the gates with the counts used in the cost model. This needs qiskit: system python3; the project venv has none, so `test_files_read_back` is skipped there.

## Choosing g and the Trotter step to align angles

Phase-gate angles scale as g^2 tau, trace-gate angles as tau/g^2, so both units can be chosen independently. Generic values all cost about the same; the cost drops only
when a unit is a multiple of 2pi/2^b and the angles in the gate have rational ratios (Sigma(36x3), Sigma(72x3) phase; not the phase or trace gates of BO (6 -+ 3 sqrt2, +-sqrt2) or of Sigma(216x3)).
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

So with the published transforms grouping gives nearly all of the gain at any g and tau, and only pure-gauge Q8 keeps a real gain from alignment (2.6x). With the current circuits, which have no Fourier transform, the bound is
1.14-1.50x in pure gauge (Q8 3.0x) and 1.09-1.55x staggered: see the final table above. This section is older than that table.

## Points about the published tables (for the authors)

- Multiplications: we use 3(d-1) per link, as in arXiv:2612.19261 (settled by the user, 2026-12-30).
- Small missing constants (9.2 T per rotation) in a few entries of the primitive table (BT and BO Fourier; BO, Sigma(36x3) and Sigma(72x3) trace): at most about 5% of the published staggered and Wilson totals (BT staggered);
  8.5% (BT) and 3-6% (BO) of the pure-gauge totals recomputed here. Ignored by decision.
- Delta(27) trace, 148.8 + 4.45 log2(1/eps): the slope is 3.87 rotations, while the constant 16 x 7 + 4 x 9.2 fits 4 rotations, i.e. 4.6 log2(1/eps).
- Sigma(72x3) staggered hopping is 18890.8 + 441.6 log2(1/eps) in arXiv:2612.19261; our table had 18884.8 until 2027-01-01 (a copying error of ours; no printed total changes).

## Measured uncomputation, the two entanglers, qubits and depth (2026-12-31, `experiments/resources.py`)

The tables above pay 7 T per Toffoli, pay again for erasing, and count both mixed entanglers as one gate. That is the convention of the published counts, so those ratios stay. This section uses cheaper and more
detailed rules for our own circuits, on all three architectures:

- Toffoli: 4 T (Jones, arXiv:1212.5069; Gidney, arXiv:1709.06648). A gate that always leaves its target in 0 is replaced by a measurement and a phase correction. Clifford, so free, for a b on bits and for a b, a^2 on trits.
  Which gates erase is found by running each circuit on a random superposition of all inputs (fermion modes of pure qutrits: random occupations).
- `e23` (a bit exchanges two levels of a qutrit) is the controlled charge conjugation L(C) up to qutrit shifts: one entangler.
- `e32` (qutrit value flips a qubit) is one L(C), 3 T_(3) (three layers: two of T_(3), one for the entangler), measurements, and R = diag(1, 1, -1) half of the time if the target was not clean; erasing a flag is only that R. Checked for every outcome (`tests/test_resources.py`).
- T, T_(3) and R count one gate each, as before.

**The entangler exists in the literature as a proposal.** Sajith et al., arXiv:2505.18265: a qubit surface code is slid through a qutrit surface code column by column, with error correction after each column, through the topological order D(S3)
(the paper gives no number of rounds; arXiv:2612.07095 takes one passage as about d rounds); fault tolerance is argued for local stochastic noise, circuit-level noise and a threshold are left open. Marecek and Lawrence, arXiv:2612.07095: which gates L(C) makes exactly, and a cost model. Huang et al., arXiv:2510.20890, Sec. 6.6: lattice surgery through D(S3) turns a qutrit stabiliser state into a qubit magic state and the reverse; it does not construct L(C) and refers to Sajith et al. for the
qubit-qutrit gate. Related work, not a source for the entangler.
Chen et al., arXiv:2411.09697, Sec. V B, Lemma 1: a fault-tolerant, not transversal, L(C) between an [[n^2, 1, n]] qubit Shor code and an [[n, 1, d]] qutrit CSS code (smallest pair [[49, 1, 7]] and [[7, 1, 3]]), for small codes on
the edges of a D(S3) model. (Relevant passages read, not every proof.)
Price: in the best case of the cost model of arXiv:2612.07095 (Sec. IX: CSUM and F transversal in one round each, one atom per qutrit) the exact CCZ from nine L(C) keeps five patches alive for 9 d + 26 rounds, about 18 times the
patch-rounds of a native D4 CCZ gadget (three patches for d rounds), so 2 CCZ gadgets per L(C) with idle patches included. In its conservative case (CSUM by lattice surgery, F by patch rotation) six patches live for 41 d rounds,
about 82 times, so about 9 CCZ gadgets per L(C) (our arithmetic; the paper gives the ratio only for the best case). Two patches for d rounds against three patches for d rounds would be 2/3.
**The 8 T per entangler used in these notes is the best case with one CCZ gadget counted as one Toffoli of this section, 2 x 4 T; the conservative case would be about 37 T.** The error suppression in the non-Abelian phase is unknown, so give results as a function of the price.

Totals (T, T_(3), R; `tab_lgt_resources.tex`), mixed without the entanglers, and the price in T at which mixed and qubit circuits are equal:

| | pure: qubit | mixed | equal at | staggered: qubit | mixed | equal at | Wilson r = 1: qubit | mixed | equal at |
|---|---|---|---|---|---|---|---|---|---|
| Delta(27) | 1.5e8 | 4.7e7 | 112 | 3.1e8 | 1.2e8 | 55 | 4.9e8 | 2.3e8 | 47 |
| Delta(54) | 2.2e8 | 7.9e7 | 47 | 3.8e8 | 1.6e8 | 41 | 5.7e8 | 2.6e8 | 39 |
| Sigma(36x3) | 2.9e8 | 9.2e7 | 33 | 5.4e8 | 1.7e8 | 26 | 8.1e8 | 2.7e8 | 24 |
| Sigma(72x3) | 4.4e8 | 1.1e8 | 36 | 8.1e8 | 1.9e8 | 34 | 1.2e9 | 3.0e8 | 33 |
| Sigma(216x3) | 7.9e8 | 3.1e8 | 35 | 1.3e9 | 3.9e8 | 39 | 1.8e9 | 5.0e8 | 41 |

- The rules of this section (Toffoli at 4 T, erasing by measurement) save the qubit circuits 8-45% (least with Wilson fermions, most for the improved Hamiltonian); the Toffoli price alone gives 7-34%, erasing alone 2-20%. They save the pure qutrit circuits (U_S) 7-20%. The mixed circuits still gain 3-23% although each `e32` now carries its T_(3).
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
- Since 2027-01-01 the kinetic step of the last two mixed rows needs fewer helper qutrits: 39000 + 13000 and 105000 + 16500 wires, 3 and 18 T layers deeper (`experiments/sign_sums.py`, "Fewer helper qutrits" below).
- Two prices of a rotation are in use. Depths, the 10% rule and the gate percentages of the compact circuits take 73 T per rotation (accuracy 2^-55: 1.15 x 55 + 9.2). The totals take 1.15 log2(150000 x rotations per link / 1e-8)
  + 9.2 = 62 to 68 T. With the accuracy of the totals the T depths would be 7-8% lower.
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
- "Compact": kinetic step and trace gate from `circuits/compact`. The standard circuits of Sigma(216x3) were not run (69 qubits; 60 qubits + 17 qutrits, 87 bits of index, for the mixed one): too many wires for a 64-bit index when this was written. Since 2027-01-01 the
  simulator keeps one column per wire above 62 bits, so they could be run on a machine with enough memory; not done.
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
| Delta(27) triangle, staggered, 2 | 708588 | 2e-14 / 2e-14 / 4e-14 | 3e-15 | 0.0392, 0.0195, 0.0098, 0.0049 | 32 / 14+10 / 26 |
| Delta(27) ring, Wilson, 2 | 201204 | 6e-14 / 6e-14 / 6e-14 | 4e-15 | 0.0274, 0.0137, 0.0068, 0.0034 | 41 / 29+7 / 38 |
| Delta(27) circle, Wilson, k = 1, 2, 3, 2 | 201204 | 4e-14 / 4e-14 / 5e-14 | 4e-15 | 0.0259 (0.0258 for k = 1), 0.0129, 0.0064, 0.0032 | 41 / 29+7 / 41 |
| Delta(54) ring, Wilson, 1 | 69984 | 7e-14 / 7e-14 / 8e-14 | 3e-15 | 0.0192, 0.0096, 0.0048, 0.0024 | 43 / 33+7 / 46 |
| Sigma(36x3) ring, Wilson, 1 | 279936 | 9e-14 / 5e-14 (compact) / 1e-13 | 3e-15 | 0.0179, 0.0089, 0.0045, 0.0022 | 57 / 33+9 / 49 |
| Sigma(72x3) ring, Wilson, 1 | 1119744 | 1e-13 / 5e-14 (compact) / 1e-13 | 4e-15 | 0.0269, 0.0134, 0.0067, 0.0034 | 62 / 38+14 / 52 |

- With 1 or 2 particles, or pure qutrits, the plain gate counts are compared with the parts, because which gates only erase depends on the occupations that occur. They agree in every case, for pure qutrits after adding the strings.
- So checked as assembled circuits: the two-component Wilson hop, the sharing of spin rotations between the two links of a site, 2 T per spin rotation on qubits, signs between and across sites. Wilson steps were run with few
  particles (1 for the larger groups); the hopping terms themselves were checked with up to 22 particles before (pure qutrits) or on all occupations of one component (qubits, mixed).

## Fewer helper wires, and wires against depth (2026-12-31, `experiments/schedule.py`, files in `circuits/compact`)

Flags are erased as soon as the room is needed and computed again later. The order is found by beam search with a limit on the number of flags held; not proved optimal. Rule for the saved circuits: of all limits from 1 to 20 and two settings of the search, the fewest wires with at most 10% more
gates (rotation 73 T, Toffoli 4, entangler 8 T); ties go to the fewest gates. The rule was run again for every circuit on 2027-01-01 (second check of the referee round): two saved circuits were one qubit above it and were replaced
(Sigma(216x3) kinetic step on qubits, 17 to 16 qubits; mixed Sigma(216x3) trace gate, 17 + 5 to 16 + 5 wires), and BT and BO, which had not been searched, were added. Every file is read back and compared with the exact operator on a random state over all group elements: error at most 3e-14, helpers return to 0.

Sigma(216x3), wires in use including the register; T depth has a rotation as 73 layers:

| | before | after | gates |
|---|---|---|---|
| kinetic, qubits | 33 qubits, 64 AND, T depth 2121 | 16 qubits, 80 AND, 2568 | +2% |
| trace, qubits | 52 qubits, 39 AND, 99 | 20 qubits, 53 AND, 776 | +6% |
| kinetic, mixed | 34 qubits + 11 qutrits, 47 AND, 29 entanglers, 404 | 13 + 5, 67 AND, 30 entanglers, 889 | +9% |
| trace, mixed | 51 + 5, 24 AND, 21 entanglers, 122 | 16 + 5, 47 AND, 21 entanglers, 803 | +9% |

One gate at a time, the helpers of a whole lattice step fall from 41 to 9 qubits, and from 48 qubits + 9 qutrits to 13 + 9. The other groups gain less (json files in `circuits/compact`). BO: 15 helper qubits to 6
(trace gate 21 to 11 qubits at +6% gates, kinetic step 13 to 10 at +1%); all at once on 10^3 sites, staggered, 41000 to 32000 qubits at T depth 9972 instead of 9934. BT: 4 helpers to 3 (one qubit less in each gate), 29000 to 26000 qubits at 9102
instead of 9020. Nothing is saved for Q8 and for the kinetic steps of Delta(54) and Sigma(36x3) on qubits.

Parallel step, 10^3 sites, staggered, Sigma(216x3) (`python -m swiftbot.experiments.schedule curve qubit "Sigma(216x3)"`). "Batches" = gates that could run at once are done in so many groups; costs no gates.
Selected points of the curve; the state itself needs 36000 qubits, or 12000 qubits + 12000 qutrits:

| qubits | T depth | gates | how |
|---|---|---|---|
| 102000 | 24376 | | as before |
| 56500 | 24823 | +0.7% | compact kinetic step |
| 46250 | 27985 | +0.7% | and kinetic in 2 batches, trace in 2 |
| 41125 | 31741 | +0.7% | and kinetic in 3, trace in 4 |
| 39000 | 46381 | +1.3% | compact trace too, kinetic in 6, trace in 2 |

| mixed: qubits + qutrits | T depth | gates | how |
|---|---|---|---|
| 105000 + 33000 | 5253 | | as before |
| 105000 + 16500 | 5271 | +0.4% | kinetic step with 1 helper qutrit, see below |
| 42000 + 16500 | 5738 | +2.7% | compact kinetic step |
| 24000 + 16500 | 8248 | +2.7% | and kinetic in 3 batches, trace in 2 |
| 19500 + 16500 | 10601 | +2.7% | kinetic in 4, trace in 4 |
| 15750 + 14250 | 24909 | +5.0% | both compact, kinetic in 8, all others in 2 |

- The kinetic step sets the size of the parallel schedule, not the trace gate: 3000 kinetic steps can run at once, but only 500 trace gates.
- Qubits: the compact kinetic step is nearly free. Mixed: the compact kinetic step pays below about 60000 wires, although it loses its parallel rotations.
- At comparable points the mixed circuits need fewer wires and about 4 times less depth than qubits (3.5 to 4.8 between 39000 and 54000 wires, 7 at 38500; 40500 wires at 8248 against 41125 at 31741). One qutrit is counted as one wire, an entangler as one layer.
- Logical wires only: no code distances, routing or factories.

**Fewer helper qutrits in the mixed kinetic step** (2027-01-01, `experiments/sign_sums.py`). The three quadratic phases on the column index need the sums p (t - u), p (t + u - t u), p (t + t u) (+ p y). Keeping sums of signed copies of p
instead of their terms needs far fewer wires. Register qutrits + helpers, all files exact to 3e-14:

| | before | after | price |
|---|---|---|---|
| Sigma(72x3), parallel rotations kept (`_fast` file) and compact | 3 + 6 | 3 + 1 | no gates; 3 and 4 T layers (341 against 338, 346 against 342) |
| Sigma(216x3), parallel rotations kept (`_fast` file) | 4 + 7 | 4 + 1 | 16 T_(3), 1.3% of the gate; 18 T layers (422 against 404) |
| Sigma(216x3), the same with two helpers (built and checked, no file) | 4 + 7 | 4 + 2 | 4 T_(3); 5 T layers |
| Sigma(216x3), compact | 4 + 7 | 4 + 1 | 16 T_(3), 1.2% of the gate |

No version has more entanglers than the circuit it replaces.

- One helper is the least for this construction: with none, the one wire only ever holds p or one of its three signed copies, and a flag on a qutrit needs a helper anyway. The other groups already use one.
- The order of the steps comes from a complete search over the spaces the wires can span (subspaces of F_3^5, 2664 in all, of which the wires reach a part), with these moves: the sign of t, of u or of t + u on one wire (one entangler each; the last is an entangler between two free CNOTs), and
  one wire += p y (4 T_(3)). Cheapest with these moves: 6 entanglers for Sigma(72x3); for Sigma(216x3) 6 entanglers and 4 products with one helper, 2 products with two. Other constructions are not excluded, so these are upper
  bounds. The first version of the search lacked the sign of t + u and needed 7 entanglers with one helper (found by the referee round of 2027-01-01).
- Totals elsewhere in these notes keep the circuits of `circuits/mixed`, which have the same entangler counts as the `_fast` files and at most 16 T_(3) fewer. On the lattice, everything at once, Sigma(72x3) goes from 39000 + 27000 wires at depth
  4635 to 39000 + 13000 at 4638, or 27000 + 13000 at 4643 with the compact circuit (+1.7%).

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

Found but above the gate limit: Sigma(216x3) kinetic with 15 qutrits (+14%), 16 (+10.1%). The search is random and limited by time, so it does not reproduce run by run (a 25 s run gave 16 qutrits at +12% and 15 at +19%); the saved
files are what the table describes, and they are checked.

Parallel step, 10^3 sites, staggered, Sigma(216x3), selected points; the state itself needs 24000 qutrits. The fermion signs through other sites are included (below):

| qutrits | T depth | gates | how |
|---|---|---|---|
| 111000 | 4278 | | as before |
| 54000 | 4671 | +4.3% | compact kinetic step |
| 53000 | 5320 | 0 | old circuits, kinetic in 3 batches |
| 39000 | 5585 | +4.3% | compact kinetic step in 2 batches |
| 32000 | 8325 | +4.3% | compact, kinetic in 4, trace in 2 |

- Batches alone do as well as the compact circuit down to about 53000 wires; below that the compact kinetic step is needed.
- Against the mixed circuits at about the same number of wires: 38000 qutrits at depth 6499 and 19500 + 16500 wires at 10601. This counts a qutrit as one wire, T_(3) as one layer, and a synthesised qutrit gate as 73 layers like a qubit
  rotation. For the U_S words that is an assumption: no algorithm finds them.
- Fermion signs: m + 1 = 4 helper qutrits per site for staggered fermions, and at most 84 layers per direction on 10^3 sites, 252 of the 2982 layers of a step (2027-01-01: tree over the rows; row by row it was 390 per direction
  with the same gates and helpers). They run while nothing else does and do not set the number of wires at the points listed. They are the floor of the curve
  (28000 = 24000 + 4000 qutrits, reached with the kinetic step in 8 batches; more batches do not go lower), and with one gate at a time they set the count (4000 helpers against 29 for the largest gate). Wilson fermions: 96 layers per direction (was 444), next section.
- New in the counter (`resources.erasing`): erasing a sum is one measurement. It saves 3 to 6 T_(3) per multiplication for the four larger groups and 6 in the old Sigma(216x3) kinetic step. The totals table of the pure qutrit circuits
  counts without measurements and does not change; qubit and mixed numbers do not change either.
- Whole steps with these circuits: case "... ring pure compact" in `experiments/trotter.py`. Errors: Delta(27) 3e-14, Delta(54) 6e-14, Sigma(36x3) 7e-14, Sigma(72x3) 9e-14; 17, 20, 24, 27 qutrits at once instead of 20, 28, 31, 34; same Trotter errors. Sigma(216x3): 2e-13 on 8398080 amplitudes, 33 qutrits at once, 8681 gates, Trotter errors 0.0338, 0.0169, 0.0084, 0.0042.

### Wilson fermions, wires against depth (2026-12-31, `resources.lattice(..., matter="W1")`, `schedule curve ... W1`)

r = 1, 10^3 sites. Per direction: spin rotations of all sites, 2 rounds of links, spin rotations back. On mode qubits the two hopping components of a link run one after the other; on pure qutrits both are in one circuit (spin rotation: 4 N T per
site on qubits; 36 T_(3), 42 R (60 R in direction 3), 6 synthesised gates on qutrits). Sigma(216x3), selected points; the state needs 45000 qubits, 21000 qubits + 12000 qutrits, or 33000 qutrits:

| | wires | T depth | gates | how |
|---|---|---|---|---|
| qubits | 111000 | 44884 | | old circuits, all at once |
| | 65500 | 45331 | +0.5% | compact kinetic step |
| | 52500 | 49681 | +0.5% | and kinetic in 2 batches, trace in 4 |
| | 48000 | 66889 | +0.9% | both compact, kinetic in 6, trace in 2 |
| mixed | 114000 + 33000 | 8625 | | old circuits, all at once |
| | 114000 + 16500 | 8643 | +0.3% | kinetic step with 1 helper qutrit |
| | 51000 + 16500 | 9110 | +2.0% | compact kinetic step |
| | 33000 + 16500 | 11620 | +2.0% | and kinetic in 3, trace in 2 |
| | 28500 + 16500 | 13973 | +2.0% | kinetic in 4, trace in 4 |
| pure qutrits | 120000 | 5520 | | old circuits, all at once |
| | 63000 | 5913 | +2.5% | compact kinetic step |
| | 48000 | 6827 | +2.5% | and kinetic in 2 |
| | 41000 | 9675 | +3.3% | kinetic in 4, trace in 2, parities inside the sites in 2 groups |

- At 48000 wires: qubits 66889 deep, pure qutrits 6827; mixed 11620 at 49500. Same caveats as above: one qutrit counts as one wire, synthesised qutrit gates are taken as deep as qubit rotations, an entangler is one layer.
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
| BT ring, staggered and Wilson, 2, qubits (compact) | 3456, 69120 | 2e-14, 6e-14 | 2e-15, 3e-15 | as the two BT rows above |
| BO ring, staggered and Wilson, 2, qubits (compact) | 13824, 276480 | 3e-14, 7e-14 | 2e-15, 4e-15 | as the two BO rows above |
| Sigma(216x3) ring, Wilson, 1, qubits (compact) | 10077696 | 1e-13 | 4e-15 | 0.0170, 0.0085, 0.0043, 0.0021 |
| Sigma(216x3) ring, Wilson, 1, mixed (compact) | 10077696 | 4e-14 | 4e-15 | 0.0170, 0.0085, 0.0043, 0.0021 |
| Sigma(216x3) ring, Wilson, 1, pure qutrits (compact) | 10077696 | 2e-13 | 4e-15 | 0.0170, 0.0085, 0.0043, 0.0021 |

Sigma(216x3) Wilson ring, wires at once: 55 qubits; 44 qubits + 17 qutrits; 51 qutrits.

Counts equal the sum of the parts in every case.

BT and BO with the compact circuits, qubits at once: ring 17 and 22 instead of 18 and 31; Wilson ring 29 and 34 instead of 30 and 43.

**Whole steps run again (2027-01-01, second check of the referee round).** Every case of `experiments/trotter.py` is being run again from the files as they are now. Finished: 56 of 61 cases, all but five of Sigma(216x3).
Each agrees with the tables here in amplitudes, error, gauge check, Trotter errors and wires, and the counts equal the sum of the parts; two printed digits changed (gauge check of the Delta(27) triangle, 3e-15; last Trotter
error of the Sigma(72x3) Wilson ring on pure qutrits, 0.0033).
Sigma(216x3): the qubit kinetic step and the mixed trace gate were replaced on this day ("Fewer helper wires"), and the mixed kinetic step got its single helper qutrit. Both rings with the new files are done, with the errors
of the table above and the same Trotter errors: qubits 7e-14, gauge 4e-15, 4446 gates, 37 qubits at once; mixed 1e-14, gauge 4e-15, 3312 gates, 25 qubits + 17 qutrits at once. Still running: ring pure and ring pure compact
(circuits not changed), and the three Wilson rings (qubit, mixed, pure; all compact). Until they finish, the three Sigma(216x3) Wilson rows with the line "wires at once" describe the files before these changes. The replaced
gates are checked on their own (kinetic 3e-14 and 2e-14, trace 1e-15).

## Not done

Circuit optimiser runs. Also open: no algorithm finds the U_S words; price and threshold of the mixed entangler; whole steps of the standard (not compact) Sigma(216x3) circuits; code distances, routing and
factories.
