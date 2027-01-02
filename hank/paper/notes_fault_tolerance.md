# Fault tolerance of the base groups and extension gates

Working note for the rewrite (2026-12-29). Backs `tables/tab_ft_codes.tex` and `tables/tab_ft_gates.tex`,
which replace the old `tab:distillation`. "None found" means our literature search found none, not
that none exists. Papers were searched and read in the relevant parts, not end to end.

## Corrections to the old table

| Old claim | Now |
|---|---|
| No code with a transversal finite SU(4) subgroup | Wrong: ((7,4,3))_4 has transversal 2.A7 [1]. Two Steane blocks also give the full two-qubit Clifford group |
| No transversal code for Sigma(72x3) | Wrong: it is a subgroup of the qutrit Clifford group, which is transversal on [[7,1,3]]_3 [2] and on the Golay code [[11,1,5]]_3 |
| Sigma(360x3) codes written [[7,1,2]]_3, [[5,1,2]]_3 | They are nonadditive: ((7,3,2))_3, ((5,3,2))_3 [3]. Distance 2 only; no distance-3 code found |
| Clifford+P(pi/8): no state preparation | Out of date: cultivation [4] and direct preparation [5] |

## Base-group codes

- A code with transversal group G covers every subgroup of G.
- d=4 coverage follows from containment, each checked with an explicit unitary (`experiments/subgroup_check.py`, 2026-12-30):
  two-qubit Clifford contains A5, Sigma(60x4), Sigma(120x4)_2 and Sigma(360x4), and all 2^4:H groups by construction; 2.A7 contains
  Sigma(168x4), Sigma(60x4) and Sigma(360x4); Sp(4,3) contains Sigma(60x4), Sigma(120x4)_1 and Sigma(720x4). At d=3 Sigma(360x3) contains Sigma(60).
  **Correction:** Sigma(60x4) used to be listed as outside the Clifford group. The old test compared |trace| only, which cannot
  tell it from the other A5.
- The ((4,5,2)) code with physical Sp(4,3) [6] has a five-dimensional logical space, so it is not a
  code for a logical ququart carrying Sp(4,3).

## Injection corrections

"Contained" means g P g^-1 is in the base group for every Pauli P (checked numerically).

- **Howard-Vala on Sigma(72x3) and Sigma(360x3) needs Clifford gates outside the base group.** Only
  Sigma(216x3) contains them. A code whose transversal group is just Sigma(360x3) therefore cannot
  complete the standard injection with its own transversal gates (but see "Entangling gates" below: by measurement it can).
- All 18 Howard-Vala gates are a Clifford gate times HV(1,1,0) or its inverse, so they need the same magic
  state.
- The qubit T gate has the same problem on the Hurwitz and icosahedral bases (it needs S).
- The qubit gates P(2pi/9), P(pi/9), P(pi/18) and P(2pi/5) are in no level of the Clifford hierarchy: the correction is
  P(2 theta), which never becomes Clifford. Of the qutrit gates of the same names in `tab_d3` (diag(e^{i theta}, 1, 1)), P(2pi/9) is in the fourth level, with a third-level diagonal correction of the Howard-Vala kind;
  P(pi/9), P(pi/18), P(2pi/5) and P(pi/4) are in no level.
- sqrt(SWAP) is CS up to Clifford gates (checked by enumerating the 11520 elements), so it uses the same state.
- Injection also needs an entangling gate on the code. For the nonadditive codes see "Entangling gates" below.

## Orientation of the base group (affects every named gate)

delta(g) for a fixed matrix g depends on how the base group is rotated relative to g. Random gates do
not have this problem. Our stored Sigma(360x3) basis contains the qutrit X but **not** Z, so values
computed there for Howard-Vala and U_S do not describe those gates in their usual basis.
The panel `s1080_aligned` uses the six bases that contain both. Values at t=20:

| Gate | delta | Q_T |
|---|---|---|
| Howard-Vala, best 12 of 18 | 0.538 | 9.5 |
| Howard-Vala, other 6 | 0.676 | 15.1 |
| U_S, depending on the copy | 0.171-0.227 | 3.3-4.0 |

- The earlier "Howard-Vala reaches Q_T 5.1 on Sigma(360x3)" is a statement about a rotated gate. The
  usual gates give 9.5, against 21.7 on the qutrit Clifford group (both t=20). For real gate counts see
  `notes_q_t_vs_counts.md`.
- d=2: z is a two-fold axis of the stored Hurwitz and icosahedral groups, and P(theta) values assume that.
- Checked: no named gate in our d=2 and d=3 tables depends on which Clifford conjugate of the group is used,
  apart from U_S on Sigma(360x3), above, and the Sigma(168) column (added 2026-12-30). Sigma(168) does not contain the Pauli group (the stored frame has X but not Z) and is tabulated in that one frame; there U_S and the
  Howard-Vala rows (1,1,2) and (1,1,1) change between Clifford conjugates (t=10: HV(1,1,2) 0.456 stored, 0.388 and 0.205 on two conjugates; U_S 0.223 stored, 0.310 on another), while HV(1,1,0) and P(theta) did not change in the
  conjugates tried. T24 on the icosahedral group does (.384 or .494) and is not quoted.
- d=4: only the two-qubit Clifford group and 2^4:A6 give named gates a unique value. The other 2^4:H groups
  contain the Paulis but have 6 (the two A5 and the two S5 groups) or 36 (C5, D5, F20) Clifford conjugates that disagree (for some, T(x)1 is universal on one copy
  and not on another), and the remaining groups lack the Paulis. `tab_d4_named.tex` keeps just those two groups;
  for the rest, only random-gate results are quoted. The injection table lists 2^4:A5 and 2^4:S5 where some orientation contains the corrections: 2 of the 6 orientations for CS, 2 others for sqrt(SWAP), never both;
  4 of 6 for T(x)1 and 2 of those for T(x)T (all 720 orientations enumerated, 2027-01-01).
  **On exactly those orientations 2^4:S5 (intr.) with the gate is not universal** (the commutant of the adjoint has dimension 2 and delta = 1 from t = 2; the stored copy is one of them, T(x)1 has delta = 1.0 there), so 2^4:S5 (intr.)
  is not a usable base for T(x)1 or T(x)T and was taken out of the injection table (second check of the referee round, 2027-01-01; `experiments/orientations.py`).

## Sources

1. Teixeira, arXiv:2610.00865
2. Tirler et al., arXiv:2611.35242 (experiment, includes magic-state preparation)
3. Kubischta, Teixeira, arXiv:2402.01638
4. Chen, da Silva Fonseca, Sornborger, arXiv:2606.10430
5. Yenilen, Mueller, Rispler, arXiv:2608.25797
6. Kubischta, Teixeira, arXiv:2403.08999
7. Qutrit T distillation: arXiv:2403.06228, arXiv:2510.10852. Direct CS cultivation: arXiv:2609.09993.
   Qubit icosahedral code: arXiv:2305.07023.

## Two new papers on qutrit magic (read 2027-01-01)

- **arXiv:2612.00419** (Prakash): asymptotically good qutrit CSS codes with transversal U = diag(1, zeta, zeta^-1), so distilling T_(3) costs a constant number of raw states per output (its example: about 49.5, for kappa = 1/12) however small the target error, given noiseless Clifford gates and Pauli measurements and a raw error below a threshold (guaranteed value in that example: 1/(198 e) = 1.9e-3).
  The explicit codes have thousands of qutrits; at finite size short codes do better. Cite next to source 7 for T_(3). None of our numbers change.
- **arXiv:2612.00424** (Prakash): a Singleton bound for CSS codes with a transversal diagonal gate of degree t (its Theorem 3.4). For t = 3, over any field: 2 K_tau + 3(d_Z - 1) <= N + 1 if K_tau >= 1 and d_Z >= 2, where
  K_tau <= K counts the logical qudits on which the logical gate acts. K_tau = K for triorthogonal distillation codes; with K in place of K_tau the bound fails (its Example 2.4). So N >= 2 K_tau + 2: a round uses more than 2 raw
  states per output. The published qutrit codes obey it, e.g. [[206,37,4]]_3 of arXiv:2510.10852: 83 <= 207.
- Neither treats finite non-Clifford groups or nonadditive codes. 2612.00424 does cover transversal gates across t blocks of one CSS code (CZ-type for t = 2, CCZ-type for t = 3; its Sec. 2.3), and 2612.00419 cites CCZ across
  three blocks as earlier work. Those blocks are stabiliser codes with many logical qudits and carry no catalogue group, so the hypotheses of `notes_no_transversal_entangling.md` are not met: no conflict with it or with the
  numerical codes below.

## Numerical codes (2026-12-30)

`tools/covariant_codes.py`, stored in `sweep_runs/codes/`, checked from the stored states by
`tests/test_covariant_codes.py`. A site may carry the gate g or its complex conjugate.

- **((8,3,3))_3 with transversal Sigma(360x3)**: g on 3 sites, conj(g) on 5. All one- and two-site errors detected to
  1e-13; 64 equations of full rank at the solution, 138 unknowns. Not found in the literature (brief search: published ones have
  distance 2). None found on 7 qutrits (150 starts for the 4+3 mix).
- **((7,4,2))_4 with transversal Sp(4,3)**: g on 4 sites, conj(g) on 3.
- **((9,4,3))_4 with transversal Sp(4,3)**: g on 5 sites, conj(g) on 4; all 144 encoders, 81 equations, full rank;
  largest violation 1.4e-13. Found on LQ (job 1453422). An earlier try with only 60 encoders failed. The 7+2 and 3+6 mixes
  gave no code (residuals 6e-2 and 8e-2). The file `sp43_5_4_d3.npz` is 16 MB, so it is not in git: copies in
  `sweep_runs/codes/` here and on LQ under /project; rebuild with `find_code sp43 5 4 3`.
- **Sigma(720x4) and Sigma(120x4)_1 are subgroups of Sp(4,3)** (`experiments/subgroup_check.py`: explicit unitary, every
  element matched to 1e-15), so the same code serves them. Every group in the d=2,3,4 catalogue now has a distance-3 code.
- The same search recovers the known ((7,4,3))_4 for 2.A7 and ((5,3,2))_3.
- **((7,3,3))_3 with transversal Sigma(168)**, in three mixes (g + conj(g) sites): 1+6, 2+5, 4+3; residuals below 1e-13, 70
  equations of full rank. 7+0 gave none in 6 starts (none in 400 in the second check, 2027-01-01). Nothing at n=5 or 6 in any mix (20 starts each). Distance 2 at n=5 (0+5, 1+4, 3+2).
- **Site mixes, corrected 2026-12-30.** The tool used to demand a - b = 1 mod d. That is right for Sigma(360x3) (centre Z_3) but too
  strict for Sigma(168) (no centre), 2.A7, Sigma(168x4) and Sp(4,3) (centre +-1). `lift()` now fixes the phases. New mixes tried
  without success: 2.A7 on 5 (all three mixes, distance 2 and 3), Sp(4,3) on 7 (7+0, 1+6, distance 2), Sigma(168x4) on 5 and
  Sigma(60) at d=3 on 5 (distance 3, 8 starts, every mix). Sigma(360x3) on 7 also fails as 7+0 and 1+6 (25 starts).
- **Shortest length for Sp(4,3).** Encoders in lam^a lam*^b exceed those of SU(4) first at n=7: 4+3 sites (25 against
  24), and 1+6 and 7+0 (1 against 0; that single encoder detects no error). When they do not exceed, all encoders are SU(4)-covariant and Eastin-Knill forbids detecting every
  single-site error. So n >= 7 for a ququart logical in the defining representation.
- 2.A7, Sp(4,3) and Sigma(720x4) contain 16 trace-orthogonal elements, enough for teleportation without the Paulis.
  Sigma(168x4) has at most 8 and Sigma(60x4) at most 4 (exhaustive search, `experiments/ueb.py`, second check of 2027-01-01).
- Still missing for all of them: decoding. Existence is numerical, except for the exact Sp(4,3) code below. Entangling gates: next section.

### An exact ((9,4,3))_4 code for Sp(4,3) (2026-12-30)

`experiments/sp43_closed_form.py` (tested). The symmetric search on lenore found 18 symmetric solutions on the 5+4 mix; the most symmetric
one is invariant under S4 x S4 (four of the five g sites, all four conj(g) sites). Such encoders are the operators commuting with
Sp(4,3) on lam x Sym^4 lam = 64 + 36 + 20 + 20 (140 dimensions), a space of dimension 6:
    E = z1 P64 + z2 P36 + a Qa + b Qb + sqrt6 (X + X^T),
Qa the 20 in Sym^5 lam, Qb the 20 in its complement, X the real isometry between them.
- The distance-3 conditions reduce to nine independent equations with rational coefficients (up to sqrt6). Their solution: c = Re(z2 - a) = 3.87747 is the
  largest root of 1512 X^3 + 19457 X^2 - 60816 X - 144864; Re(z1 - b), Im(z2 - a)^2, Im(z1 - b) = (9/4) Im(z2 - a) and all other constants are in Q(c)
  (up to the one square root); (Re a, Re b) runs over a conic. So there is a one-parameter family; none of its members is real.
- Checked: the equations vanish identically modulo the cubic and the conic (sympy); the code built from the formula passes all 36 site pairs to 3e-14
  and is covariant to 2e-15; 50 points of the family pass to 1e-13; flipping the sign of X fails, as it should.
- **Proved exactly** (`experiments/sp43_exact_proof.py`, integer arithmetic): the building blocks have rational entries with denominator 45 (after taking out
  sqrt6), commute exactly with the generators of Sp(4,3), and give 52 integer equations over the five kinds of site pair, of rank 9, all of which vanish on
  the family. The only numbers left in decimals are two signs (tau = 0.39 > 0, conic discriminant 106 > 0 at Re a = -2). So existence of a ((9,4,3))_4 code with transversal
  Sp(4,3) no longer rests on numerics. That x = y holds for every S4 x S4 symmetric solution was only observed.
- The same code serves Sigma(720x4) and Sigma(120x4)_1.
- Less symmetric versions of the qutrit codes were found too (40 starts per space): Sigma(360x3) 3+5 with order 6 (14 encoders), Sigma(168) 1+6 order 3 (14),
  4+3 order 6 (12), pure 4+3 order 6 (12). No exact form for these yet.
- Second pass with 300 starts per space (`sweep_runs/symmetric_codes_300starts/`): the same largest symmetries for 3+5, 1+6 and 4+3, and new codes on Sigma(168) 2+5 with
  order 12 and order 6 (11 encoders each; none found with 40 starts). All spaces were tried; nothing more symmetric was found. Residuals at most 2e-13, no exact forms.

### Are the new distance-3 codes new? (literature search 2026-12-30)

No earlier ((8,3,3))_3 with transversal Sigma(360x3), and no distance-3 code with transversal Sp(4,3), was found. Nor was any code whose transversal group is one of the catalogue groups outside the Clifford groups
with g on some sites and conj(g) on the others. **The device itself is known, cite it:** on colour codes a diagonal gate is applied on one sublattice and its inverse, which is its complex conjugate, on the other (S in two
dimensions, T in three; Kubica and Beverland, arXiv:1410.0069, and references there), and the Steane code carries the one-qubit Clifford group with g on 4 sites and conj(g) on 3; the ((7,2,3)) icosahedral codes of Zhang, Wu, Huang, Zeng, arXiv:2504.20847, put two Galois-conjugate representations of 2I on different sites (as we read it: Z(2pi/5) on three sites, Z(4pi/5) on four), the nearest published case of a site mix for a group outside the Clifford group. Cite it. Suggested wording for the new codes: "to our knowledge".

Full text downloaded and searched by keyword, relevant passages read:
- 2402.01638, 2403.08999: Sigma(360x3) at distance 2 only; Sp(4,3) only as ((4,5,2))_4 with a five-dimensional logical space.
- 2511.14840, 2604.16023 (intrinsic codes): five-dimensional 3.A6 code, distance 2.
- 2610.00865: ((7,4,3))_4 for 2.A7; Sp(4,3) not mentioned.
- 2509.20545: repeats ((5,3,2))_3. 2312.00162: qutrit codes in one SU(3) irrep, only Pauli-type logical gates.
- 2604.05871: codes correcting any single-qutrit error from Sigma(168) or Sigma(72x3), at least 12 qutrits. That group fixes the
  code states up to a phase, so it does not act as a logical gate set; for the Sigma(72x3) code, Sigma(216x3) adds some
  diagonal logical gates. Closest in spirit; cite.
- 2612.02314 (Jakob): the code space is a symmetry sector of a finite subgroup inside one irrep (spins, bosons, Sym^N of a qutrit) and errors are collective operators. The group acts on the code by a phase, so as in 2604.05871 it gives
  no logical gates (its Remark A.2 contrasts this with covariant codes). Distance bound 2 for Sigma(36x3) and Sigma(60), 3 for Sigma(72x3), Sigma(168) and Sigma(216x3), 4 for Sigma(360x3) only (its Theorem 5.3). No overlap, and nothing
  on transversal or entangling gates. (Read in the second check, 2027-01-01.)
- 2403.08999, table: Sigma(168) (there SL(3,2)) on a logical qutrit in four 7-level systems, distance 2. The ((7,3,3))_3 code above
  uses qutrits only and has distance 3; nothing like it was found.
- 2410.02407, 2512.07908, 2603.10981, 2605.22439, 2612.16341: no overlap. 2504.20847 (qubit codes; its site mix is cited above) and 2610.05189 (the source of error-transparent switching, cited in the switching section below) do not overlap with the codes found here.

Also checked: titles of the papers citing 2305.07023, 2403.08999, 2511.14840. Titles of the 27 papers citing 2402.01638 were checked
later (OpenAlex): no overlap. Not checked: anything not on arXiv.

## Entangling gates (2026-12-30)

**No transversal entangling gate** between two blocks that both carry a catalogue group outside the
Clifford groups, for exact codes that detect single errors and hold one logical qudit each, of the same dimension d on both blocks: icosahedral (d=2); Sigma(60), Sigma(168), Sigma(360x3) (d=3); Sigma(120x4)_1, Sigma(168x4), Sigma(720x4), 2.A7 and Sp(4,3) (d=4). Full
argument in `notes_no_transversal_entangling.md`; checked against GAP's tables and by a round of AI referees
(two gaps in the first proof found and repaired, claim unchanged), not yet by a person. The two groups may differ (at the same d; blocks of different d are not covered), and sites may be moved. Groups inside the
Clifford group are not affected (Steane blocks have a transversal CNOT).

**By measurement it works when G contains the Paulis.** `experiments/pauli_subgroups.py`: true for the icosahedral group,
Sigma(360x3) and Sp(4,3) (besides the groups containing the Paulis by construction); false for Sigma(60) and Sigma(168) at d=3, 2.A7,
Sigma(168x4), Sigma(60x4), Sigma(120x4)_1, Sigma(720x4).
- Logical Paulis on several blocks are then transversal, so they can be measured with cat states. The resource (Choi) state of any
  Clifford gate, including SUM or CZ between blocks, is fixed by such measurements, as is the logical Bell measurement;
  corrections are Paulis. This is standard gate teleportation (Gottesman-Chuang), not simulated here.
- So Sigma(360x3) and Sp(4,3) codes get every logical Clifford gate this way, and Howard-Vala injection on Sigma(360x3) can be
  completed, at the price of non-transversal Clifford corrections.
- Sigma(720x4) and Sigma(120x4)_1 can use the ((9,4,3))_4 code, which has the full Sp(4,3).
- 2.A7 and Sigma(168x4) (d=4), and Sigma(168) (d=3): no transversal entangling gate between two blocks of the same d that both have one of these groups, and no Paulis for the
  measurement route. Code switching (below) is the remaining route.
- Not done: a circuit-level fault analysis. Repeating the measurements needs error recovery between rounds, and no efficient recovery
  circuit is known for these nonadditive codes.

## Error rates with ideal recovery (2026-12-30)

`experiments/code_errors.py`: each qutrit depolarised with probability p, Petz recovery (checked against a brute-force calculation on
a three-qutrit code), logical entanglement infidelity. Not a circuit-level study and not an efficient decoder.

| Code | p=1e-3 | p=1e-2 |
|---|---|---|
| bare qutrit | 8.9e-4 | 8.9e-3 |
| [[5,1,3]]_3 | 1.03e-5 | 1.01e-3 |
| CSS [[7,1,3]]_3 | 9.5e-6 | 9.4e-4 |
| Sigma(168) ((7,3,3))_3, mixes 1+6 / 2+5 / 4+3 | 9.7 / 9.7 / 9.8e-6 | 9.6 / 9.6 / 9.7e-4 |
| Sigma(360x3) ((8,3,3))_3 | 5.7e-6 | 6.0e-4 |

**The gain of the last code is the extra qutrit, not the group.** Random stabiliser codes with distance 3 (`stabiliser_errors.py`, same Petz
measure; it reproduces the [[5,1,3]]_3 value): n=8, 277 codes, best 5.65e-6, median 6.8e-6 at p=1e-3 and best 5.85e-4 at p=1e-2; n=7,
535 codes, best 8.9e-6, median 9.3e-6 and 8.9e-4. So the Sigma(360x3) code is as good as the best random stabiliser codes of its length (1 of 277 is better at p=1e-3, 4 at p=1e-2), not better. The
Sigma(168) codes are, at p = 1e-3, 4-5% worse than the median stabiliser code on 7 qutrits and 9-10% worse than the best (3.5-4.6% and 8-9% at p = 1e-2) (92-96% of the 535 are better).
A distance-3 code with the full qutrit Clifford group also exists on the 4+3 mix, the mix of one Sigma(168) code.

## Switching between a Sigma(168) code and a CSS code (2026-12-30)

Aim: an entangling gate for Sigma(168) by switching to a CSS [[7,1,3]]_3 code with transversal Clifford and SUM (constructed for the same 4+3
mix, `switch_path.py`; g covariance checked for X, Z, F, S).
- If one unitary carries a code and all its single-site errors to another code, their two-site marginals agree. The CSS code is pure
  (all maximally mixed), so a **pure** Sigma(168) code is needed. One exists on the 4+3 mix (`S168_4_3_d3_pure.npz`, residual 1e-14). Such solutions are rare: the rate noted when it was found was about one
  start in 170, and in the second check of 2027-01-01 the current `pure_codes.py` found two in 1068 starts, the first at start 545 (another code than the stored one). None on 1+6 or 2+5 (249 and 120 starts). In the solution
  examined all three-site marginals of the code projector (the maximally mixed code state) are maximally mixed too, to 5e-10; those of single code states are not (deviation 4e-2).
- Pure codes that keep the common transversal S3: 86 flat directions near the Sigma(168) code, 9 of them trivial (site or logical
  unitaries). So the code can be deformed; whether the family reaches the CSS code is being computed (LQ, eight alignments).
- The walk (`switch_path.py`) comes within 0.025-0.030 of the CSS code and then slows down, because the CSS code is a singular point: 962 flat directions there against 86
  along the way. `switch_blowup.py` treats this: with x = goal + s d the equations for d stay regular at s = 0. Test: branches with
  86 flat directions do leave the CSS code. All eight walks from Sigma(168) have been carried to s = 0 this way (86 flat directions throughout; errors below the stopping tolerance 1e-12 of the correction step: in the rerun of 2027-01-01, 13 points per walk, at most 3e-16 down to a tenth of the starting distance (s = 0.003), at most 8e-13 and 1e-13 at the two last points before s = 0, and at most 2e-14 at s = 0 itself; the first run had given "below 3e-14" throughout). The start is singular too (107 flat directions) and passes the same test (all four alignments, below).
  Four walks (seeds 0, 5, 6, 7) repeated with steps of at most 0.05 instead of 0.3 (LQ 1454428) end at the same distance from the CSS code, 0.026-0.028, though at other points than the coarse walks (0.035-0.038 away, in nearly orthogonal directions seen from the CSS code; not a change of frame), and are carried to s = 0 as well: errors at most 5e-13, 86 flat
  directions throughout. The largest correction (0.17-0.40 of the step) is always on the first step, where the walk leaves the singular start; the tangent cosine is lowest between the first and the second step (0.77-0.88), except for seed 5
  (0.84 near the end, where the count of flat directions starts to change). The logs of the eight walks, of the four fine walks and of the first-step runs below are in `sweep_runs/switching/logs/`. The blow-up runs were repeated in the second check (2027-01-01) from the ends of the four fine walks (errors at most 5e-13 and 86 flat directions at each of 13 points down to s = 0, as stated), from the ends of the eight coarse walks (above) and from the start for the four alignments (as stated in the next sentence); the outputs are in `sweep_runs/switching/logs/blowup/`. No sign of a jump between branches. The blow-up test at the start passes for all four
  alignments: from a pure code 0.025-0.029 away, reached by a short step in the direction of the walk, down to s = 0 with errors at most 9e-13 and 86 flat directions throughout (107 at the start itself). The point the
  walk itself reached in its first step (recomputed with the same rule and step size, 0.041-0.048 away; the walk did not store it) goes down to s = 0 in the same way for all four (LQ 1457023, `switch_blowup.py FILE first`):
  errors at most 9e-13, 86 flat directions at every one of 13 points, change of direction at most 0.015 per step. So the start, the walk and the CSS code are joined by one path, as far as steps of this size can show. Floating-point evidence, not a proof.
- **2.A7 and Sigma(168x4)**: Sigma(168x4) is a subgroup of 2.A7 (explicit unitary, all 336 elements matched to 3e-14), so one code serves both.
  Two Steane blocks form a ((7,4,3))_4 code with transversal two-qubit Clifford group and block-to-block CNOT, pure, with conj(g) on all sites. Pure 2.A7 codes
  exist on the same 0+7 mix and on 4+3 (found within two starts each). The two groups share an A6 of order 360, which cuts the path problem to 422 real unknowns
  and 308 conditions (`experiments/switch_a6.py`, alignment in `sweep_runs/switching/A6_alignment.npz`).
  **A path exists numerically**: three of four starting codes (seeds 0, 2, 3) reach the two-Steane code through pure distance-3 codes with the shared A6, 113 flat directions
  throughout. Both ends are singular (153-155 and 253 flat directions) and both pass the blow-up test (errors at most 1e-12). Seed 0 repeated with steps of 0.01
  instead of 0.05 gives the same result (correction/step at most 0.28, tangent cosine at least 0.93, so no sign of a jump). Seed 1 stopped at its first step, leaving a start
  with 158 flat directions; the cause was not examined. Floating-point evidence, not a proof.
- Such a path only shows that an error-transparent switching unitary exists, in the sense of Bradshaw, arXiv:2610.05189 (there for permutation-invariant qubit codes; cite it as the source of the concept). It would act on all seven sites at once; no
  circuit is known.

