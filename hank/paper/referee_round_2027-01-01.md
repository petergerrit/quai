# Referee round on the notes, 2027-01-01

Five AI referees each read one part of the notes and compared it with the code, the stored data and the cited papers. For each referee a second agent then tried to refute every finding with its own checks.
Not refereed again: the proofs in `notes_no_transversal_entangling.md` and `notes_clifford_t_limit.md`, which had their own rounds.

Result: 49 findings; 41 confirmed, 7 confirmed in part, 1 refuted. All confirmed points are corrected in the notes, tables and code (same commit as this file). The line numbers below are those before the corrections.
The lists of wording points and of things not checked are the referees' own and were not verified by a second agent in the first round; the second check at the end of this file went through them.

## notes_lattice_gauge_cost.md, lines 1-160 (cost model, mixed and pure qutrit circuits, fermion strings)

| Finding | Lines | Weight | Verdict | Problem |
|---|---|---|---|---|
| lgt-a-1 | 40-41 | major | confirmed | The qutrit case is published. Bocharov, Cui, Roetteler, Svore, 'Improved Quantum Ternary Arithmetics', arXiv:1512.03824 (Quantum Inf. Comput. 16, 2016), Sec. 5.3: Eq. (7) writes zeta_3^(ijk) as a product of zeta_9 phases of affine functions of i, j, k, and Fig. 18 ('A circuit for Lambda(Lambda(Z))') has four P9-type gates (P9, ... |
| lgt-a-2 | 141, 149 (table 133-139) | moderate | confirmed | The totals table (and tab_lgt_qutrit.tex) does not contain 15 and 42 T_(3) per link but 30 and 84: lgt_cost.per_link_pure calls strings.extra(..., erase=True), which pays again for erasing, as the rest of that table does. The notes quote only the erased-by-measurement value, which belongs to the later 'resources' convention, ... |
| lgt-a-3 | 62, 124-126 | minor | confirmed | Three numbers were not updated when the circuits changed and nothing marks them as old. (a) The packing now has 13 entanglers, not 16 (the 16 is the version before the stored flag). (b) The break-even prices 10, 20, 25 T belong to the hopping with 76/84/84 entanglers; with the current 64/72/72 they are 13, 26 and 35 T. (c) The ... |
| lgt-a-4 | 72-78 | minor | confirmed | The first four values are the wire counts of the first-version hopping circuit, which no longer exists. Line 85 marks the hopping counts as replaced, but not this column, so it reads as the current register need. Current files: the largest of the four gates has 12, 18, 20, 22, 36 qutrits (hopping 12, 15, 19, 21, 23); the Wilson ... |
| lgt-a-5 | 54, 99, 127 | minor | confirmed | Small errors in quoted ratios. (54) The code gives 4.68, so 4.7x; 4.8 looks copied from the Wilson column. (99) The lowest value is 0.44 or 0.45 (Delta(54) staggered), so the range is 0.4 to 0.8. (127) Even without the strings (the state line 141 refers to) the code gives 0.64, 0.91, 1.14, 1.13, 0.80 and 1.23, 1.31, 1.51, 1.47, ... |
| lgt-a-6 | 153 | minor | confirmed | arXiv:2605.26041 (Li, Xu, Ding, 'Asymptotically Optimal Depth Fermionic Permutation on 2D Grid Quantum Architecture without Ancillas') is cited in the notes but has no entry in paper/references.bib. The other seven papers of this paragraph are there and their authors and titles agree with arXiv. |
| lgt-a-7 | 121 | minor | confirmed | Not supported by anything in the repo: there is no search function or test, ORDER is a constant in pure_fermions.py. With the current code the claim cannot be rerun, because for 20 of the 24 orders by component the circuit is wrong (the hopping modes are no longer neighbours and the signs through the modes in between are not ... |
| lgt-a-8 | 29 (used by notes line 5) | minor | confirmed | One input differs from the published value: arXiv:2612.19261 Eq. (56) prints 18890.8 + 441.6 log2(1/eps) for Sigma(72x3), which is also 2 x 7238.4 + 4414 from its Table 12. The code has 18884.8. The other seven hopping entries and all 40 pure-gauge entries agree with the paper. The effect is 6 T per link out of about 42000, so ... |

Wording points ("done" = taken up):

- (done) Line 155 'our depth is logarithmic in the rows': add 'plus 3 layers per column' (line 148 has it). On an L^3 lattice the depth grows like L, so it is not on the scale of the O(1) and O(log N) of the cited papers.
- (done) Line 60 '2.1e10 for qubits': this is the notes' own evaluation with 3(d-1) multiplications; arXiv:2611.08161 prints 2.3e10 (its formula has 6(d-1)). Say 'our evaluation'; same for the 'Published' pure-gauge column of tab_lgt_totals.tex.
- (done) Line 141 'raises them by 1-6%': true for the U_S and T_(3) columns; the R column rises by 0.2 to 0.8%.
- (done) Line 128 '(6.3e8 mixed, 6.1e8 qutrit)': with the strings the qutrit value is 6.2e8 (6.27e8 against 6.23e8), still a near tie.
- Line 85 '22 qubit rotations before' and line 125 '8 to 16 before' describe the same old mixed circuit with and without the 6 rotations of the hop; say which.
- (done) Line 82: the 6 T_(3) for a CNOT on bits in qutrits is the CX row of Table 2 in arXiv:2603.04548; cite it together with the AND.
- Lines 49-55: the 'Wilson' column is the four-component count; line 108 only says the r = 1 savings apply to 'columns below'.
- Line 43 'its phases cost two sums in total': two products k += a b are meant.
- Line 150: the 100 x 10 check is not in the tests (largest sign test 16 x 4); it takes 47 s by hand.
- Line 98 'about 4e-15': the precision per gate runs from 2e-15 to 3e-14 depending on group and matter.

Not checked by the referee:

- Line 20: '8 are cube-root phases, 30 belong to three qutrit Hadamards'. The source of the truncated transforms (ref. [96] of arXiv:2612.19261) is not in literature/; the draft there uses 14 rotations per qutrit Hadamard. Only 62 = 71.3 / 1.15 was checked (and 38 = 30 + 8 is the rotation count of the Delta(27) transform).
- Lines 119-123: R from 14 T_(3) and a borrowed state, 49 T_(3) for the old packing, 1448 to 1656 T_(3) for the first Wilson circuit: old code, not rerun. Only the totals that follow from them were recomputed.
- Line 18: 'No repeat-until-success method is known to us for the other gates' and the validity of continuing counts from 1e-4 to 1e-16: no search and no data.
- Gate counts in tab_gate_counts.tex were taken as given, not recomputed from sweep_runs/packed.
- arXiv:2510.05099, 2605.26041, 2412.05616, 2402.01243 and 2204.00552 were read at abstract level only; arXiv:2602.20661, 2509.08898 and 1711.05395 through page summaries of the first 100000 characters, not end to end.
- Whole-step circuits with strings (trotter.py) were not run, because of the memory and time limits. The bound '1 xor per site for the closing link' rests on the site parities being shared with the exchange; I did not check that in a circuit.
- The exchange sign at 100 x 10 was checked with the default 200 random occupations only.
- The entangler proposals named in line 64 (section 'Measured uncomputation') belong to another part and were not read.

## notes_lattice_gauge_cost.md, lines 161-364 (kinetic phase, hopping, multiplication, literature)

| Finding | Lines | Weight | Verdict | Problem |
|---|---|---|---|---|
| lgt-b-1 | 161-170, 325-335 | moderate | confirmed | The grouped construction (flags from Toffolis, one parity rotation per eigenvalue class, uncompute) is already the published kinetic-phase gate for Sigma(216x3) in arXiv:2611.08161. The first sentence therefore holds only for the seven smaller groups. The notes do not credit the technique anywhere, and "What is known already" ... |
| lgt-b-2 | 319, 323 (also ... | moderate | confirmed | The 6.8e10 is the number printed in arXiv:2611.08161, which counts 4+26(d-1) multiplications (the 6(d-1) convention). Every other "published" total in the table is recounted with 3(d-1), so the 19x mixes two conventions and line 323 does not hold for it. Counted like the rest, the ratio is about 16x. The same recount makes the ... |
| lgt-b-3 | 322, 342-358 | minor | confirmed | This conclusion belongs to the older configuration (published transforms and published hopping), yet it sits after the final table. With the current circuits the notes themselves give a possible alignment gain of 1.14-1.50x in pure gauge and 1.09-1.55x staggered (line 322). Line 322 marks only the table as older, not the ... |
| lgt-b-4 | 363 | minor | confirmed | The 5% holds for the published fermion totals only. For the pure-gauge totals, which the notes also list as "published", the effect is larger: 8.5% for BT and up to 6.1% for BO. The list also omits one entry that the code flags: the Delta(27) trace, 148.8 + 4.45 log2, which is not a whole number of rotations. |
| lgt-b-5 | 172, 340 | minor | in part | Both checks are correct (reproduced), but neither is exercised by the repo's tests as set up. (a) The transforms are in a file outside the repo, and test_phase_gate.py compares only the sorted eigenvalues, so it would pass if a circuit put the right values on the wrong register states. (b) The project venv has no qiskit, so ... |
| lgt-b-6 | 225 (and ... | minor | confirmed | The published value is 18890.8 + 441.6 log2(1/eps). The entry labelled published is 6 T too small. The effect on totals and on the ratio 16.3 is negligible, but it is a transcription error in a quoted number. |
| lgt-b-7 | 241 against 314 | minor | confirmed | Two tables in the same file give different values for the same published number. The paper prints 1.8e10 and the model gives 1.75003e10, which rounds to 1.8e10. |
| lgt-b-8 | 174-175 | minor | confirmed | The counts do not match the paper or the cited note. Read literally, the printed condition b = c != 0 gives 4 states for each four-dimensional irrep of Sigma(36x3), where 16 are needed; the 8 of Sigma(72x3), built from the two, needs 64. The "cost notes" are an unpublished file outside the repo, and it calls this a typo in the ... |
| lgt-b-9 | 293 | minor | confirmed | The circuit has 41 ancillas. |

Wording points ("done" = taken up):

- (done) Line 228: 'error at most 2e-15' was 3.2e-15 for Sigma(216x3) here; line 304: 'at most 1e-14' was 1.2e-14 for Delta(27). Round up.
- Line 228: test_hopping.py leaves out Sigma(216x3) (list(SHAPE)[:-1]); the statement for all eight groups is covered only by hopping.main(), which takes 1.6 s.
- (done) Line 322: 'The table in the next section' is two sections further on (Choosing g and the Trotter step).
- Line 345: the BO phase gate also has irrational ratios (6 -+ 3 sqrt2), not only the BO trace.
- Line 275: V, X0, D0 generate a group of order 72 that contains the centre (D0^3 = w^2); it is SL(2,3) only in its action on (q, r).
- Lines 252-253: q stands for both the coset factor in g = h q and the digit q.
- (done) Line 206: 'the hopping term is 48-90%' is hopping plus mass, as line 246 says.
- Line 213: arXiv:2612.19261 does cite the follow-up by the same group (Bender, Zohar, Farace, Cirac 2018, arXiv:1804.02082, in Sec. I); say so, so the sentence is not read as 'the scheme is uncited'.
- (done) Lines 173, 174, 191: 'its primitive-gate paper', 'the older Sigma(72x3) paper' (arXiv:2511.17437) and 'the fast-transform paper' have no arXiv number and are not in references.bib.
- Line 340: 'compared with the exact operator' is the action on one random state; for the Sigma(72x3) and Sigma(216x3) multiply files it is 20000 random pairs. All pairs are checked on the circuit in memory, and the file text is tested to equal it.
- Line 333: arXiv:2610.16827 could be named as the nearest related work (functions of the irrep label on class functions only).
- references.bib: Gustafson:2026bkx has 'Perez, Sebastian Osorio', while GustafsonJi:2024sig has '{Osorio Perez}, Sebastian'.

Not checked by the referee:

- Line 191: the order of the two 3's of BO in the fast-transform paper and the claim that the other order costs one or two more CNOTs; only the BT map was compared.
- Line 175: 'A different layout that only differs by CNOTs costs nothing extra' was not tested.
- Line 292: the published one-Toffoli Q8 multiplication circuit was not looked at.
- Line 333: 'about 15 papers were checked' cannot be verified. arXiv:2405.12890 (block encodings of discrete subgroups) was found by search but not read, so whether it treats the kinetic term without a transform is open.
- arXiv:2612.42441 and Sec. 7 of arXiv:2608.28573 were read at the level of abstract, introduction and section openings only (the HTML of the latter is partly garbled).
- The inputs of the T24, sqrt(T) and P(2pi/9) gains (lgt_cost.COUNTS and the linear continuation) were taken as given; only the arithmetic on top was recomputed.
- Upper-bound statements (230, 269) and 'no optimiser was run' cannot be tested; no attempt was made to shorten the circuits.
- The circuits were not derived by hand; correctness rests on the numerical checks above (random states for kinetic, hopping and QASM; all elements or pairs for trace, multiplication and the fermionic product).
- The mixed and pure-qutrit uses of the same digits, and the compact trace circuit with 9 helpers, belong to other parts.

## notes_lattice_gauge_cost.md, lines 365 to the end (resources, whole steps, helper wires)

| Finding | Lines | Weight | Verdict | Problem |
|---|---|---|---|---|
| lgt-c-1 | 484-487, 505 | moderate | confirmed | The gate percentages written today are too small. Today's change to curve() adds the key "fast kinetic" to `times` and `old` before the base is computed, so for mixed Sigma(72x3) and Sigma(216x3) with staggered matter the base contains the kinetic step twice (5243.5 T per link instead of 3982; 2817.5 instead of 2313). Wires and ... |
| lgt-c-2 | notes 464, 501, 503 | moderate | confirmed | The search is complete over its own list of moves (Dijkstra over subspaces of F_3^5, every complement of the chosen wire is enumerated, 2664 = 1+121+1210+1210+121+1 is right), and "no solution without a helper" holds (with one wire only <p>, <m1>, <m2>, <m3> are ever reached; the test asserts plan(1, ...) is None). But the list ... |
| lgt-c-3 | 580-582 | moderate | confirmed | These steps were run with 1 particle, not 2. 10077696 = 648^2 x 24 is one particle in 24 modes; two particles would be 648^2 x 276 = 115893504. With one particle no sign between particles is exercised, so the label overstates what the check covers. Line 451 of the same notes says "1 for the larger groups". (The mixed row is ... |
| lgt-c-4 | 391 | minor | confirmed | The 7-45% is the effect of both new rules together. Most of it is the Toffoli price going from 7 T to 4 T; erasing by measurement alone saves much less. A sentence in the paper that credits 45% to measured uncomputation would overclaim. Also the lower end is 7.8%, so 8 if rounded. |
| lgt-c-5 | 394, 408, 456, 458 against 381-392 | minor | confirmed | Two prices of a rotation are used in the same section without saying so. The totals table pays 1.15 log2(LINKS x rotations / 1e-8) + 9.2 = 62 to 68 T per rotation; all depths, and the 10% rule for the compact circuits, use 73 T (accuracy 2^-55, resources.ROT). The T depths are therefore 7 to 8% higher than with the accuracy of ... |
| lgt-c-6 | 491 | minor | in part | Stale after today's change: the example itself now gives 34261/8248 = 4.2 (it was 34261/8813 = 3.9). Over the comparable points of the two curves the ratio is 3.8 to 4.8. |
| lgt-c-7 | 544-545 | minor | confirmed | The R count holds for directions 1 and 2 only. The spin rotation of direction 3 has 60 R. |
| lgt-c-8 | 429 | minor | confirmed | The wire counts are right (69 qubits; 60 qubits + 17 qutrits = 86.9 bits), but the reason is stale: since commit 019d543 the simulator falls back to one column per wire above 62 bits of index, and the notes themselves report a run above that limit (Sigma(216x3) Wilson ring mixed compact: 44 qubits + 17 qutrits = 70.9 bits). So ... |
| lgt-c-9 | 376-377 | minor | confirmed | True as a sentence, but in this paragraph it reads as a second source for the gate L(C). The D(S3) part of that paper (Sec. 6.6, "Generalization: Magic States from D(S3)") prepares qubit and qutrit magic states by lattice surgery through D(S3); for the qubit-qutrit gate it points to Sajith et al. The paper should not cite it ... |

Wording points ("done" = taken up):

- (done) Line 367, 'cheaper and more honest rules': reads as if the published convention were less honest; 'cheaper and more detailed' keeps to decisions 3 and 4.
- (done) Line 409, 'at the same depth': it is 3 and 6 T layers more (4638 against 4635, 5259 against 5253), as line 505 and the table say.
- (done) Line 499, price 'none' for Sigma(72x3): no gates, but 3 layers more in the _fast file (341 against 338) and 4 in the compact file (346 against 342).
- (done) Line 503, 'the search over all 2664 sets of sums finds no solution with none': without a helper the search only reaches <p>, <m1>, <m2>, <m3>; 2664 is the number of all subspaces.
- Line 378: the factor 18 is the best case of arXiv:2612.07095 (transversal CSUM and F, 5 patches, 9 d + 26 rounds); its conservative case has 6 patches for 41 d rounds. Say so, and say where the 8 T per entanglers comes from (2 CCZ at 4 T?).
- Line 444: one row stands for k = 1, 2, 3; for k = 1 (mixed) the first Trotter error is 0.0258, not 0.0259.
- Line 536-537, 'do not set the number of wires': true for the listed points; at the low end of the pure curve the 4 helpers per site are the floor (28000 = 24000 + 4000), and they are the serial helpers.
- (done) 'Not done' lists only the optimiser; open items stated elsewhere in this part (no synthesis algorithm for the U_S words, price and threshold of the entangler, standard Sigma(216x3) whole steps, no code distance, routing or factories) could be collected there.
- references.bib: Sajith et al. is cited in arXiv:2510.20890v3 as PRX Quantum 7, 010361 (2026), and that paper carries 'Accepted in Quantum 2026-08-31'; both entries have only the eprint (not checked on the journal pages).
- (done) sign_sums.replace: the assert tests that gates moved behind the block do not touch r, p, t, u, but not y, which the Sigma(216x3) block reads; the written file is checked, so nothing is wrong now.

Not checked by the referee:

- Whole steps above Delta(27) and Q8 (machine limit): every error, gauge and Trotter-error entry for Delta(54), Sigma(36x3), Sigma(72x3), Sigma(216x3), BT and BO; also Delta(27) triangle, the Wilson circle for k = 2, 3 and for k = 1 on qubits and pure qutrits. For these only the amplitude count, the case options and the wires declared in the file were checked.
- The rows left out by decision 8 (Sigma(216x3) mixed compact whole steps; 'wires at once: 55 qubits; 44 qubits + 17 qutrits; 51 qutrits').
- The searches themselves were not rerun: beam search limits of schedule.CHOSEN ('fewest wires within 10%' over limits 1 to 20), the random search of schedule3 ('up to about 25 minutes per limit'), and 'Found but above the gate limit: 15 qutrits (+14%), 16 (+10.1%)'. Only the saved files were checked.
- History statements: 'Wilson fermions: 96 layers (was 444)' (96 checked, 444 not), and '24 states missed up to 4 T_(3)' (line 567).
- The qubit files of circuits/compact were read with the small reader of schedule.load, not through qiskit (qasm.verify).
- Chen et al.: the DOI in references.bib; Sajith et al.: 'about d rounds' taken from the description in arXiv:2612.07095 ('a sweep ... lasts about d_g rounds'), not located in the paper itself.
- Whether the layer count of an e32 (3 layers for 3 T_(3) and one entangler in resources.classify) fits 'an entangler as one layer' was not resolved.
- Note on the runs: the scratch folder is shared and another referee overwrote a script of the same name; one of my commands therefore ran their script once (it only read circuit files and printed). All results above come from scripts written and run in the same command or kept in the subfolder (a local file) .

## notes_fault_tolerance.md

| Finding | Lines | Weight | Verdict | Problem |
|---|---|---|---|---|
| ft-1 | 81-82 | moderate | confirmed | The bound is misquoted. The paper proves it for K_tau, the number of logical qudits that carry magic, under the hypotheses K_tau >= 1 and d_Z >= 2, and for degree t = 3 over any field, not only qutrits. The paper gives an explicit example to show that the bound fails with K in place of K_tau. The example [[206,37,4]] and the ... |
| ft-2 | 83 | moderate | confirmed | The premise is wrong for arXiv:2612.00424, which does treat transversal entangling gates between code blocks: its Section 2.3 covers CZ- and CCZ-type gates applied transversally across t blocks of the same CSS code, and its bound applies to them. arXiv:2612.00419 also cites qutrit codes with CCZ across three blocks as the prior ... |
| ft-3 | 59-60 | moderate | confirmed | Stale since the Sigma(168) column was added to paper/tables/tab_d3.tex. On Sigma(168), Howard-Vala (1,1,2) and U_S change strongly between Clifford conjugates of the group. The table caption ("for one orientation, with seven diagonal elements") and notes_q_t_vs_counts.md section 12 say so; this sentence contradicts them. The ... |
| ft-4 | 138-139 | moderate | in part | As a general statement this is contradicted by standard literature. On two-dimensional colour codes the logical phase gate is the physical phase gate on one sublattice T and its inverse (its complex conjugate, since it is diagonal) on the complement, and H is real and applied to every site. So every Clifford g is implemented as ... |
| ft-5 | 158-162 and 173 | minor | confirmed | The summary drops a hypothesis of the approved note: both blocks must have the same logical dimension d. The list mixes d = 2, 3 and 4 and says the two groups may differ, so a reader takes, for example, an icosahedral block next to a Sigma(168) block, or Sigma(168) next to 2.A7 (line 173), as covered. The note lists different d ... |
| ft-6 | 191-193 | minor | confirmed | True for the Sigma(360x3) code only. The three Sigma(168) ((7,3,3))_3 codes (9.70, 9.70, 9.80e-6 at p = 1e-3) are worse than the median random stabiliser code of the same length (9.32e-6) and rank in the worst 4 to 8 percent of the sample. They are also worse than the CSS [[7,1,3]]_3 code (9.48e-6). The differences are small (4 ... |
| ft-7 | 37-38 | minor | confirmed | This is the qubit calculation and is right for qubits, but the sentence does not say so, and the same names are used for the qutrit gates diag(e^{i theta},1,1) in tab_d3.tex. For the qutrit P(2pi/9) it is false: that gate is in the fourth level of the qutrit hierarchy. Its correction X P X^-1 P^-1 is diag(zeta^-1, zeta, 1) up ... |
| ft-8 | 208 | minor | confirmed | The stored end points are not the same place. For each seed the coarse and the fine walk have the same start and goal, but their ends are 0.035 to 0.038 apart, which is more than the distance of either end from the CSS code (0.025 to 0.028). Seen from the CSS code the two ends lie in nearly orthogonal directions (about 86 ... |
| ft-9 | 14-16 (and notes_fault_tolerance.md 39, ... | minor | confirmed | The entries reproduce for the stored orientation, but the differences between the rows are artefacts of that orientation. (a) The notes say sqrt(SWAP) is CS up to Clifford gates and uses the same state; correspondingly 2^4:A5 (tr.) and 2^4:S5 (tr.) each contain the corrections of CS in about a third of their Clifford conjugates ... |
| ft-10 | 14, 16-17 | minor | confirmed | Stale against the notes. The section "An exact ((9,4,3))_4 code for Sp(4,3)" (notes lines 126-129) says the existence of this code "no longer rests on numerics", and the exact test passes. The table still marks it as numerical. notes_q_t_vs_counts.md line 51 ("a numerical distance-3 code" for Sp(4,3)) has the same staleness. |
| ft-11 | 6 and 13 | minor | confirmed | For the qubit Clifford group codes of any distance with the full transversal Clifford group are standard (two-dimensional colour codes, with transversal H, CNOT and phase gate), so 3 is not the best distance in the literature. Two colour-code blocks give the same for the two-qubit Clifford row. The qutrit row is treated ... |

Wording points ("done" = taken up):

- (done) Line 79: 'however small the target error' holds under the paper's assumptions: noiseless Clifford operations and input infidelity below a threshold (guaranteed value 1/(198 e) = 1.9e-3 for the example); 49.5 is the asymptotic N/K for kappa = 1/12.
- (done) Line 81: the bound is for degree t = 3 over any alphabet, not specifically 'for qutrits'.
- (done) Line 108: 'Eastin-Knill forbids detecting any single error' should read 'forbids detecting every single-site error'.
- (done) Line 136: the heading says 'the two distance-3 codes', but three new codes are discussed (the Sigma(168) ((7,3,3))_3 was added).
- (done) Line 159: 'icosahedral, Sigma(60), Sigma(168), Sigma(360x3) at d=3' reads as if the icosahedral group were at d = 3.
- Line 202: 'all three-site marginals are maximally mixed too' holds for the code projector (deviation 5e-10), not for single code states (deviation 4e-2); say which.
- Line 186-187: seven.json stores only p = 1e-3; the 9.4e-4 at p = 1e-2 reproduces (9.415e-4) but is not in the stored file.
- Lines 110-111: no script for the trace-orthogonal sets is in the repo (the numbers reproduce).
- Line 208: the four *_fine.npz walk files are not tracked in git.
- swiftbot/tools/codes.py still lists 'Kubischta-Teixeira [[7,1,2]]_3' and '[[5,1,2]]_3' and no code for Sigma(72x3), the old-table claims that the notes correct.
- arXiv:2612.02314 (December 2026, symmetry-sector codes for finite subgroups, distance bound 4 for SU(3)) is not in the literature list; by its abstract it is of the same kind as 2604.05871 (the group fixes the code space up to a phase), so no overlap, but it was not read.
- references.bib: Prakash:2026good and Prakash:2026singleton are @article entries without a journal; the other preprints are @misc.

Not checked by the referee:

- Results that exist only as cluster jobs (LQ 1453422, 1454428, 1457023): the blow-up tests of switch_blowup.py (errors, 86 flat directions down to s = 0), the step statistics of the fine walks (correction per step 0.17-0.40, tangent cosines 0.77-0.88), and the first-step recomputation. Only the stored start, end and goal states were examined.
- The 2.A7 to two-Steane path (three of four seeds, 113 flat directions, 153-155 and 253 at the ends, 308 conditions, seed 1 stopping): no output is stored besides A6_alignment.npz, and the build step takes minutes and writes a file. The existence of pure 2.A7 codes on 0+7 and 4+3 was not checked either (the stored s7f_0_7_d3.npz is not pure).
- Numbers of starts in unsuccessful searches (150, 25, 80, 46, 20, 8, 6 starts; 'about one start in 170'), and the residuals 6e-2 and 8e-2 for the 7+2 and 3+6 mixes of Sp(4,3).
- For the ((9,4,3))_4 search: '81 equations, full rank' (building the 144 encoders needs more memory than allowed). The stored code itself was verified.
- Symmetric-code searches (40 and 300 starts): only file names and json summaries were compared with the notes; '50 points of the family pass' and 'flipping the sign of X fails' were not run (the test at Re a = -2 was).
- 'Petz recovery checked against a brute-force calculation on a three-qutrit code': no test or script for this was found in the repo.
- Literature: for 2509.20545, 2312.00162, 2504.20847, 2410.02407, 2512.07908, 2603.10981, 2605.22439, 2610.05189, 2612.16341, 2511.14840, 2604.16023 only title, authors and abstract were checked, not the statements 'no overlap', 'distance 2' or 'repeats ((5,3,2))_3'. The checks of citing papers (OpenAlex) were not repeated. That the full qutrit Clifford group is transversal on the Golay code and in the experiment of ...
- d=4 orientation statements: '6 or 36 Clifford conjugates that disagree' and 'T(x)1 is universal on one copy and not on another' (only the containment of injection corrections was sampled over conjugates); the values in tab_d4_named.tex were not recomputed.
- The proofs in notes_no_transversal_entangling.md and notes_clifford_t_limit.md (approved, per instructions), and the correctness of lift() beyond the group orders and the passing tests.

## notes_q_t_vs_counts.md, notes_resource_costs.md, notes_d2_validation.md

| Finding | Lines | Weight | Verdict | Problem |
|---|---|---|---|---|
| qt-1 | 175-189 (row 183, bullets 186-189); ... | moderate | confirmed | The growth estimate for exactly this case is in section 3 of the same note (478 per gate on the 8 copies, 2.7 fewer gates), but the column shows "--". The exact ratio is above that estimate and falls with n (3.37 at n=1, 3.07 at n=2), so the bullet is false for this row, and 3.07, the largest d=4 saving in the table, reads as ... |
| qt-2 | notes 3-11 against 17-20; tex rows 6-11 | moderate | in part | The same note shows (lines 17-20, and I confirm from the figures) that the published numbers carry log(N-1). The note's table and the generated tab_d2_validation.tex still set our log N values beside them with no column or footnote in the published convention; the tex comment only warns about the pi-rotation row. Like for like ... |
| qt-3 | 38-39, 53-56, 113; resource note 20-24 | moderate | in part | (i) Three values of one quantity are in use: 9.8 (sections 3, 4, cost note), 9.5 (section 8) and 9.17 (behind the law value .148 in section 11). 9.8 is the exact ratio at the fourth gate, while 8.1 for CS is a sampled fifth-gate value (stored 8.2 +- 0.43; exact fourth-gate ratio 8.36), so 1.09 is not like for like: same depth ... |
| qt-4 | 21-25 | minor | in part | Stated as fact, but by the note's own numbers a gate must lie within about 1e-3 rad of a T12 axis to fall in that bin (4.137-4.266). There are 12 such axes, so a uniform sample of 1e4 pi rotations is expected to hold 0.06 such gates (0.015 within 5e-4 rad). Our sample holds none: the nearest gate is 0.0055 rad away (4.61 in ... |
| qt-5 | 51-52 | minor | confirmed | The count with T, sqrt(T) and sqrt(T)^3 at one gate each exists in the packed data and is reported nowhere (not in COUNT_LABEL, so not in tab_gate_counts.tex, and not in the notes). It gives 2.5 times fewer gates than T at all three accuracies, against 2.1 for sqrt(T) alone, and is the number to set beside ref. [6] ("nearly ... |
| qt-6 | 141, 149 | minor | confirmed | Both savings are rounded up twice: ln 39.21 / ln 6 = 2.048 and ln 235.6 / ln 6 = 3.049, so to one decimal they are 2.0 and 3.0. Every other saving in sections 3 to 9 recomputes to the printed digit. The comparison with U_S still holds. |
| qt-7 | 32-47 | minor | in part | Section 3 names no data file, and its numbers are in none of the stored ones. The stored growth files have one exact level for these rows and sampled second-gate values 246.7 +- 5.0, 476.1 +- 12.1, 373.4 +- 8.8 and 198.2 +- 3.0 (errors 1.5-2.5%). Section 11's law value for CS on 2.A7 (.395) is computed from 373, not from the ... |
| qt-8 | 27 | minor | confirmed | The limit is 53.96, as notes_clifford_t_limit.md says twice (lines 7 and 20). 53.24 and the later "54.0 as the limit" are right. |
| qt-9 | 128 | minor | confirmed | Eleven. Of the 18 groups, seven are rows of the table above (two-qubit Clifford, Sigma(60x4), Sigma(120x4)_1, Sigma(168x4), Sigma(720x4), 2.A7, Sp(4,3)); the ququart Clifford row is not one of the 18. Left over are A5, Sigma(120x4)_2, Sigma(360x4) and the eight 2^4:H groups. |
| qt-10 | 170-171 | minor | confirmed | The inverse is a different coset in three more runs quoted in the same note: the random gate on Sigma(216x3) (2.91, section 11), and the random gate and the generically oriented Howard-Vala on Sigma(168) (2.76 and 2.77, section 12). |
| qt-11 | 14 | minor | refuted | Stale since t=8 was completed: .625 is the value at t=6 and 7, and delta is .675 at t=8 (the 19.9 -> 23.8 of the convergence section). The sentence carries no t, unlike the one before it, and nothing marks it. The sentence on T(x)1 and T(x)T still holds at t=8. |
| qt-12 | 161 | minor | confirmed | In the packed data t=5 raises delta for up to 6 of the 108 gates of a group, not 0-2. "t=7 none" is right for all 18 groups. If only a subset was checked at the time, the note should say which. |

Wording points ("done" = taken up):

- (done) notes_q_t_vs_counts.md line 50-51: Sp(4,3) has 'a numerical distance-3 code'; notes_fault_tolerance.md (lines 114-129) now proves the ((9,4,3))_4 code exactly.
- notes_q_t_vs_counts.md line 12: '3035 pairs' predates Sigma(168); with it the count is 3209, still no violation.
- notes_q_t_vs_counts.md line 71: 'within 1%' is true of the gate count (ln 352 / ln 360 = 0.996); the growth itself is 0.8-2.2% below 360 on the six copies.
- notes_q_t_vs_counts.md line 169: 'up to 5e11 per target' holds for the 60-target runs; the 20-target T4 run on 2.A7 used 1.4e12.
- notes_q_t_vs_counts.md: the section 'd=4 convergence in t' has no number (it is section 10) and is dated after sections 11 and 12, which follow it.
- (done) notes_q_t_vs_counts.md lines 184-185: the estimate column is '--' for the random gate on Sigma(216x3), although section 5 gives 3.0.
- notes_resource_costs.md line 61-62: '11x or more for ninth-root phases' holds for eps <= 1e-3 (7.2x at 1e-2), and the 21 targets include 18th roots; 'general rotations' are 250 Z rotations.
- notes_resource_costs.md line 6-7: the table is at eps = 1e-3, while the Break-even column of the cited tab_gate_counts.tex is at 1e-4; say so beside the citation.
- notes_resource_costs.md line 26-28: the T12 break-even 3.2 at 1e-4 is an upper bound like that of tau60 (one target unsolved) but is not called 'at most'.
- notes_resource_costs.md line 19: the random-gate count charges g and g^-1 one gate each; for a generic gate the inverse is not a Clifford conjugate, unlike for P(theta) and the involutions T12, T24, tau60.
- notes_resource_costs.md is dated 2026-12-29 and does not yet refer to the exact counts of sections 11-12.
- (done) notes_d2_validation.md lines 13-14 ('coarse rounding', 'Hurwitz floor 4.19 written as ~4') are superseded by the log(N-1) bullet and could go.
- tab_d2_validation.tex: 'Hurwitz, Haar, best of 10^4: 4.41' carries no mark, although the note says this minimum is not guaranteed.
- tab_d4_named.tex shows CS and sqrt(SWAP) at t=8 with no sign that they have not converged, which the note asks for.
- paper/main.tex line 277 (old draft) still sets 51.91 beside ~52 as agreement, which notes_clifford_t_limit.md says not to do.

Not checked by the referee:

- No growth run was repeated for the large groups (Sp(4,3), 2.A7, Sigma(720x4), Sigma(360x3) with all D gates): the notes were compared with the stored json files and with the level sizes in the exact-count files only. 'Best of up to 40 sampled copies' and 'the rest reach too few operations in the first step to win' rest on reading the scripts.
- 'At t=3 every copy gives the same delta as Clifford' was checked for the stored copy of each group only, not for the 12 and 64 aligned copies.
- The exact searches themselves (up to 5e11 products per target) and the d=2 minimal-count searches were not re-run; all ratios were rebuilt from the stored npz files.
- Job numbers and cluster statements (job 1454160, 120 items none failed, local agreement to 5e-14) cannot be checked from here.
- Near-T12 values (4.06-4.08 and 4.25-4.32): checked only for one gate at 3e-4 rad and two at 1e-3 rad, with all irreps to 120 and every tenth to 500; no script or data for the note's numbers is in the repository.
- The chi-square values 0.8 and 0.7 have no script in the repository; my figures (0.7-0.9) depend on the sample size assumed for the published histograms (1e4 or about 5950 inside the plotted range).
- The published figures were read from the v2 source in literature/. arXiv has v3 (20 May 2026) and the journal version; their text has the same quoted values, their figures were not re-read.
- arXiv:2608.11160: abstract only; it says arbitrarily small Z rotations at any level of the Clifford hierarchy, the word 'dyadic' was not confirmed. arXiv:2409.17595 was not opened. arXiv:2608.25797, 2609.09993 and 2403.06228 were read as abstract summaries only, not the full text.
- arXiv:1704.02106 Eq. (3.10), arXiv:2609.37368 Sec. V and Sarnak's letter belong to the approved note and were not opened; only the bibliography entries were matched.
- Journal data of arXiv:2505.00683 (Phys. Rev. A 114, 012454) beyond the DOI, which matches.
- paper/main.tex was not refereed.

## Second check of the wording points and of the things not checked (2027-01-01, later)

The 59 wording points and the 45 things not checked in the lists above had been taken from the referees as they stood. Five further AI readers, one per part, went through every one of them with their own
scripts and the cited papers; the computations that decide a point were then repeated once more by the session that edits the notes. Checks worth keeping are now scripts and tests in the repository (end of this section).

**Wording points: none of the 59 was refuted.** Those not yet taken up in the first round are corrected now.

**New findings** (corrected in the same commit unless marked open; line numbers are not given because the notes moved):

Lattice notes
- Two saved compact circuits did not follow the stated rule (fewest wires with at most 10% more gates): the qubit kinetic step and the mixed trace gate of Sigma(216x3). BT and BO had never been searched. The rule was run again for every
  saved circuit (limits 1 to 20, hold 1 and 5): the two circuits are replaced (16 qubits, 80 AND, T depth 2568, +2%; 16 + 5 wires, 47 AND, 21 entanglers, 803, +9%), BT and BO have compact circuits, and the curves and whole steps that use
  them are rebuilt. The other 16 saved circuits agree with the rule.
- sqrt(T): the notes compared our search counts with repeat-until-success T only. The published fallback synthesis (arXiv:2203.10064, Tab. 1) is now quoted: with sqrt(T) at the price of T the gain over T is 1.31-2.30 in the cost model with
  fallback on both sides; with sqrt(T) at four T there is no gain.
- P(2pi/9): with exact cube-root phases the ratio for Delta(27), pure gauge, is 1.05 (0.98-0.99 for the other SU(3) groups). "Still lose" is qualified where it occurs.
- Closing links with mode qutrits: the bound (15 and 42 T_(3) per site) needs the site parities of the exchange kept and one tree per line. `experiments/closing_links.py` builds this and checks the signs (13.4 and 40.4 per site on 100 x 10).
  The whole steps of `trotter.py` do not share and use about 7 and 29 per site.
- Credits added: CNOT on qutrits from 6 T_(3) (arXiv:1605.02756, through Lemma 4 of arXiv:2603.04548), the sign of a single R (Lemma 5 there), Jordan-Wigner reordering without ancillas (arXiv:2605.12600, next to arXiv:2509.08898),
  nearest related work on character transforms (arXiv:2610.16827, arXiv:2610.05752).
- Q8 multiplication from X, CNOT and Toffoli: two Toffolis are needed for every one of the 5040 labellings (exhaustive). A 7 T circuit of another kind is not excluded.
- The digit gates V, X0, D0 generate a group of order 72 (V and X0 alone Q8).
- Price of an entangler: derivation written out (8 T = 2 x 4 T in the best case, about 37 T conservatively).
- The random search of `schedule3.py` does not reproduce its files in a new run; the notes say so and the files are the record.
- The order of the two three-dimensional irreps of BO in the published transform of arXiv:2408.00075 was open after the second check: our reading of the published figures could not be confirmed by simulation, so
  nothing is concluded from them. Settled afterwards from the text of the paper (table of irreps, twiddle matrix, layout stated for BT): e = 0 holds the irrep printed with the minus sign, with H_E = 8. The phase gate and its
  QASM file now use this order (two more CNOTs); details in `notes_lattice_gauge_cost.md`.

Q_T notes
- Version 3 of arXiv:2505.00683 takes the number of distinct conjugates as the numerator of Q_T (6 for P(pi/4) on the Clifford group). Our tables use |C/Z(C)|. Both sets of numbers are now in `notes_d2_validation.md`. Decided by the
  author afterwards: keep |C/Z(C)| and explain the difference in the paper; the reasons are written there.
- A sentence on savings in `notes_q_t_vs_counts.md` had not followed the corrected 9.68: the last two rows are 2.9 (2.A7) and 3.2 (Sp(4,3)).
- Gates near T12: Q_T 4.08-4.10 at 0.0003 rad and 4.27-4.29 at 0.001 rad. The chi-square of the histograms is given with its assumptions.
- The bound check covers 3209 (group, gate) pairs. Footnotes mark the two d=4 values that have not converged in t and the Haar row that is a best-of-10^4.

Fault-tolerance notes
- **Gate table:** 2^4:S5 (intransitive) is not a usable base for T(x)1 and T(x)T. On the orientations where the corrections lie in the group the gate adds nothing (delta = 1). The row now names the two-qubit Clifford group
  (`experiments/orientations.py`). Conjugate counts corrected (6 and 36).
- "About one start in 170" for pure Sigma(168) codes was not reproduced: two in 1068 starts with the current `pure_codes.py`. The notes give both.
- Unitary error bases: "at most 8" and "at most 4" come from an exhaustive search (`experiments/ueb.py`).
- To cite: arXiv:2504.20847 (site mix with two Galois-conjugate representations, the nearest published case) and arXiv:2610.05189 (error-transparent switching). arXiv:2612.02314 was read: no overlap.
- The logs of the switching walks were fetched from the cluster and are in `sweep_runs/switching/logs/`. They agree with the notes (end distances, corrections, 86 flat directions, first-step runs). Two wordings changed: the walks end
  0.025-0.030 from the CSS code, and the lowest tangent cosine is between the first and the second step. The blow-up runs from the ends of the four fine walks were repeated: errors at most 5e-13 and 86 flat directions
  at each of 13 points, as in the notes. Those from the start (four alignments) agree as well: points 0.025-0.029 away, errors at most 9e-13, 86 flat directions at every point, 107 at the start. Those from the eight coarse walks give 86 flat directions at every point, but the errors are not "below 3e-14" throughout as the notes said: at most 3e-16 down to a tenth of the starting distance (s = 0.003), at most 8e-13 and 1e-13 at the two last points before s = 0, at most 2e-14 at s = 0. All are below the stopping tolerance of the correction step (1e-12). The sentence in the notes now says this. The outputs of all 16 runs are in `sweep_runs/switching/logs/blowup/`.

**Things not checked: what was run now**
- All whole Trotter steps were run again from the stored files: see "Whole steps run again" in `notes_lattice_gauge_cost.md`.
- The hopping check covers all eight groups (test). All 39 QASM files and the compact qubit files were read back with qiskit. The exact Trotter errors agree for all groups but Sigma(216x3), which was not computed.
- Growth numbers were rerun for the two-qubit Clifford group, Sp(4,3), 2.A7 and the qutrit groups; the exact searches at small n and the d=2 counts at 1e-2 and 1e-3 agree with the stored minima.
- Codes: Jacobian rank 81, the closed form and exact proof for Sp(4,3), the A6 walks and the Petz recovery (brute force, 2e-12) were rerun and agree.

**Still not verified**
- The exact second level of T4 on Sp(4,3) (about 4 GB), the exact columns at the largest n, the counts at 1e-4, and the cluster statements about job 1454160.
- The circuit figures of arXiv:2408.00075 for BO were not simulated successfully by us; the order of the two 3's rests on the text (above).
- The searches themselves remain heuristic where the notes say so (beam search, random search): only their results are checked.
