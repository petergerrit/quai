# What Q_T can and cannot say, and d=4 beyond Clifford

Working note, 2026-12-29. Code: `swiftbot/tools/trace_bound.py`, `swiftbot/tools/coset_growth.py`.

## 1. A lower limit on delta that no base group can beat

The average over c of pi(c g c^-1) has the trace of pi(g), and a norm is at least |trace|/dimension. So for every
finite base group and every orientation

    delta(t) >= max over irreps of |chi(g)|/dim >= (|tr g|^2 - 1)/(d^2 - 1).

- Checked on 3209 (group, gate) pairs at d=2, 3, 4, irrep by irrep: no violations (3035 without Sigma(168)).
- It is reached exactly by T(x)1 (.8438) and T(x)T (.7105) on two-qubit Clifford at t=6, by most P(theta), and by
  T on the icosahedral group (.8047). For CS the limit is .600 and Clifford gives .625 at t = 6, 7 and .675 at t = 8.
- So the large Q_T of gates near the identity comes from the gate, not from the base group.

## 2. Q_T does not rank real gate counts for named gates

Q_T is an upper bound, and it is loose for structured gates. The number of distinct operations reached with n gates
(modulo C) is a direct measure. If it grows by a factor r per gate, any circuit needs at least about
dim SU(d) log(1/eps)/log r gates.

| d=2, Clifford | Q_T (t=500) | growth r | fewer gates than T, from r | from exact counts (eps=1e-4) |
|---|---|---|---|---|
| T | 53.9 | 2.00 | 1 | 1 |
| sqrt(T) | 61.0 | 4.45 | 2.15 | 2.1 |

Q_T puts sqrt(T) behind T; the real count puts it ahead by a factor of two. (Q_T with N = |C/Z(C)| in the numerator, as everywhere in these notes. With the distinct conjugates of arXiv:2505.00683, version 3, the values
are 30.4 and 34.4: the same order. See `notes_d2_validation.md` for the choice.)

## 3. Sp(4,3) and 2.A7 with real two-qubit gates

Copies are lined up with the Clifford group: Sp(4,3) through the Paulis (12 copies), 2.A7 through a shared
Sigma(360x4) (64 copies). At t=3 every copy gives the same delta as Clifford (it is the limit of section 1).
The growth differs a lot (last column: gates needed relative to the same gate on Clifford, from log r):

| Base | Gate | Growth r | Fewer gates |
|---|---|---|---|
| Clifford | CS | 8.1 | 1 |
| Clifford | T(x)1 | 9.8 | 1 |
| Clifford | T(x)T | 33 | - |
| Sp(4,3) | CS | 245 | 2.6 |
| Sp(4,3) | T(x)1, 8 copies | 478 | 2.7 |
| Sp(4,3) | T(x)1, 4 copies | 89 | 2.0 |
| 2.A7 | CS | 385 | 2.8 |
| 2.A7 | T(x)1 | 201 | 2.3 |

- For Sp(4,3) and 2.A7, r is exact to two gates and sampled at the third (`coset_growth.py`, 400 samples, error about 1-2%; the exact second-gate ratios are 248.6, 477.9, 382.4, 200.2). For the Clifford rows it is exact to four
  gates (CS) or three (T(x)1, T(x)T) and sampled at the next, error about 3%; the exact ratios at the fifth gate are 8.17 and 9.68. These values are recomputed, not stored: `sweep_runs/growth/d4_*.json` holds a second-gate sample.
  r could still fall at later gates.
- This is the best possible count, not one achieved by a synthesis algorithm. At d=2 the two agree well.
- A subgroup's larger first step is not a gain: 2^4:A6 with T(x)1 starts at 30 and falls to 10, like Clifford.
- Neither group is ready to use. 2.A7 has a distance-3 code but not all Paulis; Sp(4,3) has the Paulis and, since
  2026-12-30, an exact distance-3 code (`notes_fault_tolerance.md`). In both, the injection correction for these gates is generally outside the base group.

## 4. Correction to the cost note

The CS break-even of 2.8 T there came from Q_T. By growth at equal depth (exact ratios at the fifth gate: 8.17 for CS, 9.68 for T(x)1;
8.36 and 9.86 at the fourth) CS needs 1.08 times more gates than T, so its break-even is about 0.93 T asymptotically, and the published CS costs (1.8-4.4 T) do not reach it. The exact counts of section 11 give falls per gate
.145(2) and .151(3), ratio 0.96(2). Up to six gates CS is still ahead: one CS = 1.06(2) T(x)1 at n = 6, down from 1.53 at n = 1. (Corrected 2027-01-01: the earlier 1.09 compared a fifth-gate sample with a fourth-gate one.)

## 5. d=3

Same measure, relative to Howard-Vala (the qutrit T) on the qutrit Clifford group. Data `sweep_runs/growth/d3_*.json`,
script `swiftbot/experiments/growth_d3.py`. Usual gates in the aligned basis on Sigma(360x3).

| Gate | Sigma(216x3) growth | fewer gates | Sigma(360x3) growth | fewer gates |
|---|---|---|---|---|
| Howard-Vala (all tested) | 6.0 | 1 | 114 | 2.6 |
| P(2pi/9) | 9.8 | 1.3 | 59 | 2.3 |
| other P(theta) | 10.8 | 1.3 | 59 | 2.3 |
| U_S | 62 | 2.3 | 352-357 | 3.3 |
| random (the maximum, r = size of the group) | 216 | 3.0 | 360 | 3.3 |

- U_S on Sigma(360x3) needs at most 0.4% more gates than the best any gate could do with that base group, on all six copies: its growth is 355.7 at the second gate (exact, the same on all six) and 352-357 in the samples,
  0.8-2.2% below the maximum 360.
- Sigma(72x3) gives the same growth as Sigma(216x3) for every named gate, though its first step can be larger.
- Exact for the first 2-5 gates and sampled for one more. On Sigma(360x3) U_S is exact only at the first gate.
- Inverses are not counted as extra gates. Allowing g^-1 at the same cost can only raise these numbers.
- Howard-Vala injection on Sigma(360x3) still needs Clifford gates outside the base group.

## 6. What "d=4" covers

All gates here act on one four-level system, which is the same thing mathematically as two qubits. T(x)1, T(x)T, CS and
sqrt(SWAP) are qubit-style; P(theta) is a one-level ququart phase. Four-qubit gates would be SU(16): not covered.
The single-ququart (Z_4) Clifford group has 768 elements modulo phase, is not contained in the two-qubit Clifford group in
the standard basis (128 elements in common), and its adjoint splits in two, so it is not among our 18 groups. See section 8.

## 7. The literature's qutrit R and D gates

R = diag(1, 1, -1). D(a, b, c) = diag of signed ninth roots: 324 gates modulo phase, 315 not Clifford, in 9 classes up to
Clifford gates on both sides. Script `growth_d3_DR.py`. Savings are relative to Howard-Vala on Sigma(216x3), as in section 5.

| Gate | Sigma(216x3) growth | fewer gates | Sigma(360x3) growth | fewer gates |
|---|---|---|---|---|
| Howard-Vala (one of the 9 classes) | 6.0 | 1 | 114 | 2.6 |
| R | 8.9 | 1.2 | 57 | 2.3 |
| D, one-angle classes (4) | 9.8-11.1 | 1.3 | 59 | 2.3 |
| D, two-angle classes (3) | 19-20 | 1.7 | 117 | 2.7 |
| any D gate at each step | 103 | 2.6 | about 2050 | 4.3 |

- "Any D" counts every D gate as one unit, although they need different resource states. On Sigma(360x3) that is 321
  gates, 6 of them diagonal Clifford gates that this group lacks. One gate reaches 2140 operations (exact); the growth
  at the second gate is sampled (60 samples, error about 3%) on three of the six copies. It can exceed the single-gate
  maximum of 360 because each step has a choice of gate. Script `growth_d3_anyD.py`.
- Only the Howard-Vala class has its injection corrections inside the Clifford group.
- Sigma(72x3) again matches Sigma(216x3).

## 8. Native ququart T gates, all 18 groups

All diagonal gates D with D X D^-1 in the ququart (Z_4) Clifford group were listed (`ququart_t.py`): 48 non-Clifford, in two
classes. Non-diagonal third-level gates were not searched for.

- Class A, (0, 1, 0, 1)/8 of a turn, is 1(x)T. With the ququart Clifford group it generates only a finite group.
- Class B, "T4" = (0, 3, 12, 15)/16 of a turn. It equals S^-1 (x) P(3 pi/8), so read as two qubits it is **sqrt(T) on one qubit**
  up to Clifford gates (checked). It is universal with the ququart Clifford group as far as tested (delta(3) = .50).

Savings below are relative to T(x)1 on two-qubit Clifford (growth 9.68 at the fifth gate, exact; the table first used a sample, 9.5. With 9.68 the last two rows are 2.9 and 3.2 instead of 3.0 and 3.3; the others do not change. Corrected in the second check of the
referee round, 2027-01-01.)

| Base group | T4 growth | fewer gates |
|---|---|---|
| Ququart Clifford (768) | 8.8 | 1.0 |
| Two-qubit Clifford | 19.6 | 1.3 |
| Sigma(60x4) | 59 | 1.8 |
| Sigma(120x4)_1 | 118 | 2.1 |
| Sigma(168x4) | 152 | 2.2 |
| Sigma(720x4) | 704 | 2.9 |
| 2.A7 | 789 | 2.9 |
| Sp(4,3), best copy | 1593 | 3.2 |

- **Orientation (added 2026-12-30).** Sigma(60x4) is conjugate to a subgroup of the Clifford group; its 59 is for a copy turned away from
  it. Turning any group away from the gate's frame can only be ruled out by what fault tolerance needs, see section 12.
- The other eleven groups lie inside the two-qubit Clifford group; in that position they cannot beat 1.3 in the long run (estimate only; section 11 does not see the 1.3). Their first steps
  can look better and then fall (A5 goes from 60 to 41, Sigma(360x4) from 120 to 29 by the third gate).
- Values outside the Clifford group are the best of up to 40 sampled copies (12 and 64 for Sp(4,3) and 2.A7), at two or
  three gates deep, so they are optimistic. Data `sweep_runs/growth/d4_*.json`.

## 9. One, two or all D gates

Savings relative to Howard-Vala on the qutrit Clifford group. Gates in one class C D C count as one gate; exponents are in
units of 1/18 turn. Script `growth_d3_pairsD.py`.

| Allowed at each step | Qutrit Clifford | saving | Sigma(360x3) | saving |
|---|---|---|---|---|
| best 1 D gate | (0,1,9), growth 19.7 | 1.7 | (0,1,5), 118 | 2.7 |
| best 2 D gates | (0,2,9) + (0,1,2), 39 | 2.05 | (0,1,9) + (0,1,5), 236 | 3.05 |
| all D gates | 9 classes, 103 | 2.6 | 27 classes, about 2050 | 4.3 |

- The leading choices are tied within the sampling error: three single gates and three pairs on the Clifford group; most
  120-operation gates and their pairs on Sigma(360x3) (117 against 113, 236 against 219).
- All 9 gates and 36 pairs were run on the Clifford group. On Sigma(360x3) 10 of 27 gates and 45 of 351 pairs were run; the
  rest reach too few operations in the first step to win.
- Clifford: exact to 2-3 gates, then sampled. Sigma(360x3): exact for the first gate, sampled at the second, one aligned copy.
- U_S alone on Sigma(360x3) (3.3) beats the best pair of D gates (3.05).

## 10. d=4 convergence in t (2026-12-31, written after sections 11 and 12)

All 18 groups are complete to t=8 (1260 items). From t=7 to t=8:

- Best random Q_T: unchanged on 14 of 18 groups, at most +0.05 on the other four (2^4:A6 also gets a different best gate).
- Median random Q_T: unchanged on 14 of 18, at most +0.04.
- A single random gate can move by up to 0.84.
- CS, sqrt(SWAP) or both move by 2.3 to 3.9 on each of the nine groups that contain the two-qubit Pauli group: 19.9 -> 23.8 on two-qubit
  Clifford, 18.4 -> 22.0 on 2^4:A6. The other named gates do not move.

Odd t rarely adds anything at d=4 (t=5 moved 0-6 of the 108 gates of a group, 0-2 on 15 of the 18 groups and 26 of 1944 in all; t=7 none), so "no change from t=6 to t=7" was
not a sign of convergence. The step to t=6 raised Q_T by up to about 0.5 (best random) and 0.3 (median); t=8 adds ten times less.
Quote the best and median as lower bounds complete to t=8, nearly settled. Quote CS and sqrt(SWAP) only as lower bounds that
have not converged, and take their cost from the exact counts below. Do not rank groups by the best random Q_T (3.0-3.5).

## 11. Exact counts at d=3 and d=4 (2026-12-30)

`experiments/exact_counts.py` finds the closest n-gate circuit to each of 60 Haar-random targets by comparing with
every product (up to 5e11 per target; 1.4e12 in the longer 20-target run of T4 on 2.A7), so these are true minima, at coarse accuracy. Distance sqrt(2-2|tr|/d).
`experiments/exact_ratios.py` rebuilds the numbers. Only g is used, not g^-1; for CS on Sp(4,3) and 2.A7, and for the random gate on Sigma(216x3), the inverse
is a different coset, so allowing it could only help those (likewise the random gate and the generically oriented Howard-Vala on Sigma(168) in section 12).

Reference gates matched per gate, from the mean log distance, at the largest n inside the reference range:

| Set | Reference | Exact | Growth estimate |
|---|---|---|---|
| U_S, Sigma(360x3) | HV, Sigma(216x3) | 3.29(3), n=3 | 3.3 |
| HV, Sigma(360x3) | same | 2.53(4), n=4 | 2.6 |
| U_S, Sigma(72x3) (same count as on Sigma(216x3)) | same | 2.11(3), n=4 | 2.3 |
| CS, Sp(4,3) | CS, two-qubit Clifford | 2.52(6), n=2 | 2.6 |
| CS, 2.A7 | same | 2.20(5), n=2; n=3 is beyond the 7 reference gates, so > 2.33 | 2.8 |
| T(x)1, 2.A7 | T(x)1, two-qubit Clifford | 2.04(4), n=3 (1.86(8) at n=2) | 2.3 |
| T(x)1, Sp(4,3) | same | 3.07(7), n=2 (3.37(14) at n=1); not settled at two gates | 2.7 |
| one random gate, Sigma(216x3) | HV, Sigma(216x3) | 2.91(4), n=3 | 3.0 |

- Ratios rise with n towards the estimate, because the first gate gives less than the later ones. Exception: T(x)1 on Sp(4,3) falls towards it and is still above it. The larger group starts closer to the target (worth 0.78
  reference gates at n=0); per gate after that the ratio is 2.6 and 2.8.
- **Counting law.** log distance falls by log(r)/(d^2-1) per gate. Measured/predicted: HV .223/.224, U_S on
  Sigma(360x3) .742/.735, HV on Sigma(360x3) .581/.592, CS on Clifford .145/.140, T(x)1 .151/.151 (law from the exact fifth-gate ratio; .148 from a sample), CS on 2.A7
  .396/.395, T(x)1 on 2.A7 .355/.353. The short runs on Sp(4,3) lie above the law: CS .390(8)/.367 (n <= 3), T(x)1 .438(15)/.411 and T4 .561(17)/.490 (one step each).
- **Exception: T4 (sqrt(T) type) on the two-qubit Clifford group**, .129 against .201. The fall is still speeding up
  (.107, .119, .136, .154), but up to n=5 it is worse than T(x)1. The estimated 1.3x gain is not seen at these
  accuracies; do not quote it as established. On 2.A7 the longer run (20 targets, n=3) gives .433(12) against .443, so
  T4 follows the law there. On Sp(4,3) it has only n=1,2, too few to test.

## 12. Sigma(168) at d=3 (2026-12-30)

168 elements, trivial centre, a 2-design but not a 3-design (sixth trace moment 7 against 6). It contains no qutrit Paulis, so
named gates have no preferred orientation. Two frames tried (`experiments/growth_168.py`): "z7", with seven diagonal elements, and
"s4", with 24 signed permutation matrices. Reference: Howard-Vala on the qutrit Clifford group, 60 targets as in section 11.

| Gate | Growth, z7 | Growth, s4 | Exact saving (better frame) | log-distance fall: measured / law |
|---|---|---|---|---|
| U_S | 166 | 19 | 2.72(4), n=3 | .651(14) / .639 |
| Howard-Vala (1,1,0) | 23 | 37 | 1.87(3), n=4 | .413(12) / .450 |
| random gate (haar000) | 168 | - | 2.76(4), n=3 | .683(18) / .640 |
| P(theta), five angles | 23 | 17-18 | not run | |

- The largest possible growth is about 168 per gate, so U_S in the z7 frame is close to the best any single gate can do.
- **Generic orientations.** In each of 12 random orientations Howard-Vala and P(2pi/9) reach the maximum growth, 168. The exact saving for
  Howard-Vala in one of them is 2.77(4) at n=3 (fall .665(13), law .640), as good as U_S.
- So with a free orientation the choice of gate hardly matters: the group size sets the count. The same would hold for other groups.
  The price is structure: a turned Howard-Vala gate no longer has Clifford or Pauli injection corrections, and preparing its
  resource state is an open question. The orientation must therefore be stated with every named-gate saving.

Q_T at t=20 (job 1454160, 120 items, none failed; the 48 items also run locally agree to 5e-14). The same 100 random gates on each group:

| Group | Floor | Best | Median |
|---|---|---|---|
| Sigma(72x3) | 2.94 | 3.17 | 3.81 |
| Sigma(168) | 2.74 | 2.98 | 3.60 |
| Sigma(216x3) | 2.69 | 3.14 | 4.01 |
| Sigma(360x3) | 2.61 | 2.99 | 3.94 |

- The mean delta on Sigma(168) is .0190(75) below that on Sigma(216x3), although the group is smaller (59 of 100 gates are better).
- Named and diagonal gates in the tables and figures are for the z7 frame only. The three Howard-Vala classes differ there
  (Q_T 13.1, 6.5, 19.5), because no Paulis relate them.
