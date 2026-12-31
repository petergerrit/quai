# d=2 against arXiv:2505.00683

Their definition of Q_T is the same as ours, with N = |C/Z(C)|. Their quoted values are for t=500.

| Case | Ours, t=50 | Ours, t=500 | Published |
|---|---|---|---|
| Clifford + P(pi/4) | 51.91 | 53.88 | ~52 |
| Clifford, order-8 gates, best of 1e4 | 3.54 | 3.73 | ~3.7 |
| Clifford, floor | | 3.47 | ~3.4 |
| Hurwitz + T12 (equals the floor) | 4.17 | 4.19 | ~4 |
| Hurwitz, pi rotations, best of 1e4 | 4.20 | 4.46 | ~4.1 |

- Order-8 agrees. T12 and the floors agree once their coarse rounding is allowed for: by their own formula
  the Hurwitz floor is 4.19, which they write as ~4.
- **P(pi/4)** is 3.6% above the published value and matches it at t=50. The rise to delta = .942727 at t=387 was
  confirmed by brute force.
- **Resolved (2026-12-30): the published plots use log(N-1), not log N, in the numerator.** Read off the vector
  figures, their floors are 4.045 (Hurwitz) and 3.419 (Clifford), i.e. log 11 and log 23 over log(1/delta_opt),
  although their Eq. for Q has log|S|. In their units our values are 3.68 for order 8 (their histogram starts at
  3.677), 53.2 for P(pi/4) and 4.30 for the best pi rotation.
- **pi rotations agree as a distribution.** Our 10^4 histogram matches theirs bin by bin at t=5 and t=50 (chi^2 per
  bin 0.8 and 0.7, same for order 8). Their ~4.1 at t=500 is the lowest occupied bin edge, 4.137, a bin holding one
  gate if the smallest bar is one count; it lies above their own floor. Gates within 0.0003 rad of T12 give 4.06-4.08
  at t=500 in the same units, and within 0.001 rad 4.25-4.32 (t > 120 sampled every tenth irrep, so slightly low).
  Their best is one sample very near T12, not a different result.
- **P(pi/4) resolved (2026-12-30): our value is confirmed, and the limit is exact.** Clifford + T acts on the tree with three branches per vertex, and one T moves a vertex to a neighbour, so on
  Clifford-invariant functions the averaged gate is (adjacency operator)/3 with spectrum up to 2 sqrt(2)/3 = 0.942809. Hence Q_T -> 53.97 (53.24 with log 23).
  - Calculation independent of the kernel (`experiments/clifford_t_limit.py`): all spins up to 500 lie below the limit; delta jumps at t = 34 (0.940617), 144 (0.941329) and 387 (0.942727), the kernel's values.
  - With log 23, t = 144-386 gives 51.86 and t = 387-500 gives 53.16. The published "~52 for t = 500" equals the value before the last jump; whether they rounded coarsely or missed that jump cannot be seen
    from the paper. Nothing is left to explain on our side. Quote 53.9 at t = 500 and 54.0 as the limit.
  - Proof of the limit, from published results. (1) C24 is the unit group, modulo scalars, of the maximal order O of the Hamilton quaternions over Q(sqrt 2) (Parzanchevski and Sarnak, arXiv:1704.02106,
    Sec. 4.1.3), and Clifford + T is the S-arithmetic group at the prime sqrt(2) (Kliuchnikov, Maslov, Mosca, cited there as [KMM13b]). That prime has norm 2, so the tree has 3 branches. (2) T moves a vertex to a
    neighbour and C24 permutes the three neighbours, so on C24-invariant functions the average of c T c^-1 is A/3. (3) Every infinite-dimensional representation at that prime in L^2(PU(2)) is tempered (Ramanujan;
    Blasius 2006, Theorem 1, arXiv:math/0511007: Hilbert modular forms with weights at least 2 and congruent mod 2, all finite places; here Q(sqrt 2), weights (2j + 2, 2); same argument as Sec. 5.1 there), so |A| <= 2 sqrt 2 on them. (4) Vectors that are not invariant: temperedness bounds the norm by that on l^2 of the group; the average commutes with C24 and has
    nonnegative coefficients, so replacing f by its root mean square over C24 does not lower <Mf, f>. (5) The action on PU(2) is free almost everywhere, so the norm on l^2 is also a lower bound for the limit.
  - Not in that paper: the number 2 sqrt(2)/3 itself, and the prime sqrt(2) is not one of its examples (its octahedral ones are 5 - sqrt 2 and 3 + sqrt 2). Our derivation, not refereed; all
    references are now in references.bib (Blasius:2006, CowlingHaagerupHowe:1988 for step 4). The user should read it before it is called a theorem.
- Both ensemble minima are the true best of our 1e4 samples: no gate outside the 100 taken to t=500 can beat them,
  because delta(t) never decreases. This is not guaranteed for the Haar row on Hurwitz.
