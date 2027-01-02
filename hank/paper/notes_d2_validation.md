# d=2 against arXiv:2505.00683

Their Q_T has the number of distinct conjugates |S_T| in the numerator (stated explicitly in v3 of the paper: S_T is "a set of distinct gates, not a list with repetitions"). This equals our N = |C/Z(C)| for every gate
with a trivial stabiliser, that is, for all random gates and for T12, but not for named gates that commute with part of C: P(pi/4) has 6 distinct conjugates under the Clifford group, not 24. With the distinct count the same delta
gives 30.4 for T and 34.4 for sqrt(T) (ours 53.9 and 61.0), and on two-qubit Clifford 10.4 for CS, 20.0 for T(x)1 and 15.2 for T(x)T (ours 23.8, 55.1, 27.4; distinct conjugates 60, 30, 180 of 11520). No ranking discussed in these notes
changes. The published ~52 for P(pi/4) corresponds to 23 or 24 in the numerator, not 6.

**Decided (author, 2027-01-01): we keep N = |C/Z(C)| in the numerator for every gate, and the paper says that this differs from arXiv:2505.00683 and why.**
- What differs: only named gates that commute with part of C. Their numerator is then N divided by the number of elements of C/Z(C) that fix the gate up to a phase; delta is the same in both.
- Why ours: (1) one numerator per base group, so on a given group Q_T orders gates exactly as delta does, that is, as the spectral estimate of the number of non-Clifford gates. With distinct conjugates a gate that commutes
  with more of C gets a smaller Q_T at the same delta and the same estimated count. (2) The values printed in arXiv:2505.00683 for named gates correspond to the group order as well (P(pi/4) above), so ours are the numbers a
  reader can compare with their figures. (3) No conclusion depends on the choice: with distinct conjugates T and sqrt(T) still come in the wrong order against the real counts (30.4 and 34.4; `notes_q_t_vs_counts.md`, section 2),
  and so do CS and T(x)1. Named gates are ranked by exact counts and growth in either case.
- What speaks for theirs, to be said in the paper: the counting bound is sharp with distinct conjugates. After n gates at most N |S_T|^n operations are reached, so their Q_T has the floor 1, while ours cannot go below
  log N / log |S_T| for a named gate (1.77 for T on the Clifford group). We read our Q_T of a named gate as an upper bound that is loose for this reason too.
- Where a named gate is compared with their paper we give both numbers, as in this paragraph.
Their plots and quoted values use log(N-1) (see below). Their quoted values are for t=500.

| Case | Ours, t=50 | Ours, t=500 | The same with log(N-1) | Published |
|---|---|---|---|---|
| Clifford + P(pi/4) | 51.91 | 53.88 | 53.16 | ~52 |
| Clifford, order-8 gates, best of 1e4 | 3.54 | 3.73 | 3.68 | ~3.7 |
| Clifford, floor | | 3.47 | 3.42 | ~3.4 |
| Hurwitz + T12 (equals the floor) | 4.17 | 4.19 | 4.043 (floor 4.045) | ~4 |
| Hurwitz, pi rotations, best of 1e4 | 4.20 | 4.46 | 4.30 | ~4.1 |

- Order-8 agrees. T12 and the floors agree in their units: T12 is 4.04, on their floor 4.045, which they write as ~4.
- **P(pi/4)** is 3.6% above the published value (2.2% in their units, 53.16 against ~52). The rise to delta = .942727 at t=387 was
  confirmed by brute force; see the resolved bullet below.
- **Resolved (2026-12-30): the published plots use log(N-1), not log N, in the numerator.** Read off the vector
  figures, their floors are 4.045 (Hurwitz) and 3.419 (Clifford), i.e. log 11 and log 23 over log(1/delta_opt),
  although their Eq. for Q has log|S|. In their units our values are 3.68 for order 8 (their histogram starts at
  3.677), 53.2 for P(pi/4) and 4.30 for the best pi rotation.
- **pi rotations agree as a distribution.** Our 10^4 histogram matches theirs bin by bin at t=5 and t=50 (chi^2 per
  bin 0.8 and 0.7; 0.6 and 0.6 for order 8; their bars are whole counts out of 10^4). Their ~4.1 at t=500 is the lowest occupied bin edge, 4.137, a bin holding one
  gate; it lies above their own floor. Gates 0.0003 rad from a T12 axis give 4.08-4.10
  at t=500 in the same units, and 0.001 rad away 4.27-4.29 (second check, 2027-01-01: all irreps to t=500, two directions each; the earlier 4.06-4.08 and 4.25-4.32 sampled every tenth irrep above t=120 and were slightly low).
  Their best is, as they write, obtained for gates close to T12 (in our runs a gate must lie within about 1e-3 rad of one of the 12 T12 axes to fall in that bin); it is one sample, not a different result.
  Our own best, 4.30 in their units, is a different gate, 0.35 rad from every T12 axis; none of our 1e4 gates is closer to one than 0.0055 rad.
- **P(pi/4) resolved (2026-12-30): our value is confirmed, and the limit is exact.** Clifford + T acts on the tree with three branches per vertex, and one T moves a vertex to a neighbour, so on
  Clifford-invariant functions the averaged gate is (adjacency operator)/3 with spectrum up to 2 sqrt(2)/3 = 0.942809. Hence Q_T -> 53.96 (53.24 with log 23).
  - Calculation independent of the kernel (`experiments/clifford_t_limit.py`): all spins up to 500 lie below the limit; delta jumps at t = 34 (0.940617), 144 (0.941329) and 387 (0.942727), the kernel's values.
  - With log 23, t = 144-386 gives 51.86 and t = 387-500 gives 53.16. The published "~52 for t = 500" equals the value before the last jump; whether they rounded coarsely or missed that jump cannot be seen
    from the paper. Nothing is left to explain on our side. Quote 53.9 at t = 500 and 54.0 as the limit.
  - Proof: `notes_clifford_t_limit.md` (checked by AI referees, no error found; read and approved by the user, 2026-12-31). The upper bound on Clifford-invariant functions is known (arXiv:1704.02106, Eq. (3.10); arXiv:2609.37368, Sec. V), and the framework for Clifford + T is in Sarnak's 2015 letter: cite all three. An earlier version here was wrong for the vectors that are not Clifford-invariant (it used weak containment in l^2 of the group, impossible for finite-dimensional
    representations of a non-amenable group); an elementary bound replaces that step.
- Both ensemble minima are the true best of our 1e4 samples: no gate outside the 100 taken to t=500 can beat them,
  because delta(t) never decreases. This is not guaranteed for the Haar row on Hurwitz.
