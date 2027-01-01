# d=2 against arXiv:2505.00683

Their definition of Q_T is the same as ours, with N = |C/Z(C)|, but their plots and quoted values use log(N-1) (see below). Their quoted values are for t=500.

| Case | Ours, t=50 | Ours, t=500 | The same with log(N-1) | Published |
|---|---|---|---|---|
| Clifford + P(pi/4) | 51.91 | 53.88 | 53.16 | ~52 |
| Clifford, order-8 gates, best of 1e4 | 3.54 | 3.73 | 3.68 | ~3.7 |
| Clifford, floor | | 3.47 | 3.42 | ~3.4 |
| Hurwitz + T12 (equals the floor) | 4.17 | 4.19 | 4.043 (floor 4.045) | ~4 |
| Hurwitz, pi rotations, best of 1e4 | 4.20 | 4.46 | 4.30 | ~4.1 |

- Order-8 agrees. T12 and the floors agree in their units: T12 is 4.04, on their floor 4.045, which they write as ~4.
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
