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
- P(pi/4): 53.88 is 53.2 in their units, against "~52"; ours is 51.9 there for t = 150-386 and rises at t=387.
  A small difference remains (2%).
- Both ensemble minima are the true best of our 1e4 samples: no gate outside the 100 taken to t=500 can beat them,
  because delta(t) never decreases. This is not guaranteed for the Haar row on Hurwitz.
