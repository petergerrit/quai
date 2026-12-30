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
- **pi rotations are 9% above the published ~4.1, and this is not resolved.** That value lies below the t -> infinity
  floor (4.19), so it cannot be a converged one. They say their best gates are close to T12; in our tests, gates
  0.003 rad away from T12 give 4.05 at t=50 and 4.35 at t=120. So the best value depends on how close a sample
  lands to T12 and on t. Their raw data at t=500 would settle it.
- Both ensemble minima are the true best of our 1e4 samples: no gate outside the 100 taken to t=500 can beat them,
  because delta(t) never decreases. This is not guaranteed for the Haar row on Hurwitz.
