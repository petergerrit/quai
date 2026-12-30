# Whole-step cost of a lattice gauge simulation (2026-12-30, first pass)

`experiments/lgt_cost.py`. Question: how much of the per-rotation saving survives in a full Trotter step, given that Toffolis still need T?

**Inputs.** T gates and rotations of the published qubit primitives for Sigma(36x3) and Sigma(72x3), primitives per link and step for the
Kogut-Susskind and improved Hamiltonians, 10^3 lattice, 50 steps, total synthesis error 1e-8 (the papers' own benchmark). Rotation counts are inferred from
the published 1.15 log2(1/eps) T per rotation. The fast Fourier transform entries are the papers' estimates, not circuits.

**Result, Kogut-Susskind** (reduction in the number of non-Clifford gates):

| Gate added to T | 36x3, direct FT | 36x3, fast FT | 72x3, direct FT | 72x3, fast FT | Break-even cost per gate |
|---|---|---|---|---|---|
| sqrt(T) | 2.0 | 1.7 | 2.0 | 1.9 | 2.0 T |
| P(2pi/9) | 2.2 | 1.8 | 2.2 | 2.0 | 2.2 T |
| T24 | 4.6 | 2.8 | 4.6 | 3.4 | 4.6 T |

- **Against repeat-until-success (RUS) synthesis the picture changes.** The papers assume 1.15 log2(1/eps) T per rotation, 2.7 times fewer than the
  ancilla-free T counts we compare with. Against that baseline sqrt(T) and P(2pi/9) *lose* (0.7-0.9), and T24 wins 1.3-1.7 with a break-even of 1.7 T.
  Whether the other gates have an equally good RUS or mixed method is not known to us; until then both baselines must be quoted.
- tau60 (icosahedral base) has no Clifford group or transversal CNOT, so it does not fit these circuits.
- The required eps is 1e-16 to 1e-19, while our exact counts stop at 1e-4. The step between is a linear extrapolation in log(1/eps).
- Nothing yet about how many rotations are ninth-root phases, for which P(2pi/9) is exact with 2.5 gates on average. The direct Fourier transform is synthesised by a generic method,
  so its rotations are generic. For the fast transform the split must be read off its circuit; that is where P(2pi/9) could win clearly.
- Sigma(216x3): the draft paper's resource tables are unfinished, so not included. No qutrit version yet.
