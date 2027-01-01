# Pure qutrit circuits

Every wire is a qutrit. Written and checked by `python -m swiftbot.experiments.pure_qutrit` (run from the folder above `swiftbot`). Do not edit by hand.

Group element: `omega^p C^q E^r Z^s V_j^f D0^[y]`, `Z = V^2`, `V_j = D0^j V D0^-j`, `[y]` = 0, 1, -1; s and f are 0 or 1, and j = 0 when f = 0. Matrices: `matrices()` in `swiftbot/experiments/hopping.py`.
This layout differs from the QASM files and from `circuits/mixed`.

Lines: `# comment`; `parameter name`; `wire name 3 data|ancilla` (ancillas start and end in 0); then one gate per line, first gate first. Arithmetic mod 3, `omega` = exp(2 pi i/3), `zeta` = exp(2 pi i/9).

| Gate | Action | Cost |
|---|---|---|
| `neg a`, `add a k`, `sum a b k` | x -> -x; a -> a + k; b -> b + k a | free (Clifford) |
| `f3 a s`, `z3 a k` | \|x> -> sum_y omega^(s x y) \|y> / sqrt 3; omega^(k x) | free (Clifford) |
| `r a` | diag(1, 1, -1) | one R |
| `t3 a s` | zeta^(s [x]), [x] = 0, 1, -1 | one T_(3) |
| `diag a A B` | diag(1, e^(-i t A), e^(-i t B)), t the parameter | synthesised |
| `rot12 a [re im]` | exp(-i t (z \|2><1\| + h.c.)), z = re + i im, or 1 if left out | synthesised |
| `u a ...` | fixed 3x3 matrix, row by row, real and imaginary parts | synthesised |

## Fermions (`hopping/`, `wilson/`)

Written and checked by `python -m swiftbot.experiments.pure_fermions`. Wire `n<site><spinor><colour>` holds one mode, 0 or 1. All signs between the modes of the link are in the circuit, strings through other
sites are not. Mode order: site x, then y; colours 0, 1, 2 within a spinor component.

- `hopping/`: staggered, exp(-i t (psi_x^dag U(g) psi_y + h.c.)), one component.
- `wilson/`: r = 1, one file per direction k = 1, 2, 3. exp(-i t H), H = psi_x^dag gamma^0 (i gamma^k - 1)/2 U(g) psi_y + h.c., gamma^0 = diag(1, 1, -1, -1), gamma^k = ((0, sigma_k), (-sigma_k, 0)).
  Spinor components in the order 2, 3, 1, 0. Each file is one complete link term with four spin rotations; neighbouring links of one direction share them (see `gates` in `pure_fermions.py`).

## Fermion signs through other sites (`signs/`)

Written and checked by `python -m swiftbot.experiments.strings`. `exchange_<rows>x<columns>_<m>modes.txt`: the sign that changes the mode order of a lattice from (row, column) to (column, row), m modes per site, wire
`n<row>_<column>_<mode>`. After it the links along one direction join neighbours. One such circuit per direction and step. 16 x 4 with 3 modes: one direction of a 4^3 lattice, staggered; 4 x 2 with 12 modes: of a 2^3 lattice,
Wilson. Other sizes: `python -m swiftbot.experiments.strings write rows columns modes`.
