# Pure qutrit circuits

Every wire is a qutrit. Written and checked by `python -m swiftbot.experiments.pure_qutrit` (run from the folder above `swiftbot`). Do not edit by hand.

Group element: `omega^p C^q E^r Z^s V_j^f D0^[y]`, `Z = V^2`, `V_j = D0^j V D0^-j`, `[y]` = 0, 1, -1; s and f are 0 or 1, and j = 0 when f = 0. Matrices: `matrices()` in `swiftbot/experiments/hopping.py`.
This layout differs from the QASM files and from `circuits/mixed`.

Site in `hopping`: (k, c) with k = particle number mod 3; c = colour of the particle (k = 1), missing colour (k = 2, state psi^dag_(c+1) psi^dag_(c+2) |0>), or 0 for empty and 1 for full (k = 0).
The wire `chi` must hold (|1> - |2>)/sqrt 2 and is returned unchanged, so one copy serves the whole run.

Lines: `# comment`; `parameter name`; `wire name 3 data|ancilla|borrowed` (ancillas start and end in 0); then one gate per line, first gate first. Arithmetic mod 3, `omega` = exp(2 pi i/3), `zeta` = exp(2 pi i/9).

| Gate | Action | Cost |
|---|---|---|
| `neg a`, `add a k`, `sum a b k` | x -> -x; a -> a + k; b -> b + k a | free (Clifford) |
| `f3 a s`, `z3 a k` | \|x> -> sum_y omega^(s x y) \|y> / sqrt 3; omega^(k x) | free (Clifford) |
| `t3 a s` | zeta^(s [x]), [x] = 0, 1, -1 | one T_(3) |
| `diag a A B` | diag(1, e^(-i t A), e^(-i t B)), t the parameter | synthesised |
| `rot12 a` | exp(-i t X) on levels 1 and 2 | synthesised |
| `u a ...` | fixed 3x3 matrix, row by row, real and imaginary parts | synthesised |
