# Qutrit-qubit circuits

Plain gate lists, because OpenQASM has no qutrits. Written and checked by `python -m swiftbot.experiments.mixed` (run from the folder above `swiftbot`). Do not edit by hand.

Folders `multiply`, `kinetic`, `trace`, `hopping`; groups Delta(27), Delta(54), Sigma(36x3), Sigma(72x3), Sigma(216x3). A group element is
`omega^p C^q E^r V^(2s+t) X0^u D0^[y]`, with `[y]` = 0, 1, -1 for y = 0, 1, 2. The matrices are in `matrices()` of `swiftbot/experiments/hopping.py`. The y digit differs from the QASM files.

Lines: `# comment`; `parameter name`; `wire name dimension data|ancilla` (ancillas start and end in 0); then one gate per line, first gate first.
`omega` = exp(2 pi i/3), `zeta` = exp(2 pi i/9), arithmetic mod 3.

| Gate | Action | Counted as |
|---|---|---|
| `x a`, `h a`, `cx a b`, `ccx a b c` | qubit gates | `ccx`: 7 T in the file headers; 4 T or free with measurements, see `swiftbot/experiments/resources.py` |
| `phase a f s`, `rz a f s` | diag(1, e^(i A)), diag(e^(-iA/2), e^(iA/2)), A = f + s * parameter | T, or a rotation |
| `neg a` | x -> -x | free (Clifford) |
| `sum a b k` | b -> b + k a | free (Clifford) |
| `f3 a s` | \|x> -> sum_y omega^(s x y) \|y> / sqrt 3 | free (Clifford) |
| `z3 a k` | omega^(k x) | free (Clifford) |
| `t3 a s` | zeta^(s [x]), [x] = 0, 1, -1 | one T_(3) |
| `e23 c a i j` | if qubit c = 1, exchange levels i and j of qutrit a | one mixed entangler |
| `e32 a v c` | if qutrit a = v, flip qubit c | one mixed entangler in the file headers; its T_(3) and R are counted in `resources.py` |
