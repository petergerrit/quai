# QASM circuits

OpenQASM 2.0, `qelib1.inc` only. Written and checked by `python3 -m swiftbot.experiments.qasm` (run from the folder above `swiftbot`, needs qiskit). Do not edit by hand.

| Folder | Gate | Groups |
|---|---|---|
| `kinetic` | exp(-i tau H_E) on group elements, no Fourier transform needed before or after | all eight |
| `hopping` | exp(-i theta (psi1^dag U(g) psi2 + h.c.)), staggered fermions | all eight |
| `phase` | exp(-i tau H_E) in the irrep basis of the published Fourier transforms | all but Sigma(216x3) |
| `trace` | exp(-i theta Re tr U(g)) | Q8, BT, Delta(54) |

- Each file defines one gate with the angle as parameter and applies it once. Qutrits are qubit pairs (high, low) with 00, 01, 10 = 0, 1, 2; the pattern 11 is not used and the action on it is not specified.
- `q` holds the register (and both fermion sites for `hopping`), `anc` the ancillas, which start and end in 0. Global phases are dropped.
- T gates and rotations are counted in the header. Toffolis are left as `ccx`.
