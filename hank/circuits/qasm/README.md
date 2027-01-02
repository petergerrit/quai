# QASM circuits

OpenQASM 2.0, `qelib1.inc` only. Written and checked by `python3 -m swiftbot.experiments.qasm` (run from the folder above `swiftbot`, needs qiskit). Do not edit by hand.

| Folder | Gate | Groups |
|---|---|---|
| `kinetic` | exp(-i tau H_E) on group elements, no Fourier transform needed before or after | all eight |
| `hopping` | exp(-i theta (psi1^dag U(g) psi2 + h.c.)), staggered fermions | all eight |
| `phase` | exp(-i tau H_E) in the irrep basis of the published Fourier transforms | all but Sigma(216x3); for BO the two 3's are ordered as in the text of arXiv:2408.00075, see the header of the file |
| `trace` | exp(-i theta Re tr U(g)) | all eight |
| `multiply` | \|g>\|h> -> \|g>\|g h>; reversed it multiplies by g^-1, so no inversion gate is needed | all eight |

- Digits: generators in `matrices()` of `swiftbot/experiments/hopping.py`. For Sigma(72x3) and Sigma(216x3) they differ from arXiv:2611.08161 in u and y; `phase` keeps the published layout.
- Each file defines one gate with the angle (if any) as parameter and applies it once. Qutrits are qubit pairs (high, low) with 00, 01, 10 = 0, 1, 2; the pattern 11 is not used and the action on it is not specified.
- `q` holds the register (and both fermion sites for `hopping`), `anc` the ancillas, which start and end in 0. Global phases are dropped.
- T gates and rotations are counted in the header. Toffolis are left as `ccx`.
