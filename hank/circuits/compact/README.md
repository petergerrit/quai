# Kinetic steps and trace gates with fewer helper wires

The same gates as in `circuits/qasm` (folder `qubit`, OpenQASM 2.0) and `circuits/mixed` (folder `mixed`, format described there), up to a global phase, with helper qubits erased early and recomputed when needed.
Written and checked by `python3 -m swiftbot.experiments.schedule write` (run from the folder above `swiftbot`, needs qiskit). Do not edit by hand.

- The order comes from a computer search (beam search), so it is not proved to be the best one. Rule: the fewest wires with at most 10% more gates (rotation 73, Toffoli 4, entangler 8, all others 1); of equal choices the one with the fewest gates.
  A gate without a file here did not get smaller (Q8, and the qubit kinetic steps of Delta(54) and Sigma(36x3)).
- Folder `pure`: qutrits only, format of `circuits/pure_qutrit`; from `swiftbot/experiments/schedule3.py` (random search, same rule, a synthesised gate counts 73). The files are the record: a new search can end elsewhere.
- Each `.json` holds the resources with erasing by measurement (`swiftbot/experiments/resources.py`): `n` gate counts, `qubits` and `qutrits` in use at the same time including the register, `layers`, `rot` rotation layers,
  `time` depth with a rotation 73 deep. The headers of the files count without measurements.
- Mixed kinetic steps of Sigma(72x3) and Sigma(216x3): the helper qutrits are reduced from 6 and 7 to 1 by `swiftbot/experiments/sign_sums.py`. The files ending in `_fast` keep the helper qubits and the parallel rotations of
  `circuits/mixed` and also use 1 helper qutrit. No file has more entanglers than the circuit it replaces; the search in `sign_sums.py` is complete for its list of moves only.
- Rotations share helper wires, so they run one after another: fewer wires, more depth.
