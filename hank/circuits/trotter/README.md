# Whole Trotter steps on tiny lattices

Written and checked by `python -m swiftbot.experiments.trotter` (run from the folder above `swiftbot`). Do not edit by hand.

- `q8_plaquette.qasm`: Q8, four sites, four links, staggered fermions, qubits.
- `delta27_ring_qubit.qasm`, `delta27_ring_mixed.txt`: Delta(27), two sites joined by two links, loop g0 g1^-1; qubits, and qutrits with qubits.
- `sigma36x3_ring_mixed.txt`: the same lattice for Sigma(36x3).

Hamiltonian, couplings and wire names: docstring of `swiftbot/experiments/trotter.py` and the header of each file. The `.txt` format is that of `circuits/mixed`.
