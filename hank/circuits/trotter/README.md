# Whole Trotter steps on tiny lattices

Written and checked by `python -m swiftbot.experiments.trotter` (run from the folder above `swiftbot`). Do not edit by hand.

- `q8_plaquette.qasm`: Q8, four sites, four links, staggered fermions, qubits.
- `*_ring_qubit.qasm`, `*_ring_mixed.txt`: Delta(27), Delta(54), Sigma(36x3), Sigma(72x3), two sites joined by two links, loop g0 g1^-1; qubits, and qutrits with qubits.
- `*_compact`: Delta(27) and Sigma(216x3) on the same lattice, with the kinetic step and trace gate of `circuits/compact` (fewer helper wires).

Hamiltonian, couplings and wire names: docstring of `swiftbot/experiments/trotter.py` and the header of each file. The `.txt` format is that of `circuits/mixed`.
