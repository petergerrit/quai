# Whole Trotter steps on tiny lattices

Written and checked by `python -m swiftbot.experiments.trotter` (run from the folder above `swiftbot`). Do not edit by hand.

- `q8_*`, `bt_*`, `bo_*`: the SU(2) groups on qubits; ring, Wilson ring, and a triangle for BT.
- `q8_plaquette.qasm`: Q8, four sites, four links, staggered fermions, qubits.
- `*_ring_qubit.qasm`, `*_ring_mixed.txt`: Delta(27), Delta(54), Sigma(36x3), Sigma(72x3), two sites joined by two links, loop g0 g1^-1; qubits, and qutrits with qubits.
- `*_ring_pure.txt`: the same on qutrits only, all five groups. Format of `circuits/pure_qutrit`, all angles as numbers in `u` lines.
- `*_compact`: with the kinetic step and trace gate of `circuits/compact` (fewer helper wires).
- `*_ring_pure_compact.txt`: with the kinetic step and trace gate of `circuits/compact/pure`.
- `*_triangle_*`: Delta(27), three sites, links 0->1, 1->2, 0->2; the last one has a Jordan-Wigner string through site 1.
- `*_wilson_ring_*`: Wilson fermions, r = 1, two links 0->1 in directions 1 and 2. `*_wilson_circle_k_*`: links 0->1 and 1->0 in direction k, sharing the spin rotations.

Hamiltonian, couplings and wire names: docstring of `swiftbot/experiments/trotter.py` and the header of each file. The `.txt` format is that of `circuits/mixed`.
