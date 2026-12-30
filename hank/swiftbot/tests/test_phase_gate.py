import itertools

import numpy as np
import pytest

from swiftbot.experiments import phase_gate as pg
from swiftbot.experiments import phase_gate_more as more


@pytest.mark.parametrize("name,values", [("Delta(27)", {0: 1, 24: 18, 27: 8}), ("Delta(54)", {0: 1, 15: 18, 18: 16, 21: 18, 36: 1}),
                                         ("Sigma(36x3)", {0: 1, 12: 18, 18: 70, 24: 18, 36: 1}), ("Sigma(72x3)", {0: 1, 36: 18, 54: 140, 60: 54, 72: 3})])
def test_phase_gate(name, values):
    bits = pg.encode(pg.labels(name))
    lam = pg.run(name, bits)
    assert dict(zip(*np.unique(lam, return_counts=True))) == values
    assert abs(np.sort(lam) - np.linalg.eigvalsh(pg.hamiltonian(name)[0])).max() < 1e-10
    pg.run(name, np.array(list(itertools.product((0, 1), repeat=bits.shape[1]))))


def test_rotation_counts():
    for name in pg.QUBITS:
        assert len(pg.circuit(name)[2]) == pg.fewest_rotations(np.unique(pg.run(name, pg.encode(pg.labels(name)))))


@pytest.mark.parametrize("name,gate", more.GATES)
def test_more_gates(name, gate):
    assert more.check(name, gate)[0] < 1e-12
