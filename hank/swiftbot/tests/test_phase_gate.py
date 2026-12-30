import itertools

import numpy as np
import pytest

from swiftbot.experiments import phase_gate as pg


@pytest.mark.parametrize("name,values", [("Sigma(36x3)", {0: 1, 12: 18, 18: 70, 24: 18, 36: 1}), ("Sigma(72x3)", {0: 1, 36: 18, 54: 140, 60: 54, 72: 3})])
def test_phase_gate(name, values):
    bits = pg.encode(pg.labels(name))
    lam = pg.run(name, bits)
    assert dict(zip(*np.unique(lam, return_counts=True))) == values
    assert abs(np.sort(lam) - np.linalg.eigvalsh(pg.hamiltonian(name)[0])).max() < 1e-10
    pg.run(name, np.array(list(itertools.product((0, 1), repeat=bits.shape[1]))))


def test_rotation_counts():
    assert pg.three_rotations_enough([0, 12, 18, 24, 36]) and not pg.three_rotations_enough([0, 36, 54, 60, 72])
