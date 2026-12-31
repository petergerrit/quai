import pathlib

import numpy as np
import pytest

from swiftbot.experiments import pure_qutrit as pq
from swiftbot.experiments import pure_fermions as wq

ROOT = pathlib.Path(__file__).parents[2]


@pytest.mark.parametrize("name", pq.NAMES)
@pytest.mark.parametrize("k", range(4))
def test_files(name, k):
    """what is read from the committed files is the right operator, with all signs between the modes, and the counts are those of the current code"""
    C = pq.read(ROOT / wq.path_of(name, k), 0.37)
    for p, seed in ((1, 5), (2, 6), (2, 7), (3, 8), (3, 9), (22 if k else 5, 10)):
        assert wq.check(name, 0.37, k, p, seed, C)[0] < 1e-10
    assert C.tally() == wq.step(name, 0.7, k).tally()
    assert set(C.dim.values()) == {3}


@pytest.mark.parametrize("k", (1, 2, 3))
def test_links_of_one_direction_commute(k):
    M = np.block([[-np.eye(2), 1j * wq.SIGMA[k]], [1j * wq.SIGMA[k], np.eye(2)]])
    rng, h = np.random.default_rng(k), []
    for i in (0, 1):
        U = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]
        e = np.zeros((3, 3)); e[i, i + 1] = 1
        q = np.kron(e, np.kron(M, U)); h.append(q + q.conj().T)
    assert abs(h[0] @ h[1] - h[1] @ h[0]).max() < 1e-12
