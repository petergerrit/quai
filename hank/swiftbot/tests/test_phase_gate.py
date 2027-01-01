import hashlib
import itertools
import os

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


@pytest.mark.skipif("FFT_SIGMA72_CHAIN" not in os.environ, reason="set FFT_SIGMA72_CHAIN to fft_sigma72_chain.npz, the Fourier transforms built for arXiv:2611.08161 (not in this repository)")
def test_eigenvalues_sit_on_the_right_states():
    """F H_E F^dag is the diagonal matrix the circuit applies, state by state, in the published register layout"""
    path = os.environ["FFT_SIGMA72_CHAIN"]
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == "f8374d16520a7aea8b6f58cd07490deb1b7d3c9da5e1a8929b242205d43dd70a"
    chain = np.load(path)
    for name, key in zip(pg.QUBITS, ("F27", "F54", "F36", "F72")):
        F, H = chain[key], pg.hamiltonian(name)[0]
        assert abs(F @ H @ F.conj().T - np.diag(pg.run(name, pg.encode(pg.labels(name))))).max() < 1e-12


def test_rotation_counts():
    for name in pg.QUBITS:
        assert len(pg.circuit(name)[2]) == pg.fewest_rotations(np.unique(pg.run(name, pg.encode(pg.labels(name)))))


@pytest.mark.parametrize("name,gate", more.GATES)
def test_more_gates(name, gate):
    assert more.check(name, gate)[0] < 1e-12
