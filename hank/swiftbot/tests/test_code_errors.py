import functools
import itertools
import json

import numpy as np
import pytest

from swiftbot.experiments import code_errors as ce

X, Z = np.roll(np.eye(3), 1, 0), np.diag(np.exp(2j * np.pi / 3) ** np.arange(3))
dagger = lambda K: K.conj().transpose(0, 2, 1)


def brute(L, p):
    """1 - entanglement fidelity from the Kraus operators: 9 for each qutrit, 729 for three, and P E^dag sigma^(-1/2) / sqrt(3) for the Petz map"""
    one = [np.sqrt(p / 9 + (1 - p) * (a == b == 0)) * np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b) for a in range(3) for b in range(3)]
    E = np.array([functools.reduce(np.kron, k) for k in itertools.product(one, repeat=3)])
    P = L.T @ L.conj()                                                            # projector on the code
    ev, U = np.linalg.eigh((E @ P @ dagger(E)).sum(0) / 3)                        # sigma: the maximally mixed code state after the noise
    R = P @ dagger(E) @ (U / np.sqrt(ev)) @ U.conj().T / np.sqrt(3)
    for K in (E, R): assert np.abs((dagger(K) @ K).sum(0) - np.eye(27)).max() < 1e-9                       # noise and recovery preserve the trace
    t = (P @ R).reshape(729, 729) @ E.transpose(0, 2, 1).reshape(729, 729).T / 3  # tr(rho R_k E_l), rho = P / 3
    return 1 - (np.abs(t)**2).sum()


def code(name):
    if name == "random":
        rng = np.random.default_rng(1)
        return np.linalg.qr(rng.normal(size=(27, 3)) + 1j * rng.normal(size=(27, 3)))[0].T
    o, i = np.zeros(3, int), np.ones(3, int)
    L = ce.pauli_code([(i, o), (o, i)], 3)                                        # [[3,1,2]]_3: XXX and ZZZ
    assert all(np.abs(L @ functools.reduce(np.kron, [M] * 3).T - L).max() < 1e-12 for M in (X, Z))
    return L


@pytest.mark.parametrize("name", ["XXX ZZZ", "random"])
@pytest.mark.parametrize("p", [1e-3, 1e-2, 0.1])
def test_infidelity_from_kraus_operators(name, p):
    L = code(name)
    e, lost = ce.infidelity(L, p)
    assert abs(e - brute(L, p)) < 1e-12 and lost == 0 and p < e < 3 * p             # distance below 3: first order in p


@pytest.mark.parametrize("p", [1e-3, 0.1])
def test_bare_qutrit(p):
    """no code: the Petz map is the noise once more"""
    assert abs(ce.infidelity(np.eye(3, dtype=complex), p)[0] - (2 * p - p * p) * 8 / 9) < 1e-14


def test_stored_files():
    """five.json is computed again. seven.json takes 28 s and 0.9 GB for each p, so it is only read: it holds the two values quoted in the notes"""
    stored = lambda name: {r["p"]: r["infidelity"] for r in json.loads((ce.RUNS / f"code_errors/{name}.json").read_text())}
    five, seven = stored("five"), stored("seven")
    assert all(abs(ce.infidelity(ce.five(), p)[0] - five[p]) < 1e-12 for p in (1e-3, 1e-2))
    assert abs(seven[1e-3] - 9.4753e-6) < 1e-10 and abs(seven[1e-2] - 9.4151e-4) < 1e-8
