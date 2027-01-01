import itertools

import numpy as np
import pytest

from swiftbot.experiments import mixed as mx
from swiftbot.experiments import resources as rs
from swiftbot.experiments import trotter as tr

W = np.exp(2j * np.pi / 3)


@pytest.mark.parametrize("v", range(3))
def test_e32_gadget(v):
    """e32 from one controlled exchange, a clean square and two measurements: right for every outcome"""
    rng = np.random.default_rng(v)
    psi = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)); psi /= np.linalg.norm(psi)   # trit a, bit c
    want = psi.copy(); want[v] = psi[v, ::-1]
    e = (1 - (np.arange(3) - v)**2) % 3
    st = np.zeros((3, 2, 3, 2), complex)                                          # a, c, e, helper bit p in |+>
    for a, c, p in itertools.product(range(3), (0, 1), (0, 1)): st[a, c, 1 - e[a] if p else e[a], p] += psi[a, c] / 2**0.5
    assert abs(st[:, :, 2]).max() == 0
    for m, h in itertools.product((0, 1), (0, 1)):
        x = st[:, :, m, ::-1] if m else st[:, :, m]                               # now p = [a = v]
        x = np.stack([x[:, :, 0], x[:, ::-1, 1]], -1)                             # CNOT
        x = (x[:, :, 0] + (-1)**h * x[:, :, 1]) / 2**0.5                          # p measured in the X basis
        if h: x[v] *= -1                                                          # R, up to a shift
        assert np.isclose(np.linalg.norm(x)**2, 0.25) and np.isclose(abs(np.vdot(want, x)), 0.5)


def test_blocks():
    C = mx.Mixed.__new__(mx.Mixed); C.at, C.dim, C.g = {}, {}, []
    for w in "abk": C.new(w, 3)
    C.mul("a", "b", "k"); C.f("k"); C.t3("k", 1); C.f("k", -1)                    # the second is no shift of k
    assert rs.blocks(C.g) == {len(C.g) - 4: (0, "k")}


def test_counts():
    r = rs.qubit("multiply", "Sigma(216x3)")
    assert (r["n"]["AND"], r["old"]["AND"]) == (62, 69)
    n = rs.mixed("hopping", "Sigma(216x3)")["n"]
    assert (n["AND"], n["rot"], n["T3"], n["E"], n["R"]) == (4, 6, 66, 62, 5)
    r = rs.pure("kinetic", "Sigma(216x3)")
    assert (r["n"]["T3"], r["old"]["T3"]) == (218, 364)


@pytest.mark.parametrize("name", mx.NAMES)
def test_old_counts_agree(name):
    """with everything paid twice the totals are those of lgt_cost.py"""
    from swiftbot.experiments import lgt_cost as lc
    for matter in (None, "S", "W1", "I"):
        old = lc.total(*(lc.improved(name) if matter == "I" else lc.per_link(name, matter, True)))
        assert np.isclose(rs.total("qubit", name, matter, 7, which="old"), old)
        assert np.isclose(rs.total("mixed", name, matter, 7, which="old"), lc.total_mixed(name, matter))
        assert np.isclose(rs.total("pure", name, matter, which="old"), lc.total_pure(name, matter, "U_S"))


@pytest.mark.parametrize("case", ["Delta(27) ring qubit", "Delta(27) ring mixed", "Delta(27) ring qubit compact", "Delta(27) ring mixed compact", "Delta(54) ring mixed", "Delta(27) ring pure", "Delta(27) ring pure compact"])
def test_whole_step(case):
    err, cov, r, add, ex, psi, _ = tr.check(case)
    assert max(err, cov) < 1e-12 and r["compare"] == add
    e = tr.convergence(ex, psi)
    assert all(1.9 < a / b < 2.1 for a, b in zip(e, e[1:]))


@pytest.mark.parametrize("name,k", [("Delta(27)", 1), ("Sigma(216x3)", 3)])
def test_wilson_hop_is_core_and_four_spin_rotations(name, k):
    a, b, c = (rs.pure(f"{x}{k}", name) for x in ("wilson", "core", "spin"))
    for kind in ("n", "old"): assert all(a[kind][x] == b[kind][x] + 4 * c[kind][x] for x in rs.KEYS)


def test_wilson_lattice():
    """state: 12 modes per site; 4 N T per spin rotation on mode qubits"""
    assert all(rs.spin(k, N)["n"]["T"] == 4 * N and rs.spin(k, N)["qubits"] == 4 * N for k in (1, 2, 3) for N in (2, 3))
    s, w = (rs.lattice("qubit", "Delta(27)", matter=m) for m in ("S", "W1"))
    assert w[0][0] - s[0][0] == 9000 and w[3][1] - s[3][1] == 6 * rs.qubit("hopping", "Delta(27)")["rot"]
