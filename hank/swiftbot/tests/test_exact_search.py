import numpy as np
import pytest

from swiftbot.lq.panels import d2_structured, get_panel, haar
from swiftbot.tools.coset_growth import CosetGrowth
from swiftbot.tools.exact_search import ExactSearch
from swiftbot.tools.gate_count import GateSet, min_gate_counts
from swiftbot.tools.generators import generators


def grown(group, g, levels):
    c = CosetGrowth(generators(group), g)
    while len(c.counts) <= levels:
        c.extend()
    return ExactSearch(c)


def test_agrees_with_qubit_search():
    g = dict(d2_structured())["P(pi/4)"]
    U = haar(2, 5, 7)
    _, best = min_gate_counts(GateSet("clifford", g), U, [1e-9], 8)
    s = grown("clifford", g, 5)
    mine = np.minimum.accumulate([[s.best(u, n) for n in range(9)] for u in U], axis=1)
    np.testing.assert_allclose(mine, best, atol=2e-5)


@pytest.mark.parametrize("d,group,panel,gate", [(3, "S216", "d3_main", "HV(1,1,0)"), (4, "clifford2", "d4_main", "CS")])
def test_finds_planted_word_and_parts_cover(d, group, panel, gate):
    g = dict(get_panel(panel))[gate]
    s = grown(group, g, 2)
    rng = np.random.default_rng(0)
    W = np.eye(d)
    for _ in range(3):
        W = W @ s.G[rng.integers(len(s.G))] @ g
    assert s.best(W * np.exp(0.7j), 3) < 2e-3
    U = haar(d, 1, 3)[0]
    assert abs(min(s.best(U, 3, (i, 3)) for i in range(3)) - s.best(U, 3)) < 1e-5


def test_direct_enumeration():
    g = dict(get_panel("d3_main"))["U_S"]
    s = grown("S216", g, 1)
    U = haar(3, 1, 5)[0]
    W = np.einsum("aij,jk,bkl,lm,cmn->abcin", s.G, g, s.G, g, s.G[:1])
    t = np.abs(np.einsum("ji,abcjk,mki->abcm", U.conj(), W, s.G)).max()
    assert abs(s.best(U, 2) - np.sqrt(2 - 2 * t / 3)) < 1e-4
