import numpy as np
import pytest

from swiftbot.lq.panels import get_panel, haar
from swiftbot.tools.coset_growth import CosetGrowth
from swiftbot.tools.generators import generators
from swiftbot.tools.qco_reduced import delta_by_weight, delta_of_t
from swiftbot.tools.trace_bound import trace_bound

D2 = dict(get_panel("d2_structured"))


def test_clifford_t_growth_is_the_known_count():
    c = CosetGrowth(generators("clifford"), D2["P(pi/4)"])
    for _ in range(7):
        c.extend()
    assert c.counts == [1] + [3 * 2**k for k in range(8)]     # Matsumoto-Amano


def test_a_subgroup_gains_nothing_from_its_larger_first_step():
    c = CosetGrowth(generators("hurwitz"), D2["P(pi/4)"])
    for _ in range(7):
        c.extend()
    assert c.m == 6 and c.counts[-1] == 2 * c.counts[-2]


def test_sampled_growth_matches_the_exact_level():
    c = CosetGrowth(generators("clifford"), D2["P(pi/8)"])
    for _ in range(3):
        c.extend()
    est, err = c.next_growth(1500)
    c.extend()
    assert abs(est - c.counts[-1] / c.counts[-2]) < 4 * err + 0.02


@pytest.mark.parametrize("group,d,t", [("BI", 2, 12), ("S216", 3, 4), ("s60x4", 4, 2)])
def test_trace_bound_holds(group, d, t):
    g = haar(d, 3, 11)
    w, v = delta_by_weight(generators(group), g, t)
    assert all(x >= trace_bound(m, t)[0] - 1e-10 for x, m in zip(delta_of_t(w, v, t), g))


def test_trace_bound_adjoint_formula():
    g = dict(get_panel("d4_main"))["Tx1"]
    b, w = trace_bound(g, 4)
    assert w == (1, 0, 1) and abs(b - (abs(np.trace(g)) ** 2 - 1) / 15) < 1e-12
