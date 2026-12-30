import pytest

from swiftbot.experiments import hopping, loops, multiply, trace_gate


@pytest.mark.parametrize("name", list(hopping.SHAPE))
def test_all_products(name):
    assert multiply.check(name)[0] == 0


@pytest.mark.parametrize("name", trace_gate.NAMES)
def test_trace(name):
    assert trace_gate.check(name)[0] < 1e-12


@pytest.mark.parametrize("name", ["BT", "Delta(54)", "Sigma(216x3)"])
def test_loops(name):
    for loop in loops.LOOPS.values():
        err, k = loops.check_loop(name, loop)
        assert err < 1e-12 and k == len(loop.split()) - 1


@pytest.mark.parametrize("name", ["BO", "Delta(27)"])
def test_two_link(name):
    assert loops.check_two_link(name) < 1e-10
