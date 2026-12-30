import pytest

from swiftbot.experiments import hopping, hopping_circuit


@pytest.mark.parametrize("name", list(hopping.SHAPE))
def test_complete_circuit(name):
    err, C = hopping_circuit.check(name)
    t, tof, rot = C.counts()
    assert err < 1e-10
    assert (t + 7 * tof + 9.2 * rot, 1.15 * rot) == pytest.approx(hopping.cost(name))
