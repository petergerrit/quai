import pytest

from swiftbot.experiments import hopping


@pytest.mark.parametrize("name", list(hopping.SHAPE)[:-1])
def test_hopping_without_diagonalising(name):
    assert hopping.check(name)[0] < 1e-12


def test_controlled_gates():
    hopping.check_controlled()
