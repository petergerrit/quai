import pytest

from swiftbot.experiments import orientations as ori

NUMBER = {"p16x5": 36, "p16x10": 36, "p16x20": 36, "p16x60a": 6, "p16x60b": 6, "p16x120a": 6, "p16x120b": 6, "p16x360": 1}
INSIDE = {"p16x5": (0, 0, 0, 0), "p16x10": (0, 0, 0, 0), "p16x20": (0, 0, 0, 0), "p16x60a": (2, 2, 0, 0), "p16x60b": (0, 0, 0, 0), "p16x120a": (2, 2, 0, 0), "p16x120b": (0, 0, 4, 2),
          "p16x360": (1, 1, 0, 0)}                                                # orientations with the corrections of CS, sqrt(SWAP), T(x)1, T(x)T inside


@pytest.mark.parametrize("name", ori.GROUPS)
def test_number_of_orientations(name):
    """from all 720 elements of Sp(4,2)"""
    assert len(ori.cliffords()) == 720 and len(ori.orientations(name)) == NUMBER[name]


@pytest.mark.parametrize("name", ori.GROUPS)
def test_corrections(name):
    has = {gate: ori.corrections(name, gate) for gate in ori.GATES}
    assert tuple(sum(has[gate]) for gate in ori.GATES) == INSIDE[name]
    assert not any(a and b for a, b in zip(has["CS"], has["sqrtSWAP"])) or name == "p16x360"       # never both, apart from 2^4:A6
    assert all(a or not b for a, b in zip(has["Tx1"], has["TxT"]))                                 # T(x)T only where T(x)1


def test_check_of_corrections():
    """the whole Clifford group holds the corrections of the four gates, which are in the third level, and not those of P(pi/4)"""
    assert len(ori.orientations("clifford2")) == 1
    assert all(ori.corrections("clifford2", gate) == [True] for gate in ori.GATES) and ori.corrections("clifford2", "P(pi/4)") == [False]


@pytest.mark.parametrize("gate,number", [("Tx1", 4), ("TxT", 2)])
def test_s5_intransitive(gate, number):
    """the orientations with the corrections inside are the ones where the gate does not make the group universal: the commutant stays 2"""
    has, dim = ori.corrections("p16x120b", gate), ori.commutant("p16x120b", gate)
    assert sum(has) == number and [k == 2 for k in dim] == has and [not u for u in ori.universal("p16x120b", gate)] == has


@pytest.mark.parametrize("name", ["p16x60a", "p16x120a", "p16x360"])
def test_transitive(name):
    """every gate is universal on every orientation, with or without its corrections"""
    assert all(all(ori.universal(name, gate)) for gate in ori.GATES)
