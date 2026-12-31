import pathlib

import pytest

from swiftbot.experiments import pure_qutrit as pq

ROOT = pathlib.Path(__file__).parents[2]


@pytest.mark.parametrize("name", pq.NAMES)
@pytest.mark.parametrize("kind", list(pq.STEPS))
def test_files(kind, name):
    """what is read from the committed files is the right operator, and the gate counts are those of the current code"""
    err, C = pq.check(kind, name, pq.read(ROOT / pq.path_of(kind, name), 0.37 if kind == "hopping" else 0.7))
    assert err < 1e-10
    assert C.tally() == pq.STEPS[kind][0](name, 0.7).tally()
    assert set(C.dim.values()) == {3} and not {g[0] for g in C.g} - {"neg", "sum", "f3", "z3", "add", "t3", "u"}


def test_all_products_sigma216():
    bad, n, _ = pq.check_multiply("Sigma(216x3)", pairs=648**2)
    assert (bad, n) == (0, 648**2)
