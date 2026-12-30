import pathlib

import pytest

from swiftbot.experiments import mixed

FOLDER = pathlib.Path(__file__).parents[2] / "circuits" / "mixed"


@pytest.mark.parametrize("name", mixed.NAMES)
@pytest.mark.parametrize("kind", list(mixed.STEPS))
def test_files(kind, name):
    """the committed files are current, and what is read from them is the right operator"""
    path = FOLDER / kind / f"{kind}_{name.lower().replace('(', '').replace(')', '')}.txt"
    assert path.read_text() == mixed.text(kind, name)
    assert mixed.check(kind, name, mixed.read(path, 0.37 if kind == "hopping" else 0.7))[0] < 1e-12


def test_all_products_sigma216():
    bad, n, _ = mixed.check_multiply("Sigma(216x3)", pairs=648**2)
    assert (bad, n) == (0, 648**2)
