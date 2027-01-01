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


def test_digit_simulator_agrees():
    """pure_fermions.run on rows of digits against mixed.run on indices, for all gates of the mixed and the qubit circuits"""
    import numpy as np
    from swiftbot.experiments import mixed as mx
    from swiftbot.experiments import pure_fermions as pf
    rng = np.random.default_rng(0)
    C = mx.Mixed.__new__(mx.Mixed); C.at, C.dim, C.g = {}, {}, []
    for w, d in zip("abcuvw", (2, 2, 2, 3, 3, 3)): C.new(w, d)
    bit, trit = (lambda: list(rng.permutation(list("abc")))), (lambda: list(rng.permutation(list("uvw"))))
    for _ in range(30):
        b, t, k = bit(), trit(), int(rng.integers(1, 3))
        C.g += [("h", b[0]), ("x", b[1]), ("cx", b[0], b[2]), ("ccx", *b), ("phase", b[1], 0.3), ("rz", b[2], 0.7), ("f3", t[0], 1), ("sum", t[0], t[1], k), ("neg", t[2]), ("z3", t[1], k),
                ("t3", t[0], 1), ("e23", b[0], t[1], 0, k), ("e32", t[2], k, b[1]), ("f3", t[1], -1)]
    st = mx.strides(C)
    idx = np.arange(216); amp = rng.normal(size=216) + 1j * rng.normal(size=216); amp /= np.linalg.norm(amp)
    i, a = mx.run(C.g, C, idx, amp)
    x, b = pf.run(C, np.stack([idx // st[w] % C.dim[w] for w in C.at], 1), amp)
    j = sum(x[:, C.at[w]].astype(int) * st[w] for w in C.at)
    full = lambda k, v: np.bincount(k, v.real, 216) + 1j * np.bincount(k, v.imag, 216)
    assert abs(full(i, a) - full(j, b)).max() < 1e-12
