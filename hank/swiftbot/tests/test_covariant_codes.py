from functools import reduce
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from swiftbot.lq.panels import haar
from swiftbot.tools.covariant_codes import CovariantCodes, finite_multiplicity, su_multiplicity, traces
from swiftbot.tools.generators import generators

CODES = Path(__file__).resolve().parents[2] / "sweep_runs/codes"


def test_multiplicities():
    # SU(2): lam^3 has two spin-1/2; SU(3): lam in lam^4 is the shape (2,1,1), dimension 3
    assert su_multiplicity(2, 3, 0) == 2 and su_multiplicity(3, 4, 0) == 3
    # Sp(4,3) adds nothing beyond SU(4) unless both kinds of site are used
    tr = traces("sp43")
    assert [finite_multiplicity(tr, 4, *x) - su_multiplicity(4, *x) for x in ((0, 7), (9, 0), (4, 3))] == [0, 0, 1]


def test_lifts():
    """Centres and the site mixes they allow."""
    for g, order in (("S168", 168), ("S1080", 1080), ("s7f", 5040), ("sp43", 51840), ("S648", 648)):
        assert len(traces(g)) == order, g
    tr = traces("S168")
    # no trivial centre condition: three conjugate sites carry a 3, which SU(3) forbids
    assert finite_multiplicity(tr, 3, 2, 0) == 0 and finite_multiplicity(tr, 3, 0, 3) == 1
    assert finite_multiplicity(tr, 3, 2, 1) == su_multiplicity(3, 2, 1) == 2
    tr = traces("sp43")
    assert all(finite_multiplicity(tr, 4, a, n - a) <= su_multiplicity(4, a, n - a) for n in range(1, 7) for a in range(n + 1))


def test_known_qutrit_code():
    C = CovariantCodes("S1080", 0, 5)             # ((5,3,2))_3, arXiv:2402.01638
    c, res, _ = C.solve(C.conditions(2))
    assert res < 1e-12 and C.check(c)[1] < 1e-11
    assert C.solve(C.conditions(3), starts=5)[1] > 1e-3


@pytest.mark.parametrize("path", sorted(CODES.glob("*.npz")), ids=lambda p: p.stem)
def test_saved_code(path):
    """Detection and transversality from the stored states alone."""
    z = np.load(path)
    L, a, n = z["logical"], int(z["a"]), int(z["a"] + z["b"])
    d = len(L)
    T = L.reshape((d,) + (d,) * n)

    def act(ops):
        X = T
        for k, M in ops.items():
            X = np.moveaxis(np.tensordot(M, X, axes=(1, k + 1)), 0, k + 1)
        return X.reshape(d, -1)

    np.testing.assert_allclose(L.conj() @ L.T, np.eye(d), atol=1e-10)
    r = np.random.default_rng(0)
    err = lambda: r.normal(size=(d, d)) + 1j * r.normal(size=(d, d))
    for w in range(1, int(z["distance"])):
        for s in combinations(range(n), w):
            M = L.conj() @ act({k: err() for k in s}).T
            np.testing.assert_allclose(M, M[0, 0] * np.eye(d), atol=1e-9)
    for g in generators(str(z["group"])):
        g = g / np.linalg.det(g) ** (1 / d)
        M = L.conj() @ act({k: g if k < a else g.conj() for k in range(n)}).T
        ph = np.trace(M @ g.conj().T) / d
        assert abs(abs(ph) - 1) < 1e-9
        np.testing.assert_allclose(M, ph * g, atol=1e-9)


def test_exact_sp43_code():
    import itertools
    from swiftbot.experiments import sp43_closed_form as S
    assert all(r == 0 for r in S.exact_check())
    parts = S.pieces()
    V = S.encoder(S.coefficients(-2.0), parts)
    assert S.violation(V, itertools.combinations(range(9), 2)) < 1e-12
    assert S.covariance_error(V, parts[-1][777]) < 1e-12


def test_exact_sp43_proof():
    from swiftbot.experiments import sp43_exact_proof as E
    M = E.integer_blocks()
    assert E.check_covariance(M)
    assert E.vanish(E.forms(M)) == (9, 0)
