import numpy as np
import pytest

from swiftbot.experiments import ueb

SIZE = {"s60": 4, "s60x4": 4, "s120x41": 8, "s120x42": 5, "s168x4": 8, "s360x4": 8, "s720x4": 16, "s7f": 16, "sp43": 16, "S60": 4, "S168": 4, "S1080": 9}


def cliques(T):
    """{size: number of cliques} of the traceless elements T, every clique visited, no bound"""
    A, count = np.abs(np.einsum("aij,bij->ab", T.conj(), T)) < 1e-8, {}

    def grow(cand, size):
        count[size] = count.get(size, 0) + 1
        for i, v in enumerate(cand): grow([w for w in cand[i + 1:] if A[v, w]], size + 1)

    grow(list(range(len(T))), 0)
    return count


@pytest.mark.parametrize("name", ueb.GROUPS)
def test_largest_set(name):
    """no time limit, so below d^2 the search was exhaustive; the set itself is checked from its matrices"""
    S, done, _ = ueb.largest(name)
    d = S.shape[1]
    assert done and len(S) == SIZE[name] and np.abs(np.einsum("aij,bij->ab", S.conj(), S) - d * np.eye(len(S))).max() < 1e-12


@pytest.mark.parametrize("name,sets", [("s60x4", 5), ("s168x4", 21)])
def test_no_larger_set(name, sets):
    """Sigma(60x4) at most 4 and Sigma(168x4) at most 8, by a second count that visits every set with 1 in it"""
    count = cliques(ueb.graph(name)[0])
    assert max(count) == SIZE[name] - 1 and count[SIZE[name] - 1] == sets


def test_time_limit_is_reported():
    members, done = ueb.clique(ueb.graph("s360x4")[1], 15, seconds=1e-9)
    assert not done and len(members) < 7
