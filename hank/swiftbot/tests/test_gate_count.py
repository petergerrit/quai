import numpy as np
import pytest

from swiftbot.lq.panels import haar, phase_gate
from swiftbot.tools.gate_count import GateSet, _mul, min_gate_counts, quat
from swiftbot.tools.generators import generators, projective_closure

T = phase_gate(2, np.pi / 4)
P9 = phase_gate(2, 2 * np.pi / 9)


def test_quaternion_product_and_distance():
    A, B = haar(2, 2, 5)
    q = _mul(quat(A), quat(B))
    assert min(np.abs(q - s * quat(A @ B)).max() for s in (1, -1)) < 1e-12
    chord = min(np.linalg.norm(quat(A) - s * quat(B)) for s in (1, -1))
    assert abs(chord - np.sqrt(2 - abs(np.trace(A.conj().T @ B)))) < 1e-12


def test_clifford_t_level_sizes():
    """Matsumoto-Amano: 3*2^(n-1) cosets at T-count n."""
    gs = GateSet("clifford", T)
    assert [len(gs.level(n)) for n in range(9)] == [1] + [3 * 2 ** (n - 1) for n in range(1, 9)]


def test_ninth_root_level_sizes_are_free():
    """Alternating axes, eight non-trivial powers: 24 * 16^(n-1) cosets."""
    gs = GateSet("clifford", P9, powers=True)
    assert [len(gs.level(n)) for n in range(4)] == [1, 24, 384, 6144]


@pytest.mark.parametrize("g,powers", [(T, False), (P9, False), (P9, True), (haar(2, 1, 3)[0], False)])
def test_agrees_with_plain_enumeration(g, powers):
    gs, U, eps, N = GateSet("clifford", g, powers), haar(2, 6, 11), (0.4, 0.2, 0.12), 4
    if len(gs.S) > 6:
        N = 3
    _, best = min_gate_counts(gs, U, (1e-9,), N)
    C = np.array([quat(c) for c in projective_closure(generators("clifford"))])
    words, cur = np.array([[1.0, 0, 0, 0]]), np.full(len(U), 2.0)
    for n in range(N + 1):
        W = np.concatenate([_mul(words, c) for c in C])
        d = np.sqrt(np.maximum(0, 2 - 2 * np.abs(np.array([quat(u) for u in U]) @ W.T))).min(1)
        cur = np.minimum(cur, d)
        assert np.allclose(best[:, n], cur, atol=1e-7)
        words = np.concatenate([_mul(s, words) for s in gs.S])


def test_exact_words_are_recovered():
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    W = T @ H @ T @ H @ T @ H @ T
    n, _ = min_gate_counts(GateSet("clifford", T), [W, np.eye(2)], (1e-8,), 6)
    assert n[:, 0].tolist() == [4, 0]
    n, _ = min_gate_counts(GateSet("clifford", P9), [phase_gate(2, 8 * np.pi / 9)], (1e-8,), 6)
    assert n[0, 0] == 4


def test_uneven_split_gives_the_same_answer():
    U = haar(2, 5, 2)
    a, _ = min_gate_counts(GateSet("clifford", T), U, (0.1, 0.03), 14)
    b, _ = min_gate_counts(GateSet("clifford", T), U, (0.1, 0.03), 14, max_tree=50)
    assert (a == b).all() and (a >= 0).all()
