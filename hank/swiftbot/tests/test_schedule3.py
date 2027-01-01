import itertools
import random

import numpy as np
import pytest

from swiftbot.experiments import pure_qutrit as pq
from swiftbot.experiments import resources as rs
from swiftbot.experiments import schedule as sc
from swiftbot.experiments import schedule3 as s3


@pytest.mark.parametrize("kind,name,cap", [("trace", "Delta(27)", 3), ("kinetic", "Delta(27)", 3), ("kinetic", "Delta(54)", 5), ("trace", "Sigma(72x3)", 6), ("kinetic", "Sigma(36x3)", 8)])
def test_new_schedule_is_exact(kind, name, cap):
    """another angle than the one of the files, and the limit on the helper wires holds"""
    P = s3.program(kind, name)
    C = P.emit(P.plan(cap, 4)[1], 0.31)
    err, r = s3.verify(kind, name, C, 0.31)
    assert err < 1e-12 and r["qutrits"] <= len(pq.KEYS[name]) + cap


@pytest.mark.parametrize("name", pq.NAMES)
def test_whole_program_large_limit(name):
    """without a limit nothing is stuck, for the largest groups too"""
    for kind in ("kinetic", "trace"):
        P = s3.program(kind, name)
        cost, moves = next(r for k in range(200) if (r := P.attempt(40, random.Random(k), 1, 3, 1, 1)))
        assert s3.verify(kind, name, P.emit(moves, 0.31), 0.31)[0] < 1e-12


def test_verify_sees_errors():
    P = s3.program("trace", "Delta(27)")
    C = P.emit(P.plan(5, 1)[1], 0.7)
    C.g.append(("z3", "p", 1))
    assert s3.verify("trace", "Delta(27)", C)[0] > 0.1


def test_solve():
    rng = np.random.default_rng(0)
    for _ in range(50):
        A = rng.integers(0, 3, (20, 5)); x = rng.integers(0, 3, 5)
        y = s3.solve(A, A @ x % 3)
        assert (A @ y % 3 == A @ x % 3).all()
    assert s3.solve(np.array([[1], [1]]), np.array([0, 1])) is None


def test_erasing_a_sum_is_one_measurement():
    """k = a^2 + b c, read once, emptied in two steps: 7 T_(3), and 10 if something reads k in between (the first step is then paid)"""
    def circuit(read):
        C = pq.Pure.__new__(pq.Pure); C.at, C.dim, C.g, C.free = {}, {}, [], []
        for w in "abcdk": C.new(w)
        C.data = C.keep = list("abcd")
        C.sq("a", "k"); C.mul("b", "c", "k"); C.sum("k", "d"); C.sq("a", "k", 2)
        if read: C.sum("k", "d")
        C.mul("b", "c", "k", 2)
        return C
    for read, t3 in ((False, 7), (True, 10)):
        C = circuit(read); st = pq.mx.strides(C)
        i = np.array([sum(v * st[w] for w, v in zip("abcd", x)) for x in itertools.product(range(3), repeat=4)])
        assert rs.classify(C, lambda see: pq.run(C.g, C, i, rs.random(81), see), set("abcd"))["n"]["T3"] == t3


@pytest.mark.parametrize("kind,name", list(sc.CHOSEN.get("pure", {})))
def test_load(kind, name):
    assert s3.verify(kind, name, sc.load("pure", kind, name, 0.31), 0.31)[0] < 1e-12
