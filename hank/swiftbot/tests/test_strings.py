import numpy as np
import pytest

from swiftbot.experiments import resources as rs
from swiftbot.experiments import strings as st
from swiftbot.experiments import trotter as tr


@pytest.mark.parametrize("rows,cols,m", [(2, 2, 1), (3, 4, 3), (2, 3, 12)])
def test_exchange(rows, cols, m):
    """sign of the reordering against a count of all exchanged pairs; the cost stays below the bound used in the totals"""
    err, t3, r, _ = st.check(rows, cols, m)
    assert err < 1e-10 and t3 <= 3 * (m + 1) * rows * cols and r <= rows * cols


def test_totals_contain_strings():
    a, b = rs.per_link("pure", "Delta(27)", "S"), rs.per_link("pure", "Delta(27)", None)
    hop = rs.pure("hopping", "Delta(27)")["n"]
    assert np.isclose(a["T3"] - b["T3"] - hop["T3"], 15) and np.isclose(a["R"] - b["R"] - hop["R"], 1.6)


@pytest.mark.parametrize("what", ["qubit", "mixed", "pure"])
def test_wilson_link(what):
    """one particle: one Wilson circle step on every architecture, spin rotations shared by both links"""
    tr.CASES["test " + what] = what, "Delta(27)", "circle", {"dirs": (2, 2), "n": 1}
    keep = tr.write
    try:
        tr.write = lambda case, C, phase: None                                    # no file
        read, tr.read = tr.read, lambda path, C: C.g
        err, cov, r, add, *_ = tr.check("test " + what)
    finally: tr.write, tr.read = keep, read; del tr.CASES["test " + what]
    assert max(err, cov) < 1e-12 and r["compare"] == add


def test_missing_string_is_seen():
    """without the parity of the site in between the triangle fails"""
    S = tr.Step("pure", "Delta(27)", "triangle")
    C = tr.pure_hops(S, [2], 0.3)
    bare = [g for g in C.g if g[0] == "r"]
    assert len(bare) == rs.pure("hopping", "Delta(27)")["old"]["R"] + 6
