import numpy as np
import pytest

from swiftbot.experiments import closing_links as cl
from swiftbot.experiments import pure_fermions as pf
from swiftbot.experiments import pure_qutrit as pq
from swiftbot.experiments import resources as rs
from swiftbot.experiments import strings as st
from swiftbot.experiments import trotter as tr


@pytest.mark.parametrize("rows,cols,m", [(2, 2, 1), (3, 4, 3), (7, 3, 3), (16, 4, 3), (2, 3, 12)])
def test_exchange(rows, cols, m):
    """sign of the reordering against a count of all exchanged pairs; the cost stays below the bound used in the totals"""
    err, t3, r, _ = st.check(rows, cols, m)
    assert err < 1e-10 and t3 <= 3 * (m + 1) * rows * cols and r <= rows * cols


@pytest.mark.parametrize("A,L,m", [(2, 4, 3), (1, 4, 12), (2, 6, 2)])
def test_closing_links(A, L, m):
    """when the closing links hop, the line wires hold the parity of the sites in between and nothing else has changed; all helpers end clean; no more T_(3) than the bound used in the totals"""
    r = cl.check(A, L, m)
    assert r["line"] and r["site"] and r["unchanged"] and r["clean"] and max(r["sign"], r["error"]) < 1e-10 and r["together"] <= r["bound"]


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


def test_depth():
    """the same number of layers more each time the rows double; helpers m + 1 per site"""
    a = [st.layers(st.exchange(r, 4, 3)) for r in (8, 16, 32, 64)]
    assert a[1] - a[0] == a[2] - a[1] == a[3] - a[2] <= 6
    assert st.schedule(3, 10) == (4, 84) and st.schedule(12, 10) == (13, 96)
    for size in ((4, 3, 3), (100, 10, 3)):
        C = st.exchange(*size)
        assert len(C.at) - len(C.data) <= 4 * size[0] * size[1]


@pytest.mark.parametrize("size", st.FILES)
def test_files(size):
    """files on disk: exact, and equal to the current build"""
    C = pq.read(st.path_of(*size), 0)
    assert st.check(*size, C=C)[0] < 1e-10 and C.g == st.exchange(*size).g


def test_parities_of_a_site_erased_early():
    """same sign; 3 (m - 2) T_(3) more per site"""
    n = {}
    for early in (False, True):
        C = st.exchange(2, 3, 12, early)
        x = np.zeros((200, len(C.at)), np.int8); x[:, :len(C.data)] = np.random.default_rng(0).integers(0, 2, (200, len(C.data)))
        x = np.unique(x, axis=0)
        y, amp = pf.run(C, x, np.ones(len(x), complex), 10**7)
        p = x[:, :len(C.data)].reshape(len(x), 2, 3, 12).sum(3) % 2
        want = np.prod([(-1.0)**(p[:, 0, c] * p[:, 1, d]) for c in range(3) for d in range(c)], axis=0)
        a, b = np.lexsort(x.T), np.lexsort(y.T)
        assert (x[a] == y[b]).all() and abs(amp[b] - want[a]).max() < 1e-12
        n[early] = rs.classify(C, lambda see: pf.run(C, x, rs.random(len(x)), 10**7, see), set(C.data))["n"]["T3"] / 6
    assert n[True] - n[False] == 30
