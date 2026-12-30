"""Reduced QCO kernel, generator catalogue, batch runner, and the regression
tests for the truncation bug and the mod-phase counting convention."""
import json

import numpy as np
import pytest

from swiftbot.lq import panels, results, run
from swiftbot.stages.s3_efficiency import _gates_path_for
from swiftbot.tools import groups as gmod
from swiftbot.tools import qco as qcomod
from swiftbot.tools import qco_reduced as Q
from swiftbot.tools.generators import (
    CATALOGUE, _keys, _su, generators, orbit_size, phase_order, projective_closure)


def _old_kernel(tmp_path, monkeypatch, group, U, t, **kw):
    from scripts_optimized import sample_norms_optimized
    monkeypatch.chdir(tmp_path)
    np.save(tmp_path / "ext.npy", U)
    sample_norms_optimized(
        sample_size=1, n_of_generators="1", d=U.shape[0], t=t,
        gates_path=str(_gates_path_for(group, tmp_path)), weights_gen="t-design",
        fixed_gate_matrix=str(tmp_path / "ext.npy"), **kw)
    f, = [p for p in tmp_path.glob("qcoG*.txt") if not p.stem.endswith("-gates")]
    return qcomod.read_norm_rows(f)[1][0]


@pytest.mark.parametrize("group,d,t", [("clifford", 2, 8), ("S108", 3, 3), ("s60x4", 4, 2)])
def test_reduced_matches_old_kernel(tmp_path, monkeypatch, group, d, t):
    U = panels.haar(d, 1, 7)[0]
    old = _old_kernel(tmp_path, monkeypatch, group, U, t)
    _, new = Q.delta_by_weight(generators(group), [U], t)
    assert np.allclose(sorted(old), sorted(new[:, 0]), atol=1e-10)


def test_old_kernel_is_complete_above_cache_cutoff(tmp_path, monkeypatch):
    U = panels.haar(3, 1, 7)[0]
    row = _old_kernel(tmp_path, monkeypatch, "S108", U, 3, base_rep_cache_max_dim=5,
                      pi_cache_dir=str(tmp_path / "pi"))
    _, new = Q.delta_by_weight(generators("S108"), [U], 3)
    assert len(row) == len(Q.design_weights(3, 3))
    assert np.allclose(sorted(row), sorted(new[:, 0]), atol=1e-10)


def test_old_kernel_raises_instead_of_saving_a_partial_row(tmp_path, monkeypatch):
    import scripts_optimized as S

    def boom(*a, **k):
        raise MemoryError("simulated")
    monkeypatch.setattr(S.RepresentationCache, "get", boom)
    with pytest.raises(RuntimeError, match="incomplete"):
        _old_kernel(tmp_path, monkeypatch, "clifford", panels.haar(2, 1, 7)[0], 3)


@pytest.mark.parametrize("name,order", [
    ("clifford", 24), ("hurwitz", 12), ("BI", 60), ("BO", 24), ("BT", 12), ("S60", 60),
    ("S108", 36), ("S216", 72), ("S648", 216), ("S1080", 360), ("s60x4", 60),
    ("s120x41", 120), ("s720x4", 720), ("s7f", 2520)])
def test_group_order_is_modulo_phase(name, order):
    G = gmod.get_group(name)
    assert phase_order(name) == order == len(projective_closure(list(G)))


def test_orbit_smaller_than_group_when_gate_commutes():
    assert orbit_size("clifford", panels.phase_gate(2, np.pi / 4)) == 6
    assert orbit_size("clifford", panels.haar(2, 1, 0)[0]) == 24


@pytest.mark.parametrize("name", ["s168x4", "s360x4", "p16x5", "p16x60a"])
def test_new_groups_close_and_reduce(name):
    gens = generators(name)
    U = panels.haar(4, 1, 3)[0]
    w = (1, 0, 1)
    pi = Q.Irrep(w)
    H = projective_closure(gens)
    assert len(H) == CATALOGUE[name].order
    A = sum(pi.matrix(c @ U @ c.conj().T) for c in H) / len(H)
    assert abs(np.linalg.norm(A, 2) - Q.AdaptedBasis(pi, gens).norm(U[None])) < 1e-10


def test_weight_order_matches_design_sets():
    for d, t in ((2, 9), (3, 6), (4, 4)):
        for w in Q.design_weights(d, t):
            s = Q.weight_order(w)
            assert w in Q.design_weights(d, s) and w not in Q.design_weights(d, s - 1)


def test_delta_of_t_refuses_missing_irreps():
    ws, v = Q.delta_by_weight(generators("S108"), [panels.haar(3, 1, 0)[0]], 3)
    d = [Q.delta_of_t(ws, v, t)[0] for t in (1, 2, 3)]
    assert d == sorted(d)
    with pytest.raises(Exception):
        Q.delta_of_t(ws[:-1], v[:-1], 3)


def test_runner_resumes_and_collects(tmp_path):
    m, out = tmp_path / "m.jsonl", tmp_path / "out"
    run.plan(m, ["clifford:d2_structured:4"])
    items = run.load(m)
    out.mkdir()
    run.run_item(items[0], out)
    stamp = (out / run.item_name(items[0])).stat().st_mtime_ns
    assert run.work(m, out, 2, 4, 0.05, (0, 1)) == 0
    assert (out / run.item_name(items[0])).stat().st_mtime_ns == stamp
    assert len(list(out.glob("*.npz"))) == len(items)
    rows = results.table(results.collect(out), "clifford", "d2_structured", 4)
    _, v = Q.delta_by_weight(generators("clifford"), [panels.phase_gate(2, np.pi / 4)], 4)
    assert rows[0]["order"] == 24 and rows[0]["orbit"] == 6 and abs(rows[0]["delta"] - v.max()) < 1e-12


def test_runner_reports_failures(tmp_path):
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"group": "nope", "panel": "d2_structured", "weight": [2],
                             "dim": 3}) + "\n")
    assert run.work(m, tmp_path / "o", 1, 4, 0.05, (0, 1)) == 1


def test_basis_retries_when_the_eigensolver_fails(monkeypatch):
    real, calls = np.linalg.eigh, []

    def flaky(A):
        calls.append(1)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("Eigenvalues did not converge")
        return real(A)
    U, pi = panels.haar(3, 1, 7), Q.Irrep((3, 3))
    want = Q.AdaptedBasis(pi, generators("S216")).norm(U)
    monkeypatch.setattr(np.linalg, "eigh", flaky)
    got = Q.AdaptedBasis(pi, generators("S216")).norm(U)
    assert len(calls) >= 2 and abs(got - want) < 1e-11


def test_s1080_alignments_contain_the_qutrit_paulis():
    G = projective_closure(generators("S1080"))
    om = np.exp(2j * np.pi / 3)
    XZ = _keys(np.array([np.roll(np.eye(3), 1, 0).astype(complex), np.diag([1, om, om**2])]))
    Vs, groups = panels.s1080_alignments(), set()
    for V in Vs:
        K = frozenset(_keys(np.array([_su(V.conj().T @ g @ V) for g in G])))
        assert len(K) == 360 and all(k in K for k in XZ)
        groups.add(K)
    assert len(Vs) == len(groups) == 6


def test_named_gate_overhead_depends_on_the_base_orientation():
    """HV(1,1,1) on Sigma(360x3): the six aligned copies agree, the stored basis differs."""
    p = dict(panels.get_panel("s1080_aligned"))
    a = [p[f"HV(1,1,1)@{k}"] for k in range(6)] + [dict(panels.get_panel("d3_main"))["HV(1,1,1)"]]
    w, v = Q.delta_by_weight(generators("S1080"), a, 5)
    d = Q.delta_of_t(w, v, 5)
    assert np.ptp(d[:6]) < 1e-10 and abs(d[6] - d[0]) > 0.05
