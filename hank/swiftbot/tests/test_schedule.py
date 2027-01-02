import json

import pytest

from swiftbot.experiments import resources as rs
from swiftbot.experiments import schedule as sc

FILES = [(what, *key) for what in sc.CHOSEN for key in sc.CHOSEN[what]]


@pytest.mark.parametrize("what,kind,name,cap", [("qubit", "trace", "Q8", 2), ("qubit", "trace", "BT", 3), ("qubit", "trace", "Delta(54)", 4), ("qubit", "kinetic", "Sigma(36x3)", 6),
                                                ("mixed", "kinetic", "Delta(27)", 3), ("mixed", "trace", "Sigma(36x3)", 5)])
def test_new_schedule_is_exact(what, kind, name, cap):
    """another angle than the one used for the files; the limit holds up to two wires for sums of flags"""
    C, _ = sc.build(what, kind, name, cap, x=0.31)
    err, r = rs.verify(what, kind, name, C, 0.31)
    bits = sum(C.dim[w] == 2 for w in C.data)
    assert err < 1e-12 and r["qubits"] <= bits + cap + 2


@pytest.mark.parametrize("name", list(sc.FAST))
def test_few_helper_qutrits(name):
    """no more entanglers and the same qubits as the first circuit; file exact"""
    from swiftbot.experiments import sign_sums
    err, r = rs.verify("mixed", "kinetic", name, sc.mx.read(sc.fast_path(name), 0.31), 0.31)
    old, register = rs.mixed("kinetic", name), sum(d == 3 for d in sc.mx.build(name)[0].dim.values()) - (6 if name == "Sigma(72x3)" else 7)
    assert err < 1e-12 and r["n"]["E"] == old["n"]["E"] and r["qubits"] == old["qubits"] and r["qutrits"] == register + sc.FAST[name]
    assert sign_sums.plan(1, name == "Sigma(216x3)") is None                      # without a helper it is impossible


def test_sign_sum_search():
    """cost, entanglers and products of the cheapest plans; the sign of t + u saves an entangler with one helper"""
    from swiftbot.experiments import sign_sums
    count = lambda r: (r[0], sum(s[0] in sign_sums.SIGN for s in r[1]), sum(s[0] == "product" for s in r[1]))
    assert count(sign_sums.plan(2, False)) == (48, 6, 0) and count(sign_sums.plan(2, True)) == (64, 6, 4) and count(sign_sums.plan(3, True)) == (56, 6, 2)


def test_verify_sees_errors():
    C, _ = sc.build("mixed", "trace", "Delta(27)", 4)
    C.g.append(("z3", C.data[0], 1))
    assert rs.verify("mixed", "trace", "Delta(27)", C)[0] > 0.1


@pytest.mark.parametrize("what,kind,name", FILES)
def test_files(what, kind, name):
    path = sc.path_of(what, kind, name)
    saved = json.loads(path.with_suffix(".json").read_text())
    if what == "qubit":
        pytest.importorskip("qiskit")
        from swiftbot.experiments import qasm
        err, (t, tof, rot), n = qasm.verify(path, kind, name, 0.7)
        assert err < 1e-12 and (t, rot) == (saved["n"]["T"], saved["n"]["rot"]) and tof >= saved["n"]["AND"]
    else:
        err, r = rs.verify(what, kind, name, sc.load(what, kind, name, 0.7))
        assert err < 1e-12 and all(r[k] == saved[k] for k in saved)
    old = getattr(rs, what)(kind, name)
    assert saved["qubits"] + saved["qutrits"] < old["qubits"] + old["qutrits"]
    assert sc.weight(saved["n"]) <= 1.1 * sc.weight(old["n"])


def test_lattice():
    a, b = rs.lattice("qubit", "Sigma(216x3)"), rs.lattice("qubit", "Sigma(216x3)", other=sc.compact("qubit", "Sigma(216x3)"))
    assert (a[2], b[2]) == ((102000, 0), (51000, 0))
    c = rs.lattice("qubit", "Sigma(216x3)", batches={"kinetic": 2})
    assert c[3][0] - a[3][0] == rs.qubit("kinetic", "Sigma(216x3)")["layers"]


@pytest.mark.parametrize("kind,name", list(sc.CHOSEN["qubit"]))
def test_load(kind, name):
    """the small reader for the QASM files, at an angle that is not the one of the check"""
    C = sc.load("qubit", kind, name, 0.31)
    assert rs.verify("qubit", kind, name, C, 0.31)[0] < 1e-12
