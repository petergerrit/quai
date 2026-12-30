import importlib.util
import pathlib

import numpy as np
import pytest

from swiftbot.experiments import kinetic, qasm

FILES = pathlib.Path(__file__).parents[2] / "circuits" / "qasm"


@pytest.mark.parametrize("name", list(kinetic.BUILD))
def test_kinetic_step(name):
    err, C = kinetic.check(name)
    t, tof, rot = C.counts()
    assert err < 1e-10
    assert (t + 7 * tof + 9.2 * rot, 1.15 * rot) == pytest.approx(kinetic.cost(name)[0])


def test_files_are_current():
    for (kind, name), entry in qasm.catalogue().items():
        path = FILES / kind / (name.replace("(", "").replace(")", "") + ".qasm")
        assert path.read_text() == qasm.text(kind, name, *entry), path


@pytest.mark.skipif(not importlib.util.find_spec("qiskit"), reason="reading back needs qiskit")
def test_files_read_back(tmp_path):
    for (kind, name), (build, x, _, _) in qasm.catalogue().items():
        path = FILES / kind / (name.replace("(", "").replace(")", "") + ".qasm")
        err, counts, _ = qasm.verify(path, kind, name, x)
        assert err < 1e-10 and counts == build(x).counts()
    # a missing gate is noticed
    lines = (FILES / "kinetic" / "Sigma216x3.qasm").read_text().splitlines()
    cut = [k for k, l in enumerate(lines) if l.startswith("  ccx")]
    (tmp_path / "bad.qasm").write_text("\n".join(l for k, l in enumerate(lines) if k != cut[len(cut) // 2]))
    assert qasm.verify(tmp_path / "bad.qasm", "kinetic", "Sigma(216x3)", 0.7)[0] > 1e-3
