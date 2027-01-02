"""Write every lattice gauge circuit of this folder as OpenQASM 2.0, read the files back and check them against the exact operators.

    python3 -m swiftbot.experiments.qasm [folder]        (needs qiskit for reading back; default folder circuits/qasm)

Each file defines one gate with the free angle as parameter, e.g. hopping(theta), and applies it once at the angle used in the check.
Fixed multiples of pi/4 are written as z, s, sdg, t, tdg, so global phases are dropped; everything else is rz or u1.
"""
import pathlib
import sys

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import hopping_circuit as hc
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import multiply as mu
from swiftbot.experiments import phase_gate as pg
from swiftbot.experiments import phase_gate_more as pm
from swiftbot.experiments import trace_gate as tg

PI = np.pi
NAMED = {1: "t", 2: "s", 3: "s t", 4: "z", 5: "z t", 6: "sdg", 7: "tdg"}
PHASE = {"z": PI, "s": PI / 2, "sdg": -PI / 2, "t": PI / 4, "tdg": -PI / 4}


def diagonal(circ, x):
    """phase_gate style circuit (wires, gates, rotations, constant) as a Circuit for exp(-i x (value - constant))"""
    wires, gates, rot, _ = circ
    C = hc.Circuit(wires)
    C.g = list(gates)
    for a, ws in rot:
        for w in ws[:-1]: C.cx(w, ws[-1])
        C.phase(ws[-1], -a * x)
        for w in ws[:-1]: C.cx(w, ws[-1])
    C.g += gates[::-1]
    return C


PUB = "exp(-i tau H_E) in the irrep basis of the published Fourier transform (in its register layout), up to a global phase"


def catalogue():
    """(kind, group) -> (function of the angle returning a Circuit, angle of the check, parameter name, what it does)"""
    out = {}
    for name in hp.SHAPE:
        out["kinetic", name] = (lambda x, n=name: kn.kinetic_step(n, x)[0], 0.7, "tau", "exp(-i tau H_E) on group elements, H_E = sum over gamma in Gamma of (1 - R(gamma)), up to a global phase")
        out["hopping", name] = (lambda x, n=name: hc.hopping_step(n, x)[0], 0.37, "theta", "exp(-i theta (psi1^dag U(g) psi2 + h.c.)); f = psi1, g = psi2, Jordan-Wigner in wire order")
    for name in pg.QUBITS:
        out["phase", name] = (lambda x, n=name: diagonal(pg.circuit(n), x), 0.7, "tau", PUB)
    for name, gate in pm.GATES:
        what = PUB if gate == "phase" else "exp(-i theta Re tr U(g)) on group elements"
        if (name, gate) == ("BO", "phase"): what += "; of the two 3's the one with eigenvalue 8 sits at e = 0, as in the text of arXiv:2408.00075 (its twiddle matrix is the t of the irrep printed with the minus sign); for the other order leave out the two CNOTs from X2 onto e"
        out[gate, name] = (lambda x, n=name, k=gate: diagonal(pm.compute(n, k), x), 0.7, "tau" if gate == "phase" else "theta", what)
    for name in tg.NAMES:
        out["trace", name] = (lambda x, n=name: diagonal(tg.compute(n), x), 0.7, "theta", "exp(-i theta Re tr U(g)) on group elements")
    for name in hp.SHAPE:
        out["multiply", name] = (lambda x, n=name: mu.multiply(n), 0.0, "", "|g>|h> -> |g>|g h>; reversed: |g>|h> -> |g>|g^-1 h>")
    return out


def number(x):
    k = x / PI * 72                                                               # multiples of pi/72 cover every rational angle here
    if abs(k - round(k)) < 1e-9:
        from math import gcd
        k = round(k); d = gcd(k, 72)
        return f"{k // d}*pi/{72 // d}"
    return f"{x:.17g}"


def text(kind, name, build, x, par, what):
    A, B = build(1.0), build(2.0)
    t, tof, rot = build(x).counts()
    data = A.data if kind == "multiply" else [w for w in A.at if w in kn.bits(name) or (kind == "hopping" and w[0] in "fg")]
    label = {w: ("g_" + w[1:] if w[0] == "1" else "h_" + w if kind == "multiply" else w) if w in data else "anc_" + w.lower() for w in A.at}
    anc = [w for w in A.at if w not in data]
    gate = f"{kind}_{name.lower().replace('(', '').replace(')', '')}"
    lines = []
    for g, h in zip(A.g, B.g, strict=True):
        if g[0] in ("rz", "phase"):
            slope = h[2] - g[2]
            fixed, k = g[2] - slope, (g[2] - slope) / (PI / 4)
            if abs(slope) < 1e-9 and abs(k - round(k)) < 1e-9:
                lines += [f"{op} {label[g[1]]};" for op in NAMED.get(round(k) % 8, "").split()]
                continue
            assert abs(slope) < 1e-9 or abs(fixed) < 1e-9
            arg = number(fixed) if abs(slope) < 1e-9 else f"{slope:.17g}*{par}"
            lines.append(f"{'rz' if g[0] == 'rz' else 'u1'}({arg}) {label[g[1]]};")
        else:
            assert g == h
            lines.append(f"{g[0]} {','.join(label[w] for w in g[1:])};")
    order = " ".join(k + (" (pair " + k + "h " + k + "l: 00, 01, 10 = 0, 1, 2)" if hp.LEVELS[k] == 3 else "") for k in hp.SHAPE[name])
    return "\n".join([
        "OPENQASM 2.0;", 'include "qelib1.inc";', f"// {name}: {what}",
        f"// group element = ordered product of generators with digits {order}" + ("" if kind == "phase" else "; see matrices() in swiftbot/experiments/hopping.py"),
        f"// ancillas start and end in 0. {t} T, {tof} Toffoli, {rot} rotations that are not multiples of pi/4",
        f"gate {gate}{f'({par})' if par else ''} {','.join(label[w] for w in A.at)}", "{"] + ["  " + x for x in lines] + ["}",
        f"qreg q[{len(data)}];", f"qreg anc[{len(anc)}];",
        f"{gate}{f'({x})' if par else ''} " + ",".join(f"q[{data.index(w)}]" if w in data else f"anc[{anc.index(w)}]" for w in A.at) + ";", ""])


def read(path):
    """Gate list on wire numbers from a file, through the qiskit parser."""
    from qiskit import qasm2
    qc = qasm2.load(str(path))
    out = []

    def walk(circ, wires):
        for item in circ.data:
            op, q = item.operation, [wires[circ.find_bit(b).index] for b in item.qubits]
            if op.name in ("x", "h", "cx", "ccx"):
                out.append((op.name, *q))
            elif op.name in PHASE:
                out.append(("phase", q[0], PHASE[op.name]))
            elif op.name in ("rz", "u1", "p"):
                out.append(("rz" if op.name == "rz" else "phase", q[0], float(op.params[0])))
            else:
                walk(op.definition, q)
    walk(qc, list(range(qc.num_qubits)))
    return out, qc.num_qubits


def exact(kind, name, n, x):
    """Random input state and the exact output: index on n wires, two amplitude vectors."""
    if kind == "hopping":
        psi, want = hc.states(name, x)
        i = np.flatnonzero(abs(psi) + abs(want))
        return i, psi[i], want[i]
    if kind == "multiply":                                                        # superposition of random pairs (all pairs: multiply.check)
        tab, idx = mu.table(name)
        rng, N, m = np.random.default_rng(0), len(idx), len(kn.bits(name))
        g, h = np.divmod(rng.choice(N * N, min(N * N, 20000), replace=False), N)
        v = rng.normal(size=len(g)) + 1j * rng.normal(size=len(g))
        v /= np.linalg.norm(v)
        return ((idx[g] << m) | idx[h]) << (n - 2 * m), v, (((idx[g] << m) | tab[g, h]) << (n - 2 * m), v)
    i, v, want = kn.states(name, n, tau=x)
    if kind == "kinetic":
        return i, v, want
    if kind == "trace" and name in tg.NAMES:
        tr, idx = tg.values(name)
        assert (idx << (n - len(kn.bits(name))) == i).all()
        return i, v, v * np.exp(-1j * x * tr)
    if kind == "trace":
        return i, v, v * np.exp(-1j * x * np.trace(pm.product(pm.generators(name), pm.labels(name)), axis1=1, axis2=2).real)
    lam = pg.run(name, pg.encode(pg.labels(name))) if name in pg.QUBITS else pm.check(name, "phase")[1]
    return i, v, v * np.exp(-1j * x * lam)


def verify(path, kind, name, x):
    """Distance of the file's output from the exact output after removing one global phase; also the gate counts of the file."""
    gates, n = read(path)
    i, v, want = exact(kind, name, n, x)
    i2, want = want if isinstance(want, tuple) else (i, want)
    j, out = kn.sparse_run(gates, n, i, v)
    k, at = np.unique(np.concatenate([i2, j]), return_inverse=True)
    a, b = np.zeros(len(k), complex), np.zeros(len(k), complex)
    a[at[:len(i)]], b[at[len(i):]] = want, out
    z = np.vdot(b, a)
    t = sum(g[0] == "phase" and abs(abs(g[2]) - PI / 4) < 1e-12 for g in gates)
    rot = sum(g[0] in ("rz", "phase") and abs(g[2] / (PI / 4) - round(g[2] / (PI / 4))) > 1e-9 for g in gates)
    return np.linalg.norm(a - b * z / abs(z)), (t, sum(g[0] == "ccx" for g in gates), rot), n


def main() -> None:
    folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "circuits/qasm")
    for (kind, name), (build, x, par, what) in catalogue().items():
        path = folder / kind / (name.replace("(", "").replace(")", "") + ".qasm")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text(kind, name, build, x, par, what))
        err, counts, n = verify(path, kind, name, x)
        same = counts == build(x).counts()
        print(f"{str(path):42s} {n:2d} qubits, T/Toffoli/rotations {counts}{'' if same else ' DIFFERENT COUNTS'}, error {err:.0e}{'' if err < 1e-10 else '  FAIL'}", flush=True)


if __name__ == "__main__":
    main()
