"""Grouped phase gates for Q8, BT, BO and grouped trace gates for Q8, BT, Delta(54); companion of phase_gate.py.

    python -m swiftbot.experiments.phase_gate_more

SU(2) register: g = (-1)^a j^b k^c u^d t^e, qutrit d as two qubits (dh, dl). After the Fourier transform (layout of the published fast
transforms): a = 0, b = c = 0: one-dimensional irreps of BT labelled by d; a = 0, otherwise: the 3; a = 1: the 2's labelled by d, d = 0 the
fundamental. For BO, d = 1, 2 pair up and e labels the two extensions of the rest: trivial and sign, the two 3's, the two faithful 2's.
At e = 0 sits the extension whose matrix for t is the twiddle matrix of arXiv:2408.00075 (its Eq. for T_BO): the trivial irrep, the fundamental 2,
and of the two 3's the one printed there with the minus sign (rho-bar_6, trace of t = -1: the vector representation of the octahedral group
times the sign). e = 1 has -t: the sign, the other 2, and the vector representation itself (rho-bar_7). This is read from the text of the
paper (table of irreps, twiddle matrix, and the layout stated for BT), not from its circuit figures.
Eigenvalues of H_E (Gamma = largest Re tr below the identity):

    Q8:  0 | 8 | 6                                       (trivial | a = 0 | a = 1)
    BT:  0, 12 | 8 | 4, 10                               (d = 0, d != 0 | 3 | d = 0, d != 0)
    BO:  0, 12, 6 | 8, 4 | 6 -+ 3 sqrt2, 6               (d = 0 by e, d != 0 | by e | d = 0 by e, d != 0)

For a transform with the two 3's of BO in the other order, leave out the two CNOTs from X2 onto e; nothing else changes.
"""
import itertools

import numpy as np

from swiftbot.experiments import phase_gate as pg

R2 = 2**0.5


def compute(name, gate):
    """(wires, gates, rotations, constant) as in phase_gate.circuit."""
    if (name, gate) == ("Q8", "trace"):                                           # O = [b = c = 0]
        return "a b c O".split(), [("x", "b"), ("x", "c"), ("ccx", "b", "c", "O")], [(-2, ("a",)), (2, ("a", "O"))], 0
    if (name, gate) == ("Q8", "phase"):
        g = [("x", "b"), ("x", "c"), ("ccx", "b", "c", "O"), ("x", "a"), ("ccx", "a", "O", "W"), ("x", "a")]
        return "a b c O W".split(), g, [(-2, ("a",)), (-8, ("W",))], 8
    if (name, gate) == ("BT", "phase"):                                           # W = [a = b = c = 0], V = W[d != 0], K = a[d != 0]
        g = [("x", "b"), ("x", "c"), ("ccx", "b", "c", "O"), ("x", "a"), ("ccx", "a", "O", "W"), ("x", "a"), ("cx", "dh", "dl"),
             ("ccx", "W", "dl", "V"), ("ccx", "a", "dl", "K")]
        return "a b c dh dl O W V K".split(), g, [(6, ("K",)), (4, ("a", "V")), (-8, ("a", "W", "V"))], 8
    if (name, gate) == ("BO", "phase"):
        # X1 = [a = b = c = d = 0], X2 = [a = 0, (b, c) != 0], X3 = [a = 1, d = 0], F = X1 + X2 + X3, B = F (e + X2): the 3's have e the other way round
        g = [("x", "b"), ("x", "c"), ("ccx", "b", "c", "O"), ("cx", "dh", "dl"), ("x", "dl"), ("ccx", "a", "dl", "X3"),
             ("cx", "X3", "dl"), ("ccx", "dl", "O", "X1"),                        # dl is now [a = 0, d = 0]
             ("x", "a"), ("x", "O"), ("ccx", "a", "O", "X2"), ("cx", "X2", "e"), ("cx", "X1", "X2"), ("cx", "X3", "X2"), ("ccx", "X2", "e", "B"),
             ("cx", "X3", "X2"), ("cx", "X1", "X2"), ("cx", "X2", "e")]
        return "a b c dh dl e O X3 X1 X2 B".split(), g, [(8 + 3 * R2, ("B",)), (-3 * R2, ("X3", "B")), (-2, ("X2", "B")), (-6, ("X1", "B"))], 6
    if (name, gate) == ("BT", "trace"):
        # N = bc; S = b + c + bc = [(b, c) != 0]; a becomes the sign a + [d != 0] + bc + dl S; W = [b = c = d = 0]
        g = [("ccx", "b", "c", "N"), ("cx", "b", "c"), ("cx", "N", "c"), ("cx", "N", "a"), ("ccx", "dl", "c", "M"), ("cx", "M", "a"),
             ("cx", "dh", "dl"), ("cx", "dl", "a"), ("x", "dl"), ("x", "c"), ("ccx", "dl", "c", "W"), ("x", "dl")]
        return "a b c dh dl N M W".split(), g, [(-3, ("a",)), (2, ("a", "W")), (1, ("a", "dl"))], 0
    if (name, gate) == ("Delta(54)", "trace"):
        # Re tr: s = 0: 3 or -3/2 for q = r = 0 (p = 0 or not), else 0; s = 1: -1 if p + qr = 0 mod 3, else 1/2
        # N = [qr != 0], e = [p + qr = 0] = [p = 0] for N = 0, [p != 0][ph + qh + rh odd] for N = 1; W = [s = q = r = 0]; M = e [s or W]
        g = [("cx", "ph", "pl"), ("cx", "qh", "ql"), ("cx", "rh", "rl"), ("ccx", "ql", "rl", "N"), ("cx", "qh", "ph"), ("cx", "rh", "ph"),
             ("ccx", "pl", "ph", "K"), ("x", "pl"), ("cx", "pl", "K"), ("ccx", "N", "K", "e"), ("cx", "pl", "e"),
             ("cx", "ql", "rl"), ("cx", "N", "rl"), ("x", "rl"), ("x", "s"), ("ccx", "s", "rl", "W"), ("x", "s"),
             ("cx", "s", "W"), ("ccx", "e", "W", "M"), ("cx", "s", "W")]
        return "ph pl qh ql rh rl s N K e W M".split(), g, [(-1, ("s",)), (3, ("s", "M")), (-1.5, ("s", "W", "M"))], 0
    raise KeyError((name, gate))


GATES = [("Q8", "phase"), ("Q8", "trace"), ("BT", "phase"), ("BT", "trace"), ("BO", "phase"), ("Delta(54)", "trace")]
SHAPE = {"Q8": (2, 2, 2), "BT": (2, 2, 2, 3), "BO": (2, 2, 2, 3, 2), "Delta(54)": (3, 3, 3, 2)}
PUBLISHED = {("Q8", "phase"): 8, ("Q8", "trace"): 8, ("BT", "phase"): 32, ("BT", "trace"): 11, ("BO", "phase"): 64, ("Delta(54)", "trace"): 128}


def labels(name):
    return np.array(list(itertools.product(*map(range, SHAPE[name]))))


def encode(name, lab):
    cols = []
    for i, n in enumerate(SHAPE[name]):
        cols += [lab[:, i]] if n == 2 else [lab[:, i] // 2, lab[:, i] % 2]
    return np.stack(cols, 1)


def generators(name):
    mp, w = np.linalg.matrix_power, np.exp(2j * np.pi / 3)
    if name == "Delta(54)":
        V = -1j / 3**0.5 * np.array([[1, 1, 1], [1, w, w * w], [1, w * w, w]])
        return [w * np.eye(3), np.diag([1, w, w * w]), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], complex), mp(V, 2)]
    h = (1 + 1j) / 2
    return [-np.eye(2), np.array([[0, 1], [-1, 0]], complex), np.diag([1j, -1j]), np.array([[-h, -h], [h.conjugate(), -h.conjugate()]]),
            np.array([[1, -1j], [-1j, 1]]) / R2][:len(SHAPE[name])]


def product(gens, lab):
    out = []
    for row in lab:
        m = np.eye(len(gens[0]), dtype=complex)
        for g, k in zip(gens, row):
            m = m @ np.linalg.matrix_power(g, k)
        out.append(m)
    return np.array(out)


def hamiltonian(name):
    els = product(generators(name), labels(name))
    n, d = els.shape[:2]
    tr, flat = np.trace(els, axis1=1, axis2=2).real, els.reshape(n, -1)
    gamma = np.flatnonzero(abs(tr - max(tr[tr < d - 1e-6])) < 1e-9)
    H = len(gamma) * np.eye(n)
    for i in gamma:
        ov = abs((els @ els[i]).reshape(n, -1) @ flat.conj().T - d)
        assert ov.min(1).max() < 1e-9
        H[ov.argmin(1), np.arange(n)] -= 1
    return H


def fourier(name):
    """Fourier transform of an SU(2) subgroup from explicit irreps, rows ordered as in the module docstring (order inside a block is free)."""
    lab, f = labels(name), generators(name)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    adj = [np.einsum("aij,jk,bkl,li->ab", pauli, g, pauli, g.conj().T).real / 2 for g in f]
    one = [np.eye(1)] * 3
    w = np.exp(2j * np.pi / 3)
    third = lambda k: [np.eye(1)] * 3 + [np.array([[w**k]])]                        # one-dimensional irreps of BT
    pair = [np.eye(2)] * 3 + [np.diag([w, w * w]), np.array([[0, 1], [1, 0]])]      # 2 of BO from two of them
    sign = lambda rep, s: rep[:4] + [s * rep[4]]
    times = lambda x, y: [np.kron(p, q) for p, q in zip(x, y)]
    ones = [(b, c) for b in (0, 1) for c in (0, 1)]
    blocks = []                                                                   # (irrep, register states)
    if name == "Q8":
        blocks += [([np.eye(1), np.array([[1 - 2 * b]]), np.array([[1 - 2 * c]])], [(0, b, c)]) for b, c in ones] + [(f, [(1, b, c) for b, c in ones])]
    elif name == "BT":
        for d in range(3):
            blocks += [(third(d), [(0, 0, 0, d)]), (times(third(d), f), [(1, b, c, d) for b, c in ones])]
        blocks += [(adj, [(0, b, c, d) for b, c in ones[1:] for d in range(3)])]
    else:
        for e in (0, 1):
            blocks += [(one + [np.eye(1), np.eye(1) * (1 - 2 * e)], [(0, 0, 0, 0, e)]), (sign(f, 1 - 2 * e), [(1, b, c, 0, e) for b, c in ones]),
                       (sign(adj, 2 * e - 1), [(0, b, c, d, e) for b, c in ones[1:] for d in range(3)])]       # e = 0: -t, see the docstring
        blocks += [(pair, [(0, 0, 0, d, e) for d in (1, 2) for e in (0, 1)]),
                   (times(pair, f), [(1, b, c, d, e) for b, c in ones for d in (1, 2) for e in (0, 1)])]
    at = {tuple(x): i for i, x in enumerate(lab)}
    F = np.zeros((len(lab), len(lab)), complex)
    for rep, states in blocks:
        m = product([np.asarray(r, complex) for r in rep], lab)
        F[[at[s] for s in states]] = (m.shape[1] / len(lab)) ** 0.5 * m.transpose(1, 2, 0).reshape(-1, len(lab)).conj()
    return F


def check(name, gate):
    """Largest deviation of the circuit from the exact gate; also checks that ancillas return for every bit pattern."""
    circ, bits = compute(name, gate), encode(name, labels(name))
    x = pg.run(circ, bits)
    pg.run(circ, np.array(list(itertools.product((0, 1), repeat=bits.shape[1]))))
    if gate == "trace":
        return abs(x - np.trace(product(generators(name), labels(name)), axis1=1, axis2=2).real).max(), x
    F, H = fourier(name), hamiltonian(name)
    return max(abs(F @ F.conj().T - np.eye(len(F))).max(), abs(F @ H @ F.conj().T - np.diag(x)).max()), x


def main() -> None:
    for name, gate in GATES:
        err, x = check(name, gate)
        w, g, rot, _ = compute(name, gate)
        a, b = pg.cost(compute(name, gate))
        vals, mult = np.unique(np.round(x, 6), return_counts=True)
        print(f"{name} {gate}: {dict(zip(vals.tolist(), mult.tolist()))}, error {err:.0e}\n  {2 * sum(k[0] == 'ccx' for k in g)} Toffolis, {len(rot)} rotations "
              f"(published {PUBLISHED[name, gate]}), {len(w) - len(encode(name, labels(name))[0])} ancillas: {a:.1f} + {b:.2f} log2(1/eps) T")


if __name__ == "__main__":
    main()
