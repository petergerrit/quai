"""Kinetic step exp(-i tau H_E) = U^dag (phases) U without the full Fourier transform.

    python -m swiftbot.experiments.kinetic

H_E depends only on the irrep label and most labels share one eigenvalue, so U has to separate only what H_E distinguishes.

SU(3), g = h q with h = omega^p C^q E^r and q = V^(2s+t) X^u ...: Fourier transform on p and q; for p != 0 the row index is p q, and
r -> r + p q makes r the column index, on which q acts as the 3x3 matrix itself (transposed; conjugated for p = 2). After that q carries
only its own irreps. For p = 0 only the state p = q = r = 0 matters; it is flagged (D) and left alone.
SU(2), g = h q with h in Q8: the same with the two-dimensional irrep of Q8 in place of the 3 of Delta(27).

The qutrit Fourier transform on the pair (h, l) costs two rotations and two controlled Hadamards: |1> +- |2> are separated by one
controlled Hadamard, the rest is a reflection of one qubit. Asking only "is it the uniform state?" costs one rotation.
"""
import itertools

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import phase_gate as pg
from swiftbot.experiments import phase_gate_more as pm
from swiftbot.experiments.hopping_circuit import PI, Circuit, bits, dagger

W, A2 = 2 * PI / 3, np.arctan(2**0.5)                                             # uniform state = cos A2 |0> + sin A2 (|1> + |2>)/sqrt2


class Kinetic(Circuit):
    def __init__(self, name):
        super().__init__(bits(name))
        self.data = list(self.at)

    def new(self, key):
        self.at[key] = len(self.at)
        return key

    def z(self, a): self.phase(a, PI)
    def ry(self, a, x): self.pauli([(a, "Y")], x)

    def cswap(self, c, a, b): self.cx(b, a); self.ccx(c, a, b); self.cx(b, a)

    def ch(self, c, t):
        self.ry(t, -PI / 4); self.cz(c, t); self.ry(t, PI / 4)

    def ccz(self, a, b, c):
        self.h(c); self.ccx(a, b, c); self.h(c)

    def open(self, k, x):
        """k = 00: the state cos(x)|0> + sin(x)(|1> + |2>)/sqrt2; high bit = 1: |1> - |2>, with the low bit free."""
        self.cx(k + "h", k + "l"); self.ch(k + "l", k + "h"); self.ry(k + "l", -2 * x)

    def close(self, k, x):
        self.ry(k + "l", 2 * x); self.ch(k + "l", k + "h"); self.cx(k + "h", k + "l")

    def f3(self, k):
        self.open(k, A2 / 2); self.z(k + "l"); self.cz(k + "h", k + "l"); self.phase(k + "h", PI / 2); self.close(k, A2 / 2)

    def zero(self, a, b, out):
        self.x(a); self.x(b); self.ccx(a, b, self.new(out)); self.x(a); self.x(b)


def delta27(C):
    for k in "pqr":
        C.open(k, A2); C.zero(k + "h", k + "l", k + "0")
    C.ccx("q0", "r0", C.new("K")); C.ccx("K", "p0", C.new("D"))
    return [(3, ("p0",)), (-27, ("D",))], 24


def column(C):
    """p, q transformed, r = column index in the basis 'uniform state first'; pl = [p != 0], D = [p = q = r = 0]."""
    C.f3("p"); C.f3("q")
    C.cx("ph", "pl"); C.cx("qh", "ql"); C.ccx("pl", "ql", C.new("M")); C.cx("ph", "qh")
    C.cx("M", "qh"); C.cswap("qh", "rh", "rl"); C.cx("M", "qh")                  # r += p q: a sum mod 3 is two controlled swaps of levels
    C.x("rh"); C.ccx("M", "rh", "rl"); C.x("rh")
    C.cswap("qh", "rh", "rl")
    C.cx("pl", "ql"); C.cx("M", "ql"); C.x("ql")                                  # ql = [p = q = 0]
    C.open("r", A2)
    C.both(lambda: C.zero("rh", "rl", "r0"), lambda: C.ccx("ql", "r0", C.new("D")))   # r0 must not stay: r is rotated next


def quarter(C, k, f):
    """V^k on the column index in its eigenbasis (-i, i on h = 0; 1 on h = 1), complex conjugate for p = 2; f = [h = 0 and acting]."""
    C.cphase(k, f, -PI / 2)
    C.cx("ph", "rl"); C.ccz(k, f, "rl"); C.cx("ph", "rl")


def act_v(C):
    C.ry("rl", A2)                                                                # basis 'uniform first' -> eigenbasis of V
    C.x("rh"); C.cx("D", "rh"); C.cz("s", "rh"); quarter(C, "t", "rh"); C.cx("D", "rh"); C.x("rh")


def act_x(C):
    C.close("r", A2 / 2); C.cx("ph", "rh"); C.rz("rh", W); C.cx("ph", "rh"); C.open("r", A2 / 2)
    C.x("rh"); C.ccx("rh", "pl", C.new("G")); C.x("rh"); quarter(C, "u", "G")


def delta54(C):
    column(C)
    C.x("rh"); C.cx("D", "rh"); C.cz("s", "rh"); C.cx("D", "rh"); C.x("rh")
    C.h("s")
    C.cx("D", "pl"); C.ccx("pl", "s", C.new("B")); C.cx("D", "pl")
    return [(-3, ("pl", "B")), (21, ("B",)), (-18, ("D", "B"))], 18


def even_flags(C):
    """A = [s = 0, p != 0], E = [s = 0, p = q = r = 0]"""
    C.x("s"); C.ccx("s", "pl", C.new("A")); C.ccx("s", "D", C.new("E")); C.x("s")


def sigma36(C):
    column(C); act_v(C); C.h("s"); C.h("t"); even_flags(C)
    C.cx("E", "A"); C.ccx("A", "t", C.new("B")); C.cx("E", "A")
    return [(-6, ("A", "B")), (24, ("B",)), (-18, ("E", "B"))], 18


def sigma72(C):
    column(C); act_v(C); act_x(C)
    for k in "stu":
        C.h(k)
    even_flags(C); C.zero("t", "u", "T")
    C.cx("E", "A"); C.ccx("A", "T", C.new("B")); C.cx("E", "A")
    return [(12, ("A",)), (-6, ("A", "B")), (-48, ("B",)), (18, ("E", "B"))], 54


def q8(C):
    for k in "abc":
        C.h(k)
    C.zero("b", "c", "O"); C.x("a"); C.ccx("a", "O", C.new("W")); C.x("a")
    return [(-2, ("a",)), (-8, ("W",))], 8


def q8_columns(C):
    """a = 1: c = column index of the two-dimensional irrep. a = 0: b, c = one-dimensional irreps. W = [a = b = c = 0]."""
    C.h("a"); C.cphase("a", "c", PI / 2); C.h("c")
    C.cz("c", "b"); C.cz("a", "b"); C.cx("c", "b")
    C.x("a"); C.ch("a", "b")
    C.both(lambda: C.zero("b", "c", "O"), lambda: C.ccx("a", "O", C.new("W"))); C.x("a")


def act_d(C):
    """the order-3 Clifford u^d (transposed) on the column index for a = 1"""
    C.new("d1"); C.new("d2")

    def gate():
        C.cphase("d1", "c", PI / 2); C.cx("d1", "d2"); C.ch("d2", "c"); C.cx("d1", "d2"); C.cphase("d2", "c", -PI / 2)
        C.phase("d1", 5 * PI / 4); C.phase("d2", -5 * PI / 4)
    C.both(lambda: (C.ccx("a", "dl", "d1"), C.ccx("a", "dh", "d2")), gate)


def bt(C):
    q8_columns(C); act_d(C)
    C.open("d", A2); C.zero("dh", "dl", "d0")                                     # d = 0: trivial character of the quotient Z3
    C.x("d0"); C.ccx("a", "d0", C.new("K")); C.ccx("W", "d0", C.new("V")); C.x("d0")
    return [(6, ("K",)), (4, ("a", "V")), (-8, ("a", "W", "V"))], 8


def bo(C):
    q8_columns(C); act_d(C)
    C.h("c"); C.new("d1")                                                         # e on the column index for a = 1: exp(-i pi X/4)
    C.both(lambda: C.ccx("a", "e", "d1"), lambda: (C.cphase("d1", "c", PI / 2), C.phase("d1", -PI / 4)))
    C.h("c")
    # the 3 (a = 0, (b, c) != 0): rows x, y, z = 0, 1, 2 are (b, c) = 01, 11, 10; d -> column = row + d, then e swaps y and z (sign on y)
    C.cx("a", "W"); C.x("W")                                                      # W = [a = 0, (b, c) != 0]
    C.ccx("b", "W", C.new("M")); C.x("c")
    C.cx("M", "c"); C.cswap("c", "dh", "dl"); C.cx("M", "c")
    C.x("dh"); C.ccx("M", "dh", "dl"); C.x("dh")
    C.cswap("c", "dh", "dl"); C.x("c")
    C.new("d2")
    C.both(lambda: C.ccx("W", "e", "d2"), lambda: (C.cz("d2", "dl"), C.cswap("d2", "dh", "dl")))
    C.h("e"); C.open("d", A2); C.zero("dh", "dl", "d0")
    C.ccx("a", "d0", C.new("X3")); C.x("W"); C.cx("a", "W"); C.ccx("W", "d0", C.new("X1"))
    C.cx("a", "W"); C.x("W")
    C.new("F")
    for k in ("X1", "W", "X3"):
        C.cx(k, "F")
    C.ccx("F", "e", C.new("B"))
    r = 3 * 2**0.5
    return [(8 + r, ("B",)), (-r, ("X3", "B")), (-2, ("W", "B")), (-6, ("X1", "B"))], 6


def sigma216(C):
    p0 = lambda f: (C.x("pl"), f(), C.x("pl"))                                    # controls on [p = 0]
    C.f3("p"); C.f3("q")
    C.cx("ph", "pl"); C.cx("qh", "ql")
    C.ccx("pl", "ql", C.new("M")); C.cx("ph", "qh")
    C.cx("M", "qh"); C.cswap("qh", "rh", "rl"); C.cx("M", "qh")
    C.x("rh"); C.ccx("M", "rh", "rl"); C.x("rh")
    C.cswap("qh", "rh", "rl"); C.cx("ph", "qh")
    # p != 0: V^(2s+t) on r. p = 0: Fourier transform of r. Both are diagonal in the same basis.
    C.new("G"); C.new("G0")
    flag = lambda: (C.x("rh"), C.ccx("rh", "pl", "G"), C.x("rh"))

    def middle():
        C.cz("s", "G"); quarter(C, "t", "G")
        # G0 = [h = 0, p = 0]: Z on l; [h = 1, p = 0] = G0 + [p = 0]: phase i
        C.cx("rh", "G0"); C.x("G0"); C.cx("G", "G0"); C.cz("G0", "rl")
        C.cx("pl", "G0"); C.x("G0"); C.phase("G0", PI / 2); C.x("G0"); C.cx("pl", "G0")
        C.cx("G", "G0"); C.x("G0"); C.cx("rh", "G0")
    C.open("r", A2 / 2); C.both(flag, middle); C.close("r", A2 / 2)
    C.cx("ph", "rh"); C.rz("rh", W); C.cx("ph", "rh")
    C.open("r", A2 / 2); C.both(flag, lambda: quarter(C, "u", "G")); C.close("r", A2 / 2)
    # p != 0: D^y on r, the y-dependent scalar centred on y = 1
    C.new("f1"); C.new("f2"); C.new("f3")
    C.cx("yh", "yl")                                                              # yl = [y != 0]
    C.x("yh")
    y_not_1 = lambda: (C.cx("yh", "yl"), C.ccx("yl", "pl", "f1"), C.cx("yh", "yl"), C.cx("ph", "yh"))
    # with yh complemented, yh + yl = [y = 0] + ... : y = 0 -> yh = 1, yl = 0; 1 -> 1, 1; 2 -> 0, 1
    C.both(y_not_1, lambda: C.signed("f1", "yh", 4 * PI / 9))
    C.x("yh")
    C.both(lambda: (C.ccx("rh", "yl", "f1"), C.ccx("f1", "pl", "f2"), C.cx("ph", "yh")), lambda: C.signed("f2", "yh", W))
    # p = 0: k = (q, r) with nonzero flags ql, rl and signs qh, rh. K = [p = 0, k != 0], D = [p = 0, k = 0]
    C.cx("rh", "rl")
    C.zero("pl", "ql", "PQ"); C.x("rl"); C.ccx("PQ", "rl", C.new("D")); C.x("rl")
    C.cx("pl", C.new("K")); C.cx("D", "K"); C.x("K")
    # left multiplication of the Q8 digits by q_k, k = (0, 1) q_k
    for k in ("T1", "T2", "T3", "Uk", "Tk", "Sk", "w"):
        C.new(k)

    def compute():
        C.ccx("ql", "rl", "T1"); C.x("w"); C.cx("qh", "w"); C.cx("rh", "w"); C.ccx("T1", "w", "T2"); C.cx("ql", "T2")
        C.ccx("rl", "qh", "T3"); C.cx("w", "T3"); C.x("T3")

    C.both(compute, lambda: p0(lambda: (C.ccx("T1", "pl", "Uk"), C.ccx("T2", "pl", "Tk"), C.ccx("T3", "pl", "Sk"))))
    C.cx("u", "t"); C.ccx("Uk", "t", "s"); C.cx("u", "t"); C.ccx("Tk", "t", "s")
    C.cx("Sk", "s"); C.cx("Tk", "t"); C.cx("Uk", "u")
    # cube-root phase omega^(k' . (y, 2 u_old)), k' = (0, 1) q'
    for k in ("tu", "g1", "g2", "J", "nz", "sg", "g3"):
        C.new(k)

    def trit():
        C.ccx("t", "u", "tu")
        for a in ("t", "u", "tu"): C.cx(a, "g3")                                  # g3 = t or u
        C.ccx("g3", "yl", "g1"); C.cx("u", "g3"); C.x("g3")                       # g3 = 1 + t + tu
        C.cx("Uk", "u"); C.ccx("u", "g3", "g2"); C.cx("Uk", "u")
        C.ccx("g1", "g2", "J")
        C.cx("yh", "tu"); C.ccx("J", "tu", "nz"); C.cx("g1", "nz"); C.cx("g2", "nz")
        C.x("tu"); C.ccx("g1", "tu", "sg"); C.x("tu"); C.cx("J", "sg"); C.cx("s", "sg"); C.x("sg")
        C.ccx("nz", "K", "f1")
    C.both(trit, lambda: C.signed("f1", "sg", W))
    # q8 D^y = D^y (D^-y q8 D^y)
    C.cswap("yh", "t", "u"); C.ccx("yl", "t", "s"); C.ccx("yl", "u", "t"); C.ccx("yl", "t", "u"); C.cswap("yh", "t", "u")
    # Q8 part: s = 1: t = row, u = column of the two-dimensional irrep; s = 0: one-dimensional irreps
    C.h("s"); C.cphase("s", "t", PI / 2); C.h("t"); C.cz("t", "u"); C.cz("s", "u"); C.cx("t", "u")
    C.x("s"); C.ch("s", "u"); C.x("s")
    C.cx("yh", "yl")

    def act():
        C.cphase("f2", "t", PI / 2); C.cx("f1", "f2"); C.ch("f2", "t"); C.cx("f1", "f2"); C.cphase("f1", "t", -PI / 2)
        C.phase("f1", 3 * PI / 4); C.phase("f2", -3 * PI / 4)
    C.x("K")
    C.both(lambda: (C.ccx("s", "K", "f3"), C.ccx("f3", "yl", "f1"), C.ccx("f3", "yh", "f2")), act)
    C.x("K")
    C.f3("y")
    # flags for the phases: value = a_y (1 | -1/2 | 0) for the one-, two-, three-dimensional irreps of the quotient, a_0 + a_1 + a_2 = 0
    C.cswap("ph", "yh", "yl")
    for k in ("F1", "X", "g0", "h1", "h2", "h0", "Fa", "Sa", "Ya", "a24", "b12", "c6", "d3", "e12", "e6"):
        C.new(k)
    C.zero("t", "u", "tu0"); C.x("s"); C.ccx("tu0", "s", "F1"); C.x("s")
    C.cx("s", "F1"); C.ccx("F1", "pl", "X"); C.cx("s", "F1")
    C.ccx("X", "yl", "h1"); C.ccx("X", "yh", "h2")
    for k in ("X", "h1", "h2"): C.cx(k, "h0")
    C.cx("yl", "Ya"); C.cx("yh", "Ya"); C.x("Ya")
    C.ccx("F1", "D", "Fa"); C.ccx("s", "D", "Sa")
    C.ccx("Fa", "Ya", "a24"); C.ccx("Sa", "Ya", "e12"); C.ccx("K", "Ya", "e6")
    for k in ("Fa", "a24", "e12"): C.cx(k, "b12")
    for k in ("Sa", "e12", "e6"): C.cx(k, "c6")
    for k in ("K", "e6"): C.cx(k, "d3")
    a = [-8 * 3**0.5 * np.cos(PI * (12 * i - 1) / 18) for i in range(3)]
    return ([(x / 4, ("h%d" % i,)) for i, x in enumerate(a)] + [(3 * x / 4, ("s", "h%d" % i)) for i, x in enumerate(a)]
            + [(-24, ("a24",)), (12, ("b12",)), (-6, ("c6",)), (3, ("d3",))]), 24


BUILD = {"Q8": q8, "BT": bt, "BO": bo, "Delta(27)": delta27, "Delta(54)": delta54, "Sigma(36x3)": sigma36, "Sigma(72x3)": sigma72, "Sigma(216x3)": sigma216}


def compact(name, C, rot):
    """Rename ancillas so that one that is 0 at the end of U is reused after its last gate; returns the renamed rotations."""
    i, v, _ = states(name, len(C.at))
    j, _ = sparse_run(numbered(C), len(C.at), i, v)
    used = lambda g: g[1:2] if g[0] in ("rz", "phase") else g[1:]
    span = {}
    for k, g in enumerate(C.g):
        for w in used(g):
            span[w] = (span.get(w, (k,))[0], k)
    kept = {w for w in C.at if (j >> (len(C.at) - 1 - C.at[w]) & 1).any()} | {w for _, ws in rot for w in ws}
    free, name_of, busy, count = [], {w: w for w in C.data}, [], 0
    for w in sorted((w for w in span if w not in C.data), key=lambda w: span[w][0]):
        for end, x in list(busy):
            if end < span[w][0]:
                busy.remove((end, x)); free.append(x)
        count += not free
        name_of[w] = free.pop() if free else "x%d" % (count - 1)
        if w not in kept:
            busy.append((span[w][1], name_of[w]))
    C.g = [(g[0], name_of[g[1]], g[2]) if g[0] in ("rz", "phase") else (g[0], *(name_of[w] for w in g[1:])) for g in C.g]
    C.at = {w: k for k, w in enumerate(C.data + sorted(set(name_of.values()) - set(C.data), key=lambda x: int(x[1:])))}
    return [(a, tuple(name_of[w] for w in ws)) for a, ws in rot]


def kinetic_step(name, tau):
    """Circuit for exp(-i tau (H_E - const)); const is returned."""
    C = Kinetic(name)
    rot, const = BUILD[name](C)
    rot = compact(name, C, rot)
    U = list(C.g)
    for a, ws in rot:
        for w in ws[:-1]: C.cx(w, ws[-1])
        C.phase(ws[-1], -a * tau)
        for w in ws[:-1]: C.cx(w, ws[-1])
    C.g += dagger(U)
    return C, const


def hamiltonian(name):
    if name[0] in "QB":
        return pm.hamiltonian(name)
    if name in pg.QUBITS:
        return pg.hamiltonian(name)[0]
    M, lab = hp.matrices(), list(itertools.product(*(range(hp.LEVELS[k]) for k in hp.SHAPE[name])))
    els = np.array([np.linalg.multi_dot([np.linalg.matrix_power(M[k], d) for k, d in zip(hp.SHAPE[name], x)]) for x in lab])
    n, tr, f = len(els), np.trace(els, axis1=1, axis2=2).real, els.reshape(len(els), 9)
    gamma = np.flatnonzero(abs(tr - max(tr[tr < 2.99])) < 1e-9)
    H = len(gamma) * np.eye(n)
    for i in gamma:
        ov = abs((els @ els[i]).reshape(n, 9) @ f.conj().T - 3)
        assert ov.min(1).max() < 1e-9
        H[ov.argmin(1), np.arange(n)] -= 1
    return H


def sparse_run(gates, n, idx, amp):
    """Apply gates given on wire numbers (0 = most significant of n) to the state sum amp |idx>; returns the same, sorted."""
    bit = lambda w: 1 << (n - 1 - w)
    for g in gates:
        op, a = g[0], g[1]
        if op in ("x", "cx", "ccx"):
            on = np.ones(len(idx), bool)
            for w in g[1:-1]: on &= (idx & bit(w)) != 0
            idx = np.where(on, idx ^ bit(g[-1]), idx)
        elif op == "h":
            one = (idx & bit(a)) != 0
            new, at = np.unique(np.concatenate([idx & ~bit(a), idx | bit(a)]), return_inverse=True)
            v = np.concatenate([amp, np.where(one, -amp, amp)]) / 2**0.5
            amp = np.bincount(at, v.real, len(new)) + 1j * np.bincount(at, v.imag, len(new))
            keep = abs(amp) > 1e-14
            idx, amp = new[keep], amp[keep]
        else:
            one = (idx & bit(a)) != 0
            amp = amp * np.where(one, np.exp(1j * g[2] * (1 if op == "phase" else 0.5)), 1 if op == "phase" else np.exp(-0.5j * g[2]))
    o = np.argsort(idx)
    return idx[o], amp[o]


def states(name, n, seed=0, tau=0.7):
    """Random state on all group elements (other wires 0) and exp(-i tau H_E) of it: indices on n wires, two amplitude vectors."""
    lab = np.stack(np.meshgrid(*[np.arange(hp.LEVELS[k]) for k in hp.SHAPE[name]], indexing="ij"), -1).reshape(-1, len(hp.SHAPE[name]))
    i = np.zeros(len(lab), np.int64)
    for k, d in zip(hp.SHAPE[name], lab.T):
        i = i * (2 if hp.LEVELS[k] == 2 else 4) + d
    rng = np.random.default_rng(seed)
    v = rng.normal(size=len(lab)) + 1j * rng.normal(size=len(lab))
    v /= np.linalg.norm(v)
    e, B = np.linalg.eigh(hamiltonian(name))
    return i << (n - len(bits(name))), v, B @ (np.exp(-1j * tau * e) * (B.T @ v))


def distance(i, u, j, v):
    """|sum u|i> - sum v|j>|"""
    k, at = np.unique(np.concatenate([i, j]), return_inverse=True)
    w = np.concatenate([u, -v])
    return np.hypot(np.linalg.norm(np.bincount(at, w.real, len(k))), np.linalg.norm(np.bincount(at, w.imag, len(k))))


def numbered(C):
    return [(g[0], C.at[g[1]], g[2]) if g[0] in ("rz", "phase") else (g[0], *(C.at[w] for w in g[1:])) for g in C.g]


def check(name, tau=0.7):
    C, const = kinetic_step(name, tau)
    i, v, want = states(name, len(C.at), tau=tau)
    j, out = sparse_run(numbered(C), len(C.at), i, v)
    return distance(j, out * np.exp(-1j * tau * const), i, want), C


def cost(name):
    """(A, B) of T = A + B log2(1/eps) for the whole step, and the part of it in the tau-dependent rotations."""
    C = Kinetic(name)
    rot, _ = BUILD[name](C)
    t, tof, r = C.counts()
    n = 2 * r + len(rot)
    return (2 * t + 14 * tof + 9.2 * n, 1.15 * n), (9.2 * len(rot), 1.15 * len(rot))


def main() -> None:
    from swiftbot.experiments import lgt_cost
    for name in BUILD:
        err, C = check(name)
        t, tof, rot = C.counts()
        ft = lgt_cost.G[name][4]
        ph = pg.cost(name) if name in pg.QUBITS else pg.cost(pm.compute(name, "phase")) if (name, "phase") in pm.GATES else lgt_cost.G[name][5]
        old = [2 * f + p for f, p in zip(ft, ph)]
        a, b = cost(name)[0]
        assert abs(a - t - 7 * tof - 9.2 * rot) < 1e-6
        print(f"{name:13s} {len(C.at)} qubits, {len(C.g)} gates, error {err:.0e}: {t} T, {tof} Toffolis, {rot} rotations = {a:.0f} + {b:.2f} log2(1/eps); "
              f"published transforms with the grouped phase gate {old[0]:.0f} + {old[1]:.2f}; ratio at 50 bits {(old[0] + 50 * old[1]) / (a + 50 * b):.1f}", flush=True)


if __name__ == "__main__":
    main()
