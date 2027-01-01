"""Qutrit-qubit versions of the multiplication, kinetic step, trace gate and staggered hopping term for the SU(3) subgroups.

    python -m swiftbot.experiments.mixed

Register: p, q, r, y on qutrits, s, t, u on qubits; g = omega^p C^q E^r V^(2s+t) X0^u D0^[y] with [y] = 0, 1, -1 for y = 0, 1, 2 (not D0^2: then the
carry of y and the ninth-root phases are polynomials). Generators: hopping.matrices.

Cost model of arXiv:2611.08161: Clifford gates of one qudit, CNOT and the qutrit SUM are free. Counted are T_(3) = zeta^(x^3) (zeta = e^(2 pi i/9); x^3 mod 9 is
0, 1, -1), qubit T, Toffolis (7 T), qubit rotations and the entanglers E: "e23" (qubit exchanges two levels of a qutrit), "e32" (qutrit value flips a qubit).

Three identities make the circuits short:
- (a+b+c)^3 - (a+b-c)^3 - (a-b+c)^3 - (-a+b+c)^3 = 24 a b c, so k += a b takes 4 T_(3);   (a+b)^3 + (a-b)^3 - 2 a^3 = 6 a b^2: 3 T_(3).
- (-1)^c b - b = c b mod 3 for a bit c: multiplying a qutrit by a bit takes one E (a controlled exchange of 1 and 2) and no T_(3).
- On the column index r the matrices are S(a) H S(b) H^dag S(c) with S(a) = omega^(a r^2), without extra phase:
  V: (2, 2, 2), X0: (1, 2, 0), X0 V: (0, 2, 1), D0^[y] = zeta^(2 [y]) S(2 y). Hence no synthesized rotation except those that depend on the time step.
"""
import itertools

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import trace_gate as tg

PI, ZETA = np.pi, np.exp(2j * np.pi / 9)
NAMES = ["Delta(27)", "Delta(54)", "Sigma(36x3)", "Sigma(72x3)", "Sigma(216x3)"]
QUBIT = ("x", "cx", "ccx", "h", "rz", "phase")


class Mixed(tg.Trace):
    def __init__(self, name, two=False):
        self.at, self.dim, self.g = {}, {}, []
        for pre in ("1", "") if two else ("",):
            for k in hp.SHAPE[name]:
                self.new(pre + k, hp.LEVELS[k])
        self.data = list(self.at)

    def new(self, key, d=2):
        self.at[key], self.dim[key] = len(self.at), d
        return key

    # free qutrit gates
    def neg(self, a): self.add("neg", a)
    def sum(self, a, b, k=1): self.add("sum", a, b, k % 3)                        # b += k a
    def f(self, a, s=1): self.add("f3", a, s)                                     # |x> -> sum_y omega^(s x y) |y> / sqrt 3
    def z3(self, a, k): self.add("z3", a, k % 3)                                  # omega^(k x)

    # counted
    def t3(self, a, s): self.add("t3", a, s)                                      # zeta^(s [x])
    def e23(self, c, a, i, j): self.add("e23", c, a, i, j)
    def e32(self, a, v, c): self.add("e32", a, v, c)

    def cneg(self, c, a): self.e23(c, a, 1, 2)

    def flag(self, a, v, out):
        self.e32(a, v, out if out in self.at else self.new(out))

    def abc(self, a, b, c, e):
        """omega^(e a b c), e = 1 or 2"""
        s = 1 if e % 3 == 2 else -1
        self.sum(a, c); self.sum(b, c); self.t3(c, s)
        self.sum(b, c); self.t3(c, -s)                                            # c + a - b
        self.sum(a, c); self.t3(c, s)                                             # c - a - b = -(a + b - c)
        self.sum(b, c, 2); self.t3(c, -s)                                         # c - a + b
        self.sum(a, c); self.sum(b, c, 2)

    def mul(self, a, b, k, e=1):
        """k += e a b"""
        self.f(k); self.abc(a, b, k, e); self.f(k, -1)

    def quad(self, a, r):
        """omega^(2 a r^2) without its factor zeta^(-2 [a]): two T_(3); see lone()"""
        self.sum(a, r); self.t3(r, 1)
        self.sum(a, r); self.t3(r, -1)                                            # r - a = -(a - r)
        self.sum(a, r)

    def lone(self, a, n):
        """zeta^(n [a]) with at most one T_(3)"""
        m = (n + 1) % 3 - 1
        if m: self.t3(a, m)
        self.z3(a, (n - m) // 3)

    def bitmul(self, c, a, b):
        """clean qutrit b = c a for a bit c"""
        if b not in self.at: self.new(b, 3)
        self.sum(a, b); self.cneg(c, b); self.sum(a, b, -1)

    def undo(self, k):
        self.g += dagger(self.g[k[0]:k[1]])

    def tally(self):
        t, tof, rot = self.counts()
        n = lambda x: sum(g[0] == x for g in self.g)
        return dict(T3=n("t3"), T=t + 7 * tof, rot=rot, E=n("e23") + n("e32"))


def dagger(gates):
    out = []
    for g in gates[::-1]:
        if g[0] in ("rz", "phase", "f3", "t3"): g = (*g[:2], -g[2])
        elif g[0] == "sum": g = (*g[:3], -g[3] % 3)
        elif g[0] == "z3": g = (*g[:2], -g[2] % 3)
        out.append(g)
    return out


# ---------------------------------------------------------------- multiplication

def y_flags(C, y):
    """qubits Yh = [y = 2], Yl = [y != 0]"""
    C.flag(y, 2, "Yh"); C.flag(y, 0, "Yl"); C.x("Yl")


def cycle(C):
    """(t, u) -> (t + u, t), s -> s + t applied y times, from the flags of y_flags (Yh complemented: the inverse)"""
    C.cswap("Yh", "t", "u"); C.ccx("Yl", "t", "s"); C.ccx("Yl", "u", "t"); C.ccx("Yl", "t", "u"); C.cswap("Yh", "t", "u")


def left_v(C, t, s=None):
    """(q, r) -> (-r, q) for t, then a sign for s: exchanges of 1 and 2 only"""
    if s:
        C.cneg(s, "q"); C.cx(s, t); C.cneg(t, "r"); C.cx(s, t)
    else:
        C.cneg(t, "r")
    C.sum("r", "q", -1); C.neg("r"); C.sum("q", "r")                              # q - r and q + r: the swap is a sign of the first
    C.cneg(t, "q")
    C.sum("q", "r", -1); C.neg("r"); C.sum("r", "q")


def multiply(name):
    """|g>|h> -> |g>|g h>; the wires of g carry the prefix 1"""
    C, keys = Mixed(name, True), hp.SHAPE[name]
    lin = "t" in keys                                                             # p + q r is invariant under the SL(2,3) part
    if lin: C.mul("q", "r", "p")
    if "y" in keys:
        C.mul("1y", "r", "q", 2)
        k = len(C.g); y_flags(C, "1y"); C.x("Yh"); k = k, len(C.g)
        cycle(C); C.undo(k)
        C.new("a", 3)
        k = len(C.g); C.mul("1y", "y", "a"); k = k, len(C.g)                      # [Y] + [y] = [Y + y] - 3 Y y (Y + y), D0^3 = omega^2
        C.sum("1y", "y"); C.mul("a", "y", "p"); C.sum("1y", "y", -1)
        C.undo(k); C.sum("1y", "y")
    if "u" in keys:
        C.sum("r", "q"); left_v(C, "1u"); C.sum("r", "q", -1)
        C.cx("t", "u"); C.ccx("1u", "u", "s"); C.cx("t", "u"); C.cx("1u", "u")
    if lin:
        left_v(C, "1t", "1s"); C.cx("1s", "s"); C.ccx("1t", "t", "s"); C.cx("1t", "t")
        C.sum("r", "1r", -1); C.mul("1r", "q", "p"); C.sum("r", "1r")             # back to p, together with E^R C^q = omega^(R q) C^q E^R
    else:
        if "s" in keys: C.cneg("1s", "q"); C.cneg("1s", "r"); C.cx("1s", "s")
        C.mul("1r", "q", "p")
    for k in "rqp": C.sum("1" + k, k)
    return C


# ---------------------------------------------------------------- kinetic step

def column(C, keys, helpers=None):
    """p, q transformed; r = column index for p != 0, on which the rest acts as its 3x3 matrix; then r in the Fourier basis. helpers: with u, that many helper qutrits instead of 6 or 7 (sign_sums.py)"""
    C.f("p"); C.f("q"); C.mul("p", "q", "r")
    C.flag("p", 0, "pl"); C.x("pl")
    if "s" in keys:                                                               # V^2 = -(1 <-> 2)
        if "u" in keys: C.ccx("t", "u", "s")                                      # V X0 = V^2 X0 V; undone below
        if "y" in keys:
            C.ccx("s", "pl", C.new("G")); C.z("G"); C.cneg("G", "r"); C.ccx("s", "pl", "G")
        else:
            C.cz("s", "pl"); C.cneg("s", "r")
        if "u" in keys: C.ccx("t", "u", "s")
    if helpers and "u" in keys:
        from swiftbot.experiments import sign_sums
        sign_sums.column(C, helpers, "y" in keys)
    elif "t" in keys:
        k = len(C.g)
        C.bitmul("t", "p", "m1")
        if "u" in keys:
            C.bitmul("u", "p", "m2"); C.bitmul("u", "m1", "m3")                   # m1, m2, m3 = p t, p u, p t u
            if "y" in keys: C.mul("p", "y", C.new("m4", 3))
            # coefficients / 2 of the three quadratic phases: t - u... = t + 2 u, t + u - t u, t + t u (+ y)
            for w, terms in (("c1", {"m1": 1, "m2": 2}), ("c2", {"m1": 1, "m2": 1, "m3": 2}), ("c3", {"m1": 1, "m3": 1, "m4": 1})):
                C.new(w, 3)
                for x, v in terms.items():
                    if x in C.at: C.sum(x, w, v)
            c = ["c1", "c2", "c3"]
        else:
            c = ["m1"] * 3
        k = k, len(C.g)
        C.quad(c[0], "r"); C.f("r"); C.quad(c[1], "r"); C.f("r", -1); C.quad(c[2], "r")
        if "u" in keys:
            for w in c: C.lone(w, -2)
        else:
            C.lone("m1", -6)
        if "y" in keys: C.lone("m4", 2)
        C.undo(k)
    C.f("r")


def zero_flag(C):
    """D = [p = q = r = 0]"""
    C.flag("q", 0, "q0"); C.flag("r", 0, "r0"); C.ccx("q0", "r0", C.new("QR"))
    C.x("pl"); C.ccx("pl", "QR", C.new("D")); C.x("pl")


def quotient(C):
    """Sigma(216x3): irreps of SL(2,3) on s, t, u, y for p != 0 and p = q = r = 0; a character of Z3 for the other states with p = 0."""
    C.flag("q", 2, "qh"); C.cx("q0", C.new("ql")); C.x("ql")
    C.flag("r", 2, "rh"); C.cx("r0", C.new("rl")); C.x("rl")
    C.cx("pl", C.new("K")); C.cx("D", "K"); C.x("K")                              # p = 0, (q, r) != 0
    for k in ("T1", "T2", "T3", "Uk", "Tk", "Sk", "w"): C.new(k)

    def compute():                                                                # Q8 element that takes (0, 1) to (q, r)
        C.ccx("ql", "rl", "T1"); C.x("w"); C.cx("qh", "w"); C.cx("rh", "w"); C.ccx("T1", "w", "T2"); C.cx("ql", "T2")
        C.ccx("rl", "qh", "T3"); C.cx("w", "T3"); C.x("T3"); C.x("pl")
    C.both(compute, lambda: (C.ccx("T1", "pl", "Uk"), C.ccx("T2", "pl", "Tk"), C.ccx("T3", "pl", "Sk")))
    C.cx("u", "t"); C.ccx("Uk", "t", "s"); C.cx("u", "t"); C.ccx("Tk", "t", "s")
    C.cx("Sk", "s"); C.cx("Tk", "t"); C.cx("Uk", "u")
    k = len(C.g); y_flags(C, "y"); k = k, len(C.g)
    cycle(C)
    C.h("s"); C.cphase("s", "t", PI / 2); C.h("t"); C.cz("t", "u"); C.cz("s", "u"); C.cx("t", "u")
    C.x("s"); C.ch("s", "u"); C.x("s")
    for w in ("f1", "f2", "f3"): C.new(w)

    def act():
        C.cphase("f2", "t", PI / 2); C.cx("f1", "f2"); C.ch("f2", "t"); C.cx("f1", "f2"); C.cphase("f1", "t", -PI / 2)
        C.phase("f1", 3 * PI / 4); C.phase("f2", -3 * PI / 4)
    C.x("K"); C.cx("Yh", "Yl")
    C.both(lambda: (C.ccx("s", "K", "f3"), C.ccx("f3", "Yl", "f1"), C.ccx("f3", "Yh", "f2")), act)
    C.x("K"); C.cx("Yh", "Yl"); C.undo(k)
    C.f("y")
    C.flag("p", 2, "ph"); C.cneg("ph", "y")                                       # complex conjugate for p = 2
    C.flag("y", 0, "Ya"); C.flag("y", 1, "yl"); C.flag("y", 2, "yh")
    for k in ("F1", "X", "h1", "h2", "h0", "Fa", "Sa", "a24", "b12", "c6", "d3", "e12", "e6"): C.new(k)
    C.zero("t", "u", "tu0"); C.x("s"); C.ccx("tu0", "s", "F1"); C.x("s")
    C.cx("s", "F1"); C.ccx("F1", "pl", "X"); C.cx("s", "F1")
    C.ccx("X", "yl", "h1"); C.ccx("X", "yh", "h2")
    for k in ("X", "h1", "h2"): C.cx(k, "h0")
    C.ccx("F1", "D", "Fa"); C.ccx("s", "D", "Sa")
    C.ccx("Fa", "Ya", "a24"); C.ccx("Sa", "Ya", "e12"); C.ccx("K", "Ya", "e6")
    for k in ("Fa", "a24", "e12"): C.cx(k, "b12")
    for k in ("Sa", "e12", "e6"): C.cx(k, "c6")
    for k in ("K", "e6"): C.cx(k, "d3")


ORDER = (0, 1, 2)                                                                 # which character of y belongs to which a_i


def build(name, helpers=None):
    """(circuit of U, tau-dependent rotations, constant) as in kinetic.BUILD; helpers: see column"""
    C, keys = Mixed(name), hp.SHAPE[name]
    column(C, keys, helpers); zero_flag(C)
    if name == "Delta(27)":
        C.x("pl")
        return C, [(3, ("pl",)), (-27, ("D",))], 24
    if name == "Sigma(216x3)":
        quotient(C)
        a = [-8 * 3**0.5 * np.cos(PI * (12 * i - 1) / 18) for i in range(3)]
        return C, ([(a[j] / 4, ("h%d" % i,)) for i, j in enumerate(ORDER)] + [(3 * a[j] / 4, ("s", "h%d" % i)) for i, j in enumerate(ORDER)]
                   + [(-24, ("a24",)), (12, ("b12",)), (-6, ("c6",)), (3, ("d3",))]), 24
    for k in "stu":
        if k in keys: C.h(k)
    if name == "Delta(54)":
        C.cx("D", "pl"); C.ccx("pl", "s", C.new("B")); C.cx("D", "pl")
        return C, [(-3, ("pl", "B")), (21, ("B",)), (-18, ("D", "B"))], 18
    kn.even_flags(C)
    if name == "Sigma(36x3)":
        C.cx("E", "A"); C.ccx("A", "t", C.new("B")); C.cx("E", "A")
        return C, [(-6, ("A", "B")), (24, ("B",)), (-18, ("E", "B"))], 18
    C.zero("t", "u", "T")
    C.cx("E", "A"); C.ccx("A", "T", C.new("B")); C.cx("E", "A")
    return C, [(12, ("A",)), (-6, ("A", "B")), (-48, ("B",)), (18, ("E", "B"))], 54


def sandwich(C, rot, tau):
    """U, phases e^(-i tau a [parity of the wires]), U^dag"""
    U = list(C.g)
    for a, ws in rot:
        for w in ws[:-1]: C.cx(w, ws[-1])
        C.phase(ws[-1], -a * tau)
        for w in ws[:-1]: C.cx(w, ws[-1])
    C.g += dagger(U)
    return C


def kinetic_step(name, tau):
    C, rot, const = build(name)
    return sandwich(C, rot, tau), const


# ---------------------------------------------------------------- trace gate

def trace(name):
    """(circuit of the flags, rotations): sum of the angles = Re tr g; the network of trace_gate.su3 with p kept on its qutrit"""
    C, keys = Mixed(name), hp.SHAPE[name]
    if "t" not in keys and "s" not in keys:
        C.flag("q", 0, "q0"); C.flag("r", 0, "r0"); C.AND("q0", "r0", "k0"); C.flag("p", 0, "p0"); C.AND("k0", "p0", "e")
        return C, [(-1.5, ("k0",)), (4.5, ("e",))]
    if "t" not in keys:                                                           # Delta(54): 3 omega^p for s = q = r = 0, -omega^(p + q r) for s = 1
        C.flag("q", 0, "q0"); C.flag("r", 0, "r0"); C.mul("q", "r", "p"); C.flag("p", 0, "p0")
        C.AND("q0", "r0", "m"); C.AND("~s", "m", "k0"); C.AND("k0", "p0", "e"); C.AND("s", "p0", "f")
        return C, [(-1.5, ("k0",)), (4.5, ("e",)), (0.5, ("s",)), (-1.5, ("f",))]
    C.mul("q", "r", "p")
    for k in "qr":
        C.flag(k, 0, k + "l"); C.x(k + "l"); C.flag(k, 2, k + "h")
    C.AND("ql", "rl", "B"); C.cx("rh", "qh"); C.xor("rl", "ql", "B")              # as in trace_gate.su3
    if "u" in keys:
        C.AND("B", "qh", "xt"); C.xor("xt", "ql", "B", "1")
        C.AND("t", "u", "tu"); C.AND("t", "B", "a1"); C.AND("u", "xt", "a2")
        C.XOR("nz", "t", "u", "tu"); C.XOR("neg", "1", "s", "tu", "a1", "a2")
    else:
        C.XOR("nz", "t"); C.AND("t", "B", "a1"); C.XOR("neg", "1", "s", "a1")
    C.XOR("v", "nz")
    if "y" in keys:
        C.flag("y", 2, "yh"); C.flag("y", 0, "yl"); C.x("yl")
        C.AND("yh", "t", "z1"); C.AND("yh", "u", "z2")
        C.XOR("d1", "xt", "u", "z1"); C.XOR("d2", "B", "t", "u", "z2")
        C.AND("~d1", "~d2", "off"); C.x("off")
        C.AND("yh", "v", "o6"); C.xor("o6", "s", "tu")
        C.XOR("w1", "nz", "off", "o6", "1"); C.AND("yl", "w1", "w2"); C.xor("nz", "w2")
        C.XOR("w3", "neg", "yh", "o6"); C.AND("yl", "w3", "w4"); C.xor("neg", "w4")
    C.AND("nz", "rl", "m1")
    C.cneg("neg", "p"); C.e23("m1", "p", 1, 2); C.e23("m1", "p", 0, 1); C.cneg("neg", "p")   # p += m1 (-1)^neg
    C.flag("p", 0, "e")
    rot = []
    if "y" in keys:
        C.cneg("yh", "p"); C.e23("o6", "p", 0, 1)                                 # four families to two; D0^-1 instead of D0^2 included
        C.flag("p", 1, "pl"); C.flag("p", 2, "ph")
        C.AND("yl", "o6", "T6"); C.AND("rl", "off", "gone"); C.XOR("o3", "yl", "T6"); C.AND("o3", "~gone", "T3")
        for f, amp, a0 in (("T3", 3**0.5, 10), ("T6", 1, 20)):
            C.AND(f, "pl", f + "2"); C.AND(f, "ph", f + "1"); C.XOR(f + "0", f, f + "1", f + "2")
            rot += [(amp * np.cos((a0 + 120 * j) * PI / 180), (f + str(j),)) for j in range(3)]
        C.AND("~v", "~yl", "one"); C.XOR("T4", "yl", "one", "1")
    else:
        C.XOR("one", "v", "1"); C.XOR("T4", "v")
    C.AND("one", "s", "T2"); C.XOR("plus", "one", "T2"); C.AND("plus", "~rl", "T1")
    C.AND("T1", "e", "b4"); C.XOR("b1", "T4", "T1", "b4"); C.XOR("b2", "T2", "T1", "b4")
    C.XOR("both", "T4", "T2"); C.AND("both", "e", "b3"); C.xor("b3", "T2")
    return C, rot + [(-0.5, ("b1",)), (-1, ("b2",)), (1.5, ("b3",)), (3, ("b4",))]


def trace_step(name, theta):
    """exp(-i theta Re tr g)"""
    return sandwich(*trace(name), theta)


# ---------------------------------------------------------------- hopping term

def linear(C, a, m):
    """omega^(a n) for a qutrit a and the occupation n of mode m"""
    C.z3(a, -1); C.cneg(m, a); C.z3(a, 1); C.cneg(m, a)


def group_element(C, name, n):
    """R(g) on the colour modes n, rightmost factor first, for Delta(27) and Delta(54): the mode bits stay qubits"""
    for k in hp.SHAPE[name][::-1]:
        if k == "s":
            C.cfswap("s", n[1], n[2])
            for m in n: C.cz("s", m)
        elif k == "r":
            j = len(C.g); C.flag("r", 0, "Rl"); C.x("Rl"); C.flag("r", 2, "Rh"); j = j, len(C.g)
            C.cx("Rh", "Rl"); C.cfswap("Rl", n[0], n[1])
            C.cx("Rh", "Rl"); C.cfswap("Rl", n[1], n[2])
            C.cfswap("Rh", n[0], n[1]); C.undo(j)
    linear(C, "p", n[0])                                                          # omega^(p N + q (n1 + 2 n2))
    C.sum("q", "p"); linear(C, "p", n[1]); C.sum("q", "p"); linear(C, "p", n[2]); C.sum("q", "p")


def pack(C, n):
    """mode bits n -> qutrits k = particle number mod 3 and c, bits 0; entanglers only. c: colour for one particle, minus the missing colour for two, 0 or 1 for none or three"""
    def plus(b, w): C.e23(b, w, 1, 2); C.e23(b, w, 0, 1)
    C.e23(n[0], "k", 0, 1); plus(n[1], "k"); plus(n[2], "k")
    f = "Kf" if "Kf" in C.at else C.new("Kf")
    C.e32("k", 1, f)                                                              # [k = 1], used five times
    C.e23(n[1], "c", 0, 1)                                                        # c = n1 - (n0 xor n1 xor [k = 1])
    C.cx(n[1], n[0]); C.cx(f, n[0])
    C.e23(n[0], "c", 0, 1); C.e23(n[0], "c", 1, 2)
    C.cx(f, n[0]); C.cx(n[1], n[0])
    for m, v in zip(n, (0, 2, 1)):                                                # n_i = 1 xor [k = 1] xor [c + v k = 0]
        C.sum("k", "c", v); C.x(m); C.cx(f, m); C.e32("c", 0, m); C.sum("k", "c", -v)
    C.e32("k", 1, f)


def packed_element(C, name, n):
    """R(g) as group_element, for the groups with t: no rotation. The colour index is moved to a qutrit, where V and X0 are products of quadratic phases."""
    keys = hp.SHAPE[name]
    for w in "kc":
        if w not in C.at: C.new(w, 3)
    C.cfswap("s", n[1], n[2])                                                     # V^2
    for m in n: C.cz("s", m)
    C.cz(n[0], n[2])                                                              # order n + 1, n + 2 of two particles
    j = len(C.g); pack(C, n); j = j, len(C.g)
    i = len(C.g)
    C.bitmul("t", "k", "m1")
    if "u" in keys:
        C.bitmul("u", "k", "m2"); C.bitmul("u", "m1", "m3")
        if "y" in keys: C.mul("k", "y", "m4" if "m4" in C.at else C.new("m4", 3))
        # half the coefficients of V^t X0^u, first applied first: V (1, 1, 1), X0 (0, 1, 2), V X0 (0, 2, 1); D0^[y] adds y to the first
        for w, terms in (("c1", {"m1": 1, "m3": 2, "m4": 1}), ("c2", {"m1": 1, "m2": 1}), ("c3", {"m1": 1, "m2": 2, "m3": 1})):
            if w not in C.at: C.new(w, 3)
            for x, v in terms.items():
                if x in C.at: C.sum(x, w, v)
        co = ["c1", "c2", "c3"]
    else:
        co = ["m1"] * 3
    i = i, len(C.g)
    C.quad(co[0], "c"); C.f("c", -1); C.quad(co[1], "c"); C.f("c"); C.quad(co[2], "c")
    if "u" in keys:
        for w in co: C.lone(w, -2)
    else: C.lone("m1", -6)
    if "y" in keys: C.lone("m4", 2)
    C.undo(i)
    C.mul("k", "r", "c", 2)                                                       # E^r
    C.f("k"); C.sum("p", "k", -1); C.f("k", -1)                                   # omega^(p N)
    C.undo(j)
    C.cz(n[0], n[2])
    linear(C, "q", n[1]); C.neg("q"); linear(C, "q", n[2]); C.neg("q")            # C^q


def hopping_step(name, theta):
    """exp(-i theta (psi1^dag U(g) psi2 + h.c.)), register and two sites"""
    C = Mixed(name)
    f1, f2 = [[C.new(x + str(i)) for i in range(3)] for x in ("fa", "fb")]
    (packed_element if "t" in C.data else group_element)(C, name, f2)
    R = list(C.g)
    for i in range(3):
        for p in "XY":
            C.pauli([(f1[i], p)] + [(w, "Z") for w in (f1 + f2)[i + 1:3 + i]] + [(f2[i], p)], theta)
    C.g += dagger(R)
    return C, f1 + f2


def check_hopping(name, theta=0.37, C=None):
    D, modes = hopping_step(name, theta)
    C = C or D
    els, lab = elements(name)
    a, rng = hp.fock(6), np.random.default_rng(0)
    v = rng.normal(size=(len(els), 64)) + 1j * rng.normal(size=(len(els), 64))
    v /= np.linalg.norm(v)
    want = np.empty_like(v)
    pair = np.array([[a[i].T @ a[3 + j] for j in range(3)] for i in range(3)])
    for k, U in enumerate(els):
        H = np.einsum("ij,ijab->ab", U, pair)
        w, e = np.linalg.eigh(H + H.conj().T)
        want[k] = (e * np.exp(-1j * theta * w)) @ (e.conj().T @ v[k])
    st = strides(C)
    occ = sum((np.arange(64) >> (5 - i) & 1) * st[m] for i, m in enumerate(modes))
    i = (index(C, lab)[:, None] + occ[None]).reshape(-1)
    j, out = run(C.g, C, i, v.reshape(-1))
    return kn.distance(j, out, i, want.reshape(-1)), C


# ---------------------------------------------------------------- files

STEPS = {"multiply": (lambda n, x: multiply(n), "", "|g>|h> -> |g>|g h>; reversed: |g>|h> -> |g>|g^-1 h>"),
         "kinetic": (lambda n, x: kinetic_step(n, x)[0], "tau", "exp(-i tau H_E), H_E = sum over gamma in Gamma of (1 - R(gamma)), up to a global phase"),
         "trace": (trace_step, "theta", "exp(-i theta Re tr U(g))"),
         "hopping": (lambda n, x: hopping_step(n, x)[0], "theta", "exp(-i theta (psi1^dag U(g) psi2 + h.c.)); fa = psi1, fb = psi2, Jordan-Wigner in wire order")}


def text(kind, name, build=None):
    """Plain gate list; angles are 'fixed + slope * parameter' and stored as two numbers. build(name, parameter): another circuit for the same gate"""
    own_build, par, what = STEPS[kind]
    build = build or own_build
    A, B = build(name, 1.0), build(name, 2.0)
    own = set(A.data) | {w for w in A.at if w[:2] in ("fa", "fb")}
    n = A.tally()
    out = [f"# {name} {kind}: {what}", f"# {n['T3']} T_(3), {n['T']} T (Toffoli = 7 T), {n['rot']} rotations, {n['E']} mixed entanglers", f"parameter {par or '-'}"]
    out += [f"wire {w} {A.dim[w]} {'data' if w in own else 'ancilla'}" for w in A.at]
    for g, h in zip(A.g, B.g, strict=True):
        if g[0] in ("rz", "phase"):
            slope = h[2] - g[2]
            slope = slope if abs(slope) > 1e-9 else 0.0
            fixed = g[2] - slope
            out.append(f"{g[0]} {g[1]} {fixed if abs(fixed) > 1e-9 else 0.0:.17g} {slope:.17g}")
        else:
            assert g == h
            out.append(" ".join(map(str, g)))
    return "\n".join(out) + "\n"


def read(path, x):
    """circuit from a file, with the parameter set to x"""
    C = Mixed.__new__(Mixed)
    C.at, C.dim, C.g, C.data = {}, {}, [], []
    for line in open(path):
        w = line.split()
        if w[0] in ("#", "parameter"): continue
        if w[0] == "wire":
            C.new(w[1], int(w[2]))
            if w[3] == "data" and w[1][:2] not in ("fa", "fb"): C.data.append(w[1])
        elif w[0] in ("rz", "phase"): C.g.append((w[0], w[1], float(w[2]) + x * float(w[3])))
        else: C.g.append((w[0], *(int(a) if a.lstrip("-").isdigit() else a for a in w[1:])))
    return C


def write(folder="circuits/mixed"):
    """write all files, read them back and run the checks on what was read"""
    import pathlib
    for kind in STEPS:
        (pathlib.Path(folder) / kind).mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            path = pathlib.Path(folder) / kind / f"{kind}_{name.lower().replace('(', '').replace(')', '')}.txt"
            path.write_text(text(kind, name))
            yield kind, name, path


# ---------------------------------------------------------------- simulation

def strides(C):
    s, out = 1, {}
    for w in reversed(list(C.at)):
        out[w] = s; s *= C.dim[w]
    assert s < 2**63
    return out


def run(gates, C, idx, amp, see=None):
    """gates on the state sum amp |idx>; idx in mixed radix, last wire fastest. see(get) is called before every gate and at the end"""
    st, dim = strides(C), C.dim
    get = lambda w: idx // st[w] % dim[w]

    def put(w, new):
        return idx + (new - get(w)) * st[w]

    def fourier(w, m):
        nonlocal idx, amp
        d, x = dim[w], get(w)
        base = idx - x * st[w]
        new, at = np.unique(np.concatenate([base + y * st[w] for y in range(d)]), return_inverse=True)
        v = np.concatenate([amp * m[y, x] for y in range(d)])
        amp = np.bincount(at, v.real, len(new)) + 1j * np.bincount(at, v.imag, len(new))
        keep = abs(amp) > 1e-14
        idx, amp = new[keep], amp[keep]
    for g in gates:
        if see: see(get)
        op, a = g[0], g[1]
        if op in ("x", "cx", "ccx"):
            on = np.ones(len(idx), bool)
            for w in g[1:-1]: on &= get(w) == 1
            idx = np.where(on, put(g[-1], 1 - get(g[-1])), idx)
        elif op == "h": fourier(a, np.array([[1, 1], [1, -1]]) / 2**0.5)
        elif op == "f3": fourier(a, np.array([[ZETA**(3 * g[2] * x * y) for x in range(3)] for y in range(3)]) / 3**0.5)
        elif op == "phase": amp = amp * np.where(get(a) == 1, np.exp(1j * g[2]), 1)
        elif op == "rz": amp = amp * np.exp(1j * g[2] * (get(a) - 0.5))
        elif op == "z3": amp = amp * ZETA**(3 * g[2] * get(a))
        elif op == "t3": amp = amp * ZETA**(g[2] * np.array([0, 1, -1])[get(a)])
        elif op == "neg": idx = put(a, -get(a) % 3)
        elif op == "sum": idx = put(g[2], (get(g[2]) + g[3] * get(a)) % 3)
        elif op == "e23":
            x, i, j = get(g[2]), g[3], g[4]
            idx = np.where(get(a) == 1, put(g[2], np.where(x == i, j, np.where(x == j, i, x))), idx)
        elif op == "e32": idx = np.where(get(a) == g[2], put(g[3], 1 - get(g[3])), idx)
        else: raise ValueError(op)
    if see: see(get)
    o = np.argsort(idx)
    return idx[o], amp[o]


def elements(name):
    """matrices and digits of all elements"""
    M, keys = hp.matrices(), hp.SHAPE[name]
    lab = list(itertools.product(*(range(hp.LEVELS[k]) for k in keys)))
    p = lambda k, d: np.linalg.matrix_power(M[k], -1 if k == "y" and d == 2 else d)
    return np.array([np.linalg.multi_dot([np.eye(3)] + [p(k, d) for k, d in zip(keys, x)]) for x in lab]), np.array(lab)


def index(C, digits, prefix=""):
    st = strides(C)
    keys = [w for w in C.data if w.startswith("1") == bool(prefix)]
    return sum(digits[:, i] * st[w] for i, w in enumerate(keys))


def nearest(A, els):
    ov = np.abs(A.reshape(len(A), 9) @ els.reshape(len(els), 9).conj().T - 3)
    assert ov.min(1).max() < 1e-9
    return ov.argmin(1)


def check_multiply(name, pairs=200000, C=None):
    """(wrong pairs, tested pairs, circuit); all pairs where there are at most 'pairs' of them, else a random sample. Phases are checked too."""
    C = C or multiply(name)
    els, lab = elements(name)
    n = len(els)
    i, j = np.divmod(np.arange(n * n), n)
    if n * n > pairs:
        k = np.random.default_rng(0).choice(n * n, pairs, replace=False); i, j = i[k], j[k]
    k = np.concatenate([nearest(els[a] @ els[b], els) for a, b in zip(np.array_split(i, 40), np.array_split(j, 40))])
    start, want = (index(C, lab[i], "1") + index(C, lab[x]) for x in (j, k))
    rng = np.random.default_rng(1)
    v = np.exp(2j * PI * rng.random(len(i)))
    x, amp = run(C.g, C, start, v)
    o = np.argsort(want)
    if len(x) != len(o): return len(i), len(i), C
    return int(((x != want[o]) | (abs(amp - v[o]) > 1e-9)).sum()), len(i), C


def hamiltonian(name):
    return hamiltonian_of(elements(name)[0])


def hamiltonian_of(els):
    tr = np.trace(els, axis1=1, axis2=2).real
    gamma = np.flatnonzero(abs(tr - max(tr[tr < 2.99])) < 1e-9)
    H = len(gamma) * np.eye(len(els))
    for i in gamma: H[nearest(els @ els[i], els), np.arange(len(els))] -= 1
    return H


def check_diagonal(name, what, tau=0.7, C=None):
    """state error of the kinetic step or the trace gate on a random superposition of all group elements"""
    els, lab = elements(name)
    rng = np.random.default_rng(3)
    v = rng.normal(size=len(els)) + 1j * rng.normal(size=len(els))
    v /= np.linalg.norm(v)
    if what == "kinetic":
        D, const = kinetic_step(name, tau)
        C = C or D
        e, B = np.linalg.eigh(hamiltonian(name))
        want = B @ (np.exp(-1j * tau * (e - const)) * (B.conj().T @ v))
    else:
        C = C or trace_step(name, tau)
        want = v * np.exp(-1j * tau * np.trace(els, axis1=1, axis2=2).real)
    i = index(C, lab)
    j, out = run(C.g, C, i, v)
    return kn.distance(j, out, i, want), C


def check(kind, name, C=None):
    """(error, circuit); for the multiplication the fraction of wrong pairs"""
    if kind == "multiply":
        bad, n, C = check_multiply(name, C=C)
        return bad / n, C
    return check_hopping(name, C=C) if kind == "hopping" else check_diagonal(name, kind, C=C)


def main() -> None:
    for kind, name, path in write():
        err, C = check(kind, name, read(path, 0.37 if kind == "hopping" else 0.7))
        q3 = sum(d == 3 for d in C.dim.values())
        print(f"{kind:8s} {name:13s} error {err:.0e}; {C.tally()}; {q3} qutrits, {len(C.dim) - q3} qubits", flush=True)


if __name__ == "__main__":
    main()
