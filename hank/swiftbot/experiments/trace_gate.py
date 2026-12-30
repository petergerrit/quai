"""Trace gates exp(-i theta Re tr g) for BO, Delta(27), Sigma(36x3), Sigma(72x3), Sigma(216x3) (the others: phase_gate_more.py).

    python -m swiftbot.experiments.trace_gate

SU(3): g = omega^p C^q E^r x with x in SL(2,3) (digits s, t, u, y of hopping.matrices). With p~ = p + q r,
    tr g = tr(x) omega^(p~ + Q_x(q, r)),   Q_x a quadratic form that depends only on the line of (q, r) and on x;
for x = 1 the trace vanishes unless q = r = 0, for x of order 3 unless (q, r) is 0 or on the line fixed by x. The four lines are the points of a plane over
F_2 on which Q8/Z2 acts by translations. So Re tr g is one of 13 numbers, fixed by the order of x and the trit K = p~ + Q_x.
"""
import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import multiply as mu
from swiftbot.experiments import phase_gate as pg

PI = np.pi


class Trace(mu.Multiply):
    def __init__(self, name):
        kn.Kinetic.__init__(self, name)

    def AND(self, a, b, out):
        """new flag out = a and b; a leading '~' negates an input"""
        neg = [w[1:] for w in (a, b) if w[0] == "~"]
        for w in neg: self.x(w)
        self.ccx(a.lstrip("~"), b.lstrip("~"), self.new(out))
        for w in neg: self.x(w)

    def xor(self, out, *terms):
        """out += terms; '1' is the constant"""
        for w in terms: self.x(out) if w == "1" else self.cx(w, out)

    def XOR(self, out, *terms):
        self.xor(self.new(out), *terms)


def su3(C, name):
    keys = hp.SHAPE[name]
    C.nz("q", "r"); C.AND("ql", "rl", "B"); C.cx("rh", "qh")                      # B = [q r != 0], qh = sign of q r
    if "t" not in keys:                                                           # Delta(27)
        C.XOR("k0", "ql", "rl", "B", "1"); C.AND("~ph", "~pl", "p0"); C.AND("k0", "p0", "e")
        return [(-1.5, ("k0",)), (4.5, ("e",))]
    C.plus("p", "B", "qh")
    C.xor("rl", "ql", "B")                                                        # rl = [(q, r) != 0]
    if "u" in keys:                                                               # line of (q, r): two bits xt, B
        C.AND("B", "qh", "xt"); C.xor("xt", "ql", "B", "1")
        C.AND("t", "u", "tu"); C.AND("t", "B", "a1"); C.AND("u", "xt", "a2")
        C.XOR("nz", "t", "u", "tu"); C.XOR("neg", "1", "s", "tu", "a1", "a2")
    else:
        C.XOR("nz", "t"); C.AND("t", "B", "a1"); C.XOR("neg", "1", "s", "a1")
    C.XOR("v", "nz")                                                              # [x is not +-1] for y = 0
    if "y" in keys:
        C.nz("y")
        C.AND("yh", "t", "z1"); C.AND("yh", "u", "z2")                            # line fixed by x: (u + yh t, t + u + yh u)
        C.XOR("d1", "xt", "u", "z1"); C.XOR("d2", "B", "t", "u", "z2")
        C.AND("~d1", "~d2", "off"); C.x("off")                                    # (q, r) not on the fixed line
        C.AND("yh", "v", "o6"); C.xor("o6", "s", "tu")                            # x of order 6 (y != 0)
        C.XOR("w1", "nz", "off", "o6", "1"); C.AND("yl", "w1", "w2"); C.xor("nz", "w2")
        C.XOR("w3", "neg", "yh", "o6"); C.AND("yl", "w3", "w4"); C.xor("neg", "w4")
    C.AND("nz", "rl", "m1"); C.plus("p", "m1", "neg")                             # p = K
    C.AND("~ph", "~pl", "e")
    rot = []
    if "y" in keys:
        C.XOR("cl", "yh", "o6"); C.x("ph"); C.ccx("cl", "ph", "pl"); C.x("ph")    # brings the four families to two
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
    return rot + [(-0.5, ("b1",)), (-1, ("b2",)), (1.5, ("b3",)), (3, ("b4",))]


def bo(C, name):
    """F0: |tr| = 1, W0: 2, F1: sqrt2; sg = sign"""
    C.AND("dl", "b", "A1"); C.AND("dh", "c", "A2"); C.AND("dh", "b", "A3")
    C.AND("b", "c", "N"); C.XOR("S", "b", "c", "N"); C.AND("dl", "S", "M")
    C.XOR("sup", "1", "b", "c", "dh", "A1", "A2"); C.AND("e", "sup", "F1")
    C.XOR("sg", "a", "dl", "dh", "N", "M")                                        # sign for e = 0
    C.XOR("df", "b", "A3", "A2", "N", "M"); C.AND("e", "df", "g"); C.xor("sg", "g")   # e = 1: a + b + dl + dh + A3 + A2
    C.XOR("d", "dl", "dh"); C.AND("~e", "d", "F0"); C.XOR("r0", "e", "F0", "1")
    C.AND("r0", "~S", "W0")
    f = {"F0": 1, "W0": 2, "F1": 2**0.5}
    return [(c, ("sg", k)) for k, c in f.items()] + [(-sum(f.values()), ("sg",))]


NAMES = ["BO", "Delta(27)", "Sigma(36x3)", "Sigma(72x3)", "Sigma(216x3)"]


def compute(name):
    """(wires, gates, rotations, constant) as in phase_gate.circuit"""
    C = Trace(name)
    rot = (bo if name == "BO" else su3)(C, name)
    return list(C.at), C.g, rot, 0


def values(name):
    els, idx = mu.elements(name)
    return np.trace(els, axis1=1, axis2=2).real, idx


def check(name):
    circ = compute(name)
    tr, idx = values(name)
    m = len(kn.bits(name))
    return abs(pg.run(circ, (idx[:, None] >> np.arange(m - 1, -1, -1)) & 1) - tr).max(), circ


def main() -> None:
    from swiftbot.experiments.lgt_cost import G
    for name in NAMES:
        err, circ = check(name)
        a, b = pg.cost(circ)
        x, y = G[name][3]
        print(f"{name:13s} {len(circ[0])} qubits, error {err:.0e}: {2 * sum(g[0] == 'ccx' for g in circ[1])} Toffolis, {len(circ[2])} rotations = {a:.0f} + {b:.2f} log2(1/eps); "
              f"published {x} + {y}; ratio at 53 bits {(x + 53 * y) / (a + 53 * b):.1f}", flush=True)


if __name__ == "__main__":
    main()
