"""Group multiplication |g>|h> -> |g>|g h>, digit by digit, and with it a plaquette without inversion gates.

    python -m swiftbot.experiments.multiply

g is an ordered product of generators (hopping.matrices), so g h is built by left multiplication of h with one generator power after the other, rightmost
digit of g first. On h = omega^p C^q E^r x (x in SL(2,3)): V: (q, r) -> (-r, q), p -> p - q r; D0: q -> q + 2 r, p -> p + r^2; both act on the digits
of x by the group law of Q8 and its order-3 automorphism, which is linear in the bits.

The reversed circuit is |g>|h> -> |g>|g^-1 h>. Hence Re tr(g1 g2 g3^-1 g4^-1) = Re tr((g4 g3)^-1 g1 g2) takes g3 <- g4 g3, g2 <- g1 g2, g2 <- g3^-1 g2:
three multiplications, three more to undo them, no inversion. A closed loop of n links takes 2 (n - 1) multiplications.
"""
import itertools

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import kinetic as kn


class Multiply(kn.Kinetic):
    """wires of g carry the prefix 1"""

    def __init__(self, name):
        super().__init__(name)
        own = list(self.at)
        self.at = {w: i for i, w in enumerate(["1" + w for w in own] + own)}
        self.data = list(self.at)

    def swaps(self, c, *pairs):
        for a, b in pairs: self.cswap(c, a, b)

    def plus(self, k, M, S):
        """trit k += M (-1)^S; S is ignored if M = 0. Three Toffolis."""
        h, l = k + "h", k + "l"
        self.cx(M, S); self.cswap(S, h, l); self.cx(M, S)
        self.x(h); self.ccx(M, h, l); self.x(h)
        self.cswap(S, h, l)

    def step(self, k, M, up):
        """trit k += M or k -= M. Two Toffolis."""
        h, l = k + "h", k + "l"
        shift = lambda: (self.x(h), self.ccx(M, h, l), self.x(h))
        if up:
            self.cswap(M, h, l); shift()
        else:
            shift(); self.cswap(M, h, l)

    def nz(self, *ks):
        for k in ks: self.cx(k + "h", k + "l")

    def tmp(self, *names):
        for k in names:
            if k not in self.at: self.new(k)


def cycle(C, y, s, t, u, inverse=False):
    """(t, u) -> (t + u, t), s -> s + t applied y times (inverse: -y times), y a trit"""
    h, l = y + "h", y + "l"

    def act():
        C.cswap(h, t, u); C.ccx(l, t, s); C.ccx(l, u, t); C.ccx(l, t, u); C.cswap(h, t, u)
    C.both(lambda: (C.nz(y), C.x(h)) if inverse else C.nz(y), act)


def bilinear(C, k, a, b, minus, control=None):
    """trit k += -+ a b (a, b trits), with an optional control"""
    C.tmp("m", "n")
    flag = "m" if control is None else "n"

    def setup():
        C.nz(a, b); C.ccx(a + "l", b + "l", "m")
        if control: C.ccx("m", control, "n")
        C.cx(a + "h", b + "h")
        if minus: C.x(b + "h")
    C.both(setup, lambda: C.plus(k, flag, b + "h"))


def left_d(C):
    C.tmp("m", "carry")

    def setup():
        C.nz("1y", "r"); C.ccx("1yl", "rl", "m")
    C.both(setup, lambda: (C.plus("p", "m", "1yh"), C.x("1yh"), C.cx("rh", "1yh"), C.plus("q", "m", "1yh"), C.cx("rh", "1yh"), C.x("1yh")))
    cycle(C, "1y", "s", "t", "u", True)                                           # D^y x D^-y
    # y + y' >= 3: D0^3 = omega^2
    C.both(lambda: (C.cx("yl", "yh"), C.ccx("1yh", "yh", "carry"), C.cx("yl", "yh"), C.ccx("1yl", "yh", "carry")), lambda: C.step("p", "carry", False))
    C.both(lambda: C.nz("1y"), lambda: C.plus("y", "1yl", "1yh"))


def shear(C, up):
    """h -> D0 h D0^-1 on the digits p, q, r only (up) or its inverse"""
    def p(): C.both(lambda: C.nz("r"), lambda: C.step("p", "rl", up))
    def q():
        C.both(lambda: (C.nz("r"), C.x("rh")) if up else C.nz("r"), lambda: C.plus("q", "rl", "rh"))
    p(); q()


def left_v(C, t, s=None):
    """V^(2 s + t) on p, q, r"""
    bilinear(C, "p", "q", "r", True, t)
    C.swaps(t, ("qh", "rh"), ("ql", "rl"))
    if s: C.cx(s, t)
    C.cswap(t, "qh", "ql")
    if s: C.cx(s, t); C.cswap(s, "rh", "rl")


def su3(C, name):
    keys = hp.SHAPE[name]
    if "y" in keys: left_d(C)
    if "u" in keys:
        shear(C, False); left_v(C, "1u"); shear(C, True)
        C.cx("t", "u"); C.ccx("1u", "u", "s"); C.cx("t", "u"); C.cx("1u", "u")
    if "t" in keys:
        left_v(C, "1t", "1s"); C.cx("1s", "s"); C.ccx("1t", "t", "s"); C.cx("1t", "t")
    elif "s" in keys:
        C.swaps("1s", ("qh", "ql"), ("rh", "rl")); C.cx("1s", "s")
    bilinear(C, "p", "1r", "q", False)                                            # E^r C^q = omega^(r q) C^q E^r
    for k in "rqp":
        C.both(lambda: C.nz("1" + k), lambda: C.plus(k, "1" + k + "l", "1" + k + "h"))


def left_e(C):
    """t^E on (-1)^a j^b k^c u^d t^e"""
    C.tmp("m", "n", "ra", "rb", "rc")
    C.both(lambda: C.ccx("1e", "c", "m"), lambda: (C.x("b"), C.ccx("m", "b", "a"), C.x("b")))
    C.cswap("1e", "b", "c")

    def setup():                                                                  # t u^d t^(e-1) = r u^-d t^..., r in Q8
        C.ccx("e", "dl", "m"); C.ccx("e", "dh", "n")
        C.cx("dl", "n"); C.cx("e", "n"); C.ccx("1e", "n", "rb")
        C.cx("dl", "m"); C.cx("dh", "m"); C.ccx("1e", "m", "ra")
        C.cx("e", "m"); C.ccx("1e", "m", "rc")
    C.both(setup, lambda: (C.cx("ra", "a"), C.cx("b", "c"), C.ccx("rb", "c", "a"), C.cx("b", "c"), C.ccx("rc", "c", "a"), C.cx("rb", "b"), C.cx("rc", "c")))
    C.cswap("1e", "dh", "dl"); C.cx("1e", "e")


def su2(C, name):
    keys = hp.SHAPE[name]
    if "e" in keys: left_e(C)
    if "d" in keys:
        cycle(C, "1d", "a", "b", "c")
        C.both(lambda: C.nz("1d"), lambda: C.plus("d", "1dl", "1dh"))
    C.cx("b", "c"); C.ccx("1c", "c", "a"); C.cx("b", "c"); C.cx("1c", "c")        # k^C, then j^B
    C.ccx("1b", "b", "a"); C.cx("1b", "b"); C.cx("1a", "a")


def multiply(name):
    C = Multiply(name)
    (su2 if name[0] in "QB" else su3)(C, name)
    return C


def elements(name):
    """matrices of all elements and their register index (bits of one register, first wire most significant)"""
    M, out, idx = hp.matrices(), [], []
    for x in itertools.product(*(range(hp.LEVELS[k]) for k in hp.SHAPE[name])):
        out.append(np.linalg.multi_dot([np.linalg.matrix_power(M[k], d) for k, d in zip(hp.SHAPE[name], x)]))
        i = 0
        for k, d in zip(hp.SHAPE[name], x): i = i * (2 if hp.LEVELS[k] == 2 else 4) + d
        idx.append(i)
    return np.array(out), np.array(idx)


def table(name):
    """register index of g h for all pairs (order of elements())"""
    els, idx = elements(name)
    n, d = len(els), els.shape[1]
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=d) + 1j * rng.normal(size=d), rng.normal(size=d)
    key = lambda z: np.round(z.real * 1e6).astype(np.int64) // 7 * 10**9 + np.round(z.imag * 1e6).astype(np.int64) // 7
    one = np.einsum("a,nab,b->n", a, els, b)
    left, right = np.einsum("a,nab->nb", a, els), np.einsum("nab,b->na", els, b)
    prod = left @ right.T
    order = np.argsort(one.real)
    out = np.empty((n, n), np.int64)
    for i in range(n):                                                            # nearest element, then checked
        k = np.abs(prod[i][:, None] - one[None]).argmin(1)
        assert np.abs(prod[i] - one[k]).max() < 1e-9
        out[i] = idx[k]
    return out, idx


def check(name):
    """Wrong results over all pairs of group elements (register, control or ancillas)."""
    C = multiply(name)
    tab, idx = table(name)
    m, n = len(kn.bits(name)), len(C.at)
    g, h = np.repeat(idx, len(idx)), np.tile(idx, len(idx))
    i = ((g << m) | h) << (n - 2 * m)
    want = ((g << m) | tab.reshape(-1)) << (n - 2 * m)
    bit = lambda w: 1 << (n - 1 - C.at[w])
    for op in C.g:
        on = np.ones(len(i), bool)
        for w in op[1:-1]: on &= (i & bit(w)) != 0
        i = np.where(on, i ^ bit(op[-1]), i)
    return int((i != want).sum()), C


def cost(name):
    return 7 * sum(g[0] == "ccx" for g in multiply(name).g), 0


def main() -> None:
    from swiftbot.experiments.lgt_cost import G
    for name in hp.SHAPE:
        bad, C = check(name)
        mul, inv = G[name][1:3]
        print(f"{name:13s} {len(C.at)} qubits, wrong results {bad} of {len(elements(name)[0])**2}: {cost(name)[0] // 7} Toffolis = {cost(name)[0]} T; published {mul} + inversion {inv}", flush=True)


if __name__ == "__main__":
    main()
