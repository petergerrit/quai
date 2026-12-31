"""Pure qutrit versions of the lattice gauge circuits for the SU(3) subgroups: every wire, helper wires included, is a qutrit.

    python -m swiftbot.experiments.pure_qutrit

g = omega^p C^q E^r Z^s V_j^f D0^[y] with Z = V^2, V_j = D0^j V D0^-j, s, f in {0, 1}, j = 0 if f = 0, and [y] = 0, 1, -1. The three pairs +-V_j are the elements
of order 4 of Q8 (Z is its -1). Conjugation with D0 shifts j, and with F = (-1)^s f the matrix of x on (q, r) is D0^(j+F) B^F D0^(F-j), B: r -> r + q: linear in j and F.

Free: qutrit Clifford gates. Counted: T_(3), and "u", a single-qutrit unitary that has to be synthesised (any matrix, also a diagonal one with two free angles).
Hadamards on two levels contain sqrt(1/2) and are never exact over Clifford + T_(3), so the few that are needed are among the "u".
Bits a, b: a b = 2 (a+b)^2 + (a+b) mod 3, three T_(3); a xor b = a + b + a b.
"""
import itertools

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import mixed as mx

PI, ZETA, W3 = np.pi, mx.ZETA, mx.ZETA**3
NAMES = mx.NAMES
KEYS = {"Delta(27)": "pqr", "Delta(54)": "pqrs", "Sigma(36x3)": "pqrsf", "Sigma(72x3)": "pqrsfj", "Sigma(216x3)": "pqrsfjy"}
BIT = "sf"
_M = hp.matrices()
V, D0 = _M["t"], _M["y"]
VJ = [np.linalg.matrix_power(D0, j) @ V @ np.linalg.matrix_power(D0, j).conj().T for j in range(3)]
FLIP = next(j for j in (1, 2) if abs(VJ[j] - V @ VJ[-j % 3]).max() < 1e-9)       # V V_j = V^2 V_-j for this j, V_-j for the other


class Pure(mx.Mixed):
    def __init__(self, name, two=False):
        self.at, self.dim, self.g = {}, {}, []
        for pre in ("1", "") if two else ("",):
            for k in KEYS[name]: self.new(pre + k)
        self.data = list(self.at)
        self.keep, self.free = list(self.at), []                                  # wires that compact() leaves alone; (helper wire, position where it is 0)

    def new(self, key, d=3):
        if key not in self.at: self.at[key], self.dim[key] = len(self.at), 3
        return key

    def add_(self, a, k): self.add("add", a, k % 3)                               # a += k, free
    def u(self, a, m): self.add("u", a, tuple(map(tuple, np.asarray(m, complex))))

    def lin(self, out, **terms):
        """out += sum of terms; key 'one' is the constant"""
        self.new(out)
        for w, k in terms.items():
            if w == "one": self.add_(out, k)
            elif w in self.at: self.sum(w, out, k)

    def mul(self, a, b, k, e=1): super().mul(a, b, self.new(k), e)

    def sq(self, a, k, e=1):
        """k += e a^2"""
        self.f(self.new(k)); self.quad(k, a) if e % 3 == 2 else self.back(lambda: self.quad(k, a))
        self.lone(k, -2 if e % 3 == 2 else 2); self.f(k, -1)

    def back(self, what):
        n = len(self.g); what(); self.g[n:] = dagger(self.g[n:])

    def both_bits(self, a, b, k, e=1):
        """k += e a b for bits a, b"""
        self.sum(a, b); self.sq(b, k, 2 * e); self.sum(b, k, e); self.sum(a, b, -1)

    def span(self, what):
        n = len(self.g); what(); return n, len(self.g)

    def tally(self):
        us = [np.array(g[2]) for g in self.g if g[0] == "u"]
        d = sum(abs(m - np.diag(np.diag(m))).max() < 1e-12 for m in us)
        return dict(T3=sum(g[0] == "t3" for g in self.g), diag=int(d), other=int(len(us) - d))


def dagger(gates):
    out = []
    for g in gates[::-1]:
        if g[0] == "add": out.append(("add", g[1], -g[2] % 3))
        elif g[0] == "u": out.append(("u", g[1], tuple(map(tuple, np.array(g[2]).conj().T))))
        else: out += mx.dagger([g])
    return out


def wires(g):
    return (g[1], g[2]) if g[0] == "sum" else (g[1],)


def mx_undo(C, k):
    """undo the span k; helper wires that were first used in it are 0 again"""
    before = {w for g in C.g[:k[0]] for w in wires(g)} - {w for w, _ in C.free}
    C.g.extend(dagger(C.g[k[0]:k[1]]))
    clear(C, *{w for g in C.g[k[0]:k[1]] for w in wires(g)} - before)


def clear(C, *ws):
    """note that these helper wires are 0 at this point"""
    C.free += [(w, len(C.g)) for w in ws if w in C.at and w not in C.keep]


def drop(C, **defs):
    """clear helper wires that hold a plain sum of others (free); defs: wire -> the terms it was made from"""
    for w, terms in defs.items():
        C.lin(w, **{x: -k for x, k in terms.items()}); clear(C, w)


def compact(C):
    """Rename helper wires so that a wire that is 0 again is used for the next one; returns the new names of those still in use at the end."""
    n, stops = len(C.g), {}
    for w, k in C.free: stops.setdefault(w, []).append(k)
    seg = {}                                                                      # wire -> list of [first gate, one past the last gate, freed]
    for i, g in enumerate(C.g):
        for w in wires(g):
            if w in C.keep: continue
            life = seg.setdefault(w, [])
            if not life or any(life[-1][1] <= k <= i for k in stops.get(w, [])): life.append([i, i + 1])
            life[-1][1] = i + 1
    ends = {w: any(k >= life[-1][1] for k in stops.get(w, [])) for w, life in seg.items()}
    pool, busy, name, count = [], [], {}, 0
    for i, j, w, last in sorted((a, b, w, k == len(life) - 1) for w, life in seg.items() for k, (a, b) in enumerate(life)):
        for x in [x for x in busy if x[0] <= i]: busy.remove(x); pool.append(x[1])
        pool.sort(key=lambda x: int(x[1:]))
        if not pool: pool.append(f"x{count}"); count += 1
        name[w, i] = pool.pop(0)
        busy.append((j if not last or ends[w] else n + 1, name[w, i]))
    start = {w: [a for a, _ in life] for w, life in seg.items()}

    def new(w, i):
        return w if w in C.keep else name[w, max(a for a in start[w] if a <= i)]
    out = []
    for i, g in enumerate(C.g):
        out.append((g[0], new(g[1], i), new(g[2], i), g[3]) if g[0] == "sum" else (g[0], new(g[1], i), *g[2:]))
    C.g = out
    C.at = {w: i for i, w in enumerate(C.keep + [f"x{i}" for i in range(count)])}
    C.dim, C.free = dict.fromkeys(C.at, 3), []
    return lambda w: new(w, n)


# ---------------------------------------------------------------- multiplication

def signed_digits(C, s, f):
    """F = (-1)^s f and e = [x = -1], from w = s f"""
    if f in C.at: C.both_bits(s, f, "w")
    if f in C.at: C.lin("F", **{f: 1, "w": 1})
    C.lin("e", **{s: 1, "w": -1}) if f in C.at else C.lin("e", **{s: 1})


def left_linear(C, s, f, j):
    """(q, r) -> x (q, r): -1 = B^-1 D0 B^-1 D0"""
    k = C.span(lambda: (signed_digits(C, s, f), C.lin("c1", F=1, e=1, **{j: -1}), C.lin("c2", F=1, e=-1), C.lin("c3", F=1, e=1, **{j: 1})))
    C.mul("c1", "r", "q", 2); C.mul("c2", "q", "r"); C.mul("c3", "r", "q", 2); C.mul("e", "q", "r", 2)
    mx_undo(C, k)


def left_q8(C, S, F, J):
    """digits s, f, j of x -> those of (-1)^S V_J^F x; the arguments are wires, or None"""
    has_j, has_f = "j" in C.at, "f" in C.at
    if has_j: C.mul("f", J, "j", 2)

    def compute():
        C.new("z"); C.new("n"); C.new("v")
        if has_j:
            C.mul(F, "j", "a"); C.sq("a", "m"); C.lin("z", **{F: 1, "m": -1})     # a = F j, z = F [j = 0]
        elif has_f: C.lin("z", **{F: 1})
    k = C.span(compute)
    if has_f:
        C.both_bits("f", "z", "n"); C.lin("f", z=1, n=1)
        if has_j: C.lin("j", a=1)                                                 # j -> -j
    # sign: n + [a = FLIP] + S
    k2 = C.span(lambda: (C.lin("ww", n=1), C.lin("ww", m=2, a=1 if FLIP == 2 else 2) if has_j else None, C.both_bits("ww", S, "v"), C.lin("x", ww=1, v=1, **{S: 1}))
                if has_f else C.lin("x", **{S: 1}))
    C.both_bits("s", "x", "b"); C.lin("s", x=1, b=1); C.both_bits("s", "x", "b"); C.lin("b", x=-1); clear(C, "b")
    mx_undo(C, k2)
    if has_f: C.both_bits("f", "z", "n"); C.lin("n", z=-1); clear(C, "n")
    if has_j:
        C.lin("z", **{F: -1, "m": 1}); C.sq("a", "m", 2); C.mul(F, "j", "a")
        C.mul("f", J, "j")
    elif has_f: C.lin("z", **{F: -1})
    clear(C, "z", "a", "m", "v")


def multiply(name):
    """|g>|h> -> |g>|g h>; the wires of g carry the prefix 1"""
    C, keys = Pure(name, True), KEYS[name]
    lin = "f" in keys
    if lin: C.mul("q", "r", "p")                                                  # p + q r is invariant
    if "y" in keys:
        C.mul("1y", "r", "q", 2); C.mul("f", "1y", "j")
        k = C.span(lambda: C.mul("1y", "y", "a"))
        C.sum("1y", "y"); C.mul("a", "y", "p"); C.sum("1y", "y", -1)
        mx_undo(C, k); C.sum("1y", "y")
    if "s" in keys:
        left_linear(C, "1s", "1f", "1j"); left_q8(C, "1s", "1f", "1j")
    if lin: C.sum("r", "1r", -1)
    C.mul("1r", "q", "p")
    if lin: C.sum("r", "1r")
    for k in "rqp": C.sum("1" + k, k)
    compact(C)
    return C


# ---------------------------------------------------------------- the matrix of x on a qutrit

def _minus_one():
    H = np.array([[W3**(a * b) for b in range(3)] for a in range(3)]) / 3**0.5
    S = lambda k: np.diag([W3**(k * r * r) for r in range(3)])
    U = lambda k: H @ S(k) @ H.conj().T
    m = U(-2) @ S(2) @ U(-2) @ S(2)
    return next(n for n in range(9) if abs(m * ZETA**n - V @ V).max() < 1e-9)


MINUS = _minus_one()


def weil(C, lab, r, transpose):
    """x (lab = 1), its complex conjugate (lab = 2) or nothing (lab = 0) on qutrit r; transpose: the transposed matrix"""
    def compute():
        signed_digits(C, "s", "f")
        for x, w in (("F", "mF"), ("j", "mj"), ("e", "me"), ("y", "my")):
            if x in C.at: C.mul(lab, x, w)
        C.lin("c1", mF=1, mj=-1, me=1, my=1); C.lin("c2", mF=1, me=-1); C.lin("c3", mF=1, mj=1, me=1)
    k = C.span(compute)
    steps = [("c1", 0), ("c2", 1), ("c3", 0), ("me", -1)]                         # -1: coefficient -me
    for c, kind in steps[::-1] if transpose else steps:
        if kind: C.f(r, 1 if transpose else -1)
        if kind < 0: C.neg(c)
        C.quad(c, r)
        if kind < 0: C.neg(c)
        if kind: C.f(r, -1 if transpose else 1)
    if "j" in C.at:
        C.lone("c1", -2); C.lone("c3", -2); C.lone("mF", -2); C.lone("me", 2 + MINUS)      # -2 ([c1] + [c2] + [c3] - [me]) with [c2] = [mF] - [me]
        C.lone("me", 2)
        if "my" in C.at: C.lone("my", 2)
    else:
        if "mF" in C.at: C.lone("mF", -6)
        C.lone("me", MINUS)
    mx_undo(C, k)


# ---------------------------------------------------------------- simulation

def run(gates, C, idx, amp):
    """like mixed.run, with 'add' and 'u'"""
    st, part = mx.strides(C), []
    for g in list(gates) + [None]:
        if g is None or g[0] in ("add", "u"):
            if part: idx, amp = mx.run(part, C, idx, amp); part = []
            if g is None: break
            s, x = st[g[1]], idx // st[g[1]] % 3
            if g[0] == "add": idx = idx + ((x + g[2]) % 3 - x) * s
            else:
                m = np.array(g[2])
                new, at = np.unique(np.concatenate([idx + (y - x) * s for y in range(3)]), return_inverse=True)
                v = np.concatenate([amp * m[y, x] for y in range(3)])
                amp = np.bincount(at, v.real, len(new)) + 1j * np.bincount(at, v.imag, len(new))
                keep = abs(amp) > 1e-14
                idx, amp = new[keep], amp[keep]
        else: part.append(g)
    o = np.argsort(idx)
    return idx[o], amp[o]


def elements(name):
    keys = KEYS[name]
    lab = [x for x in itertools.product(*(range(2 if k in BIT else 3) for k in keys)) if "j" not in keys or x[4] or not x[5]]
    out = []
    for x in lab:
        d = dict(zip(keys, x))
        m = np.linalg.multi_dot([np.eye(3)] + [np.linalg.matrix_power(_M[k], d[k]) for k in "pqr"])
        if d.get("s"): m = m @ V @ V
        if d.get("f"): m = m @ VJ[d.get("j", 0)]
        out.append(m @ np.linalg.matrix_power(D0, [0, 1, -1][d.get("y", 0)]))
    return np.array(out), np.array(lab)


def check_multiply(name, pairs=120000, C=None):
    C = C or multiply(name)
    els, lab = elements(name)
    n = len(els)
    i, j = np.divmod(np.arange(n * n), n)
    if n * n > pairs:
        k = np.random.default_rng(0).choice(n * n, pairs, replace=False); i, j = i[k], j[k]
    k = np.concatenate([mx.nearest(els[a] @ els[b], els) for a, b in zip(np.array_split(i, 40), np.array_split(j, 40))])
    start, want = (mx.index(C, lab[i], "1") + mx.index(C, lab[x]) for x in (j, k))
    v = np.exp(2j * PI * np.random.default_rng(1).random(len(i)))
    x, amp = run(C.g, C, start, v)
    o = np.argsort(want)
    if len(x) != len(o): return len(i), len(i), C
    return int(((x != want[o]) | (abs(amp - v[o]) > 1e-9)).sum()), len(i), C


# ---------------------------------------------------------------- kinetic step

HAD = np.array([[1, 1, 0], [1, -1, 0], [0, 0, 2**0.5]]) / 2**0.5                  # Hadamard on the levels 0, 1


def _f_rotations():
    """A, B on f (level 2 untouched): A diag(1, w^s) B takes u_s to the level 0 up to a phase; u_0 = (1/2, -i sqrt(3)/2), u_1 = (1, 1)/sqrt 2"""
    u0, u1 = np.array([0.5, -0.5j * 3**0.5]), np.array([1, 1]) / 2**0.5
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    a, b = (np.einsum("i,kij,j->k", v.conj(), pauli, v).real for v in (u0, u1))
    for n in (a + b + np.cross(a, b), a + b - np.cross(a, b)):                    # rotation by 120 degrees that takes u1 to u0
        w, v = np.linalg.eigh(np.einsum("k,kij->ij", n / 3**0.5, pauli))
        for order in (v, v[:, ::-1]):
            B = order.conj().T
            if abs(abs(np.vdot(u0, B.conj().T @ np.diag([1, W3]) @ B @ u1)) - 1) < 1e-9:
                x = B @ u0
                A = np.array([x.conj(), [-x[1], x[0]]])
                ext = lambda m: np.block([[m, np.zeros((2, 1))], [np.zeros((1, 2)), np.eye(1)]])
                return ext(A), ext(B)


def transform(name):
    """circuit after which H_E is diagonal"""
    C, keys = Pure(name), KEYS[name]
    C.f("p"); C.f("q"); C.mul("p", "q", "r")
    if "s" in keys: weil(C, "p", "r", True)
    C.f("r")
    if "y" in keys:                                                               # x -> c x with c in Q8, (0, 1) c = (q, r); then x = D0^y q8
        C.span(lambda: orbit(C)); left_q8(C, "S", "Q2", "J"); C.mul("f", "y", "j", 2)
    if "s" in keys: C.u("s", HAD)
    if name == "Sigma(36x3)": C.u("f", HAD)
    if "j" in keys:                                                               # f = 1: V on j
        C.quad("f", "j"); C.f("j"); C.quad("f", "j"); C.f("j", -1); C.quad("f", "j"); C.lone("f", -6)
        A, B = _f_rotations()
        if "y" in keys: C.u("f", B); phase_bits(C, "s", "f"); C.u("f", A)
        else: C.u("f", A @ B)
    if "y" in keys: C.f("y")
    return C


def phase_bits(C, a, b):
    """omega^(a b), free"""
    C.f(b); C.sum(a, b, -1); C.f(b, -1)


def orbit(C):
    """element c = Z^S V_J^Q2 of Q8 with (0, 1) c = +-(q, r): Q2 = q^2, J = JS q r, S = [q = 2] or, for q = 0, [r = 2]"""
    C.sq("q", "Q2"); C.mul("q", "r", "J", ORBIT[0])
    C.mul("Q2", "r", "Qr"); C.lin("uu", q=ORBIT[1], r=1, Qr=2); C.sq("uu", "S", 2); C.lin("S", uu=1)


ORBIT = (1, 1)


def eigenvalues(name, C):
    """{final basis state: eigenvalue of H_E}, off-diagonal remainder"""
    compact(C)
    els, lab = elements(name)
    H = mx.hamiltonian_of(els)
    rng = np.random.default_rng(5)
    v = rng.normal(size=len(els)) + 1j * rng.normal(size=len(els))
    i = mx.index(C, lab)
    a, x = run(C.g, C, i, v)
    b, y = run(C.g, C, i, H @ v)
    w = dict(zip(b, y))
    val = np.array([w.get(k, 0) for k in a]) / x
    return a, val, abs(val.imag).max()


def diag(C, w, a, b, t):
    """e^(-i t a) on level 1 and e^(-i t b) on level 2"""
    C.u(w, np.diag(np.exp(-1j * t * np.array([0, a, b]))))


def three_way(C, c, n):
    """trits Z0, Z1, Z2 with Z_k = c where n = k, else 0"""
    C.mul(c, n, "cn"); C.mul("cn", n, "cnn")
    C.lin("Z0", **{c: 1, "cnn": -1}); C.lin("Z1", cnn=2, cn=2); C.lin("Z2", cnn=2, cn=1)


A216 = [-8 * 3**0.5 * np.cos(PI * (12 * i - 1) / 18) for i in range(3)]
CONST = {"Delta(27)": 24, "Delta(54)": 18, "Sigma(36x3)": 18, "Sigma(72x3)": 54, "Sigma(216x3)": 24}


def kinetic(name):
    """(circuit of U, [(wire, value on level 1, value on level 2)]); H_E = constant + the sum of the values"""
    C, keys = transform(name), KEYS[name]
    C.sq("p", "P")
    if "y" not in keys: C.sq("q", "Q2")
    C.sq("r", "R2")
    C.lin("g0", one=1, Q2=-1); C.lin("g1", one=1, R2=-1); C.lin("g2", one=1, P=-1)
    C.both_bits("g0", "g1", "QR"); C.both_bits("g2", "QR", "D")                   # D = [p = q = r = 0]
    drop(C, g0=dict(one=1, Q2=-1), g1=dict(one=1, R2=-1))
    if name == "Delta(27)":
        C.lin("Z", g2=1, D=1)
        return C, [("Z", 3, -24)]
    C.lin("s1", one=1, s=-1)
    if "j" in keys: C.sq("j", "E", 2); C.lin("E", one=1); C.both_bits("E", "f", "Ef"); C.lin("X0", E=1, Ef=-1); C.both_bits("s1", "X0", "X"); drop(C, X0=dict(E=1, Ef=-1))
    elif "f" in keys: C.lin("f1", one=1, f=-1); C.both_bits("s1", "f1", "X")
    else: C.lin("X", s1=1)                                                        # X = trivial character of the Q8 (Z4, Z2) digits
    if "y" not in keys:
        C.both_bits("D", "X", "DX"); C.both_bits("P", "X", "PX")
        if "f" in keys: C.both_bits("D", "s1", "De"); C.both_bits("P", "s1", "Pe")
        else: C.lin("De", D=1); C.lin("Pe", P=1)
        C.lin("Za", DX=1, PX=2); C.lin("Zb", Pe=1, PX=-1, De=2, DX=-2)
        a = {"Delta(54)": (-18, -3, 3, 18), "Sigma(36x3)": (-18, -6, 6, 18), "Sigma(72x3)": (-54, -18, 6, 18)}[name]
        return C, [("Za", *a[:2]), ("Zb", *a[2:])]
    C.lin("la", j=1, E=1, Ef=1); C.mul("s", "la", "m"); C.lin("m", y=1); drop(C, la=dict(j=1, E=1, Ef=1), s1=dict(one=1, s=-1))           # irrep label: y, shifted for the two-dimensional ones
    C.lin("cat", X=1, s=2)                                                        # 1, 2: one- and two-dimensional irreps of SL(2,3), 0: three-dimensional
    C.mul("cat", "P", "cP"); C.mul("p", "m", "n"); three_way(C, "cP", "n")
    C.lin("K", g2=1, D=-1); C.sq("m", "m2"); C.sq("y", "y2"); C.both_bits("K", "y2", "Ky")
    C.mul("cat", "D", "cD"); drop(C, cat=dict(X=1, s=2), g2=dict(one=1, P=-1)); C.mul("cD", "m2", "cm"); C.mul("cD", "cm", "ccm")
    C.lin("Za", cD=1, ccm=1); C.lin("Zb", ccm=2, cm=1, K=1, Ky=1)
    return C, [(f"Z{i}", x, -x / 2) for i, x in enumerate(A216)] + [("Za", -24, 12), ("Zb", -6, 3)]


# ---------------------------------------------------------------- trace gate

def trace(name):
    """(circuit, [(wire, value on level 1, value on level 2)]); Re tr g = sum of the values. The trace is a class function, so x may be conjugated first: to V^f Z^s
    for y = 0 and to D0^[y] Z^s' for y != 0; then Re tr g depends on one trit K, quadratic in q and r."""
    C, keys = Pure(name), KEYS[name]
    if "s" in keys: C.mul("q", "r", "p")
    if "y" in keys:
        C.lin("c", f=1, j=-1, y=-1); C.mul("c", "r", "q", 2); C.mul("f", "q", "r"); C.sum("r", "q", 2); drop(C, c=dict(f=1, j=-1, y=-1))
    elif "j" in keys: C.mul("j", "r", "q")
    C.sq("q", "A"); C.sq("r", "B"); C.lin("A1", one=1, A=-1); C.lin("B1", one=1, B=-1)
    C.both_bits("A1", "B1", "G")                                                  # q = r = 0
    drop(C, A1=dict(one=1, A=-1))
    if "s" not in keys:
        C.sq("p", "v"); C.both_bits("G", "v", "Gv"); C.lin("Z", G=1, Gv=1)
        return C, [("Z", 3, -1.5)]
    S, f0 = "s", "f"
    if "y" in keys:
        C.sq("y", "Y2"); C.lin("t", Y2=2, y=1); C.both_bits("f", "t", "ft"); C.both_bits("s", "ft", "sft"); C.lin("S", s=1, ft=1, sft=1); drop(C, t=dict(Y2=2, y=1))
        C.both_bits("f", "Y2", "fY"); C.lin("f0", f=1, fY=-1)
        S, f0 = "S", "f0"
        C.mul("y", S, "yS"); C.lin("h", yS=-1); C.mul("y", "A", "p")
    if "f" in keys:
        C.both_bits(f0, S, "fS"); C.lin("h", **{f0: FORM, "fS": FORM}); C.lin("AB", A=1, B=1); C.mul("h", "AB", "p"); drop(C, AB=dict(A=1, B=1))
    rot = []
    C.lin("u0", one=1, Y2=-1, **({f0: -1} if "f" in keys else {}))                # y = 0 and f = 0
    if "f" in keys: C.both_bits("u0", S, "cm")
    else: C.lin("cm", s=1)
    C.lin("u1", u0=1, cm=-1); C.both_bits("u1", "G", "w3")
    drop(C, u1=dict(u0=1, cm=-1), u0=dict(one=1, Y2=-1, **({f0: -1} if "f" in keys else {})))        # w3, f0, cm: tr x = 3, 1, -1
    C.sq("p", "v")
    names = ["w3", "cm"] + ([f0] if "f" in keys else [])
    for w in names: C.both_bits(w, "v", w + "v")
    C.lin("Za", w3=1, w3v=1, cmv=2, **{f0: 1, f0 + "v": 1}); C.lin("Zb", w3v=2, cm=1, cmv=-1, **{f0: 2, f0 + "v": -1})
    rot += [("Za", 3, 0.5), ("Zb", -1, -2)]
    if "y" in keys:
        C.lin("S1", one=1, S=-1); C.both_bits("S1", "B1", "e"); drop(C, S1=dict(one=1, S=-1), B1=dict(one=1, B=-1)); C.lin("e", S=2); C.mul("Y2", "e", "cc"); C.mul("y", "p", "n")
        three_way(C, "cc", "n")
        c = lambda x: np.cos(x * PI / 180)
        rot += [(f"Z{i}", x, y) for i, (x, y) in enumerate(zip([3**0.5 * c(10), 3**0.5 * c(250), 3**0.5 * c(130)], [c(260), c(20), c(140)]))]
    return C, rot


FORM = 2                                                                          # K = p + q r + y q^2 + ... for y = 0, f = 1: + 2 (-1)^s (q^2 + r^2)


def sandwich(C, rot, t):
    new = compact(C)
    U = list(C.g)
    for w, a, b in rot: diag(C, new(w), a, b, t)
    C.g += dagger(U)
    return C


# ---------------------------------------------------------------- hopping term

def group_element(C, name, kb="kb", cb="cb"):
    """R(g) on a site: k = particle number mod 3, c = colour (k = 1), missing colour (k = 2), or 0 empty and 1 full (k = 0). U acts on c for k = 1, U* for k = 2."""
    if "s" in KEYS[name]: weil(C, kb, cb, False)
    k = C.span(lambda: (C.sq(kb, "k2"), C.mul("k2", "r", "k2r")))
    C.sum("k2r", cb, -1); mx_undo(C, k)                                         # E^r
    C.abc("q", kb, cb, 1); C.f(kb); C.sum("p", kb, -1); C.f(kb, -1)     # C^q, omega^p


def occupations(C, x):
    """site (k, c) -> bits n0, n1, n2; the wires k, c are left in 0"""
    k, c, n = "k" + x, "c" + x, [f"n{x}{i}" for i in range(3)]

    def parts():
        C.sq(c, "cc"); C.mul(k, c, "kc"); C.mul(k, "cc", "kcc"); C.lin("t1", kc=2, kcc=2); C.mul(k, "t1", "kk1"); C.sq(k, "kk")
    s = C.span(parts)
    for i, (a, b, d) in enumerate(((1, 0, -1), (0, 2, 2), (0, 1, 2))):            # [c = i] = a + b c + d c^2
        C.lin(n[i], **{"kk": 2, k: 1 + a, "kc": b, "kcc": d, "cc": 2, c: 2, "kk1": -1})   # [k=2] + k [c=i] + [k=0][c=1]
    mx_undo(C, s)
    for i in range(3): C.lin("N", **{n[i]: 1})
    s = C.span(lambda: (C.lin("dd", **{n[1]: 1, n[2]: 2}), C.sq("N", "NN"), C.lin("N1", one=1, NN=-1)))
    C.mul("N", "dd", c, 2); C.both_bits("N1", n[0], c, 2); mx_undo(C, s)
    C.sum("N", k, -1)
    for i in range(3): C.lin("N", **{n[i]: -1})
    clear(C, "N")
    return n


def kick(C, bit):
    """(-1)^bit from the borrowed state chi = (|1> - |2>)/sqrt 2: chi -> (1 + bit) chi"""
    C.mul(bit, "chi", "xc"); C.sum("xc", "chi"); C.mul(bit, "chi", "xc"); clear(C, "xc")   # xc = b chi + b (2 chi) = 0


def signs(C, a, b):
    """order of the fermion modes: a0 a1 a2 b0 b1 b2 -> a0 b0 a1 b1 a2 b2, and the cyclic order used for two particles"""
    def xor(x, y, out): C.both_bits(x, y, out); C.lin(out, **{x: 1, y: 1})

    def parity():
        for x, n in (("a", a), ("b", b)):
            C.lin("m" + x, one=1, **{n[1]: -1}); C.both_bits(n[0], n[2], "o" + x); C.both_bits("o" + x, "m" + x, "g" + x)
        xor(a[1], a[2], "x1"); C.both_bits("x1", b[0], "x2"); C.both_bits(a[2], b[1], "x3")
        xor("x2", "x3", "x4"); xor("ga", "gb", "x5"); xor("x4", "x5", "x6")
    k = C.span(parity); kick(C, "x6"); mx_undo(C, k)


def hopping_step(name, theta):
    """exp(-i theta (psi_a^dag U(g) psi_b + h.c.)); wires chi (borrowed) and x0, x1, ... (ancillas)"""
    C = Pure(name)
    for w in ("ka", "ca", "kb", "cb", "chi"): C.new(w)
    C.keep = list(C.at)
    group_element(C, name)
    compact(C)
    R, C.g = C.g, []
    pre = C.span(lambda: (occupations(C, "a"), occupations(C, "b"), signs(C, ["na0", "na1", "na2"], ["nb0", "nb1", "nb2"])))
    k = C.span(lambda: [(C.sum(f"nb{i}", f"na{i}", 2), C.sq(f"na{i}", f"nb{i}"), C.sum(f"na{i}", f"nb{i}", 2)) for i in range(3)])   # nb -= [na = 2]
    c, s = np.cos(theta), -1j * np.sin(theta)
    for i in range(3): C.u(f"na{i}", [[1, 0, 0], [0, c, s], [0, s, c]])           # levels 1, 2: the particle on a or on b
    mx_undo(C, k); mx_undo(C, pre)
    n = set(C.at); compact(C)
    for w in sorted(n - set(C.at)): C.new(w) if w[0] == "x" and w[1:].isdigit() else None
    C.g = R + C.g + dagger(R)
    return C


def check_hopping(name, theta=0.37, C=None):
    C = C or hopping_step(name, theta)
    els, lab = elements(name)
    if len(els) > 220: els, lab = (x[np.random.default_rng(2).choice(len(els), 220, replace=False)] for x in (els, lab))
    a = [x.T for x in hp.fock(6)]                                                 # creation operators
    vac = np.eye(64)[0]

    def site(o, k, c):
        ops = {0: [o[0], o[1], o[2]] if c else [], 1: [o[c]], 2: [o[(c + 1) % 3], o[(c + 2) % 3]]}[k]
        return np.linalg.multi_dot([np.eye(64), np.eye(64)] + ops)
    kc = [(k, c) for k in range(3) for c in range(3) if k or c < 2]
    basis = np.array([site(a[:3], *x) @ site(a[3:], *y) @ vac for x in kc for y in kc])
    st = mx.strides(C)
    occ = np.array([x[0] * st["ka"] + x[1] * st["ca"] + y[0] * st["kb"] + y[1] * st["cb"] for x in kc for y in kc])
    rng = np.random.default_rng(0)
    v = rng.normal(size=(len(els), 64)) + 1j * rng.normal(size=(len(els), 64)); v /= np.linalg.norm(v)
    pair = np.array([[basis @ (a[i] @ a[3 + j].T) @ basis.T for j in range(3)] for i in range(3)])
    want = np.empty_like(v)
    for n, U in enumerate(els):
        H = np.einsum("ij,ijab->ab", U, pair)
        w, e = np.linalg.eigh(H + H.conj().T)
        want[n] = (e * np.exp(-1j * theta * w)) @ (e.conj().T @ v[n])
    i = (mx.index(C, lab)[:, None] + occ[None]).reshape(-1)
    two = lambda i, v: (np.concatenate([i + st["chi"], i + 2 * st["chi"]]), np.concatenate([v, -v]) / 2**0.5)
    j, out = run(C.g, C, *two(i, v.reshape(-1)))
    return kn.distance(j, out, *two(i, want.reshape(-1))), C


def check_diagonal(name, what, tau=0.7, C=None):
    els, lab = elements(name)
    rng = np.random.default_rng(3)
    v = rng.normal(size=len(els)) + 1j * rng.normal(size=len(els)); v /= np.linalg.norm(v)
    if what == "kinetic":
        C = C or sandwich(*kinetic(name), tau)
        e, B = np.linalg.eigh(mx.hamiltonian_of(els))
        want = B @ (np.exp(-1j * tau * (e - CONST[name])) * (B.conj().T @ v))
    else:
        C = C or sandwich(*trace(name), tau)
        want = v * np.exp(-1j * tau * np.trace(els, axis1=1, axis2=2).real)
    i = mx.index(C, lab)
    j, out = run(C.g, C, i, v)
    return kn.distance(j, out, i, want), C


# ---------------------------------------------------------------- files

STEPS = {"multiply": (lambda n, x: multiply(n), *mx.STEPS["multiply"][1:]),
         "kinetic": (lambda n, x: sandwich(*kinetic(n), x), *mx.STEPS["kinetic"][1:]),
         "trace": (lambda n, x: sandwich(*trace(n), x), *mx.STEPS["trace"][1:]),
         "hopping": (hopping_step, "theta", "exp(-i theta (psi_a^dag U(g) psi_b + h.c.)); a site is (k, c), see README")}
STATE = ("ka", "ca", "kb", "cb")


def text(kind, name, step=None):
    build, par, what = step or STEPS[kind]
    A, B = build(name, 1.0), build(name, 2.0)
    n, role = A.tally(), lambda w: "data" if w in A.data or w in STATE or w[0] == "n" else "borrowed" if w == "chi" else "ancilla"
    out = [f"# {name} {kind}: {what}", f"# {n['T3']} T_(3), {n['diag']} diagonal and {n['other']} other one-qutrit gates to synthesise", f"parameter {par or '-'}"]
    out += [f"wire {w} 3 {role(w)}" for w in A.at]
    for g, h in zip(A.g, B.g, strict=True):
        if g[0] != "u": assert g == h; out.append(" ".join(map(str, g))); continue
        m, d = np.array(g[2]), np.array(h[2])
        if abs(m - d).max() < 1e-12: out.append(f"u {g[1]} " + " ".join(f"{x.real:.17g} {x.imag:.17g}" for x in m.reshape(-1)))
        elif abs(m - np.diag(np.diag(m))).max() < 1e-12:
            e = np.angle(np.diag(np.array(_small(build, name, sum(x[:5] == "diag " for x in out))))) / 1e-3
            out.append(f"diag {g[1]} {-e[1]:.12g} {-e[2]:.12g}")
        else:
            z = 1j * d[2, 1] / np.sin(2)                                          # phase, left out if 1
            out.append(f"rot12 {g[1]}" + ("" if abs(z - 1) < 1e-12 else f" {z.real:.12g} {z.imag:.12g}"))
    return "\n".join(out) + "\n"


_CACHE = {}


def _small(build, name, k):
    """k-th parameter-dependent diagonal gate at parameter 1e-3"""
    key = id(build), name
    if key not in _CACHE:
        a, b = build(name, 1e-3), build(name, 2e-3)
        _CACHE[key] = [g[2] for g, h in zip(a.g, b.g) if g[0] == "u" and g != h]
    return _CACHE[key][k]


def read(path, x):
    C = Pure.__new__(Pure)
    C.at, C.dim, C.g, C.data, C.keep, C.free = {}, {}, [], [], [], []
    for line in open(path):
        w = line.split()
        if w[0] in ("#", "parameter"): continue
        if w[0] == "wire":
            C.new(w[1])
            if w[3] == "data" and w[1] not in STATE: C.data.append(w[1])
        elif w[0] == "u": v = np.array(w[2:], float); C.u(w[1], (v[::2] + 1j * v[1::2]).reshape(3, 3))
        elif w[0] == "diag": diag(C, w[1], float(w[2]), float(w[3]), x)
        elif w[0] == "rot12":
            z = complex(*map(float, w[2:])) if w[2:] else 1
            C.u(w[1], [[1, 0, 0], [0, np.cos(x), -1j * np.sin(x) * np.conj(z)], [0, -1j * np.sin(x) * z, np.cos(x)]])
        else: C.g.append((w[0], *(int(a) if a.lstrip("-").isdigit() else a for a in w[1:])))
    return C


def path_of(kind, name, folder="circuits/pure_qutrit"):
    import pathlib
    return pathlib.Path(folder) / kind / f"{kind}_{name.lower().replace('(', '').replace(')', '')}.txt"


def check(kind, name, C=None):
    if kind == "multiply":
        bad, n, C = check_multiply(name, C=C)
        return bad / n, C
    return check_hopping(name, C=C) if kind == "hopping" else check_diagonal(name, kind, C=C)


def main() -> None:
    for kind in STEPS:
        for name in NAMES:
            path = path_of(kind, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text(kind, name))
            err, C = check(kind, name, read(path, 0.37 if kind == "hopping" else 0.7))
            print(f"{kind:8s} {name:13s} error {err:.0e}; {C.tally()}; {len(C.dim)} qutrits", flush=True)


if __name__ == "__main__":
    main()
