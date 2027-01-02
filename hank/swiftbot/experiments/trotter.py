"""One whole Trotter step on a tiny lattice as a single circuit, put together from the circuits of this folder with one shared set of helper wires.

    python -m swiftbot.experiments.trotter [CASE]

H = A sum_links H_E - B Re tr(loop) + K sum_links (hopping) + M (mass), H_E = sum over gamma in Gamma of (1 - R(gamma)).
Staggered: hopping psi_x^dag U psi_y + h.c., mass sum_x (-1)^x psi_x^dag psi_x. Wilson (r = 1): hopping psi_x^dag gamma^0 (i gamma^k - 1)/2 U psi_y + h.c. for a link in direction k, mass psi^dag gamma^0 psi.
Lattices: "plaquette", sites 0..3, links 0->1, 1->2, 3->2, 0->3, loop g0 g1 g2^-1 g3^-1; "ring", sites 0, 1 and two links 0->1, loop g0 g1^-1; "circle", two sites of a periodic line, links 0->1 and
1->0, loop g0 g1; "triangle", links 0->1, 1->2, 0->2, loop g0 g1 g2^-1.
All modes are in one Jordan-Wigner order, so the strings through other sites are part of the circuit. They are Clifford for mode qubits, not for mode qutrits: there the parity of the modes in between is
computed on helper wires. On the Wilson circle both links have the same direction and share the spin rotations of the two sites, as assumed in the cost model.
Checked for each case: the file read back against the product of the exact exponentials on a random state (all links, all occupations with the given number of particles); the step commutes with a random gauge
transformation of every site; helper wires end in 0; the counts are the sum of the parts used in resources.py. The error against exp(-i H t) must halve with the step.
"""
import functools
import itertools
import pathlib
import sys

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import hopping_circuit as hc
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import mixed as mx
from swiftbot.experiments import multiply as mu
from swiftbot.experiments import pure_fermions as pf
from swiftbot.experiments import pure_qutrit as pq
from swiftbot.experiments import qasm
from swiftbot.experiments import resources as rs
from swiftbot.experiments import schedule

A, B, K, M = 0.13, 0.9, 0.7, 0.4
LATTICE = {"plaquette": [(0, 1), (1, 2), (3, 2), (0, 3)], "ring": [(0, 1), (0, 1)], "circle": [(0, 1), (1, 0)], "triangle": [(0, 1), (1, 2), (0, 2)]}
LOOP = {"plaquette": ([(3, 2, 1), (0, 1, 1), (2, 1, -1)], 1), "ring": ([(1, 0, -1)], 0),    # (control, target, direction), link the trace is taken on
        "circle": ([(0, 1, 1)], 1), "triangle": ([(0, 1, 1), (2, 1, -1)], 1)}
SU3 = ("Delta(27)", "Delta(54)", "Sigma(36x3)", "Sigma(72x3)", "Sigma(216x3)")
# what, group, lattice, options: small (kinetic and trace from circuits/compact), dirs (Wilson fermions, direction of every link), n (particles; default half filling)
CASES = {"Q8 plaquette": ("qubit", "Q8", "plaquette", {}), "Delta(27) ring qubit": ("qubit", "Delta(27)", "ring", {}), "Delta(27) ring mixed": ("mixed", "Delta(27)", "ring", {}),
         **{f"{g} ring {w}": (w, g, "ring", {}) for g in SU3[1:4] for w in ("qubit", "mixed")},
         **{f"{g} ring {w} compact": (w, g, "ring", {"small": True}) for g in (SU3[0], SU3[4]) for w in ("qubit", "mixed")},
         **{f"{g} ring pure": ("pure", g, "ring", {}) for g in SU3}, **{f"{g} ring pure compact": ("pure", g, "ring", {"small": True}) for g in SU3},
         **{f"Delta(27) triangle {w}": (w, "Delta(27)", "triangle", {"n": 2}) for w in ("qubit", "mixed", "pure")},
         **{f"{g} Wilson ring {w}": (w, g, "ring", {"dirs": (1, 2), "n": 2 if g == SU3[0] else 1}) for g in SU3[:4] for w in ("qubit", "mixed", "pure") if w != "mixed" or g in SU3[:2]},
         **{f"{g} Wilson ring mixed compact": ("mixed", g, "ring", {"dirs": (1, 2), "n": 1, "small": True}) for g in SU3[2:4]},
         **{f"{g} ring qubit": ("qubit", g, "ring", {}) for g in ("Q8", "BT", "BO")}, **{f"{g} triangle qubit": ("qubit", g, "triangle", {}) for g in ("BT",)},
         **{f"{g} Wilson ring qubit": ("qubit", g, "ring", {"dirs": (1, 2), "n": 2}) for g in ("Q8", "BT", "BO")},
         **{f"{g} ring qubit compact": ("qubit", g, "ring", {"small": True}) for g in ("BT", "BO")},
         **{f"{g} Wilson ring qubit compact": ("qubit", g, "ring", {"dirs": (1, 2), "n": 2, "small": True}) for g in ("BT", "BO")},
         **{f"{SU3[4]} Wilson ring {w} compact": (w, SU3[4], "ring", {"dirs": (1, 2), "n": 1, "small": True}) for w in ("qubit", "mixed", "pure")},
         **{f"Delta(27) Wilson circle {k} {w}": (w, "Delta(27)", "circle", {"dirs": (k, k), "n": 2}) for k in (1, 2, 3) for w in ("qubit", "mixed", "pure")}}


class Step(mx.Mixed):
    def __init__(self, what, name, lattice, small=False, dirs=None, n=None):
        self.small, self.dirs, self.keep, self.free = small, dirs, [], []
        self.at, self.dim, self.g = {}, {}, []
        self.what, self.name, self.links = what, name, LATTICE[lattice]
        self.lattice, self.N = lattice, 2 if name[0] in "QB" else 3
        self.keys = {"qubit": lambda: hc.bits(name), "mixed": lambda: list(hp.SHAPE[name]), "pure": lambda: list(pq.KEYS[name])}[what]()
        for l in range(len(self.links)):
            for k in self.keys: self.new(f"{k}_{l}", {"qubit": 2, "pure": 3}.get(what) or hp.LEVELS[k])
        self.sites = 1 + max(max(x) for x in self.links)
        self.modes = [w for x in range(self.sites) for a in (pf.ORDER if dirs else (0,)) for w in self.triple(x, a)]
        for w in self.modes: self.new(w, 3 if what == "pure" else 2)
        self.data = list(self.at)

    def triple(self, x, a):
        """wires of the colours of one spinor component of a site"""
        return pf.triple(x, a)[:self.N] if self.what == "pure" else [f"fa{x}{a if self.dirs else ''}{c}" for c in range(self.N)]

    def place(self, C, where, gates=None):
        """gates of another circuit; where: its data wires -> wires here; the others go to the shared helper wires"""
        ren, used = dict(where), {2: 0, 3: 0}
        for w in C.at:
            if w in ren: continue
            d = getattr(C, "dim", {}).get(w, 2)
            ren[w] = f"a{d}x{used[d]}"; used[d] += 1
            if ren[w] not in self.at: self.new(ren[w], d)
        self.g += [(g[0], *(ren[x] if isinstance(x, str) else x for x in g[1:])) for g in (C.g if gates is None else gates)]

    def link(self, l, pre=""):
        return {pre + k: f"{k}_{l}" for k in self.keys}

    def parts(self): return parts(self.what, self.name, self.small)

    def multiply(self, a, b, sign):
        C = self.parts()["multiply"]
        self.place(C, self.link(a, "1") | self.link(b), C.g if sign > 0 else pq.dagger(C.g))

    # -------------------------------------------------------- fermions on mode qubits

    def pair(self, a, b, kinds, angle):
        """exp(-i angle/2 sum_(p, q) P_a Z .. Z Q_b) for modes a before b"""
        i, j = self.modes.index(a), self.modes.index(b)
        assert i < j
        for p, q in kinds: self.pauli([(a, p)] + [(w, "Z") for w in self.modes[i + 1:j]] + [(b, q)], angle)

    def spin(self, x, k):
        """the one-body matrix of pure_fermions.spin up to a common sign: D R^T D^dag on modes a, b with D = diag(1, phi), R^T = ((1, -1), (1, 1)) / sqrt 2"""
        for a in (0, 1):
            b = pf.partner(k, a); phi = np.angle(1j * pf.SIGMA[k][b - 2, a])
            for u, v in zip(self.triple(x, a), self.triple(x, b)):
                self.phase(v, -phi)
                i, j = sorted((u, v), key=self.modes.index); s = 1 if i == u else -1
                self.pair(i, j, ["YX"], -s * np.pi / 4); self.pair(i, j, ["XY"], s * np.pi / 4)
                self.phase(v, phi)

    def hop(self, l, angle):
        """one link; with Wilson fermions between the spin rotations"""
        x, y = self.links[l]
        C, n = self.parts()["W"]
        for a in ((0, 1) if self.dirs else (0,)):
            b = pf.partner(self.dirs[l], a) if self.dirs else 0
            z = np.angle(-1j * pf.SIGMA[self.dirs[l]][b - 2, a]) if self.dirs else 0
            fx, fy, k = self.triple(x, a), self.triple(y, b), len(self.g)
            self.place(C, self.link(l) | dict(zip(n, fy)))
            if self.dirs:
                for w in fy: self.phase(w, -z)
            back = mx.dagger(self.g[k:])
            for u, v in zip(fx, fy): self.pair(*sorted((u, v), key=self.modes.index), ["XX", "YY"], angle)
            self.g += back

    def matter(self, angle):
        """all hopping terms; two links in a row with the same two sites and the same direction share the spin rotations"""
        L = range(len(self.links))
        if self.what == "pure":
            for ls in ([[0, 1]] if self.lattice == "circle" else [[l] for l in L]):
                C = pure_hops(self, ls, angle); self.place(C, {w: w for w in self.modes} | {f"{k}_{l}": f"{k}_{l}" for l in ls for k in self.keys})
            return
        for ls in ([[0, 1]] if self.lattice == "circle" else [[l] for l in L]):
            k = len(self.g)
            if self.dirs:
                for x in self.links[ls[0]]: self.spin(x, self.dirs[ls[0]])
            back = mx.dagger(self.g[k:])
            for l in ls: self.hop(l, angle)
            self.g += back

    def mass(self, angle):
        sign = self.mass_signs()
        if self.what != "pure":
            for s, w in zip(sign, self.modes): self.phase(w, -angle * s)
            return
        for s in (1, -1):                                                         # two modes at a time through a + b
            for x in range(self.sites):
                ws = [w for w, t in zip(self.modes, sign) if t == s and w[1] == str(x)]
                for a, b in zip(ws[::2], ws[1::2] + [None]):
                    if b: self.sum(a, b)
                    pq.diag(self, b or a, s, 2 * s, angle)
                    if b: self.sum(a, b, -1)

    def u(self, a, m): self.add("u", a, tuple(map(tuple, np.asarray(m, complex))))

    def mass_signs(self):
        if not self.dirs: return [(-1)**(i // self.N) for i in range(len(self.modes))]
        return [1 if a < 2 else -1 for _ in range(self.sites) for a in pf.ORDER for _ in range(self.N)]

    def build(self, dt):
        """kinetic, loop, hopping, mass; returns the global phase left out"""
        p = self.parts()
        phase = 0
        for l in range(len(self.links)):
            C, const = p["kinetic"](A * dt); self.place(C, self.link(l)); phase += const * A * dt
        todo, end = LOOP[self.lattice]
        for x in todo: self.multiply(*x)
        self.place(p["trace"](-B * dt), self.link(end))
        for a, b, s in todo[::-1]: self.multiply(a, b, -s)
        self.matter(K * dt)
        self.mass(M * dt)
        return phase


def xor(C, ws, tag):
    """parity of bits on a helper wire: a xor b = a + b + a b, 3 T_(3) per step, free to erase by measurement; one mode needs nothing"""
    last = ws[0]
    for i, w in enumerate(ws[1:]):
        new = f"{tag}{i}"; C.lin(new, **{last: 1, w: 1}); C.both_bits(last, w, new); last = new
    return last


def pure_hops(S, ls, t):
    """pure_fermions.step for links of any two sites: the modes of the whole lattice, strings through modes in between, spin rotations shared by the links ls"""
    C = pq.Pure.__new__(pq.Pure)
    C.at, C.dim, C.g, C.free, C.data = {}, {}, [], [], []
    for l in ls:
        for k in S.keys: C.new(f"{k}_{l}")
    for w in S.modes: C.new(w)
    C.keep = list(C.at)
    order, k = S.modes, S.dirs[ls[0]] if S.dirs else 0
    before = C.span(lambda: [pf.spin(C, x, k) for x in S.links[ls[0]]] if k else None)
    before = C.g[before[0]:before[1]]
    pos = {w: i for i, w in enumerate(order)}
    for l in ls:
        x, y = S.links[l]
        X, Y = [S.triple(x, a) for a in ((0, 1) if k else (0,))], [S.triple(y, pf.partner(k, a) if k else 0) for a in ((0, 1) if k else (0,))]
        cyc = frozenset((n[0], n[2]) for n in Y)
        i = len(C.g)
        pf.signs(C, cyc)
        D = pq.Pure(S.name)                                                       # the group element on wires with the names of one link
        for n in Y:
            for w in n: D.new(w)
        D.keep = list(D.at)
        for n in Y: pf.colour(D, S.name, n)
        ren = {q: f"{q}_{l}" for q in S.keys}
        C.free += [(w, k0 + len(C.g)) for w, k0 in D.free]
        for w in D.at:
            if w not in ren: C.new(w)
        C.g += [(g[0], *(ren.get(z, z) if isinstance(z, str) else z for z in g[1:])) for g in D.g]
        pre = C.g[i:]
        pairs = [ab for n, m in zip(X, Y) for ab in zip(n, m)]
        turn = pos[pairs[0][0]] > pos[pairs[0][1]]                                # the closing link of a periodic line: the modes of y come first
        if turn: pairs = [(b, a) for a, b in pairs]
        used = [w for w in order if any(w in ab for ab in pairs)]
        lo, hi = min(pos[w] for w in used), max(pos[w] for w in used)
        out = [w for w in order[lo:hi] if w not in used]                          # these lie between the two modes of every pair
        assert all(min(pos[a], pos[b]) < pos[w] < max(pos[a], pos[b]) for w in out for a, b in pairs)
        q = pf.inversions(tuple(used), tuple(pairs)) ^ cyc
        n0 = C.span(lambda: xor(C, out, "P") if out else None)
        string = [(f"P{len(out) - 2}" if len(out) > 1 else out[0], a) for a, _ in pairs] if out else []

        def flip(): pf.signs(C, q); pf.signs(C, string)
        flip()
        c, s = np.cos(t), -1j * np.sin(t)
        for i, (a, b) in enumerate(pairs):
            z = -1j * pf.SIGMA[k][pf.partner(k, i // 3) - 2, i // 3] if k else 1
            if turn: z = np.conj(z)
            pf.rotate(C, a, b, np.array([[c, s * np.conj(z)], [s * z, c]]))
        flip()
        if out: C.g.extend(pq.dagger(C.g[n0[0]:n0[1]])); pq.clear(C, *(w for w in C.at if w[0] == "P"))
        k1 = len(C.g)
        C.g += pq.dagger(pre)
        pq.clear(C, *(w for w in C.at if w not in C.keep and w[0] != "P"))
        assert k1 < len(C.g)
    C.g += pq.dagger(before)
    return C


@functools.lru_cache(None)
def parts(what, name, small=False):
    """circuits of the step; small: the ones with fewer helper wires where circuits/compact has them"""
    if small:
        p = dict(parts(what, name))
        const = p["kinetic"](1.0)[1]                                              # does not depend on the angle
        if ("kinetic", name) in schedule.CHOSEN[what]: p["kinetic"] = lambda t: (schedule.load(what, "kinetic", name, t), const)
        if ("trace", name) in schedule.CHOSEN[what]: p["trace"] = lambda t: schedule.load(what, "trace", name, t)
        return p
    n = ["fb0", "fb1", "fb2"][:2 if name[0] in "QB" else 3]
    if what == "pure":
        return dict(multiply=pq.multiply(name), kinetic=lambda t: (pq.STEPS["kinetic"][0](name, t), pq.CONST[name]), trace=lambda t: pq.STEPS["trace"][0](name, t))
    if what == "mixed":
        W = mx.Mixed(name)
        for w in n: W.new(w)
        (mx.packed_element if "t" in W.data else mx.group_element)(W, name, n)
        return dict(multiply=mx.multiply(name), kinetic=lambda t: mx.kinetic_step(name, t), trace=lambda t: mx.trace_step(name, t), W=(W, n))
    W = hc.Circuit(hc.bits(name) + n + ["A0", "A1"])
    hc.group_element(W, name, n)
    trace = qasm.catalogue()["trace", name][0]
    return dict(multiply=mu.multiply(name), kinetic=lambda t: kn.kinetic_step(name, t), trace=trace, W=(W, n))


# ---------------------------------------------------------------- exact operators on an array [g_0, .., g_l, occupation]

class Exact:
    """els, lab: matrices and digits of the group elements, in the convention of the circuits"""
    def __init__(self, S, els, lab, particles=None):
        self.els, self.lab, self.links, self.N, self.lattice, self.sites, self.dirs = els, lab, S.links, S.N, S.lattice, S.sites, S.dirs
        self.n, m = len(els), len(S.modes)
        self.p = particles or m // 2
        self.sets = [frozenset(x) for x in itertools.combinations(range(m), self.p)][::-1]
        self.occ = np.array([sum(1 << (m - 1 - i) for i in x) for x in self.sets])                  # first mode = most significant bit
        self.shape = (self.n,) * len(self.links) + (len(self.occ),)
        self.table = np.array([mx.nearest(np.einsum("ij,njk->nik", x, els), els) if self.N == 3 else abs(np.einsum("ij,njk->nik", x, els)[:, None] - els[None]).sum((2, 3)).argmin(1) for x in els])
        self.inv = (self.table == np.flatnonzero((self.table == np.arange(self.n)).all(1))[0]).argmax(1)
        tr = np.trace(els, axis1=1, axis2=2).real
        gamma = np.flatnonzero(abs(tr - max(tr[tr < self.N - 0.01])) < 1e-9)
        self.HE = len(gamma) * np.eye(self.n)
        for c in gamma: self.HE[self.table[:, c], np.arange(self.n)] -= 1
        self.hops = []
        known = {}
        for l, (x, y) in enumerate(self.links):
            key = x, y, self.dirs[l] if self.dirs else 0
            if key not in known: known[key] = self.second(self.one_body(*key))
            self.hops.append(known[key])
        g = np.indices((self.n,) * len(self.links))
        t = self.table
        loop = {"plaquette": lambda: t[t[g[0], g[1]], self.inv[t[g[3], g[2]]]], "ring": lambda: t[g[0], self.inv[g[1]]], "circle": lambda: t[g[0], g[1]],
                "triangle": lambda: t[t[g[0], g[1]], self.inv[g[2]]]}[self.lattice]()
        self.loop = tr[loop]
        bits = (self.occ[:, None] >> np.arange(m)[::-1]) & 1
        self.mass = bits @ np.array(S.mass_signs())

    def one_body(self, x, y, k):
        """h(U) for every group element, modes in the order site, spinor component in ORDER, colour"""
        G = np.zeros((self.sites, self.sites)); G[x, y] = 1
        m = np.eye(1)
        if k:                                                                     # gamma^0 (i gamma^k - 1) / 2
            s, one, o = pf.SIGMA[k], np.eye(2), np.zeros((2, 2))
            g0, gk = np.block([[one, o], [o, -one]]), np.block([[o, s], [-s, o]])
            m = (g0 @ (1j * gk - np.eye(4)) / 2)[np.ix_(pf.ORDER, pf.ORDER)]
        h = np.array([np.kron(G, np.kron(m, U)) for U in self.els])
        return h + h.conj().transpose(0, 2, 1)

    def second(self, h):
        """sum h_ij c_i^dag c_j on the occupations"""
        at, out = {x: i for i, x in enumerate(self.sets)}, np.zeros((len(h), len(self.sets), len(self.sets)), complex)
        for i, j in zip(*np.nonzero(abs(h).max(0) > 1e-14)):
            for col, x in enumerate(self.sets):
                if j not in x or i != j and i in x: continue
                between = sum(min(i, j) < z < max(i, j) for z in x)
                out[:, at[x - {j} | {i}], col] += (-1)**between * h[:, i, j]
        return out

    def on_link(self, psi, l, m):
        return np.moveaxis(np.tensordot(m, psi, (1, l)), 0, l)

    def on_modes(self, psi, l, h):
        x = np.moveaxis(psi, l, 0); s = x.shape
        return np.moveaxis((x.reshape(s[0], -1, s[-1]) @ h.swapaxes(1, 2)).reshape(s), 0, l)

    def step(self, psi, dt):
        ex = lambda h, t: (lambda w, v: (v * np.exp(-1j * t * w)[..., None, :]) @ v.conj().swapaxes(-1, -2))(*np.linalg.eigh(h))
        if getattr(self, "last", None) != dt: self.last, self.E, self.W = dt, ex(self.HE, A * dt), [ex(h, K * dt) for h in self.hops]
        for l in range(len(self.links)): psi = self.on_link(psi, l, self.E)
        psi = psi * np.exp(1j * B * dt * self.loop)[..., None]
        for l in range(len(self.links)): psi = self.on_modes(psi, l, self.W[l])
        return psi * np.exp(-1j * M * dt * self.mass)

    def H(self, psi):
        out = psi * (M * self.mass - B * self.loop[..., None])
        for l in range(len(self.links)): out = out + A * self.on_link(psi, l, self.HE) + K * self.on_modes(psi, l, self.hops[l])
        return out

    def evolve(self, psi, t, parts=10):
        for _ in range(parts):
            term = psi
            for k in range(1, 60):
                term = self.H(term) * (-1j * t / parts / k); psi = psi + term
                if np.linalg.norm(term) < 1e-15: break
        return psi

    def gauge(self, psi, om):
        """g_xy -> om_x g om_y^-1, psi_x -> om_x psi_x"""
        for l, (x, y) in enumerate(self.links):
            to = self.table[self.table[om[x]], self.inv[om[y]]]
            new = np.empty_like(psi); np.moveaxis(new, l, 0)[to] = np.moveaxis(psi, l, 0); psi = new
        return np.einsum("ab,...b->...a", self.fock_rotation(om), psi)

    def fock_rotation(self, om):
        """matrix of minors of the one-body rotation"""
        spin = np.eye(4 if self.dirs else 1)
        U = sum(np.kron(np.diag(np.arange(self.sites) == x), np.kron(spin, self.els[om[x]])) for x in range(self.sites))
        rows = np.array([sorted(x) for x in self.sets])
        return np.linalg.det(U[rows[:, None, :, None], rows[None, :, None, :]])


# ---------------------------------------------------------------- files and checks

def write(case, C, phase, folder="circuits/trotter"):
    tag = case.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = pathlib.Path(folder) / (tag + (".qasm" if C.what == "qubit" else ".txt"))
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"one Trotter step, {case}{f', directions of the links {C.dirs}' if C.dirs else ''}: A = {A}, B = {B}, K = {K}, M = {M}, dt = {DT}; global phase left out: {-phase:.17g}; see swiftbot/experiments/trotter.py"
    if C.what == "qubit":
        num = {w: i for i, w in enumerate(C.at)}
        out = ["OPENQASM 2.0;", 'include "qelib1.inc";', "// " + head, "// wires: " + " ".join(C.at), f"qreg q[{len(num)}];"]
        out += [f"{'u1' if g[0] == 'phase' else 'rz'}({g[2]:.17g}) q[{num[g[1]]}];" if g[0] in ("rz", "phase") else f"{g[0]} " + ",".join(f"q[{num[w]}]" for w in g[1:]) + ";" for g in C.g]
    elif C.what == "pure":
        out = ["# " + head, "parameter -"] + [f"wire {w} 3 {'data' if w in C.data else 'ancilla'}" for w in C.at]
        out += [f"u {g[1]} " + " ".join(f"{x.real:.17g} {x.imag:.17g}" for x in np.array(g[2]).reshape(-1)) if g[0] == "u" else " ".join(map(str, g)) for g in C.g]
    else:
        out = ["# " + head, "parameter -"] + [f"wire {w} {C.dim[w]} {'data' if w in C.data else 'ancilla'}" for w in C.at]
        out += [f"{g[0]} {g[1]} {g[2]:.17g} 0" if g[0] in ("rz", "phase") else " ".join(map(str, g)) for g in C.g]
    path.write_text("\n".join(out) + "\n")
    return path


def read(path, C):
    """the gates of the file, on the wires of C"""
    if C.what != "qubit":
        D = (mx if C.what == "mixed" else pq).read(path, 0.0)
        assert D.at == C.at and D.dim == C.dim
        return D.g
    names, out = list(C.at), []
    for line in open(path):                                                       # flat file: one gate per line, no definitions
        if not line.startswith(("x ", "h ", "cx ", "ccx ", "rz(", "u1(")): continue
        op, args = line.rstrip(";\n").split(" ")
        ws = [names[int(a[2:-1])] for a in args.split(",")]
        out.append((op, *ws) if "(" not in op else ("phase" if op[0] == "u" else "rz", ws[0], float(op[3:-1])))
    return out


DT = 0.2


def group(what, name):
    if what == "pure": return pq.elements(name)
    lab = np.array(list(np.ndindex(*(hp.LEVELS[k] for k in hp.SHAPE[name]))))
    if what == "mixed": return mx.elements(name)[0], lab
    m = hp.matrices()
    return np.array([functools.reduce(np.matmul, [np.linalg.matrix_power(m[k], d) for k, d in zip(hp.SHAPE[name], x)]) for x in lab]), lab


def digits(C, ex):
    """{wire: value} for the data wires, arrays of the shape of the state"""
    out, L, keys = {}, len(ex.links), list(pq.KEYS[C.name] if C.what == "pure" else hp.SHAPE[C.name])
    axis = lambda v, i: np.broadcast_to(v.reshape((-1,) + (1,) * (L - i)), ex.shape)
    for l in range(L):
        for i, k in enumerate(keys):
            v = ex.lab[:, i]
            if C.what == "qubit" and hp.LEVELS[k] == 3: out[f"{k}h_{l}"], out[f"{k}l_{l}"] = axis(v >> 1, l), axis(v & 1, l)
            else: out[f"{k}_{l}"] = axis(v, l)
    m = len(C.modes)
    for i, w in enumerate(C.modes): out[w] = axis(ex.occ >> (m - 1 - i) & 1, L)
    assert list(out) == C.data
    return out


def simulate(C, start, amp, see):
    """(key of the data wires, amplitude) at the end; every helper wire must be 0"""
    base = {w: 2**i for i, w in enumerate(C.modes)}
    s = 2**len(C.modes)
    for w in C.data:
        if w not in base: base[w] = s; s *= C.dim[w]
    assert s < 2**63
    if C.what == "pure" or sum(np.log2(C.dim[w]) for w in C.at) > 62:
        x = np.zeros((amp.size, len(C.at)), np.int8)
        for w, v in start.items(): x[:, C.at[w]] = v.reshape(-1)
        x, out = pf.run(C, x, amp.reshape(-1), 10**9, see)
        get = lambda w: x[:, C.at[w]].astype(np.int64)
    else:
        st = mx.strides(C)
        idx, out = mx.run(C.g, C, sum(v * st[w] for w, v in start.items()).reshape(-1), amp.reshape(-1), see)
        get = lambda w: idx // st[w] % C.dim[w]
    bad = np.zeros(len(out), bool)
    for w in C.at:
        if w not in C.data: bad |= get(w) != 0
        elif w in C.modes: bad |= get(w) > 1
    assert np.linalg.norm(out[bad]) < 1e-9
    return sum(get(w) * base[w] for w in C.data), out, sum(v * base[w] for w, v in start.items()).reshape(-1)


def expected(C, which):
    """counts of the step from the parts"""
    what, name, L, sites = C.what, C.name, len(C.links), C.sites
    n = {k: getattr(rs, what)(k, name)[which] for k in ("kinetic", "trace", "multiply", "hopping")}
    if C.small: n |= {k: v["n"] if which == "n" else rs.verify(what, k, name, schedule.load(what, k, name, 0.7))[1][which] for k, v in schedule.compact(what, name).items()}
    out = [(L, n["kinetic"]), (1, n["trace"]), (2 * len(LOOP[C.lattice][0]), n["multiply"])]
    comps = 4 if C.dirs else 1
    out.append((sites, {"diag": 2 * comps if C.dirs is None else 6} if what == "pure" else {"rot": comps * C.N}))
    if not C.dirs: out.append((L, n["hopping"]))
    elif what == "pure":
        out += [(1, rs.pure(f"wilson{k}", name)[which]) for k in C.dirs]
        if C.lattice == "circle": out.append((-4, rs.pure(f"spin{C.dirs[0]}", name)[which]))
    else: out += [(2 * L, n["hopping"]), (4 * (1 if C.lattice == "circle" else L), {"T": 4 * C.N})]
    between = {"circle": comps * C.N, "triangle": C.N}.get(C.lattice, 0)          # modes under the string of the last link; hopping pairs: 6 for Wilson fermions, else 3
    if what == "pure" and between: out.append((1, {"T3": 6 * (between - 1), "R": 2 * (6 if C.dirs else 3)}))
    return rs.combine(out)


def check(case, dt=DT):
    what, name, lattice, opt = CASES[case]
    C = Step(what, name, lattice, **opt)
    phase = C.build(dt)
    C.g = read(write(case, C, phase), C)
    ex = Exact(C, *group(what, name), opt.get("n"))
    psi = rs.random(int(np.prod(ex.shape))).reshape(ex.shape); psi /= np.linalg.norm(psi)
    want = ex.step(psi, dt)
    start, out = digits(C, ex), {}

    def run(see): out["r"] = simulate(C, start, psi, see)
    r = rs.classify(C, run, set(C.data))
    j, amp, i = out["r"]
    err = kn.distance(j, amp * np.exp(-1j * phase), i, want.reshape(-1))
    which = "old" if opt.get("n") or what == "pure" else "n"                      # which gates only erase depends on the occupations in the state: then compare the plain gate counts
    r["compare"], add = r[which], expected(C, which)
    om = np.random.default_rng(7).integers(1, ex.n, size=ex.sites)
    cov = np.linalg.norm(ex.step(ex.gauge(psi, om), dt) - ex.gauge(want, om))
    return err, cov, r, add, ex, psi, C


def convergence(ex, psi, t=0.2):
    true = ex.evolve(psi, t)
    errs = []
    for n in (1, 2, 4, 8):
        x = psi
        for _ in range(n): x = ex.step(x, t / n)
        errs.append(np.linalg.norm(x - true))
    return errs


def main() -> None:
    for case in sys.argv[1:] or CASES:
        err, cov, r, add, ex, psi, C = check(case)
        show = lambda n: ", ".join(f"{v:g} {k}" for k, v in n.items() if v)
        print(f"{case}: {len(C.g)} gates, {psi.size} amplitudes, circuit against exact exponentials {err:.0e}, gauge transformation {cov:.0e}; {show(r['compare'])}; "
              f"{'equal to the sum of the parts' if r['compare'] == add else 'PARTS GIVE ' + show(add)}; {r['qubits']} qubits, {r['qutrits']} qutrits at once, {r['layers']} layers, {r['rot']} of them rotations", flush=True)
        print("   error against exp(-i H t), t = 0.2, with 1, 2, 4, 8 steps: " + ", ".join(f"{x:.4f}" for x in convergence(ex, psi)), flush=True)


if __name__ == "__main__":
    main()
