"""One whole Trotter step on a tiny lattice as a single circuit, put together from the circuits of this folder with one shared set of helper wires.

    python -m swiftbot.experiments.trotter [CASE]

H = A sum_links H_E - B Re tr(loop) + K sum_links (psi_x^dag U psi_y + h.c.) + M sum_x (-1)^x psi_x^dag psi_x, H_E = sum over gamma in Gamma of (1 - R(gamma)).
Lattices: "plaquette", sites 0..3, links 0->1, 1->2, 3->2, 0->3, loop g0 g1 g2^-1 g3^-1; "ring", sites 0, 1 and two links 0->1, loop g0 g1^-1.
All modes are in one Jordan-Wigner order, so the strings through other sites are part of the circuit (Clifford).
Checked for each case: the file read back against the product of the exact exponentials on a random state (all links, half filling); the step commutes with a random gauge
transformation of every site; helper wires end in 0; the counts are the sum of the parts used in resources.py. The error against exp(-i H t) must halve with the step.
"""
import functools
import pathlib
import sys

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import hopping_circuit as hc
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import mixed as mx
from swiftbot.experiments import multiply as mu
from swiftbot.experiments import qasm
from swiftbot.experiments import resources as rs
from swiftbot.experiments import schedule

A, B, K, M = 0.13, 0.9, 0.7, 0.4
LATTICE = {"plaquette": [(0, 1), (1, 2), (3, 2), (0, 3)], "ring": [(0, 1), (0, 1)]}
LOOP = {"plaquette": ([(3, 2, 1), (0, 1, 1), (2, 1, -1)], 1), "ring": ([(1, 0, -1)], 0)}    # (control, target, direction), link the trace is taken on
CASES = {"Q8 plaquette": ("qubit", "Q8", "plaquette"), "Delta(27) ring qubit": ("qubit", "Delta(27)", "ring"), "Delta(27) ring mixed": ("mixed", "Delta(27)", "ring"),
         **{f"{g} ring {w}": (w, g, "ring") for g in ("Delta(54)", "Sigma(36x3)", "Sigma(72x3)") for w in ("qubit", "mixed")},
         **{f"{g} ring {w} compact": (w, g, "ring", True) for g in ("Delta(27)", "Sigma(216x3)") for w in ("qubit", "mixed")}}    # kinetic and trace from circuits/compact


class Step(mx.Mixed):
    def __init__(self, what, name, lattice, small=False):
        self.small = small
        self.at, self.dim, self.g = {}, {}, []
        self.what, self.name, self.links = what, name, LATTICE[lattice]
        self.lattice, self.N = lattice, 2 if name[0] in "QB" else 3
        self.keys = hc.bits(name) if what == "qubit" else list(hp.SHAPE[name])
        for l in range(len(self.links)):
            for k in self.keys: self.new(f"{k}_{l}", 2 if what == "qubit" else hp.LEVELS[k])
        self.sites = 1 + max(max(x) for x in self.links)
        self.modes = [self.new(f"fa{x}{c}") for x in range(self.sites) for c in range(self.N)]
        self.data = list(self.at)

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

    def multiply(self, a, b, sign):
        C = parts(self.what, self.name, self.small)["multiply"]
        self.place(C, self.link(a, "1") | self.link(b), C.g if sign > 0 else mx.dagger(C.g))

    def hop(self, l, angle):
        x, y = self.links[l]
        C, n = parts(self.what, self.name, self.small)["W"]
        fx, fy = ([f"fa{s}{c}" for c in range(self.N)] for s in (x, y))
        where = self.link(l) | dict(zip(n, fy))
        self.place(C, where)
        for a, b in zip(fx, fy):
            i, j = sorted((self.modes.index(a), self.modes.index(b)))
            for p in "XY": self.pauli([(self.modes[i], p)] + [(w, "Z") for w in self.modes[i + 1:j]] + [(self.modes[j], p)], angle)
        self.place(C, where, mx.dagger(C.g))

    def build(self, dt):
        """kinetic, loop, hopping link by link, mass; returns the global phase left out"""
        p = parts(self.what, self.name, self.small)
        phase = 0
        for l in range(len(self.links)):
            C, const = p["kinetic"](A * dt); self.place(C, self.link(l)); phase += const * A * dt
        todo, end = LOOP[self.lattice]
        for x in todo: self.multiply(*x)
        self.place(p["trace"](-B * dt), self.link(end))
        for a, b, s in todo[::-1]: self.multiply(a, b, -s)
        for l in range(len(self.links)): self.hop(l, K * dt)
        for i, w in enumerate(self.modes): self.phase(w, -M * dt * (-1)**(i // self.N))
        return phase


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
    def __init__(self, name, lattice):
        M_, keys = hp.matrices(), hp.SHAPE[name]
        self.links, self.N = LATTICE[lattice], 2 if name[0] in "QB" else 3
        self.lab = np.array(list(np.ndindex(*(hp.LEVELS[k] for k in keys))))
        power = lambda k, d: np.linalg.matrix_power(M_[k], d)
        self.power = power
        self.keys, self.n = keys, len(self.lab)
        self.sites = 1 + max(max(x) for x in self.links)
        m = self.sites * self.N
        occ = np.arange(2**m)
        self.occ = occ[np.array([bin(i).count("1") for i in occ]) == m // 2]                  # half filling; first mode = most significant bit
        self.f = [x[:, :] for x in hp.fock(m)]
        self.lattice, self.shape = lattice, (self.n,) * len(self.links) + (len(self.occ),)

    def prepare(self, els):
        """els: matrices in the order of lab, in the convention of the circuits (y = 2 means D0^-1 for the mixed ones)"""
        self.els = els
        self.table = np.array([mx.nearest(np.einsum("ij,njk->nik", x, els), els) if self.N == 3 else abs(np.einsum("ij,njk->nik", x, els)[:, None] - els[None]).sum((2, 3)).argmin(1) for x in els])
        self.inv = (self.table == np.flatnonzero((self.table == np.arange(self.n)).all(1))[0]).argmax(1)
        tr = np.trace(els, axis1=1, axis2=2).real
        gamma = np.flatnonzero(abs(tr - max(tr[tr < self.N - 0.01])) < 1e-9)
        self.HE = len(gamma) * np.eye(self.n)
        for c in gamma: self.HE[self.table[:, c], np.arange(self.n)] -= 1
        ix = np.ix_(self.occ, self.occ)
        self.hops = []
        pair = {}
        for x, y in self.links:
            if (x, y) not in pair:
                b = np.array([[(self.f[x * self.N + i].T @ self.f[y * self.N + j])[ix] for j in range(self.N)] for i in range(self.N)])
                h = np.einsum("nij,ijab->nab", els, b)
                pair[x, y] = h + h.conj().transpose(0, 2, 1)
            self.hops.append(pair[x, y])
        g = np.indices((self.n,) * len(self.links))
        t = self.table
        loop = t[t[g[0], g[1]], self.inv[t[g[3], g[2]]]] if self.lattice == "plaquette" else t[g[0], self.inv[g[1]]]
        self.loop = tr[loop]
        bits = (self.occ[:, None] >> np.arange(self.sites * self.N)[::-1]) & 1
        self.mass = bits @ np.repeat([(-1)**x for x in range(self.sites)], self.N)
        return self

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
        m = self.sites * self.N
        U = np.zeros((m, m), complex)
        for x in range(self.sites): U[x * self.N:(x + 1) * self.N, x * self.N:(x + 1) * self.N] = self.els[om[x]]
        rows = np.array([[i for i in range(m) if o >> (m - 1 - i) & 1] for o in self.occ])
        return np.linalg.det(U[rows[:, None, :, None], rows[None, :, None, :]])


# ---------------------------------------------------------------- files and checks

def write(case, C, phase, folder="circuits/trotter"):
    tag = case.lower().replace(" ", "_").replace("(", "").replace(")", "")
    path = pathlib.Path(folder) / (tag + (".qasm" if C.what == "qubit" else ".txt"))
    path.parent.mkdir(parents=True, exist_ok=True)
    head = f"one Trotter step, {case}: A = {A}, B = {B}, K = {K}, M = {M}, dt = {DT}; global phase left out: {-phase:.17g}; see swiftbot/experiments/trotter.py"
    if C.what == "qubit":
        num = {w: i for i, w in enumerate(C.at)}
        out = ["OPENQASM 2.0;", 'include "qelib1.inc";', "// " + head, "// wires: " + " ".join(C.at), f"qreg q[{len(num)}];"]
        out += [f"{'u1' if g[0] == 'phase' else 'rz'}({g[2]:.17g}) q[{num[g[1]]}];" if g[0] in ("rz", "phase") else f"{g[0]} " + ",".join(f"q[{num[w]}]" for w in g[1:]) + ";" for g in C.g]
    else:
        out = ["# " + head, "parameter -"] + [f"wire {w} {C.dim[w]} {'data' if w in C.data else 'ancilla'}" for w in C.at]
        out += [f"{g[0]} {g[1]} {g[2]:.17g} 0" if g[0] in ("rz", "phase") else " ".join(map(str, g)) for g in C.g]
    path.write_text("\n".join(out) + "\n")
    return path


def read(path, C):
    """the gates of the file, on the wires of C"""
    if C.what == "mixed":
        D = mx.read(path, 0.0)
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


def check(case, dt=DT):
    what, name, lattice, *small = CASES[case]
    C = Step(what, name, lattice, *small)
    phase = C.build(dt)
    C.g = read(write(case, C, phase), C)
    ex = Exact(name, lattice)
    els = mx.elements(name)[0] if what == "mixed" else np.array([np.linalg.multi_dot([np.eye(ex.N)] * 2 + [ex.power(k, d) for k, d in zip(ex.keys, x)]) for x in ex.lab])
    ex.prepare(els)
    psi = rs.random(int(np.prod(ex.shape))).reshape(ex.shape); psi /= np.linalg.norm(psi)
    want = ex.step(psi, dt)
    st = mx.strides(C)
    if what == "qubit":
        per = lambda l: sum(((ex.lab[:, i] >> s & 1) * st[f"{k}{'hl'[1 - s] if hp.LEVELS[k] == 3 else ''}_{l}"] for i, k in enumerate(ex.keys) for s in range(2 if hp.LEVELS[k] == 3 else 1)))
    else: per = lambda l: sum(ex.lab[:, i] * st[f"{k}_{l}"] for i, k in enumerate(ex.keys))
    m = len(C.modes)
    idx = sum((ex.occ >> (m - 1 - i) & 1) * st[w] for i, w in enumerate(C.modes))
    for l in reversed(range(len(ex.links))): idx = per(l).reshape((-1,) + (1,) * idx.ndim) + idx[None]
    out = {}

    def run(see): out["r"] = mx.run(C.g, C, idx.reshape(-1), psi.reshape(-1), see)
    r = rs.classify(C, run, set(C.data))
    j, amp = out["r"]
    err = kn.distance(j, amp * np.exp(-1j * phase), idx.reshape(-1), want.reshape(-1))
    # sum of the parts
    L, muls = len(ex.links), 2 * len(LOOP[lattice][0])
    n = {k: getattr(rs, what)(k, name)["n"] for k in ("kinetic", "trace", "multiply", "hopping")}
    if small: n |= {k: v["n"] for k, v in schedule.compact(what, name).items()}
    add = rs.combine([(L, n["kinetic"]), (1, n["trace"]), (muls, n["multiply"]), (L, n["hopping"]), (1, {"rot": m})])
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
        print(f"{case}: {len(C.g)} gates, {psi.size} amplitudes, circuit against exact exponentials {err:.0e}, gauge transformation {cov:.0e}; {show(r['n'])}; "
              f"{'equal to the sum of the parts' if r['n'] == add else 'PARTS GIVE ' + show(add)}; {r['qubits']} qubits, {r['qutrits']} qutrits at once, {r['layers']} layers, {r['rot']} of them rotations", flush=True)
        print("   error against exp(-i H t), t = 0.2, with 1, 2, 4, 8 steps: " + ", ".join(f"{x:.4f}" for x in convergence(ex, psi)), flush=True)


if __name__ == "__main__":
    main()
