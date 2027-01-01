"""Resources of the lattice gauge circuits with measured uncomputation: gate counts, qubits in use at the same time, layers.

    python -m swiftbot.experiments.resources [qubit|mixed|pure|totals] [GROUP ...]

A gate that always leaves its target in 0 only erases a value that the other wires still determine. Such a gate is replaced by a measurement of the target in the Fourier basis and a phase
correction. Which gates do this is not read off the construction: the circuit is run on a random superposition of all its inputs and the target is looked at.
- Toffoli: 4 T with a clean target (AND, arXiv:1212.5069, arXiv:1709.06648). Not clean: AND on a helper qubit, CNOT, erase: also 4 T. Erasing: correction CZ, free.
- k += a b (4 T_(3)) and k += a^2 (3 T_(3)): erasing has a correction omega^(m a b) or omega^(m a^2), Clifford, free.
- e23 (a bit exchanges two levels of a qutrit) is the controlled charge conjugation L(C) of arXiv:2505.18265, up to qutrit shifts: one entangler. Erasing would need L(C) again: no gain.
- e32 (qutrit value v flips a qubit): 3 T_(3) write e = [a = v] = 1 - (a - v)^2 on a qutrit; one L(C) from a qubit |+> exchanges 0 and 1 of e; measuring e leaves [a = v] on the qubit. If the target was
  not clean: CNOT, then erase that qubit. Erasing the flag needs R = diag(1, 1, -1) up to a shift, half of the time.
Everything else is counted as before.
"""
import functools
import itertools
import math
import sys

import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import mixed as mx

KEYS = ("AND", "T", "rot", "T3", "E", "R", "diag", "other")
PI = np.pi


def blocks(gates):
    """{last gate: (first gate, target)} of the pieces f3(k), sums and T_(3), f3(k)^-1 that act as k += (quadratic form of the other wires), exactly"""
    out, i = {}, 0
    while i < len(gates):
        if gates[i][0] == "f3":
            k, j = gates[i][1], i + 1
            while j < len(gates) and gates[j][0] in ("sum", "t3", "z3"): j += 1
            if i + 1 < j < len(gates) and gates[j][:3] == ("f3", k, -gates[i][2]) and quadratic(tuple(gates[i:j + 1]), k): out[j] = i, k
        i += 1
    return out


def quadratic(gates, k):
    ws = [k] + sorted({w for g in gates for w in (g[1:3] if g[0] == "sum" else g[1:2])} - {k})
    ren = {w: str(i) for i, w in enumerate(ws)}
    return _quadratic(tuple((g[0], ren[g[1]], ren[g[2]], g[3]) if g[0] == "sum" else (g[0], ren[g[1]], g[2]) for g in gates), len(ws))


@functools.lru_cache(None)
def _quadratic(gates, n):
    if n > 4: return False
    C = mx.Mixed.__new__(mx.Mixed)
    C.at, C.dim, C.g = {}, {}, []
    for i in range(n): C.new(str(i), 3)
    N, F = 3**(n - 1), []
    for x in range(3**n):                                                         # wire 0 is the target, most significant digit
        i, a = mx.run(gates, C, np.array([x]), np.ones(1, complex))
        if len(i) != 1 or abs(a[0] - 1) > 1e-9 or i[0] % N != x % N: return False
        F.append((i[0] // N - x // N) % 3)
    F = np.array(F).reshape(3, N)
    if (F != F[0]).any(): return False
    dig = np.array(list(itertools.product(range(3), repeat=n - 1)))
    f, step = {tuple(d): v for d, v in zip(dig, F[0])}, np.eye(n - 1, dtype=int)
    D = lambda g, e: {d: (g[tuple((np.array(d) + e) % 3)] - g[d]) % 3 for d in g}
    return all(not any(D(D(D(f, a), b), c).values()) for a in step for b in step for c in step)


def erasing(g, block, clean, data):
    """the blocks that only erase: k += Q1, k += Q2, ... on a wire k that nothing reads in between and that is 0 in the end. One measurement of k in the Fourier basis before the first of them, then
    a phase omega^(m Q) in place of each. For a data wire (a mode) only a block that leaves it at 0 itself: some inputs are samples, where a mode can be 0 by chance"""
    free, state, start = set(), {}, {j: i for j, (i, _) in block.items()}
    i = len(g) - 1
    while i >= 0:                                                                 # state[k]: from here on k is only added to, and ends at 0
        if i in block:
            k = block[i][1]
            if clean[i][1] and k not in data: state[k] = True
            if clean[i][1] or state.get(k): free.add(i)
            for x in g[start[i]:i + 1]:
                for w in x[1:3] if x[0] == "sum" else x[1:2]:
                    if w != k: state[w] = False
            i = start[i] - 1; continue
        x = g[i]
        if x[0] == "sum":
            if clean[i][1] and x[2] not in data: state[x[2]] = True
            state[x[1]] = False
        elif x[0] == "add":
            if clean[i][1] and x[1] not in data: state[x[1]] = True
        else:
            for w in x[1:]:
                if isinstance(w, str): state[w] = False
        i -= 1
    return free


def classify(C, run, data):
    """(counts, peak qubits, peak qutrits, (layers, of them rotations), counts with every Toffoli and T_(3) paid). run(see) simulates C.g; data: wires that are never helpers"""
    g, block, live, zero, seen = C.g, blocks(C.g), [], {w: True for w in C.at}, [0]
    clean = []                                                                    # per gate: target 0 before, target 0 after

    def target(x): return x[2] if x[0] in ("sum", "e23") else x[3] if x[0] == "e32" else x[-1] if x[0] in ("x", "cx", "ccx") else x[1]

    def see(get):
        i = seen[0]; seen[0] += 1
        if i:
            w = target(g[i - 1]); before = zero[w]
            zero[w] = not get(w).any(); clean.append((before, zero[w]))
        else:
            for w in C.at: zero[w] = not get(w).any()
        live.append({w for w in C.at if w in data or not zero[w]})
    run(see)
    assert len(clean) == len(g)
    free = erasing(g, block, clean, data)
    n, old = dict.fromkeys(KEYS, 0), dict.fromkeys(KEYS, 0)
    extra, owner = [(0, 0)] * len(g), {}
    for j, (i, _) in block.items():
        for m in range(i, j + 1): owner[m] = j
    at, end = dict.fromkeys(C.at, (0, 0, 0)), None                                # time, layers, rotation layers of the longest path to a wire
    for i, x in enumerate(g):
        op, (b, a), w = x[0], clean[i], 0
        if op == "ccx":
            old["AND"] += 1; w = not a; n["AND"] += w
            if w and not b: extra[i] = 1, 0
        elif op in ("rz", "phase"):
            k = x[2] / (PI / 4)
            if abs(k - round(k)) > 1e-9: n["rot"] += 1; old["rot"] += 1; w = "rot"
            elif round(k) % 2: n["T"] += 1; old["T"] += 1; w = 1
        elif op == "t3":
            old["T3"] += 1; w = owner.get(i) not in free; n["T3"] += w
        elif op == "e23": n["E"] += 1; old["E"] += 1; w = 1
        elif op == "e32":
            old["E"] += 1; w = 1
            if not a: n["E"] += 1; n["T3"] += 3; extra[i] = (0, 1) if b else (1, 1); w = 3
            if not b or a: n["R"] += 0.5; w = w + (0 if a else 1)
        elif op == "r": n["R"] += 1; old["R"] += 1; w = 1
        elif op == "u":
            m = np.array(x[2]); s = "diag" if abs(m - np.diag(np.diag(m))).max() < 1e-12 else "other"
            n[s] += 1; old[s] += 1; w = "rot"
        ws = x[1:] if op in ("x", "cx", "ccx") else x[1:3] if op in ("sum", "e23") else (x[1], x[3]) if op == "e32" else x[1:2]
        t = max(at[v] for v in ws)
        t = (t[0] + ROT, t[1] + 1, t[2] + 1) if w == "rot" else (t[0] + int(w), t[1] + int(w), t[2])
        for v in ws: at[v] = t
    q = [sum(C.dim[w] == 2 for w in s) for s in live]
    t = [sum(C.dim[w] == 3 for w in s) for s in live]
    both = [(max(q[i], q[i + 1]) + extra[i][0], max(t[i], t[i + 1]) + extra[i][1]) for i in range(len(g))]
    end = max(at.values())
    return dict(n=n, qubits=max(b[0] for b in both), qutrits=max(b[1] for b in both), wires=max(a + b for a, b in both), all=len(C.at), layers=end[1], rot=end[2], time=end[0], old=old)


ROT = 73                                                                          # T per rotation at 2^-55, one after the other


# ---------------------------------------------------------------- the circuits and their inputs

@functools.lru_cache(None)
def qubit(kind, name):
    from swiftbot.experiments import multiply as mu
    from swiftbot.experiments import qasm
    build, x, *_ = qasm.catalogue()[kind, name]
    C = build(x); C.dim = dict.fromkeys(C.at, 2)
    if kind == "multiply":
        _, idx = mu.table(name)
        m = len(qasm.kn.bits(name)); i = ((np.repeat(idx, len(idx)) << m) | np.tile(idx, len(idx))) << (len(C.at) - 2 * m)
        v, data = random(len(i)), C.data
    else:
        i, v, _ = qasm.exact(kind, name, len(C.at), x)
        data = [w for w in C.at if w in qasm.kn.bits(name) or (kind == "hopping" and w[0] in "fg" and w[1:].isdigit())]
    return classify(C, lambda see: mx.run(C.g, C, i, v, see), set(data))


def random(n):
    r = np.random.default_rng(0)
    return r.normal(size=n) + 1j * r.normal(size=n)


@functools.lru_cache(None)
def mixed(kind, name):
    C = mx.STEPS[kind][0](name, 0.7)
    _, lab = mx.elements(name)
    N, data = len(lab), set(C.data)
    if kind == "multiply":
        i = (mx.index(C, lab, "1")[:, None] + mx.index(C, lab)[None]).reshape(-1)
    elif kind == "hopping":
        st = mx.strides(C); modes = [w for w in C.at if w[:2] in ("fa", "fb")]; data |= set(modes)
        i = (mx.index(C, lab)[:, None] + sum((np.arange(64) >> k & 1) * st[m] for k, m in enumerate(modes))[None]).reshape(-1)
    else: i = mx.index(C, lab)
    return classify(C, lambda see: mx.run(C.g, C, i, random(len(i)), see), data)


@functools.lru_cache(None)
def pure(kind, name):
    """kind also 'wilson1' .. 'wilson3', 'spin1' .. 'spin3' (the spin rotation of one site) and 'core1' .. 'core3' (the Wilson hop between the spin rotations)"""
    from swiftbot.experiments import pure_fermions as pf
    from swiftbot.experiments import pure_qutrit as pq
    _, lab = pq.elements(name)
    if kind in pq.STEPS:
        C = pq.STEPS[kind][0](name, 0.7)
        i = (mx.index(C, lab, "1")[:, None] + mx.index(C, lab)[None]).reshape(-1) if kind == "multiply" else mx.index(C, lab)
        return classify(C, lambda see: pq.run(C.g, C, i, random(len(i)), see), set(C.data))
    k = int(kind[-1]) if kind[-1].isdigit() else 0
    if kind[:4] == "spin":
        C = pq.Pure(name)
        for w in pf.modes(): C.new(w)
        pf.spin(C, "x", k)
    else: C = pf.step(name, 0.7, k, kind[:4] != "core")
    rng, m = np.random.default_rng(0), pf.modes(k)
    n, filled = (600, 0.5) if not k else (200, 0.3) if kind[:4] == "core" else (100, 0.09)    # larger samples give the same counts; 24 states miss up to 4 T_(3)
    x = np.zeros((n, len(C.at)), np.int8)
    for w, d in zip(C.data, lab[rng.integers(len(lab), size=n)].T): x[:, C.at[w]] = d
    x[:, [C.at[w] for w in m]] = rng.random((n, len(m))) < filled
    x = np.unique(x, axis=0)
    return classify(C, lambda see: pf.run(C, x, random(len(x)), 6000000, see), set(C.data) | set(m))


@functools.lru_cache(None)
def spin(k, N):
    """spin rotation of one site on 4 N mode qubits, on all occupations"""
    from swiftbot.experiments.trotter import Step
    C = Step("qubit", "Q8" if N == 2 else "Delta(27)", "ring", dirs=(k, k))
    ws = C.modes[:4 * N]
    C.at, C.dim, C.g = {w: i for i, w in enumerate(ws)}, dict.fromkeys(ws, 2), []
    C.spin(0, k)
    return classify(C, lambda see: mx.run(C.g, C, np.arange(2**len(ws)), random(2**len(ws)), see), set(ws))


# ---------------------------------------------------------------- the benchmark of lgt_cost.py

def combine(parts):
    return {k: sum(f * n.get(k, 0) for f, n in parts) for k in KEYS}


def verify(what, kind, name, C, x=0.7):
    """(state error, classify) of a kinetic step or trace gate given as a circuit, up to a global phase, on a random state over all group elements"""
    if what == "pure":
        from swiftbot.experiments import schedule3
        return schedule3.verify(kind, name, C, x)
    from swiftbot.experiments import qasm
    if what == "qubit": i, v, want = qasm.exact(kind, name, len(C.at), x); data = qasm.kn.bits(name)
    else:
        els, lab = mx.elements(name)
        i, data = mx.index(C, lab), [w for w in C.at if w in hp.SHAPE[name]]
        v = random(len(i)); v /= np.linalg.norm(v)
        if kind == "trace": want = v * np.exp(-1j * x * np.trace(els, axis1=1, axis2=2).real)
        else:
            e, B = np.linalg.eigh(mx.hamiltonian(name)); want = B @ (np.exp(-1j * x * e) * (B.conj().T @ v))
    out = {}

    def run(see): out["r"] = mx.run(C.g, C, i, v, see)
    r = classify(C, run, set(data))
    j, a = out["r"]
    k, at = np.unique(np.concatenate([i, j]), return_inverse=True)
    p, q = np.zeros(len(k), complex), np.zeros(len(k), complex)
    p[at[:len(i)]], q[at[len(i):]] = want, a
    z = np.vdot(q, p)
    return np.linalg.norm(p - q * z / abs(z)), r


def per_link(what, name, matter, which="n"):
    """counts per link and step; matter None, 'S' (staggered), 'W1' (Wilson, r = 1) or 'I' (pure gauge, improved)"""
    from swiftbot.experiments.lgt_cost import D
    f = lambda kind: globals()[what](kind, name)[which]
    d, n = D - 1, 2 if name[0] in "QB" else 3
    parts = [(1, f("kinetic")), (d / 2, f("trace")), (3 * d, f("multiply"))]
    if matter == "I": parts += [(d, f("trace")), (10 * d + 2, f("multiply")), (1, f("kinetic"))]
    if matter == "S": parts += [(1, f("hopping")), (1 / D, {"diag": 2} if what == "pure" else {"rot": n})]
    if matter == "W1" and what == "pure":
        parts += [(1 / 3, f(f"wilson{k}")) for k in (1, 2, 3)] + [(-2 / 3, f(f"spin{k}")) for k in (1, 2, 3)] + [(1 / D, {"diag": 6})]
    elif matter == "W1": parts += [(2, f("hopping")), (8 * n, {"T": 1}), (4 * n / D, {"rot": 1})]
    if what == "pure" and matter in ("S", "W1"):                                  # strings through other sites
        from swiftbot.experiments import strings
        from swiftbot.experiments.lgt_cost import SIDE
        t3, r = strings.extra(12 if matter == "W1" else 3, matter == "W1", SIDE, erase=which == "old")
        parts.append((1, {"T3": t3, "R": r}))
    return combine(parts)


def total(what, name, matter, tof=4, price=0.0, which="n", pure_gate="U_S"):
    """non-Clifford gates of the benchmark: T, T_(3), R count one, a Toffoli 'tof', an entangler 'price'; pure qutrits: synthesis with pure_gate at the counting law"""
    from swiftbot.experiments import lgt_cost as lc
    c = per_link(what, name, matter, which)
    out = tof * c["AND"] + c["T"] + c["T3"] + c["R"] + price * c["E"]
    if what == "pure":
        n = c["diag"] + c["other"]
        return lc.LINKS * (out + n * math.log(lc.LINKS * n / lc.EPS) / lc.FALL[pure_gate])
    return lc.LINKS * (out + c["rot"] * (lc.SLOPE * math.log2(lc.LINKS * c["rot"] / lc.EPS) + lc.CONST))


def even(name, matter):
    """price of one entangler, in T, at which mixed and qubit circuits cost the same"""
    from swiftbot.experiments.lgt_cost import LINKS
    return (total("qubit", name, matter) - total("mixed", name, matter)) / LINKS / per_link("mixed", name, matter)["E"]


def lattice(what, name, sites=1000, other=None, batches=None, matter="S"):
    """One staggered step (matter "W1": Wilson fermions, r = 1) on a periodic d = 3 lattice of even size: wires that hold the state; (qubits, qutrits) with one gate at a time, and with everything that commutes and does not
    overlap at once; layers, rotation layers and T depth (a rotation is ROT deep) of the parallel schedule: kinetic, 6 rounds of plaquettes (2 multiplications, trace, 2 multiplications), 6 rounds of
    hopping, mass; pure qutrits: also the parities for the fermion signs (strings.py). other: {kind: classify} of circuits to use instead; batches: {kind: b}, the gates of this kind that could run at once are done in b groups, one group after the other.
    Wilson fermions: per direction the spin rotations of all sites, 2 rounds of links, the spin rotations back; on mode qubits the two hopping components of a link one after the other.
    Pure qutrits, batches "strings": b > 0 as in strings.schedule."""
    wilson = matter == "W1"
    r = {k: (other or {}).get(k) or globals()[what](k, name) for k in ("multiply", "kinetic", "trace", "hopping")}
    if wilson and what == "pure": r["hopping"] = {x: max(pure(f"core{k}", name)[x] for k in (1, 2, 3)) for x in ("qubits", "qutrits", "layers", "rot", "time")}
    keys, b = hp.SHAPE[name], {k: 1 for k in r} | (batches or {})
    if what == "pure": from swiftbot.experiments.pure_qutrit import KEYS as SHAPE; keys = SHAPE[name]
    trits = 0 if what == "qubit" else len(keys) if what == "pure" else sum(hp.LEVELS[k] == 3 for k in keys)
    bits = 0 if what == "pure" else sum(2 if hp.LEVELS[k] == 3 else 1 for k in keys) if what == "qubit" else len(keys) - trits
    n, links = 2 if name[0] in "QB" else 3, 3 * sites
    per_site = 4 * n if wilson else n
    modes = (0, per_site) if what == "pure" else (per_site, 0)
    state = links * bits + modes[0] * sites, links * trits + modes[1] * sites
    use = {"multiply": (2, 0), "kinetic": (1, 0), "trace": (1, 0), "hopping": (1, 2 * (per_site if what == "pure" else n))}
    extra = {k: (r[k]["qubits"] - bits * a - c * (what != "pure"), r[k]["qutrits"] - trits * a - c * (what == "pure")) for k, (a, c) in use.items()}
    # plaquettes of one round: half of one plane direction, sites / 2, two multiplications at a time in each; hopping: sites / 2 links
    at_once = {"multiply": sites, "kinetic": links, "trace": sites // 2, "hopping": sites // 2}
    one = tuple(state[i] + max(e[i] for e in extra.values()) for i in (0, 1))
    par = tuple(state[i] + max(extra[k][i] * -(-at_once[k] // b[k]) for k in use) for i in (0, 1))
    times = {"kinetic": 1, "multiply": 24, "trace": 6, "hopping": 12 if wilson and what != "pure" else 6}
    depth = [sum(m * b[k] * r[k][x] for k, m in times.items()) + y for x, y in (("layers", 1), ("rot", 1), ("time", ROT))]
    if wilson:
        rot = [pure(f"spin{k}", name) if what == "pure" else spin(k, n) for k in (1, 2, 3)]
        depth = [d + 2 * sum(s[x] for s in rot) for d, x in zip(depth, ("layers", "rot", "time"))]
    if what == "pure":                                                            # parities of the sites, once per direction, while nothing else runs
        from swiftbot.experiments import strings
        more, layers = strings.schedule(per_site, round(sites**(1 / 3)), b.get("strings", 0))
        more = math.ceil(more * 1000) / 1000
        par = 0, max(par[1], state[1] + round(more * sites))
        one = 0, max(one[1], state[1] + round(more * sites))
        depth = [depth[0] + 3 * layers, depth[1], depth[2] + 3 * layers]
    return state, one, par, depth


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "mixed"
    names = sys.argv[2:] or (list(hp.SHAPE) if what == "qubit" else mx.NAMES)
    show = lambda n: ", ".join(f"{v:.4g} {k}" for k, v in n.items() if v)
    if what in ("qubit", "mixed", "pure"):
        kinds = ("multiply", "kinetic", "trace", "hopping") + (("wilson1", "wilson2", "wilson3", "spin1") if what == "pure" else ())
        for name, kind in itertools.product(names, kinds):
            r = globals()[what](kind, name)
            print(f"{what} {name:13s} {kind:8s} {show(r['n'])} | before: {show(r['old'])} | {r['qubits']} qubits, {r['qutrits']} qutrits at once ({r['all']} wires in the file) | "
                  f"{r['layers']} layers, {r['rot']} of them rotations", flush=True)
    if what == "totals":
        for name in names:
            for matter, title in ((None, "pure"), ("S", "staggered"), ("W1", "Wilson r1"), ("I", "improved")):
                q0, q = total("qubit", name, matter, 7, which="old"), total("qubit", name, matter)
                print(f"{name:13s} {title:9s} qubit {q0:.2e} -> {q:.2e}", end="")
                if name in mx.NAMES:
                    c = per_link("mixed", name, matter)
                    m = [total("mixed", name, matter, price=p) for p in (0, 1, 8, 20)]
                    print(f" | mixed {total('mixed', name, matter, 7, which='old'):.2e} -> {m[0]:.2e} + {c['E']:.4g} E per link; E = 1, 8, 20 T: " + ", ".join(f"{x:.2e}" for x in m[1:])
                          + f"; even at {even(name, matter):.0f} T | pure U_S {total('pure', name, matter, which='old'):.2e} -> {total('pure', name, matter):.2e}", end="")
                print(flush=True)
            for w in ("qubit", "mixed", "pure")[:3 if name in mx.NAMES else 1]: print(f"  {w} lattice: state, serial, parallel (qubits, qutrits), layers {lattice(w, name)}", flush=True)


if __name__ == "__main__":
    main()
