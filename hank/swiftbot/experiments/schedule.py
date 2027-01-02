"""Fewer helper qubits for circuits U^dag (phases) U: when to compute, erase and recompute every flag.

    python -m swiftbot.experiments.schedule KIND GROUP qubit|mixed CAP [CAP ...]      try some limits
    python3 -m swiftbot.experiments.schedule write [GROUP ...]                        write circuits/compact and check the files (needs qiskit)
    python -m swiftbot.experiments.schedule curve qubit|mixed|pure GROUP [W1]         wires against depth for one lattice step

The circuit is read as a program. Every Toffoli or e32 onto a helper qubit defines a flag (a node); X and CNOT between helpers only make sums of flags, which need no qubit of their own.
All other gates (on the register, on helper qutrits, phases) stay as they are and in their order; the final phases may be applied as soon as their value is there. A beam search over (position, flags held,
phases done) looks for a cheap order with at most CAP flags at a time; it is not proved to be the cheapest. Costs, with erasing by measurement as in resources.py: AND 4 T, free to erase; e32 one entangler and 3 T_(3), R half of the
time to erase. The new circuit is written out in gates and goes through the same checks as the old one.
"""
import heapq
import itertools
import json
import math
import pathlib
import sys

from swiftbot.experiments import hopping_circuit as hc
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import mixed as mx
from swiftbot.experiments import phase_gate_more as pm
from swiftbot.experiments import trace_gate as tg

ONE = ("one",)
PRICE = {"ccx": (4, 0), "e32": (11, 0.5)}                                         # compute, erase; an entangler at 8 T


def source(what, kind, name):
    """(circuit with the gates of U, [(angle factor, wires)])"""
    if what == "mixed":
        if kind == "kinetic": C, rot, _ = mx.build(name)
        else: C, rot = mx.trace(name)
        return C, rot
    if kind == "kinetic":
        C = kn.Kinetic(name); rot, _ = kn.BUILD[name](C)
    elif name not in tg.NAMES:                                                    # Q8, BT, Delta(54) have their trace gate in another file
        wires, gates, rot, _ = pm.compute(name, "trace")
        C = hc.Circuit(wires); C.g, C.data = list(gates), kn.bits(name)
    else:
        C = tg.Trace(name); rot = (tg.bo if name == "BO" else tg.su3)(C, name)
    C.dim = dict.fromkeys(C.at, 2)
    return C, rot


class Program:
    def __init__(self, C, rot):
        self.data = [w for w in C.at if w in C.data or C.dim[w] == 3]
        self.group = list(C.data)
        self.dim, self.qreg = C.dim, [w for w in self.data if C.dim[w] == 2]
        self.nodes, self.ops, self.maps, self.live = [], [], [], []                              # node: (op, operand forms, position of definition)
        self.count = itertools.count()
        form = {w: frozenset([w]) if w in self.qreg else frozenset() for w in C.at if C.dim[w] == 2}
        trit = {w: ((w, 1),) if w in C.data else () for w in C.at if C.dim[w] == 3}
        back, known = {}, {}
        gates = self.flip(C.g)
        for g in gates:
            op, t = g[0], g[2] if g[0] in ("e23", "sum") else g[3] if g[0] == "e32" else g[-1] if g[0] in ("x", "cx", "ccx") else g[1]
            helper = C.dim[t] == 2 and t not in self.qreg
            if op in ("x", "cx") and helper: form[t] ^= {ONE} if op == "x" else form[g[1]]; continue
            if op in ("ccx", "e32") and helper:
                args = (form[g[1]], form[g[2]]) if op == "ccx" else (g[1], g[2], trit[g[1]])
                key = (op, frozenset(args)) if op == "ccx" else (op, *args)
                if key not in known:
                    known[key] = len(self.nodes); self.nodes.append((op, args))
                form[t] ^= {known[key]}
                continue
            if op in ("phase", "rz") and helper: self.op(("phase", None, g[2]), [form[t]], form, trit); assert op == "phase"; continue
            assert not (op == "h" and helper), g
            ctl = [w for w in (g[1:-1] if op in ("cx", "ccx") else g[1:2] if op in ("e23", "e32") else ()) if C.dim[w] == 2]
            self.op(g, [form[w] for w in ctl], form, trit)
            if op == "x": form[t] ^= {ONE}
            elif op == "cx" and g[1] in self.qreg: form[t] ^= form[g[1]]
            elif op in ("cx", "ccx", "e23", "e32"):
                key = (op, tuple(form[w] for w in ctl), g[3:] if op == "e23" else (g[2], trit[g[1]]) if op == "e32" else ())
                cur = trit if op == "e23" else form
                old = cur[t]
                if (t, old, key) in back: cur[t] = back[t, old, key]
                else:
                    s = ("s", next(self.count)); cur[t] = ((s, 1),) if op == "e23" else frozenset([s])
                    back[t, cur[t], key] = old
            elif op == "h": form[t] = frozenset([("s", next(self.count))])
            elif op == "f3": trit[t] = ((("s", next(self.count)), 1),)
            elif op == "sum": trit[t] = lin(trit[t], trit[g[1]], g[3])
            elif op == "neg": trit[t] = lin((), trit[t], -1)
        self.maps.append((dict(form), dict(trit)))
        self.rot = []
        for a, ws in rot:
            f = frozenset()
            for w in ws: f ^= form[w]
            self.rot.append((a, f))
        self.m = len(self.ops)

    def flip(self, gates):
        """h x, cx c x, h x on a helper x -> the same with the roles exchanged"""
        out, g, i = [], list(gates), 0
        while i < len(g):
            if g[i][0] == "h" and g[i][1] not in self.data:
                a, b, c = g[i:i + 3]
                assert b[0] == "cx" and b[2] == a[1] and c == a
                out += [("h", b[1]), ("cx", a[1], b[1]), ("h", b[1])]; i += 3
            else: out.append(g[i]); i += 1
        return out

    def op(self, g, need, form, trit):
        self.maps.append(({w: form[w] for w in self.qreg}, dict(trit)))
        self.ops.append((g, need))
        self.live.append(frozenset(x for w, f in form.items() if w not in self.qreg for x in f if isinstance(x, int)))

    # -------------------------------------------------------- linear algebra: a form as wires

    def express(self, f, pos, goal=None):
        """(register wires, nodes, constant) whose sum is f at this position, or None; goal: a wire that must not be read, because the gate changes it"""
        cur, nodes = self.maps[pos][0], frozenset(x for x in f if isinstance(x, int))
        rest = frozenset(x for x in f if not isinstance(x, int) and x != ONE)
        const = ONE in f
        key = rest, pos, goal
        if key not in self.cache:
            basis = {}
            for w in self.qreg:
                if w == goal: continue
                v, who = cur[w] - {ONE}, frozenset([w])
                c = ONE in cur[w]
                while v:
                    p = min(v, key=repr)
                    if p not in basis: basis[p] = v, who, c; break
                    v, who, c = v ^ basis[p][0], who ^ basis[p][1], c ^ basis[p][2]
            v, who, c = rest, frozenset(), False
            while v is not None and v:
                p = min(v, key=repr)
                if p not in basis: v = None; break
                v, who, c = v ^ basis[p][0], who ^ basis[p][1], c ^ basis[p][2]
            self.cache[key] = None if v is None else (who, c)
        r = self.cache[key]
        return None if r is None else (r[0], nodes, r[1] ^ const)
    cache = None

    def goal(self, k):
        g = self.ops[k][0]
        return g[2] if g[0] == "e23" else g[-1] if g[0] in ("cx", "ccx") else None

    def plan(self, cap, width=300, hold=1.0):
        """cheapest list of ("do", k) / ("back", k) / ("rot", j) / ("on", node) / ("off", node) with at most cap nodes held. Beam search, 'width' states
        per layer, 'hold' = penalty per held flag: the result need not be the cheapest. Flags are erased only when the room is needed, when they can not be erased after the next gate, or when nothing else uses them."""
        self.cache = {}
        m, n, R = self.m, len(self.nodes), len(self.rot)
        mask = lambda f: sum(1 << x for x in f if isinstance(x, int))
        pos_of = lambda k: k if k <= m else 2 * m - k                             # time 0..2m -> position in U
        deps, can = [], []
        for op, args in self.nodes:
            deps.append(mask(args[0]) | mask(args[1]) if op == "ccx" else 0)
            can.append([all(self.express(f, p) is not None for f in args) if op == "ccx" else self.maps[p][1][args[0]] == args[2] for p in range(m + 1)])
        for i, c in enumerate(can): assert any(c), self.nodes[i]
        whole = [[False] * (m + 1) for _ in range(n)]                             # the flag is a function of the register as it is at this position
        for i in range(n):
            for p in range(m + 1): whole[i][p] = can[i][p] and all(whole[j][p] for j in range(i) if deps[i] >> j & 1)
        # A flag that knows the old value of a wire must not be held while that wire goes through h or f3 (the phases change the old value), unless the original circuit does so.
        stale, must = [0] * m, [0] * m
        for k, (g, _) in enumerate(self.ops):
            if g[0] in ("h", "f3"):
                stale[k] = sum(1 << i for i in range(n) if not whole[i][k + 1])
                must[k] = stale[k] & sum(1 << i for i in self.live[k])
        need = [0] * m
        for k, (_, fs) in enumerate(self.ops):
            for f in fs:
                need[k] |= mask(f); assert self.express(f, k, self.goal(k)) is not None, self.ops[k]
        # the register part of a control must also be there when the gate is undone, which is the same position
        rneed = [mask(f) for _, f in self.rot]
        rcan = [[self.express(f, p) is not None for p in range(m + 1)] for _, f in self.rot]
        later = [0] * (2 * m + 1)                                                 # nodes used by gates from this time on
        for t in range(2 * m - 1, -1, -1): later[t] = later[t + 1] | need[t if t < m else 2 * m - 1 - t]
        order = range(n - 1, -1, -1)
        cost = [PRICE[op] for op, _ in self.nodes]

        memo, T = {}, 2 * m
        last = [max(t for t in range(T + 1) if can[i][pos_of(t)]) for i in range(n)]
        nextv = [[0] * (T + 2) for _ in range(n)]                                 # next time a flag can be computed or erased, and is used by a gate
        nextu = [[0] * (T + 2) for _ in range(n)]
        for i in range(n):
            nextv[i][T + 1] = nextu[i][T + 1] = 10**9
            for t in range(T, -1, -1):
                nextv[i][t] = t if can[i][pos_of(t)] else nextv[i][t + 1]
                nextu[i][t] = t if t < T and need[t if t < m else T - 1 - t] >> i & 1 else nextu[i][t + 1]

        def look(t, held, done):
            """(bound on the remaining cost, flags still wanted)"""
            want = later[t]
            for j in range(R):
                if not done >> j & 1: want |= rneed[j]
            key = want, held, t
            if key not in memo:
                h, need_ = 0.0, want
                want |= held
                for i in order:                                                   # users come after what they use
                    if want >> i & 1:
                        if last[i] < t or not held >> i & 1 and nextv[i][t] > nextu[i][t]: h = float("inf"); break    # too late
                        want |= deps[i]; h += cost[i][1]
                        if not held >> i & 1: h += cost[i][0]
                        if need_ >> i & 1 and not held >> i & 1: need_ |= deps[i]
                memo[key] = h, want, need_
            return memo[key]
        start, goal = (0, 0, 0), (2 * m, 0, (1 << R) - 1)

        same = [need[k] == stale[k] == 0 and all(c[k] == c[k + 1] for c in can) for k in range(m)]

        def moves(s):
            t, held, done = s
            p = pos_of(t)
            free = [j for j in range(R) if not done >> j & 1 and rcan[j][p] and rneed[j] & ~held == 0]
            if free: return [(0, ("rot", free[0]), (t, held, done | 1 << free[0]))]             # always right to do it now
            nxt = []
            if t < 2 * m:
                k = t if t < m else 2 * m - 1 - t
                if need[k] & ~held == 0 and held & stale[k] == must[k]:
                    step = 0, ("do" if t < m else "back", k), (t + 1, held, done)
                    if same[k]: return [step]                          # nothing to decide here
                    nxt.append(step)
            full = held.bit_count() >= cap
            _, want, used = look(*s)
            for i in range(n):
                if not can[i][p] or deps[i] & ~held: continue
                if held >> i & 1:
                    if full or not used >> i & 1 or t < 2 * m and (stale[k] >> i & 1 or not can[i][pos_of(t + 1)]): nxt.append((cost[i][1], ("off", i), (t, held & ~(1 << i), done)))
                elif not full and want >> i & 1: nxt.append((cost[i][0], ("on", i), (t, held | 1 << i, done)))
            return nxt
        best, layer, seen, top = {start: (0.0, None, None)}, [start], 0, float("inf")
        for _ in range(4 * m + 20 * n + R):
            new = {}
            for s in layer:
                c = best[s][0]
                for dc, move, u in moves(s):
                    x = c + dc
                    if (y := look(*u)[0]) == float("inf") or x + y >= top - 1e-9 or u in best and x >= best[u][0] - 1e-9: continue
                    best[u] = x, s, move; new[u] = x
            seen += len(new)
            if goal in new: top = new.pop(goal); end = self.path(best, goal)
            score = lambda u: new[u] + look(*u)[0] + hold * u[1].bit_count() - 0.01 * u[0] - 0.02 * u[2].bit_count()
            layer = heapq.nsmallest(width, new, key=score)
            if not layer: break
        return None if top == float("inf") else (top, end, seen)

    @staticmethod
    def path(best, s):
        out = []
        while best[s][1] is not None: out.append(best[s][2]); s = best[s][1]
        return out[::-1]

    # -------------------------------------------------------- gates

    def emit(self, moves, scale):
        """circuit for the moves; phases e^(-i scale a value)"""
        C = mx.Mixed.__new__(mx.Mixed)
        C.at, C.dim, C.g, C.data = {}, {}, [], []
        for w in self.data: C.new(w, self.dim[w])
        C.data = list(self.group)
        where, pool = {}, []
        g = C.g
        t = 0

        def spare(avoid=()):
            for w in pool:
                if w not in avoid: return w
            w = f"h{sum(x[0] == 'h' and x[1:].isdigit() for x in C.at)}"
            C.new(w, 2); pool.append(w)
            return w

        def wires(f, p, goal):
            who, nodes, c = self.express(f, p, goal)
            return set(who) | {where[i] for i in nodes}, c

        def with_forms(fs, p, avoid, act, goal=None):
            """each form on a wire of its own while act runs, everything put back"""
            undo, names, used = [], [], []
            sub = []                                                              # (pivot, set, constant) of the forms already placed
            for f in fs:
                ws, c = wires(f, p, goal)
                for piv, s, one in sub:                                           # this wire now holds the sum over s, plus one
                    if piv in ws: ws = (ws ^ s) ^ {piv}; c ^= one
                cand = [w for w in sorted(ws, key=lambda w: (w in self.data, w)) if w not in avoid and w not in [x[0] for x in sub]]
                if cand: piv, rest = cand[0], sorted(ws - {cand[0]})
                else: piv, rest = spare(used), sorted(ws); used.append(piv)
                k = [("cx", w, piv) for w in rest] + ([("x", piv)] if c else [])
                g.extend(k); undo.append(k)
                sub.append((piv, set(rest) | ({piv} if cand else set()), c))
                names.append((piv, c))
            act([x for x, _ in names])
            for k in undo[::-1]: g.extend(k[::-1])
        m = self.m
        for kind, k in moves:
            p = t if t <= m else 2 * m - t
            if kind in ("on", "off"):
                op, args = self.nodes[k]
                if kind == "on": w = spare(); pool.remove(w)
                else: w = where.pop(k)
                if op == "e32": g.append(("e32", args[0], args[1], w))
                else: with_forms(args, p, {w}, lambda x: g.append(("ccx", x[0], x[1], w)))
                if kind == "on": where[k] = w
                else: pool.insert(0, w)
            elif kind == "rot":
                a, f = self.rot[k]
                with_forms([f], p, set(), lambda x: g.append(("phase", x[0], -scale * a)))
            else:
                x, fs = self.ops[k]
                q = k                                                             # the gate and its inverse both start from forms of the controls that are the same
                if x[0] == "phase" and x[1] is None:
                    with_forms(fs, q, set(), lambda ws: g.append(("phase", ws[0], x[2] if kind == "do" else -x[2])))
                else:
                    y = x if kind == "do" else mx.dagger([x])[0]
                    ctl = [i for i in range(1, len(y)) if isinstance(y[i], str) and self.dim[y[i]] == 2 and i != (len(y) - 1 if y[0] in ("cx", "ccx") else 3 if y[0] == "e32" else -1)]
                    if y[0] in ("cx", "ccx", "e23") and any(y[i] not in self.data for i in ctl):
                        goal = y[2] if y[0] == "e23" else y[-1]

                        def act(ws, y=y):
                            z = list(y)
                            for i, w in zip(ctl, ws): z[i] = w
                            g.append(tuple(z))
                        with_forms(fs, q, {goal}, act, goal)
                    else: g.append(y)
                t += 1
        assert not where
        return C


def lin(a, b, k):
    d = dict(a)
    for x, v in b: d[x] = (d.get(x, 0) + k * v) % 3
    return tuple(sorted(((x, v) for x, v in d.items() if v), key=repr))


def build(what, kind, name, cap, x=0.7, width=300, holds=(0.5, 2.0)):
    C, rot = source(what, kind, name)
    P = Program(C, rot)
    r = min(filter(None, (P.plan(cap, width, h) for h in holds)), key=lambda r: r[0], default=None)
    if r is None: return None
    return P.emit(r[1], x), r


# (limit on the flags, hold) of the circuits in circuits/compact: of all limits from 1 to 20 and hold = 1, 5 the fewest wires with at most 10% more gates (rotation 73, Toffoli 4, entangler 8, others 1).
# Ties: fewest gates, then the smallest limit. Not listed (Q8 on qubits; kinetic steps of Delta(54) and Sigma(36x3) on qubits): no wires saved. Pure qutrits: limit on the helper wires in schedule3.py, no hold.
# Run again for every entry on 2027-01-01 (second check of the referee round): two entries changed, BT and BO added.
CHOSEN = {
    "qubit": {("kinetic", "Delta(27)"): (3, 1), ("trace", "Delta(27)"): (3, 1), ("trace", "Delta(54)"): (4, 1), ("trace", "Sigma(36x3)"): (5, 5), ("kinetic", "Sigma(72x3)"): (6, 5),
              ("trace", "Sigma(72x3)"): (5, 5), ("kinetic", "Sigma(216x3)"): (4, 1), ("trace", "Sigma(216x3)"): (8, 1),
              ("kinetic", "BT"): (3, 1), ("trace", "BT"): (2, 1), ("kinetic", "BO"): (4, 5), ("trace", "BO"): (5, 1)},
    "mixed": {("kinetic", "Delta(27)"): (4, 5), ("trace", "Delta(27)"): (4, 5), ("kinetic", "Delta(54)"): (4, 1), ("trace", "Delta(54)"): (4, 1), ("kinetic", "Sigma(36x3)"): (5, 5),
              ("trace", "Sigma(36x3)"): (5, 1), ("kinetic", "Sigma(72x3)"): (5, 5), ("trace", "Sigma(72x3)"): (8, 1), ("kinetic", "Sigma(216x3)"): (10, 5), ("trace", "Sigma(216x3)"): (13, 1)},
    "pure": {("kinetic", "Delta(27)"): (4, None), ("kinetic", "Delta(54)"): (5, None), ("kinetic", "Sigma(36x3)"): (7, None), ("kinetic", "Sigma(72x3)"): (8, None), ("kinetic", "Sigma(216x3)"): (10, None),
             ("trace", "Delta(27)"): (5, None), ("trace", "Delta(54)"): (6, None), ("trace", "Sigma(36x3)"): (7, None), ("trace", "Sigma(72x3)"): (7, None), ("trace", "Sigma(216x3)"): (13, None)}}
HELPERS = {"Sigma(72x3)": 1, "Sigma(216x3)": 1}                                   # helper qutrits in the mixed kinetic step instead of 6 and 7, see sign_sums.py
FAST = {"Sigma(72x3)": 1, "Sigma(216x3)": 1}                                      # the same for the circuit that keeps its helper qubits and its parallel rotations: no more entanglers
FOLDER = pathlib.Path(__file__).parents[2] / "circuits" / "compact"


def path_of(what, kind, name):
    return FOLDER / what / f"{kind}_{name.lower().replace('(', '').replace(')', '')}.{'qasm' if what == 'qubit' else 'txt'}"


def write(what, kind, name):
    """plan, write the file, read it back, check it; returns the summary line"""
    from swiftbot.experiments import qasm
    from swiftbot.experiments import resources as rs
    cap, hold = CHOSEN[what][kind, name]
    P = Program(*source(what, kind, name))
    moves = P.plan(cap, 400 if what == "mixed" else 300, hold)[1]
    path = path_of(what, kind, name); path.parent.mkdir(parents=True, exist_ok=True)
    par, text = mx.STEPS[kind][1:]
    if what == "qubit":
        path.write_text(qasm.text(kind, name, lambda x: P.emit(moves, x), 0.7, par, text))
        err = qasm.verify(path, kind, name, 0.7)[0]
        r = rs.verify(what, kind, name, P.emit(moves, 0.7))
        err = max(err, r[0])
    else:
        few = HELPERS.get(name) if kind == "kinetic" else None
        if few: from swiftbot.experiments import sign_sums
        path.write_text(mx.text(kind, name, lambda _, x: sign_sums.replace(P.emit(moves, x), name, few) if few else P.emit(moves, x)))
        r = rs.verify(what, kind, name, mx.read(path, 0.7)); err = r[0]
    assert err < 1e-12, (what, kind, name, err)
    r = {k: r[1][k] for k in ("n", "qubits", "qutrits", "layers", "rot", "time")}
    path.with_suffix(".json").write_text(json.dumps(r) + "\n")
    return f"{path.relative_to(FOLDER)}: error {err:.0e}, {r}"


def fast_path(name): return path_of("mixed", "kinetic", name).with_stem(path_of("mixed", "kinetic", name).stem + "_fast")


def write_fast(name):
    """the mixed kinetic step of circuits/mixed with the helper qutrits of FAST"""
    from swiftbot.experiments import resources as rs

    def step(_, x):
        C, rot, _ = mx.build(name, FAST[name])
        return mx.sandwich(C, rot, x)
    path = fast_path(name); path.write_text(mx.text("kinetic", name, step))
    err, r = rs.verify("mixed", "kinetic", name, mx.read(path, 0.7)); assert err < 1e-12, (name, err)
    r = {k: r[k] for k in ("n", "qubits", "qutrits", "layers", "rot", "time")}
    path.with_suffix(".json").write_text(json.dumps(r) + "\n")
    return f"{path.relative_to(FOLDER)}: error {err:.0e}, {r}"


def compact(what, name):
    """{kind: resources} of the circuits in circuits/compact"""
    return {kind: json.loads(path_of(what, kind, g).with_suffix(".json").read_text()) for kind, g in CHOSEN[what] if g == name}


def load(what, kind, name, x):
    """the circuit of a file in circuits/compact with its parameter set to x"""
    path = path_of(what, kind, name)
    if what == "mixed": return mx.read(path, x)
    if what == "pure":
        from swiftbot.experiments import pure_qutrit as pq
        return pq.read(path, x)
    from swiftbot.experiments.qasm import PHASE
    lines = [w.strip().rstrip(";") for w in path.read_text().splitlines()]
    start = lines.index("{")
    wires = [w.removeprefix("anc_") for w in lines[start - 1].split()[-1].split(",")]
    C = hc.Circuit(wires); C.data, C.dim = kn.bits(name), dict.fromkeys(wires, 2)

    def number(t):                                                                # a*pi/b, slope*parameter or a plain number
        a, _, b = t.partition("*")
        if not b: return float(a)
        return float(a) * math.pi / float(b[3:]) if b[:3] == "pi/" else float(a) * x
    for line in lines[start + 1:lines.index("}")]:
        op, args = line.split()
        ws = [w.removeprefix("anc_") for w in args.split(",")]
        if op in PHASE: C.g.append(("phase", ws[0], PHASE[op]))
        elif "(" in op: C.g.append(("rz" if op[:2] == "rz" else "phase", ws[0], number(op[op.index("(") + 1:-1])))
        else: C.g.append((op, *ws))
    return C


def weight(n, price=8):
    """gates, all in T: rotation or other one-qutrit gate to synthesise 73, Toffoli 4, entangler 'price', T, T_(3), R one"""
    from swiftbot.experiments.resources import ROT
    return 4 * n["AND"] + n["T"] + n["T3"] + n["R"] + price * n["E"] + ROT * (n["rot"] + n.get("diag", 0) + n.get("other", 0))


def pf_modes():
    from swiftbot.experiments import pure_fermions
    return pure_fermions.modes()


def curve(what, name, matter="S"):
    """[(wires, (qubits, qutrits), T depth, extra gates, kinds with the compact circuit, batches)] without points that lose in both wires and depth; one step, 10^3 sites; matter "W1": Wilson fermions, r = 1"""
    from swiftbot.experiments import resources as rs
    new, old = compact(what, name), {k: getattr(rs, what)(k, name) for k in ("multiply", "kinetic", "trace", "hopping")}
    times = {"kinetic": 1, "trace": 1, "multiply": 6, "hopping": 1}                # per link and step; same as resources.per_link
    fast = what == "mixed" and name in FAST
    base = weight(rs.per_link(what, name, matter)) if matter == "W1" else sum(m * weight(old[k]["n"]) for k, m in times.items())
    if fast: new["fast kinetic"] = json.loads(fast_path(name).with_suffix(".json").read_text()); times["fast kinetic"] = 1; old["fast kinetic"] = old["kinetic"]
    early = (0, 1, 2, 4) if matter == "W1" and what == "pure" else (0,)            # parities of the sites, see strings.schedule
    out = []
    for use in itertools.product(*([(), (k,)] for k in new)):
        use = sum(use, ())
        if {"kinetic", "fast kinetic"} <= set(use): continue
        extra = sum(times[k] * (weight(new[k]["n"]) - weight(old[k]["n"])) for k in use) / base
        for bk, bt, bm, bs in itertools.product((1, 2, 3, 4, 6, 8, 12, 16), (1, 2, 4), (1, 2, 4), early):
            batch = {"kinetic": bk, "trace": bt, "multiply": bm, "hopping": bm} | ({"strings": bs} if bs else {})
            _, _, par, d = rs.lattice(what, name, other={k.split()[-1]: new[k] for k in use}, batches=batch, matter=matter)
            out.append((sum(par), par, d[2], extra + (3 * (len(pf_modes()) // 2 - 2) / base if bs else 0), use, batch))
    front = []
    for p in sorted(out, key=lambda p: (p[0], p[2], p[3])):
        if not front or p[2] < front[-1][2]: front.append(p)
    return front


def main() -> None:
    if sys.argv[1] == "write":
        for what in ("qubit", "mixed"):                                           # pure qutrits: schedule3.py
            for kind, name in CHOSEN[what]:
                if not sys.argv[2:] or name in sys.argv[2:]: print(write(what, kind, name), flush=True)
        for name in FAST:
            if not sys.argv[2:] or name in sys.argv[2:]: print(write_fast(name), flush=True)
        return
    if sys.argv[1] == "curve":
        from swiftbot.experiments import resources as rs
        what, name, *matter = sys.argv[2:]
        matter = (matter or ["S"])[0]
        print("as it was:", rs.lattice(what, name, matter=matter))
        for w, par, d, extra, use, b in curve(what, name, matter): print(f"{w} wires {par}, T depth {d}, gates {100 * extra:+.1f}%, compact: {' '.join(use) or '-'}, batches {b}")
        return
    from swiftbot.experiments import resources as rs
    kind, name, what, *caps = sys.argv[1:]
    for cap in map(int, caps):
        b = build(what, kind, name, cap)
        if b is None: print(f"{what} {kind} {name} cap {cap}: nothing found", flush=True); continue
        C, (cost, _, seen) = b
        err, r = rs.verify(what, kind, name, C)
        show = ", ".join(f"{v:g} {k}" for k, v in r["n"].items() if v)
        print(f"{what} {kind} {name} cap {cap}: flags cost {cost:g} ({seen} states), error {err:.0e}; {show}; {r['qubits']} qubits, {r['qutrits']} qutrits, {r['layers']} layers, {r['rot']} rotations", flush=True)


if __name__ == "__main__":
    main()
