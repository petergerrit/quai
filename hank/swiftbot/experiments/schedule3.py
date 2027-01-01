"""Fewer helper qutrits for the pure-qutrit circuits U^dag (phases) U: the counterpart of schedule.py, with sums mod 3 instead of XOR.

    python -m swiftbot.experiments.schedule3 KIND GROUP CAP [CAP ...]                 try some limits

The files in circuits/compact/pure are the best schedules found this way (write()); a new search can end elsewhere, so they are the record and are checked on their own.

The circuit is read as a program. Every block k += e a b or k += e a^2 onto a helper wire defines a product; everything else on helpers only makes sums, which are free. Every value is followed as a table over
the register states that occur, not as a formula, so that identities special to bits (a^2 = a) are seen: a product may turn out to be a sum of register wires, or to be an earlier product again after the register
has changed (a second way to compute or to erase it). A fourier transform or a one-qutrit unitary on the register starts a new table; values that do not depend on that wire are carried over.
A helper wire holds a sum of products and is filled and emptied one product at a time. Erasing is free by measurement: measure the wire once, then correct with omega^(m a b) for each product, one after the other.
Search with at most CAP wires: a product is computed when it is needed and erased when the room is needed; many random attempts, the cheapest is kept. Not proved to be the cheapest.
"""
import functools
import json
import random
import sys
import time
import types

import numpy as np

from swiftbot.experiments import pure_fermions as pf
from swiftbot.experiments import pure_qutrit as pq
from swiftbot.experiments import resources as rs

COST = {1: 3, 2: 4}                                                               # T_(3) of a square and of a product
INF = float("inf")


class Stuck(Exception): pass


class Tape:
    """random numbers that can be played again"""
    def __init__(self, tape, rng): self.tape, self.rng, self.used = tape, rng, []

    def random(self):
        k = len(self.used)
        self.used.append(self.tape[k] if k < len(self.tape) else self.rng.random())
        return self.used[-1]


def bits_of(x):
    while x: b = x & -x; yield b.bit_length() - 1; x ^= b


def solve(cols, v):
    """x with cols @ x = v mod 3, or None; free unknowns are 0"""
    A = np.concatenate([cols, v[:, None]], 1).astype(np.int64) % 3
    A = np.unique(A, axis=0)
    n, r, piv = cols.shape[1], 0, []
    for c in range(n):
        k = np.flatnonzero(A[r:, c])
        if not len(k): continue
        k = k[0] + r; A[[r, k]] = A[[k, r]]
        A[r] = A[r] * A[r, c] % 3
        f = A[:, c].copy(); f[r] = 0
        A = (A - f[:, None] * A[r]) % 3
        piv.append(c); r += 1
        if r == len(A): break
    if A[r:, n].any(): return None
    x = np.zeros(n, int)
    for i, c in enumerate(piv): x[c] = A[i, n]
    return x


def polynomial(gates, k):
    """(operand wires, e) of a block k += e a^2 or k += e a b"""
    ws = sorted({w for g in gates for w in (g[1:3] if g[0] == "sum" else g[1:2])} - {k})
    pts = np.array(np.meshgrid(*[range(3)] * len(ws), indexing="ij")).reshape(len(ws), -1).T
    C = types.SimpleNamespace(at={w: i for i, w in enumerate(ws + [k])}, g=gates)
    x, _ = pf.run(C, np.concatenate([pts, 0 * pts[:, :1]], 1), np.arange(1, len(pts) + 1).astype(complex))
    f = {tuple(r[:-1]): int(r[-1]) for r in x}
    val = np.array([f[tuple(p)] for p in pts])
    prod = pts[:, 0]**2 if len(ws) == 1 else pts.prod(1)
    for e in (1, 2):
        if (e * prod % 3 == val).all(): return ws, e
    raise ValueError(gates)


class Program:
    """ops: (kind, data, forms, wire that changes). A form is ({product: coefficient}, table of the rest, which is a sum of register wires)."""

    def __init__(self, C, rot, lab):
        self.reg = list(C.data)
        todo = self.passing(self.read(C.g))
        at = dict(C.at); at.setdefault("tmp", len(at))
        self.helpers = [w for w in at if w not in self.reg]
        x = np.zeros((len(lab), len(at)), np.int8); x[:, [at[w] for w in self.reg]] = lab
        amp = np.random.default_rng(0).normal(size=(len(lab), 2)) @ [1, 1j]
        # first pass: tables of all wires before every op, epochs
        self.tables, self.epoch, steps, self.cross = [], [], [], []         # cross: wire transformed between epoch e and e + 1
        rc = [at[w] for w in self.reg]
        for step in todo:
            steps.append(step)
            self.tables.append(x.copy()); self.epoch.append(len(self.cross))
            if step[0] == "block":
                _, k, ws, e = step; x = x.copy(); x[:, at[k]] = (x[:, at[k]] + e * (x[:, at[ws[0]]]**2 if len(ws) == 1 else x[:, at[ws[0]]] * x[:, at[ws[1]]])) % 3
            else:
                g = step[1]
                x, amp = pf.run(types.SimpleNamespace(at=at, g=[g]), x, amp); x = np.array(x)
                if g[0] in ("f3", "u"): assert g[1] in self.reg, g; self.cross.append(g[1])
        self.tables.append(x); self.epoch.append(len(self.cross))
        self.link = {}
        for s, (a, b) in enumerate(zip(self.epoch, self.epoch[1:])):
            if a != b: self.link[a] = self.tables[s][:, rc], self.tables[s + 1][:, rc]
        # second pass: products and forms
        self.prod, self.ways, self.ops, self.pos = [], [], [], []                 # product: {epoch: table}; ways: [(forms, factor, form of the rest, epoch)]
        self.memo = {}
        form = {w: ({}, np.zeros(len(self.tables[0]), np.int8)) for w in self.helpers}
        self.rc = rc

        def of(w, s): return ({}, self.tables[s][:, at[w]]) if w in self.reg else form[w]

        def put(w, new, s):
            """drop the products if the value is a plain sum of register wires"""
            t = self.tables[s + 1][:, at[w]]
            assert (self.value(new, self.epoch[s]) == t).all(), (w, s)
            form[w] = ({}, t) if new[0] and self.linear(t, s + 1) is not None else new

        def changed(t, k, what, s):
            """register wire t has got k times the form what() at step s: helpers that know its old value know the new one minus this"""
            for h, f in form.items():
                if self.linear(f[1], s + 1) is None:
                    g = what(); d = (1 + k * self.linear(g[1], s)[0].get(t, 0)) % 3       # new = d old + k (the rest of the form)
                    assert d, (h, s)
                    p = self.plus(f, g, -self.linear(f[1], s)[0][t] * k * d)[0]
                    form[h] = p, (self.value(f, self.epoch[s]) - self.value((p, 0 * f[1]), self.epoch[s])) % 3
                    assert self.linear(form[h][1], s + 1) is not None, (h, s)
        for s, step in enumerate(steps):
            e = self.epoch[s]
            if step[0] == "block":
                _, k, ws, c = step
                fs = [of(w, s) for w in ws]
                if k in self.reg: self.op(s, ("block", k, c), fs, k); changed(k, c, lambda: self.product(fs, s), s); continue
                put(k, self.plus(form[k], self.product(fs, s), c), s); continue
            g = step[1]; w = g[2] if g[0] == "sum" else g[1]
            if w in self.reg:
                if g[0] == "sum" and g[1] not in self.reg: self.op(s, ("sum", w, g[3]), [form[g[1]]], w); f = form[g[1]]; changed(w, g[3], lambda: f, s)
                else: self.op(s, ("gate", g), [], w)
                if g[0] in ("f3", "u"):
                    for h, (p, rest) in form.items():
                        if not self.tables[s][:, at[h]].any(): form[h] = ({}, np.zeros(len(self.tables[s + 1]), np.int8)); continue
                        assert all(e + 1 in self.prod[i] for i in p), (h, g)
                        form[h] = p, self.carry(rest, e, 1); assert form[h][1] is not None and (self.value(form[h], e + 1) == self.tables[s + 1][:, at[h]]).all()
            elif g[0] == "sum": put(w, self.plus(form[w], of(g[1], s), g[3]), s)
            elif g[0] == "neg": put(w, self.plus(({}, 0 * form[w][1]), form[w], 2), s)
            elif g[0] == "add": put(w, (form[w][0], (form[w][1] + g[2]) % 3), s)
            else: self.op(s, ("phase", g), [form[w]], None)
        self.pos.append(len(steps)); self.m = len(self.ops)
        self.rot = [(form[w] if w in form else of(w, len(steps)), a, b) for w, a, b in rot]

    @staticmethod
    def read(gates):
        """[("block", target, operand wires, e) or ("gate", g)]"""
        ends, out, i = {a: (b, k) for b, (a, k) in rs.blocks(gates).items()}, [], 0
        while i < len(gates):
            if i in ends: j, k = ends[i]; out.append(("block", k, *polynomial(gates[i:j + 1], k))); i = j + 1
            else: out.append(("gate", gates[i])); i += 1
        return out

    def passing(self, steps):
        """a wire that is added to a register wire, used in products there and subtracted again: do this on a wire of its own"""
        out, i = [], 0
        while i < len(steps):
            g = steps[i][1]
            if steps[i][0] == "gate" and g[0] == "sum" and g[2] in self.reg:
                j = i + 1
                while j < len(steps) and (steps[j][0] == "block" and steps[j][1] not in g[1:3] or steps[j][0] == "gate" and steps[j][1][0] == "sum" and steps[j][1][2] not in g[1:3]): j += 1
                if j > i + 1 and j < len(steps) and steps[j] == ("gate", ("sum", g[1], g[2], -g[3] % 3)):
                    new = lambda w: "tmp" if w == g[2] else w
                    out += [("gate", ("sum", g[2], "tmp", 1)), ("gate", ("sum", g[1], "tmp", g[3]))]
                    out += [("block", x[1], [new(w) for w in x[2]], x[3]) if x[0] == "block" else ("gate", ("sum", new(x[1][1]), *x[1][2:])) for x in steps[i + 1:j]]
                    out += [("gate", ("sum", g[1], "tmp", -g[3] % 3)), ("gate", ("sum", g[2], "tmp", 2))]
                    i = j + 1; continue
            out.append(steps[i]); i += 1
        return out

    def op(self, s, what, forms, goal): self.ops.append((what, forms, goal)); self.pos.append(s)

    @staticmethod
    def plus(a, b, k):
        p = {i: (a[0].get(i, 0) + k * b[0].get(i, 0)) % 3 for i in {*a[0], *b[0]}}
        return {i: c for i, c in p.items() if c}, (a[1] + k * b[1]) % 3

    def value(self, f, e):
        return (f[1] + sum(c * self.prod[i][e].astype(int) for i, c in f[0].items())) % 3

    def carry(self, t, e, way):
        """a table of epoch e in the next (way 1) or the previous one (way -1), None if it depends on the wire that is transformed"""
        old, new = self.link[e] if way == 1 else self.link[e - 1][::-1]
        out = [i for i, w in enumerate(self.reg) if w != self.cross[e if way == 1 else e - 1]]
        f = {}
        for r, v in zip(map(tuple, old[:, out]), t):
            if f.setdefault(r, v) != v: return None
        v = [f.get(tuple(r)) for r in new[:, out]]
        return None if None in v else np.array(v, np.int8)

    def linear(self, t, s, goal=None):
        """coefficients of the register wires (goal left out) and the constant that give the table, or None"""
        key = t.astype(np.int8).tobytes(), s, goal
        if key not in self.memo:
            ws = [i for i, w in enumerate(self.reg) if w != goal]
            A = self.tables[s][:, [self.rc[i] for i in ws]]
            x = solve(np.concatenate([np.ones((len(A), 1), int), A], 1), t)
            self.memo[key] = None if x is None else ({self.reg[i]: int(c) for i, c in zip(ws, x[1:]) if c}, int(x[0]))
        return self.memo[key]

    def product(self, fs, s):
        """form of the product of the forms; finds out whether it is new"""
        e = self.epoch[s]
        vals = [self.value(f, e).astype(int) for f in fs]
        v = (vals[0]**2 if len(fs) == 1 else vals[0] * vals[1]) % 3
        if self.linear(v, s) is not None: return {}, v
        parts = [({}, 0 * v)]                                                     # multiples of the products in the factors
        for f in fs:
            if f[0]: parts += [(q := {i: c * d % 3 for i, c in f[0].items()}, self.value((q, 0 * v), e)) for d in (1, 2)]
        for i, p in enumerate(self.prod):
            if e not in p: continue
            for c in (1, 2):
                for part, val in parts:                                           # v = c p + part + sum of register wires
                    rest = (v - c * p[e] - val) % 3
                    if i not in part and self.linear(rest, s) is not None:
                        out = part, rest
                        self.way(i, fs, c, self.plus(({}, 0 * v), out, -c), e)    # p = c (v - part - rest)
                        return self.plus(({i: c}, 0 * v), out, 1)
        i = len(self.prod); self.prod.append({e: v.astype(np.int8)}); self.ways.append([])
        for way in (1, -1):
            k, t = e, v
            while (k in self.link if way == 1 else k > 0) and (t := self.carry(t, k, way)) is not None: k += way; self.prod[i][k] = t
        self.way(i, fs, 1, ({}, 0 * v), e)
        return {i: 1}, 0 * v

    def way(self, i, fs, c, rest, e):
        """product i = c (product of the forms) + rest, also a form"""
        same = lambda a, b: a[0] == b[0] and (a[1] == b[1]).all()
        for f2, c2, r2, e2 in self.ways[i]:
            if e2 == e and len(f2) == len(fs) and c2 == c and all(map(same, f2 + [r2], fs + [rest])): return
        self.ways[i].append((fs, c, rest, e))

    def at_epoch(self, f, e, to):
        """the form in another epoch or None"""
        p, t = f
        while e != to and t is not None:
            way = 1 if to > e else -1
            t = self.carry(t, e, way); e += way
        return None if t is None or any(to not in self.prod[i] for i in p) else (p, t)

    # ------------------------------------------------------------ search

    def prepare(self):
        """wires that can be held: single products, and the sums that occur in forms"""
        m, S = self.m, self.pos
        norm = lambda p: tuple(sorted((i, c * p[min(p)] % 3) for i, c in p.items()))          # up to a sign
        forms = [f for _, fs, _ in self.ops for f in fs] + [r[0] for r in self.rot] + [f for ws in self.ways for w in ws for f in w[0] + [w[2]]]
        self.wires = [((i, 1),) for i in range(len(self.prod))]
        for f in forms:
            if len(f[0]) > 1 and norm(f[0]) not in self.wires: self.wires.append(norm(f[0]))
        self.bit, n = {}, 0
        for w, terms in enumerate(self.wires):
            for i, _ in terms: self.bit[w, i] = n; n += 1
        self.owner = {b: x for x, b in self.bit.items()}
        self.full = [sum(1 << self.bit[w, i] for i, _ in t) for w, t in enumerate(self.wires)]

        def masks(p):
            """alternatives: sets of bits that make the products of a form available"""
            if not p: return [0]
            single = sum(self.full[i] for i in p)
            return [single] if len(p) == 1 else [self.full[self.wires.index(norm(p))], single]
        self.masks = masks
        # per position: ways to put a term on a wire: (cost, needed bits, way)
        self.add = [[[] for _ in range(m + 1)] for _ in self.prod]
        for i, ways in enumerate(self.ways):
            for k, (fs, c, rest, e) in enumerate(ways):
                moved = {}
                for p in range(m + 1):
                    s = S[p]; to = self.epoch[s]
                    if to not in moved:
                        g = [self.at_epoch(f, e, to) for f in fs + [rest]]
                        moved[to] = None if None in g or to not in self.prod[i] else g
                    g = moved[to]
                    if g is None or any(self.linear(f[1], s) is None for f in g): continue
                    alts = [0]
                    for f in g: alts = [a | b for a in alts for b in masks(f[0])]
                    self.add[i][p] += [(COST[len(fs)], a, (k, g)) for a in alts]
        for i, a in enumerate(self.add): assert any(a), i

    def prepare_search(self):
        m, T, S, n, W = self.m, 2 * self.m, self.pos, len(self.prod), len(self.wires)
        self.at_time = [t if t <= m else T - t for t in range(T + 1)]
        gate = lambda t: t if t < m else T - 1 - t
        self.need = []
        for _, fs, _ in self.ops:
            alts = [0]
            for f in fs: alts = [a | b for a in alts for b in self.masks(f[0])]
            self.need.append(alts)
        self.rneed = [self.masks(f[0]) for f, _, _ in self.rot]
        self.rcan = [[self.epoch[S[p]] == self.epoch[S[m]] and self.linear(f[1], S[p]) is not None for p in range(m + 1)] for f, _, _ in self.rot]
        # stale[t]: products that must not be held while gate t runs; doomed[t]: products that can be erased at t but not later before they become stale; early[t]: needs that can only be prepared at t
        ep = [self.epoch[S[p]] for p in range(m + 1)]
        self.stale, self.doomed, self.early = [], [set() for _ in range(T + 1)], [[] for _ in range(T + 1)]
        for t in range(T):
            a, b = ep[self.at_time[t]], ep[self.at_time[t + 1]]
            self.stale.append({i for i in range(n) if a != b and not {a, b} <= set(self.prod[i])})
        whole = []                                                                # products that can be computed from nothing at a position
        for p in range(m + 1):
            ok = set()
            while more := {i for i in range(n) if i not in ok and any(all(self.owner[b][1] in ok for b in bits_of(a)) for _, a, _ in self.add[i][p])}: ok |= more
            whole.append(ok)
        can = lambda i, t: i in whole[self.at_time[t]]
        for i in range(n):
            ok = False                                                            # can still be erased later
            for t in range(T, -1, -1):
                if t < T and i in self.stale[t]: ok = False
                if can(i, t):
                    if not ok: self.doomed[t].add(i)
                    ok = True
        def prepare(f, t):
            """products of a form that is used at t but can not be computed there: hold them from the last time at which they can"""
            for i in f[0]:
                u = t
                while u >= 0 and not can(i, u): u -= 1
                assert u >= 0, i
                w = i if len(f[0]) == 1 or i in self.stale[t - 1] else next(w for w, x in enumerate(self.full) if x == self.masks(f[0])[0])
                if u < t: self.early[u].append((t, 1 << self.bit[w, i]))
        for t in range(T):
            for f in self.ops[gate(t)][1]: prepare(f, t)
        self.rot_at = [[] for _ in range(T + 1)]                                  # phases: at the turning point, or at the last time before it at which everything is there
        for j, (f, _, _) in enumerate(self.rot):
            u = max((u for u in range(m + 1) if self.rcan[j][u] and all(can(i, u) for i in f[0])), default=None)
            if u is None: prepare(f, m); u = m
            self.rot_at[u].append(j)
        # next time a wire is wanted, directly or for a product that is wanted
        full, self.nextw = self.full, [[INF] * (T + 2) for _ in range(W)]
        uses = [{x for q in self.add[i] for _, a, _ in q for x in range(W) if a & full[x]} for i in range(n)]
        feeds = [set().union(*(uses[i] for i, _ in self.wires[w])) for w in range(W)]
        for t in range(T, -1, -1):
            now = {}
            if t < T:
                for a in self.need[gate(t)]:
                    for w in range(W):
                        if a & full[w]: now[w] = t
            if t <= m and self.rot_at[t]:
                for a in (a for j in self.rot_at[t] for a in self.rneed[j]):
                    for w in range(W):
                        if a & full[w]: now[w] = t
            todo = list(now)
            while todo:
                for x in feeds[todo.pop()]:
                    if x not in now: now[x] = t; todo.append(x)
            for w in range(W): self.nextw[w][t] = now.get(w, self.nextw[w][t + 1])
        self.reach_memo, self.why = {}, {}

    def reach(self, mask, held, p, depth=5):
        """rough price of making these bits available"""
        out, lack = 0.0, mask & ~held
        while lack:
            b = lack & -lack; lack ^= b; w, i = self.owner[b.bit_length() - 1]
            if w >= len(self.prod) and held >> self.bit[i, i] & 1: out += 0.2; continue
            out += self.price(i, held, p, depth - 1) if depth else 4
        return out

    def price(self, i, held, p, depth=5):
        key = i, held, p, depth
        if key not in self.reach_memo:
            self.reach_memo[key] = min((c + self.reach(a, held, p, depth) for c, a, _ in self.add[i][p]), default=99)
        return self.reach_memo[key]

    def attempt(self, cap, rng, noise, lazy, weight, share, top=INF):
        """one schedule: values are computed when they are needed and erased when they are not needed for 'lazy' gates or when the room is needed; None if it gets stuck"""
        m, T, n, full, bit = self.m, 2 * self.m, len(self.prod), self.full, self.bit
        held, moves, cost, t, busy = 0, [], 0, 0, set()                           # busy: wires being filled or emptied
        count = lambda: sum(1 for f in full if held & f)
        jitter = lambda x: x + noise * rng.random()

        def flip(w, i, c, way):
            nonlocal held, cost
            b = bit[w, i]; on = not held >> b & 1
            moves.append(("on" if on else "off", b, way)); held ^= 1 << b; cost += c if on else 0
            if cost >= top or len(moves) > 60 * n + 4 * T: raise Stuck(1, t)

        def change(w, i, pins, depth):
            """add or remove one product"""
            p = self.at_time[t]
            if depth > 12: raise Stuck(2, t)
            if w >= n and not held >> bit[w, i] & 1 and not held & full[i] and i not in busy and share and rng.random() < share and any(
                    v != w and x == i and not held >> b & 1 and self.nextw[v][t] < INF for (v, x), b in bit.items()):       # other sums want it too: compute it once, then copy
                ensure(full[i], pins, depth + 1)
            if w >= n and held >> bit[i, i] & 1 and self.epoch[self.pos[p]] in self.prod[i]:
                while not held & full[w] and count() >= cap: room(pins | full[i], depth + 1)
                flip(w, i, 0, None); return
            ways = [x for x in self.add[i][p] if not any(x[1] & full[v] for v in busy)]
            if not ways: raise Stuck(3, t)
            c, a, way = min(ways, key=lambda x: jitter(x[0] + self.reach(x[1], held, p)))
            ensure(a, pins, depth + 1)
            while not held & full[w] and count() >= cap: room(pins | a, depth + 1)
            if a & ~held: raise Stuck(4, t)
            flip(w, i, c, way)

        def ensure(mask, pins, depth=0):
            while lack := mask & ~held:
                ws = {self.owner[b][0] for b in bits_of(lack)}
                if ws & busy: raise Stuck(5, t)
                p = self.at_time[t]
                w = max(ws, key=lambda w: jitter(self.reach(full[w], held, p)))   # the hardest one first
                busy.add(w)
                while todo := [self.owner[b][1] for b in bits_of(full[w] & mask & ~held)]:
                    change(w, min(todo, key=lambda i: jitter(self.price(i, held, p))), pins | mask & held, depth)
                busy.discard(w)

        def drop(w, pins, depth=0):
            busy.add(w)
            while todo := [self.owner[b][1] for b in bits_of(full[w] & held)]:
                p = self.at_time[t]
                change(w, min(todo, key=lambda i: jitter(self.price(i, held, p))), pins, depth)
            busy.discard(w)

        def room(pins, depth):
            p, best = self.at_time[t], None
            for w, f in enumerate(full):
                if held & f and not pins & f and w not in busy:
                    back = sum(self.price(self.owner[b][1], held & ~f, p) for b in bits_of(f & held))
                    x = jitter(back * weight - min(self.nextw[w][t] - t, 40))
                    if best is None or x < best[0]: best = x, w
            if best is None: raise Stuck(6, t)
            drop(best[1], pins, depth)

        def tidy():
            """erase what is not needed soon as long as its inputs are there"""
            again = True
            while again:
                again, p = False, self.at_time[t]
                for w, f in enumerate(full):
                    if held & f and not pins & f and self.nextw[w][t] > t + lazy:
                        if all(any(a & ~held == 0 and not a & f for _, a, _ in self.add[self.owner[b][1]][p]) for b in bits_of(held & f)): drop(w, 0); again = True
        try:
            done, keep = set(), []
            while True:
                p = self.at_time[t]
                keep = [x for x in keep if x[0] >= t]
                pins = functools.reduce(lambda x, y: x | y, (a for _, a in keep), 0)
                if t <= m:
                    while left := [j for j in self.rot_at[t] if j not in done]:
                        j = min(left, key=lambda j: jitter(min(self.reach(a, held, p) for a in self.rneed[j])))
                        a = min(self.rneed[j], key=lambda a: jitter(self.reach(a, held, p)))
                        ensure(a, pins); moves.append(("rot", j)); done.add(j)
                        for i in left:
                            if i not in done and any(a & ~held == 0 for a in self.rneed[i]): moves.append(("rot", i)); done.add(i)
                tidy()
                if t == T:
                    while held: drop(self.owner[(held & -held).bit_length() - 1][0], 0)
                    return cost, moves
                for u, a in self.early[t]: ensure(a, pins); pins |= a; keep.append((u, a))
                k = t if t < m else T - 1 - t
                late = lambda: next((w for w, f in enumerate(full) if held & f and not pins & f and any(self.owner[b][1] in self.doomed[t] for b in bits_of(held & f))), None)
                while (w := late()) is not None: drop(w, pins)
                a = min(self.need[k], key=lambda a: jitter(self.reach(a, held, p)))
                ensure(a, pins)
                if late() is not None or any(self.owner[b][1] in self.stale[t] for b in bits_of(held)): raise Stuck(7, t)
                moves.append(("do" if t < m else "back", k)); t += 1
        except Stuck as e: self.why[e.args] = self.why.get(e.args, 0) + 1; return None

    def plan(self, cap, seconds=20, seed=0):
        """cheapest schedule of many random attempts: (T_(3) for products, moves)"""
        rng, best, tries, good, end = random.Random(seed), None, 0, 0, time.time() + seconds
        while time.time() < end:
            tries += 1
            if best is None or rng.random() < 0.3:
                par = rng.choice((0, 1, 3, 8)), rng.choice((0, 1, 3, 10, 30, 1000)), rng.choice((0, 0.5, 1, 3, 10)), rng.choice((0, 0.5, 0.9, 1)); tape = []
            else:                                                                 # the same decisions as in the best one up to some point
                par, tape = best[2], best[3][:int(rng.random() * len(best[3]))]
            if len(self.reach_memo) > 10**6: self.reach_memo.clear()
            dice = Tape(tape, rng)
            r = self.attempt(cap, dice, *par, INF if best is None else best[0] + (rng.random() < 0.3))
            if r:
                good += 1
                if best is None or r[0] <= best[0]: best = *r, par, dice.used
        self.stats = tries, good
        return best

    # ------------------------------------------------------------ gates

    def emit(self, moves, scale):
        C = pq.Pure.__new__(pq.Pure)
        C.at, C.dim, C.g, C.free = {}, {}, [], []
        for w in self.reg: C.new(w)
        C.data = C.keep = list(self.reg)
        name, content, pool, t = {}, {}, [], 0                                    # held wire -> its name, products on it

        def spare(avoid=()):
            for w in pool:
                if w not in avoid: return w
            w = f"x{len(C.at) - len(self.reg)}"; C.new(w); pool.append(w)
            return w

        def terms(f, s, goal=None):
            """({wire: coefficient}, constant)"""
            ws, c = self.linear(f[1], s, goal); ws = dict(ws)
            p = f[0]
            if p:
                one = [w for w, ts in enumerate(self.wires) if len(ts) == len(p) > 1 and w in name and content[w] == {i for i, _ in ts} == set(p)
                       and len({p[i] * k % 3 for i, k in ts}) == 1]
                if one: ws[name[one[0]]] = p[self.wires[one[0]][0][0]] * self.wires[one[0]][0][1] % 3
                else:
                    for i, k in p.items(): assert content.get(i) == {i}; ws[name[i]] = k
            return ws, c

        def place(fs, s, avoid, act, goal=None):
            """every form on a wire of its own while act runs; then everything is put back"""
            n0, used, now = len(C.g), [], {}                                      # now: pivot -> (its factor, {wire: coefficient}, constant): new value = factor * old value + ...
            for f in fs:
                ws, c = terms(f, s, goal)
                for q in reversed(used):                                          # q holds k old + rest + d, so old = k (q - rest - d)
                    if ws.get(q):
                        x, (k, rest, d) = ws.pop(q), now[q]
                        ws[q] = x * k % 3; c = (c - x * k * d) % 3
                        for w, y in rest.items(): ws[w] = (ws.get(w, 0) - x * k * y) % 3
                ws = {w: x for w, x in ws.items() if x}
                cand = sorted((w for w in ws if w not in avoid and w not in used), key=lambda w: (w in self.reg, w))
                q = cand[0] if cand else spare({*used, *avoid, *ws})
                k = ws.pop(q, 0) if cand else 1
                if k == 2: C.neg(q)
                for w, x in ws.items(): C.sum(w, q, x)
                if c: C.add_(q, c)
                used.append(q); now[q] = k, ws, c
            n1 = len(C.g); act(used); C.g += pq.dagger(C.g[n0:n1])

        def block(k, fs, e, s, goal=None):
            place(fs, s, {k}, lambda ws: C.mul(*ws, k, e) if len(ws) == 2 else C.sq(ws[0], k, e), goal)

        def pour(k, f, e, s, goal=None):
            """k += e f; for a register wire k the form may contain k itself: k -> -k + (the rest), its own inverse"""
            ws, c = terms(f, s)
            if d := ws.pop(k, 0):
                (_, _, x), *_ = [o[0] for o in self.ops if o[2] == k and o[1] and o[1][0] is f]
                assert goal == k and (1 + x * d) % 3 == 2
                C.neg(k); e = x
            for w, x in ws.items(): C.sum(w, k, e * x % 3)
            if e * c % 3: C.add_(k, e * c)
        for move in moves:
            p = t if t <= self.m else 2 * self.m - t
            if move[0] in ("on", "off"):
                _, b, way = move; w, i = self.owner[b]; e = dict(self.wires[w])[i] * (1 if move[0] == "on" else 2) % 3
                if w not in name: name[w] = spare(); pool.remove(name[w]); content[w] = set()
                k = name[w]
                if way is None: C.sum(name[i], k, e)
                else:
                    *fs, rest = way[1]
                    pour(k, rest, e, self.pos[p])
                    block(k, fs, e * self.ways[i][way[0]][1] % 3, self.pos[p])
                content[w] ^= {i}
                if not content[w]: pool.insert(0, name.pop(w)); del content[w]
            elif move[0] == "rot":
                f, a, b = self.rot[move[1]]
                place([f], self.pos[p], set(), lambda ws: pq.diag(C, ws[0], a, b, scale))
            else:
                k, s = move[1], self.pos[move[1]]
                what, fs, goal = self.ops[k]; n0 = len(C.g)
                e = 1 if move[0] == "do" else 2
                if what[0] == "block": block(what[1], fs, what[2] * e % 3, s, goal)
                elif what[0] == "sum": pour(what[1], fs[0], what[2] * e % 3, s, goal)
                elif what[0] == "phase":
                    g = what[1]; g = g if e == 1 else pq.dagger([g])[0]
                    place(fs, s, set(), lambda ws: C.g.append((g[0], ws[0], *g[2:])))
                else: C.g += [what[1]] if e == 1 else pq.dagger([what[1]])
                t += 1
        assert not name
        return C


@functools.lru_cache(None)
def program(kind, name):
    C, rot = getattr(pq, kind)(name)
    P = Program(C, rot, pq.elements(name)[1]); P.prepare(); P.prepare_search()
    return P


def verify(kind, name, C, x=0.7):
    """(error against the exact operator, resources)"""
    err = pq.check_diagonal(name, kind, x, C)[0]
    i = pq.mx.index(C, pq.elements(name)[1])
    return err, rs.classify(C, lambda see: pq.run(C.g, C, i, rs.random(len(i)), see), set(C.data))


def write(kind, name, moves):
    """write the file of a schedule, read it back, check it; returns the resources"""
    from swiftbot.experiments import schedule
    P, path = program(kind, name), schedule.path_of("pure", kind, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    angles = iter([P.rot[m[1]][1:] for m in moves if m[0] == "rot"])                       # pq.text() finds them numerically, to 12 digits; here they are known
    lines = pq.text(kind, name, (lambda _, x: P.emit(moves, x), *pq.STEPS[kind][1:])).splitlines()
    lines = [" ".join([*w.split()[:2], *(f"{float(a):.17g}" for a in next(angles))]) if w[:5] == "diag " else w for w in lines]
    path.write_text("\n".join(lines) + "\n")
    err, r = verify(kind, name, pq.read(path, 0.7))
    assert err < 1e-12, (kind, name, err)
    path.with_suffix(".json").write_text(json.dumps({k: r[k] for k in ("n", "qubits", "qutrits", "layers", "rot", "time")}) + "\n")
    return err, r


def main() -> None:
    kind, name, *caps = sys.argv[1:]
    P = program(kind, name)
    print(f"{kind} {name}: {P.m} operations, {len(P.prod)} products, {len(P.wires)} possible wires, {len(P.rot)} phases, {len(P.cross) + 1} tables", flush=True)
    for cap in map(int, caps):
        r = P.plan(cap)
        if r is None: print(f"  cap {cap}: nothing found in {P.stats[0]} attempts", flush=True); continue
        err, q = verify(kind, name, P.emit(r[1], 0.7))
        print(f"  cap {cap}: products cost {r[0]:g} ({P.stats[1]} of {P.stats[0]} attempts), error {err:.0e}; {', '.join(f'{v:g} {k}' for k, v in q['n'].items() if v)}; {q['qutrits']} qutrits, {q['layers']} layers, {q['rot']} rotations", flush=True)


if __name__ == "__main__":
    main()
