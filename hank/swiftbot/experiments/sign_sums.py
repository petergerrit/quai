"""Fewer helper qutrits in the mixed kinetic step of Sigma(72x3) and Sigma(216x3).

    python -m swiftbot.experiments.sign_sums

The column transform (mixed.column) needs three quadratic phases on r, one after the other, with the coefficients c1 = p (t - u), c2 = p (t + u - t u), c3 = p (t + t u) (+ p y), t and u bits. With
m1, m2, m3 = p with the signs (-1)^t, (-1)^u, (-1)^(t + u) and m4 = p y these are c1 = m1 - m2, c2 = -(m1 + m2 + m3), c3 = m3 - m2 (+ m4), because (-1)^t = 1 + t mod 3. mixed.column keeps seven values on helpers. Here p itself is
changed and restored, and sums are kept instead of their terms.

Sums, signs and exchanges of qutrit wires are free, so only the space spanned by the wires matters, a subspace V of F_3^5 with basis p, m1, m2, m3, m4. Moves:
    sign of t, of u or of t + u on one wire, an entangler:  W + <v> -> W + <T v>,  T: p <-> m1, m2 <-> m3, or p <-> m2, m1 <-> m3, or p <-> m3, m1 <-> m2; not for a v that contains m4.
        The sign of t + u is one entangler between two free CNOTs (u += t, sign of u, u += t)
    one wire += p y, four T_(3):               W + <v> -> W + <v + m4>, p in W
Wanted: c1, c2, c3 in V in this order, m4 in V at any time, and V = <p> at the start and at the end. There are 2664 subspaces, so the search is complete: the result is the cheapest sequence of these moves for the
given number of wires, entangler = 8 T_(3). Cheapest among these moves only: other ways to get the three phases are not excluded. Without a helper the one wire only ever holds p, m1, m2 or m3, so there is no solution.
"""
import functools
import heapq
import itertools

from swiftbot.experiments import mixed as mx

P = (1, 0, 0, 0, 0)
M4 = (0, 0, 0, 0, 1)
SIGN = {"t": (1, 0, 3, 2), "u": (2, 3, 0, 1), "tu": (3, 2, 1, 0)}                 # images of p, m1, m2, m3
ENTANGLER, PRODUCT = 8, 4


def plus(a, b, k=1): return tuple((x + k * y) % 3 for x, y in zip(a, b))


def sign(bit, v): return tuple(v[SIGN[bit].index(i)] for i in range(4)) + (v[4],)


@functools.lru_cache(None)
def span(vs):
    """reduced echelon basis"""
    rows, out = [v for v in vs if any(v)], []
    while rows:
        k, r = min((next(i for i, x in enumerate(v) if x), v) for v in rows)
        r = tuple(x * r[k] % 3 for x in r)
        rows = [w for w in (plus(v, r, -v[k]) for v in rows) if any(w)]
        out = [plus(v, r, -v[k]) for v in out] + [r]
    return tuple(sorted(out, reverse=True))


def inside(v, V): return span(V + (v,)) == V


@functools.lru_cache(None)
def moves(V, wires, product):
    """[(cost, op, v, W, new V)]: the wire with v, the others spanning W"""
    out, n = {}, len(V)
    vectors = [v for c in itertools.product(range(3), repeat=n) if any(c) for v in [functools.reduce(lambda a, b: plus(a, b[1], b[0]), zip(c, V), (0,) * 5)] if next(filter(None, v)) == 1]
    for v in vectors:
        rest = [V] if n < wires else []                                           # room for a copy of v
        rest += {span(W) for W in itertools.product(*([plus(b, v, k) for k in range(3)] for b in V)) if len(span(W)) == n - 1 and not inside(v, span(W))} if n > 1 else {()}
        for W in rest:
            if not v[4]:
                for bit in SIGN: out.setdefault((ENTANGLER, span(W + (sign(bit, v),))), (bit, v, W))
            if product and W and inside(P, W):
                for k in (1, 2): out.setdefault((PRODUCT, span(W + (plus(v, M4, k),))), ("product", v, W, k))
    if product and n < wires and inside(P, V): out.setdefault((PRODUCT, span(V + (M4,))), ("product", (0,) * 5, V, 1))
    return [(c, *op[:3], op[3] if op[3:] else 1, new) for (c, new), op in out.items()]


@functools.lru_cache(None)
def plan(wires, product):
    """(cost, [step]) with step = (op, v, W, k) or ("use", i); wires: p and its helpers"""
    want = [(0, 1, 2, 0, 0), (0, 2, 2, 2, 0), (0, 0, 2, 1, int(product))]
    start = ((P,), 0, not product)
    best, todo, tick = {start: (0, None, None)}, [(0, 0, start)], itertools.count(1)
    while todo:
        d, _, s = heapq.heappop(todo)
        V, i, m4 = s
        if d > best[s][0]: continue
        if V == (P,) and i == 3 and m4:
            path = []
            while best[s][1]: path.append(best[s][2]); s = best[s][1]
            return d, path[::-1]
        nxt = [(c, (new, i, m4), (op, v, W, k)) for c, op, v, W, k, new in moves(V, wires, product)]
        if i < 3 and inside(want[i], V): nxt.append((0, (V, i + 1, m4), ("use", want[i])))
        if not m4 and inside(M4, V): nxt.append((0, (V, i, True), ("use", M4)))
        for c, t, step in nxt:
            if t not in best or d + c < best[t][0]: best[t] = d + c, s, step; heapq.heappush(todo, (d + c, next(tick), t))
    return None


class Wires:
    """the values on the wires, and the free gates that bring a wanted value onto one of them"""
    def __init__(self, C, helpers):
        self.C, self.v = C, {"p": P} | {f"m{i + 1}": (0,) * 5 for i in range(helpers)}
        for w in self.v: C.at.get(w) is None and C.new(w, 3)

    def add(self, a, b, k): self.C.sum(a, b, k); self.v[b] = plus(self.v[b], self.v[a], k)

    def bring(self, v, W=None):
        """a wire with value v; with W the other wires span W"""
        for c in sorted(itertools.product(range(3), repeat=len(self.v)), key=lambda c: 3 - c.count(0)):
            if functools.reduce(lambda a, b: plus(a, b[1], b[0]), zip(c, self.v.values()), (0,) * 5) != v: continue
            for w, k in zip(self.v, c):
                if not k and any(v): continue
                new = {x: y for x, y in self.v.items() if x != w}
                if not any(v):
                    if any(self.v[w]): continue
                elif W is not None and not any(self.fits(new, v, W)): continue
                if k == 2: self.C.neg(w); self.v[w] = tuple(-x % 3 for x in self.v[w])
                for x, kx in zip(self.v, c):
                    if x != w and kx: self.add(x, w, kx)
                if W is not None:
                    for x in new:
                        j = next(j for j in range(3) if not any(plus(self.v[x], v, j)) or inside(plus(self.v[x], v, j), W))
                        if j: self.add(w, x, j)
                return w
        # v needs an empty wire
        w = next(w for w, x in self.v.items() if not any(x))
        for c in itertools.product(range(3), repeat=len(self.v)):
            if functools.reduce(lambda a, b: plus(a, b[1], b[0]), zip(c, self.v.values()), (0,) * 5) == v: break
        for x, k in zip(self.v, c):
            if x != w and k: self.add(x, w, k)
        return w

    def fits(self, new, v, W):
        """can the other wires be changed by multiples of v so that they span W?"""
        got = [next((plus(x, v, j) for j in range(3) if not any(plus(x, v, j)) or inside(plus(x, v, j), W)), None) for x in new.values()]
        yield None not in got and span(tuple(got)) == W


def column(C, helpers, product):
    """the three phases on r, as in mixed.column"""
    w, used = Wires(C, helpers), 0
    for op, v, *rest in plan(helpers + 1, product)[1]:
        if op == "use":
            x = w.bring(v)
            if v == M4: C.lone(x, 2); continue
            if used == 1: C.f("r")
            C.quad(x, "r"); C.lone(x, -2)
            if used == 1: C.f("r", -1)
            used += 1
            continue
        W, k = rest
        x = w.bring(v, W)
        if op == "product":
            a = next((y for y in w.v if y != x and w.v[y] == P), None)
            if a is None:                                                         # p is a sum of the other wires: bring it onto one of them
                others = {y: z for y, z in w.v.items() if y != x}
                c = next(c for c in itertools.product(range(3), repeat=len(others)) if functools.reduce(lambda s, b: plus(s, b[1], b[0]), zip(c, others.values()), (0,) * 5) == P)
                a = next(y for y, k0 in zip(others, c) if k0); ka = dict(zip(others, c))[a]
                if ka == 2: C.neg(a); w.v[a] = tuple(-z % 3 for z in w.v[a])
                for y, k0 in zip(others, c):
                    if y != a and k0: w.add(y, a, k0)
            C.mul(a, "y", x, k); w.v[x] = plus(w.v[x], M4, k)
        else:
            if op == "tu": C.cx("t", "u")
            C.cneg("u" if op == "tu" else op, x); w.v[x] = sign(op, w.v[x])
            if op == "tu": C.cx("t", "u")
    # only p is left: on the wire p
    if not any(w.v["p"]): w.add(next(y for y, z in w.v.items() if any(z)), "p", 1)
    if w.v["p"] != P: C.neg("p"); w.v["p"] = tuple(-z % 3 for z in w.v["p"])
    for y, z in w.v.items():
        if y != "p" and any(z): w.add("p", y, -z[0])
    assert w.v["p"] == P and not any(any(z) for y, z in w.v.items() if y != "p")


def block(name, helpers=None):
    """the gates of the three phases in mixed.build, without the gates before and after"""
    C = mx.build(name, helpers)[0]
    A = mx.build(name)[0]
    first = next(i for i, g in enumerate(A.g) if g == ("sum", "p", "m1", 1))
    last = max(i for i, g in enumerate(A.g) if g[:3] == ("sum", "p", "m1")) + 1
    return C.g[first:len(C.g) - (len(A.g) - last)]


def replace(C, name, helpers):
    """C: a circuit U^dag (phases) U from schedule.py that contains the block of mixed.column and its inverse. Both become the block with fewer helpers, in one piece. The block acts on r only and restores p; gates that stood
    between its gates neither touch r nor change p, t, u, so they may come after it"""
    old, new = block(name), block(name, helpers)
    gates, end = list(C.g), 0
    for b, n in ((old, new), (mx.dagger(old), mx.dagger(new))):
        i, rest = gates.index(b[0], end), []
        j = i
        for g in b:
            while gates[j] != g: rest.append(gates[j]); j += 1
            j += 1
        assert all("r" not in g[1:] and (g[3] if g[0] == "e32" else g[2] if g[0] in ("e23", "sum") else g[-1] if g[0] in ("x", "cx", "ccx") else g[1]) not in ("p", "t", "u", "y") for g in rest), "a gate in between touches r, p, t, u or y"
        gates[i:j] = n + rest; end = i + len(n)
    used = {w for g in gates for w in g[1:] if isinstance(w, str)}
    D = mx.Mixed(name)
    for w in C.at:
        if w in used and w not in D.at: D.new(w, C.dim[w])
    for g in gates:
        for w in g[1:]:
            if isinstance(w, str) and w not in D.at: D.new(w, 3)
    D.g = gates
    return D


def main() -> None:
    for name, product in (("Sigma(72x3)", False), ("Sigma(216x3)", True)):
        for helpers in range(5):
            r = plan(helpers + 1, product)
            print(name, helpers, "helpers:", "impossible" if r is None else f"cost {r[0]}: {sum(s[0] in SIGN for s in r[1])} entanglers, {sum(s[0] == 'product' for s in r[1])} products", flush=True)


if __name__ == "__main__":
    main()
