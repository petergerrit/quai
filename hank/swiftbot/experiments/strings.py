"""Jordan-Wigner strings on a lattice whose modes are qutrits, where the parity of several modes is not a Clifford function. For qubits this is the operator Gamma of arXiv:1711.05395.

    python -m swiftbot.experiments.strings

Before the hopping along one direction the modes are put in an order in which that direction runs fastest. With the axis order (a, b, c), c fastest, the change to (c, a, b) is the exchange of rows r = (a, b) and
columns c. It is diagonal: the sign (-1)^(sum of p(r, c) p(r', c') over r < r', c > c'), p = parity of a site. With running parities
    R(r, c) = p(r, c + 1) + R(r, c + 1),   Q(r + 1, c) = Q(r, c) + R(r, c)   (mod 2)
it is the product of (-1)^(p Q), one R = diag(1, 1, -1) per site. Three exchanges bring back the first order, so one is needed per direction, i.e. per link. In the new order the links in the bulk have no other
site in between; the link that closes a periodic line has the L - 2 other sites of the line: their parity once per line, then the sign on the hopping modes before and after.
a xor b = a + b + a b on bits: 3 T_(3), erased by measurement. The erased parities are recomputed for every direction because the hopping changes them.
"""
import functools
import itertools

import numpy as np

from swiftbot.experiments import pure_fermions as pf
from swiftbot.experiments import pure_qutrit as pq


def empty():
    C = pq.Pure.__new__(pq.Pure)
    C.at, C.dim, C.g, C.free, C.data = {}, {}, [], [], []
    return C


def xor2(C, a, b, out):
    """out = a xor b, a and b wires or None for 0; returns the wire of the result"""
    if a is None or b is None: return a or b
    C.lin(out, **{a: 1, b: 1}); C.both_bits(a, b, out)
    return out


def exchange(rows, cols, m, early=False):
    """sign of the change from the order (row, column) to (column, row), m modes per site; early: of the parities inside a site only the last one is kept, the others are computed again to erase it"""
    C = empty()
    for r, c, i in itertools.product(range(rows), range(cols), range(m)): C.new(f"n{r}_{c}_{i}")
    C.keep = C.data = list(C.at)

    def compute():
        p, Q = {}, {}
        for r, c in itertools.product(range(rows), range(cols)):
            w = None
            n = len(C.g)
            for i in range(m):
                k, w = len(C.g), xor2(C, w, f"n{r}_{c}_{i}", f"p{r}_{c}_{i}")
            if early: C.g += pq.dagger(C.g[n:k])
            p[r, c] = w
        for r in range(rows):
            R = None
            for c in reversed(range(cols)):
                Q[r + 1, c] = xor2(C, Q.get((r, c)), R, f"Q{r + 1}_{c}")
                R = xor2(C, p[r, c], R, f"R{r}_{c}")
        return [(p[r, c], Q[r, c]) for r, c in p if Q.get((r, c))]
    n = len(C.g); todo = compute(); back = pq.dagger(C.g[n:])
    pf.signs(C, todo)
    C.g += back
    return C


def extra(m, wilson, L, erase=False):
    """(T_(3), R) per site and direction, an upper bound: m - 1 steps for the parity of a site, 2 for R and Q, 1 for the closing link; erase: erasing is paid like computing"""
    hop = 6 if wilson else 3
    return 3 * (m - 1 + 2 + 1) * (2 if erase else 1), 1 + 2 * hop / L


def layers(C):
    """layers of T_(3) and R when everything that can runs at once; the second half, after the signs, only erases (free by measurement)"""
    at, last = dict.fromkeys(C.at, 0), max(i for i, g in enumerate(C.g) if g[0] == "r")
    for g in C.g[:last + 1]:
        ws = g[1:3] if g[0] == "sum" else g[1:2]
        t = max(at[w] for w in ws) + (g[0] in ("t3", "r"))
        for w in ws: at[w] = t
    return max(at.values())


@functools.lru_cache(None)
def schedule(m, L, early=0):
    """early = b > 0: the parities inside the sites are done in b groups and only the last one of a site is kept, 3 (m - 2) T_(3) more per site. (helper qutrits per site, layers per direction) for a periodic L^3 lattice, m modes per site: the exchange of L^2 rows and L columns, and the parity of the inner sites of every line for the link
    that closes it (3 layers more per row; a chain, at worst after the parities of the sites; its helpers are fewer)"""
    chain = 3 * (m - 1)                                                            # layers for the parity of a site
    if early: return max(1 + (m - 2) / early, 3), layers(exchange(L, L, m)) + 3 * (L * L - L) + chain * (2 * early - 1) + chain + 3 * (L - 2) + 2
    return m + 1, layers(exchange(L, L, m)) + 3 * (L * L - L) + chain + 3 * (L - 2) + 2


def check(rows, cols, m, samples=200):
    C = exchange(rows, cols, m)
    rng = np.random.default_rng(0)
    x = np.zeros((samples, len(C.at)), np.int8); x[:, :len(C.data)] = rng.integers(0, 2, (samples, len(C.data)))
    x = np.unique(x, axis=0)
    y, amp = pf.run(C, x, np.ones(len(x), complex), 10**7)
    p = x[:, :len(C.data)].reshape(len(x), rows, cols, m).sum(3) % 2
    want = np.ones(len(x))
    for (r, c), (s, d) in itertools.product(itertools.product(range(rows), range(cols)), repeat=2):
        if r < s and c > d: want *= (-1.0)**(p[:, r, c] * p[:, s, d])
    a, b = np.lexsort(x.T), np.lexsort(y.T)
    ok = len(x) == len(y) and (x[a] == y[b]).all()
    t = C.tally()
    return float(abs(amp[b] - want[a]).max()) if ok else 9.0, t["T3"] / 2, t.get("R", 0), len(C.at)


def main() -> None:
    for rows, cols, m in ((2, 2, 1), (3, 3, 1), (4, 3, 3), (3, 4, 3), (2, 3, 12)):
        err, t3, r, n = check(rows, cols, m)
        print(f"{rows} x {cols} sites, {m} modes: error {err:.0e}, {t3:g} T_(3) = {t3 / rows / cols:.1f} per site (bound {3 * (m + 1)}), {r} R, {n} qutrits", flush=True)


if __name__ == "__main__":
    main()
