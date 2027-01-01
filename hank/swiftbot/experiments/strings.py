"""Jordan-Wigner strings on a lattice whose modes are qutrits, where the parity of several modes is not a Clifford function. For qubits this is the operator Gamma of arXiv:1711.05395.

    python -m swiftbot.experiments.strings                                        # checks; writes and checks the files in FILES
    python -m swiftbot.experiments.strings write rows columns modes               # any other size

Before the hopping along one direction the modes are put in an order in which that direction runs fastest. With the axis order (a, b, c), c fastest, the change to (c, a, b) is the exchange of rows r = (a, b) and
columns c. It is diagonal: the sign (-1)^(sum of p(r, c) p(r', c') over r < r', c > c'), p = parity of a site. A binary tree over the rows gives it: P(v, c) = parity of column c over the rows below the
node v, and for two halves u, w of a node
    (-1)^(sum over c of S(u, c) P(w, c)),   S(u, c) = P(u, c + 1) + S(u, c + 1)   (mod 2).
Every pair of rows is in different halves of exactly one node. One xor per site for P, one for S, at most one R = diag(1, 1, -1) per site; depth of order log(rows) + columns. Running parities row by row cost the same with a depth
of order rows. Known for qubits: arXiv:2509.08898 does this very exchange ("2D reflection", Fig. 3c) in constant depth and any reordering in logarithmic depth, with ancillas, measurement and feed-forward; arXiv:2510.05099 in
O(log^2) without. There parities are Clifford; here each xor costs T_(3) gates, so their constant depth does not carry over directly.
Three exchanges bring back the first order, so one is needed per direction, i.e. per link. In the new order the links in the bulk have no other
site in between; the link that closes a periodic line has the L - 2 other sites of the line: their parity once per line, then the sign on the hopping modes before and after.
a xor b = a + b + a b on bits: 3 T_(3), erased by measurement. The erased parities are recomputed for every direction because the hopping changes them.
"""
import functools
import itertools
import pathlib
import sys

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


def tree(C, ws, name):
    """parity of the wires ws in ceil(log2) steps, len(ws) - 1 xors; (wire, number of gates before the last xor)"""
    ws, k, cut = list(ws), 0, len(C.g)
    while len(ws) > 1:
        nxt = []
        for a, b in zip(ws[::2], ws[1::2]): cut = len(C.g); nxt.append(xor2(C, a, b, f"{name}_{k}")); k += 1
        ws = nxt + ws[len(ws) // 2 * 2:]
    return ws[0], cut


def exchange(rows, cols, m, early=False):
    """sign of the change from the order (row, column) to (column, row), m modes per site; early: of the parities inside a site only the last one is kept, the others are computed again to erase it"""
    C = empty()
    for r, c, i in itertools.product(range(rows), range(cols), range(m)): C.new(f"n{r}_{c}_{i}")
    C.keep = C.data = list(C.at)

    def compute():
        level, todo, k = [], [], 0                                                # level: nodes of the tree over the rows, each a list of column parities
        for r in range(rows):
            level.append([])
            for c in range(cols):
                n = len(C.g)
                p, cut = tree(C, [f"n{r}_{c}_{i}" for i in range(m)], f"p{r}_{c}")
                level[-1].append(p)
                if early: C.g += pq.dagger(C.g[n:cut])
        while len(level) > 1:
            nxt = []
            for u, w in zip(level[::2], level[1::2]):
                S = None
                for c in reversed(range(1, cols)):
                    S = xor2(C, u[c], S, f"S{k}_{c - 1}")
                    todo.append((w[c - 1], S))
                if len(level) > 2: nxt.append([xor2(C, a, b, f"P{k}_{c}") for c, (a, b) in enumerate(zip(u, w))])
                k += 1
            if len(level) == 2: break                                             # the parities of the root are not needed
            level = nxt + level[len(level) // 2 * 2:]
        return todo
    n = len(C.g); todo = compute(); back = pq.dagger(C.g[n:])
    pf.signs(C, todo)
    C.g += back
    return C


def extra(m, wilson, L, erase=False):
    """(T_(3), R) per site and direction, an upper bound: m - 1 steps for the parity of a site, 2 for P and S, 1 for the closing link; erase: erasing is paid like computing"""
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


def deep(n):
    """steps of a tree with n leaves"""
    return (n - 1).bit_length()


@functools.lru_cache(None)
def schedule(m, L, early=0):
    """(helper qutrits per site, layers per direction) for a periodic L^3 lattice, m modes per site: the exchange of L^2 rows and L columns, then the parity of the inner sites of every line for the link that closes it (a tree, at worst after
    the parities of the sites; its helpers are fewer). early = b > 0: the parities inside the sites are done in b groups and only the last one of a site is kept, 3 (m - 2) T_(3) more per site"""
    site = 3 * deep(m)                                                            # layers for the parity of a site
    close = site + 3 * deep(L - 2) + 2
    n = layers(exchange(L * L, L, m)) + close
    return (max(1 + (m - 2) / early, 3), n + site * (2 * early - 1)) if early else (m + 1, n)


FILES = (16, 4, 3), (4, 2, 12)                                                    # one direction of a 4^3 lattice, staggered; of a 2^3 lattice, Wilson


def path_of(rows, cols, m, folder="circuits/pure_qutrit"):
    return pathlib.Path(folder) / "signs" / f"exchange_{rows}x{cols}_{m}modes.txt"


def write(rows, cols, m, folder="circuits/pure_qutrit"):
    path = path_of(rows, cols, m, folder); path.parent.mkdir(parents=True, exist_ok=True)
    what = "(-1)^(sum of p(r, c) p(s, d) over r < s, c > d), p = parity of the modes of a site, wire n<row>_<column>_<mode>; the second half only erases"
    path.write_text(pq.text("exchange", f"{rows} rows, {cols} columns, {m} modes per site", (lambda n, x: exchange(rows, cols, m), None, what)))
    return path


def check(rows, cols, m, samples=200, C=None):
    C = C or exchange(rows, cols, m)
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
    if sys.argv[1:2] == ["write"]: print(write(*map(int, sys.argv[2:5]))); return
    for rows, cols, m in ((2, 2, 1), (3, 3, 1), (4, 3, 3), (3, 4, 3), (2, 3, 12)):
        err, t3, r, n = check(rows, cols, m)
        print(f"{rows} x {cols} sites, {m} modes: error {err:.0e}, {t3:g} T_(3) = {t3 / rows / cols:.1f} per site (bound {3 * (m + 1)}), {r} R, {n} qutrits", flush=True)
    for size in FILES: print(path := write(*size), f"error {check(*size, C=pq.read(path, 0))[0]:.0e}", flush=True)


if __name__ == "__main__":
    main()
