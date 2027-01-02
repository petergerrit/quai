"""Closing links of periodic lines with mode qutrits: the string parity from the site parities of the exchange.

One change of direction on an A x L x L piece of lattice: rows r = a L + b, columns c; after the exchange the order is (c, a, b), so the lines of the next hopping direction are the sites
(a, b = 0..L-1, c) and the link that closes a line has the sites b = 1..L-2 in between. The circuit is strings.exchange with the site parities kept until the closing links have hopped, then one
tree per line over the kept parities: at most one xor per site for the closing links, as the bound strings.extra assumes. The whole-step circuits of trotter.py do not share the parities.
Written in the second check of the referee round of 2027-01-01.

    python -m swiftbot.experiments.closing_links [A L m samples]
"""
import itertools
import sys
import time

import numpy as np

from swiftbot.experiments import pure_fermions as pf
from swiftbot.experiments import pure_qutrit as pq
from swiftbot.experiments import strings as st


def check(A, L, m, samples=200):
    """T_(3) per site of each part, the bound used in the totals, and the checks on random occupations"""
    rows, cols = A * L, L
    C = st.empty()
    for r, c, i in itertools.product(range(rows), range(cols), range(m)): C.new(f"n{r}_{c}_{i}")
    C.keep = C.data = list(C.at)
    n = rows * cols * m

    k0 = len(C.g)
    p = [[st.tree(C, [f"n{r}_{c}_{i}" for i in range(m)], f"p{r}_{c}")[0] for c in range(cols)] for r in range(rows)]      # parities of the sites, m - 1 xors each
    k1 = len(C.g)
    level, todo, k = [list(x) for x in p], [], 0                                       # the tree over the rows, as in strings.exchange
    while len(level) > 1:
        nxt = []
        for u, w in zip(level[::2], level[1::2]):
            S = None
            for c in reversed(range(1, cols)):
                S = st.xor2(C, u[c], S, f"S{k}_{c - 1}")
                todo.append((w[c - 1], S))
            if len(level) > 2: nxt.append([st.xor2(C, a, b, f"P{k}_{c}") for c, (a, b) in enumerate(zip(u, w))])
            k += 1
        if len(level) == 2: break
        level = nxt + level[len(level) // 2 * 2:]
    k2 = len(C.g)
    pf.signs(C, todo)
    k3 = len(C.g)
    C.g += pq.dagger(C.g[k1:k2])                                                       # P and S erased, the site parities stay
    k4 = len(C.g)
    line = {(a, c): st.tree(C, [p[a * L + b][c] for b in range(1, L - 1)], f"L{a}_{c}")[0] for a in range(A) for c in range(cols)}
    k5 = len(C.g)
    first = list(C.g)                                                                  # here the closing links would hop
    C.g += pq.dagger(C.g[k4:k5]) + pq.dagger(C.g[k0:k1])

    t3 = lambda a, b: sum(g[0] == "t3" for g in C.g[a:b])
    sites = rows * cols
    out = {"sites": sites, "site parities": t3(k0, k1) / sites, "P and S": t3(k1, k2) / sites, "line parities": t3(k4, k5) / sites, "together": (t3(k0, k2) + t3(k4, k5)) / sites,
           "bound": st.extra(m, m == 12, L)[0], "R": sum(g[0] == "r" for g in C.g) / sites, "helpers": (len(C.at) - n) / sites}

    if samples:
        t = time.time()
        rng = np.random.default_rng(3)
        occ = np.unique(rng.integers(0, 2, (samples, n)), axis=0)
        x = np.zeros((len(occ), len(C.at)), np.int8); x[:, :n] = occ
        N = occ.reshape(len(occ), rows, cols, m).sum(3)
        below = np.zeros_like(N); suffix = np.cumsum(N[:, ::-1, :], axis=1)[:, ::-1, :] - N
        below[:, :, 1:] = np.cumsum(suffix, axis=2)[:, :, :-1]
        want = (-1.0)**((N * below).sum((1, 2)) % 2)
        whole = C.g
        C.g = first                                                                    # up to the point where the closing links hop
        y, amp = pf.run(C, x, np.ones(len(x), complex), 10**7)
        a_, b_ = np.lexsort(x[:, :n].T), np.lexsort(y[:, :n].T)
        ok = bool((x[a_, :n] == y[b_, :n]).all())
        y, amp = y[b_], amp[b_]; Ns = N[a_]
        good_line = all((y[:, C.at[w]] == Ns[:, a * L + 1:a * L + L - 1, c].sum(1) % 2).all() for (a, c), w in line.items())
        good_site = all((y[:, C.at[p[r][c]]] == Ns[:, r, c] % 2).all() for r in range(rows) for c in range(cols)) if m > 1 else True
        sign_mid = float(abs(amp - want[a_]).max())
        C.g = whole
        y, amp = pf.run(C, x, np.ones(len(x), complex), 10**7)
        b_ = np.lexsort(y.T); a2 = np.lexsort(x.T)
        end = bool((x[a2] == y[b_]).all()); err = float(abs(amp[b_] - want[a2]).max())
        out |= {"occupations": len(occ), "line": good_line, "site": good_site, "unchanged": ok, "sign": sign_mid, "clean": end, "error": err, "seconds": time.time() - t}
    return out


def main() -> None:
    for size in ([tuple(map(int, sys.argv[1:5]))] if sys.argv[1:] else [(2, 4, 3, 200), (3, 5, 3, 200), (1, 4, 12, 200), (2, 6, 2, 200)]):
        r = check(*size)
        print(f"{size[0] * size[1]} x {size[1]} sites, {size[2]} modes, lines of {size[1]}: T_(3) per site: site parities {r['site parities']:.2f}, P and S {r['P and S']:.2f}, line parities for the closing links "
              f"{r['line parities']:.2f}, together {r['together']:.2f} (bound used: {r['bound']}); R {r['R']:.2f} per site; helper qutrits {r['helpers']:.2f} per site", flush=True)
        if "error" in r:
            print(f"   {r['occupations']} random occupations: at the hop the line wires hold the parity of the inner sites: {r['line']}; site parities right: {r['site']}; occupations unchanged: {r['unchanged']}; "
                  f"sign of the exchange error {r['sign']:.1e}; after erasing all helpers 0: {r['clean']}, error {r['error']:.1e}; {r['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
