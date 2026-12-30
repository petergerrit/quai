"""Closed loops and the two-link electric term without inversion gates, checked as sequences of the circuits of this folder.

Loops of one forward and one backward run (plaquette, rectangle) only multiply links that are neighbours in the chain 1, 2, .., n, the connectivity assumed in
arXiv:2203.02823. The two-link term is Eqs. (8), (9) of that paper; its circuit uses two inversions, the reversed multiplication removes them.

    python -m swiftbot.experiments.loops
"""
import numpy as np

from swiftbot.experiments import hopping as hp
from swiftbot.experiments import kinetic as kn
from swiftbot.experiments import multiply as mu

# signed links in the order of the loop
LOOPS = {"plaquette": "+1 +2 -3 -4", "2x1 rectangle": "+1 +2 +3 -4 -5 -6", "bent rectangle": "+1 +2 -3 +4 -5 -6"}


def plan(loop):
    """Multiplications (control, target, reversed) that bring the loop, up to a cyclic shift, onto one link: n - 1 for n links."""
    links = [(int(x[1:]), x[0] == "+") for x in loop.split()]
    while links[0][1] == links[-1][1] and not all(s == links[0][1] for _, s in links):
        links = links[1:] + links[:1]                                             # start where the orientation changes
    runs = []
    for k, s in links:
        if runs and runs[-1][1] == s: runs[-1][0].append(k)
        else: runs.append(([k], s))
    out, left = [], []
    for ks, s in runs:                                                            # g1 g2 .. onto the last factor; a^-1 b^-1 = (b a)^-1
        ks = ks if s else ks[::-1]
        out += [(a, b, False) for a, b in zip(ks, ks[1:])]                         # neighbours only
        left.append((ks[-1], s))
    if left[0][1]: left = left[1:] + left[:1]                                     # now B^-1 A B^-1 A ...
    if len(left) == 1: return out, left[0]
    good = []
    for (b, _), (a, _) in zip(left[::2], left[1::2]):
        out.append((b, a, True)); good.append(a)
    for a in good[-2::-1]: out.append((a, good[-1], False))
    return out, (good[-1], True)


def check_loop(name, loop, samples=500, seed=0):
    """Largest error of Re tr of the register the plan ends on, for random links; each product goes through the circuit."""
    C = mu.multiply(name)
    els, idx = mu.elements(name)
    where = {int(i): k for k, i in enumerate(idx)}
    m, n = len(kn.bits(name)), len(C.at)
    rng = np.random.default_rng(seed)
    links = sorted({int(x[1:]) for x in loop.split()})
    reg = {k: rng.integers(len(els), size=samples) for k in links}
    exact = np.broadcast_to(np.eye(els.shape[1]), (samples,) + els.shape[1:])
    for x in loop.split():
        g = els[reg[int(x[1:])]]
        exact = exact @ (g if x[0] == "+" else g.conj().transpose(0, 2, 1))
    steps, (end, _) = plan(loop)
    for a, b, back in steps:
        i, _ = kn.sparse_permute([g for g in (C.g[::-1] if back else C.g)], C.at, n, ((idx[reg[a]] << m) | idx[reg[b]]) << (n - 2 * m))
        i >>= n - 2 * m
        assert (i >> m == idx[reg[a]]).all()
        reg[b] = np.array([where[int(k)] for k in i & ((1 << m) - 1)])
    return abs(np.trace(els[reg[end]], axis1=1, axis2=2).real - np.trace(exact, axis1=1, axis2=2).real).max(), len(steps)


def check_two_link(name, tau=0.7, seed=0):
    """M^dag K_1 M against exp(-i tau sum_gamma (1 - R_1(gamma) L_2(gamma))), |g1, g2> -> |g1 gamma, gamma^-1 g2>, on a random state."""
    els, idx = mu.elements(name)
    N, H = len(els), kn.hamiltonian(name)
    tab, _ = mu.table(name)
    where = np.zeros(idx.max() + 1, int); where[idx] = np.arange(N)
    tab = where[tab]                                                              # tab[g, h] = position of g h
    e = int(np.flatnonzero((tab == np.arange(N)[None]).all(1))[0])
    inv = (tab == e).argmax(1)
    gamma = np.flatnonzero(abs(H[:, e] + 1) < 1e-9)
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); psi /= np.linalg.norm(psi)

    def ham(v):
        out = len(gamma) * v
        for c in gamma: out = out - v[np.ix_(tab[:, inv[c]], tab[c])]             # amplitude at (g1, g2) comes from (g1 c^-1, c g2)
        return out
    want, parts = psi.copy(), int(np.ceil(tau * len(gamma)))                      # short Taylor steps: no cancellation
    for _ in range(parts):
        term = want
        for k in range(1, 40):
            term = -1j * tau / parts / k * ham(term); want = want + term
            if np.linalg.norm(term) < 1e-17: break
    # circuits: M (control 1, target 2), kinetic step on link 1, M^dag
    rows = np.arange(N)[:, None]
    after = np.empty_like(psi); after[rows, tab] = psi                            # M, checked on all pairs in multiply.py
    w, B = np.linalg.eigh(H)                                                      # kinetic step, checked in kinetic.py
    after = B @ (np.exp(-1j * tau * w)[:, None] * (B.T @ after))
    return np.linalg.norm(after[rows, tab] - want)


def main() -> None:
    for name in hp.SHAPE:
        for what, loop in LOOPS.items():
            err, k = check_loop(name, loop)
            steps = plan(loop)[0]
            near = all(abs(a - b) == 1 for a, b, _ in steps)
            print(f"{name:13s} {what:15s}{' neighbours only,' if near else ''} {2 * k} multiplications, 0 inversions, error of Re tr {err:.0e}", flush=True)
        if len(mu.elements(name)[0]) <= 108:
            print(f"{name:13s} two-link electric term = 2 multiplications and one kinetic step: error {check_two_link(name):.0e}", flush=True)


if __name__ == "__main__":
    main()
