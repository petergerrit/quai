"""Hopping terms on one link with every wire a qutrit: staggered fermions (k = 0 below) and Wilson fermions (Wilson parameter r = 1, d = 3, directions k = 1, 2, 3).

    python -m swiftbot.experiments.pure_fermions [GROUP ...]

Staggered: exp(-i t (psi_x^dag U(g) psi_y + h.c.)), three modes per site. Wilson:
exp(-i t H), H = psi_x^dag (M/2) (x) U(g) psi_y + h.c., M = gamma^0 (i gamma^k - 1), gamma^0 = diag(1, 1, -1, -1), gamma^k = ((0, sigma_k), (-sigma_k, 0)).
M has rank 2: M = 2 sum_a |u_a><v_a| with u_a = (-e_a, i sigma_k e_a)/sqrt 2, v_a = (e_a, i sigma_k e_a)/sqrt 2, a = 1, 2. So two of the four spinor components hop, after one
rotation of two modes per colour, a and site. All u_a and v_a are orthogonal: at one site the forward link uses the u_a and the backward link the v_a, after the same rotation, so all
links of one direction commute and each site is rotated once before and once after them. (arXiv:2612.19261 counts four components, which is needed for r != 1 only.)

Every mode is a qutrit in 0, 1. Mode order: site x, then site y; on a site the spinor components 2, 3, 1, 0, each with colours 0, 1, 2, so the hopping modes of the two sites are neighbours. All signs
between the modes of the link are part of the circuit; strings through other sites are not. A sign (-1)^(a b) of two modes is one gate R = diag(1, 1, -1) on a + b.
For the group element the modes n0, n1, n2 of one component become k = n0 + n1 + n2 and c = n1 - n2 + n0 n1 n2 (mod 3): c is the colour for one particle, minus the missing colour for two.
"""
import functools
import itertools
import sys

import numpy as np

from swiftbot.experiments import pure_qutrit as pq

ORDER = (2, 3, 1, 0)                                                              # 140 R per link, tied with (3, 2, 0, 1); the other two orders with neighbouring hopping modes need 158
SIGMA = {1: np.array([[0, 1], [1, 0]]), 2: np.array([[0, -1j], [1j, 0]]), 3: np.diag([1, -1])}


HADAMARD = np.array([[1, 1], [1, -1]]) / 2**0.5


def triple(site, a):
    return [f"n{site}{a}{c}" for c in range(3)]


def modes(k=3):
    return [w for site in "xy" for a in (ORDER if k else (0,)) for w in triple(site, a)]


def signs(C, pairs):
    """(-1)^(sum of n_a n_b over the pairs)"""
    for a, b in sorted(pairs):
        C.sum(a, b); C.add("r", b); C.sum(a, b, -1)


@functools.lru_cache(None)
def inversions(order, pairs):
    """mode pairs that change places when the modes are put in an order with the two modes of every pair next to each other; the order with the fewest"""
    pos, best = {w: i for i, w in enumerate(order)}, None
    for p in itertools.permutations(pairs):
        new = [w for ab in p for w in ab]
        inv = [(a, b) if pos[a] < pos[b] else (b, a) for i, a in enumerate(new) for b in new[i + 1:] if pos[a] > pos[b]]
        inside = [w for w in order if w not in new]                               # modes in the middle that belong to no pair
        assert not any(min(map(pos.get, new)) < pos[w] < max(map(pos.get, new)) for w in inside)
        if best is None or len(inv) < len(best): best = inv
    return frozenset(best)


def rotate(C, a, b, m):
    """2x2 matrix m (det 1) on neighbouring modes a, b"""
    k = C.span(lambda: (C.sum(b, a, 2), C.sq(a, b), C.sum(a, b, 2)))              # a: 1, 2 = particle on a, on b; b: both occupied
    ext = np.eye(3, dtype=complex); ext[1:, 1:] = m
    C.u(a, ext)
    C.g.extend(pq.dagger(C.g[k[0]:k[1]]))


def partner(k, a):
    return 2 + int(np.flatnonzero(SIGMA[k][:, a])[0])


def spin(C, site, k):
    """after this, mode a holds u_a and mode partner(k, a) holds v_a (times a phase): the same rotation serves the forward and the backward link of the site"""
    todo = [(triple(site, a)[c], triple(site, partner(k, a))[c], a) for a in (0, 1) for c in range(3)]
    q = inversions(tuple(w for a in ORDER for w in triple(site, a)), tuple((a, b) for a, b, _ in todo))
    signs(C, q)
    for a, b, i in todo:
        phi = 1j * SIGMA[k][partner(k, i) - 2, i]
        rotate(C, a, b, (np.array([[-1, -np.conj(phi)], [phi, -1]]) / 2**0.5).conj().T)    # columns before the dagger: u_a, -conj(phi) v_a
    signs(C, q)


def pack(C, n):
    """bits n0, n1, n2 -> k, c, 0"""
    n0, n1, n2 = n
    C.sum(n1, n0); C.sum(n2, n0); C.sum(n2, n1, 2)
    k = C.span(lambda: (C.sq(n0, "kk"), C.lin("k0", one=1, kk=-1)))
    C.both_bits(n2, "k0", n1)
    C.sum(n1, n2, -1); C.sum(n0, n2, -1); C.sum("kk", n2)                         # n2 = c + k - k^2 - k c^2 on the eight states
    j = C.span(lambda: C.sq(n1, "cc")); C.mul(n0, "cc", n2); pq.mx_undo(C, j)
    pq.mx_undo(C, k)


def colour(C, name, n):
    """R(g) on three modes, up to the sign (-1)^(n0 n2) before and after"""
    k = C.span(lambda: pack(C, n))
    back = pq.dagger(C.g[k[0]:k[1]])
    if "s" in pq.KEYS[name]: pq.weil(C, n[0], n[1], False)
    C.mul(n[0], "r", n[1], -1)                                                    # E^r
    C.g.extend(back); pq.clear(C, *({w for g in back for w in pq.wires(g)} - set(n)))
    for w, q in zip(n, (0, 1, 2)):                                                # C^q, omega^p: omega^(n (p + colour q)), Clifford
        C.f(w); C.sum("p", w, -1)
        if q: C.sum("q", w, -q)
        C.f(w, -1)


def step(name, x, k=3, spins=True):
    """spins: with the spin rotations of both sites"""
    C = pq.Pure(name)
    for w in modes(k): C.new(w)
    C.keep = list(C.at)
    X, Y = [triple("x", a) for a in ((0, 1) if k else (0,))], [triple("y", partner(k, a) if k else 0) for a in ((0, 1) if k else (0,))]
    cyc = frozenset((n[0], n[2]) for n in Y)                                      # order of two particles: n + 1, n + 2 after the missing colour n
    if k and spins: spin(C, "x", k); spin(C, "y", k)
    signs(C, cyc)
    for n in Y: colour(C, name, n)
    pq.compact(C); wires = set(C.at)
    pre, C.g = C.g, []
    pairs = [ab for n, m in zip(X, Y) for ab in zip(n, m)]
    q = inversions(tuple(w for w in modes(k) if any(w in ab for ab in pairs)), tuple(pairs)) ^ cyc
    signs(C, q)
    c, s = np.cos(x), -1j * np.sin(x)
    for i, (a, b) in enumerate(pairs):
        z = -1j * SIGMA[k][partner(k, i // 3) - 2, i // 3] if k else 1            # phase of the stored v_a
        rotate(C, a, b, np.array([[c, s * np.conj(z)], [s * z, c]]))
    signs(C, q)
    pq.compact(C)
    for w in sorted(wires - set(C.at)): C.new(w)
    C.g = pre + C.g + pq.dagger(pre)
    return C


def one_body(U, t, k):
    """matrix of exp(-i t h) in the mode order"""
    M = np.eye(1) if not k else np.block([[-np.eye(2), 1j * SIGMA[k]], [1j * SIGMA[k], np.eye(2)]])[np.ix_(ORDER, ORDER)] / 2
    h = np.kron(np.array([[0, 1], [0, 0]]), np.kron(M, U)); h = h + h.conj().T
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * t * w)) @ v.conj().T


def run(C, digits, amp, limit=400000, see=None):
    """state as rows of digits (one column per wire); equal rows are found through a random 64-bit linear hash. Also knows the gates of mixed.run, for circuits with too many wires for an index"""
    at, x = C.at, np.asfortranarray(digits.astype(np.int8))
    R = np.random.default_rng(0).integers(1, 2**63, len(at), dtype=np.uint64) | np.uint64(1)
    key = (x.astype(np.uint64) * R).sum(1, dtype=np.uint64)
    w3, mats = pq.W3, {}
    F = {s: np.array([[w3**(s * i * j) for i in range(3)] for j in range(3)]) / 3**0.5 for s in (1, -1)}

    def put(w, new):
        nonlocal key
        key += (new.astype(np.int64) - x[:, w]).astype(np.uint64) * R[w]; x[:, w] = new
    get = lambda w: x[:, at[w]]
    for g in C.g:
        if see: see(get)
        op, a = g[0], at[g[1]]
        v = x[:, a]
        if op == "sum": b = at[g[2]]; put(b, (x[:, b] + g[3] * v) % 3)
        elif op == "add": put(a, (v + g[2]) % 3)
        elif op == "neg": put(a, -v % 3)
        elif op == "z3": amp = amp * (w3**(g[2] * np.arange(3)))[v]
        elif op == "r": amp = np.where(v == 2, -amp, amp)
        elif op in ("x", "cx", "ccx"):
            on, b = np.ones(len(x), bool), at[g[-1]]
            for w in g[1:-1]: on &= x[:, at[w]] == 1
            put(b, np.where(on, 1 - x[:, b], x[:, b]))
        elif op == "e23":
            b = at[g[2]]; y, i, j = x[:, b], g[3], g[4]
            put(b, np.where(v == 1, np.where(y == i, j, np.where(y == j, i, y)), y))
        elif op == "e32": b = at[g[3]]; put(b, np.where(v == g[2], 1 - x[:, b], x[:, b]))
        elif op == "phase": amp = np.where(v == 1, amp * np.exp(1j * g[2]), amp)
        elif op == "rz": amp = amp * np.exp(1j * g[2] * (v - 0.5))
        elif op == "t3": amp = amp * (pq.ZETA**(g[2] * np.array([0, 1, -1])))[v]
        else:
            m = F[g[2]] if op == "f3" else HADAMARD if op == "h" else np.array(g[2])
            keys, amps, rows = [], [], []
            for y in range(len(m)):
                c = m[y][v]; on = np.flatnonzero(c)
                keys.append(key[on] + (y - v[on].astype(np.int64)).astype(np.uint64) * R[a]); amps.append(amp[on] * c[on]); rows.append((on, y))
            u, first, inv = np.unique(np.concatenate(keys), return_index=True, return_inverse=True)
            z = np.concatenate(amps)
            z = np.bincount(inv, z.real, len(u)) + 1j * np.bincount(inv, z.imag, len(u))
            src, lev = np.concatenate([o for o, _ in rows])[first], np.concatenate([np.full(len(o), y) for o, y in rows])[first]
            keep = abs(z) > 1e-13
            x, key, amp = np.asfortranarray(x[src[keep]]), u[keep], z[keep]
            x[:, a] = lev[keep]
            assert len(x) < limit
    if see: see(get)
    return x, amp


def check(name, t=0.43, k=3, particles=3, seed=0, C=None):
    """error of the circuit on a random group element and a random occupation, against determinants of the one-body matrix"""
    C = C or step(name, t, k)
    rng = np.random.default_rng(seed)
    els, lab = pq.elements(name)
    g = rng.integers(1, len(els))
    occ = np.sort(rng.choice(24 if k else 6, particles, replace=False))
    x = np.zeros((1, len(C.at)), np.int8)
    m = [C.at[w] for w in modes(k)]
    for w, d in zip(C.data, lab[g]): x[:, C.at[w]] = d
    x[:, [m[i] for i in occ]] = 1
    y, amp = run(C, x, np.ones(1, complex))
    V = one_body(els[g], t, k)
    n = y[:, m]
    good = (n.max(1) < 2) & (n.sum(1) == particles)
    rest = np.ones(len(C.at), bool); rest[m] = False
    good &= (y[:, rest] == x[0, rest]).all(1)
    if not good.all(): return float(np.linalg.norm(amp[~good])), C, len(y)
    rows = np.nonzero(n)[1].reshape(-1, particles)
    want = np.linalg.det(V[rows[:, :, None], occ[None, None, :]])
    return float(np.hypot(np.linalg.norm(amp - want), abs(1 - np.linalg.norm(want)**2)**0.5 * (abs(1 - np.linalg.norm(want)**2) > 1e-9))), C, len(y)


def path_of(name, k, folder="circuits/pure_qutrit"):
    if not k: return pq.path_of("hopping", name, folder)
    return pq.path_of("wilson", name, folder).with_name(pq.path_of("wilson", name).stem + f"_k{k}.txt")


def text(name, k):
    what = f"psi_x^dag gamma^0 (i gamma^{k} - 1)/2 U(g) psi_y + h.c.)), r = 1; see README" if k else "psi_x^dag U(g) psi_y + h.c.)); see README"
    return pq.text("wilson" if k else "hopping", name, (lambda n, x: step(n, x, k), "t", "exp(-i t (" + what))


@functools.lru_cache(None)
def gates(name, wilson):
    """(T_(3), diagonal, other, R) per link and step without the mass term. Wilson: mean of the three directions; each spin rotation is shared by the two links of a site in one
    direction, so a link has two of the four in the circuit"""
    kinds = ("T3", "diag", "other", "R")
    if not wilson: return tuple(step(name, 0.7, 0).tally()[z] for z in kinds)
    out = np.zeros(4)
    for k in (1, 2, 3):
        a, C = step(name, 0.7, k).tally(), pq.Pure(name)
        for w in modes(): C.new(w)
        spin(C, "x", k)
        b = C.tally()
        out += [a[z] - 2 * b[z] for z in kinds]
    return tuple(out / 3)


def main() -> None:
    for name, k in itertools.product(sys.argv[1:] or pq.NAMES, range(4)):
        path = path_of(name, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text(name, k))
        C = pq.read(path, 0.43)
        errs = [check(name, k=k, particles=p, seed=s, C=C) for p, s in ((1, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (5, 0))]
        print(f"{name:13s} {f'Wilson {k}' if k else 'staggered'}: error {max(e for e, _, _ in errs):.0e} on up to {max(n for *_, n in errs)} final states; {C.tally()}; {len(C.at)} qutrits", flush=True)


if __name__ == "__main__":
    main()
