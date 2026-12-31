"""Wilson hopping term (Wilson parameter r = 1, d = 3) on one link with every wire a qutrit.

    python -m swiftbot.experiments.wilson_qutrit

exp(-i t H), H = psi_x^dag (M/2) (x) U(g) psi_y + h.c., M = gamma^0 (i gamma^k - 1), gamma^0 = diag(1, 1, -1, -1), gamma^k = ((0, sigma_k), (-sigma_k, 0)).
M has rank 2: M = 2 sum_a |u_a><v_a| with u_a = (-e_a, i sigma_k e_a)/sqrt 2, v_a = (e_a, i sigma_k e_a)/sqrt 2, a = 1, 2. So two of the four spinor components hop, after one
rotation of two modes per colour, a and site. All u_a and v_a are orthogonal: at one site the forward link uses the u_a and the backward link the v_a, after the same rotation, so all
links of one direction commute and each site is rotated once before and once after them. (arXiv:2612.19261 counts four components, which is needed for r != 1 only.)

Every mode is a qutrit in 0, 1. Mode order: site x, then site y; on a site the spinor components 0, 2, 1, 3, each with colours 0, 1, 2. All signs between the 24 modes of the link are
part of the circuit; strings through other sites are not. For the group element three modes are packed into (k, c) and acted on by pure_qutrit.group_element.
"""
import functools
import itertools
import sys

import numpy as np

from swiftbot.experiments import pure_qutrit as pq

ORDER = (0, 2, 1, 3)
SIGMA = {1: np.array([[0, 1], [1, 0]]), 2: np.array([[0, -1j], [1j, 0]]), 3: np.diag([1, -1])}


def triple(site, a):
    return [f"n{site}{a}{c}" for c in range(3)]


def modes():
    return [w for site in "xy" for a in ORDER for w in triple(site, a)]


def xor_all(C, out, ws):
    """out = parity of the bits ws, 3 T_(3) for each after the first"""
    last = ws[0]
    for i, w in enumerate(ws[1:]):
        new = out if i == len(ws) - 2 else f"{out}_{i}"
        C.both_bits(last, w, new); C.lin(new, **{last: 1, w: 1}); last = new
    return last


def pair(C, A, B, between, m):
    """the 2x2 matrix m (det 1) on the modes A_c, B_c for each colour c; A stands before B in the mode order, 'between' are the modes in the middle"""
    k0 = C.span(lambda: xor_all(C, "NM", between) if between else None)

    def sign():
        def parity():
            terms = []
            C.both_bits(A[1], A[2], "t0"); C.lin("t0", **{A[1]: 1, A[2]: 1})
            if between: C.both_bits("t0", "NM", "t1"); C.lin("t1", t0=1, NM=1)    # b0 passes a1, a2 and the middle
            C.both_bits("t1" if between else "t0", B[0], "t2"); terms.append("t2")
            if between: C.both_bits(A[2], "NM", "t3"); C.lin("t3", **{A[2]: 1, "NM": 1})   # b1 passes a2 and the middle
            C.both_bits("t3" if between else A[2], B[1], "t4"); terms.append("t4")
            if between: C.both_bits("NM", B[2], "t5"); terms.append("t5")
            xor_all(C, "z", terms)
        k = C.span(parity); pq.kick(C, "z"); pq.mx_undo(C, k)
        C.free = [x for x in C.free if x[0] != "NM" or x[1] <= k0[0]]              # NM is still in use

    sign()
    k = C.span(lambda: [(C.sum(b, a, 2), C.sq(a, b), C.sum(a, b, 2)) for a, b in zip(A, B)])     # a: 1, 2 = particle on A, on B; b: both occupied
    ext = np.eye(3, dtype=complex); ext[1:, 1:] = m
    for a in A: C.u(a, ext)
    C.g.extend(pq.dagger(C.g[k[0]:k[1]][:k[1] - k[0]]))
    sign()
    if between: pq.mx_undo(C, k0)


def partner(k, a):
    return 2 + int(np.flatnonzero(SIGMA[k][:, a])[0])


def spin(C, site, k):
    """after this, mode a holds u_a and mode partner(k, a) holds v_a (times a phase): the same rotation serves the forward and the backward link of the site"""
    for a in (1, 0):                                                              # a = 1 first: for k = 1, 2 its pair lies inside the other one
        b = partner(k, a)
        phi = 1j * SIGMA[k][b - 2, a]
        m = (np.array([[-1, -np.conj(phi)], [phi, -1]]) / 2**0.5).conj().T        # columns before the dagger: u_a, -conj(phi) v_a
        mid = [w for c in ORDER[ORDER.index(a) + 1:ORDER.index(b)] for w in triple(site, c)] if ORDER.index(a) < ORDER.index(b) else \
              [w for c in ORDER[ORDER.index(b) + 1:ORDER.index(a)] for w in triple(site, c)]
        if ORDER.index(a) < ORDER.index(b): pair(C, triple(site, a), triple(site, b), mid, m)
        else: pair(C, triple(site, b), triple(site, a), mid, m[::-1, ::-1])


def cyclic(C, n):
    """sign between the order 0, 1, 2 and the cyclic order of pure_qutrit.group_element for two particles: -1 if only colour 1 is missing"""
    k = C.span(lambda: (C.lin("m1", one=1, **{n[1]: -1}), C.both_bits(n[0], n[2], "o"), C.both_bits("o", "m1", "z")))
    pq.kick(C, "z"); pq.mx_undo(C, k)


def colour(C, name, a):
    n, x = triple("y", a), f"y{a}"
    cyclic(C, n)
    C.new("k" + x); C.new("c" + x)
    k = C.span(lambda: pq.occupations(C, x))
    C.g[k[0]:] = pq.dagger(C.g[k[0]:]); C.free = [z for z in C.free if z[1] <= k[0]]
    pq.clear(C, *({w for g in C.g[k[0]:] for w in pq.wires(g)} - {"k" + x, "c" + x}))
    pq.group_element(C, name, "k" + x, "c" + x)
    pq.occupations(C, x); pq.clear(C, "k" + x, "c" + x)
    cyclic(C, n)


def step(name, x, k=3):
    C = pq.Pure(name)
    for w in modes() + ["chi"]: C.new(w)
    C.keep = list(C.at)
    spin(C, "x", k); spin(C, "y", k)
    for a in (0, 1): colour(C, name, partner(k, a))
    pq.compact(C); wires = set(C.at)
    pre, C.g = C.g, []
    order = modes()
    c, s = np.cos(x), -1j * np.sin(x)
    for a in (0, 1):
        A, B = triple("x", a), triple("y", partner(k, a))
        z = -1j * SIGMA[k][partner(k, a) - 2, a]                                  # phase of the stored v_a
        pair(C, A, B, order[order.index(A[2]) + 1:order.index(B[0])], np.array([[c, s * np.conj(z)], [s * z, c]]))
    pq.compact(C)
    for w in sorted(wires - set(C.at)): C.new(w)
    C.g = pre + C.g + pq.dagger(pre)
    return C


def one_body(U, t, k):
    """24 x 24 matrix of exp(-i t h) in the mode order"""
    M = np.block([[-np.eye(2), 1j * SIGMA[k]], [1j * SIGMA[k], np.eye(2)]])[np.ix_(ORDER, ORDER)] / 2
    h = np.kron(np.array([[0, 1], [0, 0]]), np.kron(M, U)); h = h + h.conj().T
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * t * w)) @ v.conj().T


def run(C, digits, amp, limit=400000):
    """state as rows of digits (one column per wire); equal rows are found through a random 64-bit linear hash"""
    at, x = C.at, np.asfortranarray(digits.astype(np.int8))
    R = np.random.default_rng(0).integers(1, 2**63, len(at), dtype=np.uint64) | np.uint64(1)
    key = (x.astype(np.uint64) * R).sum(1, dtype=np.uint64)
    w3, mats = pq.W3, {}
    F = {s: np.array([[w3**(s * i * j) for i in range(3)] for j in range(3)]) / 3**0.5 for s in (1, -1)}

    def put(w, new):
        nonlocal key
        key += (new.astype(np.int64) - x[:, w]).astype(np.uint64) * R[w]; x[:, w] = new
    for g in C.g:
        op, a = g[0], at[g[1]]
        v = x[:, a]
        if op == "sum": b = at[g[2]]; put(b, (x[:, b] + g[3] * v) % 3)
        elif op == "add": put(a, (v + g[2]) % 3)
        elif op == "neg": put(a, -v % 3)
        elif op == "z3": amp = amp * (w3**(g[2] * np.arange(3)))[v]
        elif op == "t3": amp = amp * (pq.ZETA**(g[2] * np.array([0, 1, -1])))[v]
        else:
            m = F[g[2]] if op == "f3" else np.array(g[2])
            keys, amps, rows = [], [], []
            for y in range(3):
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
    return x, amp


def check(name, t=0.43, k=3, particles=3, seed=0, C=None):
    """error of the circuit on a random group element and a random occupation, against determinants of the one-body matrix"""
    C = C or step(name, t, k)
    rng = np.random.default_rng(seed)
    els, lab = pq.elements(name)
    g = rng.integers(1, len(els))
    occ = np.sort(rng.choice(24, particles, replace=False))
    x = np.zeros((2, len(C.at)), np.int8)
    m = [C.at[w] for w in modes()]
    for w, d in zip(C.data, lab[g]): x[:, C.at[w]] = d
    x[:, [m[i] for i in occ]] = 1
    x[:, C.at["chi"]] = (1, 2)
    y, amp = run(C, x, np.array([1, -1]) / 2**0.5 + 0j)
    V = one_body(els[g], t, k)
    n = y[:, m]
    good = (n.max(1) < 2) & (n.sum(1) == particles)
    rest = np.ones(len(C.at), bool); rest[m] = False; rest[C.at["chi"]] = False
    good &= (y[:, rest] == x[0, rest]).all(1) & (y[:, C.at["chi"]] > 0)
    if not good.all(): return float(np.linalg.norm(amp[~good])), C, len(y)
    rows = np.nonzero(n)[1].reshape(-1, particles)
    want = np.linalg.det(V[rows[:, :, None], occ[None, None, :]]) * np.where(y[:, C.at["chi"]] == 1, 1, -1) / 2**0.5
    return float(np.hypot(np.linalg.norm(amp - want), abs(1 - np.linalg.norm(want)**2)**0.5 * (abs(1 - np.linalg.norm(want)**2) > 1e-9))), C, len(y)


def path_of(name, k, folder="circuits/pure_qutrit"):
    return pq.path_of("wilson", name, folder).with_name(pq.path_of("wilson", name).stem + f"_k{k}.txt")


def text(name, k):
    what = f"exp(-i t (psi_x^dag gamma^0 (i gamma^{k} - 1)/2 U(g) psi_y + h.c.)), r = 1; see README"
    return pq.text("wilson", name, (lambda n, x: step(n, x, k), "t", what))


@functools.lru_cache(None)
def gates(name):
    """(T_(3), diagonal, other) per link and step without the mass term, mean of the three directions; each spin rotation is shared by the two links of a site in one direction"""
    out = np.zeros(3)
    for k in (1, 2, 3):
        a, C = step(name, 0.7, k).tally(), pq.Pure(name)
        for w in modes() + ["chi"]: C.new(w)
        spin(C, "x", k)
        b = C.tally()
        out += [a[z] - 2 * b[z] for z in ("T3", "diag", "other")]                 # the circuit has four spin rotations, a link needs two
    return tuple(out / 3)


def main() -> None:
    for name, k in itertools.product(sys.argv[1:] or pq.NAMES, (1, 2, 3)):
        path = path_of(name, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text(name, k))
        C = pq.read(path, 0.43)
        errs = [check(name, k=k, particles=p, seed=s, C=C) for p, s in ((1, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2))]
        print(f"{name:13s} direction {k}: error {max(e for e, _, _ in errs):.0e} on up to {max(n for *_, n in errs)} final states; {C.tally()}; {len(C.at)} qutrits", flush=True)


if __name__ == "__main__":
    main()
