"""Staggered hopping term without diagonalising the link: exp(-i theta (psi1^dag U(g) psi2 + h.c.)) = W hop W^dag.

    python -m swiftbot.experiments.hopping

W applies the link's group element to the colour modes of one site, controlled on the link register: W = sum_g |g><g| (x) R(g) with
R(g)^dag psi2 R(g) = U(g) psi2. The register stores g as an ordered product of generators, so W is one short controlled gate per
digit and no angle has to be computed from g. In between, the hop is colour-diagonal and independent of g: 2N Pauli rotations.

Every gate below is a Fock-space gate that fires according to the register digits: ("fswap", a, b), ("givens", a, b, angle) and
("phase", {mode: angle}). Costs are attached to the controlled versions; see COST. Toffolis are 7 T, flags are computed and uncomputed.
"""
import itertools

import numpy as np

W3, PI = np.exp(2j * np.pi / 3), np.pi
SHAPE = {"Q8": "abc", "BT": "abcd", "BO": "abcde", "Delta(27)": "pqr", "Delta(54)": "pqrs", "Sigma(36x3)": "pqrst", "Sigma(72x3)": "pqrstu",
         "Sigma(216x3)": "pqrstuy"}
LEVELS = dict(a=2, b=2, c=2, d=3, e=2, p=3, q=3, r=3, s=2, t=2, u=2, y=3)


def matrices():
    """Generators of the register layouts. y is D0 = exp(4 pi i/9) diag(1, w^2, w^2) = C^-1 D and u = D0 V D0^-1, not D and D V D^-1 as in arXiv:2611.08161:
    then V and u generate Q8, and V, u, y a group of order 72 that contains the centre (y^3 = w^2) and acts on the digits q, r as SL(2,3), without extra
    phases on w^(2qr) C^q E^r. The elements covered are the same."""
    h = (1 + 1j) / 2
    V = -1j / 3**0.5 * np.array([[1, 1, 1], [1, W3, W3**2], [1, W3**2, W3]])
    D = np.exp(4j * PI / 9) * np.diag([1, W3**2, W3**2])
    return {"a": -np.eye(2), "b": np.array([[0, 1], [-1, 0]]), "c": np.diag([1j, -1j]), "d": np.array([[-h, -h], [h.conjugate(), -h.conjugate()]]),
            "e": np.array([[1, -1j], [-1j, 1]]) / 2**0.5, "p": W3 * np.eye(3), "q": np.diag([1, W3, W3**2]),
            "r": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]), "s": V @ V, "t": V, "u": D @ V @ D.conj().T, "y": D}


def eigenbasis(M):
    """Unitary Y = (product of the returned one-body gates) with Y^dag M Y diagonal: a phase, then real Givens rotations."""
    if M.shape[0] == 3:                                                           # V: Givens by 45 degrees on 1, 2 and by phi on 0, 1
        w, v = np.linalg.eig(M)
        k = int(np.argmin(abs(v[0])))                                             # antisymmetric eigenvector
        rest = [i for i in range(3) if i != k]
        x = v[:, rest[0]] / (v[0, rest[0]] / abs(v[0, rest[0]]))
        return [("givens", 1, 2, PI / 4), ("givens", 0, 1, np.arctan2(2**0.5 * x[1].real, x[0].real))]
    w, v = np.linalg.eig(M)
    x = v[:, 0] / (v[0, 0] / abs(v[0, 0]))
    return [("phase", {1: np.angle(x[1])}), ("givens", 0, 1, np.arctan2(abs(x[1]), x[0].real))]


def one_body(gate, n):
    m = np.eye(n, dtype=complex)
    if gate[0] == "phase":
        for k, v in gate[1].items():
            m[k, k] = np.exp(1j * v)
    elif gate[0] == "fswap":
        m[[gate[1], gate[2]]] = m[[gate[2], gate[1]]]
    else:
        _, a, b, x = gate
        m[a, a] = m[b, b] = np.cos(x)
        m[b, a], m[a, b] = np.sin(x), -np.sin(x)
    return m


def inverse(gates):
    f = {"phase": lambda g: ("phase", {k: -v for k, v in g[1].items()}), "fswap": lambda g: g, "givens": lambda g: (*g[:3], -g[3])}
    return [f[g[0]](g) for g in reversed(gates)]


def digit_gates(name, g):
    """One-body gates, leftmost factor first, whose product is U(g) for register digits g (dict)."""
    M, out = matrices(), []

    def diagonalised(key, conj=()):
        Y = list(conj) + eigenbasis(M["t"] if key in "tu" else M[key])
        y = np.linalg.multi_dot([np.eye(len(M[key]))] + [one_body(x, len(M[key])) for x in Y] + [np.eye(len(M[key]))])
        lam = np.angle(np.diag(y.conj().T @ M[key] @ y))
        k = g[key] + (2 * g["s"] if key == "t" else 0)
        return Y + [("phase", {i: k * v for i, v in enumerate(lam) if abs(v) > 1e-9})] + inverse(Y)
    for x in SHAPE[name]:
        if x in "acpqy":
            out += [("phase", dict(enumerate(g[x] * np.angle(np.diag(M[x])))))]
        elif x == "b" and g[x]:
            out += [("phase", {1: PI}), ("fswap", 0, 1)]
        elif x == "r" and g[x]:
            out += [("fswap", 1, 2), ("fswap", 0, 1)] if g[x] == 1 else [("fswap", 0, 1), ("fswap", 1, 2)]
        elif x == "s" and "t" not in SHAPE[name] and g[x]:
            out += [("phase", {0: PI, 1: PI, 2: PI}), ("fswap", 1, 2)]
        elif x in "det":
            out += diagonalised(x)
        elif x == "u":
            out += diagonalised(x, [("phase", {0: 2 * PI / 3})])
    return out


# per digit: (T gates outside Toffolis, Toffolis, rotations) of the controlled gate
COST = {
    "a": (0, 0, 0),      # (-1)^(a n): CZ
    "b": (0, 2, 0),      # controlled fermionic swap = controlled SWAP and CCZ; the sign is a CZ
    "c": (6, 0, 0),      # controlled S and S^dag on the two modes
    "d": (2, 2, 6),      # basis: T and a Givens rotation (2), twice; omega^(d (n0 - n1)): one flag, two rotations
    "e": (6, 4, 0),      # basis: Givens by 45 degrees (2 T), twice; T^e, T^-e on the modes: two flags, one T each
    "p": (0, 4, 2),      # omega^(p N): N mod 3 (one AND), one flag, two rotations
    "q": (0, 2, 2),      # omega^(q (n1 - n2)): one flag, two rotations
    "r": (0, 6, 0),      # three controlled fermionic swaps
    "s": (0, 2, 0),      # one controlled fermionic swap and CZs (Delta(54)); part of t for the larger groups
    "t": (10, 0, 4),     # V^(2s+t): basis 2 T and 2 rotations, twice; two controlled S (3 T each); CZs for s
    "u": (10, 0, 6),     # the same conjugated by omega on one mode
    "y": (0, 12, 6),     # exp(-2 pi i y N/9): N has two bits (1 AND), y two: four products (4 ANDs), 4 rotations; omega^(y n0): 1 AND, 2 rotations
}


def cost(name):
    """(A, B) of T per link for one staggered hopping step: W, 2N rotations, W^dag."""
    keys = [x for x in SHAPE[name] if not (x == "s" and "t" in SHAPE[name])]
    t, tof, rot = (sum(COST[x][i] for x in keys) for i in range(3))
    rot = 2 * rot + 2 * (2 if "a" in keys else 3)
    return 2 * t + 14 * tof + 9.2 * rot, 1.15 * rot


def fock(n):
    """Annihilation operators of n modes (Jordan-Wigner)."""
    Z, A, I = np.diag([1.0, -1]), np.array([[0, 1.0], [0, 0]]), np.eye(2)
    out = []
    for k in range(n):
        m = np.eye(1)
        for j in range(n):
            m = np.kron(m, Z if j < k else A if j == k else I)
        out.append(m)
    return out


def fock_gate(gate, a, shift):
    """Second-quantised gate on modes shift + ..."""
    dim = len(a[0])
    if gate[0] == "phase":
        return np.diag(np.exp(1j * sum(v * np.diag(a[shift + k].T @ a[shift + k]) for k, v in gate[1].items()) + np.zeros(dim)))
    x, y = a[shift + gate[1]], a[shift + gate[2]]
    if gate[0] == "fswap":                                                        # 1 - n_x - n_y + x^dag y + y^dag x
        return np.eye(dim) - x.T @ x - y.T @ y + x.T @ y + y.T @ x
    K = y.T @ x - x.T @ y                                                         # (K)^3 = -K
    return np.eye(dim) + np.sin(gate[3]) * K + (1 - np.cos(gate[3])) * K @ K


def check(name, theta=0.37):
    """Largest deviation over all g of W hop W^dag from exp(-i theta (psi1^dag U psi2 + h.c.)), W^dag first, hop built from its 2N Pauli rotations."""
    M = matrices()
    keys = SHAPE[name]
    n = len(M[keys[0]])
    a = fock(2 * n)
    hop = np.eye(4**n, dtype=complex)
    for c in range(n):
        s, d = a[c], a[n + c]
        k1, k2 = s.T @ d + d.T @ s, None
        P = (s + s.T) @ (d - d.T)                                                 # the two commuting Pauli strings whose half-sum is k1
        Q = (s.T - s) @ (d + d.T)
        assert abs((P + Q) / 2 - k1).max() < 1e-12 and abs(P @ P - np.eye(4**n)).max() < 1e-12 and abs(P @ Q - Q @ P).max() < 1e-12
        for R in (P, Q):
            hop = hop @ (np.cos(theta / 2) * np.eye(4**n) - 1j * np.sin(theta / 2) * R)
    err, seen = 0.0, 0
    for digits in itertools.product(*(range(LEVELS[k]) for k in keys)):
        g = dict(zip(keys, digits))
        U = np.eye(n, dtype=complex)
        for k in keys:
            U = U @ np.linalg.matrix_power(M[k], 1 if k == "s" and g[k] else g[k])
        R, m = np.eye(4**n, dtype=complex), np.eye(n, dtype=complex)
        for x in digit_gates(name, g):
            m = m @ one_body(x, n)
        assert abs(m - U).max() < 1e-12, (name, g)
        for x in digit_gates(name, g):
            R = R @ fock_gate(x, a, n)
        H = sum(U[i, j] * a[i].T @ a[n + j] for i in range(n) for j in range(n))
        H = H + H.conj().T
        w, v = np.linalg.eigh(H)
        err = max(err, abs(R.conj().T @ hop @ R - (v * np.exp(-1j * theta * w)) @ v.conj().T).max())
        seen += 1
    return err, seen


def check_controlled():
    """The controlled phases of COST on every value of the digit and the occupation numbers, with the flags and rotations counted there."""
    w = lambda k: np.exp(2j * PI * k / 3)
    signed = lambda flag, sign: np.exp(1j * PI / 3 * ((-1) ** sign - (-1) ** (sign ^ flag)))   # two rotations: omega^(flag (-1)^sign)
    for x, n in itertools.product(range(3), itertools.product((0, 1), repeat=3)):
        h, l = x >> 1, x & 1
        nz, N, (n0, n1, n2) = h ^ l, sum(n), n
        i, j = n0 ^ n1, n0 ^ n2
        assert np.isclose(signed(nz & (n1 ^ n2), h ^ n2), w(x * (n1 + 2 * n2)))                                       # q
        assert np.isclose(signed(nz & (n0 ^ n1), h ^ n1), w(x * (n0 - n1)))                                           # d
        ij = i & j                                                                # one AND gives N mod 3 = 0 and the majority bit
        maj = n0 ^ ij
        assert np.isclose(signed(nz & (i ^ j ^ ij), h ^ maj), w(x * N))                                               # p
        par = n0 ^ n1 ^ n2
        bits = (l & par) + 2 * (h & par) + 2 * (l & maj) + 4 * (h & maj)
        assert np.isclose(np.exp(-2j * PI / 9 * bits) * signed(nz & n0, h), np.exp(4j * PI / 9 * x * N) * w(2 * x * (n1 + n2)))   # y
        for e in (0, 1):
            assert np.isclose(np.exp(1j * PI / 4 * ((e & n0) - (e & n1))), np.exp(1j * PI / 4 * e * (n0 - n1)))       # e
    I, X, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    swap = np.eye(4)[[0, 2, 1, 3]]
    a = fock(2)
    assert abs(fock_gate(("fswap", 0, 1), a, 0) - swap @ np.diag([1, 1, 1, -1])).max() < 1e-12                        # SWAP and CZ
    K = a[1].T @ a[0] - a[0].T @ a[1]                                             # Givens = two commuting Pauli rotations
    P, Q = np.kron(X @ Z, X), np.kron(X, X @ Z)
    assert min(abs(K - s * (P + t * Q) / 2).max() for s in (1, -1) for t in (1, -1)) < 1e-12 and abs(P @ Q - Q @ P).max() < 1e-12


def main() -> None:
    from swiftbot.experiments.lgt_cost import G
    check_controlled()
    for name in SHAPE:
        err, n = check(name)
        a, b = cost(name)
        a0, b0 = G[name][6]
        print(f"{name:13s} {n} elements, error {err:.0e} | {a:.1f} + {b:.2f} log2(1/eps), {b / 1.15:.0f} rotations | published {a0} + {b0} log2(1/eps), "
              f"{b0 / 1.15:.0f} rotations | at log2(1/eps) = 53: {(a0 + 53 * b0) / (a + 53 * b):.1f}x cheaper", flush=True)


if __name__ == "__main__":
    main()
