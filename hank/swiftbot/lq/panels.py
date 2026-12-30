"""Extension panels as explicit matrices, reproducible from fixed seeds.

P(theta) places the phase on basis state 0, as the QCO kernel's
`fixed_gate_angle` does. The choice matters only for base groups that do not
permute the basis states (s60, s120x42).
"""
from __future__ import annotations

import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from swiftbot.tools.generators import _keys, _su, generators, projective_closure

Panel = list[tuple[str, np.ndarray]]
PI = np.pi


def phase_gate(d: int, theta: float) -> np.ndarray:
    return _su(np.diag([np.exp(1j * theta)] + [1.0] * (d - 1)))


def haar(d: int, n: int, seed: int) -> list[np.ndarray]:
    """Haar SU(d) sequence; d=3, seed=42 is the existing 100-matrix panel."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        A = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        Q, R = np.linalg.qr(A)
        out.append(_su(Q @ np.diag(np.diag(R) / np.abs(np.diag(R)))))
    return out


def strange_gate() -> np.ndarray:
    """U_S: columns |S> = (|1>-|2>)/sqrt2, |0>, (|1>+|2>)/sqrt2. Recovered by
    matching the stored t=5 norms on all four d=3 groups to 1e-14."""
    s = 2 ** -0.5
    return _su(np.array([[0, 1, 0], [s, 0, s], [-s, 0, s]], complex))


def _angles(d: int, **named: float) -> Panel:
    return [(f"P({k})", phase_gate(d, v)) for k, v in named.items()]


def d2_structured() -> Panel:
    r2 = np.sqrt(2)
    T24 = np.array([[-1 - r2, 2 - r2 + 1j], [2 - r2 - 1j, 1 + r2]])
    T12 = np.array([[3, 1 - 1j], [1 + 1j, -3]])
    return _angles(2, **{"pi/4": PI / 4, "pi/8": PI / 8, "2pi/9": 2 * PI / 9, "pi/9": PI / 9,
                         "pi/18": PI / 18, "2pi/5": 2 * PI / 5, "pi/5": PI / 5}) + [
        ("T24", _su(T24)), ("T12", _su(T12))]


def d2_random() -> Panel:
    return [(f"haar{k:05d}", M) for k, M in enumerate(haar(2, 10000, 42))]


def d2_order8() -> Panel:
    """U^dag P(pi/4) U and U^dag P(3pi/4) U in turn, U Haar: the order-8 ensemble
    of arXiv:2505.00683 for the Clifford group."""
    return [(f"r8_{k:05d}", _su(U.conj().T @ phase_gate(2, (1 + 2 * (k % 2)) * PI / 4) @ U))
            for k, U in enumerate(haar(2, 10000, 43))]


def d2_pi() -> Panel:
    """Random pi rotations, their ensemble for the 12-element group."""
    return [(f"pi_{k:05d}", _su(U.conj().T @ phase_gate(2, PI) @ U))
            for k, U in enumerate(haar(2, 10000, 44))]


def d3_main() -> Panel:
    from swiftbot.stages.s3_efficiency import materialize_howard_vala as hv
    out = [(f"HV({z},{g},{e})", hv(3, z=z, gamma=g, eps=e))
           for z, g, e in product(range(3), (1, 2), range(3))]
    out += _angles(3, **{"2pi/9": 2 * PI / 9, "pi/9": PI / 9, "2pi/5": 2 * PI / 5,
                         "pi/4": PI / 4, "pi/18": PI / 18})
    out += [("U_S", strange_gate())]
    out += [(f"haar{k:03d}", M) for k, M in enumerate(haar(3, 100, 42))]
    rng = np.random.default_rng(42)
    for k in range(50):
        a, b = rng.uniform(0, 2 * PI), rng.uniform(0, 2 * PI)
        out.append((f"diag{k:03d}", _su(np.diag(np.exp(1j * np.array([a, b, -a - b]))))))
    return out


def d4_main() -> Panel:
    I = np.eye(2)
    T = np.diag([1, np.exp(1j * PI / 4)])
    a, b = (1 + 1j) / 2, (1 - 1j) / 2
    sqrt_swap = np.array([[1, 0, 0, 0], [0, a, b, 0], [0, b, a, 0], [0, 0, 0, 1]])
    out = _angles(4, **{"pi/16": PI / 16, "pi/8": PI / 8, "pi/4": PI / 4, "2pi/5": 2 * PI / 5})
    out += [("CS", _su(np.diag([1, 1, 1, 1j]))), ("Tx1", _su(np.kron(T, I))),
            ("TxT", _su(np.kron(T, T))), ("sqrtSWAP", _su(sqrt_swap))]
    return out + [(f"haar{k:03d}", M) for k, M in enumerate(haar(4, 100, 42))]


@lru_cache(maxsize=None)
def _clifford_D_set() -> np.ndarray:
    """Signed 9th-root diagonals modulo phase, without those already in the
    qutrit Clifford group (Evra-Parzanchevski Clifford+D)."""
    z = np.exp(2j * PI * np.arange(18) / 18)
    D = np.array([np.diag([1, x, y]) for x in z for y in z])
    C = set(_keys(projective_closure(generators("S648"))))
    return np.array([_su(M) for M, k in zip(D, _keys(D)) if k not in C])


def d3_set() -> Panel:
    return [("CliffordD", _clifford_D_set())]


@lru_cache(maxsize=None)
def s1080_alignments() -> tuple[np.ndarray, ...]:
    """Unitaries V such that V^dag C V contains the qutrit X and Z, for the stored
    Sigma(360x3) group C, one per distinct subgroup V^dag C V (there are six).

    The stored basis contains X but not Z, so a gate written in the usual
    Weyl-Heisenberg basis (Howard-Vala, U_S) must be carried over with these."""
    om = np.exp(2j * PI / 3)
    G = projective_closure(generators("S1080"))
    scalar = lambda M: abs(abs(np.trace(M)) - 3) < 1e-9
    unit = lambda M: M / (M @ M @ M)[0, 0] ** (1 / 3)
    o3 = [unit(g) for g in G if not scalar(g) and scalar(g @ g @ g)]
    g, h = next((g, h) for g in o3 for h in o3
                if abs((g @ h @ g.conj().T @ h.conj().T)[0, 0] - om) < 1e-9)
    ev, W = np.linalg.eig(g)
    W = W[:, [int(np.argmin(abs(ev / ev[0] - om**k))) for k in range(3)]]
    W /= np.linalg.norm(W, axis=0)
    H, D = W.conj().T @ h @ W, np.eye(3, dtype=complex)
    for i in (0, 1):
        D[i + 1, i + 1] = D[i, i] * H[i + 1, i]
    W = W @ D
    # the Clifford group permutes the aligned copies
    A, out, seen = np.array([W.conj().T @ x @ W for x in G]), [], set()
    for c in projective_closure(generators("S648")):
        k = frozenset(_keys(np.array([_su(c @ a @ c.conj().T) for a in A])))
        if k not in seen:
            seen.add(k)
            out.append(W @ c.conj().T)
    return tuple(out)


def s1080_aligned() -> Panel:
    """The named d=3 gates for Sigma(360x3) in a basis where it contains X and Z,
    as conjugated gates on the stored group. "@k" labels the six copies; the 50
    random diagonal gates are done on copy 0 only."""
    return [(f"{n}@{k}", _su(V @ M @ V.conj().T))
            for k, V in enumerate(s1080_alignments()) for n, M in d3_main()
            if not n.startswith("haar") and (k == 0 or not n.startswith("diag"))]


PANELS = {"d2_structured": d2_structured, "d2_random": d2_random, "d2_order8": d2_order8, "d2_pi": d2_pi, "d3_main": d3_main,
          "d3_set": d3_set, "s1080_aligned": s1080_aligned, "d4_main": d4_main}


@lru_cache(maxsize=None)
def get_panel(name: str) -> tuple[tuple[str, np.ndarray], ...]:
    """`name` is a panel, optionally cut: "d2_random:0:500" is a slice and
    "d2_random:@best" takes the index list in lq/picks/best.json."""
    base, *cut = name.split(":")
    items = PANELS[base]()
    if cut and cut[0].startswith("@"):
        idx = json.loads((Path(__file__).parent / "picks" / f"{cut[0][1:]}.json").read_text())
        items = [items[i] for i in idx]
    elif cut:
        items = items[int(cut[0]):int(cut[1])]
    return tuple(items)
