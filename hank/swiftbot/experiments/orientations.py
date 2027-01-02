"""Orientations of the subgroups 2^4:H of the two-qubit Clifford group, and what they mean for CS, sqrt(SWAP), T(x)1 and T(x)T.

    python -m swiftbot.experiments.orientations [GROUP ...]

GROUP is a key of tools/generators.py, p16x5 ... p16x360 (default: all eight). A group C = 2^4:H holds the 16 Paulis, and H is its image in Sp(4,2) = S6, the two-qubit Clifford group modulo the Paulis.
Its orientations are the groups c C c^dag with c Clifford. One Clifford gate c for each of the 720 elements s of Sp(4,2) gives all of them, because c C c^dag is the group with the image s H s^-1.
For each orientation and each gate D (a name of the panel d4_main):
    corrections   D P D^dag is in the group for all 15 Paulis P, so gate injection with Pauli by-products stays inside the group ("contained" in paper/notes_fault_tolerance.md)
    commutant     dimension of the commutant of the adjoint representation of the group and D on su(4). Above 1 there is an invariant subspace and the set is not universal
    infinite      the group and D generate more than 25920 elements modulo phases. A finite group that contains C is primitive, and the largest finite primitive group in four dimensions,
                  Sp(4,3), has 25920 elements modulo phases (Blichfeldt's list), so more elements mean an infinite group
    universal     commutant 1 and infinite: the Lie algebra of the closure is an invariant subspace of su(4), so it is 0 or everything (Sawicki, Karnas, arXiv:1610.00547)
The group c C c^dag with the gate D is, in another basis, the group C with the gate c^dag D c. That pair is what is computed. Nothing is sampled.
"""
import functools
import sys
from collections import Counter

import numpy as np

from swiftbot.lq.panels import d4_main
from swiftbot.tools import generators as G
from swiftbot.tools.sawicki import commutant_dimension_of_generators

GROUPS = ("p16x5", "p16x10", "p16x20", "p16x60a", "p16x60b", "p16x120a", "p16x120b", "p16x360")
GATES = ("CS", "sqrtSWAP", "Tx1", "TxT")
LARGEST = 25920                                                                   # Sp(4,3) modulo phases


def paulis():
    """the 15 two-qubit Paulis other than 1"""
    one = [np.eye(2), *G._PAULI, G._PAULI[0] @ G._PAULI[1]]
    return [np.kron(a, b) for a in one for b in one][1:]


@functools.lru_cache(None)
def cliffords():
    """{permutation of the 15 Paulis: Clifford gate}, one gate for each element of Sp(4,2)"""
    e = np.eye(4, dtype=complex)
    seen, todo = {G._symplectic(e): e}, [e]
    for U in todo:                                                                # todo grows: shortest words first
        for g in G._two_qubit_clifford():
            k = G._symplectic(U @ g)
            if k not in seen: seen[k] = U @ g; todo.append(U @ g)
    assert len(seen) == 720
    return seen


@functools.lru_cache(None)
def orientations(name):
    """one Clifford gate c for each distinct group c C c^dag"""
    C = G.projective_closure(G.generators(name))
    H = np.array(sorted({G._symplectic(c) for c in C}))
    assert len(C) == 16 * len(H)                                                  # all Paulis are inside, so the image H fixes the group
    out = {}
    for s, c in cliffords().items():
        A = np.array(s)[H[:, np.argsort(s)]]                                      # s h s^-1 for all h
        out.setdefault(A[np.lexsort(A.T)].tobytes(), c)
    return tuple(out.values())


def seen_from(name, gate):
    """c^dag D c for each orientation"""
    D = dict(d4_main())[gate]
    return [c.conj().T @ D @ c for c in orientations(name)]


def corrections(name, gate):
    """for each orientation: is D P D^dag in the group for all Paulis P? (c^dag P c runs over the Paulis too)"""
    inside, P = set(G._keys(G.projective_closure(G.generators(name)))), paulis()
    return [set(G._keys(np.array([D @ p @ D.conj().T for p in P]))) <= inside for D in seen_from(name, gate)]


def commutant(name, gate):
    return [commutant_dimension_of_generators([*G.generators(name), D]) for D in seen_from(name, gate)]


def infinite(name, gate):
    out = []
    for D in seen_from(name, gate):
        try: G.projective_closure([*G.generators(name), D], cap=LARGEST); out.append(False)
        except ValueError: out.append(True)
    return out


def universal(name, gate):
    return [k == 1 and big for k, big in zip(commutant(name, gate), infinite(name, gate))]


def main() -> None:
    for name in sys.argv[1:] or GROUPS:
        has = {gate: corrections(name, gate) for gate in GATES}
        print(f"{name} = {G.CATALOGUE[name].label}: {G.CATALOGUE[name].order} elements modulo phases, {len(orientations(name))} orientations", flush=True)
        for gate in GATES:
            kinds = Counter(zip(has[gate], commutant(name, gate), infinite(name, gate)))
            print(f"   {gate:8s} corrections inside on {sum(has[gate])}, universal on {sum(v for k, v in kinds.items() if k[1:] == (1, True))};  (corrections, commutant, infinite): orientations  "
                  + ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items())), flush=True)
        both = Counter(zip(*(map(int, has[gate]) for gate in GATES)))
        print(f"   corrections inside for {', '.join(GATES)}: orientations  " + ", ".join(f"{k}: {v}" for k, v in sorted(both.items())), flush=True)


if __name__ == "__main__":
    main()
