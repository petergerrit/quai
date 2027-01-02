"""Largest sets of mutually trace-orthogonal elements of a finite group: how much of a unitary error basis does the group hold?

    python -m swiftbot.experiments.ueb [SECONDS [GROUP ...]]

Teleportation in dimension d uses d^2 unitaries with tr(a^dag b) = 0 for every pair, a unitary error basis. The Paulis are one. Here such sets are looked for among the elements modulo phases of a group
of tools/generators.py. With a set, the products g^-1 a with one of its members g form a set too, so the set may contain 1 and its other members are traceless: the answer is 1 + the largest clique
of the graph on the traceless elements that has an edge where tr(a^dag b) = 0.
The search is branch and bound over bit sets. It stops at d^2 members, the most there can be. Otherwise it is exhaustive, unless SECONDS (default 40) run out: then the size is a lower bound and the
output says so.
"""
import sys
import time

import numpy as np

from swiftbot.tools.generators import CATALOGUE, generators, projective_closure

GROUPS = ("s60", "s60x4", "s120x41", "s120x42", "s168x4", "s360x4", "s720x4", "s7f", "sp43", "S60", "S168", "S1080")      # d = 4, then d = 3; the other groups hold the Paulis


def graph(name):
    """(traceless elements, [their neighbours as bit sets])"""
    E = projective_closure(generators(name))
    d = E.shape[1]
    T = E[np.abs(np.trace(E, axis1=1, axis2=2)) < 1e-8]
    F, adj = T.reshape(-1, d * d), []
    for i in range(0, len(F), 500):
        for row in np.abs(F[i:i + 500].conj() @ F.T) < 1e-8:                      # tr(a^dag b) = 0
            adj.append(int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little"))
    return T, adj


def clique(adj, target, seconds=None):
    """(a largest clique, False if the time ran out); stops at the target"""
    best, end, late = [], seconds and time.time() + seconds, []

    def grow(cand, chosen):
        if len(chosen) > len(best): best[:] = chosen
        while cand and len(chosen) + cand.bit_count() > len(best) and len(best) < target and not late:
            if end and time.time() > end: late.append(1); return
            v = (cand & -cand).bit_length() - 1                                   # lowest candidate; the later ones that are its neighbours may follow it
            cand &= ~(1 << v)
            grow(cand & adj[v], chosen + [v])

    grow((1 << len(adj)) - 1, [])
    return best, not late


def largest(name, seconds=None):
    """(a largest set, 1 first; True if no larger one exists; number of traceless elements)"""
    T, adj = graph(name)
    d = T.shape[1]
    members, done = clique(adj, d * d - 1, seconds)
    return np.concatenate([np.eye(d)[None], T[members]]), done, len(T)


def main() -> None:
    seconds, names = float(sys.argv[1]) if sys.argv[1:] else 40.0, sys.argv[2:] or GROUPS
    for name in names:
        t0 = time.time()
        S, done, traceless = largest(name, seconds)
        d = S.shape[1]
        err = np.abs(np.einsum("aij,bij->ab", S.conj(), S) - d * np.eye(len(S))).max()
        print(f"{name} = {CATALOGUE[name].label}: {CATALOGUE[name].order} elements modulo phases, {traceless} traceless; {len(S)} mutually trace-orthogonal elements "
              f"(tr(a^dag b) = {d} delta_ab to {err:.0e}), {'all of a basis' if len(S) == d * d else 'no larger set exists (exhaustive)' if done else 'time ran out: lower bound only'} "
              f"[{time.time() - t0:.1f} s]", flush=True)


if __name__ == "__main__":
    main()
