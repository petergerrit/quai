"""The hopping step of hopping.py as one circuit of X, CNOT, H, S, T, Toffoli and R_Z, simulated with register, both sites and ancillas together.

    python -m swiftbot.experiments.hopping_circuit

Input: a random state over all group elements and all fermion occupations, ancillas 0. Output is compared with exp(-i theta H_hop) applied
exactly for each group element. T gates, Toffolis and rotations are counted from the emitted gates and compared with hopping.cost.
"""
import itertools

import numpy as np

from swiftbot.experiments import hopping as hp

PI = np.pi


class Circuit:
    def __init__(self, wires):
        self.at = {w: i for i, w in enumerate(wires)}
        self.g = []

    def add(self, *op):
        self.g.append(op)

    def x(self, a): self.add("x", a)
    def h(self, a): self.add("h", a)
    def cx(self, a, b): self.add("cx", a, b)
    def ccx(self, a, b, c): self.add("ccx", a, b, c)

    def rz(self, a, angle):
        """exp(-i angle Z / 2)"""
        self.add("rz", a, angle)

    def phase(self, a, angle):
        """diag(1, e^(i angle))"""
        self.add("phase", a, angle)

    def cz(self, a, b):
        self.h(b); self.cx(a, b); self.h(b)

    def cphase(self, a, b, angle):
        self.phase(a, angle / 2); self.phase(b, angle / 2); self.cx(a, b); self.phase(b, -angle / 2); self.cx(a, b)

    def cfswap(self, c, a, b):
        self.cx(b, a); self.ccx(c, a, b); self.cx(b, a); self.h(b)
        self.ccx(c, a, b); self.h(b)

    def pauli(self, string, angle):
        """exp(-i angle P / 2), P = product of X, Y, Z on wires"""
        def basis(back):
            for w, p in string:
                if p == "X":
                    self.h(w)
                if p == "Y":
                    if not back:
                        self.phase(w, -PI / 2); self.h(w)
                    else:
                        self.h(w); self.phase(w, PI / 2)
        ws = [w for w, _ in string]
        basis(False)
        for a, b in zip(ws, ws[1:]): self.cx(a, b)
        self.rz(ws[-1], angle)
        for a, b in list(zip(ws, ws[1:]))[::-1]: self.cx(a, b)
        basis(True)

    def givens(self, a, b, x):
        self.pauli([(a, "Y"), (b, "X")], -x); self.pauli([(a, "X"), (b, "Y")], x)

    def signed(self, flag, sign, angle):
        """e^(i angle flag (-1)^sign)"""
        self.rz(sign, -angle); self.cx(flag, sign); self.rz(sign, angle); self.cx(flag, sign)

    def both(self, setup, middle):
        """setup, middle, setup undone (setup holds only self-inverse gates)"""
        k = len(self.g); setup(); s = self.g[k:]; middle(); self.g += s[::-1]

    def counts(self):
        t = tof = rot = 0
        for op in self.g:
            if op[0] == "ccx":
                tof += 1
            if op[0] in ("rz", "phase"):
                k = op[2] / (PI / 4)
                if abs(k - round(k)) > 1e-9:
                    rot += 1
                else:
                    t += round(k) % 2
        return t, tof, rot

    def apply(self, psi):
        n = len(self.at)
        psi = psi.reshape((2,) * n).copy()

        def sel(**kw):
            i = [slice(None)] * n
            for w, v in kw["w"]:
                i[self.at[w]] = v
            return tuple(i)
        for op in self.g:
            if op[0] in ("x", "cx", "ccx"):
                c = [(w, 1) for w in op[1:-1]]
                i, j = sel(w=c + [(op[-1], 0)]), sel(w=c + [(op[-1], 1)])
                tmp = psi[i].copy(); psi[i] = psi[j]; psi[j] = tmp
            elif op[0] == "h":
                i, j = sel(w=[(op[1], 0)]), sel(w=[(op[1], 1)])
                u, v = psi[i].copy(), psi[j].copy()
                psi[i], psi[j] = (u + v) / 2**0.5, (u - v) / 2**0.5
            else:
                psi[sel(w=[(op[1], 1)])] *= np.exp(1j * op[2] * (1 if op[0] == "phase" else 0.5))
                if op[0] == "rz":
                    psi[sel(w=[(op[1], 0)])] *= np.exp(-0.5j * op[2])
        return psi.reshape(-1)


def bits(name):
    return [w for k in hp.SHAPE[name] for w in ([k] if hp.LEVELS[k] == 2 else [k + "h", k + "l"])]


def group_element(C, name, n):
    """R(g) on the modes n (wire names), controlled on the register: the rightmost factor of the ordered product acts first."""
    M, keys, W = hp.matrices(), hp.SHAPE[name], 2 * PI / 3

    def basis(gates, back):
        for x in (hp.inverse(gates) if back else gates)[::-1]:                    # operator product, so apply from the right
            if x[0] == "phase":
                for k, v in x[1].items():
                    C.phase(n[k], v)
            else:
                C.givens(n[x[1]], n[x[2]], x[3])

    def eigen(key):
        Y = ([("phase", {0: W})] if key == "u" else []) + hp.eigenbasis(M["t"] if key in "tu" else M[key])
        y = np.linalg.multi_dot([np.eye(len(n)), np.eye(len(n))] + [hp.one_body(x, len(n)) for x in Y])
        return Y, np.angle(np.diag(y.conj().T @ M[key] @ y))
    for k in keys[::-1]:
        h, l = k + "h", k + "l"
        if k == "a":
            C.cz("a", n[0]); C.cz("a", n[1])
        elif k == "b":
            C.cfswap("b", n[0], n[1]); C.cz("b", n[1])
        elif k == "c":
            C.cphase("c", n[0], PI / 2); C.cphase("c", n[1], -PI / 2)
        elif k == "d":
            Y, lam = eigen("d")
            basis(Y, True)
            C.both(lambda: (C.cx(h, l), C.cx(n[0], n[1]), C.ccx(l, n[1], "A0"), C.cx(n[0], n[1]), C.cx(n[1], h)), lambda: C.signed("A0", h, lam[0]))
            basis(Y, False)
        elif k == "e":
            Y, lam = eigen("e")
            basis(Y, True)
            for m, v in zip(n, lam):
                C.ccx("e", m, "A0"); C.phase("A0", v); C.ccx("e", m, "A0")
            basis(Y, False)
        elif k == "p":
            C.both(lambda: (C.cx(h, l), C.cx(n[0], n[1]), C.cx(n[0], n[2]), C.ccx(n[1], n[2], "A0"), C.cx(n[1], "A0"), C.cx(n[2], "A0"),
                            C.ccx(l, "A0", "A1"), C.cx(n[0], h), C.cx("A0", h), C.cx(n[1], h), C.cx(n[2], h)), lambda: C.signed("A1", h, W))
        elif k == "q":
            C.both(lambda: (C.cx(h, l), C.cx(n[2], n[1]), C.ccx(l, n[1], "A0"), C.cx(n[2], h)), lambda: C.signed("A0", h, W))
        elif k == "r":
            C.cfswap(l, n[0], n[1])
            C.cx(h, l); C.cfswap(l, n[1], n[2]); C.cx(h, l)
            C.cfswap(h, n[0], n[1])
        elif k == "s" and "t" not in keys:
            C.cfswap("s", n[1], n[2])
            for m in n:
                C.cz("s", m)
        elif k in "tu":
            Y, lam = eigen(k)
            basis(Y, True)
            for m, v in zip(n, lam):
                if abs(v) > 1e-9:
                    C.cphase(k, m, v)
                    if k == "t":
                        C.cz("s", m)
            basis(Y, False)
        elif k == "y":
            C.both(lambda: (C.cx(h, l), C.ccx(l, n[0], "A0")), lambda: C.signed("A0", h, W))

            def products():
                for d, i in ((l, 1), (h, 2)):
                    for m, j in ((n[0], 1), ("A0", 2)):
                        C.ccx(d, m, "A1"); C.phase("A1", -2 * PI / 9 * i * j); C.ccx(d, m, "A1")
            C.both(lambda: (C.cx(n[0], n[1]), C.cx(n[0], n[2]), C.ccx(n[1], n[2], "A0"), C.cx(n[0], "A0"), C.cx(n[1], n[0]), C.cx(n[2], n[0])), products)


def dagger(gates):
    return [(*g[:2], -g[2]) if g[0] in ("rz", "phase") else g for g in gates[::-1]]


def hopping_step(name, theta):
    N = 2 if name[0] in "QB" else 3
    f1, f2 = [f"f{i}" for i in range(N)], [f"g{i}" for i in range(N)]
    C = Circuit(bits(name) + f1 + f2 + ["A0", "A1"])
    group_element(C, name, f2)
    R = list(C.g)
    for i in range(N):
        between = [(w, "Z") for w in (f1 + f2)[i + 1:N + i]]
        for p in "XY":                                                            # (X Z..Z X + Y Z..Z Y) / 2 is psi1^dag psi2 + h.c.
            C.pauli([(f1[i], p)] + between + [(f2[i], p)], theta)
    C.g += dagger(R)
    return C, N


def states(name, theta=0.37, seed=0):
    """Random state of register and both sites (ancillas 0), and the exact step applied to it; normalised, over all wires."""
    N = 2 if name[0] in "QB" else 3
    rng = np.random.default_rng(seed)
    nb, M, a = len(bits(name)), hp.matrices(), hp.fock(2 * N)
    psi, want = (np.zeros((2**nb, 4**N, 4), complex) for _ in range(2))
    for digits in itertools.product(*(range(hp.LEVELS[k]) for k in hp.SHAPE[name])):
        i, U = 0, np.eye(N, dtype=complex)
        for k, d in zip(hp.SHAPE[name], digits):
            i = i * hp.LEVELS[k] + d if hp.LEVELS[k] == 2 else i * 4 + d
            U = U @ np.linalg.matrix_power(M[k], d)
        v = rng.normal(size=4**N) + 1j * rng.normal(size=4**N)
        psi[i, :, 0] = v
        H = sum(U[x, y] * a[x].T @ a[N + y] for x in range(N) for y in range(N))
        w, e = np.linalg.eigh(H + H.conj().T)
        want[i, :, 0] = (e * np.exp(-1j * theta * w)) @ (e.conj().T @ v)
    s = np.linalg.norm(psi)
    return psi.reshape(-1) / s, want.reshape(-1) / s


def check(name, theta=0.37, seed=0):
    C, _ = hopping_step(name, theta)
    psi, want = states(name, theta, seed)
    return np.linalg.norm(C.apply(psi) - want), C


def main() -> None:
    for name in hp.SHAPE:
        err, C = check(name)
        t, tof, rot = C.counts()
        a, b = t + 7 * tof + 9.2 * rot, 1.15 * rot
        print(f"{name:13s} {len(C.at)} qubits, {len(C.g)} gates, state error {err:.0e}: {t} T, {tof} Toffolis, {rot} rotations = {a:.1f} + {b:.2f} "
              f"log2(1/eps); hand count {hp.cost(name)[0]:.1f} + {hp.cost(name)[1]:.2f}", flush=True)


if __name__ == "__main__":
    main()
