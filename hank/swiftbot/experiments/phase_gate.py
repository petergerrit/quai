"""Kinetic-phase gate exp(-i tau H_E) with grouped eigenvalues for Sigma(36x3) and Sigma(72x3), gate by gate.

    python -m swiftbot.experiments.phase_gate [fft_sigma72_chain.npz]

Register after the Fourier transform (layout of arXiv:2611.08161, table of output families): qutrits p, q, r as qubit pairs
(high, low) with 0 = 00, 1 = 01, 2 = 10, then qubits s, t(, u). H_E = sum over gamma in Gamma of (1 - R(gamma)), Gamma = the elements
with the largest Re tr below the identity (here Re tr = 1). Its eigenvalues, with s', t', u' = s, t, u after CNOTs from p:

    Sigma(36x3): 18 except for s' = 0 and (p != 0 or q = r = 0): 0, 36 (p = 0) or 12, 24 (p != 0), by t'
    Sigma(72x3): 54 except for the same states: 0 (p = 0) or 36 (p != 0) if t' = u' = 0, otherwise 72 or 60

The circuit computes flags with Toffolis, rotates on parities of flags, and uncomputes. The optional file holds the numerically built
transforms F36, F72 of that paper; with it the circuit is compared with F H_E F^dag on every state of the register.
"""
import itertools
import sys

import numpy as np

T_PER_TOFFOLI, T_PER_ROTATION = 7, 9.2


def circuit(name):
    """(wires, gates, rotations, constant). Gates: ("x", a), ("cx", a, b), ("ccx", a, b, target). A rotation (angle, wires) multiplies
    by exp(-i tau angle [parity of wires]): CNOTs onto one wire, one R_Z, CNOTs back. The constant is a global phase."""
    big = {"Sigma(36x3)": False, "Sigma(72x3)": True}[name]
    w = "ph pl qh ql rh rl s t".split() + (["u"] if big else []) + ["A", "Z", "D"] + (["T"] if big else []) + ["B"]
    g = [("cx", "ph", "t"), ("cx", "pl", "s"), ("cx", "ph", "pl"), ("cx", "qh", "ql"), ("cx", "rh", "rl")]
    g += [("x", "s"), ("x", "ql"), ("x", "rl")]                                   # s = [s' = 0], pl = [p != 0], ql = [q = 0], rl = [r = 0]
    g += [("ccx", "s", "pl", "A"), ("ccx", "ql", "rl", "Z"), ("cx", "A", "s"), ("ccx", "s", "Z", "D")]
    if big:                                                                       # A = [s'=0, p!=0], D = [s'=0, p=q=r=0]
        g += [("cx", "pl", "u"), ("x", "t"), ("x", "u"), ("ccx", "t", "u", "T")]
    g += [("cx", "D", "A"), ("ccx", "A", "T" if big else "t", "B"), ("cx", "D", "A")]
    if big:                                                                       # B = (A + D) and [t' = u' = 0]
        return w, g, [(12, ("A",)), (-6, ("A", "B")), (-48, ("B",)), (18, ("D", "B"))], 54
    return w, g, [(-6, ("A", "B")), (24, ("B",)), (-18, ("D", "B"))], 18          # B = (A + D) and t'


def run(name, bits):
    """Send basis states (rows of data bits) through the gates. Returns the eigenvalue each state is given."""
    w, gates, rot, const = circuit(name)
    at = {k: i for i, k in enumerate(w)}
    x = np.zeros((len(bits), len(w)), int)
    x[:, :bits.shape[1]] = bits
    start = x.copy()

    def apply(seq):
        for op, *a in seq:
            i = [at[k] for k in a]
            x[:, i[-1]] ^= 1 if op == "x" else x[:, i[0]] if op == "cx" else x[:, i[0]] & x[:, i[1]]
    apply(gates)
    lam = const + sum(a * (x[:, [at[k] for k in ws]].sum(1) % 2) for a, ws in rot)
    apply(gates[::-1])
    assert (x == start).all(), "register or ancillas not restored"
    return lam


def labels(name):
    return np.array(list(itertools.product(*[range(3)] * 3, *[range(2)] * (3 if name == "Sigma(72x3)" else 2))))


def encode(lab):
    return np.concatenate([np.stack([lab[:, i] // 2, lab[:, i] % 2], 1) for i in range(3)] + [lab[:, 3:]], 1)


def hamiltonian(name):
    """H_E on group elements omega^p C^q E^r V^(2s+t) X^u."""
    w, mp = np.exp(2j * np.pi / 3), np.linalg.matrix_power
    C, E = np.diag([1, w, w * w]), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], complex)
    V = -1j / 3**0.5 * np.array([[1, 1, 1], [1, w, w * w], [1, w * w, w]])
    X = -1j / 3**0.5 * np.array([[1, 1, w * w], [1, w, w], [w, 1, w]])
    els = np.array([w**a[0] * mp(C, a[1]) @ mp(E, a[2]) @ mp(V, 2 * a[3] + a[4]) @ mp(X, sum(a[5:])) for a in labels(name)])
    tr = np.trace(els, axis1=1, axis2=2).real
    gamma = np.flatnonzero(abs(tr - max(tr[tr < 2.99])) < 1e-9)
    H = len(gamma) * np.eye(len(els))
    flat = els.reshape(len(els), 9)
    for i in gamma:
        ov = abs((els @ els[i]).reshape(len(els), 9) @ flat.conj().T - 3)         # <M_j gamma, M_k> = 3 only for equal elements
        H[ov.argmin(1), np.arange(len(els))] -= 1
        assert ov.min(1).max() < 1e-9
    return H, len(gamma)


def cost(name):
    """(A, B) of the T count A + B log2(1/eps); every Toffoli is paid for twice (compute, uncompute)."""
    _, gates, rot, _ = circuit(name)
    tof = 2 * sum(g[0] == "ccx" for g in gates)
    return T_PER_TOFFOLI * tof + T_PER_ROTATION * len(rot), 1.15 * len(rot)


def three_rotations_enough(values):
    """Can a constant plus three rotations on bits (any functions of the state) give these five values?"""
    cube = np.array(list(itertools.product((0, 1), repeat=3)))
    for a in itertools.permutations(range(8), 5):
        M = np.column_stack([np.ones(5), cube[list(a)]])
        if abs(M @ np.linalg.lstsq(M, np.array(values, float), rcond=None)[0] - values).max() < 1e-9:
            return True
    return False


def main() -> None:
    chain = np.load(sys.argv[1]) if len(sys.argv) > 1 else None
    for name, key in (("Sigma(36x3)", "F36"), ("Sigma(72x3)", "F72")):
        w, gates, rot, _ = circuit(name)
        bits = encode(labels(name))
        lam = run(name, bits)
        run(name, np.array(list(itertools.product((0, 1), repeat=bits.shape[1]))))  # ancillas also return for unused bit patterns
        H, n = hamiltonian(name)
        vals, mult = np.unique(lam, return_counts=True)
        spec = abs(np.sort(lam) - np.linalg.eigvalsh(H)).max()
        a, b = cost(name)
        print(f"{name}: |Gamma| = {n}, eigenvalues {dict(zip(vals.tolist(), mult.tolist()))}, spectrum of H_E matched to {spec:.0e}")
        print(f"  {sum(g[0] == 'ccx' for g in gates)} Toffolis to compute, the same to uncompute, {len(rot)} rotations, "
              f"{len(w) - bits.shape[1]} ancillas: {a:.1f} + {b:.2f} log2(1/eps) T; three rotations possible: {three_rotations_enough(vals)}")
        if chain is not None:
            F = chain[key]
            print(f"  F H_E F^dag against the circuit: {abs(F @ H @ F.conj().T - np.diag(lam)).max():.0e}")
            for tau in (0.0137, 0.7):
                e, U = np.linalg.eigh(H)
                exact = (U * np.exp(-1j * tau * e)) @ U.T
                print(f"  tau = {tau}: |F^dag U_Ph F - exp(-i tau H_E)| = {abs(F.conj().T @ (np.exp(-1j * tau * lam)[:, None] * F) - exact).max():.0e}")


if __name__ == "__main__":
    main()
