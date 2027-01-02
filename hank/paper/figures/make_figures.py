"""Figures and tables from the gate-set runs, read from the packed results in
sweep_runs/packed. Called by paper/build.py, which also packs new raw results.
The highest complete design order t is found automatically.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from swiftbot.lq.results import collect
from swiftbot.tools.generators import CATALOGUE
from swiftbot.tools.qco import compute_qt, q_opt
from swiftbot.tools.qco_reduced import delta_of_t

HANK = Path(__file__).resolve().parents[2]
PROD, OUT = HANK / "sweep_runs/packed", HANK / "paper/figures"
TAB = HANK / "paper/tables"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.4, "legend.frameon": False,
    "legend.fontsize": 7, "pdf.fonttype": 42, "axes.titlesize": 8, "axes.linewidth": 0.6})

SIGMA3 = {"S60": r"$\Sigma(60)$", "S108": r"$\Sigma(36{\times}3)$", "S216": r"$\Sigma(72{\times}3)$",
          "S648": r"$\Sigma(216{\times}3)$", "S1080": r"$\Sigma(360{\times}3)$",
          "S168": r"$\Sigma(168)$"}
LABEL4 = {"s60": r"$A_5$", "s60x4": r"$\Sigma(60{\times}4)$", "p16x5": r"$2^4{:}C_5$",
          "s120x41": r"$\Sigma(120{\times}4)_1$", "s120x42": r"$\Sigma(120{\times}4)_2$",
          "p16x10": r"$2^4{:}D_5$", "s168x4": r"$\Sigma(168{\times}4)$", "p16x20": r"$2^4{:}F_{20}$",
          "s360x4": r"$\Sigma(360{\times}4)$", "s720x4": r"$\Sigma(720{\times}4)$",
          "p16x60a": r"$2^4{:}A_5$ (tr.)", "p16x60b": r"$2^4{:}A_5$ (intr.)",
          "p16x120a": r"$2^4{:}S_5$ (tr.)", "p16x120b": r"$2^4{:}S_5$ (intr.)",
          "s7f": r"$2{\cdot}A_7$", "p16x360": r"$2^4{:}A_6$",
          "clifford2": "Two-qubit Clifford", "sp43": r"$\mathrm{Sp}(4,3)$"}


def named_ok(g):
    """d=4 groups for which a named gate (CS, T(x)1, ...) has a unique delta. The
    Clifford group and its normal subgroup 2^4:A6 have one orientation relative
    to the two-qubit Paulis. The other 2^4:H groups have 6 or 36 Clifford
    conjugates with different values, and the rest lack the Paulis altogether."""
    return g in ("p16x360", "clifford2")


def qt(delta, n):
    return compute_qt(float(delta), n) if delta < 1 - 1e-9 else np.inf


def floor(n):
    return 2 * np.sqrt(n - 1) / n


class Data:
    """delta(t) for one (group, panel), up to the largest complete t."""

    def __init__(self, res, group, panel):
        self.names, self.w, self.v = res[group, panel]
        self.names = [str(x) for x in self.names]
        self.n = CATALOGUE[group].order
        self.t, self.d = [], []
        for t in range(1, 1000):
            try:
                self.d.append(delta_of_t(self.w, self.v, t))
            except ValueError:
                break
            self.t.append(t)
        self.t, self.d = np.array(self.t), np.array(self.d)
        self.haar = [i for i, x in enumerate(self.names) if x.startswith("haar")]
        self.diag = [i for i, x in enumerate(self.names) if x.startswith("diag")]

    def curve(self, name):
        return self.d[:, self.names.index(name)]

    def best(self, idx):
        return idx[int(self.d[-1, idx].argmin())]


def d3_data(res, group):
    """Data on the main d=3 panel. The stored Sigma(360x3) basis does not contain
    the qutrit Z, so there the named and diagonal gates come from the aligned
    panel: U_S from the best of its six copies, the rest agree on all copies. If
    that panel stops at a smaller t its last value is kept, still a lower bound."""
    D = Data(res, group, "d3_main")
    if group != "S1080":
        return D
    A = Data(res, group, "s1080_aligned")
    m = min(len(A.t), len(D.t))
    for i, k in enumerate(D.names):
        if not k.startswith("haar"):
            j = [q for q, x in enumerate(A.names) if x.rsplit("@", 1)[0] == k]
            D.d[:m, i] = A.d[:m, A.best(j)]
            D.d[m:, i] = D.d[m - 1, i]
    D.aligned_t = int(A.t[m - 1])
    return D


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(name)


def fig_d2():
    rnd = collect(PROD / "d2.npz")
    fin = collect(PROD / "d2_best.npz")
    fig, axs = plt.subplots(3, 1, figsize=(3.4, 4.3), sharex=True)
    for ax, (g, lab, gold) in zip(axs, (("hurwitz", "Hurwitz, 12 elements", "T12"),
                                        ("clifford", "Clifford, 24 elements", "T24"),
                                        ("BI", "Icosahedral, 60 elements", "T12"))):
        n = CATALOGUE[g].order
        names, w, v = rnd[g, "d2_random"]
        q = np.array([qt(x, n) for x in delta_of_t(w, v, 50)])
        ax.hist(q, bins=np.arange(2.8, 9, 0.1), color=BLUE, alpha=0.45, lw=0)
        (_, wb, vb), = [x for k, x in fin.items() if k[0] == g and k[1].startswith("d2_random")]
        names, w, v = rnd[g, "d2_structured"]
        k = [str(x) for x in names].index(gold)
        top = ax.get_ylim()[1]
        ax.set_ylim(0, 1.55 * top)
        for x, c, ls, txt in ((q_opt(n), INK, "--", "floor"),
                              (qt(delta_of_t(wb, vb, 500).min(), n), BLUE, "-", "best random, $t=500$"),
                              (qt(delta_of_t(w, v, 500)[k], n), ORANGE, "-",
                               rf"super-golden $T_{{{gold[1:]}}}$, $t=500$")):
            ax.plot([x, x], [0, top], color=c, ls=ls, lw=1.3, label=txt)
        ax.set_title(lab, loc="left", pad=3)
        ax.set_yticks([])
        ax.grid(False)
        ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0)
        ax.set_xlim(2.8, 9)
    axs[1].set_ylabel("Random gates per bin ($t=50$)")
    axs[2].set_xlabel(r"Quantum circuit overhead $Q_T$")
    fig.subplots_adjust(hspace=0.32)
    save(fig, "fig_d2_overhead")


def fig_d3():
    res = collect(PROD / "d3.npz")
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.4), sharey=True)
    for ax, g in zip(axs, ("S216", "S168", "S648", "S1080")):
        D = d3_data(res, g)
        k = D.t <= getattr(D, "aligned_t", D.t[-1])     # no data past the aligned run
        ax.plot(D.t[k], D.curve("HV(1,1,0)")[k], color=ORANGE, label="Howard-Vala (1,1,0)")
        ax.plot(D.t[k], D.curve("HV(1,1,1)")[k], color=ORANGE, ls=(0, (4, 1.5)), label="Howard-Vala (1,1,1)")
        ax.plot(D.t[k], D.curve("U_S")[k], color=AQUA, label="$U_S$")
        ax.plot(D.t, np.median(D.d[:, D.haar], 1), color=BLUE, ls=(0, (4, 1.5)), label="Random, median of 100")
        ax.plot(D.t, D.d[:, D.best(D.haar)], color=BLUE, label="Random, best of 100")
        ax.axhline(floor(D.n), color=INK, ls="--", lw=0.9, label="Floor")
        ax.set_title(f"{SIGMA3[g]}, {D.n} el.", loc="left", pad=3)
        ax.set_xlabel("Design order $t$")
        ax.set_xlim(1, D.t[-1])
        ax.set_xticks([t for t in (1, 5, 10, 15, 20) if t <= D.t[-1]])
        ax.set_ylim(0, 0.85)
    axs[0].set_ylabel(r"$\delta(t)$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.1), columnspacing=1.2, handlelength=1.8)
    fig.subplots_adjust(wspace=0.12, bottom=0.2)
    save(fig, "fig_d3_convergence")


def fig_d3_size():
    """Q_T against |C/Z| at d=3 (replaces the old t=10 version)."""
    res = collect(PROD / "d3.npz")
    Ds = [d3_data(res, g) for g in ("S108", "S216", "S168", "S648", "S1080")]
    x = np.array([D.n for D in Ds])
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    at = lambda f: [qt(f(D), D.n) for D in Ds]
    hv = [f"HV({z},{g},{e})" for z in range(3) for g in (1, 2) for e in range(3)]
    n = np.arange(30, 420)
    lines = [
        (at(lambda D: D.curve("P(2pi/9)")[-1]), AQUA, "s", "-", r"$P(2\pi/9)$"),
        (at(lambda D: D.curve("P(2pi/5)")[-1]), AQUA, "o", "--", r"$P(2\pi/5)$"),
        (at(lambda D: min(D.curve(k)[-1] for k in hv)), ORANGE, "D", "-", "Best Howard-Vala"),
        (at(lambda D: D.curve("U_S")[-1]), MUTED, "^", "-", "$U_S$"),
        (at(lambda D: np.median(D.d[-1, D.haar])), BLUE, "o", "--", "Random, median of 100"),
        (at(lambda D: D.d[-1, D.haar].min()), BLUE, "o", "-", "Random, best of 100")]
    for y, c, m, ls, lab in lines:
        ax.plot(x, y, color=c, marker=m, ls=ls, ms=4.5, mec="white", mew=0.5, label=lab)
    ax.plot(n, [q_opt(k) for k in n], color=INK, ls="--", lw=0.9, label="Floor")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(30, 420)
    ax.set_ylim(2.3, 70)
    ax.set_xticks(x, [("\n\n" if g == "S168" else "") + f"{SIGMA3[g]}\n{k}" for g, k in zip(("S108", "S216", "S168", "S648", "S1080"), x)], fontsize=5.6)
    ax.set_yticks([3, 5, 10, 20, 50], ["3", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel(r"Base group and size $|\mathcal{C}/Z|$")
    ax.set_ylabel(rf"Quantum circuit overhead $Q_T$ at $t={Ds[0].t[-1]}$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, columnspacing=1)
    save(fig, "fig_d3_qt_vs_size")


def fig_d3_haar():
    """The same 100 random matrices on every group: histogram and strip."""
    res = collect(PROD / "d3.npz")
    gs = ("S216", "S168", "S648", "S1080")
    Ds = [d3_data(res, g) for g in gs]
    H = np.array([D.d[-1, D.haar] for D in Ds])
    bins = np.arange(0.12, 0.62, 0.02)
    fig, axs = plt.subplots(4, 1, figsize=(3.4, 4.8), sharex=True, sharey=True)
    for ax, g, D, h in zip(axs, gs, Ds, H):
        assert bins[0] < h.min() and h.max() < bins[-1], (g, h.min(), h.max())
        ax.hist(h, bins=bins, color=BLUE, alpha=0.55, edgecolor="white", lw=0.8)
        ax.plot(h, np.full(len(h), -2.2), "|", color=BLUE, ms=5, mew=0.6)
        ax.axvline(np.median(h), color=ORANGE, lw=1.3, label=f"median {np.median(h):.3f}")
        ax.axvline(floor(D.n), color=INK, ls="--", lw=0.9, label=f"floor {floor(D.n):.3f}")
        ax.set_title(f"{SIGMA3[g]}, {D.n} elements", loc="left", pad=3)
        ax.legend(loc="upper right")
        ax.grid(axis="x", visible=False)
        ax.set_yticks([0, 10, 20, 30])
    axs[0].set_ylim(-4, None)
    axs[0].set_xlim(0.09, bins[-1])
    axs[1].set_ylabel("Random gates (of 100)", y=-0.2)
    axs[-1].set_xlabel(rf"$\delta(t)$ at $t={Ds[0].t[-1]}$")
    fig.subplots_adjust(hspace=0.38)
    save(fig, "fig_d3_random100")
    for a, b in ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3)):
        diff = H[a] - H[b]
        print(f"  {gs[a]}-{gs[b]}: mean difference {diff.mean():.4f} +- {diff.std(ddof=1) / 10:.4f}, "
              f"smaller on {gs[b]} for {(diff > 0).sum()} of 100; means {H[a].mean():.4f} {H[b].mean():.4f}")


def eigen_gaps(U):
    """Gaps between the sorted eigenphases, as fractions of a turn. They fix a
    diagonal gate up to phase and permutations, both of which leave delta alone
    (checked numerically to 1e-14 on S216 and S1080, as is complex conjugation,
    which reverses the order of the gaps)."""
    a = np.sort(np.angle(np.linalg.eigvals(U)) % (2 * np.pi))
    return np.diff(np.append(a, a[0] + 2 * np.pi)) / (2 * np.pi)


def fig_d3_torus():
    """delta over all diagonal SU(3) gates, in barycentric eigenphase gaps."""
    from swiftbot.lq.panels import d3_main
    res, gates = collect(PROD / "d3.npz"), dict(d3_main())
    corner = np.array([[0, 0], [1, 0], [0.5, 3 ** 0.5 / 2]])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#0b2f5e", BLUE, "#d9e8fa"])
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.6))
    kinds = (("diag", "o", 16, "Random diagonal"), ("P(", "s", 26, r"$P(\theta)$"),
             ("HV", "D", 26, "Howard-Vala"))
    for ax, g in zip(axs, ("S216", "S648", "S1080")):
        D = d3_data(res, g)
        ax.fill(*corner.T, facecolor="none", edgecolor=MUTED, lw=0.8)
        for pre, m, size, lab in kinds:
            idx = [i for i, k in enumerate(D.names) if k.startswith(pre)]
            idx.sort(key=lambda i: -D.d[-1, i])
            xy, c = [], []
            for i in idx:
                b = eigen_gaps(gates[D.names[i]])
                for r in range(6):
                    xy.append(np.roll(b if r < 3 else b[::-1], r) @ corner)
                    c.append(D.d[-1, i])
            sc = ax.scatter(*np.array(xy).T, c=c, cmap=cmap, vmin=0.25, vmax=1, s=size, marker=m,
                            edgecolor=MUTED if pre == "diag" else ORANGE,
                            lw=0.3 if pre == "diag" else 0.9, label=lab, zorder=3, clip_on=False)
        ax.set_title(f"{SIGMA3[g]}, {D.n} elements", loc="left", pad=10)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.45, -0.04))
    cb = fig.colorbar(sc, ax=axs, fraction=0.02, pad=0.03)
    cb.set_label(rf"$\delta(t)$ at $t={D.t[-1]}$")
    cb.outline.set_visible(False)
    save(fig, "fig_d3_diagonal")
    A, B = (d3_data(res, g) for g in ("S216", "S648"))
    k = [i for i, x in enumerate(A.names) if x.startswith(("diag", "P(", "HV"))]
    print("  diagonal gates, S216 against S648: largest difference %.1e" % abs(A.d[-1, k] - B.d[-1, k]).max())


def fig_d4():
    res = collect(PROD / "d4.npz")
    gs = sorted(LABEL4, key=lambda g: (CATALOGUE[g].order, g))
    Ds = [Data(res, g, "d4_main") for g in gs]
    y = np.arange(len(gs))[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 4.3))
    best = [qt(D.d[-1, D.haar].min(), D.n) for D in Ds]
    med = [qt(np.median(D.d[-1, D.haar]), D.n) for D in Ds]
    ax.plot([q_opt(D.n) for D in Ds], y, "|", color=INK, ms=8, mew=1.2, label="Floor")
    ax.hlines(y, best, med, color=BLUE, lw=3, alpha=0.6, label="Random, best to median")
    named = np.array([named_ok(g) for g in gs])
    ax.plot(np.array([qt(D.curve("sqrtSWAP")[-1], D.n) for D in Ds])[named], y[named], "o", color=ORANGE, ms=4.5,
            mec="white", mew=0.5, label=r"$\sqrt{\mathrm{SWAP}}$")
    x = np.array([qt(D.curve("Tx1")[-1], D.n) for D in Ds])
    ok = np.isfinite(x) & named
    ax.plot(x[ok], y[ok], "s", color=AQUA, ms=4.5, mec="white", mew=0.5, label=r"$T\otimes 1$")
    ax.set_xscale("log")
    ax.set_xlim(2, 110)
    ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_yticks(y, [LABEL4[g] for g in gs])
    ax.set_ylim(-0.7, len(gs) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(rf"Quantum circuit overhead $Q_T$ at $t={Ds[0].t[-1]}$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.33, 1.0), ncol=2, columnspacing=1)
    save(fig, "fig_d4_overhead")


COUNT_LABEL = {"T": "$T$", "P(pi_8)": r"$P(\pi/8)$", "P(2pi_5)": r"$P(2\pi/5)$",
               "P(2pi_9)": r"$P(2\pi/9)$", "P(pi_18)": r"$P(\pi/18)$",
               "P(2pi_9)^k": r"$P(2\pi/9)$, any power", "T12": "$T_{12}$ (Hurwitz)",
               "T24": "$T_{24}$", "T60": r"$\tau_{60}$ (icosahedral)", "haar01538": "Random"}


def counts(name):
    """The finest-eps run available: production first, then the local one."""
    for d in (PROD / "gate_counts", HANK / "sweep_runs/gate_counts"):
        if (d / f"{name}.npz").exists():
            return np.load(d / f"{name}.npz")
    return None


def mean_curve(z, sel, eps):
    """Mean minimal count over targets, only where every target is solved."""
    best = z["best"][sel]
    out = []
    for e in eps:
        hit = best <= e + 1e-10
        out.append(hit.argmax(1).mean() if hit.any(1).all() else np.nan)
    return np.array(out)


def fig_counts():
    eps = np.logspace(-1, -4, 121)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    style = (("T", INK, "-"), ("P(2pi_9)", ORANGE, "-"), ("T24", AQUA, "-"),
             ("haar01538", BLUE, "-"))
    for ax, cont, title in ((axs[0], True, "General angles (250 targets)"),
                            (axs[1], False, "9th- and 18th-root phases (21 targets)")):
        for name, c, ls in style:
            z = counts(name)
            sel = np.array([str(x).startswith("cont") for x in z["labels"]]) == cont
            m = mean_curve(z, sel, eps)
            # curves stop where that run's search stopped being exhaustive for all targets
            ok = np.isfinite(m) & (eps >= min(z["eps"]) * 0.999)
            ax.plot(eps[ok], m[ok], color=c, ls=ls, label=COUNT_LABEL[name])
        ax.set_xscale("log")
        ax.set_xlim(1e-1, min(counts("T")["eps"]))
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlabel(r"Target distance $\varepsilon$")
    axs[0].set_ylabel("Mean extension gates")
    axs[0].set_ylim(0, None)
    axs[0].legend(loc="upper left")
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_gate_counts")


def fmt(d, n):
    return "--" if d > 1 - 1e-9 else f"{d:.3f} & {qt(d, n):.2f}"


def table_d2():
    """Against arXiv:2505.00683, whose optimised values are at t=500."""
    st, fin = collect(PROD / "d2.npz"), collect(PROD / "d2_best.npz")
    at = lambda g, k, t=500: delta_of_t(*st[g, "d2_structured"][1:], t)[[str(x) for x in st[g, "d2_structured"][0]].index(k)]
    best = lambda g, p="d2_random": next(
        (delta_of_t(w, v, 500).min() for k, (_, w, v) in fin.items() if k[0] == g and k[1].startswith(p)), None)
    rows = [("Clifford", r"$P(\pi/4)$", at("clifford", "P(pi/4)"), r"$\approx 52$"),
            ("Clifford", r"Order 8, best of $10^4$", best("clifford", "d2_order8"), r"$\approx 3.7$"),
            ("Clifford", r"Haar, best of $10^4$", best("clifford"), "--"),
            ("Clifford", "$T_{24}$", at("clifford", "T24"), "--"),
            ("Hurwitz", "$T_{12}$", at("hurwitz", "T12"), r"$\approx 4$"),
            ("Hurwitz", r"$\pi$ rotation, best of $10^4$", best("hurwitz", "d2_pi"), r"$\approx 4.1$"),
            ("Hurwitz", r"Haar, best of $10^4$$^b$", best("hurwitz"), "--"),
            ("Icosahedral", r"Haar, best of $10^4$", best("BI"), "--"),
            ("Icosahedral", "$T_{12}$", at("BI", "T12"), "--")]
    key = {"Clifford": "clifford", "Hurwitz": "hurwitz", "Icosahedral": "BI"}
    units = lambda q, n: q * np.log(n - 1) / np.log(n)                            # the published plots and quoted values have log(N - 1) in the numerator, see notes_d2_validation.md
    s = ["% generated by make_figures.py; t=500; see notes_d2_validation.md before quoting the pi-rotation row",
         r"\begin{tabular}{llccccc}", r"\toprule",
         r"Base ($|\mathcal{C}/Z|$) & Extension & $\delta$ & $Q_T$ & $Q_T$ with $\log(N-1)^a$ & Published & Floor \\", r"\midrule"]
    for g, lab, d, pub in rows:
        if d is None:
            print("  table_d2: no data yet for", g, lab)
            continue
        n = CATALOGUE[key[g]].order
        s.append(f"{g} ({n}) & {lab} & {fmt(d, n)} & {units(qt(d, n), n):.2f} & {pub} & {q_opt(n):.2f} " + r"\\")
    floors = ", ".join(f"{units(q_opt(CATALOGUE[k].order), CATALOGUE[k].order):.2f} ({g})" for g, k in key.items())
    note = r"\multicolumn{7}{p{0.95\linewidth}}{\footnotesize $^a$ The published figures and quoted values use $\log(N-1)$ in place of $\log N$. In those units the floors are " + floors + r". $^b$ Best of the 100 gates with the smallest $\delta(50)$, which were taken to $t=500$; a gate outside them could be lower, but not below 4.37. For the other best-of-$10^4$ rows the minimum is guaranteed, because $\delta(t)$ never decreases with $t$.}"
    (TAB / "tab_d2_validation.tex").write_text("\n".join(s + [r"\bottomrule", note, r"\end{tabular}", ""]))

    ang = [("2pi/5", r"2\pi/5"), ("pi/4", r"\pi/4"), ("2pi/9", r"2\pi/9"), ("pi/5", r"\pi/5"),
           ("pi/8", r"\pi/8"), ("pi/9", r"\pi/9"), ("pi/18", r"\pi/18")]
    gs = [("hurwitz", "Hurwitz"), ("clifford", "Clifford"), ("BI", "Icosahedral")]
    s = ["% generated by make_figures.py; t=500, z along a two-fold axis for Hurwitz and icosahedral",
         r"\begin{tabular}{l" + "cc" * 3 + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{l} ({CATALOGUE[g].order})}}" for g, l in gs) + r" \\",
         r"$\theta$" + r" & $\delta$ & $Q_T$" * 3 + r" \\", r"\midrule"]
    s += [f"${l}$ & " + " & ".join(fmt(at(g, f"P({k})"), CATALOGUE[g].order) for g, _ in gs) + r" \\" for k, l in ang]
    (TAB / "tab_d2_diagonal.tex").write_text("\n".join(s + [r"\bottomrule", r"\end{tabular}", ""]))


def tables():
    TAB.mkdir(exist_ok=True)
    table_d2()
    res = collect(PROD / "d3.npz")
    gs = ("S108", "S216", "S168", "S648", "S1080")
    Ds = [d3_data(res, g) for g in gs]
    rows = [("Floor", [floor(D.n) for D in Ds]),
            ("Random, best of 100", [D.d[-1, D.haar].min() for D in Ds]),
            ("Random, median", [np.median(D.d[-1, D.haar]) for D in Ds]),
            ("Diagonal, best of 50", [D.d[-1, D.diag].min() for D in Ds]),
            ("Diagonal, median", [np.median(D.d[-1, D.diag]) for D in Ds])]
    for k, lab in (("U_S", "$U_S$"), ("HV(1,1,0)", "Howard--Vala $(1,1,0)$"),
                   ("HV(1,1,2)", "Howard--Vala $(1,1,2)$"), ("HV(1,1,1)", "Howard--Vala $(1,1,1)$"),
                   ("P(2pi/5)", r"$P(2\pi/5)$"), ("P(pi/4)", r"$P(\pi/4)$"),
                   ("P(2pi/9)", r"$P(2\pi/9)$"), ("P(pi/9)", r"$P(\pi/9)$"),
                   ("P(pi/18)", r"$P(\pi/18)$")):
        rows.append((lab, [D.curve(k)[-1] for D in Ds]))
    s = [f"% generated by make_figures.py, t={Ds[0].t[-1]}; named and diagonal gates on Sigma(360x3) are in the "
         f"aligned basis, t={Ds[-1].aligned_t}, U_S on its best copy; "
         "named and diagonal gates on Sigma(168) are for one orientation, with seven diagonal elements", r"\begin{tabular}{l" + "cc" * len(gs) + "}",
         r"\toprule", " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SIGMA3[g]} ({D.n})}}" for g, D in zip(gs, Ds)) + r" \\",
         "Extension" + r" & $\delta$ & $Q_T$" * len(gs) + r" \\", r"\midrule"]
    s += [lab + " & " + " & ".join(fmt(d, D.n) for d, D in zip(r, Ds)) + r" \\" for lab, r in rows]
    (TAB / "tab_d3.tex").write_text("\n".join(s + [r"\bottomrule", r"\end{tabular}", ""]))

    res = collect(PROD / "d4.npz")
    cols = (("CS", r"$CS^a$"), ("sqrtSWAP", r"$\sqrt{\mathrm{SWAP}}^a$"), ("Tx1", r"$T{\otimes}1$"),
            ("TxT", r"$T{\otimes}T$"), ("P(2pi/5)", r"$P(2\pi/5)$"), ("P(pi/4)", r"$P(\pi/4)$"))
    show = lambda x: "$\\infty$" if np.isinf(x) else f"{x:.2f}" if x < 10 else f"{x:.1f}"
    s, named, rose = [], [], []
    for g in sorted(LABEL4, key=lambda g: (CATALOGUE[g].order, g)):
        D = Data(res, g, "d4_main")
        q = [q_opt(D.n), qt(D.d[-1, D.haar].min(), D.n), qt(np.median(D.d[-1, D.haar]), D.n)]
        s.append(f"{LABEL4[g]} & {D.n} & " + " & ".join(map(show, q)) + r" \\")
        if named_ok(g):
            named.append(f"{LABEL4[g]} & " + " & ".join(show(qt(D.curve(k)[-1], D.n)) for k, _ in cols) + r" \\")
            rose.append(f"from {show(qt(D.curve('CS')[-2], D.n))} to {show(qt(D.curve('CS')[-1], D.n))}")
    note, end = f"% generated by make_figures.py, t={D.t[-1]}", [r"\bottomrule", r"\end{tabular}", ""]
    head = [note, r"\begin{tabular}{lrccc}", r"\toprule",
            r"Group & $|\mathcal{C}/Z|$ & Floor & Best & Median \\", r"\midrule"]
    (TAB / "tab_d4.tex").write_text("\n".join(head + s + end))
    head = [note + "; only the groups where named gates do not depend on orientation",
            r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
            "Group & " + " & ".join(l for _, l in cols) + r" \\", r"\midrule"]
    foot = (rf"\multicolumn{{{len(cols) + 1}}}{{p{{0.95\linewidth}}}}{{\footnotesize $^a$ Lower bounds that have not converged in $t$: from $t={D.t[-2]}$ to $t={D.t[-1]}$ they rose "
            + " and ".join(rose) + ".}")
    (TAB / "tab_d4_named.tex").write_text("\n".join(head + named + [end[0], foot] + end[1:]))

    zT = counts("T")
    es = sorted(zT["eps"], reverse=True)
    s = [r"% generated by make_figures.py; * = lower bound, 1 of 250 targets unsolved; break-even = mean T count / mean count at the finest eps",
         r"\begin{tabular}{l" + "c" * (2 * len(es) + 1) + "}", r"\toprule",
         "Extension & " + " & ".join(rf"\multicolumn{{{len(es)}}}{{c}}{{{h}}}" for h in ("General angles", "Root phases")) + r" & Break-even \\",
         r"$\varepsilon$" + "".join(rf" & $10^{{{int(round(np.log10(e)))}}}$" for e in es * 2) + r" & ($T$ gates) \\", r"\midrule"]
    base = None
    for name, lab in COUNT_LABEL.items():
        z = counts(name)
        if z is None:
            continue
        c = np.array([str(x).startswith("cont") for x in z["labels"]])
        m = [mean_curve(z, sel, es) for sel in (c, ~c)]
        # up to 1% unsolved: count those targets at one gate past the search, a lower bound
        star = [np.zeros(len(es), bool), np.zeros(len(es), bool)]
        for a, sel in enumerate((c, ~c)):
            hit = z["best"][sel][:, :, None] <= np.array(es) + 1e-10
            miss = ~hit.any(1)
            for b in np.flatnonzero((miss.sum(0) > 0) & (miss.mean(0) <= 0.01)):
                m[a][b] = np.where(miss[:, b], hit.shape[1], hit[:, :, b].argmax(1)).mean()
                star[a][b] = True
        lim = np.array(es) < min(z["eps"]) * 0.999        # finer than this run went
        for x in m:
            x[lim] = np.nan
        base = m[0] if base is None else base
        be = [a / b for a, b in zip(base, m[0]) if np.isfinite(a * b)]
        s.append(lab + " & " + " & ".join("--" if np.isnan(x) else f"{x:.1f}" + "$^*$" * bool(y)
                                             for x, y in zip(np.concatenate(m), np.concatenate(star))) + (f" & {be[-1]:.1f}" if be else " & --") + r" \\")
    (TAB / "tab_gate_counts.tex").write_text("\n".join(s + [r"\bottomrule", r"\end{tabular}", ""]))
    print("tables")


if __name__ == "__main__":
    fig_d2(); fig_d3(); fig_d3_size(); fig_d3_haar(); fig_d3_torus(); fig_d4(); fig_counts(); tables()
