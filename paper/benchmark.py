"""Benchmark of the ansatz on the random transverse-field Ising model (Fig. 2 of the paper).

a) Fidelity F_2 with the exact Gibbs state against beta, N = 12, k = 6, four transverse fields.
b) F_2 against N at k = 6, h = 0.3, beta = 3; inset: fidelity per spin F_2^(1/N) and the fit F_2 = f^N.
c) Relative entropy per spin between the ansatz and the Gibbs state against N for three connectivities.
Every point is a mean over 24 disorder instances; bands and bars are one standard error over instances.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from _common import DATA, INK, INK2, MUTED, SURF, chrome, cut_behind, framed, save, setup

FS = 1.25 * 1.4 * 0.85
setup(FS)
ga = pd.read_csv(DATA / "benchmark" / "fidelity_vs_beta.csv")
gb = pd.read_csv(DATA / "benchmark" / "fidelity_vs_size.csv")
gc = pd.read_csv(DATA / "benchmark" / "relative_entropy.csv")
gc["k"] = gc.k.astype(str)


def fit_per_spin(N, F, sem):
    """Weighted fit of ln F = -eps N through the origin.  Returns f = exp(-eps) and its error, inflated by sqrt(chi2/dof) if > 1."""
    w = (F / sem) ** 2                                               # 1 / var(ln F)
    eps = np.sum(w * N * -np.log(F)) / np.sum(w * N ** 2)
    f = np.exp(-eps)
    chi2 = np.sum(w * (np.log(F) + eps * N) ** 2)
    return f, f / np.sqrt(np.sum(w * N ** 2)) * np.sqrt(max(1.0, chi2 / (len(N) - 1)))


f_spin, f_err = fit_per_spin(gb.N.values, gb.F2.values, gb.F2_sem.values)
fN = gb.F2 ** (1 / gb.N)
fN_err = fN * gb.F2_sem / (gb.N * gb.F2)
print(f"b) fidelity per spin f = {f_spin:.4f} +- {f_err:.4f}")

H_COL = {0.15: "#86b6ef", 0.3: "#2a78d6", 0.5: "#1c5cab", 1.2: "#0d366b"}
H_MK = {0.15: ("o", 7.5), 0.3: ("s", 7.0), 0.5: ("^", 8.5), 1.2: ("D", 6.5)}      # shapes too: the curves cross
K_STY = {"3": ("#008300", "o", "$k=3$"), "6": ("#2a78d6", "s", "$k=6$"), "N-1": ("#e87ba4", "^", "$k=N-1$")}


def note(ax, s, x=0.97, y=0.97):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="top", fontsize=12 * FS, color=INK2)


fig, axs = plt.subplots(1, 3, figsize=(19.5, 6.0))
for ax in axs:
    chrome(ax)

# a) fidelity against beta
ax = axs[0]
for h, col in H_COL.items():
    r = ga[ga.h == h].sort_values("beta")
    mk, ms = H_MK[h]
    ax.fill_between(r.beta, r.F2 - r.F2_sem, r.F2 + r.F2_sem, color=col, alpha=0.13, lw=0, zorder=1)
    ax.plot(r.beta, r.F2, color=col, lw=1.8, marker=mk, ms=ms, mec=INK, mew=0.7, zorder=3, label=f"$h={h:g}$")
ax.set_xlim(0.15, 3.15); ax.set_ylim(0.55, 1.0)
ax.set_xticks([0.3, 1.0, 2.0, 3.0]); ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\mathcal{F}_2$")
ax.legend(loc="lower left", ncol=2, frameon=False, handlelength=1.4, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.2)
note(ax, r"$N=12$, $k=6$", y=0.87)

# b) fidelity against N
ax = axs[1]
col = H_COL[0.3]
NN = np.linspace(6.5, 21.5, 50)
ax.plot(NN, f_spin ** NN, color=MUTED, ls="--", lw=1.3, zorder=1)
ax.errorbar(gb.N, gb.F2, gb.F2_sem, color=col, lw=0, elinewidth=1.6, capsize=0, marker="s", ms=8, mec=INK, mew=0.8, zorder=3)
ax.set_yscale("log"); ax.set_ylim(0.65, 1.0); ax.set_xlim(6, 22)
ax.yaxis.set_major_locator(FixedLocator([0.7, 0.8, 0.9, 1.0])); ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FixedFormatter(["$0.7$", "$0.8$", "$0.9$", "$1.0$"]))
ax.set_xticks([8, 12, 16, 20])
ax.set_xlabel(r"$N$"); ax.set_ylabel(r"$\mathcal{F}_2$")
note(ax, r"$k=6$, $h=0.3$, $\beta=3$")
ins = ax.inset_axes([0.23, 0.09, 0.45, 0.33]); ins.set_facecolor(SURF)
framed(ins)
ins.axhline(f_spin, color=MUTED, ls="--", lw=1.1, zorder=1)
ins.errorbar(gb.N, fN, fN_err, color=col, lw=0, elinewidth=1.3, capsize=0, marker="s", ms=6, mec=INK, mew=0.7, zorder=3)
ins.text(0.5, 0.95, rf"$\mathcal{{F}}_2={f_spin:.4f}({round(f_err * 1e4)})^N$", transform=ins.transAxes,
         ha="center", va="top", fontsize=11 * FS, color=INK2)
ins.set_xlim(6.5, 21.5); ins.set_xticks([8, 12, 16, 20]); ins.set_ylim(0.973, 0.9965); ins.set_yticks([0.98, 0.99])
ins.set_yticklabels(["$0.98$", "$0.99$"]); ins.tick_params(labelsize=10 * FS, length=2.5, pad=2)
ins.set_ylabel(r"$\mathcal{F}_2^{1/N}$", fontsize=12 * FS, labelpad=3)

# c) relative entropy per spin against N (the three series are slightly offset in N so their bars do not overlap)
ax = axs[2]
OFF = {"3": 1 / 1.035, "6": 1.0, "N-1": 1.035}
for k, (col, mk, lab) in K_STY.items():
    r = gc[gc.k == k].sort_values("N")
    ax.plot(r.N * OFF[k], r.relative_entropy_per_spin, color=col, lw=1.0, alpha=0.6, zorder=2)
    ax.errorbar(r.N * OFF[k], r.relative_entropy_per_spin, r.relative_entropy_per_spin_sem, color=col, lw=0, elinewidth=1.6, capsize=0, marker=mk,
                ms=8.5 if mk == "^" else 7.5, mec=INK, mew=0.8, zorder=3, label=lab)
ax.set_xscale("log"); ax.set_xlim(7, 110); ax.set_ylim(0.0, 0.045)
ax.xaxis.set_major_locator(FixedLocator([8, 12, 16, 32, 48, 96])); ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FixedFormatter([f"${n}$" for n in (8, 12, 16, 32, 48, 96)]))
ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04]); ax.set_yticklabels(["$0$", "$0.01$", "$0.02$", "$0.03$", "$0.04$"])
ax.set_xlabel(r"$N$"); ax.set_ylabel(r"$S_{\text{rel}}/N$")
ax.legend(loc="lower left", ncol=3, frameon=False, handlelength=1.0, columnspacing=0.9, handletextpad=0.3, borderaxespad=0.2)
note(ax, r"$h=0.3$, $\beta=3$")

fig.tight_layout(w_pad=3.0)
fig.canvas.draw()
cut_behind(axs[1], [ins])
for ax, s in zip(axs, "abc"):
    bb = ax.yaxis.label.get_window_extent()
    xc = ax.transAxes.inverted().transform(((bb.x0 + bb.x1) / 2, 0))[0]
    ax.text(xc, 1.0, f"{s})", transform=ax.transAxes, fontsize=16 * FS, va="top", ha="center", color=INK)
save(fig, "benchmark")
