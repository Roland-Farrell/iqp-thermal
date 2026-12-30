"""The ansatz applied to the ferromagnetic transverse-field Ising model on N = 12 spins (appendix figure of the paper).

a) 4 x 3 torus and b) 12-site ring, three transverse fields each.
Upper panels: fidelity F_1 with the exact Gibbs state for the trained state rho (open circles) and for rho_sym, its average over
all lattice translations and the global spin flip (filled circles).
Lower panels: entropy gained by the symmetrization, exact (line) and the lower bound from a patch of eight spins (triangles).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

from _common import DATA, INK, INK2, MUTED, SURF, chrome, save, setup

FS = 1.25
setup(FS)
LN2, BETA_MAX = np.log(2), 10.0
# below, at and above the critical field of the infinite system: h_c = 1 for the chain, 3.044 for the square lattice
GEOMETRIES = [("torus4x3", r"$4\times3$ torus", [1.5, 3.0, 3.5]), ("ring", r"$12$-site ring", [0.5, 1.0, 1.5])]
FIELD_NOTE = {("torus4x3", 3.0): r"$h=3\approx h_{\mathrm{c}}$", ("ring", 1.0): r"$h=1=h_{\mathrm{c}}$"}

D = {}
for geom, _, hs in GEOMETRIES:
    for h in hs:
        t = pd.read_csv(DATA / "ising" / f"{geom}_h{h:g}.csv")
        D[(geom, h)] = t[t.beta <= BETA_MAX].reset_index(drop=True)
GAIN_MAX = max(float(t.entropy_gain.max()) for t in D.values())
F_MIN = min(float(t.fidelity.min()) for t in D.values())
E_TOP = max(0.82, np.ceil((GAIN_MAX + 0.82 - LN2) * 20) / 20); E_BOT = -0.09 * E_TOP / 0.82
F_BOT = 0.29 if F_MIN > 0.33 else np.floor((F_MIN - 0.04) * 10) / 10 - 0.01

BLUE, DASH, TRI = "#2a78d6", (0, (4, 2.5)), 7.5
MS, RING = 6.5, 3.8                                                 # the open markers are larger: they ring the filled ones where the curves meet


def panel(af, ae, geom, h, first_column, ylabels, label=None, title=None, entropy_legend=False, fidelity_legend=False):
    t = D[(geom, h)]
    for ax in (af, ae):
        chrome(ax)
        ax.set_xscale("log"); ax.set_xlim(0.085, 11.8)
        ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10])); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_formatter(FixedFormatter(["$0.1$", "$1$", "$10$"]))
    af.plot(t.beta, t.fidelity, color=BLUE, lw=1.4, ls=DASH, marker="o", ms=MS + RING, mfc=SURF, mec=BLUE, mew=1.3, zorder=2)
    af.plot(t.beta, t.fidelity_symmetrized, color=BLUE, lw=1.8, marker="o", ms=MS, mec=INK, mew=0.7, zorder=3)
    ae.axhline(LN2, color=MUTED, ls=":", lw=1.2, zorder=1)
    ae.plot(t.beta, t.entropy_gain, color=INK, lw=1.8, zorder=2, solid_capstyle="round")
    ae.plot(t.beta, t.entropy_gain_bound_8_spins, ls="none", marker="^", ms=TRI, mfc=SURF, mec=INK2, mew=1.3, zorder=3, clip_on=False)
    af.set_ylim(F_BOT, 1.03); af.set_yticks([v for v in (0.2, 0.4, 0.6, 0.8, 1.0) if v > F_BOT + 0.05]); af.tick_params(labelbottom=False)
    ae.set_ylim(E_BOT, E_TOP); ae.set_yticks([0, LN2]); ae.set_yticklabels(["$0$", r"$\log 2$"]); ae.set_xlabel(r"$\beta$")
    if not first_column:
        af.tick_params(labelleft=False); ae.tick_params(labelleft=False)
    if ylabels:
        af.set_ylabel(r"Fidelity $\mathcal{F}_1$"); ae.set_ylabel(r"$\Delta S$")
    if label:
        af.text(0.0, 1.05, f"{label})", transform=af.transAxes, fontsize=16 * FS, va="bottom", ha="left", color=INK)
        af.text(0.11, 1.055, title, transform=af.transAxes, fontsize=13 * FS, va="bottom", ha="left", color=INK2)
    af.text(0.05, 0.06, FIELD_NOTE.get((geom, h), f"$h={h:g}$"), transform=af.transAxes, ha="left", va="bottom", fontsize=13 * FS, color=INK2)
    if fidelity_legend:
        filled = Line2D([], [], color=INK2, lw=1.8, marker="o", ms=7.0, mfc=INK2, mec=INK, mew=0.7)
        hollow = Line2D([], [], color=INK2, lw=1.4, ls=DASH, marker="o", ms=7.0 + RING, mfc=SURF, mec=INK2, mew=1.3)
        af.legend([filled, hollow], [r"symmetrized, $\rho_{\text{sym}}$", r"not symmetrized, $\rho$"], frameon=False, handlelength=2.0,
                  labelspacing=0.4, borderaxespad=0.2, loc="center", bbox_to_anchor=(0.5, 0.47))
    if entropy_legend:
        ae.legend([Line2D([], [], color=INK, lw=1.8), Line2D([], [], ls="none", marker="^", ms=TRI, mfc=SURF, mec=INK2, mew=1.3)],
                  ["exact", "lower bound"], frameon=False, handlelength=1.6, labelspacing=0.3, borderaxespad=0.2,
                  loc="center right", bbox_to_anchor=(1.0, 0.45))


fig = plt.figure(figsize=(19.5, 6.3))
gs = fig.add_gridspec(2, 7, height_ratios=[3.0, 1.5], width_ratios=[1, 1, 1, 0.30, 1, 1, 1], hspace=0.10, wspace=0.07,
                      left=0.055, right=0.995, top=0.90, bottom=0.125)   # the narrow fourth column separates the two geometries
for g, (geom, title, hs) in enumerate(GEOMETRIES):
    for c, h in enumerate(hs):
        panel(fig.add_subplot(gs[0, c + 4 * g]), fig.add_subplot(gs[1, c + 4 * g]), geom, h, c == 0, g == 0 and c == 0,
              "ab"[g] if c == 0 else None, title, g == 0 and c == 0, g == 0 and c == 2)
fig.align_ylabels()
save(fig, "ising")
