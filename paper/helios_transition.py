"""Crossing the spin-glass transition on the Helios-1 quantum computer, k = 6, h = 0.3 (Fig. 4 of the paper).

a) Spin-glass susceptibility chi_SG against beta for N = 8 to 96: Helios-1 (markers), the noiseless ansatz (solid lines) and the
   reference (dotted; exact Gibbs state at N = 8, PT-QMC above).  Six disorder instances for N <= 48 and one for N = 96.
b) Size exponent x = d ln chi_SG / d ln N from a weighted fit over all N; inset: the fits at three temperatures.
c) N = 96: every connected correlator <Z_i Z_j>_c measured on Helios-1 against the noiseless ansatz at beta = 1.0 and 3.0.
   Upper inset: <X_i> of every qubit, with a single-spin estimate for the three largest (diamonds).
   Lower inset: rms <Z_i Z_j>_c over all pairs at graph distance d.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from _common import DATA, INK, INK2, MUTED, SURF, chrome, cut_behind, framed, panel_labels, save, setup

FS = 1.25
setup(FS)
CHI = r"$\chi_{\text{SG}}$"
X_SHOTS = 200                                                       # x-basis shots per temperature at N = 96

# ---- chi_SG of the 150 points: mean over instances, disorder error of ln(mean), size exponent ----
P = pd.read_csv(DATA / "helios" / "chi_sg_points.csv")
BETAS = np.array(sorted(P.beta.unique()))
NS = np.array(sorted(P.N.unique()))
COLS = {"hw": "chi_helios", "ideal": "chi_noiseless", "ref": "chi_reference"}
D = {k: {n: P[P.N == n].pivot(index="disorder_seed", columns="beta", values=c).reindex(columns=BETAS).to_numpy() for n in NS}
     for k, c in COLS.items()}                                       # {N: (instances x betas)}
NINST = {n: np.sum(~np.isnan(D["hw"][n]), 0) for n in NS}
# spread of ln chi between instances, averaged over the sizes with more than one instance (also used for the single N = 96 instance)
SIG = {k: np.nanmean([np.nanstd(np.log(D[k][n]), 0, ddof=1) for n in NS if len(D[k][n]) > 1], 0) for k in D}
MEAN = {k: {n: np.nanmean(D[k][n], 0) for n in NS} for k in D}
LNERR = {k: {n: SIG[k] / np.sqrt(NINST[n]) for n in NS} for k in D}


def exponent(k):
    """Slope and its error of the weighted fit ln chi = c + x ln N, at each beta."""
    xs = np.log(NS); out = []
    for j in range(len(BETAS)):
        y = np.log([MEAN[k][n][j] for n in NS]); w = 1 / np.array([LNERR[k][n][j] for n in NS]) ** 2
        X = np.c_[np.ones_like(xs), xs]; cov = np.linalg.inv(X.T @ (w[:, None] * X)); p = cov @ X.T @ (w * y)
        out.append((p[1], np.sqrt(cov[1, 1])))
    return np.array(out).T


def crossing(x):
    """beta at which x = 1/3, by linear interpolation."""
    j = np.argmax(x > 1 / 3)
    return BETAS[j - 1] + (1 / 3 - x[j - 1]) * (BETAS[j] - BETAS[j - 1]) / (x[j] - x[j - 1])


XE = {k: exponent(k) for k in D}
for k, name in (("hw", "Helios-1"), ("ideal", "noiseless"), ("ref", "reference")):
    print(f"x = 1/3 at beta = {crossing(XE[k][0]):.3f}  ({name})")

BLUE_N = dict(zip(NS, ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]))   # N = 8 .. 96
ORANGE_T = ["#fe8e65", "#d95821", "#9e3703"]                                      # beta = 0.6, 1.4, 3.0
logbars = lambda m, le: [m * (1 - np.exp(-le)), m * (np.exp(le) - 1)]
KEY = [Line2D([], [], color=INK2, marker="o", lw=0, ms=7.5, mec=INK, mew=0.8, label="Helios-1, IQP + 1q"),
       Line2D([], [], color=INK2, lw=2, label="Noiseless, IQP + 1q"),
       Line2D([], [], color=INK2, lw=1.4, ls=(0, (1.5, 2)), label="PT-QMC")]

fig, axs = plt.subplots(1, 3, figsize=(19.5, 6.0), gridspec_kw={"width_ratios": [1.08, 1, 1]})

# ---- a) chi_SG against beta ----
ax = axs[0]; chrome(ax)
for n in NS:
    col = BLUE_N[n]
    ax.plot(BETAS, MEAN["ideal"][n], color=col, lw=2, zorder=3)
    ax.plot(BETAS, MEAN["ref"][n], color=col, lw=1.4, ls=(0, (1.5, 2)), zorder=2)
    ax.errorbar(BETAS, MEAN["hw"][n], logbars(MEAN["hw"][n], LNERR["hw"][n]), color=col, lw=0, elinewidth=1.4,
                marker="D" if NINST[n].max() == 1 else "o", ms=7.5, mec=INK, mew=0.8, zorder=4)
for n, dy in zip(NS, (1.0, 1.0, 1.0, 0.97, 1.03)):
    ax.text(BETAS[-1] + 0.08, MEAN["ideal"][n][-1] * dy, f"$N = {n}$", color=INK2, fontsize=13 * FS, va="center")
ax.set_yscale("log"); ax.set_xlim(0.5, 3.42); ax.set_ylim(1.0, 75)
ax.set_xticks(BETAS); ax.set_xlabel(r"$\beta$"); ax.set_ylabel(CHI)
ax.legend(handles=KEY, loc="upper left", frameon=False, labelcolor=INK2)

# ---- b) size exponent ----
ax = axs[1]; chrome(ax)
guides = []
for y, lab in ((0, r"$\chi_{\text{SG}} \propto N^{0}$"), (1 / 3, r"$\chi_{\text{SG}} \propto N^{\tfrac{1}{3}}$"),
               (1, r"$\chi_{\text{SG}} \propto N^{1}$")):
    guides.append(ax.axhline(y, color=MUTED, ls="--", lw=1))
    ax.text(3.33, y + 0.015, lab, color=MUTED, fontsize=12 * FS, ha="right", va="bottom")
ax.plot(BETAS, XE["ideal"][0], color=INK2, lw=2, zorder=3)
ax.plot(BETAS, XE["ref"][0], color=INK2, lw=1.4, ls=(0, (1.5, 2)), zorder=2)
ax.errorbar(BETAS, XE["hw"][0], XE["hw"][1], color=INK2, lw=0, elinewidth=1.6, marker="o", ms=8, mec=INK, mew=0.8, zorder=4)
ax.set_xlim(0.45, 3.35); ax.set_ylim(-0.07, 1.09); ax.set_xticks(BETAS)
ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$x$")
ax.legend(handles=KEY, loc="lower right", bbox_to_anchor=(1.0, 0.13), frameon=False, labelcolor=INK2)

# inset: ln chi_SG against ln N for Helios-1 with the fitted lines; the slope x is written at the end of each line
ins_b = ax.inset_axes([0.105, 0.575, 0.318, 0.40]); ins_b.set_zorder(5); ins_b.set_facecolor(SURF)
framed(ins_b)
LN = np.log(NS.astype(float)); xx = np.array([np.log(6.5), np.log(118.0)])
handles, slope_labels = [], []
for j, col in zip([int(np.argmin(abs(BETAS - b))) for b in (0.6, 1.4, 3.0)], ORANGE_T):
    y = np.log([MEAN["hw"][n][j] for n in NS]); e = np.array([LNERR["hw"][n][j] for n in NS]); w = 1 / e ** 2
    X = np.c_[np.ones_like(LN), LN]; c0, x0 = np.linalg.inv(X.T @ (w[:, None] * X)) @ X.T @ (w * y)
    ins_b.plot(xx, c0 + x0 * xx, color=col, lw=1.6, zorder=2)
    ins_b.errorbar(LN, y, e, color=col, lw=0, elinewidth=1.2, marker="o", ms=4.5, mec=INK, mew=0.8, zorder=4)
    slope_labels.append(ins_b.text(np.log(124.0), c0 + x0 * xx[1], rf"${x0:.2f}$", color=col, fontsize=9 * FS, va="center"))
    handles.append(Line2D([], [], color=col, lw=1.6, marker="o", ms=4.5, mec=INK, mew=0.6, label=f"$\\beta = {BETAS[j]:.1f}$"))
ins_b.legend(handles=handles, loc="upper left", frameon=False, fontsize=9 * FS, labelcolor=INK2,
             handlelength=1.1, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.2)
header = ins_b.text(np.log(124.0), np.log(260.0) * 0.855, r"$x$", color=INK2, fontsize=9 * FS, va="top", ha="center")
ins_b.set_xlim(np.log(6.0), np.log(360.0)); ins_b.set_ylim(0, np.log(260.0))
ins_b.set_xticks([2, 3, 4, 5]); ins_b.set_yticks([0, 2, 4])
ins_b.tick_params(labelsize=9 * FS, colors=INK2, pad=1.5)
ins_b.set_xlabel(r"$\log N$", fontsize=11 * FS, labelpad=0); ins_b.set_ylabel(r"$\log\chi_{\text{SG}}$", fontsize=11 * FS, labelpad=4)

# ---- c) N = 96: Helios-1 against the noiseless ansatz ----
ax = axs[2]; chrome(ax)
ZZ = pd.read_csv(DATA / "helios" / "n96_zz_connected.csv")
XM = pd.read_csv(DATA / "helios" / "n96_x.csv")
RMS = pd.read_csv(DATA / "helios" / "n96_rms_by_distance.csv")
COL_C = {1.0: "#f26e3b", 3.0: "#9e3703"}
ax.plot([-1, 1], [-1, 1], color=MUTED, ls="--", lw=1, zorder=1)
for b in (3.0, 1.0):                                                # cold first, so the compact hot cloud sits on top
    ax.plot(ZZ[f"noiseless_beta{b}"], ZZ[f"helios_beta{b}"], lw=0, marker="o", ms=2.6, color=COL_C[b],
            alpha=0.35 if b == 3.0 else 0.45, mec="none", zorder=2 if b == 3.0 else 3)
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
ax.set_xticks(np.arange(-1, 1.01, 0.5)); ax.set_yticks(np.arange(-1, 1.01, 0.5))
ax.set_xlabel(r"Noiseless $\langle Z_iZ_j\rangle_{\text{c}}$"); ax.set_ylabel(r"Helios-1 $\langle Z_iZ_j\rangle_{\text{c}}$")
ax.legend(handles=[Line2D([], [], lw=0, marker="o", ms=7, color=COL_C[b], label=f"$\\beta = {b:.1f}$") for b in (1.0, 3.0)],
          loc="upper left", bbox_to_anchor=(0.5, 1.0), frameon=False, labelcolor=INK2, handletextpad=0.3)

# upper inset: <X_i>, bars = shot noise.  Diamonds: a single spin in the transverse field h and its measured longitudinal field
# l_i = <Z_i sum_j J_ij Z_j>, <X> = h tanh(beta E) / E with E = sqrt(h^2 + l_i^2), for the three largest noiseless <X_i> at beta = 3.0
xin = ax.inset_axes([0.11, 0.605, 0.355, 0.355]); xin.set_zorder(7); xin.set_facecolor(SURF)
framed(xin)
xin.plot((-0.1, 0.8), (-0.1, 0.8), color=MUTED, ls="--", lw=0.9, zorder=1)
for b in (3.0, 1.0):
    x = XM[f"noiseless_beta{b}"].values
    xin.errorbar(x, XM[f"helios_beta{b}"], np.sqrt((1 - x ** 2) / X_SHOTS), color=COL_C[b], lw=0, elinewidth=0.6, marker="o", ms=3.2,
                 mec=SURF, mew=0.4, alpha=0.9, zorder=2 if b == 3.0 else 3)
xid, x_ss = XM["noiseless_beta3.0"].values, XM["single_spin_beta3.0"].values
top3 = np.argsort(-xid)[:3]
xin.plot(xid[top3], x_ss[top3], lw=0, marker="D", ms=3.6, color=INK, mec=SURF, mew=0.4, zorder=4)
xin.text(xid[top3].min() - 0.05, x_ss[top3].mean(), "single spin", color=INK, fontsize=8.5 * FS, ha="right", va="center")
xin.set_xlim(-0.1, 0.8); xin.set_ylim(-0.1, 0.8); xin.set_aspect("equal")
xin.set_xticks([0, 0.4, 0.8]); xin.set_yticks([0, 0.4, 0.8])
xin.tick_params(labelsize=9.5 * FS, colors=INK2, pad=1.5)
xin.set_xlabel(r"Noiseless $\langle X_i\rangle$", fontsize=10.5 * FS, labelpad=1)
xin.set_ylabel(r"Helios-1 $\langle X_i\rangle$", fontsize=10.5 * FS, labelpad=1)

# lower inset: rms connected correlation against graph distance (Helios-1: product of two halves of the shots, bootstrap errors)
din = ax.inset_axes([0.615, 0.085, 0.355, 0.33]); din.set_zorder(7); din.set_facecolor(SURF)
framed(din)
COL_D = {0.6: "#fe8e65", 1.0: "#f26e3b", 1.4: "#d95821", 1.8: "#bb4713", 3.0: "#9e3703"}
DS = np.array(sorted(RMS.graph_distance.unique()))
ends = []
for b, col in COL_D.items():
    r = RMS[np.isclose(RMS.beta, b)].sort_values("graph_distance")
    din.plot(DS, r.noiseless, color=col, lw=1.6, zorder=2)
    din.errorbar(DS, r.helios, r.helios_err, color=col, lw=0, elinewidth=1.0, marker="o", ms=4.5, mec=INK, mew=0.6, zorder=3)
    ends.append((b, r.noiseless.values[-1]))
ylab = [y for _, y in ends]
for i in range(1, len(ylab)):                                       # direct labels, pushed apart where the curves end close
    ylab[i] = max(ylab[i], ylab[i - 1] + 0.1)
for (b, _), y in zip(ends, ylab):
    din.text(DS[-1] + 0.2, y, f"${b:.1f}$", color=INK2, fontsize=8.5 * FS, va="center", ha="left")
din.text(DS[-1] + 0.2, ylab[-1] + 0.13, r"$\beta$", color=INK2, fontsize=8.5 * FS, va="bottom", ha="left")
din.set_xticks(DS); din.set_xlim(0.7, DS[-1] + 0.85); din.set_ylim(-0.03, 0.9); din.set_yticks([0, 0.4, 0.8])
din.tick_params(labelsize=9.5 * FS, colors=INK2, pad=1.5)
din.set_xlabel(r"graph distance $d$", fontsize=10.5 * FS, labelpad=1)
din.set_ylabel(r"rms $\langle Z_iZ_j\rangle_{\text{c}}$", fontsize=10.5 * FS, labelpad=2)

fig.tight_layout(w_pad=3.0)
panel_labels(fig, axs, 16 * FS)
fig.canvas.draw()                                                   # centre the "x" header over the column of slope values
bb = [t.get_window_extent() for t in slope_labels]
header.set_x(ins_b.transData.inverted().transform(((min(b.x0 for b in bb) + max(b.x1 for b in bb)) / 2, 0))[0])
cut_behind(axs[1], [ins_b], guides)
cut_behind(axs[2], [xin, din])
save(fig, "helios_transition", dpi=160)
