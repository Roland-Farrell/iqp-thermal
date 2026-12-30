"""One-spin log-negativity of the trained ansatz for the bimodal k = 3 model at N = 96 (Fig. 3 of the paper).

a) Map over the (h, 1/beta) plane: mean over spins and six disorder instances of the log-negativity between one spin and the
   rest.  Grey cells: no negativity detected.  Black staircase: boundary of the detected region.  Orange line: perturbative
   threshold h_*(beta) = 2 k^(1/4) sqrt(k-1) exp(-beta sqrt(k)).  Triangles: paramagnet to spin-glass boundary from PT-QMC
   (N = 48 and 96, 48 instances per size, 68% bootstrap intervals); the triangle on the left axis is the exact value at h = 0.
b) Cut at h = 0.3: the mixed state (filled circles) and the pure states of the ensemble (open circles).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from _common import AXIS, DATA, INK, INK2, MUTED, SURF, save, setup

K, HC = 3, 0.3                                                      # connectivity; field of the cut in b)
FS = 1.25 * 4 / 3
setup(FS)

# ---- data ----
cells = pd.read_csv(DATA / "negativity" / "map.csv")
FIELDS = sorted(cells.h.unique())
BETAS = np.array(sorted(cells.beta.unique()))
E = cells.pivot(index="h", columns="beta", values="logneg_bits").to_numpy()
detected = cells.pivot(index="h", columns="beta", values="detected").to_numpy().astype(bool)
# a cell with a detection but a zero mean in the map run is drawn in the below-scale colour, like the other faint cells
E = np.where(detected & (E == 0), 1e-30, E)
Ev = E[:, ::-1].T                                                    # rows: 1/beta ascending; columns: h

stairs = pd.read_csv(DATA / "negativity" / "staircase.csv").sort_values("h")
assert list(stairs.h) == FIELDS
cut = pd.read_csv(DATA / "negativity" / "cut_h0.3.csv").sort_values("beta")
T_CUT = float(stairs.T_boundary[np.isclose(stairs.h, HC)].iloc[0])  # no negativity detected above this temperature at h = 0.3
boundary = pd.read_csv(DATA / "negativity" / "phase_boundary.csv").dropna(subset=["T_x"]).sort_values("h")

T_exact = 1 / (np.sqrt(K) * np.arctanh(1 / np.sqrt(K - 1)))          # (k-1) tanh^2(beta_c |J|) = 1 with |J| = 1/sqrt(k)
ETA = 2 * K ** 0.25 * np.sqrt(K - 1)
T_star = lambda h: np.sqrt(K) / np.log(ETA / h)                      # h_*(beta) solved for the temperature

# cell edges: geometric midpoints in h, arithmetic midpoints in 1/beta
lh = np.log(FIELDS)
he = np.exp(np.r_[lh[0] - (lh[1] - lh[0]) / 2, (lh[1:] + lh[:-1]) / 2, lh[-1] + (lh[-1] - lh[-2]) / 2])
edges = lambda T: np.r_[T[0] - (T[1] - T[0]) / 2, (T[1:] + T[:-1]) / 2, T[-1] + (T[-1] - T[-2]) / 2]
te = edges(1 / BETAS[::-1])

# ---- style ----
ZERO = "#e9e8e2"                                                    # no negativity detected
CMAP = LinearSegmentedColormap.from_list("violet", ["#aba7f3", "#8d86ea", "#6250d6", "#4a3aa7", "#2f2580", "#1b1255"])
NORM = LogNorm(1e-5, 0.5)
ORANGE = "#eda100"
TRIANGLE, CAP, GUIDE_LW = 12.0, 7.0, 2.25                           # marker size, width of the bar caps, guide width (points)
NOSEAM = dict(edgecolors="face", linewidth=0.3)                     # cells overlap slightly: no hairline gaps between them in a PDF
HALO = [pe.Stroke(linewidth=3.2, foreground=SURF), pe.Normal()]
HALO_THIN = [pe.Stroke(linewidth=2.4, foreground=SURF), pe.Normal()]
RIM = [pe.Stroke(linewidth=4.4, foreground=INK), pe.Normal()]

FW, FH = 9.5, 11.75                                                 # layout in inches
fig = plt.figure(figsize=(FW, FH))
inch = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
AX0, AW = 1.235, 6.27
YA, HA, YB, HB = 5.45, 5.94, 0.95, 3.3

# ---- a) the map ----
ax = inch(AX0, YA, AW, HA)
cax = inch(7.79, YA, 0.285, HA)
grey = ListedColormap([ZERO])
ax.pcolormesh(he, te, np.ma.masked_where(Ev > 0, np.ones_like(Ev)), cmap=grey, shading="flat", zorder=0, **NOSEAM)
im = ax.pcolormesh(he, te, np.ma.masked_where(Ev <= 0, Ev), cmap=CMAP, norm=NORM, shading="flat", zorder=0, **NOSEAM)
# the h = 0.3 column has more temperatures (the cut of panel b), so it is drawn again with its own cell edges
i3 = FIELDS.index(HC)
E3 = cut.logneg_mixed_bits.values[::-1][:, None]
te3 = edges(1 / cut.beta.values[::-1])
ax.pcolormesh(he[i3:i3 + 2], te3, np.ma.masked_where(E3 > 0, np.ones_like(E3)), cmap=grey, shading="flat", zorder=0, **NOSEAM)
ax.pcolormesh(he[i3:i3 + 2], te3, np.ma.masked_where(E3 <= 0, E3), cmap=CMAP, norm=NORM, shading="flat", zorder=0, **NOSEAM)

sx, sy = [], []                                                     # staircase between the last undetected and the first detected row
for i, y in enumerate(stairs.T_boundary):
    sx += [he[i], he[i + 1]]; sy += [y, y]
ax.plot(sx, sy, color=INK, lw=2.0, zorder=2, solid_joinstyle="miter", path_effects=HALO)

hall = np.geomspace(he[0], he[-1], 400)
ax.plot(hall, T_star(hall), color=ORANGE, lw=2.4, zorder=2.5, path_effects=RIM, solid_capstyle="butt")

ax.plot(np.r_[he[0], boundary.h], np.r_[T_exact, boundary.T_x], color=INK, lw=GUIDE_LW, ls=(0, (4.0, 2.4)), zorder=3.6,
        path_effects=[pe.Stroke(linewidth=GUIDE_LW + 1.6, foreground=SURF), pe.Normal()])
for r in boundary.itertuples():
    ax.plot([r.h, r.h], [r.T16, r.T84], color=INK, lw=0.9, zorder=4.4, path_effects=HALO_THIN, marker="_", ms=CAP, mew=0.9, mec=INK)
    ax.plot(r.h, r.T_x, marker="^", ms=TRIANGLE, lw=0, zorder=4.5, mew=1.3, mfc=SURF, mec=INK)
ax.plot(he[0], T_exact, marker="^", ms=TRIANGLE, mfc=SURF, mec=INK, mew=1.3, lw=0, zorder=6, clip_on=False)

ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(he[0], he[-1]); ax.set_ylim(te[0], 2.7)
ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1])); ax.xaxis.set_major_formatter(FixedFormatter(["$0.01$", "$0.1$", "$1$"]))
ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2]))
ax.yaxis.set_major_formatter(FixedFormatter(["$0.1$", "$0.2$", "$0.5$", "$1$", "$2$"]))
for axis in (ax.xaxis, ax.yaxis):
    axis.set_minor_locator(NullLocator())
ax.set_xlabel(r"$h$"); ax.set_ylabel(r"$1/\beta$")
for s in ax.spines.values():
    s.set_color(AXIS)

cb = fig.colorbar(im, cax=cax, extend="min")
cb.solids.set(rasterized=False, edgecolor="face", linewidth=NOSEAM["linewidth"])
for p in getattr(cb, "_extend_patches", []):                        # the below-scale arrow overlaps the bar: no hairline where they meet
    p.set(edgecolor=p.get_facecolor(), linewidth=2 * NOSEAM["linewidth"], zorder=cb.solids.get_zorder() + 0.1)
cb.set_label(r"$E_{{\cal N}_1}$", fontsize=13 * FS)
cb.ax.tick_params(labelsize=11 * FS); cb.outline.set_edgecolor(AXIS)

handles = [Line2D([], [], color=INK, lw=GUIDE_LW, ls=(0, (1.6, 1.0)), marker="^", ms=TRIANGLE, mfc=SURF, mec=INK, mew=1.3, label="phase boundary"),
           Line2D([], [], color=ORANGE, lw=2.4, path_effects=RIM, label=r"$h_*(\beta)$"),
           Patch(facecolor=ZERO, edgecolor=AXIS, label="No negativity")]
leg = ax.legend(handles=handles, loc="upper left", ncol=1, frameon=True, fancybox=False, fontsize=11.5 * FS,
                handlelength=1.6, handletextpad=0.5, labelspacing=0.35, borderpad=0.5, borderaxespad=0.6)
leg.get_frame().set(facecolor=SURF, edgecolor=AXIS, linewidth=0.8, alpha=0.92); leg.set_zorder(10)

# ---- b) the cut at h = 0.3 ----
bx = inch(AX0, YB, AW, HB)
T_LO, T_HI, E_MIN = 0.25, 1.3, 1e-10
T = 1 / cut.beta.values
bx.axvspan(T_CUT, T_HI, color=ZERO, lw=0, zorder=0)
bx.axvline(T_CUT, color=INK, lw=2.0, zorder=1)
bx.plot(T, cut.logneg_pure_bits, color=MUTED, lw=2.2, zorder=2.8)
bx.scatter(T, cut.logneg_pure_bits, s=8.5 ** 2, marker="o", facecolors=SURF, edgecolors=CMAP(NORM(cut.logneg_pure_bits.values)),
           linewidths=2.4, zorder=3)
m = cut.logneg_mixed_bits.values > 0
Em = cut.logneg_mixed_bits.values[m]
bx.plot(T[m], Em, color=INK2, lw=2.2, zorder=3.8)
bx.scatter(T[m], Em, s=9.5 ** 2, marker="o", c=Em, cmap=CMAP, norm=NORM, edgecolors=INK2, linewidths=1.0, zorder=4)
bx.set_yscale("log"); bx.set_xlim(T_LO, T_HI); bx.set_ylim(E_MIN, 1)
xt = [0.25, 0.5, 0.75, 1, 1.25]
bx.xaxis.set_major_locator(FixedLocator(xt)); bx.xaxis.set_major_formatter(FixedFormatter([rf"${t:g}$" for t in xt]))
yt = [-10, -8, -6, -4, -2]
bx.yaxis.set_major_locator(FixedLocator([10.0 ** e for e in yt] + [1]))
bx.yaxis.set_major_formatter(FixedFormatter([rf"$10^{{{e}}}$" for e in yt] + ["$1$"]))
for axis in (bx.xaxis, bx.yaxis):
    axis.set_minor_locator(NullLocator())
bx.set_xlabel(r"$1/\beta$"); bx.set_ylabel(r"$E_{{\cal N}_1}$", labelpad=12)
for s in bx.spines.values():
    s.set_color(AXIS)
FT = 11.5 * FS
bx.text(0.035, 0.06, rf"$h={HC:g}$", transform=bx.transAxes, fontsize=FT, ha="left", va="bottom", color=INK)
bx.text(0.66, 0.3, r"pure states $U|z\rangle$", fontsize=FT, ha="center", va="center", color=INK, zorder=5)
bx.text(0.79, 4e-4, r"mixed state $\rho$", fontsize=FT, ha="right", va="center", color=INK, zorder=5)
bx.text((T_CUT + T_HI) / 2, 4e-6, "No\nnegativity", fontsize=FT, ha="center", va="center", color=INK2, zorder=5)

for axes, lab in ((ax, "a)"), (bx, "b)")):
    fig.text(0.0, axes.get_position().y1, lab, fontsize=15 * FS, ha="left", va="top")
save(fig, "negativity")
