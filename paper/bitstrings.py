"""Glassy order in z-basis bitstrings of the N = 96 instance at beta = 0.6, 1.4 and 3.0.

    python bitstrings.py                  400 shots per temperature measured on Helios-1 (Fig. 5 of the paper)
    python bitstrings.py --source ptqmc   400 PT-QMC samples of the exact Gibbs state per temperature (appendix figure)

a) Each plane is one bitstring, its 96 bits on a 12 x 8 grid in qubit order.  The bottom plane is a reference bitstring shown as
   raw spins; the seven planes above are other bitstrings, coloured by whether each spin agrees with the reference.
b) Distribution P(q) of the overlap q between all distinct pairs of bitstrings.
c) Every bitstring projected on the two leading eigenvectors of the covariance matrix of the same bitstrings.
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyArrowPatch, Patch, Polygon

from _common import DATA, GRID, INK, INK2, SURF, framed, save, setup

args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
args.add_argument("--source", choices=("helios", "ptqmc"), default="helios")
SOURCE = args.parse_args().source
FILE, WORD = {"helios": (DATA / "helios" / "n96_bitstrings.npz", "shot"), "ptqmc": (DATA / "ptqmc" / "n96_samples.npz", "sample")}[SOURCE]
SPINS = np.load(FILE)

N, BETAS = 96, (0.6, 1.4, 3.0)
NX, NY = 12, 8                                                      # bit i -> column i % NX, depth row i // NX
LAYERS = 8                                                          # the reference and seven others
A, B, DZ = 0.55, 0.42, 2.75                                         # shear, depth squash, plane spacing (cell units)
TOL_REF, TOL_SHOWN = 0.02, 0.05


def pick(s):
    """Reference bitstring and the LAYERS - 1 drawn above it: random draws with seed 0, 1, 2, ..., keeping the first that is
    typical.  Typical means that the mean |q| of the reference with all others is within TOL_REF of the mean over all pairs, and
    that of the bitstrings shown within TOL_SHOWN.  The rule is fixed in advance, so nothing is chosen by eye."""
    Q = np.abs(s @ s.T) / N; np.fill_diagonal(Q, np.nan); typical = np.nanmean(Q)
    for seed in range(1000):
        idx = np.random.default_rng(seed).permutation(len(s))[:LAYERS]
        if abs(np.nanmean(Q[idx[0]]) - typical) <= TOL_REF and abs(Q[idx[0], idx[1:]].mean() - typical) <= TOL_SHOWN:
            return idx[0], idx[1:]


def proj(x, y, z):
    return x + A * y, B * y + DZ * z


def plane_cells(z, x0=0.0):
    """Corner polygons of the NX x NY cells of the plane at layer z, shifted right by x0."""
    polys = []
    for i in range(N):
        cx, cy = i % NX, i // NX
        polys.append([(px + x0, py) for px, py in (proj(cx + dx, cy + dy, z) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)))])
    return polys


def pair_q(s):
    """Overlaps q of all distinct pairs of bitstrings."""
    a, b = np.triu_indices(len(s), 1)
    return ((s @ s.T) / N)[a, b]


setup(1.0)
AGREE, DISAGREE = "#e4e1f7", "#6250d6"                              # other bitstrings: same as / flipped against the reference
UP, DOWN = "#4a4945", "#dcdbd4"                                     # reference: s_i = +1 / -1
COL = {0.6: "#fe8e65", 1.4: "#d95821", 3.0: "#9e3703"}
FS = 1.0

# ---- layout in inches: c) sets the row height, b) spans the same height, a) is centred in the row ----
R = 0.07                                                            # inches per plane-cell unit
GAP = 4.07                                                          # cell units between neighbouring stacks
WST, TOP = NX + A * NY, DZ * (LAYERS - 1) + B * NY                  # width and height of one stack (cell units)
STEP = WST + GAP
TTOP = TOP + 0.9 + 0.8 * 14 * FS / 72 / R                           # top of the beta titles
XA, YA = (-5.5, 2 * STEP + WST + 0.3), (-0.4, TTOP + 0.1)
KEY, LEFT, GB, WB, GC, HG = 0.52, 0.05, 0.72, 2.6, 0.58, 0.03
HC, YB0, YC0 = 0.70, 0.46, 0.35
wa, ha = (XA[1] - XA[0]) * R, (YA[1] - YA[0]) * R
wc = 2.12 / 1.44 * HC; y_top = YC0 + 3 * HC + 2 * HG; hb = y_top - YB0
ya0 = KEY + (y_top - KEY - ha) / 2
W, H = LEFT + wa + GB + WB + GC + wc + 0.05, y_top + 0.05
fig = plt.figure(figsize=(W, H))
rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
ax = fig.add_axes(rect(LEFT, ya0, wa, ha)); ax.axis("off"); ax.set_xlim(*XA); ax.set_ylim(*YA)
bx = fig.add_axes(rect(LEFT + wa + GB, YB0, WB, hb))
cxs = [fig.add_axes(rect(LEFT + wa + GB + WB + GC, y_top - (k + 1) * HC - k * HG, wc, HC)) for k in range(3)]
edges = np.arange(-1 - 1 / N, 1 + 1 / N + 1e-9, 2 / N)              # one bin per allowed value of q

for k, beta in enumerate(BETAS):
    sb = SPINS[f"spins_beta{beta}"].astype(float); x0 = k * STEP

    # ---- a) stacked bitstrings ----
    r_ref, r_up = pick(sb); ref = sb[r_ref]; shown = np.vstack([ref, sb[r_up]])
    for z, s in enumerate(shown):                                   # bottom plane first; upper planes are drawn on top
        face = np.where(s > 0, UP, DOWN) if z == 0 else np.where(s * ref > 0, AGREE, DISAGREE)
        ax.add_collection(PolyCollection(plane_cells(z, x0), facecolors=face, edgecolors=SURF, linewidths=0.3, zorder=2 * z))
        ax.add_patch(Polygon([(px + x0, py) for px, py in (proj(0, 0, z), proj(NX, 0, z), proj(NX, NY, z), proj(0, NY, z))],
                             closed=True, fill=False, edgecolor=INK, lw=0.9, zorder=2 * z + 1))
    xt, yt = proj(NX / 2, NY, LAYERS - 1)
    ax.text(xt + x0, yt + 0.9, f"$\\beta = {beta}$", fontsize=14 * FS, color=COL[beta], ha="center", va="bottom")

    # ---- b) overlap distribution ----
    q = pair_q(sb)
    hist, _ = np.histogram(q, bins=edges, density=True)
    bx.stairs(hist, edges, fill=True, color=COL[beta], alpha=0.22, lw=0)
    bx.stairs(hist, edges, color=COL[beta], lw=1.6)
    print(f"beta = {beta}: Binder ratio of P(q) = {0.5 * (3 - np.mean(q ** 4) / np.mean(q ** 2) ** 2):.3f}")

    # ---- c) leading principal components, normalized so that s.v lies in [-1, 1] ----
    cx = cxs[k]
    framed(cx)
    V = np.linalg.eigh(np.cov(sb, rowvar=False))[1][:, ::-1][:, :2] / np.sqrt(N)
    V[:, 0] *= -np.sign(ref @ V[:, 0]); V[:, 1] *= np.sign(V[np.argmax(np.abs(V[:, 1])), 1])   # sign convention: reference on -v1
    xy = sb @ V
    cx.scatter(xy[:, 0], xy[:, 1], s=2.5, color=COL[beta], alpha=0.6, lw=0, zorder=3)
    if beta == max(BETAS):                                          # name the four clusters: A, B and their global flips
        f = np.sign(xy[:, 0]); fy = xy[:, 1] * f
        inB = fy < 0 if np.mean(fy < 0) < 0.5 else fy > 0           # B is the smaller of the two states
        for lab, sel in ((r"$A$", (f < 0) & ~inB), (r"$B$", (f < 0) & inB), (r"$\bar A$", (f > 0) & ~inB), (r"$\bar B$", (f > 0) & inB)):
            mx, my = np.median(xy[sel], 0)
            cx.text(mx - 0.45 * np.sign(mx), my, lab, fontsize=9 * FS, color=INK, ha="center", va="center", zorder=6)
    cx.set_xlim(-1.06, 1.06); cx.set_ylim(-0.72, 0.72)
    cx.set_xticks([-1, 0, 1]); cx.set_yticks([-0.5, 0.5])
    cx.tick_params(labelsize=8 * FS, colors=INK2, pad=1.0, length=2, labelbottom=(k == 2))
    if k == 1:
        cx.set_ylabel(r"$\mathbf{s}\cdot\mathbf{v}_2$", fontsize=11 * FS, labelpad=1)
    if k == 2:
        cx.set_xlabel(r"$\mathbf{s}\cdot\mathbf{v}_1$", fontsize=11 * FS, labelpad=1)

# a) arrow and colour key
xa, ya_lo = proj(-1.4, 0, 0); _, ya_hi = proj(-1.4, NY, LAYERS - 1)
ax.add_patch(FancyArrowPatch((xa, ya_lo), (xa, ya_hi), arrowstyle="-|>", mutation_scale=18, lw=1.4, color=INK))
ds = ax.text(xa - 0.9, (ya_lo + ya_hi) / 2, f"different {WORD}s", rotation=90, ha="right", va="center", fontsize=11.5 * FS, color=INK)
head = lambda s: Patch(visible=False, label=s)                      # group title inside the key (no swatch)
key = [head(f"reference {WORD} (bottom):"), head(f"other {WORD}s:"),
       Patch(facecolor=UP, edgecolor=INK, lw=0.6, label=r"$s_i = +1$"),
       Patch(facecolor=AGREE, edgecolor=INK, lw=0.6, label="same as reference"),
       Patch(facecolor=DOWN, edgecolor=INK, lw=0.6, label=r"$s_i = -1$"),
       Patch(facecolor=DISAGREE, edgecolor=INK, lw=0.6, label="flipped")]
ax.legend(handles=key, loc="upper center", ncol=3, frameon=False, fontsize=10.5 * FS, labelcolor=INK2,
          handlelength=1.1, handleheight=0.9, handletextpad=0.4, columnspacing=1.2, labelspacing=0.35,
          bbox_to_anchor=(STEP + WST / 2, -0.5), bbox_transform=ax.transData)

bx.grid(True, color=GRID, lw=0.6); bx.set_axisbelow(True)
for sp in ("top", "right"):
    bx.spines[sp].set_visible(False)
bx.set_xlim(-1.05, 1.05); bx.set_ylim(0, 3.6); bx.set_xticks([-1, -0.5, 0, 0.5, 1]); bx.set_yticks([0, 1, 2, 3])
bx.set_xlabel(r"$q$", labelpad=1); bx.set_ylabel(r"$P(q)$", labelpad=5)

fig.canvas.draw()                                                   # centre the key under panel a)
leg = ax.get_legend(); inv = ax.transData.inverted()
x_left = inv.transform((ds.get_window_extent().x0, 0))[0]; x_right = 2 * STEP + WST
lb = leg.get_window_extent(); lx0, lx1 = inv.transform((lb.x0, 0))[0], inv.transform((lb.x1, 0))[0]
leg.set_bbox_to_anchor((STEP + WST / 2 + (x_left + x_right) / 2 - (lx0 + lx1) / 2, -0.5), transform=ax.transData)
fig.canvas.draw()                                                   # panel labels above the arrow label, P(q) and s.v2
for lab, art in (("a)", ds), ("b)", bx.yaxis.label), ("c)", cxs[1].yaxis.label)):
    bb = art.get_window_extent()
    fig.text((bb.x0 + bb.x1) / 2 / fig.bbox.width, y_top / H, lab, fontsize=15 * FS, va="top", ha="center", color=INK)
save(fig, f"{SOURCE}_bitstrings", dpi=160)
