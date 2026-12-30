"""The star geometry used to compute the one-spin negativity, for k = 3 (appendix figure of the paper).  A schematic: no data.

a) Spin i (dark), its three neighbours (light) and the input rotations kept on the star (boxes).  Outer spins (grey) and their
   gates drop out of the reduction.
b) The three R_ZZ gates that act on spin i (ovals).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Rectangle

from _common import INK, MUTED, save, setup

setup(9 / 13)                                                       # 9 pt text: the figure is half a column wide
VIO_DARK, VIO_LIGHT, GATE, GATE_TXT = "#2f2580", "#8d86ea", "#eda100", "#7a5300"
polar = lambda r, a: np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a))])

ANGLES = [90, 210, 330]
nbrs = [polar(1.0, a) for a in ANGLES]
outer = [(n, nbrs[n] + polar(0.85, a + d)) for n, a in enumerate(ANGLES) for d in (-40, 40)]
SX, SY0, SY1, SC = 1.85, -1.5, 1.8, 0.45                            # window in graph units and inches per unit
SW, SH = 2 * SX * SC, (SY1 - SY0) * SC


def star(ax):
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-SX, SX); ax.set_ylim(SY0, SY1)
    for n, p in outer:
        ax.plot([nbrs[n][0], p[0]], [nbrs[n][1], p[1]], color=MUTED, lw=1.0, zorder=1)
        ax.add_patch(Circle(p, 0.075, fc=MUTED, ec="none", zorder=3))
    for q in nbrs:
        ax.plot([0, q[0]], [0, q[1]], color=INK, lw=1.2, zorder=1)
        ax.add_patch(Circle(q, 0.09, fc=VIO_LIGHT, ec=VIO_DARK, lw=0.8, zorder=4))
    ax.add_patch(Circle((0, 0), 0.1, fc=VIO_DARK, ec=VIO_DARK, lw=0.8, zorder=4))


GAP = 0.3 * SW
FW, FH = 2 * SW + GAP, SH
fig = plt.figure(figsize=(FW, FH))
XB = (SW + GAP) / FW
axa = fig.add_axes([0, 0, SW / FW, 1]); axb = fig.add_axes([XB, 0, SW / FW, 1])

# a) the star and its input rotations
star(axa)
for p in [np.zeros(2)] + nbrs:
    axa.add_patch(Rectangle(p - 0.21, 0.42, 0.42, fc="none", ec=VIO_DARK, lw=1.0, zorder=3))
axa.add_patch(Circle((0, 0), 1.42, fill=False, ec=VIO_DARK, lw=0.9, ls=(0, (4, 3)), zorder=0.5))
axa.text(0.26, 0.2, r"$i$", fontsize=10, ha="left", va="bottom", color=INK)
axa.text(0.27, 1.0, r"$W_{\rm 1q}$", fontsize=9, ha="left", va="center", color=VIO_DARK)
s = polar(1.5, 25); axa.text(s[0], s[1], r"$S_i$", fontsize=10, ha="left", va="bottom", color=VIO_DARK)

# b) the R_ZZ gates on spin i
star(axb)
for a, q in zip(ANGLES, nbrs):
    axb.add_patch(Ellipse(q / 2, 1.55, 0.5, angle=a, fc=GATE, alpha=0.18, ec="none", zorder=0.6))
    axb.add_patch(Ellipse(q / 2, 1.55, 0.5, angle=a, fill=False, ec=GATE, lw=1.3, zorder=2))
axb.text(0.3, 0.68, r"$R_{ZZ}$", fontsize=9, ha="left", va="center", color=GATE_TXT)

for x, lab in ((0.0, "a)"), (XB, "b)")):
    fig.text(x, 1.0, lab, fontsize=10, ha="left", va="top")
save(fig, "star_geometry", dpi=300, pad=0.02)
