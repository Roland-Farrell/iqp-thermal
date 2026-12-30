"""Style and small helpers shared by the figure scripts."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"

# white (marker faces and rims), text, secondary text, muted lines, grid, axes
SURF, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def setup(scale=1.0):
    """Text set with LaTeX on a transparent background; `scale` multiplies every font size."""
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 13 * scale, "axes.labelsize": 15 * scale, "legend.fontsize": 12 * scale,
        "xtick.labelsize": 12 * scale, "ytick.labelsize": 12 * scale,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none"})


def chrome(ax):
    """Light grid, no top and right spines."""
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def framed(ax):
    """Inset style: light grid and a thin frame."""
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(AXIS)


def cut_behind(ax, insets, extra=()):
    """Stop the grid lines of `ax` (and the artists in `extra`) at the frames of its insets.

    With a transparent background the inset faces are see-through, so the main grid would show inside them.  The lines are
    clipped to the axes rectangle minus the inset rectangles.  Call after a draw, when the inset positions are final."""
    M, L, C = MPath.MOVETO, MPath.LINETO, MPath.CLOSEPOLY
    verts = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    codes = [M, L, L, L, C]
    inv = ax.transAxes.inverted()
    for inset in insets:
        (x0, y0), (x1, y1) = inv.transform(inset.get_window_extent().get_points())
        verts += [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]      # wound the other way round: a hole
        codes += [M, L, L, L, C]
    path = MPath(verts, codes)
    for artist in list(ax.get_xgridlines()) + list(ax.get_ygridlines()) + list(extra):
        artist.set_clip_path(path, transform=ax.transAxes)


def panel_labels(fig, axs, size):
    """a), b), c) above each panel, centred on its y-axis label and level with the top of the axes."""
    fig.canvas.draw()
    for ax, s in zip(axs, "abc"):
        bb = ax.yaxis.label.get_window_extent()
        xc = ax.transAxes.inverted().transform(((bb.x0 + bb.x1) / 2, 0))[0]
        ax.text(xc, 1.0, f"{s})", transform=ax.transAxes, fontsize=size, va="top", ha="center", color=INK)


def save(fig, stem, dpi=200, pad=0.05):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{stem}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=pad, transparent=True)
    print(f"written {FIGURES.name}/{stem}.pdf and .png")
