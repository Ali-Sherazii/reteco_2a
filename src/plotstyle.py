"""Shared matplotlib style for the EDA PDF (print, light surface).

Categorical slots follow a validated colour-blind-safe order; only the first
three are used together so every pair stays distinguishable. Grids and axes are
recessive; titles and axis labels carry the explanation (no figure captions,
as the assignment asks).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"  # blue, orange, aqua
C4, C5 = "#eda100", "#4a3aa7"                  # yellow, violet (sparingly)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SURFACE = "#fcfcfb"
SEQ = "Blues"


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "figure.figsize": (8.27, 5.2),  # A4 width
    })


def new(title: str, xlabel: str, ylabel: str, figsize=None):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax