"""Shared figure style: 300 dpi PNG for the Word report.

Colours are the first three categorical slots of a colour-blind-validated palette
(blue, orange, aqua), used in fixed order; text stays in neutral inks; grid and axes
are recessive. Every multi-series figure has a legend and direct end labels.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

SERIES = ("#257de0", "#f47230", "#00b894")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def new(figsize=(6.0, 3.4)):
    return plt.subplots(figsize=figsize, constrained_layout=True)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=TEXT)
    ax.plot([x], [y], "o", ms=4, color=color)


def save(fig, name: str):
    path = config.FIGURES / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
