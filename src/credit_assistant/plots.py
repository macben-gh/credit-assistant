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


def architecture(path_name: str = "fig1_architecture.png"):
    """Figure 1: the agent's perceive, reason, act architecture (drawn from code)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.6, 3.0), constrained_layout=True)
    ax.set_xlim(0, 100); ax.set_ylim(-1, 47); ax.axis("off")

    def box(x, y, w, h, title, body, edge=SERIES[0]):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="white", ec=edge, lw=1.3))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=8, weight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6.8, color=TEXT2, linespacing=1.25)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=TEXT2))

    box(0.5, 17, 15, 13, "Application", "20 attributes\n(code-book)", edge=TEXT2)
    box(20, 17, 17, 13, "Perceive", "validate schema\nand ranges (G2);\ninvalid: abstain")
    box(42, 33, 24, 13, "Reason: rules", "Horn clauses,\nforward chaining")
    box(42, 17, 24, 13, "Reason: risk", "pipeline, model,\nscore vs threshold")
    box(42, 1, 24, 13, "Reason: search", "A* counterfactual,\nprotected frozen (G3)")
    box(71, 17, 28, 13, "Act", "APPROVE or\nREFER-TO-HUMAN (G1, G4);\nexplanation; audit log")
    box(71, 1, 28, 12, "Human reviewer", "decides every referral", edge=SERIES[1])
    arrow((15.8, 23.5), (19.7, 23.5))
    arrow((37.3, 27), (41.7, 37)); arrow((37.3, 23.5), (41.7, 23.5))
    arrow((54, 16.7), (54, 14.3))
    arrow((66.3, 39), (70.7, 28)); arrow((66.3, 23.5), (70.7, 23.5)); arrow((66.3, 7), (70.7, 19))
    arrow((85, 16.7), (85, 13.3))
    return save(fig, path_name)
