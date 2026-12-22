"""Draw the AIFS Single forward pass (inputs, outputs, skip connections) to docs/aifs_model_diagram.png."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facts_common import *  # noqa: E402,F401,F403  (the numbers of the model)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(14, 15))
ax.set_xlim(0, 14)
ax.set_ylim(0, 15)
ax.axis("off")


def box(x, y, w, h, text, color, size=11, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1", fc=color, ec="#333333", lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight)


def arrow(points, color="#333333", lw=1.8, style="-"):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=style, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, ls=style,
                                 shrinkA=0, shrinkB=0))


NORMAL, LOCAL, LATENT, MODEL = "#333333", "#2a7f3f", "#c9561a", "#2b5fb0"

box(2.6, 13.6, 5.8, 0.9, f"INPUT  x\n{V} variables at T − 6 h and T, on {GD} points", "#eeeeee", weight="bold")
box(1.2, 11.9, 5.2, 0.9, f"{GD} input: [T − 6 h | T | {AD} node attributes]\n{NCOL} columns", "#eeeeee")
box(6.9, 11.9, 2.4, 0.9, f"{GH} node attributes\n{AH} columns", "#eeeeee")
box(2.4, 9.4, 5.4, 1.7, f"ENCODER  ({GD} → {GH})\nquery: {GH} node;  key, value: {GD} points\n"
    r"$m_i = \sum_j \alpha_{ij}\,(v_j + e_{ij})$" "\noutput = projection + skip + MLP", "#fbe3cf", size=10.5)
box(2.4, 6.6, 5.2, 1.6, f"PROCESSOR  ({PL} layers, on {GH})\nin each layer:  state = state + attention\n"
    f"                       state = state + MLP\noutput = lat0 + all {PL} updates", "#dcdcf5", size=10.5)
box(3.3, 5.3, 3.4, 0.6, f"processor output + lat0   [{GH}, {D}]", "#ffffff", size=10)
box(2.4, 2.6, 5.4, 2.0, f"DECODER  ({GH} → {GD})\nt = embedding of the {GD} input\nquery: from t;  key, value: {DEC_EDGES} nearest {GH} nodes\n"
    r"$m_i = \sum_j \alpha_{ij}\,(v_j + e_{ij})$" "\n" r"$o = P\,(m + r) + t$" "\n" r"$y = \mathrm{out}(\mathrm{MLP}(o) + o)$", "#d8efd9", size=10.5)
box(3.3, 0.6, 3.4, 0.9, r"$F = y + x_T$" "\nforecast at T + 6 h", "#eeeeee", weight="bold")

arrow([(4.2, 13.55), (3.8, 12.9)])
arrow([(3.8, 11.85), (3.8, 11.15)])
arrow([(8.1, 11.85), (6.8, 11.15)])
arrow([(5.0, 9.35), (5.0, 8.25)])
arrow([(5.0, 6.55), (5.0, 5.95)])
arrow([(5.0, 5.25), (5.0, 4.65)])
arrow([(5.0, 2.55), (5.0, 1.55)])

# skips
arrow([(5.0, 8.8), (8.8, 8.8), (8.8, 5.6), (6.75, 5.6)], LATENT, 2.4)
ax.text(8.95, 7.2, "LATENT SKIP\nlat0 (encoder output)\ngoes past the processor", color=LATENT, fontsize=10.5, va="center", fontweight="bold")
arrow([(1.15, 12.35), (0.7, 12.35), (0.7, 3.6), (2.35, 3.6)], LOCAL, 2.4)
ax.text(0.85, 7.6, f"LOCAL PATH\n{GD} input,\nunchanged", color=LOCAL, fontsize=10, va="center", fontweight="bold")
arrow([(8.45, 14.05), (12.3, 14.05), (12.3, 1.05), (6.75, 1.05)], MODEL, 2.4)
ax.text(12.45, 7.6, "MODEL SKIP\nx at T (prognostic\nvariables only)", color=MODEL, fontsize=10.5, va="center", fontweight="bold")

ax.text(5.15, 9.05, f"lat0  [{GH}, {D}]", ha="left", va="center", fontsize=10, fontstyle="italic", color="#333333")
ax.text(5.15, 2.05, "y: the predicted change", fontsize=10, fontstyle="italic", color="#333333")
ax.text(7, 14.8, f"{NAME}: the normal forward pass", ha="center", fontsize=15, fontweight="bold")
save(fig, "model_diagram.png", dpi=130)
