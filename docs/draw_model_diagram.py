"""Draw the AIFS Single forward pass (inputs, outputs, skip connections) to docs/aifs_model_diagram.png."""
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

box(2.6, 13.6, 5.8, 0.9, "INPUT  x\n103 variables at T − 6 h and T, on N320 points", "#eeeeee", weight="bold")
box(1.2, 11.9, 5.2, 0.9, "N320 input: [T − 6 h | T | 12 node attributes]\n218 columns", "#eeeeee")
box(6.9, 11.9, 2.4, 0.9, "O96 node attributes\n12 columns", "#eeeeee")
box(2.4, 9.4, 5.4, 1.7, "ENCODER  (N320 → O96)\nquery: O96 node;  key, value: N320 points\n"
    "m = sum of weights × (v + e)\noutput = projection + skip + MLP", "#fbe3cf", size=10.5)
box(2.4, 6.6, 5.2, 1.6, "PROCESSOR  (16 layers, on O96)\nin each layer:  state = state + attention\n"
    "                       state = state + MLP\noutput = lat0 + all 16 updates", "#dcdcf5", size=10.5)
box(3.3, 5.3, 3.4, 0.6, "processor output + lat0   [O96, 1024]", "#ffffff", size=10)
box(2.4, 2.6, 5.4, 2.0, "DECODER  (O96 → N320)\nt = embedding of the N320 input\nquery: from t;  key, value: 3 nearest O96 nodes\n"
    "m = sum of weights × (v + e)\no = projection(m + self term) + t\ny = output layer(MLP(o) + o)", "#d8efd9", size=10.5)
box(3.3, 0.6, 3.4, 0.9, "F = y + x at T\nforecast at T + 6 h", "#eeeeee", weight="bold")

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
ax.text(0.85, 7.6, "LOCAL PATH\nN320 input,\nunchanged", color=LOCAL, fontsize=10, va="center", fontweight="bold")
arrow([(8.45, 14.05), (12.3, 14.05), (12.3, 1.05), (6.75, 1.05)], MODEL, 2.4)
ax.text(12.45, 7.6, "MODEL SKIP\nx at T (prognostic\nvariables only)", color=MODEL, fontsize=10.5, va="center", fontweight="bold")

ax.text(5.15, 9.05, "lat0  [O96, 1024]", ha="left", va="center", fontsize=10, fontstyle="italic", color="#333333")
ax.text(5.15, 2.05, "y: the predicted change", fontsize=10, fontstyle="italic", color="#333333")
ax.text(7, 14.8, "AIFS Single: the normal forward pass", ha="center", fontsize=15, fontweight="bold")
fig.savefig(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "aifs_model_diagram.png"), dpi=130, bbox_inches="tight", facecolor="white")
