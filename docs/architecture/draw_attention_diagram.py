"""Draw one mapper block (graph transformer) beside one processor block (windowed transformer) to docs/attention_diagram.png."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facts_common import *  # noqa: E402,F401,F403  (the numbers of the model)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, axes = plt.subplots(1, 2, figsize=(21, 16))
SRC, DST, ATT, OUT, EDGE = "#dbe8f7", "#fbe3cf", "#e3e0f5", "#d8efd9", "#f7d9d9"


def box(ax, x, y, w, h, text, color, size=14, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1", fc=color, ec="#333333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight)


def arrow(ax, points, color="#333333", lw=1.6):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=20, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


for ax in axes:
    ax.set_xlim(0, 10); ax.set_ylim(0, 15); ax.axis("off")

# ── left: mapper block (encoder N320 -> O96; the decoder is the same with O96 -> N320) ──
ax = axes[0]
ax.text(5, 14.7, "Mapper block: graph transformer", ha="center", fontsize=20, fontweight="bold")
ax.text(5, 14.3, f"encoder: {GD} points j → {GH} node i  (decoder: {GH} → {GD})", ha="center", fontsize=14)
box(ax, 0.3, 12.9, 3.6, 0.9, f"source j ({GD} point)\nembedded weather input $x_j$", SRC, weight="bold")
box(ax, 6.1, 12.9, 3.6, 0.9, f"destination i ({GH} node)\nstate $y_i$ (node attributes)", DST, weight="bold")
box(ax, 3.6, 11.4, 2.8, 1.0, f"edge j -> i\nfixed: length, direction" + (f"\n+ {F['encoder']['trainable_edge_dim']} learned edge numbers" if F["encoder"].get("trainable_edge_dim") else "\n(no learned edge numbers)"), EDGE, size=12.5)
box(ax, 0.3, 11.5, 3.0, 0.7, "LayerNorm", SRC)
box(ax, 6.7, 11.5, 3.0, 0.7, "LayerNorm", DST)
box(ax, 0.1, 10.0, 1.7, 0.9, r"key $k_j$" "\n" r"$= W_K\,x_j$", SRC)
box(ax, 1.9, 10.0, 1.7, 0.9, r"value $v_j$" "\n" r"$= W_V\,x_j$", SRC)
box(ax, 3.9, 10.0, 2.2, 0.9, r"edge term" "\n" r"$e_{ij} = W_E\,\mathrm{edge}_{ij}$", EDGE)
box(ax, 6.3, 10.0, 1.7, 0.9, r"query $q_i$" "\n" r"$= W_Q\,y_i$", DST)
box(ax, 8.1, 10.0, 1.8, 0.9, r"self term" "\n" r"$r_i = W_S\,y_i$", DST)
box(ax, 0.6, 8.2, 7.0, 1.0, rf"score  $s_{{ij}} = q_i \cdot (k_j + e_{{ij}})\,/\,\sqrt{{{EDH}}}$" "\n(per head)", ATT)
box(ax, 0.6, 6.8, 7.0, 0.9, r"weight  $\alpha_{ij} = \mathrm{softmax}_j\,(s_{ij})$ over the sources of node i" "\n"
    f"(encoder: {ENC_EDGES}; decoder: {DEC_EDGES})\nthe weights add up to 1", ATT, size=13)
box(ax, 0.6, 5.4, 7.0, 0.9, f"message of each head ({EDH} numbers):\n" r"$m_i = \sum_j \alpha_{ij}\,(v_j + e_{ij})$", ATT)
box(ax, 0.6, 4.1, 9.2, 0.8, f"{EH} heads side by side ({D} numbers) + self term $r_i$\n→ projection $P$ ({D} × {D})", OUT)
box(ax, 0.6, 2.8, 9.2, 0.8, r"skip:  $y_i \leftarrow y_i + P\,(m_i + r_i)$", OUT, weight="bold")
box(ax, 0.6, 1.5, 9.2, 0.8, r"MLP:  $y_i \leftarrow y_i + \mathrm{MLP}(\mathrm{LN}(y_i))$", OUT, weight="bold")
ax.text(5.2, 0.6, "Only the edges of the graph are read: each node reads its own few sources.\n"
        "The edge term changes both the score (where to read) and the message (what is read).",
        ha="center", fontsize=14, style="italic")
arrow(ax, [(2.1, 12.85), (1.8, 12.25)]); arrow(ax, [(7.9, 12.85), (8.2, 12.25)])
arrow(ax, [(1.2, 11.45), (0.95, 10.95)]); arrow(ax, [(2.4, 11.45), (2.75, 10.95)])
arrow(ax, [(5.0, 11.35), (5.0, 10.95)])
arrow(ax, [(7.6, 11.45), (7.15, 10.95)]); arrow(ax, [(9.0, 11.45), (9.0, 10.95)])
arrow(ax, [(0.95, 9.95), (2.0, 9.25)]); arrow(ax, [(5.0, 9.95), (4.5, 9.25)]); arrow(ax, [(7.15, 9.95), (6.5, 9.25)])
arrow(ax, [(4.1, 8.15), (4.1, 7.75)]); arrow(ax, [(4.1, 6.75), (4.1, 6.35)])
arrow(ax, [(2.75, 9.95), (2.75, 9.6), (0.35, 9.6), (0.35, 5.85), (0.55, 5.85)])
arrow(ax, [(5.4, 9.95), (5.4, 9.6), (7.9, 9.6), (7.9, 5.85), (7.65, 5.85)], color="#b04040")
arrow(ax, [(4.1, 5.35), (4.1, 4.95)]); arrow(ax, [(9.0, 9.95), (9.0, 4.95)])
arrow(ax, [(5.2, 4.05), (5.2, 3.65)]); arrow(ax, [(5.2, 2.75), (5.2, 2.35)])

# ── right: processor block (sliding-window transformer on the O96 nodes) ──
ax = axes[1]
ax.text(5, 14.7, "Processor block: transformer with a sliding window", ha="center", fontsize=20, fontweight="bold")
ax.text(5, 14.3, f"the same set of nodes reads itself: {n(NH)} {GH} nodes, {PL} layers", ha="center", fontsize=14)
box(ax, 1.5, 12.9, 7.0, 0.9, f"every {GH} node n: state $x_n$ ({D} numbers)\nnode list ordered ring by ring, north to south",
    DST, weight="bold")
box(ax, 3.5, 11.5, 3.0, 0.7, "LayerNorm", DST)
box(ax, 0.6, 10.0, 2.6, 0.9, r"key  $k_j = W_K\,x_j$", DST)
box(ax, 3.7, 10.0, 2.6, 0.9, r"value  $v_j = W_V\,x_j$", DST)
box(ax, 6.8, 10.0, 2.6, 0.9, r"query  $q_i = W_Q\,x_i$", DST)
box(ax, 6.6, 11.3, 3.2, 0.95, "no edges, no edge term,\nno position input of its own:\nposition only through the state", EDGE, size=12)
box(ax, 0.6, 8.2, 8.8, 1.0, rf"score  $s_{{ij}} = q_i \cdot k_j\,/\,\sqrt{{{PDH}}}$" f"\nfor the nodes j in the window of i ({n(K)} nodes)", ATT)
box(ax, 0.6, 6.8, 8.8, 0.9, rf"weight  $\alpha_{{ij}} = \mathrm{{softmax}}_j\,(s_{{ij}})$ over the window $j \in [\,i - {F['processor']['window']},\ i + {F['processor']['window']}\,]$" "\n"
    f"({K} nodes: mostly i's own ring and the rings next to it)\nthe weights add up to 1", ATT, size=13)
box(ax, 0.6, 5.4, 8.8, 0.9, f"message of each head ({PDH} numbers):\n" r"$z_i = \sum_j \alpha_{ij}\,v_j$", ATT)
box(ax, 0.6, 4.1, 8.8, 0.8, f"{PH} heads side by side ({D} numbers), no self term\n→ projection $W_O$ ({D} × {D})", OUT)
box(ax, 0.6, 2.8, 8.8, 0.8, r"skip:  $x_i \leftarrow x_i + W_O\,z_i$", OUT, weight="bold")
box(ax, 0.6, 1.5, 8.8, 0.8, r"MLP:  $x_i \leftarrow x_i + \mathrm{MLP}(\mathrm{LN}(x_i))$", OUT, weight="bold")
ax.text(5, 0.6, f"Each node reads ~{K} neighbours in the node list, chosen only by content " r"($q_i \cdot k_j$).", ha="center", fontsize=14, style="italic")
arrow(ax, [(5, 12.85), (5, 12.25)])
arrow(ax, [(4.2, 11.45), (1.9, 10.95)]); arrow(ax, [(5.0, 11.45), (5.0, 10.95)]); arrow(ax, [(5.8, 11.45), (8.1, 10.95)])
arrow(ax, [(1.9, 9.95), (3.5, 9.25)]); arrow(ax, [(8.1, 9.95), (6.5, 9.25)])
arrow(ax, [(5, 8.15), (5, 7.75)]); arrow(ax, [(5, 6.75), (5, 6.35)])
arrow(ax, [(5.0, 9.95), (5.0, 9.6), (9.7, 9.6), (9.7, 5.85), (9.45, 5.85)])
arrow(ax, [(5, 5.35), (5, 4.95)]); arrow(ax, [(5, 4.05), (5, 3.65)]); arrow(ax, [(5, 2.75), (5, 2.35)])

fig.suptitle("AIFS attention: a mapper block (graph transformer) and a processor block (transformer); one head shown "
             "where it says 'per head'", fontsize=17, y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.98))
save(fig, "attention_diagram.png")
