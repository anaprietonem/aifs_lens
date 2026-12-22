"""Draw the update part of the encoder and decoder blocks (messages, self term, skip, MLP) to docs/update_diagram.png."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facts_common import *  # noqa: E402,F401,F403  (the numbers of the model)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SRC, DST, ATT, SELF, SKIP, MLPC, OUT = "#dbe8f7", "#fbe3cf", "#e3e0f5", "#fde9a6", "#d9d9d9", "#e5d4ef", "#d8efd9"


def box(ax, x, y, w, h, text, color, size=13, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1", fc=color, ec="#333333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight)


def arrow(ax, points, color="#333333", lw=1.8):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=20, color=color, lw=lw, shrinkA=0, shrinkB=0))


def column(ax, title, sub, src_txt, dst_txt, n_src, out_txt, extra=None, decoder=False):
    msg = r"message (one per head)" "\n" r"$m_i = \sum_j \alpha_{ij}\,(v_j + e_{ij})$" "\n" if decoder else r"messages, one per head" "\n" r"$m_i = \sum_j \alpha_{ij}\,(v_j + e_{ij})$" "\n"
    selft = r"self term" "\n" r"$r_i = W_S\,\mathrm{LN}(t_i)$" "\n(from the point embedding)" if decoder else r"self term" "\n" r"$r_i = W_S\,\mathrm{LN}(t_i)$" "\n(node i's own input)"
    mlpt = r"MLP update  =  $\mathrm{MLP}(\mathrm{LN}(y_i))$"
    skipt = r"skip $t_i$" "\n(point\nembedding)" if decoder else r"skip $t_i$" "\n(node i's\nembedding)"
    yskip = r"+ $y_i$ (skip)"
    ax.set_xlim(-0.6, 11.2); ax.set_ylim(0, 12); ax.axis("off")
    ax.text(5, 11.7, title, ha="center", fontsize=18, fontweight="bold")
    ax.text(5, 11.3, sub, ha="center", fontsize=13)
    box(ax, 0.3, 9.9, 3.8, 0.9, src_txt, SRC, weight="bold")
    box(ax, 5.6, 9.9, 4.1, 0.9, dst_txt, DST, size=12, weight="bold")
    box(ax, 0.3, 8.1, 5.0, 1.1, msg + n_src, ATT, size=12)
    ax.text(3.0, 7.62, r"split: value part ($\alpha$ fixed)" "\n" r"+ weight part ($\alpha$ changes)" if decoder else r"split: values path ($\alpha$ fixed)" "\n" r"+ weights path ($\alpha$ changes)",
            ha="left", fontsize=12, style="italic")
    box(ax, 5.9, 8.1, 3.8, 1.1, selft, SELF, size=12)
    if decoder:   # the split's grouping: the processor route (P m) and the point's own route (P r + t)
        box(ax, 0.3, 6.2, 5.0, 0.9, r"processor route  =  $P\,m_i$", OUT, size=13, weight="bold")
        box(ax, 5.9, 6.2, 3.8, 0.9, r"local route  =  $P\,r_i + t_i$", SELF, size=13, weight="bold")
        box(ax, 0.3, 4.6, 9.4, 0.9, r"latent state  $y_i$  =  processor route  +  local route", OUT, size=14, weight="bold")
    else:
        box(ax, 0.3, 6.2, 9.4, 0.9, rf"attention update  =  $P\,(m_i + r_i)$        ($P$: all {EH} heads together, {D} × {D})", OUT, size=13, weight="bold")
        box(ax, 0.3, 4.6, 9.4, 0.9, r"$y_i = P\,(m_i + r_i) + t_i$", OUT, size=14, weight="bold")
    box(ax, 0.3, 3.0, 9.4, 0.9, mlpt, MLPC, size=13, weight="bold")
    box(ax, 0.3, 1.4, 9.4, 0.9, out_txt, OUT, size=13, weight="bold")
    # arrows
    arrow(ax, [(2.2, 9.85), (2.2, 9.25)])                                    # sources -> messages
    arrow(ax, [(7.0, 9.85), (4.6, 9.25)])                                    # destination (query) -> messages
    ax.text(5.4, 9.62, "query", fontsize=12, style="italic")
    arrow(ax, [(7.8, 9.85), (7.8, 9.25)])                                    # destination -> self term
    arrow(ax, [(2.2, 8.05), (2.2, 7.15)]); arrow(ax, [(7.8, 8.05), (7.8, 7.15)])
    if decoder:
        arrow(ax, [(2.8, 6.15), (2.8, 5.55)]); arrow(ax, [(7.8, 6.15), (7.8, 5.55)])
        arrow(ax, [(9.75, 10.35), (10.3, 10.35), (10.3, 6.65), (9.75, 6.65)], color="#555555", lw=2.2)   # skip t_i -> local path
    else:
        arrow(ax, [(5.0, 6.15), (5.0, 5.55)])
        arrow(ax, [(9.75, 10.35), (10.3, 10.35), (10.3, 5.05), (9.75, 5.05)], color="#555555", lw=2.2)   # skip t_i
    ax.text(10.35, 7.6, skipt, fontsize=12, ha="center", va="center", color="#333333",
            bbox=dict(fc=SKIP, ec="#555555", boxstyle="round,pad=0.25"))
    arrow(ax, [(5.0, 4.55), (5.0, 3.95)])
    arrow(ax, [(5.0, 2.95), (5.0, 2.35)])
    arrow(ax, [(0.25, 5.05), (-0.25, 5.05), (-0.25, 1.85), (0.25, 1.85)], color="#555555", lw=2.2)    # y_i carried past the MLP
    ax.text(-0.3, 3.45, r"+ $y_i$ (skip)", fontsize=12, ha="center", va="center", color="#333333",
            bbox=dict(fc=SKIP, ec="#555555", boxstyle="round,pad=0.25"))
    if extra:
        ax.text(5, 0.6, extra, ha="center", fontsize=12, style="italic")


ENC = ("Encoder block: update part", f"{GD} points j → {GH} node i",
       f"sources j: {GD} points\nweather input (T−6, T) + fields", f"destination i: {GH} node\n" r"$t_i = \mathrm{emb}$(position + learned numbers)",
       f"(~{ENC_E['mean']:.0f} {GD} points per node)", r"encoder output  =  $y_i$ + MLP update   → processor",
       r"In the split figures: update = $P\,(\Delta m + \Delta r)$ (values + weights + self term)," "\n" r"skip = $\Delta t$, MLP = $\Delta$MLP update.")
DEC = ("Decoder block", f"{GH} nodes j → target {GD} point i",
       f"processor output\n({GH} node states)", r"point input → point embedding" "\n" r"$t_i = \mathrm{emb}$(point input)",
       f"({DEC_EDGES} {GH} nodes per point)", r"block output = $y_i$ + MLP update  →  output layer" "\n→ predicted change (decoder output)",
       "forecast = point input at T + predicted change (prognostic variables)")
# one figure per block (each is used on its own in the blog)
for args, name, dec in ((ENC, "encoder_update_diagram.png", False), (DEC, "decoder_update_diagram.png", True)):
    fig, ax = plt.subplots(figsize=(12, 12))
    column(ax, *args, decoder=dec)
    plt.tight_layout()
    save(fig, name, dpi=110)
