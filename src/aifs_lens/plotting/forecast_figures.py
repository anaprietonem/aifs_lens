"""The figures of the forecast steps, drawn from saved plot data (replot)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from aifs_lens.plotting.replot import mark_var_groups, replottable, var_order

ACTIVE_MIN, SILENT_MAX = 1.25, 1.05      # head groups: 6-h RMSE ratio of the head removed alone

# labels of the figures: x_t the input state, x_{t+6} the analysis 6 h later, \hat x the forecast of the
# unchanged model, \hat x^c the forecast with the change
# heads removed together: all of layers 9-13 but the three whose removal changes the forecast
LBL_SKILL = r"$\mathrm{MSE}(\hat x^c_{t+6}-x_{t+6})\,/\,\mathrm{MSE}(x_t-x_{t+6})$"


LBL_CORR = r"$\mathrm{corr}(\hat x^c_{t+6}-x_t,\;\hat x_{t+6}-x_t)$"


HEAD_TYPE_COLOUR = {"near": "C7", "distance": "C0", "direction": "C2", "content": "C4"}  # near: near equal weights     # the colour of a head: its Dirichlet class


def head_class_legend(ax, cls, lines=False, **kw):
    """The legend of the colours: the Dirichlet class of each head."""
    from matplotlib.patches import Patch
    hs = [Patch(fc=HEAD_TYPE_COLOUR[t], ec="k", label=f"Dirichlet: {t}") for t in HEAD_TYPE_COLOUR if t in cls["type"]]
    ax.legend(handles=hs, **({"fontsize": 11, "loc": "upper left", "framealpha": 0.9} | kw),
              title="colour: Dirichlet class", title_fontsize=11)


@replottable("forecast_heads_removed_bands")
def fig_heads_removed_bands(d):
    """The active heads of one mapper (6-h RMSE ratio >= ACTIVE_MIN, all globe) per latitude band. Left: RMSE ratio
    sqrt(median over variables of MSE removed / MSE normal). Right: tendency-error increase, median over variables of
    [MSE removed - MSE normal] / MSE(persistence) inside the band (1: the added error is as large as the real 6-h change)."""
    block, bands, bsk = d["block"], d["bands"], d["band_skill"]
    fam = d.get("family")                  # one variable (e.g. "u_200") or one family ("u": all levels), or all
    idx = (np.array([i for i, v in enumerate(d["variables"]) if v == fam or v.startswith(fam + "_")]) if fam
           else np.arange(len(next(iter(bsk[d["normal"]].values())))))
    bsk = {n: {b: np.asarray(v)[idx] for b, v in bb.items()} for n, bb in bsk.items()}
    names = [n for n in d["ratio"] if n.startswith(block + ": head ") and d["ratio"][n] >= ACTIVE_MIN]
    names.sort(key=lambda n: int(n.split()[2]))
    nor = bsk[d["normal"]]
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
    x = np.arange(len(bands)); wd = 0.8 / max(len(names), 1)
    for k, n in enumerate(names):
        col = plt.cm.tab10(k % 10)
        r = [np.sqrt(np.median(np.asarray(bsk[n][b]) / np.asarray(nor[b]))) for b in bands]
        inc = [np.median(np.asarray(bsk[n][b]) - np.asarray(nor[b])) for b in bands]
        lab = f"head {n.split()[2]}"
        axes[0].bar(x - 0.4 + wd * (k + 0.5), r, wd, color=col, label=lab)
        axes[1].bar(x - 0.4 + wd * (k + 0.5), inc, wd, color=col, label=lab)
    axes[0].axhline(1, color="k", lw=1)
    axes[0].set_ylim(bottom=0.9)
    axes[0].set_ylabel("RMSE ratio (1: no effect)", fontsize=12)
    axes[0].set_title("error ratio: removed / normal", fontsize=12)
    axes[1].set_ylabel("tendency-error increase", fontsize=12)
    axes[1].set_title("[MSE removed - MSE normal] / MSE(persistence)", fontsize=12)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}\n(normal {np.median(nor[b]):.2f})" for b in bands], fontsize=11)
        ax.tick_params(axis="y", labelsize=11); ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=11, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    what = (fam if fam and fam in d["variables"] else f"median over the {fam} levels" if fam
            else "median over the variables")
    fig.suptitle(f"{block}: active heads removed, by latitude band ({what})\n"
                 f"normal: tendency error of the normal model, MSE / MSE(persistence); 1: as large as the 6-h change",
                 fontsize=12)
    plt.tight_layout()
    return fig


@replottable("forecast_heads_removed")
def fig_heads_removed(d):
    """The 6-h effect of each change as the RMSE ratio (1: no effect): the heads of the block removed one at a time,
    the other changes in sections; below, per variable, the MSE ratio and the MSE increase of each head removed."""
    ratio, blocks, sections = d["ratio"], d["blocks"], d["sections"]
    order = [n for _, ns in sections for n in ns]
    # the right column has long labels on its left: its own space in the grid (a spacer column), so they do not
    # cover the decoder panels
    per_var = "mse_ratio" in d                          # only in the newer plot data
    nb = len(blocks)                                    # 2 (encoder and decoder) or 1 (one block alone)
    nrow = 1 + 2 * nb if per_var else 1
    fig = plt.figure(figsize=(8 * nb + 14, 6.5 + (13 * nb if per_var else 0)))
    gs = fig.add_gridspec(nrow, nb + 2, width_ratios=[1] * nb + [0.62, 1.0], wspace=0.18, hspace=0.3)
    axes = np.array([[fig.add_subplot(gs[0, c]) for c in list(range(nb)) + [nb + 1]]])
    for c, (block, n_h) in enumerate(blocks):
        if not n_h:
            axes[0, c].axis("off")
            continue
        xs = np.arange(n_h)
        names_h = [f"{block}: head {h} removed" for h in range(n_h)]
        cls = d["classes"][block]
        ax = axes[0, c]
        ax.bar(xs, [ratio[n] for n in names_h], color=[cls["colour"][h] for h in range(n_h)], edgecolor="k", lw=0.6)
        head_class_legend(ax, cls)
        ax.set_xticks(xs); ax.set_xlabel(f"{block} head removed (held at its mean)", fontsize=15)
        ax.grid(axis="y", alpha=0.3); ax.tick_params(labelsize=14)
        axes[0, c].axhline(1, color="k", lw=0.8)
        axes[0, c].set_title(f"{block}: each head removed alone", fontsize=17, fontweight="bold")
        axes[0, c].set_ylabel("RMSE ratio (1: no effect)", fontsize=15)
    heads_all = [f"{b}: head {h} removed" for b, n_h in blocks for h in range(n_h)]
    if heads_all:                       # one scale for the encoder and the decoder heads
        hi = max(ratio[n] for n in heads_all)
        for c in range(nb):
            axes[0, c].set_ylim(0.9, hi * 1.1)
    ys = np.arange(len(order))
    axes[0, -1].barh(ys, [ratio[n] for n in order], color="C1")
    for ax in axes[:, -1]:
        ax.set_yticks(ys); ax.set_yticklabels(order, fontsize=13); ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
        ax.tick_params(axis="x", labelsize=14)
        k = 0
        for _, ns in sections[:-1]:
            k += len(ns)
            ax.axhline(k - 0.5, color="gray", lw=0.8)
    axes[0, -1].axvline(1, color="k", lw=0.8); axes[0, -1].set_xlim(0, None)
    axes[0, -1].set_xlabel("RMSE ratio (1: no effect)", fontsize=15)
    axes[0, -1].set_title("Other changes: " + " | ".join(t for t, _ in sections), fontsize=17, fontweight="bold")
    if per_var:
        o_ = var_order(d["variables"]); vn = [d["variables"][j] for j in o_]
        for r_, (key, title, kw) in enumerate((
                ("mse_ratio", "MSE ratio (MSE with the head removed / MSE of the normal forecast; linear colours from 1)", None),
                ("mse_increase", "MSE increase in units of the real 6-h change (skill removed - normal skill; "
                                 "1: the added error is as large as the 6-h change)", None))):
            for b_i, (block, n_h) in enumerate(blocks):
                names_h = [f"{block}: head {h} removed" for h in range(n_h)]
                if not n_h or names_h[0] not in d[key]:
                    continue
                M = np.array([d[key][n] for n in names_h])[:, o_]
                ax = fig.add_subplot(gs[1 + nb * r_ + b_i, :])
                if key == "mse_ratio":
                    im = ax.imshow(np.maximum(M, 1.0), aspect="auto", cmap="RdBu_r",       # linear (no log)
                                   vmin=1.0, vmax=max(float(np.nanmax(M)), 1.01))
                else:
                    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=0, vmax=max(float(np.nanpercentile(M, 99.5)), 1e-3))
                ax.set_yticks(range(n_h)); ax.set_yticklabels([f"h{h}" for h in range(n_h)], fontsize=11)
                mark_var_groups(ax, vn, fontsize=11)
                ax.set_title(f"{block}, each head removed: {title}", fontsize=14, fontweight="bold", loc="left", pad=22)
                fig.colorbar(im, ax=ax, shrink=0.9, pad=0.01)
    lbl_ratio = r"$\mathrm{RMSE}(\hat x^c_{t+6}-x_{t+6})\,/\,\mathrm{RMSE}(\hat x_{t+6}-x_{t+6})$"
    fig.suptitle("6-hour forecast with one change (median over the prognostic variables)\nerror ratio = " + lbl_ratio
                 + r"     ($\hat x^c$: with the change, $\hat x$: unchanged model, $x$: analysis)",
                 fontsize=17, fontweight="bold")
    fig.subplots_adjust(left=0.035, right=0.99, top=(0.88 if not per_var else 0.95) - (0.03 if nb == 1 else 0),
                        bottom=0.07 if not per_var else 0.03)
    return fig


def _bin_power_ratio(p, p_ref):
    """The bins SPECTRA_L_EDGES of l: (the centre l of each bin, the power summed in the bin / the reference power
    summed in it); p_ref None: p is already a ratio, its mean in each bin."""
    p = np.asarray(p, dtype=np.float64); e = SPECTRA_L_EDGES
    lc, r = [], []
    for a, b in zip(e[:-1], e[1:]):
        if a >= len(p):
            break
        sl = slice(a, min(b, len(p)))
        lc.append(np.sqrt(a * max(b - 1, a)))
        r.append(p[sl].mean() if p_ref is None else p[sl].sum() / max(np.asarray(p_ref, np.float64)[sl].sum(), 1e-30))
    return np.array(lc), np.array(r)


@replottable("forecast_heads_removed_spectra")
def fig_heads_removed_spectra(d):
    """The +6 h forecast spectrum with each mapper head removed / the normal forecast's, by total wave number l:
    one panel per block and variable; red: the main heads, grey: the others."""
    spec = d["spectra"]
    vs_ = list(next(iter(spec.values())))
    blocks = [b for b in ("encoder", "decoder") if any(n.startswith(b) for n in spec)]
    n_h = 1 + max(int(n.split()[2]) for n in spec)
    main_ = d.get("main")
    if main_ is None and "ratio" in d:            # the 5 heads of each block with the largest +6 h effect (this model)
        main_ = {b: sorted(sorted(range(n_h), key=lambda h: -d["ratio"].get(f"{b}: head {h} removed", 0))[:5])
                 for b in ("encoder", "decoder")}
    if main_ is None:                             # older plot data without the effects: the v1 heads
        main_ = {"encoder": (3, 4, 7, 12, 15), "decoder": (1, 4, 10, 13, 14)}
    main_ = {b: list(v) for b, v in main_.items()}
    mesh_l, mesh_name = d.get("mesh_l", O96_L), d.get("mesh_name", "O96")
    ncol = min(4, len(vs_)); nrow_b = -(-len(vs_) // ncol)               # 4 variables per row
    fig, axes = plt.subplots(len(blocks) * nrow_b, ncol, figsize=(8 * ncol, 5.5 * len(blocks) * nrow_b), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for r_, block in enumerate(blocks):
        for k_, v in enumerate(vs_):
            ax = axes[r_ * nrow_b + k_ // ncol, k_ % ncol]; ax.axis("on")
            for h in range(n_h):
                n = f"{block}: head {h} removed"
                if n not in spec:
                    continue
                mh = h in main_[block]
                col = f"C{main_[block].index(h)}" if mh else "0.7"             # each main head its own colour
                pw = d.get("power")
                if pw is not None:                       # the power summed in the bins of l, then the ratio
                    lc, r = _bin_power_ratio(pw[n][v], pw["normal"][v])
                else:                                    # older plot data: the mean of the ratio in each bin
                    lc, r = _bin_power_ratio(spec[n][v], None)
                ax.plot(lc, r, "-o" if mh else "-", color=col, lw=2.0 if mh else 0.8, ms=4,
                        label=f"head {h}" if mh else None, zorder=3 if mh else 1)
            ax.axhline(1, color="k", lw=0.8); ax.set_xscale("log"); ax.set_yscale("linear")
            ax.grid(alpha=0.3, which="both"); ax.axvline(mesh_l, color="k", ls=":", lw=0.8)
            ax.set_xlabel(f"total wave number l (bins; dotted: the {mesh_name} spacing, l about {mesh_l:.0f})")
            ax.set_ylabel("power with the head removed / normal")
            ax.set_title(f"{block}: {v}", fontsize=14, fontweight="bold"); ax.legend(fontsize=11, ncol=5)
    fig.suptitle("+6 h forecast spectrum with one mapper head removed / the normal forecast's (colours: the 5 heads "
                 "with the largest +6 h effect in this model; grey: the other heads)" + (f" ({d['date']})" if "date" in d else ""), fontsize=15, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


SPECTRA_TRUNCATION = 639              # largest total wave number l (N320)


SPECTRA_L_EDGES = np.unique(np.geomspace(1, SPECTRA_TRUNCATION + 1, 36).astype(int))   # bins of l


O96_L = 2 * np.pi * 6371.0 / 104.0    # l of the O96 spacing (~104 km): ~385


@replottable("mapper_rollout_heads")
def fig_mapper_rollout_heads(d):
    """The error ratio (changed / normal, median over the variables) against lead time: one line per head removed.
    The 5 heads with the largest ratio (at any lead) in colour with a label, the others grey."""
    names = sorted(d["lines"], key=lambda n: int(n.split()[1]))
    L = np.asarray(d["leads"], float)
    top = sorted(names, key=lambda n: -np.nanmax(np.asarray(d["lines"][n], float)))[:5]
    colours = dict(zip(top, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(9, 6))
    for n in [n for n in names if n not in top]:
        ax.plot(L, d["lines"][n], "-o", color="0.65", lw=1.2, ms=4, zorder=2)
    for n in top:
        ax.plot(L, d["lines"][n], "-o", color=colours[n], lw=2.2, ms=6, zorder=3)
    ends = sorted(top, key=lambda n: d["lines"][n][-1])               # end labels, at least 4 % of the range apart
    span = max(np.nanmax([d["lines"][n] for n in names]) - 1, 1e-3)
    ypos = []
    for n in ends:
        y0 = d["lines"][n][-1]
        ypos.append(max(y0, ypos[-1] + 0.04 * span) if ypos else y0)
    for n, yl in zip(ends, ypos):
        ax.annotate(n.replace(" removed", ""), (L[-1], d["lines"][n][-1]), xytext=(L[-1] + 3, yl), textcoords="data",
                    color=colours[n], fontsize=11, va="center")
    grey = [n.split()[1] for n in names if n not in top]
    if grey:
        ax.plot([], [], "-o", color="0.65", lw=1.2, ms=4, label="grey: heads " + ", ".join(grey))
        ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(L, [f"{x:g}" for x in L]); ax.tick_params(labelsize=11)
    ax.set_xlabel("lead time (h)", fontsize=12); ax.set_ylabel("error ratio (1: no effect)", fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(L[0] - 3, L[-1] + 14)
    ax.set_title(d["title"], fontsize=12)
    plt.tight_layout()
    return fig


@replottable("mapper_rollout_groups")
def fig_mapper_rollout_groups(d):
    """Against lead time: one line per group of heads removed together (error ratio, or the RMSE if d has ylabel)."""
    L = np.asarray(d["leads"], float)
    fig, ax = plt.subplots(figsize=(9, 6))
    tab = plt.get_cmap("tab10").colors          # one fixed colour per group, the same in every group figure
    col = {"normal model": "k", "active": tab[0], "silent": tab[1], "silent + not in group": tab[2]}
    for n, y in d["lines"].items():
        ax.plot(L, y, "-o", color=col.get(n.split(":")[0], "0.5"), lw=2.2, ms=6, label=n)
    if "ylabel" not in d:
        ax.axhline(1, color="k", lw=0.8)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xticks(L, [f"{x:g}" for x in L]); ax.tick_params(labelsize=11)
    ax.set_xlabel("lead time (h)", fontsize=12); ax.set_ylabel(d.get("ylabel", "error ratio (1: no effect)"), fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    ax.set_title(d["title"], fontsize=12)
    plt.tight_layout()
    return fig


@replottable("head_profile")
def fig_head_profile(d):
    """One line per head across the measures; each axis scaled from its smallest to its largest head value (the
    real range is written under the axis). The 5 heads with the largest last measure (the +6 h effect) in colour."""
    names = [n for n, _ in d["measures"]]
    V = np.array([v for _, v in d["measures"]], float)                   # [measures, heads]
    H = V.shape[1]
    lo, hi = np.nanmin(V, 1, keepdims=True), np.nanmax(V, 1, keepdims=True)
    S = (V - lo) / np.where(hi > lo, hi - lo, 1)
    active = [int(h) for h in np.argsort(np.nan_to_num(V[-1], nan=-np.inf))[::-1][:5]]
    colours = dict(zip(active, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(10, 6.5))
    x = np.arange(len(names))
    for h in [h for h in range(H) if h not in active] + active:
        c = colours.get(h, "0.65")
        ax.plot(x, S[:, h], "-o", color=c, lw=2.2 if h in active else 1.2, ms=6 if h in active else 4,
                zorder=3 if h in active else 2)
        if h in active:
            ax.annotate(f"head {h}", (x[-1], S[-1, h]), xytext=(8, 0), textcoords="offset points",
                        color=c, fontsize=11, va="center")
    quiet = ", ".join(str(h) for h in range(H) if h not in active)
    if quiet:
        ax.annotate(f"grey: heads {quiet}", (x[-1], 0), xytext=(8, -2), textcoords="offset points",
                    color="0.45", fontsize=11, va="top", ha="right")
    for i in x:
        ax.axvline(i, color="gray", lw=0.6)
    ax.set_xticks(x, [f"{n}\n{lo[i, 0]:.3g} to {hi[i, 0]:.3g}" for i, n in enumerate(names)], fontsize=11)
    ax.set_yticks([0, 1], ["smallest\nhead", "largest\nhead"], fontsize=11)
    ax.set_xlim(-0.2, len(names) - 0.4); ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"{d['block'].capitalize()} heads: five measures (each axis scaled from the smallest to the largest "
                 "head)", fontsize=12)
    plt.tight_layout()
    return fig


@replottable("heads_vs_random")
def fig_heads_vs_random(d):
    """Each head held at its mean against a random change of the same size (one point per head), one mapper."""
    xr, yr, ref = np.array(d["random"]), np.array(d["removed"]), d["ref"]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.scatter(xr, yr, s=25)
    for lab, a, b in zip(d["labels"], xr, yr):
        if abs(b - ref) > 0.01 * abs(ref) or abs(a - ref) > 0.01 * abs(ref):
            ax.annotate(lab, (a, b), fontsize=11, xytext=(3, 2), textcoords="offset points")
    lim = [min(xr.min(), yr.min(), ref), max(xr.max(), yr.max(), ref)]
    ax.plot(lim, lim, color="gray", lw=0.8, ls="--", label="removed = random")
    lab_k = LBL_SKILL if d["key"] == "skill" else LBL_CORR
    ax.set_xlabel(f"random change of the same size: {lab_k}", fontsize=11)
    ax.set_ylabel(f"head removed: {lab_k}", fontsize=11)
    ax.set_title(f"{d['block']}: heads 0-{len(xr) - 1}, 6-hour forecast\nabove the line: the head's information matters",
                 fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=11)
    fig.tight_layout()
    return fig


@replottable("mechanisms")
def fig_mechanisms(d):
    """Left: +6 h RMSE ratio of each head removed, with the LayerNorms frozen, the MLP fixed, and a random change of
    the same size. Right: rollouts, removed at every step / at the first step only / random."""
    leads, R, heads, block = d["leads"], d["ratio"], d["heads"], d["block"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10), gridspec_kw={"width_ratios": [1, 1.4]})
    kinds6 = [("removed", "removed", "C3"), ("removed, LayerNorms frozen", "LN", "C0"),
              ("removed, " + block + " MLP update fixed", "MLP", "C2"), ("random change, same size", "random", "0.5")]
    w = 0.8 / len(kinds6)
    for i, n in enumerate(heads):
        for k, (lab, key, col) in enumerate(kinds6):
            v = R.get((n, key), [np.nan])[0]
            ax1.bar(i - 0.4 + w * (k + 0.5), v, width=w, color=col, edgecolor="k", label=lab if i == 0 else None)
            ax1.text(i - 0.4 + w * (k + 0.5), v, f"{v:.2f}", ha="center", va="bottom", fontsize=13)
    ax1.axhline(1, color="k", lw=0.8); ax1.set_ylim(0.9, None)
    ax1.set_xticks(range(len(heads))); ax1.set_xticklabels([n.replace(" removed", "") for n in heads], fontsize=15)
    ax1.set_ylabel("RMSE ratio at +6 h (1: no effect)", fontsize=15); ax1.grid(axis="y", alpha=0.3)
    ax1.set_title("+6 h: the head removed, with parts of the model kept as in the normal run", fontsize=16,
                  fontweight="bold")
    ax1.legend(fontsize=14, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    for i, n in enumerate(heads):
        col = f"C{i}"
        for key, lab, ls, mk in (("removed", "removed at every step", "-", "o"),
                                 ("first", "removed at the first step only", "--", "o"),
                                 ("random", "random, same size, every step", ":", "s")):
            if (n, key) in R:
                ax2.plot(leads, R[(n, key)], ls=ls, color=col, lw=2.6, marker=mk,
                         label=f"{n.replace(' removed', '')}: {lab}")
    if ("control", "control") in R:
        ax2.plot(leads, R[("control", "control")], color="0.5", lw=2, label="the normal model run again")
    ax2.axhline(1, color="k", lw=0.8); ax2.set_xticks(leads); ax2.grid(alpha=0.3)
    ax2.set_xlabel("lead time (h)", fontsize=15); ax2.set_ylabel("RMSE ratio (1: no effect)", fontsize=15)
    ax2.set_title("Rollouts: does the harm come from each step, or from the first error carried on?", fontsize=16,
                  fontweight="bold")
    ax2.legend(fontsize=13, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=14)
    fig.suptitle(f"{block.capitalize()} heads removed (held at their mean): RMSE against the operational analysis, "
                 "median over the variables. LayerNorms frozen / MLP fixed: as in the normal run, first step only",
                 fontsize=16, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
