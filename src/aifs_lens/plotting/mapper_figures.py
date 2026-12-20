"""The figures of the encoder and decoder steps that are drawn from saved plot data (replot); registered in REPLOT."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from aifs_lens.plotting.plots import INPUT_PART_NOTE, draw_map, fig_input_chain, pe_label
from aifs_lens.plotting.replot import REPLOT, replottable

# ── changed_input: the figures ───────────────────────────────────────────
def fig_input_parts_effect(d):
    """Left: the change of the encoder output for each changed input part. Right: the +6 h forecast RMSE / RMSE of the normal
    forecast (median over the prognostic variables)."""
    short = d["short"]
    n = len(short)
    fig = plt.figure(figsize=(22, 0.55 * n + 4))
    gs = fig.add_gridspec(1, 2, wspace=0.08)
    ax_o, ax_f = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_o.barh(range(n), d["output_change"], color="tab:blue")
    ax_o.set_yticks(range(n)); ax_o.set_yticklabels(short, fontsize=13); ax_o.invert_yaxis()
    what = d.get("output_name", f"{d['block'].lower()} output")
    ax_o.set_xlabel(f"|change of the {what}| / |{what}|", fontsize=14)
    ax_o.set_title(f"Change of the {what}", fontsize=17, fontweight="bold")
    fe = np.asarray(d["forecast_error"], float)
    ax_f.barh(range(n), fe, color="tab:red")
    ax_f.axvline(1, color="k", lw=0.8)
    if np.isfinite(fe).any():
        ax_f.set_xlim(0, np.nanmax(fe) * 1.15)
    for k_, v_ in enumerate(fe):
        if np.isfinite(v_):
            ax_f.text(v_, k_, f" {v_:.2f}", va="center", fontsize=12)
    ax_f.set_yticks(range(n)); ax_f.set_yticklabels([]); ax_f.invert_yaxis()
    ax_f.set_xlabel("+6 h forecast RMSE / RMSE of the normal forecast\n(median over the prognostic variables)", fontsize=14)
    ax_f.set_title("Error of the +6 h forecast (1 = normal)", fontsize=17, fontweight="bold")
    for a_ in (ax_o, ax_f):
        a_.tick_params(axis="x", labelsize=13); a_.grid(axis="x", alpha=0.3)
    fig.suptitle(f"{d['block']} with one input part changed (*: set to {d['ref_name']}; others: the mean)",
                 fontsize=18, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.88, bottom=0.2)
    fig.text(0.01, 0.005, INPUT_PART_NOTE.split(" the other rows are weather")[0], fontsize=12, va="bottom", wrap=True)
    return fig


def fig_encoder_pca(d):
    """The variance explained by each component and the score map of each component."""
    K = len(d["var"]); xs = np.arange(1, K + 1)
    nmap = d["scores"].shape[1]
    rows = -(-nmap // 4)
    fig = plt.figure(figsize=(26, 5 + 4.3 * rows))
    gs = fig.add_gridspec(1 + rows, 4, height_ratios=[1.1] + [1] * rows)
    ax = fig.add_subplot(gs[0, 1:3])
    ax.bar(xs, 100 * np.array(d["var"]), color="C0", edgecolor="k")
    ax.set_xticks(xs); ax.set_xlabel("principal component", fontsize=14); ax.set_ylabel("variance explained (%)", fontsize=14)
    ax.set_title("Variance of the encoder output explained by each component", fontsize=15, fontweight="bold")
    ax.grid(axis="y", alpha=0.3); ax.tick_params(labelsize=12)
    for k in range(nmap):
        a = fig.add_subplot(gs[1 + k // 4, k % 4]); v = d["scores"][:, k]; lim = float(np.percentile(np.abs(v), 98))
        sc = draw_map(a, d["lon"], d["lat"], v, cmap="RdBu_r", vmin=-lim, vmax=lim)
        a.set_xticks([]); a.set_yticks([]); fig.colorbar(sc, ax=a, shrink=0.8)
        a.set_title(f"PC{k + 1} ({100 * d['var'][k]:.1f} %)", fontsize=13, fontweight="bold")
    fig.suptitle("Main directions (PCA) of the encoder output, 1024 channels over the O96 nodes; "
                 + d.get("what", "global mean removed"), fontsize=17, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def fig_encoder_pca_shares(d):
    """Where each component comes from: the share of each part of the output (message, self term, skip, MLP)."""
    K = len(d["var"]); xs = np.arange(1, K + 1)
    fig, ax = plt.subplots(figsize=(14, 6))
    bottom_p, bottom_n = np.zeros(K), np.zeros(K)
    for i, (n, s) in enumerate(d["share"].items()):
        s = np.array(s); pos_ = np.where(s > 0, s, 0); neg_ = np.where(s < 0, s, 0)
        ax.bar(xs, pos_, bottom=bottom_p, color=f"C{i + 1}", edgecolor="k", lw=0.4, label=pe_label(n))
        ax.bar(xs, neg_, bottom=bottom_n, color=f"C{i + 1}", edgecolor="k", lw=0.4)
        bottom_p += pos_; bottom_n += neg_
    ax.axhline(0, color="k", lw=0.8); ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.set_xticks(xs); ax.set_xlabel("principal component", fontsize=14); ax.tick_params(labelsize=12)
    ax.set_ylabel("share of the component's variance", fontsize=14); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=13, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    ax.set_title("Encoder output PCA: where each component comes from\n(the shares add up to 1; a negative share: "
                 "that part works against it; " + d.get("what", "global mean removed") + ")", fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


PCA_MAIN_HEADS = (3, 4, 7, 12, 15)    # the encoder heads that harm the forecast most when removed (all 12 dates)


def fig_encoder_pca_heads(d):
    """Which heads write each main direction of the encoder output, in ABSOLUTE terms: each part's share of a component
    x the component's share of the total variance = the % of the total variance that the part writes along that
    component. Top: stacked by part (bar height = the component's variance). Bottom: each head, with its total."""
    hs = np.asarray(d["head_share"]); H, K = hs.shape; xs = np.arange(1, K + 1); var = 100 * np.asarray(d["var"][:K])
    A = hs * var[None]                                                   # % of the total variance, per head and component
    main = [h for h in PCA_MAIN_HEADS if h < H]; other = [h for h in range(H) if h not in main]
    v1 = H == 16                                  # the main heads and the classes are those of AIFS 1.1
    if not v1:
        main, other = [], list(range(H))
    bars = {**({f"the 5 main heads {tuple(main)}": A[main].sum(0)} if v1 else {}),
            (f"the {len(other)} other heads" if v1 else f"all the {H} heads"): A[other].sum(0),
            "self term, P r": np.asarray(d["share"]["self term, P r"])[:K] * var, "skip, t": np.asarray(d["share"]["skip, t"])[:K] * var,
            "MLP update": np.asarray(d["share"]["MLP update"])[:K] * var}
    cols = ["C3", "C1", "C2", "C7", "C4"][0 if v1 else 1:]
    plt.rcParams.update({"font.size": 13})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(20, 14), gridspec_kw=dict(height_ratios=[1, 1.4]))
    bp, bn = np.zeros(K), np.zeros(K)
    for (n, v), c in zip(bars.items(), cols):
        pos_, neg_ = np.where(v > 0, v, 0), np.where(v < 0, v, 0)
        ax.bar(xs, pos_, bottom=bp, color=c, edgecolor="k", lw=0.4, label=pe_label(n))
        ax.bar(xs, neg_, bottom=bn, color=c, edgecolor="k", lw=0.4)
        bp += pos_; bn += neg_
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(xs); ax.set_xlim(0.4, K + 0.6)
    ax.set_ylabel("% of the total variance\nof the encoder output"); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=12, ncol=5, loc="upper right")
    ax.set_title("1. who writes each component, in % of the total variance (bar height: the component's variance)",
                 fontsize=14, fontweight="bold", loc="left")
    order = [h for c in WRITE_HEAD_CLASSES.values() for h in c] if v1 else list(range(H))
    M = np.c_[A[order], A[order].sum(1)]
    lim = float(np.abs(A).max()) or 1.0
    im = ax2.imshow(M[:, :K], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    for r_ in range(len(order)):
        for k in range(K):
            ax2.text(k, r_, f"{M[r_, k]:.1f}" if abs(M[r_, k]) >= 0.05 else "", ha="center", va="center", fontsize=11,
                     color="white" if abs(M[r_, k]) > 0.6 * lim else "black")
    ax2.set_xticks(range(K)); ax2.set_xticklabels(xs); ax2.set_xlabel("principal component")
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([f"h{h}" + (" *" if h in main else "") + f"  (total {M[i, -1]:.1f}%)" for i, h in enumerate(order)], fontsize=12)
    cls = {h: c for c, hh in WRITE_HEAD_CLASSES.items() for h in hh}
    for t_, h in zip(ax2.get_yticklabels(), order):
        t_.set_color(WRITE_CLASS_COLOUR[cls[h]] if v1 else "k")
    fig.colorbar(im, ax=ax2, shrink=0.9, label="% of the total variance written along the component")
    ax2.set_title("2. each head (" + ("*: main head; " if v1 else "") + "total = its sum over the 20 components; empty: below 0.05%)",
                  fontsize=14, fontweight="bold", loc="left")
    fig.suptitle("Encoder output PCA, split by head, in absolute terms; " + d.get("what", "global mean removed"), fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


# the Dirichlet classes of the encoder heads (encoder.geometry_vs_content; the same on 2024-12-06 and 2025-10-27)
WRITE_HEAD_CLASSES = {"direction": (0, 1, 2, 3, 4, 5, 7, 10, 12, 14), "distance": (6, 8, 9, 15), "content": (11, 13)}


WRITE_CLASS_COLOUR = {"direction": "C0", "distance": "C1", "content": "C2", "MLP (rest)": "0.55"}


@replottable("encoder_neighbours")
def fig_encoder_neighbours(d):
    deg, lat, lon = np.asarray(d["deg"], float), np.asarray(d["lat"]), np.asarray(d["lon"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, x, edges, xl, sel, lab in (
            (axes[0], lat, np.arange(-90, 91, 5), "latitude (°)", np.ones(len(lat), bool), "all O96 nodes"),
            (axes[1], lon, np.arange(-180, 181, 5), "longitude (°)", (np.abs(lat) > 30) & (np.abs(lat) < 70),
             "O96 nodes at 30–70° N and S")):
        xx = ((x + 180) % 360 - 180) if ax is axes[1] else x
        b = np.digitize(xx[sel], edges) - 1; c = 0.5 * (edges[1:] + edges[:-1])
        dd = deg[sel]
        mean = np.array([dd[b == i].mean() if np.any(b == i) else np.nan for i in range(len(c))])
        p10 = np.array([np.percentile(dd[b == i], 10) if np.any(b == i) else np.nan for i in range(len(c))])
        p90 = np.array([np.percentile(dd[b == i], 90) if np.any(b == i) else np.nan for i in range(len(c))])
        ax.fill_between(c, p10, p90, color="C0", alpha=0.25, label="10–90 %")
        ax.plot(c, mean, "-o", color="C0", ms=4, label="mean")
        ax.set_xlabel(xl, fontsize=12); ax.set_ylabel("N320 sources per O96 node", fontsize=12)
        ax.set_title(lab, fontsize=12); ax.grid(alpha=0.3); ax.legend(fontsize=11); ax.tick_params(labelsize=11)
    fig.suptitle("Encoder graph: number of N320 sources of each O96 node", fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


# ── the figures of decoder_input_paths and decoder_forecast_parts ──────────
def _dec_pca_groups(vs):
    import re
    fams = ["z", "t", "u", "v", "w", "q"]; bands = ["upper", "mid", "low"]
    from aifs_lens.plotting.replot import VAR_DIAG, VAR_SURFACE
    def g(v):
        m_ = re.fullmatch(r"([a-z]+)_(\d+)", v)
        if not m_ or m_.group(1) not in fams:
            return v                                           # surface and diagnostic: one column each
        p_ = int(m_.group(2)); return f"{m_.group(1)}, " + ("upper" if p_ <= 250 else "mid" if p_ <= 600 else "low")
    single = [v for v in list(VAR_SURFACE) + list(VAR_DIAG) if v in vs] + sorted(
        v for v in vs if g(v) == v and v not in VAR_SURFACE and v not in VAR_DIAG)
    cols = [f"{f}, {b}" for f in fams for b in bands] + single
    return cols, [g(v) for v in vs]


PCA_PARTS = (("processor route", "message, P m", "C1"), ("self term", "self term, P r", "C2"),
             ("point embedding", "point embedding, t", "C3"), ("MLP update", "MLP update", "C4"))


def fig_decoder_output_pca(d):
    """What each principal component of the decoder's predicted 6-h change is about: the rms loading of each variable
    group (family x level band), so a component's main variables can be read at once."""
    L = np.asarray(d["loadings"]); vs = d["vars"]; n = L.shape[0]
    cols, grp = _dec_pca_groups(vs)
    M = np.array([[np.sqrt(np.mean([L[k, j] ** 2 for j in range(len(vs)) if grp[j] == c])) if c in grp else np.nan for c in cols] for k in range(n)])
    plt.rcParams.update({"font.size": 13})
    if "part_share" in d:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(max(18, 0.6 * len(cols)), 14), gridspec_kw=dict(height_ratios=[8, 5]))
    else:
        fig, ax = plt.subplots(figsize=(max(18, 0.6 * len(cols)), 8)); ax2 = None
    lim_m = float(np.nanmax(np.abs(M))) or 1.0
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim_m, vmax=lim_m)
    for k in range(n):
        for j in range(len(cols)):
            if np.isfinite(M[k, j]) and M[k, j] >= 0.1:
                ax.text(j, k, f"{M[k, j]:.2f}", ha="center", va="center", fontsize=11, color="white" if M[k, j] > 0.6 * lim_m else "black")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels([f"PC{k + 1} ({100 * d['var'][k]:.1f}%)" for k in range(n)])
    from aifs_lens.plotting.replot import VAR_DIAG
    n_surf = sum(1 for c in cols[18:] if c not in VAR_DIAG)
    for x_ in list(range(3, 18, 3)) + ([18 + n_surf] if n_surf < len(cols) - 18 else []):
        ax.axvline(x_ - 0.5, color="w", lw=1.5)
    for x0, x1, name in ((18, 18 + n_surf, "surface"), (18 + n_surf, len(cols), "diagnostic")):
        if x1 > x0:
            ax.axvline(x0 - 0.5, color="w", lw=3)
            ax.text((x0 + x1 - 1) / 2, -0.7, name, ha="center", va="bottom", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.85, label="rms loading of the variables in the group")
    ax.set_title(f"What each component of the predicted 6-h change is about ({d['date']})\n"
                 "Each variable / the std of its 6-h change; rms loading per group (values >= 0.10 written); upper 50-250, mid 300-600, "
                 "low 700-1000 hPa; surface and diagnostic variables one column each", fontsize=13, loc="left", pad=26)
    if ax2 is not None:
        x = np.arange(n); pos, neg = np.zeros(n), np.zeros(n)
        for k_, lab, col in PCA_PARTS:
            v = np.asarray(d["part_share"][k_])
            b_ = np.where(v >= 0, pos, neg)
            ax2.bar(x, v, bottom=b_, color=col, edgecolor="k", lw=0.5, label=lab)
            pos += np.maximum(v, 0); neg += np.minimum(v, 0)
        ax2.axhline(0, color="k", lw=0.8); ax2.axhline(1, color="0.5", lw=0.8, ls=":")
        ax2.set_xticks(x); ax2.set_xticklabels([f"PC{k + 1}" for k in range(n)]); ax2.set_xlim(-0.6, n - 0.4)
        ax2.set_ylabel("share of the component's variance"); ax2.grid(axis="y", alpha=0.3)
        ax2.legend(ncol=4, fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax2.set_title("Where each component comes from (the shares add up to 1; a negative share: that part works against "
                      "it). Each part through the output layer alone", fontsize=13, loc="left")
    fig.tight_layout(); return fig


def fig_decoder_output_pca_maps(d):
    """The score maps of the first components."""
    from aifs_lens.plotting.plots import draw_map
    maps = np.asarray(d["maps"], np.float32); nm = maps.shape[0]; plt.rcParams.update({"font.size": 13})
    nr = int(np.ceil(nm / 3))
    fig, axs = plt.subplots(nr, 3, figsize=(24, 4.75 * nr)); axs = np.atleast_1d(axs).ravel()
    for k in range(nm):
        ax = axs[k]; m = maps[k]; lim = max(float(np.percentile(np.abs(m), 99)), 1e-12)
        sc = draw_map(ax, np.asarray(d["lon"]), np.asarray(d["lat"]), m, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(sc, ax=ax, shrink=0.85, label="component score")
        ax.set_title(f"PC{k + 1} ({100 * d['var'][k]:.1f}%)", fontsize=13, fontweight="bold", loc="left")
    for ax in axs[nm:]:
        ax.axis("off")
    fig.suptitle(f"Decoder: where each component of the predicted 6-h change is active ({d['date']})", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / nr)); return fig


def fig_decoder_output_pca_heads(d):
    """Which decoder heads write each component, in ABSOLUTE terms: each head's share of a component x the component's
    share of the variance = the % of the variance of the predicted change that the head writes along it."""
    S = np.asarray(d["head_share"]); H, n = S.shape; var = 100 * np.asarray(d["var"][:n]); A = S * var[None]
    plt.rcParams.update({"font.size": 13}); fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 13), gridspec_kw=dict(height_ratios=[1, 1.4]))
    xs = np.arange(1, n + 1); bot = np.zeros(n)
    tot = A.sum(1); big = np.argsort(-tot)[:5]
    pal = dict(zip(big, ("C3", "C0", "C2", "C1", "C4")))
    for h in list(big) + [h for h in range(H) if h not in big]:
        a1.bar(xs, A[h], bottom=bot, color=pal.get(h, "0.8"), edgecolor="k" if h in big else "0.8", lw=0.4,
               label=f"head {h}" if h in big else None)
        bot += A[h]
    a1.bar([np.nan], [np.nan], color="0.75", label=f"the other {H - len(big)} heads")
    a1.set_xticks(xs); a1.set_xticklabels([f"PC{k}" for k in xs]); a1.set_ylabel("% of the variance of\nthe predicted 6-h change")
    a1.grid(axis="y", alpha=0.3); a1.legend(fontsize=12, ncol=6, loc="upper right")
    a1.set_title("1. who writes each component (bar height: the component's variance)", fontsize=13, fontweight="bold", loc="left")
    lim = float(np.abs(A).max()) or 1.0; im = a2.imshow(A, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    for h in range(H):
        for k in range(n):
            if A[h, k] >= 0.05:
                a2.text(k, h, f"{A[h, k]:.1f}", ha="center", va="center", fontsize=11, color="white" if abs(A[h, k]) > 0.6 * lim else "black")
    a2.set_xticks(range(n)); a2.set_xticklabels([f"PC{k}" for k in xs]); a2.set_yticks(range(H))
    a2.set_yticklabels([f"head {h} (total {tot[h]:.1f}%)" for h in range(H)], fontsize=12)
    fig.colorbar(im, ax=a2, shrink=0.9, label="% of the variance written along the component")
    a2.set_title("2. each head (total: its sum over the 10 components; empty: below 0.05%)", fontsize=13, fontweight="bold", loc="left")
    fig.suptitle(f"Decoder: which heads write the main patterns of the predicted 6-h change, in absolute terms ({d['date']})\n"
                 "The head shares of each component add up to 1 (the heads only; the point embedding and the MLP are not split here)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); return fig


def fig_decoder_forecast_parts(d):
    """Per variable (pressure order): the size of each part of the forecast, and whether two parts cancel."""
    import re as _re
    def _key(v):
        m_ = _re.fullmatch(r"([a-z]+)_(\d+)", v); fam = ["z", "t", "u", "v", "w", "q"]
        if m_ and m_.group(1) in fam:
            return (0, fam.index(m_.group(1)), int(m_.group(2)), "")
        return (1, 0, 0, v) if v not in DIAG_ORDER else (2, DIAG_ORDER.index(v), 0, v)
    DIAG_ORDER = ["100u", "100v", "cp", "tp", "sf", "ro", "ssrd", "strd", "tcc", "lcc", "mcc", "hcc"]
    o = sorted(range(len(d["vars"])), key=lambda j: _key(d["vars"][j])); vs = [d["vars"][j] for j in o]
    R = {k: np.asarray(v)[o] for k, v in d["rms"].items()}; hs = np.asarray(d["has_skip"])[o]
    R["skip"] = np.where(hs, R["skip"], np.nan)
    if "forecast" in R:                                  # each part as a share of the size of the forecast
        R = {k: v / np.maximum(R["forecast"], 1e-30) for k, v in R.items()}
    # x positions: one gap between the families; one family label above each group, only the level under each tick
    fam_of = [(_re.fullmatch(r"([a-z]+)_(\d+)", v).group(1) if _re.fullmatch(r"([a-z]+)_(\d+)", v) else "surface") for v in vs]
    fam_of = [f if f in ("z", "t", "u", "v", "w", "q") else ("diagnostic (no input at T)" if v in DIAG_ORDER else "surface")
              for f, v in zip(fam_of, vs)]
    xs, x, groups = [], 0.0, []
    for i, f in enumerate(fam_of):
        if i and f != fam_of[i - 1]:
            x += 1.5
        if not groups or groups[-1][0] != f:
            groups.append([f, x, x])
        groups[-1][2] = x; xs.append(x); x += 1
    xs = np.asarray(xs); fam_of = np.asarray(fam_of)
    ticks = [v.split("_")[1] if f in ("z", "t", "u", "v", "w", "q") else v for v, f in zip(vs, fam_of)]
    plt.rcParams.update({"font.size": 12})
    has_d = "drive" in d
    fig, axs_ = plt.subplots(4 if has_d else 3, 1, figsize=(max(18, 0.19 * len(xs) + 3), 22 if has_d else 16.5))
    a1, a1b, a2 = axs_[0], axs_[1], axs_[2]
    def _lines(ax, y, **kw):                       # one line per family: no line across the gaps
        lab = kw.pop("label")
        for g in groups:
            m_ = fam_of == g[0]
            ax.plot(xs[m_], y[m_], label=lab if g is groups[0] else None, **kw)
    def _axes(ax):
        ax.set_xticks(xs); ax.set_xticklabels(ticks, rotation=90, fontsize=11); ax.set_xlim(xs[0] - 1, xs[-1] + 1)
        for g in groups:
            ax.text((g[1] + g[2]) / 2, 1.01, g[0], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=13, fontweight="bold")
            if g is not groups[0]:
                ax.axvline(g[1] - 1.25, color="k", lw=0.8, alpha=0.5)
    parts1 = [("skip", "input at T", "C7"), ("processor route", "processor route P m", "C2"), ("self term", "self term P r", "C4"),
              ("point embedding", "point embedding t", "C1"), ("MLP update", "MLP update", "C5")]
    CLIP = 1.0                                       # 1a: cut at 1.0; a value above it is a triangle at the top
    Rc = {k: np.where(v > CLIP, np.nan, v) for k, v in R.items()}
    for ax, with_in in ((a1, True), (a1b, False)):
        RR = R if with_in else Rc
        for k, lab, col in parts1:
            if k in R and (with_in or k != "skip"):
                _lines(ax, RR[k], color=col, marker="o", ms=4, lw=1.5, label=lab)
        if "predicted change" in R:
            _lines(ax, RR["predicted change"], color="k", marker="s", ms=4, lw=1.8, ls="--", label="predicted change (the tendency)")
        _axes(ax); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=12, ncol=6, loc="upper left")
        ax.set_ylabel("|part| / |forecast|\n(norm over all the points)" if "forecast" in d["rms"] else "rms over the globe")
    a1.set_ylim(0, 1.05 * max(np.nanmax(np.asarray(v, float)) for v in R.values()))   # from the data (1.1 and ENS)
    a1b.set_ylim(0, CLIP * 1.3)                     # room above 1.0 for the triangles and the legend
    a1b.axhline(CLIP, color="k", lw=0.8, ls=":")
    a1b.set_yticks(np.arange(0, CLIP + 0.01, 0.2))
    for k, col in [(k, c) for k, _, c in parts1[1:]] + [("predicted change", "k")]:
        if k in R:
            up = R[k] > CLIP
            a1b.plot(xs[up], np.full(up.sum(), CLIP * 1.06), "^", color=col, ms=9, ls="none")
    a1b.set_title(f"1a. The same without the input at T, cut at {CLIP:.1f} (triangle at the top: the value is larger, see panel 1)",
                  fontsize=13, loc="left", pad=22)
    a1.set_title("1. How large is each part of the forecast?   Forecast = input at T + 6 h change, and the change is\n"
                 "small against the input, so |input at T| / |forecast| is about 1. Not for w: its 6 h change is as large as w itself.\n"
                 "The diagnostic variables have no input at T. In surface and diagnostic the lines only guide the eye.", fontsize=13, loc="left", pad=22)
    for (k, col) in zip(d["cancel"], ("C2", "C4", "C1")):
        c_ = np.asarray(d["cancel"][k], float)[o]
        if k.startswith("skip"):
            c_ = np.where(hs, c_, np.nan)
        _lines(a2, c_, color=col, marker="o", ms=4, lw=1.5, label=k)
    _axes(a2); a2.set_ylim(0, 1.02); a2.axhline(1, color="k", lw=0.6, ls=":"); a2.grid(axis="y", alpha=0.3)
    a2.set_ylabel("mean |a + b| / mean (|a| + |b|)"); a2.legend(fontsize=12, loc="lower left")
    a2.set_title("2. Does the processor route add to or cancel the local route and its two parts?   1 = they add, about 0.5 = no "
                 "relation, 0 = they cancel fully\n(local route = self term P r + point embedding t; each through the output layer)", fontsize=13, loc="left", pad=22)
    if has_d:
        a3 = axs_[3]
        for k_, lab, col in (("processor route", "message P m", "C2"), ("self term", "self term P r", "C4"),
                             ("point embedding", "point embedding t", "C1"), ("MLP update", "MLP update", "C5")):
            _lines(a3, np.asarray(d["drive"][k_], float)[o], color=col, marker="o", ms=4, lw=1.5, label=lab)
        _axes(a3); a3.axhline(0, color="k", lw=0.8); a3.axhline(1, color="k", lw=0.6, ls=":"); a3.grid(axis="y", alpha=0.3)
        a3.set_ylabel("share of the variance\nof the predicted change"); a3.legend(fontsize=12, ncol=4, loc="upper left")
        a3.set_title("3. What drives the predicted 6-h change of each variable? Share of each part = cov(part, change) / "
                     "var(change) over the points\n(the 4 shares add up to 1; above 1 or below 0: the part is larger than "
                     "the change and the others cancel it)", fontsize=13, loc="left", pad=22)
    fig.suptitle(f"Decoder: the forecast split into its parts, per variable ({d['date']})", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); return fig


for _name, _fig in (("input_parts_effect", fig_input_parts_effect), ("input_chain", fig_input_chain),
                    ("encoder_pca", fig_encoder_pca), ("encoder_pca_shares", fig_encoder_pca_shares),
                    ("encoder_pca_heads", fig_encoder_pca_heads), ("decoder_output_pca", fig_decoder_output_pca),
                    ("decoder_output_pca_maps", fig_decoder_output_pca_maps),
                    ("decoder_output_pca_heads", fig_decoder_output_pca_heads),
                    ("decoder_forecast_parts", fig_decoder_forecast_parts)):
    REPLOT[_name] = _fig
