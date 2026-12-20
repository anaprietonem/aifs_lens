"""Forecast: the full 6-hour forecast with one change in the encoder or the decoder.

From cell 88 of aifs_laplacian_entrophy.ipynb.
"""

from __future__ import annotations

import os
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from aifs_lens.steps import hooks, metrics
from aifs_lens.steps.capture import (
    DecoderChunked, EncoderInputs, Graph, LoadedModel, MapperAttention, load_state, processor_fp16, run_encoder,
    verification_analysis,
)
from aifs_lens.steps.decoder import output_names
from aifs_lens.steps.encoder import HeadPatterns, HeadRedundancy, encoder_output, group_alpha
from aifs_lens.steps.metrics import STRIPE_K_MAX, ring_band
from aifs_lens.run.pipeline import step
from aifs_lens.plotting.replot import draw, mark_var_groups, replottable, var_order

SINGLE_ENCODER_HEADS = True          # False: only the groups of heads (16 full model runs fewer)
# labels of the figures: x_t the input state, x_{t+6} the analysis 6 h later, \hat x the forecast of the
# unchanged model, \hat x^c the forecast with the change
# heads removed together: all of layers 9-13 but the three whose removal changes the forecast
LBL_SKILL = r"$\mathrm{MSE}(\hat x^c_{t+6}-x_{t+6})\,/\,\mathrm{MSE}(x_t-x_{t+6})$"
LBL_CORR = r"$\mathrm{corr}(\hat x^c_{t+6}-x_t,\;\hat x_{t+6}-x_t)$"


HEAD_TYPE_HATCH = {"distance": "", "direction": "//", "content": ".."}


# distinct colours for the groups of heads; no black, grey or red (black/grey: references; red: the normal model)
GROUP_COLOURS = [plt.cm.tab10(i) for i in (0, 1, 2, 4, 5, 6, 8, 9)] + [plt.cm.tab20(i) for i in (1, 3, 5, 9, 11, 13, 17, 19)]
HEAD_TYPE_COLOUR = {"near": "C7", "distance": "C0", "direction": "C2", "content": "C4"}  # near: near equal weights     # the colour of a head: its Dirichlet class
GROUP_COS = 0.8


def head_classes(send_cos, dirichlet_types):
    """The two classes of the heads of a mapper: the group of heads that send similar messages (send_cos of
    head_redundancy / decoder_head_redundancy: two heads with cos > GROUP_COS are in one group; a colour for each group
    of 2 or more, grey for a head alone) and the Dirichlet class (geometry_vs_content: distance, direction or content,
    the label without its note)."""
    from aifs_lens.steps.mappers import head_groups
    send_cos = np.asarray(send_cos)
    n_h = len(dirichlet_types)
    colour, group, label = ["0.75"] * n_h, [None] * n_h, {}
    multi = [g for g in head_groups(send_cos, GROUP_COS) if len(g) > 1]
    for i, g in enumerate(multi):
        c = GROUP_COLOURS[i % len(GROUP_COLOURS)]
        cos_ = np.mean([send_cos[a_, b_] for a_ in g for b_ in g if a_ < b_])
        label[i] = f"group {i + 1}: heads {', '.join(map(str, g))} (message cos {cos_:.2f})"
        for h in g:
            colour[h], group[h] = c, i
    types = [("content" if t.startswith("content") else t.split(" ")[0]) for t in dirichlet_types]
    colour = [HEAD_TYPE_COLOUR[t] for t in types]                    # colour: the Dirichlet class only
    return dict(colour=colour, group=group, group_label=label, groups=multi, type=types)


def head_class_legend(ax, cls, lines=False, **kw):
    """The legend of the colours: the Dirichlet class of each head."""
    from matplotlib.patches import Patch
    hs = [Patch(fc=HEAD_TYPE_COLOUR[t], ec="k", label=f"Dirichlet: {t}") for t in HEAD_TYPE_COLOUR if t in cls["type"]]
    ax.legend(handles=hs, **({"fontsize": 11, "loc": "upper left", "framealpha": 0.9} | kw),
              title="colour: Dirichlet class", title_fontsize=11)


SCORE_BANDS = (("SH polar", -90.1, -50.0), ("SH mid-lat.", -50.0, -20.0), ("tropics", -20.0, 20.0),
               ("NH mid-lat.", 20.0, 50.0), ("NH polar", 50.0, 90.1))     # latitude, degrees
BAND_FAMILIES = {"encoder": ("z_500", "u_200", "q_50"), "decoder": ("z_500", "u_200", "w_250")}     # the band figure also for each of these variables alone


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
    """The 6-h effect of each change: top, the RMSE ratio (1: no effect); bottom, the correlation of the change with
    the normal model's. Columns: encoder heads, decoder heads, the other changes in sections."""
    ratio, corr_, blocks, sections = d["ratio"], d["corr"], d["blocks"], d["sections"]
    order = [n for _, ns in sections for n in ns]
    # the right column has long labels on its left: its own space in the grid (a spacer column), so they do not
    # cover the decoder panels
    per_var = "mse_ratio" in d                          # only in the newer plot data
    nb = len(blocks)                                    # 2 (encoder and decoder) or 1 (one block alone)
    nrow = 2 + 2 * nb if per_var else 2
    fig = plt.figure(figsize=(8 * nb + 14, 13 + (13 * nb if per_var else 0)))
    gs = fig.add_gridspec(nrow, nb + 2, width_ratios=[1] * nb + [0.62, 1.0], wspace=0.18, hspace=0.3,
                          height_ratios=[1, 1] + [1.0] * (nrow - 2))
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in list(range(nb)) + [nb + 1]] for r in range(2)])
    for c, (block, n_h) in enumerate(blocks):
        if not n_h:
            axes[0, c].axis("off"); axes[1, c].axis("off")
            continue
        xs = np.arange(n_h)
        names_h = [f"{block}: head {h} removed" for h in range(n_h)]
        cls = d["classes"][block]
        for r_, src in ((0, ratio), (1, corr_)):
            axes[r_, c].bar(xs, [src[n] for n in names_h], color=[cls["colour"][h] for h in range(n_h)],
                            edgecolor="k", lw=0.6)
        head_class_legend(axes[0, c], cls)
        for r in (0, 1):
            axes[r, c].set_xticks(xs); axes[r, c].set_xlabel(f"{block} head removed (held at its mean)", fontsize=15)
            axes[r, c].grid(axis="y", alpha=0.3); axes[r, c].tick_params(labelsize=14)
        axes[0, c].axhline(1, color="k", lw=0.8)
        axes[0, c].set_title(f"{block}: each head removed alone", fontsize=17, fontweight="bold")
        axes[0, c].set_ylabel("RMSE ratio (1: no effect)", fontsize=15)
        axes[1, c].set_ylabel("corr of the change (1: the same)", fontsize=15)
    heads_all = [f"{b}: head {h} removed" for b, n_h in blocks for h in range(n_h)]
    if heads_all:                       # one scale for the encoder and the decoder heads
        hi = max(ratio[n] for n in heads_all); lo = min(corr_[n] for n in heads_all)
        for c in range(nb):
            axes[0, c].set_ylim(0.9, hi * 1.1); axes[1, c].set_ylim(max(0.0, lo - 0.02), 1.005)
    ys = np.arange(len(order))
    axes[0, -1].barh(ys, [ratio[n] for n in order], color="C1")
    axes[1, -1].barh(ys, [corr_[n] for n in order], color="C0")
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
    axes[1, -1].set_xlabel("corr of the change (1: the same)", fontsize=15)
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
                ax = fig.add_subplot(gs[2 + nb * r_ + b_i, :])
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
                 + "     corr of the change = " + LBL_CORR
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


@step("forecast", "forecast_test",
      needs=("run", "capture.model", "capture.graph", "capture.inputs", "capture.encoder_attention",
             "capture.decoder_chunked", "encoder.head_patterns", "encoder.head_redundancy",
             "encoder.geometry_vs_content", "decoder.decoder_head_patterns",
             "decoder.decoder_head_redundancy", "decoder.decoder_geometry_vs_content"), cell=88)
def forecast_test(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs, encoder_attention: MapperAttention,
                  decoder_chunked: DecoderChunked, head_patterns: HeadPatterns, head_redundancy: HeadRedundancy,
                  geometry_vs_content, decoder_head_patterns,
                  decoder_head_redundancy, decoder_geometry_vs_content) -> dict:
    """The full model with one change in the encoder or the decoder: the 6-hour forecast against the normal forecast and the analysis."""
    # The full model (encoder -> processor -> decoder -> forecast) with one change:
    #   encoder: fixed weights (position-only, group weights, equal weights) or heads removed;
    #   decoder: equal weights or heads removed;
    #   learned numbers of the N320 and O96 points replaced by their mean.
    # For each prognostic variable, f' the changed forecast, f the normal one, x the last input
    # state (persistence) and a the analysis 6 h later (normalised units), area-weighted means
    # over the N320 points, as in Beylich et al. 2026 (measure() below):
    #   skill = MSE(f' - a) / MSE(x - a)       (1 = persistence; compare with the normal forecast's)
    #   corr  = corr(f' - x, f - x)            (1 = the same 6-hour change as the normal forecast)
    # Tables: median over the variables.
    # Limit: one date, one 6-hour step, and the model never saw these changes in training.
    net, device = model.net, model.device
    processor_fp16(model, inputs)
    net.processor.to(device)
    net.decoder.to(device).float()
    x_last = inputs.x_last
    out_names, prognostic = output_names(model)
    in_idx = {v: i for i, v in enumerate(inputs.var_order)}
    prog = [v for v in prognostic if v in in_idx]
    oi = np.array([out_names[v] for v in prog])
    ii = np.array([in_idx[v] for v in prog])
    x_in = x_last[0, 0].numpy()[:, ii].astype(np.float64)                 # [grid, prognostic vars]

    path, verif, _ = verification_analysis(run, model, inputs, download=False)
    analysis = verif[:, ii].astype(np.float64) if verif is not None else None
    if analysis is None:
        print(f"No analysis file ({path}): no skill, only corr.")

    @torch.no_grad()
    def run_processor(x):
        o = net.processor(x.half(), batch_size=1, shard_shapes=[[x.shape[0], x.shape[1]]], model_comm_group=None)
        return (o.float() + x.float()).detach()

    # the spectrum variables that are not prognostic (tp): their columns of the last forecast, for measure
    ext_v = [v for v in dict.fromkeys(BLOCK_SPECTRA_VARS + HEAD_SPECTRA_VARS) if v not in prog and v in out_names]
    ext_i = np.array([out_names[v] for v in ext_v], dtype=int)
    _ext = {}

    @torch.no_grad()
    def to_forecast(y):
        o = net._assemble_output(y.to(device), x_last.to(device), batch_size=1, ensemble_size=1, dtype=torch.float32)
        o = o[0, 0].float().cpu().numpy()
        _ext["f"] = o[:, ext_i].astype(np.float64)
        return o[:, oi].astype(np.float64)

    def rms(a):
        """rms over the N320 points, area-weighted as in the training loss."""
        return np.sqrt(graph.area_mean(a ** 2))

    x_data = inputs.x_data_latent
    dec = decoder_chunked.run

    def rel(a, b):
        """|a - b| / |b|: the change at a component's own output."""
        return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))

    latent_ref = inputs.processor_input.float()

    def full_model(encoder_change=None, **decoder_change):
        latent = (latent_ref if encoder_change is None
                  else encoder_output(model, inputs, encoder_attention, **encoder_change))
        y = dec(run_processor(latent), x_data, **decoder_change)["y"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return to_forecast(y), rel(latent, latent_ref)

    imp = _Spectra(graph)
    # latitude bands for the band split of the head scores (area-weighted means inside each band)
    _lat = np.degrees(graph.data_latlon_rad[:, 0])
    _aw = np.ones(len(_lat)) if graph.area_weight is None else np.asarray(graph.area_weight, float)
    band_w = {b: _aw * ((_lat >= lo) & (_lat < hi)) for b, lo, hi in SCORE_BANDS}

    def band_mse(a):
        """area-weighted MSE inside each latitude band: {band: [variables]}."""
        return {b: (a ** 2 * w[:, None]).sum(0) / w.sum() for b, w in band_w.items()}
    f0, _ = full_model()
    incr = rms(f0 - x_in)
    persist = rms(x_in - analysis) ** 2 if analysis is not None else None    # MSE of persistence (the input state)
    persist_band = band_mse(x_in - analysis) if analysis is not None else None
    effect = {}

    def corr_change(f):
        """Area-weighted correlation of the 6-hour change of f with that of the normal forecast, per variable."""
        a, b = f - x_in, f0 - x_in
        a, b = a - graph.area_mean(a), b - graph.area_mean(b)
        return graph.area_mean(a * b) / np.sqrt(np.maximum(graph.area_mean(a * a) * graph.area_mean(b * b), 1e-30))

    def measure(name, f, local=np.nan):
        # As in Beylich et al. 2026 (arXiv:2610.24110), per variable, area-weighted:
        #   skill = MSE(f - analysis) / MSE(persistence - analysis), persistence = the input state
        #           (1 = persistence; compare with the normal forecast's value, the reference row);
        #   corr  = correlation of the 6-hour change of f with that of the normal forecast (1 = same).
        # Internal only: move = rms(f - normal) / rms(normal change), a size, to rank heads and for
        # amplification = move / local, local = the change at the changed block's own output.
        effect[name] = {"skill": rms(f - analysis) ** 2 / persist if analysis is not None else np.full(len(prog), np.nan),
                        # the MSE in the model's normalised units (each variable / its training std), as the loss
                        "mse": rms(f - analysis) ** 2 if analysis is not None else np.full(len(prog), np.nan),
                        "corr": corr_change(f), "move": rms(f - f0) / incr, "local": local}
        if analysis is not None and (name == NORMAL or (": head " in name and name.endswith(" removed"))):
            # the same skill inside each latitude band: band MSE(f - a) / band MSE(persistence - a)
            effect[name]["band_skill"] = {b: m / persist_band[b] for b, m in band_mse(f - analysis).items()}
        # the power spectrum of the normal forecast and of each mapper head removed (forecast_heads_removed_spectra)
        head_rm = ": head " in name and name.endswith(" removed")
        if name == NORMAL or head_rm:
            sv_ = (tuple(dict.fromkeys(BLOCK_SPECTRA_VARS + HEAD_SPECTRA_VARS)) if name == NORMAL
                   else HEAD_SPECTRA_VARS if head_rm else BLOCK_SPECTRA_VARS)
            effect[name]["spectrum"] = {v: imp.spectrum(f[:, prog.index(v)]) for v in sv_ if v in prog}
            for j, v in enumerate(ext_v):                  # tp: from the columns kept by to_forecast for this forecast
                if v in sv_:
                    effect[name]["spectrum"][v] = imp.spectrum(_ext["f"][:, j])

    measure(NORMAL, f0)
    if analysis is not None:
        print(f"normal forecast: MSE / MSE of persistence, median over {len(prog)} variables: "
              f"{np.median(effect[NORMAL]['skill']):.3f}")

    # encoder changes
    hr = head_redundancy
    n_he, n_hd = len(hr.removal_change), decoder_chunked.head_means.shape[0]
    by_size = np.argsort(hr.removal_change)
    enc_small, enc_large = sorted(int(h) for h in by_size[:n_he // 4]), sorted(int(h) for h in by_size[-(5 * n_he // 16):])
    enc_dev = x_data.device
    enc_changes = {}
    for key, label in (("position-only pattern of each head", "encoder: position-only weights"),
                       ("equal weights", "encoder: equal weights")):
        if key in head_patterns.fixed_variants:
            enc_changes[label] = dict(alpha_fixed=torch.as_tensor(head_patterns.fixed_variants[key], device=enc_dev,
                                                                  dtype=torch.float32))
    if hr.multi:
        enc_changes["encoder: one set of weights for each group"] = dict(
            alpha_fixed=group_alpha(encoder_attention.alpha, hr.multi, enc_dev))
    enc_changes[f"encoder: the {len(enc_small)} smallest heads removed {enc_small}"] = dict(remove_heads=tuple(enc_small), head_means=hr.head_means)
    enc_changes[f"encoder: the {len(enc_large)} largest heads removed {enc_large}"] = dict(remove_heads=tuple(enc_large), head_means=hr.head_means)
    enc_single = ({f"encoder: head {h} removed": dict(remove_heads=(h,), head_means=hr.head_means) for h in range(n_he)}
                  if SINGLE_ENCODER_HEADS else {})
    # the control of each head removal: a random change of the head's message with the same
    # size at each node (hooks.matched_random), so the information of the head is told apart
    # from how sensitive the rest of the model is to any change of that size
    enc_random = ({f"encoder: head {h} random, same size": dict(perturb_heads=(h,), head_means=hr.head_means)
                   for h in range(n_he)} if SINGLE_ENCODER_HEADS else {})
    t0 = time.time()
    # attention against MLP: all heads at their mean (the attention
    # sends no detail), the same with the node MLP skipped, and the MLP skipped alone
    all_he = tuple(range(n_he))
    enc_changes["encoder: all heads at their mean"] = dict(remove_heads=all_he, head_means=hr.head_means)
    enc_changes["encoder: all heads at their mean, MLP skipped"] = dict(remove_heads=all_he, head_means=hr.head_means,
                                                                         skip_mlp=True)
    enc_changes["encoder: MLP skipped"] = dict(skip_mlp=True)
    enc_all = {**enc_changes, **enc_single, **enc_random}
    for i, (name, change) in enumerate(enc_all.items()):
        measure(name, *full_model(encoder_change=change))
        if i == 0:
            print(f"one full model run: {time.time() - t0:.0f} s; {len(enc_all) - 1} more for the encoder")

    # decoder changes: the processor output is the normal one
    xp0 = run_processor(inputs.processor_input.float())

    y_ref = dec(xp0, x_data)["y"]

    def decoder_only(x_dst=None, **change):
        y = dec(xp0, x_data if x_dst is None else x_dst, **change)["y"]
        return to_forecast(y), rel(y, y_ref)

    hm_dec = decoder_chunked.head_means
    sm_dec = dec(xp0, x_data, want_output=False, want_means=True)["self_means"]       # mean self term of each head
    measure("decoder: equal weights", *decoder_only(equal_weights=True))
    for h in range(n_hd):
        measure(f"decoder: head {h} removed", *decoder_only(remove_heads=(h,), head_means=hm_dec))
        measure(f"decoder: head {h} random, same size", *decoder_only(perturb_heads=(h,), head_means=hm_dec))
        # the two routes of the head apart: "removed" above = the processor route P_h m_h at its mean (the self term
        # kept); here the local route P_h r_h at its mean (the message kept), and the two together
        measure(f"decoder: head {h} local route removed", *decoder_only(remove_self_heads=(h,), self_means=sm_dec))
        measure(f"decoder: head {h} both routes removed", *decoder_only(remove_heads=(h,), head_means=hm_dec,
                                                                        remove_self_heads=(h,), self_means=sm_dec))
    single_dec = np.array([np.median(effect[f"decoder: head {h} removed"]["move"]) for h in range(n_hd)])
    order_d = np.argsort(single_dec)
    dec_small, dec_large = sorted(int(h) for h in order_d[:n_hd // 2]), sorted(int(h) for h in order_d[-(n_hd // 4):])
    measure(f"decoder: the {len(dec_small)} smallest heads removed {dec_small}", *decoder_only(remove_heads=tuple(dec_small), head_means=hm_dec))
    measure(f"decoder: the {len(dec_large)} largest heads removed {dec_large}", *decoder_only(remove_heads=tuple(dec_large), head_means=hm_dec))
    all_hd = tuple(range(n_hd))
    measure("decoder: all heads at their mean", *decoder_only(remove_heads=all_hd, head_means=hm_dec))
    measure("decoder: all heads at their mean, MLP skipped",
            *decoder_only(remove_heads=all_hd, head_means=hm_dec, skip_mlp=True))
    measure("decoder: MLP skipped", *decoder_only(skip_mlp=True))

    # learned numbers (the N320 numbers are an input of the encoder and of the decoder; the O96 ones of the encoder only)
    def mean_cols(x, cols):
        x = x.clone()
        x[:, cols] = x[:, cols].mean(dim=0, keepdim=True)
        return x

    def encoded(x_d, x_h):
        with torch.no_grad():
            return run_encoder(model, inputs, x_data=x_d, x_hidden=x_h).float()

    h0, x_no_lrn = inputs.x_hidden_latent, None
    if inputs.n_learned:                                  # AIFS-ENS has no learned numbers (nodes, edges)
        x_no_lrn = mean_cols(x_data, inputs.cols_learned)
        measure("N320 learned numbers removed: encoder input only",
                to_forecast(dec(run_processor(encoded(x_no_lrn, h0)), x_data)["y"]))
        measure("N320 learned numbers removed: decoder input only", *decoder_only(x_dst=x_no_lrn))
        measure("O96 learned numbers removed (encoder input)",
                to_forecast(dec(run_processor(encoded(x_data, mean_cols(h0, slice(4, h0.shape[1])))), x_data)["y"]))
        # the learned numbers of the edges (the same for every date), to their mean over the edges: they go into the
        # scores and the messages of the mapper
        with torch.no_grad(), hooks.encoder_edge_change(net.encoder, "learned"):
            enc_no_edge = run_encoder(model, inputs).float()
        measure("encoder edge learned numbers removed", to_forecast(dec(run_processor(enc_no_edge), x_data)["y"]))
        del enc_no_edge
        with torch.no_grad():
            ea = net.decoder.trainable(net.decoder.edge_attr, 1).detach()
            n_fix = net.decoder.edge_attr.shape[1]
            ea[:, n_fix:] = ea[:, n_fix:].mean(dim=0, keepdim=True)
        measure("decoder edge learned numbers removed", *decoder_only(edge_attr=ea))
        del ea
        # the O96 learned numbers split into their stripes (waves k = 5-STRIPE_K_MAX
        # along each ring, see learned.code) and the rest
        lrn = h0[:, 4:].detach().float().cpu().numpy()
        hlat, hlon = graph.hidden_latlon_rad[:, 0].astype(np.float64), graph.hidden_latlon_rad[:, 1].astype(np.float64)
        stripes = torch.as_tensor(ring_band(hlat, hlon, lrn), dtype=h0.dtype, device=h0.device)
        mean = h0[:, 4:].mean(dim=0, keepdim=True)
        for name, part in ((f"O96 learned numbers: only the stripes (k 5-{STRIPE_K_MAX}) kept", mean + stripes),
                           (f"O96 learned numbers: the stripes (k 5-{STRIPE_K_MAX}) removed", h0[:, 4:] - stripes)):
            h = h0.clone()
            h[:, 4:] = part
            measure(name, to_forecast(dec(run_processor(encoded(x_data, h)), x_data)["y"]))

    # The 6-hour change in the input: T - 6 h replaced by T (no change in 6 hours; a realistic
    # state, unlike the mean), in the input of both paths, of the encoder only (processor
    # route) or of the decoder's local path only. The input is [T - 6 h | T | node attributes].
    nv = inputs.n_vars
    x_nochange = x_data.clone()
    x_nochange[:, :nv] = x_data[:, nv:2 * nv]
    measure("time: T - 6 h = T, both paths", to_forecast(dec(run_processor(encoded(x_nochange, h0)), x_nochange)["y"]))
    measure("time: T - 6 h = T, encoder only", to_forecast(dec(run_processor(encoded(x_nochange, h0)), x_data)["y"]))
    measure("time: T - 6 h = T, decoder local path only", *decoder_only(x_dst=x_nochange))

    del xp0, f0, x_no_lrn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = [n for n in effect if " head " not in n or "heads" in n]
    blocks = (("encoder", n_he if SINGLE_ENCODER_HEADS else 0), ("decoder", n_hd))
    print("Forecast with one change, skill (median over the variables): "
          + "; ".join(f"{n} {np.median(effect[n]['skill']):.3f}" for n in groups))

    # the numbers of the figure (saved, so that it can be redrawn with no model run: replot)
    ref_skill = np.median(effect[NORMAL]["skill"])
    classes = {"encoder": head_classes(head_redundancy.send_cos, geometry_vs_content.head_types),
               "decoder": head_classes(decoder_head_redundancy.send_cos, decoder_geometry_vs_content.head_types)}
    sections = [("encoder", [n for n in groups if n.startswith("encoder") and "learned numbers" not in n]),
                ("decoder", [n for n in groups if n.startswith("decoder") and "learned numbers" not in n]),
                ("learned numbers", [n for n in groups if "learned numbers" in n]),
                ("T-6 h input", [n for n in groups if n.startswith("time")])]
    names_all = [f"{b}: head {h} removed" for b, n_h in blocks for h in range(n_h)] + [n for _, ns in sections for n in ns]
    hr = dict(
        blocks=list(blocks), sections=sections,
        ratio={n: float(np.sqrt(np.median(effect[n]["skill"]) / ref_skill)) for n in names_all},
        corr={n: float(np.median(effect[n]["corr"])) for n in names_all},
        classes={b: {k: v for k, v in c.items() if k in ("colour", "type")} for b, c in classes.items()},
        # per variable, for each head removed: the MSE ratio (MSE with the change / MSE of the normal forecast) and
        # the MSE increase in units of the real 6-h change (skill with the change - normal skill; skill = MSE / MSE
        # of persistence), which does not exaggerate the variables with a small normal error (z_500, msl)
        variables=list(prog),
        mse_ratio={n: (effect[n]["skill"] / effect[NORMAL]["skill"]).tolist()
                   for n in names_all if n.endswith(" removed") and ": head " in n},
        mse_increase={n: (effect[n]["skill"] - effect[NORMAL]["skill"]).tolist()
                      for n in names_all if n.endswith(" removed") and ": head " in n},
        # the decoder heads, the routes apart: MSE ratio with the local route / both routes of one head at the mean
        route_mse_ratio={n: (effect[n]["skill"] / effect[NORMAL]["skill"]).tolist() for n in effect
                         if n.startswith("decoder: head ") and n.endswith((" local route removed", " both routes removed"))},
        # the MSE increase in normalised units (/ the variable's training variance): no bias to the variables with a
        # small normal error (MSE ratio) or with a small 6-h change (mse_increase)
        mse_norm_increase={n: (effect[n]["mse"] - effect[NORMAL]["mse"]).tolist()
                           for n in names_all if n.endswith(" removed") and ": head " in n},
        # the +6 h forecast spectrum with each head removed / the normal forecast's, by total wave number l
        spectra={n: {v: (np.asarray(effect[n]["spectrum"][v]) / np.maximum(np.asarray(effect[NORMAL]["spectrum"][v]),
                                                                            1e-30)).tolist()
                     for v in effect[NORMAL]["spectrum"]}
                 for n in names_all if n.endswith(" removed") and ": head " in n and "spectrum" in effect[n]})
    for block, n_h in blocks:          # one figure per block (blog figures 23, 24, 29 and 54, 55, 59)
        if n_h:
            sec = [(t, [n for n in ns if block in n]) for t, ns in sections]
            draw(out, f"forecast_heads_removed_{block}", dict(hr, blocks=[(block, n_h)], sections=[x for x in sec if x[1]]),
                 fn="forecast_heads_removed")
    if "band_skill" in effect[NORMAL]:
        # per latitude band, for each mapper: the MSE ratio and the tendency-error increase of each head removed
        hn = [n for n in names_all if n.endswith(" removed") and ": head " in n and "band_skill" in effect[n]]
        bsk = {n: {b: np.asarray(v).tolist() for b, v in effect[n]["band_skill"].items()} for n in hn + [NORMAL]}
        for block, n_h in blocks:
            if n_h:
                bd = dict(block=block, bands=[b for b, _, _ in SCORE_BANDS], normal=NORMAL, band_skill=bsk,
                          variables=list(prog),
                          ratio={n: float(np.sqrt(np.median(effect[n]["skill"]) / ref_skill)) for n in hn})
                draw(out, f"forecast_heads_removed_bands_{block}", bd, fn="forecast_heads_removed_bands")
                for fam in [f for f in BAND_FAMILIES[block] if any(v == f or v.startswith(f + "_") for v in prog)]:
                    # one figure per variable (skipped when the model has no such variable, e.g. q_50 in v2)
                    draw(out, f"forecast_heads_removed_bands_{block}_{fam}", dict(bd, family=fam),
                         fn="forecast_heads_removed_bands")
    spec_n = [n for n in names_all if n.endswith(" removed") and ": head " in n and "spectrum" in effect[n]]
    if spec_n:
        sv = list(effect[NORMAL]["spectrum"])
        for block, n_h in blocks:      # one figure per block (blog figures 27 and 58)
            bn = [n for n in spec_n if n.startswith(block)]
            if not bn:
                continue
            draw(out, f"forecast_heads_removed_spectra_{block}", dict(
                spectra={n: {v: (np.asarray(effect[n]["spectrum"][v]) / np.maximum(
                    np.asarray(effect[NORMAL]["spectrum"][v]), 1e-30)).tolist() for v in sv} for n in bn},
                power={**{n: {v: np.asarray(effect[n]["spectrum"][v]).tolist() for v in sv} for n in bn},
                       "normal": {v: np.asarray(effect[NORMAL]["spectrum"][v]).tolist() for v in sv}},
                ratio={n: float(np.sqrt(np.median(effect[n]["skill"]) / ref_skill)) for n in bn}),
                fn="forecast_heads_removed_spectra")


    # Head removal against the matched random change of the same size (the control):
    #   local = change at the block's own output (encoder output, decoder output);
    #   amplification = move / local (sizes);
    #   specific = (removed - normal) / (random - normal) of the skill (or of corr without an analysis):
    #   > 1 the head's information matters more than any change of that size; ~1 only the size matters.
    def med(name, key):
        return float(np.median(effect[name][key]))

    key = "skill" if analysis is not None else "corr"
    ref = med(NORMAL, key)
    blocks_h = [("encoder", [(f"encoder: head {h} removed", f"encoder: head {h} random, same size", str(h))
                             for h in range(n_he)] if SINGLE_ENCODER_HEADS else []),
                ("decoder", [(f"decoder: head {h} removed", f"decoder: head {h} random, same size", str(h))
                             for h in range(n_hd)])]
    for block, rows in blocks_h:                          # one figure per mapper, in its own folder
        if rows:
            draw(out, f"forecast_heads_vs_random_{block}", dict(
                block=block, key=key, ref=float(ref), labels=[lab for _, _, lab in rows],
                random=[float(med(rn, key)) for _, rn, _ in rows], removed=[float(med(rm, key)) for rm, _, _ in rows]),
                fn="heads_vs_random")

    # The 6-hour results for later steps and runs (medium_range reads them from here, so it
    # does not need forecast_test in the same run): median over the variables of each change.
    import json

    with open(out.path(EFFECTS_FILE), "w") as fh:
        json.dump({"key": key, "effects": {n: {k: float(np.median(e[k])) if k != "local" else float(e[k])
                                              for k in ("skill", "corr", "move", "local")} for n, e in effect.items()},
                   # per variable, for the mapper heads (removed / random) and the normal forecast: head_vs_random_vars
                   "variables": list(prog),
                   "skill_vars": {n: np.asarray(e["skill"], float).tolist() for n, e in effect.items()
                                  if n == NORMAL or (n.split(":")[0] in ("encoder", "decoder") and ": head " in n)}},
                  fh, indent=1)
    return effect


# ── spectra_by_block ──────────────────────────────────────────────────────
BLOCK_SPECTRA_VARS = ("z_500", "t_850", "10u", "tp")
# the +6 h spectra with each mapper head removed: also the variables that the decoder heads specialise in
HEAD_SPECTRA_VARS = ("z_500", "t_850", "2t", "skt", "sp", "tcw", "10u", "q_850", "tp")


# ── medium_range ───────────────────────────────────────────────────────────
SPECTRA_TRUNCATION = 639              # largest total wave number l (N320)
SPECTRA_L_EDGES = np.unique(np.geomspace(1, SPECTRA_TRUNCATION + 1, 36).astype(int))   # bins of l
O96_L = 2 * np.pi * 6371.0 / 104.0    # l of the O96 spacing (~104 km): ~385
MEDIUM_RANGE_CONTROL = "control: the normal model again"
# forecast_test's names of the changes that medium_range rolls out under another name
MEDIUM_RANGE_ANALYSIS_EVERY = 24      # hours between the analyses stored for the skill
MEDIUM_RANGE_CHUNKS = 4              # ANEMOI_INFERENCE_NUM_CHUNKS for the rollouts (fewer: faster, more memory)
MEDIUM_RANGE_CHUNKS_SAFE = 16        # used when a first step with MEDIUM_RANGE_CHUNKS runs out of GPU memory


_FIXED_MEANS: dict = {}




def _heads_path(mapper):
    """v2 mappers (shard_strategy "edges") do not call shard_output_seq: the mapper and its block use the "heads"
    path (with no process group the same numbers, no sharding). Returns the undo. v1: no shard_strategy, no change."""
    mods = [m for m in (mapper, mapper.proc) if getattr(m, "shard_strategy", None) == "edges"]
    for m in mods:
        m.shard_strategy = "heads"

    def _undo():
        for m in mods:
            m.shard_strategy = "edges"
    return _undo


def _record_fixed_means(runner, state) -> None:
    """The mean over the points of every head's message (encoder, decoder) in a one-step
    normal forecast, into _FIXED_MEANS, for the head changes of the rollouts."""
    net = runner.model.model
    _FIXED_MEANS.clear()
    undo = []
    for key, mapper in (("encoder", net.encoder), ("decoder", net.decoder)):
        blk, orig = mapper.proc, mapper.proc.shard_output_seq

        def _rec(out_, *a, key=key, orig=orig, **kw):
            _FIXED_MEANS.setdefault(key, out_.detach().float().mean(dim=0))
            return orig(out_, *a, **kw)
        blk.shard_output_seq = _rec
        undo.append(lambda blk=blk: blk.__dict__.pop("shard_output_seq", None))
        undo.append(_heads_path(mapper))
    try:
        for _ in runner.run(input_states=state, lead_time="6h"):
            pass
    finally:
        for u in undo:
            u()


_WEIGHT_FILES: dict = {}   # "encoder" / "decoder" -> the file of the distance-only weights, set by medium_range


def _fixed_weights(net, graph: Graph, block: str, kind: str):
    """(edge_index_ref, alpha [edges, heads] on the GPU) for 'equal', 'distance-only' or 'position-only' weights."""
    g = net._graph_data
    nd, nh = net._graph_name_data, net._graph_name_hidden
    src_t, dst_t = (nd, nh) if block == "encoder" else (nh, nd)
    et = next(e for e in g.edge_types if e[0] == src_t and e[2] == dst_t)
    mapper = net.encoder if block == "encoder" else net.decoder
    n_heads = mapper.proc.num_heads
    dev = next(net.parameters()).device
    if kind == "equal":
        ei = g[et]["edge_index"].cpu().numpy()
        w = 1.0 / np.bincount(ei[1], minlength=int(ei[1].max()) + 1)[ei[1]]
        alpha = np.repeat(w[:, None], n_heads, axis=1)
    elif kind == "position-only" or block == "encoder":                # saved by the encoder / decoder head_patterns
        f = np.load(_WEIGHT_FILES[(block, kind)])
        ei, alpha = f["edge_index"], f["alpha"]
    else:                                       # weight ~ distance^-p of each head, p from decoder_geometry
        power = np.load(_WEIGHT_FILES[("decoder", kind)])
        ei = g[et]["edge_index"].cpu().numpy()
        la, lo = np.radians(graph.data_latlon_deg[:, 0]), np.radians(graph.data_latlon_deg[:, 1])
        hla, hlo = np.radians(graph.hidden_latlon_deg[:, 0]), np.radians(graph.hidden_latlon_deg[:, 1])
        dist = np.maximum(metrics.great_circle_km(la[ei[1]], lo[ei[1]], hla[ei[0]], hlo[ei[0]]), 0.5)
        alpha = np.stack([dist ** -p for p in power], axis=1)
        alpha /= np.stack([np.bincount(ei[1], weights=alpha[:, h], minlength=graph.n_data)[ei[1]]
                           for h in range(alpha.shape[1])], axis=1)
    return mapper, ei, torch.as_tensor(np.asarray(alpha), device=dev, dtype=torch.float32)






def _medium_range_change(net, graph: Graph, name: str):
    """Apply one change to the anemoi-inference model; returns the function that undoes it."""
    if name.endswith(FIRST_STEP_ONLY):                  # the rollout loop undoes it after the first step
        return _medium_range_change(net, graph, name[:-len(FIRST_STEP_ONLY)])
    if " + " in name:                                   # several changes at once: "A + B"
        undos = [_medium_range_change(net, graph, part) for part in name.split(" + ")]
        return lambda: [u() for u in reversed(undos)]
    if name == MEDIUM_RANGE_CONTROL:
        return lambda: None
    if name == INPUT_NOISE:
        # random noise (normal, fixed seed) added to the weather columns of the encoder's N320 input:
        # [weather (normalised), sin/cos lat/lon (4), learned numbers] -> the noise on the weather columns only
        n_w = 2 * net.num_input_channels

        def _pre_noise(module, args, kwargs):
            data = list(args[0])
            x = data[0].clone()
            g = torch.Generator(device=x.device).manual_seed(0)
            x[..., :n_w] += INPUT_NOISE_STD * torch.randn(x[..., :n_w].shape, generator=g, device=x.device, dtype=x.dtype)
            data[0] = x
            return (tuple(data), *args[1:]), kwargs
        h_ = net.encoder.register_forward_pre_hook(_pre_noise, with_kwargs=True)
        return h_.remove
    if name == "decoder: local path off":
        # the decoder state of each N320 point without its local input: h = P attention_out + b
        # (as the decoder state): the self term lin_self(x_dst) gives 0, and the skip
        # x_dst added after the projection is taken off again. x_dst still forms the queries.
        blk = net.decoder.proc
        skip, pos = {}, {"i": 0}

        def _pre_block(module, args, kwargs):
            x = args[0] if args else kwargs["x"]
            skip["x"], pos["i"] = x[1], 0

        def _proj_out(module, inputs, output):          # the projection runs in chunks, in order
            n = output.shape[0]
            o = output - skip["x"][pos["i"]:pos["i"] + n].to(output.dtype)
            pos["i"] += n
            return o
        hs = [blk.register_forward_pre_hook(_pre_block, with_kwargs=True),
              blk.lin_self.register_forward_hook(lambda m, i, o: torch.zeros_like(o)),
              blk.projection.register_forward_hook(_proj_out)]
        return lambda: [h_.remove() for h_ in hs]
    w = re.fullmatch(r"(encoder|decoder): (equal|distance-only|position-only) weights", name)
    if w:
        # the attention weights of all heads fixed (at every step, every call): equal on the
        # sources of each point, or the distance-only pattern fitted to the real weights
        mapper, ei, alpha = _fixed_weights(net, graph, w.group(1), w.group(2))
        cm = hooks.mapper_change(mapper, ei, alpha_fixed=alpha)
        cm.__enter__()
        return lambda: cm.__exit__(None, None, None)
    m = re.fullmatch(r"(encoder|decoder): heads? ([\d, ]+) (removed|random, same size)", name)
    if m:
        # each head's message (all points, before the output projection) held at its FIXED mean
        # (_FIXED_MEANS, recorded once from the normal model: exactly a pruned model, the mean
        # folded into the bias), or, as the control, given a random change of the same size at
        # each point; mappers: in shard_output_seq, after the chunks are summed
        random = m.group(3) == "random, same size"
        key = m.group(1)
        blk = (net.encoder if key == "encoder" else net.decoder).proc
        hs = [int(h) for h in m.group(2).split(",")]
        orig = blk.shard_output_seq
        mean = _FIXED_MEANS[key]                                   # [heads, head_dim]

        def _change_heads(out_, *a, **kw):
            out_ = out_.clone()
            for h in hs:
                mh = mean[h].to(device=out_.device, dtype=out_.dtype)
                out_[:, h] = (out_[:, h] + hooks.matched_random(mh - out_[:, h], seed=h) if random else mh).to(out_.dtype)
            return orig(out_, *a, **kw)
        blk.shard_output_seq = _change_heads
        back = _heads_path(net.encoder if key == "encoder" else net.decoder)
        return lambda: (blk.__dict__.pop("shard_output_seq", None), back())
    raise ValueError(f"unknown medium-range change: {name}")


def _find_weight_files(out) -> None:
    """The fixed weights of the mappers (distance-only, position-only) saved by their steps for this date."""
    from aifs_lens.steps import decoder as _dec, encoder as _enc
    _WEIGHT_FILES.clear()
    for block, kind, fname, made_by in (
            ("encoder", "distance-only", _enc.DISTANCE_WEIGHTS_FILE, "encoder.head_patterns"),
            ("encoder", "position-only", _enc.POSITION_WEIGHTS_FILE, "encoder.head_patterns"),
            ("decoder", "distance-only", _dec.DISTANCE_POWERS_FILE, "decoder.decoder_geometry"),
            ("decoder", "position-only", _dec.POSITION_WEIGHTS_FILE, "decoder.decoder_head_patterns")):
        path = os.path.join(os.path.dirname(out.dir), block, fname)
        if os.path.exists(path):
            _WEIGHT_FILES[(block, kind)] = path
        else:
            print(f"{block}: {kind} weights not rolled out: {path} is not there (run {made_by} for this date)")


# ── mapper_heads_rollout ───────────────────────────────────────────────────
MAPPER_HEADS_HOURS = 120
MAPPER_HEADS_EXTRA = {"decoder": (3, 6, 7, 15)}     # heads rolled out in any case
ACTIVE_MIN, SILENT_MAX = 1.25, 1.05      # head groups: 6-h RMSE ratio of the head removed alone
INPUT_NOISE_STD = 0.01            # in normalised units: 1 % of the normalisation scale of each variable
INPUT_NOISE = f"encoder input: random noise, std {INPUT_NOISE_STD:g} (normalised units)"


@step("forecast", "mapper_heads_rollout",
      needs=("run", "capture.model", "capture.graph", "capture.inputs", "forecast_test", "encoder.head_patterns",
             "encoder.head_redundancy", "encoder.geometry_vs_content", "decoder.decoder_geometry",
             "decoder.decoder_head_patterns", "decoder.decoder_head_redundancy", "decoder.decoder_geometry_vs_content"))
def mapper_heads_rollout(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs, forecast_test,
                         head_patterns, head_redundancy, geometry_vs_content, decoder_geometry, decoder_head_patterns,
                         decoder_head_redundancy, decoder_geometry_vs_content) -> dict:
    """5-day rollouts of chosen mapper heads removed: for each class of heads, the one with the largest and the
    smallest 6-hour effect; with the equal, distance-only and position-only weights."""
    # The classes (head_classes): the groups of heads with similar messages, and the Dirichlet classes (distance,
    # direction, content). In each class of each kind, the head with the largest and the one with the smallest
    # 6-hour effect (forecast_test, |skill - normal skill|, median over the variables). Each chosen head removed
    # (held at its fixed mean) is rolled out alone, and the mappers with fixed weights. Plots: the error ratio
    # against the lead time (median over the variables) and the z_500 spectrum at +MAPPER_HEADS_HOURS h / analysis.
    import json
    eff = json.load(open(out.path(EFFECTS_FILE)))
    key, effect = eff["key"], eff["effects"]
    ref = effect[NORMAL][key] if key == "skill" else 1.0
    classes = {"encoder": head_classes(head_redundancy.send_cos, geometry_vs_content.head_types),
               "decoder": head_classes(decoder_head_redundancy.send_cos, decoder_geometry_vs_content.head_types)}
    chosen = {}                                                       # block -> {head: [the reasons it is chosen]}
    for block, cls in classes.items():
        size = {h: abs(effect[f"{block}: head {h} removed"][key] - ref) for h in range(len(cls["type"]))
                if f"{block}: head {h} removed" in effect}
        kinds = [(f"Dirichlet {t}", [h for h in size if cls["type"][h] == t]) for t in HEAD_TYPE_HATCH]
        kinds += [(f"group {i + 1}", [h for h in g if h in size]) for i, g in enumerate(cls["groups"])]
        chosen[block] = {}
        for kname, hs in kinds:
            if not hs:
                continue
            for tag, h in (("largest", max(hs, key=size.get)), ("smallest", min(hs, key=size.get))):
                chosen[block].setdefault(h, []).append(f"{kname}: {tag}" + ("" if len(hs) > 1 else " (alone)"))
        for h in MAPPER_HEADS_EXTRA.get(block, ()):
            if h < len(cls["type"]):
                chosen[block].setdefault(h, []).append("asked for")
        for h in range(len(cls["type"])):                       # all the heads, each removed alone
            chosen[block].setdefault(h, []).append("all heads")
        print(f"{block}: heads rolled out, with the reasons: " + "; ".join(
            f"{h} ({', '.join(r)})" for h, r in sorted(chosen[block].items())))
    # the references: one random head (the encoder head with the largest 6-h effect, its output replaced by random
    # values of the same size) and random noise on the encoder input at the first step only
    rand_head = max((h for h in chosen["encoder"]),
                    key=lambda h: abs(effect[f"encoder: head {h} removed"][key] - ref)) if chosen["encoder"] else None
    noise = INPUT_NOISE + FIRST_STEP_ONLY
    _find_weight_files(out)
    changes = [f"{b}: {w} weights" for b in ("encoder", "decoder") for w in ("equal", "distance-only", "position-only")
               if w == "equal" or (b, w.split()[0]) in _WEIGHT_FILES]
    changes += [f"{b}: head {h} removed" for b in ("encoder", "decoder") for h in sorted(chosen[b])]
    # the head groups by the 6-h RMSE ratio of each head removed alone (sqrt of the MSE ratio): active >= ACTIVE_MIN,
    # silent <= SILENT_MAX, the rest "not in group". Removed together: active; silent; silent + not in group.
    group_names = {}
    for b in ("encoder", "decoder"):
        r = {h: np.sqrt(effect[f"{b}: head {h} removed"][key] / ref) for h in range(len(classes[b]["type"]))
             if f"{b}: head {h} removed" in effect}
        act = [h for h in r if r[h] >= ACTIVE_MIN]
        sil = [h for h in r if r[h] <= SILENT_MAX]
        rest = sorted(set(sil) | (set(r) - set(act)))
        print(f"{b}: active {act}, silent {sil}, silent + not in group {rest}")
        group_names[b] = [f"{b}: heads {', '.join(map(str, g))} removed" if g else None for g in (act, sil, rest)]
        changes += [g for g in group_names[b] if g]
    changes += ([f"encoder: head {rand_head} random, same size"] if rand_head is not None else []) + [noise]
    groups_only = os.environ.get("AIFS_JLENS_ROLLOUT_GROUPS_ONLY") == "1"    # only the normal model and the groups:
    if groups_only:                                                         # writes only the RMSE table
        changes = [c for c in changes if ": heads " in c]
    res = _with_runner(lambda runner_cls: _medium_range(run, model, graph, inputs, runner_cls, changes,
                                                        MAPPER_HEADS_HOURS), model)

    skill = res["skill"]
    rn = res["rmse_norm"]              # RMSE in normalised units, median over the variables: replot data
    # skill as in forecast_test, per variable then the median: sqrt(median over the variables of MSE / MSE(persistence))
    out.table([dict(change=n, lead_h=l, rmse_norm=float(np.median(list(rn[n][l].values()))),
                    rmse_skill=float(np.sqrt(np.median(list(skill[n][l].values())))))
               for n in rn for l in sorted(rn[n])], "forecast_mapper_heads_rollout_rmse")
    if groups_only:
        return {}
    leads = sorted(skill.get("normal", {}))

    def ratio(n):          # RMSE ratio: sqrt of the MSE ratio, median over the variables
        return [np.sqrt(np.median([skill[n][l][v] / max(skill["normal"][l][v], 1e-30) for v in skill["normal"][l]
                                   if v in skill[n][l]])) if l in skill.get(n, {}) else np.nan for l in leads]

    rows = []
    for block in ("encoder", "decoder"):
        names = [f"{block}: {w} weights" for w in ("equal", "distance-only", "position-only")] + [MEDIUM_RANGE_CONTROL]
        names += [n for n in skill if n.startswith(f"{block}: head")]
        names += [n for n in (f"encoder: head {rand_head} random, same size", noise) if block == "encoder"]
        rows += [{"block": block, "change": n, **{f"rmse_ratio_{l}h": v for l, v in zip(leads, ratio(n))}}
                 for n in dict.fromkeys(names) if n in skill]
        # blog figure 25 / 56: each head removed alone, RMSE ratio against lead time
        heads = {n.split(": ", 1)[1]: ratio(n) for n in skill if re.fullmatch(rf"{block}: head \d+ removed", n)}
        if heads:
            draw(out, f"forecast_mapper_heads_rollout_{block}_heads", dict(
                leads=leads, lines=heads, title=f"{block}, each head removed alone: RMSE ratio against the analysis "
                f"({inputs.timestamp[:13]})\nsquare root of the median over the variables of the MSE ratio"),
                fn="mapper_rollout_heads")
        # blog figures 26 and A4 / A13: the head groups removed together (active, silent, silent + not in group)
        groups = [(lab, g) for lab, g in zip(("active", "silent", "silent + not in group"), group_names[block]) if g in skill]
        if groups:
            lines = {f"{lab}: {g.split(': ', 1)[1]}": ratio(g) for lab, g in groups}
            draw(out, f"forecast_mapper_heads_rollout_{block}_groups", dict(
                leads=leads, lines=lines, title=f"{block}, groups of heads removed together: RMSE ratio against the "
                f"analysis ({inputs.timestamp[:13]})\nsquare root of the median over the variables of the MSE ratio"),
                fn="mapper_rollout_groups")
            rm = {n: [float(np.median(list(rn[n][l].values()))) if l in rn.get(n, {}) else np.nan for l in leads]
                  for n in ["normal"] + [g for _, g in groups]}
            lines = {"normal model": rm["normal"], **{f"{lab}: {g.split(': ', 1)[1]}": rm[g] for lab, g in groups}}
            draw(out, f"forecast_mapper_heads_rollout_{block}_groups_rmse", dict(
                leads=leads, lines=lines, ylabel="RMSE (normalised units)",
                title=f"{block}, groups of heads removed together: RMSE against the analysis ({inputs.timestamp[:13]})"
                      "\nmedian over the variables of the RMSE (each variable / its training std)"),
                fn="mapper_rollout_groups")
    out.table(rows, "forecast_mapper_heads_rollout")
    return {"chosen": chosen}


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


# ── head_summary ───────────────────────────────────────────────────────────
@step("forecast", "head_summary",
      needs=("forecast_test", "encoder.head_measures", "encoder.dirichlet", "encoder.head_sends", "decoder.decoder_entropy",
             "decoder.decoder_dirichlet", "decoder.decoder_head_sends", "decoder.decoder_head_output_sizes"))
def head_summary(out, forecast_test, head_measures, dirichlet, head_sends, decoder_entropy, decoder_dirichlet,
                 decoder_head_sends, decoder_head_output_sizes) -> dict:
    """For each mapper: the size of each head (matrices, message, update; for the decoder also after the output
    layer) with its +6 h effect (encoder_head_sizes, decoder_head_sizes), and five measures per head in one figure
    (encoder_head_profile, decoder_head_profile): normalised entropy, Dirichlet ratio, hub share / equal share,
    update size and the +6 h RMSE ratio with the head removed."""
    import json
    eff = json.load(open(out.path(EFFECTS_FILE)))
    key, effect = eff["key"], eff["effects"]
    ref = effect[NORMAL][key]
    for block, meas, dirich, sizes in (("encoder", head_measures.measures, dirichlet, head_sends),
                                       ("decoder", decoder_entropy.measures, decoder_dirichlet,
                                        {**decoder_head_sends, **decoder_head_output_sizes})):
        H = len(sizes["upd_rms"])
        eff6 = [float(np.sqrt(effect[f"{block}: head {h} removed"][key] / ref)) if f"{block}: head {h} removed" in effect
                else float("nan") for h in range(H)]
        draw(out, f"{block}_head_sizes", dict(sizes, block=block.capitalize(), effect6=eff6), fn="head_sizes")
        draw(out, f"{block}_head_profile", dict(block=block, measures=[
            ("normalised\nentropy", np.asarray(meas["normalized_entropy"], float).tolist()),
            ("Dirichlet ratio\n(to equal weights)", np.asarray(dirich.ratio, float).tolist()),
            ("hub share /\nequal share", (np.asarray(meas["hub_half_weight_share"], float)
                                          / meas["hub_half_weight_share_equal"]).tolist()),
            ("update size\n|P_h(m + r)| (RMS)", list(sizes["upd_rms"])),
            ("+6 h RMSE ratio,\nhead removed", eff6)]), fn="head_profile")
    return {}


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


# ── head_mechanisms ────────────────────────────────────────────────────────
MECH_HEADS = (("encoder", 4), ("encoder", 15))       # 4: Dirichlet direction, 15: distance; both large
MECH_HEADS_DECODER = (("decoder", 10), ("decoder", 3))  # 10: large at once; 3: small at 6 h, large later (orography)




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


def _run_mechanisms(out, run, model, graph, inputs, heads, tag) -> dict:
    block = heads[0][0]
    names = [f"{b}: head {h} removed" for b, h in heads]
    changes = []
    for n in names:
        changes += [n, n + FIRST_STEP_ONLY, n.replace(" removed", " random, same size"),
                    n + ", LN frozen" + FIRST_STEP_ONLY, n + ", MLP fixed" + FIRST_STEP_ONLY]
    res = _with_runner(lambda runner_cls: _medium_range(run, model, graph, inputs, runner_cls, changes,
                                                        MAPPER_HEADS_HOURS), model)
    skill = res["skill"]
    leads = sorted(skill.get("normal", {}))

    def ratio(n):
        return [float(np.sqrt(np.median([skill[n][l][v] / max(skill["normal"][l][v], 1e-30) for v in skill["normal"][l]
                                         if v in skill[n][l]]))) if l in skill.get(n, {}) else np.nan for l in leads]
    R, rows = {}, []
    for n in names:
        for key, c in (("removed", n), ("first", n + FIRST_STEP_ONLY), ("random", n.replace(" removed", " random, same size")),
                       ("LN", n + ", LN frozen" + FIRST_STEP_ONLY), ("MLP", n + ", MLP fixed" + FIRST_STEP_ONLY)):
            if c in skill:
                R[(n, key)] = ratio(c)
    if MEDIUM_RANGE_CONTROL in skill:
        R[("control", "control")] = ratio(MEDIUM_RANGE_CONTROL)
    for c in skill:
        if c != "normal":
            rows.append({"change": c, **{f"rmse_ratio_{l}h": v for l, v in zip(leads, ratio(c))}})
    draw(out, f"forecast_{tag}", dict(leads=leads, ratio=R, heads=names, block=block), fn="mechanisms")
    out.table(rows, f"forecast_{tag}")
    return {"heads": heads}


def _mech_heads(out, model: LoadedModel, heads):
    """MECH_HEADS are heads of AIFS 1.1 (16 heads). Another model: the 2 heads of that mapper with the largest 6-h effect
    on this date (forecast_test)."""
    import json
    block = heads[0][0]
    n_h = getattr(model.net, block).proc.num_heads
    if n_h == 16:
        return heads
    with open(out.path(EFFECTS_FILE)) as fh:
        e = json.load(fh)
    size = {h: abs(e["effects"][f"{block}: head {h} removed"][e["key"]] - e["effects"][NORMAL][e["key"]]) for h in range(n_h)}
    best = sorted(size, key=size.get)[::-1][:2]
    print(f"{block}: the 2 heads with the largest 6-h effect: {best}")
    return tuple((block, h) for h in best)


@step("forecast", "head_mechanisms", needs=("run", "capture.model", "capture.graph", "capture.inputs"))
def head_mechanisms(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs) -> dict:
    """Why does removing one encoder head do so much harm? For MECH_HEADS: at +6 h, the head removed (held at its
    mean), and the same with the LayerNorms frozen, with the encoder MLP update fixed, and a random change of the same
    size; and 5-day rollouts: removed at every step, removed at the first step only (then the normal model), random."""
    return _run_mechanisms(out, run, model, graph, inputs, _mech_heads(out, model, MECH_HEADS), "head_mechanisms")


@step("forecast", "decoder_head_mechanisms", needs=("run", "capture.model", "capture.graph", "capture.inputs"))
def decoder_head_mechanisms(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs) -> dict:
    """As head_mechanisms, for the decoder heads MECH_HEADS_DECODER (LN frozen: only the decoder block's LayerNorms)."""
    return _run_mechanisms(out, run, model, graph, inputs, _mech_heads(out, model, MECH_HEADS_DECODER), "decoder_head_mechanisms")


# ── head_regions ───────────────────────────────────────────────────────────


_ANALYSES_CHECKED: set = set()


def _store_analyses(run, model: LoadedModel, t0, hours: int) -> None:
    """Download and keep the analysis every MEDIUM_RANGE_ANALYSIS_EVERY h of the rollout, as
    aifs_snap_verif_<valid>.pt in the cache (the valid time only); the ones already there or not out yet are skipped."""
    import datetime as _dt
    import os

    from aifs_lens.data import download_real_snapshot, snapshot_is_current

    if run.options.get("download_analyses") is False:
        return
    key = (str(run.cache_dir), t0, hours)
    if key in _ANALYSES_CHECKED:                                        # once per run: both rollout steps use it
        return
    _ANALYSES_CHECKED.add(key)
    latest = _dt.datetime.utcnow() - _dt.timedelta(hours=9)          # open data appears some hours after the time
    for lead in range(MEDIUM_RANGE_ANALYSIS_EVERY, hours + 1, MEDIUM_RANGE_ANALYSIS_EVERY):
        valid = t0 + _dt.timedelta(hours=lead)
        path = os.path.join(run.cache_dir, f"aifs_snap_verif_{valid:%Y%m%d%H}.pt")
        if valid > latest or (os.path.isfile(path) and snapshot_is_current(path)):
            continue
        try:
            download_real_snapshot(path, date=f"{valid:%Y%m%d}", time=f"{valid:%H%M}", ckpt_path=model.ckpt, verbose=False,
                                   single_time=True)
            print(f"stored the analysis of {valid:%Y-%m-%d %H}Z (+{lead} h): {path}")
        except Exception as e:
            print(f"no analysis for {valid:%Y-%m-%d %H}Z (+{lead} h): {str(e).splitlines()[0][:160]}")


def _set_chunks(anemoi_block, n: int) -> None:
    """The mappers in n parts (anemoi-models 0.6 reads a variable of its own for the mappers)."""
    anemoi_block.NUM_CHUNKS_INFERENCE = n
    if hasattr(anemoi_block, "NUM_CHUNKS_INFERENCE_MAPPER"):
        anemoi_block.NUM_CHUNKS_INFERENCE_MAPPER = n


def _with_runner(fn, model: LoadedModel):
    """``fn(SimpleRunner)`` with the GPU free for anemoi-inference and its mappers in chunks."""
    import anemoi.models.layers.block as anemoi_block
    from anemoi.inference.runners.simple import SimpleRunner

    model.net.cpu()                                                    # the GPU for the runner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # The mappers in chunks of destination points during the rollouts only (the same
    # result; all 1.6 M decoder edges at once do not fit on a 23 GB GPU). anemoi-models
    # reads ANEMOI_INFERENCE_NUM_CHUNKS once into this module variable, used at each call.
    import inspect
    if "input_states" not in inspect.signature(SimpleRunner.run).parameters:   # anemoi-inference < 0.12 (venv v2)
        class SimpleRunner(SimpleRunner):                                       # noqa: F811
            def run(self, *, input_states, **kw):
                return super().run(input_state=input_states, **kw)
    chunks_before = anemoi_block.NUM_CHUNKS_INFERENCE
    _set_chunks(anemoi_block, MEDIUM_RANGE_CHUNKS)
    try:
        return fn(SimpleRunner)
    finally:
        _set_chunks(anemoi_block, chunks_before)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.net.to(model.device)


def _medium_range(run, model: LoadedModel, graph: Graph, inputs: EncoderInputs, SimpleRunner, changes: list[str],
                  hours: int) -> dict:
    """Rollouts to +hours h with anemoi-inference: the normal model, then the model with each change. Returns, per
    change (and "normal") and lead time where an analysis is stored, per variable: skill = MSE(forecast - analysis) /
    MSE(persistence - analysis) (as forecast_test; persistence = the state at the start; area-weighted), and
    rmse_norm = the RMSE against the analysis in normalised units."""
    import datetime as _dt
    import os

    runner = SimpleRunner(model.ckpt, device="cuda" if torch.cuda.is_available() else "cpu")
    imodel = runner.model
    net = imodel.model
    hooks.fix_noise(net)                                  # AIFS-ENS: the same noise in every rollout; 1.1: nothing
    n2i = imodel.data_indices.name_to_index
    norm = next(m for m in imodel.pre_processors.modules() if type(m).__name__ == "InputNormalizer")
    mul_all = norm._norm_mul.detach().cpu().numpy().astype(np.float64)
    add_all = norm._norm_add.detach().cpu().numpy().astype(np.float64)

    t0 = _dt.datetime.fromisoformat(inputs.timestamp)
    x = inputs.x_snapshot[0, :, 0].detach().cpu().numpy().astype(np.float64)   # [2, n_data, vars] normalised
    fields = {v: ((x[:, :, i] - add_all[n2i[v]]) / mul_all[n2i[v]]).astype(np.float32)
              for i, v in enumerate(inputs.var_order)}
    state = dict(date=t0, latitudes=graph.data_latlon_deg[:, 0].astype(np.float64),
                 longitudes=graph.data_latlon_deg[:, 1].astype(np.float64), fields=fields)

    def analysis(valid):
        for name in (f"aifs_snap_verif_{valid:%Y%m%d%H}.pt", f"aifs_snap_{valid:%Y%m%d%H}.pt"):
            p = os.path.join(run.cache_dir, name)
            if os.path.isfile(p):
                d = load_state(p)[0][0, -1, 0].float().numpy()
                return {v: d[:, i] for i, v in enumerate(inputs.var_order)}
        return None

    def rollout(name):
        tm = time.time()
        for s in runner.run(input_states=state, lead_time=f"{hours}h"):
            yield int(round((s["date"] - t0).total_seconds() / 3600)), s["fields"]
        print(f"  {name}: {hours // 6} steps in {time.time() - tm:.0f} s")

    changes = [MEDIUM_RANGE_CONTROL] + [c for c in changes if c != MEDIUM_RANGE_CONTROL]
    # one 6-hour step first: if the mappers in MEDIUM_RANGE_CHUNKS parts do not fit on this GPU, use more
    # parts for every rollout (one step needs about the same memory for every change)
    import anemoi.models.layers.block as anemoi_block
    try:
        for _ in runner.run(input_states=state, lead_time="6h"):
            pass
        print(f"the mappers in {anemoi_block.NUM_CHUNKS_INFERENCE} parts during the rollouts")
    except torch.cuda.OutOfMemoryError:
        _set_chunks(anemoi_block, MEDIUM_RANGE_CHUNKS_SAFE)
        torch.cuda.empty_cache()
        print(f"out of GPU memory with {MEDIUM_RANGE_CHUNKS} parts: the mappers in {MEDIUM_RANGE_CHUNKS_SAFE} parts")
    _store_analyses(run, model, t0, hours)
    if any(" head" in c for c in changes):
        _record_fixed_means(runner, state)
        print("fixed head means recorded from a one-step normal forecast")
    print(f"rollout from {t0:%Y-%m-%d %H}Z to +{hours} h with anemoi-inference")

    def phys(f, v):
        return np.asarray(f[v], dtype=np.float64) * mul_all[n2i[v]] + add_all[n2i[v]]

    def mse(a, b):
        return float(graph.area_mean((a - b) ** 2))

    init = {v: x[-1, :, i] for i, v in enumerate(inputs.var_order)}                # the state at the start
    truth, skill, persist = {}, {}, {}
    leads = []
    for lead, f in rollout("normal"):
        leads.append(lead)
        a = analysis(t0 + _dt.timedelta(hours=lead))
        if a is not None:
            truth[lead] = a
            persist[lead] = {v: mse(init[v], a[v]) for v in f if v in n2i and v in a and v in init}
            skill.setdefault("normal", {})[lead] = {v: mse(phys(f, v), a[v]) / max(p_, 1e-30)
                                                    for v, p_ in persist[lead].items()}
    print(f"analyses in the cache for the lead times: {sorted(truth) or 'none'}")
    for name in changes:
        undo = _medium_range_change(net, graph, name)
        try:
            for lead, f in rollout(name):
                if lead in truth:
                    skill.setdefault(name, {})[lead] = {v: mse(phys(f, v), truth[lead][v]) / max(p_, 1e-30)
                                                        for v, p_ in persist[lead].items()}
                if name.endswith(FIRST_STEP_ONLY) and lead == min(leads):     # the normal model from step 2 on
                    undo()
                    undo = lambda: None                                       # noqa: E731
        finally:
            undo()
    del runner, imodel, net
    print("\nskill = MSE / MSE of persistence (the state at the start), median over the variables")
    for name in ["normal"] + changes:
        print(f" {name:56s}" + "".join(f"  +{l}h {np.median(list(skill[name][l].values())):.3f}"
                                       for l in sorted(skill.get(name, {}))))
    # RMSE against the analysis in normalised units (each variable times its normalisation scale)
    rmse_norm = {n: {l: {v: float(np.sqrt(r * persist[l][v]) * abs(mul_all[n2i[v]])) for v, r in sv.items()}
                     for l, sv in sk.items()} for n, sk in skill.items()}
    return dict(leads=leads, skill=skill, rmse_norm=rmse_norm)


















class _Spectra:
    """Power spectra by total wave number l on the N320 grid (spherical-harmonic transform)."""

    def __init__(self, graph: Graph):
        from aifs_lens.utils.sht import SphericalHarmonicTransform

        # spherical-harmonic transform of the reduced Gaussian grid: the points come ring by ring
        # (pole to pole), longitude rising from 0 in each ring
        lat = np.round(graph.data_latlon_deg[:, 0], 6)
        starts = np.flatnonzero(np.r_[True, lat[1:] != lat[:-1]])
        n_ring = np.diff(np.r_[starts, len(lat)])
        assert len(np.unique(lat)) == len(starts), "the N320 points are not stored ring by ring"
        self.sht = SphericalHarmonicTransform(lons_per_lat=[int(n) for n in n_ring],
                                              truncation=min(SPECTRA_TRUNCATION, len(n_ring) - 1))

    def spectrum(self, field) -> np.ndarray:
        """Power by total wave number l (sum over m of |a_lm|^2), l = 0 .. truncation."""
        dev = next(iter(self.sht.buffers()), torch.zeros(0)).device
        c = self.sht(torch.as_tensor(field[None], dtype=torch.float32, device=dev))
        return (c.real ** 2 + c.imag ** 2).sum(-1)[0].double().cpu().numpy()


# ── the heads rolled out by medium_range ─────────────────────────────────────
NORMAL = "normal forecast (no change)"   # the reference row of forecast_test
EFFECTS_FILE = "forecast_effects.json"   # forecast_test's medians, read by medium_range
FIRST_STEP_ONLY = " (first step only)"


# ── read_write ─────────────────────────────────────────────────────────────
# Read and write directions in the latent, with all the cached dates (as in Fear et al. 2025, "Physics Steering"):
# every latent is z-scored at its node with the node's mean and std over the dates, and every variable too; the read
# direction of a variable = the mean z-scored latent where its z-scored anomaly > RW_Z minus where it is < -RW_Z
# (about the top and bottom 10 % for a normal distribution). Encoder side: the encoder output and the input
# variables at T. Decoder side: the decoder's latent input (processor output + latent skip) and the predicted
# output variables at +6 h. The variables are taken at the N320 point nearest to each O96 node.
# Write directions (on this date): encoder = the encoder output change for a uniform change of the variable
# (central difference); decoder = the row of G, the change of the variable's output for a uniform change of each
# latent channel (mean over RW_G_REGIONS regions); both in the z-scored units of the latent.




