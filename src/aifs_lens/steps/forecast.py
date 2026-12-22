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

from aifs_lens.steps import hooks
from aifs_lens.steps.capture import (
    DecoderChunked, EncoderInputs, Graph, LoadedModel, MapperAttention, processor_fp16, run_encoder,
    verification_analysis,
)
from aifs_lens.steps.decoder import output_names
from aifs_lens.steps.encoder import HeadPatterns, HeadRedundancy, encoder_output, group_alpha
from aifs_lens.steps.metrics import STRIPE_K_MAX, ring_band
from aifs_lens.run.pipeline import step
from aifs_lens.plotting.replot import draw
from aifs_lens.steps.rollout import (FIRST_STEP_ONLY, INPUT_NOISE, MEDIUM_RANGE_CONTROL, _Spectra, _WEIGHT_FILES, _find_weight_files,
                                     _medium_range, _with_runner)
from aifs_lens.plotting.forecast_figures import ACTIVE_MIN, HEAD_TYPE_COLOUR, SILENT_MAX  # (also registers the figures)

SINGLE_ENCODER_HEADS = True          # False: only the groups of heads (16 full model runs fewer)
# Tests only (tests/test_diagnostics_fake_model.py): run only the first HEADS_RUN heads of each mapper alone (and their
# random controls); the other heads get a COPY of the result of head (h % HEADS_RUN), so that the later steps still
# have a value for every head. None (all real runs): every head is run.
HEADS_RUN = None


def _copy_head_results(effect, block, n_h):
    """HEADS_RUN set: the heads not run get the results of head h % HEADS_RUN (tests only, see HEADS_RUN)."""
    if HEADS_RUN is None:
        return
    for h in range(HEADS_RUN, n_h):
        for kind in ("removed", "random, same size"):
            src = f"{block}: head {h % HEADS_RUN} {kind}"
            if src in effect:
                effect[f"{block}: head {h} {kind}"] = effect[src]


HEAD_TYPE_HATCH = {"distance": "", "direction": "//", "content": ".."}


# distinct colours for the groups of heads; no black, grey or red (black/grey: references; red: the normal model)
GROUP_COLOURS = [plt.cm.tab10(i) for i in (0, 1, 2, 4, 5, 6, 8, 9)] + [plt.cm.tab20(i) for i in (1, 3, 5, 9, 11, 13, 17, 19)]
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


SCORE_BANDS = (("SH polar", -90.1, -50.0), ("SH mid-lat.", -50.0, -20.0), ("tropics", -20.0, 20.0),
               ("NH mid-lat.", 20.0, 50.0), ("NH polar", 50.0, 90.1))     # latitude, degrees
BAND_FAMILIES = {"encoder": ("z_500", "u_200", "q_50"), "decoder": ("z_500", "u_200", "w_250")}     # the band figure also for each of these variables alone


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
    enc_single = ({f"encoder: head {h} removed": dict(remove_heads=(h,), head_means=hr.head_means) for h in range(n_he if HEADS_RUN is None else HEADS_RUN)}
                  if SINGLE_ENCODER_HEADS else {})
    # the control of each head removal: a random change of the head's message with the same
    # size at each node (hooks.matched_random), so the information of the head is told apart
    # from how sensitive the rest of the model is to any change of that size
    enc_random = ({f"encoder: head {h} random, same size": dict(perturb_heads=(h,), head_means=hr.head_means)
                   for h in range(n_he if HEADS_RUN is None else HEADS_RUN)} if SINGLE_ENCODER_HEADS else {})
    t0 = time.time()
    # attention against MLP: all heads at their mean (the attention sends no detail), the same with the node MLP
    # also at its mean over the nodes (mean of the normal pass), and the MLP at its mean alone
    all_he = tuple(range(n_he))
    rec_mlp = {}
    encoder_output(model, inputs, encoder_attention, record_mlp=rec_mlp)
    mlp_enc = rec_mlp["mlp_mean"].to(enc_dev)
    enc_changes["encoder: all heads at their mean"] = dict(remove_heads=all_he, head_means=hr.head_means)
    enc_changes["encoder: all heads and MLP at their mean"] = dict(remove_heads=all_he, head_means=hr.head_means,
                                                                    mlp_mean=mlp_enc)
    enc_changes["encoder: MLP at its mean"] = dict(mlp_mean=mlp_enc)
    enc_all = {**enc_changes, **enc_single, **enc_random}
    for i, (name, change) in enumerate(enc_all.items()):
        measure(name, *full_model(encoder_change=change))
        if i == 0:
            print(f"one full model run: {time.time() - t0:.0f} s; {len(enc_all) - 1} more for the encoder")
    _copy_head_results(effect, "encoder", n_he)

    # decoder changes: the processor output is the normal one
    xp0 = run_processor(inputs.processor_input.float())

    r_ref = dec(xp0, x_data, want_means=True)
    y_ref, mlp_dec = r_ref["y"], r_ref["mlp_mean"]

    def decoder_only(x_dst=None, **change):
        y = dec(xp0, x_data if x_dst is None else x_dst, **change)["y"]
        return to_forecast(y), rel(y, y_ref)

    hm_dec = decoder_chunked.head_means
    measure("decoder: equal weights", *decoder_only(equal_weights=True))
    for h in range(n_hd if HEADS_RUN is None else HEADS_RUN):
        measure(f"decoder: head {h} removed", *decoder_only(remove_heads=(h,), head_means=hm_dec))
        measure(f"decoder: head {h} random, same size", *decoder_only(perturb_heads=(h,), head_means=hm_dec))
    _copy_head_results(effect, "decoder", n_hd)
    single_dec = np.array([np.median(effect[f"decoder: head {h} removed"]["move"]) for h in range(n_hd)])
    order_d = np.argsort(single_dec)
    dec_small, dec_large = sorted(int(h) for h in order_d[:n_hd // 2]), sorted(int(h) for h in order_d[-(n_hd // 4):])
    measure(f"decoder: the {len(dec_small)} smallest heads removed {dec_small}", *decoder_only(remove_heads=tuple(dec_small), head_means=hm_dec))
    measure(f"decoder: the {len(dec_large)} largest heads removed {dec_large}", *decoder_only(remove_heads=tuple(dec_large), head_means=hm_dec))
    all_hd = tuple(range(n_hd))
    measure("decoder: all heads at their mean", *decoder_only(remove_heads=all_hd, head_means=hm_dec))
    measure("decoder: all heads and MLP at their mean",
            *decoder_only(remove_heads=all_hd, head_means=hm_dec, mlp_mean=mlp_dec))
    measure("decoder: MLP at its mean", *decoder_only(mlp_mean=mlp_dec))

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


# ── mapper_heads_rollout ───────────────────────────────────────────────────
MAPPER_HEADS_HOURS = 120
MAPPER_HEADS_EXTRA = {"decoder": (3, 6, 7, 15)}     # heads rolled out in any case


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
    groups_only = os.environ.get("AIFS_LENS_ROLLOUT_GROUPS_ONLY") == "1"    # only the normal model and the groups:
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


# ── head_mechanisms ────────────────────────────────────────────────────────
MECH_HEADS = (("encoder", 4), ("encoder", 15))       # 4: Dirichlet direction, 15: distance; both large
MECH_HEADS_DECODER = (("decoder", 10), ("decoder", 3))  # 10: large at once; 3: small at 6 h, large later (orography)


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


# ── the heads rolled out by medium_range ─────────────────────────────────────
NORMAL = "normal forecast (no change)"   # the reference row of forecast_test
EFFECTS_FILE = "forecast_effects.json"   # forecast_test's medians, read by medium_range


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


