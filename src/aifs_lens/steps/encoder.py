"""Encoder (N320 -> O96): the attention of the mapper, what its heads read, and what it needs.

Each section is a function of the capture results (``capture.py``) and of
the sections it builds on, and returns its numbers for later sections.
The figures and the printed report are the same as in cells 14 - 36 of
aifs_laplacian_entrophy.ipynb.

The score of an encoder edge j -> i, head h, is
``s = q_ih . (k_jh + e_ijh) / sqrt(d)`` and its weight
``a_ij = softmax_j(s)`` over the ~18 N320 sources of the O96 node i.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch

from aifs_lens.steps import hooks, mappers
from aifs_lens.steps.capture import (EncoderInputs, Graph, LoadedModel, MapperAttention, forecast_fields, load_state,
                                      run_encoder)
from aifs_lens.steps.mappers import (HUB_RATIO, Dirichlet, GeometryVsContent, geometry_weights, head_groups,  # noqa: F401
                                      mapper_edges)
from aifs_lens.run.pipeline import step
from aifs_lens.plotting import mapper_figures  # noqa: F401  (registers the figures)
from aifs_lens.plotting.replot import draw
from aifs_lens.steps.mapper_paths import MapperFunction, chain_change, path_change
from aifs_lens.plotting.plots import (HUB_CLASS_CMAP, draw_map, hub_class_values,
                                       plot_fixed_weights, plot_head_grid)

ENCODER_HUB_LIM = 4.0          # encoder hub map: log2 range +-4 (1/16 .. 16); its ratios are much smaller than the processor's


def _free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# The families of the 218 input columns (both time steps together), the same in every encoder step.
LEVEL_FAMILIES = {"z": "z (levels)", "t": "t (levels)", "q": "q (levels)", "u": "u (levels)", "v": "v (levels)",
                  "w": "w (levels)"}
FIXED_FIELDS = {"lsm", "z", "sdor", "slor", "cos_latitude", "sin_latitude", "cos_longitude", "sin_longitude"}
TIME_FIELDS = {"cos_julian_day", "sin_julian_day", "cos_local_time", "sin_local_time", "insolation"}
FAMILY_ORDER = ["z (levels)", "t (levels)", "q (levels)", "u (levels)", "v (levels)", "w (levels)",
                "surface, soil", "fixed fields, position", "time, sun", "node position", "node learned numbers"]


def input_families(inputs: EncoderInputs) -> dict[str, list[int]]:
    """Family name -> input columns (T - 6 h and T), in FAMILY_ORDER."""
    n_v = inputs.n_vars

    def family(name):
        p = name.split("_")
        if len(p) == 2 and p[1].isdigit() and p[0] in LEVEL_FAMILIES:
            return LEVEL_FAMILIES[p[0]]
        return "fixed fields, position" if name in FIXED_FIELDS else "time, sun" if name in TIME_FIELDS else "surface, soil"

    fam = {}
    n0 = inputs.x_data_latent.shape[1] - inputs.n_extra       # from here: the extra columns (AIFS-ENS)
    for ci in range(inputs.x_data_latent.shape[1]):
        if ci >= n0:                                          # a smoothed T field: its variable's family; the step number: time
            f = family(inputs.extra_vars[ci - n0]) if inputs.extra_vars[ci - n0] else "time, sun"
        else:
            f = family(inputs.var_order[ci % n_v]) if ci < 2 * n_v else (
                "node position" if ci < 2 * n_v + 4 else "node learned numbers")
        fam.setdefault(f, []).append(ci)
    return {f: fam[f] for f in FAMILY_ORDER if f in fam}


REFERENCE_POOL = ("2024120600", "2025012400", "2025021500", "2025042012", "2025061500", "2025063000", "2025081600",
                  "2025102712", "2025111512", "2026021512", "2026061500", "2026101806")


def reference_input(inputs: EncoderInputs) -> tuple[str, torch.Tensor]:
    """The encoder input [n_data, 218] of another date: the next cached snapshot after this one (the
    first after the last). The weather is that date's; the node attributes are the same on every date.
    A realistic change of typical size at every place, unlike the mean, which changes most where a field
    is far from its global mean."""
    folder, me = os.path.split(inputs.snapshot_path)
    files = sorted(f for f in os.listdir(folder) if re.fullmatch(r"aifs_snap_\d{10}\.pt", f))
    # the reference is chosen among the original 12 dates (REFERENCE_POOL), so it does not change when more snapshots
    # are downloaded (the 100 dates); a date outside the pool takes the next pool date after it
    pool = [f for f in files if f[len("aifs_snap_"):-3] in REFERENCE_POOL]
    if len(pool) >= 2:
        if me not in pool:
            pool = sorted(set(pool) | {me})
        files = pool
    if me not in files or len(files) < 2:
        # no other cached date (e.g. the tests): the state 6 h before in place of T (T - 6 h in both time steps)
        print(f"reference_input: no other cached date next to {me}; the state at T - 6 h is used instead")
        return "T - 6 h", inputs.old_state_only(inputs.x_data_latent.clone())
    other = files[(files.index(me) + 1) % len(files)]
    snap, _ = load_state(os.path.join(folder, other), inputs.x_data_latent.device)
    x = inputs.build(snap.to(device=inputs.x_data_latent.device, dtype=inputs.x_data_latent.dtype))
    assert x.shape == inputs.x_data_latent.shape
    label = other[len("aifs_snap_"):-3]
    return f"{label[:4]}-{label[4:6]}-{label[6:8]}T{label[8:]}", x


def _edges(graph: Graph, encoder_attention: MapperAttention) -> mappers.Edges:
    return mapper_edges(graph, "Encoder", encoder_attention.edge_index)


# ── head_measures, entropy_maps, dirichlet (mappers.py, as the decoder) ─────
@dataclass
class HeadMeasures:
    measures: dict      # metrics.mapper_measures: normalized_entropy, hub_half_weight_share, ... per head


@step("encoder", "head_measures", needs=("capture.graph", "capture.encoder_attention"), cell=14)
def head_measures(out, graph: Graph, encoder_attention: MapperAttention) -> HeadMeasures:
    """Normalised entropy, hub share and target distance of each head."""
    return HeadMeasures(mappers.head_measures(out, graph, _edges(graph, encoder_attention), encoder_attention.alpha,
                                              "head_measures"))


@dataclass
class EntropyMaps:
    entropy: np.ndarray     # [n_hidden, heads] entropy of the weights of each O96 node (nats); NaN: no edge
    degree: np.ndarray      # [n_hidden] number of sources


@step("encoder", "entropy_maps", needs=("capture.graph", "capture.encoder_attention", "head_measures", "capture.inputs"), cell=15)
def entropy_maps(out, graph: Graph, encoder_attention: MapperAttention, head_measures: HeadMeasures,
                 inputs: EncoderInputs) -> EntropyMaps:
    """Entropy of each O96 node, maps for all heads, and its distribution."""
    from aifs_lens.plotting.plots import input_refs
    refs = input_refs(inputs, np.degrees(graph.data_latlon_rad[:, 1]), np.degrees(graph.data_latlon_rad[:, 0]))
    return EntropyMaps(*mappers.entropy_figures(out, _edges(graph, encoder_attention), encoder_attention.alpha,
                                                head_measures.measures, refs, bins=60))


@step("encoder", "dirichlet", needs=("capture.graph", "capture.inputs", "capture.encoder_attention"), cell=17)
def dirichlet(out, graph: Graph, inputs: EncoderInputs, encoder_attention: MapperAttention) -> Dirichlet:
    """Dirichlet energy of the N320 weather (all normalised channels, both time steps) among the sources of each
    O96 node, and its ratio to equal weights."""
    return mappers.dirichlet(out, _edges(graph, encoder_attention), encoder_attention.alpha, inputs.weather, 1.0)


# ── hub_maps ───────────────────────────────────────────────────────────────
@dataclass
class HubMaps:
    ratio: np.ndarray    # [n_data, heads] weight received by each N320 point / the same with equal weights


@step("encoder", "hub_maps", needs=("capture.graph", "capture.encoder_attention", "head_measures"), cell=19)
def hub_maps(out, graph: Graph, encoder_attention: MapperAttention, head_measures: HeadMeasures) -> HubMaps:
    """Weight that each N320 point receives, relative to equal weights."""
    # Column sum of an N320 source = the total weight it receives from all the O96 nodes that read it, divided by the
    # same sum with equal weights: > 1 = the head prefers this point (a hub). Isolated points: NaN.
    m = head_measures.measures
    n_data, alpha = graph.n_data, encoder_attention.alpha
    e = _edges(graph, encoder_attention)
    col_equal = np.bincount(e.src, weights=e.w_eq, minlength=n_data)
    ratio = np.full((n_data, alpha.shape[1]), np.nan)
    for h in range(alpha.shape[1]):
        col = np.bincount(e.src, weights=alpha[:, h].astype(np.float64), minlength=n_data)
        ratio[:, h] = np.where(col_equal > 0, col / np.maximum(col_equal, 1e-300), np.nan)
    ok = col_equal > 0
    n_hub = [int(np.sum(ratio[ok, h] > HUB_RATIO)) for h in range(ratio.shape[1])]
    print(f"Encoder: hubs (hub ratio > {HUB_RATIO:g}) of each head: {n_hub}")

    lon_d = (np.degrees(graph.data_latlon_rad[:, 1]) + 180.0) % 360.0 - 180.0     # -180 .. 180 (scatter does not wrap)
    lat_d = np.degrees(graph.data_latlon_rad[:, 0])
    rel = m["hub_half_weight_share"] / m["hub_half_weight_share_equal"]
    from aifs_lens.plotting.plots import draw_head_bars_and_maps
    draw_head_bars_and_maps(
        out, "encoder", "encoder_hub_share", rel, 1.0, "hub share / with equal weights",
        "Encoder: hub share of each head / with equal weights\n(< 1: half the weight goes to fewer sources: hubs)",
        hub_class_values(ratio, ENCODER_HUB_LIM), lon_d, lat_d, 0.4, HUB_CLASS_CMAP, -ENCODER_HUB_LIM, ENCODER_HUB_LIM,
        "hub ratio (weight received / with equal weights)",
        "Encoder: hub ratio of each N320 point (red: more weight than with equal weights)", hub_classes=True)
    out.savefig(plot_head_grid(
        hub_class_values(ratio, ENCODER_HUB_LIM), lon_d, lat_d,
        "Encoder: hub ratio of each N320 point (weight received / with equal weights; red: more weight than with "
        f"equal weights; > {HUB_RATIO:g}: a hub)",
        [f"head {h}  hub share / equal {rel[h]:.2f}, {n_hub[h]} hubs" for h in range(ratio.shape[1])],
        HUB_CLASS_CMAP, -ENCODER_HUB_LIM, ENCODER_HUB_LIM, "", 0.4, hub_classes=True,
    ), "encoder_hub_map_allheads.png")
    return HubMaps(ratio)


# ── geometry_vs_content (mappers.py) ───────────────────────────────────────
@step("encoder", "geometry_vs_content",
      needs=("capture.graph", "capture.inputs", "capture.encoder_attention", "dirichlet"), cell=23)
def geometry_vs_content(out, graph: Graph, inputs: EncoderInputs, encoder_attention: MapperAttention,
                        dirichlet: Dirichlet) -> GeometryVsContent:
    """Is the Dirichlet energy ratio geometry or content: distance-only and position-only weights."""
    return mappers.geometry_vs_content(_edges(graph, encoder_attention), encoder_attention.alpha, inputs.weather,
                                       dirichlet)


# ── head_patterns ──────────────────────────────────────────────────────────
DISTANCE_WEIGHTS_FILE = "encoder_distance_weights.npz"   # head_patterns -> forecast.medium_range
POSITION_WEIGHTS_FILE = "encoder_position_weights.npz"   # head_patterns -> forecast.medium_range


@dataclass
class HeadPatterns(mappers.Directions):
    fixed_variants: dict = None        # name -> [edges, heads] fixed weights (for the forecast test)
    fixed_weight_effect: dict = None   # name -> output_change, weights_change, map


@step("encoder", "head_patterns",
      needs=("capture.model", "capture.graph", "capture.inputs", "capture.encoder_attention", "capture.decoder_chunked"),
      cell=25)
def head_patterns(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs, encoder_attention: MapperAttention,
                  decoder_chunked) -> HeadPatterns:
    """The direction and the similarity of the heads, and the encoder with fixed weights (position-only,
    distance-only, equal)."""
    alpha = encoder_attention.alpha
    n_h = alpha.shape[1]
    e = _edges(graph, encoder_attention)
    dirs = mappers.directions(out, e, alpha)

    # the encoder with the weights of every head replaced by a fixed pattern
    def normalised(w):
        return w / np.bincount(e.dst, weights=w, minlength=e.n_dst)[e.dst]

    variants = {
        "real weights (check, must be 0)": alpha.astype(np.float64),
        "position-only pattern of each head": np.stack(
            [normalised(geometry_weights(alpha[:, h], e.pos_bin, e.w_eq)) for h in range(n_h)], axis=1),
        "distance-only pattern of each head": np.stack(
            [normalised(geometry_weights(alpha[:, h], e.dist_bin, e.w_eq)) for h in range(n_h)], axis=1),
        "equal weights": np.repeat(e.w_eq[:, None], n_h, axis=1),
    }
    ref = inputs.processor_input.float()
    effect = {}
    fc0 = forecast_fields(model, inputs, decoder_chunked.run, ref)
    f_all0 = fc0.pop("_all")
    fc = {v: {"normal": f} for v, f in fc0.items()}
    fc["_total"] = {}
    for name, alpha_f in variants.items():
        a_t = torch.as_tensor(alpha_f, device=inputs.x_data_latent.device, dtype=torch.float32)
        out_f = encoder_output(model, inputs, encoder_attention, alpha_fixed=a_t)
        diff = out_f - ref
        tv = float(np.mean([0.5 * np.bincount(e.dst, weights=np.abs(alpha_f[:, h] - alpha[:, h]), minlength=e.n_dst).mean()
                            for h in range(n_h)]))
        effect[name] = {"output_change": float(diff.norm() / ref.norm()), "weights_change": tv,
                        "map": (diff.norm(dim=1) / ref.norm(dim=1)).cpu().numpy(),
                        "abs": out_f.norm(dim=1).cpu().numpy(),
                        "per_channel": (diff.norm(dim=0) / ref.norm(dim=0).clamp_min(1e-12)).cpu().numpy()}
        if not name.startswith("real"):
            fn = forecast_fields(model, inputs, decoder_chunked.run, out_f)
            f_all = fn.pop("_all")
            fc["_total"][name] = float(np.linalg.norm(f_all - f_all0) / np.linalg.norm(f_all0))
            for v, f in fn.items():
                fc[v][name] = f
        del a_t, out_f, diff
        _free_gpu()
    print("Encoder with fixed weights, output change: "
          + "; ".join(f"{n} {e_['output_change']:.4f}" for n, e_ in effect.items()))

    shown = {n: e_ for n, e_ in effect.items() if "check" not in n}
    out.savefig(plot_fixed_weights(graph.hidden_lon_deg, graph.hidden_lat_deg, ref.norm(dim=1).cpu().numpy(), shown,
                                   "Encoder", "O96 node", forecast=fc, flon=graph.data_latlon_deg[:, 1],
                                   flat=graph.data_latlon_deg[:, 0]), "encoder_fixed_weights_effect.png")
    # for the rollouts of forecast.medium_range (a later run need not run this step again)
    np.savez(out.path(DISTANCE_WEIGHTS_FILE), edge_index=np.asarray(encoder_attention.edge_index),
             alpha=variants["distance-only pattern of each head"].astype(np.float32))
    np.savez(out.path(POSITION_WEIGHTS_FILE), edge_index=np.asarray(encoder_attention.edge_index),
             alpha=variants["position-only pattern of each head"].astype(np.float32))
    return HeadPatterns(**vars(dirs), fixed_variants=variants, fixed_weight_effect=effect)


# ── head_redundancy ────────────────────────────────────────────────────────
def encoder_output(model: LoadedModel, inputs: EncoderInputs, attention: MapperAttention, **change) -> torch.Tensor:
    """The encoder output (float32) with a change of the attention (see :func:`hooks.mapper_change`)."""
    with torch.no_grad(), hooks.mapper_change(model.net.encoder, attention.edge_index, **change):
        out = run_encoder(model, inputs)
    return out.float()


def group_alpha(alpha: np.ndarray, groups, device) -> torch.Tensor:
    """The weights with all heads of each group given the mean weights of the group."""
    a = alpha.astype(np.float32).copy()
    for grp in groups:
        a[:, grp] = a[:, grp].mean(axis=1, keepdims=True)
    return torch.as_tensor(a, device=device)


@dataclass
class HeadRedundancy:
    groups: list[list[int]]            # heads with similar weights (correlation > 0.8)
    multi: list[list[int]]             # the groups with more than one head
    head_means: torch.Tensor           # [heads, 64] mean message of each head over the O96 nodes
    send_cos: np.ndarray               # [heads, heads] cos between what two heads send on this date
    ov_cos: np.ndarray                 # [heads, heads] cos between the value matrices P_h V_h
    removal_change: np.ndarray         # [heads] output change with one head removed
    group_weights_change: dict         # group -> output change with the group weights


@step("encoder", "head_redundancy",
      needs=("capture.model", "capture.graph", "capture.inputs", "capture.encoder_attention"), cell=26)
def head_redundancy(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs,
                    encoder_attention: MapperAttention) -> HeadRedundancy:
    """Are the heads redundant: what each head sends, value matrices, head removal, group weights."""
    # Two heads with the same weights are redundant only if they also send the same information. The attention
    # part of the encoder for O96 node i is projection(sum_h [m_ih] + x_r), m_ih = sum_j a_ijh (v_jh + e_ijh),
    # so head h gives c_ih = P_h m_ih (P_h: its 64 columns of the projection).
    # a) cos between what two heads send (mean over the nodes removed); b) cos between the value matrices
    # OV_h = P_h V_h (no data); c) head removal: m_ih replaced by its mean over the nodes; d) group weights: the
    # heads of a group get the mean weights of the group.
    blk = model.net.encoder.proc
    H, d = blk.num_heads, blk.out_channels_conv
    alpha = encoder_attention.alpha
    e = _edges(graph, encoder_attention)
    groups = head_groups(np.corrcoef((alpha.astype(np.float64) - e.w_eq[:, None]).T))
    ref = inputs.processor_input.float()

    def change(**ch):
        return float((encoder_output(model, inputs, encoder_attention, **ch) - ref).norm() / ref.norm())

    rec = {}
    change(record=rec)
    m = (torch.cat(rec["proj_in"], dim=0) - rec["x_r"]).float().view(-1, H, d)     # [O96, heads, 64] = m_ih
    del rec
    head_means = m.mean(dim=0)                                                     # [heads, 64]
    mc = (m - head_means).double()
    _, s_cos = mappers.send_cos(torch.einsum("nhd,nge->hgde", mc, mc) / m.shape[0],
                                blk.projection.weight.detach().view(-1, H, d))
    del m, mc
    o_cos = mappers.ov_cos(blk)
    removal = np.array([change(remove_heads=(h,), head_means=head_means) for h in range(H)])
    multi = [grp for grp in groups if len(grp) > 1]
    dev = inputs.x_data_latent.device
    group_weights = {tuple(g): change(alpha_fixed=group_alpha(alpha, [g], dev)) for g in multi}
    _free_gpu()
    print("Encoder: output change with one head removed: " + " ".join(f"h{h} {r:.4f}" for h, r in enumerate(removal)))
    mappers.redundancy_figure(out, "Encoder", s_cos, o_cos)
    return HeadRedundancy(groups, multi, head_means, s_cos, o_cos, removal, group_weights)


# ── changed_input ──────────────────────────────────────────────────────────
@step("encoder", "changed_input",
      needs=("run", "capture.model", "capture.graph", "capture.inputs", "capture.encoder_attention",
             "capture.decoder_chunked"), cell=36)
def changed_input(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs, encoder_attention: MapperAttention,
                  decoder_chunked) -> dict:
    """The full encoder run again with one part of the input changed: the weather to another date, the rest to its mean."""
    # The input of each N320 point is [103 at T - 6 h | 103 at T | 4 position numbers | 8 learned numbers]. The
    # encoder runs again with one part changed; the attention weights and the output are compared with the normal
    # run. The weather parts are set to their values on another date (reference_input): a realistic change of
    # typical size at every place. The parts that are the same on every date (node attributes, fixed fields, edge
    # attributes, O96 node attributes) are set to their mean. Edge attributes and the O96 node attributes are
    # changed in the model (they are not input columns). For each change also the chain through the encoder and its
    # first-order paths (mapper_paths). Limit: the model never saw these inputs in training; the result shows that a
    # part is important, not exactly how much.
    V, n_wx = inputs.n_vars, inputs.n_weather
    x0, h0 = inputs.x_data_latent, inputs.x_hidden_latent
    ref_name, x_ref = reference_input(inputs)

    def to_mean(cols):
        def f(x):
            x[:, cols] = x[:, cols].mean(dim=0, keepdim=True)
        return f

    def to_ref(cols):
        def f(x):
            x[:, cols] = x_ref[:, cols]
        return f

    def no_change(x):
        x[:, tm6] = x[:, t0]

    tm6, t0 = slice(0, V), slice(V, 2 * V)
    other = f"set to {ref_name}"
    fam = input_families(inputs)

    def forcings(x):
        """fixed fields and input lat, lon (the same on every date): the mean; time and insolation: the other date"""
        to_mean(fam.get("fixed fields, position", []))(x)
        to_ref(fam.get("time, sun", []))(x)

    edge_variants = {"learned edge numbers only: replaced by the mean": "learned",
                     "edge geometry and learned edge numbers: replaced by the mean": "all",
                     "edge geometry (length, direction): replaced by the mean": "geometry"}
    n_hid_attr = h0.shape[1]
    hidden_variants = {"O96 node learned numbers (8): replaced by the mean": slice(4, n_hid_attr),
                       "O96 node position (4): replaced by the mean": slice(0, 4),
                       "O96 node attributes, all (12): replaced by the mean": slice(0, n_hid_attr)}
    variants = {
        "N320 node learned numbers (8): replaced by the mean": to_mean(inputs.cols_learned),
        "N320 node position (4): replaced by the mean": to_mean(slice(n_wx, n_wx + 4)),
        "N320 node attributes, all (12): replaced by the mean": to_mean(slice(n_wx, inputs.cols_learned.stop)),
        **{n: (lambda x: None) for n in hidden_variants},
        **{n: (lambda x: None) for n in edge_variants},
        "T replaced by T - 6 h (old state only)": inputs.old_state_only,
        "T - 6 h replaced by T (no change in time)": no_change,
        f"T - 6 h: {other}": to_ref(tm6),
        f"T: {other}": to_ref(inputs.cols_t),
        "forcings: fixed fields and lat, lon to the mean, time and insolation " + other: forcings,
    }
    if inputs.n_learned == 0:                     # a model without learned numbers (AIFS-ENS): those cases are not there
        variants = {n: v for n, v in variants.items() if "learned" not in n and "all (12)" not in n}

    mse = mappers.forecast_error_setup(run, model, graph, inputs)

    def fc_mse(latent):
        return mse(forecast_fields(model, inputs, decoder_chunked.run, latent, variables=())["_all"])

    mse0 = fc_mse(inputs.processor_input.float())
    enc = model.net.encoder
    conv = enc.proc.conv
    alpha, dst, n_hidden = encoder_attention.alpha, encoder_attention.dst, graph.n_hidden
    ref = inputs.processor_input.float()

    fn = MapperFunction(enc, encoder=True, n_dst=n_hidden, chunk=4096)     # the encoder rebuilt from its layers
    ea0 = fn.edge_attr()
    base = (x0.float(), h0.float(), ea0)
    fn_check = float((fn.output(*base) - ref).norm() / ref.norm())
    assert fn_check < 1e-3, f"the rebuilt encoder is not the real one ({fn_check:.1e})"
    n_fix = enc.edge_attr.shape[1]

    def changed_edges(kind):
        e = ea0.clone()
        cols = {"geometry": slice(0, n_fix), "learned": slice(n_fix, None), "all": slice(None)}.get(kind)
        if cols is not None:
            e[:, cols] = e[:, cols].mean(dim=0, keepdim=True)
        return e

    chain, paths, tv, out_change, fc_err = {}, {}, {}, {}, {}
    for name, change in variants.items():
        x_mod = x0.clone()
        change(x_mod)
        x_hid = h0
        if name in hidden_variants:
            x_hid = h0.clone()
            x_hid[:, hidden_variants[name]] = x_hid[:, hidden_variants[name]].mean(dim=0, keepdim=True)
        with torch.no_grad(), hooks.encoder_edge_change(enc, edge_variants.get(name)), hooks.capture_full_conv_attention(conv):
            latent = run_encoder(model, inputs, x_data=x_mod, x_hidden=x_hid)
        ei_mod, alpha_mod = hooks.collected_attention(conv)
        assert np.array_equal(ei_mod, np.asarray(encoder_attention.edge_index)), "edge order changed between two encoder passes"
        # total variation distance between the two weight lists of each O96 node (0: the same, 1: no overlap), mean
        tv[name] = [0.5 * np.bincount(dst, weights=np.abs(alpha_mod[:, h] - alpha[:, h]), minlength=n_hidden).mean()
                    for h in range(alpha_mod.shape[1])]
        out_change[name] = float((latent.float() - ref).norm() / ref.norm())
        m_ = fc_mse(latent.float())
        fc_err[name] = float(np.sqrt(np.median(m_ / mse0))) if m_ is not None else np.nan
        new = (x_mod.float(), x_hid.float(), changed_edges(edge_variants.get(name)))
        chain[name], exact = chain_change(fn, base, new)
        paths[name] = path_change(fn, base, new, exact)
        del new, exact, x_mod, x_hid, latent, alpha_mod
        _free_gpu()
    names = list(chain)
    mappers.changed_input_figures(out, "Encoder", names, ref_name, np.array([tv[n] for n in names]).T, out_change,
                                  fc_err, chain, paths)
    return {"reference": ref_name, "weights_change": tv, "output_change": out_change}


# ── update_size ────────────────────────────────────────────────────────────
@step("encoder", "update_size", needs=("capture.model", "capture.graph", "capture.inputs"))
def update_size(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs) -> dict:
    """The parts of the encoder output at every O96 node (message, self term, point embedding, MLP): sizes and cosines."""
    fn = MapperFunction(model.net.encoder, encoder=True, n_dst=graph.n_hidden, chunk=4096)
    common, cs = mappers.part_maps(out, "Encoder", fn, (inputs.x_data_latent.float(), inputs.x_hidden_latent.float(),
                                                         fn.edge_attr()), graph.hidden_lon_deg, graph.hidden_lat_deg,
                                   "encoder output = P m + P r + b + t + MLP")
    draw(out, "encoder_update_cos_maps", dict(common, cos=cs), fn="part_cos")
    return {}


# ── head_sends ─────────────────────────────────────────────────────────────
@step("encoder", "head_sends", needs=("capture.model", "capture.graph", "capture.inputs"))
def head_sends(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs) -> dict:
    """For each encoder head: the value of each N320 source |v_j|, and the attention update |P_h (m_i + r_i)| and the
    self term |P_h r_i| of each O96 node; with the input fields at T - 6 h and T as reference. Returns the sizes of
    each head (matrices, message, update) for forecast.head_summary."""
    from aifs_lens.steps.mapper_paths import head_updates
    from aifs_lens.plotting.plots import input_refs, reference_plotdata
    from aifs_lens.models.loader import input_scale
    from aifs_lens.models.loader import _StubPickle
    fn = MapperFunction(model.net.encoder, encoder=True, n_dst=graph.n_hidden, chunk=4096)
    dev = fn.P.device
    base = (inputs.x_data_latent.to(dev).float(), inputs.x_hidden_latent.to(dev).float(), fn.edge_attr())
    lon_d, lat_d = np.degrees(graph.data_latlon_rad[:, 1]), np.degrees(graph.data_latlon_rad[:, 0])
    scale = input_scale(torch.load(model.ckpt, map_location="cpu", pickle_module=_StubPickle, weights_only=False))
    refs = input_refs(inputs, lon_d, lat_d, scale=scale)
    draw(out, "encoder_reference_fields", reference_plotdata(
        refs, "Encoder: the input fields, the reference for the head maps; rows: T - 6 h and T in physical units, "
        "T normalised (what the model reads)", len(refs) // 3), fn="reference_fields")
    _, sizes = mappers.head_maps(out, graph, "Encoder", fn, base, refs)
    # the same updates with the learned numbers of the O96 nodes and the edges at their mean (the O96 position
    # numbers are kept): no learned pattern in the weights (from the O96 side and the edges) or in the self term
    n_lrn = base[1].shape[1] - 4                                   # learned numbers per O96 node
    n_edge_lrn = base[2].shape[1] - fn.mapper.edge_attr.shape[1]
    if n_lrn > 0 or n_edge_lrn > 0:                                # (AIFS-ENS has no learned numbers)
        h1 = base[1].clone(); h1[:, 4:] = h1[:, 4:].mean(0, keepdim=True)
        e1 = base[2].clone()
        if n_edge_lrn > 0:
            e1[:, -n_edge_lrn:] = e1[:, -n_edge_lrn:].mean(0, keepdim=True)
        upd_m = head_updates(fn, (base[0], h1, e1))[0]
        draw(out, "encoder_head_updates_learned_mean", dict(
            values=upd_m, lon=np.degrees(graph.hidden_latlon_rad[:, 1]), lat=np.degrees(graph.hidden_latlon_rad[:, 0]), refs=refs,
            unit="the size of the vector (latent units)",
            suptitle=f"Encoder, each head: ATTENTION UPDATE |P_h (m_i + r_i)| with the learned numbers of the O96 nodes "
                     f"({n_lrn}) and edges ({n_edge_lrn}) at their mean (O96 position kept)"), fn="head_fields")
    return sizes


# ── shared: the encoder rebuilt, all destinations, with its parts ─────────────
def _encoder_parts(model, graph, x_src, x_dst, want=("m", "r", "t", "y", "mlp")):
    """The encoder (mapper_paths.MapperFunction) for all the O96 nodes, no gradient: the parts in want, on the CPU.
    m: [n, heads, 64] messages; r: self term [n, heads, 64]; t: skip; y: state before the MLP; mlp: MLP update."""
    from aifs_lens.steps.mapper_paths import MapperFunction
    fn = MapperFunction(model.net.encoder, encoder=True, n_dst=graph.n_hidden, chunk=4096)
    dev = fn.P.device
    res = {k: [] for k in want}
    with torch.no_grad():
        kv = fn.sources(x_src.to(dev).float())
        ea = fn.edge_attr()
        for p in range(len(fn.pieces)):
            a = fn.parts(x_dst.to(dev).float(), ea, p, kv)
            if "m" in want:
                res["m"].append(torch.zeros((a["n"], fn.H, fn.d), device=dev).index_add(
                    0, a["dl"], a["a"][..., None] * a["val"]).cpu())
            for k in ("r", "t", "y", "mlp"):
                if k in want:
                    res[k].append(a[k].cpu())
            del a
    return fn, {k: torch.cat(v).float() for k, v in res.items()}


# ── encoder_pca ────────────────────────────────────────────────────────────
PCA_N = 20


@step("encoder", "encoder_pca", needs=("run", "capture.model", "capture.graph", "capture.inputs"))
def encoder_pca(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs) -> dict:
    """The main directions of the encoder output (1024 channels over the 40,320 O96 nodes, centred): the first
    PCA_N principal components, the variance they explain, their maps, and for each component the share of its
    variance that comes from each part of the output: the messages (all heads, P m), the self term (P r), the skip
    (t) and the MLP update (cov(part . u, score) / var(score); the shares add up to 1)."""
    fn, P_ = _encoder_parts(model, graph, inputs.x_data_latent.float(), inputs.x_hidden_latent.float())
    Pc = fn.P.cpu()
    parts = {"messages, P m": torch.einsum("chd,nhd->nc", Pc, P_["m"]), "self term, P r": torch.einsum("chd,nhd->nc", Pc, P_["r"]),
             "skip, t": P_["t"], "MLP update": P_["mlp"]}
    Y = (P_["y"] + P_["mlp"]).double()
    chk = float((Y.float() - inputs.processor_input.float().cpu()).norm() / inputs.processor_input.float().norm())
    print(f"check: the rebuilt encoder output against the real one, relative difference {chk:.1e}")
    lat = np.degrees(graph.hidden_latlon_rad[:, 0]); lon = np.degrees(graph.hidden_latlon_rad[:, 1])
    Yc = Y - Y.mean(0)
    U, S, Vt = torch.linalg.svd(Yc, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum()
    comps = Vt[:PCA_N]
    scores = Yc @ comps.T
    share = {}
    for name, X in parts.items():
        proj = (X.double() - X.double().mean(0)) @ comps.T
        share[name] = ((proj * scores).mean(0) / (scores ** 2).mean(0)).numpy().tolist()
    # the messages part split by head: P_h m_h (the head shares add up to the messages share)
    head_share = np.zeros((fn.H, PCA_N))
    for h in range(fn.H):
        X = P_["m"][:, h].double()
        proj = (X - X.mean(0)) @ (Pc[:, h].double().T @ comps.T)                       # [n, PCA_N]
        head_share[h] = ((proj * scores).mean(0) / (scores ** 2).mean(0)).numpy()
    print("Encoder output PCA, variance explained:", " ".join(f"{100 * float(v):.1f}%" for v in var[:PCA_N]))
    what = "global mean removed"
    draw(out, "encoder_pca_heads", dict(var=var[:PCA_N].numpy().tolist(), share=share, what=what, head_share=head_share),
         fn="encoder_pca_heads")
    draw(out, "encoder_pca", dict(var=var[:PCA_N].numpy().tolist(), share=share, what=what,
                                  scores=scores[:, :PCA_N].float().numpy(), lat=lat, lon=lon), fn="encoder_pca")
    draw(out, "encoder_pca_shares", dict(var=var[:PCA_N].numpy().tolist(), share=share, what=what), fn="encoder_pca_shares")
    return {}


# ── learned_number_maps ───────────────────────────────────────────────────
@step("encoder", "learned_number_maps", needs=("capture.model", "capture.graph"))
def learned_number_maps(out, model: LoadedModel, graph: Graph) -> dict:
    """Maps of the learned numbers of the N320 and O96 nodes (the node attributes after the 4 position numbers), each
    one in units of its standard deviation; one colour scale for all. A model without learned numbers: nothing to draw."""
    net = model.net
    for grid, name, ll in (("n320", net._graph_name_data, graph.data_latlon_rad),
                           ("o96", net._graph_name_hidden, graph.hidden_latlon_rad)):
        with torch.no_grad():
            a = net.node_attributes(name, batch_size=1).detach().float().cpu().numpy()
        L = a[:, 4:]
        print(f"{grid.upper()} nodes: {a.shape[0]} nodes, {L.shape[1]} learned numbers")
        if L.shape[1] == 0:
            continue
        z = (L - L.mean(0)) / np.maximum(L.std(0), 1e-12)
        lon, lat = (np.degrees(ll[:, 1]) + 180.0) % 360.0 - 180.0, np.degrees(ll[:, 0])
        n_c = 4; n_r = -(-L.shape[1] // n_c)
        fig, axes = plt.subplots(n_r, n_c, figsize=(5.5 * n_c, 4.2 * n_r), squeeze=False)
        for k, ax in enumerate(axes.flat):
            if k >= L.shape[1]:
                ax.axis("off"); continue
            sc = draw_map(ax, lon, lat, z[:, k], cmap="RdBu_r", vmin=-2.5, vmax=2.5)
            ax.set_title(f"learned number {k}", fontsize=12); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=axes, shrink=0.6, label="standard deviations")
        fig.suptitle(f"Learned numbers of the {grid.upper()} nodes (each one in units of its standard deviation)",
                     fontsize=13, fontweight="bold")
        out.savefig(fig, f"encoder_learned_numbers_{grid}_maps.png")
    return {}


# ── neighbours ─────────────────────────────────────────────────────────────
@step("encoder", "neighbours", needs=("capture.graph", "capture.encoder_attention"))
def neighbours(out, graph: Graph, encoder_attention: MapperAttention) -> dict:
    """The number of N320 sources of each O96 node, against latitude and longitude."""
    from aifs_lens.plotting.replot import draw
    deg = np.bincount(encoder_attention.dst, minlength=graph.n_hidden)
    print(f"N320 sources per O96 node: mean {deg.mean():.1f}, min {deg.min()}, max {deg.max()}")
    draw(out, "encoder_neighbours", dict(deg=deg, lat=graph.hidden_lat_deg, lon=graph.hidden_lon_deg),
         fn="encoder_neighbours")
    return {}


