"""Decoder (O96 -> N320): the attention of the mapper, what sets its weights, and what it writes.

Each N320 point reads its 3 nearest O96 points. The score of an edge j -> i, head h, is
``q_ih . (k_jh + e_ijh) / sqrt(d)``: the query comes from the N320 input of the point (weather, fixed surface
fields, position, learned numbers), the key from the processor output of the O96 source. The measures that the
encoder has too are in mappers.py (one method for both).

From cells 40 - 49 and 82 - 85 of aifs_laplacian_entrophy.ipynb.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from aifs_lens.steps import mappers, metrics
from aifs_lens.steps.capture import DecoderCapture, DecoderChunked, EncoderInputs, Graph, LoadedModel, forecast_fields
from aifs_lens.steps.mappers import Dirichlet, GeometryVsContent, mapper_edges
from aifs_lens.run.pipeline import step
from aifs_lens.steps.mapper_paths import MapperFunction, chain_change, path_change
from aifs_lens.plotting.plots import plot_fixed_weights
from aifs_lens.plotting.replot import draw
from aifs_lens.plotting.mapper_figures import PCA_PARTS  # (also registers the figures)

DIST_BINS_KM = np.arange(0, 90, 10)
DISTANCE_POWERS_FILE = "decoder_distance_powers.npy"     # decoder_geometry -> forecast.medium_range
POSITION_WEIGHTS_FILE = "decoder_position_weights.npz"   # decoder_head_patterns -> forecast.medium_range


def assemble_output(model: LoadedModel, y: torch.Tensor, x_last: torch.Tensor) -> np.ndarray:
    """The model output [n_data, outputs] (normalised) from the decoder output, as ``_assemble_output`` makes it."""
    with torch.no_grad():
        o = model.net._assemble_output(y.to(model.device), x_last.to(model.device), batch_size=1, ensemble_size=1,
                                       dtype=torch.float32)
    return o[0, 0].cpu().numpy()


def output_names(model: LoadedModel) -> tuple[dict, list[str]]:
    """``(name -> output column, prognostic variables in output order)``."""
    names = model.net.data_indices.model.output.name_to_index
    internal = set(int(j) for j in model.net._internal_output_idx)
    return names, [n for n, i in sorted(names.items(), key=lambda kv: kv[1]) if i in internal]


def _edges(graph: Graph, processor_decoder: DecoderCapture) -> mappers.Edges:
    return mapper_edges(graph, "Decoder", processor_decoder.edge_index)


def _x_src(processor_decoder: DecoderCapture) -> np.ndarray:
    """The source values of the decoder: the processor output of the O96 nodes (all latent channels)."""
    return processor_decoder.x_latent_proc.detach().float().cpu().numpy()


def decoder_function(model: LoadedModel, processor_decoder: DecoderCapture):
    """The decoder rebuilt from its layers (mapper_paths.MapperFunction) and its normal inputs (source, N320 input,
    edge attributes) on its device."""
    fn = MapperFunction(model.net.decoder, encoder=False, n_dst=processor_decoder.x_data_cpu.shape[0], chunk=4096)
    dev = fn.P.device
    return fn, (processor_decoder.x_latent_proc.to(dev).float(), processor_decoder.x_data_cpu.to(dev).float(),
                fn.edge_attr().to(dev))


def _messages(fn, base, kv, p):
    """The parts of piece p (MapperFunction.parts) and the messages m [n, heads, d]."""
    a = fn.parts(base[1], base[2], p, kv)
    return a, torch.zeros((a["n"], fn.H, fn.d), device=a["r"].device).index_add(0, a["dl"], a["a"][..., None] * a["val"])


# ── decoder_entropy, decoder_dirichlet, decoder_geometry_vs_content (mappers.py, as the encoder) ──
@dataclass
class DecoderEntropy:
    entropy: np.ndarray     # [n_data, heads] entropy of the 3 weights of each N320 point (nats)
    degree: np.ndarray      # [n_data]
    measures: dict          # metrics.mapper_measures, per head


@step("decoder", "decoder_entropy", needs=("capture.graph", "capture.processor_decoder", "capture.inputs"), cell=40)
def decoder_entropy(out, graph: Graph, processor_decoder: DecoderCapture, inputs) -> DecoderEntropy:
    """The metrics of each decoder head, and the entropy of each N320 point (maps and distribution)."""
    from aifs_lens.plotting.plots import input_refs
    e = _edges(graph, processor_decoder)
    m = mappers.head_measures(out, graph, e, processor_decoder.alpha, "decoder_head_measures")
    entropy, degree = mappers.entropy_figures(out, e, processor_decoder.alpha, m,
                                              input_refs(inputs, graph.data_lon_deg, graph.data_lat_deg), bins=40)
    return DecoderEntropy(entropy, degree, m)


@step("decoder", "decoder_dirichlet", needs=("capture.graph", "capture.processor_decoder"), cell=44)
def decoder_dirichlet(out, graph: Graph, processor_decoder: DecoderCapture) -> Dirichlet:
    """The Dirichlet energy of the O96 latent values among the sources of each N320 point."""
    return mappers.dirichlet(out, _edges(graph, processor_decoder), processor_decoder.alpha, _x_src(processor_decoder), 0.4)


@step("decoder", "decoder_geometry_vs_content", needs=("capture.graph", "capture.processor_decoder", "decoder_dirichlet"))
def decoder_geometry_vs_content(out, graph: Graph, processor_decoder: DecoderCapture,
                                decoder_dirichlet: Dirichlet) -> GeometryVsContent:
    """As encoder.geometry_vs_content: is the Dirichlet energy ratio of each head geometry or content?"""
    return mappers.geometry_vs_content(_edges(graph, processor_decoder), processor_decoder.alpha,
                                       _x_src(processor_decoder), decoder_dirichlet)


# ── decoder_geometry ───────────────────────────────────────────────────────
@dataclass
class DecoderGeometry:
    power: np.ndarray              # [heads] p of the nearest distance-only head (weight ~ distance^-p)
    weight_r2: np.ndarray          # [heads] part of the weight differences that distance explains


@step("decoder", "decoder_geometry", needs=("capture.graph", "capture.processor_decoder"), cell=46)
def decoder_geometry(out, graph: Graph, processor_decoder: DecoderCapture) -> DecoderGeometry:
    """How much of each head is only the distance of its 3 sources, and the weight of each source by distance."""
    # Each N320 point has its 3 O96 sources at different distances. For each head, the distance-only head is
    # weight ~ distance^-p with the p nearest to the real weights (for the fixed weights of decoder_fixed_weights
    # and forecast.medium_range); R2: the part of the weight differences that it explains.
    alpha = processor_decoder.alpha
    e = _edges(graph, processor_decoder)
    dst, dist, n_data = e.dst, e.dist, e.n_dst

    def norm_per_node(w):
        return w / np.bincount(dst, weights=w, minlength=n_data)[dst]

    w_geo = {p: norm_per_node(np.maximum(dist, 0.5) ** -p) for p in np.arange(0.0, 8.01, 0.5)}   # 0.5 km: co-located
    n_heads = alpha.shape[1]
    power, r2 = np.zeros(n_heads), np.zeros(n_heads)
    for h in range(n_heads):
        a = alpha[:, h].astype(np.float64)
        err = {p: np.abs(a - w).mean() for p, w in w_geo.items()}
        power[h] = p = min(err, key=err.get)
        tot = ((a - a.mean()) ** 2).sum()
        r2[h] = 1.0 - ((a - w_geo[p]) ** 2).sum() / tot if tot > 1e-12 else np.nan
    print("Decoder heads, power p of the nearest distance-only head: " + " ".join(f"{p:.1f}" for p in power))
    np.save(out.path(DISTANCE_POWERS_FILE), np.asarray(power, dtype=np.float64))   # for forecast.medium_range

    # the weight each N320 point gives to its 1st, 2nd and 3rd nearest O96 source, against the distance of the point
    # to its nearest O96 node; and the weight against the distance of the source itself (equal weights: 1/3)
    rank = np.zeros(len(dst), dtype=int)                    # 0: nearest source of the point, 1: second, 2: third
    order = np.lexsort((dist, dst))
    first = np.r_[True, dst[order][1:] != dst[order][:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    rank[order] = np.arange(len(order)) - start
    a_mean = alpha.astype(np.float64).mean(axis=1)
    dn_bin = np.digitize(graph.dist_n320_to_o96, np.arange(10, 90, 10))       # bins of 10 km, as DIST_BINS_KM
    xb = DIST_BINS_KM + 5
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(17, 5.2))
    tab = np.full((3, len(DIST_BINS_KM)), np.nan)
    for k in range(3):
        sel = rank == k
        for b in range(len(DIST_BINS_KM)):
            sb = sel & (dn_bin[dst] == b)
            if sb.any():
                tab[k, b] = a_mean[sb].mean()
        lo = [np.min([alpha[(rank == k) & (dn_bin[dst] == b), h].mean() for h in range(n_heads)])
              if ((rank == k) & (dn_bin[dst] == b)).any() else np.nan for b in range(len(DIST_BINS_KM))]
        hi = [np.max([alpha[(rank == k) & (dn_bin[dst] == b), h].mean() for h in range(n_heads)])
              if ((rank == k) & (dn_bin[dst] == b)).any() else np.nan for b in range(len(DIST_BINS_KM))]
        ax_a.plot(xb, tab[k], marker="o", color=f"C{k}", label=f"source {k + 1}" + (" (the nearest)" if k == 0 else " (the farthest)" if k == 2 else ""))
        ax_a.fill_between(xb, lo, hi, color=f"C{k}", alpha=0.15)
    ax_a.axhline(1 / 3, color="gray", ls="--", lw=1, label="equal weights")
    ax_a.axvline(graph.enc_cutoff_km, color="crimson", lw=1, label=f"encoder cut-off {graph.enc_cutoff_km:.1f} km")
    ax_a.set_xlabel("distance of the N320 point to its nearest O96 node (km)"); ax_a.set_ylabel("weight (mean over the heads)")
    ax_a.set_title("weight on each of the 3 sources; shaded: range of the heads", fontsize=11); ax_a.legend(fontsize=11)
    ax_a.grid(alpha=0.3)
    edges_km = np.arange(0, dist.max() + 10, 10)
    sb_bin = np.digitize(dist, edges_km) - 1
    xs = edges_km[:-1] + 5
    for h in range(n_heads):
        prof = [alpha[sb_bin == b, h].mean() if (sb_bin == b).sum() >= 100 else np.nan for b in range(len(xs))]
        ax_b.plot(xs, prof, color=matplotlib.colors.LinearSegmentedColormap.from_list("bluered", ["#2166ac", "#b2182b"])(h / max(n_heads - 1, 1)), lw=1, alpha=0.8)
    ax_b.plot(xs, [a_mean[sb_bin == b].mean() if (sb_bin == b).sum() >= 100 else np.nan for b in range(len(xs))],
              color="k", lw=2.5, label="mean of the heads")
    ax_b.axhline(1 / 3, color="gray", ls="--", lw=1, label="equal weights")
    ax_b.set_xlabel("distance of the O96 source from the N320 point (km)"); ax_b.set_ylabel("weight")
    ax_b.set_title("weight against the distance of the source (one line per head)", fontsize=11)
    ax_b.legend(fontsize=11); ax_b.grid(alpha=0.3)
    fig.suptitle("Decoder: the weight of each O96 source by distance", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out.savefig(fig, "grids_decoder_weight_by_distance.png")
    return DecoderGeometry(power, r2)


# ── decoder_head_patterns ──────────────────────────────────────────────────
@dataclass
class DecoderHeadPatterns(mappers.Directions):
    r2: np.ndarray = None              # [heads, 2] R2 of distance, of position
    head_types: list = None


@step("decoder", "decoder_head_patterns", needs=("capture.graph", "capture.processor_decoder"), cell=47)
def decoder_head_patterns(out, graph: Graph, processor_decoder: DecoderCapture) -> DecoderHeadPatterns:
    """From which side each head reads, how alike the heads are, and how much distance or position explains."""
    # R2 = 1 - sum (a - a_ref)^2 / sum (a - 1/3)^2, a_ref the mean weight of the head for the same distance or the
    # same place of the source (mappers.DIST_BIN_KM, POS_BIN_KM)
    alpha = processor_decoder.alpha
    e = _edges(graph, processor_decoder)
    dirs = mappers.directions(out, e, alpha)

    def bin_reference(a, bins):
        """Mean weight in each geometry bin, per edge and normalised per N320 point."""
        cnt = np.bincount(bins)
        w = np.where(cnt >= 50, np.bincount(bins, weights=a) / np.maximum(cnt, 1), a.mean())[bins]   # few edges: no pattern
        return w / np.bincount(e.dst, weights=w, minlength=e.n_dst)[e.dst]

    n_h = alpha.shape[1]
    r2 = np.zeros((n_h, 2))
    for h in range(n_h):
        a = alpha[:, h].astype(np.float64)
        tot = ((a - e.w_eq) ** 2).sum()
        for k, bins in enumerate((e.dist_bin, e.pos_bin)):
            r2[h, k] = 1.0 - ((a - bin_reference(a, bins)) ** 2).sum() / tot
    types = ["distance" if r2[h, 0] >= 0.5 else "direction" if r2[h, 1] >= 0.5
             else "position in part" if r2[h, 1] >= 0.25 else "not position" for h in range(n_h)]
    # the position-only weights of every head (its mean weight for the same place of the source), for the
    # rollouts of forecast.medium_range
    np.savez(out.path(POSITION_WEIGHTS_FILE), edge_index=np.stack([e.src, e.dst]),
             alpha=np.stack([bin_reference(alpha[:, h].astype(np.float64), e.pos_bin) for h in range(n_h)],
                            axis=1).astype(np.float32))
    return DecoderHeadPatterns(**vars(dirs), r2=r2, head_types=types)


# ── decoder_head_redundancy ────────────────────────────────────────────────
@dataclass
class DecoderHeadRedundancy:
    send_cos: np.ndarray           # [heads, heads] cos between what two heads send (mean over the points removed)
    ov_cos: np.ndarray             # [heads, heads] cos between the value matrices P_h V_h


@step("decoder", "decoder_head_redundancy", needs=("capture.model", "capture.processor_decoder"))
def decoder_head_redundancy(out, model: LoadedModel, processor_decoder: DecoderCapture) -> DecoderHeadRedundancy:
    """Are the decoder heads redundant: what each head sends, and the value matrices of the heads (as the encoder)."""
    fn, base = decoder_function(model, processor_decoder)
    H, d, dev = fn.H, fn.d, fn.P.device
    msum = torch.zeros((H, d), device=dev, dtype=torch.float64)
    mm = torch.zeros((H, H, d, d), device=dev, dtype=torch.float64)            # sum over the points of m_h m_g^T
    n = 0
    with torch.no_grad():
        kv = fn.sources(base[0])
        for p in range(len(fn.pieces)):
            a, m = _messages(fn, base, kv, p)
            m = m.double()
            msum += m.sum(dim=0); mm += torch.einsum("bhd,bge->hgde", m, m); n += a["n"]
            del a, m
    mean = msum / n
    _, s_cos = mappers.send_cos(mm / n - torch.einsum("hd,ge->hgde", mean, mean), fn.P)
    o_cos = mappers.ov_cos(fn.blk)
    mappers.redundancy_figure(out, "Decoder", s_cos, o_cos)
    return DecoderHeadRedundancy(s_cos, o_cos)


# ── decoder_changed_input ──────────────────────────────────────────────────
@step("decoder", "decoder_changed_input",
      needs=("run", "capture.model", "capture.graph", "capture.inputs", "capture.processor_decoder",
             "capture.decoder_chunked"),
      cell=49)
def decoder_changed_input(out, run, model: LoadedModel, graph: Graph, inputs: EncoderInputs,
                          processor_decoder: DecoderCapture, decoder_chunked: DecoderChunked) -> dict:
    """The full decoder run again with one part of its input changed: the weights and the output against the normal run."""
    # The decoder has two inputs: the processor output (keys, values) and the N320 input (query, local path).
    # Changes, the same parts as encoder.changed_input: the N320 input (the weather to another date,
    # encoder.reference_input; the parts that are the same on every date to their mean); the processor output to the
    # other date (encoder and processor run again); the edge attributes to their mean. Measures: weights change of
    # head h = mean over the N320 points of 1/2 sum_j |a'_ij,h - a_ij,h| (0: the same, 1: no overlap); output
    # change = |y' - y| / |y|; the +6 h forecast error; the chain through the decoder and its first-order paths.
    # Limit: the model never saw these inputs in training.
    from aifs_lens.steps.capture import processor_fp16, run_encoder
    from aifs_lens.steps.encoder import input_families, reference_input

    net, dec = model.net, model.net.decoder
    xd = processor_decoder.x_data_cpu
    x_proc = processor_decoder.x_latent_proc
    ref_name, x_ref = reference_input(inputs)
    x_ref = x_ref.to(dtype=xd.dtype).cpu()
    fam = input_families(inputs)
    ea = dec.trainable(dec.edge_attr, 1).detach()
    n_fix = dec.edge_attr.shape[1]
    with torch.no_grad():
        x16 = processor_fp16(model, inputs)
        net.processor.to(x16.device)
        enc_r = run_encoder(model, inputs, x_data=x_ref.to(device=inputs.x_data_latent.device,
                                                           dtype=inputs.x_data_latent.dtype))
        p_r = net.processor(enc_r.half(), batch_size=1, shard_shapes=[list(enc_r.shape)], model_comm_group=None)
        x_proc_ref = (p_r.float() + enc_r.float()).cpu()
        del x16, enc_r, p_r

    def cols_x(*pairs):
        """pairs of (columns, "mean" | "date" | ("copy", source columns)) -> the changed N320 input"""
        x = xd.clone()
        for cols, mode in pairs:
            if mode == "mean":
                x[:, cols] = xd[:, cols].mean(dim=0, keepdim=True)
            elif mode == "date":
                x[:, cols] = x_ref[:, cols]
            else:
                x[:, cols] = xd[:, mode[1]]
        return x

    def edge_to_mean(cols):
        e = ea.clone()
        e[:, cols] = e[:, cols].mean(dim=0, keepdim=True)
        return e

    V, n_wx = inputs.n_vars, inputs.n_weather
    other = f"set to {ref_name}"
    tm6, t0 = slice(0, V), slice(V, 2 * V)
    variants = {
        "N320 node learned numbers (8): replaced by the mean": dict(x_dst_in=cols_x((inputs.cols_learned, "mean"))),
        "N320 node position (4): replaced by the mean": dict(x_dst_in=cols_x((slice(n_wx, n_wx + 4), "mean"))),
        "N320 node attributes, all (12): replaced by the mean": dict(x_dst_in=cols_x((slice(n_wx, inputs.cols_learned.stop), "mean"))),
        f"processor output: {other}": dict(x_proc=x_proc_ref),
        "learned edge numbers only: replaced by the mean": dict(edge_attr=edge_to_mean(slice(n_fix, ea.shape[1]))),
        "edge geometry and learned edge numbers: replaced by the mean": dict(edge_attr=edge_to_mean(slice(0, ea.shape[1]))),
        "edge geometry (length, direction): replaced by the mean": dict(edge_attr=edge_to_mean(slice(0, n_fix))),
        "T replaced by T - 6 h (old state only)": dict(x_dst_in=inputs.old_state_only(xd.clone())),
        "T - 6 h replaced by T (no change in time)": dict(x_dst_in=cols_x((tm6, ("copy", t0)))),
        f"T - 6 h: {other}": dict(x_dst_in=cols_x((tm6, "date"))),
        f"T: {other}": dict(x_dst_in=cols_x((inputs.cols_t, "date"))),
        "forcings: fixed fields and lat, lon to the mean, time and insolation " + other: dict(
            x_dst_in=cols_x((fam.get("fixed fields, position", []), "mean"), (fam.get("time, sun", []), "date"))),
    }
    if inputs.n_learned == 0:                     # a model without learned numbers (AIFS-ENS): those cases are not there
        variants = {n: v for n, v in variants.items() if "learned" not in n and "all (12)" not in n}

    mse = mappers.forecast_error_setup(run, model, graph, inputs)

    def fc_mse(y):
        return mse(assemble_output(model, y, inputs.x_last).astype(np.float64))

    dst = decoder_chunked.edge_index_base[1]
    y0 = decoder_chunked.run(x_proc, xd, want_output=True)["y"].float()
    y0_norm = float(y0.norm())
    mse0 = fc_mse(y0)
    fn = MapperFunction(dec, encoder=False, n_dst=graph.n_data, chunk=4096)   # the decoder rebuilt from its layers
    dev = fn.P.device
    base = (x_proc.to(dev).float(), xd.to(dev).float(), ea.to(dev).float())
    fn_check = float((fn.output(*base).cpu() - y0).norm()) / y0_norm
    assert fn_check < 1e-3, f"the rebuilt decoder is not the real one ({fn_check:.1e})"
    chain, paths, tv, out_change, fc_err = {}, {}, {}, {}, {}
    for name, ch in variants.items():
        args = dict(x_proc=x_proc, x_dst_in=xd)
        args.update(ch)
        r = decoder_chunked.run(want_output=True, want_alpha=True, **args)
        tv[name] = np.stack([0.5 * np.bincount(dst, weights=np.abs(r["alpha"][:, h] - decoder_chunked.alpha_base[:, h]),
                                               minlength=graph.n_data) for h in range(r["alpha"].shape[1])], axis=1).mean(axis=0)
        out_change[name] = float((r["y"].float() - y0).norm()) / y0_norm
        m_ = fc_mse(r["y"].float())
        fc_err[name] = float(np.sqrt(np.median(m_ / mse0))) if m_ is not None else np.nan
        new = (args["x_proc"].to(dev).float(), args["x_dst_in"].to(dev).float(), args.get("edge_attr", ea).to(dev).float())
        chain[name], exact = chain_change(fn, base, new)
        paths[name] = path_change(fn, base, new, exact)
        del new, exact, r, args
    del variants
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    names = list(chain)
    mappers.changed_input_figures(out, "Decoder", names, ref_name, np.array([tv[n] for n in names]).T, out_change,
                                  fc_err, chain, paths, output_name="decoder output (6-hour change)")
    return {"reference": ref_name, "weights_change": tv, "output_change": out_change}


# ── decoder_input_paths: the principal components of the predicted 6-h change ──
PCA_N = 10


@step("decoder", "decoder_input_paths", needs=("capture.model", "capture.graph", "capture.inputs", "capture.processor_decoder"))
def decoder_input_paths(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs,
                        processor_decoder: DecoderCapture) -> dict:
    """The main patterns (PCA) of the predicted 6-h change, and which heads write each one."""
    # The decoder output y (the predicted 6-h change, all output variables) at every N320 point; each variable / the
    # std of its predicted change (otherwise w, the largest in normalised units, takes most of the variance): the PCA
    # of the correlation matrix. Head h writes c_h = the first-order change of y from its part P_h (m_h + r_h) of the
    # block output o, through the node MLP and the output layer (jvp at o). Its share of component k:
    # u_k^T E[c_h c_h^T] u_k (same scaling) / the sum over the heads.
    fn, base = decoder_function(model, processor_decoder)
    dec, H, dev = model.net.decoder, fn.H, fn.P.device
    names = [n for n, _ in sorted(output_names(model)[0].items(), key=lambda kv: kv[1])]
    n, no = graph.n_data, len(names)

    def after_mlp(u):                                                         # o -> the decoder output y
        return dec.node_data_extractor(u + fn.blk.run_node_dst_mlp(u))

    Y = np.zeros((n, no), dtype=np.float32)
    M_h = torch.zeros((H, no, no), device=dev, dtype=torch.float64)
    with torch.no_grad():
        kv = fn.sources(base[0])
        for p in range(len(fn.pieces)):
            lo, hi, _ = fn.pieces[p]
            a, m = _messages(fn, base, kv, p)
            Y[lo:hi] = a["out"].cpu().numpy()
            for h in range(H):
                c = torch.func.jvp(after_mlp, (a["y"],), ((m[:, h] + a["r"][:, h]) @ fn.P[:, h].T,))[1].double()
                M_h[h] += c.T @ c
            del a, m
    mu = Y.mean(0, dtype=np.float64)
    Yc = Y - mu
    Cy = (Yc.T.astype(np.float64) @ Yc.astype(np.float64)) / n
    sd = np.sqrt(np.maximum(np.diag(Cy), 1e-30))
    ev, evec = np.linalg.eigh(Cy / np.outer(sd, sd))
    o = np.argsort(ev)[::-1]; ev, evec = ev[o], evec[:, o]
    Mh = M_h.cpu().numpy() / np.outer(sd, sd)[None]
    hshare = np.array([[float(evec[:, k] @ Mh[h] @ evec[:, k]) for k in range(PCA_N)] for h in range(H)])
    hshare = hshare / np.maximum(hshare.sum(0, keepdims=True), 1e-30)
    maps = ((Yc / sd[None]) @ evec[:, :PCA_N]).T.astype(np.float16)                 # [components, N320 points]
    print("Decoder output PCA, variance explained: " + " ".join(f"{100 * x / ev.sum():.1f}%" for x in ev[:PCA_N]))
    d = dict(vars=names, var=(ev[:PCA_N] / ev.sum()).tolist(), loadings=evec[:, :PCA_N].T.tolist(),
             head_share=hshare.tolist(), maps=maps, lon=graph.data_latlon_deg[:, 1].astype(np.float32),
             lat=graph.data_latlon_deg[:, 0].astype(np.float32), date=str(inputs.timestamp))
    for name in ("decoder_output_pca", "decoder_output_pca_maps", "decoder_output_pca_heads"):
        draw(out, name, d, fn=name)
    return {}


def _pca_part_shares(out, cols, P):
    """Where each principal component of the predicted 6-h change comes from (as encoder_pca): the PCA of
    decoder_output_pca (prognostic variables, each / the std of its predicted change, mean removed) is computed again
    here from the same predicted change; score s_k = Z u_k; the score of each part p (through the output layer alone,
    its mean removed, same scaling) s_k^p; share = cov(s_k^p, s_k) / var(s_k). The shares add up to 1 (the biases are
    the same at every point); a negative share: that part works against the component. Added to the plot data of
    decoder_output_pca and the figure drawn again."""
    import pickle
    from aifs_lens.plotting.replot import REPLOT
    f = out.path("decoder_output_pca.plotdata.pkl")
    if not os.path.isfile(f):
        print("no decoder_output_pca plot data: the part shares are not added"); return
    d = pickle.load(open(f, "rb"))
    idx = [cols.index(v) for v in d["vars"]]
    Y = P["predicted change"][:, idx].astype(np.float64)
    mu = Y.mean(0); sd = np.sqrt(np.maximum(Y.var(0), 1e-30)); Z = (Y - mu) / sd
    ev, E = np.linalg.eigh(Z.T @ Z / len(Z)); o = np.argsort(ev)[::-1][:len(d["var"])]; E = E[:, o]
    agree = np.abs(np.sum(E * np.asarray(d["loadings"]).T, 0))
    print("PCA again: |cos| with the saved components " + " ".join(f"{x:.3f}" for x in agree) + " (must be near 1)")
    S = Z @ E; vs_ = S.var(0)
    share = {}
    for k_, _, _ in PCA_PARTS:
        F = P[k_][:, idx].astype(np.float64)
        Sp = ((F - F.mean(0)) / sd) @ E
        share[k_] = (np.mean((Sp - Sp.mean(0)) * (S - S.mean(0)), 0) / np.maximum(vs_, 1e-30)).tolist()
    tot = np.sum([share[k_] for k_, _, _ in PCA_PARTS], 0)
    print("part shares of each component, sum (must be near 1): " + " ".join(f"{x:.3f}" for x in tot))
    d["part_share"] = share; d["pca_agree"] = agree.tolist()
    pickle.dump(d, open(f, "wb"))
    out.savefig(REPLOT["decoder_output_pca"](d), "decoder_output_pca.png")


# ── decoder_fixed_weights, decoder_update_size, decoder_head_sends (as the encoder's) ──
@step("decoder", "decoder_fixed_weights",
      needs=("capture.model", "capture.graph", "capture.processor_decoder", "capture.decoder_chunked", "decoder_geometry",
             "decoder_head_patterns", "capture.inputs"))
def decoder_fixed_weights(out, model: LoadedModel, graph: Graph, processor_decoder: DecoderCapture,
                          decoder_chunked: DecoderChunked, decoder_geometry: DecoderGeometry,
                          decoder_head_patterns: DecoderHeadPatterns, inputs: EncoderInputs) -> dict:
    """The decoder with fixed attention weights: the output and its change at each N320 point, as for the encoder."""
    cap, run = processor_decoder, decoder_chunked.run
    src, dst = decoder_chunked.edge_index_base
    n = graph.n_data
    y0 = run(cap.x_latent_proc, cap.x_data_cpu)["y"].float()
    lat, lon = graph.data_latlon_rad[:, 0], graph.data_latlon_rad[:, 1]
    hla, hlo = graph.hidden_latlon_rad[:, 0], graph.hidden_latlon_rad[:, 1]
    dist = metrics.great_circle_km(lat[dst], lon[dst], hla[src], hlo[src])
    a_geo = np.stack([np.maximum(dist, 0.5) ** -p for p in decoder_geometry.power], axis=1)
    a_geo /= np.stack([np.bincount(dst, weights=a_geo[:, h], minlength=n)[dst] for h in range(a_geo.shape[1])], axis=1)
    f = np.load(out.path(POSITION_WEIGHTS_FILE))              # in the order of the capture: put in the base order
    key = lambda s_, d_: s_.astype(np.int64) * graph.n_hidden + d_.astype(np.int64)        # noqa: E731
    k0, k1 = key(f["edge_index"][0], f["edge_index"][1]), key(src, dst)
    o0, o1 = np.argsort(k0), np.argsort(k1)
    a_pos = np.empty_like(f["alpha"]); a_pos[o1] = f["alpha"][o0]
    effect = {}
    lat_ = inputs.processor_input.float()
    fc0 = forecast_fields(model, inputs, run, lat_)
    f_all0 = fc0.pop("_all")
    fc = {v: {"normal": f} for v, f in fc0.items()}
    fc["_total"] = {}
    for name, kw in (("position-only pattern of each head", dict(alpha_fixed=a_pos)),
                     ("distance-only pattern of each head", dict(alpha_fixed=a_geo)),
                     ("equal weights", dict(equal_weights=True))):
        y = run(cap.x_latent_proc, cap.x_data_cpu, **kw)["y"].float()
        d = y - y0
        effect[name] = {"output_change": float(d.norm() / y0.norm()), "map": (d.norm(dim=1) / y0.norm(dim=1)).numpy(),
                        "abs": y.norm(dim=1).numpy(),
                        "per_channel": (d.norm(dim=0) / y0.norm(dim=0).clamp_min(1e-12)).numpy()}
        fn = forecast_fields(model, inputs, run, lat_, **kw)
        f_all = fn.pop("_all")
        fc["_total"][name] = float(np.linalg.norm(f_all - f_all0) / np.linalg.norm(f_all0))
        for v, f in fn.items():
            fc[v][name] = f
    print("Decoder with fixed weights, output change: " + "; ".join(f"{n_} {e_['output_change']:.4f}" for n_, e_ in effect.items()))
    names_out = {c: v for v, c in output_names(model)[0].items()}
    ch_names = [names_out.get(c, str(c)) for c in range(y0.shape[1])]
    out.savefig(plot_fixed_weights(graph.data_latlon_deg[:, 1], graph.data_latlon_deg[:, 0], y0.norm(dim=1).numpy(),
                                   effect, "Decoder", "N320 point", channel_names=ch_names,
                                   forecast=fc, flon=graph.data_latlon_deg[:, 1], flat=graph.data_latlon_deg[:, 0]), "decoder_fixed_weights_effect.png")
    return {k: v["output_change"] for k, v in effect.items()}


@step("decoder", "decoder_update_size", needs=("capture.model", "capture.graph", "capture.processor_decoder"))
def decoder_update_size(out, model: LoadedModel, graph: Graph, processor_decoder: DecoderCapture) -> dict:
    """The parts of the decoder state at every N320 point (as the encoder's), and the same parts after the output
    layer (each part alone, the LayerNorm std held, as forecast_parts): sizes and cosines."""
    import itertools
    from aifs_lens.steps.mapper_paths import PART_NAMES
    dec = model.net.decoder
    fn, base = decoder_function(model, processor_decoder)
    ln, lin = dec.node_data_extractor[0], dec.node_data_extractor[1]
    g, W = ln.weight.float(), lin.weight.float()
    pairs = list(itertools.combinations(range(len(PART_NAMES)), 2))           # in the order of forward_parts
    sz_out = np.zeros((graph.n_data, len(PART_NAMES)), np.float32)
    cs_out = np.zeros((graph.n_data, len(pairs)), np.float32)
    with torch.no_grad():
        kv = fn.sources(base[0])
        for p in range(len(fn.pieces)):
            lo, hi, _ = fn.pieces[p]
            a, m = _messages(fn, base, kv, p)
            z = a["y"] + a["mlp"]
            s_ = (z.var(-1, unbiased=False, keepdim=True) + ln.eps).sqrt()
            O = [(g * (c - c.mean(-1, keepdim=True)) / s_) @ W.T for c in (fn.proj(m), fn.proj(a["r"]), a["t"], a["mlp"])]
            nr = [o.norm(dim=-1) for o in O]
            for k in range(len(O)):
                sz_out[lo:hi, k] = nr[k].cpu().numpy()
            for k, (i, j) in enumerate(pairs):
                cs_out[lo:hi, k] = ((O[i] * O[j]).sum(-1) / (nr[i] * nr[j]).clamp_min(1e-12)).cpu().numpy()
            del a, m, z, O, nr
    common, _ = mappers.part_maps(
        out, "Decoder", fn, base, graph.data_latlon_deg[:, 1], graph.data_latlon_deg[:, 0],
        "decoder state before its last layer = P m + P r + b + t + MLP (point embedding t from the N320 input, with the "
        "weather)", extra=dict(sizes_out=sz_out))
    draw(out, "decoder_update_cos_maps_output", dict(common, cos=cs_out, space=(
        "AFTER THE OUTPUT LAYER: each part through the output layer alone (LayerNorm std held); the cosine over all "
        "the output variables (normalised units), i.e. in what reaches the forecast")), fn="part_cos")
    return {}


@step("decoder", "decoder_head_sends", needs=("capture.model", "capture.graph", "capture.inputs", "capture.processor_decoder"))
def decoder_head_sends(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs,
                       processor_decoder: DecoderCapture) -> dict:
    """For each decoder head: the value of each O96 source |v_j|, and the update |P_h (m_i + r_i)| and the self term
    |P_h r_i| of each N320 point; with the decoder output at T + 6 h as reference. Returns the sizes of each head
    (matrices, message, update) for forecast.head_summary."""
    from aifs_lens.plotting.plots import reference_plotdata
    fn, base = decoder_function(model, processor_decoder)
    y = fn.output(*base).cpu().numpy()                                  # the decoder output (normalised)
    lon_d, lat_d = np.degrees(graph.data_latlon_rad[:, 1]), np.degrees(graph.data_latlon_rad[:, 0])
    col = output_names(model)[0]
    vi = {v: i for i, v in enumerate(inputs.var_order)}
    x = processor_decoder.x_data_cpu.float().numpy()
    # the decoder gives the 6-hour change of a prognostic variable; the forecast = the input at T + that change.
    # Top row: the forecast at T + 6 h; bottom row: the predicted change
    rv = [v for v in ("z_500", "t_850", "q_850", "w_500") if v in vi and v in col]   # v2: w is not an input
    refs = ([(f"forecast {v} at T + 6 h", x[:, inputs.cols_of(vi[v])[-1]] + y[:, col[v]], lon_d, lat_d, "RdBu_r") for v in rv]
            + [(f"predicted 6-h change of {v}", y[:, col[v]], lon_d, lat_d, "RdBu_r") for v in rv])
    draw(out, "decoder_reference_fields", reference_plotdata(
        refs, "Decoder: the forecast at T + 6 h (top) = the input at T + the predicted change (bottom), the reference "
        "for the head maps", len(rv)), fn="reference_fields")
    return mappers.head_maps(out, graph, "Decoder", fn, base, refs)[1]


# ── forecast_parts: the normal forecast split exactly into skip, processor route, local route, MLP update and biases ──
@step("decoder", "decoder_forecast_parts",
      needs=("capture.model", "capture.graph", "capture.inputs", "capture.processor_decoder"))
def decoder_forecast_parts(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs, processor_decoder) -> dict:
    """The normal forecast split exactly into skip, processor route, local route, MLP update and biases (forecast_parts)."""
    forecast_parts(out, model, graph, inputs, *decoder_function(model, processor_decoder))
    return {}


def forecast_parts(out, model, graph, inputs, fn, base):
    """forecast = skip (the input at T; prognostic variables only) + output layer(processor route + local route + MLP
    update + biases). The output layer is LayerNorm + Linear: with the std of the real block output at each point held,
    each part goes through it alone and the parts add up exactly. Per variable: the rms of each part over the globe
    (area-weighted, normalised units), and whether two parts cancel: mean |a + b| / mean (|a| + |b|) (1: they add,
    0: they cancel)."""
    from aifs_lens.plotting.replot import draw as _draw
    dec, blk = model.net.decoder, model.net.decoder.proc
    ln, lin = dec.node_data_extractor[0], dec.node_data_extractor[1]
    onames, prog = output_names(model); cols = sorted(onames, key=lambda v: onames[v]); no = len(cols)
    order = list(inputs.var_order)
    n = graph.n_data
    P = {k: np.zeros((n, no), np.float32) for k in ("processor route", "local route", "MLP update", "biases", "predicted change",
                                                     "self term", "point embedding")}
    err = 0.0
    with torch.no_grad():
        kv = fn.sources(base[0])
        g, W, bP = ln.weight.float(), lin.weight.float(), blk.projection.bias.float()
        for p in range(len(fn.pieces)):
            lo, hi, _ = fn.pieces[p]
            a = fn.parts(base[1], base[2], p, kv)
            m = torch.zeros((a["n"], fn.H, fn.d), device=a["r"].device).index_add(0, a["dl"], a["a"][..., None] * a["val"])
            z = a["y"] + a["mlp"]                                                  # the block output
            s_ = (z.var(-1, unbiased=False, keepdim=True) + ln.eps).sqrt()         # the LayerNorm std at each point (held)
            f_ = lambda c: (g * (c - c.mean(-1, keepdim=True)) / s_) @ W.T        # one part through the output layer
            parts_ = {"processor route": f_(fn.proj(m)), "local route": f_(fn.proj(a["r"]) + a["t"]), "MLP update": f_(a["mlp"]),
                      "biases": f_(bP.expand_as(z)) + ln.bias.float() @ W.T + lin.bias.float()}
            tot = sum(parts_.values())
            err = max(err, float((tot - a["out"]).abs().max()))
            for k, v in parts_.items():
                P[k][lo:hi] = v.cpu().numpy()
            P["self term"][lo:hi] = f_(fn.proj(a["r"])).cpu().numpy()             # the local route split (not in the sum)
            P["point embedding"][lo:hi] = f_(a["t"]).cpu().numpy()
            P["predicted change"][lo:hi] = a["out"].cpu().numpy()
            del a, m, z, parts_, tot
    print(f"forecast_parts: the parts against the real decoder output, largest difference {err:.1e} (must be near 0)")
    _pca_part_shares(out, cols, P)
    xT = base[1].cpu().numpy()
    skip = np.zeros((n, no), np.float32)
    for j, v in enumerate(cols):
        if v in prog and v in order:
            skip[:, j] = xT[:, inputs.cols_of(order.index(v))[-1]]                # the input at T (AIFS-ENS: smoothed)
    P = {"skip": skip, **P}
    rms = {k: np.sqrt(graph.area_mean(v.astype(np.float64) ** 2)).tolist() for k, v in P.items()}
    # the forecast: skip + predicted change (prognostic); the predicted change alone (diagnostic, no skip)
    fc = P["skip"] + P["predicted change"]
    rms["forecast"] = np.sqrt(graph.area_mean(fc.astype(np.float64) ** 2)).tolist()
    def canc(a_, b_):
        return (graph.area_mean(np.abs(a_ + b_)) / np.maximum(graph.area_mean(np.abs(a_) + np.abs(b_)), 1e-30)).tolist()
    pairs = {"processor route + local route": canc(P["processor route"], P["local route"]),
             "processor route + self term": canc(P["processor route"], P["self term"]),
             "processor route + point embedding": canc(P["processor route"], P["point embedding"])}
    has_skip = [v in prog and v in order for v in cols]
    # what drives the predicted change of each variable: share of part p = cov(part, change) / var(change), area-weighted
    # (the parts add up to the change + the biases, which are the same at every point: the shares add up to 1)
    wa = np.ones(n) if graph.area_weight is None else np.asarray(graph.area_weight, np.float64)
    def _anom(x):
        x = x.astype(np.float64); return x - (wa[:, None] * x).sum(0) / wa.sum()
    Ya = _anom(P["predicted change"]); vy = (wa[:, None] * Ya ** 2).sum(0)
    drive = {k_: ((wa[:, None] * _anom(P[k_]) * Ya).sum(0) / np.maximum(vy, 1e-30)).tolist()
             for k_ in ("processor route", "self term", "point embedding", "MLP update")}
    print("drive shares, sum per variable (must be near 1): min %.3f max %.3f" % (np.min(np.sum(list(drive.values()), 0)),
                                                                              np.max(np.sum(list(drive.values()), 0))))
    _draw(out, "decoder_forecast_parts", dict(vars=cols, rms=rms, cancel=pairs, has_skip=has_skip, check=err, drive=drive,
                                              date=str(inputs.timestamp)), fn="decoder_forecast_parts")


# ── decoder_head_output_sizes: the size of each head after the output layer ──
@step("decoder", "decoder_head_output_sizes",
      needs=("capture.model", "capture.graph", "capture.inputs", "capture.processor_decoder"))
def decoder_head_output_sizes(out, model: LoadedModel, graph: Graph, inputs: EncoderInputs, processor_decoder) -> dict:
    """For each decoder head, in the output variables (rms over the points, area-weighted, and the variables): the
    message P_h m_h and the update P_h (m_h + r_h), each through the output layer alone (LayerNorm std of the real
    block output held, so exact and linear, as forecast_parts); and the change of the decoder output when the head is
    removed (its message held at its mean, the MLP and the output layer run again). For forecast.head_summary."""
    dec = model.net.decoder
    fn, base = decoder_function(model, processor_decoder)
    dev = fn.P.device
    ln, lin = dec.node_data_extractor[0], dec.node_data_extractor[1]
    no = len(output_names(model)[0])
    H, d = fn.H, fn.d
    wa = np.ones(graph.n_data) if graph.area_weight is None else np.asarray(graph.area_weight, np.float64)
    with torch.no_grad():
        kv = fn.sources(base[0])
        # pass 1: the mean message of each head over the points (as head_means)
        sm, nn_ = torch.zeros(H, d, device=dev, dtype=torch.float64), 0
        for p in range(len(fn.pieces)):
            a = fn.parts(base[1], base[2], p, kv)
            m = torch.zeros((a["n"], H, d), device=dev).index_add(0, a["dl"], a["a"][..., None] * a["val"])
            sm += m.double().sum(0); nn_ += a["n"]
            del a, m
        mbar = (sm / nn_).float()
        # pass 2: per head, the message and the update through the output layer, and the head removed
        g, W = ln.weight.float(), lin.weight.float()
        U2, M2, D2 = (torch.zeros(H, no, device=dev, dtype=torch.float64) for _ in range(3))
        ext = dec.node_data_extractor
        for p in range(len(fn.pieces)):
            lo, hi, _ = fn.pieces[p]
            a = fn.parts(base[1], base[2], p, kv)
            m = torch.zeros((a["n"], H, d), device=dev).index_add(0, a["dl"], a["a"][..., None] * a["val"])
            z = a["y"] + a["mlp"]
            s_ = (z.var(-1, unbiased=False, keepdim=True) + ln.eps).sqrt()
            f_ = lambda c: (g * (c - c.mean(-1, keepdim=True)) / s_) @ W.T                # noqa: E731
            w = torch.as_tensor(wa[lo:hi], device=dev, dtype=torch.float64)[:, None]
            for h in range(H):
                Ph = fn.P[:, h]                                                         # [C, d]
                A_, B_ = f_(m[:, h] @ Ph.T).double(), f_(a["r"][:, h] @ Ph.T).double()
                U2[h] += (w * (A_ + B_) ** 2).sum(0)
                M2[h] += (w * A_ ** 2).sum(0)
                y2 = a["y"] + (mbar[h] - m[:, h]) @ Ph.T
                D2[h] += (w * (ext(y2 + fn.blk.run_node_dst_mlp(y2)) - a["out"]).double() ** 2).sum(0)
            del a, m, z
    rms_hv = lambda X: np.sqrt((X.sum(1) / (wa.sum() * no)).cpu().numpy()).tolist()      # noqa: E731
    res = dict(upd_out=rms_hv(U2), msg_out=rms_hv(M2), chg_out=rms_hv(D2))
    for k, v in res.items():
        print(f"decoder head sizes, {k}: " + " ".join(f"h{h} {x:.3f}" for h, x in enumerate(v)))
    return res

