"""The measures of the encoder and the decoder, one function each, with the block as an argument.

The encoder (N320 -> O96) and the decoder (O96 -> N320) are the same kind of mapper: each destination i reads
its sources j with the weights a_ijh of each head h. The steps in encoder.py and decoder.py call these functions,
so both mappers are measured with the same method. Names: "dst" is the O96 node (encoder) or the N320 point
(decoder); "src" the other grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch

from aifs_lens.steps import metrics
from aifs_lens.plotting.replot import draw

LAT_BANDS = {"all": (0, 91), "tropics": (0, 20), "middle": (30, 60), "polar": (70, 91)}
DIST_BIN_KM, POS_BIN_KM = 2.5, 10.0     # the geometry bins of geometry_vs_content and the fixed-weight patterns
HUB_RATIO = 10.0                        # a source is a hub when it gets > HUB_RATIO times its weight with equal weights
SIMILAR = 0.8                           # two heads are in one group when the correlation of their weights is above this
EXPLAINED = 0.95                        # geometry_vs_content: a quotient >= EXPLAINED counts as explained


@dataclass
class Edges:
    """The edges j -> i of one mapper, seen from the destination i."""
    block: str              # "Encoder" or "Decoder"
    edge_index: object      # [2, edges] as the capture gives it
    src: np.ndarray         # [edges]
    dst: np.ndarray         # [edges]
    n_dst: int
    w_eq: np.ndarray        # [edges] equal weights: 1 / number of sources of the destination
    dist: np.ndarray        # [edges] km
    bearing: np.ndarray     # [edges] compass bearing from the destination to the source (radians)
    dist_bin: np.ndarray    # [edges] bins of DIST_BIN_KM
    pos_bin: np.ndarray     # [edges] bins of POS_BIN_KM x POS_BIN_KM (km east, km north)
    lat: np.ndarray         # [n_dst] latitude of the destinations (degrees)
    lon: np.ndarray         # [n_dst]

    @property
    def prefix(self) -> str:
        return self.block.lower()

    @property
    def node(self) -> str:
        return "O96 node" if self.block == "Encoder" else "N320 point"


def mapper_edges(graph, block: str, edge_index) -> Edges:
    src, dst = np.asarray(edge_index[0]), np.asarray(edge_index[1])
    enc = block == "Encoder"
    s_ll, d_ll = (graph.data_latlon_rad, graph.hidden_latlon_rad) if enc else (graph.hidden_latlon_rad, graph.data_latlon_rad)
    sl, pl = s_ll[src].astype(np.float64), d_ll[dst].astype(np.float64)
    dist = metrics.great_circle_km(sl[:, 0], sl[:, 1], pl[:, 0], pl[:, 1])
    dlon = sl[:, 1] - pl[:, 1]
    bearing = np.arctan2(np.sin(dlon) * np.cos(sl[:, 0]),
                         np.cos(pl[:, 0]) * np.sin(sl[:, 0]) - np.sin(pl[:, 0]) * np.cos(sl[:, 0]) * np.cos(dlon))
    east, north = dist * np.sin(bearing), dist * np.cos(bearing)
    half = int(np.ceil(dist.max() / POS_BIN_KM)) + 1
    pos_bin = ((np.floor(east / POS_BIN_KM).astype(np.int64) + half) * (2 * half)
               + np.floor(north / POS_BIN_KM).astype(np.int64) + half)
    n_dst = len(d_ll)
    w_eq = 1.0 / np.bincount(dst, minlength=n_dst).astype(np.float64)[dst]
    lat, lon = (graph.hidden_lat_deg, graph.hidden_lon_deg) if enc else (graph.data_lat_deg, graph.data_lon_deg)
    return Edges(block, edge_index, src, dst, n_dst, w_eq, dist, bearing, np.floor(dist / DIST_BIN_KM).astype(np.int64),
                 pos_bin, lat, lon)


def head_groups(similarity: np.ndarray, threshold: float = SIMILAR) -> list[list[int]]:
    """Groups of heads linked by a correlation above ``threshold`` (connected parts)."""
    n = similarity.shape[0]
    groups, seen = [], set()
    for h in range(n):
        if h in seen:
            continue
        grp, todo = [], [h]
        while todo:
            k = todo.pop()
            if k in seen:
                continue
            seen.add(k); grp.append(k)
            todo += [m for m in range(n) if m not in seen and similarity[k, m] > threshold]
        groups.append(sorted(grp))
    return groups


def geometry_weights(alpha_h: np.ndarray, bins: np.ndarray, w_equal: np.ndarray) -> np.ndarray:
    """Mean of weight / equal weight of the head in each geometry bin, given back per edge (normalise per
    node after). The ratio to equal weights, not the raw weight: a node with more edges has smaller weights,
    and the mean of the raw weights would favour the nodes with few edges."""
    cnt = np.maximum(np.bincount(bins), 1)
    return (np.bincount(bins, weights=alpha_h.astype(np.float64) / w_equal) / cnt)[bins]


# ── head measures and entropy ────────────────────────────────────────────────
def head_measures(out, graph, e: Edges, alpha, table: str) -> dict:
    """metrics.mapper_measures of each head (normalised entropy, hub share, target distance), and a table."""
    enc = e.block == "Encoder"
    s_ll, d_ll = (graph.data_latlon_rad, graph.hidden_latlon_rad) if enc else (graph.hidden_latlon_rad, graph.data_latlon_rad)
    m = metrics.mapper_measures(e.edge_index, alpha, e.n_dst, src_latlon_rad=s_ll, dst_latlon_rad=d_ll)
    # the hub share with equal weights is not 0.5 in a mapper (the graph gives some sources more readers): / that value
    rel = m["hub_half_weight_share"] / m["hub_half_weight_share_equal"]
    out.table({"normalized_entropy": m["normalized_entropy"], "hub_share": m["hub_half_weight_share"],
               "hub_share_over_equal": rel, "target_distance_km": m["target_distance_km"],
               "distance_ratio": m["target_distance_ratio"]}, table, index_name="head")
    print(f"{e.block}: normalised entropy of each head " + " ".join(f"{x:.2f}" for x in m["normalized_entropy"]))
    return m


def entropy_figures(out, e: Edges, alpha, measures: dict, refs, bins: int):
    """The entropy of the weights of each destination / log(number of edges): the maps of all heads and the
    histogram (the heads with the lowest, median and highest normalised entropy in colour). Returns the entropy
    (nats) [n_dst, heads] and the number of sources [n_dst]."""
    from aifs_lens.plotting.plots import plot_head_fields
    entropy, degree = metrics.per_node_attention_entropy(e.edge_index, alpha, e.n_dst)
    with np.errstate(divide="ignore", invalid="ignore"):        # 1: equal weights; NaN: fewer than 2 edges
        ent_n = np.where((degree > 1)[:, None], entropy / np.log(np.maximum(degree, 2))[:, None], np.nan)
    n_heads = entropy.shape[1]
    out.savefig(plot_head_fields(
        ent_n, e.lon, e.lat, refs,
        f"{e.block}, each head: ENTROPY of the weights of each {e.node} / log(number of edges) (1: equal weights, "
        "0: one source)", "entropy / log(number of edges)", titles=[f"head {h}" for h in range(n_heads)], fmt=".3f",
        stat="mean"), f"{e.prefix}_attention_entropy_spatial_allheads.png")
    srt = sorted(enumerate(measures["normalized_entropy"]), key=lambda kv: kv[1])
    shown = [srt[0][0], srt[len(srt) // 2][0], srt[-1][0]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for h in range(n_heads):
        vals = ent_n[:, h]
        ax.hist(vals[~np.isnan(vals)], bins=bins, histtype="step", label=f"head {h}" if h in shown else None,
                alpha=1.0 if h in shown else 0.35, color=None if h in shown else "gray",
                linewidth=1.5 if h in shown else 0.6)
    ax.axvline(1.0, color="black", ls="--", lw=1, label="1: equal weights")
    ax.set_xlabel("entropy / log(number of edges)"); ax.set_ylabel(f"{e.node} count")
    ax.set_title(f"{e.block} mapper: per-node attention entropy distribution, all heads\n"
                 "(highlighted: lowest/median/highest normalized-entropy heads)")
    ax.legend(fontsize=11)
    plt.tight_layout()
    out.savefig(fig, f"{e.prefix}_attention_entropy_hist.png")
    return entropy, degree


# ── Dirichlet energy ─────────────────────────────────────────────────────────
@dataclass
class Dirichlet:
    uniform: np.ndarray      # [n_dst] E_equal: variance of the source values among the sources
    uniform_c: np.ndarray    # [n_dst] corrected for unequal weights
    energy: np.ndarray       # [n_dst, heads] E_head
    energy_c: np.ndarray     # [n_dst, heads] corrected
    ratio: np.ndarray        # [heads] R_equal = mean corrected E_head / mean corrected E_equal


def dirichlet(out, e: Edges, alpha, x_src, map_size: float) -> Dirichlet:
    """The Dirichlet energy of the source values among the sources of each destination, for each head and for equal
    weights; the ratio of each head (< 1: the head puts its weight on sources that are alike). Figures: one bar per
    head and the maps of 2 heads, and the maps of all heads."""
    from aifs_lens.plotting.plots import draw_head_bars_and_maps, plot_head_grid
    n_heads = alpha.shape[1]
    uniform, conc = metrics.per_node_target_dirichlet_energy(e.edge_index, None, x_src, e.n_dst)
    uniform_c = metrics.concentration_corrected(uniform, conc)
    energy = np.full((e.n_dst, n_heads), np.nan)
    energy_c = np.full((e.n_dst, n_heads), np.nan)
    for h in range(n_heads):
        v, conc = metrics.per_node_target_dirichlet_energy(e.edge_index, alpha[:, h], x_src, e.n_dst)
        energy[:, h] = v
        energy_c[:, h] = metrics.concentration_corrected(v, conc)
    ratio = metrics.mean_ratio(energy_c, uniform_c)
    print(f"{e.block}: Dirichlet ratio of each head ({x_src.shape[1]} channels): " + " ".join(f"{r:.2f}" for r in ratio))
    maps = metrics.log2_ratio(energy_c, uniform_c)
    title = (f"{e.block}: Dirichlet energy / with equal weights, per {e.node} (blue: sources alike; red: sources differ)")
    draw_head_bars_and_maps(
        out, e.prefix, f"{e.prefix}_target_dirichlet_ratio", ratio, 1.0, "Dirichlet ratio (1: equal weights)",
        f"{e.block}: Dirichlet energy of each head / with equal weights\n(< 1: weight on sources that are alike)",
        maps, e.lon, e.lat, map_size, "RdBu_r", -1, 1, "log2(head / equal weights)", title)
    out.savefig(plot_head_grid(maps, e.lon, e.lat, title.replace(" (blue", ", log2 (blue"),
                               [f"head {h}  ratio={ratio[h]:.2f}" for h in range(n_heads)],
                               "RdBu_r", -1, 1, "log2(head / equal weights)", map_size),
                f"{e.prefix}_target_dirichlet_ratio_allheads.png")
    return Dirichlet(uniform, uniform_c, energy, energy_c, ratio)


@dataclass
class GeometryVsContent:
    content_table: np.ndarray     # [heads, LAT_BANDS, 3]: R_equal, Q_dist, Q_pos
    direction: np.ndarray         # [heads] mean length of the arrows of the destinations (0: none, 1: one side)
    head_types: list[str]         # what explains each head


def geometry_vs_content(e: Edges, alpha, x_src, dirich: Dirichlet) -> GeometryVsContent:
    """Is the Dirichlet ratio of each head geometry or content? Two reference heads remove the geometry: the weights
    of the real head averaged over all edges with the same geometry (same distance bin; or the same place east /
    north of the destination), normalised per destination.
      Q_dist = E~_head / E~_dist   (1: distance explains the head)
      Q_pos  = E~_head / E~_pos    (1: position explains it; < 1: the head also selects sources alike by CONTENT)
    Limit: one mean for the full globe; the layout of the grids changes a little with latitude."""
    n_heads = alpha.shape[1]
    en = {kind: np.full((e.n_dst, n_heads), np.nan) for kind in ("dist", "pos")}
    for h in range(n_heads):
        for kind, bins in (("dist", e.dist_bin), ("pos", e.pos_bin)):
            v, c = metrics.per_node_target_dirichlet_energy(e.edge_index, geometry_weights(alpha[:, h], bins, e.w_eq),
                                                            x_src, e.n_dst)
            en[kind][:, h] = metrics.concentration_corrected(v, c)
    real, uniform = dirich.energy_c, dirich.uniform_c
    abs_lat = np.abs(e.lat)
    table = np.full((n_heads, len(LAT_BANDS), 3), np.nan)
    for bi, (a, b) in enumerate(LAT_BANDS.values()):
        sel = (abs_lat >= a) & (abs_lat < b)
        table[:, bi, 0] = metrics.mean_ratio(real[sel], uniform[sel])
        for qi, kind in ((1, "dist"), (2, "pos")):
            for h in range(n_heads):
                ok = np.isfinite(real[sel, h]) & np.isfinite(en[kind][sel, h])
                if ok.any():
                    table[h, bi, qi] = real[sel, h][ok].mean() / en[kind][sel, h][ok].mean()
    # the arrow of each destination uses weight - equal weight (metrics.weight_arrows): equal weights give 0
    direction = np.array([np.nanmean(np.abs(metrics.weight_arrows(e.dst, alpha[:, h] - e.w_eq, e.bearing, e.n_dst)))
                          for h in range(n_heads)])
    types = []
    for h in range(n_heads):
        r_eq, q_d, q_p = table[h, 0]
        kind = "distance" if q_d >= EXPLAINED else "direction" if q_p >= EXPLAINED else "content (after position)"
        if e.block == "Encoder":        # the encoder classes of the blog: "near equal weights" first
            types.append("near equal weights" if r_eq >= EXPLAINED else kind)
        else:                           # the decoder: every head through all the tests, R_equal near 1 added
            types.append(kind + (" (spread as equal weights)" if r_eq >= EXPLAINED else ""))
    print(f"{e.block}: what explains the Dirichlet ratio (a quotient >= {EXPLAINED}): "
          + "; ".join(f"{k}: {[h for h in range(n_heads) if types[h] == k]}" for k in sorted(set(types))))
    return GeometryVsContent(table, direction, types)


# ── direction and similarity of the heads ────────────────────────────────────
@dataclass
class Directions:
    direction: np.ndarray          # [heads] complex mean arrow (the same side everywhere)
    local: np.ndarray              # [heads] mean length of the arrow of each destination (local preference)
    direction_bands: np.ndarray    # [heads, bands] complex mean arrow in each metrics.DIRECTION_BANDS band
    local_bands: np.ndarray        # [heads, bands]
    similarity: np.ndarray         # [heads, heads] correlation of (weight - equal weight) over all edges
    groups: list[list[int]]        # heads with similarity > SIMILAR


def directions(out, e: Edges, alpha) -> Directions:
    """The arrow of each destination, sum_j (a_ij - equal weight) exp(i bearing_ij), its mean over all destinations
    and over each latitude band (the global mean can hide a side that changes with the latitude); the similarity of
    the heads. Figures: {block}_head_direction_by_band, {block}_head_similarity."""
    n_h = alpha.shape[1]
    bands = list(metrics.DIRECTION_BANDS)
    direction, local = np.zeros(n_h, dtype=complex), np.zeros(n_h)
    direction_bands, local_bands = np.zeros((n_h, len(bands)), dtype=complex), np.zeros((n_h, len(bands)))
    for h in range(n_h):
        arrow = metrics.weight_arrows(e.dst, alpha[:, h].astype(np.float64) - e.w_eq, e.bearing, e.n_dst)
        direction[h], local[h] = arrow.mean(), np.abs(arrow).mean()
        direction_bands[h], local_bands[h] = metrics.arrows_by_band(arrow, e.lat)
    draw(out, f"{e.prefix}_head_direction_by_band", dict(
        direction=np.asarray(direction_bands), local=np.asarray(local_bands), bands=bands,
        suptitle=(f"{e.block}: the mean arrow of each head in each latitude band (weight - equal weight; east right, "
                  f"north up)\nan arrow: the {e.node}s of the band read more on that side; legend: mean length of each "
                  f"{e.node}'s own arrow")), fn="direction_by_band")

    similarity = np.corrcoef((alpha.astype(np.float64) - e.w_eq[:, None]).T)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(similarity, cmap="RdBu_r", vmin=-1, vmax=1)
    for r in range(n_h):
        for c in range(n_h):
            ax.text(c, r, f"{similarity[r, c]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(n_h)); ax.set_yticks(range(n_h))
    ax.set_xlabel("head"); ax.set_ylabel("head")
    ax.set_title(f"{e.block}: similarity of the heads (correlation of weight - equal weight over all edges)", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    out.savefig(fig, f"{e.prefix}_head_similarity.png")
    groups = head_groups(similarity)
    print(f"{e.block}: groups of heads that read the same sources (correlation > {SIMILAR}): {groups}")
    return Directions(direction, local, direction_bands, local_bands, similarity, groups)


# ── redundancy: what the heads send ──────────────────────────────────────────
def send_cos(cov, P):
    """cov [heads, heads, d, d]: covariance of the messages m_h, m_g over the destinations; P [C, heads, d]: the
    projection. Returns the rms of what each head sends, |P_h (m_h - mean)|, and the cos between two heads."""
    PtP = torch.einsum("khd,kge->hgde", P.double(), P.double())
    gram = torch.einsum("hgde,hgde->hg", cov.double(), PtP).cpu().numpy()   # E[(P_h m_h)^T (P_g m_g)], centred
    size = np.sqrt(np.maximum(np.diag(gram), 0))
    return size, gram / np.maximum(np.outer(size, size), 1e-30)


def ov_cos(blk) -> np.ndarray:
    """cos between the value matrices OV_h = P_h V_h of two heads (weights only)."""
    H, d = blk.num_heads, blk.out_channels_conv
    Ph = blk.projection.weight.detach().double().view(-1, H, d)
    Vh = blk.lin_value.weight.detach().double().view(H, d, -1)
    g = np.zeros((H, H))
    for a in range(H):
        for b in range(a, H):
            g[a, b] = g[b, a] = float(((Ph[:, a].T @ Ph[:, b]) * (Vh[a] @ Vh[b].T)).sum())
    return g / np.sqrt(np.outer(np.diag(g), np.diag(g)))


def redundancy_figure(out, block: str, s_cos, o_cos):
    draw(out, f"{block.lower()}_head_redundancy", dict(send_cos=np.asarray(s_cos).tolist(),
                                                     ov_cos=np.asarray(o_cos).tolist(), block=block), fn="head_redundancy")


# ── what each head sends and writes (maps) ───────────────────────────────────
def head_size_numbers(fn, msgs, upd) -> dict:
    """The sizes of each head: its matrices (head_matrix_measures) and the rms over the points of its message
    |P_h m| and its update |P_h (m + r)|."""
    mat = metrics.head_matrix_measures(fn.blk.lin_query.weight, fn.blk.lin_key.weight, fn.blk.lin_value.weight,
                                       fn.blk.projection.weight, upd.shape[1])
    rms_ = lambda a: np.sqrt(np.mean(np.asarray(a, np.float64) ** 2, axis=0)).tolist()   # noqa: E731
    return dict(ov_norm=mat["ov_norm"].tolist(), ov_rank=mat["ov_rank"].tolist(), qk_norm=mat["qk_norm"].tolist(),
                qk_rank=mat["qk_rank"].tolist(), msg_rms=rms_(msgs), upd_rms=rms_(upd))


def head_maps(out, graph, block: str, fn, base, refs):
    """For each head: the value of each source |v_j|, and at each destination the update |P_h (m_i + r_i)| and the
    self term |P_h r_i|, with the reference fields. Returns the updates [n_dst, heads] and the sizes of each head
    (head_size_numbers) for forecast.head_summary."""
    from aifs_lens.steps.mapper_paths import head_sends_messages, head_updates
    from aifs_lens.plotting.plots import plot_head_fields
    enc = block == "Encoder"
    ll_n320 = (np.degrees(graph.data_latlon_rad[:, 1]), np.degrees(graph.data_latlon_rad[:, 0]))
    ll_o96 = (np.degrees(graph.hidden_latlon_rad[:, 1]), np.degrees(graph.hidden_latlon_rad[:, 0]))
    (lon_s, lat_s), (lon_d, lat_d) = (ll_n320, ll_o96) if enc else (ll_o96, ll_n320)
    src, dst = ("N320 source", "O96 node") if enc else ("O96 source", "N320 point")
    unit = "the size of the vector (latent units)"
    _, msgs, values, _ = head_sends_messages(fn, base, raw=True)
    out.savefig(plot_head_fields(values, lon_s, lat_s, refs, f"{block}, each head: VALUES: the value vector of each "
                                 f"{src}, |v_j| (the numbers of the head, no projection)", unit), f"{block.lower()}_head_values.png")
    upd, slf, _, _ = head_updates(fn, base)
    for vals, what, name in ((upd, "ATTENTION UPDATE of each head, with its self term: |P_h (m_i + r_i)|", "head_updates"),
                             (slf, f"SELF TERM of each head (from the {dst} itself): |P_h r_i|", "head_self")):
        draw(out, f"{block.lower()}_{name}", dict(values=vals, lon=lon_d, lat=lat_d, refs=refs,
                                                  suptitle=f"{block}, each head: {what}", unit=unit), fn="head_fields")
    return upd, head_size_numbers(fn, msgs, upd)


# ── the parts of the block output ────────────────────────────────────────────
def part_maps(out, block: str, fn, base, lon, lat, sum_text: str, extra=None):
    """The parts of the block output at each destination, from one forward pass (mapper_paths.forward_parts): the
    size of each part and the cos of each pair. Figures {block}_update_maps and (encoder) {block}_update_cos_maps.
    extra: more plot data for the sizes figure (the decoder adds the sizes after the output layer)."""
    from aifs_lens.steps.mapper_paths import PART_NAMES, forward_parts
    sz, cs, bn = forward_parts(fn, base)
    node = "O96 node" if block == "Encoder" else "N320 point"
    common = dict(lon=lon, lat=lat, names=list(PART_NAMES), block=block, node=node, bias=bn,
                  sum=sum_text)
    draw(out, f"{block.lower()}_update_maps", dict(common, sizes=sz, **(extra or {})), fn="part_sizes")
    print(f"{block} parts, rms over the destinations: " + ", ".join(
        f"{n} {np.sqrt(np.mean(sz[:, k] ** 2)):.1f}" for k, n in enumerate(PART_NAMES)) + f"; |b| {bn:.1f}")
    return common, cs


# ── one part of the input changed ────────────────────────────────────────────
def forecast_error_setup(run, model, graph, inputs):
    """For the +6 h forecast error of a changed case, as forecast.forecast_test: the output columns and the analysis
    6 h later of the prognostic variables; mse(f) gives the area-mean squared error of each variable (None: no
    analysis). The error ratio of a case: sqrt(median over the variables of mse / mse of the normal forecast)."""
    from aifs_lens.steps.capture import verification_analysis
    from aifs_lens.steps.decoder import output_names
    out_names, prognostic = output_names(model)
    in_idx = {v: i for i, v in enumerate(inputs.var_order)}
    prog = [v for v in prognostic if v in in_idx]
    oi = np.array([out_names[v] for v in prog]); ii = np.array([in_idx[v] for v in prog])
    _, verif, _ = verification_analysis(run, model, inputs, download=False)
    analysis = verif[:, ii].astype(np.float64) if verif is not None else None
    if analysis is None:
        print("no analysis 6 h later: the forecast error bar is not drawn")

    def mse(f):
        return graph.area_mean((f[:, oi].astype(np.float64) - analysis) ** 2) if analysis is not None else None
    return mse


def changed_input_figures(out, block: str, names, ref_name, tv, out_change, fc_err, chain, paths, output_name=None):
    """The figures and tables of changed_input: {block}_input_parts_effect (output change and +6 h forecast error of
    each change), {block}_input_paths (the chain of each change through the block), and the tables of the chain and
    of the first-order paths. tv: [heads, changes] mean weights change."""
    from aifs_lens.steps.mapper_paths import HEAD_SENS, PATHS
    from aifs_lens.plotting.plots import INPUT_PART_NOTE, input_part_label
    p = block.lower()
    print(f"{block} with one part of the input changed (output change, +6 h forecast RMSE ratio):")
    for n in names:
        print(f"  {n:90s} {out_change[n]:8.3f} {fc_err[n]:8.3f}")
    short = [input_part_label(n) + (" *" if "set to" in n else "") for n in names]
    draw(out, f"{p}_input_parts_effect", dict(
        tv=np.asarray(tv).tolist(), short=short, ref_name=ref_name, block=block,
        output_name=output_name or f"{p} output", output_change=[out_change[n] for n in names],
        forecast_error=[fc_err[n] for n in names]), fn="input_parts_effect")
    keys = ("values", "messages", "update", "self", "mlp", "values_out", "messages_out", "mlp_out", "skip_out", "y_out")
    draw(out, f"{p}_input_paths", dict(
        chain={n: {k: np.asarray(chain[n][k]).tolist() if np.ndim(chain[n][k]) else float(chain[n][k]) for k in keys}
               for n in names}, short=short, block=block, ref_name=ref_name, note=INPUT_PART_NOTE,
        weights=np.asarray(tv).tolist()), fn="input_chain")
    H = len(next(iter(chain.values()))["values"])
    out.table([{"input": n, "head": h, **{k: float(chain[n][k][h]) for k in ("values", "messages", "update", "self",
                                                                            "values_out", "messages_out")},
                **{f"sens_{k}": float(paths[n]["head"][k][h]) for k in HEAD_SENS}} for n in names for h in range(H)],
              f"{p}_input_chain_heads")
    out.table([{"input": n, **{k: chain[n][k] for k in ("mlp", "mlp_out", "skip_out", "y_out", "output")},
                **{f"sens_{k}_block": paths[n]["block"][k] for k in PATHS + ("all",)}, "first_order_check": paths[n]["check"]}
               for n in names], f"{p}_input_chain_block")
