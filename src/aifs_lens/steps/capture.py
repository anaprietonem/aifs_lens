"""Capture: the model, its graphs, the encoder inputs of the run date, and the encoder attention.

Every later section works on these results; none of them changes them.

  capture.model              the AIFS checkpoint, loaded in float32
  capture.graph              the encoder / decoder graphs, coordinates, isolated N320 points
  capture.inputs             the snapshot of the date, the encoder input as the model builds it,
                             the variable names and the encoder output (the processor input)
  capture.encoder_attention  the attention weight of every encoder edge, all heads
  capture.processor_decoder  the processor forward pass, and the attention weight of every
                             decoder edge with what is needed to split the decoder state
  capture.decoder_chunked    the decoder in blocks of N320 points, on the GPU, checked against
                             the normal pass; the later sections run it with one change

From cells 2, 5, 8, 10, 12, 38, 48 and the first part of cell 21 of
aifs_laplacian_entrophy.ipynb.

The model is changed in one way: ``capture.processor_decoder`` casts the
processor to float16 (its flash-attention kernel needs it) and it stays so;
the encoder and the decoder stay in float32.
"""

from __future__ import annotations

import gc
import os
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from aifs_lens.steps import hooks, metrics
from aifs_lens import models
from aifs_lens.models import LoadedModel
from aifs_lens.models.loader import var_order_of
from aifs_lens.run.pipeline import step

R_EARTH_KM = metrics.R_EARTH_KM


# ── results ────────────────────────────────────────────────────────────────
@dataclass
class Graph:
    name_data: str
    name_hidden: str
    n_data: int                       # N320 points (542,080)
    n_hidden: int                     # O96 points (40,320)
    data_latlon_rad: np.ndarray       # [n_data, 2] latitude, longitude
    hidden_latlon_rad: np.ndarray     # [n_hidden, 2]
    hidden_lat_deg: np.ndarray        # [n_hidden]
    hidden_lon_deg: np.ndarray        # [n_hidden]
    data_lat_deg: np.ndarray          # [n_data]
    data_lon_deg: np.ndarray          # [n_data]
    data_latlon_deg: np.ndarray       # [n_data, 2] float64
    hidden_latlon_deg: np.ndarray     # [n_hidden, 2] float64
    isolated_n320_enc: np.ndarray     # [n_data] bool: no encoder edge
    isolated_n320_dec: np.ndarray     # [n_data] bool: no decoder edge
    dist_n320_to_o96: np.ndarray      # [n_data] km to the nearest O96 point
    enc_cutoff_km: float              # the longest encoder edge
    area_weight: np.ndarray = None    # [n_data] area of each N320 cell (largest 1), the training loss's node weights

    def area_mean(self, a, axis=0):
        """Area-weighted mean over the N320 points (axis), as in the training loss."""
        w = np.ones(self.n_data) if self.area_weight is None else self.area_weight
        w = w.reshape((-1,) + (1,) * (np.ndim(a) - 1)) if axis == 0 else w
        return (np.asarray(a) * w).sum(axis=axis) / w.sum()


@dataclass
class EncoderInputs:
    snapshot_path: str
    timestamp: str                    # time of the last input state T (ISO)
    var_order: list[str]              # the 103 input variables, in the order of the snapshot
    x_snapshot: torch.Tensor          # [1, 2, 1, n_data, 103]: T - 6 h, T
    x_data_latent: torch.Tensor       # [n_data, 218]: 103 at T - 6 h | 103 at T | 12 node attributes
    x_data_node_attrs: torch.Tensor   # [n_data, 12]: 4 position numbers, 8 learned numbers
    x_hidden_latent: torch.Tensor     # [n_hidden, 12]
    shard_shapes: tuple
    processor_input: torch.Tensor     # [n_hidden, 1024]: the encoder output
    fields_tm6: np.ndarray            # [n_data, 103] the analysis at T - 6 h
    fields_t0: np.ndarray             # [n_data, 103] the analysis at T
    weather: np.ndarray               # [n_data, 206] the weather columns of x_data_latent
    # a model with more input columns than [T - 6 h | T | node attributes] (AIFS-ENS, ens.py): they are the last ones
    extra_vars: tuple = ()            # the variable of each extra column (its state T, smoothed; None: the step number)
    extra_tm6: torch.Tensor = None    # [n_data, extras] the same columns made from the state T - 6 h
    build: object = None              # a state [1, 2, 1, n_data, vars] -> the encoder input [n_data, columns]

    @property
    def n_vars(self) -> int:
        return self.x_snapshot.shape[-1]

    @property
    def n_weather(self) -> int:
        return self.x_snapshot.shape[1] * self.x_snapshot.shape[-1]

    @property
    def n_extra(self) -> int:
        return len(self.extra_vars)

    @property
    def n_learned(self) -> int:
        """Learned numbers of each node (after its 4 position numbers); 0 for AIFS-ENS."""
        return self.x_hidden_latent.shape[1] - 4

    @property
    def cols_learned(self) -> slice:
        return slice(self.n_weather + 4, self.n_weather + 4 + self.n_learned)

    @property
    def cols_t(self):
        """The columns made from the state T (with the extra ones)."""
        V, n = self.n_vars, self.x_data_latent.shape[1]
        return slice(V, 2 * V) if not self.n_extra else list(range(V, 2 * V)) + list(range(n - self.n_extra, n))

    def cols_of(self, vi: int) -> list[int]:
        """All the columns of the variable number vi: T - 6 h, T and its extra column."""
        n0 = self.x_data_latent.shape[1] - self.n_extra
        return [vi, vi + self.n_vars] + [n0 + k for k, v in enumerate(self.extra_vars) if v == self.var_order[vi]]

    def old_state_only(self, x):
        """T replaced by T - 6 h, in place, in an encoder input x."""
        V = self.n_vars
        x[:, V:2 * V] = x[:, :V]
        if self.n_extra:
            x[:, -self.n_extra:] = self.extra_tm6.to(device=x.device, dtype=x.dtype)
        return x

    @property
    def x_last(self) -> torch.Tensor:
        """[1, 1, n_data, 103] the last input state T (CPU, float32), as the model output adds it."""
        return self.x_snapshot[:, -1].float().cpu()


@dataclass
class MapperAttention:
    edge_index: np.ndarray            # [2, edges]: source, destination
    alpha: np.ndarray                 # [edges, heads] post-softmax weights

    @property
    def src(self) -> np.ndarray:
        return np.asarray(self.edge_index[0])

    @property
    def dst(self) -> np.ndarray:
        return np.asarray(self.edge_index[1])

    @property
    def n_heads(self) -> int:
        return self.alpha.shape[1]


# ── helpers ────────────────────────────────────────────────────────────────
def run_encoder(model: LoadedModel, inputs: EncoderInputs, x_data=None, x_hidden=None) -> torch.Tensor:
    """The encoder output [n_hidden, 1024] for the given inputs (default: the inputs of the date)."""
    _, out = model.net.encoder(
        (inputs.x_data_latent if x_data is None else x_data,
         inputs.x_hidden_latent if x_hidden is None else x_hidden),
        batch_size=1, shard_shapes=inputs.shard_shapes, model_comm_group=None,
    )
    return out


# the state_convert of the loaded model (capture.model sets it): a stored state [..., 103], normalised by AIFS 1.1 ->
# the variables and the normalisation of the model in use. None: the stored state as it is.
STATE_CONVERT = None


def load_state(path: str, device="cpu") -> tuple[torch.Tensor, str]:
    """A stored analysis file -> ([1, times, 1, n_data, vars] in the normalisation of the model in use, its time)."""
    d = torch.load(path, map_location=device, weights_only=False)
    x = d["data"]
    return (x if STATE_CONVERT is None else STATE_CONVERT(x)), str(d.get("timestamp", ""))


def read_var_order(ckpt: str) -> list[str]:
    """The input variables in snapshot order, from the ``data_indices`` of the checkpoint.

    ``load_aifs_checkpoint`` keeps only the inner model, not the outer
    ``AnemoiModelInterface`` that carries ``data_indices``, so the file is
    read again for them (as ``aifs_lens.data.download_real_snapshot`` does).
    """
    from aifs_lens.models.loader import _StubPickle

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj = torch.load(ckpt, map_location="cpu", pickle_module=_StubPickle, weights_only=False)
    order = var_order_of(obj)
    del obj
    gc.collect()
    return order


def _xyz_deg(latlon):
    la, lo = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)


# ── steps ──────────────────────────────────────────────────────────────────
@step("capture", "model", needs=("run",), cell=2)
def model(out, run) -> LoadedModel:
    """Load the model that AIFS_LENS_MODEL selects (default: AIFS Single 1.1) in float32 (see aifs_lens.models)."""
    global STATE_CONVERT
    m = models.adapter().load(run)
    STATE_CONVERT = m.state_convert
    return m


@step("capture", "graph", needs=("model",), cell=5)
def graph(out, model) -> Graph:
    """The encoder and decoder graphs of the checkpoint, and the N320 points with no encoder edge."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    net = model.net
    g = net._graph_data
    print("Node types:", g.node_types)
    print("Edge types:", g.edge_types)
    name_data, name_hidden = net._graph_name_data, net._graph_name_hidden
    print(f"data node type: {name_data!r}  hidden node type: {name_hidden!r}")
    n_data, n_hidden = g[name_data].num_nodes, g[name_hidden].num_nodes
    print(f"n_data={n_data}  n_hidden={n_hidden}")

    # The edge types are found, not assumed: the "to" label can change between configs.
    edge_type_enc = next(et for et in g.edge_types if et[0] == name_data and et[2] == name_hidden)
    edge_type_dec = next(et for et in g.edge_types if et[0] == name_hidden and et[2] == name_data)
    print(f"encoder edge type: {edge_type_enc}")
    print(f"decoder edge type: {edge_type_dec}")

    B_enc = metrics.build_biadjacency(g, edge_type_enc, n_data, n_hidden)
    metrics.summarize_degrees(np.asarray(B_enc.sum(axis=1)).flatten(), "encoder fan-out (N320 side)")
    metrics.summarize_degrees(np.asarray(B_enc.sum(axis=0)).flatten(), "encoder fan-in (O96 side)")
    B_dec = metrics.build_biadjacency(g, edge_type_dec, n_hidden, n_data)
    metrics.summarize_degrees(np.asarray(B_dec.sum(axis=1)).flatten(), "decoder fan-out (O96 side)")
    metrics.summarize_degrees(np.asarray(B_dec.sum(axis=0)).flatten(), "decoder fan-in (N320 side, ~3 if KNN)")
    edge_type_proc = (name_hidden, "to", name_hidden)

    # Isolated nodes and connected parts. An N320 node with no encoder edge
    # never sends its input into the processor; one with no decoder edge gets
    # no forecast from the processor.
    def connectivity(B, name):
        deg_src = np.asarray(B.sum(axis=1)).ravel()
        deg_dst = np.asarray(B.sum(axis=0)).ravel()
        n_parts, labels = connected_components(sparse.bmat([[None, B], [B.T, None]]).tocsr(), directed=False)
        sizes = np.bincount(labels)
        print(f"{name}: {B.nnz:,} edges")
        print(f"  isolated source nodes     : {(deg_src == 0).sum():6d} of {B.shape[0]:,}")
        print(f"  isolated destination nodes: {(deg_dst == 0).sum():6d} of {B.shape[1]:,}")
        print(f"  connected parts           : {n_parts} (largest: {sizes.max():,} nodes; "
              f"single isolated nodes: {(sizes == 1).sum()})")
        return deg_src == 0, deg_dst == 0

    data_latlon_deg = np.degrees(g[name_data].x.cpu().numpy().astype(np.float64))
    hidden_latlon_deg = np.degrees(g[name_hidden].x.cpu().numpy().astype(np.float64))
    isolated_n320_enc, _ = connectivity(B_enc, "encoder (N320 -> O96)")
    _, isolated_n320_dec = connectivity(B_dec, "decoder (O96 -> N320)")
    n_proc_edges = (g[edge_type_proc]["edge_index"].shape[1]
                    if edge_type_proc in g.edge_types and "edge_index" in g[edge_type_proc] else 0)
    print(f"hidden -> hidden: {n_proc_edges} edges (the processor uses the sliding window over the node list, "
          "not a graph)")

    # Distance of each N320 node to the nearest O96 node, and the encoder cut-off radius.
    d_chord, _ = cKDTree(_xyz_deg(hidden_latlon_deg)).query(_xyz_deg(data_latlon_deg))
    dist_n320_to_o96 = 2 * R_EARTH_KM * np.arcsin(np.clip(d_chord / 2, 0, 1))
    ei = g[edge_type_enc]["edge_index"].numpy()
    enc_len = 2 * R_EARTH_KM * np.arcsin(np.clip(np.linalg.norm(
        _xyz_deg(data_latlon_deg[ei[0]]) - _xyz_deg(hidden_latlon_deg[ei[1]]), axis=1) / 2, 0, 1))
    enc_cutoff_km = float(enc_len.max())

    print(f"\nN320 nodes with no encoder edge: {isolated_n320_enc.sum()} "
          f"({100 * isolated_n320_enc.mean():.2f} % of all N320 nodes)")
    print(f"  longest encoder edge (cut-off radius): {enc_cutoff_km:.1f} km")
    if isolated_n320_enc.any():
        d = dist_n320_to_o96[isolated_n320_enc]
        print(f"  their distance to the nearest O96 node: min {d.min():.1f}, median {np.median(d):.1f}, max {d.max():.1f} km")
    print(f"  largest distance of any N320 node to its nearest O96 node: {dist_n320_to_o96.max():.1f} km")
    print("\n  |latitude|   N320 nodes   isolated   share")
    abs_lat = np.abs(data_latlon_deg[:, 0])
    for a, b in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 91)]:
        sel = (abs_lat >= a) & (abs_lat < b)
        print(f"   {a:2d} - {min(b, 90):2d}    {sel.sum():9,d}   {isolated_n320_enc[sel].sum():8d}   "
              f"{100 * isolated_n320_enc[sel].mean():5.2f} %")


    hidden_deg = torch.rad2deg(g[name_hidden].x.cpu()).numpy()
    data_deg = torch.rad2deg(g[name_data].x.cpu()).numpy()
    return Graph(
        name_data=name_data, name_hidden=name_hidden, n_data=n_data, n_hidden=n_hidden,
        data_latlon_rad=g[name_data].x.cpu().numpy(), hidden_latlon_rad=g[name_hidden].x.cpu().numpy(),
        hidden_lat_deg=hidden_deg[:, 0], hidden_lon_deg=hidden_deg[:, 1],
        data_lat_deg=data_deg[:, 0], data_lon_deg=data_deg[:, 1],
        data_latlon_deg=data_latlon_deg, hidden_latlon_deg=hidden_latlon_deg,
        isolated_n320_enc=isolated_n320_enc, isolated_n320_dec=isolated_n320_dec,
        dist_n320_to_o96=dist_n320_to_o96, enc_cutoff_km=enc_cutoff_km,
        area_weight=(g[name_data]["area_weight"].cpu().numpy().astype(np.float64).ravel()
                     if "area_weight" in g[name_data] else np.ones(n_data)),
    )


@step("capture", "inputs", needs=("run", "model"), cell=8)
def inputs(out, run, model) -> EncoderInputs:
    """The ECMWF analysis snapshot of the run date, the encoder input, and the encoder output."""
    import einops
    from anemoi.models.distributed.shapes import get_shape_shards

    from aifs_lens.data import download_real_snapshot, snapshot_is_current

    # Two operational analyses 6 h apart (T - 6 h and T): AIFS was trained on
    # IFS analysis, not ERA5. One cached file per date. A file written by an
    # old version of download_real_snapshot has wrong inputs; it is kept
    # under a new name and downloaded again.
    cache = os.path.join(run.cache_dir, f"aifs_snap_{run.date}{run.time[:2]}.pt")
    if snapshot_is_current(cache):
        print(f"✓ Snapshot loaded from cache ({os.path.getsize(cache) / 2**20:.0f} MB)\n  {cache}")
    else:
        if os.path.isfile(cache):
            old = cache.replace(".pt", "_old_wrong_inputs.pt")
            os.replace(cache, old)
            print(f"The cached snapshot has wrong inputs (old version). Kept as\n  {old}")
        print(f"Downloading real ECMWF snapshot → {cache}")
        download_real_snapshot(cache, ckpt_path=model.ckpt, date=run.date, time=run.time, verbose=True)
        print(f"\n✓ Snapshot saved ({os.path.getsize(cache) / 2**20:.0f} MB) → {cache}")

    net, device = model.net, model.device
    x_snapshot, timestamp = load_state(cache, device)
    x_snapshot = x_snapshot.to(device=device, dtype=next(net.parameters()).dtype)     # [1, 2, 1, N320, 103]
    # The encoder input as AnemoiModelEncProcDec._assemble_input builds it.
    x_hidden_latent = net.node_attributes(net._graph_name_hidden, batch_size=1)        # [O96, 12]
    x_data_node_attrs = net.node_attributes(net._graph_name_data, batch_size=1)        # [N320, 12]

    def build(x):
        if hasattr(net, "encoder_input"):                                              # AIFS-ENS: more columns (ens.py)
            return net.encoder_input(x)
        return torch.cat((einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)"),
                          x_data_node_attrs), dim=-1)
    x_data_latent = build(x_snapshot)                                                  # [N320, 218]
    extra_vars = tuple(getattr(net, "extra_vars", ()))
    extra_tm6 = build(x_snapshot[:, [0, 0]])[:, -len(extra_vars):].cpu() if extra_vars else None
    shard_shapes = (get_shape_shards(x_data_latent, 0), get_shape_shards(x_hidden_latent, 0))
    if x_data_latent.is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    with torch.no_grad():
        _, processor_input = net.encoder((x_data_latent, x_hidden_latent), batch_size=1,
                                         shard_shapes=shard_shapes, model_comm_group=None)
    processor_input = processor_input.detach()
    print(f"✓ encoder latent: {tuple(processor_input.shape)}")

    var_order = read_var_order(model.ckpt)
    print(f"✓ recovered {len(var_order)} input-variable order from checkpoint data_indices")
    snap_cpu = x_snapshot.cpu()
    fields_tm6 = snap_cpu[0, 0, 0].float().numpy()                                     # time index 0: T - 6 h
    fields_t0 = snap_cpu[0, 1, 0].float().numpy()                                      # time index 1: T
    n_wx = x_snapshot.shape[1] * x_snapshot.shape[-1]
    weather = x_data_latent[:, :n_wx].detach().float().cpu().numpy()
    print(f"✓ loaded {len(var_order)} variables x 2 timesteps = {n_wx} channels on N320 ({weather.shape[0]} nodes)")
    res = EncoderInputs(
        snapshot_path=cache, timestamp=timestamp, var_order=var_order, x_snapshot=x_snapshot, x_data_latent=x_data_latent,
        x_data_node_attrs=x_data_node_attrs, x_hidden_latent=x_hidden_latent, shard_shapes=shard_shapes,
        processor_input=processor_input, fields_tm6=fields_tm6, fields_t0=fields_t0, weather=weather,
        extra_vars=extra_vars, extra_tm6=extra_tm6, build=build,
    )
    if run.options.get("download_analyses") is not False:      # the analysis at T + 6 h, for the skill of the later steps
        try:
            verification_analysis(run, model, res, download=True)
        except Exception as e:                                 # not out yet or no network: the steps give no skill
            print(f"no analysis at T + 6 h ({e}); the later steps give no skill")
    return res


@step("capture", "encoder_attention", needs=("model", "inputs"), cell=12)
def encoder_attention(out, model, inputs) -> MapperAttention:
    """The attention weight of every encoder edge, all heads."""
    conv = model.net.encoder.proc.conv
    with torch.no_grad(), hooks.capture_full_conv_attention(conv):
        run_encoder(model, inputs)
    edge_index, alpha = hooks.collected_attention(conv)
    print(f"✓ captured full encoder attention: {alpha.shape[0]} edges, {alpha.shape[1]} heads")

    # The weights of each O96 node must sum to 1 in every head.
    dst = np.asarray(edge_index[1])
    a = np.asarray(alpha, dtype=np.float64)
    row_err = max(float(np.abs(np.bincount(dst, weights=a[:, h])[np.unique(dst)] - 1).max())
                  for h in range(a.shape[1]))
    out.check("capture.encoder", edges=a.shape[0], heads=a.shape[1], alpha_row_sum_max_error=row_err)
    return MapperAttention(edge_index, alpha)


# ── processor and decoder ──────────────────────────────────────────────────
@dataclass
class DecoderCapture:
    x_latent_proc: torch.Tensor       # [n_hidden, 1024] processor output + its residual (float32, CPU)
    x_data_cpu: torch.Tensor          # [n_data, 218] the N320 input of the decoder (CPU)
    edge_index: np.ndarray            # [2, edges]: O96 source, N320 destination
    alpha: np.ndarray                 # [edges, heads] post-softmax weights
    split: hooks.DecoderSplitCapture  # the parts of the decoder state (see hooks.DecoderSplitCapture)

    @property
    def attention(self) -> MapperAttention:
        return MapperAttention(self.edge_index, self.alpha)


def processor_fp16(model: LoadedModel, inputs: EncoderInputs) -> torch.Tensor:
    """The processor input in float16, with the processor cast to float16 (flash attention needs it)."""
    model.net.processor.half().to(model.device)       # flash attention runs on the GPU only
    return inputs.processor_input.half().to(model.device)


@step("capture", "processor_decoder", needs=("model", "inputs"), cell=38)
def processor_decoder(out, model, inputs) -> DecoderCapture:
    """The real processor forward pass, and the attention weight of every decoder edge."""
    # The processor runs in float16 (flash attention); the decoder runs ONE
    # time on the CPU in float32 (all 1.6 M edges do not fit on a 23 GB GPU).
    from anemoi.models.distributed.shapes import get_shape_shards

    net, device = model.net, model.device
    net.processor.to(device)               # flash attention runs on the GPU only
    x16 = processor_fp16(model, inputs).to(device)
    n_hidden, d_model = inputs.processor_input.shape
    with torch.no_grad():
        x_proc = net.processor(x16, batch_size=1, shard_shapes=[[n_hidden, d_model]], model_comm_group=None)
    # x_latent_proc = processor(x_latent) + x_latent, as in AnemoiModelEncProcDec.forward
    x_latent_proc = (x_proc.float() + inputs.processor_input.to(x_proc.device)).detach()
    print(f"✓ processor output (+residual): {tuple(x_latent_proc.shape)}")
    # The processor replayed block by block (as the processor tests run it) must give the same output.
    blocks = hooks.processor_blocks(net)
    with torch.no_grad():
        x = x16
        if hasattr(net.processor, "replay"):               # AIFS-ENS: the blocks also need the noise (ens.py)
            x = net.processor.replay(x)
        else:
            for b in blocks:
                x = b(x, [[n_hidden, d_model]], 1, model_comm_group=None)
    diff = (x.float() - x_proc.float()).abs().max().item()
    print(f"max |processor replayed block by block - real processor output| = {diff:.4f} (~0, modulo fp16 rounding)")
    out.check("capture.processor", layers=len(blocks), blocks_vs_real_max_abs_diff=diff)

    print("Freeing GPU memory before the decoder (CPU) ...")
    net.processor.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    net.decoder.cpu().float()
    x_proc_cpu = x_latent_proc.cpu()
    # The N320 input of the decoder: the encoder returns its data input unchanged.
    x_data_cpu = inputs.x_data_latent.detach().cpu()
    shard_shapes = (get_shape_shards(x_proc_cpu, 0), get_shape_shards(x_data_cpu, 0))
    print("Running decoder on CPU (one pass, all edges) ...")
    conv = net.decoder.proc.conv
    with torch.no_grad(), hooks.DecoderSplitCapture(net.decoder) as split, hooks.capture_full_conv_attention(conv):
        net.decoder((x_proc_cpu, x_data_cpu), batch_size=1, shard_shapes=shard_shapes, model_comm_group=None)
    edge_index, alpha = hooks.collected_attention(conv)
    print(f"✓ captured full decoder attention: {alpha.shape[0]} edges, {alpha.shape[1]} heads")
    net.decoder.to(device)
    net.processor.to(device)
    return DecoderCapture(x_proc_cpu, x_data_cpu, edge_index, alpha, split)


class ChunkedDecoder:
    """The decoder in blocks of N320 points, with the layers of the real decoder.

    The normal decoder pass makes all 1,626,240 edge vectors at once and does
    not fit on the GPU. For each block of points:
        t_i = emb_nodes_dst(x_i)                       (N320 input, 218 columns)
        q_i = lin_query(norm(t_i)),  x_r,i = lin_self(norm(t_i))
        k_j = lin_key(norm(s_j)),    v_j = lin_value(norm(s_j))    (s_j: processor output)
        e_ij = lin_edge(edge attributes)
        a_ij,h = softmax_j( q_i,h . (k_j,h + e_ij,h) / sqrt(d) )
        m_i,h = sum_j a_ij,h (v_j,h + e_ij,h)
        o_i = projection(m_i + x_r,i) + t_i ;  y_i = extractor(MLP(o_i) + o_i)
    """

    def __init__(self, model: LoadedModel):
        self.model = model

    @torch.no_grad()
    def __call__(self, x_proc, x_dst_in, edge_attr=None, remove_heads=(), head_means=None, equal_weights=False,
                 alpha_fixed=None, perturb_heads=(), mlp_mean=None, local_off=False,
                 remove_self_heads=(), self_means=None, keep_messages=None, want_output=True, want_alpha=False, want_means=False,
                 node_chunk=32768) -> dict:
        """One decoder pass.

        x_proc: [O96, 1024] processor output (with its residual); x_dst_in:
        [N320, 218] the N320 input; edge_attr: [edges, k] replaces the edge
        attributes (fixed + learned) in the order of ``decoder.edge_index_base``;
        remove_heads: the message of these heads is replaced by
        ``head_means[h]``; equal_weights: equal weights on the sources of each point;
        alpha_fixed: [edges, heads] weights to use instead (order of ``edge_index_base``);
        perturb_heads: the control of remove_heads, a random change of the message of these
        heads with the same size at each point as replacing it by ``head_means[h]``;
        mlp_mean: [d] the node MLP output of every point is this mean over the N320 points (want_means returns it as
        ``mlp_mean``, from the normal pass);
        local_off: the local path off, no self term and no skip (the query still reads the local input);
        remove_self_heads: the self term of these heads (their part of lin_self, the local route) is replaced by
        ``self_means[h]`` [heads, d] (the mean over the N320 points; want_means returns it as ``self_means``);
        keep_messages: a list; every 10th point's messages m [points, heads x d] are appended to it.
        Returns ``y`` [N320, outputs] (CPU), ``alpha`` [edges, heads] (numpy,
        order of ``edge_index_base``), ``head_means`` [heads, d].
        """
        from torch_geometric.utils import softmax as pyg_softmax

        dec, blk = self.model.net.decoder, self.model.net.decoder.proc
        assert not blk.qk_norm, "this function assumes no query/key normalisation"
        dev = blk.projection.weight.device
        H, d = blk.num_heads, blk.out_channels_conv
        n = x_dst_in.shape[0]
        ei = dec.edge_index_base.to(dev)
        src, dst = ei[0], ei[1]
        order = torch.argsort(dst, stable=True)                           # the edges of a block of points side by side
        starts = list(range(0, n, node_chunk))
        bounds = torch.searchsorted(dst[order], torch.tensor(starts + [n], device=dev))
        xs = blk.layer_norm_attention_src(x_proc.to(dev).float())
        k, v = blk.lin_key(xs), blk.lin_value(xs)
        ea = dec.trainable(dec.edge_attr, 1) if edge_attr is None else edge_attr.to(dev)
        af = None if alpha_fixed is None else torch.as_tensor(alpha_fixed, dtype=torch.float32).to(dev)
        out, ys = {}, []
        alpha_out = torch.zeros((src.shape[0], H), dtype=torch.float32) if want_alpha else None
        mean_sum = torch.zeros(H * d, device=dev, dtype=torch.float64)
        self_sum = torch.zeros(H * d, device=dev, dtype=torch.float64)
        mlp_sum = 0.0
        for ci, a0 in enumerate(starts):
            a1 = min(n, a0 + node_chunk)
            t = dec.emb_nodes_dst(x_dst_in[a0:a1].to(dev).float())
            tn = blk.layer_norm_attention_dest(t)
            eidx = order[bounds[ci]:bounds[ci + 1]]
            s_, d_ = src[eidx], dst[eidx] - a0
            e = blk.lin_edge(ea[eidx].float())
            if alpha_fixed is not None:
                al = af[eidx]
            elif equal_weights:
                deg = torch.bincount(d_, minlength=a1 - a0).clamp(min=1).float()
                al = (1.0 / deg[d_])[:, None].expand(-1, H)
            else:
                q = blk.lin_query(tn)
                score = (q[d_] * (k[s_] + e)).view(-1, H, d).sum(dim=-1) / d ** 0.5
                al = pyg_softmax(score, d_, num_nodes=a1 - a0)
            if want_alpha:
                alpha_out[eidx.cpu()] = al.float().cpu()
            if want_output or want_means:
                msg = ((v[s_] + e).view(-1, H, d) * al[:, :, None]).reshape(-1, H * d)
                m = torch.zeros((a1 - a0, H * d), device=dev, dtype=msg.dtype).index_add_(0, d_, msg)
                mean_sum += m.sum(dim=0).double()
                if keep_messages is not None:
                    keep_messages.append(m[::10].clone())
                for h in remove_heads:
                    m[:, h * d:(h + 1) * d] = head_means[h].to(device=dev, dtype=m.dtype)
                for h in perturb_heads:
                    sl = slice(h * d, (h + 1) * d)
                    delta = head_means[h].to(device=dev, dtype=m.dtype) - m[:, sl]
                    m[:, sl] = m[:, sl] + hooks.matched_random(delta, seed=1000 * h + ci)
                r = blk.lin_self(tn)
                self_sum += r.sum(dim=0).double()
                for h in remove_self_heads:
                    r[:, h * d:(h + 1) * d] = self_means[h].to(device=dev, dtype=r.dtype)
                if want_output:
                    o = blk.projection(m) if local_off else blk.projection(m + r) + t
                    u = blk.run_node_dst_mlp(o) if mlp_mean is None else mlp_mean.to(device=dev, dtype=o.dtype).expand_as(o)
                    mlp_sum = mlp_sum + u.sum(dim=0).double()
                    ys.append(dec.node_data_extractor(u + o).float().cpu())
        if want_output:
            out["y"] = torch.cat(ys)
        if want_alpha:
            out["alpha"] = alpha_out.numpy()
        if want_means:
            out["head_means"] = (mean_sum / n).float().view(H, d)
            out["self_means"] = (self_sum / n).float().view(H, d)
            if want_output:
                out["mlp_mean"] = (mlp_sum / n).float()
        return out


@dataclass
class DecoderChunked:
    run: ChunkedDecoder               # run(x_proc, x_dst_in, ...) -> {"y", "alpha", "head_means"}
    alpha_base: np.ndarray            # [edges, heads] the normal weights, order of decoder.edge_index_base
    edge_index_base: np.ndarray       # [2, edges]
    head_means: torch.Tensor          # [heads, d] mean message of each head over the N320 points


@step("capture", "decoder_chunked", needs=("model", "graph", "inputs", "processor_decoder"), cell=48)
def decoder_chunked(out, model, graph, inputs, processor_decoder) -> DecoderChunked:
    """The decoder in pieces on the GPU, checked against the normal decoder pass."""
    run = ChunkedDecoder(model)
    cap = processor_decoder
    ref = run(cap.x_latent_proc, cap.x_data_cpu, want_alpha=True, want_means=True)
    edge_index_base = model.net.decoder.edge_index_base.cpu().numpy()
    n_data = graph.n_data
    key_cap = np.asarray(cap.edge_index[0]).astype(np.int64) * n_data + np.asarray(cap.edge_index[1])
    key_base = edge_index_base[0].astype(np.int64) * n_data + edge_index_base[1]
    o_cap, o_base = np.argsort(key_cap), np.argsort(key_base)
    assert np.array_equal(key_cap[o_cap], key_base[o_base]), "the two edge lists are different"
    d_alpha = float(np.abs(cap.alpha[o_cap] - ref["alpha"][o_base]).max())
    d_y = float((ref["y"] - cap.split.output.float().cpu()).abs().max())
    print(f"check against the normal decoder pass: largest difference of a weight {d_alpha:.2e}, "
          f"of an output value {d_y:.2e} (the two must be near 0)")
    out.check("capture.decoder", edges=int(cap.alpha.shape[0]), heads=int(cap.alpha.shape[1]),
              chunked_vs_real_alpha_max_diff=d_alpha, chunked_vs_real_output_max_diff=d_y)
    res = DecoderChunked(run, ref["alpha"], edge_index_base, ref["head_means"])
    models.adapter().check_forecast(out, model, inputs, processor_decoder, res)
    return res


def verification_analysis(run, model: "LoadedModel", inputs: "EncoderInputs", download: bool = True):
    """``(path, [n_data, 103] analysis 6 h after T, valid time)``; None for the array if it is not there."""
    from aifs_lens.data import download_real_snapshot, snapshot_is_current

    t_verif = (np.datetime64(inputs.timestamp) + np.timedelta64(6, "h")).astype("datetime64[h]").item()
    path = os.path.join(run.cache_dir, f"aifs_snap_verif_{t_verif:%Y%m%d%H}.pt")
    # Downloads stay in run.cache_dir (ECMWF open data keeps only the last days):
    # an older-format copy is used when the date can no longer be downloaded.
    if download and not snapshot_is_current(path):
        try:
            download_real_snapshot(path, date=f"{t_verif:%Y%m%d}", time=f"{t_verif:%H%M}", ckpt_path=model.ckpt,
                                   verbose=False, single_time=True)
        except Exception as e:
            if not os.path.isfile(path):
                raise
            print(f"download failed ({e}); using the stored older-format analysis {path}")
    if not os.path.isfile(path):
        return path, None, t_verif
    return path, load_state(path)[0][0, -1, 0].float().numpy(), t_verif


FORECAST_ROW_VARS = ("z_500", "2t")


def forecast_fields(model: LoadedModel, inputs: EncoderInputs, decoder_run, latent: torch.Tensor,
                    variables=FORECAST_ROW_VARS, **decoder_change) -> dict:
    """The +6 h forecast (normalised units) of some variables at the N320 points: processor (float16) + residual ->
    decoder (with an optional change) -> output. ``latent`` is the encoder output [n_hidden, 1024]."""
    net, device = model.net, model.device
    processor_fp16(model, inputs)
    net.processor.to(device)
    x = latent.to(device)
    with torch.no_grad():
        o = net.processor(x.half(), batch_size=1, shard_shapes=[[x.shape[0], x.shape[1]]], model_comm_group=None)
        o = (o.float() + x.float()).detach()
        y = decoder_run(o, inputs.x_data_latent, **decoder_change)["y"]
        f = net._assemble_output(y.to(device), inputs.x_last.to(device), batch_size=1, ensemble_size=1,
                                 dtype=torch.float32)[0, 0].float().cpu().numpy()
    names = net.data_indices.model.output.name_to_index
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    res = {v: f[:, names[v]] for v in variables if v in names}
    res["_all"] = f                                       # all output columns, for the total change
    return res
