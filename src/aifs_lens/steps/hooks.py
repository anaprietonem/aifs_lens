"""Patches on the anemoi mapper layers: read or change the attention for one forward pass.

All of them are context managers that put the layer back as it was when
they exit, also after an error. The weights of the model never change.

The mapper (``GraphTransformerMapperBlock``) can call its
``GraphTransformerConv`` several times in one forward pass, each time with
a part of the edges (``ANEMOI_INFERENCE_NUM_CHUNKS``, and PyG's own
batching). So the patches collect over all calls, and a patch that gives
fixed weights finds the rows of each call by the (source, destination)
pair of its edges.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch
from torch_geometric.utils import softmax as pyg_softmax


@contextlib.contextmanager
def capture_full_conv_attention(conv):
    """Record the post-softmax weight of every edge, with its (source, destination).

    Patches ``conv.forward`` to compute the weights with the formula of
    ``GraphTransformerConv.message`` from the arguments of the call:
    ``softmax_dst(q_i . (k_j + e_ij) / sqrt(d))``. The real
    ``propagate`` call is not touched, so the output of the model does not
    change. After the pass, ``conv._captured_full_alpha`` and
    ``conv._captured_full_edge_index`` hold one entry per call.
    """
    orig_forward = conv.forward

    def _patched_forward(query, key, value, edge_attr, edge_index, size=None):
        key_e = key[edge_index[0]] + edge_attr if edge_attr is not None else key[edge_index[0]]
        query_i = query[edge_index[1]]
        alpha = (query_i * key_e).sum(dim=-1) / conv.out_channels ** 0.5
        n_dst = int(edge_index[1].max().item()) + 1 if size is None else size[1]
        alpha_sm = pyg_softmax(alpha, edge_index[1], num_nodes=n_dst)
        conv._captured_full_alpha.append(alpha_sm.detach())
        conv._captured_full_edge_index.append(edge_index.detach())
        return orig_forward(query, key, value, edge_attr, edge_index, size)

    conv._captured_full_alpha = []
    conv._captured_full_edge_index = []
    conv.forward = torch._dynamo.disable(_patched_forward)
    try:
        yield
    finally:
        conv.forward = orig_forward


def collected_attention(conv) -> tuple[np.ndarray, np.ndarray]:
    """``(edge_index [2, edges], alpha [edges, heads])`` from :func:`capture_full_conv_attention`."""
    edge_index = torch.cat(conv._captured_full_edge_index, dim=1).cpu().numpy()
    alpha = torch.cat(conv._captured_full_alpha, dim=0).float().cpu().numpy()
    return edge_index, alpha


def matched_random(delta: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A random change with, at each point (row), the same size as ``delta`` [..., d] (its direction random)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = torch.randn(delta.shape, generator=g, dtype=torch.float32).to(device=delta.device, dtype=delta.dtype)
    scaled = r.float() * (delta.float().norm(dim=-1, keepdim=True) / r.float().norm(dim=-1, keepdim=True).clamp_min(1e-12))
    return scaled.to(delta.dtype)                                      # also under autocast


@contextlib.contextmanager
def mapper_change(mapper, edge_index_ref, alpha_fixed=None, remove_heads=(), head_means=None, record=None,
                  perturb_heads=(), mlp_mean=None, record_mlp=None):
    """Change the attention of one mapper for one forward pass.

    Args:
        mapper: ``model.encoder`` (or ``model.decoder``).
        edge_index_ref: [2, edges], the edge order of ``alpha_fixed``.
        alpha_fixed: [edges, heads] tensor; replaces the attention weights
            (None: the real weights). The message is the one of
            ``GraphTransformerConv.message`` with alpha given, not computed.
        remove_heads: the message of these heads is replaced by
            ``head_means`` ([heads, d], the mean message over the nodes):
            the head sends no information about the node.
        record: dict; receives ``x_r`` (the ``lin_self`` output) and
            ``proj_in`` (list of the inputs of the projection).
        perturb_heads: the control of remove_heads: the message of these heads
            gets a random change of the same size at each node as replacing it by
            ``head_means`` would make (:func:`matched_random`).
        mlp_mean: [d] the mean over the nodes of the node MLP output of the normal pass; the MLP of
            every node gives this mean (the MLP sends no information about the node, as ``head_means``
            for the heads).
        record_mlp: dict; receives ``mlp_mean`` [d], the mean over the nodes of the node MLP output
            of this pass (summed over the chunks of nodes).
    """
    blk, conv = mapper.proc, mapper.proc.conv
    d = blk.out_channels_conv
    orig_forward, orig_message = conv.forward, conv.message
    state, hooks = {}, []
    if alpha_fixed is not None:
        ref = torch.as_tensor(np.asarray(edge_index_ref), device=alpha_fixed.device, dtype=torch.long)
        n_key = int(ref[1].max()) + 1
        keys, order = torch.sort(ref[0] * n_key + ref[1])
        assert bool((keys[1:] != keys[:-1]).all()), "two edges with the same source and destination"

    def _forward(query, key, value, edge_attr, edge_index, size=None):
        if alpha_fixed is not None:
            k = edge_index[0].to(keys.device) * n_key + edge_index[1].to(keys.device)
            pos = torch.searchsorted(keys, k).clamp(max=keys.numel() - 1)
            assert bool((keys[pos] == k).all()), "an edge of this call is not in the reference edge list"
            state["alpha"] = alpha_fixed[order[pos]]
        out = orig_forward(query, key, value, edge_attr, edge_index, size)
        if remove_heads:
            out = out.clone()
            out[:, list(remove_heads), :] = 0
        return out

    def _message(heads, query_i, key_j, value_j, edge_attr, index, ptr, size_i):
        a = state["alpha"]
        assert a.shape[0] == value_j.shape[0], "the fixed weights do not match the edges of this call"
        v = value_j + edge_attr if edge_attr is not None else value_j
        return v * a.to(device=v.device, dtype=v.dtype).view(-1, heads, 1)

    def _proj_pre(module, args):
        x = args[0]
        if record is not None:
            record.setdefault("proj_in", []).append(x.detach())
        if remove_heads:
            x = x.clone()
            for h in remove_heads:
                x[:, h * d:(h + 1) * d] += head_means[h].to(device=x.device, dtype=x.dtype)
            return (x,)

    conv.forward = torch._dynamo.disable(_forward)
    if alpha_fixed is not None:
        conv.message = torch._dynamo.disable(_message)
    hooks.append(blk.projection.register_forward_pre_hook(_proj_pre))
    if perturb_heads:
        # after the chunks of edges are summed (the conv runs once per chunk of
        # ANEMOI_INFERENCE_NUM_CHUNKS, each call giving a partial sum): a change of each
        # call's output would add one random change per chunk, far larger than the removal's
        orig_shard = blk.shard_output_seq

        def _perturbed_shard(out, *a, **kw):
            out = out.clone()
            for h in perturb_heads:
                delta = head_means[h].to(device=out.device, dtype=out.dtype) - out[:, h, :]
                out[:, h, :] = out[:, h, :] + matched_random(delta, seed=h)
            return orig_shard(out, *a, **kw)
        blk.shard_output_seq = _perturbed_shard
    if mlp_mean is not None:
        blk.run_node_dst_mlp = lambda x, **kw: mlp_mean.to(device=x.device, dtype=x.dtype).expand_as(x)
    elif record_mlp is not None:
        orig_mlp, acc = blk.run_node_dst_mlp, {"sum": 0.0, "n": 0}

        def _mlp_rec(x, **kw):
            u = orig_mlp(x, **kw)
            acc["sum"] = acc["sum"] + u.detach().double().reshape(-1, u.shape[-1]).sum(0)
            acc["n"] += u.reshape(-1, u.shape[-1]).shape[0]
            return u
        blk.run_node_dst_mlp = _mlp_rec
    if record is not None:
        hooks.append(blk.lin_self.register_forward_hook(lambda m, i, o: record.__setitem__("x_r", o.detach())))
    # v2 (newer anemoi-models): the mapper may run in chunks of destinations with the edges renumbered ("edges"
    # sharding); fixed weights need the full edge list, so use the one-call path ("heads") during the change
    old_shard = getattr(mapper, "shard_strategy", None)
    if alpha_fixed is not None and old_shard == "edges":
        mapper.shard_strategy = "heads"
    try:
        yield
        if mlp_mean is None and record_mlp is not None:
            record_mlp["mlp_mean"] = (acc["sum"] / max(acc["n"], 1)).float()
    finally:
        if old_shard is not None:
            mapper.shard_strategy = old_shard
        conv.forward, conv.message = orig_forward, orig_message
        blk.__dict__.pop("run_node_dst_mlp", None)
        blk.__dict__.pop("shard_output_seq", None)
        for hk in hooks:
            hk.remove()


@contextlib.contextmanager
def encoder_edge_change(encoder, kind):
    """Replace the edge attributes of the encoder by their mean over the edges.

    kind: None (no change), ``"geometry"`` (length and direction),
    ``"all"`` (also the learned numbers of each edge) or ``"learned"``
    (only the learned numbers).
    """
    hook, saved = None, None
    try:
        if kind == "geometry":
            saved = encoder.edge_attr
            encoder.edge_attr = saved.mean(dim=0, keepdim=True).expand_as(saved).contiguous()
        elif kind == "all":
            hook = encoder.trainable.register_forward_hook(
                lambda mod, inp, out: out.mean(dim=0, keepdim=True).expand_as(out).contiguous())
        elif kind == "learned":
            n_fixed = encoder.edge_attr.shape[1]          # the output is [fixed attributes | learned numbers]

            def _learned_to_mean(mod, inp, out):
                out = out.clone()
                out[:, n_fixed:] = out[:, n_fixed:].mean(dim=0, keepdim=True)
                return out
            hook = encoder.trainable.register_forward_hook(_learned_to_mean)
        yield
    finally:
        if saved is not None:
            encoder.edge_attr = saved
        if hook is not None:
            hook.remove()


# ── decoder ────────────────────────────────────────────────────────────────
class DecoderSplitCapture:
    """Records, during one decoder forward pass, what is needed to split the
    decoder state of each N320 node into its parts.

    Inside the decoder block (GraphTransformerMapperBlock), before the MLP:
        h = P (attention_out + x_r) + x_skip
          = P attention_out          (from the processor)
          + (P x_r + b)              (local input, self term)
          + x_skip                   (local input, skip)
    with P the projection weight, b its bias, x_r = lin_self(norm(x_dst))
    and x_skip = x_dst, the embedded N320 data input. Hooks record x_skip,
    x_r and the input of the projection; nothing in the forward pass
    changes. Use as a context manager around the decoder call.
    """

    def __init__(self, decoder):
        self.decoder = decoder
        self.block = decoder.proc
        self.skip = None
        self.x_r = []
        self.proj_in = []
        self.output = None
        self._hooks = []

    def __enter__(self):
        blk = self.block

        def _pre_block(module, args, kwargs):
            x = args[0] if args else kwargs["x"]
            self.skip = x[1].detach()

        def _lin_self(module, inputs, output):
            self.x_r.append(output.detach())

        def _pre_proj(module, inputs):
            self.proj_in.append(inputs[0].detach())

        def _out(module, inputs, output):
            self.output = output.detach()

        self._hooks = [
            blk.register_forward_pre_hook(_pre_block, with_kwargs=True),
            blk.lin_self.register_forward_hook(_lin_self),
            blk.projection.register_forward_pre_hook(_pre_proj),
            self.decoder.register_forward_hook(_out),
        ]
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        return False

    def parts(self, rows):
        """The three parts for the given rows (a slice): processor, local
        self term, local skip. Each (n_rows, d), on the device of the projection."""
        blk = self.block
        if len(self.x_r) > 1:                     # the block may call its layers in chunks
            self.x_r = [torch.cat(self.x_r, dim=0)]
        if len(self.proj_in) > 1:
            self.proj_in = [torch.cat(self.proj_in, dim=0)]
        W = blk.projection.weight.detach()
        b = blk.projection.bias.detach() if blk.projection.bias is not None else 0.0
        x_r = self.x_r[0][rows].to(device=W.device, dtype=W.dtype)
        proj_in = self.proj_in[0][rows].to(device=W.device, dtype=W.dtype)
        t_proc = (proj_in - x_r) @ W.T
        t_self = x_r @ W.T + b
        t_skip = self.skip[rows].to(device=W.device, dtype=W.dtype)
        return t_proc, t_self, t_skip

    @torch.no_grad()
    def decoder_output(self, h):
        """The rest of the decoder (MLP with its residual, then the data
        extractor) applied to a state h before the MLP."""
        W = self.block.projection.weight
        h = h.to(device=W.device, dtype=W.dtype)
        nodes = self.block.run_node_dst_mlp(h) + h
        return self.decoder.node_data_extractor(nodes)


# ── AIFS-ENS ────────────────────────────────────────────────────────────────
def fix_noise(net, seed: int = 0) -> None:
    """AIFS-ENS draws random noise at every step. Here: step n of every forecast uses the seed ``seed + n``, so two
    forecasts differ only by the change that is tested. A model without noise: nothing is done."""
    ni = getattr(net, "noise_injector", None)
    if ni is None or getattr(ni, "_fixed_seed", None) == seed:
        return
    ni._fixed_seed = seed
    state, assemble = {"n": 0}, net._assemble_input

    def _assemble_input(x, fcstep, bse):
        if fcstep == 0:                                   # the first step of a forecast
            state["n"] = 0
        return assemble(x, fcstep, bse)

    def make_noise(noise_ref):
        g = torch.Generator(device="cpu").manual_seed(seed + state["n"])
        state["n"] += 1
        z = torch.randn((*noise_ref.shape[:-1], ni.noise_channels), generator=g, dtype=torch.float32)
        return z.to(device=noise_ref.device, dtype=noise_ref.dtype) * ni.noise_std
    net._assemble_input, ni.make_noise = _assemble_input, make_noise


# ── the processor blocks (the capture check replays them one by one) ──────────
def processor_blocks(net) -> list:
    """The TransformerProcessorBlocks of ``net.processor``, in execution order."""
    proc = net.processor
    return [proc.proc[c].blocks[b] for c in range(proc.num_chunks) for b in range(proc.chunk_size)]










