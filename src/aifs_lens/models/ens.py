"""AIFS-ENS v1 (aifs-ens-crps-1.0, anemoi-models 0.6): the adapter for AIFS_LENS_MODEL=ens.

The steps and their methods are the same as for AIFS 1.1; only the loading of the model is different. It needs its own Python environment
(anemoi-models 0.6). What is different in this model, and what this module does about it:
  - Input: 101 variables (no swvl1, swvl2), its own normalisation. The stored analyses (103 variables, normalised by
    AIFS 1.1) are changed to physical units and normalised for this model (LoadedModel.state_convert).
  - The encoder input of an N320 point is [T - 6 h | T | T smoothed, the 88 prognostic variables | position (4) | step
    number (1)]. Here the columns (and the columns of the 2 embedding matrices) are put in the order [T - 6 h | T |
    position | T smoothed | step number], so the first columns are as in AIFS 1.1. The result of the model is the same.
  - The forecast = the decoder output + T smoothed (the model keeps the small scales out of its skip).
  - No learned numbers for the nodes and the edges: the cases that change them are left out.
  - 8 heads of 128 numbers in each mapper, not 16 of 64.
  - The processor reads random noise at each step. The noise has a fixed seed (hooks.fix_noise): one member, the same
    noise in every run of a date. The processor runs in float32 with bfloat16 autocast, as the real forecast.
The rebuilt +6 h forecast is compared with the real model (check_forecast); the run stops if they differ.
"""

from __future__ import annotations

import os

os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")       # read by anemoi-models when it is imported

import einops
import numpy as np
import torch
from torch import nn

from aifs_lens.models import LoadedModel, device as _device
from aifs_lens.models.loader import var_order_of
from aifs_lens.steps import hooks

ENS_CKPT = os.path.join("hf-cache", "aifs-ens", "aifs-ens-crps-1.0.ckpt")        # in the data directory
CHECK_MAX = 0.05             # largest accepted |rebuilt - real forecast| / |real 6-h change| (bfloat16 against float32)


def _autocast(x):
    return torch.autocast(x.device.type, dtype=torch.bfloat16)


class EnsProcessor(nn.Module):
    """The processor with its noise, called as the one of AIFS 1.1. ``half()`` does nothing: bfloat16 autocast."""

    def __init__(self, real):
        super().__init__()
        self.inner, self.noise_injector = real.processor, real.noise_injector
        self.__dict__["attrs"] = lambda: real.node_attributes(real._graph_name_hidden, batch_size=1)
        self.__dict__["cond"] = None

    def __getattr__(self, k):
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(self.__dict__["_modules"]["inner"], k)

    def half(self):
        return self

    def _cond(self, x):
        from anemoi.models.distributed.shapes import get_shape_shards
        if self.cond is None:                              # the noise of the first step of a forecast
            ref = self.attrs().to(x.device)
            _, c = self.noise_injector(x=x, noise_ref=ref, shard_shapes=get_shape_shards(ref, 0, None))
            assert c is not None, "this module is for a processor that reads the noise in its LayerNorms"
            self.__dict__["cond"] = c.detach()
        return self.cond.to(x.device)

    def forward(self, x, batch_size=1, shard_shapes=None, model_comm_group=None):
        x = x.float()
        with _autocast(x):
            return self.inner(x, batch_size=1, shard_shapes=shard_shapes, model_comm_group=None, cond=self._cond(x)).float()

    def replay(self, x):
        """The blocks one after the other."""
        x = x.float()
        with _autocast(x):
            for b in hooks.processor_blocks(self._as_net()):
                x = b(x, [list(x.shape)], 1, model_comm_group=None, cond=self._cond(x))
        return x.float()

    def _as_net(self):
        import types
        return types.SimpleNamespace(processor=self.inner)


class EnsNet(nn.Module):
    """The real model with the call API that the steps use (AnemoiModelEncProcDec of anemoi-models 0.5)."""

    def __init__(self, real, names):
        super().__init__()
        V, P = len(names), len(real._internal_input_idx)
        self.real = real
        hooks.fix_noise(real)
        self.encoder, self.decoder, self.processor = real.encoder, real.decoder, EnsProcessor(real)
        for k in ("_graph_data", "_graph_name_data", "_graph_name_hidden", "_internal_output_idx", "_internal_input_idx",
                  "data_indices", "num_input_channels"):
            self.__dict__[k] = getattr(real, k)
        assert real.num_input_channels == V, "the number of input variables"
        in_names = real.data_indices.internal_model.input.name_to_index
        assert [v for v, _ in sorted(in_names.items(), key=lambda kv: kv[1])] == list(names), "the order of the input variables"
        self.extra_vars = tuple(names[int(i)] for i in real._internal_input_idx) + (None,)
        # new column j = column perm[j] of the real encoder input
        self.perm = torch.as_tensor([*range(2 * V), *range(2 * V + P, 2 * V + P + 4), *range(2 * V, 2 * V + P), 2 * V + P + 4])
        for m in (real.encoder, real.decoder):
            m.edge_index_base = m.edge_index_base.long()
        for lin in (real.encoder.emb_nodes_src, real.decoder.emb_nodes_dst):
            assert lin.weight.shape[1] == len(self.perm), "the columns of the encoder input are not as expected"
            lin.weight.data = lin.weight.data[:, self.perm.to(lin.weight.device)].contiguous()
        assemble = real._assemble_input                    # with the noise step counter of fix_noise

        def _assemble_input(x, fcstep, bse):
            xd, skip = assemble(x, fcstep, bse)
            return xd[:, self.perm.to(xd.device)], skip
        real._assemble_input = _assemble_input

    def node_attributes(self, name, batch_size=1):
        return self.real.node_attributes(name, batch_size=batch_size)

    def encoder_input(self, x):
        """x [1, 2, 1, grid, vars], normalised -> [grid, columns], in the new column order, first step of a forecast."""
        return self.real._assemble_input(x, 0, 1)[0]

    def skip(self, x_last):
        """x_last [1, 1, grid, vars] -> the smoothed prognostic fields [1, grid, 88] that the model adds to its output."""
        r = self.real
        s = einops.rearrange(x_last[..., r._internal_input_idx], "b e grid vars -> (b e) grid vars")
        for name in ("A_down", "A_up"):
            A = getattr(r, name)
            if A is not None:
                s = r._truncate_fields(s, A.to(s.device))
        return s

    def _assemble_output(self, x_out, x_last, batch_size=1, ensemble_size=1, dtype=torch.float32):
        return self.real._assemble_output(x_out, self.skip(x_last.to(x_out.device)), 1, 1, dtype)

    @torch.no_grad()
    def real_forecast(self, x):
        """The whole real model, first step of a forecast, as anemoi-inference runs it (normalised output)."""
        with _autocast(x):
            return self.real(x, fcstep=0, model_comm_group=None)[0, 0].float()


def converter(names_from, scale_from, names_to, scale_to):
    """A function: states [..., names_from] normalised with scale_from -> [..., names_to] normalised with scale_to
    (scale: {variable: (mul, add)}, normalised = physical * mul + add)."""
    missing = [v for v in names_to if v not in names_from]
    assert not missing, f"variables not in the stored analyses: {missing}"
    col = [names_from.index(v) for v in names_to]
    m0, a0 = (np.array([scale_from[v][k] for v in names_to]) for k in (0, 1))
    m1, a1 = (np.array([scale_to[v][k] for v in names_to]) for k in (0, 1))

    def convert(x):
        t = [torch.as_tensor(a, dtype=torch.float64, device=x.device) for a in (m0, a0, m1, a1)]
        return (((x[..., col].double() - t[1]) / t[0]) * t[2] + t[3]).float()
    return convert


def _scale_and_names(ckpt):
    from aifs_lens.models.loader import input_scale
    from aifs_lens.models.loader import _StubPickle
    obj = torch.load(ckpt, map_location="cpu", pickle_module=_StubPickle, weights_only=False)
    return input_scale(obj), var_order_of(obj), obj


# ── the adapter ─────────────────────────────────────────────────────────────
def load(run) -> LoadedModel:
    """Load AIFS-ENS v1 (anemoi-models 0.6) in float32, one member with a fixed noise seed."""
    from aifs_lens.models import single

    ckpt = str(run.options.get("ckpt") or os.path.join(run.cache_dir, ENS_CKPT))
    device = _device()
    scale11, names11, _ = _scale_and_names(single.checkpoint(run, local_only=True))   # the normalisation of the stored analyses
    scale, names, obj = _scale_and_names(ckpt)
    del _
    real = obj.model.eval().float().to(device)
    net = EnsNet(real, names).eval()
    for nm, m in (("encoder", net.encoder), ("decoder", net.decoder)):
        assert not m.proc.qk_norm, f"the {nm} normalises its queries and keys: the steps do not"
        print(f"{nm}: {m.proc.num_heads} heads of {m.proc.out_channels_conv} numbers")
    print(f"✓ AIFS-ENS v1 {ckpt} on {device}: {len(names)} input variables, {len(net.extra_vars)} more input columns; "
          f"not in this model: {sorted(set(names11) - set(names))}")
    return LoadedModel(net, ckpt, device, state_convert=converter(names11, scale11, names, scale))


def check_forecast(out, model, inputs, processor_decoder, decoder) -> None:
    """The rebuilt +6 h forecast against the real model; the run stops if they differ."""
    net, x = model.net, inputs.x_snapshot.to(model.device)
    y = decoder.run(processor_decoder.x_latent_proc, processor_decoder.x_data_cpu)["y"]
    f = net._assemble_output(y.to(model.device), x[:, -1])[0, 0].float()
    ref = net.real_forecast(x)
    idx, names = net._internal_output_idx, net.data_indices.model.output.name_to_index
    change = ref[:, idx] - net.skip(x[:, -1])[0]
    rel = ((f - ref)[:, idx].pow(2).mean(0) / change.pow(2).mean(0).clamp_min(1e-12)).sqrt().cpu().numpy()
    col = {int(i): v for v, i in names.items()}
    worst = [f"{col[int(idx[j])]} {rel[j]:.3f}" for j in np.argsort(-rel)[:5]]
    print(f"check against the real model (+6 h): |rebuilt - real forecast| / |real predicted change|, median over the "
          f"prognostic variables {np.median(rel):.4f}; largest: {', '.join(worst)}")
    out.check("capture.ens_forecast", rebuilt_vs_real_median=float(np.median(rel)), rebuilt_vs_real_max=float(rel.max()))
    assert np.median(rel) < CHECK_MAX, "the rebuilt AIFS-ENS forecast is not the real one"
