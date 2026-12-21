"""A small AIFS-like model on real anemoi-models layers, for the diagnostics tests (CPU, no download).

The encoder (``GraphTransformerForwardMapper``), the processor (16 layers,
16 heads, window attention with PyTorch SDPA) and the decoder
(``GraphTransformerBackwardMapper``) are the real anemoi-models layers, on a
random graph of 1,500 N320-like and 120 O96-like points, with 18 input
variables. Everything is seeded, so a run gives the same numbers each time.
``write_inputs`` writes the snapshot of DATE, the analysis 6 h later and a
checkpoint file with only the ``data_indices`` and an identity input normaliser.
"""

import shutil
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

N_DATA, N_HIDDEN, N_HEADS, HIDDEN_DIM, K_ENC = 1500, 120, 16, 32, 12   # 16 heads in every block, as AIFS
N_LAYERS, PROC_HEADS, WINDOW = 16, 16, 10
VARS = ["10u", "2t", "msl", "tcw", "lsm", "z", "sdor", "slor", "cos_latitude", "sin_latitude",
        "insolation", "t_500", "t_850", "z_500", "z_850", "q_700", "u_500", "w_500"]
FORCINGS = {"lsm", "z", "sdor", "slor", "cos_latitude", "sin_latitude", "insolation"}
OUTPUTS = [v for v in VARS if v not in FORCINGS] + ["tp"]          # "tp": a diagnostic output, not an input
DATE = "2026-10-07T00"


def _sphere(rng, n):
    z = rng.uniform(-1, 1, n)
    return np.stack([np.arcsin(z), rng.uniform(-np.pi, np.pi, n)], axis=1).astype(np.float32)


def _xyz(ll):
    la, lo = ll[:, 0].astype(np.float64), ll[:, 1].astype(np.float64)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)


class FakeAIFS(nn.Module):
    """What the capture and encoder sections use of AnemoiModelEncProcDec."""

    def __init__(self):
        super().__init__()
        from anemoi.models.layers.mapper import GraphTransformerBackwardMapper, GraphTransformerForwardMapper
        from anemoi.models.layers.processor import TransformerProcessor
        from anemoi.models.layers.utils import load_layer_kernels
        from anemoi.utils.config import DotDict
        from hydra.utils import instantiate
        from torch_geometric.data import HeteroData

        rng = np.random.default_rng(1)
        torch.manual_seed(1)
        data_ll, hidden_ll = _sphere(rng, N_DATA), _sphere(rng, N_HIDDEN)
        d = np.linalg.norm(_xyz(hidden_ll)[:, None] - _xyz(data_ll)[None], axis=2)      # [hidden, data]
        enc_src = np.argsort(d, axis=1)[:, :K_ENC]
        enc = np.stack([enc_src.ravel(), np.repeat(np.arange(N_HIDDEN), K_ENC)])
        dec_src = np.argsort(d, axis=0)[:3]
        dec = np.stack([dec_src.T.ravel(), np.repeat(np.arange(N_DATA), 3)])
        g = HeteroData()
        g["data"].x = torch.as_tensor(data_ll)
        g["hidden"].x = torch.as_tensor(hidden_ll)
        g["data", "to", "hidden"].edge_index = torch.as_tensor(enc, dtype=torch.long)
        g["data", "to", "hidden"].edge_length = torch.rand(enc.shape[1], 1)
        g["data", "to", "hidden"].edge_dirs = torch.randn(enc.shape[1], 2)
        g["hidden", "to", "data"].edge_index = torch.as_tensor(dec, dtype=torch.long)
        g["hidden", "to", "data"].edge_length = torch.rand(dec.shape[1], 1)
        g["hidden", "to", "data"].edge_dirs = torch.randn(dec.shape[1], 2)
        self._graph_data = g
        self._graph_name_data, self._graph_name_hidden = "data", "hidden"
        self.num_input_channels = len(VARS)

        n_in = 2 * len(VARS) + 12
        kernels = DotDict({k: instantiate(v) for k, v in load_layer_kernels({}).items()})
        self.encoder = GraphTransformerForwardMapper(
            in_channels_src=n_in, in_channels_dst=12, hidden_dim=HIDDEN_DIM, trainable_size=8, num_heads=N_HEADS,
            sub_graph=g["data", "to", "hidden"], sub_graph_edge_attributes=["edge_length", "edge_dirs"],
            src_grid_size=N_DATA, dst_grid_size=N_HIDDEN, layer_kernels=kernels)
        self.processor = TransformerProcessor(
            num_layers=N_LAYERS, layer_kernels=kernels, window_size=WINDOW, num_channels=HIDDEN_DIM, num_chunks=2,
            num_heads=PROC_HEADS, attention_implementation="scaled_dot_product_attention")
        self.decoder = GraphTransformerBackwardMapper(
            in_channels_src=HIDDEN_DIM, in_channels_dst=n_in, hidden_dim=HIDDEN_DIM, out_channels_dst=len(OUTPUTS),
            trainable_size=8, num_heads=N_HEADS, sub_graph=g["hidden", "to", "data"],
            sub_graph_edge_attributes=["edge_length", "edge_dirs"], src_grid_size=N_HIDDEN, dst_grid_size=N_DATA,
            layer_kernels=kernels)
        out_index = {v: i for i, v in enumerate(OUTPUTS)}
        self.data_indices = types.SimpleNamespace(model=types.SimpleNamespace(
            output=types.SimpleNamespace(name_to_index=out_index)))
        self._internal_output_idx = torch.tensor([out_index[v] for v in OUTPUTS if v in VARS])
        self._prog_in = torch.tensor([VARS.index(v) for v in OUTPUTS if v in VARS])
        self._attrs = {name: torch.cat([torch.sin(g[name].x), torch.cos(g[name].x), torch.randn(len(g[name].x), 8)], dim=1)
                       for name in ("data", "hidden")}

    def node_attributes(self, name, batch_size):
        return self._attrs[name]

    def _assemble_output(self, y, x_last, batch_size, ensemble_size, dtype):
        """As AnemoiModelEncProcDec: the prognostic outputs are added to the last input state."""
        out = y.to(dtype).view(batch_size, ensemble_size, -1, y.shape[-1]).clone()
        out[..., self._internal_output_idx] += x_last.to(dtype)[..., self._prog_in]
        return out


class InputNormalizer(nn.Module):
    """The input normaliser of the checkpoint (normalised = raw * mul + add): here the identity."""

    def __init__(self, n_vars):
        super().__init__()
        self.register_buffer("_norm_mul", torch.ones(n_vars))
        self.register_buffer("_norm_add", torch.zeros(n_vars))


def write_inputs(tmp):
    """Write the snapshot, the analysis 6 h later and the checkpoint stub; return (cache dir, ckpt path)."""
    from aifs_lens.data import save_snapshot

    cache = tmp / "cache"
    cache.mkdir()
    rng = np.random.default_rng(2)
    snap = torch.as_tensor(rng.normal(size=(1, 2, 1, N_DATA, len(VARS))), dtype=torch.float32)
    save_snapshot(snap, str(cache / "aifs_snap_2026100700.pt"), timestamp="2026-10-07T00:00")
    # The analysis 6 h later, for the grid imprint and the forecast error: the
    # file the reference numbers were made with (tests/data).
    shutil.copy(Path(__file__).parent / "data" / "fake_analysis_2026100706.pt", cache / "aifs_snap_verif_2026100706.pt")
    di = types.SimpleNamespace(
        name_to_index={v: i for i, v in enumerate(VARS)},
        data=types.SimpleNamespace(input=types.SimpleNamespace(full=torch.arange(len(VARS)))))
    ckpt = tmp / "fake-aifs-1.1.ckpt"        # the name tells versions.check which AIFS version it stands for
    torch.save(types.SimpleNamespace(data_indices=di, pre_processors=nn.ModuleDict({"normalizer": InputNormalizer(len(VARS))})),
               ckpt)
    return cache, ckpt


class FakeRunner:
    """Stands in for anemoi-inference's SimpleRunner on the fake model, so the rollout steps also run in the tests.

    ``run(input_states=..., lead_time="Nh")`` steps the fake model 6 h at a time, as AnemoiModelEncProcDec does:
    encoder -> processor (+ skip) -> decoder -> prognostic outputs added to the last state. The forcings stay as in
    the last input state. The fields are in the normalised units (the normaliser of the checkpoint is the identity).
    """

    def __init__(self, net, ckpt, device="cpu"):
        import einops
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.float()          # SimpleRunner loads its own float32 model; the steps before may have cast parts to float16
        self.model = types.SimpleNamespace(model=net, data_indices=obj.data_indices, pre_processors=obj.pre_processors)
        self._rearrange = einops.rearrange

    @torch.no_grad()
    def _step(self, x):
        """x [1, 2, 1, N_DATA, V] -> the forecast 6 h after the last state [N_DATA, len(OUTPUTS)]."""
        from anemoi.models.distributed.shapes import get_shape_shards
        net = self.model.model
        x_data = torch.cat((self._rearrange(x, "b t e g v -> (b e g) (t v)"), net.node_attributes("data", 1)), dim=-1)
        x_hid = net.node_attributes("hidden", 1)
        sh = (get_shape_shards(x_data, 0), get_shape_shards(x_hid, 0))
        x_data, lat = net.encoder((x_data, x_hid), batch_size=1, shard_shapes=sh, model_comm_group=None)
        lat = net.processor(lat, batch_size=1, shard_shapes=[list(lat.shape)], model_comm_group=None) + lat
        y = net.decoder((lat, x_data), batch_size=1, shard_shapes=(get_shape_shards(lat, 0), sh[0]), model_comm_group=None)
        return net._assemble_output(y, x[:, -1], batch_size=1, ensemble_size=1, dtype=torch.float32)[0, 0]

    def run(self, *, input_states, lead_time):
        import datetime as _dt
        hours = int(str(lead_time).rstrip("h"))
        fields = {v: np.asarray(input_states["fields"][v], dtype=np.float32) for v in VARS}     # [2, N_DATA] each
        date = input_states["date"]
        for _ in range(hours // 6):
            x = torch.as_tensor(np.stack([fields[v] for v in VARS], axis=-1))[None, :, None]   # [1, 2, 1, N, V]
            f = self._step(x).numpy()
            date = date + _dt.timedelta(hours=6)
            new = {v: f[:, i] for i, v in enumerate(OUTPUTS)}
            fields = {v: np.stack([fields[v][-1], new.get(v, fields[v][-1])]) for v in VARS}
            yield dict(date=date, fields={**{v: fields[v][-1] for v in VARS}, "tp": new["tp"]})


def patch_rollouts(mp, net, ckpt):
    """Monkeypatch the rollout steps to use FakeRunner (no anemoi-inference, no real checkpoint)."""
    from aifs_lens.steps import forecast, rollout

    class _Runner(FakeRunner):
        def __init__(self, path, device="cpu"):
            super().__init__(net, path, device)

    for mod in (rollout, forecast):          # forecast.py imports _with_runner by name
        mp.setattr(mod, "_with_runner", lambda fn, model: fn(_Runner))
