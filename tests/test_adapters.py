"""Adapter tests on small fake models — fast, CPU only, no checkpoint.

Each fake has the same interface as one AIFS generation (the attributes and
call signatures that ``aifs_jlens`` uses), with tiny linear layers in place
of the real graph networks. The tests check that ``AIFSLensModel`` gives the
same numbers as a direct, independent computation on the same fake.

The real checkpoints are covered by ``test_real_checkpoint.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import einops
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from aifs_jlens import AIFSLensModel, select_adapter
from aifs_jlens.adapters import LegacyAdapter, NodeAttributesAdapter

N_DATA, N_HIDDEN, D_MODEL = 30, 12, 8
N_TIME, N_VARS, N_OUT, N_TRAINABLE = 2, 5, 4, 3
N_LAYERS, WINDOW = 3, 1
PROGNOSTIC = [0, 1, 2]  # output variables that get the input skip


@pytest.fixture(autouse=True)
def _no_compile(monkeypatch):
    """ProcessorLayerProxy wraps blocks in torch.compile; skip it here."""
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)


# ---------------------------------------------------------------------------
# Fake building blocks
# ---------------------------------------------------------------------------

class _Attention(nn.Module):
    def __init__(self, window_size):
        super().__init__()
        self.window_size = window_size
        self.attention_implementation = "scaled_dot_product_attention"


class _Block(nn.Module):
    """Residual block that mixes each node with its two list neighbours,
    so one layer has a reach of exactly one position (``WINDOW``)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(D_MODEL, D_MODEL)
        self.attention = _Attention(WINDOW)

    def forward(self, x, shapes, batch_size, model_comm_group=None):
        n = shapes[0][0]
        xb = x.view(batch_size, n, -1)
        left = F.pad(xb[:, :-1], (0, 0, 1, 0))
        right = F.pad(xb[:, 1:], (0, 0, 0, 1))
        out = xb + torch.tanh(self.lin(xb + 0.5 * left + 0.5 * right))
        return out.reshape(batch_size * n, -1)


class _Chunk(nn.Module):
    def __init__(self, n_blocks):
        super().__init__()
        self.blocks = nn.ModuleList([_Block() for _ in range(n_blocks)])


class _Processor(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_chunks, self.chunk_size, self.num_channels = N_LAYERS, 1, D_MODEL
        self.proc = nn.ModuleList([_Chunk(1) for _ in range(N_LAYERS)])


class _Encoder(nn.Module):
    def __init__(self, d_data, d_hidden):
        super().__init__()
        self.f_data = nn.Linear(d_data, D_MODEL)
        self.f_hidden = nn.Linear(d_hidden, D_MODEL)

    def forward(self, x, batch_size, shard_shapes, model_comm_group=None):
        x_data, x_hidden = x
        data_latent = self.f_data(x_data)
        return data_latent, self.f_hidden(x_hidden) + data_latent.mean(0, keepdim=True)


class _ClampLastVar(nn.Module):
    """Bounding: the last output variable cannot be negative."""

    def forward(self, x):
        return torch.cat([x[..., :-1], torch.relu(x[..., -1:])], dim=-1)


def _graph_data(generator):
    return {
        "data": SimpleNamespace(x=torch.rand(N_DATA, 2, generator=generator), num_nodes=N_DATA),
        "hidden": SimpleNamespace(x=torch.rand(N_HIDDEN, 2, generator=generator), num_nodes=N_HIDDEN),
    }


class _EncoderKeepsDataInput(_Encoder):
    """As in AIFS 1.0 and 1.1: the encoder returns the data input unchanged."""

    def forward(self, x, batch_size, shard_shapes, model_comm_group=None):
        _, hidden_latent = super().forward(x, batch_size, shard_shapes, model_comm_group)
        return x[0], hidden_latent


class _DecoderFromDataInput(nn.Module):
    """As in AIFS 1.0 and 1.1: the decoder embeds the data input itself."""

    def __init__(self, d_data):
        super().__init__()
        self.embed = nn.Linear(d_data, D_MODEL)
        self.f = nn.Linear(D_MODEL, N_OUT)

    def forward(self, x, batch_size, shard_shapes, model_comm_group=None):
        x_hidden, x_data = x
        return self.f(self.embed(x_data) + x_hidden.mean(0, keepdim=True))


class _FakeBase(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self._graph_name_data, self._graph_name_hidden = "data", "hidden"
        self._graph_data = _graph_data(generator)
        self._internal_output_idx = PROGNOSTIC
        self._internal_input_idx = PROGNOSTIC
        self.processor = _Processor()
        d_data = N_TIME * N_VARS + 4 + N_TRAINABLE
        self.encoder = _EncoderKeepsDataInput(d_data, 4 + N_TRAINABLE)
        self.decoder = _DecoderFromDataInput(d_data)
        self.boundings = nn.ModuleList([_ClampLastVar()])


# ---------------------------------------------------------------------------
# Fake AIFS 1.0: trainable_hidden / trainable_data
# ---------------------------------------------------------------------------

class _TrainableEmbedding(nn.Module):
    def __init__(self, n_nodes):
        super().__init__()
        self.trainable = nn.Parameter(torch.randn(n_nodes, N_TRAINABLE))

    def forward(self, x, batch_size):
        return torch.cat([x, self.trainable.to(x.dtype)], dim=-1)


class FakeLegacy(_FakeBase):
    def __init__(self, generator):
        super().__init__(generator)
        self.trainable_hidden = _TrainableEmbedding(N_HIDDEN)
        self.trainable_data = _TrainableEmbedding(N_DATA)


def _reference_legacy(model, x_snapshot):
    """Direct computation, written from the anemoi-models 0.3 forward()."""
    gd = model._graph_data
    sincos = lambda x: torch.cat([torch.sin(x), torch.cos(x)], dim=-1).to(x_snapshot.dtype)  # noqa: E731
    x_hidden = model.trainable_hidden(sincos(gd["hidden"].x), batch_size=1)
    x_data = torch.cat(
        (
            einops.rearrange(x_snapshot, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)"),
            model.trainable_data(sincos(gd["data"].x), batch_size=1),
        ),
        dim=-1,
    )
    data_latent, latent = model.encoder((x_data, x_hidden), batch_size=1, shard_shapes=None)
    x = latent
    for chunk in model.processor.proc:
        for block in chunk.blocks:
            x = block(x, [[N_HIDDEN, D_MODEL]], 1)
    x_out = model.decoder((x + latent, data_latent), batch_size=1, shard_shapes=None)
    x_out[..., PROGNOSTIC] += x_snapshot[0, -1, 0][..., PROGNOSTIC]
    for bounding in model.boundings:
        x_out = bounding(x_out)
    return latent, data_latent, x, x_out


# ---------------------------------------------------------------------------
# Fake AIFS 1.1: node_attributes + _assemble_input / _assemble_output
# ---------------------------------------------------------------------------

class _NodeAttributes(nn.Module):
    def __init__(self, graph_data):
        super().__init__()
        self.coords = {name: g.x for name, g in graph_data.items()}
        self.trainable = nn.ParameterDict(
            {name: nn.Parameter(torch.randn(g.num_nodes, N_TRAINABLE)) for name, g in graph_data.items()}
        )

    def forward(self, name, batch_size):
        x = self.coords[name].to(self.trainable[name].dtype)
        return torch.cat([torch.sin(x), torch.cos(x), self.trainable[name]], dim=-1)


class FakeNodeAttributes(_FakeBase):
    """The skip is NOT the plain last input step (it is scaled), like a model
    with a truncated skip connection. A correct adapter must take it from the
    model's own ``_assemble_input`` and not rebuild it."""

    SKIP_SCALE = 0.5

    def __init__(self, generator):
        super().__init__(generator)
        self.node_attributes = _NodeAttributes(self._graph_data)

    def _assemble_input(self, x, batch_size):
        x_data_latent = torch.cat(
            (
                einops.rearrange(x, "batch time ensemble grid vars -> (batch ensemble grid) (time vars)"),
                self.node_attributes(self._graph_name_data, batch_size=batch_size).to(x.dtype),
            ),
            dim=-1,
        )
        return x_data_latent, self.SKIP_SCALE * x[:, -1, ...]

    def _assemble_output(self, x_out, x_skip, batch_size, ensemble_size, dtype):
        x_out = (
            einops.rearrange(
                x_out, "(batch ensemble grid) vars -> batch ensemble grid vars",
                batch=batch_size, ensemble=ensemble_size,
            ).to(dtype=dtype).clone()
        )
        x_out[..., self._internal_output_idx] += x_skip[..., self._internal_input_idx]
        for bounding in self.boundings:
            x_out = bounding(x_out)
        return x_out


def _reference_node_attributes(model, x_snapshot):
    """Direct computation, written from the anemoi-models 0.5 forward()."""
    enc_dtype = next(model.encoder.parameters()).dtype
    proc_dtype = next(model.processor.parameters()).dtype
    x = x_snapshot.to(enc_dtype)
    x_data, x_skip = model._assemble_input(x, 1)
    x_hidden = model.node_attributes("hidden", batch_size=1)
    data_latent, latent = model.encoder((x_data, x_hidden), batch_size=1, shard_shapes=None)
    h = latent.to(proc_dtype)
    for chunk in model.processor.proc:
        for block in chunk.blocks:
            h = block(h, [[N_HIDDEN, D_MODEL]], 1)
    x_proc = (h + latent.to(proc_dtype)).to(enc_dtype)
    x_out = model.decoder((x_proc, data_latent), batch_size=1, shard_shapes=None)
    x_out = model._assemble_output(x_out, x_skip, 1, 1, x_out.dtype)[0, 0]
    return latent, data_latent, h, x_out


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CASES = {
    "legacy": (FakeLegacy, LegacyAdapter, _reference_legacy),
    "node_attributes": (FakeNodeAttributes, NodeAttributesAdapter, _reference_node_attributes),
}


@pytest.fixture
def snapshot_path(tmp_path):
    g = torch.Generator().manual_seed(1)
    path = tmp_path / "snapshot.pt"
    torch.save({"data": torch.randn(1, N_TIME, 1, N_DATA, N_VARS, generator=g)}, path)
    return str(path)


def _make(kind):
    torch.manual_seed(0)
    return CASES[kind][0](torch.Generator().manual_seed(0)).eval()


def _run_lens_model(lm, snapshot_path):
    """encode → all layers → unembed, through the public interface."""
    lm.encode(snapshot_path)
    x = lm._cached_encoder_latent.unsqueeze(0)
    for layer in lm.layers:
        x = layer(x)
    return x[0], lm.unembed(x[0])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", CASES)
def test_adapter_is_selected_from_the_model(kind):
    assert type(select_adapter(_make(kind))) is CASES[kind][1]


def test_unsupported_model_is_refused_with_a_clear_message():
    model = _make("legacy")
    del model.trainable_hidden
    with pytest.raises(TypeError, match="No aifs_jlens adapter supports"):
        select_adapter(model)


def test_one_encoder_per_dataset_is_refused():
    """A dict of encoders is a later API: it must not match the 1.1 adapter."""
    model = _make("node_attributes")
    model.encoder = nn.ModuleDict({"data": model.encoder})
    with pytest.raises(TypeError, match="ModuleDict"):
        select_adapter(model)


@pytest.mark.parametrize("kind", CASES)
def test_structure_is_read_from_the_model(kind):
    lm = AIFSLensModel(_make(kind))
    assert (lm.n_layers, lm.d_model, lm._n_hidden) == (N_LAYERS, D_MODEL, N_HIDDEN)
    assert lm.window_size == WINDOW
    assert lm.adapter.api == CASES[kind][1].api
    assert lm.tokenizer.latlons.shape == (N_HIDDEN, 2)


@pytest.mark.parametrize("kind", CASES)
def test_encode_forward_unembed_match_direct_computation(kind, snapshot_path):
    model = _make(kind)
    x_snapshot = torch.load(snapshot_path, weights_only=False)["data"]
    with torch.no_grad():
        ref_latent, ref_data_latent, ref_residual, ref_out = CASES[kind][2](model, x_snapshot)
        lm = AIFSLensModel(model)
        residual, out = _run_lens_model(lm, snapshot_path)

    torch.testing.assert_close(lm._cached_encoder_latent, ref_latent)
    torch.testing.assert_close(lm._cached_data_latent, ref_data_latent)
    # The decoder's second input is the data input, not a d_model-wide state.
    assert lm._cached_data_latent.shape == (N_DATA, N_TIME * N_VARS + 4 + N_TRAINABLE)
    torch.testing.assert_close(residual, ref_residual)
    assert out.shape == (N_DATA, N_OUT)
    torch.testing.assert_close(out, ref_out)
    assert (out[:, -1] >= 0).all(), "bounding was not applied"


def test_legacy_model_keeps_its_data_type(snapshot_path):
    """AIFS 1.0 path: the model is used as loaded, one data type everywhere."""
    model = _make("legacy").double()
    lm = AIFSLensModel(model)
    with torch.no_grad():
        residual, out = _run_lens_model(lm, snapshot_path)
    assert {p.dtype for p in model.parameters()} == {torch.float64}
    assert lm._model_dtype == lm._output_dtype == torch.float64
    assert residual.dtype == out.dtype == torch.float64


def test_node_attributes_model_runs_with_two_data_types(snapshot_path):
    """AIFS 1.1 path: mappers are put in float32, the processor keeps its
    own type (float64 here stands in for float16 on the GPU), and the values
    are cast between them."""
    model = _make("node_attributes").double()
    lm = AIFSLensModel(model)

    assert next(model.encoder.parameters()).dtype == torch.float32
    assert next(model.decoder.parameters()).dtype == torch.float32
    assert next(model.node_attributes.parameters()).dtype == torch.float32
    assert next(model.processor.parameters()).dtype == torch.float64
    assert lm._model_dtype == torch.float64 and lm._output_dtype == torch.float32

    x_snapshot = torch.load(snapshot_path, weights_only=False)["data"]
    with torch.no_grad():
        residual, out = _run_lens_model(lm, snapshot_path)
        _, _, ref_residual, ref_out = _reference_node_attributes(model, x_snapshot)

    assert lm._state.hidden_latent.dtype == torch.float32
    assert lm._cached_encoder_latent.dtype == residual.dtype == torch.float64
    assert out.dtype == torch.float32
    torch.testing.assert_close(residual, ref_residual)
    torch.testing.assert_close(out, ref_out)


@pytest.mark.parametrize("kind", CASES)
def test_local_fit_uses_the_model_window_and_matches_the_jacobian(kind, snapshot_path):
    """``fit(node=...)`` takes the window size from the model, and its
    sensitivity equals the norm of the true Jacobian blocks."""
    from aifs_jlens import fit

    node = 6
    lm = AIFSLensModel(_make(kind))
    result = fit(lm, snapshot_path, source_layers=0, node=node)

    # band = margin * window * (target - source) = 2 * WINDOW * (N_LAYERS - 1)
    band = 2 * WINDOW * (N_LAYERS - 1)
    assert (result["lo"], result["hi"]) == (node - band, node + band)

    def last_layer_at_node(x0):
        x = x0.unsqueeze(0)
        for layer in lm.layers:
            x = layer(x)
        return x[0, node]

    with lm.no_grad_checkpointing():
        jac = torch.autograd.functional.jacobian(last_layer_at_node, lm._cached_encoder_latent.clone())
    expected = jac.pow(2).sum(dim=(0, 2)).sqrt()  # one value per source node

    torch.testing.assert_close(
        torch.as_tensor(result["sensitivity"], dtype=expected.dtype),
        expected[result["lo"]:result["hi"]],
        rtol=1e-4, atol=1e-6,
    )
    # N_LAYERS layers with a reach of WINDOW each: nothing beyond N_LAYERS * WINDOW.
    distance = (torch.arange(N_HIDDEN) - node).abs()
    assert (expected[distance > N_LAYERS * WINDOW] == 0).all()
    assert (expected[distance <= N_LAYERS * WINDOW] > 0).all()
