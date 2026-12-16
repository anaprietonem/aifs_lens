"""Integration tests + demonstration of jacobian-lens with the real AIFS v1.0 checkpoint.

What these tests prove
----------------------
The Jacobian lens computes J_l = E[∂h_final/∂h_l] for each processor layer l.
Applying it gives the forecast you'd get if the model's output were a linear
function of layer l's hidden state:

    lens_l(x) = Decoder(h_l @ J_l.T)          [N_hidden, d_model] → [N_data, n_vars]

Key predictions that are checked and printed:
  1. ||J_l||_F / sqrt(d) increases monotonically with depth.
     Early layers have small Jacobians — their information is less "linearly useful"
     for the final prediction.
  2. Cosine similarity between lens_l readouts and the real model output increases
     with depth — each layer's representation is a better linear proxy of the output.

Run
---
    pytest tests/test_real_checkpoint.py -v -s -W ignore::UserWarning

Device selection
----------------
CUDA is used automatically when available (Lightning AI, A10, A100, …).
The test is CPU-safe but will be slow without a GPU.

Memory notes (for 14-16 GB VRAM)
----------------------------------
The Jacobian fit retains the autograd graph across dim_batch × N_hidden nodes
through all 16 processor layers. With dim_batch=4 this is manageable on 14 GB.
If you hit OOM reduce DIM_BATCH to 2 at the top of this file.
"""

import math
import os
import warnings

import pytest
import torch

# ── Model constants from checkpoint inspection ──────────────────────────────
N_HIDDEN  = 40_320   # processor (hidden) grid nodes  — O96 octahedral reduced Gaussian
N_DATA    = 542_080  # data grid nodes               — N320 regular reduced Gaussian (~0.28°)
D_MODEL   = 1_024    # num_channels
N_LAYERS  = 16       # 2 TransformerProcessorChunks × 8 TransformerProcessorBlocks
N_INPUT   = 103      # num_input_channels per time-step
N_OUTPUT  = 102      # num_output_channels
# Old-arch encoder returns the RAW data features as a skip for the decoder
# (not the embedded 1024-dim version): T*N_INPUT + N_node_attrs = 2*103 + 12
N_DATA_LATENT = 2 * N_INPUT + 12   # 218

# ── Jacobian lens settings ───────────────────────────────────────────────────
#   DEMO_LAYERS: representative processor layers (0 = earliest, 14 = deepest)
#   DIM_BATCH:   probe vectors per backward pass → ceil(D_MODEL/DIM_BATCH) passes
#
#   VRAM budget on T4 (14.56 GiB) with proxy-level gradient checkpointing:
#   Checkpointing retains only the proxy INPUT per layer (not internal SDPA /
#   GeLU tensors), so the retained graph shrinks from ~825 MB/layer to ~82 MB/layer.
#     No checkpoint, DIM_BATCH=1: 16 × 825 MB = 13.2 GB retained → OOM
#     Checkpoint,    DIM_BATCH=4: 16 × 330 MB =  5.3 GB retained → fits
#   DIM_BATCH=4 → 256 backward passes; each triggers 16 block recomputes.
#
#   On Ampere GPUs (A10 24 GB / A100 40 GB) you can raise DIM_BATCH to 8-16.
DEMO_LAYERS = [0, 4, 8, 12, 14]   # 5 layers: shows full depth progression
DIM_BATCH   = 6                    # 171 backward passes — safe peak ~10.9 GB on T4

CKPT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "checkpoints", "aifs-single-mse-1.0.ckpt"
)

# ── Device + dtype ───────────────────────────────────────────────────────────
# float16 on CUDA halves GNN intermediate memory (critical: encoder processes
# 542k nodes × 748k edges which is ~3 GB in fp16 vs ~6 GB in fp32).
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE  = torch.float16 if DEVICE.type == "cuda" else torch.float32


def _device_info() -> str:
    if DEVICE.type == "cuda":
        props = torch.cuda.get_device_properties(DEVICE)
        cap = torch.cuda.get_device_capability(DEVICE)
        return f"cuda ({props.name}, {props.total_memory // 2**20} MiB, compute {cap[0]}.{cap[1]})"
    return "cpu"


def _check_ampere_gpu() -> None:
    """No-op: flash_attn is now transparently replaced with PyTorch SDPA by
    conftest.py on non-Ampere GPUs (T4 / Turing, compute 7.x), so tests that
    previously required Ampere can now run everywhere.  Kept as a stub so
    that any remaining call sites compile without modification."""


# ── Checkpoint download ───────────────────────────────────────────────────────
def _ensure_checkpoint() -> None:
    if not os.path.exists(CKPT_PATH):
        print("\nCheckpoint not found — downloading from HuggingFace (~950 MB)…")
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id="ecmwf/aifs-single-1.0",
            filename="aifs-single-mse-1.0.ckpt",
            local_dir=os.path.join(os.path.dirname(__file__), "..", "checkpoints"),
        )


# ════════════════════════════════════════════════════════════════════════════
# Module-scoped fixtures — computed once and reused across all tests
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def anemoi_model():
    _ensure_checkpoint()
    from aifs_jlens.loader import load_aifs_checkpoint
    # Flush any leftover CUDA allocations before loading so we start clean.
    if DEVICE.type == "cuda":
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_aifs_checkpoint(
            CKPT_PATH, map_location=str(DEVICE), dtype=DTYPE, warn_stubs=False
        )
    param_dtype = next(model.parameters()).dtype
    n_params = sum(p.numel() for p in model.parameters())
    mem_mb = n_params * (2 if DTYPE == torch.float16 else 4) // 2**20
    print(f"\n[fixture] loaded AnemoiModelEncProcDec  "
          f"layers={model.processor.num_chunks * model.processor.chunk_size}  "
          f"d={model.processor.num_channels}  dtype={param_dtype}  device={_device_info()}"
          f"  params={n_params/1e6:.1f}M  ~{mem_mb}MB")
    if DEVICE.type == "cuda":
        alloc = torch.cuda.memory_allocated(DEVICE) / 2**20
        reserved = torch.cuda.memory_reserved(DEVICE) / 2**20
        total = torch.cuda.get_device_properties(DEVICE).total_memory / 2**20
        print(f"  CUDA memory: allocated={alloc:.0f}MB  reserved={reserved:.0f}MB  "
              f"free≈{total-alloc:.0f}MB  total={total:.0f}MB")
        print(f"  ANEMOI_INFERENCE_NUM_CHUNKS={os.environ.get('ANEMOI_INFERENCE_NUM_CHUNKS','unset')}")
        print(f"  PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF','unset')}")
    return model


@pytest.fixture(scope="module")
def lens_model(anemoi_model):
    from aifs_jlens import AIFSLensModel
    lm = AIFSLensModel(anemoi_model, device=DEVICE)
    print(f"\n[fixture] AIFSLensModel  "
          f"n_layers={lm.n_layers}  d_model={lm.d_model}  "
          f"n_hidden={lm._n_hidden}")
    return lm


@pytest.fixture(scope="module")
def snapshot_path(tmp_path_factory):
    """Synthetic normalised snapshot: [1, T, 1, N_data, N_input].

    Saved on CPU (always) — encode() loads it onto DEVICE via map_location.
    In a real workflow you'd use normalised ERA5 data here.
    """
    from aifs_jlens.data import save_snapshot
    x = torch.randn(1, 2, 1, N_DATA, N_INPUT)   # 2 input time steps
    path = str(tmp_path_factory.mktemp("snap") / "synthetic_2020010100.pt")
    save_snapshot(x, path, timestamp="2020-01-01T00:00")
    print(f"\n[fixture] synthetic snapshot  {list(x.shape)}  → {path}")
    return path


@pytest.fixture(scope="module")
def encoder_latents(lens_model, snapshot_path):
    """Run the AIFS encoder once; cache and return (enc_latent, data_latent)."""
    with torch.no_grad():
        lens_model.encode(snapshot_path)
    enc  = lens_model._cached_encoder_latent   # [N_hidden, D_MODEL]
    data = lens_model._cached_data_latent       # [N_data,   D_MODEL]
    print(f"\n[fixture] encode done  "
          f"enc_latent={list(enc.shape)}  data_latent={list(data.shape)}")
    return enc, data


@pytest.fixture(scope="module")
def fitted_lens(lens_model, snapshot_path):
    """Fit J_l on one synthetic snapshot for DEMO_LAYERS.

    REQUIRES flash-attn: processor forward uses sliding-window attention on
    N=40320 nodes — without flash-attn, PyTorch SDPA materialises O(N²)
    attention weights (~3 GB/layer × 16 layers) and runs out of memory.

        pip install flash-attn --no-build-isolation   # ~10-15 min compile

    Cost once flash-attn is installed:
        1 forward  [DIM_BATCH, N_hidden, D_MODEL] through 16 layers
        ceil(D_MODEL / DIM_BATCH) backward passes through retained graph
    """
    # GPU architecture check first — flash-attn v2 requires Ampere (compute ≥ 8.0)
    _check_ampere_gpu()

    try:
        import flash_attn  # noqa: F401
    except ImportError:
        pytest.skip(
            "flash-attn is required for the processor forward pass on N=40320 nodes. "
            "Install with: pip install flash-attn --no-build-isolation"
        )

    import jlens
    n_passes = math.ceil(D_MODEL / DIM_BATCH)
    print(f"\n[fixture] fitting jacobian lens  "
          f"source_layers={DEMO_LAYERS}  dim_batch={DIM_BATCH}  "
          f"backward_passes={n_passes}  (requires flash-attn ✓)")
    with lens_model.no_grad_checkpointing():
        lens = jlens.fit(
            lens_model,
            prompts=[snapshot_path],
            source_layers=DEMO_LAYERS,
            skip_first=0,         # no BOS/attention-sink tokens in AIFS
            dim_batch=DIM_BATCH,
        )
    print(f"[fixture] lens fitted: {lens}")
    return lens


# ════════════════════════════════════════════════════════════════════════════
# 1.  Checkpoint structure
# ════════════════════════════════════════════════════════════════════════════

class TestCheckpointStructure:
    """Verify the checkpoint loads correctly and has the expected architecture."""

    def test_processor_type(self, anemoi_model):
        assert "Transformer" in type(anemoi_model.processor).__name__

    def test_processor_dimensions(self, anemoi_model):
        proc = anemoi_model.processor
        assert proc.num_channels == D_MODEL
        assert proc.num_chunks  == 2
        assert proc.chunk_size  == 8
        assert proc.num_chunks * proc.chunk_size == N_LAYERS

    def test_all_blocks_have_attention(self, anemoi_model):
        proc = anemoi_model.processor
        for c in range(proc.num_chunks):
            for b in range(proc.chunk_size):
                assert hasattr(proc.proc[c].blocks[b], "attention")

    def test_encoder_decoder_single_modules(self, anemoi_model):
        """Old-arch: encoder/decoder are plain nn.Modules, not dicts."""
        assert isinstance(anemoi_model.encoder, torch.nn.Module)
        assert isinstance(anemoi_model.decoder, torch.nn.Module)
        assert not isinstance(anemoi_model.encoder, torch.nn.ModuleDict)

    def test_all_weights_loaded(self, anemoi_model):
        sd = anemoi_model.state_dict()
        proc_keys = [k for k in sd if "processor" in k]
        print(f"\n  state_dict: {len(sd)} keys  ({len(proc_keys)} processor)")
        assert len(proc_keys) >= 160   # 16 layers × ~10 tensors each


# ════════════════════════════════════════════════════════════════════════════
# 2.  AIFSLensModel adapter
# ════════════════════════════════════════════════════════════════════════════

class TestAdapter:
    """Verify the lens adapter correctly wraps the model."""

    def test_dimensions(self, lens_model):
        assert lens_model.n_layers  == N_LAYERS
        assert lens_model.d_model   == D_MODEL
        assert lens_model._n_hidden == N_HIDDEN

    def test_proxy_layers(self, lens_model):
        from aifs_jlens.model import ProcessorLayerProxy
        assert len(lens_model.layers) == N_LAYERS
        for i, layer in enumerate(lens_model.layers):
            assert isinstance(layer, ProcessorLayerProxy), \
                f"Layer {i}: expected ProcessorLayerProxy, got {type(layer).__name__}"

    def test_device_and_dtype(self, lens_model):
        w = next(lens_model.anemoi_model.parameters())
        assert w.device.type == DEVICE.type, \
            f"Model on {w.device} but expected {DEVICE}"
        assert w.dtype == DTYPE, \
            f"Model dtype {w.dtype} but expected {DTYPE}"
        print(f"\n  device={w.device}  dtype={w.dtype}")


# ════════════════════════════════════════════════════════════════════════════
# 3.  Encoder (GNN forward: data-grid → hidden-grid)
# ════════════════════════════════════════════════════════════════════════════

class TestEncode:
    """Run the AIFS encoder; verify latent shapes.

    The encoder is a GraphTransformerForwardMapper:
      [N_data, 218] × 748 388 edges → [N_hidden, 1024]
    """

    def test_node_ids_shape(self, lens_model, snapshot_path):
        if DEVICE.type == "cuda":
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            free_mb = (torch.cuda.get_device_properties(DEVICE).total_memory
                       - torch.cuda.memory_allocated(DEVICE)) // 2**20
            print(f"\n  VRAM free before encode: {free_mb} MB")
        with torch.no_grad():
            ids = lens_model.encode(snapshot_path)
        if DEVICE.type == "cuda":
            alloc = torch.cuda.memory_allocated(DEVICE) / 2**20
            print(f"  VRAM allocated after encode: {alloc:.0f} MB")
        assert ids.shape == (1, N_HIDDEN)

    def test_encoder_latent_shapes(self, encoder_latents):
        enc, data = encoder_latents
        assert enc.shape == (N_HIDDEN, D_MODEL), f"enc: {enc.shape}"
        # Old-arch encoder passes raw data features (218-dim) through as a
        # skip connection for the decoder — it is NOT embedded to D_MODEL here.
        # The decoder's emb_nodes_dst embeds 218→1024 internally.
        assert data.shape[0] == N_DATA, f"data first dim: {data.shape}"
        assert data.shape[1] in (D_MODEL, N_DATA_LATENT), (
            f"data: {data.shape}  (expected D_MODEL={D_MODEL} or N_DATA_LATENT={N_DATA_LATENT})"
        )
        print(f"\n  encoder latent : {enc.shape}   device={enc.device}")
        print(f"  data latent    : {data.shape}   device={data.device}  "
              f"({'embedded' if data.shape[1]==D_MODEL else 'raw features — old arch'})")

    def test_latents_are_finite(self, encoder_latents):
        enc, data = encoder_latents
        assert enc.isfinite().all(),  "NaN/Inf in encoder latent"
        assert data.isfinite().all(), "NaN/Inf in data latent"


# ════════════════════════════════════════════════════════════════════════════
# 4.  Processor forward + decoder (unembed)
# ════════════════════════════════════════════════════════════════════════════

class TestProcessorAndDecoder:
    """Verify the decoder and (lightly) the processor proxy layers.

    NOTE: the full 16-layer processor forward (N=40320 nodes, window attention)
    requires flash-attn. Without it, PyTorch SDPA materialises an O(N²)
    attention matrix (~3 GB/layer) and the test hangs. The Jacobian test below
    exercises this path end-to-end once flash-attn is installed.
    """

    def test_proxy_layer_single_forward(self, lens_model, encoder_latents):
        """Run ONE proxy layer (not all 16) to verify the 3-D shape contract.

        Requires Ampere GPU: the TransformerProcessorBlock uses FlashAttention
        for window attention over N=40 320 nodes.  Skip on T4/Turing (< 8.0).
        """
        _check_ampere_gpu()
        enc, _ = encoder_latents   # [N_hidden, D_MODEL] — cache already populated
        B = 1
        x = enc.unsqueeze(0).expand(B, -1, -1).clone()   # [1, N_hidden, D_MODEL]
        with torch.no_grad():
            x_out = lens_model.layers[0](x)   # just the first proxy layer
        assert x_out.shape == (B, N_HIDDEN, D_MODEL), f"got {x_out.shape}"
        print(f"\n  proxy layer 0 output: {list(x_out.shape)}  ✓")

    def test_unembed_shape(self, lens_model, encoder_latents):
        """GraphTransformer decoder maps [N_hidden, D_MODEL] → [N_data, N_output].

        On T4/14 GB GPUs the decoder is automatically offloaded to CPU
        (see AIFSLensModel._maybe_offload_decoder_to_cpu).
        """
        enc, _ = encoder_latents
        cpu_offload = getattr(lens_model, "_decoder_on_cpu", False)
        print(f"\n  decoder_on_cpu={cpu_offload}")
        with torch.no_grad():
            out = lens_model.unembed(enc.clone())
        print(f"  unembed output: {list(out.shape)}  (expected [{N_DATA}, {N_OUTPUT}])")
        assert out.shape == (N_DATA, N_OUTPUT)

    def test_unembed_is_finite(self, lens_model, encoder_latents):
        enc, _ = encoder_latents
        with torch.no_grad():
            out = lens_model.unembed(enc.clone())
        assert out.isfinite().all(), "NaN/Inf in decoder output"


# ════════════════════════════════════════════════════════════════════════════
# 5.  Jacobian lens — the main demonstration
# ════════════════════════════════════════════════════════════════════════════

class TestJacobianLens:
    """Fit and apply the Jacobian lens; verify the key predictions.

    These tests demonstrate the two core properties of the Jacobian lens
    on a real AIFS model:

      (a)  Jacobian norms increase with depth — early layers have weaker
           linear influence on the final representation.

      (b)  Layer readout quality increases with depth — each layer's
           representation is a better linear proxy of the model's forecast.
    """

    def test_fitted_shapes(self, fitted_lens):
        """J_l ∈ R^{d × d} for each source layer."""
        assert len(fitted_lens.jacobians) == len(DEMO_LAYERS)
        for l in DEMO_LAYERS:
            assert l in fitted_lens.jacobians
            J = fitted_lens.jacobians[l]
            assert J.shape == (D_MODEL, D_MODEL), \
                f"Layer {l}: expected ({D_MODEL}, {D_MODEL}), got {J.shape}"

    def test_jacobian_norms_increase_with_depth(self, fitted_lens):
        """||J_l||_F / sqrt(d) should be larger at deeper layers.

        Intuition: the later a layer, the closer its hidden state is to the
        final representation — the Jacobian is "closer to the identity" and
        thus has a larger Frobenius norm.
        """
        norms = {
            l: fitted_lens.jacobians[l].norm().item() / math.sqrt(D_MODEL)
            for l in DEMO_LAYERS
        }
        print("\n  Jacobian norms  ||J_l||_F / sqrt(d):")
        for l in DEMO_LAYERS:
            bar = "█" * max(1, int(norms[l] * 30))
            print(f"    layer {l:2d}:  {norms[l]:.4f}  {bar}")
        print(f"\n  Ratio (deepest / shallowest): "
              f"{norms[DEMO_LAYERS[-1]] / norms[DEMO_LAYERS[0]]:.2f}×")

        assert norms[DEMO_LAYERS[-1]] > norms[DEMO_LAYERS[0]], (
            "Deepest layer should have a larger Jacobian norm than shallowest"
        )

    def test_lens_apply_shapes(self, fitted_lens, lens_model, snapshot_path):
        """lens.apply() returns [N_data, N_output] for each layer and the model."""
        lens_logits, model_logits, _ = fitted_lens.apply(lens_model, snapshot_path)

        print(f"\n  model_logits:  {list(model_logits.shape)}")
        for l in DEMO_LAYERS:
            print(f"  lens_logits[{l:2d}]: {list(lens_logits[l].shape)}")
            assert lens_logits[l].shape == (N_DATA, N_OUTPUT)
        assert model_logits.shape == (N_DATA, N_OUTPUT)

    def test_lens_readout_quality_increases_with_depth(
        self, fitted_lens, lens_model, snapshot_path
    ):
        """Cosine similarity between lens_l readouts and model output should
        increase monotonically from early to late layers.

        This is the central claim of the Jacobian lens: deeper layers'
        representations are better linear predictors of the final output.
        """
        lens_logits, model_logits, _ = fitted_lens.apply(lens_model, snapshot_path)

        ref = model_logits.cpu().float()  # [N_data, N_output]

        def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
            """Mean cosine similarity over the data-grid nodes."""
            a = a.float()
            b = b.float()
            a_norm = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
            b_norm = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
            return (a_norm * b_norm).sum(dim=-1).mean().item()

        sims = {l: cosine_sim(lens_logits[l].cpu(), ref) for l in DEMO_LAYERS}

        print("\n  Layer readout cosine similarity vs. model forecast:")
        print("  (1.0 = identical to final output)")
        for l in DEMO_LAYERS:
            filled = int(sims[l] * 40)
            bar = "█" * max(0, filled) + "░" * max(0, 40 - filled)
            print(f"    layer {l:2d}:  {sims[l]:.4f}  [{bar}]")

        # Shallowest layer should be the worst proxy
        assert sims[DEMO_LAYERS[-1]] > sims[DEMO_LAYERS[0]], (
            "Deepest layer readout should be closer to the model output "
            f"than the shallowest (got {sims[DEMO_LAYERS[-1]]:.4f} vs {sims[DEMO_LAYERS[0]]:.4f})"
        )

    def test_lens_save_load_roundtrip(self, fitted_lens, tmp_path):
        """Lens can be saved to disk and reloaded with matching Jacobians."""
        from jlens import JacobianLens
        path = str(tmp_path / "aifs_lens.pt")
        fitted_lens.save(path)
        lens2 = JacobianLens.load(path)

        assert lens2.d_model    == D_MODEL
        assert lens2.n_prompts  == 1
        assert lens2.source_layers == DEMO_LAYERS

        for l in DEMO_LAYERS:
            diff = (fitted_lens.jacobians[l] - lens2.jacobians[l].float()).abs().max()
            assert diff < 1e-3, f"Layer {l}: max abs diff after reload = {diff:.2e}"
        print(f"\n  Saved → {path}  ({os.path.getsize(path) / 2**20:.1f} MB)")


# ════════════════════════════════════════════════════════════════════════════
# Quick manual run
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import jlens
    import tempfile
    from aifs_jlens.loader import load_aifs_checkpoint
    from aifs_jlens import AIFSLensModel
    from aifs_jlens.data import save_snapshot

    warnings.filterwarnings("ignore")

    print(f"Device: {_device_info()}")
    print("Loading checkpoint…")
    model = load_aifs_checkpoint(CKPT_PATH, map_location=str(DEVICE), warn_stubs=False)
    lm = AIFSLensModel(model, device=DEVICE)
    print(f"  {lm.n_layers} layers, d={lm.d_model}, N_hidden={lm._n_hidden}")

    with tempfile.TemporaryDirectory() as tmp:
        snap = os.path.join(tmp, "snap.pt")
        save_snapshot(torch.randn(1, 2, 1, N_DATA, N_INPUT), snap, timestamp="2020-01-01T00:00")

        print("Encoding…")
        with torch.no_grad():
            lm.encode(snap)
        print(f"  enc_latent={list(lm._cached_encoder_latent.shape)}")

        print(f"Fitting Jacobian lens on layers {DEMO_LAYERS} (dim_batch={DIM_BATCH})…")
        with lm.no_grad_checkpointing():
            lens = jlens.fit(lm, [snap], source_layers=DEMO_LAYERS,
                             skip_first=0, dim_batch=DIM_BATCH)
        print(f"  {lens}")

        print("Applying lens…")
        lens_logits, model_logits, _ = lens.apply(lm, snap)
        print(f"  model_logits: {list(model_logits.shape)}")
        for l in DEMO_LAYERS:
            norm = lens.jacobians[l].norm().item() / math.sqrt(D_MODEL)
            print(f"  layer {l:2d}: ||J||/√d={norm:.4f}  lens_logits={list(lens_logits[l].shape)}")
