"""pytest configuration — CUDA env flags and flash_attn → SDPA fallback.

All env vars must be set before the first torch import.
The SDPA patch is installed when flash_attn is present but the GPU is older
than Ampere (compute < 8.0, e.g. T4 / Turing).
"""

import os

# ── CUDA allocator: allow segments to grow instead of requiring one huge
# contiguous block; prevents OOM from fragmentation during GNN message passing.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ── Chunked GNN message passing: split 748k edges into 16 chunks of ~46k.
# Each chunk's Q/K/V tensors are 1.43 GiB/16 ≈ 90 MB instead of 1.43 GiB.
os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")

# ── SDPA fallback for flash_attn on non-Ampere GPUs ─────────────────────────

import torch  # noqa: E402 (torch needed for device check)
import torch.nn.functional as F  # noqa: E402


def _install_sdpa_flash_attn_patch() -> bool:
    """Patch flash_attn with SDPA equivalents on non-Ampere GPUs.

    Flash Attention v2 requires Ampere (compute ≥ 8.0).  T4 / Turing GPUs
    (compute 7.5) raise "FlashAttention only supports Ampere GPUs or newer"
    at call time even though the library imports fine.

    This function replaces the two most common flash_attn entry points with
    PyTorch SDPA equivalents so the processor window-attention blocks run on
    any CUDA GPU:

      flash_attn_varlen_func  — used by AIFS window attention (packed seqs)
      flash_attn_func         — used by some attention variants (batched)

    SDPA on T4 uses PyTorch's memory-efficient attention backend (online
    softmax, O(N) memory in head-dim), not the O(N²) naive math backend.
    Window sizes are O(4k) nodes, so peak memory per window is tiny.

    Returns True if the patch was installed, False otherwise.
    """
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability()
    if cap[0] >= 8:
        return False   # Ampere or newer: native flash_attn works fine

    try:
        import flash_attn
        import flash_attn.flash_attn_interface as _fai
    except ImportError:
        return False   # flash_attn not installed: nothing to patch

    # ── choose the most memory-efficient SDPA backend available ───────────
    # On T4 (Turing), flash is unavailable; mem_efficient (chunked softmax,
    # O(N) memory) is available in PyTorch 2.x without xformers.
    # math materialises the full [B, H, Lq, Lk] attention matrix → OOM for
    # window size ~4440 (630 MB/window with 16 heads).
    import contextlib

    @contextlib.contextmanager
    def _mem_eff_sdp():
        """Force memory-efficient SDPA; fall back to math if unavailable."""
        try:
            # PyTorch 2.1+
            from torch.nn.attention import sdpa_kernel, SDPBackend  # type: ignore
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                yield
        except (ImportError, AttributeError):
            try:
                # PyTorch 2.0
                with torch.backends.cuda.sdp_kernel(  # type: ignore
                    enable_flash=False,
                    enable_mem_efficient=True,
                    enable_math=True,
                ):
                    yield
            except Exception:
                yield   # no context available — SDPA picks backend automatically

    # ── varlen fallback (used for packed window sequences) ─────────────────
    def _sdpa_varlen_func(
        q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,  # noqa: ARG001
        dropout_p: float = 0.0,
        softmax_scale=None,
        causal: bool = False,
        window_size=(-1, -1),         # noqa: ARG001
        alibi_slopes=None,            # noqa: ARG001
        deterministic: bool = False,  # noqa: ARG001
        return_attn_probs: bool = False,
        **_kwargs,
    ):
        """SDPA-backed drop-in for flash_attn_varlen_func.

        Inputs follow the flash_attn_varlen_func convention:
          q/k/v  : [total_tokens, n_heads, d_head]
          cu_seqlens_q/k : [n_windows + 1] cumulative token counts (int32/int64)

        Each pair (cu_seqlens_q[i], cu_seqlens_q[i+1]) defines one window.
        Windows are processed sequentially and concatenated using the
        memory-efficient SDPA backend (O(N) memory, no full attn matrix).
        """
        n_windows = len(cu_seqlens_q) - 1
        outputs = []
        for i in range(n_windows):
            qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
            ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])

            # flash_attn layout: [seq, heads, d_head]
            # SDPA layout:       [batch, heads, seq, d_head]
            qi = q[qs:qe].permute(1, 0, 2).unsqueeze(0)   # [1, H, Lq, d]
            ki = k[ks:ke].permute(1, 0, 2).unsqueeze(0)
            vi = v[ks:ke].permute(1, 0, 2).unsqueeze(0)

            dp = dropout_p if torch.is_grad_enabled() else 0.0
            with _mem_eff_sdp():
                oi = F.scaled_dot_product_attention(
                    qi, ki, vi,
                    scale=softmax_scale,
                    dropout_p=dp,
                    is_causal=causal,
                )
            outputs.append(oi.squeeze(0).permute(1, 0, 2))  # [Lq, H, d]

        result = torch.cat(outputs, dim=0)
        if return_attn_probs:
            return result, None, None
        return result

    # ── regular (batched, fixed-length) fallback ───────────────────────────
    def _sdpa_func(
        q, k, v,
        dropout_p: float = 0.0,
        softmax_scale=None,
        causal: bool = False,
        return_attn_probs: bool = False,
        **_kwargs,
    ):
        """SDPA-backed drop-in for flash_attn_func.

        Inputs: q/k/v [batch, seqlen, n_heads, d_head].
        Uses memory-efficient backend to avoid materialising [B, H, N, N].
        """
        q2 = q.permute(0, 2, 1, 3)   # [B, H, S, d]
        k2 = k.permute(0, 2, 1, 3)
        v2 = v.permute(0, 2, 1, 3)
        dp = dropout_p if torch.is_grad_enabled() else 0.0
        with _mem_eff_sdp():
            out = F.scaled_dot_product_attention(
                q2, k2, v2,
                scale=softmax_scale,
                dropout_p=dp,
                is_causal=causal,
            )
        result = out.permute(0, 2, 1, 3)
        if return_attn_probs:
            return result, None, None
        return result

    # ── inject the patches ─────────────────────────────────────────────────
    _fai.flash_attn_varlen_func = _sdpa_varlen_func
    _fai.flash_attn_func = _sdpa_func
    # Also patch top-level aliases if they exist
    for _attr in ("flash_attn_varlen_func", "flash_attn_func"):
        if hasattr(flash_attn, _attr):
            setattr(flash_attn, _attr, locals()[f"_sdpa_{_attr.replace('flash_attn_', '')}"])

    print(
        f"\n[conftest] Non-Ampere GPU (compute {cap[0]}.{cap[1]}) — "
        f"installed SDPA fallback for flash_attn (processor tests will run "
        f"using torch.nn.functional.scaled_dot_product_attention)"
    )
    return True


_SDPA_PATCH_ACTIVE = _install_sdpa_flash_attn_patch()
