"""Checkpoint loading utilities for AIFS models.

Handles the ``flash_attn`` dependency that is required by the checkpoint
but cannot be installed on CPU-only machines (e.g., Apple Silicon / Intel Mac).
An auto-stubbing ``pickle_module`` is used so ``torch.load`` can restore the
full model object even when optional native extensions are absent.
"""

from __future__ import annotations

import gc
import os
import pickle
import sys
import types
import warnings

import numpy as np
import torch
from torch import nn


def _graph_data_to_cpu(model: nn.Module) -> int:
    """Move all tensors inside ``model._graph_data`` to CPU.

    ``_graph_data`` is a HeteroData stored as a plain Python attribute, so
    ``model.to(dtype)`` never touches it — it stays in float32 on CUDA even
    after the parameters are cast to float16.  It may hold large precomputed
    edge-feature tensors (sinusoidal encodings, etc.) that are not needed on
    the GPU at inference time.

    Returns the total number of MiB freed from CUDA (approximate).
    """
    gd = getattr(model, "_graph_data", None)
    if gd is None:
        return 0

    freed_bytes = 0
    # HeteroData stores node/edge attribute dicts in ._node_store_dict and
    # ._edge_store_dict; iterate through all stores generically.
    try:
        stores = list(gd.stores)
    except Exception:
        return 0

    for store in stores:
        try:
            items = list(store.items())
        except Exception:
            continue
        for key, val in items:
            if isinstance(val, torch.Tensor) and val.is_cuda:
                freed_bytes += val.nbytes
                try:
                    store[key] = val.cpu()
                except Exception:
                    pass

    return freed_bytes // 2**20


class _StubPickle:
    """Drop-in ``pickle_module`` for ``torch.load`` that stubs missing classes.

    Any class that cannot be imported is replaced with a stub so that model
    state can be restored from the checkpoint's ``__dict__``.  Stubs subclass
    ``nn.Module`` (rather than plain ``object``) so that:

      - ``model.eval()`` / ``model.train()`` recurse into them without
        raising ``AttributeError`` (a class introduced by a newer
        anemoi-models than what's installed -- e.g. ``NamedNodesAttributes``
        in AIFS 1.1 checkpoints -- would otherwise be unpicklable as a plain
        object once it's a submodule of the real model).
      - their ``_parameters``/``_buffers``/``_modules`` dicts already exist
        before unpickling fills them in via ``__setstate__``/``__dict__``
        restoration, matching how a real ``nn.Module`` subclass behaves.

    Stub instances have no real methods beyond what ``nn.Module`` provides,
    so any actual computation the stubbed class would have performed is
    silently unavailable -- this only keeps the object graph loadable and
    ``eval()``/``train()``/``.to()`` traversable, not functionally complete.
    """

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError, ModuleNotFoundError):
                mod = sys.modules.setdefault(module, types.ModuleType(module))
                if not hasattr(mod, name):
                    stub = type(name, (nn.Module,), {
                        "__module__": module,
                        "__init__": lambda self, *a, **kw: nn.Module.__init__(self),
                    })
                    setattr(mod, name, stub)
                return getattr(mod, name)

    HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL


def load_aifs_checkpoint(
    path: str,
    *,
    map_location: str = "cpu",
    dtype: torch.dtype | None = None,
    warn_stubs: bool = True,
) -> nn.Module:
    """Load an AIFS checkpoint and return the inner ``AnemoiModelEncProcDec``.

    The checkpoint file stores the full ``AnemoiModelInterface`` object
    (including pre/post processors).  This function extracts just the core
    ``AnemoiModelEncProcDec`` and returns it in ``eval()`` mode.

    The loading uses an auto-stubbing pickle unpickler so that optional native
    extensions like ``flash_attn`` (GPU-only) do not block loading on
    CPU-only machines.

    Args:
        path: Path to the ``.ckpt`` file.
        map_location: PyTorch map_location (default ``"cpu"``).
        dtype: Cast model parameters to this dtype after loading.
            Defaults to ``torch.float16`` when map_location is ``"cuda"``
            (halves memory vs float32 — critical for 14-16 GB GPUs).
            Pass ``torch.float32`` to keep full precision.
        warn_stubs: If ``True`` (default), print a warning when stub classes
            are inserted.

    Returns:
        The inner ``AnemoiModelEncProcDec`` in eval mode on ``map_location``.

    Example::

        from aifs_lens.models.loader import load_aifs_checkpoint
        from aifs_lens import AIFSLensModel

        model = load_aifs_checkpoint("checkpoints/aifs-single-mse-1.0.ckpt")
        lm = AIFSLensModel(model)
    """
    # ── CUDA allocator config: must be set before CUDA is initialised ──────────
    # expandable_segments prevents OOM from fragmentation when large intermediate
    # tensors (Q/K/V over 748k edges) are allocated/freed during encoder GNN.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Chunked message passing: split 748k-edge GNN into N passes to cap
    # per-chunk memory at ~1.43 GiB/16 = 90 MB per chunk.
    os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")

    if warn_stubs:
        warnings.warn(
            "Loading AIFS checkpoint with auto-stubbing unpickler. "
            "Optional native extensions (e.g. flash_attn) will be replaced "
            "with empty stubs — this is expected on CPU-only machines.",
            UserWarning,
            stacklevel=2,
        )

    obj = torch.load(
        path,
        map_location=map_location,
        pickle_module=_StubPickle,
        weights_only=False,
    )

    # The checkpoint is stored as AnemoiModelInterface; the core model is .model
    if hasattr(obj, "model") and isinstance(obj.model, nn.Module):
        model = obj.model.eval()
        # Delete the outer interface (pre/post processors etc.) so their CUDA
        # tensors are freed before we start computation.  We must do this BEFORE
        # the dtype cast so the float32 storage is released while we can still
        # reclaim it contiguously.
        del obj
    elif isinstance(obj, nn.Module):
        model = obj.eval()
        del obj
    else:
        raise ValueError(
            f"Unexpected checkpoint structure: {type(obj).__name__}. "
            "Expected AnemoiModelInterface with a .model attribute."
        )

    # Cast to dtype — default float16 on CUDA to keep GNN intermediates in budget
    if dtype is None and "cuda" in str(map_location):
        dtype = torch.float16
    if dtype is not None and dtype != torch.float32:
        model = model.to(dtype)

    # ── Critical: move _graph_data to CPU ───────────────────────────────────
    # _graph_data is a HeteroData stored as a plain Python attribute, so
    # model.to(dtype) never touches it — it stays in float32 on CUDA after the
    # model parameters are cast to float16.  It may hold large precomputed
    # edge-feature tensors (sinusoidal position encodings for all 748k edges).
    # These are NOT needed on GPU at inference time (the encoder/decoder modules
    # have their own registered-buffer edge tensors).  Moving to CPU can free
    # several GiB of VRAM, leaving room for the GNN message-passing temporaries.
    if "cuda" in str(map_location):
        freed_mb = _graph_data_to_cpu(model)
        gc.collect()
        torch.cuda.empty_cache()
        if freed_mb > 0:
            print(
                f"[load_aifs_checkpoint] moved _graph_data to CPU, "
                f"freed ≈{freed_mb} MiB from CUDA"
            )

    return model


def var_order_of(obj) -> list[str]:
    """The input variables of a loaded checkpoint, in the order of the model input."""
    n2i = obj.data_indices.name_to_index
    inp = set(int(x) for x in obj.data_indices.data.input.full.flatten())
    return sorted([name for name, idx in n2i.items() if idx in inp], key=lambda k: n2i[k])


def input_scale(raw) -> dict[str, tuple[float, float]]:
    """The input normaliser of a loaded checkpoint: {variable: (mul, add)}, normalised = raw * mul + add.

    The multiplier and offset already hold the method of each variable ("mean-std", "std", "max", "none", ...),
    so they cannot disagree with what the model was trained on.
    """
    n2i: dict[str, int] = getattr(raw.data_indices, "name_to_index", {})
    norm = next((m for m in raw.pre_processors.modules() if type(m).__name__ == "InputNormalizer"), None)
    if norm is None or not hasattr(norm, "_norm_mul") or not hasattr(norm, "_norm_add"):
        raise RuntimeError("Could not find the input normaliser (with _norm_mul / _norm_add) in the "
                           "checkpoint's pre_processors.")
    mul = norm._norm_mul.detach().cpu().numpy().astype(np.float64)
    add = norm._norm_add.detach().cpu().numpy().astype(np.float64)
    return {name: (float(mul[i]), float(add[i])) for name, i in n2i.items()}


def input_spec(path: str):
    """What a snapshot needs from a checkpoint: (scale, var_order, lat, lon).

    scale: see :func:`input_scale`; var_order: the input variables in the order of the model input;
    lat, lon: the data-grid points in degrees, in the model's node order.
    """
    raw = torch.load(path, map_location="cpu", pickle_module=_StubPickle, weights_only=False)
    model = raw.model
    latlon = np.degrees(model._graph_data[model._graph_name_data].x.cpu().numpy().astype(np.float64))
    spec = input_scale(raw), var_order_of(raw), latlon[:, 0], latlon[:, 1]
    del raw
    return spec

