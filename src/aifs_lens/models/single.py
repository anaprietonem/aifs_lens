"""AIFS Single 1.1 (aifs-single-mse-1.1, anemoi-models 0.5): the default model. AIFS_JLENS_MODEL=single or not set."""

from __future__ import annotations

import os
import warnings

import torch

from aifs_lens.models import LoadedModel, device as _device

HF_REPO, HF_FILE = "ecmwf/aifs-single-1.1", "aifs-single-mse-1.1.ckpt"


def checkpoint(run, local_only: bool = False) -> str:
    """The AIFS Single 1.1 checkpoint from HuggingFace, kept in <data dir>/hf-cache/hub."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=HF_REPO, filename=HF_FILE, cache_dir=os.path.join(run.cache_dir, "hf-cache", "hub"),
                           local_files_only=local_only)


def load(run) -> LoadedModel:
    """Load the AIFS checkpoint (default: AIFS Single 1.1 from HuggingFace) in float32."""
    from aifs_lens.models import versions
    from aifs_lens.models.loader import load_aifs_checkpoint

    device = _device()
    if run.options.get("ckpt"):
        ckpt = run.options["ckpt"]
    else:
        versions.check()  # before downloading a checkpoint the installed version cannot load
        print("Downloading AIFS Single v1.1 checkpoint from HuggingFace…")
        ckpt = checkpoint(run)
    aifs = versions.check(ckpt)
    print(f"✓ AIFS Single {aifs}, anemoi-models {versions.installed()}")
    print(f"✓ checkpoint at: {ckpt}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # float32: anemoi-models 0.5.0's GraphTransformerMapperBlock makes its
        # chunked-attention accumulator with torch.zeros(...) and no dtype, so
        # a float16 model fails with "mat1 and mat2 must have the same dtype".
        net = load_aifs_checkpoint(ckpt, map_location=str(device), dtype=torch.float32, warn_stubs=False)
    print(f"✓ AnemoiModelEncProcDec loaded on {device}")
    return LoadedModel(net, ckpt, device)


def check_forecast(out, model, inputs, processor_decoder, decoder) -> None:
    """No more check: capture.decoder_chunked already compares the chunked decoder with the normal pass."""
