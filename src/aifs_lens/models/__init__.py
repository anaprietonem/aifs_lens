"""The models that the steps can analyse, one adapter for each.

    single   AIFS Single 1.1 (default)          venv with anemoi-models 0.5
    ens      AIFS-ENS v1 (aifs-ens-crps-1.0)    venv with anemoi-models 0.6

The environment variable AIFS_JLENS_MODEL selects the adapter. Every step is the same for each model: only the
loading of the model, the change of the stored analyses to the model's variables, and a check of the rebuilt forecast
are different. Each adapter module has:

    load(run) -> LoadedModel                       the model in float32, with the API of the AIFS 1.1 model
    check_forecast(out, model, inputs, processor_decoder, decoder)
                                                   a check of the rebuilt +6 h forecast (no check: nothing is done)
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch

MODELS = ("single", "ens")
DEFAULT = "single"


@dataclass
class LoadedModel:
    net: torch.nn.Module      # AnemoiModelEncProcDec (or a wrapper with its API), float32, eval mode
    ckpt: str                 # path of the checkpoint file
    device: torch.device
    # a stored analysis [..., 103], normalised by AIFS 1.1 -> the variables and normalisation of this model
    # (None: the stored analysis as it is)
    state_convert: Optional[Callable] = None


def name() -> str:
    """The selected model: AIFS_JLENS_MODEL, or the default."""
    m = os.environ.get("AIFS_JLENS_MODEL", DEFAULT) or DEFAULT
    if m not in MODELS:
        raise ValueError(f"AIFS_JLENS_MODEL={m!r}: use one of {', '.join(MODELS)}")
    return m


def adapter():
    """The adapter module of the selected model."""
    return importlib.import_module(f"aifs_lens.models.{name()}")


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
