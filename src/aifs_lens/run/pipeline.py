"""Sections of the diagnostics as functions with explicit inputs.

A section is a function registered with :func:`step`::

    @step("encoder", "hub_maps", needs=("capture.graph", "capture.encoder_attention", "head_measures"))
    def hub_maps(out, graph, encoder_attention, head_measures):
        ...

It is called with ``out`` (an :class:`Output`, where it saves figures,
tables and checks) and one keyword argument per entry of ``needs``: the
result of that step, under the last part of its name. A need without a
stage (``"head_measures"``) is a step of the same stage. ``"run"`` is the
:class:`RunInfo` of the run. What a section returns is the result that
later sections receive; what it prints is its report.

Steps run in the order they are registered (the order of the notebook),
and a step may only need steps registered before it.
"""

from __future__ import annotations

import importlib
import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt

STAGE_MODULES = ("capture", "encoder", "decoder", "forecast")   # in run order


@dataclass
class RunInfo:
    run_id: str              # 20261007T00
    date: str                # 20261007
    time: str                # 0000
    cache_dir: Path          # downloaded snapshots
    options: dict = field(default_factory=dict)   # ckpt


# forecast-stage files that belong to another stage folder: (file name prefix, folder); the first match wins
STAGE_OF = (("forecast_decoder_head_mechanisms", "decoder"), ("forecast_head_mechanisms", "encoder"),
            ("forecast_heads_removed_bands_encoder", "encoder"), ("forecast_heads_removed_bands_decoder", "decoder"),
            ("forecast_heads_removed_spectra_encoder", "encoder"), ("forecast_heads_removed_spectra_decoder", "decoder"),
            ("forecast_heads_removed_encoder", "encoder"), ("forecast_heads_removed_decoder", "decoder"),
            ("forecast_mapper_heads_rollout_encoder", "encoder"), ("forecast_mapper_heads_rollout_decoder", "decoder"),
            ("encoder_head_sizes", "encoder"), ("decoder_head_sizes", "decoder"),
            ("encoder_head_profile", "encoder"), ("decoder_head_profile", "decoder"))


def forecast_stage(name: str) -> str:
    """The folder (encoder or decoder) of a forecast-stage file: STAGE_OF first; else a name with "decoder" goes to
    decoder/, all others (the files of both mappers, e.g. forecast_effects.json) to encoder/. No file stays in forecast/."""
    for pre, stage in STAGE_OF:
        if name.startswith(pre):
            return stage
    return "decoder" if "decoder" in name else "encoder"


class Output:
    """Where a section writes: figures and tables in its stage folder, checks in the manifest."""

    def __init__(self, stage_dir: Path, checks: dict):
        self.dir = Path(stage_dir)
        if self.dir.name != "forecast":                   # the forecast stage writes in encoder/ and decoder/
            self.dir.mkdir(parents=True, exist_ok=True)
        self._checks = checks

    def path(self, name: str) -> str:
        """name inside the stage folder; a forecast-stage file goes to encoder/ or decoder/ (forecast_stage)."""
        if self.dir.name == "forecast" and os.sep not in name:
            d = self.dir.parent / forecast_stage(name)
            d.mkdir(parents=True, exist_ok=True)
            return os.path.join(d, name)
        return os.path.join(self.dir, name)

    def savefig(self, fig, name: str, dpi: int = 130) -> str:
        path = self.path(name)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ Saved to {path}")
        return path

    def table(self, data, name: str, index_name: str | None = None) -> str:
        import pandas as pd

        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if index_name:
            df.index.name = index_name
        path = self.path(f"{name}.csv")
        df.to_csv(path)
        return path

    def check(self, name: str, **values) -> None:
        """A self-check of a capture, shown in the "Capture checks" table of the report."""
        self._checks[name] = {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items()}


@dataclass
class Step:
    stage: str
    name: str
    func: Callable
    needs: tuple[str, ...]
    order: int               # run order
    cell: int | None         # the notebook cell it comes from (shown in the report)
    description: str

    @property
    def key(self) -> str:
        return f"{self.stage}.{self.name}"

    @property
    def requires(self) -> list[str]:
        """The steps it needs (``run`` is not a step)."""
        return [n for n in self.needs if n != "run"]


_STEPS: list[Step] = []


def step(stage: str, name: str, needs: tuple[str, ...] = (), cell: int | None = None):
    """Register a section; see the module docstring. ``cell``: its cell in aifs_laplacian_entrophy.ipynb."""

    def deco(func):
        full = tuple(n if n == "run" or "." in n else f"{stage}.{n}" for n in needs)
        known = {s.key for s in _STEPS}
        missing = [n for n in full if n != "run" and n not in known]
        if missing:
            raise ValueError(f"{stage}.{name} needs {missing}, which are not registered before it")
        params = list(inspect.signature(func).parameters)
        expected = ["out"] + [n.split(".")[-1] for n in full]
        if params != expected:
            raise TypeError(f"{stage}.{name}: parameters {params} do not match needs {expected}")
        doc = inspect.getdoc(func) or ""
        _STEPS.append(Step(stage, name, func, full, len(_STEPS), cell, doc.split("\n", 1)[0].strip()))
        return func

    return deco


def all_steps() -> list[Step]:
    """The converted steps, in run order."""
    for mod in STAGE_MODULES:
        importlib.import_module(f"aifs_lens.steps.{mod}")
    return list(_STEPS)


def to_numpy(v):
    """A tensor as a numpy array (float32, CPU); anything else unchanged."""
    try:
        import torch

        if isinstance(v, torch.Tensor):
            return v.detach().float().cpu().numpy()
    except ImportError:
        pass
    return v


def select(steps: list[Step], stages=None, names=None) -> list[Step]:
    """The chosen steps plus every step they need, in run order.

    ``stages`` and ``names`` are both optional; with neither, all steps.
    ``names`` match a step's ``name`` or ``stage.name``.
    """
    by_key = {s.key: s for s in steps}
    if not stages and not names:
        return list(steps)
    chosen = {s.key for s in steps
              if (stages and s.stage in stages) or (names and (s.name in names or s.key in names))}
    unknown = set(names or ()) - {s.name for s in steps} - set(by_key)
    if unknown:
        raise ValueError(f"unknown steps: {', '.join(sorted(unknown))}")
    todo = list(chosen)
    while todo:
        for dep in by_key[todo.pop()].needs:
            if dep != "run" and dep not in chosen:
                chosen.add(dep)
                todo.append(dep)
    return [s for s in steps if s.key in chosen]
