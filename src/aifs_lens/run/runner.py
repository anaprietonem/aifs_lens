"""Run the diagnostics steps for one date.

The steps (``pipeline.all_steps()``) run in order; each gets the results
of the steps it needs. For each step the runner

  - gives it its stage folder ``<run>/results/<stage>/``, where the step
    saves its figures and tables;
  - writes what the step prints to ``<run>/logs/<stage>.<name>.log`` (and
    to the terminal);
  - records the files the step wrote, its run time, and ``ok`` / ``failed``
    (with the traceback) / ``skipped`` (a step it needs did not succeed);
  - closes the figures and frees GPU memory.

All of it goes to ``<run>/manifest.json``, which :mod:`.report` turns into
the HTML report. The manifest is written after every step, so a run that
stops half way still gives a report of the steps done. A run of only some
steps keeps the entries of the other steps from earlier runs of the date.

Run layout::

    runs/20261007T00/
        manifest.json
        index_standalone.html
        logs/encoder.head_measures.log
        results/encoder/encoder_head_profile.png
        results/encoder/head_measures.csv
        ...
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import gc
import json
import os
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from aifs_lens.run import pipeline  # noqa: E402

VALID_HOURS = (0, 6, 12, 18)


def parse_date(text: str) -> _dt.datetime:
    """``2026-10-07T00``, ``2026-10-07 06``, ``20261007T12``, ``2026100718`` or ``2026-10-07`` (00 UTC)."""
    t = text.strip().replace(" ", "T").replace("-", "").replace(":", "").upper()
    t = t.rstrip("Z")
    for fmt in ("%Y%m%dT%H", "%Y%m%dT%H%M", "%Y%m%d%H", "%Y%m%d"):
        try:
            d = _dt.datetime.strptime(t, fmt)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"cannot read the date {text!r} (use e.g. 2026-10-07T00)")
    if d.hour not in VALID_HOURS or d.minute:
        raise ValueError(f"{text!r}: the analysis time must be 00, 06, 12 or 18 UTC")
    return d


def run_id(d: _dt.datetime) -> str:
    return f"{d:%Y%m%dT%H}"


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()  # the step logs are followed while the step runs
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _files(root: Path) -> dict[str, float]:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): p.stat().st_mtime for p in root.rglob("*") if p.is_file()}


def _free_memory():
    plt.close("all")
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "not installed"


def run_date(
    date: _dt.datetime,
    out_dir: str | Path,
    *,
    cache_dir: str | Path,
    stages=None,
    steps=None,
    options: dict | None = None,
    expose: dict | None = None,
) -> Path:
    """Run the selected steps (and the steps they need) for one date; return the run directory.

    ``expose``: a dict that receives the results (``"values"``: step key ->
    result), for tests.
    """
    run_dir = Path(out_dir) / run_id(date)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results = run_dir / "results"
    options = options or {}

    chosen = pipeline.select(pipeline.all_steps(), stages=stages, names=steps)
    checks: dict = {}
    manifest = {
        "run_id": run_id(date),
        "snapshot_time": f"{date:%Y-%m-%dT%H:%M}",
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "finished": None,
        "checkpoint": None,
        "versions": {d: _version(d) for d in ("anemoi-models", "torch", "aifs-jlens")},
        "options": options,
        "selected": {"stages": list(stages or []), "steps": list(steps or [])},
        "checks": checks,
        "steps": [],
    }
    manifest_path = run_dir / "manifest.json"
    # A run of some steps keeps the entries (and checks) of the steps it does not run.
    earlier: dict = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            earlier = {e["key"]: e for e in old.get("steps", [])}
            checks.update(old.get("checks", {}))
        except (ValueError, KeyError):
            pass

    def save_manifest():
        now = {e["key"]: e for e in manifest["steps"]}
        merged = [now.get(s.key) or earlier[s.key] for s in pipeline.all_steps() if s.key in now or s.key in earlier]
        manifest_path.write_text(json.dumps({**manifest, "steps": merged}, indent=1, default=str), encoding="utf-8")

    values: dict = {"run": pipeline.RunInfo(run_id(date), f"{date:%Y%m%d}", f"{date:%H}00", cache_dir, dict(options))}
    if expose is not None:
        expose["values"] = values
    status: dict[str, str] = {}
    print(f"[{run_id(date)}] {len(chosen)} steps -> {run_dir}", flush=True)

    for i, step in enumerate(chosen, 1):
        entry = {
            "key": step.key, "stage": step.stage, "name": step.name,
            "order": step.cell if step.cell is not None else step.order,
            "description": step.description, "status": None, "seconds": None,
            "log": f"logs/{step.key}.log", "files": [], "error": None,
        }
        manifest["steps"].append(entry)
        missing = [k for k in step.requires if status.get(k) != "ok"]
        if missing:
            entry["status"] = "skipped"
            entry["error"] = "needs " + ", ".join(missing)
            status[step.key] = "skipped"
            print(f"[{i}/{len(chosen)}] {step.key}: skipped, {entry['error']}", flush=True)
            save_manifest()
            continue

        stage_dir = results / step.stage
        before = _files(results)
        print(f"[{i}/{len(chosen)}] {step.key} ...", flush=True)
        t0 = time.time()
        with open(run_dir / entry["log"], "w", encoding="utf-8") as log, \
                contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            try:
                kwargs = {n.split(".")[-1]: values[n] for n in step.needs}
                values[step.key] = step.func(pipeline.Output(stage_dir, checks), **kwargs)
                entry["status"] = "ok"
            except Exception:
                entry["status"] = "failed"
                entry["error"] = traceback.format_exc()
                print(entry["error"])
        entry["seconds"] = round(time.time() - t0, 1)
        after = _files(results)
        entry["files"] = sorted(f"results/{p}" for p, m in after.items() if before.get(p) != m)
        status[step.key] = entry["status"]
        model = values.get("capture.model")
        if manifest["checkpoint"] is None and model is not None:
            manifest["checkpoint"] = os.path.basename(str(model.ckpt))
        print(f"    {entry['status']} in {entry['seconds']} s", flush=True)
        _free_memory()
        save_manifest()

    manifest["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
    save_manifest()
    return run_dir
