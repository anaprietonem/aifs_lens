"""Utilities for building a corpus of weather snapshots for Jacobian fitting.

A "snapshot" is a single atmospheric state (one timestamp) saved as a ``.pt``
file.  The file must contain the model inputs as the model saw them in
training: every input variable present (also the computed forcings: position,
date, time of day, insolation), on the model's data grid, and scaled with the
method the checkpoint stores for each variable (not all variables use
zero-mean / unit-variance).

.. note::
   **AIFS v1.0 was trained on ECMWF operational IFS analysis (HRES), not ERA5.**
   Always use ECMWF open-data (``step=0`` analysis + ``step=6`` forecast as
   a 6-hourly proxy) rather than ERA5 reanalysis for meaningful Jacobian results.

Typical workflow
----------------
1. Call :func:`download_real_snapshot` to obtain a real operational analysis
   state — this is the recommended path for producing meaningful Jacobian plots.
2. Or load an anemoi-datasets ``ZarrDataset`` built from operational data and
   call :func:`save_snapshot` directly for each timestamp.
3. Pass the list of paths to :func:`snapshot_corpus` to get the ``prompts``
   argument for ``jlens.fit``.

Snapshot format
---------------
Each ``.pt`` file is a plain ``dict``::

    {
        "data":      Tensor[1, T, 1, N_data, V],   # normalised inputs
        "target":    Tensor[1, 1, 1, N_data, n_vars],  # normalised targets (optional)
        "timestamp": str,                            # ISO-8601 for documentation
        "format_version": int,                       # see SNAPSHOT_FORMAT_VERSION
    }

``data`` must already be normalised.
"""

from __future__ import annotations

import numpy as np
import datetime as _dt
import os
from pathlib import Path
from typing import Optional

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# AIFS v1.0 variable lists  (must match what the model was trained with)
# ---------------------------------------------------------------------------

#: Surface parameters (12 fields).
AIFS_PARAM_SFC: list[str] = [
    "10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw", "lsm", "z", "slor", "sdor",
]

#: Surface parameters that do not change with time. The open data holds some
#: of them only at step 0 of a run (``sdor``, ``slor`` and the surface ``z``
#: are not in the step-6 file), so a later step takes them from step 0.
AIFS_STATIC_SFC: tuple[str, ...] = ("lsm", "z", "slor", "sdor")

#: Soil parameters (2 variables × 2 levels = 4 fields).
AIFS_PARAM_SOIL: list[str] = ["vsw", "sot"]
AIFS_SOIL_LEVELS: list[int] = [1, 2]

#: Pressure-level parameters (6 variables × 13 levels = 78 fields).
#: ``gh`` (geopotential height) is downloaded then converted to ``z``
#: (geopotential, J kg⁻¹) by multiplying by 9.80665.
AIFS_PARAM_PL: list[str] = ["gh", "t", "u", "v", "w", "q"]
AIFS_LEVELS_PL: list[int] = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]

#: earthkit-data source name for ECMWF operational open data.
_OPENDATA_SOURCE = "ecmwf-open-data"
#: Servers of the same open data (byte-identical files), tried in order: ECMWF
#: keeps only the last few days; the Google Cloud, Azure (Planetary Computer, a
#: free token the client gets itself) and AWS copies keep the older dates too.
#: Google misses some 06/18Z files (Jan 2025); AWS throttles the many byte-range
#: requests ("503 Slow Down", retries of 120 s), so it is the last one.
OPENDATA_SERVERS = ("ecmwf", "google", "azure", "aws")

#: Input variables that no archive holds: anemoi-datasets makes them from the
#: grid coordinates and the valid date with earthkit-data's "forcings" source.
#: :func:`download_real_snapshot` calls the same source.
COMPUTED_FORCINGS: tuple[str, ...] = (
    "cos_latitude", "cos_longitude", "sin_latitude", "sin_longitude",
    "cos_julian_day", "cos_local_time", "sin_julian_day", "sin_local_time",
    "insolation",
)

#: Version of the snapshot content written by :func:`download_real_snapshot`.
#:
#: 1 (files with no ``format_version`` key): WRONG inputs — fields placed 180
#:   degrees away in longitude, the computed forcings filled with a constant,
#:   and every variable scaled with mean/std. Do not use these files.
#: 2: fields on the model grid, computed forcings present, each variable
#:   scaled with the multiplier and offset stored in the checkpoint.
#:   The two input states were the analysis and the 6-hour forecast of one
#:   run, which is not what the model takes.
#: 3: as 2, but the two input states are two analyses, 6 hours apart.
SNAPSHOT_FORMAT_VERSION = 3


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save_snapshot(
    data: Tensor,
    path: str,
    *,
    target: Tensor | None = None,
    timestamp: str = "",
    format_version: int = SNAPSHOT_FORMAT_VERSION,
) -> None:
    """Save a normalised weather state to disk as a snapshot file.

    Args:
        data: ``[1, T, 1, N_data, V]`` normalised input tensor.
        path: Output file path (should end in ``.pt``).
        target: Optional ``[1, 1, 1, N_data, n_vars]`` normalised output tensor.
        timestamp: ISO-8601 timestamp string for documentation.
        format_version: Content version, see :data:`SNAPSHOT_FORMAT_VERSION`.
    """
    payload: dict = {"data": data, "timestamp": timestamp, "format_version": format_version}
    if target is not None:
        payload["target"] = target
    # Written in pieces, each flushed to disk, to a temporary name that is then
    # renamed: an interrupted or failed save (e.g. the volume quota reached, which
    # cut ~450 MB writes at 192-256 MB) never leaves a broken file under the real
    # name, and an error shows at the piece that fails.
    import io

    buf = io.BytesIO()
    torch.save(payload, buf)
    view = buf.getbuffer()
    tmp = f"{path}.part"
    with open(tmp, "wb") as f:
        for i in range(0, len(view), 32 << 20):
            f.write(view[i:i + (32 << 20)])
            f.flush()
            os.fsync(f.fileno())
    del view
    os.replace(tmp, path)


def snapshot_is_current(path: str) -> bool:
    """True if ``path`` is a snapshot with the current content version.

    Files written before the version key existed have wrong inputs (see
    :data:`SNAPSHOT_FORMAT_VERSION`) and must be downloaded again.
    """
    if not Path(path).is_file():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return isinstance(payload, dict) and payload.get("format_version", 1) >= SNAPSHOT_FORMAT_VERSION


def snapshot_corpus(
    snapshot_dir: str,
    n_max: int | None = None,
    *,
    pattern: str = "*.pt",
) -> list[str]:
    """Return a sorted list of snapshot file paths for Jacobian fitting.

    Args:
        snapshot_dir: Directory containing ``.pt`` snapshot files.
        n_max: If set, return at most this many paths (useful for quick tests).
        pattern: Glob pattern used to find files (default ``"*.pt"``).

    Returns:
        List of absolute path strings, sorted lexicographically.
    """
    paths = sorted(Path(snapshot_dir).glob(pattern))
    if n_max is not None:
        paths = paths[:n_max]
    return [str(p) for p in paths]


def download_real_snapshot(
    output_path: str,
    *,
    date: str | None = None,
    time: str = "0000",
    ckpt_path: Optional[str] = None,
    verbose: bool = True,
    single_time: bool = False,
    member: int | None = None,
) -> str:
    """Download a real ECMWF operational analysis snapshot and save it.

    Downloads two operational IFS analyses, 6 hours apart (``T - 6 h`` and
    ``T``), from ECMWF's free open-data server, as the ECMWF reference
    notebook for AIFS does, moves them to the model's longitude origin,
    regrids from 0.25 ° to N320, adds the computed forcings (position, date,
    time of day, insolation) with the same earthkit-data "forcings" source
    that anemoi-datasets uses, and scales each variable with the multiplier
    and offset stored in the AIFS checkpoint.

    .. important::
       AIFS was trained on ECMWF operational IFS analysis (HRES), **not**
       ERA5.  The two input states are both analyses: ``step=0`` of the run
       at ``T - 6 h`` and ``step=0`` of the run at ``T``.

    ECMWF open-data availability
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    The archive is accessible from roughly **June 2023** onwards.  For the
    most recent data use ``date=None`` (defaults to yesterday), or pass an
    explicit ``date`` string no older than ~2 years.

    Valid run times are ``'0000'``, ``'0600'``, ``'1200'`` and ``'1800'``.

    Args:
        output_path: Where to write the ``.pt`` file.
        date: Date of the last input state ``T`` as ``YYYYMMDD``.  Defaults
            to yesterday's date.
        time: Time of ``T`` as ``HHMM`` — ``"0000"``, ``"0600"``, ``"1200"``
            or ``"1800"``.
        ckpt_path: Path to the AIFS ``.ckpt`` file.  Required: the scaling of
            each variable, the list of input variables, and the grid
            coordinates are read from it.
        verbose: Print progress messages (default ``True``).
        single_time: Only the analysis at ``T``, for verifying a forecast
            (not a model input): the file holds the one time step (T=1).

    Returns:
        The resolved ``output_path`` string.

    Example::

        from aifs_lens.data import download_real_snapshot
        snap = download_real_snapshot(
            "/tmp/aifs_snap.pt",
            ckpt_path="/path/to/aifs-single-mse-1.0.ckpt",
        )
    """
    import gc
    import subprocess
    import sys
    import numpy as np

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    # Default: yesterday (open data always has yesterday's analyses)
    if date is None:
        date = (_dt.datetime.utcnow() - _dt.timedelta(days=1)).strftime("%Y%m%d")

    target_dt = _dt.datetime.strptime(f"{date}{time}", "%Y%m%d%H%M")

    # The model takes two analyses, 6 hours apart: T - 6 h and T. The open
    # data has a run each 6 hours (00Z, 06Z, 12Z, 18Z), and step 0 of a run
    # is its analysis.
    if target_dt.hour not in (0, 6, 12, 18) or target_dt.minute != 0:
        raise ValueError(
            f"time='{time}' is not a run time of the ECMWF open data. "
            "Pass '0000', '0600', '1200' or '1800'."
        )
    prev_dt = target_dt - _dt.timedelta(hours=6)

    _log(f"Downloading IFS analyses for {prev_dt:%Y-%m-%d %HZ} and {target_dt:%Y-%m-%d %HZ}")
    _log("Source: ECMWF open data (step 0 of two runs, 6 hours apart)")

    # ── Install data tools if absent ──────────────────────────────────
    # package name on PyPI -> name to import (they differ: "a-b" is "a.b")
    for pkg, module in (
        ("ecmwf-opendata", "ecmwf.opendata"),
        ("earthkit-data", "earthkit.data"),
        ("earthkit-regrid", "earthkit.regrid"),
    ):
        try:
            __import__(module)
        except ImportError:
            _log(f"  pip install {pkg} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

    import earthkit.data as ekd
    import earthkit.regrid as ekr

    # ── Load normalisation statistics from checkpoint ──────────────────
    if ckpt_path is None:
        raise ValueError("ckpt_path is required to read normalisation statistics.")

    from aifs_lens.models.loader import _StubPickle
    _log("Loading normalisation statistics from checkpoint ...")
    _raw = torch.load(
        ckpt_path, map_location="cpu", pickle_module=_StubPickle, weights_only=False
    )
    # Scaling. The checkpoint's input normaliser holds one multiplier and one
    # offset per variable (normalised = raw * mul + add). They already encode
    # the method of each variable ("mean-std", "std", "max", "none", ...), so
    # using them cannot disagree with what the model was trained on.
    aifs_scale = input_scale(_raw)

    # Data-grid coordinates of the model, in degrees, in the model's node
    # order. The computed forcings are made on exactly these points.
    _model = _raw.model
    _latlon = np.degrees(_model._graph_data[_model._graph_name_data].x.cpu().numpy().astype(np.float64))
    grid_lat, grid_lon = _latlon[:, 0], _latlon[:, 1]

    # The encoder's emb_nodes_src expects only the model INPUT variables
    # (di.data.input), NOT all 115 variables in name_to_index.
    # data.input contains the integer indices (into the full N_vars space)
    # of the prognostic + some diagnostic variables the model actually reads.
    # data.input is a TensorIndex; .full gives the underlying integer tensor of indices.
    _inp = _raw.data_indices.data.input
    _inp_tensor = getattr(_inp, "full", None)
    if _inp_tensor is None:
        # Fallback: try accessing the attribute named 'full' via dict or direct attribute
        _inp_tensor = vars(_inp).get("full", None) or getattr(_inp, "_full", None)
    if _inp_tensor is None:
        _log("  [warn] could not read data.input indices — using all variables")
        data_input_idx: set[int] = set(n2i.values())
    else:
        data_input_idx: set[int] = set(int(x) for x in _inp_tensor.flatten())
    # Ordered variable list: only model inputs, sorted by their stats-array index.
    # This matches what the encoder's emb_nodes_src weight was trained for.
    var_order: list[str] = sorted(
        [name for name, idx in n2i.items() if idx in data_input_idx],
        key=lambda k: n2i[k],
    )

    del _raw
    gc.collect()

    _log(f"  {len(var_order)} variables found in checkpoint (name_to_index)")

    # ── Rename maps (GRIB shortName → AIFS variable name) ─────────────
    # These renames match what the HF AIFS v1.0 notebook does:
    #   • geopotential height (m) → geopotential z (J kg⁻¹): key gh_NNN → z_NNN
    #   • soil temperature: sot_1/sot_2 → stl1/stl2
    #   • soil water:       vsw_1/vsw_2 → swvl1/swvl2
    _SOIL_RENAME: dict[str, str] = {
        "vsw_1": "swvl1", "vsw_2": "swvl2",
        "sot_1": "stl1",  "sot_2": "stl2",
    }

    def to_n320(f) -> np.ndarray:
        """One 0.25-degree open-data field → the model's N320 grid.

        earthkit-regrid takes the input array as a north-to-south grid whose
        first column is longitude 0. The open data starts at 180 W, so the
        columns are rolled by half the row first (as the ECMWF reference
        notebook for AIFS does). Without the roll every field lands 180
        degrees away from its place.
        """
        values = f.to_numpy()
        lat_first = float(f.metadata("latitudeOfFirstGridPointInDegrees"))
        lon_first = float(f.metadata("longitudeOfFirstGridPointInDegrees")) % 360.0
        if values.shape != (721, 1440) or abs(lat_first - 90.0) > 1e-6:
            raise RuntimeError(
                f"unexpected open-data grid: shape {values.shape}, first latitude {lat_first} "
                "(expected a 0.25-degree grid, 721 x 1440, north to south)."
            )
        if abs(lon_first - 180.0) < 1e-6:
            values = np.roll(values, -values.shape[1] // 2, axis=1)
        elif abs(lon_first) > 1e-6:
            raise RuntimeError(f"unexpected first longitude of the open data: {lon_first}")
        return ekr.interpolate(values, {"grid": (0.25, 0.25)}, {"grid": "N320"}).flatten()

    def computed_forcings(valid_time: _dt.datetime, names: list[str]) -> dict[str, np.ndarray]:
        """The forcings that are functions of position and date, made by
        earthkit-data's "forcings" source on the model's own grid points —
        the call anemoi-datasets makes when it builds a training dataset."""
        if not names:
            return {}
        from anemoi.transform.grids.unstructured import UnstructuredGridFieldList

        template = UnstructuredGridFieldList.from_values(latitudes=grid_lat, longitudes=grid_lon)
        out = {}
        for f in ekd.from_source("forcings", template, date=[valid_time], param=names):
            out[f.metadata("param")] = f.to_numpy().astype(np.float32).ravel()
        return out

    # ── Download the analysis (step 0) of the run at each input time ──
    # Note: ecmwf-opendata does not accept type="an"; step=0 of the fc
    # stream IS the analysis field.
    def fetch(run_dt: _dt.datetime, static_from: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        errors = []
        for server in OPENDATA_SERVERS:
            try:
                return fetch_from(server, run_dt, static_from)
            except Exception as e:  # not on this server (e.g. 404 for an old date): the next one
                errors.append(f"{server}: {str(e).splitlines()[0][:200]}")
                _log(f"  not on the '{server}' server ({errors[-1]})")
        raise RuntimeError(f"{run_dt:%Y-%m-%d %HZ} analysis on none of {OPENDATA_SERVERS}: " + "; ".join(errors))

    def fetch_from(server: str, run_dt: _dt.datetime, static_from: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
        step = 0
        label = f"{run_dt:%Y-%m-%d %HZ} analysis"
        _log(f"  Fetching {label} from the '{server}' server ...")
        base = dict(date=run_dt.strftime("%Y%m%d"),
                    time=run_dt.hour,
                    step=step,
                    source=server)
        if member is not None:            # IFS ensemble perturbed analysis (step 0 of member `member`)
            base.update(stream="enfo", type="pf", number=member)
            label += f" (IFS ENS member {member})"
        fields: dict[str, np.ndarray] = {}

        def put(key: str, f) -> None:
            # Two fields with one name mean that the request matched more
            # than was meant (the second one would silently replace the first).
            if key in fields:
                raise RuntimeError(f"the open data returned more than one field for '{key}' for {label}.")
            fields[key] = to_n320(f)

        # levtype="sfc" is necessary: "z" exists as surface geopotential
        # (the orography, which the model input needs) and also on pressure
        # levels. Without it the request returns all of them under one name.
        for f in ekd.from_source(_OPENDATA_SOURCE, **base, param=AIFS_PARAM_SFC, levtype="sfc"):
            if f.metadata("levtype") != "sfc":
                continue
            put(f.metadata("shortName"), f)
        # Static fields that this run's file does not hold: the same
        # fields from the other run (they do not change with time).
        if static_from is not None:
            for name in AIFS_STATIC_SFC:
                if name not in fields and name in static_from:
                    fields[name] = static_from[name]

        for f in ekd.from_source(_OPENDATA_SOURCE, **base,
                                  param=AIFS_PARAM_SOIL, levelist=AIFS_SOIL_LEVELS):
            raw_key = f"{f.metadata('shortName')}_{f.metadata('level')}"
            key = _SOIL_RENAME.get(raw_key, raw_key)
            put(key, f)

        for f in ekd.from_source(_OPENDATA_SOURCE, **base,
                                  param=AIFS_PARAM_PL, levelist=AIFS_LEVELS_PL):
            sname = f.metadata("shortName")
            level = f.metadata("level")
            arr = to_n320(f)
            if sname == "gh":
                arr = arr * 9.80665  # geopotential height (m) → geopotential (J kg⁻¹)
                key = f"z_{level}"   # AIFS uses z_NNN, not gh_NNN
            else:
                key = f"{sname}_{level}"
            if key in fields:
                raise RuntimeError(f"the open data returned more than one field for '{key}' for {label}.")
            fields[key] = arr

        return fields

    if member is not None:
        # the ENS files have no constant fields (z, sdor, slor): take them from the oper analysis at T
        _m = member; member = None
        _oper = fetch(target_dt)
        static_oper = {k: _oper[k] for k in AIFS_STATIC_SFC if k in _oper}; del _oper
        member = _m
        f_t0 = fetch(target_dt, static_from=static_oper)
    else:
        static_oper = None
        f_t0  = fetch(target_dt)                    # analysis at T
    if single_time:
        # Only the analysis at T (to verify a forecast; not a model input): one
        # time step is stored; f_tm6 only stands in for the checks below.
        prev_dt = target_dt
        f_tm6 = dict(f_t0)
    else:
        f_tm6 = fetch(prev_dt, static_from=static_oper or f_t0)    # analysis at T - 6 h

    # ── Computed forcings, at the valid time of each input step ────────
    forcing_names = [k for k in var_order if k in COMPUTED_FORCINGS]
    N = next(iter(f_tm6.values())).size
    if N != grid_lat.size:
        raise RuntimeError(
            f"the regridded fields have {N:,} points but the model's data grid has {grid_lat.size:,}."
        )
    _log(f"  Computing {len(forcing_names)} forcings from the grid and the date ...")
    f_tm6.update(computed_forcings(prev_dt, forcing_names))
    f_t0.update(computed_forcings(target_dt, forcing_names))

    # ── Assemble and scale ─────────────────────────────────────────────
    _log(f"  Assembling {len(var_order)} variables over {N:,} grid points ...")

    # Every input variable must be present. A missing variable is an error:
    # a constant in its place gives the model an input it never saw.
    missing = sorted({k for fields in (f_tm6, f_t0) for k in var_order if k not in fields})
    if missing:
        raise RuntimeError(
            f"{len(missing)} model input variable(s) are not in the open data and are not "
            f"computed forcings: {missing}"
        )

    def normalise_fields(fields: dict[str, np.ndarray]) -> Tensor:
        rows = []
        for k in var_order:
            mul, add = aifs_scale[k]
            rows.append((fields[k].astype(np.float64) * mul + add).astype(np.float32))
        return torch.tensor(np.stack(rows, axis=-1), dtype=torch.float32)  # [N, V]

    xt_t0  = normalise_fields(f_t0)
    # [1, T=2, 1, N, V]; with single_time [1, T=1, 1, N, V] (readers take the last T)
    steps = [xt_t0] if single_time else [normalise_fields(f_tm6), xt_t0]
    x_snap = torch.stack(steps, dim=0).unsqueeze(0).unsqueeze(2)
    ts_str  = target_dt.strftime("%Y-%m-%dT%H:%M")

    save_snapshot(x_snap, output_path, timestamp=ts_str)

    _log(f"\n✓ Snapshot saved to {output_path}")
    _log(f"  source    : ECMWF operational IFS open data")
    _log(f"  states    : analysis {prev_dt:%Y-%m-%d %HZ} + analysis {target_dt:%Y-%m-%d %HZ}")
    _log(f"  timestamp : {ts_str}Z  (the last input state)")
    _log(f"  shape     : {list(x_snap.shape)}  (1, T={x_snap.shape[1]}, 1, N_data={N:,}, V={len(var_order)})")
    _log(f"  finite    : {x_snap.isfinite().all().item()}")
    _log(f"  mean/std  : {x_snap.mean().item():.3f} / {x_snap.std().item():.3f}")
    return output_path


def input_scale(raw) -> dict[str, tuple[float, float]]:
    """The input normaliser of a loaded checkpoint: {variable: (mul, add)}, normalised = raw * mul + add."""
    n2i: dict[str, int] = getattr(raw.data_indices, "name_to_index", {})
    norm = next((m for m in raw.pre_processors.modules() if type(m).__name__ == "InputNormalizer"), None)
    if norm is None or not hasattr(norm, "_norm_mul") or not hasattr(norm, "_norm_add"):
        raise RuntimeError("Could not find the input normaliser (with _norm_mul / _norm_add) in the "
                           "checkpoint's pre_processors.")
    mul = norm._norm_mul.detach().cpu().numpy().astype(np.float64)
    add = norm._norm_add.detach().cpu().numpy().astype(np.float64)
    return {name: (float(mul[i]), float(add[i])) for name, i in n2i.items()}
