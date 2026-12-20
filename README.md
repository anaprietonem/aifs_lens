# aifs_lens

![version](https://img.shields.io/badge/version-0.1.0-blue) ![status](https://img.shields.io/badge/status-experimental-orange)

Diagnostics of the attention heads in the AIFS mappers (encoder and decoder). The code makes the figures and numbers
of the blog *Part 1 - Can we chop attention heads?*: where each head looks, what it reads and writes, what drives it,
its effect on the forecast, and what it writes into the latent space.

The code supports two models:

| `AIFS_JLENS_MODEL` | Model | anemoi-models |
|---|---|---|
| `single` (default) | AIFS Single 1.1 (`ecmwf/aifs-single-1.1`) | 0.5.0 |
| `ens` | AIFS-ENS v1 (`aifs-ens-crps-1.0`) | 0.6.0 |

The steps and their methods are the same for both models. Only the model loading is different.

## How the code works

```
run_diagnostics.py          entry point (works from a checkout, no install needed)
src/aifs_jlens/
  models/                   one adapter for each model
    __init__.py               LoadedModel, adapter selection by AIFS_JLENS_MODEL
    single.py                 AIFS Single 1.1
    ens.py                    AIFS-ENS v1 (wraps the model so that it has the AIFS 1.1 API)
    loader.py, versions.py    load a checkpoint; check the anemoi-models version
  steps/                    the analysis, as steps
    capture.py                model, graphs, inputs of the date, attention weights, chunked decoder
    encoder.py                encoder steps
    decoder.py                decoder steps
    forecast.py               forecasts with heads removed or weights replaced (+6 h and 5-day rollouts)
    mappers.py                the measures that the encoder and the decoder share (one method for both)
    hooks.py, metrics.py, mapper_paths.py   helpers of the steps
  plotting/                 figures; replot of figures from saved plot data
  run/                      command line, step runner, HTML report
  utils/sht.py              spherical-harmonic transform for the spectra (see below)
  data.py                   download of the ECMWF open-data analyses
```

1. **Steps.** Each analysis is a function with the decorator `@step(stage, name, needs=...)`. `needs` lists the
   results of other steps that the function reads. The four stages run in this order: `capture`, `encoder`,
   `decoder`, `forecast`.
2. **Runner.** For each date, the runner finds the steps that you selected and the steps that they need, and runs
   them in order. It keeps each result in memory for the next steps. If a step fails, the runner records the error and
   continues with the steps that do not need it.
3. **Model adapter.** `capture.model` calls `load(run)` of the selected adapter. The adapter gives a model with
   the AIFS 1.1 API, so that all the later steps are the same for each model. `capture.decoder_chunked` calls
   `check_forecast(...)` of the adapter. For AIFS-ENS, this check compares the rebuilt +6 h forecast with the real model.
   The run stops if they are different.
4. **Outputs.** Each date gets a folder `<out>/<YYYYMMDDHH>/` with `results/<stage>/` (figures `*.png`, saved plot data
   `*.plotdata.pkl`, numbers `*.json`), `manifest.json` (the status of each step), logs and an HTML report.
   `<out>/index.html` links the reports of all dates.
5. **Replot.** A figure is drawn from its saved plot data. To change only how a figure looks, use `replot`. The model
   does not run again.

### Why there is a copy of the SHT

Each checkpoint loads only with its own version of anemoi-models (0.5.0 or 0.6.0). These versions have no
spherical-harmonic transform. `utils/sht.py` is an unchanged copy of `spectral_helpers.py` from anemoi-models 0.19.0.
It is used only for the energy spectra of the forecast tests.

## Installation

Use one Python environment for each model, because each checkpoint needs its own anemoi-models version.

```bash
python -m venv venv-single && source venv-single/bin/activate
pip install -r requirements.txt                       # anemoi-models 0.5.0
python -m aifs_jlens.models.versions                  # check that the installed version can load the checkpoint
```

For AIFS-ENS, make a second environment with `anemoi-models==0.6.0`. Put the checkpoint at
`<data dir>/hf-cache/aifs-ens/aifs-ens-crps-1.0.ckpt`, or give it with `--ckpt`. The ENS adapter also needs the AIFS
Single 1.1 checkpoint in `<data dir>/hf-cache/hub` (run the single model once). It uses the normalisation of this
checkpoint to read the stored analyses.

## How to run

All the runs need a GPU. The data directory keeps the checkpoints, the downloaded analyses and (by default) the runs.
Give it with `--data-dir` or with the environment variable `DATA_DIR`.

```bash
export DATA_DIR=/path/to/data

# all steps, two dates (each date in its own process)
python run_diagnostics.py run --dates 2024-12-06T00 2025-10-27T12 --subprocess

# only some stages or steps (the steps that they need also run)
python run_diagnostics.py run --dates 2025-10-27T12 --stages encoder
python run_diagnostics.py run --dates 2025-10-27T12 --steps forecast_test

# a range of dates, every 24 h
python run_diagnostics.py run --from 2025-01-01T00 --to 2025-01-10T00 --every 24

# AIFS-ENS v1 (in the ENS environment), results in a separate folder
AIFS_JLENS_MODEL=ens python run_diagnostics.py run --dates 2025-10-27T12 --out $DATA_DIR/runs_ens_v1
```

Other commands (CPU only):

```bash
python run_diagnostics.py list -v                                    # the steps and what each needs
python run_diagnostics.py report --out $DATA_DIR/runs                # write the HTML reports again
python run_diagnostics.py replot --out $DATA_DIR/runs --list         # the figures that replot can draw
python run_diagnostics.py replot --out $DATA_DIR/runs --dates 2025-10-27T12 --figs forecast_heads_removed
```

`aifs-diagnostics ...` and `python -m aifs_jlens.run ...` are the same command when the package is installed.

### On a Slurm cluster

The repository has no job scripts, because they contain the paths and accounts of one machine. A minimal job script:

```bash
#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=10:00:00
source /path/to/venv-single/bin/activate
export DATA_DIR=/path/to/data
cd "$SLURM_SUBMIT_DIR"
python -u run_diagnostics.py run --dates "$@" --subprocess
```

All the steps take about 60–70 minutes for one date on one GPU.

## Tests

```bash
pytest tests
```

The tests run all the steps with a small fake model (`tests/fake_aifs.py`) and compare the results with the stored
reference values in `tests/data/`.

## Documentation

- `docs/METRICS.md`: the formula and the meaning of each metric.
- `docs/*.png`: the diagrams of the model, the attention and the update (made by `docs/draw_*.py`).
