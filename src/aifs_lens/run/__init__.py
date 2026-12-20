"""AIFS attention diagnostics as a script: aifs_laplacian_entrophy.ipynb without the notebook.

Each section of the report is a function with explicit inputs (its
``@step`` lists the results it needs); the runner runs the sections of one
date and the report module writes the HTML report of each date
(``index_standalone.html``) and an index over the dates.

  run/pipeline.py       how a section declares its inputs (``@step``), and ``Output``
  run/runner.py         runs the sections of one date (logs, manifest, figures)
  run/report.py         the HTML report of a date and the index over the dates
  run/cli.py            the command line (``aifs-diagnostics``)
  models/               the model adapters (AIFS_JLENS_MODEL = single or ens)
  steps/capture.py      the model, the graphs, the encoder inputs, the encoder attention,
                        the processor pass and the decoder attention, the chunked decoder
  steps/encoder.py      the encoder sections
  steps/decoder.py      the decoder sections
  steps/forecast.py     the forecast with mapper heads removed or weights replaced (6 hours and 5-day rollouts)
  steps/metrics.py      entropy, hub share, target distance, Dirichlet energy
  steps/hooks.py        patches that read or change the attention for one forward pass
  plotting/plots.py     maps and heat maps shared by the sections

::

    aifs-diagnostics run --dates 2026-10-07T00 2026-10-08T00
    aifs-diagnostics run --dates 2026-10-07T00 --stages encoder decoder
    aifs-diagnostics list -v
"""
