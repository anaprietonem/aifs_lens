---
name: metrics-table
description: Keep the metrics of the repo documented and make the single metrics table (docs/metrics_table.md) from docs/METRICS.md. Use when a metric is added or changed in the code, or when the user asks for the table of metrics.
---

# The metrics table of the repo

The metrics belong to the repo, not to one model. `docs/METRICS.md` is the only source.
`docs/metrics_table.md` is made from it: never edit that file by hand.

## Steps

1. When the code adds or changes a metric (in `src/aifs_lens/steps/` or `src/aifs_lens/plotting/`), add or change its
   row in the correct section of `docs/METRICS.md`: `| Metric | Formula | Values |`. The formula must be the one the
   code computes (read the code), with the code file named in the section.
2. Make the table (no model is loaded):
   ```
   python docs/architecture/make_metrics_table.py
   ```
   Output: `docs/metrics_table.md` (section | metric | formula | values).
3. Check: each metric that a figure or step shows is in the table, with the same name as in the figure.

## Rules

- One definition for one metric. The same metric for the encoder, decoder and each model uses the same row.
- Table header rows must start with `Metric`, `Test` or `Readout`. Sections must be `## <number>. <title>`.
  Otherwise `make_metrics_table.py` does not read them.
- Say the units and what the value 1 (or 0) means.
