---
name: architecture-docs
description: Make the architecture diagrams, the metrics table and the block-shape tables for one AIFS checkpoint (single, ENS, or a new one). Use when the user asks for architecture diagrams, a table of the repo metrics, or the shapes of the encoder, processor and decoder.
---

# Architecture docs for one model

All files are in `docs/architecture/`. Each model has its own folder, for example `single_1.1/` or `ens_1.0/`.
The numbers come only from `facts.json`. Do not type numbers by hand.

## 1. Read the facts from the checkpoint (Slurm job, not the login node)

Use the venv that loads the checkpoint (as for the steps, see `src/aifs_lens/models/`):
- single: `/path/to/home/venv/.venv`
- ENS: `/path/to/home/venv/aifsens1`

```
PYTHONPATH=src <venv>/bin/python docs/architecture/model_facts.py --ckpt <path.ckpt> --name "AIFS Single 1.1" --out docs/architecture/single_1.1
```
This writes `<folder>/facts.json`: the grids, nodes, variables, node attributes, latent size D,
the heads and head size of each block, the edge counts, the processor layers, window and MLP size.

## 2. Tables

```
python docs/architecture/make_tables.py docs/architecture/<folder>
```
- `metrics_table.md`: every table row of `docs/METRICS.md` in one table. METRICS.md is the source.
  When you add a metric, change METRICS.md first, then run this command again.
- `shapes.md`: Tables 1-4 (encoder, processor, decoder, output). The columns are term | formula | shape | input | role.

## 3. Diagrams (matplotlib, in a short Slurm job)

```
cd docs/architecture
for s in model attention update; do python draw_${s}_diagram.py <folder>; done
```
The scripts write `model_diagram.png`, `attention_diagram.png` and `update_diagram.png` into `<folder>`.
`facts_common.py` reads `facts.json` and gives the short names (GD, GH, D, EH, EDH, PL, K, ...).
To show a new number, add it to `model_facts.py` and `facts_common.py`. Do not write it as a fixed number in a draw script.

## 4. Check before you report

- Open each PNG and compare the numbers with `facts.json` (heads, head size, √head size, edges, layers, window).
- Text that only applies to one model must come from `facts.json`, for example learned edge numbers when `trainable_edge_dim` is null.
- Do not put study results (hubs, groups of layers) on these diagrams. They show the architecture only.
- New architecture (for example a graph-transformer processor): first add an adapter in `src/aifs_lens/models/`,
  then check that `model_facts.py` finds the processor blocks, heads and window (window is null when there is none).
- Known gap: ENS normalises q and k (qk_norm). The diagrams do not show this yet.
- Known gap: the ENS encoder input can have more columns than 2·V + A (noise input). This is not checked.
- Give the full path of every file that was written.

Blog text is not part of this repo. A blog appendix can copy `metrics_table.md` and `shapes.md`.
