---
name: architecture-diagram
description: Draw the architecture diagrams (whole model, attention of a mapper and processor block, update part of the mappers) for one AIFS checkpoint. Use when the user asks for an architecture or model diagram, or for diagrams of a new model.
---

# Architecture diagrams of one model

Files: `docs/architecture/`. Each model has a folder, for example `single_1.1/` or `ens_1.0/`.

## Steps

1. If `<folder>/facts.json` does not exist, make it (this loads the checkpoint; use the Python environment that loads
   that model, see `src/aifs_lens/models/`):
   ```
   python docs/architecture/model_facts.py --ckpt <file.ckpt> --name "<model name>" --out docs/architecture/<folder>
   ```
2. Draw:
   ```
   cd docs/architecture
   for s in model attention update; do python draw_${s}_diagram.py <folder>; done
   ```
   Output: `<folder>/model_diagram.png`, `attention_diagram.png`, `encoder_update_diagram.png`, `decoder_update_diagram.png`.
3. Open each PNG and compare its numbers with `facts.json`: grids, nodes, variables, input columns, node attributes,
   heads, head size (the score divisor is √head size), edges per node, layers, window.

## Rules

- All numbers come from `facts.json` through `facts_common.py`. Never write a number of a model in a draw script.
  For a new number: add it to `model_facts.py`, then to `facts_common.py`, then use the short name in the f-string.
- Text that is true for one model only must depend on `facts.json` (for example "learned edge numbers" only when
  `trainable_edge_dim` is set).
- The diagrams show the architecture only. Do not add study results (hubs, groups of layers).
- Keep the figure style: text of 11 pt or more, the same box colours for each block.

## A new architecture

1. Add a model adapter in `src/aifs_lens/models/` if the steps do not load the model yet.
2. Run `model_facts.py`. If it cannot find the processor blocks, heads or window, change `model_facts.py`
   (window is null when the processor has no sliding window).
3. If a block works differently (for example a graph-transformer processor, or q/k normalisation), change the
   box text of that block with a condition on `facts.json`, not a second copy of the script.

Known gaps: the diagrams do not show the q/k normalisation of AIFS-ENS, or extra encoder input columns (noise).
