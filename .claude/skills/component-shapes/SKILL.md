---
name: component-shapes
description: Make the shape tables of each architecture block (encoder, processor, decoder, output) for one AIFS checkpoint. Use when the user asks for the shapes, terms or dimensions of the model blocks.
---

# Shape tables of the blocks of one model

## Steps

1. If `docs/architecture/<folder>/facts.json` does not exist, make it (loads the checkpoint):
   ```
   python docs/architecture/model_facts.py --ckpt <file.ckpt> --name "<model name>" --out docs/architecture/<folder>
   ```
2. Write the tables (no model is loaded):
   ```
   python docs/architecture/make_shapes_table.py docs/architecture/<folder>
   ```
   Output: `<folder>/shapes.md` with Table 1 Encoder, Table 2 Processor, Table 3 Decoder, Table 4 Output.
   Columns: term | formula | shape | input | role.

## Rules

- All numbers come from `facts.json`. To add a term, add a row in `shapes_tables()` of `make_shapes_table.py`, and
  take its numbers from `facts.json` (add them to `model_facts.py` first if they are not there).
- Use the same term names as the code and `docs/METRICS.md` (for example "message", "self term", "skip").
- Check after a run: the shapes agree with `facts.json` (nodes, variables, latent size, heads × head size = latent
  size, processor window K = 2 · window + 1).
- Same steps for a new architecture: check that `model_facts.py` finds the blocks, then check each row.

Known gap: the encoder input of AIFS-ENS can have more columns than 2 · variables + node attributes (noise input).
