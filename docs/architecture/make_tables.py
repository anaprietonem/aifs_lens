"""Write the metrics table (from docs/METRICS.md) and the shape tables of each block (from facts.json) as Markdown.

    python docs/architecture/make_tables.py docs/architecture/single_1.1
writes metrics_table.md and shapes.md into that folder. Light: runs anywhere (no model is loaded).
"""

from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "..", "METRICS.md")


def metrics_table() -> str:
    """Every table row of METRICS.md in one table, with its section. METRICS.md stays the only source."""
    rows, section = [], ""
    for line in open(METRICS, encoding="utf-8"):
        m = re.match(r"## \d+\.\s*(.+)", line)
        if m:
            section = m.group(1).strip()
            continue
        if not line.startswith("|") or set(line.strip()) <= set("|-: "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] in ("Metric", "Test", "Readout"):          # header rows
            continue
        name, formula, rest = cells[0], cells[1] if len(cells) > 1 else "", " ".join(cells[2:])
        rows.append(f"| {section} | {name} | {formula} | {rest} |")
    head = ["# Metrics", "", "All the metrics of the repo (from docs/METRICS.md; edit that file, not this one).", "",
            "| Section | Metric | Formula | Values / code |", "|---|---|---|---|"]
    return "\n".join(head + rows) + "\n"


def shapes_tables(f: dict) -> str:
    """One table per block: term | formula | shape | input | role, with the numbers of the model."""
    nd, nh = f["data_grid"]["nodes"], f["latent_grid"]["nodes"]
    gd, gh = f["data_grid"]["name"], f["latent_grid"]["name"]
    D, T, V = f["latent_dim"], f["input_times"], f["input_variables"]
    Ad, Ah = f["node_attributes"].get("data", "A_d"), f["node_attributes"].get("hidden", "A_h")
    cols = f"{T}·{V} + {Ad}" if isinstance(Ad, int) else f"{T}·{V} + A_d"
    ncols = T * V + Ad if isinstance(Ad, int) else cols
    enc, pro, dec = f["encoder"], f["processor"], f["decoder"]
    K = 2 * pro["window"] + 1 if pro.get("window") else "K"

    def n(x):
        return f"{x:,}".replace(",", " ") if isinstance(x, int) else str(x)

    def table(title, rows):
        out = [f"### {title}", "", "| Term | Formula | Shape | Input | Role |", "|---|---|---|---|---|"]
        out += [f"| {a} | {b} | `[{c}]` | {d} | {e} |" for a, b, c, d, e in rows]
        return "\n".join(out)

    def mapper(name, m, src, dst, n_src, n_dst, src_in, dst_in, out_role):
        H, dh, E = m["heads"], m["head_dim"], m["edges"]["total"]
        k = m["edges"]
        per = f"{k['min']}-{k['max']}, mean {k['mean']}" if k["min"] != k["max"] else str(k["min"])
        return table(f"{name} ({src} → {dst}): {H} heads × {dh}, {per} edges per {dst} node", [
            ("source state $x_j$", "embedding of the source input", f"{n(n_src)}, {D}", src_in, "keys and values"),
            ("destination state $y_i$", "embedding of the destination input", f"{n(n_dst)}, {D}", dst_in, "queries, self term"),
            ("edge term $e_{ij}$", "embedding of edge length, direction"
             + (f" and {m['trainable_edge_dim']} learned numbers" if m.get("trainable_edge_dim") else ""),
             f"{n(E)}, {D}", "graph", "added to keys and values"),
            ("query, key, value", "$q_i = W_Q y_i$, $k_j = W_K x_j$, $v_j = W_V x_j$",
             f"nodes, {H}, {dh}", "states", "per head"),
            ("weight $a_{ij}$", r"$\mathrm{softmax}_j(q_i \cdot (k_j + e_{ij}) / \sqrt{d_h})$", f"{n(E)}, {H}",
             "q, k, e", "how much $i$ reads $j$; $\\sum_j a_{ij} = 1$"),
            ("message $m_i$", r"$\sum_j a_{ij}(v_j + e_{ij})$", f"{n(n_dst)}, {H}, {dh}", "a, v, e", "what each head sends"),
            ("self term $r_i$", "$W_S y_i$", f"{n(n_dst)}, {D}", "y", "the node's own part"),
            ("projection $P$", "all heads together", f"{D}, {D}", "m + r", "attention update $P(m_i + r_i)$"),
            ("output", "$y_i + P(m_i + r_i)$ + MLP", f"{n(n_dst)}, {D}", "update", out_role),
        ])

    parts = [f"# Shapes of {f['name']}", "",
             f"Grids: data {gd} ({n(nd)} points), latent {gh} ({n(nh)} nodes). Latent width {D}. "
             f"Input: {T} times × {V} variables + {Ad} node attributes = {n(ncols)} columns. "
             f"Output: {f['output_variables']} variables ({f['prognostic_variables']} prognostic, "
             f"{f['diagnostic_variables']} diagnostic). Made from facts.json of {f['ckpt']}.", ""]
    parts.append(mapper("Table 1: Encoder", enc, gd, gh, nd, nh, f"{gd} input [{cols}]", f"{gh} node attributes [{Ah}]",
                        "latent state lat0, to the processor"))
    parts.append("")
    parts.append(table(f"Table 2: Processor ({gh} → {gh}): {pro['layers']} layers, {pro['heads']} heads × "
                       f"{pro['head_dim']}, window {n(K)} nodes", [
        ("state $x$", "lat0, then after each layer", f"{n(nh)}, {D}", "encoder", "the latent state"),
        ("query, key, value", "$W_Q, W_K, W_V$ of LayerNorm($x$)", f"{n(nh)}, {pro['heads']}, {pro['head_dim']}", "x",
         "per head"),
        ("weight $a_{ij}$", r"$\mathrm{softmax}_j(q_i \cdot k_j / \sqrt{d_h})$ over the window",
         f"{n(nh)}, {pro['heads']}, {n(K)}", "q, k", "no edges, no edge term"),
        ("head output $z_i$", r"$\sum_j a_{ij} v_j$", f"{n(nh)}, {pro['heads']}, {pro['head_dim']}", "a, v",
         "what each head sends"),
        ("$W_O$", "all heads together", f"{D}, {D}", "z", "attention update"),
        ("MLP", f"{D} → {pro.get('mlp_hidden')} → {D}", f"{n(nh)}, {D}", "x", "MLP update"),
        ("update $u$", "attention update + MLP update", f"{n(nh)}, {D}", "x", "$x \\leftarrow x + u$, each layer"),
        ("processor output", "lat0 + all updates", f"{n(nh)}, {D}", "x", "to the decoder"),
    ]))
    parts.append("")
    parts.append(mapper("Table 3: Decoder", dec, gh, gd, nh, nd, "processor output", f"{gd} input [{cols}] (point input)",
                        "block output, to the output layer"))
    parts.append("")
    parts.append(table("Table 4: Output", [
        ("decoder output $y$", "output layer of the block output", f"{n(nd)}, {f['output_variables']}", "decoder",
         "the predicted change (prognostic) or value (diagnostic)"),
        ("forecast $F$", "$y + x_T$ for the prognostic variables", f"{n(nd)}, {f['output_variables']}", "y, input at T",
         "the forecast at T + 6 h"),
    ]))
    return "\n".join(parts) + "\n"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit(__doc__)
    folder = argv[0]
    f = json.load(open(os.path.join(folder, "facts.json")))
    for name, text in (("metrics_table.md", metrics_table()), ("shapes.md", shapes_tables(f))):
        path = os.path.join(folder, name)
        open(path, "w", encoding="utf-8").write(text)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
