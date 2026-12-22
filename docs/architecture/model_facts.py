"""Read the architecture facts of an AIFS checkpoint and write them to a JSON file.

The diagrams (draw_*_diagram.py) and the tables (make_tables.py) are made from this file, so they hold the numbers of
the given model, not numbers written in by hand. Heavy (loads the checkpoint): run it in a Slurm job, not on a login node.

    python docs/architecture/model_facts.py --ckpt <file.ckpt> --name "AIFS Single 1.1" --out docs/architecture/single_1.1
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

GRIDS = {542080: "N320", 40320: "O96", 10944: "O48", 6599680: "N1280", 2140702: "O1280"}   # number of points -> name


def grid_name(n: int) -> str:
    return GRIDS.get(int(n), f"{int(n):,} points")


def _get(obj, *names, default=None):
    """The first of the attributes ``names`` (dotted paths) that exists on obj."""
    for name in names:
        o = obj
        try:
            for part in name.split("."):
                o = getattr(o, part)
            return o
        except AttributeError:
            continue
    return default


def edges_per_node(g, edge_type, n_dst):
    """min, mean and max number of edges that end at each destination node."""
    dst = np.asarray(g[edge_type].edge_index[1])
    c = np.bincount(dst, minlength=n_dst)
    return dict(min=int(c.min()), mean=round(float(c.mean()), 1), max=int(c.max()), total=int(c.sum()))


def mapper_facts(mapper, g, edge_type, n_dst):
    blk = _get(mapper, "proc")
    heads = int(_get(blk, "num_heads", "conv.heads", default=0) or 0)
    hidden = int(_get(mapper, "hidden_dim", "proc.out_channels", default=0) or 0)
    edge_dim = None
    ea = _get(mapper, "trainable.trainable")
    if ea is not None:
        edge_dim = int(ea.shape[-1])
    return dict(heads=heads, hidden_dim=hidden, head_dim=hidden // heads if heads else None,
                edges=edges_per_node(g, edge_type, n_dst), edge_attributes=sorted(g[edge_type].keys()),
                trainable_edge_dim=edge_dim)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--name", required=True, help='model name for titles, e.g. "AIFS Single 1.1"')
    p.add_argument("--out", required=True, help="folder for facts.json (and later the diagrams and tables)")
    a = p.parse_args(argv)

    from aifs_lens.models.loader import load_aifs_checkpoint
    import torch

    net = load_aifs_checkpoint(a.ckpt, map_location="cpu", dtype=torch.float32, warn_stubs=False)
    g = net._graph_data
    nd, nh = net._graph_name_data, net._graph_name_hidden
    n_data, n_hidden = int(g[nd].num_nodes), int(g[nh].num_nodes)
    et_enc = next(et for et in g.edge_types if et[0] == nd and et[2] == nh)
    et_dec = next(et for et in g.edge_types if et[0] == nh and et[2] == nd)

    proc = net.processor
    blocks = [proc.proc[c].blocks[b] for c in range(proc.num_chunks) for b in range(proc.chunk_size)]
    att = blocks[0].attention
    d = int(_get(proc, "num_channels", default=0))
    p_heads = int(_get(att, "num_heads", default=0))
    window = _get(att, "window_size")
    mlp_hidden = None
    lin = [m for m in blocks[0].mlp.modules() if isinstance(m, torch.nn.Linear)]
    if lin:
        mlp_hidden = int(lin[0].out_features)

    di = net.data_indices
    n_in = len(di.data.input.full) if hasattr(di.data.input, "full") else None
    out_names = di.model.output.name_to_index
    prog = [n for n, i in out_names.items() if i in set(int(j) for j in net._internal_output_idx)]
    try:
        node_attr = {k: int(net.node_attributes(k, batch_size=1).shape[-1]) for k in (nd, nh)}
    except Exception:                                    # older models keep the attributes elsewhere
        node_attr = {}

    facts = dict(
        name=a.name, ckpt=os.path.basename(a.ckpt),
        data_grid=dict(name=grid_name(n_data), nodes=n_data), latent_grid=dict(name=grid_name(n_hidden), nodes=n_hidden),
        input_variables=n_in, output_variables=len(out_names), prognostic_variables=len(prog),
        diagnostic_variables=len(out_names) - len(prog), input_times=int(_get(net, "multi_step", default=2) or 2),
        node_attributes=node_attr, latent_dim=d,
        encoder=mapper_facts(net.encoder, g, et_enc, n_hidden),
        processor=dict(layers=len(blocks), heads=p_heads, head_dim=d // p_heads if p_heads else None,
                       window=int(window) if window is not None else None, mlp_hidden=mlp_hidden,
                       kind=type(blocks[0]).__name__),
        decoder=mapper_facts(net.decoder, g, et_dec, n_data),
    )
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "facts.json")
    with open(path, "w") as f:
        json.dump(facts, f, indent=2)
    print(json.dumps(facts, indent=2))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
