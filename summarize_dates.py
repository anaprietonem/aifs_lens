"""Figures over all the dates of a run folder: the main results, one line or box per date (CPU only).

Reads what the steps saved in each date folder (tables, .json, .npz) and writes the figures to
<runs>/summary/, with summary.txt (the medians and ranges over the dates). A figure whose files are
missing is left out with a message.

Usage: python -I summarize_dates.py --data-dir DIR        (or set DATA_DIR); the runs are in DIR/runs
"""

import argparse
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)   # medians of all-nan columns
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR"), help="Data directory (default: $DATA_DIR).")
args = ap.parse_args()
if not args.data_dir:
    ap.error("set the data directory with --data-dir or the DATA_DIR environment variable")
RUNS = os.path.join(args.data_dir, "runs")
OUT = os.path.join(RUNS, "summary")
os.makedirs(OUT, exist_ok=True)
DATES = sorted(d for d in os.listdir(RUNS) if re.fullmatch(r"20\d{6}T\d\d", d))
LOG = []


def say(text=""):
    print(text, flush=True)
    LOG.append(text)


def res(date, block, name):
    return os.path.join(RUNS, date, "results", block, name)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=110, bbox_inches="tight")
    plt.close(fig)
    say(f"  -> {name}")


def med_range(a):
    a = np.asarray(a, dtype=float)
    return f"{np.nanmedian(a):.3f} [{np.nanmin(a):.3f}-{np.nanmax(a):.3f}]"


def figure(func):
    """Run one figure; a missing file or an error leaves only that figure out."""
    try:
        func()
    except Exception as exc:                                   # noqa: BLE001
        say(f"  {func.__name__}: not made ({type(exc).__name__}: {str(exc)[:160]})")
    return func


say(f"{len(DATES)} dates: {', '.join(DATES)}")


@figure
def processor_layers_6h():
    say("\n6-hour forecast, each processor layer changed: error ratio = skill / skill of the unchanged model")
    kinds = (("attention skipped", "processor: layer {} attention skipped"), ("layer skipped", "processor: layer {} skipped"),
             ("MLP skipped", "processor: layer {} MLP skipped"))
    vals = {k: [] for k, _ in kinds}
    for d in DATES:
        eff = json.load(open(res(d, "forecast", "forecast_effects.json")))["effects"]
        ref = eff["normal forecast (no change)"]["skill"]
        for k, fmt in kinds:
            vals[k].append([eff.get(fmt.format(l), {}).get("skill", np.nan) / ref for l in range(16)])
    fig, ax = plt.subplots(figsize=(13, 6))
    for (k, _), col in zip(kinds, ("C0", "C1", "C2")):
        v = np.array(vals[k])
        ax.plot(range(16), np.nanmedian(v, 0), marker="o", color=col, lw=2, label=f"{k} (median of the dates)")
        ax.fill_between(range(16), np.nanmin(v, 0), np.nanmax(v, 0), color=col, alpha=0.2)
        say(f"  {k:18s} " + " ".join(f"L{l}:{np.nanmedian(v[:, l]):.2f}" for l in range(16)))
    ax.axhline(1, color="k", lw=1); ax.set_yscale("log"); ax.set_xticks(range(16)); ax.grid(alpha=0.3)
    ax.set_xlabel("processor layer", fontsize=13); ax.set_ylabel("error ratio (1: no effect)", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_title(f"6-hour forecast with one processor layer changed: median and range of {len(DATES)} dates",
                 fontsize=14, fontweight="bold")
    save(fig, "processor_layers_6h.png")


@figure
def update_size():
    say("\nAttention and MLP update of each processor layer (update / state), part the same along each ring")
    t = pd.concat([pd.read_csv(res(d, "processor", "processor_update_size_layers.csv")).assign(date=d) for d in DATES])
    h = pd.concat([pd.read_csv(res(d, "processor", "processor_update_size_heads.csv")).assign(date=d) for d in DATES])
    fig, axes = plt.subplots(1, 3, figsize=(26, 6.5), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for col, lab, c in (("attention_update", "attention", "C0"), ("mlp_update", "MLP", "C1")):
        g = t.groupby("layer")[col]
        axes[0].plot(g.median().index, g.median(), marker="o", color=c, lw=2, label=lab)
        axes[0].fill_between(g.median().index, g.min(), g.max(), color=c, alpha=0.2)
        say(f"  {lab:9s} update: " + " ".join(f"L{l}:{v:.3f}" for l, v in g.median().items()))
    for col, lab, c in (("attention_same_along_ring", "attention", "C0"), ("mlp_same_along_ring", "MLP", "C1")):
        g = t.groupby("layer")[col]
        axes[1].plot(g.median().index, g.median(), marker="o", color=c, lw=2, label=lab)
        axes[1].fill_between(g.median().index, g.min(), g.max(), color=c, alpha=0.2)
        say(f"  {lab:9s} same along the ring: " + " ".join(f"L{l}:{v:.2f}" for l, v in g.median().items()))
    axes[0].set_yscale("log"); axes[0].set_title("Size of the update / the state", fontsize=14, fontweight="bold")
    axes[1].set_title("Part of the update that is the same along each ring (1: bands)", fontsize=14, fontweight="bold")
    for ax in axes[:2]:
        ax.set_xticks(range(16)); ax.set_xlabel("processor layer", fontsize=13); ax.grid(alpha=0.3); ax.legend(fontsize=11)
    m = h.groupby(["layer", "head"])["size_of_layer_update"].median().unstack().values
    im = axes[2].imshow(m, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=1)
    for r in range(m.shape[0]):
        for c in range(m.shape[1]):
            axes[2].text(c, r, f"{m[r, c]:.2f}", ha="center", va="center", fontsize=6.5, color="w" if m[r, c] < 0.6 else "k")
    axes[2].set_xticks(range(16)); axes[2].set_yticks(range(16)); axes[2].set_xlabel("head", fontsize=13)
    axes[2].set_ylabel("layer", fontsize=13)
    axes[2].set_title("Each head's output / the layer's update (median of the dates)", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=axes[2], shrink=0.85)
    fig.suptitle(f"Processor updates: median and range of {len(DATES)} dates", fontsize=16, fontweight="bold")
    save(fig, "processor_update_size.png")


def error_ratios():
    """The 5-day error ratios of all dates, one row per date, change and lead time. The rolled-out heads are not
    the same on every date (forecast._removable_heads: the 2 heads of each block with the smallest 6-hour effect),
    so they are named by their rank: the 1st is the one with the random control (and, in the decoder, the
    first-step-only run)."""
    rows = []
    for d in DATES:
        t = pd.read_csv(res(d, "forecast", "forecast_medium_range_error_ratio.csv")).assign(date=d)
        names = set(t["change"])
        rank = {}
        for block in ("encoder", "decoder", "processor"):
            heads = sorted({m.group(1) for n in names for m in [re.fullmatch(rf"{block}: head ([\d.]+) removed", n)] if m})
            first = [h for h in heads if f"{block}: head {h} random, same size" in names]
            for h in heads:
                rank[(block, h)] = "1st" if h in first else "2nd"

        def rename(n):
            m = re.fullmatch(r"(encoder|decoder|processor): head ([\d.]+) (removed|random, same size)(.*)", n)
            if not m or (m.group(1), m.group(2)) not in rank:
                return n
            what = "random change of the same size" if m.group(3).startswith("random") else "removed"
            return f"{m.group(1)}: {rank[(m.group(1), m.group(2))]} head, {what}{m.group(4)}"
        t["change"] = t["change"].map(rename)
        rows.append(t)
    return pd.concat(rows)


TABLE_LEADS = (6, 24, 48, 72, 120)


def ratio_table(t, names, title, fname):
    """median [min-max] over the dates at TABLE_LEADS, as a Markdown table and a CSV."""
    lines = [f"### {title}", "", "| change | " + " | ".join(f"+{l} h" for l in TABLE_LEADS) + " | dates |",
             "|---|" + "---|" * (len(TABLE_LEADS) + 1)]
    csv = []
    for n in names:
        g = t[t["change"] == n]
        if g.empty:
            continue
        cells = []
        for l in TABLE_LEADS:
            v = g[g["lead_h"] == l]["error_ratio"].to_numpy()
            cells.append(f"{np.median(v):.2f} [{v.min():.2f}-{v.max():.2f}]" if len(v) else "-")
            if len(v):
                csv.append({"change": n, "lead_h": l, "median": np.median(v), "min": v.min(), "max": v.max(), "dates": len(v)})
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {g['date'].nunique()} |")
    with open(os.path.join(OUT, fname + ".md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    pd.DataFrame(csv).to_csv(os.path.join(OUT, fname + ".csv"), index=False)
    say("\n".join(lines))
    say(f"  -> {fname}.md, {fname}.csv")


def ratio_panel(ax, t, lines, title):
    """One line per change (median over the dates) and a band (min-max); lines: (change, label, colour, style)."""
    for n, lab, col, ls in lines:
        g = t[t["change"] == n].groupby("lead_h")["error_ratio"]
        if not len(g):
            continue
        ax.plot(g.median().index, g.median(), marker="o", ms=4, ls=ls, color=col, lw=2, label=lab)
        ax.fill_between(g.median().index, g.min(), g.max(), color=col, alpha=0.12)
    ax.axhline(1, color="k", lw=1); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    ax.set_xticks(TABLE_LEADS); ax.tick_params(labelsize=12)
    ax.set_xlabel("lead time (h)", fontsize=13); ax.set_ylabel("error ratio (1: no effect)", fontsize=13)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)


HEAD_NOTE = ("heads: on each date the 2 heads with the smallest 6-hour effect (they differ by date; 1st: the smaller); "
             "dashed: a random change of the same size; dotted: the change in the first step only")


@figure
def mapper_heads():
    t = error_ratios()
    enc = [("encoder: 1st head, removed", "1st head removed", "C0", "-"),
           ("encoder: 1st head, random change of the same size", "1st head: random change, same size", "C0", "--"),
           ("encoder: 2nd head, removed", "2nd head removed", "C1", "-"),
           ("N320 learned numbers removed (encoder input)", "N320 learned numbers removed (encoder input)", "C2", "-"),
           ("O96 learned numbers removed", "O96 learned numbers removed", "C3", "-")]
    dec = [("decoder: 1st head, removed", "1st head removed", "C0", "-"),
           ("decoder: 1st head, random change of the same size", "1st head: random change, same size", "C0", "--"),
           ("decoder: 1st head, removed (first step only)", "1st head removed, first step only", "C0", ":"),
           ("decoder: 2nd head, removed", "2nd head removed", "C1", "-"),
           ("N320 learned numbers removed (decoder input)", "N320 learned numbers removed (decoder input)", "C2", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    ratio_panel(axes[0], t, enc, "encoder")
    ratio_panel(axes[1], t, dec, "decoder")
    fig.suptitle(f"5-day rollouts, error against the analysis with the change / without it: median and range of "
                 f"{len(DATES)} dates\n{HEAD_NOTE}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "medium_range_mapper_heads.png")
    ratio_table(t, [n for n, *_ in enc] + [n for n, *_ in dec],
                f"Encoder and decoder: error ratio, median [min-max] of {len(DATES)} dates", "error_ratio_mappers")


@figure
def processor_table():
    t = error_ratios()
    names = sorted(n for n in t["change"].unique() if n.startswith("processor"))
    order = lambda n: (0 if ": layer " in n else 1 if ": layers" in n else 2, n)                    # noqa: E731
    ratio_table(t, sorted(names, key=order), f"Processor: error ratio, median [min-max] of {len(DATES)} dates",
                "error_ratio_processor")


@figure
def medium_range():
    t = error_ratios()
    say("\n5-day error ratio (error with the change / without it), median and range of the dates")
    mapper = lambda b: [(f"{b}: equal weights", "equal weights", "C0", "-"),                        # noqa: E731
                        (f"{b}: distance-only weights", "distance-only weights", "C1", "-"),
                        (f"{b}: position-only weights", "position-only weights", "C2", "-"),
                        (f"{b}: 1st head, removed", "1st head removed", "C3", "-"),
                        (f"{b}: 1st head, random change of the same size", "1st head: random, same size", "C3", "--"),
                        (f"{b}: 2nd head, removed", "2nd head removed", "C4", "-"),
                        (f"N320 learned numbers removed ({b} input)", f"N320 learned numbers removed", "C5", "-")]
    enc = mapper("encoder") + [("O96 learned numbers removed", "O96 learned numbers removed", "C6", "-")]
    dec = mapper("decoder") + [("decoder: 1st head, removed (first step only)", "1st head removed, first step only", "C3", ":")]
    lay = []
    for k, l in enumerate((1, 10, 11, 13, 15)):
        lay += [(f"processor: layer {l} skipped", f"layer {l} skipped", f"C{k}", "-"),
                (f"processor: layer {l} attention skipped", f"layer {l} attention skipped", f"C{k}", "--"),
                (f"processor: layer {l} MLP skipped", f"layer {l} MLP skipped", f"C{k}", ":")]
    lay += [("processor: layers 9-11 skipped", "layers 9-11 skipped", "C5", "-"),
            ("processor: layers 9-11 attention skipped", "layers 9-11 attention skipped", "C5", "--")]
    oth = [("processor: 1st head, removed", "1st head removed", "C0", "-"),
           ("processor: 1st head, random change of the same size", "1st head: random, same size", "C0", "--"),
           ("processor: 2nd head, removed", "2nd head removed", "C1", "-"),
           ("processor: 77 heads of layers 9-13 (all but 12.15, 13.0, 13.7) removed", "77 heads of layers 9-13 removed",
            "C2", "-"),
           ("processor: 77 heads of layers 9-13 (all but 12.15, 13.0, 13.7) random, same size",
            "77 heads: random, same size", "C2", "--"),
           ("processor: ring steps of the attention update smoothed (layers 8-11)", "ring steps smoothed (layers 8-11)",
            "C3", "-")]
    fig, axes = plt.subplots(2, 2, figsize=(22, 20))
    for ax, lines, title in ((axes[0, 0], enc, "encoder"), (axes[0, 1], dec, "decoder (local path off: ~1000, left out)"),
                             (axes[1, 0], lay, "processor layers (solid: whole layer, dashed: attention, dotted: MLP)"),
                             (axes[1, 1], oth, "processor heads and other changes")):
        ratio_panel(ax, t, lines, title)
    fig.suptitle(f"5-day rollouts, error ratio: median and range of {len(DATES)} dates (the O96 stripe cases: "
                 f"o96_numbers)\n{HEAD_NOTE}", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "medium_range_error_ratio.png")


@figure
def spectra():
    say("\nz_500 power / the analysis at t+120 h, median of the dates (processor changes and the unchanged model)")
    data = [np.load(res(d, "forecast", "forecast_medium_range_spectra.npz")) for d in DATES]
    edges = data[0]["l_edges"]
    mids = np.sqrt(edges[1:] * edges[:-1])
    names = sorted({str(n) for f in data for n in f["names"]})
    fig, axes = plt.subplots(1, 2, figsize=(22, 7))
    for ax, lead in zip(axes, (24, 120)):
        for k, n in enumerate([n for n in names if n == "normal" or n.startswith("processor: layer")]):
            rows = []
            for f in data:
                nl = [str(x) for x in f["names"]]
                if n in nl and lead in list(f["leads"]):
                    rows.append(f["ratio_to_analysis"][nl.index(n), list(f["leads"]).index(lead)])
            if rows:
                ax.plot(mids, np.nanmedian(rows, 0), color="k" if n == "normal" else f"C{k % 10}",
                        lw=2.5 if n == "normal" else 1.2, label="unchanged model" if n == "normal" else n.split(": ", 1)[1])
        ax.axhline(1, color="k", lw=0.6); ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3)
        ax.set_xlabel("total wave number l", fontsize=13); ax.set_ylabel("power / power of the analysis", fontsize=13)
        ax.set_title(f"z_500 at t+{lead} h", fontsize=15, fontweight="bold"); ax.legend(fontsize=7, ncol=2)
    fig.suptitle(f"Spectra of the rollouts with a processor layer changed: median of {len(DATES)} dates",
                 fontsize=15, fontweight="bold")
    save(fig, "medium_range_spectra.png")


@figure
def fixed_weights():
    say("\nProcessor attention weights fixed by place (weather test): error ratio at 6 h")
    t = pd.concat([pd.read_csv(res(d, "forecast", "processor_fixed_weights.csv")).assign(date=d) for d in DATES])
    fig, ax = plt.subplots(figsize=(13, 6))
    for col, lab, c in (("fixed_weights_error_ratio", "attention weights fixed by place", "C0"),
                        ("attention_skipped_error_ratio", "attention skipped", "C1")):
        g = t.groupby("layer")[col]
        ax.plot(g.median().index, g.median(), marker="o", color=c, lw=2, label=lab)
        ax.fill_between(g.median().index, g.min(), g.max(), color=c, alpha=0.2)
        say(f"  {lab:34s} " + " ".join(f"L{l}:{v:.2f}" for l, v in g.median().items()))
    ax.axhline(1, color="k", lw=1); ax.set_yscale("log"); ax.set_xticks(range(16)); ax.grid(alpha=0.3)
    ax.legend(fontsize=11); ax.set_xlabel("processor layer", fontsize=13); ax.set_ylabel("error ratio (1: no effect)", fontsize=13)
    ax.set_title(f"Does the weather set the processor's attention weights? (1: no); {len(DATES)} dates",
                 fontsize=14, fontweight="bold")
    save(fig, "processor_fixed_weights.png")


@figure
def sensitivity():
    say("\nSensitivity (gradients): hubs, and the same probe points on different dates")
    data = {d: np.load(res(d, "processor", "processor_sensitivity.npz")) for d in DATES}
    f0 = data[DATES[0]]
    layers_a, layers_b, probes = list(f0["influence_layers"]), list(f0["probe_layers"]), [str(p) for p in f0["probe_names"]]
    say("  A. hubs / other nodes (influence), and corr(weight received, influence), median [range] of the dates")
    for i, l in enumerate(layers_a):
        rat, cor = [], []
        for f in data.values():
            w, inf = f["weight_max"][i], f["influence"][i]
            hub = w > 10
            rat.append(np.median(inf[hub]) / np.median(inf[~hub]) if hub.any() else np.nan)
            cor.append(pd.Series(w).corr(pd.Series(inf), method="spearman"))
        say(f"    block {l:2d}: hubs/others {med_range(rat)}   corr {med_range(cor)}")
    # the same probe point and block on two dates: correlation of the attention rows, and of the sensitivity rows
    sim_a = np.full((len(layers_b), len(probes)), np.nan)
    sim_s = np.full_like(sim_a, np.nan)
    for i in range(len(layers_b)):
        for j in range(len(probes)):
            ra = [data[d]["probe_att"][i, j] for d in DATES]
            rs = [data[d]["probe_sens"][i, j] for d in DATES]
            ca, cs = [], []
            for a in range(len(DATES)):
                for b in range(a + 1, len(DATES)):
                    ok = np.isfinite(rs[a]) & np.isfinite(rs[b])
                    ca.append(np.corrcoef(ra[a][ok], ra[b][ok])[0, 1])
                    cs.append(np.corrcoef(rs[a][ok], rs[b][ok])[0, 1])
            sim_a[i, j], sim_s[i, j] = np.nanmedian(ca), np.nanmedian(cs)
    say("  B. the same probe point on two dates: correlation of the rows (1: the same every day: geometry)")
    for i, l in enumerate(layers_b):
        say(f"    block {l:2d}: attention " + " ".join(f"{p}:{sim_a[i, j]:.2f}" for j, p in enumerate(probes))
            + "   sensitivity " + " ".join(f"{p}:{sim_s[i, j]:.2f}" for j, p in enumerate(probes)))
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5))
    for ax, m, title in ((axes[0], sim_a, "attention rows"), (axes[1], sim_s, "sensitivity rows")):
        im = ax.imshow(m, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="w" if m[i, j] < 0.6 else "k")
        ax.set_xticks(range(len(probes))); ax.set_xticklabels(probes); ax.set_yticks(range(len(layers_b)))
        ax.set_yticklabels([f"block {l}" for l in layers_b])
        ax.set_title(f"{title}: correlation between two dates (median of the pairs)", fontsize=13, fontweight="bold")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("The same probe point on different dates (1: the same every day: geometry; low: the weather)",
                 fontsize=15, fontweight="bold")
    save(fig, "processor_sensitivity_dates.png")


@figure
def lstsq():
    say("\nReadout of each processor state, translated with a map fitted on the other dates")
    t = pd.concat([pd.read_csv(res(d, "forecast", "lstsq_readout.csv")).assign(date=d) for d in DATES
                   if os.path.exists(res(d, "forecast", "lstsq_readout.csv"))])
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.5))
    for ax, k in zip(axes, ("gap", "skill", "corr")):
        for m, c in zip(("direct", "translated", "translated per band"), ("C0", "C1", "C2")):
            g = t[t["method"] == m].groupby("source")[k]
            ax.plot(g.median().index, g.median(), marker="o", color=c, lw=2, label=m)
            ax.fill_between(g.median().index, g.min(), g.max(), color=c, alpha=0.2)
            if k == "gap":
                say(f"  gap, {m:20s} " + " ".join(f"{'enc' if s_ == -1 else s_}:{v:.3f}" for s_, v in g.median().items()))
        ax.set_xlabel("source (-1: the encoder output, the processor off)", fontsize=12); ax.set_ylabel(k, fontsize=13)
        ax.grid(alpha=0.3); ax.legend(fontsize=10)
        if k == "skill":
            ax.set_yscale("log")
    fig.suptitle(f"Readout of each processor state: direct or translated; median and range of {t['date'].nunique()} dates",
                 fontsize=15, fontweight="bold")
    save(fig, "lstsq_readout.png")


@figure
def grid_imprint():
    say("\nGrid imprint: roughness ratio, mean |gradient| far from an O96 node / near one (1: no imprint)")
    t = pd.concat([pd.read_csv(res(d, "forecast", "grids_imprint_roughness.csv")).assign(date=d) for d in DATES
                   if os.path.exists(res(d, "forecast", "grids_imprint_roughness.csv"))])
    t = t[t["lead_h"] == t["lead_h"].min()]                                       # the first lead time (+6 h)
    variables = list(dict.fromkeys(t["variable"]))[:6]
    fields = list(dict.fromkeys(t["field"]))
    fig, ax = plt.subplots(figsize=(20, 6.5))
    w = 0.8 / len(fields)
    for fi, f in enumerate(fields):
        g = t[t["field"] == f].groupby("variable")["roughness_ratio"]
        med = [g.median().get(v, np.nan) for v in variables]
        lo = [g.min().get(v, np.nan) for v in variables]
        hi = [g.max().get(v, np.nan) for v in variables]
        xs = np.arange(len(variables)) + (fi - (len(fields) - 1) / 2) * w
        ax.bar(xs, med, w, color=f"C{fi}", label=f, hatch="//" if fi == 0 else None)
        ax.errorbar(xs, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="none", ecolor="k", lw=0.8)
        say(f"  {f:44s} " + " ".join(f"{v}:{m:.3f}" for v, m in zip(variables, med)))
    ax.axhline(1, color="k", lw=1); ax.set_xticks(range(len(variables))); ax.set_xticklabels(variables, fontsize=11)
    ax.set_ylabel("roughness ratio (far / near)", fontsize=12); ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=9, ncol=2)
    fig.suptitle(f"Grid imprint: how much rougher the error is between the O96 nodes than on them (1: no imprint; "
                 f"hatched: the control); +6 h, median and range of {t['date'].nunique()} dates", fontsize=14, fontweight="bold")
    save(fig, "grid_imprint.png")


with open(os.path.join(OUT, "summary.txt"), "w") as fh:
    fh.write("\n".join(LOG) + "\n")
print(f"\nfigures and summary.txt in {OUT}")
sys.exit(0)
