"""Redraw figures from saved plot data, with no model run.

A step that supports it saves the numbers of a figure with save_plotdata(out, name, data) and draws it with a
function registered by @replottable(name): fig = function(data). The replot command loads
<run>/<date>/results/<stage>/<name>.plotdata.pkl and calls the same function, so only the look of the figure can change
(fonts, layout, colours, labels), on the CPU, in seconds.

    python run_diagnostics.py replot --out runs --dates 2024-12-06T00 2025-10-27T12 --figs forecast_heads_removed
    python run_diagnostics.py replot --out runs --list
"""
from __future__ import annotations

import glob
import os
import pickle

REPLOT: dict = {}


def replottable(name: str):
    def deco(fn):
        REPLOT[name] = fn
        return fn
    return deco


def save_plotdata(out, name: str, data: dict) -> None:
    with open(out.path(f"{name}.plotdata.pkl"), "wb") as fh:
        pickle.dump(data, fh)


def draw(out, name: str, data: dict, dpi: int = 130, fn: str | None = None):
    """Save the plot data, then draw and save the figure <name>.png (used by the steps). fn: the registered
    function, when one function draws several figures (default: the one registered as name)."""
    data = dict(data, _replot=fn or name)
    save_plotdata(out, name, data)
    out.savefig(REPLOT[data["_replot"]](data), f"{name}.png", dpi=dpi)


def replot(run_root: str, dates: list[str] | None, figs: list[str] | None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aifs_lens.steps import decoder, encoder, forecast  # noqa: F401  (they register)
    files = sorted(glob.glob(os.path.join(run_root, "*", "results", "*", "*.plotdata.pkl"))
                   + glob.glob(os.path.join(run_root, "*", "results", "*", "*", "*.plotdata.pkl"))      # also subfolders
                   + glob.glob(os.path.join(run_root, "*", "results", "*", "*", "*", "*.plotdata.pkl")))
    n = 0
    for f in files:
        parts = f.split(os.sep)
        date = parts[len(parts) - 1 - parts[::-1].index("results") - 1]
        name = os.path.basename(f)[:-len(".plotdata.pkl")]
        if (dates and not any(date.startswith(d.replace("-", "").replace(":", "")[:11]) for d in dates)) or \
                (figs and name not in figs):
            continue
        with open(f, "rb") as fh:
            data = pickle.load(fh)
        fn = data.get("_replot", name)
        if fn not in REPLOT:
            print(f"{f}: no replot function {fn}")
            continue
        fig = REPLOT[fn](data)
        png = f[:-len(".plotdata.pkl")] + ".png"
        fig.savefig(png, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"redrawn: {png}")
        n += 1
    print(f"{n} figures redrawn")
    return 0


# ── one variable order for every per-variable figure: z | t | u | v | w | q (each 50 -> 1000 hPa), surface, diagnostic ──
VAR_FAMS = ("z", "t", "u", "v", "w", "q")
VAR_SURFACE = ("10u", "10v", "2d", "2t", "msl", "skt", "sp", "stl1", "stl2", "swvl1", "swvl2", "tcw")
VAR_DIAG = ("100u", "100v", "cp", "tp", "sf", "ro", "ssrd", "strd", "tcc", "lcc", "mcc", "hcc")


def _var_split(v):
    import re
    m = re.fullmatch(r"([a-z]+)_(\d+)", v)
    return (m.group(1), int(m.group(2))) if m and m.group(1) in VAR_FAMS else (None, None)


def var_group(v):
    f, _ = _var_split(v)
    return f if f else ("diagnostic" if v in VAR_DIAG else "surface")


def var_order(vs):
    """The indices that put the variables vs in the common order."""
    def key(v):
        f, lev = _var_split(v)
        if f:
            return (0, VAR_FAMS.index(f), lev, "")
        if v in VAR_DIAG:
            return (2, VAR_DIAG.index(v), 0, v)
        return (1, VAR_SURFACE.index(v) if v in VAR_SURFACE else len(VAR_SURFACE), 0, v)
    return sorted(range(len(vs)), key=lambda j: key(vs[j]))


def mark_var_groups(ax, vs, fontsize=11, rotation=90, sep="w", name_size=13):
    """x axis of a per-variable plot (vs already in var_order, at x = 0, 1, ...): the level only under each tick, a
    separator line between the groups and the group name above each group."""
    g = [var_group(v) for v in vs]
    ax.set_xticks(range(len(vs)))
    ax.set_xticklabels([v.split("_")[1] if gi in VAR_FAMS else v for v, gi in zip(vs, g)], rotation=rotation, fontsize=fontsize)
    start = 0
    for j in range(1, len(vs) + 1):
        if j == len(vs) or g[j] != g[j - 1]:
            ax.text((start + j - 1) / 2, 1.01, g[start], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=name_size, fontweight="bold")
            if j < len(vs):
                ax.axvline(j - 0.5, color=sep, lw=1.5)
            start = j
