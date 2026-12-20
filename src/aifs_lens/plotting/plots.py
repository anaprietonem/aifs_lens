"""Figure helpers shared by the diagnostics sections.

The functions draw and return the figure; the caller saves it with
``out.savefig(fig, name)`` (see :class:`aifs_lens.run.pipeline.Output`).
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from aifs_lens.plotting.replot import replottable

# all figure text at least 11 pt (tick labels, colour bars and legends included)
matplotlib.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 11,
                            "ytick.labelsize": 11, "legend.fontsize": 11, "legend.title_fontsize": 11})

_MAP_PIXEL_INDEX = {}


def draw_map(ax, lon_deg, lat_deg, values, s=None, coarse_below=100_000, **kwargs):
    """Draw one value per grid point on a longitude / latitude map.

    The map is an image: each pixel shows the value of the nearest grid
    point (a 0.25-degree picture for N320, 542,080 points; 0.5 degree for
    a grid with up to coarse_below points, such as O96), so there are no
    white gaps between the points as with a scatter plot.
    A figure with 16 panels of 542,080 points took almost 3 minutes to
    draw as points; as images it takes some seconds. Points with a NaN
    value are not drawn.

    A panel on the screen has fewer pixels than the picture, so the
    picture is made smaller with an average of the values
    (interpolation="antialiased"). With interpolation="nearest" a value
    that changes from one grid point to the next gives a false pattern
    of large curves (moire) that hides the real large-scale structure.

    Returns the object to give to fig.colorbar.
    """
    lon = (np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0
    lat = np.asarray(lat_deg, dtype=np.float64)
    values = np.asarray(values)
    for k in ("rasterized", "marker", "edgecolors", "linewidths", "alpha"):     # scatter only
        kwargs.pop(k, None)
    key = (lon.size, float(lon[:64].sum()), float(lat[:64].sum()))
    if key not in _MAP_PIXEL_INDEX:
        from scipy.spatial import cKDTree

        def _xyz(lat_d, lon_d):
            la, lo = np.radians(lat_d), np.radians(lon_d)
            return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)

        width, height = (1440, 720) if lon.size > coarse_below else (720, 360)
        pix_lon = -180.0 + (np.arange(width) + 0.5) * 360.0 / width
        pix_lat = 90.0 - (np.arange(height) + 0.5) * 180.0 / height      # north at the top
        grid_lat, grid_lon = np.meshgrid(pix_lat, pix_lon, indexing="ij")
        _, idx = cKDTree(_xyz(lat, lon)).query(_xyz(grid_lat.ravel(), grid_lon.ravel()))
        _MAP_PIXEL_INDEX[key] = idx.reshape(height, width)
    image = values[_MAP_PIXEL_INDEX[key]].astype(np.float64)
    mappable = ax.imshow(image, extent=(-180, 180, -90, 90), origin="upper", aspect="auto",
                         interpolation="antialiased", interpolation_stage="data", **kwargs)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    return mappable


# ── one colour scale for all the hub maps: 5 classes of the hub ratio (weight received / with equal weights) ──
HUB_CLASS_CMAP = "RdBu_r"                 # continuous: log2(hub ratio), white = 1 (equal weights)
HUB_VMIN, HUB_VMAX = -7.0, 7.0            # log2 of the ratio: 1/128 .. 128; the same scale for all the hub maps


def hub_class_values(ratio, lim=HUB_VMAX):
    """log2 of the hub ratio, clipped to +-lim (one point with ratio 0 must not hide the others)."""
    r = np.asarray(ratio, dtype=np.float64)
    return np.where(np.isfinite(r), np.clip(np.log2(np.maximum(r, 1e-9)), -lim, lim), np.nan)


def hub_class_colorbar(fig, sc, ax, **kw):
    """The colour bar of the hub maps: log2(hub ratio), with the ratio written at the ticks; the hub limit marked."""
    lim = int(round(sc.norm.vmax))
    ticks = list(range(-lim + lim % 2, lim + 1, 2))
    cb = fig.colorbar(sc, ax=ax, ticks=ticks, **({"shrink": 0.6} | kw))
    cb.ax.set_yticklabels([f"{2.0 ** t:g}" if t >= 0 else f"1/{2 ** -t}" for t in ticks], fontsize=11)
    cb.ax.axhline(np.log2(10), color="k", lw=1.5)
    cb.set_label("hub ratio (weight received / with equal weights), log scale; line: 10 (hub)", fontsize=11)
    fig.text(0.01, 0.003,
             "Colour scale: log2 of the hub ratio = the weight a node receives / the weight it would receive with equal "
             "weights (each block has its own equal-weights reference, so 1 means the same in every block). White = 1 "
             "(no preference); red: more weight; blue: less weight. Each step of the colour = a factor 2. "
             f"Range 1/{2 ** lim} to {2 ** lim} (log2 +-{lim}); values outside take the end colour. Black line on the "
             "bar: 10 = a hub. Encoder +-4, processor +-7: the processor ratios are much larger (up to several hundred), "
             "the encoder ratios mostly below 5.", fontsize=11, va="bottom", wrap=True)
    return cb


def plot_head_grid(values, lon, lat, suptitle, titles, cmap, vmin, vmax, cbar_label, s, n_cols=4, hub_classes=False):
    """One map per column of ``values`` [points, heads], in a grid of ``n_cols`` columns."""
    n_rows = -(-values.shape[1] // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4 * n_rows), squeeze=False)
    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    flat = axes.flatten()
    for h in range(values.shape[1]):
        ax = flat[h]
        sc = draw_map(ax, lon, lat, values[:, h], s=s, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.axhline(0, color="gray", lw=0.3, ls="--")
        ax.set_title(titles[h], fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    for h in range(values.shape[1], len(flat)):
        flat[h].axis("off")
    if hub_classes:
        hub_class_colorbar(fig, sc, axes)
    else:
        fig.colorbar(sc, ax=axes, label=cbar_label, shrink=0.6)
    return fig


@replottable("direction_by_band")
def fig_direction_by_band(d):
    return plot_direction_by_band(np.asarray(d["direction"]), np.asarray(d["local"]), d["bands"], d["suptitle"])


def plot_direction_by_band(direction_bands, local_bands, band_names, suptitle, n_cols=None):
    """One panel per head in 2 rows (the blog style): the mean arrow of each latitude band (east right, north up);
    the legend of each panel gives each band's mean length of each node's own arrow. direction_bands: [heads, bands]."""
    n_h = direction_bands.shape[0]
    n_cols = n_cols or -(-n_h // 2)
    n_rows = -(-n_h // n_cols)
    W, H = 4.6 * n_cols, 4.9 * n_rows + 1.3
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(W, H), squeeze=False)
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(band_names)))
    lim = max(1.0, 1.05 * float(np.nanmax(np.abs(direction_bands))))
    for h, ax in enumerate(axes.flatten()):
        if h >= n_h:
            ax.axis("off")
            continue
        for b in range(len(band_names)):
            d = direction_bands[h, b]
            if np.isfinite(d):
                ax.annotate("", xy=(d.imag, d.real), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=colors[b], lw=2.2))
            ax.plot([], [], color=colors[b], lw=2.2, label=f"{band_names[b]}: {local_bands[h, b]:.2f}")
        ax.axhline(0, color="gray", lw=0.4); ax.axvline(0, color="gray", lw=0.4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.tick_params(labelsize=11)
        ax.set_title(f"head {h}", fontsize=14, fontweight="bold")
        ax.legend(loc="lower left", fontsize=11, title="band: own preference", title_fontsize=11, frameon=True,
                  handlelength=1.2, borderpad=0.3, labelspacing=0.2)
        if h % n_cols == 0:
            ax.set_ylabel("north", fontsize=12)
        if h // n_cols == n_rows - 1:
            ax.set_xlabel("east", fontsize=12)
    fig.suptitle(suptitle, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / H), h_pad=2.5)         # room between the rows for the panel titles
    return fig


def plot_head_send(send_cos, ov_cos, groups, block):
    """Are the heads of a mapper redundant? The same two panels for the encoder and the decoder; heads 0..H-1 in order,
    as in the weights similarity figure. (groups: not used, kept for the old calls.)"""
    send_cos, ov_cos = np.asarray(send_cos), np.asarray(ov_cos); H = send_cos.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(26, 11.5) if H > 8 else (18, 8))
    for ax, mm, title in ((axes[0], send_cos, "A. UPDATES on this date (weights and values together):\ncos between "
                           f"the updates of two heads, P_h m_ih (mean over the {'N320 points' if block == 'Decoder' else 'O96 nodes'} removed)"),
                          (axes[1], ov_cos, "B. VALUE MATRICES only (no data, no weights):\ncos between the OV "
                           "matrices of two heads")):
        im = ax.imshow(mm, cmap="RdBu_r", vmin=-1, vmax=1)
        for r in range(H):
            for c in range(H):
                ax.text(c, r, f"{mm[r, c]:.2f}", ha="center", va="center", fontsize=11,
                        color="white" if abs(mm[r, c]) > 0.6 else "black")
        ax.set_xticks(range(H)); ax.set_yticks(range(H)); ax.tick_params(labelsize=12)
        ax.set_xlabel("head", fontsize=13); ax.set_ylabel("head", fontsize=13)
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
        fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=12)
    fig.suptitle(f"{block}: are the heads redundant? Near 1: the two heads send the same information",
                 fontsize=15, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


@replottable("head_redundancy")
def _replot_head_send(d):
    return plot_head_send(d["send_cos"], d["ov_cos"], None, d["block"])


def plot_fixed_weights(lon, lat, ref, effect, block, node, channel_names=None, forecast=None, flon=None, flat=None):
    """Row 1: the size of the normal output and of the output with each set of fixed weights, one colour scale.
    Row 2 (first panel empty): the relative change of each. Next rows, one per variable of ``forecast``
    ({var: {"normal": field, name: field}}, on the N320 points flon, flat): the normal +6 h forecast, and the
    forecast with each set of fixed weights minus the normal forecast (normalised units)."""
    names = list(effect)
    fc = dict(forecast or {})
    total = fc.pop("_total", None)                       # {name: |f' - f| / |f|, all output columns and points}
    nrow = 2 + len(fc) + (total is not None)
    fig, axes = plt.subplots(nrow, len(names) + 1, figsize=(6.5 * (len(names) + 1), 4.6 * nrow), squeeze=False)
    vmin, vmax = np.nanpercentile(ref, 2), np.nanpercentile(ref, 98)
    for ax, v, title in zip(axes[0], [ref] + [effect[n]["abs"] for n in names], ["normal output"] + names):
        sc = draw_map(ax, lon, lat, v, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title}\n|{block.lower()} output| at each {node}", fontsize=12)
        fig.colorbar(sc, ax=ax, shrink=0.8)
    axes[1, 0].axis("off")
    for ax, name in zip(axes[1, 1:], names):
        v = effect[name]["map"]
        sc = draw_map(ax, lon, lat, v, cmap="RdBu_r", vmin=0, vmax=np.nanpercentile(v, 98))
        ax.set_title(f"{name}\nrelative change, total {effect[name]['output_change']:.3f}", fontsize=12)
        fig.colorbar(sc, ax=ax, shrink=0.8)
    for r, (var, d) in enumerate(fc.items(), start=2):
        f0 = d["normal"]
        sc = draw_map(axes[r, 0], flon, flat, f0, cmap="RdBu_r",
                      vmin=np.nanpercentile(f0, 2), vmax=np.nanpercentile(f0, 98))
        axes[r, 0].set_title(f"{var}: normal +6 h forecast\n(normalised units)", fontsize=12)
        fig.colorbar(sc, ax=axes[r, 0], shrink=0.8)
        diffs = [d[n] - f0 for n in names]
        lim = max(np.nanpercentile(np.abs(x), 99) for x in diffs) or 1e-12
        for ax, name, x in zip(axes[r, 1:], names, diffs):
            sc = draw_map(ax, flon, flat, x, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(f"{var}: {name}\nminus normal forecast, rms {np.sqrt(np.nanmean(x ** 2)):.3f}", fontsize=12)
            fig.colorbar(sc, ax=ax, shrink=0.8)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    if total is not None:
        gs = axes[-1, 0].get_gridspec()
        for ax in axes[-1]:
            ax.remove()
        ax = fig.add_subplot(gs[-1, 1:])
        tot = [total[n] for n in names]
        ax.bar(range(len(names)), tot, color=[f"C{k}" for k in range(len(names))])
        for k, t in enumerate(tot):
            ax.text(k, t, f"{t:.3f}", ha="center", va="bottom", fontsize=12)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=12)
        ax.set_ylabel("|forecast - normal forecast|\n/ |normal forecast|", fontsize=12)
        ax.set_title("Total relative change of the +6 h forecast (all output variables and N320 points)",
                     fontsize=12, fontweight="bold")
        ax.tick_params(labelsize=11); ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{block} with fixed attention weights: size of the {block.lower()} output (row 1), its relative change "
                 "(row 2), the +6 h forecast and its change (next rows), total forecast change (last row)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


# Clearer names of the input parts of encoder.changed_input and decoder.decoder_changed_input, and a note for the figure
INPUT_PART_LABELS = {
    "N320 node position": "N320 position (sin, cos of lat, lon)",
    "N320 node learned numbers": "N320 learned numbers (8)",
    "N320 node attributes, all": "N320 position + learned numbers",
    "O96 node position": "O96 position (sin, cos of lat, lon)",
    "O96 node learned numbers": "O96 learned numbers (8)",
    "O96 node attributes, all": "O96 position + learned numbers",
    "edge geometry": "edge length and direction",
    "learned edge numbers only": "learned edge numbers (8)",
    "learned edge numbers": "learned edge numbers (8)",
    "edge geometry and learned edge numbers": "edge: length, direction + learned numbers",
    "fixed fields, position": "fixed fields (lsm, z, sdor, slor) + input sin, cos of lat, lon",
    "time, sun": "time of day and year, insolation",
    "forcings": "forcings (fixed fields, lat, lon, time, insolation)",
}
INPUT_PART_NOTE = (
    "Input parts: N320 / O96 position = the 4 node attributes sin(lat), cos(lat), sin(lon), cos(lon) of the N320 point / "
    "O96 node; learned numbers = the 8 trained node attributes; edge length and direction = the fixed edge attributes; "
    "learned edge numbers = the 8 trained edge attributes;\n"
    "fixed fields = land-sea mask, orography and its sub-grid roughness and slope (lsm, z, sdor, slor), with the sin, cos "
    "of lat, lon that are also weather-input columns; time = cos, sin of the local time and the day of the year, and the "
    "insolation; the other rows are weather variables (levels: all pressure levels of that variable).")


def input_part_label(name):
    """The clearer name of an input part (the text before ':', without 'N320 input, ' and the column count)."""
    import re as _re
    base = _re.sub(r" \((\d+|T - 6 h and T)\)", "", name.split(":")[0]).replace("N320 input, ", "")
    return INPUT_PART_LABELS.get(base, base)


def _heads_heatmap(fig, ax, cax, tab, row_labels, title, vmax, fmt="{:.2f}"):
    """A heat map (rows x input parts) with the numbers in the cells; NaN cells grey."""
    im = ax.imshow(np.ma.masked_invalid(tab), aspect="auto", cmap="RdBu_r", vmin=0, vmax=vmax)
    im.cmap.set_bad("0.85")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            if np.isfinite(tab[i, j]):
                ax.text(j, i, fmt.format(tab[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if tab[i, j] < 0.6 * vmax else "black")
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels, fontsize=11)
    ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels([])
    ax.set_title(title, fontsize=15, fontweight="bold", loc="left")
    fig.colorbar(im, cax=cax)


def plot_mapper_chain(chain, labels, block, ref_name, note, weights=None):
    """mapper_paths.chain_change of each input part: heat maps heads x input parts, one per link of the block, and
    one row for the node MLP (all heads). weights [heads, input parts]: the change of the attention weights (0 = the
    same, 1 = no overlap), shown in place of the messages, on its own colour scale."""
    names = list(chain)
    n_h = len(chain[names[0]]["values"])
    upd = ("3. ATTENTION UPDATE with the self term: what the head writes, P_h (m_i + r_i)" if block == "Encoder"
           else "3. PROCESSOR ROUTE of each head: P_h m_i (its message after the projection)")
    dec_ = block != "Encoder"
    panels = [("values", "1. VALUES: what the processor output offers, v_j" if dec_ else "1. VALUES: what the sources offer, v_j"),
              ("messages", "2. MESSAGE: what the point reads, m_i = sum_j a_ij (v_j + e_ij)" if dec_
               else "2. MESSAGES: what the node reads, m_i = sum_j a_ij (v_j + e_ij)"), ("update", upd)]
    if dec_:
        panels.append(("self", "4. SELF TERM of each head, projected: P_h r_i (r from the point embedding)"))
    if weights is not None:
        panels[1] = ("weights", "2. ATTENTION WEIGHTS: the change of a_ij (0 = the same, 1 = no overlap; own colour scale)")
    vmax = max(float(np.nanpercentile([chain[n][k] for n in names], 99)) for k, _ in panels if k != "weights") or 1.0
    out_scale = "values_out" in chain[names[0]]
    if out_scale:                       # every row on the scale of the block output (the weights: their own scale)
        panels = [("values_out", "1. VALUES with the normal weights: P_h sum_j a_ij d(v_j + e_ij)"),
                  ("weights", "2. ATTENTION WEIGHTS: the change of a_ij (0 = the same, 1 = no overlap; own colour scale)"),
                  ("update", upd.replace("3. ", "3. ")),
                  ("self", "4. SELF TERM of each head: P_h r_i (r from the node's own embedding)")]
        if weights is None:
            panels[1] = ("messages_out", "2. MESSAGES: P_h dm_i (new values and new weights)")
        vmax = max(float(np.nanpercentile([chain[n][k] for n in names], 99)) for k, _ in panels if k != "weights") or 1.0
    singles = ([("skip_out", "POINT EMBEDDING: the node's own embedding t_i, added after the projection (all heads together)", "point embedding t_i"),
                ("y_out", "STATE AFTER THE ATTENTION: y_i = P (m_i + r_i) + t_i (update + point embedding)", "y_i")]
               if out_scale and "skip_out" in chain[names[0]] else [])
    singles.append(("mlp_out" if out_scale else "mlp", "MLP UPDATE: what the node MLP adds (it mixes the heads)"
                    + ("   (/ |block output|)" if out_scale else "   (/ its own size)"), "MLP update\n(all heads)"))
    fig = plt.figure(figsize=(24, 5.4 * len(panels) + 1.6 * len(singles) + 3))
    gs = fig.add_gridspec(len(panels) + len(singles), 2, width_ratios=[45, 1],
                          height_ratios=[1] * len(panels) + [0.25] * len(singles))
    for r_, (k, title) in enumerate(panels):
        if k == "weights":
            tab = np.asarray(weights)
            _heads_heatmap(fig, fig.add_subplot(gs[r_, 0]), fig.add_subplot(gs[r_, 1]), tab,
                           [f"head {h}" for h in range(n_h)], title, float(np.nanmax(tab)) or 1.0)
            continue
        tab = np.array([[chain[n][k][h] for n in names] for h in range(n_h)])
        _heads_heatmap(fig, fig.add_subplot(gs[r_, 0]), fig.add_subplot(gs[r_, 1]), tab,
                       [f"head {h}" for h in range(n_h)], title + ("   (/ all heads' values or messages)" if k in ("values", "messages") else "   (/ |block output|)"), vmax)
        # (decoder: block output = latent state + MLP update)
    for j_, (k, title, lab) in enumerate(singles):
        r_ = len(panels) + j_
        ax = fig.add_subplot(gs[r_, 0])
        _heads_heatmap(fig, ax, fig.add_subplot(gs[r_, 1]), np.array([[chain[n][k] for n in names]]), [lab],
                       f"{r_ + 1}. {title}", vmax)
        if j_ < len(singles) - 1:
            ax.set_xticklabels([])
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=13)
    fig.suptitle(f"{block}: one input part changed (*: set to {ref_name}; others: the mean), the block run again: how "
                 "much each link changes (each link includes the change of the links before it)"
                 + ("\nall rows except the weights: / |block output|, one colour scale" if out_scale else ""), fontsize=15,
                 fontweight="bold")
    plt.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.text(0.01, 0.005, note, fontsize=12, va="bottom", wrap=True)
    return fig


def fig_input_chain(d):
    """plot_mapper_chain from saved plot data."""
    return plot_mapper_chain(d["chain"], d["short"], d["block"], d["ref_name"], d["note"], weights=d.get("weights"))


REF_VARS = ("z_500", "t_850", "u_850", "v_850", "q_850", "w_500")      # the reference fields, in this order
REF_UNITS = {"z": "m2/s2", "t": "K", "u": "m/s", "v": "m/s", "q": "kg/kg", "w": "Pa/s"}


def input_refs(inputs, lon, lat, scale=None):
    """Reference fields: z_500, t_850, u_850, v_850, q_850 and w_500, as [(title, values, lon, lat, cmap)], one row
    per time. scale ({variable: (mul, add)}, normalised = raw * mul + add): rows T - 6 h and T in physical units
    and a third row T normalised (what the model reads); without it: T - 6 h and T normalised."""
    vi = {v: i for i, v in enumerate(inputs.var_order)}
    rv = [v for v in REF_VARS if v in vi]
    if len(rv) < len(REF_VARS):                                         # v2: w is an output only, not an input
        print(f"reference fields: not inputs of this model, not shown: {sorted(set(REF_VARS) - set(rv))}")
    rows = ([("T - 6 h", inputs.fields_tm6, True), ("T", inputs.fields_t0, True), ("T", inputs.fields_t0, False)]
            if scale else [("T - 6 h", inputs.fields_tm6, False), ("T", inputs.fields_t0, False)])
    refs = []
    for when, f, phys in rows:
        for v in rv:
            val = f[:, vi[v]].astype(np.float64)
            if phys:
                mul, add = scale[v]
                val = (val - add) / mul
            unit = REF_UNITS.get(v.split("_")[0], "") if phys else "normalised"
            refs.append((f"{v} at {when} ({unit})", val, lon, lat, "RdBu_r"))   # blue/red in every panel
    return refs


def plot_head_fields(values, lon, lat, refs, suptitle, unit, titles=None, fmt=".1f", stat="rms"):
    """One map per head (values [points, heads], linear colour scale, 2 - 98 % of each panel), in 4 columns.
    refs is not drawn here (the reference fields are a figure of their own: plot_reference_fields); it is kept
    in the signature so that the saved plot data can still be redrawn."""
    n_h = values.shape[1]
    hr = -(-n_h // 4)
    fig, axes = plt.subplots(hr, 4, figsize=(24, 4.3 * hr + 1.2), squeeze=False)
    for h, ax in enumerate(axes.flat):
        if h >= n_h:
            ax.axis("off")
            continue
        v = values[:, h]
        sc = draw_map(ax, lon, lat, v, cmap="RdBu_r", vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98))
        sv = np.sqrt(np.nanmean(v ** 2)) if stat == "rms" else np.nanmean(v)
        ax.set_title(f"{titles[h] if titles else f'head {h}'}: {stat} {sv:{fmt}}", fontsize=13)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.suptitle(suptitle + f"\nheads: {unit}; each panel its own linear colour scale (2 - 98 %)", fontsize=14,
                 fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


@replottable("reference_fields")
def fig_reference_fields(d):
    """The reference fields from their plot data (float32 values, one lon/lat for all panels)."""
    refs = [(t, np.asarray(v, dtype=np.float64), d["lon"], d["lat"], "RdBu_r") for t, v in zip(d["titles"], d["values"])]
    return plot_reference_fields(refs, d["suptitle"], n_cols=d["n_cols"])


def reference_plotdata(refs, suptitle, n_cols):
    """The plot data of plot_reference_fields (all panels on the same grid)."""
    return dict(titles=[r[0] for r in refs], values=[np.asarray(r[1], dtype=np.float32) for r in refs],
                lon=np.asarray(refs[0][2], dtype=np.float32), lat=np.asarray(refs[0][3], dtype=np.float32),
                suptitle=suptitle, n_cols=n_cols)


def plot_reference_fields(refs, suptitle, n_cols=5):
    """The reference fields of the head maps, refs = [(title, values, lon, lat, cmap)], n_cols per row,
    every panel blue/red (RdBu_r), its own linear colour scale (2 - 98 %), centred on 0 when the field has both signs."""
    n_r = -(-len(refs) // n_cols)
    fig, axes = plt.subplots(n_r, n_cols, figsize=(6 * n_cols, 3.6 * n_r + 1.0), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(refs):
            ax.axis("off")
            continue
        title, v, lo, la, _ = refs[k]
        lo_v, hi_v = np.nanpercentile(v, 2), np.nanpercentile(v, 98)
        if lo_v < 0 < hi_v:                        # both signs (normalised fields, changes): centred on 0
            hi_v = max(abs(lo_v), abs(hi_v)); lo_v = -hi_v
        sc = draw_map(ax, lo, la, v, cmap="RdBu_r", vmin=lo_v, vmax=hi_v)
        ax.set_title(title, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.suptitle(suptitle + "\neach panel its own linear colour scale (2 - 98 %)", fontsize=14,
                 fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def fig_head_sizes(d):
    """The size of each head, in the latent space (with its block P_h of the output projection), as the head maps and
    mapper input paths. Rows: |OV_h| = |P_h W_V,h| and |QK_h| / sqrt(d) (Frobenius norms of the weights), the effective
    ranks of OV_h and QK_h, the rms over the nodes of what the head writes, |P_h m_h| (message) and |P_h (m_h + r_h)|
    (with the self term), and the +6 h forecast with the head removed (RMSE ratio)."""
    block = d["block"]
    H = len(d["ov_norm"])
    xs = np.arange(H)
    panels = [("ov_norm", "value matrix |OV_h| = |P_h W_V,h| (Frobenius norm)", "C1"),
              ("qk_norm", "attention-weight matrix |QK_h| / sqrt(d) (Frobenius norm; no P_h: the weights are not projected)", "C0"),
              ("ov_rank", "effective rank of OV_h: (sum s^2)^2 / sum s^4 (1: one direction, 64: all equal)", "C1"),
              ("qk_rank", "effective rank of QK_h: (sum s^2)^2 / sum s^4 (1: one direction, 64: all equal)", "C0"),
              ("msg_rms", "message written by the head |P_h m_h|, rms over the nodes", "C2"),
              ("upd_rms", "update written by the head |P_h (m_h + r_h)| (message + self term), rms over the nodes", "C3"),
              ("msg_out", "the message P_h m_h AFTER THE OUTPUT LAYER, rms over the points and the variables", "C2"),
              ("upd_out", "the update P_h (m_h + r_h) AFTER THE OUTPUT LAYER, rms over the points and the variables",
               "C3"),
              ("chg_out", "change of the predicted 6-h change when the head is removed (message held at its mean; MLP "
                          "and output layer run again), rms over the points and the variables", "C7"),
              ("effect6", "+6 h forecast with the head removed: RMSE / RMSE of the normal forecast", "C4")]
    panels = [p_ for p_ in panels if p_[0] in d or p_[0] not in ("msg_out", "upd_out", "chg_out")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 2.8 * len(panels)), sharex=True, squeeze=False)
    for ax, (k, title, col) in zip(axes[:, 0], panels):
        v = np.asarray(d.get(k, [np.nan] * H), float)
        ax.bar(xs, v, color=col, edgecolor="k", lw=0.5)
        if k == "effect6":
            ax.axhline(1, color="k", lw=0.8)
            ok = np.isfinite(v)
            if ok.any():
                lo, hi = v[ok].min(), v[ok].max()
                ax.set_ylim(min(1, lo) - 0.1 * (hi - min(1, lo) + 1e-6), hi + 0.1 * (hi - min(1, lo) + 1e-6))
            else:
                ax.text(0.5, 0.5, "no forecast results (run forecast.forecast_test)", transform=ax.transAxes,
                        ha="center", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
        ax.grid(axis="y", alpha=0.3); ax.tick_params(labelsize=12)
    axes[-1, 0].set_xticks(xs); axes[-1, 0].set_xlabel(f"{block} head", fontsize=13)
    fig.suptitle(f"{block}: the size of each head in the latent space (with P_h)"
                 + (", after the output layer" if "upd_out" in d else "") + " and its effect on the +6 h forecast",
                 fontsize=15, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


from aifs_lens.plotting.replot import REPLOT as _REPLOT  # noqa: E402
_REPLOT["head_sizes"] = fig_head_sizes


def fig_head_fields(d):
    """plot_head_fields from saved data (replot)."""
    return plot_head_fields(d["values"], d["lon"], d["lat"], d["refs"], d["suptitle"], d["unit"], d.get("titles"),
                            stat=d.get("stat", "rms"))


_REPLOT["head_fields"] = fig_head_fields


def pe_label(n: str) -> str:
    """Display name: the latent skip t is the "point embedding t" (the forecast skip is the "input at T")."""
    return {"skip t": "point embedding t", "skip, t": "point embedding t", "skip t_i": "point embedding t_i"}.get(n, n)


def fig_part_sizes(d):
    """The size of each part of the block state at each node (one map per part, RdBu_r, each its own 2 - 98 % scale).
    With d["sizes_out"] (decoder): a second row, each part through the output layer alone (what reaches the forecast)."""
    rows = [("sizes", "latent state (1024 channels)")]
    if "sizes_out" in d:
        rows.append(("sizes_out", "after the output layer (all output variables, normalised units): what reaches the forecast"))
    names = [pe_label(n) for n in d["names"]]
    fig, axes = plt.subplots(len(rows), len(names), figsize=(6.5 * len(names), 4.9 * len(rows)), squeeze=False)
    for r, (key, row_lab) in enumerate(rows):
        v = np.asarray(d[key])
        for k, ax in enumerate(axes[r]):
            x = v[:, k]
            sc = draw_map(ax, d["lon"], d["lat"], x, cmap="RdBu_r", vmin=np.nanpercentile(x, 2), vmax=np.nanpercentile(x, 98))
            fmt = ".1f" if key == "sizes" else ".2f"
            ax.set_title(f"|{names[k]}|, {'latent' if key == 'sizes' else 'after the output layer'}\n"
                         f"rms over the nodes {np.sqrt(np.mean(x ** 2)):{fmt}}", fontsize=12)
            ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(sc, ax=ax, shrink=0.8)
        axes[r, 0].set_ylabel(row_lab if key == "sizes" else "after the output layer", fontsize=12)
    extra = ("\nTop row: the latent state. Bottom row: each part through the output layer alone (LayerNorm std of the "
             "block output held, so the parts add exactly). The output layer reads only some latent directions, so the "
             "two rows can rank the parts differently.") if len(rows) > 1 else ""
    fig.suptitle(f"{d['block']}: the parts of the block state at each {d['node']}, {d['sum']} (one forward pass; "
                 f"projection bias |b| = {d['bias']:.1f}, the same at every node; each panel its own scale){extra}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.9 if len(rows) == 1 else 0.88))
    return fig


def fig_part_cos(d):
    """Left: the cosine of each pair of parts at each node (RdBu_r, -1 to 1). Right: the mean over the nodes, 4 x 4."""
    import itertools
    c, names = np.asarray(d["cos"]), [pe_label(n) for n in d["names"]]
    pairs = list(itertools.combinations(range(len(names)), 2))
    fig = plt.figure(figsize=(30, 9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.9])
    tab = np.eye(len(names))
    for k, (i, j) in enumerate(pairs):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        sc = draw_map(ax, d["lon"], d["lat"], c[:, k], cmap="RdBu_r", vmin=-1, vmax=1)
        mu = float(np.nanmean(c[:, k])); tab[i, j] = tab[j, i] = mu
        lo, hi = np.nanpercentile(c[:, k], [10, 90])
        ax.set_title(f"cos({names[i]}, {names[j]})\nmean {mu:+.2f} (10 - 90 %: {lo:+.2f} to {hi:+.2f})", fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=ax, shrink=0.8)
    ax = fig.add_subplot(gs[:, 3])
    im = ax.imshow(tab, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{tab[i, j]:+.2f}", ha="center", va="center", fontsize=13,
                    color="white" if abs(tab[i, j]) > 0.6 else "black")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=12)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=12)
    ax.set_title("mean cosine over the nodes", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.suptitle(f"{d['block']}: do the parts of the block state add (+1, red) or cancel (-1, blue)? Cosine at each "
                 f"{d['node']} (one forward pass)" + (f"\n{d['space']}" if d.get("space") else ""), fontsize=14, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


_REPLOT["part_sizes"] = fig_part_sizes
_REPLOT["part_cos"] = fig_part_cos


# ── one bar per head, and the maps of 2 heads (Dirichlet ratio, hub share) ──


@replottable("mapper_head_bars")
def fig_mapper_head_bars(d):
    """One bar per head; dashed line = the value with equal weights."""
    v = np.asarray(d["values"], float)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(np.arange(len(v)), v, color="0.4")
    ax.axhline(d.get("ref", 1.0), color="k", ls="--", lw=1)
    ax.set_xticks(np.arange(len(v))); ax.tick_params(labelsize=11)
    ax.set_xlabel("head", fontsize=12); ax.set_ylabel(d["ylabel"], fontsize=12)
    ax.legend(handles=[plt.Line2D([], [], color="k", ls="--", label="equal weights")], fontsize=11, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_title(d["title"], fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


@replottable("mapper_two_head_maps")
def fig_mapper_two_head_maps(d):
    """The maps of 2 heads, the same colour scale."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    for ax, h, vals in zip(axes, d["heads"], d["values"]):
        sc = draw_map(ax, d["lon"], d["lat"], np.asarray(vals), s=d["s"], cmap=d["cmap"], vmin=d["vmin"], vmax=d["vmax"])
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.set_title(d["titles"][list(d["heads"]).index(h)], fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
    if d.get("hub_classes"):
        cb = fig.colorbar(sc, ax=axes, shrink=0.85)
        lim = int(round(d["vmax"])); ticks = list(range(-lim, lim + 1, 2))
        cb.set_ticks(ticks); cb.ax.set_yticklabels([f"{2.0 ** t:g}" if t >= 0 else f"1/{2 ** -t}" for t in ticks], fontsize=11)
        cb.set_label(d["cbar_label"], fontsize=11)
    else:
        cb = fig.colorbar(sc, ax=axes, shrink=0.85); cb.set_label(d["cbar_label"], fontsize=11); cb.ax.tick_params(labelsize=11)
    fig.suptitle(d["suptitle"], fontsize=12)
    return fig


def draw_head_bars_and_maps(out, block, name, values, ref, ylabel, title, maps, lon, lat, s, cmap, vmin, vmax,
                            cbar_label, map_title, unit_fmt="{:.2f}", hub_classes=False):
    """Bar figure <name>_bars and the maps of the 2 heads with the highest and the lowest bar value
    (<name>_maps_2heads)."""
    from aifs_lens.plotting.replot import draw
    values = np.asarray(values, float)
    draw(out, f"{name}_bars", fn="mapper_head_bars", data={"values": values, "ref": ref, "ylabel": ylabel, "title": title})
    heads = [int(np.nanargmax(values)), int(np.nanargmin(values))]
    titles = [f"head {h}: {unit_fmt.format(values[h])}" for h in heads]
    draw(out, f"{name}_maps_2heads", fn="mapper_two_head_maps", data={"heads": heads, "values": [np.asarray(maps[:, h], np.float32) for h in heads],
                                      "lon": np.asarray(lon, np.float32), "lat": np.asarray(lat, np.float32), "s": s,
                                      "cmap": cmap, "vmin": vmin, "vmax": vmax, "cbar_label": cbar_label,
                                      "titles": titles, "suptitle": map_title, "hub_classes": hub_classes})
