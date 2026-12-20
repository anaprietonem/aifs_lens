"""HTML reports from the run directories.

``write_run_report(run_dir)`` writes ``<run>/index_standalone.html``: one
page with every step of the run (status, what it printed, its tables and
its figures). The figures are embedded as data URIs, so the file can be
sent on its own; ``embed=False`` links them instead (a much smaller file
that needs the ``results/`` folder next to it). ``write_run_reports`` writes
both: ``index.html`` (linked, loads at once: the one to read) and the standalone one.

``write_index(out_dir)`` writes ``<out>/index.html``: for several dates,
the status of every step on each date and the capture checks, with links
to the report of each date.
"""

from __future__ import annotations

import base64
import html
import json
import mimetypes
from pathlib import Path

from aifs_lens.run.about import ABOUT

CSS = """
:root { --bg:#fff; --fg:#1d1d1f; --muted:#6b6b70; --line:#e2e2e6; --card:#f7f7f9; --accent:#2557c7;
        --ok:#1f7a3a; --bad:#b3261e; --warn:#8a5a00; }
@media (prefers-color-scheme: dark) { :root { --bg:#141416; --fg:#ececf0; --muted:#9a9aa3; --line:#2c2c31;
        --card:#1c1c20; --accent:#7ea2ff; --ok:#5fc27e; --bad:#ff7b72; --warn:#e3b341; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; }
nav { position:fixed; top:0; left:0; bottom:0; width:250px; overflow-y:auto; padding:16px; border-right:1px solid var(--line); }
nav a { display:block; color:var(--fg); text-decoration:none; padding:2px 0; font-size:13px; }
nav a.stage { font-weight:600; margin-top:12px; }
nav a.bad { color:var(--bad); } nav a.skipped { color:var(--warn); }
main { margin-left:250px; padding:24px 32px; max-width:1500px; }
h1 { margin:0 0 4px; font-size:24px; } h2 { margin-top:40px; border-bottom:1px solid var(--line); }
h3 { margin:32px 0 6px; }
a { color:var(--accent); }
.muted { color:var(--muted); font-size:13px; }
.ok { color:var(--ok); } .bad { color:var(--bad); } .skipped { color:var(--warn); }
pre { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:10px; overflow-x:auto;
      font-size:12px; line-height:1.35; max-height:420px; }
details summary { cursor:pointer; color:var(--muted); font-size:13px; margin:6px 0; }
.figs img { max-width:100%; border:1px solid var(--line); border-radius:4px; margin:8px 0; background:#fff; }
table { border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }
th, td { border-bottom:1px solid var(--line); padding:2px 8px; text-align:right; }
.tablewrap { overflow-x:auto; max-height:420px; border:1px solid var(--line); border-radius:6px; margin:6px 0; }
.about { background:var(--card); border-left:3px solid var(--accent); padding:6px 10px; margin:6px 0;
         font-size:13px; max-width:1100px; }
.merged { margin-left:18px; padding-left:12px; border-left:2px solid var(--line); }
.merged h4 { margin:18px 0 4px; }
.checks td { text-align:left; }
.matrix td, .matrix th { text-align:left; }
@media (max-width: 800px) { nav { display:none; } main { margin-left:0; padding:16px; } }
"""

# Steps shown inside the section of another step (their tables and figures belong
# with it); they still run as their own steps, in the same order.
MERGED_INTO = {
    "encoder.entropy_maps": "encoder.head_measures",
    "encoder.hub_maps": "encoder.head_measures",
    "encoder.geometry_vs_content": "encoder.dirichlet",
    "decoder.decoder_geometry": "decoder.decoder_dirichlet",
}
# The report in chapters, by question (not by model part); steps not listed go into
# "Other" at the end. Merged steps (MERGED_INTO) are shown inside their parent.
CHAPTERS = [
    ("encoder", "1. How the encoder reads N320",
     "Each O96 node reads its nearest N320 points with each head: how sharp and where each head looks, what in the "
     "weather it reacts to, whether the heads differ, and what each head sends.",
     ["encoder.head_measures", "encoder.dirichlet", "encoder.head_patterns", "encoder.head_redundancy",
      "encoder.changed_input", "encoder.update_size", "encoder.head_sends", "encoder.encoder_pca",
      "encoder.learned_number_maps", "encoder.neighbours"]),
    ("decoder", "2. How the decoder writes N320",
     "Each N320 point is written from its 3 nearest O96 nodes: how the weights are set, how much is geometry, and how "
     "much of the forecast comes from the processor route against the local route.",
     ["decoder.decoder_entropy", "decoder.decoder_dirichlet", "decoder.decoder_head_patterns",
      "decoder.decoder_head_redundancy", "decoder.decoder_changed_input", "decoder.decoder_input_paths",
      "decoder.decoder_fixed_weights", "decoder.decoder_update_size",
      "decoder.decoder_head_sends", "decoder.decoder_forecast_parts", "decoder.decoder_head_output_sizes"]),
    ("forecast", "3. What the forecast needs",
     "Mapper heads removed or changed in a 6-hour forecast and in 5-day rollouts, against the analyses, with the "
     "controls (random changes of the same size); five measures per head; why removing one head does harm.",
     ["forecast.forecast_test", "forecast.mapper_heads_rollout", "forecast.head_summary", "forecast.head_mechanisms",
      "forecast.decoder_head_mechanisms"]),
]
OPEN_LINES = 60          # reports up to this many lines are shown open
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".svg", ".gif")


def _e(s) -> str:
    return html.escape(str(s), quote=True)


def _fmt(v) -> str:
    if isinstance(v, float):
        return "0" if v == 0 else f"{v:.3g}"
    return str(v)


def _page(title: str, nav: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body>"
            f'<nav id="top">{nav}</nav><main>{body}</main></body></html>')


def _checks_table(checks: dict) -> str:
    if not checks:
        return '<div class="muted">No capture checks were recorded (the capture steps did not run or failed).</div>'
    rows = "".join(
        f"<tr><td>{_e(name)}</td><td>{_e(', '.join(f'{k} = {_fmt(v)}' for k, v in vals.items()))}</td></tr>"
        for name, vals in sorted(checks.items()))
    return f'<table class="checks">{rows}</table>'


def _table_html(path: Path) -> str:
    import pandas as pd

    try:
        df = pd.read_csv(path, index_col=0)
    except Exception as exc:  # an unreadable table should not stop the report
        return f'<div class="bad">cannot read {_e(path.name)}: {_e(exc)}</div>'
    return df.to_html(float_format=lambda x: f"{x:.4g}", border=0)


EMBED_PNG_MAX_BYTES = 400_000    # larger PNG figures are embedded as JPEG
EMBED_MAX_WIDTH = 1600            # pixels, for those


def _image_src(path: Path, run_dir: Path, embed: bool) -> str:
    if not embed:
        return _e(path.relative_to(run_dir).as_posix())
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = path.read_bytes()
    if mime == "image/png" and len(data) > EMBED_PNG_MAX_BYTES:
        # a dense map can be 6-8 MB as PNG: embedded as is, the report gets too large for a
        # browser to scroll (130 MB); as JPEG, at most EMBED_MAX_WIDTH wide, ~10 x smaller
        import io

        from PIL import Image

        im = Image.open(io.BytesIO(data))
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.getchannel("A") if im.mode == "RGBA" else None)
        if rgb.width > EMBED_MAX_WIDTH:
            rgb = rgb.resize((EMBED_MAX_WIDTH, round(rgb.height * EMBED_MAX_WIDTH / rgb.width)), Image.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=85, optimize=True)
        mime, data = "image/jpeg", buf.getvalue()
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _step_html(step: dict, run_dir: Path, embed: bool, sub: bool = False) -> str:
    status = step["status"] or "not run"
    cls = {"ok": "ok", "failed": "bad", "skipped": "skipped"}.get(status, "muted")
    h = "h4" if sub else "h3"
    parts = [f'<{h} id="{_e(step["stage"])}-{_e(step["name"])}">{_e(step["name"])} '
             f'<span class="{cls}" style="font-size:13px">{_e(status)}</span></{h}>',
             f'<div class="muted">[{step["order"]}] {_e(step["description"])}'
             + (f' · {step["seconds"]} s' if step.get("seconds") is not None else "") + "</div>"]
    about = ABOUT.get(f'{step["stage"]}.{step["name"]}')
    if about:
        parts.append(f'<div class="about"><b>How:</b> {_e(about[0])}<br><b>Read:</b> {_e(about[1])}</div>')

    log_path = run_dir / step["log"]
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if step["status"] == "skipped":
        parts.append(f'<div class="skipped">Skipped: {_e(step["error"])}</div>')
    elif log.strip():
        n = log.count("\n") + 1
        parts.append(f'<details{" open" if n <= OPEN_LINES else ""}><summary>report ({n} lines)</summary>'
                     f"<pre>{_e(log.rstrip())}</pre></details>")
    if step["status"] == "failed" and step.get("error") and step["error"] not in log:
        parts.append(f'<pre class="bad">{_e(step["error"])}</pre>')

    files = [run_dir / f for f in step.get("files", []) if (run_dir / f).exists()]
    for f in files:
        if f.suffix == ".csv":
            parts.append(f'<details><summary>table {_e(f.name)}</summary>'
                         f'<div class="tablewrap">{_table_html(f)}</div></details>')
    figs = [f for f in files if f.suffix.lower() in IMAGE_TYPES]
    if figs:
        parts.append('<div class="figs">' + "".join(
            f'<img loading="lazy" src="{_image_src(f, run_dir, embed)}" alt="{_e(f.name)}" title="{_e(f.name)}">'
            for f in figs) + "</div>")
    return "".join(parts)


def load_manifest(run_dir: str | Path) -> dict:
    return json.loads((Path(run_dir) / "manifest.json").read_text(encoding="utf-8"))


def write_run_report(run_dir: str | Path, *, embed: bool = True, filename: str = "index_standalone.html") -> Path:
    """Write the report of one run directory; return its path."""
    run_dir = Path(run_dir)
    m = load_manifest(run_dir)
    steps = m["steps"]
    rid = m["run_id"]

    nav = [f'<div style="font-weight:600">{_e(rid)}</div>', '<a class="stage" href="#capture">Capture</a>']
    body = [f"<h1>AIFS attention diagnostics — {_e(rid)}</h1>",
            f'<div class="muted">snapshot {_e(m["snapshot_time"])} · {_e(m.get("checkpoint") or "checkpoint not loaded")}'
            f' · anemoi-models {_e(m["versions"].get("anemoi-models"))}'
            f' · run {_e(m["started"])} – {_e(m.get("finished") or "not finished")}</div>',
            "<h3>Capture checks</h3>", _checks_table(m.get("checks", {}))]

    counts = {}
    for s in steps:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    body.append('<div class="muted" style="margin-top:8px">' + " · ".join(
        f"{n} {_e(k or 'not run')}" for k, n in counts.items()) + "</div>")

    capture = [s for s in steps if s["stage"] == "capture"]
    if capture:
        body.append('<details id="capture"><summary>capture steps</summary>'
                    + "".join(_step_html(s, run_dir, embed) for s in capture) + "</details>")
    by_key = {s["key"]: s for s in steps}
    children: dict = {}
    for s in steps:
        parent = MERGED_INTO.get(s["key"])
        if parent in by_key:
            children.setdefault(parent, []).append(s)
    merged = {c["key"] for cs in children.values() for c in cs}
    listed = {k for *_, keys in CHAPTERS for k in keys}
    other = [s["key"] for s in steps if s["stage"] != "capture" and s["key"] not in listed and s["key"] not in merged]
    for cid, title, intro, keys in CHAPTERS + ([("other", "Other", "", other)] if other else []):
        chapter = [by_key[k] for k in keys if k in by_key]
        if not chapter:
            continue
        nav.append(f'<a class="stage" href="#{cid}">{_e(title)}</a>')
        body.append(f'<h2 id="{cid}">{_e(title)}</h2>')
        if intro:
            body.append(f'<p class="muted">{_e(intro)}</p>')
        for s in chapter:
            cls = {"failed": "bad", "skipped": "skipped"}.get(s["status"], "")
            nav.append(f'<a class="{cls}" href="#{_e(s["stage"])}-{_e(s["name"])}">{_e(s["name"])}</a>')
            body.append(_step_html(s, run_dir, embed))
            for c in children.get(s["key"], []):
                body.append('<div class="merged">' + _step_html(c, run_dir, embed, sub=True) + "</div>")

    out = run_dir / filename
    out.write_text(_page(f"Diagnostics {rid}", "".join(nav), "".join(body)), encoding="utf-8")
    return out


def write_run_reports(run_dir: str | Path, *, standalone: bool = True) -> Path:
    """``index.html`` with the figures linked (light: the one to read), and with ``standalone``
    also ``index_standalone.html`` with them embedded (to send on its own); return the first."""
    path = write_run_report(run_dir, embed=False, filename="index.html")
    if standalone:
        write_run_report(run_dir, embed=True)
    return path


def write_index(out_dir: str | Path, run_ids: list[str] | None = None, *, report_name: str = "index.html") -> Path:
    """Write ``<out>/index.html`` over the runs in ``out_dir`` (or only ``run_ids``)."""
    out_dir = Path(out_dir)
    runs = []
    for d in sorted(out_dir.iterdir()):
        if (d / "manifest.json").exists() and (run_ids is None or d.name in run_ids):
            runs.append(load_manifest(d))

    order: dict[str, tuple] = {}
    for m in runs:
        for s in m["steps"]:
            order.setdefault(s["key"], (s["order"], s["stage"], s["name"]))
    keys = sorted(order, key=lambda k: order[k][0])

    head = "".join(f'<th><a href="{_e(m["run_id"])}/{report_name}">{_e(m["run_id"])}</a></th>' for m in runs)
    rows = []
    for k in keys:
        _, stage, name = order[k]
        cells = []
        for m in runs:
            s = next((x for x in m["steps"] if x["key"] == k), None)
            if s is None:
                cells.append('<td class="muted">–</td>')
                continue
            cls = {"ok": "ok", "failed": "bad", "skipped": "skipped"}.get(s["status"], "muted")
            cells.append(f'<td><a class="{cls}" href="{_e(m["run_id"])}/{report_name}#{_e(stage)}-{_e(name)}">'
                         f'{_e(s["status"])}</a></td>')
        rows.append(f"<tr><th>{_e(stage)}</th><th>{_e(name)}</th>{''.join(cells)}</tr>")

    check_names = sorted({c for m in runs for c in m.get("checks", {})})
    check_rows = "".join(
        f"<tr><th>{_e(c)}</th>" + "".join(
            f"<td>{_e(', '.join(f'{k} = {_fmt(v)}' for k, v in m.get('checks', {}).get(c, {}).items()) or '–')}</td>"
            for m in runs) + "</tr>"
        for c in check_names)

    nav = ['<div style="font-weight:600">Runs</div>'] + [
        f'<a href="{_e(m["run_id"])}/{report_name}">{_e(m["run_id"])}</a>' for m in runs]
    body = [f"<h1>AIFS attention diagnostics — {len(runs)} dates</h1>",
            f'<div class="muted">{_e(out_dir.resolve())}</div>',
            "<h2>Steps</h2>",
            f'<div class="tablewrap" style="max-height:none"><table class="matrix"><tr><th>stage</th><th>step</th>{head}</tr>'
            f'{"".join(rows)}</table></div>',
            "<h2>Capture checks</h2>",
            f'<div class="tablewrap"><table class="matrix"><tr><th></th>{head}</tr>{check_rows}</table></div>']
    out = out_dir / "index.html"
    out.write_text(_page("Diagnostics runs", "".join(nav), "".join(body)), encoding="utf-8")
    return out
