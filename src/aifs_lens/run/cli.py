"""Command line for the AIFS attention diagnostics.

Examples::

    # everything, one date
    aifs-diagnostics run --dates 2026-10-07T00

    # the encoder and decoder only, three dates
    aifs-diagnostics run --dates 2026-10-05T00 2026-10-06T00 2026-10-07T12 --stages encoder decoder

    # every 12 hours over a week, two named steps (and what they need)
    aifs-diagnostics run --from 2026-10-01T00 --to 2026-10-07T12 --every 12 --steps rollout forecast_test

    # rebuild the HTML from runs already made, or list the steps
    aifs-diagnostics report --out runs
    aifs-diagnostics list --stages decoder

``python -m aifs_lens.run`` is the same command.

Each date runs in a process of its own when there are several dates, so
every date starts with a freshly loaded model (the steps change it: the
processor is cast to float16 and parts move between GPU and CPU) and with
all GPU memory free. A date that fails does not stop the others.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
from pathlib import Path

from aifs_lens.run import pipeline, report, runner


def _dates(args) -> list[_dt.datetime]:
    dates = [runner.parse_date(d) for d in (args.dates or [])]
    if args.date_from or args.date_to:
        if not (args.date_from and args.date_to):
            raise SystemExit("--from and --to go together")
        d, end = runner.parse_date(args.date_from), runner.parse_date(args.date_to)
        if args.every % 6:
            raise SystemExit("--every must be a multiple of 6 hours")
        while d <= end:
            dates.append(d)
            d += _dt.timedelta(hours=args.every)
    if not dates:
        raise SystemExit("give --dates, or --from and --to")
    return sorted(set(dates))


def _options(args) -> dict:
    return {"ckpt": args.ckpt}


def _add_selection(p):
    p.add_argument("--stages", nargs="+", choices=pipeline.STAGE_MODULES,
                   help="Run these stages (and the steps they need). Default: all.")
    p.add_argument("--steps", nargs="+", metavar="NAME",
                   help="Run these steps (name or stage.name, and the steps they need).")


def _add_data_args(p):
    p.add_argument("--data-dir", "--cache", dest="cache", default=os.environ.get("DATA_DIR"),
                   help="Data directory: the downloaded snapshots and the checkpoint (default: $DATA_DIR).")
    p.add_argument("--out", help="Directory of the run folders (default: <data dir>/runs).")


def _resolve_paths(args) -> None:
    """No path is built in: the data directory comes from --data-dir or $DATA_DIR."""
    if getattr(args, "cache", "unset") is None:
        raise SystemExit("set the data directory with --data-dir or the DATA_DIR environment variable")
    if hasattr(args, "out") and args.out is None:
        args.out = os.path.join(args.cache, "runs")


def _add_run_args(p):
    _add_data_args(p)
    p.add_argument("--ckpt", help="A local AIFS checkpoint; default: download aifs-single-mse-1.1 from HuggingFace.")
    p.add_argument("--link-images", action="store_true",
                   help="Only the light report (index.html, figures linked), not also the standalone one with them embedded.")
    _add_selection(p)


def cmd_run(args) -> int:
    dates = _dates(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    if len(dates) == 1 and not args.subprocess:
        _run_one(dates[0], args)
    else:
        for i, d in enumerate(dates, 1):
            print(f"\n=== date {i}/{len(dates)}: {runner.run_id(d)} ===", flush=True)
            cmd = [sys.executable, "-m", "aifs_lens.run", "run-one", runner.run_id(d),
                   "--out", str(out), "--cache", args.cache]
            if args.ckpt is not None:
                cmd += ["--ckpt", str(args.ckpt)]
            if args.link_images:
                cmd.append("--link-images")
            if args.stages:
                cmd += ["--stages", *args.stages]
            if args.steps:
                cmd += ["--steps", *args.steps]
            if subprocess.call(cmd, env=_child_env()) != 0:
                failed.append(runner.run_id(d))
    index = report.write_index(out, [runner.run_id(d) for d in dates])
    print(f"\nindex: {index}")
    if failed:
        print(f"these dates stopped with an error: {', '.join(failed)}")
    return 1 if failed else 0


def _child_env() -> dict:
    """The environment of a per-date process: it must find this package even when not installed."""
    import aifs_lens

    src = str(Path(aifs_lens.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)
    return env


def _run_one(date, args) -> None:
    run_dir = runner.run_date(date, args.out, cache_dir=args.cache, stages=args.stages,
                              steps=args.steps, options=_options(args))
    path = report.write_run_reports(run_dir, standalone=not args.link_images)
    m = report.load_manifest(run_dir)
    counts = {}
    for s in m["steps"]:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    print(f"report: {path}\n  " + ", ".join(f"{n} {k}" for k, n in counts.items()))


def cmd_run_one(args) -> int:
    _run_one(runner.parse_date(args.date), args)
    return 0


def cmd_report(args) -> int:
    out = Path(args.out)
    ids = [runner.run_id(runner.parse_date(d)) for d in args.dates] if args.dates else None
    runs = [d for d in sorted(out.iterdir()) if (d / "manifest.json").exists() and (ids is None or d.name in ids)]
    if not runs:
        raise SystemExit(f"no runs in {out}")
    for d in runs:
        print(report.write_run_reports(d, standalone=not args.link_images))
    print(report.write_index(out))   # over every run there, not only the ones rebuilt
    return 0


def cmd_list(args) -> int:
    chosen = pipeline.select(pipeline.all_steps(), stages=args.stages, names=args.steps)
    if args.json:
        print(json.dumps([{"key": s.key, "cell": s.cell, "description": s.description, "needs": list(s.needs)}
                          for s in chosen], indent=1))
        return 0
    for s in chosen:
        print(f"{s.cell if s.cell is not None else '':>3}  {s.key:42s} {s.description}")
        if args.verbose:
            print(f"     needs: {', '.join(s.needs) or '-'}")
    return 0


def cmd_replot(args) -> int:
    from aifs_lens.plotting import replot as _rp
    if args.list:
        from aifs_lens.steps import decoder, encoder, forecast  # noqa: F401
        print("\n".join(sorted(_rp.REPLOT)))
        return 0
    return _rp.replot(str(args.out), args.dates, args.figs)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aifs-diagnostics", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run the diagnostics for one or more dates and write the reports.")
    r.add_argument("--dates", nargs="+", metavar="DATE", help="e.g. 2026-10-07T00 (00, 06, 12 or 18 UTC).")
    r.add_argument("--from", dest="date_from", metavar="DATE")
    r.add_argument("--to", dest="date_to", metavar="DATE")
    r.add_argument("--every", type=int, default=24, metavar="HOURS", help="Step between --from and --to (default 24).")
    r.add_argument("--subprocess", action="store_true", help="Run a single date in a child process too.")
    _add_run_args(r)
    r.set_defaults(func=cmd_run)

    o = sub.add_parser("run-one", help=argparse.SUPPRESS)
    o.add_argument("date")
    _add_run_args(o)
    o.set_defaults(func=cmd_run_one)

    rep = sub.add_parser("report", help="Rebuild the HTML reports from existing runs.")
    _add_data_args(rep)
    rep.add_argument("--dates", nargs="+", metavar="DATE")
    rep.add_argument("--link-images", action="store_true")
    rep.set_defaults(func=cmd_report)

    rp = sub.add_parser("replot", help="Redraw figures from their saved plot data (no model; CPU, seconds).")
    _add_data_args(rp)
    rp.add_argument("--dates", nargs="+", metavar="DATE")
    rp.add_argument("--figs", nargs="+", metavar="NAME", help="figure names without .png (default: all with data)")
    rp.add_argument("--list", action="store_true", help="list the figures that can be redrawn")
    rp.set_defaults(func=cmd_replot)

    ls = sub.add_parser("list", help="List the steps (and with -v what each needs).")
    _add_selection(ls)
    ls.add_argument("-v", "--verbose", action="store_true")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=cmd_list)

    args = p.parse_args(argv)
    _resolve_paths(args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
