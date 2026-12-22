"""Write docs/metrics_table.md: every table row of docs/METRICS.md in one table, with its section.

    python docs/architecture/make_metrics_table.py

METRICS.md is the source: edit it, then run this again. No model is loaded.
"""

from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "..", "METRICS.md")
OUT = os.path.join(HERE, "..", "metrics_table.md")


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


def main():
    open(OUT, "w", encoding="utf-8").write(metrics_table())
    print(f"-> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
