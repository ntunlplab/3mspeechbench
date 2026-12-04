#!/usr/bin/env python
"""Regenerate the leaderboard table in README.md from docs/leaderboard.csv.

    python scripts/render_leaderboard.py            # rewrite the block between the markers
    python scripts/render_leaderboard.py --check    # exit 1 if README.md is out of date

The table is the paper's overview table: per dataset a performance column and a
consistency column, taken from the rows with language == "average". Models without
image input have no cvqa rows and show an en dash.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN, END = "<!-- LEADERBOARD:BEGIN -->", "<!-- LEADERBOARD:END -->"
COLUMNS = [  # (dataset, metric, header)
    ("global_mmlu", "accuracy", "Acc"), ("global_mmlu", "consistency", "C<sup>qa</sup>"),
    ("cvqa", "accuracy", "Acc"), ("cvqa", "consistency", "C<sup>qa</sup>"),
    ("crosssum", "bertscore", "BERTScore"), ("crosssum", "consistency", "C<sup>sum</sup>"),
    ("samsum", "bertscore", "BERTScore"), ("samsum", "consistency", "C<sup>sum</sup>"),
]
GROUPS = ["Spoken Global MMLU", "Spoken CVQA", "Spoken CrossSum", "Spoken SAMSum"]


def render(csv_path: Path) -> str:
    values: dict[tuple[str, str, str], float] = {}
    models: list[str] = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] not in models:
                models.append(row["model"])
            if row["language"] == "average":
                values[(row["model"], row["dataset"], row["metric"])] = float(row["value"])
    lines = [
        "<table>",
        "<tr><th rowspan=\"2\">Model</th>" + "".join(f"<th colspan=\"2\">{g}</th>" for g in GROUPS) + "</tr>",
        "<tr>" + "".join(f"<th>{header}</th>" for _, _, header in COLUMNS) + "</tr>",
    ]
    for model in models:
        cells = []
        for dataset, metric, _ in COLUMNS:
            value = values.get((model, dataset, metric))
            cells.append("–" if value is None else f"{value:.1f}")
        lines.append(f"<tr><td>{model}</td>" + "".join(f"<td align=\"right\">{c}</td>" for c in cells) + "</tr>")
    lines.append("</table>")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", default=str(ROOT / "docs" / "leaderboard.csv"))
    parser.add_argument("--readme", default=str(ROOT / "README.md"))
    parser.add_argument("--check", action="store_true", help="do not write; fail if the README table is stale")
    args = parser.parse_args()

    readme_path = Path(args.readme)
    text = readme_path.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print(f"markers {BEGIN} / {END} not found in {readme_path}", file=sys.stderr)
        return 2
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    updated = f"{head}{BEGIN}\n{render(Path(args.csv))}\n{END}{tail}"
    if args.check:
        if updated != text:
            print("README.md leaderboard is out of date; run scripts/render_leaderboard.py", file=sys.stderr)
            return 1
        return 0
    readme_path.write_text(updated, encoding="utf-8")
    print(f"updated {readme_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
