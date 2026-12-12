"""Render the Block G column-stats JSON (`out/blockg_column_stats.json`) as a Markdown table.

  $env:PYTHONPATH="D:/quant"; .venv/Scripts/python.exe research_reframe/l7/daytoken/blockg_ds/report_blockg.py
Writes `out/blockg_column_stats.md` and prints it. Run after `build_blockg.py --stage all`.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATS = HERE / "out" / "blockg_column_stats.json"
DST = HERE / "out" / "blockg_column_stats.md"


def render(stats: dict) -> str:
    lines: list[str] = []
    for year in sorted(stats):
        rows = stats[year]["columns"]
        lines.append(f"### {year} (n = {stats[year]['rows']:,} rows)\n")
        lines.append("| column | NaN rate | mean | std |")
        lines.append("|---|---:|---:|---:|")
        for c, v in rows.items():
            mean = "—" if v["mean"] is None else f"{v['mean']:+.6g}"
            std = "—" if v["std"] is None else f"{v['std']:.6g}"
            lines.append(f"| `{c}` | {v['nan_rate']:.4f} | {mean} | {std} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    md = render(stats)
    DST.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
