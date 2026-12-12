"""Shared research scaffold for `research_reframe` (`import`, don't rewrite).

Submodules:
- `config`: canonical paths, hard `<= 2024-12-31` guards, benchmarked 7945HX CPU defaults
- `data`: sealed-date-guarded loaders + content-hashed cached truncated panel
- `ledger`: thin `decision_v3` preset wrappers (`V0`..`V4`, sleeves/single, costfree) + Null B
- `stats`: HAC/Newey-West, stationary bootstrap, Holm, TOST, FWER max-stat, MDE, Shapley
- `report`: standard 3-lens + per-year returns tables & waterfall formatter
- `logging`: `attempts.jsonl` and UTF-8-SIG `ideas.csv` / `experiments.csv` append
- `resources`: `l4.engineering_v2.resources` re-export (`tree_memory`, `Monitor`, RSS guards)
- `reference`: Tier-1 reference tables from `datahub/reference`, holdout guard on
"""
from . import config, data, ledger, logging, reference, report, resources, stats

__all__ = [
    "config",
    "data",
    "ledger",
    "logging",
    "reference",
    "report",
    "resources",
    "stats",
]
