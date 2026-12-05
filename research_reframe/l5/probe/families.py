"""Pre-registered feature families and fold-2025 L3 split-gain importance."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ...dataset import CLASSIC, FILTERS, OUT

BASE_74: list[str] = list(CLASSIC) + list(FILTERS)

# Pre-registered 6 feature families (exact names from L5_PROBE_PREREG.md)
FAMILY_ORDER: tuple[str, ...] = (
    "长窗口位置/动量（≥20 日）",
    "极值类（max/min/高低点）",
    "比值类",
    "截面排名类",
    "短窗口/日内类",
    "流动性/规模类",
)

L3_MODEL_PATH: Path = (
    OUT / "l4" / "engineering_v2" / "results" / "l3_audit" / "2025_L3Rank_hold_resid5.txt"
)


def classify_feature(name: str) -> str:
    """Deterministic feature-name classification into the 6 pre-registered families.

    Assigned purely from feature definitions prior to viewing any probe results:
    - 流动性/规模类: all `log_amount_*` multi-scale filters (18 features).
    - 极值类（max/min/高低点）: `range` (high/low - 1) and `close_location` ((close-low)/(high-low)) (2 features).
    - 比值类: `amount_ratio`, `volume_ratio`, `open_volume_share`, `close_volume_share`, `down_share` (5 features).
    - 长窗口位置/动量（≥20 日）: `ret20`, `vol20`, and `ret1_*`/`rv_*` at scales 32 and 64 (14 features).
    - 短窗口/日内类: intraday/1d classic features and `ret1_*`/`rv_*` at scales 2, 4, 8, 16, plus `ret5`, `vol5` (35 features).
    - 截面排名类: cross-sectional rank features (0 in L3's 74 base features; kept as an explicit family row).
    """
    if name.endswith("_cs_rank") or "rank" in name:
        return "截面排名类"
    if name.startswith("log_amount_"):
        return "流动性/规模类"
    if name in ("range", "close_location"):
        return "极值类（max/min/高低点）"
    if name in (
        "amount_ratio",
        "volume_ratio",
        "open_volume_share",
        "close_volume_share",
        "down_share",
    ):
        return "比值类"
    if name in ("ret20", "vol20"):
        return "长窗口位置/动量（≥20 日）"
    if name.startswith(("ret1_", "rv_")):
        for suffix in ("32", "64"):
            if name.endswith(suffix):
                return "长窗口位置/动量（≥20 日）"
        return "短窗口/日内类"
    if name in (
        "ret1",
        "ret5",
        "vol5",
        "intraday",
        "overnight",
        "open30",
        "close30",
        "morning",
        "afternoon",
        "min_skew",
        "pv_corr",
    ):
        return "短窗口/日内类"
    raise ValueError(f"Unclassified L3 feature: {name}")


def feature_family_map(features: list[str] | None = None) -> dict[str, str]:
    feats = list(BASE_74) if features is None else list(features)
    return {f: classify_feature(f) for f in feats}


def load_l3_importance(model_path: Path | None = None) -> list[dict[str, Any]]:
    """Load fold 2025 L3Rank split-gain and split-count importance for all 74 features."""
    path = Path(model_path or L3_MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"L3 fold 2025 model not found: {path}")
    booster = lgb.Booster(model_file=str(path))
    if booster.num_feature() != len(BASE_74):
        raise ValueError(
            f"Expected {len(BASE_74)} features in {path}, got {booster.num_feature()}"
        )
    gains = booster.feature_importance(importance_type="gain").astype(np.float64)
    splits = booster.feature_importance(importance_type="split").astype(np.int64)
    total_gain = float(gains.sum())
    order = np.argsort(-gains, kind="stable")
    rank_of = np.empty(len(BASE_74), dtype=np.int64)
    rank_of[order] = np.arange(1, len(BASE_74) + 1)

    rows: list[dict[str, Any]] = []
    for idx, name in enumerate(BASE_74):
        rows.append(
            dict(
                index=idx,
                feature=name,
                family=classify_feature(name),
                gain=float(gains[idx]),
                gain_share=float(gains[idx] / total_gain) if total_gain > 0 else 0.0,
                splits=int(splits[idx]),
                gain_rank=int(rank_of[idx]),
            )
        )
    return rows
