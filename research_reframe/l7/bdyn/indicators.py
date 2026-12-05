"""Causal market-panic indicators (I1..I4), trailing-250-day percentile terciles, and M_t mappers."""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024

INDICATORS: tuple[str, ...] = ("I1", "I2", "I3", "I4")
INDICATOR_LABELS: dict[str, str] = {
    "I1": "EW-Mkt 20d Realised Vol (250d pct)",
    "I2": "5d Mean Limit-Down Share",
    "I3": "5d A/D Breadth (negated -> panic)",
    "I4": "EW-Index 60d Drawdown Depth",
}
DIRECTIONS: tuple[str, ...] = ("concentrate", "diversify")
MODES: tuple[str, ...] = ("mode_a", "mode_b")


def trailing_percentile_midrank(x: np.ndarray, window: int = 250, min_valid: int = 120) -> np.ndarray:
    """Strictly causal trailing-`window` mid-rank percentile `p_t in [0, 1]` using `{t-window+1..t}`."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        v = arr[t]
        if not np.isfinite(v):
            continue
        lo = max(0, t - window + 1)
        w = arr[lo : t + 1]
        w = w[np.isfinite(w)]
        if len(w) < min_valid:
            continue
        lt = float(np.sum(w < v))
        le = float(np.sum(w <= v))
        out[t] = 0.5 * (lt + le) / float(len(w))
    return out


def compute_panic_indicators(
    panel: pl.DataFrame,
    *,
    max_date: dt.date = MAX_ALLOWED_DATE,
    pct_window: int = 250,
    min_valid_pct: int = 120,
) -> pl.DataFrame:
    """Compute causal daily market-panic indicators I1..I4 strictly from panel data `<= max_date`.

    Required columns: `date`, `symbol`, `close`, `prev_close`, `factor`, `amount`, `suspect_action`, `ret1`.
    Returns one row per trading date with raw values, panic-oriented values, causal 250d percentiles,
    and causal tercile states (`low`, `mid`, `high`).
    """
    assert_max_date_le_2024(panel, "bdyn_indicators_input", max_date=max_date)

    # Filter to tradable stocks on each day (strictly no lookahead)
    base = panel.filter(
        (pl.col("date") <= pl.lit(max_date))
        & (pl.col("amount") > 0.0)
        & pl.col("close").is_finite() & (pl.col("close") > 0.0)
        & pl.col("prev_close").is_finite() & (pl.col("prev_close") > 0.0)
        & pl.col("factor").is_finite() & (pl.col("factor") > 0.0)
        & (pl.col("suspect_action").fill_null(0) != 1)
    )

    # Board price-limit band (exact A-share board rules; no fabricated ST labels)
    is_bse = pl.col("symbol").str.contains("XBSE")
    is_star = pl.col("symbol").str.starts_with("688") | pl.col("symbol").str.starts_with("689")
    is_chinext_20 = (
        (pl.col("symbol").str.starts_with("300") | pl.col("symbol").str.starts_with("301"))
        & (pl.col("date") >= pl.lit(dt.date(2020, 8, 24)))
    )
    band_expr = (
        pl.when(is_bse).then(0.30)
        .when(is_star | is_chinext_20).then(0.20)
        .otherwise(0.10)
    )
    # Exact rounded limit-down price (matches decision_v2.at_limit rounding)
    lim_down_px = ((pl.col("prev_close") * (1.0 - band_expr) * 100.0 + 0.500000001).floor() / 100.0)
    is_lim_down = (pl.col("close") <= lim_down_px + 0.0051)

    # Valid daily stock return: prefer panel `ret1` when finite & sane (|r| < 0.50), else close/prev_close - 1
    r_expr = (
        pl.when(pl.col("ret1").is_finite() & (pl.col("ret1").abs() < 0.50))
        .then(pl.col("ret1").cast(pl.Float64))
        .otherwise((pl.col("close") / pl.col("prev_close") - 1.0).cast(pl.Float64))
    )

    daily = (
        base.with_columns(
            r_expr.alias("_r"),
            is_lim_down.alias("_limdown"),
        )
        .filter(pl.col("_r").is_finite() & (pl.col("_r").abs() < 0.50))
        .group_by("date")
        .agg(
            pl.len().alias("n_valid"),
            pl.col("_r").mean().alias("ew_ret"),
            pl.col("_limdown").mean().alias("limdown_share"),
            ((pl.col("_r") > 0.0).cast(pl.Float64).sum() - (pl.col("_r") < 0.0).cast(pl.Float64).sum())
            .truediv(pl.len().cast(pl.Float64))
            .alias("ad_breadth"),
        )
        .sort("date")
    )

    dates = daily["date"].to_list()
    ew_ret = daily["ew_ret"].to_numpy().astype(np.float64)
    limdown = daily["limdown_share"].to_numpy().astype(np.float64)
    ad = daily["ad_breadth"].to_numpy().astype(np.float64)
    n = len(dates)

    # EW wealth index
    ew_idx = np.cumprod(1.0 + np.nan_to_num(ew_ret, nan=0.0))

    # I1 raw: 20-day realised vol of EW-market daily return (causal <= t)
    s_ew = pd.Series(ew_ret)
    rv20 = s_ew.rolling(20, min_periods=20).std(ddof=1).to_numpy(dtype=np.float64)

    # I2 raw: 5-day mean limit-down share (causal <= t)
    limdown5 = pd.Series(limdown).rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)

    # I3 raw: 5-day mean A/D breadth; panic-oriented = -ad5 (lower breadth = higher panic)
    ad5 = pd.Series(ad).rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
    neg_ad5 = -ad5

    # I4 raw: EW-index drawdown depth from trailing 60-day peak (>= 0; higher = deeper drawdown = more panic)
    roll_max60 = pd.Series(ew_idx).rolling(60, min_periods=60).max().to_numpy(dtype=np.float64)
    dd60 = np.where(np.isfinite(roll_max60) & (roll_max60 > 0.0), np.maximum(0.0, 1.0 - ew_idx / roll_max60), np.nan)

    # Causal trailing-250-day percentile for each panic-oriented indicator
    i1_pct = trailing_percentile_midrank(rv20, window=pct_window, min_valid=min_valid_pct)
    i2_pct = trailing_percentile_midrank(limdown5, window=pct_window, min_valid=min_valid_pct)
    i3_pct = trailing_percentile_midrank(neg_ad5, window=pct_window, min_valid=min_valid_pct)
    i4_pct = trailing_percentile_midrank(dd60, window=pct_window, min_valid=min_valid_pct)

    def _tercile(pct: np.ndarray) -> list[str | None]:
        out_t: list[str | None] = []
        for v in pct:
            if not np.isfinite(v):
                out_t.append(None)
            elif v > (2.0 / 3.0):
                out_t.append("high")
            elif v < (1.0 / 3.0):
                out_t.append("low")
            else:
                out_t.append("mid")
        return out_t

    return pl.DataFrame(
        {
            "date": dates,
            "n_valid": daily["n_valid"].to_list(),
            "ew_ret": ew_ret,
            "ew_idx": ew_idx,
            "I1_raw": rv20,
            "I2_raw": limdown5,
            "I3_raw": ad5,
            "I4_raw": dd60,
            "I1_pct": i1_pct,
            "I2_pct": i2_pct,
            "I3_pct": i3_pct,
            "I4_pct": i4_pct,
            "I1_state": _tercile(i1_pct),
            "I2_state": _tercile(i2_pct),
            "I3_state": _tercile(i3_pct),
            "I4_state": _tercile(i4_pct),
        }
    )


def map_state_to_m(
    ind_df: pl.DataFrame,
    indicator: str,
    direction: str,
    *,
    start_date: dt.date = dt.date(2022, 1, 1),
    end_date: dt.date = MAX_ALLOWED_DATE,
) -> tuple[dict[pd.Timestamp, int], dict[str, Any]]:
    """Map causal panic states to `M_t in {50, 100, 200}` for `[start_date, end_date]`.

    - `concentrate`: high -> 50, mid -> 100, low -> 200
    - `diversify`:   high -> 200, mid -> 100, low -> 50
    """
    assert indicator in INDICATORS, f"Unknown indicator={indicator!r}"
    assert direction in DIRECTIONS, f"Unknown direction={direction!r}"
    sub = ind_df.filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(end_date))).sort("date")
    col = f"{indicator}_state"
    lut = (
        {"high": 50, "mid": 100, "low": 200}
        if direction == "concentrate"
        else {"high": 200, "mid": 100, "low": 50}
    )

    m_map: dict[pd.Timestamp, int] = {}
    seq: list[int] = []
    n_missing = 0
    for d, st in zip(sub["date"].to_list(), sub[col].to_list()):
        if st is None:
            n_missing += 1
            m_val = 100
        else:
            m_val = lut[st]
        m_map[pd.Timestamp(d).normalize()] = m_val
        seq.append(m_val)

    arr = np.asarray(seq, dtype=np.int32)
    n_switches_daily = int(np.sum(arr[1:] != arr[:-1])) if len(arr) > 1 else 0
    # Review-day cadence (every 5th trading day) switch count
    rev_arr = arr[::5]
    n_switches_rev5 = int(np.sum(rev_arr[1:] != rev_arr[:-1])) if len(rev_arr) > 1 else 0

    meta = {
        "indicator": indicator,
        "direction": direction,
        "n_days": len(seq),
        "n_missing": n_missing,
        "mean_m_daily": float(np.mean(arr)) if len(arr) else np.nan,
        "mean_m_rev5": float(np.mean(rev_arr)) if len(rev_arr) else np.nan,
        "frac_50": float(np.mean(arr == 50)) if len(arr) else np.nan,
        "frac_100": float(np.mean(arr == 100)) if len(arr) else np.nan,
        "frac_200": float(np.mean(arr == 200)) if len(arr) else np.nan,
        "n_switches_daily": n_switches_daily,
        "n_switches_rev5": n_switches_rev5,
    }
    return m_map, meta


def circular_shift_m_map(
    m_map: dict[pd.Timestamp, int],
    shift: int,
) -> dict[pd.Timestamp, int]:
    """Circularly shift an ordered `{Timestamp: M_t}` map by `shift` trading days (preserves mean M and switches)."""
    keys = sorted(m_map.keys())
    vals = [m_map[k] for k in keys]
    n = len(vals)
    s = shift % n
    shifted = vals[-s:] + vals[:-s] if s > 0 else vals
    return dict(zip(keys, shifted))
