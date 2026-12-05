"""Strictly causal MKT6 and PATMOM feature construction for L7 Module P Step 2.

Binding specification:
- D:\\quant\\research_reframe\\l7_design\\L7_SYNTHESIS_v1.0.md Rulings 6, 7, 8
- Architect pre-step-2 amendment: primary comparison is NESTED:
    (C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)
- Reuses Step 1 frozen pattern definitions (`P1, P2, P3, P5, P6`; `P4` dropped),
  exact causal embargo window `[t-25, t-6]` for `hold_resid5`, and `ex_open_limit`
  trailing payoff universe from `D:\\quant\\research_reframe\\l7\\p\\patterns.py`
  and `D:\\quant\\research_reframe\\l7\\p\\data.py`.

Frozen Feature Definitions (fixed before fitting):
1. MKT6 (6 daily market-state features, same value for all stocks on day t,
   computed causally from `market_daily_2011_2024.parquet`, scope == "market"):
   - `mkt_ew_ret_5d`       : 5-trading-day compounded EW market return over [t-4..t]
   - `mkt_ew_ret_20d`      : 20-trading-day compounded EW market return over [t-19..t]
   - `mkt_ew_vol_20d`      : 20-trading-day realized volatility (sample std, ddof=1) of daily EW return over [t-19..t]
   - `mkt_pct_up`          : daily market breadth (% up stocks on day t)
   - `mkt_limit_net_share` : daily (n_limit_up - n_limit_down) / n_tradable on day t
   - `mkt_ret_dispersion`  : daily cross-sectional return standard deviation on day t

2. PATMOM (10 stock x day features; 5 market-level + 5 SW-L1 industry-level):
   For each k in {P1, P2, P3, P5, P6}:
   - `patmom_{k}_mkt` = trigger_k(i, t) * TP_k_market(t)
   - `patmom_{k}_ind` = trigger_k(i, t) * TP_k_industry(sw_l1(i, t), t)
   Rules:
   - Strictly 0.0 when trigger_k(i, t) is False (NaN-free on non-triggered rows).
   - When triggered: `TP_k_market(t)` and `TP_k_industry(g, t)` are trigger-weighted
     mean `hold_resid5` over `ex_open_limit` triggers in `[t-25, t-6]` (`label_end = s+6 <= t`).
   - Industry cells with `< 10` trailing triggers, NULL `sw_l1`, or trailing windows
     crossing the `2021-07-30` SW-L1 taxonomy boundary -> strictly NaN (LightGBM handles NaN).
   - Never interpolate; pre-2020 warm-up loaded from `daily_ext_2011_2019.parquet`.
   - Hard date guard: never read data >= 2025-01-01 or >= 2026-10-01 (asserted).
"""
from __future__ import annotations

import datetime as dt
import gc
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from ...data.ext_build.cleaning import (
    RECODE_DROP_TO_CANONICAL,
    SW_RECODE_MAP,
    attach_sw_pit_unified,
    clean_raw_daily_frame,
    expand_suspensions,
    is_b_share_expr,
)
from ...dataset import OUT
from ...l5.e0.sw_pit import DEFAULT_PARQUET as SW_PIT_PARQUET
from ...l5.img.data import DensePanel
from .data import (
    EXT_PATH,
    FORBIDDEN_HOLDOUT_START,
    FORBIDDEN_TEST_START,
    PANEL_PATH,
    compute_returns_and_labels,
)
from .patterns import (
    MIN_IND_CELL_TRIGGERS,
    MIN_MKT_CELL_TRIGGERS,
    PATTERN_NAMES,
    TRAILING_LAG_END,
    TRAILING_LAG_START,
    build_market_pattern_series,
    compute_pattern_flags,
)

# Hard Step-2 date boundaries
MAX_STEP2_DATE: dt.date = dt.date(2024, 12, 31)
WARMUP_START_DATE: dt.date = dt.date(2018, 7, 1)  # ~366 trading days pre-2020 warm-up
PANEL_START_DATE: dt.date = dt.date(2020, 1, 1)

MARKET_DAILY_PATH: Path = OUT / "data" / "market_daily_2011_2024.parquet"

# Frozen feature name lists (declared strictly prior to fitting)
MKT6_NAMES: tuple[str, ...] = (
    "mkt_ew_ret_5d",
    "mkt_ew_ret_20d",
    "mkt_ew_vol_20d",
    "mkt_pct_up",
    "mkt_limit_net_share",
    "mkt_ret_dispersion",
)

MKT6_DESCRIPTIONS: dict[str, str] = {
    "mkt_ew_ret_5d": "5-trading-day compounded equal-weight market return over [t-4..t]",
    "mkt_ew_ret_20d": "20-trading-day compounded equal-weight market return over [t-19..t]",
    "mkt_ew_vol_20d": "20-trading-day realized volatility (sample std, ddof=1) of daily EW market return over [t-19..t]",
    "mkt_pct_up": "Daily market breadth (% of valid stocks with ret_1d > 0 on day t)",
    "mkt_limit_net_share": "Daily limit-up minus limit-down share: (n_limit_up - n_limit_down) / n_tradable on day t",
    "mkt_ret_dispersion": "Daily cross-sectional standard deviation of stock returns on day t",
}

PATMOM_MKT_NAMES: tuple[str, ...] = tuple(f"patmom_{k}_mkt" for k in PATTERN_NAMES)
PATMOM_IND_NAMES: tuple[str, ...] = tuple(f"patmom_{k}_ind" for k in PATTERN_NAMES)
PATMOM_NAMES: tuple[str, ...] = PATMOM_MKT_NAMES + PATMOM_IND_NAMES

assert len(MKT6_NAMES) == 6
assert len(PATMOM_MKT_NAMES) == 5
assert len(PATMOM_IND_NAMES) == 5
assert len(PATMOM_NAMES) == 10


def assert_step2_dates(df: pl.DataFrame, label: str, date_col: str = "date") -> None:
    """Hard assertion that no date >= 2025-01-01 or >= 2026-10-01 is ever read."""
    if len(df) == 0:
        return
    max_d = df[date_col].max()
    assert max_d is not None, f"{label}: null max {date_col}"
    assert max_d < FORBIDDEN_TEST_START, (
        f"{label}: forbidden test date read: max={max_d} >= {FORBIDDEN_TEST_START}"
    )
    assert max_d < FORBIDDEN_HOLDOUT_START, (
        f"{label}: forbidden holdout date read: max={max_d} >= {FORBIDDEN_HOLDOUT_START}"
    )
    assert max_d <= MAX_STEP2_DATE, f"{label}: max={max_d} > {MAX_STEP2_DATE}"


def compute_mkt6_daily(mkt_df: pl.DataFrame) -> pl.DataFrame:
    """Compute the 6 strictly causal MKT6 daily features from market-level daily rows.

    Input must contain columns: `date`, `ew_ret`, `pct_up`, `n_limit_up`, `n_limit_down`,
    `n_tradable`, `ret_dispersion` (one row per trading day).
    Never interpolates or forward-fills missing values.
    """
    if "scope" in mkt_df.columns:
        df = mkt_df.filter(pl.col("scope") == "market")
    else:
        df = mkt_df
    df = df.sort("date")
    assert_step2_dates(df, "mkt6_input")
    assert df["date"].n_unique() == len(df), "Duplicate dates in market daily input"

    n = len(df)
    ew_ret = df["ew_ret"].to_numpy().astype(np.float64, copy=False)
    pct_up = df["pct_up"].to_numpy().astype(np.float64, copy=False)
    n_lu = df["n_limit_up"].to_numpy().astype(np.float64, copy=False)
    n_ld = df["n_limit_down"].to_numpy().astype(np.float64, copy=False)
    n_trad = df["n_tradable"].to_numpy().astype(np.float64, copy=False)
    disp = df["ret_dispersion"].to_numpy().astype(np.float64, copy=False)

    ret_5d = np.full(n, np.nan, dtype=np.float64)
    ret_20d = np.full(n, np.nan, dtype=np.float64)
    vol_20d = np.full(n, np.nan, dtype=np.float64)

    # Exact sliding windows (no interpolation, no prefix-sum drift)
    if n >= 5:
        w5 = sliding_window_view(ew_ret, 5)  # row r corresponds to index r + 4 -> [t-4..t]
        ok5 = np.all(np.isfinite(w5) & (w5 > -1.0), axis=1)
        vals5 = np.full(len(w5), np.nan, dtype=np.float64)
        if np.any(ok5):
            vals5[ok5] = np.expm1(np.sum(np.log1p(w5[ok5]), axis=1))
        ret_5d[4:] = vals5

    if n >= 20:
        w20 = sliding_window_view(ew_ret, 20)  # row r corresponds to index r + 19 -> [t-19..t]
        ok20_r = np.all(np.isfinite(w20) & (w20 > -1.0), axis=1)
        vals20 = np.full(len(w20), np.nan, dtype=np.float64)
        if np.any(ok20_r):
            vals20[ok20_r] = np.expm1(np.sum(np.log1p(w20[ok20_r]), axis=1))
        ret_20d[19:] = vals20

        ok20_v = np.all(np.isfinite(w20), axis=1)
        v20 = np.full(len(w20), np.nan, dtype=np.float64)
        if np.any(ok20_v):
            v20[ok20_v] = np.std(w20[ok20_v], axis=1, ddof=1)
        vol_20d[19:] = v20

    mkt_pct_up = np.where(np.isfinite(pct_up), pct_up, np.nan)
    ok_lim = np.isfinite(n_lu) & np.isfinite(n_ld) & np.isfinite(n_trad) & (n_trad > 0.0)
    limit_net = np.full(n, np.nan, dtype=np.float64)
    limit_net[ok_lim] = (n_lu[ok_lim] - n_ld[ok_lim]) / n_trad[ok_lim]
    mkt_disp = np.where(np.isfinite(disp), disp, np.nan)

    return pl.DataFrame(
        {
            "date": df["date"],
            "mkt_ew_ret_5d": pl.Series(ret_5d, dtype=pl.Float64),
            "mkt_ew_ret_20d": pl.Series(ret_20d, dtype=pl.Float64),
            "mkt_ew_vol_20d": pl.Series(vol_20d, dtype=pl.Float64),
            "mkt_pct_up": pl.Series(mkt_pct_up, dtype=pl.Float64),
            "mkt_limit_net_share": pl.Series(limit_net, dtype=pl.Float64),
            "mkt_ret_dispersion": pl.Series(mkt_disp, dtype=pl.Float64),
        }
    )


def load_mkt6_daily(market_daily_path: Path = MARKET_DAILY_PATH) -> pl.DataFrame:
    """Load strictly <= 2024-12-31 market rows and compute MKT6 daily features."""
    raw = (
        pl.scan_parquet(market_daily_path)
        .filter((pl.col("scope") == "market") & (pl.col("date") <= pl.lit(MAX_STEP2_DATE)))
        .select(
            "date",
            "ew_ret",
            "pct_up",
            "n_limit_up",
            "n_limit_down",
            "n_tradable",
            "ret_dispersion",
        )
        .collect(engine="streaming")
    )
    assert_step2_dates(raw, "market_daily_2011_2024")
    return compute_mkt6_daily(raw)


def build_industry_tp_lookup(
    panel_with_patterns: pl.DataFrame,
    pattern: str,
    *,
    universe: str = "ex_open_limit",
    lag_start: int = TRAILING_LAG_START,
    lag_end: int = TRAILING_LAG_END,
    min_cell_triggers: int = MIN_IND_CELL_TRIGGERS,
) -> pl.DataFrame:
    """Compute strictly causal industry-level `TP_{k,g}(t)` for ALL days `t` and industries `g`.

    Key causal guarantees:
    - Uses ONLY triggers on days `s in [t - lag_start, t - lag_end]` (`[t-25, t-6]`, where
      every `label_end = s + 6 <= t`, 100% realised by day `t` open).
    - NEVER filters on day `t`'s forward `hold_resid5(t)` or `ex_open_limit(t)` (unlike Step 1's
      evaluation helper `build_industry_pattern_cells`, which required realised day-`t` payoff).
    - Strictly stays inside the same `sw_era` (`lo = local_i - lag_start >= 0`), so zero trailing
      window ever straddles `2014-02-21` or `2021-07-30`.
    - Cells with `< min_cell_triggers` (default 10) are omitted (yielding native NaN on join).
    - Drops `sw_l1 IS NULL` (never pools NULL industries).
    """
    if universe not in ("ex_open_limit", "all"):
        raise ValueError(f"Unknown universe: {universe}")

    cal = (
        panel_with_patterns.select("day_id", "date", "sw_era")
        .unique(subset=["day_id"])
        .sort("day_id")
    )
    day_ids = cal["day_id"].to_numpy()
    n_days = len(day_ids)
    if n_days == 0:
        raise ValueError("Empty calendar")
    day_min = int(day_ids[0])
    assert np.array_equal(day_ids, np.arange(day_min, day_min + n_days, dtype=day_ids.dtype)), (
        "day_id must be contiguous integers"
    )
    eras = cal["sw_era"].to_list()

    era_bounds: dict[str, tuple[int, int]] = {}
    for idx, era in enumerate(eras):
        if era not in era_bounds:
            era_bounds[era] = (idx, idx)
        else:
            era_bounds[era] = (era_bounds[era][0], idx)

    elig = (
        pl.col(pattern)
        & pl.col("sw_l1").is_not_null()
        & pl.col("hold_resid5").is_not_null()
        & pl.col("hold_resid5").is_finite()
    )
    if universe == "ex_open_limit":
        elig = elig & pl.col("ex_open_limit").fill_null(False)

    ind_daily = (
        panel_with_patterns.filter(elig)
        .group_by(["sw_era", "sw_l1", "day_id"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_trig"),
            pl.col("hold_resid5").sum().cast(pl.Float64).alias("sum_payoff"),
        )
        .sort(["sw_era", "sw_l1", "day_id"])
    )

    win_len = lag_start - lag_end + 1
    assert win_len >= 1

    day_parts: list[np.ndarray] = []
    sw_parts: list[list[str]] = []
    tp_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []

    for (era_key, sw_code), grp in ind_daily.group_by(["sw_era", "sw_l1"], maintain_order=True):
        e_lo, e_hi = era_bounds[era_key]
        e_len = e_hi - e_lo + 1
        if e_len <= lag_start:
            continue

        n_vec = np.zeros(e_len, dtype=np.int64)
        s_vec = np.zeros(e_len, dtype=np.float64)
        g_days = grp["day_id"].to_numpy() - day_min - e_lo
        n_vec[g_days] = grp["n_trig"].to_numpy()
        s_vec[g_days] = grp["sum_payoff"].to_numpy()

        # Window row r corresponds to local_i = r + lag_start, covering [local_i - lag_start, local_i - lag_end]
        n_win = sliding_window_view(n_vec[: e_len - lag_end], win_len)
        s_win = sliding_window_view(s_vec[: e_len - lag_end], win_len)
        tr_cnt = n_win.sum(axis=1)
        keep = tr_cnt >= min_cell_triggers
        if not np.any(keep):
            continue

        r_idx = np.flatnonzero(keep)
        local_i = r_idx + lag_start
        g_idx = e_lo + local_i
        tp_vals = s_win[r_idx].sum(axis=1) / tr_cnt[r_idx].astype(np.float64)

        day_parts.append(day_ids[g_idx].astype(np.int32))
        sw_parts.append([str(sw_code)] * len(r_idx))
        tp_parts.append(tp_vals.astype(np.float64))
        cnt_parts.append(tr_cnt[r_idx].astype(np.int64))

    if not day_parts:
        return pl.DataFrame(
            schema={
                "day_id": pl.Int32,
                "sw_l1": pl.Utf8,
                "trailing_n_trig": pl.Int64,
                "tp": pl.Float64,
            }
        )

    flat_sw = [code for part in sw_parts for code in part]
    return pl.DataFrame(
        {
            "day_id": pl.Series(np.concatenate(day_parts), dtype=pl.Int32),
            "sw_l1": pl.Series(flat_sw, dtype=pl.Utf8),
            "trailing_n_trig": pl.Series(np.concatenate(cnt_parts), dtype=pl.Int64),
            "tp": pl.Series(np.concatenate(tp_parts), dtype=pl.Float64),
        }
    )


def compute_patmom_features(
    panel_with_patterns: pl.DataFrame,
    *,
    universe: str = "ex_open_limit",
    start_date: dt.date | None = None,
    lag_start: int = TRAILING_LAG_START,
    lag_end: int = TRAILING_LAG_END,
    min_mkt_triggers: int = MIN_MKT_CELL_TRIGGERS,
    min_ind_triggers: int = MIN_IND_CELL_TRIGGERS,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compute the 10 PATMOM features (`patmom_{k}_mkt`, `patmom_{k}_ind`) on `panel_with_patterns`.

    Rules:
    - Strictly 0.0 when pattern `k` is NOT triggered on `(symbol, date)`.
    - Strictly `TP_k_market(t)` / `TP_k_industry(sw_l1, t)` when triggered; NaN when
      trailing trigger count `< 10` (or NULL `sw_l1`, or SW-era boundary warm-up).
    - Never interpolates.
    """
    mkt_lookups: dict[str, pl.DataFrame] = {}
    ind_lookups: dict[str, pl.DataFrame] = {}
    for k in PATTERN_NAMES:
        ms = build_market_pattern_series(
            panel_with_patterns,
            k,
            universe=universe,
            lag_start=lag_start,
            lag_end=lag_end,
            min_trailing_triggers=min_mkt_triggers,
        )
        mkt_lookups[k] = ms.select(
            "day_id",
            pl.when(pl.col("tp").is_finite()).then(pl.col("tp")).otherwise(None).alias(f"_tp_{k}_mkt"),
        )
        ind_df = build_industry_tp_lookup(
            panel_with_patterns,
            k,
            universe=universe,
            lag_start=lag_start,
            lag_end=lag_end,
            min_cell_triggers=min_ind_triggers,
        )
        ind_lookups[k] = ind_df.select(
            "day_id",
            "sw_l1",
            pl.when(pl.col("tp").is_finite()).then(pl.col("tp")).otherwise(None).alias(f"_tp_{k}_ind"),
        )

    base = panel_with_patterns.select(
        "symbol", "date", "day_id", "sw_l1", "is_tradable", *PATTERN_NAMES
    )
    if start_date is not None:
        base = base.filter(pl.col("date") >= pl.lit(start_date))

    for k in PATTERN_NAMES:
        base = base.join(mkt_lookups[k], on="day_id", how="left")
        base = base.join(ind_lookups[k], on=["day_id", "sw_l1"], how="left")

    exprs: list[pl.Expr] = []
    for k in PATTERN_NAMES:
        exprs.append(
            pl.when(pl.col(k))
            .then(pl.col(f"_tp_{k}_mkt"))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias(f"patmom_{k}_mkt")
        )
        exprs.append(
            pl.when(pl.col(k))
            .then(pl.col(f"_tp_{k}_ind"))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias(f"patmom_{k}_ind")
        )

    out = base.with_columns(exprs).select("symbol", "date", "day_id", *PATTERN_NAMES, *PATMOM_NAMES)

    # Diagnostic trigger and NaN stats (strictly over output date window)
    diag: dict[str, Any] = {"n_rows": int(out.height), "patterns": {}}
    for k in PATTERN_NAMES:
        n_trig = int(out[k].sum())
        n_mkt_nan = int(out.filter(pl.col(k) & pl.col(f"patmom_{k}_mkt").is_null()).height)
        n_ind_nan = int(out.filter(pl.col(k) & pl.col(f"patmom_{k}_ind").is_null()).height)
        n_nontrig_nan_mkt = int(out.filter((~pl.col(k)) & pl.col(f"patmom_{k}_mkt").is_null()).height)
        n_nontrig_nan_ind = int(out.filter((~pl.col(k)) & pl.col(f"patmom_{k}_ind").is_null()).height)
        assert n_nontrig_nan_mkt == 0 and n_nontrig_nan_ind == 0, (
            f"Non-triggered NaN found for {k}: mkt={n_nontrig_nan_mkt}, ind={n_nontrig_nan_ind}"
        )
        diag["patterns"][k] = {
            "n_triggers": n_trig,
            "trigger_rate": float(n_trig / max(out.height, 1)),
            "mkt_nan_when_triggered": n_mkt_nan,
            "ind_nan_when_triggered": n_ind_nan,
            "ind_nan_rate_among_triggered": float(n_ind_nan / max(n_trig, 1)),
        }

    return out.select("symbol", "date", *PATMOM_NAMES), diag


def load_unified_warmup_2018_2024(
    ext_path: Path = EXT_PATH,
    panel_path: Path = PANEL_PATH,
    sw_parquet: Path = SW_PIT_PARQUET,
    warmup_start: dt.date = WARMUP_START_DATE,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load, clean, unify, and label 2018-07..2024-12 daily panel strictly <= 2024-12-31.

    Uses `daily_ext_2011_2019.parquet` (`warmup_start..2019-12-31`) for pre-2020 warm-up
    and cleaned `panel.parquet` (`2020-01-01..2024-12-31`) for training & validation years.
    """
    # 1. Warm-up slice from daily_ext_2011_2019 (strictly <= 2019-12-31)
    ext_raw = (
        pl.scan_parquet(ext_path)
        .filter((pl.col("date") >= pl.lit(warmup_start)) & (pl.col("date") <= pl.lit(dt.date(2019, 12, 31))))
        .select(
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "adj_factor",
            "is_suspended",
            "is_tradable",
            "suspect_action_v2",
            "sw_l1",
        )
        .collect(engine="streaming")
    )
    assert_step2_dates(ext_raw, "daily_ext_warmup")
    assert ext_raw.filter(is_b_share_expr("symbol")).height == 0, "B-shares found in daily_ext!"

    # 2. Panel 2020-2024 strictly <= 2024-12-31 (predicate pushdown)
    pan_raw = (
        pl.scan_parquet(panel_path)
        .filter((pl.col("date") >= pl.lit(PANEL_START_DATE)) & (pl.col("date") <= pl.lit(MAX_STEP2_DATE)))
        .select(
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            pl.col("factor").cast(pl.Float64).alias("adj_factor"),
            "suspect_action",
        )
        .collect(engine="streaming")
    )
    assert_step2_dates(pan_raw, "panel_2020_2024")

    pan_clean, pan_clean_counts = clean_raw_daily_frame(
        pan_raw,
        cutoff=FORBIDDEN_TEST_START,
        recode_drop_map=RECODE_DROP_TO_CANONICAL,
    )
    del pan_raw
    gc.collect()
    assert pan_clean.filter(is_b_share_expr("symbol")).height == 0, "B-shares remain in panel!"

    valid_pan_trade = (
        pl.col("open").is_finite() & (pl.col("open") > 0.0)
        & pl.col("high").is_finite() & (pl.col("high") > 0.0)
        & pl.col("low").is_finite() & (pl.col("low") > 0.0)
        & pl.col("close").is_finite() & (pl.col("close") > 0.0)
        & pl.col("volume").is_finite() & (pl.col("volume") > 0.0)
        & pl.col("amount").is_finite() & (pl.col("amount") > 0.0)
        & pl.col("adj_factor").is_finite() & (pl.col("adj_factor") > 0.0)
    )
    n_pan_zero_vol = pan_clean.filter(~valid_pan_trade).height

    cal_dates = (
        pl.concat(
            [ext_raw.select("date").unique(), pan_clean.select("date").unique()],
            how="vertical",
        )
        .unique()
        .sort("date")
        .with_row_index("day_id")
        .with_columns(pl.col("day_id").cast(pl.Int32))
    )
    assert_step2_dates(cal_dates, "unified_calendar_2018_2024")

    cal_2020_2024 = cal_dates.filter(pl.col("date") >= pl.lit(PANEL_START_DATE))
    pan_traded = pan_clean.filter(valid_pan_trade)
    ext_last = (
        ext_raw.filter(pl.col("is_tradable"))
        .group_by("symbol")
        .agg(pl.col("date").max().alias("ext_last_date"))
    )
    pan_spans = (
        pan_traded.group_by("symbol")
        .agg(
            pl.col("date").min().alias("pan_first"),
            pl.col("date").max().alias("pan_last"),
        )
        .join(ext_last, on="symbol", how="left")
        .with_columns(
            pl.when(pl.col("ext_last_date").is_not_null())
            .then(pl.lit(cal_2020_2024["date"].min()))
            .otherwise(pl.col("pan_first"))
            .alias("span_start"),
            pl.col("pan_last").alias("span_end"),
        )
        .select("symbol", "span_start", "span_end")
    )

    pan_expanded = expand_suspensions(
        pan_traded.select("symbol", "date", "open", "high", "low", "close", "volume", "amount"),
        cal_2020_2024,
        pan_spans,
    )
    pan_meta = pan_traded.select("symbol", "date", "adj_factor", "suspect_action")
    pan_expanded = pan_expanded.join(pan_meta, on=["symbol", "date"], how="left").with_columns(
        pl.col("suspect_action").fill_null(False)
    )

    # Strictly PIT SW-L1 (<= 2024-12-31)
    sw_df = (
        pl.scan_parquet(sw_parquet)
        .filter(pl.col("start_date") <= pl.lit(MAX_STEP2_DATE))
        .collect(engine="streaming")
    )
    assert_step2_dates(sw_df, "sw_industry_pit", date_col="start_date")
    pan_expanded = attach_sw_pit_unified(
        pan_expanded,
        sw_df,
        recode_map=SW_RECODE_MAP,
        cutoff=FORBIDDEN_TEST_START,
    )

    ext_part = (
        ext_raw.rename({"suspect_action_v2": "suspect_action"})
        .join(cal_dates, on="date", how="left")
        .select(
            "symbol",
            "date",
            "day_id",
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("adj_factor").cast(pl.Float64),
            pl.col("is_suspended").cast(pl.Boolean),
            pl.col("is_tradable").cast(pl.Boolean),
            pl.col("suspect_action").cast(pl.Boolean),
            pl.col("sw_l1").cast(pl.Utf8),
        )
    )
    pan_part = pan_expanded.select(
        "symbol",
        "date",
        pl.col("day_id").cast(pl.Int32),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
        pl.col("amount").cast(pl.Float64),
        pl.col("adj_factor").cast(pl.Float64),
        pl.col("is_suspended").cast(pl.Boolean),
        pl.col("is_tradable").cast(pl.Boolean),
        pl.col("suspect_action").cast(pl.Boolean),
        pl.col("sw_l1").cast(pl.Utf8),
    )

    del ext_raw, pan_clean, pan_traded, pan_expanded, pan_meta, sw_df
    gc.collect()

    combined = pl.concat([ext_part, pan_part], how="vertical")
    del ext_part, pan_part
    gc.collect()
    assert_step2_dates(combined, "combined_2018_2024")

    labeled = compute_returns_and_labels(combined)
    del combined
    gc.collect()

    with_pats = compute_pattern_flags(labeled)
    del labeled
    gc.collect()

    assert_step2_dates(with_pats, "labeled_patterns_2018_2024")
    assert with_pats.filter(is_b_share_expr("symbol")).height == 0

    # Verify last 6 calendar days of 2024 have strictly NULL hold_resid5 (zero 2025 leak)
    max_day_id = int(cal_dates["day_id"].max())
    tail_nonnull = with_pats.filter(
        (pl.col("day_id") > max_day_id - 6) & pl.col("hold_resid5").is_not_null()
    ).height
    assert tail_nonnull == 0, f"Leak past 2024-12-31: {tail_nonnull} tail rows have hold_resid5"

    audit = {
        "warmup_start": str(warmup_start),
        "min_date": str(with_pats["date"].min()),
        "max_date": str(with_pats["date"].max()),
        "n_trading_days_total": int(cal_dates.height),
        "n_trading_days_2020_2024": int(cal_2020_2024.height),
        "n_symbols": int(with_pats["symbol"].n_unique()),
        "n_rows_total": int(with_pats.height),
        "pan_2020_2024_cleaning": pan_clean_counts,
        "pan_2020_2024_zero_vol_converted_to_null": int(n_pan_zero_vol),
    }
    return with_pats, audit


def build_patmom_cache(
    cache_path: Path,
    *,
    ext_path: Path = EXT_PATH,
    panel_path: Path = PANEL_PATH,
    sw_parquet: Path = SW_PIT_PARQUET,
    force: bool = False,
) -> dict[str, Any]:
    """Compute and persist 2020-2024 PATMOM features before loading DensePanel to keep RSS low."""
    audit_path = cache_path.with_suffix(".audit.json")
    if cache_path.exists() and audit_path.exists() and not force:
        import json

        return json.loads(audit_path.read_text(encoding="utf-8"))

    with_pats, panel_audit = load_unified_warmup_2018_2024(
        ext_path=ext_path,
        panel_path=panel_path,
        sw_parquet=sw_parquet,
    )
    pat_df, pat_diag = compute_patmom_features(
        with_pats,
        universe="ex_open_limit",
        start_date=PANEL_START_DATE,
    )
    del with_pats
    gc.collect()
    assert_step2_dates(pat_df, "patmom_2020_2024")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pat_df.write_parquet(cache_path, compression="zstd")
    del pat_df
    gc.collect()

    import json

    meta = {"panel_audit": panel_audit, "patmom_diag": pat_diag}
    audit_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_step2_dense_features(
    panel: DensePanel,
    *,
    market_daily_path: Path = MARKET_DAILY_PATH,
    ext_path: Path = EXT_PATH,
    panel_path: Path = PANEL_PATH,
    sw_parquet: Path = SW_PIT_PARQUET,
    cache_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build dense `[S, T]` float32 feature matrices for MKT6 (6) and PATMOM (10) aligned to `panel`.

    Memory-bounded: computes PATMOM on the unified 2018-2024 frame, converts to compact
    `[S, T]` float32 arrays (~270 MB total), and releases all intermediate Polars tables.
    """
    import json

    s_cnt, t_cnt = panel.n_symbols, panel.n_days
    panel_dates = panel.dates
    assert max(panel_dates) <= MAX_STEP2_DATE

    # 1. MKT6 (broadcast identically across all stocks on each day t)
    mkt6_df = load_mkt6_daily(market_daily_path)
    date_df = pl.DataFrame({"date": panel_dates, "day_idx": np.arange(t_cnt, dtype=np.int32)})
    mkt6_aligned = date_df.join(mkt6_df, on="date", how="left").sort("day_idx")
    assert len(mkt6_aligned) == t_cnt

    feats: dict[str, np.ndarray] = {}
    mkt6_diag: dict[str, Any] = {}
    for col in MKT6_NAMES:
        vec = mkt6_aligned[col].to_numpy().astype(np.float32, copy=False)
        n_nan = int(np.isnan(vec).sum())
        assert n_nan == 0, f"Unexpected NaN in {col} over 2020-2024: {n_nan}"
        feats[col] = np.broadcast_to(vec[None, :], (s_cnt, t_cnt))
        mkt6_diag[col] = {
            "nan_days_2020_2024": n_nan,
            "mean": float(np.mean(vec)),
            "std": float(np.std(vec, ddof=1)),
            "min": float(np.min(vec)),
            "max": float(np.max(vec)),
        }

    # 2. PATMOM (10 stock x day features; cached as compact 2020-2024 parquet if cache_path provided)
    if cache_path is not None and cache_path.exists():
        pat_df = pl.read_parquet(cache_path)
        assert_step2_dates(pat_df, "patmom_cache")
        audit_path = cache_path.with_suffix(".audit.json")
        if audit_path.exists():
            cached_meta = json.loads(audit_path.read_text(encoding="utf-8"))
            panel_audit = cached_meta.get("panel_audit", {})
            pat_diag = cached_meta.get("patmom_diag", {})
        else:
            panel_audit = {"loaded_from_cache": str(cache_path)}
            pat_diag = {"loaded_from_cache": True, "n_rows": int(pat_df.height)}
    else:
        with_pats, panel_audit = load_unified_warmup_2018_2024(
            ext_path=ext_path,
            panel_path=panel_path,
            sw_parquet=sw_parquet,
        )
        pat_df, pat_diag = compute_patmom_features(
            with_pats,
            universe="ex_open_limit",
            start_date=PANEL_START_DATE,
        )
        del with_pats
        gc.collect()
        assert_step2_dates(pat_df, "patmom_2020_2024")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            pat_df.write_parquet(cache_path, compression="zstd")
            cache_path.with_suffix(".audit.json").write_text(
                json.dumps({"panel_audit": panel_audit, "patmom_diag": pat_diag}, indent=2),
                encoding="utf-8",
            )

    # Map pat_df onto DensePanel's exact (sym_idx, day_idx) coordinates.
    # Unmatched / non-triggered rows remain strictly 0.0 (NaN-free when not triggered).
    sym_map = pl.DataFrame({"symbol": panel.symbols, "sym_idx": np.arange(s_cnt, dtype=np.int32)})
    mapped = (
        pat_df.join(sym_map, on="symbol", how="inner")
        .join(date_df, on="date", how="inner")
    )
    assert len(mapped) == len(pat_df), (
        f"Unmapped PATMOM rows: {len(pat_df) - len(mapped)} rows missing from DensePanel"
    )
    si = mapped["sym_idx"].to_numpy()
    di = mapped["day_idx"].to_numpy()

    pat_dense_diag: dict[str, Any] = {}
    for col in PATMOM_NAMES:
        arr = np.zeros((s_cnt, t_cnt), dtype=np.float32)
        # Convert Polars Float32 with nulls to numpy float32 with np.nan
        vals = mapped[col].to_numpy(allow_copy=True).astype(np.float32, copy=False)
        arr[si, di] = vals
        feats[col] = arr
        n_nan = int(np.isnan(vals).sum())
        n_nz = int(np.sum(np.isfinite(vals) & (vals != 0.0)))
        pat_dense_diag[col] = {
            "nonzero_finite_rows": n_nz,
            "nan_rows": n_nan,
            "nan_rate_total": float(n_nan / max(len(vals), 1)),
            "zero_rows": int(np.sum(vals == 0.0)),
        }

    del pat_df, mapped
    gc.collect()

    audit = {
        "mkt6_features": list(MKT6_NAMES),
        "patmom_features": list(PATMOM_NAMES),
        "mkt6_diag": mkt6_diag,
        "panel_audit": panel_audit,
        "patmom_diag": pat_diag,
        "patmom_dense_diag": pat_dense_diag,
    }
    return feats, audit
