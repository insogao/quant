"""Point-in-time (PIT) conversion price reconstruction, step classification, and Jisilu validation.

Per CB_PREM_PREREG_v1.0.md §1 & §7 Step 1:
- `bond_conversion_price_history` contains only initial conversion prices (0/526 resets) and is NEVER used.
- PIT conversion price is backed out causally from Eastmoney `conversion_value` in `valuation_audit.parquet`:
    raw_implied_cp = 100.0 * stock_close / conversion_value
- Spurious glitches (stale `conversion_value` where conversion_value repeats while stock_close moves,
  non-0.01-yuan fractional-cent glitches, and unconfirmed extreme upward jumps) are masked causally
  on day t and forward-filled from the last clean conversion price.
- Downward steps are split causally into:
    * `dividend_bonus`: underlying `hfq_factor` jumps upward on day t or t-1 (0 <= day_diff <= 1)
    * `down_revision`: non-dividend downward step with pct_chg <= -3% (configurable)
    * `small_non_div_down`: non-dividend downward step with -3% < pct_chg < 0%
- Persistent exact-to-0.01-yuan upward steps (e.g., private placements above conversion price) are
  tagged `upward_adjustment`; spurious upward steps are dropped and logged.
- Validated against `conversion_resets_jsl` within 2020-01-01..2026-09-30.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from cb_research.prem.config import (
    ADJ_FACTOR_PATH,
    DAILY_END,
    DAILY_START,
    JSL_RESETS_GLOB,
    MINUTE_END,
    MINUTE_START,
    VALUATION_AUDIT_PATH,
    assert_not_sealed,
)


@dataclass(frozen=True)
class PITConversionResult:
    daily: pd.DataFrame
    steps: pd.DataFrame
    spurious_dropped: pd.DataFrame
    validation: dict[str, Any]


def load_valuation_audit(
    start_date: str = DAILY_START,
    end_date: str = DAILY_END,
    path: Path = VALUATION_AUDIT_PATH,
) -> pd.DataFrame:
    """Load Eastmoney valuation audit rows strictly within [start_date, end_date]."""
    assert_not_sealed(end_date)
    c = duckdb.connect()
    try:
        df = c.sql(
            f"""
            SELECT
                cast(bond_code AS VARCHAR) AS bond_code,
                cast(trading_date AS DATE) AS trading_date,
                cast(underlying_code AS VARCHAR) AS underlying_code,
                cast(conversion_value AS DOUBLE) AS conversion_value,
                cast(premium_pct AS DOUBLE) AS premium_pct,
                cast(reported_conversion_price AS DOUBLE) AS reported_conversion_price,
                cast(em_bond_close AS DOUBLE) AS em_bond_close,
                cast(stock_close AS DOUBLE) AS stock_close,
                cast(implied_conversion_price AS DOUBLE) AS implied_conversion_price,
                reported_price_value_agrees
            FROM read_parquet('{path.as_posix()}')
            WHERE trading_date BETWEEN DATE '{start_date}' AND DATE '{end_date}'
            ORDER BY bond_code, trading_date
            """
        ).df()
    finally:
        c.close()
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    return df


def load_adjustment_jumps(
    start_date: str = "2019-12-01",
    end_date: str = DAILY_END,
    path: Path = ADJ_FACTOR_PATH,
    min_jump_ratio: float = 0.9999,
) -> pd.DataFrame:
    """Load underlying corporate-action hfq_factor jumps strictly <= end_date."""
    assert_not_sealed(end_date)
    c = duckdb.connect()
    try:
        df = c.sql(
            f"""
            SELECT
                substr(symbol, 1, 6) AS underlying_code,
                cast(d AS DATE) AS adj_date,
                cast(hfq_factor AS DOUBLE) AS hfq_factor
            FROM read_parquet('{path.as_posix()}')
            WHERE d <= DATE '{end_date}'
            ORDER BY underlying_code, adj_date
            """
        ).df()
    finally:
        c.close()
    df["adj_date"] = pd.to_datetime(df["adj_date"])
    df = df.sort_values(["underlying_code", "adj_date"]).drop_duplicates(
        ["underlying_code", "adj_date"], keep="last"
    )
    df["prev_hfq"] = df.groupby("underlying_code", sort=False)["hfq_factor"].shift(1)
    df["adj_ratio"] = df["prev_hfq"] / df["hfq_factor"]
    jumps = df[
        (df["adj_date"] >= pd.Timestamp(start_date))
        & df["adj_ratio"].notna()
        & (df["adj_ratio"] < min_jump_ratio)
    ][["underlying_code", "adj_date", "hfq_factor", "prev_hfq", "adj_ratio"]].reset_index(drop=True)
    return jumps


def load_jisilu_resets(
    start_date: str = DAILY_START,
    end_date: str = DAILY_END,
    glob_path: str = JSL_RESETS_GLOB,
) -> pd.DataFrame:
    """Load Jisilu completed conversion price resets strictly within [start_date, end_date]."""
    assert_not_sealed(end_date)
    c = duckdb.connect()
    try:
        df = c.sql(
            f"""
            SELECT
                cast(bond_code AS VARCHAR) AS bond_code,
                cast(bond_name AS VARCHAR) AS bond_name,
                cast(meeting_date AS DATE) AS meeting_date,
                cast(old_conversion_price AS DOUBLE) AS old_conversion_price,
                cast(conversion_price AS DOUBLE) AS conversion_price,
                cast(effective_date AS DATE) AS effective_date,
                cast(reset_floor AS DOUBLE) AS reset_floor
            FROM read_parquet('{glob_path.replace(chr(92), "/")}', union_by_name=true)
            WHERE effective_date IS NOT NULL
              AND try_cast(effective_date AS DATE) BETWEEN DATE '{start_date}' AND DATE '{end_date}'
            ORDER BY bond_code, effective_date
            """
        ).df()
    finally:
        c.close()
    df["meeting_date"] = pd.to_datetime(df["meeting_date"])
    df["effective_date"] = pd.to_datetime(df["effective_date"])
    return df


def build_pit_conversion_price(
    va_df: pd.DataFrame,
    adj_jumps: pd.DataFrame,
    *,
    cent_tol: float = 0.01,
    max_up_jump: float = 0.50,
    div_lag_days: int = 1,
    down_revision_threshold: float = -0.03,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Causally back out PIT conversion price and classify steps.

    Strict causality guarantee:
      Every column at (bond_code, t) depends ONLY on rows <= t for that bond and
      underlying `adj_jumps` with `adj_date <= t`.

    Parameters
    ----------
    va_df:
        DataFrame with columns: `bond_code`, `trading_date`, `underlying_code`,
        `conversion_value`, `stock_close` (plus optional `reported_conversion_price`).
    adj_jumps:
        DataFrame with columns: `underlying_code`, `adj_date`, `adj_ratio` (< 1).
    cent_tol:
        Max allowed distance of `raw_implied_cp * 100` from nearest integer cent
        (default 0.01 cent = 0.0001 yuan).
    max_up_jump:
        Single-day upward jump fraction above which an upward step is treated as
        spurious (default 0.50 = +50%).
    div_lag_days:
        Max calendar lag `(trading_date - adj_date).days >= 0` to attribute a
        downward conversion-price step to a dividend/bonus corporate action.
    down_revision_threshold:
        Threshold on `cp_pct_chg` (<= threshold) for non-dividend downward steps
        to be labelled `down_revision` (default -0.03 = -3%).

    Returns
    -------
    (daily_df, steps_df, spurious_df)
    """
    df = va_df.sort_values(["bond_code", "trading_date"]).reset_index(drop=True).copy()
    df["trading_date"] = pd.to_datetime(df["trading_date"])

    # 1. Raw implied conversion price backed out from Eastmoney conversion_value
    valid_raw = (
        df["stock_close"].notna()
        & df["conversion_value"].notna()
        & (df["stock_close"] > 0)
        & (df["conversion_value"] > 0)
    )
    raw_cp = np.where(valid_raw, 100.0 * df["stock_close"] / df["conversion_value"], np.nan)
    df["raw_implied_cp"] = raw_cp

    # 2. Strictly causal glitch detection within each bond
    g_cv_prev = df.groupby("bond_code", sort=False)["conversion_value"].shift(1)
    g_sc_prev = df.groupby("bond_code", sort=False)["stock_close"].shift(1)

    is_stale_cv = (
        valid_raw
        & g_cv_prev.notna()
        & g_sc_prev.notna()
        & ((df["conversion_value"] - g_cv_prev).abs() <= 1e-10)
        & ((df["stock_close"] - g_sc_prev).abs() > 1e-6)
    )
    cent_err = np.abs(df["raw_implied_cp"] * 100.0 - np.round(df["raw_implied_cp"] * 100.0))
    is_non_cent = valid_raw & (cent_err > cent_tol)

    # First-pass causal clean series (round valid cent-aligned non-stale quotes to 0.01)
    # Then run a causal pass per bond to also catch extreme spurious upward jumps (> max_up_jump)
    cand = np.where(valid_raw & (~is_stale_cv) & (~is_non_cent), np.round(df["raw_implied_cp"], 2), np.nan)

    bond_codes = df["bond_code"].to_numpy()
    raw_arr = df["raw_implied_cp"].to_numpy()
    stale_arr = is_stale_cv.to_numpy()
    noncent_arr = is_non_cent.to_numpy()

    n = len(df)
    pit_cp = np.full(n, np.nan, dtype=np.float64)
    prev_clean_arr = np.full(n, np.nan, dtype=np.float64)
    spurious_flag = np.zeros(n, dtype=bool)
    spurious_reason = np.full(n, "", dtype=object)
    spurious_dir = np.full(n, "", dtype=object)

    last_bond = None
    last_clean = np.nan
    for i in range(n):
        b = bond_codes[i]
        if b != last_bond:
            last_bond = b
            last_clean = np.nan
        prev_clean_arr[i] = last_clean

        c_val = cand[i]
        r_val = raw_arr[i]
        if not np.isfinite(r_val):
            # Missing raw observation: causally forward-fill last_clean
            pit_cp[i] = last_clean
            continue

        if stale_arr[i] or noncent_arr[i]:
            spurious_flag[i] = True
            spurious_reason[i] = "stale_cv" if stale_arr[i] else "non_cent"
            if np.isfinite(last_clean):
                if r_val > last_clean * 1.0005:
                    spurious_dir[i] = "up"
                elif r_val < last_clean * 0.9995:
                    spurious_dir[i] = "down"
                else:
                    spurious_dir[i] = "flat"
            pit_cp[i] = last_clean
            continue

        # Check extreme unconfirmed upward jump (> max_up_jump)
        if np.isfinite(last_clean) and last_clean > 0 and (c_val / last_clean - 1.0) > max_up_jump:
            spurious_flag[i] = True
            spurious_reason[i] = "extreme_up_jump"
            spurious_dir[i] = "up"
            pit_cp[i] = last_clean
            continue

        pit_cp[i] = c_val
        last_clean = c_val

    df["pit_conversion_price"] = pit_cp
    df["prev_pit_cp"] = df.groupby("bond_code", sort=False)["pit_conversion_price"].shift(1)
    df["cp_step_ratio"] = df["pit_conversion_price"] / df["prev_pit_cp"]
    df["cp_pct_chg"] = df["cp_step_ratio"] - 1.0
    df["is_spurious_dropped"] = spurious_flag
    df["spurious_reason"] = spurious_reason
    df["spurious_direction"] = spurious_dir

    # Recompute PIT conversion value from stock_close and pit_conversion_price
    df["pit_conversion_value"] = np.where(
        df["stock_close"].notna() & (df["stock_close"] > 0) & df["pit_conversion_price"].notna() & (df["pit_conversion_price"] > 0),
        100.0 * df["stock_close"] / df["pit_conversion_price"],
        np.nan,
    )

    # 3. Extract and classify all conversion-price steps (strictly causal backward adj join)
    step_mask = (
        df["pit_conversion_price"].notna()
        & df["prev_pit_cp"].notna()
        & ((df["pit_conversion_price"] - df["prev_pit_cp"]).abs() >= 0.005)
    )
    steps = df.loc[
        step_mask,
        [
            "bond_code",
            "trading_date",
            "underlying_code",
            "prev_pit_cp",
            "pit_conversion_price",
            "cp_step_ratio",
            "cp_pct_chg",
        ],
    ].copy()

    if not steps.empty and not adj_jumps.empty:
        adj_clean = adj_jumps[["underlying_code", "adj_date", "adj_ratio"]].copy()
        adj_clean["adj_date"] = pd.to_datetime(adj_clean["adj_date"])
        adj_clean = adj_clean.sort_values("adj_date")
        steps_sorted = steps.sort_values("trading_date")
        merged = pd.merge_asof(
            steps_sorted,
            adj_clean,
            left_on="trading_date",
            right_on="adj_date",
            by="underlying_code",
            direction="backward",
            allow_exact_matches=True,
        )
        merged["adj_lag_days"] = (merged["trading_date"] - merged["adj_date"]).dt.days
        is_div_match = (
            (merged["cp_pct_chg"] < 0)
            & merged["adj_lag_days"].notna()
            & (merged["adj_lag_days"] >= 0)
            & (merged["adj_lag_days"] <= div_lag_days)
        )
        merged["matched_adj_dividend"] = is_div_match
        steps = merged.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)
    else:
        steps["adj_date"] = pd.NaT
        steps["adj_ratio"] = np.nan
        steps["adj_lag_days"] = np.nan
        steps["matched_adj_dividend"] = False
        steps = steps.reset_index(drop=True)

    # Classify each step
    step_type = np.where(
        steps["cp_pct_chg"] > 0,
        "upward_adjustment",
        np.where(
            steps["matched_adj_dividend"],
            "dividend_bonus",
            np.where(
                steps["cp_pct_chg"] <= down_revision_threshold,
                "down_revision",
                "small_non_div_down",
            ),
        ),
    )
    steps["step_type"] = step_type

    # Map step_type back onto daily frame
    df["cp_step_type"] = ""
    if not steps.empty:
        step_map = steps.set_index(["bond_code", "trading_date"])["step_type"]
        df_idx = pd.MultiIndex.from_arrays([df["bond_code"], df["trading_date"]])
        df["cp_step_type"] = step_map.reindex(df_idx).fillna("").to_numpy()

    # Build spurious dropped audit frame
    spurious_cols = [
        "bond_code",
        "trading_date",
        "underlying_code",
        "raw_implied_cp",
        "pit_conversion_price",
        "spurious_reason",
        "spurious_direction",
    ]
    spurious_df = df.loc[df["is_spurious_dropped"], spurious_cols].reset_index(drop=True)

    return df, steps, spurious_df


def validate_against_jisilu(
    daily_df: pd.DataFrame,
    steps_df: pd.DataFrame,
    jsl_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validate PIT conversion price steps against Jisilu completed down-revisions."""
    if jsl_df.empty:
        return {"jsl_total": 0}

    jsl = jsl_df.copy()
    jsl["jsl_pct_chg"] = jsl["conversion_price"] / jsl["old_conversion_price"] - 1.0

    # Check which JSL resets have an observation in daily_df on effective_date
    valid_daily = daily_df[daily_df["pit_conversion_price"].notna()][
        ["bond_code", "trading_date", "pit_conversion_price", "prev_pit_cp", "cp_pct_chg", "cp_step_type"]
    ].drop_duplicates(["bond_code", "trading_date"])

    m = jsl.merge(
        valid_daily,
        left_on=["bond_code", "effective_date"],
        right_on=["bond_code", "trading_date"],
        how="left",
    )
    observable = m["pit_conversion_price"].notna()
    obs_df = m[observable].copy()

    # Exact lag=0 matches
    matched_any_down = obs_df["cp_step_type"].isin(["down_revision", "small_non_div_down"])
    matched_down_rev_3pct = obs_df["cp_step_type"].eq("down_revision")
    misclassified_as_div = obs_df["cp_step_type"].eq("dividend_bonus")
    price_exact_01 = (obs_df["pit_conversion_price"] - obs_df["conversion_price"]).abs() <= 0.015

    # Among JSL resets with magnitude <= -3%
    obs_3pct = obs_df[obs_df["jsl_pct_chg"] <= -0.03]
    matched_obs_3pct = obs_3pct["cp_step_type"].eq("down_revision")

    # Minute window (2025-12-01..2026-09-30) subset
    min_mask = (obs_df["effective_date"] >= pd.Timestamp(MINUTE_START)) & (
        obs_df["effective_date"] <= pd.Timestamp(MINUTE_END)
    )
    obs_min = obs_df[min_mask]
    jsl_min_total = int(
        ((jsl["effective_date"] >= pd.Timestamp(MINUTE_START)) & (jsl["effective_date"] <= pd.Timestamp(MINUTE_END))).sum()
    )

    # Precision of our `down_revision` steps against JSL
    our_dr = steps_df[steps_df["step_type"].eq("down_revision")]
    jsl_keys = set(zip(jsl["bond_code"], jsl["effective_date"]))
    our_dr_in_jsl = sum((b, d) in jsl_keys for b, d in zip(our_dr["bond_code"], our_dr["trading_date"]))

    step_counts = steps_df["step_type"].value_counts().to_dict() if not steps_df.empty else {}

    return {
        "jsl_total_window": int(len(jsl)),
        "jsl_observable_in_va": int(observable.sum()),
        "jsl_unobservable_delisted_or_neeq": int((~observable).sum()),
        "lag0_match_non_div_down_count": int(matched_any_down.sum()),
        "lag0_match_non_div_down_rate_all": float(matched_any_down.sum() / len(jsl)),
        "lag0_match_non_div_down_rate_observable": float(matched_any_down.mean()) if len(obs_df) else 0.0,
        "lag0_match_down_rev_3pct_count": int(matched_down_rev_3pct.sum()),
        "lag0_match_down_rev_3pct_rate_observable": float(matched_down_rev_3pct.mean()) if len(obs_df) else 0.0,
        "lag0_match_jsl_ge3pct_count": int(matched_obs_3pct.sum()),
        "lag0_match_jsl_ge3pct_total": int(len(obs_3pct)),
        "lag0_match_jsl_ge3pct_rate": float(matched_obs_3pct.mean()) if len(obs_3pct) else 0.0,
        "jsl_misclassified_as_dividend": int(misclassified_as_div.sum()),
        "price_exact_001_count": int(price_exact_01.sum()),
        "price_exact_001_rate_observable": float(price_exact_01.mean()) if len(obs_df) else 0.0,
        "minute_window_jsl_total": jsl_min_total,
        "minute_window_jsl_observable": int(len(obs_min)),
        "minute_window_matched_non_div_down": int(obs_min["cp_step_type"].isin(["down_revision", "small_non_div_down"]).sum()),
        "minute_window_matched_down_rev_3pct": int(obs_min["cp_step_type"].eq("down_revision").sum()),
        "our_down_revision_total": int(len(our_dr)),
        "our_down_revision_in_jsl": int(our_dr_in_jsl),
        "our_down_revision_precision_vs_jsl": float(our_dr_in_jsl / len(our_dr)) if len(our_dr) else 0.0,
        "step_type_counts": {str(k): int(v) for k, v in step_counts.items()},
    }


def run_pit_conversion_pipeline(
    start_date: str = DAILY_START,
    end_date: str = DAILY_END,
) -> PITConversionResult:
    """End-to-end Step 1a loader: PIT conversion price + step split + Jisilu validation."""
    va = load_valuation_audit(start_date=start_date, end_date=end_date)
    adj_jumps = load_adjustment_jumps(start_date="2019-12-01", end_date=end_date)
    jsl = load_jisilu_resets(start_date=start_date, end_date=end_date)
    daily, steps, spurious = build_pit_conversion_price(va, adj_jumps)
    val = validate_against_jisilu(daily, steps, jsl)
    val["spurious_total_dropped"] = int(len(spurious))
    val["spurious_upward_dropped"] = int((spurious["spurious_direction"] == "up").sum())
    val["spurious_downward_dropped"] = int((spurious["spurious_direction"] == "down").sum())
    val["pit_cp_coverage_rate"] = float(daily["pit_conversion_price"].notna().mean())
    return PITConversionResult(daily=daily, steps=steps, spurious_dropped=spurious, validation=val)
