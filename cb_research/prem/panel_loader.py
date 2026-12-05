"""Daily CB + underlying stock panel builder for CB-PREM (strictly 2020-01-01..2026-09-30).

Data-source discipline:
- Bond daily OHLCV: `cb_quant_db/data/parquet/bond_daily` (adjust='NONE', pytdxdata priority)
- Bond terms & master: `cb_quant_db/data/parquet/bond_terms`, `instrument_master`
- PIT conversion price & step split: `cb_research/prem/pit_conversion.py` (valuation_audit + 复权因子/all.parquet)
- Mechanical call counter: `cb_research/prem/call_counter.py` (parsed bond_terms redeem_clause)
- Underlying stock daily:
    * `2020-01-01..2024-12-31`: `D:/quant/research_reframe/data/panel.parquet` (filtered <= 2024-12-31)
      with `cb_quant_db/data/underlying_daily_from_1m` fallback
    * `2025-01-01..2026-09-30`: `cb_quant_db/data/underlying_daily_from_1m`
      with `cb_quant_db/data/parquet/stock_daily` (adjust='NONE') fallback
- Stock adjustment factors: `D:/quant/复权因子/all.parquet` (filtered d <= 2026-09-30, backward merge_asof)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from cb_research.prem.call_counter import (
    compute_mechanical_call_counter,
    load_parsed_redeem_clauses,
)
from cb_research.prem.config import (
    ADJ_FACTOR_PATH,
    BOND_DAILY_GLOB,
    BOND_TERMS_GLOB,
    CB_QUANT_DB_DATA,
    DAILY_END,
    DAILY_START,
    INSTRUMENT_MASTER_GLOB,
    PREM_OUT,
    REFRAME_PANEL_PATH,
    REFRAME_STOCK_MAX_DATE,
    SEGMENTS,
    STOCK_DAILY_GLOB,
    UNDERLYING_DAILY_1M_GLOB,
    ZZ_INDEX_PATH,
    assert_not_sealed,
)
from cb_research.prem.pit_conversion import PITConversionResult, run_pit_conversion_pipeline


def _load_underlying_daily(
    underlying_codes: list[str],
    start_date: str = DAILY_START,
    end_date: str = DAILY_END,
) -> pd.DataFrame:
    """Load underlying stock daily OHLCV + amount per protocol:
    - <= 2024-12-31: research_reframe/data/panel.parquet (fallback underlying_daily_from_1m)
    - 2025-01-01..2026-09-30: cb_quant_db underlying_daily_from_1m (fallback stock_daily NONE)
    """
    assert_not_sealed(end_date)
    codes_sql = ", ".join(f"'{c}'" for c in sorted(set(underlying_codes)))
    c = duckdb.connect()
    try:
        # 1. <= 2024 from research_reframe/data/panel.parquet
        rp_end = min(end_date, REFRAME_STOCK_MAX_DATE)
        rp = c.sql(
            f"""
            SELECT
                substr(symbol, 1, 6) AS underlying_code,
                cast(date AS DATE) AS trading_date,
                cast(open AS DOUBLE) AS stock_open,
                cast(high AS DOUBLE) AS stock_high,
                cast(low AS DOUBLE) AS stock_low,
                cast(close AS DOUBLE) AS stock_close_px,
                cast(volume AS DOUBLE) AS stock_volume,
                cast(amount AS DOUBLE) AS stock_amount,
                'reframe_panel' AS stock_daily_source
            FROM read_parquet('{REFRAME_PANEL_PATH.as_posix()}')
            WHERE date BETWEEN DATE '{start_date}' AND DATE '{rp_end}'
              AND substr(symbol, 1, 6) IN ({codes_sql})
            """
        ).df()

        # 2. underlying_daily_from_1m (primary for 2025..2026-09, fallback for <= 2024)
        ud = c.sql(
            f"""
            SELECT
                substr(symbol, 1, 6) AS underlying_code,
                cast(trading_date AS DATE) AS trading_date,
                cast(open AS DOUBLE) AS stock_open,
                cast(high AS DOUBLE) AS stock_high,
                cast(low AS DOUBLE) AS stock_low,
                cast(close AS DOUBLE) AS stock_close_px,
                cast(volume AS DOUBLE) AS stock_volume,
                cast(amount AS DOUBLE) AS stock_amount,
                'cb_db_ud1m' AS stock_daily_source
            FROM read_parquet('{UNDERLYING_DAILY_1M_GLOB.replace(chr(92), "/")}', union_by_name=true)
            WHERE trading_date BETWEEN DATE '{start_date}' AND DATE '{end_date}'
              AND substr(symbol, 1, 6) IN ({codes_sql})
            """
        ).df()

        # 3. stock_daily (adjust='NONE') as secondary fallback for 2025..2026-09
        sd = c.sql(
            f"""
            SELECT
                substr(symbol, 3, 6) AS underlying_code,
                cast(trading_date AS DATE) AS trading_date,
                cast(open AS DOUBLE) AS stock_open,
                cast(high AS DOUBLE) AS stock_high,
                cast(low AS DOUBLE) AS stock_low,
                cast(close AS DOUBLE) AS stock_close_px,
                cast(volume AS DOUBLE) AS stock_volume,
                cast(amount AS DOUBLE) AS stock_amount,
                'cb_db_stock_daily' AS stock_daily_source
            FROM read_parquet('{STOCK_DAILY_GLOB.replace(chr(92), "/")}', union_by_name=true)
            WHERE adjust = 'NONE' AND symbol IS NOT NULL
              AND trading_date BETWEEN DATE '2025-01-01' AND DATE '{end_date}'
              AND substr(symbol, 3, 6) IN ({codes_sql})
            QUALIFY row_number() OVER (PARTITION BY symbol, trading_date ORDER BY collected_at DESC) = 1
            """
        ).df()
    finally:
        c.close()

    # Priority: rp (<=2024) -> ud (all dates) -> sd (2025+)
    rp["_prio"] = 0
    ud["_prio"] = 1
    sd["_prio"] = 2
    comb = pd.concat([rp, ud, sd], ignore_index=True)
    comb["trading_date"] = pd.to_datetime(comb["trading_date"])
    comb = (
        comb.sort_values(["underlying_code", "trading_date", "_prio"])
        .drop_duplicates(["underlying_code", "trading_date"], keep="first")
        .drop(columns=["_prio"])
        .reset_index(drop=True)
    )

    # Backward merge_asof of hfq_factor (strictly <= end_date)
    c2 = duckdb.connect()
    try:
        adj = c2.sql(
            f"""
            SELECT
                substr(symbol, 1, 6) AS underlying_code,
                cast(d AS DATE) AS adj_date,
                cast(hfq_factor AS DOUBLE) AS hfq_factor
            FROM read_parquet('{ADJ_FACTOR_PATH.as_posix()}')
            WHERE d <= DATE '{end_date}'
              AND substr(symbol, 1, 6) IN ({codes_sql})
            ORDER BY underlying_code, adj_date
            """
        ).df()
    finally:
        c2.close()

    adj["adj_date"] = pd.to_datetime(adj["adj_date"])
    adj = adj.drop_duplicates(["underlying_code", "adj_date"], keep="last").sort_values("adj_date")

    comb = comb.sort_values("trading_date")
    comb = pd.merge_asof(
        comb,
        adj[["underlying_code", "adj_date", "hfq_factor"]],
        left_on="trading_date",
        right_on="adj_date",
        by="underlying_code",
        direction="backward",
        allow_exact_matches=True,
    )
    comb = comb.sort_values(["underlying_code", "trading_date"]).reset_index(drop=True)

    # Stock trading-day features (strictly causal up to day t close)
    comb["stock_halted"] = (comb["stock_volume"].fillna(0) <= 0) & comb["stock_close_px"].notna()
    comb["stock_adj_close"] = comb["stock_close_px"] * comb["hfq_factor"]
    comb["stock_adj_open"] = comb["stock_open"] * comb["hfq_factor"]

    # Compute returns, MA5, MA5 slope, amount_5/amount_20 on active (non-halted) stock observations
    active_close = comb["stock_adj_close"].where(~comb["stock_halted"])
    active_amt = comb["stock_amount"].where(~comb["stock_halted"])

    g_close = active_close.groupby(comb["underlying_code"], sort=False)
    g_amt = active_amt.groupby(comb["underlying_code"], sort=False)

    comb["stock_prev_adj_close"] = g_close.shift(1)
    comb["stock_ret"] = active_close / comb["stock_prev_adj_close"] - 1.0
    comb["stock_ma5"] = g_close.transform(lambda s: s.rolling(5, min_periods=5).mean())
    comb["stock_ma5_prev"] = comb.groupby("underlying_code", sort=False)["stock_ma5"].shift(1)
    comb["stock_ma5_slope"] = comb["stock_ma5"] - comb["stock_ma5_prev"]
    comb["stock_amount_5"] = g_amt.transform(lambda s: s.rolling(5, min_periods=5).mean())
    comb["stock_amount_20"] = g_amt.transform(lambda s: s.rolling(20, min_periods=20).mean())
    comb["stock_amount_ratio"] = comb["stock_amount_5"] / comb["stock_amount_20"].where(comb["stock_amount_20"] > 0)

    # Next trading day stock open/close for conversion-arbitrage descriptive analysis (strictly descriptive)
    comb["next_stock_adj_open"] = comb.groupby("underlying_code", sort=False)["stock_adj_open"].shift(-1)
    comb["next_stock_adj_close"] = comb.groupby("underlying_code", sort=False)["stock_adj_close"].shift(-1)
    comb["next_stock_open"] = comb.groupby("underlying_code", sort=False)["stock_open"].shift(-1)
    comb["next_stock_hfq"] = comb.groupby("underlying_code", sort=False)["hfq_factor"].shift(-1)
    comb["next_stock_trading_date"] = comb.groupby("underlying_code", sort=False)["trading_date"].shift(-1)

    # Limit-down proxy: ChiNext (300/301) & STAR (688/689) use 20% after 2020-08-24; main board 10%
    is_20pct_board = (
        comb["underlying_code"].str.startswith(("300", "301", "688", "689"))
        & (comb["trading_date"] >= pd.Timestamp("2020-08-24"))
    )
    limit_thr = np.where(is_20pct_board, -0.195, -0.095)
    comb["is_stock_limit_down"] = (
        comb["stock_ret"].notna()
        & (comb["stock_ret"] <= limit_thr)
        & ((comb["stock_close_px"] - comb["stock_low"]).abs() <= 1e-4)
    )
    return comb


def build_daily_panel(
    start_date: str = DAILY_START,
    end_date: str = DAILY_END,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, PITConversionResult, pd.DataFrame]:
    """Build complete Step 1 daily panel + PIT conversion price + mechanical call counter.

    Returns (panel_df, pit_result, clauses_df).
    """
    assert_not_sealed(end_date)

    # 1. Step 1a: PIT conversion price + step split + Jisilu validation
    pit_res = run_pit_conversion_pipeline(start_date=start_date, end_date=end_date)

    # 2. Step 1b: Parse redeem clauses from bond_terms
    clauses_df = load_parsed_redeem_clauses()

    # 3. Load bond terms metadata, instrument_master, bond_daily, and exchange calendar
    c = duckdb.connect()
    try:
        terms = c.sql(
            f"""
            SELECT
                cast(bond_code AS VARCHAR) AS bond_code,
                cast(bond_name AS VARCHAR) AS bond_name,
                cast(listing_date AS DATE) AS listing_date,
                cast(delisting_date AS DATE) AS delisting_date,
                cast(maturity_date AS DATE) AS maturity_date,
                cast(issue_scale AS DOUBLE) AS issue_scale,
                cast(initial_conversion_price AS DOUBLE) AS initial_conversion_price,
                cast(conversion_start AS DATE) AS conversion_start,
                cast(conversion_end AS DATE) AS conversion_end,
                cast(exit_method AS VARCHAR) AS exit_method
            FROM read_parquet('{BOND_TERMS_GLOB.replace(chr(92), "/")}', union_by_name=true)
            WHERE bond_code IS NOT NULL
            """
        ).df().drop_duplicates("bond_code")

        master = c.sql(
            f"""
            SELECT cast(code AS VARCHAR) AS bond_code, cast(underlying_code AS VARCHAR) AS underlying_code_master
            FROM read_parquet('{INSTRUMENT_MASTER_GLOB.replace(chr(92), "/")}', union_by_name=true)
            WHERE code IS NOT NULL
            """
        ).df().drop_duplicates("bond_code")

        bond_daily = c.sql(
            f"""
            SELECT
                substr(symbol, 3) AS bond_code,
                cast(trading_date AS DATE) AS trading_date,
                cast(open AS DOUBLE) AS bond_open,
                cast(high AS DOUBLE) AS bond_high,
                cast(low AS DOUBLE) AS bond_low,
                cast(close AS DOUBLE) AS bond_close,
                cast(volume AS DOUBLE) AS bond_volume,
                cast(amount AS DOUBLE) AS bond_amount,
                source AS bond_source
            FROM read_parquet('{BOND_DAILY_GLOB.replace(chr(92), "/")}', union_by_name=true)
            WHERE adjust = 'NONE'
              AND trading_date BETWEEN DATE '{start_date}' AND DATE '{end_date}'
            QUALIFY row_number() OVER (
                PARTITION BY symbol, trading_date
                ORDER BY CASE WHEN source = 'pytdxdata' THEN 0 ELSE 1 END, collected_at DESC
            ) = 1
            """
        ).df()

        cal = c.sql(
            f"""
            SELECT cast(date AS DATE) AS trading_date
            FROM read_parquet('{ZZ_INDEX_PATH.as_posix()}')
            WHERE cast(date AS DATE) <= DATE '{end_date}'
            ORDER BY 1
            """
        ).df()
    finally:
        c.close()

    for col in ["listing_date", "delisting_date", "maturity_date", "conversion_start", "conversion_end"]:
        terms[col] = pd.to_datetime(terms[col])
    bond_daily["trading_date"] = pd.to_datetime(bond_daily["trading_date"])
    full_cal = pd.DatetimeIndex(pd.to_datetime(cal["trading_date"]))

    # Effective exit date (matching cb_research/panel/build.py + verified_exit_facts)
    terms = terms.merge(master, on="bond_code", how="left")
    window_last = bond_daily.groupby("bond_code")["trading_date"].max().rename("window_last")
    terms = terms.merge(window_last, on="bond_code", how="left")
    terms["effective_exit"] = terms["delisting_date"].mask(
        terms["delisting_date"].notna() & terms["window_last"].notna() & (terms["window_last"] > terms["delisting_date"])
    )
    inferred_mat = terms["effective_exit"].isna() & (terms["maturity_date"] <= pd.Timestamp(end_date))
    terms.loc[inferred_mat, "effective_exit"] = terms.loc[inferred_mat, "maturity_date"]

    verified_f = CB_QUANT_DB_DATA / "exit_sources" / "verified_exit_facts.csv"
    if verified_f.exists():
        facts = pd.read_csv(verified_f, dtype={"bond_code": str})
        last = facts[facts["fact_type"].eq("last_trading_date")].copy()
        last["last_trading_date"] = pd.to_datetime(last["fact_value"], errors="coerce")
        last["known_by_date"] = pd.to_datetime(last["known_by_date"], errors="coerce")
        last = last[last["known_by_date"].le(last["last_trading_date"])].drop_duplicates("bond_code")
        terms = terms.merge(last[["bond_code", "last_trading_date"]], on="bond_code", how="left")
        terms["effective_exit"] = terms["last_trading_date"].fillna(terms["effective_exit"])
        terms = terms.drop(columns=["last_trading_date"])

    # Merge bond_daily with pit_res.daily on (bond_code, trading_date)
    pit_cols = [
        "bond_code",
        "trading_date",
        "underlying_code",
        "conversion_value",
        "premium_pct",
        "reported_conversion_price",
        "em_bond_close",
        "stock_close",
        "raw_implied_cp",
        "pit_conversion_price",
        "prev_pit_cp",
        "cp_pct_chg",
        "cp_step_type",
        "is_spurious_dropped",
        "spurious_reason",
        "spurious_direction",
        "pit_conversion_value",
        "reported_price_value_agrees",
    ]
    p = bond_daily.merge(pit_res.daily[pit_cols], on=["bond_code", "trading_date"], how="outer")
    p = p.merge(terms, on="bond_code", how="left")
    p["underlying_code"] = p["underlying_code"].fillna(p["underlying_code_master"])
    p = p.drop(columns=["underlying_code_master"])

    # Load underlying stock daily data and merge
    u_codes = p["underlying_code"].dropna().unique().tolist()
    stock_df = _load_underlying_daily(u_codes, start_date=start_date, end_date=end_date)
    p = p.merge(stock_df, on=["underlying_code", "trading_date"], how="left")

    # Prefer stock_close_px from stock_df, fall back to valuation_audit stock_close
    p["stock_close"] = p["stock_close_px"].fillna(p["stock_close"])
    p = p.drop(columns=["stock_close_px"])

    # Forward-fill pit_conversion_price across any bond_daily rows where valuation_audit had a gap (causal!)
    p = p.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)
    p["pit_conversion_price"] = p.groupby("bond_code", sort=False)["pit_conversion_price"].ffill()

    # Recompute PIT conversion value and PIT premium_pct using bond_close and stock_close
    p["pit_conversion_value"] = np.where(
        p["stock_close"].notna()
        & (p["stock_close"] > 0)
        & p["pit_conversion_price"].notna()
        & (p["pit_conversion_price"] > 0),
        100.0 * p["stock_close"] / p["pit_conversion_price"],
        np.nan,
    )
    p["pit_premium_pct"] = np.where(
        p["bond_close"].notna()
        & (p["bond_close"] > 0)
        & p["pit_conversion_value"].notna()
        & (p["pit_conversion_value"] > 0),
        (p["bond_close"] / p["pit_conversion_value"] - 1.0) * 100.0,
        np.nan,
    )

    # Bond daily returns (on consecutive quoted sessions within bond, strict session check)
    cal_pos = pd.Series(np.arange(len(full_cal)), index=full_cal)
    p["cal_idx"] = p["trading_date"].map(cal_pos)
    p["prev_cal_idx"] = p.groupby("bond_code", sort=False)["cal_idx"].shift(1)
    p["bond_prev_close"] = p.groupby("bond_code", sort=False)["bond_close"].shift(1)
    adj_sess = (p["cal_idx"] - p["prev_cal_idx"]) == 1
    p["bond_ret"] = np.where(
        adj_sess & p["bond_close"].gt(0) & p["bond_prev_close"].gt(0),
        p["bond_close"] / p["bond_prev_close"] - 1.0,
        np.nan,
    )

    # Mechanical forced-call counter (Step 1b)
    p = compute_mechanical_call_counter(p, clauses_df)

    # Trading age & quality flags
    list_idx = np.searchsorted(full_cal.values, p["listing_date"].fillna(pd.Timestamp(end_date)).values)
    day_idx = np.searchsorted(full_cal.values, p["trading_date"].values)
    p["trading_age"] = day_idx - list_idx
    p["first_5_days"] = (p["trading_age"] >= 0) & (p["trading_age"] < 5) & p["listing_date"].notna()
    p["remaining_years"] = (p["maturity_date"] - p["trading_date"]).dt.days / 365.25

    # Days to effective exit (for descriptive stratification of negative-premium near-exit)
    exit_idx = np.searchsorted(full_cal.values, p["effective_exit"].fillna(pd.Timestamp("2099-12-31")).values)
    p["sessions_to_exit"] = np.where(p["effective_exit"].notna(), exit_idx - day_idx, np.nan)

    p["has_quote"] = p["bond_close"].gt(0) & p["bond_open"].gt(0)
    p["stock_halted"] = p["stock_halted"].fillna(False).astype(bool)
    p["amount_bound"] = p["bond_amount"].fillna(p["bond_volume"] * 10.0 * p["bond_low"])
    p["low_turnover"] = p["amount_bound"].isna() | (p["amount_bound"] < 1_000_000.0)
    p["valuation_inconsistent"] = p["reported_price_value_agrees"].eq(False).fillna(False)
    p["exit_endpoint"] = p["effective_exit"].notna() & (p["trading_date"] >= p["effective_exit"])

    p["eligible_clean"] = (
        p["has_quote"]
        & p["pit_conversion_value"].gt(0)
        & p["pit_premium_pct"].notna()
        & np.isfinite(p["pit_premium_pct"])
        & (p["pit_premium_pct"] > -100.0)
        & (~p["first_5_days"])
        & (~p["stock_halted"])
        & (~p["exit_endpoint"])
        & (~p["valuation_inconsistent"])
    )
    p["bond_ge_100"] = p["bond_close"].ge(100.0)

    # Segment label (S1 / S2 / S3)
    p["segment"] = np.where(
        p["trading_date"] <= pd.Timestamp(SEGMENTS["S1"][1]),
        "S1",
        np.where(p["trading_date"] <= pd.Timestamp(SEGMENTS["S2"][1]), "S2", "S3"),
    )

    if save_outputs:
        PREM_OUT.mkdir(parents=True, exist_ok=True)
        p.to_parquet(PREM_OUT / "daily_panel.parquet", index=False)
        pit_res.steps.to_parquet(PREM_OUT / "conversion_steps.parquet", index=False)
        pit_res.spurious_dropped.to_parquet(PREM_OUT / "spurious_cp_dropped.parquet", index=False)
        clauses_df.to_parquet(PREM_OUT / "parsed_redeem_clauses.parquet", index=False)

    return p, pit_res, clauses_df
