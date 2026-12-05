"""Unified 2011-2021 daily panel loader for L7 Module P Step 1.

Binding constraints:
- Strictly <= 2021-12-31 (NEVER reads >= 2022-01-01, >= 2025-01-01, >= 2026-10-01; asserted).
- Excludes B-shares (`200*`, `201*`, `900*`), pre-launch BSE (`< 2021-11-15`), and audited duplicate
  re-coded securities (`300114`, `000043`, `000022`), reusing `data/ext_build/cleaning.py`.
- Suspended rows are explicit NULLs (never zero return, no forward-fill, no interpolation).
  Zero-volume / zero-amount placeholder bars in `panel.parquet` are converted to explicit NULL
  suspended rows.
- Point-in-time Shenwan Level-1 industry via `l5/e0/sw_pit.py` (`sw_industry_pit.parquet`, filtered
  strictly `<= 2021-12-31`, with audited code-rename unification preserving `start_date`).
- Shenwan L1 taxonomy eras explicitly tagged (`SW2003`, `SW2014`, `SW2021`), with 1-to-1 SW2021
  continuity flags per L7_SYNTHESIS_v1.0 Ruling 8.
- Forward payoff `hold_resid5` matches `dataset.py:114-120` exactly, with explicit contiguous
  tradable-session verification across `s+1..s+6` (no labels over suspensions or past 2021-12-31).
- Forward `ex_open_limit` flag matches `execution_v2.py:15-28` (known at `s+1` open; strictly
  causal for triggers at `s <= t-6`).
"""
from __future__ import annotations

import datetime as dt
import gc
from pathlib import Path
from typing import Any

import polars as pl

from ...data.ext_build.cleaning import (
    BSE_LAUNCH_DATE,
    CHINEXT_20PCT_DATE,
    RECODE_DROP_TO_CANONICAL,
    SW_RECODE_MAP,
    assert_no_post_cutoff,
    attach_sw_pit_unified,
    board_price_limit_expr,
    clean_raw_daily_frame,
    expand_suspensions,
    is_b_share_expr,
)
from ...dataset import OUT
from ...l5.e0.sw_pit import DEFAULT_PARQUET as SW_PIT_PARQUET

# Hard date boundaries for Module P Step 1 (L7_SYNTHESIS_v1.0 Ruling 5)
MAX_STEP1_DATE: dt.date = dt.date(2021, 12, 31)
FORBIDDEN_STEP1_START: dt.date = dt.date(2022, 1, 1)
FORBIDDEN_TEST_START: dt.date = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START: dt.date = dt.date(2026, 10, 1)

EXT_PATH: Path = OUT / "data" / "daily_ext_2011_2019.parquet"
PANEL_PATH: Path = OUT / "data" / "panel.parquet"

# Shenwan L1 taxonomy era cutoffs (verified in sw_industry_pit.parquet & DAILY_EXT_REPORT.md §4)
SW2014_START: dt.date = dt.date(2014, 2, 21)
SW2021_START: dt.date = dt.date(2021, 7, 30)

# Codes retired or split at 2014-02-21 (SW2003 -> SW2014) or 2021-07-30 (SW2014 -> SW2021).
# All other active SW-L1 codes retain 1-to-1 code identity into SW2021.
SW_NON_ONE_TO_ONE_CODES: frozenset[str] = frozenset(
    {
        # SW2003 retired/split on 2014-02-21:
        "250000",  # 建筑建材 -> split into 610000 (建筑材料) + 620000 (建筑装饰)
        "260000",  # 机械设备(旧) -> split into 630000 (电气设备) + 640000 (机械设备)
        "310000",  # 交运设备 -> split into 280000 (汽车) + 650000 (国防军工)
        "320000",  # 信息设备 -> split into 730000 (通信) + 710000 (计算机)
        "440000",  # 金融服务 -> split into 480000 (银行) + 490000 (非银金融)
        "470000",  # 信息服务 -> split into 710000 (计算机) + 720000 (传媒)
        # SW2014 retired/split on 2021-07-30:
        "210000",  # 采掘 -> split into 740000 (煤炭) + 750000 (石油石化)
    }
)

# Codes with partial boundary carve-out on 2021-07-30 (retained code, minor spin-off to 760000/770000)
SW_PARTIAL_SPINOFF_CODES: frozenset[str] = frozenset(
    {
        "410000",  # 公用事业 -> spun off 760000 (环保) on 2021-07-30
    }
)


def assert_step1_dates(df: pl.DataFrame, label: str, date_col: str = "date") -> None:
    """Hard assertion that no date >= 2022-01-01 (and never >= 2025-01-01 or >= 2026-10-01)."""
    if len(df) == 0:
        return
    max_d = df[date_col].max()
    assert max_d is not None, f"{label}: null max {date_col}"
    assert max_d < FORBIDDEN_STEP1_START, (
        f"{label}: Step 1 date boundary violated: max={max_d} >= {FORBIDDEN_STEP1_START}"
    )
    assert max_d < FORBIDDEN_TEST_START, f"{label}: test boundary violated: max={max_d}"
    assert max_d < FORBIDDEN_HOLDOUT_START, f"{label}: holdout boundary violated: max={max_d}"
    assert max_d <= MAX_STEP1_DATE, f"{label}: max={max_d} > {MAX_STEP1_DATE}"


def sw_era_expr(date_col: str = "date") -> pl.Expr:
    """Assign Shenwan L1 taxonomy era (`SW2003`, `SW2014`, `SW2021`) by trading date."""
    d = pl.col(date_col)
    return (
        pl.when(d < pl.lit(SW2014_START))
        .then(pl.lit("SW2003"))
        .when(d < pl.lit(SW2021_START))
        .then(pl.lit("SW2014"))
        .otherwise(pl.lit("SW2021"))
    )


def sw2021_mapping_status_expr(sw_col: str = "sw_l1") -> pl.Expr:
    """Tag SW-L1 code continuity to SW2021 per L7_SYNTHESIS_v1.0 Ruling 8."""
    c = pl.col(sw_col)
    return (
        pl.when(c.is_null())
        .then(pl.lit("missing"))
        .when(c.is_in(sorted(SW_NON_ONE_TO_ONE_CODES)))
        .then(pl.lit("split_or_retired"))
        .when(c.is_in(sorted(SW_PARTIAL_SPINOFF_CODES)))
        .then(pl.lit("one_to_one_with_2021_spinoff"))
        .otherwise(pl.lit("one_to_one"))
    )


def compute_returns_and_labels(panel: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal adjusted prices/returns, `hold_resid5`, and `ex_open_limit`.

    Input `panel` must be a complete symbol x calendar frame over each symbol's active span with:
    `symbol`, `date`, `day_id` (0..T-1 contiguous market trading days), `open`, `high`, `low`,
    `close`, `volume`, `amount`, `adj_factor`, `is_suspended`, `is_tradable`, `suspect_action`,
    `sw_l1`.

    Hard guarantees:
    - Suspended rows (`is_suspended == True`) have strictly NULL prices, returns, and labels.
    - Contiguous 1-day return `ret_1d(i, t)` requires BOTH `t-1` and `t` tradable (`day_id` diff 1)
      and `suspect_action(t) == False` and `suspect_action(t-1) == False`.
    - Contiguous 5-day return `ret_5d(i, t)` requires ALL 6 sessions `t-5..t` tradable (zero
      suspensions in `[t-5, t]`) and zero `suspect_action` in `[t-4, t]`.
    - `overnight(i, t) = adj_open(i, t) / adj_close(i, t-1) - 1` requires contiguous tradable
      `t-1` and `t` and `suspect_action(t) == False`.
    - `hold_exec5(i, s) = adj_open(i, s+6) / adj_open(i, s+1) - 1` requires ALL 6 forward
      sessions `s+1..s+6` contiguous, tradable, finite `adj_open > 0`, and `suspect_action == False`,
      plus `is_tradable(i, s) == True`.
    - `hold_resid5(i, s) = hold_exec5(i, s) - mean_j(hold_exec5(j, s))` (exact `dataset.py:114-120`).
    - `ex_open_limit(i, s)` (forward execution metadata, known at `s+1` open; NEVER a feature at `s`):
      True iff session `s+1` is contiguous, tradable (`amount > 0`), and `open(s+1)` is NOT at the
      board upper price limit OR possible 5% ST upper limit (matching `execution_v2.py:18-28`).
    """
    df = panel.sort(["symbol", "day_id"])

    # Enforce strict NULLs on suspended rows (never zero return, never forward-filled)
    trad = (
        pl.col("is_tradable").fill_null(False)
        & (~pl.col("is_suspended").fill_null(True))
        & pl.col("open").is_finite() & (pl.col("open") > 0.0)
        & pl.col("high").is_finite() & (pl.col("high") > 0.0)
        & pl.col("low").is_finite() & (pl.col("low") > 0.0)
        & pl.col("close").is_finite() & (pl.col("close") > 0.0)
        & pl.col("volume").is_finite() & (pl.col("volume") > 0.0)
        & pl.col("amount").is_finite() & (pl.col("amount") > 0.0)
        & pl.col("adj_factor").is_finite() & (pl.col("adj_factor") > 0.0)
    )
    df = df.with_columns(
        trad.alias("is_tradable"),
        (~trad).alias("is_suspended"),
        pl.col("suspect_action").fill_null(False).alias("suspect_action"),
    ).with_columns(
        pl.when(pl.col("is_tradable")).then(pl.col("open")).otherwise(None).alias("open"),
        pl.when(pl.col("is_tradable")).then(pl.col("high")).otherwise(None).alias("high"),
        pl.when(pl.col("is_tradable")).then(pl.col("low")).otherwise(None).alias("low"),
        pl.when(pl.col("is_tradable")).then(pl.col("close")).otherwise(None).alias("close"),
        pl.when(pl.col("is_tradable")).then(pl.col("volume")).otherwise(None).alias("volume"),
        pl.when(pl.col("is_tradable")).then(pl.col("amount")).otherwise(None).alias("amount"),
    ).with_columns(
        (pl.col("open") * pl.col("adj_factor")).alias("adj_open"),
        (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
    )

    # Strict contiguous 1-day and 5-day causal returns (no bridging over suspensions!)
    prev1_day = pl.col("day_id").shift(1).over("symbol")
    prev1_trad = pl.col("is_tradable").shift(1).over("symbol").fill_null(False)
    prev1_bad = pl.col("suspect_action").shift(1).over("symbol").fill_null(True)
    contig_1 = (
        pl.col("is_tradable")
        & prev1_trad
        & ((pl.col("day_id") - prev1_day) == 1)
        & (~pl.col("suspect_action"))
        & (~prev1_bad)
    )

    # All 6 sessions t-5..t must be contiguous and tradable; no suspect_action in t-4..t
    prev5_day = pl.col("day_id").shift(5).over("symbol")
    all6_trad = pl.all_horizontal(
        [pl.col("is_tradable").shift(k).over("symbol").fill_null(False) for k in range(0, 6)]
    )
    any5_bad = pl.any_horizontal(
        [pl.col("suspect_action").shift(k).over("symbol").fill_null(True) for k in range(0, 5)]
    )
    contig_5 = all6_trad & ((pl.col("day_id") - prev5_day) == 5) & (~any5_bad)

    df = df.with_columns(
        pl.when(contig_1)
        .then(pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0)
        .otherwise(None)
        .alias("ret_1d"),
        pl.when(contig_1)
        .then(pl.col("adj_open") / pl.col("adj_close").shift(1).over("symbol") - 1.0)
        .otherwise(None)
        .alias("overnight"),
        pl.when(pl.col("is_tradable") & (~pl.col("suspect_action")))
        .then(pl.col("close") / pl.col("open") - 1.0)
        .otherwise(None)
        .alias("intraday"),
        pl.when(contig_5)
        .then(pl.col("adj_close") / pl.col("adj_close").shift(5).over("symbol") - 1.0)
        .otherwise(None)
        .alias("ret_5d"),
    )

    # Forward execution eligibility at s+1 open (`ex_open_limit`, matching execution_v2.py:18-28)
    prev_raw_close = pl.col("close").shift(1).over("symbol")
    prev_fac = pl.col("adj_factor").shift(1).over("symbol")
    contig_prev = pl.col("is_tradable") & prev1_trad & ((pl.col("day_id") - prev1_day) == 1)
    ref_px = (prev_raw_close.round(2) * prev_fac) / pl.col("adj_factor")

    sym = pl.col("symbol")
    d = pl.col("date")
    special = (
        sym.str.contains("XBSE")
        | sym.str.starts_with("688")
        | sym.str.starts_with("689")
        | ((sym.str.starts_with("300") | sym.str.starts_with("301") | sym.str.starts_with("302"))
           & (d >= pl.lit(CHINEXT_20PCT_DATE)))
    )
    rate = (
        pl.when(sym.str.contains("XBSE"))
        .then(0.30)
        .when(special)
        .then(0.20)
        .otherwise(0.10)
    )
    board_px = ((ref_px * (1.0 + rate) * 100.0 + 0.500000001).floor() / 100.0)
    st5_px = ((ref_px * 1.05 * 100.0 + 0.500000001).floor() / 100.0)
    open_board = contig_prev & ((pl.col("open") - board_px).abs() < 0.0051)
    open_st5 = contig_prev & (~special) & ((pl.col("open") - st5_px).abs() < 0.0051)
    curr_open_upper = (open_board | open_st5).fill_null(False)

    # Shift s+1 execution condition back to signal day s (label metadata only, known at s+1 open)
    next1_contig = (pl.col("day_id").shift(-1).over("symbol") - pl.col("day_id")) == 1
    next1_trad = pl.col("is_tradable").shift(-1).over("symbol").fill_null(False)
    next1_open_upper = curr_open_upper.shift(-1).over("symbol").fill_null(True)
    ex_open_limit = (
        pl.col("is_tradable")
        & next1_contig
        & next1_trad
        & (~next1_open_upper)
    )

    # Forward payoff `hold_resid5` (exact dataset.py:114-120 with explicit suspension contiguity)
    fwd6_contig = (pl.col("day_id").shift(-6).over("symbol") - pl.col("day_id")) == 6
    fwd6_all_trad = pl.all_horizontal(
        [pl.col("is_tradable").shift(-k).over("symbol").fill_null(False) for k in range(1, 7)]
    )
    fwd6_any_bad = pl.any_horizontal(
        [pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, 7)]
    )
    valid_h5 = pl.col("is_tradable") & fwd6_contig & fwd6_all_trad & (~fwd6_any_bad)

    df = df.with_columns(
        ex_open_limit.alias("ex_open_limit"),
        pl.when(valid_h5)
        .then(pl.col("adj_open").shift(-6).over("symbol") / pl.col("adj_open").shift(-1).over("symbol") - 1.0)
        .otherwise(None)
        .alias("hold_exec5"),
        (pl.col("day_id") + 6).cast(pl.Int32).alias("label_end"),
    ).with_columns(
        (pl.col("hold_exec5") - pl.col("hold_exec5").mean().over("date")).alias("hold_resid5"),
        sw_era_expr("date").alias("sw_era"),
        sw2021_mapping_status_expr("sw_l1").alias("sw_map_status"),
    )

    return df


def load_unified_2011_2021(
    ext_path: Path = EXT_PATH,
    panel_path: Path = PANEL_PATH,
    sw_parquet: Path = SW_PIT_PARQUET,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load, clean, unify, and label 2011-2021 daily panel strictly <= 2021-12-31.

    Returns `(df, audit_info)` where `df` has strictly causal returns, PIT SW-L1,
    `hold_resid5`, and `ex_open_limit`.
    """
    # 1. Load daily_ext_2011_2019 (strictly <= 2019-12-31 < 2022-01-01)
    ext_raw = (
        pl.scan_parquet(ext_path)
        .filter(pl.col("date") <= pl.lit(MAX_STEP1_DATE))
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
    assert_step1_dates(ext_raw, "daily_ext_2011_2019")
    assert ext_raw.filter(is_b_share_expr("symbol")).height == 0, "B-shares found in daily_ext!"

    # 2. Load panel.parquet filtered STRICTLY <= 2021-12-31 (predicate pushdown)
    pan_raw = (
        pl.scan_parquet(panel_path)
        .filter(pl.col("date") <= pl.lit(MAX_STEP1_DATE))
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
    assert_step1_dates(pan_raw, "panel_2020_2021")

    # Clean panel_2020_2021 using identical ext_build rules (B-shares, pre-launch BSE, recode dups)
    pan_clean, pan_clean_counts = clean_raw_daily_frame(
        pan_raw,
        cutoff=FORBIDDEN_STEP1_START,
        recode_drop_map=RECODE_DROP_TO_CANONICAL,
    )
    del pan_raw
    gc.collect()
    assert pan_clean.filter(is_b_share_expr("symbol")).height == 0, "B-shares remain in panel!"

    # Identify zero-volume / zero-amount suspended placeholder rows in panel_2020_2021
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

    # Build unified 2011-2021 calendar (strictly <= 2021-12-31)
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
    assert_step1_dates(cal_dates, "unified_calendar")

    # Separate 2020-2021 calendar for suspension expansion of panel_2020_2021
    cal_2020_2021 = cal_dates.filter(pl.col("date") >= pl.lit(dt.date(2020, 1, 1)))

    # For 2020-2021 active spans: include stocks active at end of 2019 if they trade again in 2020-2021,
    # or start at first valid 2020-2021 trade through last valid 2020-2021 trade.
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
            .then(pl.lit(cal_2020_2021["date"].min()))
            .otherwise(pl.col("pan_first"))
            .alias("span_start"),
            pl.col("pan_last").alias("span_end"),
        )
        .select("symbol", "span_start", "span_end")
    )

    pan_expanded = expand_suspensions(
        pan_traded.select("symbol", "date", "open", "high", "low", "close", "volume", "amount"),
        cal_2020_2021,
        pan_spans,
    )
    # Re-attach adj_factor & suspect_action for traded 2020-2021 rows
    pan_meta = pan_traded.select("symbol", "date", "adj_factor", "suspect_action")
    pan_expanded = pan_expanded.join(pan_meta, on=["symbol", "date"], how="left").with_columns(
        pl.col("suspect_action").fill_null(False)
    )

    # Attach strictly PIT SW-L1 to 2020-2021 using sw_industry_pit.parquet (cutoff < 2022-01-01)
    sw_df = (
        pl.scan_parquet(sw_parquet)
        .filter(pl.col("start_date") <= pl.lit(MAX_STEP1_DATE))
        .collect(engine="streaming")
    )
    assert_step1_dates(sw_df, "sw_industry_pit", date_col="start_date")
    pan_expanded = attach_sw_pit_unified(
        pan_expanded,
        sw_df,
        recode_map=SW_RECODE_MAP,
        cutoff=FORBIDDEN_STEP1_START,
    )

    # Align schema of ext_2011_2019 and pan_2020_2021 and concatenate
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

    assert_step1_dates(combined, "combined_2011_2021")

    # Compute returns, forward labels, ex_open_limit, and era tags
    labeled = compute_returns_and_labels(combined)
    del combined
    gc.collect()

    # Final safety assertions
    assert_step1_dates(labeled, "labeled_2011_2021")
    assert labeled.filter(is_b_share_expr("symbol")).height == 0
    # Suspended rows must have strictly NULL returns and labels
    susp_check = labeled.filter(pl.col("is_suspended")).select(
        pl.col("close").is_not_null().sum().alias("c"),
        pl.col("ret_1d").is_not_null().sum().alias("r1"),
        pl.col("ret_5d").is_not_null().sum().alias("r5"),
        pl.col("hold_resid5").is_not_null().sum().alias("h5"),
    ).row(0)
    assert susp_check == (0, 0, 0, 0), f"Non-null values on suspended rows: {susp_check}"

    # Verify last 6 calendar days of 2021 have strictly NULL hold_resid5 (no 2022 price leak)
    max_day_id = int(cal_dates["day_id"].max())
    tail_nonnull = labeled.filter(
        (pl.col("day_id") > max_day_id - 6) & pl.col("hold_resid5").is_not_null()
    ).height
    assert tail_nonnull == 0, f"Leak into 2022: {tail_nonnull} rows in last 6 days have hold_resid5"

    audit = {
        "min_date": str(labeled["date"].min()),
        "max_date": str(labeled["date"].max()),
        "n_trading_days": int(cal_dates.height),
        "n_symbols": int(labeled["symbol"].n_unique()),
        "n_rows_total": int(labeled.height),
        "n_rows_tradable": int(labeled.filter(pl.col("is_tradable")).height),
        "n_rows_suspended": int(labeled.filter(pl.col("is_suspended")).height),
        "n_rows_valid_hold_resid5_all": int(labeled.filter(pl.col("hold_resid5").is_not_null()).height),
        "n_rows_valid_hold_resid5_ex_open_limit": int(
            labeled.filter(pl.col("hold_resid5").is_not_null() & pl.col("ex_open_limit")).height
        ),
        "pan_2020_2021_cleaning": pan_clean_counts,
        "pan_2020_2021_zero_vol_converted_to_null": int(n_pan_zero_vol),
        "sw_l1_null_tradable_rows": int(
            labeled.filter(pl.col("is_tradable") & pl.col("sw_l1").is_null()).height
        ),
    }
    return labeled, audit
