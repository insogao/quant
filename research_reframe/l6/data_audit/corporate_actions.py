"""Fixed corporate-action detector replacing the dead `suspect_action = gap_flag & ~factor_known`.

Motivation (`L6_SYNTHESIS_v1.0.md` §1 Ruling 4):
- In `research_reframe/dataset.py:76`, `suspect_action = gap_flag & ~factor_known`.
- Because `all.parquet` contains a `1900-01-01` baseline row for every symbol, backward
  as-of join yields `factor_known == True` for 100% of rows, making `suspect_action`
  identically `False` (dead code).
- This module provides a standalone, strictly causal detector that flags days where the
  gap between consecutive adjusted closes exceeds the as-of board price limit (plus a
  configurable tick-rounding tolerance) while the adjustment factor did not change.
- Existing pipelines (`dataset.py`, L5 scripts) are NOT modified.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

CHINEXT_20PCT_DATE = dt.date(2020, 8, 24)


def board_price_limit_expr(
    symbol_col: str = "symbol",
    date_col: str = "date",
) -> pl.Expr:
    """Strictly as-of A-share board daily price-limit ratio (no lookahead, no current ST list).

    Rules:
    - BSE (`.XBSE` / `.BJ`): 30% (`0.30`)
    - STAR (`688*` / `689*`): 20% (`0.20`)
    - ChiNext (`30*`, i.e., `300*` / `301*` / `302*` on SZSE) on or after `2020-08-24`: 20% (`0.20`); before: 10% (`0.10`)
    - Main board (all others): 10% (`0.10`)
    """
    sym = pl.col(symbol_col)
    d = pl.col(date_col)
    is_bse = sym.str.ends_with("XBSE") | sym.str.ends_with(".BJ")
    is_star = sym.str.starts_with("688") | sym.str.starts_with("689")
    is_chinext = sym.str.starts_with("300") | sym.str.starts_with("301") | sym.str.starts_with("302")
    return (
        pl.when(is_bse)
        .then(pl.lit(0.30, dtype=pl.Float64))
        .when(is_star | (is_chinext & (d >= pl.lit(CHINEXT_20PCT_DATE))))
        .then(pl.lit(0.20, dtype=pl.Float64))
        .otherwise(pl.lit(0.10, dtype=pl.Float64))
    )


def detect_unadjusted_corporate_actions(
    df: pl.DataFrame,
    *,
    tol: float = 0.015,
    factor_change_eps: float = 1e-6,
    require_contiguous: bool = False,
    exclude_first_n_obs: int = 0,
    min_active_amount: float | None = None,
    symbol_col: str = "symbol",
    date_col: str = "date",
    close_col: str = "close",
    factor_col: str = "factor",
    day_id_col: str | None = "day_id",
    factor_known_col: str | None = "factor_known",
) -> pl.DataFrame:
    """Flag days where consecutive adjusted closes jump beyond the board limit with no factor change.

    Parameters
    ----------
    df:
        Input daily panel containing at least `symbol_col`, `date_col`, `close_col`, `factor_col`.
        Rows do not need to be pre-sorted; output is sorted by `[symbol_col, date_col]`.
    tol:
        Tolerance margin above the board price limit (default `0.015`, matching `dataset.py:75`
        to prevent 0.01-yuan tick rounding on low-priced stocks from triggering false positives).
    factor_change_eps:
        Threshold on `|factor_ratio - 1|` below which the adjustment factor is deemed unchanged.
    require_contiguous:
        If True (requires `day_id_col` in `df`), only flag consecutive market sessions
        (`day_id_t - day_id_{t-1} == 1`). Default False so post-halt unadjusted splits are also caught.
    exclude_first_n_obs:
        Optionally suppress flagging on the first `n` observed rows of symbols whose first
        observed date is strictly after the dataset's earliest date (i.e., post-start IPOs,
        which have relaxed/no price limits in their initial days). Default `0` (flag all).
    min_active_amount:
        If provided and `amount` column exists, treat only rows with `amount > min_active_amount`
        as valid price observations when forming consecutive closes (prevents halted zero-amount
        placeholder rows from masking or fabricating jumps).

    Returns
    -------
    pl.DataFrame sorted by `[symbol_col, date_col]` with added columns:
    - `board_limit`: as-of board daily price limit (`0.10`, `0.20`, or `0.30`)
    - `factor_ratio`: `factor_t / factor_{t-1}` (1.0 on symbol's first row)
    - `factor_unchanged`: `|factor_ratio - 1| <= factor_change_eps`
    - `actual_action`: `|factor_ratio - 1| > factor_change_eps`
    - `adj_close_calc`: `close * factor` (Float64)
    - `adj_close_gap`: `adj_close_t / adj_close_{t-1} - 1` (Float64, NULL on first obs)
    - `is_contiguous_day`: True iff `day_id_t - day_id_{t-1} == 1` (NULL if no `day_id_col`)
    - `suspect_action_v2`: primary boolean flag — `True` when `|adj_close_gap| > board_limit + tol`
      and `factor_unchanged` (plus missing/non-positive factor if `factor_known_col` is present
      and False).
    """
    if tol < 0.0:
        raise ValueError(f"tol must be >= 0, got {tol}")
    if factor_change_eps < 0.0:
        raise ValueError(f"factor_change_eps must be >= 0, got {factor_change_eps}")
    if exclude_first_n_obs < 0:
        raise ValueError(f"exclude_first_n_obs must be >= 0, got {exclude_first_n_obs}")

    has_day_id = day_id_col is not None and day_id_col in df.columns
    if require_contiguous and not has_day_id:
        raise ValueError(f"require_contiguous=True requires column {day_id_col!r} in df")

    has_fk = factor_known_col is not None and factor_known_col in df.columns
    has_amt = min_active_amount is not None and "amount" in df.columns

    work = df.sort([symbol_col, date_col])
    if len(work) == 0:
        return work.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("board_limit"),
            pl.lit(None, dtype=pl.Float64).alias("factor_ratio"),
            pl.lit(None, dtype=pl.Boolean).alias("factor_unchanged"),
            pl.lit(None, dtype=pl.Boolean).alias("actual_action"),
            pl.lit(None, dtype=pl.Float64).alias("adj_close_calc"),
            pl.lit(None, dtype=pl.Float64).alias("adj_close_gap"),
            pl.lit(None, dtype=pl.Boolean).alias("is_contiguous_day"),
            pl.lit(None, dtype=pl.Boolean).alias("suspect_action_v2"),
        )

    c_f64 = pl.col(close_col).cast(pl.Float64)
    fac_f64 = pl.col(factor_col).cast(pl.Float64)

    if has_fk:
        fk_expr = pl.col(factor_known_col).cast(pl.Boolean).fill_null(False) & fac_f64.is_finite() & (fac_f64 > 0.0)
    else:
        fk_expr = fac_f64.is_finite() & (fac_f64 > 0.0)

    active_expr = fk_expr & c_f64.is_finite() & (c_f64 > 0.0)
    if has_amt:
        active_expr = active_expr & (pl.col("amount").cast(pl.Float64) > float(min_active_amount))

    work = work.with_columns(
        board_price_limit_expr(symbol_col, date_col).alias("board_limit"),
        fk_expr.alias("_fk_ok"),
        active_expr.alias("_active_ok"),
        pl.when(active_expr).then(c_f64 * fac_f64).otherwise(None).alias("adj_close_calc"),
        pl.when(active_expr).then(fac_f64).otherwise(None).alias("_eff_factor"),
    )

    # Carry forward last active adjusted close / factor strictly causally (t-1 or earlier active day)
    # Only evaluate gap on active rows so halted rows don't break consecutive-active comparisons.
    prev_adj_close = pl.col("adj_close_calc").forward_fill().shift(1).over(symbol_col)
    prev_factor = pl.col("_eff_factor").forward_fill().shift(1).over(symbol_col)

    if has_day_id:
        eff_day = pl.when(pl.col("_active_ok")).then(pl.col(day_id_col)).otherwise(None)
        prev_day = eff_day.forward_fill().shift(1).over(symbol_col)
        contig_expr = (pl.col("_active_ok") & (pl.col(day_id_col) - prev_day == 1)).fill_null(False)
    else:
        contig_expr = pl.lit(None, dtype=pl.Boolean)

    work = work.with_columns(
        pl.when(pl.col("_active_ok") & prev_factor.is_not_null() & (prev_factor > 0.0))
        .then(pl.col("_eff_factor") / prev_factor)
        .otherwise(1.0)
        .alias("factor_ratio"),
        pl.when(pl.col("_active_ok") & prev_adj_close.is_not_null() & (prev_adj_close > 0.0))
        .then(pl.col("adj_close_calc") / prev_adj_close - 1.0)
        .otherwise(None)
        .alias("adj_close_gap"),
        contig_expr.alias("is_contiguous_day"),
    )

    work = work.with_columns(
        ((pl.col("factor_ratio") - 1.0).abs() <= factor_change_eps).alias("factor_unchanged"),
        ((pl.col("factor_ratio") - 1.0).abs() > factor_change_eps).alias("actual_action"),
    )

    exceeds = (
        pl.col("adj_close_gap").is_not_null()
        & pl.col("adj_close_gap").is_finite()
        & (pl.col("adj_close_gap").abs() > (pl.col("board_limit") + float(tol)))
    )
    flag = exceeds & pl.col("factor_unchanged")
    if require_contiguous:
        flag = flag & pl.col("is_contiguous_day")

    if exclude_first_n_obs > 0:
        min_market_date = work[date_col].min()
        work = work.with_columns(
            pl.col(date_col).min().over(symbol_col).alias("_sym_first_date"),
            pl.int_range(0, pl.len()).over(symbol_col).alias("_sym_obs_idx"),
        )
        is_post_start_ipo_early = (pl.col("_sym_first_date") > pl.lit(min_market_date)) & (
            pl.col("_sym_obs_idx") < int(exclude_first_n_obs)
        )
        flag = flag & ~is_post_start_ipo_early
        work = work.drop(["_sym_first_date", "_sym_obs_idx"])

    # Also flag missing/invalid factor on otherwise active rows so missing factors are never silently ignored
    if has_fk:
        flag = flag | (~pl.col("_fk_ok"))

    return work.with_columns(flag.fill_null(False).alias("suspect_action_v2")).drop(
        ["_fk_ok", "_active_ok", "_eff_factor"]
    )


def window_contaminated_by_suspect(suspect: np.ndarray, window: int) -> np.ndarray:
    """Return boolean `[S, T]` mask indicating whether `[t - window + 1, t]` contains any suspect day.

    Per `L6_SYNTHESIS_v1.0.md` §1 Ruling 4: any window containing a flagged day is set to NaN.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    sus = np.asarray(suspect, dtype=bool)
    if sus.ndim != 2:
        raise ValueError(f"Expected 2D [S, T] array, got shape {sus.shape}")
    cs = np.cumsum(sus.astype(np.int32), axis=1)
    win_cnt = cs.copy()
    if window < sus.shape[1]:
        win_cnt[:, window:] = cs[:, window:] - cs[:, :-window]
    return win_cnt > 0
