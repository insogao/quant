"""Causal weekly-rebalanced equal-weight small-cap (sg0) index builder (2011-2024).

Construction rules (pre-registered, strictly causal):
1. Universe (2011-2024, strictly < 2025-01-01):
   - 2011-2019: `D:\\quant\\research_reframe\\data\\daily_ext_2011_2019.parquet` (already cleaned:
     no B-shares, no pre-2021-11-15 BSE, deduped re-coded symbols, explicit NULL suspension rows).
   - 2020-2024: `D:\\quant\\research_reframe\\data\\panel.parquet` filtered strictly `< 2025-01-01`
     and cleaned with the exact same `clean_raw_daily_frame` rules (drop B-shares 200/201/900,
     drop pre-2021-11-15 BSE, drop recoded duplicates 300114/000043/000022).
2. Adjusted prices & contiguous returns:
   - `adj_close = close * adj_factor` (`adj_factor` in daily_ext, `factor` in panel; verified
     100.0% identical scale across the 2019-12-31 -> 2020-01-02 seam).
   - Strictly contiguous 1-trading-day adjusted return:
     `ret_1d(i, d) = adj_close(i, d) / adj_close(i, d-1) - 1` ONLY when stock `i` is tradable
     (positive finite close, volume > 0, amount > 0, finite factor > 0, not suspect_action) on
     BOTH `day_id = d` and `day_id = d - 1`.
   - Suspensions are NULL rows: NEVER forward-filled and NEVER treated as zero return.
3. Weekly causal sg0 basket definition:
   - Trailing 20-tradable-day mean `amount` (`amt20`, `min_samples=10`, matching `dataset.py:82`),
     computed strictly over tradable days up to and including day `t` (no lookahead).
   - Rebalance occurs at the close of the last trading day `t_reb` of each ISO calendar week
     `(iso_year, iso_week)` using ONLY data `<= t_reb`.
   - Eligible pool at `t_reb`: stocks tradable on `t_reb` with finite `amt20 > 0` and not
     flagged as `suspect_action`.
   - `sg0` constituents = bottom tercile by `amt20` (`rank(amt20, method='average') / N_elig <= 1/3`).
   - That constituent set is FROZEN and held for all trading days in the NEXT ISO week
     (`t_reb < t <= t_reb_next`).
4. Daily `sg0` return:
   - Equal-weight mean of valid contiguous `ret_1d(i, t)` across members of the currently active
     frozen `sg0` basket that are tradable with valid `ret_1d` on day `t`.
   - Suspended basket members have NULL return and are excluded (never treated as 0%).
   - Peak RSS stays low (~1 GiB) by streaming one calendar year at a time with a compact
     25-tradable-day per-symbol carry buffer.
"""
from __future__ import annotations

import datetime as dt
import gc
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ...data.ext_build.cleaning import (
    HARD_CUTOFF_DATE,
    assert_no_post_cutoff,
    clean_raw_daily_frame,
)

ROOT = Path("D:/quant")
DATA_DIR = ROOT / "research_reframe" / "data"
DAILY_EXT_PATH = DATA_DIR / "daily_ext_2011_2019.parquet"
PANEL_PATH = DATA_DIR / "panel.parquet"
MARKET_DAILY_PATH = DATA_DIR / "market_daily_2011_2024.parquet"

MAX_ALLOWED_DATE = dt.date(2024, 12, 31)
FORBIDDEN_TEST_START = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START = dt.date(2026, 10, 1)
CARRY_OBS = 25  # >= 20 tradable days needed for amt20 + prev-day adj_close


def assert_strict_pre_2025(df: pl.DataFrame, label: str, date_col: str = "date") -> None:
    """Assert no row has date >= 2025-01-01 or >= 2026-10-01."""
    if len(df) == 0:
        return
    max_d = df[date_col].max()
    assert max_d is not None, f"{label}: empty date column"
    assert max_d < FORBIDDEN_TEST_START, f"{label}: read forbidden test date {max_d} >= 2025-01-01"
    assert max_d < FORBIDDEN_HOLDOUT_START, f"{label}: read forbidden holdout date {max_d} >= 2026-10-01"
    assert max_d <= MAX_ALLOWED_DATE, f"{label}: max date {max_d} > {MAX_ALLOWED_DATE}"


def load_market_calendar(market_daily_path: Path = MARKET_DAILY_PATH) -> pl.DataFrame:
    """Load canonical 2011-2024 trading calendar and EW market series from market_daily."""
    mkt = (
        pl.scan_parquet(market_daily_path)
        .filter((pl.col("scope") == "market") & (pl.col("date") < pl.lit(FORBIDDEN_TEST_START)))
        .select("date", "day_id", "ew_ret", "aw_ret", "n_tradable", "n_listed", "n_suspended")
        .sort("date")
        .collect()
    )
    assert_strict_pre_2025(mkt, "market_daily_calendar")
    return mkt


def _load_clean_tradable_year(year: int, cal_map: pl.DataFrame) -> pl.DataFrame:
    """Load one calendar year of cleaned tradable A-share rows (strictly < 2025-01-01).

    Returns columns: `symbol, date, day_id, adj_close, amount, suspect` (tradable rows only).
    Suspended rows (NULL / volume<=0 / amount<=0) are excluded so they are never treated as 0 return.
    """
    assert 2011 <= year <= 2024, f"Refusing out-of-range year {year}"
    lo = dt.date(year, 1, 1)
    hi = dt.date(year + 1, 1, 1)

    if year <= 2019:
        raw = (
            pl.scan_parquet(DAILY_EXT_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select(
                "symbol",
                "date",
                "is_tradable",
                "adj_close",
                "amount",
                "volume",
                "close",
                "adj_factor",
                "suspect_action_v2",
            )
            .collect(engine="streaming")
        )
        assert_strict_pre_2025(raw, f"daily_ext_{year}")
        valid = (
            pl.col("is_tradable").fill_null(False)
            & pl.col("adj_close").is_finite()
            & (pl.col("adj_close") > 0.0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0.0)
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0.0)
        )
        df = raw.filter(valid).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("adj_close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("suspect_action_v2").fill_null(False).cast(pl.Boolean).alias("suspect"),
        )
    else:
        raw = (
            pl.scan_parquet(PANEL_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select("symbol", "date", "open", "high", "low", "close", "volume", "amount", "factor", "suspect_action")
            .collect(engine="streaming")
        )
        assert_strict_pre_2025(raw, f"panel_{year}")
        # Apply identical universe cleaning as daily_ext_2011_2019 (no B-shares, no pre-BSE, no recode dups)
        cleaned, _ = clean_raw_daily_frame(raw, cutoff=HARD_CUTOFF_DATE)
        valid = (
            pl.col("close").is_finite()
            & (pl.col("close") > 0.0)
            & pl.col("factor").is_finite()
            & (pl.col("factor") > 0.0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0.0)
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0.0)
        )
        df = cleaned.filter(valid).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            (pl.col("close").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_close"),
            pl.col("amount").cast(pl.Float64),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean).alias("suspect"),
        )

    out = df.join(cal_map, on="date", how="inner").select(
        "symbol", "date", "day_id", "adj_close", "amount", "suspect"
    )
    return out.sort(["symbol", "date"])


def compute_sg0_index_from_tradable_frame(
    tradable_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    *,
    amt_window: int = 20,
    amt_min_samples: int = 10,
    tercile_cutoff: float = 1.0 / 3.0,
) -> pl.DataFrame:
    """Pure, self-contained causal sg0 index builder on a tradable stock panel (used for unit tests & verification).

    `tradable_df` columns: `symbol, date, day_id, adj_close, amount, suspect`.
    `calendar_df` columns: `date, day_id` (sorted ascending by date).
    """
    assert_strict_pre_2025(tradable_df, "sg0_input_tradable")
    assert_strict_pre_2025(calendar_df, "sg0_input_calendar")

    cal = (
        calendar_df.select(pl.col("date").cast(pl.Date), pl.col("day_id").cast(pl.Int32))
        .sort("date")
        .with_columns(
            pl.col("date").dt.iso_year().alias("iso_year"),
            pl.col("date").dt.week().alias("iso_week"),
        )
    )
    # Last trading day of each ISO week is a rebalance date
    week_last = (
        cal.group_by(["iso_year", "iso_week"])
        .agg(pl.col("day_id").max().alias("reb_day_id"))
        .sort("reb_day_id")
    )
    reb_day_set = set(week_last["reb_day_id"].to_list())

    # Map every trading day to the strictly preceding rebalance day (causal!)
    cal_days = cal["day_id"].to_list()
    cal_dates = cal["date"].to_list()
    active_reb_day: list[int | None] = []
    last_reb: int | None = None
    for d_id in cal_days:
        active_reb_day.append(last_reb)
        if d_id in reb_day_set:
            last_reb = d_id

    # Compute strictly contiguous 1-day adjusted return & causal trailing 20-tradable-day mean amount
    work = tradable_df.sort(["symbol", "day_id"]).with_columns(
        pl.col("day_id").shift(1).over("symbol").alias("_prev_day_id"),
        pl.col("adj_close").shift(1).over("symbol").alias("_prev_adj_close"),
        pl.col("suspect").shift(1).over("symbol").fill_null(False).alias("_prev_suspect"),
        pl.col("amount")
        .rolling_mean(window_size=amt_window, min_samples=amt_min_samples)
        .over("symbol")
        .alias("amt20"),
    )
    is_contig = (
        pl.col("_prev_day_id").is_not_null()
        & ((pl.col("day_id") - pl.col("_prev_day_id")) == 1)
        & (~pl.col("suspect"))
        & (~pl.col("_prev_suspect"))
        & pl.col("_prev_adj_close").is_finite()
        & (pl.col("_prev_adj_close") > 0.0)
    )
    work = work.with_columns(
        pl.when(is_contig)
        .then(pl.col("adj_close") / pl.col("_prev_adj_close") - 1.0)
        .otherwise(None)
        .alias("ret_1d")
    )

    # Extract sg0 membership strictly at each rebalance day using ONLY data <= reb_day_id
    reb_rows = work.filter(
        pl.col("day_id").is_in(list(reb_day_set))
        & (~pl.col("suspect"))
        & pl.col("amt20").is_not_null()
        & pl.col("amt20").is_finite()
        & (pl.col("amt20") > 0.0)
    )
    reb_baskets: dict[int, set[str]] = {}
    if len(reb_rows) > 0:
        ranked = reb_rows.with_columns(
            (pl.col("amt20").rank(method="average").over("day_id") / pl.len().over("day_id")).alias("_pct_rank")
        ).filter(pl.col("_pct_rank") <= tercile_cutoff)
        for grp in ranked.partition_by("day_id", as_dict=False):
            d_key = int(grp["day_id"][0])
            reb_baskets[d_key] = set(grp["symbol"].to_list())

    # Group valid daily returns by day_id
    valid_ret_df = work.filter(pl.col("ret_1d").is_not_null() & pl.col("ret_1d").is_finite()).select(
        "day_id", "symbol", "ret_1d"
    )
    ret_by_day: dict[int, tuple[list[str], np.ndarray]] = {}
    if len(valid_ret_df) > 0:
        for grp in valid_ret_df.partition_by("day_id", as_dict=False):
            d_key = int(grp["day_id"][0])
            ret_by_day[d_key] = (grp["symbol"].to_list(), grp["ret_1d"].to_numpy())

    out_rows: list[dict[str, Any]] = []
    nav = 1.0
    for d_date, d_id, reb_id in zip(cal_dates, cal_days, active_reb_day):
        basket = reb_baskets.get(reb_id) if reb_id is not None else None
        n_members = len(basket) if basket is not None else 0
        sg0_ret: float | None = None
        n_valid = 0
        if basket and d_id in ret_by_day:
            syms, rets = ret_by_day[d_id]
            vals = [float(r) for s, r in zip(syms, rets) if s in basket]
            n_valid = len(vals)
            if n_valid > 0:
                sg0_ret = float(np.mean(vals))
                nav *= 1.0 + sg0_ret
        out_rows.append(
            {
                "date": d_date,
                "day_id": int(d_id),
                "active_reb_day_id": int(reb_id) if reb_id is not None else None,
                "is_rebalance_day": bool(d_id in reb_day_set),
                "n_sg0_members": int(n_members),
                "n_sg0_valid_ret": int(n_valid),
                "sg0_ret": sg0_ret,
                "sg0_nav": float(nav) if sg0_ret is not None else None,
            }
        )

    return pl.DataFrame(
        out_rows,
        schema={
            "date": pl.Date,
            "day_id": pl.Int32,
            "active_reb_day_id": pl.Int32,
            "is_rebalance_day": pl.Boolean,
            "n_sg0_members": pl.Int32,
            "n_sg0_valid_ret": pl.Int32,
            "sg0_ret": pl.Float64,
            "sg0_nav": pl.Float64,
        },
    )


def build_sg0_index_2011_2024(
    output_path: Path | None = None,
    *,
    amt_window: int = 20,
    amt_min_samples: int = 10,
    tercile_cutoff: float = 1.0 / 3.0,
) -> pl.DataFrame:
    """Build the full 2011-2024 causal sg0 index streaming one calendar year at a time (RSS <= 2 GiB)."""
    mkt = load_market_calendar()
    cal = (
        mkt.select("date", "day_id")
        .sort("date")
        .with_columns(
            pl.col("date").dt.iso_year().alias("iso_year"),
            pl.col("date").dt.week().alias("iso_week"),
        )
    )
    cal_map = cal.select("date", "day_id")

    # Last trading day of each ISO week across 2011-2024
    week_last = (
        cal.group_by(["iso_year", "iso_week"])
        .agg(pl.col("day_id").max().alias("reb_day_id"))
        .sort("reb_day_id")
    )
    reb_day_set = set(week_last["reb_day_id"].to_list())

    cal_days = cal["day_id"].to_list()
    cal_dates = cal["date"].to_list()
    day_to_active_reb: dict[int, int | None] = {}
    last_reb: int | None = None
    for d_id in cal_days:
        day_to_active_reb[int(d_id)] = last_reb
        if d_id in reb_day_set:
            last_reb = int(d_id)

    carry = pl.DataFrame(
        schema={
            "symbol": pl.Utf8,
            "date": pl.Date,
            "day_id": pl.Int32,
            "adj_close": pl.Float64,
            "amount": pl.Float64,
            "suspect": pl.Boolean,
        }
    )

    reb_baskets: dict[int, set[str]] = {}
    out_rows: list[dict[str, Any]] = []
    sg0_nav = 1.0

    for year in range(2011, 2025):
        yr_df = _load_clean_tradable_year(year, cal_map)
        yr_min_day = int(cal.filter(pl.col("date").dt.year() == year)["day_id"].min())
        yr_max_day = int(cal.filter(pl.col("date").dt.year() == year)["day_id"].max())

        comb = pl.concat([carry, yr_df], how="vertical").sort(["symbol", "day_id"])

        comb = comb.with_columns(
            pl.col("day_id").shift(1).over("symbol").alias("_prev_day_id"),
            pl.col("adj_close").shift(1).over("symbol").alias("_prev_adj_close"),
            pl.col("suspect").shift(1).over("symbol").fill_null(False).alias("_prev_suspect"),
            pl.col("amount")
            .rolling_mean(window_size=amt_window, min_samples=amt_min_samples)
            .over("symbol")
            .alias("amt20"),
        )
        is_contig = (
            pl.col("_prev_day_id").is_not_null()
            & ((pl.col("day_id") - pl.col("_prev_day_id")) == 1)
            & (~pl.col("suspect"))
            & (~pl.col("_prev_suspect"))
            & pl.col("_prev_adj_close").is_finite()
            & (pl.col("_prev_adj_close") > 0.0)
        )
        comb = comb.with_columns(
            pl.when(is_contig)
            .then(pl.col("adj_close") / pl.col("_prev_adj_close") - 1.0)
            .otherwise(None)
            .alias("ret_1d")
        )

        # Restrict to current year for baskets and daily sg0 returns
        yr_enriched = comb.filter((pl.col("day_id") >= yr_min_day) & (pl.col("day_id") <= yr_max_day))

        # Build rebalance baskets strictly on rebalance days in this year
        yr_reb_days = [d for d in range(yr_min_day, yr_max_day + 1) if d in reb_day_set]
        reb_rows = yr_enriched.filter(
            pl.col("day_id").is_in(yr_reb_days)
            & (~pl.col("suspect"))
            & pl.col("amt20").is_not_null()
            & pl.col("amt20").is_finite()
            & (pl.col("amt20") > 0.0)
        )
        if len(reb_rows) > 0:
            ranked = reb_rows.with_columns(
                (pl.col("amt20").rank(method="average").over("day_id") / pl.len().over("day_id")).alias("_pct_rank")
            ).filter(pl.col("_pct_rank") <= tercile_cutoff)
            for grp in ranked.partition_by("day_id", as_dict=False):
                d_key = int(grp["day_id"][0])
                reb_baskets[d_key] = set(grp["symbol"].to_list())

        # Compute daily equal-weight return of frozen active basket
        valid_ret = yr_enriched.filter(pl.col("ret_1d").is_not_null() & pl.col("ret_1d").is_finite()).select(
            "day_id", "symbol", "ret_1d"
        )
        ret_by_day: dict[int, tuple[list[str], np.ndarray]] = {}
        if len(valid_ret) > 0:
            for grp in valid_ret.partition_by("day_id", as_dict=False):
                d_key = int(grp["day_id"][0])
                ret_by_day[d_key] = (grp["symbol"].to_list(), grp["ret_1d"].to_numpy())

        yr_cal = cal.filter((pl.col("day_id") >= yr_min_day) & (pl.col("day_id") <= yr_max_day)).sort("day_id")
        for d_date, d_id in zip(yr_cal["date"].to_list(), yr_cal["day_id"].to_list()):
            reb_id = day_to_active_reb[int(d_id)]
            basket = reb_baskets.get(reb_id) if reb_id is not None else None
            n_members = len(basket) if basket is not None else 0
            sg0_ret: float | None = None
            n_valid = 0
            if basket and int(d_id) in ret_by_day:
                syms, rets = ret_by_day[int(d_id)]
                vals = [float(r) for s, r in zip(syms, rets) if s in basket]
                n_valid = len(vals)
                if n_valid > 0:
                    sg0_ret = float(np.mean(vals))
                    sg0_nav *= 1.0 + sg0_ret
            out_rows.append(
                {
                    "date": d_date,
                    "day_id": int(d_id),
                    "active_reb_day_id": int(reb_id) if reb_id is not None else None,
                    "is_rebalance_day": bool(int(d_id) in reb_day_set),
                    "n_sg0_members": int(n_members),
                    "n_sg0_valid_ret": int(n_valid),
                    "sg0_ret": sg0_ret,
                    "sg0_nav": float(sg0_nav) if sg0_ret is not None else None,
                }
            )

        # Keep compact carry buffer: last CARRY_OBS tradable rows per symbol
        carry = (
            comb.select("symbol", "date", "day_id", "adj_close", "amount", "suspect")
            .group_by("symbol", maintain_order=False)
            .tail(CARRY_OBS)
            .sort(["symbol", "day_id"])
        )
        # Drop old baskets no longer needed (keep only the last rebalance basket of this year for Jan next year)
        if yr_reb_days:
            last_yr_reb = max(yr_reb_days)
            reb_baskets = {k: v for k, v in reb_baskets.items() if k == last_yr_reb}

        del yr_df, comb, yr_enriched, reb_rows, valid_ret, ret_by_day
        gc.collect()

    sg0_df = pl.DataFrame(
        out_rows,
        schema={
            "date": pl.Date,
            "day_id": pl.Int32,
            "active_reb_day_id": pl.Int32,
            "is_rebalance_day": pl.Boolean,
            "n_sg0_members": pl.Int32,
            "n_sg0_valid_ret": pl.Int32,
            "sg0_ret": pl.Float64,
            "sg0_nav": pl.Float64,
        },
    )

    # Join EW market return and compute EW NAV (aligned from first valid ew_ret)
    merged = sg0_df.join(
        mkt.select("date", "ew_ret", "aw_ret", "n_tradable", "n_listed", "n_suspended"),
        on="date",
        how="left",
    ).sort("date")

    ew_rets = merged["ew_ret"].to_numpy()
    ew_navs = np.full(len(ew_rets), np.nan, dtype=np.float64)
    nav_e = 1.0
    for idx_i, r in enumerate(ew_rets):
        if np.isfinite(r):
            nav_e *= 1.0 + float(r)
            ew_navs[idx_i] = nav_e
    merged = merged.with_columns(pl.Series("ew_nav", ew_navs))
    assert_strict_pre_2025(merged, "sg0_index_output")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.write_parquet(output_path, compression="zstd")

    return merged
