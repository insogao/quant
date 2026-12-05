"""Strictly causal pattern definitions (P1, P2, P3, P5, P6; P4 dropped) and trailing payoffs.

Frozen pre-registered pattern definitions (evaluated at day t close on tradable, non-suspect rows;
suspended rows NEVER trigger):

- P1 (Run-up then shrink-volume pullback):
    On contiguous tradable sessions [t-5..t] (no suspensions in t-5..t, no suspect_action in t-4..t):
    (a) ret_1d > 0 on at least 2 of the previous 3 trading days {t-3, t-2, t-1};
    (b) ret_1d(t) < 0 (down today);
    (c) amount(t) < mean(amount(t-5), ..., amount(t-1)) (today's turnover below prior 5-day mean).

- P2 (5-day loser / short-term reversal):
    Valid contiguous ret_5d(i, t) (all 6 sessions t-5..t tradable, no suspect_action in t-4..t),
    in the bottom 10% (decile) cross-sectionally on day t:
    rank_asc(ret_5d(i, t)) / N_valid(t) <= 0.10 (requiring N_valid(t) >= 100).

- P3 (Close at a 60-day high):
    Tradable on day t with suspect_action(t) == False, at least 60 tradable observations up to and
    including day t (excluding suspended days from the count), and
    adj_close(i, t) >= max(previous 59 tradable adj_close observations).

- P4 (Limit-up previous day):
    DROPPED per L7_SYNTHESIS_v1.0 Ruling 5 (S4 saw test-year data).

- P5 (Gap-down open recovered by the close):
    Contiguous tradable sessions t-1 and t (no suspect_action at t-1 or t):
    overnight(i, t) = adj_open(i, t) / adj_close(i, t-1) - 1 <= -0.01 (gap-down >= 1.0%)
    AND ret_1d(i, t) = adj_close(i, t) / adj_close(i, t-1) - 1 >= 0.0 (recovered by close).

- P6 (Industry leader):
    Non-NULL PIT sw_l1, valid contiguous ret_5d(i, t), within an industry-day having >= 20 valid
    stocks, in the top 5% of ret_5d within (date=t, sw_l1):
    rank_desc(ret_5d(i, t)) <= ceil(0.05 * N_ind_valid(t, sw_l1)).

Trailing payoff window (exact causal embargo for H5 label `hold_resid5`, `label_end = s + 6`):
- For day t, trailing payoff `TP_k(t)` aggregates ONLY triggers on days s in `[t - 25, t - 6]`,
  because every such trigger has `label_end = s + 6 <= t` (fully realised by day t open).
- At SW-L1 industry level, `TP_{k, g}(t)` additionally requires:
  (a) `sw_l1 == g` (non-NULL),
  (b) `sw_era(s) == sw_era(t)` (never cross taxonomy breaks on 2014-02-21 or 2021-07-30),
  (c) at least `min_cell_triggers = 10` valid triggers in `(g, [t-25, t-6])`.

Plain SW-L1 industry momentum baseline:
- On day t, for each non-NULL PIT sw_l1 industry g:
  trailing 20-day equal-weight industry return `ind_ret20(g, t)` = prod_{s=t-19}^{t} (1 + ew_ret(g, s)) - 1,
  requiring all 20 trading days strictly within the same SW taxonomy era as day t and >= 5 valid
  stocks/day in g.
- Target = next 5-day industry residual return `ind_fwd5(g, t)` = mean of `hold_resid5(i, t)`
  across eligible stocks in industry g on day t (requiring >= 5 valid stocks in g on day t).
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

PATTERN_NAMES: tuple[str, ...] = ("P1", "P2", "P3", "P5", "P6")

PATTERN_DESCRIPTIONS: dict[str, str] = {
    "P1": "Run-up then shrink-volume pullback (up >=2 of t-3..t-1, down today, amount < prior 5d mean)",
    "P2": "5-day loser (bottom decile cross-sectional contiguous 5-day return)",
    "P3": "Close at a 60-day high (adj_close >= max of prior 59 tradable closes)",
    "P5": "Gap-down open recovered by close (overnight <= -1.0% and ret_1d >= 0.0%)",
    "P6": "Industry leader (top 5% 5-day return within PIT SW-L1 industry, N_ind >= 20)",
}

TRAILING_LAG_START: int = 25  # inclusive: t - 25
TRAILING_LAG_END: int = 6     # inclusive: t - 6 (label_end = (t-6)+6 = t)
MIN_IND_CELL_TRIGGERS: int = 10
MIN_MKT_CELL_TRIGGERS: int = 10
IND_MOM_WINDOW: int = 20
MIN_IND_STOCKS_FOR_MOM: int = 5


def compute_pattern_flags(panel: pl.DataFrame) -> pl.DataFrame:
    """Attach strictly causal boolean columns P1, P2, P3, P5, P6 to `panel`.

    All triggers are strictly False on suspended rows and suspect_action rows.
    """
    df = panel.sort(["symbol", "day_id"])

    # --- P1: up >= 2 of t-3..t-1, down today, amount(t) < mean(amount(t-5..t-1)) ---
    # Require contiguous tradable sessions t-5..t so amount_mean5 and ret_1d(t-3..t) have no halt gaps.
    p1_contig = (
        pl.all_horizontal(
            [pl.col("is_tradable").shift(k).over("symbol").fill_null(False) for k in range(0, 6)]
        )
        & ((pl.col("day_id") - pl.col("day_id").shift(5).over("symbol")) == 5)
        & (~pl.any_horizontal(
            [pl.col("suspect_action").shift(k).over("symbol").fill_null(True) for k in range(0, 5)]
        ))
    )
    r_m1 = pl.col("ret_1d").shift(1).over("symbol")
    r_m2 = pl.col("ret_1d").shift(2).over("symbol")
    r_m3 = pl.col("ret_1d").shift(3).over("symbol")
    up_cnt_prev3 = (
        (r_m1 > 0.0).cast(pl.Int8)
        + (r_m2 > 0.0).cast(pl.Int8)
        + (r_m3 > 0.0).cast(pl.Int8)
    )
    amt_mean_prev5 = (
        pl.col("amount").shift(1).over("symbol")
        + pl.col("amount").shift(2).over("symbol")
        + pl.col("amount").shift(3).over("symbol")
        + pl.col("amount").shift(4).over("symbol")
        + pl.col("amount").shift(5).over("symbol")
    ) / 5.0

    p1_expr = (
        p1_contig
        & r_m1.is_not_null()
        & r_m2.is_not_null()
        & r_m3.is_not_null()
        & pl.col("ret_1d").is_not_null()
        & (up_cnt_prev3 >= 2)
        & (pl.col("ret_1d") < 0.0)
        & (pl.col("amount") < amt_mean_prev5)
    ).fill_null(False)

    # --- P5: gap-down open (overnight <= -1%) recovered by close (ret_1d >= 0) ---
    p5_expr = (
        pl.col("is_tradable")
        & (~pl.col("suspect_action"))
        & pl.col("overnight").is_not_null()
        & pl.col("ret_1d").is_not_null()
        & (pl.col("overnight") <= -0.01)
        & (pl.col("ret_1d") >= 0.0)
    ).fill_null(False)

    df = df.with_columns(
        p1_expr.alias("P1"),
        p5_expr.alias("P5"),
    )

    # --- P3: close at a 60-day high (strictly over tradable observations, no suspended rows) ---
    trad_for_p3 = (
        df.filter(pl.col("is_tradable") & pl.col("adj_close").is_not_null() & pl.col("adj_close").is_finite())
        .select("symbol", "day_id", "adj_close", "suspect_action")
        .sort(["symbol", "day_id"])
    )
    prev59_max = (
        pl.col("adj_close")
        .shift(1)
        .rolling_max(window_size=59, min_samples=59)
        .over("symbol")
    )
    p3_flags = trad_for_p3.with_columns(
        (
            (~pl.col("suspect_action"))
            & prev59_max.is_not_null()
            & (pl.col("adj_close") >= prev59_max)
        )
        .fill_null(False)
        .alias("P3")
    ).select("symbol", "day_id", "P3")

    df = df.join(p3_flags, on=["symbol", "day_id"], how="left").with_columns(
        pl.col("P3").fill_null(False)
    )

    # --- P2: 5-day loser (bottom decile cross-sectional ret_5d) ---
    valid_r5 = pl.col("is_tradable") & (~pl.col("suspect_action")) & pl.col("ret_5d").is_not_null() & pl.col("ret_5d").is_finite()
    df = df.with_columns(
        pl.when(valid_r5).then(pl.col("ret_5d")).otherwise(None).alias("_r5_valid")
    )
    n_day_r5 = pl.col("_r5_valid").count().over("day_id")
    rank_asc_day = pl.col("_r5_valid").rank(method="average", descending=False).over("day_id")
    p2_expr = (
        valid_r5
        & (n_day_r5 >= 100)
        & ((rank_asc_day / n_day_r5.cast(pl.Float64)) <= 0.10)
    ).fill_null(False)

    # --- P6: industry leader (top 5% 5-day return within PIT SW-L1, N_ind >= 20) ---
    valid_r5_ind = valid_r5 & pl.col("sw_l1").is_not_null()
    df = df.with_columns(
        pl.when(valid_r5_ind).then(pl.col("ret_5d")).otherwise(None).alias("_r5_ind")
    )
    n_ind_r5 = pl.col("_r5_ind").count().over(["day_id", "sw_l1"])
    rank_desc_ind = pl.col("_r5_ind").rank(method="min", descending=True).over(["day_id", "sw_l1"])
    top5_cutoff = (n_ind_r5.cast(pl.Float64) * 0.05).ceil()
    p6_expr = (
        valid_r5_ind
        & (n_ind_r5 >= 20)
        & (rank_desc_ind <= top5_cutoff)
    ).fill_null(False)

    df = df.with_columns(
        p2_expr.alias("P2"),
        p6_expr.alias("P6"),
    ).drop(["_r5_valid", "_r5_ind"])

    # Hard guard: zero triggers on suspended rows
    susp_trig = df.filter(pl.col("is_suspended")).select(
        [pl.col(p).sum().alias(p) for p in PATTERN_NAMES]
    ).row(0)
    assert all(x == 0 for x in susp_trig), f"Suspended rows triggered patterns: {susp_trig}"

    return df


def build_market_pattern_series(
    panel_with_patterns: pl.DataFrame,
    pattern: str,
    *,
    universe: str = "ex_open_limit",
    lag_start: int = TRAILING_LAG_START,
    lag_end: int = TRAILING_LAG_END,
    min_trailing_triggers: int = MIN_MKT_CELL_TRIGGERS,
) -> pl.DataFrame:
    """Build daily market-level `(TP_k(t), R_k(t))` series for one pattern.

    Strictly uses calendar `day_id` units:
    - For day `t` (`day_id = t`), `TP_k(t)` = trigger-weighted mean of `hold_resid5(i, s)` across
      all eligible pattern-`k` triggers on days `s in [t - lag_start, t - lag_end]`
      (default `[t-25, t-6]`, where every `label_end = s + 6 <= t`).
    - `R_k(t)` = mean `hold_resid5(i, t)` across eligible pattern-`k` triggers on day `t`.
    - Also computes `TP_k_daymean(t)` (equal-day-weighted mean over `[t-25, t-6]`) for sensitivity.
    """
    if universe not in ("ex_open_limit", "all"):
        raise ValueError(f"Unknown universe: {universe}")

    # Complete sorted market calendar
    cal = (
        panel_with_patterns.select("day_id", "date", "sw_era")
        .unique(subset=["day_id"])
        .sort("day_id")
    )
    day_ids = cal["day_id"].to_numpy()
    n_days = len(day_ids)
    # Verify day_id is contiguous 0..n_days-1 (or map via index)
    if n_days == 0:
        raise ValueError("Empty calendar")
    day_min = int(day_ids[0])
    assert np.array_equal(day_ids, np.arange(day_min, day_min + n_days, dtype=day_ids.dtype)), (
        "day_id must be contiguous integers"
    )

    elig = pl.col(pattern) & pl.col("hold_resid5").is_not_null() & pl.col("hold_resid5").is_finite()
    if universe == "ex_open_limit":
        elig = elig & pl.col("ex_open_limit").fill_null(False)

    daily_agg = (
        panel_with_patterns.filter(elig)
        .group_by("day_id")
        .agg(
            pl.len().cast(pl.Int64).alias("n_trig"),
            pl.col("hold_resid5").sum().cast(pl.Float64).alias("sum_payoff"),
            pl.col("hold_resid5").mean().cast(pl.Float64).alias("mean_payoff"),
        )
    )
    joined = cal.join(daily_agg, on="day_id", how="left").sort("day_id")

    n_arr = joined["n_trig"].fill_null(0).to_numpy().astype(np.int64)
    sum_arr = joined["sum_payoff"].fill_null(0.0).to_numpy().astype(np.float64)
    mean_arr = joined["mean_payoff"].to_numpy().astype(np.float64)  # NaN when n_trig == 0

    tp_arr = np.full(n_days, np.nan, dtype=np.float64)
    tp_daymean_arr = np.full(n_days, np.nan, dtype=np.float64)
    tr_cnt_arr = np.zeros(n_days, dtype=np.int64)
    valid_day = np.isfinite(mean_arr)

    # Direct window slice over [t - lag_start, t - lag_end] (exact, zero prefix-sum float drift)
    for idx in range(n_days):
        lo = idx - lag_start
        hi = idx - lag_end  # inclusive
        if lo < 0 or hi < lo:
            continue
        # Double-check embargo: hi == idx - lag_end <= idx - 6 => label_end <= idx
        cnt = int(n_arr[lo : hi + 1].sum())
        tr_cnt_arr[idx] = cnt
        if cnt >= min_trailing_triggers:
            tp_arr[idx] = float(sum_arr[lo : hi + 1].sum()) / cnt
            v_slice = valid_day[lo : hi + 1]
            dcnt = int(v_slice.sum())
            if dcnt > 0:
                tp_daymean_arr[idx] = float(mean_arr[lo : hi + 1][v_slice].sum()) / dcnt

    return pl.DataFrame(
        {
            "day_id": cal["day_id"],
            "date": cal["date"],
            "sw_era": cal["sw_era"],
            "n_trig": joined["n_trig"].fill_null(0).cast(pl.Int64),
            "trailing_n_trig": pl.Series(tr_cnt_arr, dtype=pl.Int64),
            "tp": pl.Series(tp_arr, dtype=pl.Float64),
            "tp_daymean": pl.Series(tp_daymean_arr, dtype=pl.Float64),
            "payoff": pl.Series(mean_arr, dtype=pl.Float64),
        }
    )


def build_industry_pattern_cells(
    panel_with_patterns: pl.DataFrame,
    pattern: str,
    *,
    universe: str = "ex_open_limit",
    lag_start: int = TRAILING_LAG_START,
    lag_end: int = TRAILING_LAG_END,
    min_cell_triggers: int = MIN_IND_CELL_TRIGGERS,
) -> pl.DataFrame:
    """Build SW-L1 industry x day `(TP_{k,g}(t), R_{k,g}(t))` cells strictly within SW taxonomy eras.

    Rules:
    - Drops `sw_l1 IS NULL` (never pools NULL industries).
    - Computes trailing payoff over `s in [t - lag_start, t - lag_end]` strictly within the SAME
      `sw_era` as day `t` (zero window straddling across 2014-02-21 or 2021-07-30).
    - Retains cells where `trailing_n_trig >= min_cell_triggers` (default 10) AND day-`t` has >= 1
      valid trigger (`payoff` is finite).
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
    day_min = int(day_ids[0])
    assert np.array_equal(day_ids, np.arange(day_min, day_min + n_days, dtype=day_ids.dtype))
    eras = cal["sw_era"].to_list()
    dates = cal["date"].to_list()

    # Map each era to its contiguous [era_start_idx, era_end_idx] range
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
            pl.col("hold_resid5").mean().cast(pl.Float64).alias("mean_payoff"),
            pl.col("sw_map_status").first().alias("sw_map_status"),
        )
        .sort(["sw_era", "sw_l1", "day_id"])
    )

    out_rows: list[dict[str, object]] = []
    # Process strictly within each (sw_era, sw_l1) so no window ever crosses a taxonomy break
    for (era_key, sw_code), grp in ind_daily.group_by(["sw_era", "sw_l1"], maintain_order=True):
        e_lo, e_hi = era_bounds[era_key]
        e_len = e_hi - e_lo + 1
        n_vec = np.zeros(e_len, dtype=np.int64)
        s_vec = np.zeros(e_len, dtype=np.float64)
        m_vec = np.full(e_len, np.nan, dtype=np.float64)

        g_days = grp["day_id"].to_numpy() - day_min - e_lo
        n_vec[g_days] = grp["n_trig"].to_numpy()
        s_vec[g_days] = grp["sum_payoff"].to_numpy()
        m_vec[g_days] = grp["mean_payoff"].to_numpy()
        map_status = grp["sw_map_status"][0]

        for local_i in g_days:
            lo = int(local_i) - lag_start
            hi = int(local_i) - lag_end
            # Require full trailing window strictly inside the same SW taxonomy era!
            if lo < 0 or hi < lo:
                continue
            tr_cnt = int(n_vec[lo : hi + 1].sum())
            if tr_cnt < min_cell_triggers:
                continue
            pay = float(m_vec[local_i])
            if not math.isfinite(pay):
                continue
            tp_val = float(s_vec[lo : hi + 1].sum()) / tr_cnt
            g_idx = e_lo + int(local_i)
            out_rows.append(
                {
                    "day_id": int(day_ids[g_idx]),
                    "date": dates[g_idx],
                    "sw_era": era_key,
                    "sw_l1": sw_code,
                    "sw_map_status": map_status,
                    "n_trig": int(n_vec[local_i]),
                    "trailing_n_trig": tr_cnt,
                    "tp": tp_val,
                    "payoff": pay,
                }
            )

    if not out_rows:
        return pl.DataFrame(
            schema={
                "day_id": pl.Int32,
                "date": pl.Date,
                "sw_era": pl.Utf8,
                "sw_l1": pl.Utf8,
                "sw_map_status": pl.Utf8,
                "n_trig": pl.Int64,
                "trailing_n_trig": pl.Int64,
                "tp": pl.Float64,
                "payoff": pl.Float64,
            }
        )

    return pl.DataFrame(out_rows).with_columns(pl.col("day_id").cast(pl.Int32)).sort(["day_id", "sw_l1"])


def build_industry_momentum_baseline(
    panel: pl.DataFrame,
    *,
    universe: str = "ex_open_limit",
    mom_window: int = IND_MOM_WINDOW,
    min_stocks: int = MIN_IND_STOCKS_FOR_MOM,
) -> pl.DataFrame:
    """Plain SW-L1 industry momentum baseline (Ruling 5).

    Trailing 20-day equal-weight SW-L1 industry return (days [t-19..t], strictly within the same
    SW taxonomy era as day t, zero cross-era straddling) predicting next 5-day SW-L1 industry
    residual return (`mean(hold_resid5)` on day t).
    """
    if universe not in ("ex_open_limit", "all"):
        raise ValueError(f"Unknown universe: {universe}")

    cal = panel.select("day_id", "date", "sw_era").unique(subset=["day_id"]).sort("day_id")
    day_ids = cal["day_id"].to_numpy()
    day_min = int(day_ids[0])
    n_days = len(day_ids)
    assert np.array_equal(day_ids, np.arange(day_min, day_min + n_days, dtype=day_ids.dtype))
    eras = cal["sw_era"].to_list()
    dates = cal["date"].to_list()

    era_bounds: dict[str, tuple[int, int]] = {}
    for idx, era in enumerate(eras):
        if era not in era_bounds:
            era_bounds[era] = (idx, idx)
        else:
            era_bounds[era] = (era_bounds[era][0], idx)

    # 1. Daily equal-weight industry return (strictly causal at day t close)
    valid_ret = (
        pl.col("is_tradable")
        & (~pl.col("suspect_action"))
        & pl.col("sw_l1").is_not_null()
        & pl.col("ret_1d").is_not_null()
        & pl.col("ret_1d").is_finite()
    )
    ind_ret_daily = (
        panel.filter(valid_ret)
        .group_by(["sw_era", "sw_l1", "day_id"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_ret"),
            pl.col("ret_1d").mean().cast(pl.Float64).alias("ew_ret"),
            pl.col("sw_map_status").first().alias("sw_map_status"),
        )
        .filter(pl.col("n_ret") >= min_stocks)
    )

    # 2. Forward 5-day industry residual return (mean hold_resid5 on day t)
    valid_fwd = (
        pl.col("is_tradable")
        & pl.col("sw_l1").is_not_null()
        & pl.col("hold_resid5").is_not_null()
        & pl.col("hold_resid5").is_finite()
    )
    if universe == "ex_open_limit":
        valid_fwd = valid_fwd & pl.col("ex_open_limit").fill_null(False)

    ind_fwd_daily = (
        panel.filter(valid_fwd)
        .group_by(["sw_era", "sw_l1", "day_id"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_fwd"),
            pl.col("hold_resid5").mean().cast(pl.Float64).alias("fwd_resid5"),
        )
        .filter(pl.col("n_fwd") >= min_stocks)
    )

    merged = (
        ind_ret_daily.join(ind_fwd_daily, on=["sw_era", "sw_l1", "day_id"], how="left")
        .sort(["sw_era", "sw_l1", "day_id"])
    )

    out_rows: list[dict[str, object]] = []
    for (era_key, sw_code), grp in merged.group_by(["sw_era", "sw_l1"], maintain_order=True):
        e_lo, e_hi = era_bounds[era_key]
        e_len = e_hi - e_lo + 1
        log1p_vec = np.full(e_len, np.nan, dtype=np.float64)
        fwd_vec = np.full(e_len, np.nan, dtype=np.float64)
        nfwd_vec = np.zeros(e_len, dtype=np.int64)

        g_days = grp["day_id"].to_numpy() - day_min - e_lo
        ew_vals = grp["ew_ret"].to_numpy()
        log1p_vec[g_days] = np.log1p(np.clip(ew_vals, -0.99, None))
        fwd_vals = grp["fwd_resid5"].to_numpy()
        fwd_vec[g_days] = fwd_vals
        nfwd_vec[g_days] = grp["n_fwd"].fill_null(0).to_numpy()
        map_status = grp["sw_map_status"][0]

        valid_mask = np.isfinite(log1p_vec)

        for local_i in range(mom_window - 1, e_len):
            lo = local_i - (mom_window - 1)
            hi = local_i
            # Require all 20 trading days strictly inside the same SW era
            if int(valid_mask[lo : hi + 1].sum()) < mom_window:
                continue
            fwd_val = float(fwd_vec[local_i])
            if not math.isfinite(fwd_val):
                continue
            ret20 = float(math.expm1(float(log1p_vec[lo : hi + 1].sum())))
            g_idx = e_lo + local_i
            out_rows.append(
                {
                    "day_id": int(day_ids[g_idx]),
                    "date": dates[g_idx],
                    "sw_era": era_key,
                    "sw_l1": sw_code,
                    "sw_map_status": map_status,
                    "n_fwd": int(nfwd_vec[local_i]),
                    "tp": ret20,
                    "payoff": fwd_val,
                }
            )

    if not out_rows:
        return pl.DataFrame(
            schema={
                "day_id": pl.Int32,
                "date": pl.Date,
                "sw_era": pl.Utf8,
                "sw_l1": pl.Utf8,
                "sw_map_status": pl.Utf8,
                "n_fwd": pl.Int64,
                "tp": pl.Float64,
                "payoff": pl.Float64,
            }
        )

    return pl.DataFrame(out_rows).with_columns(pl.col("day_id").cast(pl.Int32)).sort(["day_id", "sw_l1"])
