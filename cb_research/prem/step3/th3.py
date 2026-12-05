"""Step 3 Part 3 — T-H3 (PREREG v1.0 §5): Tail-Session Buy (14:50-14:55 VWAP) to Next-Morning Sell (09:35 / 10:00 VWAP).

Exact pre-registered specification:
- Development window: 2025-12-01..2026-09-30 ONLY (204 trading days). Never touch >= 2026-10-01.
  (Uses 2025-11 from `2025.parquet` strictly as causal warm-up for 20-day rolling partial-day stock amount.)
- Signal uses data <= 14:54 only — specifically <= 14:49 (`mod_min <= 889`) for the primary test so
  there is ZERO look-ahead overlap with `14:50-14:55 VWAP` (`mod_min 891..895`, strictly after 14:50:00
  and strictly before the 14:57-15:00 closing auction). A sensitivity using <= 14:54 signal with
  `14:55-14:56 VWAP` entry is also computed as a diagnostic.
- Two pre-declared exit variants inside Holm family m = 2:
  1. Next trading day `09:35 VWAP` (`09:31..09:35`, `mod_min 571..575`)
  2. Next trading day `10:00 VWAP` (`09:56..10:00`, `mod_min 596..600`)
- Own baselines & controls:
  * Unconditional tail-overnight baseline for all eligible bonds (>= 100)
  * Matched random-entry control matched on date (time) and 14:49 premium tier (100 seeded draws + exact cell expectation)
- Costs: measured half-spread (`cb_research/costs.py` by prior-day t-1 amount bin) + 0.5 bps/side commission
  (reusing `cb_intraday/core.py:net_bps`), plus 2x spread stress.
- Measured return distribution explicitly reported to evaluate the "1-2 points per trade" claim.
- Logged to `D:/quant/research_reframe/research_log/attempts.jsonl` (`trial_family="cb_prem_step3"`).
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from cb_research.factors import residual_signal
from cb_research.prem.config import (
    ALLOWED_STOCK_1M_MONTHS,
    MINUTE_END,
    MINUTE_START,
    QUANT_ROOT,
    assert_not_sealed,
    current_rss_gb,
    list_safe_qmt_minute_files,
)
from cb_research.prem.step3.common import (
    INTRADAY_COMMISSION_BPS,
    STEP3_OUT,
    assert_max_date_not_sealed,
    compute_portfolio_metrics,
    day_clustered_mean_stats,
    holm_bonferroni,
    log_step3_record,
    newey_west_mean_t,
    trade_net_bps,
)

PREM_TIER_BINS = [-np.inf, 0.0, 10.0, 20.0, 30.0, 50.0, np.inf]
PREM_TIER_LABELS = ["<0%", "0-10%", "10-20%", "20-30%", "30-50%", "50%+"]


def _epoch_day_bounds(start_iso: str, end_iso: str) -> tuple[int, int]:
    assert_not_sealed(end_iso)
    epoch = pd.Timestamp("1970-01-01")
    d0 = int((pd.Timestamp(start_iso) - epoch).days)
    d1 = int((pd.Timestamp(end_iso) - epoch).days)
    return d0, d1


def extract_qmt_tail_and_morning_snapshots() -> pd.DataFrame:
    """Extract per-(bond_code, trading_date) intraday snapshots from safe QMT 1m files <= 2026-09-30.

    Returns columns:
    - `cb_px_1449` (last active close <= 14:49)
    - `cb_px_1454` (last active close <= 14:54)
    - `cb_vwap_1450_1455`, `cb_amt_1450_1455` (`mod_min 891..895`, strictly after 14:50:00)
    - `cb_vwap_1455_1456`, `cb_amt_1455_1456` (`mod_min 895..896`, strictly after 14:54:00)
    - `cb_vwap_0935`, `cb_amt_0935` (`mod_min 571..575`)
    - `cb_vwap_1000`, `cb_amt_1000` (`mod_min 596..600`)
    """
    cache = STEP3_OUT / "th3_qmt_snapshots.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        df["trading_date"] = pd.to_datetime(df["trading_date"])
        assert_max_date_not_sealed(df["trading_date"], "th3_qmt_snapshots cache")
        return df

    months = [
        "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
        "2026-05", "2026-06", "2026-07", "2026-08", "2026-09",
    ]
    frames = []
    for m in months:
        assert_not_sealed(m + "-01")
        files = list_safe_qmt_minute_files(m)
        if not files:
            continue
        paths = [p.as_posix() for _, _, p in files]
        for qp in paths:
            assert_not_sealed(qp)
        c = duckdb.connect()
        try:
            c.execute("SET threads=4")
            c.execute("SET memory_limit='2GB'")
            df_m = c.sql(
                f"""
                WITH raw AS (
                    SELECT
                        split_part(code, '.', 1) AS bond_code,
                        CAST((CAST(time // 60000 AS BIGINT) + 480) // 1440 AS INTEGER) AS date_id,
                        CAST(((CAST(time // 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min,
                        time,
                        CAST(amount AS DOUBLE) AS amount,
                        CAST(volume AS DOUBLE) AS volume,
                        CAST(close AS DOUBLE) AS close
                    FROM read_parquet({paths!r})
                    WHERE close > 0 AND volume > 0
                )
                SELECT
                    bond_code,
                    DATE '1970-01-01' + CAST(date_id AS INTEGER) AS trading_date,
                    arg_max(CASE WHEN mod_min <= 889 THEN close ELSE NULL END, CASE WHEN mod_min <= 889 THEN time ELSE NULL END) AS cb_px_1449,
                    arg_max(CASE WHEN mod_min <= 894 THEN close ELSE NULL END, CASE WHEN mod_min <= 894 THEN time ELSE NULL END) AS cb_px_1454,
                    SUM(CASE WHEN mod_min BETWEEN 891 AND 895 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 891 AND 895 THEN volume ELSE 0 END) * 10.0, 0) AS cb_vwap_1450_1455,
                    SUM(CASE WHEN mod_min BETWEEN 891 AND 895 THEN amount ELSE 0 END) AS cb_amt_1450_1455,
                    SUM(CASE WHEN mod_min BETWEEN 895 AND 896 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 895 AND 896 THEN volume ELSE 0 END) * 10.0, 0) AS cb_vwap_1455_1456,
                    SUM(CASE WHEN mod_min BETWEEN 895 AND 896 THEN amount ELSE 0 END) AS cb_amt_1455_1456,
                    SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN volume ELSE 0 END) * 10.0, 0) AS cb_vwap_0935,
                    SUM(CASE WHEN mod_min BETWEEN 571 AND 575 THEN amount ELSE 0 END) AS cb_amt_0935,
                    SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN amount ELSE 0 END)
                        / NULLIF(SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN volume ELSE 0 END) * 10.0, 0) AS cb_vwap_1000,
                    SUM(CASE WHEN mod_min BETWEEN 596 AND 600 THEN amount ELSE 0 END) AS cb_amt_1000
                FROM raw
                GROUP BY 1, 2
                """
            ).df()
        finally:
            c.close()
        frames.append(df_m)
        gc.collect()

    out = pd.concat(frames, ignore_index=True)
    out["trading_date"] = pd.to_datetime(out["trading_date"])
    out = out[out["trading_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))].copy()
    assert_max_date_not_sealed(out["trading_date"], "th3_qmt_snapshots")
    STEP3_OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def extract_stock_partial_day_snapshots(underlying_codes: list[str]) -> pd.DataFrame:
    """Extract per-(underlying_code, trading_date) <=14:49 and <=14:54 price & cumulative amount.

    Includes 2025-10-15..2025-11-30 from `2025.parquet` strictly as causal warm-up for 20-day
    rolling partial-day cumulative turnover. Strictly filtered <= 2026-09-30.
    """
    cache = STEP3_OUT / "th3_stock_snapshots.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        df["trading_date"] = pd.to_datetime(df["trading_date"])
        assert_max_date_not_sealed(df["trading_date"], "th3_stock_snapshots cache")
        return df

    u_codes = sorted(set(underlying_codes))
    codes_sql = ", ".join(f"'{u}'" for u in u_codes)

    # Warm-up + 10 development months (all strictly <= 2026-09-30)
    jobs: list[tuple[str, str, Path]] = [("2025-10-15", "2025-12-31", QUANT_ROOT / "2025.parquet")]
    for m_str, path in ALLOWED_STOCK_1M_MONTHS:
        if m_str == "2025-12":
            continue
        start_s = f"{m_str}-01"
        end_ts = min(pd.Timestamp(start_s) + pd.offsets.MonthEnd(0), pd.Timestamp(MINUTE_END))
        end_s = end_ts.strftime("%Y-%m-%d")
        assert_not_sealed(end_s)
        jobs.append((start_s, end_s, path))

    frames = []
    for d0_s, d1_s, path in jobs:
        assert_not_sealed(d1_s)
        day0, day1 = _epoch_day_bounds(d0_s, d1_s)
        ts_lo = (day0 * 1440 - 480) * 60000
        ts_hi = ((day1 + 1) * 1440 - 480) * 60000
        c = duckdb.connect()
        try:
            c.execute("SET threads=4")
            c.execute("SET memory_limit='2GB'")
            df_m = c.sql(
                f"""
                WITH raw AS (
                    SELECT
                        substr(symbol, 1, 6) AS underlying_code,
                        CAST((CAST(ts // 60000 AS BIGINT) + 480) // 1440 AS INTEGER) AS date_id,
                        CAST(((CAST(ts // 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min,
                        ts,
                        CAST(close AS DOUBLE) AS close,
                        CAST(volume AS DOUBLE) AS volume,
                        CAST(amount AS DOUBLE) AS amount
                    FROM read_parquet('{path.as_posix()}')
                    WHERE ts >= {ts_lo} AND ts < {ts_hi}
                      AND substr(symbol, 1, 6) IN ({codes_sql})
                      AND close > 0
                )
                SELECT
                    underlying_code,
                    DATE '1970-01-01' + CAST(date_id AS INTEGER) AS trading_date,
                    arg_max(CASE WHEN mod_min <= 889 AND volume > 0 THEN close ELSE NULL END,
                            CASE WHEN mod_min <= 889 AND volume > 0 THEN ts ELSE NULL END) AS stk_px_1449,
                    SUM(CASE WHEN mod_min <= 889 THEN amount ELSE 0 END) AS stk_amt_1449,
                    arg_max(CASE WHEN mod_min <= 894 AND volume > 0 THEN close ELSE NULL END,
                            CASE WHEN mod_min <= 894 AND volume > 0 THEN ts ELSE NULL END) AS stk_px_1454,
                    SUM(CASE WHEN mod_min <= 894 THEN amount ELSE 0 END) AS stk_amt_1454
                FROM raw
                WHERE mod_min BETWEEN 570 AND 894
                GROUP BY 1, 2
                """
            ).df()
        finally:
            c.close()
        frames.append(df_m)
        gc.collect()

    out = pd.concat(frames, ignore_index=True)
    out["trading_date"] = pd.to_datetime(out["trading_date"])
    out = out[out["trading_date"] <= pd.Timestamp(MINUTE_END)].drop_duplicates(["underlying_code", "trading_date"], keep="last")
    out = out.sort_values(["underlying_code", "trading_date"]).reset_index(drop=True)
    assert_max_date_not_sealed(out["trading_date"], "th3_stock_snapshots")

    # Strictly causal 5-day / 20-day rolling partial-day cumulative turnover ratio
    for tag in ("1449", "1454"):
        amt_col = f"stk_amt_{tag}"
        active_amt = out[amt_col].where(out[amt_col] > 0)
        g = active_amt.groupby(out["underlying_code"], sort=False)
        ma5 = g.transform(lambda s: s.rolling(5, min_periods=5).mean())
        ma20 = g.transform(lambda s: s.rolling(20, min_periods=20).mean())
        out[f"stk_amt_ratio_{tag}"] = ma5 / ma20.where(ma20 > 0)

    STEP3_OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def compute_intraday_th3_signals(
    daily_enriched: pd.DataFrame,
    qmt_snap: pd.DataFrame,
    stk_snap: pd.DataFrame,
    *,
    cutoff: str = "1449",
) -> pd.DataFrame:
    """Pure strictly-causal T-H3 signal builder for cutoff `1449` (primary) or `1454` (sensitivity).

    Uses ONLY:
    - Prior-day (<= t-1) stock adjusted closes (`S_{t-5}`), prior-day `stock_vol60`, `balance_lag1`, `amount_bound`
    - Pre-open known day-t `pit_conversion_price`, `hfq_factor`, `remaining_years`, `trading_age`, `exit_endpoint`
    - Intraday bars strictly <= `cutoff` (`cb_px_{cutoff}`, `stk_px_{cutoff}`, `stk_amt_ratio_{cutoff}`)
    ZERO information after `cutoff` enters any signal column!
    """
    assert cutoff in ("1449", "1454")
    # Build strictly lagged (t-1 and t-5) stock & bond prior state on full daily panel
    d = daily_enriched.sort_values(["bond_code", "trading_date"]).copy()
    d["trading_date"] = pd.to_datetime(d["trading_date"])
    assert_max_date_not_sealed(d["trading_date"], "th3 daily_enriched")

    # Prior-day stock adjusted close t-5 (on active non-halted stock sessions)
    u_daily = (
        d[["underlying_code", "trading_date", "stock_adj_close", "stock_halted", "hfq_factor"]]
        .dropna(subset=["underlying_code"])
        .drop_duplicates(["underlying_code", "trading_date"])
        .sort_values(["underlying_code", "trading_date"])
    )
    active_sc = u_daily["stock_adj_close"].where(~u_daily["stock_halted"].fillna(True).astype(bool))
    u_daily["stk_adj_close_lag5"] = active_sc.groupby(u_daily["underlying_code"], sort=False).shift(5)
    u_daily["stk_adj_close_lag1"] = active_sc.groupby(u_daily["underlying_code"], sort=False).shift(1)

    # Prior-day bond-level state (strictly <= t-1)
    g_b = d.groupby("bond_code", sort=False)
    d["prev_amount_bound"] = g_b["amount_bound"].shift(1)
    d["prev_stock_vol60"] = g_b["stock_vol60"].shift(1)
    d["prev_balance_lag1"] = g_b["balance_lag1"].shift(1)
    d["prev_bond_close"] = g_b["bond_close"].shift(1)
    d["prev_call_count"] = g_b["call_count_window"].shift(1)

    # Filter to T-H3 development window 2025-12-01..2026-09-30
    win = d[d["trading_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))].copy()
    win = win.merge(
        u_daily[["underlying_code", "trading_date", "stk_adj_close_lag5", "stk_adj_close_lag1"]],
        on=["underlying_code", "trading_date"],
        how="left",
    )
    win = win.merge(qmt_snap, on=["bond_code", "trading_date"], how="left")
    win = win.merge(
        stk_snap[["underlying_code", "trading_date", f"stk_px_{cutoff}", f"stk_amt_{cutoff}", f"stk_amt_ratio_{cutoff}"]],
        on=["underlying_code", "trading_date"],
        how="left",
    )

    cb_px = win[f"cb_px_{cutoff}"]
    stk_px = win[f"stk_px_{cutoff}"]
    amt_ratio = win[f"stk_amt_ratio_{cutoff}"]

    # Intraday adjusted stock price & exact MA5 slope = (S_{t,cutoff} - S_{t-5}) / 5
    stk_adj_cut = stk_px * win["hfq_factor"]
    ma5_slope_cut = (stk_adj_cut - win["stk_adj_close_lag5"]) / 5.0

    # Intraday PIT parity & premium at cutoff
    parity_cut = np.where(
        stk_px.gt(0) & win["pit_conversion_price"].gt(0),
        100.0 * stk_px / win["pit_conversion_price"],
        np.nan,
    )
    prem_cut = np.where(
        cb_px.gt(0) & (parity_cut > 0),
        (cb_px / parity_cut - 1.0) * 100.0,
        np.nan,
    )

    win["ma5_slope_cut"] = ma5_slope_cut
    win["amt_ratio_cut"] = amt_ratio
    win["parity_cut"] = parity_cut
    win["prem_cut"] = prem_cut

    # Strictly causal intraday eligibility (no end-of-day info used!)
    win["intraday_eligible"] = (
        cb_px.ge(100.0)
        & np.isfinite(parity_cut) & (parity_cut > 0)
        & np.isfinite(prem_cut) & (prem_cut > -100.0)
        & (~win["first_5_days"].fillna(True).astype(bool))
        & (~win["exit_endpoint"].fillna(True).astype(bool))
        & win["remaining_years"].ge(0)
    )

    # Cross-sectional Factor A residual at cutoff (reusing cb_research.factors.residual_signal!)
    work = pd.DataFrame(
        {
            "trading_date": win["trading_date"],
            "eligible_clean_bound": win["intraday_eligible"],
            "conversion_value": win["parity_cut"],
            "premium_pct": win["prem_cut"],
            "remaining_years": win["remaining_years"],
            "stock_vol60": win["prev_stock_vol60"],
            "balance_lag1": win["prev_balance_lag1"],
        },
        index=win.index,
    )
    eps_cut, _ = residual_signal(work, size="lag1", rating=False, clean=True)
    win["eps_cut"] = eps_cut

    win["trend_ma_cut"] = (win["ma5_slope_cut"] > 0.0).where(win["ma5_slope_cut"].notna())
    win["trend_vol_cut"] = (win["amt_ratio_cut"] > 1.2).where(win["amt_ratio_cut"].notna())
    win["trend_up_cut"] = (win["trend_ma_cut"].eq(True) & win["trend_vol_cut"].eq(True)).where(
        win["ma5_slope_cut"].notna() & win["amt_ratio_cut"].notna()
    )
    win["signal_th3"] = (
        win["intraday_eligible"]
        & win["trend_up_cut"].eq(True)
        & win["eps_cut"].notna()
        & (win["eps_cut"] < 0.0)
    )
    win["signal_trend_only"] = win["intraday_eligible"] & win["trend_up_cut"].eq(True)
    win["signal_trend_rich"] = (
        win["intraday_eligible"]
        & win["trend_up_cut"].eq(True)
        & win["eps_cut"].notna()
        & (win["eps_cut"] >= 0.0)
    )

    # Premium tier at cutoff for matched random-entry control
    win["prem_tier_cut"] = pd.cut(
        win["prem_cut"], bins=PREM_TIER_BINS, labels=PREM_TIER_LABELS, right=False
    ).astype(str)
    return win


def attach_next_morning_exits(win: pd.DataFrame, *, entry_col: str) -> pd.DataFrame:
    """Attach strictly next-trading-day 09:35 VWAP and 10:00 VWAP exits and net returns."""
    df = win.sort_values(["bond_code", "trading_date"]).copy()
    dates = pd.DatetimeIndex(sorted(df["trading_date"].unique()))
    codes = np.array(sorted(df["bond_code"].unique()))

    def wide(col: str) -> pd.DataFrame:
        return df.pivot(index="trading_date", columns="bond_code", values=col).reindex(index=dates, columns=codes)

    vw_0935_next = wide("cb_vwap_0935").shift(-1)
    vw_1000_next = wide("cb_vwap_1000").shift(-1)

    mi = pd.MultiIndex.from_frame(df[["trading_date", "bond_code"]])
    df["next_vwap_0935"] = vw_0935_next.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    df["next_vwap_1000"] = vw_1000_next.stack(future_stack=True).reindex(mi).to_numpy(dtype=np.float64)
    # Mark final day of window as having no next-day exit inside 2025-12..2026-09 (never cross 2026-09-30!)
    last_dt = dates[-1]
    df.loc[df["trading_date"] == last_dt, ["next_vwap_0935", "next_vwap_1000"]] = np.nan

    entry_px = df[entry_col].to_numpy(dtype=np.float64)
    amt_prior = df["prev_amount_bound"].to_numpy(dtype=np.float64)

    for tag, exit_col in [("0935", "next_vwap_0935"), ("1000", "next_vwap_1000")]:
        ex_px = df[exit_col].to_numpy(dtype=np.float64)
        valid = np.isfinite(entry_px) & (entry_px > 0) & np.isfinite(ex_px) & (ex_px > 0)
        gross = np.where(valid, (ex_px / entry_px - 1.0) * 1e4, np.nan)
        net1x = np.where(
            valid,
            trade_net_bps(entry_px, ex_px, amt_prior, amt_prior, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=1.0),
            np.nan,
        )
        net2x = np.where(
            valid,
            trade_net_bps(entry_px, ex_px, amt_prior, amt_prior, commission_bps=INTRADAY_COMMISSION_BPS, spread_mult=2.0),
            np.nan,
        )
        df[f"gross_{tag}_bp"] = gross
        df[f"net1x_{tag}_bp"] = net1x
        df[f"net2x_{tag}_bp"] = net2x
    return df


def _matched_random_control_daily(
    df_valid: pd.DataFrame,
    sig_col: str,
    ret_col: str,
    *,
    n_draws: int = 100,
    seed: int = 20261203,
) -> pd.DataFrame:
    """Paired daily comparison: signal vs unconditional baseline AND vs (date, prem_tier)-matched random control.

    Computes both the exact stratified expectation (zero Monte Carlo error) AND the average of
    `n_draws` seeded random draws without replacement from each `(date, prem_tier)` cell.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for dt, g in df_valid.groupby("trading_date", sort=True):
        sig_g = g[g[sig_col]]
        if len(sig_g) == 0:
            continue
        sig_mean = float(sig_g[ret_col].mean())
        uncond_mean = float(g[ret_col].mean())

        # Matched by (date, prem_tier_cut): exact stratified mean + 100 seeded random draws
        tier_counts = sig_g["prem_tier_cut"].value_counts()
        exact_num = 0.0
        n_sig = int(len(sig_g))
        draw_sums = np.zeros(n_draws, dtype=np.float64)
        for tier, cnt in tier_counts.items():
            pool = g.loc[g["prem_tier_cut"] == tier, ret_col].to_numpy(dtype=np.float64)
            if len(pool) == 0:
                continue
            exact_num += cnt * float(np.mean(pool))
            # Draw `cnt` random bonds from pool (without replacement) for each Monte Carlo draw
            for d_i in range(n_draws):
                idx = rng.choice(len(pool), size=min(int(cnt), len(pool)), replace=False)
                draw_sums[d_i] += float(np.sum(pool[idx]))
        matched_exact = exact_num / n_sig
        matched_mc_mean = float(np.mean(draw_sums / n_sig))
        rows.append(
            dict(
                trading_date=dt,
                n_sig=n_sig,
                n_pool=int(len(g)),
                sig_mean_bp=sig_mean,
                uncond_mean_bp=uncond_mean,
                matched_exact_bp=matched_exact,
                matched_mc_bp=matched_mc_mean,
                diff_vs_uncond_bp=sig_mean - uncond_mean,
                diff_vs_matched_bp=sig_mean - matched_exact,
                diff_vs_matched_mc_bp=sig_mean - matched_mc_mean,
            )
        )
    return pd.DataFrame(rows)


def _distribution_summary(arr: np.ndarray) -> dict[str, float]:
    v = np.asarray(arr, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {}
    q = np.quantile(v, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return dict(
        n=int(len(v)),
        mean_bp=float(np.mean(v)),
        std_bp=float(np.std(v, ddof=1)),
        p05_bp=float(q[0]),
        p10_bp=float(q[1]),
        p25_bp=float(q[2]),
        median_bp=float(q[3]),
        p75_bp=float(q[4]),
        p90_bp=float(q[5]),
        p95_bp=float(q[6]),
        win_rate=float(np.mean(v > 0)),
        pct_ge_100bp=float(np.mean(v >= 100.0) * 100.0),
        pct_ge_200bp=float(np.mean(v >= 200.0) * 100.0),
        pct_le_m100bp=float(np.mean(v <= -100.0) * 100.0),
        pct_le_m200bp=float(np.mean(v <= -200.0) * 100.0),
    )


def _simulate_overnight_nav(
    df_valid: pd.DataFrame,
    sig_col: str | None,
    ret_col: str,
    all_dates: pd.DatetimeIndex,
    *,
    max_single_w: float = 0.05,
) -> pd.DataFrame:
    """Daily overnight portfolio: equal-weight across active signals each day (max 5% single bond, rest cash 0%)."""
    # Exclude final calendar date (no next-day exit inside window)
    trade_dates = all_dates[:-1]
    day_ret = pd.Series(0.0, index=trade_dates, dtype=np.float64)
    day_n = pd.Series(0, index=trade_dates, dtype=np.int32)
    day_inv = pd.Series(0.0, index=trade_dates, dtype=np.float64)

    sub = df_valid if sig_col is None else df_valid[df_valid[sig_col]]
    for dt, g in sub.groupby("trading_date", sort=True):
        if dt not in day_ret.index:
            continue
        k = len(g)
        if k == 0:
            continue
        w_each = (1.0 / k) if sig_col is None else min(1.0 / k, max_single_w)
        inv_w = w_each * k
        r_day = float(inv_w * (g[ret_col].mean() / 1e4))
        day_ret.loc[dt] = r_day
        day_n.loc[dt] = k
        day_inv.loc[dt] = inv_w

    nav = (1.0 + day_ret).cumprod()
    return pd.DataFrame(
        {
            "trading_date": trade_dates,
            "nav": nav.to_numpy(),
            "ret": day_ret.to_numpy(),
            "n_held": day_n.to_numpy(),
            "invested_w": day_inv.to_numpy(),
        }
    )


def run_th3_all() -> dict[str, Any]:
    """Execute full T-H3 pipeline on 2025-12..2026-09 ONLY, with Holm m=2 and logging."""
    STEP3_OUT.mkdir(parents=True, exist_ok=True)
    enriched_path = STEP3_OUT / "eh2_enriched_panel.parquet"
    daily_enriched = pd.read_parquet(enriched_path)
    daily_enriched["trading_date"] = pd.to_datetime(daily_enriched["trading_date"])
    assert_max_date_not_sealed(daily_enriched["trading_date"], "eh2_enriched_panel in th3")

    qmt_snap = extract_qmt_tail_and_morning_snapshots()
    u_codes = (
        daily_enriched[daily_enriched["trading_date"].between(pd.Timestamp(MINUTE_START), pd.Timestamp(MINUTE_END))]["underlying_code"]
        .dropna()
        .unique()
        .tolist()
    )
    stk_snap = extract_stock_partial_day_snapshots(u_codes)

    # Primary: signal <= 14:49 -> entry 14:50-14:55 VWAP (strictly causal!)
    win_1449 = compute_intraday_th3_signals(daily_enriched, qmt_snap, stk_snap, cutoff="1449")
    win_1449 = attach_next_morning_exits(win_1449, entry_col="cb_vwap_1450_1455")

    # Sensitivity: signal <= 14:54 -> entry 14:55-14:56 VWAP (strictly causal!)
    win_1454 = compute_intraday_th3_signals(daily_enriched, qmt_snap, stk_snap, cutoff="1454")
    win_1454 = attach_next_morning_exits(win_1454, entry_col="cb_vwap_1455_1456")

    all_dates = pd.DatetimeIndex(sorted(win_1449["trading_date"].unique()))
    # Coverage audit (strictly excluding final session 2026-09-30 which has no in-window next day)
    non_last = win_1449[win_1449["trading_date"] < all_dates[-1]]
    elig_nl = non_last[non_last["intraday_eligible"]]
    sig_nl = non_last[non_last["signal_th3"]]
    cov_df = pd.DataFrame(
        [
            dict(
                scope="all_intraday_eligible_ge100",
                bond_days=int(len(elig_nl)),
                missing_entry_1450_1455=int(elig_nl["cb_vwap_1450_1455"].isna().sum()),
                entry_cov_pct=float(elig_nl["cb_vwap_1450_1455"].notna().mean() * 100.0),
                missing_exit_0935=int((elig_nl["cb_vwap_1450_1455"].notna() & elig_nl["next_vwap_0935"].isna()).sum()),
                valid_0935=int(elig_nl["net1x_0935_bp"].notna().sum()),
                missing_exit_1000=int((elig_nl["cb_vwap_1450_1455"].notna() & elig_nl["next_vwap_1000"].isna()).sum()),
                valid_1000=int(elig_nl["net1x_1000_bp"].notna().sum()),
            ),
            dict(
                scope="signal_th3_1449",
                bond_days=int(len(sig_nl)),
                missing_entry_1450_1455=int(sig_nl["cb_vwap_1450_1455"].isna().sum()),
                entry_cov_pct=float(sig_nl["cb_vwap_1450_1455"].notna().mean() * 100.0) if len(sig_nl) else np.nan,
                missing_exit_0935=int((sig_nl["cb_vwap_1450_1455"].notna() & sig_nl["next_vwap_0935"].isna()).sum()),
                valid_0935=int(sig_nl["net1x_0935_bp"].notna().sum()),
                missing_exit_1000=int((sig_nl["cb_vwap_1450_1455"].notna() & sig_nl["next_vwap_1000"].isna()).sum()),
                valid_1000=int(sig_nl["net1x_1000_bp"].notna().sum()),
            ),
        ]
    )

    # Evaluate primary Holm family m=2 (exit 09:35 VWAP vs exit 10:00 VWAP) + baselines + diagnostics
    test_rows = []
    dist_rows = []
    port_rows = []
    nav_map: dict[str, pd.DataFrame] = {}

    for mode_label, df_w, sig_col, in_holm_mode in [
        ("primary_1449_entry1450_1455", win_1449, "signal_th3", True),
        ("diag_trend_only_1449", win_1449, "signal_trend_only", False),
        ("diag_trend_rich_1449", win_1449, "signal_trend_rich", False),
        ("sens_1454_entry1455_1456", win_1454, "signal_th3", False),
    ]:
        for exit_tag in ("0935", "1000"):
            g_col = f"gross_{exit_tag}_bp"
            n1_col = f"net1x_{exit_tag}_bp"
            n2_col = f"net2x_{exit_tag}_bp"
            valid_df = df_w[df_w["intraday_eligible"] & df_w[n1_col].notna()].copy()
            sig_df = valid_df[valid_df[sig_col]]

            # Trade-level day-clustered & HAC(5) stats for signal and unconditional baseline
            s_sig_g = day_clustered_mean_stats(sig_df[g_col], sig_df["trading_date"], hac_lags=5)
            s_sig_1x = day_clustered_mean_stats(sig_df[n1_col], sig_df["trading_date"], hac_lags=5)
            s_sig_2x = day_clustered_mean_stats(sig_df[n2_col], sig_df["trading_date"], hac_lags=5)
            s_unc_g = day_clustered_mean_stats(valid_df[g_col], valid_df["trading_date"], hac_lags=5)
            s_unc_1x = day_clustered_mean_stats(valid_df[n1_col], valid_df["trading_date"], hac_lags=5)
            s_unc_2x = day_clustered_mean_stats(valid_df[n2_col], valid_df["trading_date"], hac_lags=5)

            # Paired daily excess vs unconditional & vs (date, prem_tier)-matched random control
            daily_cmp = _matched_random_control_daily(valid_df, sig_col, n1_col)
            daily_cmp_g = _matched_random_control_daily(valid_df, sig_col, g_col)

            mu_du, se_du, t_du, p_du = newey_west_mean_t(daily_cmp["diff_vs_uncond_bp"], max_lag=5)
            mu_dm, se_dm, t_dm, p_dm = newey_west_mean_t(daily_cmp["diff_vs_matched_bp"], max_lag=5)
            mu_dm_mc, se_dm_mc, t_dm_mc, p_dm_mc = newey_west_mean_t(daily_cmp["diff_vs_matched_mc_bp"], max_lag=5)
            mu_dm_g, se_dm_g, t_dm_g, p_dm_g = newey_west_mean_t(daily_cmp_g["diff_vs_matched_bp"], max_lag=5)

            # Day-clustered SE of paired daily diffs (lag=0)
            _, se_dm_day, t_dm_day, p_dm_day = newey_west_mean_t(daily_cmp["diff_vs_matched_bp"], max_lag=0)

            test_rows.append(
                dict(
                    mode=mode_label,
                    exit_variant=f"next_{exit_tag}_vwap",
                    in_holm_m2=in_holm_mode,
                    n_trades=s_sig_1x["n"],
                    active_days=s_sig_1x["days"],
                    sig_gross_bp=s_sig_g["mean"],
                    sig_net1x_bp=s_sig_1x["mean"],
                    sig_net1x_se_day=s_sig_1x["se_day"],
                    sig_net1x_t_day=s_sig_1x["t_day"],
                    sig_net1x_se_hac=s_sig_1x["se_hac"],
                    sig_net1x_t_hac=s_sig_1x["t_hac"],
                    sig_net1x_p_hac=s_sig_1x["p_hac"],
                    sig_net2x_bp=s_sig_2x["mean"],
                    sig_net2x_t_hac=s_sig_2x["t_hac"],
                    sig_net2x_p_hac=s_sig_2x["p_hac"],
                    uncond_gross_bp=s_unc_g["mean"],
                    uncond_net1x_bp=s_unc_1x["mean"],
                    uncond_net1x_t_hac=s_unc_1x["t_hac"],
                    uncond_net2x_bp=s_unc_2x["mean"],
                    excess_vs_uncond_bp=mu_du,
                    excess_vs_uncond_se_hac=se_du,
                    excess_vs_uncond_t_hac=t_du,
                    excess_vs_uncond_p_hac=p_du,
                    excess_vs_matched_bp=mu_dm,
                    excess_vs_matched_se_day=se_dm_day,
                    excess_vs_matched_t_day=t_dm_day,
                    excess_vs_matched_se_hac=se_dm,
                    excess_vs_matched_t_hac=t_dm,
                    excess_vs_matched_p_hac=p_dm,
                    excess_vs_matched_mc_bp=mu_dm_mc,
                    excess_vs_matched_gross_bp=mu_dm_g,
                    holm_p_net1x=np.nan,
                    holm_p_excess_matched=np.nan,
                    holm_p_excess_uncond=np.nan,
                )
            )

            # Measured distributions & portfolios for primary mode
            if in_holm_mode:
                for lbl, arr in [
                    (f"th3_signal_{exit_tag}_gross", sig_df[g_col].to_numpy()),
                    (f"th3_signal_{exit_tag}_net1x", sig_df[n1_col].to_numpy()),
                    (f"th3_signal_{exit_tag}_net2x", sig_df[n2_col].to_numpy()),
                    (f"uncond_all_{exit_tag}_net1x", valid_df[n1_col].to_numpy()),
                ]:
                    drow = dict(series=lbl, **_distribution_summary(arr))
                    dist_rows.append(drow)

                for pname, scol, rcol, sm, is_strat in [
                    (f"th3_exit_{exit_tag}_1x", sig_col, n1_col, 1.0, True),
                    (f"th3_exit_{exit_tag}_2x", sig_col, n2_col, 2.0, False),
                    (f"uncond_tail_{exit_tag}_1x", None, n1_col, 1.0, False),
                    (f"uncond_tail_{exit_tag}_2x", None, n2_col, 2.0, False),
                ]:
                    nav_df = _simulate_overnight_nav(valid_df, scol, rcol, all_dates)
                    nav_path = STEP3_OUT / f"nav_{pname}.parquet"
                    nav_df.to_parquet(nav_path, index=False)
                    if sm == 1.0:
                        nav_map[pname] = nav_df
                    m = compute_portfolio_metrics(nav_df["ret"])
                    prow = dict(
                        strategy=pname,
                        exit_variant=f"next_{exit_tag}_vwap",
                        spread_mult=sm,
                        is_new_strategy=is_strat,
                        QMT_ann=m["annual_return"],
                        QMT_mdd=m["max_drawdown"],
                        QMT_sharpe=m["sharpe"],
                        QMT_total=m["total_return"],
                        days=m["days"],
                        active_days=int((nav_df["n_held"] > 0).sum()),
                        mean_n_held=float(nav_df["n_held"].mean()),
                        mean_invested_w=float(nav_df["invested_w"].mean()),
                    )
                    port_rows.append(prow)
                    log_step3_record(
                        attempt_id=f"th3_port_{pname}",
                        hypothesis="T-H3",
                        spec=dict(
                            test_type="tradable_overnight_portfolio",
                            name=pname,
                            window=f"{MINUTE_START}..{MINUTE_END}",
                            entry="14:50-14:55_VWAP",
                            exit=f"next_{exit_tag}_VWAP",
                            signal_cutoff="<=14:49",
                            spread_mult=sm,
                            commission_bps=INTRADAY_COMMISSION_BPS,
                        ),
                        max_date_read=MINUTE_END,
                        is_strategy=is_strat,
                        metrics=prow,
                        artifact=str(nav_path),
                    )

    tests_df = pd.DataFrame(test_rows)
    hm = tests_df["in_holm_m2"].to_numpy(dtype=bool)
    if hm.sum() == 2:
        tests_df.loc[hm, "holm_p_net1x"] = holm_bonferroni(tests_df.loc[hm, "sig_net1x_p_hac"].to_numpy())
        tests_df.loc[hm, "holm_p_excess_matched"] = holm_bonferroni(tests_df.loc[hm, "excess_vs_matched_p_hac"].to_numpy())
        tests_df.loc[hm, "holm_p_excess_uncond"] = holm_bonferroni(tests_df.loc[hm, "excess_vs_uncond_p_hac"].to_numpy())

    dist_df = pd.DataFrame(dist_rows)
    port_df = pd.DataFrame(port_rows)

    tests_df.to_parquet(STEP3_OUT / "th3_tests.parquet", index=False)
    dist_df.to_parquet(STEP3_OUT / "th3_distributions.parquet", index=False)
    port_df.to_parquet(STEP3_OUT / "th3_portfolios.parquet", index=False)
    cov_df.to_parquet(STEP3_OUT / "th3_coverage.parquet", index=False)

    # Log T-H3 statistical tests to research_reframe/research_log/attempts.jsonl
    for _, r in tests_df[tests_df["in_holm_m2"]].iterrows():
        log_step3_record(
            attempt_id=f"th3_test_{r['exit_variant']}",
            hypothesis="T-H3",
            spec=dict(
                test_type="intraday_overnight_test",
                mode=r["mode"],
                exit_variant=r["exit_variant"],
                holm_m=2,
                window=f"{MINUTE_START}..{MINUTE_END}",
            ),
            max_date_read=MINUTE_END,
            is_strategy=False,
            metrics=r.to_dict(),
            artifact=str(STEP3_OUT / "th3_tests.parquet"),
        )

    rss = current_rss_gb()
    del daily_enriched, win_1449, win_1454
    gc.collect()
    return dict(
        tests=tests_df,
        distributions=dist_df,
        portfolios=port_df,
        coverage=cov_df,
        nav_map=nav_map,
        rss_gb=rss,
    )


if __name__ == "__main__":
    res = run_th3_all()
    print(f"[T-H3] Done. RSS={res['rss_gb']:.2f} GB")
    print("\n--- T-H3 Test Results ---")
    print(res["tests"][["mode", "exit_variant", "n_trades", "active_days", "sig_gross_bp", "sig_net1x_bp", "sig_net1x_t_hac", "holm_p_net1x", "sig_net2x_bp", "uncond_net1x_bp", "excess_vs_matched_bp", "excess_vs_matched_t_hac", "holm_p_excess_matched"]].to_string(index=False))
    print("\n--- T-H3 Measured Trade Return Distributions (bp) ---")
    print(res["distributions"].to_string(index=False))
    print("\n--- T-H3 Portfolios (2025-12..2026-09) ---")
    print(res["portfolios"].to_string(index=False))
