"""Step 2(a) 5-minute intraday elasticity distribution (2025-12-01..2026-09-30).

Strict sealed-data compliance:
- QMT 1m files are listed ONLY via `list_safe_qmt_minute_files(month)` which strictly
  skips all files dated >= 20261001 and runs `assert_not_sealed` on every path.
- Stock 1m files are restricted to `ALLOWED_STOCK_1M_MONTHS` (`2025.parquet` for 2025-12
  and `2026-01.parquet`..`2026-09.parquet`).
- Processed month-by-month with explicit garbage collection to stay well below RSS <= 5 GB.
- Resampling uses exact continuous trading sessions:
    * Morning: 09:31..11:30 -> 24 5m bars (09:35..11:30), 23 consecutive returns
    * Afternoon: 13:01..14:55 -> 23 5m bars (13:05..14:55), 22 consecutive returns
    * Excludes 09:30 opening auction, 11:30->13:05 lunch jump, and 14:57..15:00 closing auction.
"""
from __future__ import annotations

import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from cb_research.prem.config import (
    ALLOWED_STOCK_1M_MONTHS,
    MINUTE_END,
    MINUTE_START,
    PREM_OUT,
    assert_not_sealed,
    current_rss_gb,
    list_safe_qmt_minute_files,
    log_attempt,
)
from cb_research.prem.descriptive_daily import (
    MONEYNESS_BINS,
    MONEYNESS_LABELS,
    PREM_BINS,
    PREM_LABELS,
)

# Exact epoch-day range for each month (days since 1970-01-01 in CST = UTC+8)
def _month_date_bounds(month_str: str) -> tuple[str, str, int, int]:
    start = pd.Timestamp(f"{month_str}-01")
    end = (start + pd.offsets.MonthEnd(0))
    if end > pd.Timestamp(MINUTE_END):
        end = pd.Timestamp(MINUTE_END)
    epoch = pd.Timestamp("1970-01-01")
    return (
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
        int((start - epoch).days),
        int((end - epoch).days),
    )


def _ols_and_dimson(r_s: np.ndarray, r_s_lag1: np.ndarray, r_cb: np.ndarray) -> tuple[float, float, float]:
    """Return (ols_lag0, dimson_lag0, dimson_sum_lag0_lag1)."""
    m0 = np.isfinite(r_s) & np.isfinite(r_cb)
    if m0.sum() < 20:
        return np.nan, np.nan, np.nan
    xs = r_s[m0] - r_s[m0].mean()
    yc = r_cb[m0] - r_cb[m0].mean()
    denom = float(np.dot(xs, xs))
    beta0 = float(np.dot(xs, yc) / denom) if denom > 1e-14 else np.nan

    m1 = m0 & np.isfinite(r_s_lag1)
    if m1.sum() < 30:
        return beta0, np.nan, np.nan
    X = np.column_stack([np.ones(m1.sum()), r_s[m1], r_s_lag1[m1]])
    b, _, _, _ = np.linalg.lstsq(X, r_cb[m1], rcond=1e-10)
    return beta0, float(b[1]), float(b[1] + b[2])


def _ratio_quantiles(r_cb: np.ndarray, r_s: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    sub_cb = r_cb[mask]
    sub_s = r_s[mask]
    n = len(sub_cb)
    if n == 0:
        return dict(n=0, p10=np.nan, p25=np.nan, median=np.nan, p75=np.nan, p90=np.nan, iqr=np.nan, mean_clip=np.nan)
    ratio = sub_cb / sub_s
    q10, q25, q50, q75, q90 = np.quantile(ratio, [0.10, 0.25, 0.50, 0.75, 0.90])
    return dict(
        n=int(n),
        p10=float(q10),
        p25=float(q25),
        median=float(q50),
        p75=float(q75),
        p90=float(q90),
        iqr=float(q75 - q25),
        mean_clip=float(np.mean(np.clip(ratio, -5.0, 5.0))),
    )


def _process_one_month(
    month_str: str,
    stock_1m_path: Path,
    daily_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, resample to 5m, and align one month of QMT CB 1m + Stock 1m bars."""
    assert_not_sealed(month_str + "-01")
    d_start, d_end, day0, day1 = _month_date_bounds(month_str)
    safe_files = list_safe_qmt_minute_files(month_str)
    if not safe_files:
        return pd.DataFrame(), {"month": month_str, "qmt_files": 0}

    # Filter daily_meta to this month (with lagged t-1 state already attached!)
    dm = daily_meta[
        (daily_meta["trading_date"] >= pd.Timestamp(d_start))
        & (daily_meta["trading_date"] <= pd.Timestamp(d_end))
    ].copy()
    if dm.empty:
        return pd.DataFrame(), {"month": month_str, "qmt_files": len(safe_files), "matched_rows": 0}

    dm["date_id"] = (dm["trading_date"] - pd.Timestamp("1970-01-01")).dt.days.astype(np.int32)
    u_codes = sorted(dm["underlying_code"].dropna().unique().tolist())

    # Convert safe QMT file list into DuckDB string list (never touches >= 20261001)
    qmt_paths = [p.as_posix() for _, _, p in safe_files]
    for qp in qmt_paths:
        assert_not_sealed(qp)

    c = duckdb.connect()
    try:
        c.execute("SET threads=4")
        c.execute("SET memory_limit='2GB'")

        # 1. Resample QMT CB 1m -> 5m bars directly inside DuckDB
        c.register("_dm", dm[["bond_code", "underlying_code", "date_id", "lag_prem", "lag_parity", "lag_close", "main_eligible"]])
        # Pass file list via DuckDB table parameter using list literal
        c.execute("CREATE TEMP TABLE _qmt_paths (p VARCHAR)")
        c.executemany("INSERT INTO _qmt_paths VALUES (?)", [(p,) for p in qmt_paths])

        cb_5m = c.sql(
            f"""
            WITH raw AS (
                SELECT
                    split_part(code, '.', 1) AS bond_code,
                    CAST((CAST(time / 60000 AS BIGINT) + 480) / 1440 AS INTEGER) AS date_id,
                    CAST(((CAST(time / 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min,
                    time,
                    CAST(close AS DOUBLE) AS close,
                    CAST(volume AS DOUBLE) AS volume
                FROM read_parquet({qmt_paths!r})
                WHERE close > 0
            ),
            bucketed AS (
                SELECT
                    bond_code,
                    date_id,
                    CASE
                        WHEN mod_min BETWEEN 571 AND 690 THEN 0
                        WHEN mod_min BETWEEN 781 AND 895 THEN 1
                        ELSE -1
                    END AS sess,
                    CASE
                        WHEN mod_min BETWEEN 571 AND 690 THEN ((mod_min - 571) // 5) * 5 + 575
                        WHEN mod_min BETWEEN 781 AND 895 THEN ((mod_min - 781) // 5) * 5 + 785
                        ELSE -1
                    END AS bar_5m,
                    time,
                    close,
                    volume
                FROM raw
                WHERE (mod_min BETWEEN 571 AND 690) OR (mod_min BETWEEN 781 AND 895)
            ),
            agg AS (
                SELECT
                    bond_code,
                    date_id,
                    sess,
                    bar_5m,
                    arg_max(close, time) AS cb_close,
                    sum(volume) AS cb_vol
                FROM bucketed
                GROUP BY 1, 2, 3, 4
            ),
            rets AS (
                SELECT
                    bond_code,
                    date_id,
                    sess,
                    bar_5m,
                    cb_close,
                    cb_vol,
                    lag(cb_close) OVER (PARTITION BY bond_code, date_id, sess ORDER BY bar_5m) AS prev_close,
                    lag(cb_vol) OVER (PARTITION BY bond_code, date_id, sess ORDER BY bar_5m) AS prev_vol,
                    lag(bar_5m) OVER (PARTITION BY bond_code, date_id, sess ORDER BY bar_5m) AS prev_bar
                FROM agg
            )
            SELECT
                r.bond_code,
                m.underlying_code,
                r.date_id,
                r.sess,
                r.bar_5m,
                CAST((r.cb_close / r.prev_close - 1.0) AS FLOAT) AS r_cb,
                m.lag_prem,
                m.lag_parity,
                m.lag_close,
                m.main_eligible
            FROM rets r
            JOIN _dm m ON r.bond_code = m.bond_code AND r.date_id = m.date_id
            WHERE r.prev_bar = r.bar_5m - 5
              AND r.cb_vol > 0 AND r.prev_vol > 0
              AND r.prev_close > 0 AND r.cb_close > 0
            """
        ).df()

        if cb_5m.empty:
            return pd.DataFrame(), {"month": month_str, "qmt_files": len(safe_files), "matched_rows": 0}

        # 2. Resample underlying stock 1m -> 5m bars directly inside DuckDB (filtered strictly to u_codes & month)
        ts_lo = (day0 * 1440 - 480) * 60000
        ts_hi = ((day1 + 1) * 1440 - 480) * 60000
        codes_sql = ", ".join(f"'{u}'" for u in u_codes)

        stk_5m = c.sql(
            f"""
            WITH raw AS (
                SELECT
                    substr(symbol, 1, 6) AS underlying_code,
                    CAST((CAST(ts / 60000 AS BIGINT) + 480) / 1440 AS INTEGER) AS date_id,
                    CAST(((CAST(ts / 60000 AS BIGINT) + 480) % 1440) AS INTEGER) AS mod_min,
                    ts,
                    CAST(close AS DOUBLE) AS close,
                    CAST(volume AS DOUBLE) AS volume
                FROM read_parquet('{stock_1m_path.as_posix()}')
                WHERE ts >= {ts_lo} AND ts < {ts_hi}
                  AND substr(symbol, 1, 6) IN ({codes_sql})
                  AND close > 0
            ),
            bucketed AS (
                SELECT
                    underlying_code,
                    date_id,
                    CASE
                        WHEN mod_min BETWEEN 571 AND 690 THEN 0
                        WHEN mod_min BETWEEN 781 AND 895 THEN 1
                        ELSE -1
                    END AS sess,
                    CASE
                        WHEN mod_min BETWEEN 571 AND 690 THEN ((mod_min - 571) // 5) * 5 + 575
                        WHEN mod_min BETWEEN 781 AND 895 THEN ((mod_min - 781) // 5) * 5 + 785
                        ELSE -1
                    END AS bar_5m,
                    ts,
                    close,
                    volume
                FROM raw
                WHERE (mod_min BETWEEN 571 AND 690) OR (mod_min BETWEEN 781 AND 895)
            ),
            agg AS (
                SELECT
                    underlying_code,
                    date_id,
                    sess,
                    bar_5m,
                    arg_max(close, ts) AS stk_close,
                    sum(volume) AS stk_vol
                FROM bucketed
                GROUP BY 1, 2, 3, 4
            ),
            rets AS (
                SELECT
                    underlying_code,
                    date_id,
                    sess,
                    bar_5m,
                    stk_close,
                    stk_vol,
                    lag(stk_close) OVER (PARTITION BY underlying_code, date_id, sess ORDER BY bar_5m) AS prev_close,
                    lag(stk_vol) OVER (PARTITION BY underlying_code, date_id, sess ORDER BY bar_5m) AS prev_vol,
                    lag(bar_5m) OVER (PARTITION BY underlying_code, date_id, sess ORDER BY bar_5m) AS prev_bar
                FROM agg
            ),
            with_ret AS (
                SELECT
                    underlying_code,
                    date_id,
                    sess,
                    bar_5m,
                    CASE
                        WHEN prev_bar = bar_5m - 5 AND stk_vol > 0 AND prev_vol > 0 AND prev_close > 0 AND stk_close > 0
                        THEN (stk_close / prev_close - 1.0)
                        ELSE NULL
                    END AS r_s
                FROM rets
            )
            SELECT
                underlying_code,
                date_id,
                sess,
                bar_5m,
                CAST(r_s AS FLOAT) AS r_s,
                CAST(lag(r_s) OVER (PARTITION BY underlying_code, date_id, sess ORDER BY bar_5m) AS FLOAT) AS r_s_lag1
            FROM with_ret
            WHERE r_s IS NOT NULL
            """
        ).df()
    finally:
        c.close()

    joined = cb_5m.merge(stk_5m, on=["underlying_code", "date_id", "sess", "bar_5m"], how="inner")
    # Compact columns for memory-efficient aggregation across 10 months
    joined["prem_idx"] = pd.cut(joined["lag_prem"], bins=PREM_BINS, labels=False, right=False).fillna(-1).astype(np.int8)
    joined["mon_idx"] = pd.cut(joined["lag_parity"], bins=MONEYNESS_BINS, labels=False, right=False).fillna(-1).astype(np.int8)

    out = joined[["r_cb", "r_s", "r_s_lag1", "prem_idx", "mon_idx", "main_eligible"]].copy()
    info = {
        "month": month_str,
        "qmt_files": len(safe_files),
        "cb_5m_rows": int(len(cb_5m)),
        "stk_5m_rows": int(len(stk_5m)),
        "joined_5m_rows": int(len(out)),
        "main_eligible_rows": int(out["main_eligible"].sum()),
        "rss_gb": round(current_rss_gb(), 3),
    }
    del cb_5m, stk_5m, joined
    gc.collect()
    return out, info


def compute_qmt_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """Audit QMT 1m coverage vs daily quoted bond-days in 2025-12..2026-09 by price & premium tier."""
    safe_all = list_safe_qmt_minute_files(month_prefix=None)
    qmt_keys = {(b, pd.Timestamp(f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}")) for b, d8, _ in safe_all}

    win = panel[
        (panel["trading_date"] >= pd.Timestamp(MINUTE_START))
        & (panel["trading_date"] <= pd.Timestamp(MINUTE_END))
        & panel["has_quote"]
    ].copy()
    win["has_qmt_1m"] = [(b, d) in qmt_keys for b, d in zip(win["bond_code"], win["trading_date"])]

    rows = [
        {
            "group_type": "overall",
            "group": "all_quoted_bond_days",
            "n_daily": int(len(win)),
            "n_qmt": int(win["has_qmt_1m"].sum()),
            "coverage_pct": float(win["has_qmt_1m"].mean() * 100.0),
        }
    ]
    win["price_bucket"] = pd.cut(
        win["bond_close"], bins=[-np.inf, 100.0, 115.0, 130.0, np.inf], labels=["<100", "100-115", "115-130", "130+"], right=False
    )
    for grp, g in win.groupby("price_bucket", observed=False):
        rows.append(
            {
                "group_type": "bond_close",
                "group": str(grp),
                "n_daily": int(len(g)),
                "n_qmt": int(g["has_qmt_1m"].sum()),
                "coverage_pct": float(g["has_qmt_1m"].mean() * 100.0) if len(g) else np.nan,
            }
        )
    win["prem_tier"] = pd.cut(win["pit_premium_pct"], bins=PREM_BINS, labels=PREM_LABELS, right=False)
    for grp, g in win.groupby("prem_tier", observed=False):
        rows.append(
            {
                "group_type": "premium_tier",
                "group": str(grp),
                "n_daily": int(len(g)),
                "n_qmt": int(g["has_qmt_1m"].sum()),
                "coverage_pct": float(g["has_qmt_1m"].mean() * 100.0) if len(g) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_5m_elasticity_pipeline() -> dict[str, Any]:
    """Stream 2025-12..2026-09 1m bars -> 5m elasticity distributions and save outputs."""
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_prem_s2_5m"
    spec = {"step": "step2a_5m_elasticity", "start": MINUTE_START, "end": MINUTE_END, "months": len(ALLOWED_STOCK_1M_MONTHS)}
    log_attempt(f"{batch}_5m", batch, "cb_prem_step2a_5m_elasticity", spec, "started", attempt_category="descriptive")

    panel = pd.read_parquet(PREM_OUT / "daily_panel.parquet")
    panel = panel.sort_values(["bond_code", "trading_date"]).reset_index(drop=True)

    # Coverage audit first
    cov_df = compute_qmt_coverage(panel)
    cov_df.to_parquet(PREM_OUT / "qmt_1m_coverage.parquet", index=False)

    # Prepare lagged (t-1) daily state for minute window (2025-12-01..2026-09-30)
    g = panel.groupby("bond_code", sort=False)
    panel["lag_prem"] = g["pit_premium_pct"].shift(1)
    panel["lag_parity"] = g["pit_conversion_value"].shift(1)
    panel["lag_close"] = g["bond_close"].shift(1)
    panel["lag_eligible"] = g["eligible_clean"].shift(1).fillna(False).astype(bool)
    panel["is_ex_div_today"] = panel["cp_step_type"].eq("dividend_bonus")

    dm = panel[
        (panel["trading_date"] >= pd.Timestamp(MINUTE_START))
        & (panel["trading_date"] <= pd.Timestamp(MINUTE_END))
    ][
        [
            "bond_code",
            "underlying_code",
            "trading_date",
            "lag_prem",
            "lag_parity",
            "lag_close",
            "lag_eligible",
            "eligible_clean",
            "is_ex_div_today",
        ]
    ].copy()
    dm["main_eligible"] = (
        dm["eligible_clean"]
        & dm["lag_eligible"]
        & dm["lag_close"].ge(100.0)
        & (~dm["is_ex_div_today"])
        & dm["lag_prem"].notna()
        & dm["lag_parity"].notna()
    )
    del panel
    gc.collect()

    chunks: list[pd.DataFrame] = []
    month_logs: list[dict[str, Any]] = []
    peak_rss = current_rss_gb()
    for month_str, stk_path in ALLOWED_STOCK_1M_MONTHS:
        chunk, info = _process_one_month(month_str, stk_path, dm)
        month_logs.append(info)
        peak_rss = max(peak_rss, info.get("rss_gb", 0.0))
        print(f"  [5m] {month_str}: files={info['qmt_files']}, joined={info.get('joined_5m_rows',0):,}, rss={info.get('rss_gb',0):.2f}GB", flush=True)
        if not chunk.empty:
            chunks.append(chunk)

    all_5m = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    peak_rss = max(peak_rss, current_rss_gb())

    # Filter to main eligible sample (close_{t-1} >= 100, non-ex-div, clean)
    m = all_5m[all_5m["main_eligible"]].copy()
    r_cb = m["r_cb"].to_numpy(dtype=np.float64)
    r_s = m["r_s"].to_numpy(dtype=np.float64)
    r_s1 = m["r_s_lag1"].to_numpy(dtype=np.float64)
    p_idx = m["prem_idx"].to_numpy()
    m_idx = m["mon_idx"].to_numpy()

    # 1. By premium tier (|r_s_5m| >= 0.5%, plus large move up >= +1% vs down <= -1%, plus OLS & Dimson)
    rows_prem = []
    for i, label in enumerate(PREM_LABELS):
        in_grp = p_idx == i
        b0, d0, dsum = _ols_and_dimson(r_s[in_grp], r_s1[in_grp], r_cb[in_grp])
        st05 = _ratio_quantiles(r_cb, r_s, in_grp & (np.abs(r_s) >= 0.005))
        st_up05 = _ratio_quantiles(r_cb, r_s, in_grp & (r_s >= 0.005))
        st_dn05 = _ratio_quantiles(r_cb, r_s, in_grp & (r_s <= -0.005))
        st_up10 = _ratio_quantiles(r_cb, r_s, in_grp & (r_s >= 0.010))
        st_dn10 = _ratio_quantiles(r_cb, r_s, in_grp & (r_s <= -0.010))
        rows_prem.append(
            {
                "prem_tier": label,
                "n_all_bars": int(in_grp.sum()),
                "ols_beta_lag0": b0,
                "dimson_beta_lag0": d0,
                "dimson_beta_sum": dsum,
                "n_move_ge05pct": st05["n"],
                "p10": st05["p10"],
                "p25": st05["p25"],
                "median": st05["median"],
                "p75": st05["p75"],
                "p90": st05["p90"],
                "iqr": st05["iqr"],
                "mean_clip": st05["mean_clip"],
                "median_up_ge05": st_up05["median"],
                "median_dn_le05": st_dn05["median"],
                "n_up_ge10": st_up10["n"],
                "median_up_ge10": st_up10["median"],
                "n_dn_le10": st_dn10["n"],
                "median_dn_le10": st_dn10["median"],
            }
        )
    by_prem = pd.DataFrame(rows_prem)

    # 2. By moneyness tier
    rows_mon = []
    for j, label in enumerate(MONEYNESS_LABELS):
        in_grp = m_idx == j
        b0, d0, dsum = _ols_and_dimson(r_s[in_grp], r_s1[in_grp], r_cb[in_grp])
        st05 = _ratio_quantiles(r_cb, r_s, in_grp & (np.abs(r_s) >= 0.005))
        st_up05 = _ratio_quantiles(r_cb, r_s, in_grp & (r_s >= 0.005))
        st_dn05 = _ratio_quantiles(r_cb, r_s, in_grp & (r_s <= -0.005))
        rows_mon.append(
            {
                "moneyness_tier": label,
                "n_all_bars": int(in_grp.sum()),
                "ols_beta_lag0": b0,
                "dimson_beta_sum": dsum,
                "n_move_ge05pct": st05["n"],
                "p10": st05["p10"],
                "p25": st05["p25"],
                "median": st05["median"],
                "p75": st05["p75"],
                "p90": st05["p90"],
                "iqr": st05["iqr"],
                "median_up_ge05": st_up05["median"],
                "median_dn_le05": st_dn05["median"],
            }
        )
    by_mon = pd.DataFrame(rows_mon)

    # 3. 2D cross-tab (premium tier x moneyness)
    rows_2d = []
    for i, plab in enumerate(PREM_LABELS):
        for j, mlab in enumerate(MONEYNESS_LABELS):
            in_grp = (p_idx == i) & (m_idx == j)
            b0, _, dsum = _ols_and_dimson(r_s[in_grp], r_s1[in_grp], r_cb[in_grp])
            st05 = _ratio_quantiles(r_cb, r_s, in_grp & (np.abs(r_s) >= 0.005))
            rows_2d.append(
                {
                    "prem_tier": plab,
                    "moneyness_tier": mlab,
                    "n_all_bars": int(in_grp.sum()),
                    "n_move_ge05pct": st05["n"],
                    "median": st05["median"],
                    "p25": st05["p25"],
                    "p75": st05["p75"],
                    "ols_beta_lag0": b0,
                    "dimson_beta_sum": dsum,
                }
            )
    cross_2d = pd.DataFrame(rows_2d)

    by_prem.to_parquet(PREM_OUT / "m5_elast_by_prem.parquet", index=False)
    by_mon.to_parquet(PREM_OUT / "m5_elast_by_moneyness.parquet", index=False)
    cross_2d.to_parquet(PREM_OUT / "m5_elast_cross_2d.parquet", index=False)
    meta_json = PREM_OUT / "m5_run_meta.json"
    meta = {
        "months": month_logs,
        "total_joined_bars": int(len(all_5m)),
        "main_eligible_bars": int(len(m)),
        "peak_rss_gb": round(peak_rss, 3),
    }
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    log_attempt(
        f"{batch}_5m",
        batch,
        "cb_prem_step2a_5m_elasticity",
        spec,
        "completed",
        attempt_category="descriptive",
        metrics={
            "total_joined_bars": int(len(all_5m)),
            "main_eligible_bars": int(len(m)),
            "peak_rss_gb": round(peak_rss, 3),
        },
        artifact=str(PREM_OUT / "m5_elast_by_prem.parquet"),
    )

    return {
        "coverage": cov_df,
        "by_prem": by_prem,
        "by_moneyness": by_mon,
        "cross_2d": cross_2d,
        "meta": meta,
    }


if __name__ == "__main__":
    out = run_5m_elasticity_pipeline()
    print("\n=== QMT 1m COVERAGE (2025-12..2026-09) ===")
    print(out["coverage"].to_string(index=False))
    print("\n=== 5-MIN ELASTICITY BY PREMIUM TIER ===")
    print(out["by_prem"].to_string(index=False))
    print("\n=== 5-MIN ELASTICITY BY MONEYNESS ===")
    print(out["by_moneyness"].to_string(index=False))
    print("\nPeak RSS (GB):", out["meta"]["peak_rss_gb"])
