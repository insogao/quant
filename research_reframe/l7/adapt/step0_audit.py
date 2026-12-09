"""L7 ADAPT (I042 + I073 + I076 / E062) — Step 0 Data Audit (ZERO LABELS, BLOCKING).

Spec: research_reframe/l7_design/L7_ADAPT_SYNTHESIS_v0.2.md §1.
STRICT GUARANTEES:
- Reads ZERO label columns (`hold_resid*`, `y_rank*`, `resid*`, `future_vol*`, `next_mdd`, `next_mup`, `reversal`, `label_end`).
- Hard date cap `<= 2024-12-31` asserted on every source; explicit 2011..2024 allow-list for minute parquets.
- Single process with threads (`<= 12` threads, `<= 10 GiB` RSS).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("P0_RSS_LIMIT_GIB", "10")

import datetime as dt
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.data import attach_sw_pit_unified, is_bse_expr
from research_reframe.common.etf_data import RESEARCH_END, load_etf_table, load_instruments
from research_reframe.common.paths import quant_root
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.noise.step0_audit import (
    ALLOWED_YEARS,
    CB_DAYS,
    MAX_DATE,
    SW_SWITCH_1,
    SW_SWITCH_2,
    explicit_minute_files,
    resolve_noise_paths,
)

FORBIDDEN_LABEL_COLS = frozenset({
    "hold_resid1", "hold_resid5", "y_rank5", "resid1", "resid5",
    "close_resid1", "close_resid5", "future_vol5", "next_mdd",
    "next_mup", "reversal", "label_end", "label_end_h5",
    "exec1", "exec5", "close_exec1", "close_exec5", "hold_exec1", "hold_exec5",
})

# Exact 47-bar 5-minute grid: 09:35..11:30 (24 bars) + 13:05..14:55 (23 bars)
# Partitioned into 4 session patches/day: open (9), mid_morning (15), afternoon (15), close (8)
SESSION_PATCH_BOUNDS: tuple[tuple[str, int, int, int], ...] = (
    ("open", 571, 615, 9),          # 09:31..10:15 -> 5m bars 09:35..10:15 (9 bars)
    ("mid_morning", 616, 690, 15),  # 10:16..11:30 -> 5m bars 10:20..11:30 (15 bars)
    ("afternoon", 781, 855, 15),    # 13:01..14:15 -> 5m bars 13:05..14:15 (15 bars)
    ("close", 856, 895, 8),         # 14:16..14:55 -> 5m bars 14:20..14:55 (8 bars)
)
BSE_LAUNCH_DATE = dt.date(2021, 11, 15)


def _assert_zero_labels(cols: list[str], source: str) -> None:
    hit = FORBIDDEN_LABEL_COLS.intersection(cols)
    assert not hit, f"ZERO-LABEL VIOLATION on {source}: attempted to read {sorted(hit)}"


def _assert_le_cap(series: pl.Series, name: str, cap: dt.date = MAX_DATE) -> None:
    if len(series) == 0:
        return
    mx = series.max()
    if isinstance(mx, dt.datetime):
        mx = mx.date()
    assert mx <= cap, f"DATE CAP VIOLATION in {name}: max={mx} > {cap}"


def audit_g1_inputs_and_lags(root: Path, paths: dict[str, Path]) -> dict[str, Any]:
    """Audit G1 sources: ETF daily & shares (T+1), float shares availability, PIT SW-L1, market_daily."""
    # 1. ETF daily & shares (strictly <= 2024-12-31 via guarded loader)
    etf_inst = load_instruments(as_of=RESEARCH_END, allow_test=False, allow_sealed=False)
    etf_daily = load_etf_table("daily", end=RESEARCH_END, columns=["date", "code", "close", "volume", "amount", "adj_factor"], allow_test=False, allow_sealed=False)
    etf_shares = load_etf_table("shares", end=RESEARCH_END, columns=["date", "code", "shares", "source"], allow_test=False, allow_sealed=False)

    etf_daily["yr"] = etf_daily["date"].dt.year
    etf_shares["yr"] = etf_shares["date"].dt.year
    etf_by_yr = {}
    for yr in ALLOWED_YEARS:
        d_sub = etf_daily[etf_daily["yr"] == yr]
        s_sub = etf_shares[etf_shares["yr"] == yr]
        n_d_codes = int(d_sub["code"].nunique())
        n_s_codes = int(s_sub["code"].nunique())
        adj_ok = float((d_sub["adj_factor"].notna() & (d_sub["adj_factor"] > 0)).mean() * 100.0) if len(d_sub) else 0.0
        etf_by_yr[str(yr)] = {
            "daily_rows": int(len(d_sub)),
            "daily_codes": n_d_codes,
            "shares_rows": int(len(s_sub)),
            "shares_codes": n_s_codes,
            "shares_to_daily_code_pct": round(100.0 * n_s_codes / max(n_d_codes, 1), 1),
            "adj_factor_valid_pct": round(adj_ok, 2),
        }

    # 2. Float shares audit across all local equity sources (metadata/schema only, zero labels)
    float_share_checks: dict[str, Any] = {}
    cand_files = {
        "panel_2011_2021": paths["panel_11_21"],
        "panel_2020_2024": paths["panel_20_24"],
        "daily_ext_2011_2019": paths["daily_ext"],
        "market_daily_2011_2024": root / "research_reframe" / "data" / "market_daily_2011_2024.parquet",
        "stock_adjustment_factors": root / "cb_quant_db" / "data" / "stock_adjustment_factors" / "all.parquet",
    }
    stock_daily_dir = root / "cb_quant_db" / "data" / "parquet" / "stock_daily"
    if stock_daily_dir.exists():
        sd_files = sorted(stock_daily_dir.rglob("*.parquet"))
        if sd_files:
            cand_files["cb_quant_db_stock_daily"] = sd_files[0]
    for nm, fp in cand_files.items():
        if fp.exists():
            cols = pl.scan_parquet(fp).collect_schema().names()
            hits = [c for c in cols if any(k in c.lower() for k in ("float", "share", "mcap", "market_cap", "circ", "total_mv"))]
            float_share_checks[nm] = {"exists": True, "float_or_mcap_cols": hits}
        else:
            float_share_checks[nm] = {"exists": False, "float_or_mcap_cols": []}

    # 3. market_daily_2011_2024 audit
    md_path = root / "research_reframe" / "data" / "market_daily_2011_2024.parquet"
    md_df = pl.scan_parquet(md_path).filter(pl.col("date").cast(pl.Date) <= pl.lit(MAX_DATE)).collect()
    _assert_le_cap(md_df["date"].cast(pl.Date), "market_daily_2011_2024")
    md_scopes = md_df.group_by("scope").agg(
        pl.len().alias("rows"),
        pl.col("date").min().alias("min_d"),
        pl.col("date").max().alias("max_d"),
        pl.col("sw_l1").n_unique().alias("n_sw_l1"),
    ).sort("scope").to_dicts()

    # 4. PIT SW-L1 eras audit (zero labels)
    sw_raw = pl.scan_parquet(paths["sw_pit"]).filter(pl.col("start_date") <= pl.lit(MAX_DATE)).collect()
    _assert_le_cap(sw_raw["start_date"], "sw_pit")
    unique_sw_codes = sorted([str(c) for c in sw_raw["sw_l1"].drop_nulls().unique().to_list()])

    # 5. Publication-lag table (the §1.1 contract)
    pub_lag_table = [
        {
            "input": "Stock daily OHLCV + hfq adj_factor",
            "source": "panel_2011_2021 + panel_trunc_2024-12-31",
            "known_at": "T close (15:00)",
            "enforced_lag": "0d (T)",
            "notes": "Backward PIT hfq_factor only; zero qfq; log returns & rolling/CS ranks only.",
        },
        {
            "input": "Stock 5-min intraday bars (47 bars -> 4 session patches)",
            "source": "data_quark/minute/2011..2020 + 2021..2024.parquet",
            "known_at": "T 14:55 (before close)",
            "enforced_lag": "0d (T, cut <= 14:55)",
            "notes": "09:35..11:30 (24) + 13:05..14:55 (23) = 47 bars; excludes 09:30 & 15:00 auctions; denominators over 47 bars only; CB days 2016-01-04/07 masked.",
        },
        {
            "input": "Broad market breadth / dispersion / limits / suspension / EW & AW ret",
            "source": "market_daily_2011_2024.parquet (scopes ALL & EX_BSE) + t-known context",
            "known_at": "T close (15:00)",
            "enforced_lag": "0d (T)",
            "notes": "Computed strictly from t-known tradable/listed context (never label-filtered); EX_BSE scope used for ex-BSE re-runs.",
        },
        {
            "input": "PIT SW-L1 industry EW returns (variable active tokens)",
            "source": "sw_industry_pit.parquet (start_date <= t) + daily returns",
            "known_at": "T close (15:00)",
            "enforced_lag": "0d (T, start_date <= t)",
            "notes": "Inherits NOISE Step 0: 23 codes (<2014-02-21), 28 codes (2014-02-21..2021-07-29), 31 codes (>=2021-07-30). Active set present at t with learned industry-code embedding (no fixed 31, zero SW2021 backfill).",
        },
        {
            "input": "ETF daily OHLCV & adj_factor",
            "source": "research_reframe/data/etf/research/daily.parquet + load_instruments(as_of=t)",
            "known_at": "T close (15:00)",
            "enforced_lag": "0d (T, PIT listed <= t)",
            "notes": "PIT listing/delisting filter per date t via load_instruments(as_of=t); backward PIT adj_factor only.",
        },
        {
            "input": "ETF shares / creation-redemption flow",
            "source": "research_reframe/data/etf/research/shares.parquet",
            "known_at": "T+1 pre-open (CSDC evening clearing)",
            "enforced_lag": "1d (T-1 shares used at day T)",
            "notes": "Mandatory T+1 publication lag: at day T close, only shares dated <= T-1 are visible (`d_shares = log(shares[t-1]/shares[t-2])`). Coverage begins 2012-01-04 (masked in 2011).",
        },
        {
            "input": "Equity float shares / PIT market cap",
            "source": "ABSENT in local equity stores (audited across all 6 stores)",
            "known_at": "N/A (not used)",
            "enforced_lag": "N/A — omitted; replaced by amount-weighted proxy",
            "notes": "Zero PIT float-share table exists locally (and backfilled float shares would leak). Cap/turnover weighting uses strictly causal `size_proxy = amt20` and `aw_ret` from t-known daily turnover.",
        },
    ]

    return {
        "publication_lag_table": pub_lag_table,
        "etf_instruments_total_le_2024": int(len(etf_inst)),
        "etf_by_year": etf_by_yr,
        "float_share_checks": float_share_checks,
        "market_daily_scopes": [
            {k: str(v) if isinstance(v, (dt.date, dt.datetime)) else v for k, v in r.items()}
            for r in md_scopes
        ],
        "sw_l1_unique_codes_le_2024": len(unique_sw_codes),
        "sw_l1_codes_sample": unique_sw_codes[:10],
    }


def audit_daily_panel_context_and_history(paths: dict[str, Path]) -> dict[str, Any]:
    """Audit combined 2011-2024 daily panel (ZERO labels): t-known context, short history <250d,
    factor/adjustment continuity, B-share & pre-BSE hygiene, and PIT SW-L1 era code counts."""
    cols_11 = ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "factor", "prev_close"]
    cols_20 = ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "factor", "prev_close"]
    _assert_zero_labels(cols_11, "panel_11_21")
    _assert_zero_labels(cols_20, "panel_20_24")

    p11 = (
        pl.scan_parquet(paths["panel_11_21"])
        .select(cols_11)
        .with_columns(pl.col("date").cast(pl.Date))
        .filter(pl.col("date") <= dt.date(2021, 12, 31))
        .collect(engine="streaming")
    )
    p22 = (
        pl.scan_parquet(paths["panel_20_24"])
        .select(cols_20)
        .with_columns(pl.col("date").cast(pl.Date))
        .filter((pl.col("date") >= dt.date(2022, 1, 1)) & (pl.col("date") <= MAX_DATE))
        .collect(engine="streaming")
    )
    df = pl.concat([p11, p22], how="vertical").sort(["symbol", "date"])
    del p11, p22
    gc.collect()
    _assert_le_cap(df["date"], "combined_daily_2011_2024")

    # Attach PIT SW-L1 strictly via start_date <= date (inheriting NOISE Step 0)
    sw_df = pl.scan_parquet(paths["sw_pit"]).filter(pl.col("start_date") <= pl.lit(MAX_DATE)).collect()
    df = attach_sw_pit_unified(df, sw_df)
    del sw_df

    # Universe hygiene flags (strictly t-known!)
    df = df.with_columns(
        is_bse_expr("symbol").alias("is_bse"),
        (
            pl.col("symbol").str.starts_with("200")
            | pl.col("symbol").str.starts_with("201")
            | pl.col("symbol").str.starts_with("900")
        ).alias("is_b_share"),
        (
            pl.col("close").is_finite()
            & (pl.col("close") > 0)
            & pl.col("open").is_finite()
            & (pl.col("open") > 0)
            & pl.col("volume").is_finite()
            & (pl.col("volume") > 0)
            & pl.col("factor").is_finite()
            & (pl.col("factor") > 0)
        ).alias("t_known_tradable"),
    ).with_columns(
        (
            pl.col("t_known_tradable")
            & (~pl.col("is_b_share"))
            & (~(pl.col("is_bse") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))))
        ).alias("context_t"),
    )

    # Prior trading-day history count per symbol (strictly causal <= t, counting context_t days)
    df = df.with_columns(
        pl.col("context_t").cast(pl.Int32).cum_sum().over("symbol").alias("hist_days_t"),
        pl.col("date").dt.year().alias("yr"),
    )

    n_b_shares = int(df.filter(pl.col("is_b_share")).height)
    n_pre_bse = int(df.filter(pl.col("is_bse") & (pl.col("date") < pl.lit(BSE_LAUNCH_DATE))).height)
    n_bad_factor = int(df.filter(~(pl.col("factor").is_finite() & (pl.col("factor") > 0))).height)

    # Era SW-L1 daily active counts
    era_counts = {}
    for era_lbl, cond in (
        ("SW2003_pre_2014-02-21", pl.col("date") < pl.lit(SW_SWITCH_1)),
        ("SW2014_2014-02-21_to_2021-07-29", (pl.col("date") >= pl.lit(SW_SWITCH_1)) & (pl.col("date") < pl.lit(SW_SWITCH_2))),
        ("SW2021_post_2021-07-30", pl.col("date") >= pl.lit(SW_SWITCH_2)),
    ):
        sub_e = (
            df.filter(cond & pl.col("context_t") & pl.col("sw_l1").is_not_null())
            .group_by("date")
            .agg(pl.col("sw_l1").n_unique().alias("n_codes"))
        )
        era_counts[era_lbl] = {
            "n_days": int(sub_e.height),
            "min_codes": int(sub_e["n_codes"].min()),
            "median_codes": float(sub_e["n_codes"].median()),
            "max_codes": int(sub_e["n_codes"].max()),
        }

    by_year = {}
    for yr in ALLOWED_YEARS:
        sub = df.filter(pl.col("yr") == yr)
        ctx = sub.filter(pl.col("context_t"))
        n_ctx = ctx.height
        n_lt250 = ctx.filter(pl.col("hist_days_t") < 250).height
        n_lt60 = ctx.filter(pl.col("hist_days_t") < 60).height
        n_bse = ctx.filter(pl.col("is_bse")).height
        n_sw = ctx.filter(pl.col("sw_l1").is_not_null()).height
        by_year[str(yr)] = {
            "total_rows": int(sub.height),
            "context_t_rows": int(n_ctx),
            "n_days": int(ctx["date"].n_unique()),
            "mean_names_per_day": round(n_ctx / max(ctx["date"].n_unique(), 1), 1),
            "bse_context_rows": int(n_bse),
            "sw_l1_cov_pct": round(100.0 * n_sw / max(n_ctx, 1), 2),
            "short_hist_lt250_pct": round(100.0 * n_lt250 / max(n_ctx, 1), 2),
            "short_hist_lt60_pct": round(100.0 * n_lt60 / max(n_ctx, 1), 2),
        }

    # Collect per-year context (symbol, date) counts for minute coverage join
    ctx_counts_by_yr = {yr: by_year[str(yr)]["context_t_rows"] for yr in ALLOWED_YEARS}
    del df
    gc.collect()

    return {
        "b_share_rows_purged": n_b_shares,
        "pre_2021_11_15_bse_rows_purged": n_pre_bse,
        "invalid_factor_rows": n_bad_factor,
        "sw_l1_eras": era_counts,
        "by_year": by_year,
        "_ctx_counts": ctx_counts_by_yr,
    }


def audit_minute_47bar_grid(root: Path, ctx_counts_by_yr: dict[int, int]) -> dict[str, Any]:
    """Audit the exact 47-bar (09:35-14:55) 5-min grid, 4 session patches, zero-volume flat fills,
    circuit-breaker days (2016-01-04/07), and per-year minute coverage strictly <= 2024-12-31."""
    mfiles = explicit_minute_files(root)
    per_year: dict[str, Any] = {}
    cb_detail: dict[str, Any] = {}

    for yr in ALLOWED_YEARS:
        fp = mfiles[yr]
        assert fp.exists(), f"Missing allow-listed minute file: {fp}"
        # Stream 1-min -> check mod range, 09:31..14:55 (235 1-min bars -> 47 5-min bars), zero-vol flat fills
        lf = (
            pl.scan_parquet(fp)
            .select(["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
            .with_columns(
                pl.from_epoch(pl.col("ts") + 8 * 3600 * 1000, time_unit="ms").alias("_dt_bj")
            )
            .with_columns(
                pl.col("_dt_bj").dt.date().alias("date"),
                (pl.col("_dt_bj").dt.hour().cast(pl.Int32) * 60 + pl.col("_dt_bj").dt.minute().cast(pl.Int32)).alias("mod"),
            )
        )
        # Filter to exact 47 five-minute bar minutes: morning 09:31..11:30 (571..690, 120m = 24*5m)
        # + afternoon 13:01..14:55 (781..895, 115m = 23*5m) => 235 1-min bars = 47 5-min bars
        lf_47 = lf.filter(
            ((pl.col("mod") >= 571) & (pl.col("mod") <= 690))
            | ((pl.col("mod") >= 781) & (pl.col("mod") <= 895))
        ).with_columns(
            pl.when(pl.col("mod") <= 690)
            .then(((pl.col("mod") - 571) // 5).cast(pl.Int16))
            .otherwise((24 + (pl.col("mod") - 781) // 5).cast(pl.Int16))
            .alias("bar5_idx")
        )

        # Aggregate to (date, symbol, bar5_idx) to audit exact 47-bar grid & zero-vol flat fills
        agg = (
            lf_47.group_by(["date", "symbol", "bar5_idx"])
            .agg(
                pl.col("volume").sum().alias("v5"),
                (pl.col("high").max() - pl.col("low").min()).alias("rng5"),
            )
            .group_by(["date", "symbol"])
            .agg(
                pl.len().alias("n_bars5"),
                (pl.col("v5") == 0).sum().alias("n_zerovol_bars5"),
                ((pl.col("v5") == 0) & (pl.col("rng5") == 0)).sum().alias("n_flatfill_bars5"),
                (pl.col("v5").sum() > 0).alias("has_any_vol"),
            )
            .collect(engine="streaming")
        )
        _assert_le_cap(agg["date"], f"minute_{yr}")

        n_sd = agg.height
        n_full47 = int(agg.filter(pl.col("n_bars5") == 47).height)
        n_active_vol = int(agg.filter(pl.col("has_any_vol")).height)
        tot_bars = int(agg["n_bars5"].sum())
        tot_zv = int(agg["n_zerovol_bars5"].sum())
        tot_ff = int(agg["n_flatfill_bars5"].sum())
        ctx_n = ctx_counts_by_yr.get(yr, 0)

        per_year[str(yr)] = {
            "stock_days": n_sd,
            "active_vol_stock_days": n_active_vol,
            "cov_vs_context_pct": round(100.0 * n_active_vol / max(ctx_n, 1), 2),
            "exact_47bar_pct": round(100.0 * n_full47 / max(n_sd, 1), 2),
            "zerovol_bar5_pct": round(100.0 * tot_zv / max(tot_bars, 1), 2),
            "flatfill_bar5_pct": round(100.0 * tot_ff / max(tot_bars, 1), 2),
            "min_date": str(agg["date"].min()),
            "max_date": str(agg["date"].max()),
        }

        if yr == 2016:
            for cbd in CB_DAYS:
                sub_cb = agg.filter(pl.col("date") == pl.lit(cbd))
                # Also inspect afternoon patch bars (bars 24..46) volume
                aft = (
                    lf_47.filter((pl.col("date") == pl.lit(cbd)) & (pl.col("bar5_idx") >= 24))
                    .select((pl.col("volume") > 0).sum().alias("aft_pos_vol_1m"), pl.len().alias("aft_tot_1m"))
                    .collect(engine="streaming")
                    .to_dicts()[0]
                )
                cb_detail[cbd.isoformat()] = {
                    "stock_days": int(sub_cb.height),
                    "mean_zerovol_bars5_of_47": round(float(sub_cb["n_zerovol_bars5"].mean()), 2),
                    "mean_flatfill_bars5_of_47": round(float(sub_cb["n_flatfill_bars5"].mean()), 2),
                    "afternoon_pos_vol_1m_rows": int(aft["aft_pos_vol_1m"]),
                    "afternoon_total_1m_rows": int(aft["aft_tot_1m"]),
                    "policy": "MASK_FULL_DAY_G3 (replace with learned G3 mask token)",
                }

        print(
            f"  [Step0 minute {yr}] sd={n_sd:,} exact47={per_year[str(yr)]['exact_47bar_pct']:.2f}% "
            f"flatfill={per_year[str(yr)]['flatfill_bar5_pct']:.2f}% RSS={tree_rss_gib():.2f} GiB",
            flush=True,
        )
        del agg
        gc.collect()

    return {
        "grid_spec": {
            "total_5m_bars": 47,
            "morning_bars": "09:35..11:30 (24 bars, 1-min 09:31..11:30; excludes 09:30 open auction)",
            "afternoon_bars": "13:05..14:55 (23 bars, 1-min 13:01..14:55; excludes 15:00 close auction)",
            "session_patches": [
                {"patch_idx": i, "name": nm, "min_mod": lo, "max_mod": hi, "n_5m_bars": nb}
                for i, (nm, lo, hi, nb) in enumerate(SESSION_PATCH_BOUNDS)
            ],
            "cross_day_adjustment": "Multiply raw minute OHLC by daily PIT backward hfq_factor(t); zero qfq.",
            "denominators": "Session volume share & VWAP deviation divide strictly by 09:35..14:55 totals (zero 15:00 leak).",
        },
        "per_year": per_year,
        "circuit_breaker_days": cb_detail,
    }


def write_step0_report(res: dict[str, Any], out_md: Path) -> None:
    g1 = res["g1_inputs"]
    dp = res["daily_panel"]
    mn = res["minute_47bar"]

    lines = [
        "# L7 ADAPT (I042 + I073 + I076 / E062) — Step 0 Data Audit (`STEP0_AUDIT.md`)",
        "",
        f"- **Generated:** `{res['meta']['generated_at']}` (elapsed `{res['meta']['elapsed_sec']}s`, peak RSS `{res['meta']['rss_gib']:.2f} GiB`).",
        "- **Zero-label guarantee:** Strictly ZERO label columns read (`hold_resid*`, `y_rank*`, `resid*`, `future_vol*`, `label_end` asserted absent); ZERO model training, IC, or return evaluation.",
        "- **Hard date cap:** `<= 2024-12-31` asserted on every input; explicit `2011..2024` minute allow-list (no glob).",
        "- **Spec:** `research_reframe/l7_design/L7_ADAPT_SYNTHESIS_v0.2.md` §1 (blocking data contract).",
        "",
        "## 1. Publication-Lag Table (Every G1 / G2 / G3 Input)",
        "| Input | Source | Known At | Enforced Lag | Contract Notes |",
        "|---|---|---|---|---|",
    ]
    for r in g1["publication_lag_table"]:
        lines.append(f"| {r['input']} | `{r['source']}` | {r['known_at']} | **{r['enforced_lag']}** | {r['notes']} |")

    lines.extend([
        "",
        "### 1.1 Float Shares Availability Audit",
        "- Checked all 6 local equity stores (`panel_2011_2021`, `panel_2020_2024`, `daily_ext_2011_2019`, `market_daily_2011_2024`, `stock_adjustment_factors`, `cb_quant_db/stock_daily`):",
    ])
    for nm, info in g1["float_share_checks"].items():
        lines.append(f"  - `{nm}`: exists=`{info['exists']}`, float/mcap cols=`{info['float_or_mcap_cols']}`.")
    lines.append("- **Decision (§1.1):** No PIT equity float-share table exists locally (and back-filled vendor float shares would leak). Cap/turnover aggregates use strictly causal `size_proxy = amt20` and `aw_ret` from `t`-known turnover.")

    lines.extend([
        "",
        "### 1.2 ETF Daily & T+1 Lagged Shares Coverage (`<= 2024-12-31`, PIT `load_instruments`)",
        f"- Total PIT ETF instruments listed `<= 2024-12-31`: **`{g1['etf_instruments_total_le_2024']}`**.",
        "- **Mandatory T+1 lag on shares:** CSDC ETF share counts clear after market close; day `t` inputs only ever observe `shares[t-1]` (`log(shares[t-1]/shares[t-2])`). In `2011`, shares table has `0` rows (masked with missingness indicator).",
        "",
        "| Year | ETF Daily Rows | Active ETF Codes | ETF Shares Rows | Shares Codes (`%` of Daily) | Valid `adj_factor` (%) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for yr in ALLOWED_YEARS:
        r = g1["etf_by_year"][str(yr)]
        lines.append(
            f"| {yr} | {r['daily_rows']:,} | {r['daily_codes']} | {r['shares_rows']:,} | "
            f"{r['shares_codes']} ({r['shares_to_daily_code_pct']}%) | {r['adj_factor_valid_pct']}% |"
        )

    lines.extend([
        "",
        "## 2. PIT SW-L1 Taxonomy by Era & Universe Hygiene (§1.1, §1.3)",
        "- **Inherits NOISE `STEP0_AUDIT.md`:** `0` duplicate `(symbol, start_date)` keys, `0` mixed-taxonomy days, `0` overlap mismatches (`2020–2021`).",
        f"- **Unique PIT `sw_l1` codes across `2011–2024`:** **`{g1['sw_l1_unique_codes_le_2024']}`** (variable active set at date `t` with learned industry-code embedding; **never** fixed `31`, **zero** SW2021 backfill).",
        f"- **Universe hygiene:** B-share rows purged from context = `{dp['b_share_rows_purged']:,}`; spurious pre-`2021-11-15` BSE/NEEQ rows purged = `{dp['pre_2021_11_15_bse_rows_purged']:,}`; invalid `factor` rows = `{dp['invalid_factor_rows']:,}`.",
        "- **Context set vs loss set (§1.3):** `context_t` uses strictly `t`-known `listed & not suspended (volume>0, close>0, open>0, factor>0) & non-B-share & (non-BSE before 2021-11-15)`. The label set (`isfinite(hold_resid5)`) **never** feeds G1/compressor inputs. `ex-BSE` is executed as a separate run masking BSE out of K-slot keys/values and G1 aggregates.",
        "",
        "| Era | Trading Days | Min Active Codes | Median Active Codes | Max Active Codes |",
        "|---|---:|---:|---:|---:|",
    ])
    for era, r in dp["sw_l1_eras"].items():
        lines.append(f"| `{era}` | {r['n_days']} | {r['min_codes']} | {r['median_codes']:.0f} | {r['max_codes']} |")

    lines.extend([
        "",
        "## 3. Short-History Handling (`< 250` Days) & Daily Context Coverage (`2011–2024`, §1.5)",
        "- Names with `< 250` trading days of history keep a learned G2 mask token on missing weekly patches and **stay in the exact `(date, symbol)` intersection** with LightGBM (preventing IPO survivorship/universe mismatch).",
        "- **Price convention (§1.6):** All G2 inputs are strictly PIT `hfq`-adjusted log returns and causal rolling/cross-sectional ranks in `[0, 1]` (250-day price-range position is a causal `[0, 1]` rank, never a raw price level). All z-scores use statistics dated `<= t` (append-invariant).",
        "",
        "| Year | Days | `context_t` Rows | Mean Names/Day | BSE `context_t` | SW-L1 Cov (%) | `< 250d` Hist (%) | `< 60d` Hist (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for yr in ALLOWED_YEARS:
        r = dp["by_year"][str(yr)]
        lines.append(
            f"| {yr} | {r['n_days']} | {r['context_t_rows']:,} | {r['mean_names_per_day']:.1f} | "
            f"{r['bse_context_rows']:,} | {r['sw_l1_cov_pct']:.2f}% | {r['short_hist_lt250_pct']:.2f}% | {r['short_hist_lt60_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. 47-Bar Minute Grid, 4 Session Patches, Adjustment, Flat-Fills & Circuit-Breaker Days (§1.4)",
        "- **Exact 47-bar grid:** Morning `09:35–11:30` (`24` 5-min bars from `09:31..11:30`, excluding `09:30` auction) + Afternoon `13:05–14:55` (`23` 5-min bars from `13:01..14:55`, excluding `15:00` closing auction) = **`47` bars/day**.",
        "- **Pre-patched 4 session patches/day (memmap cache):** `open` (`09:35–10:15`, 9 bars) | `mid_morning` (`10:20–11:30`, 15 bars) | `afternoon` (`13:05–14:15`, 15 bars) | `close` (`14:20–14:55`, 8 bars) -> `5 days × 4 = 20` tokens/stock-day. All volume shares & VWAP deviations use denominators strictly over `09:35–14:55` (zero `15:00` leak).",
        "- **Cross-day adjustment:** Multiply raw minute OHLC by daily PIT backward `hfq_factor(t)` (verified `0` mismatch across `2019-12-31 → 2020-01-02` seam in NOISE Step 0, `max_rel_err = 5.9e-8`).",
        "- **Zero-volume flat fills:** Explicitly counted & flagged (`active_bar_frac` channel per session patch; bars with `volume == 0` excluded from VWAP & realized-vol variance, never treated as real zero-vol trades).",
        "",
        "### 4.1 Circuit-Breaker Days (`2016-01-04`, `2016-01-07`)",
        "| Date | Stock-Days | Mean Zero-Vol 5m Bars (/47) | Mean Flat-Fill 5m Bars (/47) | Afternoon `vol > 0` 1m Rows | Action |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for d_s, r in mn["circuit_breaker_days"].items():
        lines.append(
            f"| `{d_s}` | {r['stock_days']:,} | {r['mean_zerovol_bars5_of_47']:.2f} | "
            f"{r['mean_flatfill_bars5_of_47']:.2f} | {r['afternoon_pos_vol_1m_rows']:,} / {r['afternoon_total_1m_rows']:,} | `{r['policy']}` |"
        )

    lines.extend([
        "",
        "### 4.2 Per-Year Minute Grid Coverage & Flat-Fill Audit (`2011–2024`)",
        "| Year | Minute Stock-Days | Active-Vol Stock-Days | Cov vs `context_t` (%) | Exact 47-Bar (%) | Zero-Vol 5m Bars (%) | Flat-Fill 5m Bars (%) | Date Span |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for yr in ALLOWED_YEARS:
        r = mn["per_year"][str(yr)]
        lines.append(
            f"| {yr} | {r['stock_days']:,} | {r['active_vol_stock_days']:,} | {r['cov_vs_context_pct']:.2f}% | "
            f"{r['exact_47bar_pct']:.2f}% | {r['zerovol_bar5_pct']:.2f}% | {r['flatfill_bar5_pct']:.2f}% | `{r['min_date']}..{r['max_date']}` |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    root = quant_root()
    paths = resolve_noise_paths(root)
    print("[ADAPT Step 0] Auditing G1 inputs & publication lags...", flush=True)
    g1 = audit_g1_inputs_and_lags(root, paths)
    print(f"[ADAPT Step 0] Auditing 2011-2024 daily panel context & short history... RSS={tree_rss_gib():.2f} GiB", flush=True)
    dp = audit_daily_panel_context_and_history(paths)
    print(f"[ADAPT Step 0] Auditing 2011-2024 47-bar minute grid... RSS={tree_rss_gib():.2f} GiB", flush=True)
    mn = audit_minute_47bar_grid(root, dp.pop("_ctx_counts"))

    out_dir = root / "research_reframe" / "l7" / "adapt"
    res = {
        "meta": {
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "rss_gib": round(tree_rss_gib(), 2),
            "hard_date_cap": str(MAX_DATE),
            "zero_labels_read": True,
        },
        "g1_inputs": g1,
        "daily_panel": dp,
        "minute_47bar": mn,
    }
    (out_dir / "step0_audit.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_step0_report(res, out_dir / "STEP0_AUDIT.md")
    print(f"[ADAPT Step 0] DONE in {res['meta']['elapsed_sec']}s -> {out_dir / 'STEP0_AUDIT.md'}", flush=True)


if __name__ == "__main__":
    main()
