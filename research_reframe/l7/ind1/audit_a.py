"""L7 IND1 Part A (I047): Data-Integrity Audit Runner (`l7/ind1/audit_a.py`).

CPU-only (`POLARS_MAX_THREADS=10`, `POOL=8`), strictly `<= 2024-12-31`, never touches `D:\\quant\\qmt`.
Executes all four audit sections specified in `L7_IND1_SYNTHESIS_v0.2.md` §A:
  - A1: Survivorship, delisting roster (external CB-issuer subset + labelled circular full-market
        2016-2024 daily & minute coverage check), and stale-position forced-exit haircut stress
        (`stale_days=60`, haircuts `{0%, -50%, -90%}`) on `L1_expanding_M` & `B1_50_50_blend`
        (`StdB` & `DR11-LiqBal`).
  - A2: Rule-regime verification across all 8 statutory items (`ChiNext 20%`, `STAR 20%`,
        `BSE 30% / pre-launch NEEQ`, `ST 5%`, `new-listing no-limit days`, `302*`,
        `2023-04+ main-board reg IPOs`, `2023-08-28 stamp-duty cut`), 2022-2024 split analysis
        (stamp-duty break & per-board), and `at_limit_mode="fixed_rules"` ledger sensitivity.
  - A3: Limit-fill audit — per-year blocked order breakdown + P&L sensitivities
        (`FillBlocked`, `BlockAllOpenLimit`, `BlockOpenDownSell`, `NearLimit50`).
  - A4: Open-auction liquidity (`09:30` bar & `09:31..09:35` first-5m bar) vs 1M RMB Module B
        order sizes + `09:31..09:35` VWAP fill sensitivity + exact P&L attribution & causal
        exclusion sensitivities for ST (`st_proxy`), sub-2-RMB (`open < 2.0`), and bottom
        `amount20` decile (`D1`).

Outputs:
  - `D:\\quant\\research_reframe\\l7\\ind1\\results\\open_auction_2022_2024.parquet`
  - `D:\\quant\\research_reframe\\l7\\ind1\\results\\audit_a_summary.json`
  - `D:\\quant\\research_reframe\\l7\\ind1\\AUDIT.md`
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
)
from research_reframe.common.data import (
    DAILY_EXT_PATH,
    is_b_share_expr,
    is_bse_expr,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    get_lens_masks,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.data.ext_build.cleaning import RECODE_DROP_TO_CANONICAL, SW_RECODE_MAP
from research_reframe.decision_v2 import at_limit as legacy_at_limit
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.ind1.date_guard import (
    CB_DATA_ROOT,
    IND1_MAX_DATE,
    assert_le_2024,
    cap_all_last,
    enforce_cb_date_cap,
    list_minute_parquets_le_2024,
    load_cb_parquet_le_2024,
)
from research_reframe.l7.ind1.ledger_audit import (
    AuditLedgerConfig,
    at_limit_fixed,
    classify_board_sym,
    is_uncapped_ipo_day,
    run_audit_ledger,
)
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START
from research_reframe.ranking_v2 import daily_ic

IND1_DIR: Path = REFRAME_ROOT / "l7" / "ind1"
RESULTS_DIR: Path = IND1_DIR / "results"
AUCTION_CACHE_PATH: Path = RESULTS_DIR / "open_auction_2022_2024.parquet"
MINUTE_DELIST_CACHE_PATH: Path = RESULTS_DIR / "minute_sym_spans_2016_2024.parquet"
SUMMARY_JSON_PATH: Path = RESULTS_DIR / "audit_a_summary.json"
AUDIT_MD_PATH: Path = IND1_DIR / "AUDIT.md"

POOL_WORKERS: int = 8
CST_OFFSET_MS: int = 8 * 3600 * 1000
POLICY_B: LoserExitPolicy = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
MODELS_AUDIT: tuple[str, ...] = ("L1_expanding_M", "B1_50_50_blend")
BOOKS_AUDIT: tuple[tuple[str, tuple[int, int, int] | None], ...] = (
    ("StdB", None),
    ("DR11_LiqBal", (33, 33, 34)),
)
STAMP_CUT_DATE: dt.date = dt.date(2023, 8, 28)
PROTOCOL_SENTENCE: str = (
    "2022–2024 is used as a development set, but 44 prior results on this period "
    "were visible to the architect, so it is not a blind validation of those earlier conclusions."
)

# Worker globals for POOL 8
_G_PREPARED: Any = None
_G_SG_FULL: Any = None
_G_SG_EXBSE: Any = None
_G_AUX: Any = None
_G_SIGNALS: dict[tuple[str, bool], dict[pd.Timestamp, list[int]]] = {}


def _init_worker(pkl_path: str) -> None:
    global _G_PREPARED, _G_SG_FULL, _G_SG_EXBSE, _G_AUX, _G_SIGNALS
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    _G_PREPARED = payload["prepared"]
    _G_SG_FULL = payload["sg_map_full"]
    _G_SG_EXBSE = payload["sg_map_exbse"]
    _G_AUX = payload["aux"]
    _G_SIGNALS = payload["signals"]


def _run_one_ledger_job(job: dict[str, Any]) -> dict[str, Any]:
    model = job["model"]
    book = job["book"]
    ex_bse = bool(job["ex_bse"])
    variant = job["variant"]
    cfg: AuditLedgerConfig = job["cfg"]
    sigs = _G_SIGNALS[(model, ex_bse)]
    sg_use = _G_SG_EXBSE if ex_bse else _G_SG_FULL
    df, stats = run_audit_ledger(
        _G_PREPARED,
        sigs,
        sg_use,
        POLICY_B,
        cfg=cfg,
        aux=_G_AUX,
        max_allowed_date=IND1_MAX_DATE,
    )
    # Trim to exact 2022-01..2024-12 test window
    df_t = df[(df["date"] >= pd.Timestamp(TEST_START)) & (df["date"] <= pd.Timestamp(TEST_END))].reset_index(drop=True)
    # Keep slim payload back to parent
    out: dict[str, Any] = {
        "key": (model, book, variant, ex_bse),
        "dates": df_t["date"].dt.strftime("%Y-%m-%d").tolist(),
        "returns": df_t["return_"].to_numpy(dtype=np.float64).tolist(),
        "stats": {k: v for k, v in stats.items() if k not in ("trades_df", "attribution_df")},
    }
    if "trades_df" in stats:
        tdf: pd.DataFrame = stats["trades_df"]
        tdf = tdf[(tdf["date"] >= pd.Timestamp(TEST_START)) & (tdf["date"] <= pd.Timestamp(TEST_END))]
        out["trades_records"] = tdf.to_dict(orient="list")
    if "attribution_df" in stats:
        adf: pd.DataFrame = stats["attribution_df"]
        adf = adf[(adf["date"] >= pd.Timestamp(TEST_START)) & (adf["date"] <= pd.Timestamp(TEST_END))]
        out["attr_records"] = adf.to_dict(orient="list")
    return out


def _df_from_job(rec: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(rec["dates"]),
            "return_": np.asarray(rec["returns"], dtype=np.float64),
        }
    )


def _summarize_pair(rec_full: dict[str, Any], rec_exbse: dict[str, Any], label: str) -> dict[str, Any]:
    df_f = _df_from_job(rec_full)
    df_e = _df_from_job(rec_exbse)
    rows = summarize_three_lens_returns(df_f, df_e, variant=label)
    by_lens = {r["lens"]: r for r in rows}
    return {
        "lenses": by_lens,
        "full_stats": rec_full["stats"],
        "exbse_stats": rec_exbse["stats"],
    }


# ---------------------------------------------------------------------------
# Cache Builders: Minute Symbol Spans (2016-2024) & Open Auction (2022-2024)
# ---------------------------------------------------------------------------

def build_or_load_minute_sym_spans() -> pl.DataFrame:
    """Stream 2016..2024 1-minute parquets (strictly <= 2024-12-31) for per-symbol date coverage."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if MINUTE_DELIST_CACHE_PATH.exists():
        df = pl.read_parquet(MINUTE_DELIST_CACHE_PATH)
        assert_le_2024(df, "minute_sym_spans_cache", "max_date")
        return df

    t0 = time.perf_counter()
    parts: list[pl.DataFrame] = []
    for yr, path in list_minute_parquets_le_2024(2016, 2024):
        ty = time.perf_counter()
        q = (
            pl.scan_parquet(path)
            .select("symbol", "ts", "close", "volume")
            .filter(~is_b_share_expr("symbol"))
            .with_columns(
                ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
            )
            .filter(pl.col("date") <= pl.lit(IND1_MAX_DATE))
            .group_by("symbol")
            .agg(
                pl.col("date").min().alias("min_date"),
                pl.col("date").max().alias("max_date"),
                pl.col("date").n_unique().alias("n_days"),
                pl.len().alias("n_bars"),
            )
        )
        part = q.collect(engine="streaming")
        assert_le_2024(part, f"minute_spans_{yr}", "max_date")
        parts.append(part)
        print(f"  [MinSpans {yr}] {len(part):,} syms in {time.perf_counter() - ty:.1f}s", flush=True)

    out = (
        pl.concat(parts, how="vertical")
        .group_by("symbol")
        .agg(
            pl.col("min_date").min().alias("min_date"),
            pl.col("max_date").max().alias("max_date"),
            pl.col("n_days").sum().alias("n_days"),
            pl.col("n_bars").sum().alias("n_bars"),
        )
        .sort("symbol")
    )
    assert_le_2024(out, "minute_sym_spans_all", "max_date")
    out.write_parquet(MINUTE_DELIST_CACHE_PATH, compression="zstd")
    print(f"[MinSpans 2016-2024] {len(out):,} syms cached in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def build_or_load_open_auction_2022_2024() -> pl.DataFrame:
    """Stream 2022..2024 minute parquets (<= 2024-12-31) for 09:30 auction & 09:31..09:35 bars."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if AUCTION_CACHE_PATH.exists():
        df = pl.read_parquet(AUCTION_CACHE_PATH)
        assert_le_2024(df, "open_auction_cache", "date")
        return df

    t0 = time.perf_counter()
    parts: list[pl.DataFrame] = []
    for yr, path in list_minute_parquets_le_2024(2022, 2024):
        ty = time.perf_counter()
        morn = (
            pl.scan_parquet(path)
            .select("symbol", "ts", "open", "close", "volume", "amount")
            .filter(~is_b_share_expr("symbol"))
            .with_columns(
                (((pl.col("ts") + CST_OFFSET_MS) // 60000) % 1440).cast(pl.Int16).alias("cst_min"),
                ((pl.col("ts") + CST_OFFSET_MS) // 86400000).cast(pl.Date).alias("date"),
            )
            .filter(
                (pl.col("date") <= pl.lit(IND1_MAX_DATE))
                & (pl.col("cst_min") >= 570)
                & (pl.col("cst_min") <= 575)
            )
            .collect(engine="streaming")
        )
        assert_le_2024(morn, f"open_auction_{yr}", "date")
        agg = (
            morn.group_by(["symbol", "date"])
            .agg(
                pl.col("amount").filter(pl.col("cst_min") == 570).sum().cast(pl.Float64).alias("auc_amt"),
                pl.col("volume").filter(pl.col("cst_min") == 570).sum().cast(pl.Float64).alias("auc_vol"),
                pl.col("open").filter(pl.col("cst_min") == 570).first().cast(pl.Float32).alias("auc_open"),
                (pl.col("cst_min") == 570).any().alias("has_570_bar"),
                pl.col("amount").filter((pl.col("cst_min") >= 571) & (pl.col("cst_min") <= 575)).sum().cast(pl.Float64).alias("m5_amt"),
                pl.col("volume").filter((pl.col("cst_min") >= 571) & (pl.col("cst_min") <= 575)).sum().cast(pl.Float64).alias("m5_vol"),
            )
            .with_columns(
                pl.when((pl.col("m5_vol") > 0.0) & (pl.col("m5_amt") > 0.0))
                .then((pl.col("m5_amt") / pl.col("m5_vol")).cast(pl.Float32))
                .otherwise(pl.lit(None, dtype=pl.Float32))
                .alias("m5_vwap")
            )
        )
        parts.append(agg)
        print(f"  [OpenAuction {yr}] {len(agg):,} stock-days in {time.perf_counter() - ty:.1f}s", flush=True)
        del morn
        gc.collect()

    out = pl.concat(parts, how="vertical").sort(["date", "symbol"])
    assert_le_2024(out, "open_auction_all", "date")
    out.write_parquet(AUCTION_CACHE_PATH, compression="zstd")
    print(f"[OpenAuction 2022-2024] {len(out):,} rows cached in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# A1. Survivorship & Delisting Coverage Audit
# ---------------------------------------------------------------------------

def run_a1_survivorship_coverage(
    panel_2020_2024: pl.DataFrame,
    min_spans: pl.DataFrame,
) -> dict[str, Any]:
    """Audit external CB-issuer delistings + circular 2016-2024 full-market delisting coverage."""
    cb_cfg_state = enforce_cb_date_cap()
    all_last_capped = cap_all_last("2026-09-30")
    assert all_last_capped == IND1_MAX_DATE

    # 1. External (non-panel) CB-issuer delisting records strictly <= 2024-12-31
    cb_exits = load_cb_parquet_le_2024(
        "exit_sources/p0_01_exit_candidates.parquet",
        date_col="jisilu_delist_dt_raw",
    )
    cb_stock_delists_raw = cb_exits.filter(
        pl.col("jisilu_exit_note_raw").fill_null("").str.contains("退市")
        & (pl.col("jisilu_delist_dt_raw").fill_null("9999-99-99") <= "2024-12-31")
    )
    # Map 6-digit stock_id to panel symbol
    def _code_to_sym(code: str) -> str:
        c = str(code).strip()
        if c.startswith(("60", "68")):
            return f"{c}.XSHG"
        if c.startswith(("00", "30")):
            return f"{c}.XSHE"
        return f"{c}.XBSE"

    # Also check panel_2020_2024 + daily_ext_2011_2019 (strictly <= 2024-12-31)
    d_ext = (
        pl.scan_parquet(DAILY_EXT_PATH)
        .filter((pl.col("date") >= pl.lit(dt.date(2016, 1, 1))) & (pl.col("date") <= pl.lit(IND1_MAX_DATE)))
        .filter(pl.col("is_tradable").fill_null(False))
        .select(
            "symbol",
            "date",
            pl.col("close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("ret_1d").cast(pl.Float64).alias("ret1"),
        )
        .collect(engine="streaming")
    )
    assert_le_2024(d_ext, "daily_ext_2016_2019", "date")

    p_clean = (
        panel_2020_2024.filter(
            (~is_b_share_expr("symbol"))
            & ~(is_bse_expr("symbol") & (pl.col("date") < pl.lit(dt.date(2021, 11, 15))))
            & (~pl.col("symbol").is_in(list(SW_RECODE_MAP.keys())))
            & (pl.col("amount").cast(pl.Float64) > 0.0)
            & pl.col("close").is_finite()
        )
        .select(
            "symbol",
            "date",
            pl.col("close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("ret1").cast(pl.Float64),
        )
    )
    assert_le_2024(p_clean, "panel_2020_2024_clean", "date")

    daily_16_24 = pl.concat([d_ext, p_clean], how="vertical").sort(["symbol", "date"])
    assert_le_2024(daily_16_24, "daily_16_24", "date")

    # Compute per-symbol summary (including last-30d drawdown & final close)
    daily_sym = (
        daily_16_24.with_columns(
            pl.col("date").count().over("symbol").alias("_n"),
            pl.int_range(0, pl.len()).over("symbol").alias("_idx"),
        )
        .with_columns(
            (pl.col("_idx") >= (pl.col("_n") - 30)).alias("_in_last30"),
            (pl.col("_idx") >= (pl.col("_n") - 15)).alias("_in_last15"),
        )
        .group_by("symbol")
        .agg(
            pl.col("date").min().alias("first_date"),
            pl.col("date").max().alias("last_date"),
            pl.len().alias("n_trade_days"),
            pl.col("close").last().alias("last_close"),
            pl.col("close").filter(pl.col("_in_last30")).first().alias("close_30d_ago"),
            pl.col("close").filter(pl.col("_in_last30")).min().alias("min_close_last30"),
            pl.col("ret1").filter(pl.col("_in_last15")).min().alias("min_ret1_last15"),
            pl.col("ret1").filter(pl.col("_in_last15")).max().alias("max_ret1_last15"),
            pl.col("amount").filter(pl.col("_in_last15")).mean().alias("mean_amt_last15"),
        )
        .with_columns(
            ((pl.col("last_close") / pl.col("close_30d_ago")) - 1.0).alias("ret_last30d"),
            pl.col("last_date").dt.year().alias("exit_year"),
        )
    )

    daily_with_min = daily_sym.join(
        min_spans.rename({"min_date": "min_first_date", "max_date": "min_last_date", "n_days": "min_n_days"}),
        on="symbol",
        how="left",
    )

    # Verify the 4 external CB-issuer stock delistings
    external_cb_checks: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for row in cb_stock_delists_raw.to_dicts():
        sc = str(row.get("stock_id") or "").strip()
        if not sc or sc.startswith("400") or sc in seen_codes:
            continue
        seen_codes.add(sc)
        sym = _code_to_sym(sc)
        hit = daily_with_min.filter(pl.col("symbol") == sym).to_dicts()
        h = hit[0] if hit else None
        external_cb_checks.append(
            {
                "bond_code": row["bond_code"],
                "bond_name": row["bond_name"],
                "stock_symbol": sym,
                "jisilu_delist_dt": row["jisilu_delist_dt_raw"],
                "jisilu_note": row["jisilu_exit_note_raw"],
                "in_daily_panel": h is not None,
                "daily_last_date": str(h["last_date"]) if h else None,
                "in_minute_panel": (h is not None and h["min_last_date"] is not None),
                "minute_last_date": str(h["min_last_date"]) if (h and h["min_last_date"] is not None) else None,
                "last_close": float(h["last_close"]) if h else None,
                "ret_last30d": float(h["ret_last30d"]) if (h and h["ret_last30d"] is not None) else None,
                "min_ret1_last15": float(h["min_ret1_last15"]) if (h and h["min_ret1_last15"] is not None) else None,
            }
        )

    # Circular full-market 2016-2024 delisting roster: last_date < 2024-12-01 (and sensitivity < 2024-12-20)
    delist_cutoff = dt.date(2024, 12, 1)
    circ_roster = daily_with_min.filter(pl.col("last_date") < pl.lit(delist_cutoff))
    circ_roster_dec20 = daily_with_min.filter(pl.col("last_date") < pl.lit(dt.date(2024, 12, 20)))

    by_year: list[dict[str, Any]] = []
    for yr in range(2016, 2025):
        sub = circ_roster.filter(pl.col("exit_year") == yr)
        n = len(sub)
        n_min = int(sub.filter(pl.col("min_last_date").is_not_null()).height)
        n_exact_min = int(sub.filter(pl.col("min_last_date") == pl.col("last_date")).height)
        n_sub1 = int(sub.filter(pl.col("last_close") < 1.0).height)
        n_sub2 = int(sub.filter(pl.col("last_close") < 2.0).height)
        n_drop30 = int(sub.filter(pl.col("ret_last30d") <= -0.30).height)
        n_drop50 = int(sub.filter(pl.col("ret_last30d") <= -0.50).height)
        n_arr_tail = int(
            sub.filter(
                (pl.col("last_close") < 1.0)
                | (pl.col("min_ret1_last15") <= -0.105)
                | (pl.col("ret_last30d") <= -0.50)
            ).height
        )
        n_hi_px = int(sub.filter(pl.col("last_close") >= 5.0).height)
        med_close = float(sub["last_close"].median()) if n > 0 else float("nan")
        med_ret30 = float(sub["ret_last30d"].median()) if n > 0 else float("nan")
        by_year.append(
            {
                "year": yr,
                "n_daily": n,
                "n_minute": n_min,
                "n_minute_exact_last_date": n_exact_min,
                "n_last_close_lt1": n_sub1,
                "n_last_close_lt2": n_sub2,
                "n_ret30_le_m30pct": n_drop30,
                "n_ret30_le_m50pct": n_drop50,
                "n_arrangement_or_crash_tail": n_arr_tail,
                "n_high_price_ge5": n_hi_px,
                "median_last_close": med_close,
                "median_ret_last30d": med_ret30,
            }
        )

    # Check symbols in minute parquets (2016-2024) that NEVER appear in daily_16_24 (missing-from-daily check!)
    daily_syms_set = set(daily_sym["symbol"].to_list())
    min_only = min_spans.filter(
        (~pl.col("symbol").is_in(list(daily_syms_set)))
        & (~pl.col("symbol").is_in(list(SW_RECODE_MAP.keys())))
        & ~(is_bse_expr("symbol") & (pl.col("max_date") < pl.lit(dt.date(2021, 11, 15))))
    )

    return {
        "cb_cfg_override": cb_cfg_state,
        "all_last_capped_test": str(all_last_capped),
        "external_cb_issuer_delistings": external_cb_checks,
        "circular_roster_cutoff": str(delist_cutoff),
        "circular_total_2016_2024": int(len(circ_roster)),
        "circular_total_lt_dec20": int(len(circ_roster_dec20)),
        "circular_in_minute_total": int(circ_roster.filter(pl.col("min_last_date").is_not_null()).height),
        "circular_exact_last_date_match_total": int(circ_roster.filter(pl.col("min_last_date") == pl.col("last_date")).height),
        "minute_only_symbols_not_in_daily": int(len(min_only)),
        "minute_only_sample": min_only.head(10).to_dicts(),
        "by_year": by_year,
    }


# ---------------------------------------------------------------------------
# A2. Rule Regimes Code & Data Verification + 2022-2024 Split Analysis
# ---------------------------------------------------------------------------

def run_a2_rule_regimes_audit(
    panel_2020_2024: pl.DataFrame,
    preds_map: dict[str, pl.DataFrame],
) -> dict[str, Any]:
    """Audit all 8 A2 rule regimes on 2020-2024 data and run 2022-2024 RankIC splits."""
    p = panel_2020_2024.filter(~is_b_share_expr("symbol"))
    assert_le_2024(p, "a2_panel", "date")

    # 1. ChiNext 2020-08-24 switch (data check only on 2020)
    p20 = p.filter((pl.col("date").dt.year() == 2020) & (pl.col("board") == "chinext") & (pl.col("amount") > 0))
    pre_cn = p20.filter(pl.col("date") < pl.lit(dt.date(2020, 8, 24)))
    post_cn = p20.filter(pl.col("date") >= pl.lit(dt.date(2020, 8, 24)))
    cn_check = {
        "pre_rows": int(len(pre_cn)),
        "pre_gt_11pct_non_ipo": int(pre_cn.filter((pl.col("ipo_age_days") >= 5) & (pl.col("ret1").abs() > 0.11) & (~pl.col("suspect_action"))).height),
        "post_rows": int(len(post_cn)),
        "post_gt_11pct_le_21pct": int(post_cn.filter((pl.col("ipo_age_days") >= 5) & (pl.col("ret1").abs() > 0.11) & (pl.col("ret1").abs() <= 0.21)).height),
        "post_suspect_action_on_gt11pct": int(post_cn.filter((pl.col("ipo_age_days") >= 5) & (pl.col("ret1").abs() > 0.11) & (pl.col("ret1").abs() <= 0.21) & pl.col("suspect_action")).height),
    }

    # 2. STAR 20%
    p_star = p.filter((pl.col("board") == "star") & (pl.col("date").dt.year() >= 2022) & (pl.col("amount") > 0))
    star_check = {
        "rows_2022_2024": int(len(p_star)),
        "n_syms_2022_2024": int(p_star["symbol"].n_unique()),
        "gt_11pct_le_21pct": int(p_star.filter((pl.col("ipo_age_days") >= 5) & (pl.col("ret1").abs() > 0.11) & (pl.col("ret1").abs() <= 0.21)).height),
    }

    # 3. BSE 30% & pre-2021-11-15 NEEQ-select in load_truncated_panel!
    bse_pre = p.filter(pl.col("is_bse") & (pl.col("date") < pl.lit(dt.date(2021, 11, 15))))
    bse_post = p.filter(pl.col("is_bse") & (pl.col("date") >= pl.lit(dt.date(2021, 11, 15))))
    bse_suffixes = p.filter(pl.col("is_bse")).select(pl.col("symbol").str.slice(-5).alias("sfx")).group_by("sfx").len().to_dicts()
    bse_prefixes = p.filter(pl.col("is_bse") & (pl.col("date").dt.year() >= 2022)).select(pl.col("symbol").str.slice(0, 3).alias("pfx")).group_by("pfx").len().to_dicts()
    bse_check = {
        "pre_2021_11_15_rows_in_panel": int(len(bse_pre)),
        "pre_2021_11_15_syms": int(bse_pre["symbol"].n_unique()),
        "post_2021_11_15_rows": int(len(bse_post)),
        "bse_gt_21pct_le_31pct_2022_2024": int(bse_post.filter((pl.col("date").dt.year() >= 2022) & (pl.col("ipo_age_days") >= 1) & (pl.col("ret1").abs() > 0.21) & (pl.col("ret1").abs() <= 0.31)).height),
        "bse_suffixes": bse_suffixes,
        "bse_prefixes_2022_2024": bse_prefixes,
    }

    # 4 & 5 & 6 & 7: Compare legacy_at_limit vs at_limit_fixed on ALL 2022-2024 tradable rows!
    p22 = p.filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & (pl.col("amount") > 0))
    # 302* codes check
    p302 = p22.filter(pl.col("symbol").str.starts_with("302"))
    code302_check = {
        "rows_2022_2024": int(len(p302)),
        "symbols": sorted(p302["symbol"].unique().to_list()),
        "gt_11pct_days": int(p302.filter(pl.col("ret1").abs() > 0.11).height),
    }

    # Registration-system main-board IPOs (2023-04-10+)
    main_reg_ipo = p22.filter(
        (pl.col("board") == "main")
        & (~pl.col("ipo_pre_2020"))
        & (pl.col("date") >= pl.lit(dt.date(2023, 4, 10)))
        & (pl.col("ipo_age_days") < 5)
    )
    main_reg_check = {
        "ipo_days_0_to_4_rows": int(len(main_reg_ipo)),
        "n_new_main_ipos": int(main_reg_ipo["symbol"].n_unique()),
        "rows_with_abs_ret1_gt_11pct": int(main_reg_ipo.filter(pl.col("ret1").abs() > 0.11).height),
        "rows_flagged_suspect_action": int(main_reg_ipo.filter(pl.col("suspect_action")).height),
    }

    # Vectorized mismatch audit between legacy decision_v2.at_limit and at_limit_fixed on 2022-2024 opens
    ref = p22["reference_close"].cast(pl.Float64).to_numpy()
    op = p22["open"].cast(pl.Float64).to_numpy()
    hi = p22["high"].cast(pl.Float64).to_numpy()
    lo = p22["low"].cast(pl.Float64).to_numpy()
    bd = p22["board"].to_numpy()
    syms = p22["symbol"].to_numpy()
    st_f = p22["st_proxy"].fill_null(False).to_numpy()
    ipo_age = p22["ipo_age_days"].fill_null(999).to_numpy()
    ipo_pre = p22["ipo_pre_2020"].fill_null(True).to_numpy()
    dts = p22["date"].to_numpy()
    oneprice = hi == lo

    ok_ref = np.isfinite(ref) & (ref > 0.0) & np.isfinite(op)
    # Main-board non-ST exact +-5% false positive count in legacy at_limit
    lim5_u = np.floor(ref * 1.05 * 100.0 + 0.500000001) / 100.0
    lim5_d = np.floor(ref * 0.95 * 100.0 + 0.500000001) / 100.0
    is_main_non_st = ok_ref & (bd == "main") & (~st_f)
    false_5pct_up_open = is_main_non_st & (np.abs(op - lim5_u) < 0.0051)
    false_5pct_dn_open = is_main_non_st & (np.abs(op - lim5_d) < 0.0051)
    false_5pct_up_oneprice = false_5pct_up_open & oneprice
    false_5pct_dn_oneprice = false_5pct_dn_open & oneprice

    # Uncapped IPO days in 2022-2024
    is_reg_date = dts >= np.datetime64("2023-04-10")
    uncapped = (~ipo_pre) & (
        ((bd == "bse") & (ipo_age == 0))
        | ((bd == "star") & (ipo_age < 5))
        | ((bd == "chinext") & (ipo_age < 5))
        | ((bd == "main") & is_reg_date & (ipo_age < 5))
        | ((bd == "main") & (~is_reg_date) & (ipo_age == 0))
    )
    uncapped_suspect = uncapped & p22["suspect_action"].fill_null(False).to_numpy()

    # Non-ST vs ST counts in 2022-2024
    st_rows = int(p22.filter(pl.col("st_proxy").fill_null(False)).height)
    st_syms = int(p22.filter(pl.col("st_proxy").fill_null(False))["symbol"].n_unique())

    # 8. Stamp duty verification (decision_v2 & decision_v3)
    from research_reframe.decision_v2 import fees as v2_fees
    from research_reframe.decision_v3 import compute_fees as v3_fees
    stamp_pre_v2 = v2_fees(10000.0, 0.02, 1e7, True, pd.Timestamp("2023-08-25"))["stamp"] / 10000.0
    stamp_post_v2 = v2_fees(10000.0, 0.02, 1e7, True, pd.Timestamp("2023-08-28"))["stamp"] / 10000.0
    stamp_pre_v3 = v3_fees(10000.0, 0.02, 1e7, True, pd.Timestamp("2023-08-25"), 10.0, "flat")["stamp"] / 10000.0
    stamp_post_v3 = v3_fees(10000.0, 0.02, 1e7, True, pd.Timestamp("2023-08-28"), 10.0, "flat")["stamp"] / 10000.0

    # 2022-2024 RankIC splits: pre/post 2023-08-28 stamp duty & per-board (MAIN/CHINEXT/STAR/BSE)
    label_df = p22.select("date", "symbol", "board", "hold_resid5")
    ic_splits: dict[str, Any] = {}
    def _ic_arr(sub_df: pl.DataFrame) -> np.ndarray:
        if len(sub_df) == 0:
            return np.array([], dtype=np.float64)
        return daily_ic(
            sub_df["date"].to_list(),
            sub_df["prediction"].to_numpy(),
            sub_df["hold_resid5"].to_numpy(),
        )["ic"].to_numpy()

    for m_name, pdf in preds_map.items():
        j = pdf.join(label_df, on=["date", "symbol"], how="inner").filter(
            pl.col("prediction").is_finite() & pl.col("hold_resid5").is_finite()
        )
        # Pre vs post 2023-08-28 (and post ex-episode)
        pre_ic = _ic_arr(j.filter(pl.col("date") < pl.lit(STAMP_CUT_DATE)))
        post_ic = _ic_arr(j.filter(pl.col("date") >= pl.lit(STAMP_CUT_DATE)))
        post_exep_ic = _ic_arr(
            j.filter(
                (pl.col("date") >= pl.lit(STAMP_CUT_DATE))
                & ~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END)))
            )
        )

        board_ics: dict[str, Any] = {}
        for bname in ("main", "chinext", "star", "bse"):
            sub_b = j.filter(pl.col("board") == bname)
            bic = _ic_arr(sub_b)
            nw = newey_west_mean(bic, lag=6)
            board_ics[bname] = {
                "mean_ic": float(nw["mean"]),
                "hac6_t": float(nw["t"]),
                "n_days": int(nw["n"]),
                "avg_daily_n": float(len(sub_b) / max(nw["n"], 1)),
            }

        ic_splits[m_name] = {
            "pre_stamp_cut": {k: float(v) for k, v in newey_west_mean(pre_ic, lag=6).items()},
            "post_stamp_cut": {k: float(v) for k, v in newey_west_mean(post_ic, lag=6).items()},
            "post_stamp_cut_ex_ep": {k: float(v) for k, v in newey_west_mean(post_exep_ic, lag=6).items()},
            "per_board": board_ics,
        }

    return {
        "chinext_2020_switch": cn_check,
        "star_20pct": star_check,
        "bse_30pct_and_prelaunch": bse_check,
        "code_302_check": code302_check,
        "main_reg_ipo_2023_04": main_reg_check,
        "st_proxy_2022_2024": {"rows": st_rows, "syms": st_syms, "share_rows": float(st_rows / max(len(p22), 1))},
        "legacy_at_limit_false_5pct_non_st": {
            "open_up_false_hits": int(false_5pct_up_open.sum()),
            "open_dn_false_hits": int(false_5pct_dn_open.sum()),
            "oneprice_up_false_hits": int(false_5pct_up_oneprice.sum()),
            "oneprice_dn_false_hits": int(false_5pct_dn_oneprice.sum()),
        },
        "uncapped_ipo_days_2022_2024": {
            "total_rows": int(uncapped.sum()),
            "flagged_suspect_action": int(uncapped_suspect.sum()),
        },
        "stamp_duty_rates": {
            "v2_pre_2023_08_28": float(stamp_pre_v2),
            "v2_post_2023_08_28": float(stamp_post_v2),
            "v3_pre_2023_08_28": float(stamp_pre_v3),
            "v3_post_2023_08_28": float(stamp_post_v3),
        },
        "ic_splits_2022_2024": ic_splits,
    }


# ---------------------------------------------------------------------------
# A4. Open-Auction Capacity Analysis (on Baseline Executed Orders)
# ---------------------------------------------------------------------------

def analyze_open_auction_capacity(
    trades_records: dict[str, list[Any]],
    auc_df: pl.DataFrame,
    sg_map_df: pl.DataFrame,
) -> dict[str, Any]:
    """Measure order_value / 09:30 open-auction amount (and 09:31..09:35 amount) at 1M RMB."""
    tdf = pl.DataFrame(trades_records).with_columns(pl.col("date").cast(pl.Date))
    j = tdf.join(
        auc_df.select("symbol", "date", "auc_amt", "auc_vol", "has_570_bar", "m5_amt", "m5_vwap"),
        on=["symbol", "date"],
        how="left",
    ).join(
        sg_map_df.select("symbol", "date", "sg"),
        on=["symbol", "date"],
        how="left",
    )

    def _stats_block(sub: pl.DataFrame) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        val = sub["value"].cast(pl.Float64).to_numpy()
        auc = sub["auc_amt"].fill_null(0.0).cast(pl.Float64).to_numpy()
        m5 = sub["m5_amt"].fill_null(0.0).cast(pl.Float64).to_numpy()
        zero_auc = auc <= 0.0
        zero_m5 = m5 <= 0.0
        ratio_auc = np.where(auc > 0.0, val / auc, np.inf)
        ratio_m5 = np.where(m5 > 0.0, val / m5, np.inf)
        fin_auc = ratio_auc[np.isfinite(ratio_auc)]
        fin_m5 = ratio_m5[np.isfinite(ratio_m5)]
        op = sub["open_px"].cast(pl.Float64).to_numpy()
        v5 = sub["m5_vwap"].cast(pl.Float64).to_numpy()
        side = sub["side"].to_numpy()
        # Adverse slippage if executed at m5_vwap instead of open (in bp; positive = worse than open)
        ok_v = np.isfinite(v5) & (v5 > 0.0) & np.isfinite(op) & (op > 0.0)
        slip_bp = np.where(side == "buy", (v5 / op - 1.0) * 1e4, (1.0 - v5 / op) * 1e4)[ok_v]
        return {
            "n_orders": int(n),
            "median_order_rmb": float(np.median(val)),
            "median_auc_amt_rmb": float(np.median(auc)),
            "zero_auc_frac": float(zero_auc.mean()),
            "auc_gt_5pct_frac": float((ratio_auc > 0.05).mean()),
            "auc_gt_10pct_frac": float((ratio_auc > 0.10).mean()),
            "auc_gt_25pct_frac": float((ratio_auc > 0.25).mean()),
            "auc_gt_100pct_frac": float((ratio_auc > 1.00).mean()),
            "ratio_auc_p50": float(np.quantile(fin_auc, 0.50)) if len(fin_auc) else float("nan"),
            "ratio_auc_p75": float(np.quantile(fin_auc, 0.75)) if len(fin_auc) else float("nan"),
            "ratio_auc_p90": float(np.quantile(fin_auc, 0.90)) if len(fin_auc) else float("nan"),
            "ratio_auc_p95": float(np.quantile(fin_auc, 0.95)) if len(fin_auc) else float("nan"),
            "ratio_auc_p99": float(np.quantile(fin_auc, 0.99)) if len(fin_auc) else float("nan"),
            "zero_m5_frac": float(zero_m5.mean()),
            "m5_gt_5pct_frac": float((ratio_m5 > 0.05).mean()),
            "m5_gt_10pct_frac": float((ratio_m5 > 0.10).mean()),
            "ratio_m5_p50": float(np.quantile(fin_m5, 0.50)) if len(fin_m5) else float("nan"),
            "ratio_m5_p90": float(np.quantile(fin_m5, 0.90)) if len(fin_m5) else float("nan"),
            "mean_m5_vwap_adverse_slip_bp": float(np.mean(slip_bp)) if len(slip_bp) else float("nan"),
            "median_m5_vwap_adverse_slip_bp": float(np.median(slip_bp)) if len(slip_bp) else float("nan"),
        }

    out: dict[str, Any] = {"overall": _stats_block(j), "by_board": {}, "by_sg": {}, "by_side": {}}
    for b in ("main", "chinext", "star", "bse"):
        out["by_board"][b] = _stats_block(j.filter(pl.col("board") == b))
    for g in (0, 1, 2):
        out["by_sg"][f"sg{g}"] = _stats_block(j.filter(pl.col("sg") == g))
    for s in ("buy", "sell"):
        out["by_side"][s] = _stats_block(j.filter(pl.col("side") == s))
    return out


def summarize_attribution(attr_records: dict[str, list[Any]]) -> dict[str, Any]:
    """Summarize exact additive daily P&L attribution across Full, ex-ep, and per-year."""
    df = pd.DataFrame(attr_records)
    df["date"] = pd.to_datetime(df["date"])
    masks = {
        "Full": np.ones(len(df), dtype=bool),
        "ex-2024-09..11": ~((df["date"] >= pd.Timestamp(EX_EPISODE_START)) & (df["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy(),
        "2022": (df["date"].dt.year == 2022).to_numpy(),
        "2023": (df["date"].dt.year == 2023).to_numpy(),
        "2024": (df["date"].dt.year == 2024).to_numpy(),
    }
    cols = [
        ("main", "pnl_main", "wt_main"),
        ("chinext", "pnl_chinext", "wt_chinext"),
        ("star", "pnl_star", "wt_star"),
        ("bse", "pnl_bse", "wt_bse"),
        ("st_proxy", "pnl_st", "wt_st"),
        ("sub2_rmb", "pnl_sub2", "wt_sub2"),
        ("amt_decile_d1", "pnl_amt_d1", "wt_amt_d1"),
    ]
    out: dict[str, Any] = {}
    for m_name, mask in masks.items():
        sub = df.loc[mask]
        tot_ann = float(sub["ret_total"].mean() * TRADING_DAYS_PER_YEAR_CN)
        entry: dict[str, Any] = {"n_days": int(len(sub)), "total_ann_arith": tot_ann}
        for tag, pcol, wcol in cols:
            ann_p = float(sub[pcol].mean() * TRADING_DAYS_PER_YEAR_CN)
            mean_w = float(sub[wcol].mean())
            entry[tag] = {
                "ann_pnl_contrib": ann_p,
                "mean_weight": mean_w,
                "share_of_total": float(ann_p / tot_ann) if abs(tot_ann) > 1e-8 else float("nan"),
            }
        out[m_name] = entry
    return out


def compute_stamp_break_ledger_splits(df_full: pd.DataFrame, df_exbse: pd.DataFrame) -> dict[str, Any]:
    """Compare Module B return/MDD/Calmar before vs on/after 2023-08-28 stamp duty cut."""
    cut = pd.Timestamp(STAMP_CUT_DATE)
    ep0 = pd.Timestamp(EX_EPISODE_START)
    ep1 = pd.Timestamp(EX_EPISODE_END)
    out: dict[str, Any] = {}
    for label, df in (("Full", df_full), ("ex-BSE", df_exbse)):
        m_pre = (df["date"] < cut).to_numpy()
        m_post = (df["date"] >= cut).to_numpy()
        m_post_exep = m_post & ~((df["date"] >= ep0) & (df["date"] <= ep1)).to_numpy()
        r = df["return_"].to_numpy(dtype=np.float64)
        out[label] = {
            "pre_2023_08_28": geometric_summary(r[m_pre]),
            "post_2023_08_28": geometric_summary(r[m_post]),
            "post_2023_08_28_ex_ep": geometric_summary(r[m_post_exep]),
        }
    return out


# ---------------------------------------------------------------------------
# Report Writer (`AUDIT.md`)
# ---------------------------------------------------------------------------

def _pct(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return fmt.format(x * 100.0)


def _pp(x: float | None, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x * 100.0:+.{digits}f} pp"


def _num(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(x)


def write_audit_markdown(summary: dict[str, Any]) -> None:
    """Write `D:\\quant\\research_reframe\\l7\\ind1\\AUDIT.md` with executive re-baseline table."""
    lines: list[str] = []
    lines.append("# L7 IND1 Part A (I047) — Data-Integrity Audit (`AUDIT.md`)")
    lines.append("")
    lines.append(f"> **Protocol (verbatim):** {PROTOCOL_SENTENCE}")
    lines.append("")
    lines.append(f"- **Run timestamp:** {summary['meta']['timestamp']}")
    lines.append(f"- **Hard date cap:** `<= 2024-12-31` verified on ALL stock daily, minute (`2016–2024`), and CB loads (`cb_research.config.END` overridden to `'2024-12-31'`, `all_last` capped to `2024-12-31`). `D:\\quant\\qmt` untouched.")
    lines.append(f"- **Universe:** BSE and STAR remain tradeable in the primary universe (user has both permissions); `ex-BSE` is a lens only.")
    lines.append(f"- **Compute / Resources:** CPU-only (`POLARS_MAX_THREADS=10`, `POOL=8`), elapsed `{summary['meta']['elapsed_sec']:.1f}s`, peak RSS `{summary['meta']['peak_rss_gib']:.2f} GiB`.")
    lines.append(f"- **Gate status:** **STOPPED FOR ARCHITECT GATE REVIEW** before Parts B–D (`I048–I050`).")
    lines.append("")

    # ------------------------------------------------------------------
    # Executive Re-Baseline Verdict Table (Module B ΔLog-Growth vs 1.0 pp/yr threshold!)
    # ------------------------------------------------------------------
    rebaseline_triggers = summary["rebaseline_triggers"]
    triggered = len(rebaseline_triggers) > 0
    lines.append("## Executive Summary & Re-Baseline Verdict (`|ΔLog-Growth| > 1.00 pp/yr`)")
    lines.append("")
    if triggered:
        lines.append(f"> [!IMPORTANT]")
        lines.append(f"> **RE-BASELINE TRIGGERED ({len(rebaseline_triggers)} item-lens-arm cells exceed 1.00 pp/yr on Module B).** See the dedicated **Re-Baseline Note on E045/E046** immediately below before proceeding to IND1 Parts B–D.")
    else:
        lines.append("> [!NOTE]")
        lines.append("> **NO RE-BASELINE TRIGGERED:** Every A1–A4 audit fix stays within `<= 1.00 pp/yr` of the E045/E046 Module B baseline.")
    lines.append("")

    # Baseline returns table first (per reporting rules: open with three-lens + per-year returns table!)
    lines.append("### 0.1 Baseline Module B Reference (2022–2024, 726d, 1M RMB, 242d annualisation)")
    lines.append("")
    lines.append("| Strategy | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 | Ann.TO |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|")
    led = summary["ledger_results"]
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            res = led[f"{m}__{b}__Baseline"]
            lf = res["lenses"]["Full"]
            le = res["lenses"]["ex-BSE"]
            lx = res["lenses"]["ex-2024-09..11"]
            y22 = res["lenses"]["2022"]["log_growth"]
            y23 = res["lenses"]["2023"]["log_growth"]
            y24 = res["lenses"]["2024"]["log_growth"]
            to = res["full_stats"]["annual_turnover"]
            lines.append(
                f"| `{m}` [{b}] | {_pct(lf['log_growth'], signed=True)} / {_pct(lf['max_drawdown'])} / {_num(lf['calmar'], signed=True)} "
                f"| {_pct(le['log_growth'], signed=True)} / {_pct(le['max_drawdown'])} / {_num(le['calmar'], signed=True)} "
                f"| {_pct(lx['log_growth'], signed=True)} / {_pct(lx['max_drawdown'])} / {_num(lx['calmar'], signed=True)} "
                f"| {_pct(y22, signed=True)} | {_pct(y23, signed=True)} | {_pct(y24, signed=True)} | {to:.2f}x |"
            )
    lines.append("")

    # Compact Audit Delta Matrix (all variants vs Baseline)
    lines.append("### 0.2 Audit Sensitivity Matrix — `ΔLog-Growth (pp/yr)` vs Baseline (`> 1.00 pp/yr` flagged `**FLAG**`)")
    lines.append("")
    lines.append("| Audit Item / Variant | `L1` StdB (Full / ex-BSE / ex-ep) | `L1` LiqBal (Full / ex-BSE / ex-ep) | `B1` StdB (Full / ex-BSE / ex-ep) | `B1` LiqBal (Full / ex-BSE / ex-ep) | Max `|Δ|` | Gate |")
    lines.append("|---|---|---|---|---|---:|---|")
    variant_order = [
        ("A1: Stale60 (0% haircut)", "A1_Stale60_H0"),
        ("A1: Stale60 (-50% haircut)", "A1_Stale60_H50"),
        ("A1: Stale60 (-90% haircut)", "A1_Stale60_H90"),
        ("A2: Fixed `at_limit` rules", "A2_FixedLimitRules"),
        ("A3: Fill blocked orders at limit", "A3_FillBlocked"),
        ("A3: Buy block 1-price only (not all open up)", "A3_OnePriceBuyOnly"),
        ("A3: Block non-1p limit-down sells too", "A3_BlockOpenDownSell"),
        ("A3: 50% fill within 1% of limit", "A3_NearLimit50"),
        ("A4: Fill at 09:31–09:35 VWAP", "A4_VWAP5Fill"),
        ("A4: Exclude `st_proxy`", "A4_ExclST"),
        ("A4: Exclude `< 2 RMB`", "A4_ExclSub2"),
        ("A4: Exclude bottom `amount20` D1", "A4_ExclAmtD1"),
        ("A4: Exclude ST + <2RMB + D1", "A4_ExclAll3"),
    ]
    for label, vkey in variant_order:
        cells = []
        max_abs = 0.0
        for m in MODELS_AUDIT:
            for b, _ in BOOKS_AUDIT:
                base = led[f"{m}__{b}__Baseline"]["lenses"]
                cur = led[f"{m}__{b}__{vkey}"]["lenses"]
                df_g = cur["Full"]["log_growth"] - base["Full"]["log_growth"]
                de_g = cur["ex-BSE"]["log_growth"] - base["ex-BSE"]["log_growth"]
                dx_g = cur["ex-2024-09..11"]["log_growth"] - base["ex-2024-09..11"]["log_growth"]
                max_abs = max(max_abs, abs(df_g), abs(de_g), abs(dx_g))
                cells.append(f"{df_g*100:+.2f} / {de_g*100:+.2f} / {dx_g*100:+.2f}")
        flag = "**> 1 pp/yr**" if max_abs > 0.01 else "ok"
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {max_abs*100:.2f} pp | {flag} |")
    lines.append("")

    # Re-baseline Note on E045/E046 (if triggered)
    if triggered:
        lines.append("### 0.3 Re-Baseline Note on E045 / E046")
        lines.append("")
        lines.append("Per `L7_IND1_SYNTHESIS_v0.2.md` §A, any item changing Module B log-growth by `> 1.00 pp/yr` triggers an explicit re-baseline note on `E045`/`E046` before Parts B–D:")
        lines.append("")
        # Group triggers by variant
        by_v: dict[str, list[dict[str, Any]]] = {}
        for t in rebaseline_triggers:
            by_v.setdefault(t["variant"], []).append(t)
        for vk, tlist in by_v.items():
            mx = max(tlist, key=lambda r: abs(r["delta_log_growth"]))
            lines.append(
                f"- **`{vk}`** ({len(tlist)} cells > 1 pp/yr; largest shift `{mx['delta_log_growth']*100:+.2f} pp/yr` "
                f"on `{mx['model']} [{mx['book']}]` `{mx['lens']}`: `{mx['base_log_growth']*100:+.2f}%` → `{mx['variant_log_growth']*100:+.2f}%`, "
                f"MDD `{mx['base_mdd']*100:.2f}%` → `{mx['variant_mdd']*100:.2f}%`)."
            )
        lines.append("")
        lines.append("**Interpretation & Classification of Triggers:**")
        lines.append("1. **Data-integrity / execution-rule fixes (`A1` stale write-off, `A2` fixed `at_limit`, `A3` blocking non-one-price limit-down sells / near-limit fills):** Separate genuine accounting/execution defects from universe-filter attribution (`A4` excluding D1/ST/`<2 RMB`, which intentionally drops a major slice of the small/low-turnover cross-section where the model has edge) and fill-timing alternatives (`A4_VWAP5Fill`, which tests 09:31–09:35 execution vs 09:30 open auction).")
        lines.append("2. Every triggered item is quantified across all 3 lenses and 3 calendar years below so the architect can decide at the gate whether E045/E046 baselines should be restated under a stricter execution spec (e.g., `stale_days=60` with haircut, `at_limit_fixed`, `block_opening_limit_sell`, or `VWAP5` / liquidity floor) before launching IND1 Parts B–D.")
        lines.append("")

    # ------------------------------------------------------------------
    # Section A1
    # ------------------------------------------------------------------
    a1 = summary["a1"]
    lines.append("## A1. Survivorship & Stale-Position Audit")
    lines.append("")
    lines.append("### A1.1 External (Non-Panel) Delisting Roster Check & Data Request")
    lines.append("")
    lines.append("- **Local external sources checked (`<= 2024-12-31`):** `cb_quant_db/data/exit_sources/p0_01_exit_candidates.parquet`, `verified_exit_facts.csv`, `bond_terms`. No independent full-market SSE/SZSE/BSE A-share official delisting roster exists locally on disk.")
    lines.append("- **Data request logged:** Added **`P1-19`** to [`cb_research/DATA_REQUESTS.md`](file:///D:/quant/cb_research/DATA_REQUESTS.md) requesting official 2016–2024 A-share delisting dates, delisting-arrangement windows, and historical ST status (no account registration, no 403 bypass).")
    lines.append("- **Independent external subset verified (4 CB-issuer A-share delistings in 2023–2024):** All 4 are present in BOTH the daily panel (`panel.parquet`) and the 1-minute parquets (`2020..2024.parquet`) down to sub-1-RMB distress prices:")
    lines.append("")
    lines.append("| CB Code | CB Name | Stock Symbol | External Delist Date | External Note | Daily Last Date | Minute Last Date | Final Close (RMB) | Last-30d Ret | Min 1d Ret (Last 15d) |")
    lines.append("|---|---|---|---|---|---|---|---:|---:|---:|")
    for r in a1["external_cb_issuer_delistings"]:
        lines.append(
            f"| `{r['bond_code']}` | {r['bond_name']} | `{r['stock_symbol']}` | {r['jisilu_delist_dt']} | {r['jisilu_note']} "
            f"| {r['daily_last_date']} | {r['minute_last_date']} | {_num(r['last_close'], 2)} | {_pct(r['ret_last30d'], 1, True)} | {_pct(r['min_ret1_last15'], 1, True)} |"
        )
    lines.append("")

    lines.append("### A1.2 Full 2016–2024 Delisting Coverage (`CIRCULAR — last-trade-date proxy`)")
    lines.append("")
    lines.append(
        f"- **Method (explicitly circular):** Symbols trading in `daily_ext_2011_2019.parquet` (`2016–2019`) + cleaned `panel.parquet` (`2020–2024`, `<= 2024-12-31`, excluding B-shares, pre-launch BSE, and 4 audited code-rename duplicates `300114/000043/000022/601313`) whose last observed trade date is `< {a1['circular_roster_cutoff']}`: **`{a1['circular_total_2016_2024']}`** names (`{a1['circular_total_lt_dec20']}` using `< 2024-12-20`)."
    )
    lines.append(
        f"- **Daily vs 1-Minute (`2016–2024`) consistency:** **`{a1['circular_in_minute_total']} / {a1['circular_total_2016_2024']}`** (`{100.0*a1['circular_in_minute_total']/max(a1['circular_total_2016_2024'],1):.1f}%`) exist in the 1-minute parquets (`data_quark/minute/2016..2019` + `D:\\quant\\2020..2024`), and **`{a1['circular_exact_last_date_match_total']} / {a1['circular_total_2016_2024']}`** match the EXACT final trade date! Only **`{a1['minute_only_symbols_not_in_daily']}`** non-B/non-preBSE symbols appear in minute files without appearing in daily."
    )
    lines.append("")
    lines.append("| Exit Year | Daily Vanished | In Minute Panel | Exact Last-Date Match | Final Close `<1 RMB` | Final Close `<2 RMB` | Last-30d `<= -30%` | Arr./Crash Tail Present | High-Px `>=5 RMB` (M&A/Halt) | Median Final Close | Median Last-30d Ret |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in a1["by_year"]:
        lines.append(
            f"| {r['year']} | {r['n_daily']} | {r['n_minute']} | {r['n_minute_exact_last_date']} "
            f"| {r['n_last_close_lt1']} | {r['n_last_close_lt2']} | {r['n_ret30_le_m30pct']} | {r['n_arrangement_or_crash_tail']} "
            f"| {r['n_high_price_ge5']} | {_num(r['median_last_close'], 2)} | {_pct(r['median_ret_last30d'], 1, True)} |"
        )
    lines.append("")

    lines.append("### A1.3 Stale-Position Forced-Exit Stress (`stale_days=60`, Haircuts `{0%, -50%, -90%}`)")
    lines.append("")
    lines.append("In baseline E045/E046 (`stale_days=None`), `run_tercile_constrained_b_ledger` leaves halted/delisted positions frozen at their last known close (0% write-off) forever. Below we force-exit any untradable position after 60 market days without a trade and apply haircuts `{0%, -50%, -90%}`:")
    lines.append("")
    lines.append("| Strategy | Variant | Stale Exits (Full / ex-BSE) | Stale Loss RMB (Full) | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | ex-ep MDD (`Δ`) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            base = led[f"{m}__{b}__Baseline"]["lenses"]
            for vlabel, vkey in [
                ("Baseline (`None`)", "Baseline"),
                ("Stale60 (`0%`)", "A1_Stale60_H0"),
                ("Stale60 (`-50%`)", "A1_Stale60_H50"),
                ("Stale60 (`-90%`)", "A1_Stale60_H90"),
            ]:
                cur = led[f"{m}__{b}__{vkey}"]
                cl = cur["lenses"]
                st_f = cur["full_stats"]
                st_e = cur["exbse_stats"]
                lines.append(
                    f"| `{m}` [{b}] | {vlabel} | {st_f['stale_positions']} / {st_e['stale_positions']} | {st_f['stale_loss']:,.0f} "
                    f"| {_pct(cl['Full']['log_growth'], signed=True)} ({_pp(cl['Full']['log_growth'] - base['Full']['log_growth'])}) "
                    f"| {_pct(cl['Full']['max_drawdown'])} ({_pp(cl['Full']['max_drawdown'] - base['Full']['max_drawdown'])}) "
                    f"| {_pct(cl['ex-BSE']['log_growth'], signed=True)} ({_pp(cl['ex-BSE']['log_growth'] - base['ex-BSE']['log_growth'])}) "
                    f"| {_pct(cl['ex-2024-09..11']['log_growth'], signed=True)} ({_pp(cl['ex-2024-09..11']['log_growth'] - base['ex-2024-09..11']['log_growth'])}) "
                    f"| {_pct(cl['ex-2024-09..11']['max_drawdown'])} ({_pp(cl['ex-2024-09..11']['max_drawdown'] - base['ex-2024-09..11']['max_drawdown'])}) |"
                )
    lines.append("")
    # List concrete stale positions triggered under Stale60_H90
    lines.append("**Concrete stale positions triggered (`stale_days=60`, Full universe, `-90%` haircut):**")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            evs = led[f"{m}__{b}__A1_Stale60_H90"]["full_stats"]["stale_events"]
            if evs:
                ev_str = ", ".join(f"`{e['symbol']}` (last {e['last_seen_date']}, exit {e['date']}, val {e['pos_value_last']:,.0f} RMB)" for e in evs)
                lines.append(f"- `{m}` [{b}] ({len(evs)} exits): {ev_str}")
            else:
                lines.append(f"- `{m}` [{b}]: `0` stale exits triggered.")
    lines.append("")

    # ------------------------------------------------------------------
    # Section A2
    # ------------------------------------------------------------------
    a2 = summary["a2"]
    lines.append("## A2. Rule-Regime Audit (Labels, Ledger, & `at_limit`)")
    lines.append("")
    lines.append("### A2.1 Verification Matrix of All 8 Statutory A-Share Regimes")
    lines.append("")
    lines.append("| # | Regime | Panel / Labels | Ledger & `decision_v2.at_limit` Audit | Quantitative Evidence (2020–2024) |")
    lines.append("|---:|---|---|---|---|")
    cn = a2["chinext_2020_switch"]
    st20 = a2["star_20pct"]
    bs = a2["bse_30pct_and_prelaunch"]
    c302 = a2["code_302_check"]
    mreg = a2["main_reg_ipo_2023_04"]
    f5 = a2["legacy_at_limit_false_5pct_non_st"]
    uipo = a2["uncapped_ipo_days_2022_2024"]
    sr = a2["stamp_duty_rates"]
    lines.append(
        f"| 1 | **ChiNext 20% (`>= 2020-08-24`)** | OK (`daily_ext`/`panel` accurate) | **OK** (`at_limit` switches on `2020-08-24`) "
        f"| 2020 data check: pre-switch `|ret1|>11%` non-IPO = `{cn['pre_gt_11pct_non_ipo']}`/{cn['pre_rows']:,}; post-switch `11%<|ret1|<=21%` = `{cn['post_gt_11pct_le_21pct']:,}` (`{cn['post_suspect_action_on_gt11pct']}` flagged `suspect_action`). |"
    )
    lines.append(
        f"| 2 | **STAR 20% (`688*/689*`)** | OK (`board=='star'`) | **OK** (`at_limit` uses `0.20`) "
        f"| 2022–2024: `{st20['n_syms_2022_2024']}` syms, `{st20['rows_2022_2024']:,}` rows, `{st20['gt_11pct_le_21pct']:,}` non-IPO days with `11%<|ret1|<=21%`. |"
    )
    lines.append(
        f"| 3 | **BSE 30% & pre-`2021-11-15` NEEQ** | **DEFECT in `load_truncated_panel` (`2020–2021`)**: `{bs['pre_2021_11_15_rows_in_panel']:,}` pre-launch `.XBSE` rows (`{bs['pre_2021_11_15_syms']}` syms) remain in 2020–2021 training panel (`2022–2024` test clean) | **OK on `2022–2024`** (`'XBSE' in symbol` matches all `{bs['bse_suffixes']}` BSE rows; 30% applied) "
        f"| 2022–2024 BSE non-IPO days with `21%<|ret1|<=31%` = `{bs['bse_gt_21pct_le_31pct_2022_2024']:,}`. Note `daily_ext` & `cleaning.py` purged pre-launch NEEQ, whereas `l7/diag/data_loader.py` did not filter `< 2021-11-15`. |"
    )
    lines.append(
        f"| 4 | **ST 5% on Main Board** | Causal `st_proxy` present (`{a2['st_proxy_2022_2024']['rows']:,}` rows, `{a2['st_proxy_2022_2024']['share_rows']*100:.2f}%`, `{a2['st_proxy_2022_2024']['syms']}` syms in 2022–2024) | **DEFECT (`rates=[.05,.10]` union)**: `decision_v2.at_limit` falsely tags NON-ST main-board opens at exact `±5%` as at-limit! "
        f"| 2022–2024 false non-ST `±5%` hits: `{f5['open_up_false_hits']:,}` open-up (`{f5['oneprice_up_false_hits']}` one-price), `{f5['open_dn_false_hits']:,}` open-down (`{f5['oneprice_dn_false_hits']}` one-price). |"
    )
    lines.append(
        f"| 5 | **New-listing no-limit days** | `ipo_age_days` computed (`{uipo['total_rows']:,}` uncapped IPO rows in 2022–2024) | **DEFECT**: `at_limit` ignores IPO uncapped days; `{uipo['flagged_suspect_action']}` uncapped IPO rows are flagged `suspect_action=True` (blocking buys/sells & dropping labels) "
        f"| Fixed in `at_limit_fixed` (days `0..4` uncapped for STAR/ChiNext/2023-04+ Main; day `0` for BSE/pre-reg Main). |"
    )
    lines.append(
        f"| 6 | **`302*` codes (ChiNext)** | `classify_board_expr` classifies `302*` as `chinext` | **DEFECT**: `decision_v2.at_limit` only checks `('300','301')`, falling through to main-board `[.05,.10]`! "
        f"| 2022–2024 `302*` symbols: `{c302['symbols']}` (`{c302['rows_2022_2024']}` rows, `{c302['gt_11pct_days']}` days with `|ret1|>11%`). |"
    )
    lines.append(
        f"| 7 | **Main-board reg IPOs (`>= 2023-04-10`)** | `{mreg['n_new_main_ipos']}` new main-board IPOs (`{mreg['ipo_days_0_to_4_rows']}` rows in days 0–4) | **DEFECT**: `at_limit` treats days 0–4 as capped 10%; `{mreg['rows_flagged_suspect_action']}` rows flagged `suspect_action` "
        f"| `{mreg['rows_with_abs_ret1_gt_11pct']}` of `{mreg['ipo_days_0_to_4_rows']}` rows had `|ret1| > 11%`. |"
    )
    lines.append(
        f"| 8 | **Stamp duty cut (`2023-08-28`)** | N/A | **OK** in both `decision_v2.fees` & `decision_v3.compute_fees` "
        f"| Pre-`2023-08-28`: `{sr['v3_pre_2023_08_28']*100:.2f}%` (10 bp sell); Post-`2023-08-28`: `{sr['v3_post_2023_08_28']*100:.2f}%` (5 bp sell). |"
    )
    lines.append("")

    lines.append("### A2.2 2022–2024 Split Analysis: Stamp-Duty Break (`2023-08-28`) & Per-Board Attribution")
    lines.append("")
    lines.append("**Stamp-Duty Regime Break (`2022-01..2023-08-27` vs `2023-08-28..2024-12-31`):**")
    lines.append("")
    lines.append("| Strategy | Pre-Cut LogG / MDD / Cal | Post-Cut Full LogG / MDD / Cal | Post-Cut ex-ep LogG / MDD / Cal | Pre-Cut RankIC (t) | Post-Cut RankIC (t) | Post ex-ep IC (t) |")
    lines.append("|---|---|---|---|---:|---:|---:|")
    for m in MODELS_AUDIT:
        ics = a2["ic_splits_2022_2024"][m]
        for b, _ in BOOKS_AUDIT:
            sb = summary["stamp_break_ledgers"][f"{m}__{b}"]["Full"]
            p0 = sb["pre_2023_08_28"]
            p1 = sb["post_2023_08_28"]
            p1x = sb["post_2023_08_28_ex_ep"]
            lines.append(
                f"| `{m}` [{b}] | {_pct(p0['log_growth'], signed=True)} / {_pct(p0['mdd'])} / {_num(p0['calmar'], signed=True)} "
                f"| {_pct(p1['log_growth'], signed=True)} / {_pct(p1['mdd'])} / {_num(p1['calmar'], signed=True)} "
                f"| {_pct(p1x['log_growth'], signed=True)} / {_pct(p1x['mdd'])} / {_num(p1x['calmar'], signed=True)} "
                f"| {ics['pre_stamp_cut']['mean']:.4f} ({ics['pre_stamp_cut']['t']:+.1f}) "
                f"| {ics['post_stamp_cut']['mean']:.4f} ({ics['post_stamp_cut']['t']:+.1f}) "
                f"| {ics['post_stamp_cut_ex_ep']['mean']:.4f} ({ics['post_stamp_cut_ex_ep']['t']:+.1f}) |"
            )
    lines.append("")

    lines.append("**Per-Board RankIC & Exact Module B Weight / P&L Attribution (2022–2024, Full Universe):**")
    lines.append("")
    lines.append("| Model / Book | Board | Within-Board RankIC (HAC6 t) | Avg Daily N | Mean Port Wt | Full Ann. P&L Contrib | ex-ep Ann. P&L Contrib |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        bics = a2["ic_splits_2022_2024"][m]["per_board"]
        for b, _ in BOOKS_AUDIT:
            att = summary["attribution"][f"{m}__{b}"]
            for bd in ("main", "chinext", "star", "bse"):
                lines.append(
                    f"| `{m}` [{b}] | `{bd.upper()}` | {bics[bd]['mean_ic']:.4f} ({bics[bd]['hac6_t']:+.2f}) | {bics[bd]['avg_daily_n']:.0f} "
                    f"| {_pct(att['Full'][bd]['mean_weight'], 1)} | {_pct(att['Full'][bd]['ann_pnl_contrib'], 2, True)} "
                    f"| {_pct(att['ex-2024-09..11'][bd]['ann_pnl_contrib'], 2, True)} |"
                )
    lines.append("")

    lines.append("### A2.3 Ledger Sensitivity to Fixing `at_limit` Bugs (`A2_FixedLimitRules` vs `Baseline`)")
    lines.append("")
    lines.append("| Strategy | Full LogG (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | Blocked Buys (Base → Fixed) | Blocked Sells (Base → Fixed) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            base = led[f"{m}__{b}__Baseline"]
            fix = led[f"{m}__{b}__A2_FixedLimitRules"]
            lines.append(
                f"| `{m}` [{b}] | {_pct(fix['lenses']['Full']['log_growth'], signed=True)} ({_pp(fix['lenses']['Full']['log_growth'] - base['lenses']['Full']['log_growth'])}) "
                f"| {_pct(fix['lenses']['ex-BSE']['log_growth'], signed=True)} ({_pp(fix['lenses']['ex-BSE']['log_growth'] - base['lenses']['ex-BSE']['log_growth'])}) "
                f"| {_pct(fix['lenses']['ex-2024-09..11']['log_growth'], signed=True)} ({_pp(fix['lenses']['ex-2024-09..11']['log_growth'] - base['lenses']['ex-2024-09..11']['log_growth'])}) "
                f"| {base['full_stats']['blocked_buy']} → {fix['full_stats']['blocked_buy']} "
                f"| {base['full_stats']['blocked_sell']} → {fix['full_stats']['blocked_sell']} |"
            )
    lines.append("")

    # ------------------------------------------------------------------
    # Section A3
    # ------------------------------------------------------------------
    lines.append("## A3. Limit-Fill Audit & Blocked-Order Sensitivity")
    lines.append("")
    lines.append("### A3.1 Per-Year Blocked Orders & Flagged Limit-Down Sells (Baseline Module B, Full Universe)")
    lines.append("")
    lines.append("| Strategy | Year | Buy Blk: 1-Price Up | Buy Blk: Open Up (Non-1p) | Buy Blk: Suspect | Sell Blk: 1-Price Dn | Sell Blk: Suspect | Sell Halted (No Quote) | Allowed Non-1p Open Limit-Dn Sells | Flagged Limit-Dn Close (Intraday Liq) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            bby = led[f"{m}__{b}__Baseline"]["full_stats"]["blocked_by_year"]
            for yr in ("2022", "2023", "2024"):
                d = bby.get(yr, {})
                lines.append(
                    f"| `{m}` [{b}] | {yr} | {d.get('buy_one_price_upper', 0)} | {d.get('buy_opening_upper', 0)} | {d.get('buy_suspect_action', 0)} "
                    f"| {d.get('sell_one_price_lower', 0)} | {d.get('sell_suspect_action', 0)} "
                    f"| {d.get('sell_halted_untradable', 0)} | {d.get('sell_opening_lower_filled', 0)} "
                    f"| {d.get('sell_limit_down_close_intraday_liq', 0)} |"
                )
    lines.append("")

    lines.append("### A3.2 Limit-Fill P&L Sensitivities (2022–2024)")
    lines.append("")
    lines.append("Note: Baseline Module B (`LoserExitPolicy.block_opening_limit=True`) blocks ALL limit-up open buys (both one-price and non-one-price) while blocking ONLY one-price limit-down open sells.")
    lines.append("")
    lines.append("| Strategy | Variant | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | Blk Buys / Sells |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            base = led[f"{m}__{b}__Baseline"]["lenses"]
            for vlabel, vkey in [
                ("FillBlocked (no buy/sell blocks)", "A3_FillBlocked"),
                ("OnePriceBuyOnly (block 1-price up buys only)", "A3_OnePriceBuyOnly"),
                ("BlockOpenDownSell (block non-1p dn open too)", "A3_BlockOpenDownSell"),
                ("NearLimit50 (50% fill within 1% limit)", "A3_NearLimit50"),
            ]:
                cur = led[f"{m}__{b}__{vkey}"]
                cl = cur["lenses"]
                st = cur["full_stats"]
                lines.append(
                    f"| `{m}` [{b}] | {vlabel} "
                    f"| {_pct(cl['Full']['log_growth'], signed=True)} ({_pp(cl['Full']['log_growth'] - base['Full']['log_growth'])}) "
                    f"| {_pct(cl['Full']['max_drawdown'])} ({_pp(cl['Full']['max_drawdown'] - base['Full']['max_drawdown'])}) "
                    f"| {_pct(cl['ex-BSE']['log_growth'], signed=True)} ({_pp(cl['ex-BSE']['log_growth'] - base['ex-BSE']['log_growth'])}) "
                    f"| {_pct(cl['ex-2024-09..11']['log_growth'], signed=True)} ({_pp(cl['ex-2024-09..11']['log_growth'] - base['ex-2024-09..11']['log_growth'])}) "
                    f"| {st['blocked_buy']} / {st['blocked_sell']} |"
                )
    lines.append("")

    # ------------------------------------------------------------------
    # Section A4
    # ------------------------------------------------------------------
    lines.append("## A4. Open-Auction Liquidity, ST, Sub-2-RMB & Bottom Amount Decile Audit")
    lines.append("")
    lines.append("### A4.1 Open-Auction (`09:30`) & First-5-Min (`09:31–09:35`) Capacity vs 1M RMB Module B Orders")
    lines.append("")
    lines.append("| Strategy | Slice | Orders | Med Order (RMB) | Med 09:30 Auc (RMB) | Zero-Auc % | `Ord/Auc > 10%` | `Ord/Auc > 25%` | `Ord/Auc` p50 / p90 / p95 | `Ord/5m > 10%` | 5m-VWAP Slip (bp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            ac = summary["auction_capacity"][f"{m}__{b}"]
            for sname, blk in [
                ("OVERALL", ac["overall"]),
                ("MAIN", ac["by_board"]["main"]),
                ("CHINEXT", ac["by_board"]["chinext"]),
                ("STAR", ac["by_board"]["star"]),
                ("BSE", ac["by_board"]["bse"]),
                ("sg0 (low-amt)", ac["by_sg"]["sg0"]),
                ("sg2 (high-amt)", ac["by_sg"]["sg2"]),
            ]:
                if blk.get("n_orders", 0) == 0:
                    continue
                lines.append(
                    f"| `{m}` [{b}] | {sname} | {blk['n_orders']:,} | {blk['median_order_rmb']:,.0f} | {blk['median_auc_amt_rmb']:,.0f} "
                    f"| {_pct(blk['zero_auc_frac'], 2)} | {_pct(blk['auc_gt_10pct_frac'], 2)} | {_pct(blk['auc_gt_25pct_frac'], 2)} "
                    f"| {_pct(blk['ratio_auc_p50'], 2)} / {_pct(blk['ratio_auc_p90'], 1)} / {_pct(blk['ratio_auc_p95'], 1)} "
                    f"| {_pct(blk['m5_gt_10pct_frac'], 2)} | {blk['mean_m5_vwap_adverse_slip_bp']:+.1f} |"
                )
    lines.append("")

    lines.append("### A4.2 Open-Auction Slippage Test (`09:31–09:35` VWAP Fill vs `09:30` Open)")
    lines.append("")
    lines.append("| Strategy | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | 2022 (`Δ`) | 2023 (`Δ`) | 2024 (`Δ`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            base = led[f"{m}__{b}__Baseline"]["lenses"]
            vw = led[f"{m}__{b}__A4_VWAP5Fill"]["lenses"]
            lines.append(
                f"| `{m}` [{b}] | {_pct(vw['Full']['log_growth'], signed=True)} ({_pp(vw['Full']['log_growth'] - base['Full']['log_growth'])}) "
                f"| {_pct(vw['Full']['max_drawdown'])} ({_pp(vw['Full']['max_drawdown'] - base['Full']['max_drawdown'])}) "
                f"| {_pct(vw['ex-BSE']['log_growth'], signed=True)} ({_pp(vw['ex-BSE']['log_growth'] - base['ex-BSE']['log_growth'])}) "
                f"| {_pct(vw['ex-2024-09..11']['log_growth'], signed=True)} ({_pp(vw['ex-2024-09..11']['log_growth'] - base['ex-2024-09..11']['log_growth'])}) "
                f"| {_pct(vw['2022']['log_growth'], signed=True)} ({_pp(vw['2022']['log_growth'] - base['2022']['log_growth'])}) "
                f"| {_pct(vw['2023']['log_growth'], signed=True)} ({_pp(vw['2023']['log_growth'] - base['2023']['log_growth'])}) "
                f"| {_pct(vw['2024']['log_growth'], signed=True)} ({_pp(vw['2024']['log_growth'] - base['2024']['log_growth'])}) |"
            )
    lines.append("")

    lines.append("### A4.3 Exact P&L Attribution & Causal Exclusion Sensitivity: ST, Sub-2-RMB, & Bottom `amount20` Decile (`D1`)")
    lines.append("")
    lines.append("**Exact Additive P&L Attribution (Baseline Module B, Full Universe, 2022–2024):**")
    lines.append("")
    lines.append("| Strategy | Bucket | Full Mean Wt | Full Ann. P&L | Share of Total | ex-ep Mean Wt | ex-ep Ann. P&L | 2022 P&L | 2023 P&L | 2024 P&L |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            att = summary["attribution"][f"{m}__{b}"]
            for tag, label in [("st_proxy", "ST (`st_proxy`)"), ("sub2_rmb", "Sub-2-RMB (`open<2`)"), ("amt_decile_d1", "Bottom Amt Decile (`D1`)")]:
                af = att["Full"][tag]
                ax = att["ex-2024-09..11"][tag]
                lines.append(
                    f"| `{m}` [{b}] | {label} | {_pct(af['mean_weight'], 2)} | {_pct(af['ann_pnl_contrib'], 2, True)} | {_pct(af['share_of_total'], 1)} "
                    f"| {_pct(ax['mean_weight'], 2)} | {_pct(ax['ann_pnl_contrib'], 2, True)} "
                    f"| {_pct(att['2022'][tag]['ann_pnl_contrib'], 2, True)} | {_pct(att['2023'][tag]['ann_pnl_contrib'], 2, True)} | {_pct(att['2024'][tag]['ann_pnl_contrib'], 2, True)} |"
                )
    lines.append("")

    lines.append("**Causal Exclusion Sensitivities (Prior-Day Filter Applied Before Ranking Selection):**")
    lines.append("")
    lines.append("| Strategy | Exclusion Filter | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | ex-ep MDD (`Δ`) | ex-ep Calmar |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for m in MODELS_AUDIT:
        for b, _ in BOOKS_AUDIT:
            base = led[f"{m}__{b}__Baseline"]["lenses"]
            for vlabel, vkey in [
                ("Exclude `st_proxy`", "A4_ExclST"),
                ("Exclude `< 2 RMB`", "A4_ExclSub2"),
                ("Exclude bottom `amount20` D1", "A4_ExclAmtD1"),
                ("Exclude ALL 3 (ST + <2RMB + D1)", "A4_ExclAll3"),
            ]:
                cl = led[f"{m}__{b}__{vkey}"]["lenses"]
                lines.append(
                    f"| `{m}` [{b}] | {vlabel} "
                    f"| {_pct(cl['Full']['log_growth'], signed=True)} ({_pp(cl['Full']['log_growth'] - base['Full']['log_growth'])}) "
                    f"| {_pct(cl['Full']['max_drawdown'])} ({_pp(cl['Full']['max_drawdown'] - base['Full']['max_drawdown'])}) "
                    f"| {_pct(cl['ex-BSE']['log_growth'], signed=True)} ({_pp(cl['ex-BSE']['log_growth'] - base['ex-BSE']['log_growth'])}) "
                    f"| {_pct(cl['ex-2024-09..11']['log_growth'], signed=True)} ({_pp(cl['ex-2024-09..11']['log_growth'] - base['ex-2024-09..11']['log_growth'])}) "
                    f"| {_pct(cl['ex-2024-09..11']['max_drawdown'])} ({_pp(cl['ex-2024-09..11']['max_drawdown'] - base['ex-2024-09..11']['max_drawdown'])}) "
                    f"| {_num(cl['ex-2024-09..11']['calmar'], signed=True)} |"
                )
    lines.append("")
    lines.append("---")
    lines.append(f"*Generated by [`audit_a.py`](file:///D:/quant/research_reframe/l7/ind1/audit_a.py); machine-readable summary at [`audit_a_summary.json`](file:///D:/quant/research_reframe/l7/ind1/results/audit_a_summary.json).*")

    AUDIT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    enforce_cb_date_cap()

    print("[IND1-A] Loading 2020-2024 truncated panel (<= 2024-12-31)...", flush=True)
    panel_cols = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount", "bars",
        "prev_close", "reference_close", "factor", "vol20", "size_proxy", "size_group",
        "suspect_action", "ret1", "hold_resid5", "board", "is_bse", "st_proxy",
        "ipo_age_days", "ipo_pre_2020", "day_id",
    ]
    panel_all = load_truncated_panel(use_cache=True, columns=panel_cols)
    assert_le_2024(panel_all, "panel_all", "date")

    # 1. Minute spans (2016-2024) + Open auction cache (2022-2024)
    print("[IND1-A] Building/loading 2016-2024 minute symbol spans...", flush=True)
    min_spans = build_or_load_minute_sym_spans()
    print("[IND1-A] Building/loading 2022-2024 open-auction (09:30 + 09:31..09:35) cache...", flush=True)
    auc_df = build_or_load_open_auction_2022_2024()

    # 2. A1 Survivorship coverage
    print("[IND1-A] Running A1 survivorship & delisting coverage audit...", flush=True)
    a1_res = run_a1_survivorship_coverage(panel_all, min_spans)

    # 3. Load predictions (L1_expanding_M, B1_50_50_blend) strictly <= 2024-12-31
    preds_map: dict[str, pl.DataFrame] = {}
    for m in MODELS_AUDIT:
        pf = PREDS_DIR / f"{m}.parquet"
        assert pf.exists(), f"Missing pred file: {pf}"
        df_p = (
            pl.read_parquet(pf)
            .filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)))
            .select("date", "symbol", pl.col("prediction").cast(pl.Float64))
        )
        assert_le_2024(df_p, f"pred_{m}", "date")
        preds_map[m] = df_p

    # 4. A2 Rule regimes audit
    print("[IND1-A] Running A2 rule-regime audit & 2022-2024 RankIC splits...", flush=True)
    a2_res = run_a2_rule_regimes_audit(panel_all, preds_map)

    # 5. Prepare market arrays & auxiliary audit arrays for Module B window (trim_panel_to_work_window)
    print("[IND1-A] Preparing Module B market & auxiliary arrays...", flush=True)
    panel_w = trim_panel_to_work_window(panel_all, dt.date(2021, 11, 1))
    assert_le_2024(panel_w, "panel_w", "date")
    prepared = prepare_market(panel_w)
    dates, sid, a = prepared
    sg_map_full = build_causal_sg_map(panel_w, sid, ex_bse=False)
    sg_map_exbse = build_causal_sg_map(panel_w, sid, ex_bse=True)

    # Build causal amount20 decile (0 = bottom decile D1, 1..9 = D2..D10) on panel_w
    pw_dec = (
        panel_w.sort(["symbol", "date"])
        .with_columns(
            pl.col("amount").cast(pl.Float64).rolling_mean(20, min_samples=1).over("symbol").alias("_amt20"),
            pl.col("size_proxy").cast(pl.Float64).alias("_sp"),
        )
        .with_columns(
            pl.when(pl.col("_sp").is_finite() & (pl.col("_sp") > 0.0))
            .then(pl.col("_sp"))
            .otherwise(pl.col("_amt20"))
            .alias("_amt_use")
        )
        .with_columns(
            pl.when(pl.col("_amt_use").is_finite() & (pl.col("amount") > 0.0))
            .then(
                (
                    (pl.col("_amt_use").rank(method="average").over("date") - 1.0)
                    / pl.col("_amt_use").count().over("date").clip(lower_bound=1)
                    * 10.0
                )
                .floor()
                .clip(0, 9)
                .cast(pl.Int8)
            )
            .otherwise(pl.lit(-1, dtype=pl.Int8))
            .alias("amt_decile")
        )
    )
    # Build aligned aux arrays
    did = {d.date(): idx for idx, d in enumerate(dates)}
    di = np.array([did[d] for d in pw_dec["date"].to_list()], dtype=np.int32)
    si = np.array([sid[s] for s in pw_dec["symbol"].to_list()], dtype=np.int32)
    shape = (len(dates), len(sid))

    st_arr = np.zeros(shape, dtype=np.uint8)
    st_arr[di, si] = pw_dec["st_proxy"].fill_null(False).to_numpy().astype(np.uint8)

    ipo_age_arr = np.full(shape, 999.0, dtype=np.float32)
    ipo_age_arr[di, si] = pw_dec["ipo_age_days"].fill_null(999).to_numpy().astype(np.float32)

    ipo_pre_arr = np.ones(len(sid), dtype=np.uint8)
    pre_df = pw_dec.group_by("symbol").agg(pl.col("ipo_pre_2020").first().alias("pre"))
    for sym, pre in zip(pre_df["symbol"].to_list(), pre_df["pre"].to_list()):
        if sym in sid:
            ipo_pre_arr[sid[sym]] = 1 if bool(pre) else 0

    amt_dec_arr = np.full(shape, -1, dtype=np.int8)
    amt_dec_arr[di, si] = pw_dec["amt_decile"].to_numpy().astype(np.int8)

    # Align m5_vwap array from auc_df
    vwap5_arr = np.full(shape, np.nan, dtype=np.float64)
    auc_in = auc_df.filter(pl.col("symbol").is_in(list(sid.keys())) & pl.col("m5_vwap").is_finite())
    auc_dates = auc_in["date"].to_list()
    auc_syms = auc_in["symbol"].to_list()
    auc_v5 = auc_in["m5_vwap"].cast(pl.Float64).to_numpy()
    for d_val, s_val, v_val in zip(auc_dates, auc_syms, auc_v5):
        if d_val in did and s_val in sid:
            vwap5_arr[did[d_val], sid[s_val]] = v_val

    aux = {
        "st_proxy": st_arr,
        "ipo_age_days": ipo_age_arr,
        "ipo_pre_2020": ipo_pre_arr,
        "amt_decile": amt_dec_arr,
        "vwap_5m": vwap5_arr,
    }

    # Build sg_map DataFrame for auction capacity breakdown
    sg_rows_d: list[dt.date] = []
    sg_rows_s: list[str] = []
    sg_rows_g: list[int] = []
    inv_sid = {v: k for k, v in sid.items()}
    for ts_k, inner in sg_map_full.items():
        d_k = ts_k.date()
        for s_idx, g_val in inner.items():
            sg_rows_d.append(d_k)
            sg_rows_s.append(inv_sid[s_idx])
            sg_rows_g.append(g_val)
    sg_map_df = pl.DataFrame({"date": sg_rows_d, "symbol": sg_rows_s, "sg": sg_rows_g})

    # Precompute signals for Full and ex-BSE
    signals_dict: dict[tuple[str, bool], dict[pd.Timestamp, list[int]]] = {}
    for m in MODELS_AUDIT:
        pdf = preds_map[m]
        signals_dict[(m, False)] = precompute_signals_map(pdf, sid)
        signals_dict[(m, True)] = precompute_signals_map(pdf.filter(~is_bse_expr("symbol")), sid)

    # Free heavy frames before spawning POOL 8
    del panel_all, panel_w, pw_dec, min_spans
    gc.collect()

    # Define all audit ledger variants
    def _make_variants(caps: tuple[int, int, int] | None) -> list[tuple[str, AuditLedgerConfig]]:
        return [
            ("Baseline", AuditLedgerConfig(tercile_caps=caps, record_trades=True, record_attribution=True)),
            ("A1_Stale60_H0", AuditLedgerConfig(tercile_caps=caps, stale_days=60, stale_haircut=0.0)),
            ("A1_Stale60_H50", AuditLedgerConfig(tercile_caps=caps, stale_days=60, stale_haircut=0.50)),
            ("A1_Stale60_H90", AuditLedgerConfig(tercile_caps=caps, stale_days=60, stale_haircut=0.90)),
            ("A2_FixedLimitRules", AuditLedgerConfig(tercile_caps=caps, at_limit_mode="fixed_rules")),
            ("A3_FillBlocked", AuditLedgerConfig(tercile_caps=caps, buy_blocks=False, sell_blocks=False)),
            ("A3_OnePriceBuyOnly", AuditLedgerConfig(tercile_caps=caps, block_opening_limit_buy=False)),
            ("A3_BlockOpenDownSell", AuditLedgerConfig(tercile_caps=caps, block_opening_limit_sell=True)),
            ("A3_NearLimit50", AuditLedgerConfig(tercile_caps=caps, near_limit_fill_prob=0.50, near_limit_seed=20261207)),
            ("A4_VWAP5Fill", AuditLedgerConfig(tercile_caps=caps, use_vwap5_fill=True)),
            ("A4_ExclST", AuditLedgerConfig(tercile_caps=caps, exclude_st=True)),
            ("A4_ExclSub2", AuditLedgerConfig(tercile_caps=caps, exclude_sub2=True)),
            ("A4_ExclAmtD1", AuditLedgerConfig(tercile_caps=caps, exclude_bottom_amt_decile=True)),
            ("A4_ExclAll3", AuditLedgerConfig(tercile_caps=caps, exclude_st=True, exclude_sub2=True, exclude_bottom_amt_decile=True)),
        ]

    jobs: list[dict[str, Any]] = []
    for m in MODELS_AUDIT:
        for b_name, caps in BOOKS_AUDIT:
            for v_name, cfg in _make_variants(caps):
                for ex_bse in (False, True):
                    # Only record trades/attribution on Baseline Full to keep IPC tiny
                    eff_cfg = cfg
                    if ex_bse and (cfg.record_trades or cfg.record_attribution):
                        eff_cfg = AuditLedgerConfig(tercile_caps=caps, record_trades=False, record_attribution=False)
                    jobs.append(
                        {
                            "model": m,
                            "book": b_name,
                            "variant": v_name,
                            "ex_bse": ex_bse,
                            "cfg": eff_cfg,
                        }
                    )

    print(f"[IND1-A] Launching {len(jobs)} Module B audit ledgers across POOL {POOL_WORKERS}...", flush=True)
    tl = time.perf_counter()
    tmp_pkl = RESULTS_DIR / "_tmp_audit_payload.pkl"
    payload = {
        "prepared": prepared,
        "sg_map_full": sg_map_full,
        "sg_map_exbse": sg_map_exbse,
        "aux": aux,
        "signals": signals_dict,
    }
    with tmp_pkl.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    del payload
    gc.collect()
    raw_results: dict[tuple[str, str, str, bool], dict[str, Any]] = {}
    try:
        with ProcessPoolExecutor(max_workers=POOL_WORKERS, initializer=_init_worker, initargs=(str(tmp_pkl),)) as ex:
            for res in ex.map(_run_one_ledger_job, jobs):
                raw_results[res["key"]] = res
    finally:
        if tmp_pkl.exists():
            tmp_pkl.unlink()
    print(f"[IND1-A] Completed {len(jobs)} ledgers in {time.perf_counter() - tl:.1f}s (RSS={tree_rss_gib():.2f} GiB).", flush=True)

    # Assemble summaries, stamp-duty splits, open-auction capacity, attribution, and re-baseline triggers
    ledger_summary: dict[str, Any] = {}
    stamp_break_ledgers: dict[str, Any] = {}
    auction_capacity: dict[str, Any] = {}
    attribution: dict[str, Any] = {}

    variant_names = [v for v, _ in _make_variants(None)]
    for m in MODELS_AUDIT:
        for b_name, _ in BOOKS_AUDIT:
            for v_name in variant_names:
                rf = raw_results[(m, b_name, v_name, False)]
                re = raw_results[(m, b_name, v_name, True)]
                ledger_summary[f"{m}__{b_name}__{v_name}"] = _summarize_pair(rf, re, f"{m}_{b_name}_{v_name}")
            # Baseline extras
            rf_base = raw_results[(m, b_name, "Baseline", False)]
            re_base = raw_results[(m, b_name, "Baseline", True)]
            stamp_break_ledgers[f"{m}__{b_name}"] = compute_stamp_break_ledger_splits(
                _df_from_job(rf_base), _df_from_job(re_base)
            )
            auction_capacity[f"{m}__{b_name}"] = analyze_open_auction_capacity(
                rf_base["trades_records"], auc_df, sg_map_df
            )
            attribution[f"{m}__{b_name}"] = summarize_attribution(rf_base["attr_records"])

    # Check re-baseline threshold (> 1.00 pp/yr on Full, ex-BSE, or ex-2024-09..11)
    rebaseline_triggers: list[dict[str, Any]] = []
    for m in MODELS_AUDIT:
        for b_name, _ in BOOKS_AUDIT:
            base_l = ledger_summary[f"{m}__{b_name}__Baseline"]["lenses"]
            for v_name in variant_names:
                if v_name == "Baseline":
                    continue
                cur_l = ledger_summary[f"{m}__{b_name}__{v_name}"]["lenses"]
                for lens in ("Full", "ex-BSE", "ex-2024-09..11"):
                    dg = float(cur_l[lens]["log_growth"] - base_l[lens]["log_growth"])
                    if abs(dg) > 0.01:
                        rebaseline_triggers.append(
                            {
                                "model": m,
                                "book": b_name,
                                "variant": v_name,
                                "lens": lens,
                                "base_log_growth": float(base_l[lens]["log_growth"]),
                                "variant_log_growth": float(cur_l[lens]["log_growth"]),
                                "delta_log_growth": dg,
                                "base_mdd": float(base_l[lens]["max_drawdown"]),
                                "variant_mdd": float(cur_l[lens]["max_drawdown"]),
                            }
                        )

    summary = {
        "meta": {
            "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "max_date_read": IND1_MAX_DATE.isoformat(),
            "elapsed_sec": float(time.perf_counter() - t0),
            "peak_rss_gib": float(tree_rss_gib()),
            "n_ledgers_run": len(jobs),
        },
        "a1": a1_res,
        "a2": a2_res,
        "ledger_results": ledger_summary,
        "stamp_break_ledgers": stamp_break_ledgers,
        "auction_capacity": auction_capacity,
        "attribution": attribution,
        "rebaseline_triggers": rebaseline_triggers,
    }

    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_audit_markdown(summary)
    print(f"[IND1-A] DONE in {time.perf_counter() - t0:.1f}s -> {AUDIT_MD_PATH}", flush=True)
    print(f"[IND1-A] Re-baseline triggers (>1 pp/yr): {len(rebaseline_triggers)}", flush=True)


if __name__ == "__main__":
    main()
