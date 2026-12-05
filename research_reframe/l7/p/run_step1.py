"""L7 Module P Step 1 runner: descriptive pattern payoff persistence (2011-2021).

Binding spec:
- D:\\quant\\research_reframe\\l7_design\\L7_DESIGN_v0.1.md (Module P pattern definitions)
- D:\\quant\\research_reframe\\l7_design\\L7_SYNTHESIS_v1.0.md (Rulings 5 and 8)
- Reviews: L7_REVIEW_opus.md and L7_REVIEW_gemini.md (Module P sections)

Hard constraints:
- Strictly <= 2021-12-31 (never reads >= 2022-01-01, >= 2025-01-01, or >= 2026-10-01).
- CPU only, process RSS <= 5.0 GiB (monitored and asserted).
- Suspended rows are NULL: never treated as zero return, no interpolation.
- Exclude B-shares; handle SW taxonomy eras (SW2003, SW2014, SW2021) without cross-era straddling.
- Log each computation to D:\\quant\\research_reframe\\research_log\\attempts.jsonl (trial_family="l7_p1").
- Never touch D:\\quant\\qmt or modify source parquet files.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ...dataset import OUT, disk_check
from ...l5.probe.data import tree_rss_gib
from .data import (
    MAX_STEP1_DATE,
    SW2014_START,
    SW2021_START,
    SW_NON_ONE_TO_ONE_CODES,
    SW_PARTIAL_SPINOFF_CODES,
    assert_step1_dates,
    load_unified_2011_2021,
)
from .patterns import (
    IND_MOM_WINDOW,
    MIN_IND_CELL_TRIGGERS,
    MIN_MKT_CELL_TRIGGERS,
    PATTERN_DESCRIPTIONS,
    PATTERN_NAMES,
    TRAILING_LAG_END,
    TRAILING_LAG_START,
    build_industry_momentum_baseline,
    build_industry_pattern_cells,
    build_market_pattern_series,
    compute_pattern_flags,
)
from .stats import (
    FWD_HAC_LAG,
    PRIMARY_HAC_LAG,
    SENS_HAC_LAG,
    daily_cross_sectional_ic_hac,
    evaluate_stop_rule,
    pooled_rank_corr_hac,
)

MAX_RSS_GIB: float = 5.0
P_DIR: Path = OUT / "l7" / "p"
RESULTS_DIR: Path = P_DIR / "results"
REPORT_PATH: Path = P_DIR / "STEP1_REPORT.md"
ATTEMPTS_PATH: Path = OUT / "research_log" / "attempts.jsonl"

ERAS: tuple[str, ...] = ("SW2003", "SW2014", "SW2021")
UNIVERSES: tuple[str, ...] = ("ex_open_limit", "all")


def _sha256_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def _check_rss(stage: str) -> float:
    rss = tree_rss_gib()
    assert rss <= MAX_RSS_GIB, f"RSS limit exceeded at {stage}: {rss:.3f} GiB > {MAX_RSS_GIB} GiB"
    return rss


def log_attempt(row: dict[str, Any], code_sha: str) -> None:
    record = {
        "trial_family": "l7_p1",
        "scope": "l7_p1",
        "experiment": "L7-P-Step1",
        "idea_id": "I019",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "val_2022_2024_access": False,
        "max_date_read": MAX_STEP1_DATE.isoformat(),
        "fits": 0,
        "code_sha256": code_sha,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def _fmt_num(x: float | None, fmt: str = "{:.4f}") -> str:
    if x is None or not math.isfinite(x):
        return "NA"
    return fmt.format(x)


def _fmt_bps(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return "NA"
    return f"{x * 1e4:+.1f}"


def compute_annual_summary(df: pl.DataFrame) -> pl.DataFrame:
    """Trigger counts and mean payoffs (`hold_resid5`) per pattern per year (2011-2021)."""
    work = df.with_columns(pl.col("date").dt.year().alias("year"))
    rows: list[dict[str, Any]] = []
    years = sorted(work["year"].unique().to_list())
    for yr in years:
        sub = work.filter(pl.col("year") == yr)
        n_trad = int(sub.filter(pl.col("is_tradable")).height)
        n_days = int(sub["day_id"].n_unique())
        row: dict[str, Any] = {"year": int(yr), "trading_days": n_days, "tradable_stock_days": n_trad}
        for p in PATTERN_NAMES:
            p_all = sub.filter(pl.col(p))
            p_valid_all = p_all.filter(pl.col("hold_resid5").is_not_null())
            p_valid_ex = p_valid_all.filter(pl.col("ex_open_limit").fill_null(False))
            row[f"{p}_trig_raw"] = int(p_all.height)
            row[f"{p}_trig_all"] = int(p_valid_all.height)
            row[f"{p}_trig_ex"] = int(p_valid_ex.height)
            row[f"{p}_mean_payoff_ex"] = (
                float(p_valid_ex["hold_resid5"].mean()) if p_valid_ex.height > 0 else math.nan
            )
            row[f"{p}_mean_payoff_all"] = (
                float(p_valid_all["hold_resid5"].mean()) if p_valid_all.height > 0 else math.nan
            )
        rows.append(row)
    return pl.DataFrame(rows)


def _run_persistence_suite(
    df: pl.DataFrame,
    universe: str,
    code_sha: str,
) -> dict[str, Any]:
    """Compute market-level, SW-L1 industry-level, era-split, and industry-momentum persistence."""
    t0 = time.perf_counter()
    mkt_all_res: dict[str, dict[str, Any]] = {}
    mkt_daymean_res: dict[str, dict[str, Any]] = {}
    ind_all_res: dict[str, dict[str, Any]] = {}
    ind_cs_ic_res: dict[str, dict[str, Any]] = {}
    mkt_era_res: dict[str, dict[str, dict[str, Any]]] = {e: {} for e in ERAS}
    ind_era_res: dict[str, dict[str, dict[str, Any]]] = {e: {} for e in ERAS}
    ind_map_res: dict[str, dict[str, dict[str, Any]]] = {"one_to_one": {}, "non_one_to_one": {}}

    for p in PATTERN_NAMES:
        tp_start = time.perf_counter()
        # Market level
        mkt_df = build_market_pattern_series(df, p, universe=universe)
        r_m25 = pooled_rank_corr_hac(
            mkt_df["day_id"].to_numpy(),
            mkt_df["tp"].to_numpy(),
            mkt_df["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        )
        r_m6 = pooled_rank_corr_hac(
            mkt_df["day_id"].to_numpy(),
            mkt_df["tp"].to_numpy(),
            mkt_df["payoff"].to_numpy(),
            lags=FWD_HAC_LAG,
        )
        r_m30 = pooled_rank_corr_hac(
            mkt_df["day_id"].to_numpy(),
            mkt_df["tp"].to_numpy(),
            mkt_df["payoff"].to_numpy(),
            lags=SENS_HAC_LAG,
        )
        r_mdm = pooled_rank_corr_hac(
            mkt_df["day_id"].to_numpy(),
            mkt_df["tp_daymean"].to_numpy(),
            mkt_df["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        )
        mkt_all_res[p] = {
            **r_m25,
            "t_hac_6": r_m6["t_hac"],
            "p_two_6": r_m6["p_two_sided"],
            "t_hac_30": r_m30["t_hac"],
            "mean_daily_trig": float(mkt_df.filter(pl.col("payoff").is_not_null())["n_trig"].mean() or math.nan),
            "mean_trailing_trig": float(mkt_df.filter(pl.col("tp").is_not_null())["trailing_n_trig"].mean() or math.nan),
        }
        mkt_daymean_res[p] = r_mdm

        for era in ERAS:
            sub = mkt_df.filter(pl.col("sw_era") == era)
            r_e25 = pooled_rank_corr_hac(
                sub["day_id"].to_numpy(),
                sub["tp"].to_numpy(),
                sub["payoff"].to_numpy(),
                lags=PRIMARY_HAC_LAG,
            )
            r_e6 = pooled_rank_corr_hac(
                sub["day_id"].to_numpy(),
                sub["tp"].to_numpy(),
                sub["payoff"].to_numpy(),
                lags=FWD_HAC_LAG,
            )
            mkt_era_res[era][p] = {**r_e25, "t_hac_6": r_e6["t_hac"]}

        # Industry level (pattern x SW-L1 cells with >= 10 triggers, strictly within taxonomy era)
        ind_df = build_industry_pattern_cells(df, p, universe=universe)
        r_i25 = pooled_rank_corr_hac(
            ind_df["day_id"].to_numpy(),
            ind_df["tp"].to_numpy(),
            ind_df["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        )
        r_i6 = pooled_rank_corr_hac(
            ind_df["day_id"].to_numpy(),
            ind_df["tp"].to_numpy(),
            ind_df["payoff"].to_numpy(),
            lags=FWD_HAC_LAG,
        )
        r_i30 = pooled_rank_corr_hac(
            ind_df["day_id"].to_numpy(),
            ind_df["tp"].to_numpy(),
            ind_df["payoff"].to_numpy(),
            lags=SENS_HAC_LAG,
        )
        r_ics25 = daily_cross_sectional_ic_hac(ind_df, lags=PRIMARY_HAC_LAG)
        r_ics6 = daily_cross_sectional_ic_hac(ind_df, lags=FWD_HAC_LAG)

        ind_all_res[p] = {
            **r_i25,
            "t_hac_6": r_i6["t_hac"],
            "p_two_6": r_i6["p_two_sided"],
            "t_hac_30": r_i30["t_hac"],
            "n_sw_codes": int(ind_df["sw_l1"].n_unique()) if ind_df.height > 0 else 0,
            "mean_cell_trailing_trig": float(ind_df["trailing_n_trig"].mean()) if ind_df.height > 0 else math.nan,
        }
        ind_cs_ic_res[p] = {**r_ics25, "t_hac_6": r_ics6["t_hac"]}

        for era in ERAS:
            sub = ind_df.filter(pl.col("sw_era") == era)
            r_ie25 = pooled_rank_corr_hac(
                sub["day_id"].to_numpy(),
                sub["tp"].to_numpy(),
                sub["payoff"].to_numpy(),
                lags=PRIMARY_HAC_LAG,
            )
            r_ie6 = pooled_rank_corr_hac(
                sub["day_id"].to_numpy(),
                sub["tp"].to_numpy(),
                sub["payoff"].to_numpy(),
                lags=FWD_HAC_LAG,
            )
            r_ie_cs = daily_cross_sectional_ic_hac(sub, lags=PRIMARY_HAC_LAG)
            ind_era_res[era][p] = {
                **r_ie25,
                "t_hac_6": r_ie6["t_hac"],
                "cs_ic": r_ie_cs["mean_ic"],
                "cs_t_hac_25": r_ie_cs["t_hac"],
            }

        # SW2021 1-to-1 mapped vs flagged split/retired codes (Ruling 8)
        sub_1to1 = ind_df.filter(pl.col("sw_map_status") == "one_to_one")
        sub_non = ind_df.filter(pl.col("sw_map_status") != "one_to_one")
        ind_map_res["one_to_one"][p] = pooled_rank_corr_hac(
            sub_1to1["day_id"].to_numpy(),
            sub_1to1["tp"].to_numpy(),
            sub_1to1["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        )
        ind_map_res["non_one_to_one"][p] = pooled_rank_corr_hac(
            sub_non["day_id"].to_numpy(),
            sub_non["tp"].to_numpy(),
            sub_non["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        )

        # Save per-pattern series for primary universe
        if universe == "ex_open_limit":
            mkt_df.write_parquet(RESULTS_DIR / f"market_series_{p}.parquet", compression="zstd")
            ind_df.write_parquet(RESULTS_DIR / f"industry_cells_{p}.parquet", compression="zstd")

        log_attempt(
            {
                "attempt_id": f"l7_p1_{universe}_{p}",
                "status": "completed",
                "spec": {
                    "pattern": p,
                    "universe": universe,
                    "lag_window": [TRAILING_LAG_START, TRAILING_LAG_END],
                    "min_ind_cell_triggers": MIN_IND_CELL_TRIGGERS,
                    "primary_hac_lag": PRIMARY_HAC_LAG,
                    "fwd_hac_lag": FWD_HAC_LAG,
                    "window": "2011-01-04..2021-12-31",
                },
                "metrics": {
                    "market_rho": mkt_all_res[p]["rho"],
                    "market_t_hac_25": mkt_all_res[p]["t_hac"],
                    "market_t_hac_6": mkt_all_res[p]["t_hac_6"],
                    "market_n_days": mkt_all_res[p]["n_days"],
                    "industry_rho": ind_all_res[p]["rho"],
                    "industry_t_hac_25": ind_all_res[p]["t_hac"],
                    "industry_t_hac_6": ind_all_res[p]["t_hac_6"],
                    "industry_n_cells": ind_all_res[p]["n_obs"],
                    "industry_n_days": ind_all_res[p]["n_days"],
                    "industry_cs_ic": ind_cs_ic_res[p]["mean_ic"],
                    "industry_cs_t_hac_25": ind_cs_ic_res[p]["t_hac"],
                },
                "seconds": round(time.perf_counter() - tp_start, 2),
            },
            code_sha=code_sha,
        )
        _check_rss(f"{universe}_{p}")

    # Plain SW-L1 Industry Momentum Baseline (trailing 20d industry return -> next 5d industry residual return)
    tm_start = time.perf_counter()
    mom_df = build_industry_momentum_baseline(df, universe=universe)
    mom_pool25 = pooled_rank_corr_hac(
        mom_df["day_id"].to_numpy(),
        mom_df["tp"].to_numpy(),
        mom_df["payoff"].to_numpy(),
        lags=PRIMARY_HAC_LAG,
    )
    mom_pool6 = pooled_rank_corr_hac(
        mom_df["day_id"].to_numpy(),
        mom_df["tp"].to_numpy(),
        mom_df["payoff"].to_numpy(),
        lags=FWD_HAC_LAG,
    )
    mom_pool30 = pooled_rank_corr_hac(
        mom_df["day_id"].to_numpy(),
        mom_df["tp"].to_numpy(),
        mom_df["payoff"].to_numpy(),
        lags=SENS_HAC_LAG,
    )
    mom_cs25 = daily_cross_sectional_ic_hac(mom_df, lags=PRIMARY_HAC_LAG)
    mom_cs6 = daily_cross_sectional_ic_hac(mom_df, lags=FWD_HAC_LAG)

    mom_era: dict[str, dict[str, Any]] = {}
    for era in ERAS:
        sub = mom_df.filter(pl.col("sw_era") == era)
        me25 = pooled_rank_corr_hac(
            sub["day_id"].to_numpy(),
            sub["tp"].to_numpy(),
            sub["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        )
        me6 = pooled_rank_corr_hac(
            sub["day_id"].to_numpy(),
            sub["tp"].to_numpy(),
            sub["payoff"].to_numpy(),
            lags=FWD_HAC_LAG,
        )
        mecs = daily_cross_sectional_ic_hac(sub, lags=PRIMARY_HAC_LAG)
        mom_era[era] = {
            **me25,
            "t_hac_6": me6["t_hac"],
            "cs_ic": mecs["mean_ic"],
            "cs_t_hac_25": mecs["t_hac"],
        }

    mom_1to1 = mom_df.filter(pl.col("sw_map_status") == "one_to_one")
    mom_non = mom_df.filter(pl.col("sw_map_status") != "one_to_one")
    mom_map = {
        "one_to_one": pooled_rank_corr_hac(
            mom_1to1["day_id"].to_numpy(),
            mom_1to1["tp"].to_numpy(),
            mom_1to1["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        ),
        "non_one_to_one": pooled_rank_corr_hac(
            mom_non["day_id"].to_numpy(),
            mom_non["tp"].to_numpy(),
            mom_non["payoff"].to_numpy(),
            lags=PRIMARY_HAC_LAG,
        ),
    }

    if universe == "ex_open_limit":
        mom_df.write_parquet(RESULTS_DIR / "industry_momentum_baseline.parquet", compression="zstd")

    ind_mom_summary = {
        **mom_pool25,
        "t_hac_6": mom_pool6["t_hac"],
        "p_two_6": mom_pool6["p_two_sided"],
        "t_hac_30": mom_pool30["t_hac"],
        "cs_ic": mom_cs25["mean_ic"],
        "cs_t_hac_25": mom_cs25["t_hac"],
        "cs_t_hac_6": mom_cs6["t_hac"],
        "cs_n_days": mom_cs25["n_days"],
        "cs_mean_n_ind": mom_cs25["mean_n_ind"],
        "by_era": mom_era,
        "by_sw_map": mom_map,
    }

    log_attempt(
        {
            "attempt_id": f"l7_p1_{universe}_IND_MOM_20D",
            "status": "completed",
            "spec": {
                "baseline": "SW_L1_IND_MOM_20D",
                "universe": universe,
                "mom_window": IND_MOM_WINDOW,
                "primary_hac_lag": PRIMARY_HAC_LAG,
                "fwd_hac_lag": FWD_HAC_LAG,
                "window": "2011-01-04..2021-12-31",
            },
            "metrics": {
                "pooled_rho": ind_mom_summary["rho"],
                "pooled_t_hac_25": ind_mom_summary["t_hac"],
                "pooled_t_hac_6": ind_mom_summary["t_hac_6"],
                "cs_ic": ind_mom_summary["cs_ic"],
                "cs_t_hac_25": ind_mom_summary["cs_t_hac_25"],
                "cs_t_hac_6": ind_mom_summary["cs_t_hac_6"],
                "n_obs": ind_mom_summary["n_obs"],
                "n_days": ind_mom_summary["n_days"],
            },
            "seconds": round(time.perf_counter() - tm_start, 2),
        },
        code_sha=code_sha,
    )

    stop_eval_25 = evaluate_stop_rule(mkt_all_res, ind_all_res, PATTERN_NAMES)
    stop_eval_6 = evaluate_stop_rule(
        {p: {**mkt_all_res[p], "t_hac": mkt_all_res[p]["t_hac_6"]} for p in PATTERN_NAMES},
        {p: {**ind_all_res[p], "t_hac": ind_all_res[p]["t_hac_6"]} for p in PATTERN_NAMES},
        PATTERN_NAMES,
    )

    return {
        "universe": universe,
        "market": mkt_all_res,
        "market_daymean": mkt_daymean_res,
        "industry": ind_all_res,
        "industry_cs_ic": ind_cs_ic_res,
        "market_by_era": mkt_era_res,
        "industry_by_era": ind_era_res,
        "industry_by_sw_map": ind_map_res,
        "industry_momentum": ind_mom_summary,
        "stop_rule_lag25": stop_eval_25,
        "stop_rule_lag6": stop_eval_6,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def write_report(
    audit: dict[str, Any],
    annual_df: pl.DataFrame,
    results: dict[str, dict[str, Any]],
    peak_rss_gib: float,
    total_sec: float,
    code_sha: str,
) -> None:
    """Write D:\\quant\\research_reframe\\l7\\p\\STEP1_REPORT.md."""
    pri = results["ex_open_limit"]
    sec = results["all"]
    sr = pri["stop_rule_lag25"]
    sr6 = pri["stop_rule_lag6"]
    sr_all = sec["stop_rule_lag25"]

    # Determine single unambiguous headline verdict per Ruling 5
    # Pre-registered rule: CONTINUE only if >= 2 patterns show pooled rank corr > 0 with HAC t > 2.
    headline_verdict = sr["combined_verdict"]

    lines: list[str] = []
    lines.append("# L7 Module P — Step 1 Descriptive Go/No-Go Report (2011–2021)")
    lines.append("")
    lines.append(f"- **Run timestamp (UTC):** `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- **Binding spec:** `L7_DESIGN_v0.1.md` (Module P) as amended by `L7_SYNTHESIS_v1.0.md` Rulings 5, 7, 8")
    lines.append(f"- **Data window (hard-asserted):** `{audit['min_date']}` .. `{audit['max_date']}` (`{audit['n_trading_days']:,}` trading days, `{audit['n_symbols']:,}` canonical A-share symbols; **zero data `>= 2022-01-01`, `>= 2025-01-01`, or `>= 2026-10-01` read**)")
    lines.append(f"- **Compute / memory:** CPU only, `{total_sec:.1f}s`, peak RSS `{peak_rss_gib:.3f} GiB` (cap `<= 5.00 GiB`), `code_sha256={code_sha[:12]}`")
    lines.append(f"- **Pre-registered verdict (Ruling 5, primary `ex_open_limit`, overlap-covering HAC lag={PRIMARY_HAC_LAG}):** **`{headline_verdict}`** (Market level passing: `{sr['market_pass_count']}/5` `{sr['market_passing_patterns']}`; SW-L1 Industry level passing: `{sr['industry_pass_count']}/5` `{sr['industry_passing_patterns']}`; Union: `{sr['either_pass_count']}/5` `{sr['either_passing_patterns']}`)")
    lines.append("")

    # Section 1: Exact Pattern & Payoff Definitions
    lines.append("## 1. Pre-Registered Pattern, Payoff, and Lag Definitions (Frozen Before Running)")
    lines.append("")
    lines.append("All pattern triggers are evaluated strictly causally at trading day `t` close on tradable, non-suspect A-share rows (`is_tradable == True`, `suspect_action == False`). **Suspended rows have strictly NULL OHLCV, returns, and labels — never zero return, no forward-fill, no interpolation — and never trigger any pattern.**")
    lines.append("")
    lines.append("| Pattern | Status | Exact Causal Definition at Day `t` Close |")
    lines.append("|---|---|---|")
    lines.append("| **P1** | Active | **Run-up then shrink-volume pullback:** Contiguous tradable sessions `[t-5..t]` (zero halts in `t-5..t`, zero `suspect_action` in `t-4..t`); `ret_1d > 0` on `>= 2` of `{t-3, t-2, t-1}`; `ret_1d(t) < 0`; and `amount(t) < mean(amount(t-5..t-1))`. |")
    lines.append("| **P2** | Active | **5-day loser (short-term reversal):** Valid contiguous 5-day adjusted return `ret_5d(i, t) = adj_close(t)/adj_close(t-5) - 1` (all 6 sessions `t-5..t` tradable, zero `suspect_action` in `t-4..t`) in the bottom decile cross-sectionally on day `t`: `rank_asc(ret_5d) / N_valid(t) <= 0.10` (`N_valid(t) >= 100`). |")
    lines.append("| **P3** | Active | **Close at a 60-day high:** Tradable on day `t`, `suspect_action(t) == False`, at least 60 tradable observations up to and including `t` (suspensions excluded from count), and `adj_close(i, t) >= max(previous 59 tradable adj_close)`. |")
    lines.append("| **P4** | **DROPPED** | Dropped per `L7_SYNTHESIS_v1.0.md` Ruling 5 (limit-up previous day; S4 saw test-year data). |")
    lines.append("| **P5** | Active | **Gap-down open recovered by close:** Contiguous tradable sessions `t-1` and `t` (`suspect_action == False`), `overnight(i, t) = adj_open(t)/adj_close(t-1) - 1 <= -1.0%` AND `ret_1d(i, t) = adj_close(t)/adj_close(t-1) - 1 >= 0.0%`. |")
    lines.append("| **P6** | Active | **Industry leader:** Non-NULL PIT `sw_l1`, valid contiguous `ret_5d(i, t)`, within a `(date=t, sw_l1)` peer group of `>= 20` valid stocks, in top 5%: `rank_desc(ret_5d) <= ceil(0.05 * N_ind_valid)`. |")
    lines.append("| **IND_MOM_20D** | Baseline | **Plain SW-L1 industry momentum (Ruling 5):** Trailing 20-day compounded equal-weight SW-L1 industry return over `[t-19..t]` (strictly within the same SW taxonomy era, `>= 5` valid stocks/day) predicting day-`t` SW-L1 mean `hold_resid5` (`>= 5` valid stocks). |")
    lines.append("")
    lines.append("### Payoff, Embargo, and Inference Specification")
    lines.append("")
    lines.append("- **Payoff (`hold_resid5`):** Exact `dataset.py:114-120` label: `hold_exec5(i, s) = adj_open(i, s+6) / adj_open(i, s+1) - 1`, requiring all 6 forward sessions `s+1..s+6` contiguous, tradable (no suspensions), and free of `suspect_action`; `hold_resid5(i, s) = hold_exec5(i, s) - mean_j(hold_exec5(j, s))`. Computed strictly within `<= 2021-12-31` (final 6 days of 2021 have strictly NULL `hold_resid5`, zero 2022 price access).")
    lines.append("- **Execution universe:** Primary = `ex_open_limit` (excludes triggers whose `s+1` open is locked at the board or possible-5%-ST upper limit, matching `execution_v2.py` and Ruling 7; known at `s+1` open, so strictly causal for `s <= t-6`). Secondary sensitivity = `all` (unfiltered valid `hold_resid5`).")
    lines.append(f"- **Exact trailing lag (`t-{TRAILING_LAG_START}..t-{TRAILING_LAG_END}`):** For each day `t` (in market `day_id` units), `TP_k(t)` is the trigger-weighted mean `hold_resid5` of eligible pattern-`k` triggers on days `s ∈ [t-25, t-6]`. Every trigger in `[t-25, t-6]` has `label_end = s + 6 <= t`, so its payoff is 100% realised by day `t` open (verified by `test_step1_causality.py`). Minimum trailing trigger count: `{MIN_MKT_CELL_TRIGGERS}` at market level, `{MIN_IND_CELL_TRIGGERS}` at SW-L1 industry × pattern cell level.")
    lines.append(f"- **Persistence statistic & HAC lags:** Pooled Spearman rank correlation `rho` over days (OLS on standardized ranks), with calendar-indexed Newey-West (market level) / Driscoll-Kraay panel HAC (industry level, aggregating moment scores across industries within each day `t` before Bartlett-kernel autocovariances across calendar days). Primary lag `L = {PRIMARY_HAC_LAG}` covers the full 20-day trailing window + 5-day forward holding overlap; `L = {FWD_HAC_LAG}` (forward-return-only overlap) and `L = {SENS_HAC_LAG}` are reported alongside, plus daily cross-sectional mean industry Spearman IC (`CS-IC`) for industry tests.")
    lines.append("")

    # Section 2: Data Hygiene & SW Taxonomy Eras
    lines.append("## 2. Data Hygiene & SW-L1 Taxonomy Audit (2011–2021)")
    lines.append("")
    lines.append(f"- **Total symbol × calendar rows:** `{audit['n_rows_total']:,}` (`{audit['n_rows_tradable']:,}` tradable + `{audit['n_rows_suspended']:,}` explicit NULL suspended rows).")
    lines.append(f"- **Valid `hold_resid5` rows:** `{audit['n_rows_valid_hold_resid5_all']:,}` (`all`), `{audit['n_rows_valid_hold_resid5_ex_open_limit']:,}` (`ex_open_limit`, `{100.0 * audit['n_rows_valid_hold_resid5_ex_open_limit'] / audit['n_rows_valid_hold_resid5_all']:.2f}%`).")
    pan_c = audit["pan_2020_2021_cleaning"]
    lines.append(f"- **`panel.parquet` (2020–2021) cleaning:** `0` B-shares (`200/201/900`, asserted across full 2011–2021), `{pan_c['n_pre_bse_dropped']:,}` pre-2021-11-15 BSE rows dropped, `{pan_c['n_recode_dropped']:,}` re-coded duplicate rows dropped (`300114.XSHE`), `{audit['pan_2020_2021_zero_vol_converted_to_null']:,}` zero-volume placeholder bars converted to explicit NULL suspended rows.")
    lines.append(f"- **PIT SW-L1 coverage:** `{audit['sw_l1_null_tradable_rows']:,}` tradable rows (`{100.0 * audit['sw_l1_null_tradable_rows'] / audit['n_rows_tradable']:.4f}%`) have NULL PIT `sw_l1` (short post-IPO lag; excluded from P6 and industry tests, never pooled).")
    lines.append(f"- **SW-L1 taxonomy eras (Ruling 8):**")
    lines.append(f"  - `SW2003`: `2011-01-04` .. `2014-02-20` (23 active codes; 6 retired/split codes flagged: `{', '.join(sorted(c for c in SW_NON_ONE_TO_ONE_CODES if c != '210000'))}`).")
    lines.append(f"  - `SW2014`: `{SW2014_START.isoformat()}` .. `2021-07-29` (28 active codes; 27 retain 1-to-1 code identity into SW2021; `210000` retired/split on `2021-07-30`, `410000` had partial spin-off `760000`).")
    lines.append(f"  - `SW2021`: `{SW2021_START.isoformat()}` .. `2021-12-31` (31 active codes; ~5 months inside the 2011–2021 window).")
    lines.append(f"  - **Boundary isolation:** All industry-level trailing windows (`TP_{{k,g}}(t)` and `IND_MOM_20D`) are computed strictly within the same SW taxonomy era as day `t` (zero cross-boundary aggregation across `2014-02-21` or `2021-07-30`).")
    lines.append("")

    # Section 3: Annual Trigger Counts
    lines.append("## 3. Trigger Counts per Year (2011–2021)")
    lines.append("")
    lines.append("Counts below show triggers with valid `hold_resid5` on `ex_open_limit` (primary), with `all` (unfiltered valid `hold_resid5`) in parentheses.")
    lines.append("")
    lines.append("| Year | Days | Tradable Stock-Days | P1 (`ex` / `all`) | P2 (`ex` / `all`) | P3 (`ex` / `all`) | P5 (`ex` / `all`) | P6 (`ex` / `all`) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot_ex = {p: 0 for p in PATTERN_NAMES}
    tot_all = {p: 0 for p in PATTERN_NAMES}
    tot_days = 0
    tot_trad = 0
    for r in annual_df.iter_rows(named=True):
        tot_days += r["trading_days"]
        tot_trad += r["tradable_stock_days"]
        cells = []
        for p in PATTERN_NAMES:
            tot_ex[p] += r[f"{p}_trig_ex"]
            tot_all[p] += r[f"{p}_trig_all"]
            cells.append(f"{r[f'{p}_trig_ex']:,} ({r[f'{p}_trig_all']:,})")
        lines.append(f"| {r['year']} | {r['trading_days']} | {r['tradable_stock_days']:,} | " + " | ".join(cells) + " |")
    tot_cells = [f"**{tot_ex[p]:,}** ({tot_all[p]:,})" for p in PATTERN_NAMES]
    lines.append(f"| **Total** | **{tot_days:,}** | **{tot_trad:,}** | " + " | ".join(tot_cells) + " |")
    lines.append("")

    # Section 4: Payoff Mean per Pattern per Year
    lines.append("## 4. Mean Forward Payoff (`hold_resid5`, bps) per Pattern per Year (2011–2021)")
    lines.append("")
    lines.append("Values are mean `hold_resid5` in basis points (`100 bps = 1.00%`) over `ex_open_limit` triggers (`all` shown in the pooled footer).")
    lines.append("")
    lines.append("| Year | P1 (bps) | P2 (bps) | P3 (bps) | P5 (bps) | P6 (bps) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in annual_df.iter_rows(named=True):
        vals = [_fmt_bps(r[f"{p}_mean_payoff_ex"]) for p in PATTERN_NAMES]
        lines.append(f"| {r['year']} | " + " | ".join(vals) + " |")

    # Compute pooled trigger-weighted mean payoff across 2011-2021 from annual_df
    pool_ex_bps = []
    pool_all_bps = []
    for p in PATTERN_NAMES:
        num_ex = sum(
            r[f"{p}_trig_ex"] * r[f"{p}_mean_payoff_ex"]
            for r in annual_df.iter_rows(named=True)
            if r[f"{p}_trig_ex"] > 0 and math.isfinite(r[f"{p}_mean_payoff_ex"])
        )
        den_ex = sum(r[f"{p}_trig_ex"] for r in annual_df.iter_rows(named=True))
        num_all = sum(
            r[f"{p}_trig_all"] * r[f"{p}_mean_payoff_all"]
            for r in annual_df.iter_rows(named=True)
            if r[f"{p}_trig_all"] > 0 and math.isfinite(r[f"{p}_mean_payoff_all"])
        )
        den_all = sum(r[f"{p}_trig_all"] for r in annual_df.iter_rows(named=True))
        pool_ex_bps.append(f"**{_fmt_bps(num_ex / den_ex if den_ex else math.nan)}**")
        pool_all_bps.append(_fmt_bps(num_all / den_all if den_all else math.nan))
    lines.append("| **Pooled (`ex_open_limit`)** | " + " | ".join(pool_ex_bps) + " |")
    lines.append("| Pooled (`all`) | " + " | ".join(pool_all_bps) + " |")
    lines.append("")

    # Section 5: Main Persistence Table
    lines.append("## 5. Persistence Table: `TP_k(t)` (`[t-25, t-6]`) Predicting Day-`t` Payoff (2011–2021)")
    lines.append("")
    lines.append("### 5.1 Primary Universe (`ex_open_limit`)")
    lines.append("")
    lines.append("| Series | Level | Obs (Days) | Pooled Spearman `rho` | HAC `t` (`L=25`) | `p` (2-sided, `L=25`) | HAC `t` (`L=6`) | HAC `t` (`L=30`) | CS-IC (`L=25` `t`) | Gate (`rho>0 & t25>2`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for p in PATTERN_NAMES:
        m = pri["market"][p]
        passed = math.isfinite(m["rho"]) and m["rho"] > 0.0 and m["t_hac"] > 2.0
        lines.append(
            f"| **{p}** | Market | {m['n_obs']:,} ({m['n_days']:,}) | {_fmt_num(m['rho'], '{:+.4f}')} | "
            f"{_fmt_num(m['t_hac'], '{:+.2f}')} | {_fmt_num(m['p_two_sided'], '{:.4f}')} | "
            f"{_fmt_num(m['t_hac_6'], '{:+.2f}')} | {_fmt_num(m['t_hac_30'], '{:+.2f}')} | — | "
            f"{'PASS' if passed else 'FAIL'} |"
        )
    for p in PATTERN_NAMES:
        ind = pri["industry"][p]
        ics = pri["industry_cs_ic"][p]
        passed = math.isfinite(ind["rho"]) and ind["rho"] > 0.0 and ind["t_hac"] > 2.0
        cs_str = f"{_fmt_num(ics['mean_ic'], '{:+.4f}')} ({_fmt_num(ics['t_hac'], '{:+.2f}')})"
        lines.append(
            f"| **{p}** | SW-L1 Ind (`>=10` trig) | {ind['n_obs']:,} ({ind['n_days']:,}) | {_fmt_num(ind['rho'], '{:+.4f}')} | "
            f"{_fmt_num(ind['t_hac'], '{:+.2f}')} | {_fmt_num(ind['p_two_sided'], '{:.4f}')} | "
            f"{_fmt_num(ind['t_hac_6'], '{:+.2f}')} | {_fmt_num(ind['t_hac_30'], '{:+.2f}')} | {cs_str} | "
            f"{'PASS' if passed else 'FAIL'} |"
        )
    im = pri["industry_momentum"]
    im_cs = f"{_fmt_num(im['cs_ic'], '{:+.4f}')} ({_fmt_num(im['cs_t_hac_25'], '{:+.2f}')})"
    lines.append(
        f"| **IND_MOM_20D** | SW-L1 Baseline | {im['n_obs']:,} ({im['n_days']:,}) | {_fmt_num(im['rho'], '{:+.4f}')} | "
        f"{_fmt_num(im['t_hac'], '{:+.2f}')} | {_fmt_num(im['p_two_sided'], '{:.4f}')} | "
        f"{_fmt_num(im['t_hac_6'], '{:+.2f}')} | {_fmt_num(im['t_hac_30'], '{:+.2f}')} | {im_cs} | Baseline |"
    )
    lines.append("")

    # Sensitivity: Market equal-day-weighted TP_k & unfiltered `all` universe
    lines.append("### 5.2 Sensitivity Checks (`all` Universe & Market Equal-Day-Weighted `TP_k`)")
    lines.append("")
    lines.append("| Series | Market `all` `rho` (`t25` / `t6`) | Industry `all` `rho` (`t25` / `t6`) | Market `ex` Day-Weighted `TP` `rho` (`t25`) |")
    lines.append("|---|---:|---:|---:|")
    for p in PATTERN_NAMES:
        ma = sec["market"][p]
        ia = sec["industry"][p]
        mdm = pri["market_daymean"][p]
        lines.append(
            f"| **{p}** | {_fmt_num(ma['rho'], '{:+.4f}')} ({_fmt_num(ma['t_hac'], '{:+.2f}')} / {_fmt_num(ma['t_hac_6'], '{:+.2f}')}) | "
            f"{_fmt_num(ia['rho'], '{:+.4f}')} ({_fmt_num(ia['t_hac'], '{:+.2f}')} / {_fmt_num(ia['t_hac_6'], '{:+.2f}')}) | "
            f"{_fmt_num(mdm['rho'], '{:+.4f}')} ({_fmt_num(mdm['t_hac'], '{:+.2f}')}) |"
        )
    ima = sec["industry_momentum"]
    lines.append(
        f"| **IND_MOM_20D** | — | {_fmt_num(ima['rho'], '{:+.4f}')} ({_fmt_num(ima['t_hac'], '{:+.2f}')} / {_fmt_num(ima['t_hac_6'], '{:+.2f}')}) | — |"
    )
    lines.append("")

    # Section 6: By-Era Split & SW2021 Mapping Breakdown
    lines.append("## 6. By-Era Split (`SW2003`, `SW2014`, `SW2021`) & SW2021 Mapping Audit")
    lines.append("")
    lines.append("All industry statistics are reported separately for each Shenwan taxonomy era per `L7_SYNTHESIS_v1.0.md` Ruling 8 (`ex_open_limit` primary, overlap-covering HAC `L=25`).")
    lines.append("")
    lines.append("### 6.1 Market Level by Era")
    lines.append("")
    lines.append("| Pattern | `SW2003` (2011-01..2014-02) `rho` (`t25`, days) | `SW2014` (2014-02..2021-07) `rho` (`t25`, days) | `SW2021` (2021-07..2021-12) `rho` (`t25`, days) |")
    lines.append("|---|---:|---:|---:|")
    for p in PATTERN_NAMES:
        row_cells = []
        for era in ERAS:
            e = pri["market_by_era"][era][p]
            row_cells.append(f"{_fmt_num(e['rho'], '{:+.4f}')} ({_fmt_num(e['t_hac'], '{:+.2f}')}, {e['n_days']:,}d)")
        lines.append(f"| **{p}** | " + " | ".join(row_cells) + " |")
    lines.append("")

    lines.append("### 6.2 SW-L1 Industry Level by Era (Zero Cross-Era Straddling)")
    lines.append("")
    lines.append("| Series | `SW2003` `rho` (`t25`, cells/days) | `SW2014` `rho` (`t25`, cells/days) | `SW2021` `rho` (`t25`, cells/days) |")
    lines.append("|---|---:|---:|---:|")
    for p in PATTERN_NAMES:
        row_cells = []
        for era in ERAS:
            e = pri["industry_by_era"][era][p]
            row_cells.append(f"{_fmt_num(e['rho'], '{:+.4f}')} ({_fmt_num(e['t_hac'], '{:+.2f}')}, {e['n_obs']:,}/{e['n_days']:,}d)")
        lines.append(f"| **{p}** | " + " | ".join(row_cells) + " |")
    im_cells = []
    for era in ERAS:
        e = pri["industry_momentum"]["by_era"][era]
        im_cells.append(f"{_fmt_num(e['rho'], '{:+.4f}')} ({_fmt_num(e['t_hac'], '{:+.2f}')}, {e['n_obs']:,}/{e['n_days']:,}d)")
    lines.append(f"| **IND_MOM_20D** | " + " | ".join(im_cells) + " |")
    lines.append("")

    lines.append("### 6.3 SW2021 1-to-1 Mapped Codes vs Flagged Split/Retired Codes (Industry Level, `ex_open_limit`)")
    lines.append("")
    lines.append("| Series | 1-to-1 SW2021 Codes `rho` (`t25`, cells) | Flagged Split/Retired/Spinoff Codes `rho` (`t25`, cells) |")
    lines.append("|---|---:|---:|")
    for p in PATTERN_NAMES:
        a = pri["industry_by_sw_map"]["one_to_one"][p]
        b = pri["industry_by_sw_map"]["non_one_to_one"][p]
        lines.append(
            f"| **{p}** | {_fmt_num(a['rho'], '{:+.4f}')} ({_fmt_num(a['t_hac'], '{:+.2f}')}, {a['n_obs']:,}) | "
            f"{_fmt_num(b['rho'], '{:+.4f}')} ({_fmt_num(b['t_hac'], '{:+.2f}')}, {b['n_obs']:,}) |"
        )
    ma1 = pri["industry_momentum"]["by_sw_map"]["one_to_one"]
    man = pri["industry_momentum"]["by_sw_map"]["non_one_to_one"]
    lines.append(
        f"| **IND_MOM_20D** | {_fmt_num(ma1['rho'], '{:+.4f}')} ({_fmt_num(ma1['t_hac'], '{:+.2f}')}, {ma1['n_obs']:,}) | "
        f"{_fmt_num(man['rho'], '{:+.4f}')} ({_fmt_num(man['t_hac'], '{:+.2f}')}, {man['n_obs']:,}) |"
    )
    lines.append("")

    # Section 7: Verdict
    lines.append("## 7. Pre-Registered Go/No-Go Verdict (Ruling 5)")
    lines.append("")
    lines.append("- **Pre-registered stop rule (`L7_SYNTHESIS_v1.0.md` Ruling 5):** CONTINUE to Module P Step 2 **only if** at least **2** of the 5 patterns (`P1, P2, P3, P5, P6`) show pooled rank correlation `> 0` with HAC `t > 2` on 2011–2021 data.")
    lines.append(f"- **Primary (`ex_open_limit`, overlap-covering HAC `L={PRIMARY_HAC_LAG}`):**")
    lines.append(f"  - Market level: `{sr['market_pass_count']}/5` passing (`{sr['market_passing_patterns']}`) -> **{sr['market_verdict']}**")
    lines.append(f"  - SW-L1 Industry level: `{sr['industry_pass_count']}/5` passing (`{sr['industry_passing_patterns']}`) -> **{sr['industry_verdict']}**")
    lines.append(f"  - Combined (either level): `{sr['either_pass_count']}/5` passing (`{sr['either_passing_patterns']}`) -> **{sr['combined_verdict']}**")
    lines.append(f"- **Sensitivity (`ex_open_limit`, forward-only HAC `L={FWD_HAC_LAG}`):** Market `{sr6['market_pass_count']}/5` (`{sr6['market_passing_patterns']}`), Industry `{sr6['industry_pass_count']}/5` (`{sr6['industry_passing_patterns']}`) -> **{sr6['combined_verdict']}**.")
    lines.append(f"- **Sensitivity (`all` universe, HAC `L={PRIMARY_HAC_LAG}`):** Market `{sr_all['market_pass_count']}/5` (`{sr_all['market_passing_patterns']}`), Industry `{sr_all['industry_pass_count']}/5` (`{sr_all['industry_passing_patterns']}`) -> **{sr_all['combined_verdict']}**.")
    lines.append("")
    lines.append(f"### Final Decision: **{headline_verdict}**")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> dict[str, Any]:
    t_total = time.perf_counter()
    disk_check()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    code_files = [
        P_DIR / "data.py",
        P_DIR / "patterns.py",
        P_DIR / "stats.py",
        P_DIR / "run_step1.py",
    ]
    code_sha = _sha256_files(code_files)
    peak_rss = _check_rss("start")

    print("[L7-P Step 1] Loading unified 2011-2021 panel (strictly <= 2021-12-31)...", flush=True)
    panel, audit = load_unified_2011_2021()
    assert_step1_dates(panel, "runner_loaded_panel")
    peak_rss = max(peak_rss, _check_rss("after_load"))
    print(
        f"[L7-P Step 1] Loaded {audit['n_rows_total']:,} rows ({audit['min_date']}..{audit['max_date']}), "
        f"tradable={audit['n_rows_tradable']:,}, suspended={audit['n_rows_suspended']:,}, "
        f"RSS={peak_rss:.3f} GiB",
        flush=True,
    )

    log_attempt(
        {
            "attempt_id": "l7_p1_data_load_audit",
            "status": "completed",
            "spec": {"window": "2011-01-04..2021-12-31", "exclude_b_shares": True, "suspended_null": True},
            "metrics": audit,
            "seconds": round(time.perf_counter() - t_total, 2),
        },
        code_sha=code_sha,
    )

    print("[L7-P Step 1] Computing causal pattern triggers (P1, P2, P3, P5, P6; P4 dropped)...", flush=True)
    panel = compute_pattern_flags(panel)
    peak_rss = max(peak_rss, _check_rss("after_patterns"))

    annual_df = compute_annual_summary(panel)
    annual_df.write_csv(RESULTS_DIR / "annual_triggers_and_payoffs.csv")
    print("[L7-P Step 1] Annual summary saved.", flush=True)

    all_results: dict[str, dict[str, Any]] = {}
    for univ in UNIVERSES:
        print(f"[L7-P Step 1] Running persistence suite for universe={univ}...", flush=True)
        all_results[univ] = _run_persistence_suite(panel, universe=univ, code_sha=code_sha)
        peak_rss = max(peak_rss, _check_rss(f"after_{univ}"))

    del panel
    gc.collect()

    total_sec = time.perf_counter() - t_total
    summary_payload = {
        "audit": audit,
        "peak_rss_gib": round(peak_rss, 3),
        "total_sec": round(total_sec, 2),
        "code_sha256": code_sha,
        "results": all_results,
    }
    summary_path = RESULTS_DIR / "step1_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    write_report(
        audit=audit,
        annual_df=annual_df,
        results=all_results,
        peak_rss_gib=peak_rss,
        total_sec=total_sec,
        code_sha=code_sha,
    )

    verdict = all_results["ex_open_limit"]["stop_rule_lag25"]["combined_verdict"]
    log_attempt(
        {
            "attempt_id": "l7_p1_step1_verdict",
            "status": "completed",
            "spec": {
                "stop_rule": "at least 2 patterns rho > 0 and HAC t > 2",
                "primary_universe": "ex_open_limit",
                "primary_hac_lag": PRIMARY_HAC_LAG,
            },
            "metrics": {
                "verdict": verdict,
                "stop_rule_lag25": all_results["ex_open_limit"]["stop_rule_lag25"],
                "stop_rule_lag6": all_results["ex_open_limit"]["stop_rule_lag6"],
                "stop_rule_all_lag25": all_results["all"]["stop_rule_lag25"],
                "peak_rss_gib": round(peak_rss, 3),
            },
            "artifact": str(REPORT_PATH),
            "artifact_sha256": hashlib.sha256(REPORT_PATH.read_bytes()).hexdigest(),
            "seconds": round(total_sec, 2),
        },
        code_sha=code_sha,
    )

    print(f"[L7-P Step 1] DONE in {total_sec:.1f}s | peak RSS {peak_rss:.3f} GiB | VERDICT: {verdict}", flush=True)
    return summary_payload


if __name__ == "__main__":
    main()
