"""Full pre-registered runner for L7 Idea I020: Volatility-Scaled Intraday Take-Profit Limit Sell.

Hard rules enforced:
- Strictly <= 2024-12-31 (zero reads >= 2025-01-01 or >= 2026-10-01; asserted on load).
- No interpolation of missing bars or quotes.
- CPU-only; process tree RSS <= 5.0 GiB (monitored & asserted).
- `decision_v3.py` remains unmodified (SHA-256 recorded).
- `D:\\quant\\qmt` untouched.
- Logs every run to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` with `trial_family="l7_i020"`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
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
import pandas as pd
import polars as pl

from ...dataset import OUT, disk_check
from ...decision_v2 import prepare_market
from ...decision_v3 import PolicyV3, run_ledger as run_v3_ledger
from ...l5.probe.data import tree_rss_gib
from .diagnostics import (
    K_GRID,
    PERIODS,
    compute_tp_trade_diagnostics,
    evaluate_prereg_verdict,
    summarize_ledger_periods,
)
from .minute_stats import (
    MAX_ALLOWED_DATE,
    build_minute_fill_stats_cache,
    fill_stats_to_matrices,
    verify_factors_and_minute_ohlc,
)
from .tp_ledger import TPSpec, build_tp_context, run_tp_ledger
from .volatility import ESTIMATORS, WINDOWS, compute_all_volatility_matrices

PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)
FORBIDDEN_TEST_START: dt.date = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START: dt.date = dt.date(2026, 10, 1)
FOLDS: tuple[int, ...] = (2023, 2024, 2025)
MAX_RSS_GIB: float = 5.0

PANEL_PATH: Path = OUT / "data" / "panel.parquet"
IMG_PRED_DIR: Path = OUT / "l5" / "img" / "results" / "predictions"
ATTEMPTS_PATH: Path = OUT / "research_log" / "attempts.jsonl"
DECISION_V3_PATH: Path = OUT / "decision_v3.py"

I020_DIR: Path = OUT / "l7" / "i020"
RESULTS_DIR: Path = I020_DIR / "results"
CACHE_PATH: Path = RESULTS_DIR / "minute_fill_stats_2022_2024.parquet"

MARKET_COLS: list[str] = [
    "date",
    "symbol",
    "day_id",
    "open",
    "high",
    "low",
    "close",
    "factor",
    "vol20",
    "size_proxy",
    "amount",
    "prev_close",
    "suspect_action",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l7_i020",
        "scope": "l7_i020",
        "experiment": "L7-I020-TP",
        "idea_id": "I020",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "fits": 0,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def _assert_safe_dates(df: pl.DataFrame, label: str) -> None:
    max_d = df["date"].max()
    assert max_d is not None, f"{label}: empty date column"
    assert max_d < FORBIDDEN_TEST_START, f"{label}: forbidden test date {max_d}"
    assert max_d < FORBIDDEN_HOLDOUT_START, f"{label}: forbidden holdout date {max_d}"
    assert max_d <= MAX_ALLOWED_DATE, f"{label}: max date {max_d} > {MAX_ALLOWED_DATE}"


def load_market_panel() -> pl.DataFrame:
    q = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(PANEL_START_DATE)) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select(MARKET_COLS)
    )
    mkt = q.collect(engine="streaming")
    _assert_safe_dates(mkt, "market_panel")
    return mkt


def load_c1_pos_predictions() -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for f in FOLDS:
        path = IMG_PRED_DIR / f"fold{f}_POS.parquet"
        df = pl.read_parquet(path)
        _assert_safe_dates(df, f"fold{f}_POS")
        assert df["date"].dt.year().unique().to_list() == [f - 1]
        parts.append(df.select("date", "symbol", "prediction"))
    out = pl.concat(parts, how="vertical")
    _assert_safe_dates(out, "c1_pos_pooled")
    return out


def build_policies() -> dict[str, PolicyV3]:
    base = dict(
        n=50,
        structure="single",
        buffer=True,
        buffer_mult=2.0,
        execution_mode="buffer",
        costfree=False,
        buy_blocks=True,
        sell_blocks=True,
        stale_days=None,
        lots=True,
        capital=1e6,
        adjust_limit_reference=True,
        limit_mode="price_band",
        sort_sell_cashflows=True,
        last_known_cost_fallback=True,
        block_opening_limit=True,
        spread_mode="tick",
        exposure_band=0.20,
    )
    return {
        "V0": PolicyV3(**base, h=5),
        "V4": PolicyV3(**base, h=10),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    code_sha = sha256_file(Path(__file__))[:12]
    v3_sha_before = sha256_file(DECISION_V3_PATH)
    log_attempt({"stage": "start", "status": "started", "code_sha256": code_sha, "decision_v3_sha256": v3_sha_before[:16]})

    print("[1/6] Loading market panel (2020-01-02..2024-12-31) and C1_POS predictions...", flush=True)
    mkt = load_market_panel()
    pred = load_c1_pos_predictions()
    peak_rss = tree_rss_gib()
    assert peak_rss <= MAX_RSS_GIB, f"RSS {peak_rss:.3f} > {MAX_RSS_GIB}"

    print("[2/6] Verifying adjustment factors (复权因子/all.parquet) & minute OHLC (2021..2024)...", flush=True)
    verify_info = verify_factors_and_minute_ohlc(mkt)
    print(f"  Factor rows checked: {verify_info['factor_rows_checked']:,}, max_rel_diff={verify_info['factor_max_rel_diff']:.2e}", flush=True)
    for chk in verify_info["minute_ohlc_checks"]:
        print(f"  Minute OHLC {chk['year']}: matched={chk['matched_symbol_days']}, max_rel_err={chk['max_rel_ohlc_err']:.2e}", flush=True)

    print("[3/6] Preparing market arrays, causal volatility matrices, and minute fill-stats cache...", flush=True)
    prepared = prepare_market(mkt)
    ctx = build_tp_context(mkt, pred, prepared=prepared)

    # Candidate symbols (every symbol appearing in top-50 on any signal day)
    top50 = (
        pred.filter(pl.col("prediction").is_finite())
        .sort(["date", "prediction", "symbol"], descending=[False, True, False])
        .group_by("date")
        .head(50)
    )
    cand_syms = set(top50["symbol"].unique().to_list())
    del top50

    stats_df, cache_meta = build_minute_fill_stats_cache(CACHE_PATH, candidate_symbols=cand_syms, force=False)
    fill_mats = fill_stats_to_matrices(stats_df, ctx.dates, ctx.sid)
    del stats_df
    gc.collect()

    vol_mats = compute_all_volatility_matrices(ctx.a, windows=WINDOWS)
    del mkt
    gc.collect()

    rss_now = tree_rss_gib()
    peak_rss = max(peak_rss, rss_now)
    assert rss_now <= MAX_RSS_GIB, f"RSS {rss_now:.3f} > {MAX_RSS_GIB}"
    print(f"  Prepared all 8 vol matrices + 4 minute fill matrices | RSS={rss_now:.3f} GiB", flush=True)

    policies = build_policies()

    print("[4/6] Running V0 & V4 time-exit baselines and asserting exact decision_v3.py equivalence...", flush=True)
    baselines: dict[str, dict[str, Any]] = {}
    baseline_rows: list[dict[str, Any]] = []
    for vname, pol in policies.items():
        d_v3, _, s_v3 = run_v3_ledger(None, pred, pol, prepared=prepared, record=True, max_allowed_date=MAX_ALLOWED_DATE)
        d_tp, t_tp, s_tp = run_tp_ledger(ctx, pol, tp_spec=TPSpec(enabled=False, k=math.inf), record=True)
        max_rel_nav = float(np.max(np.abs(d_tp["nav"].to_numpy() - d_v3["nav"].to_numpy()) / d_v3["nav"].to_numpy()))
        assert max_rel_nav < 1e-12, f"{vname} baseline mismatch vs decision_v3: {max_rel_nav}"
        assert s_tp["trades"] == s_v3["trades"]

        per_summary = summarize_ledger_periods(d_tp, capital=pol.capital)
        baselines[vname] = {
            "periods": per_summary,
            "stats": s_tp,
            "max_rel_nav_diff_vs_v3": max_rel_nav,
        }
        d_tp.to_parquet(RESULTS_DIR / f"baseline_{vname}_daily.parquet", index=False, compression="zstd")
        row: dict[str, Any] = {
            "variant": vname,
            "h": pol.h,
            "trades": s_tp["trades"],
            "closed_trades": s_tp["closed_trades"],
            "mean_hold_days": s_tp["mean_holding_sessions"],
            "buffer_retentions": s_tp["buffer_retentions"],
            "max_cash_id_err": s_tp["max_cash_identity_error"],
            "max_nav_id_err": s_tp["max_nav_identity_error"],
            "final_pnl_id_err": s_tp["final_asset_pnl_identity_error"],
            "max_rel_nav_diff_vs_v3": max_rel_nav,
        }
        for seg in PERIODS:
            for m_key in ("days", "annual_return", "max_drawdown", "sharpe", "annual_turnover", "fee_drag_ann", "mean_cash_weight", "orders", "total_cost"):
                row[f"{m_key}_{seg}"] = per_summary[seg][m_key]
        baseline_rows.append(row)
        print(
            f"  Baseline {vname}: ALL Net Ann={per_summary['ALL']['annual_return']*100:+.2f}%, "
            f"2022={per_summary['2022']['annual_return']*100:+.2f}%, "
            f"2023={per_summary['2023']['annual_return']*100:+.2f}%, "
            f"2024={per_summary['2024']['annual_return']*100:+.2f}% | diff_vs_v3={max_rel_nav:.2e}",
            flush=True,
        )

    del pred
    gc.collect()

    print("[5/6] Running full 768-cell pre-registered grid (384 V0 + 384 V4)...", flush=True)
    grid_rows: list[dict[str, Any]] = []
    primary_diag_rows: list[dict[str, Any]] = []
    v4_primary_diag_rows: list[dict[str, Any]] = []

    scalings = ("sqrt", "flat")
    bar_res_list = ("5m", "1m")
    fill_rules = ("conservative", "stress")
    total_cells = len(policies) * len(ESTIMATORS) * len(WINDOWS) * len(K_GRID) * len(scalings) * len(bar_res_list) * len(fill_rules)
    done = 0
    max_open_id_all = 0.0
    max_nav_id_all = 0.0
    max_pnl_id_all = 0.0
    t_grid0 = time.perf_counter()

    for vname, pol in policies.items():
        base_per = baselines[vname]["periods"]
        for est in ESTIMATORS:
            for win in WINDOWS:
                est_key = f"{est}_{win}"
                sig_mat = vol_mats[est_key]
                for scaling in scalings:
                    for bar_res in bar_res_list:
                        for fill_rule in fill_rules:
                            for k_val in K_GRID:
                                spec = TPSpec(
                                    enabled=True,
                                    estimator=est,
                                    window=win,
                                    k=k_val,
                                    scaling=scaling,
                                    bar_res=bar_res,
                                    fill_rule=fill_rule,
                                )
                                daily_df, trades_df, st = run_tp_ledger(
                                    ctx,
                                    pol,
                                    tp_spec=spec,
                                    sigma_mat=sig_mat,
                                    fill_mats=fill_mats,
                                    record=True,
                                )
                                per = summarize_ledger_periods(daily_df, capital=pol.capital)
                                diag = compute_tp_trade_diagnostics(ctx, pol, trades_df)

                                max_open_id_all = max(max_open_id_all, float(st["max_cash_identity_error"]))
                                max_nav_id_all = max(max_nav_id_all, float(st["max_nav_identity_error"]))
                                max_pnl_id_all = max(max_pnl_id_all, abs(float(st["final_asset_pnl_identity_error"])))

                                row = {
                                    "variant": vname,
                                    "estimator": est,
                                    "window": win,
                                    "estimator_key": est_key,
                                    "k": k_val,
                                    "scaling": scaling,
                                    "bar_res": bar_res,
                                    "fill_rule": fill_rule,
                                    "trades": int(st["trades"]),
                                    "closed_trades": int(st["closed_trades"]),
                                    "tp_fills": int(st["tp_fills"]),
                                    "tp_blocked_uplimit": int(st["tp_blocked_uplimit"]),
                                    "tp_missing_sigma": int(st["tp_missing_sigma"]),
                                    "tp_missing_minute_bar": int(st["tp_missing_minute_bar"]),
                                    "mean_hold_days": float(st["mean_holding_sessions"]),
                                    "buffer_retentions": int(st["buffer_retentions"]),
                                    "max_cash_id_err": float(st["max_cash_identity_error"]),
                                    "max_nav_id_err": float(st["max_nav_identity_error"]),
                                    "final_pnl_id_err": float(st["final_asset_pnl_identity_error"]),
                                }
                                for seg in PERIODS:
                                    p_s = per[seg]
                                    b_s = base_per[seg]
                                    d_s = diag[seg]
                                    row[f"net_ann_{seg}"] = p_s["annual_return"]
                                    row[f"delta_net_ann_{seg}"] = p_s["annual_return"] - b_s["annual_return"]
                                    row[f"net_mdd_{seg}"] = p_s["max_drawdown"]
                                    row[f"delta_net_mdd_{seg}"] = p_s["max_drawdown"] - b_s["max_drawdown"]
                                    row[f"net_sharpe_{seg}"] = p_s["sharpe"]
                                    row[f"delta_net_sharpe_{seg}"] = p_s["sharpe"] - b_s["sharpe"]
                                    row[f"ann_turnover_{seg}"] = p_s["annual_turnover"]
                                    row[f"fee_drag_ann_{seg}"] = p_s["fee_drag_ann"]
                                    row[f"mean_cash_weight_{seg}"] = p_s["mean_cash_weight"]
                                    row[f"fill_rate_{seg}"] = d_s["fill_rate"]
                                    row[f"tp_fills_{seg}"] = d_s["tp_fills"]
                                    row[f"closed_trades_{seg}"] = d_s["closed_trades"]
                                    row[f"mean_capture_sched_{seg}"] = d_s["mean_capture_vs_sched"]
                                    row[f"mean_rel_capture_sched_{seg}"] = d_s["mean_rel_capture_vs_sched"]
                                    row[f"mean_capture_H_{seg}"] = d_s["mean_capture_vs_H"]
                                    row[f"opp_cost_rate_{seg}"] = d_s["opp_cost_rate"]
                                    row[f"opp_cost_rate_H_{seg}"] = d_s["opp_cost_rate_H"]
                                    row[f"mean_cond_missed_gain_{seg}"] = d_s["mean_cond_missed_gain"]
                                    row[f"mean_tp_gross_ret_{seg}"] = d_s["mean_tp_gross_ret"]
                                    row[f"mean_tp_hold_days_{seg}"] = d_s["mean_tp_hold_days"]

                                grid_rows.append(row)

                                # Save primary curve daily trajectories and detailed per-year diagnostics
                                if est_key == "parkinson_20" and scaling == "sqrt" and bar_res == "5m":
                                    if vname == "V0":
                                        daily_df.to_parquet(
                                            RESULTS_DIR / f"primary_V0_{fill_rule}_k{k_val:.2f}_daily.parquet",
                                            index=False,
                                            compression="zstd",
                                        )
                                        for seg in PERIODS:
                                            primary_diag_rows.append(
                                                {
                                                    "variant": vname,
                                                    "fill_rule": fill_rule,
                                                    "k": k_val,
                                                    "period": seg,
                                                    **per[seg],
                                                    "delta_net_ann": per[seg]["annual_return"] - base_per[seg]["annual_return"],
                                                    "delta_net_mdd": per[seg]["max_drawdown"] - base_per[seg]["max_drawdown"],
                                                    "delta_net_sharpe": per[seg]["sharpe"] - base_per[seg]["sharpe"],
                                                    **diag[seg],
                                                }
                                            )
                                    else:
                                        for seg in PERIODS:
                                            v4_primary_diag_rows.append(
                                                {
                                                    "variant": vname,
                                                    "fill_rule": fill_rule,
                                                    "k": k_val,
                                                    "period": seg,
                                                    **per[seg],
                                                    "delta_net_ann": per[seg]["annual_return"] - base_per[seg]["annual_return"],
                                                    "delta_net_mdd": per[seg]["max_drawdown"] - base_per[seg]["max_drawdown"],
                                                    "delta_net_sharpe": per[seg]["sharpe"] - base_per[seg]["sharpe"],
                                                    **diag[seg],
                                                }
                                            )

                                done += 1
                                if done % 96 == 0 or done == total_cells:
                                    rss_now = tree_rss_gib()
                                    peak_rss = max(peak_rss, rss_now)
                                    assert rss_now <= MAX_RSS_GIB, f"RSS {rss_now:.3f} > {MAX_RSS_GIB}"
                                    print(
                                        f"  Grid progress: {done}/{total_cells} ({done/total_cells*100:.0f}%) | "
                                        f"elapsed={time.perf_counter()-t_grid0:.1f}s | RSS={rss_now:.2f} GiB",
                                        flush=True,
                                    )

    grid_df = pd.DataFrame(grid_rows)
    base_df = pd.DataFrame(baseline_rows)
    prim_diag_df = pd.DataFrame(primary_diag_rows)
    v4_diag_df = pd.DataFrame(v4_primary_diag_rows)

    grid_df.to_csv(RESULTS_DIR / "grid_results.csv", index=False)
    base_df.to_csv(RESULTS_DIR / "baselines.csv", index=False)
    prim_diag_df.to_csv(RESULTS_DIR / "primary_v0_diagnostics.csv", index=False)
    v4_diag_df.to_csv(RESULTS_DIR / "secondary_v4_diagnostics.csv", index=False)

    verdict_info = evaluate_prereg_verdict(grid_df)
    v3_sha_after = sha256_file(DECISION_V3_PATH)
    assert v3_sha_before == v3_sha_after, "decision_v3.py was unexpectedly modified!"

    elapsed_total = time.perf_counter() - t0
    summary_payload = {
        "verdict": verdict_info,
        "verify_info": verify_info,
        "cache_meta": cache_meta,
        "n_grid_cells": int(len(grid_df)),
        "max_open_identity_err": max_open_id_all,
        "max_nav_identity_err": max_nav_id_all,
        "max_pnl_identity_err": max_pnl_id_all,
        "decision_v3_sha256": v3_sha_after,
        "code_sha256": code_sha,
        "elapsed_seconds": round(elapsed_total, 2),
        "peak_rss_gib": round(peak_rss, 3),
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    log_attempt(
        {
            "stage": "completed",
            "status": "completed",
            "code_sha256": code_sha,
            "decision_v3_sha256": v3_sha_after[:16],
            "n_grid_cells": int(len(grid_df)),
            "verdict": verdict_info["verdict"],
            "primary_spec": verdict_info["primary_spec"],
            "max_adj_run_joint_conservative": verdict_info["max_adj_run_joint_conservative"],
            "max_adj_run_joint_stress": verdict_info["max_adj_run_joint_stress"],
            "max_adj_run_joint_both": verdict_info["max_adj_run_joint_both"],
            "peak_rss_gib": round(peak_rss, 3),
            "elapsed_seconds": round(elapsed_total, 2),
            "max_open_identity_err": max_open_id_all,
            "max_pnl_identity_err": max_pnl_id_all,
        }
    )

    print("[6/6] Study completed!", flush=True)
    print(f"  VERDICT: {verdict_info['verdict']}", flush=True)
    print(f"  Joint 3-yr conservative max adjacent k: {verdict_info['max_adj_run_joint_conservative']} {verdict_info['k_span_joint_conservative']}", flush=True)
    print(f"  Joint 3-yr stress max adjacent k:       {verdict_info['max_adj_run_joint_stress']} {verdict_info['k_span_joint_stress']}", flush=True)
    print(f"  Elapsed: {elapsed_total:.1f}s | Peak RSS: {peak_rss:.3f} GiB", flush=True)


if __name__ == "__main__":
    main()
