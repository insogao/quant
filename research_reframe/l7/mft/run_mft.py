"""L7 S6 (`l7/mft`) runner: MF-guided intraday execution for Module B.

Follows `D:\\quant\\research_reframe\\l7\\mft\\PREREG.md` strictly:
- Phase 1 (`--prep-only`): freeze exact B primary (`R0`) order schedule (Full & ex-BSE) via
  `common.ledger.run_loser_exit_ledger`, extract exact 5m fill-bar VWAPs & market drift,
  and export OOS per-tau cross-sectional percentile ranks (`LGBM-owngroup` primary, `MF-owngroup` secondary).
- Phase 2 (`--eval-only`): run `R0`, `R-fix(tau)` (6 rules; ex-ante best = `R-fix(10:00)`),
  `R-MF (LGBM-owngroup)` & `R-MF (MF-owngroup)` in Full and ex-BSE lenses, `R-rand` (`B = 500 >= 200` reps),
  paired stationary bootstraps (`block=20, B=10,000`), write `REPORT.md`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import argparse
import datetime as dt
import gc
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import LoserExitPolicy, prepare_market, run_loser_exit_ledger
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom
from research_reframe.common.stats import paired_stationary_bootstrap_mean_diff
from research_reframe.l7.mf.data_build import TAU_LABELS
from research_reframe.l7.mft.data_export import (
    MFT_DIR,
    RESULTS_DIR,
    export_or_load_oos_tau_ranks,
    extract_or_load_fill_bars,
)
from research_reframe.l7.mft.sim import (
    N_TAU,
    extract_r0_order_schedule,
    replay_b_orders_intraday,
    resolve_random_tau_with_fallback,
    select_tau_for_order,
)

PREREG_PATH = MFT_DIR / "PREREG.md"
REPORT_PATH = MFT_DIR / "REPORT.md"
R0_ORDERS_FULL_PATH = RESULTS_DIR / "r0_trades_full.parquet"
R0_ORDERS_EXBSE_PATH = RESULTS_DIR / "r0_trades_exbse.parquet"

N_RAND_REPS = 500
N_BOOT = 10_000
MEAN_BLOCK = 20.0
SEED_RAND = 2026120511
SEED_BOOT = 2026120521


def _get_b_base_schedules() -> tuple[pd.DataFrame, pd.DataFrame, tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]], int]:
    """Run unmodified `common.ledger.run_loser_exit_ledger` (B primary: M=100, q=30%, h=5, 1M RMB)
    for Full and ex-BSE lenses to freeze exact order schedules."""
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    del panel_w
    gc.collect()

    pred_full = load_explicit_predictions().select("date", "symbol", "prediction")
    pred_exbse = pred_full.filter(~is_bse_expr("symbol"))
    assert_max_date_le_2024(pred_full, "mft_pred_full")

    pol = LoserExitPolicy(
        m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6,
        sizing_mode="equal_weight", backfill_past_m=True, costfree=False,
    )
    d_full, t_full, _ = run_loser_exit_ledger(None, pred_full, pol, prepared=prepared, record=True, max_allowed_date=MAX_ALLOWED_DATE)
    d_exbse, t_exbse, _ = run_loser_exit_ledger(None, pred_exbse, pol, prepared=prepared, record=True, max_allowed_date=MAX_ALLOWED_DATE)

    dates_idx = prepared[0]
    first_idx = int(dates_idx.get_indexer([pd.Timestamp(d_full["date"].iloc[0])])[0])

    # Save exact R0 trade schedules + verify replay equivalence bit-for-bit!
    pl.from_pandas(t_full[["event", "date", "symbol"]]).write_parquet(R0_ORDERS_FULL_PATH, compression="zstd")
    pl.from_pandas(t_exbse[["event", "date", "symbol"]]).write_parquet(R0_ORDERS_EXBSE_PATH, compression="zstd")

    sched_f = extract_r0_order_schedule(t_full, dates_idx, prepared[1])
    rep_chk = replay_b_orders_intraday(dates_idx, prepared[1], prepared[2], first_idx, sched_f, {}, capital=1e6, m_target=100)
    max_err = float(np.max(np.abs(rep_chk["daily_df"]["nav"].to_numpy() - d_full["nav"].to_numpy())))
    assert max_err < 1e-5, f"R0 replay check failed! max_err={max_err}"
    print(f"[MFT Base R0] Verified exact R0 replay vs run_loser_exit_ledger: max |NAV diff| = {max_err:.2e}", flush=True)
    return t_full, t_exbse, prepared, first_idx


def prep_mft_data(*, force_rebuild: bool = False) -> None:
    """Phase 1: build R0 order schedules, extract 5m fill bars, and export OOS per-tau ranks."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_full, t_exbse, _, _ = _get_b_base_schedules()
    ord_f = pl.from_pandas(t_full.loc[t_full["event"].isin(["buy", "sell"]), ["date", "symbol"]]).with_columns(pl.col("date").cast(pl.Date))
    ord_e = pl.from_pandas(t_exbse.loc[t_exbse["event"].isin(["buy", "sell"]), ["date", "symbol"]]).with_columns(pl.col("date").cast(pl.Date))
    ord_union = pl.concat([ord_f, ord_e]).unique()
    print(f"[MFT Prep] Unique (date, symbol) in B orders (Full U ex-BSE): {len(ord_union):,}", flush=True)

    # Free ledger memory before GPU/LightGBM export
    del t_full, t_exbse, ord_f, ord_e
    gc.collect()

    extract_or_load_fill_bars(ord_union, force_rebuild=force_rebuild)
    export_or_load_oos_tau_ranks(ord_union, force_rebuild=force_rebuild)
    print("[MFT Prep] All caches ready for --eval-only.", flush=True)


def eval_mft_and_report() -> dict[str, Any]:
    """Phase 2: run R0, R-fix(tau), R-MF (LGBM-owngroup & MF-owngroup), R-rand (B=500), and write REPORT.md."""
    t0 = time.perf_counter()
    assert PREREG_PATH.exists(), f"Missing {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    t_full, t_exbse, prepared, first_idx = _get_b_base_schedules()
    dates_idx, sid, arrays = prepared
    T = len(dates_idx)
    d_to_i = {pd.Timestamp(d).date(): i for i, d in enumerate(dates_idx)}

    ord_f = pl.from_pandas(t_full.loc[t_full["event"].isin(["buy", "sell"]), ["date", "symbol"]]).with_columns(pl.col("date").cast(pl.Date))
    ord_e = pl.from_pandas(t_exbse.loc[t_exbse["event"].isin(["buy", "sell"]), ["date", "symbol"]]).with_columns(pl.col("date").cast(pl.Date))
    ord_union = pl.concat([ord_f, ord_e]).unique()

    fills_df, mkt_drift_df = extract_or_load_fill_bars(ord_union, force_rebuild=False)
    ranks_df, ic_verify = export_or_load_oos_tau_ranks(ord_union, force_rebuild=False)

    # Build fast lookup dicts: (day_i, sym_i) -> vwap[6], fill_ok[6], pct_lgbm[6], pct_mf[6]
    vwap_lut: dict[tuple[int, int], np.ndarray] = {}
    ok_lut: dict[tuple[int, int], np.ndarray] = {}
    for d_v, s_v, ti, vw, fok in fills_df.iter_rows():
        di = d_to_i.get(d_v)
        si = sid.get(s_v)
        if di is None or si is None:
            continue
        k = (di, si)
        if k not in vwap_lut:
            vwap_lut[k] = np.full(N_TAU, np.nan, dtype=np.float64)
            ok_lut[k] = np.zeros(N_TAU, dtype=bool)
        if vw is not None:
            vwap_lut[k][int(ti)] = float(vw)
        ok_lut[k][int(ti)] = bool(fok)

    pct_lgbm_lut: dict[tuple[int, int], np.ndarray] = {}
    pct_mf_lut: dict[tuple[int, int], np.ndarray] = {}
    for d_v, s_v, ti, plg, pmf in ranks_df.iter_rows():
        di = d_to_i.get(d_v)
        si = sid.get(s_v)
        if di is None or si is None:
            continue
        k = (di, si)
        if k not in pct_lgbm_lut:
            pct_lgbm_lut[k] = np.full(N_TAU, np.nan, dtype=np.float64)
            pct_mf_lut[k] = np.full(N_TAU, np.nan, dtype=np.float64)
        if plg is not None:
            pct_lgbm_lut[k][int(ti)] = float(plg)
        if pmf is not None:
            pct_mf_lut[k][int(ti)] = float(pmf)

    mkt_open_to_tau = np.zeros((T, N_TAU), dtype=np.float64)
    for d_v, ti, md in mkt_drift_df.iter_rows():
        di = d_to_i.get(d_v)
        if di is not None and md is not None:
            mkt_open_to_tau[di, int(ti)] = float(md)

    ex_ep_mask_full = np.array([not (EX_EPISODE_START <= d.date() <= EX_EPISODE_END) for d in dates_idx], dtype=bool)
    ex_ep_mask = ex_ep_mask_full[first_idx:]

    sched_full = extract_r0_order_schedule(t_full, dates_idx, sid)
    sched_exbse = extract_r0_order_schedule(t_exbse, dates_idx, sid)

    def _build_fill_map(
        sched: dict[int, dict[str, list[int]]],
        rule: str,
        *,
        fixed_tau: int = 0,
        pct_lut: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> dict[tuple[int, int, str], tuple[int, float]]:
        out_m: dict[tuple[int, int, str], tuple[int, float]] = {}
        empty_p = np.full(N_TAU, np.nan, dtype=np.float64)
        empty_ok = np.zeros(N_TAU, dtype=bool)
        for di, bucket in sched.items():
            for side in ("sell", "buy"):
                for si in bucket[side]:
                    k = (di, si)
                    ok_a = ok_lut.get(k, empty_ok)
                    vw_a = vwap_lut.get(k, empty_p)
                    pc_a = pct_lut.get(k, empty_p) if pct_lut is not None else empty_p
                    t_ch = select_tau_for_order(side, pc_a, ok_a, rule=rule, fixed_tau=fixed_tau)
                    px = float(vw_a[t_ch]) if t_ch >= 0 else float(arrays["open"][di, si])
                    out_m[(di, si, side)] = (t_ch, px)
        return out_m

    def _run_both_lenses(
        rule: str,
        *,
        fixed_tau: int = 0,
        pct_lut: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        fm_f = _build_fill_map(sched_full, rule, fixed_tau=fixed_tau, pct_lut=pct_lut)
        fm_e = _build_fill_map(sched_exbse, rule, fixed_tau=fixed_tau, pct_lut=pct_lut)
        rf = replay_b_orders_intraday(dates_idx, sid, arrays, first_idx, sched_full, fm_f, ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau)
        re = replay_b_orders_intraday(dates_idx, sid, arrays, first_idx, sched_exbse, fm_e, ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau)
        return rf, re

    # 1. Run R0, all 6 R-fix(tau), R-MF (LGBM-owngroup primary), R-MF (MF-owngroup secondary)
    print("[MFT Eval] Running R0, 6 R-fix(tau), R-MF (LGBM-owngroup), R-MF (MF-owngroup)...", flush=True)
    r0_f, r0_e = _run_both_lenses("R0")
    rfix_f: dict[int, dict[str, Any]] = {}
    rfix_e: dict[int, dict[str, Any]] = {}
    for ti in range(N_TAU):
        rfix_f[ti], rfix_e[ti] = _run_both_lenses("R-fix", fixed_tau=ti)

    rmf_lgbm_f, rmf_lgbm_e = _run_both_lenses("R-MF", pct_lut=pct_lgbm_lut)
    rmf_mf_f, rmf_mf_e = _run_both_lenses("R-MF", pct_lut=pct_mf_lut)

    # 2. Run R-rand (B = 500 >= 200 replicates) matching exact buy & sell tau distributions of R-MF
    def _eval_rand_null(
        rmf_obs: dict[str, Any],
        pct_lut: dict[tuple[int, int], np.ndarray],
        seed: int,
        label: str,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        buy_order_keys = [(di, si) for di in sorted(sched_full) for si in sched_full[di]["buy"]]
        sell_order_keys = [(di, si) for di in sorted(sched_full) for si in sched_full[di]["sell"]]
        # Use exact empirical chosen tau vector from R-MF fill map (guaranteed 1-to-1 with scheduled orders!)
        fm_rmf = _build_fill_map(sched_full, "R-MF", pct_lut=pct_lut)
        obs_bt = np.array([fm_rmf[(di, si, "buy")][0] for di, si in buy_order_keys], dtype=np.int32)
        obs_st = np.array([fm_rmf[(di, si, "sell")][0] for di, si in sell_order_keys], dtype=np.int32)

        empty_p = np.full(N_TAU, np.nan, dtype=np.float64)
        empty_ok = np.zeros(N_TAU, dtype=bool)

        rep_ex_lg = np.empty(N_RAND_REPS, dtype=np.float64)
        rep_ex_ar = np.empty(N_RAND_REPS, dtype=np.float64)
        rep_buy_pi = np.empty(N_RAND_REPS, dtype=np.float64)
        rep_sell_pi = np.empty(N_RAND_REPS, dtype=np.float64)
        rep_comb_pi = np.empty(N_RAND_REPS, dtype=np.float64)

        for r_i in range(N_RAND_REPS):
            p_bt = rng.permutation(obs_bt)
            p_st = rng.permutation(obs_st)
            fm: dict[tuple[int, int, str], tuple[int, float]] = {}
            for (di, si), tgt_t in zip(buy_order_keys, p_bt):
                k = (di, si)
                t_res = resolve_random_tau_with_fallback(int(tgt_t), ok_lut.get(k, empty_ok))
                px = float(vwap_lut.get(k, empty_p)[t_res]) if t_res >= 0 else float(arrays["open"][di, si])
                fm[(di, si, "buy")] = (t_res, px)
            for (di, si), tgt_t in zip(sell_order_keys, p_st):
                k = (di, si)
                t_res = resolve_random_tau_with_fallback(int(tgt_t), ok_lut.get(k, empty_ok))
                px = float(vwap_lut.get(k, empty_p)[t_res]) if t_res >= 0 else float(arrays["open"][di, si])
                fm[(di, si, "sell")] = (t_res, px)
            rr = replay_b_orders_intraday(dates_idx, sid, arrays, first_idx, sched_full, fm, ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau)
            r_ex = rr["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
            g_ex = np.log1p(np.maximum(r_ex, -0.999999))
            rep_ex_ar[r_i] = float(np.mean(r_ex) * 1e4)
            rep_ex_lg[r_i] = float(np.mean(g_ex) * TRADING_DAYS_PER_YEAR_CN)
            rep_buy_pi[r_i] = rr["buy_pi_ex_bp"]
            rep_sell_pi[r_i] = rr["sell_pi_ex_bp"]
            rep_comb_pi[r_i] = rr["comb_pi_ex_bp"]

        obs_r_ex = rmf_obs["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
        obs_ar = float(np.mean(obs_r_ex) * 1e4)
        obs_lg = float(np.mean(np.log1p(np.maximum(obs_r_ex, -0.999999))) * TRADING_DAYS_PER_YEAR_CN)
        out_n = {
            "label": label,
            "n_reps": N_RAND_REPS,
            "obs_ex_arith_bp": obs_ar,
            "rand_ex_arith_mean_bp": float(np.mean(rep_ex_ar)),
            "p_perm_arith": float((1 + np.sum(rep_ex_ar >= obs_ar)) / (N_RAND_REPS + 1)),
            "obs_ex_logg": obs_lg,
            "rand_ex_logg_mean": float(np.mean(rep_ex_lg)),
            "p_perm_logg": float((1 + np.sum(rep_ex_lg >= obs_lg)) / (N_RAND_REPS + 1)),
            "obs_buy_pi_ex_bp": rmf_obs["buy_pi_ex_bp"],
            "rand_buy_pi_mean_bp": float(np.mean(rep_buy_pi)),
            "buy_pi_over_rand_bp": float(rmf_obs["buy_pi_ex_bp"] - np.mean(rep_buy_pi)),
            "p_perm_buy_pi": float((1 + np.sum(rep_buy_pi >= rmf_obs["buy_pi_ex_bp"])) / (N_RAND_REPS + 1)),
            "obs_sell_pi_ex_bp": rmf_obs["sell_pi_ex_bp"],
            "rand_sell_pi_mean_bp": float(np.mean(rep_sell_pi)),
            "sell_pi_over_rand_bp": float(rmf_obs["sell_pi_ex_bp"] - np.mean(rep_sell_pi)),
            "p_perm_sell_pi": float((1 + np.sum(rep_sell_pi >= rmf_obs["sell_pi_ex_bp"])) / (N_RAND_REPS + 1)),
            "obs_comb_pi_ex_bp": rmf_obs["comb_pi_ex_bp"],
            "rand_comb_pi_mean_bp": float(np.mean(rep_comb_pi)),
            "comb_pi_over_rand_bp": float(rmf_obs["comb_pi_ex_bp"] - np.mean(rep_comb_pi)),
            "p_perm_comb_pi": float((1 + np.sum(rep_comb_pi >= rmf_obs["comb_pi_ex_bp"])) / (N_RAND_REPS + 1)),
        }
        print(
            f"  [R-rand {label}, B={N_RAND_REPS}] ex-ep LogG obs={obs_lg*100:+.2f}% vs rand={out_n['rand_ex_logg_mean']*100:+.2f}% "
            f"(p_perm={out_n['p_perm_logg']:.4f}); BuyPI={out_n['buy_pi_over_rand_bp']:+.2f}bp(p={out_n['p_perm_buy_pi']:.4f}), "
            f"SellPI={out_n['sell_pi_over_rand_bp']:+.2f}bp(p={out_n['p_perm_sell_pi']:.4f}), CombPI={out_n['comb_pi_over_rand_bp']:+.2f}bp(p={out_n['p_perm_comb_pi']:.4f})",
            flush=True,
        )
        return out_n

    print(f"[MFT Eval] Running R-rand controls (B={N_RAND_REPS} replicates each)...", flush=True)
    rand_lgbm = _eval_rand_null(rmf_lgbm_f, pct_lgbm_lut, SEED_RAND, "LGBM-owngroup")
    rand_mf = _eval_rand_null(rmf_mf_f, pct_mf_lut, SEED_RAND + 777, "MF-owngroup")

    # 3. Paired stationary bootstrap comparisons on ex-2024-09..11: R-MF vs R0 and vs R-fix(10:00) (ex-ante lowest mean tau)
    r_r0_ex = r0_f["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
    g_r0_ex = np.log1p(np.maximum(r_r0_ex, -0.999999))
    r_fix0_ex = rfix_f[0]["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
    g_fix0_ex = np.log1p(np.maximum(r_fix0_ex, -0.999999))

    def _paired_vs(res_f: dict[str, Any], seed_off: int) -> dict[str, Any]:
        r_ex = res_f["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask]
        g_ex = np.log1p(np.maximum(r_ex, -0.999999))
        b_ar_0 = paired_stationary_bootstrap_mean_diff(r_ex, r_r0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + seed_off)
        b_lg_0 = paired_stationary_bootstrap_mean_diff(g_ex, g_r0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + seed_off + 1)
        b_ar_f0 = paired_stationary_bootstrap_mean_diff(r_ex, r_fix0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + seed_off + 2)
        b_lg_f0 = paired_stationary_bootstrap_mean_diff(g_ex, g_fix0_ex, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_BOOT + seed_off + 3)
        return {
            "vs_r0_arith_bp": float(b_ar_0["mean_diff"] * 1e4),
            "vs_r0_arith_se_bp": float(b_ar_0["boot_se"] * 1e4),
            "vs_r0_arith_p_two": float(b_ar_0["p_two_sided"]),
            "vs_r0_logg_ann": float(b_lg_0["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
            "vs_r0_logg_p_two": float(b_lg_0["p_two_sided"]),
            "vs_fix1000_arith_bp": float(b_ar_f0["mean_diff"] * 1e4),
            "vs_fix1000_arith_se_bp": float(b_ar_f0["boot_se"] * 1e4),
            "vs_fix1000_arith_p_two": float(b_ar_f0["p_two_sided"]),
            "vs_fix1000_logg_ann": float(b_lg_f0["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
            "vs_fix1000_logg_p_two": float(b_lg_f0["p_two_sided"]),
        }

    paired_lgbm = _paired_vs(rmf_lgbm_f, 0)
    paired_mf = _paired_vs(rmf_mf_f, 10)

    # Assemble rule summary table (R0, R-fix(0..5), R-MF LGBM, R-MF MF)
    rule_rows: list[dict[str, Any]] = []
    all_arms = [
        ("R0 (t+1 Open)", r0_f, r0_e),
        *[(f"R-fix({TAU_LABELS[ti]})", rfix_f[ti], rfix_e[ti]) for ti in range(N_TAU)],
        ("R-MF (LGBM-owngroup, Primary)", rmf_lgbm_f, rmf_lgbm_e),
        ("R-MF (MF-owngroup, Secondary)", rmf_mf_f, rmf_mf_e),
    ]
    for lbl, rf, re in all_arms:
        gs_f = geometric_summary(rf["daily_df"]["return_"].to_numpy(dtype=np.float64))
        gs_ex = geometric_summary(rf["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask])
        gs_eb = geometric_summary(re["daily_df"]["return_"].to_numpy(dtype=np.float64))
        rule_rows.append(
            {
                "rule": lbl,
                "mean_tau_buy": rf["mean_tau_buy"],
                "mean_tau_sell": rf["mean_tau_sell"],
                "mean_tau_all": rf["mean_tau_all"],
                "open_fallbacks": rf["n_open_fallback_buy"] + rf["n_open_fallback_sell"],
                "buy_pi_ex_bp": rf["buy_pi_ex_bp"],
                "sell_pi_ex_bp": rf["sell_pi_ex_bp"],
                "comb_pi_ex_bp": rf["comb_pi_ex_bp"],
                "buy_pi_mktadj_ex_bp": rf["buy_pi_mktadj_ex_bp"],
                "sell_pi_mktadj_ex_bp": rf["sell_pi_mktadj_ex_bp"],
                "comb_pi_mktadj_ex_bp": rf["comb_pi_mktadj_ex_bp"],
                "full_cagr": gs_f["cagr"],
                "full_logg": gs_f["log_growth"],
                "full_mdd": gs_f["mdd"],
                "full_calmar": gs_f["calmar"],
                "exbse_cagr": gs_eb["cagr"],
                "ex_cagr": gs_ex["cagr"],
                "ex_logg": gs_ex["log_growth"],
                "ex_arith_bp": gs_ex["arith_bp_d"],
                "ex_drag_bp": gs_ex["vol_drag_bp_d"],
                "ex_mdd": gs_ex["mdd"],
                "ex_calmar": gs_ex["calmar"],
                "ex_sharpe": gs_ex["sharpe"],
                "ann_turnover": rf["ann_turnover"],
            }
        )

    # Opening three-lens + per-year returns table
    opening_rows: list[dict[str, Any]] = []
    for lbl, rf, re in (
        ("R0: B Primary (t+1 Open)", r0_f, r0_e),
        ("R-fix(10:00) Ex-Ante Best Delay", rfix_f[0], rfix_e[0]),
        ("R-MF: LGBM-owngroup (Primary)", rmf_lgbm_f, rmf_lgbm_e),
        ("R-MF: MF-owngroup (Secondary)", rmf_mf_f, rmf_mf_e),
    ):
        opening_rows.extend(summarize_three_lens_returns(rf["daily_df"], re["daily_df"], variant=lbl))

    # Verdict (descriptive / candidate-only)
    prim_rand_pass = bool(rand_lgbm["p_perm_logg"] < 0.05 or rand_lgbm["p_perm_comb_pi"] < 0.05)
    econ_pass = bool(paired_lgbm["vs_r0_logg_ann"] > 0.0 and paired_lgbm["vs_r0_logg_p_two"] < 0.05)
    if rand_lgbm["p_perm_logg"] < 0.05 and econ_pass:
        verdict = "CANDIDATE_PASS_ECON_AND_MECHANISM"
    elif prim_rand_pass:
        verdict = "CANDIDATE_MECHANISM_ONLY"
    else:
        verdict = "FAIL_DESCRIPTIVE"

    # Tau fill distribution for R-MF (LGBM-owngroup)
    bt_arr = np.asarray(rmf_lgbm_f["buy_taus"], dtype=np.int32)
    st_arr = np.asarray(rmf_lgbm_f["sell_taus"], dtype=np.int32)
    tau_dist = {
        TAU_LABELS[ti]: {"buy_frac": float(np.mean(bt_arr == ti)), "sell_frac": float(np.mean(st_arr == ti))}
        for ti in range(N_TAU)
    }
    tau_dist["open_fallback"] = {"buy_frac": float(np.mean(bt_arr < 0)), "sell_frac": float(np.mean(st_arr < 0))}

    mem = check_memory_headroom("mft_eval_finish")
    summary: dict[str, Any] = {
        "trial_family": "l7_mft",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "oos_ic_verify": ic_verify,
        "rand_lgbm": rand_lgbm,
        "rand_mf": rand_mf,
        "paired_lgbm": paired_lgbm,
        "paired_mf": paired_mf,
        "tau_dist_lgbm": tau_dist,
        "rule_table": rule_rows,
        "opening_rows": opening_rows,
        "elapsed_seconds": time.perf_counter() - t0,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "mft_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame(rule_rows).to_csv(RESULTS_DIR / "mft_rules_table.csv", index=False, encoding="utf-8-sig")
    _write_mft_report(summary)
    print(f"\n[MFT Eval DONE] verdict={verdict} in {summary['elapsed_seconds']:.1f}s (RSS={summary['peak_rss_gib']:.2f} GiB)", flush=True)
    return summary


def _write_mft_report(summary: dict[str, Any]) -> None:
    rl = summary["rand_lgbm"]
    rm = summary["rand_mf"]
    plg = summary["paired_lgbm"]
    pmf = summary["paired_mf"]
    icv = summary["oos_ic_verify"]

    lines: list[str] = [
        "# L7 S6 (`l7/mft`) — MF-Guided Intraday Execution for Module B Report",
        "",
        f"- **Verdict (Descriptive / Candidate-Only; 2022–2024 spent):** **`{summary['verdict']}`**.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/mft/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        f"- **OOS Signal Reproduction Check:** `LGBM-owngroup` 3yr daily mean RankIC = `{icv['lgbm_owngroup_3yr_ic']:.5f}` (primary); `MF-owngroup` = `{icv['mf_owngroup_3yr_ic']:.5f}` (secondary), matching `E039`.",
        f"- **Primary Test (`R-MF LGBM-owngroup` vs `R-rand`, `B = {rl['n_reps']}`, `ex-2024-09..11`):**",
        f"  - Book-level Log-Growth (`×242`): obs `{rl['obs_ex_logg']*100:+.2f}%` vs `R-rand` `{rl['rand_ex_logg_mean']*100:+.2f}%` (**`p_perm = {rl['p_perm_logg']:.4f}`**); Arith obs `{rl['obs_ex_arith_bp']:+.2f}` vs `{rl['rand_ex_arith_mean_bp']:+.2f} bp/d` (**`p_perm = {rl['p_perm_arith']:.4f}`**).",
        f"  - Mechanism-level Per-Trade Price Improvement over `R-rand` (`ex-ep`): **Buys `{rl['buy_pi_over_rand_bp']:+.2f} bp`** (`p_perm = {rl['p_perm_buy_pi']:.4f}`), **Sells `{rl['sell_pi_over_rand_bp']:+.2f} bp`** (`p_perm = {rl['p_perm_sell_pi']:.4f}`), **Combined `{rl['comb_pi_over_rand_bp']:+.2f} bp`** (`p_perm = {rl['p_perm_comb_pi']:.4f}`).",
        f"- **Secondary Economic & Delay Tests (`R-MF LGBM-owngroup`, `ex-2024-09..11`, stationary boot `block=20, B=10,000`):**",
        f"  - vs `R0 (t+1 open)`: Arith `{plg['vs_r0_arith_bp']:+.2f} bp/d` (`SE={plg['vs_r0_arith_se_bp']:.2f}`, `p_two={plg['vs_r0_arith_p_two']:.4f}`), Log-Growth `{plg['vs_r0_logg_ann']*100:+.2f}%/yr` (`p_two={plg['vs_r0_logg_p_two']:.4f}`).",
        f"  - vs `R-fix(10:00)` (ex-ante lowest mean `τ`): Arith `{plg['vs_fix1000_arith_bp']:+.2f} bp/d` (`SE={plg['vs_fix1000_arith_se_bp']:.2f}`, `p_two={plg['vs_fix1000_arith_p_two']:.4f}`), Log-Growth `{plg['vs_fix1000_logg_ann']*100:+.2f}%/yr` (`p_two={plg['vs_fix1000_logg_p_two']:.4f}`).",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (Module B Primary Orders, Exact Intraday Replay)",
        "",
        format_three_lens_returns_table(summary["opening_rows"]),
        "",
        "## 2. Primary & Secondary `R-MF` vs `R-rand` (`B = 500`) & Paired Comparisons (`ex-2024-09..11`)",
        "",
        "| Model | Book LogG vs `R-rand` (`p_perm`) | Book Arith vs `R-rand` (`p_perm`) | Buy PI vs `R-rand` (bp, `p`) | Sell PI vs `R-rand` (bp, `p`) | Combined PI vs `R-rand` (bp, `p`) | vs `R0` LogG (`p2`) | vs `R-fix(10:00)` LogG (`p2`) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        f"| **`LGBM-owngroup` (Primary)** | {(rl['obs_ex_logg']-rl['rand_ex_logg_mean'])*100:+.2f}% (**{rl['p_perm_logg']:.4f}**) | {rl['obs_ex_arith_bp']-rl['rand_ex_arith_mean_bp']:+.2f}bp/d (**{rl['p_perm_arith']:.4f}**) | {rl['buy_pi_over_rand_bp']:+.2f} ({rl['p_perm_buy_pi']:.4f}) | {rl['sell_pi_over_rand_bp']:+.2f} ({rl['p_perm_sell_pi']:.4f}) | {rl['comb_pi_over_rand_bp']:+.2f} (**{rl['p_perm_comb_pi']:.4f}**) | {plg['vs_r0_logg_ann']*100:+.2f}% ({plg['vs_r0_logg_p_two']:.4f}) | {plg['vs_fix1000_logg_ann']*100:+.2f}% ({plg['vs_fix1000_logg_p_two']:.4f}) |",
        f"| **`MF-owngroup` (Secondary)** | {(rm['obs_ex_logg']-rm['rand_ex_logg_mean'])*100:+.2f}% (**{rm['p_perm_logg']:.4f}**) | {rm['obs_ex_arith_bp']-rm['rand_ex_arith_mean_bp']:+.2f}bp/d (**{rm['p_perm_arith']:.4f}**) | {rm['buy_pi_over_rand_bp']:+.2f} ({rm['p_perm_buy_pi']:.4f}) | {rm['sell_pi_over_rand_bp']:+.2f} ({rm['p_perm_sell_pi']:.4f}) | {rm['comb_pi_over_rand_bp']:+.2f} (**{rm['p_perm_comb_pi']:.4f}**) | {pmf['vs_r0_logg_ann']*100:+.2f}% ({pmf['vs_r0_logg_p_two']:.4f}) | {pmf['vs_fix1000_logg_ann']*100:+.2f}% ({pmf['vs_fix1000_logg_p_two']:.4f}) |",
        "",
        "## 3. All Rules Comparison: Per-Trade Price Improvement (vs `t+1` Open) & Book Performance (`ex-2024-09..11`)",
        "",
        "| Rule | Mean `τ` (B/S) | Open Fallbacks | Buy PI (bp) | Sell PI (bp) | Comb PI (bp) | Mkt-Adj Buy / Sell PI (bp) | `ex-ep` CAGR | `ex-ep` LogG (×242) | `ex-ep` MDD | `ex-ep` Calmar | Full CAGR | ex-BSE CAGR |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["rule_table"]:
        mt_s = "open" if r["mean_tau_all"] < 0 else f"{r['mean_tau_buy']:.2f}/{r['mean_tau_sell']:.2f}"
        lines.append(
            f"| **{r['rule']}** | {mt_s} | {r['open_fallbacks']:,} | {r['buy_pi_ex_bp']:+.2f} | {r['sell_pi_ex_bp']:+.2f} | "
            f"{r['comb_pi_ex_bp']:+.2f} | {r['buy_pi_mktadj_ex_bp']:+.2f} / {r['sell_pi_mktadj_ex_bp']:+.2f} | "
            f"{r['ex_cagr']*100:+.2f}% | {r['ex_logg']*100:+.2f}% | {r['ex_mdd']*100:.1f}% | {r['ex_calmar']:+.2f} | "
            f"{r['full_cagr']*100:+.2f}% | {r['exbse_cagr']*100:+.2f}% |"
        )

    lines.extend([
        "",
        "## 4. `R-MF (LGBM-owngroup)` Fill-Time (`τ`) Distribution",
        "",
        "| Fill `τ` | Buy Share | Sell Share |",
        "|---|---:|---:|",
    ])
    for k_t, v_t in summary["tau_dist_lgbm"].items():
        lines.append(f"| `{k_t}` | {v_t['buy_frac']*100:.1f}% | {v_t['sell_frac']*100:.1f}% |")

    lines.extend([
        "",
        "## 5. Artifacts",
        "",
        "- [`mft_summary.json`](file:///D:/quant/research_reframe/l7/mft/results/mft_summary.json)",
        "- [`mft_rules_table.csv`](file:///D:/quant/research_reframe/l7/mft/results/mft_rules_table.csv)",
        "- [`oos_tau_ranks_b_orders.parquet`](file:///D:/quant/research_reframe/l7/mft/results/oos_tau_ranks_b_orders.parquet)",
        "- [`fill_bars_b_orders.parquet`](file:///D:/quant/research_reframe/l7/mft/results/fill_bars_b_orders.parquet)",
        f"- Eval elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--force-rebuild", action="store_true")
    args = ap.parse_args()
    if args.prep_only:
        prep_mft_data(force_rebuild=args.force_rebuild)
    elif args.eval_only:
        eval_mft_and_report()
    else:
        prep_mft_data(force_rebuild=args.force_rebuild)
        eval_mft_and_report()
