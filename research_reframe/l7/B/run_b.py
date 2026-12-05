"""L7 Module B (I023 / E021): Wide hold with percentile loser exit.

Strictly follows `D:\\quant\\research_reframe\\l7_design\\L7_AB_MA_SYNTHESIS_v0.2.md` and
`D:\\quant\\research_reframe\\l7\\B\\PREREG.md`.

Primary cell (frozen): M=100, q=30%, 5-day review, 1M RMB, equal-weight entry sizing,
backfill past rank M subject to is_buy_blocked & A-share lots.
Gate (both required):
  1. Paired (B - V4) net excess over EW_univ on ex-2024-09..11 > 0 with two-sided
     stationary bootstrap (mean_block=20, B=10,000) p < 0.05; AND
  2. Primary B beats Random-Exit control (B=200 replicates) on ex-2024-09..11 net
     excess at p_perm = (1 + count) / (B + 1) < 0.05.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults()

import datetime as dt
import gc
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    POOL_WORKERS,
    REFRAME_ROOT,
    WORKER_POLARS_THREADS,
    assert_max_date_le_2024,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import (
    LoserExitPolicy,
    build_wide_fold_strata,
    ledger_o2o_returns,
    make_null_b_permuted_pred,
    prepare_market,
    run_loser_exit_ledger,
    run_preset,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import (
    cdar_95,
    newey_west_mean,
    paired_stationary_bootstrap_mean_diff,
)
from research_reframe.decision import performance

B_DIR = REFRAME_ROOT / "l7" / "B"
RESULTS_DIR = B_DIR / "results"
PREREG_PATH = B_DIR / "PREREG.md"
REPORT_PATH = B_DIR / "REPORT.md"

M_GRID: tuple[int, ...] = (50, 100, 200, 400)
Q_GRID: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50)
CAP_GRID: tuple[float, ...] = (1e6, 3e6)
PRIMARY_M: int = 100
PRIMARY_Q: float = 0.30
PRIMARY_H: int = 5
PRIMARY_CAP: float = 1e6

N_CTRL_REPS: int = 200
SEED_BOOT: int = 2026120411
SEED_RAND_EXIT: int = 2026120421
SEED_RAND_ENTRY: int = 2026120431
SEED_NULL_B_WIDE: int = 2026120441


def precompute_signals_map(
    pred: pl.DataFrame,
    sid: dict[str, int],
) -> dict[pd.Timestamp, list[int]]:
    """Build `{pd.Timestamp: [sym_id_descending_by_prediction]}` once for reuse across workers."""
    out: dict[pd.Timestamp, list[int]] = {}
    for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
        z_sorted = z.sort(["prediction", "symbol"], descending=[True, False])
        ts = pd.Timestamp(z_sorted["date"][0])
        out[ts] = [sid[s] for s in z_sorted["symbol"].to_list()]
    return out


def compute_ew_and_ceiling_o2o(
    dates: pd.DatetimeIndex,
    sid: dict[str, int],
    arrays: dict[str, np.ndarray],
    signals: dict[pd.Timestamp, list[int]],
    *,
    q_cut: float = PRIMARY_Q,
    ex_bse_mask_syms: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute aligned daily open-to-open returns (`open[t] -> open[t+1]`) for:
    - `ew_univ_o2o`: equal-weight all scored tradable names on signal day `t-1` (matches ledger o2o alignment)
    - `ew_minus_bot_q_o2o`: cost-free ceiling excluding bottom `q_cut` of scored names on signal day `t-1`
    - `ew_univ_c2c`: equal-weight close-to-close return (`close[t-1] -> close[t]`) of all scored names
    - `ew_minus_bot_q_c2c`: cost-free ceiling close-to-close return
    Aligned identically to the ledger date index `[first .. len(dates)-1]`.
    """
    adj_open = arrays["open"].astype(np.float64) * arrays["factor"].astype(np.float64)
    adj_close = arrays["close"].astype(np.float64) * arrays["factor"].astype(np.float64)
    amt = arrays["amount"].astype(np.float64)
    sus = np.nan_to_num(arrays["suspect_action"], nan=0.0) == 1.0

    T, S = adj_open.shape
    first = int(dates.get_indexer([min(signals)])[0])
    n_len = T - first

    ew_o2o = np.full(n_len, np.nan, dtype=np.float64)
    ceil_o2o = np.full(n_len, np.nan, dtype=np.float64)
    ew_c2c = np.full(n_len, np.nan, dtype=np.float64)
    ceil_c2c = np.full(n_len, np.nan, dtype=np.float64)

    for idx_out, i in enumerate(range(first, T)):
        prior = dates[i - 1] if i > first else None
        ranking = signals.get(prior, []) if prior is not None else []
        if not ranking:
            continue
        arr_r = np.asarray(ranking, dtype=np.int32)
        if ex_bse_mask_syms is not None:
            arr_r = arr_r[~ex_bse_mask_syms[arr_r]]
        if len(arr_r) == 0:
            continue
        keep_n = int(math.floor((1.0 - q_cut) * len(arr_r)))
        top_r = arr_r[: max(1, keep_n)]

        # Open-to-open return: open[i] -> open[i+1] (matching ledger_o2o_returns at index i)
        if i + 1 < T:
            valid_all = (
                np.isfinite(adj_open[i, arr_r]) & (adj_open[i, arr_r] > 0.0)
                & np.isfinite(adj_open[i + 1, arr_r]) & (adj_open[i + 1, arr_r] > 0.0)
                & (amt[i, arr_r] > 0.0) & (amt[i + 1, arr_r] > 0.0)
                & (~sus[i, arr_r]) & (~sus[i + 1, arr_r])
            )
            if np.any(valid_all):
                s_v = arr_r[valid_all]
                ew_o2o[idx_out] = float(np.mean(adj_open[i + 1, s_v] / adj_open[i, s_v] - 1.0))

            valid_top = (
                np.isfinite(adj_open[i, top_r]) & (adj_open[i, top_r] > 0.0)
                & np.isfinite(adj_open[i + 1, top_r]) & (adj_open[i + 1, top_r] > 0.0)
                & (amt[i, top_r] > 0.0) & (amt[i + 1, top_r] > 0.0)
                & (~sus[i, top_r]) & (~sus[i + 1, top_r])
            )
            if np.any(valid_top):
                s_t = top_r[valid_top]
                ceil_o2o[idx_out] = float(np.mean(adj_open[i + 1, s_t] / adj_open[i, s_t] - 1.0))

        # Close-to-close return: close[i-1] -> close[i]
        if i > 0:
            vc_all = (
                np.isfinite(adj_close[i - 1, arr_r]) & (adj_close[i - 1, arr_r] > 0.0)
                & np.isfinite(adj_close[i, arr_r]) & (adj_close[i, arr_r] > 0.0)
                & (amt[i - 1, arr_r] > 0.0) & (amt[i, arr_r] > 0.0)
                & (~sus[i - 1, arr_r]) & (~sus[i, arr_r])
            )
            if np.any(vc_all):
                s_v = arr_r[vc_all]
                ew_c2c[idx_out] = float(np.mean(adj_close[i, s_v] / adj_close[i - 1, s_v] - 1.0))

            vc_top = (
                np.isfinite(adj_close[i - 1, top_r]) & (adj_close[i - 1, top_r] > 0.0)
                & np.isfinite(adj_close[i, top_r]) & (adj_close[i, top_r] > 0.0)
                & (amt[i - 1, top_r] > 0.0) & (amt[i, top_r] > 0.0)
                & (~sus[i - 1, top_r]) & (~sus[i, top_r])
            )
            if np.any(vc_top):
                s_t = top_r[vc_top]
                ceil_c2c[idx_out] = float(np.mean(adj_close[i, s_t] / adj_close[i - 1, s_t] - 1.0))

    return {
        "ledger_dates": dates[first:],
        "ew_o2o": ew_o2o,
        "ceil_o2o": ceil_o2o,
        "ew_c2c": ew_c2c,
        "ceil_c2c": ceil_c2c,
    }


def compute_exit_event_study(
    review_log: list[dict[str, Any]],
    dates: pd.DatetimeIndex,
    sid: dict[str, int],
    arrays: dict[str, np.ndarray],
    ew_o2o_full_by_idx: np.ndarray,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
) -> dict[str, Any]:
    """Compare forward H-day excess returns (adj_open[t] -> adj_open[t+H] minus EW_univ)
    of exited vs retained holdings across primary B's review days. Strictly <= 2024-12-31."""
    adj_open = arrays["open"].astype(np.float64) * arrays["factor"].astype(np.float64)
    amt = arrays["amount"].astype(np.float64)
    sus = np.nan_to_num(arrays["suspect_action"], nan=0.0) == 1.0
    T = len(dates)
    date_to_i = {pd.Timestamp(d).normalize(): idx for idx, d in enumerate(dates)}

    # Precompute cumulative log/compound EW o2o return for horizon H
    ew_cum = np.ones(T + 1, dtype=np.float64)
    for t in range(T):
        r = ew_o2o_full_by_idx[t]
        ew_cum[t + 1] = ew_cum[t] * (1.0 + (r if np.isfinite(r) else 0.0))

    results: dict[str, Any] = {}
    for h in horizons:
        ex_means: list[float] = []
        ret_means: list[float] = []
        diffs: list[float] = []
        n_ex_tot = 0
        n_ret_tot = 0
        for rec in review_log:
            i = date_to_i.get(pd.Timestamp(rec["date"]).normalize(), -1)
            if i < 0 or i + h >= T:
                continue
            if not rec["exited_symbols"] or not rec["retained_symbols"]:
                continue
            ew_h = ew_cum[i + h] / ew_cum[i] - 1.0

            def _mean_fwd(syms: list[str]) -> tuple[float, int]:
                vals = []
                for s in syms:
                    si = sid.get(s, -1)
                    if si < 0:
                        continue
                    p0, p1 = adj_open[i, si], adj_open[i + h, si]
                    if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0 and amt[i, si] > 0 and amt[i + h, si] > 0 and not sus[i, si] and not sus[i + h, si]:
                        vals.append(p1 / p0 - 1.0 - ew_h)
                return (float(np.mean(vals)) if vals else float("nan")), len(vals)

            m_ex, cnt_ex = _mean_fwd(rec["exited_symbols"])
            m_ret, cnt_ret = _mean_fwd(rec["retained_symbols"])
            if np.isfinite(m_ex) and np.isfinite(m_ret):
                ex_means.append(m_ex)
                ret_means.append(m_ret)
                diffs.append(m_ret - m_ex)  # Positive = retained beats exited!
                n_ex_tot += cnt_ex
                n_ret_tot += cnt_ret

        lag = max(h // 5 + 1, 6)
        nw_ex = newey_west_mean(ex_means, lag=lag) if len(ex_means) >= 10 else {}
        nw_ret = newey_west_mean(ret_means, lag=lag) if len(ret_means) >= 10 else {}
        nw_diff = newey_west_mean(diffs, lag=lag) if len(diffs) >= 10 else {}
        results[f"H{h}"] = {
            "horizon": h,
            "n_reviews": len(diffs),
            "n_exited_obs": n_ex_tot,
            "n_retained_obs": n_ret_tot,
            "exited_excess_pct": float(np.mean(ex_means) * 100.0) if ex_means else np.nan,
            "exited_se_pct": float(nw_ex.get("se", np.nan) * 100.0),
            "retained_excess_pct": float(np.mean(ret_means) * 100.0) if ret_means else np.nan,
            "retained_se_pct": float(nw_ret.get("se", np.nan) * 100.0),
            "spread_retained_minus_exited_pct": float(np.mean(diffs) * 100.0) if diffs else np.nan,
            "spread_se_pct": float(nw_diff.get("se", np.nan) * 100.0),
            "spread_t": float(nw_diff.get("t", np.nan)),
            "spread_p": float(nw_diff.get("p", np.nan)),
        }
    return results


def compute_liquidity_share_per_review(
    review_log: list[dict[str, Any]],
    panel_sg: pl.DataFrame,
) -> dict[str, Any]:
    """Report mean liquidity-group (`sg0 / sg1 / sg2`) shares of primary B holdings, exits, and
    retained names per review day (contextualizing E019's 34% between-liquidity-group IC share)."""
    sg_map: dict[tuple[dt.date, str], int] = {}
    for row in panel_sg.select("date", "symbol", "size_group").drop_nulls().iter_rows():
        sg_map[(row[0], str(row[1]))] = int(row[2])

    def _shares(d: dt.date, syms: list[str]) -> tuple[float, float, float] | None:
        vals = [sg_map[(d, s)] for s in syms if (d, s) in sg_map]
        if not vals:
            return None
        n = float(len(vals))
        return (
            sum(1 for v in vals if v == 0) / n,
            sum(1 for v in vals if v == 1) / n,
            sum(1 for v in vals if v == 2) / n,
        )

    held_sh, exit_sh, ret_sh = [], [], []
    for rec in review_log:
        sd = pd.Timestamp(rec["signal_date"]).date()
        h_s = _shares(sd, rec["held_symbols_before"])
        if h_s is not None:
            held_sh.append(h_s)
        e_s = _shares(sd, rec["exited_symbols"])
        if e_s is not None:
            exit_sh.append(e_s)
        r_s = _shares(sd, rec["retained_symbols"])
        if r_s is not None:
            ret_sh.append(r_s)

    def _avg(lst: list[tuple[float, float, float]]) -> dict[str, float]:
        if not lst:
            return {"sg0": np.nan, "sg1": np.nan, "sg2": np.nan, "n_reviews": 0}
        arr = np.asarray(lst, dtype=np.float64)
        return {
            "sg0": float(arr[:, 0].mean()),
            "sg1": float(arr[:, 1].mean()),
            "sg2": float(arr[:, 2].mean()),
            "n_reviews": int(len(lst)),
        }

    return {
        "held_before_review": _avg(held_sh),
        "exited_on_review": _avg(exit_sh),
        "retained_on_review": _avg(ret_sh),
    }


# ---------------------------------------------------------------------------
# Parallel Workers (Windows spawn-safe)
# ---------------------------------------------------------------------------
_B_CTX: dict[str, Any] = {}


def _b_init(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _B_CTX.clear()
    _B_CTX.update(payload)


def _surface_worker(args: tuple[int, float, float]) -> dict[str, Any]:
    m_val, q_val, cap_val = args
    pol = LoserExitPolicy(m=m_val, h=PRIMARY_H, exit_mode="percentile", exit_q=q_val, capital=cap_val)
    d, _, st = run_loser_exit_ledger(
        None,
        None,
        pol,
        prepared=_B_CTX["prepared"],
        precomputed_signals=_B_CTX["signals"],
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
    )
    r_c2c = d["return_"].to_numpy(dtype=np.float64)
    r_o2o = ledger_o2o_returns(d)
    ex_mask = _B_CTX["ex_ep_mask"]
    ew_o2o = _B_CTX["ew_o2o"]
    p_full = performance(r_c2c)
    p_ex = performance(r_c2c[ex_mask])
    ok_full = np.isfinite(r_o2o) & np.isfinite(ew_o2o)
    ok_ex = ok_full & ex_mask
    return {
        "M": m_val,
        "q": q_val,
        "capital": cap_val,
        "full_cagr": float(p_full["annual_return"]),
        "full_sharpe": float(p_full["sharpe"]),
        "full_mdd": float(p_full["max_drawdown"]),
        "ex_cagr": float(p_ex["annual_return"]),
        "ex_sharpe": float(p_ex["sharpe"]),
        "ex_mdd": float(p_ex["max_drawdown"]),
        "full_excess_o2o_bp": float(np.mean(r_o2o[ok_full] - ew_o2o[ok_full]) * 1e4),
        "ex_excess_o2o_bp": float(np.mean(r_o2o[ok_ex] - ew_o2o[ok_ex]) * 1e4),
        "annual_turnover": float(st["annual_turnover"]),
        "weighted_rt_bps": float(st["weighted_rt_bps"]),
        "lot_skips": int(st["small_lot_buy_orders"]),
        "blocked_buy": int(st["blocked_buy"]),
        "blocked_sell": int(st["blocked_sell"]),
        "cash_drag": float(st["mean_cash_frac"]),
        "min_fee_cost_share": float(st["min_fee_cost_share"]),
        "min_fee_order_share": float(st["min_fee_order_share"]),
        "mean_positions": float(st["mean_positions"]),
        "mean_effective_n": float(st["mean_effective_n"]),
        "mean_max_weight": float(st["mean_max_weight"]),
        "max_max_weight": float(st["max_max_weight"]),
        "mean_weight_cv": float(st["mean_weight_cv"]),
    }


def _ctrl_worker(args: tuple[str, int, int]) -> dict[str, Any]:
    kind, rep_id, seed_rep = args
    rng = np.random.default_rng(seed_rep)
    pol: LoserExitPolicy = _B_CTX["primary_policy"]
    ex_mask = _B_CTX["ex_ep_mask"]
    ew_o2o = _B_CTX["ew_o2o"]

    if kind == "random_exit":
        d, _, st = run_loser_exit_ledger(
            None,
            None,
            pol,
            prepared=_B_CTX["prepared"],
            precomputed_signals=_B_CTX["signals"],
            record=False,
            max_allowed_date=MAX_ALLOWED_DATE,
            random_exit_counts=_B_CTX["exit_counts"],
            random_exit_rng=rng,
        )
    elif kind == "random_entry_loser_exit":
        d, _, st = run_loser_exit_ledger(
            None,
            None,
            pol,
            prepared=_B_CTX["prepared"],
            precomputed_signals=_B_CTX["signals"],
            record=False,
            max_allowed_date=MAX_ALLOWED_DATE,
            random_entry_rng=rng,
        )
    elif kind == "null_b_wide":
        p_perm = make_null_b_permuted_pred(_B_CTX["pred"], _B_CTX["strata_wide"], rng)
        d, _, st = run_loser_exit_ledger(
            None,
            p_perm,
            pol,
            prepared=_B_CTX["prepared"],
            record=False,
            max_allowed_date=MAX_ALLOWED_DATE,
        )
    else:
        raise ValueError(f"Unknown control kind={kind!r}")

    r_c2c = d["return_"].to_numpy(dtype=np.float64)
    r_o2o = ledger_o2o_returns(d)
    ok_full = np.isfinite(r_o2o) & np.isfinite(ew_o2o)
    ok_ex = ok_full & ex_mask
    p_full = performance(r_c2c)
    p_ex = performance(r_c2c[ex_mask])
    return {
        "kind": kind,
        "rep": rep_id,
        "full_cagr": float(p_full["annual_return"]),
        "ex_cagr": float(p_ex["annual_return"]),
        "full_sharpe": float(p_full["sharpe"]),
        "ex_sharpe": float(p_ex["sharpe"]),
        "full_excess_o2o_bp": float(np.mean(r_o2o[ok_full] - ew_o2o[ok_full]) * 1e4),
        "ex_excess_o2o_bp": float(np.mean(r_o2o[ok_ex] - ew_o2o[ok_ex]) * 1e4),
        "annual_turnover": float(st["annual_turnover"]),
        "weighted_rt_bps": float(st["weighted_rt_bps"]),
        "lot_skips": int(st["small_lot_buy_orders"]),
        "cash_drag": float(st["mean_cash_frac"]),
    }


def _fmt_pct(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%" if np.isfinite(x) else "n/a"


def _fmt_pct_u(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%" if np.isfinite(x) else "n/a"


def _fmt_f(x: float, d: int = 3, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def run_module_b() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    # 1. Load panel (<= 2024-12-31) and frozen C1_POS predictions
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_full = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=mkt_cols + ["board", "is_bse", "size_group"]),
        dt.date(2021, 11, 1),
    )
    assert_max_date_le_2024(panel_full, "module_b_panel")
    prepared = prepare_market(panel_full.select(mkt_cols))
    dates, sid, arrays = prepared
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "module_b_pred")

    signals = precompute_signals_map(pred, sid)
    pred_exbse = pred.filter(~is_bse_expr("symbol"))
    signals_exbse = precompute_signals_map(pred_exbse, sid)
    strata_wide = build_wide_fold_strata(pred, panel_full)

    # Build aligned EW_univ & EW-minus-bottom-q ceiling
    bse_sym_mask = np.array(["XBSE" in s for s in sid], dtype=bool)
    ew_full_bundle = compute_ew_and_ceiling_o2o(dates, sid, arrays, signals, q_cut=PRIMARY_Q)
    ew_exbse_bundle = compute_ew_and_ceiling_o2o(
        dates, sid, arrays, signals_exbse, q_cut=PRIMARY_Q, ex_bse_mask_syms=bse_sym_mask
    )
    ledger_dates = ew_full_bundle["ledger_dates"]
    ew_o2o = ew_full_bundle["ew_o2o"]
    ceil_o2o = ew_full_bundle["ceil_o2o"]
    ceil_c2c = ew_full_bundle["ceil_c2c"]
    ew_c2c = ew_full_bundle["ew_c2c"]

    ex_ep_mask = np.array(
        [not (EX_EPISODE_START <= pd.Timestamp(d).date() <= EX_EPISODE_END) for d in ledger_dates],
        dtype=bool,
    )

    # 2. Profile 1 Primary B run + V4 baseline + Primary B ex-BSE + No-Exit arm
    primary_policy = LoserExitPolicy(
        m=PRIMARY_M, h=PRIMARY_H, exit_mode="percentile", exit_q=PRIMARY_Q, capital=PRIMARY_CAP
    )
    t_prof = time.perf_counter()
    d_b, _, st_b = run_loser_exit_ledger(
        None,
        None,
        primary_policy,
        prepared=prepared,
        precomputed_signals=signals,
        record=True,
        max_allowed_date=MAX_ALLOWED_DATE,
        collect_review_log=True,
    )
    prof_sec = time.perf_counter() - t_prof
    print(
        f"[Module B] Profiled 1 primary run (M={PRIMARY_M}, q={PRIMARY_Q:.0%}, 1M): "
        f"{prof_sec:.2f}s, RSS={tree_rss_gib():.2f} GiB, "
        f"terminal_nav={st_b['terminal_nav']:,.0f}, mean_pos={st_b['mean_positions']:.1f}, "
        f"lot_skips={st_b['small_lot_buy_orders']}, cash_drag={st_b['mean_cash_frac']*100:.2f}%",
        flush=True,
    )

    d_b_exbse, _, st_b_exbse = run_loser_exit_ledger(
        None,
        None,
        primary_policy,
        prepared=prepared,
        precomputed_signals=signals_exbse,
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
    )
    d_v4, _, st_v4 = run_preset("V4", pred, prepared=prepared, costfree=False, record=False)
    d_v4_exbse, _, st_v4_exbse = run_preset("V4", pred, prepared=prepared, costfree=False, ex_bse=True, record=False)

    pol_noexit = LoserExitPolicy(
        m=PRIMARY_M, h=PRIMARY_H, exit_mode="no_exit", no_exit_halt_days=60, capital=PRIMARY_CAP
    )
    d_noexit, _, st_noexit = run_loser_exit_ledger(
        None,
        None,
        pol_noexit,
        prepared=prepared,
        precomputed_signals=signals,
        record=True,
        max_allowed_date=MAX_ALLOWED_DATE,
    )
    d_noexit_exbse, _, _ = run_loser_exit_ledger(
        None,
        None,
        pol_noexit,
        prepared=prepared,
        precomputed_signals=signals_exbse,
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
    )

    # Extract per-review exit counts from primary B for exact Random-Exit control
    review_log = st_b.pop("review_log")
    exit_counts = {pd.Timestamp(r["date"]).normalize(): int(r["n_selected_exits"]) for r in review_log}

    # 3. Primary Test: Paired (B - V4) net excess over EW_univ on ex-2024-09..11 (and Full cross-check)
    r_b_o2o = ledger_o2o_returns(d_b)
    r_v4_o2o = ledger_o2o_returns(d_v4)
    r_b_c2c = d_b["return_"].to_numpy(dtype=np.float64)
    r_v4_c2c = d_v4["return_"].to_numpy(dtype=np.float64)
    r_noex_o2o = ledger_o2o_returns(d_noexit)

    ok_ex = ex_ep_mask & np.isfinite(r_b_o2o) & np.isfinite(r_v4_o2o) & np.isfinite(ew_o2o)
    ok_full = np.isfinite(r_b_o2o) & np.isfinite(r_v4_o2o) & np.isfinite(ew_o2o)

    b_ex_excess_o2o = r_b_o2o[ok_ex] - ew_o2o[ok_ex]
    v4_ex_excess_o2o = r_v4_o2o[ok_ex] - ew_o2o[ok_ex]
    boot_b_vs_v4_ex_o2o = paired_stationary_bootstrap_mean_diff(
        b_ex_excess_o2o, v4_ex_excess_o2o, mean_block=20.0, n_boot=10_000, seed=SEED_BOOT
    )
    boot_b_vs_v4_full_o2o = paired_stationary_bootstrap_mean_diff(
        r_b_o2o[ok_full] - ew_o2o[ok_full], r_v4_o2o[ok_full] - ew_o2o[ok_full], mean_block=20.0, n_boot=10_000, seed=SEED_BOOT + 1
    )
    boot_b_vs_v4_ex_c2c = paired_stationary_bootstrap_mean_diff(
        r_b_c2c[ex_ep_mask], r_v4_c2c[ex_ep_mask], mean_block=20.0, n_boot=10_000, seed=SEED_BOOT + 2
    )
    obs_b_ex_excess_bp = float(np.mean(b_ex_excess_o2o) * 1e4)
    obs_b_full_excess_bp = float(np.mean(r_b_o2o[ok_full] - ew_o2o[ok_full]) * 1e4)
    obs_v4_ex_excess_bp = float(np.mean(v4_ex_excess_o2o) * 1e4)
    obs_v4_full_excess_bp = float(np.mean(r_v4_o2o[ok_full] - ew_o2o[ok_full]) * 1e4)
    obs_noex_ex_excess_bp = float(np.mean(r_noex_o2o[ok_ex] - ew_o2o[ok_ex]) * 1e4)
    obs_ceil_ex_excess_bp = float(np.mean(ceil_o2o[ok_ex] - ew_o2o[ok_ex]) * 1e4)
    obs_ceil_full_excess_bp = float(np.mean(ceil_o2o[ok_full] - ew_o2o[ok_full]) * 1e4)

    # 4. Mechanism checks: Exit-event study & liquidity-group shares per review
    first_idx = int(dates.get_indexer([min(signals)])[0])
    ew_o2o_full_aligned = np.full(len(dates), np.nan, dtype=np.float64)
    ew_o2o_full_aligned[first_idx:] = ew_o2o
    exit_event_study = compute_exit_event_study(review_log, dates, sid, arrays, ew_o2o_full_aligned)
    liq_shares = compute_liquidity_share_per_review(review_log, panel_full.select("date", "symbol", "size_group"))

    # 5. Parallel 32-cell surface + 3 x 200 controls (632 total ledger runs on 8 workers)
    workers = recommended_pool_workers(max_workers=POOL_WORKERS)
    print(f"[Module B] Launching 32-cell surface + 3x{N_CTRL_REPS} controls on {workers} workers...", flush=True)
    payload = {
        "prepared": prepared,
        "signals": signals,
        "pred": pred.select("date", "symbol", "prediction"),
        "strata_wide": strata_wide,
        "primary_policy": primary_policy,
        "exit_counts": exit_counts,
        "ex_ep_mask": ex_ep_mask,
        "ew_o2o": ew_o2o,
    }
    surf_tasks = [(m_v, q_v, c_v) for c_v in CAP_GRID for m_v in M_GRID for q_v in Q_GRID]
    ctrl_tasks = (
        [("random_exit", r, SEED_RAND_EXIT + r * 10007) for r in range(N_CTRL_REPS)]
        + [("random_entry_loser_exit", r, SEED_RAND_ENTRY + r * 10007) for r in range(N_CTRL_REPS)]
        + [("null_b_wide", r, SEED_NULL_B_WIDE + r * 10007) for r in range(N_CTRL_REPS)]
    )

    t_pool = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_b_init, initargs=(payload,)) as ex:
        surf_rows = list(ex.map(_surface_worker, surf_tasks))
        ctrl_rows = list(ex.map(_ctrl_worker, ctrl_tasks))
    print(f"[Module B] Finished 632 parallel ledger runs in {time.perf_counter() - t_pool:.1f}s.", flush=True)

    surf_df = pd.DataFrame(surf_rows)
    ctrl_df = pd.DataFrame(ctrl_rows)
    surf_df.to_csv(RESULTS_DIR / "b_surface_32.csv", index=False)
    ctrl_df.to_csv(RESULTS_DIR / "b_controls_600.csv", index=False)

    # Summarize controls: p = (1 + count) / (B + 1)
    ctrl_summary: dict[str, Any] = {}
    for kind in ("random_exit", "random_entry_loser_exit", "null_b_wide"):
        sub = ctrl_df[ctrl_df["kind"] == kind]
        n_b = len(sub)
        ex_vals = sub["ex_excess_o2o_bp"].to_numpy(dtype=np.float64)
        full_vals = sub["full_excess_o2o_bp"].to_numpy(dtype=np.float64)
        p_ex = float((1 + np.sum(ex_vals >= obs_b_ex_excess_bp)) / (n_b + 1))
        p_full = float((1 + np.sum(full_vals >= obs_b_full_excess_bp)) / (n_b + 1))
        to_mean = float(sub["annual_turnover"].mean())
        rt_mean = float(sub["weighted_rt_bps"].mean())
        to_rel = (to_mean / st_b["annual_turnover"] - 1.0) if st_b["annual_turnover"] > 0 else np.nan
        rt_rel = (rt_mean / st_b["weighted_rt_bps"] - 1.0) if st_b["weighted_rt_bps"] > 0 else np.nan
        ctrl_summary[kind] = {
            "n_reps": n_b,
            "ex_excess_bp_mean": float(np.mean(ex_vals)),
            "ex_excess_bp_sd": float(np.std(ex_vals, ddof=1)),
            "ex_excess_bp_p95": float(np.quantile(ex_vals, 0.95)),
            "full_excess_bp_mean": float(np.mean(full_vals)),
            "ex_cagr_mean": float(sub["ex_cagr"].mean()),
            "full_cagr_mean": float(sub["full_cagr"].mean()),
            "p_perm_ex": p_ex,
            "p_perm_full": p_full,
            "annual_turnover_mean": to_mean,
            "weighted_rt_bps_mean": rt_mean,
            "turnover_rel_diff_vs_B": float(to_rel),
            "rt_bps_rel_diff_vs_B": float(rt_rel),
            "turnover_within_15pct": bool(abs(to_rel) <= 0.15),
            "rt_bps_within_15pct": bool(abs(rt_rel) <= 0.15),
            "lot_skips_mean": float(sub["lot_skips"].mean()),
            "cash_drag_mean": float(sub["cash_drag"].mean()),
        }

    # 6. Three-lens + per-year returns table (Primary B, V4, No-Exit, EW-minus-bottom-q)
    ceil_df_full = pd.DataFrame({"date": ledger_dates, "return_": np.nan_to_num(ceil_c2c, nan=0.0)})
    ceil_df_exbse = pd.DataFrame({"date": ledger_dates, "return_": np.nan_to_num(ew_exbse_bundle["ceil_c2c"], nan=0.0)})
    three_lens_rows = (
        summarize_three_lens_returns(d_b, d_b_exbse, variant="Primary B (M=100, q=30%)")
        + summarize_three_lens_returns(d_v4, d_v4_exbse, variant="V4 Baseline (H10, 2N)")
        + summarize_three_lens_returns(d_noexit, d_noexit_exbse, variant="No-Exit Control (M=100)")
        + summarize_three_lens_returns(ceil_df_full, ceil_df_exbse, variant="EW-minus-bottom-30% (Ceiling)")
    )

    per_year_rows: list[dict[str, Any]] = []
    yr_arr = np.array([pd.Timestamp(d).year for d in ledger_dates], dtype=np.int32)
    for yr in (2022, 2023, 2024):
        ym = yr_arr == yr
        ok_y = ym & np.isfinite(r_b_o2o) & np.isfinite(r_v4_o2o) & np.isfinite(ew_o2o)
        per_year_rows.append(
            {
                "year": yr,
                "days": int(ym.sum()),
                "b_ret": float(np.prod(1.0 + r_b_c2c[ym]) - 1.0),
                "v4_ret": float(np.prod(1.0 + r_v4_c2c[ym]) - 1.0),
                "noexit_ret": float(np.prod(1.0 + d_noexit["return_"].to_numpy(dtype=np.float64)[ym]) - 1.0),
                "ceil_ret": float(np.prod(1.0 + np.nan_to_num(ceil_c2c[ym], nan=0.0)) - 1.0),
                "ew_ret": float(np.prod(1.0 + np.nan_to_num(ew_c2c[ym], nan=0.0)) - 1.0),
                "b_ex_bp": float(np.mean(r_b_o2o[ok_y] - ew_o2o[ok_y]) * 1e4),
                "v4_ex_bp": float(np.mean(r_v4_o2o[ok_y] - ew_o2o[ok_y]) * 1e4),
            }
        )

    # 7. Gate Evaluation (BOTH required)
    g1_beat_v4 = bool(
        boot_b_vs_v4_ex_o2o["mean_diff"] > 0.0 and boot_b_vs_v4_ex_o2o["p_two_sided"] < 0.05
    )
    g2_beat_rand_exit = bool(ctrl_summary["random_exit"]["p_perm_ex"] < 0.05)
    gate_pass = bool(g1_beat_v4 and g2_beat_rand_exit)

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("module_b_finish")

    summary: dict[str, Any] = {
        "experiment": "E021",
        "idea_id": "I023",
        "trial_family": "l7_B",
        "prereg_sha256": prereg_sha,
        "primary_policy": asdict(primary_policy),
        "primary_stats": st_b,
        "v4_stats": {
            "terminal_nav": float(st_v4["terminal_nav"]),
            "trades": int(st_v4["trades"]),
            "small_lot_buy_orders": int(st_v4["small_lot_buy_orders"]),
            "blocked_buy": int(st_v4["blocked_buy"]),
            "blocked_sell": int(st_v4["blocked_sell"]),
        },
        "no_exit_stats": st_noexit,
        "primary_test_ex_o2o": boot_b_vs_v4_ex_o2o,
        "primary_test_full_o2o": boot_b_vs_v4_full_o2o,
        "primary_test_ex_c2c": boot_b_vs_v4_ex_c2c,
        "excess_bp_summary": {
            "B_ex_bp": obs_b_ex_excess_bp,
            "B_full_bp": obs_b_full_excess_bp,
            "V4_ex_bp": obs_v4_ex_excess_bp,
            "V4_full_bp": obs_v4_full_excess_bp,
            "NoExit_ex_bp": obs_noex_ex_excess_bp,
            "Ceiling_ex_bp": obs_ceil_ex_excess_bp,
            "Ceiling_full_bp": obs_ceil_full_excess_bp,
        },
        "controls": ctrl_summary,
        "exit_event_study": exit_event_study,
        "liquidity_shares": liq_shares,
        "three_lens_rows": three_lens_rows,
        "per_year_rows": per_year_rows,
        "gate": {
            "G1_B_minus_V4_ex_pos_p_lt_0_05": g1_beat_v4,
            "G2_B_beats_random_exit_p_lt_0_05": g2_beat_rand_exit,
            "PASS_CANDIDATE": gate_pass,
        },
        "verdict": "PASS_CANDIDATE" if gate_pass else "FAIL",
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }

    (RESULTS_DIR / "b_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_b_report(summary, surf_df)
    _log_b_records(summary)
    return summary


def _write_b_report(summary: dict[str, Any], surf_df: pd.DataFrame) -> None:
    gate = summary["gate"]
    verdict = summary["verdict"]
    pt = summary["primary_test_ex_o2o"]
    pt_f = summary["primary_test_full_o2o"]
    pt_c = summary["primary_test_ex_c2c"]
    ex_s = summary["excess_bp_summary"]
    cs = summary["controls"]
    st_b = summary["primary_stats"]

    lines: list[str] = [
        "# L7 Module B (I023 / E021) — Wide Hold with Loser Exit Report",
        "",
        f"- **Verdict:** **`{verdict}`** (`2022–2024` is spent; any pass is a **candidate**, not a finding. Stock one-shot test order: Module A if A passes, else Module B if B passes, else none).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/B/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        "- **Six acknowledged selection channels:** (1) `C1_POS` selected on 2022–2024; (2) `V4` selected on 2022–2024; (3) `E019` motivated A and B; (4) B's top-N context; (5) lens choices; (6) reviewer edits in synthesis v0.2.",
        "- **Primary cell (frozen):** `M = 100, q = 30%, H = 5, 1M RMB`, equal-weight entry sizing (`NAV_open / M`), backfill past rank `M` subject to `is_buy_blocked` and A-share lots.",
        "",
        "## 1. Three-Lens & Per-Year Returns Summary",
        "",
        "### 1.1 Three-Lens Returns (`Full`, `ex-BSE`, `ex-2024-09..11`)",
        "",
        format_three_lens_returns_table(summary["three_lens_rows"]),
    ]

    lines.extend([
        "",
        "### 1.2 Per Calendar Year (`2022–2024`)",
        "",
        "| Year | Days | Primary B | V4 | No-Exit | EW-minus-bot30% | EW_univ | B Excess (bp/d o2o) | V4 Excess (bp/d o2o) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for yr in summary["per_year_rows"]:
        lines.append(
            f"| {yr['year']} | {yr['days']} | {_fmt_pct(yr['b_ret'])} | {_fmt_pct(yr['v4_ret'])} | "
            f"{_fmt_pct(yr['noexit_ret'])} | {_fmt_pct(yr['ceil_ret'])} | {_fmt_pct(yr['ew_ret'])} | "
            f"{yr['b_ex_bp']:+.2f} | {yr['v4_ex_bp']:+.2f} |"
        )

    lines.extend([
        "",
        "## 2. Primary Test & Gate Evaluation",
        "",
        "| Check | Criterion | Observed | Status |",
        "|---|---|---|---|",
        f"| **G1** | Paired `(B − V4)` net excess (`ex-2024-09..11`, o2o) `> 0`, 2-sided stationary bootstrap `p < 0.05` | `B − V4 = {pt['mean_diff']*1e4:+.2f} bp/d` (`B = {ex_s['B_ex_bp']:+.2f}`, `V4 = {ex_s['V4_ex_bp']:+.2f}`, boot SE `{pt['boot_se']*1e4:.2f}` bp/d, MDE80 `{pt['mde_80_boot']*1e4:.2f}` bp/d, 2-sided `p = {pt['p_two_sided']:.4f}`; c2c `Δ = {pt_c['mean_diff']*1e4:+.2f} bp/d, p = {pt_c['p_two_sided']:.4f}`; Full o2o `Δ = {pt_f['mean_diff']*1e4:+.2f} bp/d, p = {pt_f['p_two_sided']:.4f}`) | **{'PASS' if gate['G1_B_minus_V4_ex_pos_p_lt_0_05'] else 'FAIL'}** |",
        f"| **G2** | Primary `B` beats Random-Exit control (`B = 200`) on `ex-2024-09..11` net excess at `p_perm < 0.05` | Primary `B = {ex_s['B_ex_bp']:+.2f} bp/d` vs Random-Exit mean `{cs['random_exit']['ex_excess_bp_mean']:+.2f} bp/d` (SD `{cs['random_exit']['ex_excess_bp_sd']:.2f}`, 95th `{cs['random_exit']['ex_excess_bp_p95']:+.2f}`), `p_perm = {cs['random_exit']['p_perm_ex']:.4f}` | **{'PASS' if gate['G2_B_beats_random_exit_p_lt_0_05'] else 'FAIL'}** |",
        f"| **Gate** | **BOTH G1 & G2** | **`{verdict}`** | **{'PASS' if gate['PASS_CANDIDATE'] else 'FAIL'}** |",
        "",
        "## 3. All Five Controls (`B = 200` Stochastic Replicates, `p = (1 + count) / (B + 1)`)",
        "",
        "| Control | `ex-2024-09..11` Excess (bp/d) | Full Excess (bp/d) | `ex-2024-09..11` CAGR | Full CAGR | `p_perm` (`ex-ep` / Full) | Ann TO | RT Cost (bps) | TO / RT vs Primary B |",
        "|---|---:|---:|---:|---:|---|---:|---:|---|",
        f"| **Primary B (`M=100, q=30%`)** | {ex_s['B_ex_bp']:+.2f} | {ex_s['B_full_bp']:+.2f} | "
        f"{_fmt_pct(next(r['annual_return'] for r in summary['three_lens_rows'] if r['variant'].startswith('Primary B') and r['lens']=='ex-2024-09..11'))} | "
        f"{_fmt_pct(next(r['annual_return'] for r in summary['three_lens_rows'] if r['variant'].startswith('Primary B') and r['lens']=='Full'))} | — | "
        f"{st_b['annual_turnover']:.2f}x | {st_b['weighted_rt_bps']:.1f} | ref |",
        f"| **1. Random exit (`B=200`)** | {cs['random_exit']['ex_excess_bp_mean']:+.2f} (±{cs['random_exit']['ex_excess_bp_sd']:.2f}) | {cs['random_exit']['full_excess_bp_mean']:+.2f} | {_fmt_pct(cs['random_exit']['ex_cagr_mean'])} | {_fmt_pct(cs['random_exit']['full_cagr_mean'])} | `{cs['random_exit']['p_perm_ex']:.4f}` / `{cs['random_exit']['p_perm_full']:.4f}` | {cs['random_exit']['annual_turnover_mean']:.2f}x | {cs['random_exit']['weighted_rt_bps_mean']:.1f} | {cs['random_exit']['turnover_rel_diff_vs_B']*100:+.1f}% / {cs['random_exit']['rt_bps_rel_diff_vs_B']*100:+.1f}% |",
        f"| **2. Random entry + loser exit (`B=200`)** | {cs['random_entry_loser_exit']['ex_excess_bp_mean']:+.2f} (±{cs['random_entry_loser_exit']['ex_excess_bp_sd']:.2f}) | {cs['random_entry_loser_exit']['full_excess_bp_mean']:+.2f} | {_fmt_pct(cs['random_entry_loser_exit']['ex_cagr_mean'])} | {_fmt_pct(cs['random_entry_loser_exit']['full_cagr_mean'])} | `{cs['random_entry_loser_exit']['p_perm_ex']:.4f}` / `{cs['random_entry_loser_exit']['p_perm_full']:.4f}` | {cs['random_entry_loser_exit']['annual_turnover_mean']:.2f}x | {cs['random_entry_loser_exit']['weighted_rt_bps_mean']:.1f} | {cs['random_entry_loser_exit']['turnover_rel_diff_vs_B']*100:+.1f}% / {cs['random_entry_loser_exit']['rt_bps_rel_diff_vs_B']*100:+.1f}% |",
        f"| **3. No-exit arm (`halt>=60d` refresh)** | {ex_s['NoExit_ex_bp']:+.2f} | — | "
        f"{_fmt_pct(next(r['annual_return'] for r in summary['three_lens_rows'] if r['variant'].startswith('No-Exit') and r['lens']=='ex-2024-09..11'))} | "
        f"{_fmt_pct(next(r['annual_return'] for r in summary['three_lens_rows'] if r['variant'].startswith('No-Exit') and r['lens']=='Full'))} | deterministic | "
        f"{summary['no_exit_stats']['annual_turnover']:.2f}x | {summary['no_exit_stats']['weighted_rt_bps']:.1f} | halted>=60d exits: {summary['no_exit_stats']['halted_60d_exits']} |",
        f"| **4. Null B-wide (`B=200`, incl. `price>=50`)** | {cs['null_b_wide']['ex_excess_bp_mean']:+.2f} (±{cs['null_b_wide']['ex_excess_bp_sd']:.2f}) | {cs['null_b_wide']['full_excess_bp_mean']:+.2f} | {_fmt_pct(cs['null_b_wide']['ex_cagr_mean'])} | {_fmt_pct(cs['null_b_wide']['full_cagr_mean'])} | `{cs['null_b_wide']['p_perm_ex']:.4f}` / `{cs['null_b_wide']['p_perm_full']:.4f}` | {cs['null_b_wide']['annual_turnover_mean']:.2f}x | {cs['null_b_wide']['weighted_rt_bps_mean']:.1f} | {cs['null_b_wide']['turnover_rel_diff_vs_B']*100:+.1f}% ({'OK' if cs['null_b_wide']['turnover_within_15pct'] else 'OUT'}) / {cs['null_b_wide']['rt_bps_rel_diff_vs_B']*100:+.1f}% ({'OK' if cs['null_b_wide']['rt_bps_within_15pct'] else 'OUT'}) |",
        f"| **5. EW-minus-bottom-30% (cost-free ceiling)** | {ex_s['Ceiling_ex_bp']:+.2f} | {ex_s['Ceiling_full_bp']:+.2f} | "
        f"{_fmt_pct(next(r['annual_return'] for r in summary['three_lens_rows'] if r['variant'].startswith('EW-minus') and r['lens']=='ex-2024-09..11'))} | "
        f"{_fmt_pct(next(r['annual_return'] for r in summary['three_lens_rows'] if r['variant'].startswith('EW-minus') and r['lens']=='Full'))} | ceiling | — | 0.0 | theoretical ceiling |",
        "",
        "## 4. Mechanism Checks",
        "",
        "### 4.1 Exit-Event Study (Forward Excess over `EW_univ`, `adj_open[t] -> adj_open[t+H]`)",
        "",
        "| Horizon | Reviews | Exited Obs | Retained Obs | Exited Excess (%) | Retained Excess (%) | Spread (Retained − Exited) | HAC `t` | `p` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for hk in ("H5", "H10", "H20"):
        ev = summary["exit_event_study"][hk]
        lines.append(
            f"| **{hk}** | {ev['n_reviews']} | {ev['n_exited_obs']} | {ev['n_retained_obs']} | "
            f"{ev['exited_excess_pct']:+.3f}% (±{ev['exited_se_pct']:.3f}%) | "
            f"{ev['retained_excess_pct']:+.3f}% (±{ev['retained_se_pct']:.3f}%) | "
            f"{ev['spread_retained_minus_exited_pct']:+.3f}% (±{ev['spread_se_pct']:.3f}%) | "
            f"{ev['spread_t']:+.2f} | {ev['spread_p']:.4f} |"
        )

    ls = summary["liquidity_shares"]
    lines.extend([
        "",
        "### 4.2 Liquidity-Group Composition per Review (`sg0` low-liq / `sg1` mid / `sg2` high-liq)",
        "",
        "Contextualizing E019's finding that ~34% of `C1_POS` IC lies between liquidity groups:",
        "",
        "| Bucket | Reviews | `sg0` (Low-Liq) | `sg1` (Mid-Liq) | `sg2` (High-Liq) |",
        "|---|---:|---:|---:|---:|",
        f"| Held before review | {ls['held_before_review']['n_reviews']} | {_fmt_pct_u(ls['held_before_review']['sg0'])} | {_fmt_pct_u(ls['held_before_review']['sg1'])} | {_fmt_pct_u(ls['held_before_review']['sg2'])} |",
        f"| Retained on review | {ls['retained_on_review']['n_reviews']} | {_fmt_pct_u(ls['retained_on_review']['sg0'])} | {_fmt_pct_u(ls['retained_on_review']['sg1'])} | {_fmt_pct_u(ls['retained_on_review']['sg2'])} |",
        f"| Exited on review | {ls['exited_on_review']['n_reviews']} | {_fmt_pct_u(ls['exited_on_review']['sg0'])} | {_fmt_pct_u(ls['exited_on_review']['sg1'])} | {_fmt_pct_u(ls['exited_on_review']['sg2'])} |",
        "",
        "## 5. Full Surface (`M × q × Capital`, 32 Cells) & Friction Breakdown",
        "",
        "| Cap | M | q | Full CAGR | ex-ep CAGR | ex-ep Excess (bp/d) | Ann TO | RT (bps) | Lot Skips | Cash Drag | Min-Fee Cost Share | Min-Fee Order Share | Mean Pos | Eff N | Max Wt (Mean/Peak) | Wt CV |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for _, r in surf_df.iterrows():
        cap_s = f"{int(r['capital']//1e6)}M"
        mk = "**" if (int(r["M"]) == PRIMARY_M and abs(r["q"] - PRIMARY_Q) < 1e-9 and r["capital"] == PRIMARY_CAP) else ""
        lines.append(
            f"| {mk}{cap_s}{mk} | {mk}{int(r['M'])}{mk} | {mk}{int(round(r['q']*100))}%{mk} | "
            f"{_fmt_pct(r['full_cagr'])} | {_fmt_pct(r['ex_cagr'])} | {r['ex_excess_o2o_bp']:+.2f} | "
            f"{r['annual_turnover']:.2f}x | {r['weighted_rt_bps']:.1f} | {int(r['lot_skips'])} | "
            f"{_fmt_pct_u(r['cash_drag'])} | {_fmt_pct_u(r['min_fee_cost_share'])} | {_fmt_pct_u(r['min_fee_order_share'])} | "
            f"{r['mean_positions']:.1f} | {r['mean_effective_n']:.1f} | {_fmt_pct_u(r['mean_max_weight'])} / {_fmt_pct_u(r['max_max_weight'])} | {r['mean_weight_cv']:.2f} |"
        )

    lines.extend([
        "",
        "## 6. Artifacts",
        "",
        f"- [`b_summary.json`](file:///D:/quant/research_reframe/l7/B/results/b_summary.json)",
        f"- [`b_surface_32.csv`](file:///D:/quant/research_reframe/l7/B/results/b_surface_32.csv)",
        f"- [`b_controls_600.csv`](file:///D:/quant/research_reframe/l7/B/results/b_controls_600.csv)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_b_records(summary: dict[str, Any]) -> None:
    pt = summary["primary_test_ex_o2o"]
    cs = summary["controls"]
    verdict = summary["verdict"]
    log_attempt(
        "l7_B",
        {
            "scope": "l7_B",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": summary["prereg_sha256"],
            "b_minus_v4_ex_bp": pt["mean_diff"] * 1e4,
            "b_minus_v4_ex_p": pt["p_two_sided"],
            "b_ex_excess_bp": summary["excess_bp_summary"]["B_ex_bp"],
            "rand_exit_p_perm_ex": cs["random_exit"]["p_perm_ex"],
            "null_b_wide_p_perm_ex": cs["null_b_wide"]["p_perm_ex"],
            "null_b_wide_to_within_15pct": cs["null_b_wide"]["turnover_within_15pct"],
            "null_b_wide_rt_within_15pct": cs["null_b_wide"]["rt_bps_within_15pct"],
            "gate": summary["gate"],
        },
        experiment="E021",
        idea_id="I023",
        fits=0,
    )
    status_cn = "候补通过" if verdict == "PASS_CANDIDATE" else "已否决"
    append_idea_csv(
        "I023",
        date_str="2026-12-04",
        source="L7架构综合/E019诊断",
        category="组合构建/执行",
        content="宽持仓+尾部百分位止损退出(主单元M=100, q=30%, 5d复核, 1M RMB, 等权入场+越位补仓, 对比V4与随机退出对照)",
        status=status_cn,
    )
    append_experiment_csv(
        "E021",
        date_str="2026-12-04",
        name="L7 Module B: 宽持仓尾部退出(M=100, q=30%)与5组对照检验",
        ideas="I023",
        metric="ex-2024-09..11 paired (B-V4) net excess & Random-Exit p_perm",
        result=f"B-V4={pt['mean_diff']*1e4:+.2f}bp/d (p={pt['p_two_sided']:.4f}), RandExit p_perm={cs['random_exit']['p_perm_ex']:.4f}, B_ex={summary['excess_bp_summary']['B_ex_bp']:+.2f}bp/d",
        conclusion=f"{verdict} ({'通过双门槛，若A未通过则进入一次性检验候选' if verdict == 'PASS_CANDIDATE' else '未通过双门槛'})",
        report_path="research_reframe/l7/B/REPORT.md",
    )


if __name__ == "__main__":
    res = run_module_b()
    pt = res["primary_test_ex_o2o"]
    print(
        f"\n[Module B DONE] verdict={res['verdict']} B-V4_ex={pt['mean_diff']*1e4:+.2f}bp/d "
        f"(p={pt['p_two_sided']:.4f}) rand_exit_p={res['controls']['random_exit']['p_perm_ex']:.4f} "
        f"nullB_wide_p={res['controls']['null_b_wide']['p_perm_ex']:.4f} "
        f"elapsed={res['elapsed_seconds']:.1f}s"
    )
