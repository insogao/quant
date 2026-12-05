"""Shapley 5-toggle attribution (R4), Null A/B, Dumb-score books, and Ledger-matched sg0L (R5).

Parallelizes independent Monte Carlo ledger runs cleanly across CPU workers with bounded RSS.
"""
from __future__ import annotations

import datetime as dt
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...decision import performance
from ...decision_v3 import PolicyV3, run_ledger
from .config import (
    BOOT_MEAN_BLOCK,
    BOOT_N_REPS,
    MAX_ALLOWED_DATE,
    NULL_A_REPS,
    NULL_B_REPS,
    SEED_BOOTSTRAP,
    SEED_NULL_A,
    SEED_NULL_B,
    SEED_SG0L,
    SG0L_DRAWS,
    SG0L_WARMUP_START,
    assert_max_date_le_2024,
)
from .data_loader import DiagMarketData
from .stats import (
    compounding_bridge,
    newey_west_mean,
    shapley_matrix_weights,
    stationary_bootstrap_channel_ranking,
)
from .waterfall import (
    build_signals_index,
    compute_step7b_factor_decomp,
    get_lens_masks,
    ledger_o2o_returns,
    make_policy,
    run_jt_cohort_book,
)

TOGGLE_NAMES: list[str] = [
    "T1_feasibility",
    "T2_review_sampling",
    "T3_buffer",
    "T4_lots_cash",
    "T5_costs",
]

# Global worker context (populated once per spawned worker process on Windows)
_W_CTX: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_CTX.clear()
    _W_CTX.update(payload)


# ---------------------------------------------------------------------------
# 1. Five-Toggle Exact Shapley Attribution (R4)
# ---------------------------------------------------------------------------

def _valid_h_mask_for_pred(
    pred: pl.DataFrame,
    m: DiagMarketData,
    h: int,
) -> pl.DataFrame:
    """Filter `pred` to rows with a contiguous non-suspect H-day forward window (for T1=0)."""
    T, S = m.adj_open.shape
    a = m.prepared[2]
    if h == 5:
        valid_h = m.valid_label5
    else:
        valid_h = np.zeros((T, S), dtype=bool)
        bad_s = np.nan_to_num(a["suspect_action"], nan=1.0) == 1.0
        traded = np.isfinite(m.adj_open) & (m.adj_open > 0.0) & np.isfinite(a["amount"]) & (a["amount"] > 0.0)
        for t in range(T - h - 1):
            valid_h[t] = np.all(traded[t + 1 : t + h + 2] & ~bad_s[t + 1 : t + h + 2], axis=0)
    di = np.array([m.date_to_idx.get(d, -1) for d in pred["date"].to_list()], dtype=np.int32)
    si = np.array([m.sid.get(s, -1) for s in pred["symbol"].to_list()], dtype=np.int32)
    ok = (di >= 0) & (si >= 0)
    keep = np.zeros(len(pred), dtype=bool)
    keep[ok] = valid_h[di[ok], si[ok]]
    return pred.filter(pl.Series(keep))


def _worker_shapley_state(args: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    """Run one of the 32 binary toggle states for a given H."""
    bitmask, h = args
    prepared = _W_CTX["prepared"]
    pred_full = _W_CTX["pred_full"]
    pred_valid = _W_CTX["pred_valid"]

    t1 = (bitmask >> 0) & 1  # Feasibility
    t2 = (bitmask >> 1) & 1  # Review sampling (0=sleeves, 1=single)
    t3 = (bitmask >> 2) & 1  # Buffer (0=False, 1=True)
    t4 = (bitmask >> 3) & 1  # Lots & cash (0=False, 1=True)
    t5 = (bitmask >> 4) & 1  # Costs (0=costfree, 1=net)

    pol = make_policy(
        h=h,
        structure="single" if t2 else "sleeves",
        buffer=bool(t3),
        lots=bool(t4),
        costfree=(t5 == 0),
        buy_blocks=bool(t1),
        sell_blocks=bool(t1),
    )
    pred_use = pred_full if t1 else pred_valid
    d, _, _ = run_ledger(
        None, pred_use, pol, prepared=prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE
    )
    r_o2o = ledger_o2o_returns(d)
    r_c2c = d["return_"].to_numpy(dtype=np.float64)
    return bitmask, r_o2o, r_c2c


def run_shapley_5_toggles(
    pred: pl.DataFrame,
    m: DiagMarketData,
    *,
    h: int = 10,
    ex_bse: bool = False,
    n_workers: int = 6,
    n_boot: int = BOOT_N_REPS,
    seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Run all 2^5 = 32 toggle combinations, compute exact Shapley values, and run paired
    stationary bootstrap (mean block 20) for SE, Holm p-values, and P(largest).
    """
    pred_u = pred.select("date", "symbol", "prediction")
    if ex_bse:
        bse_syms = set(m.symbols[m.is_bse].tolist())
        pred_u = pred_u.filter(~pl.col("symbol").is_in(list(bse_syms)))
    pred_valid = _valid_h_mask_for_pred(pred_u, m, h)

    first_date = pred_u["date"].min()
    first_idx = m.date_to_idx[first_date]
    T = len(m.dates)
    ledger_dates = m.dates[first_idx:T]
    n_days = len(ledger_dates)
    ew_o2o = (m.ew_univ_o2o_exbse if ex_bse else m.ew_univ_o2o_full)[first_idx:T]

    # Note: pred_valid may have fewer dates at very end (last h+1 days), but min(date) is identical
    assert pred_valid["date"].min() == first_date

    R_raw = np.empty((32, n_days), dtype=np.float64)
    R_c2c = np.empty((32, n_days), dtype=np.float64)

    payload = {"prepared": m.prepared, "pred_full": pred_u, "pred_valid": pred_valid}
    tasks = [(mask, h) for mask in range(32)]

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
            for mask, r_o2o, r_c2c_arr in ex.map(_worker_shapley_state, tasks):
                R_raw[mask] = r_o2o
                R_c2c[mask] = r_c2c_arr
    else:
        _init_worker(payload)
        for t_arg in tasks:
            mask, r_o2o, r_c2c_arr = _worker_shapley_state(t_arg)
            R_raw[mask] = r_o2o
            R_c2c[mask] = r_c2c_arr

    # Daily excess returns for all 32 states (in bp/day for clean interpretability)
    R_ex_bp = (R_raw - ew_o2o[None, :]) * 1e4  # (32, n_days)
    W = shapley_matrix_weights(5)              # (5, 32)
    daily_shapley_bp = W @ R_ex_bp             # (5, n_days)

    # Verify exact additivity on every single day: sum_k phi_k(t) == R_ex(0,t) - R_ex(31,t)
    max_add_err = float(np.max(np.abs(daily_shapley_bp.sum(axis=0) - (R_ex_bp[0] - R_ex_bp[31]))))
    assert max_add_err < 1e-10, f"Shapley additivity failed: {max_add_err}"

    # Sequential losses along canonical order 00000 -> 00001 (T1) -> 00011 (T2) -> 00111 (T3) -> 01111 (T4) -> 11111 (T5)
    seq_masks = [0b00000, 0b00001, 0b00011, 0b00111, 0b01111, 0b11111]

    masks = get_lens_masks(ledger_dates)
    lens_keys = ("full", "ex_2024_09_11") if not ex_bse else ("full", "ex_2024_09_11")
    by_lens: dict[str, Any] = {}
    for lk in lens_keys:
        mk = masks[lk]
        boot = stationary_bootstrap_channel_ranking(
            daily_shapley_bp[:, mk],
            TOGGLE_NAMES,
            mean_block=BOOT_MEAN_BLOCK,
            n_boot=n_boot,
            seed=seed,
        )
        # Sequential loss on this lens
        seq_losses = [
            float(np.mean(R_ex_bp[seq_masks[k], mk] - R_ex_bp[seq_masks[k + 1], mk]))
            for k in range(5)
        ]
        # Marginal loss when toggling k alone OFF from full model (11111): R(11111 without k) - R(11111)
        marg_from_full = [
            float(np.mean(R_ex_bp[0b11111 ^ (1 << k), mk] - R_ex_bp[0b11111, mk]))
            for k in range(5)
        ]
        tot_exec_loss = float(np.mean(R_ex_bp[0, mk] - R_ex_bp[31, mk]))
        for k, row in enumerate(boot["channels"]):
            row["seq_loss_bp"] = seq_losses[k]
            row["marg_from_full_bp"] = marg_from_full[k]
            row["share_of_exec_loss"] = float(row["mean"] / tot_exec_loss) if abs(tot_exec_loss) > 1e-9 else np.nan
        by_lens[lk] = {
            "total_exec_loss_bp": tot_exec_loss,
            "state_00000_ex_bp": float(np.mean(R_ex_bp[0, mk])),
            "state_11111_ex_bp": float(np.mean(R_ex_bp[31, mk])),
            "channels": boot["channels"],
            "n_days": boot["n_days"],
        }

    return {
        "h": h,
        "ex_bse": ex_bse,
        "max_additivity_error": max_add_err,
        "daily_shapley_bp": daily_shapley_bp,
        "R_raw": R_raw,
        "R_c2c": R_c2c,
        "R_ex_bp": R_ex_bp,
        "ew_o2o": ew_o2o,
        "by_lens": by_lens,
    }


# ---------------------------------------------------------------------------
# 2. Null A: Uniform Within-Day Shuffle (B = 200, Steps 2, 3a, 3b, 5a ONLY)
# ---------------------------------------------------------------------------

def _worker_null_a(args: tuple[int, int]) -> dict[str, Any]:
    rep_id, seed_rep = args
    m: DiagMarketData = _W_CTX["m"]
    base_sig: dict[int, np.ndarray] = _W_CTX["base_sig"]
    first_idx: int = _W_CTX["first_idx"]
    ex_ep_mask: np.ndarray = _W_CTX["ex_ep_mask"]
    pred_dates_list = _W_CTX["pred_dates_list"]
    pred_syms_by_date = _W_CTX["pred_syms_by_date"]

    rng = np.random.default_rng(seed_rep)
    shuf_sig: dict[int, np.ndarray] = {}
    pred_rows_d = []
    pred_rows_s = []
    pred_rows_p = []
    for di, sids in base_sig.items():
        perm = rng.permutation(sids)
        shuf_sig[di] = perm
    # Build shuffled polars frame for Step 5a (only top-100 needed since buffer=False, n=50!)
    for d_val, s_list in zip(pred_dates_list, pred_syms_by_date):
        k_n = len(s_list)
        # Random permutation of top 100 symbols is sufficient for N=50 buffer=False
        pick_idx = rng.choice(k_n, size=min(100, k_n), replace=False)
        for rank_i, idx_s in enumerate(pick_idx):
            pred_rows_d.append(d_val)
            pred_rows_s.append(s_list[idx_s])
            pred_rows_p.append(float(100 - rank_i))
    pred_shuf = pl.DataFrame({"date": pred_rows_d, "symbol": pred_rows_s, "prediction": pred_rows_p})

    out: dict[str, Any] = {"rep": rep_id}
    for h in (5, 10):
        s2 = run_jt_cohort_book(m, shuf_sig, h=h, rank_slice=(0, 50), mode="valid_label", first_idx=first_idx)
        s3a = run_jt_cohort_book(m, shuf_sig, h=h, rank_slice=(0, 50), mode="buyable_drop", first_idx=first_idx)
        s3b = run_jt_cohort_book(m, shuf_sig, h=h, rank_slice=(0, 50), mode="unconditional_exit", first_idx=first_idx)
        pol_5a = make_policy(h=h, structure="sleeves", buffer=False, lots=False, costfree=True)
        d5a, _, _ = run_ledger(None, pred_shuf, pol_5a, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
        r5a_raw = ledger_o2o_returns(d5a)
        ew = m.ew_univ_o2o_full[first_idx:]
        r5a_ex = r5a_raw - ew
        for tag, arr_ex, arr_raw in (
            ("s2", s2["r_excess"], s2["r_raw"]),
            ("s3a", s3a["r_excess"], s3a["r_raw"]),
            ("s3b", s3b["r_excess"], s3b["r_raw"]),
            ("s5a", r5a_ex, r5a_raw),
        ):
            out[f"H{h}_{tag}_ex_full_bp"] = float(np.mean(arr_ex) * 1e4)
            out[f"H{h}_{tag}_ex_exep_bp"] = float(np.mean(arr_ex[ex_ep_mask]) * 1e4)
            out[f"H{h}_{tag}_raw_full_bp"] = float(np.mean(arr_raw) * 1e4)
    return out


def run_null_a(
    pred: pl.DataFrame,
    m: DiagMarketData,
    *,
    n_reps: int = NULL_A_REPS,
    seed: int = SEED_NULL_A,
    n_workers: int = 6,
) -> dict[str, Any]:
    """Null A: uniform within-day shuffle (B >= 200) for Steps 2, 3a, 3b, 5a (R5)."""
    base_sig = build_signals_index(pred, m, ex_bse=False)
    first_idx = min(base_sig)
    ledger_dates = m.dates[first_idx:]
    ex_ep_mask = get_lens_masks(ledger_dates)["ex_2024_09_11"]

    pred_dates_list = []
    pred_syms_by_date = []
    for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
        pred_dates_list.append(z["date"][0])
        pred_syms_by_date.append(z["symbol"].to_list())

    # Pass slimmed DiagMarketData to workers (replace unused heavy matrices with empty arrays)
    from dataclasses import replace as dc_replace
    m_slim = dc_replace(
        m,
        open30=np.empty((0, 0), dtype=np.float32),
        ret1=np.empty((0, 0), dtype=np.float64),
        ret5=np.empty((0, 0), dtype=np.float64),
        size_group=np.empty((0, 0), dtype=np.int8),
        st_proxy=np.empty((0, 0), dtype=bool),
        r_o2o_1d=np.empty((0, 0), dtype=np.float64),
    )
    payload = {
        "m": m_slim,
        "base_sig": base_sig,
        "first_idx": first_idx,
        "ex_ep_mask": ex_ep_mask,
        "pred_dates_list": pred_dates_list,
        "pred_syms_by_date": pred_syms_by_date,
    }
    tasks = [(r, seed + r * 9973) for r in range(n_reps)]
    rows: list[dict[str, Any]] = []
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
            for res in ex.map(_worker_null_a, tasks):
                rows.append(res)
    else:
        _init_worker(payload)
        for t_arg in tasks:
            rows.append(_worker_null_a(t_arg))

    df = pd.DataFrame(rows)
    summary: dict[str, Any] = {"n_reps": n_reps, "seed": seed, "metrics": {}}
    for col in df.columns:
        if col == "rep":
            continue
        vals = df[col].to_numpy(dtype=np.float64)
        summary["metrics"][col] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "p05": float(np.quantile(vals, 0.05)),
            "p50": float(np.quantile(vals, 0.50)),
            "p95": float(np.quantile(vals, 0.95)),
        }
    summary["reps_df"] = df
    return summary


# ---------------------------------------------------------------------------
# 3. Null B: Persistence-Preserving Stratified Fold Permutation (B = 100, R5)
# ---------------------------------------------------------------------------

def build_fold_strata(
    pred: pl.DataFrame,
    panel_full: pl.DataFrame,
) -> dict[int, dict[tuple[str, int, int], list[str]]]:
    """Compute modal `(board, size_group, price_lt_5)` strata per fold year (2022, 2023, 2024).

    Small strata (< 5 symbols) merge cleanly into `(board, size_group, -1)` so every symbol
    has valid persistence-preserving swap partners within its board and liquidity tercile.
    """
    p_meta = (
        panel_full.filter(pl.col("date") >= pl.lit(dt.date(2022, 1, 1)))
        .with_columns(
            pl.col("date").dt.year().alias("year"),
            (pl.col("close") < 5.0).cast(pl.Int8).alias("px_lt5"),
        )
        .select("year", "symbol", "board", "size_group", "px_lt5")
    )
    pred_syms_yr = (
        pred.with_columns(pl.col("date").dt.year().alias("year"))
        .select("year", "symbol")
        .unique()
    )
    joined = pred_syms_yr.join(p_meta, on=["year", "symbol"], how="left")
    modal = (
        joined.group_by(["year", "symbol"])
        .agg(
            pl.col("board").drop_nulls().mode().first().alias("board"),
            pl.col("size_group").drop_nulls().mode().first().alias("size_group"),
            pl.col("px_lt5").drop_nulls().mode().first().alias("px_lt5"),
        )
        .with_columns(
            pl.col("board").fill_null("main"),
            pl.col("size_group").fill_null(0).cast(pl.Int32),
            pl.col("px_lt5").fill_null(0).cast(pl.Int32),
        )
    )
    strata_by_yr: dict[int, dict[tuple[str, int, int], list[str]]] = {}
    for yr in (2022, 2023, 2024):
        sub = modal.filter(pl.col("year") == yr)
        buckets: dict[tuple[str, int, int], list[str]] = {}
        for row in sub.iter_rows(named=True):
            key = (str(row["board"]), int(row["size_group"]), int(row["px_lt5"]))
            buckets.setdefault(key, []).append(str(row["symbol"]))
        # Merge tiny buckets (< 5 symbols) into (board, size_group, -1)
        merged: dict[tuple[str, int, int], list[str]] = {}
        for (b, sg, p5), syms in buckets.items():
            if len(syms) < 5:
                merged.setdefault((b, sg, -1), []).extend(syms)
            else:
                merged.setdefault((b, sg, p5), []).extend(syms)
        # If any merged bucket is still < 3, fold into (b, -1, -1)
        final_b: dict[tuple[str, int, int], list[str]] = {}
        for (b, sg, p5), syms in merged.items():
            if len(syms) < 3:
                final_b.setdefault((b, -1, -1), []).extend(syms)
            else:
                final_b.setdefault((b, sg, p5), []).extend(syms)
        for k in final_b:
            final_b[k].sort()
        strata_by_yr[yr] = final_b
    return strata_by_yr


def make_null_b_permuted_pred(
    pred: pl.DataFrame,
    strata_by_yr: dict[int, dict[tuple[str, int, int], list[str]]],
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Permute symbol identities ONCE PER FOLD within `(board x liquidity x price<5)` strata.

    Preserves score autocorrelation, 2N buffer retention, turnover, segment mix, and RT cost.
    """
    parts: list[pl.DataFrame] = []
    pred_yr = pred.with_columns(pl.col("date").dt.year().alias("_yr"))
    for yr in (2022, 2023, 2024):
        sub = pred_yr.filter(pl.col("_yr") == yr).drop("_yr")
        mapping: dict[str, str] = {}
        for _, syms in strata_by_yr[yr].items():
            perm = rng.permutation(syms)
            for orig, new in zip(syms, perm):
                mapping[orig] = str(new)
        # Apply mapping via polars replace
        sub_p = sub.with_columns(pl.col("symbol").replace(mapping))
        parts.append(sub_p)
    return pl.concat(parts, how="vertical")


def _worker_null_b(args: tuple[int, int]) -> dict[str, Any]:
    rep_id, seed_rep = args
    prepared = _W_CTX["prepared"]
    pred = _W_CTX["pred"]
    strata_by_yr = _W_CTX["strata_by_yr"]
    ew_o2o = _W_CTX["ew_o2o"]
    ex_ep_mask = _W_CTX["ex_ep_mask"]
    r_mkt = _W_CTX["r_mkt"]
    r_sg0L_H5 = _W_CTX["r_sg0L_H5"]
    r_sg0L_H10 = _W_CTX["r_sg0L_H10"]
    r_bse = _W_CTX["r_bse"]
    ledger_dates = _W_CTX["ledger_dates"]

    rng = np.random.default_rng(seed_rep)
    pred_perm = make_null_b_permuted_pred(pred, strata_by_yr, rng)

    out: dict[str, Any] = {"rep": rep_id}
    for vname, h, r_sg0L in (("V0", 5, r_sg0L_H5), ("V4", 10, r_sg0L_H10)):
        pol_g = make_policy(h=h, structure="single", buffer=True, lots=True, costfree=True)
        pol_n = make_policy(h=h, structure="single", buffer=True, lots=True, costfree=False)
        dg, _, _ = run_ledger(None, pred_perm, pol_g, prepared=prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
        dn, _, stn = run_ledger(None, pred_perm, pol_n, prepared=prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)

        rg_o2o = ledger_o2o_returns(dg)
        rn_o2o = ledger_o2o_returns(dn)
        rg_c2c = dg["return_"].to_numpy(dtype=np.float64)
        rn_c2c = dn["return_"].to_numpy(dtype=np.float64)

        prev_nav = dn["nav"].shift(1, fill_value=1e6).to_numpy(dtype=np.float64)
        ann_to = float((0.5 * dn["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean() * 252.0)
        tot_fee = float(dn["cost"].sum())
        tot_not = float(dn["turnover_notional"].sum())
        wt_rt_bps = float(2.0 * tot_fee / tot_not * 1e4) if tot_not > 0 else np.nan
        cost_drag_bp = float((rn_o2o - rg_o2o).mean() * -1e4)

        # Step 7b OOS alpha
        s7b = compute_step7b_factor_decomp(rg_c2c, rn_c2c, r_mkt, r_sg0L, r_bse, ledger_dates, window=120, min_obs=30, lag=max(h, 6))

        perf_full = performance(rn_c2c)
        perf_exep = performance(rn_c2c[ex_ep_mask])
        out[vname] = {
            "r_gross_o2o": rg_o2o.astype(np.float32),
            "r_net_o2o": rn_o2o.astype(np.float32),
            "r_net_c2c": rn_c2c.astype(np.float32),
            "gross_ex_full_bp": float(np.mean(rg_o2o - ew_o2o) * 1e4),
            "gross_ex_exep_bp": float(np.mean((rg_o2o - ew_o2o)[ex_ep_mask]) * 1e4),
            "net_ex_full_bp": float(np.mean(rn_o2o - ew_o2o) * 1e4),
            "net_ex_exep_bp": float(np.mean((rn_o2o - ew_o2o)[ex_ep_mask]) * 1e4),
            "net_raw_full_bp": float(np.mean(rn_c2c) * 1e4),
            "net_raw_exep_bp": float(np.mean(rn_c2c[ex_ep_mask]) * 1e4),
            "net_cagr_full": float(perf_full["annual_return"]),
            "net_cagr_exep": float(perf_exep["annual_return"]),
            "net_sharpe_full": float(perf_full["sharpe"]),
            "net_sharpe_exep": float(perf_exep["sharpe"]),
            "net_mdd_full": float(perf_full["max_drawdown"]),
            "ann_turnover": ann_to,
            "weighted_rt_bps": wt_rt_bps,
            "cost_drag_bp": cost_drag_bp,
            "buffer_retentions": int(stn.get("buffer_retentions", 0)),
            "alpha_net_full_bp": float(s7b["net"]["splits"]["full"]["alpha_bp"]),
            "alpha_net_exep_bp": float(s7b["net"]["splits"]["ex_2024_09_11"]["alpha_bp"]),
        }
    return out


def run_null_b(
    pred: pl.DataFrame,
    panel_full: pl.DataFrame,
    m: DiagMarketData,
    sg0L_map: dict[str, np.ndarray],
    obs_v0_stats: dict[str, float],
    obs_v4_stats: dict[str, float],
    *,
    n_reps: int = NULL_B_REPS,
    seed: int = SEED_NULL_B,
    n_workers: int = 6,
) -> dict[str, Any]:
    """Null B: persistence-preserving stratified fold permutation (B >= 100 full ledger runs, R5).

    Asserts Null B mean annual turnover and mean weighted RT bps match actual C1_POS within +-15%.
    """
    strata_by_yr = build_fold_strata(pred, panel_full)
    first_date = pred["date"].min()
    first_idx = m.date_to_idx[first_date]
    T = len(m.dates)
    ledger_dates = m.dates[first_idx:T]
    ew_o2o = m.ew_univ_o2o_full[first_idx:T]
    ex_ep_mask = get_lens_masks(ledger_dates)["ex_2024_09_11"]

    payload = {
        "prepared": m.prepared,
        "pred": pred.select("date", "symbol", "prediction"),
        "strata_by_yr": strata_by_yr,
        "ew_o2o": ew_o2o,
        "ex_ep_mask": ex_ep_mask,
        "r_mkt": m.csi1000_c2c[first_idx:T],
        "r_sg0L_H5": sg0L_map["H5_net"][first_idx:T],
        "r_sg0L_H10": sg0L_map["H10_net"][first_idx:T],
        "r_bse": m.r_bse_c2c[first_idx:T],
        "ledger_dates": ledger_dates,
    }
    tasks = [(r, seed + r * 10007) for r in range(n_reps)]
    results: list[dict[str, Any]] = []
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
            for res in ex.map(_worker_null_b, tasks):
                results.append(res)
    else:
        _init_worker(payload)
        for t_arg in tasks:
            results.append(_worker_null_b(t_arg))

    summary: dict[str, Any] = {
        "n_reps": n_reps,
        "seed": seed,
        "strata_by_yr": strata_by_yr,
        "variants": {},
        "r_net_c2c_matrix": {},
        "r_net_o2o_matrix": {},
    }

    for vname, obs_st in (("V0", obs_v0_stats), ("V4", obs_v4_stats)):
        v_rows = [{k: v for k, v in r[vname].items() if not isinstance(v, np.ndarray)} for r in results]
        df_v = pd.DataFrame(v_rows)
        summary["r_net_c2c_matrix"][vname] = np.vstack([r[vname]["r_net_c2c"].astype(np.float64) for r in results])
        summary["r_net_o2o_matrix"][vname] = np.vstack([r[vname]["r_net_o2o"].astype(np.float64) for r in results])

        mean_to = float(df_v["ann_turnover"].mean())
        mean_rt = float(df_v["weighted_rt_bps"].mean())
        obs_to = float(obs_st["annual_turnover"])
        obs_rt = float(obs_st["weighted_rt_bps"])
        to_rel_err = abs(mean_to - obs_to) / obs_to
        rt_rel_err = abs(mean_rt - obs_rt) / obs_rt

        # Hard R5 assertion (+-15% match on turnover and RT bps)
        assert to_rel_err <= 0.15, (
            f"Null B {vname} turnover mismatch > 15%: null={mean_to:.2f}x vs obs={obs_to:.2f}x ({to_rel_err:.1%})"
        )
        assert rt_rel_err <= 0.15, (
            f"Null B {vname} RT bps mismatch > 15%: null={mean_rt:.2f}bp vs obs={obs_rt:.2f}bp ({rt_rel_err:.1%})"
        )

        metrics: dict[str, Any] = {}
        for col in df_v.columns:
            vals = df_v[col].to_numpy(dtype=np.float64)
            metrics[col] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
                "p05": float(np.quantile(vals, 0.05)),
                "p50": float(np.quantile(vals, 0.50)),
                "p95": float(np.quantile(vals, 0.95)),
            }
        summary["variants"][vname] = {
            "metrics": metrics,
            "to_rel_err": to_rel_err,
            "rt_rel_err": rt_rel_err,
            "obs_to": obs_to,
            "obs_rt_bps": obs_rt,
            "reps_df": df_v,
        }

    return summary


# ---------------------------------------------------------------------------
# 4. Dumb-Score Benchmarks (R5): Low Liquidity, 5d Reversal, Combined
# ---------------------------------------------------------------------------

def run_dumb_score_books(
    pred: pl.DataFrame,
    panel_full: pl.DataFrame,
    m: DiagMarketData,
) -> dict[str, Any]:
    """Run exact decision_v3 V0 & V4 ledgers on strictly causal simple factor ranks (R5)."""
    sig_dates = sorted(pred["date"].unique().to_list())
    sub = (
        panel_full.filter(pl.col("date").is_in(sig_dates))
        .select("date", "symbol", "size_proxy", "ret5", "is_bse")
    )
    assert_max_date_le_2024(sub, "dumb_scores_panel")

    # Cross-sectional percentile ranks (strictly on date t, zero lookahead)
    ranked = sub.with_columns(
        (-pl.col("size_proxy").cast(pl.Float64)).alias("score_liq"),
        (-pl.col("ret5").cast(pl.Float64)).alias("score_rev5"),
    ).with_columns(
        (pl.col("score_liq").rank() / pl.col("score_liq").count().over("date")).alias("_rk_liq"),
        (pl.col("score_rev5").rank() / pl.col("score_rev5").count().over("date")).alias("_rk_rev5"),
    ).with_columns(
        (pl.col("_rk_liq") + pl.col("_rk_rev5")).alias("score_liq_rev5")
    )

    first_date = pred["date"].min()
    first_idx = m.date_to_idx[first_date]
    T = len(m.dates)
    ledger_dates = m.dates[first_idx:T]
    masks = get_lens_masks(ledger_dates)

    out: dict[str, Any] = {}
    for s_name, s_col in (
        ("low_liquidity", "score_liq"),
        ("rev5", "score_rev5"),
        ("low_liq_plus_rev5", "score_liq_rev5"),
    ):
        out[s_name] = {}
        for uni_tag, ex_bse_flag in (("full", False), ("ex_bse", True)):
            df_s = ranked.filter(~pl.col("is_bse")) if ex_bse_flag else ranked
            pred_s = df_s.select("date", "symbol", pl.col(s_col).alias("prediction")).filter(pl.col("prediction").is_finite())
            ew_o2o = (m.ew_univ_o2o_exbse if ex_bse_flag else m.ew_univ_o2o_full)[first_idx:T]

            out[s_name][uni_tag] = {}
            for vname, h in (("V0", 5), ("V4", 10)):
                pol_g = make_policy(h=h, structure="single", buffer=True, lots=True, costfree=True)
                pol_n = make_policy(h=h, structure="single", buffer=True, lots=True, costfree=False)
                dg, _, _ = run_ledger(None, pred_s, pol_g, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
                dn, _, stn = run_ledger(None, pred_s, pol_n, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)

                rg_o2o = ledger_o2o_returns(dg)
                rn_o2o = ledger_o2o_returns(dn)
                rn_c2c = dn["return_"].to_numpy(dtype=np.float64)
                rg_c2c = dg["return_"].to_numpy(dtype=np.float64)
                prev_nav = dn["nav"].shift(1, fill_value=1e6).to_numpy(dtype=np.float64)
                ann_to = float((0.5 * dn["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean() * 252.0)
                wt_rt_bps = float(2.0 * dn["cost"].sum() / max(dn["turnover_notional"].sum(), 1.0) * 1e4)

                splits_res: dict[str, Any] = {}
                for sp, mk in masks.items():
                    pn = performance(rn_c2c[mk])
                    pg = performance(rg_c2c[mk])
                    nw_gex = newey_west_mean((rg_o2o - ew_o2o)[mk], lag=max(h, 6))
                    nw_nex = newey_west_mean((rn_o2o - ew_o2o)[mk], lag=max(h, 6))
                    splits_res[sp] = {
                        "days": int(mk.sum()),
                        "gross_cagr": float(pg["annual_return"]),
                        "net_cagr": float(pn["annual_return"]),
                        "net_mdd": float(pn["max_drawdown"]),
                        "net_sharpe": float(pn["sharpe"]),
                        "gross_ex_bp": nw_gex["mean"] * 1e4,
                        "net_ex_bp": nw_nex["mean"] * 1e4,
                        "net_ex_se_bp": nw_nex["se"] * 1e4,
                        "net_ex_t": nw_nex["t"],
                    }
                out[s_name][uni_tag][vname] = {
                    "ann_turnover": ann_to,
                    "weighted_rt_bps": wt_rt_bps,
                    "splits": splits_res,
                }
    return out


# ---------------------------------------------------------------------------
# 5. Ledger-Matched sg0 (sg0L, >= 50 Random 50-Name Draws, R5)
# ---------------------------------------------------------------------------

def _worker_sg0l_draw(args: tuple[int, int]) -> dict[str, np.ndarray]:
    draw_id, seed_d = args
    prepared = _W_CTX["prepared"]
    sg0_dates = _W_CTX["sg0_dates"]
    sg0_syms_by_date = _W_CTX["sg0_syms_by_date"]

    rng = np.random.default_rng(seed_d)
    rows_d = []
    rows_s = []
    rows_p = []
    for d_val, s_list in zip(sg0_dates, sg0_syms_by_date):
        k_n = len(s_list)
        if k_n == 0:
            continue
        # Sample 120 random sg0 names per date (plenty for N=50 + 2N=100 buffer)
        take = min(120, k_n)
        picks = rng.choice(k_n, size=take, replace=False)
        for rank_i, idx_s in enumerate(picks):
            rows_d.append(d_val)
            rows_s.append(s_list[idx_s])
            rows_p.append(float(take - rank_i))
    pred_draw = pl.DataFrame({"date": rows_d, "symbol": rows_s, "prediction": rows_p})

    out: dict[str, np.ndarray] = {}
    for h in (5, 10):
        # Match V0/V4 ledger mechanics: H-day single review, lots=True, 1M RMB, P0-1 tick cost,
        # fresh 50-name random sg0 draw each review (buffer=False so each review is a fresh draw per R5)
        pol_g = make_policy(h=h, structure="single", buffer=False, lots=True, costfree=True)
        pol_n = make_policy(h=h, structure="single", buffer=False, lots=True, costfree=False)
        dg, _, _ = run_ledger(None, pred_draw, pol_g, prepared=prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
        dn, _, _ = run_ledger(None, pred_draw, pol_n, prepared=prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE)
        out[f"H{h}_gross"] = dg["return_"].to_numpy(dtype=np.float64)
        out[f"H{h}_net"] = dn["return_"].to_numpy(dtype=np.float64)
        prev_nav = dn["nav"].shift(1, fill_value=1e6).to_numpy(dtype=np.float64)
        out[f"H{h}_to"] = np.array([float((0.5 * dn["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean() * 252.0)])
        out[f"H{h}_rt_bps"] = np.array([float(2.0 * dn["cost"].sum() / max(dn["turnover_notional"].sum(), 1.0) * 1e4)])
    return out


def run_ledger_matched_sg0(
    panel_full: pl.DataFrame,
    m: DiagMarketData,
    first_idx_c1: int,
    *,
    n_draws: int = SG0L_DRAWS,
    seed: int = SEED_SG0L,
    n_workers: int = 6,
) -> dict[str, Any]:
    """Run >= 50 random 50-name draws from `sg0` (`size_group == 0`) through exact V0/V4 ledgers
    (starting `2021-06-01` for full 120-day causal warmup in Step 7b), and compare to daily-EW sg0 (R5).
    """
    sg0_panel = (
        panel_full.filter(
            (pl.col("date") >= pl.lit(SG0L_WARMUP_START))
            & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
            & (pl.col("size_group") == 0)
            & (pl.col("amount") > 0)
        )
        .select("date", "symbol")
        .sort(["date", "symbol"])
    )
    assert_max_date_le_2024(sg0_panel, "sg0L_panel")

    sg0_dates: list[dt.date] = []
    sg0_syms_by_date: list[list[str]] = []
    for z in sg0_panel.partition_by("date"):
        sg0_dates.append(z["date"][0])
        sg0_syms_by_date.append(z["symbol"].to_list())

    start_idx = m.date_to_idx[sg0_dates[0]]
    T = len(m.dates)

    payload = {
        "prepared": m.prepared,
        "sg0_dates": sg0_dates,
        "sg0_syms_by_date": sg0_syms_by_date,
    }
    tasks = [(d, seed + d * 7919) for d in range(n_draws)]
    draws: list[dict[str, np.ndarray]] = []
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
            for res in ex.map(_worker_sg0l_draw, tasks):
                draws.append(res)
    else:
        _init_worker(payload)
        for t_arg in tasks:
            draws.append(_worker_sg0l_draw(t_arg))

    # Align averaged daily returns onto full `m.dates` (length T)
    series_full: dict[str, np.ndarray] = {}
    meta_stats: dict[str, Any] = {}
    for key in ("H5_gross", "H5_net", "H10_gross", "H10_net"):
        mat = np.vstack([d[key] for d in draws])  # (n_draws, T - start_idx)
        avg = np.full(T, np.nan, dtype=np.float64)
        avg[start_idx:] = mat.mean(axis=0)
        series_full[key] = avg
    for h in (5, 10):
        meta_stats[f"H{h}_ann_turnover"] = float(np.mean([d[f"H{h}_to"][0] for d in draws]))
        meta_stats[f"H{h}_rt_bps"] = float(np.mean([d[f"H{h}_rt_bps"][0] for d in draws]))

    # Compare sg0L (H5/H10 gross & net) vs daily-EW sg0 over the exact 2022-2024 ledger calendar
    ledger_dates = m.dates[first_idx_c1:T]
    masks = get_lens_masks(ledger_dates)
    sg0_ew = m.sg0_daily_ew[first_idx_c1:T]

    comparison: dict[str, Any] = {}
    for sp, mk in masks.items():
        p_ew = performance(sg0_ew[mk])
        row: dict[str, Any] = {
            "days": int(mk.sum()),
            "daily_ew_sg0_cagr": float(p_ew["annual_return"]),
            "daily_ew_sg0_arith_bp": float(np.nanmean(sg0_ew[mk]) * 1e4),
            "daily_ew_sg0_sharpe": float(p_ew["sharpe"]),
            "daily_ew_sg0_mdd": float(p_ew["max_drawdown"]),
        }
        for key in ("H5_gross", "H5_net", "H10_gross", "H10_net"):
            arr = series_full[key][first_idx_c1:T][mk]
            p_k = performance(arr)
            row[f"sg0L_{key}_cagr"] = float(p_k["annual_return"])
            row[f"sg0L_{key}_arith_bp"] = float(np.nanmean(arr) * 1e4)
            row[f"sg0L_{key}_sharpe"] = float(p_k["sharpe"])
            row[f"sg0L_{key}_mdd"] = float(p_k["max_drawdown"])
        # Rebalancing bonus = daily-EW sg0 minus sg0L gross (pure daily equal-weight reversal bonus!)
        row["rebal_bonus_vs_H5_gross_pp"] = (row["daily_ew_sg0_cagr"] - row["sg0L_H5_gross_cagr"]) * 100.0
        row["rebal_bonus_vs_H10_gross_pp"] = (row["daily_ew_sg0_cagr"] - row["sg0L_H10_gross_cagr"]) * 100.0
        comparison[sp] = row

    return {
        "n_draws": n_draws,
        "seed": seed,
        "series": series_full,
        "meta": meta_stats,
        "comparison": comparison,
    }
