"""Walk-forward allocation backtest engine, factorial decomposition, benchmarks, and shuffled-mu null.

Implements PREREG.md §§1, 3, 4 and L7_ALLOC_SYNTHESIS_v0.2.md Rulings 1–5:
- Strict close-t decision -> day-(t+1) weight activation (zero look-ahead).
- Within-period buy-and-hold weight drift; exact asymmetric buy/sell ledger costs at rebalances
  and full liquidation cost when an asset retires (e.g., SW2014 Mining 210000 on 2021-07-30).
- Complete 3x3 factorial arms + headline closed-form Inv-Vol + benchmarks (Book alone,
  Vol-matched book+cash, Static realized-average-weight control Static(w_bar)).
- Vectorized B=500 shuffled-mu permutation null (turnover- and covariance-matched).
- Paired stationary bootstrap (mean block 20, B=10,000) + Holm FWER (m=2) + LW-2008 HAC.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..t.stats_eval import stationary_bootstrap_sharpe_diff
from .config import (
    BOOT_MEAN_BLOCK,
    BOOT_N_REPS,
    EX_EPISODE_END,
    EX_EPISODE_START,
    HOLDING_DAYS,
    PERM_N_REPS,
    PRIMARY_GAMMA,
    PRIOR_IC_MONTHLY,
    RANDOM_SEED,
    SW2021_START_DATE,
    book_cost_rates,
)
from .optimizer import (
    closed_form_inverse_vol,
    estimate_covariance,
    estimate_mu_holding,
    solve_qp_simplex_l1,
    solve_qp_simplex_l1_batch,
)


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    label: str
    cov_mode: str    # 'none', 'diag', 'full'
    mu_mode: str     # 'none', 'mom', 'rev'
    closed_form: str | None = None  # 'ew', 'ivol', or None (convex QP)


FACTORIAL_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("1_N", "1/N", "none", "none", closed_form="ew"),
    ArmSpec("INV_VOL", "Inverse-vol (1/σ)", "diag", "none", closed_form="ivol"),
    ArmSpec("DIAG_MV", "Diag-MV (1/σ²)", "diag", "none", closed_form=None),
    ArmSpec("MINVAR_LW", "Min-variance LW", "full", "none", closed_form=None),
    ArmSpec("MOM_EW", "Momentum-EW", "none", "mom", closed_form=None),
    ArmSpec("MOM_DIAG", "Momentum-Diag", "diag", "mom", closed_form=None),
    ArmSpec("MOM_MV", "Momentum-MV", "full", "mom", closed_form=None),
    ArmSpec("REV_EW", "Reversal-EW", "none", "rev", closed_form=None),
    ArmSpec("REV_DIAG", "Reversal-Diag", "diag", "rev", closed_form=None),
    ArmSpec("REV_MV", "Reversal-MV", "full", "rev", closed_form=None),
)


def compute_rebalance_indices(dates: pd.DatetimeIndex, freq: str) -> set[int]:
    """Return indices `t` (decision days at close) whose new weights take effect on `t + 1`."""
    df = pd.DataFrame({"date": dates, "idx": np.arange(len(dates), dtype=int)})
    if freq == "monthly":
        df["grp"] = df["date"].dt.to_period("M")
        reb = set(df.groupby("grp", sort=True)["idx"].max().to_list())
    elif freq == "weekly":
        iso = df["date"].dt.isocalendar()
        df["iy"] = iso.year.astype(int)
        df["iw"] = iso.week.astype(int)
        reb = set(df.groupby(["iy", "iw"], sort=True)["idx"].max().to_list())
    else:
        raise ValueError(f"Unknown freq={freq!r}")
    # Never trigger a terminal rebalance on the very last day of the series
    reb.discard(len(dates) - 1)
    return reb


def build_cost_lookup(
    alloc_costs_df: pd.DataFrame,
) -> tuple[dict[tuple[dt.date, str], tuple[float, float]], dict[tuple[dt.date, str], bool]]:
    """Build fast lookup maps `(decision_date, asset) -> (buy_rate, sell_rate)` and `is_active_next`."""
    cost_map: dict[tuple[dt.date, str], tuple[float, float]] = {}
    active_map: dict[tuple[dt.date, str], bool] = {}
    for rec in alloc_costs_df.itertuples(index=False):
        d = rec.date.date() if isinstance(rec.date, pd.Timestamp) else rec.date
        key = (d, str(rec.asset))
        cost_map[key] = (float(rec.buy_rate), float(rec.sell_rate))
        active_map[key] = bool(rec.is_active_next)
    return cost_map, active_map


def get_asset_cost_rates(
    decision_date: dt.date,
    exec_date: dt.date,
    asset: str,
    book_name: str,
    cost_map: dict[tuple[dt.date, str], tuple[float, float]],
) -> tuple[float, float]:
    """Return strictly causal (buy_rate, sell_rate) for `asset` on `decision_date` -> `exec_date`."""
    if asset == book_name:
        return book_cost_rates(exec_date)
    rates = cost_map.get((decision_date, asset))
    if rates is not None:
        return rates
    # Fallback strictly based on date (never future data)
    sell_fb = 0.0017 if exec_date >= dt.date(2023, 8, 28) else 0.0022
    return 0.0012, sell_fb


def find_eligible_assets(
    ret_matrix: np.ndarray,
    t_idx: int,
    window: int,
    assets: list[str],
    decision_date: dt.date,
    book_name: str,
    active_map: dict[tuple[dt.date, str], bool],
) -> list[int]:
    """Return column indices eligible at close of `t_idx`:
    1. Active on next period (`is_active_next == True` for sectors; always True for book if finite).
    2. Contiguous `window` finite daily returns in `[t_idx - window + 1, t_idx]`.
    """
    if t_idx + 1 < window:
        return []
    win = ret_matrix[t_idx - window + 1 : t_idx + 1, :]
    has_full_win = np.all(np.isfinite(win), axis=0)

    elig: list[int] = []
    for j, name in enumerate(assets):
        if not has_full_win[j]:
            continue
        if name != book_name:
            # Check explicit active_next flag (retires 210000 cleanly on 2021-07-30!)
            if (decision_date, name) in active_map and not active_map[(decision_date, name)]:
                continue
            # Also exclude if asset is known retired (210000 after SW2021_START_DATE)
            if name == "210000" and decision_date >= SW2021_START_DATE:
                continue
        elig.append(j)
    return elig


def run_single_arm_backtest(
    dates: pd.DatetimeIndex,
    assets: list[str],
    ret_matrix: np.ndarray,
    *,
    book_name: str,
    arm: ArmSpec,
    window: int,
    freq: str,
    eval_start: dt.date,
    cost_map: dict[tuple[dt.date, str], tuple[float, float]],
    active_map: dict[tuple[dt.date, str], bool],
    gamma: float = PRIMARY_GAMMA,
    prior_ic_monthly: float = PRIOR_IC_MONTHLY,
) -> dict[str, Any]:
    """Run strictly causal walk-forward backtest for one arm in one `(W, freq)` cell."""
    n_days, n_assets = ret_matrix.shape
    h_days = HOLDING_DAYS[freq]
    reb_indices = compute_rebalance_indices(dates, freq)
    book_idx = assets.index(book_name) if book_name in assets else None

    # Find evaluation window start index `eval_start_idx`
    eval_mask = dates >= pd.Timestamp(eval_start)
    assert np.any(eval_mask), f"No dates >= {eval_start}"
    eval_start_idx = int(np.where(eval_mask)[0][0])
    # First decision occurs at close of `eval_start_idx - 1` (weights take effect on `eval_start_idx`)
    init_dec_idx = eval_start_idx - 1
    assert init_dec_idx >= 0, "Need at least 1 day before eval_start for initial decision"
    reb_indices = reb_indices | {init_dec_idx}

    w_cur = np.zeros(n_assets, dtype=np.float64)
    initialized = False

    daily_ret = np.full(n_days, np.nan, dtype=np.float64)
    daily_gross = np.full(n_days, np.nan, dtype=np.float64)
    daily_cost = np.zeros(n_days, dtype=np.float64)
    daily_to = np.zeros(n_days, dtype=np.float64)
    weight_hist = np.full((n_days, n_assets), np.nan, dtype=np.float64)
    n_elig_hist = np.zeros(n_days, dtype=np.int32)
    shrinkage_hist: list[float] = []

    pending_w_target: np.ndarray | None = None
    pending_cost_rates: tuple[np.ndarray, np.ndarray] | None = None

    for t in range(init_dec_idx, n_days):
        d_t = dates[t].date()

        # 1. On evaluation days (t >= eval_start_idx): apply any pending rebalance decided at t-1 close,
        #    then earn day-t asset returns and drift weights buy-and-hold!
        if t >= eval_start_idx:
            cost_t = 0.0
            to_t = 0.0
            if pending_w_target is not None:
                w_new = pending_w_target
                cb_all, cs_all = pending_cost_rates  # type: ignore[misc]
                if not initialized:
                    # Initial portfolio deployment (starting from cash = 100% buy cost? No: to keep
                    # apples-to-apples with Book alone which starts invested at t=0, initial entry at
                    # eval_start_idx sets weights cleanly; all subsequent rebalances pay full cost!)
                    cost_t = 0.0
                    to_t = 0.0
                    initialized = True
                else:
                    dw = w_new - w_cur
                    buy_dw = np.maximum(dw, 0.0)
                    sell_dw = np.maximum(-dw, 0.0)
                    cost_t = float(np.sum(cb_all * buy_dw + cs_all * sell_dw))
                    to_t = float(0.5 * np.sum(np.abs(dw)))
                w_cur = w_new.copy()
                pending_w_target = None
                pending_cost_rates = None

            # Record start-of-day weights active during day t
            weight_hist[t, :] = w_cur
            r_t = ret_matrix[t, :]
            # Safety: any held weight > 0 must have a finite return on day t (or if NaN due to
            # unexpected missingness, treat weight conservatively without interpolating data)
            held = w_cur > 1e-12
            if np.any(held & ~np.isfinite(r_t)):
                bad = [assets[j] for j in np.where(held & ~np.isfinite(r_t))[0]]
                raise RuntimeError(f"Held asset(s) {bad} had NaN return on {d_t} in arm {arm.arm_id}")

            r_safe = np.where(held, r_t, 0.0)
            gross_r = float(np.sum(w_cur * r_safe))
            # Exact multiplicative NAV update: pay rebalance cost at start of day t, then compound gross_r
            net_r = (1.0 - cost_t) * (1.0 + gross_r) - 1.0

            daily_gross[t] = gross_r
            daily_cost[t] = cost_t
            daily_to[t] = to_t
            daily_ret[t] = net_r

            # Buy-and-hold drift to end-of-day weights w_{t^-}
            denom = 1.0 + gross_r
            if denom > 1e-12:
                w_cur = (w_cur * (1.0 + r_safe)) / denom
            else:
                w_cur = np.zeros(n_assets, dtype=np.float64)

        # 2. At CLOSE of day t: if t is a rebalance decision date, solve using ONLY data <= t!
        if t in reb_indices and t < n_days - 1:
            exec_date = dates[t + 1].date()
            elig = find_eligible_assets(ret_matrix, t, window, assets, d_t, book_name, active_map)
            if not elig:
                # Fallback strictly to book if no sector has >= W days yet (e.g. Jan-Feb 2015 for W=250)
                if book_idx is not None and np.isfinite(ret_matrix[t, book_idx]):
                    elig = [book_idx]
                else:
                    raise RuntimeError(f"No eligible assets on {d_t} for W={window}")

            n_elig_hist[t + 1] = len(elig)
            r_win = ret_matrix[t - window + 1 : t + 1, :][:, elig]
            r_hist = ret_matrix[: t + 1, :][:, elig]

            # Build full-universe cost vectors for day t -> t+1
            cb_all = np.zeros(n_assets, dtype=np.float64)
            cs_all = np.zeros(n_assets, dtype=np.float64)
            for j, name in enumerate(assets):
                cb_all[j], cs_all[j] = get_asset_cost_rates(d_t, exec_date, name, book_name, cost_map)

            w_new_full = np.zeros(n_assets, dtype=np.float64)
            n_el = len(elig)

            if n_el == 1:
                w_sub = np.array([1.0], dtype=np.float64)
            elif arm.closed_form == "ew":
                w_sub = np.full(n_el, 1.0 / n_el, dtype=np.float64)
            elif arm.closed_form == "ivol":
                dvol = np.std(r_win, axis=0, ddof=1)
                w_sub = closed_form_inverse_vol(dvol)
            else:
                sigma_d, lw_sh = estimate_covariance(r_win, arm.cov_mode)
                if arm.cov_mode == "full":
                    shrinkage_hist.append(lw_sh)
                dvol = np.std(r_win, axis=0, ddof=1)
                mu_h = estimate_mu_holding(
                    r_hist, dvol, arm.mu_mode, h_days, prior_ic_monthly=prior_ic_monthly
                )
                Q = gamma * float(h_days) * sigma_d
                w0_sub = w_cur[elig] if initialized else np.full(n_el, 1.0 / n_el, dtype=np.float64)
                cb_sub = cb_all[elig] if initialized else np.zeros(n_el, dtype=np.float64)
                cs_sub = cs_all[elig] if initialized else np.zeros(n_el, dtype=np.float64)
                w_sub = solve_qp_simplex_l1(Q, mu_h, w0_sub, cb_sub, cs_sub)

            w_new_full[elig] = w_sub
            pending_w_target = w_new_full
            pending_cost_rates = (cb_all, cs_all)

    sl = slice(eval_start_idx, n_days)
    eval_dates = dates[sl]
    return {
        "arm_id": arm.arm_id,
        "label": arm.label,
        "window": window,
        "freq": freq,
        "gamma": gamma,
        "dates": eval_dates,
        "net_ret": daily_ret[sl],
        "gross_ret": daily_gross[sl],
        "cost": daily_cost[sl],
        "turnover": daily_to[sl],
        "weights": weight_hist[sl, :],
        "assets": list(assets),
        "mean_lw_shrinkage": float(np.mean(shrinkage_hist)) if shrinkage_hist else np.nan,
    }


def run_static_avg_weight_control(
    dates: pd.DatetimeIndex,
    assets: list[str],
    ret_matrix: np.ndarray,
    arm_result: dict[str, Any],
    *,
    book_name: str,
    window: int,
    freq: str,
    eval_start: dt.date,
    cost_map: dict[tuple[dt.date, str], tuple[float, float]],
    active_map: dict[tuple[dt.date, str], bool],
) -> dict[str, Any]:
    """Static realized-average-weight control `Static(w_bar)` (Ruling 1b & Gemini F6).

    Holds the arm's realized time-average weights statically (renormalized over active assets at
    each rebalance), paying exact ledger drift-rebalance costs. Isolates dynamic optimization
    from static asset-weight tilting.
    """
    n_days, n_assets = ret_matrix.shape
    w_bar_raw = np.nanmean(arm_result["weights"], axis=0)
    w_bar_raw = np.where(np.isfinite(w_bar_raw) & (w_bar_raw > 0.0), w_bar_raw, 0.0)
    if float(np.sum(w_bar_raw)) <= 0.0:
        w_bar_raw = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

    reb_indices = compute_rebalance_indices(dates, freq)
    eval_start_idx = int(np.where(dates >= pd.Timestamp(eval_start))[0][0])
    init_dec_idx = eval_start_idx - 1
    reb_indices = reb_indices | {init_dec_idx}
    book_idx = assets.index(book_name) if book_name in assets else None

    w_cur = np.zeros(n_assets, dtype=np.float64)
    initialized = False
    daily_ret = np.full(n_days, np.nan, dtype=np.float64)
    daily_cost = np.zeros(n_days, dtype=np.float64)
    daily_to = np.zeros(n_days, dtype=np.float64)
    pending_w: np.ndarray | None = None
    pending_rates: tuple[np.ndarray, np.ndarray] | None = None

    for t in range(init_dec_idx, n_days):
        d_t = dates[t].date()
        if t >= eval_start_idx:
            cost_t = 0.0
            to_t = 0.0
            if pending_w is not None:
                cb_all, cs_all = pending_rates  # type: ignore[misc]
                if not initialized:
                    initialized = True
                else:
                    dw = pending_w - w_cur
                    cost_t = float(np.sum(cb_all * np.maximum(dw, 0.0) + cs_all * np.maximum(-dw, 0.0)))
                    to_t = float(0.5 * np.sum(np.abs(dw)))
                w_cur = pending_w.copy()
                pending_w = None
                pending_rates = None

            r_t = ret_matrix[t, :]
            held = w_cur > 1e-12
            r_safe = np.where(held, r_t, 0.0)
            gross_r = float(np.sum(w_cur * r_safe))
            daily_ret[t] = (1.0 - cost_t) * (1.0 + gross_r) - 1.0
            daily_cost[t] = cost_t
            daily_to[t] = to_t
            denom = 1.0 + gross_r
            w_cur = (w_cur * (1.0 + r_safe)) / denom if denom > 1e-12 else np.zeros(n_assets)

        if t in reb_indices and t < n_days - 1:
            exec_date = dates[t + 1].date()
            elig = find_eligible_assets(ret_matrix, t, window, assets, d_t, book_name, active_map)
            if not elig and book_idx is not None:
                elig = [book_idx]
            cb_all = np.zeros(n_assets, dtype=np.float64)
            cs_all = np.zeros(n_assets, dtype=np.float64)
            for j, name in enumerate(assets):
                cb_all[j], cs_all[j] = get_asset_cost_rates(d_t, exec_date, name, book_name, cost_map)

            w_new = np.zeros(n_assets, dtype=np.float64)
            sub_w = w_bar_raw[elig]
            s = float(np.sum(sub_w))
            w_new[elig] = (sub_w / s) if s > 1e-12 else (1.0 / len(elig))
            pending_w = w_new
            pending_rates = (cb_all, cs_all)

    sl = slice(eval_start_idx, n_days)
    return {
        "arm_id": f"STATIC_{arm_result['arm_id']}",
        "dates": dates[sl],
        "net_ret": daily_ret[sl],
        "cost": daily_cost[sl],
        "turnover": daily_to[sl],
    }


def run_shuffled_mu_permutation_null(
    dates: pd.DatetimeIndex,
    assets: list[str],
    ret_matrix: np.ndarray,
    *,
    book_name: str,
    cov_mode: str,
    mu_mode: str,
    window: int,
    freq: str,
    eval_start: dt.date,
    cost_map: dict[tuple[dt.date, str], tuple[float, float]],
    active_map: dict[tuple[dt.date, str], bool],
    gamma: float = PRIMARY_GAMMA,
    prior_ic_monthly: float = PRIOR_IC_MONTHLY,
    n_perm: int = PERM_N_REPS,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Vectorized B-run shuffled-mu permutation null (Ruling 3: >= 500 permutations).

    At every rebalance date `t`, computes the exact causal `Sigma_H`, `mu_H`, and cost vectors,
    then generates `n_perm` independent random permutations of `mu_H` across the active assets
    and solves all `n_perm` full walk-forward trajectories in parallel!
    """
    n_days, n_assets = ret_matrix.shape
    h_days = HOLDING_DAYS[freq]
    reb_indices = compute_rebalance_indices(dates, freq)
    eval_start_idx = int(np.where(dates >= pd.Timestamp(eval_start))[0][0])
    init_dec_idx = eval_start_idx - 1
    reb_indices = reb_indices | {init_dec_idx}
    book_idx = assets.index(book_name) if book_name in assets else None

    rng = np.random.default_rng(seed)

    # W_cur: shape (n_assets, n_perm)
    W_cur = np.zeros((n_assets, n_perm), dtype=np.float64)
    initialized = False

    eval_len = n_days - eval_start_idx
    perm_rets = np.empty((eval_len, n_perm), dtype=np.float64)
    perm_to = np.zeros((eval_len, n_perm), dtype=np.float64)

    pending_W: np.ndarray | None = None
    pending_rates: tuple[np.ndarray, np.ndarray] | None = None

    for t in range(init_dec_idx, n_days):
        d_t = dates[t].date()

        if t >= eval_start_idx:
            e_i = t - eval_start_idx
            cost_vec = np.zeros(n_perm, dtype=np.float64)
            to_vec = np.zeros(n_perm, dtype=np.float64)
            if pending_W is not None:
                cb_all, cs_all = pending_rates  # type: ignore[misc]
                if not initialized:
                    initialized = True
                else:
                    dW = pending_W - W_cur
                    cost_vec = np.sum(
                        cb_all[:, None] * np.maximum(dW, 0.0) + cs_all[:, None] * np.maximum(-dW, 0.0),
                        axis=0,
                    )
                    to_vec = 0.5 * np.sum(np.abs(dW), axis=0)
                W_cur = pending_W
                pending_W = None
                pending_rates = None

            r_t = ret_matrix[t, :]
            r_safe = np.where(np.isfinite(r_t), r_t, 0.0)[:, None]
            gross_vec = np.sum(W_cur * r_safe, axis=0)
            perm_rets[e_i, :] = (1.0 - cost_vec) * (1.0 + gross_vec) - 1.0
            perm_to[e_i, :] = to_vec

            denom = np.maximum(1.0 + gross_vec, 1e-12)[None, :]
            W_cur = (W_cur * (1.0 + r_safe)) / denom

        if t in reb_indices and t < n_days - 1:
            exec_date = dates[t + 1].date()
            elig = find_eligible_assets(ret_matrix, t, window, assets, d_t, book_name, active_map)
            if not elig and book_idx is not None:
                elig = [book_idx]
            n_el = len(elig)

            cb_all = np.zeros(n_assets, dtype=np.float64)
            cs_all = np.zeros(n_assets, dtype=np.float64)
            for j, name in enumerate(assets):
                cb_all[j], cs_all[j] = get_asset_cost_rates(d_t, exec_date, name, book_name, cost_map)

            W_new = np.zeros((n_assets, n_perm), dtype=np.float64)
            if n_el == 1:
                W_new[elig[0], :] = 1.0
            else:
                r_win = ret_matrix[t - window + 1 : t + 1, :][:, elig]
                r_hist = ret_matrix[: t + 1, :][:, elig]
                sigma_d, _ = estimate_covariance(r_win, cov_mode)
                dvol = np.std(r_win, axis=0, ddof=1)
                mu_h = estimate_mu_holding(
                    r_hist, dvol, mu_mode, h_days, prior_ic_monthly=prior_ic_monthly
                )

                # Generate n_perm independent cross-sectional permutations of mu_h
                mu_perm = np.empty((n_el, n_perm), dtype=np.float64)
                for p in range(n_perm):
                    mu_perm[:, p] = rng.permutation(mu_h)

                Q = gamma * float(h_days) * sigma_d
                W0_sub = W_cur[elig, :] if initialized else np.full((n_el, n_perm), 1.0 / n_el, dtype=np.float64)
                cb_sub = cb_all[elig] if initialized else np.zeros(n_el, dtype=np.float64)
                cs_sub = cs_all[elig] if initialized else np.zeros(n_el, dtype=np.float64)
                W_sub = solve_qp_simplex_l1_batch(Q, mu_perm, W0_sub, cb_sub, cs_sub, tol=1e-7, max_iter=350)
                W_new[elig, :] = W_sub

            pending_W = W_new
            pending_rates = (cb_all, cs_all)

    # Summarize per-permutation metrics
    sqrt_252 = np.sqrt(252.0)
    mu_p = perm_rets.mean(axis=0)
    sd_p = perm_rets.std(axis=0, ddof=1)
    sr_p = np.where(sd_p > 0.0, mu_p / sd_p * sqrt_252, np.nan)
    ann_p = np.prod(1.0 + perm_rets, axis=0) ** (252.0 / eval_len) - 1.0
    to_p = perm_to.mean(axis=0) * 252.0

    # Also compute ex-2024-09..11 permutation Sharpes
    eval_dates = dates[eval_start_idx:]
    ex_mask = ~((eval_dates >= pd.Timestamp(EX_EPISODE_START)) & (eval_dates <= pd.Timestamp(EX_EPISODE_END)))
    pr_ex = perm_rets[ex_mask, :]
    sr_ex = np.where(pr_ex.std(axis=0, ddof=1) > 0.0, pr_ex.mean(axis=0) / pr_ex.std(axis=0, ddof=1) * sqrt_252, np.nan)

    return {
        "n_perm": int(n_perm),
        "seed": int(seed),
        "perm_sharpes": sr_p,
        "perm_sharpes_ex": sr_ex,
        "perm_ann_ret": ann_p,
        "perm_ann_to": to_p,
    }


def compute_metrics(
    net_ret: np.ndarray,
    turnover: np.ndarray | None = None,
    cost: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Net Ann, Ann Vol, MDD, Sharpe, Calmar, Avg Ann Turnover, Cost Drag."""
    r = np.asarray(net_ret, dtype=np.float64)
    n = len(r)
    if n == 0:
        return {
            "days": 0,
            "net_ann": np.nan,
            "ann_vol": np.nan,
            "mdd": np.nan,
            "sharpe": np.nan,
            "calmar": np.nan,
            "avg_ann_turnover": np.nan,
            "ann_cost_bps": np.nan,
        }
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    mdd = float(np.min(nav / peak - 1.0))
    net_ann = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0.0 else -1.0
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(252.0))
    sharpe = float(np.mean(r) / sd * np.sqrt(252.0)) if sd > 0.0 else np.nan
    calmar = float(net_ann / abs(mdd)) if mdd < 0.0 else np.nan
    avg_ann_to = float(np.mean(turnover) * 252.0) if turnover is not None and len(turnover) == n else 0.0
    ann_cost_bps = float(np.mean(cost) * 252.0 * 1e4) if cost is not None and len(cost) == n else 0.0
    return {
        "days": int(n),
        "net_ann": net_ann,
        "ann_vol": ann_vol,
        "mdd": mdd,
        "sharpe": sharpe,
        "calmar": calmar,
        "avg_ann_turnover": avg_ann_to,
        "ann_cost_bps": ann_cost_bps,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER adjustment for a list of raw p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def bootstrap_sharpe_contrast(
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    mean_block: float = BOOT_MEAN_BLOCK,
    n_boot: int = BOOT_N_REPS,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Paired stationary bootstrap Sharpe difference SR(a) - SR(b) + vol ratio."""
    res = stationary_bootstrap_sharpe_diff(
        r_a, r_b, mean_block=mean_block, n_boot=n_boot, seed=seed
    )
    vol_a = float(np.std(r_a, ddof=1) * np.sqrt(252.0))
    vol_b = float(np.std(r_b, ddof=1) * np.sqrt(252.0))
    res["ann_vol_a"] = vol_a
    res["ann_vol_b"] = vol_b
    res["vol_ratio_a_over_b"] = float(vol_a / vol_b) if vol_b > 0 else np.nan
    return res
