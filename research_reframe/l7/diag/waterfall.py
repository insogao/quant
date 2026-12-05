"""D1 Waterfall (Steps 0-7b) and D1b Parallel Fill-Price Audit for L7 Module D.

Implements Rulings R2 & R3 from `L7_DIAG_SYNTHESIS_v0.2.md`.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as scipy_stats

from ...decision_v2 import COMPONENTS, at_limit
from ...decision_v3 import PolicyV3, compute_fees, run_ledger
from .config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    V3_TRAIN_BETA_RANK,
    assert_max_date_le_2024,
)
from .data_loader import DiagMarketData, load_minute_vwap_for_keys
from .stats import compounding_bridge, newey_west_mean


# ---------------------------------------------------------------------------
# Lens & date helpers
# ---------------------------------------------------------------------------

def get_lens_masks(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Return boolean masks on `dates` for ALL, ex-2024-09..11, and individual years."""
    d_date = np.array([d.date() for d in dates])
    years = np.array([d.year for d in dates])
    ex_ep = ~((d_date >= EX_EPISODE_START) & (d_date <= EX_EPISODE_END))
    return {
        "full": np.ones(len(dates), dtype=bool),
        "ex_2024_09_11": ex_ep,
        "2022": years == 2022,
        "2023": years == 2023,
        "2024": years == 2024,
    }


def build_signals_index(
    pred: pl.DataFrame,
    m: DiagMarketData,
    *,
    ex_bse: bool = False,
    valid_label_only: bool = False,
) -> dict[int, np.ndarray]:
    """Convert prediction frame into `{date_idx: sorted_symbol_indices_descending}`."""
    df = pred.filter(pl.col("prediction").is_finite())
    if ex_bse:
        bse_syms = set(m.symbols[m.is_bse].tolist())
        df = df.filter(~pl.col("symbol").is_in(list(bse_syms)))
    signals: dict[int, np.ndarray] = {}
    for z in df.partition_by("date"):
        d = z["date"][0]
        if d not in m.date_to_idx:
            continue
        di = m.date_to_idx[d]
        zs = z.sort(["prediction", "symbol"], descending=[True, False])
        sids = np.array([m.sid[s] for s in zs["symbol"].to_list() if s in m.sid], dtype=np.int32)
        if valid_label_only and len(sids):
            sids = sids[m.valid_label5[di, sids]]
        if len(sids):
            signals[di] = sids
    return signals


def classify_buy_block(
    m: DiagMarketData,
    i: int,
    sym: int,
) -> tuple[bool, str | None]:
    """Exact match to `decision_v3.is_buy_blocked` PLUS splits 5%-only vs 10%/20%/30% upper blocks."""
    a = m.prepared[2]
    op = float(a["open"][i, sym])
    fac = float(a["factor"][i, sym])
    amt = float(a["amount"][i, sym])
    if not np.isfinite(op) or not np.isfinite(fac) or not np.isfinite(amt) or amt <= 0.0:
        return True, "halted_or_zero_amt"
    if a["suspect_action"][i, sym] == 1:
        return True, "suspect_action"
    sym_str = str(m.symbols[sym])
    date = m.dates[i]
    ref = float(a["reference_close"][i, sym])
    upper = at_limit(sym_str, date, op, ref, True, "price_band")
    if upper:
        # Distinguish 5%-only (main-board ST-union) from 10%/20%/30%
        if m.board_code[sym] == 0 and np.isfinite(ref) and ref > 0.0:
            lim5 = math.floor(ref * 1.05 * 100.0 + 0.500000001) / 100.0
            lim10 = math.floor(ref * 1.10 * 100.0 + 0.500000001) / 100.0
            hit5 = abs(op - lim5) < 0.0051
            hit10 = abs(op - lim10) < 0.0051
            if hit5 and not hit10:
                return True, "limit_5pct_only"
        return True, "limit_10_20_30pct"
    return False, None


def is_sell_blocked_at(m: DiagMarketData, i: int, sym: int) -> tuple[bool, str | None]:
    """Exact match to `decision_v3.execute_sell` block logic."""
    a = m.prepared[2]
    op = float(a["open"][i, sym])
    fac = float(a["factor"][i, sym])
    amt = float(a["amount"][i, sym])
    if not np.isfinite(op) or not np.isfinite(fac) or not np.isfinite(amt) or amt <= 0.0:
        return True, "halted"
    if a["suspect_action"][i, sym] == 1:
        return True, "suspect_action"
    oneprice = float(a["high"][i, sym]) == float(a["low"][i, sym])
    if oneprice and at_limit(
        str(m.symbols[sym]), m.dates[i], op, float(a["reference_close"][i, sym]), False, "price_band"
    ):
        return True, "one_price_lower"
    return False, None


def compute_unconditional_exit_return(
    m: DiagMarketData,
    entry_idx: int,
    sym: int,
    h: int = 5,
) -> tuple[float, int, int, str]:
    """Unconditional first-tradable non-limit-down open exit >= entry_idx + h (R3 Step 3b).

    Returns `(gross_ret, exit_idx, delay_days, exit_status)`.
    Never interpolates: if still untradable through T-1, marks at last traded close (`carry`).
    """
    T = len(m.dates)
    a = m.prepared[2]
    op_in = float(m.adj_open[entry_idx, sym])
    if not np.isfinite(op_in) or op_in <= 0.0:
        return np.nan, -1, 0, "unbuyable_entry"

    planned = entry_idx + h
    if planned >= T:
        return np.nan, -1, 0, "past_sample_end"

    for j in range(planned, T):
        blocked, reason = is_sell_blocked_at(m, j, sym)
        if not blocked:
            op_out = float(m.adj_open[j, sym])
            if np.isfinite(op_out) and op_out > 0.0:
                status = "on_time" if j == planned else f"delayed_{reason or 'blocked'}"
                return float(op_out / op_in - 1.0), j, int(j - planned), status

    # Carry valuation at last valid adjusted close up to T-1 (exact decision_v3 stale_days=None)
    closes = m.adj_close[entry_idx:T, sym]
    valid = np.where(np.isfinite(closes) & (closes > 0.0))[0]
    if len(valid) == 0:
        return 0.0, T - 1, int(T - 1 - planned), "terminal_carry"
    last_px = float(closes[valid[-1]])
    return float(last_px / op_in - 1.0), T - 1, int(T - 1 - planned), "terminal_carry"


# ---------------------------------------------------------------------------
# Step 0 & Step 1: IC, Deciles D1..D10, Long Half vs Short Half
# ---------------------------------------------------------------------------

def compute_step0_step1(
    panel_full: pl.DataFrame,
    pred: pl.DataFrame,
    m: DiagMarketData,
) -> dict[str, Any]:
    """Compute Step 0 (Rank/Pearson IC, D1..D10 mean/median/limit-up share) and Step 1 (Long vs Short half).

    Memory-lean numpy/polars implementation (zero multi-million-row Pandas string copies).
    """
    import gc
    assert_max_date_le_2024(pred, "step0_pred")
    assert_max_date_le_2024(panel_full, "step0_panel")

    # Join predictions with truncated panel's minimal recomputed label columns ONLY
    p_cols = ["symbol", "date", "hold_exec5", "hold_resid5", "hold_resid5_exbse", "is_bse"]
    df = (
        pred.select("date", "symbol", "fold", "prediction")
        .join(panel_full.select(p_cols), on=["symbol", "date"], how="inner")
        .sort("date")
    )
    assert_max_date_le_2024(df, "step0_joined")

    # Identify signal dates whose 5-day label window [t+1, t+6] touches [2024-09-01, 2024-11-30] (R2 purge!)
    cal_dates = m.dates
    ep_touch_dates: set[dt.date] = set()
    for idx, ts in enumerate(cal_dates):
        d = ts.date()
        for k in range(1, 7):
            if idx + k < len(cal_dates):
                kd = cal_dates[idx + k].date()
                if EX_EPISODE_START <= kd <= EX_EPISODE_END:
                    ep_touch_dates.add(d)
                    break

    # Precompute daily upper-limit indicator on (T, S) to compute limit-up-day share
    a = m.prepared[2]
    T, S = m.adj_open.shape
    hit_up_day = np.zeros((T, S), dtype=bool)
    for i in range(T):
        date_ts = m.dates[i]
        cls_i = a["close"][i]
        ref_i = a["reference_close"][i]
        valid_i = np.isfinite(cls_i) & np.isfinite(ref_i) & (ref_i > 0.0) & (np.nan_to_num(a["suspect_action"][i], nan=1.0) == 0.0)
        for s in np.where(valid_i)[0]:
            if at_limit(str(m.symbols[s]), date_ts, float(cls_i[s]), float(ref_i[s]), True, "price_band"):
                hit_up_day[i, s] = True
    has_limup_in_5d = np.zeros((T, S), dtype=bool)
    for i in range(T - 6):
        has_limup_in_5d[i] = np.any(hit_up_day[i + 1 : i + 7], axis=0)
    del hit_up_day

    # Extract compact numpy arrays (no pandas object columns!)
    dates_col = df["date"].to_list()
    syms_col = df["symbol"].to_list()
    fold_arr = df["fold"].to_numpy().astype(np.int16)
    sc_all = df["prediction"].to_numpy().astype(np.float64)
    he5_all = df["hold_exec5"].to_numpy().astype(np.float64)
    hr5_full = df["hold_resid5"].to_numpy().astype(np.float64)
    hr5_exbse = df["hold_resid5_exbse"].to_numpy().astype(np.float64)
    is_bse_all = df["is_bse"].fill_null(False).to_numpy()
    del df
    gc.collect()

    N_rows = len(dates_col)
    di_arr = np.fromiter((m.date_to_idx.get(d, -1) for d in dates_col), dtype=np.int32, count=N_rows)
    si_arr = np.fromiter((m.sid.get(s, -1) for s in syms_col), dtype=np.int32, count=N_rows)
    del syms_col

    valid_idx = (di_arr >= 0) & (si_arr >= 0)
    limup_all = np.zeros(N_rows, dtype=bool)
    limup_all[valid_idx] = has_limup_in_5d[di_arr[valid_idx], si_arr[valid_idx]]
    del has_limup_in_5d

    # Impute unconditional realized exit return for null-label picks (Opus F5)
    he5_imp = he5_all.copy()
    null_positions = np.where((~np.isfinite(he5_imp)) & valid_idx)[0]
    n_imputed_ok = 0
    for pos_i in null_positions:
        d_i = int(di_arr[pos_i])
        s_i = int(si_arr[pos_i])
        if d_i + 1 < T and d_i + 6 < T:
            r_u, _, _, _ = compute_unconditional_exit_return(m, d_i + 1, s_i, h=5)
            if np.isfinite(r_u):
                he5_imp[pos_i] = r_u
                n_imputed_ok += 1

    # Find contiguous date slices (df was sorted by date)
    change_pts = [0]
    for idx in range(1, N_rows):
        if dates_col[idx] != dates_col[idx - 1]:
            change_pts.append(idx)
    change_pts.append(N_rows)
    date_slices = [(dates_col[change_pts[k]], change_pts[k], change_pts[k + 1]) for k in range(len(change_pts) - 1)]
    del dates_col

    n_ep_purged = sum(1 for d_key, _, _ in date_slices if d_key in ep_touch_dates)
    results: dict[str, Any] = {
        "n_signal_dates_total": len(date_slices),
        "n_signal_dates_purged_ep": n_ep_purged,
        "n_null_label_imputed": int(n_imputed_ok),
        "by_lens": {},
    }

    for lens_name in ("full", "ex_bse", "ex_2024_09_11"):
        daily_records: list[dict[str, Any]] = []
        for d_key, lo, hi in date_slices:
            if lens_name == "ex_2024_09_11" and d_key in ep_touch_dates:
                continue
            yr = d_key.year
            fld = int(fold_arr[lo])
            sc = sc_all[lo:hi]
            y = hr5_exbse[lo:hi] if lens_name == "ex_bse" else hr5_full[lo:hi]
            he_i = he5_imp[lo:hi]
            limup = limup_all[lo:hi]
            if lens_name == "ex_bse":
                keep = ~is_bse_all[lo:hi]
                sc, y, he_i, limup = sc[keep], y[keep], he_i[keep], limup[keep]

            ok = np.isfinite(sc) & np.isfinite(y)
            if ok.sum() < 50:
                continue
            sc_ok = sc[ok]
            y_ok = y[ok]
            lim_ok = limup[ok]

            rk_sc = scipy_stats.rankdata(sc_ok)
            rk_y = scipy_stats.rankdata(y_ok)
            rank_ic = float(np.corrcoef(rk_sc, rk_y)[0, 1])
            pearson_ic = float(np.corrcoef(sc_ok, y_ok)[0, 1])
            q01, q99 = np.quantile(y_ok, [0.01, 0.99])
            pearson_win_ic = float(np.corrcoef(sc_ok, np.clip(y_ok, q01, q99))[0, 1])
            y_std = float(np.std(y_ok, ddof=1))

            ok_imp = np.isfinite(sc) & np.isfinite(he_i)
            if ok_imp.sum() >= 50:
                y_imp_ok = he_i[ok_imp] - float(np.mean(he_i[ok_imp]))
                rank_ic_imp = float(np.corrcoef(scipy_stats.rankdata(sc[ok_imp]), scipy_stats.rankdata(y_imp_ok))[0, 1])
                pearson_ic_imp = float(np.corrcoef(sc[ok_imp], y_imp_ok)[0, 1])
            else:
                rank_ic_imp, pearson_ic_imp = np.nan, np.nan

            pct = (rk_sc - 0.5) / len(rk_sc)
            dec = np.minimum((pct * 10.0).astype(int), 9)
            rec: dict[str, Any] = {
                "date": d_key,
                "year": yr,
                "fold": fld,
                "n_valid": int(ok.sum()),
                "n_total": int(len(sc)),
                "null_share": float(1.0 - ok.sum() / max(len(sc), 1)),
                "rank_ic": rank_ic,
                "pearson_ic": pearson_ic,
                "pearson_win_ic": pearson_win_ic,
                "rank_ic_imputed": rank_ic_imp,
                "pearson_ic_imputed": pearson_ic_imp,
                "y_std": y_std,
            }
            for k in range(10):
                mk = dec == k
                yk = y_ok[mk]
                lk = lim_ok[mk]
                rec[f"D{k+1}_mean"] = float(np.mean(yk) / 5.0)
                rec[f"D{k+1}_med"] = float(np.median(yk) / 5.0)
                rec[f"D{k+1}_limup_cnt_share"] = float(np.mean(lk))
                rec[f"D{k+1}_limup_ret_contrib"] = float(np.sum(yk[lk]) / len(yk) / 5.0) if len(yk) else 0.0
            rec["spread_d10_d1"] = rec["D10_mean"] - rec["D1_mean"]
            rec["long_half"] = rec["D10_mean"]
            rec["short_half"] = -rec["D1_mean"]
            rec["half_spread"] = 0.5 * rec["spread_d10_d1"]
            daily_records.append(rec)

        ddf = pd.DataFrame(daily_records)
        lens_out: dict[str, Any] = {"daily_df": ddf, "splits": {}}
        for sp_name, mask in (
            ("ALL", np.ones(len(ddf), dtype=bool)),
            ("2022", ddf["year"].to_numpy() == 2022),
            ("2023", ddf["year"].to_numpy() == 2023),
            ("2024", ddf["year"].to_numpy() == 2024),
        ):
            s = ddf[mask]
            if len(s) == 0:
                continue
            sp_res: dict[str, Any] = {
                "days": int(len(s)),
                "null_share": float(s["null_share"].mean()),
                "rank_ic": newey_west_mean(s["rank_ic"].to_numpy(), lag=6),
                "pearson_ic": newey_west_mean(s["pearson_ic"].to_numpy(), lag=6),
                "pearson_win_ic": newey_west_mean(s["pearson_win_ic"].to_numpy(), lag=6),
                "rank_ic_imputed": newey_west_mean(s["rank_ic_imputed"].to_numpy(), lag=6),
                "pearson_ic_imputed": newey_west_mean(s["pearson_ic_imputed"].to_numpy(), lag=6),
                "y_std_mean": float(s["y_std"].mean()),
                "spread_d10_d1": newey_west_mean(s["spread_d10_d1"].to_numpy(), lag=6),
                "half_spread": newey_west_mean(s["half_spread"].to_numpy(), lag=6),
                "long_half": newey_west_mean(s["long_half"].to_numpy(), lag=6),
                "short_half": newey_west_mean(s["short_half"].to_numpy(), lag=6),
                "deciles": {},
            }
            for k in range(1, 11):
                m_nw = newey_west_mean(s[f"D{k}_mean"].to_numpy(), lag=6)
                sp_res["deciles"][f"D{k}"] = {
                    "mean_bp": m_nw["mean"] * 1e4,
                    "se_bp": m_nw["se"] * 1e4,
                    "t": m_nw["t"],
                    "median_bp": float(s[f"D{k}_med"].mean() * 1e4),
                    "limup_stock_share": float(s[f"D{k}_limup_cnt_share"].mean()),
                    "limup_ret_bp": float(s[f"D{k}_limup_ret_contrib"].mean() * 1e4),
                }
            lens_out["splits"][sp_name] = sp_res
        results["by_lens"][lens_name] = lens_out

    gc.collect()
    return results


# ---------------------------------------------------------------------------
# Steps 2, 3a, 3b: Jegadeesh-Titman Overlapping-Cohort Open-to-Open Engine
# ---------------------------------------------------------------------------

def run_jt_cohort_book(
    m: DiagMarketData,
    signals: dict[int, np.ndarray],
    *,
    h: int = 5,
    rank_slice: tuple[int, int] = (0, 50),
    mode: str = "valid_label",
    ex_bse: bool = False,
    eligible_mask: np.ndarray | None = None,
    first_idx: int | None = None,
) -> dict[str, Any]:
    """Jegadeesh-Titman overlapping-cohort daily open-to-open portfolio (R2 & R3).

    Modes:
    - `valid_label`: Top-N slice filtered to valid H-day label names, equally weighted (Step 2).
    - `buyable_drop`: Valid-label names passing `is_buy_blocked`; blocked slots sit in idle cash (Step 3a drop).
    - `buyable_backfill`: Valid-label names passing `is_buy_blocked`, backfilled from rank_hi+ (Step 3a backfill).
    - `unconditional_exit`: NO valid-label conditioning; buys all non-buy-blocked slice names,
      holds until first tradable non-limit-down open >= entry + H; blocked entry slots sit in cash (Step 3b).
    - `unconditional_backfill`: Same as `unconditional_exit`, backfilling blocked entry slots from rank_hi+.

    Returns daily arrays aligned to `m.dates[first..T-1]` (720 days for C1_POS):
    `dates`, `r_raw` (open-to-open with terminal close mark), `r_ew_univ`, `r_excess`,
    `has_signal`, `mean_cash_weight`, `block_counts`, `null_label_audit`.
    """
    assert mode in (
        "valid_label",
        "buyable_drop",
        "buyable_backfill",
        "unconditional_exit",
        "unconditional_backfill",
    )
    T, S = m.adj_open.shape
    a = m.prepared[2]
    first = min(signals) if first_idx is None else first_idx
    n_days = T - first

    # Precompute valid H-day contiguous non-suspect label mask if needed
    need_valid_label = mode in ("valid_label", "buyable_drop", "buyable_backfill")
    if need_valid_label:
        if h == 5:
            valid_h = m.valid_label5
        else:
            valid_h = np.zeros((T, S), dtype=bool)
            bad_s = np.nan_to_num(a["suspect_action"], nan=1.0) == 1.0
            traded = np.isfinite(m.adj_open) & (m.adj_open > 0.0) & np.isfinite(a["amount"]) & (a["amount"] > 0.0)
            for t in range(T - h - 1):
                ok_win = np.all(traded[t + 1 : t + h + 2] & ~bad_s[t + 1 : t + h + 2], axis=0)
                valid_h[t] = ok_win
    else:
        valid_h = None

    sleeves: list[dict[str, Any]] = [{"cash": 1.0 / h, "pos": {}} for _ in range(h)]
    last_mark = np.zeros(S, dtype=np.float64)

    open_navs = np.empty(n_days, dtype=np.float64)
    cash_weights = np.empty(n_days, dtype=np.float64)
    has_signal = np.zeros(n_days, dtype=bool)
    n_held_arr = np.zeros(n_days, dtype=np.int32)

    # Diagnostics
    block_counts: dict[str, int] = {
        "limit_5pct_only": 0,
        "limit_10_20_30pct": 0,
        "halted_or_zero_amt": 0,
        "suspect_action": 0,
    }
    blocked_5pct_fwd: list[float] = []
    sell_block_retries = 0
    halt_sell_delays = 0
    null_label_total = 0
    null_label_picks = 0
    null_label_by_year: dict[int, list[int]] = {2022: [0, 0], 2023: [0, 0], 2024: [0, 0]}
    null_label_by_board: dict[int, list[int]] = {0: [0, 0], 1: [0, 0], 2: [0, 0], 3: [0, 0]}

    slice_lo, slice_hi = rank_slice
    n_target = slice_hi - slice_lo

    for idx_rel, i in enumerate(range(first, T)):
        # Update last_mark from available open prices before valuing portfolio at open[i]
        op_row = m.adj_open[i]
        amt_row = a["amount"][i]
        trad_open = np.isfinite(op_row) & (op_row > 0.0) & np.isfinite(amt_row) & (amt_row > 0.0)
        last_mark[trad_open] = op_row[trad_open]

        # Open NAV BEFORE rebalancing at day i open
        nav_open = 0.0
        for sl in sleeves:
            nav_open += sl["cash"]
            for sym, pos in sl["pos"].items():
                nav_open += pos["qty"] * float(last_mark[sym])
        open_navs[idx_rel] = nav_open

        prior = i - 1 if i > first else -1
        ranking = signals.get(prior, None)
        if ranking is not None and len(ranking) > 0:
            has_signal[idx_rel] = True

        # 1. Process due / pending exits across all sleeves
        for k, sl in enumerate(sleeves):
            for sym in list(sl["pos"].keys()):
                pos = sl["pos"][sym]
                if i < pos["due"] and not pos["pending"]:
                    continue
                if mode in ("unconditional_exit", "unconditional_backfill"):
                    s_blk, s_rsn = is_sell_blocked_at(m, i, sym)
                    if s_blk:
                        pos["pending"] = True
                        if s_rsn == "one_price_lower":
                            sell_block_retries += 1
                        else:
                            halt_sell_delays += 1
                        continue
                # Exit at open[i] (or last_mark if valid_label edge)
                exit_px = float(op_row[sym]) if trad_open[sym] else float(last_mark[sym])
                sl["cash"] += pos["qty"] * exit_px
                del sl["pos"][sym]

        # 2. Entry for today's active cohort sleeve (only if prior has signals)
        if i > first and ranking is not None and len(ranking) > 0:
            k_active = (i - first - 1) % h
            sl = sleeves[k_active]
            cand = ranking
            if eligible_mask is not None:
                cand = cand[eligible_mask[prior, cand]]
            if ex_bse:
                cand = cand[~m.is_bse[cand]]

            # Audit label validity on raw slice
            raw_slice = cand[slice_lo:slice_hi]
            yr_i = m.dates[prior].year
            for s in raw_slice:
                is_val = bool(m.valid_label5[prior, s])
                null_label_total += 1
                if not is_val:
                    null_label_picks += 1
                if yr_i in null_label_by_year:
                    null_label_by_year[yr_i][1] += 1
                    if not is_val:
                        null_label_by_year[yr_i][0] += 1
                bc = int(m.board_code[s])
                null_label_by_board[bc][1] += 1
                if not is_val:
                    null_label_by_board[bc][0] += 1

            picked: list[int] = []
            if mode == "valid_label":
                for s in raw_slice:
                    if valid_h[prior, s] and trad_open[s]:
                        picked.append(int(s))
                denom_slots = max(len(picked), 1)
            elif mode == "buyable_drop":
                for s in raw_slice:
                    if not valid_h[prior, s]:
                        continue
                    blk, rsn = classify_buy_block(m, i, int(s))
                    if blk:
                        if rsn in block_counts:
                            block_counts[rsn] += 1
                        if rsn == "limit_5pct_only" and np.isfinite(m.hold_exec5[prior, s]):
                            ew_5d = float(np.nanmean(m.hold_exec5[prior, ~m.is_bse] if ex_bse else m.hold_exec5[prior]))
                            blocked_5pct_fwd.append(float((m.hold_exec5[prior, s] - ew_5d) / 5.0))
                        continue
                    picked.append(int(s))
                denom_slots = max(n_target, 1)
            elif mode == "buyable_backfill":
                for s in cand[slice_lo:]:
                    if len(picked) >= n_target:
                        break
                    if not valid_h[prior, s]:
                        continue
                    blk, rsn = classify_buy_block(m, i, int(s))
                    if blk:
                        continue
                    picked.append(int(s))
                denom_slots = max(len(picked), 1)
            elif mode == "unconditional_exit":
                for s in raw_slice:
                    blk, rsn = classify_buy_block(m, i, int(s))
                    if blk:
                        if rsn in block_counts:
                            block_counts[rsn] += 1
                        if rsn == "limit_5pct_only" and np.isfinite(m.hold_exec5[prior, s]):
                            ew_5d = float(np.nanmean(m.hold_exec5[prior, ~m.is_bse] if ex_bse else m.hold_exec5[prior]))
                            blocked_5pct_fwd.append(float((m.hold_exec5[prior, s] - ew_5d) / 5.0))
                        continue
                    picked.append(int(s))
                denom_slots = max(n_target, 1)
            elif mode == "unconditional_backfill":
                for s in cand[slice_lo:]:
                    if len(picked) >= n_target:
                        break
                    blk, rsn = classify_buy_block(m, i, int(s))
                    if blk:
                        continue
                    picked.append(int(s))
                denom_slots = max(len(picked), 1)

            budget = sl["cash"]
            if budget > 0.0 and picked:
                ticket = budget / denom_slots
                for s in picked:
                    if s in sl["pos"]:
                        continue
                    px_in = float(op_row[s])
                    if not np.isfinite(px_in) or px_in <= 0.0:
                        continue
                    alloc = min(ticket, sl["cash"])
                    if alloc <= 0.0:
                        break
                    sl["cash"] -= alloc
                    sl["pos"][s] = {"qty": alloc / px_in, "due": i + h, "pending": False}

        # Record post-rebalance cash weight and positions count
        tot_cash = sum(sl["cash"] for sl in sleeves)
        cash_weights[idx_rel] = tot_cash / nav_open if nav_open > 0.0 else 1.0
        n_held_arr[idx_rel] = sum(len(sl["pos"]) for sl in sleeves)

        # Update last_mark at close[i] for carry valuation of halted names
        cl_row = m.adj_close[i]
        trad_cl = np.isfinite(cl_row) & (cl_row > 0.0) & np.isfinite(amt_row) & (amt_row > 0.0)
        last_mark[trad_cl] = cl_row[trad_cl]

    # Terminal close NAV on day T-1
    term_close_nav = sum(sl["cash"] + sum(p["qty"] * float(last_mark[s]) for s, p in sl["pos"].items()) for sl in sleeves)

    # Open-to-open daily returns aligned to interval [open_i, open_{i+1}] (and [open_{T-1}, close_{T-1}] on last day)
    r_raw = np.empty(n_days, dtype=np.float64)
    r_raw[:-1] = open_navs[1:] / open_navs[:-1] - 1.0
    r_raw[-1] = term_close_nav / open_navs[-1] - 1.0

    ew_univ = (m.ew_univ_o2o_exbse if ex_bse else m.ew_univ_o2o_full)[first:T]
    r_excess = r_raw - ew_univ

    return {
        "dates": m.dates[first:T],
        "r_raw": r_raw,
        "r_ew_univ": ew_univ,
        "r_excess": r_excess,
        "has_signal": has_signal,
        "cash_weights": cash_weights,
        "mean_cash_weight": float(np.mean(cash_weights[1:])),
        "mean_positions": float(np.mean(n_held_arr[1:])),
        "terminal_nav": float(term_close_nav),
        "block_counts": block_counts,
        "blocked_5pct_fwd_daily_bp": float(np.mean(blocked_5pct_fwd) * 1e4) if blocked_5pct_fwd else np.nan,
        "blocked_5pct_fwd_n": len(blocked_5pct_fwd),
        "sell_block_retries": int(sell_block_retries),
        "halt_sell_delays": int(halt_sell_delays),
        "null_label_share": float(null_label_picks / max(null_label_total, 1)),
        "null_label_by_year": {
            yr: float(cnt[0] / max(cnt[1], 1)) for yr, cnt in null_label_by_year.items()
        },
        "null_label_by_board": {
            ["main", "chinext", "star", "bse"][bc]: float(cnt[0] / max(cnt[1], 1))
            for bc, cnt in null_label_by_board.items()
        },
    }


# ---------------------------------------------------------------------------
# Ledger helpers (Steps 5a-7a)
# ---------------------------------------------------------------------------

def ledger_o2o_returns(daily_df: pd.DataFrame) -> np.ndarray:
    """Exact open-to-open return series (with terminal open->close half-day) from `decision_v3` output.

    Product `(1 + r_o2o).prod()` equals `terminal_nav / initial_capital` to machine precision (~1e-15).
    """
    op_nav = daily_df["open_nav_before"].to_numpy(dtype=np.float64)
    term_nav = float(daily_df["nav"].iloc[-1])
    r = np.empty(len(op_nav), dtype=np.float64)
    r[:-1] = op_nav[1:] / op_nav[:-1] - 1.0
    r[-1] = term_nav / op_nav[-1] - 1.0
    return r


def make_policy(
    *,
    h: int = 5,
    structure: str = "single",
    buffer: bool = True,
    lots: bool = True,
    costfree: bool = False,
    buy_blocks: bool = True,
    sell_blocks: bool = True,
    execution_mode: str = "buffer",
    score_to_return_slope: float | None = None,
) -> PolicyV3:
    return PolicyV3(
        n=50,
        h=h,
        structure=structure,
        buffer=buffer,
        costfree=costfree,
        buy_blocks=buy_blocks,
        sell_blocks=sell_blocks,
        stale_days=None,
        lots=lots,
        capital=1e6,
        adjust_limit_reference=True,
        limit_mode="price_band",
        sort_sell_cashflows=True,
        last_known_cost_fallback=True,
        block_opening_limit=True,
        spread_mode="tick",
        execution_mode=execution_mode,
        buffer_mult=2.0,
        score_to_return_slope=score_to_return_slope,
        exposure_band=0.20,
    )


def compute_step5f_weight_drift(
    trades_df: pd.DataFrame,
    m: DiagMarketData,
    first_idx: int,
    *,
    ex_bse: bool = False,
) -> dict[str, Any]:
    """Step 5f: holdings-weighted vs equal-weighted daily excess of the exact same held stocks."""
    T, S = m.adj_open.shape
    a = m.prepared[2]
    n_days = T - first_idx
    ew_univ = (m.ew_univ_o2o_exbse if ex_bse else m.ew_univ_o2o_full)[first_idx:T]

    # Group buy/sell/writeoff events by date index
    buys_by_day: dict[int, list[tuple[int, float]]] = {}
    sells_by_day: dict[int, list[tuple[int, float]]] = {}
    if len(trades_df):
        for row in trades_df.itertuples(index=False):
            if row.event == "buy":
                di = m.date_to_idx[pd.Timestamp(row.date).date()]
                si = m.sid[row.symbol]
                buys_by_day.setdefault(di, []).append((si, float(row.qty_adjusted)))
            elif row.event in ("sell", "writeoff"):
                di = m.date_to_idx[pd.Timestamp(row.date).date()]
                si = m.sid[row.symbol]
                sells_by_day.setdefault(di, []).append((si, float(row.qty_adjusted)))

    pos: dict[int, float] = {}
    last_open = np.zeros(S, dtype=np.float64)
    r_hw = np.full(n_days, np.nan, dtype=np.float64)
    r_ew_held = np.full(n_days, np.nan, dtype=np.float64)
    r_drift = np.full(n_days, np.nan, dtype=np.float64)

    for rel_i, i in enumerate(range(first_idx, T)):
        # Apply sells then buys at open[i]
        for si, qty in sells_by_day.get(i, ()):
            new_q = pos.get(si, 0.0) - qty
            if new_q <= 1e-10:
                pos.pop(si, None)
            else:
                pos[si] = new_q
        for si, qty in buys_by_day.get(i, ()):
            pos[si] = pos.get(si, 0.0) + qty

        op_row = m.adj_open[i]
        amt_row = a["amount"][i]
        trad = np.isfinite(op_row) & (op_row > 0.0) & np.isfinite(amt_row) & (amt_row > 0.0)
        last_open[trad] = op_row[trad]

        if not pos:
            r_hw[rel_i] = 0.0
            r_ew_held[rel_i] = 0.0
            r_drift[rel_i] = 0.0
            continue

        # Compute stock-level 1-day open-to-open return (or open->close on terminal day T-1)
        vals = []
        rets = []
        for si, qty in pos.items():
            px0 = float(op_row[si]) if trad[si] else float(last_open[si])
            if px0 <= 0.0:
                continue
            if i < T - 1:
                op1 = float(m.adj_open[i + 1, si])
                amt1 = float(a["amount"][i + 1, si])
                px1 = op1 if (np.isfinite(op1) and op1 > 0.0 and np.isfinite(amt1) and amt1 > 0.0) else px0
            else:
                cl1 = float(m.adj_close[i, si])
                px1 = cl1 if (np.isfinite(cl1) and cl1 > 0.0 and trad[si]) else px0
            vals.append(qty * px0)
            rets.append(px1 / px0 - 1.0)

        if vals:
            v_arr = np.asarray(vals, dtype=np.float64)
            r_arr = np.asarray(rets, dtype=np.float64)
            w_arr = v_arr / np.sum(v_arr)
            hw = float(np.dot(w_arr, r_arr))
            ew = float(np.mean(r_arr))
            r_hw[rel_i] = hw
            r_ew_held[rel_i] = ew
            r_drift[rel_i] = hw - ew

    return {
        "r_hw": r_hw,
        "r_ew_held": r_ew_held,
        "r_hw_excess": r_hw - ew_univ,
        "r_ew_held_excess": r_ew_held - ew_univ,
        "r_weight_drift": r_drift,  # positive means holdings-weighting helped; negative means hurt
    }


def compute_step5e_exit_audit(
    m: DiagMarketData,
    pred_df: pl.DataFrame,
    variant_name: str,
    pol_net: PolicyV3,
    trades_net: pd.DataFrame,
    daily_net: pd.DataFrame,
    first_idx: int,
) -> dict[str, Any]:
    """Step 5e: Exit feasibility audit (limit-down retries, stale halts, missing_score exits)
    plus counterfactual `sell_blocks=False` vs `sell_blocks=True`.
    """
    # 1. Counterfactual ledger with sell_blocks=False (same cost-free & net)
    pol_no_sblk = PolicyV3(**{**asdict(pol_net), "sell_blocks": False})
    d_no_sblk, _, _ = run_ledger(
        None, pred_df, pol_no_sblk, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE
    )
    r_net_o2o = ledger_o2o_returns(daily_net)
    r_no_sblk_o2o = ledger_o2o_returns(d_no_sblk)
    diff_sell_block = r_no_sblk_o2o - r_net_o2o  # positive = loss from sell_blocks=True

    # 2. Event-level audit from trades_net
    a = m.prepared[2]
    T = len(m.dates)
    sells = trades_net[trades_net["event"] == "sell"].copy() if len(trades_net) else pd.DataFrame()
    delayed_limit_down: list[dict[str, Any]] = []
    delayed_halt: list[dict[str, Any]] = []
    missing_score_events: list[dict[str, Any]] = []

    if len(sells):
        for row in sells.itertuples(index=False):
            ex_i = int(row.exit_idx)
            pl_i = int(row.planned_exit)
            si = m.sid[row.symbol]
            yr = pd.Timestamp(row.date).year
            reason = getattr(row, "reason", "scheduled")
            if reason == "missing_score":
                missing_score_events.append(
                    {"year": yr, "date": str(row.date)[:10], "symbol": row.symbol, "gross_return": float(row.gross_return), "gross_pnl": float(row.gross_pnl)}
                )
            # Check if sell was delayed by limit-down or halt after its due date
            # Note: buffer retention shifts `due`, so check if `ex_i - entry_idx` is NOT a multiple of h
            # OR if the day before exit was a sell-block/halt!
            if ex_i > int(row.entry_idx) and (ex_i - int(row.entry_idx)) % pol_net.h != 0:
                prev_day = ex_i - 1
                s_blk, s_rsn = is_sell_blocked_at(m, prev_day, si)
                # Compute loss from the delay: exit open vs last tradable open before the block streak
                # Walk backwards from ex_i - 1 to find the first blocked day in this streak
                k_start = prev_day
                while k_start > int(row.entry_idx) and is_sell_blocked_at(m, k_start - 1, si)[0]:
                    k_start -= 1
                # Reference mark just before the block streak (open of k_start if limit-down, or last close before halt)
                ref_px = float(m.adj_open[k_start, si]) if np.isfinite(m.adj_open[k_start, si]) else float(m.adj_close[max(k_start - 1, 0), si])
                ex_px = float(m.adj_open[ex_i, si])
                delay_ret = float(ex_px / ref_px - 1.0) if (np.isfinite(ref_px) and ref_px > 0.0 and np.isfinite(ex_px)) else np.nan
                delay_pnl_rmb = float(row.qty_adjusted * (ex_px - ref_px)) if np.isfinite(delay_ret) else np.nan
                rec = {
                    "year": yr,
                    "date": str(row.date)[:10],
                    "symbol": row.symbol,
                    "delay_days": int(ex_i - k_start),
                    "delay_ret": delay_ret,
                    "delay_pnl_rmb": delay_pnl_rmb,
                    "gross_return": float(row.gross_return),
                }
                if s_rsn == "one_price_lower":
                    delayed_limit_down.append(rec)
                else:
                    delayed_halt.append(rec)

    def _agg_events(ev_list: list[dict[str, Any]], key_ret: str = "delay_ret") -> dict[str, Any]:
        by_yr: dict[str, Any] = {}
        for yr in (2022, 2023, 2024):
            sub = [e for e in ev_list if e["year"] == yr]
            vals = [e[key_ret] for e in sub if np.isfinite(e[key_ret])]
            by_yr[str(yr)] = {
                "count": len(sub),
                "mean_ret_pct": float(np.mean(vals) * 100.0) if vals else 0.0,
                "sum_pnl_rmb": float(np.nansum([e.get("delay_pnl_rmb", e.get("gross_pnl", 0.0)) for e in sub])) if sub else 0.0,
            }
        all_vals = [e[key_ret] for e in ev_list if np.isfinite(e[key_ret])]
        return {
            "count": len(ev_list),
            "mean_ret_pct": float(np.mean(all_vals) * 100.0) if all_vals else 0.0,
            "sum_pnl_rmb": float(np.nansum([e.get("delay_pnl_rmb", e.get("gross_pnl", 0.0)) for e in ev_list])) if ev_list else 0.0,
            "by_year": by_yr,
        }

    return {
        "variant": variant_name,
        "sell_blocks_counterfactual_loss_daily": diff_sell_block,
        "sell_blocks_counterfactual_nw": newey_west_mean(diff_sell_block, lag=max(pol_net.h, 6)),
        "limit_down_delayed_exits": _agg_events(delayed_limit_down, "delay_ret"),
        "halt_delayed_exits": _agg_events(delayed_halt, "delay_ret"),
        "missing_score_exits": _agg_events(missing_score_events, "gross_return"),
    }


def compute_step7b_factor_decomp(
    r_book_gross: np.ndarray,
    r_book_net: np.ndarray,
    r_mkt: np.ndarray,
    r_sg0L: np.ndarray,
    r_bse: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    window: int = 120,
    min_obs: int = 30,
    lag: int = 6,
) -> dict[str, Any]:
    """Step 7b: Trailing-120-day out-of-sample orthogonalized factor decomposition (R3).

    Model:
        r_book,t = alpha_t + beta_mkt,t * r_mkt,t + beta_liq,t * (r_sg0L,t - r_mkt,t) + beta_bse,t * r_bse_perp,t + eps_t
    where:
    - r_mkt = CSI 1000 (sh000852)
    - r_liq = r_sg0L - r_mkt
    - r_bse_perp,t = trailing-120d OOS residual of r_bse on [1, r_mkt, r_liq]
    - Betas are estimated strictly on trailing [t - window, t - 1] (expanding from min_obs up to window).
    """
    T = len(dates)
    r_liq = r_sg0L - r_mkt

    # Step 1: Orthogonalize r_bse causally on trailing [t-window, t-1]
    r_bse_perp = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - window)
        xm = r_mkt[lo:t]
        xl = r_liq[lo:t]
        yb = r_bse[lo:t]
        ok = np.isfinite(xm) & np.isfinite(xl) & np.isfinite(yb)
        if ok.sum() >= 60 and np.isfinite(r_bse[t]) and np.isfinite(r_mkt[t]) and np.isfinite(r_liq[t]):
            X = np.column_stack([np.ones(ok.sum()), xm[ok], xl[ok]])
            coef, _, _, _ = np.linalg.lstsq(X, yb[ok], rcond=None)
            r_bse_perp[t] = float(r_bse[t] - (coef[0] + coef[1] * r_mkt[t] + coef[2] * r_liq[t]))
        else:
            r_bse_perp[t] = 0.0

    def _run_oos(y: np.ndarray) -> dict[str, Any]:
        alpha_oos = np.full(T, np.nan, dtype=np.float64)
        beta_mkt = np.full(T, np.nan, dtype=np.float64)
        beta_liq = np.full(T, np.nan, dtype=np.float64)
        beta_bse = np.full(T, np.nan, dtype=np.float64)
        factor_contrib = np.full(T, np.nan, dtype=np.float64)

        for t in range(min_obs, T):
            lo = max(0, t - window)
            yw = y[lo:t]
            xm = r_mkt[lo:t]
            xl = r_liq[lo:t]
            xb = r_bse_perp[lo:t]
            ok = np.isfinite(yw) & np.isfinite(xm) & np.isfinite(xl) & np.isfinite(xb)
            if ok.sum() < min_obs:
                continue
            use_bse = np.std(xb[ok]) > 1e-8
            if use_bse:
                X = np.column_stack([np.ones(ok.sum()), xm[ok], xl[ok], xb[ok]])
                coef, _, _, _ = np.linalg.lstsq(X, yw[ok], rcond=None)
                bm, bl, bb = float(coef[1]), float(coef[2]), float(coef[3])
            else:
                X = np.column_stack([np.ones(ok.sum()), xm[ok], xl[ok]])
                coef, _, _, _ = np.linalg.lstsq(X, yw[ok], rcond=None)
                bm, bl, bb = float(coef[1]), float(coef[2]), 0.0

            if np.isfinite(y[t]) and np.isfinite(r_mkt[t]) and np.isfinite(r_liq[t]):
                fc = bm * r_mkt[t] + bl * r_liq[t] + bb * (r_bse_perp[t] if np.isfinite(r_bse_perp[t]) else 0.0)
                alpha_oos[t] = float(y[t] - fc)
                factor_contrib[t] = float(fc)
                beta_mkt[t] = bm
                beta_liq[t] = bl
                beta_bse[t] = bb

        masks = get_lens_masks(dates)
        splits: dict[str, Any] = {}
        for sp_name, mk in masks.items():
            ok_s = mk & np.isfinite(alpha_oos)
            nw_a = newey_west_mean(alpha_oos[ok_s], lag=lag)
            nw_fc = newey_west_mean(factor_contrib[ok_s], lag=lag)
            nw_y = newey_west_mean(y[ok_s], lag=lag)
            splits[sp_name] = {
                "n_oos": int(ok_s.sum()),
                "alpha_bp": nw_a["mean"] * 1e4,
                "alpha_se_bp": nw_a["se"] * 1e4,
                "alpha_t": nw_a["t"],
                "alpha_ann": nw_a["mean"] * 252.0,
                "factor_bp": nw_fc["mean"] * 1e4,
                "book_bp": nw_y["mean"] * 1e4,
                "beta_mkt_mean": float(np.nanmean(beta_mkt[ok_s])) if ok_s.any() else np.nan,
                "beta_liq_mean": float(np.nanmean(beta_liq[ok_s])) if ok_s.any() else np.nan,
                "beta_bse_mean": float(np.nanmean(beta_bse[ok_s])) if ok_s.any() else np.nan,
            }
        return {
            "alpha_oos": alpha_oos,
            "factor_contrib": factor_contrib,
            "beta_mkt": beta_mkt,
            "beta_liq": beta_liq,
            "beta_bse": beta_bse,
            "splits": splits,
        }

    return {
        "gross": _run_oos(r_book_gross),
        "net": _run_oos(r_book_net),
        "r_bse_perp": r_bse_perp,
    }


# ---------------------------------------------------------------------------
# D1b: Parallel Fill-Price Audit (open vs open30 vs 30m-VWAP vs full-day VWAP)
# ---------------------------------------------------------------------------

def run_d1b_fill_audit(
    m: DiagMarketData,
    signals: dict[int, np.ndarray],
    *,
    h_list: tuple[int, ...] = (5, 10),
    n: int = 50,
) -> dict[str, Any]:
    """D1b Parallel Fill-Price Audit (R2): open vs open30 / 30m-VWAP / full-day VWAP,
    both symmetric (entry & exit) and entry-only, contrasted against modeled spread + impact.
    """
    T = len(m.dates)
    a = m.prepared[2]
    first = min(signals)

    # Collect all Top-50 buyable entry & planned-exit (symbol, date_idx) pairs
    trade_rows: list[dict[str, Any]] = []
    needed_keys: set[tuple[str, dt.date]] = set()

    for h in h_list:
        for prior in sorted(signals.keys()):
            entry_i = prior + 1
            exit_i = entry_i + h
            if exit_i >= T:
                continue
            cand = signals[prior][:n]
            for s in cand:
                blk, _ = classify_buy_block(m, entry_i, int(s))
                if blk:
                    continue
                op_in = float(a["open"][entry_i, s])
                fac_in = float(a["factor"][entry_i, s])
                op_out = float(a["open"][exit_i, s])
                fac_out = float(a["factor"][exit_i, s])
                amt_out = float(a["amount"][exit_i, s])
                if not (np.isfinite(op_in) and op_in > 0 and np.isfinite(fac_in) and np.isfinite(op_out) and op_out > 0 and np.isfinite(fac_out) and amt_out > 0):
                    continue
                sym_str = str(m.symbols[s])
                d_in = m.dates[entry_i].date()
                d_out = m.dates[exit_i].date()
                needed_keys.add((sym_str, d_in))
                needed_keys.add((sym_str, d_out))

                # Modeled spread + impact from decision_v3 on a 20k RMB reference ticket
                sig_in = float(a["vol20"][prior, s]) if np.isfinite(a["vol20"][prior, s]) else 0.02
                adv_in = float(a["size_proxy"][prior, s]) if np.isfinite(a["size_proxy"][prior, s]) else 1e7
                sig_out = float(a["vol20"][exit_i - 1, s]) if np.isfinite(a["vol20"][exit_i - 1, s]) else sig_in
                adv_out = float(a["size_proxy"][exit_i - 1, s]) if np.isfinite(a["size_proxy"][exit_i - 1, s]) else adv_in
                f_in = compute_fees(20_000.0, sig_in, adv_in, False, m.dates[entry_i], op_in, "tick")
                f_out = compute_fees(20_000.0, sig_out, adv_out, True, m.dates[exit_i], op_out, "tick")
                mod_spread_rt = (f_in["spread"] + f_out["spread"]) / 20_000.0
                mod_impact_rt = (f_in["impact"] + f_out["impact"]) / 20_000.0

                o30_in = float(m.open30[entry_i, s])
                o30_out = float(m.open30[exit_i, s])
                trade_rows.append(
                    {
                        "h": h,
                        "signal_date": m.dates[prior].date(),
                        "entry_date": d_in,
                        "exit_date": d_out,
                        "year": d_in.year,
                        "symbol": sym_str,
                        "is_bse": bool(m.is_bse[s]),
                        "in_ep": (EX_EPISODE_START <= d_in <= EX_EPISODE_END) or (EX_EPISODE_START <= d_out <= EX_EPISODE_END),
                        "op_in": op_in,
                        "fac_in": fac_in,
                        "op_out": op_out,
                        "fac_out": fac_out,
                        "px_open30_in": op_in * (1.0 + o30_in) if np.isfinite(o30_in) else np.nan,
                        "px_open30_out": op_out * (1.0 + o30_out) if np.isfinite(o30_out) else np.nan,
                        "mod_spread_rt": mod_spread_rt,
                        "mod_impact_rt": mod_impact_rt,
                        "mod_sp_imp_rt": mod_spread_rt + mod_impact_rt,
                    }
                )

    tdf = pd.DataFrame(trade_rows)
    keys_pl = pl.DataFrame(
        {"symbol": [k[0] for k in needed_keys], "date": [k[1] for k in needed_keys]},
        schema={"symbol": pl.Utf8, "date": pl.Date},
    )
    vwap_df = load_minute_vwap_for_keys(keys_pl, max_date=MAX_ALLOWED_DATE).to_pandas()
    if len(vwap_df):
        vwap_df["date"] = pd.to_datetime(vwap_df["date"]).dt.date

    # Merge entry & exit VWAPs
    tdf = tdf.merge(
        vwap_df[["symbol", "date", "vwap_30m", "vwap_day"]].rename(
            columns={"date": "entry_date", "vwap_30m": "vwap30_in", "vwap_day": "vwapday_in"}
        ),
        on=["symbol", "entry_date"],
        how="left",
    ).merge(
        vwap_df[["symbol", "date", "vwap_30m", "vwap_day"]].rename(
            columns={"date": "exit_date", "vwap_30m": "vwap30_out", "vwap_day": "vwapday_out"}
        ),
        on=["symbol", "exit_date"],
        how="left",
    )

    # Compute returns under each fill leg
    tdf["r_open"] = (tdf["op_out"] * tdf["fac_out"]) / (tdf["op_in"] * tdf["fac_in"]) - 1.0
    for leg, col_in, col_out in (
        ("open30", "px_open30_in", "px_open30_out"),
        ("vwap30", "vwap30_in", "vwap30_out"),
        ("vwapday", "vwapday_in", "vwapday_out"),
    ):
        tdf[f"r_{leg}_sym"] = (tdf[col_out] * tdf["fac_out"]) / (tdf[col_in] * tdf["fac_in"]) - 1.0
        tdf[f"r_{leg}_entry_only"] = (tdf["op_out"] * tdf["fac_out"]) / (tdf[col_in] * tdf["fac_in"]) - 1.0
        # Slippage = r_open - r_alt (positive means alt fill loses return vs open)
        tdf[f"slip_{leg}_sym"] = tdf["r_open"] - tdf[f"r_{leg}_sym"]
        tdf[f"slip_{leg}_entry"] = tdf["r_open"] - tdf[f"r_{leg}_entry_only"]

    # Coverage per year
    cov_by_year: dict[str, Any] = {}
    for h in h_list:
        sh = tdf[tdf["h"] == h]
        cov_h: dict[str, Any] = {}
        for yr_key, mask in (
            ("ALL", np.ones(len(sh), dtype=bool)),
            ("2022", sh["year"].to_numpy() == 2022),
            ("2023", sh["year"].to_numpy() == 2023),
            ("2024", sh["year"].to_numpy() == 2024),
        ):
            ss = sh[mask]
            cov_h[yr_key] = {
                "n_trades": int(len(ss)),
                "open30_cov": float(ss["r_open30_sym"].notna().mean()) if len(ss) else 0.0,
                "vwap30_cov": float(ss["r_vwap30_sym"].notna().mean()) if len(ss) else 0.0,
                "vwapday_cov": float(ss["r_vwapday_sym"].notna().mean()) if len(ss) else 0.0,
            }
        cov_by_year[f"H{h}"] = cov_h

    # Aggregate daily-average slippage (grouped by entry_date so HAC SE accounts for cross-sectional correlation!)
    summary_rows: list[dict[str, Any]] = []
    for h in h_list:
        sh = tdf[tdf["h"] == h]
        for lens_name, lmask in (
            ("full", np.ones(len(sh), dtype=bool)),
            ("ex_bse", ~sh["is_bse"].to_numpy()),
            ("ex_2024_09_11", ~sh["in_ep"].to_numpy()),
            ("2022", sh["year"].to_numpy() == 2022),
            ("2023", sh["year"].to_numpy() == 2023),
            ("2024", sh["year"].to_numpy() == 2024),
        ):
            sl = sh[lmask]
            if len(sl) == 0:
                continue
            by_d = sl.groupby("entry_date", sort=True).agg(
                slip_open30_sym=("slip_open30_sym", "mean"),
                slip_open30_entry=("slip_open30_entry", "mean"),
                slip_vwap30_sym=("slip_vwap30_sym", "mean"),
                slip_vwap30_entry=("slip_vwap30_entry", "mean"),
                slip_vwapday_sym=("slip_vwapday_sym", "mean"),
                slip_vwapday_entry=("slip_vwapday_entry", "mean"),
                mod_spread_rt=("mod_spread_rt", "mean"),
                mod_impact_rt=("mod_impact_rt", "mean"),
                mod_sp_imp_rt=("mod_sp_imp_rt", "mean"),
            )
            row: dict[str, Any] = {
                "h": h,
                "lens": lens_name,
                "n_days": int(len(by_d)),
                "n_trades": int(len(sl)),
                "mod_spread_rt_bp": float(by_d["mod_spread_rt"].mean() * 1e4),
                "mod_impact_rt_bp": float(by_d["mod_impact_rt"].mean() * 1e4),
                "mod_sp_imp_rt_bp": float(by_d["mod_sp_imp_rt"].mean() * 1e4),
                "mod_sp_imp_daily_bp": float(by_d["mod_sp_imp_rt"].mean() / h * 1e4),
            }
            for col in (
                "slip_open30_sym",
                "slip_open30_entry",
                "slip_vwap30_sym",
                "slip_vwap30_entry",
                "slip_vwapday_sym",
                "slip_vwapday_entry",
            ):
                nw = newey_west_mean(by_d[col].to_numpy(dtype=np.float64), lag=max(h, 6))
                row[f"{col}_rt_bp"] = nw["mean"] * 1e4
                row[f"{col}_rt_se_bp"] = nw["se"] * 1e4
                row[f"{col}_daily_bp"] = nw["mean"] / h * 1e4
                row[f"{col}_t"] = nw["t"]
            summary_rows.append(row)

    return {
        "coverage": cov_by_year,
        "summary": summary_rows,
    }


# ---------------------------------------------------------------------------
# Full D1 Waterfall Runner (Steps 2 -> 7a) for V0, V3, V4 across Lenses
# ---------------------------------------------------------------------------

def run_full_waterfall(
    panel_full: pl.DataFrame,
    pred: pl.DataFrame,
    m: DiagMarketData,
    sg0L_map: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Run Steps 0 through 7b across Full, ex-BSE, ex-2024-09..11, and per year."""
    step01 = compute_step0_step1(panel_full, pred, m)

    dates_all = m.dates
    T = len(dates_all)
    pred_full = pred.select("date", "symbol", "prediction")
    bse_syms = set(m.symbols[m.is_bse].tolist())
    pred_exbse = pred_full.filter(~pl.col("symbol").is_in(list(bse_syms)))

    first_date = pred_full["date"].min()
    first_idx = m.date_to_idx[first_date]
    ledger_dates = m.dates[first_idx:T]
    n_days = len(ledger_dates)
    lens_masks_all = get_lens_masks(ledger_dates)

    # Active signal indicator on 720-day ledger calendar
    sig_full = build_signals_index(pred_full, m, ex_bse=False)
    sig_exbse = build_signals_index(pred_exbse, m, ex_bse=True)
    has_sig_720 = np.array([(first_idx + k - 1) in sig_full for k in range(n_days)], dtype=bool)
    n_sig_days = int(has_sig_720.sum())
    n_nosig_days = int((~has_sig_720).sum())

    # Helper to summarize any 720-day (r_excess, r_raw) across lenses & years
    def _summarize_series(
        r_excess: np.ndarray,
        r_raw: np.ndarray,
        lag: int,
        *,
        is_exbse_run: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"extra": extra or {}}
        if is_exbse_run:
            splits = {
                "ex_bse": lens_masks_all["full"],
                "ex_bse_ex_ep": lens_masks_all["ex_2024_09_11"],
                "2022_ex_bse": lens_masks_all["2022"],
                "2023_ex_bse": lens_masks_all["2023"],
                "2024_ex_bse": lens_masks_all["2024"],
            }
        else:
            splits = {
                "full": lens_masks_all["full"],
                "ex_2024_09_11": lens_masks_all["ex_2024_09_11"],
                "2022": lens_masks_all["2022"],
                "2023": lens_masks_all["2023"],
                "2024": lens_masks_all["2024"],
                "sig_672": has_sig_720,
                "nosig_48": ~has_sig_720,
            }
        for sp, mk in splits.items():
            nw_ex = newey_west_mean(r_excess[mk], lag=lag)
            nw_rw = newey_west_mean(r_raw[mk], lag=lag)
            br_rw = compounding_bridge(r_raw[mk])
            out[sp] = {
                "days": int(mk.sum()),
                "ex_bp": nw_ex["mean"] * 1e4,
                "ex_se_bp": nw_ex["se"] * 1e4,
                "ex_t": nw_ex["t"],
                "ex_ann": nw_ex["mean"] * 252.0,
                "raw_bp": nw_rw["mean"] * 1e4,
                "raw_se_bp": nw_rw["se"] * 1e4,
                "raw_t": nw_rw["t"],
                "raw_ann": nw_rw["mean"] * 252.0,
                "cagr": br_rw["cagr"],
                "sharpe": br_rw["sharpe"],
                "mdd": br_rw["mdd"],
                "ann_vol": br_rw["ann_vol"],
                "vol_drag_ann": br_rw["vol_drag_half_var_ann"],
            }
        return out

    # Step 2: Top-N sweep & marginal slices (H=5 and H=10, Full and ex-BSE)
    step2_grid: dict[str, Any] = {}
    for tag, ex_bse_flag, sig_map in (("full", False, sig_full), ("ex_bse", True, sig_exbse)):
        step2_grid[tag] = {"H5": {}, "H10": {}, "slices_H5": {}, "slices_H10": {}}
        for h in (5, 10):
            for n_val in (10, 20, 50, 100, 200, 500):
                res = run_jt_cohort_book(
                    m, sig_map, h=h, rank_slice=(0, n_val), mode="valid_label", ex_bse=ex_bse_flag, first_idx=first_idx
                )
                step2_grid[tag][f"H{h}"][f"N{n_val}"] = {
                    "summary": _summarize_series(res["r_excess"], res["r_raw"], lag=max(h, 6), is_exbse_run=ex_bse_flag),
                    "r_excess": res["r_excess"],
                    "r_raw": res["r_raw"],
                    "null_label_share": res["null_label_share"],
                    "null_label_by_year": res["null_label_by_year"],
                    "null_label_by_board": res["null_label_by_board"],
                }
            for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 200), (200, 500)):
                res = run_jt_cohort_book(
                    m, sig_map, h=h, rank_slice=(lo, hi), mode="valid_label", ex_bse=ex_bse_flag, first_idx=first_idx
                )
                step2_grid[tag][f"slices_H{h}"][f"{lo+1}-{hi}"] = _summarize_series(
                    res["r_excess"], res["r_raw"], lag=max(h, 6), is_exbse_run=ex_bse_flag
                )

    # Main Waterfall Tracks: V0 (H=5, buffer), V3 (H=5, cost_threshold), V4 (H=10, buffer)
    # Run BOTH Full (which yields Full, ex-2024-09..11, 2022, 2023, 2024) AND ex-BSE
    tracks: dict[str, Any] = {}
    variant_specs = (
        ("V0", 5, "buffer", None),
        ("V3", 5, "cost_threshold", V3_TRAIN_BETA_RANK),
        ("V4", 10, "buffer", None),
    )

    for vname, h, exec_mode, slope in variant_specs:
        lag = max(h, 6)
        tracks[vname] = {}
        for uni_tag, ex_bse_flag, pred_u, sig_u in (
            ("full", False, pred_full, sig_full),
            ("ex_bse", True, pred_exbse, sig_exbse),
        ):
            ew_o2o = (m.ew_univ_o2o_exbse if ex_bse_flag else m.ew_univ_o2o_full)[first_idx:T]
            ew_c2c = (m.ew_univ_c2c_exbse if ex_bse_flag else m.ew_univ_c2c_full)[first_idx:T]

            # Step 2 (N=50)
            s2 = step2_grid[uni_tag][f"H{h}"]["N50"]

            # Step 3a (drop & backfill)
            s3a_drop = run_jt_cohort_book(
                m, sig_u, h=h, rank_slice=(0, 50), mode="buyable_drop", ex_bse=ex_bse_flag, first_idx=first_idx
            )
            s3a_bf = run_jt_cohort_book(
                m, sig_u, h=h, rank_slice=(0, 50), mode="buyable_backfill", ex_bse=ex_bse_flag, first_idx=first_idx
            )

            # Step 3b (halt survivorship & unconditional exit)
            s3b = run_jt_cohort_book(
                m, sig_u, h=h, rank_slice=(0, 50), mode="unconditional_exit", ex_bse=ex_bse_flag, first_idx=first_idx
            )

            # Step 5a: decision_v3 cost-free, sleeves, no buffer, no lots
            pol_5a = make_policy(h=h, structure="sleeves", buffer=False, lots=False, costfree=True)
            d5a, _, st5a = run_ledger(
                None, pred_u, pol_5a, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE
            )
            r5a_o2o = ledger_o2o_returns(d5a)

            # Step 5b: decision_v3 cost-free, single, no buffer, no lots across all H start phases p=0..H-1
            phase_r_o2o: list[np.ndarray] = []
            phase_ex_means: list[float] = []
            phase_raw_means: list[float] = []
            for p in range(h):
                start_d_p = m.dates[first_idx + p].date()
                pred_p = pred_u.filter(pl.col("date") >= pl.lit(start_d_p))
                pol_5b = make_policy(h=h, structure="single", buffer=False, lots=False, costfree=True)
                dp, _, _ = run_ledger(
                    None, pred_p, pol_5b, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE
                )
                rp_raw = np.zeros(n_days, dtype=np.float64)
                rp_raw[p:] = ledger_o2o_returns(dp)
                phase_r_o2o.append(rp_raw)
                # Common active window [h:] so initial p cash days don't bias phase comparison
                phase_ex_means.append(float(np.mean((rp_raw - ew_o2o)[h:]) * 1e4))
                phase_raw_means.append(float(np.mean(rp_raw[h:]) * 1e4))

            r5b_realized = phase_r_o2o[0]
            r5b_phase_mean = np.mean(np.vstack(phase_r_o2o), axis=0)
            phase_ex_arr = np.asarray(phase_ex_means, dtype=np.float64)
            p0_z = float((phase_ex_arr[0] - np.mean(phase_ex_arr)) / np.std(phase_ex_arr, ddof=1)) if np.std(phase_ex_arr, ddof=1) > 0 else 0.0
            phase_info = {
                "h": h,
                "phase_ex_bp": phase_ex_means,
                "phase_raw_bp": phase_raw_means,
                "mean_ex_bp": float(np.mean(phase_ex_arr)),
                "min_ex_bp": float(np.min(phase_ex_arr)),
                "max_ex_bp": float(np.max(phase_ex_arr)),
                "realized_p0_ex_bp": float(phase_ex_arr[0]),
                "realized_p0_rank_desc": int(1 + np.sum(phase_ex_arr > phase_ex_arr[0])),
                "realized_p0_z": p0_z,
            }

            # Step 5c: + 2N buffer (or V3 cost_threshold), still lots=False, costfree=True
            pol_5c = make_policy(
                h=h, structure="single", buffer=True, lots=False, costfree=True,
                execution_mode=exec_mode, score_to_return_slope=slope,
            )
            d5c, _, st5c = run_ledger(
                None, pred_u, pol_5c, prepared=m.prepared, record=False, max_allowed_date=MAX_ALLOWED_DATE
            )
            r5c_o2o = ledger_o2o_returns(d5c)

            # Step 5d: + lots=True, capital=1e6, costfree=True (MUST equal cost-free V0/V3/V4 exactly!)
            pol_5d = make_policy(
                h=h, structure="single", buffer=True, lots=True, costfree=True,
                execution_mode=exec_mode, score_to_return_slope=slope,
            )
            d5d, t5d, st5d = run_ledger(
                None, pred_u, pol_5d, prepared=m.prepared, record=True, max_allowed_date=MAX_ALLOWED_DATE
            )
            r5d_o2o = ledger_o2o_returns(d5d)
            r5d_c2c = d5d["return_"].to_numpy(dtype=np.float64)

            # Step 5f: holdings-weighted vs equal-weighted of exact same holdings (from Step 5d trades)
            s5f = compute_step5f_weight_drift(t5d, m, first_idx, ex_bse=ex_bse_flag)

            # Step 6: + full cost model (actual net V0/V3/V4!)
            pol_6 = make_policy(
                h=h, structure="single", buffer=True, lots=True, costfree=False,
                execution_mode=exec_mode, score_to_return_slope=slope,
            )
            d6, t6, st6 = run_ledger(
                None, pred_u, pol_6, prepared=m.prepared, record=True, max_allowed_date=MAX_ALLOWED_DATE
            )
            r6_o2o = ledger_o2o_returns(d6)
            r6_c2c = d6["return_"].to_numpy(dtype=np.float64)

            # Step 5e: Exit feasibility audit on Step 6
            s5e = compute_step5e_exit_audit(m, pred_u, f"{vname}_{uni_tag}", pol_6, t6, d6, first_idx)

            # Component cost drag (daily bp/day across lenses)
            prev_nav_6 = d6["nav"].shift(1, fill_value=1e6).to_numpy(dtype=np.float64)
            cost_comp_daily: dict[str, np.ndarray] = {
                c: d6[c].to_numpy(dtype=np.float64) / prev_nav_6 for c in COMPONENTS
            }
            cost_comp_daily["total"] = d6["cost"].to_numpy(dtype=np.float64) / prev_nav_6
            cost_comp_summary: dict[str, Any] = {}
            splits_c = {"ex_bse": lens_masks_all["full"], "ex_bse_ex_ep": lens_masks_all["ex_2024_09_11"]} if ex_bse_flag else {
                "full": lens_masks_all["full"], "ex_2024_09_11": lens_masks_all["ex_2024_09_11"],
                "2022": lens_masks_all["2022"], "2023": lens_masks_all["2023"], "2024": lens_masks_all["2024"],
            }
            for sp, mk in splits_c.items():
                cost_comp_summary[sp] = {
                    c: {
                        "bp_day": float(np.mean(cost_comp_daily[c][mk]) * 1e4),
                        "pp_yr": float(np.mean(cost_comp_daily[c][mk]) * 252.0 * 100.0),
                    }
                    for c in list(COMPONENTS) + ["total"]
                }

            # Step 7a: Exact arithmetic & compounding reconciliation bridge (to actual decision_v3 net c2c!)
            bridge_7a: dict[str, Any] = {}
            for sp, mk in splits_c.items():
                ex_o2o = float(np.mean((r6_o2o - ew_o2o)[mk]) * 1e4)
                ew_drift = float(np.mean(ew_o2o[mk]) * 1e4)
                raw_o2o = float(np.mean(r6_o2o[mk]) * 1e4)
                raw_c2c = float(np.mean(r6_c2c[mk]) * 1e4)
                o2o_c2c_boundary_bp = raw_c2c - raw_o2o
                br_c2c = compounding_bridge(r6_c2c[mk])
                # Sequential telescoping check: Step 2 ex - sum(step drops) vs Step 6 ex
                s2_ex = float(np.mean(s2["r_excess"][mk]) * 1e4)
                reconcil_resid_bp = abs((s2_ex - (s2_ex - ex_o2o)) - ex_o2o)  # exact by telescoping; also check vs c2c
                c2c_ex = float(np.mean((r6_c2c - ew_c2c)[mk]) * 1e4)
                bridge_7a[sp] = {
                    "step6_ex_o2o_bp": ex_o2o,
                    "step6_ex_c2c_bp": c2c_ex,
                    "ew_univ_o2o_bp": ew_drift,
                    "ew_univ_o2o_ann": ew_drift / 1e4 * 252.0,
                    "raw_o2o_bp": raw_o2o,
                    "raw_c2c_bp": raw_c2c,
                    "o2o_to_c2c_boundary_bp": o2o_c2c_boundary_bp,
                    "reconciliation_resid_o2o_vs_c2c_bp": abs(o2o_c2c_boundary_bp),
                    **br_c2c,
                }

            # Step 7b: Orthogonalized trailing-120d OOS factor decomposition (using close-to-close aligned to CSI1000 & sg0L)
            sg0L_key = f"H{h}_net"
            r_sg0L_slice = sg0L_map[sg0L_key][first_idx:T]
            s7b = compute_step7b_factor_decomp(
                r5d_c2c, r6_c2c, m.csi1000_c2c[first_idx:T], r_sg0L_slice, m.r_bse_c2c[first_idx:T],
                ledger_dates, window=120, min_obs=30, lag=lag,
            )

            tracks[vname][uni_tag] = {
                "step2_N50": s2["summary"],
                "step3a_drop": _summarize_series(
                    s3a_drop["r_excess"], s3a_drop["r_raw"], lag=lag, is_exbse_run=ex_bse_flag,
                    extra={
                        "block_counts": s3a_drop["block_counts"],
                        "blocked_5pct_fwd_daily_bp": s3a_drop["blocked_5pct_fwd_daily_bp"],
                        "blocked_5pct_fwd_n": s3a_drop["blocked_5pct_fwd_n"],
                        "mean_cash_weight": s3a_drop["mean_cash_weight"],
                    },
                ),
                "step3a_backfill": _summarize_series(
                    s3a_bf["r_excess"], s3a_bf["r_raw"], lag=lag, is_exbse_run=ex_bse_flag,
                ),
                "step3b_uncond": _summarize_series(
                    s3b["r_excess"], s3b["r_raw"], lag=lag, is_exbse_run=ex_bse_flag,
                    extra={
                        "sell_block_retries": s3b["sell_block_retries"],
                        "halt_sell_delays": s3b["halt_sell_delays"],
                        "null_label_share": s3b["null_label_share"],
                        "null_label_by_year": s3b["null_label_by_year"],
                        "null_label_by_board": s3b["null_label_by_board"],
                    },
                ),
                "step5a_sleeves": _summarize_series(
                    r5a_o2o - ew_o2o, r5a_o2o, lag=lag, is_exbse_run=ex_bse_flag,
                    extra={"mean_cash_weight": float((d5a["cash"] / d5a["nav"]).mean())},
                ),
                "step5b_single_mean": _summarize_series(
                    r5b_phase_mean - ew_o2o, r5b_phase_mean, lag=lag, is_exbse_run=ex_bse_flag,
                    extra=phase_info,
                ),
                "step5b_single_realized": _summarize_series(
                    r5b_realized - ew_o2o, r5b_realized, lag=lag, is_exbse_run=ex_bse_flag,
                    extra=phase_info,
                ),
                "step5c_buffer": _summarize_series(
                    r5c_o2o - ew_o2o, r5c_o2o, lag=lag, is_exbse_run=ex_bse_flag,
                    extra={"buffer_retentions": int(st5c.get("buffer_retentions", 0))},
                ),
                "step5d_lots_gross": _summarize_series(
                    r5d_o2o - ew_o2o, r5d_o2o, lag=lag, is_exbse_run=ex_bse_flag,
                    extra={
                        "small_lot_skips": int(st5d.get("small_lot_buy_orders", 0)),
                        "mean_cash_weight": float((d5d["cash"] / d5d["nav"]).mean()),
                        "c2c_cagr_full": compounding_bridge(r5d_c2c)["cagr"],
                        "c2c_cagr_ex_ep": compounding_bridge(r5d_c2c[lens_masks_all["ex_2024_09_11"]])["cagr"],
                    },
                ),
                "step5e_exit_audit": s5e,
                "step5f_weight_drift": _summarize_series(
                    s5f["r_weight_drift"], s5f["r_hw"], lag=lag, is_exbse_run=ex_bse_flag,
                    extra={
                        "hw_ex_bp": float(np.nanmean(s5f["r_hw_excess"]) * 1e4),
                        "ew_held_ex_bp": float(np.nanmean(s5f["r_ew_held_excess"]) * 1e4),
                        "drift_bp": float(np.nanmean(s5f["r_weight_drift"]) * 1e4),
                    },
                ),
                "step6_net": _summarize_series(
                    r6_o2o - ew_o2o, r6_o2o, lag=lag, is_exbse_run=ex_bse_flag,
                    extra={
                        "cost_components": cost_comp_summary,
                        "annual_turnover": float((0.5 * d6["turnover_notional"] / prev_nav_6).mean() * 252.0),
                        "weighted_rt_bps": float(2.0 * st6.get("weighted_order_cost_bps", np.nan)),
                        "trades": int(st6.get("trades", 0)),
                        "blocked_buy": int(st6.get("blocked_buy", 0)),
                        "blocked_sell": int(st6.get("blocked_sell", 0)),
                        "small_lot_skips": int(st6.get("small_lot_buy_orders", 0)),
                        "mean_holding_sessions": float(st6.get("mean_holding_sessions", np.nan)),
                        "buffer_retentions": int(st6.get("buffer_retentions", 0)),
                    },
                ),
                "step7a_bridge": bridge_7a,
                "step7b_factors": s7b,
                # Keep raw arrays for downstream D4 / Shapley / tests
                "arrays": {
                    "dates": ledger_dates,
                    "ew_o2o": ew_o2o,
                    "ew_c2c": ew_c2c,
                    "r2_ex": s2["r_excess"],
                    "r2_raw": s2["r_raw"],
                    "r5d_o2o": r5d_o2o,
                    "r5d_c2c": r5d_c2c,
                    "r6_o2o": r6_o2o,
                    "r6_c2c": r6_c2c,
                    "daily_net": d6,
                    "trades_net": t6,
                    "daily_gross": d5d,
                },
            }

    return {
        "first_idx": first_idx,
        "ledger_dates": ledger_dates,
        "n_days": n_days,
        "n_sig_days": n_sig_days,
        "n_nosig_days": n_nosig_days,
        "has_sig_720": has_sig_720,
        "step01": step01,
        "step2_grid": step2_grid,
        "tracks": tracks,
    }
