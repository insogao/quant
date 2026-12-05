"""Module MFT (`l7/mft`) exact B-order intraday execution replay simulator.

Freezes the exact daily buy/sell order schedule decided by `common.ledger.run_loser_exit_ledger` (R0)
and changes ONLY the intraday execution price `P_fill(date, sym, side)` according to:
- `R0`: t+1 open (verified bit-for-bit identical to `run_loser_exit_ledger`!)
- `R-fix(tau)`: fixed tau in {0..5} (10:00..14:30)
- `R-MF`: buy at first tau with pct >= 0.70 (else 14:30), sell at first tau with pct <= 0.30 (else 14:30)
- `R-rand`: exact buy/sell tau distribution of R-MF randomly permuted across orders (B >= 200 reps)
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.l7.o.sim import lot_round_buy, p0_buy_value, p0_tick_fee

N_TAU: int = 6
BUY_PCT_THR: float = 0.70
SELL_PCT_THR: float = 0.30


def select_tau_for_order(
    side: str,
    pcts: np.ndarray,       # shape (6,) float64, NaN if missing
    fill_ok: np.ndarray,    # shape (6,) bool
    *,
    rule: str,              # 'R0', 'R-fix', 'R-MF'
    fixed_tau: int = 0,
) -> int:
    """Return chosen `tau_idx in {0..5}`, or `-1` for fallback to `t+1` open."""
    if rule == "R0":
        return -1

    if rule == "R-fix":
        start_t = int(fixed_tau)
        for t_i in range(start_t, N_TAU):
            if fill_ok[t_i]:
                return t_i
        return -1

    if rule == "R-MF":
        # Find first tau where condition triggers (buy >= 0.70, sell <= 0.30); otherwise default to 14:30 (tau=5)
        trig_t = N_TAU - 1
        for t_i in range(N_TAU):
            p = pcts[t_i]
            if not math.isfinite(p):
                continue
            if (side == "buy" and p >= BUY_PCT_THR) or (side == "sell" and p <= SELL_PCT_THR):
                trig_t = t_i
                break
        # Unfillable handling (identical to Module O): if chosen bar is unfillable, try next tau; else open (-1)
        for t_i in range(trig_t, N_TAU):
            if fill_ok[t_i]:
                return t_i
        return -1

    raise ValueError(f"Unknown rule={rule!r}")


def resolve_random_tau_with_fallback(target_tau: int, fill_ok: np.ndarray) -> int:
    """Apply identical unfillable next-tau / open fallback to a randomly assigned target_tau."""
    if target_tau < 0:
        return -1
    for t_i in range(target_tau, N_TAU):
        if fill_ok[t_i]:
            return t_i
    return -1


def extract_r0_order_schedule(
    trades_df: pd.DataFrame,
    dates_idx: pd.DatetimeIndex,
    sid: dict[str, int],
) -> dict[int, dict[str, list[int]]]:
    """Extract exact daily `(sells, buys)` symbol-index lists in execution order from `R0` recorded trades."""
    d_to_i = {pd.Timestamp(d).normalize(): i for i, d in enumerate(dates_idx)}
    sched: dict[int, dict[str, list[int]]] = {}
    for row in trades_df.itertuples(index=False):
        ev = row.event
        if ev not in ("sell", "buy"):
            continue
        di = d_to_i[pd.Timestamp(row.date).normalize()]
        si = sid[str(row.symbol)]
        bucket = sched.setdefault(di, {"sell": [], "buy": []})
        bucket[ev].append(si)
    return sched


def replay_b_orders_intraday(
    dates_idx: pd.DatetimeIndex,
    sid: dict[str, int],
    arrays: dict[str, np.ndarray],
    first_idx: int,
    r0_sched: dict[int, dict[str, list[int]]],
    order_fill_map: dict[tuple[int, int, str], tuple[int, float]],  # (day_i, sym_i, side) -> (tau_idx_or_-1, fill_px)
    *,
    capital: float = 1e6,
    m_target: int = 100,
    ex_ep_mask_full: np.ndarray | None = None,
    mkt_open_to_tau: np.ndarray | None = None,  # [T, 6] EW market (vwap(tau)/open - 1) for market-adj PI
    buy_before_sell_bridge: bool = False,
) -> dict[str, Any]:
    """Replay R0's exact frozen `(sell, buy)` order schedule at intraday fill prices with exact P0-1 tick fees,
    100-share A-share lots, and exact daily mark-to-market NAV accounting.

    When `buy_before_sell_bridge=True` (used for S6b buy-at-open / sell-intraday hybrids), buys are sized and
    executed strictly causally at 09:30 open against an interest-free intraday cash bridge repaid by same-day
    intraday sell proceeds (zero look-ahead from 10:00..14:30 sell fills into 09:30 buy quantities).
    """
    T = len(dates_idx)
    n_syms = len(sid)
    symbols = np.array(list(sid))
    is_star = np.array([str(s).startswith(("688", "689")) for s in symbols], dtype=bool)

    cash = float(capital)
    pos: dict[int, dict[str, Any]] = {}
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)

    n_out = T - first_idx
    nav_arr = np.empty(n_out, dtype=np.float64)
    ret_arr = np.empty(n_out, dtype=np.float64)
    to_arr = np.zeros(n_out, dtype=np.float64)
    cash_frac_arr = np.empty(n_out, dtype=np.float64)

    prev_nav = float(capital)

    # Per-trade price improvement trackers (Full & ex-2024-09..11)
    buy_pi_all: list[float] = []
    sell_pi_all: list[float] = []
    buy_pi_ex: list[float] = []
    sell_pi_ex: list[float] = []
    buy_pi_mktadj_ex: list[float] = []
    sell_pi_mktadj_ex: list[float] = []
    buy_taus: list[int] = []
    sell_taus: list[int] = []
    n_open_fallback_buy = 0
    n_open_fallback_sell = 0
    bridge_fracs: list[float] = []

    for idx_o, i in enumerate(range(first_idx, T)):
        ts_d = dates_idx[i]
        d_date = ts_d.date()
        turnover = 0.0
        day_orders = r0_sched.get(i)
        is_ex = True if ex_ep_mask_full is None else bool(ex_ep_mask_full[i])

        def _cost_in(sym: int, p_obj: dict[str, Any] | None) -> tuple[float, float]:
            sg = float(arrays["vol20"][i - 1, sym]) if i > 0 else (p_obj["sigma"] if p_obj else 0.02)
            am = float(arrays["size_proxy"][i - 1, sym]) if i > 0 else (p_obj["amount"] if p_obj else 1e7)
            if not math.isfinite(sg):
                sg = float(last_sigma[sym]) if p_obj is not None else 0.02
            if not math.isfinite(am):
                am = float(last_amount[sym]) if p_obj is not None else 1e7
            return sg, am

        def _exec_sells(sell_syms: list[int]) -> None:
            nonlocal cash, turnover, n_open_fallback_sell
            for sym in sell_syms:
                if sym not in pos:
                    continue
                p_obj = pos[sym]
                op = float(arrays["open"][i, sym])
                fac = float(arrays["factor"][i, sym])
                t_chosen, fill_px = order_fill_map.get((i, sym, "sell"), (-1, op))
                if not (math.isfinite(fill_px) and fill_px > 0.0):
                    t_chosen, fill_px = -1, op
                if t_chosen < 0:
                    n_open_fallback_sell += 1
                sell_taus.append(t_chosen)

                val = p_obj["qty"] * fill_px * fac
                sg, am = _cost_in(sym, p_obj)
                fee = p0_tick_fee(val, sg, am, True, d_date, fill_px)
                cash += val - fee
                turnover += val
                del pos[sym]

                if math.isfinite(op) and op > 0.0:
                    pi = (fill_px / op - 1.0) * 1e4
                    sell_pi_all.append(pi)
                    if is_ex:
                        sell_pi_ex.append(pi)
                        mkt_drift = float(mkt_open_to_tau[i, t_chosen] * 1e4) if (mkt_open_to_tau is not None and t_chosen >= 0) else 0.0
                        sell_pi_mktadj_ex.append(pi - mkt_drift)

        if day_orders is not None:
            if not buy_before_sell_bridge:
                # 1. Exact sells frozen from R0
                _exec_sells(day_orders["sell"])

                # 2. Exact buys frozen from R0 (sizing = nav_open / M matching run_loser_exit_ledger!)
                if day_orders["buy"]:
                    eq_open = 0.0
                    for s_h, p_h in pos.items():
                        oh = float(arrays["open"][i, s_h])
                        fh = float(arrays["factor"][i, s_h])
                        px_h = oh * fh if (math.isfinite(oh) and math.isfinite(fh)) else float(last[s_h])
                        eq_open += p_h["qty"] * px_h
                    nav_open = cash + eq_open
                    target_per_name = nav_open / float(m_target)

                    for sym in day_orders["buy"]:
                        if sym in pos or cash <= 1.0:
                            continue
                        op = float(arrays["open"][i, sym])
                        fac = float(arrays["factor"][i, sym])
                        t_chosen, fill_px = order_fill_map.get((i, sym, "buy"), (-1, op))
                        if not (math.isfinite(fill_px) and fill_px > 0.0):
                            t_chosen, fill_px = -1, op
                        if t_chosen < 0:
                            n_open_fallback_buy += 1
                        buy_taus.append(t_chosen)

                        sg, am = _cost_in(sym, None)
                        avail = min(target_per_name, cash)
                        bv = p0_buy_value(avail, sg, am, fill_px)
                        raw_q, val = lot_round_buy(bv, fill_px, bool(is_star[sym]))
                        if raw_q <= 0 or val <= 0.0:
                            continue
                        fee = p0_tick_fee(val, sg, am, False, d_date, fill_px)
                        if val + fee > cash + 1e-7:
                            continue
                        cash = max(0.0, cash - val - fee)
                        pos[sym] = {"qty": val / (fill_px * fac), "sigma": sg, "amount": am}
                        turnover += val

                        if math.isfinite(op) and op > 0.0:
                            pi = (op / fill_px - 1.0) * 1e4
                            buy_pi_all.append(pi)
                            if is_ex:
                                buy_pi_ex.append(pi)
                                mkt_drift = float(mkt_open_to_tau[i, t_chosen] * 1e4) if (mkt_open_to_tau is not None and t_chosen >= 0) else 0.0
                                buy_pi_mktadj_ex.append(pi + mkt_drift)
            else:
                # Strictly causal 09:30 buy-before-sell intraday cash bridge (S6b):
                # Size & execute 09:30 buys using strictly 09:30 open marks + estimated open sell proceeds,
                # BEFORE executing 10:00..14:30 sells (zero look-ahead from intraday sell prices into 09:30 buy sizing).
                sell_set = set(day_orders["sell"])
                if day_orders["buy"]:
                    est_sell_net = 0.0
                    for sym in day_orders["sell"]:
                        if sym not in pos:
                            continue
                        p_obj = pos[sym]
                        op_s = float(arrays["open"][i, sym])
                        fac_s = float(arrays["factor"][i, sym])
                        val_s = p_obj["qty"] * op_s * fac_s
                        sg_s, am_s = _cost_in(sym, p_obj)
                        fee_s = p0_tick_fee(val_s, sg_s, am_s, True, d_date, op_s)
                        est_sell_net += val_s - fee_s
                    eq_keep_open = 0.0
                    for s_h, p_h in pos.items():
                        if s_h in sell_set:
                            continue
                        oh = float(arrays["open"][i, s_h])
                        fh = float(arrays["factor"][i, s_h])
                        px_h = oh * fh if (math.isfinite(oh) and math.isfinite(fh)) else float(last[s_h])
                        eq_keep_open += p_h["qty"] * px_h
                    avail_budget = cash + est_sell_net
                    nav_open_causal = avail_budget + eq_keep_open
                    target_per_name = nav_open_causal / float(m_target)

                    spent_buy = 0.0
                    for sym in day_orders["buy"]:
                        if sym in pos or avail_budget <= 1.0:
                            continue
                        op = float(arrays["open"][i, sym])
                        fac = float(arrays["factor"][i, sym])
                        t_chosen, fill_px = order_fill_map.get((i, sym, "buy"), (-1, op))
                        if not (math.isfinite(fill_px) and fill_px > 0.0):
                            t_chosen, fill_px = -1, op
                        if t_chosen < 0:
                            n_open_fallback_buy += 1
                        buy_taus.append(t_chosen)

                        sg, am = _cost_in(sym, None)
                        avail = min(target_per_name, avail_budget)
                        bv = p0_buy_value(avail, sg, am, fill_px)
                        raw_q, val = lot_round_buy(bv, fill_px, bool(is_star[sym]))
                        if raw_q <= 0 or val <= 0.0:
                            continue
                        fee = p0_tick_fee(val, sg, am, False, d_date, fill_px)
                        if val + fee > avail_budget + 1e-7:
                            continue
                        avail_budget = max(0.0, avail_budget - val - fee)
                        spent_buy += val + fee
                        pos[sym] = {"qty": val / (fill_px * fac), "sigma": sg, "amount": am}
                        turnover += val

                        if math.isfinite(op) and op > 0.0:
                            pi = (op / fill_px - 1.0) * 1e4
                            buy_pi_all.append(pi)
                            if is_ex:
                                buy_pi_ex.append(pi)
                                mkt_drift = float(mkt_open_to_tau[i, t_chosen] * 1e4) if (mkt_open_to_tau is not None and t_chosen >= 0) else 0.0
                                buy_pi_mktadj_ex.append(pi + mkt_drift)

                    bridge_amt = max(0.0, spent_buy - cash)
                    if nav_open_causal > 0.0:
                        bridge_fracs.append(bridge_amt / nav_open_causal)
                    cash -= spent_buy

                # Execute intraday sells at tau >= 10:00, repaying intraday cash bridge
                _exec_sells(day_orders["sell"])

        # Update end-of-day marks & cost fallbacks (identical to run_loser_exit_ledger!)
        valid_sg = np.isfinite(arrays["vol20"][i])
        valid_am = np.isfinite(arrays["size_proxy"][i])
        last_sigma[valid_sg] = arrays["vol20"][i, valid_sg]
        last_amount[valid_am] = arrays["size_proxy"][i, valid_am]

        mark = arrays["close"][i].astype(np.float64) * arrays["factor"][i].astype(np.float64)
        good = np.isfinite(mark)
        last[good] = mark[good]

        eq_close = sum(p_h["qty"] * float(last[s_h]) for s_h, p_h in pos.items())
        nav = cash + eq_close
        nav_arr[idx_o] = nav
        ret_arr[idx_o] = nav / prev_nav - 1.0 if prev_nav > 0.0 else 0.0
        to_arr[idx_o] = turnover
        cash_frac_arr[idx_o] = cash / nav if nav > 0.0 else 1.0
        prev_nav = nav

    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates_idx[first_idx:T]),
            "nav": nav_arr,
            "return_": ret_arr,
            "turnover_notional": to_arr,
            "cash_frac": cash_frac_arr,
        }
    )
    prev_navs = daily_df["nav"].shift(1, fill_value=float(capital)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * 252.0)

    def _mean_safe(lst: list[float]) -> float:
        return float(np.mean(lst)) if lst else float("nan")

    all_pi_ex = buy_pi_ex + sell_pi_ex
    all_pi_mkt_ex = buy_pi_mktadj_ex + sell_pi_mktadj_ex
    valid_bt = [t for t in buy_taus if t >= 0]
    valid_st = [t for t in sell_taus if t >= 0]

    return {
        "daily_df": daily_df,
        "ann_turnover": ann_to,
        "mean_cash_frac": float(daily_df["cash_frac"].mean()),
        "n_buys": len(buy_taus),
        "n_sells": len(sell_taus),
        "n_open_fallback_buy": n_open_fallback_buy,
        "n_open_fallback_sell": n_open_fallback_sell,
        "mean_tau_buy": float(np.mean(valid_bt)) if valid_bt else -1.0,
        "mean_tau_sell": float(np.mean(valid_st)) if valid_st else -1.0,
        "mean_tau_all": float(np.mean(valid_bt + valid_st)) if (valid_bt or valid_st) else -1.0,
        "buy_pi_full_bp": _mean_safe(buy_pi_all),
        "sell_pi_full_bp": _mean_safe(sell_pi_all),
        "buy_pi_ex_bp": _mean_safe(buy_pi_ex),
        "sell_pi_ex_bp": _mean_safe(sell_pi_ex),
        "comb_pi_ex_bp": _mean_safe(all_pi_ex),
        "buy_pi_mktadj_ex_bp": _mean_safe(buy_pi_mktadj_ex),
        "sell_pi_mktadj_ex_bp": _mean_safe(sell_pi_mktadj_ex),
        "comb_pi_mktadj_ex_bp": _mean_safe(all_pi_mkt_ex),
        "buy_taus": buy_taus,
        "sell_taus": sell_taus,
        "mean_bridge_frac": float(np.mean(bridge_fracs)) if bridge_fracs else 0.0,
        "max_bridge_frac": float(np.max(bridge_fracs)) if bridge_fracs else 0.0,
        "min_eod_cash_frac": float(np.min(cash_frac_arr)) if len(cash_frac_arr) else 0.0,
        "n_neg_eod_cash_days": int(np.sum(cash_frac_arr < -1e-9)),
    }
