"""Strictly causal, T+1-legal, EXEC_v2-compliant event labeling & portfolio exit simulator for L7 REARVIEW.

Reuses canonical EXEC_v2 limit/stale rules from `research_reframe.common.exec_v2`
and exact A-share tick fee + stamp duty calculation from `research_reframe.decision_v3`.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.common.exec_v2 import (
    DEFAULT_STALE_DAYS,
    DEFAULT_STALE_HAIRCUT,
    compute_stale_exit_cashflow,
    is_buy_blocked_exec_v2,
    is_near_limit_exec_v2,
    is_sell_blocked_exec_v2,
    statutory_limit_price,
)
from research_reframe.decision_v3 import compute_fees

# ---------------------------------------------------------------------------
# First-Passage & Shape Event Labeling (Causal on [t+1, t+H])
# ---------------------------------------------------------------------------

def label_first_passage_for_stock(
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    tradable: np.ndarray,
    eligible_entry_t: np.ndarray,
    *,
    H: int,
    U: float,
    D: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute first-passage up-event `U(H, U, D)` and mirror down-event `D_mirror(H, U, D)` for one stock.

    Parameters
    ----------
    adj_open, adj_high, adj_low : (T,) float64
        Back-adjusted (hfq) OHLC on the unified market trading calendar (NaN when suspended/absent).
    tradable : (T,) bool
        True when the stock traded on calendar day `d`.
    eligible_entry_t : (T,) bool
        True when signal day `t` is eligible AND entry at `open(t+1)` is causally fillable.
    H : int
        Forward horizon in market trading sessions `[t+1, t+H]`.
    U, D : float
        Positive barrier thresholds (e.g. `U=0.15, D=0.05`).

    Returns
    -------
    y_up : (T,) int8
        1 iff `tau_U < tau_D` strictly in `[t+1, t+H]`, else 0 (same-day tie is strictly 0).
    y_dn : (T,) int8
        Mirror down-event: 1 iff `tau_D' < tau_U'` strictly (`D'=U`, `U'=D`), else 0.
    tie_up : (T,) int8
        1 iff `tau_U == tau_D` (both hit on the same first day).
    tie_dn : (T,) int8
        1 iff `tau_D' == tau_U'` on the mirror event.
    """
    T = len(adj_open)
    y_up = np.zeros(T, dtype=np.int8)
    y_dn = np.zeros(T, dtype=np.int8)
    tie_up = np.zeros(T, dtype=np.int8)
    tie_dn = np.zeros(T, dtype=np.int8)

    elig_idx = np.flatnonzero(eligible_entry_t)
    if len(elig_idx) == 0:
        return y_up, y_dn, tie_up, tie_dn

    for t in elig_idx:
        t1 = t + 1
        if t1 >= T or not tradable[t1]:
            continue
        E = adj_open[t1]
        if not np.isfinite(E) or E <= 0.0:
            continue
        t_end = min(T, t + H + 1)  # inclusive of t+H -> slice [t+1 : t+H+1]

        up_hi_thr = E * (1.0 + U)
        up_lo_thr = E * (1.0 - D)
        dn_lo_thr = E * (1.0 - U)
        dn_hi_thr = E * (1.0 + D)

        # Scan forward [t+1 .. t+H]
        found_up_res = False
        found_dn_res = False
        for s in range(t1, t_end):
            if not tradable[s]:
                continue
            hi = adj_high[s]
            lo = adj_low[s]
            if not found_up_res:
                hit_u = hi >= up_hi_thr
                hit_d = lo <= up_lo_thr
                if hit_u and hit_d:
                    tie_up[t] = 1
                    found_up_res = True
                elif hit_u:
                    y_up[t] = 1
                    found_up_res = True
                elif hit_d:
                    found_up_res = True
            if not found_dn_res:
                hit_dm = lo <= dn_lo_thr
                hit_um = hi >= dn_hi_thr
                if hit_dm and hit_um:
                    tie_dn[t] = 1
                    found_dn_res = True
                elif hit_dm:
                    y_dn[t] = 1
                    found_dn_res = True
                elif hit_um:
                    found_dn_res = True
            if found_up_res and found_dn_res:
                break

    return y_up, y_dn, tie_up, tie_dn


def deduplicate_onsets(y: np.ndarray, H: int) -> np.ndarray:
    """Keep at most one event onset per `H` trading sessions (first day of run).

    If `y[t] == 1` is kept as an onset, days `[t+1 .. t+H-1]` are suppressed (`0`).
    """
    n = len(y)
    out = np.zeros(n, dtype=np.int8)
    next_allowed = 0
    for t in range(n):
        if t >= next_allowed and y[t] == 1:
            out[t] = 1
            next_allowed = t + H
    return out


def label_shape_family_for_stock(
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    tradable: np.ndarray,
    eligible_entry_t: np.ndarray,
    *,
    k: int,
    cum_thr: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Secondary shape family: `k` consecutive up (or mirror down) closes with `>= cum_thr` gain."""
    T = len(adj_open)
    y_up = np.zeros(T, dtype=np.int8)
    y_dn = np.zeros(T, dtype=np.int8)

    elig_idx = np.flatnonzero(eligible_entry_t)
    for t in elig_idx:
        if t + k >= T or not tradable[t]:
            continue
        c_prev = adj_close[t]
        e_px = adj_open[t + 1]
        if not (np.isfinite(c_prev) and np.isfinite(e_px) and e_px > 0.0):
            continue
        ok_up = True
        ok_dn = True
        for j in range(1, k + 1):
            s = t + j
            if not tradable[s]:
                ok_up = False
                ok_dn = False
                break
            c_cur = adj_close[s]
            if not np.isfinite(c_cur):
                ok_up = False
                ok_dn = False
                break
            if c_cur <= c_prev:
                ok_up = False
            if c_cur >= c_prev:
                ok_dn = False
            c_prev = c_cur
            if not ok_up and not ok_dn:
                break
        if ok_up and (adj_close[t + k] / e_px - 1.0) >= cum_thr:
            y_up[t] = 1
        if ok_dn and (adj_close[t + k] / e_px - 1.0) <= -cum_thr:
            y_dn[t] = 1
    return y_up, y_dn


# ---------------------------------------------------------------------------
# Exit Policy & EXEC_v2 Portfolio Simulator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExitSpec:
    name: str
    H: int = 10
    sl_pct: float | None = None      # e.g. -0.06 or -0.10
    trail_pct: float | None = None   # e.g. 0.06
    tp_pct: float | None = None      # e.g. 0.12 or 0.20 (comparison only)


@dataclass(frozen=True)
class ExecLens:
    name: str
    use_vwap5: bool = False
    near_limit_50: bool = False
    stale_days: int = DEFAULT_STALE_DAYS
    stale_haircut: float = DEFAULT_STALE_HAIRCUT
    apply_fees: bool = True


LENS_EXEC_V2 = ExecLens(name="EXEC_v2", use_vwap5=False, near_limit_50=False)
LENS_VWAP5 = ExecLens(name="VWAP5", use_vwap5=True, near_limit_50=False)
LENS_NEARLIMIT50 = ExecLens(name="NearLimit50", use_vwap5=False, near_limit_50=True)


def _deterministic_coin_flip(sym_id: int, day_idx: int, side_code: int, seed: int = 2026120753) -> bool:
    """Deterministic 50% fill indicator for NearLimit50 (True = filled, False = missed)."""
    raw = f"{seed}:{sym_id}:{day_idx}:{side_code}".encode("ascii")
    h = hashlib.blake2b(raw, digest_size=8).digest()
    return (int.from_bytes(h, "little") & 1) == 0


@dataclass
class TradeResult:
    entered: bool
    entry_day: int
    exit_day: int
    entry_adj_px: float
    exit_adj_px: float
    gross_ret: float
    net_ret: float
    exit_reason: str
    halt_days_total: int


def simulate_single_trade(
    *,
    symbol: str,
    dates: list[dt.date],
    open_px: np.ndarray,
    high_px: np.ndarray,
    low_px: np.ndarray,
    close_px: np.ndarray,
    adj_factor: np.ndarray,
    ref_close: np.ndarray,
    vol20: np.ndarray,
    amt20: np.ndarray,
    tradable: np.ndarray,
    is_st: np.ndarray,
    ipo_age: np.ndarray,
    ipo_pre_2020: bool,
    signal_day: int,
    exit_spec: ExitSpec,
    lens: ExecLens = LENS_EXEC_V2,
    m5_vwap: np.ndarray | None = None,
    slot_notional: float = 5000.0,
    sym_id: int = 0,
) -> TradeResult:
    """Simulate a single causal T+1-legal trade entering on `signal_day + 1`.

    Designed for both synthetic unit testing and diagnostic trade inspection.
    """
    T = len(dates)
    d_entry = signal_day + 1
    if d_entry >= T or not tradable[d_entry]:
        return TradeResult(False, -1, -1, float("nan"), float("nan"), 0.0, 0.0, "ineligible_halt", 0)

    o_ent = float(open_px[d_entry])
    f_ent = float(adj_factor[d_entry])
    r_ent = float(ref_close[d_entry])
    if not (np.isfinite(o_ent) and o_ent > 0.0 and np.isfinite(f_ent) and f_ent > 0.0):
        return TradeResult(False, -1, -1, float("nan"), float("nan"), 0.0, 0.0, "ineligible_px", 0)

    ts_ent = pd.Timestamp(dates[d_entry])
    st_ent = bool(is_st[d_entry])
    age_ent = float(ipo_age[d_entry])

    # EXEC_v2 limit-up open buy block (strictly uses t+1 open)
    lim_up = statutory_limit_price(
        symbol, ts_ent, r_ent, up=True, is_st=st_ent, ipo_age_days=age_ent, ipo_pre_2020=ipo_pre_2020
    )
    if lim_up is not None and o_ent >= lim_up - 0.01 - 1e-6:
        return TradeResult(False, -1, -1, float("nan"), float("nan"), 0.0, 0.0, "blocked_limit_up", 0)

    buy_blk_flag, _ = is_buy_blocked_exec_v2(
        symbol, ts_ent, o_ent, float(high_px[d_entry]), float(low_px[d_entry]), r_ent,
        float(amt20[d_entry]) if np.isfinite(amt20[d_entry]) else 1e7,
        is_st=st_ent, ipo_age_days=age_ent, ipo_pre_2020=ipo_pre_2020,
    )
    if buy_blk_flag:
        return TradeResult(False, -1, -1, float("nan"), float("nan"), 0.0, 0.0, "blocked_limit_up", 0)

    if lens.near_limit_50 and is_near_limit_exec_v2(
        symbol, ts_ent, o_ent, r_ent, up=True,
        is_st=st_ent, ipo_age_days=age_ent, ipo_pre_2020=ipo_pre_2020,
    ):
        if not _deterministic_coin_flip(sym_id, d_entry, 0):
            return TradeResult(False, -1, -1, float("nan"), float("nan"), 0.0, 0.0, "missed_near_limit", 0)

    fill_raw_ent = o_ent
    if lens.use_vwap5 and m5_vwap is not None:
        v5 = float(m5_vwap[d_entry])
        if np.isfinite(v5) and v5 > 0.0:
            fill_raw_ent = v5

    entry_adj = fill_raw_ent * f_ent
    buy_fee_rate = 0.0
    if lens.apply_fees:
        v20_e = float(vol20[d_entry]) if np.isfinite(vol20[d_entry]) else 0.025
        a20_e = float(amt20[d_entry]) if np.isfinite(amt20[d_entry]) else 3e7
        fee_b = sum(compute_fees(slot_notional, v20_e, a20_e, False, ts_ent, fill_raw_ent, "tick").values())
        buy_fee_rate = fee_b / max(slot_notional, 1.0)

    # T+1 rule: NO exit on d_entry! Initialize prior running high after d_entry.
    max_adj_high_prev = float(high_px[d_entry]) * f_ent
    last_valid_adj_close = float(close_px[d_entry]) * f_ent
    stop_adj = entry_adj * (1.0 + exit_spec.sl_pct) if exit_spec.sl_pct is not None else None
    tp_adj = entry_adj * (1.0 + exit_spec.tp_pct) if exit_spec.tp_pct is not None else None
    time_stop_day = d_entry + exit_spec.H - 1

    pending_exit = False
    pending_reason = ""
    consec_halt = 0
    total_halt = 0

    for d in range(d_entry + 1, T):
        if not tradable[d]:
            consec_halt += 1
            total_halt += 1
            if consec_halt >= lens.stale_days:
                # Stale haircut forced exit
                rec_val, _ = compute_stale_exit_cashflow(slot_notional * (last_valid_adj_close / entry_adj), lens.stale_haircut)
                gross_r = (last_valid_adj_close / entry_adj) * (1.0 - lens.stale_haircut) - 1.0
                net_r = (rec_val / slot_notional) / (1.0 + buy_fee_rate) - 1.0
                return TradeResult(True, d_entry, d, entry_adj, last_valid_adj_close * (1.0 - lens.stale_haircut), gross_r, net_r, "stale_haircut", total_halt)
            continue

        consec_halt = 0
        o_d = float(open_px[d])
        h_d = float(high_px[d])
        l_d = float(low_px[d])
        c_d = float(close_px[d])
        f_d = float(adj_factor[d])
        r_d = float(ref_close[d])
        ts_d = pd.Timestamp(dates[d])
        st_d = bool(is_st[d])
        age_d = float(ipo_age[d])

        ao_d = o_d * f_d
        ah_d = h_d * f_d
        al_d = l_d * f_d
        ac_d = c_d * f_d

        lim_dn = statutory_limit_price(
            symbol, ts_d, r_d, up=False, is_st=st_d, ipo_age_days=age_d, ipo_pre_2020=ipo_pre_2020
        )
        open_sell_blocked, _ = is_sell_blocked_exec_v2(
            symbol, ts_d, o_d, h_d, l_d, r_d,
            float(amt20[d]) if np.isfinite(amt20[d]) else 1e7,
            is_st=st_d, ipo_age_days=age_d, ipo_pre_2020=ipo_pre_2020,
        )
        close_at_lim_dn = (lim_dn is not None) and (c_d <= lim_dn + 0.005)
        one_price_lim_dn = (lim_dn is not None) and (h_d <= lim_dn + 0.005)

        def _finish(exit_adj_px: float, exit_raw_px: float, reason: str) -> TradeResult:
            gross_r = exit_adj_px / entry_adj - 1.0
            sell_val = slot_notional * (exit_adj_px / entry_adj)
            sell_fee_rate = 0.0
            if lens.apply_fees:
                v20_x = float(vol20[d]) if np.isfinite(vol20[d]) else 0.025
                a20_x = float(amt20[d]) if np.isfinite(amt20[d]) else 3e7
                fee_s = sum(compute_fees(max(sell_val, 1.0), v20_x, a20_x, True, ts_d, max(exit_raw_px, 0.01), "tick").values())
                sell_fee_rate = fee_s / max(sell_val, 1.0)
            net_r = ((1.0 + gross_r) * (1.0 - sell_fee_rate)) / (1.0 + buy_fee_rate) - 1.0
            return TradeResult(True, d_entry, d, entry_adj, exit_adj_px, gross_r, net_r, reason, total_halt)

        # 1. Carried pending exit from prior blocked day -> attempt open (or VWAP5) fill
        if pending_exit:
            if not open_sell_blocked:
                if lens.near_limit_50 and is_near_limit_exec_v2(
                    symbol, ts_d, o_d, r_d, up=False, is_st=st_d, ipo_age_days=age_d, ipo_pre_2020=ipo_pre_2020
                ) and (not _deterministic_coin_flip(sym_id, d, 1)):
                    pass  # missed near-limit sell, keep carrying
                else:
                    ex_raw = o_d
                    if lens.use_vwap5 and m5_vwap is not None and np.isfinite(m5_vwap[d]) and m5_vwap[d] > 0.0:
                        ex_raw = float(m5_vwap[d])
                    return _finish(ex_raw * f_d, ex_raw, f"{pending_reason}_carried")
            last_valid_adj_close = ac_d
            max_adj_high_prev = max(max_adj_high_prev, ah_d)
            continue

        # 2. Fixed Stop-Loss (checked from t+2 = d_entry+1)
        if stop_adj is not None and al_d <= stop_adj:
            if ao_d <= stop_adj:
                # Gap-through at open -> fill at min(stop, open) = open, unless open limit-down blocked
                if open_sell_blocked:
                    pending_exit = True
                    pending_reason = "sl_gap"
                else:
                    return _finish(ao_d, o_d, "sl_gap")
            else:
                # Intraday stop touch -> fill at stop unless stop sits at/below limit-down or one-price lock
                stop_raw = stop_adj / f_d
                if one_price_lim_dn or (lim_dn is not None and stop_raw <= lim_dn + 0.005):
                    pending_exit = True
                    pending_reason = "sl_locked"
                else:
                    return _finish(stop_adj, stop_raw, "sl")
            last_valid_adj_close = ac_d
            max_adj_high_prev = max(max_adj_high_prev, ah_d)
            continue

        # 3. Trailing Stop (strictly uses highs up to d-1, NEVER day d high!)
        if exit_spec.trail_pct is not None:
            trail_adj = max_adj_high_prev * (1.0 - exit_spec.trail_pct)
            if al_d <= trail_adj:
                if ao_d <= trail_adj:
                    if open_sell_blocked:
                        pending_exit = True
                        pending_reason = "trail_gap"
                    else:
                        return _finish(ao_d, o_d, "trail_gap")
                else:
                    trail_raw = trail_adj / f_d
                    if one_price_lim_dn or (lim_dn is not None and trail_raw <= lim_dn + 0.005):
                        pending_exit = True
                        pending_reason = "trail_locked"
                    else:
                        return _finish(trail_adj, trail_raw, "trail")
                last_valid_adj_close = ac_d
                max_adj_high_prev = max(max_adj_high_prev, ah_d)
                continue

        # 4. Take-Profit (comparison only)
        if tp_adj is not None and ah_d >= tp_adj:
            if not one_price_lim_dn:
                ex_adj = max(tp_adj, ao_d)
                return _finish(ex_adj, ex_adj / f_d, "tp")

        # 5. Time-Stop at close of t+H (d >= time_stop_day)
        if d >= time_stop_day:
            if close_at_lim_dn:
                pending_exit = True
                pending_reason = "time_stop"
            else:
                return _finish(ac_d, c_d, "time_stop")

        # Update state strictly AFTER day d exit checks
        last_valid_adj_close = ac_d
        max_adj_high_prev = max(max_adj_high_prev, ah_d)

    # End of data horizon -> mark at last valid close without fee distortion
    gross_r = last_valid_adj_close / entry_adj - 1.0
    net_r = (1.0 + gross_r) / (1.0 + buy_fee_rate) - 1.0
    return TradeResult(True, d_entry, T - 1, entry_adj, last_valid_adj_close, gross_r, net_r, "end_of_sample", total_halt)


# ---------------------------------------------------------------------------
# Fast Dense-Matrix Portfolio Simulator (Exact Mark-to-Market, Cash & Slots)
# ---------------------------------------------------------------------------

@dataclass
class MarketMatrices:
    """Compact `(T, S)` dense arrays for fast, exact EXEC_v2 REARVIEW portfolio simulation."""
    dates: list[dt.date]
    date_ts: list[pd.Timestamp]
    symbols: list[str]
    is_bse_sym_arr: np.ndarray      # (S,) bool
    open_px: np.ndarray             # (T, S) float32
    high_px: np.ndarray             # (T, S) float32
    low_px: np.ndarray              # (T, S) float32
    close_px: np.ndarray            # (T, S) float32
    adj_factor: np.ndarray          # (T, S) float32
    ref_close: np.ndarray           # (T, S) float32
    lim_up: np.ndarray              # (T, S) float32 (NaN if uncapped)
    lim_dn: np.ndarray              # (T, S) float32 (NaN if uncapped)
    vol20: np.ndarray               # (T, S) float32
    amt20: np.ndarray               # (T, S) float32
    m5_vwap: np.ndarray             # (T, S) float32 (NaN if absent)
    tradable: np.ndarray            # (T, S) bool
    open_buy_blocked: np.ndarray    # (T, S) bool (precomputed EXEC_v2 open limit-up block)
    open_sell_blocked: np.ndarray   # (T, S) bool (precomputed EXEC_v2 open limit-down block)
    near_lim_up: np.ndarray         # (T, S) bool (within 1% of statutory limit-up)
    near_lim_dn: np.ndarray         # (T, S) bool (within 1% of statutory limit-down)


def simulate_portfolio(
    mkt: MarketMatrices,
    daily_picks: dict[int, list[int]],
    *,
    start_day: int,
    end_day: int,
    N_slots: int,
    exit_spec: ExitSpec,
    lens: ExecLens = LENS_EXEC_V2,
    exclude_bse: bool = False,
    initial_capital: float = 1_000_000.0,
    dynamic_n_when_exceeds: bool = False,
) -> dict[str, Any]:
    """Exact mark-to-market overlapping-cohort portfolio simulator under EXEC_v2.

    - Signal on day `t` (`daily_picks[t]`) enters at `open(t+1)` (or `m5_vwap(t+1)` for VWAP5).
    - No backfill: an ineligible pick leaves its `1/N` slot in cash earning 0%.
    - No reinvestment of idle cash until the slot frees.
    - Strictly T+1 legal: zero exits on entry day `d`.
    - Exact `decision_v3.compute_fees(..., "tick")` at 1M RMB book scale.
    """
    H = exit_spec.H
    T_span = end_day - start_day + 1
    dates_out = mkt.dates[start_day : end_day + 1]
    equity_arr = np.empty(T_span, dtype=np.float64)
    exposure_arr = np.empty(T_span, dtype=np.float64)
    daily_ret_arr = np.zeros(T_span, dtype=np.float64)

    # Open positions: list of mutable lists for C-speed inner loop
    # [sym, adj_shares, entry_adj, entry_day, max_adj_high_prev, last_adj_close,
    #  stop_adj, tp_adj, time_stop_day, consec_halt, pending_exit_flag]
    positions: list[list[Any]] = []
    cash = float(initial_capital)
    prev_equity = float(initial_capital)

    n_attempted = 0
    n_entered = 0
    n_blocked_lu = 0
    n_missed_nl = 0
    n_stale_exits = 0
    n_sell_carried = 0
    n_exits_closed = 0
    sum_trade_net_ret = 0.0
    n_trade_net_ret = 0

    open_px = mkt.open_px
    high_px = mkt.high_px
    low_px = mkt.low_px
    close_px = mkt.close_px
    adj_f = mkt.adj_factor
    lim_dn_arr = mkt.lim_dn
    vol20_arr = mkt.vol20
    amt20_arr = mkt.amt20
    m5_arr = mkt.m5_vwap
    trad_arr = mkt.tradable
    buy_blk = mkt.open_buy_blocked
    sell_blk = mkt.open_sell_blocked
    nl_up = mkt.near_lim_up
    nl_dn = mkt.near_lim_dn
    bse_arr = mkt.is_bse_sym_arr
    date_ts = mkt.date_ts

    sl_pct = exit_spec.sl_pct
    trail_pct = exit_spec.trail_pct
    tp_pct = exit_spec.tp_pct
    use_vwap5 = lens.use_vwap5
    near_lim50 = lens.near_limit_50
    stale_days = lens.stale_days
    stale_hc = lens.stale_haircut
    apply_fees = lens.apply_fees

    for idx_out, d in enumerate(range(start_day, end_day + 1)):
        ts_d = date_ts[d]

        # ------------------------------------------------------------------
        # Step A: Execute carried pending sells at morning open (or VWAP5)
        # ------------------------------------------------------------------
        if positions:
            keep_pos: list[list[Any]] = []
            for p in positions:
                if p[10]:  # pending_exit_flag
                    s = p[0]
                    if not trad_arr[d, s]:
                        p[9] += 1
                        if p[9] >= stale_days:
                            rec, _ = compute_stale_exit_cashflow(p[1] * p[5], stale_hc)
                            cash += rec
                            n_stale_exits += 1
                            n_exits_closed += 1
                            sum_trade_net_ret += (rec / max(p[11], 1.0)) - 1.0
                            n_trade_net_ret += 1
                            continue
                        keep_pos.append(p)
                        continue
                    p[9] = 0
                    if sell_blk[d, s]:
                        n_sell_carried += 1
                        p[5] = float(close_px[d, s]) * float(adj_f[d, s])
                        p[4] = max(p[4], float(high_px[d, s]) * float(adj_f[d, s]))
                        keep_pos.append(p)
                        continue
                    if near_lim50 and nl_dn[d, s] and (not _deterministic_coin_flip(s, d, 1)):
                        n_sell_carried += 1
                        p[5] = float(close_px[d, s]) * float(adj_f[d, s])
                        p[4] = max(p[4], float(high_px[d, s]) * float(adj_f[d, s]))
                        keep_pos.append(p)
                        continue
                    ex_raw = float(open_px[d, s])
                    if use_vwap5:
                        v5 = float(m5_arr[d, s])
                        if np.isfinite(v5) and v5 > 0.0:
                            ex_raw = v5
                    ex_adj = ex_raw * float(adj_f[d, s])
                    val = p[1] * ex_adj
                    fee = 0.0
                    if apply_fees:
                        v20_x = float(vol20_arr[d, s])
                        a20_x = float(amt20_arr[d, s])
                        if not np.isfinite(v20_x) or v20_x <= 0.0:
                            v20_x = 0.025
                        if not np.isfinite(a20_x) or a20_x <= 0.0:
                            a20_x = 3e7
                        fee = sum(compute_fees(max(val, 1.0), v20_x, a20_x, True, ts_d, max(ex_raw, 0.01), "tick").values())
                    proceeds = max(val - fee, 0.0)
                    cash += proceeds
                    n_exits_closed += 1
                    sum_trade_net_ret += (proceeds / max(p[11], 1.0)) - 1.0
                    n_trade_net_ret += 1
                else:
                    keep_pos.append(p)
            positions = keep_pos

        # ------------------------------------------------------------------
        # Step B: Enter new cohort from signal day t = d - 1 (NO BACKFILL!)
        # ------------------------------------------------------------------
        sig_day = d - 1
        picks = daily_picks.get(sig_day)
        if picks:
            if exclude_bse:
                picks_use = [s for s in picks if not bse_arr[s]]
            else:
                picks_use = picks
            n_picks = len(picks_use)
            if n_picks > 0:
                denom = max(N_slots, n_picks) if dynamic_n_when_exceeds else N_slots
                cohort_budget = min(cash, prev_equity / float(H))
                if cohort_budget > 100.0 and denom > 0:
                    slot_budget = cohort_budget / float(denom)
                    for s in picks_use[:denom]:
                        n_attempted += 1
                        if not trad_arr[d, s]:
                            continue
                        if buy_blk[d, s]:
                            n_blocked_lu += 1
                            continue
                        if near_lim50 and nl_up[d, s] and (not _deterministic_coin_flip(s, d, 0)):
                            n_missed_nl += 1
                            continue
                        o_raw = float(open_px[d, s])
                        f_d = float(adj_f[d, s])
                        if not (np.isfinite(o_raw) and o_raw > 0.0 and np.isfinite(f_d) and f_d > 0.0):
                            continue
                        fill_raw = o_raw
                        if use_vwap5:
                            v5 = float(m5_arr[d, s])
                            if np.isfinite(v5) and v5 > 0.0:
                                fill_raw = v5
                        fee_b = 0.0
                        if apply_fees:
                            v20_e = float(vol20_arr[d, s])
                            a20_e = float(amt20_arr[d, s])
                            if not np.isfinite(v20_e) or v20_e <= 0.0:
                                v20_e = 0.025
                            if not np.isfinite(a20_e) or a20_e <= 0.0:
                                a20_e = 3e7
                            fee_b = sum(compute_fees(slot_budget, v20_e, a20_e, False, ts_d, max(fill_raw, 0.01), "tick").values())
                        total_outlay = slot_budget
                        invest_val = max(total_outlay - fee_b, 0.0)
                        if invest_val <= 0.0 or cash < total_outlay - 1e-6:
                            continue
                        cash -= total_outlay
                        ent_adj = fill_raw * f_d
                        adj_shares = invest_val / ent_adj
                        hi_adj = float(high_px[d, s]) * f_d
                        cl_adj = float(close_px[d, s]) * f_d
                        stop_a = ent_adj * (1.0 + sl_pct) if sl_pct is not None else -1.0
                        tp_a = ent_adj * (1.0 + tp_pct) if tp_pct is not None else -1.0
                        # [sym, adj_shares, entry_adj, entry_day, max_adj_high_prev, last_adj_close,
                        #  stop_adj, tp_adj, time_stop_day, consec_halt, pending_exit, outlay]
                        positions.append([
                            s, adj_shares, ent_adj, d, hi_adj, cl_adj,
                            stop_a, tp_a, d + H - 1, 0, False, total_outlay,
                        ])
                        n_entered += 1

        # ------------------------------------------------------------------
        # Step C: Intraday & Close Exits (STRICTLY for entry_day < d -> T+1!)
        # ------------------------------------------------------------------
        if positions:
            next_pos: list[list[Any]] = []
            for p in positions:
                if p[3] == d:
                    # Entered today -> T+1 forbids any exit today!
                    next_pos.append(p)
                    continue
                if p[10]:
                    # Already marked pending earlier today (blocked open sell)
                    next_pos.append(p)
                    continue

                s = p[0]
                if not trad_arr[d, s]:
                    p[9] += 1
                    if p[9] >= stale_days:
                        rec, _ = compute_stale_exit_cashflow(p[1] * p[5], stale_hc)
                        cash += rec
                        n_stale_exits += 1
                        n_exits_closed += 1
                        sum_trade_net_ret += (rec / max(p[11], 1.0)) - 1.0
                        n_trade_net_ret += 1
                        continue
                    next_pos.append(p)
                    continue

                p[9] = 0
                o_d = float(open_px[d, s])
                h_d = float(high_px[d, s])
                l_d = float(low_px[d, s])
                c_d = float(close_px[d, s])
                f_d = float(adj_f[d, s])
                ao_d = o_d * f_d
                ah_d = h_d * f_d
                al_d = l_d * f_d
                ac_d = c_d * f_d
                ld_px = float(lim_dn_arr[d, s])
                has_ld = np.isfinite(ld_px)
                one_price_ld = has_ld and (h_d <= ld_px + 0.005)
                close_ld = has_ld and (c_d <= ld_px + 0.005)

                exited = False
                ex_adj = 0.0
                ex_raw = 0.0

                # 1. Fixed Stop-Loss
                stop_a = p[6]
                if stop_a > 0.0 and al_d <= stop_a:
                    if ao_d <= stop_a:
                        if sell_blk[d, s]:
                            p[10] = True
                            n_sell_carried += 1
                        else:
                            exited = True
                            ex_adj = ao_d
                            ex_raw = o_d
                    else:
                        stop_raw = stop_a / f_d
                        if one_price_ld or (has_ld and stop_raw <= ld_px + 0.005):
                            p[10] = True
                            n_sell_carried += 1
                        else:
                            exited = True
                            ex_adj = stop_a
                            ex_raw = stop_raw

                # 2. Trailing Stop (uses strictly prior high p[4])
                if (not exited) and (not p[10]) and (trail_pct is not None):
                    trail_a = p[4] * (1.0 - trail_pct)
                    if al_d <= trail_a:
                        if ao_d <= trail_a:
                            if sell_blk[d, s]:
                                p[10] = True
                                n_sell_carried += 1
                            else:
                                exited = True
                                ex_adj = ao_d
                                ex_raw = o_d
                        else:
                            trail_raw = trail_a / f_d
                            if one_price_ld or (has_ld and trail_raw <= ld_px + 0.005):
                                p[10] = True
                                n_sell_carried += 1
                            else:
                                exited = True
                                ex_adj = trail_a
                                ex_raw = trail_raw

                # 3. Take-Profit (comparison only)
                tp_a = p[7]
                if (not exited) and (not p[10]) and tp_a > 0.0 and ah_d >= tp_a:
                    if not one_price_ld:
                        exited = True
                        ex_adj = max(tp_a, ao_d)
                        ex_raw = ex_adj / f_d

                # 4. Time-stop at close of t+H
                if (not exited) and (not p[10]) and (d >= p[8]):
                    if close_ld:
                        p[10] = True
                        n_sell_carried += 1
                    else:
                        exited = True
                        ex_adj = ac_d
                        ex_raw = c_d

                if exited:
                    val = p[1] * ex_adj
                    fee = 0.0
                    if apply_fees:
                        v20_x = float(vol20_arr[d, s])
                        a20_x = float(amt20_arr[d, s])
                        if not np.isfinite(v20_x) or v20_x <= 0.0:
                            v20_x = 0.025
                        if not np.isfinite(a20_x) or a20_x <= 0.0:
                            a20_x = 3e7
                        fee = sum(compute_fees(max(val, 1.0), v20_x, a20_x, True, ts_d, max(ex_raw, 0.01), "tick").values())
                    proceeds = max(val - fee, 0.0)
                    cash += proceeds
                    n_exits_closed += 1
                    sum_trade_net_ret += (proceeds / max(p[11], 1.0)) - 1.0
                    n_trade_net_ret += 1
                else:
                    # Update mark-to-market & strictly prior high AFTER exit checks
                    p[5] = ac_d
                    if ah_d > p[4]:
                        p[4] = ah_d
                    next_pos.append(p)
            positions = next_pos

        # ------------------------------------------------------------------
        # Step D: End-of-day mark-to-market equity & exposure
        # ------------------------------------------------------------------
        pos_val = 0.0
        for p in positions:
            pos_val += p[1] * p[5]
        eq = cash + pos_val
        equity_arr[idx_out] = eq
        exposure_arr[idx_out] = pos_val / eq if eq > 0.0 else 0.0
        if idx_out > 0:
            daily_ret_arr[idx_out] = (eq / prev_equity - 1.0) if prev_equity > 0.0 else 0.0
        else:
            daily_ret_arr[idx_out] = (eq / initial_capital - 1.0)
        prev_equity = eq

    return {
        "dates": dates_out,
        "daily_ret": daily_ret_arr,
        "equity": equity_arr,
        "exposure": exposure_arr,
        "avg_exposure": float(np.mean(exposure_arr)) if len(exposure_arr) else 0.0,
        "n_attempted": n_attempted,
        "n_entered": n_entered,
        "fill_rate": float(n_entered / n_attempted) if n_attempted > 0 else 0.0,
        "n_blocked_lu": n_blocked_lu,
        "n_missed_nl": n_missed_nl,
        "n_stale_exits": n_stale_exits,
        "n_sell_carried": n_sell_carried,
        "n_exits_closed": n_exits_closed,
        "mean_trade_net_ret": float(sum_trade_net_ret / n_trade_net_ret) if n_trade_net_ret > 0 else float("nan"),
    }
