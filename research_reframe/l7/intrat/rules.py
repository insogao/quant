"""Shared exact A-share execution rules, fees, lot-rounding, limits, and bar-convention helpers for L7 INTRAT (I069 / E058).

Implements `L7_INTRAT_SYNTHESIS_v0.2.md` §0–§1:
- Primary cost basis (user's actual account terms, 2026-12-08):
  * Commission   : 0.85‱ (0.000085) per side, NO 5-RMB minimum (免五).
  * Stamp duty   : 0.1% (0.001) on sell before 2023-08-28; 0.05% (0.0005) on sell from 2023-08-28 onward; 0 on buy.
  * Transfer fee : 0.001% (0.00001) per side (both buy and sell).
  * Spread       : decision_v3 tick half-spread max(5 bp, 0.5 * 0.01 / price) per side.
  * Impact       : decision_v3 min(0.10, max(0, sigma) * sqrt(notional / max(amount, 1.0))) per side.
- Secondary cost lenses:
  * `min5_2p5bp` : 5-RMB minimum commission at 2.5‱ (0.00025) per side, same stamp/transfer/spread/impact.
  * `stamp_5bp`  : counterfactual constant 0.05% stamp duty across all years (with primary 0.85‱ no-min commission).
- Lot rounding:
  * Main / ChiNext / BSE : floor(f * qty_base / 100) * 100 (0 if < 100).
  * STAR (688/689)       : >= 200 shares in 1-share increments (floor(f * qty_base) if >= 200, else 0).
- Limit-blocking & consecutive limit-up (连板) carry via `common.exec_v2.statutory_limit_price`.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.common.exec_v2 import (
    ExecV2Config,
    classify_board_sym,
    is_buy_blocked_exec_v2,
    is_near_limit_exec_v2,
    is_sell_blocked_exec_v2,
    near_limit_crn_u,
    statutory_limit_price,
)

MAX_INTRAT_DATE: dt.date = dt.date(2024, 12, 31)
DISCOVERY_MAX_DATE: dt.date = dt.date(2021, 12, 31)
STAMP_CUT_DATE: dt.date = dt.date(2023, 8, 28)
SH_CLOSE_AUCTION_DATE: dt.date = dt.date(2018, 8, 20)

# Primary account terms (user 2026-12-08)
PRIMARY_COMM_RATE: float = 0.000085  # 0.85‱ per side, no minimum
PRIMARY_MIN_COMM: float = 0.0
TRANSFER_FEE_RATE: float = 0.00001   # 0.001% per side
STAMP_RATE_PRE: float = 0.001        # 0.1% sell only before 2023-08-28
STAMP_RATE_POST: float = 0.0005      # 0.05% sell only from 2023-08-28
TICK_SIZE: float = 0.01
MIN_HALF_SPREAD: float = 0.0005      # 5 bp

# Secondary cost lens: 5-RMB min at 2.5‱
SEC_MIN5_COMM_RATE: float = 0.00025  # 2.5‱
SEC_MIN5_MIN_COMM: float = 5.0

# Participation guard (Opus M3): window amount >= 20 * ticket (<= 5% participation)
MAX_WINDOW_PARTICIPATION: float = 0.05
LIMIT_EPS: float = 0.0051

BOARD_TO_ID: dict[str, int] = {"main": 0, "chinext": 1, "star": 2, "bse": 3}
ID_TO_BOARD: dict[int, str] = {v: k for k, v in BOARD_TO_ID.items()}

# Explicit 2011..2024 minute file year range (NEVER GLOB)
ALLOWED_MINUTE_YEARS: tuple[int, ...] = tuple(range(2011, 2025))


@dataclass(frozen=True)
class CostSpec:
    name: str
    comm_rate: float = PRIMARY_COMM_RATE
    min_comm_rmb: float = PRIMARY_MIN_COMM
    transfer_rate: float = TRANSFER_FEE_RATE
    constant_stamp_rate: float | None = None  # None -> canonical 2023-08-28 step (0.1% -> 0.05%)
    include_spread: bool = True
    include_impact: bool = True


COST_PRIMARY = CostSpec(name="primary_0p85bp_nomin")
COST_MIN5_2P5BP = CostSpec(
    name="sec_min5_2p5bp",
    comm_rate=SEC_MIN5_COMM_RATE,
    min_comm_rmb=SEC_MIN5_MIN_COMM,
)
COST_STAMP_5BP = CostSpec(
    name="sec_stamp_5bp",
    comm_rate=PRIMARY_COMM_RATE,
    min_comm_rmb=PRIMARY_MIN_COMM,
    constant_stamp_rate=STAMP_RATE_POST,
)


def assert_date_le(dates: Any, label: str, cap: dt.date = MAX_INTRAT_DATE) -> None:
    """Hard date-cap assertion; fails immediately if any date exceeds `cap`."""
    if isinstance(dates, dt.datetime):
        d_max = dates.date()
    elif isinstance(dates, dt.date):
        d_max = dates
    elif isinstance(dates, pd.Timestamp):
        d_max = dates.date()
    elif hasattr(dates, "max") and hasattr(dates, "len"):
        if dates.len() == 0:
            return
        d_max = dates.max()
        if isinstance(d_max, dt.datetime):
            d_max = d_max.date()
    else:
        arr = np.asarray(dates)
        if arr.size == 0:
            return
        if np.issubdtype(arr.dtype, np.datetime64):
            d_max = arr.astype("datetime64[D]").max().item()
        else:
            d_max = max(d.date() if isinstance(d, (dt.datetime, pd.Timestamp)) else dt.date.fromisoformat(str(d)[:10]) for d in arr)
    if d_max > cap:
        raise AssertionError(f"DATE CAP VIOLATION in {label}: max date {d_max} > {cap}")


def utc_ms_to_cst_date_mod(ts_ms: int) -> tuple[dt.date, int]:
    """Convert a UTC epoch-ms timestamp to CST (Asia/Shanghai, UTC+8) `(date, minute_of_day)`.

    Bars are end-labeled: `mod = 570` is `09:30` (opening auction), `mod = 571` is `09:31`
    covering `[09:30, 09:31)`, `mod = 600` is `10:00` covering `[09:59, 10:00)`, `mod = 900` is `15:00`.
    """
    dt_cst = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.timezone.utc) + dt.timedelta(hours=8)
    return dt_cst.date(), dt_cst.hour * 60 + dt_cst.minute


def lot_round_t_shares(qty_base: int, frac: float, symbol: str) -> int:
    """Round `frac * qty_base` down to a legal A-share round-trip T lot size.

    - Main / ChiNext / BSE: multiples of 100 shares (`floor(frac * qty_base / 100) * 100`; 0 if < 100).
    - STAR (688/689): minimum 200 shares, 1-share increments above 200 (`floor(frac * qty_base)` if >= 200, else 0).
    """
    if qty_base <= 0 or frac <= 0.0:
        return 0
    raw = int(math.floor(float(frac) * float(qty_base) + 1e-9))
    raw = min(raw, int(qty_base))
    board = classify_board_sym(symbol)
    if board == "star":
        return raw if raw >= 200 else 0
    return (raw // 100) * 100


def compute_leg_fees(
    notional: float,
    price: float,
    sigma: float,
    daily_amount: float,
    sell: bool,
    trade_date: dt.date | pd.Timestamp | str,
    cost_spec: CostSpec = COST_PRIMARY,
) -> dict[str, float]:
    """Compute exact per-leg fee components in RMB under `cost_spec`."""
    val = float(abs(notional))
    if val <= 0.0 or not np.isfinite(val):
        return {"commission": 0.0, "minimum_premium": 0.0, "stamp": 0.0, "transfer": 0.0, "spread": 0.0, "impact": 0.0, "total": 0.0}

    d_obj = trade_date.date() if isinstance(trade_date, (dt.datetime, pd.Timestamp)) else (
        dt.date.fromisoformat(str(trade_date)[:10]) if isinstance(trade_date, str) else trade_date
    )
    comm_raw = val * cost_spec.comm_rate
    min_prem = max(0.0, cost_spec.min_comm_rmb - comm_raw) if cost_spec.min_comm_rmb > 0.0 else 0.0
    if sell:
        s_rate = (
            cost_spec.constant_stamp_rate
            if cost_spec.constant_stamp_rate is not None
            else (STAMP_RATE_POST if d_obj >= STAMP_CUT_DATE else STAMP_RATE_PRE)
        )
        stamp = val * s_rate
    else:
        stamp = 0.0
    transfer = val * cost_spec.transfer_rate

    px = float(price) if (price is not None and np.isfinite(price) and price > 0.0) else None
    half_spread = max(MIN_HALF_SPREAD, 0.5 * TICK_SIZE / px) if px is not None else MIN_HALF_SPREAD
    spread = val * half_spread if cost_spec.include_spread else 0.0

    sig = float(sigma) if (sigma is not None and np.isfinite(sigma) and sigma > 0.0) else 0.02
    amt = float(daily_amount) if (daily_amount is not None and np.isfinite(daily_amount) and daily_amount > 0.0) else 1e7
    imp_rate = min(0.10, sig * math.sqrt(val / max(amt, 1.0)))
    impact = val * imp_rate if cost_spec.include_impact else 0.0

    total = comm_raw + min_prem + stamp + transfer + spread + impact
    return {
        "commission": comm_raw,
        "minimum_premium": min_prem,
        "stamp": stamp,
        "transfer": transfer,
        "spread": spread,
        "impact": impact,
        "total": total,
    }


def estimate_roundtrip_cost_rate(
    notional: float,
    price: float,
    sigma: float,
    daily_amount: float,
    trade_date: dt.date | pd.Timestamp | str,
    cost_spec: CostSpec = COST_PRIMARY,
) -> float:
    """Causal pre-trade round-trip cost rate (fraction of notional, e.g. 0.0025 = 25 bp) for Model M's trigger."""
    val = float(abs(notional))
    if val <= 0.0:
        return float("inf")
    f_sell = compute_leg_fees(val, price, sigma, daily_amount, True, trade_date, cost_spec)["total"]
    f_buy = compute_leg_fees(val, price, sigma, daily_amount, False, trade_date, cost_spec)["total"]
    return (f_sell + f_buy) / val


def is_price_at_limit_up(px: float, limit_up_px: float) -> bool:
    if not (np.isfinite(px) and np.isfinite(limit_up_px) and limit_up_px > 0.0):
        return False
    return float(px) >= float(limit_up_px) - LIMIT_EPS


def is_price_at_limit_down(px: float, limit_down_px: float) -> bool:
    if not (np.isfinite(px) and np.isfinite(limit_down_px) and limit_down_px > 0.0):
        return False
    return float(px) <= float(limit_down_px) + LIMIT_EPS


def check_zheng_t_sell_fillable(
    *,
    close_decision: float,
    window_vwap: float,
    window_vol: float,
    window_amt: float,
    window_min_close: float,
    limit_up_px: float,
    limit_down_px: float,
    notional: float,
    symbol: str,
    trade_date: dt.date,
    near_limit50: bool = False,
    reference_close: float = float("nan"),
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
    near_limit_seed: int | None = None,
) -> tuple[bool, str]:
    """Check whether a 正T morning sell is eligible & fillable under §1 rules."""
    # Pre-declared exclusion (§1 line 60): exclude names at limit-up at decision time
    if is_price_at_limit_up(close_decision, limit_up_px):
        return False, "excluded_lu_at_decision"
    if not (np.isfinite(window_vwap) and window_vwap > 0.0 and np.isfinite(window_vol) and window_vol > 0.0):
        return False, "blocked_no_sell_volume"
    if not np.isfinite(window_amt) or window_amt < (notional / MAX_WINDOW_PARTICIPATION):
        return False, "blocked_low_window_liquidity"
    if is_price_at_limit_down(window_min_close, limit_down_px):
        return False, "blocked_sell_limit_down"
    if near_limit50 and np.isfinite(reference_close) and reference_close > 0.0:
        if is_near_limit_exec_v2(
            symbol, trade_date, window_vwap, reference_close, up=False,
            is_st=is_st, ipo_age_days=ipo_age_days, ipo_pre_2020=ipo_pre_2020,
        ):
            d_str = trade_date.isoformat() if hasattr(trade_date, "isoformat") else str(trade_date)
            seed = int(ExecV2Config().near_limit_seed) if near_limit_seed is None else int(near_limit_seed)
            if near_limit_crn_u(d_str, symbol, "sell_T", seed) >= 0.5:
                return False, "blocked_sell_near_limit50"
    return True, "ok"


def check_zheng_t_restore_fillable(
    *,
    window_vwap: float,
    window_vol: float,
    window_amt: float,
    window_max_close: float,
    limit_up_px: float,
    notional: float,
    symbol: str,
    trade_date: dt.date,
    near_limit50: bool = False,
    reference_close: float = float("nan"),
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
    near_limit_seed: int | None = None,
) -> tuple[bool, str]:
    """Check whether the 14:51–14:55 正T restore (buyback) is fillable under §1 rules."""
    if not (np.isfinite(window_vwap) and window_vwap > 0.0 and np.isfinite(window_vol) and window_vol > 0.0):
        return False, "blocked_no_restore_volume"
    if is_price_at_limit_up(window_max_close, limit_up_px):
        return False, "blocked_restore_limit_up"
    if near_limit50 and np.isfinite(reference_close) and reference_close > 0.0:
        if is_near_limit_exec_v2(
            symbol, trade_date, window_vwap, reference_close, up=True,
            is_st=is_st, ipo_age_days=ipo_age_days, ipo_pre_2020=ipo_pre_2020,
        ):
            d_str = trade_date.isoformat() if hasattr(trade_date, "isoformat") else str(trade_date)
            seed = int(ExecV2Config().near_limit_seed) if near_limit_seed is None else int(near_limit_seed)
            if near_limit_crn_u(d_str, symbol, "buy_T", seed) >= 0.5:
                return False, "blocked_restore_near_limit50"
    return True, "ok"


def resolve_carry_buyback_sequence(
    *,
    symbol: str,
    sell_date: dt.date,
    sell_factor: float,
    subsequent_days: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resolve a failed 正T restore across consecutive opens (`连板` consecutive limit-up carry).

    Each element of `subsequent_days` is a dict for day `d + k` (`k = 1, 2, ...`):
      {
        "date": dt.date,
        "open": float,
        "close": float,
        "amount": float,
        "factor": float,
        "reference_close": float,
        "is_st": bool,
        "ipo_age_days": float,
        "ipo_pre_2020": bool,
        "base_exited_at_open": bool,  # True if Module B causally exited this stock at open(d+k)
      }
    Returns fill day index `k` (1-indexed), fill price adjusted to `sell_factor`, `n_blocked_days`,
    and whether settled via Module B open exit.
    """
    n_blocked = 0
    for k, row in enumerate(subsequent_days, start=1):
        op = float(row["open"])
        amt = float(row["amount"])
        fac = float(row["factor"])
        ref = float(row["reference_close"])
        d_k = row["date"]
        tradable = np.isfinite(op) and op > 0.0 and np.isfinite(amt) and amt > 0.0 and np.isfinite(fac) and fac > 0.0
        if not tradable:
            n_blocked += 1
            continue
        # If Module B causally scheduled an exit at open(d+k) (known only after close of d+k-1)
        # and the stock is sellable at open(d+k), the short restore nets against the base exit.
        if row.get("base_exited_at_open", False):
            adj_px = op * (fac / sell_factor)
            return {
                "filled": True,
                "carry_days": k,
                "fill_date": d_k,
                "fill_px_raw": op,
                "fill_px_adj_to_sell_day": adj_px,
                "fill_factor": fac,
                "n_blocked_days": n_blocked,
                "settled_by_base_exit": True,
            }
        # Otherwise check EXEC_v2 opening limit-up buy block (handles consecutive 连板!)
        hi_px = float(row.get("high", op))
        lo_px = float(row.get("low", op))
        blocked, _reason = is_buy_blocked_exec_v2(
            symbol,
            d_k,
            op,
            hi_px,
            lo_px,
            ref,
            amt,
            is_st=bool(row.get("is_st", False)),
            ipo_age_days=float(row.get("ipo_age_days", 999.0)),
            ipo_pre_2020=bool(row.get("ipo_pre_2020", True)),
            block_opening_limit_buy=True,
        )
        if blocked:
            n_blocked += 1
            continue
        adj_px = op * (fac / sell_factor)
        return {
            "filled": True,
            "carry_days": k,
            "fill_date": d_k,
            "fill_px_raw": op,
            "fill_px_adj_to_sell_day": adj_px,
            "fill_factor": fac,
            "n_blocked_days": n_blocked,
            "settled_by_base_exit": False,
        }
    return {
        "filled": False,
        "carry_days": len(subsequent_days),
        "fill_date": subsequent_days[-1]["date"] if subsequent_days else sell_date,
        "fill_px_raw": float("nan"),
        "fill_px_adj_to_sell_day": float("nan"),
        "fill_factor": float("nan"),
        "n_blocked_days": n_blocked,
        "settled_by_base_exit": False,
    }


def check_fan_t_buy_fillable(
    *,
    close_decision: float,
    window_vwap: float,
    window_vol: float,
    window_amt: float,
    window_max_close: float,
    limit_up_px: float,
    limit_down_px: float,
    notional: float,
) -> tuple[bool, str]:
    """Check whether a 反T morning buy (`10:02–10:06`) is fillable."""
    if is_price_at_limit_down(close_decision, limit_down_px):
        return False, "excluded_ld_at_decision"
    if not (np.isfinite(window_vwap) and window_vwap > 0.0 and np.isfinite(window_vol) and window_vol > 0.0):
        return False, "blocked_no_buy_volume"
    if not np.isfinite(window_amt) or window_amt < (notional / MAX_WINDOW_PARTICIPATION):
        return False, "blocked_low_window_liquidity"
    if is_price_at_limit_up(window_max_close, limit_up_px):
        return False, "blocked_buy_limit_up"
    return True, "ok"


def check_fan_t_restore_sell_fillable(
    *,
    window_vwap: float,
    window_vol: float,
    window_min_close: float,
    limit_down_px: float,
) -> tuple[bool, str]:
    """Check whether a 反T afternoon restore sell (`14:51–14:55`) is fillable."""
    if not (np.isfinite(window_vwap) and window_vwap > 0.0 and np.isfinite(window_vol) and window_vol > 0.0):
        return False, "blocked_no_restore_volume"
    if is_price_at_limit_down(window_min_close, limit_down_px):
        return False, "blocked_restore_limit_down"
    return True, "ok"


def resolve_fan_t_carry_sell_sequence(
    *,
    symbol: str,
    buy_date: dt.date,
    buy_factor: float,
    subsequent_days: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resolve a failed 反T afternoon restore sell across consecutive opens (`连跌停` carry)."""
    n_blocked = 0
    for k, row in enumerate(subsequent_days, start=1):
        op = float(row["open"])
        amt = float(row["amount"])
        fac = float(row["factor"])
        ref = float(row["reference_close"])
        d_k = row["date"]
        tradable = np.isfinite(op) and op > 0.0 and np.isfinite(amt) and amt > 0.0 and np.isfinite(fac) and fac > 0.0
        if not tradable:
            n_blocked += 1
            continue
        hi_px = float(row.get("high", op))
        lo_px = float(row.get("low", op))
        blocked, _reason = is_sell_blocked_exec_v2(
            symbol,
            d_k,
            op,
            hi_px,
            lo_px,
            ref,
            amt,
            is_st=bool(row.get("is_st", False)),
            ipo_age_days=float(row.get("ipo_age_days", 999.0)),
            ipo_pre_2020=bool(row.get("ipo_pre_2020", True)),
            block_opening_limit_sell=True,
        )
        if blocked:
            n_blocked += 1
            continue
        adj_px = op * (fac / buy_factor)
        return {
            "filled": True,
            "carry_days": k,
            "fill_date": d_k,
            "fill_px_raw": op,
            "fill_px_adj_to_buy_day": adj_px,
            "fill_factor": fac,
            "n_blocked_days": n_blocked,
        }
    return {
        "filled": False,
        "carry_days": len(subsequent_days),
        "fill_date": subsequent_days[-1]["date"] if subsequent_days else buy_date,
        "fill_px_raw": float("nan"),
        "fill_px_adj_to_buy_day": float("nan"),
        "fill_factor": float("nan"),
        "n_blocked_days": n_blocked,
    }


def check_strict_limit_buyback_fill(
    sell_px: float,
    theta: float,
    min_low_after_sell_ex_lu: float,
) -> tuple[bool, float]:
    """Strict fill-through check for secondary limit buyback at `theta` below `sell_px`.

    Per Opus m4 & Synthesis v0.2 §4: fill ONLY if price trades strictly through the limit
    (`min_low < limit_px - 1 tick`, never on touch!).
    """
    if not (np.isfinite(sell_px) and sell_px > 0.0 and np.isfinite(min_low_after_sell_ex_lu)):
        return False, float("nan")
    limit_px = math.floor(sell_px * (1.0 - theta) * 100.0 + 0.5) / 100.0
    if min_low_after_sell_ex_lu < limit_px - TICK_SIZE + 1e-9:
        return True, limit_px
    return False, float("nan")
