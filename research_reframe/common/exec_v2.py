"""Canonical shared EXEC_v2 execution rules & Module B ledger (`research_reframe/common/exec_v2.py`).

Adopted by Architect Gate Decision 2026-12-07 (L7 IND1 Part A / AUDIT.md §0.4) as the single
shared implementation imported by IND1 B–D, REARVIEW (I051), and Kaggle EXITLABEL (`common/exits.py`).

EXEC_v2 specification:
1. Statutory A-share `at_limit_exec_v2`:
   - `302*` codes classified as ChiNext (20% from `2020-08-24`, 10% prior);
   - Board & ST-specific rates (Main board: 5% ONLY when `is_st=True`, else 10%; STAR 20%;
     ChiNext 20% from `2020-08-24`; BSE 30% from `2021-11-15`), NOT the legacy `[0.05, 0.10]` union;
   - Uncapped IPO days treated as no limit (`STAR`/`ChiNext` >= `2020-08-24`/`Main` >= `2023-04-10`:
     days `0..4`; `BSE`/pre-reg `Main`/pre-`2020-08-24` `ChiNext`: day `0`).
2. Pre-launch NEEQ `.XBSE` rows (`date < 2021-11-15`) dropped in `l7/diag/data_loader.py`
   (reflected in `common.data.load_truncated_panel` cache schema `v2_no_prebse`).
3. Stale halted/delisted positions: `stale_days=60` trading days with a `-50%` haircut
   (`stale_haircut=0.50` -> 50% of last mark recovered to cash, 50% written off).
4. Block EVERY open sell at the limit-down price (`block_opening_limit_sell=True`), not only
   one-price bars (conservative sell-side queue assumption).
5. Keep blocking EVERY limit-up open buy (`block_opening_limit_buy=True`).

Mandatory reporting lenses (alongside EXEC_v2 baseline):
- `EXEC_V2_VWAP5`: fills executed at `09:31–09:35` VWAP (fallback `open` if missing).
- `EXEC_V2_NEARLIMIT50`: 50% fill probability when open is within 1% of statutory limit.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY, WindowPolicy, assert_policy_date
from research_reframe.common.ledger import COMPONENTS, LoserExitPolicy
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.dataset import disk_check
from research_reframe.decision_v2 import at_limit as legacy_at_limit
from research_reframe.decision_v3 import _lot_round_buy, compute_buy_value, compute_fees

CHINEXT_20PCT_DATE: dt.date = dt.date(2020, 8, 24)
BSE_LAUNCH_DATE: dt.date = dt.date(2021, 11, 15)
MAIN_REG_IPO_DATE: dt.date = dt.date(2023, 4, 10)
ST_10PCT_DATE: dt.date = dt.date(2026, 7, 6)  # SSE/SZSE revised trading rules (2026-04-24, data notice N002)

CHINEXT_20PCT_TS: pd.Timestamp = pd.Timestamp("2020-08-24")
BSE_LAUNCH_TS: pd.Timestamp = pd.Timestamp("2021-11-15")
MAIN_REG_IPO_TS: pd.Timestamp = pd.Timestamp("2023-04-10")
ST_10PCT_TS: pd.Timestamp = pd.Timestamp("2026-07-06")

DEFAULT_STALE_DAYS: int = 60
DEFAULT_STALE_HAIRCUT: float = 0.50

__all__ = [
    "CHINEXT_20PCT_DATE",
    "BSE_LAUNCH_DATE",
    "MAIN_REG_IPO_DATE",
    "ST_10PCT_DATE",
    "CHINEXT_20PCT_TS",
    "BSE_LAUNCH_TS",
    "MAIN_REG_IPO_TS",
    "ST_10PCT_TS",
    "DEFAULT_STALE_DAYS",
    "DEFAULT_STALE_HAIRCUT",
    "is_bse_sym",
    "classify_board_sym",
    "is_uncapped_ipo_day",
    "statutory_limit_rate",
    "statutory_limit_price",
    "at_limit_exec_v2",
    "is_near_limit_exec_v2",
    "compute_stale_exit_cashflow",
    "is_buy_blocked_exec_v2",
    "is_sell_blocked_exec_v2",
    "near_limit_crn_u",
    "ExecV2Config",
    "EXEC_V2_DEFAULT",
    "EXEC_V2_USER_FEE",
    "EXEC_V2_VWAP5",
    "EXEC_V2_NEARLIMIT50",
    "EXEC_V2_USER_CANONICAL",
    "EXEC_V2_USER_VWAP5",
    "EXEC_V2_USER_NEARLIMIT50",
    "make_v1_lens_configs",
    "EXEC_V1_LEGACY",
    "compute_user_fees",
    "compute_user_buy_value",
    "lot_round_buy_exec_v2",
    "build_pit_st_array",
    "build_exec_v2_aux_arrays",
    "run_exec_v2_ledger",
]

USER_COMM_RATE: float = 0.000085     # 0.85‱ per side, no minimum (免五)
USER_TRANSFER_RATE: float = 0.00001  # 0.1‱ (0.001%) per side
STAMP_CUT_TS: pd.Timestamp = pd.Timestamp("2023-08-28")


def compute_user_fees(
    value: float,
    sigma: float,
    amount: float,
    sell: bool,
    date: Any,
    price: float | None = None,
    spread_mode: str = "tick",
) -> dict[str, float]:
    """User's primary account fee schedule:
    - Commission: 0.85‱ (0.000085) per side, no minimum
    - Transfer fee: 0.1‱ (0.00001) per side (folded into `commission` to preserve COMPONENTS keys)
    - Stamp duty: 0.1% on sell before 2023-08-28; 0.05% on sell from 2023-08-28 onward; 0 on buy
    - Spread & impact: exact decision_v3 tick half-spread max(5bp, 0.5*0.01/price) & sqrt impact.
    """
    value = float(abs(value))
    if value <= 0.0:
        return dict.fromkeys(COMPONENTS, 0.0)
    comm_plus_transfer = value * (USER_COMM_RATE + USER_TRANSFER_RATE)
    stamp_rate = 0.0005 if pd.Timestamp(date) >= STAMP_CUT_TS else 0.001
    spread_rate = 0.0005 if (spread_mode == "flat" or price is None or float(price) <= 0.0) else max(0.0005, 0.5 * 0.01 / float(price))
    imp_rate = min(0.10, max(0.0, float(sigma)) * math.sqrt(value / max(float(amount), 1.0)))
    return {
        "commission": comm_plus_transfer,
        "minimum_premium": 0.0,
        "stamp": value * stamp_rate if sell else 0.0,
        "spread": value * spread_rate,
        "impact": value * imp_rate,
    }


def compute_user_buy_value(
    budget: float,
    sigma: float,
    amount: float,
    costfree: bool = False,
    price: float | None = None,
    spread_mode: str = "tick",
) -> float:
    """Solve `x + sum(compute_user_fees(x, buy)) = budget` via Newton iteration (no 5-RMB min)."""
    budget = float(budget)
    if budget <= 0.0:
        return 0.0
    if costfree:
        return budget
    c = USER_COMM_RATE + USER_TRANSFER_RATE
    s = 0.0005 if (spread_mode == "flat" or price is None or float(price) <= 0.0) else max(0.0005, 0.5 * 0.01 / float(price))
    sig = max(0.0, float(sigma))
    amt = max(float(amount), 1.0)
    x = budget / (1.0 + c + s)
    for _ in range(10):
        imp = min(0.10, sig * math.sqrt(max(x, 0.0) / amt))
        deriv = 1.0 + c + s + imp * (1.5 if imp < 0.10 else 1.0)
        resid = x * (1.0 + c + s + imp) - budget
        x = max(0.0, x - resid / deriv)
    return max(0.0, min(x, budget))


def lot_round_buy_exec_v2(
    avail_budget: float,
    target_budget: float,
    fill_px: float,
    symbol_str: str,
    sigma: float,
    amount: float,
    costfree: bool,
    spread_mode: str,
    buy_val_fn: Callable[..., float],
    fee_fn: Callable[..., dict[str, float]],
    date: Any,
    cash: float,
    *,
    star_one_share_increment: bool = False,
    max_one_lot_target_mult: float | None = None,
) -> tuple[int, float, str | None]:
    """Board-aware A-share buy lot rounding with optional STAR 200+1 increments and oversize-lot skip rule.

    - Main / ChiNext / BSE: 100-share lots (`floor`).
    - STAR (`688*`/`689*`): min 200 shares; when `star_one_share_increment=True`, 1-share increments above 200
      (else 100-share multiples matching legacy `_lot_round_buy`).
    - When `max_one_lot_target_mult` is set (e.g. `1.5`):
      * If `one_lot_val > max_one_lot_target_mult * target_budget`, skip (`reason='lot_oversize'`).
      * If `net_val(avail) < one_lot_val <= max_one_lot_target_mult * target_budget` and `cash` covers
        `one_lot_val + fee`, buy exactly 1 minimum lot (`200` for STAR, `100` otherwise).
    """
    if fill_px <= 0.0 or not np.isfinite(fill_px) or avail_budget <= 0.0:
        return 0, 0.0, "small_lot"
    is_star = symbol_str.startswith(("688", "689"))
    min_lot = 200 if is_star else 100
    one_lot_val = float(min_lot * fill_px)

    if max_one_lot_target_mult is not None and target_budget > 0.0:
        if one_lot_val > float(max_one_lot_target_mult) * float(target_budget) + 1e-9:
            return 0, 0.0, "lot_oversize"

    net_val = float(buy_val_fn(avail_budget, sigma, amount, costfree, fill_px, spread_mode))
    if net_val >= one_lot_val - 1e-9:
        if is_star and star_one_share_increment:
            raw_qty = int(math.floor(net_val / fill_px + 1e-12))
            if raw_qty < 200:
                raw_qty = 200 if net_val >= one_lot_val - 1e-9 else 0
        else:
            raw_qty = int(math.floor(net_val / fill_px / 100.0 + 1e-12)) * 100
            if is_star and raw_qty < 200:
                raw_qty = 0
        if raw_qty > 0:
            return raw_qty, float(raw_qty * fill_px), None

    # Allow 1 minimum lot when within (1.0x, max_one_lot_target_mult] of target_budget and affordable in cash
    if max_one_lot_target_mult is not None and target_budget > 0.0:
        if one_lot_val <= float(max_one_lot_target_mult) * float(target_budget) + 1e-9:
            fee_1 = 0.0 if costfree else float(sum(fee_fn(one_lot_val, sigma, amount, False, date, fill_px, spread_mode).values()))
            if one_lot_val + fee_1 <= float(cash) + 1e-7:
                return int(min_lot), one_lot_val, None
    return 0, 0.0, "small_lot"


def is_bse_sym(symbol: str) -> bool:
    """True for Beijing Stock Exchange symbols (`.XBSE`, `.BJ`, or 43/82/83/87/920 prefixes)."""
    return symbol.endswith((".XBSE", ".BJ")) or symbol.startswith(("920", "43", "83", "87", "82"))


def classify_board_sym(symbol: str) -> str:
    """Classify canonical A-share symbol into `bse`, `star`, `chinext` (incl. `302*`), or `main`."""
    if is_bse_sym(symbol):
        return "bse"
    if symbol.startswith(("688", "689")):
        return "star"
    if symbol.startswith(("300", "301", "302")):
        return "chinext"
    return "main"


def is_uncapped_ipo_day(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    ipo_age_days: float,
    ipo_pre_2020: bool,
) -> bool:
    """True when statutory A-share daily price limits do NOT apply on `date`."""
    if ipo_pre_2020 or not np.isfinite(ipo_age_days):
        return False
    age = int(ipo_age_days)
    if age < 0:
        return False
    ts = pd.Timestamp(date)
    board = classify_board_sym(symbol)
    if board == "bse":
        return age == 0
    if board == "star":
        return age < 5
    if board == "chinext":
        return age < 5 if ts >= CHINEXT_20PCT_TS else age == 0
    # Main board: registration system started 2023-04-10 (first 5 trading days uncapped);
    # prior to 2023-04-10, day 0 had +44%/-36% IPO rule (not standard 10%).
    if ts >= MAIN_REG_IPO_TS:
        return age < 5
    return age == 0


def statutory_limit_rate(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    *,
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
) -> float | None:
    """Return statutory daily price-limit ratio (e.g. `0.05`, `0.10`, `0.20`, `0.30`), or `None` if uncapped."""
    ts = pd.Timestamp(date)
    if is_uncapped_ipo_day(symbol, ts, ipo_age_days, ipo_pre_2020):
        return None
    board = classify_board_sym(symbol)
    if board == "bse":
        if ts < BSE_LAUNCH_TS:
            return None  # Pre-launch NEEQ select tier
        return 0.30
    if board == "star":
        return 0.20
    if board == "chinext":
        return 0.20 if ts >= CHINEXT_20PCT_TS else 0.10
    if is_st:
        return 0.10 if ts >= ST_10PCT_TS else 0.05
    return 0.10


def statutory_limit_price(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    reference: float,
    up: bool = True,
    *,
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
) -> float | None:
    """Return statutory 0.01-RMB rounded limit-up or limit-down price, or `None` if uncapped/invalid."""
    if not np.isfinite(reference) or reference <= 0.0:
        return None
    r = statutory_limit_rate(
        symbol,
        date,
        is_st=is_st,
        ipo_age_days=ipo_age_days,
        ipo_pre_2020=ipo_pre_2020,
    )
    if r is None:
        return None
    sign = 1 if up else -1
    return math.floor(reference * (1.0 + sign * r) * 100.0 + 0.500000001) / 100.0


def at_limit_exec_v2(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    price: float,
    reference: float,
    up: bool = True,
    *,
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
) -> bool:
    """Canonical EXEC_v2 statutory A-share price-limit check."""
    if not np.isfinite(price):
        return False
    lim_px = statutory_limit_price(
        symbol,
        date,
        reference,
        up=up,
        is_st=is_st,
        ipo_age_days=ipo_age_days,
        ipo_pre_2020=ipo_pre_2020,
    )
    if lim_px is None:
        return False
    return abs(price - lim_px) < 0.0051


def is_near_limit_exec_v2(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    price: float,
    reference: float,
    up: bool = True,
    *,
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
    band: float = 0.01,
) -> bool:
    """True when `price` is within `band` (default 1%) of the statutory limit price."""
    if not np.isfinite(price):
        return False
    lim_px = statutory_limit_price(
        symbol,
        date,
        reference,
        up=up,
        is_st=is_st,
        ipo_age_days=ipo_age_days,
        ipo_pre_2020=ipo_pre_2020,
    )
    if lim_px is None:
        return False
    return (price >= lim_px * (1.0 - band)) if up else (price <= lim_px * (1.0 + band))


def compute_stale_exit_cashflow(
    position_value_last: float,
    haircut: float = DEFAULT_STALE_HAIRCUT,
) -> tuple[float, float]:
    """Return `(cash_recovered, writeoff_loss)` for a forced stale-position exit.

    Default EXEC_v2 uses `haircut=0.50` (50% recovered to cash, 50% loss written off).
    Invariant: `cash_recovered + writeoff_loss == position_value_last`.
    """
    if not (0.0 <= haircut <= 1.0):
        raise ValueError(f"haircut must lie in [0.0, 1.0], got {haircut}")
    v = float(max(0.0, position_value_last))
    loss = float(haircut) * v
    recovered = (1.0 - float(haircut)) * v
    return recovered, loss


def is_buy_blocked_exec_v2(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    open_px: float,
    high_px: float,
    low_px: float,
    reference_close: float,
    amount: float,
    *,
    suspect_action: bool = False,
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
    block_opening_limit_buy: bool = True,
) -> tuple[bool, str | None]:
    """Single-bar EXEC_v2 buy-block helper (reusable by `common/exits.py` and external engines)."""
    if not np.isfinite(open_px) or not np.isfinite(amount) or amount <= 0.0:
        return True, "untradable"
    if suspect_action:
        return True, "buy_suspect_action"
    oneprice = high_px == low_px
    upper = at_limit_exec_v2(
        symbol,
        date,
        open_px,
        reference_close,
        up=True,
        is_st=is_st,
        ipo_age_days=ipo_age_days,
        ipo_pre_2020=ipo_pre_2020,
    )
    if (oneprice or block_opening_limit_buy) and upper:
        return True, ("buy_one_price_upper" if oneprice else "buy_opening_upper")
    return False, None


def is_sell_blocked_exec_v2(
    symbol: str,
    date: pd.Timestamp | dt.date | str,
    open_px: float,
    high_px: float,
    low_px: float,
    reference_close: float,
    amount: float,
    *,
    suspect_action: bool = False,
    is_st: bool = False,
    ipo_age_days: float = 999.0,
    ipo_pre_2020: bool = True,
    block_opening_limit_sell: bool = True,
) -> tuple[bool, str | None]:
    """Single-bar EXEC_v2 sell-block helper (reusable by `common/exits.py` and external engines).

    Under EXEC_v2 (`block_opening_limit_sell=True`), EVERY open at the statutory limit-down
    price is blocked on the sell side (not only one-price bars).
    """
    if not np.isfinite(open_px) or not np.isfinite(amount) or amount <= 0.0:
        return True, "sell_halted_untradable"
    if suspect_action:
        return True, "sell_suspect_action"
    oneprice = high_px == low_px
    lower = at_limit_exec_v2(
        symbol,
        date,
        open_px,
        reference_close,
        up=False,
        is_st=is_st,
        ipo_age_days=ipo_age_days,
        ipo_pre_2020=ipo_pre_2020,
    )
    if (oneprice or block_opening_limit_sell) and lower:
        return True, ("sell_one_price_lower" if oneprice else "sell_opening_lower_blocked")
    return False, None


def near_limit_crn_u(date_str: str, symbol: str, side: str, seed: int) -> float:
    """Deterministic Common Random Number u in [0, 1) keyed on (date, symbol, side, seed).

    Platform- and process-independent (blake2b-64), identical across every book, overlay,
    and placebo regardless of order sequence or symbol universe subset.
    """
    payload = f"{int(seed)}|{date_str}|{symbol}|{side}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little") / 18446744073709551616.0


@dataclass(frozen=True)
class ExecV2Config:
    """Execution configuration for `run_exec_v2_ledger`.

    Defaults to canonical **EXEC_v2** (Architect Gate Decision 2026-12-07).
    """

    tercile_caps: tuple[int, int, int] | None = None
    stale_days: int | None = DEFAULT_STALE_DAYS
    stale_haircut: float = DEFAULT_STALE_HAIRCUT
    at_limit_mode: str = "exec_v2"           # "exec_v2" (or alias "fixed_rules") | "legacy_v2"
    buy_blocks: bool = True
    sell_blocks: bool = True
    block_opening_limit_buy: bool = True
    block_opening_limit_sell: bool = True    # EXEC_v2: block EVERY limit-down open sell
    near_limit_fill_prob: float = 1.0        # 0.50 for mandatory NearLimit50 lens
    near_limit_seed: int = 20261207
    exclude_st: bool = False
    exclude_sub2: bool = False
    exclude_bottom_amt_decile: bool = False
    entry_only_exclusions: bool = False      # True: keep `ranks` intact (no rv is None force-sell)
    overlay_cooldown_days: int = 0           # Cooldown trading days after an overlay exit (5 for HISTX P1)
    fee_mode: str = "canonical"              # "canonical" (decision_v3 2bp+5RMB min) | "user" (0.85bp no-min + transfer)
    use_vwap5_fill: bool = False             # True for mandatory VWAP5 (09:31-09:35) lens
    star_one_share_increment: bool = False   # True: STAR 688/689 min 200 shares + 1-share increments above 200
    max_one_lot_target_mult: float | None = None  # e.g. 1.5: skip if 1 min lot > 1.5x target ticket; allow 1 lot <= 1.5x
    record_trades: bool = False
    record_positions: bool = False           # True: record closed-position log (for P1 trade-level test)
    record_attribution: bool = False
    st_source: str = "pit_st_history"        # F05: "pit_st_history" (official PIT st_history) | "legacy_st_proxy"
    buy_limit_above_prev_close: float | None = None   # Action 6: e.g. 0.02 -> unfilled if open > prev_close*(1+x); slot stays cash
    sell_limit_below_prev_close: float | None = None  # Action 6: e.g. 0.03 -> unfilled if open < prev_close*(1-x); retries next day
    phase_offset: int = 0                             # Action 7: rebalance phase offset in [0, h-1] (0 = canonical)


EXEC_V2_DEFAULT: ExecV2Config = ExecV2Config()
EXEC_V2_USER_FEE: ExecV2Config = replace(EXEC_V2_DEFAULT, fee_mode="user")
EXEC_V2_VWAP5: ExecV2Config = replace(EXEC_V2_DEFAULT, use_vwap5_fill=True)
EXEC_V2_NEARLIMIT50: ExecV2Config = replace(EXEC_V2_DEFAULT, near_limit_fill_prob=0.50)

# Uniform V1 reporting lenses (L7_V1_CONVERGE_SYNTHESIS_v0.2 §1 S0c):
# All lenses use fee_mode="user", star_one_share_increment=True, max_one_lot_target_mult=1.5.
EXEC_V2_USER_CANONICAL: ExecV2Config = replace(
    EXEC_V2_DEFAULT,
    fee_mode="user",
    star_one_share_increment=True,
    max_one_lot_target_mult=1.5,
)
EXEC_V2_USER_VWAP5: ExecV2Config = replace(EXEC_V2_USER_CANONICAL, use_vwap5_fill=True)
EXEC_V2_USER_NEARLIMIT50: ExecV2Config = replace(EXEC_V2_USER_CANONICAL, near_limit_fill_prob=0.50)


def make_v1_lens_configs(*, tercile_caps: tuple[int, int, int] | None = None) -> dict[str, ExecV2Config]:
    """Return the three uniform V1 reporting lenses (`canonical`, `vwap5`, `nearlimit50`)."""
    return {
        "canonical": replace(EXEC_V2_USER_CANONICAL, tercile_caps=tercile_caps),
        "vwap5": replace(EXEC_V2_USER_VWAP5, tercile_caps=tercile_caps),
        "nearlimit50": replace(EXEC_V2_USER_NEARLIMIT50, tercile_caps=tercile_caps),
    }
EXEC_V1_LEGACY: ExecV2Config = ExecV2Config(
    stale_days=None,
    stale_haircut=1.0,
    at_limit_mode="legacy_v2",
    buy_blocks=True,
    sell_blocks=True,
    block_opening_limit_buy=True,
    block_opening_limit_sell=False,
    st_source="legacy_st_proxy",
)


def build_pit_st_array(
    dates: pd.DatetimeIndex,
    sid: dict[str, int],
    *,
    max_date: dt.date | None = None,
) -> np.ndarray:
    """Build `(T, S)` uint8 official PIT ST mask from `datahub/reference/st_history.parquet` (F05)."""
    from research_reframe.common import reference as ref

    shape = (len(dates), len(sid))
    out = np.zeros(shape, dtype=np.uint8)
    if len(dates) == 0 or len(sid) == 0:
        return out
    st_path = ref.REFERENCE_DIR / "st_history.parquet"
    if not st_path.exists():
        raise FileNotFoundError(f"Official PIT ST table missing: {st_path} (F05 fail-closed)")
    bound = (max_date + dt.timedelta(days=1)) if max_date is not None else ref.RESEARCH_CUTOFF
    st_hist = ref.load_st_history(max_date=bound)

    # Map both exact symbol and 6-digit bare code -> sid index
    code6_to_si: dict[str, int] = {}
    for sym, idx in sid.items():
        code6_to_si[str(sym).split(".")[0]] = idx

    for r in st_hist.select(["symbol", "start_date", "end_date"]).iter_rows(named=True):
        sym = str(r["symbol"])
        si = sid.get(sym)
        if si is None:
            si = code6_to_si.get(sym.split(".")[0])
        if si is None:
            continue
        t_lo = int(dates.searchsorted(pd.Timestamp(r["start_date"]), side="left"))
        t_hi = int(dates.searchsorted(pd.Timestamp(r["end_date"]), side="right"))
        if t_hi > t_lo:
            out[t_lo:t_hi, si] = 1
    return out


def build_exec_v2_aux_arrays(
    panel_w: pl.DataFrame,
    dates: pd.DatetimeIndex,
    sid: dict[str, int],
    *,
    auc_df: pl.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """Build aligned `(T, S)` auxiliary arrays (`st_proxy`, `ipo_age_days`, `ipo_pre_2020`,
    `amt_decile`, and optional `vwap_5m`) required by `run_exec_v2_ledger`.
    """
    pw = panel_w.sort(["symbol", "date"])
    if "amount" in pw.columns and "size_proxy" in pw.columns:
        pw = (
            pw.with_columns(
                pl.col("amount").cast(pl.Float64).rolling_mean(20, min_samples=1).over("symbol").alias("_amt20"),
                pl.col("size_proxy").cast(pl.Float64).alias("_sp"),
            )
            .with_columns(
                pl.when(pl.col("_sp").is_finite() & (pl.col("_sp") > 0.0))
                .then(pl.col("_sp"))
                .otherwise(pl.col("_amt20"))
                .alias("_amt_use")
            )
            .with_columns(
                pl.when(pl.col("_amt_use").is_finite() & (pl.col("amount") > 0.0))
                .then(
                    (
                        (pl.col("_amt_use").rank(method="average").over("date") - 1.0)
                        / pl.col("_amt_use").count().over("date").clip(lower_bound=1)
                        * 10.0
                    )
                    .floor()
                    .clip(0, 9)
                    .cast(pl.Int8)
                )
                .otherwise(pl.lit(-1, dtype=pl.Int8))
                .alias("amt_decile")
            )
        )

    did = {d.date(): idx for idx, d in enumerate(dates)}
    di = np.array([did[d] for d in pw["date"].to_list()], dtype=np.int32)
    si = np.array([sid[s] for s in pw["symbol"].to_list()], dtype=np.int32)
    shape = (len(dates), len(sid))

    st_arr = np.zeros(shape, dtype=np.uint8)
    if "st_proxy" in pw.columns:
        st_arr[di, si] = pw["st_proxy"].fill_null(False).to_numpy().astype(np.uint8)

    ipo_age_arr = np.full(shape, 999.0, dtype=np.float32)
    if "ipo_age_days" in pw.columns:
        ipo_age_arr[di, si] = pw["ipo_age_days"].fill_null(999).to_numpy().astype(np.float32)

    ipo_pre_arr = np.ones(len(sid), dtype=np.uint8)
    if "ipo_pre_2020" in pw.columns:
        pre_df = pw.group_by("symbol").agg(pl.col("ipo_pre_2020").first().alias("pre"))
        for sym, pre in zip(pre_df["symbol"].to_list(), pre_df["pre"].to_list()):
            if sym in sid:
                ipo_pre_arr[sid[sym]] = 1 if bool(pre) else 0

    amt_dec_arr = np.full(shape, -1, dtype=np.int8)
    if "amt_decile" in pw.columns:
        amt_dec_arr[di, si] = pw["amt_decile"].to_numpy().astype(np.int8)

    vwap5_arr = np.full(shape, np.nan, dtype=np.float64)
    if auc_df is not None and "m5_vwap" in auc_df.columns:
        auc_in = auc_df.filter(pl.col("symbol").is_in(list(sid.keys())) & pl.col("m5_vwap").is_finite())
        for d_val, s_val, v_val in zip(
            auc_in["date"].to_list(),
            auc_in["symbol"].to_list(),
            auc_in["m5_vwap"].cast(pl.Float64).to_numpy(),
        ):
            if d_val in did and s_val in sid:
                vwap5_arr[did[d_val], sid[s_val]] = v_val

    return {
        "st_proxy": st_arr,
        "is_st_pit": build_pit_st_array(dates, sid, max_date=dates.max().date() if len(dates) else None),
        "ipo_age_days": ipo_age_arr,
        "ipo_pre_2020": ipo_pre_arr,
        "amt_decile": amt_dec_arr,
        "vwap_5m": vwap5_arr,
    }


def run_exec_v2_ledger(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    signals: dict[pd.Timestamp, list[int]],
    sg_map: dict[pd.Timestamp, dict[int, int]],
    policy: LoserExitPolicy = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6),
    *,
    cfg: ExecV2Config = EXEC_V2_DEFAULT,
    aux: dict[str, np.ndarray] | None = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
    window_policy: WindowPolicy = RESEARCH_POLICY,
    overlay_init_fn: Callable[[int, int, dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]], None] | None = None,
    overlay_exit_fn: Callable[[int, int, dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]], bool | str | None] | None = None,
    overlay_intraday_fn: Callable[[int, int, dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]], tuple[str, float] | None] | None = None,
    overlay_day_end_fn: Callable[[int, dict[int, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]], list[tuple[int, str]]] | None = None,
    overlay_start_date: pd.Timestamp | dt.date | None = None,
    buy_exclude_mask: np.ndarray | None = None,
    m_by_date: dict[pd.Timestamp, int] | None = None,
    group_by_date: dict[pd.Timestamp, dict[int, Any]] | None = None,
    group_cap: int | None = None,
    exec_price_fn: Callable[[int, int, str], float | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Module B wide-hold percentile loser-exit ledger under canonical EXEC_v2 (or legacy/lens config).

    Optional risk overlays (COMBO, L8 2026-12-11; both default None = bit-identical to the original ledger):
    - `m_by_date`: {signal date t -> target #names}. Executed on day t+1: per-name ticket stays NAV/M (so the
      count IS the exposure), buys stop once holdings reach the target, and held names beyond the target are
      sold at the open worst-rank-first (normal EXEC_v2 sell blocks; a blocked trim retries next day).
    - `group_by_date` + `group_cap`: {signal date t -> {symbol idx -> group}}; a new buy is skipped when the
      candidate's group already holds `group_cap` names (no forced sells). Not combinable with `tercile_caps`.
    - `exec_price_fn(i, symbol_idx, side)` (E073 mode E, L8 2026-12-12; default None = bit-identical): for a regular
      (non-overlay) buy / sell on day i, returns the RAW execution price chosen intraday by the caller, NaN if the order
      cannot fill at its intraday time (buy skipped / sell kept pending and retried next day), or None to keep the
      default open / VWAP5 execution. When a price is returned the opening limit / near-limit checks are skipped (the
      caller already judged limits at its execution bar); fees use that price; marking stays at the open.

    - Under `EXEC_V1_LEGACY`, reproduces `run_tercile_constrained_b_ledger` / E045 / E046 bit-for-bit (`<1e-12`).
    - Under `EXEC_V2_DEFAULT`, enforces all 5 EXEC_v2 rules with exact daily NAV/cash identity.
    - Flag-gated overlay hooks (`overlay_init_fn`, `overlay_exit_fn`, `overlay_intraday_fn`) bypass
      `pos["due"]` while executing through normal EXEC_v2 sell blocks and exact NAV/cash identity.
    """
    assert_policy_date(max_allowed_date, "exec_v2.max_allowed_date", window_policy)
    dates, sid, a = prepared
    max_ts = pd.Timestamp(max_allowed_date)
    assert dates.max() <= max_ts
    assert max(signals) <= max_ts
    assert_policy_date(dates.max().date(), "exec_v2.dates", window_policy)
    assert_policy_date(max(signals).date(), "exec_v2.signals", window_policy)
    symbols = np.array(list(sid))
    boards = np.array([classify_board_sym(str(s)) for s in symbols])
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    overlay_start_ts = pd.Timestamp(overlay_start_date) if overlay_start_date is not None else None
    m_map: dict[pd.Timestamp, int] | None = (
        {pd.Timestamp(k).normalize(): int(v) for k, v in m_by_date.items()} if m_by_date is not None else None
    )
    g_map: dict[pd.Timestamp, dict[int, Any]] | None = (
        {pd.Timestamp(k).normalize(): v for k, v in group_by_date.items()} if group_by_date is not None else None
    )
    if group_cap is not None:
        assert g_map is not None, "group_cap requires group_by_date"
        assert cfg.tercile_caps is None, "group_cap is not combinable with tercile_caps"

    aux = aux or {}
    if cfg.st_source == "pit_st_history" and "is_st_pit" in aux:
        st_arr = aux.get("is_st_pit")
    elif cfg.st_source == "legacy_st_proxy":
        st_arr = aux.get("st_proxy")
    else:
        st_arr = aux.get("is_st_pit", aux.get("st_proxy"))
    ipo_age_arr = aux.get("ipo_age_days")
    ipo_pre_arr = aux.get("ipo_pre_2020")
    amt_dec_arr = aux.get("amt_decile")
    vwap5_arr = aux.get("vwap_5m")

    use_crn_near_limit = cfg.near_limit_fill_prob < 1.0
    crn_seed = int(cfg.near_limit_seed)

    first = int(dates.get_indexer([min(signals)])[0])
    sleeve: dict[str, Any] = {"cash": float(policy.capital), "pos": {}}
    n_syms = len(sid)
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)
    seen = np.full(n_syms, -100000, dtype=int)
    cooldown_until: dict[int, int] = {}

    rows: list[dict[str, Any]] = []
    trades_log: list[dict[str, Any]] = []
    positions_log: list[dict[str, Any]] = []
    stale_events: list[dict[str, Any]] = []
    blocked_by_year: dict[int, dict[str, int]] = {}
    attr_rows: list[dict[str, Any]] = []

    next_id = 0
    prev_nav = float(policy.capital)
    max_identity = 0.0
    stats: dict[str, Any] = dict(
        blocked_buy=0,
        blocked_sell=0,
        unaffordable_fee_orders=0,
        small_lot_buy_orders=0,
        lot_oversize_skips=0,
        buffer_retentions=0,
        min_fee_orders=0,
        total_orders=0,
        trades=0,
        stale_positions=0,
        stale_loss=0.0,
        stale_recovered=0.0,
        non_oneprice_limit_down_sells_filled=0,
        limit_down_close_intraday_liq_sells=0,
        near_limit_buy_skips=0,
        near_limit_sell_skips=0,
        overlay_triggers=0,
        overlay_exits=0,
        exec_fn_buys=0,
        exec_fn_sells=0,
        exec_fn_blocked_buys=0,
        exec_fn_blocked_sells=0,
        exposure_trims=0,
        group_cap_skips=0,
        cooldown_skips=0,
        entry_excluded_skips=0,
        auction_limit_buy_submitted=0,
        auction_limit_buy_filled=0,
        auction_limit_buy_misses=0,
        auction_limit_sell_submitted=0,
        auction_limit_sell_filled=0,
        auction_limit_sell_misses=0,
    )
    auction_buy_events: list[tuple[int, int, bool, bool]] = []  # (day_i, sym_i, filled, missed_by_limit)

    def _inc_blk(yr: int, key: str) -> None:
        d = blocked_by_year.setdefault(
            yr,
            {
                "buy_one_price_upper": 0,
                "buy_opening_upper": 0,
                "buy_suspect_action": 0,
                "buy_near_limit_skip": 0,
                "sell_one_price_lower": 0,
                "sell_opening_lower_blocked": 0,
                "sell_opening_lower_filled": 0,
                "sell_limit_down_close_intraday_liq": 0,
                "sell_suspect_action": 0,
                "sell_halted_untradable": 0,
                "sell_near_limit_skip": 0,
            },
        )
        d[key] = d.get(key, 0) + 1

    def _check_at_limit(i_idx: int, symbol: int, price: float, ref_px: float, up: bool, dt_ts: pd.Timestamp) -> bool:
        if cfg.at_limit_mode == "legacy_v2":
            return legacy_at_limit(str(symbols[symbol]), dt_ts, price, ref_px, up, policy.limit_mode)
        st_flag = bool(st_arr[i_idx, symbol]) if st_arr is not None else False
        age = float(ipo_age_arr[i_idx, symbol]) if ipo_age_arr is not None else 999.0
        pre = bool(ipo_pre_arr[symbol]) if ipo_pre_arr is not None else True
        return at_limit_exec_v2(
            str(symbols[symbol]),
            dt_ts,
            price,
            ref_px,
            up,
            is_st=st_flag,
            ipo_age_days=age,
            ipo_pre_2020=pre,
        )

    for i in range(first, len(dates)):
        date = dates[i]
        date_str = date_strs[i]
        yr = int(date.year)
        prior = dates[i - 1] if i > first else None
        ranking_raw = signals.get(prior, [])

        has_cfg_excl = cfg.exclude_st or cfg.exclude_sub2 or cfg.exclude_bottom_amt_decile
        if ranking_raw and has_cfg_excl and (not cfg.entry_only_exclusions) and i > 0:
            ranking: list[int] = []
            for s in ranking_raw:
                if cfg.exclude_st and st_arr is not None and bool(st_arr[i - 1, s]):
                    continue
                if cfg.exclude_sub2:
                    c_prev = float(a["close"][i - 1, s])
                    if np.isfinite(c_prev) and c_prev < 2.0:
                        continue
                if cfg.exclude_bottom_amt_decile and amt_dec_arr is not None and int(amt_dec_arr[i - 1, s]) == 0:
                    continue
                ranking.append(s)
        else:
            ranking = ranking_raw

        def is_entry_excluded(symbol: int) -> bool:
            if i <= 0:
                return False
            if buy_exclude_mask is not None and bool(buy_exclude_mask[i - 1, symbol]):
                return True
            if cfg.entry_only_exclusions and has_cfg_excl:
                if cfg.exclude_st and st_arr is not None and bool(st_arr[i - 1, symbol]):
                    return True
                if cfg.exclude_sub2:
                    c_prev = float(a["close"][i - 1, symbol])
                    if np.isfinite(c_prev) and c_prev < 2.0:
                        return True
                if cfg.exclude_bottom_amt_decile and amt_dec_arr is not None and int(amt_dec_arr[i - 1, symbol]) == 0:
                    return True
            return False

        ranks = {s: j + 1 for j, s in enumerate(ranking)}
        prior_sg = sg_map.get(prior.normalize(), {}) if prior is not None else {}

        daycost = dict.fromkeys(COMPONENTS, 0.0)
        turnover = 0.0
        writeoff = 0.0
        buys = 0
        sells = 0

        sym_open_trade_fee: dict[int, float] = {}
        sym_open_writeoff: dict[int, float] = {}
        sym_fill_slip_pnl: dict[int, float] = {}

        def exec_raw_px(symbol: int) -> float:
            op = float(a["open"][i, symbol])
            if cfg.use_vwap5_fill and vwap5_arr is not None:
                v5 = float(vwap5_arr[i, symbol])
                if np.isfinite(v5) and v5 > 0.0:
                    return v5
            return op

        def px(symbol: int, col: str) -> float:
            raw = float(a[col][i, symbol])
            factor = float(a["factor"][i, symbol])
            return raw * factor if np.isfinite(raw) and np.isfinite(factor) else float(last[symbol])

        def get_cost_inputs(symbol: int, pos: dict[str, Any] | None) -> tuple[float, float]:
            sigma = float(a["vol20"][i - 1, symbol]) if i else (pos["sigma"] if pos is not None else 0.02)
            amount = float(a["size_proxy"][i - 1, symbol]) if i else (pos["amount"] if pos is not None else 1e7)
            if not np.isfinite(sigma):
                sigma = (float(last_sigma[symbol]) if policy.last_known_cost_fallback else pos["sigma"]) if pos is not None else 0.02
            if not np.isfinite(amount):
                amount = (float(last_amount[symbol]) if policy.last_known_cost_fallback else pos["amount"]) if pos is not None else 1e7
            return sigma, amount

        def is_buy_blocked(symbol: int) -> bool:
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return True
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            ref_px = float(a[ref_col][i, symbol])
            upper = _check_at_limit(i, symbol, op, ref_px, True, date)
            suspect = a["suspect_action"][i, symbol] == 1
            if cfg.buy_blocks and (((oneprice or cfg.block_opening_limit_buy) and upper) or suspect):
                stats["blocked_buy"] += 1
                if oneprice and upper:
                    _inc_blk(yr, "buy_one_price_upper")
                elif upper:
                    _inc_blk(yr, "buy_opening_upper")
                else:
                    _inc_blk(yr, "buy_suspect_action")
                return True
            if use_crn_near_limit:
                st_flag = bool(st_arr[i, symbol]) if st_arr is not None else False
                age = float(ipo_age_arr[i, symbol]) if ipo_age_arr is not None else 999.0
                pre = bool(ipo_pre_arr[symbol]) if ipo_pre_arr is not None else True
                if is_near_limit_exec_v2(
                    str(symbols[symbol]),
                    date,
                    op,
                    ref_px,
                    True,
                    is_st=st_flag,
                    ipo_age_days=age,
                    ipo_pre_2020=pre,
                ):
                    if near_limit_crn_u(date_str, str(symbols[symbol]), "buy", crn_seed) >= cfg.near_limit_fill_prob:
                        stats["near_limit_buy_skips"] += 1
                        _inc_blk(yr, "buy_near_limit_skip")
                        return True
            return False

        def _record_closed_position(
            symbol: int,
            pos: dict[str, Any],
            exit_value: float,
            exit_fee: float,
            exit_fill_adj: float,
            exit_reason: str,
        ) -> None:
            if not cfg.record_positions:
                return
            in_cash = float(pos["value"]) + float(pos.get("entry_fee", 0.0))
            out_cash = max(0.0, float(exit_value) - float(exit_fee))
            net_log_ret = math.log(max(out_cash, 1e-12) / max(in_cash, 1e-12)) if in_cash > 0.0 else 0.0
            positions_log.append(
                dict(
                    id=int(pos["id"]),
                    symbol=str(symbols[symbol]),
                    sym_idx=int(symbol),
                    entry_i=int(pos["entry_i"]),
                    entry_date=date_strs[int(pos["entry_i"])],
                    entry_fill_adj=float(pos["entry_fill_adj"]),
                    entry_value=float(pos["value"]),
                    entry_fee=float(pos.get("entry_fee", 0.0)),
                    exit_i=int(i),
                    exit_date=date_str,
                    exit_fill_adj=float(exit_fill_adj),
                    exit_value=float(exit_value),
                    exit_fee=float(exit_fee),
                    exit_reason=str(exit_reason),
                    touched_by_overlay=bool(pos.get("overlay_pending_exit", False) or exit_reason.startswith("overlay:")),
                    overlay_trigger_i=pos.get("overlay_trigger_i", None),
                    net_log_ret=float(net_log_ret),
                    S_adj=pos.get("overlay_state", {}).get("S_adj", None),
                )
            )

        def force_stale_exit(symbol: int) -> bool:
            nonlocal writeoff
            pos = sleeve["pos"][symbol]
            val_last = float(pos["qty"]) * float(last[symbol])
            recovered, loss = compute_stale_exit_cashflow(val_last, cfg.stale_haircut)
            sleeve["cash"] = float(sleeve["cash"] + recovered)
            writeoff += loss
            stats["stale_loss"] += loss
            stats["stale_recovered"] += recovered
            stats["stale_positions"] += 1
            sym_open_writeoff[symbol] = sym_open_writeoff.get(symbol, 0.0) + loss
            stale_events.append(
                dict(
                    date=date_str,
                    symbol=str(symbols[symbol]),
                    board=str(boards[symbol]),
                    days_stale=int(i - int(seen[symbol])),
                    last_seen_date=date_strs[int(seen[symbol])] if seen[symbol] >= 0 else None,
                    pos_value_last=val_last,
                    haircut=float(cfg.stale_haircut),
                    loss=loss,
                    recovered=recovered,
                )
            )
            _record_closed_position(symbol, pos, recovered, 0.0, float(last[symbol]) * (1.0 - float(cfg.stale_haircut)), "stale")
            del sleeve["pos"][symbol]
            return True

        def execute_sell(
            symbol: int,
            *,
            fill_override_raw: float | None = None,
            intraday_reason: str | None = None,
        ) -> bool:
            nonlocal turnover, sells
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            tradable = np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0
            is_overlay = bool(pos.get("overlay_pending_exit", False)) or (intraday_reason is not None)
            if not tradable:
                pos["pending_exit"] = True
                _inc_blk(yr, "sell_halted_untradable")
                if cfg.stale_days is not None and i - int(seen[symbol]) >= cfg.stale_days:
                    force_stale_exit(symbol)
                return False

            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            ref_px = float(a[ref_col][i, symbol])
            lower_open = _check_at_limit(i, symbol, op, ref_px, False, date)
            lower_close = _check_at_limit(i, symbol, float(a["close"][i, symbol]), ref_px, False, date)
            suspect = a["suspect_action"][i, symbol] == 1

            fn_px = exec_price_fn(i, symbol, "sell") if (exec_price_fn is not None and intraday_reason is None and fill_override_raw is None) else None
            if fn_px is not None:
                if not (np.isfinite(fn_px) and fn_px > 0.0):
                    pos["pending_exit"] = True
                    stats["exec_fn_blocked_sells"] += 1
                    return False
                fill_override_raw = float(fn_px)
                stats["exec_fn_sells"] += 1
            if fn_px is not None:
                # E073 mode E: the caller judged limits at its intraday execution bar; keep the data-quality block only
                if cfg.sell_blocks and suspect:
                    pos["pending_exit"] = True
                    stats["blocked_sell"] += 1
                    _inc_blk(yr, "sell_suspect_action")
                    return False
            elif intraday_reason is None:
                if cfg.sell_limit_below_prev_close is not None:
                    stats["auction_limit_sell_submitted"] += 1
                    if np.isfinite(ref_px) and ref_px > 0.0 and op < ref_px * (1.0 - float(cfg.sell_limit_below_prev_close)):
                        pos["pending_exit"] = True
                        stats["auction_limit_sell_misses"] += 1
                        return False
                if cfg.sell_blocks and (((oneprice or cfg.block_opening_limit_sell) and lower_open) or suspect):
                    pos["pending_exit"] = True
                    stats["blocked_sell"] += 1
                    if oneprice and lower_open:
                        _inc_blk(yr, "sell_one_price_lower")
                    elif lower_open:
                        _inc_blk(yr, "sell_opening_lower_blocked")
                    else:
                        _inc_blk(yr, "sell_suspect_action")
                    return False

                if use_crn_near_limit:
                    st_flag = bool(st_arr[i, symbol]) if st_arr is not None else False
                    age = float(ipo_age_arr[i, symbol]) if ipo_age_arr is not None else 999.0
                    pre = bool(ipo_pre_arr[symbol]) if ipo_pre_arr is not None else True
                    if is_near_limit_exec_v2(
                        str(symbols[symbol]),
                        date,
                        op,
                        ref_px,
                        False,
                        is_st=st_flag,
                        ipo_age_days=age,
                        ipo_pre_2020=pre,
                    ):
                        if near_limit_crn_u(date_str, str(symbols[symbol]), "sell", crn_seed) >= cfg.near_limit_fill_prob:
                            pos["pending_exit"] = True
                            stats["near_limit_sell_skips"] += 1
                            _inc_blk(yr, "sell_near_limit_skip")
                            return False
            else:
                # Intraday stop/14:55 fill: block if suspect action or limit-down locked at fill/close
                check_px = float(fill_override_raw) if (fill_override_raw is not None and np.isfinite(fill_override_raw)) else op
                lower_fill = _check_at_limit(i, symbol, check_px, ref_px, False, date)
                if cfg.sell_blocks and (suspect or (lower_fill and lower_close) or (oneprice and lower_open)):
                    pos["overlay_pending_exit"] = True
                    pos["overlay_exit_reason"] = intraday_reason
                    pos["pending_exit"] = True
                    stats["blocked_sell"] += 1
                    _inc_blk(yr, "sell_opening_lower_blocked")
                    return False
                if use_crn_near_limit and lower_close:
                    if near_limit_crn_u(date_str, str(symbols[symbol]), "sell", crn_seed) >= cfg.near_limit_fill_prob:
                        pos["overlay_pending_exit"] = True
                        pos["overlay_exit_reason"] = intraday_reason
                        pos["pending_exit"] = True
                        stats["near_limit_sell_skips"] += 1
                        _inc_blk(yr, "sell_near_limit_skip")
                        return False

            if lower_open and not oneprice:
                stats["non_oneprice_limit_down_sells_filled"] += 1
                _inc_blk(yr, "sell_opening_lower_filled")
            if lower_close and not oneprice:
                stats["limit_down_close_intraday_liq_sells"] += 1
                _inc_blk(yr, "sell_limit_down_close_intraday_liq")

            fill_px = float(fill_override_raw) if (fill_override_raw is not None and np.isfinite(fill_override_raw) and fill_override_raw > 0.0) else exec_raw_px(symbol)
            value = float(pos["qty"]) * fill_px * factor
            mark_open_val = float(pos["qty"]) * op * factor
            sigma, amount = get_cost_inputs(symbol, pos)
            _fee_fn = compute_user_fees if cfg.fee_mode == "user" else compute_fees
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else _fee_fn(value, sigma, amount, True, date, fill_px, policy.spread_mode)
            fee = sum(cost.values())
            if fee > value + sleeve["cash"]:
                stats["unaffordable_fee_orders"] += 1
                return False
            sleeve["cash"] = float(sleeve["cash"] + value - fee)
            turnover += value
            sells += 1
            stats["trades"] += 1
            stats["total_orders"] += 1
            if cost.get("minimum_premium", 0.0) > 1e-12:
                stats["min_fee_orders"] += 1
            for key in COMPONENTS:
                daycost[key] += cost[key]
            sym_open_trade_fee[symbol] = sym_open_trade_fee.get(symbol, 0.0) + fee
            sym_fill_slip_pnl[symbol] = sym_fill_slip_pnl.get(symbol, 0.0) + (value - mark_open_val)

            exit_reason_str = (
                f"overlay:{intraday_reason}"
                if intraday_reason is not None
                else (f"overlay:{pos.get('overlay_exit_reason') or 'rule'}" if pos.get("overlay_pending_exit", False) else "module_b")
            )
            if is_overlay:
                stats["overlay_exits"] += 1
                if cfg.overlay_cooldown_days > 0:
                    cooldown_until[symbol] = i + int(cfg.overlay_cooldown_days)

            if cfg.record_trades:
                trades_log.append(
                    dict(
                        date=date,
                        symbol=str(symbols[symbol]),
                        side="sell",
                        value=value,
                        open_px=op,
                        fill_px=fill_px,
                        fee=fee,
                        board=str(boards[symbol]),
                        st_proxy=bool(st_arr[i - 1, symbol]) if (st_arr is not None and i > 0) else False,
                        sub2=bool(op < 2.0),
                        amt_decile=int(amt_dec_arr[i - 1, symbol]) if (amt_dec_arr is not None and i > 0) else -1,
                        exit_reason=exit_reason_str,
                    )
                )
            _record_closed_position(symbol, pos, value, fee, fill_px * factor, exit_reason_str)
            if intraday_reason is None and cfg.sell_limit_below_prev_close is not None:
                stats["auction_limit_sell_filled"] += 1
            del sleeve["pos"][symbol]
            return True

        def execute_buy(symbol: int, ticket_budget: float, sg_entry: int) -> bool:
            nonlocal next_id, turnover, buys
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return False
            fn_px = exec_price_fn(i, symbol, "buy") if exec_price_fn is not None else None
            if fn_px is not None:
                if not (np.isfinite(fn_px) and fn_px > 0.0) or (cfg.buy_blocks and a["suspect_action"][i, symbol] == 1):
                    stats["exec_fn_blocked_buys"] += 1
                    return False
                fill_px = float(fn_px)
                stats["exec_fn_buys"] += 1
            else:
                if is_buy_blocked(symbol):
                    return False
                fill_px = exec_raw_px(symbol)
            sigma, amount = get_cost_inputs(symbol, None)
            avail = min(float(ticket_budget), float(sleeve["cash"]))
            _buy_val_fn = compute_user_buy_value if cfg.fee_mode == "user" else compute_buy_value
            _fee_fn = compute_user_fees if cfg.fee_mode == "user" else compute_fees
            if policy.lots and (cfg.star_one_share_increment or cfg.max_one_lot_target_mult is not None):
                raw_qty, value, skip_reason = lot_round_buy_exec_v2(
                    avail,
                    float(ticket_budget),
                    fill_px,
                    str(symbols[symbol]),
                    sigma,
                    amount,
                    policy.costfree,
                    policy.spread_mode,
                    _buy_val_fn,
                    _fee_fn,
                    date,
                    float(sleeve["cash"]),
                    star_one_share_increment=cfg.star_one_share_increment,
                    max_one_lot_target_mult=cfg.max_one_lot_target_mult,
                )
                if raw_qty == 0:
                    if skip_reason == "lot_oversize":
                        stats["lot_oversize_skips"] += 1
                    else:
                        stats["small_lot_buy_orders"] += 1
                    return False
            else:
                value = _buy_val_fn(avail, sigma, amount, policy.costfree, fill_px, policy.spread_mode)
                if policy.lots:
                    raw_qty, value = _lot_round_buy(value, fill_px, str(symbols[symbol]))
                    if raw_qty == 0:
                        stats["small_lot_buy_orders"] += 1
                        return False
            if value <= 0.0:
                return False
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else _fee_fn(value, sigma, amount, False, date, fill_px, policy.spread_mode)
            fee = sum(cost.values())
            if value + fee > sleeve["cash"] + 1e-7:
                stats["unaffordable_fee_orders"] += 1
                return False
            sleeve["cash"] = max(0.0, float(sleeve["cash"] - value - fee))
            next_id += 1
            turnover += value
            buys += 1
            stats["trades"] += 1
            stats["total_orders"] += 1
            if cost.get("minimum_premium", 0.0) > 1e-12:
                stats["min_fee_orders"] += 1
            qty = float(value / (fill_px * factor))
            mark_open_val = qty * op * factor
            pos_new = dict(
                id=next_id,
                qty=qty,
                due=i + policy.h,
                value=value,
                sigma=sigma,
                amount=amount,
                entry_sg=sg_entry,
                entry_i=i,
                entry_fill_raw=fill_px,
                entry_factor=factor,
                entry_fill_adj=fill_px * factor,
                entry_open_adj=op * factor,
                entry_fee=fee,
                overlay_active=bool(overlay_start_ts is None or date >= overlay_start_ts),
                overlay_pending_exit=False,
                overlay_exit_reason=None,
                overlay_trigger_i=None,
                overlay_state={},
            )
            sleeve["pos"][symbol] = pos_new
            seen[symbol] = i
            if overlay_init_fn is not None and pos_new["overlay_active"]:
                overlay_init_fn(i, symbol, pos_new, a, aux)
            for key in COMPONENTS:
                daycost[key] += cost[key]
            sym_open_trade_fee[symbol] = sym_open_trade_fee.get(symbol, 0.0) + fee
            sym_fill_slip_pnl[symbol] = sym_fill_slip_pnl.get(symbol, 0.0) + (mark_open_val - value)

            if cfg.record_trades:
                trades_log.append(
                    dict(
                        date=date,
                        symbol=str(symbols[symbol]),
                        side="buy",
                        value=value,
                        open_px=op,
                        fill_px=fill_px,
                        fee=fee,
                        board=str(boards[symbol]),
                        st_proxy=bool(st_arr[i - 1, symbol]) if (st_arr is not None and i > 0) else False,
                        sub2=bool(op < 2.0),
                        amt_decile=int(amt_dec_arr[i - 1, symbol]) if (amt_dec_arr is not None and i > 0) else -1,
                    )
                )
            return True

        def cash_release_key(item: tuple[int, dict[str, Any]]) -> float:
            symbol, pos = item
            op = float(a["open"][i, symbol])
            if not np.isfinite(op):
                return -float("inf")
            fill_px = exec_raw_px(symbol)
            value = float(pos["qty"]) * fill_px * float(a["factor"][i, symbol])
            sigma, amount = get_cost_inputs(symbol, pos)
            _fee_fn = compute_user_fees if cfg.fee_mode == "user" else compute_fees
            fee = sum(_fee_fn(value, sigma, amount, True, date, fill_px, policy.spread_mode).values()) if not policy.costfree else 0.0
            return value - fee

        pre_open_pos: dict[int, tuple[float, float]] = {}
        if cfg.record_attribution:
            for sym, pos in sleeve["pos"].items():
                pre_open_pos[sym] = (float(pos["qty"]) * float(last[sym]), float(pos["qty"]) * px(sym, "open"))

        open_before = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        review = i > first and (i - first - 1 - int(cfg.phase_offset)) % policy.h == 0 and bool(ranking)

        # 0. Force-exit any non-pending held position exceeding stale_days
        if cfg.stale_days is not None:
            for sym in list(sleeve["pos"].keys()):
                p_cur = sleeve["pos"][sym]
                if not (p_cur.get("pending_exit", False) or p_cur.get("overlay_pending_exit", False)):
                    op = float(a["open"][i, sym])
                    factor = float(a["factor"][i, sym])
                    tradable = np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, sym]) > 0.0
                    if not tradable and (i - int(seen[sym]) >= cfg.stale_days):
                        force_stale_exit(sym)

        # 1. Exits
        pending_items = [
            item for item in sleeve["pos"].items()
            if item[1].get("pending_exit", False) or item[1].get("overlay_pending_exit", False)
        ]
        if policy.sort_sell_cashflows and not policy.costfree:
            pending_items.sort(key=cash_release_key, reverse=True)
        for sym, pos in pending_items:
            if (not pos.get("overlay_pending_exit", False)) and i < pos["due"]:
                continue
            execute_sell(sym)

        # 1b. Optional exposure trim (m_by_date): sell worst-ranked live holdings beyond today's target count
        m_target: int | None = None
        if m_map is not None:
            m_target = int(m_map.get(prior.normalize(), policy.m)) if prior is not None else int(policy.m)
            live_items = [
                (sym, pos) for sym, pos in sleeve["pos"].items()
                if not (pos.get("pending_exit", False) or pos.get("overlay_pending_exit", False)) and i > int(pos["entry_i"])
            ]
            n_pending = len(sleeve["pos"]) - len(live_items)
            excess = len(live_items) + n_pending - m_target
            if excess > 0 and live_items:
                live_items.sort(key=lambda it: (ranks.get(it[0], 10**9), it[0]), reverse=True)
                for sym, pos in live_items[:excess]:
                    pos["pending_exit"] = True
                    pos["due"] = min(int(pos["due"]), i)
                    stats["exposure_trims"] += 1
                    execute_sell(sym)

        g_today: dict[int, Any] | None = None
        g_extra: dict[Any, int] = {}  # candidates already queued (auction-limit branch) but not yet held
        if group_cap is not None and g_map is not None:
            g_today = g_map.get(prior.normalize(), {}) if prior is not None else {}

        def group_blocked(symbol: int) -> bool:
            if g_today is None:
                return False
            g_c = g_today.get(symbol)
            if g_c is None:
                return False
            n_held = sum(1 for s_h in sleeve["pos"] if g_today.get(s_h) == g_c) + g_extra.get(g_c, 0)
            if n_held >= int(group_cap):  # type: ignore[arg-type]
                stats["group_cap_skips"] += 1
                return True
            return False

        def group_add(symbol: int) -> None:
            if g_today is not None:
                g_c = g_today.get(symbol)
                if g_c is not None:
                    g_extra[g_c] = g_extra.get(g_c, 0) + 1

        if review:
            n_scored = len(ranking)
            rank_cut = (1.0 - policy.exit_q) * n_scored
            eligible_items = [
                (sym, pos) for sym, pos in sleeve["pos"].items()
                if (not pos.get("pending_exit", False)) and (not pos.get("overlay_pending_exit", False)) and i >= pos["due"]
            ]
            selected_exits: list[tuple[int, dict[str, Any]]] = []
            for sym, pos in eligible_items:
                rv = ranks.get(sym, None)
                if rv is None or rv > rank_cut:
                    selected_exits.append((sym, pos))
                else:
                    pos["due"] = i + policy.h
                    stats["buffer_retentions"] += 1
            if policy.sort_sell_cashflows and not policy.costfree:
                selected_exits.sort(key=cash_release_key, reverse=True)
            for sym, pos in selected_exits:
                pos["pending_exit"] = True
                execute_sell(sym)

        # 2. Buys / Backfill
        if review and ranking:
            effective_m = min(policy.m, len(ranking))
            slot_cap = effective_m if m_target is None else min(effective_m, m_target)
            slots = max(0, slot_cap - len(sleeve["pos"]))
            if slots > 0 and sleeve["cash"] > 1e-6:
                equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                nav_open = sleeve["cash"] + equity_open
                target_per_name = nav_open / max(effective_m, 1)

                if cfg.tercile_caps is None:
                    if cfg.buy_limit_above_prev_close is not None:
                        # Action 6: user submits pre-auction limit buy orders for the top `slots` tradable targets
                        # (skipping names that are untradable/limit-up-locked even under Limit-Up);
                        # if open > prev_close * (1 + x), order is unfilled and that slot stays in cash until next rebalance.
                        cands: list[int] = []
                        for sym in ranking:
                            if len(cands) >= slots:
                                break
                            if sym in sleeve["pos"]:
                                continue
                            if cfg.overlay_cooldown_days > 0 and i < cooldown_until.get(sym, -1):
                                stats["cooldown_skips"] += 1
                                continue
                            if is_entry_excluded(sym):
                                stats["entry_excluded_skips"] += 1
                                continue
                            op_c = float(a["open"][i, sym])
                            fac_c = float(a["factor"][i, sym])
                            if not np.isfinite(op_c) or not np.isfinite(fac_c) or float(a["amount"][i, sym]) <= 0.0:
                                continue
                            if is_buy_blocked(sym):
                                continue
                            if group_blocked(sym):
                                continue
                            cands.append(sym)
                            group_add(sym)
                        for sym in cands:
                            if sleeve["cash"] <= 1.0:
                                break
                            stats["auction_limit_buy_submitted"] += 1
                            op_s = float(a["open"][i, sym])
                            ref_s = float(a["reference_close"][i, sym]) if "reference_close" in a else (float(a["close"][i - 1, sym]) if i > 0 else float("nan"))
                            if (
                                np.isfinite(op_s)
                                and np.isfinite(ref_s)
                                and ref_s > 0.0
                                and op_s > ref_s * (1.0 + float(cfg.buy_limit_above_prev_close))
                            ):
                                stats["auction_limit_buy_misses"] += 1
                                auction_buy_events.append((i, sym, False, True))
                                continue
                            sg_s = int(prior_sg.get(sym, -1))
                            ok_b = execute_buy(sym, target_per_name, sg_s)
                            if ok_b:
                                stats["auction_limit_buy_filled"] += 1
                                auction_buy_events.append((i, sym, True, False))
                            else:
                                auction_buy_events.append((i, sym, False, False))
                    else:
                        for sym in ranking:
                            if len(sleeve["pos"]) >= slot_cap or sleeve["cash"] <= 1.0:
                                break
                            if sym in sleeve["pos"]:
                                continue
                            if cfg.overlay_cooldown_days > 0 and i < cooldown_until.get(sym, -1):
                                stats["cooldown_skips"] += 1
                                continue
                            if is_entry_excluded(sym):
                                stats["entry_excluded_skips"] += 1
                                continue
                            if group_blocked(sym):
                                continue
                            sg_s = int(prior_sg.get(sym, -1))
                            execute_buy(sym, target_per_name, sg_s)
                else:
                    held_counts = [0, 0, 0]
                    for sym, pos in sleeve["pos"].items():
                        g_cur = prior_sg.get(sym, pos.get("entry_sg", -1))
                        if g_cur in (0, 1, 2):
                            held_counts[int(g_cur)] += 1
                    for sym in ranking:
                        if len(sleeve["pos"]) >= slot_cap or sleeve["cash"] <= 1.0:
                            break
                        if sym in sleeve["pos"]:
                            continue
                        if cfg.overlay_cooldown_days > 0 and i < cooldown_until.get(sym, -1):
                            stats["cooldown_skips"] += 1
                            continue
                        if is_entry_excluded(sym):
                            stats["entry_excluded_skips"] += 1
                            continue
                        g_cand = prior_sg.get(sym, None)
                        if g_cand not in (0, 1, 2):
                            continue
                        g_idx = int(g_cand)
                        if held_counts[g_idx] >= cfg.tercile_caps[g_idx]:
                            continue
                        ok_buy = execute_buy(sym, target_per_name, g_idx)
                        if ok_buy:
                            held_counts[g_idx] += 1

        # 2b. Optional intraday overlay exits (strictly T+1 compliant: i >= entry_i + 1, no intraday refill)
        if overlay_intraday_fn is not None:
            for sym in list(sleeve["pos"].keys()):
                pos = sleeve["pos"][sym]
                if (
                    pos.get("overlay_active", False)
                    and i >= int(pos["entry_i"]) + 1
                    and not pos.get("overlay_pending_exit", False)
                    and not pos.get("pending_exit", False)
                ):
                    res_intra = overlay_intraday_fn(i, sym, pos, a, aux)
                    if res_intra is not None:
                        reason_in, fill_raw_in = res_intra
                        pos["overlay_trigger_i"] = i
                        stats["overlay_triggers"] += 1
                        execute_sell(sym, fill_override_raw=fill_raw_in, intraday_reason=reason_in)

        open_after = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        fee = sum(daycost.values())
        slip_total = sum(sym_fill_slip_pnl.values())
        identity = open_after - open_before + fee + writeoff - slip_total
        max_identity = max(max_identity, abs(identity))
        assert abs(identity) < max(1e-5, abs(open_before) * 1e-9), (date, identity)

        valid_sigma = np.isfinite(a["vol20"][i])
        valid_amount = np.isfinite(a["size_proxy"][i])
        last_sigma[valid_sigma] = a["vol20"][i, valid_sigma]
        last_amount[valid_amount] = a["size_proxy"][i, valid_amount]

        mark = a["close"][i].astype(np.float64) * a["factor"][i].astype(np.float64)
        good = np.isfinite(mark)
        last[good] = mark[good]
        # Suspension fix (§0.2): do NOT advance seen[sym] on zero-volume suspended rows
        tradable_close = good & np.isfinite(a["amount"][i]) & (a["amount"][i] > 0.0)
        seen[tradable_close] = i

        # 3. End-of-day close-confirmed overlay hooks (schedules exit for open(i+1), T+1 compliant)
        if overlay_exit_fn is not None:
            for sym, pos in sleeve["pos"].items():
                if (
                    pos.get("overlay_active", False)
                    and not pos.get("overlay_pending_exit", False)
                    and not pos.get("pending_exit", False)
                ):
                    trig = overlay_exit_fn(i, sym, pos, a, aux)
                    if trig:
                        pos["overlay_pending_exit"] = True
                        pos["overlay_exit_reason"] = trig if isinstance(trig, str) else "overlay_rule"
                        pos["overlay_trigger_i"] = i
                        stats["overlay_triggers"] += 1
        if overlay_day_end_fn is not None:
            picks_end = overlay_day_end_fn(i, sleeve["pos"], a, aux)
            for sym, reason_e in picks_end:
                pos = sleeve["pos"].get(sym)
                if (
                    pos is not None
                    and pos.get("overlay_active", False)
                    and not pos.get("overlay_pending_exit", False)
                    and not pos.get("pending_exit", False)
                ):
                    pos["overlay_pending_exit"] = True
                    pos["overlay_exit_reason"] = str(reason_e)
                    pos["overlay_trigger_i"] = i
                    stats["overlay_triggers"] += 1

        cash = float(sleeve["cash"])
        equity_close = 0.0
        for sym, pos in sleeve["pos"].items():
            equity_close += float(pos["qty"]) * float(last[sym])

        nav = cash + equity_close
        assert cash >= -1e-8 and nav >= -1e-8
        day_ret = nav / prev_nav - 1.0 if prev_nav > 0 else 0.0

        if cfg.record_attribution and prev_nav > 0:
            active_syms = set(pre_open_pos.keys()) | set(sleeve["pos"].keys()) | set(sym_open_trade_fee.keys()) | set(sym_open_writeoff.keys())
            b_pnl = {"main": 0.0, "chinext": 0.0, "star": 0.0, "bse": 0.0}
            b_wt = {"main": 0.0, "chinext": 0.0, "star": 0.0, "bse": 0.0}
            st_pnl = st_wt = sub2_pnl = sub2_wt = d1_pnl = d1_wt = 0.0
            for sym in active_syms:
                v_prev, v_open_pre = pre_open_pos.get(sym, (0.0, 0.0))
                overnight_s = v_open_pre - v_prev
                if sym in sleeve["pos"]:
                    pos_s = sleeve["pos"][sym]
                    v_open_post = float(pos_s["qty"]) * px(sym, "open")
                    v_close_post = float(pos_s["qty"]) * float(last[sym])
                    intraday_s = v_close_post - v_open_post
                    wt_s = v_close_post / nav if nav > 0 else 0.0
                else:
                    intraday_s = 0.0
                    wt_s = 0.0
                net_pnl_s = (
                    overnight_s
                    + intraday_s
                    - sym_open_trade_fee.get(sym, 0.0)
                    - sym_open_writeoff.get(sym, 0.0)
                    + sym_fill_slip_pnl.get(sym, 0.0)
                ) / prev_nav
                bd = str(boards[sym])
                b_pnl[bd] += net_pnl_s
                b_wt[bd] += wt_s
                is_st_s = bool(st_arr[i - 1, sym]) if (st_arr is not None and i > 0) else False
                op_s = float(a["open"][i, sym])
                c_prev_s = float(a["close"][i - 1, sym]) if i > 0 else op_s
                is_sub2_s = (np.isfinite(op_s) and op_s < 2.0) or (not np.isfinite(op_s) and np.isfinite(c_prev_s) and c_prev_s < 2.0)
                is_d1_s = (int(amt_dec_arr[i - 1, sym]) == 0) if (amt_dec_arr is not None and i > 0) else False
                if is_st_s:
                    st_pnl += net_pnl_s
                    st_wt += wt_s
                if is_sub2_s:
                    sub2_pnl += net_pnl_s
                    sub2_wt += wt_s
                if is_d1_s:
                    d1_pnl += net_pnl_s
                    d1_wt += wt_s
            attr_rows.append(
                dict(
                    date=date,
                    ret_total=day_ret,
                    pnl_main=b_pnl["main"],
                    pnl_chinext=b_pnl["chinext"],
                    pnl_star=b_pnl["star"],
                    pnl_bse=b_pnl["bse"],
                    wt_main=b_wt["main"],
                    wt_chinext=b_wt["chinext"],
                    wt_star=b_wt["star"],
                    wt_bse=b_wt["bse"],
                    pnl_st=st_pnl,
                    wt_st=st_wt,
                    pnl_sub2=sub2_pnl,
                    wt_sub2=sub2_wt,
                    pnl_amt_d1=d1_pnl,
                    wt_amt_d1=d1_wt,
                )
            )

        rows.append(
            dict(
                date=date,
                nav=nav,
                return_=day_ret,
                cash=cash,
                cash_frac=cash / nav if nav > 0 else 1.0,
                positions=len(sleeve["pos"]),
                buys=buys,
                sells=sells,
                cost=fee,
                writeoff=writeoff,
                turnover_notional=turnover,
            )
        )
        prev_nav = nav
        if i % 50 == 0:
            disk_check()

    df = pd.DataFrame(rows)
    prev_navs = df["nav"].shift(1, fill_value=float(policy.capital)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * TRADING_DAYS_PER_YEAR_CN)
    tot_fee = float(df["cost"].sum())
    stats["annual_turnover"] = ann_to
    stats["total_fee"] = tot_fee
    stats["max_identity"] = max_identity
    stats["blocked_by_year"] = {str(k): v for k, v in sorted(blocked_by_year.items())}
    stats["stale_events"] = stale_events
    if cfg.buy_limit_above_prev_close is not None:
        stats["auction_buy_events"] = auction_buy_events
    if cfg.record_trades:
        stats["trades_df"] = pd.DataFrame(trades_log)
    if cfg.record_positions:
        stats["positions_df"] = pd.DataFrame(positions_log)
    if cfg.record_attribution:
        stats["attribution_df"] = pd.DataFrame(attr_rows)
    return df, stats
