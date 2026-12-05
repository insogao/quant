"""Exposure-ready, cost-aware total-return-unit ledger (L7 Module E, I016).

Builds directly on (without modifying):
- `research_reframe/decision_v2.py`: `COMPONENTS`, `prepare_market`, `at_limit`,
  `segment_summary`, `fees` / `buy_value` (flat-5bp mode).
- `research_reframe/p0/p0_1_tick_cost.py`: `tick_engine()` canonical P0-1 tick
  half-spread cost model (`half_spread = max(5bp, 0.5 * 0.01 / open)`).

Key capabilities:
1. Exposure control (`e_t in {0, 0.25, 0.5, 0.75, 1}`, default `1.0`):
   - Target per-name value = `e_t * NAV / N`.
   - Exposure is reduced first by NOT reinvesting sale proceeds.
   - Forced trims trigger ONLY when `actual_exposure > e_t + exposure_band`
     (default `exposure_band = 0.20`), exiting worst-ranked whole positions until
     `actual_exposure <= e_t` (avoiding daily all-name micro-rebalancing and
     5 RMB minimum-fee thrashing).
   - Never rebalances all names daily just to hit weights.
2. Execution modes (`PolicyV3.execution_mode`):
   - `'buffer'`: H-day review with rank buffer `buffer_mult * N`
     (`h=5, buffer_mult=2.0` -> V0 exact v2 reproduction;
      `h=5, buffer_mult=3.0` -> V1 widened 3N buffer;
      `h=10, buffer_mult=2.0` -> V4 H10 holding).
   - `'gp'`: Discrete-slot Gârleanu–Pedersen (2013) daily partial adjustment toward
     Top-N target at `gp_trade_rate` (default `0.3/day`): each day closes fraction
     `0.3` of out-of-target holdings (weakest-ranked first, whole-position tickets)
     and replaces them from Top-N, preserving full target exposure `e_t` while
     avoiding 5-RMB min-fee / sub-lot thrashing.
   - `'cost_threshold'`: H-day review swapping weakest outgoing held positions
     against strongest incoming Top-N candidates only when
     `score_in - score_out > c_rt(out, in) / score_to_return_slope`.
3. Strict accounting closure (float64 cash arithmetic):
   - Daily open-cash identity, daily NAV decomposition identity, and terminal
     asset-PnL closure are asserted on every run.
"""
from __future__ import annotations

import datetime as dt
import math
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .dataset import OUT, disk_check
from .decision import performance
from .decision_v2 import (
    COMPONENTS,
    at_limit,
    buy_value as buy_value_flat,
    fees as fees_flat,
    prepare_market,
    segment_summary,
)

VALID_EXPOSURE_LEVELS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
_TICK_MOD_CACHE: Any = None


def load_tick_engine() -> Any:
    """Import and cache `p0/p0_1_tick_cost.py:tick_engine()` without modifying it."""
    global _TICK_MOD_CACHE
    if _TICK_MOD_CACHE is None:
        p0_dir = str(OUT / "p0")
        if p0_dir not in sys.path:
            sys.path.insert(0, p0_dir)
        from p0_1_tick_cost import tick_engine  # type: ignore[import-not-found]

        _TICK_MOD_CACHE = tick_engine()
    return _TICK_MOD_CACHE


def compute_fees(
    value: float,
    sigma: float,
    amount: float,
    sell: bool,
    date: Any,
    price: float | None = None,
    spread_mode: str = "tick",
) -> dict[str, float]:
    """Reuse canonical P0-1 tick-spread fees (or v2 flat-5bp fees)."""
    if spread_mode == "tick":
        eng = load_tick_engine()
        return eng.fees(value, sigma, amount, sell, date, price)
    if spread_mode == "flat":
        return fees_flat(value, sigma, amount, sell, date)
    raise ValueError(f"Unsupported spread_mode={spread_mode!r}; expected 'tick' or 'flat'")


def compute_buy_value(
    budget: float,
    sigma: float,
    amount: float,
    costfree: bool = False,
    price: float | None = None,
    spread_mode: str = "tick",
) -> float:
    """Reuse canonical P0-1 tick-spread buy_value (or v2 flat-5bp buy_value)."""
    if spread_mode == "tick":
        eng = load_tick_engine()
        return eng.buy_value(budget, sigma, amount, costfree, price)
    if spread_mode == "flat":
        return buy_value_flat(budget, sigma, amount, costfree)
    raise ValueError(f"Unsupported spread_mode={spread_mode!r}; expected 'tick' or 'flat'")


@dataclass(frozen=True)
class PolicyV3:
    # Core v2 fields (identical defaults to Policy in decision_v2.py where applicable)
    n: int = 50
    h: int = 5
    structure: str = "single"  # 'single' or 'sleeves'
    buffer: bool = True
    costfree: bool = False
    buy_blocks: bool = True
    sell_blocks: bool = True
    stale_days: int | None = None
    lots: bool = True
    capital: float = 1e6
    adjust_limit_reference: bool = True
    limit_mode: str = "price_band"
    sort_sell_cashflows: bool = True
    last_known_cost_fallback: bool = True
    block_opening_limit: bool = True

    # v3 cost & exposure & execution extensions
    spread_mode: str = "tick"              # 'tick' (P0-1 canonical) or 'flat' (v2 original)
    execution_mode: str = "buffer"         # 'buffer', 'gp', 'cost_threshold'
    buffer_mult: float = 2.0               # 2.0 -> 2N (V0/V4), 3.0 -> 3N (V1)
    gp_trade_rate: float = 0.3             # V2: daily partial adjustment rate toward Top-N target
    score_to_return_slope: float | None = None  # V3: training-period d(hold_resid5)/d(rank_score)
    exposure_band: float = 0.20            # Force-trim only when actual_exposure > e_t + 0.20
    allow_exposure_topup: bool = True      # On review days, top up underweight holdings when ramping up > band


def _validate_exposure_value(val: float) -> float:
    f = float(val)
    if not np.isfinite(f):
        raise ValueError(f"Exposure value must be finite, got {val!r}")
    for allowed in VALID_EXPOSURE_LEVELS:
        if abs(f - allowed) < 1e-9:
            return allowed
    raise ValueError(
        f"Exposure value {val!r} not in allowed discrete set {VALID_EXPOSURE_LEVELS}"
    )


def _normalize_exposure(exposure: Any) -> dict[pd.Timestamp, float] | None:
    """Normalize exposure input to `{pd.Timestamp: e_t}` and validate discrete levels."""
    if exposure is None:
        return None
    out: dict[pd.Timestamp, float] = {}
    if isinstance(exposure, dict):
        for k, v in exposure.items():
            out[pd.Timestamp(k).normalize()] = _validate_exposure_value(v)
    elif isinstance(exposure, pd.Series):
        for k, v in exposure.items():
            out[pd.Timestamp(k).normalize()] = _validate_exposure_value(v)
    elif isinstance(exposure, pd.DataFrame):
        if "date" not in exposure.columns or "exposure" not in exposure.columns:
            raise ValueError("Exposure DataFrame must contain 'date' and 'exposure' columns")
        for k, v in zip(exposure["date"], exposure["exposure"]):
            out[pd.Timestamp(k).normalize()] = _validate_exposure_value(v)
    elif isinstance(exposure, pl.DataFrame):
        if "date" not in exposure.columns or "exposure" not in exposure.columns:
            raise ValueError("Exposure Polars DataFrame must contain 'date' and 'exposure' columns")
        for k, v in zip(exposure["date"].to_list(), exposure["exposure"].to_list()):
            out[pd.Timestamp(k).normalize()] = _validate_exposure_value(v)
    else:
        raise TypeError(f"Unsupported exposure container type: {type(exposure)!r}")
    return out


def _is_star(symbol_str: str) -> bool:
    return symbol_str.startswith(("688", "689"))


def _lot_round_buy(value: float, op: float, symbol_str: str) -> tuple[int, float]:
    """Round buy value down to A-share buy lot (100 shares; STAR 688/689 minimum 200 shares)."""
    if op <= 0.0 or value <= 0.0:
        return 0, 0.0
    raw_qty = math.floor(value / op / 100.0) * 100
    if _is_star(symbol_str) and raw_qty < 200:
        raw_qty = 0
    return int(raw_qty), float(raw_qty * op)


def run_ledger(
    panel: pl.DataFrame | None,
    pred: pl.DataFrame,
    policy: PolicyV3 = PolicyV3(),
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]] | None = None,
    record: bool = True,
    exposure: Any = None,
    max_allowed_date: dt.date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the exposure-ready, cost-aware v3 ledger.

    Parameters
    ----------
    panel : pl.DataFrame or None
        Market panel (ignored if `prepared` is passed).
    pred : pl.DataFrame
        Prediction frame with columns `date`, `symbol`, `prediction`.
    policy : PolicyV3
        Execution, cost, and exposure policy.
    prepared : tuple or None
        Optional output of `decision_v2.prepare_market(panel)`.
    record : bool
        Whether to record trade-level events and assert terminal PnL closure.
    exposure : dict | pd.Series | pd.DataFrame | pl.DataFrame | None
        Optional mapping of execution trading date -> `e_t in {0, 0.25, 0.5, 0.75, 1}`.
        Defaults to `1.0` for all dates when omitted (or for dates absent from the map).
    max_allowed_date : dt.date | None
        Optional strict upper date guard asserted on both market dates and predictions.
    """
    if policy.execution_mode not in ("buffer", "gp", "cost_threshold"):
        raise ValueError(f"Unknown execution_mode={policy.execution_mode!r}")
    if policy.execution_mode == "cost_threshold":
        if policy.score_to_return_slope is None or not np.isfinite(policy.score_to_return_slope) or policy.score_to_return_slope <= 0:
            raise ValueError("cost_threshold mode requires positive finite score_to_return_slope")
    if policy.execution_mode == "gp":
        if not (0.0 < policy.gp_trade_rate <= 1.0):
            raise ValueError(f"gp_trade_rate must be in (0, 1], got {policy.gp_trade_rate}")

    exp_map = _normalize_exposure(exposure)
    dates, sid, a = prepared if prepared is not None else prepare_market(panel)
    if max_allowed_date is not None:
        max_ts = pd.Timestamp(max_allowed_date)
        assert dates.max() <= max_ts, f"Market dates exceed max_allowed_date: {dates.max()} > {max_ts}"
        pred_max = pred["date"].max()
        assert pred_max is None or pd.Timestamp(pred_max) <= max_ts, (
            f"Prediction dates exceed max_allowed_date: {pred_max} > {max_ts}"
        )

    symbols = np.array(list(sid))
    signals: dict[pd.Timestamp, list[int]] = {}
    signal_scores: dict[pd.Timestamp, dict[int, float]] = {}
    for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
        z_sorted = z.sort(["prediction", "symbol"], descending=[True, False])
        ts = pd.Timestamp(z_sorted["date"][0])
        sym_ids = [sid[s] for s in z_sorted["symbol"].to_list()]
        sc_vals = z_sorted["prediction"].to_numpy().astype(np.float64, copy=False)
        signals[ts] = sym_ids
        signal_scores[ts] = dict(zip(sym_ids, sc_vals.tolist()))
    if not signals:
        return pd.DataFrame(), pd.DataFrame(), {}

    first = int(dates.get_indexer([min(signals)])[0])
    ncohort = policy.h if policy.structure == "sleeves" else 1
    sleeves: list[dict[str, Any]] = [{"cash": float(policy.capital / ncohort), "pos": {}} for _ in range(ncohort)]

    n_syms = len(sid)
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)
    seen = np.full(n_syms, -100000, dtype=int)

    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    next_id = 0
    prev_nav = float(policy.capital)
    stats: dict[str, Any] = dict(
        blocked_buy=0,
        blocked_sell=0,
        unaffordable_fee_orders=0,
        small_lot_buy_orders=0,
        buffer_retentions=0,
        cost_threshold_retentions=0,
        forced_trims=0,
        forced_trim_days=0,
        cash_withheld_days=0,
        exposure_topups=0,
        partial_sells=0,
        stale_positions=0,
        stale_loss=0.0,
        trades=0,
        capital_exhausted=False,
    )
    stale_symbols: set[int] = set()
    max_identity = 0.0
    had_reduced_exposure = False

    for i in range(first, len(dates)):
        date = dates[i]
        prior = dates[i - 1] if i > first else None
        ranking = signals.get(prior, [])
        scores = signal_scores.get(prior, {})
        ranks = {s: j + 1 for j, s in enumerate(ranking)}

        e_t = 1.0 if exp_map is None else exp_map.get(date.normalize(), 1.0)
        if e_t < 1.0:
            had_reduced_exposure = True

        daycost = dict.fromkeys(COMPONENTS, 0.0)
        turnover = 0.0
        writeoff = 0.0
        buys = 0
        sells = 0
        day_forced_trims = 0
        day_cash_withheld = False

        def px(symbol: int, col: str) -> float:
            raw = float(a[col][i, symbol])
            factor = float(a["factor"][i, symbol])
            return raw * factor if np.isfinite(raw) and np.isfinite(factor) else float(last[symbol])

        def get_cost_inputs(symbol: int, pos: dict[str, Any] | None) -> tuple[float, float]:
            sigma = float(a["vol20"][i - 1, symbol]) if i else (pos["sigma"] if pos is not None else 0.02)
            amount = float(a["size_proxy"][i - 1, symbol]) if i else (pos["amount"] if pos is not None else 1e7)
            if not np.isfinite(sigma):
                if pos is not None:
                    sigma = float(last_sigma[symbol]) if policy.last_known_cost_fallback else pos["sigma"]
                else:
                    sigma = 0.02
            if not np.isfinite(amount):
                if pos is not None:
                    amount = float(last_amount[symbol]) if policy.last_known_cost_fallback else pos["amount"]
                else:
                    amount = 1e7
            return sigma, amount

        def is_buy_blocked(symbol: int) -> tuple[bool, str | None]:
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return True, None
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            upper = at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), True, policy.limit_mode)
            if policy.buy_blocks and (((oneprice or policy.block_opening_limit) and upper) or a["suspect_action"][i, symbol] == 1):
                reason = "one_price_upper" if oneprice and upper else ("opening_upper" if upper else "suspect_action")
                return True, reason
            return False, None

        def execute_sell(
            sleeve: dict[str, Any],
            k: int,
            symbol: int,
            sell_qty_adj: float | None = None,
            mark_pending_if_blocked: bool = True,
            sell_reason: str = "scheduled",
        ) -> tuple[bool, float]:
            """Attempt to sell full or partial `sell_qty_adj` of `symbol`. Returns `(executed, notional)`."""
            nonlocal turnover, sells, writeoff
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            tradable = np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0
            if not tradable:
                if mark_pending_if_blocked:
                    pos["pending_exit"] = True
                if policy.stale_days is not None and i - int(seen[symbol]) >= policy.stale_days:
                    loss = pos["qty"] * float(last[symbol])
                    writeoff += loss
                    stats["stale_loss"] += loss
                    stats["stale_positions"] += 1
                    stale_symbols.add(int(symbol))
                    if record:
                        events.append(
                            dict(
                                event="writeoff",
                                date=date,
                                symbol=str(symbols[symbol]),
                                cohort=k,
                                trade_id=pos["id"],
                                entry_date=pos["entry_date"],
                                signal_date=pos["signal_date"],
                                entry_idx=pos["entry_idx"],
                                exit_idx=i,
                                planned_exit=pos["planned_exit"],
                                entry_value=pos["value"],
                                exit_value=0.0,
                                gross_return=-1.0,
                                gross_pnl=-pos["value"],
                                cash_flow=0.0,
                                fee=0.0,
                                qty_adjusted=pos["qty"],
                                entry_factor=pos["entry_factor"],
                                exit_factor=np.nan,
                                reason="stale_writeoff",
                                **dict.fromkeys(COMPONENTS, 0.0),
                            )
                        )
                    del sleeve["pos"][symbol]
                return False, 0.0

            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), False, policy.limit_mode))
                or a["suspect_action"][i, symbol] == 1
            ):
                if mark_pending_if_blocked:
                    pos["pending_exit"] = True
                stats["blocked_sell"] += 1
                return False, 0.0

            full_exit = sell_qty_adj is None or sell_qty_adj >= pos["qty"] - 1e-12
            qty_to_sell = float(pos["qty"]) if full_exit else float(sell_qty_adj)
            value = qty_to_sell * op * factor
            sigma, amount = get_cost_inputs(symbol, pos)
            cost = (
                dict.fromkeys(COMPONENTS, 0.0)
                if policy.costfree
                else compute_fees(value, sigma, amount, True, date, op, policy.spread_mode)
            )
            fee = sum(cost.values())
            if fee > value + sleeve["cash"]:
                stats["unaffordable_fee_orders"] += 1
                return False, 0.0

            frac = 1.0 if full_exit else (qty_to_sell / float(pos["qty"]))
            alloc_entry_value = float(pos["value"]) if full_exit else float(pos["value"]) * frac
            sleeve["cash"] = float(sleeve["cash"] + value - fee)
            turnover += value
            sells += 1
            stats["trades"] += 1
            if not full_exit:
                stats["partial_sells"] += 1
            for key in COMPONENTS:
                daycost[key] += cost[key]

            if record:
                events.append(
                    dict(
                        event="sell",
                        date=date,
                        symbol=str(symbols[symbol]),
                        cohort=k,
                        trade_id=pos["id"],
                        entry_date=pos["entry_date"],
                        signal_date=pos["signal_date"],
                        entry_idx=pos["entry_idx"],
                        exit_idx=i,
                        planned_exit=pos["planned_exit"],
                        entry_value=alloc_entry_value,
                        exit_value=value,
                        gross_return=(value / alloc_entry_value - 1.0) if alloc_entry_value > 0 else 0.0,
                        gross_pnl=value - alloc_entry_value,
                        cash_flow=value - fee,
                        fee=fee,
                        sigma=sigma,
                        adv=amount,
                        participation=value / max(amount, 1.0),
                        qty_adjusted=qty_to_sell,
                        entry_factor=pos["entry_factor"],
                        exit_factor=factor,
                        reason=sell_reason,
                        **cost,
                    )
                )

            if full_exit:
                del sleeve["pos"][symbol]
            else:
                pos["qty"] = float(pos["qty"] - qty_to_sell)
                pos["value"] = float(pos["value"] - alloc_entry_value)
            return True, value

        def execute_buy(
            sleeve: dict[str, Any],
            k: int,
            symbol: int,
            ticket_budget: float,
            allow_topup: bool = False,
            buy_reason: str = "entry",
        ) -> tuple[bool, float]:
            """Attempt to buy (or top up) `symbol` up to `ticket_budget`. Returns `(executed, notional)`."""
            nonlocal next_id, turnover, buys
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return False, 0.0
            blocked, reason = is_buy_blocked(symbol)
            if blocked:
                if reason is not None:
                    stats["blocked_buy"] += 1
                    if record:
                        events.append(
                            dict(
                                event="blocked_buy",
                                date=date,
                                symbol=str(symbols[symbol]),
                                cohort=k,
                                trade_id=-1,
                                entry_date=date,
                                signal_date=prior,
                                entry_idx=i,
                                exit_idx=-1,
                                planned_exit=i + policy.h,
                                entry_value=0.0,
                                exit_value=np.nan,
                                gross_return=np.nan,
                                gross_pnl=np.nan,
                                cash_flow=0.0,
                                fee=0.0,
                                qty_adjusted=0.0,
                                entry_factor=factor,
                                exit_factor=np.nan,
                                blocked_reason=reason,
                                reason=buy_reason,
                                **dict.fromkeys(COMPONENTS, 0.0),
                            )
                        )
                return False, 0.0

            sigma, amount = get_cost_inputs(symbol, None)
            avail = min(float(ticket_budget), float(sleeve["cash"]))
            value = compute_buy_value(avail, sigma, amount, policy.costfree, op, policy.spread_mode)
            if policy.lots:
                raw_qty, value = _lot_round_buy(value, op, str(symbols[symbol]))
                if raw_qty == 0:
                    stats["small_lot_buy_orders"] += 1
                    return False, 0.0
            if value <= 0.0:
                return False, 0.0
            cost = (
                dict.fromkeys(COMPONENTS, 0.0)
                if policy.costfree
                else compute_fees(value, sigma, amount, False, date, op, policy.spread_mode)
            )
            fee = sum(cost.values())
            if value + fee > sleeve["cash"] + 1e-7:
                stats["unaffordable_fee_orders"] += 1
                return False, 0.0

            sleeve["cash"] = max(0.0, float(sleeve["cash"] - value - fee))
            next_id += 1
            turnover += value
            buys += 1
            stats["trades"] += 1
            add_qty = float(value / (op * factor))

            if symbol in sleeve["pos"]:
                if not allow_topup:
                    raise RuntimeError(f"Unexpected duplicate buy for held symbol {symbol}")
                pos = sleeve["pos"][symbol]
                pos["qty"] = float(pos["qty"] + add_qty)
                pos["value"] = float(pos["value"] + value)
                pos["due"] = max(pos["due"], i + policy.h)
                trade_id_used = next_id
            else:
                pos = dict(
                    id=next_id,
                    qty=add_qty,
                    due=i + policy.h,
                    planned_exit=i + policy.h,
                    value=value,
                    sigma=sigma,
                    amount=amount,
                    entry_date=date,
                    signal_date=prior,
                    entry_idx=i,
                    entry_factor=factor,
                )
                sleeve["pos"][symbol] = pos
                trade_id_used = next_id

            for key in COMPONENTS:
                daycost[key] += cost[key]
            if record:
                events.append(
                    dict(
                        event="buy",
                        date=date,
                        symbol=str(symbols[symbol]),
                        cohort=k,
                        trade_id=trade_id_used,
                        entry_date=date,
                        signal_date=prior,
                        entry_idx=i,
                        exit_idx=-1,
                        planned_exit=i + policy.h,
                        entry_value=value,
                        exit_value=np.nan,
                        gross_return=np.nan,
                        gross_pnl=np.nan,
                        cash_flow=-value - fee,
                        fee=fee,
                        sigma=sigma,
                        adv=amount,
                        participation=value / max(amount, 1.0),
                        qty_adjusted=add_qty,
                        entry_factor=factor,
                        exit_factor=np.nan,
                        reason=buy_reason,
                        **cost,
                    )
                )
            return True, value

        def cash_release_key(item: tuple[int, dict[str, Any]]) -> float:
            symbol, pos = item
            op = float(a["open"][i, symbol])
            if not np.isfinite(op):
                return -float("inf")
            value = float(pos["qty"]) * op * float(a["factor"][i, symbol])
            sigma, amount = get_cost_inputs(symbol, pos)
            fee = 0.0 if policy.costfree else sum(
                compute_fees(value, sigma, amount, True, date, op, policy.spread_mode).values()
            )
            return value - fee

        def apply_exposure_forced_trim(sleeve: dict[str, Any], k: int) -> None:
            """Force-trim ONLY when actual_exposure > e_t + policy.exposure_band.

            Sells worst-ranked whole positions until remaining exposure <= e_t.
            """
            nonlocal day_forced_trims
            if not sleeve["pos"]:
                return
            equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
            nav_open = sleeve["cash"] + equity_open
            if nav_open <= 0.0:
                return
            actual_exp = equity_open / nav_open
            if actual_exp <= e_t + policy.exposure_band + 1e-12:
                return

            target_equity = e_t * nav_open
            # Already-pending exits are being liquidated; count them toward planned shed
            pending_val = sum(
                p["qty"] * px(sym, "open")
                for sym, p in sleeve["pos"].items()
                if p.get("pending_exit", False)
            )
            remaining_excess = (equity_open - pending_val) - target_equity
            if remaining_excess <= 1e-9:
                return

            # Order non-pending positions worst-ranked first (highest rank number, lowest score, deterministic tie-break)
            candidates = [
                (sym, pos)
                for sym, pos in sleeve["pos"].items()
                if not pos.get("pending_exit", False)
            ]
            candidates.sort(
                key=lambda item: (
                    ranks.get(item[0], 10**9),
                    -scores.get(item[0], -float("inf")),
                    item[1]["qty"] * px(item[0], "open"),
                    item[0],
                ),
                reverse=True,
            )
            for sym, pos in candidates:
                if remaining_excess <= 1e-9:
                    break
                pos_open_val = float(pos["qty"]) * px(sym, "open")
                executed, sold_val = execute_sell(
                    sleeve,
                    k,
                    sym,
                    sell_qty_adj=None,
                    mark_pending_if_blocked=True,
                    sell_reason="exposure_trim",
                )
                if executed:
                    stats["forced_trims"] += 1
                    day_forced_trims += 1
                    remaining_excess -= sold_val
                else:
                    # Marked pending_exit so it retries on subsequent days without over-liquidating good names
                    remaining_excess -= pos_open_val

        open_before = sum(
            s["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in s["pos"].items())
            for s in sleeves
        )

        for k, sleeve in enumerate(sleeves):
            if policy.execution_mode == "gp":
                review = i > first and bool(ranking)
            else:
                review = (
                    (policy.structure == "sleeves" and (i - first) % policy.h == k)
                    or (policy.structure == "single" and i > first and (i - first - 1) % policy.h == 0 and bool(ranking))
                )

            # ------------------------------------------------------------------
            # 1. EXITS (mode-specific)
            # ------------------------------------------------------------------
            if policy.execution_mode == "buffer":
                buf_limit = int(round(policy.buffer_mult * policy.n))
                inventory = [
                    item
                    for item in sleeve["pos"].items()
                    if policy.structure == "sleeves" or review or item[1].get("pending_exit", False)
                ]
                if policy.sort_sell_cashflows and not policy.costfree:
                    inventory.sort(key=cash_release_key, reverse=True)
                for symbol, pos in inventory:
                    if i < pos["due"]:
                        continue
                    if policy.buffer and review and not pos.get("pending_exit", False) and ranks.get(symbol, 10**9) <= buf_limit:
                        pos["due"] = i + policy.h
                        stats["buffer_retentions"] += 1
                        continue
                    pos["pending_exit"] = True
                    execute_sell(sleeve, k, symbol, sell_qty_adj=None, mark_pending_if_blocked=True, sell_reason="scheduled")

            elif policy.execution_mode == "cost_threshold":
                # (a) First retry any pre-existing pending_exit positions
                pending_items = [item for item in sleeve["pos"].items() if item[1].get("pending_exit", False)]
                if policy.sort_sell_cashflows and not policy.costfree:
                    pending_items.sort(key=cash_release_key, reverse=True)
                for symbol, pos in pending_items:
                    if i < pos["due"]:
                        continue
                    execute_sell(sleeve, k, symbol, sell_qty_adj=None, mark_pending_if_blocked=True, sell_reason="pending_retry")

                # (b) On review days, evaluate cost-threshold swaps
                if review and ranking:
                    effective_n = min(policy.n, len(ranking))
                    top_n_list = ranking[:effective_n]
                    top_n_set = set(top_n_list)

                    # Exit held positions that have no valid score today; retain those already in Top N
                    outgoing_pool: list[tuple[int, dict[str, Any]]] = []
                    missing_score_exits: list[tuple[int, dict[str, Any]]] = []
                    for symbol, pos in list(sleeve["pos"].items()):
                        if pos.get("pending_exit", False) or i < pos["due"]:
                            continue
                        if symbol not in scores:
                            missing_score_exits.append((symbol, pos))
                        elif symbol in top_n_set:
                            pos["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                        else:
                            outgoing_pool.append((symbol, pos))

                    if policy.sort_sell_cashflows and not policy.costfree:
                        missing_score_exits.sort(key=cash_release_key, reverse=True)
                    for symbol, pos in missing_score_exits:
                        pos["pending_exit"] = True
                        execute_sell(sleeve, k, symbol, sell_qty_adj=None, mark_pending_if_blocked=True, sell_reason="missing_score")

                    # Compute open NAV and per-name buy size reference for estimating buy cost
                    eq_now = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                    nav_now = sleeve["cash"] + eq_now
                    ref_buy_val = max(1.0, (e_t * nav_now / max(effective_n, 1)) if e_t > 0 else (nav_now / max(effective_n, 1)))

                    # Buyable incoming Top-N candidates not currently held (strongest first)
                    incoming_buyable: list[int] = []
                    for sym in top_n_list:
                        if sym in sleeve["pos"]:
                            continue
                        blocked, _ = is_buy_blocked(sym)
                        if not blocked:
                            incoming_buyable.append(sym)

                    # Reserve top incoming candidates for already-empty slots
                    empty_slots = max(0, effective_n - len(sleeve["pos"]))
                    incoming_for_swap = incoming_buyable[empty_slots:]

                    # Pair weakest outgoing held stocks (ascending score) with strongest remaining incoming candidates
                    outgoing_pool.sort(key=lambda item: (scores[item[0]], item[0]))
                    slope = float(policy.score_to_return_slope)
                    approved_exits: list[tuple[int, dict[str, Any]]] = []

                    for idx_pair, (sym_out, pos_out) in enumerate(outgoing_pool):
                        if idx_pair >= len(incoming_for_swap):
                            pos_out["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                            stats["cost_threshold_retentions"] += 1
                            continue
                        sym_in = incoming_for_swap[idx_pair]

                        # Estimate exact round-trip cost rate c_rt(out, in) via canonical fees()
                        # Note: ALWAYS uses modeled fees (even when costfree=True) so Gross V3 takes
                        # identical cost-aware swap decisions as Net V3.
                        op_out = float(a["open"][i, sym_out])
                        fac_out = float(a["factor"][i, sym_out])
                        if np.isfinite(op_out) and np.isfinite(fac_out) and op_out > 0.0:
                            sell_val_est = float(pos_out["qty"]) * op_out * fac_out
                            price_out = op_out
                        else:
                            sell_val_est = float(pos_out["qty"]) * float(last[sym_out])
                            price_out = None
                        sig_out, adv_out = get_cost_inputs(sym_out, pos_out)
                        sell_fee_est = sum(
                            compute_fees(sell_val_est, sig_out, adv_out, True, date, price_out, policy.spread_mode).values()
                        )
                        c_sell = sell_fee_est / max(sell_val_est, 1.0)

                        op_in = float(a["open"][i, sym_in])
                        sig_in, adv_in = get_cost_inputs(sym_in, None)
                        buy_val_est = max(1.0, min(ref_buy_val, max(sell_val_est - sell_fee_est, 1.0)))
                        buy_fee_est = sum(
                            compute_fees(buy_val_est, sig_in, adv_in, False, date, op_in, policy.spread_mode).values()
                        )
                        c_buy = buy_fee_est / buy_val_est

                        c_rt = c_sell + c_buy
                        threshold_rank = c_rt / slope
                        score_edge = scores[sym_in] - scores[sym_out]
                        if score_edge > threshold_rank:
                            approved_exits.append((sym_out, pos_out))
                        else:
                            pos_out["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                            stats["cost_threshold_retentions"] += 1

                    if policy.sort_sell_cashflows and not policy.costfree:
                        approved_exits.sort(key=cash_release_key, reverse=True)
                    for sym_out, pos_out in approved_exits:
                        pos_out["pending_exit"] = True
                        execute_sell(sleeve, k, sym_out, sell_qty_adj=None, mark_pending_if_blocked=True, sell_reason="cost_swap")

            elif policy.execution_mode == "gp":
                # Discrete-slot Gârleanu–Pedersen (2013) partial adjustment toward Top-N target
                # at daily trade rate `gp_trade_rate` (0.3/day), preserving full target exposure `e_t`
                # and avoiding 5-RMB min-fee / sub-lot thrashing on tiny fractional position slices.
                gp_k_sold = 0
                gp_pre_empty_slots = 0

                # (a) First retry any pre-existing pending_exit positions (e.g. from limit-down or e_t=0)
                pending_items = [item for item in sleeve["pos"].items() if item[1].get("pending_exit", False)]
                if policy.sort_sell_cashflows and not policy.costfree:
                    pending_items.sort(key=cash_release_key, reverse=True)
                for symbol, pos in pending_items:
                    ok_s, _ = execute_sell(sleeve, k, symbol, sell_qty_adj=None, mark_pending_if_blocked=True, sell_reason="pending_retry")
                    if ok_s:
                        gp_k_sold += 1

                # (b) Daily GP partial adjustment: close fraction `gp_trade_rate` of held names outside Top N
                # (weakest-ranked first, whole-position tickets to respect 100/200-share lots & 5 RMB min fee).
                if review and ranking:
                    effective_n = min(policy.n, len(ranking))
                    gp_pre_empty_slots = max(0, effective_n - len(sleeve["pos"]))
                    top_n_set = set(ranking[:effective_n])

                    out_of_target = [
                        (sym, pos)
                        for sym, pos in sleeve["pos"].items()
                        if not pos.get("pending_exit", False) and sym not in top_n_set
                    ]
                    # Sort weakest-ranked first (highest rank number, lowest score, deterministic tie-break)
                    out_of_target.sort(
                        key=lambda item: (
                            ranks.get(item[0], 10**9),
                            -scores.get(item[0], -float("inf")),
                            item[0],
                        ),
                        reverse=True,
                    )
                    n_to_exit = int(round(policy.gp_trade_rate * len(out_of_target)))
                    selected_exits = out_of_target[:n_to_exit]
                    if policy.sort_sell_cashflows and not policy.costfree:
                        selected_exits.sort(key=cash_release_key, reverse=True)
                    for sym, pos in selected_exits:
                        pos["pending_exit"] = True
                        ok_s, _ = execute_sell(sleeve, k, sym, sell_qty_adj=None, mark_pending_if_blocked=True, sell_reason="gp_exit")
                        if ok_s:
                            gp_k_sold += 1

            # ------------------------------------------------------------------
            # 2. EXPOSURE FORCED-TRIM GUARD (only when actual_exposure > e_t + band)
            # ------------------------------------------------------------------
            apply_exposure_forced_trim(sleeve, k)

            # ------------------------------------------------------------------
            # 3. BUYS (withholding sale proceeds whenever equity_open >= e_t * NAV)
            # ------------------------------------------------------------------
            if review and ranking:
                effective_n = min(policy.n, len(ranking))
                candidates = ranking[:effective_n]
                equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                nav_open = sleeve["cash"] + equity_open
                target_equity = e_t * nav_open
                target_per_name = target_equity / max(effective_n, 1)

                if e_t < 1.0 and equity_open >= target_equity - 1e-6 and sleeve["cash"] > 1e-6:
                    day_cash_withheld = True

                if policy.execution_mode == "gp":
                    # Replace exited positions plus GP fraction of any pre-existing empty slots
                    slots_now = max(0, effective_n - len(sleeve["pos"]))
                    gp_add_from_empty = int(round(policy.gp_trade_rate * gp_pre_empty_slots))
                    if gp_pre_empty_slots > 0 and gp_add_from_empty == 0:
                        gp_add_from_empty = 1
                    max_new_buys = min(slots_now, gp_k_sold + gp_add_from_empty)
                    rem_budget = min(max(0.0, float(sleeve["cash"])), max(0.0, target_equity - equity_open))
                    bought_cnt = 0
                    if max_new_buys > 0 and rem_budget > 1e-6:
                        # When fully replacing exits at e_t == 1.0 (no reduced exposure), split cash across
                        # remaining slots only if pre_empty == 0; otherwise size each entry at target_per_name.
                        if not had_reduced_exposure and gp_pre_empty_slots == 0:
                            ticket_base = rem_budget / max(max_new_buys, 1)
                        else:
                            ticket_base = target_per_name
                        for sym in candidates:
                            if bought_cnt >= max_new_buys or rem_budget <= 1e-6:
                                break
                            if sym in sleeve["pos"] or len(sleeve["pos"]) >= policy.n:
                                continue
                            alloc = min(ticket_base, rem_budget, float(sleeve["cash"]))
                            ok_buy, bought_val = execute_buy(
                                sleeve,
                                k,
                                sym,
                                alloc,
                                allow_topup=False,
                                buy_reason="gp_entry",
                            )
                            if ok_buy:
                                bought_cnt += 1
                                rem_budget = max(0.0, rem_budget - bought_val)
                                equity_open += bought_val
                    # If ramping exposure UP and still > exposure_band underweight after empty-slot fills,
                    # top up best-ranked underweight holdings toward target_per_name.
                    if (
                        policy.allow_exposure_topup
                        and rem_budget > 1e-6
                        and nav_open > 0.0
                        and (equity_open / nav_open) < (e_t - policy.exposure_band)
                        and len(sleeve["pos"]) >= effective_n
                    ):
                        underweight = [
                            (sym, pos)
                            for sym, pos in sleeve["pos"].items()
                            if not pos.get("pending_exit", False)
                            and (pos["qty"] * px(sym, "open")) < 0.75 * target_per_name
                        ]
                        underweight.sort(key=lambda item: (ranks.get(item[0], 10**9), item[0]))
                        for sym, pos in underweight:
                            if rem_budget <= 1e-6 or equity_open >= target_equity - 1e-6:
                                break
                            cur_val = float(pos["qty"]) * px(sym, "open")
                            gap = target_per_name - cur_val
                            if gap <= 1e-6:
                                continue
                            alloc = min(gap, rem_budget, float(sleeve["cash"]))
                            ok_buy, bought_val = execute_buy(
                                sleeve, k, sym, alloc, allow_topup=True, buy_reason="exposure_topup"
                            )
                            if ok_buy:
                                stats["exposure_topups"] += 1
                                rem_budget = max(0.0, rem_budget - bought_val)
                                equity_open += bought_val
                else:
                    # 'buffer' or 'cost_threshold'
                    slots = max(0, effective_n - len(sleeve["pos"])) if policy.structure == "single" else effective_n
                    if not had_reduced_exposure:
                        # Exact decision_v2.py formula when e_t === 1.0 throughout (bit-for-bit V0 reproduction)
                        budget = max(0.0, float(sleeve["cash"]))
                        ticket = budget / max(slots, 1)
                        for sym in candidates:
                            if sym in sleeve["pos"] or (policy.structure == "single" and len(sleeve["pos"]) >= policy.n):
                                continue
                            execute_buy(sleeve, k, sym, min(ticket, float(sleeve["cash"])), allow_topup=False, buy_reason="entry")
                    else:
                        rem_budget = min(max(0.0, float(sleeve["cash"])), max(0.0, target_equity - equity_open))
                        for sym in candidates:
                            if rem_budget <= 1e-6:
                                break
                            if sym in sleeve["pos"] or (policy.structure == "single" and len(sleeve["pos"]) >= policy.n):
                                continue
                            alloc = min(target_per_name, rem_budget, float(sleeve["cash"]))
                            ok_buy, bought_val = execute_buy(sleeve, k, sym, alloc, allow_topup=False, buy_reason="entry")
                            if ok_buy:
                                rem_budget = max(0.0, rem_budget - bought_val)
                                equity_open += bought_val

                        # On review days, if ramping exposure UP and still more than `exposure_band` underweight,
                        # top up existing best-ranked underweight holdings toward `target_per_name` (lot/min-fee aware).
                        if (
                            policy.allow_exposure_topup
                            and rem_budget > 1e-6
                            and nav_open > 0.0
                            and (equity_open / nav_open) < (e_t - policy.exposure_band)
                        ):
                            underweight = [
                                (sym, pos)
                                for sym, pos in sleeve["pos"].items()
                                if not pos.get("pending_exit", False)
                                and (pos["qty"] * px(sym, "open")) < 0.75 * target_per_name
                            ]
                            underweight.sort(key=lambda item: (ranks.get(item[0], 10**9), item[0]))
                            for sym, pos in underweight:
                                if rem_budget <= 1e-6 or equity_open >= target_equity - 1e-6:
                                    break
                                cur_val = float(pos["qty"]) * px(sym, "open")
                                gap = target_per_name - cur_val
                                if gap <= 1e-6:
                                    continue
                                alloc = min(gap, rem_budget, float(sleeve["cash"]))
                                ok_buy, bought_val = execute_buy(
                                    sleeve, k, sym, alloc, allow_topup=True, buy_reason="exposure_topup"
                                )
                                if ok_buy:
                                    stats["exposure_topups"] += 1
                                    rem_budget = max(0.0, rem_budget - bought_val)
                                    equity_open += bought_val

        if day_forced_trims > 0:
            stats["forced_trim_days"] += 1
        if day_cash_withheld:
            stats["cash_withheld_days"] += 1

        open_after = sum(
            s["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in s["pos"].items())
            for s in sleeves
        )
        fee = sum(daycost.values())
        identity = open_after - open_before + fee + writeoff
        max_identity = max(max_identity, abs(identity))
        assert abs(identity) < max(1e-6, abs(open_before) * 1e-10), (date, identity)

        valid_sigma = np.isfinite(a["vol20"][i])
        valid_amount = np.isfinite(a["size_proxy"][i])
        last_sigma[valid_sigma] = a["vol20"][i, valid_sigma]
        last_amount[valid_amount] = a["size_proxy"][i, valid_amount]

        rawclose = a["close"][i].astype(np.float64)
        factors = a["factor"][i].astype(np.float64)
        mark = rawclose * factors
        good = np.isfinite(mark)
        last[good] = mark[good]
        seen[good] = i

        cash = sum(float(s["cash"]) for s in sleeves)
        equity_close = sum(p["qty"] * float(last[sym]) for s in sleeves for sym, p in s["pos"].items())
        nav = cash + equity_close
        assert cash >= -1e-8 and nav >= -1e-8, (date, cash, nav)

        overnight = open_before - prev_nav
        intraday = nav - open_after
        assert abs(nav - prev_nav - (overnight + intraday - fee - writeoff)) < max(1e-6, abs(prev_nav) * 1e-10)

        positions = sum(len(s["pos"]) for s in sleeves)
        stale_value = sum(
            p["qty"] * last[sym]
            for s in sleeves
            for sym, p in s["pos"].items()
            if i - seen[sym] >= 20
        )
        actual_exposure_close = equity_close / nav if nav > 0.0 else 0.0
        rows.append(
            dict(
                date=date,
                nav=nav,
                return_=nav / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                open_nav_before=open_before,
                open_nav_after=open_after,
                cash=cash,
                positions=positions,
                buys=buys,
                sells=sells,
                cost=fee,
                turnover_notional=turnover,
                writeoff=writeoff,
                overnight_pnl=overnight,
                intraday_pnl=intraday,
                gross_before_fees_return=(nav + fee) / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                identity_error=identity,
                stale_value=stale_value,
                target_exposure=e_t,
                actual_exposure=actual_exposure_close,
                forced_trims=day_forced_trims,
                **daycost,
            )
        )
        prev_nav = nav
        if i % 50 == 0:
            disk_check()

    # Terminal mark-to-market events for exact asset-PnL closure
    for k, sleeve in enumerate(sleeves):
        for symbol, pos in sleeve["pos"].items():
            value = pos["qty"] * float(last[symbol])
            if record:
                events.append(
                    dict(
                        event="terminal",
                        date=dates[-1],
                        symbol=str(symbols[symbol]),
                        cohort=k,
                        trade_id=pos["id"],
                        entry_date=pos["entry_date"],
                        signal_date=pos["signal_date"],
                        entry_idx=pos["entry_idx"],
                        exit_idx=len(dates) - 1,
                        planned_exit=pos["planned_exit"],
                        entry_value=pos["value"],
                        exit_value=value,
                        gross_return=(value / pos["value"] - 1.0) if pos["value"] > 0 else 0.0,
                        gross_pnl=value - pos["value"],
                        cash_flow=0.0,
                        fee=0.0,
                        qty_adjusted=pos["qty"],
                        entry_factor=pos["entry_factor"],
                        exit_factor=float(a["factor"][-1, symbol]),
                        reason="terminal",
                        **dict.fromkeys(COMPONENTS, 0.0),
                    )
                )

    terminal_unpriced = sum(
        p["qty"] * last[sym]
        for s in sleeves
        for sym, p in s["pos"].items()
        if not np.isfinite(a["close"][-1, sym])
    )
    terminal_untradeable = sum(
        p["qty"] * last[sym]
        for s in sleeves
        for sym, p in s["pos"].items()
        if not np.isfinite(a["amount"][-1, sym]) or a["amount"][-1, sym] <= 0
    )
    stats.update(
        terminal_unpriced_value=float(terminal_unpriced),
        terminal_no_positive_trade_value=float(terminal_untradeable),
        max_cash_identity_error=float(max_identity),
        stale_symbols=len(stale_symbols),
        terminal_nav=float(prev_nav),
        terminal_cash=float(cash),
        terminal_unresolved_value=float(stale_value),
        final_positions=int(positions),
    )

    trades = pd.DataFrame(events)
    if len(trades):
        trades["notional"] = np.where(
            trades.event.eq("buy"),
            trades.entry_value,
            np.where(trades.event.eq("sell"), trades.exit_value, 0.0),
        )
        closed = trades[trades.event.isin(["sell", "writeoff"])]
        orders = trades[trades.event.isin(["buy", "sell"])]
        stats.update(
            closed_trades=int(len(closed)),
            mean_holding_sessions=float((closed.exit_idx - closed.entry_idx).mean()) if len(closed) else np.nan,
            max_holding_sessions=int((closed.exit_idx - closed.entry_idx).max()) if len(closed) else 0,
            mean_closed_gross_return=float(closed.gross_return.mean()) if len(closed) else np.nan,
            weighted_closed_gross_return=(
                float(closed.gross_pnl.sum() / closed.entry_value.sum())
                if len(closed) and closed.entry_value.sum() > 0
                else np.nan
            ),
            average_order_cost=float(orders["fee"].mean()) if len(orders) else np.nan,
            weighted_order_cost_bps=(
                float(orders.fee.sum() / orders.notional.sum() * 10000.0)
                if len(orders) and orders.notional.sum() > 0
                else np.nan
            ),
        )
    if record and len(trades):
        asset_pnl = float(trades.loc[trades.event.isin(["sell", "writeoff", "terminal"]), "gross_pnl"].sum())
        final_identity = prev_nav - (policy.capital + asset_pnl - float(trades.fee.sum()))
        assert abs(final_identity) < max(1e-5, abs(prev_nav) * 1e-9), final_identity
        stats["final_asset_pnl_identity_error"] = float(final_identity)

    return pd.DataFrame(rows), trades, stats
