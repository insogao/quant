"""Extended B-style ledger helpers for Batch DR (DR1, DR2, DR3, DR5).

Built directly on unmodified `decision_v2` / `decision_v3` / `common.ledger` cost, lot,
and limit mechanics. Never modifies `decision_v2.py`, `decision_v3.py`, or `common/ledger.py`.

Verified invariants (enforced in `test_dr_ledger.py`):
1. `cost_mult=1.0`, `rebal_band=None`, `exit_mode='percentile'`, `h=5` reproduces
   `common.ledger.run_loser_exit_ledger` bit-for-bit.
2. `cost_mult=0.0` reproduces `costfree=True` bit-for-bit.
3. `(s,S)` rebalance with `rebal_band=float('inf')` reproduces drift-B bit-for-bit.
4. `exit_review_h=5, entry_review_h=5` reproduces Primary B (`h=5`) bit-for-bit.
5. Exact daily open-cash identity and daily NAV decomposition identity asserted on every day.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE
from research_reframe.common.ledger import (
    COMPONENTS,
    LoserExitPolicy,
    prepare_market,
)
from research_reframe.dataset import disk_check
from research_reframe.decision_v2 import at_limit
from research_reframe.decision_v3 import _lot_round_buy, compute_buy_value, compute_fees


@dataclass(frozen=True)
class ExtendedBPolicy:
    """Extended wide-hold B ledger policy for DR1 (cost_mult), DR2 ((s,S) rebalance),
    DR3 (custom/MVT/age-aware exits), and DR5 (decoupled exit/entry review intervals)."""

    m: int = 100
    h: int = 5                              # Exit review interval
    entry_h: int | None = None              # Entry/backfill interval (None -> same as h)
    exit_mode: str = "percentile"           # 'percentile', 'mvt_rank', 'no_exit'
    exit_q: float = 0.30                    # Bottom-q exit threshold for 'percentile'
    backfill_past_m: bool = True
    sizing_mode: str = "equal_weight"
    costfree: bool = False
    cost_mult: float = 1.0                  # DR1: scales all fee components linearly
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
    spread_mode: str = "tick"
    # DR2 (s,S) rebalancing parameters
    rebal_band: float | None = None         # None or inf -> no rebalancing (drift-B)
    rebal_freq: int = 5                     # Check rebalance every `rebal_freq` days (aligned to review)
    rebal_min_fee_aware: bool = True        # Skip partial rebal trades where 5 RMB min-fee > threshold
    rebal_min_fee_bps_cap: float = 25.0     # Skip partial rebal trade if min_fee_premium / notional > cap bps
    rebal_reverse: bool = False             # Sign control: False = toward equal weight; True = away (winner add)
    # DR3 MVT rank-hurdle / age-aware parameters
    mvt_hurdle_pct: float = 0.30            # Exit if pct_rank(held) < pct_rank(best_repl) - hurdle
    mvt_cost_scale: float = 0.0             # Optional extra hurdle proportional to stock round-trip cost (bps)
    age_cut_days: int | None = None         # Optional two-regime age cut (trading days)
    exit_q_young: float | None = None       # Optional q for age <= age_cut_days
    exit_q_old: float | None = None         # Optional q for age > age_cut_days


def _scaled_fees(
    value: float,
    sigma: float,
    amount: float,
    sell: bool,
    date: Any,
    price: float,
    spread_mode: str,
    costfree: bool,
    cost_mult: float,
) -> dict[str, float]:
    if costfree or cost_mult <= 0.0 or value <= 0.0:
        return dict.fromkeys(COMPONENTS, 0.0)
    raw = compute_fees(value, sigma, amount, sell, date, price, spread_mode)
    if cost_mult == 1.0:
        return raw
    return {k: float(v) * cost_mult for k, v in raw.items()}


def _scaled_buy_value(
    budget: float,
    sigma: float,
    amount: float,
    costfree: bool,
    cost_mult: float,
    price: float,
    spread_mode: str,
    date: Any,
) -> float:
    if costfree or cost_mult <= 0.0:
        return float(max(0.0, budget))
    if cost_mult == 1.0:
        return float(compute_buy_value(budget, sigma, amount, False, price, spread_mode))
    # Binary search largest value <= budget such that value + scaled_fees(value) <= budget
    lo, hi = 0.0, float(max(0.0, budget))
    if hi <= 0.0:
        return 0.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        fee = sum(_scaled_fees(mid, sigma, amount, False, date, price, spread_mode, False, cost_mult).values())
        if mid + fee <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def age_bucket_index(age_days: int) -> int:
    """Standard 5-bucket holding-age stratification (trading days) for DR3."""
    if age_days <= 5:
        return 0
    if age_days <= 10:
        return 1
    if age_days <= 20:
        return 2
    if age_days <= 40:
        return 3
    return 4


def run_extended_b_ledger(
    panel: pl.DataFrame | None,
    pred: pl.DataFrame | None,
    policy: ExtendedBPolicy = ExtendedBPolicy(),
    *,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]] | None = None,
    precomputed_signals: dict[pd.Timestamp, list[int]] | None = None,
    record: bool = False,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
    age_matched_exit_schedule: dict[pd.Timestamp, dict[int, int]] | None = None,
    random_exit_rng: np.random.Generator | None = None,
    collect_review_log: bool = False,
    collect_position_age_log: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run extended B-style ledger with exact daily cash & NAV identity assertions."""
    assert max_allowed_date <= MAX_ALLOWED_DATE, f"Forbidden max_allowed_date: {max_allowed_date}"
    assert policy.cost_mult >= 0.0, f"cost_mult must be >= 0, got {policy.cost_mult}"
    if policy.exit_mode not in ("percentile", "mvt_rank", "no_exit"):
        raise ValueError(f"Unknown exit_mode={policy.exit_mode!r}")

    dates, sid, a = prepared if prepared is not None else prepare_market(panel)
    max_ts = pd.Timestamp(max_allowed_date)
    assert dates.max() <= max_ts, f"Market dates exceed max_allowed_date: {dates.max()} > {max_ts}"
    symbols = np.array(list(sid))

    if precomputed_signals is not None:
        signals = precomputed_signals
        assert max(signals) <= max_ts
    else:
        assert pred is not None
        pred_max = pred["date"].max()
        assert pred_max is None or pd.Timestamp(pred_max) <= max_ts
        signals = {}
        for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
            z_sorted = z.sort(["prediction", "symbol"], descending=[True, False])
            ts = pd.Timestamp(z_sorted["date"][0])
            signals[ts] = [sid[s] for s in z_sorted["symbol"].to_list()]
    if not signals:
        return pd.DataFrame(), pd.DataFrame(), {}

    entry_h = policy.h if policy.entry_h is None else int(policy.entry_h)
    do_rebal = policy.rebal_band is not None and math.isfinite(policy.rebal_band)
    eff_costfree = policy.costfree or (policy.cost_mult <= 0.0)

    first = int(dates.get_indexer([min(signals)])[0])
    sleeve: dict[str, Any] = {"cash": float(policy.capital), "pos": {}}

    n_syms = len(sid)
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)
    seen = np.full(n_syms, -100000, dtype=int)

    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    review_log: list[dict[str, Any]] = []
    pos_age_log: list[dict[str, Any]] = []
    next_id = 0
    prev_nav = float(policy.capital)

    stats: dict[str, Any] = dict(
        blocked_buy=0,
        blocked_sell=0,
        unaffordable_fee_orders=0,
        small_lot_buy_orders=0,
        buffer_retentions=0,
        min_fee_orders=0,
        total_orders=0,
        rebal_trims=0,
        rebal_adds=0,
        rebal_min_fee_skips=0,
        rebal_turnover=0.0,
        trades=0,
    )
    max_identity = 0.0

    for i in range(first, len(dates)):
        date = dates[i]
        prior = dates[i - 1] if i > first else None
        ranking = signals.get(prior, [])
        ranks = {s: j + 1 for j, s in enumerate(ranking)}

        daycost = dict.fromkeys(COMPONENTS, 0.0)
        turnover = 0.0
        writeoff = 0.0
        buys = 0
        sells = 0
        day_lot_skips = 0
        day_min_fee_orders = 0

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

        def is_sell_blocked(symbol: int) -> bool:
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return True
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), False, policy.limit_mode))
                or a["suspect_action"][i, symbol] == 1
            ):
                return True
            return False

        def execute_sell_full(symbol: int, sell_reason: str = "scheduled") -> tuple[bool, float]:
            nonlocal turnover, sells, day_min_fee_orders
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            tradable = np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0
            if not tradable:
                pos["pending_exit"] = True
                return False, 0.0
            if is_sell_blocked(symbol):
                pos["pending_exit"] = True
                stats["blocked_sell"] += 1
                return False, 0.0

            qty_to_sell = float(pos["qty"])
            value = qty_to_sell * op * factor
            sigma, amount = get_cost_inputs(symbol, pos)
            cost = _scaled_fees(value, sigma, amount, True, date, op, policy.spread_mode, eff_costfree, policy.cost_mult)
            fee = sum(cost.values())
            if fee > value + sleeve["cash"]:
                stats["unaffordable_fee_orders"] += 1
                return False, 0.0

            sleeve["cash"] = float(sleeve["cash"] + value - fee)
            turnover += value
            sells += 1
            stats["trades"] += 1
            stats["total_orders"] += 1
            if cost.get("minimum_premium", 0.0) > 1e-12:
                stats["min_fee_orders"] += 1
                day_min_fee_orders += 1
            for key in COMPONENTS:
                daycost[key] += cost[key]
            if record:
                events.append(
                    dict(
                        event="sell",
                        date=date,
                        symbol=str(symbols[symbol]),
                        trade_id=pos["id"],
                        entry_date=pos["entry_date"],
                        entry_idx=pos["entry_idx"],
                        exit_idx=i,
                        age_days=i - pos["entry_idx"],
                        entry_value=float(pos["value"]),
                        exit_value=value,
                        gross_pnl=value - float(pos["value"]),
                        fee=fee,
                        reason=sell_reason,
                        **cost,
                    )
                )
            del sleeve["pos"][symbol]
            return True, value

        def execute_partial_trim(symbol: int, trim_value_target: float) -> bool:
            """Sell a partial lot-rounded slice of an existing position for (s,S) rebalancing."""
            nonlocal turnover, sells, day_min_fee_orders
            if trim_value_target <= 0.0 or is_sell_blocked(symbol):
                return False
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            cur_val = float(pos["qty"]) * op * factor
            if trim_value_target >= cur_val * 0.98:
                return False
            # Lot-round trim shares (100-share lots on raw price)
            if policy.lots:
                lot_unit = 100
                raw_shares = int(math.floor(trim_value_target / (op * lot_unit))) * lot_unit
                if raw_shares <= 0:
                    return False
                sell_val = float(raw_shares * op)
                if sell_val >= cur_val * 0.98:
                    return False
            else:
                sell_val = float(trim_value_target)

            sigma, amount = get_cost_inputs(symbol, pos)
            cost = _scaled_fees(sell_val, sigma, amount, True, date, op, policy.spread_mode, eff_costfree, policy.cost_mult)
            if policy.rebal_min_fee_aware and not eff_costfree:
                min_prem_bps = cost.get("minimum_premium", 0.0) / max(sell_val, 1e-9) * 1e4
                if min_prem_bps > policy.rebal_min_fee_bps_cap:
                    stats["rebal_min_fee_skips"] += 1
                    return False

            fee = sum(cost.values())
            if fee > sell_val + sleeve["cash"]:
                return False

            sell_qty = sell_val / (op * factor)
            frac_sold = min(1.0, sell_qty / max(float(pos["qty"]), 1e-12))
            pos["qty"] = max(0.0, float(pos["qty"]) - sell_qty)
            pos["value"] = float(pos["value"]) * (1.0 - frac_sold)
            sleeve["cash"] = float(sleeve["cash"] + sell_val - fee)
            turnover += sell_val
            sells += 1
            stats["trades"] += 1
            stats["total_orders"] += 1
            stats["rebal_trims"] += 1
            stats["rebal_turnover"] += sell_val
            if cost.get("minimum_premium", 0.0) > 1e-12:
                stats["min_fee_orders"] += 1
                day_min_fee_orders += 1
            for key in COMPONENTS:
                daycost[key] += cost[key]
            return True

        def execute_partial_add(symbol: int, add_budget: float) -> bool:
            """Buy an incremental lot-rounded slice of an existing position for (s,S) rebalancing."""
            nonlocal turnover, buys, day_min_fee_orders
            if add_budget <= 1.0 or sleeve["cash"] <= 1.0:
                return False
            blocked, _ = is_buy_blocked(symbol)
            if blocked:
                return False
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            sigma, amount = get_cost_inputs(symbol, pos)
            avail = min(float(add_budget), float(sleeve["cash"]))
            val = _scaled_buy_value(avail, sigma, amount, eff_costfree, policy.cost_mult, op, policy.spread_mode, date)
            if policy.lots:
                raw_qty, val = _lot_round_buy(val, op, str(symbols[symbol]))
                if raw_qty == 0:
                    return False
            if val <= 0.0:
                return False
            cost = _scaled_fees(val, sigma, amount, False, date, op, policy.spread_mode, eff_costfree, policy.cost_mult)
            if policy.rebal_min_fee_aware and not eff_costfree:
                min_prem_bps = cost.get("minimum_premium", 0.0) / max(val, 1e-9) * 1e4
                if min_prem_bps > policy.rebal_min_fee_bps_cap:
                    stats["rebal_min_fee_skips"] += 1
                    return False
            fee = sum(cost.values())
            if val + fee > sleeve["cash"] + 1e-7:
                return False

            sleeve["cash"] = max(0.0, float(sleeve["cash"] - val - fee))
            add_qty = float(val / (op * factor))
            pos["qty"] = float(pos["qty"]) + add_qty
            pos["value"] = float(pos["value"]) + val
            turnover += val
            buys += 1
            stats["trades"] += 1
            stats["total_orders"] += 1
            stats["rebal_adds"] += 1
            stats["rebal_turnover"] += val
            if cost.get("minimum_premium", 0.0) > 1e-12:
                stats["min_fee_orders"] += 1
                day_min_fee_orders += 1
            for key in COMPONENTS:
                daycost[key] += cost[key]
            return True

        def execute_buy_new(symbol: int, ticket_budget: float, buy_reason: str = "entry") -> tuple[bool, float]:
            nonlocal next_id, turnover, buys, day_lot_skips, day_min_fee_orders
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return False, 0.0
            blocked, reason = is_buy_blocked(symbol)
            if blocked:
                if reason is not None:
                    stats["blocked_buy"] += 1
                return False, 0.0

            sigma, amount = get_cost_inputs(symbol, None)
            avail = min(float(ticket_budget), float(sleeve["cash"]))
            value = _scaled_buy_value(avail, sigma, amount, eff_costfree, policy.cost_mult, op, policy.spread_mode, date)
            if policy.lots:
                raw_qty, value = _lot_round_buy(value, op, str(symbols[symbol]))
                if raw_qty == 0:
                    stats["small_lot_buy_orders"] += 1
                    day_lot_skips += 1
                    return False, 0.0
            if value <= 0.0:
                return False, 0.0
            cost = _scaled_fees(value, sigma, amount, False, date, op, policy.spread_mode, eff_costfree, policy.cost_mult)
            fee = sum(cost.values())
            if value + fee > sleeve["cash"] + 1e-7:
                stats["unaffordable_fee_orders"] += 1
                return False, 0.0

            sleeve["cash"] = max(0.0, float(sleeve["cash"] - value - fee))
            next_id += 1
            turnover += value
            buys += 1
            stats["trades"] += 1
            stats["total_orders"] += 1
            if cost.get("minimum_premium", 0.0) > 1e-12:
                stats["min_fee_orders"] += 1
                day_min_fee_orders += 1
            add_qty = float(value / (op * factor))

            sleeve["pos"][symbol] = dict(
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
                entry_rank=ranks.get(symbol, -1),
            )
            for key in COMPONENTS:
                daycost[key] += cost[key]
            if record:
                events.append(
                    dict(
                        event="buy",
                        date=date,
                        symbol=str(symbols[symbol]),
                        trade_id=next_id,
                        entry_date=date,
                        entry_idx=i,
                        exit_idx=-1,
                        age_days=0,
                        entry_value=value,
                        exit_value=np.nan,
                        gross_pnl=np.nan,
                        fee=fee,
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
            fee = sum(_scaled_fees(value, sigma, amount, True, date, op, policy.spread_mode, eff_costfree, policy.cost_mult).values())
            return value - fee

        open_before = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        exit_review = i > first and (i - first - 1) % policy.h == 0 and bool(ranking)
        entry_review = i > first and (i - first - 1) % entry_h == 0 and bool(ranking)
        rebal_check = do_rebal and i > first and (i - first - 1) % policy.rebal_freq == 0 and bool(sleeve["pos"])

        # ------------------------------------------------------------------
        # 1. EXITS
        # ------------------------------------------------------------------
        if policy.exit_mode in ("percentile", "mvt_rank"):
            # (a) Daily retry of pre-existing pending_exit positions
            pending_items = [item for item in sleeve["pos"].items() if item[1].get("pending_exit", False)]
            if policy.sort_sell_cashflows and not eff_costfree:
                pending_items.sort(key=cash_release_key, reverse=True)
            for symbol, pos in pending_items:
                if i < pos["due"]:
                    continue
                execute_sell_full(symbol, sell_reason="pending_retry")

            # (b) On exit review days
            if exit_review:
                eligible_items = [
                    (sym, pos)
                    for sym, pos in sleeve["pos"].items()
                    if not pos.get("pending_exit", False) and i >= pos["due"]
                ]
                selected_exits: list[tuple[int, dict[str, Any]]] = []
                retained_syms: list[int] = []
                age_exit_counts: dict[int, int] = {b: 0 for b in range(5)}

                if age_matched_exit_schedule is not None:
                    assert random_exit_rng is not None
                    day_sched = age_matched_exit_schedule.get(date.normalize(), {})
                    by_b: dict[int, list[tuple[int, dict[str, Any]]]] = {b: [] for b in range(5)}
                    for sym, pos in sorted(eligible_items, key=lambda x: x[0]):
                        b_idx = age_bucket_index(i - int(pos["entry_idx"]))
                        by_b[b_idx].append((sym, pos))
                    for b_idx in range(5):
                        items_b = by_b[b_idx]
                        k_t = int(day_sched.get(b_idx, 0))
                        if k_t > 0 and items_b:
                            k_d = min(k_t, len(items_b))
                            chosen = set(random_exit_rng.choice(len(items_b), size=k_d, replace=False).tolist())
                        else:
                            chosen = set()
                        for j_b, (sym, pos) in enumerate(items_b):
                            if j_b in chosen:
                                selected_exits.append((sym, pos))
                                age_exit_counts[b_idx] += 1
                            else:
                                pos["due"] = i + policy.h
                                stats["buffer_retentions"] += 1
                                retained_syms.append(sym)
                elif policy.exit_mode == "percentile":
                    n_scored = len(ranking)
                    for sym, pos in eligible_items:
                        age_d = i - int(pos["entry_idx"])
                        if (
                            policy.age_cut_days is not None
                            and policy.exit_q_young is not None
                            and policy.exit_q_old is not None
                        ):
                            q_use = policy.exit_q_young if age_d <= policy.age_cut_days else policy.exit_q_old
                        else:
                            q_use = policy.exit_q
                        rank_cut = (1.0 - q_use) * n_scored
                        r_val = ranks.get(sym, None)
                        failed = r_val is None or r_val > rank_cut
                        if collect_position_age_log:
                            pos_age_log.append(
                                {
                                    "date": date,
                                    "symbol": str(symbols[sym]),
                                    "age_days": age_d,
                                    "age_bucket": age_bucket_index(age_d),
                                    "rank_pct": (1.0 - r_val / n_scored) if r_val is not None else np.nan,
                                    "entry_rank": int(pos.get("entry_rank", -1)),
                                    "exited": int(failed),
                                }
                            )
                        if failed:
                            selected_exits.append((sym, pos))
                            age_exit_counts[age_bucket_index(age_d)] += 1
                        else:
                            pos["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                            retained_syms.append(sym)
                else:
                    # MVT rank-hurdle exit: exit if rank_pct(held) < rank_pct(best_replacement) - hurdle(cost)
                    n_scored = len(ranking)
                    held_set = set(sleeve["pos"].keys())
                    best_repl_ranks = [ranks[s] for s in ranking if s not in held_set][:10]
                    best_repl_pct = (
                        float(np.mean([1.0 - r / n_scored for r in best_repl_ranks]))
                        if best_repl_ranks
                        else 0.99
                    )
                    for sym, pos in eligible_items:
                        age_d = i - int(pos["entry_idx"])
                        r_val = ranks.get(sym, None)
                        if r_val is None:
                            failed = True
                        else:
                            held_pct = 1.0 - r_val / n_scored
                            # Estimate stock-specific round-trip cost in bps for cost-aware hurdle
                            extra_hurdle = 0.0
                            if policy.mvt_cost_scale > 0.0 and not eff_costfree:
                                op_s = float(a["open"][i, sym])
                                fac_s = float(a["factor"][i, sym])
                                val_s = float(pos["qty"]) * op_s * fac_s if np.isfinite(op_s) and np.isfinite(fac_s) else float(pos["value"])
                                sig_s, amt_s = get_cost_inputs(sym, pos)
                                if np.isfinite(op_s) and op_s > 0 and val_s > 0:
                                    c_sell = sum(_scaled_fees(val_s, sig_s, amt_s, True, date, op_s, policy.spread_mode, False, policy.cost_mult).values())
                                    c_buy = sum(_scaled_fees(val_s, sig_s, amt_s, False, date, op_s, policy.spread_mode, False, policy.cost_mult).values())
                                    rt_bps = (c_sell + c_buy) / val_s * 1e4
                                    extra_hurdle = policy.mvt_cost_scale * (rt_bps / 100.0)
                            # Age adjustment if provided
                            hurdle_eff = policy.mvt_hurdle_pct + extra_hurdle
                            if (
                                policy.age_cut_days is not None
                                and policy.exit_q_young is not None
                                and policy.exit_q_old is not None
                            ):
                                # Reuse young/old as hurdle multipliers when > 0
                                hurdle_eff *= (policy.exit_q_young if age_d <= policy.age_cut_days else policy.exit_q_old)
                            failed = held_pct < (best_repl_pct - hurdle_eff)
                        if failed:
                            selected_exits.append((sym, pos))
                            age_exit_counts[age_bucket_index(age_d)] += 1
                        else:
                            pos["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                            retained_syms.append(sym)

                if collect_review_log:
                    review_log.append(
                        {
                            "date": date,
                            "signal_date": prior,
                            "n_eligible_held": len(eligible_items),
                            "n_selected_exits": len(selected_exits),
                            "age_exit_counts": age_exit_counts,
                        }
                    )

                if policy.sort_sell_cashflows and not eff_costfree:
                    selected_exits.sort(key=cash_release_key, reverse=True)
                for sym, pos in selected_exits:
                    pos["pending_exit"] = True
                    execute_sell_full(sym, sell_reason=policy.exit_mode)

        # ------------------------------------------------------------------
        # 2. (s,S) REBALANCING — TRIMS FIRST (DR2)
        # ------------------------------------------------------------------
        rebal_add_targets: list[tuple[int, float]] = []
        if rebal_check:
            equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
            nav_open = sleeve["cash"] + equity_open
            n_target = max(policy.m, len(sleeve["pos"]), 1)
            w_star = 1.0 / n_target
            band = float(policy.rebal_band)  # type: ignore[arg-type]

            trims: list[tuple[int, float]] = []
            for sym, pos in sorted(sleeve["pos"].items()):
                if pos.get("pending_exit", False):
                    continue
                val_s = float(pos["qty"]) * px(sym, "open")
                if nav_open <= 0.0:
                    continue
                w_s = val_s / nav_open
                rel_dev = (w_s - w_star) / w_star
                if not policy.rebal_reverse:
                    if rel_dev > band:
                        trims.append((sym, val_s - w_star * nav_open))
                    elif rel_dev < -band:
                        rebal_add_targets.append((sym, w_star * nav_open - val_s))
                else:
                    # Sign control: trim losers, add to winners!
                    if rel_dev < -band:
                        trims.append((sym, min(0.5 * val_s, abs(w_star * nav_open - val_s))))
                    elif rel_dev > band:
                        rebal_add_targets.append((sym, val_s - w_star * nav_open))

            # Execute trims first (largest first) to release cash
            trims.sort(key=lambda x: x[1], reverse=True)
            for sym, amt_trim in trims:
                execute_partial_trim(sym, amt_trim)

        # ------------------------------------------------------------------
        # 3. BUYS / BACKFILL (NEW POSITIONS)
        # ------------------------------------------------------------------
        if entry_review and ranking:
            effective_m = min(policy.m, len(ranking))
            slots = max(0, effective_m - len(sleeve["pos"]))
            if slots > 0 and sleeve["cash"] > 1e-6:
                candidates = ranking if policy.backfill_past_m else ranking[:effective_m]
                equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                nav_open = sleeve["cash"] + equity_open
                target_per_name = nav_open / max(effective_m, 1)
                for sym in candidates:
                    if len(sleeve["pos"]) >= effective_m or sleeve["cash"] <= 1.0:
                        break
                    if sym in sleeve["pos"]:
                        continue
                    alloc = min(target_per_name, float(sleeve["cash"]))
                    execute_buy_new(sym, alloc, buy_reason="entry")

        # ------------------------------------------------------------------
        # 4. (s,S) REBALANCING — ADDS AFTER BACKFILL (DR2)
        # ------------------------------------------------------------------
        if rebal_add_targets and sleeve["cash"] > 1.0:
            rebal_add_targets.sort(key=lambda x: x[1], reverse=True)
            for sym, amt_add in rebal_add_targets:
                if sleeve["cash"] <= 1.0:
                    break
                if sym in sleeve["pos"]:
                    execute_partial_add(sym, amt_add)

        open_after = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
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

        cash = float(sleeve["cash"])
        pos_vals = np.array([p["qty"] * float(last[sym]) for sym, p in sleeve["pos"].items()], dtype=np.float64)
        equity_close = float(pos_vals.sum()) if len(pos_vals) else 0.0
        nav = cash + equity_close
        assert cash >= -1e-8 and nav >= -1e-8, (date, cash, nav)

        overnight = open_before - prev_nav
        intraday = nav - open_after
        assert abs(nav - prev_nav - (overnight + intraday - fee - writeoff)) < max(1e-6, abs(prev_nav) * 1e-10)

        if equity_close > 0.0 and len(pos_vals) > 0:
            w = pos_vals / equity_close
            eff_n = float(1.0 / np.sum(w * w))
            max_w = float(np.max(w))
            w_cv = float(np.std(w) / np.mean(w)) if len(w) > 1 else 0.0
        else:
            eff_n, max_w, w_cv = 0.0, 0.0, 0.0

        rows.append(
            dict(
                date=date,
                nav=nav,
                return_=nav / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                open_nav_before=open_before,
                open_nav_after=open_after,
                cash=cash,
                cash_frac=cash / nav if nav > 0 else 1.0,
                positions=len(sleeve["pos"]),
                effective_n=eff_n,
                max_weight=max_w,
                weight_cv=w_cv,
                buys=buys,
                sells=sells,
                lot_skips=day_lot_skips,
                min_fee_orders=day_min_fee_orders,
                cost=fee,
                turnover_notional=turnover,
                writeoff=writeoff,
                overnight_pnl=overnight,
                intraday_pnl=intraday,
                gross_before_fees_return=(nav + fee) / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                identity_error=identity,
                **daycost,
            )
        )
        prev_nav = nav
        if i % 50 == 0:
            disk_check()

    daily_df = pd.DataFrame(rows)
    total_fee = float(daily_df["cost"].sum()) if len(daily_df) else 0.0
    total_min_prem = float(daily_df["minimum_premium"].sum()) if len(daily_df) else 0.0
    total_notional = float(daily_df["turnover_notional"].sum()) if len(daily_df) else 0.0
    prev_navs = daily_df["nav"].shift(1, fill_value=float(policy.capital)).to_numpy(dtype=np.float64) if len(daily_df) else np.array([])
    ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * 252.0) if len(daily_df) else 0.0
    wt_rt_bps = float(2.0 * total_fee / total_notional * 1e4) if total_notional > 0 else np.nan

    stats.update(
        max_cash_identity_error=float(max_identity),
        terminal_nav=float(prev_nav),
        terminal_cash=float(sleeve["cash"]),
        final_positions=int(len(sleeve["pos"])),
        mean_positions=float(daily_df["positions"].mean()) if len(daily_df) else 0.0,
        mean_cash_frac=float(daily_df["cash_frac"].mean()) if len(daily_df) else 0.0,
        mean_effective_n=float(daily_df["effective_n"].mean()) if len(daily_df) else 0.0,
        mean_max_weight=float(daily_df["max_weight"].mean()) if len(daily_df) else 0.0,
        mean_weight_cv=float(daily_df["weight_cv"].mean()) if len(daily_df) else 0.0,
        total_fee=total_fee,
        total_minimum_premium=total_min_prem,
        min_fee_cost_share=float(total_min_prem / total_fee) if total_fee > 0 else 0.0,
        min_fee_order_share=float(stats["min_fee_orders"] / max(stats["total_orders"], 1)),
        annual_turnover=ann_to,
        weighted_rt_bps=wt_rt_bps,
    )
    if collect_review_log:
        stats["review_log"] = review_log
    if collect_position_age_log:
        stats["pos_age_log"] = pos_age_log

    return daily_df, pd.DataFrame(events), stats
