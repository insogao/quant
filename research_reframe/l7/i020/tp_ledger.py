"""Take-profit limit-sell ledger extending `decision_v3.py` without modifying it (L7 Idea I020).

Design:
- Imports `PolicyV3`, `compute_fees`, `compute_buy_value`, `_lot_round_buy` from `decision_v3.py`
  and `COMPONENTS`, `at_limit`, `prepare_market` from `decision_v2.py` unmodified.
- Precomputes static signal rankings and statutory up-limit prices ONCE across the grid so all
  768 + 2 full ledger backtests execute in ~1-2 minutes on CPU.
- With `TPSpec(enabled=False)` or `k = math.inf`, reproduces unmodified `decision_v3.run_ledger`
  bit-for-bit (`< 1e-12` daily NAV difference) for both V0 (`H=5`) and V4 (`H=10`).
- Enforces A-share T+1 (`i > entry_idx`), statutory up-limit guard (`L_raw < U_i`), conservative
  and stress bar-level fill rules, exact tick-adjusted fees on TP fills, 0% cash accrual until
  next scheduled review rebalance, and exact daily + terminal accounting closure.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...dataset import disk_check
from ...decision_v2 import COMPONENTS, at_limit, prepare_market
from ...decision_v3 import PolicyV3, _lot_round_buy, compute_buy_value, compute_fees

MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
FORBIDDEN_TEST_START: dt.date = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START: dt.date = dt.date(2026, 10, 1)


@dataclass(frozen=True)
class TPSpec:
    """Take-profit limit-sell specification."""

    enabled: bool = True
    estimator: str = "parkinson"       # 'cc', 'parkinson', 'gk', 'rs'
    window: int = 20                   # 20 or 60
    k: float = 1.0                     # multiplier in {0.5, 0.75, 1.0, 1.5, 2.0, 3.0} or inf
    scaling: str = "sqrt"              # 'sqrt' (h = i - entry_idx) or 'flat' (h = 1)
    bar_res: str = "5m"                # '1m' or '5m'
    fill_rule: str = "conservative"    # 'conservative' or 'stress'

    @property
    def estimator_key(self) -> str:
        return f"{self.estimator}_{self.window}"


@dataclass
class PreparedTPContext:
    """Static market & signal arrays reused across all grid cells."""

    dates: pd.DatetimeIndex
    sid: dict[str, int]
    symbols: np.ndarray
    a: dict[str, np.ndarray]
    first: int
    ranking_by_day: list[list[int]]
    ranks_by_day: list[dict[int, int]]
    up_limit_px: np.ndarray            # (T, S) statutory daily up-limit price U_i
    stamp_rates: np.ndarray            # (T,) float64 sell stamp duty rate


def statutory_up_limit_matrix(
    dates: pd.DatetimeIndex,
    symbols: np.ndarray,
    ref_close: np.ndarray,
) -> np.ndarray:
    """Compute statutory A-share daily up-limit prices U_i from reference_close.

    Board rates (PREREG §3.3):
    - BSE (`XBSE`): +30%
    - STAR (`688`/`689`): +20%
    - ChiNext (`300`/`301` on/after 2020-08-24): +20%
    - Main board (and pre-2020-08-24 ChiNext): +10%
    Rounded to 0.01 RMB using the exact same half-up formula as `decision_v2.at_limit`.
    """
    n_dates, n_syms = ref_close.shape
    rates = np.full((n_dates, n_syms), 0.10, dtype=np.float64)
    chinext_cut = pd.Timestamp("2020-08-24")
    date_ge_cut = np.asarray(dates >= chinext_cut, dtype=bool)

    for j, sym in enumerate(symbols):
        s = str(sym)
        if "XBSE" in s:
            rates[:, j] = 0.30
        elif s.startswith(("688", "689")):
            rates[:, j] = 0.20
        elif s.startswith(("300", "301")):
            rates[date_ge_cut, j] = 0.20

    valid = np.isfinite(ref_close) & (ref_close > 0.0)
    up = np.full((n_dates, n_syms), np.nan, dtype=np.float64)
    up[valid] = np.floor(ref_close[valid] * (1.0 + rates[valid]) * 100.0 + 0.500000001) / 100.0
    return up


def build_tp_context(
    panel: pl.DataFrame | None,
    pred: pl.DataFrame,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]] | None = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
) -> PreparedTPContext:
    """Build reusable market + prediction context with strict date guards."""
    dates, sid, a = prepared if prepared is not None else prepare_market(panel)
    max_ts = pd.Timestamp(max_allowed_date)
    assert dates.max() <= max_ts, f"Market dates exceed {max_ts}: {dates.max()}"
    assert dates.max() < pd.Timestamp(FORBIDDEN_TEST_START), f"Forbidden test date: {dates.max()}"
    assert dates.max() < pd.Timestamp(FORBIDDEN_HOLDOUT_START), f"Forbidden holdout date: {dates.max()}"

    pred_max = pred["date"].max()
    assert pred_max is not None and pd.Timestamp(pred_max) <= max_ts, (
        f"Prediction dates exceed {max_ts}: {pred_max}"
    )
    assert pd.Timestamp(pred_max) < pd.Timestamp(FORBIDDEN_TEST_START)
    assert pd.Timestamp(pred_max) < pd.Timestamp(FORBIDDEN_HOLDOUT_START)

    symbols = np.array(list(sid))
    signals: dict[pd.Timestamp, list[int]] = {}
    for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
        z_sorted = z.sort(["prediction", "symbol"], descending=[True, False])
        ts = pd.Timestamp(z_sorted["date"][0])
        signals[ts] = [sid[s] for s in z_sorted["symbol"].to_list()]
    assert signals, "Empty predictions"

    first = int(dates.get_indexer([min(signals)])[0])
    n_dates = len(dates)
    ranking_by_day: list[list[int]] = [[] for _ in range(n_dates)]
    ranks_by_day: list[dict[int, int]] = [{} for _ in range(n_dates)]
    for i in range(first + 1, n_dates):
        prior = dates[i - 1]
        r = signals.get(prior, [])
        if r:
            ranking_by_day[i] = r
            ranks_by_day[i] = {s: j + 1 for j, s in enumerate(r)}

    ref_col = a["reference_close"].astype(np.float64, copy=False)
    up_limit_px = statutory_up_limit_matrix(dates, symbols, ref_col)
    stamp_rates = np.where(dates >= pd.Timestamp("2023-08-28"), 0.0005, 0.001).astype(np.float64)

    return PreparedTPContext(
        dates=dates,
        sid=sid,
        symbols=symbols,
        a=a,
        first=first,
        ranking_by_day=ranking_by_day,
        ranks_by_day=ranks_by_day,
        up_limit_px=up_limit_px,
        stamp_rates=stamp_rates,
    )


def _fast_tick_fees(
    value: float,
    sigma: float,
    amount: float,
    sell: bool,
    stamp_rate: float,
    price: float | None,
    spread_mode: str,
) -> tuple[float, float, float, float, float]:
    """Exact bit-for-bit reproduction of `decision_v3.compute_fees` returning 5-tuple."""
    v = float(abs(value))
    if v <= 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    comm = v * 0.0002
    min_prem = max(0.0, 5.0 - comm)
    stamp = v * stamp_rate if sell else 0.0
    if spread_mode == "tick" and price is not None:
        s_rate = max(0.0005, 0.005 / float(price))
    else:
        s_rate = 0.0005
    spread = v * s_rate
    imp = v * min(0.1, max(0.0, float(sigma)) * math.sqrt(v / max(float(amount), 1.0)))
    return (comm, min_prem, stamp, spread, imp)


def _fast_tick_buy_value(
    budget: float,
    sigma: float,
    amount: float,
    costfree: bool,
    price: float | None,
    spread_mode: str,
) -> float:
    """Exact bit-for-bit reproduction of `decision_v3.compute_buy_value`."""
    b = float(budget)
    if costfree:
        return max(0.0, b)
    if b <= 5.0:
        return 0.0
    x = b - 5.0
    if spread_mode == "tick" and price is not None:
        s_rate = max(0.0005, 0.005 / float(price))
    else:
        s_rate = 0.0005
    sig_pos = max(0.0, float(sigma))
    amt_pos = max(float(amount), 1.0)
    for _ in range(10):
        imp = min(0.1, sig_pos * math.sqrt(max(x, 0.0) / amt_pos))
        c = 0.0002 if x * 0.0002 >= 5.0 else 0.0
        fixed = 0.0 if c else 5.0
        deriv = 1.0 + c + s_rate + imp * (1.5 if imp < 0.1 else 1.0)
        resid = x * (1.0 + c + s_rate + imp) + fixed - b
        x = max(0.0, x - resid / deriv)
    return max(0.0, min(x, b))


def run_tp_ledger(
    ctx: PreparedTPContext,
    policy: PolicyV3,
    tp_spec: TPSpec | None = None,
    sigma_mat: np.ndarray | None = None,
    fill_mats: dict[str, np.ndarray] | None = None,
    record: bool = True,
    use_exact_v3_fees: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the V0/V4 buffer ledger with optional intraday resting take-profit limit sells.

    Parameters
    ----------
    ctx : PreparedTPContext
        Precomputed market arrays, rankings, and statutory up-limit matrix.
    policy : PolicyV3
        V0 (`h=5, buffer_mult=2.0`) or V4 (`h=10, buffer_mult=2.0`) policy (`e_t === 1.0`).
    tp_spec : TPSpec or None
        Take-profit rule specification. If None, `enabled=False`, or `not math.isfinite(k)`,
        reproduces unmodified `decision_v3.run_ledger` bit-for-bit.
    sigma_mat : np.ndarray or None
        Strictly causal `(T, S)` volatility matrix for `tp_spec.estimator_key`.
    fill_mats : dict[str, np.ndarray] or None
        Dict containing `(T, S)` arrays `max_high_1m`, `stress_cap_1m`, `max_high_5m`, `stress_cap_5m`.
    record : bool
        Record full trade events and assert terminal asset-PnL closure.
    use_exact_v3_fees : bool
        If True, invokes `decision_v3.compute_fees` / `compute_buy_value` directly instead of
        the identical fast inlined version (used in unit tests to double-check equivalence).
    """
    assert policy.execution_mode == "buffer", f"TP ledger supports buffer mode, got {policy.execution_mode}"
    assert policy.structure == "single", f"TP ledger expects structure='single', got {policy.structure}"

    tp_active = tp_spec is not None and tp_spec.enabled and math.isfinite(tp_spec.k)
    if tp_active:
        assert tp_spec is not None
        assert sigma_mat is not None, "sigma_mat required when TP is active"
        assert fill_mats is not None, "fill_mats required when TP is active"
        assert tp_spec.scaling in ("sqrt", "flat"), f"Unknown scaling={tp_spec.scaling!r}"
        assert tp_spec.bar_res in ("1m", "5m"), f"Unknown bar_res={tp_spec.bar_res!r}"
        assert tp_spec.fill_rule in ("conservative", "stress"), f"Unknown fill_rule={tp_spec.fill_rule!r}"
        fill_key = (
            f"max_high_{tp_spec.bar_res}"
            if tp_spec.fill_rule == "conservative"
            else f"stress_cap_{tp_spec.bar_res}"
        )
        cap_mat = fill_mats[fill_key]
        is_conservative = tp_spec.fill_rule == "conservative"
        is_sqrt = tp_spec.scaling == "sqrt"
        tp_k = float(tp_spec.k)
    else:
        cap_mat = None
        is_conservative = True
        is_sqrt = True
        tp_k = math.inf

    dates = ctx.dates
    a = ctx.a
    symbols = ctx.symbols
    first = ctx.first
    n_dates = len(dates)
    n_syms = len(symbols)

    open_arr = a["open"]
    high_arr = a["high"]
    low_arr = a["low"]
    close_arr = a["close"]
    factor_arr = a["factor"]
    vol20_arr = a["vol20"]
    size_arr = a["size_proxy"]
    amount_arr = a["amount"]
    ref_arr = a["reference_close" if policy.adjust_limit_reference else "prev_close"]
    suspect_arr = a["suspect_action"]
    up_limit_arr = ctx.up_limit_px
    stamp_rates = ctx.stamp_rates

    sleeve: dict[str, Any] = {"cash": float(policy.capital), "pos": {}}
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)
    seen = np.full(n_syms, -100000, dtype=int)

    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    next_id = 0
    prev_nav = float(policy.capital)
    buf_limit = int(round(policy.buffer_mult * policy.n))

    stats: dict[str, Any] = dict(
        blocked_buy=0,
        blocked_sell=0,
        unaffordable_fee_orders=0,
        small_lot_buy_orders=0,
        buffer_retentions=0,
        stale_positions=0,
        stale_loss=0.0,
        trades=0,
        tp_fills=0,
        tp_blocked_uplimit=0,
        tp_missing_sigma=0,
        tp_missing_minute_bar=0,
        capital_exhausted=False,
    )
    stale_symbols: set[int] = set()
    max_open_identity = 0.0
    max_nav_identity = 0.0

    for i in range(first, n_dates):
        date = dates[i]
        prior = dates[i - 1] if i > first else None
        ranking = ctx.ranking_by_day[i]
        ranks = ctx.ranks_by_day[i]
        s_rate = float(stamp_rates[i])

        dc_comm = 0.0
        dc_min = 0.0
        dc_stamp = 0.0
        dc_spread = 0.0
        dc_imp = 0.0
        turnover = 0.0
        writeoff = 0.0
        buys = 0
        sells = 0
        tp_sells = 0

        def px_open(sym: int) -> float:
            raw = float(open_arr[i, sym])
            fac = float(factor_arr[i, sym])
            return raw * fac if (math.isfinite(raw) and math.isfinite(fac)) else float(last[sym])

        def get_cost_inputs(sym: int, pos: dict[str, Any] | None) -> tuple[float, float]:
            sig = float(vol20_arr[i - 1, sym]) if i else (pos["sigma"] if pos is not None else 0.02)
            amt = float(size_arr[i - 1, sym]) if i else (pos["amount"] if pos is not None else 1e7)
            if not math.isfinite(sig):
                if pos is not None:
                    sig = float(last_sigma[sym]) if policy.last_known_cost_fallback else pos["sigma"]
                else:
                    sig = 0.02
            if not math.isfinite(amt):
                if pos is not None:
                    amt = float(last_amount[sym]) if policy.last_known_cost_fallback else pos["amount"]
                else:
                    amt = 1e7
            return sig, amt

        def calc_fees(value: float, sig: float, amt: float, sell: bool, price: float | None) -> tuple[float, float, float, float, float]:
            if policy.costfree:
                return (0.0, 0.0, 0.0, 0.0, 0.0)
            if use_exact_v3_fees:
                c = compute_fees(value, sig, amt, sell, date, price, policy.spread_mode)
                return (c["commission"], c["minimum_premium"], c["stamp"], c["spread"], c["impact"])
            return _fast_tick_fees(value, sig, amt, sell, s_rate, price, policy.spread_mode)

        def calc_buy_value(avail: float, sig: float, amt: float, price: float | None) -> float:
            if use_exact_v3_fees:
                return compute_buy_value(avail, sig, amt, policy.costfree, price, policy.spread_mode)
            return _fast_tick_buy_value(avail, sig, amt, policy.costfree, price, policy.spread_mode)

        def cash_release_key(item: tuple[int, dict[str, Any]]) -> float:
            sym, pos = item
            op = float(open_arr[i, sym])
            if not math.isfinite(op):
                return -float("inf")
            val = float(pos["qty"]) * op * float(factor_arr[i, sym])
            sig, amt = get_cost_inputs(sym, pos)
            f5 = calc_fees(val, sig, amt, True, op)
            return val - (f5[0] + f5[1] + f5[2] + f5[3] + f5[4])

        # Open NAV before open trades
        open_before = float(sleeve["cash"]) + sum(
            p["qty"] * px_open(sym) for sym, p in sleeve["pos"].items()
        )

        review = i > first and ((i - first - 1) % policy.h == 0) and bool(ranking)

        # ------------------------------------------------------------------
        # 1. OPEN SCHEDULED EXITS (identical to decision_v3.py buffer mode)
        # ------------------------------------------------------------------
        inventory = [
            item
            for item in sleeve["pos"].items()
            if review or item[1].get("pending_exit", False)
        ]
        if policy.sort_sell_cashflows and not policy.costfree:
            inventory.sort(key=cash_release_key, reverse=True)

        for sym, pos in inventory:
            if i < pos["due"]:
                continue
            if policy.buffer and review and not pos.get("pending_exit", False) and ranks.get(sym, 10**9) <= buf_limit:
                pos["due"] = i + policy.h
                stats["buffer_retentions"] += 1
                continue
            pos["pending_exit"] = True

            op = float(open_arr[i, sym])
            fac = float(factor_arr[i, sym])
            tradable = math.isfinite(op) and math.isfinite(fac) and float(amount_arr[i, sym]) > 0.0
            if not tradable:
                if policy.stale_days is not None and i - int(seen[sym]) >= policy.stale_days:
                    loss = pos["qty"] * float(last[sym])
                    writeoff += loss
                    stats["stale_loss"] += loss
                    stats["stale_positions"] += 1
                    stale_symbols.add(int(sym))
                    if record:
                        events.append(
                            dict(
                                event="writeoff",
                                date=date,
                                symbol=str(symbols[sym]),
                                sym_id=int(sym),
                                cohort=0,
                                trade_id=pos["id"],
                                entry_date=pos["entry_date"],
                                signal_date=pos["signal_date"],
                                entry_idx=pos["entry_idx"],
                                exit_idx=i,
                                planned_exit=pos["planned_exit"],
                                due_at_exit=pos["due"],
                                entry_adj_price=pos["entry_adj_price"],
                                exit_adj_price=0.0,
                                limit_raw=np.nan,
                                tp_sigma=pos["tp_sigma"],
                                h_at_tp=0,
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
                                commission=0.0,
                                minimum_premium=0.0,
                                stamp=0.0,
                                spread=0.0,
                                impact=0.0,
                            )
                        )
                    del sleeve["pos"][sym]
                continue

            oneprice = float(high_arr[i, sym]) == float(low_arr[i, sym])
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[sym]), date, op, float(ref_arr[i, sym]), False, policy.limit_mode))
                or suspect_arr[i, sym] == 1
            ):
                stats["blocked_sell"] += 1
                continue

            qty_to_sell = float(pos["qty"])
            val = qty_to_sell * op * fac
            sig, amt = get_cost_inputs(sym, pos)
            c0, c1, c2, c3, c4 = calc_fees(val, sig, amt, True, op)
            f_tot = c0 + c1 + c2 + c3 + c4
            if f_tot > val + sleeve["cash"]:
                stats["unaffordable_fee_orders"] += 1
                continue

            sleeve["cash"] = float(sleeve["cash"] + val - f_tot)
            turnover += val
            sells += 1
            stats["trades"] += 1
            dc_comm += c0
            dc_min += c1
            dc_stamp += c2
            dc_spread += c3
            dc_imp += c4

            if record:
                events.append(
                    dict(
                        event="sell",
                        date=date,
                        symbol=str(symbols[sym]),
                        sym_id=int(sym),
                        cohort=0,
                        trade_id=pos["id"],
                        entry_date=pos["entry_date"],
                        signal_date=pos["signal_date"],
                        entry_idx=pos["entry_idx"],
                        exit_idx=i,
                        planned_exit=pos["planned_exit"],
                        due_at_exit=pos["due"],
                        entry_adj_price=pos["entry_adj_price"],
                        exit_adj_price=op * fac,
                        limit_raw=np.nan,
                        tp_sigma=pos["tp_sigma"],
                        h_at_tp=0,
                        entry_value=pos["value"],
                        exit_value=val,
                        gross_return=(val / pos["value"] - 1.0) if pos["value"] > 0 else 0.0,
                        gross_pnl=val - pos["value"],
                        cash_flow=val - f_tot,
                        fee=f_tot,
                        qty_adjusted=qty_to_sell,
                        entry_factor=pos["entry_factor"],
                        exit_factor=fac,
                        reason="scheduled",
                        commission=c0,
                        minimum_premium=c1,
                        stamp=c2,
                        spread=c3,
                        impact=c4,
                    )
                )
            del sleeve["pos"][sym]

        # ------------------------------------------------------------------
        # 2. OPEN SCHEDULED BUYS (identical to decision_v3.py buffer mode, e_t===1)
        # ------------------------------------------------------------------
        if review and ranking:
            effective_n = min(policy.n, len(ranking))
            candidates = ranking[:effective_n]
            slots = max(0, effective_n - len(sleeve["pos"]))
            budget = max(0.0, float(sleeve["cash"]))
            ticket = budget / max(slots, 1)
            for sym in candidates:
                if sym in sleeve["pos"] or len(sleeve["pos"]) >= policy.n:
                    continue
                op = float(open_arr[i, sym])
                fac = float(factor_arr[i, sym])
                if not math.isfinite(op) or not math.isfinite(fac) or float(amount_arr[i, sym]) <= 0.0:
                    continue
                oneprice = float(high_arr[i, sym]) == float(low_arr[i, sym])
                upper = at_limit(str(symbols[sym]), date, op, float(ref_arr[i, sym]), True, policy.limit_mode)
                if policy.buy_blocks and (
                    ((oneprice or policy.block_opening_limit) and upper) or suspect_arr[i, sym] == 1
                ):
                    stats["blocked_buy"] += 1
                    continue

                sig, amt = get_cost_inputs(sym, None)
                avail = min(ticket, float(sleeve["cash"]))
                val = calc_buy_value(avail, sig, amt, op)
                if policy.lots:
                    raw_qty, val = _lot_round_buy(val, op, str(symbols[sym]))
                    if raw_qty == 0:
                        stats["small_lot_buy_orders"] += 1
                        continue
                if val <= 0.0:
                    continue

                c0, c1, c2, c3, c4 = calc_fees(val, sig, amt, False, op)
                f_tot = c0 + c1 + c2 + c3 + c4
                if val + f_tot > sleeve["cash"] + 1e-7:
                    stats["unaffordable_fee_orders"] += 1
                    continue

                sleeve["cash"] = max(0.0, float(sleeve["cash"] - val - f_tot))
                next_id += 1
                turnover += val
                buys += 1
                stats["trades"] += 1
                add_qty = float(val / (op * fac))
                tp_sig = float(sigma_mat[i, sym]) if sigma_mat is not None else np.nan
                if tp_active and (not math.isfinite(tp_sig) or tp_sig <= 0.0):
                    stats["tp_missing_sigma"] += 1

                pos = dict(
                    id=next_id,
                    qty=add_qty,
                    due=i + policy.h,
                    planned_exit=i + policy.h,
                    value=val,
                    sigma=sig,
                    amount=amt,
                    entry_date=date,
                    signal_date=prior,
                    entry_idx=i,
                    entry_factor=fac,
                    entry_adj_price=op * fac,
                    tp_sigma=tp_sig,
                )
                sleeve["pos"][sym] = pos
                dc_comm += c0
                dc_min += c1
                dc_stamp += c2
                dc_spread += c3
                dc_imp += c4

                if record:
                    events.append(
                        dict(
                            event="buy",
                            date=date,
                            symbol=str(symbols[sym]),
                            sym_id=int(sym),
                            cohort=0,
                            trade_id=next_id,
                            entry_date=date,
                            signal_date=prior,
                            entry_idx=i,
                            exit_idx=-1,
                            planned_exit=i + policy.h,
                            due_at_exit=-1,
                            entry_adj_price=op * fac,
                            exit_adj_price=np.nan,
                            limit_raw=np.nan,
                            tp_sigma=tp_sig,
                            h_at_tp=0,
                            entry_value=val,
                            exit_value=np.nan,
                            gross_return=np.nan,
                            gross_pnl=np.nan,
                            cash_flow=-val - f_tot,
                            fee=f_tot,
                            qty_adjusted=add_qty,
                            entry_factor=fac,
                            exit_factor=np.nan,
                            reason="entry",
                            commission=c0,
                            minimum_premium=c1,
                            stamp=c2,
                            spread=c3,
                            impact=c4,
                        )
                    )

        # Open-cash identity check (strictly BEFORE intraday TP fills)
        open_after = float(sleeve["cash"]) + sum(
            p["qty"] * px_open(sym) for sym, p in sleeve["pos"].items()
        )
        open_fee = dc_comm + dc_min + dc_stamp + dc_spread + dc_imp
        open_identity = open_after - open_before + open_fee + writeoff
        max_open_identity = max(max_open_identity, abs(open_identity))
        assert abs(open_identity) < max(1e-6, abs(open_before) * 1e-10), (date, open_identity)

        # ------------------------------------------------------------------
        # 3. INTRADAY TAKE-PROFIT LIMIT SELLS (strictly T+1: i > entry_idx)
        # ------------------------------------------------------------------
        tp_day_fee = 0.0
        if tp_active and sleeve["pos"]:
            for sym in sorted(sleeve["pos"].keys()):
                pos = sleeve["pos"][sym]
                # T+1 enforcement & skip already-pending scheduled exits
                if i <= pos["entry_idx"] or pos.get("pending_exit", False):
                    continue
                sig_hat = pos["tp_sigma"]
                if not math.isfinite(sig_hat) or sig_hat <= 0.0:
                    continue
                fac = float(factor_arr[i, sym])
                if (
                    not math.isfinite(fac)
                    or fac <= 0.0
                    or float(amount_arr[i, sym]) <= 0.0
                    or suspect_arr[i, sym] == 1
                ):
                    continue

                h_val = (i - pos["entry_idx"]) if is_sqrt else 1
                l_adj = pos["entry_adj_price"] * (1.0 + tp_k * sig_hat * math.sqrt(h_val))
                l_raw = math.ceil(100.0 * (l_adj / fac) - 1e-12) / 100.0
                if not math.isfinite(l_raw) or l_raw <= 0.0:
                    continue

                # Statutory up-limit guard (PREREG §3.3)
                u_lim = float(up_limit_arr[i, sym])
                if math.isfinite(u_lim) and l_raw >= u_lim - 1e-9:
                    stats["tp_blocked_uplimit"] += 1
                    continue

                # Minute-bar fill check (PREREG §3.4; no interpolation)
                cap_val = float(cap_mat[i, sym])
                if not math.isfinite(cap_val):
                    stats["tp_missing_minute_bar"] += 1
                    continue
                if is_conservative:
                    filled = cap_val >= l_raw + 0.01 - 1e-9
                else:
                    filled = cap_val >= l_raw - 1e-9
                if not filled:
                    continue

                # Execute intraday take-profit sell at fixed limit price L_raw
                qty_to_sell = float(pos["qty"])
                val = qty_to_sell * l_raw * fac
                sig_c, amt_c = get_cost_inputs(sym, pos)
                c0, c1, c2, c3, c4 = calc_fees(val, sig_c, amt_c, True, l_raw)
                f_tot = c0 + c1 + c2 + c3 + c4
                if f_tot > val + sleeve["cash"]:
                    stats["unaffordable_fee_orders"] += 1
                    continue

                sleeve["cash"] = float(sleeve["cash"] + val - f_tot)
                turnover += val
                sells += 1
                tp_sells += 1
                stats["trades"] += 1
                stats["tp_fills"] += 1
                tp_day_fee += f_tot
                dc_comm += c0
                dc_min += c1
                dc_stamp += c2
                dc_spread += c3
                dc_imp += c4

                if record:
                    events.append(
                        dict(
                            event="sell",
                            date=date,
                            symbol=str(symbols[sym]),
                            sym_id=int(sym),
                            cohort=0,
                            trade_id=pos["id"],
                            entry_date=pos["entry_date"],
                            signal_date=pos["signal_date"],
                            entry_idx=pos["entry_idx"],
                            exit_idx=i,
                            planned_exit=pos["planned_exit"],
                            due_at_exit=pos["due"],
                            entry_adj_price=pos["entry_adj_price"],
                            exit_adj_price=l_raw * fac,
                            limit_raw=l_raw,
                            tp_sigma=sig_hat,
                            h_at_tp=int(h_val),
                            entry_value=pos["value"],
                            exit_value=val,
                            gross_return=(val / pos["value"] - 1.0) if pos["value"] > 0 else 0.0,
                            gross_pnl=val - pos["value"],
                            cash_flow=val - f_tot,
                            fee=f_tot,
                            qty_adjusted=qty_to_sell,
                            entry_factor=pos["entry_factor"],
                            exit_factor=fac,
                            reason="take_profit",
                            commission=c0,
                            minimum_premium=c1,
                            stamp=c2,
                            spread=c3,
                            impact=c4,
                        )
                    )
                del sleeve["pos"][sym]

        # ------------------------------------------------------------------
        # 4. END-OF-DAY COST FALLBACK UPDATES & MARK-TO-MARKET
        # ------------------------------------------------------------------
        valid_sigma = np.isfinite(vol20_arr[i])
        valid_amount = np.isfinite(size_arr[i])
        last_sigma[valid_sigma] = vol20_arr[i, valid_sigma]
        last_amount[valid_amount] = size_arr[i, valid_amount]

        rawclose = close_arr[i].astype(np.float64)
        factors = factor_arr[i].astype(np.float64)
        mark = rawclose * factors
        good = np.isfinite(mark)
        last[good] = mark[good]
        seen[good] = i

        cash = float(sleeve["cash"])
        equity_close = sum(p["qty"] * float(last[sym]) for sym, p in sleeve["pos"].items())
        nav = cash + equity_close
        assert cash >= -1e-8 and nav >= -1e-8, (date, cash, nav)

        total_fee = open_fee + tp_day_fee
        overnight = open_before - prev_nav
        intraday_gross = (nav + tp_day_fee) - open_after
        nav_err = nav - prev_nav - (overnight + intraday_gross - total_fee - writeoff)
        max_nav_identity = max(max_nav_identity, abs(nav_err))
        assert abs(nav_err) < max(1e-6, abs(prev_nav) * 1e-10), (date, nav_err)

        positions = len(sleeve["pos"])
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
                tp_sells=tp_sells,
                cost=total_fee,
                turnover_notional=turnover,
                writeoff=writeoff,
                overnight_pnl=overnight,
                intraday_pnl=intraday_gross,
                identity_error=open_identity,
                commission=dc_comm,
                minimum_premium=dc_min,
                stamp=dc_stamp,
                spread=dc_spread,
                impact=dc_imp,
            )
        )
        prev_nav = nav
        if i % 100 == 0:
            disk_check()

    # Terminal mark-to-market for exact asset-PnL closure
    for sym, pos in sleeve["pos"].items():
        val = pos["qty"] * float(last[sym])
        if record:
            events.append(
                dict(
                    event="terminal",
                    date=dates[-1],
                    symbol=str(symbols[sym]),
                    sym_id=int(sym),
                    cohort=0,
                    trade_id=pos["id"],
                    entry_date=pos["entry_date"],
                    signal_date=pos["signal_date"],
                    entry_idx=pos["entry_idx"],
                    exit_idx=n_dates - 1,
                    planned_exit=pos["planned_exit"],
                    due_at_exit=pos["due"],
                    entry_adj_price=pos["entry_adj_price"],
                    exit_adj_price=float(last[sym]),
                    limit_raw=np.nan,
                    tp_sigma=pos["tp_sigma"],
                    h_at_tp=0,
                    entry_value=pos["value"],
                    exit_value=val,
                    gross_return=(val / pos["value"] - 1.0) if pos["value"] > 0 else 0.0,
                    gross_pnl=val - pos["value"],
                    cash_flow=0.0,
                    fee=0.0,
                    qty_adjusted=pos["qty"],
                    entry_factor=pos["entry_factor"],
                    exit_factor=float(factor_arr[-1, sym]),
                    reason="terminal",
                    commission=0.0,
                    minimum_premium=0.0,
                    stamp=0.0,
                    spread=0.0,
                    impact=0.0,
                )
            )

    stats.update(
        max_cash_identity_error=float(max_open_identity),
        max_nav_identity_error=float(max_nav_identity),
        stale_symbols=len(stale_symbols),
        terminal_nav=float(prev_nav),
        terminal_cash=float(cash),
        final_positions=int(positions),
    )

    daily_df = pd.DataFrame(rows)
    trades_df = pd.DataFrame(events)
    if record and len(trades_df):
        trades_df["notional"] = np.where(
            trades_df.event.eq("buy"),
            trades_df.entry_value,
            np.where(trades_df.event.eq("sell"), trades_df.exit_value, 0.0),
        )
        asset_pnl = float(
            trades_df.loc[trades_df.event.isin(["sell", "writeoff", "terminal"]), "gross_pnl"].sum()
        )
        final_identity = prev_nav - (policy.capital + asset_pnl - float(trades_df.fee.sum()))
        assert abs(final_identity) < max(1e-5, abs(prev_nav) * 1e-9), final_identity
        stats["final_asset_pnl_identity_error"] = float(final_identity)

        closed = trades_df[trades_df.event.isin(["sell", "writeoff"])]
        stats["closed_trades"] = int(len(closed))
        stats["mean_holding_sessions"] = (
            float((closed.exit_idx - closed.entry_idx).mean()) if len(closed) else np.nan
        )

    return daily_df, trades_df, stats
