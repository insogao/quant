"""Thin wrappers around unmodified `decision_v3.run_ledger` + Null B generator.

Extracts presets from `l7/e/run_e.py` and Null B stratified fold permutation from
`l7/diag/shapley_nulls.py`, using benchmarked `POOL_WORKERS` defaults from `common/config.py`.
"""
from __future__ import annotations

import datetime as dt
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ..data.ext_build.cleaning import is_bse_expr
from ..dataset import disk_check
from ..decision import performance
from ..decision_v2 import COMPONENTS, at_limit, prepare_market
from ..decision_v3 import (
    PolicyV3,
    _lot_round_buy,
    compute_buy_value,
    compute_fees,
    run_ledger,
)
from ..l7.diag.shapley_nulls import build_fold_strata, make_null_b_permuted_pred
from ..l7.diag.waterfall import ledger_o2o_returns
from .config import (
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    POOL_WORKERS,
    V3_TRAIN_BETA_RANK,
    WORKER_POLARS_THREADS,
    recommended_pool_workers,
)

__all__ = [
    "COMPONENTS",
    "PRESETS",
    "PolicyV3",
    "LoserExitPolicy",
    "prepare_market",
    "make_policy",
    "run_preset",
    "run_loser_exit_ledger",
    "ledger_o2o_returns",
    "build_fold_strata",
    "build_wide_fold_strata",
    "make_null_b_permuted_pred",
    "run_null_b_ledgers",
    "run_null_b_wide_ledgers",
]

_BASE_POLICY_KWARGS: dict[str, Any] = dict(
    n=50,
    structure="single",
    buffer=True,
    costfree=False,
    buy_blocks=True,
    sell_blocks=True,
    stale_days=None,
    lots=True,
    capital=1e6,
    adjust_limit_reference=True,
    limit_mode="price_band",
    sort_sell_cashflows=True,
    last_known_cost_fallback=True,
    block_opening_limit=True,
    spread_mode="tick",
    exposure_band=0.20,
)

PRESETS: dict[str, dict[str, Any]] = {
    "V0": dict(h=5, execution_mode="buffer", buffer_mult=2.0),
    "V1": dict(h=5, execution_mode="buffer", buffer_mult=3.0),
    "V2": dict(h=5, execution_mode="gp", gp_trade_rate=0.3),
    "V3": dict(h=5, execution_mode="cost_threshold", score_to_return_slope=V3_TRAIN_BETA_RANK),
    "V4": dict(h=10, execution_mode="buffer", buffer_mult=2.0),
}


def make_policy(
    preset: str = "V4",
    *,
    structure: str | None = None,
    costfree: bool | None = None,
    buffer: bool | None = None,
    lots: bool | None = None,
    n: int | None = None,
    h: int | None = None,
    buy_blocks: bool | None = None,
    sell_blocks: bool | None = None,
    **overrides: Any,
) -> PolicyV3:
    """Build a `PolicyV3` from a named preset (`V0`..`V4`) with optional clean toggles."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset={preset!r}; expected one of {tuple(PRESETS)}")
    kw = {**_BASE_POLICY_KWARGS, **PRESETS[preset]}
    for k, v in (
        ("structure", structure),
        ("costfree", costfree),
        ("buffer", buffer),
        ("lots", lots),
        ("n", n),
        ("h", h),
        ("buy_blocks", buy_blocks),
        ("sell_blocks", sell_blocks),
    ):
        if v is not None:
            kw[k] = v
    kw.update(overrides)
    return PolicyV3(**kw)


def run_preset(
    preset: str,
    pred: pl.DataFrame,
    *,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]] | None = None,
    panel: pl.DataFrame | None = None,
    structure: str | None = None,
    costfree: bool = False,
    buffer: bool | None = None,
    lots: bool | None = None,
    ex_bse: bool = False,
    record: bool = False,
    exposure: Any = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
    **policy_overrides: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run unmodified `decision_v3.run_ledger` for a named preset (`V0`..`V4`)."""
    assert max_allowed_date <= MAX_ALLOWED_DATE, f"Forbidden max_allowed_date: {max_allowed_date}"
    p_df = pred.select("date", "symbol", "prediction")
    if ex_bse:
        p_df = p_df.filter(~is_bse_expr("symbol"))
    pol = make_policy(
        preset,
        structure=structure,
        costfree=costfree,
        buffer=buffer,
        lots=lots,
        **policy_overrides,
    )
    return run_ledger(
        panel if prepared is None else None,
        p_df,
        pol,
        prepared=prepared,
        record=record,
        exposure=exposure,
        max_allowed_date=max_allowed_date,
    )


# ---------------------------------------------------------------------------
# Parallel Null B Runner (reuses l7/diag persistence-preserving stratified folds)
# ---------------------------------------------------------------------------

_NB_CTX: dict[str, Any] = {}


def _nb_init(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _NB_CTX.clear()
    _NB_CTX.update(payload)


def _nb_worker(args: tuple[int, int]) -> dict[str, Any]:
    rep_id, seed_rep = args
    rng = np.random.default_rng(seed_rep)
    p_perm = make_null_b_permuted_pred(_NB_CTX["pred"], _NB_CTX["strata"], rng)
    pol = _NB_CTX["policy"]
    d, _, st = run_ledger(
        None,
        p_perm,
        pol,
        prepared=_NB_CTX["prepared"],
        record=False,
        max_allowed_date=_NB_CTX["max_date"],
    )
    ret = d["return_"].to_numpy(dtype=np.float64)
    prev_nav = d["nav"].shift(1, fill_value=float(pol.capital)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * d["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean() * 252.0)
    tot_not = float(d["turnover_notional"].sum())
    wt_rt_bps = float(2.0 * d["cost"].sum() / tot_not * 1e4) if tot_not > 0 else np.nan
    perf = performance(ret)
    return {
        "rep": rep_id,
        "return_": ret.astype(np.float32),
        "annual_return": float(perf["annual_return"]),
        "sharpe": float(perf["sharpe"]),
        "max_drawdown": float(perf["max_drawdown"]),
        "annual_turnover": ann_to,
        "weighted_rt_bps": wt_rt_bps,
        "buffer_retentions": int(st.get("buffer_retentions", 0)),
    }


def run_null_b_ledgers(
    pred: pl.DataFrame,
    panel_for_strata: pl.DataFrame,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    *,
    preset: str = "V4",
    costfree: bool = False,
    n_reps: int = 100,
    seed: int = 2026120402,
    n_workers: int | None = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
    **policy_overrides: Any,
) -> dict[str, Any]:
    """Run `n_reps` persistence-preserving stratified Null B ledger replicates in parallel.

    Defaults to benchmarked `recommended_pool_workers(max_workers=POOL_WORKERS)` (8 on 7945HX).
    """
    assert max_allowed_date <= MAX_ALLOWED_DATE
    strata = build_fold_strata(pred, panel_for_strata)
    pol = make_policy(preset, costfree=costfree, **policy_overrides)
    workers = recommended_pool_workers(max_workers=POOL_WORKERS) if n_workers is None else int(n_workers)
    payload = {
        "pred": pred.select("date", "symbol", "prediction"),
        "strata": strata,
        "prepared": prepared,
        "policy": pol,
        "max_date": max_allowed_date,
    }
    tasks = [(r, seed + r * 10007) for r in range(n_reps)]
    if workers > 1 and n_reps > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_nb_init, initargs=(payload,)) as ex:
            reps = list(ex.map(_nb_worker, tasks))
    else:
        _nb_init(payload)
        reps = [_nb_worker(t) for t in tasks]

    ret_mat = np.vstack([r["return_"].astype(np.float64) for r in reps])
    df_meta = pd.DataFrame([{k: v for k, v in r.items() if k != "return_"} for r in reps])
    return {
        "preset": preset,
        "costfree": costfree,
        "n_reps": n_reps,
        "seed": seed,
        "workers": workers,
        "policy": asdict(pol),
        "returns_matrix": ret_mat,
        "summary_df": df_meta,
    }


# ---------------------------------------------------------------------------
# Wide-hold Loser-Exit Ledger Wrapper (L7 Module B, without editing decision_v3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LoserExitPolicy:
    """Configuration for wide-hold percentile loser-exit ledger (Module B).

    When configured with `m=50, h=5, exit_mode='buffer', buffer_mult=2.0,
    backfill_past_m=False, sizing_mode='cash_div_slots', capital=1e6`, reproduces
    `decision_v3.run_ledger` V0 bit-for-bit.
    """

    m: int = 100
    h: int = 5
    exit_mode: str = "percentile"          # 'percentile', 'buffer', 'no_exit'
    exit_q: float = 0.30                   # Sell when rank > (1 - exit_q) * N_scored_today
    buffer_mult: float = 2.0               # Used only when exit_mode == 'buffer'
    backfill_past_m: bool = True           # Scan past rank M skipping held/blocked/lot-unbuyable
    sizing_mode: str = "equal_weight"      # 'equal_weight' (NAV_open / M) or 'cash_div_slots' (V0)
    sizing_denom: int | None = None        # Optional fixed denominator (e.g. 200 -> NAV_open/200 cash-scaled)
    no_exit_halt_days: int = 60            # Used only when exit_mode == 'no_exit'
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
    spread_mode: str = "tick"


def run_loser_exit_ledger(
    panel: pl.DataFrame | None,
    pred: pl.DataFrame | None,
    policy: LoserExitPolicy = LoserExitPolicy(),
    *,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]] | None = None,
    precomputed_signals: dict[pd.Timestamp, list[int]] | None = None,
    record: bool = False,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
    random_exit_counts: dict[pd.Timestamp, int] | None = None,
    random_exit_rng: np.random.Generator | None = None,
    random_entry_rng: np.random.Generator | None = None,
    collect_review_log: bool = False,
    m_by_date: dict[pd.Timestamp, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run wide-hold percentile loser-exit ledger reusing exact `decision_v3` cost/lot/limit mechanics.

    Does NOT modify `decision_v3.py`. Enforces identical open-cash, daily NAV decomposition, and
    terminal asset-PnL closure assertions.
    """
    assert max_allowed_date <= MAX_ALLOWED_DATE, f"Forbidden max_allowed_date: {max_allowed_date}"
    if policy.exit_mode not in ("percentile", "buffer", "no_exit"):
        raise ValueError(f"Unknown exit_mode={policy.exit_mode!r}")
    if policy.sizing_mode not in ("equal_weight", "cash_div_slots"):
        raise ValueError(f"Unknown sizing_mode={policy.sizing_mode!r}")
    if policy.exit_mode == "percentile" and not (0.0 < policy.exit_q < 1.0):
        raise ValueError(f"exit_q must be in (0, 1), got {policy.exit_q}")

    dates, sid, a = prepared if prepared is not None else prepare_market(panel)
    max_ts = pd.Timestamp(max_allowed_date)
    assert dates.max() <= max_ts, f"Market dates exceed max_allowed_date: {dates.max()} > {max_ts}"
    symbols = np.array(list(sid))

    if precomputed_signals is not None:
        signals = precomputed_signals
        assert max(signals) <= max_ts, f"Precomputed signal dates exceed max_allowed_date: {max(signals)} > {max_ts}"
    else:
        assert pred is not None, "Either pred or precomputed_signals must be provided"
        pred_max = pred["date"].max()
        assert pred_max is None or pd.Timestamp(pred_max) <= max_ts, (
            f"Prediction dates exceed max_allowed_date: {pred_max} > {max_ts}"
        )
        signals = {}
        for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
            z_sorted = z.sort(["prediction", "symbol"], descending=[True, False])
            ts = pd.Timestamp(z_sorted["date"][0])
            signals[ts] = [sid[s] for s in z_sorted["symbol"].to_list()]
    if not signals:
        return pd.DataFrame(), pd.DataFrame(), {}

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
        halted_60d_exits=0,
        stale_positions=0,
        stale_loss=0.0,
        trades=0,
    )
    stale_symbols: set[int] = set()
    max_identity = 0.0
    m_map: dict[pd.Timestamp, int] | None = (
        {pd.Timestamp(k).normalize(): int(v) for k, v in m_by_date.items()}
        if m_by_date is not None
        else None
    )
    prev_target_m: int | None = None
    cur_target_m: int = int(policy.m)
    has_ever_switched: bool = False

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

        def execute_sell(symbol: int, sell_reason: str = "scheduled") -> tuple[bool, float]:
            nonlocal turnover, sells, writeoff, day_min_fee_orders
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            tradable = np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0
            if not tradable:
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
                                cohort=0,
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
                pos["pending_exit"] = True
                stats["blocked_sell"] += 1
                return False, 0.0

            qty_to_sell = float(pos["qty"])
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
                        cohort=0,
                        trade_id=pos["id"],
                        entry_date=pos["entry_date"],
                        signal_date=pos["signal_date"],
                        entry_idx=pos["entry_idx"],
                        exit_idx=i,
                        planned_exit=pos["planned_exit"],
                        entry_value=float(pos["value"]),
                        exit_value=value,
                        gross_return=(value / float(pos["value"]) - 1.0) if pos["value"] > 0 else 0.0,
                        gross_pnl=value - float(pos["value"]),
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
            del sleeve["pos"][symbol]
            return True, value

        def execute_buy(symbol: int, ticket_budget: float, buy_reason: str = "entry") -> tuple[bool, float]:
            nonlocal next_id, turnover, buys, day_lot_skips, day_min_fee_orders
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
                                cohort=0,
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
                    day_lot_skips += 1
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
            )
            for key in COMPONENTS:
                daycost[key] += cost[key]
            if record:
                events.append(
                    dict(
                        event="buy",
                        date=date,
                        symbol=str(symbols[symbol]),
                        cohort=0,
                        trade_id=next_id,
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

        def execute_partial_sell(symbol: int, trim_value: float) -> tuple[bool, float]:
            nonlocal turnover, sells, day_min_fee_orders
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return False, 0.0
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), False, policy.limit_mode))
                or a["suspect_action"][i, symbol] == 1
            ):
                stats["blocked_sell"] += 1
                return False, 0.0

            cur_val = float(pos["qty"]) * op * factor
            if trim_value <= 0.0 or cur_val <= 0.0:
                return False, 0.0
            if policy.lots:
                sym_s = str(symbols[symbol])
                min_keep_raw = 200 if sym_s.startswith(("688", "689")) else 100
                cur_raw = float(pos["qty"]) * factor
                max_sell_raw = math.floor(max(0.0, cur_raw - min_keep_raw) / 100.0) * 100
                sell_raw = min(max_sell_raw, math.floor(trim_value / op / 100.0) * 100)
                if sell_raw <= 0:
                    return False, 0.0
                sell_qty = float(sell_raw) / factor
                value = float(sell_raw) * op
            else:
                sell_frac = min(0.95, trim_value / cur_val)
                sell_qty = float(pos["qty"]) * sell_frac
                value = sell_qty * op * factor

            if sell_qty <= 0.0 or sell_qty >= float(pos["qty"]) * (1.0 - 1e-12):
                return False, 0.0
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

            frac_sold = sell_qty / float(pos["qty"])
            basis_sold = float(pos["value"]) * frac_sold
            pos["qty"] = float(pos["qty"] - sell_qty)
            pos["value"] = float(pos["value"] - basis_sold)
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
                        cohort=0,
                        trade_id=pos["id"],
                        entry_date=pos["entry_date"],
                        signal_date=pos["signal_date"],
                        entry_idx=pos["entry_idx"],
                        exit_idx=i,
                        planned_exit=pos["planned_exit"],
                        entry_value=basis_sold,
                        exit_value=value,
                        gross_return=(value / basis_sold - 1.0) if basis_sold > 0 else 0.0,
                        gross_pnl=value - basis_sold,
                        cash_flow=value - fee,
                        fee=fee,
                        sigma=sigma,
                        adv=amount,
                        participation=value / max(amount, 1.0),
                        qty_adjusted=sell_qty,
                        entry_factor=pos["entry_factor"],
                        exit_factor=factor,
                        reason="rebal_trim",
                        **cost,
                    )
                )
            return True, value

        def execute_topup_buy(symbol: int, add_budget: float) -> tuple[bool, float]:
            nonlocal turnover, buys, day_lot_skips, day_min_fee_orders
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return False, 0.0
            blocked, reason = is_buy_blocked(symbol)
            if blocked:
                if reason is not None:
                    stats["blocked_buy"] += 1
                return False, 0.0

            sigma, amount = get_cost_inputs(symbol, pos)
            avail = min(float(add_budget), float(sleeve["cash"]))
            value = compute_buy_value(avail, sigma, amount, policy.costfree, op, policy.spread_mode)
            if policy.lots:
                raw_qty, value = _lot_round_buy(value, op, str(symbols[symbol]))
                if raw_qty == 0:
                    stats["small_lot_buy_orders"] += 1
                    day_lot_skips += 1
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
            add_qty = float(value / (op * factor))
            pos["qty"] = float(pos["qty"] + add_qty)
            pos["value"] = float(pos["value"] + value)
            turnover += value
            buys += 1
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
                        event="buy",
                        date=date,
                        symbol=str(symbols[symbol]),
                        cohort=0,
                        trade_id=pos["id"],
                        entry_date=date,
                        signal_date=prior,
                        entry_idx=i,
                        exit_idx=-1,
                        planned_exit=pos["planned_exit"],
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
                        reason="rebal_topup",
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

        open_before = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        review = i > first and (i - first - 1) % policy.h == 0 and bool(ranking)
        if review and m_map is not None and prior is not None:
            cur_target_m = int(m_map.get(prior.normalize(), int(policy.m)))
        m_changed = False
        m_grew = False
        m_shrank = False
        if review:
            if prev_target_m is not None and cur_target_m != prev_target_m:
                m_changed = True
                m_grew = cur_target_m > prev_target_m
                m_shrank = cur_target_m < prev_target_m
                has_ever_switched = True

        # ------------------------------------------------------------------
        # 1. EXITS
        # ------------------------------------------------------------------
        if policy.exit_mode == "buffer":
            # Exact decision_v3.py V0 buffer execution path
            buf_limit = int(round(policy.buffer_mult * policy.m))
            inventory = [
                item
                for item in sleeve["pos"].items()
                if review or item[1].get("pending_exit", False)
            ]
            if policy.sort_sell_cashflows and not policy.costfree:
                inventory.sort(key=cash_release_key, reverse=True)
            for symbol, pos in inventory:
                if i < pos["due"]:
                    continue
                if review and not pos.get("pending_exit", False) and ranks.get(symbol, 10**9) <= buf_limit:
                    pos["due"] = i + policy.h
                    stats["buffer_retentions"] += 1
                    continue
                pos["pending_exit"] = True
                execute_sell(symbol, sell_reason="scheduled")

        elif policy.exit_mode == "percentile":
            # (a) Daily retry of pre-existing pending_exit positions
            pending_items = [item for item in sleeve["pos"].items() if item[1].get("pending_exit", False)]
            if policy.sort_sell_cashflows and not policy.costfree:
                pending_items.sort(key=cash_release_key, reverse=True)
            for symbol, pos in pending_items:
                if i < pos["due"]:
                    continue
                execute_sell(symbol, sell_reason="pending_retry")

            # (b) On review days, evaluate bottom-q percentile loser exit (or random-exit control)
            if review:
                eligible_items = [
                    (sym, pos)
                    for sym, pos in sleeve["pos"].items()
                    if not pos.get("pending_exit", False) and i >= pos["due"]
                ]
                selected_exits: list[tuple[int, dict[str, Any]]] = []
                retained_syms: list[int] = []

                if random_exit_counts is not None:
                    assert random_exit_rng is not None, "random_exit_rng required with random_exit_counts"
                    k_target = int(random_exit_counts.get(date.normalize(), 0))
                    eligible_items.sort(key=lambda item: item[0])
                    if k_target > 0 and eligible_items:
                        k_draw = min(k_target, len(eligible_items))
                        chosen_idx = set(random_exit_rng.choice(len(eligible_items), size=k_draw, replace=False).tolist())
                    else:
                        chosen_idx = set()
                    for idx_e, (sym, pos) in enumerate(eligible_items):
                        if idx_e in chosen_idx:
                            selected_exits.append((sym, pos))
                        else:
                            pos["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                            retained_syms.append(sym)
                else:
                    n_scored = len(ranking)
                    rank_cut = (1.0 - policy.exit_q) * n_scored
                    for sym, pos in eligible_items:
                        r_val = ranks.get(sym, None)
                        if r_val is None or r_val > rank_cut:
                            selected_exits.append((sym, pos))
                        else:
                            pos["due"] = i + policy.h
                            stats["buffer_retentions"] += 1
                            retained_syms.append(sym)

                if collect_review_log:
                    review_log.append(
                        {
                            "date": date,
                            "signal_date": prior,
                            "n_scored": len(ranking),
                            "n_eligible_held": len(eligible_items),
                            "n_selected_exits": len(selected_exits),
                            "exited_symbols": [str(symbols[s]) for s, _ in selected_exits],
                            "retained_symbols": [str(symbols[s]) for s in retained_syms],
                            "held_symbols_before": [str(symbols[s]) for s in sleeve["pos"]],
                        }
                    )

                if policy.sort_sell_cashflows and not policy.costfree:
                    selected_exits.sort(key=cash_release_key, reverse=True)
                for sym, pos in selected_exits:
                    pos["pending_exit"] = True
                    execute_sell(sym, sell_reason="loser_exit" if random_exit_counts is None else "random_exit")

                # (c) Dynamic M_t shrink trim: if still holding > M_t, sell lowest-scored held names first
                if m_map is not None:
                    eff_m_now = min(cur_target_m, len(ranking))
                    n_excess = len(sleeve["pos"]) - eff_m_now
                    if n_excess > 0:
                        rem_items = [
                            (sym, pos)
                            for sym, pos in sleeve["pos"].items()
                            if not pos.get("pending_exit", False)
                        ]
                        # Worst-scored first (unranked -> 10**9, highest rank number = lowest score)
                        rem_items.sort(key=lambda item: (-ranks.get(item[0], 10**9), item[0]))
                        to_trim = rem_items[:n_excess]
                        if policy.sort_sell_cashflows and not policy.costfree:
                            to_trim.sort(key=cash_release_key, reverse=True)
                        for sym, pos in to_trim:
                            pos["pending_exit"] = True
                            execute_sell(sym, sell_reason="shrink_trim")

        elif policy.exit_mode == "no_exit":
            # Refresh ONLY names halted/delisted >= no_exit_halt_days (default 60 sessions)
            to_check = list(sleeve["pos"].items())
            if policy.sort_sell_cashflows and not policy.costfree:
                to_check.sort(key=cash_release_key, reverse=True)
            for sym, pos in to_check:
                is_long_halted = (i - int(seen[sym])) >= policy.no_exit_halt_days
                if pos.get("pending_exit", False) or is_long_halted:
                    if not pos.get("pending_exit", False):
                        stats["halted_60d_exits"] += 1
                    pos["pending_exit"] = True
                    execute_sell(sym, sell_reason="halted_60d_exit")

        # ------------------------------------------------------------------
        # 2. BUYS / BACKFILL (and dynamic M_t mode-a rebalance when M_t shifts)
        # ------------------------------------------------------------------
        if review and ranking:
            effective_m = min(cur_target_m, len(ranking))
            if policy.sizing_mode == "equal_weight" and policy.sizing_denom is None and m_grew and sleeve["pos"]:
                # Mode (a) growth: partially trim overweight surviving names toward NAV_open / M_t to free cash
                eq_op_pre = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                nav_op_pre = sleeve["cash"] + eq_op_pre
                tgt_pre = nav_op_pre / max(effective_m, 1)
                trim_cands = [
                    (sym, pos, pos["qty"] * px(sym, "open") - tgt_pre)
                    for sym, pos in sleeve["pos"].items()
                    if not pos.get("pending_exit", False)
                ]
                trim_cands = [c for c in trim_cands if c[2] > max(500.0, 0.10 * tgt_pre)]
                trim_cands.sort(key=lambda c: -c[2])
                for sym, _, excess_v in trim_cands:
                    execute_partial_sell(sym, excess_v)

            slots = max(0, effective_m - len(sleeve["pos"]))
            if slots > 0 and sleeve["cash"] > 1e-6:
                if random_entry_rng is not None:
                    perm_idx = random_entry_rng.permutation(len(ranking))
                    entry_ranking = [ranking[idx_p] for idx_p in perm_idx]
                else:
                    entry_ranking = ranking
                candidates = entry_ranking if policy.backfill_past_m else entry_ranking[:effective_m]

                if policy.sizing_mode == "cash_div_slots":
                    budget = max(0.0, float(sleeve["cash"]))
                    ticket = budget / max(slots, 1)
                    for sym in candidates:
                        if sym in sleeve["pos"] or len(sleeve["pos"]) >= cur_target_m:
                            continue
                        execute_buy(sym, min(ticket, float(sleeve["cash"])), buy_reason="entry")
                else:
                    # Equal-weight target sizing on entry: NAV_open / denom
                    equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                    nav_open = sleeve["cash"] + equity_open
                    denom = int(policy.sizing_denom) if policy.sizing_denom is not None else max(effective_m, 1)
                    target_per_name = nav_open / max(denom, 1)
                    for sym in candidates:
                        if len(sleeve["pos"]) >= effective_m or sleeve["cash"] <= 1.0:
                            break
                        if sym in sleeve["pos"]:
                            continue
                        alloc = min(target_per_name, float(sleeve["cash"]))
                        execute_buy(sym, alloc, buy_reason="entry")

            if (
                policy.sizing_mode == "equal_weight"
                and policy.sizing_denom is None
                and m_map is not None
                and sleeve["pos"]
            ):
                eq_op_post = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                nav_op_post = sleeve["cash"] + eq_op_post
                tgt_post = nav_op_post / max(effective_m, 1)
                if m_shrank or (has_ever_switched and sleeve["cash"] > 1.5 * tgt_post):
                    # Mode (a) shrink / leftover cash sweep: top up underweight held names (best-scored first)
                    top_cands = [
                        (sym, pos, tgt_post - pos["qty"] * px(sym, "open"))
                        for sym, pos in sleeve["pos"].items()
                        if not pos.get("pending_exit", False)
                    ]
                    top_cands = [c for c in top_cands if c[2] > max(500.0, 0.10 * tgt_post)]
                    top_cands.sort(key=lambda c: (ranks.get(c[0], 10**9), c[0]))
                    for sym, _, deficit_v in top_cands:
                        if sleeve["cash"] <= 1.0:
                            break
                        execute_topup_buy(sym, min(deficit_v, float(sleeve["cash"])))

            prev_target_m = cur_target_m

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
                target_m=cur_target_m,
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

    # Terminal mark-to-market events for exact asset-PnL closure
    for symbol, pos in sleeve["pos"].items():
        value = pos["qty"] * float(last[symbol])
        if record:
            events.append(
                dict(
                    event="terminal",
                    date=dates[-1],
                    symbol=str(symbols[symbol]),
                    cohort=0,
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

    daily_df = pd.DataFrame(rows)
    total_fee = float(daily_df["cost"].sum()) if len(daily_df) else 0.0
    total_min_prem = float(daily_df["minimum_premium"].sum()) if len(daily_df) else 0.0
    total_notional = float(daily_df["turnover_notional"].sum()) if len(daily_df) else 0.0
    prev_navs = daily_df["nav"].shift(1, fill_value=float(policy.capital)).to_numpy(dtype=np.float64) if len(daily_df) else np.array([])
    ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * 252.0) if len(daily_df) else 0.0
    wt_rt_bps = float(2.0 * total_fee / total_notional * 1e4) if total_notional > 0 else np.nan

    stats.update(
        max_cash_identity_error=float(max_identity),
        stale_symbols=len(stale_symbols),
        terminal_nav=float(prev_nav),
        terminal_cash=float(cash) if len(daily_df) else float(policy.capital),
        final_positions=int(len(sleeve["pos"])),
        mean_positions=float(daily_df["positions"].mean()) if len(daily_df) else 0.0,
        mean_cash_frac=float(daily_df["cash_frac"].mean()) if len(daily_df) else 0.0,
        mean_effective_n=float(daily_df["effective_n"].mean()) if len(daily_df) else 0.0,
        mean_max_weight=float(daily_df["max_weight"].mean()) if len(daily_df) else 0.0,
        max_max_weight=float(daily_df["max_weight"].max()) if len(daily_df) else 0.0,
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

    trades = pd.DataFrame(events)
    if record and len(trades):
        asset_pnl = float(trades.loc[trades.event.isin(["sell", "writeoff", "terminal"]), "gross_pnl"].sum())
        final_identity = prev_nav - (policy.capital + asset_pnl - float(trades.fee.sum()))
        assert abs(final_identity) < max(1e-5, abs(prev_nav) * 1e-9), final_identity
        stats["final_asset_pnl_identity_error"] = float(final_identity)

    return daily_df, trades, stats


def build_wide_fold_strata(
    pred: pl.DataFrame,
    panel_full: pl.DataFrame,
) -> dict[int, dict[tuple[str, int, int], list[str]]]:
    """Compute modal `(board, size_group, price_bucket)` strata per fold year (2022–2024) for Null B-wide.

    `price_bucket`: `0` (`close < 5`), `1` (`5 <= close < 50`), `2` (`close >= 50`), so high-price
    stocks subject to 100/200-share lot skips stay matched with peers of similar lot-skip friction.
    """
    p_meta = (
        panel_full.filter(pl.col("date") >= pl.lit(dt.date(2022, 1, 1)))
        .with_columns(
            pl.col("date").dt.year().alias("year"),
            pl.when(pl.col("close") < 5.0)
            .then(pl.lit(0, dtype=pl.Int32))
            .when(pl.col("close") >= 50.0)
            .then(pl.lit(2, dtype=pl.Int32))
            .otherwise(pl.lit(1, dtype=pl.Int32))
            .alias("px_bucket"),
        )
        .select("year", "symbol", "board", "size_group", "px_bucket")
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
            pl.col("px_bucket").drop_nulls().mode().first().alias("px_bucket"),
        )
        .with_columns(
            pl.col("board").fill_null("main"),
            pl.col("size_group").fill_null(0).cast(pl.Int32),
            pl.col("px_bucket").fill_null(1).cast(pl.Int32),
        )
    )
    strata_by_yr: dict[int, dict[tuple[str, int, int], list[str]]] = {}
    for yr in (2022, 2023, 2024):
        sub = modal.filter(pl.col("year") == yr)
        buckets: dict[tuple[str, int, int], list[str]] = {}
        for row in sub.iter_rows(named=True):
            key = (str(row["board"]), int(row["size_group"]), int(row["px_bucket"]))
            buckets.setdefault(key, []).append(str(row["symbol"]))
        merged: dict[tuple[str, int, int], list[str]] = {}
        for (b, sg, pb), syms in buckets.items():
            if len(syms) < 5:
                merged.setdefault((b, sg, -1), []).extend(syms)
            else:
                merged.setdefault((b, sg, pb), []).extend(syms)
        final_b: dict[tuple[str, int, int], list[str]] = {}
        for (b, sg, pb), syms in merged.items():
            if len(syms) < 3:
                final_b.setdefault((b, -1, -1), []).extend(syms)
            else:
                final_b.setdefault((b, sg, pb), []).extend(syms)
        for k in final_b:
            final_b[k].sort()
        strata_by_yr[yr] = final_b
    return strata_by_yr


_NBW_CTX: dict[str, Any] = {}


def _nbw_init(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _NBW_CTX.clear()
    _NBW_CTX.update(payload)


def _nbw_worker(args: tuple[int, int]) -> dict[str, Any]:
    rep_id, seed_rep = args
    rng = np.random.default_rng(seed_rep)
    p_perm = make_null_b_permuted_pred(_NBW_CTX["pred"], _NBW_CTX["strata"], rng)
    pol: LoserExitPolicy = _NBW_CTX["policy"]
    d, _, st = run_loser_exit_ledger(
        None,
        p_perm,
        pol,
        prepared=_NBW_CTX["prepared"],
        record=False,
        max_allowed_date=_NBW_CTX["max_date"],
    )
    ret_c2c = d["return_"].to_numpy(dtype=np.float64)
    ret_o2o = ledger_o2o_returns(d)
    perf = performance(ret_c2c)
    return {
        "rep": rep_id,
        "return_": ret_c2c.astype(np.float32),
        "return_o2o": ret_o2o.astype(np.float32),
        "annual_return": float(perf["annual_return"]),
        "sharpe": float(perf["sharpe"]),
        "max_drawdown": float(perf["max_drawdown"]),
        "annual_turnover": float(st["annual_turnover"]),
        "weighted_rt_bps": float(st["weighted_rt_bps"]),
        "small_lot_buy_orders": int(st["small_lot_buy_orders"]),
        "mean_cash_frac": float(st["mean_cash_frac"]),
    }


def run_null_b_wide_ledgers(
    pred: pl.DataFrame,
    panel_for_strata: pl.DataFrame,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    policy: LoserExitPolicy,
    *,
    n_reps: int = 200,
    seed: int = 2026120420,
    n_workers: int | None = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
) -> dict[str, Any]:
    """Run `n_reps` Null B-wide (with `price >= 50` stratum) replicates through `run_loser_exit_ledger`."""
    assert max_allowed_date <= MAX_ALLOWED_DATE
    strata = build_wide_fold_strata(pred, panel_for_strata)
    workers = recommended_pool_workers(max_workers=POOL_WORKERS) if n_workers is None else int(n_workers)
    payload = {
        "pred": pred.select("date", "symbol", "prediction"),
        "strata": strata,
        "prepared": prepared,
        "policy": policy,
        "max_date": max_allowed_date,
    }
    tasks = [(r, seed + r * 10007) for r in range(n_reps)]
    if workers > 1 and n_reps > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_nbw_init, initargs=(payload,)) as ex:
            reps = list(ex.map(_nbw_worker, tasks))
    else:
        _nbw_init(payload)
        reps = [_nbw_worker(t) for t in tasks]

    ret_mat = np.vstack([r["return_"].astype(np.float64) for r in reps])
    ret_o2o_mat = np.vstack([r["return_o2o"].astype(np.float64) for r in reps])
    df_meta = pd.DataFrame([{k: v for k, v in r.items() if k not in ("return_", "return_o2o")} for r in reps])
    return {
        "n_reps": n_reps,
        "seed": seed,
        "workers": workers,
        "policy": asdict(policy),
        "returns_matrix": ret_mat,
        "returns_o2o_matrix": ret_o2o_mat,
        "summary_df": df_meta,
    }
