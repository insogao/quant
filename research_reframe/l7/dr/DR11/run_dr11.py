"""DR11: Long-Only Drawdown Reduction (No Futures Permission).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR11\\PREREG.md`.
- Strictly <= 2024-12-31 (`assert_max_date_le_2024`), zero interpolation, fixed 242-day annualisation.
- Descriptive / candidate-only (`2022–2024` is already spent).
- Three long-only alternatives tested vs Primary B:
  (a) Liquidity-balanced B:
      - `B_LiqBal`: M/3 slots per causal liquidity tercile `sg0/sg1/sg2` (33/33/34), within-tercile backfill.
      - `B_Cap50`: cap `sg0` slots at 50% (`sg0 <= 50`).
  (b) B + CB sleeve (`l7/cbx` C1_POS CB top-10 H5 book at 4 bp per side):
      - Overall & B-worst-10%-day correlation diagnostics.
      - Expanding-window monthly walk-forward optimiser (`>= 120` prior trading days, strictly `<= t-1`):
        (i) Maximise log-growth (`WF_B_CB_MaxLogG`)
        (ii) Minimise CDaR95 (`WF_B_CB_MinCDaR95`)
      - Reference points only: `100/0` and `50/50`.
      - Controls (`B = 50` replicates each): same walk-forward optimiser on random CB sleeves
        (`RandCB_TopQ_Liq`, `RandCB_All`, `RandCB_TopQ_C1`).
  (c) Constant cash fraction chosen walk-forward to maximise log-growth (`WF_ConstCash_MaxLogG`).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_open_based_sg0_and_ew,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import (
    COMPONENTS,
    LoserExitPolicy,
    prepare_market,
    run_loser_exit_ledger,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    get_lens_masks,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import paired_stationary_bootstrap_mean_diff
from research_reframe.dataset import disk_check
from research_reframe.decision_v2 import at_limit
from research_reframe.decision_v3 import _lot_round_buy, compute_buy_value, compute_fees
from research_reframe.l7.cbx.run_cbx import (
    CB_CAPITAL,
    CB_MIN_LOT_BONDS,
    code_to_panel_symbol,
    load_cb_tables_pre2025,
)
from research_reframe.l7.dr.dr_utils import next_free_csv_id, precompute_signals_map

DR11_DIR = REFRAME_ROOT / "l7" / "dr" / "DR11"
RESULTS_DIR = DR11_DIR / "results"
PREREG_PATH = DR11_DIR / "PREREG.md"
REPORT_PATH = DR11_DIR / "REPORT.md"

SEED_DR11: int = 2026120411
CB_ONE_SIDE_COST_4BP: float = 4e-4        # 4.0 bp per side (8.0 bp round-trip)
SLEEVE_REBAL_COST_EQ: float = 10e-4       # 10 bp one-way on monthly equity sleeve weight change
SLEEVE_REBAL_COST_CB: float = 4e-4        # 4 bp one-way on monthly CB sleeve weight change
WF_MIN_HISTORY_DAYS: int = 120
N_RAND_CB_REPS: int = 50
N_BOOT: int = 5000
MEAN_BLOCK: float = 20.0
W_GRID: np.ndarray = np.linspace(0.0, 1.0, 101)


# ---------------------------------------------------------------------------
# 1. Exact CDaR_alpha & Walk-Forward Optimiser (Strictly Causal <= t-1)
# ---------------------------------------------------------------------------

def compute_cdar(returns: np.ndarray, alpha: float = 0.95) -> float:
    """Exact discrete Conditional Drawdown-at-Risk at level `alpha` (Chekhlov-Uryasev-Zabarankin).

    Equals `min_{zeta >= 0} [ zeta + (1 / ((1 - alpha) * T)) * sum_t max(D_t - zeta, 0) ]`
    where `D_t = 1 - V_t / max_{0 <= u <= t} V_u` with `V_0 = 1.0`.
    """
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    if n == 0:
        return float("nan")
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    dd = np.maximum(0.0, 1.0 - nav / peak)
    k_tail = (1.0 - float(alpha)) * float(n)
    d_desc = np.sort(dd)[::-1]
    if k_tail <= 1.0:
        return float(d_desc[0])
    m = int(math.floor(k_tail))
    rem = k_tail - float(m)
    if m >= n:
        return float(np.mean(d_desc))
    return float((np.sum(d_desc[:m]) + rem * d_desc[m]) / k_tail)


def optimize_sleeve_weight(
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    objective: str = "max_log_growth",
    w_grid: np.ndarray = W_GRID,
) -> float:
    """Grid-exact optimal weight `w_a in [0, 1]` on sleeve A (with `1 - w_a` on sleeve B)
    evaluated strictly on the provided historical arrays `(r_a, r_b)`."""
    if objective == "max_log_growth":
        best_val = -float("inf")
        best_w = 1.0
        for w in w_grid:
            rp = w * r_a + (1.0 - w) * r_b
            if np.any(rp <= -0.999999):
                continue
            val = float(np.mean(np.log1p(rp)))
            if val > best_val + 1e-13:
                best_val = val
                best_w = float(w)
        return best_w
    elif objective == "min_cdar95":
        best_val = float("inf")
        best_w = 1.0
        for w in w_grid:
            rp = w * r_a + (1.0 - w) * r_b
            val = compute_cdar(rp, alpha=0.95)
            if val < best_val - 1e-13:
                best_val = val
                best_w = float(w)
        return best_w
    else:
        raise ValueError(f"Unknown objective={objective!r}")


def run_walkforward_sleeve_mix(
    dates: pd.DatetimeIndex,
    r_a: np.ndarray,
    r_b: np.ndarray,
    *,
    mode: str = "max_log_growth",     # 'max_log_growth', 'min_cdar95', 'fixed'
    fixed_w_a: float | None = None,
    min_history_days: int = WF_MIN_HISTORY_DAYS,
    warmup_w_a: float = 1.0,
    cost_a_oneway: float = SLEEVE_REBAL_COST_EQ,
    cost_b_oneway: float = SLEEVE_REBAL_COST_CB,
    capital: float = 1e6,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run expanding-window, monthly re-estimated walk-forward portfolio combining sleeves A and B.

    - Strictly causal: on month-start day `t`, estimates `w_a^*` using ONLY `0 .. t-1` (`<= t-1`).
    - Requires at least `min_history_days` prior observations before activating; prior to the first
      active month-start, holds `warmup_w_a` (or `fixed_w_a` when `mode == 'fixed'`).
    - Weights drift daily with sleeve returns and rebalance back to target on each month-start,
      charging `|dw_a| * cost_a_oneway + |dw_b| * cost_b_oneway`.
    """
    n = len(dates)
    assert len(r_a) == n and len(r_b) == n
    ym = [(int(d.year), int(d.month)) for d in dates]

    # Identify first active OOS index (first month-start with >= min_history_days prior days)
    first_oos_idx: int | None = None
    for t in range(min_history_days, n):
        if t == 0 or ym[t] != ym[t - 1]:
            first_oos_idx = t
            break
    if first_oos_idx is None:
        first_oos_idx = n

    nav = float(capital)
    w_a_cur = float(fixed_w_a) if (mode == "fixed" and fixed_w_a is not None) else float(warmup_w_a)
    w_b_cur = 1.0 - w_a_cur
    target_w_a = w_a_cur

    rows: list[dict[str, Any]] = []
    rebal_log: list[dict[str, Any]] = []
    total_rebal_cost = 0.0
    total_turnover = 0.0

    for t in range(n):
        is_month_start = (t == 0) or (ym[t] != ym[t - 1])
        is_oos = t >= first_oos_idx
        do_rebal = False

        if mode == "fixed":
            assert fixed_w_a is not None
            if is_month_start and t > 0:
                target_w_a = float(fixed_w_a)
                do_rebal = True
        else:
            if is_month_start and is_oos:
                # Strictly <= t - 1!
                target_w_a = optimize_sleeve_weight(r_a[:t], r_b[:t], objective=mode)
                do_rebal = True
                rebal_log.append(
                    {
                        "date": str(dates[t].date()),
                        "hist_days": int(t),
                        "w_a_prev": float(w_a_cur),
                        "w_a_target": float(target_w_a),
                    }
                )

        if do_rebal:
            dw_a = abs(target_w_a - w_a_cur)
            dw_b = abs((1.0 - target_w_a) - w_b_cur)
            rebal_rate = dw_a * cost_a_oneway + dw_b * cost_b_oneway
            day_cost = nav * rebal_rate
            day_to = nav * (dw_a + dw_b)
            w_a_exec = target_w_a
            w_b_exec = 1.0 - target_w_a
        else:
            rebal_rate = 0.0
            day_cost = 0.0
            day_to = 0.0
            w_a_exec = w_a_cur
            w_b_exec = w_b_cur

        gross_r = w_a_exec * float(r_a[t]) + w_b_exec * float(r_b[t])
        net_r = (1.0 - rebal_rate) * (1.0 + gross_r) - 1.0
        nav_new = nav * (1.0 + net_r)

        # Drift weights to end of day
        va = w_a_exec * (1.0 + float(r_a[t]))
        vb = w_b_exec * (1.0 + float(r_b[t]))
        vtot = va + vb
        if vtot > 1e-12:
            w_a_cur = va / vtot
            w_b_cur = vb / vtot
        else:
            w_a_cur = w_a_exec
            w_b_cur = w_b_exec

        total_rebal_cost += day_cost
        total_turnover += day_to
        rows.append(
            {
                "date": dates[t],
                "nav": nav_new,
                "return_": net_r,
                "w_a": w_a_exec,
                "w_b": w_b_exec,
                "is_oos": bool(is_oos),
                "rebal_flag": bool(do_rebal),
                "cost": day_cost,
                "turnover_notional": day_to,
            }
        )
        nav = nav_new

    df = pd.DataFrame(rows)
    oos_df = df[df["is_oos"]]
    meta = {
        "mode": mode,
        "first_oos_idx": int(first_oos_idx),
        "first_oos_date": str(dates[first_oos_idx].date()) if first_oos_idx < n else None,
        "n_oos_days": int(len(oos_df)),
        "n_rebalances": len(rebal_log),
        "mean_w_a_oos": float(oos_df["w_a"].mean()) if len(oos_df) else float("nan"),
        "min_w_a_oos": float(oos_df["w_a"].min()) if len(oos_df) else float("nan"),
        "max_w_a_oos": float(oos_df["w_a"].max()) if len(oos_df) else float("nan"),
        "total_sleeve_rebal_cost": float(total_rebal_cost),
        "rebal_log": rebal_log,
    }
    return df, meta


def solve_static_cash_matched_mdd(r_b: np.ndarray, target_mdd_abs: float) -> dict[str, float]:
    """Find static equity fraction `e in [0, 1]` on Primary B (remainder 0% cash) matching `target_mdd_abs`."""
    lo, hi = 0.0, 1.0
    mdd_full = abs(geometric_summary(r_b)["mdd"])
    if target_mdd_abs >= mdd_full:
        e_star = 1.0
    elif target_mdd_abs <= 1e-8:
        e_star = 0.0
    else:
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            m = abs(geometric_summary(mid * r_b)["mdd"])
            if m > target_mdd_abs:
                hi = mid
            else:
                lo = mid
        e_star = 0.5 * (lo + hi)
    g = geometric_summary(e_star * r_b)
    return {
        "e_matched": float(e_star),
        "log_growth": float(g["log_growth"]),
        "cagr": float(g["cagr"]),
        "mdd": float(g["mdd"]),
        "calmar": float(g["calmar"]),
        "sharpe": float(g["sharpe"]),
    }


# ---------------------------------------------------------------------------
# 2. Part (a): Liquidity-Balanced / sg0-Capped Module B Ledger
# ---------------------------------------------------------------------------

def build_causal_sg_map(
    panel: pl.DataFrame,
    sid: dict[str, int],
    *,
    ex_bse: bool = False,
) -> dict[pd.Timestamp, dict[int, int]]:
    """Build strictly causal `size_group` (`0=sg0, 1=sg1, 2=sg2`) lookup per signal date `prior`.

    Uses `panel.size_group` (exact repo causal liquidity tercile); if `size_group` is null on any row
    with finite `size_proxy`, assigns within-day cross-sectional tercile by `size_proxy`.
    """
    assert_max_date_le_2024(panel, "dr11_sg_panel")
    df = panel.select("date", "symbol", "size_group", "size_proxy")
    if ex_bse:
        df = df.filter(~is_bse_expr("symbol"))
    # Fallback tercile from size_proxy when size_group is null
    df = df.with_columns(
        (pl.col("size_proxy").rank(method="average").over("date") / pl.len().over("date")).alias("_sp_pct")
    ).with_columns(
        pl.when(pl.col("size_group").is_not_null())
        .then(pl.col("size_group").cast(pl.Int8))
        .when(pl.col("size_proxy").is_finite() & (pl.col("size_proxy") > 0.0))
        .then(
            pl.when(pl.col("_sp_pct") <= 1.0 / 3.0)
            .then(pl.lit(0, dtype=pl.Int8))
            .when(pl.col("_sp_pct") <= 2.0 / 3.0)
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(2, dtype=pl.Int8))
        )
        .otherwise(None)
        .alias("_sg")
    )
    sg_map: dict[pd.Timestamp, dict[int, int]] = {}
    for grp in df.filter(pl.col("_sg").is_not_null()).partition_by("date"):
        ts = pd.Timestamp(grp["date"][0]).normalize()
        syms = grp["symbol"].to_list()
        sgs = grp["_sg"].to_list()
        sg_map[ts] = {sid[s]: int(g) for s, g in zip(syms, sgs) if s in sid}
    return sg_map


def run_tercile_constrained_b_ledger(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    signals: dict[pd.Timestamp, list[int]],
    sg_map: dict[pd.Timestamp, dict[int, int]],
    policy: LoserExitPolicy = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6),
    *,
    tercile_caps: tuple[int, int, int] | None = None,
    max_allowed_date: dt.date = MAX_ALLOWED_DATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Module B wide-hold percentile loser-exit ledger with optional causal liquidity-tercile slot caps.

    - `tercile_caps=None`: reproduces `common.ledger.run_loser_exit_ledger` Primary B bit-for-bit.
    - `tercile_caps=(33, 33, 34)`: liquidity-balanced B (`M/3` slots per tercile `sg0/sg1/sg2`,
      within-tercile backfill in C1_POS score order).
    - `tercile_caps=(50, 100, 100)`: `sg0` capped at 50% of slots (`sg0 <= 50`).
    """
    assert max_allowed_date <= MAX_ALLOWED_DATE
    dates, sid, a = prepared
    max_ts = pd.Timestamp(max_allowed_date)
    assert dates.max() <= max_ts
    assert max(signals) <= max_ts
    symbols = np.array(list(sid))

    first = int(dates.get_indexer([min(signals)])[0])
    sleeve: dict[str, Any] = {"cash": float(policy.capital), "pos": {}}
    n_syms = len(sid)
    last = np.zeros(n_syms, dtype=np.float64)
    last_sigma = np.full(n_syms, 0.02, dtype=np.float64)
    last_amount = np.full(n_syms, 1e7, dtype=np.float64)
    seen = np.full(n_syms, -100000, dtype=int)

    rows: list[dict[str, Any]] = []
    next_id = 0
    prev_nav = float(policy.capital)
    max_identity = 0.0
    stats: dict[str, Any] = dict(
        blocked_buy=0,
        blocked_sell=0,
        unaffordable_fee_orders=0,
        small_lot_buy_orders=0,
        buffer_retentions=0,
        min_fee_orders=0,
        total_orders=0,
        trades=0,
    )

    for i in range(first, len(dates)):
        date = dates[i]
        prior = dates[i - 1] if i > first else None
        ranking = signals.get(prior, [])
        ranks = {s: j + 1 for j, s in enumerate(ranking)}
        prior_sg = sg_map.get(prior.normalize(), {}) if prior is not None else {}

        daycost = dict.fromkeys(COMPONENTS, 0.0)
        turnover = 0.0
        buys = 0
        sells = 0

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
            upper = at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), True, policy.limit_mode)
            if policy.buy_blocks and (((oneprice or policy.block_opening_limit) and upper) or a["suspect_action"][i, symbol] == 1):
                stats["blocked_buy"] += 1
                return True
            return False

        def execute_sell(symbol: int) -> bool:
            nonlocal turnover, sells
            pos = sleeve["pos"][symbol]
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            tradable = np.isfinite(op) and np.isfinite(factor) and float(a["amount"][i, symbol]) > 0.0
            if not tradable:
                pos["pending_exit"] = True
                return False
            oneprice = float(a["high"][i, symbol]) == float(a["low"][i, symbol])
            ref_col = "reference_close" if policy.adjust_limit_reference else "prev_close"
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[symbol]), date, op, float(a[ref_col][i, symbol]), False, policy.limit_mode))
                or a["suspect_action"][i, symbol] == 1
            ):
                pos["pending_exit"] = True
                stats["blocked_sell"] += 1
                return False
            value = float(pos["qty"]) * op * factor
            sigma, amount = get_cost_inputs(symbol, pos)
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else compute_fees(value, sigma, amount, True, date, op, policy.spread_mode)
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
            del sleeve["pos"][symbol]
            return True

        def execute_buy(symbol: int, ticket_budget: float, sg_entry: int) -> bool:
            nonlocal next_id, turnover, buys
            op = float(a["open"][i, symbol])
            factor = float(a["factor"][i, symbol])
            if not np.isfinite(op) or not np.isfinite(factor) or float(a["amount"][i, symbol]) <= 0.0:
                return False
            if is_buy_blocked(symbol):
                return False
            sigma, amount = get_cost_inputs(symbol, None)
            avail = min(float(ticket_budget), float(sleeve["cash"]))
            value = compute_buy_value(avail, sigma, amount, policy.costfree, op, policy.spread_mode)
            if policy.lots:
                raw_qty, value = _lot_round_buy(value, op, str(symbols[symbol]))
                if raw_qty == 0:
                    stats["small_lot_buy_orders"] += 1
                    return False
            if value <= 0.0:
                return False
            cost = dict.fromkeys(COMPONENTS, 0.0) if policy.costfree else compute_fees(value, sigma, amount, False, date, op, policy.spread_mode)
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
            sleeve["pos"][symbol] = dict(
                id=next_id,
                qty=float(value / (op * factor)),
                due=i + policy.h,
                value=value,
                sigma=sigma,
                amount=amount,
                entry_sg=sg_entry,
            )
            for key in COMPONENTS:
                daycost[key] += cost[key]
            return True

        def cash_release_key(item: tuple[int, dict[str, Any]]) -> float:
            symbol, pos = item
            op = float(a["open"][i, symbol])
            if not np.isfinite(op):
                return -float("inf")
            value = float(pos["qty"]) * op * float(a["factor"][i, symbol])
            sigma, amount = get_cost_inputs(symbol, pos)
            fee = sum(compute_fees(value, sigma, amount, True, date, op, policy.spread_mode).values()) if not policy.costfree else 0.0
            return value - fee

        open_before = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        review = i > first and (i - first - 1) % policy.h == 0 and bool(ranking)

        # 1. Exits (identical to Primary B)
        pending_items = [item for item in sleeve["pos"].items() if item[1].get("pending_exit", False)]
        if policy.sort_sell_cashflows and not policy.costfree:
            pending_items.sort(key=cash_release_key, reverse=True)
        for sym, pos in pending_items:
            if i < pos["due"]:
                continue
            execute_sell(sym)

        if review:
            n_scored = len(ranking)
            rank_cut = (1.0 - policy.exit_q) * n_scored
            eligible_items = [
                (sym, pos) for sym, pos in sleeve["pos"].items()
                if not pos.get("pending_exit", False) and i >= pos["due"]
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

        # 2. Buys / Backfill (with optional causal tercile slot caps)
        if review and ranking:
            effective_m = min(policy.m, len(ranking))
            slots = max(0, effective_m - len(sleeve["pos"]))
            if slots > 0 and sleeve["cash"] > 1e-6:
                equity_open = sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
                nav_open = sleeve["cash"] + equity_open
                target_per_name = nav_open / max(effective_m, 1)

                if tercile_caps is None:
                    for sym in ranking:
                        if len(sleeve["pos"]) >= effective_m or sleeve["cash"] <= 1.0:
                            break
                        if sym in sleeve["pos"]:
                            continue
                        sg_s = int(prior_sg.get(sym, -1))
                        execute_buy(sym, min(target_per_name, float(sleeve["cash"])), sg_s)
                else:
                    # Count current holdings by causal tercile on `prior` (fallback to entry_sg)
                    held_counts = [0, 0, 0]
                    for sym, pos in sleeve["pos"].items():
                        g_cur = prior_sg.get(sym, pos.get("entry_sg", -1))
                        if g_cur in (0, 1, 2):
                            held_counts[int(g_cur)] += 1
                    # Scan ranking in global C1_POS score order; backfill strictly within under-cap terciles
                    for sym in ranking:
                        if len(sleeve["pos"]) >= effective_m or sleeve["cash"] <= 1.0:
                            break
                        if sym in sleeve["pos"]:
                            continue
                        g_cand = prior_sg.get(sym, None)
                        if g_cand not in (0, 1, 2):
                            continue
                        g_idx = int(g_cand)
                        if held_counts[g_idx] >= tercile_caps[g_idx]:
                            continue
                        ok_buy = execute_buy(sym, min(target_per_name, float(sleeve["cash"])), g_idx)
                        if ok_buy:
                            held_counts[g_idx] += 1

        open_after = sleeve["cash"] + sum(p["qty"] * px(sym, "open") for sym, p in sleeve["pos"].items())
        fee = sum(daycost.values())
        identity = open_after - open_before + fee
        max_identity = max(max_identity, abs(identity))
        assert abs(identity) < max(1e-6, abs(open_before) * 1e-10), (date, identity)

        valid_sigma = np.isfinite(a["vol20"][i])
        valid_amount = np.isfinite(a["size_proxy"][i])
        last_sigma[valid_sigma] = a["vol20"][i, valid_sigma]
        last_amount[valid_amount] = a["size_proxy"][i, valid_amount]

        mark = a["close"][i].astype(np.float64) * a["factor"][i].astype(np.float64)
        good = np.isfinite(mark)
        last[good] = mark[good]
        seen[good] = i

        cash = float(sleeve["cash"])
        sg_vals = [0.0, 0.0, 0.0]
        sg_cnts = [0, 0, 0]
        equity_close = 0.0
        for sym, pos in sleeve["pos"].items():
            v = float(pos["qty"]) * float(last[sym])
            equity_close += v
            g_cur = prior_sg.get(sym, pos.get("entry_sg", -1))
            if g_cur in (0, 1, 2):
                sg_vals[int(g_cur)] += v
                sg_cnts[int(g_cur)] += 1

        nav = cash + equity_close
        assert cash >= -1e-8 and nav >= -1e-8
        overnight = open_before - prev_nav
        intraday = nav - open_after
        assert abs(nav - prev_nav - (overnight + intraday - fee)) < max(1e-6, abs(prev_nav) * 1e-10)

        rows.append(
            dict(
                date=date,
                nav=nav,
                return_=nav / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                cash=cash,
                cash_frac=cash / nav if nav > 0 else 1.0,
                positions=len(sleeve["pos"]),
                sg0_slots=sg_cnts[0],
                sg1_slots=sg_cnts[1],
                sg2_slots=sg_cnts[2],
                sg0_wt=sg_vals[0] / equity_close if equity_close > 1e-8 else 0.0,
                sg1_wt=sg_vals[1] / equity_close if equity_close > 1e-8 else 0.0,
                sg2_wt=sg_vals[2] / equity_close if equity_close > 1e-8 else 0.0,
                buys=buys,
                sells=sells,
                cost=fee,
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
    tot_not = float(df["turnover_notional"].sum())
    stats.update(
        max_cash_identity_error=float(max_identity),
        terminal_nav=float(prev_nav),
        mean_positions=float(df["positions"].mean()),
        mean_sg0_wt=float(df["sg0_wt"].mean()),
        mean_sg1_wt=float(df["sg1_wt"].mean()),
        mean_sg2_wt=float(df["sg2_wt"].mean()),
        mean_sg0_slots=float(df["sg0_slots"].mean()),
        annual_turnover_242=ann_to,
        weighted_rt_bps=float(2.0 * tot_fee / tot_not * 1e4) if tot_not > 0 else float("nan"),
    )
    return df, stats


# ---------------------------------------------------------------------------
# 3. Part (b): CB Top-10 H=5 Ledger at Explicit 4 bp / side + Random Controls
# ---------------------------------------------------------------------------

def simulate_cb_top_n_fixed_cost(
    dates: list[dt.date],
    cb_open: np.ndarray,
    cb_close: np.ndarray,
    cb_valid: np.ndarray,
    signals_by_day: dict[int, list[int]],
    *,
    n_target: int = 10,
    h_review: int = 5,
    one_side_cost_rate: float = CB_ONE_SIDE_COST_4BP,
    capital: float = CB_CAPITAL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Auditable CB Top-N ledger (`10-bond` lot, open execution at `t` from signal `<= t-1`,
    zero interpolation) with explicit constant one-side cost rate (4.0 bp/side = 8.0 bp RT)."""
    T, B = cb_open.shape
    first_sig_day = min(signals_by_day)
    first_i = first_sig_day + 1

    cash = float(capital)
    pos: dict[int, dict[str, Any]] = {}
    last_px = np.zeros(B, dtype=np.float64)
    prev_nav = float(capital)
    rows: list[dict[str, Any]] = []
    tot_cost = 0.0
    tot_to = 0.0
    rate = float(one_side_cost_rate)

    for i in range(first_i, T):
        prior = i - 1
        ranking = signals_by_day.get(prior, [])

        def _px_open(s: int) -> float:
            return float(cb_open[i, s]) if (cb_valid[i, s] and np.isfinite(cb_open[i, s]) and cb_open[i, s] > 0.0) else float(last_px[s])

        open_before = cash + sum(p["qty"] * _px_open(s) for s, p in pos.items())
        review = ((i - first_i) % h_review == 0) and bool(ranking)
        day_cost = 0.0
        day_to = 0.0

        def _sell(s: int) -> bool:
            nonlocal cash, day_cost, day_to, tot_cost, tot_to
            if not (cb_valid[i, s] and np.isfinite(cb_open[i, s]) and cb_open[i, s] > 0.0):
                pos[s]["pending_exit"] = True
                return False
            op = float(cb_open[i, s])
            val = float(pos[s]["qty"]) * op
            fee = val * rate
            cash += val - fee
            day_cost += fee
            tot_cost += fee
            day_to += val
            tot_to += val
            del pos[s]
            return True

        def _buy(s: int, budget: float) -> bool:
            nonlocal cash, day_cost, day_to, tot_cost, tot_to
            if not (cb_valid[i, s] and np.isfinite(cb_open[i, s]) and cb_open[i, s] > 0.0):
                return False
            op = float(cb_open[i, s])
            avail = min(float(budget), cash)
            max_val = avail / (1.0 + rate)
            qty = int(math.floor(max_val / (op * CB_MIN_LOT_BONDS))) * CB_MIN_LOT_BONDS
            if qty < CB_MIN_LOT_BONDS:
                return False
            val = float(qty) * op
            fee = val * rate
            if val + fee > cash + 1e-7:
                return False
            cash = max(0.0, cash - val - fee)
            day_cost += fee
            tot_cost += fee
            day_to += val
            tot_to += val
            pos[s] = {"qty": qty, "due": i + h_review, "pending_exit": False}
            return True

        # 1. Retry pending exits daily
        for s in [k for k, v in list(pos.items()) if v.get("pending_exit", False)]:
            _sell(s)

        # 2. Scheduled review exits
        if review:
            top_set = set(ranking[: min(n_target, len(ranking))])
            for s in list(pos.keys()):
                if pos[s].get("pending_exit", False) or i < pos[s]["due"]:
                    continue
                if s not in top_set:
                    pos[s]["pending_exit"] = True
                    _sell(s)
                else:
                    pos[s]["due"] = i + h_review

        # 3. Review buys / backfill
        if review:
            if len(pos) < n_target and cash > 1.0:
                eq_open = sum(p["qty"] * _px_open(s) for s, p in pos.items())
                nav_open = cash + eq_open
                target_per_name = nav_open / float(max(n_target, 1))
                for s in ranking:
                    if len(pos) >= n_target or cash <= 1.0:
                        break
                    if s in pos:
                        continue
                    _buy(s, min(target_per_name, cash))

        valid_cl = cb_valid[i] & np.isfinite(cb_close[i]) & (cb_close[i] > 0.0)
        last_px[valid_cl] = cb_close[i, valid_cl]

        open_after = cash + sum(p["qty"] * _px_open(s) for s, p in pos.items())
        assert abs(open_after - open_before + day_cost) < max(1e-5, abs(open_before) * 1e-9)

        eq_close = sum(p["qty"] * float(last_px[s]) for s, p in pos.items())
        nav = cash + eq_close
        rows.append(
            {
                "date": pd.Timestamp(dates[i]),
                "nav": nav,
                "return_": nav / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                "cash": cash,
                "positions": len(pos),
                "cost": day_cost,
                "turnover_notional": day_to,
            }
        )
        prev_nav = nav

    df = pd.DataFrame(rows)
    prev_navs = df["nav"].shift(1, fill_value=float(capital)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * TRADING_DAYS_PER_YEAR_CN)
    wt_rt_bps = float(2.0 * tot_cost / tot_to * 1e4) if tot_to > 0 else 0.0
    return df, {
        "annual_turnover_242": ann_to,
        "weighted_rt_bps": wt_rt_bps,
        "mean_positions": float(df["positions"].mean()),
    }


def prepare_cb_universe_and_signals(
    panel: pl.DataFrame,
    pred: pl.DataFrame,
) -> dict[str, Any]:
    """Load pre-2025 CB market arrays and build causal C1_POS ranking + random control pools."""
    cb_tabs = load_cb_tables_pre2025()
    bd = cb_tabs["bond_daily"].filter(pl.col("date") >= dt.date(2021, 11, 1))
    assert_max_date_le_2024(bd, "dr11_cb_bond_daily")

    # Compute causal 20-day rolling mean CB amount per symbol BEFORE trimming to >= 2022-01-01
    bd = bd.sort(["symbol", "date"]).with_columns(
        pl.col("amount")
        .cast(pl.Float64)
        .rolling_mean(window_size=20, min_samples=5)
        .over("symbol")
        .alias("cb_amt20")
    ).filter(pl.col("date") >= dt.date(2022, 1, 1))

    im = cb_tabs["instrument_master"]
    im_map = im.select("symbol", "code", "underlying_code").with_columns(
        pl.col("underlying_code").map_elements(code_to_panel_symbol, return_dtype=pl.Utf8).alias("stock_symbol")
    )
    cal_df = (
        panel.filter(pl.col("date") >= dt.date(2022, 1, 1))
        .select("date", "day_id")
        .unique()
        .sort("date")
    )
    cal_dates = cal_df["date"].to_list()
    date_to_i = {d: idx for idx, d in enumerate(cal_dates)}

    bd_enr = (
        bd.join(im_map.select("symbol", "stock_symbol"), on="symbol", how="left")
        .join(pred.select(pl.col("symbol").alias("stock_symbol"), "date", "prediction"), on=["stock_symbol", "date"], how="left")
        .join(cal_df.rename({"day_id": "cal_day_id"}), on="date", how="inner")
    )
    assert_max_date_le_2024(bd_enr, "dr11_cb_enr")

    cb_syms = sorted(bd_enr["symbol"].unique().to_list())
    cb_sid = {s: idx for idx, s in enumerate(cb_syms)}
    T, B = len(cal_dates), len(cb_syms)

    cb_open = np.full((T, B), np.nan, dtype=np.float64)
    cb_close = np.full((T, B), np.nan, dtype=np.float64)
    cb_valid = np.zeros((T, B), dtype=bool)

    di_arr = np.array([date_to_i[d] for d in bd_enr["date"].to_list()], dtype=np.int32)
    si_arr = np.array([cb_sid[s] for s in bd_enr["symbol"].to_list()], dtype=np.int32)
    op_arr = bd_enr["open"].to_numpy().astype(np.float64)
    cl_arr = bd_enr["close"].to_numpy().astype(np.float64)
    vol_arr = bd_enr["volume"].to_numpy().astype(np.float64)
    ok_arr = np.isfinite(op_arr) & (op_arr > 0.0) & np.isfinite(cl_arr) & (cl_arr > 0.0) & np.isfinite(vol_arr) & (vol_arr > 0.0)
    cb_open[di_arr, si_arr] = op_arr
    cb_close[di_arr, si_arr] = cl_arr
    cb_valid[di_arr, si_arr] = ok_arr

    c1_signals: dict[int, list[int]] = {}
    pool_topq_liq: dict[int, list[int]] = {}
    pool_all: dict[int, list[int]] = {}
    pool_topq_c1: dict[int, list[int]] = {}

    for grp in bd_enr.filter(pl.col("prediction").is_finite()).partition_by("date"):
        i_d = date_to_i[grp["date"][0]]
        g_c1 = grp.sort(["prediction", "symbol"], descending=[True, False])
        syms_c1 = [cb_sid[s] for s in g_c1["symbol"].to_list()]
        c1_signals[i_d] = syms_c1
        pool_all[i_d] = list(syms_c1)
        n_q20 = max(10, int(round(0.20 * len(syms_c1))))
        pool_topq_c1[i_d] = syms_c1[:n_q20]

        g_liq = grp.filter(pl.col("cb_amt20").is_finite() & (pl.col("cb_amt20") > 0.0)).sort(
            ["cb_amt20", "symbol"], descending=[True, False]
        )
        syms_liq = [cb_sid[s] for s in g_liq["symbol"].to_list()]
        n_q_liq = max(10, int(round(0.20 * len(syms_liq)))) if syms_liq else 0
        pool_topq_liq[i_d] = syms_liq[:n_q_liq] if n_q_liq > 0 else list(syms_c1)

    return {
        "cal_dates": cal_dates,
        "cb_syms": cb_syms,
        "cb_open": cb_open,
        "cb_close": cb_close,
        "cb_valid": cb_valid,
        "c1_signals": c1_signals,
        "pool_topq_liq": pool_topq_liq,
        "pool_all": pool_all,
        "pool_topq_c1": pool_topq_c1,
    }


# ---------------------------------------------------------------------------
# 4. Analytics Helpers (sg0 Beta, Correlation, Bootstrap Diffs)
# ---------------------------------------------------------------------------

def compute_sg0_beta(df_port: pd.DataFrame, sg0_df: pd.DataFrame) -> dict[str, float]:
    m = df_port[["date", "return_"]].copy()
    m["date"] = pd.to_datetime(m["date"])
    m = m.merge(sg0_df[["date", "sg0_ret"]], on="date", how="inner")
    y = m["return_"].to_numpy(dtype=np.float64)
    x = m["sg0_ret"].to_numpy(dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(x)
    yy, xx = y[ok], x[ok]
    if len(yy) < 10 or np.var(xx, ddof=1) <= 1e-16:
        return {"beta": float("nan"), "r2": float("nan"), "corr": float("nan"), "n": int(len(yy))}
    cov = float(np.cov(yy, xx, ddof=1)[0, 1])
    vx = float(np.var(xx, ddof=1))
    vy = float(np.var(yy, ddof=1))
    beta = cov / vx
    corr = cov / math.sqrt(vx * vy) if vy > 1e-16 else float("nan")
    return {"beta": float(beta), "r2": float(corr * corr), "corr": float(corr), "n": int(len(yy))}


def compute_b_cb_correlation(df_b: pd.DataFrame, df_cb: pd.DataFrame) -> dict[str, Any]:
    """Compute daily return correlation between B and CB overall and on B's worst 10% (and 5%) days."""
    a = df_b[["date", "return_"]].rename(columns={"return_": "r_b"}).copy()
    b = df_cb[["date", "return_"]].rename(columns={"return_": "r_cb"}).copy()
    a["date"] = pd.to_datetime(a["date"])
    b["date"] = pd.to_datetime(b["date"])
    m = a.merge(b, on="date", how="inner").sort_values("date").reset_index(drop=True)

    def _stats(sub: pd.DataFrame) -> dict[str, float]:
        rb = sub["r_b"].to_numpy(dtype=np.float64)
        rc = sub["r_cb"].to_numpy(dtype=np.float64)
        q10 = float(np.quantile(rb, 0.10))
        q05 = float(np.quantile(rb, 0.05))
        w10 = rb <= q10
        w05 = rb <= q05
        pearson_all = float(np.corrcoef(rb, rc)[0, 1]) if len(rb) >= 5 else float("nan")
        spearman_all = float(pd.Series(rb).corr(pd.Series(rc), method="spearman")) if len(rb) >= 5 else float("nan")
        pearson_w10 = float(np.corrcoef(rb[w10], rc[w10])[0, 1]) if int(w10.sum()) >= 5 else float("nan")
        spearman_w10 = float(pd.Series(rb[w10]).corr(pd.Series(rc[w10]), method="spearman")) if int(w10.sum()) >= 5 else float("nan")
        pearson_w05 = float(np.corrcoef(rb[w05], rc[w05])[0, 1]) if int(w05.sum()) >= 5 else float("nan")
        return {
            "n_days": int(len(rb)),
            "pearson_all": pearson_all,
            "spearman_all": spearman_all,
            "n_worst10": int(w10.sum()),
            "b_worst10_thresh_pct": q10 * 100.0,
            "pearson_worst10": pearson_w10,
            "spearman_worst10": spearman_w10,
            "mean_b_on_worst10_pct": float(np.mean(rb[w10]) * 100.0),
            "mean_cb_on_worst10_pct": float(np.mean(rc[w10]) * 100.0),
            "cb_pos_frac_on_worst10": float(np.mean(rc[w10] > 0.0)),
            "pearson_worst05": pearson_w05,
            "mean_b_on_worst05_pct": float(np.mean(rb[w05]) * 100.0),
            "mean_cb_on_worst05_pct": float(np.mean(rc[w05]) * 100.0),
        }

    masks = get_lens_masks(pd.DatetimeIndex(m["date"]))
    out: dict[str, Any] = {
        "Full": _stats(m),
        "ex-2024-09..11": _stats(m[masks["ex_2024_09_11"]]),
    }
    for yr in ("2022", "2023", "2024"):
        if masks[yr].any():
            out[yr] = _stats(m[masks[yr]])
    return out


def _fmt_pct(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%" if np.isfinite(x) else "—"


def _fmt_num(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}" if np.isfinite(x) else "—"


def _summarize_window(df: pd.DataFrame, sg0_df: pd.DataFrame) -> dict[str, float]:
    r = df["return_"].to_numpy(dtype=np.float64)
    g = geometric_summary(r, dates=df["date"])
    beta = compute_sg0_beta(df, sg0_df)["beta"]
    cdar = compute_cdar(r, alpha=0.95)
    return {
        "days": int(g["days"]),
        "cagr": float(g["cagr"]),
        "cagr_cal": float(g["cagr_cal"]),
        "log_growth": float(g["log_growth"]),
        "arith_bp_d": float(g["arith_bp_d"]),
        "vol_drag_bp_d": float(g["vol_drag_bp_d"]),
        "mdd": float(g["mdd"]),
        "cdar95": float(cdar),
        "calmar": float(g["calmar"]),
        "sharpe": float(g["sharpe"]),
        "sg0_beta": float(beta),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR11] PREREG sha256: {prereg_sha}", flush=True)

    # 1. Load panel, predictions, and sg0 factor strictly <= 2024-12-31
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "size_group", "amount", "prev_close", "suspect_action",
    ]
    panel = load_truncated_panel(use_cache=True, columns=mkt_cols)
    assert_max_date_le_2024(panel, "dr11_panel")
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "dr11_pred")
    pred_exbse = pred.filter(~is_bse_expr("symbol"))

    sg0_pl = load_open_based_sg0_and_ew(use_cache=True)
    assert_max_date_le_2024(sg0_pl, "dr11_sg0")
    sg0_df = sg0_pl.select("date", "sg0_ret", "ew_ret").to_pandas()
    sg0_df["date"] = pd.to_datetime(sg0_df["date"])

    work = trim_panel_to_work_window(panel, dt.date(2021, 11, 1))
    prepared = prepare_market(work)
    _, sid, _ = prepared
    sig_full = precompute_signals_map(pred, sid)
    sig_exbse = precompute_signals_map(pred_exbse, sid)
    sg_map_full = build_causal_sg_map(work, sid, ex_bse=False)
    sg_map_exbse = build_causal_sg_map(work, sid, ex_bse=True)

    # ------------------------------------------------------------------
    # PART (a): Primary B, Liquidity-Balanced B (M/3), sg0 <= 50% Cap
    # ------------------------------------------------------------------
    print("[DR11] Running Part (a): Primary B, B_LiqBal (33/33/34), B_Cap50 (sg0<=50)...", flush=True)
    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)

    d_b_full, st_b_full = run_tercile_constrained_b_ledger(prepared, sig_full, sg_map_full, pol_b, tercile_caps=None)
    d_b_exbse, st_b_exbse = run_tercile_constrained_b_ledger(prepared, sig_exbse, sg_map_exbse, pol_b, tercile_caps=None)

    # Cross-check exact identity against canonical run_loser_exit_ledger
    d_b_ref, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_full)
    max_nav_diff = float(np.max(np.abs(d_b_full["nav"].to_numpy() - d_b_ref["nav"].to_numpy())))
    assert max_nav_diff < 1e-6, f"Primary B parity failed: max_nav_diff={max_nav_diff}"
    print(f"[DR11] Primary B exact parity verified: max |ΔNAV| = {max_nav_diff:.2e}", flush=True)

    d_lb_full, st_lb_full = run_tercile_constrained_b_ledger(prepared, sig_full, sg_map_full, pol_b, tercile_caps=(33, 33, 34))
    d_lb_exbse, st_lb_exbse = run_tercile_constrained_b_ledger(prepared, sig_exbse, sg_map_exbse, pol_b, tercile_caps=(33, 33, 34))

    d_c50_full, st_c50_full = run_tercile_constrained_b_ledger(prepared, sig_full, sg_map_full, pol_b, tercile_caps=(50, 100, 100))
    d_c50_exbse, st_c50_exbse = run_tercile_constrained_b_ledger(prepared, sig_exbse, sg_map_exbse, pol_b, tercile_caps=(50, 100, 100))

    # ------------------------------------------------------------------
    # PART (b): CB Top-10 H=5 Sleeve (4 bp/side) + Walk-Forward Optimisers
    # ------------------------------------------------------------------
    print("[DR11] Running Part (b): CB Top-10 H=5 (4 bp/side) + Walk-Forward Optimisers + Random Controls...", flush=True)
    cb_u = prepare_cb_universe_and_signals(panel, pred)
    del panel, work, prepared
    gc.collect()

    d_cb10_4bp, st_cb10_4bp = simulate_cb_top_n_fixed_cost(
        cb_u["cal_dates"], cb_u["cb_open"], cb_u["cb_close"], cb_u["cb_valid"], cb_u["c1_signals"],
        n_target=10, h_review=5, one_side_cost_rate=CB_ONE_SIDE_COST_4BP, capital=CB_CAPITAL,
    )
    print(
        f"[DR11] CB Top-10 H=5 (4bp/side): RT={st_cb10_4bp['weighted_rt_bps']:.2f}bps, "
        f"TO242={st_cb10_4bp['annual_turnover_242']:.2f}x",
        flush=True,
    )

    # Correlation between B primary and CB Top-10 (4bp/side)
    corr_full = compute_b_cb_correlation(d_b_full, d_cb10_4bp)
    corr_exbse = compute_b_cb_correlation(d_b_exbse, d_cb10_4bp)

    # Align common trading dates for B + CB & B + Cash
    def _align_b_cb(df_b_in: pd.DataFrame, df_cb_in: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
        a_d = df_b_in[["date", "return_"]].rename(columns={"return_": "r_b"}).copy()
        b_d = df_cb_in[["date", "return_"]].rename(columns={"return_": "r_cb"}).copy()
        a_d["date"] = pd.to_datetime(a_d["date"])
        b_d["date"] = pd.to_datetime(b_d["date"])
        m = a_d.merge(b_d, on="date", how="inner").sort_values("date").reset_index(drop=True)
        return pd.DatetimeIndex(m["date"]), m["r_b"].to_numpy(dtype=np.float64), m["r_cb"].to_numpy(dtype=np.float64)

    dts_f, rb_f, rcb_f = _align_b_cb(d_b_full, d_cb10_4bp)
    dts_b, rb_b, rcb_b = _align_b_cb(d_b_exbse, d_cb10_4bp)
    assert len(dts_f) == len(dts_b) and (dts_f == dts_b).all()

    # Walk-forward optimisers on B + CB (Full & ex-BSE)
    wf_logg_f, meta_wf_logg_f = run_walkforward_sleeve_mix(dts_f, rb_f, rcb_f, mode="max_log_growth")
    wf_logg_b, _ = run_walkforward_sleeve_mix(dts_b, rb_b, rcb_b, mode="max_log_growth")

    wf_cdar_f, meta_wf_cdar_f = run_walkforward_sleeve_mix(dts_f, rb_f, rcb_f, mode="min_cdar95")
    wf_cdar_b, _ = run_walkforward_sleeve_mix(dts_b, rb_b, rcb_b, mode="min_cdar95")

    # Friction-free sensitivity for WF B+CB
    wf_logg_f_nofee, _ = run_walkforward_sleeve_mix(dts_f, rb_f, rcb_f, mode="max_log_growth", cost_a_oneway=0.0, cost_b_oneway=0.0)
    wf_cdar_f_nofee, _ = run_walkforward_sleeve_mix(dts_f, rb_f, rcb_f, mode="min_cdar95", cost_a_oneway=0.0, cost_b_oneway=0.0)

    # Reference points: 50/50 and 100/0
    ref_5050_f, _ = run_walkforward_sleeve_mix(dts_f, rb_f, rcb_f, mode="fixed", fixed_w_a=0.50)
    ref_5050_b, _ = run_walkforward_sleeve_mix(dts_b, rb_b, rcb_b, mode="fixed", fixed_w_a=0.50)
    ref_100_f, _ = run_walkforward_sleeve_mix(dts_f, rb_f, rcb_f, mode="fixed", fixed_w_a=1.00, cost_a_oneway=0.0, cost_b_oneway=0.0)
    ref_100_b, _ = run_walkforward_sleeve_mix(dts_b, rb_b, rcb_b, mode="fixed", fixed_w_a=1.00, cost_a_oneway=0.0, cost_b_oneway=0.0)

    # ------------------------------------------------------------------
    # PART (c): Constant Cash Fraction Chosen Walk-Forward (Max Log-Growth)
    # ------------------------------------------------------------------
    print("[DR11] Running Part (c): Walk-Forward Constant Cash Fraction (Max Log-Growth)...", flush=True)
    zeros_cash = np.zeros_like(rb_f)
    wf_cash_f, meta_wf_cash_f = run_walkforward_sleeve_mix(
        dts_f, rb_f, zeros_cash, mode="max_log_growth", cost_a_oneway=SLEEVE_REBAL_COST_EQ, cost_b_oneway=0.0,
    )
    wf_cash_b, _ = run_walkforward_sleeve_mix(
        dts_b, rb_b, zeros_cash, mode="max_log_growth", cost_a_oneway=SLEEVE_REBAL_COST_EQ, cost_b_oneway=0.0,
    )

    first_oos_date = pd.Timestamp(meta_wf_logg_f["first_oos_date"])
    print(f"[DR11] Walk-forward OOS starts on {first_oos_date.date()} ({meta_wf_logg_f['n_oos_days']} trading days).", flush=True)

    # ------------------------------------------------------------------
    # PART (b) CONTROLS: Random Top-Quantile CB Sleeves (B = 50 reps each)
    # ------------------------------------------------------------------
    print(f"[DR11] Running Random CB Controls (B={N_RAND_CB_REPS} replicates x 3 pools)...", flush=True)
    rng = np.random.default_rng(SEED_DR11)
    ctrl_results: dict[str, dict[str, Any]] = {}

    # Slice OOS mask on aligned dates
    oos_mask = dts_f >= first_oos_date
    exep_oos_mask = oos_mask & ~((dts_f >= pd.Timestamp(EX_EPISODE_START)) & (dts_f <= pd.Timestamp(EX_EPISODE_END)))

    obs_wf_logg_oos = _summarize_window(wf_logg_f[oos_mask], sg0_df)
    obs_wf_cdar_oos = _summarize_window(wf_cdar_f[oos_mask], sg0_df)
    obs_wf_logg_exep = _summarize_window(wf_logg_f[exep_oos_mask], sg0_df)
    obs_wf_cdar_exep = _summarize_window(wf_cdar_f[exep_oos_mask], sg0_df)

    for ctrl_name, pool_map in [
        ("RandCB_TopQ_Liq", cb_u["pool_topq_liq"]),
        ("RandCB_All", cb_u["pool_all"]),
        ("RandCB_TopQ_C1", cb_u["pool_topq_c1"]),
    ]:
        logg_recs: list[dict[str, float]] = []
        cdar_recs: list[dict[str, float]] = []
        cb_solo_recs: list[dict[str, float]] = []

        for rep in range(N_RAND_CB_REPS):
            rand_sigs: dict[int, list[int]] = {}
            for d_i, syms_pool in pool_map.items():
                arr = np.array(syms_pool, dtype=np.int32)
                rng.shuffle(arr)
                rand_sigs[d_i] = arr.tolist()
            df_rcb, _ = simulate_cb_top_n_fixed_cost(
                cb_u["cal_dates"], cb_u["cb_open"], cb_u["cb_close"], cb_u["cb_valid"], rand_sigs,
                n_target=10, h_review=5, one_side_cost_rate=CB_ONE_SIDE_COST_4BP, capital=CB_CAPITAL,
            )
            _, _, r_ctrl = _align_b_cb(d_b_full, df_rcb)
            cb_solo_recs.append(_summarize_window(df_rcb[df_rcb["date"] >= first_oos_date], sg0_df))

            df_wl, m_wl = run_walkforward_sleeve_mix(dts_f, rb_f, r_ctrl, mode="max_log_growth")
            df_wc, m_wc = run_walkforward_sleeve_mix(dts_f, rb_f, r_ctrl, mode="min_cdar95")

            s_wl = _summarize_window(df_wl[oos_mask], sg0_df)
            s_wl_ex = _summarize_window(df_wl[exep_oos_mask], sg0_df)
            s_wl["exep_log_growth"] = s_wl_ex["log_growth"]
            s_wl["exep_calmar"] = s_wl_ex["calmar"]
            s_wl["mean_w_a"] = m_wl["mean_w_a_oos"]
            logg_recs.append(s_wl)

            s_wc = _summarize_window(df_wc[oos_mask], sg0_df)
            s_wc_ex = _summarize_window(df_wc[exep_oos_mask], sg0_df)
            s_wc["exep_log_growth"] = s_wc_ex["log_growth"]
            s_wc["exep_calmar"] = s_wc_ex["calmar"]
            s_wc["mean_w_a"] = m_wc["mean_w_a_oos"]
            cdar_recs.append(s_wc)

        def _agg_ctrl(recs: list[dict[str, float]], obs: dict[str, float], obs_ex: dict[str, float]) -> dict[str, Any]:
            df_r = pd.DataFrame(recs)
            return {
                "n_reps": len(recs),
                "med_log_growth": float(df_r["log_growth"].median()),
                "q05_log_growth": float(df_r["log_growth"].quantile(0.05)),
                "q95_log_growth": float(df_r["log_growth"].quantile(0.95)),
                "p_perm_log_growth": float((1 + (df_r["log_growth"] >= obs["log_growth"]).sum()) / (len(df_r) + 1)),
                "med_mdd": float(df_r["mdd"].median()),
                "med_cdar95": float(df_r["cdar95"].median()),
                "p_perm_cdar95_lower": float((1 + (df_r["cdar95"] <= obs["cdar95"]).sum()) / (len(df_r) + 1)),
                "med_calmar": float(df_r["calmar"].median()),
                "p_perm_calmar": float((1 + (df_r["calmar"] >= obs["calmar"]).sum()) / (len(df_r) + 1)),
                "med_exep_log_growth": float(df_r["exep_log_growth"].median()),
                "p_perm_exep_log_growth": float((1 + (df_r["exep_log_growth"] >= obs_ex["log_growth"]).sum()) / (len(df_r) + 1)),
                "med_exep_calmar": float(df_r["exep_calmar"].median()),
                "p_perm_exep_calmar": float((1 + (df_r["exep_calmar"] >= obs_ex["calmar"]).sum()) / (len(df_r) + 1)),
                "med_mean_w_a": float(df_r["mean_w_a"].median()),
            }

        df_solo = pd.DataFrame(cb_solo_recs)
        ctrl_results[ctrl_name] = {
            "solo_cb_med_log_growth": float(df_solo["log_growth"].median()),
            "solo_cb_med_mdd": float(df_solo["mdd"].median()),
            "max_log_growth": _agg_ctrl(logg_recs, obs_wf_logg_oos, obs_wf_logg_exep),
            "min_cdar95": _agg_ctrl(cdar_recs, obs_wf_cdar_oos, obs_wf_cdar_exep),
        }
        print(
            f"[DR11] Control {ctrl_name}: Solo CB med g={ctrl_results[ctrl_name]['solo_cb_med_log_growth']*100:+.2f}%, "
            f"MaxLogG med g={ctrl_results[ctrl_name]['max_log_growth']['med_log_growth']*100:+.2f}% (p={ctrl_results[ctrl_name]['max_log_growth']['p_perm_log_growth']:.4f}), "
            f"MinCDaR95 med Calmar={ctrl_results[ctrl_name]['min_cdar95']['med_calmar']:+.2f} (p={ctrl_results[ctrl_name]['min_cdar95']['p_perm_calmar']:.4f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Standardized Returns Tables (Full 2022–2024 + Post-Warmup OOS)
    # ------------------------------------------------------------------
    opening_rows: list[dict[str, Any]] = []
    variant_pairs = [
        ("Primary B (100/0)", d_b_full, d_b_exbse),
        ("(a1) B Liq-Balanced (33/33/34)", d_lb_full, d_lb_exbse),
        ("(a2) B sg0-Cap 50%", d_c50_full, d_c50_exbse),
        ("CB Top-10 H=5 (4bp/side)", d_cb10_4bp, None),
        ("(b-i) WF B+CB MaxLogG", wf_logg_f, wf_logg_b),
        ("(b-ii) WF B+CB MinCDaR95", wf_cdar_f, wf_cdar_b),
        ("(b-ref) Fixed 50/50 B+CB", ref_5050_f, ref_5050_b),
        ("(c) WF Const-Cash MaxLogG", wf_cash_f, wf_cash_b),
    ]
    for label, df_f, df_b in variant_pairs:
        opening_rows.extend(summarize_three_lens_returns(df_f, df_b, variant=label, capital=1e6))

    # Part (a) detailed comparison on Full 2022–2024 & ex-2024-09..11 & ex-BSE
    def _part_a_row(label: str, df_f: pd.DataFrame, df_b: pd.DataFrame, st_f: dict[str, Any], is_ref: bool = False) -> dict[str, Any]:
        ep_m = (df_f["date"] >= pd.Timestamp(EX_EPISODE_START)) & (df_f["date"] <= pd.Timestamp(EX_EPISODE_END))
        s_full = _summarize_window(df_f, sg0_df)
        s_exep = _summarize_window(df_f[~ep_m], sg0_df)
        s_exbse = _summarize_window(df_b, sg0_df)
        # Paired bootstrap on daily log-returns vs Primary B (Full & ex-ep)
        if not is_ref:
            lp = np.log1p(df_f["return_"].to_numpy(dtype=np.float64)) * TRADING_DAYS_PER_YEAR_CN
            lb = np.log1p(d_b_full["return_"].to_numpy(dtype=np.float64)) * TRADING_DAYS_PER_YEAR_CN
            bt_full = paired_stationary_bootstrap_mean_diff(lp, lb, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_DR11)
            bt_exep = paired_stationary_bootstrap_mean_diff(lp[~ep_m.to_numpy()], lb[~ep_m.to_numpy()], mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=SEED_DR11 + 1)
            p_g_full = float(bt_full["p_two_sided"])
            p_g_exep = float(bt_exep["p_two_sided"])
        else:
            p_g_full = p_g_exep = float("nan")
        # Matched-MDD static cash on Full 2022–2024
        mdd_cash_full = solve_static_cash_matched_mdd(d_b_full["return_"].to_numpy(dtype=np.float64), abs(s_full["mdd"]))
        return {
            "variant": label,
            "full": s_full,
            "ex_bse": s_exbse,
            "ex_ep": s_exep,
            "mean_sg0_wt": float(st_f["mean_sg0_wt"]),
            "mean_sg1_wt": float(st_f["mean_sg1_wt"]),
            "mean_sg2_wt": float(st_f["mean_sg2_wt"]),
            "ann_to_242": float(st_f["annual_turnover_242"]),
            "p_diff_logg_full": p_g_full,
            "p_diff_logg_exep": p_g_exep,
            "matched_mdd_cash_e": mdd_cash_full["e_matched"],
            "matched_mdd_cash_logg": mdd_cash_full["log_growth"],
            "matched_mdd_cash_calmar": mdd_cash_full["calmar"],
        }

    part_a_summary = [
        _part_a_row("Primary B (100/0)", d_b_full, d_b_exbse, st_b_full, is_ref=True),
        _part_a_row("(a1) B Liq-Balanced (33/33/34)", d_lb_full, d_lb_exbse, st_lb_full),
        _part_a_row("(a2) B sg0-Cap 50%", d_c50_full, d_c50_exbse, st_c50_full),
    ]

    # Common Post-Warmup OOS Comparison Table (ALL arms on exact same OOS dates >= first_oos_date!)
    oos_arm_specs = [
        ("Primary B (100/0 ref)", ref_100_f, ref_100_b, None),
        ("(a1) B Liq-Balanced (33/33/34)", d_lb_full[d_lb_full["date"] >= first_oos_date], d_lb_exbse[d_lb_exbse["date"] >= first_oos_date], None),
        ("(a2) B sg0-Cap 50%", d_c50_full[d_c50_full["date"] >= first_oos_date], d_c50_exbse[d_c50_exbse["date"] >= first_oos_date], None),
        ("CB Top-10 H=5 (4bp/side)", d_cb10_4bp[d_cb10_4bp["date"] >= first_oos_date], None, None),
        ("(b-i) WF B+CB MaxLogG", wf_logg_f, wf_logg_b, meta_wf_logg_f),
        ("(b-ii) WF B+CB MinCDaR95", wf_cdar_f, wf_cdar_b, meta_wf_cdar_f),
        ("(b-ref) Fixed 50/50 B+CB", ref_5050_f, ref_5050_b, {"mean_w_a_oos": 0.50, "min_w_a_oos": 0.50, "max_w_a_oos": 0.50}),
        ("(c) WF Const-Cash MaxLogG", wf_cash_f, wf_cash_b, meta_wf_cash_f),
    ]

    r_b_oos_ref = ref_100_f[oos_mask]["return_"].to_numpy(dtype=np.float64)
    r_b_oos_exep_ref = ref_100_f[exep_oos_mask]["return_"].to_numpy(dtype=np.float64)
    oos_summary_rows: list[dict[str, Any]] = []
    for lbl, df_f_in, df_b_in, meta_in in oos_arm_specs:
        sub_f = df_f_in[df_f_in["date"] >= first_oos_date].sort_values("date").reset_index(drop=True)
        ep_m = (sub_f["date"] >= pd.Timestamp(EX_EPISODE_START)) & (sub_f["date"] <= pd.Timestamp(EX_EPISODE_END))
        s_oos = _summarize_window(sub_f, sg0_df)
        s_exep = _summarize_window(sub_f[~ep_m], sg0_df)
        if df_b_in is not None:
            sub_b = df_b_in[df_b_in["date"] >= first_oos_date].sort_values("date").reset_index(drop=True)
            s_exbse = _summarize_window(sub_b, sg0_df)
        else:
            s_exbse = None
        mc_oos = solve_static_cash_matched_mdd(r_b_oos_ref, abs(s_oos["mdd"]))
        mc_exep = solve_static_cash_matched_mdd(r_b_oos_exep_ref, abs(s_exep["mdd"]))
        oos_summary_rows.append(
            {
                "variant": lbl,
                "oos": s_oos,
                "oos_exep": s_exep,
                "oos_exbse": s_exbse,
                "mean_w_b": float(meta_in["mean_w_a_oos"]) if meta_in is not None else float("nan"),
                "min_w_b": float(meta_in["min_w_a_oos"]) if meta_in is not None else float("nan"),
                "max_w_b": float(meta_in["max_w_a_oos"]) if meta_in is not None else float("nan"),
                "matched_cash_oos_e": mc_oos["e_matched"],
                "matched_cash_oos_logg": mc_oos["log_growth"],
                "matched_cash_oos_calmar": mc_oos["calmar"],
                "matched_cash_exep_logg": mc_exep["log_growth"],
            }
        )

    # Classification (descriptive only)
    b_oos = oos_summary_rows[0]["oos"]
    b_oos_ex = oos_summary_rows[0]["oos_exep"]
    cash_oos = oos_summary_rows[-1]["oos"]
    cash_oos_ex = oos_summary_rows[-1]["oos_exep"]

    qualified_candidates: list[str] = []
    partial_candidates: list[str] = []
    for row in oos_summary_rows:
        v = row["variant"]
        if v.startswith(("Primary", "CB Top-10", "(b-ref)", "(c)")):
            continue
        mdd_cut = 1.0 - abs(row["oos"]["mdd"]) / max(abs(b_oos["mdd"]), 1e-8)
        cal_beats_b_and_cash = (
            row["oos"]["calmar"] > b_oos["calmar"]
            and row["oos"]["calmar"] > cash_oos["calmar"]
            and row["oos_exep"]["calmar"] > b_oos_ex["calmar"]
            and row["oos_exep"]["calmar"] > cash_oos_ex["calmar"]
        )
        ctrl_ok = True
        if "(b-i)" in v:
            ctrl_ok = ctrl_results["RandCB_TopQ_Liq"]["max_log_growth"]["p_perm_calmar"] < 0.05
        elif "(b-ii)" in v:
            ctrl_ok = ctrl_results["RandCB_TopQ_Liq"]["min_cdar95"]["p_perm_calmar"] < 0.05

        if mdd_cut >= 0.20 and cal_beats_b_and_cash and ctrl_ok:
            qualified_candidates.append(v)
        elif mdd_cut >= 0.15:
            partial_candidates.append(v)

    if qualified_candidates:
        verdict = "LONG_ONLY_DD_REDUCTION_CANDIDATE"
    elif partial_candidates:
        verdict = "PARTIAL_TRADEOFF"
    else:
        verdict = "NO_IMPROVEMENT"

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr11_end")
    rss_now = tree_rss_gib()

    # Save JSON + daily returns CSV
    summary_payload = {
        "test_id": "DR11",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "qualified_candidates": qualified_candidates,
        "partial_candidates": partial_candidates,
        "first_oos_date": str(first_oos_date.date()),
        "n_oos_days": int(meta_wf_logg_f["n_oos_days"]),
        "primary_b_parity_max_nav_diff": max_nav_diff,
        "cb_4bp_stats": st_cb10_4bp,
        "b_cb_correlation_full": corr_full,
        "b_cb_correlation_exbse": corr_exbse,
        "part_a_summary": part_a_summary,
        "oos_summary_rows": oos_summary_rows,
        "wf_meta": {
            "wf_logg": meta_wf_logg_f,
            "wf_cdar": meta_wf_cdar_f,
            "wf_cash": meta_wf_cash_f,
        },
        "wf_nofee_sensitivity": {
            "wf_logg_oos": _summarize_window(wf_logg_f_nofee[oos_mask], sg0_df),
            "wf_cdar_oos": _summarize_window(wf_cdar_f_nofee[oos_mask], sg0_df),
        },
        "random_cb_controls": ctrl_results,
        "elapsed_sec": round(elapsed, 2),
        "rss_gib": round(rss_now, 3),
    }
    (RESULTS_DIR / "dr11_summary.json").write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")

    # Save aligned daily return table
    daily_out = pd.DataFrame(
        {
            "date": dts_f,
            "is_oos": oos_mask,
            "r_b_primary": rb_f,
            "r_cb_top10_4bp": rcb_f,
            "r_wf_b_cb_maxlogg": wf_logg_f["return_"].to_numpy(),
            "w_b_wf_maxlogg": wf_logg_f["w_a"].to_numpy(),
            "r_wf_b_cb_mincdar95": wf_cdar_f["return_"].to_numpy(),
            "w_b_wf_mincdar95": wf_cdar_f["w_a"].to_numpy(),
            "r_fixed_50_50": ref_5050_f["return_"].to_numpy(),
            "r_wf_const_cash_maxlogg": wf_cash_f["return_"].to_numpy(),
            "w_b_wf_cash": wf_cash_f["w_a"].to_numpy(),
        }
    )
    daily_out.to_csv(RESULTS_DIR / "dr11_daily_returns.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Write REPORT.md (Opening Fixed-242 Returns Table + All Sections)
    # ------------------------------------------------------------------
    lines = [
        "# DR11 — Long-Only Drawdown Reduction Report",
        "",
        f"- **Verdict:** **`{verdict}`** (Qualified descriptive candidates: `{qualified_candidates if qualified_candidates else 'None'}`; Partial tradeoffs: `{partial_candidates if partial_candidates else 'None'}`).",
        "- **Governance & data discipline:** **`2022–2024` is already spent across stock (`C1_POS`, Module B) and CB (`l7/cbx`) work, so ALL results in DR11 are strictly descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load; zero interpolation; no futures/shorting; fixed **242-day / calendar-time / actual-year** annualisation (`common/report.py`).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR11/PREREG.md) (`sha256`: `{prereg_sha}`).",
        f"- **Walk-forward OOS window:** Expanding window, monthly re-estimated from strictly `<= t-1` with minimum `120` prior trading days -> active OOS window starts **`{first_oos_date.date()}`** (`{meta_wf_logg_f['n_oos_days']}` trading days, `{meta_wf_logg_f['n_rebalances']}` monthly re-estimations). Full 2022–2024 tables use `w_B = 1.0` during the initial 120-day warmup (`2022-01..2022-07`); exact pure-OOS comparisons are in §3.",
        "",
        "## 1. Opening Returns Table (Full 2022–2024 Three Lenses + Per Year, Fixed 242-Day / Actual-Yr)",
        "",
        "*(Walk-forward rows hold `w_B = 1.0` during the 120-day warmup in 2022 H1; see §3 for the pure post-warmup OOS comparison across all arms on identical dates.)*",
        "",
        format_three_lens_returns_table(opening_rows),
        "",
        "## 2. Part (a) — Liquidity-Balanced B (`M/3` per Tercile) & `sg0 <= 50%` Cap vs Primary B",
        "",
        f"Exact Primary B parity check vs `common.ledger.run_loser_exit_ledger`: max `|ΔNAV| = {max_nav_diff:.2e}` RMB.",
        "",
        "| Variant | Mean `sg0`/`sg1`/`sg2` Wt | Full Log-G (`p` vs B) | Full MDD | Full Calmar | Full `sg0 β` | `ex-BSE` Log-G / MDD / `sg0 β` | `ex-ep` Log-G (`p` vs B) / MDD / Calmar | Ann. TO (242) | Static Cash @ Same Full MDD (`e*`, Log-G, Calmar) |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for r in part_a_summary:
        wt_s = f"{r['mean_sg0_wt']*100:.1f}% / {r['mean_sg1_wt']*100:.1f}% / {r['mean_sg2_wt']*100:.1f}%"
        p_f = "ref" if not np.isfinite(r["p_diff_logg_full"]) else f"p={r['p_diff_logg_full']:.4f}"
        p_e = "ref" if not np.isfinite(r["p_diff_logg_exep"]) else f"p={r['p_diff_logg_exep']:.4f}"
        lines.append(
            f"| **{r['variant']}** | {wt_s} | {_fmt_pct(r['full']['log_growth'])} (`{p_f}`) | {_fmt_pct(r['full']['mdd'])} | "
            f"{_fmt_num(r['full']['calmar'])} | {r['full']['sg0_beta']:.3f} | "
            f"{_fmt_pct(r['ex_bse']['log_growth'])} / {_fmt_pct(r['ex_bse']['mdd'])} / {r['ex_bse']['sg0_beta']:.3f} | "
            f"{_fmt_pct(r['ex_ep']['log_growth'])} (`{p_e}`) / {_fmt_pct(r['ex_ep']['mdd'])} / {_fmt_num(r['ex_ep']['calmar'])} | "
            f"{r['ann_to_242']:.2f}x | `e={r['matched_mdd_cash_e']:.2f}`, {_fmt_pct(r['matched_mdd_cash_logg'])}, {_fmt_num(r['matched_mdd_cash_calmar'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Part (b) & (c) — B + CB Sleeve (`4 bp/side`) Correlation, Walk-Forward Optimisers & Constant-Cash Benchmark",
            "",
            f"### 3.1 Daily Return Correlation: Primary B vs CB Top-10 H=5 (`4.0 bp/side`, RT = `{st_cb10_4bp['weighted_rt_bps']:.2f} bps`, Ann. TO = `{st_cb10_4bp['annual_turnover_242']:.2f}x`)",
            "",
            "| Lens / Year | Days | Pearson (All) | Spearman (All) | B Worst-10% Days (`N`, Thresh) | Pearson (Worst 10%) | Spearman (Worst 10%) | Mean B on Worst 10% | Mean CB on Worst 10% | CB > 0% Share | Pearson (Worst 5%) | Mean CB on Worst 5% |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k_lbl, c_dict in [
        ("Full (2022–2024)", corr_full["Full"]),
        ("ex-BSE (B_exbse vs CB)", corr_exbse["Full"]),
        ("ex-2024-09..11", corr_full["ex-2024-09..11"]),
        ("2022", corr_full["2022"]),
        ("2023", corr_full["2023"]),
        ("2024", corr_full["2024"]),
    ]:
        lines.append(
            f"| **{k_lbl}** | {c_dict['n_days']} | {c_dict['pearson_all']:+.3f} | {c_dict['spearman_all']:+.3f} | "
            f"{c_dict['n_worst10']} (`<={c_dict['b_worst10_thresh_pct']:+.2f}%`) | {c_dict['pearson_worst10']:+.3f} | "
            f"{c_dict['spearman_worst10']:+.3f} | {c_dict['mean_b_on_worst10_pct']:+.2f}% | "
            f"{c_dict['mean_cb_on_worst10_pct']:+.2f}% | {c_dict['cb_pos_frac_on_worst10']*100:.1f}% | "
            f"{c_dict['pearson_worst05']:+.3f} | {c_dict['mean_cb_on_worst05_pct']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            f"### 3.2 Pure Post-Warmup OOS Comparison (`{first_oos_date.date()}` – `2024-12-31`, `{meta_wf_logg_f['n_oos_days']}` Trading Days)",
            "",
            "All arms evaluated on the exact same post-warmup OOS dates (monthly sleeve rebalance costs: `10 bp` equity + `4 bp` CB one-way).",
            "",
            "| Variant | Mean `w_B` (Min–Max) | OOS CAGR (242 / Cal) | OOS Log-G | OOS MDD | OOS CDaR95 | OOS Calmar | OOS Sharpe | OOS `sg0 β` | `ex-ep` OOS Log-G / MDD / Calmar | Static Cash @ Same OOS MDD (`e*`, Log-G, Calmar) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in oos_summary_rows:
        wb_s = (
            f"{row['mean_w_b']*100:.1f}% ({row['min_w_b']*100:.0f}%–{row['max_w_b']*100:.0f}%)"
            if np.isfinite(row["mean_w_b"])
            else "100% (stock)" if "CB Top-10" not in row["variant"] else "0% (CB)"
        )
        o = row["oos"]
        oe = row["oos_exep"]
        lines.append(
            f"| **{row['variant']}** | {wb_s} | {_fmt_pct(o['cagr'])} / {_fmt_pct(o['cagr_cal'])} | {_fmt_pct(o['log_growth'])} | "
            f"{_fmt_pct(o['mdd'])} | {_fmt_pct(-o['cdar95'])} | {_fmt_num(o['calmar'])} | {o['sharpe']:.3f} | {o['sg0_beta']:.3f} | "
            f"{_fmt_pct(oe['log_growth'])} / {_fmt_pct(oe['mdd'])} / {_fmt_num(oe['calmar'])} | "
            f"`e={row['matched_cash_oos_e']:.2f}`, {_fmt_pct(row['matched_cash_oos_logg'])}, {_fmt_num(row['matched_cash_oos_calmar'])} |"
        )

    nf_l = summary_payload["wf_nofee_sensitivity"]["wf_logg_oos"]
    nf_c = summary_payload["wf_nofee_sensitivity"]["wf_cdar_oos"]
    lines.extend(
        [
            "",
            f"- **Monthly sleeve-rebalance friction check (0 bp vs 10bp/4bp):** `WF MaxLogG` friction-free OOS Log-G = `{_fmt_pct(nf_l['log_growth'])}` (vs `{_fmt_pct(obs_wf_logg_oos['log_growth'])}` net); `WF MinCDaR95` friction-free OOS Log-G = `{_fmt_pct(nf_c['log_growth'])}` (vs `{_fmt_pct(obs_wf_cdar_oos['log_growth'])}` net).",
            "",
            f"### 3.3 Random CB Sleeve Controls (`B = {N_RAND_CB_REPS}` Replicates Each, Exact Same Walk-Forward Optimiser, Post-Warmup OOS)",
            "",
            "| Control Pool (N=10, H=5, 4bp/side) | Solo CB Med Log-G / MDD | WF Obj | Obs Log-G vs Ctrl Med (`[q05, q95]`, `p_perm`) | Obs Calmar vs Ctrl Med (`p_perm`) | Obs CDaR95 vs Ctrl Med (`p_perm`) | `ex-ep` Obs Log-G vs Ctrl Med (`p_perm`) | Ctrl Med `w_B` |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for cname, cdat in ctrl_results.items():
        solo_s = f"{_fmt_pct(cdat['solo_cb_med_log_growth'])} / {_fmt_pct(cdat['solo_cb_med_mdd'])}"
        for obj_key, obj_lbl, obs_o, obs_e in [
            ("max_log_growth", "MaxLogG", obs_wf_logg_oos, obs_wf_logg_exep),
            ("min_cdar95", "MinCDaR95", obs_wf_cdar_oos, obs_wf_cdar_exep),
        ]:
            d = cdat[obj_key]
            lines.append(
                f"| **{cname}** | {solo_s} | {obj_lbl} | "
                f"{_fmt_pct(obs_o['log_growth'])} vs {_fmt_pct(d['med_log_growth'])} (`[{_fmt_pct(d['q05_log_growth'])}, {_fmt_pct(d['q95_log_growth'])}]`, `p={d['p_perm_log_growth']:.4f}`) | "
                f"{_fmt_num(obs_o['calmar'])} vs {_fmt_num(d['med_calmar'])} (`p={d['p_perm_calmar']:.4f}`) | "
                f"{_fmt_pct(-obs_o['cdar95'])} vs {_fmt_pct(-d['med_cdar95'])} (`p={d['p_perm_cdar95_lower']:.4f}`) | "
                f"{_fmt_pct(obs_e['log_growth'])} vs {_fmt_pct(d['med_exep_log_growth'])} (`p={d['p_perm_exep_log_growth']:.4f}`) | "
                f"{d['med_mean_w_a']*100:.1f}% |"
            )

    lines.extend(
        [
            "",
            "### 3.4 Walk-Forward Weight Path Summary (Monthly Expanding-Window Estimates)",
            "",
            "| Month | Hist Days | `WF B+CB MaxLogG` `w_B` | `WF B+CB MinCDaR95` `w_B` | `WF Const-Cash MaxLogG` `w_B` |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r_l, r_c, r_k in zip(meta_wf_logg_f["rebal_log"], meta_wf_cdar_f["rebal_log"], meta_wf_cash_f["rebal_log"]):
        lines.append(
            f"| {r_l['date'][:7]} | {r_l['hist_days']} | {r_l['w_a_target']*100:.0f}% | {r_c['w_a_target']*100:.0f}% | {r_k['w_a_target']*100:.0f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Artifacts",
            "",
            "- [`dr11_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR11/results/dr11_summary.json)",
            "- [`dr11_daily_returns.csv`](file:///D:/quant/research_reframe/l7/dr/DR11/results/dr11_daily_returns.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 7. Log to attempts.jsonl, ideas.csv, experiments.csv (dynamically pick next free IDs!)
    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    p_lb = part_a_summary[1]
    p_c50 = part_a_summary[2]
    log_attempt(
        "l7_dr",
        {
            "test_id": "DR11",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "qualified_candidates": qualified_candidates,
            "b_full_logg": part_a_summary[0]["full"]["log_growth"],
            "b_full_mdd": part_a_summary[0]["full"]["mdd"],
            "b_full_sg0_beta": part_a_summary[0]["full"]["sg0_beta"],
            "liqbal_full_logg": p_lb["full"]["log_growth"],
            "liqbal_full_mdd": p_lb["full"]["mdd"],
            "liqbal_full_sg0_beta": p_lb["full"]["sg0_beta"],
            "cap50_full_logg": p_c50["full"]["log_growth"],
            "cap50_full_mdd": p_c50["full"]["mdd"],
            "cap50_full_sg0_beta": p_c50["full"]["sg0_beta"],
            "b_cb_corr_all": corr_full["Full"]["pearson_all"],
            "b_cb_corr_worst10": corr_full["Full"]["pearson_worst10"],
            "wf_logg_oos_logg": obs_wf_logg_oos["log_growth"],
            "wf_logg_oos_mdd": obs_wf_logg_oos["mdd"],
            "wf_logg_oos_calmar": obs_wf_logg_oos["calmar"],
            "wf_cdar_oos_logg": obs_wf_cdar_oos["log_growth"],
            "wf_cdar_oos_mdd": obs_wf_cdar_oos["mdd"],
            "wf_cdar_oos_calmar": obs_wf_cdar_oos["calmar"],
            "wf_cash_oos_logg": cash_oos["log_growth"],
            "wf_cash_oos_mdd": cash_oos["mdd"],
            "ctrl_topq_liq_cdar_p_calmar": ctrl_results["RandCB_TopQ_Liq"]["min_cdar95"]["p_perm_calmar"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="架构师 (DR11 纯多头降回撤)",
        category="风控/纯多头降回撤与跨资产配置",
        content="DR11 无期货纯多头降回撤对比：(a) 流动性三分位均衡B(M/3)与sg0<=50%上限；(b) B+转债C1_POS Top-10 H5(4bp/边)月度扩展窗滚动优化(最大对数增长/最小CDaR95)+随机转债对照；(c) 滚动优化固定现金比例基准",
        status="已测-描述(成立)" if verdict == "LONG_ONLY_DD_REDUCTION_CANDIDATE" else "已测-中性",
        related_exps=exp_id,
        summary=(
            f"DR11 {verdict}: (a) LiqBal Full g={p_lb['full']['log_growth']*100:+.2f}% MDD={p_lb['full']['mdd']*100:.2f}% sg0β={p_lb['full']['sg0_beta']:.2f} "
            f"(B: g={part_a_summary[0]['full']['log_growth']*100:+.2f}% MDD={part_a_summary[0]['full']['mdd']*100:.2f}% β={part_a_summary[0]['full']['sg0_beta']:.2f}); "
            f"(b) B-CB corr={corr_full['Full']['pearson_all']:+.2f}(worst10% {corr_full['Full']['pearson_worst10']:+.2f}); "
            f"OOS WF MaxLogG g={obs_wf_logg_oos['log_growth']*100:+.2f}% MDD={obs_wf_logg_oos['mdd']*100:.2f}% Cal={obs_wf_logg_oos['calmar']:+.2f}, "
            f"MinCDaR95 g={obs_wf_cdar_oos['log_growth']*100:+.2f}% MDD={obs_wf_cdar_oos['mdd']*100:.2f}% Cal={obs_wf_cdar_oos['calmar']:+.2f} "
            f"(RandCB TopQ Liq p_cal={ctrl_results['RandCB_TopQ_Liq']['min_cdar95']['p_perm_calmar']:.4f}); "
            f"(c) WF Cash g={cash_oos['log_growth']*100:+.2f}% MDD={cash_oos['mdd']*100:.2f}%"
        ),
        next_step="若2025盲测前选定纯多头降回撤架构，按DR11最优候选锁参数",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR11 纯多头降回撤对比(流动性均衡B / B+CB 4bp滚动优化+随机对照 / 滚动现金基准)",
        ideas=idea_id,
        metric="三口径+分年(242日/实际年)及OOS窗(>=120d)对数增长/MDD/CDaR95/Calmar/sg0-beta与随机CB对照",
        result=(
            f"LiqBal g={p_lb['full']['log_growth']*100:+.2f}% MDD={p_lb['full']['mdd']*100:.2f}% β={p_lb['full']['sg0_beta']:.2f}; "
            f"OOS WF MaxLogG g={obs_wf_logg_oos['log_growth']*100:+.2f}% MDD={obs_wf_logg_oos['mdd']*100:.2f}%, "
            f"MinCDaR95 g={obs_wf_cdar_oos['log_growth']*100:+.2f}% MDD={obs_wf_cdar_oos['mdd']*100:.2f}% Cal={obs_wf_cdar_oos['calmar']:+.2f}"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR11] Complete in {elapsed:.1f}s | Verdict={verdict} | Logged {idea_id}/{exp_id}", flush=True)


if __name__ == "__main__":
    main()
