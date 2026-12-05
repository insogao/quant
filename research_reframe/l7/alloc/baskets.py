"""Strictly causal monthly-rebalanced Top-10 PIT SW-L1 sector basket ledger (2014–2024).

Implements PREREG.md §2 and L7_ALLOC_SYNTHESIS_v0.2.md Ruling 2:
- Rebuilds disjoint PIT SW-L1 Top-10 sector baskets from `daily_ext_2011_2019.parquet`
  and `panel.parquet` strictly < 2025-01-01.
- Monthly selection at close of month-end `t_reb` using ONLY data <= `t_reb` (zero day-t
  suspension look-ahead); execution at open of `t_reb + 1` with exact `decision_v3` /
  `p0_1_tick_cost` fees (tick half-spread, 2bp commission + 5 RMB min, date-aware stamp duty,
  sqrt impact), 100/200-share lots, opening limit-up buy blocks, and one-price limit-down /
  suspension sell blocks.
- Suspensions remain NULL in raw data (never interpolated, never zero return). Held shares
  in a buy-and-hold basket carry last traded adjusted mark until resumption and realize the
  exact suspension-gap P&L on resumption day.
- Streams one calendar year at a time with a compact 65-trading-day carry buffer to keep
  peak RSS well below 5.0 GiB.
"""
from __future__ import annotations

import datetime as dt
import gc
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...data.ext_build.cleaning import (
    HARD_CUTOFF_DATE,
    SW_RECODE_MAP,
    attach_sw_pit_unified,
    clean_raw_daily_frame,
)
from ...decision_v2 import COMPONENTS, at_limit
from ...decision_v3 import _lot_round_buy, compute_buy_value, compute_fees
from ..roles.config import SW_L1_META
from .config import (
    ALLOC_SECTOR_TICKET_VAL,
    BASKET_CAPITAL,
    BASKET_TOP_K,
    BIG6_BANKS,
    DAILY_EXT_PATH,
    MARKET_DAILY_PATH,
    PANEL_PATH,
    STAMP_CUT_DATE,
    STOCK_WARMUP_START,
    SW2014_START_DATE,
    SW2021_START_DATE,
    SW_PIT_PATH,
    TRAIL_AMT_WINDOW,
    assert_strict_pre_2025,
    check_rss,
)

CARRY_DAYS: int = 65  # >= 60 trading days for trailing 60d amount + vol20 + prev_close


def load_calendar_2013_2024() -> pl.DataFrame:
    """Load canonical trading calendar from `market_daily_2011_2024.parquet` strictly < 2025-01-01."""
    cal = (
        pl.scan_parquet(MARKET_DAILY_PATH)
        .filter(
            (pl.col("scope") == "market")
            & (pl.col("date") >= pl.lit(STOCK_WARMUP_START))
            & (pl.col("date") < pl.lit(HARD_CUTOFF_DATE))
        )
        .select(pl.col("date").cast(pl.Date))
        .unique()
        .sort("date")
        .with_row_index("day_id")
        .with_columns(pl.col("day_id").cast(pl.Int32))
        .collect()
    )
    assert_strict_pre_2025(cal, "alloc_calendar")
    return cal


def _load_sw_pit_pre_cutoff() -> pl.DataFrame:
    sw = (
        pl.scan_parquet(SW_PIT_PATH)
        .filter(pl.col("start_date") < pl.lit(HARD_CUTOFF_DATE))
        .collect(engine="streaming")
    )
    assert_strict_pre_2025(sw, "sw_pit", date_col="start_date")
    return sw


def _load_clean_tradable_year(
    year: int,
    cal_map: pl.DataFrame,
    sw_pit: pl.DataFrame,
) -> pl.DataFrame:
    """Load one year of cleaned tradable A-share rows strictly < 2025-01-01.

    Suspended / non-tradable rows are excluded here (represented as NULL / absent in the
    sparse tradable table; NEVER forward-filled and NEVER assigned zero returns).
    """
    assert 2013 <= year <= 2024, f"Refusing out-of-range year {year}"
    lo = max(STOCK_WARMUP_START, dt.date(year, 1, 1))
    hi = min(dt.date(year + 1, 1, 1), HARD_CUTOFF_DATE)

    if year <= 2019:
        raw = (
            pl.scan_parquet(DAILY_EXT_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select(
                "symbol",
                "date",
                "is_tradable",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "adj_factor",
                "sw_l1",
                "suspect_action_v2",
            )
            .collect(engine="streaming")
        )
        assert_strict_pre_2025(raw, f"daily_ext_{year}")
        valid = (
            pl.col("is_tradable").fill_null(False)
            & pl.col("open").is_finite() & (pl.col("open") > 0.0)
            & pl.col("high").is_finite() & (pl.col("high") > 0.0)
            & pl.col("low").is_finite() & (pl.col("low") > 0.0)
            & pl.col("close").is_finite() & (pl.col("close") > 0.0)
            & pl.col("volume").is_finite() & (pl.col("volume") > 0.0)
            & pl.col("amount").is_finite() & (pl.col("amount") > 0.0)
            & pl.col("adj_factor").is_finite() & (pl.col("adj_factor") > 0.0)
        )
        df = raw.filter(valid).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("adj_factor").cast(pl.Float64),
            pl.col("sw_l1").cast(pl.Utf8),
            pl.col("suspect_action_v2").fill_null(False).cast(pl.Boolean).alias("suspect"),
        )
    else:
        raw = (
            pl.scan_parquet(PANEL_PATH)
            .filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") < pl.lit(hi)))
            .select(
                "symbol",
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "amount",
                "factor",
                "suspect_action",
            )
            .collect(engine="streaming")
        )
        assert_strict_pre_2025(raw, f"panel_{year}")
        cleaned, _ = clean_raw_daily_frame(raw, cutoff=HARD_CUTOFF_DATE)
        valid = (
            pl.col("open").is_finite() & (pl.col("open") > 0.0)
            & pl.col("high").is_finite() & (pl.col("high") > 0.0)
            & pl.col("low").is_finite() & (pl.col("low") > 0.0)
            & pl.col("close").is_finite() & (pl.col("close") > 0.0)
            & pl.col("volume").is_finite() & (pl.col("volume") > 0.0)
            & pl.col("amount").is_finite() & (pl.col("amount") > 0.0)
            & pl.col("factor").is_finite() & (pl.col("factor") > 0.0)
        )
        trad = cleaned.filter(valid).select(
            pl.col("symbol").cast(pl.Utf8),
            pl.col("date").cast(pl.Date),
            pl.col("open").cast(pl.Float64),
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("factor").cast(pl.Float64).alias("adj_factor"),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean).alias("suspect"),
        )
        trad = attach_sw_pit_unified(trad, sw_pit, recode_map=SW_RECODE_MAP, cutoff=HARD_CUTOFF_DATE)
        df = trad.select(
            "symbol", "date", "open", "high", "low", "close", "amount", "adj_factor", "sw_l1", "suspect"
        )

    out = df.join(cal_map, on="date", how="inner").select(
        "symbol", "date", "day_id", "open", "high", "low", "close", "amount", "adj_factor", "sw_l1", "suspect"
    )
    return out.sort(["symbol", "day_id"])


def compute_causal_stock_features(
    comb: pl.DataFrame,
    *,
    trail_window: int = TRAIL_AMT_WINDOW,
) -> pl.DataFrame:
    """Compute strictly causal features up to and including day `t` on a contiguous block.

    - `trail_amt_60d(t)`: exact sum of `amount` over calendar trading days `[day_id - 59, day_id]`.
      Used at close of `t_reb` to select Top-10 for execution at open of `t_reb + 1` (so strictly
      `<= t_reb` / `< t_exec`, zero look-ahead!).
    - `vol20_prev(t)` and `amt20_prev(t)`: rolling 20-tradable-day volatility of contiguous
      1-day adjusted returns and mean daily amount strictly shifted by 1 (`<= t - 1`) for
      execution cost inputs on day `t`.
    - `vol20_close(t)` and `amt20_close(t)`: same as of close `t` (for computing causal
      allocation-layer fee estimates at close `t_reb` for next-day execution).
    - `ref_close(t)`: exact `decision_v2` adjusted limit-price reference `prev_close * prev_factor / factor`.
    - `prev_day_id(t)`: previous tradable `day_id` of the same symbol (detects resumption gaps).
    """
    if len(comb) == 0:
        return comb

    work = comb.sort(["symbol", "day_id"]).with_columns(
        (pl.col("close") * pl.col("adj_factor")).alias("adj_close"),
    )
    work = work.with_columns(
        pl.col("day_id").shift(1).over("symbol").alias("_prev_day_id"),
        pl.col("close").shift(1).over("symbol").alias("_prev_close"),
        pl.col("adj_factor").shift(1).over("symbol").alias("_prev_factor"),
        pl.col("adj_close").shift(1).over("symbol").alias("_prev_adj_close"),
        pl.col("suspect").shift(1).over("symbol").fill_null(False).alias("_prev_suspect"),
    )
    is_contig = (
        pl.col("_prev_day_id").is_not_null()
        & ((pl.col("day_id") - pl.col("_prev_day_id")) == 1)
        & (~pl.col("suspect"))
        & (~pl.col("_prev_suspect"))
        & pl.col("_prev_adj_close").is_finite()
        & (pl.col("_prev_adj_close") > 0.0)
    )
    work = work.with_columns(
        pl.when(is_contig)
        .then(pl.col("adj_close") / pl.col("_prev_adj_close") - 1.0)
        .otherwise(None)
        .cast(pl.Float64)
        .alias("ret_1d"),
        pl.when(
            pl.col("_prev_close").is_finite()
            & (pl.col("_prev_close") > 0.0)
            & pl.col("_prev_factor").is_finite()
            & (pl.col("_prev_factor") > 0.0)
            & pl.col("adj_factor").is_finite()
            & (pl.col("adj_factor") > 0.0)
        )
        .then(pl.col("_prev_close") * pl.col("_prev_factor") / pl.col("adj_factor"))
        .otherwise(None)
        .cast(pl.Float64)
        .alias("ref_close"),
    )
    work = work.with_columns(
        pl.col("ret_1d").rolling_std(window_size=20, min_samples=10).over("symbol").alias("vol20_close"),
        pl.col("amount").rolling_mean(window_size=20, min_samples=10).over("symbol").alias("amt20_close"),
    )
    work = work.with_columns(
        pl.col("vol20_close").shift(1).over("symbol").alias("vol20_prev"),
        pl.col("amt20_close").shift(1).over("symbol").alias("amt20_prev"),
    )

    # Exact calendar-day inclusive trailing 60d amount: sum over [day_id - 59, day_id]
    min_day = int(work["day_id"].min())
    max_day = int(work["day_id"].max())
    n_days = max_day - min_day + 1
    syms = work["symbol"].unique().sort().to_list()
    sym_to_idx = {s: i for i, s in enumerate(syms)}
    n_sym = len(syms)

    day_arr = work["day_id"].to_numpy() - min_day
    sym_arr = np.fromiter((sym_to_idx[s] for s in work["symbol"].to_list()), dtype=np.int32, count=len(work))
    amt_arr = work["amount"].to_numpy().astype(np.float64, copy=False)
    amt_arr = np.where(np.isfinite(amt_arr) & (amt_arr > 0.0), amt_arr, 0.0)

    # cs[d + 1, s] = sum_{k <= d} amount[k, s]
    cs = np.zeros((n_days + 1, n_sym), dtype=np.float64)
    np.add.at(cs[1:], (day_arr, sym_arr), amt_arr)
    np.cumsum(cs, axis=0, out=cs)

    hi_idx = day_arr + 1  # inclusive of day_id
    lo_idx = np.maximum(0, day_arr - trail_window + 1)  # inclusive of day_id - 59
    trail_amt = cs[hi_idx, sym_arr] - cs[lo_idx, sym_arr]
    del cs

    return work.with_columns(pl.Series("trail_amt_60d", trail_amt, dtype=pl.Float64)).drop(
        ["_prev_close", "_prev_factor", "_prev_adj_close", "_prev_suspect"]
    )


def select_top_k_per_sector_at_close(
    day_df: pl.DataFrame,
    *,
    top_k: int = BASKET_TOP_K,
    valid_codes: set[str] | None = None,
) -> dict[str, list[str]]:
    """Strictly causal Top-K selection per SW-L1 sector at close of rebalance day `t_reb`.

    Uses ONLY stocks tradable on `t_reb` with finite positive `trail_amt_60d` and not `suspect`.
    NEVER inspects day `t_reb + 1` tradability or returns!
    Deterministic tie-break: `trail_amt_60d` descending, `symbol` ascending.
    """
    elig = day_df.filter(
        pl.col("sw_l1").is_not_null()
        & (~pl.col("suspect"))
        & pl.col("trail_amt_60d").is_finite()
        & (pl.col("trail_amt_60d") > 0.0)
    )
    if valid_codes is not None:
        elig = elig.filter(pl.col("sw_l1").is_in(list(valid_codes)))
    if len(elig) == 0:
        return {}

    ranked = (
        elig.sort(["sw_l1", "trail_amt_60d", "symbol"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("sw_l1").alias("_rank"))
        .filter(pl.col("_rank") <= top_k)
    )
    out: dict[str, list[str]] = {}
    for grp in ranked.partition_by("sw_l1", as_dict=False):
        code = str(grp["sw_l1"][0])
        out[code] = grp["symbol"].to_list()
    return out


def compute_causal_basket_alloc_cost_rates(
    symbols: list[str],
    day_lookup: dict[str, tuple[float, float, float, float, float, float, float, float, float, float, bool]],
    exec_date: dt.date,
    ticket_val: float = ALLOC_SECTOR_TICKET_VAL,
) -> tuple[float, float]:
    """Compute causal (buy_rate, sell_rate) for allocating into/out of a basket on `exec_date`.

    Evaluates exact `decision_v3.compute_fees(..., spread_mode='tick')` on each constituent
    using strictly `t_reb` close price, `vol20_close`, and `amt20_close`.
    """
    if not symbols:
        return 0.0012, 0.0022 if exec_date < STAMP_CUT_DATE else 0.0017
    buy_rates: list[float] = []
    sell_rates: list[float] = []
    for s in symbols:
        rec = day_lookup.get(s)
        if rec is None:
            continue
        # tuple layout: (open, high, low, close, adj_factor, ref_close, vol20_prev, amt20_prev, vol20_close, amt20_close, suspect)
        px = rec[3]
        sigma = rec[8] if np.isfinite(rec[8]) and rec[8] > 0.0 else 0.02
        amt = rec[9] if np.isfinite(rec[9]) and rec[9] > 0.0 else 1e8
        fb = compute_fees(ticket_val, sigma, amt, False, exec_date, price=px, spread_mode="tick")
        fs = compute_fees(ticket_val, sigma, amt, True, exec_date, price=px, spread_mode="tick")
        buy_rates.append(sum(fb.values()) / ticket_val)
        sell_rates.append(sum(fs.values()) / ticket_val)
    if not buy_rates:
        return 0.0012, 0.0022 if exec_date < STAMP_CUT_DATE else 0.0017
    return float(np.mean(buy_rates)), float(np.mean(sell_rates))


@dataclass
class BasketLedger:
    """Self-contained buy-and-hold monthly-rebalanced stock ledger for one sector basket."""

    basket_id: str
    capital: float = BASKET_CAPITAL
    cash: float = BASKET_CAPITAL
    # pos[sym] = {"qty_adj": float, "last_px": float, "last_sigma": float, "last_amt": float, "last_day_id": int}
    pos: dict[str, dict[str, float]] = field(default_factory=dict)
    pending_sells: set[str] = field(default_factory=set)
    started: bool = False
    retired: bool = False
    prev_nav: float = BASKET_CAPITAL
    total_buy_notional: float = 0.0
    total_sell_notional: float = 0.0
    total_buy_fee: float = 0.0
    total_sell_fee: float = 0.0
    fee_components: dict[str, float] = field(default_factory=lambda: dict.fromkeys(COMPONENTS, 0.0))
    n_buys: int = 0
    n_sells: int = 0
    n_blocked_buy: int = 0
    n_blocked_sell: int = 0
    n_small_lot_buy: int = 0
    n_suspension_hold_days: int = 0
    n_resumption_events: int = 0
    n_stale_settled: int = 0
    stale_settled_notional: float = 0.0
    resumption_gap_returns: list[float] = field(default_factory=list)
    max_identity_err: float = 0.0
    stale_settle_days: int = 60

    def step_day(
        self,
        date: dt.date,
        day_id: int,
        day_lookup: dict[str, tuple[float, float, float, float, float, float, float, float, float, float, bool]],
        target_symbols: list[str] | None,
        retire_now: bool = False,
    ) -> dict[str, Any] | None:
        """Advance basket ledger by one trading day.

        - If `target_symbols` is not None, executes a monthly rebalance at the OPEN of `date`
          (decisions were made strictly at close of `date - 1`).
        - If `retire_now` is True, liquidates all tradable holdings at the OPEN of `date` and
          marks basket retired thereafter.
        - Returns daily record dict, or None if basket is not yet started / already retired.
        """
        if self.retired:
            return None
        if not self.started:
            if target_symbols is None or len(target_symbols) == 0:
                return None
            self.started = True
            self.cash = float(self.capital)
            self.prev_nav = float(self.capital)

        # Helper to mark stock at open or close (carry last traded adjusted mark when suspended)
        def _mark_px(sym: str, col_idx: int) -> tuple[float, bool]:
            rec = day_lookup.get(sym)
            if rec is not None:
                px = rec[col_idx] * rec[4]  # raw_price * adj_factor
                if np.isfinite(px) and px > 0.0:
                    return float(px), True
            return float(self.pos[sym]["last_px"]), False

        def _cost_inputs(sym: str) -> tuple[float, float]:
            rec = day_lookup.get(sym)
            if rec is not None:
                sig = rec[6] if np.isfinite(rec[6]) and rec[6] > 0.0 else self.pos.get(sym, {}).get("last_sigma", 0.02)
                amt = rec[7] if np.isfinite(rec[7]) and rec[7] > 0.0 else self.pos.get(sym, {}).get("last_amt", 1e8)
                return float(sig), float(amt)
            p = self.pos.get(sym, {})
            return float(p.get("last_sigma", 0.02)), float(p.get("last_amt", 1e8))

        def _can_sell_open(sym: str) -> bool:
            rec = day_lookup.get(sym)
            if rec is None:
                return False
            op, hi, lo, _, fac, ref_c = rec[0], rec[1], rec[2], rec[3], rec[4], rec[5]
            if not (np.isfinite(op) and op > 0.0 and np.isfinite(fac) and fac > 0.0):
                return False
            oneprice = (hi == lo)
            lower_lim = at_limit(sym, date, op, ref_c, up=False, mode="price_band")
            if oneprice and lower_lim:
                return False
            return True

        def _can_buy_open(sym: str) -> bool:
            rec = day_lookup.get(sym)
            if rec is None:
                return False
            op, hi, lo, _, fac, ref_c, suspect = rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[10]
            if not (np.isfinite(op) and op > 0.0 and np.isfinite(fac) and fac > 0.0) or suspect:
                return False
            upper_lim = at_limit(sym, date, op, ref_c, up=True, mode="price_band")
            if upper_lim:
                return False
            return True

        # Track suspension & resumption gap events on held positions before open trades
        for sym, p in self.pos.items():
            rec = day_lookup.get(sym)
            if rec is None:
                self.n_suspension_hold_days += 1
            else:
                gap_days = day_id - int(p["last_day_id"])
                if gap_days > 1:
                    resum_px = rec[3] * rec[4]
                    if p["last_px"] > 0.0 and np.isfinite(resum_px):
                        self.n_resumption_events += 1
                        self.resumption_gap_returns.append(float(resum_px / p["last_px"] - 1.0))

        # Open NAV before trades
        open_nav_before = self.cash
        for sym, p in self.pos.items():
            op_adj, _ = _mark_px(sym, 0)
            open_nav_before += p["qty_adj"] * op_adj

        day_cost = 0.0
        day_turnover = 0.0
        day_buys = 0
        day_sells = 0

        def _exec_sell(sym: str, sell_qty_adj: float | None = None, mark_pending: bool = True) -> bool:
            nonlocal day_cost, day_turnover, day_buys, day_sells
            if sym not in self.pos:
                return False
            if not _can_sell_open(sym):
                self.n_blocked_sell += 1
                if mark_pending:
                    self.pending_sells.add(sym)
                return False
            rec = day_lookup[sym]
            op, fac = rec[0], rec[4]
            p = self.pos[sym]
            qty_to_sell = p["qty_adj"] if sell_qty_adj is None else min(p["qty_adj"], sell_qty_adj)
            if qty_to_sell <= 1e-12:
                return False
            val = qty_to_sell * op * fac
            sig, amt = _cost_inputs(sym)
            fc = compute_fees(val, sig, amt, True, date, price=op, spread_mode="tick")
            fee = sum(fc.values())
            if val <= fee:
                return False
            self.cash += val - fee
            day_cost += fee
            day_turnover += val
            day_sells += 1
            self.n_sells += 1
            self.total_sell_notional += val
            self.total_sell_fee += fee
            for k in COMPONENTS:
                self.fee_components[k] += fc[k]
            rem = p["qty_adj"] - qty_to_sell
            if rem <= 1e-9:
                del self.pos[sym]
                self.pending_sells.discard(sym)
            else:
                p["qty_adj"] = rem
            return True

        def _exec_buy(sym: str, budget: float) -> bool:
            nonlocal day_cost, day_turnover, day_buys
            if budget <= 5.0 or not _can_buy_open(sym):
                if budget > 5.0 and not _can_buy_open(sym):
                    self.n_blocked_buy += 1
                return False
            rec = day_lookup[sym]
            op, fac = rec[0], rec[4]
            sig, amt = _cost_inputs(sym)
            eff_budget = min(budget, self.cash)
            raw_bv = compute_buy_value(eff_budget, sig, amt, costfree=False, price=op, spread_mode="tick")
            if raw_bv <= 0.0:
                return False
            raw_qty, val = _lot_round_buy(raw_bv, op, sym)
            if raw_qty <= 0 or val <= 0.0:
                self.n_small_lot_buy += 1
                return False
            fc = compute_fees(val, sig, amt, False, date, price=op, spread_mode="tick")
            fee = sum(fc.values())
            if val + fee > self.cash + 1e-9:
                # Step down by 1 lot if rounding pushed slightly above cash
                lot = 200 if sym.startswith(("688", "689")) else 100
                raw_qty = max(0, raw_qty - lot)
                if raw_qty == 0 or (sym.startswith(("688", "689")) and raw_qty < 200):
                    self.n_small_lot_buy += 1
                    return False
                val = float(raw_qty * op)
                fc = compute_fees(val, sig, amt, False, date, price=op, spread_mode="tick")
                fee = sum(fc.values())
                if val + fee > self.cash + 1e-9:
                    return False
            self.cash -= (val + fee)
            day_cost += fee
            day_turnover += val
            day_buys += 1
            self.n_buys += 1
            self.total_buy_notional += val
            self.total_buy_fee += fee
            for k in COMPONENTS:
                self.fee_components[k] += fc[k]
            qty_adj_add = val / (op * fac)
            if sym in self.pos:
                self.pos[sym]["qty_adj"] += qty_adj_add
            else:
                self.pos[sym] = {
                    "qty_adj": qty_adj_add,
                    "last_px": op * fac,
                    "last_sigma": sig,
                    "last_amt": amt,
                    "last_day_id": float(day_id),
                }
            return True

        # 1. Retry any previously blocked pending sells; causally settle permanently halted /
        # merged / delisted stocks after `stale_settle_days` (60 trading days) untraded so they
        # cannot sit for years as artificial zero-variance zombie positions.
        for sym in sorted(list(self.pending_sells)):
            if sym not in self.pos:
                self.pending_sells.discard(sym)
                continue
            if not _exec_sell(sym, None, mark_pending=True):
                p = self.pos[sym]
                if (day_id - int(p["last_day_id"])) >= self.stale_settle_days:
                    val = float(p["qty_adj"] * p["last_px"])
                    sig, amt = _cost_inputs(sym)
                    fc = compute_fees(val, sig, amt, True, date, price=None, spread_mode="tick")
                    fee = min(val, sum(fc.values()))
                    self.cash += val - fee
                    day_cost += fee
                    day_turnover += val
                    day_sells += 1
                    self.n_sells += 1
                    self.n_stale_settled += 1
                    self.stale_settled_notional += val
                    self.total_sell_notional += val
                    self.total_sell_fee += fee
                    for k in COMPONENTS:
                        self.fee_components[k] += fc[k]
                    del self.pos[sym]
                    self.pending_sells.discard(sym)

        # 2. Retirement liquidation or monthly rebalance
        if retire_now:
            for sym in sorted(list(self.pos.keys())):
                _exec_sell(sym, None, mark_pending=False)
            self.retired = True
        elif target_symbols is not None and len(target_symbols) > 0:
            target_set = set(target_symbols)
            # (a) Sell outgoing names first (sorted deterministically)
            outgoing = sorted(s for s in self.pos.keys() if s not in target_set)
            for sym in outgoing:
                _exec_sell(sym, None, mark_pending=True)

            # (b) Recompute open NAV after outgoing sells (approx pre-trim) and set per-name target
            target_val = open_nav_before / float(len(target_symbols))

            # (c) Trim overweight continuing names (only if excess >= 1 lot, avoiding 5-RMB micro-churn)
            for sym in sorted(s for s in self.pos.keys() if s in target_set):
                rec = day_lookup.get(sym)
                if rec is None:
                    continue
                op, fac = rec[0], rec[4]
                cur_val = self.pos[sym]["qty_adj"] * op * fac
                excess = cur_val - target_val
                min_lot_val = (200.0 if sym.startswith(("688", "689")) else 100.0) * op
                if excess >= max(min_lot_val, 0.05 * target_val):
                    raw_sell_shares = math.floor(excess / op / 100.0) * 100
                    if raw_sell_shares >= 100:
                        sell_qty_adj = (raw_sell_shares * op) / (op * fac)
                        _exec_sell(sym, sell_qty_adj, mark_pending=False)

            # (d) Buy new names and top-up underweight continuing names
            for sym in target_symbols:
                rec = day_lookup.get(sym)
                cur_val = 0.0
                if sym in self.pos:
                    op_adj, _ = _mark_px(sym, 0)
                    cur_val = self.pos[sym]["qty_adj"] * op_adj
                need = target_val - cur_val
                if rec is not None:
                    min_lot_val = (200.0 if sym.startswith(("688", "689")) else 100.0) * rec[0]
                    if need >= max(min_lot_val, 0.05 * target_val) and self.cash > 5.0:
                        _exec_buy(sym, min(need, self.cash))
                elif need > 5.0:
                    # Target stock is suspended on execution open -> blocked buy (no look-ahead!)
                    self.n_blocked_buy += 1

        # Open NAV after trades (check exact accounting identity: open_nav_after + day_cost == open_nav_before)
        open_nav_after = self.cash
        for sym, p in self.pos.items():
            op_adj, _ = _mark_px(sym, 0)
            open_nav_after += p["qty_adj"] * op_adj
        id_err = abs((open_nav_after + day_cost) - open_nav_before)
        if id_err > self.max_identity_err:
            self.max_identity_err = id_err
        assert id_err < 1e-4, f"Basket {self.basket_id} identity error on {date}: {id_err}"

        # Close NAV mark-to-market (updating last traded adjusted close ONLY on tradable days)
        close_nav = self.cash
        n_tradable_held = 0
        for sym, p in self.pos.items():
            rec = day_lookup.get(sym)
            if rec is not None:
                c_adj = rec[3] * rec[4]
                if np.isfinite(c_adj) and c_adj > 0.0:
                    p["last_px"] = float(c_adj)
                    p["last_day_id"] = float(day_id)
                    if np.isfinite(rec[8]) and rec[8] > 0.0:
                        p["last_sigma"] = float(rec[8])
                    if np.isfinite(rec[9]) and rec[9] > 0.0:
                        p["last_amt"] = float(rec[9])
                    n_tradable_held += 1
            close_nav += p["qty_adj"] * p["last_px"]

        ret = float(close_nav / self.prev_nav - 1.0) if self.prev_nav > 0.0 else np.nan
        prev_nav_used = self.prev_nav
        self.prev_nav = float(close_nav)

        return {
            "date": date,
            "day_id": int(day_id),
            "basket_id": self.basket_id,
            "nav": float(close_nav),
            "ret": ret,
            "cash_weight": float(self.cash / close_nav) if close_nav > 0 else np.nan,
            "n_held": int(len(self.pos)),
            "n_tradable_held": int(n_tradable_held),
            "cost": float(day_cost),
            "turnover_notional": float(day_turnover),
            "one_way_turnover": float(0.5 * day_turnover / prev_nav_used) if prev_nav_used > 0 else 0.0,
            "buys": int(day_buys),
            "sells": int(day_sells),
        }

    def summary_dict(self) -> dict[str, Any]:
        tot_notional = self.total_buy_notional + self.total_sell_notional
        tot_fee = self.total_buy_fee + self.total_sell_fee
        gaps = np.array(self.resumption_gap_returns, dtype=np.float64)
        return {
            "basket_id": self.basket_id,
            "terminal_nav": float(self.prev_nav),
            "n_buys": int(self.n_buys),
            "n_sells": int(self.n_sells),
            "n_blocked_buy": int(self.n_blocked_buy),
            "n_blocked_sell": int(self.n_blocked_sell),
            "n_small_lot_buy": int(self.n_small_lot_buy),
            "total_buy_notional": float(self.total_buy_notional),
            "total_sell_notional": float(self.total_sell_notional),
            "weighted_buy_bps": float(self.total_buy_fee / self.total_buy_notional * 1e4) if self.total_buy_notional > 0 else np.nan,
            "weighted_sell_bps": float(self.total_sell_fee / self.total_sell_notional * 1e4) if self.total_sell_notional > 0 else np.nan,
            "weighted_roundtrip_bps": float(2.0 * tot_fee / tot_notional * 1e4) if tot_notional > 0 else np.nan,
            "n_suspension_hold_days": int(self.n_suspension_hold_days),
            "n_resumption_events": int(self.n_resumption_events),
            "n_stale_settled": int(self.n_stale_settled),
            "stale_settled_notional": float(self.stale_settled_notional),
            "mean_resumption_gap_ret": float(np.mean(gaps)) if len(gaps) > 0 else np.nan,
            "median_resumption_gap_ret": float(np.median(gaps)) if len(gaps) > 0 else np.nan,
            "max_identity_err": float(self.max_identity_err),
            **{f"fee_{k}": float(v) for k, v in self.fee_components.items()},
        }


def build_sector_baskets_2014_2024(
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build monthly-rebalanced Top-10 PIT SW-L1 sector baskets + descriptive BIG6 (2014–2024).

    Returns:
      - `returns_wide`: DataFrame indexed by `date` (DatetimeIndex), columns = sector codes + `BIG6_BANKS`,
        containing daily net basket returns (NaN when inactive/pre-launch/retired; NEVER interpolated).
      - `alloc_costs_df`: DataFrame `(date, asset, buy_rate, sell_rate)` of causal allocation-layer
        cost rates evaluated on every month-end and week-end rebalance date strictly from data <= `date`.
      - `basket_audit_df`: per-basket ledger cost, turnover, lot, and suspension-gap audit table.
      - `meta`: audit metadata dict.
    """
    cal = load_calendar_2013_2024()
    cal_pd = cal.to_pandas()
    cal_pd["date"] = pd.to_datetime(cal_pd["date"])
    cal_pd["ym"] = cal_pd["date"].dt.to_period("M")
    iso = cal_pd["date"].dt.isocalendar()
    cal_pd["iso_year"] = iso.year.astype(int)
    cal_pd["iso_week"] = iso.week.astype(int)

    # Identify month-end and week-end rebalance decision dates (close of t_reb -> exec at t_reb + 1)
    month_ends = set(cal_pd.groupby("ym", sort=True)["day_id"].max().to_list())
    week_ends = set(cal_pd.groupby(["iso_year", "iso_week"], sort=True)["day_id"].max().to_list())
    sw2014_day_id = int(cal.filter(pl.col("date") == pl.lit(SW2014_START_DATE))["day_id"][0])
    sw2021_day_id = int(cal.filter(pl.col("date") == pl.lit(SW2021_START_DATE))["day_id"][0])

    # Basket rebuild decision dates: SW2014 start date (2014-02-21) + all month-ends >= 2014-02-28
    # Note: 2021-07-30 is BOTH SW2021 start date AND month-end of July 2021!
    basket_decision_days = {sw2014_day_id, sw2021_day_id} | {d for d in month_ends if d >= sw2014_day_id}
    alloc_cost_days = {d for d in (month_ends | week_ends) if d >= sw2014_day_id}

    day_id_to_date: dict[int, dt.date] = {
        int(r.day_id): r.date.date() for r in cal_pd.itertuples(index=False)
    }
    max_cal_day_id = int(cal_pd["day_id"].max())

    sw_pit = _load_sw_pit_pre_cutoff()
    valid_sw_codes = set(SW_L1_META.keys())

    # Initialize ledgers for all 32 SW-L1 codes + descriptive BIG6_BANKS
    ledgers: dict[str, BasketLedger] = {code: BasketLedger(basket_id=code) for code in sorted(valid_sw_codes)}
    ledgers["BIG6_BANKS"] = BasketLedger(basket_id="BIG6_BANKS")

    # Pending rebalance target map: exec_day_id -> {basket_id: list[symbol]}
    pending_targets: dict[int, dict[str, list[str]]] = {}
    pending_retire: dict[int, set[str]] = {}
    # Last known constituent set per basket for causal allocation cost estimation on week-ends
    current_constituents: dict[str, list[str]] = {}

    carry = pl.DataFrame(
        schema={
            "symbol": pl.Utf8,
            "date": pl.Date,
            "day_id": pl.Int32,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "amount": pl.Float64,
            "adj_factor": pl.Float64,
            "sw_l1": pl.Utf8,
            "suspect": pl.Boolean,
        }
    )

    daily_records: list[dict[str, Any]] = []
    alloc_cost_records: list[dict[str, Any]] = []
    rebalance_counts: dict[str, int] = {}

    for year in range(2013, 2025):
        yr_df = _load_clean_tradable_year(year, cal, sw_pit)
        if year == 2013:
            # Pure warmup year for 60d trailing amount & vol20
            yr_max_day = int(cal.filter(pl.col("date").dt.year() == 2013)["day_id"].max())
            carry = yr_df.filter(pl.col("day_id") > yr_max_day - CARRY_DAYS).sort(["symbol", "day_id"])
            del yr_df
            gc.collect()
            continue

        yr_days = cal.filter(pl.col("date").dt.year() == year).sort("day_id")
        yr_min_day = int(yr_days["day_id"].min())
        yr_max_day = int(yr_days["day_id"].max())

        comb = pl.concat([carry, yr_df], how="vertical").sort(["symbol", "day_id"])
        feat = compute_causal_stock_features(comb, trail_window=TRAIL_AMT_WINDOW)

        # Restrict to current year days for stepping ledgers
        yr_feat = feat.filter((pl.col("day_id") >= yr_min_day) & (pl.col("day_id") <= yr_max_day))

        # Partition by day_id once for O(1) day access
        day_frames: dict[int, pl.DataFrame] = {}
        for grp in yr_feat.partition_by("day_id", as_dict=False):
            day_frames[int(grp["day_id"][0])] = grp

        for d_id in yr_days["day_id"].to_list():
            d_id = int(d_id)
            d_date = day_id_to_date[d_id]
            day_df = day_frames.get(d_id)

            # Build compact per-symbol lookup for day `d_id`
            day_lookup: dict[str, tuple[float, float, float, float, float, float, float, float, float, float, bool]] = {}
            if day_df is not None and len(day_df) > 0:
                syms = day_df["symbol"].to_list()
                opens = day_df["open"].to_numpy()
                highs = day_df["high"].to_numpy()
                lows = day_df["low"].to_numpy()
                closes = day_df["close"].to_numpy()
                facs = day_df["adj_factor"].to_numpy()
                refs = day_df["ref_close"].to_numpy()
                v20p = day_df["vol20_prev"].to_numpy()
                a20p = day_df["amt20_prev"].to_numpy()
                v20c = day_df["vol20_close"].to_numpy()
                a20c = day_df["amt20_close"].to_numpy()
                susps = day_df["suspect"].to_numpy()
                for idx_r, s in enumerate(syms):
                    day_lookup[s] = (
                        float(opens[idx_r]),
                        float(highs[idx_r]),
                        float(lows[idx_r]),
                        float(closes[idx_r]),
                        float(facs[idx_r]),
                        float(refs[idx_r]) if refs[idx_r] is not None else np.nan,
                        float(v20p[idx_r]) if v20p[idx_r] is not None else np.nan,
                        float(a20p[idx_r]) if a20p[idx_r] is not None else np.nan,
                        float(v20c[idx_r]) if v20c[idx_r] is not None else np.nan,
                        float(a20c[idx_r]) if a20c[idx_r] is not None else np.nan,
                        bool(susps[idx_r]),
                    )

            # A. Execute pending open trades scheduled for `d_id` (decided strictly at `d_id - 1` close!)
            if d_id > sw2014_day_id:
                tgt_map = pending_targets.pop(d_id, {})
                ret_set = pending_retire.pop(d_id, set())
                for bid, ledger in ledgers.items():
                    rec = ledger.step_day(
                        date=d_date,
                        day_id=d_id,
                        day_lookup=day_lookup,
                        target_symbols=tgt_map.get(bid),
                        retire_now=(bid in ret_set),
                    )
                    if rec is not None:
                        daily_records.append(rec)

            # B. At CLOSE of `d_id`, if `d_id` is a basket decision day (and next day exists), select Top-10
            retiring: set[str] = set()
            if d_id in basket_decision_days and d_id < max_cal_day_id and day_df is not None:
                sel = select_top_k_per_sector_at_close(day_df, top_k=BASKET_TOP_K, valid_codes=valid_sw_codes)
                # Descriptive BIG6_BANKS: whichever of the 6 banks are tradable on `d_id` close
                b6_elig = sorted(s for s in BIG6_BANKS if s in day_lookup and not day_lookup[s][10])
                if b6_elig:
                    sel["BIG6_BANKS"] = b6_elig

                exec_day = d_id + 1
                pending_targets[exec_day] = sel

                # Detect any started sector with 0 eligible stocks on `d_id` (e.g., 210000 on 2021-07-30) -> retire
                for bid, ledger in ledgers.items():
                    if bid == "BIG6_BANKS":
                        continue
                    if ledger.started and not ledger.retired and bid not in sel:
                        retiring.add(bid)
                if retiring:
                    pending_retire[exec_day] = retiring

                for bid, syms in sel.items():
                    current_constituents[bid] = syms
                    rebalance_counts[bid] = rebalance_counts.get(bid, 0) + 1

            # C. At CLOSE of `d_id`, if `d_id` is an allocation rebalance day (month-end or week-end),
            # compute causal allocation-layer buy/sell cost rates for next trading day execution
            # (computed BEFORE dropping retiring baskets so retiring liquidation uses exact sell rate)
            if d_id in alloc_cost_days and d_id < max_cal_day_id:
                exec_date = day_id_to_date[d_id + 1]
                for bid, syms in current_constituents.items():
                    b_rate, s_rate = compute_causal_basket_alloc_cost_rates(
                        syms, day_lookup, exec_date, ticket_val=ALLOC_SECTOR_TICKET_VAL
                    )
                    alloc_cost_records.append(
                        {
                            "date": d_date,
                            "exec_date": exec_date,
                            "asset": bid,
                            "buy_rate": b_rate,
                            "sell_rate": s_rate,
                            "is_active_next": bool(bid not in retiring),
                        }
                    )

            for bid in retiring:
                current_constituents.pop(bid, None)

        # Update compact carry buffer for next year (last CARRY_DAYS calendar days)
        carry = comb.filter(pl.col("day_id") > yr_max_day - CARRY_DAYS).select(
            "symbol", "date", "day_id", "open", "high", "low", "close", "amount", "adj_factor", "sw_l1", "suspect"
        )
        del yr_df, comb, feat, yr_feat, day_frames
        gc.collect()
        rss = check_rss(f"baskets_year_{year}")
        print(f"[BASKETS] finished year {year} | rows={len(daily_records)} | RSS={rss:.2f} GiB", flush=True)

    del sw_pit, carry
    gc.collect()

    daily_df = pd.DataFrame(daily_records)
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    assert daily_df["date"].max() <= pd.Timestamp("2024-12-31"), "Post-2024 leak in baskets!"

    returns_wide = (
        daily_df.pivot(index="date", columns="basket_id", values="ret")
        .sort_index()
    )
    alloc_costs_df = pd.DataFrame(alloc_cost_records)
    alloc_costs_df["date"] = pd.to_datetime(alloc_costs_df["date"])
    alloc_costs_df["exec_date"] = pd.to_datetime(alloc_costs_df["exec_date"])

    # Per-basket audit table (also adding annual internal turnover & fee drag)
    audit_rows: list[dict[str, Any]] = []
    for bid in sorted(ledgers.keys()):
        s = ledgers[bid].summary_dict()
        sub = daily_df[daily_df["basket_id"] == bid]
        n_days = len(sub)
        s["n_active_days"] = int(n_days)
        s["first_date"] = str(sub["date"].min().date()) if n_days else None
        s["last_date"] = str(sub["date"].max().date()) if n_days else None
        s["ann_internal_turnover"] = float(sub["one_way_turnover"].mean() * 252.0) if n_days else np.nan
        s["mean_cash_weight"] = float(sub["cash_weight"].mean()) if n_days else np.nan
        s["mean_n_held"] = float(sub["n_held"].mean()) if n_days else np.nan
        s["n_rebalances"] = int(rebalance_counts.get(bid, 0))
        audit_rows.append(s)
    basket_audit_df = pd.DataFrame(audit_rows)

    meta = {
        "min_date": str(returns_wide.index.min().date()),
        "max_date": str(returns_wide.index.max().date()),
        "n_days": int(len(returns_wide)),
        "n_baskets_total": int(returns_wide.shape[1]),
        "n_sw_sectors": int(len([c for c in returns_wide.columns if c != "BIG6_BANKS"])),
        "max_identity_err": float(basket_audit_df["max_identity_err"].max()),
        "median_basket_rt_bps": float(basket_audit_df["weighted_roundtrip_bps"].median()),
        "median_alloc_buy_bps": float(alloc_costs_df["buy_rate"].median() * 1e4),
        "median_alloc_sell_bps": float(alloc_costs_df["sell_rate"].median() * 1e4),
        "total_resumption_events": int(basket_audit_df["n_resumption_events"].sum()),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        returns_wide.reset_index().to_parquet(out_dir / "sector_baskets_daily_ret.parquet", index=False, compression="zstd")
        alloc_costs_df.to_parquet(out_dir / "sector_alloc_costs.parquet", index=False, compression="zstd")
        basket_audit_df.to_csv(out_dir / "sector_baskets_audit.csv", index=False)

    return returns_wide, alloc_costs_df, basket_audit_df, meta
