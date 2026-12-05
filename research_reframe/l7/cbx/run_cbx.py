"""L7 S2 (E024 / I026): Convertible Bond (CB) cross-asset transfer screen.

Strictly follows `D:\\quant\\research_reframe\\l7\\cbx\\PREREG.md`.
- Screening only (CB 2022–2024 was used by earlier `cb_research`; C1_POS selected on 2022–2024).
- Hard boundary: strictly <= 2024-12-31 (`assert_max_date_le_2024`), zero interpolation.
- Stop rule: if low-premium-quintile (Q1) CB-side IC <= 0.02 OR HAC6 t < 2.0, report and STOP at screen.
- If cleared: run descriptive CB books (Top-N rotation, B-style low-premium wide hold + B=200
  random-exit control, Double-Low Top-N baseline, CB EW index) with CB cost model
  (1 bp comm, 0 stamp, half-spread max(0.5 tick, 2 bp), 10-bond lot).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults()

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
    MAX_ALLOWED_DATE,
    QUANT_ROOT,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom
from research_reframe.common.stats import hac_stats
from research_reframe.ranking_v2 import daily_ic

CBX_DIR = REFRAME_ROOT / "l7" / "cbx"
RESULTS_DIR = CBX_DIR / "results"
PREREG_PATH = CBX_DIR / "PREREG.md"
REPORT_PATH = CBX_DIR / "REPORT.md"
CB_PARQUET_ROOT = QUANT_ROOT / "cb_quant_db" / "data" / "parquet"

CB_COMM_RATE: float = 1e-4       # 1 bp per side, no stamp duty
CB_MIN_HALF_SPREAD: float = 2e-4 # 2 bp floor
CB_TICK: float = 0.001           # SH/SZ CB price tick
CB_MIN_LOT_BONDS: int = 10       # 1手 = 10 bonds
CB_CAPITAL: float = 1e6
N_RAND_EXIT_REPS: int = 200
SEED_CBX: int = 2026120481


def code_to_panel_symbol(code: str | None) -> str | None:
    if not code:
        return None
    c = str(code).strip()
    if len(c) != 6 or not c.isdigit():
        return None
    if c.startswith("6"):
        return f"{c}.XSHG"
    if c.startswith(("0", "3")):
        return f"{c}.XSHE"
    return f"{c}.XBSE"


def cb_one_side_cost_rate(price: float) -> float:
    """CB one-side cost rate: 1 bp commission + max(0.5 * tick / price, 2 bp) half-spread, zero stamp."""
    if not np.isfinite(price) or price <= 0.0:
        return CB_COMM_RATE + CB_MIN_HALF_SPREAD
    hs = max(0.5 * CB_TICK / float(price), CB_MIN_HALF_SPREAD)
    return CB_COMM_RATE + hs


def load_cb_tables_pre2025() -> dict[str, pl.DataFrame]:
    """Load `bond_daily` (strictly <= 2024-12-31), `instrument_master`, `bond_terms`, and
    `bond_conversion_price_history` from `cb_quant_db` without reading post-2024 daily files."""
    # 1. bond_daily (exclude _skeleton and year > 2024 BEFORE opening!)
    bd_files = [
        p
        for p in sorted((CB_PARQUET_ROOT / "bond_daily").rglob("*.parquet"))
        if "_skeleton" not in str(p)
        and not any(part.startswith("year=") and int(part.split("=")[1]) > 2024 for part in p.parts)
    ]
    assert bd_files, "No pre-2025 bond_daily parquet files found"
    bd_parts = []
    for f in bd_files:
        df_i = (
            pl.read_parquet(f)
            .select("symbol", "trading_date", "open", "high", "low", "close", "volume", "amount", "source")
            .filter(pl.col("trading_date") <= pl.lit(MAX_ALLOWED_DATE))
        )
        if len(df_i) > 0:
            bd_parts.append(df_i)
    bond_daily = pl.concat(bd_parts, how="diagonal_relaxed").rename({"trading_date": "date"})
    assert_max_date_le_2024(bond_daily, "cb_bond_daily", "date")
    # Dedupe if any overlap ever existed (prefer pytdxdata over sina)
    bond_daily = (
        bond_daily.with_columns(
            pl.when(pl.col("source") == "pytdxdata").then(0).otherwise(1).alias("_prio")
        )
        .sort(["symbol", "date", "_prio"])
        .unique(subset=["symbol", "date"], keep="first")
        .drop("_prio")
        .sort(["symbol", "date"])
    )

    # 2. instrument_master
    im_files = [p for p in sorted((CB_PARQUET_ROOT / "instrument_master").rglob("*.parquet")) if "_skeleton" not in str(p)]
    im = pl.concat([pl.read_parquet(f) for f in im_files], how="diagonal_relaxed")
    im = im.sort(["symbol", "collected_at"]).unique(subset=["symbol"], keep="last")

    # 3. bond_terms
    bt_files = [p for p in sorted((CB_PARQUET_ROOT / "bond_terms").rglob("*.parquet")) if "_skeleton" not in str(p)]
    bt = pl.concat([pl.read_parquet(f) for f in bt_files], how="diagonal_relaxed")
    bt = bt.sort(["bond_code", "collected_at"]).unique(subset=["bond_code"], keep="last")

    # 4. bond_conversion_price_history
    cph_files = [p for p in sorted((CB_PARQUET_ROOT / "bond_conversion_price_history").rglob("*.parquet")) if "_skeleton" not in str(p)]
    cph = pl.concat([pl.read_parquet(f) for f in cph_files], how="diagonal_relaxed")
    cph = cph.sort(["bond_code", "effective_date", "collected_at"]).unique(
        subset=["bond_code", "effective_date"], keep="last"
    )

    return {
        "bond_daily": bond_daily,
        "instrument_master": im,
        "bond_terms": bt,
        "cph": cph,
    }


def simulate_cb_portfolio(
    dates: list[dt.date],
    cb_syms: list[str],
    cb_open: np.ndarray,
    cb_close: np.ndarray,
    cb_valid: np.ndarray,
    signals_by_day: dict[int, list[int]],
    *,
    mode: str = "top_n",           # 'top_n' or 'b_wide'
    n_target: int = 20,
    h_review: int = 5,
    exit_q: float = 0.30,
    eligible_entry_by_day: dict[int, set[int]] | None = None,
    capital: float = CB_CAPITAL,
    random_exit_counts: dict[int, int] | None = None,
    random_exit_rng: np.random.Generator | None = None,
    collect_exit_counts: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lightweight auditable CB ledger (`10-bond` lot, 1 bp comm, 0 stamp, `max(0.5 tick, 2 bp)` half-spread).

    Trade executes at `open[i]` using signal computed at close `i - 1`. Never interpolates missing quotes.
    """
    T, B = cb_open.shape
    first_sig_day = min(signals_by_day)
    first_i = first_sig_day + 1

    cash = float(capital)
    pos: dict[int, dict[str, Any]] = {}  # cb_idx -> {qty_bonds, due, pending_exit}
    last_px = np.zeros(B, dtype=np.float64)
    prev_nav = float(capital)
    rows: list[dict[str, Any]] = []
    exit_counts_out: dict[int, int] = {}
    tot_cost = 0.0
    tot_turnover = 0.0
    lot_skips = 0
    blocked_sells = 0

    for i in range(first_i, T):
        prior = i - 1
        ranking = signals_by_day.get(prior, [])
        ranks = {s: j + 1 for j, s in enumerate(ranking)}
        entry_elig = eligible_entry_by_day.get(prior, None) if eligible_entry_by_day is not None else None

        # Mark open before trading
        def _px_open(s: int) -> float:
            return float(cb_open[i, s]) if (cb_valid[i, s] and np.isfinite(cb_open[i, s]) and cb_open[i, s] > 0.0) else float(last_px[s])

        open_before = cash + sum(p["qty"] * _px_open(s) for s, p in pos.items())
        review = ((i - first_i) % h_review == 0) and bool(ranking)

        day_cost = 0.0
        day_to = 0.0
        buys = 0
        sells = 0

        def _exec_sell(s: int) -> bool:
            nonlocal cash, day_cost, day_to, sells, blocked_sells, tot_cost, tot_turnover
            if not (cb_valid[i, s] and np.isfinite(cb_open[i, s]) and cb_open[i, s] > 0.0):
                pos[s]["pending_exit"] = True
                blocked_sells += 1
                return False
            op = float(cb_open[i, s])
            val = float(pos[s]["qty"]) * op
            fee = val * cb_one_side_cost_rate(op)
            cash += val - fee
            day_cost += fee
            tot_cost += fee
            day_to += val
            tot_turnover += val
            sells += 1
            del pos[s]
            return True

        def _exec_buy(s: int, budget: float) -> bool:
            nonlocal cash, day_cost, day_to, buys, lot_skips, tot_cost, tot_turnover
            if not (cb_valid[i, s] and np.isfinite(cb_open[i, s]) and cb_open[i, s] > 0.0):
                return False
            op = float(cb_open[i, s])
            rate = cb_one_side_cost_rate(op)
            avail = min(float(budget), cash)
            max_val = avail / (1.0 + rate)
            qty_bonds = int(math.floor(max_val / (op * CB_MIN_LOT_BONDS))) * CB_MIN_LOT_BONDS
            if qty_bonds < CB_MIN_LOT_BONDS:
                lot_skips += 1
                return False
            val = float(qty_bonds) * op
            fee = val * rate
            if val + fee > cash + 1e-7:
                return False
            cash = max(0.0, cash - val - fee)
            day_cost += fee
            tot_cost += fee
            day_to += val
            tot_turnover += val
            buys += 1
            pos[s] = {"qty": qty_bonds, "due": i + h_review, "pending_exit": False}
            return True

        # 1. Retry pending exits daily
        for s in [k for k, v in list(pos.items()) if v.get("pending_exit", False)]:
            _exec_sell(s)

        # 2. Scheduled review exits
        if review:
            if mode == "top_n":
                top_set = set(ranking[: min(n_target, len(ranking))])
                for s in list(pos.keys()):
                    if pos[s].get("pending_exit", False) or i < pos[s]["due"]:
                        continue
                    if s not in top_set:
                        pos[s]["pending_exit"] = True
                        _exec_sell(s)
                    else:
                        pos[s]["due"] = i + h_review
            elif mode == "b_wide":
                eligible_held = [
                    s for s, v in pos.items()
                    if not v.get("pending_exit", False) and i >= v["due"]
                ]
                to_exit: list[int] = []
                if random_exit_counts is not None:
                    assert random_exit_rng is not None
                    k_tgt = int(random_exit_counts.get(i, 0))
                    eligible_held.sort()
                    if k_tgt > 0 and eligible_held:
                        k_draw = min(k_tgt, len(eligible_held))
                        chosen = set(random_exit_rng.choice(len(eligible_held), size=k_draw, replace=False).tolist())
                    else:
                        chosen = set()
                    for idx_h, s in enumerate(eligible_held):
                        if idx_h in chosen:
                            to_exit.append(s)
                        else:
                            pos[s]["due"] = i + h_review
                else:
                    rank_cut = (1.0 - exit_q) * len(ranking)
                    for s in eligible_held:
                        rv = ranks.get(s, None)
                        if rv is None or rv > rank_cut:
                            to_exit.append(s)
                        else:
                            pos[s]["due"] = i + h_review
                if collect_exit_counts:
                    exit_counts_out[i] = len(to_exit)
                for s in to_exit:
                    pos[s]["pending_exit"] = True
                    _exec_sell(s)
            else:
                raise ValueError(f"Unknown CB mode={mode!r}")

        # 3. Review buys / backfill
        if review:
            slots = max(0, n_target - len(pos))
            if slots > 0 and cash > 1.0:
                eq_open = sum(p["qty"] * _px_open(s) for s, p in pos.items())
                nav_open = cash + eq_open
                target_per_name = nav_open / float(max(n_target, 1))
                for s in ranking:
                    if len(pos) >= n_target or cash <= 1.0:
                        break
                    if s in pos:
                        continue
                    if entry_elig is not None and s not in entry_elig:
                        continue
                    _exec_buy(s, min(target_per_name, cash))

        # Update close marks
        valid_cl = cb_valid[i] & np.isfinite(cb_close[i]) & (cb_close[i] > 0.0)
        last_px[valid_cl] = cb_close[i, valid_cl]

        open_after = cash + sum(p["qty"] * _px_open(s) for s, p in pos.items())
        assert abs(open_after - open_before + day_cost) < max(1e-5, abs(open_before) * 1e-9)

        eq_close = sum(p["qty"] * float(last_px[s]) for s, p in pos.items())
        nav = cash + eq_close
        rows.append(
            {
                "date": dates[i],
                "nav": nav,
                "return_": nav / prev_nav - 1.0 if prev_nav > 0 else 0.0,
                "open_nav_before": open_before,
                "open_nav_after": open_after,
                "cash": cash,
                "positions": len(pos),
                "buys": buys,
                "sells": sells,
                "cost": day_cost,
                "turnover_notional": day_to,
            }
        )
        prev_nav = nav

    df = pd.DataFrame(rows)
    prev_navs = df["nav"].shift(1, fill_value=float(capital)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * 252.0) if len(df) else 0.0
    wt_rt_bps = float(2.0 * tot_cost / tot_turnover * 1e4) if tot_turnover > 0 else 0.0
    meta = {
        "terminal_nav": float(prev_nav),
        "annual_turnover": ann_to,
        "weighted_rt_bps": wt_rt_bps,
        "lot_skips": lot_skips,
        "blocked_sells": blocked_sells,
        "mean_positions": float(df["positions"].mean()) if len(df) else 0.0,
        "mean_cash_frac": float((df["cash"] / df["nav"]).mean()) if len(df) else 0.0,
    }
    if collect_exit_counts:
        meta["exit_counts"] = exit_counts_out
    return df, meta


def _fmt_pct(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%" if np.isfinite(x) else "n/a"


def _fmt_f(x: float, d: int = 3, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def run_s2_cbx() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    # 1. Load CB tables (strictly <= 2024-12-31) and stock panel + C1_POS predictions
    cb_tabs = load_cb_tables_pre2025()
    bd = cb_tabs["bond_daily"].filter(pl.col("date") >= dt.date(2022, 1, 1))
    im = cb_tabs["instrument_master"]
    bt = cb_tabs["bond_terms"]
    cph = cb_tabs["cph"]

    # Map CB -> underlying panel symbol & initial conversion price + effective_date
    im_map = im.select(
        "symbol", "code", "underlying_code", "listing_date", "delisting_date"
    ).with_columns(
        pl.col("underlying_code").map_elements(code_to_panel_symbol, return_dtype=pl.Utf8).alias("stock_symbol")
    )
    cph_init = cph.sort(["bond_code", "effective_date"]).group_by("bond_code").first().select(
        pl.col("bond_code").alias("code"),
        pl.col("effective_date").alias("conv_eff_date"),
        pl.col("conversion_price").alias("init_conv_price"),
    )
    bt_init = bt.select(
        pl.col("bond_code").alias("code"),
        pl.col("initial_conversion_price").alias("terms_init_conv_price"),
        pl.col("issue_date"),
    )
    cb_meta = im_map.join(cph_init, on="code", how="left").join(bt_init, on="code", how="left").with_columns(
        pl.coalesce("init_conv_price", "terms_init_conv_price").alias("base_conv_price"),
        pl.coalesce("conv_eff_date", "listing_date", "issue_date").alias("base_conv_date"),
    )

    # Load stock panel (2020-2024 strictly <= 2024-12-31) for factor ratio, stock close, hold_resid5, size_group
    stk_panel = load_truncated_panel(
        use_cache=True,
        columns=["date", "symbol", "day_id", "close", "factor", "amount", "hold_resid5", "size_group"],
    )
    assert_max_date_le_2024(stk_panel, "cbx_stk_panel")
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "cbx_pred")

    # Stock trading calendar 2022-2024
    cal_df = (
        stk_panel.filter(pl.col("date") >= dt.date(2022, 1, 1))
        .select("date", "day_id")
        .unique()
        .sort("date")
    )
    cal_dates = cal_df["date"].to_list()
    n_cal_days = len(cal_dates)
    cal_set = set(cal_dates)

    # Join CB daily with metadata & stock close/factor (for causal split-adjusted conversion price)
    # Get each stock's factor at base_conv_date (backward as-of, fallback to earliest known factor in 2020+)
    stk_fac = stk_panel.select("symbol", "date", "factor").filter(
        pl.col("factor").is_finite() & (pl.col("factor") > 0.0)
    ).sort(["symbol", "date"])
    first_fac = stk_fac.group_by("symbol").first().select("symbol", pl.col("factor").alias("first_factor"))

    cb_base_fac = (
        cb_meta.filter(pl.col("stock_symbol").is_not_null() & pl.col("base_conv_date").is_not_null())
        .select("symbol", "stock_symbol", "base_conv_date", "base_conv_price")
        .sort(["stock_symbol", "base_conv_date"])
        .join_asof(
            stk_fac.rename({"symbol": "stock_symbol", "date": "base_conv_date", "factor": "base_factor"}),
            on="base_conv_date",
            by="stock_symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .join(first_fac.rename({"symbol": "stock_symbol"}), on="stock_symbol", how="left")
        .with_columns(pl.coalesce("base_factor", "first_factor").alias("eff_base_factor"))
        .select("symbol", "eff_base_factor")
    )

    cb_meta_full = cb_meta.join(cb_base_fac, on="symbol", how="left")
    stk_2224 = stk_panel.filter(pl.col("date") >= dt.date(2022, 1, 1)).select(
        pl.col("symbol").alias("stock_symbol"),
        "date",
        "day_id",
        pl.col("close").alias("stk_close"),
        pl.col("factor").alias("stk_factor"),
        "hold_resid5",
        "size_group",
    )

    bd_enr = (
        bd.join(cb_meta_full.select("symbol", "code", "stock_symbol", "base_conv_price", "eff_base_factor", "listing_date", "delisting_date"), on="symbol", how="left")
        .join(stk_2224, on=["stock_symbol", "date"], how="left")
        .join(pred.select(pl.col("symbol").alias("stock_symbol"), "date", "prediction"), on=["stock_symbol", "date"], how="left")
        .join(cal_df.rename({"day_id": "cal_day_id"}), on="date", how="inner")
    )

    # Effective conversion price (causal split/div adjustment) & conversion premium
    bd_enr = bd_enr.with_columns(
        pl.when(
            pl.col("base_conv_price").is_finite()
            & (pl.col("base_conv_price") > 0.0)
            & pl.col("eff_base_factor").is_finite()
            & (pl.col("eff_base_factor") > 0.0)
            & pl.col("stk_factor").is_finite()
            & (pl.col("stk_factor") > 0.0)
        )
        .then(pl.col("base_conv_price") * pl.col("eff_base_factor") / pl.col("stk_factor"))
        .otherwise(pl.col("base_conv_price"))
        .alias("conv_price_eff")
    ).with_columns(
        pl.when(
            pl.col("stk_close").is_finite()
            & (pl.col("stk_close") > 0.0)
            & pl.col("conv_price_eff").is_finite()
            & (pl.col("conv_price_eff") > 0.0)
        )
        .then(100.0 * pl.col("stk_close") / pl.col("conv_price_eff"))
        .otherwise(None)
        .alias("conv_value")
    ).with_columns(
        pl.when(
            pl.col("close").is_finite()
            & (pl.col("close") > 0.0)
            & pl.col("conv_value").is_finite()
            & (pl.col("conv_value") > 0.0)
        )
        .then(pl.col("close") / pl.col("conv_value") - 1.0)
        .otherwise(None)
        .alias("premium")
    )

    # ------------------------------------------------------------------
    # STAGE 0: Coverage Audit per Year (2022, 2023, 2024)
    # ------------------------------------------------------------------
    audit_by_yr: list[dict[str, Any]] = []
    for yr in (2022, 2023, 2024):
        sub = bd_enr.filter(pl.col("date").dt.year() == yr)
        yr_cal_days = int(cal_df.filter(pl.col("date").dt.year() == yr).height)
        obs_days = int(sub["date"].n_unique())
        per_day = sub.group_by("date").agg(
            pl.len().alias("n_cb"),
            pl.col("stock_symbol").is_not_null().mean().alias("mapped_share"),
            pl.col("prediction").is_finite().mean().alias("scored_share"),
            pl.col("premium").is_finite().mean().alias("prem_share"),
        )
        # Missing trading days inside each CB's active span [first_obs, last_obs] in this year
        spans = sub.group_by("symbol").agg(
            pl.col("cal_day_id").min().alias("d0"),
            pl.col("cal_day_id").max().alias("d1"),
            pl.len().alias("n_obs"),
        ).with_columns((pl.col("d1") - pl.col("d0") + 1 - pl.col("n_obs")).alias("miss_days"))
        tot_span = int((spans["d1"] - spans["d0"] + 1).sum())
        tot_miss = int(spans["miss_days"].sum())
        audit_by_yr.append(
            {
                "year": yr,
                "cal_trading_days": yr_cal_days,
                "cb_obs_days": obs_days,
                "unique_cbs": int(sub["symbol"].n_unique()),
                "mean_cbs_per_day": float(per_day["n_cb"].mean()),
                "min_cbs_per_day": int(per_day["n_cb"].min()),
                "max_cbs_per_day": int(per_day["n_cb"].max()),
                "mapped_underlying_share": float(per_day["mapped_share"].mean()),
                "scored_c1_pos_share": float(per_day["scored_share"].mean()),
                "valid_premium_share": float(per_day["prem_share"].mean()),
                "missing_cb_days_in_span": tot_miss,
                "missing_cb_day_rate": float(tot_miss / max(tot_span, 1)),
            }
        )

    # ------------------------------------------------------------------
    # STAGE 1: Stock-Side IC inside CB-Underlying Subset vs Full Universe
    # ------------------------------------------------------------------
    full_stock_pred = (
        pred.select("date", "symbol", "prediction")
        .join(
            stk_panel.filter(pl.col("date") >= dt.date(2022, 1, 1)).select("date", "symbol", "day_id", "hold_resid5", "size_group"),
            on=["date", "symbol"],
            how="inner",
        )
        .filter(pl.col("prediction").is_finite() & pl.col("hold_resid5").is_finite())
    )
    cb_underlying_keys = bd_enr.filter(pl.col("stock_symbol").is_not_null()).select(
        "date", pl.col("stock_symbol").alias("symbol")
    ).unique()
    cb_stock_pred = full_stock_pred.join(cb_underlying_keys, on=["date", "symbol"], how="inner")

    def _ic_summary(df_in: pl.DataFrame) -> dict[str, Any]:
        di = daily_ic(df_in["day_id"].to_numpy(), df_in["prediction"].to_numpy(), df_in["hold_resid5"].to_numpy())
        dmap = df_in.select("day_id", "date").unique()
        di = di.join(dmap, left_on="day", right_on="day_id", how="left").sort("date")
        dates_s = di["date"].to_list()
        ics = di["ic"].to_numpy()
        ex_m = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dates_s], dtype=bool)
        by_yr = {}
        for y in (2022, 2023, 2024):
            ym = np.array([d.year == y for d in dates_s], dtype=bool)
            by_yr[str(y)] = hac_stats(ics[ym], lags=6)
        return {
            "full": hac_stats(ics, lags=6),
            "ex_ep": hac_stats(ics[ex_m], lags=6),
            "mean_n": float(di["n"].mean()),
            "by_year": by_yr,
        }

    stk_ic_full = _ic_summary(full_stock_pred)
    stk_ic_cb = _ic_summary(cb_stock_pred)
    sg_counts = cb_stock_pred.filter(pl.col("size_group").is_not_null()).group_by("size_group").len()
    sg_tot = max(int(sg_counts["len"].sum()), 1)
    sg_map = {int(r["size_group"]): float(r["len"] / sg_tot) for r in sg_counts.iter_rows(named=True)}
    cb_subset_sg_shares = {"sg0": sg_map.get(0, 0.0), "sg1": sg_map.get(1, 0.0), "sg2": sg_map.get(2, 0.0)}

    # ------------------------------------------------------------------
    # STAGE 2: CB-Side IC (t+1 CB open -> t+6 CB open excess over CB EW)
    # ------------------------------------------------------------------
    cb_work = (
        bd_enr.sort(["symbol", "cal_day_id"])
        .with_columns(
            (
                pl.col("open").is_finite()
                & (pl.col("open") > 0.0)
                & pl.col("close").is_finite()
                & (pl.col("close") > 0.0)
                & pl.col("volume").is_finite()
                & (pl.col("volume") > 0.0)
            ).alias("_ok")
        )
        .with_columns(
            pl.col("cal_day_id").shift(-1).over("symbol").alias("_d1"),
            pl.col("cal_day_id").shift(-6).over("symbol").alias("_d6"),
            pl.col("open").shift(-1).over("symbol").alias("_o1"),
            pl.col("open").shift(-6).over("symbol").alias("_o6"),
            pl.col("_ok").shift(-1).over("symbol").fill_null(False).alias("_ok1"),
            pl.col("_ok").shift(-6).over("symbol").fill_null(False).alias("_ok6"),
        )
        .with_columns(
            pl.when(
                (pl.col("_d1") == pl.col("cal_day_id") + 1)
                & (pl.col("_d6") == pl.col("cal_day_id") + 6)
                & pl.col("_ok1")
                & pl.col("_ok6")
                & pl.col("_o1").is_finite()
                & (pl.col("_o1") > 0.0)
                & pl.col("_o6").is_finite()
                & (pl.col("_o6") > 0.0)
            )
            .then(pl.col("_o6") / pl.col("_o1") - 1.0)
            .otherwise(None)
            .alias("cb_fwd5_raw")
        )
        .with_columns(
            (pl.col("cb_fwd5_raw") - pl.col("cb_fwd5_raw").mean().over("cal_day_id")).alias("cb_fwd5_ex")
        )
    )

    cb_ic_df = cb_work.filter(
        pl.col("prediction").is_finite() & pl.col("cb_fwd5_ex").is_finite()
    )

    def _cb_ic_stats(df_sub: pl.DataFrame) -> dict[str, Any]:
        if len(df_sub) < 100:
            return {"full": {"mean": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": 0}, "ex_ep": {"mean": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": 0}, "mean_n": 0.0}
        di = daily_ic(df_sub["cal_day_id"].to_numpy(), df_sub["prediction"].to_numpy(), df_sub["cb_fwd5_ex"].to_numpy())
        dmap = df_sub.select("cal_day_id", "date").unique()
        di = di.join(dmap, left_on="day", right_on="cal_day_id", how="left").sort("date")
        dates_s = di["date"].to_list()
        ics = di["ic"].to_numpy()
        ex_m = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in dates_s], dtype=bool)
        by_yr = {}
        for y in (2022, 2023, 2024):
            ym = np.array([d.year == y for d in dates_s], dtype=bool)
            by_yr[str(y)] = hac_stats(ics[ym], lags=6) if np.sum(ym) >= 10 else {"mean": np.nan, "t": np.nan}
        return {
            "full": hac_stats(ics, lags=6),
            "ex_ep": hac_stats(ics[ex_m], lags=6),
            "mean_n": float(di["n"].mean()),
            "by_year": by_yr,
        }

    cb_ic_overall = _cb_ic_stats(cb_ic_df)

    # Quintiles by conversion premium (Q1=lowest premium / highest equity delta .. Q5=highest premium)
    cb_prem_q = (
        cb_ic_df.filter(pl.col("premium").is_finite())
        .with_columns(
            ((pl.col("premium").rank(method="average").over("cal_day_id") - 1.0) / pl.len().over("cal_day_id") * 5.0)
            .floor()
            .clip(0, 4)
            .cast(pl.Int32)
            .alias("prem_q")
        )
    )
    prem_quintile_ics: list[dict[str, Any]] = []
    for q in range(5):
        sub_q = cb_prem_q.filter(pl.col("prem_q") == q)
        st_q = _cb_ic_stats(sub_q)
        prem_quintile_ics.append(
            {
                "quintile": f"Q{q+1}",
                "mean_premium": float(sub_q["premium"].mean()),
                "median_premium": float(sub_q["premium"].median()),
                "mean_cb_price": float(sub_q["close"].mean()),
                **st_q,
            }
        )

    # Quintiles by CB close price (Q1=lowest price .. Q5=highest price)
    cb_px_q = (
        cb_ic_df.filter(pl.col("close").is_finite())
        .with_columns(
            ((pl.col("close").rank(method="average").over("cal_day_id") - 1.0) / pl.len().over("cal_day_id") * 5.0)
            .floor()
            .clip(0, 4)
            .cast(pl.Int32)
            .alias("px_q")
        )
    )
    px_quintile_ics: list[dict[str, Any]] = []
    for q in range(5):
        sub_q = cb_px_q.filter(pl.col("px_q") == q)
        st_q = _cb_ic_stats(sub_q)
        px_quintile_ics.append(
            {
                "quintile": f"Q{q+1}",
                "mean_cb_price": float(sub_q["close"].mean()),
                "mean_premium": float(sub_q["premium"].mean()) if sub_q["premium"].is_finite().any() else np.nan,
                **st_q,
            }
        )

    # Pre-registered STOP RULE check: Q1 (low-premium) CB-side IC > 0.02 AND HAC6 t >= 2.0
    q1_full = prem_quintile_ics[0]["full"]
    q1_ex = prem_quintile_ics[0]["ex_ep"]
    stop_cleared = bool(
        np.isfinite(q1_full["mean"]) and q1_full["mean"] > 0.02 and np.isfinite(q1_full["t"]) and q1_full["t"] >= 2.0
    )
    print(
        f"[S2 CBX] Stock-side IC (CB subset={stk_ic_cb['full']['mean']:.5f} vs full={stk_ic_full['full']['mean']:.5f}); "
        f"CB-side overall IC={cb_ic_overall['full']['mean']:.5f} (t={cb_ic_overall['full']['t']:+.2f}); "
        f"Low-prem Q1 CB IC={q1_full['mean']:.5f} (t={q1_full['t']:+.2f}) -> "
        f"{'CLEARED (running descriptive CB books)' if stop_cleared else 'STOPPED AT SCREEN'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 3: Descriptive CB Books (ONLY if stop rule cleared!)
    # ------------------------------------------------------------------
    books_summary: dict[str, Any] = {"ran": False}
    opening_rows: list[dict[str, Any]] = []

    if stop_cleared:
        # Build dense CB arrays on canonical 2022–2024 calendar
        cb_syms = sorted(bd_enr["symbol"].unique().to_list())
        cb_sid = {s: idx for idx, s in enumerate(cb_syms)}
        date_to_i = {d: idx for idx, d in enumerate(cal_dates)}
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

        # Daily CB EW benchmark (close-to-close on tradable contiguous pairs)
        ew_cb_ret = np.zeros(T, dtype=np.float64)
        for i in range(1, T):
            ok_pair = cb_valid[i] & cb_valid[i - 1]
            if np.any(ok_pair):
                ew_cb_ret[i] = float(np.mean(cb_close[i, ok_pair] / cb_close[i - 1, ok_pair] - 1.0))

        # Build signals_by_day: C1_POS ranking, Double-Low ranking, and bottom-50% premium eligible set
        c1_signals: dict[int, list[int]] = {}
        dl_signals: dict[int, list[int]] = {}
        low_prem_elig: dict[int, set[int]] = {}

        for grp in bd_enr.filter(pl.col("prediction").is_finite()).partition_by("date"):
            d_val = grp["date"][0]
            i_d = date_to_i[d_val]
            g_c1 = grp.sort(["prediction", "symbol"], descending=[True, False])
            c1_signals[i_d] = [cb_sid[s] for s in g_c1["symbol"].to_list()]

            g_prem = grp.filter(pl.col("premium").is_finite() & pl.col("close").is_finite())
            if len(g_prem) >= 10:
                med_p = float(g_prem["premium"].median())
                low_prem_elig[i_d] = {cb_sid[s] for s in g_prem.filter(pl.col("premium") <= med_p)["symbol"].to_list()}
                # Double-low: cb_close + 100 * premium (ascending: lower is better!)
                g_dl = g_prem.with_columns((pl.col("close") + 100.0 * pl.col("premium")).alias("_dl")).sort(["_dl", "symbol"])
                dl_signals[i_d] = [cb_sid[s] for s in g_dl["symbol"].to_list()]

        first_i = min(c1_signals) + 1
        ew_cb_df = pd.DataFrame({"date": cal_dates[first_i:], "return_": ew_cb_ret[first_i:]})
        opening_rows.extend(summarize_three_lens_returns(ew_cb_df, variant="CB EW Index"))

        book_rows: list[dict[str, Any]] = []
        # 1. Top-N CB rotation (C1_POS) & Double-Low Top-N benchmark
        for family, sig_map in (("C1_POS Top-N", c1_signals), ("Double-Low Top-N", dl_signals)):
            for h_v in (5, 10):
                for n_v in (10, 20, 30):
                    df_b, meta_b = simulate_cb_portfolio(
                        cal_dates, cb_syms, cb_open, cb_close, cb_valid, sig_map,
                        mode="top_n", n_target=n_v, h_review=h_v, capital=CB_CAPITAL,
                    )
                    r = df_b["return_"].to_numpy(dtype=np.float64)
                    ex_m = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in df_b["date"]], dtype=bool)
                    gf = geometric_summary(r)
                    ge = geometric_summary(r[ex_m])
                    book_rows.append(
                        {
                            "arm": f"{family} N={n_v} H={h_v}",
                            "full_cagr": gf["cagr"],
                            "full_lg": gf["log_growth"],
                            "full_arith_bp": gf["arith_bp_d"],
                            "full_drag_bp": gf["vol_drag_bp_d"],
                            "full_mdd": gf["mdd"],
                            "full_calmar": gf["calmar"],
                            "full_sharpe": gf["sharpe"],
                            "ex_cagr": ge["cagr"],
                            "ex_lg": ge["log_growth"],
                            "ex_arith_bp": ge["arith_bp_d"],
                            "ex_drag_bp": ge["vol_drag_bp_d"],
                            "ex_mdd": ge["mdd"],
                            "ex_calmar": ge["calmar"],
                            "ex_sharpe": ge["sharpe"],
                            "ann_to": meta_b["annual_turnover"],
                            "rt_bps": meta_b["weighted_rt_bps"],
                            "mean_pos": meta_b["mean_positions"],
                        }
                    )
                    if n_v == 20 and h_v == 5:
                        opening_rows.extend(summarize_three_lens_returns(df_b, variant=f"{family} N=20 H=5", capital=CB_CAPITAL))

        # 2. B-style wide hold (M in {50, 100} low-premium bottom-50%, bottom-30% exit) + B=200 Random-Exit control
        rand_exit_results: dict[str, Any] = {}
        for m_v in (50, 100):
            df_w, meta_w = simulate_cb_portfolio(
                cal_dates, cb_syms, cb_open, cb_close, cb_valid, c1_signals,
                mode="b_wide", n_target=m_v, h_review=5, exit_q=0.30,
                eligible_entry_by_day=low_prem_elig, capital=CB_CAPITAL, collect_exit_counts=True,
            )
            r = df_w["return_"].to_numpy(dtype=np.float64)
            ex_m = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in df_w["date"]], dtype=bool)
            gf = geometric_summary(r)
            ge = geometric_summary(r[ex_m])
            book_rows.append(
                {
                    "arm": f"B-Wide LowPrem M={m_v} q=30% H=5",
                    "full_cagr": gf["cagr"],
                    "full_lg": gf["log_growth"],
                    "full_arith_bp": gf["arith_bp_d"],
                    "full_drag_bp": gf["vol_drag_bp_d"],
                    "full_mdd": gf["mdd"],
                    "full_calmar": gf["calmar"],
                    "full_sharpe": gf["sharpe"],
                    "ex_cagr": ge["cagr"],
                    "ex_lg": ge["log_growth"],
                    "ex_arith_bp": ge["arith_bp_d"],
                    "ex_drag_bp": ge["vol_drag_bp_d"],
                    "ex_mdd": ge["mdd"],
                    "ex_calmar": ge["calmar"],
                    "ex_sharpe": ge["sharpe"],
                    "ann_to": meta_w["annual_turnover"],
                    "rt_bps": meta_w["weighted_rt_bps"],
                    "mean_pos": meta_w["mean_positions"],
                }
            )
            opening_rows.extend(summarize_three_lens_returns(df_w, variant=f"B-Wide LowPrem M={m_v}", capital=CB_CAPITAL))

            # Random-exit control (B = 200 replicates)
            ex_cnts = meta_w.pop("exit_counts")
            null_ex_lg = np.empty(N_RAND_EXIT_REPS, dtype=np.float64)
            null_full_lg = np.empty(N_RAND_EXIT_REPS, dtype=np.float64)
            for rep in range(N_RAND_EXIT_REPS):
                rng_r = np.random.default_rng(SEED_CBX + m_v * 1000 + rep)
                df_r, _ = simulate_cb_portfolio(
                    cal_dates, cb_syms, cb_open, cb_close, cb_valid, c1_signals,
                    mode="b_wide", n_target=m_v, h_review=5, exit_q=0.30,
                    eligible_entry_by_day=low_prem_elig, capital=CB_CAPITAL,
                    random_exit_counts=ex_cnts, random_exit_rng=rng_r,
                )
                rr = df_r["return_"].to_numpy(dtype=np.float64)
                null_full_lg[rep] = geometric_summary(rr)["log_growth"]
                null_ex_lg[rep] = geometric_summary(rr[ex_m])["log_growth"]
            p_ex = float((1 + np.sum(null_ex_lg >= ge["log_growth"])) / (N_RAND_EXIT_REPS + 1))
            p_full = float((1 + np.sum(null_full_lg >= gf["log_growth"])) / (N_RAND_EXIT_REPS + 1))
            rand_exit_results[f"M{m_v}"] = {
                "n_reps": N_RAND_EXIT_REPS,
                "obs_ex_lg": ge["log_growth"],
                "null_ex_lg_mean": float(np.mean(null_ex_lg)),
                "null_ex_lg_sd": float(np.std(null_ex_lg, ddof=1)),
                "p_perm_ex": p_ex,
                "obs_full_lg": gf["log_growth"],
                "null_full_lg_mean": float(np.mean(null_full_lg)),
                "p_perm_full": p_full,
            }

        books_summary = {
            "ran": True,
            "books_table": book_rows,
            "random_exit_controls": rand_exit_results,
        }
        pd.DataFrame(book_rows).to_csv(RESULTS_DIR / "cbx_books.csv", index=False)

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("s2_cbx_finish")

    verdict = "SCREEN_CLEARED_DESCRIPTIVE" if stop_cleared else "STOPPED_AT_SCREEN"
    summary: dict[str, Any] = {
        "experiment": "E024",
        "idea_id": "I026",
        "trial_family": "l7_cbx",
        "screening_only": True,
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "stop_rule_cleared": stop_cleared,
        "audit_by_year": audit_by_yr,
        "stock_side_ic_full": stk_ic_full,
        "stock_side_ic_cb_subset": stk_ic_cb,
        "cb_subset_sg_shares": cb_subset_sg_shares,
        "cb_side_ic_overall": cb_ic_overall,
        "cb_side_ic_by_premium_quintile": prem_quintile_ics,
        "cb_side_ic_by_price_quintile": px_quintile_ics,
        "opening_rows": opening_rows,
        "books": books_summary,
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "cbx_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_cbx_report(summary)
    _log_cbx(summary)
    return summary


def _write_cbx_report(summary: dict[str, Any]) -> None:
    q1 = summary["cb_side_ic_by_premium_quintile"][0]
    lines: list[str] = [
        "# L7 S2 (E024 / I026) — CB Cross-Asset Transfer Screen (`l7/cbx`) Report",
        "",
        f"- **Verdict:** **`{summary['verdict']}`** (**Screening only** — CB 2022–2024 was used by earlier `cb_research`; `C1_POS` was selected on 2022–2024 stock data).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/cbx/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        f"- **Stop rule check (Q1 low-premium CB-side IC `> 0.02` AND HAC6 `t >= 2.0`):** Observed `Q1 IC = {q1['full']['mean']:+.5f}` (`HAC6 t = {q1['full']['t']:+.2f}`, `ex-2024-09..11 IC = {q1['ex_ep']['mean']:+.5f}, t = {q1['ex_ep']['t']:+.2f}`) -> **{'CLEARED' if summary['stop_rule_cleared'] else 'STOPPED AT SCREEN'}**.",
        "- **Data-audit caveat:** `bond_conversion_price_history` contains initial conversion prices only (no post-issue downward reset `下修` events). Effective conversion prices are causally adjusted for stock splits/dividends via as-of HFQ factor ratios; unobserved downward resets remain a known database limitation.",
        "",
    ]

    if summary["books"]["ran"] and summary["opening_rows"]:
        lines.extend([
            "## 1. Opening Returns Table (CB Descriptive Books vs Benchmarks; 0 BSE CBs)",
            "",
            format_three_lens_returns_table(summary["opening_rows"]),
            "",
        ])
    else:
        lines.extend([
            "## 1. Opening Screen Summary (Stopped at Screen per Pre-Registered Stop Rule)",
            "",
            "| Scope | Full RankIC | Full HAC6 `t` | `ex-2024-09..11` RankIC | `ex-2024-09..11` HAC6 `t` | Mean N/day |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Stock-Side Full Universe (`hold_resid5`) | {summary['stock_side_ic_full']['full']['mean']:+.5f} | {summary['stock_side_ic_full']['full']['t']:+.2f} | {summary['stock_side_ic_full']['ex_ep']['mean']:+.5f} | {summary['stock_side_ic_full']['ex_ep']['t']:+.2f} | {summary['stock_side_ic_full']['mean_n']:.0f} |",
            f"| Stock-Side CB-Underlying Subset (`hold_resid5`) | {summary['stock_side_ic_cb_subset']['full']['mean']:+.5f} | {summary['stock_side_ic_cb_subset']['full']['t']:+.2f} | {summary['stock_side_ic_cb_subset']['ex_ep']['mean']:+.5f} | {summary['stock_side_ic_cb_subset']['ex_ep']['t']:+.2f} | {summary['stock_side_ic_cb_subset']['mean_n']:.0f} |",
            f"| CB-Side Overall (`t+1 -> t+6 open` vs CB EW) | {summary['cb_side_ic_overall']['full']['mean']:+.5f} | {summary['cb_side_ic_overall']['full']['t']:+.2f} | {summary['cb_side_ic_overall']['ex_ep']['mean']:+.5f} | {summary['cb_side_ic_overall']['ex_ep']['t']:+.2f} | {summary['cb_side_ic_overall']['mean_n']:.0f} |",
            f"| **CB-Side Low-Premium Q1 (Stop-Rule Gate)** | **{q1['full']['mean']:+.5f}** | **{q1['full']['t']:+.2f}** | **{q1['ex_ep']['mean']:+.5f}** | **{q1['ex_ep']['t']:+.2f}** | {q1['mean_n']:.0f} |",
            "",
        ])

    lines.extend([
        "## 2. CB Database Coverage Audit per Year (`2022–2024`, Strictly `<= 2024-12-31`, Zero Interpolation)",
        "",
        "| Year | Cal Days | CB Obs Days | Unique CBs | Mean CBs/day (Min–Max) | Mapped Underlying% | Scored `C1_POS`% | Valid Premium% | Missing CB-Days in Span |",
        "|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ])
    for a in summary["audit_by_year"]:
        lines.append(
            f"| {a['year']} | {a['cal_trading_days']} | {a['cb_obs_days']} | {a['unique_cbs']} | "
            f"{a['mean_cbs_per_day']:.1f} ({a['min_cbs_per_day']}–{a['max_cbs_per_day']}) | "
            f"{a['mapped_underlying_share']*100:.2f}% | {a['scored_c1_pos_share']*100:.2f}% | "
            f"{a['valid_premium_share']*100:.2f}% | {a['missing_cb_days_in_span']} ({a['missing_cb_day_rate']*100:.2f}%) |"
        )

    sg = summary["cb_subset_sg_shares"]
    lines.extend([
        "",
        "## 3. Stock-Side IC (CB-Underlying Subset vs Full Universe) & Liquidity Mix",
        "",
        f"- **CB-underlying subset liquidity tercile share:** `sg0` (low-liq) = **{sg['sg0']*100:.1f}%**, `sg1` = **{sg['sg1']*100:.1f}%**, `sg2` (high-liq) = **{sg['sg2']*100:.1f}%**.",
        "",
        "| Stock Universe | Full IC (HAC6 `t`) | `ex-2024-09..11` IC (`t`) | 2022 IC | 2023 IC | 2024 IC | Mean N/day |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for lbl, st in (("Full Universe", summary["stock_side_ic_full"]), ("CB-Underlying Subset", summary["stock_side_ic_cb_subset"])):
        lines.append(
            f"| **{lbl}** | {st['full']['mean']:+.5f} ({st['full']['t']:+.2f}) | "
            f"{st['ex_ep']['mean']:+.5f} ({st['ex_ep']['t']:+.2f}) | "
            f"{st['by_year']['2022']['mean']:+.5f} | {st['by_year']['2023']['mean']:+.5f} | "
            f"{st['by_year']['2024']['mean']:+.5f} | {st['mean_n']:.0f} |"
        )

    lines.extend([
        "",
        "## 4. CB-Side IC (`t+1 CB open -> t+6 CB open` Excess over CB EW)",
        "",
        "### 4.1 By Conversion-Premium Quintile (`Q1` = Lowest Premium / Highest Equity Delta .. `Q5` = Bond-Like)",
        "",
        "| Bucket | Median Prem | Mean CB Px | Full IC (HAC6 SE, `t`) | `ex-2024-09..11` IC (`t`) | 2022 IC | 2023 IC | 2024 IC | Mean N/day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Overall CB** | — | — | {summary['cb_side_ic_overall']['full']['mean']:+.5f} (±{summary['cb_side_ic_overall']['full']['se']:.5f}, `t={summary['cb_side_ic_overall']['full']['t']:+.2f}`) | {summary['cb_side_ic_overall']['ex_ep']['mean']:+.5f} (`t={summary['cb_side_ic_overall']['ex_ep']['t']:+.2f}`) | {summary['cb_side_ic_overall']['by_year']['2022']['mean']:+.5f} | {summary['cb_side_ic_overall']['by_year']['2023']['mean']:+.5f} | {summary['cb_side_ic_overall']['by_year']['2024']['mean']:+.5f} | {summary['cb_side_ic_overall']['mean_n']:.0f} |",
    ])
    for q in summary["cb_side_ic_by_premium_quintile"]:
        lines.append(
            f"| **{q['quintile']}** | {q['median_premium']*100:+.1f}% | {q['mean_cb_price']:.1f} | "
            f"{q['full']['mean']:+.5f} (±{q['full']['se']:.5f}, `t={q['full']['t']:+.2f}`) | "
            f"{q['ex_ep']['mean']:+.5f} (`t={q['ex_ep']['t']:+.2f}`) | "
            f"{q['by_year']['2022']['mean']:+.5f} | {q['by_year']['2023']['mean']:+.5f} | "
            f"{q['by_year']['2024']['mean']:+.5f} | {q['mean_n']:.0f} |"
        )

    lines.extend([
        "",
        "### 4.2 By CB Close-Price Quintile (`Q1` = Lowest Price .. `Q5` = Highest Price)",
        "",
        "| Bucket | Mean CB Px | Mean Prem | Full IC (HAC6 SE, `t`) | `ex-2024-09..11` IC (`t`) | Mean N/day |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for q in summary["cb_side_ic_by_price_quintile"]:
        lines.append(
            f"| **{q['quintile']}** | {q['mean_cb_price']:.1f} | {q['mean_premium']*100:+.1f}% | "
            f"{q['full']['mean']:+.5f} (±{q['full']['se']:.5f}, `t={q['full']['t']:+.2f}`) | "
            f"{q['ex_ep']['mean']:+.5f} (`t={q['ex_ep']['t']:+.2f}`) | {q['mean_n']:.0f} |"
        )

    if summary["books"]["ran"]:
        lines.extend([
            "",
            "## 5. Descriptive CB Books & Random-Exit Control (1M RMB, 1 bp Comm, 0 Stamp, `max(0.5 tick, 2 bp)` Spread, 10-Bond Lot)",
            "",
            "| Arm | Full CAGR | Full Log-Growth | Full Arith / σ²/2 (bp/d) | Full MDD | Full Calmar | Full Sharpe | `ex-ep` CAGR | `ex-ep` Log-Growth | `ex-ep` Calmar | `ex-ep` Sharpe | Ann TO | RT (bps) | Mean Pos |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for b in summary["books"]["books_table"]:
            lines.append(
                f"| **{b['arm']}** | {_fmt_pct(b['full_cagr'])} | {_fmt_pct(b['full_lg'])} | "
                f"{b['full_arith_bp']:+.2f} / {b['full_drag_bp']:.2f} | {_fmt_pct(b['full_mdd'])} | "
                f"{_fmt_f(b['full_calmar'], 2, True)} | {_fmt_f(b['full_sharpe'], 3)} | "
                f"{_fmt_pct(b['ex_cagr'])} | {_fmt_pct(b['ex_lg'])} | {_fmt_f(b['ex_calmar'], 2, True)} | "
                f"{_fmt_f(b['ex_sharpe'], 3)} | {b['ann_to']:.2f}x | {b['rt_bps']:.1f} | {b['mean_pos']:.1f} |"
            )
        lines.extend([
            "",
            "### 5.1 B-Wide Random-Exit Control (`B = 200` Replicates, `p = (1 + count) / (B + 1)`)",
            "",
            "| Arm | Obs `ex-ep` Log-Growth | Null `ex-ep` Mean ± SD | `p_perm` (`ex-ep`) | Obs Full Log-Growth | Null Full Mean | `p_perm` (Full) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for mk, rc in summary["books"]["random_exit_controls"].items():
            lines.append(
                f"| **B-Wide {mk}** | {_fmt_pct(rc['obs_ex_lg'])} | {_fmt_pct(rc['null_ex_lg_mean'])} ± {rc['null_ex_lg_sd']*100:.2f}% | "
                f"`{rc['p_perm_ex']:.4f}` | {_fmt_pct(rc['obs_full_lg'])} | {_fmt_pct(rc['null_full_lg_mean'])} | `{rc['p_perm_full']:.4f}` |"
            )

    lines.extend([
        "",
        "## 6. Artifacts",
        "",
        f"- [`cbx_summary.json`](file:///D:/quant/research_reframe/l7/cbx/results/cbx_summary.json)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_cbx(summary: dict[str, Any]) -> None:
    q1 = summary["cb_side_ic_by_premium_quintile"][0]["full"]
    ov = summary["cb_side_ic_overall"]["full"]
    stk = summary["stock_side_ic_cb_subset"]["full"]
    log_attempt(
        "l7_cbx",
        {
            "scope": "l7_cbx",
            "status": "completed",
            "screening_only": True,
            "verdict": summary["verdict"],
            "stop_rule_cleared": summary["stop_rule_cleared"],
            "prereg_sha256": summary["prereg_sha256"],
            "stock_ic_cb_subset": stk["mean"],
            "cb_ic_overall": ov["mean"],
            "cb_ic_q1_low_prem": q1["mean"],
            "cb_ic_q1_t": q1["t"],
        },
        experiment="E024",
        idea_id="I026",
        fits=0,
    )
    append_experiment_csv(
        "E024",
        date_str="2026-12-04",
        name="L7 S2: C1_POS跨资产迁移至可转债筛查(l7/cbx)",
        ideas="I026",
        metric="CB-subset Stock IC, CB-side Overall & Q1 Low-Prem IC (HAC6), Descriptive CB Books",
        result=f"Stk_CB_IC={stk['mean']:+.4f}, CB_all_IC={ov['mean']:+.4f}(t={ov['t']:+.2f}), CB_Q1_IC={q1['mean']:+.4f}(t={q1['t']:+.2f})",
        conclusion=f"{summary['verdict']} (仅筛查，2022-24已被cb_research使用)",
        report_path="research_reframe/l7/cbx/REPORT.md",
    )


if __name__ == "__main__":
    res = run_s2_cbx()
    print(f"\n[S2 CBX DONE] verdict={res['verdict']} elapsed={res['elapsed_seconds']:.1f}s")
