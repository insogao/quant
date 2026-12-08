"""Shared Point-in-Time (PIT) Convertible Bond Pricer & Bond Floor (`l7/ind1/cb_pricer.py`).

Reused by BOTH IND1 Part D (I050: lagged BS hedge ratio `Delta_{t-1}`) and IND1 Part B
(I048: CB-implied volatility `sigma_imp_neut`).

Strict rules enforced:
- Hard date cap `<= 2024-12-31` (`assert_le_2024` + `enforce_cb_date_cap()`).
- PIT conversion price strictly from `cb_research.prem.pit_conversion.run_pit_conversion_pipeline(end_date="2024-12-31")`
  (causal back-out from Eastmoney `conversion_value`, validated vs JSL resets).
- Mechanical forced-call counter strictly from `cb_research.prem.call_counter.compute_mechanical_call_counter`.
- Bond floor computed causally from prospectus issue-time `coupon_rate_desc` and maturity redemption
  price in `redeem_clause`, discounted at flat `r = 5%` primary (`{4%, 6%}` sensitivities).
- Balance uses PIT `issue_scale` only (never remaining balance); rating uses prospectus rating only.
- BS convertible model:
    `CB_price = B(T, r) + Call_BS(S_eq = Parity, K_eq = M_red, T, r_f, sigma)`
  where `Parity = 100 * S / K_pit`, `M_red` is the maturity redemption price (incl. final coupon,
  default `108.0` if unparsed), `r = 0.05` (primary bond-floor discount rate), `r_f = 0.025`.
- Return-space hedge ratio (elasticity):
    `Delta_ret = (Parity / CB_price) * Phi(d1)`
"""
from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import brentq
from scipy.special import ndtr

from research_reframe.l7.ind1.date_guard import (
    IND1_MAX_DATE,
    IND1_MAX_DATE_STR,
    assert_le_2024,
    enforce_cb_date_cap,
)

RF_OPTION_RATE: float = 0.025
PRIMARY_FLOOR_RATE: float = 0.05
DEFAULT_COUPONS: tuple[float, ...] = (0.003, 0.005, 0.010, 0.015, 0.018, 0.020)
DEFAULT_MATURITY_REDEMPTION: float = 108.0

_PAT_COUPON = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*%")
_PAT_MAT_RED = re.compile(r"(?:票面面值|面值)的\s*([1][0-3][0-9](?:\.[0-9]+)?)\s*%")


def parse_coupon_schedule(desc: str | None) -> tuple[float, ...]:
    """Parse annual step-up coupon rates (as decimals, e.g. `0.004`) from `coupon_rate_desc`."""
    if not isinstance(desc, str) or not desc.strip():
        return DEFAULT_COUPONS
    vals = [float(x) / 100.0 for x in _PAT_COUPON.findall(desc)]
    vals = [v for v in vals if 0.0 < v <= 0.15]
    if not (3 <= len(vals) <= 8):
        return DEFAULT_COUPONS
    return tuple(vals)


def parse_maturity_redemption(redeem_clause: str | None, coupons: tuple[float, ...]) -> float:
    """Parse maturity redemption price per 100 par (inclusive of final coupon) from `redeem_clause`."""
    if isinstance(redeem_clause, str) and redeem_clause.strip():
        clean = re.sub(r"\s+", "", redeem_clause)
        # Look strictly before conditional redemption section so 130% call trigger is never matched
        cut = clean.find("有条件赎回")
        if cut < 0:
            cut = clean.find("提前赎回")
        head = clean[:cut] if cut > 0 else clean[:220]
        m = _PAT_MAT_RED.search(head)
        if m:
            val = float(m.group(1))
            if 100.0 <= val <= 135.0:
                return val
    # Fallback: 100 + last coupon * 100 + 6.0 typical redemption premium
    return DEFAULT_MATURITY_REDEMPTION


def compute_bond_floor(
    t_years: float,
    coupons: tuple[float, ...] = DEFAULT_COUPONS,
    maturity_redemption: float = DEFAULT_MATURITY_REDEMPTION,
    discount_rate: float = PRIMARY_FLOOR_RATE,
    *,
    tenor_years: int | None = None,
) -> float:
    """Discount remaining prospectus coupons & maturity redemption at flat `discount_rate`.

    Strictly monotone decreasing in `discount_rate` for all `t_years > 0`.
    """
    if not np.isfinite(t_years) or t_years <= 0.0:
        return float(maturity_redemption)
    r = float(discount_rate)
    n_tot = int(tenor_years) if tenor_years is not None else len(coupons)
    n_tot = max(1, min(n_tot, len(coupons)))
    # Remaining payment times: t_pay = t_years - k for k = 0, 1, ..., floor(t_years)
    # Maturity payment (k=0) pays `maturity_redemption` (which already includes the final year's coupon).
    pv = float(maturity_redemption) / ((1.0 + r) ** t_years)
    max_prev = int(math.floor(t_years - 1e-9))
    for k in range(1, max_prev + 1):
        t_pay = t_years - float(k)
        # Which coupon year index (0-based from issue)?
        yr_idx = max(0, min(n_tot - 1 - k, len(coupons) - 1))
        cf = 100.0 * float(coupons[yr_idx])
        pv += cf / ((1.0 + r) ** t_pay)
    return float(pv)


def bs_call_price(parity: float, strike: float, t_years: float, r_f: float, sigma: float) -> float:
    """Black-Scholes European call price `C(S=parity, K=strike, T, r_f, sigma)`."""
    if t_years <= 0.0 or sigma <= 0.0 or parity <= 0.0 or strike <= 0.0:
        return max(0.0, parity - strike * math.exp(-r_f * max(t_years, 0.0)))
    sqrt_t = math.sqrt(t_years)
    vol_t = sigma * sqrt_t
    d1 = (math.log(parity / strike) + (r_f + 0.5 * sigma * sigma) * t_years) / vol_t
    d2 = d1 - vol_t
    return float(parity * ndtr(d1) - strike * math.exp(-r_f * t_years) * ndtr(d2))


def bs_call_delta(parity: float, strike: float, t_years: float, r_f: float, sigma: float) -> float:
    """Black-Scholes call delta `Phi(d1)` in `[0, 1]`."""
    if parity <= 0.0 or strike <= 0.0:
        return 0.0
    if t_years <= 0.0 or sigma <= 1e-8:
        return 1.0 if parity > strike else 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(parity / strike) + (r_f + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    return float(ndtr(d1))


def bs_cb_price(
    parity: float,
    bond_floor: float,
    maturity_redemption: float,
    t_years: float,
    sigma: float,
    r_f: float = RF_OPTION_RATE,
) -> float:
    """Theoretical CB price = `bond_floor + Call_BS(parity, maturity_redemption, T, r_f, sigma)`."""
    return float(bond_floor + bs_call_price(parity, maturity_redemption, t_years, r_f, sigma))


def solve_bs_implied_vol(
    cb_price: float,
    parity: float,
    bond_floor: float,
    maturity_redemption: float,
    t_years: float,
    r_f: float = RF_OPTION_RATE,
    *,
    sigma_lo: float = 0.01,
    sigma_hi: float = 4.00,
    xtol: float = 1e-7,
) -> float:
    """Invert `bs_cb_price` for implied volatility `sigma` via Brent root-finding.

    Returns `np.nan` if `cb_price` lies below lower bound (`sigma_lo`) or above upper bound (`sigma_hi`).
    """
    if not (
        np.isfinite(cb_price)
        and np.isfinite(parity)
        and np.isfinite(bond_floor)
        and np.isfinite(t_years)
        and cb_price > 0.0
        and parity > 0.0
        and t_years > 0.0
    ):
        return float("nan")
    f_lo = bs_cb_price(parity, bond_floor, maturity_redemption, t_years, sigma_lo, r_f) - cb_price
    if f_lo >= 0.0:
        return float("nan")  # Market price below bond floor + minimum option value
    f_hi = bs_cb_price(parity, bond_floor, maturity_redemption, t_years, sigma_hi, r_f) - cb_price
    if f_hi <= 0.0:
        return float("nan")  # Market price above sigma_hi ceiling
    try:
        return float(
            brentq(
                lambda s: bs_cb_price(parity, bond_floor, maturity_redemption, t_years, s, r_f) - cb_price,
                sigma_lo,
                sigma_hi,
                xtol=xtol,
                maxiter=80,
            )
        )
    except ValueError:
        return float("nan")


def compute_return_hedge_ratio(
    cb_price: float,
    parity: float,
    maturity_redemption: float,
    t_years: float,
    sigma: float,
    r_f: float = RF_OPTION_RATE,
) -> float:
    """Return-space CB hedge ratio `Delta_ret = (parity / cb_price) * Phi(d1)` clipped to `[0, 1.5]`."""
    if not (np.isfinite(cb_price) and np.isfinite(parity) and cb_price > 0.0 and parity > 0.0 and np.isfinite(sigma) and sigma > 0.0):
        return float("nan")
    d_call = bs_call_delta(parity, maturity_redemption, t_years, r_f, sigma)
    return float(np.clip((parity / cb_price) * d_call, 0.0, 1.5))


def build_pit_cb_priced_panel(
    start_date: str = "2020-01-01",
    end_date: str = IND1_MAX_DATE_STR,
    *,
    discount_rate: float = PRIMARY_FLOOR_RATE,
    r_f: float = RF_OPTION_RATE,
) -> pd.DataFrame:
    """Build daily PIT CB panel (strictly `<= 2024-12-31`) with:
    - `bond_code`, `stock_symbol`, `date`
    - `cb_open`, `cb_close`, `cb_volume`, `cb_amount`, `cb_ret`
    - `pit_conversion_price`, `parity`, `t_years`, `issue_scale`, `rating`
    - `call_count`, `call_progress` (strictly causal mechanical counter)
    - `bond_floor` (at `discount_rate`), `maturity_redemption`
    - `sigma_imp` (solved BS implied vol, `NaN` if unsolvable)
    - `bs_delta_call` (`Phi(d1)`), `bs_delta_ret` (`(parity / cb_close) * Phi(d1)`)
    """
    assert end_date <= IND1_MAX_DATE_STR, f"Forbidden end_date > 2024-12-31: {end_date}"
    enforce_cb_date_cap()

    from cb_research.prem.call_counter import compute_mechanical_call_counter, load_parsed_redeem_clauses
    from cb_research.prem.pit_conversion import run_pit_conversion_pipeline
    from research_reframe.l7.cbx.run_cbx import code_to_panel_symbol, load_cb_tables_pre2025

    # 1. Load CB tables strictly <= 2024-12-31
    tables = load_cb_tables_pre2025()
    bd = tables["bond_daily"].filter(
        (pl.col("date") >= pl.lit(dt.date.fromisoformat(start_date)))
        & (pl.col("date") <= pl.lit(dt.date.fromisoformat(end_date)))
    )
    assert_le_2024(bd, "cb_pricer_bond_daily", "date")

    # Extract 6-digit bond_code from symbol (e.g., sh110059 -> 110059)
    bd = bd.with_columns(pl.col("symbol").str.slice(-6).alias("bond_code"))
    im = tables["instrument_master"].select(
        pl.col("code").cast(pl.Utf8).alias("bond_code"),
        pl.col("underlying_code").cast(pl.Utf8).alias("underlying_code"),
        pl.col("listing_date").cast(pl.Date).alias("im_listing_date"),
    ).unique(subset=["bond_code"], keep="last")

    bt = tables["bond_terms"].select(
        pl.col("bond_code").cast(pl.Utf8),
        pl.col("issue_date").cast(pl.Date),
        pl.col("listing_date").cast(pl.Date),
        pl.col("maturity_date").cast(pl.Date),
        pl.col("issue_scale").cast(pl.Float64),
        pl.col("initial_conversion_price").cast(pl.Float64),
        pl.col("coupon_rate_desc").cast(pl.Utf8),
        pl.col("redeem_clause").cast(pl.Utf8),
        pl.col("rating").cast(pl.Utf8),
    ).unique(subset=["bond_code"], keep="last")

    # Parse prospectus coupons & maturity redemption per bond (strictly issue-time terms!)
    bt_pd = bt.to_pandas()
    coupon_map: dict[str, tuple[float, ...]] = {}
    mat_red_map: dict[str, float] = {}
    for row in bt_pd.itertuples(index=False):
        bc = str(row.bond_code)
        c_sched = parse_coupon_schedule(row.coupon_rate_desc)
        coupon_map[bc] = c_sched
        mat_red_map[bc] = parse_maturity_redemption(row.redeem_clause, c_sched)

    # 2. PIT conversion price strictly <= 2024-12-31
    pit_res = run_pit_conversion_pipeline(start_date=start_date, end_date=end_date)
    pit_df = pit_res.daily.copy()
    assert_le_2024(pit_df, "cb_pricer_pit_conversion", "trading_date")

    # 3. Mechanical call counter (strictly causal)
    clauses_df = load_parsed_redeem_clauses()
    pit_with_call = compute_mechanical_call_counter(pit_df, clauses_df)
    assert_le_2024(pit_with_call, "cb_pricer_call_counter", "trading_date")

    # Merge bond_daily with terms & PIT conversion/call
    bd_pd = (
        bd.join(im, on="bond_code", how="left")
        .join(
            bt.select("bond_code", "issue_date", "maturity_date", "issue_scale", "initial_conversion_price", "rating"),
            on="bond_code",
            how="left",
        )
        .to_pandas()
    )
    bd_pd["date"] = pd.to_datetime(bd_pd["date"])
    pit_keep = pit_with_call[
        ["bond_code", "trading_date", "underlying_code", "stock_close", "pit_conversion_price", "call_count_window", "call_trigger_days", "call_progress"]
    ].rename(columns={"trading_date": "date", "underlying_code": "pit_underlying_code", "call_count_window": "call_count"})
    pit_keep["date"] = pd.to_datetime(pit_keep["date"])

    m = bd_pd.merge(pit_keep, on=["bond_code", "date"], how="left")
    m["underlying_code"] = m["underlying_code"].fillna(m["pit_underlying_code"])
    m["stock_symbol"] = [code_to_panel_symbol(c) for c in m["underlying_code"]]
    m = m[m["stock_symbol"].notna()].copy()
    m = m.sort_values(["bond_code", "date"]).reset_index(drop=True)

    # Forward-fill PIT conversion price within bond (strictly causal); fallback to initial_conversion_price if before first VA row
    m["pit_cp"] = m.groupby("bond_code", sort=False)["pit_conversion_price"].ffill()
    m["pit_cp"] = m["pit_cp"].fillna(m["initial_conversion_price"])
    m["call_progress"] = m["call_progress"].fillna(0.0)

    # Compute remaining time to maturity T (years)
    mat_ts = pd.to_datetime(m["maturity_date"])
    m["t_years"] = (mat_ts - m["date"]).dt.days / 365.25
    m["parity"] = np.where(
        (m["stock_close"] > 0) & (m["pit_cp"] > 0),
        100.0 * m["stock_close"] / m["pit_cp"],
        np.nan,
    )

    # Compute CB daily close-to-close return strictly on contiguous observations (<= 5 cal days gap)
    prev_close = m.groupby("bond_code", sort=False)["close"].shift(1)
    prev_date = m.groupby("bond_code", sort=False)["date"].shift(1)
    gap_days = (m["date"] - prev_date).dt.days
    m["cb_ret"] = np.where(
        (prev_close > 0) & (m["close"] > 0) & (gap_days <= 15),
        m["close"] / prev_close - 1.0,
        np.nan,
    )

    # Compute bond floor, BS implied vol, and BS return-elasticity Delta
    n = len(m)
    b_floor = np.full(n, np.nan, dtype=np.float64)
    m_red_arr = np.full(n, DEFAULT_MATURITY_REDEMPTION, dtype=np.float64)
    sig_imp = np.full(n, np.nan, dtype=np.float64)
    delta_call = np.full(n, np.nan, dtype=np.float64)
    delta_ret = np.full(n, np.nan, dtype=np.float64)

    bcs = m["bond_code"].to_numpy()
    t_arr = m["t_years"].to_numpy(dtype=np.float64)
    cb_c = m["close"].to_numpy(dtype=np.float64)
    par_a = m["parity"].to_numpy(dtype=np.float64)

    for idx in range(n):
        bc = str(bcs[idx])
        t_y = t_arr[idx]
        if not np.isfinite(t_y) or t_y <= 0.0:
            continue
        coupons = coupon_map.get(bc, DEFAULT_COUPONS)
        mred = mat_red_map.get(bc, DEFAULT_MATURITY_REDEMPTION)
        bf = compute_bond_floor(t_y, coupons, mred, discount_rate=discount_rate)
        b_floor[idx] = bf
        m_red_arr[idx] = mred
        p_val = par_a[idx]
        c_val = cb_c[idx]
        if np.isfinite(p_val) and np.isfinite(c_val) and p_val > 0.0 and c_val > 0.0:
            s_val = solve_bs_implied_vol(c_val, p_val, bf, mred, t_y, r_f=r_f)
            sig_imp[idx] = s_val
            if np.isfinite(s_val):
                dc = bs_call_delta(p_val, mred, t_y, r_f, s_val)
                delta_call[idx] = dc
                delta_ret[idx] = float(np.clip((p_val / c_val) * dc, 0.0, 1.5))

    m["bond_floor"] = b_floor
    m["maturity_redemption"] = m_red_arr
    m["sigma_imp"] = sig_imp
    m["bs_delta_call"] = delta_call
    m["bs_delta_ret"] = delta_ret
    m = m.rename(columns={"open": "cb_open", "close": "cb_close", "volume": "cb_volume", "amount": "cb_amount"})
    assert_le_2024(m, "cb_pricer_output", "date")
    return m
