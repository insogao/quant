"""E073 INTRADAY-PULSE cost model (spec v0.2 §2). Vectorised per-leg costs in CNY.

Main lens = `exec_v2.compute_user_fees` (user account: 0.85bp commission + 0.1bp transfer, no minimum; stamp 10bp sell
before 2023-08-28, 5bp after; half-spread max(5bp, 0.5 tick / price); sqrt impact sigma * sqrt(value / amount)),
re-implemented vectorised and unit-tested equal to the scalar function.
Lenses:
  - spread "cs": half-spread = max(Corwin-Schultz estimate / 2, 0.5 tick / price, 5bp)   (spec: max(CS, 1 tick, 5bp))
  - commission "c25min5": 2.5bp + transfer 0.1bp per side, minimum 5 CNY per order
  - impact multiplier x2 / x3 (DeepSeek review: impact at pulse times is underestimated with daily sigma / amount)
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from research_reframe.common.exec_v2 import STAMP_CUT_TS, USER_COMM_RATE, USER_TRANSFER_RATE

TICK = 0.01
STAMP_CUT = STAMP_CUT_TS.date()


def stamp_rate(dates) -> np.ndarray | float:
    """Sell stamp-duty rate; a scalar date (the usual case: one trading day) returns a float without array work."""
    if isinstance(dates, (dt.date, np.datetime64, str)):
        dd = dates if isinstance(dates, dt.date) else dt.date.fromisoformat(str(dates)[:10])
        return 0.0005 if dd >= STAMP_CUT else 0.001
    d = np.asarray(dates).astype("datetime64[D]")
    return np.where(d >= np.datetime64(STAMP_CUT), 0.0005, 0.001)


def half_spread_rate(price: np.ndarray, cs_spread: np.ndarray | None = None) -> np.ndarray:
    """Main: max(5bp, 0.5 tick/price) (== compute_user_fees spread_mode='tick').
    CS lens: max(CS/2, 0.5 tick/price, 5bp) where CS is the Corwin-Schultz *full* spread estimate."""
    p = np.asarray(price, dtype=np.float64)
    base = np.maximum(0.0005, 0.5 * TICK / np.where(p > 0, p, np.nan))
    if cs_spread is None:
        return base
    return np.maximum(base, 0.5 * np.nan_to_num(np.asarray(cs_spread, dtype=np.float64), nan=0.0))


def leg_cost(value: np.ndarray, price: np.ndarray, sell: np.ndarray | bool, dates: np.ndarray, sigma: np.ndarray, amount: np.ndarray,
             *, comm: str = "user", cs_spread: np.ndarray | None = None, impact_mult: float = 1.0) -> dict[str, np.ndarray]:
    """Per-leg cost components in CNY (all arrays broadcast to the same shape)."""
    v = np.abs(np.asarray(value, dtype=np.float64))
    sell = np.broadcast_to(np.asarray(sell, dtype=bool), v.shape)
    if comm == "user":
        commission = v * (USER_COMM_RATE + USER_TRANSFER_RATE)
    elif comm == "c25min5":
        commission = np.maximum(v * 0.00025, 5.0) + v * USER_TRANSFER_RATE
    else:
        raise ValueError(comm)
    commission = np.where(v > 0, commission, 0.0)
    stamp = np.where(sell, v * stamp_rate(dates), 0.0)
    spread = v * half_spread_rate(np.broadcast_to(np.asarray(price, dtype=np.float64), v.shape), cs_spread)
    imp = np.minimum(0.10, np.maximum(0.0, np.asarray(sigma, dtype=np.float64)) * np.sqrt(v / np.maximum(np.asarray(amount, dtype=np.float64), 1.0)))
    impact = v * imp * impact_mult
    return {"commission": commission, "stamp": stamp, "spread": np.where(v > 0, spread, 0.0), "impact": np.where(v > 0, impact, 0.0)}


def total(c: dict[str, np.ndarray]) -> np.ndarray:
    return c["commission"] + c["stamp"] + c["spread"] + c["impact"]


def corwin_schultz(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Corwin & Schultz (2012) spread estimate from two consecutive bars' high/low (last axis = time).
    Returns the estimate aligned to the second bar of each pair (first column NaN); negative estimates -> 0."""
    h = np.asarray(high, dtype=np.float64)
    lo = np.asarray(low, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        b1 = np.log(h / lo) ** 2
        beta = b1[..., 1:] + b1[..., :-1]
        h2 = np.maximum(h[..., 1:], h[..., :-1])
        l2 = np.minimum(lo[..., 1:], lo[..., :-1])
        gamma = np.log(h2 / l2) ** 2
        k = 3.0 - 2.0 * np.sqrt(2.0)
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    s = np.where(np.isfinite(s), np.maximum(s, 0.0), np.nan)
    pad = np.full(h.shape[:-1] + (1,), np.nan)
    return np.concatenate([pad, s], axis=-1)


def to_date64(d) -> np.datetime64:
    return np.datetime64(d if isinstance(d, dt.date) else str(d), "D")
