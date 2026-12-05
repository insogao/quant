"""Strictly causal daily volatility estimators for L7 Idea I020.

Estimators (all strictly causal on t <= entry_idx, corporate-action consistent):
- `cc`: Close-to-close log-return sample std (ddof=1)
- `parkinson`: Parkinson (1980) high-low range volatility
- `gk`: Garman-Klass (1980) OHLC range volatility
- `rs`: Rogers-Satchell (1991) drift-independent OHLC volatility

Windows: W in {20, 60} trading days, min_samples = max(10, W // 2).
Invalid days (suspect_action == 1, non-positive OHLC, high < low, amount <= 0,
or non-positive/missing factor) are masked to NaN BEFORE rolling estimation.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

ESTIMATORS: tuple[str, ...] = ("cc", "parkinson", "gk", "rs")
WINDOWS: tuple[int, ...] = (20, 60)
ESTIMATOR_KEYS: tuple[str, ...] = tuple(f"{est}_{w}" for est in ESTIMATORS for w in WINDOWS)

_PARKINSON_DENOM: float = 4.0 * math.log(2.0)
_GK_CO_COEFF: float = 2.0 * math.log(2.0) - 1.0


def valid_day_mask(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    """Boolean mask (T, S) of clean trading observations eligible for vol estimation."""
    o = arrays["open"]
    h = arrays["high"]
    l = arrays["low"]
    c = arrays["close"]
    f = arrays["factor"]
    amt = arrays["amount"]
    sus = arrays["suspect_action"]

    valid = (
        np.isfinite(o)
        & np.isfinite(h)
        & np.isfinite(l)
        & np.isfinite(c)
        & np.isfinite(f)
        & np.isfinite(amt)
        & (o > 0.0)
        & (h > 0.0)
        & (l > 0.0)
        & (c > 0.0)
        & (f > 0.0)
        & (amt > 0.0)
        & (h >= l)
        & (np.nan_to_num(sus, nan=1.0) == 0.0)
    )
    return valid


def compute_daily_vol_components(
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute per-day raw components for cc, parkinson, gk, rs (masked to NaN on invalid days)."""
    o = np.asarray(arrays["open"], dtype=np.float64)
    h = np.asarray(arrays["high"], dtype=np.float64)
    l = np.asarray(arrays["low"], dtype=np.float64)
    c = np.asarray(arrays["close"], dtype=np.float64)
    f = np.asarray(arrays["factor"], dtype=np.float64)
    valid = valid_day_mask(arrays)

    # Safe positive copies for vectorized log (masked afterward)
    safe_o = np.where(valid, o, 1.0)
    safe_h = np.where(valid, h, 1.0)
    safe_l = np.where(valid, l, 1.0)
    safe_c = np.where(valid, c, 1.0)

    log_hl = np.log(safe_h / safe_l)
    log_co = np.log(safe_c / safe_o)
    log_hc = np.log(safe_h / safe_c)
    log_ho = np.log(safe_h / safe_o)
    log_lc = np.log(safe_l / safe_c)
    log_lo = np.log(safe_l / safe_o)

    parkinson_var = np.where(valid, (log_hl * log_hl) / _PARKINSON_DENOM, np.nan)
    gk_var = np.where(valid, 0.5 * (log_hl * log_hl) - _GK_CO_COEFF * (log_co * log_co), np.nan)
    rs_var = np.where(valid, log_hc * log_ho + log_lc * log_lo, np.nan)

    # Close-to-close corporate-action-adjusted 1-day log return: r_t = ln((C_t f_t) / (C_{t-1} f_{t-1}))
    adj_c = np.where(valid, c * f, np.nan)
    cc_ret = np.full_like(adj_c, np.nan, dtype=np.float64)
    pair_valid = valid[1:] & valid[:-1]
    safe_curr = np.where(pair_valid, adj_c[1:], 1.0)
    safe_prev = np.where(pair_valid, adj_c[:-1], 1.0)
    cc_ret[1:] = np.where(pair_valid, np.log(safe_curr / safe_prev), np.nan)

    return {
        "cc_ret": cc_ret,
        "parkinson_var": parkinson_var,
        "gk_var": gk_var,
        "rs_var": rs_var,
    }


def compute_all_volatility_matrices(
    arrays: Mapping[str, np.ndarray],
    windows: tuple[int, ...] = WINDOWS,
) -> dict[str, np.ndarray]:
    """Compute all 8 strictly causal (T, S) float64 volatility forecast matrices.

    Entry `sigma[t, s]` uses ONLY observations on days `<= t` (rolling window `[t - W + 1, t]`),
    requiring at least `min_samples = max(10, W // 2)` valid observations.
    """
    comp = compute_daily_vol_components(arrays)
    cc_df = pd.DataFrame(comp["cc_ret"])
    pk_df = pd.DataFrame(comp["parkinson_var"])
    gk_df = pd.DataFrame(comp["gk_var"])
    rs_df = pd.DataFrame(comp["rs_var"])

    out: dict[str, np.ndarray] = {}
    for w in windows:
        min_samples = max(10, w // 2)

        cc_mat = cc_df.rolling(window=w, min_periods=min_samples).std(ddof=1).to_numpy(dtype=np.float64, copy=True)
        pk_mean = pk_df.rolling(window=w, min_periods=min_samples).mean().to_numpy(dtype=np.float64, copy=True)
        gk_mean = gk_df.rolling(window=w, min_periods=min_samples).mean().to_numpy(dtype=np.float64, copy=True)
        rs_mean = rs_df.rolling(window=w, min_periods=min_samples).mean().to_numpy(dtype=np.float64, copy=True)

        pk_mat = np.where(np.isfinite(pk_mean), np.sqrt(np.maximum(0.0, pk_mean)), np.nan)
        gk_mat = np.where(np.isfinite(gk_mean), np.sqrt(np.maximum(0.0, gk_mean)), np.nan)
        rs_mat = np.where(np.isfinite(rs_mean), np.sqrt(np.maximum(0.0, rs_mean)), np.nan)

        out[f"cc_{w}"] = cc_mat
        out[f"parkinson_{w}"] = pk_mat
        out[f"gk_{w}"] = gk_mat
        out[f"rs_{w}"] = rs_mat

    return out
