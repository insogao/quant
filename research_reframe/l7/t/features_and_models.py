"""Pre-declared market-state features, walk-forward L2 logistic model, exposure mapping, and controls.

Binding specification:
- L7_SYNTHESIS_v1.0.md Rulings 2, 3, 7, 8.
- Pre-declared feature list (EXACTLY 8 features, frozen BEFORE fitting):
  1. `sg0_trend_20d`:  20-trading-day cumulative return of sg0
  2. `sg0_trend_250d`: 250-trading-day cumulative return of sg0
  3. `sg0_vol_20d`:    20-trading-day realized volatility of sg0 daily returns (std, ddof=1, *sqrt(252))
  4. `breadth_20d`:    20-trading-day rolling mean of market net breadth (pct_up - pct_down)
  5. `limit_net_20d`:  20-trading-day rolling mean of (n_limit_up - n_limit_down) / n_tradable
  6. `nhnl_60d`:       5-trading-day rolling mean of (n_high_60d - n_low_60d) / n_eligible_60d
  7. `amt_z_60d`:      60-trading-day rolling z-score of log(total_amount)
  8. `disp_20d`:       20-trading-day rolling mean of cross-sectional ret_dispersion

Model (fixed in advance, zero OOS tuning):
- L2-regularized logistic regression (`LogisticRegression(penalty='l2', C=0.1, solver='lbfgs', max_iter=1000)`)
  inside a `StandardScaler` pipeline fitted strictly on each fold's purged expanding training window.
- Target label: `y_t = 1` iff next-20-trading-day cumulative sg0 return > 0 (`label_end_idx = idx + 20`).
- Walk-forward by calendar year `Y in {2016..2024}`, expanding window starting 2011, strictly enforcing
  `label_end_idx <= cutoff_idx(Y-1)` (20-trading-day purge before each training cutoff).
- Exposure map (literal Ruling 3):
  - `raw_t = clip(2 * p_hat_t - 0.5, 0, 1)`
  - `target_t = round_to_quarter(raw_t) in {0.0, 0.25, 0.50, 0.75, 1.0}`
  - Change current exposure ONLY if `|target_t - current| >= 0.25`; applied at T+1.
- Switching cost: 20 bp (`0.0020`) per unit of exposure change `|e_t - e_{t-1}|`.

Controls (2016-2024, same sg0 return series & 20 bp cost, T+1 applied):
- `B0`: Always 100% (`e_t = 1.0`).
- `Const`: Constant exposure equal to Learned-T's 2016-2024 mean exposure (`e_t = e_bar`).
- `B1`: Volatility-managed (Moreira & Muir 2017): causal walk-forward `c_Y = median(RV_21_train)`,
        `raw = clip(c_Y / RV_21, 0, 1)`, same quarter-step map/threshold, T+1.
- `B2`: 200-day MA rule: `1[sg0_nav > MA200(sg0_nav)]`, T+1.
- `B3`: 12-1 time-series momentum: `1[sg0_nav(t-21)/sg0_nav(t-252) - 1 > 0]`, T+1.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .sg0_index import MARKET_DAILY_PATH, assert_strict_pre_2025

# Frozen 8 pre-declared market-state features (NEVER altered after fitting!)
FEATURE_NAMES: tuple[str, ...] = (
    "sg0_trend_20d",
    "sg0_trend_250d",
    "sg0_vol_20d",
    "breadth_20d",
    "limit_net_20d",
    "nhnl_60d",
    "amt_z_60d",
    "disp_20d",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "sg0_trend_20d": "20-trading-day cumulative sg0 return (short-term small-cap trend)",
    "sg0_trend_250d": "250-trading-day cumulative sg0 return (long-term small-cap trend)",
    "sg0_vol_20d": "20-trading-day realized volatility of sg0 daily returns (annualized)",
    "breadth_20d": "20-trading-day rolling mean of market net breadth (pct_up - pct_down)",
    "limit_net_20d": "20-trading-day rolling mean of (n_limit_up - n_limit_down) / n_tradable",
    "nhnl_60d": "5-trading-day rolling mean of (n_high_60d - n_low_60d) / n_eligible_60d",
    "amt_z_60d": "60-trading-day rolling z-score of log(total_amount)",
    "disp_20d": "20-trading-day rolling mean of cross-sectional return dispersion (ret_dispersion)",
}

LOGIT_C: float = 0.1
LABEL_HORIZON_DAYS: int = 20
EXPOSURE_COST_BPS: float = 20.0
EXPOSURE_COST_RATE: float = EXPOSURE_COST_BPS / 10_000.0
PRED_YEARS: tuple[int, ...] = (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024)


def round_to_quarter(val: float) -> float:
    """Round clipped [0, 1] value to nearest quarter in {0.0, 0.25, 0.5, 0.75, 1.0} (half-up)."""
    clipped = min(1.0, max(0.0, float(val)))
    return float(math.floor(clipped * 4.0 + 0.5 + 1e-12) / 4.0)


def prob_to_exposure_target(p: float) -> float:
    """Exact Ruling 3 map: e = round_to_quarter(clip(2*p - 0.5, 0, 1))."""
    raw = min(1.0, max(0.0, 2.0 * float(p) - 0.5))
    return round_to_quarter(raw)


def apply_exposure_threshold(
    targets: np.ndarray,
    *,
    min_step: float = 0.25,
    initial_exposure: float | None = None,
    raw_mode: bool = False,
) -> np.ndarray:
    """Apply threshold rule: change exposure only when |target - current| >= min_step.

    If `raw_mode=False` (literal spec): `targets` are quarter-rounded targets in {0, 0.25, ..., 1}.
    If `raw_mode=True` (descriptive hysteresis sensitivity): `targets` are continuous raw values in [0, 1];
    only when `|raw - current| >= min_step` do we snap `current = round_to_quarter(raw)`.
    """
    n = len(targets)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    eps = 1e-12
    cur = (
        round_to_quarter(float(targets[0]))
        if initial_exposure is None
        else float(initial_exposure)
    )
    for i in range(n):
        t_val = float(targets[i])
        if not np.isfinite(t_val):
            out[i] = cur
            continue
        if raw_mode:
            if abs(t_val - cur) >= min_step - eps:
                cur = round_to_quarter(t_val)
        else:
            q_val = round_to_quarter(t_val)
            if abs(q_val - cur) >= min_step - eps:
                cur = q_val
        out[i] = cur
    return out


def compute_market_state_features(
    sg0_df: pl.DataFrame,
    market_daily_df: pl.DataFrame,
) -> pd.DataFrame:
    """Compute the 8 strictly causal pre-declared market-state features + forward 20d sg0 label.

    Every feature at row index `t` uses strictly data from indices `<= t`.
    Every label at row index `t` uses strictly forward sg0 returns `(t+1 .. t+20)`,
    with `label_end_idx = t + 20`.
    """
    assert_strict_pre_2025(sg0_df, "features_sg0")
    assert_strict_pre_2025(market_daily_df, "features_market_daily")

    mkt = (
        market_daily_df.filter(pl.col("scope") == "market")
        .select(
            "date",
            "day_id",
            "ew_ret",
            "pct_up",
            "pct_down",
            "n_tradable",
            "n_limit_up",
            "n_limit_down",
            "n_high_60d",
            "n_low_60d",
            "n_eligible_60d",
            "total_amount",
            "ret_dispersion",
        )
        .sort("date")
    )

    df = (
        sg0_df.select("date", "day_id", "sg0_ret", "sg0_nav", "n_sg0_members", "n_sg0_valid_ret")
        .join(mkt, on=["date", "day_id"], how="inner")
        .sort("date")
        .to_pandas()
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.reset_index(drop=True)
    n = len(df)
    df["row_idx"] = np.arange(n, dtype=np.int64)

    r_sg0 = df["sg0_ret"].to_numpy(dtype=np.float64)
    # Strictly causal cumulative compounding via log(1 + r)
    with np.errstate(invalid="ignore"):
        log1p_sg0 = np.where(np.isfinite(r_sg0) & (r_sg0 > -1.0), np.log1p(r_sg0), np.nan)
    s_log = pd.Series(log1p_sg0)
    s_r = pd.Series(r_sg0)

    # 1 & 2. 20d and 250d cumulative sg0 trends (strictly causal: window [t-w+1 .. t])
    df["sg0_trend_20d"] = np.expm1(s_log.rolling(20, min_periods=20).sum())
    df["sg0_trend_250d"] = np.expm1(s_log.rolling(250, min_periods=250).sum())

    # 3. 20d realized volatility of sg0 daily returns (annualized)
    df["sg0_vol_20d"] = s_r.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)

    # 4. 20d rolling mean of market net breadth (pct_up - pct_down)
    net_breadth = df["pct_up"].astype(float) - df["pct_down"].astype(float)
    df["breadth_20d"] = net_breadth.rolling(20, min_periods=20).mean()

    # 5. 20d rolling mean of (n_limit_up - n_limit_down) / n_tradable
    n_tr = df["n_tradable"].astype(float).replace(0.0, np.nan)
    limit_net_daily = (df["n_limit_up"].astype(float) - df["n_limit_down"].astype(float)) / n_tr
    df["limit_net_20d"] = limit_net_daily.rolling(20, min_periods=20).mean()

    # 6. 5d rolling mean of (n_high_60d - n_low_60d) / n_eligible_60d
    n_elig60 = df["n_eligible_60d"].astype(float)
    nhnl_daily = np.where(
        n_elig60 > 0.0,
        (df["n_high_60d"].astype(float) - df["n_low_60d"].astype(float)) / np.where(n_elig60 > 0.0, n_elig60, 1.0),
        np.nan,
    )
    df["nhnl_60d"] = pd.Series(nhnl_daily).rolling(5, min_periods=5).mean()

    # 7. 60d rolling z-score of log(total_amount)
    log_amt = np.log(df["total_amount"].astype(float).clip(lower=1.0))
    amt_mean60 = log_amt.rolling(60, min_periods=60).mean()
    amt_std60 = log_amt.rolling(60, min_periods=60).std(ddof=1)
    df["amt_z_60d"] = (log_amt - amt_mean60) / amt_std60.replace(0.0, np.nan)

    # 8. 20d rolling mean of cross-sectional return dispersion
    df["disp_20d"] = df["ret_dispersion"].astype(float).rolling(20, min_periods=20).mean()

    # Extra strictly-causal helper series for controls B1, B2, B3 (NOT model features!)
    # B1: 21-day realized variance of sg0 daily returns
    df["sg0_rv_21d"] = s_r.rolling(21, min_periods=21).var(ddof=1)
    # B2: 200-day simple moving average of sg0_nav
    sg0_nav = df["sg0_nav"].astype(float)
    df["sg0_ma_200d"] = sg0_nav.rolling(200, min_periods=200).mean()
    # B3: 12-1 time-series momentum: nav(t-21)/nav(t-252) - 1
    df["sg0_tsmom_12_1"] = sg0_nav.shift(21) / sg0_nav.shift(252) - 1.0

    # Forward 20-trading-day cumulative sg0 return label (strictly future: t+1 .. t+20)
    fwd_ret = np.full(n, np.nan, dtype=np.float64)
    label_end_idx = np.full(n, -1, dtype=np.int64)
    for t in range(n - LABEL_HORIZON_DAYS):
        window = r_sg0[t + 1 : t + 1 + LABEL_HORIZON_DAYS]
        if np.all(np.isfinite(window)):
            fwd_ret[t] = float(np.prod(1.0 + window) - 1.0)
            label_end_idx[t] = t + LABEL_HORIZON_DAYS

    df["fwd_sg0_ret_20d"] = fwd_ret
    df["label_end_idx"] = label_end_idx
    df["y_pos_20d"] = np.where(np.isfinite(fwd_ret), (fwd_ret > 0.0).astype(np.float64), np.nan)
    return df


def run_walk_forward_logistic(
    feat_df: pd.DataFrame,
    *,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    c_reg: float = LOGIT_C,
    pred_years: tuple[int, ...] = PRED_YEARS,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Train expanding-window L2 logistic regression walk-forward by year with 20-day purge.

    For each prediction year `Y`:
    - Training cutoff is the last trading day of year `Y - 1` (`cutoff_idx`).
    - Training rows satisfy:
      1. `row_idx <= cutoff_idx`
      2. `label_end_idx >= 0` AND `label_end_idx <= cutoff_idx` (strict 20-day purge!)
      3. All features and label finite.
    - Scores all signal days `t` whose T+1 execution day `t + 1` falls in year `Y`:
      i.e., from the last trading day of year `Y - 1` (executes on first day of year `Y`)
      through the second-to-last trading day of year `Y` (executes on last day of year `Y`).
    """
    df = feat_df.copy().reset_index(drop=True)
    years = df["date"].dt.year.to_numpy()
    row_idx = df["row_idx"].to_numpy()
    label_end_idx = df["label_end_idx"].to_numpy()
    X_all = df[list(feature_names)].to_numpy(dtype=np.float64)
    y_all = df["y_pos_20d"].to_numpy(dtype=np.float64)

    # p_hat_signal[t] is the out-of-sample probability predicted at close of day t (for execution on day t+1)
    p_hat_signal = np.full(len(df), np.nan, dtype=np.float64)
    fold_logs: list[dict[str, Any]] = []

    for pred_yr in pred_years:
        # Trading days in prediction year Y
        yr_mask = years == pred_yr
        yr_indices = np.where(yr_mask)[0]
        if len(yr_indices) == 0:
            continue
        first_yr_idx = int(yr_indices[0])
        last_yr_idx = int(yr_indices[-1])
        cutoff_idx = first_yr_idx - 1
        assert cutoff_idx >= 0, f"No pre-{pred_yr} history available"
        cutoff_date = df.loc[cutoff_idx, "date"]
        assert cutoff_date.year <= pred_yr - 1

        # Strictly purged expanding training set: label_end_idx <= cutoff_idx
        finite_x = np.all(np.isfinite(X_all), axis=1)
        finite_y = np.isfinite(y_all)
        train_mask = (
            (row_idx <= cutoff_idx)
            & (label_end_idx >= 0)
            & (label_end_idx <= cutoff_idx)
            & finite_x
            & finite_y
        )
        tr_idx = np.where(train_mask)[0]
        assert len(tr_idx) >= 200, f"Too few training rows for fold {pred_yr}: {len(tr_idx)}"
        assert int(label_end_idx[tr_idx].max()) <= cutoff_idx, "20-day purge violated!"
        assert int(row_idx[tr_idx].max()) <= cutoff_idx - LABEL_HORIZON_DAYS, "Feature cutoff violated!"

        X_tr = X_all[tr_idx]
        y_tr = y_all[tr_idx].astype(np.int32)

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_reg, solver="lbfgs", max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(X_tr, y_tr)

        # Signal days whose T+1 execution falls in pred_yr: [first_yr_idx - 1 .. last_yr_idx - 1]
        sig_indices = yr_indices - 1
        assert np.all(sig_indices >= 0)
        X_sig = X_all[sig_indices]
        assert np.all(np.isfinite(X_sig)), f"Non-finite features in signal window for {pred_yr}"
        probs = pipe.predict_proba(X_sig)[:, 1]
        p_hat_signal[sig_indices] = probs

        clf: LogisticRegression = pipe.named_steps["clf"]
        scaler: StandardScaler = pipe.named_steps["scaler"]
        # In-sample and OOS calibration diagnostics (strictly on labels realized inside pred_yr for logging)
        oos_eval_mask = np.isfinite(y_all[sig_indices]) & (label_end_idx[sig_indices] <= last_yr_idx)
        oos_acc = (
            float(np.mean((probs[oos_eval_mask] >= 0.5) == (y_all[sig_indices][oos_eval_mask] == 1.0)))
            if np.any(oos_eval_mask)
            else np.nan
        )
        fold_logs.append(
            {
                "pred_year": int(pred_yr),
                "c_reg": float(c_reg),
                "n_features": len(feature_names),
                "train_start_date": str(df.loc[tr_idx[0], "date"].date()),
                "train_end_date": str(df.loc[tr_idx[-1], "date"].date()),
                "max_label_end_date": str(df.loc[int(label_end_idx[tr_idx].max()), "date"].date()),
                "cutoff_date": str(cutoff_date.date()),
                "purge_gap_days": int(cutoff_idx - int(row_idx[tr_idx].max())),
                "n_train_rows": int(len(tr_idx)),
                "train_pos_rate": float(np.mean(y_tr)),
                "intercept": float(clf.intercept_[0]),
                "coefs": {name: float(val) for name, val in zip(feature_names, clf.coef_[0])},
                "scaler_mean": {name: float(val) for name, val in zip(feature_names, scaler.mean_)},
                "scaler_scale": {name: float(val) for name, val in zip(feature_names, scaler.scale_)},
                "oos_n_signals": int(len(sig_indices)),
                "oos_prob_mean": float(np.mean(probs)),
                "oos_prob_std": float(np.std(probs, ddof=1)),
                "oos_prob_min": float(np.min(probs)),
                "oos_prob_max": float(np.max(probs)),
                "oos_dir_acc_within_year": oos_acc,
            }
        )

    df["p_hat_signal"] = p_hat_signal
    # Shift by +1 trading day so `p_hat_applied[t] = p_hat_signal[t - 1]` (T+1 execution!)
    df["p_hat_applied"] = df["p_hat_signal"].shift(1)
    return df, fold_logs


def build_exposure_series_2016_2024(
    model_df: pd.DataFrame,
    *,
    pred_years: tuple[int, ...] = PRED_YEARS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct T+1 exposure series for Learned-T and all pre-declared controls on 2016-2024.

    All exposure signals are decided at close of day `t - 1` and applied to day `t`'s return (T+1).
    """
    df = model_df.copy().reset_index(drop=True)
    years = df["date"].dt.year.to_numpy()
    eval_mask = np.isin(years, pred_years)
    eval_idx = np.where(eval_mask)[0]
    assert len(eval_idx) > 0

    # --- 1. Learned-T (literal Ruling 3: round_to_quarter(clip(2*p - 0.5, 0, 1)), |target-cur| >= 0.25) ---
    p_app = df.loc[eval_idx, "p_hat_applied"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(p_app)), "Missing OOS p_hat_applied on evaluation window"
    raw_learned = np.clip(2.0 * p_app - 0.5, 0.0, 1.0)
    targets_learned = np.array([round_to_quarter(v) for v in raw_learned], dtype=np.float64)
    e_learned = apply_exposure_threshold(targets_learned, min_step=0.25, raw_mode=False)
    # Descriptive sensitivity: continuous hysteresis deadband |raw - cur| >= 0.25 before quarter snap
    e_learned_hyst = apply_exposure_threshold(raw_learned, min_step=0.25, raw_mode=True)

    # --- 2. B0: always 100% ---
    e_b0 = np.ones(len(eval_idx), dtype=np.float64)

    # --- 3. Const(e_bar): constant exposure equal to Learned-T's mean exposure ---
    e_bar = float(np.mean(e_learned))
    e_const = np.full(len(eval_idx), e_bar, dtype=np.float64)

    # --- 4. B1: Volatility-managed (Moreira & Muir 2017), causal expanding-window median RV_21 ---
    rv21_all = df["sg0_rv_21d"].to_numpy(dtype=np.float64)
    raw_b1_signal = np.full(len(df), np.nan, dtype=np.float64)
    b1_c_by_year: dict[int, float] = {}
    for pred_yr in pred_years:
        yr_i = np.where(years == pred_yr)[0]
        if len(yr_i) == 0:
            continue
        cutoff_i = int(yr_i[0]) - 1
        rv_train = rv21_all[: cutoff_i + 1]
        rv_train = rv_train[np.isfinite(rv_train) & (rv_train > 0.0)]
        c_y = float(np.median(rv_train))
        b1_c_by_year[int(pred_yr)] = c_y
        sig_i = yr_i - 1
        rv_sig = rv21_all[sig_i]
        raw_b1_signal[sig_i] = np.clip(c_y / np.maximum(rv_sig, 1e-12), 0.0, 1.0)
    raw_b1_app = pd.Series(raw_b1_signal).shift(1).to_numpy(dtype=np.float64)[eval_idx]
    assert np.all(np.isfinite(raw_b1_app)), "Missing B1 applied signal on evaluation window"
    targets_b1 = np.array([round_to_quarter(v) for v in raw_b1_app], dtype=np.float64)
    e_b1 = apply_exposure_threshold(targets_b1, min_step=0.25, raw_mode=False)

    # --- 5. B2: 200-day MA rule on sg0_nav, T+1 ---
    sg0_nav = df["sg0_nav"].to_numpy(dtype=np.float64)
    ma200 = df["sg0_ma_200d"].to_numpy(dtype=np.float64)
    b2_sig = np.where(np.isfinite(sg0_nav) & np.isfinite(ma200), (sg0_nav > ma200).astype(np.float64), np.nan)
    b2_app = pd.Series(b2_sig).shift(1).to_numpy(dtype=np.float64)[eval_idx]
    assert np.all(np.isfinite(b2_app)), "Missing B2 applied signal on evaluation window"
    e_b2 = apply_exposure_threshold(b2_app, min_step=0.25, raw_mode=False)

    # --- 6. B3: 12-1 time-series momentum on sg0_nav, T+1 ---
    tsmom = df["sg0_tsmom_12_1"].to_numpy(dtype=np.float64)
    b3_sig = np.where(np.isfinite(tsmom), (tsmom > 0.0).astype(np.float64), np.nan)
    b3_app = pd.Series(b3_sig).shift(1).to_numpy(dtype=np.float64)[eval_idx]
    assert np.all(np.isfinite(b3_app)), "Missing B3 applied signal on evaluation window"
    e_b3 = apply_exposure_threshold(b3_app, min_step=0.25, raw_mode=False)

    out = pd.DataFrame(
        {
            "date": df.loc[eval_idx, "date"].to_numpy(),
            "day_id": df.loc[eval_idx, "day_id"].to_numpy(),
            "year": df.loc[eval_idx, "date"].dt.year.to_numpy(),
            "sg0_ret": df.loc[eval_idx, "sg0_ret"].to_numpy(dtype=np.float64),
            "ew_ret": df.loc[eval_idx, "ew_ret"].to_numpy(dtype=np.float64),
            "p_hat": p_app,
            "raw_learned": raw_learned,
            "e_learned": e_learned,
            "e_learned_hyst": e_learned_hyst,
            "e_b0": e_b0,
            "e_const": e_const,
            "e_b1": e_b1,
            "e_b2": e_b2,
            "e_b3": e_b3,
        }
    )

    meta = {
        "learned_mean_exposure": e_bar,
        "b1_median_rv21_by_year": b1_c_by_year,
        "eval_start": str(out["date"].iloc[0].date()),
        "eval_end": str(out["date"].iloc[-1].date()),
        "eval_days": int(len(out)),
    }
    return out, meta


def simulate_exposure_returns(
    asset_ret: np.ndarray,
    exposure: np.ndarray,
    *,
    cost_rate: float = EXPOSURE_COST_RATE,
) -> dict[str, np.ndarray]:
    """Apply T+1 exposure series to daily asset returns with 20 bp cost per unit |Delta e|.

    Day 0 starts positioned at `exposure[0]` (`delta_e[0] = 0`) so all strategies (including B0 and Const)
    are compared symmetrically without an arbitrary day-0 entry fee.
    Cash earns 0% (`r_f = 0`, matching `decision.py` and `decision_v3.py`).
    """
    r = np.asarray(asset_ret, dtype=np.float64)
    e = np.asarray(exposure, dtype=np.float64)
    assert len(r) == len(e) and len(r) > 0
    assert np.all(np.isfinite(r)) and np.all(np.isfinite(e))

    delta_e = np.zeros_like(e)
    delta_e[1:] = np.abs(e[1:] - e[:-1])
    cost = cost_rate * delta_e
    gross = e * r
    net = gross - cost
    nav = np.cumprod(1.0 + net)
    return {
        "gross_ret": gross,
        "net_ret": net,
        "cost": cost,
        "delta_e": delta_e,
        "nav": nav,
    }
