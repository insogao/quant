"""Unit tests for L7 CONF (C1 Step 0 residualisation, causal risk features, T1 5x3 double sort)."""
from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd
import polars as pl

from research_reframe.l7.conf.c1_step0 import (
    RESID_CONT_COLS,
    _pct_rank_centered,
    compute_causal_risk_controls,
    residualise_uncertainty_cross_section,
)


def test_residualise_uncertainty_exact_orthogonality() -> None:
    """Residual width `w_hat` must be orthogonal to rank & rank^2 of all 8 controls + board/ST dummies."""
    rng = np.random.default_rng(42)
    n = 400
    df = pd.DataFrame({c: rng.normal(0.0, 1.0, size=n) for c in RESID_CONT_COLS})
    df["is_chinext_20"] = (rng.random(n) < 0.25).astype(np.int8)
    df["is_star_20"] = ((df["is_chinext_20"] == 0) & (rng.random(n) < 0.15)).astype(np.int8)
    df["is_bse_30"] = ((df["is_chinext_20"] == 0) & (df["is_star_20"] == 0) & (rng.random(n) < 0.05)).astype(np.int8)
    df["st_proxy_i"] = (rng.random(n) < 0.06).astype(np.int8)
    # Construct raw uncertainty strongly correlated with vol20, score^2, and board dummies + noise
    df["u_raw"] = (
        2.0 * df["vol20"]
        + 0.8 * (df["score"] ** 2)
        + 1.5 * df["is_bse_30"]
        - 1.0 * df["st_proxy_i"]
        + rng.normal(0.0, 0.5, size=n)
    )

    w_hat, r2 = residualise_uncertainty_cross_section(df, "u_raw", include_bse_dummy=True)
    assert r2 > 0.5
    assert abs(float(np.mean(w_hat))) < 1e-12
    for c in RESID_CONT_COLS:
        rk = _pct_rank_centered(df[c].to_numpy())
        assert abs(float(np.corrcoef(w_hat, rk)[0, 1])) < 1e-11
        assert abs(float(np.corrcoef(w_hat, rk * rk)[0, 1])) < 1e-11
    for dc in ("is_chinext_20", "is_star_20", "is_bse_30", "st_proxy_i"):
        assert abs(float(np.corrcoef(w_hat, df[dc].to_numpy())[0, 1])) < 1e-11


def test_compute_causal_risk_controls_exact_ivol_and_max5() -> None:
    """Closed-form O(N) IVOL20 and MAX5_21 must match brute-force OLS & top-5 mean exactly."""
    rng = np.random.default_rng(7)
    n_days = 35
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=i) for i in range(n_days)]
    rows = []
    ew_base = rng.normal(0.0, 0.01, size=n_days)
    for s_idx, sym in enumerate(["000001.XSHE", "600000.XSHG", "300001.XSHE", "688001.XSHG"]):
        r_s = 1.2 * ew_base + rng.normal(0.0, 0.02 + 0.005 * s_idx, size=n_days)
        for i in range(n_days):
            rows.append(
                {
                    "date": dates[i],
                    "symbol": sym,
                    "day_id": i,
                    "ret1": float(r_s[i]),
                    "vol20": np.nan,
                    "close": 10.0,
                    "size_proxy": 1e7,
                    "amount": 1e7,
                    "suspect_action": False,
                    "is_bse": False,
                    "st_proxy": False,
                    "ipo_age_days": 500,
                }
            )
    pdf = pl.DataFrame(rows)
    out = compute_causal_risk_controls(pdf).to_pandas()

    # Check exact IVOL20 and MAX5_21 on day 25 for 000001.XSHE
    ew_d = pdf.group_by("date").agg(pl.col("ret1").mean().alias("ew")).sort("date")["ew"].to_numpy()
    s0 = out[out["symbol"] == "000001.XSHE"].sort_values("day_id").reset_index(drop=True)
    r0 = pdf.filter(pl.col("symbol") == "000001.XSHE").sort("day_id")["ret1"].to_numpy()

    t = 25
    y_win = r0[t - 19 : t + 1]
    x_win = ew_d[t - 19 : t + 1]
    X = np.column_stack([np.ones(20), x_win])
    beta, *_ = np.linalg.lstsq(X, y_win, rcond=None)
    resid = y_win - X @ beta
    expected_ivol = float(np.sqrt(np.sum(resid**2) / 18.0))
    assert abs(float(s0.loc[t, "ivol20"]) - expected_ivol) < 1e-6

    expected_max5 = float(np.mean(np.sort(r0[t - 20 : t + 1])[-5:]))
    assert abs(float(s0.loc[t, "max5_21"]) - expected_max5) < 1e-6


def test_c2_purged_walkforward_causality_and_clark_west() -> None:
    """Walk-forward purged Ridge must strictly respect gap>=6 and label_end<=prev_day,
    and Clark-West must separate true predictive features from noise."""
    from research_reframe.l7.conf.c2_ic_pred import clark_west_test, walkforward_expanding_ridge

    rng = np.random.default_rng(99)
    n = 750
    dates = pd.bdate_range("2012-01-04", periods=n)
    # label_end is 6 business days after t
    le = pd.DatetimeIndex([dates[min(i + 6, n - 1)] for i in range(n)])
    X = rng.normal(0.0, 1.0, size=(n, 4))
    y = 0.05 + 0.04 * X[:, 0] - 0.03 * X[:, 1] + 0.01 * X[:, 3] + rng.normal(0.0, 0.04, size=n)

    p_full, _ = walkforward_expanding_ridge(dates, X, y, label_end_dates=le, min_train_days=300, purge_gap=6)
    p_base, _ = walkforward_expanding_ridge(dates, X, y, label_end_dates=le, min_train_days=300, purge_gap=6, feature_indices=[3])

    # Causality check: perturb y from index 500 onward; predictions BEFORE index 500 must be bit-for-bit identical!
    y2 = y.copy()
    y2[500:] = 999.0
    p_full_2, _ = walkforward_expanding_ridge(dates, X, y2, label_end_dates=le, min_train_days=300, purge_gap=6)
    ok_pre = np.isfinite(p_full[:500])
    assert np.any(ok_pre)
    assert np.allclose(p_full[:500][ok_pre], p_full_2[:500][ok_pre], atol=0.0)

    # Clark-West must strongly detect true signal over baseline (feature 3 only)
    cw = clark_west_test(y, p_base, p_full, hac_lags=10, n_boot=500, seed=7)
    assert cw["r2_oos"] > 0.25
    assert cw["cw_hac20_t"] > 5.0
    assert cw["cw_hac20_p_one"] < 0.001

