"""Unit tests verifying causality and numerical exactness of A0 literature features."""
from __future__ import annotations

import datetime as dt

import numpy as np

from ...l5.img.data import DensePanel
from ...l5.img.stage_a_pos import compute_pos_features_dense
from .run_a0 import (
    DAILY_L3_47,
    LIT_LONG_NAMES,
    MINUTE_L3_27,
    compute_lit_long_features_dense,
)


def _make_synthetic_panel(n_syms: int = 4, n_days: int = 320, seed: int = 42) -> DensePanel:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.02, size=(n_syms, n_days))
    close = 10.0 * np.exp(np.cumsum(rets, axis=1))
    high = close * (1.0 + rng.uniform(0.001, 0.03, size=(n_syms, n_days)))
    low = close * (1.0 - rng.uniform(0.001, 0.03, size=(n_syms, n_days)))
    open_ = low + rng.uniform(0.0, 1.0, size=(n_syms, n_days)) * (high - low)
    amount = rng.uniform(1e7, 5e8, size=(n_syms, n_days))
    valid = np.ones((n_syms, n_days), dtype=bool)
    # Inject a few halts on sym 1 and a suspect day on sym 2
    valid[1, 100:104] = False
    valid[1, 260] = False
    suspect = np.zeros((n_syms, n_days), dtype=bool)
    suspect[2, 200] = True
    valid[2, 200] = False
    dates = [dt.date(2020, 1, 2) + dt.timedelta(days=i) for i in range(n_days)]
    return DensePanel(
        symbols=[f"00000{i}.XSHE" for i in range(n_syms)],
        symbol_to_idx={f"00000{i}.XSHE": i for i in range(n_syms)},
        dates=dates,
        adj_open=open_.astype(np.float32),
        adj_high=high.astype(np.float32),
        adj_low=low.astype(np.float32),
        adj_close=close.astype(np.float32),
        amount=amount.astype(np.float32),
        valid=valid,
        suspect=suspect,
        is_yizi=np.zeros((n_syms, n_days), dtype=bool),
        yizi_dir=np.zeros((n_syms, n_days), dtype=np.int8),
        max_date=dates[-1],
        audit_stats={},
    )


def test_lit_long_strict_causality() -> None:
    p1 = _make_synthetic_panel()
    p2 = _make_synthetic_panel()
    cutoff = 280
    # Perturb everything strictly after cutoff
    p2.adj_open[:, cutoff + 1 :] *= 3.7
    p2.adj_high[:, cutoff + 1 :] *= 3.7
    p2.adj_low[:, cutoff + 1 :] *= 3.7
    p2.adj_close[:, cutoff + 1 :] *= 3.7
    p2.amount[:, cutoff + 1 :] *= 9.1
    p2.valid[:, cutoff + 1 :] = False

    f1 = compute_lit_long_features_dense(p1, compute_pos_features_dense(p1))
    f2 = compute_lit_long_features_dense(p2, compute_pos_features_dense(p2))
    for k in LIT_LONG_NAMES:
        np.testing.assert_allclose(f1[k][:, : cutoff + 1], f2[k][:, : cutoff + 1], rtol=0, atol=0, equal_nan=True)


def test_lit_long_exact_formulas_and_suspect_mask() -> None:
    p = _make_synthetic_panel()
    pos = compute_pos_features_dense(p)
    feats = compute_lit_long_features_dense(p, pos)

    # Check exact formulas on clean symbol 0 at t = 300
    t = 300
    c = p.adj_close[0].astype(np.float64)
    h = p.adj_high[0].astype(np.float64)
    lo = p.adj_low[0].astype(np.float64)
    amt = p.amount[0].astype(np.float64)
    r = c[1:] / c[:-1] - 1.0  # r[k] corresponds to day k+1

    np.testing.assert_allclose(feats["mom_12_1"][0, t], c[t - 21] / c[t - 251] - 1.0, rtol=1e-5)
    np.testing.assert_allclose(feats["mom_6_1"][0, t], c[t - 21] / c[t - 125] - 1.0, rtol=1e-5)
    np.testing.assert_allclose(feats["dist_52w_high"][0, t], c[t] / h[t - 249 : t + 1].max() - 1.0, rtol=1e-5)
    np.testing.assert_allclose(feats["dist_52w_low"][0, t], c[t] / lo[t - 249 : t + 1].min() - 1.0, rtol=1e-5)

    r21 = r[t - 21 : t]  # days t-20..t (21 returns)
    np.testing.assert_allclose(feats["max1_21"][0, t], r21.max(), rtol=1e-5)
    np.testing.assert_allclose(feats["max5_21"][0, t], np.sort(r21)[-5:].mean(), rtol=1e-5)
    np.testing.assert_allclose(feats["min1_21"][0, t], r21.min(), rtol=1e-5)

    r60 = r[t - 60 : t]
    np.testing.assert_allclose(feats["vol_60"][0, t], np.std(r60, ddof=1), rtol=1e-5)
    am60 = np.log1p(np.mean(np.abs(r60) / (amt[t - 59 : t + 1] / 1e6)))
    np.testing.assert_allclose(feats["amihud_60"][0, t], am60, rtol=1e-5)

    # Check suspect day at (sym=2, day=200) invalidates 250d features at t=300
    assert np.isnan(feats["mom_12_1"][2, 300])
    assert np.isnan(feats["dist_52w_high"][2, 300])
    assert np.isnan(feats["vol_250"][2, 300])
    assert np.isnan(feats["amihud_250"][2, 300])
    # But 60d feature at t=300 (window [241..300]) does NOT contain day 200 -> finite!
    assert np.isfinite(feats["vol_60"][2, 300])

    # Check tie-break for days_since_52w_high: if today ties prior high, days_since == 0
    p.adj_high[0, 300] = p.adj_high[0, 51:301].max()
    f_tie = compute_lit_long_features_dense(p)
    assert f_tie["days_since_52w_high"][0, 300] == 0.0


def test_l3_daily_split_partition() -> None:
    assert len(DAILY_L3_47) == 47
    assert len(MINUTE_L3_27) == 27
    assert "rv_ema2" in MINUTE_L3_27
    assert "close30" in MINUTE_L3_27
    assert "log_amount_ema2" in DAILY_L3_47
    assert "ret1_ema64" in DAILY_L3_47
