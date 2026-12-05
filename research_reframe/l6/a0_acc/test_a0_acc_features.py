"""Unit tests verifying causality, exact formulas, <80%/suspect masks, and scale invariance of ACC features."""
from __future__ import annotations

import datetime as dt

import numpy as np

from ...l5.img.data import DensePanel
from .run_a0_acc import (
    ACC_ALL_NAMES,
    ACC_AMT_NAMES,
    ACC_PRICE_NAMES,
    ACC_SLOW_NAMES,
    ACC_STD_NAMES,
    compute_acc_features_dense,
)


def _make_synthetic_panel(n_syms: int = 5, n_days: int = 320, seed: int = 2026) -> DensePanel:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.02, size=(n_syms, n_days))
    close = 12.0 * np.exp(np.cumsum(rets, axis=1))
    # Symbol 4: exact constant-return exponential price path (+0.5% per day) & constant log-amt linear drift
    close[4] = 10.0 * np.exp(0.005 * np.arange(n_days))
    high = close * (1.0 + rng.uniform(0.001, 0.025, size=(n_syms, n_days)))
    low = close * (1.0 - rng.uniform(0.001, 0.025, size=(n_syms, n_days)))
    open_ = low + rng.uniform(0.0, 1.0, size=(n_syms, n_days)) * (high - low)
    amount = np.exp(rng.normal(np.log(2e8), 0.6, size=(n_syms, n_days)))
    valid = np.ones((n_syms, n_days), dtype=bool)
    # Inject halts on sym 1
    valid[1, 100:104] = False
    valid[1, 299] = False  # halt immediately before t=300 -> lag-1 features at t=300 must be NaN
    # Inject a suspect_action day on sym 2 at day 200
    suspect = np.zeros((n_syms, n_days), dtype=bool)
    suspect[2, 200] = True
    valid[2, 200] = False
    # Inject a long halt block (> 20% missing in 35d window [266..300]) on sym 3
    valid[3, 270:280] = False  # 10 missing in 35 -> 25/35 < 28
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


def test_acc_strict_causality() -> None:
    p1 = _make_synthetic_panel()
    p2 = _make_synthetic_panel()
    cutoff = 280
    # Perturb everything strictly after cutoff
    p2.adj_open[:, cutoff + 1 :] *= 4.1
    p2.adj_high[:, cutoff + 1 :] *= 4.1
    p2.adj_low[:, cutoff + 1 :] *= 4.1
    p2.adj_close[:, cutoff + 1 :] *= 4.1
    p2.amount[:, cutoff + 1 :] *= 8.3
    p2.valid[:, cutoff + 1 :] = False

    f1 = compute_acc_features_dense(p1)
    f2 = compute_acc_features_dense(p2)
    assert len(ACC_ALL_NAMES) == 31
    assert len(ACC_PRICE_NAMES) == 20 and len(ACC_AMT_NAMES) == 11
    assert len(ACC_STD_NAMES) == 17 and len(ACC_SLOW_NAMES) == 14
    for k in ACC_ALL_NAMES:
        np.testing.assert_allclose(f1[k][:, : cutoff + 1], f2[k][:, : cutoff + 1], rtol=0, atol=0, equal_nan=True)


def test_acc_exact_formulas_and_masks() -> None:
    p = _make_synthetic_panel()
    feats = compute_acc_features_dense(p)

    # Independent scalar reference calculation for clean symbol 0 at t = 300
    t = 300
    c = p.adj_close[0].astype(np.float64)
    amt = p.amount[0].astype(np.float64)
    la = np.log(amt)
    r = np.empty_like(c)
    r[0] = np.nan
    r[1:] = c[1:] / c[:-1] - 1.0
    da = np.empty_like(la)
    da[0] = np.nan
    da[1:] = la[1:] - la[:-1]

    sig20_p = np.std(r[t - 19 : t + 1], ddof=1)
    sig60_p = np.std(r[t - 59 : t + 1], ddof=1)
    sig20_a = np.std(da[t - 19 : t + 1], ddof=1)
    sig60_a = np.std(da[t - 59 : t + 1], ddof=1)

    def _ref_macd(x: np.ndarray, fast: int, slow: int, sig: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        af, as_, am = 2.0 / (fast + 1), 2.0 / (slow + 1), 2.0 / (sig + 1)
        ef = np.empty_like(x)
        es = np.empty_like(x)
        em = np.empty_like(x)
        ef[0] = es[0] = x[0]
        em[0] = 0.0
        for u in range(1, len(x)):
            ef[u] = af * x[u] + (1.0 - af) * ef[u - 1]
            es[u] = as_ * x[u] + (1.0 - as_) * es[u - 1]
            d = ef[u] - es[u]
            em[u] = am * d + (1.0 - am) * em[u - 1]
        dif = ef - es
        return dif, em, dif - em

    for label, fast, slow, sig, sig_p, sig_a, cap in (
        ("std", 12, 26, 9, sig20_p, sig20_a, 60),
        ("slow", 60, 130, 45, sig60_p, sig60_a, 250),
    ):
        dif_p, dea_p, hist_p = _ref_macd(c, fast, slow, sig)
        hrel = hist_p / c
        np.testing.assert_allclose(feats[f"acc_p_macd_dif_{label}"][0, t], dif_p[t] / c[t], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(feats[f"acc_p_macd_dea_{label}"][0, t], dea_p[t] / c[t], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(feats[f"acc_p_macd_hist_{label}"][0, t], hrel[t], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            feats[f"acc_p_macd_dhist1_{label}"][0, t], (hrel[t] - hrel[t - 1]) / sig_p, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            feats[f"acc_p_macd_dhist3_{label}"][0, t], (hrel[t] - hrel[t - 3]) / sig_p, rtol=1e-5, atol=1e-6
        )
        # Age bounds
        age_val = float(feats[f"acc_p_macd_hist_age_{label}"][0, t])
        assert 0.0 <= age_val <= 1.0
        # DIF turn flag in {-1, 0, +1}
        assert float(feats[f"acc_p_macd_dif_turn_{label}"][0, t]) in (-1.0, 0.0, 1.0)

        _, _, hist_a = _ref_macd(la, fast, slow, sig)
        np.testing.assert_allclose(feats[f"acc_a_macd_hist_{label}"][0, t], hist_a[t], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            feats[f"acc_a_macd_dhist1_{label}"][0, t], (hist_a[t] - hist_a[t - 1]) / sig_a, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            feats[f"acc_a_macd_dhist3_{label}"][0, t], (hist_a[t] - hist_a[t - 3]) / sig_a, rtol=1e-5, atol=1e-6
        )
        assert 0.0 <= float(feats[f"acc_a_macd_hist_age_{label}"][0, t]) <= 1.0

    # MA slope & slope-change exact checks
    for w, h, sig_p, sig_a in ((5, 1, sig20_p, sig20_a), (20, 5, sig20_p, sig20_a), (60, 15, sig60_p, sig60_a)):
        ma_p_t = c[t - w + 1 : t + 1].mean()
        ma_p_1 = c[t - h - w + 1 : t - h + 1].mean()
        ma_p_2 = c[t - 2 * h - w + 1 : t - 2 * h + 1].mean()
        exp_sl = ((ma_p_t / ma_p_1 - 1.0) / h) / sig_p
        exp_ac = (((ma_p_t / ma_p_1 - 1.0) - (ma_p_1 / ma_p_2 - 1.0)) / h) / sig_p
        np.testing.assert_allclose(feats[f"acc_p_ma_slope_{w}"][0, t], exp_sl, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(feats[f"acc_p_ma_acc_{w}"][0, t], exp_ac, rtol=1e-5, atol=1e-6)

        ma_a_t = la[t - w + 1 : t + 1].mean()
        ma_a_1 = la[t - h - w + 1 : t - h + 1].mean()
        ma_a_2 = la[t - 2 * h - w + 1 : t - 2 * h + 1].mean()
        exp_aa = ((ma_a_t - 2.0 * ma_a_1 + ma_a_2) / h) / sig_a
        np.testing.assert_allclose(feats[f"acc_a_ma_acc_{w}"][0, t], exp_aa, rtol=1e-5, atol=1e-6)

    # Zero interpolation check on sym=1 (halted on day 299): lag-1 features at t=300 MUST be NaN
    assert np.isnan(feats["acc_p_macd_dhist1_std"][1, 300])
    assert np.isnan(feats["acc_a_macd_dhist1_std"][1, 300])
    assert np.isnan(feats["acc_p_macd_dif_turn_std"][1, 300])
    assert np.isnan(feats["acc_p_ma_slope_5"][1, 300])

    # Suspect day at (sym=2, day=200) must mask slow MACD (175d window [126..300]) at t=300,
    # but NOT standard MACD (35d window [266..300]) nor MA60 (max span 90d [211..300])
    for k in ACC_SLOW_NAMES:
        if "macd" in k:
            assert np.isnan(feats[k][2, 300]), f"{k} should be NaN on suspect window"
    for k in ACC_STD_NAMES:
        assert np.isfinite(feats[k][2, 300]), f"{k} should be finite outside suspect window"
    assert np.isfinite(feats["acc_p_ma_acc_60"][2, 300])

    # < 80% valid days on sym=3 in 35d window [266..300] (10 missing -> 25/35 < 28) -> std MACD must be NaN
    for k in ACC_STD_NAMES:
        if "macd" in k:
            assert np.isnan(feats[k][3, 300]), f"{k} should be NaN when < 80% valid"
    # Slow MACD (175d window [126..300], 165/175 >= 140) remains finite (dhist1/3 also valid since 297..300 valid)
    assert np.isfinite(feats["acc_p_macd_hist_slow"][3, 300])
    assert np.isfinite(feats["acc_a_macd_hist_slow"][3, 300])

    # Exact zero return-volatility guard on sym=4 (constant +0.5%/day return -> std(r) = 0 -> normalized price acc NaN,
    # while un-vol-normalized MACD dif/dea/hist remain finite)
    assert np.isfinite(feats["acc_p_macd_hist_std"][4, 300])
    assert np.isnan(feats["acc_p_ma_acc_20"][4, 300])


def test_acc_scale_invariance() -> None:
    """Multiplying all adjusted prices by a constant or scaling all amounts by a constant
    must leave every ACC feature strictly unchanged."""
    p1 = _make_synthetic_panel()
    p2 = _make_synthetic_panel()
    p2.adj_open *= 13.7
    p2.adj_high *= 13.7
    p2.adj_low *= 13.7
    p2.adj_close *= 13.7
    p2.amount *= 4.5

    f1 = compute_acc_features_dense(p1)
    f2 = compute_acc_features_dense(p2)
    for k in ACC_ALL_NAMES:
        np.testing.assert_allclose(f1[k], f2[k], rtol=1e-5, atol=1e-5, equal_nan=True)
