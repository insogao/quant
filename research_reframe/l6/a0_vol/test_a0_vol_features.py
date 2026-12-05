"""Unit tests verifying causality, exactness, split-invariance, and NaN rules of VOLPOS features."""
from __future__ import annotations

import datetime as dt

import numpy as np

from ...l5.img.data import DensePanel
from ...l5.img.stage_a_pos import compute_pos_features_dense
from .run_a0_vol import (
    VOLPOS_ALL_NAMES,
    VOLPOS_WINDOWS,
    compute_volpos_features_dense,
)


def _make_synthetic_panel(n_syms: int = 4, n_days: int = 320, seed: int = 123) -> DensePanel:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.02, size=(n_syms, n_days))
    close = 10.0 * np.exp(np.cumsum(rets, axis=1))
    high = close * (1.0 + rng.uniform(0.001, 0.03, size=(n_syms, n_days)))
    low = close * (1.0 - rng.uniform(0.001, 0.03, size=(n_syms, n_days)))
    open_ = low + rng.uniform(0.0, 1.0, size=(n_syms, n_days)) * (high - low)
    amount = np.exp(rng.normal(np.log(1e8), 0.7, size=(n_syms, n_days)))
    valid = np.ones((n_syms, n_days), dtype=bool)
    # Inject halts on sym 1 and a suspect_action day on sym 2
    valid[1, 100:104] = False
    valid[1, 260] = False
    suspect = np.zeros((n_syms, n_days), dtype=bool)
    suspect[2, 200] = True
    valid[2, 200] = False
    # Inject a long halt block (> 20% missing in 60d window) on sym 3
    valid[3, 250:265] = False  # 15 missing days in [241..300] -> 45/60 < 48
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


def test_volpos_strict_causality() -> None:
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

    f1 = compute_volpos_features_dense(p1, compute_pos_features_dense(p1))
    f2 = compute_volpos_features_dense(p2, compute_pos_features_dense(p2))
    assert len(VOLPOS_ALL_NAMES) == 18
    for k in VOLPOS_ALL_NAMES:
        np.testing.assert_allclose(f1[k][:, : cutoff + 1], f2[k][:, : cutoff + 1], rtol=0, atol=0, equal_nan=True)


def test_volpos_exact_formulas_and_masks() -> None:
    p = _make_synthetic_panel()
    pos = compute_pos_features_dense(p)
    feats = compute_volpos_features_dense(p, pos)

    # Exact verification on clean symbol 0 at t = 300 for all three windows
    t = 300
    c = p.adj_close[0].astype(np.float64)
    amt = p.amount[0].astype(np.float64)
    r = c[1:] / c[:-1] - 1.0  # r[k] corresponds to day k+1
    dlam = np.log(amt[1:]) - np.log(amt[:-1])

    # Causal 5-day average amount on every day u >= 4
    amt_ma5 = np.array([amt[u - 4 : u + 1].mean() if u >= 4 else np.nan for u in range(len(amt))])
    log_amt_ma5 = np.log(amt_ma5)

    for w in VOLPOS_WINDOWS:
        # 1. vol_pos_{w}
        lam_win = log_amt_ma5[t - w + 1 : t + 1]
        exp_pos = (log_amt_ma5[t] - lam_win.min()) / (lam_win.max() - lam_win.min())
        np.testing.assert_allclose(feats[f"vol_pos_{w}"][0, t], exp_pos, rtol=1e-5, atol=1e-6)

        # 2. vol_ratio_{w}
        amt_win = amt[t - w + 1 : t + 1]
        exp_ratio = amt_ma5[t] / amt_win.mean()
        np.testing.assert_allclose(feats[f"vol_ratio_{w}"][0, t], exp_ratio, rtol=1e-5)

        # 3. vol_up_share_{w}
        r_win = r[t - w : t]  # days t-w+1 .. t
        exp_up = amt_win[r_win > 0.0].sum() / amt_win.sum()
        np.testing.assert_allclose(feats[f"vol_up_share_{w}"][0, t], exp_up, rtol=1e-5)

        # 4. vol_pv_corr_{w}
        dlam_win = dlam[t - w : t]
        exp_corr = np.corrcoef(r_win, dlam_win)[0, 1]
        np.testing.assert_allclose(feats[f"vol_pv_corr_{w}"][0, t], exp_corr, rtol=1e-5, atol=1e-6)

        # 5. vol_vwap_dist_{w}
        c_win = c[t - w + 1 : t + 1]
        exp_vwap = amt_win.sum() / (amt_win / c_win).sum()
        exp_vwap_dist = c[t] / exp_vwap - 1.0
        np.testing.assert_allclose(feats[f"vol_vwap_dist_{w}"][0, t], exp_vwap_dist, rtol=1e-5, atol=1e-6)

        # 6. vol_pos_x_ratio_{w}
        exp_pxr = float(pos[f"pos_range_{w}"][0, t]) * exp_ratio
        np.testing.assert_allclose(feats[f"vol_pos_x_ratio_{w}"][0, t], exp_pxr, rtol=1e-5)

    # Suspect day at (sym=2, day=200) must mask 120d & 250d features at t=300, but NOT 60d ([241..300])
    for w in (120, 250):
        for prefix in ("vol_pos", "vol_ratio", "vol_up_share", "vol_pv_corr", "vol_vwap_dist", "vol_pos_x_ratio"):
            assert np.isnan(feats[f"{prefix}_{w}"][2, 300]), f"{prefix}_{w} should be NaN on suspect window"
    for prefix in ("vol_pos", "vol_ratio", "vol_up_share", "vol_pv_corr", "vol_vwap_dist", "vol_pos_x_ratio"):
        assert np.isfinite(feats[f"{prefix}_60"][2, 300]), f"{prefix}_60 should be finite outside suspect window"

    # < 80% valid days on sym=3 in 60d window [241..300] (15 missing -> 45/60 < 48) must yield NaN for 60d
    for prefix in ("vol_pos", "vol_ratio", "vol_up_share", "vol_pv_corr", "vol_vwap_dist", "vol_pos_x_ratio"):
        assert np.isnan(feats[f"{prefix}_60"][3, 300]), f"{prefix}_60 should be NaN when < 80% valid"
    # While 250d window [51..300] has 235/250 >= 200 valid -> finite (except vol_pos_250 also >= 200 ok_5 days)
    assert np.isfinite(feats["vol_vwap_dist_250"][3, 300])
    assert np.isfinite(feats["vol_ratio_250"][3, 300])


def test_volpos_scale_invariance() -> None:
    """Multiplying all adjusted prices by a constant (e.g. adjustment factor rebase) or scaling
    all amounts by a constant must leave every VOLPOS feature unchanged."""
    p1 = _make_synthetic_panel()
    p2 = _make_synthetic_panel()
    p2.adj_open *= 7.5
    p2.adj_high *= 7.5
    p2.adj_low *= 7.5
    p2.adj_close *= 7.5
    p2.amount *= 3.25

    f1 = compute_volpos_features_dense(p1, compute_pos_features_dense(p1))
    f2 = compute_volpos_features_dense(p2, compute_pos_features_dense(p2))
    for k in VOLPOS_ALL_NAMES:
        np.testing.assert_allclose(f1[k], f2[k], rtol=1e-5, atol=1e-5, equal_nan=True)
