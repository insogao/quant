"""S0c unit tests, poisoned-future tests (tree + NN), and E061 M=30 parity proof (<= 2024)."""
from __future__ import annotations

import datetime as dt
from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch

from research_reframe.common.exec_v2 import (
    EXEC_V2_USER_CANONICAL,
    EXEC_V2_USER_NEARLIMIT50,
    EXEC_V2_USER_VWAP5,
    ST_10PCT_DATE,
    at_limit_exec_v2,
    is_buy_blocked_exec_v2,
    is_sell_blocked_exec_v2,
    make_v1_lens_configs,
    run_exec_v2_ledger,
    statutory_limit_rate,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.stats import (
    cdar_95,
    top_decile_ic,
    topM_book_excess,
    ulcer_index,
)
from research_reframe.common.walkforward import (
    RefitFold,
    compute_label_end_dates,
    make_window_spec,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.v1_converge.n_v1 import (
    fit_and_predict_n_v1_fold,
    make_n_v1_config,
)


# ---------------------------------------------------------------------------
# 1. common/stats.py: top_decile_ic, topM_book_excess, ulcer_index, cdar_95
# ---------------------------------------------------------------------------

def test_stats_ulcer_and_cdar95_closed_form() -> None:
    # Flat zero returns -> 0 drawdown -> Ulcer = 0, CDaR95 = 0
    r_flat = np.zeros(100, dtype=np.float64)
    assert ulcer_index(r_flat) == pytest.approx(0.0, abs=1e-12)
    assert cdar_95(r_flat) == pytest.approx(0.0, abs=1e-12)

    # Single -10% drop on day 1, then flat 0% for 99 days -> dd = 0.10 on all 100 days
    r_drop = np.zeros(100, dtype=np.float64)
    r_drop[0] = -0.10
    assert ulcer_index(r_drop) == pytest.approx(0.10, abs=1e-12)
    assert cdar_95(r_drop) == pytest.approx(0.10, abs=1e-12)

    # Deeper tail should yield CDaR95 >= Ulcer
    rng = np.random.default_rng(42)
    r_rand = rng.normal(0.0002, 0.015, size=300)
    assert cdar_95(r_rand) >= ulcer_index(r_rand) > 0.0


def test_stats_top_decile_ic_and_spread() -> None:
    rng = np.random.default_rng(123)
    n_days, n_stocks = 30, 100
    dates = np.repeat(np.arange(n_days), n_stocks)
    scores = rng.standard_normal(n_days * n_stocks)
    # Perfect monotone signal inside every day + tiny noise
    labels = 0.5 * scores + 0.05 * rng.standard_normal(n_days * n_stocks)
    res = top_decile_ic(scores, labels, dates, quantile=0.90)
    assert res["n_days"] == n_days
    assert res["within_top_ic_mean"] > 0.70
    assert res["top_minus_univ_mean"] > 0.50
    assert res["top_minus_univ_hac"]["t"] > 10.0

    # Pure noise -> near zero
    y_noise = rng.standard_normal(n_days * n_stocks)
    res_n = top_decile_ic(scores, y_noise, dates, quantile=0.90)
    assert abs(res_n["within_top_ic_mean"]) < 0.15
    assert abs(res_n["top_minus_univ_mean"]) < 0.20

    # Single-day (dates=None) works cleanly
    res_1d = top_decile_ic(scores[:100], labels[:100], None)
    assert res_1d["n_days"] == 1 and res_1d["within_top_ic_mean"] > 0.6


def test_stats_topM_book_excess() -> None:
    rng = np.random.default_rng(99)
    n = 242
    r_bench = rng.normal(0.0003, 0.010, size=n)
    # Book beats benchmark by +5 bps/day deterministically
    r_book = r_bench + 0.0005
    res = topM_book_excess(r_book, r_bench, lag=10, trading_days=242.0)
    assert res["n_days"] == n
    assert res["ann_delta_logg"] > 0.10
    assert res["hac_t"] > 20.0
    assert res["hac_p"] < 1e-6
    assert res["mde80_ann"] > 0.0
    assert np.isfinite(res["ulcer_book"]) and np.isfinite(res["cdar95_book"])


# ---------------------------------------------------------------------------
# 2. common/exec_v2.py: Date-dependent ST limit (N002) & uniform lens params
# ---------------------------------------------------------------------------

def test_exec_v2_date_dependent_st_limit_n002() -> None:
    assert ST_10PCT_DATE == dt.date(2026, 7, 6)

    # Up to 2026-07-05: main-board ST is 5%
    assert statutory_limit_rate("600000.XSHG", "2024-12-31", is_st=True) == 0.05
    assert statutory_limit_rate("000001.XSHE", "2026-07-05", is_st=True) == 0.05
    assert at_limit_exec_v2("600000.XSHG", "2026-07-05", 10.50, 10.00, up=True, is_st=True) is True
    assert at_limit_exec_v2("600000.XSHG", "2026-07-05", 9.50, 10.00, up=False, is_st=True) is True
    blk_pre, _ = is_buy_blocked_exec_v2(
        "600000.XSHG", "2026-07-05", open_px=10.50, high_px=10.50, low_px=10.20,
        reference_close=10.00, amount=1e7, is_st=True,
    )
    assert blk_pre is True

    # From 2026-07-06 onward: main-board ST is 10%
    assert statutory_limit_rate("600000.XSHG", "2026-07-06", is_st=True) == 0.10
    assert statutory_limit_rate("000001.XSHE", "2026-09-30", is_st=True) == 0.10
    assert at_limit_exec_v2("600000.XSHG", "2026-07-06", 10.50, 10.00, up=True, is_st=True) is False
    assert at_limit_exec_v2("600000.XSHG", "2026-07-06", 11.00, 10.00, up=True, is_st=True) is True
    assert at_limit_exec_v2("600000.XSHG", "2026-07-06", 9.50, 10.00, up=False, is_st=True) is False
    assert at_limit_exec_v2("600000.XSHG", "2026-07-06", 9.00, 10.00, up=False, is_st=True) is True
    blk_post5, _ = is_buy_blocked_exec_v2(
        "600000.XSHG", "2026-07-06", open_px=10.50, high_px=10.50, low_px=10.20,
        reference_close=10.00, amount=1e7, is_st=True,
    )
    blk_post10, _ = is_sell_blocked_exec_v2(
        "600000.XSHG", "2026-07-06", open_px=9.00, high_px=9.20, low_px=9.00,
        reference_close=10.00, amount=1e7, is_st=True,
    )
    assert blk_post5 is False and blk_post10 is True

    # Non-ST main, STAR, ChiNext, BSE unchanged
    assert statutory_limit_rate("600000.XSHG", "2026-07-06", is_st=False) == 0.10
    assert statutory_limit_rate("688001.XSHG", "2026-07-06", is_st=True) == 0.20
    assert statutory_limit_rate("300001.XSHE", "2026-07-06", is_st=True) == 0.20
    assert statutory_limit_rate("920001.XBSE", "2026-07-06", is_st=True) == 0.30


def test_exec_v2_uniform_v1_lens_params() -> None:
    lenses = make_v1_lens_configs()
    assert set(lenses.keys()) == {"canonical", "vwap5", "nearlimit50"}
    for name, cfg in lenses.items():
        assert cfg.fee_mode == "user", f"{name} fee_mode != user"
        assert cfg.star_one_share_increment is True, f"{name} star_one_share_increment != True"
        assert cfg.max_one_lot_target_mult == pytest.approx(1.5), f"{name} max_one_lot_target_mult != 1.5"
    assert lenses["canonical"] == EXEC_V2_USER_CANONICAL
    assert lenses["vwap5"] == EXEC_V2_USER_VWAP5 and lenses["vwap5"].use_vwap5_fill is True
    assert lenses["nearlimit50"] == EXEC_V2_USER_NEARLIMIT50 and lenses["nearlimit50"].near_limit_fill_prob == 0.50


# ---------------------------------------------------------------------------
# 3. Poisoned-future unit tests: BOTH tree path (LGBM) and NN path (N_V1)
# ---------------------------------------------------------------------------

def _make_synthetic_panel_for_poison_test(n_days: int = 70, n_stocks: int = 40, n_feat: int = 107):
    rng = np.random.default_rng(20261210)
    cal = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n_days)]
    row_dates = np.repeat(np.array(cal, dtype="datetime64[D]"), n_stocks)
    label_end_dates = compute_label_end_dates(row_dates, cal, horizon_trading_days=6)
    x_feat = rng.standard_normal((n_days * n_stocks, n_feat)).astype(np.float32)
    # Insert 5% NaNs to exercise nan_flags
    x_feat[rng.random(x_feat.shape) < 0.05] = np.nan
    true_w = rng.standard_normal(n_feat).astype(np.float32) * 0.1
    raw_y = (np.nan_to_num(x_feat, 0.0) @ true_w + 0.5 * rng.standard_normal(n_days * n_stocks)).astype(np.float64)
    # Daily cross-sectional centered rank in [-0.5, +0.5] (Amendment A4: y_rank5)
    from scipy.stats import rankdata as _rankdata

    y_h5 = np.empty(n_days * n_stocks, dtype=np.float32)
    for d_i in range(n_days):
        sl = slice(d_i * n_stocks, (d_i + 1) * n_stocks)
        rk = _rankdata(raw_y[sl], method="average")
        y_h5[sl] = ((rk - 1.0) / float(n_stocks - 1) - 0.5).astype(np.float32)
    elig = np.ones(n_days * n_stocks, dtype=bool)
    fold = RefitFold(step_idx=0, t_k=cal[50], t_next=cal[60], label="fold0")
    return cal, row_dates, label_end_dates, x_feat, y_h5, elig, fold


def test_poisoned_future_tree_path() -> None:
    cal, row_dates, label_end_dates, x_clean, y_clean, elig, fold = _make_synthetic_panel_for_poison_test()
    wspec = make_window_spec("expanding", fc_start=cal[0])

    def run_tree(x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        tr_idx, tr_w = select_train_indices(
            row_dates,
            label_end_dates,
            elig,
            np.isfinite(y_arr),
            fold.t_k,
            wspec,
            fc_start=cal[0],
        )
        pr_idx = select_pred_indices(
            row_dates,
            elig,
            fold.t_k,
            fold.t_next,
        )
        # Strict purge assertion
        assert np.all(label_end_dates[tr_idx] < np.datetime64(fold.t_k, "D"))
        model = lgb.LGBMRegressor(
            n_estimators=20,
            num_leaves=15,
            learning_rate=0.05,
            colsample_bytree=0.7,
            reg_lambda=20.0,
            random_state=20261210,
            n_jobs=2,
            verbose=-1,
        )
        model.fit(x_arr[tr_idx], y_arr[tr_idx], sample_weight=tr_w)
        return model.predict(x_arr[pr_idx])

    p_clean = run_tree(x_clean, y_clean)

    # Poison: corrupt ALL labels with label_end_date >= t_k (including purge buffer!)
    # and ALL features on date >= t_next.
    x_pois = x_clean.copy()
    y_pois = y_clean.copy()
    rng = np.random.default_rng(999)
    poison_y_mask = label_end_dates >= np.datetime64(fold.t_k, "D")
    poison_x_mask = row_dates >= np.datetime64(fold.t_next, "D")
    y_pois[poison_y_mask] = 1e6 * rng.standard_normal(int(poison_y_mask.sum()))
    x_pois[poison_x_mask] = 1e6 * rng.standard_normal((int(poison_x_mask.sum()), x_pois.shape[1]))

    p_pois = run_tree(x_pois, y_pois)
    assert np.max(np.abs(p_clean - p_pois)) == 0.0


@pytest.mark.parametrize("loss_type", ["pearson_ic", "z_mse"])
def test_poisoned_future_nn_path_107_features(loss_type: str) -> None:
    cal, row_dates, label_end_dates, x_clean, y_clean, elig, fold = _make_synthetic_panel_for_poison_test(n_feat=107)
    cfg = make_n_v1_config(n_features=107, loss_type=loss_type, epochs=2, seed=20261210, width=64, depth=1, n_members=2)

    idx_c, p_clean, info_c = fit_and_predict_n_v1_fold(
        x_clean, y_clean, row_dates, label_end_dates, elig, fold, cfg,
        fc_start=cal[0], device="cpu", max_gpu_dataset_gib=None,
    )
    assert info_c["n_features"] == 107

    x_pois = x_clean.copy()
    y_pois = y_clean.copy()
    rng = np.random.default_rng(777)
    poison_y_mask = label_end_dates >= np.datetime64(fold.t_k, "D")
    poison_x_mask = row_dates >= np.datetime64(fold.t_next, "D")
    y_pois[poison_y_mask] = 1e6 * rng.standard_normal(int(poison_y_mask.sum()))
    x_pois[poison_x_mask] = 1e6 * rng.standard_normal((int(poison_x_mask.sum()), x_pois.shape[1]))

    idx_p, p_pois, _ = fit_and_predict_n_v1_fold(
        x_pois, y_pois, row_dates, label_end_dates, elig, fold, cfg,
        fc_start=cal[0], device="cpu", max_gpu_dataset_gib=None,
    )
    assert np.array_equal(idx_c, idx_p)
    assert np.max(np.abs(p_clean - p_pois)) == 0.0


# ---------------------------------------------------------------------------
# 4. E061 M=30 parity proof on <= 2024 (proves N002 + S0c changes leave <=2024 bit-identical)
# ---------------------------------------------------------------------------

def test_e061_m30_parity_unchanged_le_2024() -> None:
    root = quant_root()
    e061_rep = root / "research_reframe" / "l7" / "concn" / "results" / "e061" / "rep_daily_returns.parquet"
    if not e061_rep.exists():
        pytest.skip("E061 archived rep_daily_returns.parquet not found")

    from dataclasses import replace as _replace
    from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths

    paths = resolve_histx_paths(root)
    span = load_histx_span("replication", paths)
    pol = LoserExitPolicy(m=30, h=5, exit_mode="percentile", exit_q=0.30, capital=300_000.0, lots=True)
    # E061 was archived under pre-F05 st_proxy heuristic; verify exact parity with st_source="legacy_st_proxy"
    df_new, st = run_exec_v2_ledger(
        span["prepared"],
        span["signals"],
        span["sg_map"],
        pol,
        cfg=_replace(EXEC_V2_USER_CANONICAL, st_source="legacy_st_proxy"),
        aux=span["aux"],
    )
    assert st["max_identity"] < 1e-5
    df_ref = pl.read_parquet(e061_rep)
    # Match dates from 2022-01-04..2024-12-31
    s_new = df_new.loc[df_new["date"] >= pd.Timestamp("2022-01-04"), ["date", "return_"]].reset_index(drop=True)
    ref_dates = pd.to_datetime(df_ref["date"].to_list())
    ref_ret = df_ref["M030_q30_LOT"].to_numpy()
    assert len(s_new) == len(ref_ret), f"len mismatch {len(s_new)} vs {len(ref_ret)}"
    assert (s_new["date"].to_numpy() == ref_dates.to_numpy()).all()
    max_diff = float(np.max(np.abs(s_new["return_"].to_numpy() - ref_ret)))
    assert max_diff < 1e-12, f"E061 M=30 rep parity drifted: max|diff|={max_diff}"


def test_tabular_nn_amp_dtype_fp16_switch() -> None:
    """Verify TabularNNConfig amp_dtype ('bf16' / 'fp16') resolves cleanly and trains on CPU/GPU."""
    import torch
    from research_reframe.common.tabular_nn import GPUDayPackedDataset, predict_tabular_nn, train_tabular_nn
    from research_reframe.l7.v1_converge.n_v1 import make_n_v1_config

    cfg_bf = make_n_v1_config(n_features=12, loss_type="z_mse", epochs=2, seed=7, micro_days=2, width=32, depth=1, n_members=2, amp_dtype="bf16")
    cfg_fp = make_n_v1_config(n_features=12, loss_type="z_mse", epochs=2, seed=7, micro_days=2, width=32, depth=1, n_members=2, amp_dtype="fp16")
    assert cfg_bf.resolved_amp_dtype() == torch.bfloat16
    assert cfg_fp.resolved_amp_dtype() == torch.float16
    with pytest.raises(ValueError):
        make_n_v1_config(n_features=12, amp_dtype="fp8").resolved_amp_dtype()

    rng = np.random.default_rng(7)
    x_num = rng.standard_normal((240, 12)).astype(np.float32)
    x_nan = np.zeros((240, 12), dtype=np.uint8)
    day_ids = np.repeat(np.arange(6, dtype=np.int32), 40)
    y = rng.standard_normal(240).astype(np.float32)
    ds = GPUDayPackedDataset(x_num, x_nan, day_ids, y, device="cpu")
    mdl, info = train_tabular_nn(ds, cfg_fp)
    preds = predict_tabular_nn(mdl, x_num[:40], x_nan[:40], device="cpu")
    assert preds.shape == (40,) and np.all(np.isfinite(preds)) and info["steps"] > 0


@pytest.mark.parametrize("loss_type", ["pearson_ic", "z_mse"])
@pytest.mark.parametrize("micro_days", [4, 2])
def test_micro_days_exact_grad_and_param_equivalence(loss_type: str, micro_days: int) -> None:
    """Exactness test (dropout=0, deterministic, identical init): after k=6 optimizer steps,
    gradients (step 1) and parameters/predictions (step k) for micro_days vs None match to ~1e-5 relative."""
    import torch
    from research_reframe.common.tabular_nn import (
        GPUDayPackedDataset,
        TabularResMLP,
        _gather_day_batch,
        compute_day_cross_sectional_loss,
        predict_tabular_nn,
        train_tabular_nn,
    )
    from research_reframe.l7.v1_converge.n_v1 import make_n_v1_config

    rng = np.random.default_rng(123)
    n_days, n_per_day, n_feat = 16, 40, 16
    N = n_days * n_per_day
    x_num = rng.standard_normal((N, n_feat)).astype(np.float32)
    x_nan = (rng.random((N, n_feat)) < 0.05).astype(np.uint8)
    day_ids = np.repeat(np.arange(n_days, dtype=np.int32), n_per_day)
    y = rng.standard_normal(N).astype(np.float32)
    row_w = np.repeat(rng.uniform(0.5, 1.5, size=n_days), n_per_day).astype(np.float32)
    ds = GPUDayPackedDataset(x_num, x_nan, day_ids, y, row_weights=row_w, device="cpu")

    # 1. Exact 1-step gradient check (micro_days vs None on same 8-day batch)
    cfg_none = make_n_v1_config(
        n_features=n_feat, loss_type=loss_type, epochs=3, seed=42, days_per_batch=8,
        micro_days=None, width=32, depth=2, dropout=0.0, n_members=4,
    )
    cfg_micro = make_n_v1_config(
        n_features=n_feat, loss_type=loss_type, epochs=3, seed=42, days_per_batch=8,
        micro_days=micro_days, width=32, depth=2, dropout=0.0, n_members=4,
    )
    torch.manual_seed(42)
    m_none = TabularResMLP(cfg_none)
    m_micro = TabularResMLP(cfg_micro)
    m_micro.load_state_dict(m_none.state_dict())

    batch_d = np.arange(8, dtype=np.int64)
    xn, xna, yb, yv, sl, dw = _gather_day_batch(ds, batch_d)
    loss_n = compute_day_cross_sectional_loss(m_none(xn, xna), yb, yv, sl, dw, loss_type=loss_type)
    loss_n.backward()

    dw_full = ds.day_weights[torch.as_tensor(batch_d, dtype=torch.long)]
    dw_tot = dw_full.sum().clamp_min(1e-6)
    for m0 in range(0, len(batch_d), micro_days):
        mb_d = batch_d[m0 : m0 + micro_days]
        xn_m, xna_m, yb_m, yv_m, sl_m, dw_m = _gather_day_batch(ds, mb_d)
        mb_loss = compute_day_cross_sectional_loss(m_micro(xn_m, xna_m), yb_m, yv_m, sl_m, dw_m, loss_type=loss_type)
        (mb_loss * (dw_m.sum() / dw_tot)).backward()

    for (name, p_n), (_, p_m) in zip(m_none.named_parameters(), m_micro.named_parameters()):
        assert p_n.grad is not None and p_m.grad is not None, f"Missing grad on {name}"
        assert torch.allclose(p_n.grad, p_m.grad, rtol=1e-5, atol=1e-6), (
            f"1-step grad mismatch on {name} ({loss_type}, micro={micro_days}): "
            f"max_abs={(p_n.grad - p_m.grad).abs().max().item():.3e}, max_grad={p_n.grad.abs().max().item():.3e}"
        )

    # 2. Multi-step (k=6 optimizer steps = 3 epochs x 2 steps/epoch) full train_tabular_nn equivalence
    mdl_n, info_n = train_tabular_nn(ds, cfg_none)
    mdl_m, info_m = train_tabular_nn(ds, cfg_micro)
    assert info_n["steps"] == 6 and info_m["steps"] == 6

    # For pearson_ic (shift/scale-invariant), head.bias / out_ln.bias / head.s have exact analytical grad == 0,
    # so AdamW's g/(|g|+1e-8) amplifies ~1e-9 fp32 rounding noise in that null-space without affecting rankings.
    null_space_names = {"out_ln.bias", "head.bias", "head.s"} if loss_type == "pearson_ic" else set()
    for (name, p_n), (_, p_m) in zip(mdl_n.named_parameters(), mdl_m.named_parameters()):
        if name in null_space_names:
            continue
        assert torch.allclose(p_n, p_m, rtol=1e-5, atol=1e-6), (
            f"6-step param mismatch on {name} ({loss_type}, micro={micro_days}): "
            f"max_abs={(p_n - p_m).abs().max().item():.3e}"
        )

    pr_n = predict_tabular_nn(mdl_n, x_num, x_nan, device="cpu")
    pr_m = predict_tabular_nn(mdl_m, x_num, x_nan, device="cpu")
    if loss_type == "z_mse":
        assert np.allclose(pr_n, pr_m, rtol=1e-5, atol=1e-5), (
            f"6-step pred mismatch ({loss_type}, micro={micro_days}): max_abs={np.max(np.abs(pr_n - pr_m)):.3e}"
        )
    else:
        corr = float(np.corrcoef(pr_n.astype(np.float64), pr_m.astype(np.float64))[0, 1])
        assert corr >= 0.999999, f"6-step pearson_ic pred corr too low: {corr}"


# ---------------------------------------------------------------------------
# 7. Amendment A4: y_rank5 training-target bounds, exactness & loud raw-return guard
# ---------------------------------------------------------------------------

def test_y_rank5_bounds_and_exact_percentile_rank() -> None:
    """Verify Amendment A4: meta y_rank5 is bounded in [-0.5, +0.5] and equals daily
    cross-sectional percentile rank of hold_resid5 minus 0.5 across 2011-21 and 2022-24."""
    import polars as pl
    from scipy.stats import rankdata

    from research_reframe.l7.noise.study_noise import resolve_study_paths
    from research_reframe.l7.v1_converge.n_v1 import assert_rank_target

    paths = resolve_study_paths()
    cols = ["symbol", "date", "eligible", "hold_resid5", "y_rank5"]
    for key in ("meta_11_21", "meta_20_24"):
        if not paths[key].exists():
            pytest.skip(f"Local cache missing: {paths[key]}")
        m = pl.read_parquet(paths[key], columns=cols)
        yr = m["y_rank5"].to_numpy().astype(np.float32)
        yraw = m["hold_resid5"].to_numpy().astype(np.float64)
        el = m["eligible"].to_numpy().astype(bool)
        yr_clean = np.where(np.isfinite(yr) & np.isfinite(yraw), yr, np.nan)
        assert_rank_target(yr_clean[el], f"test_{key}")
        fin = yr_clean[el & np.isfinite(yr_clean)]
        assert float(np.max(np.abs(fin))) <= 0.5001

        # Exact percentile-rank check on 6 sampled trading days
        dates = m["date"].unique().sort().to_list()
        sample_dates = [dates[int(i)] for i in np.linspace(10, len(dates) - 10, 6)]
        sub = m.filter(pl.col("date").is_in(sample_dates))
        for _, g in sub.group_by("date"):
            g_el = g["eligible"].to_numpy().astype(bool)
            g_raw = g["hold_resid5"].to_numpy().astype(np.float64)
            g_rk = g["y_rank5"].to_numpy().astype(np.float32)
            ok = g_el & np.isfinite(g_raw)
            m_ok = int(ok.sum())
            assert m_ok >= 50
            expected = ((rankdata(g_raw[ok], method="average") - 1.0) / float(m_ok - 1) - 0.5).astype(np.float32)
            assert np.allclose(g_rk[ok], expected, atol=1e-5), (
                f"y_rank5 mismatch on {key}: max_diff={float(np.max(np.abs(g_rk[ok] - expected))):.3e}"
            )


def test_raw_return_label_guard_fails_loudly() -> None:
    """Amendment A4 guard: passing raw-return labels (|y| > 0.5001) to assert_rank_target,
    L_V1, or N_V1 must raise ValueError loudly."""
    from research_reframe.l7.v1_converge.n_v1 import assert_rank_target

    # 1. Direct guard check (used by both run_l_v1 and run_n_v1)
    y_raw_like = np.array([-0.3, 0.05, 0.25, 1.42], dtype=np.float32)
    with pytest.raises(ValueError, match="raw-return label"):
        assert_rank_target(y_raw_like, "test_L_V1_guard")

    # 2. N_V1 fold trainer refuses raw-return labels loudly
    cal, row_dates, label_end_dates, x_clean, y_clean, elig, fold = _make_synthetic_panel_for_poison_test(n_feat=107)
    y_raw = y_clean.copy()
    y_raw[0] = 1.85  # simulates unbounded hold_resid5 outlier
    cfg = make_n_v1_config(n_features=107, loss_type="pearson_ic", epochs=1, seed=20261210, width=32, depth=1, n_members=2)
    with pytest.raises(ValueError, match="raw-return label"):
        fit_and_predict_n_v1_fold(
            x_clean, y_raw, row_dates, label_end_dates, elig, fold, cfg,
            fc_start=cal[0], device="cpu", max_gpu_dataset_gib=None,
        )


def test_resume_ckpt_refuses_non_y_rank5(tmp_path) -> None:
    """Amendment A4: resume loader must refuse any .npz missing `label` or with `label != 'y_rank5'`."""
    from research_reframe.l7.v1_converge.run_preds import _load_verified_ckpt

    p_missing = tmp_path / "legacy.npz"
    np.savez_compressed(p_missing, pr_idx=np.array([0, 1]), preds=np.array([0.1, 0.2], dtype=np.float32))
    with pytest.raises(ValueError, match="without 'label'"):
        _load_verified_ckpt(p_missing)

    p_wrong = tmp_path / "wrong_label.npz"
    np.savez_compressed(
        p_wrong, pr_idx=np.array([0, 1]), preds=np.array([0.1, 0.2], dtype=np.float32), label=np.array("hold_resid5")
    )
    with pytest.raises(ValueError, match="hold_resid5"):
        _load_verified_ckpt(p_wrong)

    p_ok = tmp_path / "valid.npz"
    np.savez_compressed(
        p_ok, pr_idx=np.array([0, 1]), preds=np.array([0.1, 0.2], dtype=np.float32), label=np.array("y_rank5")
    )
    idx, pr = _load_verified_ckpt(p_ok)
    assert np.array_equal(idx, np.array([0, 1]))
    assert np.allclose(pr, np.array([0.1, 0.2], dtype=np.float32))


# ---------------------------------------------------------------------------
# 8. F03: B_V1 50/50 daily cross-sectional rank blend
# ---------------------------------------------------------------------------

def test_blend_b_v1_exact_rank_append_invariance_and_guards() -> None:
    """Verify F03 B_V1 50/50 daily rank blend: exact values, scale invariance, append invariance, and guards."""
    import polars as pl

    from research_reframe.l7.v1_converge.blend import blend_b_v1

    d1, d2, d3 = dt.date(2024, 1, 2), dt.date(2024, 1, 3), dt.date(2024, 1, 4)
    l_df = pl.DataFrame({
        "symbol": ["A", "B", "C", "D"] * 2,
        "date": [d1] * 4 + [d2] * 4,
        "prediction": [1.0, 2.0, 3.0, 4.0, 40.0, 10.0, 30.0, 20.0],
    })
    # N_V1 has opposite ranking on d1, identical ranking on d2 (scaled x100)
    n_df = pl.DataFrame({
        "symbol": ["A", "B", "C", "D"] * 2,
        "date": [d1] * 4 + [d2] * 4,
        "prediction": [400.0, 300.0, 200.0, 100.0, 4000.0, 1000.0, 3000.0, 2000.0],
    })
    b_df, info = blend_b_v1(l_df, n_df)
    assert info["n_blended_rows"] == 8 and info["n_dates"] == 2 and info["min_day_coverage"] == 1.0
    # On d1: r_L = [0, 1/3, 2/3, 1], r_N = [1, 2/3, 1/3, 0] -> all 0.5
    p_d1 = b_df.filter(pl.col("date") == d1).sort("symbol")["prediction"].to_numpy()
    assert np.allclose(p_d1, 0.5, atol=1e-6)
    # On d2: both rank B(0) < D(1/3) < C(2/3) < A(1)
    p_d2 = b_df.filter(pl.col("date") == d2).sort("symbol")["prediction"].to_numpy()
    assert np.allclose(p_d2, [1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0], atol=1e-6)

    # Append-invariance: adding d3 must not change d1/d2
    l_ext = pl.concat([l_df, pl.DataFrame({"symbol": ["A", "B", "C", "D"], "date": [d3] * 4, "prediction": [9.0, 8.0, 7.0, 6.0]})])
    n_ext = pl.concat([n_df, pl.DataFrame({"symbol": ["A", "B", "C", "D"], "date": [d3] * 4, "prediction": [1.0, 2.0, 3.0, 4.0]})])
    b_ext, _ = blend_b_v1(l_ext, n_ext)
    assert np.allclose(
        b_ext.filter(pl.col("date") <= d2).sort(["date", "symbol"])["prediction"].to_numpy(),
        b_df.sort(["date", "symbol"])["prediction"].to_numpy(),
        atol=0.0,
    )

    # Guard 1: missing N_V1 date fails loudly
    with pytest.raises(ValueError, match="missing N_V1 predictions"):
        blend_b_v1(l_ext, n_df)

    # Guard 2: date > 2024-12-31 fails closed by default
    d_2025 = dt.date(2025, 1, 2)
    l_25 = pl.DataFrame({"symbol": ["A", "B"], "date": [d_2025, d_2025], "prediction": [1.0, 2.0]})
    with pytest.raises(AssertionError, match="Hard date cap"):
        blend_b_v1(l_25, l_25)


# ---------------------------------------------------------------------------
# 9. F05: Official PIT st_history in exec_v2 (default st_source="pit_st_history")
# ---------------------------------------------------------------------------

def test_exec_v2_pit_st_history_default_and_array() -> None:
    """Verify F05: EXEC_V2 defaults to official PIT st_history and build_pit_st_array populates real ST intervals."""
    from research_reframe.common import reference as ref
    from research_reframe.common.exec_v2 import EXEC_V2_DEFAULT, build_pit_st_array

    assert EXEC_V2_DEFAULT.st_source == "pit_st_history"
    assert EXEC_V2_USER_CANONICAL.st_source == "pit_st_history"
    if not (ref.REFERENCE_DIR / "st_history.parquet").exists():
        pytest.skip("Local datahub/reference/st_history.parquet not present")
    dates = pd.to_datetime(["2024-06-03", "2024-06-04"])
    # 300300.XSHE was ST on 2024-06-03; 601328.XSHG (Bank of Communications) was NOT ST
    sid = {"300300.XSHE": 0, "601328.XSHG": 1}
    st_arr = build_pit_st_array(dates, sid, max_date=dt.date(2024, 12, 31))
    assert st_arr.shape == (2, 2)
    assert st_arr[0, 0] == 1 and st_arr[0, 1] == 0


def test_f21_assert_rank_target_rejects_bounded_non_uniform_return() -> None:
    """Verify F21: bounded clipped raw returns (all in [-0.5, 0.5] but std << 0.289) fail per-day uniformity check."""
    from research_reframe.l7.v1_converge.n_v1 import assert_rank_target

    rng = np.random.default_rng(7)
    n_days, n_per = 5, 200
    d_arr = np.repeat(np.arange("2024-01-02", "2024-01-07", dtype="datetime64[D]"), n_per)
    # Realistic 5d raw return clipped to [-0.5, 0.5]: std ~ 0.05 (far from uniform 0.2887)
    y_clipped = np.clip(rng.normal(0.0, 0.05, size=n_days * n_per), -0.5, 0.5).astype(np.float32)
    with pytest.raises(ValueError, match="per-day uniformity"):
        assert_rank_target(y_clipped, "test_clipped_raw", row_dates=d_arr)

    # Proper daily uniform rank in [-0.5, 0.5]: passes
    y_unif = np.tile(np.linspace(-0.5, 0.5, n_per, dtype=np.float32), n_days)
    assert_rank_target(y_unif, "test_uniform_rank", row_dates=d_arr)
