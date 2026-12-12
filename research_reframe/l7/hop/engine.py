"""Vectorized (T, N, C) + unfold GPU engine & LGBM comparators for L7 HOP Phase 1-lite (E066).

Spec: `research_reframe/l7_design/L7_HOP_SYNTHESIS_v0.2.md` §4, §5, §8, §9, §10 (Amendment A1).
Reuses `compute_day_cross_sectional_loss` (`z_mse`) from `common/tabular_nn.py` and
`_rank_average_ensemble` from `l7/adapt/run_stage0.py`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Ridge

from research_reframe.common.resources import Monitor, tree_rss_gib
from research_reframe.common.tabular_nn import compute_day_cross_sectional_loss
from research_reframe.l7.adapt.run_stage0 import _rank_average_ensemble
from research_reframe.l7.adapt.train import _set_seed
from research_reframe.l7.hop.models import HopNet, NN_ARMS
from research_reframe.nullmarket.adapt_worlds_v2 import compute_daily_rank_ic_matrix
from research_reframe.nullmarket.hop_worlds import WINDOW_L

TREE_ARMS: tuple[str, ...] = ("A6", "A7", "A8_grid", "A8_struct")
ALL_ARMS: tuple[str, ...] = NN_ARMS + TREE_ARMS


@dataclass(frozen=True)
class NNTrainHP:
    lr: float = 1e-3
    epochs: int = 20
    batch_days: int = 16
    weight_decay: float = 1e-4
    dropout: float = 0.1
    grad_clip: float = 1.0


def fit_predict_nn_panel(
    inputs: dict[str, Any],
    arm: str,
    *,
    seed: int,
    hp: NNTrainHP,
    device: str = "cuda",
    monitor: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one NN arm on `[warmup_days, t_split - purge_days)` and predict `[t_split, T - 5)`.

    Uses vectorized `(T, N, C)` + `.unfold(0, L, 1)` directly on GPU (peak VRAM < 1.5 GB).
    Never accesses `audit`.
    """
    _set_seed(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    x_raw_np: np.ndarray = inputs["x_raw"]              # (T, N, 7) float32
    y_np: np.ndarray = inputs["y_hold_resid5"]          # (T, N) float32
    bhat_np: np.ndarray = inputs["bhat_grid"]           # (T, N, 9) float32
    T, N, C = x_raw_np.shape
    L = int(inputs["window_L"])
    t_w = int(inputs["warmup_days"])
    t_split = int(inputs["t_split"])
    purge = int(inputs["purge_days"])

    train_days = np.arange(t_w, t_split - purge, dtype=np.int64)
    test_days = np.arange(t_split, T - 5, dtype=np.int64)
    assert train_days[0] >= L - 1, f"warmup {t_w} < L-1={L-1}"

    # Move compact (T, N, C) tensors once to GPU (~7 MB total)
    x_gpu = torch.from_numpy(x_raw_np).to(dev, non_blocking=True)            # (T, N, C)
    y_gpu = torch.from_numpy(np.nan_to_num(y_np, nan=0.0)).to(dev)           # (T, N)
    y_valid_gpu = torch.from_numpy(np.isfinite(y_np)).to(dev)                # (T, N)
    bhat_gpu = torch.from_numpy(bhat_np).to(dev) if arm == "A1_bhat" else None

    # Zero-copy sliding window view: x_win[t - (L - 1)] = x_gpu[t - L + 1 : t + 1] with shape (N, L, C)
    # x_gpu.unfold(0, L, 1) has shape (T - L + 1, N, C, L) -> permute to (T - L + 1, N, L, C)
    x_win_all = x_gpu.unfold(0, L, 1).permute(0, 1, 3, 2)

    model = HopNet(arm, in_dim=C, d_model=64, bhat_dim=bhat_np.shape[-1], dropout=hp.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, hp.epochs))

    rng = np.random.default_rng(seed + 17)
    B_days = int(hp.batch_days)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    mon = Monitor() if monitor else None
    if mon is not None:
        mon.__enter__()

    model.train()
    last_loss = float("nan")
    try:
        for _ep in range(hp.epochs):
            perm = rng.permutation(train_days)
            for st in range(0, len(perm), B_days):
                d_idx = perm[st : st + B_days]
                nb = len(d_idx)
                w_idx = torch.as_tensor(d_idx - (L - 1), device=dev, dtype=torch.long)
                t_idx = torch.as_tensor(d_idx, device=dev, dtype=torch.long)

                xb = x_win_all[w_idx].reshape(nb * N, L, C)
                bb = bhat_gpu[t_idx].reshape(nb * N, -1) if bhat_gpu is not None else None
                yb = y_gpu[t_idx].reshape(nb * N, 1)
                mb = y_valid_gpu[t_idx].reshape(nb * N, 1)
                slices = [(i * N, (i + 1) * N) for i in range(nb)]
                dw = torch.ones(nb, device=dev, dtype=torch.float32)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    preds = model(xb, bb).view(nb * N, 1, 1)
                loss = compute_day_cross_sectional_loss(
                    preds.float(),
                    yb,
                    mb,
                    slices,
                    dw,
                    loss_type="z_mse",
                    head_weights=(1.0,),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
                opt.step()
                last_loss = float(loss.detach().item())
            sched.step()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    finally:
        if mon is not None:
            mon.__exit__(None, None, None)
    train_sec = time.perf_counter() - t0
    mon_stats = mon.result() if mon is not None else None

    # Inference on test_days [t_split, T - 5)
    model.eval()
    preds_test = np.zeros((len(test_days), N), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(test_days), B_days):
            d_idx = test_days[st : st + B_days]
            nb = len(d_idx)
            w_idx = torch.as_tensor(d_idx - (L - 1), device=dev, dtype=torch.long)
            t_idx = torch.as_tensor(d_idx, device=dev, dtype=torch.long)
            xb = x_win_all[w_idx].reshape(nb * N, L, C)
            bb = bhat_gpu[t_idx].reshape(nb * N, -1) if bhat_gpu is not None else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                p = model(xb, bb).view(nb, N).float().detach().cpu().numpy().astype(np.float32)
            preds_test[st : st + nb] = p

    peak_alloc = float(torch.cuda.max_memory_allocated(dev)) / (1024**3) if dev.type == "cuda" else 0.0
    peak_res = float(torch.cuda.max_memory_reserved(dev)) / (1024**3) if dev.type == "cuda" else 0.0
    info: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "train_sec": round(train_sec, 3),
        "last_loss": round(last_loss, 6),
        "peak_vram_alloc_gib": round(peak_alloc, 4),
        "peak_vram_reserved_gib": round(peak_res, 4),
        "trunk_params": model.trunk_num_params(),
        "mean_gpu_util_pct": round(float(mon_stats.get("mean_gpu_utilization", 0.0)), 2) if mon_stats else None,
        "rss_gib": round(tree_rss_gib(), 3) if mon_stats else None,
    }
    return preds_test, info


def fit_predict_lgbm_panel(
    inputs: dict[str, Any],
    arm: str,
    *,
    seed: int,
    audit_for_a7: dict[str, Any] | None = None,
    n_jobs: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train one LGBM arm (`A6`, `A7`, `A8_grid`, `A8_struct`) on `[warmup_days, t_split - purge)`."""
    t_w = int(inputs["warmup_days"])
    t_split = int(inputs["t_split"])
    purge = int(inputs["purge_days"])
    T, N = int(inputs["days"]), int(inputs["stocks"])

    xa6 = inputs["x_tab_a6"]  # (T, N, 17)
    if arm == "A6":
        X = xa6
    elif arm == "A8_grid":
        X = np.concatenate([xa6, inputs["bhat_grid"]], axis=-1)
    elif arm == "A8_struct":
        X = np.concatenate([xa6, inputs["bhat_struct"]], axis=-1)
    elif arm == "A7":
        if audit_for_a7 is None:
            raise ValueError("A7 requires audit_for_a7")
        X = np.concatenate(
            [
                xa6,
                audit_for_a7["k"][:, :, None].astype(np.float32),
                audit_for_a7["is_drop"][:, :, None].astype(np.float32),
                audit_for_a7["run_len"][:, :, None].astype(np.float32),
            ],
            axis=-1,
        )
    else:
        raise ValueError(f"Unknown tree arm={arm!r}")

    y = inputs["y_hold_resid5"]
    tr_sl = slice(t_w, t_split - purge)
    te_sl = slice(t_split, T - 5)

    # Cross-sectionally z-score training target per day (same z_mse objective as NN!)
    y_tr = y[tr_sl].copy()
    mu = np.nanmean(y_tr, axis=1, keepdims=True)
    sd = np.maximum(np.nanstd(y_tr, axis=1, keepdims=True), 1e-6)
    y_tr_z = (y_tr - mu) / sd

    t0 = time.perf_counter()
    gbm = lgb.LGBMRegressor(
        n_estimators=250,
        num_leaves=31,
        learning_rate=0.05,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=10.0,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
        deterministic=True,
        force_col_wise=True,
    )
    gbm.fit(X[tr_sl].reshape(-1, X.shape[-1]), y_tr_z.reshape(-1))
    preds_test = gbm.predict(X[te_sl].reshape(-1, X.shape[-1])).reshape(-1, N).astype(np.float32)
    train_sec = time.perf_counter() - t0
    return preds_test, {"arm": arm, "seed": seed, "train_sec": round(train_sec, 3), "n_features": int(X.shape[-1])}


def ensemble_and_daily_ic(
    seed_preds: list[np.ndarray],
    inputs: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Rank-average ensemble across seeds and compute daily RankIC on `[t_split, T - 5)`."""
    T, N = int(inputs["days"]), int(inputs["stocks"])
    t_split = int(inputs["t_split"])
    y_te = inputs["y_hold_resid5"][t_split : T - 5]
    mask_te = np.isfinite(y_te)
    ens = _rank_average_ensemble(seed_preds, mask_te)
    ics = compute_daily_rank_ic_matrix(ens, y_te, mask_te)
    return ens, ics


def run_shortcut_audit(inputs: dict[str, Any], audit: dict[str, Any], *, n_jobs: int = 8) -> dict[str, float]:
    """§3 H1 shortcut audit: Ridge & LGBM on (r_t, ret5, ret20, vol20, r_t*ret20) must have IC/oracle < 0.35."""
    t_w = int(inputs["warmup_days"])
    t_split = int(inputs["t_split"])
    purge = int(inputs["purge_days"])
    T, N = int(inputs["days"]), int(inputs["stocks"])
    # Indices in x_tab_a6: r_cc(0), ret5(3), ret20(5), vol20(8), r_cc_x_ret20(12)
    X = inputs["x_tab_a6"][:, :, [0, 3, 5, 8, 12]]
    y = inputs["y_hold_resid5"]
    tr_sl = slice(t_w, t_split - purge)
    te_sl = slice(t_split, T - 5)
    m_te = np.isfinite(y[te_sl])

    reg = Ridge(alpha=100.0).fit(X[tr_sl].reshape(-1, 5), y[tr_sl].reshape(-1))
    p_r = reg.predict(X[te_sl].reshape(-1, 5)).reshape(-1, N)
    ic_r = float(np.nanmean(compute_daily_rank_ic_matrix(p_r, y[te_sl], m_te)))

    gbm = lgb.LGBMRegressor(
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.05,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=101,
        n_jobs=n_jobs,
        verbose=-1,
        deterministic=True,
        force_col_wise=True,
    )
    gbm.fit(X[tr_sl].reshape(-1, 5), y[tr_sl].reshape(-1))
    p_g = gbm.predict(X[te_sl].reshape(-1, 5)).reshape(-1, N)
    ic_g = float(np.nanmean(compute_daily_rank_ic_matrix(p_g, y[te_sl], m_te)))

    orc = max(float(audit["oracle_ic_test"]), 1e-6)
    return {
        "oracle_ic": round(orc, 6),
        "ridge_ic_over_oracle": round(ic_r / orc, 4),
        "lgbm_ic_over_oracle": round(ic_g / orc, 4),
        "pass_lt_035": bool((ic_r / orc) < 0.35 and (ic_g / orc) < 0.35),
    }


def moving_block_bootstrap_paired(
    ratio_days_a: np.ndarray,
    ratio_days_b: np.ndarray,
    *,
    block_len: int = 20,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """§5 paired difference moving-block bootstrap across `(n_panels, n_test_days)` daily IC/oracle arrays."""
    diff = ratio_days_a - ratio_days_b  # (P, D)
    P, D = diff.shape
    panel_means = np.nanmean(diff, axis=1)
    point = float(np.mean(panel_means))
    same_sign_pos = int(np.sum(panel_means > 0))
    same_sign_neg = int(np.sum(panel_means < 0))
    same_sign = same_sign_pos if point >= 0 else same_sign_neg

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(D / block_len)
    max_start = max(1, D - block_len + 1)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        # Resample panels AND day blocks (block length 20)
        p_idx = rng.integers(0, P, size=P)
        starts = rng.integers(0, max_start, size=n_blocks)
        d_idx = np.concatenate([np.arange(s, min(s + block_len, D)) for s in starts])[:D]
        sub = diff[p_idx][:, d_idx]
        boots[b] = float(np.nanmean(sub))

    se = float(np.std(boots, ddof=1))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "diff_mean": round(point, 5),
        "se": round(se, 5),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "same_sign_panels": f"{same_sign}/{P}",
        "panel_diffs": [round(float(x), 4) for x in panel_means],
    }


def evaluate_h0_null(daily_ics: np.ndarray) -> dict[str, Any]:
    """§5 H0 null check: raw daily RankIC, >= 8/10 panels within +-2*SE, pooled mean <= 2*SE."""
    P, D = daily_ics.shape
    panel_means = np.nanmean(daily_ics, axis=1)
    panel_ses = np.nanstd(daily_ics, axis=1, ddof=1) / math.sqrt(D)
    within = int(np.sum(np.abs(panel_means) <= 2.0 * panel_ses))
    pooled_mean = float(np.nanmean(daily_ics))
    pooled_se = float(np.nanstd(daily_ics, ddof=1)) / math.sqrt(P * D)
    ok = bool(within >= math.ceil(0.8 * P) and abs(pooled_mean) <= 2.0 * pooled_se)
    return {
        "pooled_mean_ic": round(pooled_mean, 6),
        "pooled_se": round(pooled_se, 6),
        "panels_within_2se": f"{within}/{P}",
        "pass": ok,
    }
