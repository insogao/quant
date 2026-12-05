"""Frozen probe models (Ridge with time-block CV, 2-layer width-256 MLP) and evaluation metrics."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from ...ranking_v2 import SEED, daily_ic

# Frozen pre-registered hyperparameter grids (never tuned on validation)
RIDGE_ALPHAS: tuple[float, ...] = (1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
RIDGE_CV_BLOCKS: int = 5
RIDGE_CV_EMBARGO_DAYS: int = 6

MLP_HIDDEN: int = 256
MLP_EPOCHS: int = 20
MLP_LR: float = 1e-3
MLP_WEIGHT_DECAY: float = 1e-2
MLP_BATCH_SIZE: int = 2048


def standardize_features(
    x_train: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-score input representation using training-only mean and std."""
    mean = x_train.mean(axis=0, dtype=np.float64)
    std = x_train.std(axis=0, dtype=np.float64)
    std = np.where(std > 1e-8, std, 1.0)
    xtr = ((x_train.astype(np.float64) - mean) / std).astype(np.float32)
    xev = ((x_eval.astype(np.float64) - mean) / std).astype(np.float32)
    return xtr, xev, mean, std


def make_time_block_splits(
    train_days: np.ndarray,
    n_blocks: int = RIDGE_CV_BLOCKS,
    embargo: int = RIDGE_CV_EMBARGO_DAYS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological contiguous time-block CV splits with symmetric embargo around held-out block."""
    uniq = np.unique(train_days)
    uniq.sort()
    blocks = np.array_split(uniq, n_blocks)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for blk in blocks:
        lo = int(blk[0])
        hi = int(blk[-1])
        val_mask = (train_days >= lo) & (train_days <= hi)
        tr_mask = (train_days < lo - embargo) | (train_days > hi + embargo)
        splits.append((np.flatnonzero(tr_mask), np.flatnonzero(val_mask)))
    return splits


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    days: np.ndarray,
) -> dict[str, Any]:
    """Compute validation R^2 and mean daily cross-sectional Spearman on finite targets."""
    fin = np.isfinite(y_true) & np.isfinite(y_pred)
    n_valid = int(fin.sum())
    if n_valid < 2:
        return dict(r2=float("nan"), spearman_mean=float("nan"), spearman_std=float("nan"), spearman_days=0, n_valid=n_valid)
    yt = y_true[fin].astype(np.float64)
    yp = y_pred[fin].astype(np.float64)
    y_mean = float(yt.mean())
    sst = float(np.sum((yt - y_mean) ** 2))
    sse = float(np.sum((yt - yp) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 1e-18 else float("nan")

    di = daily_ic(days[fin], yp, yt)
    ics = di["ic"].to_numpy()
    ics = ics[np.isfinite(ics)]
    sp_mean = float(np.mean(ics)) if len(ics) else float("nan")
    sp_std = float(np.std(ics, ddof=1)) if len(ics) > 1 else float("nan")
    return dict(
        r2=r2,
        spearman_mean=sp_mean,
        spearman_std=sp_std,
        spearman_days=int(len(ics)),
        n_valid=n_valid,
    )


def _solve_ridge_single(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    alphas: tuple[float, ...],
    chunk_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve closed-form Ridge for multiple alphas on valid rows of one feature.

    Accumulates float64 Gram statistics in bounded chunks so transient RAM stays < 64 MB
    even for 500k rows. Standardizes x_tr internally on its own valid rows.
    Returns (weights_in_raw_x_space [A, D], intercepts [A]).
    """
    n, d = x_tr.shape
    sum_x = np.zeros(d, dtype=np.float64)
    sum_x2 = np.zeros(d, dtype=np.float64)
    sum_y = 0.0
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xb = x_tr[s:e].astype(np.float64)
        sum_x += xb.sum(axis=0)
        sum_x2 += np.einsum("ij,ij->j", xb, xb)
        sum_y += float(y_tr[s:e].astype(np.float64).sum())

    xm = sum_x / n
    var_x = np.maximum(sum_x2 / n - xm * xm, 0.0)
    xs = np.sqrt(var_x)
    xs = np.where(xs > 1e-8, xs, 1.0)
    ym = sum_y / n

    xtx = np.zeros((d, d), dtype=np.float64)
    xty = np.zeros(d, dtype=np.float64)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xc = (x_tr[s:e].astype(np.float64) - xm) / xs
        yc = y_tr[s:e].astype(np.float64) - ym
        xtx += xc.T @ xc
        xty += xc.T @ yc

    weights = np.empty((len(alphas), d), dtype=np.float64)
    intercepts = np.empty(len(alphas), dtype=np.float64)
    diag_idx = np.arange(d)
    for ai, alpha in enumerate(alphas):
        mat = xtx.copy()
        mat[diag_idx, diag_idx] += alpha
        w_std = np.linalg.solve(mat, xty)
        w_raw = w_std / xs
        b_raw = ym - float(xm @ w_raw)
        weights[ai] = w_raw
        intercepts[ai] = b_raw
    return weights, intercepts


def fit_eval_ridge_all(
    h_train: np.ndarray,
    h_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    day_train: np.ndarray,
    day_valid: np.ndarray,
    feature_names: list[str],
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
    n_blocks: int = RIDGE_CV_BLOCKS,
    embargo: int = RIDGE_CV_EMBARGO_DAYS,
) -> list[dict[str, Any]]:
    """Fit independent Ridge probe per feature with chronological time-block CV for alpha."""
    n_features = y_train.shape[1]
    splits = make_time_block_splits(day_train, n_blocks=n_blocks, embargo=embargo)
    results: list[dict[str, Any]] = []

    # Precompute global centered Gram pieces per CV fold for features with NO missing values?
    # Even simpler and exact for arbitrary per-feature missingness: solve per feature in float64.
    # For N=490k, D=128, we can use BLAS on float32 -> float64 Gram or chunked float64;
    # let's compute exact per-feature Gram via fast BLAS float64 on masked rows (~0.15s/feature -> ~11s total!).
    for j in range(n_features):
        t0 = time.perf_counter()
        yj_tr = y_train[:, j]
        yj_va = y_valid[:, j]
        fin_tr = np.isfinite(yj_tr)

        cv_sse = np.zeros(len(alphas), dtype=np.float64)
        cv_count = 0
        for tr_idx, va_idx in splits:
            tr_ok = tr_idx[fin_tr[tr_idx]]
            va_ok = va_idx[fin_tr[va_idx]]
            if len(tr_ok) < h_train.shape[1] or len(va_ok) == 0:
                continue
            ws, bs = _solve_ridge_single(h_train[tr_ok], yj_tr[tr_ok], alphas)
            preds_cv = h_train[va_ok].astype(np.float64) @ ws.T + bs[None, :]
            diff = preds_cv - yj_tr[va_ok].astype(np.float64)[:, None]
            cv_sse += np.sum(diff * diff, axis=0)
            cv_count += len(va_ok)

        best_ai = int(np.argmin(cv_sse))
        best_alpha = float(alphas[best_ai])
        best_cv_mse = float(cv_sse[best_ai] / max(cv_count, 1))

        # Refit on all valid training rows with selected alpha
        tr_all_ok = np.flatnonzero(fin_tr)
        ws_full, bs_full = _solve_ridge_single(h_train[tr_all_ok], yj_tr[tr_all_ok], (best_alpha,))
        w_full = ws_full[0].astype(np.float32)
        b_full = float(bs_full[0])

        # Predict on validation in chunks to keep RAM flat
        pred_va = np.empty(len(h_valid), dtype=np.float32)
        for s in range(0, len(h_valid), 65536):
            e = min(s + 65536, len(h_valid))
            pred_va[s:e] = h_valid[s:e] @ w_full + b_full

        metrics = evaluate_predictions(yj_va, pred_va, day_valid)
        elapsed = time.perf_counter() - t0
        results.append(
            dict(
                feature=feature_names[j],
                feature_index=j,
                probe_model="ridge",
                selected_alpha=best_alpha,
                cv_mse=best_cv_mse,
                cv_rows=int(cv_count),
                train_valid_rows=int(len(tr_all_ok)),
                valid_eval_rows=metrics["n_valid"],
                val_r2=metrics["r2"],
                val_spearman_mean=metrics["spearman_mean"],
                val_spearman_std=metrics["spearman_std"],
                val_spearman_days=metrics["spearman_days"],
                seconds=elapsed,
            )
        )
    return results


class BatchedIndependentMLP(torch.nn.Module):
    """K completely independent 2-layer MLPs (in_dim -> hidden -> hidden -> 1).

    Zero weight sharing and zero cross-target gradient coupling across the K heads;
    mathematically identical to K separate nn.Sequential models with Kaiming-uniform init.
    """

    def __init__(self, k: int, in_dim: int, hidden: int = MLP_HIDDEN, seed: int = SEED):
        super().__init__()
        self.k = k
        self.in_dim = in_dim
        self.hidden = hidden
        gen = torch.Generator().manual_seed(seed)

        def init_linear(fan_in: int, fan_out: int) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
            bound = 1.0 / math.sqrt(fan_in)
            w = torch.empty((k, fan_in, fan_out), dtype=torch.float32)
            b = torch.empty((k, 1, fan_out), dtype=torch.float32)
            # Match nn.Linear default reset_parameters (kaiming_uniform_(a=sqrt(5)) == uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)))
            w.uniform_(-bound, bound, generator=gen)
            b.uniform_(-bound, bound, generator=gen)
            return torch.nn.Parameter(w), torch.nn.Parameter(b)

        self.w1, self.b1 = init_linear(in_dim, hidden)
        self.w2, self.b2 = init_linear(hidden, hidden)
        self.w3, self.b3 = init_linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, in_dim] -> returns [B, K]
        # Expand x as [K, B, in_dim] view (no copy!)
        xk = x.unsqueeze(0).expand(self.k, -1, -1)
        h = F.gelu(torch.bmm(xk, self.w1) + self.b1)
        h = F.gelu(torch.bmm(h, self.w2) + self.b2)
        out = torch.bmm(h, self.w3) + self.b3  # [K, B, 1]
        return out.squeeze(-1).transpose(0, 1)  # [B, K]


def fit_eval_mlp_all(
    h_train: np.ndarray,
    h_valid: np.ndarray,
    y_train: np.ndarray,
    y_valid: np.ndarray,
    day_valid: np.ndarray,
    feature_names: list[str],
    hidden: int = MLP_HIDDEN,
    epochs: int = MLP_EPOCHS,
    lr: float = MLP_LR,
    weight_decay: float = MLP_WEIGHT_DECAY,
    batch_size: int = MLP_BATCH_SIZE,
    group_size: int = 19,
    seed: int = SEED,
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], float]:
    """Train K=74 independent 2-layer MLPs (width 256, fixed 20 epochs, AdamW lr=1e-3).

    No early stopping on validation. Processes features in independent groups of `group_size`
    on GPU so VRAM stays well under 1.5 GB while running 10x+ faster than 74 Python loops.
    """
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Standardize input representation using training-only statistics
    mean = h_train.mean(axis=0, dtype=np.float64)
    std = h_train.std(axis=0, dtype=np.float64)
    std = np.where(std > 1e-8, std, 1.0)
    x_tr_gpu = torch.from_numpy(((h_train.astype(np.float64) - mean) / std).astype(np.float32)).to(dev)
    mean_t = torch.from_numpy(mean.astype(np.float32)).to(dev)
    std_t = torch.from_numpy(std.astype(np.float32)).to(dev)

    n_tr, in_dim = h_train.shape
    n_va = h_valid.shape[0]
    n_features = y_train.shape[1]
    results: list[dict[str, Any]] = []

    for g_start in range(0, n_features, group_size):
        g_end = min(g_start + group_size, n_features)
        k = g_end - g_start
        t_group = time.perf_counter()

        y_chunk_np = y_train[:, g_start:g_end]
        mask_np = np.isfinite(y_chunk_np)
        y_clean_np = np.where(mask_np, y_chunk_np, 0.0).astype(np.float32)

        y_tr_gpu = torch.from_numpy(y_clean_np).to(dev)
        m_tr_gpu = torch.from_numpy(mask_np.astype(np.float32)).to(dev)

        model = BatchedIndependentMLP(k=k, in_dim=in_dim, hidden=hidden, seed=seed + g_start).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        perm_gen = torch.Generator(device=dev).manual_seed(seed + 1000 + g_start)
        model.train()
        for _epoch in range(epochs):
            perm = torch.randperm(n_tr, generator=perm_gen, device=dev)
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                xb = x_tr_gpu.index_select(0, idx)
                yb = y_tr_gpu.index_select(0, idx)
                mb = m_tr_gpu.index_select(0, idx)
                pred = model(xb)  # [B, K]
                sq = (pred - yb).square() * mb
                denom = mb.sum(dim=0).clamp_min(1.0)
                # Sum of independent per-feature MSEs -> exact decoupled gradients per head k
                loss = (sq.sum(dim=0) / denom).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        # Inference on full 2024 validation set in chunks
        model.eval()
        pred_va_chunk = np.empty((n_va, k), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n_va, 32768):
                e = min(s + 32768, n_va)
                xb = (torch.from_numpy(h_valid[s:e]).to(dev) - mean_t) / std_t
                pred_va_chunk[s:e] = model(xb).cpu().numpy()

        group_secs = time.perf_counter() - t_group
        per_feat_secs = group_secs / k
        train_counts = mask_np.sum(axis=0)

        for local_j in range(k):
            j = g_start + local_j
            metrics = evaluate_predictions(y_valid[:, j], pred_va_chunk[:, local_j], day_valid)
            results.append(
                dict(
                    feature=feature_names[j],
                    feature_index=j,
                    probe_model="mlp_2x256",
                    epochs=epochs,
                    lr=lr,
                    width=hidden,
                    weight_decay=weight_decay,
                    batch_size=batch_size,
                    train_valid_rows=int(train_counts[local_j]),
                    valid_eval_rows=metrics["n_valid"],
                    val_r2=metrics["r2"],
                    val_spearman_mean=metrics["spearman_mean"],
                    val_spearman_std=metrics["spearman_std"],
                    val_spearman_days=metrics["spearman_days"],
                    seconds=per_feat_secs,
                )
            )

        del y_tr_gpu, m_tr_gpu, model, opt, pred_va_chunk
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    peak_vram_gib = (
        torch.cuda.max_memory_allocated(dev) / (2**30) if dev.type == "cuda" else 0.0
    )
    del x_tr_gpu, mean_t, std_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results, round(peak_vram_gib, 3)
