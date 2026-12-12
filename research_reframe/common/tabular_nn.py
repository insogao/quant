"""Shared GPU-resident daily tabular neural-network engine (`common/tabular_nn.py`).

Implements `L7_NNOPT_SYNTHESIS_v0.2.md` §3 engineering conventions:
- GPU-resident day-packed batches (FP16 feature storage on VRAM, zero CPU/DataLoader bottleneck).
- Pre-norm Residual MLP (LayerNorm + SiLU) with PLR periodic numeric embeddings (Gorishniy 2022).
- Batched multi-member TabM / BatchEnsemble forward pass (`K` members in one BF16 matmul).
- Per-day cross-sectional losses: `{pearson_ic, listnet}`, optional multi-task heads (`h1, h5, h10`).
- Fused AdamW, BF16 autocast with FP32 master weights, cosine LR + SWA over final 25% of epochs
  (no per-refit validation / early stopping).
- Built-in support for N3 continual warm-start + replay and N4 L2-SP fine-tuning.
- Integrates `common.resources.Monitor` for the `mean_gpu_utilization >= 70%` profiling gate.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .resources import Monitor, enforce_tree_limit, tree_rss_gib


@dataclass(frozen=True)
class TabularNNConfig:
    n_num_features: int = 95        # 89 stock features + 6 causal market-state scalars
    n_nan_features: int = 89        # 89 binary NaN indicators
    plr_freq: int = 4               # periodic embedding frequencies per numeric feature (compact PLR)
    plr_sigma: float = 0.25         # initial frequency std
    depth: int = 2                  # {2, 4} pre-norm residual blocks
    width: int = 256                # {256, 512}
    dropout: float = 0.15
    n_members: int = 1              # 1 for N1; 8 for N2/N3/N4 (TabM-style BatchEnsemble)
    multi_task: bool = False        # False -> h5 only; True -> (h1, h5, h10)
    loss_type: str = "pearson_ic"   # 'pearson_ic' or 'listnet'
    listnet_tau_y: float = 0.10
    listnet_tau_p: float = 1.0
    lr: float = 1.5e-3
    weight_decay: float = 1e-3
    epochs: int = 20
    days_per_batch: int = 8         # full trading days per step (8 days * ~4500 names ≈ 36k rows)
    micro_days: int | None = None   # optional exact grad-accum micro-batch size (e.g. 2 days -> 4x lower VRAM)
    swa_last_frac: float = 0.25
    l2_sp_lambda: float = 0.0       # >0 for N4 fine-tuning toward pretrained weights
    grad_clip: float = 1.0
    seed: int = 20261205
    amp_dtype: str = "bf16"         # 'bf16' (default) or 'fp16' (uses GradScaler on CUDA)
    # Optional head overrides (None -> legacy behaviour, bit-identical to pre-EXITLABEL runs):
    n_heads: int | None = None                       # legacy: 3 if multi_task else 1
    head_weights: tuple[float, ...] | None = None    # legacy: (0.25, 1.0, 0.25) if multi_task else (1.0,)
    primary_idx: int | None = None                   # legacy: 1 if multi_task else 0 (scored head)

    def resolved_amp_dtype(self) -> torch.dtype:
        k = str(self.amp_dtype).strip().lower()
        if k in ("bf16", "bfloat16"):
            return torch.bfloat16
        if k in ("fp16", "float16"):
            return torch.float16
        raise ValueError(f"Unsupported amp_dtype={self.amp_dtype!r}; expected 'bf16' or 'fp16'")

    def resolved_n_heads(self) -> int:
        return int(self.n_heads) if self.n_heads is not None else (3 if self.multi_task else 1)

    def resolved_head_weights(self) -> tuple[float, ...]:
        if self.head_weights is not None:
            assert len(self.head_weights) == self.resolved_n_heads(), 'head_weights length != n_heads'
            return tuple(float(w) for w in self.head_weights)
        return (0.25, 1.0, 0.25) if self.multi_task else (1.0,)

    def resolved_primary_idx(self) -> int:
        return int(self.primary_idx) if self.primary_idx is not None else (1 if self.multi_task else 0)


class BatchEnsembleLinear(nn.Module):
    """TabM / BatchEnsemble linear layer: runs `K` ensemble members in ONE fused matmul.

    Input:  `(..., K, d_in)`
    Output: `(..., K, d_out)`
    """

    def __init__(self, d_in: int, d_out: int, n_members: int = 1) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n_members = int(n_members)
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(n_members, d_out))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if n_members > 1:
            # TabM-style per-member multiplicative adapters R and S
            self.r = nn.Parameter(torch.ones(n_members, d_in))
            self.s = nn.Parameter(torch.ones(n_members, d_out))
            with torch.no_grad():
                self.r.normal_(1.0, 0.20)
                self.s.normal_(1.0, 0.10)
        else:
            self.register_parameter("r", None)
            self.register_parameter("s", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_members == 1:
            return F.linear(x, self.weight) + self.bias
        # x: (..., K, d_in)
        h = x * self.r
        h = F.linear(h, self.weight)
        return h * self.s + self.bias


class PLRPeriodicEmbedding(nn.Module):
    """Periodic numerical embeddings (Gorishniy et al., NeurIPS 2022) + NaN indicator concat.

    Projects shared PLR features `in_dim -> d_out` BEFORE expanding across `K` TabM members via
    per-member `(r_out, b_out)` adapters, preventing `(N, K, in_dim)` VRAM blowup on 8 GiB GPUs.
    """

    def __init__(self, n_num: int, n_nan: int, n_freq: int, sigma: float, d_out: int, n_members: int) -> None:
        super().__init__()
        self.n_num = int(n_num)
        self.n_freq = int(n_freq)
        self.n_members = int(n_members)
        self.freqs = nn.Parameter(torch.randn(n_num, n_freq) * float(sigma))
        in_dim = n_num * (2 * n_freq + 1) + n_nan  # [raw x, sin, cos, nan_flags]
        self.proj = nn.Linear(in_dim, d_out)
        if n_members > 1:
            self.r_out = nn.Parameter(torch.ones(n_members, d_out))
            self.b_out = nn.Parameter(torch.zeros(n_members, d_out))
            with torch.no_grad():
                self.r_out.normal_(1.0, 0.20)
        else:
            self.register_parameter("r_out", None)
            self.register_parameter("b_out", None)

    def forward(self, x_num: torch.Tensor, x_nan: torch.Tensor) -> torch.Tensor:
        # x_num: (N, n_num), x_nan: (N, n_nan) -> returns (N, K, d_out)
        ang = (2.0 * math.pi) * (x_num.unsqueeze(-1) * self.freqs.unsqueeze(0))  # (N, n_num, n_freq)
        per = torch.cat([x_num, torch.sin(ang).flatten(1), torch.cos(ang).flatten(1), x_nan], dim=-1)
        h = self.proj(per)  # (N, d_out)
        if self.n_members == 1:
            return F.silu(h).unsqueeze(1)
        return F.silu(h.unsqueeze(1) * self.r_out + self.b_out)  # (N, K, d_out)


class PreNormResBlock(nn.Module):
    """Pre-norm Residual MLP block (LayerNorm -> Linear -> SiLU -> Dropout -> Linear -> Dropout + Skip)."""

    def __init__(self, width: int, dropout: float, n_members: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(width)
        self.fc1 = BatchEnsembleLinear(width, width, n_members=n_members)
        self.fc2 = BatchEnsembleLinear(width, width, n_members=n_members)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class TabularResMLP(nn.Module):
    """Pre-norm Residual MLP with PLR embeddings, TabM multi-member heads, and optional multi-task."""

    def __init__(self, cfg: TabularNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = PLRPeriodicEmbedding(
            cfg.n_num_features, cfg.n_nan_features, cfg.plr_freq, cfg.plr_sigma, cfg.width, cfg.n_members
        )
        self.blocks = nn.ModuleList([PreNormResBlock(cfg.width, cfg.dropout, cfg.n_members) for _ in range(cfg.depth)])
        self.out_ln = nn.LayerNorm(cfg.width)
        n_heads = cfg.resolved_n_heads()
        self.head = BatchEnsembleLinear(cfg.width, n_heads, n_members=cfg.n_members)

    def forward_trunk(self, x_num: torch.Tensor, x_nan: torch.Tensor) -> torch.Tensor:
        h = self.embed(x_num, x_nan)  # (N, K, W)
        for blk in self.blocks:
            h = blk(h)
        return self.out_ln(h)

    def forward(self, x_num: torch.Tensor, x_nan: torch.Tensor) -> torch.Tensor:
        """Returns `(N, K, n_heads)` predictions."""
        h = self.forward_trunk(x_num, x_nan)
        return self.head(h)


class GPUDayPackedDataset:
    """Packs variable-size trading days into contiguous GPU (or pinned CPU streaming) tensors."""

    def __init__(
        self,
        x_num: np.ndarray,       # (N, C_num) float32/float16, finite (NaNs already filled with 0.0)
        x_nan: np.ndarray,       # (N, C_nan) float32/float16/uint8, 0/1 flags
        day_ids: np.ndarray,     # (N,) int32
        y_targets: np.ndarray,   # (N, 1 or 3) float32 (NaN allowed; masks loss only!)
        row_weights: np.ndarray | None = None,
        device: torch.device | str = "cuda",
        max_gpu_dataset_gib: float | None = None,
    ) -> None:
        self.device = torch.device(device)
        order = np.argsort(day_ids, kind="mergesort")
        d_ord = day_ids[order]
        splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(d_ord)]

        self.n_days = len(starts)
        self.day_ids_unique = d_ord[starts].astype(np.int32)
        self.day_starts = starts.astype(np.int64)
        self.day_ends = ends.astype(np.int64)
        self.day_lengths = (ends - starts).astype(np.int64)
        self.max_day_len = int(self.day_lengths.max()) if self.n_days > 0 else 0
        self.orig_order = order

        # Estimate dataset size: x_num in fp16 (on CUDA) + x_nan in uint8 (1 byte/flag)
        feat_dtype = np.float16 if self.device.type == "cuda" else np.float32
        est_bytes = int(x_num.shape[0]) * (int(x_num.shape[1]) * np.dtype(feat_dtype).itemsize + int(x_nan.shape[1]))
        self.dataset_gib = round(est_bytes / (1024**3), 3)
        use_cpu_pinned = (
            self.device.type == "cuda"
            and max_gpu_dataset_gib is not None
            and (est_bytes / (1024**3)) > float(max_gpu_dataset_gib)
        )
        self.storage_mode = "cpu_stream" if use_cpu_pinned else ("gpu" if self.device.type == "cuda" else "cpu")
        already_sorted = bool(len(day_ids) <= 1 or np.all(day_ids[:-1] <= day_ids[1:]))

        if already_sorted and x_num.dtype == feat_dtype and x_num.flags["C_CONTIGUOUS"]:
            t_xn = torch.from_numpy(x_num)
        elif x_num.dtype == feat_dtype:
            t_xn = torch.from_numpy(np.ascontiguousarray(x_num[order]))
        else:
            xn_ord = np.empty(x_num.shape, dtype=feat_dtype)
            for st in range(0, len(order), 262144):
                en = min(len(order), st + 262144)
                xn_ord[st:en] = x_num[order[st:en]].astype(feat_dtype, copy=False)
            t_xn = torch.from_numpy(xn_ord)
            del xn_ord
        self.x_num = t_xn if use_cpu_pinned else t_xn.to(self.device)
        del t_xn

        if already_sorted and x_nan.dtype == np.uint8 and x_nan.flags["C_CONTIGUOUS"]:
            t_xna = torch.from_numpy(x_nan)
        elif x_nan.dtype == np.uint8:
            t_xna = torch.from_numpy(np.ascontiguousarray(x_nan[order]))
        else:
            xna_ord = np.empty(x_nan.shape, dtype=np.uint8)
            for st in range(0, len(order), 262144):
                en = min(len(order), st + 262144)
                xna_ord[st:en] = (x_nan[order[st:en]] > 0.5).astype(np.uint8, copy=False)
            t_xna = torch.from_numpy(xna_ord)
            del xna_ord
        self.x_nan = t_xna if use_cpu_pinned else t_xna.to(self.device)
        del t_xna

        yt = np.ascontiguousarray(y_targets[order], dtype=np.float32)
        if yt.ndim == 1:
            yt = yt[:, None]
        self.y = torch.from_numpy(yt).to(self.device)
        self.y_valid = torch.isfinite(self.y)
        self.y = torch.nan_to_num(self.y, nan=0.0, posinf=0.0, neginf=0.0)

        if row_weights is not None:
            w_ord = row_weights[order].astype(np.float64)
            dw = np.array([float(np.mean(w_ord[st:en])) for st, en in zip(starts, ends)], dtype=np.float32)
            dw = dw / max(float(np.mean(dw)), 1e-12)
        else:
            dw = np.ones(self.n_days, dtype=np.float32)
        self.day_weights = torch.from_numpy(dw).to(self.device)


def compute_day_cross_sectional_loss(
    preds: torch.Tensor,         # (N_batch, K, H)
    y: torch.Tensor,             # (N_batch, H)
    y_valid: torch.Tensor,       # (N_batch, H) bool
    day_slices: list[tuple[int, int]],
    day_weights: torch.Tensor,   # (B_days,)
    *,
    loss_type: str = "pearson_ic",
    multi_task: bool = False,
    tau_y: float = 0.10,
    tau_p: float = 1.0,
    head_weights: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Exact per-day cross-sectional Pearson-IC or ListNet loss across `K` members (and multi-task heads)."""
    preds_f = preds.float()
    if head_weights is None:
        head_weights = (0.25, 1.0, 0.25) if multi_task else (1.0,)
    n_heads = preds_f.shape[-1]

    # Vectorized padding to (B_days, S_max, ...) for fast GPU reduction without per-day Python overhead
    B = len(day_slices)
    lens = [en - st for st, en in day_slices]
    S_max = max(lens)
    K = preds_f.shape[1]
    dev = preds_f.device

    p_pad = torch.zeros((B, S_max, K, n_heads), device=dev, dtype=torch.float32)
    y_pad = torch.zeros((B, S_max, n_heads), device=dev, dtype=torch.float32)
    m_pad = torch.zeros((B, S_max, n_heads), device=dev, dtype=torch.bool)

    for b, (st, en) in enumerate(day_slices):
        L = en - st
        p_pad[b, :L] = preds_f[st:en]
        y_pad[b, :L] = y[st:en]
        m_pad[b, :L] = y_valid[st:en]

    total_loss = torch.zeros((), device=dev, dtype=torch.float32)
    dw = day_weights.view(B, 1)  # (B, 1)

    for h_i in range(n_heads):
        hw = head_weights[h_i]
        ph = p_pad[:, :, :, h_i]               # (B, S, K)
        yh = y_pad[:, :, h_i].unsqueeze(-1)    # (B, S, 1)
        mh = m_pad[:, :, h_i].unsqueeze(-1)    # (B, S, 1)
        cnt = mh.sum(dim=1).clamp_min(1.0)     # (B, 1)
        day_ok = (mh.sum(dim=1) >= 10).float() # (B, 1)

        if loss_type == "pearson_ic":
            mf = mh.float()
            p_mean = (ph * mf).sum(dim=1, keepdim=True) / cnt.unsqueeze(1)
            y_mean = (yh * mf).sum(dim=1, keepdim=True) / cnt.unsqueeze(1)
            pc = (ph - p_mean) * mf
            yc = (yh - y_mean) * mf
            num = (pc * yc).sum(dim=1)                                              # (B, K)
            den = (pc.square().sum(dim=1) * yc.square().sum(dim=1)).clamp_min(1e-12).sqrt()
            ic = num / den                                                          # (B, K)
            day_loss = (1.0 - ic) * day_ok * dw
            denom_w = (day_ok * dw).sum().clamp_min(1e-6) * float(K)
            total_loss = total_loss + hw * (day_loss.sum() / denom_w)
        elif loss_type == "z_mse":
            # Per-day cross-sectionally z-scored label MSE (V1-CONVERGE §3 descriptive arm)
            mf = mh.float()
            y_mean = (yh * mf).sum(dim=1, keepdim=True) / cnt.unsqueeze(1)
            yc = (yh - y_mean) * mf
            y_std = (yc.square().sum(dim=1, keepdim=True) / cnt.unsqueeze(1)).clamp_min(1e-12).sqrt()
            y_z = yc / y_std                                                    # (B, S, 1)
            mse_day = ((ph - y_z).square() * mf).sum(dim=1) / cnt               # (B, K)
            day_loss = mse_day * day_ok * dw
            denom_w = (day_ok * dw).sum().clamp_min(1e-6) * float(K)
            total_loss = total_loss + hw * (day_loss.sum() / denom_w)
        elif loss_type == "listnet":
            # Masked softmax over valid stocks per day
            neg_inf = torch.tensor(-1e9, device=dev, dtype=torch.float32)
            y_scaled = torch.where(mh, yh / tau_y, neg_inf)
            p_scaled = torch.where(mh.expand_as(ph), ph / tau_p, neg_inf)
            q_prob = F.softmax(y_scaled, dim=1)                 # (B, S, 1)
            log_p = F.log_softmax(p_scaled, dim=1)              # (B, S, K)
            ce = -(q_prob * log_p * mh.float()).sum(dim=1)      # (B, K)
            day_loss = ce * day_ok * dw
            denom_w = (day_ok * dw).sum().clamp_min(1e-6) * float(K)
            total_loss = total_loss + hw * (day_loss.sum() / denom_w)
        else:
            raise ValueError(f"Unknown loss_type={loss_type!r}")

    return total_loss


def prepare_nn_inputs(
    x_feat: np.ndarray,                   # (N, C_feat) float32 (arbitrary feature count, e.g. 89 or 107)
    x_mkt: np.ndarray | None = None,      # optional (N, C_mkt) float32 causal market state; None -> 0 scalars
    *,
    num_mean: np.ndarray | None = None,
    num_std: np.ndarray | None = None,
    fit_stats: bool = False,
    out_dtype: Any = np.float32,
    nan_dtype: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble `(x_num [N, C_feat + C_mkt], x_nan [N, C_feat], mean, std)` with strictly train-fitted scaling."""
    n_rows, c_feat = x_feat.shape
    c_mkt = 0 if x_mkt is None else int(x_mkt.shape[1])
    c_tot = c_feat + c_mkt
    eff_nan_dtype = out_dtype if nan_dtype is None else nan_dtype
    if fit_stats or num_mean is None or num_std is None:
        # Chunked exact finite mean/std (zero full-size float32 temp copy!)
        cnt = np.zeros(c_tot, dtype=np.float64)
        s1 = np.zeros(c_tot, dtype=np.float64)
        s2 = np.zeros(c_tot, dtype=np.float64)
        for st in range(0, n_rows, 262144):
            en = min(n_rows, st + 262144)
            xf = np.asarray(x_feat[st:en], dtype=np.float32)
            blocks: list[tuple[int, np.ndarray]] = [(0, xf)]
            if c_mkt > 0 and x_mkt is not None:
                blocks.append((c_feat, np.asarray(x_mkt[st:en], dtype=np.float32)))
            for off, blk in blocks:
                fin = np.isfinite(blk)
                val = np.where(fin, blk, 0.0).astype(np.float64)
                c_end = off + blk.shape[1]
                cnt[off:c_end] += fin.sum(axis=0)
                s1[off:c_end] += val.sum(axis=0)
                s2[off:c_end] += (val * val).sum(axis=0)
        safe_cnt = np.maximum(cnt, 1.0)
        mu64 = np.where(cnt > 0, s1 / safe_cnt, 0.0)
        var64 = np.where(cnt > 0, np.maximum(s2 / safe_cnt - mu64 * mu64, 0.0), 1.0)
        mu = mu64.astype(np.float32)
        sd = np.sqrt(var64).astype(np.float32)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0).astype(np.float32)
    else:
        mu, sd = num_mean, num_std

    x_num = np.empty((n_rows, c_tot), dtype=out_dtype)
    nan_flags = np.empty((n_rows, c_feat), dtype=eff_nan_dtype)
    for st in range(0, n_rows, 262144):
        en = min(n_rows, st + 262144)
        xf = np.asarray(x_feat[st:en], dtype=np.float32)
        fin_f = np.isfinite(xf)
        nan_flags[st:en] = (~fin_f).astype(eff_nan_dtype)
        zf = np.where(fin_f, (xf - mu[:c_feat]) / sd[:c_feat], 0.0)
        np.clip(zf, -5.0, 5.0, out=zf)
        x_num[st:en, :c_feat] = zf.astype(out_dtype, copy=False)
        if c_mkt > 0 and x_mkt is not None:
            xm = np.asarray(x_mkt[st:en], dtype=np.float32)
            fin_m = np.isfinite(xm)
            zm = np.where(fin_m, (xm - mu[c_feat:]) / sd[c_feat:], 0.0)
            np.clip(zm, -5.0, 5.0, out=zm)
            x_num[st:en, c_feat:] = zm.astype(out_dtype, copy=False)
    return x_num, nan_flags, mu, sd


def _gather_day_batch(
    ds: GPUDayPackedDataset,
    batch_day_indices: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]], torch.Tensor]:
    """Gather a batch of trading days on GPU (supports both GPU-resident and pinned-CPU streaming)."""
    on_cpu = ds.x_num.device.type == "cpu" and ds.device.type == "cuda"
    if len(batch_day_indices) == 1:
        di = int(batch_day_indices[0])
        st, en = int(ds.day_starts[di]), int(ds.day_ends[di])
        dw = ds.day_weights[di : di + 1]
        xn = ds.x_num[st:en]
        xna = ds.x_nan[st:en]
        if on_cpu:
            xn = xn.to(ds.device, non_blocking=True)
            xna = xna.to(ds.device, non_blocking=True)
        return xn, xna.to(xn.dtype), ds.y[st:en], ds.y_valid[st:en], [(0, en - st)], dw

    idx_dev = ds.x_num.device
    idx_parts = []
    slices: list[tuple[int, int]] = []
    cur = 0
    for di in batch_day_indices:
        st, en = int(ds.day_starts[di]), int(ds.day_ends[di])
        L = en - st
        idx_parts.append(torch.arange(st, en, device=idx_dev, dtype=torch.long))
        slices.append((cur, cur + L))
        cur += L
    flat_idx = torch.cat(idx_parts, dim=0)
    xn = ds.x_num[flat_idx]
    xna = ds.x_nan[flat_idx]
    if on_cpu:
        xn = xn.to(ds.device, non_blocking=True)
        xna = xna.to(ds.device, non_blocking=True)
        flat_idx_gpu = flat_idx.to(ds.device, non_blocking=True)
    else:
        flat_idx_gpu = flat_idx
    dw = ds.day_weights[torch.as_tensor(batch_day_indices, device=ds.device, dtype=torch.long)]
    return xn, xna.to(xn.dtype), ds.y[flat_idx_gpu], ds.y_valid[flat_idx_gpu], slices, dw


def train_tabular_nn(
    ds_train: GPUDayPackedDataset,
    cfg: TabularNNConfig,
    *,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    pretrained_ref_state: dict[str, torch.Tensor] | None = None,
    n_steps_override: int | None = None,
    new_day_indices: np.ndarray | None = None,
    new_replay_ratio: float | None = None,
    monitor_stage: str | None = None,
) -> tuple[TabularResMLP, dict[str, Any]]:
    """Train `TabularResMLP` on GPU with BF16 autocast, FP32 master weights, fused AdamW, cosine LR,
    and SWA averaging over the final 25% of epochs/steps."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = ds_train.device
    model = TabularResMLP(cfg).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=True)

    # Frozen pretrained reference weights on GPU for N4 L2-SP regularization
    ref_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    if pretrained_ref_state is not None and cfg.l2_sp_lambda > 0.0:
        for name, p in model.named_parameters():
            if name in pretrained_ref_state and p.requires_grad:
                ref_params.append((p, pretrained_ref_state[name].to(device=device, dtype=torch.float32).detach()))

    use_fused = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=use_fused)

    b_days = max(1, min(cfg.days_per_batch, ds_train.n_days))
    if n_steps_override is not None:
        total_steps = int(n_steps_override)
    else:
        steps_per_epoch = max(1, math.ceil(ds_train.n_days / b_days))
        total_steps = cfg.epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.05 * cfg.lr)
    swa_start_step = int(round((1.0 - cfg.swa_last_frac) * total_steps))
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    rng = np.random.default_rng(cfg.seed)
    use_amp = device.type == "cuda"
    amp_dtype = cfg.resolved_amp_dtype()
    use_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    mon = Monitor() if monitor_stage is not None else None
    if mon is not None:
        mon.__enter__()
    t0 = time.perf_counter()

    model.train()
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    step = 0

    try:
        if n_steps_override is not None and new_day_indices is not None and new_replay_ratio is not None:
            # N3 Continual warm-start replay mode: sample fixed ratio of newest-week days + window replay days
            all_days = np.arange(ds_train.n_days, dtype=np.int64)
            new_days = np.asarray(new_day_indices, dtype=np.int64)
            replay_days = np.setdiff1d(all_days, new_days)
            if len(replay_days) == 0:
                replay_days = all_days
            n_new_b = max(1, int(round(b_days * new_replay_ratio)))
            n_rep_b = max(0, b_days - n_new_b)

            for step in range(total_steps):
                sel_new = rng.choice(new_days, size=min(n_new_b, len(new_days)), replace=(len(new_days) < n_new_b))
                if n_rep_b > 0:
                    sel_rep = rng.choice(replay_days, size=n_rep_b, replace=(len(replay_days) < n_rep_b))
                    batch_d = np.concatenate([sel_new, sel_rep])
                else:
                    batch_d = sel_new

                xn, xna, yb, yv, sl, dw = _gather_day_batch(ds_train, batch_d)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    preds = model(xn, xna)
                    loss = compute_day_cross_sectional_loss(
                        preds, yb, yv, sl, dw,
                        loss_type=cfg.loss_type, multi_task=cfg.multi_task,
                        tau_y=cfg.listnet_tau_y, tau_p=cfg.listnet_tau_p,
                        head_weights=cfg.resolved_head_weights(),
                    )
                scaler.scale(loss).backward()
                if cfg.grad_clip > 0.0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                loss_acc = loss_acc + loss.detach()

                if step >= swa_start_step:
                    with torch.no_grad():
                        if swa_state is None:
                            swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                            swa_count = 1
                        else:
                            swa_count += 1
                            inv_c = 1.0 / float(swa_count)
                            for k, v in model.state_dict().items():
                                swa_state[k].mul_(1.0 - inv_c).add_(v.detach().float(), alpha=inv_c)
        else:
            # Standard full-window epochs (no early stopping; cosine LR + SWA last 25%)
            eff_micro = int(cfg.micro_days) if (cfg.micro_days is not None and cfg.micro_days > 0) else b_days
            for ep in range(cfg.epochs):
                perm = rng.permutation(ds_train.n_days)
                for s0 in range(0, ds_train.n_days, b_days):
                    batch_d = perm[s0 : s0 + b_days]
                    opt.zero_grad(set_to_none=True)
                    if eff_micro >= len(batch_d):
                        xn, xna, yb, yv, sl, dw = _gather_day_batch(ds_train, batch_d)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            preds = model(xn, xna)
                            loss = compute_day_cross_sectional_loss(
                                preds, yb, yv, sl, dw,
                                loss_type=cfg.loss_type, multi_task=cfg.multi_task,
                                tau_y=cfg.listnet_tau_y, tau_p=cfg.listnet_tau_p,
                                head_weights=cfg.resolved_head_weights(),
                            )
                            if ref_params:
                                l2sp = torch.zeros((), device=device, dtype=torch.float32)
                                for p, p_ref in ref_params:
                                    l2sp = l2sp + (p.float() - p_ref).square().sum()
                                loss = loss + (0.5 * cfg.l2_sp_lambda) * l2sp
                        scaler.scale(loss).backward()
                        step_loss_det = loss.detach()
                    else:
                        # Exact gradient accumulation over micro-batches of `eff_micro` days
                        dw_full = ds_train.day_weights[torch.as_tensor(batch_d, device=device, dtype=torch.long)]
                        dw_total = dw_full.sum().clamp_min(1e-6)
                        step_loss_det = torch.zeros((), device=device, dtype=torch.float32)
                        for m0 in range(0, len(batch_d), eff_micro):
                            mb_d = batch_d[m0 : m0 + eff_micro]
                            xn, xna, yb, yv, sl, dw = _gather_day_batch(ds_train, mb_d)
                            scale = dw.sum() / dw_total
                            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                                preds = model(xn, xna)
                                mb_loss = compute_day_cross_sectional_loss(
                                    preds, yb, yv, sl, dw,
                                    loss_type=cfg.loss_type, multi_task=cfg.multi_task,
                                    tau_y=cfg.listnet_tau_y, tau_p=cfg.listnet_tau_p,
                                    head_weights=cfg.resolved_head_weights(),
                                )
                                weighted_mb = mb_loss * scale
                            scaler.scale(weighted_mb).backward()
                            step_loss_det = step_loss_det + weighted_mb.detach()
                        if ref_params:
                            l2sp = torch.zeros((), device=device, dtype=torch.float32)
                            for p, p_ref in ref_params:
                                l2sp = l2sp + (p.float() - p_ref).square().sum()
                            reg_loss = (0.5 * cfg.l2_sp_lambda) * l2sp
                            scaler.scale(reg_loss).backward()
                            step_loss_det = step_loss_det + reg_loss.detach()
                    if cfg.grad_clip > 0.0:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                    scheduler.step()
                    loss_acc = loss_acc + step_loss_det
                    step += 1

                # Update SWA once per epoch during the last 25% of epochs
                if ep >= int(math.floor((1.0 - cfg.swa_last_frac) * cfg.epochs)):
                    with torch.no_grad():
                        if swa_state is None:
                            swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                            swa_count = 1
                        else:
                            swa_count += 1
                            inv_c = 1.0 / float(swa_count)
                            for k, v in model.state_dict().items():
                                swa_state[k].mul_(1.0 - inv_c).add_(v.detach().float(), alpha=inv_c)

        if swa_state is not None:
            model.load_state_dict(swa_state, strict=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
    finally:
        if mon is not None:
            mon.__exit__(None, None, None)

    elapsed = time.perf_counter() - t0
    mon_stats = mon.result() if mon is not None else None
    peak_alloc = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    del opt, scheduler, swa_state, ref_params
    enforce_tree_limit()

    info: dict[str, Any] = {
        "steps": int(step),
        "swa_count": int(swa_count),
        "mean_loss": float(loss_acc.item() / max(step, 1)),
        "elapsed_sec": round(elapsed, 3),
        "sec_per_epoch": round(elapsed / max(cfg.epochs, 1), 3),
        "peak_vram_alloc_gib": peak_alloc,
        "peak_vram_reserved_gib": peak_res,
        "rss_gib": round(tree_rss_gib(), 2),
        "monitor": mon_stats,
    }
    return model, info


@torch.no_grad()
def predict_tabular_nn(
    model: TabularResMLP,
    x_num: np.ndarray,
    x_nan: np.ndarray,
    *,
    batch_rows: int = 8192,
    device: torch.device | str = "cuda",
) -> np.ndarray:
    """Predict `hold_resid5` head (averaged across `K` TabM members) in BF16."""
    model.eval()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    N = len(x_num)
    out = np.empty(N, dtype=np.float32)
    h5_idx = model.cfg.resolved_primary_idx()

    feat_dtype = np.float16 if use_amp else np.float32
    amp_dtype = model.cfg.resolved_amp_dtype()
    for st in range(0, N, batch_rows):
        en = min(N, st + batch_rows)
        xn = torch.from_numpy(np.ascontiguousarray(x_num[st:en], dtype=feat_dtype)).to(dev, non_blocking=True)
        xna = torch.from_numpy(np.ascontiguousarray(x_nan[st:en], dtype=feat_dtype)).to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            p = model(xn, xna)[:, :, h5_idx].mean(dim=1)  # average over K members -> (batch,)
        out[st:en] = p.float().cpu().numpy()
    return out


@torch.no_grad()
def predict_tabular_nn_heads(
    model: TabularResMLP,
    x_num: np.ndarray,
    x_nan: np.ndarray,
    *,
    batch_rows: int = 8192,
    device: torch.device | str = "cuda",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> np.ndarray:
    """Predict ALL heads `(N, n_heads)` (each averaged across `K` TabM members)."""
    model.eval()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    N = len(x_num)
    H = model.cfg.resolved_n_heads()
    out = np.empty((N, H), dtype=np.float32)
    feat_dtype = np.float16 if use_amp else np.float32
    for st in range(0, N, batch_rows):
        en = min(N, st + batch_rows)
        xn = torch.from_numpy(np.ascontiguousarray(x_num[st:en], dtype=feat_dtype)).to(dev, non_blocking=True)
        xna = torch.from_numpy(np.ascontiguousarray(x_nan[st:en], dtype=feat_dtype)).to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            p = model(xn, xna).mean(dim=1)  # (batch, H)
        out[st:en] = p.float().cpu().numpy()
    return out
