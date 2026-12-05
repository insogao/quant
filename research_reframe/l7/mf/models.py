"""Module MF (`l7/mf`) factorized PyTorch models & GPU training engine (`engineering_v2` conventions).

Control ladder (`PREREG_v2.md` Option A — total parameter count matched within ±10% by trunk width):
- `MF-own`:      F_own (32) + D_desc (14) + G_mkt (8) -> 54 dims (unchanged)
- `MF-lat`:      MF-own + F_lat (12) -> 66 dims (unchanged; own lagged response, zero other-group inputs)
- `MF-owngroup`: MF-lat + G_sw[sw_idx] (16) + F_cl (16) -> 98 dims (unchanged)
- `MF-full`:     Gated residual cross-stock branch on top of MF-lat trunk:
                 `y = f_lat(own, lat) + g * h(Dropout_0.3(G_pca), d_i)`
                 with `g = 0` and last layer of `h_mlp` zero-initialized (starts identically at MF-lat),
                 10x weight decay on `g`, `h_mlp`, and rank-4 bilinear `U, V`, cross-stock params <= 4,000.
- `Placebo`:     identical to MF-full, fed G_placebo PCA (liquidity-matched random leaders).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from research_reframe.l7.mf.data_build import (
    D_DESC_DIM,
    F_CL_DIM,
    F_LAT_DIM,
    F_OWN_DIM,
    G_MKT_DIM,
    G_SW_PER_DIM,
)

RUNGS: tuple[str, ...] = ("MF-own", "MF-lat", "MF-owngroup", "MF-full", "Placebo")
PCA_DIM: int = 20
BILINEAR_RANK: int = 4
CROSS_HIDDEN: int = 64
CROSS_INPUT_DROPOUT: float = 0.30
CROSS_WD_MULT: float = 10.0

# Input dimensions per trunk
IN_DIM_OWN = F_OWN_DIM + D_DESC_DIM + G_MKT_DIM                           # 54
IN_DIM_LAT = IN_DIM_OWN + F_LAT_DIM                                        # 66
IN_DIM_OWNGROUP = IN_DIM_LAT + G_SW_PER_DIM + F_CL_DIM                    # 98

# Trunk hidden widths chosen so ALL 5 rungs sit within ±2% (~57.9k..59.0k params, well inside ±10%)
RUNG_WIDTHS: dict[str, int] = {
    "MF-own": 212,
    "MF-lat": 208,
    "MF-owngroup": 196,
    "MF-full": 202,
    "Placebo": 202,
}


class FactorizedMFNet(nn.Module):
    """Feedforward MLP with Option A gated residual cross-stock branch (`y = f_lat + g * h(G_pca, d_i)`)."""

    def __init__(
        self,
        rung: str,
        *,
        pca_dim: int = PCA_DIM,
        bilinear_rank: int = BILINEAR_RANK,
        dropout: float = 0.15,
        cross_dropout: float = CROSS_INPUT_DROPOUT,
    ) -> None:
        super().__init__()
        assert rung in RUNGS, f"Unknown rung={rung!r}"
        self.rung = rung
        self.pca_dim = pca_dim
        self.bilinear_rank = bilinear_rank
        self.has_cross_stock = rung in ("MF-full", "Placebo")

        w = RUNG_WIDTHS[rung]
        if rung == "MF-own":
            in_d = IN_DIM_OWN
        elif rung in ("MF-lat", "MF-full", "Placebo"):
            # MF-full / Placebo trunk is f_lat(own, lat)
            in_d = IN_DIM_LAT
        else:
            in_d = IN_DIM_OWNGROUP

        self.in_dim = in_d
        self.hidden_width = w
        self.net = nn.Sequential(
            nn.Linear(in_d, w),
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(w, w),
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(w, 1),
        )

        # Option A: gated residual cross-stock branch g * h(Dropout_0.3(G_pca), d_i)
        if self.has_cross_stock:
            self.cross_in_drop = nn.Dropout(cross_dropout)
            self.cross_h = nn.Sequential(
                nn.Linear(pca_dim + D_DESC_DIM, CROSS_HIDDEN),
                nn.LayerNorm(CROSS_HIDDEN),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(CROSS_HIDDEN, 1),
            )
            # Zero-initialize last layer of h AND scalar gate g so step 0 == exact MF-lat!
            nn.init.zeros_(self.cross_h[-1].weight)
            nn.init.zeros_(self.cross_h[-1].bias)
            # Low-rank bilinear d_i^T (U V^T) g_p (rank <= 4; small non-zero init breaks g=0 saddle on step 1)
            self.bilin_u = nn.Linear(D_DESC_DIM, bilinear_rank, bias=False)
            self.bilin_v = nn.Linear(pca_dim, bilinear_rank, bias=False)
            nn.init.normal_(self.bilin_u.weight, mean=0.0, std=0.05)
            nn.init.normal_(self.bilin_v.weight, mean=0.0, std=0.05)
            self.cross_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.cross_in_drop = None
            self.cross_h = None
            self.bilin_u = None
            self.bilin_v = None
            self.cross_gate = None

    def trunk_parameters(self) -> list[nn.Parameter]:
        return list(self.net.parameters())

    def cross_stock_parameters(self) -> list[nn.Parameter]:
        if not self.has_cross_stock:
            return []
        assert self.cross_h is not None and self.bilin_u is not None and self.bilin_v is not None and self.cross_gate is not None
        return [
            *self.cross_h.parameters(),
            *self.bilin_u.parameters(),
            *self.bilin_v.parameters(),
            self.cross_gate,
        ]

    def param_groups(self, base_wd: float = 1e-3, cross_wd_mult: float = CROSS_WD_MULT) -> list[dict[str, Any]]:
        """Return optimizer parameter groups applying `10x` weight decay on `h`, `W`, and `g`."""
        groups: list[dict[str, Any]] = [{"params": self.trunk_parameters(), "weight_decay": float(base_wd)}]
        cs = self.cross_stock_parameters()
        if cs:
            groups.append({"params": cs, "weight_decay": float(base_wd * cross_wd_mult)})
        return groups

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def cross_stock_param_count(self) -> int:
        """Exact parameter count strictly belonging to the cross-stock pathway (must be <= 4,000)."""
        return sum(p.numel() for p in self.cross_stock_parameters())

    def forward(
        self,
        f_own: torch.Tensor,
        f_desc: torch.Tensor,
        f_lat: torch.Tensor | None,
        f_cl: torch.Tensor | None,
        g_mkt: torch.Tensor,
        g_own_sw: torch.Tensor | None,
        g_pca: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.rung == "MF-own":
            x = torch.cat([f_own, f_desc, g_mkt], dim=-1)
            return self.net(x).squeeze(-1)
        if self.rung == "MF-lat":
            assert f_lat is not None
            x = torch.cat([f_own, f_desc, g_mkt, f_lat], dim=-1)
            return self.net(x).squeeze(-1)
        if self.rung == "MF-owngroup":
            assert f_lat is not None and g_own_sw is not None and f_cl is not None
            x = torch.cat([f_own, f_desc, g_mkt, f_lat, g_own_sw, f_cl], dim=-1)
            return self.net(x).squeeze(-1)

        # MF-full / Placebo: y = f_lat(own, lat) + g * h(Dropout_0.3(G_pca), d_i)
        assert f_lat is not None and g_pca is not None
        assert self.cross_in_drop is not None and self.cross_h is not None
        assert self.bilin_u is not None and self.bilin_v is not None and self.cross_gate is not None
        x_lat = torch.cat([f_own, f_desc, g_mkt, f_lat], dim=-1)
        y_lat = self.net(x_lat).squeeze(-1)

        g_p = self.cross_in_drop(g_pca)
        h_mlp = self.cross_h(torch.cat([g_p, f_desc], dim=-1)).squeeze(-1)
        h_bilin = (self.bilin_u(f_desc) * self.bilin_v(g_p)).sum(dim=-1)
        return y_lat + self.cross_gate * (h_mlp + h_bilin)


def fit_train_fold_group_pca(
    G_sw_flat: np.ndarray,
    G_liqq: np.ndarray,
    train_dtau_mask: np.ndarray,
    *,
    n_components: int = PCA_DIM,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit PCA (`<= 20` dims) STRICTLY on training-fold `(day, tau)` rows only (Amendment v0.2a #1)."""
    raw = np.hstack([G_sw_flat.reshape(len(G_sw_flat), -1), G_liqq]).astype(np.float64)
    X_tr = raw[train_dtau_mask]
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)

    Z_tr = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    Z_all = np.clip((raw - mu) / sd, -6.0, 6.0)

    _, s_vals, vt = np.linalg.svd(Z_tr, full_matrices=False)
    k = min(n_components, vt.shape[0])
    proj = (Z_all @ vt[:k].T).astype(np.float32)
    p_tr = proj[train_dtau_mask]
    p_sd = np.maximum(p_tr.std(axis=0, ddof=1, keepdims=True), 1e-6)
    proj = np.clip(proj / p_sd, -6.0, 6.0).astype(np.float32)
    if k < n_components:
        pad = np.zeros((len(proj), n_components - k), dtype=np.float32)
        proj = np.hstack([proj, pad])

    var_tot = float(np.sum(s_vals**2))
    var_exp = float(np.sum(s_vals[:k] ** 2) / max(var_tot, 1e-12))
    return proj, {
        "n_train_dtau": int(np.sum(train_dtau_mask)),
        "raw_dim": int(raw.shape[1]),
        "pca_dim": int(n_components),
        "explained_var_ratio": var_exp,
    }


class GPUGroupTable:
    """Factorized group tables kept 100% resident on GPU (`~25 MB` VRAM)."""

    def __init__(
        self,
        G_mkt: np.ndarray,
        G_sw: np.ndarray,
        G_pca: np.ndarray,
        device: torch.device,
    ) -> None:
        self.device = device
        self.g_mkt = torch.from_numpy(np.ascontiguousarray(G_mkt, dtype=np.float32)).to(device)
        self.g_sw = torch.from_numpy(np.ascontiguousarray(G_sw, dtype=np.float32)).to(device)
        self.g_pca = torch.from_numpy(np.ascontiguousarray(G_pca, dtype=np.float32)).to(device)

    def lookup(
        self,
        dtau_idx: torch.Tensor,
        sw_idx: torch.Tensor,
        *,
        swap_dtau_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_m = self.g_mkt.index_select(0, dtau_idx)
        g_s = self.g_sw[dtau_idx, sw_idx]
        p_idx = swap_dtau_idx if swap_dtau_idx is not None else dtau_idx
        g_p = self.g_pca.index_select(0, p_idx)
        return g_m, g_s, g_p


def train_one_epoch_gpu(
    model: FactorizedMFNet,
    optimizer: torch.optim.Optimizer,
    arrays: dict[str, np.ndarray],
    row_indices: np.ndarray,
    gpu_tbl: GPUGroupTable,
    *,
    batch_size: int = 8192,
    use_bf16: bool = True,
    rng: np.random.Generator,
    diagnostic: bool = False,
) -> dict[str, Any]:
    """One epoch following `engineering_v2` engine conventions (bf16 autocast, finite loss assert,
    grad clip foreach=True, phase timings)."""
    device = gpu_tbl.device
    cuda = device.type == "cuda"
    model.train()
    perm = rng.permutation(len(row_indices))
    order = row_indices[perm]

    phases = {"data_wait": 0.0, "host_to_device": 0.0, "forward": 0.0, "backward": 0.0, "optimizer": 0.0}
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    n_steps = 0
    n_samples = 0

    def _sync() -> None:
        if diagnostic and cuda:
            torch.cuda.synchronize()

    t_ep = time.perf_counter()
    f_own_a = arrays["f_own"]
    f_desc_a = arrays["f_desc"]
    f_lat_a = arrays["f_lat"]
    f_cl_a = arrays["f_cl"]
    y_a = arrays["y_rg"]
    dtau_a = arrays["dtau_idx"]
    sw_a = arrays["sw_idx"]

    need_lat = model.rung != "MF-own"
    need_cl = model.rung == "MF-owngroup"

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        if len(b_idx) < 32:
            continue

        _sync(); t1 = time.perf_counter()
        bo = np.ascontiguousarray(f_own_a[b_idx])
        bd = np.ascontiguousarray(f_desc_a[b_idx])
        bl = np.ascontiguousarray(f_lat_a[b_idx]) if need_lat else None
        bc = np.ascontiguousarray(f_cl_a[b_idx]) if need_cl else None
        by = np.ascontiguousarray(y_a[b_idx], dtype=np.float32)
        bt = np.ascontiguousarray(dtau_a[b_idx], dtype=np.int64)
        bs = np.ascontiguousarray(sw_a[b_idx], dtype=np.int64)
        _sync(); phases["data_wait"] += time.perf_counter() - t1

        t2 = time.perf_counter()
        t_own = torch.from_numpy(bo).to(device, dtype=torch.float32, non_blocking=True)
        t_desc = torch.from_numpy(bd).to(device, dtype=torch.float32, non_blocking=True)
        t_lat = torch.from_numpy(bl).to(device, dtype=torch.float32, non_blocking=True) if bl is not None else None
        t_cl = torch.from_numpy(bc).to(device, dtype=torch.float32, non_blocking=True) if bc is not None else None
        t_y = torch.from_numpy(by).to(device, non_blocking=True)
        t_dtau = torch.from_numpy(bt).to(device, non_blocking=True)
        t_sw = torch.from_numpy(bs).to(device, non_blocking=True)
        _sync(); phases["host_to_device"] += time.perf_counter() - t2

        t3 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        g_m, g_s, g_p = gpu_tbl.lookup(t_dtau, t_sw)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(cuda and use_bf16)):
            pred = model(t_own, t_desc, t_lat, t_cl, g_m, g_s, g_p)
            loss = (pred.float() - t_y).square().mean()
        torch._assert_async(torch.isfinite(loss), "Non-finite MF training loss")
        _sync(); phases["forward"] += time.perf_counter() - t3

        t4 = time.perf_counter()
        loss.backward()
        _sync(); phases["backward"] += time.perf_counter() - t4

        t5 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        optimizer.step()
        _sync(); phases["optimizer"] += time.perf_counter() - t5

        loss_sum += loss.detach()
        n_steps += 1
        n_samples += len(b_idx)

    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_ep
    return {
        "mean_loss": float(loss_sum / max(n_steps, 1)),
        "steps": n_steps,
        "samples": n_samples,
        "seconds": elapsed,
        "samples_per_sec": float(n_samples / max(elapsed, 1e-9)),
        "phases": phases,
    }


@torch.no_grad()
def predict_gpu(
    model: FactorizedMFNet,
    arrays: dict[str, np.ndarray],
    row_indices: np.ndarray,
    gpu_tbl: GPUGroupTable,
    *,
    batch_size: int = 32768,
    use_bf16: bool = True,
    swap_dtau_map: np.ndarray | None = None,
) -> np.ndarray:
    """Batched GPU inference on `row_indices`; supports NegCtrl-swap via `swap_dtau_map`."""
    device = gpu_tbl.device
    cuda = device.type == "cuda"
    model.eval()
    out = np.empty(len(row_indices), dtype=np.float32)

    f_own_a = arrays["f_own"]
    f_desc_a = arrays["f_desc"]
    f_lat_a = arrays["f_lat"]
    f_cl_a = arrays["f_cl"]
    dtau_a = arrays["dtau_idx"]
    sw_a = arrays["sw_idx"]
    need_lat = model.rung != "MF-own"
    need_cl = model.rung == "MF-owngroup"

    for start in range(0, len(row_indices), batch_size):
        end = min(start + batch_size, len(row_indices))
        b_idx = row_indices[start:end]
        t_own = torch.from_numpy(np.ascontiguousarray(f_own_a[b_idx])).to(device, dtype=torch.float32)
        t_desc = torch.from_numpy(np.ascontiguousarray(f_desc_a[b_idx])).to(device, dtype=torch.float32)
        t_lat = torch.from_numpy(np.ascontiguousarray(f_lat_a[b_idx])).to(device, dtype=torch.float32) if need_lat else None
        t_cl = torch.from_numpy(np.ascontiguousarray(f_cl_a[b_idx])).to(device, dtype=torch.float32) if need_cl else None
        bt = np.ascontiguousarray(dtau_a[b_idx], dtype=np.int64)
        t_dtau = torch.from_numpy(bt).to(device)
        t_sw = torch.from_numpy(np.ascontiguousarray(sw_a[b_idx], dtype=np.int64)).to(device)
        t_swap = torch.from_numpy(np.ascontiguousarray(swap_dtau_map[bt], dtype=np.int64)).to(device) if swap_dtau_map is not None else None
        g_m, g_s, g_p = gpu_tbl.lookup(t_dtau, t_sw, swap_dtau_idx=t_swap)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(cuda and use_bf16)):
            pred = model(t_own, t_desc, t_lat, t_cl, g_m, g_s, g_p).float()
        out[start:end] = pred.cpu().numpy()
    return out
