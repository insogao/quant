"""L7 NNOPT Track M (`I046`) models & GPU-resident packed training engine.

Reuses `l7/mf` input dimensions, group tables, and training conventions while:
1. Scaling trunk capacity across `{58k, 250k, 1M}` with param-matched `MF-own`, `MF-lat`, `MF-owngroup`.
2. Factoring `MF-owngroup`'s first layer into `trunk_in(x_lat) + cross_in(x_og)` so cross-branch
   weight decay `{10x, 3x, 1x}` acts strictly on the own-group cross-stock pathway (`g_own_sw, f_cl`)
   while remaining mathematically identical to original `l7/mf` `MF-owngroup` at `(58k, 1x)`.
3. Packing fold features as GPU-resident `float16` tensors (`~0.65 GiB` VRAM for 4M rows, well below
   the 3 GiB VRAM cap) to eliminate CPU indexing / PCIe H2D stalls and saturate RTX 4060 Tensor Cores.
"""
from __future__ import annotations

import math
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
from research_reframe.l7.mf.models import (
    IN_DIM_LAT,
    IN_DIM_OWN,
    IN_DIM_OWNGROUP,
    GPUGroupTable,
)

IN_DIM_OG: int = G_SW_PER_DIM + F_CL_DIM  # 32

CAP_NAMES: tuple[str, ...] = ("58k", "250k", "1M")
WD_SPECS: tuple[tuple[str, float], ...] = (
    ("10x", 10.0),
    ("3x", 3.0),
    ("1x", 1.0),
)

# Hidden widths chosen so (MF-own, MF-lat, MF-owngroup) are parameter-matched within <= 2%
# at each capacity level, and `250k`/`1M` widths are multiples of 8 for bf16 Tensor Cores.
CAP_WIDTHS: dict[str, dict[str, int]] = {
    "58k": {"MF-own": 212, "MF-lat": 208, "MF-owngroup": 196},
    "250k": {"MF-own": 472, "MF-lat": 464, "MF-owngroup": 448},
    "1M": {"MF-own": 976, "MF-lat": 968, "MF-owngroup": 952},
}

GRID_CELLS: tuple[tuple[str, str, float], ...] = tuple(
    (cap, wd_lbl, wd_mult) for cap in CAP_NAMES for wd_lbl, wd_mult in WD_SPECS
)


def cell_id(cap: str, wd_lbl: str) -> str:
    return f"{cap}_{wd_lbl}"


class TrackMMFNet(nn.Module):
    """Parameter-scaled minute MF MLP with split own-group cross projection for Track M."""

    def __init__(
        self,
        rung: str,
        cap_name: str = "58k",
        *,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        assert rung in ("MF-own", "MF-lat", "MF-owngroup"), f"Unsupported Track M rung={rung!r}"
        assert cap_name in CAP_WIDTHS, f"Unknown cap_name={cap_name!r}"
        self.rung = rung
        self.cap_name = cap_name
        w = CAP_WIDTHS[cap_name][rung]
        self.hidden_width = w

        if rung == "MF-own":
            self.in_dim = IN_DIM_OWN
            self.trunk_in = nn.Linear(IN_DIM_OWN, w, bias=True)
            self.cross_in: nn.Linear | None = None
        elif rung == "MF-lat":
            self.in_dim = IN_DIM_LAT
            self.trunk_in = nn.Linear(IN_DIM_LAT, w, bias=True)
            self.cross_in = None
        else:
            self.in_dim = IN_DIM_OWNGROUP
            self.trunk_in = nn.Linear(IN_DIM_LAT, w, bias=True)
            self.cross_in = nn.Linear(IN_DIM_OG, w, bias=False)
            # Match standard nn.Linear(98, w) Kaiming-uniform bound 1/sqrt(98) identically
            bound = 1.0 / math.sqrt(IN_DIM_OWNGROUP)
            nn.init.uniform_(self.trunk_in.weight, -bound, bound)
            nn.init.uniform_(self.trunk_in.bias, -bound, bound)
            nn.init.uniform_(self.cross_in.weight, -bound, bound)

        self.trunk_tail = nn.Sequential(
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(w, w),
            nn.LayerNorm(w),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(w, 1),
        )

    def trunk_parameters(self) -> list[nn.Parameter]:
        return [*self.trunk_in.parameters(), *self.trunk_tail.parameters()]

    def cross_branch_parameters(self) -> list[nn.Parameter]:
        if self.cross_in is None:
            return []
        return list(self.cross_in.parameters())

    def param_groups(self, base_wd: float = 1e-3, cross_wd_mult: float = 1.0) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = [
            {"params": self.trunk_parameters(), "weight_decay": float(base_wd)}
        ]
        cb = self.cross_branch_parameters()
        if cb:
            groups.append({"params": cb, "weight_decay": float(base_wd * cross_wd_mult)})
        return groups

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def cross_branch_param_count(self) -> int:
        return sum(p.numel() for p in self.cross_branch_parameters())

    def forward(
        self,
        f_own: torch.Tensor,
        f_desc: torch.Tensor,
        f_lat: torch.Tensor | None,
        f_cl: torch.Tensor | None,
        g_mkt: torch.Tensor,
        g_own_sw: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.rung == "MF-own":
            h1 = self.trunk_in(torch.cat([f_own, f_desc, g_mkt], dim=-1))
            return self.trunk_tail(h1).squeeze(-1)
        if self.rung == "MF-lat":
            assert f_lat is not None
            h1 = self.trunk_in(torch.cat([f_own, f_desc, g_mkt, f_lat], dim=-1))
            return self.trunk_tail(h1).squeeze(-1)
        assert f_lat is not None and g_own_sw is not None and f_cl is not None and self.cross_in is not None
        x_lat = torch.cat([f_own, f_desc, g_mkt, f_lat], dim=-1)
        x_og = torch.cat([g_own_sw, f_cl], dim=-1)
        h1 = self.trunk_in(x_lat) + self.cross_in(x_og)
        return self.trunk_tail(h1).squeeze(-1)


def make_other_day_row_swap_perm(
    row_dtau_idx: np.ndarray,
    dtau_day_idx: np.ndarray,
    dtau_tau_idx: np.ndarray,
    seed: int = 2026120951,
) -> np.ndarray:
    """For each row `i`, pick a random row `j` at the EXACT same `tau` on a STRICTLY different day.

    Used alongside `G_sw[swap_map]` in NegCtrl-swap so BOTH own-group inputs (`g_own_sw` and `f_cl`)
    have their cross-stock alignment destroyed while preserving exact marginal distributions.
    """
    rng = np.random.default_rng(seed)
    n = len(row_dtau_idx)
    row_day = dtau_day_idx[row_dtau_idx]
    row_tau = dtau_tau_idx[row_dtau_idx]
    perm = np.arange(n, dtype=np.int64)

    for t_i in range(6):
        idx = np.flatnonzero(row_tau == t_i)
        if len(idx) <= 1:
            continue
        days_t = row_day[idx]
        # Order by (day, random_within_day), then circular-shift by >= max_day_block_size
        # so every row lands on a guaranteed strictly different day!
        u = rng.random(len(idx))
        ord_t = np.lexsort((u, days_t))
        idx_sorted = idx[ord_t]
        days_sorted = days_t[ord_t]
        _, counts = np.unique(days_sorted, return_counts=True)
        max_blk = int(counts.max())
        assert max_blk < len(idx), f"Cannot swap tau={t_i}: single day dominates"
        shift = int(rng.integers(max_blk, len(idx) - max_blk + 1)) if len(idx) > 2 * max_blk else max_blk
        shifted = np.roll(idx_sorted, shift)
        # Re-shuffle target positions only across days (verify zero same-day matches)
        perm[idx_sorted] = shifted

    assert np.all(row_tau[perm] == row_tau), "Tau mismatch in row swap perm"
    assert np.all(row_day[perm] != row_day), "Same-day collision in row swap perm"
    return perm


class GPUPackedFold:
    """GPU-resident `float16` feature tensors for a fold (`~0.65 GiB` VRAM for 4M rows)."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        device: torch.device,
        *,
        include_y: bool = True,
    ) -> None:
        self.device = device
        self.n_rows = int(len(arrays["dtau_idx"]))
        self.f_own = torch.from_numpy(np.ascontiguousarray(arrays["f_own"], dtype=np.float16)).to(device)
        self.f_desc = torch.from_numpy(np.ascontiguousarray(arrays["f_desc"], dtype=np.float16)).to(device)
        self.f_lat = torch.from_numpy(np.ascontiguousarray(arrays["f_lat"], dtype=np.float16)).to(device)
        self.f_cl = torch.from_numpy(np.ascontiguousarray(arrays["f_cl"], dtype=np.float16)).to(device)
        self.dtau_idx = torch.from_numpy(np.ascontiguousarray(arrays["dtau_idx"], dtype=np.int32)).to(device)
        self.sw_idx = torch.from_numpy(np.ascontiguousarray(arrays["sw_idx"], dtype=np.int32)).to(device)
        self.y_rg = (
            torch.from_numpy(np.ascontiguousarray(arrays["y_rg"], dtype=np.float32)).to(device)
            if include_y
            else None
        )

    def set_y(self, y_rg: np.ndarray) -> None:
        self.y_rg = torch.from_numpy(np.ascontiguousarray(y_rg, dtype=np.float32)).to(self.device)

    def set_f_cl(self, f_cl: np.ndarray) -> None:
        self.f_cl = torch.from_numpy(np.ascontiguousarray(f_cl, dtype=np.float16)).to(self.device)


def train_one_epoch_gpu_packed(
    model: TrackMMFNet,
    optimizer: torch.optim.Optimizer,
    packed: GPUPackedFold,
    row_indices_gpu: torch.Tensor,
    gpu_tbl: GPUGroupTable,
    *,
    batch_size: int = 8192,
    use_bf16: bool = True,
    generator: torch.Generator | None = None,
    swap_f_cl_perm_gpu: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Zero-copy GPU-resident training epoch with bf16 autocast and fp32 MSE loss."""
    device = gpu_tbl.device
    cuda = device.type == "cuda"
    model.train()
    assert packed.y_rg is not None

    n_tot = int(row_indices_gpu.numel())
    perm = torch.randperm(n_tot, device=device, generator=generator)
    order = row_indices_gpu.index_select(0, perm)

    need_lat = model.rung != "MF-own"
    need_og = model.rung == "MF-owngroup"
    dtype_in = torch.bfloat16 if (cuda and use_bf16) else torch.float32

    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    n_steps = 0
    n_samples = 0
    t0 = time.perf_counter()

    for start in range(0, n_tot, batch_size):
        b_idx = order[start : start + batch_size]
        if int(b_idx.numel()) < 32:
            continue

        t_own = packed.f_own.index_select(0, b_idx).to(dtype_in)
        t_desc = packed.f_desc.index_select(0, b_idx).to(dtype_in)
        t_lat = packed.f_lat.index_select(0, b_idx).to(dtype_in) if need_lat else None
        if need_og:
            cl_idx = swap_f_cl_perm_gpu.index_select(0, b_idx) if swap_f_cl_perm_gpu is not None else b_idx
            t_cl = packed.f_cl.index_select(0, cl_idx).to(dtype_in)
        else:
            t_cl = None

        t_dtau = packed.dtau_idx.index_select(0, b_idx).long()
        g_m = gpu_tbl.g_mkt.index_select(0, t_dtau).to(dtype_in)
        if need_og:
            t_sw = packed.sw_idx.index_select(0, b_idx).long()
            g_s = gpu_tbl.g_sw[t_dtau, t_sw].to(dtype_in)
        else:
            g_s = None
        t_y = packed.y_rg.index_select(0, b_idx)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(cuda and use_bf16)):
            pred = model(t_own, t_desc, t_lat, t_cl, g_m, g_s)
            loss = (pred.float() - t_y).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        optimizer.step()

        loss_sum += loss.detach()
        n_steps += 1
        n_samples += int(b_idx.numel())

    if cuda:
        torch.cuda.synchronize()
    mean_loss = float(loss_sum.item() / max(n_steps, 1))
    if not math.isfinite(mean_loss):
        raise RuntimeError(f"Non-finite Track M training loss: {mean_loss}")
    elapsed = time.perf_counter() - t0
    return {
        "mean_loss": mean_loss,
        "steps": n_steps,
        "samples": n_samples,
        "seconds": elapsed,
        "samples_per_sec": float(n_samples / max(elapsed, 1e-9)),
    }


@torch.no_grad()
def predict_gpu_packed(
    model: TrackMMFNet,
    packed: GPUPackedFold,
    row_indices_gpu: torch.Tensor,
    gpu_tbl: GPUGroupTable,
    *,
    batch_size: int = 32768,
    use_bf16: bool = True,
    swap_f_cl_perm_gpu: torch.Tensor | None = None,
) -> np.ndarray:
    """Batched GPU inference on GPU-resident `packed` fold."""
    device = gpu_tbl.device
    cuda = device.type == "cuda"
    model.eval()

    n_tot = int(row_indices_gpu.numel())
    out = np.empty(n_tot, dtype=np.float32)
    need_lat = model.rung != "MF-own"
    need_og = model.rung == "MF-owngroup"
    dtype_in = torch.bfloat16 if (cuda and use_bf16) else torch.float32

    for start in range(0, n_tot, batch_size):
        end = min(start + batch_size, n_tot)
        b_idx = row_indices_gpu[start:end]
        t_own = packed.f_own.index_select(0, b_idx).to(dtype_in)
        t_desc = packed.f_desc.index_select(0, b_idx).to(dtype_in)
        t_lat = packed.f_lat.index_select(0, b_idx).to(dtype_in) if need_lat else None
        if need_og:
            cl_idx = swap_f_cl_perm_gpu.index_select(0, b_idx) if swap_f_cl_perm_gpu is not None else b_idx
            t_cl = packed.f_cl.index_select(0, cl_idx).to(dtype_in)
        else:
            t_cl = None

        t_dtau = packed.dtau_idx.index_select(0, b_idx).long()
        g_m = gpu_tbl.g_mkt.index_select(0, t_dtau).to(dtype_in)
        if need_og:
            t_sw = packed.sw_idx.index_select(0, b_idx).long()
            g_s = gpu_tbl.g_sw[t_dtau, t_sw].to(dtype_in)
        else:
            g_s = None

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(cuda and use_bf16)):
            pred = model(t_own, t_desc, t_lat, t_cl, g_m, g_s).float()
        out[start:end] = pred.cpu().numpy()
    return out


@torch.no_grad()
def predict_gpu_chunked_cpu(
    model: TrackMMFNet,
    arrays: dict[str, np.ndarray],
    row_indices: np.ndarray,
    gpu_tbl: GPUGroupTable,
    *,
    batch_size: int = 65536,
    use_bf16: bool = True,
    swap_f_cl_perm: np.ndarray | None = None,
) -> np.ndarray:
    """Low-VRAM batched GPU inference streaming validation chunks from CPU arrays (`< 0.1 GiB` extra VRAM)."""
    device = gpu_tbl.device
    cuda = device.type == "cuda"
    model.eval()

    n_tot = len(row_indices)
    out = np.empty(n_tot, dtype=np.float32)
    f_own_a = arrays["f_own"]
    f_desc_a = arrays["f_desc"]
    f_lat_a = arrays["f_lat"]
    f_cl_a = arrays["f_cl"]
    dtau_a = arrays["dtau_idx"]
    sw_a = arrays["sw_idx"]

    need_lat = model.rung != "MF-own"
    need_og = model.rung == "MF-owngroup"
    dtype_in = torch.bfloat16 if (cuda and use_bf16) else torch.float32

    for start in range(0, n_tot, batch_size):
        end = min(start + batch_size, n_tot)
        b_idx = row_indices[start:end]
        t_own = torch.from_numpy(np.ascontiguousarray(f_own_a[b_idx])).to(device, dtype=dtype_in, non_blocking=True)
        t_desc = torch.from_numpy(np.ascontiguousarray(f_desc_a[b_idx])).to(device, dtype=dtype_in, non_blocking=True)
        t_lat = (
            torch.from_numpy(np.ascontiguousarray(f_lat_a[b_idx])).to(device, dtype=dtype_in, non_blocking=True)
            if need_lat
            else None
        )
        if need_og:
            cl_idx = swap_f_cl_perm[b_idx] if swap_f_cl_perm is not None else b_idx
            t_cl = torch.from_numpy(np.ascontiguousarray(f_cl_a[cl_idx])).to(device, dtype=dtype_in, non_blocking=True)
        else:
            t_cl = None

        t_dtau = torch.from_numpy(np.ascontiguousarray(dtau_a[b_idx], dtype=np.int64)).to(device, non_blocking=True)
        g_m = gpu_tbl.g_mkt.index_select(0, t_dtau).to(dtype_in)
        if need_og:
            t_sw = torch.from_numpy(np.ascontiguousarray(sw_a[b_idx], dtype=np.int64)).to(device, non_blocking=True)
            g_s = gpu_tbl.g_sw[t_dtau, t_sw].to(dtype_in)
        else:
            g_s = None

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(cuda and use_bf16)):
            pred = model(t_own, t_desc, t_lat, t_cl, g_m, g_s).float()
        out[start:end] = pred.cpu().numpy()
    return out

