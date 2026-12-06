"""L7 NNOPT (`l7/nnopt/n5_attention.py`) — Conditional N5 Cross-Sectional Attention & Full 7-Control Suite.

Implements `L7_NNOPT_SYNTHESIS_v0.2.md` §5 (triggered because `N4_pre_expanding_M` reached `0.10053`
on the selection span `2021-07..2021-12` vs `Best L = 0.10247`, gap `-0.00194 > -0.005`!):
- Variants built on the frozen `N4` trunk (`TabularResMLP`, `width=512, depth=2, raw, pearson_ic, L2-SP lam=1e-2`):
  - `N5a`: Multi-head attention within each PIT canonical `sw_l1` group (gated residual, zero init).
  - `N5b`: Full-day Induced Set Attention Block (`ISAB`, `M=32` inducing points; gated residual, zero init).
- Runs ALL 7 mandatory §5 controls on `selection span (2021-07..2021-12) + fold 2022 (2022-01..2022-12)`
  (18 monthly refits, 367 trading days, 3 independent seeds each, fixed epochs):
  1. Self-only placebo (`N5 - placebo` must carry the effect)
  2. `N4 + explicit sw_l1 group mean/std features` (`N5` must beat it)
  3. `NegCtrl-shuffle` (labels shuffled within day: `|t| < 2` and `|ΔIC| <= 0.0005`)
  4. `NegCtrl-swap` (`N5a`: random group membership within day: `ΔIC in [-0.001, +0.0005]` and `|t| < 2`)
  5. `NegCtrl-wrong-day` (`N5b`: K/V from a random other day: `ΔIC in [-0.001, +0.0005]` and `|t| < 2`)
  6. `Permuted-neighbour features` (`ΔIC in [-0.001, +0.0005]` and `|t| < 2`)
  7. `PC-1` planted within-group lead-lag signal (must be recovered with `HAC6 t > 5`)
- Reports `All`, `Q3–Q5` liquidity, and `ex-BSE` breakdowns.
- STRICT RULE (§5): If ANY control fails for `N5a` or `N5b`, immediately close that variant (NO fix-and-retry).
  Only if a variant passes ALL 7 controls do we run it on full `2022–2024` (monthly, 3 seeds).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import time
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.data import load_truncated_panel
from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import enforce_tree_limit, tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.common.tabular_nn import (
    GPUDayPackedDataset,
    TabularNNConfig,
    TabularResMLP,
    prepare_nn_inputs,
    train_tabular_nn,
)
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.mf.data_build import CANON_SW_TO_IDX, SW_CROSSWALK
from research_reframe.l7.nnopt.data_prep import (
    MKT_STATE_COLS,
    build_or_load_2011_2019_pretrain_cache,
    build_or_load_2020_2024_cache,
)
from research_reframe.l7.nnopt.l1_select import SEL_START
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START
from research_reframe.l7.nnopt.n1_select import N1_SEL_JSON
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

N5_CTRL_JSON = RESULTS_DIR / "n5_controls_summary.json"
N5_SEEDS: tuple[int, ...] = (SEED, SEED + 101, SEED + 202)
CTRL_START = SEL_START                 # 2021-07-01
CTRL_END = dt.date(2022, 12, 31)       # selection span + fold 2022 only (§5)


def map_sw_l1_to_canon_idx(sw_series: pl.Series) -> np.ndarray:
    """Map PIT `sw_l1` string codes to canonical `0..27` (`-1` for null/unknown)."""
    vals = sw_series.to_list()
    out = np.full(len(vals), -1, dtype=np.int16)
    for i, v in enumerate(vals):
        if v is None:
            continue
        c = SW_CROSSWALK.get(str(v).strip())
        if c is not None:
            out[i] = CANON_SW_TO_IDX[c]
    return out


def compute_within_day_group_stats(x_feat_std: np.ndarray, day_ids: np.ndarray, grp_ids: np.ndarray) -> np.ndarray:
    """Compute strictly causal same-day PIT `sw_l1` group mean & std for all 89 features -> `(N, 178)` float16.

    Rows with `grp_id < 0` receive `(own_x, 0.0)` so unknown stocks never leak across each other.
    """
    n_rows, c = x_feat_std.shape
    out = np.zeros((n_rows, 2 * c), dtype=np.float16)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n_rows]
    for st, en in zip(starts, ends):
        rows = order[st:en]
        xd = np.asarray(x_feat_std[rows], dtype=np.float32)
        gd = grp_ids[rows]
        buf = np.zeros((len(rows), 2 * c), dtype=np.float32)
        for g in np.unique(gd):
            m = gd == g
            if g < 0 or int(m.sum()) <= 1:
                buf[m, :c] = xd[m]
                buf[m, c:] = 0.0
            else:
                xg = xd[m]
                buf[m, :c] = xg.mean(axis=0)
                buf[m, c:] = xg.std(axis=0)
        out[rows] = buf.astype(np.float16)
    return out


class SwGroupAttentionBlock(nn.Module):
    """N5a: Multi-head attention within each PIT `sw_l1` group on day `t`, gated residual with zero init."""

    def __init__(self, width: int, d_attn: int = 128, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        assert d_attn % n_heads == 0
        self.width = int(width)
        self.d_attn = int(d_attn)
        self.n_heads = int(n_heads)
        self.d_head = self.d_attn // self.n_heads
        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.q_proj = nn.Linear(width, d_attn)
        self.k_proj = nn.Linear(width, d_attn)
        self.v_proj = nn.Linear(width, d_attn)
        self.out_proj = nn.Linear(d_attn, width)
        self.drop = nn.Dropout(dropout)
        # Strictly zero-initialized channel gate -> bit-identical to N4 trunk at step 0!
        self.gate = nn.Parameter(torch.zeros(width))

    def forward_day(
        self,
        h_q: torch.Tensor,              # (N_t, W)
        grp_ids: torch.Tensor,          # (N_t,) int64 in {-1, 0..27}
        *,
        h_kv: torch.Tensor | None = None,
        self_only: bool = False,
    ) -> torch.Tensor:
        hq_n = self.ln_q(h_q)
        hkv_n = self.ln_kv(h_q if h_kv is None else h_kv)
        Q = self.q_proj(hq_n)  # (N_t, d_attn)
        K = self.k_proj(hkv_n)
        V = self.v_proj(hkv_n)

        if self_only:
            # Exact self-only attention: softmax over the singleton key {i} assigns weight 1.0 to V_i
            attn_out = V
        else:
            N_t = h_q.shape[0]
            attn_out = V.clone()  # fallback for singleton / unknown group (grp_id < 0): self-only
            valid_mask = grp_ids >= 0
            if bool(valid_mask.any()):
                v_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                g_v = grp_ids[v_idx]
                uniq_g, inv = torch.unique(g_v, sorted=True, return_inverse=True)
                counts = torch.bincount(inv, minlength=len(uniq_g))
                G = int(len(uniq_g))
                S_max = int(counts.max().item())

                # Pack valid stocks into (G, S_max, d_attn) via stable argsort on group id
                sort_ord = torch.argsort(inv, stable=True)
                sorted_v_idx = v_idx[sort_ord]
                sorted_inv = inv[sort_ord]
                # Position within each group
                starts = torch.cumsum(counts, dim=0) - counts
                pos_in_grp = torch.arange(len(sorted_v_idx), device=h_q.device) - starts[sorted_inv]

                q_pad = torch.zeros((G, S_max, self.d_attn), device=h_q.device, dtype=Q.dtype)
                k_pad = torch.zeros((G, S_max, self.d_attn), device=h_q.device, dtype=K.dtype)
                v_pad = torch.zeros((G, S_max, self.d_attn), device=h_q.device, dtype=V.dtype)
                key_valid = torch.zeros((G, S_max), device=h_q.device, dtype=torch.bool)

                q_pad[sorted_inv, pos_in_grp] = Q[sorted_v_idx]
                k_pad[sorted_inv, pos_in_grp] = K[sorted_v_idx]
                v_pad[sorted_inv, pos_in_grp] = V[sorted_v_idx]
                key_valid[sorted_inv, pos_in_grp] = True

                # Reshape to (G, n_heads, S_max, d_head)
                qh = q_pad.view(G, S_max, self.n_heads, self.d_head).transpose(1, 2)
                kh = k_pad.view(G, S_max, self.n_heads, self.d_head).transpose(1, 2)
                vh = v_pad.view(G, S_max, self.n_heads, self.d_head).transpose(1, 2)

                # Attention mask: (G, 1, 1, S_max) bool (True = allowed to attend)
                amask = key_valid[:, None, None, :].expand(G, 1, S_max, S_max)
                ctx = F.scaled_dot_product_attention(
                    qh, kh, vh, attn_mask=amask, dropout_p=self.drop.p if self.training else 0.0
                )
                ctx_flat = ctx.transpose(1, 2).contiguous().view(G, S_max, self.d_attn)
                attn_out[sorted_v_idx] = ctx_flat[sorted_inv, pos_in_grp].to(attn_out.dtype)

        return h_q + self.gate * self.drop(self.out_proj(attn_out))


class FullDayISABBlock(nn.Module):
    """N5b: Full-day Induced Set Attention Block (`ISAB`, `M=32`), gated residual with zero init."""

    def __init__(self, width: int, d_attn: int = 128, n_heads: int = 4, n_inducing: int = 32, dropout: float = 0.15) -> None:
        super().__init__()
        assert d_attn % n_heads == 0
        self.width = int(width)
        self.d_attn = int(d_attn)
        self.n_heads = int(n_heads)
        self.d_head = self.d_attn // self.n_heads
        self.n_inducing = int(n_inducing)

        self.ln_q = nn.LayerNorm(width)
        self.ln_kv = nn.LayerNorm(width)
        self.inducing = nn.Parameter(torch.randn(1, n_inducing, d_attn) * 0.02)

        # Stage 1: Inducing points attend to all eligible stocks on day t
        self.q1 = nn.Linear(d_attn, d_attn)
        self.k1 = nn.Linear(width, d_attn)
        self.v1 = nn.Linear(width, d_attn)
        self.ln_u = nn.LayerNorm(d_attn)
        self.ffn_u = nn.Sequential(nn.Linear(d_attn, d_attn), nn.SiLU(), nn.Linear(d_attn, d_attn))

        # Stage 2: Each stock attends to the M summarized inducing tokens
        self.q2 = nn.Linear(width, d_attn)
        self.k2 = nn.Linear(d_attn, d_attn)
        self.v2 = nn.Linear(d_attn, d_attn)
        # Self-only placebo projection matching stage-2 output dimension
        self.self_kv = nn.Linear(width, d_attn)

        self.out_proj = nn.Linear(d_attn, width)
        self.drop = nn.Dropout(dropout)
        # Strictly zero-initialized channel gate -> bit-identical to N4 trunk at step 0!
        self.gate = nn.Parameter(torch.zeros(width))

    def forward_day(
        self,
        h_q: torch.Tensor,              # (N_t, W)
        *,
        h_kv: torch.Tensor | None = None,
        self_only: bool = False,
    ) -> torch.Tensor:
        hq_n = self.ln_q(h_q)
        hkv_n = self.ln_kv(h_q if h_kv is None else h_kv)

        if self_only:
            # Exact self-only placebo: stock i attends ONLY to its own representation (zero cross-stock pooling)
            u_self = self.ln_u(self.self_kv(hq_n))
            u_self = u_self + self.ffn_u(u_self)
            attn_out = self.v2(u_self)
        else:
            N_q = hq_n.shape[0]
            N_kv = hkv_n.shape[0]
            # Stage 1: (1, n_heads, M, d_head) x (1, n_heads, N_kv, d_head)
            q1 = self.q1(self.inducing).view(1, self.n_inducing, self.n_heads, self.d_head).transpose(1, 2)
            k1 = self.k1(hkv_n).view(1, N_kv, self.n_heads, self.d_head).transpose(1, 2)
            v1 = self.v1(hkv_n).view(1, N_kv, self.n_heads, self.d_head).transpose(1, 2)
            u = F.scaled_dot_product_attention(q1, k1, v1, dropout_p=self.drop.p if self.training else 0.0)
            u = u.transpose(1, 2).contiguous().view(1, self.n_inducing, self.d_attn)
            u = self.ln_u(self.inducing + u)
            u = u + self.ffn_u(u)

            # Stage 2: (1, n_heads, N_q, d_head) x (1, n_heads, M, d_head)
            q2 = self.q2(hq_n).view(1, N_q, self.n_heads, self.d_head).transpose(1, 2)
            k2 = self.k2(u).view(1, self.n_inducing, self.n_heads, self.d_head).transpose(1, 2)
            v2 = self.v2(u).view(1, self.n_inducing, self.n_heads, self.d_head).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=self.drop.p if self.training else 0.0)
            attn_out = ctx.transpose(1, 2).contiguous().view(N_q, self.d_attn)

        return h_q + self.gate * self.drop(self.out_proj(attn_out))


class ExplicitGroupStatsBlock(nn.Module):
    """Control 2: N4 + explicit causal `sw_l1` group mean/std features (178-dim -> W, zero-init gate)."""

    def __init__(self, in_dim: int, width: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, width),
        )
        self.gate = nn.Parameter(torch.zeros(width))

    def forward_day(self, h_q: torch.Tensor, grp_stats: torch.Tensor) -> torch.Tensor:
        return h_q + self.gate * self.mlp(self.ln(grp_stats))


class N5CrossSectionalModel(nn.Module):
    """Wraps frozen `TabularResMLP` (`K=1`) trunk with a selectable cross-sectional residual head."""

    def __init__(self, trunk_cfg: TabularNNConfig, variant: str, d_attn: int = 128, n_heads: int = 4, n_inducing: int = 32) -> None:
        super().__init__()
        assert trunk_cfg.n_members == 1, "N5 wraps K=1 trunk with 3 independent seeds"
        self.cfg = trunk_cfg
        self.variant = str(variant)
        self.trunk = TabularResMLP(trunk_cfg)

        if variant in ("n5a", "n5a_self_placebo", "n5a_swap", "n5a_perm_nbr", "n5a_shuf", "n5a_pc1"):
            self.cs_block: nn.Module | None = SwGroupAttentionBlock(trunk_cfg.width, d_attn=d_attn, n_heads=n_heads, dropout=trunk_cfg.dropout)
        elif variant in ("n5b", "n5b_self_placebo", "n5b_wrong_day", "n5b_perm_nbr", "n5b_shuf", "n5b_pc1"):
            self.cs_block = FullDayISABBlock(trunk_cfg.width, d_attn=d_attn, n_heads=n_heads, n_inducing=n_inducing, dropout=trunk_cfg.dropout)
        elif variant == "n4_grp_stats":
            self.cs_block = ExplicitGroupStatsBlock(178, trunk_cfg.width, dropout=trunk_cfg.dropout)
        elif variant in ("n4_base", "n4_shuf", "n4_pc1_a", "n4_pc1_b"):
            self.cs_block = None
        else:
            raise ValueError(f"Unknown N5 variant: {variant}")

    def forward_day(
        self,
        x_num: torch.Tensor,                 # (N_t, 95)
        x_nan: torch.Tensor,                 # (N_t, 89)
        grp_ids: torch.Tensor | None = None, # (N_t,) int64
        grp_stats: torch.Tensor | None = None,
        x_num_kv: torch.Tensor | None = None,
        x_nan_kv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns `(N_t,)` scalar predictions for one trading day `t`."""
        h = self.trunk.forward_trunk(x_num, x_nan).squeeze(1)  # (N_t, W)
        h_kv = None
        if x_num_kv is not None and x_nan_kv is not None:
            h_kv = self.trunk.forward_trunk(x_num_kv, x_nan_kv).squeeze(1)

        if self.cs_block is not None:
            if isinstance(self.cs_block, SwGroupAttentionBlock):
                assert grp_ids is not None
                h = self.cs_block.forward_day(
                    h, grp_ids, h_kv=h_kv, self_only=(self.variant == "n5a_self_placebo")
                )
            elif isinstance(self.cs_block, FullDayISABBlock):
                h = self.cs_block.forward_day(
                    h, h_kv=h_kv, self_only=(self.variant == "n5b_self_placebo")
                )
            elif isinstance(self.cs_block, ExplicitGroupStatsBlock):
                assert grp_stats is not None
                h = self.cs_block.forward_day(h, grp_stats)

        pred = self.trunk.head(h.unsqueeze(1)).squeeze(1).squeeze(-1)  # (N_t,)
        return pred


def _day_pearson_loss(pred: torch.Tensor, y: torch.Tensor, y_valid: torch.Tensor) -> torch.Tensor:
    m = y_valid.float()
    cnt = m.sum().clamp_min(1.0)
    if float(cnt.item()) < 10.0:
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    p = pred.float()
    yt = y.float()
    pm = (p * m).sum() / cnt
    ym = (yt * m).sum() / cnt
    pc = (p - pm) * m
    yc = (yt - ym) * m
    num = (pc * yc).sum()
    den = torch.sqrt((pc.square().sum() + 1e-8) * (yc.square().sum() + 1e-8))
    return -(num / den)


def _permute_columns_independently(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Permute every feature column independently across stocks on day `t` (destroys cross-feature stock structure)."""
    n, c = x.shape
    out = torch.empty_like(x)
    # Vectorized random permutation per column via argsort of uniform noise
    keys = torch.rand((n, c), device=x.device, generator=gen)
    idx = torch.argsort(keys, dim=0)
    out = torch.gather(x, 0, idx)
    return out


class N5DayDataset:
    """GPU-resident day-packed dataset with `sw_l1` group IDs and optional explicit group mean/std."""

    def __init__(
        self,
        x_num: np.ndarray,
        x_nan: np.ndarray,
        day_ids: np.ndarray,
        y: np.ndarray,
        grp_ids: np.ndarray,
        grp_stats: np.ndarray | None = None,
        device: str | torch.device = "cuda",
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
        self.orig_order = order

        fd = np.float16 if self.device.type == "cuda" else np.float32
        self.x_num = torch.from_numpy(np.ascontiguousarray(x_num[order], dtype=fd)).to(self.device)
        self.x_nan = torch.from_numpy(np.ascontiguousarray(x_nan[order], dtype=fd)).to(self.device)
        self.grp_ids = torch.from_numpy(np.ascontiguousarray(grp_ids[order], dtype=np.int64)).to(self.device)
        self.grp_stats = (
            torch.from_numpy(np.ascontiguousarray(grp_stats[order], dtype=fd)).to(self.device)
            if grp_stats is not None
            else None
        )
        yt = np.ascontiguousarray(y[order], dtype=np.float32)
        self.y_valid = torch.from_numpy(np.isfinite(yt)).to(self.device)
        self.y = torch.from_numpy(np.nan_to_num(yt, nan=0.0, posinf=0.0, neginf=0.0)).to(self.device)


def train_n5_model(
    ds: N5DayDataset,
    trunk_cfg: TabularNNConfig,
    variant: str,
    *,
    init_trunk_state: dict[str, torch.Tensor] | None = None,
    l2_sp_lambda: float = 1e-2,
    lr_trunk: float = 3e-4,
    lr_cs: float = 1e-3,
    cs_weight_decay: float = 5e-3,
    epochs: int = 2,
    days_per_step: int = 4,
    seed: int = SEED,
) -> N5CrossSectionalModel:
    """Fine-tune `N5CrossSectionalModel` with L2-SP on trunk and AdamW on cross-sectional attention."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if ds.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = N5CrossSectionalModel(trunk_cfg, variant).to(ds.device)
    if init_trunk_state is not None:
        model.trunk.load_state_dict(init_trunk_state, strict=True)

    ref_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    if init_trunk_state is not None and l2_sp_lambda > 0.0:
        for name, p in model.trunk.named_parameters():
            if name in init_trunk_state and p.requires_grad:
                ref_params.append((p, init_trunk_state[name].to(device=ds.device, dtype=torch.float32).detach()))

    trunk_params = [p for p in model.trunk.parameters() if p.requires_grad]
    cs_params = [p for p in model.cs_block.parameters() if p.requires_grad] if model.cs_block is not None else []
    param_groups = [{"params": trunk_params, "lr": lr_trunk, "weight_decay": 0.0 if ref_params else trunk_cfg.weight_decay}]
    if cs_params:
        param_groups.append({"params": cs_params, "lr": lr_cs, "weight_decay": cs_weight_decay})

    opt = torch.optim.AdamW(param_groups, fused=(ds.device.type == "cuda"))
    steps_per_ep = max(1, math.ceil(ds.n_days / max(1, days_per_step)))
    total_steps = max(1, epochs * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=ds.device)
    gen.manual_seed(seed + 777)
    use_amp = ds.device.type == "cuda"

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(ds.n_days)
        for st_b in range(0, ds.n_days, days_per_step):
            b_days = perm[st_b : st_b + days_per_step]
            opt.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), device=ds.device, dtype=torch.float32)

            with torch.amp.autocast(device_type=ds.device.type, dtype=torch.bfloat16, enabled=use_amp):
                for di in b_days:
                    s, e = int(ds.day_starts[di]), int(ds.day_ends[di])
                    xn = ds.x_num[s:e]
                    xna = ds.x_nan[s:e]
                    g = ds.grp_ids[s:e]
                    gs = ds.grp_stats[s:e] if ds.grp_stats is not None else None
                    xn_kv = None
                    xna_kv = None

                    if variant == "n5a_swap":
                        g = g[torch.randperm(len(g), device=ds.device, generator=gen)]
                    elif variant in ("n5a_perm_nbr", "n5b_perm_nbr"):
                        xn_kv = _permute_columns_independently(xn, gen)
                        xna_kv = _permute_columns_independently(xna, gen)
                    elif variant == "n5b_wrong_day" and ds.n_days > 1:
                        odi = int(rng.integers(0, ds.n_days - 1))
                        if odi >= di:
                            odi += 1
                        os_, oe_ = int(ds.day_starts[odi]), int(ds.day_ends[odi])
                        xn_kv = ds.x_num[os_:oe_]
                        xna_kv = ds.x_nan[os_:oe_]

                    pred = model.forward_day(xn, xna, grp_ids=g, grp_stats=gs, x_num_kv=xn_kv, x_nan_kv=xna_kv)
                    batch_loss = batch_loss + _day_pearson_loss(pred, ds.y[s:e], ds.y_valid[s:e]) / float(len(b_days))

                if ref_params:
                    l2sp = torch.zeros((), device=ds.device, dtype=torch.float32)
                    for p, p_ref in ref_params:
                        l2sp = l2sp + (p.float() - p_ref).square().sum()
                    batch_loss = batch_loss + (0.5 * l2_sp_lambda) * l2sp

            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    if ds.device.type == "cuda":
        torch.cuda.synchronize()
    return model


@torch.no_grad()
def predict_n5_model(
    model: N5CrossSectionalModel,
    x_num: np.ndarray,
    x_nan: np.ndarray,
    day_ids: np.ndarray,
    grp_ids: np.ndarray,
    *,
    grp_stats: np.ndarray | None = None,
    wrong_day_pool: tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray] | None = None,
    seed: int = SEED,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Day-by-day inference preserving exact prediction-time causality."""
    model.eval()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    fd = np.float16 if use_amp else np.float32
    out = np.empty(len(x_num), dtype=np.float32)

    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(d_ord)]

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 999)
    rng = np.random.default_rng(seed + 999)

    for st, en in zip(starts, ends):
        rows = order[st:en]
        xn = torch.from_numpy(np.ascontiguousarray(x_num[rows], dtype=fd)).to(dev)
        xna = torch.from_numpy(np.ascontiguousarray(x_nan[rows], dtype=fd)).to(dev)
        g = torch.from_numpy(np.ascontiguousarray(grp_ids[rows], dtype=np.int64)).to(dev)
        gs = torch.from_numpy(np.ascontiguousarray(grp_stats[rows], dtype=fd)).to(dev) if grp_stats is not None else None
        xn_kv = None
        xna_kv = None

        if model.variant == "n5a_swap":
            g = g[torch.randperm(len(g), device=dev, generator=gen)]
        elif model.variant in ("n5a_perm_nbr", "n5b_perm_nbr"):
            xn_kv = _permute_columns_independently(xn, gen)
            xna_kv = _permute_columns_independently(xna, gen)
        elif model.variant == "n5b_wrong_day" and wrong_day_pool is not None:
            pxn, pxna, p_st, p_en = wrong_day_pool
            odi = int(rng.integers(0, len(p_st)))
            xn_kv = pxn[int(p_st[odi]) : int(p_en[odi])]
            xna_kv = pxna[int(p_st[odi]) : int(p_en[odi])]

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            p = model.forward_day(xn, xna, grp_ids=g, grp_stats=gs, x_num_kv=xn_kv, x_nan_kv=xna_kv)
        out[rows] = p.float().cpu().numpy()
    return out


def _make_pc1_labels(
    x_raw: np.ndarray,
    day_ids: np.ndarray,
    grp_ids: np.ndarray,
    y_orig: np.ndarray,
    *,
    mode: str,  # 'sw_l1' for N5a, 'feat_group' for N5b
) -> np.ndarray:
    """Plant a clean nonlinear within-group leader-follower signal invisible to row-wise N4.

    Within each group `g` on day `t`:
    - Find leader `i*(g) = argmax_{j in g} f0(j)` (feature 0 standardized within day)
    - Plant `signal(i) = z(f1(i*(g))) * z(f2(i))` (interaction between the group leader's signal
      and stock `i`'s own exposure — zero unconditional correlation with stock `i`'s own features!).
    - For `mode == 'sw_l1'`, groups are PIT `sw_l1` groups.
    - For `mode == 'feat_group'`, groups are 4 feature-observable quadrants `(f3 > med, f4 > med)`
      so full-day ISAB (`N5b`, which has no `sw_l1` mask) can attend to each group's leader!
    """
    n = len(y_orig)
    out = np.full(n, np.nan, dtype=np.float32)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n]

    for st, en in zip(starts, ends):
        rows = order[st:en]
        xd = np.asarray(x_raw[rows, :5], dtype=np.float64)
        # Replace NaNs with 0 and rank-standardize within day
        xd = np.nan_to_num(xd, nan=0.0, posinf=0.0, neginf=0.0)
        mu = xd.mean(axis=0, keepdims=True)
        sd = np.maximum(xd.std(axis=0, keepdims=True), 1e-6)
        z = np.clip((xd - mu) / sd, -4.0, 4.0)

        if mode == "sw_l1":
            gd = grp_ids[rows]
        else:
            gd = ((z[:, 3] > 0.0).astype(np.int16) * 2 + (z[:, 4] > 0.0).astype(np.int16))

        sig = np.zeros(len(rows), dtype=np.float64)
        for g in np.unique(gd):
            if g < 0:
                continue
            m = np.flatnonzero(gd == g)
            if len(m) < 3:
                continue
            leader_local = m[int(np.argmax(z[m, 0]))]
            leader_val = float(np.sign(z[leader_local, 1]))
            # Pure cross-stock leader-sign * own-feature interaction (row-wise N4 cannot recover leader_val!)
            sig[m] = leader_val * z[m, 2]

        yo = np.nan_to_num(y_orig[rows].astype(np.float64), nan=0.0)
        comb = 0.25 * yo + 0.75 * sig
        # Rank-normalize within day to [-0.5, 0.5] matching y_rank5 scale
        ok = np.isfinite(y_orig[rows])
        if int(ok.sum()) >= 10:
            rk = np.argsort(np.argsort(comb[ok])).astype(np.float64)
            out[rows[ok]] = ((rk / max(len(rk) - 1, 1)) - 0.5).astype(np.float32)
    return out


def _shuffle_y_within_day(y: np.ndarray, day_ids: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = y.copy()
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(d_ord)]
    for st, en in zip(starts, ends):
        rows = order[st:en]
        ok = np.isfinite(y[rows])
        idx_ok = rows[ok]
        out[idx_ok] = y[rng.permutation(idx_ok)]
    return out


def _paired_ic_summary(
    day_ids: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray | None,
    y: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    m = np.isfinite(p_a) & np.isfinite(y)
    if p_b is not None:
        m = m & np.isfinite(p_b)
    if mask is not None:
        m = m & mask
    df_a = daily_ic(day_ids[m], p_a[m], y[m]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("a"))
    nw_a = newey_west_mean(df_a["a"].to_numpy(), horizon=6)
    res = {"ic_a": round(float(nw_a["mean"]), 6), "t_a": round(float(nw_a["t"]), 2), "n_days": int(len(df_a))}
    if p_b is not None:
        df_b = daily_ic(day_ids[m], p_b[m], y[m]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("b"))
        j = df_a.join(df_b, on="day_id", how="inner").sort("day_id")
        nw_b = newey_west_mean(j["b"].to_numpy(), horizon=6)
        nw_d = newey_west_mean(j["a"].to_numpy() - j["b"].to_numpy(), horizon=6)
        res.update({
            "ic_b": round(float(nw_b["mean"]), 6),
            "delta": round(float(nw_d["mean"]), 6),
            "se": round(float(nw_d["se"]), 6),
            "t": round(float(nw_d["t"]), 2),
            "p_two": round(float(nw_d["p"]), 5),
        })
    return res


def _compute_causal_liq_q3_q5_mask(meta24: pl.DataFrame) -> np.ndarray:
    """Strictly causal trailing-20d amount (`<= d-1`) daily quintiles -> bool mask for Q3–Q5 (top 60%)."""
    p = load_truncated_panel(use_cache=True, columns=["symbol", "date", "amount"]).sort(["symbol", "date"])
    p = p.with_columns(
        pl.col("amount").cast(pl.Float64).rolling_mean(window_size=20, min_samples=5).shift(1).over("symbol").alias("amt20_lag1")
    )
    j = meta24.select("symbol", "date", "day_id", "eligible").join(
        p.select("symbol", "date", "amt20_lag1"), on=["symbol", "date"], how="left", maintain_order="left"
    )
    amt = j["amt20_lag1"].to_numpy().astype(np.float64)
    dids = j["day_id"].to_numpy().astype(np.int32)
    elig = j["eligible"].to_numpy().astype(bool)
    mask_q35 = np.zeros(len(j), dtype=bool)
    order = np.argsort(dids, kind="mergesort")
    d_ord = dids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(d_ord)]
    for st, en in zip(starts, ends):
        rows = order[st:en]
        ok = elig[rows] & np.isfinite(amt[rows])
        if int(ok.sum()) >= 10:
            q40 = float(np.quantile(amt[rows[ok]], 0.40))
            mask_q35[rows[ok]] = amt[rows[ok]] >= q40
    return mask_q35


def run_n5_controls_and_conditional_test() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    torch.cuda.set_per_process_memory_fraction(0.78, 0)
    t0 = time.perf_counter()
    n1_sel = json.loads(N1_SEL_JSON.read_text(encoding="utf-8"))
    best_params = n1_sel["best_params"]
    input_mode = n1_sel["chosen_input_mode"]

    ds24 = build_or_load_2020_2024_cache()
    meta24 = ds24["meta"]
    mkt24 = ds24["mkt_state"]
    X24 = ds24["x_raw"] if input_mode == "raw" else ds24["x_rg"]
    xmkt24 = meta24.select("date").join(mkt24, on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)

    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    led24 = meta24["label_end_h5"].to_numpy().astype("datetime64[D]")
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y_rank5 = meta24["y_rank5"].to_numpy().astype(np.float32)
    y_raw5 = meta24["hold_resid5"].to_numpy().astype(np.float64)
    yok24 = np.isfinite(y_rank5)
    grp24 = map_sw_l1_to_canon_idx(meta24["sw_l1"])
    is_bse24 = meta24["is_bse"].to_numpy().astype(bool)
    q35_mask24 = _compute_causal_liq_q3_q5_mask(meta24)

    # Pre-load 2012–2019 alt-days pretrain pool once (then free full ds19 to keep RSS < 6 GiB!)
    ds19 = build_or_load_2011_2019_pretrain_cache()
    meta19 = ds19["meta"]
    X19 = ds19["x_raw"] if input_mode == "raw" else ds19["x_rg"]
    xmkt19 = meta19.select("date").join(ds19["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)
    y19 = meta19["y_rank5"].to_numpy().astype(np.float32)
    ok19 = meta19["eligible"].to_numpy().astype(bool) & np.isfinite(y19) & (meta19["date"].to_numpy() >= np.datetime64("2012-01-01"))
    idx19 = np.flatnonzero(ok19)
    did19_raw = meta19["day_id"].to_numpy().astype(np.int32)[idx19]
    sub19 = (did19_raw % 2) == 0
    idx19 = idx19[sub19]
    did19 = (did19_raw[sub19] - 100_000).astype(np.int32)
    X19_sub = np.asarray(X19[idx19], dtype=np.float32)
    xmkt19_sub = xmkt19[idx19]
    y19_sub = y19[idx19, None]
    del ds19, meta19, X19, xmkt19, y19
    gc.collect()
    print(f"[N5 Controls] Loaded 2012–2019 pretrain pool: {len(idx19):,} rows, RSS={tree_rss_gib():.2f}GiB", flush=True)

    # Base K=1 trunk config matching frozen N1/N4
    trunk_cfg = TabularNNConfig(
        n_num_features=95, n_nan_features=89, plr_freq=4,
        depth=int(best_params["depth"]), width=int(best_params["width"]),
        dropout=float(best_params["dropout"]), n_members=1, multi_task=False,
        loss_type=str(best_params["loss_type"]), lr=float(best_params["lr"]),
        weight_decay=float(best_params["weight_decay"]), epochs=2, days_per_batch=4,
    )

    folds = build_refit_schedule(np.unique(rd24), CTRL_START, CTRL_END, step="monthly")
    span_mask = (rd24 >= np.datetime64(CTRL_START, "D")) & (rd24 <= np.datetime64(CTRL_END, "D")) & el24
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta24), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)

    # Step A: Pretrain shared N4 trunks semi-annually (fi in {0, 6, 12}) x 3 seeds!
    # Every variant (N4, N4+grp_stats, N5a, N5b, and all NegCtrls) starts from the EXACT SAME pretrained trunk!
    print(f"\n[N5 Controls] Step A: Pretraining shared N4 K=1 trunks (3 checkpoints x 3 seeds) over {len(folds)} monthly folds...", flush=True)
    pre_cache: dict[tuple[int, int], tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]] = {}
    for ck_fi in range(0, len(folds), 6):
        f = folds[ck_fi]
        tr_exp, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
        X_pre = np.vstack([X19_sub, np.asarray(X24[tr_exp], dtype=np.float32)])
        xm_pre = np.vstack([xmkt19_sub, xmkt24[tr_exp]])
        y_pre = np.vstack([y19_sub, y_rank5[tr_exp, None]])
        d_pre = np.concatenate([did19, did24[tr_exp]])
        xn_p, xna_p, pre_mu, pre_sd = prepare_nn_inputs(X_pre, xm_pre, fit_stats=True, out_dtype=np.float16)
        del X_pre, xm_pre
        gc.collect()
        gpu_pre = GPUDayPackedDataset(xn_p, xna_p, d_pre, y_pre, device="cuda")
        del xn_p, xna_p, y_pre, d_pre
        gc.collect()
        for si, sd_val in enumerate(N5_SEEDS):
            cfg_p = TabularNNConfig(
                n_num_features=95, n_nan_features=89, plr_freq=4,
                depth=trunk_cfg.depth, width=trunk_cfg.width, dropout=trunk_cfg.dropout,
                n_members=1, multi_task=False, loss_type=trunk_cfg.loss_type,
                lr=trunk_cfg.lr, weight_decay=trunk_cfg.weight_decay,
                epochs=2, days_per_batch=4, seed=int(sd_val) + ck_fi,
            )
            m_pre, _ = train_tabular_nn(gpu_pre, cfg_p)
            pre_cache[(ck_fi, si)] = (
                {k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()},
                pre_mu.copy(),
                pre_sd.copy(),
            )
            del m_pre
        del gpu_pre
        torch.cuda.empty_cache()
        gc.collect()
        print(f"  Pretrained checkpoint fi={ck_fi:2d} (t_k={f.t_k}) x 3 seeds | elapsed={time.perf_counter()-t0:.1f}s, RSS={tree_rss_gib():.2f}GiB", flush=True)

    # Pre-compute synthetic labels for NegCtrl-shuffle & PC-1 (strictly causal on 2020–2022 rows)
    y_shuf = _shuffle_y_within_day(y_rank5, did24, seed=SEED + 3333)
    y_pc1_a = _make_pc1_labels(X24, did24, grp24, y_rank5, mode="sw_l1")
    y_pc1_b = _make_pc1_labels(X24, did24, grp24, y_rank5, mode="feat_group")

    def _run_variant(variant: str, y_target: np.ndarray, *, use_pretrain: bool = True, epochs: int = 2) -> np.ndarray:
        t_v = time.perf_counter()
        preds_acc = np.zeros(len(span_idx), dtype=np.float64)
        need_gstats = (variant == "n4_grp_stats")
        need_wrong_pool = (variant == "n5b_wrong_day")

        for fi, f in enumerate(folds):
            ck_fi = (fi // 6) * 6
            _, pre_mu, pre_sd = pre_cache[(ck_fi, 0)]
            tr_idx, _ = select_train_indices(rd24, led24, el24, np.isfinite(y_target), f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)

            xn_tr, xna_tr, _, _ = prepare_nn_inputs(np.asarray(X24[tr_idx], dtype=np.float32), xmkt24[tr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
            xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X24[pr_idx], dtype=np.float32), xmkt24[pr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
            gs_tr = compute_within_day_group_stats(xn_tr[:, :89], did24[tr_idx], grp24[tr_idx]) if need_gstats else None
            gs_pr = compute_within_day_group_stats(xn_pr[:, :89], did24[pr_idx], grp24[pr_idx]) if need_gstats else None

            ds_tr = N5DayDataset(xn_tr, xna_tr, did24[tr_idx], y_target[tr_idx], grp24[tr_idx], grp_stats=gs_tr, device="cuda")
            del xn_tr, xna_tr, gs_tr

            wrong_pool = (ds_tr.x_num, ds_tr.x_nan, ds_tr.day_starts, ds_tr.day_ends) if need_wrong_pool else None

            p_fold = np.zeros(len(pr_idx), dtype=np.float64)
            for si, sd_val in enumerate(N5_SEEDS):
                init_st = pre_cache[(ck_fi, si)][0] if use_pretrain else None
                m = train_n5_model(
                    ds_tr, trunk_cfg, variant,
                    init_trunk_state=init_st,
                    l2_sp_lambda=1e-2 if use_pretrain else 0.0,
                    lr_trunk=float(best_params["lr"]) * (0.30 if use_pretrain else 1.0),
                    lr_cs=float(best_params["lr"]),
                    cs_weight_decay=float(best_params["weight_decay"]),
                    epochs=epochs,
                    days_per_step=4,
                    seed=int(sd_val) + fi * 19,
                )
                p_fold += predict_n5_model(
                    m, xn_pr, xna_pr, did24[pr_idx], grp24[pr_idx],
                    grp_stats=gs_pr, wrong_day_pool=wrong_pool, seed=int(sd_val) + fi * 19, device="cuda"
                ).astype(np.float64) / float(len(N5_SEEDS))
                del m

            preds_acc[pos_map[pr_idx]] = p_fold
            del ds_tr, xn_pr, xna_pr, gs_pr
            torch.cuda.empty_cache()

        gc.collect()
        enforce_tree_limit()
        elapsed = round(time.perf_counter() - t_v, 1)
        log_attempt("l7_nnopt_n5_controls", {"variant": variant, "elapsed_sec": elapsed, "n_folds": len(folds)}, idea_id="I046", fits=len(folds) * len(N5_SEEDS), max_date_read=CTRL_END)
        print(f"  [DONE {variant:18s}] 18 folds x 3 seeds in {elapsed:5.1f}s (RSS={tree_rss_gib():.2f}GiB)", flush=True)
        return preds_acc.astype(np.float32)

    # Step B: Run all real & control variants on selection span + fold 2022 (367 days, 3 seeds each)
    print("\n[N5 Controls] Step B: Running N4 baseline, explicit group stats, N5a/N5b, & all 7 controls...", flush=True)
    preds: dict[str, np.ndarray] = {}
    # Real labels
    for v in [
        "n4_base", "n4_grp_stats",
        "n5a", "n5a_self_placebo", "n5a_swap", "n5a_perm_nbr",
        "n5b", "n5b_self_placebo", "n5b_wrong_day", "n5b_perm_nbr",
    ]:
        preds[v] = _run_variant(v, y_rank5, use_pretrain=True, epochs=2)

    # NegCtrl-shuffle (labels shuffled within day -> trained from scratch on shuffled labels to test zero leak!)
    for v in ["n4_shuf", "n5a_shuf", "n5b_shuf"]:
        preds[v] = _run_variant(v, y_shuf, use_pretrain=False, epochs=2)

    # PC-1 positive control (planted within-group leader-follower signal -> trained from scratch so N4 cannot memorize)
    preds["n4_pc1_a"] = _run_variant("n4_pc1_a", y_pc1_a, use_pretrain=False, epochs=3)
    preds["n5a_pc1"] = _run_variant("n5a_pc1", y_pc1_a, use_pretrain=False, epochs=3)
    preds["n4_pc1_b"] = _run_variant("n4_pc1_b", y_pc1_b, use_pretrain=False, epochs=3)
    preds["n5b_pc1"] = _run_variant("n5b_pc1", y_pc1_b, use_pretrain=False, epochs=3)

    # Step C: Evaluate every single control + Q3-Q5 liquidity & ex-BSE breakdowns
    d_sp = did24[span_idx]
    y_sp = y_raw5[span_idx]
    y_shuf_sp = y_shuf[span_idx].astype(np.float64)
    y_pc1_a_sp = y_pc1_a[span_idx].astype(np.float64)
    y_pc1_b_sp = y_pc1_b[span_idx].astype(np.float64)
    m_q35 = q35_mask24[span_idx]
    m_ex_bse = ~is_bse24[span_idx]
    m_sel_only = (rd24[span_idx] <= np.datetime64("2021-12-31", "D"))

    def _eval_variant_controls(tag: str) -> dict[str, Any]:
        is_a = (tag == "N5a")
        k_main = "n5a" if is_a else "n5b"
        k_self = "n5a_self_placebo" if is_a else "n5b_self_placebo"
        k_shuf = "n5a_shuf" if is_a else "n5b_shuf"
        k_neg4 = "n5a_swap" if is_a else "n5b_wrong_day"
        k_perm = "n5a_perm_nbr" if is_a else "n5b_perm_nbr"
        k_pc1 = "n5a_pc1" if is_a else "n5b_pc1"
        k_pc1_base = "n4_pc1_a" if is_a else "n4_pc1_b"
        y_pc1_use = y_pc1_a_sp if is_a else y_pc1_b_sp

        # Main & breakdowns (All, Q3-Q5, ex-BSE, selection-only)
        vs_n4_all = _paired_ic_summary(d_sp, preds[k_main], preds["n4_base"], y_sp)
        vs_n4_q35 = _paired_ic_summary(d_sp, preds[k_main], preds["n4_base"], y_sp, mask=m_q35)
        vs_n4_exb = _paired_ic_summary(d_sp, preds[k_main], preds["n4_base"], y_sp, mask=m_ex_bse)
        vs_n4_sel = _paired_ic_summary(d_sp, preds[k_main], preds["n4_base"], y_sp, mask=m_sel_only)

        # Control 1: Self-only placebo (`N5 - placebo` must carry the effect: positive & significant)
        c1_self = _paired_ic_summary(d_sp, preds[k_main], preds[k_self], y_sp)
        c1_self_q35 = _paired_ic_summary(d_sp, preds[k_main], preds[k_self], y_sp, mask=m_q35)
        c1_self_exb = _paired_ic_summary(d_sp, preds[k_main], preds[k_self], y_sp, mask=m_ex_bse)
        c1_pass = bool((c1_self["delta"] > 0.0) and (c1_self["t"] > 1.96) and (vs_n4_all["delta"] > 0.0))

        # Control 2: Beat N4 + explicit group mean/std features
        c2_grp = _paired_ic_summary(d_sp, preds[k_main], preds["n4_grp_stats"], y_sp)
        c2_grp_q35 = _paired_ic_summary(d_sp, preds[k_main], preds["n4_grp_stats"], y_sp, mask=m_q35)
        c2_grp_exb = _paired_ic_summary(d_sp, preds[k_main], preds["n4_grp_stats"], y_sp, mask=m_ex_bse)
        c2_pass = bool((c2_grp["delta"] > 0.0) and (c2_grp["t"] > 1.96))

        # Control 3: NegCtrl-shuffle (`|t| < 2` and `|ΔIC| <= 0.0005`)
        c3_shuf = _paired_ic_summary(d_sp, preds[k_shuf], preds["n4_shuf"], y_shuf_sp)
        c3_pass = bool(abs(c3_shuf["t"]) < 2.0 and abs(c3_shuf["delta"]) <= 0.0005 and abs(c3_shuf["t_a"]) < 2.0)

        # Control 4/5: NegCtrl-swap (N5a) / NegCtrl-wrong-day (N5b) vs self-placebo & vs N4_base: `ΔIC in [-0.001, +0.0005]` and `|t| < 2`
        c4_vs_self = _paired_ic_summary(d_sp, preds[k_neg4], preds[k_self], y_sp)
        c4_vs_n4 = _paired_ic_summary(d_sp, preds[k_neg4], preds["n4_base"], y_sp)
        c4_pass = bool((-0.001 <= c4_vs_self["delta"] <= 0.0005) and (abs(c4_vs_self["t"]) < 2.0))

        # Control 6: Permuted-neighbour features (`ΔIC in [-0.001, +0.0005]` and `|t| < 2`)
        c6_vs_self = _paired_ic_summary(d_sp, preds[k_perm], preds[k_self], y_sp)
        c6_vs_n4 = _paired_ic_summary(d_sp, preds[k_perm], preds["n4_base"], y_sp)
        c6_pass = bool((-0.001 <= c6_vs_self["delta"] <= 0.0005) and (abs(c6_vs_self["t"]) < 2.0))

        # Control 7: PC-1 planted within-group lead-lag signal (`t > 5`)
        c7_pc1 = _paired_ic_summary(d_sp, preds[k_pc1], preds[k_pc1_base], y_pc1_use)
        c7_pass = bool(c7_pc1["t"] > 5.0 and c7_pc1["delta"] > 0.0)

        checks = {
            "C1_self_only_placebo": {"pass": c1_pass, "all": c1_self, "q3_q5": c1_self_q35, "ex_bse": c1_self_exb},
            "C2_beat_explicit_grp_stats": {"pass": c2_pass, "all": c2_grp, "q3_q5": c2_grp_q35, "ex_bse": c2_grp_exb},
            "C3_negctrl_shuffle": {"pass": c3_pass, "all": c3_shuf},
            "C4_negctrl_swap_or_wrong_day": {"pass": c4_pass, "vs_self": c4_vs_self, "vs_n4": c4_vs_n4},
            "C6_permuted_neighbour": {"pass": c6_pass, "vs_self": c6_vs_self, "vs_n4": c6_vs_n4},
            "C7_pc1_planted_signal": {"pass": c7_pass, "all": c7_pc1},
        }
        all_pass = all(v["pass"] for v in checks.values())
        failed = [k for k, v in checks.items() if not v["pass"]]
        return {
            "variant": tag,
            "all_controls_passed": all_pass,
            "status": "PASSED_PROCEED_2022_2024" if all_pass else f"CLOSED_FAILED_CONTROLS({','.join(failed)})",
            "failed_controls": failed,
            "vs_n4_base": {"all": vs_n4_all, "q3_q5": vs_n4_q35, "ex_bse": vs_n4_exb, "sel_only": vs_n4_sel},
            "controls": checks,
        }

    res_a = _eval_variant_controls("N5a")
    res_b = _eval_variant_controls("N5b")
    n4_grp_vs_base = {
        "all": _paired_ic_summary(d_sp, preds["n4_grp_stats"], preds["n4_base"], y_sp),
        "q3_q5": _paired_ic_summary(d_sp, preds["n4_grp_stats"], preds["n4_base"], y_sp, mask=m_q35),
        "ex_bse": _paired_ic_summary(d_sp, preds["n4_grp_stats"], preds["n4_base"], y_sp, mask=m_ex_bse),
    }

    for r in (res_a, res_b):
        print(f"\n=== {r['variant']} CONTROL VERDICT: {r['status']} ===", flush=True)
        print(f"  vs N4_base (All / Q3-Q5 / ex-BSE): {r['vs_n4_base']['all']['delta']:+.5f} (t={r['vs_n4_base']['all']['t']:+.2f}) / "
              f"{r['vs_n4_base']['q3_q5']['delta']:+.5f} (t={r['vs_n4_base']['q3_q5']['t']:+.2f}) / "
              f"{r['vs_n4_base']['ex_bse']['delta']:+.5f} (t={r['vs_n4_base']['ex_bse']['t']:+.2f})", flush=True)
        for ck, cv in r["controls"].items():
            st = cv.get("all", cv.get("vs_self"))
            print(f"  - {ck:28s}: {'PASS' if cv['pass'] else 'FAIL'} | delta={st['delta']:+.5f}, t={st['t']:+.2f} (ic_a={st['ic_a']:.5f})", flush=True)

    # Step D: ONLY if N5a or N5b passed ALL 7 controls, run it across full 2022–2024 (monthly, 3 seeds)!
    test_runs: dict[str, Any] = {}
    for tag, res_obj, var_key in [("N5a_expanding_M", res_a, "n5a"), ("N5b_expanding_M", res_b, "n5b")]:
        if not res_obj["all_controls_passed"]:
            continue
        out_p = PREDS_DIR / f"{tag}.parquet"
        print(f"\n[N5 PASSED!] Running {tag} across full 2022–2024 (36 monthly refits x 3 seeds)...", flush=True)
        t_f = time.perf_counter()
        folds_test = build_refit_schedule(np.unique(rd24), TEST_START, TEST_END, step="monthly")
        t_mask = (rd24 >= np.datetime64(TEST_START, "D")) & (rd24 <= np.datetime64(TEST_END, "D")) & el24
        t_idx = np.flatnonzero(t_mask)
        t_pos = np.full(len(meta24), -1, dtype=np.int32)
        t_pos[t_idx] = np.arange(len(t_idx), dtype=np.int32)
        p_test = np.zeros(len(t_idx), dtype=np.float64)

        pre_t: dict[int, tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]] = {}
        for fi, f in enumerate(folds_test):
            if fi % 6 == 0:
                tr_exp, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
                X_pre = np.vstack([X19_sub, np.asarray(X24[tr_exp], dtype=np.float32)])
                xm_pre = np.vstack([xmkt19_sub, xmkt24[tr_exp]])
                y_pre = np.vstack([y19_sub, y_rank5[tr_exp, None]])
                d_pre = np.concatenate([did19, did24[tr_exp]])
                xn_p, xna_p, pre_mu, pre_sd = prepare_nn_inputs(X_pre, xm_pre, fit_stats=True, out_dtype=np.float16)
                del X_pre, xm_pre
                gpu_pre = GPUDayPackedDataset(xn_p, xna_p, d_pre, y_pre, device="cuda")
                del xn_p, xna_p, y_pre, d_pre
                for si, sd_val in enumerate(N5_SEEDS):
                    cfg_p = TabularNNConfig(
                        n_num_features=95, n_nan_features=89, plr_freq=4,
                        depth=trunk_cfg.depth, width=trunk_cfg.width, dropout=trunk_cfg.dropout,
                        n_members=1, multi_task=False, loss_type=trunk_cfg.loss_type,
                        lr=trunk_cfg.lr, weight_decay=trunk_cfg.weight_decay,
                        epochs=2, days_per_batch=4, seed=int(sd_val) + 1000 + fi,
                    )
                    m_pre, _ = train_tabular_nn(gpu_pre, cfg_p)
                    pre_t[si] = ({k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()}, pre_mu.copy(), pre_sd.copy())
                    del m_pre
                del gpu_pre
                torch.cuda.empty_cache()
                gc.collect()

            _, pre_mu, pre_sd = pre_t[0]
            tr_idx, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)
            xn_tr, xna_tr, _, _ = prepare_nn_inputs(np.asarray(X24[tr_idx], dtype=np.float32), xmkt24[tr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
            xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X24[pr_idx], dtype=np.float32), xmkt24[pr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
            ds_tr = N5DayDataset(xn_tr, xna_tr, did24[tr_idx], y_rank5[tr_idx], grp24[tr_idx], device="cuda")
            del xn_tr, xna_tr
            p_fold = np.zeros(len(pr_idx), dtype=np.float64)
            for si, sd_val in enumerate(N5_SEEDS):
                m = train_n5_model(
                    ds_tr, trunk_cfg, var_key,
                    init_trunk_state=pre_t[si][0], l2_sp_lambda=1e-2,
                    lr_trunk=float(best_params["lr"]) * 0.30, lr_cs=float(best_params["lr"]),
                    cs_weight_decay=float(best_params["weight_decay"]), epochs=2, days_per_step=4, seed=int(sd_val) + 2000 + fi,
                )
                p_fold += predict_n5_model(m, xn_pr, xna_pr, did24[pr_idx], grp24[pr_idx], seed=int(sd_val) + 2000 + fi, device="cuda") / float(len(N5_SEEDS))
                del m
            p_test[t_pos[pr_idx]] = p_fold
            del ds_tr, xn_pr, xna_pr
            torch.cuda.empty_cache()

        df_out = pl.DataFrame({
            "symbol": meta24["symbol"][t_idx],
            "date": meta24["date"][t_idx],
            "day_id": meta24["day_id"][t_idx],
            "prediction": p_test.astype(np.float32),
        })
        assert_max_date_le_2024(df_out, f"nnopt_{tag}")
        df_out.write_parquet(out_p, compression="zstd")
        test_runs[tag] = {"parquet": str(out_p), "elapsed_sec": round(time.perf_counter() - t_f, 1)}
        log_attempt("l7_nnopt_n5_test", test_runs[tag], idea_id="I046", fits=len(folds_test) * len(N5_SEEDS), max_date_read=TEST_END)

    out = {
        "ctrl_span": f"{CTRL_START.isoformat()}..{CTRL_END.isoformat()}",
        "n_folds_ctrl": len(folds),
        "n_days_ctrl": int(len(np.unique(d_sp))),
        "n_seeds": len(N5_SEEDS),
        "n4_grp_stats_vs_n4_base": n4_grp_vs_base,
        "N5a": res_a,
        "N5b": res_b,
        "test_runs": test_runs,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    N5_CTRL_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n[N5 Controls DONE] Saved {N5_CTRL_JSON} in {out['elapsed_sec']/60.0:.1f} min.", flush=True)
    return out


if __name__ == "__main__":
    run_n5_controls_and_conditional_test()
