"""Cross-sectional neural architectures (G0, G1, G1b, G2) for L7 Module X.

All four models share:
- Identical per-stock input representation:
    [x_std (89), x_miss (89), day_mkt_stats (178), PIT SW-L1 embedding (8)] -> D_in = 364
- Identical 3-layer width-128 per-stock trunk (`PerStockTrunk`, LayerNorm + GELU + Dropout)
- Matched total parameter budget (~291k-293k params, well within +-10% parity)
- Strict day independence: ZERO cross-day mixing (batch dimension B is completely independent),
  strict padding invariance, strict within-day permutation equivariance, and strict exclusion
  of NULL/unseen industry (sw_id == 0) from industry pooling.

Model ladder:
- G0:  Per-stock MLP (trunk + per-stock 2-layer head; zero cross-stock interaction beyond day mkt_stats)
- G1:  Trunk + DeepSets pooled context (market, size group, PIT SW-L1 industry mean & std) + 2-layer head
- G1b: Trunk + DeepSets context + learned soft-group pooling (k=32 symmetric soft clusters) + 2-layer head
- G2:  Trunk + DeepSets context + 2x ISAB (m=128, 4 heads) attention over full same-day cross-section
"""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    DROPOUT,
    G1B_NUM_GROUPS,
    G2_ISAB_DIM,
    G2_NUM_HEADS,
    G2_NUM_INDUCING,
    G2_NUM_ISAB_LAYERS,
    IND_EMB_DIM,
    N_FEATURES,
    TRUNK_DIM,
    TRUNK_LAYERS,
)

ModelName = Literal["G0", "G1", "G1b", "G2"]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class PerStockTrunk(nn.Module):
    """Shared 3-layer per-stock MLP trunk identical across G0, G1, G1b, and G2."""

    def __init__(
        self,
        n_features: int = N_FEATURES,
        n_sw_embeddings: int = 33,
        ind_emb_dim: int = IND_EMB_DIM,
        trunk_dim: int = TRUNK_DIM,
        num_layers: int = TRUNK_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.ind_emb = nn.Embedding(n_sw_embeddings, ind_emb_dim, padding_idx=0)
        in_dim = n_features + n_features + (2 * n_features) + ind_emb_dim  # 89 + 89 + 178 + 8 = 364

        layers: list[nn.Module] = []
        d_prev = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(d_prev, trunk_dim))
            layers.append(nn.LayerNorm(trunk_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            d_prev = trunk_dim
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        x_std: torch.Tensor,       # [B, N, F]
        x_miss: torch.Tensor,      # [B, N, F]
        mkt_stats: torch.Tensor,   # [B, 2F]
        sw_id: torch.Tensor,       # [B, N] long
        valid_mask: torch.Tensor,  # [B, N] bool
    ) -> torch.Tensor:
        bsz, n_stocks, _ = x_std.shape
        mkt_exp = mkt_stats.unsqueeze(1).expand(bsz, n_stocks, -1)
        ind = self.ind_emb(sw_id.clamp(min=0, max=self.ind_emb.num_embeddings - 1))
        inp = torch.cat([x_std, x_miss, mkt_exp, ind], dim=-1)
        h = self.net(inp)
        return h * valid_mask.unsqueeze(-1).to(h.dtype)


class DeepSetsContext(nn.Module):
    """Parameter-free within-day DeepSets mean & std pooling over market, size group, and PIT SW-L1.

    Guarantees:
    - Batch dimension B (trading days) is strictly independent.
    - Padded positions (`valid_mask == False`) have zero contribution and zero output.
    - Missing / unseen group ID (`group_id == 0`, including NULL SW-L1) is strictly excluded from
      group pooling (never pools NULL stocks together) and receives zero group context.
    - Groups with < 2 valid members receive zero group context (matching l5/e0/features.py).
    - Computes moments in float32 for numerical stability under bf16 autocast.
    """

    def __init__(self, max_size_groups: int = 4, n_sw_embeddings: int = 33, eps: float = 1e-6) -> None:
        super().__init__()
        self.max_size_groups = max_size_groups
        self.n_sw_embeddings = n_sw_embeddings
        self.eps = eps

    def _pool_market(self, h_f32: torch.Tensor, valid_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h_f32: [B, N, D], valid_f32: [B, N, 1]
        cnt = valid_f32.sum(dim=1, keepdim=True)  # [B, 1, 1]
        ok = (cnt >= 2.0).to(torch.float32)
        denom = cnt.clamp(min=1.0)
        mean = (h_f32 * valid_f32).sum(dim=1, keepdim=True) / denom
        diff = (h_f32 - mean) * valid_f32
        var = (diff * diff).sum(dim=1, keepdim=True) / (cnt - 1.0).clamp(min=1.0)
        std = torch.sqrt(var.clamp(min=0.0) + self.eps)
        mean = (mean * ok).expand_as(h_f32) * valid_f32
        std = (std * ok).expand_as(h_f32) * valid_f32
        return mean, std

    def _pool_groups(
        self,
        h_f32: torch.Tensor,       # [B, N, D]
        valid_mask: torch.Tensor,  # [B, N] bool
        group_id: torch.Tensor,    # [B, N] long (0 = missing/excluded)
        n_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_stocks, d_dim = h_f32.shape
        # Only valid stocks with group_id > 0 participate
        gid = torch.where(valid_mask, group_id, torch.zeros_like(group_id)).clamp(min=0, max=n_groups - 1)
        active = (valid_mask & (gid > 0)).to(torch.float32).unsqueeze(-1)  # [B, N, 1]
        idx_exp = gid.unsqueeze(-1).expand(bsz, n_stocks, d_dim)

        # Group counts [B, G, 1]
        cnt = torch.zeros((bsz, n_groups, 1), device=h_f32.device, dtype=torch.float32)
        cnt.scatter_add_(1, gid.unsqueeze(-1), active)
        cnt[:, 0, :] = 0.0  # Group 0 strictly excluded

        # Group sums -> means [B, G, D]
        g_sum = torch.zeros((bsz, n_groups, d_dim), device=h_f32.device, dtype=torch.float32)
        g_sum.scatter_add_(1, idx_exp, h_f32 * active)
        g_sum[:, 0, :] = 0.0

        ok_g = (cnt >= 2.0).to(torch.float32)  # [B, G, 1]
        g_mean = (g_sum / cnt.clamp(min=1.0)) * ok_g

        # Gather mean back to stocks to compute stable centered variance
        stock_mean = torch.gather(g_mean, 1, idx_exp) * active
        diff = (h_f32 - stock_mean) * active
        g_sq = torch.zeros((bsz, n_groups, d_dim), device=h_f32.device, dtype=torch.float32)
        g_sq.scatter_add_(1, idx_exp, diff * diff)
        g_sq[:, 0, :] = 0.0
        g_var = g_sq / (cnt - 1.0).clamp(min=1.0)
        g_std = torch.sqrt(g_var.clamp(min=0.0) + self.eps) * ok_g

        stock_std = torch.gather(g_std, 1, idx_exp) * active
        return stock_mean, stock_std

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        size_id: torch.Tensor,
        sw_id: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = h.dtype
        h_f32 = h.float()
        valid_f32 = valid_mask.unsqueeze(-1).to(torch.float32)

        mkt_m, mkt_s = self._pool_market(h_f32, valid_f32)
        sz_m, sz_s = self._pool_groups(h_f32, valid_mask, size_id, self.max_size_groups)
        sw_m, sw_s = self._pool_groups(h_f32, valid_mask, sw_id, self.n_sw_embeddings)

        ctx = torch.cat([h_f32, mkt_m, mkt_s, sz_m, sz_s, sw_m, sw_s], dim=-1)
        return ctx.to(out_dtype)


class SoftGroupPool(nn.Module):
    """Learned symmetric soft-group pooling (k=32 groups) for G1b.

    Each stock i computes soft cluster membership `p_{i,g} = softmax_g(W h_i)` over k groups.
    Group summaries (weighted mean & std) are pooled strictly within each day b using `p_{i,g}`
    and broadcast back to stock i using the same `p_{i,g}` (no asymmetric query-key attention).
    """

    def __init__(self, d_dim: int = TRUNK_DIM, num_groups: int = G1B_NUM_GROUPS, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.eps = eps
        self.group_logits = nn.Linear(d_dim, num_groups)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        out_dtype = h.dtype
        h_f32 = h.float()
        valid_f32 = valid_mask.unsqueeze(-1).to(torch.float32)  # [B, N, 1]

        logits = self.group_logits(h).float()  # [B, N, K]
        w = F.softmax(logits, dim=-1) * valid_f32  # [B, N, K], padded stocks strictly 0

        mass = w.sum(dim=1)  # [B, K]
        ok = (mass > 1e-4).to(torch.float32).unsqueeze(-1)  # [B, K, 1]
        denom = mass.clamp(min=1e-6).unsqueeze(-1)  # [B, K, 1]

        mu = torch.einsum("bnk,bnd->bkd", w, h_f32) / denom  # [B, K, D]
        ex2 = torch.einsum("bnk,bnd->bkd", w, h_f32 * h_f32) / denom
        var = (ex2 - mu * mu).clamp(min=0.0)
        sd = torch.sqrt(var + self.eps) * ok
        mu = mu * ok

        sg_mean = torch.einsum("bnk,bkd->bnd", w, mu) * valid_f32
        sg_std = torch.einsum("bnk,bkd->bnd", w, sd) * valid_f32
        return torch.cat([sg_mean, sg_std], dim=-1).to(out_dtype)


class MAB(nn.Module):
    """Multihead Attention Block (Lee et al., 2019) using PyTorch SDPA with exact padding mask."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int | None = None,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout
        ffn_dim = ffn_dim or (2 * d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x_q: torch.Tensor,                      # [B, L_q, D]
        x_kv: torch.Tensor,                     # [B, L_k, D]
        key_valid_mask: torch.Tensor | None = None,  # [B, L_k] bool (True = valid, False = pad)
    ) -> torch.Tensor:
        bsz, l_q, _ = x_q.shape
        l_k = x_kv.shape[1]

        q = self.q_proj(x_q).view(bsz, l_q, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L_q, d_h]
        k = self.k_proj(x_kv).view(bsz, l_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_kv).view(bsz, l_k, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_valid_mask is not None:
            # PyTorch SDPA boolean mask: True = attend, False = masked out (-inf)
            attn_mask = key_valid_mask[:, None, None, :]  # [B, 1, 1, L_k]

        drop_p = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model)
        attn_out = self.drop(self.o_proj(attn_out))

        h = self.norm1(x_q + attn_out)
        out = self.norm2(h + self.ffn(h))
        return out


class ISAB(nn.Module):
    """Induced Set Attention Block (Lee et al., 2019): O(N * m) cross-sectional attention within each day."""

    def __init__(
        self,
        d_model: int = G2_ISAB_DIM,
        num_inducing: int = G2_NUM_INDUCING,
        num_heads: int = G2_NUM_HEADS,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(1, num_inducing, d_model))
        nn.init.xavier_uniform_(self.inducing)
        self.mab1 = MAB(d_model, num_heads, ffn_dim=2 * d_model, dropout=dropout)
        self.mab2 = MAB(d_model, num_heads, ffn_dim=2 * d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        ind = self.inducing.expand(bsz, -1, -1)
        h = self.mab1(ind, x, key_valid_mask=valid_mask)
        y = self.mab2(x, h, key_valid_mask=None)
        return y * valid_mask.unsqueeze(-1).to(y.dtype)


class CrossSectionModel(nn.Module):
    """Unified wrapper for G0, G1, G1b, and G2 sharing the exact same per-stock trunk and ~292k param budget."""

    def __init__(
        self,
        model_name: ModelName,
        n_features: int = N_FEATURES,
        n_sw_embeddings: int = 33,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.trunk = PerStockTrunk(
            n_features=n_features,
            n_sw_embeddings=n_sw_embeddings,
            ind_emb_dim=IND_EMB_DIM,
            trunk_dim=TRUNK_DIM,
            num_layers=TRUNK_LAYERS,
            dropout=dropout,
        )

        if model_name == "G0":
            # Per-stock 2-layer head matched to ~291k total params
            self.head = nn.Sequential(
                nn.Linear(TRUNK_DIM, 396),
                nn.LayerNorm(396),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(396, 396),
                nn.LayerNorm(396),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(396, 1),
            )
        elif model_name == "G1":
            self.deepsets = DeepSetsContext(max_size_groups=4, n_sw_embeddings=n_sw_embeddings)
            # 7 * 128 = 896 -> 192 -> 192 -> 1 (~291k total params)
            self.head = nn.Sequential(
                nn.Linear(7 * TRUNK_DIM, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(192, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(192, 1),
            )
        elif model_name == "G1b":
            self.deepsets = DeepSetsContext(max_size_groups=4, n_sw_embeddings=n_sw_embeddings)
            self.soft_groups = SoftGroupPool(d_dim=TRUNK_DIM, num_groups=G1B_NUM_GROUPS)
            # 9 * 128 = 1152 -> 160 -> 144 -> 1 (~293k total params)
            self.head = nn.Sequential(
                nn.Linear(9 * TRUNK_DIM, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(160, 144),
                nn.LayerNorm(144),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(144, 1),
            )
        elif model_name == "G2":
            self.deepsets = DeepSetsContext(max_size_groups=4, n_sw_embeddings=n_sw_embeddings)
            self.pre_isab = nn.Sequential(
                nn.Linear(7 * TRUNK_DIM, G2_ISAB_DIM),
                nn.LayerNorm(G2_ISAB_DIM),
                nn.GELU(),
            )
            self.isab_layers = nn.ModuleList(
                [
                    ISAB(
                        d_model=G2_ISAB_DIM,
                        num_inducing=G2_NUM_INDUCING,
                        num_heads=G2_NUM_HEADS,
                        dropout=dropout,
                    )
                    for _ in range(G2_NUM_ISAB_LAYERS)
                ]
            )
            self.head = nn.Sequential(
                nn.Linear(G2_ISAB_DIM, G2_ISAB_DIM),
                nn.LayerNorm(G2_ISAB_DIM),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(G2_ISAB_DIM, 1),
            )
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

    def forward(
        self,
        x_std: torch.Tensor,       # [B, N, F]
        x_miss: torch.Tensor,      # [B, N, F]
        mkt_stats: torch.Tensor,   # [B, 2F]
        sw_id: torch.Tensor,       # [B, N]
        size_id: torch.Tensor,     # [B, N]
        valid_mask: torch.Tensor,  # [B, N] bool
    ) -> torch.Tensor:
        """Return per-stock scalar predictions `[B, N]` (0.0 at padded positions)."""
        h = self.trunk(x_std, x_miss, mkt_stats, sw_id, valid_mask)
        if self.model_name == "G0":
            out = self.head(h).squeeze(-1)
        elif self.model_name == "G1":
            ctx = self.deepsets(h, valid_mask, size_id, sw_id)
            out = self.head(ctx).squeeze(-1)
        elif self.model_name == "G1b":
            ctx = self.deepsets(h, valid_mask, size_id, sw_id)
            sg = self.soft_groups(h, valid_mask)
            out = self.head(torch.cat([ctx, sg], dim=-1)).squeeze(-1)
        elif self.model_name == "G2":
            ctx = self.deepsets(h, valid_mask, size_id, sw_id)
            z = self.pre_isab(ctx) * valid_mask.unsqueeze(-1).to(ctx.dtype)
            for layer in self.isab_layers:
                z = layer(z, valid_mask)
            out = self.head(z).squeeze(-1)
        else:
            raise AssertionError(self.model_name)
        return out * valid_mask.to(out.dtype)


def build_model(
    model_name: ModelName,
    n_sw_embeddings: int = 33,
    n_features: int = N_FEATURES,
    dropout: float = DROPOUT,
) -> CrossSectionModel:
    return CrossSectionModel(
        model_name=model_name,
        n_features=n_features,
        n_sw_embeddings=n_sw_embeddings,
        dropout=dropout,
    )
