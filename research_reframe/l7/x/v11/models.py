"""Cross-sectional neural architectures for L7 Module X Amendment v1.1: G0, G1, G2-full, G2-graph.

All four models share:
- Identical per-stock input representation `[x_std (89), x_miss (89), mkt_stats (178), PIT SW-L1 emb (8)]`
- Identical 3-layer width-128 `PerStockTrunk`
- Matched total parameter budget (~289k–292k, within +-2% across all 4 models)
- Strict day independence (zero forward/backward cross-day mixing), exact padding invariance,
  exact within-day permutation equivariance, and strict NULL/singleton SW-L1 isolation.

Candidates:
- G0:       Per-stock MLP baseline (no cross-stock mixing)
- G1:       DeepSets baseline (market, size group, PIT SW-L1 mean & std)
- G2-full:  Full multi-head self-attention over the full same-day cross-section via PyTorch SDPA
            (FlashAttention / memory-efficient O(N) memory in bf16; zero padding on B=1, per-day
            unpadded slice fallback when padding is present).
- G2-graph: Multi-relational sparse graph attention over:
            (1) top-k=20 causal trailing-60d co-movement neighbours (+ self) with learned per-head
                attention bias `f_corr(corr_{ij}, is_same_sw_{ij})`, AND
            (2) exact same-SW-L1 industry edges (`sw_i == sw_j > 0`, group size >= 2) as a second
                relation type (strictly zero for NULL/unseen/singleton industries).
"""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import DeepSetsContext, PerStockTrunk, count_parameters
from .config import ATTN_DIM, ATTN_HEADS, ATTN_LAYERS, DROPOUT, IND_EMB_DIM, N_FEATURES, TRUNK_DIM, TRUNK_LAYERS

V11ModelName = Literal["G0", "G1", "G2-full", "G2-graph"]


class FullCrossSectionAttnBlock(nn.Module):
    """Full multi-head self-attention block over a day's entire cross-section (`O(N)` memory via SDPA).

    Uses unpadded `[1, H, N_valid, d_h]` SDPA calls with `attn_mask=None` so PyTorch dispatches
    directly to FlashAttention-2 / cuDNN SDPA in bf16 while guaranteeing exact padding invariance
    and strict day independence even when `B > 1` with ragged padding.
    """

    def __init__(
        self,
        d_model: int = ATTN_DIM,
        num_heads: int = ATTN_HEADS,
        ffn_dim: int = 256,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout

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

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D], valid_mask: [B, N] bool
        bsz, n_stocks, d_dim = x.shape
        drop_p = self.dropout_p if self.training else 0.0

        if bool(valid_mask.all()):
            # Fast path (zero padding, e.g. B=1 full day): direct FlashAttention SDPA
            q = self.q_proj(x).view(bsz, n_stocks, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, n_stocks, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, n_stocks, self.num_heads, self.head_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_stocks, d_dim)
        else:
            # Exact per-day unpadded path: zero padding leakage & zero cross-day mixing
            attn_out = torch.zeros_like(x)
            for b in range(bsz):
                idx = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
                n_v = idx.numel()
                if n_v == 0:
                    continue
                xb = x[b, idx].unsqueeze(0)  # [1, n_v, D]
                q = self.q_proj(xb).view(1, n_v, self.num_heads, self.head_dim).transpose(1, 2)
                k = self.k_proj(xb).view(1, n_v, self.num_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(xb).view(1, n_v, self.num_heads, self.head_dim).transpose(1, 2)
                ob = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p)
                ob = ob.transpose(1, 2).contiguous().view(n_v, d_dim)
                attn_out[b, idx] = ob.to(attn_out.dtype)

        h = self.norm1(x + self.drop(self.o_proj(attn_out)))
        out = self.norm2(h + self.ffn(h))
        return out * valid_mask.unsqueeze(-1).to(out.dtype)


class RelationalGraphAttnBlock(nn.Module):
    """Multi-relational within-day graph attention block for G2-graph.

    Relation 1 (Co-movement graph):
        Attention restricted to `{self} U top-k trailing-60d correlation neighbours` with a
        learned per-head attention bias `corr_bias_mlp([nbr_corr, is_same_sw])` plus `self_bias`.
    Relation 2 (Industry graph):
        Exact within-day multi-head self-attention restricted to same PIT SW-L1 industry peers
        (`sw_i == sw_j > 0`, group size >= 2; strictly 0 for NULL/unseen/singleton industries).
    """

    def __init__(
        self,
        d_model: int = ATTN_DIM,
        num_heads: int = ATTN_HEADS,
        ffn_dim: int = 224,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout_p = dropout

        # Relation 1: co-movement top-k neighbours (+ self)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_corr = nn.Linear(d_model, d_model)
        self.v_corr = nn.Linear(d_model, d_model)
        self.o_corr = nn.Linear(d_model, d_model)
        self.corr_bias_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, num_heads),
        )
        self.self_bias = nn.Parameter(torch.zeros(num_heads))

        # Relation 2: same-SW-L1 industry peers
        self.k_ind = nn.Linear(d_model, d_model)
        self.v_ind = nn.Linear(d_model, d_model)
        self.o_ind = nn.Linear(d_model, d_model)
        self.ind_gate = nn.Parameter(torch.tensor(0.5))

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

    def _comovement_branch(
        self,
        q_all: torch.Tensor,       # [B, N, H, d_h]
        x: torch.Tensor,           # [B, N, D]
        sw_id: torch.Tensor,       # [B, N] long
        valid_mask: torch.Tensor,  # [B, N] bool
        nbr_idx: torch.Tensor,     # [B, N, K] long (-1 = invalid)
        nbr_corr: torch.Tensor,    # [B, N, K] float
    ) -> torch.Tensor:
        bsz, n_stocks, d_dim = x.shape
        k_nbrs = nbr_idx.shape[2]

        k_all = self.k_corr(x)  # [B, N, D]
        v_all = self.v_corr(x)  # [B, N, D]

        safe_idx = nbr_idx.clamp(min=0, max=max(n_stocks - 1, 0))
        b_idx = torch.arange(bsz, device=x.device).view(bsz, 1, 1)

        # Target validity: edge present AND source valid AND target valid
        tgt_valid = valid_mask[b_idx, safe_idx]  # [B, N, K]
        nbr_valid = (nbr_idx >= 0) & valid_mask.unsqueeze(-1) & tgt_valid

        k_nbr = k_all[b_idx, safe_idx]  # [B, N, K, D]
        v_nbr = v_all[b_idx, safe_idx]  # [B, N, K, D]

        # Prepend self as slot 0 -> [B, N, 1+K, H, d_h]
        k_cat = torch.cat([k_all.unsqueeze(2), k_nbr], dim=2).view(bsz, n_stocks, 1 + k_nbrs, self.num_heads, self.head_dim)
        v_cat = torch.cat([v_all.unsqueeze(2), v_nbr], dim=2).view(bsz, n_stocks, 1 + k_nbrs, self.num_heads, self.head_dim)

        # Scaled dot-product logits in float32 for numerical stability under bf16
        logits = (q_all.unsqueeze(2).float() * k_cat.float()).sum(dim=-1) * self.scale  # [B, N, 1+K, H]

        # Learned correlation attention bias (per-head function of trailing correlation + same_sw flag)
        sw_nbr = sw_id[b_idx, safe_idx]  # [B, N, K]
        same_sw = ((sw_id.unsqueeze(-1) == sw_nbr) & (sw_id.unsqueeze(-1) > 0) & nbr_valid).to(x.dtype)
        corr_clean = torch.where(nbr_valid, nbr_corr.to(x.dtype), torch.zeros_like(nbr_corr, dtype=x.dtype))
        edge_feat = torch.stack([corr_clean, same_sw], dim=-1)  # [B, N, K, 2]
        nbr_bias = self.corr_bias_mlp(edge_feat).float()  # [B, N, K, H]
        self_bias = self.self_bias.float().view(1, 1, 1, self.num_heads).expand(bsz, n_stocks, 1, self.num_heads)
        bias = torch.cat([self_bias, nbr_bias], dim=2)  # [B, N, 1+K, H]

        logits = logits + bias
        self_valid = torch.ones((bsz, n_stocks, 1), dtype=torch.bool, device=x.device)
        edge_valid = torch.cat([self_valid, nbr_valid], dim=2)  # [B, N, 1+K]
        logits = logits.masked_fill(~edge_valid.unsqueeze(-1), -1e9)

        attn = F.softmax(logits, dim=2)  # [B, N, 1+K, H]
        if self.training and self.dropout_p > 0.0:
            attn = F.dropout(attn, p=self.dropout_p, training=True)

        out = (attn.to(v_cat.dtype).unsqueeze(-1) * v_cat).sum(dim=2).reshape(bsz, n_stocks, d_dim)
        return self.o_corr(out) * valid_mask.unsqueeze(-1).to(out.dtype)

    def _industry_branch(
        self,
        q_all: torch.Tensor,       # [B, N, H, d_h]
        x: torch.Tensor,           # [B, N, D]
        sw_id: torch.Tensor,       # [B, N] long
        valid_mask: torch.Tensor,  # [B, N] bool
    ) -> torch.Tensor:
        """Exact within-day block-diagonal SDPA over same PIT SW-L1 industry (`sw_id > 0`, size >= 2)."""
        bsz, n_stocks, d_dim = x.shape
        k_all = self.k_ind(x).view(bsz, n_stocks, self.num_heads, self.head_dim)
        v_all = self.v_ind(x).view(bsz, n_stocks, self.num_heads, self.head_dim)
        drop_p = self.dropout_p if self.training else 0.0

        out_full = torch.zeros_like(x)
        for b in range(bsz):
            active_mask = valid_mask[b] & (sw_id[b] > 0)
            pos = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            if pos.numel() < 2:
                continue

            g_ids = sw_id[b, pos]
            order = torch.argsort(g_ids)
            pos_s = pos[order]
            g_s = g_ids[order]

            _, counts = torch.unique_consecutive(g_s, return_counts=True)
            keep_g = counts >= 2
            if not bool(keep_g.any()):
                continue

            # Compute start offsets of all groups, keep only multi-member industries (size >= 2)
            ends = torch.cumsum(counts, dim=0)
            starts = ends - counts
            v_starts = starts[keep_g]
            v_counts = counts[keep_g]
            m_groups = int(v_counts.numel())
            l_max = int(v_counts.max().item())

            # Vectorized pack into [M, L_max]
            col_idx = torch.arange(l_max, device=x.device).unsqueeze(0)  # [1, L_max]
            blk_valid = col_idx < v_counts.unsqueeze(1)  # [M, L_max]
            flat_offset = (v_starts.unsqueeze(1) + col_idx).clamp(max=pos_s.numel() - 1)
            blk_pos = pos_s[flat_offset]  # [M, L_max] stock indices on day b

            q_blk = q_all[b, blk_pos].permute(0, 2, 1, 3)  # [M, H, L_max, d_h]
            k_blk = k_all[b, blk_pos].permute(0, 2, 1, 3)
            v_blk = v_all[b, blk_pos].permute(0, 2, 1, 3)
            attn_mask = blk_valid[:, None, None, :]  # [M, 1, 1, L_max]

            ob = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, attn_mask=attn_mask, dropout_p=drop_p)
            ob = ob.permute(0, 2, 1, 3).contiguous().view(m_groups, l_max, d_dim)

            # Scatter valid positions back to day b
            out_full[b, blk_pos[blk_valid]] = ob[blk_valid].to(out_full.dtype)

        return self.o_ind(out_full) * valid_mask.unsqueeze(-1).to(out_full.dtype)

    def forward(
        self,
        x: torch.Tensor,           # [B, N, D]
        sw_id: torch.Tensor,       # [B, N] long
        valid_mask: torch.Tensor,  # [B, N] bool
        nbr_idx: torch.Tensor,     # [B, N, K] long
        nbr_corr: torch.Tensor,    # [B, N, K] float
    ) -> torch.Tensor:
        bsz, n_stocks, _ = x.shape
        q_all = self.q_proj(x).view(bsz, n_stocks, self.num_heads, self.head_dim)

        o_corr = self._comovement_branch(q_all, x, sw_id, valid_mask, nbr_idx, nbr_corr)
        o_ind = self._industry_branch(q_all, x, sw_id, valid_mask)
        combined = o_corr + self.ind_gate * o_ind

        h = self.norm1(x + self.drop(combined))
        out = self.norm2(h + self.ffn(h))
        return out * valid_mask.unsqueeze(-1).to(out.dtype)


class V11CrossSectionModel(nn.Module):
    """Unified wrapper for G0, G1, G2-full, and G2-graph sharing trunk & ~291k param budget."""

    def __init__(
        self,
        model_name: V11ModelName,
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
        elif model_name == "G2-full":
            self.deepsets = DeepSetsContext(max_size_groups=4, n_sw_embeddings=n_sw_embeddings)
            self.pre_attn = nn.Sequential(
                nn.Linear(7 * TRUNK_DIM, ATTN_DIM),
                nn.LayerNorm(ATTN_DIM),
                nn.GELU(),
            )
            self.attn_layers = nn.ModuleList(
                [
                    FullCrossSectionAttnBlock(
                        d_model=ATTN_DIM,
                        num_heads=ATTN_HEADS,
                        ffn_dim=256,
                        dropout=dropout,
                    )
                    for _ in range(ATTN_LAYERS)
                ]
            )
            self.head = nn.Sequential(
                nn.Linear(ATTN_DIM, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(192, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(192, 1),
            )
        elif model_name == "G2-graph":
            self.deepsets = DeepSetsContext(max_size_groups=4, n_sw_embeddings=n_sw_embeddings)
            self.pre_graph = nn.Sequential(
                nn.Linear(7 * TRUNK_DIM, ATTN_DIM),
                nn.LayerNorm(ATTN_DIM),
                nn.GELU(),
            )
            self.graph_layers = nn.ModuleList(
                [
                    RelationalGraphAttnBlock(
                        d_model=ATTN_DIM,
                        num_heads=ATTN_HEADS,
                        ffn_dim=224,
                        dropout=dropout,
                    )
                    for _ in range(ATTN_LAYERS)
                ]
            )
            self.head = nn.Sequential(
                nn.Linear(ATTN_DIM, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(160, 160),
                nn.LayerNorm(160),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(160, 1),
            )
        else:
            raise ValueError(f"Unknown v1.1 model_name: {model_name}")

    def forward(
        self,
        x_std: torch.Tensor,                  # [B, N, F]
        x_miss: torch.Tensor,                 # [B, N, F]
        mkt_stats: torch.Tensor,              # [B, 2F]
        sw_id: torch.Tensor,                  # [B, N] long
        size_id: torch.Tensor,                # [B, N] long
        valid_mask: torch.Tensor,             # [B, N] bool
        nbr_idx: torch.Tensor | None = None,  # [B, N, K] long (required for G2-graph)
        nbr_corr: torch.Tensor | None = None, # [B, N, K] float (required for G2-graph)
    ) -> torch.Tensor:
        """Return per-stock scalar predictions `[B, N]` (0.0 at padded positions)."""
        h = self.trunk(x_std, x_miss, mkt_stats, sw_id, valid_mask)
        if self.model_name == "G0":
            out = self.head(h).squeeze(-1)
        elif self.model_name == "G1":
            ctx = self.deepsets(h, valid_mask, size_id, sw_id)
            out = self.head(ctx).squeeze(-1)
        elif self.model_name == "G2-full":
            ctx = self.deepsets(h, valid_mask, size_id, sw_id)
            z = self.pre_attn(ctx) * valid_mask.unsqueeze(-1).to(ctx.dtype)
            for layer in self.attn_layers:
                z = layer(z, valid_mask)
            out = self.head(z).squeeze(-1)
        elif self.model_name == "G2-graph":
            if nbr_idx is None or nbr_corr is None:
                raise ValueError("G2-graph requires nbr_idx and nbr_corr inputs")
            ctx = self.deepsets(h, valid_mask, size_id, sw_id)
            z = self.pre_graph(ctx) * valid_mask.unsqueeze(-1).to(ctx.dtype)
            for layer in self.graph_layers:
                z = layer(z, sw_id, valid_mask, nbr_idx, nbr_corr)
            out = self.head(z).squeeze(-1)
        else:
            raise AssertionError(self.model_name)
        return out * valid_mask.to(out.dtype)


def build_v11_model(
    model_name: V11ModelName,
    n_sw_embeddings: int = 33,
    n_features: int = N_FEATURES,
    dropout: float = DROPOUT,
) -> V11CrossSectionModel:
    return V11CrossSectionModel(
        model_name=model_name,
        n_features=n_features,
        n_sw_embeddings=n_sw_embeddings,
        dropout=dropout,
    )


__all__ = [
    "FullCrossSectionAttnBlock",
    "RelationalGraphAttnBlock",
    "V11CrossSectionModel",
    "V11ModelName",
    "build_v11_model",
    "count_parameters",
]
