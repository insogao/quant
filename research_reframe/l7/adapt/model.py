"""L7 ADAPT (I042 + I073 + I076 / E062) — Shared Multi-Head Adaptive Architecture (§2).

Components:
- G2Encoder: Patch-Transformer over 250 daily bars (50 weekly patches, learned mask token for <250d history) -> s_long.
- G3Encoder: Hierarchical intraday encoder over 5 days x 4 pre-patched session patches (20 tokens, learned mask token) -> s_short.
- G1Compressor: K query slots cross-attending over strictly t-known context_t s_long with scale-invariant
  mean-pooled attention normalization + variable active PIT SW-L1 & ETF/macro tokens -> m_t + slot diversity penalty.
- G1Memory: Causal Transformer over m_{t-59..t} where past m_{t-59..t-1} are cached & stop-gradient (only day t backprops),
  day-level c_t dropout (0.2), d_c <= 32.
- G4Fusion: Group masking (p=0.25, keeping >=1 stock-varying group), FiLM gating of [s_long, s_short] by c_t -> mu (ListNet),
  plus heteroscedastic variance head on a stop-gradient trunk (calibrated NLL; never fights ranking loss).
- Staged unimodal pretrain support: G2-only -> G3-only -> full fusion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class AdaptConfig:
    rung: str = "M"
    d_model: int = 128
    n_heads: int = 4
    n_layers_g2: int = 3
    n_layers_g3: int = 2
    n_layers_mem: int = 2
    k_slots: int = 16
    d_slot: int = 32       # K * d_slot = 512 <= 1024
    d_c: int = 32          # <= 32 per §2
    d_ff_mult: int = 2
    dropout: float = 0.1
    c_dropout: float = 0.2
    group_mask_p: float = 0.25
    slot_div_weight: float = 0.05
    g2_channels: int = 8
    g3_channels: int = 6
    g1_macro_dim: int = 12
    g1_ind_dim: int = 2
    g1_etf_dim: int = 3
    max_sw_vocab: int = 64
    max_etf_vocab: int = 64
    n_routers: int = 1     # Primary frozen config: R = 1 (router OFF)
    enable_g3: bool = True
    enable_g1: bool = True


RUNG_CONFIGS: dict[str, AdaptConfig] = {
    "S": AdaptConfig(
        rung="S", d_model=64, n_heads=4, n_layers_g2=2, n_layers_g3=1, n_layers_mem=1,
        k_slots=8, d_slot=16, d_c=16, d_ff_mult=2, dropout=0.2, c_dropout=0.2, group_mask_p=0.25,
    ),
    "M": AdaptConfig(
        rung="M", d_model=128, n_heads=4, n_layers_g2=3, n_layers_g3=2, n_layers_mem=2,
        k_slots=16, d_slot=32, d_c=32, d_ff_mult=2, dropout=0.2, c_dropout=0.2, group_mask_p=0.25,
    ),
}


def make_adapt_config(rung: str = "M", **overrides: Any) -> AdaptConfig:
    base = RUNG_CONFIGS[rung]
    if not overrides:
        return base
    d = {f: getattr(base, f) for f in base.__dataclass_fields__}
    d.update(overrides)
    assert d["d_c"] <= 32, f"d_c must be <= 32 per §2, got {d['d_c']}"
    assert d["k_slots"] * d["d_slot"] <= 1024, "K * d_slot must be <= 1024"
    return AdaptConfig(**d)


class G2Encoder(nn.Module):
    """Patch-Transformer over 250 daily bars (50 weekly patches of 5 days) -> s_long (N, d_model)."""

    def __init__(self, cfg: AdaptConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        # Fixed causal channel pre-scaling balancing return (~0.02) and rank/z-score (~1.0) magnitudes
        self.register_buffer(
            "ch_scale",
            torch.tensor([40.0, 50.0, 45.0, 25.0, 2.0, 3.0, 1.0, 3.0][: cfg.g2_channels], dtype=torch.float32),
        )
        self.patch_in = 5 * cfg.g2_channels + cfg.g2_channels + 1  # 5-day patch + 5-day mean + valid fraction
        self.patch_proj = nn.Sequential(
            nn.Linear(self.patch_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.missing_patch_tok = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        nn.init.normal_(self.missing_patch_tok, std=0.02)
        self.pos_emb = nn.Parameter(torch.zeros(1, 50, cfg.d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        # Learned industry-code embedding (index 0 reserved for missing/unknown)
        self.sw_emb = nn.Embedding(cfg.max_sw_vocab + 1, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * cfg.d_ff_mult,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers_g2, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.combine = nn.Sequential(
            nn.Linear(cfg.d_model * 3, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.aux_head = nn.Linear(cfg.d_model, 1)

    def forward(
        self,
        x_250: torch.Tensor,         # (B, 250, 8)
        valid_250: torch.Tensor,     # (B, 250) bool
        sw_id: torch.Tensor | None = None,  # (B,) int (-1 if missing)
    ) -> torch.Tensor:
        B, L, C = x_250.shape
        assert L == 250
        v_f = valid_250.float()
        x_clean = (x_250 * self.ch_scale.view(1, 1, -1)) * v_f.unsqueeze(-1)

        # Reshape into 50 weekly patches of 5 days + weekly channel mean (exact 5d patch representation)
        x_wk = x_clean.reshape(B, 50, 5, C)
        xp = x_wk.reshape(B, 50, 5 * C)
        x_wk_mean = x_wk.mean(dim=2)                           # (B, 50, C)
        vp = v_f.reshape(B, 50, 5).mean(dim=-1, keepdim=True)  # (B, 50, 1)
        patch_has_data = (vp.squeeze(-1) > 0.0)                # (B, 50)

        tok = self.patch_proj(torch.cat([xp, x_wk_mean, vp], dim=-1))  # (B, 50, d)
        # Replace completely missing weekly patches (<250d history) with learned mask token
        tok = torch.where(patch_has_data.unsqueeze(-1), tok, self.missing_patch_tok.expand(B, 50, -1))
        tok = tok + self.pos_emb

        h = self.encoder(tok)          # (B, 50, d)
        h_last_1w = h[:, -1, :]        # latest 1 week (5d horizon)
        h_last_4w = h[:, -4:, :].mean(dim=1)  # latest 4 weeks (20d horizon)
        w_pool = patch_has_data.float().unsqueeze(-1)
        h_mean = (h * w_pool).sum(dim=1) / w_pool.sum(dim=1).clamp(min=1.0)

        out = self.combine(torch.cat([h_last_1w, h_last_4w, h_mean], dim=-1))
        if sw_id is not None:
            idx = (sw_id.long() + 1).clamp(min=0, max=self.sw_emb.num_embeddings - 1)
            out = out + 0.35 * self.sw_emb(idx)
        return self.out_norm(out)


class G3Encoder(nn.Module):
    """Hierarchical intraday encoder: 5 days x 4 session patches/day = 20 tokens -> s_short (B, d_model)."""

    def __init__(self, cfg: AdaptConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.patch_proj = nn.Sequential(
            nn.Linear(cfg.g3_channels, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.session_emb = nn.Parameter(torch.zeros(1, 1, 4, cfg.d_model))
        self.day_emb = nn.Parameter(torch.zeros(1, 5, 1, cfg.d_model))
        self.missing_day_tok = nn.Parameter(torch.zeros(1, 1, 4, cfg.d_model))
        nn.init.normal_(self.session_emb, std=0.02)
        nn.init.normal_(self.day_emb, std=0.02)
        nn.init.normal_(self.missing_day_tok, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * cfg.d_ff_mult,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers_g3, enable_nested_tensor=False)
        # Direct latest-day 4-session skip preserves crisp late-vs-early intraday structure (W9!)
        self.last_day_proj = nn.Sequential(
            nn.Linear(4 * cfg.g3_channels, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )
        self.combine = nn.Linear(cfg.d_model * 2, cfg.d_model)
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.aux_head = nn.Linear(cfg.d_model, 1)

    def forward(
        self,
        x_g3: torch.Tensor,          # (B, 5, 4, 6)
        valid_days: torch.Tensor,    # (B, 5) bool
    ) -> torch.Tensor:
        B = x_g3.shape[0]
        v_mask = valid_days.view(B, 5, 1, 1)
        x_clean = x_g3 * v_mask.float()
        tok = self.patch_proj(x_clean)  # (B, 5, 4, d)
        tok = torch.where(v_mask, tok, self.missing_day_tok.expand(B, 5, 4, -1))
        tok = (tok + self.session_emb + self.day_emb).reshape(B, 20, self.d_model)
        h = self.encoder(tok)  # (B, 20, d)
        h_last_day = h[:, -4:, :].mean(dim=1)
        h_skip = self.last_day_proj(x_clean[:, -1, :, :].reshape(B, -1))
        return self.out_norm(self.combine(torch.cat([h_last_day, h_skip], dim=-1)))


class G1Compressor(nn.Module):
    """K-slot cross-attention over strictly t-known context_t s_long using scale-invariant
    mean-pooled attention normalization + variable active PIT SW-L1 & ETF/macro tokens -> m_t (d_m)."""

    def __init__(self, cfg: AdaptConfig) -> None:
        super().__init__()
        self.k_slots = cfg.k_slots
        self.d_slot = cfg.d_slot
        self.d_m = cfg.k_slots * cfg.d_slot
        self.d_model = cfg.d_model

        self.slot_queries = nn.Parameter(torch.randn(cfg.k_slots, cfg.d_slot) * 0.05)
        self.stock_k = nn.Linear(cfg.d_model, cfg.d_slot, bias=False)
        self.stock_v = nn.Linear(cfg.d_model, cfg.d_slot, bias=False)

        # Macro token bank (12 macro scalars -> 1 token, variable active SW-L1 -> V tokens, active ETF/extra -> E tokens)
        self.macro_proj = nn.Sequential(nn.Linear(cfg.g1_macro_dim, cfg.d_slot), nn.LayerNorm(cfg.d_slot), nn.GELU())
        self.ind_proj = nn.Linear(cfg.g1_ind_dim, cfg.d_slot)
        self.ind_id_emb = nn.Embedding(cfg.max_sw_vocab + 1, cfg.d_slot)
        self.etf_proj = nn.Linear(cfg.g1_etf_dim, cfg.d_slot)
        self.etf_id_emb = nn.Embedding(cfg.max_etf_vocab + 1, cfg.d_slot)

        self.tok_k = nn.Linear(cfg.d_slot, cfg.d_slot, bias=False)
        self.tok_v = nn.Linear(cfg.d_slot, cfg.d_slot, bias=False)
        self.slot_norm = nn.LayerNorm(cfg.d_slot)
        self.logit_scale = 3.0  # bounds tanh logits to [-3, 3] so weight sum is strictly Theta(N_ctx)!

    def forward(
        self,
        s_long_ctx: torch.Tensor,      # (N_ctx, d_model) — strictly t-known context_t!
        g1_macro_t: torch.Tensor,      # (12,)
        g1_ind_t: torch.Tensor,        # (V_sw, 2)
        g1_ind_mask_t: torch.Tensor,   # (V_sw,) bool
        g1_etf_t: torch.Tensor,        # (E, 3)
        g1_etf_mask_t: torch.Tensor,   # (E,) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(m_t_flat (d_m,), slot_div_loss scalar)`."""
        # 1. Scale-invariant mean-pooled cross-attention over context_t stocks:
        #    w_{k,i} = exp(logit_scale * tanh(q_k^T k_i / sqrt(d))) / sum_j exp(...)
        #    Because each logit is bounded in [-3, +3], weight sum scales linearly with N_ctx,
        #    eliminating softmax concentration drift as N grows from 96 -> 2.3k -> 5.4k!
        K_s = self.stock_k(s_long_ctx)   # (N_ctx, d_slot)
        V_s = self.stock_v(s_long_ctx)   # (N_ctx, d_slot)
        raw_logits = torch.matmul(self.slot_queries, K_s.transpose(0, 1)) / math.sqrt(self.d_slot)  # (K, N_ctx)
        bounded = self.logit_scale * torch.tanh(raw_logits)
        w = torch.exp(bounded)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        slot_from_stocks = torch.matmul(w, V_s)  # (K, d_slot)

        # 2. Variable active macro + PIT industry + PIT ETF/extra token bank (I076 symmetric token ingestion)
        toks = [self.macro_proj(g1_macro_t).unsqueeze(0)]  # (1, d_slot)
        if g1_ind_mask_t.any():
            act_ind = torch.nonzero(g1_ind_mask_t, as_tuple=False).squeeze(-1)
            ind_tok = self.ind_proj(g1_ind_t[act_ind]) + self.ind_id_emb((act_ind + 1).clamp(max=self.ind_id_emb.num_embeddings - 1))
            toks.append(ind_tok)
        if g1_etf_mask_t.any():
            act_etf = torch.nonzero(g1_etf_mask_t, as_tuple=False).squeeze(-1)
            etf_tok = self.etf_proj(g1_etf_t[act_etf]) + self.etf_id_emb((act_etf + 1).clamp(max=self.etf_id_emb.num_embeddings - 1))
            toks.append(etf_tok)
        bank = torch.cat(toks, dim=0)  # (M_tok, d_slot)

        K_b = self.tok_k(bank)
        V_b = self.tok_v(bank)
        att_b = F.softmax(torch.matmul(self.slot_queries, K_b.transpose(0, 1)) / math.sqrt(self.d_slot), dim=-1)
        slot_from_macro = torch.matmul(att_b, V_b)  # (K, d_slot)

        slots = self.slot_norm(slot_from_stocks + slot_from_macro)  # (K, d_slot)

        # Slot-diversity penalty: mean squared off-diagonal cosine similarity across K slots
        sn = F.normalize(slots, dim=-1)
        gram = torch.matmul(sn, sn.transpose(0, 1))
        eye = torch.eye(self.k_slots, device=slots.device, dtype=slots.dtype)
        off = gram * (1.0 - eye)
        div_loss = (off * off).sum() / max(self.k_slots * (self.k_slots - 1), 1)

        return slots.reshape(-1), div_loss


class G1Memory(nn.Module):
    """Causal Transformer over m_{t-59..t} with cached stop-grad past m's, d_c <= 32, day-level c_t dropout (0.2)."""

    def __init__(self, cfg: AdaptConfig) -> None:
        super().__init__()
        self.d_m = cfg.k_slots * cfg.d_slot
        self.d_c = cfg.d_c
        self.c_dropout = cfg.c_dropout
        self.in_proj = nn.Linear(self.d_m, cfg.d_c)
        self.pos_emb = nn.Parameter(torch.zeros(1, 60, cfg.d_c))
        nn.init.normal_(self.pos_emb, std=0.02)
        n_h = max(1, min(4, cfg.d_c // 8))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_c,
            nhead=n_h,
            dim_feedforward=cfg.d_c * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers_mem, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(cfg.d_c)
        self.c_null = nn.Parameter(torch.zeros(cfg.d_c))
        # Direct today m_t skip + 10-day temporal smoothing gives crisp single-day & multi-week regime reading
        self.today_skip = nn.Linear(self.d_m, cfg.d_c)
        self.direct_g1_proj = nn.Linear(cfg.g1_macro_dim + 3, cfg.d_c)

    def forward(
        self,
        m_past_cached: torch.Tensor,   # (L_past, d_m) — ALWAYS stop-grad detached!
        m_today: torch.Tensor,         # (d_m,)        — gradients flow ONLY through today!
        g1_direct_t: torch.Tensor | None = None,  # (15,) optional today macro+etf0 shortcut
    ) -> torch.Tensor:
        past_det = m_past_cached.detach()
        seq = torch.cat([past_det, m_today.unsqueeze(0)], dim=0)  # (L<=60, d_m)
        L = seq.shape[0]
        if L > 60:
            seq = seq[-60:]
            L = 60
        x = self.in_proj(seq).unsqueeze(0) + self.pos_emb[:, -L:, :]  # (1, L, d_c)
        # Causal mask ensures past positions never see day t
        cmask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.encoder(x, mask=cmask)
        h_last = h[0, -1, :]
        h_rec10 = h[0, -min(10, L):, :].mean(dim=0)
        c_t = 0.5 * (h_last + h_rec10) + 0.5 * self.today_skip(m_today)
        if g1_direct_t is not None:
            c_t = c_t + self.direct_g1_proj(g1_direct_t)
        c_t = self.out_norm(c_t)
        if self.training and self.c_dropout > 0.0:
            if torch.rand(1, device=c_t.device).item() < self.c_dropout:
                c_t = self.c_null
        return c_t


class G4Fusion(nn.Module):
    """FiLM gating of [s_long, s_short] by c_t -> mu (ranking head) + stop-grad variance head."""

    def __init__(self, cfg: AdaptConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_in = cfg.d_model * 2
        self.g2_mask_tok = nn.Parameter(torch.zeros(1, cfg.d_model))
        self.g3_mask_tok = nn.Parameter(torch.zeros(1, cfg.d_model))
        nn.init.normal_(self.g2_mask_tok, std=0.02)
        nn.init.normal_(self.g3_mask_tok, std=0.02)

        # FiLM generator from c_t -> (gamma, beta) modulating [s_long, s_short]
        self.film_net = nn.Sequential(
            nn.Linear(cfg.d_c, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, self.d_in * 2),
        )
        nn.init.normal_(self.film_net[-1].weight, std=0.02)
        nn.init.zeros_(self.film_net[-1].bias)

        self.trunk = nn.Sequential(
            nn.Linear(self.d_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        # Primary R=1 ranking head (or R>1 descriptive TRA router heads)
        self.n_routers = cfg.n_routers
        if cfg.n_routers == 1:
            self.rank_head = nn.Linear(cfg.d_model, 1)
        else:
            self.rank_heads = nn.Linear(cfg.d_model, cfg.n_routers)
            self.router_net = nn.Sequential(nn.Linear(cfg.d_c + cfg.n_routers, cfg.d_c), nn.GELU(), nn.Linear(cfg.d_c, cfg.n_routers))

        # Variance head strictly on a STOP-GRADIENT trunk + linear scale calibration (a, b)
        self.var_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.cal_a = nn.Parameter(torch.tensor(0.01))
        self.cal_b = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        s_long: torch.Tensor,          # (N, d_model)
        s_short: torch.Tensor,         # (N, d_model)
        c_t: torch.Tensor,             # (d_c,)
        *,
        force_mask_g2: bool = False,
        force_mask_g3: bool = False,
        lagged_err_mem: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        N = s_long.shape[0]
        sl = s_long
        ss = s_short

        # Group masking during training (p = 0.25, keeping at least one stock-varying group!)
        if self.training and self.cfg.group_mask_p > 0.0 and not (force_mask_g2 or force_mask_g3):
            u = torch.rand(1, device=sl.device).item()
            p = self.cfg.group_mask_p
            if u < p * 0.5:
                sl = self.g2_mask_tok.expand(N, -1)
            elif u < p:
                ss = self.g3_mask_tok.expand(N, -1)
        else:
            if force_mask_g2:
                sl = self.g2_mask_tok.expand(N, -1)
            if force_mask_g3:
                ss = self.g3_mask_tok.expand(N, -1)

        z = torch.cat([sl, ss], dim=-1)  # (N, 2*d_model)
        if self.cfg.enable_g1:
            fb = self.film_net(c_t)      # (4*d_model,)
            gamma, beta = fb[: self.d_in], fb[self.d_in :]
            z = z * (1.0 + gamma.unsqueeze(0)) + beta.unsqueeze(0)

        h = self.trunk(z)  # (N, d_model)
        router_w = None
        if self.n_routers == 1:
            mu = self.rank_head(h).squeeze(-1)
        else:
            err = lagged_err_mem if lagged_err_mem is not None else torch.zeros(self.n_routers, device=c_t.device)
            router_w = F.softmax(self.router_net(torch.cat([c_t, err], dim=-1)), dim=-1)
            mu = (self.rank_heads(h) * router_w.unsqueeze(0)).sum(dim=-1)

        # Variance head strictly on STOP-GRADIENT trunk -> cannot fight ranking loss!
        log_var = self.var_head(h.detach()).squeeze(-1).clamp(-8.0, 2.0)
        return {"mu": mu, "log_var": log_var, "h": h, "router_w": router_w}


class AdaptModel(nn.Module):
    """Complete L7 ADAPT v0.2 multi-head model (G2 + G3 + G1 Compressor/Memory + G4 Fusion)."""

    def __init__(self, cfg: AdaptConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.g2 = G2Encoder(cfg)
        self.g3 = G3Encoder(cfg)
        self.g1_comp = G1Compressor(cfg)
        self.g1_mem = G1Memory(cfg)
        self.g4 = G4Fusion(cfg)

    def encode_stocks(
        self,
        x_g2: torch.Tensor,          # (N_ctx, 250, 8)
        v_g2: torch.Tensor,          # (N_ctx, 250) bool
        x_g3: torch.Tensor,          # (N_ctx, 5, 4, 6)
        v_g3: torch.Tensor,          # (N_ctx, 5) bool
        sw_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_long = self.g2(x_g2, v_g2, sw_id=sw_id)
        if self.cfg.enable_g3:
            s_short = self.g3(x_g3, v_g3)
        else:
            s_short = self.g4.g3_mask_tok.expand(s_long.shape[0], -1)
        return s_long, s_short

    def compress_day(
        self,
        s_long_ctx: torch.Tensor,
        g1_macro_t: torch.Tensor,
        g1_ind_t: torch.Tensor,
        g1_ind_mask_t: torch.Tensor,
        g1_etf_t: torch.Tensor,
        g1_etf_mask_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.g1_comp(s_long_ctx, g1_macro_t, g1_ind_t, g1_ind_mask_t, g1_etf_t, g1_etf_mask_t)

    def forward_day(
        self,
        x_g2: torch.Tensor,
        v_g2: torch.Tensor,
        x_g3: torch.Tensor,
        v_g3: torch.Tensor,
        sw_id: torch.Tensor | None,
        g1_macro_t: torch.Tensor,
        g1_ind_t: torch.Tensor,
        g1_ind_mask_t: torch.Tensor,
        g1_etf_t: torch.Tensor,
        g1_etf_mask_t: torch.Tensor,
        m_past_cached: torch.Tensor,
        *,
        mode: str = "full",          # "full" | "g2_only" | "g3_only"
        force_mask_g2: bool = False,
        force_mask_g3: bool = False,
        lagged_err_mem: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if mode == "g2_only":
            s_long = self.g2(x_g2, v_g2, sw_id=sw_id)
            mu = self.g2.aux_head(s_long).squeeze(-1)
            return {"mu": mu, "s_long": s_long, "slot_div": torch.tensor(0.0, device=mu.device)}
        if mode == "g3_only":
            s_short = self.g3(x_g3, v_g3)
            mu = self.g3.aux_head(s_short).squeeze(-1)
            return {"mu": mu, "s_short": s_short, "slot_div": torch.tensor(0.0, device=mu.device)}

        s_long, s_short = self.encode_stocks(x_g2, v_g2, x_g3, v_g3, sw_id=sw_id)
        if self.cfg.enable_g1:
            m_today, slot_div = self.compress_day(s_long, g1_macro_t, g1_ind_t, g1_ind_mask_t, g1_etf_t, g1_etf_mask_t)
            etf0 = g1_etf_t[0] if (g1_etf_t.shape[0] > 0 and g1_etf_mask_t[0]) else torch.zeros(3, device=g1_macro_t.device)
            g1_dir = torch.cat([g1_macro_t, etf0], dim=-1)
            c_t = self.g1_mem(m_past_cached, m_today, g1_direct_t=g1_dir)
        else:
            m_today = torch.zeros(self.cfg.k_slots * self.cfg.d_slot, device=s_long.device)
            slot_div = torch.tensor(0.0, device=s_long.device)
            c_t = torch.zeros(self.cfg.d_c, device=s_long.device)

        out = self.g4(
            s_long, s_short, c_t,
            force_mask_g2=force_mask_g2,
            force_mask_g3=force_mask_g3,
            lagged_err_mem=lagged_err_mem,
        )
        out["m_t"] = m_today
        out["c_t"] = c_t
        out["slot_div"] = slot_div
        out["s_long"] = s_long
        out["s_short"] = s_short
        return out


def listnet_loss(mu: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """Cross-sectional ListNet loss computed strictly on `mask` (loss_mask), never feeding into context_t."""
    if mask.sum() < 5:
        return torch.tensor(0.0, device=mu.device, requires_grad=True)
    m_v = mu[mask]
    y_v = y[mask]
    y_std = y_v.std().clamp(min=1e-6)
    y_z = ((y_v - y_v.mean()) / y_std).clamp(-4.0, 4.0)
    p_true = F.softmax(y_z / temp, dim=0)
    log_p_pred = F.log_softmax(m_v / temp, dim=0)
    return -(p_true * log_p_pred).sum()


def decoupled_variance_nll(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    cal_a: torch.Tensor,
    cal_b: torch.Tensor,
) -> torch.Tensor:
    """Gaussian heteroscedastic NLL strictly on detached, calibrated `mu` so it never fights ListNet."""
    if mask.sum() < 5:
        return torch.tensor(0.0, device=mu.device)
    m_det = mu[mask].detach()
    m_z = (m_det - m_det.mean()) / m_det.std().clamp(min=1e-6)
    y_hat = cal_a * m_z + cal_b
    lv = log_var[mask]
    err2 = (y[mask] - y_hat).pow(2)
    return 0.5 * (err2 * torch.exp(-lv) + lv).mean()


def compute_effective_rank(m_matrix: torch.Tensor) -> float:
    """Effective rank = exp(Shannon entropy of normalized singular values) of daily m_t matrix (T_days, d_m)."""
    if m_matrix.ndim != 2 or m_matrix.shape[0] < 2:
        return 0.0
    x = m_matrix.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s = s[s > 1e-8]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())
