"""L7 ADAPT v0.3 model (E063). Spec: research_reframe/l7_design/L7_ADAPT_SYNTHESIS_v0.3.md (frozen).

Flags (V03Config): head={film,bilinear}, gather={off,on}, filterbank={off,on,hardrank}, compressor={off,v02,slotcomp},
ctx_skip={off,on}. Reuses the v0.2 G2/G3 encoders and G1Memory from `l7/adapt/model.py` unchanged.

Implementation decisions (documented in REPORT_V03_UNIT.md):
- h_i,t = trunk([s_long', s_short, gather_proj]) with the v0.2 trunk kept (Linear -> LN -> GELU -> Dropout), dim d_model.
  The variance head stays on h.detach(). Group masking p=0.25 replaces s_long' or s_short (never the gather path).
- C2 filter inputs = g2_daily channels 0 (log_ret_cc), 6 (log_amt_z20), 3 (log_hl range), scaled by the v0.2 ch_scale.
  MLP extras = day-t channel 7 (cs_size_rank) and 5 (range_rank_250). Fusion: s_long' = LN(s_long + MLP(...)).
- Board = {BSE, non-BSE} from g2_is_bse (the only board field in the real cache).
- C3 keys = [s_long, size_rank]; values = Wv s_long + industry emb + board emb (industry/board in VALUES, not keys).
  The v0.2 G1 token bank is kept inside the compressor, with the same slot competition.
- ctx_skip on => G1Memory.direct_g1_proj is NOT used (removed from the c_t path); ctx_skip off => kept (v0.2 behaviour).
- LN(c~) has no affine params. For 1-dim oracle contexts (U2-oracle) LN would zero the input, so it is skipped there.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_reframe.l7.adapt.model import G1Memory, G2Encoder, G3Encoder, make_adapt_config

FB_CHANNELS = (0, 6, 3)          # log_ret_cc, log_amt_z20, log_hl
FB_SCALE = (40.0, 1.0, 25.0)
CH_SIZE_RANK, CH_RANGE_RANK = 7, 5
GATHER_DAYS = 5
SKIP_DAYS = 5


@dataclasses.dataclass(frozen=True)
class V03Config:
    rung: str = "S"
    head: str = "bilinear"           # film | bilinear
    gather: str = "on"               # off | on
    filterbank: str = "on"           # off | on | hardrank
    compressor: str = "slotcomp"     # off | v02 | slotcomp
    ctx_skip: str = "on"             # off | on
    rank_r: int = 8
    n_exp_filters: int = 24
    n_short_filters: int = 8
    short_taps: int = 10
    fb_mlp_dropout: float = 0.1
    skip_dim: int = 32
    gather_dim: int = 16
    tau_init: float = 0.5
    film_c_dropout: float = 0.2      # v0.2 behaviour, FiLM head only
    use_g3: bool = True
    stock_only: bool = False         # U1: no context route at all (score = u^T h)
    ctx_override_dim: int = 0        # U2-oracle: c~ replaced by an external (T, k) series
    h_skip: str = "off"              # cycle 2: off | on -> h = [trunk(z), fb_z, gather_raw] (linear skip into u and a)
    g2_patch: str = "on"             # cycle 2: on | off -> drop the v0.2 patch-Transformer from s_long (filter bank only)
    loss: str = "listnet"            # v0.3.1 (E064): mse (per-day MSE on z-scored label) | listnet (ablation only)


# ----------------------------------------------------------------------------------------------- utils
def per_day_robust_z(x: torch.Tensor, day_sizes: list[int]) -> torch.Tensor:
    """(x - median) / (1.4826 MAD), clip +-4, tanh -- computed separately within each day's rows."""
    outs = []
    pos = 0
    for n in day_sizes:
        xd = x[pos : pos + n]
        med = xd.median(dim=0, keepdim=True).values
        mad = (xd - med).abs().median(dim=0, keepdim=True).values
        z = ((xd - med) / (1.4826 * mad + 1e-6)).clamp(-4.0, 4.0)
        outs.append(torch.tanh(z))
        pos += n
    return torch.cat(outs, 0)


def per_day_hard_rankgauss(x: torch.Tensor, day_sizes: list[int]) -> torch.Tensor:
    """Ablation only: hard rank -> gauss per day (no gradient)."""
    outs = []
    pos = 0
    with torch.no_grad():
        for n in day_sizes:
            xd = x[pos : pos + n].float()
            r = xd.argsort(0).argsort(0).float()
            u = (r + 0.5) / max(n, 1)
            outs.append(torch.erfinv(2 * u - 1) * math.sqrt(2.0) / 3.0)
            pos += n
    return torch.cat(outs, 0).to(x.dtype)


# ----------------------------------------------------------------------------------------------- C2
class FilterBank(nn.Module):
    """Learned causal filters evaluated at day t only, over the stock's own 250-day window.

    24 exponential-mixture filters (3 learned half-lives each, log-uniform init 1..120 d, normalised convolution with a
    coverage-based learned fallback) + 8 free 10-tap filters. Each filter has learned channel weights over 3 inputs.
    """

    def __init__(self, cfg: V03Config, d_model: int, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(1234 + seed)
        self.n_exp, self.n_short, self.taps = cfg.n_exp_filters, cfg.n_short_filters, cfg.short_taps
        n_comp = self.n_exp * 3
        hl = torch.exp(torch.empty(n_comp).uniform_(math.log(1.0), math.log(120.0), generator=g))
        self.log_hl = nn.Parameter(torch.log(hl))
        self.alpha = nn.Parameter(torch.randn(self.n_exp, 3, generator=g) / math.sqrt(3.0))
        ch_w = torch.zeros(self.n_exp, 3)
        ch_w[torch.arange(self.n_exp), torch.arange(self.n_exp) % 3] = 1.0
        self.exp_ch = nn.Parameter(ch_w + 0.05 * torch.randn(self.n_exp, 3, generator=g))
        self.exp_fallback = nn.Parameter(torch.zeros(n_comp, 3))
        self.short_k = nn.Parameter(torch.randn(self.n_short, 3, self.taps, generator=g) / math.sqrt(3 * self.taps))
        self.short_fallback = nn.Parameter(torch.zeros(self.n_short))
        self.out_fallback = nn.Parameter(torch.zeros(self.n_exp + self.n_short))
        self.register_buffer("scale", torch.tensor(FB_SCALE, dtype=torch.float32))
        self.mode = cfg.filterbank
        d_in = self.n_exp + self.n_short + 2 + 2
        self.mlp = nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Dropout(cfg.fb_mlp_dropout), nn.Linear(d_model, d_model))

    def raw_filters(self, x_250: torch.Tensor, v_250: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (raw filter outputs (B, F), valid_frac channels (B, 2)); masked days never enter (normalised conv)."""
        B, L, _ = x_250.shape
        x = x_250[:, :, list(FB_CHANNELS)].float() * self.scale.view(1, 1, -1)
        v = v_250.float()
        xv = x * v.unsqueeze(-1)
        tau = torch.arange(L - 1, -1, -1, device=x.device, dtype=torch.float32)        # position p -> lag L-1-p
        hl = torch.exp(self.log_hl).clamp(0.5, 400.0)
        w = torch.exp(-math.log(2.0) * tau.unsqueeze(0) / hl.unsqueeze(1))              # (n_comp, L)
        num = torch.einsum("cl,blk->bck", w, xv)                                         # (B, n_comp, 3)
        den = torch.einsum("cl,bl->bc", w, v)                                            # (B, n_comp)
        cov = den / w.sum(1).unsqueeze(0)                                                # (B, n_comp)
        ema = num / den.clamp_min(1e-6).unsqueeze(-1)
        ema = torch.where((cov >= 0.5).unsqueeze(-1), ema, self.exp_fallback.unsqueeze(0).expand_as(ema))
        ema = ema.view(B, self.n_exp, 3, 3)                                              # (B, filter, comp, chan)
        exp_out = torch.einsum("bfjc,fj,fc->bf", ema, self.alpha, self.exp_ch)
        xs, vs = xv[:, -self.taps :, :], v[:, -self.taps :]                              # (B, taps, 3), (B, taps)
        kabs = self.short_k.abs()
        s_num = torch.einsum("btc,fct->bf", xs, self.short_k)
        s_den = torch.einsum("bt,fct->bf", vs, kabs)
        s_cov = s_den / kabs.sum((1, 2)).unsqueeze(0)
        s_out = s_num / s_cov.clamp_min(1e-6)
        s_out = torch.where(s_cov >= 0.5, s_out, self.short_fallback.unsqueeze(0).expand_as(s_out))
        vf = torch.stack([v.mean(1), vs.mean(1)], dim=1)
        return torch.cat([exp_out, s_out], dim=1), vf

    def features(self, x_250: torch.Tensor, v_250: torch.Tensor, day_sizes: list[int]) -> torch.Tensor:
        raw, vf = self.raw_filters(x_250, v_250)
        if self.mode == "hardrank":
            z = per_day_hard_rankgauss(raw, day_sizes)
        else:
            z = per_day_robust_z(raw, day_sizes)
        # learned value where the long-window coverage is < 0.5
        z = torch.where((vf[:, :1] >= 0.5), z, self.out_fallback.unsqueeze(0).expand_as(z))
        extras = torch.stack([x_250[:, -1, CH_SIZE_RANK], x_250[:, -1, CH_RANGE_RANK]], dim=1).float()
        return torch.cat([z, vf, extras], dim=1)

    def forward(self, x_250, v_250, day_sizes):
        return self.mlp(self.features(x_250, v_250, day_sizes))


class G2V03(nn.Module):
    def __init__(self, base_cfg, cfg: V03Config, seed: int = 0) -> None:
        super().__init__()
        self.enc = G2Encoder(base_cfg)
        self.fb = FilterBank(cfg, base_cfg.d_model, seed) if cfg.filterbank != "off" else None
        self.use_patch = cfg.g2_patch == "on" or self.fb is None
        self.sw_emb = nn.Embedding(base_cfg.max_sw_vocab + 1, base_cfg.d_model) if not self.use_patch else None
        self.norm = nn.LayerNorm(base_cfg.d_model)
        self.aux_head = nn.Linear(base_cfg.d_model, 1)
        self.last_fbz = None

    def forward(self, x_250, v_250, sw_id=None, day_sizes: list[int] | None = None):
        if self.fb is None:
            self.last_fbz = None
            return self.enc(x_250, v_250, sw_id=sw_id)
        ds = day_sizes if day_sizes is not None else [x_250.shape[0]]
        feats = self.fb.features(x_250, v_250, ds)
        self.last_fbz = feats
        fb_out = self.fb.mlp(feats)
        if self.use_patch:
            return self.norm(self.enc(x_250, v_250, sw_id=sw_id) + fb_out)
        emb = self.sw_emb((sw_id.long() + 1).clamp(0, self.sw_emb.num_embeddings - 1)) if sw_id is not None else 0.0
        return self.norm(fb_out + 0.35 * emb)


# ----------------------------------------------------------------------------------------------- C1b
class GatherPath(nn.Module):
    def __init__(self, cfg: V03Config) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2 * GATHER_DAYS, cfg.gather_dim), nn.GELU())

    def forward(self, gather_feats: torch.Tensor) -> torch.Tensor:
        return self.proj(gather_feats * 40.0)


# ----------------------------------------------------------------------------------------------- C3
class SlotCompressor(nn.Module):
    """Slot-competition compressor: softmax over slots, then weighted mean over stocks (and over G1 tokens)."""

    def __init__(self, cfg: V03Config, base_cfg) -> None:
        super().__init__()
        self.k, self.ds = base_cfg.k_slots, base_cfg.d_slot
        d = base_cfg.d_model
        self.q = nn.Parameter(torch.randn(self.k, self.ds) / math.sqrt(self.ds))
        self.key = nn.Linear(d + 1, self.ds, bias=False)
        self.val = nn.Linear(d, self.ds, bias=False)
        self.ind_emb = nn.Embedding(base_cfg.max_sw_vocab + 1, self.ds)
        self.board_emb = nn.Embedding(2, self.ds)
        self.raw_tau = nn.Parameter(torch.tensor(math.log(math.expm1(cfg.tau_init - 0.05))))
        self.macro_proj = nn.Sequential(nn.Linear(base_cfg.g1_macro_dim, self.ds), nn.LayerNorm(self.ds), nn.GELU())
        self.ind_proj = nn.Linear(base_cfg.g1_ind_dim, self.ds)
        self.ind_id = nn.Embedding(base_cfg.max_sw_vocab + 1, self.ds)
        self.etf_proj = nn.Linear(base_cfg.g1_etf_dim, self.ds)
        self.etf_id = nn.Embedding(base_cfg.max_etf_vocab + 1, self.ds)
        self.tq = nn.Parameter(torch.randn(self.k, self.ds) / math.sqrt(self.ds))
        self.tok_k = nn.Linear(self.ds, self.ds, bias=False)
        self.tok_v = nn.Linear(self.ds, self.ds, bias=False)
        self.norm = nn.LayerNorm(self.ds)

    def tau(self) -> torch.Tensor:
        return F.softplus(self.raw_tau) + 0.05

    @staticmethod
    def compete(q: torch.Tensor, keys: torch.Tensor, vals: torch.Tensor, tau: torch.Tensor, eps: float = 1e-6):
        logits = (q @ keys.T) / (math.sqrt(q.shape[1]) * tau)          # (K, N)
        A = torch.softmax(logits, dim=0)                                # over slots
        W = A / (A.sum(1, keepdim=True) + eps)                          # weighted mean over inputs
        return W @ vals, A

    def forward(self, s_long, size_rank, sw_id, board, g1_macro, g1_ind, g1_ind_mask, g1_etf, g1_etf_mask):
        tau = self.tau()
        keys = self.key(torch.cat([s_long, size_rank.unsqueeze(-1)], -1))
        vals = self.val(s_long) + self.ind_emb((sw_id.long() + 1).clamp(0, self.ind_emb.num_embeddings - 1)) + self.board_emb(board.long())
        slot_s, A = self.compete(self.q, keys, vals, tau)
        toks = [self.macro_proj(g1_macro).unsqueeze(0)]
        if g1_ind_mask.any():
            ai = torch.nonzero(g1_ind_mask, as_tuple=False).squeeze(-1)
            toks.append(self.ind_proj(g1_ind[ai]) + self.ind_id((ai + 1).clamp(max=self.ind_id.num_embeddings - 1)))
        if g1_etf_mask.any():
            ae = torch.nonzero(g1_etf_mask, as_tuple=False).squeeze(-1)
            toks.append(self.etf_proj(g1_etf[ae]) + self.etf_id((ae + 1).clamp(max=self.etf_id.num_embeddings - 1)))
        bank = torch.cat(toks, 0)
        slot_t, _ = self.compete(self.tq, self.tok_k(bank), self.tok_v(bank), tau)
        slots = self.norm(slot_s + slot_t)
        sn = F.normalize(slots, dim=-1)
        off = (sn @ sn.T) * (1 - torch.eye(self.k, device=slots.device, dtype=slots.dtype))
        div = (off * off).sum() / max(self.k * (self.k - 1), 1)
        return slots.reshape(-1), div, A


# ----------------------------------------------------------------------------------------------- C3 skip
class CtxSkip(nn.Module):
    """Raw G1 tokens over t-4..t, masked by activity masks; shared per-token projection, mean over active tokens,
    then a 5-day summary -> skip_dim (<= 32)."""

    def __init__(self, cfg: V03Config, base_cfg) -> None:
        super().__init__()
        d = 32
        self.macro = nn.Linear(base_cfg.g1_macro_dim, d)
        self.ind = nn.Linear(base_cfg.g1_ind_dim, d)
        self.etf = nn.Linear(base_cfg.g1_etf_dim, d)
        self.ind_id = nn.Embedding(base_cfg.max_sw_vocab + 1, d)
        self.etf_id = nn.Embedding(base_cfg.max_etf_vocab + 1, d)
        self.macro_id = nn.Parameter(torch.zeros(d))
        self.summary = nn.Linear(SKIP_DAYS * d, min(cfg.skip_dim, 32))

    def forward(self, macro, ind, ind_mask, etf, etf_mask) -> torch.Tensor:
        # macro (D,12) ind (D,V,2) ind_mask (D,V) etf (D,E,3) etf_mask (D,E); D = 5 days, oldest first
        D, V = ind_mask.shape
        E = etf_mask.shape[1]
        dev = macro.device
        t_m = F.gelu(self.macro(macro) + self.macro_id)                                        # (D, d)
        ids_v = torch.arange(1, V + 1, device=dev).clamp(max=self.ind_id.num_embeddings - 1)
        ids_e = torch.arange(1, E + 1, device=dev).clamp(max=self.etf_id.num_embeddings - 1)
        t_i = F.gelu(self.ind(ind) + self.ind_id(ids_v).unsqueeze(0)) * ind_mask.unsqueeze(-1).float()
        t_e = F.gelu(self.etf(etf) + self.etf_id(ids_e).unsqueeze(0)) * etf_mask.unsqueeze(-1).float()
        n_act = 1.0 + ind_mask.float().sum(1, keepdim=True) + etf_mask.float().sum(1, keepdim=True)
        day = (t_m + t_i.sum(1) + t_e.sum(1)) / n_act                                          # (D, d)
        return self.summary(day.reshape(-1))


# ----------------------------------------------------------------------------------------------- C1 head
class HeadV03(nn.Module):
    def __init__(self, cfg: V03Config, base_cfg, d_ctx: int) -> None:
        super().__init__()
        self.cfg = cfg
        d = base_cfg.d_model
        d_in = d * 2 + (cfg.gather_dim if cfg.gather == "on" else 0)
        self.d_in = d_in
        self.g2_mask_tok = nn.Parameter(torch.randn(1, d) * 0.02)
        self.g3_mask_tok = nn.Parameter(torch.randn(1, d) * 0.02)
        self.group_mask_p = base_cfg.group_mask_p
        self.trunk = nn.Sequential(nn.Linear(d_in, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(base_cfg.dropout))
        self.d_lin = 0
        if cfg.h_skip == "on":
            self.d_lin = ((cfg.n_exp_filters + cfg.n_short_filters + 4) if cfg.filterbank != "off" else 0) + (2 * GATHER_DAYS if cfg.gather == "on" else 0)
        d_h = d + self.d_lin
        self.u = nn.Linear(d_h, 1)
        self.d_ctx = d_ctx
        if not cfg.stock_only and d_ctx > 0:
            if cfg.head == "bilinear":
                self.a = nn.Linear(d_h, cfg.rank_r, bias=False)
                nn.init.xavier_uniform_(self.a.weight)
                self.b = nn.Linear(d_ctx, cfg.rank_r, bias=False)
                if d_ctx >= cfg.rank_r:
                    nn.init.orthogonal_(self.b.weight)
                else:
                    nn.init.normal_(self.b.weight, std=1.0)
            else:
                self.film = nn.Sequential(nn.Linear(d_ctx, d), nn.GELU(), nn.Linear(d, d_in * 2))
                nn.init.normal_(self.film[-1].weight, std=0.02)
                nn.init.zeros_(self.film[-1].bias)
        self.var_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.cal_a = nn.Parameter(torch.tensor(0.01))
        self.cal_b = nn.Parameter(torch.tensor(0.0))

    def norm_ctx(self, c: torch.Tensor) -> torch.Tensor:
        if c.shape[-1] <= 1:
            return c
        return F.layer_norm(c, (c.shape[-1],))

    def forward(self, s_long, s_short, gather_h, c_tilde, *, force_mask_g3: bool = False, lin: torch.Tensor | None = None):
        N = s_long.shape[0]
        sl, ss = s_long, s_short
        if self.training and self.group_mask_p > 0 and not force_mask_g3:
            u = torch.rand(1).item()
            if u < self.group_mask_p * 0.5:
                sl = self.g2_mask_tok.expand(N, -1)
            elif u < self.group_mask_p:
                ss = self.g3_mask_tok.expand(N, -1)
        if force_mask_g3:
            ss = self.g3_mask_tok.expand(N, -1)
        parts = [sl, ss] + ([gather_h] if gather_h is not None else [])
        z = torch.cat(parts, -1)
        out: dict[str, Any] = {}
        if (not self.cfg.stock_only) and self.d_ctx > 0 and self.cfg.head == "film":
            fb = self.film(c_tilde)
            z = z * (1.0 + fb[: self.d_in].unsqueeze(0)) + fb[self.d_in :].unsqueeze(0)
        h_trunk = self.trunk(z)
        h = torch.cat([h_trunk, lin.to(h_trunk.dtype)], -1) if (self.d_lin > 0 and lin is not None) else h_trunk
        mu = self.u(h).squeeze(-1)
        if (not self.cfg.stock_only) and self.d_ctx > 0 and self.cfg.head == "bilinear":
            a = self.a(h)
            a = a - a.mean(0, keepdim=True)                       # demeaned over the day's context set
            f = torch.tanh(self.b(self.norm_ctx(c_tilde)))        # (R,)
            mu = mu + (a * f.unsqueeze(0)).sum(-1)
            out["factors"] = f
        out["mu"] = mu
        out["h"] = h
        out["log_var"] = self.var_head(h_trunk.detach()).squeeze(-1).clamp(-8.0, 2.0)
        return out


# ----------------------------------------------------------------------------------------------- full model
class AdaptV03(nn.Module):
    def __init__(self, cfg: V03Config, *, max_sw_vocab: int, max_etf_vocab: int, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        over = {"max_sw_vocab": max_sw_vocab, "max_etf_vocab": max_etf_vocab}
        if cfg.head == "bilinear" or cfg.stock_only:
            over["c_dropout"] = 0.0
        else:
            over["c_dropout"] = cfg.film_c_dropout
        self.base = make_adapt_config(cfg.rung, **over)
        b = self.base
        self.g2 = G2V03(b, cfg, seed)
        self.g3 = G3Encoder(b)
        self.gather = GatherPath(cfg) if cfg.gather == "on" else None
        self.use_mem = (not cfg.stock_only) and cfg.compressor != "off" and cfg.ctx_override_dim == 0
        if self.use_mem:
            if cfg.compressor == "slotcomp":
                self.comp = SlotCompressor(cfg, b)
            else:
                from research_reframe.l7.adapt.model import G1Compressor
                self.comp = G1Compressor(b)
            self.mem = G1Memory(b)
        self.skip = CtxSkip(cfg, b) if (cfg.ctx_skip == "on" and not cfg.stock_only and cfg.ctx_override_dim == 0) else None
        d_ctx = 0
        if not cfg.stock_only:
            if cfg.ctx_override_dim > 0:
                d_ctx = cfg.ctx_override_dim
            else:
                d_ctx = (b.d_c if self.use_mem else 0) + (min(cfg.skip_dim, 32) if self.skip is not None else 0)
        self.d_ctx = d_ctx
        self.head = HeadV03(cfg, b, d_ctx)
        self.d_m = b.k_slots * b.d_slot
        self.slot_div_weight = b.slot_div_weight

    # --- pieces used by the engine
    def encode(self, b: dict, day_sizes: list[int] | None = None):
        s_long = self.g2(b["x_g2"], b["v_g2"], sw_id=b["sw_id"], day_sizes=day_sizes)
        if self.cfg.use_g3:
            s_short = self.g3(b["x_g3"], b["v_g3"])
        else:
            s_short = self.head.g3_mask_tok.expand(s_long.shape[0], -1)
        return s_long, s_short

    def compress(self, s_long: torch.Tensor, b: dict):
        if self.cfg.compressor == "slotcomp":
            return self.comp(s_long, b["x_g2"][:, -1, CH_SIZE_RANK].float(), b["sw_id"], b["board"], b["g1_macro"], b["g1_ind"],
                             b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
        m, div = self.comp(s_long, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
        return m, div, None

    def context(self, b: dict, m_past: torch.Tensor | None, m_today: torch.Tensor | None, ctx_override: torch.Tensor | None):
        if self.cfg.stock_only or self.d_ctx == 0:
            return None, None
        if self.cfg.ctx_override_dim > 0:
            return ctx_override, None
        parts = []
        c_t = None
        if self.use_mem:
            g1d = None
            if self.skip is None:
                e = b["g1_etf"]
                etf0 = e[0] if (e.shape[0] > 0 and bool(b["g1_etf_mask"][0])) else torch.zeros(3, device=e.device)
                g1d = torch.cat([b["g1_macro"], etf0], -1)
            c_t = self.mem(m_past, m_today, g1_direct_t=g1d)
            parts.append(c_t)
        if self.skip is not None:
            parts.append(self.skip(b["skip_macro"], b["skip_ind"], b["skip_ind_mask"], b["skip_etf"], b["skip_etf_mask"]))
        return torch.cat(parts, -1), c_t

    def forward_day(self, b: dict, m_past: torch.Tensor | None, ctx_override: torch.Tensor | None = None, *, force_mask_g3: bool = False):
        s_long, s_short = self.encode(b, [b["x_g2"].shape[0]])
        m_today, div, A = (None, torch.zeros((), device=s_long.device), None)
        if self.use_mem:
            m_today, div, A = self.compress(s_long, b)
        c_tilde, c_t = self.context(b, m_past, m_today, ctx_override)
        g_h = self.gather(b["gather"]) if self.gather is not None else None
        lin = None
        if self.cfg.h_skip == "on":
            parts = ([self.g2.last_fbz] if self.g2.fb is not None else []) + ([b["gather"] * 40.0] if self.cfg.gather == "on" else [])
            lin = torch.cat(parts, -1) if parts else None
        out = self.head(s_long, s_short, g_h, c_tilde, force_mask_g3=force_mask_g3, lin=lin)
        out.update({"m_t": m_today, "slot_div": div, "A": A, "c_tilde": c_tilde, "c_t": c_t, "s_long": s_long})
        return out
