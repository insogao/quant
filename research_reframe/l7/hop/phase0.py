"""E066: L7 HOP Phase 0 — Localising E064's W3 A->B failure (synthetic only).

Spec: `research_reframe/l7_design/L7_HOP_SYNTHESIS_v0.2.md` §2.
Reuses ADAPT v0.3.1 (`v031_A`, hash `7d439c65c6276c59`, `loss="mse"`, `HP_V03`, `schedule="off"`)
and `nullmarket/adapt_worlds_v2.py` W3 on the TUNING block (`base_seed=20261208`) ONLY.
Never touches gate/test seed blocks (`20281208`, `20291210`). Default v03 code paths stay unchanged.

Arms:
  - `orig`       : E064 original (`v031_A`, all switches off) on H2a & H2b
  - `p0_1_s20`   : P0-1 `SKIP_DAYS=20` (H2a only)
  - `p0_1_s60`   : P0-1 `SKIP_DAYS=60` (H2a only)
  - `p0_2_t500`  : P0-2 `train_days=500` (H2a only; test=185 fixed)
  - `p0_2_t1200` : P0-2 `train_days=1200` (H2a only; test=185 fixed)
  - `p0_3_bhat`  : P0-3 NN + causal hand-made B_hat concatenated into c_tilde (H2a & H2b)
  - `p0_4_aux`   : P0-4 Aux state head on c_tilde supervised by biased B_hat (H2a & H2b)
  - `p0_5_lupi`  : P0-5 LUPI aux state head supervised by ex-post smoothed regime, purged across t_split (H2a & H2b)
  - `lgbm_plus`  : LGBM_plus comparator (H2a & H2b)
  - `lgbm_ic`    : LGBM + lagged(>=6d) rolling factor-IC grid {10, 20, 40} (H2b only)
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from research_reframe.common.paths import quant_root
from research_reframe.common.resources import Monitor, enforce_tree_limit, tree_rss_gib
from research_reframe.l7.adapt.build_caches import causal_rolling_zscore_1d
from research_reframe.l7.adapt.comparators import build_synthetic_lgbm_features, run_lgbm_synthetic_walkforward
from research_reframe.l7.adapt.diag_stage0 import _bayes_w3
from research_reframe.l7.adapt.gate_v2 import GATE_V2_BASE_SEED, SPENT_GATE_BASE_SEED_V02, TUNING_BASE_SEED
from research_reframe.l7.adapt.model import decoupled_variance_nll
from research_reframe.l7.adapt.run_stage0 import _rank_average_ensemble
from research_reframe.l7.adapt.train import TrainHyperParams, _build_day_tensors, _get_m_past, _set_seed, _update_ema
from research_reframe.l7.adapt.v03.analyze_unit import lean_stats, ratio
from research_reframe.l7.adapt.v03.engine_v03 import (
    HP_V03,
    _pretrain,
    gather_feats_for_day,
    group_returns,
    rank_loss,
    refresh_m,
)
from research_reframe.l7.adapt.v03.model_v03 import AdaptV03, CtxSkip, HeadV03, V03Config
from research_reframe.l7.adapt.v03.run_unit import cfg_hash
from research_reframe.l7.adapt.v03.timing import TimingSpec, assert_skip_before_entry
from research_reframe.nullmarket import adapt_worlds_v2 as gen_v2

HOP_GATE_FORBIDDEN_SEEDS = (SPENT_GATE_BASE_SEED_V02, GATE_V2_BASE_SEED, 20291210)
PANELS: tuple[int, ...] = (0, 1, 2, 3, 4)
SEEDS: tuple[int, ...] = (101, 202, 303)
V031_A_ARCH: dict[str, Any] = {"loss": "mse"}
V031_A_HP: dict[str, Any] = {"weight_decay": 1e-4}
V031_A_HASH: str = cfg_hash({"arch": V031_A_ARCH, "hp": V031_A_HP})
PURGE_DAYS: int = 6
LUPI_HALF_WIN: int = 10
IC_WINDOWS: tuple[int, ...] = (10, 20, 40)

AUDIT_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {"audit", "regime", "r_cc_hist", "oracle_score", "switch_days", "bayes_oracle_post_switch_sum"}
)


# ---------------------------------------------------------------------------
# 1. Panel builders (H2a & H2b) + strictly causal B_hat & purged LUPI labels
# ---------------------------------------------------------------------------

def make_w3_panel(
    panel_idx: int,
    *,
    variant: str = "H2a",
    train_days: int = 185,
    warmup_days: int = 250,
    test_days: int = 185,
    base_seed: int = TUNING_BASE_SEED,
) -> dict[str, Any]:
    """Generate W3 panel on the TUNING block ONLY.

    - H2a: original W3 (retains g1_etf[:, 0, :] noisy regime channel).
    - H2b: replaces g1_etf[:, 0, :] with independent pure Gaussian noise (zero correlation with regime).
    """
    if int(base_seed) != TUNING_BASE_SEED or int(base_seed) in HOP_GATE_FORBIDDEN_SEEDS:
        raise ValueError(f"Forbidden base_seed={base_seed}; Phase 0 allows TUNING_BASE_SEED={TUNING_BASE_SEED} only.")
    days = int(warmup_days) + int(train_days) + int(test_days)
    cfg = gen_v2.WorldConfig(
        world_id="W3",
        panel_idx=int(panel_idx),
        days=days,
        warmup_days=int(warmup_days),
        train_days=int(train_days),
        base_seed=int(base_seed),
    )
    pan = gen_v2.generate_world_panel(cfg)
    if variant == "H2a":
        return pan
    if variant != "H2b":
        raise ValueError(f"Unknown variant={variant!r}")

    # H2b: replace G1_0 with independent pure Gaussian noise (strictly causal rolling z-score & vol)
    pan2 = dict(pan)
    g1e = np.array(pan["g1_etf"], dtype=np.float32, copy=True)
    T = pan["T"]
    h = hashlib.sha256(f"HOP_H2b_noise:{base_seed}:p={panel_idx}:T={T}".encode()).digest()
    rng_n = np.random.default_rng(int.from_bytes(h[:8], "little"))
    raw = rng_n.normal(0.0, 1.0, size=T)
    z20 = causal_rolling_zscore_1d(raw, 20)
    # Causal 20d rolling std
    cs1 = np.r_[0.0, np.cumsum(raw)]
    cs2 = np.r_[0.0, np.cumsum(raw * raw)]
    hi = np.arange(1, T + 1)
    lo = np.maximum(0, hi - 20)
    cnt = np.maximum(hi - lo, 1)
    mu = (cs1[hi] - cs1[lo]) / cnt
    vol20 = np.sqrt(np.maximum(0.0, (cs2[hi] - cs2[lo]) / cnt - mu * mu))
    g1e[:, 0, 0] = raw.astype(np.float32)
    g1e[:, 0, 1] = z20.astype(np.float32)
    g1e[:, 0, 2] = vol20.astype(np.float32)
    pan2["g1_etf"] = g1e
    return pan2


def strip_audit_view(panel: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow dict view with ALL audit keys physically removed (enforces no-audit-in-inputs)."""
    return {k: v for k, v in panel.items() if k not in AUDIT_FORBIDDEN_KEYS}


def _causal_roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal rolling mean over [max(0, t-w+1), t], ignoring NaNs."""
    T = len(x)
    fin = np.isfinite(x)
    v = np.where(fin, x, 0.0).astype(np.float64)
    c_val = np.r_[0.0, np.cumsum(v)]
    c_cnt = np.r_[0.0, np.cumsum(fin.astype(np.float64))]
    hi = np.arange(1, T + 1)
    lo = np.maximum(0, hi - w)
    cnt = c_cnt[hi] - c_cnt[lo]
    out = np.zeros(T, dtype=np.float64)
    ok = cnt > 0
    out[ok] = (c_val[hi[ok]] - c_val[lo[ok]]) / cnt[ok]
    return out


def compute_bhat_h2a(panel_no_audit: dict[str, Any]) -> np.ndarray:
    """Strictly causal H2a B_hat (T, 4): G1_0 raw, 20d z-score, 5d rolling mean, 20d rolling mean."""
    assert "audit" not in panel_no_audit
    s0 = np.asarray(panel_no_audit["g1_etf"][:, 0, 0], dtype=np.float64)
    sz = np.asarray(panel_no_audit["g1_etf"][:, 0, 1], dtype=np.float64)
    m5 = _causal_roll_mean_1d(s0, 5)
    m20 = _causal_roll_mean_1d(s0, 20)
    return np.stack([s0, sz, m5, m20], axis=-1).astype(np.float32)


def compute_bhat_h2b(
    panel_no_audit: dict[str, Any],
    *,
    windows: tuple[int, ...] = IC_WINDOWS,
    purge_days: int = PURGE_DAYS,
) -> np.ndarray:
    """Strictly causal H2b B_hat (T, 3 * len(windows)): lagged (>= purge_days) rolling factor IC grid.

    For each day t, uses ONLY realized factor ICs at days s <= t - purge_days (so label_end_idx = s + 6 <= t).
    Factors: 20d momentum (ret20) and 5d reversal (-ret5), evaluated against y_hold_resid5 on loss_mask[s].
    """
    assert "audit" not in panel_no_audit
    T, N = panel_no_audit["T"], panel_no_audit["N"]
    ctx = panel_no_audit["g2_context_mask"]
    r_cc = np.where(ctx, panel_no_audit["g2_daily"][:, :, 0], 0.0).astype(np.float64)
    cs = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(r_cc, axis=0)])
    hi = np.arange(1, T + 1)
    ret5 = cs[hi] - cs[np.maximum(0, hi - 5)]
    ret20 = cs[hi] - cs[np.maximum(0, hi - 20)]

    y = panel_no_audit["y_hold_resid5"]
    lm = panel_no_audit["loss_mask"]
    ic_mom = gen_v2.compute_daily_rank_ic_matrix(ret20, y, lm)
    ic_rev = gen_v2.compute_daily_rank_ic_matrix(-ret5, y, lm)
    ic_diff = ic_mom - ic_rev

    # Lag strictly by purge_days so day t only sees s <= t - purge_days
    def _lag(arr: np.ndarray) -> np.ndarray:
        out = np.full(T, np.nan, dtype=np.float64)
        if purge_days < T:
            out[purge_days:] = arr[:-purge_days]
        return out

    lm_mom = _lag(ic_mom)
    lm_rev = _lag(ic_rev)
    lm_diff = _lag(ic_diff)

    cols = []
    for w in windows:
        cols.append(_causal_roll_mean_1d(lm_mom, w))
        cols.append(_causal_roll_mean_1d(lm_rev, w))
        cols.append(_causal_roll_mean_1d(lm_diff, w))
    return np.nan_to_num(np.stack(cols, axis=-1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_aux_b_targets(
    panel: dict[str, Any],
    *,
    variant: str,
    mode: str,  # "biased_bhat" (P0-4) | "lupi" (P0-5)
    lupi_half_win: int = LUPI_HALF_WIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(targets_01 [T], valid_train_mask [T])` for aux state head supervision.

    - P0-4 (`biased_bhat`): strictly causal biased B_hat sign in {0, 1}:
        H2a -> (roll_mean_20(G1_0) > 0), valid on t < t_split - PURGE_DAYS
        H2b -> (lagged_6d roll_mean_20(ic_diff) > 0), valid on t < t_split - PURGE_DAYS
    - P0-5 (`lupi`): ex-post two-sided smoothed regime over [t - lupi_half_win, t + lupi_half_win]
      mapped to [0, 1], STRICTLY PURGED so every training day has `B_end_idx = t + lupi_half_win < t_split`!
    """
    T = panel["T"]
    t_sp = panel["t_split"]
    w0 = panel["warmup_days"]
    valid = np.zeros(T, dtype=bool)
    if mode == "biased_bhat":
        no_aud = strip_audit_view(panel)
        if variant == "H2a":
            bhat = compute_bhat_h2a(no_aud)
            sig = bhat[:, 3]  # 20d causal rolling mean of G1_0
        else:
            bhat = compute_bhat_h2b(no_aud)
            sig = bhat[:, 5]  # 20d lagged(>=6d) rolling ic_diff (window=20 -> cols 3,4,5)
        tgt = (sig > 0.0).astype(np.float32)
        valid[w0 : max(w0, t_sp - PURGE_DAYS)] = True
        return tgt, valid
    elif mode == "lupi":
        reg = np.asarray(panel["audit"]["regime"], dtype=np.float64)  # {-1, +1}
        tgt = np.full(T, 0.5, dtype=np.float32)
        # Only compute on days strictly purged across t_split: B_end_idx = t + lupi_half_win < t_split
        max_t = min(t_sp - PURGE_DAYS, t_sp - lupi_half_win)
        for t in range(w0, max(w0, max_t)):
            lo = max(0, t - lupi_half_win)
            hi = t + lupi_half_win  # strictly < t_split!
            assert hi < t_sp, f"LUPI purge violation: hi={hi} >= t_split={t_sp}"
            sm = float(np.mean(reg[lo : hi + 1]))  # in [-1, 1]
            tgt[t] = float(0.5 * (sm + 1.0))       # in [0, 1]
            valid[t] = True
        return tgt, valid
    else:
        raise ValueError(f"Unknown aux mode={mode!r}")


# ---------------------------------------------------------------------------
# 2. Phase 0 Model & Engine Wrappers (leaves v03 defaults 100% untouched)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Phase0Switches:
    skip_days: int = 5                 # P0-1: {5, 20, 60}
    extra_ctx_dim: int = 0             # P0-3: >0 concatenates causal B_hat onto c_tilde
    aux_mode: str = "none"             # "none" | "biased_bhat" (P0-4) | "lupi" (P0-5)
    aux_weight: float = 0.5            # BCE weight on aux state head


class CtxSkipVarD(CtxSkip):
    """Variable-window CtxSkip (supports SKIP_DAYS in {5, 20, 60}); identical to CtxSkip when skip_days=5."""

    def __init__(self, cfg: V03Config, base_cfg, skip_days: int = 5) -> None:
        super().__init__(cfg, base_cfg)
        self.skip_days = int(skip_days)
        d = 32
        if self.skip_days != 5:
            self.summary = nn.Linear(self.skip_days * d, min(cfg.skip_dim, 32))


class AdaptV03Hop(AdaptV03):
    """Thin subclass of AdaptV03 adding Phase 0 switches (P0-1 variable skip, P0-3 B_hat input, P0-4/5 aux head).

    When all switches are at default (`skip_days=5, extra_ctx_dim=0, aux_mode="none"`),
    architecture and parameter initialization are 100% identical to `AdaptV03`.
    """

    def __init__(
        self,
        cfg: V03Config,
        *,
        max_sw_vocab: int,
        max_etf_vocab: int,
        seed: int = 0,
        sw: Phase0Switches = Phase0Switches(),
    ) -> None:
        super().__init__(cfg, max_sw_vocab=max_sw_vocab, max_etf_vocab=max_etf_vocab, seed=seed)
        self.sw = sw
        if sw.skip_days != 5 and self.skip is not None:
            self.skip = CtxSkipVarD(cfg, self.base, skip_days=sw.skip_days)
        if sw.extra_ctx_dim > 0:
            self.d_ctx = self.d_ctx + int(sw.extra_ctx_dim)
            self.head = HeadV03(cfg, self.base, self.d_ctx)
        self.aux_b_head: nn.Module | None = None
        if sw.aux_mode != "none":
            self.aux_b_head = nn.Linear(self.d_ctx, 1)

    def forward_day_hop(
        self,
        b: dict,
        m_past: torch.Tensor | None,
        extra_ctx: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        s_long, s_short = self.encode(b, [b["x_g2"].shape[0]])
        m_today, div, A = (None, torch.zeros((), device=s_long.device), None)
        if self.use_mem:
            m_today, div, A = self.compress(s_long, b)
        c_tilde, c_t = self.context(b, m_past, m_today, None)
        if extra_ctx is not None and c_tilde is not None:
            c_tilde = torch.cat([c_tilde, extra_ctx.to(c_tilde.dtype)], dim=-1)
        g_h = self.gather(b["gather"]) if self.gather is not None else None
        lin = None
        if self.cfg.h_skip == "on":
            parts = ([self.g2.last_fbz] if self.g2.fb is not None else []) + ([b["gather"] * 40.0] if self.cfg.gather == "on" else [])
            lin = torch.cat(parts, -1) if parts else None
        out = self.head(s_long, s_short, g_h, c_tilde, lin=lin)
        out.update({"m_t": m_today, "slot_div": div, "A": A, "c_tilde": c_tilde, "c_t": c_t, "s_long": s_long})
        if self.aux_b_head is not None and c_tilde is not None:
            out["b_logit"] = self.aux_b_head(c_tilde.float()).squeeze(-1)
        return out


def _skip_tokens_var_d(t: int, panel_no_audit: dict, skip_days: int) -> dict[str, np.ndarray]:
    E = panel_no_audit["g1_etf"].shape[1]
    V = panel_no_audit["g1_ind"].shape[1]
    D = int(skip_days)
    mac = np.zeros((D, panel_no_audit["g1_macro"].shape[1]), np.float32)
    ind = np.zeros((D, V, 2), np.float32)
    indm = np.zeros((D, V), bool)
    etf = np.zeros((D, E, 3), np.float32)
    etfm = np.zeros((D, E), bool)
    for j, d in enumerate(range(t - D + 1, t + 1)):
        if d < 0:
            continue
        mac[j] = panel_no_audit["g1_macro"][d]
        ind[j] = panel_no_audit["g1_ind"][d]
        indm[j] = panel_no_audit["g1_ind_mask"][d]
        etf[j] = panel_no_audit["g1_etf"][d]
        etfm[j] = panel_no_audit["g1_etf_mask"][d]
    return {"skip_macro": mac, "skip_ind": ind, "skip_ind_mask": indm, "skip_etf": etf, "skip_etf_mask": etfm}


def build_hop_day_cache(panel_no_audit: dict, dev: torch.device, t_lo: int, t_hi: int, *, skip_days: int = 5) -> dict[int, dict]:
    assert "audit" not in panel_no_audit
    ind, brd, board = group_returns(panel_no_audit)
    cache = {}
    for t in range(t_lo, t_hi):
        b = _build_day_tensors(panel_no_audit, t, dev, mask_extra_g1_slot0=False)
        idx = b["idx"]
        b["board"] = torch.from_numpy(board[idx].astype(np.int64)).to(dev)
        b["gather"] = torch.from_numpy(gather_feats_for_day(t, idx, panel_no_audit, ind, brd, board)).to(dev)
        for k, v in _skip_tokens_var_d(t, panel_no_audit, skip_days).items():
            b[k] = torch.from_numpy(v).to(dev)
        cache[t] = b
    return cache


def fit_phase0_nn(
    panel: dict[str, Any],
    *,
    variant: str = "H2a",
    sw: Phase0Switches = Phase0Switches(),
    seed: int = 101,
    device: torch.device | None = None,
    monitor: bool = False,
) -> dict[str, Any]:
    """Run one Phase 0 NN fit (reusing v031_A config, schedule='off', z_mse loss)."""
    assert_skip_before_entry(TimingSpec())
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    cfg = dataclasses.replace(V03Config(), **V031_A_ARCH)
    hp = dataclasses.replace(HP_V03, **V031_A_HP)

    no_aud = strip_audit_view(panel)
    T, N = no_aud["T"], no_aud["N"]
    w0, t_sp = no_aud["warmup_days"], no_aud["t_split"]

    # Optional P0-3 causal B_hat extra context (standardised strictly on train days w0..t_sp-6)
    extra_ctx_arr: np.ndarray | None = None
    if sw.extra_ctx_dim > 0:
        bhat = compute_bhat_h2a(no_aud) if variant == "H2a" else compute_bhat_h2b(no_aud)
        assert bhat.shape[1] == sw.extra_ctx_dim, f"B_hat dim {bhat.shape[1]} != {sw.extra_ctx_dim}"
        tr_sl = slice(w0, max(w0 + 1, t_sp - hp.purge_days))
        mu_b = np.nanmean(bhat[tr_sl], axis=0, keepdims=True)
        sd_b = np.nanstd(bhat[tr_sl], axis=0, keepdims=True) + 1e-6
        extra_ctx_arr = np.clip((bhat - mu_b) / sd_b, -4.0, 4.0).astype(np.float32)

    # Optional P0-4 / P0-5 aux state supervision targets (strictly train-only & purged)
    aux_tgt: np.ndarray | None = None
    aux_val: np.ndarray | None = None
    if sw.aux_mode != "none":
        aux_tgt, aux_val = compute_aux_b_targets(panel, variant=variant, mode=sw.aux_mode)

    mon = Monitor() if monitor else None
    t0 = time.perf_counter()
    if mon is not None:
        mon.__enter__()
    try:
        cache = build_hop_day_cache(no_aud, dev, max(0, w0 - 60), T, skip_days=sw.skip_days)
        tr_days = [t for t in range(w0, t_sp - hp.purge_days) if no_aud["loss_mask"][t].sum() >= 10]
        m_bank_days = list(range(max(0, w0 - 60), t_sp))

        _set_seed(seed)
        model = AdaptV03Hop(
            cfg,
            max_sw_vocab=max(64, int(no_aud["V_sw"]) + 2),
            max_etf_vocab=max(64, int(no_aud["E"]) + 2),
            seed=seed,
            sw=sw,
        ).to(dev)
        rng = np.random.default_rng(seed + 999)
        model.train()
        _pretrain(model, "g2", cache, tr_days, hp, rng, dev, use_amp, amp_dtype)
        if cfg.use_g3:
            _pretrain(model, "g3", cache, tr_days, hp, rng, dev, use_amp, amp_dtype)

        enc_p = list(model.g2.parameters()) + list(model.g3.parameters())
        enc_ids = {id(p) for p in enc_p}
        rest = [p for p in model.parameters() if id(p) not in enc_ids]
        opt = torch.optim.AdamW(
            [{"params": enc_p, "lr": hp.lr * hp.fusion_encoder_lr_mult}, {"params": rest, "lr": hp.lr * 1.5}],
            weight_decay=hp.weight_decay,
        )
        acc_k = max(1, hp.accum_days)
        steps = max(1, math.ceil(len(tr_days) / acc_k)) * hp.epochs_fusion
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=hp.lr * 0.1)
        model.g2.last_fbz = None
        ema = copy.deepcopy(model)
        ema.eval()

        for _ep in range(hp.epochs_fusion):
            m_cache = refresh_m(model, cache, m_bank_days, dev, use_amp, amp_dtype)
            model.train()
            order = rng.permutation(tr_days)
            opt.zero_grad(set_to_none=True)
            n_acc = 0
            for i, t in enumerate(order):
                t = int(t)
                b = cache[t]
                m_past = _get_m_past(m_cache, t, model.d_m, dev, 59) if model.use_mem else None
                ec = torch.from_numpy(extra_ctx_arr[t]).to(dev) if extra_ctx_arr is not None else None
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_day_hop(b, m_past, ec)
                    l_rank = rank_loss(cfg.loss, out["mu"].float(), b["y"], b["loss_mask"])
                    l_var = decoupled_variance_nll(
                        out["mu"].float(), out["log_var"].float(), b["y"], b["loss_mask"], model.head.cal_a, model.head.cal_b
                    )
                    loss_day = l_rank + model.slot_div_weight * out["slot_div"].float() + 0.1 * l_var
                    if aux_tgt is not None and aux_val is not None and bool(aux_val[t]) and "b_logit" in out:
                        tb = torch.tensor(float(aux_tgt[t]), device=dev, dtype=torch.float32)
                        loss_day = loss_day + float(sw.aux_weight) * F.binary_cross_entropy_with_logits(out["b_logit"], tb)
                    loss = loss_day / acc_k
                loss.backward()
                n_acc += 1
                if n_acc == acc_k or i == len(order) - 1:
                    nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    _update_ema(ema, model, hp.ema_decay)
                    n_acc = 0

        # Evaluate EMA model causally across train (for c_tilde probe) and test (for preds & B recovery)
        m_eval = refresh_m(ema, cache, m_bank_days, dev, use_amp, amp_dtype)
        ema.eval()
        preds = np.full((T, N), np.nan, np.float32)
        ctil = np.full((T, ema.d_ctx), np.nan, np.float32) if ema.d_ctx > 0 else None
        b_prob = np.full(T, np.nan, np.float32) if ema.aux_b_head is not None else None
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            for t in range(w0, T):
                b = cache[t]
                idx = b["idx"]
                if len(idx) == 0:
                    if ema.use_mem and t >= t_sp:
                        m_eval[t] = torch.zeros(ema.d_m, device=dev)
                    continue
                mp = _get_m_past(m_eval, t, ema.d_m, dev, 59) if ema.use_mem else None
                ec = torch.from_numpy(extra_ctx_arr[t]).to(dev) if extra_ctx_arr is not None else None
                out = ema.forward_day_hop(b, mp, ec)
                if t >= t_sp:
                    preds[t, idx] = out["mu"].float().cpu().numpy()
                    if ema.use_mem:
                        m_eval[t] = out["m_t"].detach().float()
                if ctil is not None and out["c_tilde"] is not None:
                    ctil[t] = out["c_tilde"].float().cpu().numpy()
                if b_prob is not None and "b_logit" in out:
                    b_prob[t] = float(torch.sigmoid(out["b_logit"]).item())
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    finally:
        if mon is not None:
            mon.__exit__(None, None, None)

    elapsed = round(time.perf_counter() - t0, 2)
    peak_alloc = round(float(torch.cuda.max_memory_allocated(dev)) / (1024**3), 3) if dev.type == "cuda" else 0.0
    peak_res = round(float(torch.cuda.max_memory_reserved(dev)) / (1024**3), 3) if dev.type == "cuda" else 0.0
    del cache, model, ema
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    enforce_tree_limit()

    res: dict[str, Any] = {
        "preds": preds,
        "elapsed_sec": elapsed,
        "peak_vram_alloc_gib": peak_alloc,
        "peak_vram_reserved_gib": peak_res,
        "rss_gib": round(tree_rss_gib(), 2),
        "config_hash": V031_A_HASH,
    }
    if ctil is not None:
        res["c_tilde"] = ctil
    if b_prob is not None:
        res["b_prob"] = b_prob
    if mon is not None:
        ms = mon.result()
        res["mean_gpu_util_pct"] = round(float(ms.get("mean_gpu_utilization", 0.0)), 2)
    return res


# ---------------------------------------------------------------------------
# 3. LGBM Comparators (LGBM_plus + H2b LGBM_ic_grid)
# ---------------------------------------------------------------------------

def run_lgbm_ic_grid(
    panel: dict[str, Any],
    *,
    seed: int = 101,
    n_jobs: int = 8,
    monthly_refit: bool = True,
    refit_step: int = 20,
) -> np.ndarray:
    """H2b comparator: LGBM_89D + lagged(>=6d) rolling factor-IC grid {10, 20, 40} + ret5/ret20 cross-terms."""
    no_aud = strip_audit_view(panel)
    X_base = build_synthetic_lgbm_features(no_aud, include_g1_plus=False)  # (T, N, F)
    bhat = compute_bhat_h2b(no_aud)  # (T, 9): for w in {10,20,40}: ic_mom, ic_rev, ic_diff
    T, N, _ = X_base.shape
    ret5 = X_base[:, :, 8]
    ret20 = X_base[:, :, 10]
    extra = []
    for k in range(bhat.shape[1]):
        bk = np.broadcast_to(bhat[:, k : k + 1], (T, N))
        extra.append(bk)
    # Explicit interactions with ic_diff for each window (cols 2, 5, 8)
    for idx_d in (2, 5, 8):
        bd = np.broadcast_to(bhat[:, idx_d : idx_d + 1], (T, N))
        extra.extend([bd * ret5, bd * ret20])
    X_all = np.concatenate([X_base, np.stack(extra, axis=-1).astype(np.float32)], axis=-1)

    y_all = no_aud["y_hold_resid5"]
    loss_m = no_aud["loss_mask"]
    ctx_m = no_aud["g2_context_mask"]
    w_start = no_aud["warmup_days"]
    t_split = no_aud["t_split"]
    preds = np.full((T, N), np.nan, dtype=np.float32)

    refit_days = list(range(t_split, T, refit_step)) if monthly_refit else [t_split]
    for ri, t_k in enumerate(refit_days):
        t_next = refit_days[ri + 1] if (ri + 1) < len(refit_days) else T
        tr_end = t_k - PURGE_DAYS
        if tr_end <= w_start + 20:
            continue
        tr_mask = loss_m[w_start:tr_end] & np.isfinite(y_all[w_start:tr_end])
        X_tr = X_all[w_start:tr_end][tr_mask]
        y_tr = y_all[w_start:tr_end][tr_mask]
        if len(y_tr) < 500:
            continue
        mdl = lgb.LGBMRegressor(
            n_estimators=200,
            num_leaves=31,
            min_child_samples=max(40, int(0.005 * len(y_tr))),
            learning_rate=0.05,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=10.0,
            random_state=seed + ri,
            n_jobs=n_jobs,
            verbose=-1,
        )
        mdl.fit(X_tr, y_tr)
        for t in range(t_k, t_next):
            m = ctx_m[t]
            if m.sum() == 0:
                continue
            preds[t, m] = mdl.predict(X_all[t, m]).astype(np.float32)
    return preds


# ---------------------------------------------------------------------------
# 4. B-recovery & evaluation helpers
# ---------------------------------------------------------------------------

def b_recovery_metrics(
    panel: dict[str, Any],
    *,
    c_tilde: np.ndarray | None = None,
    b_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Time-series R^2 & AUROC against true regime (test span), plus R^2 vs causal Bayes posterior (2*pp-1)."""
    T, w0, t_sp = panel["T"], panel["warmup_days"], panel["t_split"]
    reg = np.asarray(panel["audit"]["regime"], dtype=np.float64)  # {-1, +1}
    _, pp, _, _ = _bayes_w3(panel)
    bayes_b = 2.0 * pp - 1.0  # in [-1, 1]
    te = slice(t_sp, T - PURGE_DAYS)
    y_te = reg[te]
    y_te_01 = (y_te > 0).astype(int)
    b_te = bayes_b[te]

    def _r2(yt: np.ndarray, yh: np.ndarray) -> float:
        ok = np.isfinite(yt) & np.isfinite(yh)
        if ok.sum() < 10:
            return float("nan")
        yt, yh = yt[ok], yh[ok]
        denom = float(np.sum((yt - np.mean(yt)) ** 2))
        return float(1.0 - np.sum((yt - yh) ** 2) / max(denom, 1e-12))

    def _auc(y01: np.ndarray, sc: np.ndarray) -> float:
        ok = np.isfinite(sc)
        if ok.sum() < 10 or len(np.unique(y01[ok])) < 2:
            return float("nan")
        return float(roc_auc_score(y01[ok], sc[ok]))

    out: dict[str, float] = {}
    if b_prob is not None:
        bp_te = 2.0 * b_prob[te].astype(np.float64) - 1.0
        out["head_r2_truth"] = round(_r2(y_te, bp_te), 4)
        out["head_auroc_truth"] = round(_auc(y_te_01, bp_te), 4)
        out["head_r2_bayes"] = round(_r2(b_te, bp_te), 4)

    if c_tilde is not None:
        # Linear ridge probe on c_tilde: fit on train (w0..t_sp-6), eval on test
        tr = slice(w0, t_sp - PURGE_DAYS)
        Xa = c_tilde[tr].astype(np.float64)
        ya = reg[tr]
        Xb = c_tilde[te].astype(np.float64)
        oka = np.isfinite(Xa).all(1)
        okb = np.isfinite(Xb).all(1)
        if oka.sum() >= 20 and okb.sum() >= 10:
            mu, sd = Xa[oka].mean(0), Xa[oka].std(0) + 1e-6
            A = np.c_[(Xa[oka] - mu) / sd, np.ones(oka.sum())]
            B = np.c_[(Xb[okb] - mu) / sd, np.ones(okb.sum())]
            regm = 10.0 * np.eye(A.shape[1])
            regm[-1, -1] = 0.0
            yh = B @ np.linalg.solve(A.T @ A + regm, A.T @ ya[oka])
            out["probe_r2_truth"] = round(_r2(y_te[okb], yh), 4)
            out["probe_auroc_truth"] = round(_auc(y_te_01[okb], yh), 4)
            out["probe_r2_bayes"] = round(_r2(b_te[okb], yh), 4)
    return out


# ---------------------------------------------------------------------------
# 5. Full Phase 0 job registry & runner
# ---------------------------------------------------------------------------

def build_phase0_jobs() -> list[dict[str, Any]]:
    """All Phase 0 jobs: 5 panels x 3 seeds, H2a and H2b per §2."""
    jobs: list[dict[str, Any]] = []

    def add(arm: str, variant: str, kind: str, **kw: Any) -> None:
        for p in PANELS:
            for s in SEEDS:
                jobs.append({"arm": arm, "variant": variant, "kind": kind, "panel": p, "seed": s, **kw})

    # H2a (retains G1_0)
    add("orig", "H2a", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "none"})
    add("p0_1_s20", "H2a", "nn", train_days=185, sw={"skip_days": 20, "extra_ctx_dim": 0, "aux_mode": "none"})
    add("p0_1_s60", "H2a", "nn", train_days=185, sw={"skip_days": 60, "extra_ctx_dim": 0, "aux_mode": "none"})
    add("p0_2_t500", "H2a", "nn", train_days=500, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "none"})
    add("p0_2_t1200", "H2a", "nn", train_days=1200, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "none"})
    add("p0_3_bhat", "H2a", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 4, "aux_mode": "none"})
    add("p0_4_aux", "H2a", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "biased_bhat"})
    add("p0_5_lupi", "H2a", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "lupi"})
    add("lgbm_plus", "H2a", "lgbm_plus", train_days=185)

    # H2b (G1_0 replaced with pure noise)
    add("orig", "H2b", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "none"})
    add("p0_3_bhat", "H2b", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 9, "aux_mode": "none"})
    add("p0_4_aux", "H2b", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "biased_bhat"})
    add("p0_5_lupi", "H2b", "nn", train_days=185, sw={"skip_days": 5, "extra_ctx_dim": 0, "aux_mode": "lupi"})
    add("lgbm_plus", "H2b", "lgbm_plus", train_days=185)
    add("lgbm_ic", "H2b", "lgbm_ic", train_days=185)

    return jobs


def run_all_phase0(out_dir: Path, *, only_arms: set[str] | None = None, n_jobs_cpu: int = 8) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = build_phase0_jobs()
    if only_arms:
        jobs = [j for j in jobs if f"{j['variant']}:{j['arm']}" in only_arms or j["arm"] in only_arms]

    panel_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
    t_all = time.perf_counter()
    done = 0
    for ji, job in enumerate(jobs):
        arm, var, p, s = job["arm"], job["variant"], job["panel"], job["seed"]
        tr_d = int(job.get("train_days", 185))
        d_arm = out_dir / "ckpts" / var / arm
        d_arm.mkdir(parents=True, exist_ok=True)
        npz_p = d_arm / f"p{p}_s{s}.npz"
        js_p = d_arm / f"p{p}_s{s}.json"
        if npz_p.exists() and js_p.exists():
            done += 1
            continue

        pkey = (var, p, tr_d)
        if pkey not in panel_cache:
            panel_cache[pkey] = make_w3_panel(p, variant=var, train_days=tr_d, base_seed=TUNING_BASE_SEED)
        pan = panel_cache[pkey]

        if job["kind"] == "nn":
            sw = Phase0Switches(**job["sw"])
            res = fit_phase0_nn(pan, variant=var, sw=sw, seed=s, device=dev, monitor=False)
            arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
            meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
            meta["b_recovery"] = b_recovery_metrics(pan, c_tilde=arrays.get("c_tilde"), b_prob=arrays.get("b_prob"))
        elif job["kind"] == "lgbm_plus":
            t0 = time.perf_counter()
            pr = run_lgbm_synthetic_walkforward(pan, include_g1_plus=True, monthly_refit=True, seed=s, n_jobs=n_jobs_cpu)
            arrays = {"preds": pr.astype(np.float32)}
            meta = {"elapsed_sec": round(time.perf_counter() - t0, 2), "b_recovery": {}}
        elif job["kind"] == "lgbm_ic":
            t0 = time.perf_counter()
            pr = run_lgbm_ic_grid(pan, seed=s, n_jobs=n_jobs_cpu, monthly_refit=True)
            arrays = {"preds": pr.astype(np.float32)}
            meta = {"elapsed_sec": round(time.perf_counter() - t0, 2), "b_recovery": {}}
        else:
            raise ValueError(job["kind"])

        meta["ic_ratio"] = round(ratio(arrays["preds"], pan), 5)
        meta["oracle_ic"] = round(float(pan["audit"]["oracle_ic_test_mean"]), 5)
        meta["lean"] = {k: round(float(v), 5) if np.isfinite(v) else None for k, v in lean_stats(arrays["preds"], pan).items()}
        meta["job"] = job
        np.savez_compressed(npz_p, **arrays)
        js_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        done += 1
        print(
            f"[Phase0 {done}/{len(jobs)}] {var}/{arm} p{p} s{s}: "
            f"IC/orc={meta['ic_ratio']:.4f} lean={meta['lean']['lean_corr0']} "
            f"t={meta['elapsed_sec']}s vram={meta.get('peak_vram_reserved_gib', 0):.2f}G",
            flush=True,
        )

    return summarize_phase0(out_dir)


def summarize_phase0(out_dir: Path) -> dict[str, Any]:
    """Aggregate 3-seed rank-average ensembles across 5 tuning panels for every Phase 0 arm."""
    jobs = build_phase0_jobs()
    arm_specs: list[tuple[str, str, int]] = []
    seen = set()
    for j in jobs:
        key = (j["variant"], j["arm"], int(j.get("train_days", 185)))
        if key not in seen:
            seen.add(key)
            arm_specs.append(key)

    summary: dict[str, Any] = {"v031_a_hash": V031_A_HASH, "base_seed": TUNING_BASE_SEED, "arms": {}}
    panel_cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    def _med(xs: list[float]) -> float | None:
        v = [x for x in xs if x is not None and np.isfinite(x)]
        return round(float(np.median(v)), 4) if v else None

    for var, arm, tr_d in arm_specs:
        d_arm = out_dir / "ckpts" / var / arm
        ratios, leans, accs, postsws, bsums = [], [], [], [], []
        pr_r2, pr_auc, pr_br2 = [], [], []
        hd_r2, hd_auc, hd_br2 = [], [], []
        n_ok = 0
        for p in PANELS:
            zs = []
            ms = []
            for s in SEEDS:
                npz_p, js_p = d_arm / f"p{p}_s{s}.npz", d_arm / f"p{p}_s{s}.json"
                if not (npz_p.exists() and js_p.exists()):
                    break
                zs.append(np.load(npz_p))
                ms.append(json.loads(js_p.read_text(encoding="utf-8")))
            if len(zs) != len(SEEDS):
                continue
            pkey = (var, p, tr_d)
            if pkey not in panel_cache:
                panel_cache[pkey] = make_w3_panel(p, variant=var, train_days=tr_d, base_seed=TUNING_BASE_SEED)
            pan = panel_cache[pkey]
            ens_pred = _rank_average_ensemble([z["preds"] for z in zs], pan["g2_context_mask"])
            ratios.append(ratio(ens_pred, pan))
            ls = lean_stats(ens_pred, pan)
            leans.append(ls["lean_corr0"])
            accs.append(ls["lean_acc_6_10"])
            postsws.append(ls["postsw20"])
            bsums.append(ls["bayes_sum"])
            # Average seed B-recovery metrics on panel p
            for m in ms:
                br = m.get("b_recovery") or {}
                if "probe_r2_truth" in br:
                    pr_r2.append(br["probe_r2_truth"])
                    pr_auc.append(br["probe_auroc_truth"])
                    pr_br2.append(br["probe_r2_bayes"])
                if "head_r2_truth" in br:
                    hd_r2.append(br["head_r2_truth"])
                    hd_auc.append(br["head_auroc_truth"])
                    hd_br2.append(br["head_r2_bayes"])
            n_ok += 1
        summary["arms"][f"{var}:{arm}"] = {
            "variant": var,
            "arm": arm,
            "train_days": tr_d,
            "n_panels": n_ok,
            "ic_over_oracle": _med(ratios),
            "lean_corr0": _med(leans),
            "lean_acc_6_10": _med(accs),
            "postsw20": _med(postsws),
            "bayes_postsw20": _med(bsums),
            "probe_r2_truth": _med(pr_r2),
            "probe_auroc_truth": _med(pr_auc),
            "probe_r2_bayes": _med(pr_br2),
            "head_r2_truth": _med(hd_r2),
            "head_auroc_truth": _med(hd_auc),
            "head_r2_bayes": _med(hd_br2),
            "per_panel_ic_ratio": [round(x, 4) for x in ratios],
        }

    (out_dir / "PHASE0_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="E066 L7 HOP Phase 0 runner (RTX 4060 single process).")
    ap.add_argument("--mode", choices=["profile", "repro", "run", "summarize"], required=True)
    ap.add_argument("--out-dir", type=str, default=str(quant_root() / "research_reframe/l7/hop/results/phase0"))
    ap.add_argument("--arms", type=str, default="", help="Optional comma-separated filter e.g. H2a:orig,H2a:p0_1_s20")
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "profile":
        # Profile heaviest Phase 0 fit (P0-2 train_days=1200, T=1635) + baseline (train_days=185) on RTX 4060
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prof = {}
        for tag, tr_d, sd_win in [("base_t185_s5", 185, 5), ("heavy_t1200_s5", 1200, 5), ("skip_t185_s60", 185, 60)]:
            pan = make_w3_panel(0, variant="H2a", train_days=tr_d, base_seed=TUNING_BASE_SEED)
            res = fit_phase0_nn(pan, variant="H2a", sw=Phase0Switches(skip_days=sd_win), seed=101, device=dev, monitor=True)
            prof[tag] = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
            prof[tag]["vram_pass_le_5gb"] = bool(res["peak_vram_reserved_gib"] <= 5.0)
        (out_dir / "PHASE0_PROFILE.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
        print(json.dumps(prof, indent=2))
        return

    if args.mode == "repro":
        res = run_all_phase0(out_dir, only_arms={"H2a:orig", "H2a:lgbm_plus"}, n_jobs_cpu=args.n_jobs)
        print(json.dumps({k: v for k, v in res["arms"].items() if k in ("H2a:orig", "H2a:lgbm_plus")}, indent=2))
        return

    if args.mode == "summarize":
        print(json.dumps(summarize_phase0(out_dir), indent=2))
        return

    only = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms else None
    res = run_all_phase0(out_dir, only_arms=only, n_jobs_cpu=args.n_jobs)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
