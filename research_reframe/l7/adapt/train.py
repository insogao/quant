"""Training & inference engine for L7 ADAPT (§2 & §3).

Implements:
- Staged unimodal pretraining: Stage 1 G2-only -> Stage 2 G3-only -> Stage 3 full fusion (reduced encoder LR initially);
- Cached stop-gradient `m_{t-59..t-1}` refreshed per epoch by the frozen-per-epoch compressor (only day t backprops);
- Group masking `p=0.25` (at least one stock-varying group kept) + day-level `c_t` dropout `0.2` + slot diversity penalty;
- ListNet ranking loss strictly on `loss_mask` (never feeding into `context_t`) + decoupled stop-grad variance NLL;
- Cosine LR + EMA weights;
- Cold quarterly fit + purged monthly fine-tune (`label_end < t_m`, optimizer state reset, fixed small steps on recent window).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from research_reframe.l7.adapt.model import (
    AdaptConfig,
    AdaptModel,
    compute_effective_rank,
    decoupled_variance_nll,
    listnet_loss,
    make_adapt_config,
)


@dataclass(frozen=True)
class TrainHyperParams:
    epochs_g2_pre: int = 3
    epochs_g3_pre: int = 3
    epochs_fusion: int = 4
    lr: float = 1.0e-3
    fusion_encoder_lr_mult: float = 0.25
    weight_decay: float = 3e-2
    ema_decay: float = 0.90
    accum_days: int = 4
    pretrain_batch_days: int = 8
    finetune_steps: int = 10
    finetune_lr: float = 6e-4
    finetune_window_days: int = 30
    monthly_step_days: int = 20
    purge_days: int = 6       # label_end(s) = s + 6 < t_m => s <= t_m - 7
    grad_clip: float = 1.0


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_day_tensors(
    panel: dict[str, Any],
    t: int,
    device: torch.device,
    *,
    exclude_bse: bool = False,
    mask_extra_g1_slot0: bool = False,
    sub_ctx_indices: np.ndarray | None = None,
) -> dict[str, torch.Tensor | np.ndarray]:
    """Slice strictly causal day-t tensors for the `t`-known `context_t` stock set."""
    ctx_t = panel["g2_context_mask"][t].copy()
    if exclude_bse:
        ctx_t = ctx_t & (~panel["g2_is_bse"])
    idx = np.flatnonzero(ctx_t) if sub_ctx_indices is None else sub_ctx_indices

    # 250-day window [t-249..t] (left-padded with zeros & valid=False if t < 249)
    lo250 = t - 249
    if lo250 >= 0:
        x_g2_np = np.asarray(panel["g2_daily"][lo250 : t + 1, idx, :], dtype=np.float32)  # (250, M, 8)
        v_g2_np = np.asarray(panel["g2_context_mask"][lo250 : t + 1, idx], dtype=bool)
    else:
        pad = -lo250
        x_g2_np = np.zeros((250, len(idx), panel["g2_daily"].shape[-1]), dtype=np.float32)
        v_g2_np = np.zeros((250, len(idx)), dtype=bool)
        x_g2_np[pad:] = np.asarray(panel["g2_daily"][0 : t + 1, idx, :], dtype=np.float32)
        v_g2_np[pad:] = np.asarray(panel["g2_context_mask"][0 : t + 1, idx], dtype=bool)
    # Transpose to (M, 250, 8) and (M, 250)
    x_g2_np = np.transpose(x_g2_np, (1, 0, 2))
    v_g2_np = np.transpose(v_g2_np, (1, 0))

    # 5-day G3 window [t-4..t] -> (M, 5, 4, 6)
    lo5 = t - 4
    if lo5 >= 0:
        x_g3_np = np.asarray(panel["g3_session"][lo5 : t + 1, idx, :, :], dtype=np.float32)
        v_g3_np = np.asarray(panel["g3_valid"][lo5 : t + 1, idx], dtype=bool)
    else:
        pad5 = -lo5
        x_g3_np = np.zeros((5, len(idx), 4, panel["g3_session"].shape[-1]), dtype=np.float32)
        v_g3_np = np.zeros((5, len(idx)), dtype=bool)
        x_g3_np[pad5:] = np.asarray(panel["g3_session"][0 : t + 1, idx, :, :], dtype=np.float32)
        v_g3_np[pad5:] = np.asarray(panel["g3_valid"][0 : t + 1, idx], dtype=bool)
    x_g3_np = np.transpose(x_g3_np, (1, 0, 2, 3))
    v_g3_np = np.transpose(v_g3_np, (1, 0))

    sw_np = np.asarray(panel["g2_sw_id"][t, idx], dtype=np.int64)
    g1_m = np.asarray(panel["g1_macro"][t], dtype=np.float32)
    g1_i = np.asarray(panel["g1_ind"][t], dtype=np.float32)
    g1_im = np.asarray(panel["g1_ind_mask"][t], dtype=bool)
    g1_e = np.asarray(panel["g1_etf"][t], dtype=np.float32).copy()
    g1_em = np.asarray(panel["g1_etf_mask"][t], dtype=bool).copy()
    if mask_extra_g1_slot0 and g1_e.shape[0] > 0:
        g1_e[0, :] = 0.0
        g1_em[0] = False

    # Separate loss set (NEVER used in context_t or G1!)
    y_np = np.asarray(panel["y_hold_resid5"][t, idx], dtype=np.float32)
    lm_np = np.asarray(panel["loss_mask"][t, idx], dtype=bool) & np.isfinite(y_np)
    y_np = np.where(lm_np, y_np, 0.0).astype(np.float32)

    return {
        "idx": idx,
        "x_g2": torch.from_numpy(x_g2_np).to(device, non_blocking=True),
        "v_g2": torch.from_numpy(v_g2_np).to(device, non_blocking=True),
        "x_g3": torch.from_numpy(x_g3_np).to(device, non_blocking=True),
        "v_g3": torch.from_numpy(v_g3_np).to(device, non_blocking=True),
        "sw_id": torch.from_numpy(sw_np).to(device, non_blocking=True),
        "g1_macro": torch.from_numpy(g1_m).to(device, non_blocking=True),
        "g1_ind": torch.from_numpy(g1_i).to(device, non_blocking=True),
        "g1_ind_mask": torch.from_numpy(g1_im).to(device, non_blocking=True),
        "g1_etf": torch.from_numpy(g1_e).to(device, non_blocking=True),
        "g1_etf_mask": torch.from_numpy(g1_em).to(device, non_blocking=True),
        "y": torch.from_numpy(y_np).to(device, non_blocking=True),
        "loss_mask": torch.from_numpy(lm_np).to(device, non_blocking=True),
    }


@torch.no_grad()
def refresh_cached_m_bank(
    model: AdaptModel,
    panel: dict[str, Any],
    day_indices: list[int],
    device: torch.device,
    *,
    exclude_bse: bool = False,
    mask_extra_g1_slot0: bool = False,
) -> dict[int, torch.Tensor]:
    """Compute stop-gradient cached `m_t` for each day in `day_indices` using the frozen-per-epoch compressor."""
    was_train = model.training
    model.eval()
    m_cache: dict[int, torch.Tensor] = {}
    for t in day_indices:
        b = _build_day_tensors(panel, t, device, exclude_bse=exclude_bse, mask_extra_g1_slot0=mask_extra_g1_slot0)
        if len(b["idx"]) == 0:
            m_cache[t] = torch.zeros(model.cfg.k_slots * model.cfg.d_slot, device=device)
            continue
        s_long = model.g2(b["x_g2"], b["v_g2"], sw_id=b["sw_id"])
        m_t, _ = model.compress_day(s_long, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
        m_cache[t] = m_t.detach()
    if was_train:
        model.train()
    return m_cache


def _get_m_past(m_cache: dict[int, torch.Tensor], t: int, d_m: int, device: torch.device, window: int = 59) -> torch.Tensor:
    rows = []
    for s in range(max(0, t - window), t):
        if s in m_cache:
            rows.append(m_cache[s].detach())
    if not rows:
        return torch.zeros((1, d_m), device=device)
    return torch.stack(rows, dim=0)


def _update_ema(ema_model: AdaptModel, model: AdaptModel, decay: float) -> None:
    with torch.no_grad():
        for pe, p in zip(ema_model.parameters(), model.parameters()):
            pe.mul_(decay).add_(p, alpha=1.0 - decay)


def fit_and_predict_adapt_synthetic(
    panel: dict[str, Any],
    *,
    rung: str = "M",
    seed: int = 101,
    hp: TrainHyperParams = TrainHyperParams(),
    device: torch.device | None = None,
    enable_monthly_finetune: bool = True,
    exclude_bse: bool = False,
    mask_extra_g1_slot0: bool = False,
    return_diagnostics: bool = False,
) -> dict[str, Any]:
    """Train ADAPT (staged unimodal pretrain -> fusion + cached stop-grad memory + purged monthly fine-tune)
    on one synthetic world panel and return full test predictions + group/rank diagnostics."""
    _set_seed(seed)
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_adapt_config(
        rung,
        max_sw_vocab=max(64, int(panel["V_sw"]) + 2),
        max_etf_vocab=max(64, int(panel["E"]) + 2),
    )
    model = AdaptModel(cfg).to(dev)
    d_m = cfg.k_slots * cfg.d_slot

    T, N = panel["T"], panel["N"]
    w_start = panel["warmup_days"]
    t_split = panel["t_split"]
    # Strict 6-day purge before t_split: label_end(s) = s + 6 < t_split => s <= t_split - 7
    tr_days = [t for t in range(w_start, t_split - hp.purge_days) if panel["loss_mask"][t].sum() >= 10]
    m_bank_days = list(range(max(0, w_start - 60), t_split))

    rng = np.random.default_rng(seed + 999)

    # Pre-cache day tensors on synthetic panels (T ~ 620, N ~ 96 => tiny ~25 MB -> huge speedup!)
    day_cache: dict[int, dict[str, Any]] = {}
    for t in range(max(0, w_start - 60), T):
        day_cache[t] = _build_day_tensors(panel, t, dev, exclude_bse=exclude_bse, mask_extra_g1_slot0=mask_extra_g1_slot0)

    # ---- Stage 1: Batched unimodal pretrain G2-only (§2 starvation control) ----
    use_amp = (dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    opt_g2 = torch.optim.AdamW(model.g2.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    model.train()
    bd = max(1, hp.pretrain_batch_days)
    for _ep in range(hp.epochs_g2_pre):
        order = rng.permutation(tr_days)
        for i0 in range(0, len(order), bd):
            chunk = [int(x) for x in order[i0 : i0 + bd]]
            opt_g2.zero_grad(set_to_none=True)
            xs = torch.cat([day_cache[t]["x_g2"] for t in chunk], dim=0)
            vs = torch.cat([day_cache[t]["v_g2"] for t in chunk], dim=0)
            sws = torch.cat([day_cache[t]["sw_id"] for t in chunk], dim=0)
            sizes = [day_cache[t]["x_g2"].shape[0] for t in chunk]
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                sl_all = model.g2(xs, vs, sw_id=sws)
                mu_all = model.g2.aux_head(sl_all).squeeze(-1).float()
                loss_sum = torch.tensor(0.0, device=dev)
                pos = 0
                for t, sz in zip(chunk, sizes):
                    loss_sum = loss_sum + listnet_loss(mu_all[pos : pos + sz], day_cache[t]["y"], day_cache[t]["loss_mask"])
                    pos += sz
                loss = loss_sum / len(chunk)
            loss.backward()
            nn.utils.clip_grad_norm_(model.g2.parameters(), hp.grad_clip)
            opt_g2.step()

    # ---- Stage 2: Batched unimodal pretrain G3-only (§2 starvation control) ----
    if cfg.enable_g3:
        opt_g3 = torch.optim.AdamW(model.g3.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
        for _ep in range(hp.epochs_g3_pre):
            order = rng.permutation(tr_days)
            for i0 in range(0, len(order), bd):
                chunk = [int(x) for x in order[i0 : i0 + bd]]
                opt_g3.zero_grad(set_to_none=True)
                xs = torch.cat([day_cache[t]["x_g3"] for t in chunk], dim=0)
                vs = torch.cat([day_cache[t]["v_g3"] for t in chunk], dim=0)
                sizes = [day_cache[t]["x_g3"].shape[0] for t in chunk]
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    ss_all = model.g3(xs, vs)
                    mu_all = model.g3.aux_head(ss_all).squeeze(-1).float()
                    loss_sum = torch.tensor(0.0, device=dev)
                    pos = 0
                    for t, sz in zip(chunk, sizes):
                        loss_sum = loss_sum + listnet_loss(mu_all[pos : pos + sz], day_cache[t]["y"], day_cache[t]["loss_mask"])
                        pos += sz
                    loss = loss_sum / len(chunk)
                loss.backward()
                nn.utils.clip_grad_norm_(model.g3.parameters(), hp.grad_clip)
                opt_g3.step()

    # ---- Stage 3: Full fusion with cached stop-grad m_{t-59..t-1}, accum_days, cosine LR, EMA ----
    param_groups = [
        {"params": list(model.g2.parameters()) + list(model.g3.parameters()), "lr": hp.lr * hp.fusion_encoder_lr_mult},
        {"params": list(model.g1_comp.parameters()) + list(model.g1_mem.parameters()) + list(model.g4.parameters()), "lr": hp.lr * 1.5},
    ]
    opt = torch.optim.AdamW(param_groups, weight_decay=hp.weight_decay)
    acc_k = max(1, hp.accum_days)
    steps_per_ep = max(1, math.ceil(len(tr_days) / acc_k))
    total_steps = max(1, hp.epochs_fusion * steps_per_ep)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=hp.lr * 0.1)
    ema_model = copy.deepcopy(model)
    ema_model.eval()

    for _ep in range(hp.epochs_fusion):
        # Refresh frozen-per-epoch cached stop-gradient m_t bank
        m_cache: dict[int, torch.Tensor] = {}
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            for t in m_bank_days:
                b = day_cache[t]
                if len(b["idx"]) == 0:
                    m_cache[t] = torch.zeros(d_m, device=dev)
                    continue
                sl = model.g2(b["x_g2"], b["v_g2"], sw_id=b["sw_id"])
                mt, _ = model.compress_day(sl, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
                m_cache[t] = mt.detach().float()
        model.train()
        order = rng.permutation(tr_days)
        opt.zero_grad(set_to_none=True)
        n_acc = 0
        for idx_i, t in enumerate(order):
            ti = int(t)
            b = day_cache[ti]
            m_past = _get_m_past(m_cache, ti, d_m, dev, window=59)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_day(
                    b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
                    b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"],
                    m_past, mode="full",
                )
                l_rank = listnet_loss(out["mu"].float(), b["y"], b["loss_mask"])
                l_var = decoupled_variance_nll(out["mu"].float(), out["log_var"].float(), b["y"], b["loss_mask"], model.g4.cal_a, model.g4.cal_b)
                loss = (l_rank + cfg.slot_div_weight * out["slot_div"].float() + 0.1 * l_var) / acc_k
            loss.backward()
            n_acc += 1
            if n_acc == acc_k or idx_i == len(order) - 1:
                nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                _update_ema(ema_model, model, hp.ema_decay)
                n_acc = 0

    # ---- Inference across test span [t_split..T) with purged monthly fine-tune (§3) ----
    preds = np.full((T, N), np.nan, dtype=np.float32)
    preds_g2 = np.full((T, N), np.nan, dtype=np.float32)
    preds_g3 = np.full((T, N), np.nan, dtype=np.float32)
    preds_no_g3 = np.full((T, N), np.nan, dtype=np.float32)
    m_test_list: list[torch.Tensor] = []

    active_model = copy.deepcopy(ema_model)
    # Build initial causal m_cache up to t_split - 1
    m_eval_cache: dict[int, torch.Tensor] = {}
    active_model.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
        for t in range(max(0, t_split - 60), t_split):
            b = day_cache[t]
            if len(b["idx"]) == 0:
                m_eval_cache[t] = torch.zeros(d_m, device=dev)
                continue
            sl = active_model.g2(b["x_g2"], b["v_g2"], sw_id=b["sw_id"])
            mt, _ = active_model.compress_day(sl, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
            m_eval_cache[t] = mt.detach().float()

    step = hp.monthly_step_days if enable_monthly_finetune else (T - t_split)
    for t_blk in range(t_split, T, step):
        t_blk_end = min(T, t_blk + step)

        # Purged monthly fine-tune at month boundaries AFTER t_split (optimizer state reset, label_end < t_blk!)
        if enable_monthly_finetune and t_blk > t_split:
            ft_end = t_blk - hp.purge_days  # strictly label_end(s) = s + 6 < t_blk => s <= t_blk - 7!
            ft_start = max(w_start, ft_end - hp.finetune_window_days)
            ft_days = [s for s in range(ft_start, ft_end) if panel["loss_mask"][s].sum() >= 10]
            if len(ft_days) >= 5:
                # Fresh optimizer state (reset per §3)
                ft_opt = torch.optim.AdamW(active_model.parameters(), lr=hp.finetune_lr, weight_decay=hp.weight_decay)
                # Refresh m_cache causally over [ft_start-60..ft_end)
                active_model.eval()
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    for s in range(max(0, ft_start - 60), ft_end):
                        b = day_cache[s]
                        if len(b["idx"]) == 0:
                            m_eval_cache[s] = torch.zeros(d_m, device=dev)
                            continue
                        sl = active_model.g2(b["x_g2"], b["v_g2"], sw_id=b["sw_id"])
                        mt, _ = active_model.compress_day(sl, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
                        m_eval_cache[s] = mt.detach().float()
                active_model.train()
                for st_i in range(hp.finetune_steps):
                    ti = int(ft_days[int(rng.integers(0, len(ft_days)))])
                    b = day_cache[ti]
                    m_past = _get_m_past(m_eval_cache, ti, d_m, dev, window=59)
                    ft_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                        out = active_model.forward_day(
                            b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
                            b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"],
                            m_past, mode="full",
                        )
                        l_rank = listnet_loss(out["mu"].float(), b["y"], b["loss_mask"])
                        loss = l_rank + cfg.slot_div_weight * out["slot_div"].float()
                    loss.backward()
                    nn.utils.clip_grad_norm_(active_model.parameters(), hp.grad_clip)
                    ft_opt.step()
                # Refresh causal m_cache up to t_blk - 1 after fine-tune
                active_model.eval()
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    for s in range(max(0, t_blk - 60), t_blk):
                        b = day_cache[s]
                        if len(b["idx"]) == 0:
                            m_eval_cache[s] = torch.zeros(d_m, device=dev)
                            continue
                        sl = active_model.g2(b["x_g2"], b["v_g2"], sw_id=b["sw_id"])
                        mt, _ = active_model.compress_day(sl, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
                        m_eval_cache[s] = mt.detach().float()

        # Causal day-by-day inference on [t_blk..t_blk_end)
        active_model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            for t in range(t_blk, t_blk_end):
                b = day_cache[t]
                idx = b["idx"]
                if len(idx) == 0:
                    m_eval_cache[t] = torch.zeros(d_m, device=dev)
                    continue
                m_past = _get_m_past(m_eval_cache, t, d_m, dev, window=59)
                out = active_model.forward_day(
                    b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], b["sw_id"],
                    b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"],
                    m_past, mode="full",
                )
                preds[t, idx] = out["mu"].float().detach().cpu().numpy()
                m_eval_cache[t] = out["m_t"].detach().float()
                m_test_list.append(out["m_t"].detach().float().cpu())

                if return_diagnostics:
                    preds_g2[t, idx] = active_model.g2.aux_head(out["s_long"]).squeeze(-1).float().cpu().numpy()
                    preds_g3[t, idx] = active_model.g3.aux_head(out["s_short"]).squeeze(-1).float().cpu().numpy()
                    out_nog3 = active_model.g4(out["s_long"], out["s_short"], out["c_t"], force_mask_g3=True)
                    preds_no_g3[t, idx] = out_nog3["mu"].float().detach().cpu().numpy()

    eff_rank = compute_effective_rank(torch.stack(m_test_list, dim=0)) if m_test_list else 0.0
    res: dict[str, Any] = {
        "preds": preds,
        "m_effective_rank": round(eff_rank, 3),
    }
    if return_diagnostics:
        res["preds_g2_only"] = preds_g2
        res["preds_g3_only"] = preds_g3
        res["preds_no_g3"] = preds_no_g3
    return res
