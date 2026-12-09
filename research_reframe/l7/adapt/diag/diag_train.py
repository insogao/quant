"""Diagnostic-only fit engine for the L7 ADAPT v0.2 architecture (Stage 0 diagnostic round, D1-D4).

Re-implements `train.fit_and_predict_adapt_synthetic` with the SAME model, losses, staged pretrain, fusion
loop, EMA and purged fine-tune logic, plus diagnostic switches. `train.py` (the frozen v0.2 gate engine)
is not modified. Differences, all diagnostic:

- m-bank refreshes are batched across days (numerically equivalent up to float reordering; eval mode).
- `schedule`:
    "monthly"   : v0.2 default (cold fit at t_split + purged fine-tune every `monthly_step_days`).
    "off"       : single cold fit at t_split, no updates (pure in-context adaptation).
    "quarterly" : cold refit from scratch every `quarter_days` on the expanding purged window, no fine-tune.
    "custom"    : purged fine-tune every `monthly_step_days` on `finetune_window_days` (e.g. daily / 10d).
- `g1_only`     : G4 sees only a learned industry embedding (no G2/G3 stock state) + c_t -> tests whether the
                  compressor/memory path alone can carry cross-sectional (lead-lag) information.
- `capture`     : returns c_t and m_t for every day in [warmup, T) (train days: causal pass with the final
                  cold model; test days: from the live inference model).
- `grad_probe`  : after training, measures gradient flow into the compressor through day-t m_t and verifies
                  that cached past m's carry no gradient.
- always returns G2 aux-head predictions on test days (encoder-only quality).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from research_reframe.l7.adapt.model import (
    AdaptModel,
    compute_effective_rank,
    decoupled_variance_nll,
    listnet_loss,
    make_adapt_config,
)
from research_reframe.l7.adapt.train import TrainHyperParams, _build_day_tensors, _get_m_past, _set_seed, _update_ema


@dataclasses.dataclass(frozen=True)
class DiagOptions:
    schedule: str = "monthly"          # monthly | off | quarterly | custom
    quarter_days: int = 60
    g1_only: bool = False
    capture: bool = False
    grad_probe: bool = False
    attn_stats: bool = False


def _g1_dir(b: dict) -> torch.Tensor:
    e = b["g1_etf"]
    em = b["g1_etf_mask"]
    etf0 = e[0] if (e.shape[0] > 0 and bool(em[0])) else torch.zeros(3, device=e.device)
    return torch.cat([b["g1_macro"], etf0], dim=-1)


class G1OnlyHead(nn.Module):
    def __init__(self, n_vocab: int, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_vocab + 1, d_model)
        nn.init.normal_(self.emb.weight, std=0.5)

    def forward(self, sw_id: torch.Tensor) -> torch.Tensor:
        return self.emb((sw_id.long() + 1).clamp(min=0, max=self.emb.num_embeddings - 1))


def _forward(model: AdaptModel, head: G1OnlyHead | None, b: dict, m_past: torch.Tensor, *, keep_m_grad: bool = False) -> dict:
    """Equivalent of AdaptModel.forward_day(mode='full'); optional G1-only stock path."""
    s_long, s_short = model.encode_stocks(b["x_g2"], b["v_g2"], b["x_g3"], b["v_g3"], sw_id=b["sw_id"])
    m_today, slot_div = model.compress_day(s_long, b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
    if keep_m_grad and m_today.requires_grad:
        m_today.retain_grad()
    c_t = model.g1_mem(m_past, m_today, g1_direct_t=_g1_dir(b))
    if head is not None:
        n = s_long.shape[0]
        out = model.g4(head(b["sw_id"]), model.g4.g3_mask_tok.expand(n, -1), c_t)
    else:
        out = model.g4(s_long, s_short, c_t)
    out.update({"m_t": m_today, "c_t": c_t, "slot_div": slot_div, "s_long": s_long, "s_short": s_short})
    return out


@torch.no_grad()
def _refresh_m(model: AdaptModel, day_cache: dict, days: list[int], dev: torch.device, d_m: int,
               use_amp: bool, amp_dtype, chunk_days: int = 24) -> dict[int, torch.Tensor]:
    """Batched stop-grad m_t bank for `days` (eval mode)."""
    was = model.training
    model.eval()
    out: dict[int, torch.Tensor] = {}
    days = [d for d in days if d in day_cache]
    for i0 in range(0, len(days), chunk_days):
        ch = days[i0 : i0 + chunk_days]
        live = [d for d in ch if len(day_cache[d]["idx"]) > 0]
        for d in ch:
            if len(day_cache[d]["idx"]) == 0:
                out[d] = torch.zeros(d_m, device=dev)
        if not live:
            continue
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            xs = torch.cat([day_cache[d]["x_g2"] for d in live], 0)
            vs = torch.cat([day_cache[d]["v_g2"] for d in live], 0)
            ss = torch.cat([day_cache[d]["sw_id"] for d in live], 0)
            sl_all = model.g2(xs, vs, sw_id=ss)
            pos = 0
            for d in live:
                n = day_cache[d]["x_g2"].shape[0]
                b = day_cache[d]
                mt, _ = model.compress_day(sl_all[pos : pos + n], b["g1_macro"], b["g1_ind"], b["g1_ind_mask"], b["g1_etf"], b["g1_etf_mask"])
                out[d] = mt.detach().float()
                pos += n
    if was:
        model.train()
    return out


def _train_cold(panel: dict, day_cache: dict, tr_days: list[int], m_bank_days: list[int], *, rung: str, seed: int,
                hp: TrainHyperParams, dev: torch.device, opts: DiagOptions, use_amp: bool, amp_dtype) -> tuple[AdaptModel, G1OnlyHead | None, Any]:
    _set_seed(seed)
    over = {"max_sw_vocab": max(64, int(panel["V_sw"]) + 2), "max_etf_vocab": max(64, int(panel["E"]) + 2)}
    if opts.g1_only:
        over["group_mask_p"] = 0.0
    cfg = make_adapt_config(rung, **over)
    model = AdaptModel(cfg).to(dev)
    head = G1OnlyHead(cfg.max_sw_vocab, cfg.d_model).to(dev) if opts.g1_only else None
    d_m = cfg.k_slots * cfg.d_slot
    rng = np.random.default_rng(seed + 999)
    bd = max(1, hp.pretrain_batch_days)

    def _pretrain(enc, key_x, key_v, use_sw: bool, n_ep: int) -> None:
        opt_p = torch.optim.AdamW(enc.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
        for _ep in range(n_ep):
            order = rng.permutation(tr_days)
            for i0 in range(0, len(order), bd):
                chunk = [int(x) for x in order[i0 : i0 + bd]]
                opt_p.zero_grad(set_to_none=True)
                xs = torch.cat([day_cache[t][key_x] for t in chunk], 0)
                vs = torch.cat([day_cache[t][key_v] for t in chunk], 0)
                sizes = [day_cache[t][key_x].shape[0] for t in chunk]
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    if use_sw:
                        sws = torch.cat([day_cache[t]["sw_id"] for t in chunk], 0)
                        h_all = enc(xs, vs, sw_id=sws)
                    else:
                        h_all = enc(xs, vs)
                    mu_all = enc.aux_head(h_all).squeeze(-1).float()
                    loss_sum = torch.tensor(0.0, device=dev)
                    pos = 0
                    for t, sz in zip(chunk, sizes):
                        loss_sum = loss_sum + listnet_loss(mu_all[pos : pos + sz], day_cache[t]["y"], day_cache[t]["loss_mask"])
                        pos += sz
                    loss = loss_sum / len(chunk)
                loss.backward()
                nn.utils.clip_grad_norm_(enc.parameters(), hp.grad_clip)
                opt_p.step()

    model.train()
    _pretrain(model.g2, "x_g2", "v_g2", True, hp.epochs_g2_pre)
    if cfg.enable_g3 and not opts.g1_only:
        _pretrain(model.g3, "x_g3", "v_g3", False, hp.epochs_g3_pre)

    enc_params = list(model.g2.parameters()) + list(model.g3.parameters())
    g1_params = list(model.g1_comp.parameters()) + list(model.g1_mem.parameters()) + list(model.g4.parameters())
    if head is not None:
        g1_params += list(head.parameters())
    opt = torch.optim.AdamW([{"params": enc_params, "lr": hp.lr * hp.fusion_encoder_lr_mult},
                             {"params": g1_params, "lr": hp.lr * 1.5}], weight_decay=hp.weight_decay)
    acc_k = max(1, hp.accum_days)
    steps_per_ep = max(1, math.ceil(len(tr_days) / acc_k))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, hp.epochs_fusion * steps_per_ep), eta_min=hp.lr * 0.1)
    ema_model = copy.deepcopy(model)
    ema_model.eval()
    ema_head = copy.deepcopy(head) if head is not None else None
    m_cache: dict[int, torch.Tensor] = {}
    for _ep in range(hp.epochs_fusion):
        m_cache = _refresh_m(model, day_cache, m_bank_days, dev, d_m, use_amp, amp_dtype)
        model.train()
        order = rng.permutation(tr_days)
        opt.zero_grad(set_to_none=True)
        n_acc = 0
        for idx_i, t in enumerate(order):
            b = day_cache[int(t)]
            m_past = _get_m_past(m_cache, int(t), d_m, dev, window=59)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = _forward(model, head, b, m_past)
                l_rank = listnet_loss(out["mu"].float(), b["y"], b["loss_mask"])
                l_var = decoupled_variance_nll(out["mu"].float(), out["log_var"].float(), b["y"], b["loss_mask"], model.g4.cal_a, model.g4.cal_b)
                loss = (l_rank + cfg.slot_div_weight * out["slot_div"].float() + 0.1 * l_var) / acc_k
            loss.backward()
            n_acc += 1
            if n_acc == acc_k or idx_i == len(order) - 1:
                nn.utils.clip_grad_norm_(list(model.parameters()) + (list(head.parameters()) if head is not None else []), hp.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                _update_ema(ema_model, model, hp.ema_decay)
                if head is not None:
                    _update_ema(ema_head, head, hp.ema_decay)
                n_acc = 0

    probe = None
    if opts.grad_probe:
        probe = _grad_probe(model, head, day_cache, tr_days, m_cache, d_m, dev, rng)
    return ema_model, ema_head, probe


def _grad_probe(model, head, day_cache, tr_days, m_cache, d_m, dev, rng, n_days: int = 40) -> dict:
    """Gradient flow into the compressor via day-t m_t (fp32, train mode, c_t-dropout disabled for the probe)."""
    model.train()
    c_drop = model.g1_mem.c_dropout
    model.g1_mem.c_dropout = 0.0
    comp_params = [p for p in model.g1_comp.parameters() if p.requires_grad]
    rows = []
    days = [int(x) for x in rng.choice(tr_days, size=min(n_days, len(tr_days)), replace=False)]
    for t in days:
        b = day_cache[t]
        m_past = _get_m_past(m_cache, t, d_m, dev, window=59)
        out = _forward(model, head, b, m_past, keep_m_grad=True)
        loss = listnet_loss(out["mu"].float(), b["y"], b["loss_mask"])  # rank loss only (no slot_div term)
        grads = torch.autograd.grad(loss, [out["m_t"], *comp_params], allow_unused=True, retain_graph=False)
        g_m = grads[0]
        g_comp = [g for g in grads[1:] if g is not None]
        comp_norm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in g_comp))) if g_comp else 0.0
        rows.append({
            "m_past_requires_grad": bool(m_past.requires_grad),
            "m_today_grad_norm": float(g_m.norm()) if g_m is not None else 0.0,
            "comp_param_grad_norm": comp_norm,
            "comp_n_params_with_grad": len(g_comp),
            "comp_n_params": len(comp_params),
        })
    model.g1_mem.c_dropout = c_drop
    model.zero_grad(set_to_none=True)
    a = lambda k: [r[k] for r in rows]
    return {
        "n_days": len(rows),
        "any_m_past_requires_grad": any(a("m_past_requires_grad")),
        "median_m_today_grad_norm": float(np.median(a("m_today_grad_norm"))),
        "frac_days_zero_m_today_grad": float(np.mean([x == 0.0 for x in a("m_today_grad_norm")])),
        "median_comp_param_grad_norm": float(np.median(a("comp_param_grad_norm"))),
        "frac_days_zero_comp_grad": float(np.mean([x == 0.0 for x in a("comp_param_grad_norm")])),
        "comp_params_reached": int(np.median(a("comp_n_params_with_grad"))),
        "comp_params_total": int(rows[0]["comp_n_params"]) if rows else 0,
    }


@torch.no_grad()
def _attn_stats(model: AdaptModel, b: dict, s_long: torch.Tensor) -> tuple[float, float]:
    """Normalised entropy (0..1) of compressor slot attention over stocks and over G1 tokens."""
    comp = model.g1_comp
    K_s = comp.stock_k(s_long.float())
    raw = torch.matmul(comp.slot_queries.float(), K_s.T) / math.sqrt(comp.d_slot)
    w = torch.exp(comp.logit_scale * torch.tanh(raw))
    w = w / w.sum(-1, keepdim=True)
    h_s = float((-(w * torch.log(w.clamp_min(1e-12))).sum(-1) / math.log(max(w.shape[1], 2))).mean())
    toks = [comp.macro_proj(b["g1_macro"].float()).unsqueeze(0)]
    if b["g1_ind_mask"].any():
        ai = torch.nonzero(b["g1_ind_mask"], as_tuple=False).squeeze(-1)
        toks.append(comp.ind_proj(b["g1_ind"][ai].float()) + comp.ind_id_emb((ai + 1).clamp(max=comp.ind_id_emb.num_embeddings - 1)))
    if b["g1_etf_mask"].any():
        ae = torch.nonzero(b["g1_etf_mask"], as_tuple=False).squeeze(-1)
        toks.append(comp.etf_proj(b["g1_etf"][ae].float()) + comp.etf_id_emb((ae + 1).clamp(max=comp.etf_id_emb.num_embeddings - 1)))
    bank = torch.cat(toks, 0)
    att = torch.softmax(torch.matmul(comp.slot_queries.float(), comp.tok_k(bank).T) / math.sqrt(comp.d_slot), -1)
    h_b = float((-(att * torch.log(att.clamp_min(1e-12))).sum(-1) / math.log(max(att.shape[1], 2))).mean())
    return h_s, h_b


def fit_diag(panel: dict, *, rung: str = "S", seed: int = 101, hp: TrainHyperParams = TrainHyperParams(),
             opts: DiagOptions = DiagOptions(), device: torch.device | None = None) -> dict[str, Any]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    T, N = panel["T"], panel["N"]
    w_start, t_split = panel["warmup_days"], panel["t_split"]
    day_cache = {t: _build_day_tensors(panel, t, dev) for t in range(max(0, w_start - 60), T)}

    def tr_days_upto(t_end: int) -> list[int]:
        return [t for t in range(w_start, t_end - hp.purge_days) if panel["loss_mask"][t].sum() >= 10]

    preds = np.full((T, N), np.nan, dtype=np.float32)
    preds_g2 = np.full((T, N), np.nan, dtype=np.float32)
    c_all = None
    m_all = None
    m_test: list[torch.Tensor] = []
    h_stock: list[float] = []
    h_bank: list[float] = []

    if opts.schedule == "quarterly":
        blocks = list(range(t_split, T, opts.quarter_days))
        refit_at = set(blocks)
        step = opts.quarter_days
    elif opts.schedule == "off":
        blocks, refit_at, step = [t_split], {t_split}, T - t_split
    elif opts.schedule in ("monthly", "custom"):
        step = hp.monthly_step_days
        blocks, refit_at = list(range(t_split, T, step)), {t_split}
    else:
        raise ValueError(opts.schedule)

    model = head = None
    probe = None
    m_eval: dict[int, torch.Tensor] = {}
    rng = np.random.default_rng(seed + 4242)
    d_m = None
    for bi, t_blk in enumerate(blocks):
        t_blk_end = min(T, t_blk + step)
        if t_blk in refit_at:
            model, head, pr = _train_cold(
                panel, day_cache, tr_days_upto(t_blk), list(range(max(0, w_start - 60), t_blk)),
                rung=rung, seed=seed + 7919 * bi, hp=hp, dev=dev, opts=opts if bi == 0 else dataclasses.replace(opts, grad_probe=False),
                use_amp=use_amp, amp_dtype=amp_dtype,
            )
            probe = probe or pr
            d_m = model.cfg.k_slots * model.cfg.d_slot
            if c_all is None:
                c_all = np.full((T, model.cfg.d_c), np.nan, dtype=np.float32)
                m_all = np.full((T, d_m), np.nan, dtype=np.float32)
            m_eval = _refresh_m(model, day_cache, list(range(max(0, w_start - 60), t_blk)), dev, d_m, use_amp, amp_dtype)
            if bi == 0 and opts.capture:
                model.eval()
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    for t in range(w_start, t_split):
                        b = day_cache[t]
                        if len(b["idx"]) == 0:
                            continue
                        c = model.g1_mem(_get_m_past(m_eval, t, d_m, dev, 59), m_eval[t], g1_direct_t=_g1_dir(b))
                        c_all[t] = c.float().cpu().numpy()
                        m_all[t] = m_eval[t].cpu().numpy()
        elif opts.schedule in ("monthly", "custom"):
            ft_end = t_blk - hp.purge_days
            ft_start = max(w_start, ft_end - hp.finetune_window_days)
            ft_days = [s for s in range(ft_start, ft_end) if panel["loss_mask"][s].sum() >= 10]
            if len(ft_days) >= 5:
                params = list(model.parameters()) + (list(head.parameters()) if head is not None else [])
                ft_opt = torch.optim.AdamW(params, lr=hp.finetune_lr, weight_decay=hp.weight_decay)
                m_eval.update(_refresh_m(model, day_cache, list(range(max(0, ft_start - 60), ft_end)), dev, d_m, use_amp, amp_dtype))
                model.train()
                for _ in range(hp.finetune_steps):
                    ti = int(ft_days[int(rng.integers(0, len(ft_days)))])
                    b = day_cache[ti]
                    ft_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                        out = _forward(model, head, b, _get_m_past(m_eval, ti, d_m, dev, 59))
                        loss = listnet_loss(out["mu"].float(), b["y"], b["loss_mask"]) + model.cfg.slot_div_weight * out["slot_div"].float()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, hp.grad_clip)
                    ft_opt.step()
                m_eval.update(_refresh_m(model, day_cache, list(range(max(0, t_blk - 60), t_blk)), dev, d_m, use_amp, amp_dtype))

        model.eval()
        if head is not None:
            head.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            for t in range(t_blk, t_blk_end):
                b = day_cache[t]
                idx = b["idx"]
                if len(idx) == 0:
                    m_eval[t] = torch.zeros(d_m, device=dev)
                    continue
                out = _forward(model, head, b, _get_m_past(m_eval, t, d_m, dev, 59))
                preds[t, idx] = out["mu"].float().cpu().numpy()
                preds_g2[t, idx] = model.g2.aux_head(out["s_long"]).squeeze(-1).float().cpu().numpy()
                m_eval[t] = out["m_t"].detach().float()
                m_test.append(m_eval[t].cpu())
                c_all[t] = out["c_t"].float().cpu().numpy()
                m_all[t] = m_eval[t].cpu().numpy()
                if opts.attn_stats:
                    hs, hb = _attn_stats(model, b, out["s_long"])
                    h_stock.append(hs)
                    h_bank.append(hb)

    res: dict[str, Any] = {
        "preds": preds,
        "preds_g2": preds_g2,
        "m_effective_rank": round(compute_effective_rank(torch.stack(m_test, 0)), 3) if m_test else 0.0,
    }
    if opts.capture:
        res["c_all"] = c_all
        res["m_all"] = m_all.astype(np.float16)
    if probe is not None:
        res["grad_probe"] = probe
    if opts.attn_stats:
        res["slot_entropy_stock"] = float(np.mean(h_stock))
        res["slot_entropy_g1bank"] = float(np.mean(h_bank))
    return res
