"""L7 ADAPT v0.3 fit engine (E063), started from diag/diag_train.py.

Schedules: off (single cold fit at t_split), quarterly (cold refit every `quarter_days`, refits capped at T - purge_days),
monthly_ft (head-only purged fine-tune every `monthly_step_days` with 50% replay of earlier train days), daily10 (full-model
purged fine-tune every day on a 10-day window; descriptive arm, as D1b).

Every multi-day encoder call passes explicit `day_sizes`, so the filter-bank normalisation never mixes dates.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from research_reframe.l7.adapt.model import decoupled_variance_nll, listnet_loss


def daily_mse_loss(mu: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """E064 / v0.3.1 primary loss: per-day MSE of the score against the cross-sectionally z-scored label (loss_mask only)."""
    if mask.sum() < 5:
        return mu.sum() * 0.0
    yv = y[mask]
    z = (yv - yv.mean()) / yv.std().clamp_min(1e-6)
    return ((mu[mask] - z) ** 2).mean()


def rank_loss(kind: str, mu: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if kind == "mse":
        return daily_mse_loss(mu, y, mask)
    if kind == "listnet":
        return listnet_loss(mu, y, mask)
    raise ValueError(kind)
from research_reframe.l7.adapt.train import TrainHyperParams, _build_day_tensors, _get_m_past, _set_seed, _update_ema
from research_reframe.l7.adapt.v03.model_v03 import CH_SIZE_RANK, GATHER_DAYS, SKIP_DAYS, AdaptV03, V03Config
from research_reframe.l7.adapt.v03.timing import TimingSpec, assert_skip_before_entry

HP_V03 = TrainHyperParams(epochs_g2_pre=3, epochs_g3_pre=3, epochs_fusion=6, lr=1.0e-3, fusion_encoder_lr_mult=0.25,
                          weight_decay=1e-4, ema_decay=0.90, accum_days=4, pretrain_batch_days=8)


@dataclasses.dataclass(frozen=True)
class EngineOptions:
    schedule: str = "off"            # off | quarterly | monthly_ft | daily10
    quarter_days: int = 60
    capture: bool = True
    capture_fb: bool = False         # filter-bank features (T, N, F) for the ridge (ROCKET-style) reference
    mask_extra_g1_slot0: bool = False


# --------------------------------------------------------------------------------------------- causal panel features
def group_returns(panel: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EW day-t log_ret_cc per PIT industry and per board, over the t-known context set ONLY (never loss_mask)."""
    T = panel["T"]
    ctx = panel["g2_context_mask"]
    r = np.asarray(panel["g2_daily"][:, :, 0], dtype=np.float64)
    sw = np.asarray(panel["g2_sw_id"], dtype=np.int64)
    board = np.asarray(panel["g2_is_bse"], dtype=np.int64)
    V = int(panel["V_sw"])
    ind = np.zeros((T, V))
    brd = np.zeros((T, 2))
    for t in range(T):
        m = ctx[t]
        for k in range(V):
            mk = m & (sw[t] == k)
            if mk.any():
                ind[t, k] = r[t, mk].mean()
        for k in range(2):
            mk = m & (board == k)
            if mk.any():
                brd[t, k] = r[t, mk].mean()
    return ind, brd, board


def gather_feats_for_day(t: int, idx: np.ndarray, panel: dict, ind: np.ndarray, brd: np.ndarray, board: np.ndarray) -> np.ndarray:
    sw_t = np.asarray(panel["g2_sw_id"][t, idx], dtype=np.int64)
    out = np.zeros((len(idx), 2 * GATHER_DAYS), dtype=np.float32)
    for j, d in enumerate(range(t - GATHER_DAYS + 1, t + 1)):
        if d < 0:
            continue
        out[:, j] = ind[d, np.clip(sw_t, 0, ind.shape[1] - 1)]
        out[:, GATHER_DAYS + j] = brd[d, board[idx]]
    return out


def skip_tokens_for_day(t: int, panel: dict, mask_slot0: bool) -> dict[str, np.ndarray]:
    E = panel["g1_etf"].shape[1]
    V = panel["g1_ind"].shape[1]
    D = SKIP_DAYS
    mac = np.zeros((D, panel["g1_macro"].shape[1]), np.float32)
    ind = np.zeros((D, V, 2), np.float32)
    indm = np.zeros((D, V), bool)
    etf = np.zeros((D, E, 3), np.float32)
    etfm = np.zeros((D, E), bool)
    for j, d in enumerate(range(t - D + 1, t + 1)):
        if d < 0:
            continue
        mac[j] = panel["g1_macro"][d]
        ind[j] = panel["g1_ind"][d]
        indm[j] = panel["g1_ind_mask"][d]
        etf[j] = panel["g1_etf"][d]
        etfm[j] = panel["g1_etf_mask"][d]
        if mask_slot0 and E > 0:
            etf[j, 0] = 0.0
            etfm[j, 0] = False
    return {"skip_macro": mac, "skip_ind": ind, "skip_ind_mask": indm, "skip_etf": etf, "skip_etf_mask": etfm}


def build_day_cache(panel: dict, dev: torch.device, t_lo: int, t_hi: int, *, mask_slot0: bool = False) -> dict[int, dict]:
    ind, brd, board = group_returns(panel)
    cache = {}
    for t in range(t_lo, t_hi):
        b = _build_day_tensors(panel, t, dev, mask_extra_g1_slot0=mask_slot0)
        idx = b["idx"]
        b["board"] = torch.from_numpy(board[idx].astype(np.int64)).to(dev)
        b["gather"] = torch.from_numpy(gather_feats_for_day(t, idx, panel, ind, brd, board)).to(dev)
        for k, v in skip_tokens_for_day(t, panel, mask_slot0).items():
            b[k] = torch.from_numpy(v).to(dev)
        cache[t] = b
    return cache


# --------------------------------------------------------------------------------------------- training
@torch.no_grad()
def refresh_m(model: AdaptV03, cache: dict, days: list[int], dev, use_amp, amp_dtype, chunk_days: int = 24) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    if not model.use_mem:
        return out
    was = model.training
    model.eval()
    days = [d for d in days if d in cache]
    for i0 in range(0, len(days), chunk_days):
        ch = days[i0 : i0 + chunk_days]
        live = [d for d in ch if len(cache[d]["idx"]) > 0]
        for d in ch:
            if len(cache[d]["idx"]) == 0:
                out[d] = torch.zeros(model.d_m, device=dev)
        if not live:
            continue
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            sizes = [cache[d]["x_g2"].shape[0] for d in live]
            xs = torch.cat([cache[d]["x_g2"] for d in live], 0)
            vs = torch.cat([cache[d]["v_g2"] for d in live], 0)
            ss = torch.cat([cache[d]["sw_id"] for d in live], 0)
            sl_all = model.g2(xs, vs, sw_id=ss, day_sizes=sizes)
            pos = 0
            for d, n in zip(live, sizes):
                m, _, _ = model.compress(sl_all[pos : pos + n], cache[d])
                out[d] = m.detach().float()
                pos += n
    if was:
        model.train()
    return out


def _pretrain(model: AdaptV03, enc_name: str, cache, tr_days, hp, rng, dev, use_amp, amp_dtype) -> None:
    enc = getattr(model, enc_name)
    opt = torch.optim.AdamW(enc.parameters(), lr=hp.lr, weight_decay=hp.weight_decay)
    bd = max(1, hp.pretrain_batch_days)
    n_ep = hp.epochs_g2_pre if enc_name == "g2" else hp.epochs_g3_pre
    for _ in range(n_ep):
        order = rng.permutation(tr_days)
        for i0 in range(0, len(order), bd):
            chunk = [int(x) for x in order[i0 : i0 + bd]]
            opt.zero_grad(set_to_none=True)
            sizes = [cache[t]["x_g2"].shape[0] for t in chunk]
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                if enc_name == "g2":
                    h = enc(torch.cat([cache[t]["x_g2"] for t in chunk]), torch.cat([cache[t]["v_g2"] for t in chunk]),
                            sw_id=torch.cat([cache[t]["sw_id"] for t in chunk]), day_sizes=sizes)
                    mu = enc.aux_head(h).squeeze(-1).float() if enc.fb is not None else enc.enc.aux_head(h).squeeze(-1).float()
                else:
                    h = enc(torch.cat([cache[t]["x_g3"] for t in chunk]), torch.cat([cache[t]["v_g3"] for t in chunk]))
                    mu = enc.aux_head(h).squeeze(-1).float()
                loss = torch.tensor(0.0, device=dev)
                pos = 0
                for t, n in zip(chunk, sizes):
                    loss = loss + rank_loss(model.cfg.loss, mu[pos : pos + n], cache[t]["y"], cache[t]["loss_mask"])
                    pos += n
                loss = loss / len(chunk)
            loss.backward()
            nn.utils.clip_grad_norm_(enc.parameters(), hp.grad_clip)
            opt.step()


def _ctx_over(ctx_override: np.ndarray | None, t: int, dev) -> torch.Tensor | None:
    if ctx_override is None:
        return None
    return torch.from_numpy(np.asarray(ctx_override[t], dtype=np.float32).reshape(-1)).to(dev)


def train_cold(panel, cache, tr_days, m_bank_days, *, cfg: V03Config, seed: int, hp: TrainHyperParams, dev, use_amp, amp_dtype,
               ctx_override=None) -> AdaptV03:
    _set_seed(seed)
    model = AdaptV03(cfg, max_sw_vocab=max(64, int(panel["V_sw"]) + 2), max_etf_vocab=max(64, int(panel["E"]) + 2), seed=seed).to(dev)
    rng = np.random.default_rng(seed + 999)
    model.train()
    _pretrain(model, "g2", cache, tr_days, hp, rng, dev, use_amp, amp_dtype)
    if cfg.use_g3:
        _pretrain(model, "g3", cache, tr_days, hp, rng, dev, use_amp, amp_dtype)
    enc_p = list(model.g2.parameters()) + list(model.g3.parameters())
    enc_ids = {id(p) for p in enc_p}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": hp.lr * hp.fusion_encoder_lr_mult}, {"params": rest, "lr": hp.lr * 1.5}],
                            weight_decay=hp.weight_decay)
    acc_k = max(1, hp.accum_days)
    steps = max(1, math.ceil(len(tr_days) / acc_k)) * hp.epochs_fusion
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=hp.lr * 0.1)
    model.g2.last_fbz = None  # transient per-call cache (non-leaf tensor) must not be deep-copied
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
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_day(b, m_past, _ctx_over(ctx_override, t, dev))
                l_rank = rank_loss(cfg.loss, out["mu"].float(), b["y"], b["loss_mask"])
                l_var = decoupled_variance_nll(out["mu"].float(), out["log_var"].float(), b["y"], b["loss_mask"], model.head.cal_a, model.head.cal_b)
                loss = (l_rank + model.slot_div_weight * out["slot_div"].float() + 0.1 * l_var) / acc_k
            loss.backward()
            n_acc += 1
            if n_acc == acc_k or i == len(order) - 1:
                nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                _update_ema(ema, model, hp.ema_decay)
                n_acc = 0
    return ema


# --------------------------------------------------------------------------------------------- slot diagnostics
def slot_diagnostics(A_list: list[tuple[int, np.ndarray, np.ndarray]], panel: dict) -> dict[str, float]:
    """A_list: (t, idx, A (K, n)). Static-partition R^2 on (industry, size decile) fixed effects, day-to-day assignment
    turnover, active-slot perplexity, mean normalised slot entropy over stocks."""
    if not A_list:
        return {}
    K = A_list[0][2].shape[0]
    rows_A, rows_ind, rows_sz = [], [], []
    turn = []
    prev: dict[int, np.ndarray] = {}
    ent = []
    for t, idx, A in A_list:
        sw = np.asarray(panel["g2_sw_id"][t, idx], dtype=np.int64)
        sz = np.asarray(panel["g2_daily"][t, idx, CH_SIZE_RANK], dtype=np.float64)
        rows_A.append(A.T)
        rows_ind.append(sw)
        rows_sz.append(np.minimum((sz * 10).astype(int), 9))
        cur = {int(i): A[:, j] for j, i in enumerate(idx)}
        common = [i for i in cur if i in prev]
        if common:
            turn.append(float(np.mean([np.abs(cur[i] - prev[i]).sum() for i in common])))
        prev = cur
        W = A / (A.sum(1, keepdims=True) + 1e-12)
        n = A.shape[1]
        ent.append(float(np.mean(-(W * np.log(W + 1e-12)).sum(1) / math.log(max(n, 2)))))
    Am = np.concatenate(rows_A)                          # (S, K)
    ind = np.concatenate(rows_ind)
    szd = np.concatenate(rows_sz)
    X = np.concatenate([np.eye(int(ind.max()) + 1)[ind], np.eye(10)[szd]], 1)
    coef, *_ = np.linalg.lstsq(X, Am, rcond=None)
    res = Am - X @ coef
    tot = ((Am - Am.mean(0)) ** 2).sum(0)
    r2 = 1.0 - (res ** 2).sum(0) / np.maximum(tot, 1e-12)
    w = tot / max(tot.sum(), 1e-12)
    p = Am.mean(0)
    p = p / p.sum()
    return {
        "static_partition_r2": float((r2 * w).sum()),
        "assignment_turnover_l1": float(np.mean(turn)) if turn else float("nan"),
        "active_slot_perplexity": float(np.exp(-(p * np.log(p + 1e-12)).sum())),
        "slot_entropy_stocks": float(np.mean(ent)),
        "K": K,
    }


# --------------------------------------------------------------------------------------------- fit
def fit_v03(panel: dict, *, cfg: V03Config, seed: int = 101, hp: TrainHyperParams = HP_V03, opts: EngineOptions = EngineOptions(),
            device: torch.device | None = None, ctx_override: np.ndarray | None = None) -> dict[str, Any]:
    assert_skip_before_entry(TimingSpec())  # §3.7 runtime guard (synthetic: close t < open t+1)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    T, N = panel["T"], panel["N"]
    w0, t_sp = panel["warmup_days"], panel["t_split"]
    t_last = T - hp.purge_days  # refits capped here (no refit on unlabelled tail days)
    cache = build_day_cache(panel, dev, max(0, w0 - 60), T, mask_slot0=opts.mask_extra_g1_slot0)

    def tr_upto(t_end: int) -> list[int]:
        return [t for t in range(w0, t_end - hp.purge_days) if panel["loss_mask"][t].sum() >= 10]

    if opts.schedule == "quarterly":
        blocks = [t for t in range(t_sp, T, opts.quarter_days) if t < t_last]
        refit_at, step = set(blocks), opts.quarter_days
    elif opts.schedule == "off":
        blocks, refit_at, step = [t_sp], {t_sp}, T - t_sp
    elif opts.schedule == "monthly_ft":
        step = hp.monthly_step_days
        blocks, refit_at = [t for t in range(t_sp, T, step) if t < t_last], {t_sp}
    elif opts.schedule == "daily10":
        step = 1
        blocks, refit_at = [t for t in range(t_sp, T) if t < t_last], {t_sp}
    else:
        raise ValueError(opts.schedule)

    preds = np.full((T, N), np.nan, np.float32)
    ctil, c_t_all, fb_feats = None, None, None
    A_list: list = []
    model = None
    m_eval: dict[int, torch.Tensor] = {}
    rng = np.random.default_rng(seed + 4242)
    for bi, t_blk in enumerate(blocks):
        t_end = T if bi == len(blocks) - 1 else min(T, blocks[bi + 1])
        if t_blk in refit_at:
            model = train_cold(panel, cache, tr_upto(t_blk), list(range(max(0, w0 - 60), t_blk)), cfg=cfg, seed=seed + 7919 * bi,
                               hp=hp, dev=dev, use_amp=use_amp, amp_dtype=amp_dtype, ctx_override=ctx_override)
            m_eval = refresh_m(model, cache, list(range(max(0, w0 - 60), t_blk)), dev, use_amp, amp_dtype)
            if ctil is None and model.d_ctx > 0:
                ctil = np.full((T, model.d_ctx), np.nan, np.float32)
                c_t_all = np.full((T, model.base.d_c), np.nan, np.float32) if model.use_mem else None
            if bi == 0 and opts.capture and model.d_ctx > 0:
                model.eval()
                with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    for t in range(w0, t_sp):
                        b = cache[t]
                        if len(b["idx"]) == 0:
                            continue
                        mp = _get_m_past(m_eval, t, model.d_m, dev, 59) if model.use_mem else None
                        out = model.forward_day(b, mp, _ctx_over(ctx_override, t, dev))
                        ctil[t] = out["c_tilde"].float().cpu().numpy()
                        if out["c_t"] is not None:
                            c_t_all[t] = out["c_t"].float().cpu().numpy()
            if bi == 0 and opts.capture_fb and model.g2.fb is not None:
                fb_feats = np.full((T, N, model.g2.fb.n_exp + model.g2.fb.n_short + 4), np.nan, np.float32)
                model.eval()
                with torch.no_grad():
                    for t in range(w0, T):
                        b = cache[t]
                        if len(b["idx"]) == 0:
                            continue
                        fb_feats[t, b["idx"]] = model.g2.fb.features(b["x_g2"], b["v_g2"], [len(b["idx"])]).float().cpu().numpy()
        elif opts.schedule in ("monthly_ft", "daily10"):
            head_only = opts.schedule == "monthly_ft"
            win = hp.finetune_window_days if head_only else 10
            ft_end = t_blk - hp.purge_days
            ft_start = max(w0, ft_end - win)
            ft_days = [s for s in range(ft_start, ft_end) if panel["loss_mask"][s].sum() >= 10]
            replay = tr_upto(ft_start) if head_only else []
            if len(ft_days) >= 5:
                params = list(model.head.parameters()) if head_only else list(model.parameters())
                ft_opt = torch.optim.AdamW(params, lr=hp.finetune_lr, weight_decay=hp.weight_decay)
                m_eval.update(refresh_m(model, cache, list(range(max(0, ft_start - 60), ft_end)), dev, use_amp, amp_dtype))
                model.train()
                for _ in range(hp.finetune_steps):
                    pool = replay if (replay and rng.random() < 0.5) else ft_days
                    ti = int(pool[int(rng.integers(0, len(pool)))])
                    b = cache[ti]
                    ft_opt.zero_grad(set_to_none=True)
                    mp = _get_m_past(m_eval, ti, model.d_m, dev, 59) if model.use_mem else None
                    with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                        out = model.forward_day(b, mp, _ctx_over(ctx_override, ti, dev))
                        loss = rank_loss(model.cfg.loss, out["mu"].float(), b["y"], b["loss_mask"]) + model.slot_div_weight * out["slot_div"].float()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, hp.grad_clip)
                    ft_opt.step()
                if not head_only:
                    m_eval.update(refresh_m(model, cache, list(range(max(0, t_blk - 60), t_blk)), dev, use_amp, amp_dtype))
        model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            for t in range(t_blk, t_end):
                b = cache[t]
                idx = b["idx"]
                if len(idx) == 0:
                    if model.use_mem:
                        m_eval[t] = torch.zeros(model.d_m, device=dev)
                    continue
                mp = _get_m_past(m_eval, t, model.d_m, dev, 59) if model.use_mem else None
                out = model.forward_day(b, mp, _ctx_over(ctx_override, t, dev))
                preds[t, idx] = out["mu"].float().cpu().numpy()
                if model.use_mem:
                    m_eval[t] = out["m_t"].detach().float()
                if ctil is not None and out["c_tilde"] is not None:
                    ctil[t] = out["c_tilde"].float().cpu().numpy()
                    if out["c_t"] is not None:
                        c_t_all[t] = out["c_t"].float().cpu().numpy()
                if out["A"] is not None:
                    A_list.append((t, idx.copy(), out["A"].float().cpu().numpy()))
    res: dict[str, Any] = {"preds": preds}
    if ctil is not None:
        res["c_tilde"] = ctil
    if c_t_all is not None:
        res["c_t"] = c_t_all
    if fb_feats is not None:
        res["fb_feats"] = fb_feats.astype(np.float16)
    if A_list:
        res["slot_diag"] = slot_diagnostics(A_list, panel)
        res["tau"] = float(model.comp.tau().item()) if hasattr(model.comp, "tau") else float("nan")
    return res
