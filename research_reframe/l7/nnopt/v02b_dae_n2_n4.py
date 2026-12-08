"""L7 NNOPT Amendment v0.2b Follow-Through (`E047`, `l7/nnopt/v02b_dae_n2_n4.py`):
Rerun affected `N2_dae_expanding_M` and `N4_pre_dae_expanding_M` with the frozen selection-span winner
`N1b_1_dae_sig01` (`sigma=0.1` Gaussian input noise on `rank-gauss` inputs, MSE decoder loss weight `0.5`,
multi-task heads `h1/h5/h10` with `label_end_h10` purge, `TabM K=8`, NO re-tuning on `2022–2024`).

Includes:
- Atomic per-refit checkpointing (`_ckpt_N2_dae_expanding_M.npz`, `_ckpt_N4_pre_dae_expanding_M.pt`).
- Strict VRAM cap (`0.78` = `6.24 GiB` on 8 GiB RTX 4060) + `batch_rows=8192` inference + per-seed `empty_cache()`.
- Full post-hoc / descriptive evaluation:
  - Daily RankIC across `All`, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`);
  - Paired `ΔIC` (`HAC6 t`, `p_two`, `TOST ±0.003 p`) vs `N2_expanding_M` and `N4_pre_expanding_M`;
  - Orthogonal IC vs `L3_warm_W` & `L4_pre_expanding_M` + `B1`-style 50/50 blends;
  - Parallel `POOL 8` Module B (`StdB` and `DR11-LiqBal (33/33/34)` on raw scores) three lenses + per year;
- Appends the post-hoc / descriptive section to `l7/nnopt/REPORT_v02b.md` and saves `results/v02b_dae_n2_n4_summary.json`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sp_stats

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
from research_reframe.common.data import is_bse_expr, load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.ledger import LoserExitPolicy, prepare_market
from research_reframe.common.logging import log_attempt
from research_reframe.common.report import format_three_lens_returns_table, summarize_three_lens_returns
from research_reframe.common.resources import enforce_tree_limit, tree_rss_gib
from research_reframe.common.stats import newey_west_mean, tost_conclusion, tost_stats
from research_reframe.common.tabular_nn import (
    GPUDayPackedDataset,
    TabularNNConfig,
    TabularResMLP,
    _gather_day_batch,
    compute_day_cross_sectional_loss,
    prepare_nn_inputs,
)
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    daily_signal_turnover,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map, run_tercile_constrained_b_ledger
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.nnopt.data_prep import (
    MKT_STATE_COLS,
    build_or_load_2011_2019_pretrain_cache,
    build_or_load_2020_2024_cache,
)
from research_reframe.l7.nnopt.l1_surface_and_report_w import (
    POOL_WORKERS_LEDGER,
    PREDS_DIR,
    TEST_END,
    TEST_START,
    TOST_BOUND_IC,
)
from research_reframe.l7.nnopt.n1_select import N1_SEL_JSON
from research_reframe.l7.nnopt.n_rungs import N2_SEEDS
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.l7.nnopt.track_u_neutralize import POLICY_B_PRIMARY, REPORT_V02B_MD
from research_reframe.ranking_v2 import SEED, daily_ic

DAE_SUMMARY_JSON = RESULTS_DIR / "v02b_dae_n2_n4_summary.json"
DAE_SIGMA: float = 0.1
DAE_LOSS_W: float = 0.5


class TabMDAENet(nn.Module):
    """TabM (`K` members) `TabularResMLP` with Supervised Denoising AE trunk (`sigma=0.1` in train,
    `0.0` in eval) + MSE decoder reconstructing clean `x_num` + multi-task heads (`h1, h5, h10`)."""

    def __init__(self, cfg: TabularNNConfig, dae_sigma: float = DAE_SIGMA) -> None:
        super().__init__()
        self.cfg = cfg
        self.dae_sigma = float(dae_sigma)
        self.trunk = TabularResMLP(cfg)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.width, cfg.width // 2),
            nn.SiLU(),
            nn.Linear(cfg.width // 2, cfg.n_num_features),
        )

    def forward(self, x_num: torch.Tensor, x_nan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = x_num
        if self.training and self.dae_sigma > 0.0:
            x_in = x_num + torch.randn_like(x_num) * self.dae_sigma
        h = self.trunk.forward_trunk(x_in, x_nan)   # (N, K, W)
        preds = self.trunk.head(h)                  # (N, K, 3)
        recon = self.decoder(h.mean(dim=1))         # (N, n_num_features)
        return preds, recon


def train_tabm_dae(
    ds_train: GPUDayPackedDataset,
    cfg: TabularNNConfig,
    *,
    dae_sigma: float = DAE_SIGMA,
    dae_loss_w: float = DAE_LOSS_W,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    pretrained_ref_state: dict[str, torch.Tensor] | None = None,
) -> tuple[TabMDAENet, dict[str, Any]]:
    """Train `TabMDAENet` with BF16 autocast, fused AdamW, cosine LR, SWA, and optional L2-SP."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = ds_train.device
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model = TabMDAENet(cfg, dae_sigma=dae_sigma).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=True)

    ref_params: list[tuple[nn.Parameter, torch.Tensor]] = []
    if pretrained_ref_state is not None and cfg.l2_sp_lambda > 0.0:
        for name, p in model.named_parameters():
            if name in pretrained_ref_state and p.requires_grad:
                ref_params.append((p, pretrained_ref_state[name].to(device=device, dtype=torch.float32).detach()))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
    b_days = max(1, min(cfg.days_per_batch, ds_train.n_days))
    total_steps = cfg.epochs * max(1, math.ceil(ds_train.n_days / b_days))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.05 * cfg.lr)

    rng = np.random.default_rng(cfg.seed)
    use_amp = device.type == "cuda"
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    t0 = time.perf_counter()

    model.train()
    for ep in range(cfg.epochs):
        perm = rng.permutation(ds_train.n_days)
        for s0 in range(0, ds_train.n_days, b_days):
            batch_d = perm[s0 : s0 + b_days]
            xn, xna, yb, yv, sl, dw = _gather_day_batch(ds_train, batch_d)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                preds, recon = model(xn, xna)
                loss_ic = compute_day_cross_sectional_loss(
                    preds, yb, yv, sl, dw, loss_type=cfg.loss_type, multi_task=True,
                )
                loss = loss_ic + float(dae_loss_w) * F.mse_loss(recon.float(), xn.float())
                if ref_params:
                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
                    for p, p_ref in ref_params:
                        l2sp = l2sp + (p.float() - p_ref).square().sum()
                    loss = loss + (0.5 * cfg.l2_sp_lambda) * l2sp
            loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()

        if ep >= int(math.floor((1.0 - cfg.swa_last_frac) * cfg.epochs)):
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    swa_count = 1
                else:
                    swa_count += 1
                    inv_c = 1.0 / float(swa_count)
                    for k, v in model.state_dict().items():
                        swa_state[k].mul_(1.0 - inv_c).add_(v.detach().float(), alpha=inv_c)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if swa_state is not None:
        model.load_state_dict(swa_state, strict=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - t0
    del opt, sched, swa_state, ref_params
    enforce_tree_limit()
    return model, {"elapsed_sec": round(elapsed, 2), "sec_per_epoch": round(elapsed / max(cfg.epochs, 1), 2)}


@torch.no_grad()
def predict_tabm_dae(
    model: TabMDAENet,
    x_num: np.ndarray,
    x_nan: np.ndarray,
    *,
    batch_rows: int = 8192,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Eval-mode (zero noise) prediction using ONLY `hold_resid5` head (index 1), averaged across K members."""
    model.eval()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    fd = np.float16 if use_amp else np.float32
    n = len(x_num)
    out = np.empty(n, dtype=np.float32)
    for st in range(0, n, batch_rows):
        en = min(n, st + batch_rows)
        xn = torch.from_numpy(np.ascontiguousarray(x_num[st:en], dtype=fd)).to(dev, non_blocking=True)
        xna = torch.from_numpy(np.ascontiguousarray(x_nan[st:en], dtype=fd)).to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            preds, _ = model(xn, xna)
            p = preds[:, :, 1].mean(dim=1)  # hold_resid5 head ONLY!
        out[st:en] = p.float().cpu().numpy()
    return out


def run_n2_dae_expanding(
    meta: pl.DataFrame,
    X_rg: np.ndarray,
    xmkt: np.ndarray,
    best_params: dict[str, Any],
    dpb_n2: int,
) -> dict[str, Any]:
    cell_name = "N2_dae_expanding_M"
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    if out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h10"].to_numpy().astype("datetime64[D]")  # longest horizon purge!
    elig = meta["eligible"].to_numpy().astype(bool)
    did = meta["day_id"].to_numpy().astype(np.int32)
    y_mat = np.column_stack([
        meta["y_rank1"].to_numpy().astype(np.float32),
        meta["y_rank5"].to_numpy().astype(np.float32),
        meta["y_rank10"].to_numpy().astype(np.float32),
    ])
    y_ok = np.isfinite(y_mat[:, 1])

    span_mask = (rd >= np.datetime64(TEST_START, "D")) & (rd <= np.datetime64(TEST_END, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    folds = build_refit_schedule(np.unique(rd), TEST_START, TEST_END, step="monthly")

    ckpt_p = PREDS_DIR / f"_ckpt_{cell_name}.npz"
    if ckpt_p.exists():
        with np.load(ckpt_p) as ck:
            preds_acc = ck["preds_acc"].astype(np.float64)
            start_fi = int(ck["next_fi"])
        print(f"  [Resume ckpt {cell_name}] from refit {start_fi}/{len(folds)}", flush=True)
    else:
        preds_acc = np.zeros(len(span_idx), dtype=np.float64)
        start_fi = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sec_per_ep: list[float] = []

    for fi in range(start_fi, len(folds)):
        f = folds[fi]
        tr_idx, tr_w = select_train_indices(rd, led, elig, y_ok, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd, elig, f.t_k, f.t_next)

        xn_tr, xna_tr, mu, sd = prepare_nn_inputs(np.asarray(X_rg[tr_idx], dtype=np.float32), xmkt[tr_idx], fit_stats=True, out_dtype=np.float16)
        gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, did[tr_idx], y_mat[tr_idx], row_weights=tr_w, device="cuda")
        del xn_tr, xna_tr
        gc.collect()
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X_rg[pr_idx], dtype=np.float32), xmkt[pr_idx], num_mean=mu, num_std=sd, out_dtype=np.float16)

        p_fold = np.zeros(len(pr_idx), dtype=np.float64)
        for sd_val in N2_SEEDS:
            cfg = TabularNNConfig(
                n_num_features=95, n_nan_features=89, plr_freq=4,
                depth=int(best_params["depth"]), width=int(best_params["width"]),
                dropout=float(best_params["dropout"]), n_members=8, multi_task=True,
                loss_type=str(best_params["loss_type"]), lr=float(best_params["lr"]),
                weight_decay=float(best_params["weight_decay"]), epochs=2,
                days_per_batch=int(dpb_n2), swa_last_frac=0.50, seed=int(sd_val) + fi * 17,
            )
            m, tr_i = train_tabm_dae(gpu_ds, cfg)
            sec_per_ep.append(float(tr_i["sec_per_epoch"]))
            p_fold += predict_tabm_dae(m, xn_pr, xna_pr, batch_rows=8192, device="cuda").astype(np.float64) / float(len(N2_SEEDS))
            del m
            torch.cuda.empty_cache()

        preds_acc[pos_map[pr_idx]] = p_fold
        del gpu_ds, xn_pr, xna_pr
        torch.cuda.empty_cache()

        tmp_ck = PREDS_DIR / f"_ckpt_{cell_name}.tmp.npz"
        np.savez(tmp_ck, preds_acc=preds_acc.astype(np.float32), next_fi=np.int32(fi + 1))
        tmp_ck.replace(ckpt_p)

        if fi == start_fi or (fi + 1) % 3 == 0 or (fi + 1) == len(folds):
            gc.collect()
            alloc_g = torch.cuda.max_memory_allocated() / (1024**3)
            res_g = torch.cuda.max_memory_reserved() / (1024**3)
            print(
                f"    [{cell_name}] refit {fi+1:2d}/{len(folds)} (t_k={f.t_k}, rows={len(tr_idx):,}, "
                f"elapsed={time.perf_counter()-t0:.1f}s, s/ep={np.mean(sec_per_ep[-len(N2_SEEDS):]):.1f}, "
                f"VRAM={alloc_g:.2f}/{res_g:.2f}GiB, RSS={tree_rss_gib():.2f}GiB)",
                flush=True,
            )

    df_out = pl.DataFrame({
        "symbol": meta["symbol"][span_idx],
        "date": meta["date"][span_idx],
        "day_id": meta["day_id"][span_idx],
        "prediction": preds_acc.astype(np.float32),
    })
    assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
    df_out.write_parquet(out_p, compression="zstd")
    if ckpt_p.exists():
        ckpt_p.unlink()

    info = {
        "cell": cell_name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "mean_sec_per_epoch": round(float(np.mean(sec_per_ep)), 2) if sec_per_ep else None,
        "peak_vram_alloc_gib": round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3),
        "peak_vram_reserved_gib": round(float(torch.cuda.max_memory_reserved()) / (1024**3), 3),
    }
    log_attempt("l7_nnopt_v02b_dae_n2_n4", info, idea_id="I046", fits=len(folds) * len(N2_SEEDS), max_date_read=TEST_END)
    print(f"  [DONE {cell_name}] {info}", flush=True)
    return info


def run_n4_pre_dae_expanding(
    meta24: pl.DataFrame,
    X24_rg: np.ndarray,
    xmkt24: np.ndarray,
    best_params: dict[str, Any],
    dpb_n2: int,
) -> dict[str, Any]:
    cell_name = "N4_pre_dae_expanding_M"
    out_p = PREDS_DIR / f"{cell_name}.parquet"
    if out_p.exists():
        print(f"  [Skip cached] {cell_name}", flush=True)
        return {"cell": cell_name, "cached": True}

    t0 = time.perf_counter()
    rd24 = meta24["date"].to_numpy().astype("datetime64[D]")
    led24 = meta24["label_end_h10"].to_numpy().astype("datetime64[D]")  # longest horizon purge!
    el24 = meta24["eligible"].to_numpy().astype(bool)
    did24 = meta24["day_id"].to_numpy().astype(np.int32)
    y24_mat = np.column_stack([
        meta24["y_rank1"].to_numpy().astype(np.float32),
        meta24["y_rank5"].to_numpy().astype(np.float32),
        meta24["y_rank10"].to_numpy().astype(np.float32),
    ])
    yok24 = np.isfinite(y24_mat[:, 1])

    span_mask = (rd24 >= np.datetime64(TEST_START, "D")) & (rd24 <= np.datetime64(TEST_END, "D")) & el24
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta24), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    folds = build_refit_schedule(np.unique(rd24), TEST_START, TEST_END, step="monthly")

    # Load 2012–2019 rank-gauss pretrain pool (alt-days for 8GiB VRAM fit), then immediately free ds19
    ds19 = build_or_load_2011_2019_pretrain_cache()
    meta19 = ds19["meta"]
    X19_rg = ds19["x_rg"]
    xmkt19 = meta19.select("date").join(ds19["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)
    y19_mat = np.column_stack([
        meta19["y_rank1"].to_numpy().astype(np.float32),
        meta19["y_rank5"].to_numpy().astype(np.float32),
        meta19["y_rank10"].to_numpy().astype(np.float32),
    ])
    ok19 = meta19["eligible"].to_numpy().astype(bool) & np.isfinite(y19_mat[:, 1]) & (meta19["date"].to_numpy() >= np.datetime64("2012-01-01"))
    idx19 = np.flatnonzero(ok19)
    did19_raw = meta19["day_id"].to_numpy().astype(np.int32)[idx19]
    sub19 = (did19_raw % 2) == 0
    idx19 = idx19[sub19]
    did19 = (did19_raw[sub19] - 100_000).astype(np.int32)
    X19_sub = np.asarray(X19_rg[idx19], dtype=np.float32)
    xmkt19_sub = xmkt19[idx19]
    y19_sub = y19_mat[idx19]
    del ds19, meta19, X19_rg, xmkt19, y19_mat
    gc.collect()
    print(f"  [{cell_name}] Loaded 2012–2019 rg pretrain pool: {len(idx19):,} rows, RSS={tree_rss_gib():.2f}GiB", flush=True)

    ckpt_p = PREDS_DIR / f"_ckpt_{cell_name}.pt"
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        preds_out = ck["preds_out"].astype(np.float32)
        pre_state = ck["pre_state"]
        pre_mu = ck["pre_mu"]
        pre_sd = ck["pre_sd"]
        start_fi = int(ck["next_fi"])
        print(f"  [Resume ckpt {cell_name}] from refit {start_fi}/{len(folds)}", flush=True)
    else:
        preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)
        pre_state = None
        pre_mu = None
        pre_sd = None
        start_fi = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sec_per_ep: list[float] = []

    for fi in range(start_fi, len(folds)):
        f = folds[fi]
        if pre_state is None or (fi % 6 == 0):
            tr_exp, _ = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
            X_pre = np.vstack([X19_sub, np.asarray(X24_rg[tr_exp], dtype=np.float32)])
            xm_pre = np.vstack([xmkt19_sub, xmkt24[tr_exp]])
            y_pre = np.vstack([y19_sub, y24_mat[tr_exp]])
            d_pre = np.concatenate([did19, did24[tr_exp]])

            xn_p, xna_p, pre_mu, pre_sd = prepare_nn_inputs(X_pre, xm_pre, fit_stats=True, out_dtype=np.float16)
            del X_pre, xm_pre
            gc.collect()
            gpu_pre = GPUDayPackedDataset(xn_p, xna_p, d_pre, y_pre, device="cuda")
            del xn_p, xna_p, y_pre, d_pre
            gc.collect()

            cfg_pre = TabularNNConfig(
                n_num_features=95, n_nan_features=89, plr_freq=4,
                depth=int(best_params["depth"]), width=int(best_params["width"]),
                dropout=float(best_params["dropout"]), n_members=8, multi_task=True,
                loss_type=str(best_params["loss_type"]), lr=float(best_params["lr"]),
                weight_decay=float(best_params["weight_decay"]), epochs=2,
                days_per_batch=max(1, int(dpb_n2)), swa_last_frac=0.50, seed=SEED + fi,
            )
            m_pre, _ = train_tabm_dae(gpu_pre, cfg_pre)
            pre_state = {k: v.detach().cpu().clone() for k, v in m_pre.state_dict().items()}
            del gpu_pre, m_pre
            torch.cuda.empty_cache()
            gc.collect()

        tr_ft, tr_w = select_train_indices(rd24, led24, el24, yok24, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd24, el24, f.t_k, f.t_next)
        xn_ft, xna_ft, _, _ = prepare_nn_inputs(np.asarray(X24_rg[tr_ft], dtype=np.float32), xmkt24[tr_ft], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X24_rg[pr_idx], dtype=np.float32), xmkt24[pr_idx], num_mean=pre_mu, num_std=pre_sd, out_dtype=np.float16)
        gpu_ft = GPUDayPackedDataset(xn_ft, xna_ft, did24[tr_ft], y24_mat[tr_ft], row_weights=tr_w, device="cuda")
        del xn_ft, xna_ft
        gc.collect()

        cfg_ft = TabularNNConfig(
            n_num_features=95, n_nan_features=89, plr_freq=4,
            depth=int(best_params["depth"]), width=int(best_params["width"]),
            dropout=float(best_params["dropout"]), n_members=8, multi_task=True,
            loss_type=str(best_params["loss_type"]), lr=float(best_params["lr"]) * 0.30,
            weight_decay=0.0, l2_sp_lambda=1e-2, epochs=2,
            days_per_batch=max(1, int(dpb_n2)), swa_last_frac=0.50, seed=SEED + 500 + fi,
        )
        m_ft, tr_f = train_tabm_dae(gpu_ft, cfg_ft, init_state_dict=pre_state, pretrained_ref_state=pre_state)
        sec_per_ep.append(float(tr_f["sec_per_epoch"]))
        preds_out[pos_map[pr_idx]] = predict_tabm_dae(m_ft, xn_pr, xna_pr, batch_rows=8192, device="cuda")
        del gpu_ft, m_ft, xn_pr, xna_pr
        torch.cuda.empty_cache()

        tmp_pt = PREDS_DIR / f"_ckpt_{cell_name}.tmp.pt"
        torch.save({"preds_out": preds_out, "pre_state": pre_state, "pre_mu": pre_mu, "pre_sd": pre_sd, "next_fi": fi + 1}, tmp_pt)
        tmp_pt.replace(ckpt_p)

        if fi == start_fi or (fi + 1) % 6 == 0 or (fi + 1) == len(folds):
            gc.collect()
            alloc_g = torch.cuda.max_memory_allocated() / (1024**3)
            res_g = torch.cuda.max_memory_reserved() / (1024**3)
            print(
                f"    [{cell_name}] refit {fi+1:2d}/{len(folds)} (elapsed={time.perf_counter()-t0:.1f}s, "
                f"s/ep={sec_per_ep[-1]:.1f}, VRAM={alloc_g:.2f}/{res_g:.2f}GiB, RSS={tree_rss_gib():.2f}GiB)",
                flush=True,
            )

    del X19_sub, xmkt19_sub, y19_sub, pre_state
    gc.collect()

    df_out = pl.DataFrame({
        "symbol": meta24["symbol"][span_idx],
        "date": meta24["date"][span_idx],
        "day_id": meta24["day_id"][span_idx],
        "prediction": preds_out,
    })
    assert_max_date_le_2024(df_out, f"nnopt_{cell_name}")
    df_out.write_parquet(out_p, compression="zstd")
    if ckpt_p.exists():
        ckpt_p.unlink()

    info = {
        "cell": cell_name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "mean_sec_per_epoch": round(float(np.mean(sec_per_ep)), 2) if sec_per_ep else None,
        "peak_vram_alloc_gib": round(float(torch.cuda.max_memory_allocated()) / (1024**3), 3),
        "peak_vram_reserved_gib": round(float(torch.cuda.max_memory_reserved()) / (1024**3), 3),
    }
    log_attempt("l7_nnopt_v02b_dae_n2_n4", info, idea_id="I046", fits=len(folds), max_date_read=TEST_END)
    print(f"  [DONE {cell_name}] {info}", flush=True)
    return info


# ---------------------------------------------------------------------------
# Parallel POOL 8 Ledger Worker (StdB & DR11-LiqBal on raw scores)
# ---------------------------------------------------------------------------
_DAE_LED_STATE: dict[str, Any] = {}


def _dae_worker_init(payload: dict[str, Any]) -> None:
    _DAE_LED_STATE.clear()
    _DAE_LED_STATE.update(payload)


def _dae_worker_run(item: tuple[str, str, tuple[int, int, int] | None]) -> dict[str, Any]:
    label, pq_path, caps = item
    prepared = _DAE_LED_STATE["prepared"]
    sg_full = _DAE_LED_STATE["sg_map_full"]
    sg_ex = _DAE_LED_STATE["sg_map_exbse"]
    sid = prepared[1]
    pdf = pl.read_parquet(pq_path).select("symbol", "date", "prediction")
    sig_full = precompute_signals_map(pdf, sid)
    sig_ex = precompute_signals_map(pdf.filter(~is_bse_expr("symbol")), sid)
    df_full, _ = run_tercile_constrained_b_ledger(prepared, sig_full, sg_full, POLICY_B_PRIMARY, tercile_caps=caps)
    df_ex, _ = run_tercile_constrained_b_ledger(prepared, sig_ex, sg_ex, POLICY_B_PRIMARY, tercile_caps=caps)
    rows = summarize_three_lens_returns(df_full, df_ex, variant=label)
    by_l = {r["lens"]: r for r in rows}
    return {"label": label, "three_lens_rows": rows, "full": by_l["Full"], "ex_bse": by_l["ex-BSE"], "ex_ep": by_l["ex-2024-09..11"]}


def _cs_rank(vals: np.ndarray, dids: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    order = np.argsort(dids, kind="mergesort")
    d_ord = dids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    for st, en in zip(np.r_[0, splits], np.r_[splits, len(d_ord)]):
        rows = order[st:en]
        ok = np.isfinite(vals[rows])
        m = int(ok.sum())
        if m >= 5:
            rk = sp_stats.rankdata(vals[rows[ok]], method="average")
            out[rows[ok]] = (rk - 1.0) / float(m - 1) - 0.5
    return out


def run_all_dae_n2_n4_and_append_report() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    t0 = time.perf_counter()

    n1_sel = json.loads(N1_SEL_JSON.read_text(encoding="utf-8"))
    best_params = n1_sel["best_params"]
    dpb_n2 = int(n1_sel["n2_selection_span"]["days_per_batch_n2"])

    ds24 = build_or_load_2020_2024_cache()
    meta = ds24["meta"]
    X_rg = ds24["x_rg"]
    xmkt = meta.select("date").join(ds24["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)

    print("\n[E047 DAE N2/N4] Step 1: Running N2_dae_expanding_M (TabM K=8 x 3 seeds)...", flush=True)
    info_n2 = run_n2_dae_expanding(meta, X_rg, xmkt, best_params, dpb_n2)

    print("\n[E047 DAE N2/N4] Step 2: Running N4_pre_dae_expanding_M (2012..t_k pretrain + L2-SP)...", flush=True)
    info_n4 = run_n4_pre_dae_expanding(meta, X_rg, xmkt, best_params, dpb_n2)

    # Step 3: Build B1-style 50/50 rank blends with L3_warm_W and L4_pre_expanding_M + evaluate IC, ΔIC, orth IC
    print("\n[E047 DAE N2/N4] Step 3: Evaluating IC, paired ΔIC, orth IC, & B1 blends...", flush=True)
    meta_t = meta.filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible")).select(
        "symbol", "date", "day_id", "hold_resid5", "is_bse"
    )
    dids = meta_t["day_id"].to_numpy().astype(np.int32)
    dates_t = meta_t["date"].to_numpy()
    syms_t = meta_t["symbol"].to_numpy()
    y_t = meta_t["hold_resid5"].to_numpy().astype(np.float64)
    is_bse = meta_t["is_bse"].to_numpy().astype(bool)
    d_np = meta_t["date"].to_numpy().astype("datetime64[D]")
    in_ep = (d_np >= np.datetime64(EX_EPISODE_START, "D")) & (d_np <= np.datetime64(EX_EPISODE_END, "D"))
    ex_ep_mask = ~in_ep
    u_d = meta_t.select("day_id", "date").unique()
    did_to_date = dict(zip(u_d["day_id"].to_list(), u_d["date"].to_list()))

    def _load_p(name: str) -> np.ndarray:
        pdf = pl.read_parquet(PREDS_DIR / f"{name}.parquet").select("symbol", "date", "prediction")
        return meta_t.join(pdf, on=["symbol", "date"], how="left", maintain_order="left")["prediction"].to_numpy().astype(np.float64)

    p_map = {
        "N2_dae_expanding_M": _load_p("N2_dae_expanding_M"),
        "N4_pre_dae_expanding_M": _load_p("N4_pre_dae_expanding_M"),
        "N2_expanding_M": _load_p("N2_expanding_M"),
        "N4_pre_expanding_M": _load_p("N4_pre_expanding_M"),
        "L3_warm_W": _load_p("L3_warm_W"),
        "L4_pre_expanding_M": _load_p("L4_pre_expanding_M"),
    }

    # Save B1-style 50/50 rank blends
    rk_cache = {k: _cs_rank(v, dids) for k, v in p_map.items()}
    blend_specs = [
        ("B1_N2dae_L3_50_50", "N2_dae_expanding_M", "L3_warm_W"),
        ("B1_N4dae_L3_50_50", "N4_pre_dae_expanding_M", "L3_warm_W"),
        ("B1_N4dae_L4_50_50", "N4_pre_dae_expanding_M", "L4_pre_expanding_M"),
    ]
    for bname, kn, kl in blend_specs:
        pb = (0.5 * rk_cache[kn] + 0.5 * rk_cache[kl]).astype(np.float32)
        p_map[bname] = pb.astype(np.float64)
        pl.DataFrame({"symbol": meta_t["symbol"], "date": meta_t["date"], "day_id": meta_t["day_id"], "prediction": pb}).write_parquet(
            PREDS_DIR / f"{bname}.parquet", compression="zstd"
        )

    ic_series: dict[str, pl.DataFrame] = {}
    arm_ic_stats: dict[str, Any] = {}
    for k, p_arr in p_map.items():
        ok_all = np.isfinite(p_arr) & np.isfinite(y_t)
        ok_exb = ok_all & (~is_bse)
        ok_exep = ok_all & ex_ep_mask
        df_a = daily_ic(dids[ok_all], p_arr[ok_all], y_t[ok_all]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic"))
        df_b = daily_ic(dids[ok_exb], p_arr[ok_exb], y_t[ok_exb]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic"))
        df_e = daily_ic(dids[ok_exep], p_arr[ok_exep], y_t[ok_exep]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic"))
        df_a = df_a.with_columns(pl.col("day_id").replace_strict(did_to_date).alias("date")).sort("day_id")
        ic_series[k] = df_a
        nw_a = newey_west_mean(df_a["ic"].to_numpy(), horizon=6)
        nw_b = newey_west_mean(df_b["ic"].to_numpy(), horizon=6)
        nw_e = newey_west_mean(df_e["ic"].to_numpy(), horizon=6)
        by_yr = {str(yr): round(float(df_a.filter(pl.col("date").dt.year() == yr)["ic"].mean()), 5) for yr in (2022, 2023, 2024)}
        to_v = daily_signal_turnover(dates_t, syms_t, p_arr)["rank_turnover"]
        arm_ic_stats[k] = {
            "ic_all": round(float(nw_a["mean"]), 5), "t_all": round(float(nw_a["t"]), 2),
            "ic_ex_bse": round(float(nw_b["mean"]), 5),
            "ic_ex_ep": round(float(nw_e["mean"]), 5),
            "by_year": by_yr, "rank_to": round(float(to_v), 3),
        }
        print(f"  {k:24s}: IC_all={nw_a['mean']:.5f} (t={nw_a['t']:5.2f}) | ex-BSE={nw_b['mean']:.5f} | ex-ep={nw_e['mean']:.5f} | 22/23/24={by_yr['2022']:.4f}/{by_yr['2023']:.4f}/{by_yr['2024']:.4f}", flush=True)

    # Paired contrasts (HAC6 + TOST ±0.003)
    def _paired(ka: str, kb: str) -> dict[str, Any]:
        j = ic_series[ka].select("day_id", pl.col("ic").alias("a")).join(ic_series[kb].select("day_id", pl.col("ic").alias("b")), on="day_id", how="inner").sort("day_id")
        a, b = j["a"].to_numpy(), j["b"].to_numpy()
        nw = newey_west_mean(a - b, horizon=6)
        tt = tost_stats(nw["mean"], nw["se"], eq_bound=TOST_BOUND_IC)
        return {
            "ic_a": round(float(np.mean(a)), 5), "ic_b": round(float(np.mean(b)), 5),
            "delta": round(float(nw["mean"]), 5), "se": round(float(nw["se"]), 5),
            "t": round(float(nw["t"]), 2), "p_two": round(float(nw["p"]), 4),
            "tost_p": round(float(tt["tost_p"]), 4),
            "conclusion": tost_conclusion(nw["mean"], nw["p"], tt["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC),
        }

    paired_res = {
        "N2_dae_expanding_M - N2_expanding_M": _paired("N2_dae_expanding_M", "N2_expanding_M"),
        "N4_pre_dae_expanding_M - N4_pre_expanding_M": _paired("N4_pre_dae_expanding_M", "N4_pre_expanding_M"),
        "B1_N2dae_L3_50_50 - L3_warm_W": _paired("B1_N2dae_L3_50_50", "L3_warm_W"),
        "B1_N4dae_L3_50_50 - L3_warm_W": _paired("B1_N4dae_L3_50_50", "L3_warm_W"),
        "B1_N4dae_L4_50_50 - L4_pre_expanding_M": _paired("B1_N4dae_L4_50_50", "L4_pre_expanding_M"),
    }

    # Orthogonal IC vs L (L3_warm_W and L4_pre_expanding_M)
    orth_res: dict[str, Any] = {}
    for kn in ("N2_dae_expanding_M", "N4_pre_dae_expanding_M"):
        for kl in ("L3_warm_W", "L4_pre_expanding_M"):
            rn, rl = rk_cache[kn], rk_cache[kl]
            ok_b = np.isfinite(rn) & np.isfinite(rl) & np.isfinite(y_t)
            corrs, oics = [], []
            for d_id in np.unique(dids[ok_b]):
                m = ok_b & (dids == d_id)
                if int(m.sum()) < 50:
                    continue
                rni, rli, yi = rn[m], rl[m], y_t[m]
                c = float(sp_stats.pearsonr(rni, rli).statistic)
                if np.isfinite(c):
                    corrs.append(c)
                beta = float(np.dot(rni, rli) / max(float(np.dot(rli, rli)), 1e-12))
                oic = float(sp_stats.spearmanr(rni - beta * rli, yi).statistic)
                if np.isfinite(oic):
                    oics.append(oic)
            nw_o = newey_west_mean(np.array(oics), horizon=6)
            orth_res[f"{kn} | {kl}"] = {
                "corr": round(float(np.mean(corrs)), 4),
                "orth_ic": round(float(nw_o["mean"]), 5),
                "hac6_t": round(float(nw_o["t"]), 2),
            }

    # Step 4: Parallel POOL 8 Module B (StdB & DR11-LiqBal on raw scores)
    print(f"\n[E047 DAE N2/N4] Step 4: Running POOL={POOL_WORKERS_LEDGER} Module B (StdB + DR11-LiqBal)...", flush=True)
    mkt_cols = ["date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "size_group", "amount", "prev_close", "suspect_action"]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    sg_full = build_causal_sg_map(panel_w, prepared[1], ex_bse=False)
    sg_ex = build_causal_sg_map(panel_w, prepared[1], ex_bse=True)
    del panel_w
    gc.collect()

    led_arms = [
        ("N2_dae_expanding_M [StdB]", str(PREDS_DIR / "N2_dae_expanding_M.parquet"), None),
        ("N2_dae_expanding_M [DR11-LiqBal]", str(PREDS_DIR / "N2_dae_expanding_M.parquet"), (33, 33, 34)),
        ("N4_pre_dae_expanding_M [StdB]", str(PREDS_DIR / "N4_pre_dae_expanding_M.parquet"), None),
        ("N4_pre_dae_expanding_M [DR11-LiqBal]", str(PREDS_DIR / "N4_pre_dae_expanding_M.parquet"), (33, 33, 34)),
        ("B1_N2dae_L3_50_50 [StdB]", str(PREDS_DIR / "B1_N2dae_L3_50_50.parquet"), None),
        ("B1_N2dae_L3_50_50 [DR11-LiqBal]", str(PREDS_DIR / "B1_N2dae_L3_50_50.parquet"), (33, 33, 34)),
        ("B1_N4dae_L3_50_50 [StdB]", str(PREDS_DIR / "B1_N4dae_L3_50_50.parquet"), None),
        ("B1_N4dae_L3_50_50 [DR11-LiqBal]", str(PREDS_DIR / "B1_N4dae_L3_50_50.parquet"), (33, 33, 34)),
        ("B1_N4dae_L4_50_50 [StdB]", str(PREDS_DIR / "B1_N4dae_L4_50_50.parquet"), None),
        ("B1_N4dae_L4_50_50 [DR11-LiqBal]", str(PREDS_DIR / "B1_N4dae_L4_50_50.parquet"), (33, 33, 34)),
    ]
    payload = {"prepared": prepared, "sg_map_full": sg_full, "sg_map_exbse": sg_ex}
    with ProcessPoolExecutor(max_workers=POOL_WORKERS_LEDGER, initializer=_dae_worker_init, initargs=(payload,)) as ex:
        led_list = list(ex.map(_dae_worker_run, led_arms))
    led_by_lbl = {r["label"]: r for r in led_list}

    summary = {
        "train_telemetry": {"N2_dae_expanding_M": info_n2, "N4_pre_dae_expanding_M": info_n4},
        "arm_ic_stats": arm_ic_stats,
        "paired_contrasts": paired_res,
        "orth_ic": orth_res,
        "ledgers": {k: {kk: vv for kk, vv in v.items() if kk != "three_lens_rows"} for k, v in led_by_lbl.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    DAE_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Step 5: Append Section 6 (Post-Hoc / Descriptive DAE N2 & N4 Follow-Through) to REPORT_v02b.md
    all_rows = [row for r in led_list for row in r["three_lens_rows"]]
    sec = [
        "",
        "---",
        "",
        "## 6. Post-Hoc / Descriptive Follow-Through (`E047`): `N2_dae_expanding_M` & `N4_pre_dae_expanding_M` (Frozen `N1b_1_dae_sig01` Selection Winner)",
        "",
        "- **Governance:** Executed per the pre-declared v0.2b rule (*if a new N1 config wins selection, rerun affected N2–N4*), with zero re-tuning on `2022–2024` (`sigma=0.1`, `rank-gauss` inputs, MSE decoder loss weight `0.5`, multi-task `h1/h5/h10` with `label_end_h10` purge, `TabM K=8`, `0.78` VRAM cap, `batch_rows=8192`). Labelled **post-hoc / descriptive only**.",
        "",
        "### 6A. Module B (`StdB` & `DR11-LiqBal` on Raw Scores) — Three Lenses + Per Year (`242`-Day Annualisation)",
        "",
        format_three_lens_returns_table(all_rows),
        "",
        "### 6B. Daily RankIC (`All`, `ex-BSE`, `ex-2024-09..11`, & Per Year `2022/2023/2024`)",
        "",
        "| Arm | `IC (All)` | `HAC6 t` | `IC (ex-BSE)` | `IC (ex-2024-09..11)` | `2022 / 2023 / 2024 IC` | Rank TO |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for k in (
        "N2_expanding_M", "N2_dae_expanding_M",
        "N4_pre_expanding_M", "N4_pre_dae_expanding_M",
        "B1_N2dae_L3_50_50", "B1_N4dae_L3_50_50", "B1_N4dae_L4_50_50",
    ):
        s = arm_ic_stats[k]
        by = s["by_year"]
        sec.append(
            f"| **{k}** | `{s['ic_all']:.5f}` | `{s['t_all']:.2f}` | `{s['ic_ex_bse']:.5f}` | "
            f"`{s['ic_ex_ep']:.5f}` | `{by['2022']:.4f} / {by['2023']:.4f} / {by['2024']:.4f}` | `{s['rank_to']:.3f}` |"
        )

    sec.extend([
        "",
        "### 6C. Paired `ΔIC` vs v0.2 Baselines (`HAC6` + `TOST ±0.003`) & Orthogonal IC vs `L`",
        "",
        "| Paired Contrast | `IC_A` | `IC_B` | **`ΔIC`** | `HAC6 SE` | `HAC6 t` | `p_two` | `TOST p` | Interpretation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for lbl, d in paired_res.items():
        sec.append(
            f"| `{lbl}` | `{d['ic_a']:.5f}` | `{d['ic_b']:.5f}` | **`{d['delta']:+.5f}`** | "
            f"`{d['se']:.5f}` | `{d['t']:+.2f}` | `{d['p_two']:.4f}` | `{d['tost_p']:.4f}` | {d['conclusion']} |"
        )

    sec.extend([
        "",
        "| Orthogonal Pair (`N_dae | L`) | Mean Daily `corr(N_dae, L)` | **`orth_IC(N_dae | L)`** | `HAC6 t` |",
        "|---|---:|---:|---:|",
    ])
    for lbl, o in orth_res.items():
        sec.append(f"| `{lbl}` | `{o['corr']:.4f}` | **`{o['orth_ic']:+.5f}`** | `{o['hac6_t']:+.2f}` |")

    sec.extend([
        "",
        "### 6D. GPU / VRAM Telemetry (`E047`)",
        "",
        f"- `N2_dae_expanding_M`: `s/ep = {info_n2.get('mean_sec_per_epoch')}`, peak VRAM alloc/res = `{info_n2.get('peak_vram_alloc_gib')}/{info_n2.get('peak_vram_reserved_gib')} GiB`, elapsed = `{(info_n2.get('elapsed_sec') or 0)/60.0:.1f}m`.",
        f"- `N4_pre_dae_expanding_M`: `s/ep = {info_n4.get('mean_sec_per_epoch')}`, peak VRAM alloc/res = `{info_n4.get('peak_vram_alloc_gib')}/{info_n4.get('peak_vram_reserved_gib')} GiB`, elapsed = `{(info_n4.get('elapsed_sec') or 0)/60.0:.1f}m`.",
    ])

    existing = REPORT_V02B_MD.read_text(encoding="utf-8")
    marker = "## 6. Post-Hoc / Descriptive Follow-Through (`E047`)"
    if marker in existing:
        existing = existing.split("\n---\n\n" + marker)[0]
    REPORT_V02B_MD.write_text(existing.rstrip() + "\n" + "\n".join(sec) + "\n", encoding="utf-8")
    print(f"\n[E047 DONE] Saved {DAE_SUMMARY_JSON} and appended Section 6 to {REPORT_V02B_MD} in {summary['elapsed_sec']/60.0:.1f} min.", flush=True)
    return summary


if __name__ == "__main__":
    run_all_dae_n2_n4_and_append_report()
