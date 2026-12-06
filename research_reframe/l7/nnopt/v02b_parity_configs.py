"""L7 NNOPT Amendment v0.2b Part 1 (`l7/nnopt/v02b_parity_configs.py`):
6 Extra N1 Configs + 6 Matched Extra L1 Configs (Trial Parity, Selected on 2021-07..2021-12 ONLY).

All v0.2b results are strictly DESCRIPTIVE ONLY (received after v0.2 P1/P2 results were viewed).
1. 6 Extra N1 configs (`W = expanding`, monthly, `K = 1`):
   - (a1, a2) Supervised Denoising AE + MLP: Gaussian noise sigma in {0.1, 0.3} on rank-gauss inputs,
              decoder MSE reconstruction head (loss weight 0.5) + multi-task heads (h1, h5, h10),
              `label_end_h10` purge, prediction uses ONLY `hold_resid5` head (0 noise at eval).
   - (b1, b2) Era-robust loss: `L = -mean_d(IC_d) + kappa * std_d(IC_d)` over whole days in batch
              (`days_per_batch = 8`), `kappa in {0.5, 1.0}`, raw inputs, `label_end_h5` purge.
   - (c1, c2) JS-2024 auxiliary-target expansion: 5 heads (`y_rank5` primary w=1.0, plus `y_rank1`,
              `y_rank10`, `y_fwd_ret5_rank`, `y_fwd_vol5_rank` each w=0.25), `label_end_h10` purge,
              (c1) standard Pearson-IC loss, (c2) combined with era-robust kappa=0.5.
2. 6 Matched Extra L1 configs (`W = expanding`, monthly, raw inputs, `n_estimators = 100`):
   - `extra_trees=True` (leaves 63 & 127), `dart` (drop_rate 0.05 & 0.10), larger `num_leaves` (127 & 255).
3. Runs the selection-span winners (plus best of each N1 v0.2b sub-family) on 2022–2024 descriptively,
   and caches `2021-07..2021-12` selection-span predictions for `L1_expanding_M` & `N4_pre_expanding_M`
   for Track U (`φ` selection by daily-IC Sharpe on `2021-07..2021-12`).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import time
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.data import load_truncated_panel
from research_reframe.common.logging import log_attempt
from research_reframe.common.resources import enforce_tree_limit, tree_rss_gib
from research_reframe.common.stats import newey_west_mean, tost_conclusion, tost_stats
from research_reframe.common.tabular_nn import (
    GPUDayPackedDataset,
    TabularNNConfig,
    TabularResMLP,
    _gather_day_batch,
    prepare_nn_inputs,
)
from research_reframe.common.walkforward import (
    FC_START_DEFAULT,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.nnopt.data_prep import (
    MKT_STATE_COLS,
    build_or_load_2011_2019_pretrain_cache,
    build_or_load_2020_2024_cache,
)
from research_reframe.l7.nnopt.l1_select import L1_SEL_JSON, LGBM_N_JOBS, SEL_END, SEL_START
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START, TOST_BOUND_IC
from research_reframe.l7.nnopt.n1_select import N1_SEL_JSON
from research_reframe.l7.nnopt.n_rungs import _run_n4_pretrain_l2sp
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import SEED, daily_ic

V02B_PARITY_JSON = RESULTS_DIR / "v02b_parity_summary.json"


@dataclass(frozen=True)
class V02bNNConfig:
    name: str
    input_mode: str              # 'rg' (for DAE) or 'raw'
    dae_sigma: float = 0.0       # >0 activates Gaussian input noise + MSE decoder head (w=0.5)
    dae_loss_weight: float = 0.5
    era_kappa: float = 0.0       # >0 activates L = -mean_d(IC_d) + kappa * std_d(IC_d)
    target_mode: str = "h5"      # 'h5' (1 head), 'mt3' (h1,h5,h10), 'aux5' (h5,h1,h10,ret5,vol5)
    epochs: int = 6
    days_per_batch: int = 8
    width: int = 512
    depth: int = 2
    dropout: float = 0.25
    weight_decay: float = 0.005
    lr: float = 0.001


class V02bTabularNet(nn.Module):
    """Extends `TabularResMLP` (`K=1`) with optional Supervised DAE decoder & 1/3/5 target heads."""

    def __init__(self, base_cfg: TabularNNConfig, vcfg: V02bNNConfig) -> None:
        super().__init__()
        self.base_cfg = base_cfg
        self.vcfg = vcfg
        self.trunk = TabularResMLP(base_cfg)
        n_heads = 1 if vcfg.target_mode == "h5" else (3 if vcfg.target_mode == "mt3" else 5)
        self.out_head = nn.Linear(base_cfg.width, n_heads)
        self.decoder = (
            nn.Sequential(
                nn.Linear(base_cfg.width, base_cfg.width // 2),
                nn.SiLU(),
                nn.Linear(base_cfg.width // 2, base_cfg.n_num_features),
            )
            if vcfg.dae_sigma > 0.0
            else None
        )

    def forward(self, x_num: torch.Tensor, x_nan: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_in = x_num
        if self.training and self.vcfg.dae_sigma > 0.0:
            x_in = x_num + torch.randn_like(x_num) * float(self.vcfg.dae_sigma)
        h = self.trunk.forward_trunk(x_in, x_nan).squeeze(1)  # (N, W)
        preds = self.out_head(h)                              # (N, H)
        recon = self.decoder(h) if self.decoder is not None else None
        return preds, recon


def compute_v02b_loss(
    preds: torch.Tensor,         # (N_batch, H)
    recon: torch.Tensor | None,  # (N_batch, C_num)
    x_num_clean: torch.Tensor,   # (N_batch, C_num)
    y: torch.Tensor,             # (N_batch, H)
    y_valid: torch.Tensor,       # (N_batch, H) bool
    day_slices: list[tuple[int, int]],
    *,
    head_weights: tuple[float, ...],
    era_kappa: float = 0.0,
    dae_weight: float = 0.5,
) -> torch.Tensor:
    """Exact per-day Pearson-IC loss + optional era-robust `kappa * std_d(IC_d)` + optional DAE MSE."""
    preds_f = preds.float()
    dev = preds_f.device
    B = len(day_slices)
    lens = [en - st for st, en in day_slices]
    S_max = max(lens)
    H = preds_f.shape[-1]

    p_pad = torch.zeros((B, S_max, H), device=dev, dtype=torch.float32)
    y_pad = torch.zeros((B, S_max, H), device=dev, dtype=torch.float32)
    m_pad = torch.zeros((B, S_max, H), device=dev, dtype=torch.bool)
    for b, (st, en) in enumerate(day_slices):
        L = en - st
        p_pad[b, :L] = preds_f[st:en]
        y_pad[b, :L] = y[st:en]
        m_pad[b, :L] = y_valid[st:en]

    total = torch.zeros((), device=dev, dtype=torch.float32)
    for hi in range(H):
        hw = float(head_weights[hi])
        ph = p_pad[:, :, hi]         # (B, S)
        yh = y_pad[:, :, hi]
        mh = m_pad[:, :, hi]
        mf = mh.float()
        cnt = mf.sum(dim=1).clamp_min(1.0)
        day_ok = mh.sum(dim=1) >= 10
        pm = (ph * mf).sum(dim=1, keepdim=True) / cnt.unsqueeze(1)
        ym = (yh * mf).sum(dim=1, keepdim=True) / cnt.unsqueeze(1)
        pc = (ph - pm) * mf
        yc = (yh - ym) * mf
        num = (pc * yc).sum(dim=1)
        den = torch.sqrt((pc.square().sum(dim=1) + 1e-8) * (yc.square().sum(dim=1) + 1e-8))
        ic_d = num / den  # (B,)

        if int(day_ok.sum().item()) > 0:
            valid_ic = ic_d[day_ok]
            mean_ic = valid_ic.mean()
            if era_kappa > 0.0 and valid_ic.numel() >= 2:
                # Numerai era-robust objective: -mean_d(IC_d) + kappa * std_d(IC_d)
                std_ic = torch.sqrt(valid_ic.var(unbiased=False) + 1e-8)
                head_loss = -mean_ic + float(era_kappa) * std_ic
            else:
                head_loss = -mean_ic
            total = total + hw * head_loss

    if recon is not None and dae_weight > 0.0:
        mse = F.mse_loss(recon.float(), x_num_clean.float())
        total = total + float(dae_weight) * mse
    return total


def build_aux_fwd_ret5_vol5(meta: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly forward 5-day return rank (`ret5_fwd`) and forward 5-day realized vol rank (`vol5_fwd`)
    aligned to `meta` (`y_fwd_ret5_rank`, `y_fwd_vol5_rank` in `[-0.5, 0.5]`, NaN where insufficient future)."""
    p = load_truncated_panel(use_cache=True, columns=["symbol", "date", "adj_close"]).sort(["symbol", "date"])
    p = p.with_columns(
        (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1.0).alias("_r1")
    ).with_columns(
        # Forward 5-day return: adj_close[t+5] / adj_close[t] - 1
        (pl.col("adj_close").shift(-5).over("symbol") / pl.col("adj_close") - 1.0).alias("_fwd_ret5"),
        # Forward 5-day realized volatility: std(_r1[t+1..t+5])
        pl.col("_r1").rolling_std(window_size=5, min_samples=4).shift(-5).over("symbol").alias("_fwd_vol5"),
    )
    j = meta.select("symbol", "date", "day_id", "eligible").join(
        p.select("symbol", "date", "_fwd_ret5", "_fwd_vol5"), on=["symbol", "date"], how="left", maintain_order="left"
    )

    def _cs_rank_eligible(vals: np.ndarray, dids: np.ndarray, elig: np.ndarray) -> np.ndarray:
        out = np.full(len(vals), np.nan, dtype=np.float32)
        order = np.argsort(dids, kind="mergesort")
        d_ord = dids[order]
        splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
        for st, en in zip(np.r_[0, splits], np.r_[splits, len(d_ord)]):
            rows = order[st:en]
            ok = elig[rows] & np.isfinite(vals[rows])
            m = int(ok.sum())
            if m >= 10:
                v = vals[rows[ok]]
                rk = np.argsort(np.argsort(v)).astype(np.float64)
                out[rows[ok]] = (rk / float(m - 1) - 0.5).astype(np.float32)
        return out

    dids = j["day_id"].to_numpy().astype(np.int32)
    elig = j["eligible"].to_numpy().astype(bool)
    r5 = _cs_rank_eligible(j["_fwd_ret5"].to_numpy().astype(np.float64), dids, elig)
    v5 = _cs_rank_eligible(j["_fwd_vol5"].to_numpy().astype(np.float64), dids, elig)
    return r5, v5


def train_and_eval_v02b_nn(
    vcfg: V02bNNConfig,
    meta: pl.DataFrame,
    X_raw: np.ndarray,
    X_rg: np.ndarray,
    xmkt: np.ndarray,
    y_cols: dict[str, np.ndarray],
    span_start: dt.date,
    span_end: dt.date,
    *,
    save_name: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    X_use = X_rg if vcfg.input_mode == "rg" else X_raw
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    uses_h10 = vcfg.target_mode in ("mt3", "aux5")
    led = meta["label_end_h10" if uses_h10 else "label_end_h5"].to_numpy().astype("datetime64[D]")
    elig = meta["eligible"].to_numpy().astype(bool)
    did = meta["day_id"].to_numpy().astype(np.int32)

    if vcfg.target_mode == "h5":
        y_mat = y_cols["y_rank5"][:, None]
        hw = (1.0,)
        h5_idx = 0
    elif vcfg.target_mode == "mt3":
        y_mat = np.column_stack([y_cols["y_rank1"], y_cols["y_rank5"], y_cols["y_rank10"]])
        hw = (0.25, 1.0, 0.25)
        h5_idx = 1
    else:
        y_mat = np.column_stack([
            y_cols["y_rank5"],
            y_cols["y_rank1"],
            y_cols["y_rank10"],
            y_cols["y_fwd_ret5_rank"],
            y_cols["y_fwd_vol5_rank"],
        ])
        hw = (1.0, 0.25, 0.25, 0.25, 0.25)
        h5_idx = 0

    y_ok = np.isfinite(y_cols["y_rank5"])
    span_mask = (rd >= np.datetime64(span_start, "D")) & (rd <= np.datetime64(span_end, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)

    out_p = (PREDS_DIR / f"{save_name}.parquet") if save_name else None
    if out_p is not None and out_p.exists():
        print(f"  [Skip cached] {save_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"name": save_name, "cached": True}

    folds = build_refit_schedule(np.unique(rd), span_start, span_end, step="monthly")
    base_cfg = TabularNNConfig(
        n_num_features=95, n_nan_features=89, plr_freq=4,
        depth=vcfg.depth, width=vcfg.width, dropout=vcfg.dropout,
        n_members=1, multi_task=False, loss_type="pearson_ic",
        lr=vcfg.lr, weight_decay=vcfg.weight_decay, epochs=vcfg.epochs,
        days_per_batch=vcfg.days_per_batch,
    )

    for fi, f in enumerate(folds):
        tr_idx, _ = select_train_indices(rd, led, elig, y_ok, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd, elig, f.t_k, f.t_next)

        xn_tr, xna_tr, mu, sd = prepare_nn_inputs(np.asarray(X_use[tr_idx], dtype=np.float32), xmkt[tr_idx], fit_stats=True, out_dtype=np.float16)
        gpu_ds = GPUDayPackedDataset(xn_tr, xna_tr, did[tr_idx], y_mat[tr_idx], device="cuda")
        del xn_tr, xna_tr
        xn_pr, xna_pr, _, _ = prepare_nn_inputs(np.asarray(X_use[pr_idx], dtype=np.float32), xmkt[pr_idx], num_mean=mu, num_std=sd, out_dtype=np.float16)

        seed_f = SEED + fi * 29
        torch.manual_seed(seed_f)
        np.random.seed(seed_f)
        torch.cuda.manual_seed_all(seed_f)

        model = V02bTabularNet(base_cfg, vcfg).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=vcfg.lr, weight_decay=vcfg.weight_decay, fused=True)
        b_days = max(1, min(vcfg.days_per_batch, gpu_ds.n_days))
        total_steps = vcfg.epochs * max(1, math.ceil(gpu_ds.n_days / b_days))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=0.05 * vcfg.lr)
        rng = np.random.default_rng(seed_f)
        swa_state = None
        swa_count = 0

        model.train()
        for ep in range(vcfg.epochs):
            perm = rng.permutation(gpu_ds.n_days)
            for s0 in range(0, gpu_ds.n_days, b_days):
                batch_d = perm[s0 : s0 + b_days]
                xn, xna, yb, yv, sl, _ = _gather_day_batch(gpu_ds, batch_d)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pr, rec = model(xn, xna)
                    loss = compute_v02b_loss(
                        pr, rec, xn, yb, yv, sl,
                        head_weights=hw, era_kappa=vcfg.era_kappa, dae_weight=vcfg.dae_loss_weight,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if ep >= int(math.floor(0.75 * vcfg.epochs)):
                with torch.no_grad():
                    if swa_state is None:
                        swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                        swa_count = 1
                    else:
                        swa_count += 1
                        inv_c = 1.0 / float(swa_count)
                        for k, v in model.state_dict().items():
                            swa_state[k].mul_(1.0 - inv_c).add_(v.detach().float(), alpha=inv_c)

        if swa_state is not None:
            model.load_state_dict(swa_state, strict=True)

        # Eval mode: zero noise in DAE, only h5 head used
        model.eval()
        p_fold = np.empty(len(pr_idx), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(pr_idx), 8192):
                en = min(len(pr_idx), st + 8192)
                xnb = torch.from_numpy(np.ascontiguousarray(xn_pr[st:en], dtype=np.float16)).to("cuda")
                xnab = torch.from_numpy(np.ascontiguousarray(xna_pr[st:en], dtype=np.float16)).to("cuda")
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pb, _ = model(xnb, xnab)
                p_fold[st:en] = pb[:, h5_idx].float().cpu().numpy()

        preds_out[pos_map[pr_idx]] = p_fold
        del gpu_ds, model, opt, sched, swa_state, xn_pr, xna_pr
        torch.cuda.empty_cache()

    gc.collect()
    enforce_tree_limit()

    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float64)[span_idx]
    d_sp = did[span_idx]
    ok = np.isfinite(preds_out) & np.isfinite(y_raw5)
    df_ic = daily_ic(d_sp[ok], preds_out[ok], y_raw5[ok]).drop_nulls()
    nw = newey_west_mean(df_ic["ic"].to_numpy(), horizon=6)
    ic_arr = df_ic["ic"].to_numpy()
    ic_sharpe = float(np.mean(ic_arr) / max(float(np.std(ic_arr, ddof=1)), 1e-8))

    if out_p is not None:
        df_out = pl.DataFrame({
            "symbol": meta["symbol"][span_idx],
            "date": meta["date"][span_idx],
            "day_id": meta["day_id"][span_idx],
            "prediction": preds_out,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{save_name}")
        df_out.write_parquet(out_p, compression="zstd")

    info = {
        "name": save_name or vcfg.name,
        "config": vcfg.__dict__,
        "ic_all": round(float(nw["mean"]), 6),
        "hac6_t": round(float(nw["t"]), 2),
        "ic_sharpe": round(ic_sharpe, 4),
        "n_days": int(len(df_ic)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    log_attempt("l7_nnopt_v02b_parity", info, idea_id="I046", fits=len(folds), max_date_read=span_end)
    print(f"  [NN {info['name']:24s}] IC={info['ic_all']:.5f} (t={info['hac6_t']:5.2f}, IC_SR={info['ic_sharpe']:.3f}) in {info['elapsed_sec']:.1f}s", flush=True)
    return preds_out, info


def train_and_eval_v02b_lgb(
    name: str,
    params: dict[str, Any],
    meta: pl.DataFrame,
    X_raw: np.ndarray,
    span_start: dt.date,
    span_end: dt.date,
    *,
    save_name: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    elig = meta["eligible"].to_numpy().astype(bool)
    did = meta["day_id"].to_numpy().astype(np.int32)
    y_rank5 = meta["y_rank5"].to_numpy().astype(np.float32)
    y_ok = np.isfinite(y_rank5)

    span_mask = (rd >= np.datetime64(span_start, "D")) & (rd <= np.datetime64(span_end, "D")) & elig
    span_idx = np.flatnonzero(span_mask)
    pos_map = np.full(len(meta), -1, dtype=np.int32)
    pos_map[span_idx] = np.arange(len(span_idx), dtype=np.int32)
    preds_out = np.full(len(span_idx), np.nan, dtype=np.float32)

    out_p = (PREDS_DIR / f"{save_name}.parquet") if save_name else None
    if out_p is not None and out_p.exists():
        print(f"  [Skip cached] {save_name}", flush=True)
        return pl.read_parquet(out_p)["prediction"].to_numpy().astype(np.float32), {"name": save_name, "cached": True}

    folds = build_refit_schedule(np.unique(rd), span_start, span_end, step="monthly")
    for fi, f in enumerate(folds):
        tr_idx, _ = select_train_indices(rd, led, elig, y_ok, f.t_k, "expanding", fc_start=FC_START_DEFAULT)
        pr_idx = select_pred_indices(rd, elig, f.t_k, f.t_next)
        mcs = max(200, int(round(float(params.get("min_child_frac", 0.001)) * len(tr_idx))))
        lgb_p = {
            "objective": "regression",
            "boosting_type": params.get("boosting_type", "gbdt"),
            "learning_rate": 0.05,
            "num_leaves": int(params["num_leaves"]),
            "min_child_samples": mcs,
            "colsample_bytree": float(params["colsample_bytree"]),
            "subsample": 0.8,
            "subsample_freq": 1,
            "reg_lambda": float(params["reg_lambda"]),
            "extra_trees": bool(params.get("extra_trees", False)),
            "n_estimators": int(params.get("n_estimators", 100)),
            "n_jobs": LGBM_N_JOBS,
            "random_state": SEED + fi,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        }
        if lgb_p["boosting_type"] == "dart":
            lgb_p["drop_rate"] = float(params.get("drop_rate", 0.1))
        m = lgb.LGBMRegressor(**lgb_p)
        m.fit(np.asarray(X_raw[tr_idx], dtype=np.float32), y_rank5[tr_idx])
        preds_out[pos_map[pr_idx]] = m.predict(np.asarray(X_raw[pr_idx], dtype=np.float32)).astype(np.float32)
        del m
    gc.collect()

    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float64)[span_idx]
    d_sp = did[span_idx]
    ok = np.isfinite(preds_out) & np.isfinite(y_raw5)
    df_ic = daily_ic(d_sp[ok], preds_out[ok], y_raw5[ok]).drop_nulls()
    nw = newey_west_mean(df_ic["ic"].to_numpy(), horizon=6)
    ic_arr = df_ic["ic"].to_numpy()
    ic_sharpe = float(np.mean(ic_arr) / max(float(np.std(ic_arr, ddof=1)), 1e-8))

    if out_p is not None:
        df_out = pl.DataFrame({
            "symbol": meta["symbol"][span_idx],
            "date": meta["date"][span_idx],
            "day_id": meta["day_id"][span_idx],
            "prediction": preds_out,
        })
        assert_max_date_le_2024(df_out, f"nnopt_{save_name}")
        df_out.write_parquet(out_p, compression="zstd")

    info = {
        "name": save_name or name,
        "params": params,
        "ic_all": round(float(nw["mean"]), 6),
        "hac6_t": round(float(nw["t"]), 2),
        "ic_sharpe": round(ic_sharpe, 4),
        "n_days": int(len(df_ic)),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    log_attempt("l7_nnopt_v02b_parity", info, idea_id="I046", fits=len(folds), max_date_read=span_end)
    print(f"  [LGB {info['name']:24s}] IC={info['ic_all']:.5f} (t={info['hac6_t']:5.2f}, IC_SR={info['ic_sharpe']:.3f}) in {info['elapsed_sec']:.1f}s", flush=True)
    return preds_out, info


def run_v02b_part1() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    torch.cuda.set_per_process_memory_fraction(0.78, 0)
    t0 = time.perf_counter()

    ds24 = build_or_load_2020_2024_cache()
    meta = ds24["meta"]
    X_raw = ds24["x_raw"]
    X_rg = ds24["x_rg"]
    xmkt = meta.select("date").join(ds24["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)

    print("[v0.2b Part 1] Building JS-2024 forward ret5/vol5 auxiliary rank targets...", flush=True)
    y_ret5_r, y_vol5_r = build_aux_fwd_ret5_vol5(meta)
    y_cols = {
        "y_rank1": meta["y_rank1"].to_numpy().astype(np.float32),
        "y_rank5": meta["y_rank5"].to_numpy().astype(np.float32),
        "y_rank10": meta["y_rank10"].to_numpy().astype(np.float32),
        "y_fwd_ret5_rank": y_ret5_r,
        "y_fwd_vol5_rank": y_vol5_r,
    }

    # ------------------------------------------------------------------
    # A. 6 Extra N1 Configs on Selection Span (2021-07..2021-12)
    # ------------------------------------------------------------------
    print("\n[v0.2b Part 1] A. Running 6 extra N1 configs on 2021-07..2021-12 (W=expanding, M)...", flush=True)
    n1_v02b_cfgs = [
        V02bNNConfig("N1b_1_dae_sig01", input_mode="rg", dae_sigma=0.1, dae_loss_weight=0.5, target_mode="mt3"),
        V02bNNConfig("N1b_2_dae_sig03", input_mode="rg", dae_sigma=0.3, dae_loss_weight=0.5, target_mode="mt3"),
        V02bNNConfig("N1b_3_erarob_k05", input_mode="raw", era_kappa=0.5, target_mode="h5"),
        V02bNNConfig("N1b_4_erarob_k10", input_mode="raw", era_kappa=1.0, target_mode="h5"),
        V02bNNConfig("N1b_5_aux5_std", input_mode="raw", era_kappa=0.0, target_mode="aux5"),
        V02bNNConfig("N1b_6_aux5_erarob", input_mode="raw", era_kappa=0.5, target_mode="aux5"),
    ]
    n1_sel_res: list[dict[str, Any]] = []
    for vc in n1_v02b_cfgs:
        _, info = train_and_eval_v02b_nn(vc, meta, X_raw, X_rg, xmkt, y_cols, SEL_START, SEL_END)
        n1_sel_res.append(info)
    best_n1b = max(n1_sel_res, key=lambda r: r["ic_all"])
    best_n1b_cfg = [c for c in n1_v02b_cfgs if c.name == best_n1b["name"]][0]
    # Also pick best of each of the 3 sub-families (DAE, Era-robust, Aux5) to evaluate on 2022–2024 descriptively
    best_by_fam = {
        "dae": max(n1_sel_res[0:2], key=lambda r: r["ic_all"])["name"],
        "erarob": max(n1_sel_res[2:4], key=lambda r: r["ic_all"])["name"],
        "aux5": max(n1_sel_res[4:6], key=lambda r: r["ic_all"])["name"],
    }

    # ------------------------------------------------------------------
    # B. 6 Matched Extra L1 Configs on Selection Span (2021-07..2021-12)
    # ------------------------------------------------------------------
    print("\n[v0.2b Part 1] B. Running 6 matched extra L1 configs on 2021-07..2021-12 (W=expanding, M)...", flush=True)
    l1_v02b_cfgs: list[tuple[str, dict[str, Any]]] = [
        ("L1b_1_extratrees_l63", {"num_leaves": 63, "min_child_frac": 0.001, "colsample_bytree": 0.7, "reg_lambda": 20.0, "extra_trees": True}),
        ("L1b_2_extratrees_l127", {"num_leaves": 127, "min_child_frac": 0.001, "colsample_bytree": 0.7, "reg_lambda": 20.0, "extra_trees": True}),
        ("L1b_3_dart_d005", {"boosting_type": "dart", "drop_rate": 0.05, "num_leaves": 63, "min_child_frac": 0.001, "colsample_bytree": 0.7, "reg_lambda": 20.0}),
        ("L1b_4_dart_d010", {"boosting_type": "dart", "drop_rate": 0.10, "num_leaves": 63, "min_child_frac": 0.001, "colsample_bytree": 0.7, "reg_lambda": 20.0}),
        ("L1b_5_leaves127", {"num_leaves": 127, "min_child_frac": 0.001, "colsample_bytree": 0.7, "reg_lambda": 20.0}),
        ("L1b_6_leaves255_reg50", {"num_leaves": 255, "min_child_frac": 0.001, "colsample_bytree": 0.5, "reg_lambda": 50.0}),
    ]
    l1_sel_res: list[dict[str, Any]] = []
    for nm, prm in l1_v02b_cfgs:
        _, info = train_and_eval_v02b_lgb(nm, prm, meta, X_raw, SEL_START, SEL_END)
        l1_sel_res.append(info)
    best_l1b = max(l1_sel_res, key=lambda r: r["ic_all"])
    best_l1b_prm = dict(l1_v02b_cfgs)[best_l1b["name"]]

    # ------------------------------------------------------------------
    # C. Cache selection-span (2021-07..2021-12) predictions for L1_expanding_M & N4_pre_expanding_M for Track U!
    # ------------------------------------------------------------------
    print("\n[v0.2b Part 1] C. Caching 2021-07..2021-12 selection-span preds for L1_expanding_M & N4_pre_expanding_M (for Track U)...", flush=True)
    l1_sel = json.loads(L1_SEL_JSON.read_text(encoding="utf-8"))
    n1_sel = json.loads(N1_SEL_JSON.read_text(encoding="utf-8"))
    train_and_eval_v02b_lgb(
        "sel_L1_expanding_M",
        {
            "num_leaves": l1_sel["best_params"]["num_leaves"],
            "min_child_frac": l1_sel["best_params"]["min_child_frac"],
            "colsample_bytree": l1_sel["best_params"]["colsample_bytree"],
            "reg_lambda": l1_sel["best_params"]["reg_lambda"],
            "n_estimators": l1_sel["frozen_n_estimators"]["expanding"],
        },
        meta, X_raw, SEL_START, SEL_END, save_name="sel_L1_expanding_M",
    )
    if not (PREDS_DIR / "sel_N4_pre_expanding_M.parquet").exists():
        ds19 = build_or_load_2011_2019_pretrain_cache()
        meta19 = ds19["meta"]
        X19 = ds19["x_raw"]
        xmkt19 = meta19.select("date").join(ds19["mkt_state"], on="date", how="left", maintain_order="left").select(MKT_STATE_COLS).to_numpy().astype(np.float32)
        _run_n4_pretrain_l2sp(
            "sel_N4_pre_expanding_M", "expanding", 1e-2,
            meta, X_raw, xmkt, meta19, X19, xmkt19,
            n1_sel["best_params"], pre_epochs=2, ft_epochs=2, n_members=8,
            days_per_batch=int(n1_sel["n2_selection_span"]["days_per_batch_n2"]),
            span_start=SEL_START, span_end=SEL_END, save_parquet=True,
        )
        del ds19, meta19, X19, xmkt19
        gc.collect()

    # ------------------------------------------------------------------
    # D. Descriptive 2022–2024 Evaluation of Best-of-Each v0.2b Family (N1b & L1b) vs v0.2 Baselines
    # ------------------------------------------------------------------
    print("\n[v0.2b Part 1] D. Running 2022–2024 descriptive test-span eval for v0.2b winners...", flush=True)
    test_res: dict[str, Any] = {}
    for fam, nm in best_by_fam.items():
        vc = [c for c in n1_v02b_cfgs if c.name == nm][0]
        sname = f"v02b_{nm}_exp_M"
        _, info = train_and_eval_v02b_nn(vc, meta, X_raw, X_rg, xmkt, y_cols, TEST_START, TEST_END, save_name=sname)
        test_res[sname] = info

    l1b_sname = f"v02b_{best_l1b['name']}_exp_M"
    _, info_l1b = train_and_eval_v02b_lgb(best_l1b["name"], best_l1b_prm, meta, X_raw, TEST_START, TEST_END, save_name=l1b_sname)
    test_res[l1b_sname] = info_l1b

    # Paired HAC6 + TOST comparison vs v0.2 N1_expanding_M & L1_expanding_M
    meta_t = meta.filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible")).select("symbol", "date", "day_id", "hold_resid5")

    def _daily_ic_df(pq_name: str) -> pl.DataFrame:
        pdf = pl.read_parquet(PREDS_DIR / f"{pq_name}.parquet").select("symbol", "date", "prediction")
        j = meta_t.join(pdf, on=["symbol", "date"], how="left", maintain_order="left")
        p = j["prediction"].to_numpy().astype(np.float64)
        y = j["hold_resid5"].to_numpy().astype(np.float64)
        d = j["day_id"].to_numpy().astype(np.int32)
        ok = np.isfinite(p) & np.isfinite(y)
        return daily_ic(d[ok], p[ok], y[ok]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic"))

    df_n1_base = _daily_ic_df("N1_expanding_M")
    df_l1_base = _daily_ic_df("L1_expanding_M")
    paired_vs_base: dict[str, Any] = {}
    for sname in list(test_res.keys()):
        df_c = _daily_ic_df(sname)
        ref_df = df_l1_base if sname.startswith("v02b_L1b") else df_n1_base
        ref_nm = "L1_expanding_M" if sname.startswith("v02b_L1b") else "N1_expanding_M"
        j = df_c.rename({"ic": "a"}).join(ref_df.rename({"ic": "b"}), on="day_id", how="inner").sort("day_id")
        a, b = j["a"].to_numpy(), j["b"].to_numpy()
        nw = newey_west_mean(a - b, horizon=6)
        tt = tost_stats(nw["mean"], nw["se"], eq_bound=TOST_BOUND_IC)
        paired_vs_base[f"{sname} - {ref_nm}"] = {
            "ic_a": round(float(np.mean(a)), 6),
            "ic_b": round(float(np.mean(b)), 6),
            "delta": round(float(nw["mean"]), 6),
            "se": round(float(nw["se"]), 6),
            "t": round(float(nw["t"]), 2),
            "p_two": round(float(nw["p"]), 4),
            "tost_p": round(float(tt["tost_p"]), 4),
            "conclusion": tost_conclusion(nw["mean"], nw["p"], tt["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC),
        }

    out = {
        "n1_v02_baseline_sel_ic": float(n1_sel["nn_input_2x2"]["raw_ic_all"]),
        "l1_v02_baseline_sel_ic": float(l1_sel["lgbm_input_2x2"]["raw_ic_all"]),
        "n1_v02b_selection_6": n1_sel_res,
        "n1_v02b_sel_winner": best_n1b["name"],
        "n1_v02b_best_by_family": best_by_fam,
        "l1_v02b_selection_6": l1_sel_res,
        "l1_v02b_sel_winner": best_l1b["name"],
        "test_2022_2024_descriptive": test_res,
        "paired_vs_v02_baseline": paired_vs_base,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    V02B_PARITY_JSON.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\n[v0.2b Part 1 DONE] Saved {V02B_PARITY_JSON} in {out['elapsed_sec']/60.0:.1f} min.", flush=True)
    return out


if __name__ == "__main__":
    run_v02b_part1()
