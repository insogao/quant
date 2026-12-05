"""L7 NNOPT Track M (`I046`) runner:
1. `--controls-only`: GPU profiling gate (`Monitor` GPU >= 70%, VRAM <= 3 GiB, bf16 vs fp32) +
   Fold-2025 controls (**PC-1**, **NegCtrl-shuffle**, **NegCtrl-swap**) for EVERY cell in the
   3×3 grid `{58k, 250k, 1M} × {10x, 3x, 1x}`. Any failing cell is excluded (zero fix-and-retry).
2. `--real-folds`: Runs all passing cells + `LGBM-owngroup` + original `MF-owngroup` (`58k, 1x`)
   across `PREREG_v3` folds (`2023/2024/2025` -> val `2022/2023/2024`), selects the single best
   passing cell STRICTLY on Fold 2023 (val `2022`) ONLY, and trains a 5-seed ensemble of that cell.
   Primary comparison: `MF-owngroup(best_5seed) - LGBM-owngroup`, paired daily per-tau RankIC,
   HAC6, TOST `±0.003`, plus comparison vs original `MF-owngroup`, `Q3-Q5`, 3 lenses, and per year.
3. `--eval-report`: Descriptive daily V4 net translation + writes `l7/nnopt/track_m/REPORT.md`
   and logs to `attempts.jsonl` and `ideas/experiments.csv`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import argparse
import datetime as dt
import gc
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import prepare_market, run_preset
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import Monitor, check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import DEFAULT_LAGS, hac_stats, tost_conclusion
from research_reframe.l7.mf.controls import (
    PC1_STRENGTHS,
    SEEDS_CTRL,
    _rank_gauss_by_dtau,
    _shuffle_within_dtau,
)
from research_reframe.l7.mf.data_build import TAU_LABELS
from research_reframe.l7.mf.dataset import (
    compute_per_dtau_rank_ic,
    daily_mean_ic_from_dtau,
    load_mf_group_tables,
    load_mf_years_concat,
    make_other_day_swap_map,
    paired_daily_tau_ic_stats,
    standardize_group_tables_on_train,
)
from research_reframe.l7.mf.models import PCA_DIM, GPUGroupTable
from research_reframe.l7.mf.run_mf import FOLDS_MF, MAX_TRAIN_ROWS_SUB, _build_lgbm_features
from research_reframe.l7.nnopt.track_m.models import (
    CAP_NAMES,
    GRID_CELLS,
    WD_SPECS,
    GPUPackedFold,
    TrackMMFNet,
    cell_id,
    make_other_day_row_swap_perm,
    predict_gpu_chunked_cpu,
    predict_gpu_packed,
    train_one_epoch_gpu_packed,
)

TRACK_M_DIR = Path(__file__).resolve().parent
PREREG_PATH = TRACK_M_DIR / "PREREG.md"
RESULTS_DIR = TRACK_M_DIR / "results"
PRED_DIR = RESULTS_DIR / "predictions"
CONTROLS_PATH = RESULTS_DIR / "controls_summary.json"
REAL_FOLDS_PATH = RESULTS_DIR / "real_folds_summary.json"
FINAL_SUMMARY_PATH = RESULTS_DIR / "track_m_summary.json"
REPORT_PATH = TRACK_M_DIR / "REPORT.md"

TRIAL_FAMILY = "l7_nnopt_track_m"
IDEA_ID = "I046"
TOST_BOUND: float = 0.003
SEEDS_3: tuple[int, ...] = (42, 43, 44)
SEEDS_EXTRA_2: tuple[int, ...] = (45, 46)
SEEDS_5: tuple[int, ...] = (42, 43, 44, 45, 46)
TRACK_M_LGBM_N_JOBS: int = 6
BASE_WD: float = 1e-3
BASE_LR: float = 1e-3
BATCH_SIZE: int = 8192


def wait_for_gpu_free(max_wait_s: int = 600) -> None:
    """Wait cleanly if another python process is currently using the GPU."""
    cmd = shutil.which("nvidia-smi")
    if not cmd:
        return
    my_pid = os.getpid()
    t0 = time.perf_counter()
    while True:
        out = subprocess.run(
            [cmd, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        other_py = []
        for line in out.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and "python" in parts[1].lower():
                try:
                    pid = int(parts[0])
                except ValueError:
                    pid = -1
                if pid != my_pid:
                    other_py.append(line.strip())
        if not other_py:
            return
        if time.perf_counter() - t0 > max_wait_s:
            raise RuntimeError(f"GPU still busy with another Python process after {max_wait_s}s: {other_py}")
        print(f"[Track M GPU Wait] Waiting 15s for competing Python GPU process: {other_py}", flush=True)
        time.sleep(15)


def next_free_csv_id(path: Path, prefix: str) -> str:
    """Read `path` and return the next unused `{prefix}{NNN}` identifier."""
    max_num = 0
    if path.exists():
        text = path.read_text(encoding="utf-8-sig")
        pat = re.compile(rf"^{re.escape(prefix)}(\d+),")
        for line in text.splitlines():
            m = pat.match(line.strip())
            if m:
                max_num = max(max_num, int(m.group(1)))
    return f"{prefix}{max_num + 1:03d}"


def _fit_and_eval_packed(
    rung: str,
    cap_name: str,
    cross_wd_mult: float,
    tr_packed: GPUPackedFold,
    tr_idx_gpu: torch.Tensor,
    iv_idx_gpu: torch.Tensor,
    iv_dtau_np: np.ndarray,
    iv_y_np: np.ndarray,
    va_arrays: dict[str, np.ndarray],
    va_idx_np: np.ndarray,
    gpu_tbl: GPUGroupTable,
    *,
    seeds: tuple[int, ...] = SEEDS_3,
    max_epochs: int = 10,
    patience: int = 2,
    lr: float = BASE_LR,
    base_wd: float = BASE_WD,
    batch_size: int = BATCH_SIZE,
    swap_f_cl_tr_gpu: torch.Tensor | None = None,
    swap_f_cl_va_np: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Train `len(seeds)` `TrackMMFNet` models on GPU-resident `tr_packed` with inner-val early stopping."""
    device = gpu_tbl.device
    seed_preds: list[np.ndarray] = []
    best_epochs: list[int] = []
    cross_norms: list[float] = []
    trunk_norms: list[float] = []

    for seed in seeds:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 1000)

        model = TrackMMFNet(rung, cap_name).to(device)
        opt = torch.optim.AdamW(model.param_groups(base_wd=base_wd, cross_wd_mult=cross_wd_mult), lr=lr)

        best_iv_ic = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        best_ep = 1
        no_imp = 0

        for ep in range(1, max_epochs + 1):
            train_one_epoch_gpu_packed(
                model,
                opt,
                tr_packed,
                tr_idx_gpu,
                gpu_tbl,
                batch_size=batch_size,
                use_bf16=True,
                generator=gen,
                swap_f_cl_perm_gpu=swap_f_cl_tr_gpu,
            )
            iv_p = predict_gpu_packed(
                model,
                tr_packed,
                iv_idx_gpu,
                gpu_tbl,
                use_bf16=True,
                swap_f_cl_perm_gpu=swap_f_cl_tr_gpu,
            )
            iv_ic_df = compute_per_dtau_rank_ic(iv_dtau_np, iv_p, iv_y_np)
            iv_ic = float(iv_ic_df["ic"].mean()) if len(iv_ic_df) else 0.0
            if iv_ic > best_iv_ic + 1e-5:
                best_iv_ic = iv_ic
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        if model.cross_in is not None:
            cross_norms.append(float(model.cross_in.weight.detach().float().norm().item()))
            trunk_norms.append(float(model.trunk_in.weight.detach().float().norm().item()))

        p_va = predict_gpu_chunked_cpu(
            model,
            va_arrays,
            va_idx_np,
            gpu_tbl,
            use_bf16=True,
            swap_f_cl_perm=swap_f_cl_va_np,
        )
        seed_preds.append(p_va)
        best_epochs.append(best_ep)
        del model, opt, best_state

    ens_pred = np.mean(np.vstack(seed_preds), axis=0).astype(np.float32)
    return ens_pred, seed_preds, {
        "mean_best_epoch": float(np.mean(best_epochs)),
        "mean_cross_in_norm": float(np.mean(cross_norms)) if cross_norms else 0.0,
        "mean_trunk_in_norm": float(np.mean(trunk_norms)) if trunk_norms else 0.0,
    }


def _fit_lgbm_owngroup(
    tr_arrays: dict[str, np.ndarray],
    tr_idx: np.ndarray,
    iv_idx: np.ndarray,
    va_arrays: dict[str, np.ndarray],
    va_idx: np.ndarray,
    G_mkt: np.ndarray,
    G_sw: np.ndarray,
    *,
    seeds: tuple[int, ...] = SEEDS_3,
) -> np.ndarray:
    """Exact `l7/mf/run_mf.py` `LGBM-owngroup` baseline with `n_jobs = 6`."""
    X_tr = _build_lgbm_features(tr_arrays, tr_idx, G_mkt, G_sw, include_owngroup=True)
    y_tr = tr_arrays["y_rg"][tr_idx].astype(np.float32)
    X_iv = _build_lgbm_features(tr_arrays, iv_idx, G_mkt, G_sw, include_owngroup=True)
    y_iv = tr_arrays["y_rg"][iv_idx].astype(np.float32)
    X_va = _build_lgbm_features(va_arrays, va_idx, G_mkt, G_sw, include_owngroup=True)

    preds = []
    for seed in seeds:
        m = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=10.0,
            max_bin=63,
            verbosity=-1,
            n_jobs=TRACK_M_LGBM_N_JOBS,
            random_state=seed,
            deterministic=True,
            force_col_wise=True,
        )
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_iv, y_iv)],
            eval_metric="l2",
            callbacks=[early_stopping(25, first_metric_only=True, verbose=False), log_evaluation(0)],
        )
        preds.append(m.predict(X_va).astype(np.float32))
        del m
    del X_tr, X_iv, X_va
    gc.collect()
    return np.mean(np.vstack(preds), axis=0).astype(np.float32)


def run_controls_fold2025() -> dict[str, Any]:
    """Run GPU profiling gate + Fold-2025 controls (PC-1, NegCtrl-shuffle, NegCtrl-swap) for all 9 cells."""
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    wait_for_gpu_free()
    assert torch.cuda.is_available(), "CUDA GPU required for Track M"
    device = torch.device("cuda")
    print(
        f"[Track M Controls — Fold 2025] PREREG sha256={prereg_sha[:16]}... GPU={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    gt = load_mf_group_tables()
    dtau_year = gt["dtau_year"]
    dtau_day_idx = gt["dtau_day_idx"]
    dtau_tau_idx = gt["dtau_tau_idx"]
    dtau_dates = gt["dtau_dates"]
    train_dtau_mask = np.isin(dtau_year, (2020, 2021, 2022, 2023))

    G_mkt_s, G_sw_s, _ = standardize_group_tables_on_train(
        gt["G_mkt"], gt["G_sw"], gt["G_placebo"], train_dtau_mask
    )
    G_pca_zero = np.zeros((len(G_mkt_s), PCA_DIM), dtype=np.float32)
    gpu_tbl = GPUGroupTable(G_mkt_s, G_sw_s, G_pca_zero, device)

    tr_all = load_mf_years_concat(
        (2020, 2021, 2022, 2023), only_tradeable=True, max_rows=3_500_000, subsample_seed=2026120425
    )
    va_all = load_mf_years_concat((2024,), only_tradeable=True, max_rows=None)

    tr_days = tr_all["dtau_idx"] // 6
    tr_yrs = dtau_year[tr_all["dtau_idx"]]
    iv_start = int(tr_days[tr_yrs == 2023].min())
    tr_idx = np.flatnonzero(tr_days <= iv_start - 2)  # 1-day purge
    iv_idx = np.flatnonzero(tr_days >= iv_start)
    va_idx = np.arange(len(va_all["y_rg"]), dtype=np.int64)

    tr_packed = GPUPackedFold(tr_all, device, include_y=True)
    tr_idx_gpu = torch.from_numpy(tr_idx.astype(np.int64)).to(device)
    iv_idx_gpu = torch.from_numpy(iv_idx.astype(np.int64)).to(device)
    iv_dtau_np = tr_all["dtau_idx"][iv_idx]

    # Parameter audit across all capacities
    param_audit: dict[str, Any] = {}
    for cap in CAP_NAMES:
        param_audit[cap] = {}
        for r in ("MF-own", "MF-lat", "MF-owngroup"):
            m = TrackMMFNet(r, cap)
            param_audit[cap][r] = {
                "width": m.hidden_width,
                "total_params": m.total_param_count(),
                "cross_branch_params": m.cross_branch_param_count(),
            }
    print(f"[Track M] Param audit: {json.dumps(param_audit)}", flush=True)

    # ------------------------------------------------------------------
    # Gate 0: GPU Profiling (`Monitor` GPU >= 70%) & bf16 Precision Gate
    # ------------------------------------------------------------------
    print("\n[Track M Gate 0] Running Monitor GPU>=70% & bf16 precision gate on 1M model...", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    m_prof = TrackMMFNet("MF-owngroup", "1M").to(device)
    opt_p = torch.optim.AdamW(m_prof.param_groups(base_wd=BASE_WD, cross_wd_mult=1.0), lr=BASE_LR)
    gen_p = torch.Generator(device=device)
    gen_p.manual_seed(1042)
    # Warmup 1 epoch before Monitor so CUDA graphs/kernels/clocks reach steady state
    _ = train_one_epoch_gpu_packed(m_prof, opt_p, tr_packed, tr_idx_gpu, gpu_tbl, batch_size=BATCH_SIZE, use_bf16=True, generator=gen_p)

    with Monitor() as mon:
        prof_eps = []
        for _ in range(5):
            prof_eps.append(
                train_one_epoch_gpu_packed(
                    m_prof, opt_p, tr_packed, tr_idx_gpu, gpu_tbl, batch_size=BATCH_SIZE, use_bf16=True, generator=gen_p
                )
            )
    mon_res = mon.result()
    mean_sps_1m = float(np.mean([e["samples_per_sec"] for e in prof_eps]))
    p_bf16 = predict_gpu_chunked_cpu(m_prof, va_all, va_idx, gpu_tbl, use_bf16=True)
    p_fp32 = predict_gpu_chunked_cpu(m_prof, va_all, va_idx, gpu_tbl, use_bf16=False)
    ic_bf16 = float(daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_bf16, va_all["y_rg"]), dtau_dates)["ic"].mean())
    ic_fp32 = float(daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_fp32, va_all["y_rg"]), dtau_dates)["ic"].mean())
    ic_diff_prec = abs(ic_bf16 - ic_fp32)
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (2**30))
    mem_gate = check_memory_headroom("track_m_gpu_gate")
    mean_gpu_util = float(mon_res["mean_gpu_utilization"] or 0.0)

    # Also measure 58k and 250k throughput for audit
    cap_sps: dict[str, float] = {"1M": mean_sps_1m}
    for cap_t in ("58k", "250k"):
        mt = TrackMMFNet("MF-owngroup", cap_t).to(device)
        ot = torch.optim.AdamW(mt.param_groups(base_wd=BASE_WD, cross_wd_mult=1.0), lr=BASE_LR)
        ep_t = train_one_epoch_gpu_packed(mt, ot, tr_packed, tr_idx_gpu, gpu_tbl, batch_size=BATCH_SIZE, use_bf16=True)
        cap_sps[cap_t] = float(ep_t["samples_per_sec"])
        del mt, ot

    gpu_gate_passed = bool(
        ic_diff_prec < 1e-3
        and peak_vram_gib <= 3.0
        and mean_gpu_util >= 70.0
        and np.isfinite(prof_eps[-1]["mean_loss"])
    )
    gpu_gate = {
        "passed": gpu_gate_passed,
        "device": torch.cuda.get_device_name(0),
        "mean_gpu_utilization_pct": mean_gpu_util,
        "monitor_samples": mon_res["monitor_samples"],
        "samples_per_sec_by_cap": cap_sps,
        "ic_bf16": ic_bf16,
        "ic_fp32": ic_fp32,
        "abs_ic_diff": ic_diff_prec,
        "peak_vram_gib": peak_vram_gib,
        "rss_gib": mem_gate["tree_rss_gib"],
        "gpu_state_summary": mon_res["gpu_state_summary"],
    }
    print(
        f"  [GPU Gate] {'PASS' if gpu_gate_passed else 'FAIL'}: util={mean_gpu_util:.1f}% (>=70%), "
        f"1M={mean_sps_1m:,.0f} rows/s, 250k={cap_sps['250k']:,.0f}, 58k={cap_sps['58k']:,.0f}, "
        f"|dIC|={ic_diff_prec:.6f}, VRAM={peak_vram_gib:.2f} GiB (<=3.0), RSS={mem_gate['tree_rss_gib']:.2f} GiB",
        flush=True,
    )
    del m_prof, opt_p
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Control 1: PC-1 (Planted orthogonalised own-group leader signal)
    # ------------------------------------------------------------------
    print("\n[Track M Control 1] Running PC-1 (4 strengths) across all 9 cells on Fold 2025...", flush=True)

    def _build_orth_leader_signal(arrs: dict[str, np.ndarray]) -> np.ndarray:
        dt_i = arrs["dtau_idx"]
        sw_i = arrs["sw_idx"]
        g_own = G_sw_s[dt_i, sw_i]
        raw_ldr = (g_own[:, 0] - g_own[:, 4]) + 0.7 * (g_own[:, 1] - g_own[:, 5])
        foll = (arrs["is_sw_leader"] == 0) & (arrs["liq_q"] <= 2)
        sig = np.where(foll, raw_ldr, 0.0).astype(np.float64)
        X_orth = np.hstack([arrs["f_own"].astype(np.float64), G_mkt_s[dt_i].astype(np.float64), np.ones((len(sig), 1))])
        coef, *_ = np.linalg.lstsq(X_orth, sig, rcond=None)
        sig_orth = sig - X_orth @ coef
        return (sig_orth / max(float(np.std(sig_orth)), 1e-8)).astype(np.float32)

    tr_sig_orth = _build_orth_leader_signal(tr_all)
    va_sig_orth = _build_orth_leader_signal(va_all)
    tr_base_noise = _shuffle_within_dtau(tr_all["dtau_idx"], tr_all["y_rg"], seed=2026120451)
    va_base_noise = _shuffle_within_dtau(va_all["dtau_idx"], va_all["y_rg"], seed=2026120452)

    pc1_by_cell: dict[str, list[dict[str, Any]]] = {cell_id(c, w): [] for c, w, _ in GRID_CELLS}
    for s_val in PC1_STRENGTHS:
        ts = time.perf_counter()
        tr_y_syn = _rank_gauss_by_dtau(tr_all["dtau_idx"], tr_base_noise + s_val * tr_sig_orth)
        va_y_syn = _rank_gauss_by_dtau(va_all["dtau_idx"], va_base_noise + s_val * va_sig_orth)
        tr_packed.set_y(tr_y_syn)
        iv_y_syn = tr_y_syn[iv_idx]

        # Fit MF-own baseline once per capacity
        d_own_by_cap: dict[str, pl.DataFrame] = {}
        for cap in CAP_NAMES:
            p_own, _, _ = _fit_and_eval_packed(
                "MF-own", cap, 1.0, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_syn,
                va_all, va_idx, gpu_tbl, seeds=SEEDS_CTRL, max_epochs=8, patience=2,
            )
            d_own_by_cap[cap] = daily_mean_ic_from_dtau(
                compute_per_dtau_rank_ic(va_all["dtau_idx"], p_own, va_y_syn), dtau_dates
            )

        # Fit MF-owngroup for all 9 cells
        for cap, wd_lbl, wd_mult in GRID_CELLS:
            cid = cell_id(cap, wd_lbl)
            p_og, _, _ = _fit_and_eval_packed(
                "MF-owngroup", cap, wd_mult, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_syn,
                va_all, va_idx, gpu_tbl, seeds=SEEDS_CTRL, max_epochs=8, patience=2,
            )
            d_og = daily_mean_ic_from_dtau(
                compute_per_dtau_rank_ic(va_all["dtau_idx"], p_og, va_y_syn), dtau_dates
            )
            cmp = paired_daily_tau_ic_stats(d_og, d_own_by_cap[cap], eq_bound=TOST_BOUND)
            pc1_by_cell[cid].append(
                {
                    "strength": float(s_val),
                    "ic_own": float(d_own_by_cap[cap]["ic"].mean()),
                    "ic_owngroup": float(d_og["ic"].mean()),
                    "delta": float(cmp["delta"]),
                    "se": float(cmp["se"]),
                    "hac_t": float(cmp["hac_t"]),
                    "p_two": float(cmp["p_two_sided"]),
                }
            )
        print(
            f"  [PC-1 s={s_val:.2f}] done in {time.perf_counter()-ts:.1f}s | "
            + ", ".join(f"{cid}:t={pc1_by_cell[cid][-1]['hac_t']:+.1f}" for cid in pc1_by_cell),
            flush=True,
        )

    del tr_sig_orth, va_sig_orth, tr_base_noise, va_base_noise
    gc.collect()

    # ------------------------------------------------------------------
    # Control 2: NegCtrl-shuffle (3 seeds, independent within-tau shuffles)
    # ------------------------------------------------------------------
    print("\n[Track M Control 2] Running NegCtrl-shuffle across all 9 cells on Fold 2025...", flush=True)
    shuf_own_dfs: dict[str, list[pl.DataFrame]] = {c: [] for c in CAP_NAMES}
    shuf_lat_dfs: dict[str, list[pl.DataFrame]] = {c: [] for c in CAP_NAMES}
    shuf_cell_dfs: dict[str, list[pl.DataFrame]] = {cell_id(c, w): [] for c, w, _ in GRID_CELLS}

    for s_i, seed in enumerate(SEEDS_CTRL):
        ts = time.perf_counter()
        tr_y_sh = _shuffle_within_dtau(tr_all["dtau_idx"], tr_all["y_rg"], seed=2026120800 + s_i * 31)
        va_y_sh = _shuffle_within_dtau(va_all["dtau_idx"], va_all["y_rg"], seed=2026120900 + s_i * 31)
        tr_packed.set_y(tr_y_sh)
        iv_y_sh = tr_y_sh[iv_idx]

        for cap in CAP_NAMES:
            for r_base, store in (("MF-own", shuf_own_dfs), ("MF-lat", shuf_lat_dfs)):
                p_b, _, _ = _fit_and_eval_packed(
                    r_base, cap, 1.0, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_sh,
                    va_all, va_idx, gpu_tbl, seeds=(seed,), max_epochs=6, patience=2,
                )
                store[cap].append(
                    daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_b, va_y_sh), dtau_dates)
                )

        for cap, wd_lbl, wd_mult in GRID_CELLS:
            cid = cell_id(cap, wd_lbl)
            p_c, _, _ = _fit_and_eval_packed(
                "MF-owngroup", cap, wd_mult, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_sh,
                va_all, va_idx, gpu_tbl, seeds=(seed,), max_epochs=6, patience=2,
            )
            shuf_cell_dfs[cid].append(
                daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_c, va_y_sh), dtau_dates)
            )
        print(f"  [NegCtrl-shuffle seed={seed}] done in {time.perf_counter()-ts:.1f}s", flush=True)

    def _pool_seed_daily(dfs: list[pl.DataFrame]) -> tuple[pl.DataFrame, dict[str, Any]]:
        avg_ic = np.vstack([df["ic"].to_numpy() for df in dfs]).mean(axis=0)
        hs = hac_stats(avg_ic, lags=DEFAULT_LAGS)
        pooled = dfs[0].with_columns(pl.Series("ic", avg_ic))
        return pooled, {
            "mean_ic": float(hs["mean"]),
            "se": float(hs["se"]),
            "hac_t": float(hs["t"]),
            "passed": bool(abs(hs["t"]) < 2.0),
        }

    shuf_base_audit: dict[str, dict[str, Any]] = {}
    shuf_own_pooled: dict[str, pl.DataFrame] = {}
    shuf_lat_pooled: dict[str, pl.DataFrame] = {}
    for cap in CAP_NAMES:
        shuf_own_pooled[cap], own_st = _pool_seed_daily(shuf_own_dfs[cap])
        shuf_lat_pooled[cap], lat_st = _pool_seed_daily(shuf_lat_dfs[cap])
        shuf_base_audit[cap] = {"MF-own": own_st, "MF-lat": lat_st}

    shuf_cell_audit: dict[str, dict[str, Any]] = {}
    for cap, wd_lbl, _ in GRID_CELLS:
        cid = cell_id(cap, wd_lbl)
        pooled_c, abs_st = _pool_seed_daily(shuf_cell_dfs[cid])
        cmp_own = paired_daily_tau_ic_stats(pooled_c, shuf_own_pooled[cap], eq_bound=TOST_BOUND)
        cmp_lat = paired_daily_tau_ic_stats(pooled_c, shuf_lat_pooled[cap], eq_bound=TOST_BOUND)
        ok_own = bool(abs(cmp_own["hac_t"]) < 2.0)
        ok_lat = bool(abs(cmp_lat["hac_t"]) < 2.0)
        ok_all = bool(abs_st["passed"] and ok_own and ok_lat)
        shuf_cell_audit[cid] = {
            "abs": abs_st,
            "vs_own": {"delta": float(cmp_own["delta"]), "se": float(cmp_own["se"]), "hac_t": float(cmp_own["hac_t"]), "passed": ok_own},
            "vs_lat": {"delta": float(cmp_lat["delta"]), "se": float(cmp_lat["se"]), "hac_t": float(cmp_lat["hac_t"]), "passed": ok_lat},
            "passed": ok_all,
        }
        print(
            f"  [NegCtrl-shuffle {cid:8s}] abs_t={abs_st['hac_t']:+.2f}, vs_own_t={cmp_own['hac_t']:+.2f}, "
            f"vs_lat_t={cmp_lat['hac_t']:+.2f} -> {'PASS' if ok_all else 'FAIL'}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Control 3: NegCtrl-swap (swapped G_sw + swapped f_cl, real x_lat & y_rg)
    # ------------------------------------------------------------------
    print("\n[Track M Control 3] Running NegCtrl-swap across all 9 cells on Fold 2025...", flush=True)
    tr_packed.set_y(tr_all["y_rg"])
    iv_y_real = tr_all["y_rg"][iv_idx]

    swap_map = make_other_day_swap_map(dtau_day_idx, dtau_tau_idx, seed=2026120950)
    gpu_tbl_swap = GPUGroupTable(G_mkt_s, G_sw_s[swap_map], G_pca_zero, device)
    tr_fcl_perm_np = make_other_day_row_swap_perm(tr_all["dtau_idx"], dtau_day_idx, dtau_tau_idx, seed=2026120951)
    va_fcl_perm_np = make_other_day_row_swap_perm(va_all["dtau_idx"], dtau_day_idx, dtau_tau_idx, seed=2026120952)
    tr_fcl_perm_gpu = torch.from_numpy(tr_fcl_perm_np).to(device)

    d_lat_real_by_cap: dict[str, pl.DataFrame] = {}
    for cap in CAP_NAMES:
        p_lat_r, _, _ = _fit_and_eval_packed(
            "MF-lat", cap, 1.0, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_real,
            va_all, va_idx, gpu_tbl, seeds=SEEDS_CTRL, max_epochs=8, patience=2,
        )
        d_lat_real_by_cap[cap] = daily_mean_ic_from_dtau(
            compute_per_dtau_rank_ic(va_all["dtau_idx"], p_lat_r, va_all["y_rg"]), dtau_dates
        )

    swap_cell_audit: dict[str, dict[str, Any]] = {}
    for cap, wd_lbl, wd_mult in GRID_CELLS:
        cid = cell_id(cap, wd_lbl)
        p_sw, _, sw_meta = _fit_and_eval_packed(
            "MF-owngroup", cap, wd_mult, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_real,
            va_all, va_idx, gpu_tbl_swap, seeds=SEEDS_CTRL, max_epochs=8, patience=2,
            swap_f_cl_tr_gpu=tr_fcl_perm_gpu, swap_f_cl_va_np=va_fcl_perm_np,
        )
        d_sw = daily_mean_ic_from_dtau(
            compute_per_dtau_rank_ic(va_all["dtau_idx"], p_sw, va_all["y_rg"]), dtau_dates
        )
        cmp_sw = paired_daily_tau_ic_stats(d_sw, d_lat_real_by_cap[cap], eq_bound=TOST_BOUND)
        ok_sw = bool(abs(cmp_sw["hac_t"]) < 2.0)
        swap_cell_audit[cid] = {
            "ic_lat": float(d_lat_real_by_cap[cap]["ic"].mean()),
            "ic_owngroup_swapped": float(d_sw["ic"].mean()),
            "delta": float(cmp_sw["delta"]),
            "se": float(cmp_sw["se"]),
            "hac_t": float(cmp_sw["hac_t"]),
            "p_two": float(cmp_sw["p_two_sided"]),
            "mean_cross_in_norm": sw_meta["mean_cross_in_norm"],
            "mean_trunk_in_norm": sw_meta["mean_trunk_in_norm"],
            "passed": ok_sw,
        }
        print(
            f"  [NegCtrl-swap {cid:8s}] lat={swap_cell_audit[cid]['ic_lat']:+.5f}, "
            f"og_swap={swap_cell_audit[cid]['ic_owngroup_swapped']:+.5f} "
            f"(Delta={cmp_sw['delta']:+.5f}, SE={cmp_sw['se']:.5f}, t={cmp_sw['hac_t']:+.2f}, "
            f"||W_cross||={sw_meta['mean_cross_in_norm']:.2f}) -> {'PASS' if ok_sw else 'FAIL'}",
            flush=True,
        )

    # Combine per-cell pass/fail verdicts (strict exclusion: ALL 3 controls must pass!)
    cell_matrix: dict[str, dict[str, Any]] = {}
    passing_cells: list[str] = []
    excluded_cells: list[str] = []

    for cap, wd_lbl, wd_mult in GRID_CELLS:
        cid = cell_id(cap, wd_lbl)
        pc1_rows = pc1_by_cell[cid]
        pc1_ok = bool(pc1_rows[-1]["hac_t"] > 3.0 and pc1_rows[-2]["hac_t"] > 3.0)
        shuf_ok = bool(shuf_cell_audit[cid]["passed"])
        swap_ok = bool(swap_cell_audit[cid]["passed"])
        cell_pass = bool(gpu_gate_passed and pc1_ok and shuf_ok and swap_ok)
        reasons = []
        if not pc1_ok:
            reasons.append("PC-1")
        if not shuf_ok:
            reasons.append("NegCtrl-shuffle")
        if not swap_ok:
            reasons.append("NegCtrl-swap")
        cell_matrix[cid] = {
            "cap": cap,
            "wd_lbl": wd_lbl,
            "wd_mult": wd_mult,
            "total_params": param_audit[cap]["MF-owngroup"]["total_params"],
            "cross_branch_params": param_audit[cap]["MF-owngroup"]["cross_branch_params"],
            "pc1_passed": pc1_ok,
            "pc1_curve": pc1_rows,
            "negctrl_shuffle_passed": shuf_ok,
            "negctrl_shuffle": shuf_cell_audit[cid],
            "negctrl_swap_passed": swap_ok,
            "negctrl_swap": swap_cell_audit[cid],
            "all_passed": cell_pass,
            "failed_controls": reasons,
        }
        if cell_pass:
            passing_cells.append(cid)
        else:
            excluded_cells.append(cid)

    summary = {
        "stage": "controls_fold_2025",
        "fold": 2025,
        "prereg_sha256": prereg_sha,
        "gpu_gate": gpu_gate,
        "param_audit": param_audit,
        "negctrl_shuffle_baselines": shuf_base_audit,
        "cell_matrix": cell_matrix,
        "passing_cells": passing_cells,
        "excluded_cells": excluded_cells,
        "n_passing": len(passing_cells),
        "n_total": len(GRID_CELLS),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    CONTROLS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Log to attempts.jsonl
    # Total fits in controls: PC1 (4*(3+9)*3=144) + Shuf (3*(6+9)=45) + Swap ((3+9)*3=36) = 225 fits
    log_attempt(
        TRIAL_FAMILY,
        {
            "stage": "fold2025_controls",
            "prereg_sha256": prereg_sha,
            "gpu_gate_passed": gpu_gate_passed,
            "mean_gpu_util_pct": mean_gpu_util,
            "peak_vram_gib": round(peak_vram_gib, 3),
            "passing_cells": passing_cells,
            "excluded_cells": excluded_cells,
            "elapsed_s": round(summary["elapsed_seconds"], 1),
        },
        idea_id=IDEA_ID,
        fits=225,
    )

    print(
        f"\n[Track M Controls DONE] {len(passing_cells)}/{len(GRID_CELLS)} PASSING: {passing_cells} | "
        f"EXCLUDED: {excluded_cells} ({summary['elapsed_seconds']:.1f}s)",
        flush=True,
    )
    del tr_packed, tr_all, va_all, gpu_tbl, gpu_tbl_swap, tr_fcl_perm_gpu
    torch.cuda.empty_cache()
    gc.collect()
    return summary


def _compare_pair_all_lenses(
    da_full: pl.DataFrame,
    db_full: pl.DataFrame,
    da_eb: pl.DataFrame,
    db_eb: pl.DataFrame,
    *,
    eq_bound: float = TOST_BOUND,
) -> dict[str, Any]:
    ex_m = ~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END)))
    c_full = paired_daily_tau_ic_stats(da_full, db_full, eq_bound=eq_bound)
    c_eb = paired_daily_tau_ic_stats(da_eb, db_eb, eq_bound=eq_bound)
    c_ex = paired_daily_tau_ic_stats(da_full.filter(ex_m), db_full.filter(ex_m), eq_bound=eq_bound)
    c_2324 = paired_daily_tau_ic_stats(
        da_full.filter(pl.col("year").is_in([2023, 2024])),
        db_full.filter(pl.col("year").is_in([2023, 2024])),
        eq_bound=eq_bound,
    )
    c_2324_eb = paired_daily_tau_ic_stats(
        da_eb.filter(pl.col("year").is_in([2023, 2024])),
        db_eb.filter(pl.col("year").is_in([2023, 2024])),
        eq_bound=eq_bound,
    )
    c_2324_ex = paired_daily_tau_ic_stats(
        da_full.filter(pl.col("year").is_in([2023, 2024]) & ex_m),
        db_full.filter(pl.col("year").is_in([2023, 2024]) & ex_m),
        eq_bound=eq_bound,
    )
    by_yr = {}
    for y in (2022, 2023, 2024):
        by_yr[str(y)] = paired_daily_tau_ic_stats(
            da_full.filter(pl.col("year") == y), db_full.filter(pl.col("year") == y), eq_bound=eq_bound
        )
    return {
        "mean_a": float(da_full["ic"].mean()),
        "mean_b": float(db_full["ic"].mean()),
        "full": {
            **c_full,
            "tost_conclusion": tost_conclusion(
                c_full["delta"], c_full["p_two_sided"], c_full["tost_p"], alpha=0.05, eq_bound=eq_bound
            ),
        },
        "ex_bse": {
            **c_eb,
            "tost_conclusion": tost_conclusion(
                c_eb["delta"], c_eb["p_two_sided"], c_eb["tost_p"], alpha=0.05, eq_bound=eq_bound
            ),
        },
        "ex_ep": {
            **c_ex,
            "tost_conclusion": tost_conclusion(
                c_ex["delta"], c_ex["p_two_sided"], c_ex["tost_p"], alpha=0.05, eq_bound=eq_bound
            ),
        },
        "post_sel_2023_2024": {
            "mean_a": float(da_full.filter(pl.col("year").is_in([2023, 2024]))["ic"].mean()),
            "mean_b": float(db_full.filter(pl.col("year").is_in([2023, 2024]))["ic"].mean()),
            **c_2324,
            "tost_conclusion": tost_conclusion(
                c_2324["delta"], c_2324["p_two_sided"], c_2324["tost_p"], alpha=0.05, eq_bound=eq_bound
            ),
            "ex_bse": c_2324_eb,
            "ex_ep": c_2324_ex,
        },
        "by_year": by_yr,
    }


def run_real_folds() -> dict[str, Any]:
    """Run real folds (`2023/2024/2025`) on control-passing cells + 5-seed ensemble of Fold-2023 winner."""
    t0 = time.perf_counter()
    assert PREREG_PATH.exists() and CONTROLS_PATH.exists(), "Run --controls-only first!"
    prereg_sha = sha256_file(PREREG_PATH)
    ctrl = json.loads(CONTROLS_PATH.read_text(encoding="utf-8"))
    assert ctrl["gpu_gate"]["passed"] is True, "GPU profiling gate did not pass!"

    passing_cells: list[str] = list(ctrl["passing_cells"])
    excluded_cells: list[str] = list(ctrl["excluded_cells"])

    if len(passing_cells) == 0:
        out = {
            "prereg_sha256": prereg_sha,
            "verdict": "ALL_CELLS_FAILED_CONTROLS",
            "passing_cells": [],
            "excluded_cells": excluded_cells,
            "best_cell": None,
            "elapsed_seconds": time.perf_counter() - t0,
        }
        REAL_FOLDS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("[Track M Real Folds] 0 passing cells -> ALL_CELLS_FAILED_CONTROLS. Stopping.", flush=True)
        return out

    wait_for_gpu_free()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    cell_spec_map = {cell_id(cap, wd_lbl): (cap, wd_lbl, wd_mult) for cap, wd_lbl, wd_mult in GRID_CELLS}
    orig_ref_key = "58k_1x"  # Exact architectural equivalent to original l7/mf MF-owngroup
    run_nn_keys: list[str] = list(passing_cells)
    orig_was_excluded = orig_ref_key not in passing_cells
    if orig_was_excluded:
        run_nn_keys.append(orig_ref_key)  # Evaluated strictly as reference baseline, NOT eligible for selection

    tracked_models: list[str] = [*run_nn_keys, "best_5seed", "LGBM-owngroup"]
    print(
        f"[Track M Real Folds] Passing cells ({len(passing_cells)}): {passing_cells} | "
        f"Excluded ({len(excluded_cells)}): {excluded_cells}",
        flush=True,
    )

    gt = load_mf_group_tables()
    meta = gt["meta"]
    symbols = meta["symbols"]
    dates_str = meta["dates"]
    dtau_year = gt["dtau_year"]
    dtau_dates = gt["dtau_dates"]

    daily_ic_parts: dict[str, list[pl.DataFrame]] = {m: [] for m in tracked_models}
    daily_ic_eb_parts: dict[str, list[pl.DataFrame]] = {m: [] for m in tracked_models}
    by_liqq_parts: dict[tuple[str, int], list[pl.DataFrame]] = {(m, q): [] for m in tracked_models for q in range(5)}
    by_q35_parts: dict[str, list[pl.DataFrame]] = {m: [] for m in tracked_models}
    by_tau_parts: dict[tuple[str, int], list[pl.DataFrame]] = {(m, ti): [] for m in tracked_models for ti in range(6)}
    by_ldr_parts: dict[tuple[str, str], list[pl.DataFrame]] = {
        (m, d): [] for m in tracked_models for d in ("ldr_up", "ldr_down")
    }

    daily_trans_frames: list[pl.DataFrame] = []
    fold_audit: list[dict[str, Any]] = []
    best_cell: str | None = None
    fold2023_selection_table: dict[str, float] = {}
    total_fits = 0

    for fold_year, tr_years, val_year in FOLDS_MF:
        tf = time.perf_counter()
        print(f"\n[Track M Fold {fold_year}] train={tr_years} -> val={val_year}", flush=True)
        train_dtau_mask = np.isin(dtau_year, tr_years)
        G_mkt_s, G_sw_s, _ = standardize_group_tables_on_train(
            gt["G_mkt"], gt["G_sw"], gt["G_placebo"], train_dtau_mask
        )
        G_pca_zero = np.zeros((len(G_mkt_s), PCA_DIM), dtype=np.float32)
        gpu_tbl = GPUGroupTable(G_mkt_s, G_sw_s, G_pca_zero, device)

        tr_all = load_mf_years_concat(
            tr_years, only_tradeable=True, max_rows=MAX_TRAIN_ROWS_SUB, subsample_seed=202612040 + fold_year
        )
        va_all = load_mf_years_concat((val_year,), only_tradeable=True, max_rows=None)

        tr_days = tr_all["dtau_idx"] // 6
        tr_yrs_row = dtau_year[tr_all["dtau_idx"]]
        if len(tr_years) == 2:
            iv_start_day = int(tr_days.max()) - 119
        else:
            iv_start_day = int(tr_days[tr_yrs_row == tr_years[-1]].min())
        tr_idx = np.flatnonzero(tr_days <= iv_start_day - 2)  # 1-day purge
        iv_idx = np.flatnonzero(tr_days >= iv_start_day)
        va_idx = np.arange(len(va_all["y_rg"]), dtype=np.int64)

        tr_packed = GPUPackedFold(tr_all, device, include_y=True)
        tr_idx_gpu = torch.from_numpy(tr_idx.astype(np.int64)).to(device)
        iv_idx_gpu = torch.from_numpy(iv_idx.astype(np.int64)).to(device)
        iv_dtau_np = tr_all["dtau_idx"][iv_idx]
        iv_y_np = tr_all["y_rg"][iv_idx]

        preds_fold: dict[str, np.ndarray] = {}
        seed3_preds_cache: dict[str, list[np.ndarray]] = {}
        ep_meta: dict[str, Any] = {}

        # 1. Fit all passing cells (3 seeds) + orig baseline if excluded
        for cid in run_nn_keys:
            cap, _, wd_mult = cell_spec_map[cid]
            p3, s3_list, rm = _fit_and_eval_packed(
                "MF-owngroup", cap, wd_mult, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_np,
                va_all, va_idx, gpu_tbl, seeds=SEEDS_3, max_epochs=10, patience=2,
            )
            preds_fold[cid] = p3
            ep_meta[cid] = rm
            total_fits += len(SEEDS_3)
            if fold_year == 2023 or cid == best_cell:
                seed3_preds_cache[cid] = s3_list

        # 2. STRICT FOLD-2023-ONLY SELECTION (before Fold 2024 or 2025 are ever loaded!)
        va_dtau = va_all["dtau_idx"]
        va_y = va_all["y_rg"]
        if fold_year == 2023:
            for cid in passing_cells:
                di_c = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, preds_fold[cid], va_y), dtau_dates)
                fold2023_selection_table[cid] = float(di_c["ic"].mean())
            best_cell = max(passing_cells, key=lambda c: fold2023_selection_table[c])
            print(
                f"  [Fold 2023 Selection ONLY] Passing ICs={ {k: round(v, 5) for k, v in fold2023_selection_table.items()} } "
                f"-> SELECTED best_cell='{best_cell}' (IC={fold2023_selection_table[best_cell]:+.5f})",
                flush=True,
            )

        assert best_cell is not None
        # 3. Train extra 2 seeds (45, 46) for `best_cell` and build exact 5-seed ensemble (42..46)
        b_cap, _, b_wd = cell_spec_map[best_cell]
        _, s2_list, rm2 = _fit_and_eval_packed(
            "MF-owngroup", b_cap, b_wd, tr_packed, tr_idx_gpu, iv_idx_gpu, iv_dtau_np, iv_y_np,
            va_all, va_idx, gpu_tbl, seeds=SEEDS_EXTRA_2, max_epochs=10, patience=2,
        )
        total_fits += len(SEEDS_EXTRA_2)
        all_5_preds = [*seed3_preds_cache[best_cell], *s2_list]
        preds_fold["best_5seed"] = np.mean(np.vstack(all_5_preds), axis=0).astype(np.float32)
        ep_meta["best_5seed_extra2"] = rm2
        del seed3_preds_cache, s2_list, all_5_preds

        # Free GPU tensors before CPU LightGBM fit
        del tr_packed, tr_idx_gpu, iv_idx_gpu, gpu_tbl
        torch.cuda.empty_cache()

        # 4. Fit exact `LGBM-owngroup` baseline (3 seeds, n_jobs=6)
        preds_fold["LGBM-owngroup"] = _fit_lgbm_owngroup(tr_all, tr_idx, iv_idx, va_all, va_idx, G_mkt_s, G_sw_s, seeds=SEEDS_3)
        total_fits += len(SEEDS_3)

        # 5. Evaluate all tracked models across Full, ex-BSE, Q1..Q5, Q3-Q5, tau, leader dir
        va_liqq = va_all["liq_q"]
        va_bse = va_all["is_bse"] == 1
        va_tau = va_dtau % 6
        va_ldr_ret1 = gt["G_sw"][va_dtau, va_all["sw_idx"], 0] - gt["G_sw"][va_dtau, va_all["sw_idx"], 4]
        mask_ldr_up = va_ldr_ret1 > 0.0
        mask_ldr_dn = va_ldr_ret1 < 0.0

        fold_ics: dict[str, float] = {}
        for m_name in tracked_models:
            pm = preds_fold[m_name]
            di_full = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_dtau, pm, va_y), dtau_dates).with_columns(
                pl.lit(val_year).alias("year")
            )
            daily_ic_parts[m_name].append(di_full)
            fold_ics[m_name] = float(di_full["ic"].mean())

            di_eb = daily_mean_ic_from_dtau(
                compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=~va_bse), dtau_dates
            ).with_columns(pl.lit(val_year).alias("year"))
            daily_ic_eb_parts[m_name].append(di_eb)

            for q_id in range(5):
                by_liqq_parts[(m_name, q_id)].append(
                    daily_mean_ic_from_dtau(
                        compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=(va_liqq == q_id)), dtau_dates
                    ).with_columns(pl.lit(val_year).alias("year"))
                )
            by_q35_parts[m_name].append(
                daily_mean_ic_from_dtau(
                    compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=(va_liqq >= 2)), dtau_dates
                ).with_columns(pl.lit(val_year).alias("year"))
            )
            for ti in range(6):
                by_tau_parts[(m_name, ti)].append(
                    daily_mean_ic_from_dtau(
                        compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=(va_tau == ti)), dtau_dates
                    ).with_columns(pl.lit(val_year).alias("year"))
                )
            by_ldr_parts[(m_name, "ldr_up")].append(
                daily_mean_ic_from_dtau(
                    compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=mask_ldr_up), dtau_dates
                ).with_columns(pl.lit(val_year).alias("year"))
            )
            by_ldr_parts[(m_name, "ldr_down")].append(
                daily_mean_ic_from_dtau(
                    compute_per_dtau_rank_ic(va_dtau, pm, va_y, mask=mask_ldr_dn), dtau_dates
                ).with_columns(pl.lit(val_year).alias("year"))
            )

        print(
            f"  [Track M Fold {fold_year} val={val_year}] "
            + ", ".join(f"{k}={fold_ics[k]:.5f}" for k in tracked_models)
            + f" ({time.perf_counter()-tf:.1f}s)",
            flush=True,
        )

        # Save descriptive daily translation signals for best_5seed, orig_58k_1x, LGBM-owngroup
        va_day_i = va_dtau // 6
        df_va_pred = pl.DataFrame(
            {
                "day_idx": va_day_i,
                "tau": va_tau,
                "sym_idx": va_all["sym_idx"],
                "p_best5": preds_fold["best_5seed"],
                "p_orig": preds_fold[orig_ref_key],
                "p_lgbm": preds_fold["LGBM-owngroup"],
            }
        )
        day_agg = df_va_pred.group_by(["day_idx", "sym_idx"]).agg(
            pl.col("p_best5").mean().alias("tm_best5_daymean"),
            pl.col("p_best5").filter(pl.col("tau") == 5).first().alias("tm_best5_1430"),
            pl.col("p_orig").mean().alias("tm_orig_daymean"),
            pl.col("p_lgbm").mean().alias("tm_lgbm_daymean"),
        )
        sym_lut = pl.DataFrame({"sym_idx": np.arange(len(symbols), dtype=np.int32), "symbol": symbols})
        dt_lut = pl.DataFrame(
            {"day_idx": np.arange(len(dates_str), dtype=np.int32), "date": [dt.date.fromisoformat(s) for s in dates_str]}
        )
        day_agg = (
            day_agg.join(sym_lut, on="sym_idx", how="left")
            .join(dt_lut, on="day_idx", how="left")
            .drop(["day_idx", "sym_idx"])
        )
        daily_trans_frames.append(day_agg)

        fold_audit.append(
            {
                "fold": fold_year,
                "val_year": val_year,
                "n_train_rows": len(tr_idx),
                "n_inner_val_rows": len(iv_idx),
                "n_val_rows": len(va_idx),
                "val_daily_ics": fold_ics,
                "model_meta": ep_meta,
            }
        )
        del tr_all, va_all, preds_fold, df_va_pred
        gc.collect()

    assert best_cell is not None
    tm_daily_df = pl.concat(daily_trans_frames, how="vertical").sort(["date", "symbol"])
    assert_max_date_le_2024(tm_daily_df, "track_m_daily_translated")
    tm_daily_df.write_parquet(PRED_DIR / "track_m_daily_preds_2022_2024.parquet", compression="zstd")

    daily_ic_all = {m: pl.concat(daily_ic_parts[m], how="vertical").sort("day") for m in tracked_models}
    daily_ic_eb = {m: pl.concat(daily_ic_eb_parts[m], how="vertical").sort("day") for m in tracked_models}
    ex_m = ~((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END)))

    # Model absolute summary table
    model_table: dict[str, Any] = {}
    for m_name in tracked_models:
        df_m = daily_ic_all[m_name]
        df_eb = daily_ic_eb[m_name]
        hs = hac_stats(df_m["ic"].to_numpy(), lags=DEFAULT_LAGS)
        hs_eb = hac_stats(df_eb["ic"].to_numpy(), lags=DEFAULT_LAGS)
        hs_ex = hac_stats(df_m.filter(ex_m)["ic"].to_numpy(), lags=DEFAULT_LAGS)
        by_y = {str(y): float(df_m.filter(pl.col("year") == y)["ic"].mean()) for y in (2022, 2023, 2024)}
        model_table[m_name] = {
            "full_ic": float(hs["mean"]),
            "full_se": float(hs["se"]),
            "full_t": float(hs["t"]),
            "ex_bse_ic": float(hs_eb["mean"]),
            "ex_ep_ic": float(hs_ex["mean"]),
            "post_sel_2324_ic": float(df_m.filter(pl.col("year").is_in([2023, 2024]))["ic"].mean()),
            "by_year": by_y,
        }

    # Primary & key paired comparisons (TOST ±0.003)
    primary_vs_lgbm = _compare_pair_all_lenses(
        daily_ic_all["best_5seed"], daily_ic_all["LGBM-owngroup"],
        daily_ic_eb["best_5seed"], daily_ic_eb["LGBM-owngroup"],
        eq_bound=TOST_BOUND,
    )
    best5_vs_orig = _compare_pair_all_lenses(
        daily_ic_all["best_5seed"], daily_ic_all[orig_ref_key],
        daily_ic_eb["best_5seed"], daily_ic_eb[orig_ref_key],
        eq_bound=TOST_BOUND,
    )
    best3_vs_lgbm = _compare_pair_all_lenses(
        daily_ic_all[best_cell], daily_ic_all["LGBM-owngroup"],
        daily_ic_eb[best_cell], daily_ic_eb["LGBM-owngroup"],
        eq_bound=TOST_BOUND,
    )
    best3_vs_orig = _compare_pair_all_lenses(
        daily_ic_all[best_cell], daily_ic_all[orig_ref_key],
        daily_ic_eb[best_cell], daily_ic_eb[orig_ref_key],
        eq_bound=TOST_BOUND,
    )
    best5_vs_best3 = _compare_pair_all_lenses(
        daily_ic_all["best_5seed"], daily_ic_all[best_cell],
        daily_ic_eb["best_5seed"], daily_ic_eb[best_cell],
        eq_bound=TOST_BOUND,
    )
    # Also vs (58k, 10x) if it ran
    best5_vs_58k10x = (
        _compare_pair_all_lenses(
            daily_ic_all["best_5seed"], daily_ic_all["58k_10x"],
            daily_ic_eb["best_5seed"], daily_ic_eb["58k_10x"],
            eq_bound=TOST_BOUND,
        )
        if "58k_10x" in daily_ic_all
        else None
    )

    # Full passing-cell surface comparisons vs LGBM-owngroup and vs orig_58k_1x
    surface_comparisons: dict[str, Any] = {}
    for cid in run_nn_keys:
        c_lgbm = paired_daily_tau_ic_stats(daily_ic_all[cid], daily_ic_all["LGBM-owngroup"], eq_bound=TOST_BOUND)
        c_orig = paired_daily_tau_ic_stats(daily_ic_all[cid], daily_ic_all[orig_ref_key], eq_bound=TOST_BOUND)
        surface_comparisons[cid] = {
            "passed_controls": cid in passing_cells,
            "vs_lgbm": {
                **c_lgbm,
                "tost_conclusion": tost_conclusion(
                    c_lgbm["delta"], c_lgbm["p_two_sided"], c_lgbm["tost_p"], alpha=0.05, eq_bound=TOST_BOUND
                ),
            },
            "vs_orig": {
                **c_orig,
                "tost_conclusion": tost_conclusion(
                    c_orig["delta"], c_orig["p_two_sided"], c_orig["tost_p"], alpha=0.05, eq_bound=TOST_BOUND
                ),
            },
        }

    # Breakdowns for best_5seed vs LGBM-owngroup and vs orig_58k_1x
    liq_breakdown = []
    for q_id in range(5):
        da = pl.concat(by_liqq_parts[("best_5seed", q_id)]).sort("day")
        db_l = pl.concat(by_liqq_parts[("LGBM-owngroup", q_id)]).sort("day")
        db_o = pl.concat(by_liqq_parts[(orig_ref_key, q_id)]).sort("day")
        c_l = paired_daily_tau_ic_stats(da, db_l, eq_bound=TOST_BOUND)
        c_o = paired_daily_tau_ic_stats(da, db_o, eq_bound=TOST_BOUND)
        liq_breakdown.append(
            {
                "bucket": f"Q{q_id + 1}",
                "ic_best5": float(da["ic"].mean()),
                "ic_orig": float(db_o["ic"].mean()),
                "ic_lgbm": float(db_l["ic"].mean()),
                "d_vs_lgbm": float(c_l["delta"]), "se_vs_lgbm": float(c_l["se"]), "t_vs_lgbm": float(c_l["hac_t"]),
                "tost_p_vs_lgbm": float(c_l["tost_p"]),
                "d_vs_orig": float(c_o["delta"]), "t_vs_orig": float(c_o["hac_t"]),
            }
        )
    q35_a = pl.concat(by_q35_parts["best_5seed"]).sort("day")
    q35_l = pl.concat(by_q35_parts["LGBM-owngroup"]).sort("day")
    q35_o = pl.concat(by_q35_parts[orig_ref_key]).sort("day")
    c35_l = paired_daily_tau_ic_stats(q35_a, q35_l, eq_bound=TOST_BOUND)
    c35_o = paired_daily_tau_ic_stats(q35_a, q35_o, eq_bound=TOST_BOUND)
    c35_l_2324 = paired_daily_tau_ic_stats(
        q35_a.filter(pl.col("year").is_in([2023, 2024])),
        q35_l.filter(pl.col("year").is_in([2023, 2024])),
        eq_bound=TOST_BOUND,
    )
    liq_breakdown.append(
        {
            "bucket": "Q3-Q5 (liquid)",
            "ic_best5": float(q35_a["ic"].mean()),
            "ic_orig": float(q35_o["ic"].mean()),
            "ic_lgbm": float(q35_l["ic"].mean()),
            "d_vs_lgbm": float(c35_l["delta"]), "se_vs_lgbm": float(c35_l["se"]), "t_vs_lgbm": float(c35_l["hac_t"]),
            "tost_p_vs_lgbm": float(c35_l["tost_p"]),
            "d_vs_lgbm_2324": float(c35_l_2324["delta"]), "t_vs_lgbm_2324": float(c35_l_2324["hac_t"]),
            "d_vs_orig": float(c35_o["delta"]), "t_vs_orig": float(c35_o["hac_t"]),
        }
    )

    tau_breakdown = []
    for ti, tlbl in enumerate(TAU_LABELS):
        da = pl.concat(by_tau_parts[("best_5seed", ti)]).sort("day")
        db_l = pl.concat(by_tau_parts[("LGBM-owngroup", ti)]).sort("day")
        db_o = pl.concat(by_tau_parts[(orig_ref_key, ti)]).sort("day")
        c_l = paired_daily_tau_ic_stats(da, db_l, eq_bound=TOST_BOUND)
        c_o = paired_daily_tau_ic_stats(da, db_o, eq_bound=TOST_BOUND)
        tau_breakdown.append(
            {
                "tau": tlbl,
                "ic_best5": float(da["ic"].mean()),
                "ic_orig": float(db_o["ic"].mean()),
                "ic_lgbm": float(db_l["ic"].mean()),
                "d_vs_lgbm": float(c_l["delta"]), "t_vs_lgbm": float(c_l["hac_t"]),
                "d_vs_orig": float(c_o["delta"]), "t_vs_orig": float(c_o["hac_t"]),
            }
        )

    ldr_breakdown = []
    for dlbl in ("ldr_down", "ldr_up"):
        da = pl.concat(by_ldr_parts[("best_5seed", dlbl)]).sort("day")
        db_l = pl.concat(by_ldr_parts[("LGBM-owngroup", dlbl)]).sort("day")
        db_o = pl.concat(by_ldr_parts[(orig_ref_key, dlbl)]).sort("day")
        c_l = paired_daily_tau_ic_stats(da, db_l, eq_bound=TOST_BOUND)
        c_o = paired_daily_tau_ic_stats(da, db_o, eq_bound=TOST_BOUND)
        ldr_breakdown.append(
            {
                "regime": dlbl,
                "ic_best5": float(da["ic"].mean()),
                "ic_orig": float(db_o["ic"].mean()),
                "ic_lgbm": float(db_l["ic"].mean()),
                "d_vs_lgbm": float(c_l["delta"]), "t_vs_lgbm": float(c_l["hac_t"]),
                "d_vs_orig": float(c_o["delta"]), "t_vs_orig": float(c_o["hac_t"]),
            }
        )

    # Pre-registered verdict classification (PREREG Section 5)
    pf = primary_vs_lgbm["full"]
    bo = best5_vs_orig["full"]
    if pf["delta"] > 0.0 and pf["p_two_sided"] < 0.05 and c35_l["delta"] >= 0.0:
        verdict = "NN_BEATS_LGBM_CANDIDATE"
    elif pf["tost_p"] < 0.05 and not (pf["delta"] < 0.0 and pf["p_two_sided"] < 0.05):
        verdict = "NN_EQUIVALENT_TO_LGBM_CANDIDATE"
    elif bo["delta"] > 0.0 and bo["p_two_sided"] < 0.05:
        verdict = "NN_IMPROVED_STILL_TRAILS_LGBM"
    else:
        verdict = "NN_NO_GAIN_OVER_ORIG"

    out = {
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "tost_bound": TOST_BOUND,
        "passing_cells": passing_cells,
        "excluded_cells": excluded_cells,
        "orig_ref_key": orig_ref_key,
        "orig_was_excluded": orig_was_excluded,
        "fold2023_selection_table": fold2023_selection_table,
        "best_cell": best_cell,
        "model_table": model_table,
        "primary_vs_lgbm": primary_vs_lgbm,
        "best5_vs_orig": best5_vs_orig,
        "best3_vs_lgbm": best3_vs_lgbm,
        "best3_vs_orig": best3_vs_orig,
        "best5_vs_best3": best5_vs_best3,
        "best5_vs_58k10x": best5_vs_58k10x,
        "surface_comparisons": surface_comparisons,
        "liq_breakdown": liq_breakdown,
        "tau_breakdown": tau_breakdown,
        "ldr_breakdown": ldr_breakdown,
        "fold_audit": fold_audit,
        "total_fits": total_fits,
        "train_elapsed_seconds": time.perf_counter() - t0,
    }
    REAL_FOLDS_PATH.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    log_attempt(
        TRIAL_FAMILY,
        {
            "stage": "real_folds_and_5seed",
            "prereg_sha256": prereg_sha,
            "best_cell": best_cell,
            "verdict": verdict,
            "best5_ic": round(model_table["best_5seed"]["full_ic"], 5),
            "lgbm_ic": round(model_table["LGBM-owngroup"]["full_ic"], 5),
            "orig_ic": round(model_table[orig_ref_key]["full_ic"], 5),
            "delta_vs_lgbm": round(pf["delta"], 5),
            "hac_t_vs_lgbm": round(pf["hac_t"], 2),
            "tost_p_vs_lgbm": round(pf["tost_p"], 4),
            "delta_vs_orig": round(bo["delta"], 5),
            "hac_t_vs_orig": round(bo["hac_t"], 2),
            "elapsed_s": round(out["train_elapsed_seconds"], 1),
        },
        idea_id=IDEA_ID,
        fits=total_fits,
    )

    print(
        f"\n[Track M Real Folds DONE] verdict={verdict} | best_cell={best_cell} | "
        f"best_5seed={model_table['best_5seed']['full_ic']:+.5f} vs LGBM={model_table['LGBM-owngroup']['full_ic']:+.5f} "
        f"(Delta={pf['delta']:+.5f}, t={pf['hac_t']:+.2f}, TOST_p={pf['tost_p']:.4f}) | "
        f"vs orig={model_table[orig_ref_key]['full_ic']:+.5f} (Delta={bo['delta']:+.5f}, t={bo['hac_t']:+.2f}) "
        f"in {out['train_elapsed_seconds']:.1f}s (RSS={tree_rss_gib():.2f} GiB)",
        flush=True,
    )
    return out


def eval_daily_and_write_report(*, log_csv: bool = True) -> dict[str, Any]:
    """Run descriptive daily V4 net translation, write `REPORT.md`, and log to CSVs."""
    t0 = time.perf_counter()
    assert PREREG_PATH.exists() and CONTROLS_PATH.exists() and REAL_FOLDS_PATH.exists()
    prereg_sha = sha256_file(PREREG_PATH)
    ctrl = json.loads(CONTROLS_PATH.read_text(encoding="utf-8"))
    rf = json.loads(REAL_FOLDS_PATH.read_text(encoding="utf-8"))

    opening_rows: list[dict[str, Any]] = []
    pred_pq = PRED_DIR / "track_m_daily_preds_2022_2024.parquet"
    if rf.get("best_cell") is not None and pred_pq.exists():
        tm_daily = pl.read_parquet(pred_pq)
        c1_pos = load_explicit_predictions().select("date", "symbol", pl.col("prediction").alias("c1_pos"))
        assert_max_date_le_2024(c1_pos, "track_m_eval_c1_pos")
        j = c1_pos.join(tm_daily, on=["date", "symbol"], how="left")

        def _rank_blend(df: pl.DataFrame, col: str) -> pl.DataFrame:
            return (
                df.with_columns(
                    (pl.col("c1_pos").rank(method="average").over("date") / pl.col("c1_pos").count().over("date")).alias("_r_c1"),
                    (pl.col(col).rank(method="average").over("date") / pl.col(col).count().over("date")).alias("_r_mf"),
                )
                .with_columns(
                    pl.when(pl.col("_r_mf").is_finite())
                    .then((0.75 * pl.col("_r_c1") + 0.25 * pl.col("_r_mf")).cast(pl.Float32))
                    .otherwise(pl.col("_r_c1").cast(pl.Float32))
                    .alias("prediction")
                )
                .select("date", "symbol", "prediction")
            )

        mkt_cols = [
            "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
            "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
        ]
        panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
        prepared = prepare_market(panel_w)
        del panel_w
        gc.collect()

        pred_c1 = c1_pos.rename({"c1_pos": "prediction"})
        for lbl, p_df in (
            ("C1_POS Baseline (V4 Net)", pred_c1),
            (f"0.75 C1_POS + 0.25 TrackM {rf['best_cell']} 5-Seed 14:30 (V4 Net)", _rank_blend(j, "tm_best5_1430")),
            (f"0.75 C1_POS + 0.25 TrackM {rf['best_cell']} 5-Seed DayMean (V4 Net)", _rank_blend(j, "tm_best5_daymean")),
            ("0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)", _rank_blend(j, "tm_orig_daymean")),
            ("0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)", _rank_blend(j, "tm_lgbm_daymean")),
        ):
            d_f, _, _ = run_preset("V4", p_df, prepared=prepared, costfree=False, ex_bse=False)
            d_eb, _, _ = run_preset("V4", p_df, prepared=prepared, costfree=False, ex_bse=True)
            opening_rows.extend(summarize_three_lens_returns(d_f, d_eb, variant=lbl))

    mem = check_memory_headroom("track_m_eval_finish")
    exp_id = None
    if log_csv:
        # Ensure I046 exists in ideas.csv (idempotent — won't overwrite if other implementer already added it)
        append_idea_csv(
            IDEA_ID,
            date_str="2026-12-05",
            source="用户/架构师 (L7 NNOPT v0.1)",
            category="神经网络优化/容量与滚动窗",
            content="解除早期受限神经网络束缚：容量扫描/种子集成/短滚动窗walk-forward/树+NN融合/分钟MF-owngroup扩容与交叉权重衰减扫描(Track M)",
            status="部分测试(Track M完成)",
            related_exps="",
            summary="",
            next_step="完成日频Track W/N/B/N5并与Track M汇总",
            path=IDEAS_CSV_PATH,
        )
        exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")

    summary = {
        "exp_id": exp_id,
        "idea_id": IDEA_ID,
        "trial_family": TRIAL_FAMILY,
        "prereg_sha256": prereg_sha,
        "controls": ctrl,
        "real_folds": rf,
        "opening_rows": opening_rows,
        "eval_elapsed_seconds": time.perf_counter() - t0,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    FINAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_report(summary)

    if log_csv and exp_id is not None:
        if rf.get("best_cell") is not None:
            pf = rf["primary_vs_lgbm"]["full"]
            p23 = rf["primary_vs_lgbm"]["post_sel_2023_2024"]
            bo = rf["best5_vs_orig"]["full"]
            q35 = rf["liq_breakdown"][-1]
            res_str = (
                f"{rf['verdict']}: {ctrl['n_passing']}/9过Fold25对照(通过:{','.join(ctrl['passing_cells'])}); "
                f"Fold23选{rf['best_cell']} 5种子IC={rf['model_table']['best_5seed']['full_ic']:+.5f} vs "
                f"LGBM={rf['model_table']['LGBM-owngroup']['full_ic']:+.5f} "
                f"(Δ={pf['delta']:+.5f},t={pf['hac_t']:+.2f},TOST±0.003 p={pf['tost_p']:.4f}; "
                f"23-24 Δ={p23['delta']:+.5f},t={p23['hac_t']:+.2f}; Q3-Q5 Δ={q35['d_vs_lgbm']:+.5f}); "
                f"vs原58k_1x({rf['model_table'][rf['orig_ref_key']]['full_ic']:+.5f}) Δ={bo['delta']:+.5f}(t={bo['hac_t']:+.2f})"
            )
        else:
            res_str = f"ALL_CELLS_FAILED_CONTROLS: 0/9过Fold25对照(全部剔除:{','.join(ctrl['excluded_cells'])})"
        append_experiment_csv(
            exp_id,
            date_str="2026-12-05",
            name="L7 NNOPT Track M — 分钟MF-owngroup容量{58k,250k,1M}×交叉WD{10x,3x,1x}与5种子集成",
            ideas=IDEA_ID,
            metric="Fold25三对照(PC1/Shuf/Swap); 主比对best_5seed vs LGBM-owngroup配对日均per-tau RankIC(HAC6, TOST±0.003)",
            result=res_str,
            conclusion=f"候选结果(2022-24已耗尽, 第8选择通道): {rf['verdict']}",
            report_path="research_reframe/l7/nnopt/track_m/REPORT.md",
            path=EXPERIMENTS_CSV_PATH,
        )
        log_attempt(
            TRIAL_FAMILY,
            {
                "stage": "final_report",
                "exp_id": exp_id,
                "verdict": rf["verdict"],
                "best_cell": rf.get("best_cell"),
                "n_passing_controls": ctrl["n_passing"],
            },
            experiment=exp_id,
            idea_id=IDEA_ID,
            fits=0,
        )
    print(f"[Track M Report DONE] exp_id={exp_id}, report={REPORT_PATH}", flush=True)
    return summary


def _write_report(summary: dict[str, Any]) -> None:
    ctrl = summary["controls"]
    rf = summary["real_folds"]
    gg = ctrl["gpu_gate"]
    exp_lbl = f"{summary['exp_id']} / {IDEA_ID}" if summary.get("exp_id") else IDEA_ID

    lines: list[str] = [
        f"# L7 NNOPT Track M ({exp_lbl}) — Un-Shackling Minute `MF-owngroup` Report",
        "",
        "> **Candidate-Only & Selection-Channel Disclosure:**",
        "> **8th selection channel declared** per [`L7_NNOPT_DESIGN_v0.1.md`](file:///D:/quant/research_reframe/l7_design/L7_NNOPT_DESIGN_v0.1.md). Validation years `2022–2024` are already spent across L5–L7 iterations; all Track M findings are strictly **descriptive / candidate-only** pending a single untouched `2025+` test. Strict `date <= 2024-12-31` enforced on every load; 242-day fixed annualisation used for all return metrics.",
        "",
        f"- **Verdict (Candidate-Only):** **`{rf['verdict']}`**",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/track_m/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`)",
        f"- **Fold-2025 Controls Gate (9-cell grid, strict exclusion, zero fix-and-retry):** **`{ctrl['n_passing']} / {ctrl['n_total']}` passed** (`Passing`: `{ctrl['passing_cells']}`; `Excluded`: `{ctrl['excluded_cells']}`).",
    ]

    if rf.get("best_cell") is not None:
        pf = rf["primary_vs_lgbm"]["full"]
        p23 = rf["primary_vs_lgbm"]["post_sel_2023_2024"]
        bo = rf["best5_vs_orig"]["full"]
        q35 = rf["liq_breakdown"][-1]
        lines.extend([
            f"- **Fold-2023-Only Winner (`val=2022`):** **`{rf['best_cell']}`** (`2022 IC = {rf['fold2023_selection_table'][rf['best_cell']]:+.5f}`), promoted to **5-seed ensemble** `(42..46)`.",
            f"- **Primary Test (`MF-owngroup({rf['best_cell']}, 5-seed) − LGBM-owngroup`, HAC6, TOST `±{TOST_BOUND:.3f}`):**",
            f"  - **2022–2024 Pooled (Full):** `IC = {rf['model_table']['best_5seed']['full_ic']:+.5f}` vs `LGBM = {rf['model_table']['LGBM-owngroup']['full_ic']:+.5f}` → **`ΔIC = {pf['delta']:+.5f}`** (`SE = {pf['se']:.5f}`, `HAC6 t = {pf['hac_t']:+.2f}`, `p = {pf['p_two_sided']:.4f}`, `TOST p = {pf['tost_p']:.4f}`, `90% CI = [{pf['ci90_lo']:+.5f}, {pf['ci90_hi']:+.5f}]` → **`{pf['tost_conclusion']}`**).",
            f"  - **2023–2024 Post-Selection Folds Only:** `IC = {p23['mean_a']:+.5f}` vs `LGBM = {p23['mean_b']:+.5f}` → **`ΔIC = {p23['delta']:+.5f}`** (`SE = {p23['se']:.5f}`, `HAC6 t = {p23['hac_t']:+.2f}`, `p = {p23['p_two_sided']:.4f}`, `TOST p = {p23['tost_p']:.4f}` → **`{p23['tost_conclusion']}`**).",
            f"  - **Liquid `Q3–Q5`:** `best_5seed = {q35['ic_best5']:+.5f}` vs `LGBM = {q35['ic_lgbm']:+.5f}` (`Δ = {q35['d_vs_lgbm']:+.5f}`, `t = {q35['t_vs_lgbm']:+.2f}`, `TOST p = {q35['tost_p_vs_lgbm']:.4f}`).",
            f"- **vs Original `MF-owngroup` (`58k_1x`, 3-seed, exact `l7/mf` equivalent):** `best_5seed = {rf['model_table']['best_5seed']['full_ic']:+.5f}` vs `orig = {rf['model_table'][rf['orig_ref_key']]['full_ic']:+.5f}` → **`ΔIC = {bo['delta']:+.5f}`** (`SE = {bo['se']:.5f}`, `HAC6 t = {bo['hac_t']:+.2f}`, `p = {bo['p_two_sided']:.4f}`, `TOST p = {bo['tost_p']:.4f}` → **`{bo['tost_conclusion']}`**).",
        ])

    if summary.get("opening_rows"):
        lines.extend([
            "",
            "## 1. Opening Three-Lens & Per-Year Returns Table (Descriptive Daily Translation `0.75·rank(C1_POS) + 0.25·rank(MF)`, V4 Net Ledger, 242-Day Annualisation)",
            "",
            format_three_lens_returns_table(summary["opening_rows"]),
        ])

    lines.extend([
        "",
        "## 2. Fold-2025 GPU Profiling Gate & 3×3 Pre-Fold Controls Matrix (STRICT EXCLUSION, ZERO FIX-AND-RETRY)",
        "",
        f"- **GPU Profiling & Precision Gate (`{gg['device']}`):** **{'PASS' if gg['passed'] else 'FAIL'}** — "
        f"`Monitor` steady-state GPU utilization **`{gg['mean_gpu_utilization_pct']:.1f}%`** (`>= 70%`, `{gg['monitor_samples']}` samples), "
        f"throughput `1M = {gg['samples_per_sec_by_cap']['1M']:,.0f}` rows/s (`250k = {gg['samples_per_sec_by_cap']['250k']:,.0f}`, `58k = {gg['samples_per_sec_by_cap']['58k']:,.0f}`), "
        f"`bf16` vs `fp32` `|ΔIC| = {gg['abs_ic_diff']:.6f}` (`< 1e-3`), peak VRAM **`{gg['peak_vram_gib']:.2f} GiB`** (`<= 3.0 GiB`), RSS `{gg['rss_gib']:.2f} GiB`.",
        "",
        "| Cell (`cap_wd`) | Params (`cross_in`) | PC-1 `s=0.30 / 0.50` `t` | NegCtrl-shuf `abs / vs_own / vs_lat` `t` | NegCtrl-swap `ΔIC` (`t`) | `||W_cross||` (swap) | Status |",
        "|---|---:|---:|---|---:|---:|---|",
    ])
    for cap, wd_lbl, _ in GRID_CELLS:
        cid = cell_id(cap, wd_lbl)
        cm = ctrl["cell_matrix"][cid]
        pc_t30 = cm["pc1_curve"][-2]["hac_t"]
        pc_t50 = cm["pc1_curve"][-1]["hac_t"]
        sh = cm["negctrl_shuffle"]
        sw = cm["negctrl_swap"]
        st = "**PASS**" if cm["all_passed"] else f"**EXCLUDED** ({', '.join(cm['failed_controls'])})"
        lines.append(
            f"| **`{cid}`** | {cm['total_params']:,} ({cm['cross_branch_params']:,}) | "
            f"{pc_t30:+.1f} / {pc_t50:+.1f} | "
            f"{sh['abs']['hac_t']:+.2f} / {sh['vs_own']['hac_t']:+.2f} / {sh['vs_lat']['hac_t']:+.2f} | "
            f"{sw['delta']:+.5f} ({sw['hac_t']:+.2f}) | {sw['mean_cross_in_norm']:.2f} | {st} |"
        )

    lines.extend([
        "",
        "*Note on original `l7/mf` baseline:* In `l7/mf/models.py`, original `MF-owngroup` (`58,997` params) used uniform `wd = 1e-3` (equivalent to `58k_1x`), while `10x` (`1e-2`) was the cross-branch multiplier on `MF-full`. In Track M, `cross_in` (`32 × w` weights on `(g_own_sw, f_cl)`) receives `base_wd * {10x, 3x, 1x}`.",
    ])

    if rf.get("best_cell") is not None:
        lines.extend([
            "",
            "## 3. Real Folds (`2022–2024`) Surface & Fold-2023-Only Best-Cell Selection",
            "",
            "### 3.1 Absolute Daily Mean per-`τ` RankIC (All Passing Cells, 5-Seed Winner, Original Baseline & `LGBM-owngroup`)",
            "",
            "| Model / Cell | Controls | Fold 2023 (`2022`, sel) | `2023` | `2024` | `2023–2024` Post-Sel | Full `2022–2024` (SE, `t`) | `ex-BSE` | `ex-2024-09..11` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        ordered_rows = [
            "LGBM-owngroup",
            "best_5seed",
            *rf["passing_cells"],
            *([rf["orig_ref_key"]] if rf["orig_was_excluded"] else []),
        ]
        for m_name in ordered_rows:
            mt = rf["model_table"][m_name]
            if m_name == "LGBM-owngroup":
                c_tag = "GBDT baseline"
                disp = "**`LGBM-owngroup`**"
            elif m_name == "best_5seed":
                c_tag = f"5-seed (`{rf['best_cell']}`)"
                disp = f"**`{rf['best_cell']} (5-seed)` ★**"
            elif m_name == rf["best_cell"]:
                c_tag = "PASS (Fold-23 winner)"
                disp = f"**`{m_name}` (3-seed)**"
            elif m_name in rf["passing_cells"]:
                c_tag = "PASS"
                disp = f"`{m_name}` (3-seed)"
            else:
                c_tag = "EXCLUDED (ref only)"
                disp = f"*`{m_name}` (orig ref)*"
            lines.append(
                f"| {disp} | {c_tag} | {mt['by_year']['2022']:+.5f} | {mt['by_year']['2023']:+.5f} | "
                f"{mt['by_year']['2024']:+.5f} | {mt['post_sel_2324_ic']:+.5f} | "
                f"{mt['full_ic']:+.5f} ({mt['full_se']:.5f}, {mt['full_t']:+.2f}) | "
                f"{mt['ex_bse_ic']:+.5f} | {mt['ex_ep_ic']:+.5f} |"
            )

        lines.extend([
            "",
            f"### 3.2 Primary & Key Paired RankIC Comparisons (HAC6, TOST `±{TOST_BOUND:.3f}`)",
            "",
            "| Comparison | Span / Lens | `ΔIC` | HAC6 SE | HAC6 `t` | Two-Sided `p` | TOST `p` | `90% CI` | Conclusion | `2022 / 2023 / 2024` `ΔIC` |",
            "|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ])

        def _append_cmp_rows(label: str, cmp_obj: dict[str, Any], include_lenses: bool = True) -> None:
            byy = "/".join(f"{cmp_obj['by_year'][str(y)]['delta']:+.4f}" for y in (2022, 2023, 2024))
            f_d = cmp_obj["full"]
            lines.append(
                f"| **{label}** | Full (`22–24`) | {f_d['delta']:+.5f} | {f_d['se']:.5f} | {f_d['hac_t']:+.2f} | "
                f"{f_d['p_two_sided']:.4f} | {f_d['tost_p']:.4f} | `[{f_d['ci90_lo']:+.4f}, {f_d['ci90_hi']:+.4f}]` | "
                f"{f_d['tost_conclusion']} | `{byy}` |"
            )
            if include_lenses:
                for l_lbl, d_obj in (
                    ("ex-BSE (`22–24`)", cmp_obj["ex_bse"]),
                    ("ex-2024-09..11", cmp_obj["ex_ep"]),
                    ("Post-Sel `2023–2024`", cmp_obj["post_sel_2023_2024"]),
                ):
                    lines.append(
                        f"| {label} | {l_lbl} | {d_obj['delta']:+.5f} | {d_obj['se']:.5f} | {d_obj['hac_t']:+.2f} | "
                        f"{d_obj['p_two_sided']:.4f} | {d_obj['tost_p']:.4f} | `[{d_obj['ci90_lo']:+.4f}, {d_obj['ci90_hi']:+.4f}]` | "
                        f"{d_obj['tost_conclusion']} | — |"
                    )

        _append_cmp_rows(f"`{rf['best_cell']} (5-seed) − LGBM-owngroup` ★", rf["primary_vs_lgbm"], include_lenses=True)
        _append_cmp_rows(f"`{rf['best_cell']} (5-seed) − orig 58k_1x`", rf["best5_vs_orig"], include_lenses=True)
        if rf.get("best5_vs_58k10x") is not None:
            _append_cmp_rows(f"`{rf['best_cell']} (5-seed) − 58k_10x`", rf["best5_vs_58k10x"], include_lenses=False)
        _append_cmp_rows(f"`{rf['best_cell']} (3-seed) − LGBM-owngroup`", rf["best3_vs_lgbm"], include_lenses=False)
        _append_cmp_rows(f"`{rf['best_cell']} (5-seed) − {rf['best_cell']} (3-seed)`", rf["best5_vs_best3"], include_lenses=False)

        lines.extend([
            "",
            "### 3.3 Full Passing-Cell Surface vs `LGBM-owngroup` & Original `MF-owngroup` (`2022–2024` Pooled)",
            "",
            "| Cell | `ΔIC vs LGBM-owngroup` (`t`, TOST `p`) | `ΔIC vs orig 58k_1x` (`t`) |",
            "|---|---:|---:|",
        ])
        for cid in rf["passing_cells"]:
            sc = rf["surface_comparisons"][cid]
            vl = sc["vs_lgbm"]
            vo = sc["vs_orig"]
            lines.append(
                f"| **`{cid}`** | {vl['delta']:+.5f} (`t={vl['hac_t']:+.2f}`, `p_TOST={vl['tost_p']:.4f}`) | "
                f"{vo['delta']:+.5f} (`t={vo['hac_t']:+.2f}`) |"
            )

        lines.extend([
            "",
            "## 4. Required Breakdowns (`best_5seed` vs `LGBM-owngroup` & `orig 58k_1x`)",
            "",
            "### 4.1 By Liquidity Quintile & `Q3–Q5` (Liquid)",
            "",
            "| Bucket | `orig 58k_1x` | `best_5seed` | `LGBM-owngroup` | `best_5seed − LGBM` (`t`, TOST `p`) | `best_5seed − orig` (`t`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for r in rf["liq_breakdown"]:
            lines.append(
                f"| **{r['bucket']}** | {r['ic_orig']:+.5f} | {r['ic_best5']:+.5f} | {r['ic_lgbm']:+.5f} | "
                f"{r['d_vs_lgbm']:+.5f} (`t={r['t_vs_lgbm']:+.2f}`, `p_TOST={r['tost_p_vs_lgbm']:.4f}`) | "
                f"{r['d_vs_orig']:+.5f} (`t={r['t_vs_orig']:+.2f}`) |"
            )

        lines.extend([
            "",
            "### 4.2 By Decision Time `τ`",
            "",
            "| `τ` | `orig 58k_1x` | `best_5seed` | `LGBM-owngroup` | `best_5seed − LGBM` (`t`) | `best_5seed − orig` (`t`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for r in rf["tau_breakdown"]:
            lines.append(
                f"| **{r['tau']}** | {r['ic_orig']:+.5f} | {r['ic_best5']:+.5f} | {r['ic_lgbm']:+.5f} | "
                f"{r['d_vs_lgbm']:+.5f} ({r['t_vs_lgbm']:+.2f}) | {r['d_vs_orig']:+.5f} ({r['t_vs_orig']:+.2f}) |"
            )

        lines.extend([
            "",
            "### 4.3 By Leader Direction (Leader-Down vs Leader-Up)",
            "",
            "| Regime | `orig 58k_1x` | `best_5seed` | `LGBM-owngroup` | `best_5seed − LGBM` (`t`) | `best_5seed − orig` (`t`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for r in rf["ldr_breakdown"]:
            lines.append(
                f"| **{r['regime']}** | {r['ic_orig']:+.5f} | {r['ic_best5']:+.5f} | {r['ic_lgbm']:+.5f} | "
                f"{r['d_vs_lgbm']:+.5f} ({r['t_vs_lgbm']:+.2f}) | {r['d_vs_orig']:+.5f} ({r['t_vs_orig']:+.2f}) |"
            )

    lines.extend([
        "",
        "## 5. Artifacts & Runtime",
        "",
        "- [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/track_m/PREREG.md)",
        "- [`models.py`](file:///D:/quant/research_reframe/l7/nnopt/track_m/models.py)",
        "- [`run_track_m.py`](file:///D:/quant/research_reframe/l7/nnopt/track_m/run_track_m.py)",
        "- [`test_track_m.py`](file:///D:/quant/research_reframe/l7/nnopt/track_m/test_track_m.py)",
        "- [`controls_summary.json`](file:///D:/quant/research_reframe/l7/nnopt/track_m/results/controls_summary.json)",
        "- [`real_folds_summary.json`](file:///D:/quant/research_reframe/l7/nnopt/track_m/results/real_folds_summary.json)",
        "- [`track_m_summary.json`](file:///D:/quant/research_reframe/l7/nnopt/track_m/results/track_m_summary.json)",
        f"- Controls elapsed: `{ctrl['elapsed_seconds']:.1f}s` | Real folds elapsed: `{rf.get('train_elapsed_seconds', rf.get('elapsed_seconds', 0.0)):.1f}s` | Eval elapsed: `{summary['eval_elapsed_seconds']:.1f}s` | Peak eval RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--real-folds", action="store_true")
    ap.add_argument("--eval-report", action="store_true")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()
    if args.controls_only:
        run_controls_fold2025()
    elif args.real_folds:
        run_real_folds()
    elif args.eval_report:
        eval_daily_and_write_report(log_csv=not args.no_csv)
    else:
        run_controls_fold2025()
        run_real_folds()
        eval_daily_and_write_report(log_csv=not args.no_csv)
