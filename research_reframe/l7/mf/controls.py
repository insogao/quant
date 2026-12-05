"""Module MF (`l7/mf`) Option A (`PREREG_v2.md`) Pre-Fold Controls on Fold 2025 (`train=2020..2023`, `val=2024`).

STRICT BLOCKING RULE (Architect ruling 2026-12-04):
- Proceed to real folds ONLY if ALL THREE hold:
  1. PC-1 passes (MF-owngroup - MF-own reaches HAC6 t > 3 at top 2 strengths);
  2. NegCtrl-shuffle passes (|IC| < 2*SE for all models AND |Delta| < 2*SE);
  3. NegCtrl-swap passes ORIGINAL two-sided |MF-full(swapped G_pca) - MF-lat| < 2*SE.
- Otherwise CLOSE MF immediately (Option C). Do NOT attempt another fix.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import json
import shutil
import time
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy import stats as scipy_stats

from research_reframe.common.config import sha256_file
from research_reframe.common.resources import check_memory_headroom
from research_reframe.common.stats import DEFAULT_LAGS, hac_stats
from research_reframe.l7.mf.data_build import MF_DIR, RESULTS_DIR
from research_reframe.l7.mf.dataset import (
    compute_per_dtau_rank_ic,
    daily_mean_ic_from_dtau,
    load_mf_group_tables,
    load_mf_years_concat,
    make_other_day_swap_map,
    paired_daily_tau_ic_stats,
    standardize_group_tables_on_train,
)
from research_reframe.l7.mf.models import (
    CROSS_WD_MULT,
    PCA_DIM,
    RUNGS,
    FactorizedMFNet,
    GPUGroupTable,
    fit_train_fold_group_pca,
    predict_gpu,
    train_one_epoch_gpu,
)

PREREG_V2_PATH = MF_DIR / "PREREG_v2.md"
SEEDS_CTRL: tuple[int, ...] = (42, 43, 44)
PC1_STRENGTHS: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50)


def _rank_gauss_by_dtau(dtau_idx: np.ndarray, vals: np.ndarray) -> np.ndarray:
    out = np.empty(len(vals), dtype=np.float32)
    order = np.argsort(dtau_idx, kind="mergesort")
    ds = dtau_idx[order]
    vs = vals[order]
    splits = np.flatnonzero(ds[1:] != ds[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(ds)]
    for st_i, en_i in zip(starts, ends):
        v = vs[st_i:en_i]
        m = len(v)
        rk = scipy_stats.rankdata(v)
        u = (rk - 0.5) / float(m)
        out[order[st_i:en_i]] = scipy_stats.norm.ppf(u).astype(np.float32)
    return out


def _shuffle_within_dtau(dtau_idx: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = y.copy()
    order = np.argsort(dtau_idx, kind="mergesort")
    ds = dtau_idx[order]
    splits = np.flatnonzero(ds[1:] != ds[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(ds)]
    for st_i, en_i in zip(starts, ends):
        idx_g = order[st_i:en_i]
        out[idx_g] = y[rng.permutation(idx_g)]
    return out


def _fit_and_eval_rung(
    rung: str,
    tr_arrays: dict[str, np.ndarray],
    tr_idx: np.ndarray,
    iv_idx: np.ndarray,
    va_arrays: dict[str, np.ndarray],
    va_idx: np.ndarray,
    gpu_tbl: GPUGroupTable,
    dtau_dates: np.ndarray,
    *,
    seeds: tuple[int, ...] = SEEDS_CTRL,
    max_epochs: int = 10,
    patience: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    cross_wd_mult: float = CROSS_WD_MULT,
    batch_size: int = 8192,
    swap_dtau_map: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    """Train `len(seeds)` models with inner-val epoch selection and 10x weight decay on cross-stock branch."""
    device = gpu_tbl.device
    seed_preds: list[np.ndarray] = []
    best_epochs: list[int] = []
    gate_vals: list[float] = []

    for seed in seeds:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = FactorizedMFNet(rung).to(device)
        opt = torch.optim.AdamW(model.param_groups(base_wd=weight_decay, cross_wd_mult=cross_wd_mult), lr=lr)
        rng = np.random.default_rng(seed + 1000)

        best_iv_ic = -1e9
        best_state = None
        best_ep = 1
        no_imp = 0

        for ep in range(1, max_epochs + 1):
            train_one_epoch_gpu(model, opt, tr_arrays, tr_idx, gpu_tbl, batch_size=batch_size, rng=rng)
            iv_p = predict_gpu(model, tr_arrays, iv_idx, gpu_tbl, swap_dtau_map=swap_dtau_map)
            iv_ic_df = compute_per_dtau_rank_ic(tr_arrays["dtau_idx"][iv_idx], iv_p, tr_arrays["y_rg"][iv_idx])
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
        if model.cross_gate is not None:
            gate_vals.append(float(model.cross_gate.detach().cpu().item()))
        p_va = predict_gpu(model, va_arrays, va_idx, gpu_tbl, swap_dtau_map=swap_dtau_map)
        seed_preds.append(p_va)
        best_epochs.append(best_ep)
        del model, opt, best_state

    ens_pred = np.mean(np.vstack(seed_preds), axis=0).astype(np.float32)
    return ens_pred, seed_preds, {
        "mean_best_epoch": float(np.mean(best_epochs)),
        "mean_abs_gate": float(np.mean(np.abs(gate_vals))) if gate_vals else 0.0,
    }


def run_profile_and_controls_v2() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_V2_PATH.exists(), f"Missing {PREREG_V2_PATH}"
    prereg_v2_sha = sha256_file(PREREG_V2_PATH)

    # Preserve v1 control audit trail before writing v2
    v1_path = RESULTS_DIR / "controls_summary_v1.json"
    cur_path = RESULTS_DIR / "controls_summary.json"
    if cur_path.exists() and not v1_path.exists():
        shutil.copy2(cur_path, v1_path)

    assert torch.cuda.is_available(), "CUDA GPU required for Module MF"
    device = torch.device("cuda")
    print(f"[MF Controls v2 — Fold 2025] PREREG_v2 sha256={prereg_v2_sha[:16]}... GPU={torch.cuda.get_device_name(0)}", flush=True)

    # Fold 2025: train = 2020..2023 (inner val = 2023 with 1-day purge), val = 2024
    gt = load_mf_group_tables()
    dtau_year = gt["dtau_year"]
    dtau_day_idx = gt["dtau_day_idx"]
    dtau_tau_idx = gt["dtau_tau_idx"]
    dtau_dates = gt["dtau_dates"]
    train_dtau_mask = np.isin(dtau_year, (2020, 2021, 2022, 2023))

    G_mkt_s, G_sw_s, G_pl_s = standardize_group_tables_on_train(gt["G_mkt"], gt["G_sw"], gt["G_placebo"], train_dtau_mask)
    G_pca, pca_meta = fit_train_fold_group_pca(G_sw_s, gt["G_liqq"], train_dtau_mask, n_components=PCA_DIM)
    gpu_tbl = GPUGroupTable(G_mkt_s, G_sw_s, G_pca, device)

    tr_all = load_mf_years_concat((2020, 2021, 2022, 2023), only_tradeable=True, max_rows=3_500_000, subsample_seed=2026120425)
    va_all = load_mf_years_concat((2024,), only_tradeable=True, max_rows=None)

    tr_days = tr_all["dtau_idx"] // 6
    tr_yrs = dtau_year[tr_all["dtau_idx"]]
    iv_start = int(tr_days[tr_yrs == 2023].min())
    tr_idx = np.flatnonzero(tr_days <= iv_start - 2)  # 1-day purge!
    iv_idx = np.flatnonzero(tr_days >= iv_start)
    va_idx = np.arange(len(va_all["y_rg"]), dtype=np.int64)

    param_audit = {}
    for r in RUNGS:
        m = FactorizedMFNet(r)
        param_audit[r] = {"total_params": m.total_param_count(), "cross_stock_params": m.cross_stock_param_count(), "width": m.hidden_width}
    print(f"[MF Controls v2] Parameter audit (cross-stock <= 4,000): {param_audit}", flush=True)

    # ------------------------------------------------------------------
    # Gate 1: GPU Profile & bf16 vs fp32 Precision Gate (Option A MF-full)
    # ------------------------------------------------------------------
    print("\n[MF Gate 1 v2] GPU profile & bf16 precision gate on Fold 2025...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    m_prof = FactorizedMFNet("MF-full").to(device)
    opt_p = torch.optim.AdamW(m_prof.param_groups(base_wd=1e-3, cross_wd_mult=CROSS_WD_MULT), lr=1e-3)
    prof_ep = train_one_epoch_gpu(
        m_prof, opt_p, tr_all, tr_idx[:500_000], gpu_tbl,
        batch_size=8192, use_bf16=True, rng=np.random.default_rng(42), diagnostic=True,
    )
    p_bf16 = predict_gpu(m_prof, va_all, va_idx, gpu_tbl, use_bf16=True)
    p_fp32 = predict_gpu(m_prof, va_all, va_idx, gpu_tbl, use_bf16=False)
    ic_bf16 = float(daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_bf16, va_all["y_rg"]), dtau_dates)["ic"].mean())
    ic_fp32 = float(daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_fp32, va_all["y_rg"]), dtau_dates)["ic"].mean())
    ic_diff_prec = abs(ic_bf16 - ic_fp32)
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (2**30))
    mem_gate = check_memory_headroom("mf_gpu_gate_v2")
    gpu_gate_passed = bool(ic_diff_prec < 1e-3 and peak_vram_gib < 6.0 and np.isfinite(prof_ep["mean_loss"]))
    gpu_gate = {
        "passed": gpu_gate_passed,
        "device": torch.cuda.get_device_name(0),
        "samples_per_sec": prof_ep["samples_per_sec"],
        "phases": prof_ep["phases"],
        "ic_bf16": ic_bf16,
        "ic_fp32": ic_fp32,
        "abs_ic_diff": ic_diff_prec,
        "peak_vram_gib": peak_vram_gib,
        "rss_gib": mem_gate["tree_rss_gib"],
        "pca_meta": pca_meta,
        "param_audit": param_audit,
    }
    (RESULTS_DIR / "gpu_gate.json").write_text(json.dumps(gpu_gate, indent=2), encoding="utf-8")
    print(f"  [GPU Gate v2] {'PASS' if gpu_gate_passed else 'FAIL'}: {prof_ep['samples_per_sec']:,.0f} rows/s, |dIC|={ic_diff_prec:.6f}, VRAM={peak_vram_gib:.2f} GiB", flush=True)
    del m_prof, opt_p
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Gate 2: PC-1 (all 4 strengths on Fold 2025; signal in LABELS ONLY, orthogonalised to F_own & market)
    # ------------------------------------------------------------------
    print("\n[MF Gate 2 v2] Running PC-1 (4 strengths MDE curve on Fold 2025)...", flush=True)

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

    pc1_curve: list[dict[str, Any]] = []
    for s_val in PC1_STRENGTHS:
        tr_syn = dict(tr_all); va_syn = dict(va_all)
        tr_syn["y_rg"] = _rank_gauss_by_dtau(tr_all["dtau_idx"], tr_base_noise + s_val * tr_sig_orth)
        va_syn["y_rg"] = _rank_gauss_by_dtau(va_all["dtau_idx"], va_base_noise + s_val * va_sig_orth)

        p_own, _, _ = _fit_and_eval_rung("MF-own", tr_syn, tr_idx, iv_idx, va_syn, va_idx, gpu_tbl, dtau_dates, max_epochs=8)
        p_og, _, _ = _fit_and_eval_rung("MF-owngroup", tr_syn, tr_idx, iv_idx, va_syn, va_idx, gpu_tbl, dtau_dates, max_epochs=8)
        d_own = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_syn["dtau_idx"], p_own, va_syn["y_rg"]), dtau_dates)
        d_og = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_syn["dtau_idx"], p_og, va_syn["y_rg"]), dtau_dates)
        cmp = paired_daily_tau_ic_stats(d_og, d_own, eq_bound=0.002)

        row: dict[str, Any] = {
            "strength": s_val,
            "ic_own": float(d_own["ic"].mean()),
            "ic_owngroup": float(d_og["ic"].mean()),
            "delta": float(cmp["delta"]),
            "se": float(cmp["se"]),
            "hac_t": float(cmp["hac_t"]),
            "p_two": float(cmp["p_two_sided"]),
        }
        # Also verify the Option A gated residual MF-full opens its gate on planted cross-stock signal (s=0.30, 0.50)
        if s_val >= 0.30:
            p_lat, _, _ = _fit_and_eval_rung("MF-lat", tr_syn, tr_idx, iv_idx, va_syn, va_idx, gpu_tbl, dtau_dates, max_epochs=8)
            p_full, _, fm = _fit_and_eval_rung("MF-full", tr_syn, tr_idx, iv_idx, va_syn, va_idx, gpu_tbl, dtau_dates, max_epochs=8)
            d_lat = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_syn["dtau_idx"], p_lat, va_syn["y_rg"]), dtau_dates)
            d_full = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_syn["dtau_idx"], p_full, va_syn["y_rg"]), dtau_dates)
            cmp_fl = paired_daily_tau_ic_stats(d_full, d_lat, eq_bound=0.002)
            row["full_minus_lat_delta"] = float(cmp_fl["delta"])
            row["full_minus_lat_t"] = float(cmp_fl["hac_t"])
            row["full_mean_abs_gate"] = fm["mean_abs_gate"]

        pc1_curve.append(row)
        extra = f" | MF-full-lat={row['full_minus_lat_delta']:+.5f}(t={row['full_minus_lat_t']:+.2f}, |g|={row['full_mean_abs_gate']:.3f})" if "full_minus_lat_delta" in row else ""
        print(f"  [PC-1 v2 s={s_val:.2f}] own={row['ic_own']:+.5f} -> og={row['ic_owngroup']:+.5f} (Delta={row['delta']:+.5f}, t={row['hac_t']:+.2f}){extra}", flush=True)

    pc1_passed = bool(pc1_curve[-1]["hac_t"] > 3.0 and pc1_curve[-2]["hac_t"] > 3.0)
    print(f"  [PC-1 v2 Verdict] {'PASS' if pc1_passed else 'FAIL'}", flush=True)

    # ------------------------------------------------------------------
    # Gate 3: NegCtrl-shuffle (Fold 2025, independent within-tau shuffle per seed)
    # ------------------------------------------------------------------
    print("\n[MF Gate 3 v2] Running NegCtrl-shuffle on Fold 2025...", flush=True)
    neg_rungs = ("MF-own", "MF-lat", "MF-owngroup", "MF-full")
    neg_daily_by_rung: dict[str, list[Any]] = {r: [] for r in neg_rungs}
    neg_models_pass = True
    neg_ic_audit: dict[str, Any] = {}

    for s_i, seed in enumerate(SEEDS_CTRL):
        tr_sh = dict(tr_all); va_sh = dict(va_all)
        tr_sh["y_rg"] = _shuffle_within_dtau(tr_all["dtau_idx"], tr_all["y_rg"], seed=2026120800 + s_i * 31)
        va_sh["y_rg"] = _shuffle_within_dtau(va_all["dtau_idx"], va_all["y_rg"], seed=2026120900 + s_i * 31)
        for r in neg_rungs:
            p_r, _, _ = _fit_and_eval_rung(r, tr_sh, tr_idx, iv_idx, va_sh, va_idx, gpu_tbl, dtau_dates, seeds=(seed,), max_epochs=6)
            di = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_sh["dtau_idx"], p_r, va_sh["y_rg"]), dtau_dates)
            neg_daily_by_rung[r].append(di)

    neg_pooled_daily: dict[str, Any] = {}
    for r in neg_rungs:
        dfs = neg_daily_by_rung[r]
        avg_ic = np.vstack([df["ic"].to_numpy() for df in dfs]).mean(axis=0)
        hs = hac_stats(avg_ic, lags=DEFAULT_LAGS)
        ok_r = bool(abs(hs["t"]) < 2.0)
        neg_models_pass = neg_models_pass and ok_r
        neg_ic_audit[r] = {"mean_ic": float(hs["mean"]), "se": float(hs["se"]), "hac_t": float(hs["t"]), "passed": ok_r}
        neg_pooled_daily[r] = dfs[0].with_columns(pl.Series("ic", avg_ic))
        print(f"  [NegCtrl-shuffle v2 {r:11s}] IC={hs['mean']:+.5f} (SE={hs['se']:.5f}, t={hs['t']:+.2f}) -> {'PASS' if ok_r else 'FAIL'}", flush=True)

    neg_pairs = {}
    for a_r, b_r in (("MF-owngroup", "MF-own"), ("MF-full", "MF-lat")):
        cmp_n = paired_daily_tau_ic_stats(neg_pooled_daily[a_r], neg_pooled_daily[b_r], eq_bound=0.002)
        ok_p = bool(abs(cmp_n["hac_t"]) < 2.0)
        neg_models_pass = neg_models_pass and ok_p
        neg_pairs[f"{a_r}_minus_{b_r}"] = {"delta": float(cmp_n["delta"]), "se": float(cmp_n["se"]), "hac_t": float(cmp_n["hac_t"]), "passed": ok_p}
        print(f"  [NegCtrl-shuffle v2 {a_r}-{b_r}] Delta={cmp_n['delta']:+.5f} (SE={cmp_n['se']:.5f}, t={cmp_n['hac_t']:+.2f}) -> {'PASS' if ok_p else 'FAIL'}", flush=True)

    # ------------------------------------------------------------------
    # Gate 4: NegCtrl-swap on Fold 2025 (two-sided |MF-full(swapped G_pca) - MF-lat| < 2*SE, NO relaxation!)
    # ------------------------------------------------------------------
    print("\n[MF Gate 4 v2] Running NegCtrl-swap on Fold 2025 (swapped G_pca to random other day at same tau)...", flush=True)
    swap_map = make_other_day_swap_map(dtau_day_idx, dtau_tau_idx, seed=2026120950)
    gpu_tbl_swap = GPUGroupTable(G_mkt_s, G_sw_s, G_pca[swap_map], device)

    p_lat_r, _, _ = _fit_and_eval_rung("MF-lat", tr_all, tr_idx, iv_idx, va_all, va_idx, gpu_tbl, dtau_dates, max_epochs=8)
    p_full_sw, _, sw_meta = _fit_and_eval_rung("MF-full", tr_all, tr_idx, iv_idx, va_all, va_idx, gpu_tbl_swap, dtau_dates, max_epochs=8)
    d_lat_r = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_lat_r, va_all["y_rg"]), dtau_dates)
    d_full_sw = daily_mean_ic_from_dtau(compute_per_dtau_rank_ic(va_all["dtau_idx"], p_full_sw, va_all["y_rg"]), dtau_dates)
    cmp_sw = paired_daily_tau_ic_stats(d_full_sw, d_lat_r, eq_bound=0.002)
    neg_swap_passed = bool(abs(cmp_sw["hac_t"]) < 2.0)
    neg_swap_res = {
        "ic_lat": float(d_lat_r["ic"].mean()),
        "ic_full_swapped": float(d_full_sw["ic"].mean()),
        "delta": float(cmp_sw["delta"]),
        "se": float(cmp_sw["se"]),
        "hac_t": float(cmp_sw["hac_t"]),
        "p_two": float(cmp_sw["p_two_sided"]),
        "mean_abs_gate": sw_meta["mean_abs_gate"],
        "passed": neg_swap_passed,
    }
    print(
        f"  [NegCtrl-swap v2] MF-lat={neg_swap_res['ic_lat']:+.5f}, MF-full(swapped G_pca)={neg_swap_res['ic_full_swapped']:+.5f} "
        f"(Delta={neg_swap_res['delta']:+.5f}, SE={neg_swap_res['se']:.5f}, t={neg_swap_res['hac_t']:+.2f}, |g|={sw_meta['mean_abs_gate']:.4f}) -> "
        f"{'PASS' if neg_swap_passed else 'FAIL'}",
        flush=True,
    )

    all_passed = bool(gpu_gate_passed and pc1_passed and neg_models_pass and neg_swap_passed)
    summary = {
        "version": "v2_option_a",
        "fold": 2025,
        "prereg_v2_sha256": prereg_v2_sha,
        "all_controls_passed": all_passed,
        "gpu_gate": gpu_gate,
        "pc1_passed": pc1_passed,
        "pc1_curve": pc1_curve,
        "negctrl_shuffle_passed": neg_models_pass,
        "negctrl_shuffle_ic": neg_ic_audit,
        "negctrl_shuffle_pairs": neg_pairs,
        "negctrl_swap_passed": neg_swap_passed,
        "negctrl_swap": neg_swap_res,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (RESULTS_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[MF Controls v2 DONE] ALL_CONTROLS_PASSED={all_passed} in {summary['elapsed_seconds']:.1f}s", flush=True)
    return summary


if __name__ == "__main__":
    res = run_profile_and_controls_v2()
    if not res["all_controls_passed"]:
        raise SystemExit(2)
