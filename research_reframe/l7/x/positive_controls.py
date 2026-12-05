"""Synthetic Positive Controls (a) & (b) and Negative Control on Fold 2025 for L7 Module X.

All controls run on Fold 2025 (train 2020-2023, valid 2024) using purely synthetic or
within-day shuffled labels (zero optimization against real validation labels):

- PC-(a) Industry-mean interaction (L5_ROUND1_SYNTHESIS.md §7):
    signal_a(i, t) = (x_a(i, t) - sw_mean_g(x_a, t)) * sign(x_b(i, t))
    where x_a = ret1_std, x_b = log_amount_std.
    Expected: G1, G1b, G2 all beat G0 (validates DeepSets industry pooling & pipeline).

- PC-(b) Asymmetric pair-specific leader-follower lead-lag effect (L7 Synthesis Ruling 4):
    Leaders L_t = {j on day t : log_amount_std(j) > 1.645} (top ~5% liquid leaders).
    Follower query q_i = (vol20_std(i), ret20_std(i)).
    Leader key     k_j = (range_std(j), close_location_std(j))  [disjoint from q_i].
    Leader signal  s_j = overnight_std(j) - mean_{l in L_t}(overnight_std(l))  [zero-mean, orthogonal to q_i, k_j].
    Attention weights w_{ij} = softmax_{j in L_t}(-||q_i - k_j||^2 / (2 * tau^2)), tau = 0.50.
    signal_b(i, t) = zscore_t(sum_{j in L_t} w_{ij} * s_j).
    Why G0/G1/G1b cannot express it:
      - G0 has no cross-stock access to s_j.
      - G1 pools market/size/SW-L1 means; leader signal is zero-mean across L_t (all in size_group=2)
        and cuts orthogonally across SW-L1 industries.
      - G1b uses k=32 symmetric soft clusters (identical write & read membership p_{i,g}), so it
        cannot simultaneously index stocks by key k_j (for leaders) and query q_i (for followers)
        when q_i and k_j are independent feature subspaces.
      - G2 (2x ISAB, m=128, 4 heads) decouples write-address (MAB1: I attends to leaders via k_j)
        from read-address (MAB2: followers attend to H via q_i).
    Pipeline validity gate: G2 detects PC-(b) (IC > 0, HAC6 t > 3) AND G2 - G1 > 0 (HAC6 t > 3).

- NegCtrl (within-day shuffled real labels on Fold 2025 for G2):
    Requires |IC| < 2*SE on both measures (zero cross-day / label leakage).
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from ...l5.e0.stats import DEFAULT_EQ_BOUND, DEFAULT_LAGS, hac_stats, paired_comparison, shuffle_labels_within_day
from ...ranking_v2 import SEED, cross_rank, daily_ic
from .config import (
    CKPT_DIR,
    MEASURES,
    MODELS,
    PC_MAX_EPOCHS,
    PC_PATIENCE,
    PC_SEEDS,
    RESULTS_DIR,
)
from .data import DayCrossSectionDataset, FEATURE_NAMES, compute_internal_es_split
from .models import ModelName
from .train_engine import (
    GPUFoldCache,
    daily_rank_ensemble,
    extract_valid_ref_predictions,
    fit_model_seed,
    predict_days_flat,
)

IDX_RET1 = FEATURE_NAMES.index("ret1")
IDX_LOG_AMT = FEATURE_NAMES.index("log_amount_ema2")
IDX_VOL20 = FEATURE_NAMES.index("vol20")
IDX_RET20 = FEATURE_NAMES.index("ret20")
IDX_RANGE = FEATURE_NAMES.index("range")
IDX_CLOSE_LOC = FEATURE_NAMES.index("close_location")
IDX_OVERNIGHT = FEATURE_NAMES.index("overnight")


def generate_pc_a_labels(
    ds: DayCrossSectionDataset,
    noise_sigma: float = 3.0,
    seed: int = SEED + 7001,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate synthetic PC-(a) industry-mean interaction labels `(x_a - sw_mean(x_a)) * sign(x_b) + noise`."""
    rng = np.random.default_rng(seed)
    n_rows = ds.n_rows
    raw_y = np.full(n_rows, np.nan, dtype=np.float32)
    oracle_ics: list[float] = []

    for k in range(ds.n_days):
        s0, s1 = int(ds.day_ptr[k]), int(ds.day_ptr[k + 1])
        xa = ds.x_std[s0:s1, IDX_RET1].astype(np.float64)
        xb = ds.x_std[s0:s1, IDX_LOG_AMT].astype(np.float64)
        sw = ds.sw_id[s0:s1]

        # Industry mean strictly over sw_id > 0 with >= 2 peers
        ind_mean = np.zeros_like(xa)
        has_ind = np.zeros(len(xa), dtype=bool)
        for g in np.unique(sw):
            if g <= 0:
                continue
            m = sw == g
            if int(m.sum()) >= 2:
                ind_mean[m] = xa[m].mean()
                has_ind[m] = True

        sig = np.where(has_ind, (xa - ind_mean) * np.where(xb >= 0.0, 1.0, -1.0), 0.0)
        sd = float(sig.std())
        if sd > 1e-6:
            sig = (sig - sig.mean()) / sd
        eps = rng.standard_normal(len(sig))
        y_day = sig + noise_sigma * eps
        raw_y[s0:s1] = y_day.astype(np.float32)
        if ds.day_is_valid[k] and sd > 1e-6:
            oracle_ics.append(float(np.corrcoef(sig, y_day)[0, 1]))

    day_vec = np.repeat(ds.day_ids, np.diff(ds.day_ptr))
    rank_y = cross_rank(day_vec, raw_y, np.ones(n_rows, dtype=bool)).astype(np.float32)
    meta = dict(
        name="PC_a_industry_mean",
        formula="(ret1_std - sw_l1_mean(ret1_std)) * sign(log_amount_ema2_std) + N(0, sigma^2)",
        noise_sigma=noise_sigma,
        mean_val_oracle_corr=float(np.mean(oracle_ics)) if oracle_ics else float("nan"),
    )
    return rank_y, raw_y, meta


def generate_pc_b_labels(
    ds: DayCrossSectionDataset,
    tau: float = 0.50,
    leader_z_thresh: float = 1.645,
    noise_sigma: float = 1.5,
    seed: int = SEED + 7002,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate synthetic PC-(b) asymmetric pair-specific leader-follower lead-lag labels.

    Leaders L_t = stocks with log_amount_std > leader_z_thresh (~top 5% liquid names).
    Query q_i = (vol20_std, ret20_std); Key k_j = (range_std, close_location_std).
    Leader signal s_j = centered overnight_std over L_t.
    """
    rng = np.random.default_rng(seed)
    n_rows = ds.n_rows
    raw_y = np.full(n_rows, np.nan, dtype=np.float32)
    oracle_ics: list[float] = []
    leader_counts: list[int] = []
    self_corrs: list[float] = []
    sw_r2s: list[float] = []

    inv_2tau2 = 1.0 / (2.0 * tau * tau)

    for k in range(ds.n_days):
        s0, s1 = int(ds.day_ptr[k]), int(ds.day_ptr[k + 1])
        x = ds.x_std[s0:s1].astype(np.float32)
        n_k = s1 - s0

        la = x[:, IDX_LOG_AMT]
        leaders = np.flatnonzero(la > leader_z_thresh)
        if len(leaders) < 16:
            leaders = np.argsort(la)[-64:]
        leader_counts.append(len(leaders))

        q = np.stack([x[:, IDX_VOL20], x[:, IDX_RET20]], axis=1)             # [N, 2]
        k_lead = np.stack([x[leaders, IDX_RANGE], x[leaders, IDX_CLOSE_LOC]], axis=1)  # [L, 2]
        s_lead = x[leaders, IDX_OVERNIGHT].astype(np.float64)
        s_lead = s_lead - s_lead.mean()  # Zero mean across leaders

        # Pairwise squared distance [N, L]
        diff = q[:, None, :] - k_lead[None, :, :]
        dist2 = (diff * diff).sum(axis=-1).astype(np.float64)  # [N, L]
        logits = -dist2 * inv_2tau2
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        sig = w @ s_lead  # [N]

        sd = float(sig.std())
        if sd > 1e-6:
            sig = (sig - sig.mean()) / sd

        eps = rng.standard_normal(n_k)
        y_day = sig + noise_sigma * eps
        raw_y[s0:s1] = y_day.astype(np.float32)

        if ds.day_is_valid[k] and sd > 1e-6:
            oracle_ics.append(float(np.corrcoef(sig, y_day)[0, 1]))
            # Check correlation with stock's own overnight & industry mean (should be ~0!)
            own_ov = x[:, IDX_OVERNIGHT].astype(np.float64)
            if own_ov.std() > 1e-6:
                self_corrs.append(float(np.corrcoef(sig, own_ov)[0, 1]))
            sw = ds.sw_id[s0:s1]
            sw_pred = np.zeros_like(sig)
            for g in np.unique(sw):
                if g > 0:
                    m = sw == g
                    if m.sum() >= 2:
                        sw_pred[m] = sig[m].mean()
            sw_r2s.append(float(np.var(sw_pred) / max(np.var(sig), 1e-12)))

    day_vec = np.repeat(ds.day_ids, np.diff(ds.day_ptr))
    rank_y = cross_rank(day_vec, raw_y, np.ones(n_rows, dtype=bool)).astype(np.float32)
    meta = dict(
        name="PC_b_asymmetric_pair_lead_lag",
        formula="sum_{j in top5%_liq} softmax(-||q_i - k_j||^2 / (2*tau^2)) * (overnight_j - mean_L(overnight)) + N(0, sigma^2)",
        query_features=["vol20", "ret20"],
        key_features=["range", "close_location"],
        leader_filter=f"log_amount_ema2_std > {leader_z_thresh}",
        leader_signal="centered overnight_std",
        tau=tau,
        noise_sigma=noise_sigma,
        mean_leaders_per_day=float(np.mean(leader_counts)),
        mean_val_oracle_corr=float(np.mean(oracle_ics)) if oracle_ics else float("nan"),
        mean_corr_with_own_overnight=float(np.mean(self_corrs)) if self_corrs else float("nan"),
        mean_sw_l1_r2_of_signal=float(np.mean(sw_r2s)) if sw_r2s else float("nan"),
    )
    return rank_y, raw_y, meta


def _eval_synthetic_preds(
    ds: DayCrossSectionDataset,
    preds_by_model: dict[str, np.ndarray],
    va_raw_truth: np.ndarray,
) -> dict[str, Any]:
    """Evaluate standalone HAC6 IC and paired HAC6 comparisons on Fold 2025 validation days."""
    va_days = ds.va_keys["day_id"].to_numpy()
    va_ex = ds.va_ex_mask

    daily_ics: dict[tuple[str, str], pl.DataFrame] = {}
    standalone: dict[str, dict[str, Any]] = {}
    for m_name, pred in preds_by_model.items():
        standalone[m_name] = {}
        for measure in MEASURES:
            if measure == "ex_open_limit":
                di = daily_ic(va_days[va_ex], pred[va_ex], va_raw_truth[va_ex])
            else:
                di = daily_ic(va_days, pred, va_raw_truth)
            daily_ics[(m_name, measure)] = di
            standalone[m_name][measure] = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)

    comparisons: dict[str, dict[str, Any]] = {}
    pairs = (("G1", "G0"), ("G1b", "G1"), ("G2", "G0"), ("G2", "G1"), ("G2", "G1b"))
    for a, b in pairs:
        if a in preds_by_model and b in preds_by_model:
            key = f"{a} - {b}"
            comparisons[key] = {}
            for measure in MEASURES:
                comparisons[key][measure] = paired_comparison(
                    daily_ics[(a, measure)],
                    daily_ics[(b, measure)],
                    key_col="day",
                    lags=DEFAULT_LAGS,
                    eq_bound=DEFAULT_EQ_BOUND,
                )
    return dict(standalone=standalone, comparisons=comparisons)


def run_positive_and_negative_controls(
    ds_2025: DayCrossSectionDataset,
    device: torch.device,
    seeds: tuple[int, ...] = PC_SEEDS,
    max_epochs: int = PC_MAX_EPOCHS,
    patience: int = PC_PATIENCE,
) -> dict[str, Any]:
    """Run PC-(a), PC-(b) across G0/G1/G1b/G2 + NegCtrl on G2 on Fold 2025."""
    assert ds_2025.fold_year == 2025, "Controls must run on Fold 2025"
    out_path = RESULTS_DIR / "controls_summary.json"
    if out_path.exists():
        print("[CONTROLS] Reusing existing controls_summary.json", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    fit_idx, es_idx, es_info = compute_internal_es_split(ds_2025)
    val_idx = np.flatnonzero(ds_2025.day_is_valid)
    va_days = ds_2025.va_keys["day_id"].to_numpy()

    results: dict[str, Any] = dict(
        fold=2025,
        validation_year=2024,
        seeds=list(seeds),
        max_epochs=max_epochs,
        patience=patience,
        es_split_info=es_info,
    )

    # 1. PC-(a) and PC-(b)
    pc_a_rank, pc_a_raw, pc_a_meta = generate_pc_a_labels(ds_2025)
    pc_b_rank, pc_b_raw, pc_b_meta = generate_pc_b_labels(ds_2025)
    gpu_cache = GPUFoldCache(ds_2025, device=device) if device.type == "cuda" else None

    for pc_tag, syn_rank, syn_raw, syn_meta in (
        ("pc_a", pc_a_rank, pc_a_raw, pc_a_meta),
        ("pc_b", pc_b_rank, pc_b_raw, pc_b_meta),
    ):
        print(f"\n=== Running Positive Control {pc_tag}: {syn_meta['name']} ===", flush=True)
        if gpu_cache is not None:
            gpu_cache.set_y_rank(syn_rank)
        va_syn_truth = extract_valid_ref_predictions(ds_2025, syn_raw)
        preds_by_model: dict[str, np.ndarray] = {}
        train_metas: dict[str, list[dict[str, Any]]] = {}

        for m_name in MODELS:
            seed_preds = np.empty((len(seeds), ds_2025.n_va_ref_rows), dtype=np.float32)
            s_metas: list[dict[str, Any]] = []
            for s_i, seed in enumerate(seeds):
                ckpt_dir = CKPT_DIR / "controls" / pc_tag / m_name / f"seed_{s_i}"
                pred_cache = ckpt_dir / "va_pred.npy"
                done_json = ckpt_dir / "done.json"
                if pred_cache.exists() and done_json.exists():
                    seed_preds[s_i] = np.load(pred_cache)
                    s_metas.append(json.loads(done_json.read_text(encoding="utf-8")))
                    continue
                model, meta = fit_model_seed(
                    model_name=m_name,
                    ds=ds_2025,
                    fit_day_indices=fit_idx,
                    es_day_indices=es_idx,
                    seed=seed,
                    device=device,
                    ckpt_dir=ckpt_dir,
                    extra_log=dict(stage=f"control_{pc_tag}", group=f"{pc_tag}_{m_name}", seed_index=s_i),
                    max_epochs=max_epochs,
                    patience=patience,
                    override_y_rank=syn_rank,
                    keep_best_weights=False,
                    gpu_cache=gpu_cache,
                )
                p_full, _ = predict_days_flat(model, ds_2025, val_idx, device=device, gpu_cache=gpu_cache)
                p_va = extract_valid_ref_predictions(ds_2025, p_full)
                np.save(pred_cache, p_va)
                seed_preds[s_i] = p_va
                s_metas.append(meta)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

            ens_p = daily_rank_ensemble(seed_preds, va_days)
            preds_by_model[m_name] = ens_p
            train_metas[m_name] = [
                {k: m[k] for k in ("seed", "best_epoch", "epochs_run", "best_es_mse", "best_es_ic", "total_seconds")}
                for m in s_metas
            ]
            d_ex = daily_ic(va_days[ds_2025.va_ex_mask], ens_p[ds_2025.va_ex_mask], va_syn_truth[ds_2025.va_ex_mask])
            st_ex = hac_stats(d_ex["ic"].to_numpy(), lags=DEFAULT_LAGS)
            print(
                f"  [{pc_tag} {m_name:<3s}] ensemble IC_ex={st_ex['mean']:+.5f} (SE={st_ex['se']:.5f}, t={st_ex['t']:+.2f})",
                flush=True,
            )

        ev = _eval_synthetic_preds(ds_2025, preds_by_model, va_syn_truth)
        results[pc_tag] = dict(spec=syn_meta, **ev, train_metas=train_metas)

    # 2. Negative control: within-day shuffled real labels on Fold 2025 for G2
    print("\n=== Running Negative Control (G2 within-day shuffled labels, Fold 2025) ===", flush=True)
    day_vec = np.repeat(ds_2025.day_ids, np.diff(ds_2025.day_ptr))
    shuf_y = ds_2025.y_rank.copy()
    # Shuffle strictly within each training/ES day over eligible stocks
    tr_es_mask = np.zeros(ds_2025.n_rows, dtype=bool)
    for k in np.concatenate([fit_idx, es_idx]):
        tr_es_mask[ds_2025.day_ptr[k] : ds_2025.day_ptr[k + 1]] = True
    ok_shuf = tr_es_mask & ds_2025.eligible
    shuf_y[ok_shuf] = shuffle_labels_within_day(day_vec[ok_shuf], shuf_y[ok_shuf], seed=SEED + 7099)
    if gpu_cache is not None:
        gpu_cache.set_y_rank(shuf_y)

    neg_seed_preds = np.empty((len(seeds), ds_2025.n_va_ref_rows), dtype=np.float32)
    for s_i, seed in enumerate(seeds):
        ckpt_dir = CKPT_DIR / "controls" / "negctrl" / "G2" / f"seed_{s_i}"
        pred_cache = ckpt_dir / "va_pred.npy"
        done_json = ckpt_dir / "done.json"
        if pred_cache.exists() and done_json.exists():
            neg_seed_preds[s_i] = np.load(pred_cache)
            continue
        model, _ = fit_model_seed(
            model_name="G2",
            ds=ds_2025,
            fit_day_indices=fit_idx,
            es_day_indices=es_idx,
            seed=seed,
            device=device,
            ckpt_dir=ckpt_dir,
            extra_log=dict(stage="control_negctrl", group="negctrl_G2", seed_index=s_i, shuffled=True),
            max_epochs=min(max_epochs, 20),
            patience=5,
            override_y_rank=shuf_y,
            keep_best_weights=False,
            gpu_cache=gpu_cache,
        )
        p_full, _ = predict_days_flat(model, ds_2025, val_idx, device=device, gpu_cache=gpu_cache)
        p_va = extract_valid_ref_predictions(ds_2025, p_full)
        np.save(pred_cache, p_va)
        neg_seed_preds[s_i] = p_va
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    neg_ens = daily_rank_ensemble(neg_seed_preds, va_days)
    neg_stats: dict[str, Any] = {}
    for measure in MEASURES:
        if measure == "ex_open_limit":
            di = daily_ic(va_days[ds_2025.va_ex_mask], neg_ens[ds_2025.va_ex_mask], ds_2025.va_truth[ds_2025.va_ex_mask])
        else:
            di = daily_ic(va_days, neg_ens, ds_2025.va_truth)
        st = hac_stats(di["ic"].to_numpy(), lags=DEFAULT_LAGS)
        neg_stats[measure] = {
            **st,
            "pass_lt_2se": bool(np.isfinite(st["mean"]) and st["se"] > 0 and abs(st["mean"]) < 2.0 * st["se"]),
        }
    results["negctrl_G2"] = neg_stats

    # 3. Pipeline validity verdict
    pc_a_g1_g0 = results["pc_a"]["comparisons"]["G1 - G0"]["ex_open_limit"]
    pc_a_g2_g0 = results["pc_a"]["comparisons"]["G2 - G0"]["ex_open_limit"]
    pc_b_g2 = results["pc_b"]["standalone"]["G2"]["ex_open_limit"]
    pc_b_g2_g1 = results["pc_b"]["comparisons"]["G2 - G1"]["ex_open_limit"]
    pc_b_g2_g1b = results["pc_b"]["comparisons"]["G2 - G1b"]["ex_open_limit"]

    pc_a_pass = bool(pc_a_g1_g0["delta"] > 0 and pc_a_g1_g0["hac_t"] > 3.0 and pc_a_g2_g0["delta"] > 0 and pc_a_g2_g0["hac_t"] > 3.0)
    pc_b_pass = bool(
        pc_b_g2["mean"] > 0
        and pc_b_g2["t"] > 3.0
        and pc_b_g2_g1["delta"] > 0
        and pc_b_g2_g1["hac_t"] > 3.0
        and pc_b_g2_g1b["delta"] > 0
        and pc_b_g2_g1b["hac_t"] > 3.0
    )
    neg_pass = bool(neg_stats["ex_open_limit"]["pass_lt_2se"] and neg_stats["all"]["pass_lt_2se"])

    results["validity_gate"] = dict(
        pc_a_pass=pc_a_pass,
        pc_b_pass=pc_b_pass,
        negctrl_pass=neg_pass,
        pipeline_valid=bool(pc_a_pass and pc_b_pass),
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
