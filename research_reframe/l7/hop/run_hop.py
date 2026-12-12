"""Runner for L7 HOP Phase 1-lite (H0 + H1, 9 arms, 10 panels × 3 seeds).

Spec: `research_reframe/l7_design/L7_HOP_SYNTHESIS_v0.2.md` §3-§6, §9, §10 (Amendment A1).

Modes:
  - `profile`  : RTX 4060 VRAM & GPU utilization profile for all 5 NN arms (gate: VRAM <= 5 GB).
  - `validity` : World-validity gate (A7 - max(A1_param, A6) >= 0.20) & shortcut audit (< 0.35) on tuning block 20261210.
  - `tune`     : Tune (lr, epochs) per NN arm on tuning block 20261210, measure paired SE / delta on 10 panels, freeze HPs.
  - `test`     : Run test block 20291210 ONCE (H0 + H1, 10 panels × 3 seeds, all 9 arms), save PHASE1_TEST_RESULTS.json.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research_reframe.common.paths import quant_root
from research_reframe.common.resources import enforce_tree_limit, tree_rss_gib
from research_reframe.l7.hop.engine import (
    ALL_ARMS,
    NNTrainHP,
    TREE_ARMS,
    ensemble_and_daily_ic,
    evaluate_h0_null,
    fit_predict_lgbm_panel,
    fit_predict_nn_panel,
    moving_block_bootstrap_paired,
    run_shortcut_audit,
)
from research_reframe.l7.hop.models import NN_ARMS, assert_trunk_params_matched, build_all_nn_arms
from research_reframe.nullmarket.hop_worlds import (
    TEST_BASE_SEED_P1,
    TUNING_BASE_SEED_P1,
    HopWorldConfig,
    generate_hop_panel,
    generator_sha256,
)

SEEDS: tuple[int, ...] = (101, 202, 303)
PANELS_10: tuple[int, ...] = tuple(range(10))
OUT_DIR: Path = quant_root() / "research_reframe" / "l7" / "hop" / "results" / "phase1"


def _run_arm_on_panel(
    inputs: dict[str, Any],
    audit: dict[str, Any],
    arm: str,
    *,
    hp_map: dict[str, NNTrainHP],
    seeds: tuple[int, ...] = SEEDS,
    n_jobs: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run all seeds of one arm on one panel, return `(daily_ics, infos)`."""
    seed_preds: list[np.ndarray] = []
    infos: list[dict[str, Any]] = []
    for s in seeds:
        if arm in NN_ARMS:
            p, info = fit_predict_nn_panel(inputs, arm, seed=s, hp=hp_map[arm], device=device)
        else:
            p, info = fit_predict_lgbm_panel(
                inputs, arm, seed=s, audit_for_a7=audit if arm == "A7" else None, n_jobs=n_jobs
            )
        seed_preds.append(p)
        infos.append(info)
    _, daily_ics = ensemble_and_daily_ic(seed_preds, inputs)
    return daily_ics, infos


def mode_profile(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = build_all_nn_arms()
    counts = assert_trunk_params_matched(models, tol=0.10)
    inp, aud = generate_hop_panel(HopWorldConfig(world_id="H1", panel_idx=0, base_seed=TUNING_BASE_SEED_P1))
    hp = NNTrainHP(lr=1e-3, epochs=20, batch_days=16)
    prof: dict[str, Any] = {"trunk_params": counts, "generator_sha256": aud["generator_sha256"], "arms": {}}
    for arm in NN_ARMS:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _, info = fit_predict_nn_panel(inp, arm, seed=101, hp=hp, device="cuda", monitor=True)
        info["vram_pass_le_5gb"] = bool(info["peak_vram_reserved_gib"] <= 5.0)
        prof["arms"][arm] = info
        print(f"[Profile] {arm:10s} t={info['train_sec']:.2f}s vram_res={info['peak_vram_reserved_gib']:.3f}G gpu_util={info['mean_gpu_util_pct']}% rss={info['rss_gib']}G", flush=True)
    out_p = OUT_DIR / "PHASE1_PROFILE.json"
    out_p.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


def mode_validity(args: argparse.Namespace) -> None:
    """§3 world-validity gate & shortcut audit on tuning block 20261210 (first 5 panels)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hp_def = {a: NNTrainHP(lr=1e-3, epochs=20, batch_days=16) for a in NN_ARMS}
    n_p = 5
    sc_rows, orc_ics = [], []
    arm_ratios: dict[str, list[float]] = {a: [] for a in ("A1_param", "A6", "A7", "A8_grid", "A8_struct")}
    world_stats = []
    for p_idx in range(n_p):
        inp, aud = generate_hop_panel(HopWorldConfig(world_id="H1", panel_idx=p_idx, base_seed=TUNING_BASE_SEED_P1))
        sc = run_shortcut_audit(inp, aud, n_jobs=args.n_jobs)
        sc_rows.append(sc)
        orc = float(aud["oracle_ic_test"])
        orc_ics.append(orc)
        world_stats.append({
            "panel": p_idx,
            "trigger_rate": aud["trigger_rate"],
            "p_run_le_L": aud["p_run_le_L"],
            "identifiable_drop_frac": aud["identifiable_drop_frac"],
            "mean_drift_on_drop": aud["mean_drift_on_drop"],
            "oracle_ic_test": orc,
        })
        for arm in arm_ratios:
            ics, _ = _run_arm_on_panel(inp, aud, arm, hp_map=hp_def, seeds=SEEDS, n_jobs=args.n_jobs)
            arm_ratios[arm].append(float(np.nanmean(ics)) / max(orc, 1e-6))

    med = {a: round(float(np.median(v)), 4) for a, v in arm_ratios.items()}
    mean_r = {a: round(float(np.mean(v)), 4) for a, v in arm_ratios.items()}
    gap = round(mean_r["A7"] - max(mean_r["A1_param"], mean_r["A6"]), 4)
    ridge_sc_mean = round(float(np.mean([r["ridge_ic_over_oracle"] for r in sc_rows])), 4)
    lgbm_sc_mean = round(float(np.mean([r["lgbm_ic_over_oracle"] for r in sc_rows])), 4)
    validity_pass = bool(gap >= 0.20)
    shortcut_pass = bool(ridge_sc_mean < 0.35 and lgbm_sc_mean < 0.35)
    out = {
        "base_seed": TUNING_BASE_SEED_P1,
        "generator_sha256": generator_sha256(),
        "n_panels": n_p,
        "world_stats": world_stats,
        "shortcut_audit": {
            "ridge_mean": ridge_sc_mean,
            "lgbm_mean": lgbm_sc_mean,
            "per_panel": sc_rows,
            "pass_lt_035": shortcut_pass,
        },
        "arm_ic_over_oracle_mean": mean_r,
        "arm_ic_over_oracle_median": med,
        "a7_minus_max_a1_a6": gap,
        "validity_pass_ge_020": validity_pass,
        "all_gates_pass": bool(validity_pass and shortcut_pass),
    }
    out_p = OUT_DIR / "PHASE1_VALIDITY.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    if not out["all_gates_pass"]:
        raise SystemExit(2)


def mode_tune(args: argparse.Namespace) -> None:
    """Tune (lr, epochs) per NN arm on tuning block 20261210, then measure paired SE & delta on 10 panels."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Small uniform lr x epochs grid on 3 tuning panels (0, 1, 2), 1 seed (101)
    grid = [
        (5e-4, 20), (1e-3, 20), (2e-3, 20), (1e-3, 30),
    ]
    tune_panels = [generate_hop_panel(HopWorldConfig(world_id="H1", panel_idx=p, base_seed=TUNING_BASE_SEED_P1)) for p in range(3)]
    grid_results: dict[str, list[dict[str, Any]]] = {a: [] for a in NN_ARMS}
    frozen_hp: dict[str, NNTrainHP] = {}

    for arm in NN_ARMS:
        best_score = -1e9
        best_cfg = (1e-3, 20)
        for lr, ep in grid:
            hp = NNTrainHP(lr=lr, epochs=ep, batch_days=16)
            ratios = []
            for inp, aud in tune_panels:
                p, _ = fit_predict_nn_panel(inp, arm, seed=101, hp=hp, device="cuda")
                _, ics = ensemble_and_daily_ic([p], inp)
                ratios.append(float(np.nanmean(ics)) / max(float(aud["oracle_ic_test"]), 1e-6))
            sc = float(np.mean(ratios))
            grid_results[arm].append({"lr": lr, "epochs": ep, "mean_ic_over_oracle": round(sc, 4)})
            if sc > best_score:
                best_score = sc
                best_cfg = (lr, ep)
        frozen_hp[arm] = NNTrainHP(lr=best_cfg[0], epochs=best_cfg[1], batch_days=16)
        print(f"[Tune] {arm:10s} frozen lr={best_cfg[0]} ep={best_cfg[1]} (3-panel IC/orc={best_score:.4f})", flush=True)

    # 2. Measure paired SE & noise-linked thresholds on all 10 tuning panels x 3 seeds
    ckpt_dir = OUT_DIR / "ckpts_tune"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    daily_ratio_by_arm: dict[str, list[np.ndarray]] = {a: [] for a in ALL_ARMS}
    for p_idx in PANELS_10:
        inp, aud = generate_hop_panel(HopWorldConfig(world_id="H1", panel_idx=p_idx, base_seed=TUNING_BASE_SEED_P1))
        orc = max(float(aud["oracle_ic_test"]), 1e-6)
        for arm in ALL_ARMS:
            ck = ckpt_dir / f"H1_p{p_idx}_{arm}.npy"
            if ck.exists():
                ics = np.load(ck)
            else:
                ics, _ = _run_arm_on_panel(inp, aud, arm, hp_map=frozen_hp, seeds=SEEDS, n_jobs=args.n_jobs)
                np.save(ck, ics.astype(np.float64))
            daily_ratio_by_arm[arm].append(ics / orc)
        enforce_tree_limit(10.0)
        print(f"[Tune-10p] panel {p_idx}/9 done (rss={tree_rss_gib():.2f}G)", flush=True)

    arrs = {a: np.stack(v, axis=0) for a, v in daily_ratio_by_arm.items()}
    # Measure paired SE on the primary decision comparisons (A1_GRU vs A8_grid, A1_depth vs A8_grid)
    c_gru = moving_block_bootstrap_paired(arrs["A1_GRU"], arrs["A8_grid"], block_len=20, n_boot=2000, seed=TUNING_BASE_SEED_P1)
    c_dep = moving_block_bootstrap_paired(arrs["A1_depth"], arrs["A8_grid"], block_len=20, n_boot=2000, seed=TUNING_BASE_SEED_P1 + 1)
    c_bhat = moving_block_bootstrap_paired(arrs["A1_bhat"], arrs["A8_grid"], block_len=20, n_boot=2000, seed=TUNING_BASE_SEED_P1 + 2)
    paired_se = max(float(c_gru["se"]), float(c_dep["se"]))
    pass_thresh = round(max(0.10, 3.0 * paired_se), 5)
    tie_delta = round(max(0.05, 2.0 * paired_se), 5)

    arm_means = {a: round(float(np.nanmean(arrs[a])), 4) for a in ALL_ARMS}
    frozen_dict = {a: {"lr": hp.lr, "epochs": hp.epochs, "batch_days": hp.batch_days, "weight_decay": hp.weight_decay, "dropout": hp.dropout} for a, hp in frozen_hp.items()}
    payload = {
        "base_seed": TUNING_BASE_SEED_P1,
        "generator_sha256": generator_sha256(),
        "grid_results": grid_results,
        "frozen_hp": frozen_dict,
        "tuning_10panel_ic_over_oracle": arm_means,
        "paired_se_checks": {
            "A1_GRU_minus_A8_grid": c_gru,
            "A1_depth_minus_A8_grid": c_dep,
            "A1_bhat_minus_A8_grid": c_bhat,
        },
        "paired_se": round(paired_se, 5),
        "pass_thresh_max_010_3se": pass_thresh,
        "tie_delta_max_005_2se": tie_delta,
    }
    raw_txt = json.dumps(payload, indent=2)
    payload["frozen_config_sha256"] = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
    out_p = OUT_DIR / "PHASE1_TUNING_FROZEN.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_p} (paired_se={paired_se:.5f}, delta={tie_delta:.5f}, thresh={pass_thresh:.5f})", flush=True)


def mode_test(args: argparse.Namespace) -> None:
    """Run TEST block 20291210 ONCE (H0 + H1, 10 panels x 3 seeds, all 9 arms)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "PHASE1_TEST_RESULTS.json"
    if out_p.exists():
        raise RuntimeError(f"Refusing to re-run TEST block 20291210: {out_p} already exists (one-shot rule)!")

    frozen_p = OUT_DIR / "PHASE1_TUNING_FROZEN.json"
    if not frozen_p.exists():
        raise FileNotFoundError(f"Must run --mode tune first; missing {frozen_p}")
    frozen = json.loads(frozen_p.read_text(encoding="utf-8"))
    hp_map = {a: NNTrainHP(**cfg) for a, cfg in frozen["frozen_hp"].items()}
    delta = float(frozen["tie_delta_max_005_2se"])
    pass_thresh = float(frozen["pass_thresh_max_010_3se"])

    ckpt_dir = OUT_DIR / "ckpts_test_20291210"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. H0 null check (10 panels x 3 seeds, all arms except A7 which is identical to A6 under H0)
    h0_arms = tuple(a for a in ALL_ARMS if a != "A7")
    h0_ics: dict[str, list[np.ndarray]] = {a: [] for a in h0_arms}
    for p_idx in PANELS_10:
        inp, aud = generate_hop_panel(HopWorldConfig(world_id="H0", panel_idx=p_idx, base_seed=TEST_BASE_SEED_P1))
        for arm in h0_arms:
            ck = ckpt_dir / f"H0_p{p_idx}_{arm}.npy"
            if ck.exists():
                ics = np.load(ck)
            else:
                ics, _ = _run_arm_on_panel(inp, aud, arm, hp_map=hp_map, seeds=SEEDS, n_jobs=args.n_jobs)
                np.save(ck, ics.astype(np.float64))
            h0_ics[arm].append(ics)
        enforce_tree_limit(10.0)
        print(f"[Test-H0] panel {p_idx}/9 done (rss={tree_rss_gib():.2f}G)", flush=True)

    h0_summary = {a: evaluate_h0_null(np.stack(v, axis=0)) for a, v in h0_ics.items()}
    h0_all_pass = all(v["pass"] for v in h0_summary.values())

    # 2. H1 main test (10 panels x 3 seeds, all 9 arms)
    h1_ratios: dict[str, list[np.ndarray]] = {a: [] for a in ALL_ARMS}
    h1_raw_ics: dict[str, list[np.ndarray]] = {a: [] for a in ALL_ARMS}
    h1_world_stats = []
    for p_idx in PANELS_10:
        inp, aud = generate_hop_panel(HopWorldConfig(world_id="H1", panel_idx=p_idx, base_seed=TEST_BASE_SEED_P1))
        orc = max(float(aud["oracle_ic_test"]), 1e-6)
        h1_world_stats.append({
            "panel": p_idx,
            "trigger_rate": aud["trigger_rate"],
            "p_run_le_L": aud["p_run_le_L"],
            "identifiable_drop_frac": aud["identifiable_drop_frac"],
            "oracle_ic_test": orc,
        })
        for arm in ALL_ARMS:
            ck = ckpt_dir / f"H1_p{p_idx}_{arm}.npy"
            if ck.exists():
                ics = np.load(ck)
            else:
                ics, _ = _run_arm_on_panel(inp, aud, arm, hp_map=hp_map, seeds=SEEDS, n_jobs=args.n_jobs)
                np.save(ck, ics.astype(np.float64))
            h1_raw_ics[arm].append(ics)
            h1_ratios[arm].append(ics / orc)
        enforce_tree_limit(10.0)
        print(f"[Test-H1] panel {p_idx}/9 done (rss={tree_rss_gib():.2f}G)", flush=True)

    arr_r = {a: np.stack(v, axis=0) for a, v in h1_ratios.items()}
    arr_raw = {a: np.stack(v, axis=0) for a, v in h1_raw_ics.items()}

    # Per-arm summary + gap-closure rate G = (X - A1_param) / (A7 - A1_param)
    a1_mean = float(np.nanmean(arr_r["A1_param"]))
    a7_mean = float(np.nanmean(arr_r["A7"]))
    denom_g = max(a7_mean - a1_mean, 1e-6)

    h1_arm_summary: dict[str, Any] = {}
    for a in ALL_ARMS:
        p_means = np.nanmean(arr_r[a], axis=1)
        m_ratio = float(np.mean(p_means))
        med_ratio = float(np.median(p_means))
        m_raw = float(np.nanmean(arr_raw[a]))
        g_val = (m_ratio - a1_mean) / denom_g
        h1_arm_summary[a] = {
            "ic_over_oracle_mean": round(m_ratio, 4),
            "ic_over_oracle_median": round(med_ratio, 4),
            "raw_ic_mean": round(m_raw, 5),
            "gap_closure_G": round(g_val, 4),
            "per_panel_ic_over_oracle": [round(float(x), 4) for x in p_means],
        }

    # Paired comparisons (§5 & §10)
    pairs = {
        "A1_GRU_minus_A8_grid": ("A1_GRU", "A8_grid"),
        "A1_depth_minus_A8_grid": ("A1_depth", "A8_grid"),
        "A1_GRU_minus_A1_depth": ("A1_GRU", "A1_depth"),
        "A1_GRU_minus_A1_param": ("A1_GRU", "A1_param"),
        "A1_bhat_minus_A8_grid": ("A1_bhat", "A8_grid"),
        "A1_bhat_minus_A1_param": ("A1_bhat", "A1_param"),
        "A2_minus_A1_depth": ("A2", "A1_depth"),
        "A2_minus_A1_param": ("A2", "A1_param"),
        "A8_grid_minus_A6": ("A8_grid", "A6"),
        "A8_grid_minus_A8_struct": ("A8_grid", "A8_struct"),
    }
    paired_cis = {
        k: moving_block_bootstrap_paired(arr_r[a], arr_r[b], block_len=20, n_boot=2000, seed=TEST_BASE_SEED_P1 + i)
        for i, (k, (a, b)) in enumerate(pairs.items())
    }

    # §10 Decision Rule:
    # If A1_GRU or A1_depth reaches >= A8_grid - delta -> event features can be left to NN sequence encoder.
    # Otherwise -> event-statistic feature family (I078a) must be hand-computed and fed to both models.
    a8_mean = h1_arm_summary["A8_grid"]["ic_over_oracle_mean"]
    gru_mean = h1_arm_summary["A1_GRU"]["ic_over_oracle_mean"]
    dep_mean = h1_arm_summary["A1_depth"]["ic_over_oracle_mean"]
    threshold_a8_minus_delta = round(a8_mean - delta, 4)
    gru_reaches = bool(gru_mean >= a8_mean - delta)
    dep_reaches = bool(dep_mean >= a8_mean - delta)
    if not h0_all_pass:
        decision = "STOP_H0_LEAK_FAIL"
    elif gru_reaches or dep_reaches:
        decision = "NN_SEQUENCE_ENCODER_SUFFICIENT (A1_GRU or A1_depth >= A8_grid - delta)"
    else:
        decision = "HAND_COMPUTE_I078a_REQUIRED (both A1_GRU and A1_depth < A8_grid - delta)"

    res = {
        "base_seed": TEST_BASE_SEED_P1,
        "generator_sha256": generator_sha256(),
        "frozen_config_sha256": frozen["frozen_config_sha256"],
        "frozen_hp": frozen["frozen_hp"],
        "tie_delta": delta,
        "pass_thresh": pass_thresh,
        "h0_all_pass": h0_all_pass,
        "h0_summary": h0_summary,
        "h1_world_stats": h1_world_stats,
        "h1_arm_summary": h1_arm_summary,
        "paired_cis": paired_cis,
        "sec10_decision": {
            "A8_grid_mean": a8_mean,
            "A8_grid_minus_delta": threshold_a8_minus_delta,
            "A1_GRU_mean": gru_mean,
            "A1_depth_mean": dep_mean,
            "A1_GRU_reaches": gru_reaches,
            "A1_depth_reaches": dep_reaches,
            "verdict": decision,
        },
    }
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["sec10_decision"], indent=2), flush=True)
    print(f"Saved {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="L7 HOP Phase 1-lite runner (H0 + H1).")
    ap.add_argument("--mode", choices=["profile", "validity", "tune", "test"], required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "profile":
        mode_profile(args)
    elif args.mode == "validity":
        mode_validity(args)
    elif args.mode == "tune":
        mode_tune(args)
    elif args.mode == "test":
        mode_test(args)


if __name__ == "__main__":
    main()
