"""DR2: (s,S) Rebalanced Module B (Fernholz Excess Growth + Min-Fee Awareness, O3 1.1+3.1).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR2\\PREREG.md`.
Grid: band in {0, 25, 50, 100, inf}% of 1/M x capital in {0.3M, 1M, 3M}, min-fee aware,
plus min_fee_aware=False, daily-check, reverse-rebal sign control, and ex-BSE.
Frozen primary: Delta log-growth vs drift-B at 1M, band = 50%.
2022-2024 is already spent -> descriptive / candidate-only.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    REFRAME_ROOT,
    WORKER_POLARS_THREADS,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import paired_stationary_bootstrap_mean_diff
from research_reframe.l7.dr.dr_ledger import ExtendedBPolicy, run_extended_b_ledger
from research_reframe.l7.dr.dr_utils import load_b_market_bundle, next_free_csv_id

DR2_DIR = REFRAME_ROOT / "l7" / "dr" / "DR2"
RESULTS_DIR = DR2_DIR / "results"
PREREG_PATH = DR2_DIR / "PREREG.md"
REPORT_PATH = DR2_DIR / "REPORT.md"

BAND_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 1.00, float("inf"))
CAP_GRID: tuple[float, ...] = (3e5, 1e6, 3e6)
MAX_WORKERS: int = 6
SEED_DR2: int = 2026120402

_CTX: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _CTX.clear()
    _CTX.update(payload)


def _run_cell(cfg: dict[str, Any]) -> dict[str, Any]:
    sigs = _CTX["signals_full"] if cfg["lens"] == "full" else _CTX["signals_exbse"]
    pol = ExtendedBPolicy(
        m=100,
        h=5,
        exit_mode="percentile",
        exit_q=0.30,
        capital=float(cfg["capital"]),
        rebal_band=cfg["band"],
        rebal_freq=int(cfg["rebal_freq"]),
        rebal_min_fee_aware=bool(cfg["min_fee_aware"]),
        rebal_reverse=bool(cfg["rebal_reverse"]),
    )
    d, _, st = run_extended_b_ledger(
        None,
        None,
        pol,
        prepared=_CTX["prepared"],
        precomputed_signals=sigs,
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
    )
    r = d["return_"].to_numpy(dtype=np.float64)
    ep_mask = (d["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d["date"] <= pd.Timestamp(EX_EPISODE_END))
    g_full = geometric_summary(r)
    g_exep = geometric_summary(r[~ep_mask.to_numpy()])
    return {
        **cfg,
        "full_cagr": g_full["cagr"],
        "full_log_growth": g_full["log_growth"],
        "full_mdd": g_full["mdd"],
        "full_calmar": g_full["calmar"],
        "full_sharpe": g_full["sharpe"],
        "exep_cagr": g_exep["cagr"],
        "exep_log_growth": g_exep["log_growth"],
        "exep_mdd": g_exep["mdd"],
        "exep_calmar": g_exep["calmar"],
        "exep_sharpe": g_exep["sharpe"],
        "annual_turnover": float(st["annual_turnover"]),
        "weighted_rt_bps": float(st["weighted_rt_bps"]),
        "rebal_trims": int(st["rebal_trims"]),
        "rebal_adds": int(st["rebal_adds"]),
        "rebal_min_fee_skips": int(st["rebal_min_fee_skips"]),
        "min_fee_cost_share": float(st["min_fee_cost_share"]),
        "mean_weight_cv": float(st["mean_weight_cv"]),
        "mean_effective_n": float(st["mean_effective_n"]),
        "daily_df": d,
    }


def compute_fernholz_gamma_star(panel_work: Any, d_drift: pd.DataFrame) -> dict[str, float]:
    """Estimate theoretical Fernholz excess growth rate gamma* = 0.5 * (mean_i(sigma_i^2) - sigma_p^2)."""
    r_p = d_drift["return_"].to_numpy(dtype=np.float64)
    var_p_ann = float(np.var(r_p, ddof=1) * TRADING_DAYS_PER_YEAR_CN)
    sub = panel_work.filter((panel_work["date"] >= dt.date(2022, 1, 1)) & panel_work["vol20"].is_finite())
    # Daily vol20^2 * 242 averaged across cross-section
    v20 = sub["vol20"].to_numpy()
    mean_var_i_ann = float(np.mean(v20 * v20) * TRADING_DAYS_PER_YEAR_CN)
    gamma_ann = 0.5 * (mean_var_i_ann - var_p_ann)
    return {
        "mean_stock_var_ann": mean_var_i_ann,
        "port_var_ann": var_p_ann,
        "gamma_star_ann": gamma_ann,
        "gamma_star_bp_d": gamma_ann / TRADING_DAYS_PER_YEAR_CN * 1e4,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR2] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()

    cfgs: list[dict[str, Any]] = []
    # 15 core cells: 5 bands x 3 capitals (min_fee_aware=True, rebal_freq=5)
    for cap in CAP_GRID:
        for b in BAND_GRID:
            cfgs.append(
                {
                    "tag": f"core_C{cap/1e6:.1f}M_b{'inf' if not math.isfinite(b) else int(b*100)}",
                    "lens": "full",
                    "capital": cap,
                    "band": b,
                    "rebal_freq": 5,
                    "min_fee_aware": True,
                    "rebal_reverse": False,
                }
            )
    # ex-BSE for 1M drift & band=50% & band=0%
    for b in (0.0, 0.25, 0.50, 1.00, float("inf")):
        cfgs.append(
            {
                "tag": f"exbse_C1.0M_b{'inf' if not math.isfinite(b) else int(b*100)}",
                "lens": "ex_bse",
                "capital": 1e6,
                "band": b,
                "rebal_freq": 5,
                "min_fee_aware": True,
                "rebal_reverse": False,
            }
        )
    # Diagnostics at 1M: min_fee_aware=False, daily rebal (freq=1), reverse sign control
    for b in (0.0, 0.25, 0.50, 1.00):
        cfgs.append(
            {
                "tag": f"nofeeaware_C1.0M_b{int(b*100)}",
                "lens": "full",
                "capital": 1e6,
                "band": b,
                "rebal_freq": 5,
                "min_fee_aware": False,
                "rebal_reverse": False,
            }
        )
    cfgs.append(
        {
            "tag": "daily_C1.0M_b50",
            "lens": "full",
            "capital": 1e6,
            "band": 0.50,
            "rebal_freq": 1,
            "min_fee_aware": True,
            "rebal_reverse": False,
        }
    )
    cfgs.append(
        {
            "tag": "reverse_C1.0M_b50",
            "lens": "full",
            "capital": 1e6,
            "band": 0.50,
            "rebal_freq": 5,
            "min_fee_aware": True,
            "rebal_reverse": True,
        }
    )

    workers = recommended_pool_workers(max_workers=MAX_WORKERS)
    payload = {
        "prepared": bundle["prepared"],
        "signals_full": bundle["signals_full"],
        "signals_exbse": bundle["signals_exbse"],
    }
    print(f"[DR2] Running {len(cfgs)} ledger cells with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(payload,)) as ex:
        res_list = list(ex.map(_run_cell, cfgs))

    by_tag = {r["tag"]: r for r in res_list}

    # Frozen Primary comparison: (1M, band=50%) vs (1M, drift band=inf) on Full, ex-BSE, ex-2024-09..11
    d_prim_full = by_tag["core_C1.0M_b50"]["daily_df"]
    d_drift_full = by_tag["core_C1.0M_binf"]["daily_df"]
    d_prim_exbse = by_tag["exbse_C1.0M_b50"]["daily_df"]
    d_drift_exbse = by_tag["exbse_C1.0M_binf"]["daily_df"]

    def _paired_log_growth(df_a: pd.DataFrame, df_b: pd.DataFrame, mask: np.ndarray | None = None) -> dict[str, Any]:
        ra = df_a["return_"].to_numpy(dtype=np.float64)
        rb = df_b["return_"].to_numpy(dtype=np.float64)
        if mask is not None:
            ra = ra[mask]
            rb = rb[mask]
        la = np.log1p(np.maximum(ra, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        lb = np.log1p(np.maximum(rb, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        return paired_stationary_bootstrap_mean_diff(la, lb, mean_block=20.0, n_boot=5000, seed=SEED_DR2)

    ep_mask = ((d_prim_full["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d_prim_full["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()
    p_full = _paired_log_growth(d_prim_full, d_drift_full)
    p_exbse = _paired_log_growth(d_prim_exbse, d_drift_exbse)
    p_exep = _paired_log_growth(d_prim_full, d_drift_full, mask=~ep_mask)

    dg_full = p_full["mean_diff"]
    dg_exep = p_exep["mean_diff"]
    if dg_full > 0 and p_full["p_two_sided"] < 0.05 and dg_exep > 0 and p_exep["p_two_sided"] < 0.05:
        verdict = "POSITIVE_REBAL_GAIN"
    elif dg_full > 0 or dg_exep > 0:
        verdict = "POSITIVE_NS"
    else:
        verdict = "NEGATIVE_OR_COST_EATEN"

    fernholz = compute_fernholz_gamma_star(bundle["work"], d_drift_full)

    # Save grid CSV (without daily_df)
    meta_rows = [{k: v for k, v in r.items() if k != "daily_df"} for r in res_list]
    pd.DataFrame(meta_rows).to_csv(RESULTS_DIR / "dr2_grid.csv", index=False)

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr2_end")
    rss_now = tree_rss_gib()

    summary = {
        "test_id": "DR2",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "primary_full": p_full,
        "primary_exbse": p_exbse,
        "primary_exep": p_exep,
        "fernholz_gamma_star": fernholz,
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening returns table
    ret_rows = (
        summarize_three_lens_returns(d_prim_full, d_prim_exbse, variant="Rebal B (1M, band=50%, Primary)")
        + summarize_three_lens_returns(d_drift_full, d_drift_exbse, variant="Drift B (1M, band=∞)")
        + summarize_three_lens_returns(by_tag["core_C1.0M_b0"]["daily_df"], by_tag["exbse_C1.0M_b0"]["daily_df"], variant="Rebal B (1M, band=0%)")
        + summarize_three_lens_returns(by_tag["reverse_C1.0M_b50"]["daily_df"], None, variant="Reverse Rebal Sign Control (1M, 50%)")
    )
    ret_md = format_three_lens_returns_table(ret_rows)

    lines = [
        "# DR2 — (s,S) Rebalanced Module B Report",
        "",
        f"- **Verdict:** **`{verdict}`** (Frozen primary `1M, band=50%` vs `drift-B`: Full `Δg = {dg_full:+.2%}` [`p={p_full['p_two_sided']:.4f}`], `ex-BSE Δg = {p_exbse['mean_diff']:+.2%}` [`p={p_exbse['p_two_sided']:.4f}`], `ex-2024-09..11 Δg = {dg_exep:+.2%}` [`p={p_exep['p_two_sided']:.4f}`]).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR2/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary Test (`1M RMB, band = 50%` vs `drift-B`)",
        "",
        "| Lens | Rebal B `g` | Drift B `g` | `Δ Log-Growth (×242)` | Boot SE | 95% CI | 2-sided `p` |",
        "|---|---:|---:|---:|---:|---|---:|",
        f"| **Full** | {p_full['mean_a']:+.2%} | {p_full['mean_b']:+.2%} | **{p_full['mean_diff']:+.2%}** | {p_full['boot_se']:.2%} | [{p_full['boot_ci95_lo']:+.2%}, {p_full['boot_ci95_hi']:+.2%}] | {p_full['p_two_sided']:.4f} |",
        f"| **ex-BSE** | {p_exbse['mean_a']:+.2%} | {p_exbse['mean_b']:+.2%} | **{p_exbse['mean_diff']:+.2%}** | {p_exbse['boot_se']:.2%} | [{p_exbse['boot_ci95_lo']:+.2%}, {p_exbse['boot_ci95_hi']:+.2%}] | {p_exbse['p_two_sided']:.4f} |",
        f"| **ex-2024-09..11** | {p_exep['mean_a']:+.2%} | {p_exep['mean_b']:+.2%} | **{p_exep['mean_diff']:+.2%}** | {p_exep['boot_se']:.2%} | [{p_exep['boot_ci95_lo']:+.2%}, {p_exep['boot_ci95_hi']:+.2%}] | {p_exep['p_two_sided']:.4f} |",
        "",
        "## 3. Full Surface (`Capital × Band`, Min-Fee Aware) & Diagnostics",
        "",
        "| Capital | Band | Full `g` | `Δg` vs Drift | ex-ep `g` | ex-ep `Δg` | MDD | Calmar | Ann TO | Rebal Trims/Adds | Min-Fee Skips | Wt CV |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cap in CAP_GRID:
        ref = by_tag[f"core_C{cap/1e6:.1f}M_binf"]
        for b in BAND_GRID:
            r = by_tag[f"core_C{cap/1e6:.1f}M_b{'inf' if not math.isfinite(b) else int(b*100)}"]
            b_lbl = "∞ (Drift)" if not math.isfinite(b) else f"{int(b*100)}%"
            lines.append(
                f"| {cap/1e6:.1f}M | {b_lbl} | {r['full_log_growth']:+.2%} | {r['full_log_growth']-ref['full_log_growth']:+.2%} | "
                f"{r['exep_log_growth']:+.2%} | {r['exep_log_growth']-ref['exep_log_growth']:+.2%} | "
                f"{r['full_mdd']:+.2%} | {r['full_calmar']:+.2f} | {r['annual_turnover']:.2f}x | "
                f"{r['rebal_trims']}/{r['rebal_adds']} | {r['rebal_min_fee_skips']} | {r['mean_weight_cv']:.3f} |"
            )

    r_no = by_tag["nofeeaware_C1.0M_b50"]
    r_no0 = by_tag["nofeeaware_C1.0M_b0"]
    r_day = by_tag["daily_C1.0M_b50"]
    r_rev = by_tag["reverse_C1.0M_b50"]
    ref1 = by_tag["core_C1.0M_binf"]
    lines.extend(
        [
            "",
            "## 4. Mechanism & Sensitivity Diagnostics (1M RMB)",
            "",
            f"- **Fernholz theoretical excess growth rate `γ*`:** `mean_i(σ_i²) = {fernholz['mean_stock_var_ann']:.3f}`, `σ_p² = {fernholz['port_var_ann']:.3f}` → **`γ* = {fernholz['gamma_star_ann']:+.2%}/yr` (`{fernholz['gamma_star_bp_d']:+.2f} bp/d`)**.",
            f"- **Min-fee awareness (`1M, band=50%`):** Aware Full `g = {by_tag['core_C1.0M_b50']['full_log_growth']:+.2%}` (TO `{by_tag['core_C1.0M_b50']['annual_turnover']:.2f}x`, min-fee cost share `{by_tag['core_C1.0M_b50']['min_fee_cost_share']*100:.1f}%`) vs Unaware Full `g = {r_no['full_log_growth']:+.2%}` (TO `{r_no['annual_turnover']:.2f}x`, min-fee cost share `{r_no['min_fee_cost_share']*100:.1f}%`). At `band=0%`: Aware `{by_tag['core_C1.0M_b0']['full_log_growth']:+.2%}` vs Unaware `{r_no0['full_log_growth']:+.2%}` (min-fee cost share `{r_no0['min_fee_cost_share']*100:.1f}%`).",
            f"- **Daily check (`rebal_freq=1, band=50%, 1M`):** Full `g = {r_day['full_log_growth']:+.2%}` (`Δg = {r_day['full_log_growth']-ref1['full_log_growth']:+.2%}`), ex-ep `Δg = {r_day['exep_log_growth']-ref1['exep_log_growth']:+.2%}`, TO `{r_day['annual_turnover']:.2f}x`.",
            f"- **Reverse sign control (`rebal_reverse=True, band=50%, 1M`):** Full `g = {r_rev['full_log_growth']:+.2%}` (`Δg = {r_rev['full_log_growth']-ref1['full_log_growth']:+.2%}`), ex-ep `Δg = {r_rev['exep_log_growth']-ref1['exep_log_growth']:+.2%}`.",
            "",
            "## 5. Artifacts",
            "",
            f"- [`dr2_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR2/results/dr2_summary.json)",
            f"- [`dr2_grid.csv`](file:///D:/quant/research_reframe/l7/dr/DR2/results/dr2_grid.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR2",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "delta_g_full_1M_b50": dg_full,
            "p_full_1M_b50": p_full["p_two_sided"],
            "delta_g_exbse_1M_b50": p_exbse["mean_diff"],
            "delta_g_exep_1M_b50": dg_exep,
            "p_exep_1M_b50": p_exep["p_two_sided"],
            "fernholz_gamma_star_ann": fernholz["gamma_star_ann"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O3 1.1+3.1)",
        category="组合再平衡/(s,S)库存",
        content="DR2 (s,S)再平衡B方案：偏离1/M超band∈{0,25,50,100}%时再平衡回等权(5元最低佣金感知)，跨资本{0.3M,1M,3M}对比漂移B",
        status="已测-有效" if verdict == "POSITIVE_REBAL_GAIN" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR2 {verdict}: 1M band=50% vs 漂移B Full Δg={dg_full:+.2%}(p={p_full['p_two_sided']:.4f}), "
            f"ex-BSE Δg={p_exbse['mean_diff']:+.2%}, ex-24-09..11 Δg={dg_exep:+.2%}(p={p_exep['p_two_sided']:.4f}); "
            f"Fernholz理论γ*={fernholz['gamma_star_ann']:+.2%}/年"
        ),
        next_step="判断是否在B账本叠加(s,S)再平衡",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR2 (s,S)等权再平衡B方案(band 0-100% × 0.3M/1M/3M)",
        ideas=idea_id,
        metric="1M band=50% vs 漂移B 配对Δ对数增长(×242, 平稳自助p)",
        result=(
            f"Full Δg={dg_full:+.2%}(p={p_full['p_two_sided']:.4f}), ex-BSE Δg={p_exbse['mean_diff']:+.2%}, "
            f"ex-ep Δg={dg_exep:+.2%}(p={p_exep['p_two_sided']:.4f})"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR2] Complete in {elapsed:.1f}s | Verdict={verdict} | Δg_full={dg_full:+.2%} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
