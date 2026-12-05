"""DR5: Review Interval Sweep (H in {1, 2, 3, 5, 10}, O2 R3 P-F Inspection Interval).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR5\\PREREG.md`.
Sweeps B exit review interval H in {1, 2, 3, 5, 10} (entry/backfill rule unchanged; H=5 exact Primary B),
plus decoupled entry_h=5 sensitivity and empirical P->F interval diagnostic.
Frozen primary: Delta log-growth for H=1 vs H=5.
2022-2024 is already spent -> descriptive / candidate-only.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import json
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

DR5_DIR = REFRAME_ROOT / "l7" / "dr" / "DR5"
RESULTS_DIR = DR5_DIR / "results"
PREREG_PATH = DR5_DIR / "PREREG.md"
REPORT_PATH = DR5_DIR / "REPORT.md"

H_GRID: tuple[int, ...] = (1, 2, 3, 5, 10)
MAX_WORKERS: int = 6
SEED_DR5: int = 2026120405

_CTX: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _CTX.clear()
    _CTX.update(payload)


def _run_cell(args: tuple[str, str, int, int | None]) -> dict[str, Any]:
    mode, lens_tag, h_val, entry_h = args
    sigs = _CTX["signals_full"] if lens_tag == "full" else _CTX["signals_exbse"]
    pol = ExtendedBPolicy(m=100, h=h_val, entry_h=entry_h, exit_mode="percentile", exit_q=0.30, capital=1e6)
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
        "mode": mode,
        "lens": lens_tag,
        "H": h_val,
        "entry_h": h_val if entry_h is None else entry_h,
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
        "mean_cash_frac": float(st["mean_cash_frac"]),
        "mean_positions": float(st["mean_positions"]),
        "daily_df": d,
    }


def measure_pf_interval(dates: pd.DatetimeIndex, signals: dict[pd.Timestamp, list[int]]) -> dict[str, float]:
    """O2 R3 diagnostic: empirical P->F interval (days from first crossing below 50th pct to bottom 30%)
    for top-100 entrants tracked daily."""
    sig_dates = sorted(signals.keys())
    # Build daily rank_pct map (1.0 = best, 0.0 = worst)
    rank_pct_by_day: list[dict[int, float]] = []
    for d in sig_dates:
        rk = signals[d]
        n = max(len(rk), 1)
        rank_pct_by_day.append({s: 1.0 - (j + 1) / n for j, s in enumerate(rk)})

    pf_gaps: list[int] = []
    # Sample every 5th day's Top-100 entrants and track forward up to 60 trading days
    for t0 in range(0, len(sig_dates) - 20, 5):
        entrants = signals[sig_dates[t0]][:100]
        for sym in entrants:
            p_day: int | None = None
            for dt_k in range(1, min(61, len(sig_dates) - t0)):
                rp = rank_pct_by_day[t0 + dt_k].get(sym, None)
                if rp is None:
                    continue
                if p_day is None and rp < 0.50:
                    p_day = dt_k
                if p_day is not None and rp < 0.30:
                    pf_gaps.append(dt_k - p_day)
                    break

    arr = np.array(pf_gaps, dtype=np.float64)
    med = float(np.median(arr)) if len(arr) else float("nan")
    return {
        "n_pf_events": int(len(arr)),
        "pf_median_days": med,
        "pf_mean_days": float(np.mean(arr)) if len(arr) else float("nan"),
        "pf_p25_days": float(np.quantile(arr, 0.25)) if len(arr) else float("nan"),
        "pf_p75_days": float(np.quantile(arr, 0.75)) if len(arr) else float("nan"),
        "pf_frac_zero_day": float(np.mean(arr == 0)) if len(arr) else float("nan"),
        "implied_h_star": max(1, int(round(med / 2.0))) if np.isfinite(med) else 1,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR5] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()
    pf_diag = measure_pf_interval(bundle["dates"], bundle["signals_full"])

    tasks: list[tuple[str, str, int, int | None]] = []
    for h_val in H_GRID:
        tasks.append(("unified", "full", h_val, None))
        tasks.append(("unified", "ex_bse", h_val, None))
        tasks.append(("decoupled_e5", "full", h_val, 5))

    workers = recommended_pool_workers(max_workers=MAX_WORKERS)
    payload = {
        "prepared": bundle["prepared"],
        "signals_full": bundle["signals_full"],
        "signals_exbse": bundle["signals_exbse"],
    }
    print(f"[DR5] Running {len(tasks)} ledger runs with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(payload,)) as ex:
        res_list = list(ex.map(_run_cell, tasks))

    by_key = {(r["mode"], r["lens"], r["H"]): r for r in res_list}

    def _paired_lg(df_a: pd.DataFrame, df_b: pd.DataFrame, mask: np.ndarray | None = None) -> dict[str, Any]:
        ra = df_a["return_"].to_numpy(dtype=np.float64)
        rb = df_b["return_"].to_numpy(dtype=np.float64)
        if mask is not None:
            ra, rb = ra[mask], rb[mask]
        la = np.log1p(np.maximum(ra, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        lb = np.log1p(np.maximum(rb, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        return paired_stationary_bootstrap_mean_diff(la, lb, mean_block=20.0, n_boot=5000, seed=SEED_DR5)

    d_h1_f = by_key[("unified", "full", 1)]["daily_df"]
    d_h5_f = by_key[("unified", "full", 5)]["daily_df"]
    d_h1_b = by_key[("unified", "ex_bse", 1)]["daily_df"]
    d_h5_b = by_key[("unified", "ex_bse", 5)]["daily_df"]
    ep_mask = ((d_h1_f["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d_h1_f["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()

    p_full = _paired_lg(d_h1_f, d_h5_f)
    p_exbse = _paired_lg(d_h1_b, d_h5_b)
    p_exep = _paired_lg(d_h1_f, d_h5_f, mask=~ep_mask)

    d_h1_dec = by_key[("decoupled_e5", "full", 1)]["daily_df"]
    p_dec_full = _paired_lg(d_h1_dec, d_h5_f)
    p_dec_exep = _paired_lg(d_h1_dec, d_h5_f, mask=~ep_mask)

    dg_f = p_full["mean_diff"]
    dg_e = p_exep["mean_diff"]
    if dg_f > 0 and p_full["p_two_sided"] < 0.05 and dg_e > 0 and p_exep["p_two_sided"] < 0.05:
        verdict = "H1_BEATS_H5"
    else:
        verdict = "H1_WORSE_OR_FLAT"

    meta_rows = [{k: v for k, v in r.items() if k != "daily_df"} for r in res_list]
    pd.DataFrame(meta_rows).to_csv(RESULTS_DIR / "dr5_sweep.csv", index=False)

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr5_end")
    rss_now = tree_rss_gib()

    summary = {
        "test_id": "DR5",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "pf_interval": pf_diag,
        "primary_h1_vs_h5_full": p_full,
        "primary_h1_vs_h5_exbse": p_exbse,
        "primary_h1_vs_h5_exep": p_exep,
        "decoupled_h1_vs_h5_full": p_dec_full,
        "decoupled_h1_vs_h5_exep": p_dec_exep,
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening returns table across all 5 unified H values
    ret_rows = []
    for h_val in H_GRID:
        ret_rows.extend(
            summarize_three_lens_returns(
                by_key[("unified", "full", h_val)]["daily_df"],
                by_key[("unified", "ex_bse", h_val)]["daily_df"],
                variant=f"B Review H={h_val}" + (" (Primary Ref)" if h_val == 5 else ""),
            )
        )
    ret_md = format_three_lens_returns_table(ret_rows)

    lines = [
        "# DR5 — Review Interval Sweep Report (`H ∈ {1, 2, 3, 5, 10}`)",
        "",
        f"- **Verdict:** **`{verdict}`** (Frozen primary `H=1` vs `H=5`: Full `Δg = {dg_f:+.2%}` [`p={p_full['p_two_sided']:.4f}`], `ex-BSE Δg = {p_exbse['mean_diff']:+.2%}` [`p={p_exbse['p_two_sided']:.4f}`], `ex-2024-09..11 Δg = {dg_e:+.2%}` [`p={p_exep['p_two_sided']:.4f}`]).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR5/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary Test (`H=1` vs `H=5`)",
        "",
        "| Mode / Lens | `H=1` Log-Growth | `H=5` Log-Growth | `Δ Log-Growth (×242)` | Boot SE | 95% CI | 2-sided `p` |",
        "|---|---:|---:|---:|---:|---|---:|",
        f"| **Unified — Full** | {p_full['mean_a']:+.2%} | {p_full['mean_b']:+.2%} | **{p_full['mean_diff']:+.2%}** | {p_full['boot_se']:.2%} | [{p_full['boot_ci95_lo']:+.2%}, {p_full['boot_ci95_hi']:+.2%}] | {p_full['p_two_sided']:.4f} |",
        f"| **Unified — ex-BSE** | {p_exbse['mean_a']:+.2%} | {p_exbse['mean_b']:+.2%} | **{p_exbse['mean_diff']:+.2%}** | {p_exbse['boot_se']:.2%} | [{p_exbse['boot_ci95_lo']:+.2%}, {p_exbse['boot_ci95_hi']:+.2%}] | {p_exbse['p_two_sided']:.4f} |",
        f"| **Unified — ex-2024-09..11** | {p_exep['mean_a']:+.2%} | {p_exep['mean_b']:+.2%} | **{p_exep['mean_diff']:+.2%}** | {p_exep['boot_se']:.2%} | [{p_exep['boot_ci95_lo']:+.2%}, {p_exep['boot_ci95_hi']:+.2%}] | {p_exep['p_two_sided']:.4f} |",
        f"| Decoupled (`entry_h=5`) — Full | {p_dec_full['mean_a']:+.2%} | {p_dec_full['mean_b']:+.2%} | {p_dec_full['mean_diff']:+.2%} | {p_dec_full['boot_se']:.2%} | [{p_dec_full['boot_ci95_lo']:+.2%}, {p_dec_full['boot_ci95_hi']:+.2%}] | {p_dec_full['p_two_sided']:.4f} |",
        f"| Decoupled (`entry_h=5`) — ex-2024-09..11 | {p_dec_exep['mean_a']:+.2%} | {p_dec_exep['mean_b']:+.2%} | {p_dec_exep['mean_diff']:+.2%} | {p_dec_exep['boot_se']:.2%} | [{p_dec_exep['boot_ci95_lo']:+.2%}, {p_dec_exep['boot_ci95_hi']:+.2%}] | {p_dec_exep['p_two_sided']:.4f} |",
        "",
        "## 3. Full `H ∈ {1, 2, 3, 5, 10}` Comparison (Unified & Decoupled) & P–F Interval Diagnostic",
        "",
        "| Mode | `H` | Full `g` | ex-BSE `g` | ex-ep `g` | Full MDD | Calmar | Ann TO | RT (bps) | Cash Drag |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("unified", "decoupled_e5"):
        for h_val in H_GRID:
            r = by_key[(mode, "full", h_val)]
            exb_g = by_key[("unified", "ex_bse", h_val)]["full_log_growth"] if mode == "unified" else float("nan")
            exb_s = f"{exb_g:+.2%}" if np.isfinite(exb_g) else "—"
            lines.append(
                f"| {mode} | {h_val} | {r['full_log_growth']:+.2%} | {exb_s} | {r['exep_log_growth']:+.2%} | "
                f"{r['full_mdd']:+.2%} | {r['full_calmar']:+.2f} | {r['annual_turnover']:.2f}x | "
                f"{r['weighted_rt_bps']:.1f} | {r['mean_cash_frac']*100:.1f}% |"
            )

    lines.extend(
        [
            "",
            f"- **Empirical P–F Interval (50th pct → bottom 30%, `n = {pf_diag['n_pf_events']}` events):** median = `{pf_diag['pf_median_days']:.1f}` days (mean `{pf_diag['pf_mean_days']:.2f}`, IQR `[{pf_diag['pf_p25_days']:.0f}, {pf_diag['pf_p75_days']:.0f}]`, zero-day direct jumps `{pf_diag['pf_frac_zero_day']*100:.1f}%`) → O2 R3 implied `H* = {pf_diag['implied_h_star']}` days.",
            "",
            "## 4. Artifacts",
            "",
            f"- [`dr5_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR5/results/dr5_summary.json)",
            f"- [`dr5_sweep.csv`](file:///D:/quant/research_reframe/l7/dr/DR5/results/dr5_sweep.csv)",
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
            "test_id": "DR5",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "delta_g_h1_vs_h5_full": dg_f,
            "p_h1_vs_h5_full": p_full["p_two_sided"],
            "delta_g_h1_vs_h5_exep": dg_e,
            "p_h1_vs_h5_exep": p_exep["p_two_sided"],
            "pf_median_days": pf_diag["pf_median_days"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O2 R3)",
        category="离场频率/P-F间隔",
        content="DR5 B方案退出检查周期扫描：H∈{1,2,3,5,10}日(入场/补仓规则不变)及P→F间隔测量，主检验H=1 vs H=5对数增长差",
        status="已测-有效" if verdict == "H1_BEATS_H5" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR5 {verdict}: H=1 vs H=5 Full Δg={dg_f:+.2%}(p={p_full['p_two_sided']:.4f}), "
            f"ex-BSE Δg={p_exbse['mean_diff']:+.2%}, ex-ep Δg={dg_e:+.2%}(p={p_exep['p_two_sided']:.4f}); "
            f"P-F中位间隔={pf_diag['pf_median_days']:.1f}天"
        ),
        next_step="确定B方案最优检查周期H",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR5 B方案退出检查间隔扫描(H∈{1,2,3,5,10} + P-F间隔)",
        ideas=idea_id,
        metric="H=1 vs H=5 配对Δ对数增长(×242, 平稳自助p)",
        result=(
            f"Full Δg={dg_f:+.2%}(p={p_full['p_two_sided']:.4f}), ex-BSE Δg={p_exbse['mean_diff']:+.2%}, "
            f"ex-ep Δg={dg_e:+.2%}(p={p_exep['p_two_sided']:.4f})"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR5] Complete in {elapsed:.1f}s | Verdict={verdict} | Δg_full={dg_f:+.2%} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
