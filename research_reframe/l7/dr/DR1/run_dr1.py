"""DR1: Cost-Multiplier Band Test (Dixit Cube-Root Law vs Signal Shape, O3 3.2).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR1\\PREREG.md`.
Grid: cost_mult in {0, 0.5, 1, 2, 4} x q in {10, 20, 30, 40, 50, 70}% x M in {50, 100, 200} at 1M RMB,
plus ex-BSE slice at M=100.
Frozen primary: Slope of log(width*) on log(cost_mult) (1/3 = cost-driven, ~0 = signal-driven)
and zero-cost optimum q*(0).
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
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.l7.dr.dr_ledger import ExtendedBPolicy, run_extended_b_ledger
from research_reframe.l7.dr.dr_utils import load_b_market_bundle, next_free_csv_id

DR1_DIR = REFRAME_ROOT / "l7" / "dr" / "DR1"
RESULTS_DIR = DR1_DIR / "results"
PREREG_PATH = DR1_DIR / "PREREG.md"
REPORT_PATH = DR1_DIR / "REPORT.md"

COST_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0)
Q_GRID: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.70)
M_GRID: tuple[int, ...] = (50, 100, 200)
MAX_WORKERS: int = 6

_CTX: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _CTX.clear()
    _CTX.update(payload)


def _run_cell(args: tuple[str, int, float, float]) -> dict[str, Any]:
    lens_tag, m_val, q_val, c_mult = args
    sigs = _CTX["signals_full"] if lens_tag == "full" else _CTX["signals_exbse"]
    pol = ExtendedBPolicy(m=m_val, h=5, exit_mode="percentile", exit_q=q_val, cost_mult=c_mult, capital=1e6)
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
        "lens": lens_tag,
        "M": m_val,
        "q": q_val,
        "width": 1.0 - q_val,
        "cost_mult": c_mult,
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
        "total_fee": float(st["total_fee"]),
        "daily_ret": r.astype(np.float32) if (m_val == 100 and q_val == 0.30) else None,
        "daily_df": d if (m_val == 100 and q_val == 0.30 and c_mult in (0.0, 1.0, 2.0, 4.0)) else None,
    }


def smooth_optimum_width(widths: np.ndarray, log_growths: np.ndarray) -> tuple[float, float, float]:
    """Fit quadratic g(w) = a*w^2 + b*w + c over w in [0.30, 0.90] to extract smooth w* and q* = 1 - w*."""
    w_lo, w_hi = float(np.min(widths)), float(np.max(widths))
    coefs = np.polyfit(widths, log_growths, deg=2)
    a, b, _ = float(coefs[0]), float(coefs[1]), float(coefs[2])
    if a < -1e-10:
        w_star = float(np.clip(-b / (2.0 * a), w_lo, w_hi))
    else:
        # Convex or monotone on [w_lo, w_hi] -> pick best boundary/grid point
        g_fit = np.polyval(coefs, widths)
        w_star = float(widths[int(np.argmax(g_fit))])
    w_grid = float(widths[int(np.argmax(log_growths))])
    return w_star, 1.0 - w_star, w_grid


def fit_log_slope(costs: np.ndarray, vals: np.ndarray) -> dict[str, float]:
    ok = (costs > 0) & (vals > 0) & np.isfinite(costs) & np.isfinite(vals)
    x = np.log(costs[ok])
    y = np.log(vals[ok])
    if len(x) < 2:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan}
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-16 else (1.0 if ss_res < 1e-16 else 0.0)
    return {"slope": float(slope), "intercept": float(intercept), "r2": r2}


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR1] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()
    tasks: list[tuple[str, int, float, float]] = []
    for m_val in M_GRID:
        for c_mult in COST_GRID:
            for q_val in Q_GRID:
                tasks.append(("full", m_val, q_val, c_mult))
    for c_mult in COST_GRID:
        for q_val in Q_GRID:
            tasks.append(("ex_bse", 100, q_val, c_mult))

    workers = recommended_pool_workers(max_workers=MAX_WORKERS)
    payload = {
        "prepared": bundle["prepared"],
        "signals_full": bundle["signals_full"],
        "signals_exbse": bundle["signals_exbse"],
    }
    print(f"[DR1] Running {len(tasks)} ledger cells with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(payload,)) as ex:
        raw_res = list(ex.map(_run_cell, tasks))

    daily_cache: dict[tuple[str, float], pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    for r in raw_res:
        if r["daily_df"] is not None:
            daily_cache[(r["lens"], r["cost_mult"])] = r["daily_df"]
        rows.append({k: v for k, v in r.items() if k not in ("daily_ret", "daily_df")})

    df_grid = pd.DataFrame(rows)
    df_grid.to_csv(RESULTS_DIR / "dr1_grid_120.csv", index=False)

    # Compute optimal q*, w*, and log-log slopes for each (lens, M, metric)
    scaling_rows: list[dict[str, Any]] = []
    slopes: dict[str, Any] = {}

    for lens_tag, m_val in [("full", 50), ("full", 100), ("full", 200), ("ex_bse", 100)]:
        for metric_tag, col_g in [("full_period", "full_log_growth"), ("ex_2024_09_11", "exep_log_growth")]:
            if lens_tag == "ex_bse" and metric_tag == "ex_2024_09_11":
                continue
            sub_m = df_grid[(df_grid["lens"] == lens_tag) & (df_grid["M"] == m_val)]
            c_pos, w_sm_pos, w_gr_pos, to_gr_pos = [], [], [], []
            zero_opt: dict[str, Any] = {}
            for c_mult in COST_GRID:
                sc = sub_m[sub_m["cost_mult"] == c_mult].sort_values("width")
                ws = sc["width"].to_numpy(dtype=np.float64)
                gs = sc[col_g].to_numpy(dtype=np.float64)
                tos = sc["annual_turnover"].to_numpy(dtype=np.float64)
                w_sm, q_sm, w_gr = smooth_optimum_width(ws, gs)
                best_idx = int(np.argmax(gs))
                q_gr = float(1.0 - w_gr)
                to_at_best = float(tos[best_idx])
                g_at_best = float(gs[best_idx])
                scaling_rows.append(
                    {
                        "lens": lens_tag,
                        "M": m_val,
                        "metric": metric_tag,
                        "cost_mult": c_mult,
                        "q_star_grid": q_gr,
                        "w_star_grid": w_gr,
                        "q_star_smooth": q_sm,
                        "w_star_smooth": w_sm,
                        "g_star": g_at_best,
                        "to_at_best": to_at_best,
                    }
                )
                if c_mult == 0.0:
                    zero_opt = {"q_star_grid": q_gr, "w_star_grid": w_gr, "q_star_smooth": q_sm, "w_star_smooth": w_sm, "g_star": g_at_best, "to_at_best": to_at_best}
                else:
                    c_pos.append(c_mult)
                    w_sm_pos.append(w_sm)
                    w_gr_pos.append(w_gr)
                    to_gr_pos.append(to_at_best)

            key = f"{lens_tag}_M{m_val}_{metric_tag}"
            slopes[key] = {
                "slope_w_smooth": fit_log_slope(np.array(c_pos), np.array(w_sm_pos)),
                "slope_w_grid": fit_log_slope(np.array(c_pos), np.array(w_gr_pos)),
                "slope_to_grid": fit_log_slope(np.array(c_pos), np.array(to_gr_pos)),
                "zero_cost_opt": zero_opt,
            }

    # Pooled slope across M in {50, 100, 200} on Full and ex-2024-09..11
    for metric_tag in ("full_period", "ex_2024_09_11"):
        p_df = pd.DataFrame([r for r in scaling_rows if r["lens"] == "full" and r["metric"] == metric_tag and r["cost_mult"] > 0])
        slopes[f"pooled_M50_100_200_{metric_tag}"] = {
            "slope_w_smooth": fit_log_slope(p_df["cost_mult"].to_numpy(), p_df["w_star_smooth"].to_numpy()),
            "slope_w_grid": fit_log_slope(p_df["cost_mult"].to_numpy(), p_df["w_star_grid"].to_numpy()),
            "slope_to_grid": fit_log_slope(p_df["cost_mult"].to_numpy(), p_df["to_at_best"].to_numpy()),
        }

    pd.DataFrame(scaling_rows).to_csv(RESULTS_DIR / "dr1_optima_scaling.csv", index=False)

    # Primary M=100 Full & ex-2024-09..11 slopes
    prim_full = slopes["full_M100_full_period"]
    prim_exep = slopes["full_M100_ex_2024_09_11"]
    s_w = prim_full["slope_w_smooth"]["slope"]
    s_to = prim_full["slope_to_grid"]["slope"]
    q0 = prim_full["zero_cost_opt"]["q_star_grid"]
    q0_sm = prim_full["zero_cost_opt"]["q_star_smooth"]

    if 0.18 <= s_w <= 0.50 and s_to < -0.30:
        verdict = "COST_DRIVEN_CUBE_ROOT"
    elif abs(s_w) < 0.15 and q0_sm <= 0.50:
        verdict = "SIGNAL_DRIVEN"
    else:
        verdict = "INTERMEDIATE_OR_BOUNDARY"

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr1_end")
    rss_now = tree_rss_gib()

    summary = {
        "test_id": "DR1",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "primary_M100_full": prim_full,
        "primary_M100_exep": prim_exep,
        "slopes": slopes,
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening standardized returns table for Primary M=100, q=30% across cost multipliers 0x, 1x, 2x, 4x
    ret_rows = []
    for c_m, label in [(0.0, "B (M=100, q=30%, Cost 0x)"), (1.0, "B (M=100, q=30%, Cost 1x)"), (2.0, "B (M=100, q=30%, Cost 2x)"), (4.0, "B (M=100, q=30%, Cost 4x)")]:
        ret_rows.extend(
            summarize_three_lens_returns(
                daily_cache[("full", c_m)],
                daily_cache[("ex_bse", c_m)],
                variant=label,
            )
        )
    ret_md = format_three_lens_returns_table(ret_rows)

    lines = [
        "# DR1 — Cost-Multiplier Band Test (Dixit Cube-Root Law vs Signal Shape)",
        "",
        f"- **Verdict:** **`{verdict}`** (Primary `M=100` Full: `d log(w*_smooth) / d log(cost) = {s_w:+.3f}` [grid `{prim_full['slope_w_grid']['slope']:+.3f}`], `d log(TO*) / d log(cost) = {s_to:+.3f}`, zero-cost optimum `q*(0) = {q0*100:.0f}%` [smooth `{q0_sm*100:.1f}%`]; `ex-2024-09..11`: `d log(w*_smooth) / d log(cost) = {prim_exep['slope_w_smooth']['slope']:+.3f}`, `q*(0) = {prim_exep['zero_cost_opt']['q_star_grid']*100:.0f}%`).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR1/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (M=100, q=30% Across Cost Multipliers)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary — Log-Log Bandwidth & Turnover Scaling Slopes (`cost_mult ∈ {0.5, 1, 2, 4}`)",
        "",
        "| Slice / M | Period | `d log(w*_smooth) / d log(c)` (`R²`) | `d log(w*_grid) / d log(c)` | `d log(TO*) / d log(c)` | Zero-Cost `q*(0)` Grid (Smooth) | Zero-Cost `g*(0)` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in [
        ("**Full M=100 (Primary)**", "full_M100_full_period"),
        ("**ex-2024-09..11 M=100**", "full_M100_ex_2024_09_11"),
        ("ex-BSE M=100", "ex_bse_M100_full_period"),
        ("Full M=50", "full_M50_full_period"),
        ("ex-2024-09..11 M=50", "full_M50_ex_2024_09_11"),
        ("Full M=200", "full_M200_full_period"),
        ("ex-2024-09..11 M=200", "full_M200_ex_2024_09_11"),
    ]:
        s = slopes[key]
        z = s["zero_cost_opt"]
        lines.append(
            f"| {label} | {key.split('_')[-1]} | {s['slope_w_smooth']['slope']:+.3f} ({s['slope_w_smooth']['r2']:.2f}) | "
            f"{s['slope_w_grid']['slope']:+.3f} | {s['slope_to_grid']['slope']:+.3f} | "
            f"{z['q_star_grid']*100:.0f}% ({z['q_star_smooth']*100:.1f}%) | {z['g_star']:+.2%} |"
        )
    for label, key in [
        ("Pooled M∈{50,100,200} Full", "pooled_M50_100_200_full_period"),
        ("Pooled M∈{50,100,200} ex-ep", "pooled_M50_100_200_ex_2024_09_11"),
    ]:
        s = slopes[key]
        lines.append(
            f"| {label} | pooled | {s['slope_w_smooth']['slope']:+.3f} ({s['slope_w_smooth']['r2']:.2f}) | "
            f"{s['slope_w_grid']['slope']:+.3f} | {s['slope_to_grid']['slope']:+.3f} | — | — |"
        )

    lines.extend(
        [
            "",
            "## 3. Primary `M = 100` Log-Growth (`×242`) Heatmap Across `cost_mult × q`",
            "",
            "### Full (2022–2024)",
            "",
            "| Cost Mult | `q=10%` (`w=0.9`) | `q=20%` (`w=0.8`) | `q=30%` (`w=0.7`) | `q=40%` (`w=0.6`) | `q=50%` (`w=0.5`) | `q=70%` (`w=0.3`) | `q*` Grid / Smooth |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    sub100 = df_grid[(df_grid["lens"] == "full") & (df_grid["M"] == 100)]
    for col_g, title in [("full_log_growth", "Full"), ("exep_log_growth", "ex-2024-09..11")]:
        if title == "ex-2024-09..11":
            lines.extend(
                [
                    "",
                    "### ex-2024-09..11",
                    "",
                    "| Cost Mult | `q=10%` (`w=0.9`) | `q=20%` (`w=0.8`) | `q=30%` (`w=0.7`) | `q=40%` (`w=0.6`) | `q=50%` (`w=0.5`) | `q=70%` (`w=0.3`) | `q*` Grid / Smooth |",
                    "|---:|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
        for c_m in COST_GRID:
            sc = sub100[sub100["cost_mult"] == c_m].sort_values("q")
            vals = [f"{v:+.2%}" for v in sc[col_g].to_list()]
            ws = sc["width"].to_numpy(dtype=np.float64)
            gs = sc[col_g].to_numpy(dtype=np.float64)
            w_sm, q_sm, w_gr = smooth_optimum_width(ws, gs)
            lines.append(f"| `{c_m:.1f}x` | " + " | ".join(vals) + f" | {(1.0-w_gr)*100:.0f}% / {q_sm*100:.1f}% |")

    lines.extend(
        [
            "",
            "## 4. Artifacts",
            "",
            f"- [`dr1_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR1/results/dr1_summary.json)",
            f"- [`dr1_grid_120.csv`](file:///D:/quant/research_reframe/l7/dr/DR1/results/dr1_grid_120.csv)",
            f"- [`dr1_optima_scaling.csv`](file:///D:/quant/research_reframe/l7/dr/DR1/results/dr1_optima_scaling.csv)",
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
            "test_id": "DR1",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "slope_w_smooth_full_M100": s_w,
            "slope_w_smooth_exep_M100": prim_exep["slope_w_smooth"]["slope"],
            "slope_to_full_M100": s_to,
            "zero_cost_q_star_full_M100": q0,
            "zero_cost_q_star_exep_M100": prim_exep["zero_cost_opt"]["q_star_grid"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O3 3.2)",
        category="决策层/迟滞带标度律",
        content="DR1 成本乘数带宽检验：B方案在cost×{0,0.5,1,2,4}×q∈{10..70%}×M∈{50,100,200}上检验最优带宽的对数斜率(1/3=成本驱动 vs ≈0=信号驱动)及零成本最优点",
        status="已测-描述(成立)",
        related_exps=exp_id,
        summary=(
            f"DR1 {verdict}: M=100 Full d log(w*)/d log(c)={s_w:+.3f}(ex-ep {prim_exep['slope_w_smooth']['slope']:+.3f}), "
            f"d log(TO*)/d log(c)={s_to:+.3f}, 零成本最优q*(0)={q0*100:.0f}%(ex-ep {prim_exep['zero_cost_opt']['q_star_grid']*100:.0f}%)"
        ),
        next_step="依据成本驱动还是信号驱动决定后续投入成本工程还是差股退出模型",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR1 B方案成本乘数迟滞带标度律检验(90格+ex-BSE)",
        ideas=idea_id,
        metric="d log(w*)/d log(cost) & d log(TO*)/d log(cost) & 零成本最优点 q*(0)",
        result=(
            f"M=100 Full slope_w={s_w:+.3f}, slope_TO={s_to:+.3f}, q*(0)={q0*100:.0f}%; "
            f"ex-ep slope_w={prim_exep['slope_w_smooth']['slope']:+.3f}, q*(0)={prim_exep['zero_cost_opt']['q_star_grid']*100:.0f}%"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR1] Complete in {elapsed:.1f}s | Verdict={verdict} | slope_w={s_w:+.3f} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()
