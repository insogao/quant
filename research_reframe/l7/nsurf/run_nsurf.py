"""L7 S1 (E023): Holding-count (N) surface for V0 and V4 via unmodified decision_v3.

Strictly follows `D:\\quant\\research_reframe\\l7\\nsurf\\PREREG.md`.
- Descriptive only (2022–2024 is spent; picks NO "best N").
- Grid: V0 (H=5, 2N) & V4 (H=10, 2N) x N in {20, 30, 50, 75, 100, 150, 200} x capital in {1M, 3M},
  plus cost-free H=5 sleeves reference column across N in {20..200}.
- Standing metrics via `common.report.geometric_summary`: CAGR, log-growth (x242), arith bp/d,
  sigma^2/2 vol drag (bp/d), MDD, Calmar, Sharpe, annual turnover, cost drag, lot skips, min-fee share.
- Adjacent-N plateau flatness test via paired stationary bootstrap (mean_block=20, B=5,000).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults()

import datetime as dt
import gc
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    POOL_WORKERS,
    REFRAME_ROOT,
    WORKER_POLARS_THREADS,
    assert_max_date_le_2024,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.data import (
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import ledger_o2o_returns, prepare_market, run_preset
from research_reframe.common.logging import append_experiment_csv, log_attempt
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom
from research_reframe.common.stats import (
    paired_stationary_bootstrap_mean_diff,
    stationary_bootstrap_sharpe_diff,
)
from research_reframe.l7.B.run_b import compute_ew_and_ceiling_o2o, precompute_signals_map

NSURF_DIR = REFRAME_ROOT / "l7" / "nsurf"
RESULTS_DIR = NSURF_DIR / "results"
PREREG_PATH = NSURF_DIR / "PREREG.md"
REPORT_PATH = NSURF_DIR / "REPORT.md"

N_GRID: tuple[int, ...] = (20, 30, 50, 75, 100, 150, 200)
CAP_GRID: tuple[float, ...] = (1e6, 3e6)
PRESET_GRID: tuple[str, ...] = ("V0", "V4")
SEED_BOOT = 2026120471

_W_CTX: dict[str, Any] = {}


def _w_init(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _W_CTX.clear()
    _W_CTX.update(payload)


def _worker_cell(args: tuple[str, int, float, bool]) -> dict[str, Any]:
    kind, n_val, cap_val, ex_bse = args
    prepared = _W_CTX["prepared"]
    pred = _W_CTX["pred"]

    if kind == "H5_SLEEVES":
        d, trades, st = run_preset(
            "V0",
            pred,
            prepared=prepared,
            n=n_val,
            capital=cap_val,
            structure="sleeves",
            buffer=False,
            lots=False,
            costfree=True,
            ex_bse=ex_bse,
            record=False,
            max_allowed_date=MAX_ALLOWED_DATE,
        )
        min_fee_order_share = 0.0
    else:
        d, trades, st = run_preset(
            kind,
            pred,
            prepared=prepared,
            n=n_val,
            capital=cap_val,
            costfree=False,
            ex_bse=ex_bse,
            record=True,
            max_allowed_date=MAX_ALLOWED_DATE,
        )
        orders = trades[trades["event"].isin(["buy", "sell"])] if len(trades) else pd.DataFrame()
        min_fee_order_share = (
            float((orders["minimum_premium"] > 1e-12).mean()) if len(orders) else 0.0
        )

    r_c2c = d["return_"].to_numpy(dtype=np.float64)
    r_o2o = ledger_o2o_returns(d)
    prev_nav = d["nav"].shift(1, fill_value=float(cap_val)).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * d["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean() * 252.0)
    tot_cost = float(d["cost"].sum())
    tot_not = float(d["turnover_notional"].sum())
    tot_min_prem = float(d["minimum_premium"].sum())
    cost_drag_bp_d = float((d["cost"].to_numpy(dtype=np.float64) / prev_nav).mean() * 1e4)
    wt_rt_bps = float(2.0 * tot_cost / tot_not * 1e4) if tot_not > 0 else 0.0
    min_fee_cost_share = float(tot_min_prem / tot_cost) if tot_cost > 0 else 0.0

    ex_mask = _W_CTX["ex_ep_mask"]
    g_full = geometric_summary(r_c2c)
    g_ex = geometric_summary(r_c2c[ex_mask])

    return {
        "kind": kind,
        "N": n_val,
        "capital": cap_val,
        "ex_bse": ex_bse,
        "r_c2c": r_c2c.astype(np.float32),
        "r_o2o": r_o2o.astype(np.float32),
        "daily_df": d[["date", "nav", "return_", "turnover_notional", "cost", "minimum_premium"]] if not ex_bse or n_val in (20, 50, 100, 200) else d[["date", "return_"]],
        "full": g_full,
        "ex_ep": g_ex,
        "annual_turnover": ann_to,
        "cost_drag_bp_d": cost_drag_bp_d,
        "weighted_rt_bps": wt_rt_bps,
        "lot_skips": int(st.get("small_lot_buy_orders", 0)),
        "blocked_buy": int(st.get("blocked_buy", 0)),
        "min_fee_cost_share": min_fee_cost_share,
        "min_fee_order_share": min_fee_order_share,
        "mean_positions": float(d["positions"].mean()),
        "mean_cash_frac": float((d["cash"] / d["nav"]).mean()),
    }


def _fmt_pct(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%" if np.isfinite(x) else "n/a"


def _fmt_pct_u(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%" if np.isfinite(x) else "n/a"


def _fmt_f(x: float, d: int = 2, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if signed else f"{x:.{d}f}"


def run_s1_nsurf() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=mkt_cols),
        dt.date(2021, 11, 1),
    )
    assert_max_date_le_2024(panel, "s1_nsurf_panel")
    prepared = prepare_market(panel)
    dates, sid, arrays = prepared
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "s1_nsurf_pred")
    del panel
    gc.collect()

    signals = precompute_signals_map(pred, sid)
    ew_b = compute_ew_and_ceiling_o2o(dates, sid, arrays, signals)
    ledger_dates = ew_b["ledger_dates"]
    ew_o2o = ew_b["ew_o2o"]
    ex_ep_mask = np.array(
        [not (EX_EPISODE_START <= pd.Timestamp(d).date() <= EX_EPISODE_END) for d in ledger_dates],
        dtype=bool,
    )
    del signals, ew_b

    # Tasks: 28 Full net + 28 ex-BSE net + 7 Full H5 sleeves + 7 ex-BSE H5 sleeves = 70 runs
    tasks: list[tuple[str, int, float, bool]] = []
    for preset in PRESET_GRID:
        for cap in CAP_GRID:
            for n_val in N_GRID:
                tasks.append((preset, n_val, cap, False))
                tasks.append((preset, n_val, cap, True))
    for n_val in N_GRID:
        tasks.append(("H5_SLEEVES", n_val, 1e6, False))
        tasks.append(("H5_SLEEVES", n_val, 1e6, True))

    workers = recommended_pool_workers(max_workers=POOL_WORKERS)
    print(f"[S1 nsurf] Running {len(tasks)} ledger evaluations on {workers} workers...", flush=True)
    payload = {
        "prepared": prepared,
        "pred": pred.select("date", "symbol", "prediction"),
        "ex_ep_mask": ex_ep_mask,
    }
    with ProcessPoolExecutor(max_workers=workers, initializer=_w_init, initargs=(payload,)) as ex:
        raw_results = list(ex.map(_worker_cell, tasks))
    print(f"[S1 nsurf] Completed {len(raw_results)} runs in {time.perf_counter()-t0:.1f}s.", flush=True)

    res_map: dict[tuple[str, int, float, bool], dict[str, Any]] = {
        (r["kind"], r["N"], r["capital"], r["ex_bse"]): r for r in raw_results
    }

    # Build clean flat surface table (Full + ex-BSE + ex-2024-09..11)
    surf_rows: list[dict[str, Any]] = []
    for preset in PRESET_GRID:
        for cap in CAP_GRID:
            for n_val in N_GRID:
                rf = res_map[(preset, n_val, cap, False)]
                rb = res_map[(preset, n_val, cap, True)]
                rs = res_map[("H5_SLEEVES", n_val, 1e6, False)]
                ok_f = np.isfinite(rf["r_o2o"]) & np.isfinite(ew_o2o)
                ok_e = ok_f & ex_ep_mask
                ok_sf = np.isfinite(rs["r_o2o"]) & np.isfinite(ew_o2o)
                ok_se = ok_sf & ex_ep_mask
                surf_rows.append(
                    {
                        "preset": preset,
                        "capital": cap,
                        "N": n_val,
                        "buffer_2N": 2 * n_val,
                        "full_cagr": rf["full"]["cagr"],
                        "full_log_growth": rf["full"]["log_growth"],
                        "full_arith_bp_d": rf["full"]["arith_bp_d"],
                        "full_vol_drag_bp_d": rf["full"]["vol_drag_bp_d"],
                        "full_mdd": rf["full"]["mdd"],
                        "full_calmar": rf["full"]["calmar"],
                        "full_sharpe": rf["full"]["sharpe"],
                        "full_ex_o2o_bp": float(np.mean(rf["r_o2o"][ok_f] - ew_o2o[ok_f]) * 1e4),
                        "exbse_cagr": rb["full"]["cagr"],
                        "exbse_log_growth": rb["full"]["log_growth"],
                        "exbse_mdd": rb["full"]["mdd"],
                        "exbse_calmar": rb["full"]["calmar"],
                        "exbse_sharpe": rb["full"]["sharpe"],
                        "ex_ep_cagr": rf["ex_ep"]["cagr"],
                        "ex_ep_log_growth": rf["ex_ep"]["log_growth"],
                        "ex_ep_arith_bp_d": rf["ex_ep"]["arith_bp_d"],
                        "ex_ep_vol_drag_bp_d": rf["ex_ep"]["vol_drag_bp_d"],
                        "ex_ep_mdd": rf["ex_ep"]["mdd"],
                        "ex_ep_calmar": rf["ex_ep"]["calmar"],
                        "ex_ep_sharpe": rf["ex_ep"]["sharpe"],
                        "ex_ep_o2o_bp": float(np.mean(rf["r_o2o"][ok_e] - ew_o2o[ok_e]) * 1e4),
                        "h5_slv_full_cagr": rs["full"]["cagr"],
                        "h5_slv_ex_ep_cagr": rs["ex_ep"]["cagr"],
                        "h5_slv_full_ex_bp": float(np.mean(rs["r_o2o"][ok_sf] - ew_o2o[ok_sf]) * 1e4),
                        "h5_slv_ex_ep_bp": float(np.mean(rs["r_o2o"][ok_se] - ew_o2o[ok_se]) * 1e4),
                        "annual_turnover": rf["annual_turnover"],
                        "cost_drag_bp_d": rf["cost_drag_bp_d"],
                        "weighted_rt_bps": rf["weighted_rt_bps"],
                        "lot_skips": rf["lot_skips"],
                        "min_fee_cost_share": rf["min_fee_cost_share"],
                        "min_fee_order_share": rf["min_fee_order_share"],
                        "mean_positions": rf["mean_positions"],
                        "mean_cash_frac": rf["mean_cash_frac"],
                    }
                )
    surf_df = pd.DataFrame(surf_rows)
    surf_df.to_csv(RESULTS_DIR / "nsurf_grid_28.csv", index=False)

    # Opening three-lens + per-year returns table for canonical N checkpoints (20, 50, 100, 200) at 1M RMB
    opening_rows: list[dict[str, Any]] = []
    for preset in ("V4", "V0"):
        for n_val in (20, 50, 100, 200):
            rf = res_map[(preset, n_val, 1e6, False)]
            rb = res_map[(preset, n_val, 1e6, True)]
            opening_rows.extend(
                summarize_three_lens_returns(
                    rf["daily_df"], rb["daily_df"], variant=f"{preset} N={n_val} (1M)", capital=1e6
                )
            )

    # Adjacent-N plateau flatness check (paired stationary bootstrap, mean_block=20, B=5,000)
    flatness_rows: list[dict[str, Any]] = []
    for preset in PRESET_GRID:
        for cap in CAP_GRID:
            for j in range(len(N_GRID) - 1):
                n0, n1 = N_GRID[j], N_GRID[j + 1]
                r0 = res_map[(preset, n0, cap, False)]["r_c2c"].astype(np.float64)
                r1 = res_map[(preset, n1, cap, False)]["r_c2c"].astype(np.float64)
                l0, l1 = np.log1p(r0), np.log1p(r1)
                for lens_lbl, msk in (("ex-2024-09..11", ex_ep_mask), ("Full", np.ones(len(r0), dtype=bool))):
                    b_lg = paired_stationary_bootstrap_mean_diff(
                        l1[msk] * TRADING_DAYS_PER_YEAR_CN,
                        l0[msk] * TRADING_DAYS_PER_YEAR_CN,
                        mean_block=20.0,
                        n_boot=5_000,
                        seed=SEED_BOOT + j * 13 + (0 if preset == "V0" else 100),
                    )
                    b_ar = paired_stationary_bootstrap_mean_diff(
                        r1[msk] * 1e4,
                        r0[msk] * 1e4,
                        mean_block=20.0,
                        n_boot=5_000,
                        seed=SEED_BOOT + 500 + j * 13,
                    )
                    b_sr = stationary_bootstrap_sharpe_diff(
                        r1[msk], r0[msk], mean_block=20.0, n_boot=5_000, seed=SEED_BOOT + 900 + j * 13
                    )
                    flatness_rows.append(
                        {
                            "preset": preset,
                            "capital": cap,
                            "step": f"{n0}->{n1}",
                            "lens": lens_lbl,
                            "delta_log_growth": b_lg["mean_diff"],
                            "se_log_growth": b_lg["boot_se"],
                            "p_log_growth": b_lg["p_two_sided"],
                            "delta_arith_bp_d": b_ar["mean_diff"],
                            "se_arith_bp_d": b_ar["boot_se"],
                            "p_arith": b_ar["p_two_sided"],
                            "delta_sharpe": b_sr["delta_sharpe"],
                            "se_sharpe": b_sr["boot_se"],
                            "p_sharpe": b_sr["p_two_sided"],
                            "flat_at_95_lg": bool(abs(b_lg["mean_diff"]) < 1.96 * b_lg["boot_se"]),
                        }
                    )
    flat_df = pd.DataFrame(flatness_rows)
    flat_df.to_csv(RESULTS_DIR / "nsurf_adjacent_flatness.csv", index=False)

    # Summarize plateau flatness cleanly (descriptive, NO best N picked)
    ex_flat = flat_df[flat_df["lens"] == "ex-2024-09..11"]
    n_sig_adj_lg = int((ex_flat["p_log_growth"] < 0.05).sum())
    n_tot_adj = int(len(ex_flat))
    plateau_verdict = (
        "FLAT_PLATEAU"
        if n_sig_adj_lg == 0
        else ("MOSTLY_FLAT" if n_sig_adj_lg <= 3 else "SLOPED")
    )

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("s1_nsurf_finish")

    summary: dict[str, Any] = {
        "experiment": "E023",
        "trial_family": "l7_nsurf",
        "descriptive_only": True,
        "prereg_sha256": prereg_sha,
        "n_grid": list(N_GRID),
        "cap_grid": list(CAP_GRID),
        "plateau_verdict": plateau_verdict,
        "adj_steps_sig_p05_ex_ep_lg": n_sig_adj_lg,
        "adj_steps_total_ex_ep": n_tot_adj,
        "opening_rows": opening_rows,
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }
    (RESULTS_DIR / "nsurf_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_nsurf_report(summary, surf_df, flat_df)
    _log_nsurf(summary, surf_df)
    return summary


def _write_nsurf_report(summary: dict[str, Any], surf_df: pd.DataFrame, flat_df: pd.DataFrame) -> None:
    lines: list[str] = [
        "# L7 S1 (E023) — Holding-Count Surface (`l7/nsurf`) Report",
        "",
        f"- **Framing:** **Descriptive only** (`2022–2024` is spent; **no \"best N\" is selected**). Plateau assessment (`ex-2024-09..11` adjacent-N log-growth): **`{summary['plateau_verdict']}`** (`{summary['adj_steps_sig_p05_ex_ep_lg']}/{summary['adj_steps_total_ex_ep']}` adjacent steps have `p < 0.05`).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nsurf/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        "- **Ledger:** Unmodified `decision_v3` (`V0`: `H=5, 2N`; `V4`: `H=10, 2N`) with frozen `C1_POS` predictions (`<= 2024-12-31`), plus cost-free `H=5 sleeves` reference column matching Module A's top-N curve.",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (1M RMB Checkpoints: `N ∈ {20, 50, 100, 200}`)",
        "",
        format_three_lens_returns_table(summary["opening_rows"]),
        "",
        "## 2. Full Holding-Count Surface (`ex-2024-09..11` Primary Lens & Friction Breakdown)",
        "",
        "| Preset | Cap | N (2N) | `ex-ep` CAGR | `ex-ep` Log-Growth | `ex-ep` Arith (bp/d) | `ex-ep` σ²/2 Drag (bp/d) | `ex-ep` MDD | `ex-ep` Calmar | `ex-ep` Sharpe | H5 Slv Gross `ex-ep` Excess (bp/d) | Ann TO | Cost Drag (bp/d) | RT (bps) | Lot Skips | Min-Fee Cost% / Ord% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in surf_df.iterrows():
        cap_s = f"{int(r['capital']//1e6)}M"
        lines.append(
            f"| **{r['preset']}** | {cap_s} | {int(r['N'])} ({int(r['buffer_2N'])}) | "
            f"{_fmt_pct(r['ex_ep_cagr'])} | {_fmt_pct(r['ex_ep_log_growth'])} | "
            f"{r['ex_ep_arith_bp_d']:+.2f} | {r['ex_ep_vol_drag_bp_d']:.2f} | "
            f"{_fmt_pct(r['ex_ep_mdd'])} | {_fmt_f(r['ex_ep_calmar'], 2, True)} | {_fmt_f(r['ex_ep_sharpe'], 3)} | "
            f"{r['h5_slv_ex_ep_bp']:+.2f} | {r['annual_turnover']:.2f}x | {r['cost_drag_bp_d']:.2f} | "
            f"{r['weighted_rt_bps']:.1f} | {int(r['lot_skips'])} | {_fmt_pct_u(r['min_fee_cost_share'], 1)} / {_fmt_pct_u(r['min_fee_order_share'], 1)} |"
        )

    lines.extend([
        "",
        "## 3. Full-Sample & `ex-BSE` Surface View",
        "",
        "| Preset | Cap | N | Full CAGR | Full Log-Growth | Full Arith / σ²/2 (bp/d) | Full MDD | Full Calmar | Full Sharpe | `ex-BSE` CAGR | `ex-BSE` Log-Growth | `ex-BSE` Calmar | H5 Slv Gross Full Excess (bp/d) |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in surf_df.iterrows():
        cap_s = f"{int(r['capital']//1e6)}M"
        lines.append(
            f"| **{r['preset']}** | {cap_s} | {int(r['N'])} | {_fmt_pct(r['full_cagr'])} | "
            f"{_fmt_pct(r['full_log_growth'])} | {r['full_arith_bp_d']:+.2f} / {r['full_vol_drag_bp_d']:.2f} | "
            f"{_fmt_pct(r['full_mdd'])} | {_fmt_f(r['full_calmar'], 2, True)} | {_fmt_f(r['full_sharpe'], 3)} | "
            f"{_fmt_pct(r['exbse_cagr'])} | {_fmt_pct(r['exbse_log_growth'])} | {_fmt_f(r['exbse_calmar'], 2, True)} | "
            f"{r['h5_slv_full_ex_bp']:+.2f} |"
        )

    lines.extend([
        "",
        "## 4. Plateau Flatness Check: Adjacent-`N` Paired Differences (`ex-2024-09..11`, Stationary Bootstrap Block=20, B=5,000)",
        "",
        "| Preset | Cap | Step | `Δ` Log-Growth (×242) ± SE | `p` (LG) | `Δ` Arith (bp/d) ± SE | `p` (Arith) | `Δ` Sharpe ± SE | `p` (SR) | Flat (`|Δ|<1.96 SE`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in flat_df[flat_df["lens"] == "ex-2024-09..11"].iterrows():
        cap_s = f"{int(r['capital']//1e6)}M"
        lines.append(
            f"| **{r['preset']}** | {cap_s} | `{r['step']}` | "
            f"{r['delta_log_growth']*100:+.2f}% ± {r['se_log_growth']*100:.2f}% | {r['p_log_growth']:.4f} | "
            f"{r['delta_arith_bp_d']:+.2f} ± {r['se_arith_bp_d']:.2f} | {r['p_arith']:.4f} | "
            f"{r['delta_sharpe']:+.3f} ± {r['se_sharpe']:.3f} | {r['p_sharpe']:.4f} | "
            f"{'YES' if r['flat_at_95_lg'] else 'NO'} |"
        )

    lines.extend([
        "",
        "## 5. Artifacts",
        "",
        f"- [`nsurf_summary.json`](file:///D:/quant/research_reframe/l7/nsurf/results/nsurf_summary.json)",
        f"- [`nsurf_grid_28.csv`](file:///D:/quant/research_reframe/l7/nsurf/results/nsurf_grid_28.csv)",
        f"- [`nsurf_adjacent_flatness.csv`](file:///D:/quant/research_reframe/l7/nsurf/results/nsurf_adjacent_flatness.csv)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_nsurf(summary: dict[str, Any], surf_df: pd.DataFrame) -> None:
    v4_1m = surf_df[(surf_df["preset"] == "V4") & (surf_df["capital"] == 1e6)]
    lg_rng = f"{v4_1m['ex_ep_log_growth'].min()*100:+.1f}%..{v4_1m['ex_ep_log_growth'].max()*100:+.1f}%"
    log_attempt(
        "l7_nsurf",
        {
            "scope": "l7_nsurf",
            "status": "completed",
            "descriptive_only": True,
            "prereg_sha256": summary["prereg_sha256"],
            "plateau_verdict": summary["plateau_verdict"],
            "adj_steps_sig_p05_ex_ep_lg": summary["adj_steps_sig_p05_ex_ep_lg"],
        },
        experiment="E023",
        idea_id="I023",
        fits=0,
    )
    append_experiment_csv(
        "E023",
        date_str="2026-12-04",
        name="L7 S1: V0/V4持仓数表面(N=20..200 x 1M/3M)描述性分析",
        ideas="I023",
        metric="ex-2024-09..11 Log-Growth/CAGR/Calmar/σ²/2 Drag & Adjacent-N Flatness",
        result=f"V4(1M) ex-ep LogGrowth range {lg_rng}, adjacent-N sig={summary['adj_steps_sig_p05_ex_ep_lg']}/{summary['adj_steps_total_ex_ep']} ({summary['plateau_verdict']})",
        conclusion=f"描述性完成({summary['plateau_verdict']}，2022-24已耗尽，不挑选最优N)",
        report_path="research_reframe/l7/nsurf/REPORT.md",
    )


if __name__ == "__main__":
    res = run_s1_nsurf()
    print(
        f"\n[S1 nsurf DONE] plateau={res['plateau_verdict']} "
        f"adj_sig={res['adj_steps_sig_p05_ex_ep_lg']}/{res['adj_steps_total_ex_ep']} "
        f"elapsed={res['elapsed_seconds']:.1f}s"
    )
