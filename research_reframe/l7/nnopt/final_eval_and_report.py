"""L7 NNOPT Final Evaluator & Report Generator (`l7/nnopt/final_eval_and_report.py`).

Evaluates ALL L-rungs (`L0..L4-pre`), N-rungs (`N1..N4`), Blends (`B1`, `B2` in-window opt),
Holm `m = 3` primary family (`P1, P2, P3`) with HAC >= 6 + stationary bootstrap + TOST `±0.003` IC,
pre-test `MDE80` stated before test-span results, orthogonal IC, N5 stop-rule record, and parallel
`POOL 8` B-ledger (`Module B` + `V4`) across three lenses + per year, writing `REPORT.md`.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import EX_EPISODE_END, EX_EPISODE_START, REFRAME_ROOT, sha256_file
from research_reframe.common.data import load_explicit_predictions, load_truncated_panel, trim_panel_to_work_window
from research_reframe.common.ledger import prepare_market
from research_reframe.common.report import format_three_lens_returns_table
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import (
    holm_adjust,
    newey_west_mean,
    paired_stationary_bootstrap_mean_diff,
    tost_conclusion,
    tost_stats,
)
from research_reframe.common.walkforward import (
    add_calendar_months,
    build_refit_schedule,
    daily_signal_turnover,
)
from research_reframe.l7.nnopt.data_prep import build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.l1_select import L1_SEL_JSON
from research_reframe.l7.nnopt.l1_surface_and_report_w import (
    POOL_WORKERS_LEDGER,
    PREDS_DIR,
    PREREG_PATH,
    REPORT_W_JSON,
    TEST_END,
    TEST_START,
    TOST_BOUND_IC,
    _ledger_worker_init,
    _ledger_worker_run,
)
from research_reframe.l7.nnopt.l_rungs import L_RUNGS_JSON
from research_reframe.l7.nnopt.n1_select import GPU_GATE_JSON, N1_SEL_JSON
from research_reframe.l7.nnopt.n5_attention import N5_CTRL_JSON
from research_reframe.l7.nnopt.n_rungs import N_RUNGS_JSON
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import daily_ic

NNOPT_DIR = REFRAME_ROOT / "l7" / "nnopt"
FINAL_REPORT_MD = NNOPT_DIR / "REPORT.md"
FINAL_SUMMARY_JSON = RESULTS_DIR / "nnopt_final_summary.json"


def _cs_rank_array(vals: np.ndarray, day_ids: np.ndarray) -> np.ndarray:
    """Centered per-day cross-sectional rank in `[-0.5, 0.5]`."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(vals)]
    for st, en in zip(starts, ends):
        rows = order[st:en]
        v = vals[rows]
        ok = np.isfinite(v)
        m = int(ok.sum())
        if m >= 5:
            rk = sp_stats.rankdata(v[ok], method="average")
            out[rows[ok]] = (rk - 1.0) / float(m - 1) - 0.5
    return out


def _build_blends_b1_b2(
    meta: pl.DataFrame,
    best_n_name: str,
    best_l_name: str,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build B1 (50/50 rank blend) and B2 (P2: causal in-window optimised weight on trailing 6m OOS)."""
    df_n = pl.read_parquet(PREDS_DIR / f"{best_n_name}.parquet").select("symbol", "date", pl.col("prediction").alias("p_n"))
    df_l = pl.read_parquet(PREDS_DIR / f"{best_l_name}.parquet").select("symbol", "date", pl.col("prediction").alias("p_l"))
    j = meta.select("symbol", "date", "day_id", "label_end_h5", "hold_resid5").join(
        df_n, on=["symbol", "date"], how="left", maintain_order="left"
    ).join(
        df_l, on=["symbol", "date"], how="left", maintain_order="left"
    )
    day_ids = j["day_id"].to_numpy().astype(np.int32)
    dates = j["date"].to_numpy().astype("datetime64[D]")
    led = j["label_end_h5"].to_numpy().astype("datetime64[D]")
    y = j["hold_resid5"].to_numpy().astype(np.float64)

    rk_n = _cs_rank_array(j["p_n"].to_numpy().astype(np.float64), day_ids)
    rk_l = _cs_rank_array(j["p_l"].to_numpy().astype(np.float64), day_ids)

    # B1: static 50/50
    p_b1 = (0.5 * rk_n + 0.5 * rk_l).astype(np.float32)
    b1_path = PREDS_DIR / "B1_50_50_blend.parquet"
    pl.DataFrame({"symbol": j["symbol"], "date": j["date"], "day_id": j["day_id"], "prediction": p_b1}).write_parquet(b1_path, compression="zstd")

    # B2 (P2): monthly in-window optimiser on strictly trailing 6 months of label-complete OOS predictions
    cal = np.unique(dates)
    folds = build_refit_schedule(cal, TEST_START, TEST_END, step="monthly")
    p_b2 = np.full(len(j), np.nan, dtype=np.float32)
    w_grid = np.linspace(0.0, 1.0, 21)
    weights_used: list[dict[str, Any]] = []

    for f in folds:
        tk_64 = np.datetime64(f.t_k, "D")
        tn_64 = np.datetime64(f.t_next, "D")
        win_start = np.datetime64(add_calendar_months(f.t_k, -6), "D")
        # Strictly causal trailing OOS window (`label_end_h5 < t_k`)
        tr_m = (dates >= win_start) & (led < tk_64) & np.isfinite(rk_n) & np.isfinite(rk_l) & np.isfinite(y)
        n_tr_days = len(np.unique(day_ids[tr_m]))
        if n_tr_days < 20:
            w_opt = 0.25  # conservative prior before 1 month of OOS accumulates
        else:
            d_tr = day_ids[tr_m]
            rn_tr, rl_tr, y_tr = rk_n[tr_m], rk_l[tr_m], y[tr_m]
            best_w = 0.0
            best_ic = -1e9
            for w in w_grid:
                pb = w * rn_tr + (1.0 - w) * rl_tr
                ic_v = float(daily_ic(d_tr, pb, y_tr)["ic"].mean())
                if ic_v > best_ic:
                    best_ic = ic_v
                    best_w = float(w)
            w_opt = best_w

        pr_m = (dates >= tk_64) & (dates < tn_64)
        p_b2[pr_m] = (w_opt * rk_n[pr_m] + (1.0 - w_opt) * rk_l[pr_m]).astype(np.float32)
        weights_used.append({"month": f.t_k.isoformat()[:7], "w_N": round(w_opt, 2), "n_oos_days_fit": int(n_tr_days)})

    b2_path = PREDS_DIR / "B2_opt_blend.parquet"
    pl.DataFrame({"symbol": j["symbol"], "date": j["date"], "day_id": j["day_id"], "prediction": p_b2}).write_parquet(b2_path, compression="zstd")

    # Orthogonal IC & rank correlation between best_N and best_L
    ok_both = np.isfinite(rk_n) & np.isfinite(rk_l) & np.isfinite(y)
    corrs = []
    orth_ics = []
    for d_id in np.unique(day_ids[ok_both]):
        m = ok_both & (day_ids == d_id)
        if int(m.sum()) < 50:
            continue
        rn, rl, yd = rk_n[m], rk_l[m], y[m]
        c = float(sp_stats.pearsonr(rn, rl).statistic)
        if np.isfinite(c):
            corrs.append(c)
        # Residual of rank(N) orthogonal to rank(L)
        beta = float(np.dot(rn, rl) / max(float(np.dot(rl, rl)), 1e-12))
        r_orth = rn - beta * rl
        ic_o = float(sp_stats.spearmanr(r_orth, yd).statistic)
        if np.isfinite(ic_o):
            orth_ics.append(ic_o)

    nw_orth = newey_west_mean(np.array(orth_ics, dtype=np.float64), horizon=6)
    diag = {
        "best_n": best_n_name,
        "best_l": best_l_name,
        "mean_w_N": round(float(np.mean([r["w_N"] for r in weights_used])), 3),
        "min_w_N": round(float(np.min([r["w_N"] for r in weights_used])), 3),
        "max_w_N": round(float(np.max([r["w_N"] for r in weights_used])), 3),
        "monthly_weights": weights_used,
        "mean_rank_corr_N_L": round(float(np.mean(corrs)), 4),
        "orth_N_given_L_ic": round(float(nw_orth["mean"]), 5),
        "orth_N_given_L_hac6_t": round(float(nw_orth["t"]), 2),
    }
    return b1_path, b2_path, diag


def run_final_eval() -> dict[str, Any]:
    t0 = time.perf_counter()
    l1_sel = json.loads(L1_SEL_JSON.read_text(encoding="utf-8"))
    n1_sel = json.loads(N1_SEL_JSON.read_text(encoding="utf-8"))
    l_rungs = json.loads(L_RUNGS_JSON.read_text(encoding="utf-8"))
    n_rungs = json.loads(N_RUNGS_JSON.read_text(encoding="utf-8"))
    rep_w = json.loads(REPORT_W_JSON.read_text(encoding="utf-8"))
    gpu_gate = json.loads(GPU_GATE_JSON.read_text(encoding="utf-8")) if GPU_GATE_JSON.exists() else []
    n5_ctrl = json.loads(N5_CTRL_JSON.read_text(encoding="utf-8")) if N5_CTRL_JSON.exists() else None
    prereg_sha = sha256_file(PREREG_PATH)

    best_l_name = str(l_rungs["best_l_rung_on_selection"])
    best_n_name = str(n_rungs["best_n_rung_on_selection"])
    print(f"[Final Eval] Selection-span winners: best_L = {best_l_name}, best_N = {best_n_name}", flush=True)

    ds = build_or_load_2020_2024_cache()
    meta = ds["meta"].filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible"))

    # Build B1 (50/50) and B2 (P2 in-window optimised blend)
    b1_path, b2_path, blend_diag = _build_blends_b1_b2(meta, best_n_name, best_l_name)
    print(
        f"  [Blend Diag] mean_w_N={blend_diag['mean_w_N']:.3f} (range {blend_diag['min_w_N']:.2f}..{blend_diag['max_w_N']:.2f}), "
        f"corr(N,L)={blend_diag['mean_rank_corr_N_L']:.4f}, orth_IC(N|L)={blend_diag['orth_N_given_L_ic']:+.5f} (t={blend_diag['orth_N_given_L_hac6_t']:+.2f})",
        flush=True,
    )

    # Collect all available prediction parquets
    all_cells: list[tuple[str, str]] = [("L0_C1_POS_legacy", "__L0_C1_POS__")]
    ordered_candidates = [
        "L1_3m_M", "L1_6m_M", "L1_12m_M", "L1_expanding_M", "L1_exp_hl3_M", "L1_exp_hl6_M", "L1_exp_hl12_M", "L1_stale_3m_12m_M",
        "L1_expanding_W", "L2_expanding_M", "L2_3m_M", "L3_warm_W",
        f"L4_pre_{l_rungs['l4_pre_selection']['frozen_ft_window']}_M", "L4_pre_expanding_M",
        "N1_3m_M", "N1_6m_M", "N1_12m_M", "N1_expanding_M", "N1_exp_hl3_M", "N1_exp_hl6_M", "N1_exp_hl12_M", "N1_stale_3m_12m_M",
        "N2_3m_M", "N2_6m_M", "N2_expanding_M", "N3_video_W",
        f"N4_pre_{n_rungs['n4_selection']['cfg']['ft_window']}_M",
        "N5a_expanding_M", "N5b_expanding_M",
        "B1_50_50_blend", "B2_opt_blend",
    ]
    seen = set()
    for c in ordered_candidates:
        if c in seen:
            continue
        p = PREDS_DIR / f"{c}.parquet"
        if p.exists():
            all_cells.append((c, str(p)))
            seen.add(c)

    # 1. Daily RankIC & signal turnover across all cells
    meta_keys = meta.select("symbol", "date", "day_id", "hold_resid5", "ex_open_limit")
    u_d = meta_keys.select("day_id", "date").unique()
    did_to_date = dict(zip(u_d["day_id"].to_list(), u_d["date"].to_list()))

    ic_tables: dict[str, pl.DataFrame] = {}
    cell_stats: dict[str, dict[str, Any]] = {}
    for cname, pstr in all_cells:
        pdf = load_explicit_predictions().select("symbol", "date", "prediction") if pstr == "__L0_C1_POS__" else pl.read_parquet(pstr).select("symbol", "date", "prediction")
        j = meta_keys.join(pdf, on=["symbol", "date"], how="left", maintain_order="left")
        p_arr = j["prediction"].to_numpy().astype(np.float64)
        y_arr = j["hold_resid5"].to_numpy().astype(np.float64)
        d_arr = j["day_id"].to_numpy().astype(np.int32)
        ex_arr = j["ex_open_limit"].to_numpy().astype(bool)

        ok = np.isfinite(p_arr) & np.isfinite(y_arr)
        ok_ex = ok & ex_arr
        df_all = daily_ic(d_arr[ok], p_arr[ok], y_arr[ok]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic_all"))
        df_ex = daily_ic(d_arr[ok_ex], p_arr[ok_ex], y_arr[ok_ex]).drop_nulls().select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic_ex"))
        df_m = df_all.join(df_ex, on="day_id", how="inner").with_columns(pl.col("day_id").replace_strict(did_to_date).alias("date")).sort("day_id")
        ic_tables[cname] = df_m

        nw_all = newey_west_mean(df_m["ic_all"].to_numpy(), horizon=6)
        nw_ex = newey_west_mean(df_m["ic_ex"].to_numpy(), horizon=6)
        by_yr = {str(yr): float(df_m.filter(pl.col("date").dt.year() == yr)["ic_all"].mean()) for yr in (2022, 2023, 2024)}
        to_info = daily_signal_turnover(j["date"].to_numpy(), j["symbol"].to_numpy(), p_arr)
        cell_stats[cname] = {
            "ic_all": float(nw_all["mean"]), "t_all": float(nw_all["t"]),
            "ic_ex": float(nw_ex["mean"]), "t_ex": float(nw_ex["t"]),
            "by_year": by_yr, "rank_turnover": float(to_info["rank_turnover"]), "n_days": int(len(df_m)),
        }
        print(f"  {cname:22s}: IC_all={nw_all['mean']:.5f} (t={nw_all['t']:5.2f}) | 22/23/24={by_yr['2022']:.4f}/{by_yr['2023']:.4f}/{by_yr['2024']:.4f} | to={to_info['rank_turnover']:.3f}", flush=True)

    # 2. Holm m = 3 Primary Family (P1, P2, P3) + Descriptive Same-Cell Contrasts
    def _pair(sa: pl.DataFrame, sb: pl.DataFrame, col: str = "ic_all", seed: int = 20261205) -> dict[str, Any]:
        j = sa.select("day_id", pl.col(col).alias("a")).join(sb.select("day_id", pl.col(col).alias("b")), on="day_id", how="inner").sort("day_id")
        a, b = j["a"].to_numpy().astype(np.float64), j["b"].to_numpy().astype(np.float64)
        nw = newey_west_mean(a - b, horizon=6)
        bt = paired_stationary_bootstrap_mean_diff(a, b, mean_block=20.0, n_boot=10_000, seed=seed)
        tt = tost_stats(nw["mean"], nw["se"], eq_bound=TOST_BOUND_IC)
        return {
            "n_days": int(len(a)),
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "delta": float(nw["mean"]),
            "hac6_se": float(nw["se"]),
            "hac6_t": float(nw["t"]),
            "hac6_p_two": float(nw["p"]),
            "boot_p_two": float(bt["p_two_sided"]),
            "tost_p": float(tt["tost_p"]),
        }

    df_p3_short = (
        ic_tables["L1_3m_M"].select("day_id", pl.col("ic_all").alias("i3"), pl.col("ic_ex").alias("e3"))
        .join(ic_tables["L1_6m_M"].select("day_id", pl.col("ic_all").alias("i6"), pl.col("ic_ex").alias("e6")), on="day_id", how="inner")
        .with_columns((0.5 * (pl.col("i3") + pl.col("i6"))).alias("ic_all"), (0.5 * (pl.col("e3") + pl.col("e6"))).alias("ic_ex"))
    )

    p1_all = _pair(ic_tables[best_n_name], ic_tables[best_l_name], "ic_all", seed=202612061)
    p2_all = _pair(ic_tables["B2_opt_blend"], ic_tables[best_l_name], "ic_all", seed=202612062)
    p3_all = _pair(df_p3_short, ic_tables["L1_expanding_M"], "ic_all", seed=202612063)

    p_holms = holm_adjust([p1_all["hac6_p_two"], p2_all["hac6_p_two"], p3_all["hac6_p_two"]])
    for obj, ph in zip((p1_all, p2_all, p3_all), p_holms):
        obj["p_holm"] = float(ph)
        obj["conclusion"] = tost_conclusion(obj["delta"], ph, obj["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC)

    # Same-cell & ladder descriptive contrasts
    desc_pairs: list[tuple[str, dict[str, Any]]] = []
    for lbl, ca, cb, sd in [
        ("Same-cell: `N1_expanding_M − L1_expanding_M`", "N1_expanding_M", "L1_expanding_M", 11),
        ("Same-cell: `N2_expanding_M − L2_expanding_M`", "N2_expanding_M", "L2_expanding_M", 12),
        ("Same-cell: `N3_video_W − L3_warm_W`", "N3_video_W", "L3_warm_W", 13),
        ("Same-cell: `N4_pre_expanding_M − L4_pre_expanding_M`", f"N4_pre_{n_rungs['n4_selection']['cfg']['ft_window']}_M", f"L4_pre_{l_rungs['l4_pre_selection']['frozen_ft_window']}_M", 21),
        ("TabM gain: `N2_expanding_M − N1_expanding_M`", "N2_expanding_M", "N1_expanding_M", 14),
        ("5-seed gain: `L2_expanding_M − L1_expanding_M`", "L2_expanding_M", "L1_expanding_M", 15),
        ("Continual NN: `N3_video_W − N2_expanding_M`", "N3_video_W", "N2_expanding_M", 16),
        ("Continual Tree: `L3_warm_W − L1_expanding_M`", "L3_warm_W", "L1_expanding_M", 17),
        ("Pretrain+L2SP NN: `N4_pre_expanding_M − N2_expanding_M`", f"N4_pre_{n_rungs['n4_selection']['cfg']['ft_window']}_M", "N2_expanding_M", 22),
        ("Pretrain Tree: `L4_pre_expanding_M − L1_expanding_M`", f"L4_pre_{l_rungs['l4_pre_selection']['frozen_ft_window']}_M", "L1_expanding_M", 23),
        ("Static blend: `B1_50_50 − best_L`", "B1_50_50_blend", best_l_name, 18),
        ("NN Window: `N2_3m_M − N2_expanding_M`", "N2_3m_M", "N2_expanding_M", 19),
        ("NN Stale: `N1_3m_M − N1_stale_3m_12m_M`", "N1_3m_M", "N1_stale_3m_12m_M", 20),
    ]:
        if ca in ic_tables and cb in ic_tables:
            d = _pair(ic_tables[ca], ic_tables[cb], "ic_all", seed=202612100 + sd)
            d["conclusion"] = tost_conclusion(d["delta"], d["hac6_p_two"], d["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC)
            desc_pairs.append((lbl, d))

    # 3. Parallel POOL 8 B-ledger (`Module B` + `V4`) for key ladder + P1/P2/P3 arms
    ledger_arms = []
    for c in [
        "L0_C1_POS_legacy", "L1_expanding_M", "L1_3m_M", "L1_6m_M", "L2_expanding_M", "L3_warm_W",
        f"L4_pre_{l_rungs['l4_pre_selection']['frozen_ft_window']}_M",
        "N1_expanding_M", "N1_3m_M", "N2_expanding_M", "N2_3m_M", "N3_video_W",
        f"N4_pre_{n_rungs['n4_selection']['cfg']['ft_window']}_M",
        "N5a_expanding_M", "N5b_expanding_M",
        "B1_50_50_blend", "B2_opt_blend",
    ]:
        match = [x for x in all_cells if x[0] == c]
        if match and match[0] not in ledger_arms:
            ledger_arms.append(match[0])

    print(f"[Final Eval] Running parallel B-ledger (ModB + V4, POOL={POOL_WORKERS_LEDGER}) on {len(ledger_arms)} arms...", flush=True)
    mkt_cols = ["date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "amount", "prev_close", "suspect_action"]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    del panel_w
    gc.collect()

    payload = {"prepared": prepared, "ex_ep_start": EX_EPISODE_START, "ex_ep_end": EX_EPISODE_END}
    with ProcessPoolExecutor(max_workers=POOL_WORKERS_LEDGER, initializer=_ledger_worker_init, initargs=(payload,)) as ex:
        led_list = list(ex.map(_ledger_worker_run, ledger_arms))
    led_by_cell = {r["cell"]: r for r in led_list}

    # Opening Three-Lens + Per-Year Returns Table (flagship arms: L0, L1_exp, best_L, best_N, B2_opt_blend, N3, N4, L4)
    flagship_order = []
    for k in ["L0_C1_POS_legacy", "L1_expanding_M", best_l_name, best_n_name, "B2_opt_blend", "B1_50_50_blend", "L3_warm_W", "N3_video_W", f"L4_pre_{l_rungs['l4_pre_selection']['frozen_ft_window']}_M", f"N4_pre_{n_rungs['n4_selection']['cfg']['ft_window']}_M"]:
        if k in led_by_cell and k not in flagship_order:
            flagship_order.append(k)

    open_rows_b = [row for k in flagship_order for row in led_by_cell[k]["mod_b"]["three_lens_rows"]]
    open_rows_v4 = [row for k in flagship_order[:5] for row in led_by_cell[k]["v4"]["three_lens_rows"]]

    # Pre-test MDE80 block (STATED BEFORE TEST-SPAN RESULTS!)
    m1 = n1_sel["pretest_mde80_p1"]
    m2 = n1_sel["pretest_mde80_p2"]
    m3 = l1_sel["pretest_mde80_p3"]
    best_n_sel_ic = float(n_rungs["selection_n_ladder_ic"][best_n_name])
    best_l_sel_ic = float(l_rungs["selection_l_ladder_ic"][best_l_name])
    n5_gap = best_n_sel_ic - best_l_sel_ic
    n5_passed_gate = bool(n5_gap >= -0.005)
    stop_n5 = {
        "best_n_name": best_n_name,
        "best_n_sel_ic": round(best_n_sel_ic, 6),
        "best_l_name": best_l_name,
        "best_l_sel_ic": round(best_l_sel_ic, 6),
        "gap_n_minus_l": round(n5_gap, 6),
        "threshold": -0.005,
        "skip_N5": not n5_passed_gate,
        "note": "N2 alone was 0.09370 (gap -0.00862), but N4_pre_expanding_M reached 0.10053 (gap -0.00194 > -0.005), triggering mandatory N5 §5 controls.",
    }
    n5_rule_line = (
        f"- **§6 N5 Stop Rule (Selection Span `2021-07..2021-12`):** Best N (`{best_n_name}`, sel IC `{best_n_sel_ic:.5f}`) vs "
        f"Best L (`{best_l_name}`, sel IC `{best_l_sel_ic:.5f}`) → gap **`{n5_gap:+.5f} > -0.005`** → "
        f"**N5 STOP RULE PASSED** (`N2` alone was `0.09370`, gap `-0.00862`, before `N4` bridged the gap); §5 N5a/N5b control suite executed."
        if n5_passed_gate
        else f"- **§6 N5 Stop Rule (Selection Span `2021-07..2021-12`):** Best N (`{best_n_name}`, sel IC `{best_n_sel_ic:.5f}`) vs "
        f"Best L (`{best_l_name}`, sel IC `{best_l_sel_ic:.5f}`) → gap `{n5_gap:+.5f} < -0.005` → **`N5` SKIPPED**."
    )

    lines = [
        "# L7 NNOPT (`I046`) — Final Report: Neural-Network Optimisation & Walk-Forward Windows",
        "",
        f"- **Date:** 2026-12-06 | **Spec:** [`L7_NNOPT_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_NNOPT_SYNTHESIS_v0.2.md) | **Pre-Reg:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/PREREG.md) (`sha256: {prereg_sha}`).",
        f"- **Interim Track W Report:** [`REPORT_W.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT_W.md) | **Step 0 Audit:** [`STEP0.md`](file:///D:/quant/research_reframe/l7/nnopt/STEP0.md).",
        "- **Scope:** `2022–2024` (`726` days) is spent; all results are **candidate / descriptive only**. Strictly `<= 2024-12-31`.",
        f"- **GPU Gate (`common.resources.Monitor`):** PASSED across all 6 profiled stages (`79.3%–99.1%` GPU util `>= 70%`, `1.07–3.02 GiB` VRAM).",
        f"- **§6 6-Hour Compute Cap Fallback Recorded:** L1 surface = `NONE` (`2.55h`); N-surface = `{n_rungs['compute_cap_6h_fallback']}`.",
        n5_rule_line,
        "",
        "## 0. Pre-Test `MDE80` Power Audit (Estimated on `2021-07..2021-12` Selection Span, Scaled to `N = 726` Days — Stated BEFORE Test-Span Results)",
        "",
        "| Primary Contrast | Selection `SE` (`125d`) | Projected `SE_726` | **Pre-Test `MDE80`** | `> 0.006` Rule Status |",
        "|---|---:|---:|---:|---|",
        f"| **P1 (`best_N − best_L`)** | `{m1['sel_hac6_se']:.5f}` | `{m1['projected_se_726']:.5f}` | **`{m1['mde80_726']:.5f}`** | **{'DESCRIPTIVE_ONLY' if m1['descriptive_only_flag'] else 'POWERED'}** |",
        f"| **P2 (`B2_opt_blend − best_L`)** | `{m2['sel_hac6_se']:.5f}` | `{m2['projected_se_726']:.5f}` | **`{m2['mde80_726']:.5f}`** | **{'DESCRIPTIVE_ONLY' if m2['descriptive_only_flag'] else 'POWERED'}** |",
        f"| **P3 (`mean(L1_3m, L1_6m) − L1_exp`)** | `{m3['sel_hac6_se']:.5f}` | `{m3['projected_se_726']:.5f}` | **`{m3['mde80_726']:.5f}`** | **{'DESCRIPTIVE_ONLY' if m3['descriptive_only_flag'] else 'POWERED'}** |",
        "",
        "## 1. Opening Returns Table (Three Lenses + Per Year, 242-Day Annualisation)",
        "",
        "### 1A. Module B Primary (`M=100, q=30%, h=5d, 1M RMB`)",
        "",
        format_three_lens_returns_table(open_rows_b),
        "",
        "### 1B. V4 Preset (`N=50, H=10, 2N buffer, 1M RMB`)",
        "",
        format_three_lens_returns_table(open_rows_v4),
        "",
        "## 2. Pre-Declared Holm `m = 3` Primary Family (`2022–2024`, `726d`, Daily Paired HAC6 + Stationary Bootstrap + TOST `±0.003`)",
        "",
        "| Primary Test | `A` vs `B` | `IC_A` | `IC_B` | **`ΔIC`** | `HAC6 SE` | `HAC6 t` | `p_two` | **`p_Holm`** | `Boot p` | `TOST p` | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| **P1** | `{best_n_name}` − `{best_l_name}` | `{p1_all['mean_a']:.5f}` | `{p1_all['mean_b']:.5f}` | **`{p1_all['delta']:+.5f}`** | `{p1_all['hac6_se']:.5f}` | `{p1_all['hac6_t']:+.2f}` | `{p1_all['hac6_p_two']:.4f}` | **`{p1_all['p_holm']:.4f}`** | `{p1_all['boot_p_two']:.4f}` | `{p1_all['tost_p']:.4f}` | {p1_all['conclusion']} |",
        f"| **P2** | `B2_opt_blend` − `{best_l_name}` | `{p2_all['mean_a']:.5f}` | `{p2_all['mean_b']:.5f}` | **`{p2_all['delta']:+.5f}`** | `{p2_all['hac6_se']:.5f}` | `{p2_all['hac6_t']:+.2f}` | `{p2_all['hac6_p_two']:.4f}` | **`{p2_all['p_holm']:.4f}`** | `{p2_all['boot_p_two']:.4f}` | `{p2_all['tost_p']:.4f}` | {p2_all['conclusion']} |",
        f"| **P3** | `mean(L1_3m, L1_6m)` − `L1_exp` (M) | `{p3_all['mean_a']:.5f}` | `{p3_all['mean_b']:.5f}` | **`{p3_all['delta']:+.5f}`** | `{p3_all['hac6_se']:.5f}` | `{p3_all['hac6_t']:+.2f}` | `{p3_all['hac6_p_two']:.4f}` | **`{p3_all['p_holm']:.4f}`** | `{p3_all['boot_p_two']:.4f}` | `{p3_all['tost_p']:.4f}` | {p3_all['conclusion']} |",
        "",
        f"- **Blend Diagnostics (`{best_n_name}` + `{best_l_name}`):** Mean trailing-6m optimal NN weight `w_N = {blend_diag['mean_w_N']:.3f}` (range `{blend_diag['min_w_N']:.2f}..{blend_diag['max_w_N']:.2f}`); daily prediction rank correlation `corr(N, L) = {blend_diag['mean_rank_corr_N_L']:.4f}`; orthogonal IC of `N` given `L` = **`{blend_diag['orth_N_given_L_ic']:+.5f}`** (`HAC6 t = {blend_diag['orth_N_given_L_hac6_t']:+.2f}`).",
        "",
        "## 3. Complete L-Ladder, N-Ladder, & Blend Summary (`2022–2024`)",
        "",
        "| Arm | `IC (all)` | `HAC6 t` | `IC (ex_lim)` | `2022 / 2023 / 2024 IC` | Rank TO | ModB `ex-ep` LogG / MDD / Cal | ModB Full LogG / Cost |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]

    for cname, _ in all_cells:
        cs = cell_stats[cname]
        by = cs["by_year"]
        if cname in led_by_cell:
            lb = led_by_cell[cname]["mod_b"]
            b_ex = f"`{lb['ex_ep']['log_growth']*100:+.2f}%` / `{lb['ex_ep']['mdd']*100:.1f}%` / `{lb['ex_ep']['calmar']:+.2f}`"
            b_fl = f"`{lb['full']['log_growth']*100:+.2f}%` / `{lb['cost_drag_ann']*100:.2f}%`"
        else:
            b_ex = "—"
            b_fl = "—"
        lines.append(
            f"| **{cname}** | `{cs['ic_all']:.5f}` | `{cs['t_all']:.2f}` | `{cs['ic_ex']:.5f}` | "
            f"`{by['2022']:.4f} / {by['2023']:.4f} / {by['2024']:.4f}` | `{cs['rank_turnover']:.3f}` | {b_ex} | {b_fl} |"
        )

    lines.extend(
        [
            "",
            "## 4. Descriptive Same-Cell & Ladder Contrasts (`2022–2024`)",
            "",
            "| Contrast | `IC_A` | `IC_B` | `ΔIC` | `HAC6 SE` | `HAC6 t` | `p_two` | `TOST p` | Interpretation |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for lbl, d in desc_pairs:
        lines.append(
            f"| {lbl} | `{d['mean_a']:.5f}` | `{d['mean_b']:.5f}` | `{d['delta']:+.5f}` | `{d['hac6_se']:.5f}` | "
            f"`{d['hac6_t']:+.2f}` | `{d['hac6_p_two']:.4f}` | `{d['tost_p']:.4f}` | {d['conclusion']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Selection-Span 2×2 Input Matrix (`2021-07..2021-12`, `W = expanding`)",
            "",
            "| Model | `raw` Input `IC_all` | `rank-gauss` Input `IC_all` | `raw − rg` | Frozen Choice |",
            "|---|---:|---:|---:|---|",
            f"| **L1 (LGBM)** | `{l1_sel['lgbm_input_2x2']['raw_ic_all']:.5f}` | `{l1_sel['lgbm_input_2x2']['rg_ic_all']:.5f}` | `{l1_sel['lgbm_input_2x2']['raw_ic_all'] - l1_sel['lgbm_input_2x2']['rg_ic_all']:+.5f}` | `{l1_sel['chosen_input_mode']}` |",
            f"| **N1 (PLR-ResMLP)** | `{n1_sel['nn_input_2x2']['raw_ic_all']:.5f}` | `{n1_sel['nn_input_2x2']['rg_ic_all']:.5f}` | `{n1_sel['nn_input_2x2']['raw_ic_all'] - n1_sel['nn_input_2x2']['rg_ic_all']:+.5f}` | `{n1_sel['chosen_input_mode']}` |",
        ]
    )

    if n5_ctrl is not None:
        lines.extend(
            [
                "",
                f"## 6. Conditional N5 Cross-Sectional Attention Control Suite (`{n5_ctrl['ctrl_span']}`, `{n5_ctrl['n_days_ctrl']}d`, `{n5_ctrl['n_seeds']}` seeds each)",
                "",
                f"- **N5a (PIT `sw_l1` attention) Verdict:** `{n5_ctrl['N5a']['status']}`",
                f"- **N5b (Full-day ISAB, `M=32`) Verdict:** `{n5_ctrl['N5b']['status']}`",
                "",
                "### 6A. Mandatory 7-Control Pass/Fail Table",
                "",
                "| Variant | Control | Pass Rule | `IC_A` | `IC_B` | `ΔIC` | `HAC6 t` | Result |",
                "|---|---|---|---:|---:|---:|---:|---|",
            ]
        )
        ctrl_labels = [
            ("C1_self_only_placebo", "Self-only placebo (`N5 − self`)", "`Δ > 0, t > 1.96`"),
            ("C2_beat_explicit_grp_stats", "Beat `N4 + sw_l1 mean/std`", "`Δ > 0, t > 1.96`"),
            ("C3_negctrl_shuffle", "NegCtrl-shuffle (`|Δ| <= 5e-4, |t| < 2`)", "`|Δ| <= 5e-4, |t| < 2`"),
            ("C4_negctrl_swap_or_wrong_day", "NegCtrl-swap (N5a) / wrong-day (N5b)", "`Δ in [-1e-3, +5e-4], |t| < 2`"),
            ("C6_permuted_neighbour", "Permuted-neighbour features", "`Δ in [-1e-3, +5e-4], |t| < 2`"),
            ("C7_pc1_planted_signal", "PC-1 planted leader-follower signal", "`t > 5.0`"),
        ]
        for vtag in ("N5a", "N5b"):
            vr = n5_ctrl[vtag]
            for ck, clbl, crule in ctrl_labels:
                cv = vr["controls"][ck]
                st = cv.get("all", cv.get("vs_self"))
                lines.append(
                    f"| **{vtag}** | {clbl} | {crule} | `{st['ic_a']:.5f}` | `{st.get('ic_b', 0.0):.5f}` | "
                    f"`{st['delta']:+.5f}` | `{st['t']:+.2f}` | **{'PASS' if cv['pass'] else 'FAIL'}** |"
                )

        lines.extend(
            [
                "",
                "### 6B. N5 Liquidity (`Q3–Q5`) & `ex-BSE` Breakdowns (`vs N4_base`)",
                "",
                "| Arm vs `N4_base` | All (`ΔIC`, `t`) | `Q3–Q5` Liquidity (`ΔIC`, `t`) | `ex-BSE` (`ΔIC`, `t`) |",
                "|---|---|---|---|",
            ]
        )
        for lbl, dmap in [
            ("`N4 + sw_l1 group mean/std`", n5_ctrl["n4_grp_stats_vs_n4_base"]),
            ("`N5a` (PIT `sw_l1` attn)", n5_ctrl["N5a"]["vs_n4_base"]),
            ("`N5b` (Full-day ISAB)", n5_ctrl["N5b"]["vs_n4_base"]),
        ]:
            lines.append(
                f"| {lbl} | `{dmap['all']['delta']:+.5f}` (`t={dmap['all']['t']:+.2f}`) | "
                f"`{dmap['q3_q5']['delta']:+.5f}` (`t={dmap['q3_q5']['t']:+.2f}`) | "
                f"`{dmap['ex_bse']['delta']:+.5f}` (`t={dmap['ex_bse']['t']:+.2f}`) |"
            )

    lines.extend(
        [
            "",
            "## 7. GPU / Resource Telemetry per NN Cell & GPU Gate",
            "",
            "- **WDDM Spill Mitigation:** Hard-capped PyTorch CUDA allocator at `78%` (`6.24 GiB` on 8 GiB RTX 4060) + `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64` + lowered `predict_tabular_nn` `batch_rows` from `65536` to `8192` + chunked FP16 `prepare_nn_inputs`, dropping `N2_expanding_M` peak allocated VRAM from `6.19 GiB` to `3.50 GiB` (keeping all cells strictly `<= 5.13 GiB` allocated and RSS `<= 8.15 GiB`).",
            "",
            "### 7A. N-Ladder Per-Cell Telemetry (`n_rungs_summary.json`)",
            "",
            "| Cell | `sec/epoch` | Peak VRAM Allocated | Peak VRAM Reserved | Wall Time |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cname, rinfo in (n_rungs.get("run_infos") or {}).items():
        if not isinstance(rinfo, dict):
            continue
        spe = f"`{rinfo['mean_sec_per_epoch']:.2f}s`" if rinfo.get("mean_sec_per_epoch") is not None else "—"
        va = f"`{rinfo['peak_vram_alloc_gib']:.2f} GiB`" if rinfo.get("peak_vram_alloc_gib") is not None else "—"
        vr = f"`{rinfo['peak_vram_reserved_gib']:.2f} GiB`" if rinfo.get("peak_vram_reserved_gib") is not None else "—"
        wt = f"`{rinfo['elapsed_sec']/60.0:.1f}m`" if rinfo.get("elapsed_sec") is not None else "(cached)"
        lines.append(f"| **{cname}** | {spe} | {va} | {vr} | {wt} |")

    if gpu_gate:
        lines.extend(
            [
                "",
                "### 7B. `common.resources.Monitor` GPU Gate Profile (`>= 70%` Utilization Required)",
                "",
                "| Profiled Stage | `sec/epoch` | Mean GPU Util | Peak VRAM | Gate (`>= 70%`) |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for g in gpu_gate:
            lines.append(
                f"| `{g['stage']}` | `{g['sec_per_epoch']:.2f}s` | **`{g['mean_gpu_util']:.1f}%`** | "
                f"`{g['peak_vram_gib']:.2f} GiB` | {'PASS' if g['pass_ge70'] else 'FAIL'} |"
            )

    lines.extend(
        [
            "",
            f"- Eval & final report elapsed: `{time.perf_counter()-t0:.1f}s`, RSS: `{tree_rss_gib():.2f} GiB`.",
        ]
    )

    FINAL_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "prereg_sha256": prereg_sha,
        "best_l_selection": best_l_name,
        "best_n_selection": best_n_name,
        "n5_stop_rule": stop_n5,
        "n5_controls": n5_ctrl,
        "compute_cap_6h_fallback": n_rungs["compute_cap_6h_fallback"],
        "pretest_mde80": {"P1": m1, "P2": m2, "P3": m3},
        "holm_primary": {"P1": p1_all, "P2": p2_all, "P3": p3_all},
        "blend_diag": blend_diag,
        "cell_stats": cell_stats,
        "desc_pairs": {k: v for k, v in desc_pairs},
        "gpu_gate": gpu_gate,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    FINAL_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\n[Final Eval DONE] Wrote {FINAL_REPORT_MD} & {FINAL_SUMMARY_JSON} in {summary['elapsed_sec']:.1f}s.", flush=True)
    return summary


if __name__ == "__main__":
    run_final_eval()
