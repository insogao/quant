"""Local/Portable Ledger Study Runner for L7 CONCN (I072 / E061):
Holding-Count Concentration Surface for a 300,000 CNY Account.

Spec: `research_reframe/l7/concn/PREREG_CONCN.md` (frozen BEFORE computing any returns).
STRICT GUARANTEES:
- Descriptive ledger-only study (no model training).
- Imports `research_reframe.common.exec_v2.run_exec_v2_ledger` directly; zero ledger re-implementation.
- Hard date cap <= 2024-12-31 enforced on every input and output; never reads >= 2025 data.
- Single process with internal threads (<= 12 threads, <= 10 GiB RSS).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("P0_RSS_LIMIT_GIB", "10")

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    EXEC_V2_USER_FEE,
    ExecV2Config,
    is_bse_sym,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
from research_reframe.l7.sizing.study_sizing import (
    compute_ulcer_index,
    paired_loggrowth_test,
    romano_wolf_daily_stepdown,
)

M_VALUES: tuple[int, ...] = (5, 10, 20, 30, 50, 100)
Q_VALUES: tuple[float, ...] = (0.10, 0.30, 0.50)
NULL_M_VALUES: tuple[int, ...] = (5, 10, 20, 30)
CAPITAL_CNY: float = 300_000.0

DISC_SCORE_START: dt.date = dt.date(2013, 4, 1)
DISC_MAX_DATE: dt.date = dt.date(2021, 12, 31)
REP_SCORE_START: dt.date = dt.date(2022, 1, 4)
REP_MAX_DATE: dt.date = dt.date(2024, 12, 31)
EX_EP_START: dt.date = dt.date(2024, 9, 1)
EX_EP_END: dt.date = dt.date(2024, 11, 30)

SEED_NULL: int = 202612081
SEED_BOOT: int = 202612082
RSS_LIMIT_GIB: float = float(os.environ.get("P0_RSS_LIMIT_GIB", "10"))

PROTOCOL_SENTENCE: str = (
    "2022–2024 is used as a development set, but 44 prior results on this period were visible to the "
    "architect, so it is not a blind validation of those earlier conclusions."
)

DRAWDOWN_WINDOWS: tuple[tuple[str, dt.date, dt.date], ...] = (
    ("2015-06..09", dt.date(2015, 6, 1), dt.date(2015, 9, 30)),
    ("2016-01", dt.date(2016, 1, 1), dt.date(2016, 1, 31)),
    ("2018", dt.date(2018, 1, 1), dt.date(2018, 12, 31)),
)

CFG_LOT_USER: ExecV2Config = replace(
    EXEC_V2_USER_FEE,
    tercile_caps=None,
    star_one_share_increment=True,
    max_one_lot_target_mult=1.5,
)
CFG_FRAC_USER: ExecV2Config = replace(EXEC_V2_USER_FEE, tercile_caps=None)


def cell_key(m: int, q: float, mode: str) -> str:
    return f"M{m:03d}_q{int(round(q * 100)):02d}_{mode}"


def make_cell_policy_and_cfg(m: int, q: float, mode: str) -> tuple[LoserExitPolicy, ExecV2Config]:
    if mode == "LOT":
        pol = LoserExitPolicy(m=int(m), h=5, exit_mode="percentile", exit_q=float(q), capital=CAPITAL_CNY, lots=True)
        return pol, CFG_LOT_USER
    if mode == "FRAC":
        pol = LoserExitPolicy(m=int(m), h=5, exit_mode="percentile", exit_q=float(q), capital=CAPITAL_CNY, lots=False)
        return pol, CFG_FRAC_USER
    raise ValueError(f"Unknown mode: {mode!r}")


def summarize_concn_slice(
    df_slice: pd.DataFrame,
    *,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute required §6 metrics on a scored date slice of `run_exec_v2_ledger` output."""
    r = df_slice["return_"].to_numpy(dtype=np.float64)
    n = len(r)
    if n < 2:
        return {"n_days": n}
    lr = np.log1p(np.clip(r, -0.999999, None))
    logg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN)
    cagr = math.expm1(logg)
    vol = float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN))
    sharpe = float(np.mean(r) * TRADING_DAYS_PER_YEAR_CN / vol) if vol > 1e-12 else 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(nav, 1e-12))
    mdd = float(np.min(nav / peak - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    ulcer = compute_ulcer_index(r)

    nav_s = df_slice["nav"].to_numpy(dtype=np.float64)
    prev_nav = np.r_[nav_s[0] / max(1.0 + r[0], 1e-9), nav_s[:-1]]
    ann_to = float((0.5 * df_slice["turnover_notional"].to_numpy(dtype=np.float64) / np.maximum(prev_nav, 1.0)).mean() * TRADING_DAYS_PER_YEAR_CN)
    mean_pos = float(df_slice["positions"].mean())
    cash_drag_pct = float(df_slice["cash_frac"].mean() * 100.0)
    out = {
        "n_days": int(n),
        "log_growth_pct": round(logg * 100.0, 3),
        "cagr_pct": round(cagr * 100.0, 3),
        "mdd_pct": round(mdd * 100.0, 3),
        "calmar": round(calmar, 3),
        "sharpe": round(sharpe, 3),
        "ulcer_pct": round(ulcer, 3),
        "annual_turnover": round(ann_to, 3),
        "mean_held_names": round(mean_pos, 2),
        "cash_drag_pct": round(cash_drag_pct, 2),
    }
    if stats is not None:
        out["lot_oversize_skips"] = int(stats.get("lot_oversize_skips", 0))
        out["small_lot_skips"] = int(stats.get("small_lot_buy_orders", 0))
        out["total_fee"] = round(float(stats.get("total_fee", 0.0)), 2)
        out["max_identity"] = float(stats.get("max_identity", 0.0))
    return out


def summarize_benchmark_series(rets: np.ndarray) -> dict[str, Any]:
    r = np.asarray(rets, dtype=np.float64)
    lr = np.log1p(np.clip(r, -0.999999, None))
    logg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN)
    cagr = math.expm1(logg)
    vol = float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN))
    sharpe = float(np.mean(r) * TRADING_DAYS_PER_YEAR_CN / vol) if vol > 1e-12 else 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(nav, 1e-12))
    mdd = float(np.min(nav / peak - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    return {
        "n_days": int(len(r)),
        "log_growth_pct": round(logg * 100.0, 3),
        "mdd_pct": round(mdd * 100.0, 3),
        "calmar": round(calmar, 3),
        "sharpe": round(sharpe, 3),
        "ulcer_pct": round(compute_ulcer_index(r), 3),
    }


def make_random_top100_signals(
    signals: dict[pd.Timestamp, list[int]],
    seed: int,
    *,
    top_k: int = 100,
) -> dict[pd.Timestamp, list[int]]:
    """Permute ONLY the top-100 ranked names on each day, keeping ranks >100 intact.

    When passed to `run_exec_v2_ledger(..., m=M, exit_q=0.30)`, this selects `M` random names
    from that day's top-100 while preserving the exact `q=30%` rank-buffer exit logic.
    """
    rng = np.random.default_rng(seed)
    out: dict[pd.Timestamp, list[int]] = {}
    for ts in sorted(signals.keys()):
        rk = signals[ts]
        k = min(top_k, len(rk))
        if k <= 1:
            out[ts] = list(rk)
            continue
        head = np.array(rk[:k], dtype=np.int64)
        rng.shuffle(head)
        out[ts] = head.tolist() + rk[k:]
    return out


def verify_e056_base_parity(
    span_disc: dict[str, Any],
    e056_ret_path: Path,
    m100_q30_frac_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Verify exact bit-parity vs archived E056 base book (`m=100, q=30%, 1M, lots=True, EXEC_V2_DEFAULT`),
    and report correlation & fee/lot bridge vs `M=100, q=30%, FRAC (300k, EXEC_V2_USER_FEE)`.
    """
    if not e056_ret_path.exists():
        return {"skipped": f"Missing {e056_ret_path}"}
    pol_e056 = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6, lots=True)
    df_e56, st_e56 = run_exec_v2_ledger(
        span_disc["prepared"],
        span_disc["signals"],
        span_disc["sg_map"],
        pol_e056,
        cfg=EXEC_V2_DEFAULT,
        aux=span_disc["aux"],
        max_allowed_date=DISC_MAX_DATE,
    )
    df_e56["d"] = pd.to_datetime(df_e56["date"]).dt.date
    df_e56 = df_e56[df_e56["d"] >= DISC_SCORE_START].reset_index(drop=True)

    arch = pd.read_parquet(e056_ret_path)
    arch["d"] = pd.to_datetime(arch["date"]).dt.date
    m = df_e56[["d", "return_"]].merge(arch[["d", "BASE"]], on="d", how="inner")
    max_diff = float(np.max(np.abs(m["return_"].to_numpy() - m["BASE"].to_numpy())))
    out: dict[str, Any] = {
        "n_matched": int(len(m)),
        "exact_e056_config_max_abs_diff": max_diff,
        "exact_e056_parity_passed": bool(max_diff <= 1e-12),
        "exact_e056_max_identity": float(st_e56["max_identity"]),
    }
    if m100_q30_frac_df is not None:
        m2 = m100_q30_frac_df[["d", "return_"]].merge(arch[["d", "BASE"]], on="d", how="inner")
        r_f = m2["return_"].to_numpy(dtype=np.float64)
        r_b = m2["BASE"].to_numpy(dtype=np.float64)
        corr = float(np.corrcoef(r_f, r_b)[0, 1])
        d_pp = float(np.mean(np.log1p(r_f) - np.log1p(r_b)) * TRADING_DAYS_PER_YEAR_CN * 100.0)
        out["m100_q30_frac_vs_e056_corr"] = round(corr, 6)
        out["m100_q30_frac_minus_e056_logg_pp"] = round(d_pp, 3)
    return out


def _filter_signals_ex_bse(signals: dict[pd.Timestamp, list[int]], sid: dict[str, int]) -> dict[pd.Timestamp, list[int]]:
    bse_ids = {idx for sym, idx in sid.items() if is_bse_sym(sym)}
    if not bse_ids:
        return signals
    return {ts: [s for s in rk if s not in bse_ids] for ts, rk in signals.items()}


def run_concn_study(
    *,
    data_root: Path | None = None,
    out_dir: Path | None = None,
    n_null_draws: int = 200,
    b_boot: int = 5000,
    b_rw: int = 2000,
) -> dict[str, Any]:
    """Run the full E061 CONCN descriptive study locally (`<= 12` threads, `<= 10 GiB` RSS)."""
    t0 = time.perf_counter()
    root = Path(data_root) if data_root is not None else quant_root()
    concn_dir = root / "research_reframe" / "l7" / "concn"
    res_dir = Path(out_dir) if out_dir is not None else (concn_dir / "results" / "e061")
    res_dir.mkdir(parents=True, exist_ok=True)
    prereg_p = concn_dir / "PREREG_CONCN.md"
    prereg_sha = hashlib.sha256(prereg_p.read_bytes()).hexdigest() if prereg_p.exists() else "N/A"
    hpaths = resolve_histx_paths(root)

    # =========================================================================
    # 1. DISCOVERY SPAN (2013-04-01 .. 2021-12-31)
    # =========================================================================
    print(f"[CONCN] Loading Discovery span (<= {DISC_MAX_DATE})... RSS={tree_rss_gib():.2f} GiB", flush=True)
    span_disc = load_histx_span("discovery", hpaths, include_secondaries_aux=False)
    rss_disc = tree_rss_gib()
    print(f"  Discovery loaded (RSS={rss_disc:.2f} GiB, limit={RSS_LIMIT_GIB:.1f} GiB)", flush=True)
    assert rss_disc <= RSS_LIMIT_GIB, f"RSS {rss_disc:.2f} GiB > limit {RSS_LIMIT_GIB:.1f} GiB"

    disc_curves: dict[str, pd.DataFrame] = {}
    disc_stats: dict[str, dict[str, Any]] = {}
    disc_summary: dict[str, dict[str, Any]] = {}
    disc_ex2015: dict[str, dict[str, Any]] = {}

    for mode in ("LOT", "FRAC"):
        for q in Q_VALUES:
            for m in M_VALUES:
                ck = cell_key(m, q, mode)
                pol, cfg = make_cell_policy_and_cfg(m, q, mode)
                df_c, st_c = run_exec_v2_ledger(
                    span_disc["prepared"],
                    span_disc["signals"],
                    span_disc["sg_map"],
                    pol,
                    cfg=cfg,
                    aux=span_disc["aux"],
                    max_allowed_date=DISC_MAX_DATE,
                )
                assert st_c["max_identity"] < 1e-5, f"{ck} identity drift {st_c['max_identity']}"
                df_c["d"] = pd.to_datetime(df_c["date"]).dt.date
                assert df_c["d"].max() <= DISC_MAX_DATE
                df_sc = df_c[df_c["d"] >= DISC_SCORE_START].reset_index(drop=True)
                disc_curves[ck] = df_sc
                disc_stats[ck] = st_c
                disc_summary[ck] = summarize_concn_slice(df_sc, stats=st_c)
                df_ex15 = df_sc[[d.year != 2015 for d in df_sc["d"]]].reset_index(drop=True)
                disc_ex2015[ck] = summarize_concn_slice(df_ex15)
        print(f"  [Discovery {mode}] 18 cells done in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    # E056 Base Book parity check
    e056_pq = root / "research_reframe" / "l7" / "histx" / "results" / "e056" / "stage1_discovery_returns.parquet"
    e056_parity = verify_e056_base_parity(span_disc, e056_pq, disc_curves[cell_key(100, 0.30, "FRAC")])
    print(f"  [E056 Parity] {e056_parity}", flush=True)

    # Discovery benchmarks (EW_Universe_Net, EW_MicroCap_Q1_Net)
    base_ck = cell_key(100, 0.30, "LOT")
    dts_d = disc_curves[base_ck]["d"].tolist()
    bm_disc = build_span_benchmarks(
        span_disc["prepared"], span_disc["aux"], span_disc["elig_by_date"], hpaths, dts_d, max_date=DISC_MAX_DATE
    )
    disc_bm_summary: dict[str, Any] = {}
    disc_bm_ex15: dict[str, Any] = {}
    m_ex15 = np.array([d.year != 2015 for d in dts_d], dtype=bool)
    for bm_nm in ("EW_Universe_Net", "EW_MicroCap_Q1_Net"):
        arr_bm = bm_disc[bm_nm].reindex(dts_d).fillna(0.0).to_numpy(dtype=np.float64)
        disc_bm_summary[bm_nm] = summarize_benchmark_series(arr_bm)
        disc_bm_ex15[bm_nm] = summarize_benchmark_series(arr_bm[m_ex15])

    # Per-year (2013..2021) & Drawdown Windows for q=30% LOT row + benchmarks
    per_year_q30_lot: dict[str, dict[str, Any]] = {}
    for yr in sorted(set(d.year for d in dts_d)):
        my = np.array([d.year == yr for d in dts_d], dtype=bool)
        row_y: dict[str, Any] = {"n_days": int(my.sum())}
        for m in M_VALUES:
            ck = cell_key(m, 0.30, "LOT")
            sm_y = summarize_concn_slice(disc_curves[ck].loc[my].reset_index(drop=True))
            row_y[f"M{m}"] = {"logg": sm_y["log_growth_pct"], "mdd": sm_y["mdd_pct"], "calmar": sm_y["calmar"], "cash_drag": sm_y["cash_drag_pct"]}
        for bm_nm in ("EW_Universe_Net", "EW_MicroCap_Q1_Net"):
            arr_bm = bm_disc[bm_nm].reindex(dts_d).fillna(0.0).to_numpy(dtype=np.float64)
            sb = summarize_benchmark_series(arr_bm[my])
            row_y[bm_nm] = {"logg": sb["log_growth_pct"], "mdd": sb["mdd_pct"]}
        per_year_q30_lot[str(yr)] = row_y

    dd_windows_q30_lot: dict[str, dict[str, Any]] = {}
    for w_lbl, w_st, w_en in DRAWDOWN_WINDOWS:
        mw = np.array([w_st <= d <= w_en for d in dts_d], dtype=bool)
        if not np.any(mw):
            continue
        rw: dict[str, Any] = {}
        for m in M_VALUES:
            ck = cell_key(m, 0.30, "LOT")
            sub_w = disc_curves[ck].loc[mw].reset_index(drop=True)
            arr_w = sub_w["return_"].to_numpy(dtype=np.float64)
            sw = summarize_concn_slice(sub_w)
            rw[f"M{m}"] = {"cum_ret_pct": round((float(np.prod(1.0 + arr_w)) - 1.0) * 100.0, 2), "mdd_pct": sw["mdd_pct"], "ulcer_pct": sw["ulcer_pct"]}
        dd_windows_q30_lot[w_lbl] = rw

    # Random-concentration null: M in {5, 10, 20, 30}, q=30%, LOT mode, B=n_null_draws paths
    print(f"[CONCN] Running Random-Concentration Null (M in {NULL_M_VALUES}, B={n_null_draws}, LOT q=30%)...", flush=True)
    ss_null = np.random.SeedSequence(SEED_NULL)
    child_seeds = ss_null.spawn(len(NULL_M_VALUES) * n_null_draws)
    null_results: dict[str, Any] = {}
    seed_pos = 0
    for m in NULL_M_VALUES:
        t_m = time.perf_counter()
        pol_n, cfg_n = make_cell_policy_and_cfg(m, 0.30, "LOT")
        null_logg = np.empty(n_null_draws, dtype=np.float64)
        null_calmar = np.empty(n_null_draws, dtype=np.float64)
        null_mdd = np.empty(n_null_draws, dtype=np.float64)
        null_ulcer = np.empty(n_null_draws, dtype=np.float64)
        for b in range(n_null_draws):
            s_b = int(child_seeds[seed_pos].generate_state(1)[0])
            seed_pos += 1
            sigs_b = make_random_top100_signals(span_disc["signals"], s_b, top_k=100)
            df_b, _ = run_exec_v2_ledger(
                span_disc["prepared"],
                sigs_b,
                span_disc["sg_map"],
                pol_n,
                cfg=cfg_n,
                aux=span_disc["aux"],
                max_allowed_date=DISC_MAX_DATE,
            )
            df_b["d"] = pd.to_datetime(df_b["date"]).dt.date
            df_b = df_b[df_b["d"] >= DISC_SCORE_START]
            sm_b = summarize_concn_slice(df_b)
            null_logg[b] = sm_b["log_growth_pct"]
            null_calmar[b] = sm_b["calmar"]
            null_mdd[b] = sm_b["mdd_pct"]
            null_ulcer[b] = sm_b["ulcer_pct"]

        act = disc_summary[cell_key(m, 0.30, "LOT")]
        pct_logg = float(np.mean(null_logg <= act["log_growth_pct"]) * 100.0)
        pct_calmar = float(np.mean(null_calmar <= act["calmar"]) * 100.0)
        p_emp_1s = float((1 + np.sum(null_logg >= act["log_growth_pct"])) / (n_null_draws + 1))
        null_results[f"M{m}"] = {
            "b_draws": int(n_null_draws),
            "actual_logg_pct": act["log_growth_pct"],
            "null_logg_mean": round(float(np.mean(null_logg)), 3),
            "null_logg_sd": round(float(np.std(null_logg, ddof=1)), 3),
            "null_logg_p05_p50_p95": [round(float(x), 3) for x in np.quantile(null_logg, [0.05, 0.50, 0.95])],
            "actual_logg_pctile": round(pct_logg, 2),
            "p_emp_logg_1s": round(p_emp_1s, 4),
            "actual_calmar": act["calmar"],
            "null_calmar_mean": round(float(np.mean(null_calmar)), 3),
            "null_calmar_p05_p50_p95": [round(float(x), 3) for x in np.quantile(null_calmar, [0.05, 0.50, 0.95])],
            "actual_calmar_pctile": round(pct_calmar, 2),
            "null_mdd_mean": round(float(np.mean(null_mdd)), 3),
            "null_ulcer_mean": round(float(np.mean(null_ulcer)), 3),
        }
        print(
            f"  [Null M={m:2d}] actual={act['log_growth_pct']:.2f}% vs null={np.mean(null_logg):.2f}%±{np.std(null_logg,ddof=1):.2f}% "
            f"(pctile={pct_logg:.1f}%, {time.perf_counter()-t_m:.1f}s, RSS={tree_rss_gib():.2f} GiB)",
            flush=True,
        )

    # Save Discovery daily returns parquet before freeing span_disc
    disc_ret_export = pd.DataFrame({"date": dts_d})
    for ck, df_c in disc_curves.items():
        disc_ret_export[ck] = df_c["return_"].to_numpy(dtype=np.float64)
    pl.from_pandas(disc_ret_export).write_parquet(res_dir / "disc_daily_returns.parquet", compression="zstd")

    # Descriptive inference vs M=100, q=30%, LOT (17 LOT cells + Romano-Wolf across 17 comparisons)
    print(f"[CONCN] Running descriptive inference (HAC L=10 + Stationary Boot b=20 B={b_boot} + RW M=17)...", flush=True)
    r_base_lot = disc_curves[base_ck]["return_"].to_numpy(dtype=np.float64)
    base_frac_ck = cell_key(100, 0.30, "FRAC")
    r_base_frac = disc_curves[base_frac_ck]["return_"].to_numpy(dtype=np.float64)

    lot_vs_base: dict[str, Any] = {}
    lot_rw_diffs: dict[str, np.ndarray] = {}
    frac_vs_base_lot: dict[str, Any] = {}
    frac_vs_base_frac: dict[str, Any] = {}
    lot_minus_frac: dict[str, Any] = {}

    k_seed = 0
    for q in Q_VALUES:
        for m in M_VALUES:
            ck_l = cell_key(m, q, "LOT")
            ck_f = cell_key(m, q, "FRAC")
            rl = disc_curves[ck_l]["return_"].to_numpy(dtype=np.float64)
            rf = disc_curves[ck_f]["return_"].to_numpy(dtype=np.float64)

            if ck_l != base_ck:
                tst_l = paired_loggrowth_test(dts_d, rl, r_base_lot, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + k_seed)
                # Also compute two-sided p_joint for descriptive symmetry
                p_hac_2s = float(2.0 * min(tst_l["p_hac_1s"], 1.0 - tst_l["p_hac_1s"]))
                tst_l["p_hac_2s"] = round(min(1.0, p_hac_2s), 5)
                lot_vs_base[ck_l] = tst_l
                lot_rw_diffs[ck_l] = np.log1p(np.clip(rl, -0.999999, None)) - np.log1p(np.clip(r_base_lot, -0.999999, None))
                k_seed += 1

            tst_fl = paired_loggrowth_test(dts_d, rf, r_base_lot, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 200 + k_seed)
            frac_vs_base_lot[ck_f] = tst_fl
            if ck_f != base_frac_ck:
                frac_vs_base_frac[ck_f] = paired_loggrowth_test(dts_d, rf, r_base_frac, lag=10, mean_block=20.0, b_draws=b_boot, seed=SEED_BOOT + 400 + k_seed)
            lot_minus_frac[f"M{m:03d}_q{int(round(q*100)):02d}"] = paired_loggrowth_test(
                dts_d, rl, rf, lag=10, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 600 + k_seed
            )

    assert len(lot_rw_diffs) == 17, f"Expected 17 comparisons for RW, got {len(lot_rw_diffs)}"
    rw_p_17 = romano_wolf_daily_stepdown(lot_rw_diffs, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 900)
    for ck_l, rp in rw_p_17.items():
        lot_vs_base[ck_l]["rw_p_adj_17"] = rp

    del span_disc, disc_curves
    gc.collect()

    # =========================================================================
    # 2. REPLICATION SPAN (2022-01-04 .. 2024-12-31): Full, ex-BSE, ex-2024-09..11
    # =========================================================================
    print(f"[CONCN] Loading Replication span (<= {REP_MAX_DATE})... RSS={tree_rss_gib():.2f} GiB", flush=True)
    span_rep = load_histx_span("replication", hpaths, include_secondaries_aux=False)
    assert tree_rss_gib() <= RSS_LIMIT_GIB
    sigs_rep_exbse = _filter_signals_ex_bse(span_rep["signals"], span_rep["prepared"][1])

    rep_summary: dict[str, dict[str, Any]] = {"Full": {}, "ex-BSE": {}, "ex-2024-09..11": {}}
    rep_curves_full: dict[str, pd.DataFrame] = {}
    rep_curves_exbse: dict[str, pd.DataFrame] = {}

    for mode in ("LOT", "FRAC"):
        for q in Q_VALUES:
            for m in M_VALUES:
                ck = cell_key(m, q, mode)
                pol, cfg = make_cell_policy_and_cfg(m, q, mode)
                # Full
                df_f, st_f = run_exec_v2_ledger(
                    span_rep["prepared"], span_rep["signals"], span_rep["sg_map"], pol,
                    cfg=cfg, aux=span_rep["aux"], max_allowed_date=REP_MAX_DATE,
                )
                assert st_f["max_identity"] < 1e-5
                df_f["d"] = pd.to_datetime(df_f["date"]).dt.date
                assert df_f["d"].max() <= REP_MAX_DATE
                df_f = df_f[df_f["d"] >= REP_SCORE_START].reset_index(drop=True)
                rep_curves_full[ck] = df_f
                rep_summary["Full"][ck] = summarize_concn_slice(df_f, stats=st_f)

                # ex-2024-09..11
                df_ep = df_f[~df_f["d"].between(EX_EP_START, EX_EP_END)].reset_index(drop=True)
                rep_summary["ex-2024-09..11"][ck] = summarize_concn_slice(df_ep)

                # ex-BSE
                df_b, st_b = run_exec_v2_ledger(
                    span_rep["prepared"], sigs_rep_exbse, span_rep["sg_map"], pol,
                    cfg=cfg, aux=span_rep["aux"], max_allowed_date=REP_MAX_DATE,
                )
                assert st_b["max_identity"] < 1e-5
                df_b["d"] = pd.to_datetime(df_b["date"]).dt.date
                df_b = df_b[df_b["d"] >= REP_SCORE_START].reset_index(drop=True)
                rep_curves_exbse[ck] = df_b
                rep_summary["ex-BSE"][ck] = summarize_concn_slice(df_b, stats=st_b)

    dts_r = rep_curves_full[base_ck]["d"].tolist()
    rep_ret_export = pd.DataFrame({"date": dts_r})
    for ck, df_c in rep_curves_full.items():
        rep_ret_export[ck] = df_c["return_"].to_numpy(dtype=np.float64)
    pl.from_pandas(rep_ret_export).write_parquet(res_dir / "rep_daily_returns.parquet", compression="zstd")

    # Replication benchmarks (Full, ex-BSE, ex-2024-09..11)
    bm_rep = build_span_benchmarks(span_rep["prepared"], span_rep["aux"], span_rep["elig_by_date"], hpaths, dts_r, max_date=REP_MAX_DATE)
    m_exep = np.array([not (EX_EP_START <= d <= EX_EP_END) for d in dts_r], dtype=bool)
    rep_bm_summary: dict[str, dict[str, Any]] = {"Full": {}, "ex-2024-09..11": {}}
    for bm_nm in ("EW_Universe_Net", "EW_MicroCap_Q1_Net"):
        arr_r = bm_rep[bm_nm].reindex(dts_r).fillna(0.0).to_numpy(dtype=np.float64)
        rep_bm_summary["Full"][bm_nm] = summarize_benchmark_series(arr_r)
        rep_bm_summary["ex-2024-09..11"][bm_nm] = summarize_benchmark_series(arr_r[m_exep])

    # Replication paired deltas vs M=100, q=30%, LOT across all 3 lenses (for LOT cells)
    rep_lot_vs_base: dict[str, dict[str, Any]] = {"Full": {}, "ex-BSE": {}, "ex-2024-09..11": {}}
    rb_full = rep_curves_full[base_ck]["return_"].to_numpy(dtype=np.float64)
    rb_exb = rep_curves_exbse[base_ck]["return_"].to_numpy(dtype=np.float64)
    dts_r_exep = [d for d, k in zip(dts_r, m_exep) if k]
    for q in Q_VALUES:
        for m in M_VALUES:
            ck = cell_key(m, q, "LOT")
            if ck == base_ck:
                continue
            rf_c = rep_curves_full[ck]["return_"].to_numpy(dtype=np.float64)
            rb_c = rep_curves_exbse[ck]["return_"].to_numpy(dtype=np.float64)
            rep_lot_vs_base["Full"][ck] = paired_loggrowth_test(dts_r, rf_c, rb_full, lag=10, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 1100)
            rep_lot_vs_base["ex-BSE"][ck] = paired_loggrowth_test(dts_r, rb_c, rb_exb, lag=10, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 1200)
            rep_lot_vs_base["ex-2024-09..11"][ck] = paired_loggrowth_test(dts_r_exep, rf_c[m_exep], rb_full[m_exep], lag=10, mean_block=20.0, b_draws=b_rw, seed=SEED_BOOT + 1300)

    del span_rep, rep_curves_full, rep_curves_exbse
    gc.collect()

    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "meta": {
            "study": "L7 CONCN (I072 / E061) — Holding-Count Concentration Surface (300k CNY)",
            "descriptive_only": True,
            "prereg_sha256": prereg_sha,
            "hard_date_cap": str(REP_MAX_DATE),
            "discovery_span": "2013-04-01..2021-12-31",
            "replication_span": "2022-01-04..2024-12-31",
            "capital_cny": CAPITAL_CNY,
            "fee_schedule": "EXEC_V2_USER_FEE (0.85bp comm no-min + 0.1bp transfer + hist stamp + tick spread/impact)",
            "b_boot": int(b_boot),
            "b_rw": int(b_rw),
            "n_null_draws": int(n_null_draws),
            "elapsed_sec": elapsed,
            "peak_rss_gib": round(tree_rss_gib(), 3),
            "protocol_sentence": PROTOCOL_SENTENCE,
        },
        "e056_base_parity": e056_parity,
        "discovery_surface": disc_summary,
        "discovery_ex2015": disc_ex2015,
        "discovery_benchmarks": {"Full": disc_bm_summary, "ex-2015": disc_bm_ex15},
        "discovery_lot_vs_base100_q30": lot_vs_base,
        "discovery_frac_vs_base100_q30_lot": frac_vs_base_lot,
        "discovery_frac_vs_base100_q30_frac": frac_vs_base_frac,
        "discovery_lot_minus_frac": lot_minus_frac,
        "discovery_per_year_q30_lot": per_year_q30_lot,
        "discovery_drawdown_windows_q30_lot": dd_windows_q30_lot,
        "random_concentration_null_q30_lot": null_results,
        "replication_surface": rep_summary,
        "replication_benchmarks": rep_bm_summary,
        "replication_lot_vs_base100_q30": rep_lot_vs_base,
    }

    (res_dir / "concn_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report_concn_md(summary, res_dir / "REPORT_CONCN.md")
    print(f"[CONCN] DONE in {elapsed}s -> {res_dir / 'REPORT_CONCN.md'}", flush=True)
    return summary


def _write_report_concn_md(s: dict[str, Any], path: Path) -> None:
    ds = s["discovery_surface"]
    de = s["discovery_ex2015"]
    dbm = s["discovery_benchmarks"]
    lvb = s["discovery_lot_vs_base100_q30"]
    lmf = s["discovery_lot_minus_frac"]
    rs = s["replication_surface"]
    rbm = s["replication_benchmarks"]
    rvb = s["replication_lot_vs_base100_q30"]
    ep = s["e056_base_parity"]

    lines = [
        "# L7 CONCN (`I072` / `E061`): Holding-Count Surface for a 300k CNY Account — Report (`REPORT_CONCN.md`)",
        "",
        f"- **Pre-registration (`PREREG_CONCN.md`) `sha256`:** `{s['meta']['prereg_sha256']}`",
        f"- **Study Type:** Descriptive ledger-only study (`{s['meta']['capital_cny']:,.0f}` CNY, `{s['meta']['fee_schedule']}`, `run_exec_v2_ledger` imported directly).",
        f"- **Discovery:** `{s['meta']['discovery_span']}`; **Replication:** `{s['meta']['replication_span']}` (hard cap `<= {s['meta']['hard_date_cap']}`).",
        f"- **E056 Base Parity Check:** exact E056 config (`1M`, `lots=True`, `EXEC_V2_DEFAULT`) `max|diff| = {ep.get('exact_e056_config_max_abs_diff')}` (`passed={ep.get('exact_e056_parity_passed')}`); `M=100, q=30%, FRAC (300k, EXEC_V2_USER_FEE)` vs E056 Base `corr = {ep.get('m100_q30_frac_vs_e056_corr')}`, `ΔLogG = {ep.get('m100_q30_frac_minus_e056_logg_pp')} pp/yr`.",
        "- **Protocol Notice (verbatim):**",
        f"  > {s['meta']['protocol_sentence']}",
        "",
        "## 1. Opening Returns Table — Primary Row (`q = 30%`, Discovery `2013-04-01..2021-12-31`)",
        "| Book (`q=30%`) | Mode | LogG (%) | MDD (%) | Calmar | Sharpe | Ulcer (%) | TO | Mean N | Cash Drag | Over1.5x Skips | `ΔLogG` vs `M100 LOT` | HAC `t` | `p_joint` | RW `p_17` | `ex-2015` LogG / MDD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mode in ("LOT", "FRAC"):
        for m in M_VALUES:
            ck = cell_key(m, 0.30, mode)
            r = ds[ck]
            re = de[ck]
            if mode == "LOT" and m == 100:
                d_str, t_str, pj_str, rw_str = "ref (0.000)", "—", "—", "—"
            elif mode == "LOT":
                tv = lvb[ck]
                d_str = f"{tv['delta_logg_pp']:+.3f}"
                t_str = f"{tv['hac_t']:+.3f}"
                pj_str = f"{tv['p_joint_1s']:.4f}"
                rw_str = f"{tv.get('rw_p_adj_17', 1.0):.4f}"
            else:
                tv = s["discovery_frac_vs_base100_q30_lot"][ck]
                d_str = f"{tv['delta_logg_pp']:+.3f}"
                t_str = f"{tv['hac_t']:+.3f}"
                pj_str = f"{tv['p_joint_1s']:.4f}"
                rw_str = "—"
            lines.append(
                f"| `M={m:3d}` | `{mode}` | {r['log_growth_pct']} | {r['mdd_pct']} | {r['calmar']} | {r['sharpe']} | "
                f"{r['ulcer_pct']} | {r['annual_turnover']} | {r['mean_held_names']} | {r['cash_drag_pct']}% | "
                f"{r.get('lot_oversize_skips', 0)} | `{d_str}` | `{t_str}` | {pj_str} | {rw_str} | "
                f"{re['log_growth_pct']}% / {re['mdd_pct']}% |"
            )
    for bm_nm in ("EW_Universe_Net", "EW_MicroCap_Q1_Net"):
        b = dbm["Full"][bm_nm]
        be = dbm["ex-2015"][bm_nm]
        lines.append(
            f"| `{bm_nm}` | BM | {b['log_growth_pct']} | {b['mdd_pct']} | {b['calmar']} | {b['sharpe']} | "
            f"{b['ulcer_pct']} | — | — | 0.0% | — | — | — | — | — | {be['log_growth_pct']}% / {be['mdd_pct']}% |"
        )

    lines.extend([
        "",
        "## 2. Full `6 × 3` Concentration Surface (`M × q`, Discovery `2013-04-01..2021-12-31`)",
        "### 2.1 `LOT` Mode (`300,000 CNY`, 100-share / STAR 200+1 / 1.5× skip)",
        "| Cell | LogG (%) | MDD (%) | Calmar | Sharpe | Ulcer (%) | TO | Mean N | Cash Drag | Over1.5x Skips | `ΔLogG` vs `M100_q30_LOT` | HAC `t` | `p_joint` | RW `p_17` | `LOT − FRAC` (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for q in Q_VALUES:
        for m in M_VALUES:
            ck = cell_key(m, q, "LOT")
            r = ds[ck]
            lf = lmf[f"M{m:03d}_q{int(round(q*100)):02d}"]
            if ck == cell_key(100, 0.30, "LOT"):
                d_s, t_s, pj_s, rw_s = "ref", "—", "—", "—"
            else:
                tv = lvb[ck]
                d_s, t_s, pj_s, rw_s = f"{tv['delta_logg_pp']:+.3f}", f"{tv['hac_t']:+.3f}", f"{tv['p_joint_1s']:.4f}", f"{tv.get('rw_p_adj_17', 1.0):.4f}"
            lines.append(
                f"| `{ck}` | {r['log_growth_pct']} | {r['mdd_pct']} | {r['calmar']} | {r['sharpe']} | {r['ulcer_pct']} | "
                f"{r['annual_turnover']} | {r['mean_held_names']} | {r['cash_drag_pct']}% | {r.get('lot_oversize_skips', 0)} | "
                f"`{d_s}` | `{t_s}` | {pj_s} | {rw_s} | `{lf['delta_logg_pp']:+.3f}` |"
            )

    lines.extend([
        "",
        "### 2.2 `FRAC` Mode (Fractional Shares, No Lot Constraint)",
        "| Cell | LogG (%) | MDD (%) | Calmar | Sharpe | Ulcer (%) | TO | Mean N | Cash Drag | `ΔLogG` vs `M100_q30_FRAC` | HAC `t` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for q in Q_VALUES:
        for m in M_VALUES:
            ck = cell_key(m, q, "FRAC")
            r = ds[ck]
            if ck == cell_key(100, 0.30, "FRAC"):
                d_s, t_s = "ref", "—"
            else:
                tv = s["discovery_frac_vs_base100_q30_frac"][ck]
                d_s, t_s = f"{tv['delta_logg_pp']:+.3f}", f"{tv['hac_t']:+.3f}"
            lines.append(
                f"| `{ck}` | {r['log_growth_pct']} | {r['mdd_pct']} | {r['calmar']} | {r['sharpe']} | {r['ulcer_pct']} | "
                f"{r['annual_turnover']} | {r['mean_held_names']} | {r['cash_drag_pct']}% | `{d_s}` | `{t_s}` |"
            )

    lines.extend([
        "",
        "## 3. Random-Concentration Null (`M` Random Names from Top-100, `q = 30%`, `LOT`, `B = 200`)",
        "| `M` | Actual LogG (%) | Null Mean ± SD (%) | Null `[P05, P50, P95]` | Actual Pctile (LogG) | `p_emp_1s` | Actual Calmar | Null Calmar Mean `[P05, P50, P95]` | Actual Pctile (Calmar) |",
        "|---|---:|---:|---|---:|---:|---:|---|---:|",
    ])
    for m in NULL_M_VALUES:
        nr = s["random_concentration_null_q30_lot"][f"M{m}"]
        lines.append(
            f"| `M={m}` | **{nr['actual_logg_pct']}** | {nr['null_logg_mean']} ± {nr['null_logg_sd']} | `{nr['null_logg_p05_p50_p95']}` | "
            f"**{nr['actual_logg_pctile']}%** | {nr['p_emp_logg_1s']} | **{nr['actual_calmar']}** | {nr['null_calmar_mean']} `{nr['null_calmar_p05_p50_p95']}` | **{nr['actual_calmar_pctile']}%** |"
        )

    lines.extend([
        "",
        "## 4. Per-Year Discovery (`2013–2021`, `q = 30%`, `LOT`) & Drawdown Windows",
        "| Year | Days | `M=5` | `M=10` | `M=20` | `M=30` | `M=50` | `M=100` | `EW_Univ` | `EW_MicroCap` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for yr, r in s["discovery_per_year_q30_lot"].items():
        cols = [f"{r[f'M{m}']['logg']:+.1f}% ({r[f'M{m}']['mdd']:.1f}%)" for m in M_VALUES]
        b1 = f"{r['EW_Universe_Net']['logg']:+.1f}%"
        b2 = f"{r['EW_MicroCap_Q1_Net']['logg']:+.1f}%"
        lines.append(f"| {yr} | {r['n_days']} | " + " | ".join(cols) + f" | {b1} | {b2} |")

    lines.extend(["", "### 4.1 Drawdown Windows (`q = 30%`, `LOT`: `CumRet% / MDD% / Ulcer%`)"])
    for wl, wd in s["discovery_drawdown_windows_q30_lot"].items():
        parts = ", ".join(f"`{k}`: {v['cum_ret_pct']}%/{v['mdd_pct']}%/{v['ulcer_pct']}%" for k, v in wd.items())
        lines.append(f"- **{wl}:** {parts}")

    lines.extend([
        "",
        "## 5. Replication Span (`2022-01-04..2024-12-31`, `q = 30%`, `LOT` & `FRAC`)",
        "| Book (`q=30%`) | Mode | Full LogG / MDD / Calmar | `ex-BSE` LogG / MDD / Calmar | `ex-2024-09..11` LogG / MDD / Calmar | Full `ΔLogG` vs `M100 LOT` (`t`) | `ex-BSE Δ` (`t`) | `ex-ep Δ` (`t`) | Full Cash Drag / Skips |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for mode in ("LOT", "FRAC"):
        for m in M_VALUES:
            ck = cell_key(m, 0.30, mode)
            rf = rs["Full"][ck]
            rb = rs["ex-BSE"][ck]
            re = rs["ex-2024-09..11"][ck]
            if mode == "LOT" and m != 100:
                df_d = f"{rvb['Full'][ck]['delta_logg_pp']:+.2f} ({rvb['Full'][ck]['hac_t']:+.2f})"
                db_d = f"{rvb['ex-BSE'][ck]['delta_logg_pp']:+.2f} ({rvb['ex-BSE'][ck]['hac_t']:+.2f})"
                de_d = f"{rvb['ex-2024-09..11'][ck]['delta_logg_pp']:+.2f} ({rvb['ex-2024-09..11'][ck]['hac_t']:+.2f})"
            else:
                df_d = db_d = de_d = "ref" if (mode == "LOT" and m == 100) else "—"
            lines.append(
                f"| `M={m:3d}` | `{mode}` | {rf['log_growth_pct']}% / {rf['mdd_pct']}% / {rf['calmar']} | "
                f"{rb['log_growth_pct']}% / {rb['mdd_pct']}% / {rb['calmar']} | "
                f"{re['log_growth_pct']}% / {re['mdd_pct']}% / {re['calmar']} | "
                f"`{df_d}` | `{db_d}` | `{de_d}` | {rf['cash_drag_pct']}% / {rf.get('lot_oversize_skips', 0)} |"
            )
    for bm_nm in ("EW_Universe_Net", "EW_MicroCap_Q1_Net"):
        bf = rbm["Full"][bm_nm]
        be = rbm["ex-2024-09..11"][bm_nm]
        lines.append(
            f"| `{bm_nm}` | BM | {bf['log_growth_pct']}% / {bf['mdd_pct']}% / {bf['calmar']} | — | "
            f"{be['log_growth_pct']}% / {be['mdd_pct']}% / {be['calmar']} | — | — | — | — |"
        )

    lines.extend([
        "",
        "### 5.1 Replication Full `6 × 3` `LOT` Surface (`LogG% / MDD% / Calmar`)",
        "| `M` | `q = 10%` (Full / ex-BSE / ex-ep) | `q = 30%` (Full / ex-BSE / ex-ep) | `q = 50%` (Full / ex-BSE / ex-ep) |",
        "|---:|---|---|---|",
    ])
    for m in M_VALUES:
        cells = []
        for q in Q_VALUES:
            ck = cell_key(m, q, "LOT")
            cells.append(
                f"{rs['Full'][ck]['log_growth_pct']}% ({rs['Full'][ck]['calmar']}) / "
                f"{rs['ex-BSE'][ck]['log_growth_pct']}% / {rs['ex-2024-09..11'][ck]['log_growth_pct']}%"
            )
        lines.append(f"| `M={m:3d}` | " + " | ".join(cells) + " |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E061 CONCN holding-count surface study locally.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--null-draws", type=int, default=200)
    ap.add_argument("--boot-draws", type=int, default=5000)
    ap.add_argument("--rw-draws", type=int, default=2000)
    args = ap.parse_args()
    run_concn_study(
        data_root=args.data_root,
        out_dir=args.output_dir,
        n_null_draws=args.null_draws,
        b_boot=args.boot_draws,
        b_rw=args.rw_draws,
    )


if __name__ == "__main__":
    main()
