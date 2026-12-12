"""L7 V1-CONVERGE Step 0 Remaining Items (Assumption Audit §E Actions 3, 4, 5).

1. Action 3: NEEQ contamination (`is_pre_bse_listing` via `securities_master.pre_bse_cutoff_date`)
   and BSE zero-auction-volume opens (`auc_vol <= 0` / missing 09:30 bar in `open_auction_2022_2024.parquet`).
   Re-runs L1 M=30 with (a) pre-BSE NEEQ excluded and (b) BSE zero-auction opens unfilled; reports
   Delta LogG, Delta MDD, and post-fix S0b null percentile.
2. Action 4: S0a Survivorship audit using Tushare `stock_basic` delistings (`list_status in {D, P}`,
   2011-01-04..2024-12-31, A-shares) vs panel last bar (`panel_2011_2021` + `panel_20_24`), pass rule
   >= 95% within 5 trading days of delist_date, plus `stale_haircut in {0.5, 0.9, 1.0}` sensitivity.
3. Action 5: Noise floor — Baseline L1 M=30 (5 phases) AND L_V1 (5 seeds x 5 rebalance phases = 25 paths)
   on Discovery (2013-04..2021-12) and Replication (2022-24), plus N5 staggered book (5 sub-books,
   1 rebalanced per day, descriptive).

Strictly <= 2024-12-31. Local CPU only. No git commit.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("P0_RSS_LIMIT_GIB", "12")

import datetime as dt
import gc
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common import reference as ref
from research_reframe.common.exec_v2 import is_bse_sym, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import cdar_95, ulcer_index
from research_reframe.l7.concn.study_concn import (
    CAPITAL_CNY,
    CFG_LOT_USER,
    DISC_MAX_DATE,
    DISC_SCORE_START,
    REP_MAX_DATE,
    REP_SCORE_START,
)
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths
from research_reframe.l7.v1_converge.study_s0b import POL_M30, _signals_from_pred_parquet, summarize_returns

OUT_DIR: Path = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "step0_rest"
PREDS_DIR: Path = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "preds"
S0B_JSON: Path = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "s0b" / "s0b_summary.json"
L_V1_SEEDS: tuple[int, ...] = (20261128, 20261129, 20261130, 20261131, 20261132)


def _ts_code_to_canon(ts_code: str) -> str:
    code, ex = ts_code.split(".")
    if ex == "SH":
        return f"{code}.XSHG"
    if ex == "SZ":
        return f"{code}.XSHE"
    if ex == "BJ":
        return f"{code}.XBSE"
    return ts_code


def _is_b_share_code(code: str) -> bool:
    return code.startswith(("200", "900"))


def _shift_signals_phase(
    signals: dict[pd.Timestamp, list[int]],
    offset: int,
) -> dict[pd.Timestamp, list[int]]:
    """Drop the first `offset` signal dates so `LoserExitPolicy(h=5)` shifts its rebalance phase by `offset` days."""
    if offset <= 0:
        return signals
    keys = sorted(signals.keys())
    return {ts: signals[ts] for ts in keys[offset:]}


def _run_m30(
    span: dict[str, Any],
    signals: dict[pd.Timestamp, list[int]],
    *,
    score_start: dt.date,
    max_date: dt.date,
    cfg: Any = CFG_LOT_USER,
    buy_exclude_mask: np.ndarray | None = None,
    record_held: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any], dict[int, list[int]]]:
    held: dict[int, list[int]] = {}

    def _rec(ti: int, pos: dict[int, dict[str, Any]], _a: Any, _aux: Any) -> list[tuple[int, str]]:
        held[ti] = list(pos.keys())
        return []

    df, st = run_exec_v2_ledger(
        span["prepared"],
        signals,
        span["sg_map"],
        POL_M30,
        cfg=cfg,
        aux=span["aux"],
        max_allowed_date=max_date,
        overlay_day_end_fn=_rec if record_held else None,
        buy_exclude_mask=buy_exclude_mask,
    )
    df["d"] = pd.to_datetime(df["date"]).dt.date
    df = df[df["d"] >= score_start].reset_index(drop=True)
    return df, st, held


# ---------------------------------------------------------------------------
# Action 3: NEEQ contamination (`is_pre_bse_listing`) & BSE zero-auction opens
# ---------------------------------------------------------------------------

def run_action3_neeq_and_bse_auction(
    hpaths: dict[str, Path],
    span_disc: dict[str, Any],
    span_rep: dict[str, Any],
    s0b: dict[str, Any],
) -> dict[str, Any]:
    print("[Action 3] Auditing is_pre_bse_listing & BSE zero-auction opens...", flush=True)
    sm = ref.load_securities_master()
    bse_cut = sm.filter(pl.col("pre_bse_cutoff_date").is_not_null()).select(
        ["symbol", "pre_bse_cutoff_date", "bse_list_date", "pre_bse_cutoff_quality"]
    )
    cut_map = dict(zip(bse_cut["symbol"].to_list(), bse_cut["pre_bse_cutoff_date"].to_list()))

    # 1. Count `is_pre_bse_listing` rows in raw research panels (<=2024)
    panel_counts: dict[str, Any] = {}
    for pname, ppath, cap_d in (
        ("panel_2011_2021", hpaths["panel_11_21"], DISC_MAX_DATE),
        ("panel_2020_2024", hpaths["panel_20_24"], REP_MAX_DATE),
    ):
        pf = (
            pl.scan_parquet(ppath)
            .select(["symbol", pl.col("date").cast(pl.Date)])
            .filter(pl.col("date") <= pl.lit(cap_d))
            .collect(engine="streaming")
        )
        j = pf.join(bse_cut, on="symbol", how="inner")
        pre = j.filter(pl.col("date") < pl.col("pre_bse_cutoff_date"))
        panel_counts[pname] = {
            "total_panel_rows": int(pf.height),
            "bse_symbol_rows": int(j.height),
            "is_pre_bse_listing_rows": int(pre.height),
            "is_pre_bse_listing_symbols": int(pre["symbol"].n_unique()) if pre.height > 0 else 0,
            "min_pre_date": str(pre["date"].min()) if pre.height > 0 else None,
            "max_pre_date": str(pre["date"].max()) if pre.height > 0 else None,
        }

    # 2. Measure occurrences & weight in E056/E059/E061 books (L1 M=30 & M=100)
    def _audit_book_pre_bse(span: dict[str, Any], score_start: dt.date, max_date: dt.date, m_val: int) -> dict[str, Any]:
        dates, sid, _ = span["prepared"]
        inv_sid = {v: k for k, v in sid.items()}
        pol = LoserExitPolicy(m=m_val, h=5, exit_mode="percentile", exit_q=0.30, capital=CAPITAL_CNY, lots=True)
        held: dict[int, list[int]] = {}
        df, _ = run_exec_v2_ledger(
            span["prepared"], span["signals"], span["sg_map"], pol, cfg=CFG_LOT_USER, aux=span["aux"],
            max_allowed_date=max_date,
            overlay_day_end_fn=lambda ti, pos, _a, _aux: (held.setdefault(ti, list(pos.keys())), [])[1],
        )
        pre_pos_days = 0
        tot_pos_days = 0
        pre_syms = set()
        for ti, syms in held.items():
            d_dt = dates[ti].date()
            if d_dt < score_start:
                continue
            tot_pos_days += len(syms)
            for s in syms:
                sym = inv_sid[s]
                cd = cut_map.get(sym)
                if cd is not None and d_dt < cd:
                    pre_pos_days += 1
                    pre_syms.add(sym)
        return {
            "m": m_val,
            "total_stock_days": tot_pos_days,
            "pre_bse_stock_days": pre_pos_days,
            "pre_bse_weight_pct": round(100.0 * pre_pos_days / max(tot_pos_days, 1), 4),
            "pre_bse_unique_syms": len(pre_syms),
        }

    book_occ = {
        "disc_M30": _audit_book_pre_bse(span_disc, DISC_SCORE_START, DISC_MAX_DATE, 30),
        "disc_M100": _audit_book_pre_bse(span_disc, DISC_SCORE_START, DISC_MAX_DATE, 100),
        "rep_M30": _audit_book_pre_bse(span_rep, REP_SCORE_START, REP_MAX_DATE, 30),
        "rep_M100": _audit_book_pre_bse(span_rep, REP_SCORE_START, REP_MAX_DATE, 100),
    }

    # 3. Build (a) pre-BSE exclusion signal filter & (b) BSE zero-auction-volume buy_exclude_mask
    def _exclude_pre_bse_signals(span: dict[str, Any]) -> dict[pd.Timestamp, list[int]]:
        _, sid, _ = span["prepared"]
        inv_sid = {v: k for k, v in sid.items()}
        out: dict[pd.Timestamp, list[int]] = {}
        for ts, rk in span["signals"].items():
            d_dt = ts.date()
            out[ts] = [
                s for s in rk
                if not (inv_sid[s] in cut_map and d_dt < cut_map[inv_sid[s]])
            ]
        return out

    # Build BSE zero-auction mask on Replication (2022-2024) from open_auction_2022_2024.parquet
    oa = (
        pl.scan_parquet(hpaths["m5_vwap_22_24"])
        .select(["symbol", pl.col("date").cast(pl.Date), "auc_vol", "has_570_bar"])
        .filter(pl.col("date") <= pl.lit(REP_MAX_DATE))
        .collect(engine="streaming")
    )
    dates_r, sid_r, _ = span_rep["prepared"]
    did_r = {ts.date(): i for i, ts in enumerate(dates_r)}
    # Default: for BSE symbols on dates >= 2022-01-04, treat open as zero-auction unless proven auc_vol > 0
    bse_sids = np.array([idx for sym, idx in sid_r.items() if is_bse_sym(sym)], dtype=np.int32)
    bse_zero_auc_mask = np.zeros((len(dates_r), len(sid_r)), dtype=bool)
    if len(bse_sids) > 0:
        bse_zero_auc_mask[:, bse_sids] = True
        # Unmask rows where open_auction has auc_vol > 0
        oa_pos = oa.filter(pl.col("auc_vol").is_not_null() & (pl.col("auc_vol") > 0.0))
        for sym, d_dt in zip(oa_pos["symbol"].to_list(), oa_pos["date"].to_list()):
            ti = did_r.get(d_dt)
            si = sid_r.get(sym)
            if ti is not None and si is not None and is_bse_sym(sym):
                bse_zero_auc_mask[ti, si] = False

    # Count BSE zero-auction fraction among active BSE rows in Replication
    bse_elig_tot = 0
    bse_zero_tot = 0
    for d_dt, es in span_rep["elig_by_date"].items():
        if d_dt < REP_SCORE_START:
            continue
        ti = did_r.get(d_dt)
        if ti is None:
            continue
        for s in es:
            if s in set(bse_sids.tolist()):
                bse_elig_tot += 1
                if bse_zero_auc_mask[ti, s]:
                    bse_zero_tot += 1

    # Re-run L1 M=30: baseline vs (a) pre-BSE excluded vs (a)+(b) BSE zero-auction unfilled
    df_d_base, _, _ = _run_m30(span_disc, span_disc["signals"], score_start=DISC_SCORE_START, max_date=DISC_MAX_DATE)
    sigs_d_clean = _exclude_pre_bse_signals(span_disc)
    df_d_fix, _, _ = _run_m30(span_disc, sigs_d_clean, score_start=DISC_SCORE_START, max_date=DISC_MAX_DATE)

    df_r_base, _, _ = _run_m30(span_rep, span_rep["signals"], score_start=REP_SCORE_START, max_date=REP_MAX_DATE)
    sigs_r_clean = _exclude_pre_bse_signals(span_rep)
    df_r_fix_a, _, _ = _run_m30(span_rep, sigs_r_clean, score_start=REP_SCORE_START, max_date=REP_MAX_DATE)
    df_r_fix_ab, _, _ = _run_m30(
        span_rep, sigs_r_clean, score_start=REP_SCORE_START, max_date=REP_MAX_DATE, buy_exclude_mask=bse_zero_auc_mask
    )

    sm_d_base = summarize_returns(df_d_base["return_"].to_numpy())
    sm_d_fix = summarize_returns(df_d_fix["return_"].to_numpy())
    sm_r_base = summarize_returns(df_r_base["return_"].to_numpy())
    sm_r_a = summarize_returns(df_r_fix_a["return_"].to_numpy())
    sm_r_ab = summarize_returns(df_r_fix_ab["return_"].to_numpy())

    # Approximate S0b null percentile after fix using S0b null mean/sd & p95 (exact if > p95 -> 100.0% or normal CDF)
    def _s0b_pct_note(logg_pct: float, s0b_blk: dict[str, Any]) -> dict[str, Any]:
        nl = s0b_blk["MatchedRandom30_Null"]
        exc = round(logg_pct - nl["logg_median_pct"], 3)
        above_p95 = bool(logg_pct > nl["logg_p95_pct"])
        z = (logg_pct - nl["logg_mean_pct"]) / max(nl["logg_sd_pct"], 1e-6)
        from scipy.stats import norm
        return {
            "logg_pct": logg_pct,
            "s0b_null_median_pct": nl["logg_median_pct"],
            "s0b_null_p80_pct": nl["logg_p80_pct"],
            "s0b_null_p95_pct": nl["logg_p95_pct"],
            "excess_vs_null_median_pp": exc,
            "above_p95": above_p95,
            "approx_percentile": 100.0 if z > 3.5 else round(float(norm.cdf(z) * 100.0), 2),
        }

    return {
        "panel_pre_bse_counts": panel_counts,
        "book_pre_bse_occurrences": book_occ,
        "bse_zero_auction_rate_rep": {
            "bse_elig_stock_days": bse_elig_tot,
            "bse_zero_auc_stock_days": bse_zero_tot,
            "zero_auc_pct": round(100.0 * bse_zero_tot / max(bse_elig_tot, 1), 2),
        },
        "discovery": {
            "base": sm_d_base,
            "fix_pre_bse_excl": sm_d_fix,
            "delta_logg_pp": round(sm_d_fix["log_growth_pct"] - sm_d_base["log_growth_pct"], 3),
            "delta_mdd_pp": round(sm_d_fix["mdd_pct"] - sm_d_base["mdd_pct"], 3),
            "s0b_after_fix": _s0b_pct_note(sm_d_fix["log_growth_pct"], s0b["discovery"]["slices"]["ALL"]),
        },
        "replication": {
            "base": sm_r_base,
            "fix_a_pre_bse_excl": sm_r_a,
            "fix_ab_pre_bse_and_zero_auc": sm_r_ab,
            "delta_a_logg_pp": round(sm_r_a["log_growth_pct"] - sm_r_base["log_growth_pct"], 3),
            "delta_ab_logg_pp": round(sm_r_ab["log_growth_pct"] - sm_r_base["log_growth_pct"], 3),
            "delta_ab_mdd_pp": round(sm_r_ab["mdd_pct"] - sm_r_base["mdd_pct"], 3),
            "s0b_after_fix_ab": _s0b_pct_note(sm_r_ab["log_growth_pct"], s0b["replication_full"]["slices"]["ALL"]),
        },
    }


# ---------------------------------------------------------------------------
# Action 4: S0a Survivorship (Tushare stock_basic D/P + haircut {0.5, 0.9, 1.0})
# ---------------------------------------------------------------------------

def run_action4_s0a_survivorship(
    hpaths: dict[str, Path],
    span_disc: dict[str, Any],
    span_rep: dict[str, Any],
) -> dict[str, Any]:
    print("[Action 4] Running S0a survivorship audit (Tushare D/P + haircut {0.5, 0.9, 1.0})...", flush=True)
    sb = pl.read_parquet(quant_root() / "datahub" / "_raw" / "tushare" / "stock_basic.parquet")
    dp = sb.filter(pl.col("list_status").is_in(["D", "P"]))
    dp_rows = []
    for r in dp.select(["ts_code", "symbol", "name", "list_status", "list_date", "delist_date"]).iter_rows(named=True):
        dd_s = r["delist_date"]
        if not dd_s or len(str(dd_s)) != 8:
            continue
        dd = dt.date(int(dd_s[:4]), int(dd_s[4:6]), int(dd_s[6:8]))
        if _is_b_share_code(str(r["symbol"])):
            continue
        if dt.date(2011, 1, 4) <= dd <= dt.date(2024, 12, 31):
            dp_rows.append({
                "symbol": _ts_code_to_canon(r["ts_code"]),
                "name": r["name"],
                "list_status": r["list_status"],
                "delist_date": dd,
            })
    dp_df = pl.DataFrame(dp_rows)

    # Last bar per symbol in research panels (<= 2024-12-31)
    p11 = pl.scan_parquet(hpaths["panel_11_21"]).select(["symbol", pl.col("date").cast(pl.Date)]).filter(pl.col("date") <= DISC_MAX_DATE).group_by("symbol").agg(pl.col("date").max().alias("last_bar_11_21")).collect(engine="streaming")
    p20 = pl.scan_parquet(hpaths["panel_20_24"]).select(["symbol", pl.col("date").cast(pl.Date)]).filter(pl.col("date") <= REP_MAX_DATE).group_by("symbol").agg(pl.col("date").max().alias("last_bar_20_24")).collect(engine="streaming")
    last_bars = p11.join(p20, on="symbol", how="full", coalesce=True).with_columns(
        pl.max_horizontal("last_bar_11_21", "last_bar_20_24").alias("panel_last_bar")
    ).select(["symbol", "panel_last_bar"])

    # Also join securities_master `delist_reason_class` and `last_bar_date` (raw 1d)
    sm = ref.load_securities_master().select(["symbol", "last_bar_date", "delist_reason_class", "delist_reason_title"])
    cal = ref.load_trade_calendar(max_date="2025-01-01").filter(pl.col("is_open")).sort("date")["date"].to_list()
    cal_idx = {d: i for i, d in enumerate(cal)}

    def _prev_td_idx(d: dt.date) -> int:
        # Nearest open trading day <= d
        lo, hi = 0, len(cal) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if cal[mid] <= d:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(0, hi)

    j = dp_df.join(last_bars, on="symbol", how="left").join(sm, on="symbol", how="left")
    n_tot = j.height
    n_present_panel = 0
    n_within_5td = 0
    n_within_20td = 0
    n_within_5td_raw1d = 0
    n_merger_like = 0
    by_year: dict[str, dict[str, int]] = {}
    miss_examples = []

    for row in j.iter_rows(named=True):
        dd = row["delist_date"]
        yr = str(dd.year)
        by_year.setdefault(yr, {"total": 0, "in_panel": 0, "within_5td": 0, "within_20td": 0})
        by_year[yr]["total"] += 1
        di_del = _prev_td_idx(dd)
        is_m = row["delist_reason_class"] == "active_or_merger"
        if is_m:
            n_merger_like += 1

        pb = row["panel_last_bar"]
        rb = row["last_bar_date"]
        if rb is not None and rb <= dt.date(2024, 12, 31):
            gap_raw = di_del - _prev_td_idx(rb)
            if gap_raw <= 5:
                n_within_5td_raw1d += 1

        if pb is not None:
            n_present_panel += 1
            by_year[yr]["in_panel"] += 1
            gap_td = di_del - _prev_td_idx(pb)
            if gap_td <= 5:
                n_within_5td += 1
                by_year[yr]["within_5td"] += 1
            if gap_td <= 20:
                n_within_20td += 1
                by_year[yr]["within_20td"] += 1
            if gap_td > 5 and len(miss_examples) < 15:
                miss_examples.append({
                    "symbol": row["symbol"], "name": row["name"], "delist_date": str(dd),
                    "panel_last_bar": str(pb), "raw_1d_last_bar": str(rb), "gap_td": int(gap_td),
                })
        else:
            if len(miss_examples) < 15:
                miss_examples.append({
                    "symbol": row["symbol"], "name": row["name"], "delist_date": str(dd),
                    "panel_last_bar": None, "raw_1d_last_bar": str(rb), "gap_td": None,
                })

    pct_in_panel = round(100.0 * n_present_panel / max(n_tot, 1), 2)
    pct_5td = round(100.0 * n_within_5td / max(n_tot, 1), 2)
    pct_20td = round(100.0 * n_within_20td / max(n_tot, 1), 2)
    pct_5td_raw = round(100.0 * n_within_5td_raw1d / max(n_tot, 1), 2)

    # Haircut sensitivity {0.5, 0.9, 1.0} on L1 M=30 (Discovery & Replication)
    haircuts: dict[str, dict[str, Any]] = {"discovery": {}, "replication": {}}
    for hc in (0.5, 0.9, 1.0):
        cfg_hc = replace(CFG_LOT_USER, stale_haircut=hc)
        df_d, st_d, _ = _run_m30(span_disc, span_disc["signals"], score_start=DISC_SCORE_START, max_date=DISC_MAX_DATE, cfg=cfg_hc)
        df_r, st_r, _ = _run_m30(span_rep, span_rep["signals"], score_start=REP_SCORE_START, max_date=REP_MAX_DATE, cfg=cfg_hc)
        sm_d = summarize_returns(df_d["return_"].to_numpy())
        sm_r = summarize_returns(df_r["return_"].to_numpy())
        sm_d["stale_forced_exits"] = int(st_d.get("stale_forced_exits", 0))
        sm_r["stale_forced_exits"] = int(st_r.get("stale_forced_exits", 0))
        haircuts["discovery"][f"h_{hc:.1f}"] = sm_d
        haircuts["replication"][f"h_{hc:.1f}"] = sm_r

    disc_hc_impact = round(haircuts["discovery"]["h_1.0"]["log_growth_pct"] - haircuts["discovery"]["h_0.5"]["log_growth_pct"], 3)
    rep_hc_impact = round(haircuts["replication"]["h_1.0"]["log_growth_pct"] - haircuts["replication"]["h_0.5"]["log_growth_pct"], 3)

    return {
        "tushare_total_dp_all_dates": int(dp.height),
        "tushare_a_share_dp_2011_2024": n_tot,
        "present_in_panel": n_present_panel,
        "pct_present_in_panel": pct_in_panel,
        "within_5td_panel": n_within_5td,
        "pct_within_5td_panel": pct_5td,
        "within_20td_panel": n_within_20td,
        "pct_within_20td_panel": pct_20td,
        "within_5td_raw1d": n_within_5td_raw1d,
        "pct_within_5td_raw1d": pct_5td_raw,
        "pass_95pct_within_5td": bool(pct_5td >= 95.0),
        "by_year": dict(sorted(by_year.items())),
        "sample_gaps_gt_5td": miss_examples,
        "haircut_sensitivity": haircuts,
        "haircut_1_0_minus_0_5_disc_pp": disc_hc_impact,
        "haircut_1_0_minus_0_5_rep_pp": rep_hc_impact,
        "pass_haircut_lt_1pp": bool(abs(disc_hc_impact) < 1.0 and abs(rep_hc_impact) < 1.0),
    }


# ---------------------------------------------------------------------------
# Action 5: Noise Floor (5 rebalance phases x L1 baseline & 5 L_V1 seeds + N5 staggered)
# ---------------------------------------------------------------------------

def run_action5_noise_floor(
    span_disc: dict[str, Any],
    span_rep: dict[str, Any],
) -> dict[str, Any]:
    print("[Action 5] Running 5-phase x L_V1-5-seed noise floor + N5 staggered book...", flush=True)

    def _eval_phases(span: dict[str, Any], sigs: dict[pd.Timestamp, list[int]], score_start: dt.date, max_date: dt.date) -> dict[str, Any]:
        phase_rets = []
        phase_loggs = []
        phase_mdds = []
        for off in range(5):
            sh = _shift_signals_phase(sigs, off)
            df, _, _ = _run_m30(span, sh, score_start=score_start, max_date=max_date)
            r = df["return_"].to_numpy(dtype=np.float64)
            sm = summarize_returns(r)
            phase_rets.append(r)
            phase_loggs.append(sm["log_growth_pct"])
            phase_mdds.append(sm["mdd_pct"])
        min_len = min(len(r) for r in phase_rets)
        mat = np.stack([r[-min_len:] for r in phase_rets], axis=0)
        n5_ret = np.mean(mat, axis=0)
        sm_n5 = summarize_returns(n5_ret)
        return {
            "phase_loggs": [round(x, 3) for x in phase_loggs],
            "phase_mdds": [round(x, 3) for x in phase_mdds],
            "mean_logg_pct": round(float(np.mean(phase_loggs)), 3),
            "sd_logg_pct": round(float(np.std(phase_loggs, ddof=1)), 3),
            "range_logg_pp": round(float(max(phase_loggs) - min(phase_loggs)), 3),
            "n5_staggered": sm_n5,
        }

    out: dict[str, Any] = {
        "L1_baseline_5phases_disc": _eval_phases(span_disc, span_disc["signals"], DISC_SCORE_START, DISC_MAX_DATE),
        "L1_baseline_5phases_rep": _eval_phases(span_rep, span_rep["signals"], REP_SCORE_START, REP_MAX_DATE),
        "L_V1_5seeds_x_5phases_disc": {},
        "L_V1_5seeds_x_5phases_rep": {},
    }

    for sp_nm, span, sc_st, mx_d, key_out in (
        ("disc", span_disc, DISC_SCORE_START, DISC_MAX_DATE, "L_V1_5seeds_x_5phases_disc"),
        ("rep", span_rep, REP_SCORE_START, REP_MAX_DATE, "L_V1_5seeds_x_5phases_rep"),
    ):
        grid = np.zeros((len(L_V1_SEEDS), 5), dtype=np.float64)
        n5_list = []
        for si, seed in enumerate(L_V1_SEEDS):
            pq = PREDS_DIR / f"L_V1_s{seed}.parquet"
            if not pq.exists():
                continue
            sigs_s = _signals_from_pred_parquet(pq, span, mx_d)
            res_s = _eval_phases(span, sigs_s, sc_st, mx_d)
            grid[si] = res_s["phase_loggs"]
            n5_list.append(res_s["n5_staggered"]["log_growth_pct"])
            out[key_out][f"s{seed}"] = res_s

        flat = grid.reshape(-1)
        seed_means = np.mean(grid, axis=1)
        phase_means = np.mean(grid, axis=0)
        out[key_out]["summary"] = {
            "n_paths": int(len(flat)),
            "overall_mean_logg_pct": round(float(np.mean(flat)), 3),
            "overall_sd_logg_pct": round(float(np.std(flat, ddof=1)), 3),
            "overall_min_logg_pct": round(float(np.min(flat)), 3),
            "overall_max_logg_pct": round(float(np.max(flat)), 3),
            "overall_range_pp": round(float(np.max(flat) - np.min(flat)), 3),
            "between_seed_sd_pct": round(float(np.std(seed_means, ddof=1)), 3),
            "between_phase_sd_pct": round(float(np.std(phase_means, ddof=1)), 3),
            "n5_staggered_mean_logg_pct": round(float(np.mean(n5_list)), 3) if n5_list else None,
            "n5_staggered_sd_across_seeds_pct": round(float(np.std(n5_list, ddof=1)), 3) if len(n5_list) > 1 else None,
        }

    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hpaths = resolve_histx_paths(quant_root())
    s0b = json.loads(S0B_JSON.read_text(encoding="utf-8"))

    print(f"[Step0Rest] Loading Discovery & Replication spans (<= 2024-12-31)...", flush=True)
    span_disc = load_histx_span("discovery", hpaths, include_secondaries_aux=False)
    span_rep = load_histx_span("replication", hpaths, include_secondaries_aux=False)
    print(f"  Loaded spans (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    a3 = run_action3_neeq_and_bse_auction(hpaths, span_disc, span_rep, s0b)
    a4 = run_action4_s0a_survivorship(hpaths, span_disc, span_rep)
    a5 = run_action5_noise_floor(span_disc, span_rep)

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "max_date_read": "2024-12-31",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "action3_neeq_bse_auction": a3,
        "action4_s0a_survivorship": a4,
        "action5_noise_floor": a5,
    }
    out_p = OUT_DIR / "step0_rest_summary.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Step0Rest] Saved {out_p} in {payload['elapsed_sec']}s (RSS={tree_rss_gib():.2f}G)", flush=True)


if __name__ == "__main__":
    main()
