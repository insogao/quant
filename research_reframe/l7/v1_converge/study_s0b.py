"""V1 Step 0 / S0b Hard Gate: Size- & Liquidity-Matched Random-30 Null + Size-Residualised L1.

Spec:
- `research_reframe/l7_design/L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §1 (S0b)
- `research_reframe/l7_design/reviews/ASSUMPTION_AUDIT_20261210.md` §E Action 1
- Architect hard gate: if L1_expanding_M M=30 ALL-period excess LogG vs matched-random-30 median <= 0
  OR below the 80th percentile of the null (B >= 200 draws), flag `S0B_FAIL`.

Strict rules:
- Data <= 2024-12-31 ONLY (never reads >= 2025-01-01).
- Local CPU only, single process + threads (<= 24 threads, <= 12 GiB RSS).
- Reuses `common/reference.load_share_capital`, `common/fund_data.shares_asof`,
  `common/exec_v2.run_exec_v2_ledger` (EXEC_V2_USER_FEE, M=30, q=30%, H=5, LOT, 300k CNY),
  `common/stats` (ulcer_index, cdar_95, top_decile_ic), `common/report`, and `l7/histx/data_histx`.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("P0_RSS_LIMIT_GIB", "12")

import argparse
import datetime as dt
import gc
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from research_reframe.common import reference as ref
from research_reframe.common.exec_v2 import EXEC_V2_USER_FEE, ExecV2Config, is_bse_sym, run_exec_v2_ledger
from research_reframe.common.fund_data import shares_asof
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.paths import quant_root
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.resources import enforce_tree_limit, tree_rss_gib
from research_reframe.common.stats import cdar_95, top_decile_ic, ulcer_index
from research_reframe.common.walkforward import build_refit_schedule
from research_reframe.l7.concn.study_concn import (
    CAPITAL_CNY,
    CFG_LOT_USER,
    DISC_MAX_DATE,
    DISC_SCORE_START,
    EX_EP_END,
    EX_EP_START,
    REP_MAX_DATE,
    REP_SCORE_START,
    _filter_signals_ex_bse,
)
from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
from research_reframe.l7.noise.study_noise import FC_START, L1_N_EST, L1_PARAMS, REP_CAP
from research_reframe.l7.v1_converge.n_v1 import load_2011_2024_107_matrix

OUT_DIR: Path = quant_root() / "research_reframe" / "l7" / "v1_converge" / "results" / "s0b"
POL_M30: LoserExitPolicy = LoserExitPolicy(
    m=30, h=5, exit_mode="percentile", exit_q=0.30, capital=CAPITAL_CNY, lots=True
)
SEGMENTS_DISC: tuple[tuple[str, dt.date, dt.date], ...] = (
    ("ALL", dt.date(2013, 4, 1), dt.date(2021, 12, 31)),
    ("S1", dt.date(2013, 4, 1), dt.date(2015, 12, 31)),
    ("S2", dt.date(2016, 1, 1), dt.date(2018, 12, 31)),
    ("S3", dt.date(2019, 1, 1), dt.date(2021, 12, 31)),
)
SEED_S0B_NULL: int = 202612101
SEED_S0B_L1: int = 20261128


# ---------------------------------------------------------------------------
# 1. Metrics helpers (reusing common/stats: ulcer_index, cdar_95)
# ---------------------------------------------------------------------------

def summarize_returns(r: np.ndarray, *, turnover_notional: np.ndarray | None = None, nav_series: np.ndarray | None = None) -> dict[str, Any]:
    r = np.asarray(r, dtype=np.float64)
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
    ulc = float(ulcer_index(r))
    cd95 = float(cdar_95(r))
    out: dict[str, Any] = {
        "n_days": int(n),
        "log_growth_pct": round(logg * 100.0, 3),
        "cagr_pct": round(cagr * 100.0, 3),
        "mdd_pct": round(mdd * 100.0, 3),
        "calmar": round(calmar, 3),
        "sharpe": round(sharpe, 3),
        "ulcer_pct": round(ulc * 100.0, 3),
        "cdar95_pct": round(cd95 * 100.0, 3),
    }
    if turnover_notional is not None and nav_series is not None and len(nav_series) == n:
        prev_nav = np.r_[nav_series[0] / max(1.0 + r[0], 1e-9), nav_series[:-1]]
        ann_to = float((0.5 * turnover_notional / np.maximum(prev_nav, 1.0)).mean() * TRADING_DAYS_PER_YEAR_CN)
        out["annual_turnover"] = round(ann_to, 2)
    return out


def compute_logg_pct(r: np.ndarray) -> float:
    if len(r) < 2:
        return float("nan")
    lr = np.log1p(np.clip(np.asarray(r, dtype=np.float64), -0.999999, None))
    return float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN * 100.0)


# ---------------------------------------------------------------------------
# 2-3. Frozen PIT Float-Mcap & Matched-Random-30 Null (F23: single source of truth in common/matched_null.py)
# ---------------------------------------------------------------------------
from research_reframe.common.matched_null import (  # noqa: E402
    build_ew_size_matched_net,
    build_pit_float_mcap_array,
    make_matched_random_signals,
    precompute_strata_plan,
)

# ---------------------------------------------------------------------------
# 4. Size-Residualised L1 (S0b original spec: 89 features, 2013-04..2024-12)
# ---------------------------------------------------------------------------

def run_size_residualised_l1(n_jobs: int = 16) -> Path:
    """Train L1_expanding_M (89 features, monthly refit, seed 20261128) on cross-sectionally
    PIT-float-mcap-residualised `hold_resid5`, strictly <= 2024-12-31.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_out = OUT_DIR / "L1_size_resid_2013_2024.parquet"
    if pred_out.exists():
        print(f"[S0b L1_size_resid] Reusing existing {pred_out}", flush=True)
        return pred_out

    print(f"[S0b L1_size_resid] Loading 2011..2024 89-feature matrix (<=2024-12-31)...", flush=True)
    meta, x107, y_h5, row_dates, label_end_dates, elig = load_2011_2024_107_matrix()
    x89 = np.ascontiguousarray(x107[:, :89])
    del x107
    gc.collect()
    assert str(np.max(row_dates)) <= "2024-12-31"

    # Join PIT float_shares via load_share_capital + shares_asof to get raw_close * float_shares
    # Meta has symbol, date, close (let's verify close is present or load from panel_11_21/panel_20_24)
    hpaths = resolve_histx_paths(quant_root())
    p11 = pl.scan_parquet(hpaths["panel_11_21"]).select(["symbol", pl.col("date").cast(pl.Date), "close"]).filter(pl.col("date") <= dt.date(2021, 12, 31)).collect(engine="streaming")
    p22 = pl.scan_parquet(hpaths["panel_20_24"]).select(["symbol", pl.col("date").cast(pl.Date), "close"]).filter((pl.col("date") > dt.date(2021, 12, 31)) & (pl.col("date") <= dt.date(2024, 12, 31))).collect(engine="streaming")
    closes = pl.concat([p11, p22])
    del p11, p22
    gc.collect()

    m_pd = meta.select(["symbol", pl.col("date").cast(pl.Date)]).join(closes, on=["symbol", "date"], how="left").to_pandas()
    m_pd["date"] = pd.to_datetime(m_pd["date"]).astype("datetime64[ns]")
    del closes
    gc.collect()

    cap_pd = ref.load_share_capital(max_date="2025-01-01").to_pandas()
    cap_pd["available_date"] = pd.to_datetime(cap_pd["available_date"]).astype("datetime64[ns]")
    joined = shares_asof(m_pd, cap_pd, date_col="date", symbol_col="symbol")
    fsh = joined["float_shares"].to_numpy(dtype=np.float64)
    tsh = joined["total_shares"].to_numpy(dtype=np.float64)
    sh = np.where(np.isfinite(fsh) & (fsh > 0.0), fsh, np.where(np.isfinite(tsh) & (tsh > 0.0), tsh, np.nan))
    cl = joined["close"].to_numpy(dtype=np.float64)
    pit_mcap = cl * sh
    log_mcap = np.where(np.isfinite(pit_mcap) & (pit_mcap > 0.0), np.log(pit_mcap), np.nan)
    del m_pd, cap_pd, joined
    gc.collect()

    # Cross-sectionally residualise y_h5 on log_mcap within each trading day (strictly same-day)
    y_resid = np.full_like(y_h5, np.nan, dtype=np.float32)
    uniq_d, inv = np.unique(row_dates, return_inverse=True)
    # Group indices by day cleanly via argsort
    order = np.argsort(inv, kind="mergesort")
    inv_s = inv[order]
    splits = np.flatnonzero(inv_s[1:] != inv_s[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(order)]
    for st, en in zip(starts, ends):
        idx = order[st:en]
        yv = y_h5[idx].astype(np.float64)
        xv = log_mcap[idx]
        ok = elig[idx] & np.isfinite(yv) & np.isfinite(xv)
        if ok.sum() >= 30:
            xm = xv[ok] - np.mean(xv[ok])
            ym = yv[ok] - np.mean(yv[ok])
            denom = float(np.dot(xm, xm))
            beta = float(np.dot(xm, ym) / denom) if denom > 1e-12 else 0.0
            alpha = float(np.mean(yv[ok]) - beta * np.mean(xv[ok]))
            y_resid[idx[ok]] = (yv[ok] - (alpha + beta * xv[ok])).astype(np.float32)
        else:
            ok2 = elig[idx] & np.isfinite(yv)
            if ok2.sum() >= 10:
                y_resid[idx[ok2]] = (yv[ok2] - np.mean(yv[ok2])).astype(np.float32)

    cal = [dt.date.fromisoformat(str(d)) for d in uniq_d]
    folds = build_refit_schedule(cal, start_date=dt.date(2013, 4, 1), end_date=REP_CAP, step="monthly")
    print(f"[S0b L1_size_resid] Training {len(folds)} monthly folds (89 feats, n_jobs={n_jobs}, RSS={tree_rss_gib():.2f}G)...", flush=True)

    fc_np = np.datetime64(FC_START)
    params = dict(L1_PARAMS)
    params["n_estimators"] = L1_N_EST
    params["random_state"] = SEED_S0B_L1
    params["n_jobs"] = n_jobs

    pred_chunks = []
    t0 = time.perf_counter()
    for fi, fold in enumerate(folds):
        tk_np = np.datetime64(fold.t_k)
        tn_np = np.datetime64(fold.t_next)
        # Strict purge: label_end_dates < tk_np
        tr_m = elig & (row_dates >= fc_np) & (label_end_dates < tk_np) & np.isfinite(y_resid)
        pr_m = elig & (row_dates >= tk_np) & (row_dates < tn_np)
        if tr_m.sum() < 1000 or pr_m.sum() == 0:
            continue
        model = lgb.LGBMRegressor(**params)
        model.fit(x89[tr_m], y_resid[tr_m])
        p_val = model.predict(x89[pr_m]).astype(np.float32)
        pr_idx = np.flatnonzero(pr_m)
        pred_chunks.append(
            pl.DataFrame(
                {
                    "symbol": meta["symbol"].gather(pr_idx.tolist()),
                    "date": meta["date"].gather(pr_idx.tolist()),
                    "prediction": p_val,
                    "y_h5": y_h5[pr_idx],
                    "pit_mcap": pit_mcap[pr_idx].astype(np.float64),
                }
            )
        )
        if (fi + 1) % 20 == 0 or (fi + 1) == len(folds):
            enforce_tree_limit()
            print(f"  [L1_size_resid] fold {fi+1}/{len(folds)} ({fold.t_k}) t={time.perf_counter()-t0:.1f}s rss={tree_rss_gib():.2f}G", flush=True)

    df_out = pl.concat(pred_chunks).with_columns(pl.col("date").cast(pl.Date))
    assert df_out["date"].max() <= dt.date(2024, 12, 31)
    df_out.write_parquet(pred_out)
    print(f"[S0b L1_size_resid] Saved {pred_out} ({len(df_out)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
    return pred_out


# ---------------------------------------------------------------------------
# 5. IC diagnostics (overall, top_decile_ic, within-PIT-mcap-quintile Q1..Q5)
# ---------------------------------------------------------------------------

def compute_ic_diagnostics(
    pred_df: pl.DataFrame,
    start_d: dt.date,
    end_d: dt.date,
) -> dict[str, Any]:
    sub = pred_df.filter((pl.col("date") >= start_d) & (pl.col("date") <= end_d))
    ics_all = []
    q_ics: dict[int, list[float]] = {q: [] for q in range(1, 6)}

    td_res = top_decile_ic(
        sub["prediction"].to_numpy(),
        sub["y_h5"].to_numpy(),
        dates=sub["date"].to_numpy(),
    )

    for _d_dt, g in sub.group_by("date", maintain_order=False):
        p = g["prediction"].to_numpy()
        y = g["y_h5"].to_numpy()
        mc = g["pit_mcap"].to_numpy()
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() < 50:
            continue
        r, _ = spearmanr(p[ok], y[ok])
        if np.isfinite(r):
            ics_all.append(float(r))
        ok_m = ok & np.isfinite(mc) & (mc > 0.0)
        if ok_m.sum() >= 100:
            pm, ym, mm = p[ok_m], y[ok_m], mc[ok_m]
            qs = np.minimum((np.argsort(np.argsort(mm)) * 5) // len(mm), 4) + 1
            for q in range(1, 6):
                mq = qs == q
                if mq.sum() >= 20:
                    rq, _ = spearmanr(pm[mq], ym[mq])
                    if np.isfinite(rq):
                        q_ics[q].append(float(rq))

    return {
        "n_days": len(ics_all),
        "rank_ic_mean": round(float(np.mean(ics_all)), 5) if ics_all else float("nan"),
        "within_top_decile_ic_mean": round(float(td_res["within_top_ic_mean"]), 5),
        "top_decile_minus_univ_bps": round(float(td_res["top_minus_univ_mean"]) * 10000.0, 2),
        "within_mcap_q_ic": {f"Q{q}": round(float(np.mean(v)), 5) if v else float("nan") for q, v in q_ics.items()},
    }


# ---------------------------------------------------------------------------
# 6. Main S0b evaluation runner
# ---------------------------------------------------------------------------

def _eval_span_s0b(
    span_name: str,
    span: dict[str, Any],
    hpaths: dict[str, Path],
    score_start: dt.date,
    max_date: dt.date,
    *,
    n_null_draws: int,
    seed_base: int,
    ar1_rho: float = 0.90,
    size_resid_signals: dict[pd.Timestamp, list[int]] | None = None,
    ex_bse: bool = False,
) -> dict[str, Any]:
    dates, sid, _ = span["prepared"]
    sigs_l1 = _filter_signals_ex_bse(span["signals"], sid) if ex_bse else span["signals"]
    sigs_sr = (_filter_signals_ex_bse(size_resid_signals, sid) if (ex_bse and size_resid_signals is not None) else size_resid_signals)

    # 1. Run real L1_expanding_M M=30 q=30% LOT book (recording exact held symbols per day!)
    held_l1: dict[int, list[int]] = {}
    def _rec_l1(ti: int, pos: dict[int, dict[str, Any]], _a: Any, _aux: Any) -> list[tuple[int, str]]:
        held_l1[ti] = list(pos.keys())
        return []

    df_l1, st_l1 = run_exec_v2_ledger(
        span["prepared"], sigs_l1, span["sg_map"], POL_M30, cfg=CFG_LOT_USER, aux=span["aux"],
        max_allowed_date=max_date, overlay_day_end_fn=_rec_l1,
    )
    assert st_l1["max_identity"] < 1e-5
    df_l1["d"] = pd.to_datetime(df_l1["date"]).dt.date
    assert df_l1["d"].max() <= max_date
    df_l1 = df_l1[df_l1["d"] >= score_start].reset_index(drop=True)
    dts = df_l1["d"].tolist()
    r_l1 = df_l1["return_"].to_numpy(dtype=np.float64)
    to_l1 = df_l1["turnover_notional"].to_numpy(dtype=np.float64)
    nav_l1 = df_l1["nav"].to_numpy(dtype=np.float64)

    # 2. Optional L1_size_resid M=30 book
    r_sr = None
    df_sr = None
    if sigs_sr is not None:
        df_sr, st_sr = run_exec_v2_ledger(
            span["prepared"], sigs_sr, span["sg_map"], POL_M30, cfg=CFG_LOT_USER, aux=span["aux"], max_allowed_date=max_date
        )
        assert st_sr["max_identity"] < 1e-5
        df_sr["d"] = pd.to_datetime(df_sr["date"]).dt.date
        df_sr = df_sr[df_sr["d"] >= score_start].reset_index(drop=True)
        r_sr = df_sr["return_"].to_numpy(dtype=np.float64)

    # 3. PIT float-mcap array & exact held-book KNN matching plan
    pit_mcap, mcap_cov = build_pit_float_mcap_array(span["prepared"], span["elig_by_date"], max_date)
    plan = precompute_strata_plan(dates, sigs_l1, pit_mcap, span["aux"]["amt20_causal"], held_l1, k_nn=50, top_m=30)

    # Record ACTUAL HELD median mcap & amt20 of L1 M=30
    amt20_arr = span["aux"]["amt20_causal"]
    l1_m_meds, l1_a_meds = [], []
    for ti, h_syms in held_l1.items():
        if dates[ti].date() >= score_start and h_syms:
            hm = pit_mcap[ti, h_syms]
            ha = amt20_arr[ti, h_syms]
            if np.any(np.isfinite(hm)):
                l1_m_meds.append(float(np.nanmedian(hm)))
            if np.any(np.isfinite(ha)):
                l1_a_meds.append(float(np.nanmedian(ha)))

    # 4. Benchmarks: EW_MicroCap_Q1_Net + EW_SizeMatched_Net
    bm_df = build_span_benchmarks(span["prepared"], span["aux"], span["elig_by_date"], hpaths, dts, max_date=max_date)
    r_q1 = bm_df["EW_MicroCap_Q1_Net"].reindex(dts).fillna(0.0).to_numpy(dtype=np.float64)
    r_sm = build_ew_size_matched_net(span["prepared"], sigs_l1, held_l1, pit_mcap, dts, top_m=30)

    # 5. Matched-random-30 null (B = n_null_draws)
    print(f"[S0b {span_name}{'_exBSE' if ex_bse else ''}] Running B={n_null_draws} matched-random-30 draws (rho={ar1_rho})...", flush=True)
    t_null = time.perf_counter()
    ss = np.random.SeedSequence(seed_base)
    c_seeds = ss.spawn(n_null_draws + 30)
    null_rets = np.empty((n_null_draws, len(dts)), dtype=np.float64)
    null_tos = np.empty(n_null_draws, dtype=np.float64)
    null_m_meds, null_a_meds = [], []
    n_skipped_id = 0
    seed_cursor = 0

    b = 0
    while b < n_null_draws:
        sb = int(c_seeds[seed_cursor].generate_state(1)[0])
        seed_cursor += 1
        sigs_b = make_matched_random_signals(plan, len(sid), sb, ar1_rho=ar1_rho, n_layers=3)
        held_b: dict[int, list[int]] = {}
        def _rec_b(ti: int, pos: dict[int, dict[str, Any]], _a: Any, _aux: Any) -> list[tuple[int, str]]:
            if b < 10:
                held_b[ti] = list(pos.keys())
            return []
        try:
            df_b, _ = run_exec_v2_ledger(
                span["prepared"], sigs_b, span["sg_map"], POL_M30, cfg=CFG_LOT_USER, aux=span["aux"],
                max_allowed_date=max_date, overlay_day_end_fn=_rec_b if b < 10 else None,
            )
        except AssertionError as exc:
            n_skipped_id += 1
            print(f"  [warn] draw seed={sb} skipped due to exec_v2 identity assertion: {exc}", flush=True)
            continue
        df_b["d"] = pd.to_datetime(df_b["date"]).dt.date
        df_b = df_b[df_b["d"] >= score_start].reset_index(drop=True)
        rb = df_b["return_"].to_numpy(dtype=np.float64)
        null_rets[b] = rb
        sm_b = summarize_returns(rb, turnover_notional=df_b["turnover_notional"].to_numpy(dtype=np.float64), nav_series=df_b["nav"].to_numpy(dtype=np.float64))
        null_tos[b] = sm_b["annual_turnover"]
        if b < 10:
            bm_list = [float(np.nanmedian(pit_mcap[ti, hs])) for ti, hs in held_b.items() if dates[ti].date() >= score_start and hs and np.any(np.isfinite(pit_mcap[ti, hs]))]
            ba_list = [float(np.nanmedian(amt20_arr[ti, hs])) for ti, hs in held_b.items() if dates[ti].date() >= score_start and hs and np.any(np.isfinite(amt20_arr[ti, hs]))]
            if bm_list:
                null_m_meds.append(float(np.median(bm_list)) / 1e9)
            if ba_list:
                null_a_meds.append(float(np.median(ba_list)) / 1e6)
        b += 1
        if b % 50 == 0 or b == n_null_draws:
            enforce_tree_limit()
            print(f"  draw {b}/{n_null_draws} elapsed={time.perf_counter()-t_null:.1f}s rss={tree_rss_gib():.2f}G (skipped_id={n_skipped_id})", flush=True)

    # 6. Slice summaries: ALL, S1/S2/S3 (discovery), ex-2017, ex-2024-09..11 (rep), per-year
    def _slice_block(mask: np.ndarray) -> dict[str, Any]:
        sm_l1 = summarize_returns(r_l1[mask], turnover_notional=to_l1[mask], nav_series=nav_l1[mask])
        sm_q1 = summarize_returns(r_q1[mask])
        sm_sm = summarize_returns(r_sm[mask])
        null_loggs = np.array([compute_logg_pct(null_rets[b, mask]) for b in range(n_null_draws)], dtype=np.float64)
        null_mdds = np.array([summarize_returns(null_rets[b, mask])["mdd_pct"] for b in range(n_null_draws)], dtype=np.float64)
        null_ulcs = np.array([summarize_returns(null_rets[b, mask])["ulcer_pct"] for b in range(n_null_draws)], dtype=np.float64)
        null_cd95 = np.array([summarize_returns(null_rets[b, mask])["cdar95_pct"] for b in range(n_null_draws)], dtype=np.float64)
        med_n = float(np.median(null_loggs))
        p80_n = float(np.percentile(null_loggs, 80))
        p95_n = float(np.percentile(null_loggs, 95))
        pct_l1 = float(np.mean(null_loggs <= sm_l1["log_growth_pct"]) * 100.0)
        blk: dict[str, Any] = {
            "L1_M30": sm_l1,
            "EW_MicroCap_Q1_Net": sm_q1,
            "EW_SizeMatched_Net": sm_sm,
            "MatchedRandom30_Null": {
                "n_draws": n_null_draws,
                "logg_median_pct": round(med_n, 3),
                "logg_mean_pct": round(float(np.mean(null_loggs)), 3),
                "logg_sd_pct": round(float(np.std(null_loggs, ddof=1)), 3),
                "logg_p80_pct": round(p80_n, 3),
                "logg_p95_pct": round(p95_n, 3),
                "mdd_median_pct": round(float(np.median(null_mdds)), 3),
                "ulcer_median_pct": round(float(np.median(null_ulcs)), 3),
                "cdar95_median_pct": round(float(np.median(null_cd95)), 3),
            },
            "L1_excess_vs_null_median_pp": round(sm_l1["log_growth_pct"] - med_n, 3),
            "L1_null_percentile": round(pct_l1, 2),
            "L1_excess_vs_Q1_pp": round(sm_l1["log_growth_pct"] - sm_q1["log_growth_pct"], 3),
            "L1_excess_vs_SM_pp": round(sm_l1["log_growth_pct"] - sm_sm["log_growth_pct"], 3),
        }
        if r_sr is not None and df_sr is not None:
            sm_sr = summarize_returns(
                r_sr[mask],
                turnover_notional=df_sr["turnover_notional"].to_numpy(dtype=np.float64)[mask],
                nav_series=df_sr["nav"].to_numpy(dtype=np.float64)[mask],
            )
            blk["L1_size_resid_M30"] = sm_sr
            blk["L1_sr_excess_vs_null_median_pp"] = round(sm_sr["log_growth_pct"] - med_n, 3)
            blk["L1_sr_null_percentile"] = round(float(np.mean(null_loggs <= sm_sr["log_growth_pct"]) * 100.0), 2)
        return blk

    slices: dict[str, Any] = {}
    all_m = np.ones(len(dts), dtype=bool)
    slices["ALL"] = _slice_block(all_m)

    if span_name == "discovery":
        for seg_nm, s_st, s_en in SEGMENTS_DISC[1:]:
            ms = np.array([s_st <= d <= s_en for d in dts], dtype=bool)
            slices[seg_nm] = _slice_block(ms)
        m_ex17 = np.array([d.year != 2017 for d in dts], dtype=bool)
        slices["ex_2017"] = _slice_block(m_ex17)
    else:
        m_exep = np.array([not (EX_EP_START <= d <= EX_EP_END) for d in dts], dtype=bool)
        slices["ex_2024_09_11"] = _slice_block(m_exep)

    per_year: dict[str, Any] = {}
    for yr in sorted(set(d.year for d in dts)):
        my = np.array([d.year == yr for d in dts], dtype=bool)
        per_year[str(yr)] = _slice_block(my)

    return {
        "span": span_name,
        "ex_bse": ex_bse,
        "mcap_coverage": mcap_cov,
        "matching_diag": {
            "L1_median_pit_mcap_bn": round(float(np.median(l1_m_meds)) / 1e9, 3),
            "Null_median_pit_mcap_bn": round(float(np.median(null_m_meds)), 3),
            "L1_median_amt20_mn": round(float(np.median(l1_a_meds)) / 1e6, 3),
            "Null_median_amt20_mn": round(float(np.median(null_a_meds)), 3),
            "L1_annual_turnover": slices["ALL"]["L1_M30"]["annual_turnover"],
            "Null_median_annual_turnover": round(float(np.median(null_tos)), 2),
            "ar1_rho": ar1_rho,
        },
        "slices": slices,
        "per_year": per_year,
    }


def _signals_from_pred_parquet(pred_pq: Path, span: dict[str, Any], max_date: dt.date) -> dict[pd.Timestamp, list[int]]:
    dates, sid, _ = span["prepared"]
    elig_by_date = span["elig_by_date"]
    df = (
        pl.scan_parquet(pred_pq)
        .select([pl.col("symbol").cast(pl.Utf8), pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64)])
        .filter(pl.col("date") <= pl.lit(max_date))
        .collect(engine="streaming")
    )
    out: dict[pd.Timestamp, list[int]] = {}
    date_ts_map = {ts.date(): ts for ts in dates}
    for (d_dt,), g in df.group_by(["date"], maintain_order=False):
        ts = date_ts_map.get(d_dt)
        es = elig_by_date.get(d_dt)
        if ts is None or not es:
            continue
        syms = g["symbol"].to_list()
        preds = g["prediction"].to_numpy()
        pairs = []
        for s, p in zip(syms, preds):
            idx = sid.get(s)
            if idx is not None and idx in es and np.isfinite(p):
                pairs.append((p, idx))
        if pairs:
            pairs.sort(key=lambda x: -x[0])
            out[ts] = [idx for _, idx in pairs]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="L7 V1-CONVERGE Step 0 / S0b Hard Gate runner.")
    ap.add_argument("--n-null", type=int, default=250)
    ap.add_argument("--ar1-rho", type=float, default=0.90)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--skip-size-resid", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hpaths = resolve_histx_paths(quant_root())

    # 1. Size-residualised L1 training (if not skipped)
    sr_pq: Path | None = None
    if not args.skip_size_resid:
        sr_pq = run_size_residualised_l1(n_jobs=args.n_jobs)
    elif (OUT_DIR / "L1_size_resid_2013_2024.parquet").exists():
        sr_pq = OUT_DIR / "L1_size_resid_2013_2024.parquet"

    # 2. Discovery span (2013-04..2021-12)
    print(f"[S0b] Loading Discovery span (<= {DISC_MAX_DATE})...", flush=True)
    span_disc = load_histx_span("discovery", hpaths, include_secondaries_aux=False)
    sr_sigs_disc = _signals_from_pred_parquet(sr_pq, span_disc, DISC_MAX_DATE) if sr_pq is not None else None
    res_disc = _eval_span_s0b(
        "discovery",
        span_disc,
        hpaths,
        DISC_SCORE_START,
        DISC_MAX_DATE,
        n_null_draws=args.n_null,
        seed_base=SEED_S0B_NULL,
        ar1_rho=args.ar1_rho,
        size_resid_signals=sr_sigs_disc,
        ex_bse=False,
    )
    del span_disc, sr_sigs_disc
    gc.collect()

    # 3. Replication span (2022..2024): Full + ex-BSE
    print(f"[S0b] Loading Replication span (<= {REP_MAX_DATE})...", flush=True)
    span_rep = load_histx_span("replication", hpaths, include_secondaries_aux=False)
    sr_sigs_rep = _signals_from_pred_parquet(sr_pq, span_rep, REP_MAX_DATE) if sr_pq is not None else None
    res_rep_full = _eval_span_s0b(
        "replication",
        span_rep,
        hpaths,
        REP_SCORE_START,
        REP_MAX_DATE,
        n_null_draws=args.n_null,
        seed_base=SEED_S0B_NULL + 1000,
        ar1_rho=args.ar1_rho,
        size_resid_signals=sr_sigs_rep,
        ex_bse=False,
    )
    res_rep_exbse = _eval_span_s0b(
        "replication",
        span_rep,
        hpaths,
        REP_SCORE_START,
        REP_MAX_DATE,
        n_null_draws=args.n_null,
        seed_base=SEED_S0B_NULL + 2000,
        ar1_rho=args.ar1_rho,
        size_resid_signals=sr_sigs_rep,
        ex_bse=True,
    )
    del span_rep, sr_sigs_rep
    gc.collect()

    # 4. IC diagnostics for L1_orig vs L1_size_resid (if sr_pq exists)
    ic_diag: dict[str, Any] = {}
    if sr_pq is not None:
        sr_df = pl.read_parquet(sr_pq)
        ic_diag["L1_size_resid_disc"] = compute_ic_diagnostics(sr_df, DISC_SCORE_START, DISC_MAX_DATE)
        ic_diag["L1_size_resid_rep"] = compute_ic_diagnostics(sr_df, REP_SCORE_START, REP_MAX_DATE)
        # Also compute L1_orig IC on the exact same (symbol, date) rows
        p_d = pl.read_parquet(hpaths["preds_13_21"]).select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64)]).filter(pl.col("date") <= DISC_MAX_DATE)
        p_r = pl.read_parquet(hpaths["preds_22_24"]).select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64)]).filter((pl.col("date") >= REP_SCORE_START) & (pl.col("date") <= REP_MAX_DATE))
        p_orig = pl.concat([p_d, p_r]).rename({"prediction": "pred_orig"})
        j_orig = sr_df.select(["symbol", "date", "y_h5", "pit_mcap"]).join(p_orig, on=["symbol", "date"], how="inner").rename({"pred_orig": "prediction"})
        ic_diag["L1_orig_disc"] = compute_ic_diagnostics(j_orig, DISC_SCORE_START, DISC_MAX_DATE)
        ic_diag["L1_orig_rep"] = compute_ic_diagnostics(j_orig, REP_SCORE_START, REP_MAX_DATE)

    # 5. Pre-declared Hard Gate verdict
    disc_all = res_disc["slices"]["ALL"]
    disc_exc = float(disc_all["L1_excess_vs_null_median_pp"])
    disc_pct = float(disc_all["L1_null_percentile"])
    gate_fail = bool(disc_exc <= 0.0 or disc_pct < 80.0)
    verdict = "S0B_FAIL" if gate_fail else "S0B_PASS"

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "max_date_read": "2024-12-31",
        "n_null_draws": args.n_null,
        "ar1_rho": args.ar1_rho,
        "gate_rule": "S0B_FAIL if Discovery ALL excess LogG vs matched-random-30 median <= 0 OR null_percentile < 80.0%",
        "verdict": verdict,
        "discovery_ALL_excess_pp": disc_exc,
        "discovery_ALL_null_percentile": disc_pct,
        "discovery": res_disc,
        "replication_full": res_rep_full,
        "replication_ex_bse": res_rep_exbse,
        "ic_diagnostics": ic_diag,
    }
    out_js = OUT_DIR / "s0b_summary.json"
    out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== S0B VERDICT: {verdict} (Disc ALL excess={disc_exc:+.3f}pp/yr, null_pctile={disc_pct:.2f}%) ===", flush=True)
    print(f"Saved {out_js}", flush=True)


if __name__ == "__main__":
    main()
