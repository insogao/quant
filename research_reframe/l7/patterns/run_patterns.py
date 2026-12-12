"""E070 PATTERN-EVENTS Runner: Study A (VWAP Support) & Study B (First Red Brick).

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md`.
- Strictly <= 2024-12-31 (`RESEARCH_POLICY`); 2013-04..2021-12 Discovery + 2022..2024 sign check.
- Local CPU, <= 12 threads, single process, monthly 1m streaming via `common/load_1m.py` (v2_monthly).
- B2 uses FROZEN `L1_orig` predictions ONLY (NEVER `L_V1`).
- Holm correction (m=3) across A, B1, B2 with three-state verdicts (PASS / EQUIVALENCE_NEGATION / INCONCLUSIVE).
- Logs 2 looks (A once, B once) to `research_reframe/research_log/attempts.jsonl`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY
from research_reframe.common.exec_v2 import build_pit_st_array, statutory_limit_price
from research_reframe.common.load_1m import iter_1m_months, load_1m
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_securities_master, load_share_capital
from research_reframe.l7.histx.data_histx import resolve_histx_paths
from research_reframe.l7.patterns.first_red import (
    classify_three_state,
    compute_purged_follow_through_rate,
    compute_tdx_brick_simplified_2d,
    detect_brick_states_2d,
    holm_adjust,
    summarize_daily_series,
)
from research_reframe.l7.patterns.vwap_support import (
    DIST_GRID,
    IDX_D0,
    IDX_DM25,
    IDX_DP25,
    min_dist_to_round_level,
)

ROOT = quant_root()
OUT_DIR = ROOT / "research_reframe" / "l7" / "patterns" / "results"
ATTEMPTS_PATH = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"

DISC_START = dt.date(2013, 4, 1)
DISC_END = dt.date(2021, 12, 31)
REP_START = dt.date(2022, 1, 4)
REP_END = MAX_ALLOWED_DATE  # 2024-12-31

SESOI_A_BP: float = 10.0   # 10 bp touch -> t+1 open
SESOI_B_BP: float = 20.0   # 20 bp 5-day excess


# ---------------------------------------------------------------------------
# 1. Load Daily 1d + PIT Reference Matrices (2012-06..2024-12-31)
# ---------------------------------------------------------------------------

def _load_daily_matrices() -> dict[str, Any]:
    print("[E070] Loading 1d bars (2012..2024) + adj_factor + PIT ST + share_capital...", flush=True)
    d1_dir = ROOT / "datahub" / "stock" / "1d"
    adj_p = ROOT / "datahub" / "stock" / "adj_factor" / "history" / "all.parquet"
    adj_df = (
        pl.read_parquet(adj_p, columns=["symbol", "d", "hfq_factor"])
        .filter((pl.col("d") >= dt.date(2012, 1, 1)) & (pl.col("d") <= REP_END))
        .rename({"d": "date", "hfq_factor": "factor"})
        .sort(["symbol", "date"])
    )

    chunks = []
    for yr in range(2012, 2025):
        p = d1_dir / f"{yr}.parquet"
        if not p.exists():
            continue
        df_y = (
            pl.scan_parquet(p)
            .select(["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])
            .with_columns(pl.from_epoch(pl.col("ts"), time_unit="ms").dt.date().alias("date"))
            .drop("ts")
            .filter(pl.col("date") <= pl.lit(REP_END))
            .collect(engine="streaming")
        )
        chunks.append(df_y)

    df = (
        pl.concat(chunks, how="vertical")
        .filter(~pl.col("symbol").str.starts_with("200") & ~pl.col("symbol").str.starts_with("900"))
        .sort(["symbol", "date"])
        .join_asof(adj_df, on="date", by="symbol", strategy="backward")
        .with_columns(pl.col("factor").fill_null(1.0))
    )
    del chunks, adj_df
    gc.collect()

    # Attach PIT float shares for float mcap
    cap = (
        load_share_capital(max_date=dt.date(2025, 1, 1))
        .select(["symbol", pl.col("available_date").cast(pl.Date).alias("date"), pl.col("float_shares").cast(pl.Float64)])
        .filter(pl.col("float_shares").is_not_null() & (pl.col("float_shares") > 0.0))
        .sort(["symbol", "date"])
    )
    df = df.join_asof(cap, on="date", by="symbol", strategy="backward")
    del cap
    gc.collect()

    dates = sorted(df["date"].unique().to_list())
    symbols = sorted(df["symbol"].unique().to_list())
    d2i = {d: i for i, d in enumerate(dates)}
    s2i = {s: i for i, s in enumerate(symbols)}
    T, S = len(dates), len(symbols)
    print(f"[E070] Daily grid: T={T} days ({dates[0]}..{dates[-1]}), S={S} symbols", flush=True)

    di = df["date"].replace_strict(d2i).to_numpy().astype(np.int32)
    si = df["symbol"].replace_strict(s2i).to_numpy().astype(np.int32)

    def _fill(col: str, dtype=np.float32) -> np.ndarray:
        arr = np.full((T, S), np.nan, dtype=dtype)
        arr[di, si] = df[col].to_numpy().astype(dtype, copy=False)
        return arr

    op = _fill("open", np.float64)
    hi = _fill("high", np.float64)
    lo = _fill("low", np.float64)
    cl = _fill("close", np.float64)
    am = _fill("amount", np.float64)
    fac = _fill("factor", np.float64)
    fsh = _fill("float_shares", np.float64)
    del df, di, si
    gc.collect()

    pit_mcap = cl * fsh
    del fsh

    # Official PIT ST mask (F05)
    pd_dates = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    is_st = build_pit_st_array(pd_dates, s2i, max_date=REP_END).astype(bool)

    # IPO age >= 60 trading days (strictly causal count of tradable days seen so far)
    tradable = np.isfinite(cl) & np.isfinite(am) & (am > 0.0)
    age_td = np.cumsum(tradable.astype(np.int16), axis=0)
    ipo_ge60 = age_td >= 60

    # Adjusted OHLC
    op_adj = op * fac
    hi_adj = hi * fac
    lo_adj = lo * fac
    cl_adj = cl * fac

    # Daily return & vol20 & ATR20 (in raw basis at t-1, computed on adj then divided by factor_{t-1})
    ret1 = np.full((T, S), np.nan, dtype=np.float64)
    ok_r = np.isfinite(cl_adj[:-1]) & np.isfinite(cl_adj[1:]) & (cl_adj[:-1] > 0.0)
    ret1[1:][ok_r] = cl_adj[1:][ok_r] / cl_adj[:-1][ok_r] - 1.0

    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std(ddof=1).to_numpy(dtype=np.float64)

    # True Range on adjusted prices -> rolling 20d ATR_adj
    prev_cl_adj = np.vstack([np.full((1, S), np.nan), cl_adj[:-1]])
    tr_adj = np.fmax(hi_adj - lo_adj, np.fmax(np.abs(hi_adj - prev_cl_adj), np.abs(lo_adj - prev_cl_adj)))
    atr20_adj = pd.DataFrame(tr_adj).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    # Convert ATR20_adj at t-1 into day t's raw price basis: atr20_adj[t-1] / fac[t]
    atr20_prev_on_t = np.full((T, S), np.nan, dtype=np.float64)
    ok_a = np.isfinite(atr20_adj[:-1]) & np.isfinite(fac[1:]) & (fac[1:] > 0.0)
    atr20_prev_on_t[1:][ok_a] = atr20_adj[:-1][ok_a] / fac[1:][ok_a]

    # Reference prev close (adjusted to day t's raw basis)
    prev_close_on_t = np.full((T, S), np.nan, dtype=np.float64)
    ok_pc = np.isfinite(cl_adj[:-1]) & np.isfinite(fac[1:]) & (fac[1:] > 0.0)
    prev_close_on_t[1:][ok_pc] = cl_adj[:-1][ok_pc] / fac[1:][ok_pc]

    # Causal opening limit-up / limit-down check using statutory_limit_price (board-aware + PIT ST!)
    open_at_lim_up = np.zeros((T, S), dtype=bool)
    open_at_lim_dn = np.zeros((T, S), dtype=bool)
    for t in range(1, T):
        d = dates[t]
        ref_t = prev_close_on_t[t]
        op_t = op[t]
        # Quick prefilter: only check statutory limit when |open/ref - 1| >= 0.045
        ratio = np.where(np.isfinite(ref_t) & (ref_t > 0.0) & np.isfinite(op_t), op_t / ref_t - 1.0, 0.0)
        cand_up = np.flatnonzero(ratio >= 0.045)
        for s in cand_up:
            lim = statutory_limit_price(symbols[s], d, float(ref_t[s]), up=True, is_st=bool(is_st[t, s]))
            if lim is not None and abs(float(op_t[s]) - lim) < 0.0051:
                open_at_lim_up[t, s] = True
        cand_dn = np.flatnonzero(ratio <= -0.045)
        for s in cand_dn:
            lim = statutory_limit_price(symbols[s], d, float(ref_t[s]), up=False, is_st=bool(is_st[t, s]))
            if lim is not None and abs(float(op_t[s]) - lim) < 0.0051:
                open_at_lim_dn[t, s] = True

    # Forward 5-day open-to-open return: t+1 open -> t+6 open (adjusted)
    fwd5_o2o = np.full((T, S), np.nan, dtype=np.float64)
    if T > 6:
        o1 = op_adj[1:-5]
        o6 = op_adj[6:]
        ok5 = np.isfinite(o1) & np.isfinite(o6) & (o1 > 0.0) & tradable[1:-5] & tradable[6:]
        fwd5_o2o[:-6][ok5] = o6[ok5] / o1[ok5] - 1.0
    # Cross-sectional excess over daily eligible universe mean
    elig_base = tradable & (~is_st) & ipo_ge60
    fwd5_o2o_exc = np.full((T, S), np.nan, dtype=np.float64)
    for t in range(T - 6):
        m_u = elig_base[t] & np.isfinite(fwd5_o2o[t])
        if int(m_u.sum()) >= 50:
            mu = float(np.mean(fwd5_o2o[t, m_u]))
            fwd5_o2o_exc[t] = fwd5_o2o[t] - mu

    # Next-day open adjusted to day t's raw basis: op_adj[t+1] / fac[t]
    next_open_on_t = np.full((T, S), np.nan, dtype=np.float64)
    ok_no = np.isfinite(op_adj[1:]) & np.isfinite(fac[:-1]) & (fac[:-1] > 0.0) & tradable[1:]
    next_open_on_t[:-1][ok_no] = op_adj[1:][ok_no] / fac[:-1][ok_no]

    next_open_lim_up = np.zeros((T, S), dtype=bool)
    next_open_lim_up[:-1] = open_at_lim_up[1:]

    return {
        "dates": dates,
        "symbols": symbols,
        "d2i": d2i,
        "s2i": s2i,
        "open": op,
        "high": hi,
        "low": lo,
        "close": cl,
        "amount": am,
        "factor": fac,
        "op_adj": op_adj,
        "hi_adj": hi_adj,
        "lo_adj": lo_adj,
        "cl_adj": cl_adj,
        "pit_mcap": pit_mcap,
        "is_st": is_st,
        "ipo_ge60": ipo_ge60,
        "tradable": tradable,
        "elig_base": elig_base,
        "ret1": ret1,
        "vol20": vol20,
        "atr20_prev_on_t": atr20_prev_on_t,
        "prev_close_on_t": prev_close_on_t,
        "open_at_lim_up": open_at_lim_up,
        "open_at_lim_dn": open_at_lim_dn,
        "next_open_on_t": next_open_on_t,
        "next_open_lim_up": next_open_lim_up,
        "fwd5_o2o": fwd5_o2o,
        "fwd5_o2o_exc": fwd5_o2o_exc,
    }


# ---------------------------------------------------------------------------
# 2. Study B (First Red Brick) Full Analysis (Discovery + 2022-24 sign check)
# ---------------------------------------------------------------------------

def _run_study_b(D: dict[str, Any]) -> dict[str, Any]:
    print("[E070][Study B] Computing TDX recursive brick & states...", flush=True)
    dates: list[dt.date] = D["dates"]
    s2i: dict[str, int] = D["s2i"]
    T, S = D["cl_adj"].shape

    brick = compute_tdx_brick_simplified_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"])
    bst = detect_brick_states_2d(brick)
    fr_raw = bst["first_red_event"]
    bg_2b = bst["bg_ge2_green_stay"]
    is_grn = bst["is_green"]

    # Base eligibility on day t + t+1 open not limit-up (unfilled tracking)
    elig_t = D["elig_base"]
    ev_elig = fr_raw & elig_t
    ev_unfilled_lim_up = ev_elig & D["next_open_lim_up"]
    ev_filled = ev_elig & (~D["next_open_lim_up"])
    ctrl_2b_filled = bg_2b & elig_t & (~D["next_open_lim_up"])
    ctrl_2a_filled = is_grn & elig_t & (~D["next_open_lim_up"])

    y5 = D["fwd5_o2o_exc"]
    y5_raw = D["fwd5_o2o"]

    # Hold-until-brick-turns-green return (t+1 open -> s+1 open, T+1 compliant: earliest exit s >= t+1 -> s+1 >= t+2)
    op_adj = D["op_adj"]
    trad = D["tradable"]
    hold_green_ret = np.full((T, S), np.nan, dtype=np.float64)
    hold_green_days = np.full((T, S), np.nan, dtype=np.float64)
    ts_ev, ss_ev = np.nonzero(ev_filled)
    for t, s in zip(ts_ev, ss_ev):
        if t + 2 >= T or not (np.isfinite(op_adj[t + 1, s]) and op_adj[t + 1, s] > 0.0):
            continue
        # Find first s_day >= t+1 where is_green[s_day, s] is True (cap at 60d)
        hi_s = min(T - 1, t + 61)
        g_hits = np.flatnonzero(is_grn[t + 1 : hi_s, s])
        s_exit_sig = (t + 1 + int(g_hits[0])) if len(g_hits) > 0 else (hi_s - 1)
        ex_day = min(T - 1, s_exit_sig + 1)
        # If suspended at ex_day, advance to next tradable open
        while ex_day < T - 1 and not (trad[ex_day, s] and np.isfinite(op_adj[ex_day, s])):
            ex_day += 1
        if np.isfinite(op_adj[ex_day, s]) and op_adj[ex_day, s] > 0.0:
            hold_green_ret[t, s] = op_adj[ex_day, s] / op_adj[t + 1, s] - 1.0
            hold_green_days[t, s] = float(ex_day - (t + 1))

    # Load FROZEN L1_orig predictions (NEVER L_V1!) for B2
    hpaths = resolve_histx_paths(ROOT)
    l1_mat = np.full((T, S), np.nan, dtype=np.float64)
    d2i = D["d2i"]
    for pk in ("preds_13_21", "preds_22_24"):
        pdf = (
            pl.read_parquet(hpaths[pk], columns=["symbol", "date", "prediction"])
            .with_columns(pl.col("date").cast(pl.Date))
            .filter(pl.col("date") <= pl.lit(REP_END))
        )
        p_d = pdf["date"].to_list()
        p_s = pdf["symbol"].to_list()
        p_v = pdf["prediction"].to_numpy()
        for dd, ss_str, vv in zip(p_d, p_s, p_v):
            ti = d2i.get(dd)
            si_ = s2i.get(ss_str)
            if ti is not None and si_ is not None and np.isfinite(vv):
                l1_mat[ti, si_] = float(vv)

    # Matching features for Control 2c: (log_mcap, ret1_t, ret5_pre, vol20)
    log_mcap = np.where(np.isfinite(D["pit_mcap"]) & (D["pit_mcap"] > 0.0), np.log(D["pit_mcap"]), np.nan)
    ret5_pre = np.full((T, S), np.nan, dtype=np.float64)
    ok_r5 = np.isfinite(D["cl_adj"][:-6]) & np.isfinite(D["cl_adj"][5:-1]) & (D["cl_adj"][:-6] > 0.0)
    ret5_pre[6:][ok_r5] = D["cl_adj"][5:-1][ok_r5] / D["cl_adj"][:-6][ok_r5] - 1.0

    # Daily paired series for B1 (vs 2b, vs 2c), 2a, and B2 (OLS on L1_orig rank + D10)
    diff_2a = np.full(T, np.nan, dtype=np.float64)
    diff_2b = np.full(T, np.nan, dtype=np.float64)
    diff_2c = np.full(T, np.nan, dtype=np.float64)
    b2_beta = np.full(T, np.nan, dtype=np.float64)
    b2_d10_diff = np.full(T, np.nan, dtype=np.float64)
    ev_mean_y5 = np.full(T, np.nan, dtype=np.float64)

    for t in range(T):
        ev_idx = np.flatnonzero(ev_filled[t] & np.isfinite(y5[t]))
        if len(ev_idx) < 3:
            continue
        y_ev = y5[t, ev_idx]
        ev_mean_y5[t] = float(np.mean(y_ev))

        # Control 2a: still-green days
        c2a_idx = np.flatnonzero(ctrl_2a_filled[t] & np.isfinite(y5[t]))
        if len(c2a_idx) >= 5:
            diff_2a[t] = float(np.mean(y_ev) - np.mean(y5[t, c2a_idx]))

        # Control 2b: same >=2 green bg, stayed green today
        c2b_idx = np.flatnonzero(ctrl_2b_filled[t] & np.isfinite(y5[t]))
        if len(c2b_idx) >= 5:
            diff_2b[t] = float(np.mean(y_ev) - np.mean(y5[t, c2b_idx]))

        # Control 2c: same-day nearest-neighbor match on (log_mcap, ret1, ret5_pre, vol20)
        pool_idx = np.flatnonzero(
            elig_t[t] & (~ev_elig[t]) & (~D["next_open_lim_up"][t]) & np.isfinite(y5[t])
            & np.isfinite(log_mcap[t]) & np.isfinite(D["ret1"][t]) & np.isfinite(ret5_pre[t]) & np.isfinite(D["vol20"][t])
        )
        ev_ok_m = ev_idx[
            np.isfinite(log_mcap[t, ev_idx]) & np.isfinite(D["ret1"][t, ev_idx])
            & np.isfinite(ret5_pre[t, ev_idx]) & np.isfinite(D["vol20"][t, ev_idx])
        ]
        if len(ev_ok_m) >= 3 and len(pool_idx) >= 20:
            all_i = np.concatenate([ev_ok_m, pool_idx])
            F = np.column_stack([log_mcap[t, all_i], D["ret1"][t, all_i], ret5_pre[t, all_i], D["vol20"][t, all_i]])
            mu_f = np.mean(F, axis=0)
            sd_f = np.maximum(np.std(F, axis=0), 1e-8)
            Z = (F - mu_f) / sd_f
            Z_ev = Z[: len(ev_ok_m)]
            Z_pl = Z[len(ev_ok_m) :]
            # Pairwise squared Euclidean distance: (n_ev, n_pl)
            d2 = np.sum((Z_ev[:, None, :] - Z_pl[None, :, :]) ** 2, axis=2)
            nn = np.argmin(d2, axis=1)
            diff_2c[t] = float(np.mean(y5[t, ev_ok_m] - y5[t, pool_idx[nn]]))

        # B2: Daily cross-sectional OLS y5 ~ 1 + rank(L1_orig) + I(event)
        b2_idx = np.flatnonzero(elig_t[t] & (~D["next_open_lim_up"][t]) & np.isfinite(y5[t]) & np.isfinite(l1_mat[t]))
        if len(b2_idx) >= 100:
            ev_b2 = ev_filled[t, b2_idx].astype(np.float64)
            if ev_b2.sum() >= 3 and (len(b2_idx) - ev_b2.sum()) >= 50:
                p_b2 = l1_mat[t, b2_idx]
                rk = (pd.Series(p_b2).rank(method="average").to_numpy() - 1.0) / float(len(b2_idx) - 1)
                X_b2 = np.column_stack([np.ones(len(b2_idx)), rk, ev_b2])
                coef, *_ = np.linalg.lstsq(X_b2, y5[t, b2_idx], rcond=None)
                b2_beta[t] = float(coef[2])
                # D10 (top 10% of L1_orig) diagnostic
                d10_m = rk >= 0.90
                d10_ev = d10_m & (ev_b2 > 0.5)
                d10_no = d10_m & (ev_b2 < 0.5)
                if d10_ev.sum() >= 2 and d10_no.sum() >= 10:
                    b2_d10_diff[t] = float(np.mean(y5[t, b2_idx[d10_ev]]) - np.mean(y5[t, b2_idx[d10_no]]))

    # 7 Pre-declared Descriptive Attributes (tercile monotonicity on Discovery ONLY, no grid-picking!)
    print("[E070][Study B] Computing 7 descriptive attributes (strictly causal)...", flush=True)
    # 1. engulf_ratio, 2. brick_height, 3. vol_ratio (vs t-20..t-1 median), 4. pos250, 5. trend60 & trend120, 6. prior_green_len, 7. purged follow-through
    amt_med20_lag = pd.DataFrame(D["amount"]).shift(1).rolling(20, min_periods=10).median().to_numpy(dtype=np.float64)
    vol_ratio = np.where(np.isfinite(amt_med20_lag) & (amt_med20_lag > 0.0), D["amount"] / amt_med20_lag, np.nan)
    cl_lag = pd.DataFrame(D["cl_adj"]).shift(1)
    min250 = cl_lag.rolling(250, min_periods=60).min().to_numpy(dtype=np.float64)
    max250 = cl_lag.rolling(250, min_periods=60).max().to_numpy(dtype=np.float64)
    pos250 = np.where((max250 - min250) > 1e-12, (cl_lag.to_numpy(dtype=np.float64) - min250) / (max250 - min250), np.nan)
    ma60 = cl_lag.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    ma120 = cl_lag.rolling(120, min_periods=60).mean().to_numpy(dtype=np.float64)
    trend60 = np.where(np.isfinite(ma60) & (ma60 > 0.0), cl_lag.to_numpy(dtype=np.float64) / ma60 - 1.0, np.nan)
    trend120 = np.where(np.isfinite(ma120) & (ma120 > 0.0), cl_lag.to_numpy(dtype=np.float64) / ma120 - 1.0, np.nan)
    follow_rate = compute_purged_follow_through_rate(ev_filled, y5, purge_lag=6, eb_strength=5.0)

    def _slice_span(start_d: dt.date, end_d: dt.date) -> dict[str, Any]:
        m_d = np.array([start_d <= d <= end_d for d in dates], dtype=bool)
        idx_d = np.flatnonzero(m_d)
        d_sub = [dates[i] for i in idx_d]

        n_elig = int(ev_elig[idx_d].sum())
        n_unfill = int(ev_unfilled_lim_up[idx_d].sum())
        n_fill = int(ev_filled[idx_d].sum())

        # Hold-until-green descriptive stats
        hg_r = hold_green_ret[idx_d][ev_filled[idx_d]]
        hg_d = hold_green_days[idx_d][ev_filled[idx_d]]
        ok_hg = np.isfinite(hg_r)
        hg_stats = {
            "n": int(ok_hg.sum()),
            "mean_ret_bp": round(float(np.mean(hg_r[ok_hg])) * 10000.0, 2) if ok_hg.any() else None,
            "win_rate_pct": round(float(np.mean(hg_r[ok_hg] > 0.0)) * 100.0, 2) if ok_hg.any() else None,
            "mean_hold_days": round(float(np.mean(hg_d[ok_hg])), 2) if ok_hg.any() else None,
        }

        # Tercile monotonicity of 7 attributes (pooled on span's filled events, strictly descriptive)
        attrs = {
            "engulf_ratio": bst["engulf_ratio"],
            "brick_height": bst["brick_height"],
            "vol_ratio": vol_ratio,
            "pos250": pos250,
            "trend60": trend60,
            "trend120": trend120,
            "prior_green_len": bst["prior_green_streak"].astype(np.float64),
            "purged_follow_rate": follow_rate,
        }
        attr_terciles: dict[str, Any] = {}
        ev_sub = ev_filled[idx_d] & np.isfinite(y5[idx_d])
        y_sub_all = y5[idx_d][ev_sub]
        for aname, amat in attrs.items():
            av = amat[idx_d][ev_sub]
            ok_a = np.isfinite(av) & np.isfinite(y_sub_all)
            if int(ok_a.sum()) >= 300:
                q1, q2 = np.quantile(av[ok_a], [1.0 / 3.0, 2.0 / 3.0])
                t1 = y_sub_all[ok_a & (av <= q1)]
                t2 = y_sub_all[ok_a & (av > q1) & (av <= q2)]
                t3 = y_sub_all[ok_a & (av > q2)]
                m1 = round(float(np.mean(t1)) * 10000.0, 2) if len(t1) else None
                m2 = round(float(np.mean(t2)) * 10000.0, 2) if len(t2) else None
                m3 = round(float(np.mean(t3)) * 10000.0, 2) if len(t3) else None
                mono = (m1 is not None and m2 is not None and m3 is not None) and ((m1 < m2 < m3) or (m1 > m2 > m3))
                attr_terciles[aname] = {"T1_bp": m1, "T2_bp": m2, "T3_bp": m3, "T3_minus_T1_bp": round(m3 - m1, 2) if (m1 is not None and m3 is not None) else None, "monotonic": mono}

        return {
            "n_events_elig": n_elig,
            "n_unfilled_lim_up": n_unfill,
            "unfilled_rate_pct": round(100.0 * n_unfill / max(n_elig, 1), 2),
            "n_events_filled": n_fill,
            "raw_event_5d_exc": summarize_daily_series(d_sub, ev_mean_y5[idx_d], hac_lag=5),
            "vs_2a_still_green": summarize_daily_series(d_sub, diff_2a[idx_d], hac_lag=5),
            "vs_2b_same_bg": summarize_daily_series(d_sub, diff_2b[idx_d], hac_lag=5),
            "vs_2c_matched": summarize_daily_series(d_sub, diff_2c[idx_d], hac_lag=5),
            "B2_L1_orig_beta": summarize_daily_series(d_sub, b2_beta[idx_d], hac_lag=5),
            "B2_L1_orig_D10_diag": summarize_daily_series(d_sub, b2_d10_diff[idx_d], hac_lag=5),
            "hold_until_green": hg_stats,
            "attribute_terciles": attr_terciles,
        }

    return {
        "discovery": _slice_span(DISC_START, DISC_END),
        "replication": _slice_span(REP_START, REP_END),
    }


# ---------------------------------------------------------------------------
# 3. Study A (Yesterday VWAP Support) — Monthly 1m Streaming (v2_monthly)
# ---------------------------------------------------------------------------

def _run_study_a(D: dict[str, Any]) -> dict[str, Any]:
    print("[E070][Study A] Streaming 1m v2_monthly parts (2013-03..2024-12)...", flush=True)
    dates: list[dt.date] = D["dates"]
    symbols: list[str] = D["symbols"]
    d2i = D["d2i"]
    s2i = D["s2i"]
    T, S = D["open"].shape

    # Pre-allocate daily accumulators for 9 distance grid levels + 1 transplanted placebo (isolated & excluded)
    K = len(DIST_GRID)
    # Arrays: (T, K+1) daily mean primary return, secondary 5d return, 30m ternary, count
    # Index 0..8 = DIST_GRID, index 9 = transplanted placebo
    iso_prim = np.full((T, K + 1), np.nan, dtype=np.float64)
    iso_fwd5 = np.full((T, K + 1), np.nan, dtype=np.float64)
    iso_t30 = np.full((T, K + 1), np.nan, dtype=np.float64)
    iso_cnt = np.zeros((T, K + 1), dtype=np.int64)

    exc_prim = np.full((T, K + 1), np.nan, dtype=np.float64)
    exc_cnt = np.zeros((T, K + 1), dtype=np.int64)

    # Carry previous trading day's 1m VWAP per symbol across month boundaries
    prev_day_vwap: dict[str, tuple[dt.date, float]] = {}
    # Historical pool of (vwap_{t-1,adj}/open_t - 1) < 0 per symbol for transplanted placebo (causal or same-stock random other day)
    rng = np.random.default_rng(20261211)
    sym_neg_ratios: dict[int, list[float]] = {}

    # Stream from 2013-03 (1 month warm-up so 2013-04-01 has prev_day_vwap!) through 2024-12-31
    for yr, mo, _files in iter_1m_months(dt.date(2013, 3, 1), REP_END, layout="v2_monthly", window_policy=RESEARCH_POLICY):
        m_start = dt.date(yr, mo, 1)
        m_end = min(REP_END, (dt.date(yr + 1, 1, 1) if mo == 12 else dt.date(yr, mo + 1, 1)) - dt.timedelta(days=1))
        df_m = load_1m(
            m_start, m_end,
            columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"],
            layout="v2_monthly", window_policy=RESEARCH_POLICY, add_beijing_cols=True,
        )
        if df_m.height == 0:
            continue

        # 1. Exact daily 1m VWAP = sum(amount) / sum(volume) per (symbol, date)
        day_vwap = (
            df_m.group_by(["symbol", "date"])
            .agg(
                pl.col("amount").sum().alias("_amt"),
                pl.col("volume").sum().alias("_vol"),
            )
            .with_columns(
                pl.when(pl.col("_vol") > 0.0).then(pl.col("_amt") / pl.col("_vol")).otherwise(None).alias("vwap")
            )
            .sort(["symbol", "date"])
        )

        # Build lookup dict of (sym, date) -> prev_vwap (raw at t-1) using strict previous trading day
        vwap_prev_map: dict[tuple[str, dt.date], float] = {}
        cur_sym = ""
        last_v = float("nan")
        for sym_s, d_val, v_val in zip(day_vwap["symbol"].to_list(), day_vwap["date"].to_list(), day_vwap["vwap"].to_list()):
            if sym_s != cur_sym:
                cur_sym = sym_s
                prev_info = prev_day_vwap.get(sym_s)
                last_v = prev_info[1] if (prev_info is not None and prev_info[0] < d_val) else float("nan")
            if np.isfinite(last_v):
                vwap_prev_map[(sym_s, d_val)] = last_v
            if v_val is not None and np.isfinite(v_val) and v_val > 0.0:
                last_v = float(v_val)
                prev_day_vwap[sym_s] = (d_val, last_v)

        if yr == 2013 and mo == 3:
            del df_m, day_vwap
            continue

        # 2. Build eligible stock-day table for this month with ex-div adjusted VWAP, ATR20, and levels
        m_dates = [d for d in dates if m_start <= d <= m_end]
        if not m_dates:
            del df_m, day_vwap
            continue

        # Precompute stock-day metadata rows for this month
        sd_rows: list[dict[str, Any]] = []
        for d_val in m_dates:
            ti = d2i[d_val]
            if ti < 1 or ti >= T - 1:
                continue
            elig_s = np.flatnonzero(
                D["elig_base"][ti]
                & (~D["open_at_lim_up"][ti])
                & (~D["open_at_lim_dn"][ti])
                & np.isfinite(D["open"][ti])
                & (D["open"][ti] > 0.0)
                & np.isfinite(D["atr20_prev_on_t"][ti])
                & (D["atr20_prev_on_t"][ti] > 0.0)
                & np.isfinite(D["next_open_on_t"][ti])
            )
            for si_ in elig_s:
                sym_s = symbols[si_]
                vp_raw = vwap_prev_map.get((sym_s, d_val))
                if vp_raw is None:
                    continue
                f_prev = float(D["factor"][ti - 1, si_])
                f_now = float(D["factor"][ti, si_])
                if not (np.isfinite(f_prev) and np.isfinite(f_now) and f_now > 0.0):
                    continue
                v_adj = vp_raw * (f_prev / f_now)
                op_t = float(D["open"][ti, si_])
                atr_t = float(D["atr20_prev_on_t"][ti, si_])
                cp_t = float(D["prev_close_on_t"][ti, si_])
                # Record negative (v_adj/op_t - 1) ratio into symbol's pool for transplanted placebo
                ratio_vo = v_adj / op_t - 1.0
                pool = sym_neg_ratios.setdefault(int(si_), [])
                pl_lvl = float("nan")
                if len(pool) >= 5:
                    # Pick a random prior day's ratio (< 0) from same stock
                    r_pick = pool[int(rng.integers(0, len(pool)))]
                    pl_lvl = op_t * (1.0 + r_pick)
                if -0.15 < ratio_vo < -1e-4:
                    pool.append(ratio_vo)
                    if len(pool) > 250:
                        pool.pop(0)

                iso = (
                    np.isfinite(cp_t)
                    and abs(cp_t - v_adj) >= 0.25 * atr_t
                    and min_dist_to_round_level(v_adj) >= 0.10 * atr_t
                )
                row_d: dict[str, Any] = {
                    "symbol": sym_s,
                    "date": d_val,
                    "ti": ti,
                    "iso": iso,
                    "open_t": op_t,
                    "atr_t": atr_t,
                    "next_open": float(D["next_open_on_t"][ti, si_]),
                    "fwd5": float(D["fwd5_o2o_exc"][ti, si_]) if np.isfinite(D["fwd5_o2o_exc"][ti, si_]) else float("nan"),
                    "lvl_pl": pl_lvl if (np.isfinite(pl_lvl) and 0.0 < pl_lvl < op_t) else float("nan"),
                }
                for k_i, d_mult in enumerate(DIST_GRID):
                    lv = v_adj + d_mult * atr_t
                    row_d[f"lvl_{k_i}"] = lv if (0.0 < lv < op_t) else float("nan")
                sd_rows.append(row_d)

        if not sd_rows:
            del df_m, day_vwap
            continue

        sd_df = pl.DataFrame(sd_rows)
        # Filter 1m bars to eligible (symbol, date) and hhmm_bj in [931, 1456], attach next bar's open (`open_next`)
        bars = (
            df_m.filter((pl.col("hhmm_bj") >= 931) & (pl.col("hhmm_bj") <= 1456))
            .join(sd_df, on=["symbol", "date"], how="inner")
            .sort(["symbol", "date", "ts"])
            .with_columns(
                pl.col("open").shift(-1).over(["symbol", "date"]).alias("open_next"),
                pl.col("hhmm_bj").shift(-1).over(["symbol", "date"]).alias("hhmm_next"),
                # 30-bar forward max high & min low starting at m+1 (for fast ternary proxy on d=0 / ±0.25)
                pl.col("high").shift(-1).reverse().rolling_max(30, min_samples=1).reverse().over(["symbol", "date"]).alias("fwd30_hi"),
                pl.col("low").shift(-1).reverse().rolling_min(30, min_samples=1).reverse().over(["symbol", "date"]).alias("fwd30_lo"),
            )
            .filter(pl.col("hhmm_bj") <= 1455)  # touch bar m <= 14:55 so m+1 exists!
        )

        # Vectorized Polars first-touch per level k = 0..8 and placebo k = 9
        lvl_cols = [f"lvl_{k_i}" for k_i in range(K)] + ["lvl_pl"]
        for k_i, lcol in enumerate(lvl_cols):
            touched = (
                bars.filter(pl.col(lcol).is_finite() & (pl.col("low") <= pl.col(lcol)) & pl.col("open_next").is_finite() & (pl.col("open_next") > 0.0))
                .group_by(["ti", "iso", "symbol"])
                .agg(
                    pl.col("open_next").first().alias("entry_px"),
                    pl.col("next_open").first().alias("next_open"),
                    pl.col("fwd5").first().alias("fwd5"),
                    pl.col("atr_t").first().alias("atr_t"),
                    pl.col("fwd30_hi").first().alias("f30_hi"),
                    pl.col("fwd30_lo").first().alias("f30_lo"),
                )
                .with_columns(
                    (pl.col("next_open") / pl.col("entry_px") - 1.0).alias("prim_ret"),
                    # Conservative 30-min ternary: +1 if only upper +0.5*ATR_intra (0.25*ATR20) hit, -1 if only lower hit, 0 if neither/both
                    pl.when((pl.col("f30_hi") >= pl.col("entry_px") + 0.25 * pl.col("atr_t")) & (pl.col("f30_lo") > pl.col("entry_px") - 0.25 * pl.col("atr_t")))
                    .then(1.0)
                    .when((pl.col("f30_lo") <= pl.col("entry_px") - 0.25 * pl.col("atr_t")) & (pl.col("f30_hi") < pl.col("entry_px") + 0.25 * pl.col("atr_t")))
                    .then(-1.0)
                    .otherwise(0.0)
                    .alias("t30"),
                )
            )
            day_agg = touched.group_by(["ti", "iso"]).agg(
                pl.col("prim_ret").mean().alias("m_prim"),
                pl.col("fwd5").mean().alias("m_fwd5"),
                pl.col("t30").mean().alias("m_t30"),
                pl.len().alias("cnt"),
            )
            for ti_v, iso_v, mp, mf5, mt30, cnt_v in day_agg.iter_rows():
                if iso_v:
                    iso_prim[ti_v, k_i] = mp
                    if mf5 is not None and np.isfinite(mf5):
                        iso_fwd5[ti_v, k_i] = mf5
                    if mt30 is not None and np.isfinite(mt30):
                        iso_t30[ti_v, k_i] = mt30
                    iso_cnt[ti_v, k_i] = cnt_v
                else:
                    exc_prim[ti_v, k_i] = mp
                    exc_cnt[ti_v, k_i] = cnt_v

        if mo in (6, 12):
            print(f"  [Study A] Finished {yr}-{mo:02d} (d=0 isolated touches in month: {int(iso_cnt[[d2i[d] for d in m_dates], IDX_D0].sum())})", flush=True)
        del df_m, day_vwap, sd_df, bars
        gc.collect()

    def _summarize_a_span(start_d: dt.date, end_d: dt.date) -> dict[str, Any]:
        idx_d = np.flatnonzero(np.array([start_d <= d <= end_d for d in dates], dtype=bool))
        d_sub = [dates[i] for i in idx_d]

        grid_summary: dict[str, Any] = {}
        for k_i, d_mult in enumerate(DIST_GRID):
            grid_summary[f"d={d_mult:+.2f}"] = {
                "n_touches_iso": int(iso_cnt[idx_d, k_i].sum()),
                "primary_ret_iso": summarize_daily_series(d_sub, iso_prim[idx_d, k_i], hac_lag=5),
                "fwd5_exc_iso": summarize_daily_series(d_sub, iso_fwd5[idx_d, k_i], hac_lag=5),
                "ternary_30m_iso_mean": round(float(np.nanmean(iso_t30[idx_d, k_i])), 4) if np.any(np.isfinite(iso_t30[idx_d, k_i])) else None,
                "n_touches_excluded": int(exc_cnt[idx_d, k_i].sum()),
                "primary_ret_excluded_mean_bp": round(float(np.nanmean(exc_prim[idx_d, k_i])) * 10000.0, 2) if np.any(np.isfinite(exc_prim[idx_d, k_i])) else None,
            }

        # Peak intersection-union tests: d=0 minus d=-0.25, and d=0 minus d=+0.25
        diff_vs_m25 = iso_prim[idx_d, IDX_D0] - iso_prim[idx_d, IDX_DM25]
        diff_vs_p25 = iso_prim[idx_d, IDX_D0] - iso_prim[idx_d, IDX_DP25]
        diff_vs_pl = iso_prim[idx_d, IDX_D0] - iso_prim[idx_d, K]

        return {
            "grid": grid_summary,
            "d0_minus_dm25": summarize_daily_series(d_sub, diff_vs_m25, hac_lag=5),
            "d0_minus_dp25": summarize_daily_series(d_sub, diff_vs_p25, hac_lag=5),
            "d0_minus_transplanted_placebo": summarize_daily_series(d_sub, diff_vs_pl, hac_lag=5),
            "n_touches_placebo_iso": int(iso_cnt[idx_d, K].sum()),
        }

    return {
        "discovery": _summarize_a_span(DISC_START, DISC_END),
        "replication": _summarize_a_span(REP_START, REP_END),
    }


# ---------------------------------------------------------------------------
# 4. Holm (m=3) Verdicts, Report Writer & Look Ledger Logging
# ---------------------------------------------------------------------------

def _compute_verdicts(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    da = res_a["discovery"]
    db = res_b["discovery"]

    # IU test for A: must beat BOTH d=-0.25 and d=+0.25
    a_m = da["d0_minus_dm25"]
    a_p = da["d0_minus_dp25"]
    p_a_raw = max(float(a_m["p_pos_hac"]), float(a_p["p_pos_hac"]))
    eff_a = min(float(a_m["mean_bp"]), float(a_p["mean_bp"]))
    ci90_a = min(float(a_m["ci90_upper_bp"]), float(a_p["ci90_upper_bp"]))
    pos_y_a = min(int(a_m["pos_years"]), int(a_p["pos_years"]))
    tot_y_a = int(a_m["total_years"])

    # IU test for B1: must beat BOTH Control 2b and Control 2c
    b_2b = db["vs_2b_same_bg"]
    b_2c = db["vs_2c_matched"]
    p_b1_raw = max(float(b_2b["p_pos_hac"]), float(b_2c["p_pos_hac"]))
    eff_b1 = min(float(b_2b["mean_bp"]), float(b_2c["mean_bp"]))
    ci90_b1 = min(float(b_2b["ci90_upper_bp"]), float(b_2c["ci90_upper_bp"]))
    pos_y_b1 = min(int(b_2b["pos_years"]), int(b_2c["pos_years"]))
    tot_y_b1 = int(b_2b["total_years"])

    # B2: incremental beta over frozen L1_orig rank
    b2 = db["B2_L1_orig_beta"]
    p_b2_raw = float(b2["p_pos_hac"])
    eff_b2 = float(b2["mean_bp"])
    ci90_b2 = float(b2["ci90_upper_bp"])
    pos_y_b2 = int(b2["pos_years"])
    tot_y_b2 = int(b2["total_years"])

    p_holm = holm_adjust({"A": p_a_raw, "B1": p_b1_raw, "B2": p_b2_raw})

    return {
        "A": {
            "effect_bp": eff_a,
            "sesoi_bp": SESOI_A_BP,
            "p_raw": round(p_a_raw, 6),
            "p_holm": p_holm["A"],
            "ci90_upper_bp": ci90_a,
            "pos_years": f"{pos_y_a}/{tot_y_a}",
            "verdict": classify_three_state(
                effect_bp=eff_a, p_holm=p_holm["A"], ci90_upper_bp=ci90_a,
                pos_years=pos_y_a, total_years=tot_y_a, sesoi_bp=SESOI_A_BP,
            ),
        },
        "B1": {
            "effect_bp": eff_b1,
            "sesoi_bp": SESOI_B_BP,
            "p_raw": round(p_b1_raw, 6),
            "p_holm": p_holm["B1"],
            "ci90_upper_bp": ci90_b1,
            "pos_years": f"{pos_y_b1}/{tot_y_b1}",
            "verdict": classify_three_state(
                effect_bp=eff_b1, p_holm=p_holm["B1"], ci90_upper_bp=ci90_b1,
                pos_years=pos_y_b1, total_years=tot_y_b1, sesoi_bp=SESOI_B_BP,
            ),
        },
        "B2": {
            "effect_bp": eff_b2,
            "sesoi_bp": SESOI_B_BP,
            "p_raw": round(p_b2_raw, 6),
            "p_holm": p_holm["B2"],
            "ci90_upper_bp": ci90_b2,
            "pos_years": f"{pos_y_b2}/{tot_y_b2}",
            "verdict": classify_three_state(
                effect_bp=eff_b2, p_holm=p_holm["B2"], ci90_upper_bp=ci90_b2,
                pos_years=pos_y_b2, total_years=tot_y_b2, sesoi_bp=SESOI_B_BP,
            ),
        },
    }


def _write_report(payload: dict[str, Any]) -> None:
    v = payload["verdicts"]
    da, ra = payload["study_A"]["discovery"], payload["study_A"]["replication"]
    db, rb = payload["study_B"]["discovery"], payload["study_B"]["replication"]

    lines: list[str] = []
    a = lines.append
    a("# E070 PATTERN-EVENTS — Study A (VWAP Support) & Study B (First Red Brick)")
    a("")
    a(f"**Date:** {payload['timestamp']}  ")
    a("**Spec:** [L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md](file:///d:/quant/research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md)  ")
    a("**Scope:** Discovery `2013-04-01..2021-12-31` + Replication `2022-01-04..2024-12-31` (sign check only); strictly `<= 2024-12-31`, official PIT ST, v2 monthly 1m via [load_1m.py](file:///d:/quant/research_reframe/common/load_1m.py), B2 against FROZEN `L1_orig` preds (never `L_V1`).  ")
    a("**Artifact:** [patterns_summary.json](file:///d:/quant/research_reframe/l7/patterns/results/patterns_summary.json)")
    a("")
    a("---")
    a("")
    a("## 1. Primary Three-State Verdicts (Holm `m = 3`, Discovery `2013-04..2021-12`)")
    a("")
    a("| Test | Description | Min/Point Effect (bp) | SESOI (bp) | `p_raw` (HAC) | **`p_holm` (`m=3`)** | 90% CI Upper (bp) | Pos Years | 2022–24 Sign Check | **Three-State Verdict** |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---|---|")

    rep_a_sign = f"`{ra['d0_minus_dm25']['mean_bp']:+.1f}` / `{ra['d0_minus_dp25']['mean_bp']:+.1f}` bp"
    rep_b1_sign = f"`{rb['vs_2b_same_bg']['mean_bp']:+.1f}` / `{rb['vs_2c_matched']['mean_bp']:+.1f}` bp"
    rep_b2_sign = f"`{rb['B2_L1_orig_beta']['mean_bp']:+.1f}` bp"

    for key, desc, rsign in (
        ("A", "VWAP Support Peak IU (`d=0` vs `-0.25` & `+0.25`)", rep_a_sign),
        ("B1", "First Red Brick IU (vs 2b same-bg & 2c matched)", rep_b1_sign),
        ("B2", "First Red Brick Incremental over Frozen `L1_orig`", rep_b2_sign),
    ):
        vk = v[key]
        a(
            f"| **{key}** | {desc} | `{vk['effect_bp']:+.2f}` | `{vk['sesoi_bp']:.0f}` | `{vk['p_raw']:.4f}` | "
            f"**`{vk['p_holm']:.4f}`** | `{vk['ci90_upper_bp']:+.2f}` | `{vk['pos_years']}` | {rsign} | **`{vk['verdict']}`** |"
        )

    a("")
    a("---")
    a("")
    a("## 2. Study A — Yesterday VWAP Support (`I087-A`)")
    a("")
    a("### 2.1 Distance Grid (Confounder-Isolated Sample, `d=0` vs Neighbors & Transplanted Placebo)")
    a("")
    a("| Grid Point | Disc Touches | Disc Primary `m+1→t+1 open` (bp) | Disc 5d Excess (bp) | Disc 30m Ternary | Disc Excluded-Slice (bp) | Rep Primary (bp) |")
    a("|---|---:|---:|---:|---:|---:|---:|")
    for d_mult in DIST_GRID:
        gk = f"d={d_mult:+.2f}"
        dg = da["grid"][gk]
        rg = ra["grid"][gk]
        a(
            f"| `{gk}` | {dg['n_touches_iso']:,} | `{dg['primary_ret_iso']['mean_bp']:+.2f}` (t=`{dg['primary_ret_iso']['t_hac']:.2f}`) | "
            f"`{dg['fwd5_exc_iso']['mean_bp']:+.2f}` | `{dg['ternary_30m_iso_mean']:+.4f}` | "
            f"`{dg['primary_ret_excluded_mean_bp']:+.2f}` ({dg['n_touches_excluded']:,}) | `{rg['primary_ret_iso']['mean_bp']:+.2f}` |"
        )

    a("")
    a("### 2.2 Paired Contrast Summary (Discovery & 2022–24)")
    a("")
    a("| Contrast | Disc Mean (bp) | Disc SE (bp) | Disc HAC t | Disc `p_hac` / `p_boot` | Disc 90% CI Upper | Disc Pos Yrs | Rep Mean (bp) |")
    a("|---|---:|---:|---:|---|---:|---:|---:|")
    for ck, clbl in (
        ("d0_minus_dm25", "`d=0` minus `d=-0.25`"),
        ("d0_minus_dp25", "`d=0` minus `d=+0.25`"),
        ("d0_minus_transplanted_placebo", "`d=0` minus Transplanted Placebo"),
    ):
        d_c, r_c = da[ck], ra[ck]
        a(
            f"| {clbl} | `{d_c['mean_bp']:+.2f}` | `{d_c['se_hac_bp']:.2f}` | `{d_c['t_hac']:.2f}` | "
            f"`{d_c['p_pos_hac']:.4f}` / `{d_c['p_pos_boot']:.4f}` | `{d_c['ci90_upper_bp']:+.2f}` | "
            f"`{d_c['pos_years']}/{d_c['total_years']}` | `{r_c['mean_bp']:+.2f}` |"
        )

    a("")
    a("---")
    a("")
    a("## 3. Study B — First Red Brick (`I088-①`)")
    a("")
    a(f"- **Discovery events:** `{db['n_events_elig']:,}` eligible, `{db['n_unfilled_lim_up']:,}` (`{db['unfilled_rate_pct']:.2f}%`) unfilled due to `t+1` opening limit-up, **`{db['n_events_filled']:,}` filled**.")
    a(f"- **Replication (`2022–24`) events:** `{rb['n_events_elig']:,}` eligible, `{rb['n_unfilled_lim_up']:,}` (`{rb['unfilled_rate_pct']:.2f}%`) unfilled, **`{rb['n_events_filled']:,}` filled**.")
    a(f"- **Hold-until-brick-turns-green (descriptive):** Disc mean `{db['hold_until_green']['mean_ret_bp']:+.2f}` bp, win rate `{db['hold_until_green']['win_rate_pct']:.1f}%`, avg hold `{db['hold_until_green']['mean_hold_days']:.2f}`d; Rep mean `{rb['hold_until_green']['mean_ret_bp']:+.2f}` bp, win rate `{rb['hold_until_green']['win_rate_pct']:.1f}%`, avg hold `{rb['hold_until_green']['mean_hold_days']:.2f}`d.")
    a("")
    a("### 3.1 Study B Contrasts (5-Day Open-to-Open Excess, `t+1 open → t+6 open`)")
    a("")
    a("| Contrast | Disc Mean (bp) | Disc SE (bp) | Disc HAC t | Disc `p_hac` / `p_boot` | Disc 90% CI Upper | Disc Pos Yrs | Rep Mean (bp) |")
    a("|---|---:|---:|---:|---|---:|---:|---:|")
    for ck, clbl in (
        ("raw_event_5d_exc", "Raw Event 5d Excess vs Univ"),
        ("vs_2a_still_green", "Event minus 2a (Still-Green)"),
        ("vs_2b_same_bg", "**B1a:** Event minus 2b (`≥2` Green Stayed Green)"),
        ("vs_2c_matched", "**B1b:** Event minus 2c (Same-Day Matched)"),
        ("B2_L1_orig_beta", "**B2:** Daily OLS `β_event` over Frozen `L1_orig` Rank"),
        ("B2_L1_orig_D10_diag", "B2 Diag: Within `L1_orig` Top 10% (D10)"),
    ):
        d_c, r_c = db[ck], rb[ck]
        a(
            f"| {clbl} | `{d_c['mean_bp']:+.2f}` | `{d_c['se_hac_bp']:.2f}` | `{d_c['t_hac']:.2f}` | "
            f"`{d_c['p_pos_hac']:.4f}` / `{d_c['p_pos_boot']:.4f}` | `{d_c['ci90_upper_bp']:+.2f}` | "
            f"`{d_c['pos_years']}/{d_c['total_years']}` | `{r_c['mean_bp']:+.2f}` |"
        )

    a("")
    a("### 3.2 Per-Year Breakdown (Discovery `2013..2021` & Replication `2022..2024`, bp)")
    a("")
    a("| Year | A: `d=0 − (-0.25)` | A: `d=0 − (+0.25)` | B1a: `Ev − 2b` | B1b: `Ev − 2c` | B2: `β_event | L1_orig` |")
    a("|---|---:|---:|---:|---:|---:|")
    for yr in [str(y) for y in range(2013, 2025)]:
        src_a = da if int(yr) <= 2021 else ra
        src_b = db if int(yr) <= 2021 else rb
        def _g(d_obj, y_str):
            v_y = d_obj.get("by_year", {}).get(y_str, {}).get("mean_bp")
            return f"`{v_y:+.1f}`" if v_y is not None else "—"
        a(
            f"| {yr} | {_g(src_a['d0_minus_dm25'], yr)} | {_g(src_a['d0_minus_dp25'], yr)} | "
            f"{_g(src_b['vs_2b_same_bg'], yr)} | {_g(src_b['vs_2c_matched'], yr)} | {_g(src_b['B2_L1_orig_beta'], yr)} |"
        )

    a("")
    a("### 3.3 Study B Pre-Declared Attribute Terciles (Discovery, Descriptive Only — No Grid Picking)")
    a("")
    a("| Attribute | T1 (Low) bp | T2 (Mid) bp | T3 (High) bp | `T3 − T1` (bp) | Monotonic? |")
    a("|---|---:|---:|---:|---:|---|")
    for aname, ad in db["attribute_terciles"].items():
        a(
            f"| `{aname}` | `{ad['T1_bp']:+.2f}` | `{ad['T2_bp']:+.2f}` | `{ad['T3_bp']:+.2f}` | "
            f"`{ad['T3_minus_T1_bp']:+.2f}` | {'YES' if ad['monotonic'] else 'no'} |"
        )

    out_md = OUT_DIR / "REPORT_PATTERNS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}", flush=True)


def _log_looks(payload: dict[str, Any]) -> None:
    ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    v = payload["verdicts"]
    e_a = {
        "trial_family": "l7_patterns",
        "scope": "e070_study_A_vwap_support",
        "timestamp": ts,
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "exp_id": "E070",
        "idea_id": "I087-A",
        "verdict": v["A"]["verdict"],
        "effect_bp": v["A"]["effect_bp"],
        "p_holm": v["A"]["p_holm"],
        "report": "research_reframe/l7/patterns/results/REPORT_PATTERNS.md",
    }
    e_b = {
        "trial_family": "l7_patterns",
        "scope": "e070_study_B_first_red_brick",
        "timestamp": ts,
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "exp_id": "E070",
        "idea_id": "I088-1",
        "verdict_B1": v["B1"]["verdict"],
        "verdict_B2": v["B2"]["verdict"],
        "effect_B1_bp": v["B1"]["effect_bp"],
        "effect_B2_bp": v["B2"]["effect_bp"],
        "p_holm_B1": v["B1"]["p_holm"],
        "p_holm_B2": v["B2"]["p_holm"],
        "report": "research_reframe/l7/patterns/results/REPORT_PATTERNS.md",
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(e_a, ensure_ascii=False) + "\n")
        fh.write(json.dumps(e_b, ensure_ascii=False) + "\n")
    print(f"Logged 2 looks (Study A & Study B) to {ATTEMPTS_PATH}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D = _load_daily_matrices()
    res_b = _run_study_b(D)
    res_a = _run_study_a(D)
    verdicts = _compute_verdicts(res_a, res_b)

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "max_date_read": "2024-12-31",
        "verdicts": verdicts,
        "study_A": res_a,
        "study_B": res_b,
    }
    out_js = OUT_DIR / "patterns_summary.json"
    out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_js}", flush=True)
    _write_report(payload)
    _log_looks(payload)
    print("\n=== E070 VERDICTS (Holm m=3) ===", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)


if __name__ == "__main__":
    main()
