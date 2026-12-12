"""E070 Amendment B3 (Post-Hoc Descriptive): First Red Brick 14:55 Entry -> First Green Brick 14:55 Exit Swing Study.

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §4.
- Reuses `l7/patterns/first_red.py`, `common/load_1m.py`, and `l7/patterns/run_patterns.py::_load_daily_matrices`.
- Applies the EXACT same 14:55 entry + T+1 14:55 green-brick exit (cap 60 trading days, user fees) to:
    * Event (first red brick after >= 2 green bricks at 14:55)
    * Control 2b (same >= 2 green background, stayed green at 14:55)
    * Control 2c (same-day matched stock on log_mcap, ret1_1455, ret5_pre, vol20)
    * Control Random-Day (same stock, random eligible day regardless of brick state)
- Also reports EOD-close basis, L1_orig Top 10% (D10), ex-BSE, and per-year breakdown.
- Strictly <= 2024-12-31, single process, <= 12 threads, <= 12 GB RAM.
- Logs as B-family 2nd look (post-hoc descriptive) in `research_reframe/research_log/attempts.jsonl`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import MAX_ALLOWED_DATE, RESEARCH_POLICY
from research_reframe.common.exec_v2 import statutory_limit_price
from research_reframe.common.load_1m import iter_1m_months, load_1m
from research_reframe.common.paths import quant_root
from research_reframe.common.stats import clustered_se_mean, newey_west_mean
from research_reframe.l7.histx.data_histx import resolve_histx_paths
from research_reframe.l7.patterns.first_red import (
    compute_stoch_k4_2d,
    compute_tdx_brick_simplified_2d,
    detect_brick_states_2d,
    tdx_sma_2d,
)
from research_reframe.l7.patterns.run_patterns import _load_daily_matrices

ROOT = quant_root()
OUT_DIR = ROOT / "research_reframe" / "l7" / "patterns" / "results"
CACHE_1455 = OUT_DIR / "ohlc_1455_2013_2024.parquet"
ATTEMPTS_PATH = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"

DISC_START = dt.date(2013, 4, 1)
DISC_END = dt.date(2021, 12, 31)
REP_START = dt.date(2022, 1, 4)
REP_END = MAX_ALLOWED_DATE  # 2024-12-31
STAMP_CUT_DATE = dt.date(2023, 8, 28)

USER_BUY_FEE: float = 0.000085 + 0.000010   # 0.85bp comm + 0.1bp transfer = 0.95bp
USER_SELL_FEE_PRE: float = 0.000085 + 0.000010 + 0.0010   # +10bp stamp = 10.95bp
USER_SELL_FEE_POST: float = 0.000085 + 0.000010 + 0.0005  # +5bp stamp = 5.95bp
MAX_HOLD_DAYS: int = 60


# ---------------------------------------------------------------------------
# 1. Extract 14:55 OHLC from v2_monthly 1m parts (cached <= 2024-12-31)
# ---------------------------------------------------------------------------

def load_or_build_1455_table() -> pl.DataFrame:
    if CACHE_1455.exists():
        print(f"[B3] Loading cached 14:55 OHLC from {CACHE_1455}...", flush=True)
        return pl.read_parquet(CACHE_1455)

    print("[B3] Streaming 1m v2_monthly parts (2013-01..2024-12) for 14:55 OHLC...", flush=True)
    chunks: list[pl.DataFrame] = []
    for yr, mo, _files in iter_1m_months(dt.date(2013, 1, 1), REP_END, layout="v2_monthly", window_policy=RESEARCH_POLICY):
        m_start = dt.date(yr, mo, 1)
        m_end = min(REP_END, (dt.date(yr + 1, 1, 1) if mo == 12 else dt.date(yr, mo + 1, 1)) - dt.timedelta(days=1))
        df_m = load_1m(
            m_start, m_end,
            columns=["ts", "symbol", "high", "low", "close"],
            layout="v2_monthly", window_policy=RESEARCH_POLICY, add_beijing_cols=True,
        )
        if df_m.height == 0:
            continue
        agg = (
            df_m.filter(pl.col("hhmm_bj") <= 1455)
            .sort(["symbol", "date", "ts"])
            .group_by(["symbol", "date"])
            .agg(
                pl.col("high").max().alias("high_1455"),
                pl.col("low").min().alias("low_1455"),
                pl.col("close").last().alias("px_1455"),
            )
        )
        chunks.append(agg)
        if mo == 12:
            print(f"  [B3] Extracted 14:55 OHLC through {yr}-12", flush=True)
        del df_m
        gc.collect()

    out = pl.concat(chunks, how="vertical").sort(["symbol", "date"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_parquet(CACHE_1455)
    print(f"[B3] Cached {out.height:,} rows to {CACHE_1455}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. Causal 14:55 Brick Computation (strictly EOD 0..t-1 + 14:55 partial day t)
# ---------------------------------------------------------------------------

def compute_1455_brick_and_states(
    hi_adj: np.ndarray,
    lo_adj: np.ndarray,
    cl_adj: np.ndarray,
    hi1455_adj: np.ndarray,
    lo1455_adj: np.ndarray,
    px1455_adj: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact live 14:55 TDX brick using EOD bars 0..t-1 and day t's 14:55 partial bar.

    Zero 14:56-15:00 lookahead: on day t at 14:55, SMA state up to t-1 is EOD, and day t's
    stochastic K_1455 uses max(hi_adj[t-3..t-1], hi1455_adj[t]), min(lo_adj[t-3..t-1], lo1455_adj[t]),
    and px1455_adj[t]. Red/green transition compares brick_1455[t] against prev_nonzero_eod_brick[t-1].
    """
    T, S = cl_adj.shape
    # EOD history up to t-1
    k_eod = compute_stoch_k4_2d(hi_adj, lo_adj, cl_adj)
    s4_eod = tdx_sma_2d(k_eod, 4)
    s6_eod = tdx_sma_2d(k_eod, 6)
    s66_eod = tdx_sma_2d(s6_eod, 6)
    brick_eod = np.where(np.isfinite(s4_eod + s66_eod), np.maximum(s4_eod + s66_eod - 14.0, 0.0), np.nan)
    eod_st = detect_brick_states_2d(brick_eod)

    # Track last non-zero EOD brick & EOD green streak as of t-1
    prev_nz_eod = np.full((T, S), np.nan, dtype=np.float64)
    prev_g_streak = np.zeros((T, S), dtype=np.int16)
    cur_nz = np.full(S, np.nan, dtype=np.float64)
    cur_gs = np.zeros(S, dtype=np.int16)
    for t in range(T):
        prev_nz_eod[t] = cur_nz
        prev_g_streak[t] = cur_gs
        b = brick_eod[t]
        pos = np.isfinite(b) & (b > 0.0)
        cur_gs[eod_st["is_green"][t]] = eod_st["green_streak"][t, eod_st["is_green"][t]]
        cur_gs[eod_st["is_red"][t]] = 0
        cur_nz[pos] = b[pos]

    # Live 14:55 brick on day t from EOD[t-1] + 14:55[t]
    brick_1455 = np.full((T, S), np.nan, dtype=np.float64)
    for t in range(4, T):
        h_prev3 = hi_adj[t - 3 : t]
        l_prev3 = lo_adj[t - 3 : t]
        ok = (
            np.all(np.isfinite(h_prev3), axis=0)
            & np.all(np.isfinite(l_prev3), axis=0)
            & np.isfinite(hi1455_adj[t])
            & np.isfinite(lo1455_adj[t])
            & np.isfinite(px1455_adj[t])
            & np.isfinite(s4_eod[t - 1])
            & np.isfinite(s6_eod[t - 1])
            & np.isfinite(s66_eod[t - 1])
        )
        if not np.any(ok):
            continue
        hhv = np.maximum(np.max(h_prev3[:, ok], axis=0), hi1455_adj[t, ok])
        llv = np.minimum(np.min(l_prev3[:, ok], axis=0), lo1455_adj[t, ok])
        rng = hhv - llv
        flat = rng <= 1e-12
        k_prev = np.where(np.isfinite(k_eod[t - 1, ok]), k_eod[t - 1, ok], 50.0)
        k_now = np.where(flat, k_prev, np.clip(100.0 * (px1455_adj[t, ok] - llv) / np.where(flat, 1.0, rng), 0.0, 100.0))
        s4_n = (k_now + 3.0 * s4_eod[t - 1, ok]) / 4.0
        s6_n = (k_now + 5.0 * s6_eod[t - 1, ok]) / 6.0
        s66_n = (s6_n + 5.0 * s66_eod[t - 1, ok]) / 6.0
        brick_1455[t, ok] = np.maximum(s4_n + s66_n - 14.0, 0.0)

    pos_1455 = np.isfinite(brick_1455) & (brick_1455 > 0.0) & np.isfinite(prev_nz_eod)
    is_red_1455 = pos_1455 & (brick_1455 > prev_nz_eod)
    is_green_1455 = pos_1455 & (brick_1455 < prev_nz_eod)
    first_red_1455 = is_red_1455 & (prev_g_streak >= 2)
    bg_2b_1455 = is_green_1455 & (prev_g_streak >= 2)

    return {
        "brick_eod": brick_eod,
        "eod_first_red": eod_st["first_red_event"],
        "eod_bg_2b": eod_st["bg_ge2_green_stay"],
        "eod_is_green": eod_st["is_green"],
        "brick_1455": brick_1455,
        "is_red_1455": is_red_1455,
        "is_green_1455": is_green_1455,
        "first_red_1455": first_red_1455,
        "bg_2b_1455": bg_2b_1455,
    }


# ---------------------------------------------------------------------------
# 3. Exact Green-Brick Swing Simulator (T+1, max 60d, user fees, MFE/MAE)
# ---------------------------------------------------------------------------

def simulate_swing_trades(
    entry_ts: np.ndarray,
    entry_ss: np.ndarray,
    *,
    dates: list[dt.date],
    entry_px_adj: np.ndarray,
    exit_px_adj: np.ndarray,
    hi_adj: np.ndarray,
    lo_adj: np.ndarray,
    is_green_exit: np.ndarray,
    tradable: np.ndarray,
    exit_blocked_dn: np.ndarray,
    max_hold: int = MAX_HOLD_DAYS,
) -> dict[str, np.ndarray]:
    """Simulate identical T+1 green-brick trailing-exit swings for any list of `(entry_t, entry_s)`."""
    T, _S = entry_px_adj.shape
    N = len(entry_ts)
    r_net = np.full(N, np.nan, dtype=np.float64)
    hold_d = np.full(N, np.nan, dtype=np.float64)
    mfe = np.full(N, np.nan, dtype=np.float64)
    mae = np.full(N, np.nan, dtype=np.float64)
    forced60 = np.zeros(N, dtype=bool)
    delisted = np.zeros(N, dtype=bool)

    for idx in range(N):
        t = int(entry_ts[idx])
        s = int(entry_ss[idx])
        if t + 1 >= T:
            continue
        pe = float(entry_px_adj[t, s])
        if not (np.isfinite(pe) and pe > 0.0):
            continue

        cap_t = min(T - 1, t + max_hold)
        # Find first x in [t+1, cap_t] where is_green_exit[x, s] is True AND tradable & not locked limit-down
        ex_t = -1
        for x in range(t + 1, cap_t + 1):
            if is_green_exit[x, s] and tradable[x, s] and (not exit_blocked_dn[x, s]) and np.isfinite(exit_px_adj[x, s]) and exit_px_adj[x, s] > 0.0:
                ex_t = x
                break
        if ex_t < 0:
            # Forced exit at cap_t (or defer past suspension, or last tradable price if delisted)
            forced60[idx] = (cap_t == t + max_hold)
            x = cap_t
            while x < T and not (tradable[x, s] and (not exit_blocked_dn[x, s]) and np.isfinite(exit_px_adj[x, s]) and exit_px_adj[x, s] > 0.0):
                x += 1
            if x < T:
                ex_t = x
            else:
                # Delisted / suspended through end of span: exit at last tradable price in [t+1..T-1]
                delisted[idx] = True
                tr_days = np.flatnonzero(tradable[t + 1 : T, s] & np.isfinite(exit_px_adj[t + 1 : T, s]))
                if len(tr_days) == 0:
                    continue
                ex_t = t + 1 + int(tr_days[-1])

        px_out = float(exit_px_adj[ex_t, s])
        fee_s = USER_SELL_FEE_POST if dates[ex_t] >= STAMP_CUT_DATE else USER_SELL_FEE_PRE
        r_net[idx] = (px_out * (1.0 - fee_s)) / (pe * (1.0 + USER_BUY_FEE)) - 1.0
        hold_d[idx] = float(ex_t - t)

        # MFE / MAE over [t+1 .. ex_t] using daily high_adj / low_adj on tradable days
        tr_slice = tradable[t + 1 : ex_t + 1, s]
        hw = hi_adj[t + 1 : ex_t + 1, s][tr_slice]
        lw = lo_adj[t + 1 : ex_t + 1, s][tr_slice]
        hw = hw[np.isfinite(hw)]
        lw = lw[np.isfinite(lw)]
        if len(hw) > 0:
            mfe[idx] = float(np.max(hw)) / pe - 1.0
        if len(lw) > 0:
            mae[idx] = float(np.min(lw)) / pe - 1.0

    return {
        "r_net": r_net,
        "hold_days": hold_d,
        "mfe": mfe,
        "mae": mae,
        "forced60": forced60,
        "delisted": delisted,
    }


def _summarize_swings(sw: dict[str, np.ndarray], entry_ts: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    ok = np.isfinite(sw["r_net"]) & np.isfinite(sw["hold_days"]) & (sw["hold_days"] > 0.0)
    if mask is not None:
        ok = ok & mask
    n = int(ok.sum())
    if n < 10:
        return {"n": n, "error": "too_few_trades"}
    r = sw["r_net"][ok]
    hd = sw["hold_days"][ok]
    mf = sw["mfe"][ok]
    ma = sw["mae"][ok]
    wins = r[r > 0.0]
    losses = r[r < 0.0]
    win_rate = float(np.mean(r > 0.0))
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else -1e-9
    pl_ratio = avg_win / abs(avg_loss) if abs(avg_loss) > 1e-12 else float("nan")
    exp_r = float(np.mean(r))
    avg_hd = float(np.mean(hd))
    daily_avg_r = exp_r / avg_hd
    mfe_m = float(np.nanmean(mf)) if np.any(np.isfinite(mf)) else float("nan")
    mae_m = float(np.nanmean(ma)) if np.any(np.isfinite(ma)) else float("nan")
    mfe_mae_ratio = mfe_m / abs(mae_m) if (np.isfinite(mae_m) and abs(mae_m) > 1e-12) else float("nan")

    # Entry-date clustered SE of expectancy & per-trade daily return
    cl_r = clustered_se_mean(r, entry_ts[ok])
    return {
        "n": n,
        "win_rate_pct": round(win_rate * 100.0, 2),
        "avg_win_bp": round(avg_win * 10000.0, 1),
        "avg_loss_bp": round(avg_loss * 10000.0, 1),
        "pl_ratio": round(pl_ratio, 3),
        "mfe_pct": round(mfe_m * 100.0, 2),
        "mae_pct": round(mae_m * 100.0, 2),
        "mfe_mae_ratio": round(mfe_mae_ratio, 3),
        "expectancy_bp": round(exp_r * 10000.0, 2),
        "expectancy_se_cl_bp": round(float(cl_r["se"]) * 10000.0, 2),
        "daily_ret_bp": round(daily_avg_r * 10000.0, 2),
        "avg_hold_days": round(avg_hd, 2),
        "forced60_pct": round(float(np.mean(sw["forced60"][ok])) * 100.0, 2),
    }


def _paired_diff_by_entry_date(
    sw_ev: dict[str, np.ndarray],
    ts_ev: np.ndarray,
    sw_ct: dict[str, np.ndarray],
    ts_ct: np.ndarray,
    *,
    mask_ev: np.ndarray | None = None,
    mask_ct: np.ndarray | None = None,
) -> dict[str, Any]:
    """Entry-date paired difference (Event - Control) for expectancy and daily-avg return with NW-HAC (lag=10) & clustered SE."""
    ok_e = np.isfinite(sw_ev["r_net"]) & np.isfinite(sw_ev["hold_days"]) & (sw_ev["hold_days"] > 0.0)
    ok_c = np.isfinite(sw_ct["r_net"]) & np.isfinite(sw_ct["hold_days"]) & (sw_ct["hold_days"] > 0.0)
    if mask_ev is not None:
        ok_e = ok_e & mask_ev
    if mask_ct is not None:
        ok_c = ok_c & mask_ct

    df_e = pd.DataFrame({
        "t": ts_ev[ok_e],
        "r": sw_ev["r_net"][ok_e],
        "hd": sw_ev["hold_days"][ok_e],
        "dr": sw_ev["r_net"][ok_e] / sw_ev["hold_days"][ok_e],
    }).groupby("t").agg(r_e=("r", "mean"), hd_e=("hd", "mean"), dr_e=("dr", "mean"))

    df_c = pd.DataFrame({
        "t": ts_ct[ok_c],
        "r": sw_ct["r_net"][ok_c],
        "hd": sw_ct["hold_days"][ok_c],
        "dr": sw_ct["r_net"][ok_c] / sw_ct["hold_days"][ok_c],
    }).groupby("t").agg(r_c=("r", "mean"), hd_c=("hd", "mean"), dr_c=("dr", "mean"))

    j = df_e.join(df_c, how="inner").sort_index()
    if len(j) < 10:
        return {"n_days": int(len(j)), "error": "too_few_days"}

    d_exp = (j["r_e"] - j["r_c"]).to_numpy(dtype=np.float64)
    d_dr = (j["dr_e"] - j["dr_c"]).to_numpy(dtype=np.float64)
    nw_e = newey_west_mean(d_exp, lag=10)
    nw_d = newey_west_mean(d_dr, lag=10)
    # Also simple date-level SE (unlagged entry-date clustered)
    se_e_date = float(np.std(d_exp, ddof=1) / np.sqrt(len(d_exp)))
    t_e_date = float(nw_e["mean"]) / se_e_date if se_e_date > 1e-12 else 0.0
    p_e_hac = float(sp_stats.t.sf(float(nw_e["t"]), df=max(len(d_exp) - 1, 1)))
    p_d_hac = float(sp_stats.t.sf(float(nw_d["t"]), df=max(len(d_dr) - 1, 1)))
    return {
        "n_days": int(len(j)),
        "diff_expectancy_bp": round(float(nw_e["mean"]) * 10000.0, 2),
        "se_hac10_bp": round(float(nw_e["se"]) * 10000.0, 2),
        "t_hac10": round(float(nw_e["t"]), 3),
        "t_entry_date": round(t_e_date, 3),
        "p_pos_hac10": round(p_e_hac, 5),
        "diff_daily_ret_bp": round(float(nw_d["mean"]) * 10000.0, 2),
        "dr_se_hac10_bp": round(float(nw_d["se"]) * 10000.0, 2),
        "dr_t_hac10": round(float(nw_d["t"]), 3),
        "dr_p_pos_hac10": round(p_d_hac, 5),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D = _load_daily_matrices()
    df1455 = load_or_build_1455_table()

    dates: list[dt.date] = D["dates"]
    symbols: list[str] = D["symbols"]
    d2i, s2i = D["d2i"], D["s2i"]
    T, S = D["close"].shape

    # Map 14:55 OHLC onto (T, S) matrices
    hi1455 = np.full((T, S), np.nan, dtype=np.float64)
    lo1455 = np.full((T, S), np.nan, dtype=np.float64)
    px1455 = np.full((T, S), np.nan, dtype=np.float64)
    df1455_f = df1455.filter(pl.col("date").is_in(dates) & pl.col("symbol").is_in(symbols))
    di = df1455_f["date"].replace_strict(d2i).to_numpy().astype(np.int32)
    si = df1455_f["symbol"].replace_strict(s2i).to_numpy().astype(np.int32)
    hi1455[di, si] = df1455_f["high_1455"].to_numpy()
    lo1455[di, si] = df1455_f["low_1455"].to_numpy()
    px1455[di, si] = df1455_f["px_1455"].to_numpy()
    del df1455, df1455_f, di, si
    gc.collect()

    fac = D["factor"]
    hi1455_adj = hi1455 * fac
    lo1455_adj = lo1455 * fac
    px1455_adj = px1455 * fac

    # Causal limit-up / limit-down at 14:55 (cannot buy at limit-up, cannot sell at limit-down!)
    lim_up_1455 = np.zeros((T, S), dtype=bool)
    lim_dn_1455 = np.zeros((T, S), dtype=bool)
    for t in range(1, T):
        d = dates[t]
        ref_t = D["prev_close_on_t"][t]
        p_t = px1455[t]
        ratio = np.where(np.isfinite(ref_t) & (ref_t > 0.0) & np.isfinite(p_t), p_t / ref_t - 1.0, 0.0)
        for s in np.flatnonzero(ratio >= 0.045):
            lim = statutory_limit_price(symbols[s], d, float(ref_t[s]), up=True, is_st=bool(D["is_st"][t, s]))
            if lim is not None and abs(float(p_t[s]) - lim) < 0.0051:
                lim_up_1455[t, s] = True
        for s in np.flatnonzero(ratio <= -0.045):
            lim = statutory_limit_price(symbols[s], d, float(ref_t[s]), up=False, is_st=bool(D["is_st"][t, s]))
            if lim is not None and abs(float(p_t[s]) - lim) < 0.0051:
                lim_dn_1455[t, s] = True

    print("[B3] Computing causal 14:55 & EOD bricks...", flush=True)
    bs = compute_1455_brick_and_states(D["hi_adj"], D["lo_adj"], D["cl_adj"], hi1455_adj, lo1455_adj, px1455_adj)

    # Load frozen L1_orig preds for L1 Top 10% (D10) stratification (NEVER L_V1!)
    hpaths = resolve_histx_paths(ROOT)
    l1_top10 = np.zeros((T, S), dtype=bool)
    for pk in ("preds_13_21", "preds_22_24"):
        pdf = (
            pl.read_parquet(hpaths[pk], columns=["symbol", "date", "prediction"])
            .with_columns(pl.col("date").cast(pl.Date))
            .filter(pl.col("date") <= pl.lit(REP_END))
        )
        for (dd,), g in pdf.group_by(["date"], maintain_order=False):
            ti = d2i.get(dd)
            if ti is None:
                continue
            pv = g["prediction"].to_numpy()
            sv = g["symbol"].to_list()
            ok = np.isfinite(pv)
            if ok.sum() < 50:
                continue
            thr = float(np.quantile(pv[ok], 0.90))
            for sym_s, val in zip(sv, pv):
                if np.isfinite(val) and val >= thr:
                    si_ = s2i.get(sym_s)
                    if si_ is not None:
                        l1_top10[ti, si_] = True

    is_bse = np.array([s.endswith(".XBSE") or s.startswith("8") or s.startswith("4") or s.startswith("920") for s in symbols], dtype=bool)

    # Matching features for Control 2c (causal <= 14:55 on day t!)
    log_mcap = np.where(np.isfinite(D["pit_mcap"]) & (D["pit_mcap"] > 0.0), np.log(D["pit_mcap"]), np.nan)
    ret1_1455 = np.where(np.isfinite(D["prev_close_on_t"]) & (D["prev_close_on_t"] > 0.0) & np.isfinite(px1455), px1455 / D["prev_close_on_t"] - 1.0, np.nan)
    ret5_pre = np.full((T, S), np.nan, dtype=np.float64)
    ok_r5 = np.isfinite(D["cl_adj"][:-6]) & np.isfinite(D["cl_adj"][5:-1]) & (D["cl_adj"][:-6] > 0.0)
    ret5_pre[6:][ok_r5] = D["cl_adj"][5:-1][ok_r5] / D["cl_adj"][:-6][ok_r5] - 1.0

    def _run_basis(basis_name: str, is_1455: bool) -> dict[str, Any]:
        print(f"\n[B3] Running swing simulations for basis={basis_name}...", flush=True)
        ev_raw = bs["first_red_1455"] if is_1455 else bs["eod_first_red"]
        bg_2b_raw = bs["bg_2b_1455"] if is_1455 else bs["eod_bg_2b"]
        grn_exit = bs["is_green_1455"] if is_1455 else bs["eod_is_green"]
        px_adj = px1455_adj if is_1455 else D["cl_adj"]
        blk_up = lim_up_1455 if is_1455 else D["open_at_lim_up"]
        blk_dn = lim_dn_1455 if is_1455 else D["open_at_lim_dn"]
        r1_match = ret1_1455 if is_1455 else D["ret1"]

        elig_entry = D["elig_base"] & np.isfinite(px_adj) & (px_adj > 0.0) & (~blk_up)
        ev_mask = ev_raw & elig_entry
        c2b_mask = bg_2b_raw & elig_entry

        def _eval_span(start_d: dt.date, end_d: dt.date, seed_offset: int) -> dict[str, Any]:
            in_span = np.array([start_d <= d <= end_d for d in dates], dtype=bool)
            # Exclude entries on last day (no t+1)
            in_span[-1] = False

            # 1. Events
            ts_ev, ss_ev = np.nonzero(ev_mask & in_span[:, None])
            # 2. Control 2b
            ts_2b, ss_2b = np.nonzero(c2b_mask & in_span[:, None])

            # 3. Control 2c (same-day nearest neighbor for each event)
            ts_2c_list, ss_2c_list = [], []
            for t in np.flatnonzero(in_span):
                e_s = np.flatnonzero(ev_mask[t] & np.isfinite(log_mcap[t]) & np.isfinite(r1_match[t]) & np.isfinite(ret5_pre[t]) & np.isfinite(D["vol20"][t]))
                if len(e_s) == 0:
                    continue
                p_s = np.flatnonzero(elig_entry[t] & (~ev_raw[t]) & np.isfinite(log_mcap[t]) & np.isfinite(r1_match[t]) & np.isfinite(ret5_pre[t]) & np.isfinite(D["vol20"][t]))
                if len(p_s) < 20:
                    continue
                all_i = np.concatenate([e_s, p_s])
                F = np.column_stack([log_mcap[t, all_i], r1_match[t, all_i], ret5_pre[t, all_i], D["vol20"][t, all_i]])
                Z = (F - np.mean(F, axis=0)) / np.maximum(np.std(F, axis=0), 1e-8)
                d2 = np.sum((Z[: len(e_s), None, :] - Z[None, len(e_s) :, :]) ** 2, axis=2)
                nn = np.argmin(d2, axis=1)
                ts_2c_list.append(np.full(len(e_s), t, dtype=np.int32))
                ss_2c_list.append(p_s[nn].astype(np.int32))
            ts_2c = np.concatenate(ts_2c_list) if ts_2c_list else np.array([], dtype=np.int32)
            ss_2c = np.concatenate(ss_2c_list) if ss_2c_list else np.array([], dtype=np.int32)

            # 4. Same-stock random day (same stock, same number of draws as events, regardless of brick state)
            rng = np.random.default_rng(20261211 + seed_offset)
            ts_rnd_list, ss_rnd_list = [], []
            uniq_s, cnt_s = np.unique(ss_ev, return_counts=True)
            span_idx = np.flatnonzero(in_span)
            for s_id, k_n in zip(uniq_s, cnt_s):
                cand_t = span_idx[elig_entry[span_idx, s_id] & (~ev_mask[span_idx, s_id])]
                if len(cand_t) == 0:
                    continue
                pick = rng.choice(cand_t, size=min(int(k_n), len(cand_t)), replace=False)
                ts_rnd_list.append(pick.astype(np.int32))
                ss_rnd_list.append(np.full(len(pick), s_id, dtype=np.int32))
            ts_rnd = np.concatenate(ts_rnd_list) if ts_rnd_list else np.array([], dtype=np.int32)
            ss_rnd = np.concatenate(ss_rnd_list) if ss_rnd_list else np.array([], dtype=np.int32)

            # Simulate all 4 groups with IDENTICAL trailing green-brick exit!
            kw = dict(dates=dates, entry_px_adj=px_adj, exit_px_adj=px_adj, hi_adj=D["hi_adj"], lo_adj=D["lo_adj"], is_green_exit=grn_exit, tradable=D["tradable"], exit_blocked_dn=blk_dn)
            sw_ev = simulate_swing_trades(ts_ev, ss_ev, **kw)
            sw_2b = simulate_swing_trades(ts_2b, ss_2b, **kw)
            sw_2c = simulate_swing_trades(ts_2c, ss_2c, **kw)
            sw_rn = simulate_swing_trades(ts_rnd, ss_rnd, **kw)

            def _bundle(m_ev=None, m_2b=None, m_2c=None, m_rn=None) -> dict[str, Any]:
                return {
                    "event": _summarize_swings(sw_ev, ts_ev, m_ev),
                    "ctrl_2b": _summarize_swings(sw_2b, ts_2b, m_2b),
                    "ctrl_2c": _summarize_swings(sw_2c, ts_2c, m_2c),
                    "ctrl_rand": _summarize_swings(sw_rn, ts_rnd, m_rn),
                    "diff_vs_2b": _paired_diff_by_entry_date(sw_ev, ts_ev, sw_2b, ts_2b, mask_ev=m_ev, mask_ct=m_2b),
                    "diff_vs_2c": _paired_diff_by_entry_date(sw_ev, ts_ev, sw_2c, ts_2c, mask_ev=m_ev, mask_ct=m_2c),
                    "diff_vs_rand": _paired_diff_by_entry_date(sw_ev, ts_ev, sw_rn, ts_rnd, mask_ev=m_ev, mask_ct=m_rn),
                }

            res: dict[str, Any] = {"all": _bundle()}
            # Stratifications: L1 Top 10% (D10) & ex-BSE
            res["L1_top10"] = _bundle(
                l1_top10[ts_ev, ss_ev], l1_top10[ts_2b, ss_2b], l1_top10[ts_2c, ss_2c], l1_top10[ts_rnd, ss_rnd]
            )
            res["ex_BSE"] = _bundle(
                ~is_bse[ss_ev], ~is_bse[ss_2b], ~is_bse[ss_2c], ~is_bse[ss_rnd]
            )
            # Per-year breakdown (Event vs 2b / 2c / Rand expectancy & daily ret)
            per_yr: dict[str, Any] = {}
            yrs_ev = np.array([dates[t].year for t in ts_ev], dtype=np.int32)
            yrs_2b = np.array([dates[t].year for t in ts_2b], dtype=np.int32)
            yrs_2c = np.array([dates[t].year for t in ts_2c], dtype=np.int32)
            yrs_rn = np.array([dates[t].year for t in ts_rnd], dtype=np.int32)
            for yr in range(start_d.year, end_d.year + 1):
                per_yr[str(yr)] = _bundle(yrs_ev == yr, yrs_2b == yr, yrs_2c == yr, yrs_rn == yr)
            res["per_year"] = per_yr
            return res

        return {
            "discovery": _eval_span(DISC_START, DISC_END, 0),
            "replication": _eval_span(REP_START, REP_END, 100),
        }

    res_1455 = _run_basis("14:55", True)
    res_eod = _run_basis("EOD_close", False)

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "max_date_read": "2024-12-31",
        "max_hold_days": MAX_HOLD_DAYS,
        "basis_1455": res_1455,
        "basis_eod_close": res_eod,
    }
    out_js = OUT_DIR / "b3_swing_summary.json"
    out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_report(payload)

    # Log B-family 2nd look (post-hoc descriptive)
    d14 = res_1455["discovery"]["all"]
    r14 = res_1455["replication"]["all"]
    look = {
        "trial_family": "l7_patterns",
        "scope": "e070_amendment_b3_swing_posthoc_descriptive",
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "exp_id": "E070",
        "idea_id": "I088-1",
        "b_family_look_number": 2,
        "post_hoc_descriptive": True,
        "disc_1455_ev_exp_bp": d14["event"]["expectancy_bp"],
        "disc_1455_diff_2b_bp": d14["diff_vs_2b"]["diff_expectancy_bp"],
        "disc_1455_diff_2c_bp": d14["diff_vs_2c"]["diff_expectancy_bp"],
        "disc_1455_diff_rand_bp": d14["diff_vs_rand"]["diff_expectancy_bp"],
        "rep_1455_ev_exp_bp": r14["event"]["expectancy_bp"],
        "rep_1455_diff_2b_bp": r14["diff_vs_2b"]["diff_expectancy_bp"],
        "rep_1455_diff_2c_bp": r14["diff_vs_2c"]["diff_expectancy_bp"],
        "rep_1455_diff_rand_bp": r14["diff_vs_rand"]["diff_expectancy_bp"],
        "report": "research_reframe/l7/patterns/results/REPORT_B3_SWING.md",
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(look, ensure_ascii=False) + "\n")
    print(f"Saved {out_js} & logged B-family look #2 (post-hoc descriptive) to {ATTEMPTS_PATH}", flush=True)


def _write_report(payload: dict[str, Any]) -> None:
    b14 = payload["basis_1455"]
    beod = payload["basis_eod_close"]
    lines: list[str] = []
    a = lines.append
    a("# E070 Amendment B3 — First Red Brick Swing Report (`14:55` Entry → First Green Brick `14:55` Exit)")
    a("")
    a(f"**Date:** {payload['timestamp']}  ")
    a("**Spec:** [L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md](file:///d:/quant/research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md) §4 (Post-hoc descriptive analysis; B-family look #2; does not alter B1/B2 verdicts).  ")
    a("**Rules:** Strictly `<= 2024-12-31`, T+1 (`x >= t+1`), max hold `60` trading days, user fees deducted, official PIT ST; **identical** 14:55 green-brick exit applied to Event AND all 3 controls (`2b`, `2c`, `Same-Stock Random Day`).  ")
    a("**Artifact:** [b3_swing_summary.json](file:///d:/quant/research_reframe/l7/patterns/results/b3_swing_summary.json)")
    a("")
    a("---")
    a("")
    a("## 1. Main Table — `14:55` Basis: Event vs 3 Controls × `{Discovery 2013-04..21, Replication 2022–24}`")
    a("")
    a("| Span | Group | `n` | Win Rate | Actual P/L Ratio | `MFE ÷ |MAE|` | **Expectancy (bp)** | **Daily Avg Ret (bp/d)** | Avg Hold (d) | Forced 60d % |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sk, slbl in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
        blk = b14[sk]["all"]
        for gk, glbl in (("event", "**Event (First Red)**"), ("ctrl_2b", "Ctrl 2b (≥2G Stay G)"), ("ctrl_2c", "Ctrl 2c (Matched)"), ("ctrl_rand", "Ctrl Random-Day")):
            g = blk[gk]
            a(
                f"| {slbl} | {glbl} | {g['n']:,} | `{g['win_rate_pct']:.2f}%` | `{g['pl_ratio']:.3f}` | "
                f"`{g['mfe_mae_ratio']:.3f}` (`+{g['mfe_pct']:.2f}% / {g['mae_pct']:.2f}%`) | "
                f"**`{g['expectancy_bp']:+.2f}`** | **`{g['daily_ret_bp']:+.2f}`** | `{g['avg_hold_days']:.2f}` | `{g['forced60_pct']:.2f}%` |"
            )

    a("")
    a("### 1.1 Entry-Date Paired Differences (Event − Control, `14:55` Basis)")
    a("")
    a("| Span | Contrast | `n_days` | **Δ Expectancy (bp)** | SE (HAC10) | `t_HAC10` (`t_date`) | `p_pos` | **Δ Daily Ret (bp/d)** | `t_HAC10` |")
    a("|---|---|---:|---:|---:|---|---:|---:|---:|")
    for sk, slbl in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
        blk = b14[sk]["all"]
        for dk, dlbl in (("diff_vs_2b", "Event − 2b"), ("diff_vs_2c", "Event − 2c"), ("diff_vs_rand", "Event − Random-Day")):
            d = blk[dk]
            a(
                f"| {slbl} | **{dlbl}** | {d['n_days']} | **`{d['diff_expectancy_bp']:+.2f}`** | `{d['se_hac10_bp']:.2f}` | "
                f"`{d['t_hac10']:.2f}` (`{d['t_entry_date']:.2f}`) | `{d['p_pos_hac10']:.4f}` | "
                f"**`{d['diff_daily_ret_bp']:+.2f}`** | `{d['dr_t_hac10']:.2f}` |"
            )

    a("")
    a("### 1.2 EOD-Close Basis Reference (`t` Close Entry → First Green Brick `x` Close Exit)")
    a("")
    a("| Span | Group | `n` | Win Rate | Actual P/L Ratio | `MFE ÷ |MAE|` | Expectancy (bp) | Daily Avg Ret (bp/d) | Avg Hold (d) |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for sk, slbl in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
        blk = beod[sk]["all"]
        for gk, glbl in (("event", "**Event (EOD)**"), ("ctrl_2b", "Ctrl 2b (EOD)"), ("ctrl_2c", "Ctrl 2c (EOD)"), ("ctrl_rand", "Ctrl Random (EOD)")):
            g = blk[gk]
            a(
                f"| {slbl} | {glbl} | {g['n']:,} | `{g['win_rate_pct']:.2f}%` | `{g['pl_ratio']:.3f}` | "
                f"`{g['mfe_mae_ratio']:.3f}` | `{g['expectancy_bp']:+.2f}` | `{g['daily_ret_bp']:+.2f}` | `{g['avg_hold_days']:.2f}` |"
            )

    a("")
    a("---")
    a("")
    a("## 2. Per-Year Breakdown (`14:55` Basis, Expectancy in bp)")
    a("")
    a("| Year | Event `n` | Event Exp | Event P/L | `MFE/|MAE|` | `Δ vs 2b` (bp) | `Δ vs 2c` (bp) | `Δ vs Rand` (bp) | Event Daily (bp/d) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sk in ("discovery", "replication"):
        for yr, yd in b14[sk]["per_year"].items():
            ev = yd["event"]
            if "error" in ev:
                continue
            d2b = yd["diff_vs_2b"].get("diff_expectancy_bp", float("nan"))
            d2c = yd["diff_vs_2c"].get("diff_expectancy_bp", float("nan"))
            drn = yd["diff_vs_rand"].get("diff_expectancy_bp", float("nan"))
            a(
                f"| {yr} | {ev['n']:,} | `{ev['expectancy_bp']:+.1f}` | `{ev['pl_ratio']:.2f}` | `{ev['mfe_mae_ratio']:.2f}` | "
                f"`{d2b:+.1f}` | `{d2c:+.1f}` | `{drn:+.1f}` | `{ev['daily_ret_bp']:+.1f}` |"
            )

    a("")
    a("---")
    a("")
    a("## 3. Stratifications (`14:55` Basis, Descriptive Only): `L1_orig` Top 10% (D10) & `ex-BSE`")
    a("")
    for strat_key, strat_lbl in (("L1_top10", "L1_orig Top 10% (D10)"), ("ex_BSE", "ex-BSE")):
        a(f"### 3.{1 if strat_key == 'L1_top10' else 2} {strat_lbl}")
        a("")
        a("| Span | Group | `n` | Win Rate | P/L Ratio | `MFE/|MAE|` | Expectancy (bp) | Daily Ret (bp/d) | Avg Hold (d) | `Δ Exp vs Group` (bp, `t_HAC10`) |")
        a("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for sk, slbl in (("discovery", "Disc"), ("replication", "Rep 22–24")):
            blk = b14[sk][strat_key]
            for gk, glbl, dk in (
                ("event", "**Event**", None),
                ("ctrl_2b", "Ctrl 2b", "diff_vs_2b"),
                ("ctrl_2c", "Ctrl 2c", "diff_vs_2c"),
                ("ctrl_rand", "Ctrl Random", "diff_vs_rand"),
            ):
                g = blk[gk]
                if "error" in g:
                    continue
                dstr = "—"
                if dk is not None and "error" not in blk[dk]:
                    dd = blk[dk]
                    dstr = f"`{dd['diff_expectancy_bp']:+.1f}` (`t={dd['t_hac10']:.2f}`)"
                a(
                    f"| {slbl} | {glbl} | {g['n']:,} | `{g['win_rate_pct']:.1f}%` | `{g['pl_ratio']:.3f}` | "
                    f"`{g['mfe_mae_ratio']:.3f}` | `{g['expectancy_bp']:+.1f}` | `{g['daily_ret_bp']:+.1f}` | "
                    f"`{g['avg_hold_days']:.2f}` | {dstr} |"
                )
        a("")

    out_md = OUT_DIR / "REPORT_B3_SWING.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
