"""E070 Amendment B5 (Descriptive): Stock Personality ("股性") of Past Completed Red-Brick Swings.

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §6 (frozen before viewing B5 results).
- For every eligible first-red-brick (14:55) event on day t, compute 3 features strictly from the stock's
  most recent <= 5 COMPLETED B3 swings (exit_t <= t - 1):
    * L5: mean holding days;
    * R5: mean net swing return;
    * W5: fraction with holding days >= 3.
- Shrinkage: if 1 <= n < 5 completed swings, shrink toward market-wide completed-swing mean as of t - 1
  with weight w = n / (n + 5). Events with n == 0 form a separate `NoHist` group.
- Grouping: yearly-updated terciles (Q1 Low / Q2 Mid / Q3 High), cutpoints computed strictly from events
  through the end of the previous calendar year (and 2013-01..2013-03 warm-up for 2013-04..2013-12).
- Outcomes (all vs same-day 2c matched stock, entry-date clustered SE):
    * Swing expectancy (14:55 entry -> first green brick 14:55 exit, T+1, 60d cap, user fees)
    * Swing daily average return (r_net / hold_days)
    * 5-day excess return (t+1 open -> t+6 open)
- Reporting: monotonicity, High - Low (Q3 - Q1), per-year direction, Discovery (2013-04..2021-12) vs
  Replication (2022-24), plus subsets inside B4 State (Acc & Non-Downtrend) and L1_orig Top 10% (D10).
- Descriptive only (no Holm decision). Logs B-family 4th look in `research_reframe/research_log/attempts.jsonl`.
- Strictly <= 2024-12-31, single process, <= 12 threads, <= 12 GB RAM.
"""
from __future__ import annotations

from collections import deque
import datetime as dt
import gc
import json
import os
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.exec_v2 import statutory_limit_price
from research_reframe.common.paths import quant_root
from research_reframe.common.stats import clustered_se_mean
from research_reframe.l7.histx.data_histx import resolve_histx_paths
from research_reframe.l7.patterns.run_patterns import _load_daily_matrices
from research_reframe.l7.patterns.study_b3_swing import (
    ATTEMPTS_PATH,
    DISC_END,
    DISC_START,
    OUT_DIR,
    REP_END,
    REP_START,
    compute_1455_brick_and_states,
    load_or_build_1455_table,
    simulate_swing_trades,
)
from research_reframe.l7.patterns.study_b4_state import (
    clustered_diff_two_sample,
    compute_b4_states_2d,
)

ROOT = quant_root()


# ---------------------------------------------------------------------------
# 1. Strictly Causal Stock Personality Features (exit_t <= t - 1 ONLY)
# ---------------------------------------------------------------------------

def compute_b5_personality_features(
    ts_ev: np.ndarray,
    ss_ev: np.ndarray,
    hold_days: np.ndarray,
    r_net: np.ndarray,
    T: int,
    S: int,
) -> dict[str, np.ndarray]:
    """O(N) strictly causal sweep computing (L5, R5, W5, n_hist) for each event i at (ts_ev[i], ss_ev[i]).

    Guarantee: a past swing j enters stock s's history AND the market-wide expanding prior ONLY AFTER
    its exit day `ex_t[j] = ts_ev[j] + int(round(hold_days[j])) <= t - 1`.
    """
    N = len(ts_ev)
    l5 = np.full(N, np.nan, dtype=np.float64)
    r5 = np.full(N, np.nan, dtype=np.float64)
    w5 = np.full(N, np.nan, dtype=np.float64)
    n_hist = np.zeros(N, dtype=np.int32)

    # Group event indices by entry day t and by exit day ex_t
    by_entry: list[list[int]] = [[] for _ in range(T)]
    by_exit: list[list[int]] = [[] for _ in range(T)]
    for idx in range(N):
        t = int(ts_ev[idx])
        if 0 <= t < T:
            by_entry[t].append(idx)
        hd = hold_days[idx]
        rn = r_net[idx]
        if np.isfinite(hd) and np.isfinite(rn) and hd > 0.0:
            ex_t = t + int(round(float(hd)))
            if 0 <= ex_t < T:
                by_exit[ex_t].append(idx)

    # Per-stock deque of most recent 5 completed swings: (hold_days, r_net, ge3_flag)
    stock_deq: list[deque[tuple[float, float, float]]] = [deque(maxlen=5) for _ in range(S)]
    stock_cnt = np.zeros(S, dtype=np.int32)

    mkt_n = 0
    mkt_sum_l = 0.0
    mkt_sum_r = 0.0
    mkt_sum_w = 0.0

    for t in range(T):
        # Step 1: Release swings whose exit_t == t - 1 (strictly <= t - 1!)
        if t - 1 >= 0:
            for j in by_exit[t - 1]:
                s = int(ss_ev[j])
                hd = float(hold_days[j])
                rn = float(r_net[j])
                ge3 = 1.0 if hd >= 3.0 else 0.0
                stock_deq[s].append((hd, rn, ge3))
                stock_cnt[s] += 1
                mkt_n += 1
                mkt_sum_l += hd
                mkt_sum_r += rn
                mkt_sum_w += ge3

        # Step 2: Score all events entering on day t
        evs_t = by_entry[t]
        if not evs_t:
            continue
        mu_l = (mkt_sum_l / mkt_n) if mkt_n > 0 else np.nan
        mu_r = (mkt_sum_r / mkt_n) if mkt_n > 0 else np.nan
        mu_w = (mkt_sum_w / mkt_n) if mkt_n > 0 else np.nan

        for i in evs_t:
            s = int(ss_ev[i])
            n_s = int(stock_cnt[s])
            n_hist[i] = n_s
            if n_s == 0:
                continue
            dq = stock_deq[s]
            k = len(dq)  # min(n_s, 5)
            raw_l = sum(x[0] for x in dq) / k
            raw_r = sum(x[1] for x in dq) / k
            raw_w = sum(x[2] for x in dq) / k
            if n_s >= 5:
                l5[i] = raw_l
                r5[i] = raw_r
                w5[i] = raw_w
            else:
                w_sh = n_s / float(n_s + 5)
                l5[i] = w_sh * raw_l + (1.0 - w_sh) * mu_l
                r5[i] = w_sh * raw_r + (1.0 - w_sh) * mu_r
                w5[i] = w_sh * raw_w + (1.0 - w_sh) * mu_w

    return {"L5": l5, "R5": r5, "W5": w5, "n_hist": n_hist}


def assign_causal_yearly_terciles(
    vals: np.ndarray,
    n_hist: np.ndarray,
    ev_dates: list[dt.date],
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Assign each event to 0=NoHist, 1=Q1(Low), 2=Q2(Mid), 3=Q3(High) using strictly causal cutpoints.

    - For events in 2013-04..2013-12: cutpoints use warm-up events in 2013-01..2013-03 (<= 2013-03-31).
    - For events in calendar year Y >= 2014: cutpoints use all n_hist >= 1 events with year <= Y - 1.
    """
    N = len(vals)
    grp = np.zeros(N, dtype=np.int8)  # 0 = NoHist / unassigned
    yrs = np.array([d.year for d in ev_dates], dtype=np.int32)
    is_warmup_2013q1 = np.array([d < DISC_START for d in ev_dates], dtype=bool)
    has_h = (n_hist >= 1) & np.isfinite(vals)
    cutpoints: dict[str, list[float]] = {}

    for yr in sorted(set(yrs.tolist())):
        if yr == 2013:
            ref_mask = has_h & is_warmup_2013q1
            tgt_mask = has_h & (yrs == 2013) & (~is_warmup_2013q1)
        else:
            ref_mask = has_h & (yrs <= yr - 1)
            tgt_mask = has_h & (yrs == yr)
        if int(ref_mask.sum()) < 30 or int(tgt_mask.sum()) == 0:
            continue
        q33, q67 = np.quantile(vals[ref_mask], [1.0 / 3.0, 2.0 / 3.0]).tolist()
        cutpoints[str(yr)] = [round(float(q33), 5), round(float(q67), 5)]
        v_t = vals[tgt_mask]
        g_t = np.full(len(v_t), 2, dtype=np.int8)
        g_t[v_t <= q33] = 1
        if q67 > q33:
            g_t[v_t > q67] = 3
        else:
            g_t[v_t > q67] = 3
        grp[tgt_mask] = g_t

    return grp, cutpoints


# ---------------------------------------------------------------------------
# 2. Entry-Date Clustered Summary Helpers
# ---------------------------------------------------------------------------

def _clustered_paired_summary(diff: np.ndarray, ev_ts: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    ok = mask & np.isfinite(diff)
    n = int(ok.sum())
    if n < 10:
        return {"n": n, "error": "too_few_obs"}
    cl = clustered_se_mean(diff[ok], ev_ts[ok])
    m = float(cl["mean"])
    se = float(cl["se"])
    t_v = m / se if (np.isfinite(se) and se > 1e-12) else 0.0
    G = int(cl.get("n_clusters", len(np.unique(ev_ts[ok]))))
    p_two = float(2.0 * sp_stats.t.sf(abs(t_v), df=max(G - 1, 1)))
    return {
        "n": n,
        "n_clusters": G,
        "diff_bp": round(m * 10000.0, 2),
        "se_cl_bp": round(se * 10000.0, 2),
        "t_cl": round(t_v, 3),
        "p_two_cl": round(p_two, 5),
    }


def _check_monotonicity(q1: float, q2: float, q3: float) -> str:
    if not (np.isfinite(q1) and np.isfinite(q2) and np.isfinite(q3)):
        return "NA"
    if q1 < q2 < q3:
        return "MONO_UP (Q1<Q2<Q3)"
    if q1 > q2 > q3:
        return "MONO_DN (Q1>Q2>Q3)"
    return "NON_MONO"


# ---------------------------------------------------------------------------
# 3. Main B5 Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D = _load_daily_matrices()
    df1455 = load_or_build_1455_table()

    dates: list[dt.date] = D["dates"]
    symbols: list[str] = D["symbols"]
    d2i, s2i = D["d2i"], D["s2i"]
    T, S = D["close"].shape

    # Map cached 14:55 OHLC onto (T, S)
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

    # Causal 14:55 limit-up / limit-down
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

    print("[B5] Computing causal 14:55 bricks & B4 states...", flush=True)
    bs = compute_1455_brick_and_states(D["hi_adj"], D["lo_adj"], D["cl_adj"], hi1455_adj, lo1455_adj, px1455_adj)
    st_b4 = compute_b4_states_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"], D["amount"])

    # Frozen L1_orig Top 10% (D10) mask (NEVER L_V1!)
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

    # Matching features for Control 2c (strictly causal <= 14:55 on day t, identical to B3)
    log_mcap = np.where(np.isfinite(D["pit_mcap"]) & (D["pit_mcap"] > 0.0), np.log(D["pit_mcap"]), np.nan)
    ret1_1455 = np.where(
        np.isfinite(D["prev_close_on_t"]) & (D["prev_close_on_t"] > 0.0) & np.isfinite(px1455),
        px1455 / D["prev_close_on_t"] - 1.0,
        np.nan,
    )
    ret5_pre = np.full((T, S), np.nan, dtype=np.float64)
    ok_r5 = np.isfinite(D["cl_adj"][:-6]) & np.isfinite(D["cl_adj"][5:-1]) & (D["cl_adj"][:-6] > 0.0)
    ret5_pre[6:][ok_r5] = D["cl_adj"][5:-1][ok_r5] / D["cl_adj"][:-6][ok_r5] - 1.0

    elig_entry = D["elig_base"] & np.isfinite(px1455_adj) & (px1455_adj > 0.0) & (~lim_up_1455)
    ev_mask = bs["first_red_1455"] & elig_entry

    # Extract ALL eligible first-red-brick 14:55 events across 2013-01..2024-12 (excluding last day)
    in_full = np.array([dt.date(2013, 1, 1) <= d <= REP_END for d in dates], dtype=bool)
    in_full[-1] = False
    ts_ev, ss_ev = np.nonzero(ev_mask & in_full[:, None])
    ts_ev = ts_ev.astype(np.int32)
    ss_ev = ss_ev.astype(np.int32)
    N = len(ts_ev)
    ev_dates = [dates[int(t)] for t in ts_ev]
    print(f"[B5] Total eligible 14:55 first-red-brick events (2013-01..2024-12): {N:,}", flush=True)

    # Simulate B3 swings for ALL events
    print("[B5] Simulating B3 swings for all events...", flush=True)
    sw_ev = simulate_swing_trades(
        ts_ev, ss_ev,
        dates=dates,
        entry_px_adj=px1455_adj,
        exit_px_adj=px1455_adj,
        hi_adj=D["hi_adj"],
        lo_adj=D["lo_adj"],
        is_green_exit=bs["is_green_1455"],
        tradable=D["tradable"],
        exit_blocked_dn=lim_dn_1455,
    )

    # Compute strictly causal B5 personality features (exit_t <= t - 1)
    print("[B5] Computing strictly causal L5, R5, W5 (exit_t <= t-1)...", flush=True)
    feat = compute_b5_personality_features(ts_ev, ss_ev, sw_ev["hold_days"], sw_ev["r_net"], T, S)

    # Assign causal yearly-updated terciles for L5, R5, W5
    terciles: dict[str, np.ndarray] = {}
    cutpoints: dict[str, dict[str, list[float]]] = {}
    for fk in ("L5", "R5", "W5"):
        terciles[fk], cutpoints[fk] = assign_causal_yearly_terciles(feat[fk], feat["n_hist"], ev_dates)

    # Exact 1-to-1 same-day Control 2c match for every event in 2013-04..2024-12
    print("[B5] Matching 1-to-1 same-day 2c controls...", flush=True)
    match_s = np.full(N, -1, dtype=np.int32)
    # Build index of events per day t (for t >= DISC_START)
    ev_idx_by_t: dict[int, list[int]] = {}
    for i in range(N):
        if ev_dates[i] >= DISC_START:
            ev_idx_by_t.setdefault(int(ts_ev[i]), []).append(i)

    for t, idxs in ev_idx_by_t.items():
        idxs_arr = np.array(idxs, dtype=np.int32)
        e_s = ss_ev[idxs_arr]
        ok_e = np.isfinite(log_mcap[t, e_s]) & np.isfinite(ret1_1455[t, e_s]) & np.isfinite(ret5_pre[t, e_s]) & np.isfinite(D["vol20"][t, e_s])
        if not np.any(ok_e):
            continue
        idxs_ok = idxs_arr[ok_e]
        e_s_ok = e_s[ok_e]
        p_s = np.flatnonzero(
            elig_entry[t]
            & (~bs["first_red_1455"][t])
            & np.isfinite(log_mcap[t])
            & np.isfinite(ret1_1455[t])
            & np.isfinite(ret5_pre[t])
            & np.isfinite(D["vol20"][t])
        )
        if len(p_s) < 20:
            continue
        all_i = np.concatenate([e_s_ok, p_s])
        F = np.column_stack([log_mcap[t, all_i], ret1_1455[t, all_i], ret5_pre[t, all_i], D["vol20"][t, all_i]])
        Z = (F - np.mean(F, axis=0)) / np.maximum(np.std(F, axis=0), 1e-8)
        d2 = np.sum((Z[: len(e_s_ok), None, :] - Z[None, len(e_s_ok) :, :]) ** 2, axis=2)
        nn = np.argmin(d2, axis=1)
        match_s[idxs_ok] = p_s[nn].astype(np.int32)

    has_2c = match_s >= 0
    print(f"[B5] Matched {int(has_2c.sum()):,} / {sum(len(v) for v in ev_idx_by_t.values()):,} events to 2c; simulating 2c swings...", flush=True)
    sw_2c_sub = simulate_swing_trades(
        ts_ev[has_2c], match_s[has_2c],
        dates=dates,
        entry_px_adj=px1455_adj,
        exit_px_adj=px1455_adj,
        hi_adj=D["hi_adj"],
        lo_adj=D["lo_adj"],
        is_green_exit=bs["is_green_1455"],
        tradable=D["tradable"],
        exit_blocked_dn=lim_dn_1455,
    )

    # Align outcomes onto full length-N arrays
    r_ev = sw_ev["r_net"]
    hd_ev = sw_ev["hold_days"]
    dr_ev = r_ev / np.where(hd_ev > 0.0, hd_ev, np.nan)

    r_2c = np.full(N, np.nan, dtype=np.float64)
    hd_2c = np.full(N, np.nan, dtype=np.float64)
    r_2c[has_2c] = sw_2c_sub["r_net"]
    hd_2c[has_2c] = sw_2c_sub["hold_days"]
    dr_2c = r_2c / np.where(hd_2c > 0.0, hd_2c, np.nan)

    diff_sw_exp = r_ev - r_2c
    diff_sw_dr = dr_ev - dr_2c

    # 5-day excess (t+1 open -> t+6 open), both ev and 2c must be non-limit-up at t+1 open
    f5_ev = np.where(~D["next_open_lim_up"][ts_ev, ss_ev], D["fwd5_o2o_exc"][ts_ev, ss_ev], np.nan)
    f5_2c = np.full(N, np.nan, dtype=np.float64)
    idx_2c = np.flatnonzero(has_2c)
    f5_2c[idx_2c] = np.where(
        ~D["next_open_lim_up"][ts_ev[idx_2c], match_s[idx_2c]],
        D["fwd5_o2o_exc"][ts_ev[idx_2c], match_s[idx_2c]],
        np.nan,
    )
    diff_5d = f5_ev - f5_2c

    # Subset masks on events
    in_disc = np.array([DISC_START <= d <= DISC_END for d in ev_dates], dtype=bool)
    in_rep = np.array([REP_START <= d <= REP_END for d in ev_dates], dtype=bool)
    in_b4 = st_b4["state_b4"][ts_ev, ss_ev]
    in_l1 = l1_top10[ts_ev, ss_ev]

    subsets = {
        "all": np.ones(N, dtype=bool),
        "b4_state": in_b4,
        "l1_top10": in_l1,
    }
    spans = {
        "discovery": in_disc,
        "replication": in_rep,
    }

    def _eval_feature(fk: str, span_mask: np.ndarray, sub_mask: np.ndarray) -> dict[str, Any]:
        g = terciles[fk]
        base = span_mask & sub_mask & has_2c
        bins: dict[str, Any] = {}
        for gid, glbl in ((0, "NoHist"), (1, "Q1_Low"), (2, "Q2_Mid"), (3, "Q3_High")):
            m = base & (g == gid)
            ok_r = m & np.isfinite(r_ev) & np.isfinite(hd_ev)
            bins[glbl] = {
                "n": int(ok_r.sum()),
                "raw_ev_exp_bp": round(float(np.mean(r_ev[ok_r])) * 10000.0, 2) if ok_r.sum() >= 10 else None,
                "raw_ev_hold_d": round(float(np.mean(hd_ev[ok_r])), 2) if ok_r.sum() >= 10 else None,
                "raw_ev_ge3_pct": round(float(np.mean(hd_ev[ok_r] >= 3.0)) * 100.0, 1) if ok_r.sum() >= 10 else None,
                "diff_sw_exp": _clustered_paired_summary(diff_sw_exp, ts_ev, m),
                "diff_sw_dr": _clustered_paired_summary(diff_sw_dr, ts_ev, m),
                "diff_5d": _clustered_paired_summary(diff_5d, ts_ev, m),
            }

        # High minus Low (Q3 - Q1) on (Event - 2c), clustered by entry date
        m3 = base & (g == 3)
        m1 = base & (g == 1)
        hml = {
            "sw_exp": clustered_diff_two_sample(diff_sw_exp[m3], ts_ev[m3], diff_sw_exp[m1], ts_ev[m1], dates=dates),
            "sw_dr": clustered_diff_two_sample(diff_sw_dr[m3], ts_ev[m3], diff_sw_dr[m1], ts_ev[m1], dates=dates),
            "fwd5": clustered_diff_two_sample(diff_5d[m3], ts_ev[m3], diff_5d[m1], ts_ev[m1], dates=dates, hac_lag=5),
        }
        mono = {
            "sw_exp": _check_monotonicity(
                bins["Q1_Low"]["diff_sw_exp"].get("diff_bp", float("nan")),
                bins["Q2_Mid"]["diff_sw_exp"].get("diff_bp", float("nan")),
                bins["Q3_High"]["diff_sw_exp"].get("diff_bp", float("nan")),
            ),
            "sw_dr": _check_monotonicity(
                bins["Q1_Low"]["diff_sw_dr"].get("diff_bp", float("nan")),
                bins["Q2_Mid"]["diff_sw_dr"].get("diff_bp", float("nan")),
                bins["Q3_High"]["diff_sw_dr"].get("diff_bp", float("nan")),
            ),
            "fwd5": _check_monotonicity(
                bins["Q1_Low"]["diff_5d"].get("diff_bp", float("nan")),
                bins["Q2_Mid"]["diff_5d"].get("diff_bp", float("nan")),
                bins["Q3_High"]["diff_5d"].get("diff_bp", float("nan")),
            ),
        }
        return {"bins": bins, "Q3_minus_Q1": hml, "monotonicity": mono}

    results: dict[str, Any] = {
        "meta": {
            "spec": "L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md §6 (Amendment B5)",
            "disc_span": f"{DISC_START}..{DISC_END}",
            "rep_span": f"{REP_START}..{REP_END}",
            "descriptive_only": True,
            "b_family_look_number": 4,
            "cutpoints_by_year": cutpoints,
        },
        "features": {},
    }

    for fk in ("L5", "R5", "W5"):
        print(f"[B5] Evaluating feature {fk} across spans & subsets...", flush=True)
        results["features"][fk] = {}
        for sub_k, sub_m in subsets.items():
            results["features"][fk][sub_k] = {}
            for sp_k, sp_m in spans.items():
                results["features"][fk][sub_k][sp_k] = _eval_feature(fk, sp_m, sub_m)

    # Save JSON
    out_js = OUT_DIR / "b5_personality_summary.json"
    out_js.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[B5] Saved {out_js}", flush=True)

    # Log B-family 4th look in attempts.jsonl (idempotent)
    def _hml_bp(fk: str, sp: str, met: str) -> Any:
        return results["features"][fk]["all"][sp]["Q3_minus_Q1"][met].get("diff_bp")

    log_entry = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment_id": "E070_B5",
        "family": "E070_PATTERN_EVENTS_B",
        "look_number": 4,
        "look_type": "descriptive_user_hypothesis_fourth_B_look",
        "window": f"{DISC_START}..{DISC_END} (+ {REP_START}..{REP_END})",
        "L5_disc_Q3mQ1_sw_exp_bp": _hml_bp("L5", "discovery", "sw_exp"),
        "L5_rep_Q3mQ1_sw_exp_bp": _hml_bp("L5", "replication", "sw_exp"),
        "R5_disc_Q3mQ1_sw_exp_bp": _hml_bp("R5", "discovery", "sw_exp"),
        "R5_rep_Q3mQ1_sw_exp_bp": _hml_bp("R5", "replication", "sw_exp"),
        "W5_disc_Q3mQ1_sw_exp_bp": _hml_bp("W5", "discovery", "sw_exp"),
        "W5_rep_Q3mQ1_sw_exp_bp": _hml_bp("W5", "replication", "sw_exp"),
        "note": "E070 Amendment B5 (§6): Stock personality (L5, R5, W5 from completed swings exit_t <= t-1) vs 2c. Descriptive only; 4th look for B-family.",
    }
    # Honest append (no dedup, L8 2026-12-11): set env QUANT_ATTEMPT_KIND=replay for identical engineering re-runs.
    from research_reframe.common.logging import append_attempt_record

    rec_logged = append_attempt_record(log_entry, path=ATTEMPTS_PATH)
    print(f"({rec_logged['kind']}) [B5] Logged B-family look #4 to {ATTEMPTS_PATH}", flush=True)

    _write_report(results)


def _fmt_cell(d: dict[str, Any]) -> str:
    if not d or "error" in d:
        return f"— (`n={d.get('n', d.get('n_ev', 0))}`)"
    return f"`{d['diff_bp']:+.1f}` (`t={d['t_cl']:.2f}`)"


def _write_report(R: dict[str, Any]) -> None:
    lines: list[str] = []
    a = lines.append

    a("# E070 Amendment B5: Stock Personality (\"股性\") — `L5`, `R5`, `W5` (`REPORT_B5_PERSONALITY.md`)")
    a("")
    a("- **Spec:** `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §6 (frozen before viewing results; **descriptive only**, no Holm decision)")
    a("- **Data Window:** Discovery `2013-04-01..2021-12-31` + Replication `2022-01-04..2024-12-31` (strictly `<= 2024-12-31`; `2013-01..2013-03` warm-up for `2013` initial cutpoints)")
    a("- **Look Ledger:** B-family **4th look** (`E070_B5` logged in `research_reframe/research_log/attempts.jsonl`)")
    a("- **Features (strictly completed swings `exit_t <= t-1`, last `<= 5` swings; shrunk by `n/(n+5)` toward market mean as of `t-1` when `1 <= n < 5`; `n = 0` separate `NoHist` group):**")
    a("  - `L5`: mean holding days; `R5`: mean net swing return; `W5`: fraction with holding days `>= 3`.")
    a("- **Benchmark:** 1-to-1 same-day matched stock (`2c` on `log_mcap, ret1_1455, ret5_pre, vol20`), entry-date clustered SE.")
    a("- **Decision Bar (§6):** Enter V1.1 candidate features **only** if both Discovery and `2022–24` are same-sign AND monotonic across `Q1 → Q2 → Q3`; otherwise record and do not use.")
    a("")
    a("---")
    a("")
    a("## 0. Executive Summary: High − Low (`Q3 − Q1`, Event − `2c`) & Monotonicity (Full Sample)")
    a("")
    a("| Feature | Span | Swing Exp `Q3−Q1` (bp, `t_cl`) | Mono | Swing Daily `Q3−Q1` (bp/d, `t_cl`) | Mono | 5d Excess `Q3−Q1` (bp, `t_cl`) | Mono | Pos Yrs (Exp / Daily / 5d) |")
    a("|---|---|---|---|---|---|---|---|---|")
    for fk in ("L5", "R5", "W5"):
        for sp_k, sp_l in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
            blk = R["features"][fk]["all"][sp_k]
            h = blk["Q3_minus_Q1"]
            m = blk["monotonicity"]
            py = f"`{h['sw_exp'].get('pos_years',0)}/{h['sw_exp'].get('total_years',0)}` / `{h['sw_dr'].get('pos_years',0)}/{h['sw_dr'].get('total_years',0)}` / `{h['fwd5'].get('pos_years',0)}/{h['fwd5'].get('total_years',0)}`"
            a(
                f"| **{fk}** | {sp_l} | {_fmt_cell(h['sw_exp'])} | `{m['sw_exp']}` | "
                f"{_fmt_cell(h['sw_dr'])} | `{m['sw_dr']}` | {_fmt_cell(h['fwd5'])} | `{m['fwd5']}` | {py} |"
            )

    a("")
    a("---")
    a("")
    a("## 1. Tercile Profiles (`NoHist`, `Q1 Low`, `Q2 Mid`, `Q3 High`) — Full Sample")
    a("")
    for fk, fdesc in (
        ("L5", "L5 (Mean Holding Days of Past ≤5 Completed Swings)"),
        ("R5", "R5 (Mean Net Return of Past ≤5 Completed Swings)"),
        ("W5", "W5 (Fraction of Past ≤5 Completed Swings Holding ≥3 Days)"),
    ):
        a(f"### 1.{1 if fk=='L5' else (2 if fk=='R5' else 3)} {fdesc}")
        a("")
        a("| Span | Group | `n` | Event Raw Exp (bp) | Avg Hold (d) | `Hold>=3d` % | `Δ` Swing Exp vs `2c` (bp, `t`) | `Δ` Daily Ret vs `2c` (bp/d, `t`) | `Δ` 5d Exc vs `2c` (bp, `t`) |")
        a("|---|---|---:|---:|---:|---:|---|---|---|")
        for sp_k, sp_l in (("discovery", "Disc"), ("replication", "Rep 22–24")):
            blk = R["features"][fk]["all"][sp_k]
            for glbl in ("NoHist", "Q1_Low", "Q2_Mid", "Q3_High"):
                b = blk["bins"][glbl]
                re_s = f"`{b['raw_ev_exp_bp']:+.1f}`" if b["raw_ev_exp_bp"] is not None else "—"
                hd_s = f"`{b['raw_ev_hold_d']:.2f}`" if b["raw_ev_hold_d"] is not None else "—"
                g3_s = f"`{b['raw_ev_ge3_pct']:.1f}%`" if b["raw_ev_ge3_pct"] is not None else "—"
                a(
                    f"| {sp_l} | `{glbl}` | {b['n']:,} | {re_s} | {hd_s} | {g3_s} | "
                    f"{_fmt_cell(b['diff_sw_exp'])} | {_fmt_cell(b['diff_sw_dr'])} | {_fmt_cell(b['diff_5d'])} |"
                )
            h = blk["Q3_minus_Q1"]
            a(
                f"| {sp_l} | **`Q3 − Q1`** | — | — | — | — | "
                f"**{_fmt_cell(h['sw_exp'])}** | **{_fmt_cell(h['sw_dr'])}** | **{_fmt_cell(h['fwd5'])}** |"
            )
        a("")

    a("---")
    a("")
    a("## 2. Per-Year `Q3 − Q1` Direction (`2013..2024`, Event − `2c`, bp)")
    a("")
    a("| Year | `L5` Swing Exp | `L5` Daily | `L5` 5d Exc | `R5` Swing Exp | `R5` Daily | `R5` 5d Exc | `W5` Swing Exp | `W5` Daily | `W5` 5d Exc |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_yrs = [str(y) for y in range(2013, 2025)]
    for yr in all_yrs:
        sp_k = "discovery" if int(yr) <= 2021 else "replication"
        row_cells = [yr]
        for fk in ("L5", "R5", "W5"):
            h = R["features"][fk]["all"][sp_k]["Q3_minus_Q1"]
            for mk in ("sw_exp", "sw_dr", "fwd5"):
                yd = h[mk].get("by_year", {}).get(yr)
                row_cells.append(f"`{yd['diff_bp']:+.1f}`" if yd else "—")
        a("| " + " | ".join(row_cells) + " |")

    a("")
    a("---")
    a("")
    a("## 3. Required Subsets: Inside B4 State (`Acc ∧ Non-Downtrend`) & Inside Frozen `L1_orig` Top 10% (D10)")
    a("")
    for sub_k, sub_l in (("b4_state", "3.1 Inside B4 State (`Acc ∧ Non-Downtrend`)"), ("l1_top10", "3.2 Inside Frozen `L1_orig` Top 10% (D10)")):
        a(f"### {sub_l}")
        a("")
        a("| Feature | Span | `n` (`Q1 / Q2 / Q3`) | `Q1` Swing Exp vs `2c` | `Q2` Swing Exp vs `2c` | `Q3` Swing Exp vs `2c` | **`Q3−Q1` Swing Exp** | **`Q3−Q1` Daily** | **`Q3−Q1` 5d Exc** |")
        a("|---|---|---:|---|---|---|---|---|---|")
        for fk in ("L5", "R5", "W5"):
            for sp_k, sp_l in (("discovery", "Disc"), ("replication", "Rep 22–24")):
                blk = R["features"][fk][sub_k][sp_k]
                b1, b2, b3 = blk["bins"]["Q1_Low"], blk["bins"]["Q2_Mid"], blk["bins"]["Q3_High"]
                h = blk["Q3_minus_Q1"]
                a(
                    f"| **{fk}** | {sp_l} | `{b1['n']:,} / {b2['n']:,} / {b3['n']:,}` | "
                    f"{_fmt_cell(b1['diff_sw_exp'])} | {_fmt_cell(b2['diff_sw_exp'])} | {_fmt_cell(b3['diff_sw_exp'])} | "
                    f"**{_fmt_cell(h['sw_exp'])}** | **{_fmt_cell(h['sw_dr'])}** | **{_fmt_cell(h['fwd5'])}** |"
                )
        a("")

    out_md = OUT_DIR / "REPORT_B5_PERSONALITY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[B5] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
