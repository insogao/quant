"""E070 Amendment B6 (Descriptive): Brick Level ("砖值水平") — V0, V1, Cross-Sectional Percentiles & Fixed Buckets.

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §7 (frozen before viewing results).
- Features (all day t, 14:55 basis, zero 14:56-15:00 lookahead):
    * V0: last non-zero EOD brick before turning red (strictly <= t-1);
    * V1: 14:55 brick value on the first-red-brick day t;
    * V0_pct: cross-sectional percentile rank of V0 among all eligible stocks on day t;
    * V1_pct: cross-sectional percentile rank of V1 among all eligible stocks on day t (14:55 basis);
    * brick_height_1455 = V1 - V0 (for the 3x3 V0 x brick_height cross-tab).
- Groupings:
    * Yearly-updated causal terciles (Q1 Low / Q2 Mid / Q3 High), cutpoints from events through end of prev year
      (2013-01..2013-03 warm-up for 2013-04..2013-12);
    * Fixed V0 buckets: [0, 20), [20, 50), [50, 100), >= 100.
- Outcomes (vs 1-to-1 same-day 2c matched stock, entry-date clustered SE):
    * B3 swing expectancy & daily average return (14:55 entry -> first green brick 14:55 exit, T+1, 60d cap, user fees)
    * 5-day excess return (t+1 open -> t+6 open)
- Reporting: Discovery (2013-04..2021-12) vs Replication (2022-24), per-year direction, subsets inside
  B4 State (Acc & Non-Downtrend) and frozen L1_orig Top 10% (D10), plus V0 x brick_height 3x3 cross-tab.
- Descriptive only; logs B-family 5th look (`E070_B6`) in `research_reframe/research_log/attempts.jsonl`.
- Strictly <= 2024-12-31, single process, <= 12 threads, <= 12 GB RAM.
"""
from __future__ import annotations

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
from research_reframe.l7.patterns.study_b5_personality import (
    _check_monotonicity,
    _clustered_paired_summary,
    assign_causal_yearly_terciles,
)

ROOT = quant_root()


# ---------------------------------------------------------------------------
# 1. Causal V0, V1, Cross-Sectional Percentiles & Brick Height (14:55 basis)
# ---------------------------------------------------------------------------

def compute_b6_level_matrices(
    brick_eod: np.ndarray,
    brick_1455: np.ndarray,
    elig_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute (T, S) matrices for V0 (prev_nz_eod <= t-1), V1 (brick_1455), V0_pct, V1_pct, height_1455.

    Causality guarantees:
      - V0 and V0_pct at row t depend ONLY on EOD bricks 0..t-1 (zero day-t info).
      - V1, V1_pct, and height_1455 at row t depend ONLY on EOD 0..t-1 + 14:55 day t (zero 14:56-15:00 info).
    """
    T, S = brick_eod.shape
    v0 = np.full((T, S), np.nan, dtype=np.float64)
    cur_nz = np.full(S, np.nan, dtype=np.float64)
    for t in range(T):
        v0[t] = cur_nz
        b = brick_eod[t]
        pos = np.isfinite(b) & (b > 0.0)
        cur_nz[pos] = b[pos]

    v1 = brick_1455.astype(np.float64, copy=False)
    h1455 = v1 - v0

    v0_pct = np.full((T, S), np.nan, dtype=np.float64)
    v1_pct = np.full((T, S), np.nan, dtype=np.float64)
    for t in range(T):
        m0 = elig_mask[t] & np.isfinite(v0[t])
        n0 = int(m0.sum())
        if n0 >= 20:
            v0_pct[t, m0] = sp_stats.rankdata(v0[t, m0], method="average") / float(n0)
        m1 = elig_mask[t] & np.isfinite(v1[t])
        n1 = int(m1.sum())
        if n1 >= 20:
            v1_pct[t, m1] = sp_stats.rankdata(v1[t, m1], method="average") / float(n1)

    return {
        "V0": v0,
        "V1": v1,
        "V0_pct": v0_pct,
        "V1_pct": v1_pct,
        "height_1455": h1455,
    }


def assign_v0_fixed_buckets(v0_ev: np.ndarray) -> np.ndarray:
    """Assign fixed V0 buckets: 0=[0,20), 1=[20,50), 2=[50,100), 3=[100,+inf), -1=NaN."""
    b = np.full(len(v0_ev), -1, dtype=np.int8)
    ok = np.isfinite(v0_ev) & (v0_ev >= 0.0)
    b[ok & (v0_ev < 20.0)] = 0
    b[ok & (v0_ev >= 20.0) & (v0_ev < 50.0)] = 1
    b[ok & (v0_ev >= 50.0) & (v0_ev < 100.0)] = 2
    b[ok & (v0_ev >= 100.0)] = 3
    return b


# ---------------------------------------------------------------------------
# 2. Main B6 Pipeline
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

    print("[B6] Computing causal 14:55 bricks, B6 levels & B4 states...", flush=True)
    bs = compute_1455_brick_and_states(D["hi_adj"], D["lo_adj"], D["cl_adj"], hi1455_adj, lo1455_adj, px1455_adj)
    st_b4 = compute_b4_states_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"], D["amount"])
    lvl = compute_b6_level_matrices(bs["brick_eod"], bs["brick_1455"], D["elig_base"])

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

    # Matching features for Control 2c (strictly causal <= 14:55, identical to B3/B5)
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

    in_full = np.array([dt.date(2013, 1, 1) <= d <= REP_END for d in dates], dtype=bool)
    in_full[-1] = False
    ts_ev, ss_ev = np.nonzero(ev_mask & in_full[:, None])
    ts_ev = ts_ev.astype(np.int32)
    ss_ev = ss_ev.astype(np.int32)
    N = len(ts_ev)
    ev_dates = [dates[int(t)] for t in ts_ev]
    print(f"[B6] Total eligible 14:55 first-red-brick events (2013-01..2024-12): {N:,}", flush=True)

    # Extract event-level B6 features
    feat_ev = {fk: lvl[fk][ts_ev, ss_ev] for fk in ("V0", "V1", "V0_pct", "V1_pct", "height_1455")}
    ones_h = np.ones(N, dtype=np.int32)

    terciles: dict[str, np.ndarray] = {}
    cutpoints: dict[str, dict[str, list[float]]] = {}
    for fk in ("V0", "V1", "V0_pct", "V1_pct", "height_1455"):
        terciles[fk], cutpoints[fk] = assign_causal_yearly_terciles(feat_ev[fk], ones_h, ev_dates)

    v0_fixed = assign_v0_fixed_buckets(feat_ev["V0"])

    # Simulate B3 swings for events (2013-04..2024-12)
    in_eval = np.array([d >= DISC_START for d in ev_dates], dtype=bool)
    print(f"[B6] Simulating B3 swings for {int(in_eval.sum()):,} eval events (2013-04..2024-12)...", flush=True)
    r_ev = np.full(N, np.nan, dtype=np.float64)
    hd_ev = np.full(N, np.nan, dtype=np.float64)
    sw_ev_sub = simulate_swing_trades(
        ts_ev[in_eval], ss_ev[in_eval],
        dates=dates,
        entry_px_adj=px1455_adj,
        exit_px_adj=px1455_adj,
        hi_adj=D["hi_adj"],
        lo_adj=D["lo_adj"],
        is_green_exit=bs["is_green_1455"],
        tradable=D["tradable"],
        exit_blocked_dn=lim_dn_1455,
    )
    r_ev[in_eval] = sw_ev_sub["r_net"]
    hd_ev[in_eval] = sw_ev_sub["hold_days"]
    dr_ev = r_ev / np.where(hd_ev > 0.0, hd_ev, np.nan)

    # Exact 1-to-1 same-day 2c match for eval events
    print("[B6] Matching 1-to-1 same-day 2c controls...", flush=True)
    match_s = np.full(N, -1, dtype=np.int32)
    ev_idx_by_t: dict[int, list[int]] = {}
    for i in np.flatnonzero(in_eval):
        ev_idx_by_t.setdefault(int(ts_ev[i]), []).append(int(i))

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
    print(f"[B6] Matched {int(has_2c.sum()):,} events to 2c; simulating 2c swings...", flush=True)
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
    r_2c = np.full(N, np.nan, dtype=np.float64)
    hd_2c = np.full(N, np.nan, dtype=np.float64)
    r_2c[has_2c] = sw_2c_sub["r_net"]
    hd_2c[has_2c] = sw_2c_sub["hold_days"]
    dr_2c = r_2c / np.where(hd_2c > 0.0, hd_2c, np.nan)

    diff_sw_exp = r_ev - r_2c
    diff_sw_dr = dr_ev - dr_2c

    # 5-day excess (t+1 open -> t+6 open)
    f5_ev = np.where(~D["next_open_lim_up"][ts_ev, ss_ev], D["fwd5_o2o_exc"][ts_ev, ss_ev], np.nan)
    f5_2c = np.full(N, np.nan, dtype=np.float64)
    idx_2c = np.flatnonzero(has_2c)
    f5_2c[idx_2c] = np.where(
        ~D["next_open_lim_up"][ts_ev[idx_2c], match_s[idx_2c]],
        D["fwd5_o2o_exc"][ts_ev[idx_2c], match_s[idx_2c]],
        np.nan,
    )
    diff_5d = f5_ev - f5_2c

    # Spans & subsets
    in_disc = np.array([DISC_START <= d <= DISC_END for d in ev_dates], dtype=bool)
    in_rep = np.array([REP_START <= d <= REP_END for d in ev_dates], dtype=bool)
    subsets = {
        "all": np.ones(N, dtype=bool),
        "b4_state": st_b4["state_b4"][ts_ev, ss_ev],
        "l1_top10": l1_top10[ts_ev, ss_ev],
    }
    spans = {"discovery": in_disc, "replication": in_rep}

    def _eval_terciles(fk: str, span_mask: np.ndarray, sub_mask: np.ndarray) -> dict[str, Any]:
        g = terciles[fk]
        base = span_mask & sub_mask & has_2c
        bins: dict[str, Any] = {}
        for gid, glbl in ((1, "Q1_Low"), (2, "Q2_Mid"), (3, "Q3_High")):
            m = base & (g == gid)
            ok_r = m & np.isfinite(r_ev) & np.isfinite(hd_ev)
            bins[glbl] = {
                "n": int(ok_r.sum()),
                "mean_feat": round(float(np.nanmean(feat_ev[fk][ok_r])), 3) if ok_r.sum() >= 10 else None,
                "raw_ev_exp_bp": round(float(np.mean(r_ev[ok_r])) * 10000.0, 2) if ok_r.sum() >= 10 else None,
                "raw_ev_hold_d": round(float(np.mean(hd_ev[ok_r])), 2) if ok_r.sum() >= 10 else None,
                "diff_sw_exp": _clustered_paired_summary(diff_sw_exp, ts_ev, m),
                "diff_sw_dr": _clustered_paired_summary(diff_sw_dr, ts_ev, m),
                "diff_5d": _clustered_paired_summary(diff_5d, ts_ev, m),
            }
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

    def _eval_v0_fixed(span_mask: np.ndarray, sub_mask: np.ndarray) -> dict[str, Any]:
        base = span_mask & sub_mask & has_2c
        bins: dict[str, Any] = {}
        for bid, blbl in ((0, "[0,20)"), (1, "[20,50)"), (2, "[50,100)"), (3, ">=100")):
            m = base & (v0_fixed == bid)
            ok_r = m & np.isfinite(r_ev) & np.isfinite(hd_ev)
            bins[blbl] = {
                "n": int(ok_r.sum()),
                "raw_ev_exp_bp": round(float(np.mean(r_ev[ok_r])) * 10000.0, 2) if ok_r.sum() >= 10 else None,
                "raw_ev_hold_d": round(float(np.mean(hd_ev[ok_r])), 2) if ok_r.sum() >= 10 else None,
                "diff_sw_exp": _clustered_paired_summary(diff_sw_exp, ts_ev, m),
                "diff_sw_dr": _clustered_paired_summary(diff_sw_dr, ts_ev, m),
                "diff_5d": _clustered_paired_summary(diff_5d, ts_ev, m),
            }
        m_hi = base & (v0_fixed == 3)
        m_lo = base & (v0_fixed == 0)
        hml = {
            "sw_exp": clustered_diff_two_sample(diff_sw_exp[m_hi], ts_ev[m_hi], diff_sw_exp[m_lo], ts_ev[m_lo], dates=dates),
            "sw_dr": clustered_diff_two_sample(diff_sw_dr[m_hi], ts_ev[m_hi], diff_sw_dr[m_lo], ts_ev[m_lo], dates=dates),
            "fwd5": clustered_diff_two_sample(diff_5d[m_hi], ts_ev[m_hi], diff_5d[m_lo], ts_ev[m_lo], dates=dates, hac_lag=5),
        }
        return {"bins": bins, "ge100_minus_lt20": hml}

    def _eval_v0_x_height(span_mask: np.ndarray) -> dict[str, Any]:
        base = span_mask & has_2c
        g_v0 = terciles["V0"]
        g_h = terciles["height_1455"]
        grid: dict[str, dict[str, Any]] = {}
        for vi, vl in ((1, "V0_Q1_Low"), (2, "V0_Q2_Mid"), (3, "V0_Q3_High")):
            grid[vl] = {}
            for hi, hl in ((1, "H_Q1_Small"), (2, "H_Q2_Mid"), (3, "H_Q3_Big")):
                m = base & (g_v0 == vi) & (g_h == hi)
                grid[vl][hl] = {
                    "n": int((m & np.isfinite(diff_sw_exp)).sum()),
                    "diff_sw_exp": _clustered_paired_summary(diff_sw_exp, ts_ev, m),
                    "diff_sw_dr": _clustered_paired_summary(diff_sw_dr, ts_ev, m),
                    "diff_5d": _clustered_paired_summary(diff_5d, ts_ev, m),
                }
        return grid

    results: dict[str, Any] = {
        "meta": {
            "spec": "L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md §7 (Amendment B6)",
            "disc_span": f"{DISC_START}..{DISC_END}",
            "rep_span": f"{REP_START}..{REP_END}",
            "descriptive_only": True,
            "b_family_look_number": 5,
            "cutpoints_by_year": {k: cutpoints[k] for k in ("V0", "V1", "V0_pct", "V1_pct")},
        },
        "terciles": {},
        "v0_fixed": {},
        "v0_x_height_3x3": {},
    }

    for fk in ("V0", "V1", "V0_pct", "V1_pct"):
        print(f"[B6] Evaluating {fk} across spans & subsets...", flush=True)
        results["terciles"][fk] = {}
        for sub_k, sub_m in subsets.items():
            results["terciles"][fk][sub_k] = {}
            for sp_k, sp_m in spans.items():
                results["terciles"][fk][sub_k][sp_k] = _eval_terciles(fk, sp_m, sub_m)

    for sub_k, sub_m in subsets.items():
        results["v0_fixed"][sub_k] = {sp_k: _eval_v0_fixed(sp_m, sub_m) for sp_k, sp_m in spans.items()}

    for sp_k, sp_m in spans.items():
        results["v0_x_height_3x3"][sp_k] = _eval_v0_x_height(sp_m)

    out_js = OUT_DIR / "b6_level_summary.json"
    out_js.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[B6] Saved {out_js}", flush=True)

    # Log B-family 5th look in attempts.jsonl (idempotent)
    def _hml_bp(fk: str, sp: str, met: str) -> Any:
        return results["terciles"][fk]["all"][sp]["Q3_minus_Q1"][met].get("diff_bp")

    log_entry = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment_id": "E070_B6",
        "family": "E070_PATTERN_EVENTS_B",
        "look_number": 5,
        "look_type": "descriptive_user_hypothesis_fifth_B_look",
        "window": f"{DISC_START}..{DISC_END} (+ {REP_START}..{REP_END})",
        "V0_disc_Q3mQ1_sw_exp_bp": _hml_bp("V0", "discovery", "sw_exp"),
        "V0_rep_Q3mQ1_sw_exp_bp": _hml_bp("V0", "replication", "sw_exp"),
        "V1_disc_Q3mQ1_sw_exp_bp": _hml_bp("V1", "discovery", "sw_exp"),
        "V1_rep_Q3mQ1_sw_exp_bp": _hml_bp("V1", "replication", "sw_exp"),
        "V0pct_disc_Q3mQ1_sw_exp_bp": _hml_bp("V0_pct", "discovery", "sw_exp"),
        "V0pct_rep_Q3mQ1_sw_exp_bp": _hml_bp("V0_pct", "replication", "sw_exp"),
        "V1pct_disc_Q3mQ1_sw_exp_bp": _hml_bp("V1_pct", "discovery", "sw_exp"),
        "V1pct_rep_Q3mQ1_sw_exp_bp": _hml_bp("V1_pct", "replication", "sw_exp"),
        "note": "E070 Amendment B6 (§7): Brick level (V0, V1, V0_pct, V1_pct, fixed V0 buckets, V0 x height 3x3) vs 2c. Descriptive only; 5th look for B-family.",
    }
    # Honest append (no dedup, L8 2026-12-11): set env QUANT_ATTEMPT_KIND=replay for identical engineering re-runs.
    from research_reframe.common.logging import append_attempt_record

    rec_logged = append_attempt_record(log_entry, path=ATTEMPTS_PATH)
    print(f"({rec_logged['kind']}) [B6] Logged B-family look #5 to {ATTEMPTS_PATH}", flush=True)

    _write_report(results)


def _fmt_cell(d: dict[str, Any]) -> str:
    if not d or "error" in d:
        return f"— (`n={d.get('n', d.get('n_ev', 0))}`)"
    return f"`{d['diff_bp']:+.1f}` (`t={d['t_cl']:.2f}`)"


def _write_report(R: dict[str, Any]) -> None:
    lines: list[str] = []
    a = lines.append

    a("# E070 Amendment B6: Brick Level (\"砖值水平\") — `V0`, `V1`, Percentiles & Fixed Buckets (`REPORT_B6_LEVEL.md`)")
    a("")
    a("- **Spec:** `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §7 (frozen before viewing results; **descriptive only**)")
    a("- **Data Window:** Discovery `2013-04-01..2021-12-31` + Replication `2022-01-04..2024-12-31` (strictly `<= 2024-12-31`; `2013-01..2013-03` warm-up for `2013` initial cutpoints)")
    a("- **Look Ledger:** B-family **5th look** (`E070_B6` logged in `research_reframe/research_log/attempts.jsonl`)")
    a("- **Features (`14:55` basis):** `V0` = last green brick value strictly `<= t-1`; `V1` = day-`t` `14:55` red brick value; `V0_pct` / `V1_pct` = same-day cross-sectional percentile rank across all eligible stocks.")
    a("- **Benchmark:** 1-to-1 same-day matched stock (`2c` on `log_mcap, ret1_1455, ret5_pre, vol20`), entry-date clustered SE.")
    a("- **Decision Bar (§7):** Enter V1.1 candidate features **only** if both Discovery and `2022–24` are same-sign AND monotonic across `Q1 → Q2 → Q3`.")
    a("")
    a("---")
    a("")
    a("## 0. Executive Summary: High − Low (`Q3 − Q1`, Event − `2c`) & Monotonicity (Full Sample)")
    a("")
    a("| Feature | Span | Swing Exp `Q3−Q1` (bp, `t_cl`) | Mono | Swing Daily `Q3−Q1` (bp/d, `t_cl`) | Mono | 5d Excess `Q3−Q1` (bp, `t_cl`) | Mono | Pos Yrs (Exp / Daily / 5d) |")
    a("|---|---|---|---|---|---|---|---|---|")
    for fk in ("V0", "V1", "V0_pct", "V1_pct"):
        for sp_k, sp_l in (("discovery", "Disc (13-04..21)"), ("replication", "Rep (2022–24)")):
            blk = R["terciles"][fk]["all"][sp_k]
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
    a("## 1. Tercile Profiles (`Q1 Low`, `Q2 Mid`, `Q3 High`) — Full Sample")
    a("")
    for idx_f, (fk, fdesc) in enumerate((
        ("V0", "V0 (Last Green Brick Value <= t-1)"),
        ("V1", "V1 (First Red Brick 14:55 Value)"),
        ("V0_pct", "V0_pct (Cross-Sectional Percentile of V0)"),
        ("V1_pct", "V1_pct (Cross-Sectional Percentile of V1 at 14:55)"),
    ), 1):
        a(f"### 1.{idx_f} {fdesc}")
        a("")
        a("| Span | Group | `n` | Mean Feat | Event Raw Exp (bp) | Avg Hold (d) | `Δ` Swing Exp vs `2c` (bp, `t`) | `Δ` Daily Ret vs `2c` (bp/d, `t`) | `Δ` 5d Exc vs `2c` (bp, `t`) |")
        a("|---|---|---:|---:|---:|---:|---|---|---|")
        for sp_k, sp_l in (("discovery", "Disc"), ("replication", "Rep 22–24")):
            blk = R["terciles"][fk]["all"][sp_k]
            for glbl in ("Q1_Low", "Q2_Mid", "Q3_High"):
                b = blk["bins"][glbl]
                mf = f"`{b['mean_feat']:.2f}`" if b["mean_feat"] is not None else "—"
                re_s = f"`{b['raw_ev_exp_bp']:+.1f}`" if b["raw_ev_exp_bp"] is not None else "—"
                hd_s = f"`{b['raw_ev_hold_d']:.2f}`" if b["raw_ev_hold_d"] is not None else "—"
                a(
                    f"| {sp_l} | `{glbl}` | {b['n']:,} | {mf} | {re_s} | {hd_s} | "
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
    a("## 2. Fixed `V0` Buckets (`[0,20)`, `[20,50)`, `[50,100)`, `>=100`) — \"低位红砖\" Check")
    a("")
    a("| Span | `V0` Bucket | `n` | Event Raw Exp (bp) | Avg Hold (d) | `Δ` Swing Exp vs `2c` (bp, `t`) | `Δ` Daily Ret vs `2c` (bp/d, `t`) | `Δ` 5d Exc vs `2c` (bp, `t`) |")
    a("|---|---|---:|---:|---:|---|---|---|")
    for sp_k, sp_l in (("discovery", "Disc"), ("replication", "Rep 22–24")):
        blk = R["v0_fixed"]["all"][sp_k]
        for blbl in ("[0,20)", "[20,50)", "[50,100)", ">=100"):
            b = blk["bins"][blbl]
            re_s = f"`{b['raw_ev_exp_bp']:+.1f}`" if b["raw_ev_exp_bp"] is not None else "—"
            hd_s = f"`{b['raw_ev_hold_d']:.2f}`" if b["raw_ev_hold_d"] is not None else "—"
            a(
                f"| {sp_l} | `{blbl}` | {b['n']:,} | {re_s} | {hd_s} | "
                f"{_fmt_cell(b['diff_sw_exp'])} | {_fmt_cell(b['diff_sw_dr'])} | {_fmt_cell(b['diff_5d'])} |"
            )
        h = blk["ge100_minus_lt20"]
        a(
            f"| {sp_l} | **`>=100 − [0,20)`** | — | — | — | "
            f"**{_fmt_cell(h['sw_exp'])}** | **{_fmt_cell(h['sw_dr'])}** | **{_fmt_cell(h['fwd5'])}** |"
        )

    a("")
    a("---")
    a("")
    a("## 3. Per-Year `Q3 − Q1` Direction (`2013..2024`, Event − `2c`, bp)")
    a("")
    a("| Year | `V0` Exp | `V0` Daily | `V0` 5d | `V1` Exp | `V1` Daily | `V1` 5d | `V0_pct` Exp | `V0_pct` 5d | `V1_pct` Exp | `V1_pct` 5d |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for yr in [str(y) for y in range(2013, 2025)]:
        sp_k = "discovery" if int(yr) <= 2021 else "replication"
        row = [yr]
        for fk, mks in (("V0", ("sw_exp", "sw_dr", "fwd5")), ("V1", ("sw_exp", "sw_dr", "fwd5")), ("V0_pct", ("sw_exp", "fwd5")), ("V1_pct", ("sw_exp", "fwd5"))):
            h = R["terciles"][fk]["all"][sp_k]["Q3_minus_Q1"]
            for mk in mks:
                yd = h[mk].get("by_year", {}).get(yr)
                row.append(f"`{yd['diff_bp']:+.1f}`" if yd else "—")
        a("| " + " | ".join(row) + " |")

    a("")
    a("---")
    a("")
    a("## 4. Required Subsets: Inside B4 State (`Acc ∧ Non-Downtrend`) & Inside Frozen `L1_orig` Top 10% (D10)")
    a("")
    for sub_k, sub_l in (("b4_state", "4.1 Inside B4 State (`Acc ∧ Non-Downtrend`)"), ("l1_top10", "4.2 Inside Frozen `L1_orig` Top 10% (D10)")):
        a(f"### {sub_l}")
        a("")
        a("| Feature | Span | `n` (`Q1 / Q2 / Q3`) | `Q1` Exp vs `2c` | `Q2` Exp vs `2c` | `Q3` Exp vs `2c` | **`Q3−Q1` Exp** | **`Q3−Q1` Daily** | **`Q3−Q1` 5d Exc** |")
        a("|---|---|---:|---|---|---|---|---|---|")
        for fk in ("V0", "V1", "V0_pct", "V1_pct"):
            for sp_k, sp_l in (("discovery", "Disc"), ("replication", "Rep 22–24")):
                blk = R["terciles"][fk][sub_k][sp_k]
                b1, b2, b3 = blk["bins"]["Q1_Low"], blk["bins"]["Q2_Mid"], blk["bins"]["Q3_High"]
                h = blk["Q3_minus_Q1"]
                a(
                    f"| **{fk}** | {sp_l} | `{b1['n']:,} / {b2['n']:,} / {b3['n']:,}` | "
                    f"{_fmt_cell(b1['diff_sw_exp'])} | {_fmt_cell(b2['diff_sw_exp'])} | {_fmt_cell(b3['diff_sw_exp'])} | "
                    f"**{_fmt_cell(h['sw_exp'])}** | **{_fmt_cell(h['sw_dr'])}** | **{_fmt_cell(h['fwd5'])}** |"
                )
        a("")

    a("---")
    a("")
    a("## 5. `V0 × Brick Height` 3×3 Cross-Tab (Descriptive Only, Event − `2c`, bp)")
    a("")
    for sp_k, sp_l in (("discovery", "5.1 Discovery (2013-04..2021-12)"), ("replication", "5.2 Replication (2022–24)")):
        a(f"### {sp_l}")
        a("")
        a("| `V0` Tercile \\ `Height` Tercile | `H_Q1_Small` (`n` / Exp / Daily / 5d) | `H_Q2_Mid` (`n` / Exp / Daily / 5d) | `H_Q3_Big` (`n` / Exp / Daily / 5d) |")
        a("|---|---|---|---|")
        grid = R["v0_x_height_3x3"][sp_k]
        for vl in ("V0_Q1_Low", "V0_Q2_Mid", "V0_Q3_High"):
            cells = [f"**{vl}**"]
            for hl in ("H_Q1_Small", "H_Q2_Mid", "H_Q3_Big"):
                c = grid[vl][hl]
                se = c["diff_sw_exp"].get("diff_bp", float("nan"))
                sd = c["diff_sw_dr"].get("diff_bp", float("nan"))
                s5 = c["diff_5d"].get("diff_bp", float("nan"))
                cells.append(f"`{c['n']:,}` / `{se:+.1f}` / `{sd:+.1f}` / `{s5:+.1f}`")
            a("| " + " | ".join(cells) + " |")
        a("")

    out_md = OUT_DIR / "REPORT_B6_LEVEL.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[B6] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
