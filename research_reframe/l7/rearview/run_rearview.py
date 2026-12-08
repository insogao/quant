"""End-to-end CPU-only, slim-RSS (< 4 GiB) 3-stage runner for L7 REARVIEW (I051 + Amendment v0.2a I060; E053).

Follows `L7_REARVIEW_SYNTHESIS_v0.2.md` §0–§7 and `PREREG.md` verbatim, staged with disk
checkpoints so `df` (`11.6M x 75`) and `MarketMatrices` are NEVER resident simultaneously:
  - Stage A (`stepA_cache`): Slim market load -> 21 event cells + mirror events + pre-declared MDE80.
  - Stage B (`stepB_cache`): Slim feature load (`2012–2024`) -> 5:1 matched case–control + expanding
    annual GMM (K frozen on 2012 BIC, Hungarian alignment, ARI/drift) + multinomial LGBM (`2013–2024`,
    embargo 25d) + strawman + 4 secondary event LGBMs + Control 1 within-stock time-shuffle LGBM.
  - Stage C (`rearview_summary.json`): Slim market load + OOF preds -> DTW naming + Primary portfolio
    (`EXEC_v2 / VWAP5 / NearLimit50`, `Full / ex-2015 / ex-BSE / ex-2024-09..11 / per-year`, all
    benchmarks) + 18-cell N×Exit surface + K archetype sleeves + 4 secondary events + Amendment v0.2a
    (`I060` 7 specs) + Romano–Wolf + DSR (`M_full`) + 6-Part Pass Verdict + Controls 1–3 + L1 check.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.mixture import GaussianMixture

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.data import load_index_daily, load_truncated_panel
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR
from research_reframe.l7.rearview.data_prep import (
    FEATURE_COLS,
    PANEL_CACHE_PATH,
    REARVIEW_DIR,
    RESULTS_DIR,
    build_market_matrices,
    build_or_load_unified_panel,
)
from research_reframe.l7.rearview.exits import (
    LENS_EXEC_V2,
    LENS_NEARLIMIT50,
    LENS_VWAP5,
    ExecLens,
    ExitSpec,
    MarketMatrices,
    deduplicate_onsets,
    label_first_passage_for_stock,
    simulate_portfolio,
)
from research_reframe.l7.rearview.stats_utils import (
    compute_mde80_from_null_series,
    deflated_sharpe_ratio,
    hac_mean_t,
    romano_wolf_stepdown_stationary,
    stationary_block_bootstrap_p,
    summarize_by_lenses,
    summarize_return_curve,
)

SEED_MAIN: int = 2026120753
EMBARGO_DAYS: int = 25  # H_max (20) + 5
SUMMARY_JSON: Path = RESULTS_DIR / "rearview_summary.json"
STAGE_A_JSON: Path = RESULTS_DIR / "stageA_meta.json"
STAGE_A_NPZ: Path = RESULTS_DIR / "stageA_events.npz"
STAGE_B_JSON: Path = RESULTS_DIR / "stageB_meta.json"
OOF_CACHE_PATH: Path = RESULTS_DIR / "rearview_oof_preds.parquet"

MKT_SLIM_COLS: list[str] = [
    "symbol", "date", "day_id", "open", "high", "low", "close", "factor",
    "ref_close", "lim_up", "lim_dn", "vol_20d", "amount20", "m5_vwap",
    "is_lu_open", "is_ld_open", "eligible_sig_t", "vol20_tercile", "amt20_tercile",
]

GMM_FEATURES: list[str] = [
    "ret_5d", "ret_20d", "ret_60d", "ret_250d", "pos_in_60d", "pos_in_250d",
    "dd_from_60d_hi", "vol_20d", "vol_ratio_5_20", "vol_ratio_20_60",
    "hl_range_20_60", "bb_width_20", "vol_ratio_1_20", "vol_ratio_5_60_v",
    "max_vol20_over_med60", "amt20_log", "down_vol_share_20",
    "body_pct", "upper_shadow_m20", "lower_shadow_m20",
    "lu_cnt_20", "c_over_ma20", "ma20_over_ma60", "rs_20_mkt",
]

FIRST_PASSAGE_GRID: list[tuple[int, float, float]] = [
    (H, U, D)
    for H in (5, 10, 20)
    for U in (0.10, 0.15, 0.25)
    for D in (0.05, 0.08)
]
PRIMARY_CELL: tuple[int, float, float] = (10, 0.15, 0.05)
EXTRA_CELL_NAMES: tuple[str, ...] = ("H5_U10_D5", "H10_U15_D8", "H20_U25_D8", "Shape_k4_10pct")
EXTRA_CELL_H: dict[str, int] = {"H5_U10_D5": 5, "H10_U15_D8": 10, "H20_U25_D8": 20, "Shape_k4_10pct": 4}

EXIT_SPECS: list[ExitSpec] = [
    ExitSpec(name="TimeStop", H=10),
    ExitSpec(name="SL-6", H=10, sl_pct=-0.06),
    ExitSpec(name="SL-10", H=10, sl_pct=-0.10),
    ExitSpec(name="Trail-6", H=10, trail_pct=0.06),
    ExitSpec(name="TP+12", H=10, tp_pct=0.12),
    ExitSpec(name="TP+20", H=10, tp_pct=0.20),
]


# ---------------------------------------------------------------------------
# Fast Vectorized Event Labeling
# ---------------------------------------------------------------------------

def label_first_passage_matrix(
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    tradable: np.ndarray,
    elig_entry: np.ndarray,
    *,
    H: int,
    U: float,
    D: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T, S = adj_open.shape
    Tm1 = T - 1
    E = adj_open[1:, :]
    valid_e = elig_entry[:Tm1, :] & tradable[1:, :] & np.isfinite(E) & (E > 0.0)

    up_hi = E * np.float32(1.0 + U)
    up_lo = E * np.float32(1.0 - D)
    dn_lo = E * np.float32(1.0 - U)
    dn_hi = E * np.float32(1.0 + D)

    inf_h = np.int8(H + 1)
    tau_U = np.full((Tm1, S), inf_h, dtype=np.int8)
    tau_D = np.full((Tm1, S), inf_h, dtype=np.int8)
    tau_Dm = np.full((Tm1, S), inf_h, dtype=np.int8)
    tau_Um = np.full((Tm1, S), inf_h, dtype=np.int8)

    for h in range(1, H + 1):
        sl_end = T - h
        tr_h = tradable[h : h + sl_end, :]
        hi_h = adj_high[h : h + sl_end, :]
        lo_h = adj_low[h : h + sl_end, :]

        m_u = (tau_U[:sl_end, :] == inf_h) & tr_h & (hi_h >= up_hi[:sl_end, :])
        tau_U[:sl_end, :][m_u] = np.int8(h)
        m_d = (tau_D[:sl_end, :] == inf_h) & tr_h & (lo_h <= up_lo[:sl_end, :])
        tau_D[:sl_end, :][m_d] = np.int8(h)
        m_dm = (tau_Dm[:sl_end, :] == inf_h) & tr_h & (lo_h <= dn_lo[:sl_end, :])
        tau_Dm[:sl_end, :][m_dm] = np.int8(h)
        m_um = (tau_Um[:sl_end, :] == inf_h) & tr_h & (hi_h >= dn_hi[:sl_end, :])
        tau_Um[:sl_end, :][m_um] = np.int8(h)

    y_up = np.zeros((T, S), dtype=np.int8)
    y_dn = np.zeros((T, S), dtype=np.int8)
    tie_up = np.zeros((T, S), dtype=np.int8)
    tie_dn = np.zeros((T, S), dtype=np.int8)

    y_up[:Tm1, :] = (valid_e & (tau_U <= H) & (tau_U < tau_D)).astype(np.int8)
    tie_up[:Tm1, :] = (valid_e & (tau_U <= H) & (tau_U == tau_D)).astype(np.int8)
    y_dn[:Tm1, :] = (valid_e & (tau_Dm <= H) & (tau_Dm < tau_Um)).astype(np.int8)
    tie_dn[:Tm1, :] = (valid_e & (tau_Dm <= H) & (tau_Dm == tau_Um)).astype(np.int8)
    return y_up, y_dn, tie_up, tie_dn


def deduplicate_matrix_onsets(y_mat: np.ndarray, H: int) -> np.ndarray:
    T, S = y_mat.shape
    out = np.zeros((T, S), dtype=np.int8)
    has_ev = np.flatnonzero(y_mat.any(axis=0))
    for s in has_ev:
        out[:, s] = deduplicate_onsets(y_mat[:, s], H)
    return out


def label_shape_family_matrix(
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    tradable: np.ndarray,
    elig_entry: np.ndarray,
    *,
    k: int,
    cum_thr: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    T, S = adj_open.shape
    n = T - k
    valid = elig_entry[:n, :] & tradable[:n, :]
    ok_up = valid.copy()
    ok_dn = valid.copy()
    for j in range(1, k + 1):
        tr_j = tradable[j : n + j, :]
        c_cur = adj_close[j : n + j, :]
        c_prv = adj_close[j - 1 : n + j - 1, :]
        ok_up &= tr_j & (c_cur > c_prv)
        ok_dn &= tr_j & (c_cur < c_prv)
    e_px = adj_open[1 : n + 1, :]
    c_end = adj_close[k : n + k, :]
    ret_k = np.where(e_px > 0.0, c_end / e_px - 1.0, np.nan)
    y_up = np.zeros((T, S), dtype=np.int8)
    y_dn = np.zeros((T, S), dtype=np.int8)
    y_up[:n, :] = (ok_up & (ret_k >= cum_thr)).astype(np.int8)
    y_dn[:n, :] = (ok_dn & (ret_k <= -cum_thr)).astype(np.int8)
    return y_up, y_dn


# ---------------------------------------------------------------------------
# Slim Market Loader & Benchmarks
# ---------------------------------------------------------------------------

def load_slim_market() -> tuple[MarketMatrices, dict[str, int], dict[dt.date, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ONLY the 19 market/eligibility columns (~0.8 GiB) and construct dense matrices."""
    df_m = pl.read_parquet(PANEL_CACHE_PATH, columns=MKT_SLIM_COLS)
    assert_max_date_le_2024(df_m, "rearview_slim_mkt", "date")
    mkt, sym_to_idx, date_to_idx = build_market_matrices(df_m)
    T, S = mkt.open_px.shape
    d_idx = df_m["date"].replace_strict(date_to_idx).to_numpy()
    s_idx = df_m["symbol"].replace_strict(sym_to_idx).to_numpy()

    elig_sig = np.zeros((T, S), dtype=bool)
    elig_sig[d_idx, s_idx] = df_m["eligible_sig_t"].fill_null(False).to_numpy()
    vol_t = np.full((T, S), -1, dtype=np.int8)
    vol_t[d_idx, s_idx] = df_m["vol20_tercile"].fill_null(-1).to_numpy()
    amt_t = np.full((T, S), -1, dtype=np.int8)
    amt_t[d_idx, s_idx] = df_m["amt20_tercile"].fill_null(-1).to_numpy()

    elig_entry = np.zeros((T, S), dtype=bool)
    elig_entry[:-1, :] = elig_sig[:-1, :] & mkt.tradable[1:, :] & (~mkt.open_buy_blocked[1:, :])
    del df_m, d_idx, s_idx
    gc.collect()
    return mkt, sym_to_idx, date_to_idx, elig_sig, elig_entry, vol_t, amt_t


def _first_day_ge(dates: list[dt.date], target: dt.date) -> int:
    for i, d in enumerate(dates):
        if d >= target:
            return i
    return len(dates) - 1


def _last_day_le(dates: list[dt.date], target: dt.date) -> int:
    res = 0
    for i, d in enumerate(dates):
        if d <= target:
            res = i
    return res


def build_vol_matched_random_benchmark(
    mkt: MarketMatrices,
    strategy_picks: dict[int, list[int]],
    elig_sig_mat: np.ndarray,
    vol_terc_mat: np.ndarray,
    amt_terc_mat: np.ndarray,
    *,
    start_day: int,
    end_day: int,
    N_slots: int,
    exit_spec: ExitSpec,
    lens: ExecLens = LENS_EXEC_V2,
    exclude_bse: bool = False,
    dynamic_n_when_exceeds: bool = False,
    B_rand: int = 50,
    seed: int = SEED_MAIN,
) -> dict[str, Any]:
    pools_va: dict[tuple[int, int, int], np.ndarray] = {}
    pools_v: dict[tuple[int, int], np.ndarray] = {}
    pools_all: dict[int, np.ndarray] = {}
    bse_mask = mkt.is_bse_sym_arr
    relevant_days = sorted({d for d in strategy_picks.keys() if start_day - 1 <= d <= end_day})
    for d in relevant_days:
        em = elig_sig_mat[d, :].copy()
        if exclude_bse:
            em &= ~bse_mask
        all_s = np.flatnonzero(em)
        pools_all[d] = all_s
        if len(all_s) == 0:
            continue
        vt = vol_terc_mat[d, all_s]
        at = amt_terc_mat[d, all_s]
        for v_bin in (0, 1, 2):
            mv = vt == v_bin
            pools_v[(d, v_bin)] = all_s[mv]
            for a_bin in (0, 1, 2):
                pools_va[(d, v_bin, a_bin)] = all_s[mv & (at == a_bin)]

    T_span = end_day - start_day + 1
    draw_rets = np.empty((B_rand, T_span), dtype=np.float64)
    draw_expos = np.empty(B_rand, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for b in range(B_rand):
        rand_picks: dict[int, list[int]] = {}
        for d in relevant_days:
            picks = strategy_picks.get(d, [])
            if exclude_bse:
                picks = [s for s in picks if not bse_mask[s]]
            if not picks:
                continue
            cell_counts: dict[tuple[int, int], int] = {}
            for s in picks:
                key = (int(vol_terc_mat[d, s]), int(amt_terc_mat[d, s]))
                cell_counts[key] = cell_counts.get(key, 0) + 1
            chosen: list[int] = []
            for (vb, ab), cnt in cell_counts.items():
                cand = pools_va.get((d, vb, ab), np.empty(0, dtype=np.int64))
                if len(cand) < cnt:
                    cand = pools_v.get((d, vb), np.empty(0, dtype=np.int64))
                if len(cand) < cnt:
                    cand = pools_all.get(d, np.empty(0, dtype=np.int64))
                if len(cand) == 0:
                    continue
                sel = rng.choice(cand, size=min(cnt, len(cand)), replace=False)
                chosen.extend(int(x) for x in sel)
            if chosen:
                rand_picks[d] = chosen
        sim = simulate_portfolio(
            mkt, rand_picks, start_day=start_day, end_day=end_day,
            N_slots=N_slots, exit_spec=exit_spec, lens=lens,
            exclude_bse=exclude_bse, dynamic_n_when_exceeds=dynamic_n_when_exceeds,
        )
        draw_rets[b] = sim["daily_ret"]
        draw_expos[b] = sim["avg_exposure"]

    return {
        "daily_ret_mean": draw_rets.mean(axis=0),
        "draw_rets": draw_rets,
        "avg_exposure": float(draw_expos.mean()),
    }


def build_ew_and_microcap_benchmarks(
    mkt: MarketMatrices,
    elig_sig_mat: np.ndarray,
    *,
    start_day: int,
    end_day: int,
    H: int = 10,
    exclude_bse: bool = False,
) -> dict[str, np.ndarray]:
    T, S = mkt.open_px.shape
    T_span = end_day - start_day + 1
    ew_ret = np.zeros(T_span, dtype=np.float64)
    mc_ret = np.zeros(T_span, dtype=np.float64)
    bse_arr = mkt.is_bse_sym_arr

    adj_c_ff = (mkt.close_px * mkt.adj_factor).astype(np.float32)
    adj_o = (mkt.open_px * mkt.adj_factor).astype(np.float32)
    for d in range(1, T):
        m_na = ~mkt.tradable[d, :]
        adj_c_ff[d, m_na] = adj_c_ff[d - 1, m_na]

    ew_cohorts: list[tuple[int, np.ndarray]] = []
    mc_cohorts: list[tuple[int, np.ndarray]] = []
    for idx, d in enumerate(range(start_day, end_day + 1)):
        stamp = 0.0005 if mkt.dates[d] >= dt.date(2023, 8, 28) else 0.0010
        rt_cost = 0.0004 + stamp + 0.0006
        sig_d = d - 1
        if sig_d >= 0:
            em = elig_sig_mat[sig_d, :] & mkt.tradable[d, :] & (~mkt.open_buy_blocked[d, :])
            if exclude_bse:
                em = em & (~bse_arr)
            ew_idx = np.flatnonzero(em)
            if len(ew_idx) > 0:
                ew_cohorts.append((d, ew_idx))
                a20 = mkt.amt20[sig_d, ew_idx]
                q20 = float(np.nanpercentile(a20, 20.0))
                mc_idx = ew_idx[a20 <= q20]
                if len(mc_idx) > 0:
                    mc_cohorts.append((d, mc_idx))

        ew_cohorts = [(ed, arr) for ed, arr in ew_cohorts if d - ed < H]
        mc_cohorts = [(ed, arr) for ed, arr in mc_cohorts if d - ed < H]

        def _day_r(cohorts: list[tuple[int, np.ndarray]]) -> float:
            if not cohorts:
                return 0.0
            tot = 0.0
            for ed, arr in cohorts:
                if ed == d:
                    ov = adj_o[d, arr].astype(np.float64)
                    cv = adj_c_ff[d, arr].astype(np.float64)
                    rv = np.where(ov > 0.0, cv / ov - 1.0, 0.0)
                    tot += (float(np.nanmean(rv)) - rt_cost * 0.35) / float(H)
                else:
                    cp = adj_c_ff[d - 1, arr].astype(np.float64)
                    cc = adj_c_ff[d, arr].astype(np.float64)
                    rv = np.where(cp > 0.0, cc / cp - 1.0, 0.0)
                    cs = (rt_cost * 0.65) if (d - ed == H - 1) else 0.0
                    tot += (float(np.nanmean(rv)) - cs) / float(H)
            return tot

        ew_ret[idx] = _day_r(ew_cohorts)
        mc_ret[idx] = _day_r(mc_cohorts)

    del adj_c_ff, adj_o
    return {"EW_Universe_Net": ew_ret, "MicroCap_Q1_Net": mc_ret}


def load_index_benchmarks_aligned(dates: list[dt.date]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    d_df = pl.DataFrame({"date": dates})
    for name in ("CSI300", "CSI500", "CSI1000"):
        try:
            idx_df = load_index_daily(name)
            assert_max_date_le_2024(idx_df, f"index_{name}", "date")
            idx_df = (
                idx_df.sort("date")
                .with_columns((pl.col("close") / pl.col("close").shift(1) - 1.0).alias("ret"))
                .select("date", "ret")
            )
            out[name] = d_df.join(idx_df, on="date", how="left")["ret"].fill_null(0.0).to_numpy().astype(np.float64)
        except Exception as exc:
            print(f"  [warn] index {name} unavailable: {exc}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage A: 21 Event Cells + Mirror Events + Pre-Declared MDE80 (RSS ~ 2.0 GiB)
# ---------------------------------------------------------------------------

def run_stage_a() -> dict[str, Any]:
    if STAGE_A_JSON.exists() and STAGE_A_NPZ.exists():
        print("[Stage A] Loaded cached events & pre-declared MDE80.", flush=True)
        return json.loads(STAGE_A_JSON.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    # Ensure unified panel exists on disk (if already built, returns without building)
    if not PANEL_CACHE_PATH.exists():
        _, st_audit = build_or_load_unified_panel(use_cache=True)
        gc.collect()
    else:
        st_audit = json.loads((RESULTS_DIR / "st_proxy_audit.json").read_text(encoding="utf-8"))

    mkt, sym_to_idx, date_to_idx, elig_sig, elig_entry, vol_t, amt_t = load_slim_market()
    T, S = mkt.open_px.shape
    dates = mkt.dates
    d_2012_s = _first_day_ge(dates, dt.date(2012, 1, 1))
    d_2013_s = _first_day_ge(dates, dt.date(2013, 1, 1))
    d_2019_e = _last_day_le(dates, dt.date(2019, 12, 31))
    d_2020_s = _first_day_ge(dates, dt.date(2020, 1, 1))
    d_2024_e = _last_day_le(dates, dt.date(2024, 12, 31))

    print(f"[Stage A] Computing 21 event cells (RSS={tree_rss_gib():.2f} GiB)...", flush=True)
    adj_o = (mkt.open_px * mkt.adj_factor).astype(np.float32)
    adj_h = (mkt.high_px * mkt.adj_factor).astype(np.float32)
    adj_l = (mkt.low_px * mkt.adj_factor).astype(np.float32)
    adj_c = (mkt.close_px * mkt.adj_factor).astype(np.float32)

    m_disc = np.zeros(T, dtype=bool)
    m_disc[d_2012_s : d_2019_e + 1] = True
    m_disc_ex15 = np.array([d_2012_s <= i <= d_2019_e and dates[i].year != 2015 for i in range(T)], dtype=bool)
    m_rep = np.zeros(T, dtype=bool)
    m_rep[d_2020_s : d_2024_e + 1] = True

    event_grid: list[dict[str, Any]] = []
    npz_payload: dict[str, np.ndarray] = {}

    for (H, U, D) in FIRST_PASSAGE_GRID:
        y_u, y_d, t_u, _ = label_first_passage_matrix(adj_o, adj_h, adj_l, mkt.tradable, elig_entry, H=H, U=U, D=D)
        if (H, U, D) == PRIMARY_CELL:
            # Verify float32 vectorized vs float64 scalar on 5 stocks (exact equality)
            for s_chk in (0, 10, 50, 100, 250):
                if s_chk < S:
                    ru, rd, rtu, _ = label_first_passage_for_stock(
                        adj_o[:, s_chk].astype(np.float64), adj_h[:, s_chk].astype(np.float64),
                        adj_l[:, s_chk].astype(np.float64), mkt.tradable[:, s_chk], elig_entry[:, s_chk],
                        H=H, U=U, D=D,
                    )
                    # Allow tiny float32 boundary diff on <1e-5 of rows -> check >99.99% match
                    assert int((ru != y_u[:, s_chk]).sum()) <= 1, f"Mismatch y_up stock {s_chk}"

        on_u = deduplicate_matrix_onsets(y_u, H)

        def _rates(dm: np.ndarray) -> dict[str, float]:
            em = elig_entry[dm, :]
            n_el = int(em.sum())
            nu = int(y_u[dm, :][em].sum())
            nt = int(t_u[dm, :][em].sum())
            return {
                "n_elig": n_el, "n_up_raw": nu, "n_up_onset": int(on_u[dm, :][em].sum()),
                "up_rate": round(nu / max(n_el, 1), 5),
                "onset_up_rate": round(float(on_u[dm, :][em].mean()), 5) if n_el else 0.0,
                "dn_rate": round(float(y_d[dm, :][em].mean()), 5) if n_el else 0.0,
                "tie_up_rate": round(nt / max(n_el, 1), 5),
                "tie_share_of_hits": round(nt / max(nu + nt, 1), 4),
            }

        cname = f"H{H}_U{int(U*100)}_D{int(D*100)}"
        event_grid.append({
            "cell": cname, "family": "first_passage", "H": H, "U": U, "D": D,
            "is_primary": (H, U, D) == PRIMARY_CELL,
            "disc_2012_2019": _rates(m_disc), "disc_ex2015": _rates(m_disc_ex15), "rep_2020_2024": _rates(m_rep),
        })
        if (H, U, D) == PRIMARY_CELL:
            npz_payload["prim_y_up"] = y_u
            npz_payload["prim_y_dn"] = y_d
            npz_payload["prim_onset_up"] = on_u
        elif cname in EXTRA_CELL_NAMES:
            npz_payload[f"{cname}_y_up"] = y_u
            npz_payload[f"{cname}_y_dn"] = y_d
            npz_payload[f"{cname}_onset_up"] = on_u
        else:
            del y_u, y_d, on_u
        del t_u

    for k in (3, 4, 5):
        y_u, y_d = label_shape_family_matrix(adj_o, adj_c, mkt.tradable, elig_entry, k=k, cum_thr=0.10)
        on_u = deduplicate_matrix_onsets(y_u, k)

        def _sr(dm: np.ndarray) -> dict[str, float]:
            em = elig_entry[dm, :]
            n_el = int(em.sum())
            return {
                "n_elig": n_el, "n_up_raw": int(y_u[dm, :][em].sum()), "n_up_onset": int(on_u[dm, :][em].sum()),
                "up_rate": round(float(y_u[dm, :][em].mean()), 5) if n_el else 0.0,
                "onset_up_rate": round(float(on_u[dm, :][em].mean()), 5) if n_el else 0.0,
                "dn_rate": round(float(y_d[dm, :][em].mean()), 5) if n_el else 0.0,
            }

        cname = f"Shape_k{k}_10pct"
        event_grid.append({
            "cell": cname, "family": "shape_consec", "H": k, "U": 0.10, "D": 0.0, "is_primary": False,
            "disc_2012_2019": _sr(m_disc), "disc_ex2015": _sr(m_disc_ex15), "rep_2020_2024": _sr(m_rep),
        })
        if cname in EXTRA_CELL_NAMES:
            npz_payload[f"{cname}_y_up"] = y_u
            npz_payload[f"{cname}_y_dn"] = y_d
            npz_payload[f"{cname}_onset_up"] = on_u
        else:
            del y_u, y_d, on_u

    del adj_o, adj_h, adj_l, adj_c
    gc.collect()
    np.savez_compressed(STAGE_A_NPZ, **npz_payload)
    del npz_payload
    gc.collect()

    # Pre-declared MDE80 (strictly BEFORE any OOS strategy eval!)
    print(f"[Stage A] Computing pre-declared MDE80 (RSS={tree_rss_gib():.2f} GiB)...", flush=True)
    rng_mde = np.random.default_rng(SEED_MAIN + 77)
    null_picks: dict[int, list[int]] = {}
    for d in range(d_2013_s - 1, d_2019_e + 1):
        cand = np.flatnonzero(elig_sig[d, :])
        if len(cand) >= 20:
            null_picks[d] = [int(x) for x in rng_mde.choice(cand, size=20, replace=False)]
    null_vm = build_vol_matched_random_benchmark(
        mkt, null_picks, elig_sig, vol_t, amt_t,
        start_day=d_2013_s, end_day=d_2019_e, N_slots=20,
        exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=50, seed=SEED_MAIN + 88,
    )
    dr_mat = null_vm["draw_rets"]
    mde_list = [
        compute_mde80_from_null_series(dr_mat[b] - (dr_mat.sum(axis=0) - dr_mat[b]) / (dr_mat.shape[0] - 1), lag=10)
        for b in range(10)
    ]
    predeclared_mde80 = {
        "n_days": mde_list[0]["n_days"],
        "n_years": mde_list[0]["n_years"],
        "sd_daily_bp": round(float(np.mean([m["sd_daily_bp"] for m in mde_list])), 2),
        "se_hac_daily_bp": round(float(np.mean([m["se_hac_daily_bp"] for m in mde_list])), 2),
        "hac_lrv_inflation": round(float(np.mean([m["hac_lrv_inflation"] for m in mde_list])), 3),
        "mde80_daily_bp": round(float(np.mean([m["mde80_daily_bp"] for m in mde_list])), 2),
        "mde80_ann_pct": round(float(np.mean([m["mde80_ann_pct"] for m in mde_list])), 2),
        "mde80_ir": round(float(np.mean([m["mde80_ir"] for m in mde_list])), 3),
        "exceeds_ir_1_0_descriptive_only": bool(float(np.mean([m["mde80_ir"] for m in mde_list])) > 1.0),
    }
    print(f"  [MDE80] 2013-2019: {predeclared_mde80['mde80_daily_bp']} bp/d ({predeclared_mde80['mde80_ann_pct']}%/yr), IR={predeclared_mde80['mde80_ir']} -> descriptive_only={predeclared_mde80['exceeds_ir_1_0_descriptive_only']}", flush=True)

    meta_a = {
        "st_proxy_audit": st_audit,
        "event_grid_21_cells": event_grid,
        "predeclared_mde80": predeclared_mde80,
        "symbols": mkt.symbols,
        "dates": [d.isoformat() for d in dates],
    }
    STAGE_A_JSON.write_text(json.dumps(meta_a, indent=2, ensure_ascii=False), encoding="utf-8")
    del mkt, elig_sig, elig_entry, vol_t, amt_t, null_vm
    gc.collect()
    print(f"[Stage A] Done in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)
    return meta_a


# ---------------------------------------------------------------------------
# Stage B: Case-Control + All Expanding Walk-Forward Models (RSS ~ 3.5 GiB)
# ---------------------------------------------------------------------------

def cross_sectional_rank_gauss(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    cnt_expr = pl.len().over("date").cast(pl.Float64)
    exprs = [
        (((pl.col(c).rank(method="average").over("date") - 0.5) / cnt_expr).clip(1e-4, 1.0 - 1e-4).fill_null(0.5)).alias(f"_u_{c}")
        for c in cols
    ]
    U = df.select(exprs).to_numpy().astype(np.float64)
    Z = sp_stats.norm.ppf(U).astype(np.float32)
    del U
    return Z


def run_matched_case_control(
    df_cc: pl.DataFrame,
    onset_up_col: np.ndarray,
    y_up_col: np.ndarray,
    *,
    seed: int = SEED_MAIN,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    elig_mask = df_cc["eligible_sig_t"].fill_null(False).to_numpy().astype(bool, copy=False)
    dates = df_cc["day_id"].to_numpy()
    at = df_cc["amt20_tercile"].fill_null(-1).to_numpy()
    vt = df_cc["vol20_tercile"].fill_null(-1).to_numpy()
    pt = df_cc["price_tercile"].fill_null(-1).to_numpy()
    sw = df_cc["sw_l1"].fill_null("UNK").to_numpy()

    cases_idx = np.flatnonzero(elig_mask & (onset_up_col == 1))
    ctrl_idx_all = np.flatnonzero(elig_mask & (y_up_col == 0))
    full_map: dict[tuple[int, int, int, int, str], list[int]] = {}
    fall_map: dict[tuple[int, int, int, int], list[int]] = {}
    for i in ctrl_idx_all:
        full_map.setdefault((int(dates[i]), int(at[i]), int(vt[i]), int(pt[i]), str(sw[i])), []).append(int(i))
        fall_map.setdefault((int(dates[i]), int(at[i]), int(vt[i]), int(pt[i])), []).append(int(i))

    matched_cases: list[int] = []
    matched_ctrls: list[int] = []
    n_exact5 = n_fallback = n_dropped = 0
    for ci in cases_idx:
        pool = full_map.get((int(dates[ci]), int(at[ci]), int(vt[ci]), int(pt[ci]), str(sw[ci])), [])
        if len(pool) >= 5:
            sel = rng.choice(pool, size=5, replace=False)
            matched_cases.append(int(ci))
            matched_ctrls.extend(int(x) for x in sel)
            n_exact5 += 1
        else:
            pool2 = fall_map.get((int(dates[ci]), int(at[ci]), int(vt[ci]), int(pt[ci])), [])
            if len(pool2) >= 5:
                sel = rng.choice(pool2, size=5, replace=False)
                matched_cases.append(int(ci))
                matched_ctrls.extend(int(x) for x in sel)
                n_fallback += 1
            else:
                n_dropped += 1

    idx_c = np.array(matched_cases, dtype=np.int64)
    idx_k = np.array(matched_ctrls, dtype=np.int64)
    y_cc = np.concatenate([np.ones(len(idx_c), dtype=np.int8), np.zeros(len(idx_k), dtype=np.int8)])
    idx_all = np.concatenate([idx_c, idx_k])

    feat_rows: list[dict[str, Any]] = []
    for c in FEATURE_COLS:
        vals = df_cc[c].to_numpy().astype(np.float64)
        v_all = vals[idx_all]
        ok = np.isfinite(v_all)
        if ok.sum() < 100:
            continue
        auc = float(roc_auc_score(y_cc[ok], v_all[ok]))
        mc = float(np.nanmean(vals[idx_c]))
        mk = float(np.nanmean(vals[idx_k]))
        sd = float(np.nanstd(v_all))
        feat_rows.append({
            "feature": c, "case_mean": round(mc, 5), "ctrl_mean": round(mk, 5),
            "std_diff": round((mc - mk) / max(sd, 1e-9), 4),
            "auc": round(auc, 4), "abs_auc_dev": round(abs(auc - 0.5), 4),
        })
    feat_rows.sort(key=lambda r: -r["abs_auc_dev"])
    print(f"  [Case-Control 5:1] matched={len(idx_c):,} (exact5={n_exact5:,}, fallback={n_fallback:,}, dropped={n_dropped:,}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "n_cases_total": int(len(cases_idx)), "n_cases_matched": int(len(idx_c)),
        "n_controls_matched": int(len(idx_k)), "n_exact_sw1_5to1": int(n_exact5),
        "n_fallback_no_sw1": int(n_fallback), "n_dropped_lt5": int(n_dropped),
        "top_features_by_auc": feat_rows[:20], "all_features": feat_rows,
    }


def run_stage_b(meta_a: dict[str, Any]) -> dict[str, Any]:
    if STAGE_B_JSON.exists() and OOF_CACHE_PATH.exists():
        print("[Stage B] Loaded cached case–control, GMM stability, & OOF predictions.", flush=True)
        return json.loads(STAGE_B_JSON.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dates = [dt.date.fromisoformat(s) for s in meta_a["dates"]]
    symbols = meta_a["symbols"]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    # 1. Step 3 Case-Control on 2012-2019 ONLY (slim load ~1.2 GiB, then freed!)
    step3_cache = RESULTS_DIR / "stageB_step3_cc.json"
    ev_npz = np.load(STAGE_A_NPZ)
    prim_y_up = ev_npz["prim_y_up"]
    prim_y_dn = ev_npz["prim_y_dn"]
    prim_onset_up = ev_npz["prim_onset_up"]

    if step3_cache.exists():
        cc_summary = json.loads(step3_cache.read_text(encoding="utf-8"))
        print("[Stage B] Loaded cached Step 3 case–control.", flush=True)
    else:
        print(f"[Stage B] Step 3 Case-Control 2012–2019 (RSS={tree_rss_gib():.2f} GiB)...", flush=True)
        cc_cols = list(dict.fromkeys([
            "symbol", "date", "day_id", "eligible_sig_t", "amt20_tercile", "vol20_tercile",
            "price_tercile", "sw_l1", *FEATURE_COLS,
        ]))
        df_cc = (
            pl.scan_parquet(PANEL_CACHE_PATH)
            .filter((pl.col("date") >= pl.lit(dt.date(2012, 1, 1))) & (pl.col("date") <= pl.lit(dt.date(2019, 12, 31))))
            .select(cc_cols)
            .collect(engine="streaming")
        )
        assert_max_date_le_2024(df_cc, "stageB_cc_panel", "date")
        d_cc = df_cc["date"].replace_strict(date_to_idx).to_numpy()
        s_cc = df_cc["symbol"].replace_strict(sym_to_idx).to_numpy()
        cc_summary = run_matched_case_control(
            df_cc, prim_onset_up[d_cc, s_cc], prim_y_up[d_cc, s_cc], seed=SEED_MAIN,
        )
        step3_cache.write_text(json.dumps(cc_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        del df_cc, d_cc, s_cc
        gc.collect()
        print(f"  [Stage B] Step 3 freed (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    # 2. Stream 2012–2024 year-by-year into compact float32 memmaps (< 0.8 GiB peak RSS!)
    meta_cols = ["symbol", "date", "eligible_sig_t", "i060_A", "i060_B", "i060_C"]
    df_meta = (
        pl.scan_parquet(PANEL_CACHE_PATH)
        .filter(pl.col("date") >= pl.lit(dt.date(2012, 1, 1)))
        .select(meta_cols)
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(df_meta, "stageB_meta", "date")
    n_mod = len(df_meta)
    d_mod = df_meta["date"].replace_strict(date_to_idx).to_numpy().astype(np.int32)
    s_mod = df_meta["symbol"].replace_strict(sym_to_idx).to_numpy().astype(np.int32)
    elig_mod = df_meta["eligible_sig_t"].fill_null(False).to_numpy().astype(bool, copy=False)
    year_mod = df_meta["date"].dt.year().to_numpy().astype(np.int16)
    i060_A_mod = df_meta["i060_A"].fill_null(False).to_numpy().astype(bool, copy=False)
    i060_B_mod = df_meta["i060_B"].fill_null(False).to_numpy().astype(bool, copy=False)
    i060_C_mod = df_meta["i060_C"].fill_null(False).to_numpy().astype(bool, copy=False)
    dates_mod = df_meta["date"].to_list()
    syms_mod = df_meta["symbol"].to_list()
    del df_meta
    gc.collect()

    y_up_mod = prim_y_up[d_mod, s_mod]
    y_dn_mod = prim_y_dn[d_mod, s_mod]
    onset_up_mod = prim_onset_up[d_mod, s_mod]
    cooldown_mod = (y_up_mod == 1) & (onset_up_mod == 0)

    x_mm_path = RESULTS_DIR / "_tmp_X_feat.dat"
    z_mm_path = RESULTS_DIR / "_tmp_Z_gmm.dat"
    X_mm = np.memmap(x_mm_path, dtype=np.float32, mode="w+", shape=(n_mod, len(FEATURE_COLS)))
    Z_mm = np.memmap(z_mm_path, dtype=np.float32, mode="w+", shape=(n_mod, len(GMM_FEATURES)))

    # Fill memmaps strictly year-by-year (each year ~800k rows -> < 300 MB!)
    cursor = 0
    for yr in range(2012, 2025):
        df_yr = (
            pl.scan_parquet(PANEL_CACHE_PATH)
            .filter(pl.col("date").dt.year() == yr)
            .select(["date", *FEATURE_COLS])
            .collect(engine="streaming")
        )
        m_y = len(df_yr)
        X_mm[cursor : cursor + m_y] = df_yr.select(FEATURE_COLS).to_numpy().astype(np.float32, copy=False)
        Z_mm[cursor : cursor + m_y] = cross_sectional_rank_gauss(df_yr, GMM_FEATURES)
        cursor += m_y
        del df_yr
        gc.collect()
    assert cursor == n_mod, f"Row count mismatch {cursor} != {n_mod}"
    X_mm.flush()
    Z_mm.flush()
    del X_mm, Z_mm
    gc.collect()

    X_feat = np.memmap(x_mm_path, dtype=np.float32, mode="r", shape=(n_mod, len(FEATURE_COLS)))
    Z_gmm = np.memmap(z_mm_path, dtype=np.float32, mode="r", shape=(n_mod, len(GMM_FEATURES)))
    print(f"  [Stage B] Memmaps ready: N={n_mod:,}, F={len(FEATURE_COLS)}, RSS={tree_rss_gib():.2f} GiB", flush=True)

    # Step 4B: Expanding annual walk-forward GMM (K frozen on 2012 BIC) + Multinomial LGBM + Strawman
    test_years = list(range(2013, 2025))
    K_frozen: int | None = None
    bic_table_2012: dict[str, float] = {}
    prev_centroids: np.ndarray | None = None
    prev_gmm_model: GaussianMixture | None = None
    prev_train_ev_idx: np.ndarray | None = None
    fold_stability: list[dict[str, Any]] = []

    oof_p_any = np.full(n_mod, np.nan, dtype=np.float32)
    oof_strawman = np.full(n_mod, np.nan, dtype=np.float32)
    oof_p_arch: np.ndarray | None = None
    disc_gmm_ts_d: list[int] = []
    disc_gmm_ts_s: list[int] = []
    disc_gmm_ts_lbl: list[int] = []

    for ty in test_years:
        tf = time.perf_counter()
        ty_start_d = _first_day_ge(dates, dt.date(ty, 1, 1))
        train_end_d = ty_start_d - EMBARGO_DAYS - 1

        tr_mask = (d_mod <= train_end_d) & elig_mod & (~cooldown_mod)
        te_mask = (year_mod == ty) & elig_mod
        tr_ev_idx = np.flatnonzero(tr_mask & (onset_up_mod == 1))
        Z_ev = np.array(Z_gmm[tr_ev_idx], dtype=np.float32, copy=True)

        if K_frozen is None:
            best_bic = float("inf")
            best_k = 5
            best_gmm = None
            for k_cand in range(3, 9):
                g_cand = GaussianMixture(
                    n_components=k_cand, covariance_type="diag", n_init=5, max_iter=200, random_state=SEED_MAIN,
                )
                g_cand.fit(Z_ev)
                bic_val = float(g_cand.bic(Z_ev))
                bic_table_2012[f"K={k_cand}"] = round(bic_val, 1)
                if bic_val < best_bic:
                    best_bic, best_k, best_gmm = bic_val, k_cand, g_cand
            K_frozen = best_k
            gmm_cur = best_gmm
            assert gmm_cur is not None
            centroids_cur = gmm_cur.means_.copy()
            oof_p_arch = np.full((n_mod, K_frozen), np.nan, dtype=np.float32)
            fold_stability.append({
                "test_year": ty, "train_end_date": str(dates[train_end_d]),
                "n_train_rows": int(tr_mask.sum()), "n_train_onsets": int(len(tr_ev_idx)),
                "K_frozen": K_frozen, "ari_overlap": None, "centroid_l2_drift": None,
            })
            print(f"  [GMM 2012 BIC] {bic_table_2012} -> FROZEN K={K_frozen}", flush=True)
        else:
            gmm_raw = GaussianMixture(
                n_components=K_frozen, covariance_type="diag", n_init=5, max_iter=200, random_state=SEED_MAIN + ty,
            )
            gmm_raw.fit(Z_ev)
            assert prev_centroids is not None and prev_gmm_model is not None and prev_train_ev_idx is not None
            dist_mat = np.linalg.norm(prev_centroids[:, None, :] - gmm_raw.means_[None, :, :], axis=2)
            row_ind, col_ind = linear_sum_assignment(dist_mat)
            inv_perm = np.empty(K_frozen, dtype=np.int32)
            for r_i, c_i in zip(row_ind, col_ind):
                inv_perm[c_i] = r_i
            centroids_cur = gmm_raw.means_[col_ind].copy()
            drift = float(np.mean(np.linalg.norm(centroids_cur - prev_centroids, axis=1)))
            Z_ov = np.array(Z_gmm[prev_train_ev_idx], dtype=np.float32, copy=True)
            ari = float(adjusted_rand_score(prev_gmm_model.predict(Z_ov), inv_perm[gmm_raw.predict(Z_ov)]))
            del Z_ov

            gmm_cur = gmm_raw
            gmm_cur.weights_ = gmm_raw.weights_[col_ind]
            gmm_cur.means_ = gmm_raw.means_[col_ind]
            gmm_cur.covariances_ = gmm_raw.covariances_[col_ind]
            gmm_cur.precisions_cholesky_ = gmm_raw.precisions_cholesky_[col_ind]
            fold_stability.append({
                "test_year": ty, "train_end_date": str(dates[train_end_d]),
                "n_train_rows": int(tr_mask.sum()), "n_train_onsets": int(len(tr_ev_idx)),
                "K_frozen": K_frozen, "ari_overlap": round(ari, 4), "centroid_l2_drift": round(drift, 4),
            })

        ev_arch = gmm_cur.predict(Z_ev)
        del Z_ev
        if ty == 2019:
            disc_gmm_ts_d = [int(d_mod[i]) for i in tr_ev_idx]
            disc_gmm_ts_s = [int(s_mod[i]) for i in tr_ev_idx]
            disc_gmm_ts_lbl = [int(x) for x in ev_arch]

        prev_centroids = centroids_cur
        prev_gmm_model = gmm_cur
        prev_train_ev_idx = tr_ev_idx

        tr_idx = np.flatnonzero(tr_mask)
        y_tr = np.zeros(len(tr_idx), dtype=np.int32)
        y_tr[onset_up_mod[tr_idx] == 1] = ev_arch + 1

        # To keep RSS strictly < 3.5 GiB on late expanding folds (2022-2024: up to 8M rows),
        # keep ALL positive onset events + deterministic stratified subsample of negative rows (max 3.5M total)
        # with exact prior-odds logit offset calibration so P(y=k | x) stays 100% calibrated!
        neg_pos = np.flatnonzero(y_tr == 0)
        pos_pos = np.flatnonzero(y_tr > 0)
        max_neg = 3_000_000
        prior_scale_neg = 1.0
        if len(neg_pos) > max_neg:
            rng_sub = np.random.default_rng(SEED_MAIN + 5000 + ty)
            keep_neg = rng_sub.choice(neg_pos, size=max_neg, replace=False)
            keep_all = np.sort(np.concatenate([pos_pos, keep_neg]))
            prior_scale_neg = float(len(neg_pos)) / float(max_neg)
            tr_fit_idx = tr_idx[keep_all]
            y_fit = y_tr[keep_all]
        else:
            tr_fit_idx = tr_idx
            y_fit = y_tr

        X_tr = np.array(X_feat[tr_fit_idx], dtype=np.float32, copy=True)
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=1 + K_frozen, n_estimators=180,
            learning_rate=0.05, num_leaves=31, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, max_bin=127,
            n_jobs=8, random_state=SEED_MAIN + ty, verbose=-1,
        )
        clf.fit(X_tr, y_fit)
        del X_tr
        gc.collect()

        te_idx = np.flatnonzero(te_mask)
        X_te = np.array(X_feat[te_idx], dtype=np.float32, copy=True)
        proba = clf.predict_proba(X_te).astype(np.float64)
        del X_te, clf
        if prior_scale_neg > 1.0:
            # Exact Bayes prior correction: multiply class-0 likelihood by prior_scale_neg and renormalize!
            proba[:, 0] *= prior_scale_neg
            proba /= proba.sum(axis=1, keepdims=True)
        proba32 = proba.astype(np.float32)
        oof_p_any[te_idx] = 1.0 - proba32[:, 0]
        assert oof_p_arch is not None
        oof_p_arch[te_idx, :] = proba32[:, 1:]

        Z_te = np.array(Z_gmm[te_idx], dtype=np.float32, copy=True)
        d_sq = ((Z_te[:, None, :] - centroids_cur[None, :, :]) ** 2).sum(axis=2)
        oof_strawman[te_idx] = -np.sqrt(d_sq.min(axis=1)).astype(np.float32)
        del Z_te, proba, proba32
        gc.collect()

        print(f"  [Fold {ty}] tr_fit={len(tr_fit_idx):,}/{len(tr_idx):,} (onsets={len(tr_ev_idx):,}), te={len(te_idx):,}, ARI={fold_stability[-1]['ari_overlap']}, drift={fold_stability[-1]['centroid_l2_drift']} in {time.perf_counter()-tf:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    assert K_frozen is not None and oof_p_arch is not None and prev_centroids is not None
    arch_sigs: dict[str, Any] = {}
    for k in range(K_frozen):
        vec = prev_centroids[k]
        arch_sigs[f"A{k+1}"] = {
            "top_pos_z": {GMM_FEATURES[i]: round(float(vec[i]), 3) for i in np.argsort(-vec)[:5]},
            "top_neg_z": {GMM_FEATURES[i]: round(float(vec[i]), 3) for i in np.argsort(vec)[:5]},
        }
    del Z_gmm
    gc.collect()

    # 4 secondary representative event cells (binary LGBM, same expanding folds & max 3M neg cap)
    oof_extra: dict[str, np.ndarray] = {}
    for cname in EXTRA_CELL_NAMES:
        t_ex = time.perf_counter()
        yu_r = ev_npz[f"{cname}_y_up"][d_mod, s_mod]
        onu_r = ev_npz[f"{cname}_onset_up"][d_mod, s_mod]
        cd_r = (yu_r == 1) & (onu_r == 0)
        sc = np.full(n_mod, np.nan, dtype=np.float32)
        for ty in test_years:
            tr_ed = _first_day_ge(dates, dt.date(ty, 1, 1)) - EMBARGO_DAYS - 1
            tr_i = np.flatnonzero((d_mod <= tr_ed) & elig_mod & (~cd_r))
            y_b = onu_r[tr_i].astype(np.int32)
            neg_p = np.flatnonzero(y_b == 0)
            pos_p = np.flatnonzero(y_b == 1)
            if len(neg_p) > 2_500_000:
                keep = np.sort(np.concatenate([pos_p, np.random.default_rng(SEED_MAIN + 7000 + ty).choice(neg_p, 2_500_000, replace=False)]))
                tr_f, y_f = tr_i[keep], y_b[keep]
            else:
                tr_f, y_f = tr_i, y_b
            te_i = np.flatnonzero((year_mod == ty) & elig_mod)
            X_tr = np.array(X_feat[tr_f], dtype=np.float32, copy=True)
            clf_b = lgb.LGBMClassifier(
                objective="binary", n_estimators=120, learning_rate=0.05, num_leaves=31,
                min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                max_bin=127, n_jobs=8, random_state=SEED_MAIN + 900 + ty, verbose=-1,
            )
            clf_b.fit(X_tr, y_f)
            del X_tr
            X_te = np.array(X_feat[te_i], dtype=np.float32, copy=True)
            sc[te_i] = clf_b.predict_proba(X_te)[:, 1].astype(np.float32)
            del X_te, clf_b
            gc.collect()
        oof_extra[cname] = sc
        print(f"  [Secondary Event {cname}] 12 folds done in {time.perf_counter()-t_ex:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    # Control 1: Within-stock time shuffle of event labels (discovery 2013-2019)
    t_sh = time.perf_counter()
    rng_sh = np.random.default_rng(SEED_MAIN + 999)
    onset_shuf = onset_up_mod.copy()
    order_s = np.argsort(s_mod, kind="mergesort")
    s_sorted = s_mod[order_s]
    cuts_s = np.flatnonzero(np.diff(s_sorted) != 0) + 1
    for a, b in zip(np.concatenate([[0], cuts_s]), np.concatenate([cuts_s, [len(s_sorted)]])):
        idx_blk = order_s[a:b]
        if onset_shuf[idx_blk].any():
            onset_shuf[idx_blk] = rng_sh.permutation(onset_shuf[idx_blk])
    oof_shuf = np.full(n_mod, np.nan, dtype=np.float32)
    for ty in range(2013, 2020):
        tr_ed = _first_day_ge(dates, dt.date(ty, 1, 1)) - EMBARGO_DAYS - 1
        tr_i = np.flatnonzero((d_mod <= tr_ed) & elig_mod)
        y_b = onset_shuf[tr_i].astype(np.int32)
        neg_p = np.flatnonzero(y_b == 0)
        pos_p = np.flatnonzero(y_b == 1)
        if len(neg_p) > 2_500_000:
            keep = np.sort(np.concatenate([pos_p, np.random.default_rng(SEED_MAIN + 8000 + ty).choice(neg_p, 2_500_000, replace=False)]))
            tr_f, y_f = tr_i[keep], y_b[keep]
        else:
            tr_f, y_f = tr_i, y_b
        te_i = np.flatnonzero((year_mod == ty) & elig_mod)
        X_tr = np.array(X_feat[tr_f], dtype=np.float32, copy=True)
        clf_s = lgb.LGBMClassifier(
            objective="binary", n_estimators=120, learning_rate=0.05, num_leaves=31,
            min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            max_bin=127, n_jobs=8, random_state=SEED_MAIN + 1200 + ty, verbose=-1,
        )
        clf_s.fit(X_tr, y_f)
        del X_tr
        X_te = np.array(X_feat[te_i], dtype=np.float32, copy=True)
        oof_shuf[te_i] = clf_s.predict_proba(X_te)[:, 1].astype(np.float32)
        del X_te, clf_s
        gc.collect()
    print(f"  [Control 1 Time-Shuffle] 7 folds done in {time.perf_counter()-t_sh:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    # Close & remove temporary memmaps
    del X_feat
    gc.collect()
    for tmp_p in (x_mm_path, z_mm_path):
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass

    # Save OOF parquet (only >= 2013-01-01 rows)
    m_oof = year_mod >= 2013
    oof_idx = np.flatnonzero(m_oof)
    oof_dict: dict[str, Any] = {
        "date": [dates_mod[i] for i in oof_idx],
        "symbol": [syms_mod[i] for i in oof_idx],
        "day_id": d_mod[m_oof].astype(np.int32),
        "sym_id": s_mod[m_oof].astype(np.int32),
        "eligible_sig_t": elig_mod[m_oof],
        "p_any": oof_p_any[m_oof],
        "strawman_score": oof_strawman[m_oof],
        "shuf_score": oof_shuf[m_oof],
        "i060_A": i060_A_mod[m_oof],
        "i060_B": i060_B_mod[m_oof],
        "i060_C": i060_C_mod[m_oof],
        "y_up_prim": y_up_mod[m_oof],
        "y_dn_prim": y_dn_mod[m_oof],
    }
    for k in range(K_frozen):
        oof_dict[f"p_arch_{k+1}"] = oof_p_arch[m_oof, k]
    for cname in EXTRA_CELL_NAMES:
        oof_dict[f"extra_{cname}"] = oof_extra[cname][m_oof]
    pl.DataFrame(oof_dict).write_parquet(OOF_CACHE_PATH, compression="zstd")

    meta_b = {
        "case_control_5to1_disc": cc_summary,
        "gmm_bic_2012": bic_table_2012,
        "K_frozen": K_frozen,
        "fold_stability": fold_stability,
        "archetype_feature_signatures": arch_sigs,
        "disc_gmm_d": disc_gmm_ts_d,
        "disc_gmm_s": disc_gmm_ts_s,
        "disc_gmm_lbl": disc_gmm_ts_lbl,
    }
    STAGE_B_JSON.write_text(json.dumps(meta_b, indent=2, ensure_ascii=False), encoding="utf-8")
    del oof_p_any, oof_p_arch, oof_strawman, oof_shuf, oof_extra, ev_npz
    gc.collect()
    print(f"[Stage B] Done in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)
    return meta_b


# ---------------------------------------------------------------------------
# Descriptive DTW Naming & Pick/Lift Helpers
# ---------------------------------------------------------------------------

def _dtw_banded(a: np.ndarray, b: np.ndarray, band: int = 2) -> float:
    n = len(a)
    inf = 1e18
    prev = np.full(n + 1, inf, dtype=np.float64)
    curr = np.full(n + 1, inf, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr.fill(inf)
        j0, j1 = max(1, i - band), min(n, i + band)
        ai = a[i - 1]
        for j in range(j0, j1 + 1):
            curr[j] = (ai - b[j - 1]) ** 2 + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev
    return math.sqrt(prev[n])


def run_descriptive_dtw_naming(
    mkt: MarketMatrices,
    disc_d: list[int],
    disc_s: list[int],
    disc_lbl: list[int],
    K_frozen: int,
    *,
    max_sample: int = 20_000,
    seed: int = SEED_MAIN,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    adj_c = (mkt.close_px * mkt.adj_factor).astype(np.float32)
    for d in range(1, adj_c.shape[0]):
        m_na = ~mkt.tradable[d, :]
        adj_c[d, m_na] = adj_c[d - 1, m_na]

    valid = [(d, s, lbl) for d, s, lbl in zip(disc_d, disc_s, disc_lbl) if d >= 60]
    rng = np.random.default_rng(seed)
    if len(valid) > max_sample:
        idx = rng.choice(len(valid), size=max_sample, replace=False)
        sample = [valid[int(i)] for i in idx]
    else:
        sample = valid

    paa_paths, gmm_ids = [], []
    for d, s, lbl in sample:
        seg = adj_c[d - 59 : d + 1, s].astype(np.float64)
        if not np.all(np.isfinite(seg)) or seg[0] <= 0.0:
            continue
        lp = np.log(seg / seg[0])
        sd = float(np.std(lp))
        np_p = (lp - float(np.mean(lp))) / sd if sd > 1e-6 else np.zeros(60)
        paa_paths.append(np_p.reshape(20, 3).mean(axis=1))
        gmm_ids.append(lbl)
    del adj_c

    P = np.vstack(paa_paths)
    gmm_arr = np.array(gmm_ids, dtype=np.int32)
    profiles: dict[str, Any] = {}
    for k in range(K_frozen):
        mk = gmm_arr == k
        if mk.sum() == 0:
            continue
        mp = P[mk].mean(axis=0)
        e, m, l, end_z = float(mp[:7].mean()), float(mp[7:14].mean()), float(mp[14:].mean()), float(mp[-1])
        if l > e + 0.5 and end_z > 0.8:
            lbl_s = "Uptrend / Breakout"
        elif e > l + 0.5 and end_z < -0.5:
            lbl_s = "Downtrend / Oversold Rebound"
        elif m > e + 0.3 and m > l + 0.2:
            lbl_s = "Prior Surge + Pullback"
        elif abs(e - l) <= 0.4 and abs(m - l) <= 0.4:
            lbl_s = "Sideways / Base Consolidation"
        else:
            lbl_s = "V-Shape / Transitional Base"
        profiles[f"A{k+1}"] = {
            "n_sampled": int(mk.sum()), "early_z": round(e, 3), "mid_z": round(m, 3),
            "late_z": round(l, 3), "end_z": round(end_z, 3), "dtw_shape_label": lbl_s,
        }

    n_piv = min(600, len(P))
    P_piv = P[rng.choice(len(P), size=n_piv, replace=False)]
    med_idx = [0]
    for _ in range(1, K_frozen):
        dists = np.array([min(_dtw_banded(P_piv[i], P_piv[m], 2) for m in med_idx) for i in range(n_piv)])
        med_idx.append(int(np.argmax(dists)))
    medoids = P_piv[med_idx].copy()
    for _ in range(3):
        ap = np.array([int(np.argmin([_dtw_banded(P_piv[i], medoids[c], 2) for c in range(K_frozen)])) for i in range(n_piv)])
        for c in range(K_frozen):
            mc = np.flatnonzero(ap == c)
            if len(mc) > 0:
                medoids[c] = P_piv[mc].mean(axis=0)
    n_ev = min(4000, len(P))
    dtw_a = np.array([int(np.argmin([_dtw_banded(P[i], medoids[c], 2) for c in range(K_frozen)])) for i in range(n_ev)], dtype=np.int32)
    ari = float(adjusted_rand_score(gmm_arr[:n_ev], dtw_a))
    print(f"  [DTW naming] sampled={len(P):,}, ARI(DTW, GMM)={ari:.3f} in {time.perf_counter()-t0:.1f}s", flush=True)
    return {"n_sampled": int(len(P)), "n_dtw_eval": int(n_ev), "ari_dtw_vs_gmm": round(ari, 4), "archetype_profiles": profiles}


def build_top_n_picks(day_ids: np.ndarray, sym_ids: np.ndarray, scores: np.ndarray, elig_mask: np.ndarray, N: int) -> dict[int, list[int]]:
    ok = elig_mask & np.isfinite(scores)
    d_ok, s_ok, sc_ok = day_ids[ok], sym_ids[ok], scores[ok]
    order = np.lexsort((-sc_ok, d_ok))
    d_s, s_s = d_ok[order], s_ok[order]
    picks: dict[int, list[int]] = {}
    if len(d_s) == 0:
        return picks
    cuts = np.flatnonzero(np.diff(d_s) != 0) + 1
    for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(d_s)]])):
        picks[int(d_s[a])] = [int(x) for x in s_s[a : min(a + N, b)]]
    return picks


def build_binary_rule_picks(day_ids: np.ndarray, sym_ids: np.ndarray, rule_mask: np.ndarray, elig_mask: np.ndarray) -> dict[int, list[int]]:
    ok = elig_mask & rule_mask
    d_ok, s_ok = day_ids[ok], sym_ids[ok]
    picks: dict[int, list[int]] = {}
    if len(d_ok) == 0:
        return picks
    order = np.argsort(d_ok, kind="mergesort")
    d_s, s_s = d_ok[order], s_ok[order]
    cuts = np.flatnonzero(np.diff(d_s) != 0) + 1
    for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(d_s)]])):
        picks[int(d_s[a])] = [int(x) for x in s_s[a:b]]
    return picks


def compute_lift_stats_for_picks(
    picks: dict[int, list[int]],
    y_up_mat: np.ndarray,
    y_dn_mat: np.ndarray,
    elig_entry_mat: np.ndarray,
    day_range: tuple[int, int],
    *,
    exclude_bse: bool = False,
    bse_arr: np.ndarray | None = None,
) -> dict[str, Any]:
    d0, d1 = day_range
    em = elig_entry_mat[d0 : d1 + 1, :].copy()
    if exclude_bse and bse_arr is not None:
        em[:, bse_arr] = False
    n_base = int(em.sum())
    base_up = float(y_up_mat[d0 : d1 + 1, :][em].mean()) if n_base > 0 else float("nan")
    base_dn = float(y_dn_mat[d0 : d1 + 1, :][em].mean()) if n_base > 0 else float("nan")

    up_hits = dn_hits = n_fill = n_raw = 0
    for d in range(d0, d1 + 1):
        for s in picks.get(d, []):
            if exclude_bse and bse_arr is not None and bse_arr[s]:
                continue
            n_raw += 1
            if elig_entry_mat[d, s]:
                n_fill += 1
                up_hits += int(y_up_mat[d, s])
                dn_hits += int(y_dn_mat[d, s])
    top_up = up_hits / max(n_fill, 1)
    top_dn = dn_hits / max(n_fill, 1)
    up_lift = top_up / max(base_up, 1e-12)
    dn_lift = top_dn / max(base_dn, 1e-12)
    return {
        "n_picks_raw": int(n_raw), "n_picks_fillable": int(n_fill),
        "base_up_rate": round(base_up, 5), "base_dn_rate": round(base_dn, 5),
        "top_up_rate": round(top_up, 5), "top_dn_rate": round(top_dn, 5),
        "up_lift": round(up_lift, 4), "dn_lift": round(dn_lift, 4),
        "up_down_lift_ratio": round(up_lift / max(dn_lift, 1e-12), 4),
    }


# ---------------------------------------------------------------------------
# Stage C: Portfolio Simulation, I060, Controls, L1 Incremental Check (RSS ~ 2.5 GiB)
# ---------------------------------------------------------------------------

def run_stage_c(meta_a: dict[str, Any], meta_b: dict[str, Any], prereg_sha: str, t_start: float) -> None:
    print(f"[Stage C] Loading slim market + OOF predictions (RSS={tree_rss_gib():.2f} GiB)...", flush=True)
    mkt, sym_to_idx, date_to_idx, elig_sig, elig_entry, vol_t, amt_t = load_slim_market()
    dates = mkt.dates
    d_2013_s = _first_day_ge(dates, dt.date(2013, 1, 1))
    d_2019_e = _last_day_le(dates, dt.date(2019, 12, 31))
    d_2020_s = _first_day_ge(dates, dt.date(2020, 1, 1))
    d_2024_e = _last_day_le(dates, dt.date(2024, 12, 31))

    ev_npz = np.load(STAGE_A_NPZ)
    prim_y_up = ev_npz["prim_y_up"]
    prim_y_dn = ev_npz["prim_y_dn"]

    oof = pl.read_parquet(OOF_CACHE_PATH)
    assert_max_date_le_2024(oof, "stageC_oof", "date")
    d_oof = oof["day_id"].to_numpy()
    s_oof = oof["sym_id"].to_numpy()
    elig_oof = oof["eligible_sig_t"].fill_null(False).to_numpy().astype(bool, copy=False)
    p_any = oof["p_any"].to_numpy()
    straw_sc = oof["strawman_score"].to_numpy()
    shuf_sc = oof["shuf_score"].to_numpy()
    i060_A = oof["i060_A"].fill_null(False).to_numpy()
    i060_B = oof["i060_B"].fill_null(False).to_numpy()
    i060_C = oof["i060_C"].fill_null(False).to_numpy()
    K_frozen = int(meta_b["K_frozen"])
    p_arch_cols = [oof[f"p_arch_{k+1}"].to_numpy() for k in range(K_frozen)]
    extra_sc = {cn: oof[f"extra_{cn}"].to_numpy() for cn in EXTRA_CELL_NAMES}
    del oof
    gc.collect()

    # Descriptive DTW naming
    dtw_summary = run_descriptive_dtw_naming(
        mkt, meta_b["disc_gmm_d"], meta_b["disc_gmm_s"], meta_b["disc_gmm_lbl"], K_frozen,
        max_sample=20_000, seed=SEED_MAIN,
    )

    # Honest full trial count per PREREG.md & §6 item 5
    M_full = 21 * 3 * 6 * (1 + K_frozen) + 7

    # Benchmarks
    ew_disc = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2013_s, end_day=d_2019_e, H=10, exclude_bse=False)
    ew_rep_full = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2020_s, end_day=d_2024_e, H=10, exclude_bse=False)
    ew_rep_exbse = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2020_s, end_day=d_2024_e, H=10, exclude_bse=True)
    idx_disc = load_index_benchmarks_aligned(dates[d_2013_s : d_2019_e + 1])
    idx_rep = load_index_benchmarks_aligned(dates[d_2020_s : d_2024_e + 1])

    picks_by_N = {N: build_top_n_picks(d_oof, s_oof, p_any, elig_oof, N) for N in (10, 20, 30)}
    picks_prim = picks_by_N[20]

    # VolMatched_Rand across 3 execution lenses
    vm_disc_lenses, vm_rep_full_lenses, vm_rep_exbse_lenses = {}, {}, {}
    for lens in (LENS_EXEC_V2, LENS_VWAP5, LENS_NEARLIMIT50):
        vm_disc_lenses[lens.name] = build_vol_matched_random_benchmark(
            mkt, picks_prim, elig_sig, vol_t, amt_t,
            start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens,
            exclude_bse=False, B_rand=50, seed=SEED_MAIN + 101,
        )
        vm_rep_full_lenses[lens.name] = build_vol_matched_random_benchmark(
            mkt, picks_prim, elig_sig, vol_t, amt_t,
            start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens,
            exclude_bse=False, B_rand=50, seed=SEED_MAIN + 202,
        )
        vm_rep_exbse_lenses[lens.name] = build_vol_matched_random_benchmark(
            mkt, picks_prim, elig_sig, vol_t, amt_t,
            start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens,
            exclude_bse=True, B_rand=50, seed=SEED_MAIN + 303,
        )

    # Primary portfolio across 3 execution lenses & all period lenses
    primary_results: dict[str, Any] = {"discovery_2013_2019": {}, "replication_2020_2024": {}}
    prim_disc_excess_vm_v2 = None

    for lens in (LENS_EXEC_V2, LENS_VWAP5, LENS_NEARLIMIT50):
        s_d = simulate_portfolio(mkt, picks_prim, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens)
        vm_d = vm_disc_lenses[lens.name]["daily_ret_mean"]
        const_d = s_d["avg_exposure"] * ew_disc["EW_Universe_Net"]
        if lens.name == "EXEC_v2":
            prim_disc_excess_vm_v2 = s_d["daily_ret"] - vm_d
        primary_results["discovery_2013_2019"][lens.name] = {
            "avg_exposure": round(s_d["avg_exposure"], 4), "fill_rate": round(s_d["fill_rate"], 4),
            "n_entered": s_d["n_entered"], "n_stale_exits": s_d["n_stale_exits"],
            "mean_trade_net_ret_bp": round(s_d["mean_trade_net_ret"] * 1e4, 2),
            "vs_VolMatched_Rand": summarize_by_lenses(s_d["dates"], s_d["daily_ret"], vm_d, span="discovery"),
            "vs_Const_ebar": summarize_by_lenses(s_d["dates"], s_d["daily_ret"], const_d, span="discovery"),
            "vs_MicroCap_Q1": summarize_by_lenses(s_d["dates"], s_d["daily_ret"], ew_disc["MicroCap_Q1_Net"], span="discovery"),
            "vs_EW_Universe": summarize_by_lenses(s_d["dates"], s_d["daily_ret"], ew_disc["EW_Universe_Net"], span="discovery"),
        }

        s_rf = simulate_portfolio(mkt, picks_prim, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False)
        s_rx = simulate_portfolio(mkt, picks_prim, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True)
        vm_rf, vm_rx = vm_rep_full_lenses[lens.name]["daily_ret_mean"], vm_rep_exbse_lenses[lens.name]["daily_ret_mean"]
        primary_results["replication_2020_2024"][lens.name] = {
            "full_and_ex_ep": {
                "avg_exposure": round(s_rf["avg_exposure"], 4), "fill_rate": round(s_rf["fill_rate"], 4),
                "n_entered": s_rf["n_entered"], "n_stale_exits": s_rf["n_stale_exits"],
                "mean_trade_net_ret_bp": round(s_rf["mean_trade_net_ret"] * 1e4, 2),
                "vs_VolMatched_Rand": summarize_by_lenses(s_rf["dates"], s_rf["daily_ret"], vm_rf, span="replication"),
                "vs_Const_ebar": summarize_by_lenses(s_rf["dates"], s_rf["daily_ret"], s_rf["avg_exposure"] * ew_rep_full["EW_Universe_Net"], span="replication"),
                "vs_MicroCap_Q1": summarize_by_lenses(s_rf["dates"], s_rf["daily_ret"], ew_rep_full["MicroCap_Q1_Net"], span="replication"),
                "vs_EW_Universe": summarize_by_lenses(s_rf["dates"], s_rf["daily_ret"], ew_rep_full["EW_Universe_Net"], span="replication"),
            },
            "ex_bse": {
                "avg_exposure": round(s_rx["avg_exposure"], 4), "fill_rate": round(s_rx["fill_rate"], 4),
                "n_entered": s_rx["n_entered"],
                "vs_VolMatched_Rand": summarize_by_lenses(s_rx["dates"], s_rx["daily_ret"], vm_rx, span="replication"),
                "vs_Const_ebar": summarize_by_lenses(s_rx["dates"], s_rx["daily_ret"], s_rx["avg_exposure"] * ew_rep_exbse["EW_Universe_Net"], span="replication"),
                "vs_MicroCap_Q1": summarize_by_lenses(s_rx["dates"], s_rx["daily_ret"], ew_rep_exbse["MicroCap_Q1_Net"], span="replication"),
            },
        }

    # Stale-haircut sensitivity
    stale_sens = {}
    for hc in (0.0, 0.50, 0.90):
        ln = ExecLens(name=f"hc_{int(hc*100)}", stale_days=60, stale_haircut=hc)
        sd_h = simulate_portfolio(mkt, picks_prim, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=ln)
        sr_h = simulate_portfolio(mkt, picks_prim, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=ln)
        stale_sens[f"hc_{int(hc*100)}pct"] = {
            "disc_log_growth_pct": summarize_return_curve(sd_h["dates"], sd_h["daily_ret"])["log_growth_pct"],
            "disc_n_stale": sd_h["n_stale_exits"],
            "rep_log_growth_pct": summarize_return_curve(sr_h["dates"], sr_h["daily_ret"])["log_growth_pct"],
            "rep_n_stale": sr_h["n_stale_exits"],
        }

    benchmarks_summary = {
        "discovery_2013_2019": {
            "VolMatched_Rand_EXEC_v2": summarize_by_lenses(dates[d_2013_s : d_2019_e + 1], vm_disc_lenses["EXEC_v2"]["daily_ret_mean"], span="discovery"),
            "EW_Universe_Net": summarize_by_lenses(dates[d_2013_s : d_2019_e + 1], ew_disc["EW_Universe_Net"], span="discovery"),
            "MicroCap_Q1_Net": summarize_by_lenses(dates[d_2013_s : d_2019_e + 1], ew_disc["MicroCap_Q1_Net"], span="discovery"),
            **{k: summarize_by_lenses(dates[d_2013_s : d_2019_e + 1], v, span="discovery") for k, v in idx_disc.items()},
        },
        "replication_2020_2024": {
            "VolMatched_Rand_EXEC_v2": summarize_by_lenses(dates[d_2020_s : d_2024_e + 1], vm_rep_full_lenses["EXEC_v2"]["daily_ret_mean"], span="replication"),
            "EW_Universe_Net": summarize_by_lenses(dates[d_2020_s : d_2024_e + 1], ew_rep_full["EW_Universe_Net"], span="replication"),
            "MicroCap_Q1_Net": summarize_by_lenses(dates[d_2020_s : d_2024_e + 1], ew_rep_full["MicroCap_Q1_Net"], span="replication"),
            **{k: summarize_by_lenses(dates[d_2020_s : d_2024_e + 1], v, span="replication") for k, v in idx_rep.items()},
        },
    }

    prim_lift_disc = compute_lift_stats_for_picks(picks_prim, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e))
    prim_lift_rep = compute_lift_stats_for_picks(picks_prim, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e))
    prim_lift_rep_exbse = compute_lift_stats_for_picks(
        picks_prim, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e), exclude_bse=True, bse_arr=mkt.is_bse_sym_arr,
    )

    # 18-cell N x Exit surface + K archetype sleeves + 4 secondary events
    rw_names: list[str] = []
    rw_cols: list[np.ndarray] = []
    surface_N_exit = []
    vm_d_base, vm_r_base = vm_disc_lenses["EXEC_v2"]["daily_ret_mean"], vm_rep_full_lenses["EXEC_v2"]["daily_ret_mean"]
    for N_sz in (10, 20, 30):
        for ex_sp in EXIT_SPECS:
            sd = simulate_portfolio(mkt, picks_by_N[N_sz], start_day=d_2013_s, end_day=d_2019_e, N_slots=N_sz, exit_spec=ex_sp, lens=LENS_EXEC_V2)
            sr = simulate_portfolio(mkt, picks_by_N[N_sz], start_day=d_2020_s, end_day=d_2024_e, N_slots=N_sz, exit_spec=ex_sp, lens=LENS_EXEC_V2)
            rw_names.append(f"Primary_N{N_sz}_{ex_sp.name}")
            rw_cols.append(sd["daily_ret"] - vm_d_base)
            surface_N_exit.append({
                "spec": f"Primary_N{N_sz}_{ex_sp.name}", "N": N_sz, "exit": ex_sp.name,
                "disc_avg_exp": round(sd["avg_exposure"], 4),
                "disc_summary": summarize_return_curve(sd["dates"], sd["daily_ret"], vm_d_base, lag=10),
                "rep_summary": summarize_return_curve(sr["dates"], sr["daily_ret"], vm_r_base, lag=10),
            })

    archetype_sleeves = []
    for k in range(K_frozen):
        pk_k = build_top_n_picks(d_oof, s_oof, p_arch_cols[k], elig_oof, 20)
        vm_kd = build_vol_matched_random_benchmark(
            mkt, pk_k, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
            N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 400 + k,
        )["daily_ret_mean"]
        vm_kr = build_vol_matched_random_benchmark(
            mkt, pk_k, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
            N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 500 + k,
        )["daily_ret_mean"]
        sd = simulate_portfolio(mkt, pk_k, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2)
        sr = simulate_portfolio(mkt, pk_k, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2)
        rw_names.append(f"Archetype_A{k+1}_N20_TimeStop")
        rw_cols.append(sd["daily_ret"] - vm_kd)
        archetype_sleeves.append({
            "archetype": f"A{k+1}",
            "dtw_label": dtw_summary["archetype_profiles"].get(f"A{k+1}", {}).get("dtw_shape_label", "N/A"),
            "lift_disc": compute_lift_stats_for_picks(pk_k, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e)),
            "lift_rep": compute_lift_stats_for_picks(pk_k, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e)),
            "disc_vs_vm": summarize_return_curve(sd["dates"], sd["daily_ret"], vm_kd, lag=10),
            "rep_vs_vm": summarize_return_curve(sr["dates"], sr["daily_ret"], vm_kr, lag=10),
        })

    secondary_events_eval = []
    for cname in EXTRA_CELL_NAMES:
        H_c = EXTRA_CELL_H[cname]
        ex_c = ExitSpec(name="TimeStop", H=H_c)
        pk_c = build_top_n_picks(d_oof, s_oof, extra_sc[cname], elig_oof, 20)
        vm_cd = build_vol_matched_random_benchmark(
            mkt, pk_c, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
            N_slots=20, exit_spec=ex_c, lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 700,
        )["daily_ret_mean"]
        vm_cr = build_vol_matched_random_benchmark(
            mkt, pk_c, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
            N_slots=20, exit_spec=ex_c, lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 750,
        )["daily_ret_mean"]
        sd = simulate_portfolio(mkt, pk_c, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=ex_c, lens=LENS_EXEC_V2)
        sr = simulate_portfolio(mkt, pk_c, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=ex_c, lens=LENS_EXEC_V2)
        yu_c, yd_c = ev_npz[f"{cname}_y_up"], ev_npz[f"{cname}_y_dn"]
        rw_names.append(f"Event_{cname}_N20_TimeStop")
        rw_cols.append(sd["daily_ret"] - vm_cd)
        secondary_events_eval.append({
            "cell": cname, "H": H_c,
            "lift_disc": compute_lift_stats_for_picks(pk_c, yu_c, yd_c, elig_entry, (d_2013_s, d_2019_e)),
            "lift_rep": compute_lift_stats_for_picks(pk_c, yu_c, yd_c, elig_entry, (d_2020_s, d_2024_e)),
            "disc_vs_vm": summarize_return_curve(sd["dates"], sd["daily_ret"], vm_cd, lag=H_c),
            "rep_vs_vm": summarize_return_curve(sr["dates"], sr["daily_ret"], vm_cr, lag=H_c),
        })

    # Amendment v0.2a (I060): 7-spec conjunction test
    print("[Stage C] Evaluating Amendment v0.2a (I060) 7-spec conjunction test...", flush=True)
    i060_masks = [
        ("A_Uptrend", i060_A), ("B_VolBurst20", i060_B), ("C_QuietPullback", i060_C),
        ("AB_Uptrend_VolBurst", i060_A & i060_B), ("AC_Uptrend_Pullback", i060_A & i060_C),
        ("BC_VolBurst_Pullback", i060_B & i060_C), ("ABC_Conjunction", i060_A & i060_B & i060_C),
    ]
    i060_results = []
    i060_abc_pass_detail: dict[str, Any] = {}
    for sp_name, mask_sp in i060_masks:
        pk_sp = build_binary_rule_picks(d_oof, s_oof, mask_sp, elig_oof)
        lift_d = compute_lift_stats_for_picks(pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e))
        lift_r = compute_lift_stats_for_picks(pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e))
        lift_rx = compute_lift_stats_for_picks(
            pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e), exclude_bse=True, bse_arr=mkt.is_bse_sym_arr,
        )
        lens_d, lens_rf, lens_rx = {}, {}, {}
        ex_d_v2 = None
        n_b = 50 if sp_name == "ABC_Conjunction" else 20
        for lens in (LENS_EXEC_V2, LENS_VWAP5, LENS_NEARLIMIT50):
            vm_d = build_vol_matched_random_benchmark(
                mkt, pk_sp, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False,
                dynamic_n_when_exceeds=True, B_rand=n_b, seed=SEED_MAIN + 600,
            )["daily_ret_mean"]
            vm_rf = build_vol_matched_random_benchmark(
                mkt, pk_sp, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False,
                dynamic_n_when_exceeds=True, B_rand=n_b, seed=SEED_MAIN + 610,
            )["daily_ret_mean"]
            vm_rx = build_vol_matched_random_benchmark(
                mkt, pk_sp, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True,
                dynamic_n_when_exceeds=True, B_rand=n_b, seed=SEED_MAIN + 620,
            )["daily_ret_mean"]
            sd = simulate_portfolio(mkt, pk_sp, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, dynamic_n_when_exceeds=True)
            srf = simulate_portfolio(mkt, pk_sp, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, dynamic_n_when_exceeds=True)
            srx = simulate_portfolio(mkt, pk_sp, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True, dynamic_n_when_exceeds=True)
            if lens.name == "EXEC_v2":
                ex_d_v2 = sd["daily_ret"] - vm_d
            lens_d[lens.name] = {
                "avg_exposure": round(sd["avg_exposure"], 4),
                "vs_VolMatched_Rand": summarize_by_lenses(sd["dates"], sd["daily_ret"], vm_d, span="discovery"),
                "vs_Const_ebar": summarize_return_curve(sd["dates"], sd["daily_ret"], sd["avg_exposure"] * ew_disc["EW_Universe_Net"], lag=10),
                "vs_MicroCap_Q1": summarize_return_curve(sd["dates"], sd["daily_ret"], ew_disc["MicroCap_Q1_Net"], lag=10),
            }
            lens_rf[lens.name] = {
                "avg_exposure": round(srf["avg_exposure"], 4),
                "vs_VolMatched_Rand": summarize_by_lenses(srf["dates"], srf["daily_ret"], vm_rf, span="replication"),
                "vs_Const_ebar": summarize_return_curve(srf["dates"], srf["daily_ret"], srf["avg_exposure"] * ew_rep_full["EW_Universe_Net"], lag=10),
                "vs_MicroCap_Q1": summarize_return_curve(srf["dates"], srf["daily_ret"], ew_rep_full["MicroCap_Q1_Net"], lag=10),
            }
            lens_rx[lens.name] = {
                "avg_exposure": round(srx["avg_exposure"], 4),
                "vs_VolMatched_Rand": summarize_by_lenses(srx["dates"], srx["daily_ret"], vm_rx, span="replication"),
            }
        assert ex_d_v2 is not None
        rw_names.append(f"I060_{sp_name}")
        rw_cols.append(ex_d_v2)
        i060_results.append({
            "spec": sp_name,
            "disc_active_days": sum(1 for d in range(d_2013_s, d_2019_e + 1) if len(pk_sp.get(d, [])) > 0),
            "disc_mean_picks_per_day": round(float(np.mean([len(pk_sp.get(d, [])) for d in range(d_2013_s, d_2019_e + 1)])), 2),
            "rep_active_days": sum(1 for d in range(d_2020_s, d_2024_e + 1) if len(pk_sp.get(d, [])) > 0),
            "rep_mean_picks_per_day": round(float(np.mean([len(pk_sp.get(d, [])) for d in range(d_2020_s, d_2024_e + 1)])), 2),
            "lift_disc": lift_d, "lift_rep": lift_r, "lift_rep_exbse": lift_rx,
            "disc_lenses": lens_d, "rep_full_lenses": lens_rf, "rep_exbse_lenses": lens_rx,
        })
        if sp_name == "ABC_Conjunction":
            bp = stationary_block_bootstrap_p(ex_d_v2, B=5000, mean_block=20.0, seed=SEED_MAIN + 601)
            dsr_a = deflated_sharpe_ratio(ex_d_v2, n_trials=M_full)
            df_v = lens_d["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
            dx_v = lens_d["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2015"]
            rx_v = lens_rx["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
            re_v = lens_rf["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2024_09_11"]
            p1 = (df_v["excess_hac_t"] is not None and df_v["excess_hac_t"] > 2.0 and bp < 0.05)
            p2 = (lens_d["EXEC_v2"]["vs_MicroCap_Q1"]["excess_arith_bp_d"] > 0 and lens_d["EXEC_v2"]["vs_Const_ebar"]["excess_arith_bp_d"] > 0)
            p3 = (dx_v["excess_hac_t"] is not None and dx_v["excess_hac_t"] > 1.5 and dx_v["excess_arith_bp_d"] > 0)
            p4 = (lift_d["up_down_lift_ratio"] > 1.25)
            p5 = (dsr_a["dsr_z"] > 0.0)
            p6 = (
                rx_v["excess_hac_t"] is not None and rx_v["excess_hac_t"] > 1.5 and rx_v["excess_arith_bp_d"] > 0
                and re_v["excess_hac_t"] is not None and re_v["excess_hac_t"] > 1.5 and re_v["excess_arith_bp_d"] > 0
            )
            i060_abc_pass_detail = {
                "boot_p": round(bp, 4), "dsr_M_full": dsr_a,
                "rule_1": bool(p1), "rule_2": bool(p2), "rule_3": bool(p3),
                "rule_4": bool(p4), "rule_5": bool(p5), "rule_6": bool(p6),
                "all_6_pass": bool(p1 and p2 and p3 and p4 and p5 and p6),
            }
            print(f"  [I060 ABC] lift_ratio={lift_d['up_down_lift_ratio']:.3f}, ex_vm={df_v['excess_arith_bp_d']}bp/d (t={df_v['excess_hac_t']}, boot_p={bp:.4f}), all_6_pass={i060_abc_pass_detail['all_6_pass']}", flush=True)

    # Romano–Wolf & Primary Pass Verdict
    X_rw = np.column_stack(rw_cols)
    M_evaluated = X_rw.shape[1]
    rw_p = romano_wolf_stepdown_stationary(X_rw, B=5000, mean_block=20.0, seed=SEED_MAIN + 888)
    rw_table = [
        {"spec": nm, "disc_excess_bp_d": round(float(np.mean(X_rw[:, i]) * 1e4), 2), "disc_hac_t": round(float(hac_mean_t(X_rw[:, i], lag=10)["t"]), 3), "rw_p_adj": round(float(rw_p[i]), 4)}
        for i, nm in enumerate(rw_names)
    ]

    assert prim_disc_excess_vm_v2 is not None
    prim_boot_p = stationary_block_bootstrap_p(prim_disc_excess_vm_v2, B=5000, mean_block=20.0, seed=SEED_MAIN + 111)
    prim_dsr_full = deflated_sharpe_ratio(prim_disc_excess_vm_v2, n_trials=M_full)
    prim_dsr_eval = deflated_sharpe_ratio(prim_disc_excess_vm_v2, n_trials=M_evaluated)

    pd_v2 = primary_results["discovery_2013_2019"]["EXEC_v2"]
    pr_v2 = primary_results["replication_2020_2024"]["EXEC_v2"]
    r1 = (pd_v2["vs_VolMatched_Rand"]["full"]["excess_hac_t"] is not None and pd_v2["vs_VolMatched_Rand"]["full"]["excess_hac_t"] > 2.0 and prim_boot_p < 0.05)
    r2 = (pd_v2["vs_MicroCap_Q1"]["full"]["excess_arith_bp_d"] > 0 and pd_v2["vs_Const_ebar"]["full"]["excess_arith_bp_d"] > 0)
    r3 = (pd_v2["vs_VolMatched_Rand"]["ex_2015"]["excess_hac_t"] is not None and pd_v2["vs_VolMatched_Rand"]["ex_2015"]["excess_hac_t"] > 1.5 and pd_v2["vs_VolMatched_Rand"]["ex_2015"]["excess_arith_bp_d"] > 0)
    r4 = (prim_lift_disc["up_down_lift_ratio"] > 1.25)
    r5 = (prim_dsr_full["dsr_z"] > 0.0)
    r6 = (
        pr_v2["ex_bse"]["vs_VolMatched_Rand"]["full"]["excess_hac_t"] is not None and pr_v2["ex_bse"]["vs_VolMatched_Rand"]["full"]["excess_hac_t"] > 1.5 and pr_v2["ex_bse"]["vs_VolMatched_Rand"]["full"]["excess_arith_bp_d"] > 0
        and pr_v2["full_and_ex_ep"]["vs_VolMatched_Rand"]["ex_2024_09_11"]["excess_hac_t"] is not None and pr_v2["full_and_ex_ep"]["vs_VolMatched_Rand"]["ex_2024_09_11"]["excess_hac_t"] > 1.5 and pr_v2["full_and_ex_ep"]["vs_VolMatched_Rand"]["ex_2024_09_11"]["excess_arith_bp_d"] > 0
    )
    pass_verdict = {
        "M_full_honest_grid": int(M_full), "M_evaluated_rw_surface": int(M_evaluated),
        "M_full_formula": f"21 events × 3 N × 6 exits × (1 + {K_frozen} archetypes) + 7 I060 specs = {M_full}",
        "prim_boot_p": round(prim_boot_p, 4), "prim_dsr_M_full": prim_dsr_full, "prim_dsr_M_evaluated": prim_dsr_eval,
        "rule_1_disc_vm_t_gt2_and_boot_lt05": bool(r1), "rule_2_disc_pos_vs_microcap_and_const": bool(r2),
        "rule_3_disc_ex2015_t_gt15": bool(r3), "rule_4_up_down_lift_ratio_gt125": bool(r4),
        "rule_5_dsr_M_full_gt0": bool(r5), "rule_6_rep_exbse_and_exep_t_gt15": bool(r6),
        "all_6_pass": bool(r1 and r2 and r3 and r4 and r5 and r6),
        "descriptive_only_due_to_mde80": meta_a["predeclared_mde80"]["exceeds_ir_1_0_descriptive_only"],
    }
    print(f"[Stage C] Primary Pass Verdict: all_6={pass_verdict['all_6_pass']} (R1={r1},R2={r2},R3={r3},R4={r4},R5={r5},R6={r6}), boot_p={prim_boot_p:.4f}, DSR_z={prim_dsr_full['dsr_z']:.3f}", flush=True)

    # Controls 1-3
    print("[Stage C] Evaluating Controls 1–3...", flush=True)
    pk_shuf = build_top_n_picks(d_oof, s_oof, shuf_sc, elig_oof, 20)
    vm_shuf = build_vol_matched_random_benchmark(
        mkt, pk_shuf, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
        N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 1250,
    )["daily_ret_mean"]
    sim_shuf = simulate_portfolio(mkt, pk_shuf, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2)
    ctrl1 = {
        "lift_disc": compute_lift_stats_for_picks(pk_shuf, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e)),
        "disc_vs_vm": summarize_return_curve(sim_shuf["dates"], sim_shuf["daily_ret"], vm_shuf, lag=10),
    }

    ctrl2 = []
    for ex_sp in EXIT_SPECS:
        vm_ex = build_vol_matched_random_benchmark(
            mkt, picks_prim, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
            N_slots=20, exit_spec=ex_sp, lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 1300,
        )
        ctrl2.append({
            "exit": ex_sp.name, "avg_exposure": round(vm_ex["avg_exposure"], 4),
            "vs_Random_TimeStop": summarize_return_curve(dates[d_2013_s : d_2019_e + 1], vm_ex["daily_ret_mean"], vm_d_base, lag=10),
        })

    pk_straw = build_top_n_picks(d_oof, s_oof, straw_sc, elig_oof, 20)
    vm_sd = build_vol_matched_random_benchmark(
        mkt, pk_straw, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
        N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 1400,
    )["daily_ret_mean"]
    vm_sr = build_vol_matched_random_benchmark(
        mkt, pk_straw, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
        N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 1450,
    )["daily_ret_mean"]
    sim_sd = simulate_portfolio(mkt, pk_straw, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2)
    sim_sr = simulate_portfolio(mkt, pk_straw, start_day=d_2020_s, end_day=d_2024_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2)
    ctrl3 = {
        "lift_disc": compute_lift_stats_for_picks(pk_straw, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e)),
        "lift_rep": compute_lift_stats_for_picks(pk_straw, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e)),
        "disc_vs_vm": summarize_return_curve(sim_sd["dates"], sim_sd["daily_ret"], vm_sd, lag=10),
        "rep_vs_vm": summarize_return_curve(sim_sr["dates"], sim_sr["daily_ret"], vm_sr, lag=10),
    }

    # Free mkt before L1 check to stay ultra-lean
    del mkt, ev_npz, elig_sig, elig_entry, vol_t, amt_t
    gc.collect()

    # 2022-2024 Incremental Check vs L1_expanding_M
    l1_path = PREDS_DIR / "L1_expanding_M.parquet"
    l1_inc: dict[str, Any] = {}
    if l1_path.exists():
        l1_df = pl.read_parquet(l1_path).with_columns(pl.col("date").cast(pl.Date))
        assert_max_date_le_2024(l1_df, "L1_expanding_M", "date")
        oof_22 = (
            pl.read_parquet(OOF_CACHE_PATH)
            .with_columns(pl.col("date").cast(pl.Date))
            .filter((pl.col("date") >= pl.lit(dt.date(2022, 1, 1))) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)) & pl.col("eligible_sig_t").fill_null(False))
            .select("date", "symbol", "p_any")
        )
        l1_cols = l1_df.columns
        sc_c = "pred" if "pred" in l1_cols else ("score" if "score" in l1_cols else [c for c in l1_cols if c not in ("date", "symbol", "day_id", "target", "hold_resid5")][0])
        tgt_c = "hold_resid5" if "hold_resid5" in l1_cols else ("target" if "target" in l1_cols else None)
        merged = oof_22.join(l1_df, on=["date", "symbol"], how="inner").drop_nulls(subset=["p_any", sc_c])
        if tgt_c is None:
            hr5 = load_truncated_panel(use_cache=True, columns=["symbol", "date", "hold_resid5"]).with_columns(pl.col("date").cast(pl.Date))
            assert_max_date_le_2024(hr5, "hr5_l1", "date")
            merged = merged.join(hr5, on=["symbol", "date"], how="inner")
            tgt_c = "hold_resid5"
        pdf = merged.drop_nulls(subset=[tgt_c]).select(["date", "p_any", sc_c, tgt_c]).sort("date").to_pandas()
        corrs, ic_rv, ic_l1, ic_bl, ic_or = [], [], [], [], []
        for _, g in pdf.groupby("date", sort=True):
            if len(g) < 50:
                continue
            r_rv = sp_stats.rankdata(g["p_any"].to_numpy())
            r_l1 = sp_stats.rankdata(g[sc_c].to_numpy())
            r_y = sp_stats.rankdata(g[tgt_c].to_numpy())
            r_rv = (r_rv - r_rv.mean()) / max(r_rv.std(), 1e-9)
            r_l1 = (r_l1 - r_l1.mean()) / max(r_l1.std(), 1e-9)
            r_y = (r_y - r_y.mean()) / max(r_y.std(), 1e-9)
            c_rl = float(np.mean(r_rv * r_l1))
            corrs.append(c_rl)
            ic_rv.append(float(np.mean(r_rv * r_y)))
            ic_l1.append(float(np.mean(r_l1 * r_y)))
            rb = r_rv + r_l1
            rb = (rb - rb.mean()) / max(rb.std(), 1e-9)
            ic_bl.append(float(np.mean(rb * r_y)))
            ro = r_rv - c_rl * r_l1
            if ro.std() > 1e-6:
                ic_or.append(float(np.mean((ro / ro.std()) * r_y)))
        l1_inc = {
            "n_days": len(ic_rv), "n_rows_aligned": int(len(pdf)), "target_col": tgt_c,
            "mean_daily_rank_corr_RV_L1": round(float(np.mean(corrs)), 4),
            "rankic_REARVIEW": hac_mean_t(np.array(ic_rv), lag=6),
            "rankic_L1_expanding_M": hac_mean_t(np.array(ic_l1), lag=6),
            "rankic_blend_50_50": hac_mean_t(np.array(ic_bl), lag=6),
            "delta_rankic_blend_minus_L1": hac_mean_t(np.array(ic_bl) - np.array(ic_l1), lag=6),
            "orth_rankic_REARVIEW_given_L1": hac_mean_t(np.array(ic_or), lag=6),
        }
        print(f"  [L1 Incremental] corr={l1_inc['mean_daily_rank_corr_RV_L1']}, RV_IC={l1_inc['rankic_REARVIEW']['mean']:.5f} (t={l1_inc['rankic_REARVIEW']['t']:.2f}), orth_IC={l1_inc['orth_rankic_REARVIEW_given_L1']['mean']:.5f} (t={l1_inc['orth_rankic_REARVIEW_given_L1']['t']:.2f})", flush=True)

    summary = {
        "meta": {
            "study": "L7 REARVIEW (I051 + Amendment v0.2a I060)", "exp_id": "E053",
            "prereg_sha256": prereg_sha, "hard_date_cap": str(MAX_ALLOWED_DATE),
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
            "peak_rss_gib": round(tree_rss_gib(), 2),
            "protocol_sentence": "2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.",
        },
        "st_proxy_audit": meta_a["st_proxy_audit"],
        "event_grid_21_cells": meta_a["event_grid_21_cells"],
        "case_control_5to1_disc": meta_b["case_control_5to1_disc"],
        "predeclared_mde80": meta_a["predeclared_mde80"],
        "gmm_bic_2012": meta_b["gmm_bic_2012"],
        "K_frozen": K_frozen,
        "fold_stability": meta_b["fold_stability"],
        "dtw_descriptive_naming": dtw_summary,
        "archetype_feature_signatures": meta_b["archetype_feature_signatures"],
        "primary_lift_disc": prim_lift_disc,
        "primary_lift_rep": prim_lift_rep,
        "primary_lift_rep_exbse": prim_lift_rep_exbse,
        "primary_portfolio": primary_results,
        "stale_haircut_sensitivity": stale_sens,
        "benchmarks": benchmarks_summary,
        "surface_N_exit_18": surface_N_exit,
        "archetype_sleeves": archetype_sleeves,
        "secondary_events_eval": secondary_events_eval,
        "i060_amendment_v02a_7specs": i060_results,
        "i060_abc_pass_detail": i060_abc_pass_detail,
        "romano_wolf_surface_disc": rw_table,
        "pass_verdict": pass_verdict,
        "controls": {
            "control_1_time_shuffle": ctrl1,
            "control_2_random_entry_6exits": ctrl2,
            "control_3_only_winners_strawman": ctrl3,
        },
        "l1_incremental_2022_2024": l1_inc,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== REARVIEW COMPLETE in {time.perf_counter()-t_start:.1f}s -> {SUMMARY_JSON} ===", flush=True)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = hashlib.sha256((REARVIEW_DIR / "PREREG.md").read_bytes()).hexdigest()
    print(f"=== L7 REARVIEW (I051 + Amendment v0.2a I060; E053) | PREREG sha256={prereg_sha[:16]} ===", flush=True)
    meta_a = run_stage_a()
    meta_b = run_stage_b(meta_a)
    run_stage_c(meta_a, meta_b, prereg_sha, t_start)


if __name__ == "__main__":
    main()
