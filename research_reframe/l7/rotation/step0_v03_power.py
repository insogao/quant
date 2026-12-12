"""E067 ROTATION v0.3 feasibility probe: Event-level H1 counts & MDE80 ONLY (ZERO returns!).

Computes exact cluster-robust OLS MDE80 of the `A` indicator coefficient beta_A
in a regression of 5-day excess return on:
    y ~ 1 + A + mkt_ret20 + mom_crash + dispersion + sec_ret20
using ONLY the causal (<= t) design matrix X, cluster structure, and the same
assumed noise scale (`sigma = 0.035`, `icc = 0.25`) as Step 0 v0.2.
ZERO forward/outcome returns are computed or read.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.daily_source import daily_year_path, load_adj_factors
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_share_capital, load_sw_members
from research_reframe.l7.rotation.events import (
    DISCOVERY_START_DATE,
    RotationParams,
    detect_rotation_events,
)
from research_reframe.l7.rotation.sectors import build_sector_indices_streaming

OUT_DIR = quant_root() / "research_reframe" / "l7" / "rotation" / "results" / "step0"
ASSUMED_5D_EXCESS_SD: float = 0.035
CLUSTER_ICC: float = 0.25
MDE80_MULT: float = 2.8016  # z_0.975 + z_0.80


def _build_causal_controls(sec_df: pl.DataFrame, dates: list[dt.date], sectors: list[str]) -> dict[str, np.ndarray]:
    """Build strictly causal (<= t) control matrices aligned to `(T, S)` (ZERO forward returns)."""
    T, S = len(dates), len(sectors)
    d2i = {d: i for i, d in enumerate(dates)}
    s2i = {s: i for i, s in enumerate(sectors)}

    close_idx = np.full((T, S), np.nan, dtype=np.float64)
    ret_idx = np.full((T, S), np.nan, dtype=np.float64)
    mkt_ret = np.full(T, np.nan, dtype=np.float64)
    n_const = np.zeros((T, S), dtype=np.int32)

    for r in sec_df.select(["date", "sector", "close_idx", "ret", "mkt_ret", "n_constituents"]).iter_rows(named=True):
        ti = d2i.get(r["date"])
        si = s2i.get(r["sector"])
        if ti is not None and si is not None:
            close_idx[ti, si] = float(r["close_idx"]) if r["close_idx"] is not None else np.nan
            ret_idx[ti, si] = float(r["ret"]) if r["ret"] is not None else np.nan
            n_const[ti, si] = int(r["n_constituents"]) if r["n_constituents"] is not None else 0
            if np.isnan(mkt_ret[ti]) and r["mkt_ret"] is not None:
                mkt_ret[ti] = float(r["mkt_ret"])

    # Market cumulative index (causal)
    mkt_idx = np.ones(T, dtype=np.float64)
    for t in range(T):
        mr = mkt_ret[t] if np.isfinite(mkt_ret[t]) else 0.0
        mkt_idx[t] = (mkt_idx[t - 1] if t > 0 else 1.0) * (1.0 + mr)

    # 1. mkt_ret20: 20-day market return up to t
    mkt_ret20 = np.full(T, np.nan, dtype=np.float64)
    for t in range(20, T):
        mkt_ret20[t] = mkt_idx[t] / mkt_idx[t - 20] - 1.0

    # 2. mom_crash: causal Daniel-Moskowitz style bear + high-vol indicator (lagged 250d mkt_ret < 0 & 20d vol > 250d median)
    vol20 = np.full(T, np.nan, dtype=np.float64)
    for t in range(20, T):
        w = mkt_ret[t - 19 : t + 1]
        if np.all(np.isfinite(w)):
            vol20[t] = float(np.std(w, ddof=1))
    mom_crash = np.zeros(T, dtype=np.float64)
    for t in range(250, T):
        r250 = mkt_idx[t] / mkt_idx[t - 250] - 1.0
        v_win = vol20[t - 249 : t + 1]
        v_fin = v_win[np.isfinite(v_win)]
        if len(v_fin) >= 60 and np.isfinite(vol20[t]):
            if r250 < 0.0 and vol20[t] > float(np.median(v_fin)):
                mom_crash[t] = 1.0

    # 3. dispersion: cross-sectional std of eligible (>=10 constituents) sector daily returns on day t
    dispersion = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ok = (n_const[t] >= 10) & np.isfinite(ret_idx[t])
        if int(ok.sum()) >= 5:
            dispersion[t] = float(np.std(ret_idx[t, ok], ddof=1))

    # 4. sec_ret20: sector's own 20-day return up to t
    sec_ret20 = np.full((T, S), np.nan, dtype=np.float64)
    for t in range(20, T):
        c0 = close_idx[t - 20]
        c1 = close_idx[t]
        ok = np.isfinite(c0) & np.isfinite(c1) & (c0 > 0.0)
        sec_ret20[t, ok] = c1[ok] / c0[ok] - 1.0

    return {
        "mkt_ret20": np.broadcast_to(mkt_ret20[:, None], (T, S)).copy(),
        "mom_crash": np.broadcast_to(mom_crash[:, None], (T, S)).copy(),
        "dispersion": np.broadcast_to(dispersion[:, None], (T, S)).copy(),
        "sec_ret20": sec_ret20,
    }


def _cluster_ols_beta_se(
    X: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    sigma: float = ASSUMED_5D_EXCESS_SD,
    icc: float = CLUSTER_ICC,
) -> tuple[float, int]:
    """Exact cluster-robust SE of coef[1] (`A` indicator) under exchangeable Omega_g = sigma^2[(1-icc)I + icc 11']."""
    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)
    meat = np.zeros_like(XtX)
    uniq = np.unique(cluster_ids)
    for cid in uniq:
        Xg = X[cluster_ids == cid]
        s_g = Xg.sum(axis=0, keepdims=True)  # (1, k)
        # Xg^T [(1-icc)I + icc 11'] Xg = (1-icc) Xg^T Xg + icc s_g^T s_g
        meat += (1.0 - icc) * (Xg.T @ Xg) + icc * (s_g.T @ s_g)
    cov = (sigma * sigma) * (XtX_inv @ meat @ XtX_inv)
    se_a = math.sqrt(max(0.0, float(cov[1, 1])))
    return se_a, int(len(uniq))


def _analyze_event_h1(
    ev: dict[str, Any],
    ctrl: dict[str, np.ndarray],
    sample_mask: np.ndarray,
    *,
    start_date: dt.date = DISCOVERY_START_DATE,
    end_date: dt.date = dt.date(2021, 12, 31),
) -> dict[str, Any]:
    dates: list[dt.date] = ev["dates"]
    m_d = np.array([start_date <= d <= end_date for d in dates], dtype=bool)
    mask = sample_mask & m_d[:, None]
    # Require finite controls
    for arr in ctrl.values():
        mask = mask & np.isfinite(arr)

    ts, ss = np.nonzero(mask)
    n_events = int(len(ts))
    if n_events < 10:
        return {"n_events": n_events, "error": "too_few_events"}

    A_act_mat = ev["A_active"]  # (T, S): True for retreating mainline sector m
    A_ep_mat = ev["A_ep_id"]    # (T, S): episode id for retreating mainline sector m
    T_len, S_len = A_act_mat.shape
    A_other_active = np.zeros((T_len, S_len), dtype=bool)
    A_other_ep = np.full((T_len, S_len), -1, dtype=np.int64)
    for t in range(T_len):
        act_m = np.flatnonzero(A_act_mat[t])
        if len(act_m) == 0:
            continue
        eps_m = A_ep_mat[t, act_m]
        for s in range(S_len):
            other_eps = eps_m[act_m != s]
            if len(other_eps) > 0:
                A_other_active[t, s] = True
                A_other_ep[t, s] = int(np.min(other_eps))

    A_ind = A_other_active[ts, ss].astype(np.float64)
    n_a1 = int(A_ind.sum())
    share_a1 = float(n_a1 / n_events)

    # Cluster IDs:
    # 1. By date: ti
    cl_date = ts.astype(np.int64)
    # 2. By A-episode: for A=1 use active mainline A_ep_id (>=0); for A=0 use negative unique date ID -(ti + 1)
    a_ep = A_other_ep[ts, ss].astype(np.int64)
    cl_ep = np.where(A_ind > 0.5, a_ep, -(ts.astype(np.int64) + 1))
    n_a1_eps = int(len(set(a_ep[A_ind > 0.5].tolist())))

    # Standardize continuous controls for numerical conditioning (does not change beta_A or its SE!)
    def _std(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)

    cols = [np.ones(n_events, dtype=np.float64), A_ind]
    for cname, carr in (
        ("mkt_ret20", _std(ctrl["mkt_ret20"][ts, ss])),
        ("mom_crash", ctrl["mom_crash"][ts, ss]),
        ("dispersion", _std(ctrl["dispersion"][ts, ss])),
        ("sec_ret20", _std(ctrl["sec_ret20"][ts, ss])),
    ):
        if float(np.std(carr)) > 1e-12:
            cols.append(carr)
    X_ctrl = np.column_stack(cols)
    X_uni = X_ctrl[:, :2]

    # VIF of A on controls: 1 / (1 - R^2_A)
    C_only = np.column_stack([np.ones(n_events, dtype=np.float64), X_ctrl[:, 2:]])
    coef_a, *_ = np.linalg.lstsq(C_only, A_ind, rcond=None)
    resid_a = A_ind - C_only @ coef_a
    tss_a = float(np.sum((A_ind - np.mean(A_ind)) ** 2))
    r2_a = max(0.0, 1.0 - float(np.sum(resid_a ** 2)) / tss_a) if tss_a > 1e-12 else 0.0
    vif_a = 1.0 / max(1e-9, 1.0 - r2_a)

    se_date_ctrl, g_date = _cluster_ols_beta_se(X_ctrl, cl_date)
    se_ep_ctrl, g_ep = _cluster_ols_beta_se(X_ctrl, cl_ep)
    se_date_uni, _ = _cluster_ols_beta_se(X_uni, cl_date)
    se_ep_uni, _ = _cluster_ols_beta_se(X_uni, cl_ep)

    return {
        "n_events": n_events,
        "n_A1": n_a1,
        "share_A1_pct": round(share_a1 * 100.0, 2),
        "n_date_clusters": g_date,
        "n_A_episode_clusters_total": g_ep,
        "n_A1_episodes": n_a1_eps,
        "vif_A_on_controls": round(vif_a, 3),
        "ctrl_se_date_pct": round(se_date_ctrl * 100.0, 3),
        "ctrl_mde80_date_pct": round(MDE80_MULT * se_date_ctrl * 100.0, 3),
        "ctrl_se_ep_pct": round(se_ep_ctrl * 100.0, 3),
        "ctrl_mde80_ep_pct": round(MDE80_MULT * se_ep_ctrl * 100.0, 3),
        "uni_mde80_date_pct": round(MDE80_MULT * se_date_uni * 100.0, 3),
        "uni_mde80_ep_pct": round(MDE80_MULT * se_ep_uni * 100.0, 3),
    }


def main() -> None:
    members_2014 = load_sw_members("SW2014", max_date=dt.date(2021, 12, 31))
    cap = load_share_capital(max_date=dt.date(2022, 1, 1))
    yr_files = [p for p in (daily_year_path(yr) for yr in range(2011, 2022)) if p.exists()]

    results: dict[str, Any] = {
        "window": "2014-03-03..2021-12-10",
        "warmup": "2011-01-04..2014-02-28",
        "min_constituents": 10,
        "assumed_5d_excess_sd": ASSUMED_5D_EXCESS_SD,
        "cluster_icc": CLUSTER_ICC,
        "mde80_mult": MDE80_MULT,
        "zero_returns_computed": True,
        "variants": {},
    }

    for level_name, sec_col in (("SW2014_L2", "l2_code"), ("SW2014_L1", "l1_code")):
        print(f"[v0.3 Power] Building {level_name} ({sec_col}) sector indices...", flush=True)
        sec_df = build_sector_indices_streaming(
            yr_files, members_2014, cap, version="SW2014", sector_col=sec_col, max_date=dt.date(2021, 12, 31),
            adj_df=load_adj_factors(max_date=dt.date(2021, 12, 31)),
        )
        # Count eligible (>=10 constituents median) sectors on 2014-03-03..2021-12-10
        disc_s = sec_df.filter((pl.col("date") >= DISCOVERY_START_DATE) & (pl.col("date") <= dt.date(2021, 12, 31)))
        n_sec_tot = int(disc_s["sector"].n_unique())
        n_sec_ge10 = int(
            disc_s.group_by("sector").agg(pl.col("n_constituents").median().alias("m")).filter(pl.col("m") >= 10).height
        )

        level_res: dict[str, Any] = {"n_sectors_total": n_sec_tot, "n_sectors_med_ge_10": n_sec_ge10}
        ctrl: dict[str, np.ndarray] | None = None
        for a_dd in (0.08, 0.06):
            ev = detect_rotation_events(sec_df, RotationParams(a_dd=a_dd, v_mult=2.0, min_constituents=10))
            if ctrl is None:
                ctrl = _build_causal_controls(sec_df, ev["dates"], ev["sectors"])
            tag = f"a{int(round(a_dd * 100)):02d}"
            level_res[f"{tag}_LP"] = _analyze_event_h1(ev, ctrl, ev["L_mask"] & ev["P_mask"])
            level_res[f"{tag}_all_L"] = _analyze_event_h1(ev, ctrl, ev["L_mask"])
        results["variants"][level_name] = level_res

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "step0_v03_power.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
