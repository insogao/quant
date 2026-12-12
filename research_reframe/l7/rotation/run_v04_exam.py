"""E067 ROTATION v0.4 Pre-Registered Discovery + 2022-24 Gate Runner (§4 step 4).

Spec: `research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.4.md` + §5 Amendment A1 (`a = 6%`).
- Refuses to run unless `--prereg-sha256` matches `l7/rotation/PREREG_ROTATION_v04.md`!
- Runs Discovery (`2014-03-03..2021-12-10`, SW2014) ONCE, then 2022-24 Gate (`2022-01-04..2024-12-31`, SW2021).
- Strictly <= 2024-12-31.
- Logs 1 look (2nd sector-level look on 2014-21) to `research_reframe/research_log/attempts.jsonl`.
- Writes `l7/rotation/results/REPORT_ROTATION_v04.md` & `rotation_v04_summary.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_share_capital, load_sw_members
from research_reframe.common.stats import wild_cluster_bootstrap_ols
from research_reframe.l7.rotation.events import (
    DISCOVERY_START_DATE,
    RotationParams,
    apply_v04_exclusions,
    build_frequency_matched_placebo_a,
    build_v04_cluster_ids,
    compute_flow_linkage,
    detect_rotation_events,
)
from research_reframe.l7.rotation.sectors import build_sector_indices_streaming
from research_reframe.l7.rotation.step0_v04_power import build_v04_controls

ROOT = quant_root()
PREREG_PATH = ROOT / "research_reframe" / "l7" / "rotation" / "PREREG_ROTATION_v04.md"
OUT_DIR = ROOT / "research_reframe" / "l7" / "rotation" / "results"
ATTEMPTS_PATH = ROOT / "research_reframe" / "research_log" / "attempts.jsonl"

SESOI_PCT: float = 0.40  # 0.40% (40 bp) 5-day excess per 1-SD of link_{s,m}
WCR_N_BOOT: int = 9999
WCR_SEED: int = 20261211

CTRL_NAMES: tuple[str, ...] = (
    "mkt_ret5",
    "mkt_ret20",
    "mkt_vol20",
    "mkt_dd20",
    "mkt_amt_ratio60",
    "mom_wml20",
    "dispersion",
    "sec_exc_ret20",
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _std_col(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)


def _compute_beta_adj_y(
    ctrl: dict[str, np.ndarray],
    ts: np.ndarray,
    ss: np.ndarray,
    *,
    h_start: int = 1,
    h_end: int = 6,
) -> np.ndarray:
    """Compute beta-adjusted open-to-open return: (O_{s,t+h_end}/O_{s,t+h_start} - 1) - beta_hat*(B_{t+h_end}/B_{t+h_start} - 1)."""
    open_idx = ctrl["open_idx"]
    ew_open = ctrl["ew_open_idx"]
    beta_hat = ctrl["beta_hat"]
    T = open_idx.shape[0]
    y = np.full(len(ts), np.nan, dtype=np.float64)
    for k, (t, s) in enumerate(zip(ts, ss)):
        if t + h_end >= T:
            continue
        o1, o2 = open_idx[t + h_start, s], open_idx[t + h_end, s]
        b1, b2 = ew_open[t + h_start], ew_open[t + h_end]
        bh = beta_hat[t, s]
        if np.isfinite(o1) and np.isfinite(o2) and o1 > 0.0 and np.isfinite(b1) and np.isfinite(b2) and b1 > 0.0 and np.isfinite(bh):
            y[k] = (o2 / o1 - 1.0) - bh * (b2 / b1 - 1.0)
    return y


def _run_h1_relay_core(
    sec_df: pl.DataFrame,
    *,
    start_date: dt.date,
    end_date: dt.date,
    a_dd: float = 0.06,
    v_mult: float = 2.0,
    h_start: int = 1,
    h_end: int = 6,
    exclude_sectors: set[str] | None = None,
    n_boot: int = WCR_N_BOOT,
    compute_per_year: bool = False,
    compute_temporal_placebo: bool = False,
    compute_state_and_placebo: bool = False,
) -> dict[str, Any]:
    params = RotationParams(a_dd=a_dd, v_mult=v_mult, min_constituents=10, signal_start_date=start_date)
    ev = detect_rotation_events(sec_df, params)
    ctrl = build_v04_controls(sec_df, ev["dates"], ev["sectors"])
    dates = ev["dates"]
    sectors = ev["sectors"]

    elig_mask, excl_stats = apply_v04_exclusions(
        ev["L_mask"], ev["A_active"], dates,
        start_date=start_date, end_date=end_date,
        repeat_cooldown_days=5, right_boundary_days=h_end,
    )
    if exclude_sectors:
        for si, sname in enumerate(sectors):
            if sname in exclude_sectors:
                elig_mask[:, si] = False

    valid_mask = elig_mask & np.isfinite(ctrl["beta_hat"])
    for cn in CTRL_NAMES:
        valid_mask = valid_mask & np.isfinite(ctrl[cn])

    super_ep = ev["super_ep_id"]
    link_mat, _pm = compute_flow_linkage(ev["amt_share"], ev["A_active"], event_mask=valid_mask, window=250, min_periods=60)

    # --- 1. H1-relay (sole primary criterion) ---
    relay_mask = valid_mask & (super_ep[:, None] >= 0) & np.isfinite(link_mat)
    ts_r, ss_r = np.nonzero(relay_mask)
    y_r_all = _compute_beta_adj_y(ctrl, ts_r, ss_r, h_start=h_start, h_end=h_end)
    ok_y = np.isfinite(y_r_all)
    ts_r, ss_r, y_r_all = ts_r[ok_y], ss_r[ok_y], y_r_all[ok_y]
    ep_r = super_ep[ts_r]

    ep_counts: dict[int, int] = {}
    for e in ep_r.tolist():
        ep_counts[e] = ep_counts.get(e, 0) + 1
    ge2_eps = sorted([e for e, c in ep_counts.items() if c >= 2])
    keep = np.array([ep_counts[e] >= 2 for e in ep_r.tolist()], dtype=bool)
    ts_r2, ss_r2, y_r2, ep_r2 = ts_r[keep], ss_r[keep], y_r_all[keep], ep_r[keep]

    lk_raw = link_mat[ts_r2, ss_r2]
    lk_std = _std_col(lk_raw)
    c_cols = [_std_col(ctrl[cn][ts_r2, ss_r2]) for cn in CTRL_NAMES]
    fe_cols = [(ep_r2 == e).astype(np.float64) for e in ge2_eps]
    X_rel = np.column_stack([lk_std] + c_cols + fe_cols)

    wcr_rel = wild_cluster_bootstrap_ols(
        y_r2, X_rel, ep_r2, param_idx=0, n_boot=n_boot, seed=WCR_SEED, alternative="greater"
    )
    out: dict[str, Any] = {
        "window": f"{start_date}..{end_date}",
        "a_dd": a_dd,
        "v_mult": v_mult,
        "h_window": f"t+{h_start}..t+{h_end}",
        "excl_stats": excl_stats,
        "n_relay_events": int(len(y_r2)),
        "n_super_eps_ge2": int(len(ge2_eps)),
        "link_raw_mean": round(float(np.mean(lk_raw)), 4),
        "link_raw_sd": round(float(np.std(lk_raw, ddof=1)), 4),
        "beta_link_1sd_pct": round(wcr_rel["estimate"] * 100.0, 3),
        "se_cr1_pct": round(wcr_rel["se_cr1"] * 100.0, 3),
        "t_obs": round(wcr_rel["t_obs"], 3),
        "p_boot_1sided": round(wcr_rel["p_boot"], 5),
        "ci90_pct": [round(wcr_rel["ci90"][0] * 100.0, 3), round(wcr_rel["ci90"][1] * 100.0, 3)],
        "ci95_pct": [round(wcr_rel["ci95"][0] * 100.0, 3), round(wcr_rel["ci95"][1] * 100.0, 3)],
    }

    # --- 2. Per-year link_std x Year interactions (in pooled model with super-episode FE + shared controls) ---
    if compute_per_year:
        yrs_r = np.array([dates[t].year for t in ts_r2], dtype=np.int32)
        all_yrs = list(range(start_date.year, end_date.year + 1))
        yr_inter_cols = []
        valid_yr_flags = []
        yr_ep_counts = {}
        yr_ev_counts = {}
        for yr in all_yrs:
            my = yrs_r == yr
            n_y = int(my.sum())
            g_y = len(set(ep_r2[my].tolist())) if n_y > 0 else 0
            yr_ev_counts[yr] = n_y
            yr_ep_counts[yr] = g_y
            # Sparse years (< 2 super-episodes or < 3 events) counted as non-positive per v0.4 §3!
            if n_y >= 3 and g_y >= 2:
                yr_inter_cols.append(lk_std * my.astype(np.float64))
                valid_yr_flags.append((yr, True))
            else:
                valid_yr_flags.append((yr, False))
        X_yr = np.column_stack(yr_inter_cols + c_cols + fe_cols)
        beta_yr, *_ = np.linalg.lstsq(X_yr, y_r2, rcond=None)
        per_year_out: dict[str, Any] = {}
        pos_yrs = 0
        col_ptr = 0
        for yr, ok_yr in valid_yr_flags:
            if ok_yr:
                b_val = float(beta_yr[col_ptr]) * 100.0
                col_ptr += 1
                is_pos = b_val > 0.0
                if is_pos:
                    pos_yrs += 1
                per_year_out[str(yr)] = {
                    "n_events": yr_ev_counts[yr],
                    "n_super_eps": yr_ep_counts[yr],
                    "beta_link_1sd_pct": round(b_val, 3),
                    "positive": is_pos,
                    "sparse": False,
                }
            else:
                per_year_out[str(yr)] = {
                    "n_events": yr_ev_counts[yr],
                    "n_super_eps": yr_ep_counts[yr],
                    "beta_link_1sd_pct": None,
                    "positive": False,
                    "sparse": True,
                }
        out["per_year_interactions"] = per_year_out
        out["pos_years"] = pos_yrs
        out["total_years"] = len(all_yrs)

    # --- 3. Temporal Placebo (v0.4 §2: [-20, -1] before A-trigger vs post-trigger) ---
    if compute_temporal_placebo:
        # Build pre-trigger mask: days [t_trig - 20, t_trig - 1] before each super-episode start where super_ep == -1
        T_len = len(dates)
        pre_ep_id = np.full(T_len, -1, dtype=np.int32)
        pre_A_active = np.zeros_like(ev["A_active"], dtype=bool)
        for t in range(1, T_len):
            if super_ep[t] >= 0 and super_ep[t - 1] < 0:
                ep_id_val = int(super_ep[t])
                # Which mainline(s) triggered on day t?
                m_trig = ev["A_active"][t]
                for tau in range(max(0, t - 20), t):
                    if super_ep[tau] < 0 and pre_ep_id[tau] < 0:
                        pre_ep_id[tau] = ep_id_val
                        pre_A_active[tau] = m_trig
        lk_pre, _ = compute_flow_linkage(ev["amt_share"], pre_A_active, event_mask=valid_mask, window=250, min_periods=60)
        pre_mask = valid_mask & (pre_ep_id[:, None] >= 0) & np.isfinite(lk_pre)
        ts_p, ss_p = np.nonzero(pre_mask)
        y_p = _compute_beta_adj_y(ctrl, ts_p, ss_p, h_start=h_start, h_end=h_end)
        ok_p = np.isfinite(y_p)
        ts_p, ss_p, y_p = ts_p[ok_p], ss_p[ok_p], y_p[ok_p]
        ep_p = pre_ep_id[ts_p]
        p_cnts: dict[int, int] = {}
        for e in ep_p.tolist():
            p_cnts[e] = p_cnts.get(e, 0) + 1
        ge2_p = sorted([e for e, c in p_cnts.items() if c >= 2])
        keep_p = np.array([p_cnts[e] >= 2 for e in ep_p.tolist()], dtype=bool)
        if int(keep_p.sum()) >= 20 and len(ge2_p) >= 5:
            ts_p2, ss_p2, y_p2, ep_p2 = ts_p[keep_p], ss_p[keep_p], y_p[keep_p], ep_p[keep_p]
            Xp = np.column_stack([_std_col(lk_pre[ts_p2, ss_p2])] + [_std_col(ctrl[cn][ts_p2, ss_p2]) for cn in CTRL_NAMES] + [(ep_p2 == e).astype(np.float64) for e in ge2_p])
            wcr_p = wild_cluster_bootstrap_ols(y_p2, Xp, ep_p2, param_idx=0, n_boot=n_boot, seed=WCR_SEED + 1, alternative="greater")
            out["temporal_placebo_pre20d"] = {
                "n_events": int(len(y_p2)),
                "n_pre_eps_ge2": int(len(ge2_p)),
                "beta_link_1sd_pct": round(wcr_p["estimate"] * 100.0, 3),
                "se_cr1_pct": round(wcr_p["se_cr1"] * 100.0, 3),
                "p_boot_1sided": round(wcr_p["p_boot"], 5),
            }

    # --- 4. Descriptive H1-state & Frequency-matched Placebo-A joint regression ---
    if compute_state_and_placebo:
        ts_a, ss_a = np.nonzero(valid_mask)
        y_a = _compute_beta_adj_y(ctrl, ts_a, ss_a, h_start=h_start, h_end=h_end)
        ok_a = np.isfinite(y_a)
        ts_a, ss_a, y_a = ts_a[ok_a], ss_a[ok_a], y_a[ok_a]
        A_ind = (super_ep[ts_a] >= 0).astype(np.float64)
        cl_sym = build_v04_cluster_ids(ts_a, super_ep, a0_block_days=10)
        c_a_cols = [_std_col(ctrl[cn][ts_a, ss_a]) for cn in CTRL_NAMES]
        yrs_a = np.array([dates[t].year for t in ts_a], dtype=np.int32)
        uniq_y = sorted(set(yrs_a.tolist()))
        yr_fe = [(yrs_a == y).astype(np.float64) for y in uniq_y[1:]]

        X_st = np.column_stack([np.ones(len(y_a)), A_ind] + c_a_cols + yr_fe)
        wcr_st = wild_cluster_bootstrap_ols(y_a, X_st, cl_sym, param_idx=1, n_boot=n_boot, seed=WCR_SEED + 2, alternative="greater")

        pla_act, a_pl, n_pla1 = build_frequency_matched_placebo_a(
            ev["Placebo_M_mask"], ev["excess_idx"], ev["amt_share"], valid_mask, target_n_a1=int(A_ind.sum())
        )
        pla_cnt_t = pla_act.sum(axis=1)
        PlA_ind = ((pla_cnt_t[ts_a] - pla_act[ts_a, ss_a].astype(np.int32)) > 0).astype(np.float64)
        X_jt = np.column_stack([np.ones(len(y_a)), A_ind, PlA_ind] + c_a_cols + yr_fe)
        c_diff = np.zeros(X_jt.shape[1], dtype=np.float64)
        c_diff[1], c_diff[2] = 1.0, -1.0
        wcr_df = wild_cluster_bootstrap_ols(y_a, X_jt, cl_sym, contrast=c_diff, n_boot=n_boot, seed=WCR_SEED + 3, alternative="greater")

        out["descriptive_H1_state"] = {
            "n_events": int(len(y_a)),
            "n_A1": int(A_ind.sum()),
            "n_clusters": int(wcr_st["n_clusters"]),
            "beta_A_pct": round(wcr_st["estimate"] * 100.0, 3),
            "se_cr1_pct": round(wcr_st["se_cr1"] * 100.0, 3),
            "t_obs": round(wcr_st["t_obs"], 3),
            "p_boot_1sided": round(wcr_st["p_boot"], 5),
            "ci90_pct": [round(wcr_st["ci90"][0] * 100.0, 3), round(wcr_st["ci90"][1] * 100.0, 3)],
        }
        out["descriptive_placebo_joint"] = {
            "matched_a_pl": a_pl,
            "n_PlA1": n_pla1,
            "beta_diff_pct": round(wcr_df["estimate"] * 100.0, 3),
            "se_cr1_pct": round(wcr_df["se_cr1"] * 100.0, 3),
            "t_obs": round(wcr_df["t_obs"], 3),
            "p_boot_1sided": round(wcr_df["p_boot"], 5),
            "ci90_pct": [round(wcr_df["ci90"][0] * 100.0, 3), round(wcr_df["ci90"][1] * 100.0, 3)],
        }

    return out


def _classify_v04_verdict(res: dict[str, Any]) -> str:
    b = float(res["beta_link_1sd_pct"])
    p = float(res["p_boot_1sided"])
    ci90_hi = float(res["ci90_pct"][1])
    pos_y = int(res.get("pos_years", 0))
    if b > 0.0 and p < 0.05 and pos_y >= 5:
        return "PASS"
    if ci90_hi < SESOI_PCT:
        return "EQUIVALENCE_NEGATION"
    return "INCONCLUSIVE"


def main() -> None:
    ap = argparse.ArgumentParser(description="E067 ROTATION v0.4 Pre-Registered Runner (§4 step 4).")
    ap.add_argument("--prereg-sha256", type=str, required=True)
    args = ap.parse_args()

    if not PREREG_PATH.exists():
        raise FileNotFoundError(f"Missing prereg: {PREREG_PATH}")
    actual_sha = _sha256(PREREG_PATH)
    if actual_sha != args.prereg_sha256.strip():
        raise PermissionError(f"Prereg sha256 mismatch: expected {args.prereg_sha256}, actual {actual_sha}")

    d1_dir = ROOT / "datahub" / "stock" / "1d"

    # 1. Load SW2014 (2011..2021)
    print("[E067 v0.4] Loading SW2014 (2011..2021)...", flush=True)
    m2014 = load_sw_members("SW2014", max_date=dt.date(2021, 12, 31))
    cap_disc = load_share_capital(max_date=dt.date(2022, 1, 1))
    yr_disc = [d1_dir / f"{yr}.parquet" for yr in range(2011, 2022) if (d1_dir / f"{yr}.parquet").exists()]
    sec_disc = build_sector_indices_streaming(
        yr_disc, m2014, cap_disc, version="SW2014", sector_col="l2_code", max_date=dt.date(2021, 12, 31)
    )
    # Identify Bank & Non-Bank Financial L2 codes in SW2014 (L1 = 银行 / 非银金融)
    fin_l2 = set(
        m2014.filter(pl.col("l1_name").is_in(["银行", "非银金融"]))["l2_code"].unique().to_list()
    )

    # 2. Primary Discovery Run (ONCE, a=6%, v=2.0, H=5d)
    print("[E067 v0.4] Running Discovery (2014-03-03..2021-12-10, a=6%)...", flush=True)
    disc_main = _run_h1_relay_core(
        sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
        a_dd=0.06, v_mult=2.0, h_start=1, h_end=6, n_boot=WCR_N_BOOT,
        compute_per_year=True, compute_temporal_placebo=True, compute_state_and_placebo=True,
    )
    disc_verdict = _classify_v04_verdict(disc_main)
    disc_main["verdict"] = disc_verdict
    print(f"[E067 v0.4] Discovery H1-relay verdict: {disc_verdict} (beta={disc_main['beta_link_1sd_pct']:+.3f}%, p={disc_main['p_boot_1sided']}, ci90={disc_main['ci90_pct']}, pos_yrs={disc_main['pos_years']}/{disc_main['total_years']})", flush=True)

    # 3. Sensitivities (descriptive only, NOT in verdict)
    print("[E067 v0.4] Running descriptive sensitivities & 60-day give-back...", flush=True)
    sens = {
        "ex_banks_nonbank_fin": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.0, h_start=1, h_end=6, exclude_sectors=fin_l2, n_boot=2999,
        ),
        "a_08": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.08, v_mult=2.0, h_start=1, h_end=6, n_boot=2999,
        ),
        "a_10": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.10, v_mult=2.0, h_start=1, h_end=6, n_boot=2999,
        ),
        "v_15": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=1.5, h_start=1, h_end=6, n_boot=2999,
        ),
        "v_25": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.5, h_start=1, h_end=6, n_boot=2999,
        ),
        "H_1d": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.0, h_start=1, h_end=2, n_boot=2999,
        ),
        "H_10d": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.0, h_start=1, h_end=11, n_boot=2999,
        ),
        "H_20d": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.0, h_start=1, h_end=21, n_boot=2999,
        ),
        "giveback_60d_total_t1_to_t61": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.0, h_start=1, h_end=61, n_boot=2999,
        ),
        "giveback_post5d_t6_to_t61": _run_h1_relay_core(
            sec_disc, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 10),
            a_dd=0.06, v_mult=2.0, h_start=6, h_end=61, n_boot=2999,
        ),
    }

    # 4. 2022-24 Gate (SW2021, a=6%, v=2.0, H=5d)
    print("[E067 v0.4] Loading SW2021 & running 2022-24 gate (a=6%)...", flush=True)
    m2021 = load_sw_members("SW2021", max_date=dt.date(2024, 12, 31))
    cap_rep = load_share_capital(max_date=dt.date(2025, 1, 1))
    yr_rep = [d1_dir / f"{yr}.parquet" for yr in range(2021, 2025) if (d1_dir / f"{yr}.parquet").exists()]
    sec_rep = build_sector_indices_streaming(
        yr_rep, m2021, cap_rep, version="SW2021", sector_col="l2_code", max_date=dt.date(2024, 12, 31)
    )
    rep_gate = _run_h1_relay_core(
        sec_rep, start_date=dt.date(2022, 1, 4), end_date=dt.date(2024, 12, 31),
        a_dd=0.06, v_mult=2.0, h_start=1, h_end=6, n_boot=WCR_N_BOOT,
        compute_per_year=True, compute_state_and_placebo=True,
    )
    same_sign = (disc_main["beta_link_1sd_pct"] > 0.0 and rep_gate["beta_link_1sd_pct"] > 0.0) or (
        disc_main["beta_link_1sd_pct"] < 0.0 and rep_gate["beta_link_1sd_pct"] < 0.0
    )
    ge_one_third = (disc_main["beta_link_1sd_pct"] > 0.0) and (rep_gate["beta_link_1sd_pct"] >= disc_main["beta_link_1sd_pct"] / 3.0)
    rep_gate["gate_same_sign"] = same_sign
    rep_gate["gate_ge_one_third_disc"] = ge_one_third
    rep_gate["gate_pass"] = bool(disc_verdict == "PASS" and same_sign and ge_one_third)

    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "prereg_path": str(PREREG_PATH.relative_to(ROOT)),
        "prereg_sha256": actual_sha,
        "max_date_read": "2024-12-31",
        "discovery": disc_main,
        "replication_2022_2024_gate": rep_gate,
        "sensitivities": sens,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_js = OUT_DIR / "rotation_v04_summary.json"
    out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_report(payload)

    # Log 1 look (2nd sector-level look on 2014-21)
    look_entry = {
        "trial_family": "l7_rotation",
        "scope": "e067_rotation_v04_prereg_run",
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": "2024-12-31",
        "exp_id": "E067",
        "idea_id": "I084",
        "sector_level_look_number": 2,
        "prereg_sha256": actual_sha,
        "a_dd": 0.06,
        "disc_verdict": disc_verdict,
        "disc_beta_link_1sd_pct": disc_main["beta_link_1sd_pct"],
        "disc_p_boot": disc_main["p_boot_1sided"],
        "disc_ci90_pct": disc_main["ci90_pct"],
        "disc_pos_years": f"{disc_main['pos_years']}/{disc_main['total_years']}",
        "rep_beta_link_1sd_pct": rep_gate["beta_link_1sd_pct"],
        "rep_p_boot": rep_gate["p_boot_1sided"],
        "rep_gate_pass": rep_gate["gate_pass"],
        "report": "research_reframe/l7/rotation/results/REPORT_ROTATION_v04.md",
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(look_entry, ensure_ascii=False) + "\n")
    print(f"Saved {out_js} & logged look #2 to {ATTEMPTS_PATH}", flush=True)


def _write_report(payload: dict[str, Any]) -> None:
    d = payload["discovery"]
    r = payload["replication_2022_2024_gate"]
    s = payload["sensitivities"]

    lines: list[str] = []
    a = lines.append
    a("# E067 ROTATION v0.4 — Pre-Registered Discovery & 2022–24 Gate Report")
    a("")
    a(f"**Date:** {payload['timestamp']}  ")
    a(f"**Prereg:** [PREREG_ROTATION_v04.md](file:///d:/quant/research_reframe/l7/rotation/PREREG_ROTATION_v04.md) (`sha256 = {payload['prereg_sha256']}`)  ")
    a("**Spec:** [L7_ROTATION_SYNTHESIS_v0.4.md](file:///d:/quant/research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.4.md) + §5 Amendment A1 (`a = 6%`, `v = 2.0`, `H = 5d`, `min_constituents = 10`, WCR 9,999, SESOI `0.40%`).  ")
    a("**Artifact:** [rotation_v04_summary.json](file:///d:/quant/research_reframe/l7/rotation/results/rotation_v04_summary.json)")
    a("")
    a("---")
    a("")
    a("## 1. Primary Verdict Table — H1-relay (`β_link` per 1-SD of Causal `link_{s,m}`, Super-Episode FE)")
    a("")
    a("| Window | `n_events` (`≥2` Ep) | Super-Eps | `β_link` (1-SD) | CR1 SE | `t_obs` | **WCR `p` (1-sided, 9999)** | **90% CI** | 95% CI | Pos Years | **Verdict / Gate** |")
    a("|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|")
    a(
        f"| **Discovery (`2014-03-03..2021-12-10`, SW2014)** | {d['n_relay_events']} | {d['n_super_eps_ge2']} | "
        f"**`{d['beta_link_1sd_pct']:+.3f}%`** | `{d['se_cr1_pct']:.3f}%` | `{d['t_obs']:.2f}` | **`{d['p_boot_1sided']:.4f}`** | "
        f"`[{d['ci90_pct'][0]:+.3f}, {d['ci90_pct'][1]:+.3f}]%` | `[{d['ci95_pct'][0]:+.3f}, {d['ci95_pct'][1]:+.3f}]%` | "
        f"`{d['pos_years']}/{d['total_years']}` | **`{d['verdict']}`** |"
    )
    a(
        f"| **2022–24 Gate (`2022-01-04..2024-12-31`, SW2021)** | {r['n_relay_events']} | {r['n_super_eps_ge2']} | "
        f"**`{r['beta_link_1sd_pct']:+.3f}%`** | `{r['se_cr1_pct']:.3f}%` | `{r['t_obs']:.2f}` | **`{r['p_boot_1sided']:.4f}`** | "
        f"`[{r['ci90_pct'][0]:+.3f}, {r['ci90_pct'][1]:+.3f}]%` | `[{r['ci95_pct'][0]:+.3f}, {r['ci95_pct'][1]:+.3f}]%` | "
        f"`{r['pos_years']}/{r['total_years']}` | `{'GATE_PASS' if r['gate_pass'] else 'NO_GATE_PASS'}` |"
    )
    a("")
    if d["verdict"] != "PASS":
        a("> **Terminology Rule (v0.4 §0):** Because H1-relay did NOT pass, this report does NOT claim sector relay ('接力').")
        a("")

    a("## 2. Per-Year `link_std × Year` Interactions (Discovery `2014..2021` & `2022..2024`)")
    a("")
    a("| Year | `n_events` | `n_super_eps` | `β_link` (1-SD) | Positive? | Note |")
    a("|---|---:|---:|---:|---|---|")
    for src in (d, r):
        for yr, yd in src["per_year_interactions"].items():
            bstr = f"`{yd['beta_link_1sd_pct']:+.3f}%`" if yd["beta_link_1sd_pct"] is not None else "—"
            a(f"| {yr} | {yd['n_events']} | {yd['n_super_eps']} | {bstr} | {'YES' if yd['positive'] else 'no'} | {'sparse (<2 ep or <3 ev)' if yd['sparse'] else ''} |")

    a("")
    a("## 3. Descriptive Secondary Results (Not in Verdict per §5 A1)")
    a("")
    a("| Result | Window | `n` (`clusters`) | Estimate | CR1 SE | WCR `p` (1-sided) | 90% CI |")
    a("|---|---|---:|---:|---:|---:|---|")
    tp = d.get("temporal_placebo_pre20d")
    if tp:
        a(f"| Temporal Placebo (`[-20, -1]` pre-trigger `β_link`) | Disc | {tp['n_events']} ({tp['n_pre_eps_ge2']}) | `{tp['beta_link_1sd_pct']:+.3f}%` | `{tp['se_cr1_pct']:.3f}%` | `{tp['p_boot_1sided']:.4f}` | — |")
    for lbl, src in (("Disc", d), ("Rep 22–24", r)):
        st = src["descriptive_H1_state"]
        pl_j = src["descriptive_placebo_joint"]
        a(f"| H1-state (`β_A`) | {lbl} | {st['n_events']} ({st['n_clusters']}) | `{st['beta_A_pct']:+.3f}%` | `{st['se_cr1_pct']:.3f}%` | `{st['p_boot_1sided']:.4f}` | `[{st['ci90_pct'][0]:+.3f}, {st['ci90_pct'][1]:+.3f}]%` |")
        a(f"| Placebo-A Joint Diff (`β_A − β_pl`, `a_pl={pl_j['matched_a_pl']}`) | {lbl} | {st['n_events']} ({st['n_clusters']}) | `{pl_j['beta_diff_pct']:+.3f}%` | `{pl_j['se_cr1_pct']:.3f}%` | `{pl_j['p_boot_1sided']:.4f}` | `[{pl_j['ci90_pct'][0]:+.3f}, {pl_j['ci90_pct'][1]:+.3f}]%` |")

    a("")
    a("## 4. Sensitivities & 60-Day Give-Back (Discovery, Descriptive Only)")
    a("")
    a("| Sensitivity | `n_events` (`≥2` Ep) | Super-Eps | `β_link` (1-SD) | CR1 SE | WCR `p` (1-sided) | 90% CI |")
    a("|---|---:|---:|---:|---:|---:|---|")
    for sk, slbl in (
        ("ex_banks_nonbank_fin", "Excl. Banks & Non-Bank Financials"),
        ("a_08", "`a = 8%`"),
        ("a_10", "`a = 10%`"),
        ("v_15", "`v = 1.5`"),
        ("v_25", "`v = 2.5`"),
        ("H_1d", "Holding `H = 1d` (`t+1 → t+2 open`)"),
        ("H_10d", "Holding `H = 10d` (`t+1 → t+11 open`)"),
        ("H_20d", "Holding `H = 20d` (`t+1 → t+21 open`)"),
        ("giveback_60d_total_t1_to_t61", "60-Day Cumulative (`t+1 → t+61 open`)"),
        ("giveback_post5d_t6_to_t61", "60-Day Give-Back (`t+6 → t+61 open`)"),
    ):
        sv = s[sk]
        a(
            f"| {slbl} | {sv['n_relay_events']} | {sv['n_super_eps_ge2']} | `{sv['beta_link_1sd_pct']:+.3f}%` | "
            f"`{sv['se_cr1_pct']:.3f}%` | `{sv['p_boot_1sided']:.4f}` | `[{sv['ci90_pct'][0]:+.3f}, {sv['ci90_pct'][1]:+.3f}]%` |"
        )

    out_md = OUT_DIR / "REPORT_ROTATION_v04.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()
