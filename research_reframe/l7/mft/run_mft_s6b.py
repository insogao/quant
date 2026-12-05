"""L7 S6b (`l7/mft`) — Buy-at-Open / Intraday-Sell Hybrid Runner (H1, H2, H3, H1-rand vs R0).

Reuses cached S6 R0 order schedules, 5-min fill bars, and OOS per-tau percentile ranks.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import hashlib
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import EX_EPISODE_END, EX_EPISODE_START
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import paired_stationary_bootstrap_mean_diff
from research_reframe.l7.mft.data_export import (
    FILLS_CACHE_PATH,
    IC_VERIFY_PATH,
    MFT_DIR,
    MKT_DRIFT_CACHE_PATH,
    RANKS_CACHE_PATH,
    RESULTS_DIR,
)
from research_reframe.l7.mft.run_mft import (
    MEAN_BLOCK,
    N_BOOT,
    N_RAND_REPS,
    _get_b_base_schedules,
)
from research_reframe.l7.mft.sim import (
    N_TAU,
    extract_r0_order_schedule,
    replay_b_orders_intraday,
    resolve_random_tau_with_fallback,
    select_tau_for_order,
)

PREREG_S6B_PATH = MFT_DIR / "PREREG_S6b.md"
REPORT_S6B_PATH = MFT_DIR / "REPORT_S6b.md"
SUMMARY_S6B_JSON = RESULTS_DIR / "mft_s6b_summary.json"
TABLE_S6B_CSV = RESULTS_DIR / "mft_s6b_table.csv"

SEED_RAND_S6B: int = 2026120462
SEED_BOOT_H1_R0: int = 2026120471
SEED_BOOT_H1_H2: int = 2026120472
SEED_BOOT_H1_H3: int = 2026120473


def run_s6b() -> dict[str, Any]:
    t0 = time.perf_counter()

    assert PREREG_S6B_PATH.exists(), f"Missing {PREREG_S6B_PATH}"
    prereg_sha = hashlib.sha256(PREREG_S6B_PATH.read_bytes()).hexdigest()

    for p in (FILLS_CACHE_PATH, MKT_DRIFT_CACHE_PATH, RANKS_CACHE_PATH, IC_VERIFY_PATH):
        assert p.exists(), f"Missing cached S6 artifact: {p}"

    t_full, t_exbse, prepared, first_idx = _get_b_base_schedules()
    dates_idx, sid, arrays = prepared
    T = len(dates_idx)
    d_to_i = {pd.Timestamp(d).date(): i for i, d in enumerate(dates_idx)}

    fills_df = pl.read_parquet(FILLS_CACHE_PATH)
    mkt_drift_df = pl.read_parquet(MKT_DRIFT_CACHE_PATH)
    ranks_df = pl.read_parquet(RANKS_CACHE_PATH)
    ic_verify = json.loads(IC_VERIFY_PATH.read_text(encoding="utf-8"))

    # Build fast lookup tables
    vwap_lut: dict[tuple[int, int], np.ndarray] = {}
    ok_lut: dict[tuple[int, int], np.ndarray] = {}
    for d_v, s_v, ti, vw, fok in fills_df.iter_rows():
        di = d_to_i.get(d_v)
        si = sid.get(s_v)
        if di is None or si is None:
            continue
        k = (di, si)
        if k not in vwap_lut:
            vwap_lut[k] = np.full(N_TAU, np.nan, dtype=np.float64)
            ok_lut[k] = np.zeros(N_TAU, dtype=bool)
        if vw is not None:
            vwap_lut[k][int(ti)] = float(vw)
        ok_lut[k][int(ti)] = bool(fok)

    pct_lgbm_lut: dict[tuple[int, int], np.ndarray] = {}
    pct_mf_lut: dict[tuple[int, int], np.ndarray] = {}
    for d_v, s_v, ti, plg, pmf in ranks_df.iter_rows():
        di = d_to_i.get(d_v)
        si = sid.get(s_v)
        if di is None or si is None:
            continue
        k = (di, si)
        if k not in pct_lgbm_lut:
            pct_lgbm_lut[k] = np.full(N_TAU, np.nan, dtype=np.float64)
            pct_mf_lut[k] = np.full(N_TAU, np.nan, dtype=np.float64)
        if plg is not None:
            pct_lgbm_lut[k][int(ti)] = float(plg)
        if pmf is not None:
            pct_mf_lut[k][int(ti)] = float(pmf)

    mkt_open_to_tau = np.zeros((T, N_TAU), dtype=np.float64)
    for d_v, ti, md in mkt_drift_df.iter_rows():
        di = d_to_i.get(d_v)
        if di is not None and md is not None:
            mkt_open_to_tau[di, int(ti)] = float(md)

    ex_ep_mask_full = np.array([not (EX_EPISODE_START <= d.date() <= EX_EPISODE_END) for d in dates_idx], dtype=bool)
    ex_ep_mask = ex_ep_mask_full[first_idx:]

    sched_full = extract_r0_order_schedule(t_full, dates_idx, sid)
    sched_exbse = extract_r0_order_schedule(t_exbse, dates_idx, sid)

    def _build_hybrid_fill_map(
        sched: dict[int, dict[str, list[int]]],
        sell_rule: str,
        *,
        fixed_tau: int = 0,
        pct_lut: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> dict[tuple[int, int, str], tuple[int, float]]:
        """Buys ALWAYS execute at t+1 open (-1); sells execute by `sell_rule`."""
        out_m: dict[tuple[int, int, str], tuple[int, float]] = {}
        empty_p = np.full(N_TAU, np.nan, dtype=np.float64)
        empty_ok = np.zeros(N_TAU, dtype=bool)
        for di, bucket in sched.items():
            for si in bucket["buy"]:
                out_m[(di, si, "buy")] = (-1, float(arrays["open"][di, si]))
            for si in bucket["sell"]:
                k = (di, si)
                ok_a = ok_lut.get(k, empty_ok)
                vw_a = vwap_lut.get(k, empty_p)
                pc_a = pct_lut.get(k, empty_p) if pct_lut is not None else empty_p
                t_ch = select_tau_for_order("sell", pc_a, ok_a, rule=sell_rule, fixed_tau=fixed_tau)
                px = float(vw_a[t_ch]) if t_ch >= 0 else float(arrays["open"][di, si])
                out_m[(di, si, "sell")] = (t_ch, px)
        return out_m

    def _run_hybrid_both_lenses(
        sell_rule: str,
        *,
        fixed_tau: int = 0,
        pct_lut: dict[tuple[int, int], np.ndarray] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int, str], tuple[int, float]]]:
        fm_f = _build_hybrid_fill_map(sched_full, sell_rule, fixed_tau=fixed_tau, pct_lut=pct_lut)
        fm_e = _build_hybrid_fill_map(sched_exbse, sell_rule, fixed_tau=fixed_tau, pct_lut=pct_lut)
        rf = replay_b_orders_intraday(
            dates_idx, sid, arrays, first_idx, sched_full, fm_f,
            ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau,
            buy_before_sell_bridge=True,
        )
        re = replay_b_orders_intraday(
            dates_idx, sid, arrays, first_idx, sched_exbse, fm_e,
            ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau,
            buy_before_sell_bridge=True,
        )
        return rf, re, fm_f

    print("[S6b] Running R0, H1 (LGBM-owngroup), H2 (10:00), H3 (14:30), H1-MF (secondary)...", flush=True)
    r0_ref = replay_b_orders_intraday(
        dates_idx, sid, arrays, first_idx, sched_full, {},
        ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau,
        buy_before_sell_bridge=False,
    )
    r0_f, r0_e, _ = _run_hybrid_both_lenses("R0")
    max_r0_diff = float(np.max(np.abs(r0_f["daily_df"]["nav"].to_numpy() - r0_ref["daily_df"]["nav"].to_numpy())))
    assert max_r0_diff < 1e-5, f"Bridge R0 diverged from R0 reference: {max_r0_diff}"
    print(f"  [S6b Check] Bridge R0 vs R0 max |NAV diff| = {max_r0_diff:.2e}", flush=True)

    h1_f, h1_e, fm_h1_f = _run_hybrid_both_lenses("R-MF", pct_lut=pct_lgbm_lut)
    h2_f, h2_e, _ = _run_hybrid_both_lenses("R-fix", fixed_tau=0)
    h3_f, h3_e, _ = _run_hybrid_both_lenses("R-fix", fixed_tau=5)
    h1mf_f, h1mf_e, _ = _run_hybrid_both_lenses("R-MF", pct_lut=pct_mf_lut)

    # H1-rand (B = 500 replicates, sell-only permutation from H1's exact sell tau distribution)
    print(f"[S6b] Running H1-rand (B={N_RAND_REPS} replicates, sell-only tau permutation)...", flush=True)
    rng = np.random.default_rng(SEED_RAND_S6B)
    sell_order_keys = [(di, si) for di in sorted(sched_full) for si in sched_full[di]["sell"]]
    buy_order_keys = [(di, si) for di in sorted(sched_full) for si in sched_full[di]["buy"]]
    obs_st = np.array([fm_h1_f[(di, si, "sell")][0] for di, si in sell_order_keys], dtype=np.int32)
    base_buy_fm = {(di, si, "buy"): (-1, float(arrays["open"][di, si])) for di, si in buy_order_keys}

    empty_p = np.full(N_TAU, np.nan, dtype=np.float64)
    empty_ok = np.zeros(N_TAU, dtype=bool)
    rep_ex_lg = np.empty(N_RAND_REPS, dtype=np.float64)
    rep_ex_ar = np.empty(N_RAND_REPS, dtype=np.float64)
    rep_full_lg = np.empty(N_RAND_REPS, dtype=np.float64)
    rep_sell_pi_ex = np.empty(N_RAND_REPS, dtype=np.float64)
    rep_sell_pi_full = np.empty(N_RAND_REPS, dtype=np.float64)

    for r_i in range(N_RAND_REPS):
        p_st = rng.permutation(obs_st)
        fm = dict(base_buy_fm)
        for (di, si), tgt_t in zip(sell_order_keys, p_st):
            k = (di, si)
            t_res = resolve_random_tau_with_fallback(int(tgt_t), ok_lut.get(k, empty_ok))
            px = float(vwap_lut.get(k, empty_p)[t_res]) if t_res >= 0 else float(arrays["open"][di, si])
            fm[(di, si, "sell")] = (t_res, px)
        rr = replay_b_orders_intraday(
            dates_idx, sid, arrays, first_idx, sched_full, fm,
            ex_ep_mask_full=ex_ep_mask_full, mkt_open_to_tau=mkt_open_to_tau,
            buy_before_sell_bridge=True,
        )
        r_all = rr["daily_df"]["return_"].to_numpy(dtype=np.float64)
        g_all = np.log1p(np.maximum(r_all, -0.999999))
        r_ex = r_all[ex_ep_mask]
        g_ex = g_all[ex_ep_mask]
        rep_full_lg[r_i] = float(np.mean(g_all) * TRADING_DAYS_PER_YEAR_CN)
        rep_ex_ar[r_i] = float(np.mean(r_ex) * 1e4)
        rep_ex_lg[r_i] = float(np.mean(g_ex) * TRADING_DAYS_PER_YEAR_CN)
        rep_sell_pi_ex[r_i] = rr["sell_pi_ex_bp"]
        rep_sell_pi_full[r_i] = rr["sell_pi_full_bp"]

    def _logg_arr(res: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        r = res["daily_df"]["return_"].to_numpy(dtype=np.float64)
        g = np.log1p(np.maximum(r, -0.999999))
        return r, g

    r_h1_f, g_h1_f = _logg_arr(h1_f)
    r_h1_e, g_h1_e = _logg_arr(h1_e)
    r_r0_f, g_r0_f = _logg_arr(r0_f)
    r_r0_e, g_r0_e = _logg_arr(r0_e)
    r_h2_f, g_h2_f = _logg_arr(h2_f)
    r_h2_e, g_h2_e = _logg_arr(h2_e)
    r_h3_f, g_h3_f = _logg_arr(h3_f)

    obs_ex_lg = float(np.mean(g_h1_f[ex_ep_mask]) * TRADING_DAYS_PER_YEAR_CN)
    obs_ex_ar = float(np.mean(r_h1_f[ex_ep_mask]) * 1e4)
    obs_full_lg = float(np.mean(g_h1_f) * TRADING_DAYS_PER_YEAR_CN)

    t_h1_rand = {
        "n_reps": N_RAND_REPS,
        "obs_ex_logg": obs_ex_lg,
        "rand_ex_logg_mean": float(np.mean(rep_ex_lg)),
        "diff_ex_logg": float(obs_ex_lg - np.mean(rep_ex_lg)),
        "p_perm_ex_logg": float((1 + np.sum(rep_ex_lg >= obs_ex_lg)) / (N_RAND_REPS + 1)),
        "obs_ex_arith_bp": obs_ex_ar,
        "rand_ex_arith_mean_bp": float(np.mean(rep_ex_ar)),
        "diff_ex_arith_bp": float(obs_ex_ar - np.mean(rep_ex_ar)),
        "p_perm_ex_arith": float((1 + np.sum(rep_ex_ar >= obs_ex_ar)) / (N_RAND_REPS + 1)),
        "obs_full_logg": obs_full_lg,
        "rand_full_logg_mean": float(np.mean(rep_full_lg)),
        "diff_full_logg": float(obs_full_lg - np.mean(rep_full_lg)),
        "p_perm_full_logg": float((1 + np.sum(rep_full_lg >= obs_full_lg)) / (N_RAND_REPS + 1)),
        "obs_sell_pi_ex_bp": h1_f["sell_pi_ex_bp"],
        "rand_sell_pi_ex_mean_bp": float(np.mean(rep_sell_pi_ex)),
        "diff_sell_pi_ex_bp": float(h1_f["sell_pi_ex_bp"] - np.mean(rep_sell_pi_ex)),
        "p_perm_sell_pi_ex": float((1 + np.sum(rep_sell_pi_ex >= h1_f["sell_pi_ex_bp"])) / (N_RAND_REPS + 1)),
        "obs_sell_pi_full_bp": h1_f["sell_pi_full_bp"],
        "rand_sell_pi_full_mean_bp": float(np.mean(rep_sell_pi_full)),
        "p_perm_sell_pi_full": float((1 + np.sum(rep_sell_pi_full >= h1_f["sell_pi_full_bp"])) / (N_RAND_REPS + 1)),
    }

    def _boot_pair(g_a: np.ndarray, g_b: np.ndarray, r_a: np.ndarray, r_b: np.ndarray, seed: int) -> dict[str, float]:
        bg = paired_stationary_bootstrap_mean_diff(g_a, g_b, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=seed)
        br = paired_stationary_bootstrap_mean_diff(r_a, r_b, mean_block=MEAN_BLOCK, n_boot=N_BOOT, seed=seed + 100)
        return {
            "logg_diff_ann": float(bg["mean_diff"] * TRADING_DAYS_PER_YEAR_CN),
            "logg_se_ann": float(bg["boot_se"] * TRADING_DAYS_PER_YEAR_CN),
            "logg_p_two": float(bg["p_two_sided"]),
            "logg_p_one": float(bg["p_one_sided_gt"]),
            "arith_diff_bp": float(br["mean_diff"] * 1e4),
            "arith_se_bp": float(br["boot_se"] * 1e4),
            "arith_p_two": float(br["p_two_sided"]),
        }

    t_h1_r0_ex = _boot_pair(g_h1_f[ex_ep_mask], g_r0_f[ex_ep_mask], r_h1_f[ex_ep_mask], r_r0_f[ex_ep_mask], SEED_BOOT_H1_R0)
    t_h1_r0_full = _boot_pair(g_h1_f, g_r0_f, r_h1_f, r_r0_f, SEED_BOOT_H1_R0 + 1)
    t_h1_r0_exbse = _boot_pair(g_h1_e, g_r0_e, r_h1_e, r_r0_e, SEED_BOOT_H1_R0 + 2)

    t_h1_h2_ex = _boot_pair(g_h1_f[ex_ep_mask], g_h2_f[ex_ep_mask], r_h1_f[ex_ep_mask], r_h2_f[ex_ep_mask], SEED_BOOT_H1_H2)
    t_h1_h2_full = _boot_pair(g_h1_f, g_h2_f, r_h1_f, r_h2_f, SEED_BOOT_H1_H2 + 1)
    t_h1_h2_exbse = _boot_pair(g_h1_e, g_h2_e, r_h1_e, r_h2_e, SEED_BOOT_H1_H2 + 2)

    t_h1_h3_ex = _boot_pair(g_h1_f[ex_ep_mask], g_h3_f[ex_ep_mask], r_h1_f[ex_ep_mask], r_h3_f[ex_ep_mask], SEED_BOOT_H1_H3)
    t_h2_r0_ex = _boot_pair(g_h2_f[ex_ep_mask], g_r0_f[ex_ep_mask], r_h2_f[ex_ep_mask], r_r0_f[ex_ep_mask], SEED_BOOT_H1_H3 + 1)
    t_h3_r0_ex = _boot_pair(g_h3_f[ex_ep_mask], g_r0_f[ex_ep_mask], r_h3_f[ex_ep_mask], r_r0_f[ex_ep_mask], SEED_BOOT_H1_H3 + 2)

    # Verdict classification per PREREG_S6b.md
    beats_r0 = (t_h1_r0_ex["logg_diff_ann"] > 0.0) and (t_h1_r0_ex["logg_p_two"] < 0.05 or t_h1_r0_exbse["logg_diff_ann"] > 0.0)
    beats_rand = (t_h1_rand["diff_ex_logg"] > 0.0) and (t_h1_rand["p_perm_ex_logg"] < 0.05)
    beats_h2 = t_h1_h2_ex["logg_diff_ann"] > 0.0
    if beats_r0 and beats_rand and beats_h2:
        verdict = "CANDIDATE_HYBRID_PASS"
    elif beats_r0 and not beats_rand:
        verdict = "CANDIDATE_DELAY_ONLY"
    elif beats_rand or (beats_h2 and t_h1_h2_ex["logg_p_two"] < 0.05):
        verdict = "CANDIDATE_MECHANISM_ONLY"
    else:
        verdict = "NULL_DESCRIPTIVE"

    print(
        f"  [Test 1: H1 vs R0 (ex-ep)] LogG={t_h1_r0_ex['logg_diff_ann']*100:+.2f}%/yr (SE={t_h1_r0_ex['logg_se_ann']*100:.2f}%, p2={t_h1_r0_ex['logg_p_two']:.4f}, p1={t_h1_r0_ex['logg_p_one']:.4f}); "
        f"Full={t_h1_r0_full['logg_diff_ann']*100:+.2f}%/yr (p2={t_h1_r0_full['logg_p_two']:.4f}); ex-BSE={t_h1_r0_exbse['logg_diff_ann']*100:+.2f}%/yr (p2={t_h1_r0_exbse['logg_p_two']:.4f})",
        flush=True,
    )
    print(
        f"  [Test 2: H1 vs H1-rand (ex-ep, B={N_RAND_REPS})] LogG obs={obs_ex_lg*100:+.2f}% vs rand={t_h1_rand['rand_ex_logg_mean']*100:+.2f}% "
        f"(Δ={t_h1_rand['diff_ex_logg']*100:+.2f}%/yr, p_perm={t_h1_rand['p_perm_ex_logg']:.4f}); "
        f"SellPI={h1_f['sell_pi_ex_bp']:+.2f} vs {t_h1_rand['rand_sell_pi_ex_mean_bp']:+.2f}bp (Δ={t_h1_rand['diff_sell_pi_ex_bp']:+.2f}bp, p_perm={t_h1_rand['p_perm_sell_pi_ex']:.4f})",
        flush=True,
    )
    print(
        f"  [Test 3: H1 vs H2 (ex-ep)] LogG={t_h1_h2_ex['logg_diff_ann']*100:+.2f}%/yr (SE={t_h1_h2_ex['logg_se_ann']*100:.2f}%, p2={t_h1_h2_ex['logg_p_two']:.4f}); "
        f"SellPI={h1_f['sell_pi_ex_bp'] - h2_f['sell_pi_ex_bp']:+.2f}bp",
        flush=True,
    )

    variants = [
        ("R0: Buy Open / Sell Open", r0_f, r0_e),
        ("H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)", h1_f, h1_e),
        ("H2: Buy Open / Sell R-fix(10:00)", h2_f, h2_e),
        ("H3: Buy Open / Sell R-fix(14:30)", h3_f, h3_e),
        ("H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)", h1mf_f, h1mf_e),
    ]

    opening_rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for name, rf, re in variants:
        opening_rows.extend(summarize_three_lens_returns(rf["daily_df"], re["daily_df"], variant=name))
        gs_f = geometric_summary(rf["daily_df"]["return_"].to_numpy(dtype=np.float64))
        gs_e = geometric_summary(re["daily_df"]["return_"].to_numpy(dtype=np.float64))
        gs_x = geometric_summary(rf["daily_df"]["return_"].to_numpy(dtype=np.float64)[ex_ep_mask])
        csv_rows.append(
            {
                "variant": name,
                "mean_tau_sell": round(rf["mean_tau_sell"], 3),
                "n_open_fallback_sell": rf["n_open_fallback_sell"],
                "sell_pi_ex_bp": round(rf["sell_pi_ex_bp"], 2),
                "sell_pi_mktadj_ex_bp": round(rf["sell_pi_mktadj_ex_bp"], 2),
                "sell_pi_full_bp": round(rf["sell_pi_full_bp"], 2),
                "full_cagr": round(gs_f["cagr"], 5),
                "full_logg": round(gs_f["log_growth"], 5),
                "full_mdd": round(gs_f["mdd"], 5),
                "full_calmar": round(gs_f["calmar"], 3),
                "exbse_cagr": round(gs_e["cagr"], 5),
                "exbse_logg": round(gs_e["log_growth"], 5),
                "exbse_mdd": round(gs_e["mdd"], 5),
                "exbse_calmar": round(gs_e["calmar"], 3),
                "exep_cagr": round(gs_x["cagr"], 5),
                "exep_logg": round(gs_x["log_growth"], 5),
                "exep_arith_bp": round(gs_x["arith_bp_d"], 3),
                "exep_mdd": round(gs_x["mdd"], 5),
                "exep_calmar": round(gs_x["calmar"], 3),
                "mean_bridge_frac": round(rf["mean_bridge_frac"], 5),
                "max_bridge_frac": round(rf["max_bridge_frac"], 5),
                "min_eod_cash_frac": round(rf["min_eod_cash_frac"], 5),
                "n_neg_eod_cash_days": rf["n_neg_eod_cash_days"],
            }
        )
    pd.DataFrame(csv_rows).to_csv(TABLE_S6B_CSV, index=False, encoding="utf-8-sig")

    lines = [
        "# L7 S6b (`l7/mft`) — Buy-at-Open / Intraday-Sell Hybrid Report",
        "",
        f"- **Verdict (Descriptive / Candidate-Only; 2022–2024 spent):** **`{verdict}`**.",
        f"- **Pre-registration Addendum:** [`PREREG_S6b.md`](file:///D:/quant/research_reframe/l7/mft/PREREG_S6b.md) (`sha256`: `{prereg_sha}`).",
        f"- **Accounting Note (Strictly Causal Intraday Cash Bridge):** `09:30` buys are sized strictly from `09:30` open marks + open-estimated sell proceeds (`max |Bridge R0 − R0 NAV| = {max_r0_diff:.2e}`), assuming an interest-free intraday bridge repaid by same-day `10:00–14:30` sell proceeds. For `H1`, mean intraday bridge on buy days = `{h1_f['mean_bridge_frac']*100:.2f}%` of NAV, max = `{h1_f['max_bridge_frac']*100:.2f}%`, min EOD cash = `{h1_f['min_eod_cash_frac']*100:.2f}%` (`{h1_f['n_neg_eod_cash_days']}` negative EOD cash days out of `720`).",
        "- **Three Primary Tests (`ex-2024-09..11`, Primary Lens):**",
        f"  1. **`H1 vs R0` (paired boot, `block=20, B=10,000`):** Log-Growth `{t_h1_r0_ex['logg_diff_ann']*100:+.2f}%/yr` (`SE={t_h1_r0_ex['logg_se_ann']*100:.2f}%`, **`p_two={t_h1_r0_ex['logg_p_two']:.4f}`**, `p_one={t_h1_r0_ex['logg_p_one']:.4f}`); Arith `{t_h1_r0_ex['arith_diff_bp']:+.2f} bp/d` (`p_two={t_h1_r0_ex['arith_p_two']:.4f}`). *(Full: `{t_h1_r0_full['logg_diff_ann']*100:+.2f}%/yr`, `p2={t_h1_r0_full['logg_p_two']:.4f}`; ex-BSE: `{t_h1_r0_exbse['logg_diff_ann']*100:+.2f}%/yr`, `p2={t_h1_r0_exbse['logg_p_two']:.4f}`.)*",
        f"  2. **`H1 vs H1-rand` (`B = {N_RAND_REPS}` sell-`τ` perms):** Book Log-Growth obs `{obs_ex_lg*100:+.2f}%` vs rand `{t_h1_rand['rand_ex_logg_mean']*100:+.2f}%` (`Δ={t_h1_rand['diff_ex_logg']*100:+.2f}%/yr`, **`p_perm={t_h1_rand['p_perm_ex_logg']:.4f}`**); Sell PI obs `{h1_f['sell_pi_ex_bp']:+.2f} bp` vs rand `{t_h1_rand['rand_sell_pi_ex_mean_bp']:+.2f} bp` (`Δ={t_h1_rand['diff_sell_pi_ex_bp']:+.2f} bp`, **`p_perm={t_h1_rand['p_perm_sell_pi_ex']:.4f}`**).",
        f"  3. **`H1 vs H2` (`R-MF` vs `R-fix(10:00)`, paired boot):** Log-Growth `{t_h1_h2_ex['logg_diff_ann']*100:+.2f}%/yr` (`SE={t_h1_h2_ex['logg_se_ann']*100:.2f}%`, **`p_two={t_h1_h2_ex['logg_p_two']:.4f}`**, `p_one={t_h1_h2_ex['logg_p_one']:.4f}`); Sell PI `{h1_f['sell_pi_ex_bp'] - h2_f['sell_pi_ex_bp']:+.2f} bp` (`{h1_f['sell_pi_ex_bp']:+.2f}` vs `{h2_f['sell_pi_ex_bp']:+.2f} bp`).",
        "",
        "## 1. Opening Three-Lens & Per-Year Returns Table (Buy at `t+1` Open, Vary Sell Execution)",
        "",
        format_three_lens_returns_table(opening_rows),
        "",
        "## 2. Three Primary Tests & Companion Benchmarks",
        "",
        "| Comparison | Lens | Δ Log-Growth (×242) | SE (×242) | Δ Arith (bp/d) | `p_two` / `p_perm` | `p_one (>0)` | Δ Sell PI (bp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| **Primary 1: `H1 vs R0`** | `ex-2024-09..11` | {t_h1_r0_ex['logg_diff_ann']*100:+.2f}% | {t_h1_r0_ex['logg_se_ann']*100:.2f}% | {t_h1_r0_ex['arith_diff_bp']:+.2f} | **{t_h1_r0_ex['logg_p_two']:.4f}** | {t_h1_r0_ex['logg_p_one']:.4f} | {h1_f['sell_pi_ex_bp']:+.2f} |",
        f"| **Primary 2: `H1 vs H1-rand` (`B=500`)** | `ex-2024-09..11` | {t_h1_rand['diff_ex_logg']*100:+.2f}% | — | {t_h1_rand['diff_ex_arith_bp']:+.2f} | **{t_h1_rand['p_perm_ex_logg']:.4f}** | — | {t_h1_rand['diff_sell_pi_ex_bp']:+.2f} (`p={t_h1_rand['p_perm_sell_pi_ex']:.4f}`) |",
        f"| **Primary 3: `H1 vs H2 (10:00)`** | `ex-2024-09..11` | {t_h1_h2_ex['logg_diff_ann']*100:+.2f}% | {t_h1_h2_ex['logg_se_ann']*100:.2f}% | {t_h1_h2_ex['arith_diff_bp']:+.2f} | **{t_h1_h2_ex['logg_p_two']:.4f}** | {t_h1_h2_ex['logg_p_one']:.4f} | {h1_f['sell_pi_ex_bp'] - h2_f['sell_pi_ex_bp']:+.2f} |",
        f"| Companion: `H1 vs R0` | `Full` | {t_h1_r0_full['logg_diff_ann']*100:+.2f}% | {t_h1_r0_full['logg_se_ann']*100:.2f}% | {t_h1_r0_full['arith_diff_bp']:+.2f} | {t_h1_r0_full['logg_p_two']:.4f} | {t_h1_r0_full['logg_p_one']:.4f} | {h1_f['sell_pi_full_bp']:+.2f} |",
        f"| Companion: `H1 vs R0` | `ex-BSE` | {t_h1_r0_exbse['logg_diff_ann']*100:+.2f}% | {t_h1_r0_exbse['logg_se_ann']*100:.2f}% | {t_h1_r0_exbse['arith_diff_bp']:+.2f} | {t_h1_r0_exbse['logg_p_two']:.4f} | {t_h1_r0_exbse['logg_p_one']:.4f} | {h1_e['sell_pi_full_bp']:+.2f} |",
        f"| Companion: `H1 vs H3 (14:30)` | `ex-2024-09..11` | {t_h1_h3_ex['logg_diff_ann']*100:+.2f}% | {t_h1_h3_ex['logg_se_ann']*100:.2f}% | {t_h1_h3_ex['arith_diff_bp']:+.2f} | {t_h1_h3_ex['logg_p_two']:.4f} | {t_h1_h3_ex['logg_p_one']:.4f} | {h1_f['sell_pi_ex_bp'] - h3_f['sell_pi_ex_bp']:+.2f} |",
        f"| Companion: `H2 (10:00) vs R0` | `ex-2024-09..11` | {t_h2_r0_ex['logg_diff_ann']*100:+.2f}% | {t_h2_r0_ex['logg_se_ann']*100:.2f}% | {t_h2_r0_ex['arith_diff_bp']:+.2f} | {t_h2_r0_ex['logg_p_two']:.4f} | {t_h2_r0_ex['logg_p_one']:.4f} | {h2_f['sell_pi_ex_bp']:+.2f} |",
        f"| Companion: `H3 (14:30) vs R0` | `ex-2024-09..11` | {t_h3_r0_ex['logg_diff_ann']*100:+.2f}% | {t_h3_r0_ex['logg_se_ann']*100:.2f}% | {t_h3_r0_ex['arith_diff_bp']:+.2f} | {t_h3_r0_ex['logg_p_two']:.4f} | {t_h3_r0_ex['logg_p_one']:.4f} | {h3_f['sell_pi_ex_bp']:+.2f} |",
        "",
        "## 3. Per-Trade Sell Price Improvement & Intraday Cash-Bridge Diagnostics",
        "",
        "| Variant | Mean Sell `τ` | Sell Open Fallbacks | Raw Sell PI `ex-ep` (bp) | Mkt-Adj Sell PI `ex-ep` (bp) | Raw Sell PI Full (bp) | Mean / Max Bridge (% NAV) | Min EOD Cash (% NAV) | Neg EOD Cash Days |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in csv_rows:
        mt = "open" if r["mean_tau_sell"] < 0 else f"{r['mean_tau_sell']:.2f}"
        lines.append(
            f"| **{r['variant']}** | {mt} | {r['n_open_fallback_sell']} | {r['sell_pi_ex_bp']:+.2f} | "
            f"{r['sell_pi_mktadj_ex_bp']:+.2f} | {r['sell_pi_full_bp']:+.2f} | "
            f"{r['mean_bridge_frac']*100:.2f}% / {r['max_bridge_frac']*100:.2f}% | "
            f"{r['min_eod_cash_frac']*100:.2f}% | {r['n_neg_eod_cash_days']} |"
        )
    lines.append(
        f"| **`H1-rand` Mean (`B={N_RAND_REPS}`)** | {h1_f['mean_tau_sell']:.2f} | — | {t_h1_rand['rand_sell_pi_ex_mean_bp']:+.2f} | — | "
        f"{t_h1_rand['rand_sell_pi_full_mean_bp']:+.2f} | — | — | — |"
    )

    lines.extend(
        [
            "",
            "## 4. Artifacts",
            "",
            f"- [`mft_s6b_summary.json`](file:///{SUMMARY_S6B_JSON.as_posix()})",
            f"- [`mft_s6b_table.csv`](file:///{TABLE_S6B_CSV.as_posix()})",
            f"- Elapsed: `{time.perf_counter()-t0:.1f}s`, RSS: `{tree_rss_gib():.2f} GiB`.",
        ]
    )

    REPORT_S6B_PATH.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "prereg_s6b_sha256": prereg_sha,
        "verdict": verdict,
        "max_r0_bridge_nav_diff": max_r0_diff,
        "ic_verify": ic_verify,
        "test_h1_vs_r0_ex": t_h1_r0_ex,
        "test_h1_vs_r0_full": t_h1_r0_full,
        "test_h1_vs_r0_exbse": t_h1_r0_exbse,
        "test_h1_vs_h1_rand": t_h1_rand,
        "test_h1_vs_h2_ex": t_h1_h2_ex,
        "test_h1_vs_h2_full": t_h1_h2_full,
        "test_h1_vs_h2_exbse": t_h1_h2_exbse,
        "test_h1_vs_h3_ex": t_h1_h3_ex,
        "test_h2_vs_r0_ex": t_h2_r0_ex,
        "test_h3_vs_r0_ex": t_h3_r0_ex,
        "table_rows": csv_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rss_gib": round(tree_rss_gib(), 2),
    }
    SUMMARY_S6B_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\n[S6b DONE] verdict={verdict} in {summary['elapsed_sec']:.1f}s (RSS={summary['rss_gib']:.2f} GiB)", flush=True)
    return summary


if __name__ == "__main__":
    run_s6b()
