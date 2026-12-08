"""Run Amendment v0.2b (I060b) 7-spec conjunction test + combined 44-spec Romano–Wolf & DSR (`M_full=3,416`).

Ultra-slim RSS (< 2.5 GiB): builds all daily pick dicts from OOF + cached `i060b_flags` first,
frees all 10.5M-row frames, THEN loads slim `MarketMatrices` for fast portfolio simulation.
Strictly <= 2024-12-31, CPU-only, EXEC_v2 + VWAP5 + NearLimit50 lenses.
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import polars as pl

from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.rearview.data_prep import (
    PANEL_CACHE_PATH,
    REARVIEW_DIR,
    RESULTS_DIR,
    attach_i060b_booleans,
)
from research_reframe.l7.rearview.exits import (
    LENS_EXEC_V2,
    LENS_NEARLIMIT50,
    LENS_VWAP5,
    ExitSpec,
    simulate_portfolio,
)
from research_reframe.l7.rearview.fix_i060_and_audit import simulate_binary_rule_realistic_n20
from research_reframe.l7.rearview.run_rearview import (
    EXIT_SPECS,
    EXTRA_CELL_H,
    EXTRA_CELL_NAMES,
    OOF_CACHE_PATH,
    SEED_MAIN,
    STAGE_A_NPZ,
    SUMMARY_JSON,
    _first_day_ge,
    _last_day_le,
    build_binary_rule_picks,
    build_ew_and_microcap_benchmarks,
    build_top_n_picks,
    build_vol_matched_random_benchmark,
    compute_lift_stats_for_picks,
    load_slim_market,
)
from research_reframe.l7.rearview.stats_utils import (
    deflated_sharpe_ratio,
    hac_mean_t,
    romano_wolf_stepdown_stationary,
    stationary_block_bootstrap_p,
    summarize_by_lenses,
    summarize_return_curve,
)

I060B_FLAGS_CACHE: Path = RESULTS_DIR / "i060b_flags_2013_2024.parquet"


def _to_i16_picks(d: dict[int, list[int]]) -> dict[int, np.ndarray]:
    return {k: np.asarray(v, dtype=np.int16) for k, v in d.items()}


def _as_list_dict(d: dict[int, Any]) -> dict[int, list[int]]:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else list(v)) for k, v in d.items() if len(v) > 0}


def build_all_picks_slim(K_frozen: int) -> dict[str, Any]:
    """Read OOF + cached I060b flags, build compact int16 pick dicts, and save to pickle."""
    import pickle
    cache_p = RESULTS_DIR / "_i060b_picks_i16.pkl"
    if cache_p.exists():
        with cache_p.open("rb") as f:
            return pickle.load(f)

    t0 = time.perf_counter()
    assert I060B_FLAGS_CACHE.exists(), f"Missing {I060B_FLAGS_CACHE}"

    base_cols = ["date", "symbol", "day_id", "sym_id", "eligible_sig_t", "i060_A", "i060_B", "i060_C"]
    oof_b = pl.read_parquet(OOF_CACHE_PATH, columns=base_cols).with_columns(pl.col("date").cast(pl.Date))
    fl = pl.read_parquet(I060B_FLAGS_CACHE).with_columns(pl.col("date").cast(pl.Date))
    assert_max_date_le_2024(fl, "i060b_flags", "date")
    jn = oof_b.join(fl, on=["date", "symbol"], how="left")
    assert len(jn) == len(oof_b), f"Join row mismatch {len(jn)} != {len(oof_b)}"
    del oof_b, fl

    d_oof = jn["day_id"].to_numpy()
    s_oof = jn["sym_id"].to_numpy()
    elig = jn["eligible_sig_t"].fill_null(False).to_numpy().astype(bool, copy=False)

    i060a_A = jn["i060_A"].fill_null(False).to_numpy()
    i060a_B = jn["i060_B"].fill_null(False).to_numpy()
    i060a_C = jn["i060_C"].fill_null(False).to_numpy()
    b_A = jn["i060b_A"].fill_null(False).to_numpy()
    b_B = jn["i060b_B"].fill_null(False).to_numpy()
    b_C = jn["i060b_C"].fill_null(False).to_numpy()
    b_ABC_no_excl = (
        jn["i060b_A_raw"].fill_null(False).to_numpy()
        & jn["i060b_B_raw"].fill_null(False).to_numpy()
        & jn["i060b_C_raw"].fill_null(False).to_numpy()
    )
    del jn
    gc.collect()

    i060a_picks = {
        "A_Uptrend": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_A, elig)),
        "B_VolBurst20": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_B, elig)),
        "C_QuietPullback": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_C, elig)),
        "AB_Uptrend_VolBurst": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_A & i060a_B, elig)),
        "AC_Uptrend_Pullback": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_A & i060a_C, elig)),
        "BC_VolBurst_Pullback": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_B & i060a_C, elig)),
        "ABC_Conjunction": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, i060a_A & i060a_B & i060a_C, elig)),
    }
    i060b_picks = {
        "A_b_UptrendSlope": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_A, elig)),
        "B_b_UpBeiliangClean": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_B, elig)),
        "C_b_QuietPullbackJ13": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_C, elig)),
        "AB_b_Uptrend_Beiliang": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_A & b_B, elig)),
        "AC_b_Uptrend_Pullback": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_A & b_C, elig)),
        "BC_b_Beiliang_Pullback": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_B & b_C, elig)),
        "ABC_b_Conjunction": _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_A & b_B & b_C, elig)),
    }
    pk_b_noexcl = _to_i16_picks(build_binary_rule_picks(d_oof, s_oof, b_ABC_no_excl, elig))
    del i060a_A, i060a_B, i060a_C, b_A, b_B, b_C, b_ABC_no_excl
    gc.collect()

    p_any = pl.read_parquet(OOF_CACHE_PATH, columns=["p_any"])["p_any"].to_numpy()
    picks_by_N = {N: _to_i16_picks(build_top_n_picks(d_oof, s_oof, p_any, elig, N)) for N in (10, 20, 30)}
    del p_any

    picks_arch = {}
    for k in range(K_frozen):
        col = f"p_arch_{k+1}"
        sc = pl.read_parquet(OOF_CACHE_PATH, columns=[col])[col].to_numpy()
        picks_arch[k] = _to_i16_picks(build_top_n_picks(d_oof, s_oof, sc, elig, 20))
        del sc

    picks_extra = {}
    for cn in EXTRA_CELL_NAMES:
        col = f"extra_{cn}"
        sc = pl.read_parquet(OOF_CACHE_PATH, columns=[col])[col].to_numpy()
        picks_extra[cn] = _to_i16_picks(build_top_n_picks(d_oof, s_oof, sc, elig, 20))
        del sc

    del d_oof, s_oof, elig
    gc.collect()
    res = {
        "i060a_picks": i060a_picks,
        "i060b_picks": i060b_picks,
        "pk_b_noexcl": pk_b_noexcl,
        "picks_by_N": picks_by_N,
        "picks_arch": picks_arch,
        "picks_extra": picks_extra,
    }
    with cache_p.open("wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[I060b] Cached compact int16 pick dicts in {time.perf_counter()-t0:.1f}s (RSS={tree_rss_gib():.2f} GiB)", flush=True)
    return res


def main() -> None:
    import sys
    t0 = time.perf_counter()
    s = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    K_frozen = int(s["K_frozen"])
    M_full = 21 * 3 * 6 * (1 + K_frozen) + 7 + 7  # 3,416
    prereg_v02b_sha = hashlib.sha256((REARVIEW_DIR / "PREREG.md").read_bytes()).hexdigest()

    # Step 1: Build compact int16 picks cache (if --picks-only, exit cleanly so OS releases Polars arena!)
    pks = build_all_picks_slim(K_frozen)
    if "--picks-only" in sys.argv:
        print("[I060b] --picks-only complete; exiting cleanly to release Polars arena.", flush=True)
        return

    # Step 2: Load slim market matrices & primary event labels
    mkt, _, _, elig_sig, elig_entry, vol_t, amt_t = load_slim_market()
    dates = mkt.dates
    d_2013_s = _first_day_ge(dates, dt.date(2013, 1, 1))
    d_2019_e = _last_day_le(dates, dt.date(2019, 12, 31))
    d_2020_s = _first_day_ge(dates, dt.date(2020, 1, 1))
    d_2024_e = _last_day_le(dates, dt.date(2024, 12, 31))

    ev_npz = np.load(STAGE_A_NPZ)
    prim_y_up = ev_npz["prim_y_up"].copy()
    prim_y_dn = ev_npz["prim_y_dn"].copy()
    ev_npz.close()
    del ev_npz
    gc.collect()
    print(f"[I060b] Market matrices loaded (RSS={tree_rss_gib():.2f} GiB)", flush=True)

    ew_disc = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2013_s, end_day=d_2019_e, H=10, exclude_bse=False)
    ew_rep_full = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2020_s, end_day=d_2024_e, H=10, exclude_bse=False)
    ew_rep_exbse = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2020_s, end_day=d_2024_e, H=10, exclude_bse=True)

    # =========================================================================
    # PART 1: Evaluate all 7 Amendment v0.2b (I060b) specs across 3 lenses
    # =========================================================================
    i060b_results: list[dict[str, Any]] = []
    i060b_abc_pass: dict[str, Any] = {}
    rw_b_names: list[str] = []
    rw_b_cols: list[np.ndarray] = []

    print("\n=== EVALUATING 7 AMENDMENT v0.2b (I060b) SPECS (N=20 realistic ticket scale) ===", flush=True)
    for idx_sp, (sp_name, pk_sp_raw) in enumerate(pks["i060b_picks"].items()):
        pk_sp = _as_list_dict(pk_sp_raw)
        lift_d = compute_lift_stats_for_picks(pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e))
        lift_r = compute_lift_stats_for_picks(pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e))
        lift_rx = compute_lift_stats_for_picks(
            pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e),
            exclude_bse=True, bse_arr=mkt.is_bse_sym_arr,
        )

        rng_tpl = np.random.default_rng(SEED_MAIN + 4000 + idx_sp)
        pk_cap = {
            d: (ps if len(ps) <= 20 else [int(x) for x in rng_tpl.choice(ps, size=20, replace=False)])
            for d, ps in pk_sp.items()
        }

        lens_d, lens_rf, lens_rx = {}, {}, {}
        ex_d_v2 = None
        n_b = 30 if sp_name == "ABC_b_Conjunction" else 15

        for lens in (LENS_EXEC_V2, LENS_VWAP5, LENS_NEARLIMIT50):
            sd = simulate_binary_rule_realistic_n20(
                mkt, pk_sp, start_day=d_2013_s, end_day=d_2019_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False, B_sub=n_b, seed=SEED_MAIN + 4100 + idx_sp,
            )
            srf = simulate_binary_rule_realistic_n20(
                mkt, pk_sp, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False, B_sub=n_b, seed=SEED_MAIN + 4200 + idx_sp,
            )
            srx = simulate_binary_rule_realistic_n20(
                mkt, pk_sp, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True, B_sub=n_b, seed=SEED_MAIN + 4300 + idx_sp,
            )
            vm_d = build_vol_matched_random_benchmark(
                mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False,
                dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 4400 + idx_sp,
            )["daily_ret_mean"]
            vm_rf = build_vol_matched_random_benchmark(
                mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False,
                dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 4500 + idx_sp,
            )["daily_ret_mean"]
            vm_rx = build_vol_matched_random_benchmark(
                mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True,
                dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 4600 + idx_sp,
            )["daily_ret_mean"]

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
        rw_b_names.append(f"I060b_{sp_name}")
        rw_b_cols.append(ex_d_v2)

        dd = lens_d["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        dx = lens_d["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2015"]
        rd = lens_rf["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        re = lens_rf["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2024_09_11"]
        rx = lens_rx["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        vw = lens_d["VWAP5"]["vs_VolMatched_Rand"]["full"]
        nl = lens_d["NearLimit50"]["vs_VolMatched_Rand"]["full"]
        d_k = round(float(np.mean([len(pk_sp.get(d, [])) for d in range(d_2013_s, d_2019_e + 1)])), 2)
        r_k = round(float(np.mean([len(pk_sp.get(d, [])) for d in range(d_2020_s, d_2024_e + 1)])), 2)
        print(
            f"  {sp_name:24s} | k={d_k:6.1f}/{r_k:6.1f} | exp={lens_d['EXEC_v2']['avg_exposure']:.2f} | "
            f"DISC lift_r={lift_d['up_down_lift_ratio']:.3f} ({lift_d['up_lift']:.2f}/{lift_d['dn_lift']:.2f}), "
            f"LogG={dd['log_growth_pct']:+6.2f}%, ex_VM={dd['excess_arith_bp_d']:+5.2f}(t={dd['excess_hac_t']}), "
            f"ex15={dx['excess_arith_bp_d']:+5.2f}(t={dx['excess_hac_t']}) | VWAP5={vw['excess_arith_bp_d']:+5.2f} NL50={nl['excess_arith_bp_d']:+5.2f} | "
            f"REP lift_r={lift_r['up_down_lift_ratio']:.3f}, LogG={rd['log_growth_pct']:+6.2f}%, ex_VM={rd['excess_arith_bp_d']:+5.2f}(t={rd['excess_hac_t']}), "
            f"ex-ep={re['excess_arith_bp_d']:+5.2f}(t={re['excess_hac_t']}), ex-BSE={rx['excess_arith_bp_d']:+5.2f}(t={rx['excess_hac_t']})",
            flush=True,
        )

        i060b_results.append({
            "spec": sp_name,
            "disc_active_days": sum(1 for d in range(d_2013_s, d_2019_e + 1) if len(pk_sp.get(d, [])) > 0),
            "disc_mean_picks_per_day": d_k,
            "rep_active_days": sum(1 for d in range(d_2020_s, d_2024_e + 1) if len(pk_sp.get(d, [])) > 0),
            "rep_mean_picks_per_day": r_k,
            "lift_disc": lift_d, "lift_rep": lift_r, "lift_rep_exbse": lift_rx,
            "disc_lenses": lens_d, "rep_full_lenses": lens_rf, "rep_exbse_lenses": lens_rx,
        })

        if sp_name == "ABC_b_Conjunction":
            bp = stationary_block_bootstrap_p(ex_d_v2, B=5000, mean_block=20.0, seed=SEED_MAIN + 4601)
            dsr_b = deflated_sharpe_ratio(ex_d_v2, n_trials=M_full)
            p1 = (dd["excess_hac_t"] is not None and dd["excess_hac_t"] > 2.0 and bp < 0.05)
            p2 = (lens_d["EXEC_v2"]["vs_MicroCap_Q1"]["excess_arith_bp_d"] > 0 and lens_d["EXEC_v2"]["vs_Const_ebar"]["excess_arith_bp_d"] > 0)
            p3 = (dx["excess_hac_t"] is not None and dx["excess_hac_t"] > 1.5 and dx["excess_arith_bp_d"] > 0)
            p4 = (lift_d["up_down_lift_ratio"] > 1.25)
            p5 = (dsr_b["dsr_z"] > 0.0)
            p6 = (
                rx["excess_hac_t"] is not None and rx["excess_hac_t"] > 1.5 and rx["excess_arith_bp_d"] > 0
                and re["excess_hac_t"] is not None and re["excess_hac_t"] > 1.5 and re["excess_arith_bp_d"] > 0
            )
            vs_d = [int(vol_t[d, sym]) for d in range(d_2013_s, d_2019_e + 1) for sym in pk_sp.get(d, [])]
            as_d = [int(amt_t[d, sym]) for d in range(d_2013_s, d_2019_e + 1) for sym in pk_sp.get(d, [])]
            va, aa = np.array(vs_d), np.array(as_d)
            i060b_abc_pass = {
                "boot_p": round(bp, 4), "dsr_M_full_3416": dsr_b,
                "rule_1": bool(p1), "rule_2": bool(p2), "rule_3": bool(p3),
                "rule_4": bool(p4), "rule_5": bool(p5), "rule_6": bool(p6),
                "all_6_pass": bool(p1 and p2 and p3 and p4 and p5 and p6),
                "disc_const_excess_bp_d": lens_d["EXEC_v2"]["vs_Const_ebar"]["excess_arith_bp_d"],
                "disc_mc_excess_bp_d": lens_d["EXEC_v2"]["vs_MicroCap_Q1"]["excess_arith_bp_d"],
                "tilt_disc": {
                    "n": len(va),
                    "vol_T0": round(float((va == 0).mean()), 3) if len(va) else None,
                    "vol_T1": round(float((va == 1).mean()), 3) if len(va) else None,
                    "vol_T2": round(float((va == 2).mean()), 3) if len(va) else None,
                    "amt_T0": round(float((aa == 0).mean()), 3) if len(aa) else None,
                    "amt_T2": round(float((aa == 2).mean()), 3) if len(aa) else None,
                },
            }
            print("  [I060b ABC_b Pass Detail]:", json.dumps(i060b_abc_pass, indent=2), flush=True)

    abc_b_no_excl_diag = {
        "lift_disc": compute_lift_stats_for_picks(_as_list_dict(pks["pk_b_noexcl"]), prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e)),
        "lift_rep": compute_lift_stats_for_picks(_as_list_dict(pks["pk_b_noexcl"]), prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e)),
    }
    print(f"  [Diag ABC_b without exclusions] disc n_fill={abc_b_no_excl_diag['lift_disc']['n_picks_fillable']}, lift_r={abc_b_no_excl_diag['lift_disc']['up_down_lift_ratio']} | rep lift_r={abc_b_no_excl_diag['lift_rep']['up_down_lift_ratio']}", flush=True)

    # =========================================================================
    # PART 2: Rebuild synchronized 44-curve Combined Romano–Wolf Family
    # =========================================================================
    print(f"\n=== RECOMPUTING COMBINED 44-CURVE ROMANO–WOLF (B=5000, L=20, RSS={tree_rss_gib():.2f} GiB) ===", flush=True)
    picks_by_N = {N: _as_list_dict(v) for N, v in pks["picks_by_N"].items()}
    vm_d_base = build_vol_matched_random_benchmark(
        mkt, picks_by_N[20], elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
        N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, exclude_bse=False, B_rand=50, seed=SEED_MAIN + 101,
    )["daily_ret_mean"]

    comb_names: list[str] = []
    comb_cols: list[np.ndarray] = []

    prim_ex_v2 = None
    for N_sz in (10, 20, 30):
        for ex_sp in EXIT_SPECS:
            sd = simulate_portfolio(mkt, picks_by_N[N_sz], start_day=d_2013_s, end_day=d_2019_e, N_slots=N_sz, exit_spec=ex_sp, lens=LENS_EXEC_V2)
            ex = sd["daily_ret"] - vm_d_base
            if N_sz == 20 and ex_sp.name == "TimeStop":
                prim_ex_v2 = ex
            comb_names.append(f"Primary_N{N_sz}_{ex_sp.name}")
            comb_cols.append(ex)

    for k in range(K_frozen):
        pk_k = _as_list_dict(pks["picks_arch"][k])
        vm_kd = build_vol_matched_random_benchmark(
            mkt, pk_k, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
            N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 400 + k,
        )["daily_ret_mean"]
        sd = simulate_portfolio(mkt, pk_k, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2)
        comb_names.append(f"Archetype_A{k+1}_N20_TimeStop")
        comb_cols.append(sd["daily_ret"] - vm_kd)

    for cname in EXTRA_CELL_NAMES:
        H_c = EXTRA_CELL_H[cname]
        ex_c = ExitSpec(name="TimeStop", H=H_c)
        pk_c = _as_list_dict(pks["picks_extra"][cname])
        vm_cd = build_vol_matched_random_benchmark(
            mkt, pk_c, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
            N_slots=20, exit_spec=ex_c, lens=LENS_EXEC_V2, B_rand=25, seed=SEED_MAIN + 700,
        )["daily_ret_mean"]
        sd = simulate_portfolio(mkt, pk_c, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=ex_c, lens=LENS_EXEC_V2)
        comb_names.append(f"Event_{cname}_N20_TimeStop")
        comb_cols.append(sd["daily_ret"] - vm_cd)

    i060a_abc_ex_v2 = None
    for idx_sp, (sp_name, pk_sp_raw) in enumerate(pks["i060a_picks"].items()):
        pk_sp = _as_list_dict(pk_sp_raw)
        rng_tpl = np.random.default_rng(SEED_MAIN + 3000 + idx_sp)
        pk_cap = {d: (ps if len(ps) <= 20 else [int(x) for x in rng_tpl.choice(ps, size=20, replace=False)]) for d, ps in pk_sp.items()}
        n_b = 30 if sp_name == "ABC_Conjunction" else 20
        sd = simulate_binary_rule_realistic_n20(
            mkt, pk_sp, start_day=d_2013_s, end_day=d_2019_e, N_slots=20, exit_spec=EXIT_SPECS[0],
            lens=LENS_EXEC_V2, exclude_bse=False, B_sub=n_b, seed=SEED_MAIN + 3100 + idx_sp,
        )
        vm_d = build_vol_matched_random_benchmark(
            mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
            N_slots=20, exit_spec=EXIT_SPECS[0], lens=LENS_EXEC_V2, exclude_bse=False,
            dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 3400 + idx_sp,
        )["daily_ret_mean"]
        ex = sd["daily_ret"] - vm_d
        if sp_name == "ABC_Conjunction":
            i060a_abc_ex_v2 = ex
        comb_names.append(f"I060a_{sp_name}")
        comb_cols.append(ex)

    comb_names.extend(rw_b_names)
    comb_cols.extend(rw_b_cols)

    X_rw = np.column_stack(comb_cols)
    assert X_rw.shape[1] == 44, f"Expected 44 curves, got {X_rw.shape[1]}"
    rw_p = romano_wolf_stepdown_stationary(X_rw, B=5000, mean_block=20.0, seed=SEED_MAIN + 9999)
    rw_combined = [
        {
            "spec": nm,
            "disc_excess_bp_d": round(float(np.mean(X_rw[:, i]) * 1e4), 2),
            "disc_hac_t": round(float(hac_mean_t(X_rw[:, i], lag=10)["t"]), 3),
            "rw_p_adj_44": round(float(rw_p[i]), 4),
        }
        for i, nm in enumerate(comb_names)
    ]

    print("  [Combined 44-Curve RW Top 8]:")
    for r in sorted(rw_combined, key=lambda x: (x["rw_p_adj_44"], -x["disc_hac_t"]))[:8]:
        print(f"    {r['spec']:34s}: ex={r['disc_excess_bp_d']:+6.2f}bp/d, t={r['disc_hac_t']:+6.3f}, rw_p44={r['rw_p_adj_44']:.4f}")
    print("  [Combined 44-Curve RW — v0.2a & v0.2b 14 specs]:")
    for r in rw_combined:
        if r["spec"].startswith(("I060a_", "I060b_")):
            print(f"    {r['spec']:34s}: ex={r['disc_excess_bp_d']:+6.2f}bp/d, t={r['disc_hac_t']:+6.3f}, rw_p44={r['rw_p_adj_44']:.4f}")

    assert prim_ex_v2 is not None and i060a_abc_ex_v2 is not None
    s["meta"]["prereg_v02b_sha256"] = prereg_v02b_sha
    s["pass_verdict"]["M_full_honest_grid"] = M_full
    s["pass_verdict"]["M_evaluated_rw_surface"] = 44
    s["pass_verdict"]["M_full_formula"] = f"21 events × 3 N × 6 exits × (1 + {K_frozen} archetypes) + 7 I060a + 7 I060b = {M_full}"
    s["pass_verdict"]["prim_dsr_M_full"] = deflated_sharpe_ratio(prim_ex_v2, n_trials=M_full)
    s["pass_verdict"]["prim_dsr_M_evaluated"] = deflated_sharpe_ratio(prim_ex_v2, n_trials=44)
    s["i060_abc_pass_detail"]["dsr_M_full"] = deflated_sharpe_ratio(i060a_abc_ex_v2, n_trials=M_full)
    s["i060b_amendment_v02b_7specs"] = i060b_results
    s["i060b_abc_pass_detail"] = i060b_abc_pass
    s["i060b_abc_no_excl_diag"] = abc_b_no_excl_diag
    s["romano_wolf_combined_44_disc"] = rw_combined
    s["romano_wolf_surface_disc"] = rw_combined

    SUMMARY_JSON.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== I060b + COMBINED 44-CURVE RW COMPLETE in {time.perf_counter()-t0:.1f}s -> {SUMMARY_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
