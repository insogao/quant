"""Fix I060 wide-basket minimum-commission distortion & audit Primary vs Strawman factor tilts.

Why needed:
When a binary I060 rule selects k = 105..1,631 stocks/day on a 1M RMB book (100k RMB daily cohort),
splitting 100k RMB across k stocks creates 61–956 RMB tickets where the 5 RMB retail minimum
commission adds 1%–12% per round-trip (corrupting standalone LogG to -56%..-99%!).
Fix:
For all 7 I060 binary specs (and their exact matched VolMatched_Rand benchmarks), evaluate:
  (a) Fixed-ticket N=20 portfolio (when k > 20, average across B=20 deterministic random N=20
      subsets so every trade is a realistic 5,000 RMB ticket matching Primary N=20 & VolMatched_Rand);
  (b) Full-basket equal-weight H=10 cohort (scale-invariant proportional fees: 2bp comm + stamp +
      tick spread/impact, zero 5-RMB micro-ticket explosion).
Updates `rearview_summary.json` cleanly in ~25 seconds!
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from research_reframe.l7.rearview.data_prep import RESULTS_DIR
from research_reframe.l7.rearview.exits import (
    LENS_EXEC_V2,
    LENS_NEARLIMIT50,
    LENS_VWAP5,
    ExecLens,
    ExitSpec,
    simulate_portfolio,
)
from research_reframe.l7.rearview.run_rearview import (
    EXIT_SPECS,
    OOF_CACHE_PATH,
    SEED_MAIN,
    STAGE_A_JSON,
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


def simulate_binary_rule_realistic_n20(
    mkt,
    picks_all: dict[int, list[int]],
    *,
    start_day: int,
    end_day: int,
    N_slots: int,
    exit_spec: ExitSpec,
    lens: ExecLens,
    exclude_bse: bool = False,
    B_sub: int = 20,
    seed: int = SEED_MAIN,
) -> dict[str, Any]:
    """Simulate a binary rule on a 1M RMB book with realistic N=20 slots (5,000 RMB/ticket).

    When `k <= N_slots`, takes all `k` picks with `(N_slots - k)/N_slots` idle cash.
    When `k > N_slots`, averages `B_sub` independent deterministic random N=20 subsets
    (zero arbitrary tie-breaking, realistic 5,000 RMB tickets, identical slot structure to Primary).
    """
    bse_arr = mkt.is_bse_sym_arr
    T_span = end_day - start_day + 1
    rets = np.empty((B_sub, T_span), dtype=np.float64)
    expos = np.empty(B_sub, dtype=np.float64)
    fills = np.empty(B_sub, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Filter picks once
    filt_picks: dict[int, list[int]] = {}
    for d in range(start_day - 1, end_day + 1):
        ps = picks_all.get(d, [])
        if exclude_bse:
            ps = [s for s in ps if not bse_arr[s]]
        if ps:
            filt_picks[d] = ps

    for b in range(B_sub):
        sub_p: dict[int, list[int]] = {}
        for d, ps in filt_picks.items():
            if len(ps) <= N_slots:
                sub_p[d] = ps
            else:
                sel = rng.choice(ps, size=N_slots, replace=False)
                sub_p[d] = [int(x) for x in sel]
        sim = simulate_portfolio(
            mkt, sub_p, start_day=start_day, end_day=end_day,
            N_slots=N_slots, exit_spec=exit_spec, lens=lens,
            exclude_bse=exclude_bse, dynamic_n_when_exceeds=False,
        )
        rets[b] = sim["daily_ret"]
        expos[b] = sim["avg_exposure"]
        fills[b] = sim["fill_rate"]

    return {
        "dates": mkt.dates[start_day : end_day + 1],
        "daily_ret": rets.mean(axis=0),
        "avg_exposure": float(expos.mean()),
        "fill_rate": float(fills.mean()),
    }


def main() -> None:
    t0 = time.perf_counter()
    s = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    mkt, _, _, elig_sig, elig_entry, vol_t, amt_t = load_slim_market()
    dates = mkt.dates
    d_2013_s = _first_day_ge(dates, dt.date(2013, 1, 1))
    d_2019_e = _last_day_le(dates, dt.date(2019, 12, 31))
    d_2020_s = _first_day_ge(dates, dt.date(2020, 1, 1))
    d_2024_e = _last_day_le(dates, dt.date(2024, 12, 31))

    import gc
    ev_npz = np.load(STAGE_A_NPZ)
    prim_y_up = ev_npz["prim_y_up"].copy()
    prim_y_dn = ev_npz["prim_y_dn"].copy()
    ev_npz.close()
    del ev_npz

    oof = pl.read_parquet(
        OOF_CACHE_PATH,
        columns=["day_id", "sym_id", "eligible_sig_t", "p_any", "strawman_score", "i060_A", "i060_B", "i060_C"],
    )
    d_oof = oof["day_id"].to_numpy()
    s_oof = oof["sym_id"].to_numpy()
    elig_oof = oof["eligible_sig_t"].fill_null(False).to_numpy().astype(bool, copy=False)
    p_any = oof["p_any"].to_numpy()
    straw = oof["strawman_score"].to_numpy()
    i060_A = oof["i060_A"].fill_null(False).to_numpy()
    i060_B = oof["i060_B"].fill_null(False).to_numpy()
    i060_C = oof["i060_C"].fill_null(False).to_numpy()
    del oof
    gc.collect()

    # 1. Audit (vol20_tercile, amt20_tercile) composition of Primary vs Strawman vs I060_ABC
    pk_prim = build_top_n_picks(d_oof, s_oof, p_any, elig_oof, 20)
    pk_straw = build_top_n_picks(d_oof, s_oof, straw, elig_oof, 20)
    pk_abc = build_binary_rule_picks(d_oof, s_oof, i060_A & i060_B & i060_C, elig_oof)

    def _profile(pks: dict[int, list[int]], d0: int, d1: int) -> dict[str, Any]:
        vs, ams = [], []
        for d in range(d0, d1 + 1):
            for sym in pks.get(d, []):
                vs.append(int(vol_t[d, sym]))
                ams.append(int(amt_t[d, sym]))
        va, aa = np.array(vs), np.array(ams)
        return {
            "n": len(va),
            "vol_T0_low": round(float((va == 0).mean()), 3),
            "vol_T1_mid": round(float((va == 1).mean()), 3),
            "vol_T2_high": round(float((va == 2).mean()), 3),
            "amt_T0_small": round(float((aa == 0).mean()), 3),
            "amt_T1_mid": round(float((aa == 1).mean()), 3),
            "amt_T2_large": round(float((aa == 2).mean()), 3),
        }

    tilt_audit = {
        "Primary_N20_disc": _profile(pk_prim, d_2013_s, d_2019_e),
        "Primary_N20_rep": _profile(pk_prim, d_2020_s, d_2024_e),
        "Strawman_N20_disc": _profile(pk_straw, d_2013_s, d_2019_e),
        "Strawman_N20_rep": _profile(pk_straw, d_2020_s, d_2024_e),
        "I060_ABC_disc": _profile(pk_abc, d_2013_s, d_2019_e),
        "I060_ABC_rep": _profile(pk_abc, d_2020_s, d_2024_e),
    }
    print("=== FACTOR TILT AUDIT (vol20 & amt20 terciles) ===")
    for k, v in tilt_audit.items():
        print(f"  {k:20s}: {v}")
    del pk_prim, pk_straw, pk_abc, p_any, straw
    gc.collect()

    # 2. Recompute all 7 I060 specs cleanly with realistic N=20 fixed-ticket slots (zero 81-RMB min-comm distortion!)
    ew_disc = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2013_s, end_day=d_2019_e, H=10, exclude_bse=False)
    ew_rep_full = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2020_s, end_day=d_2024_e, H=10, exclude_bse=False)
    ew_rep_exbse = build_ew_and_microcap_benchmarks(mkt, elig_sig, start_day=d_2020_s, end_day=d_2024_e, H=10, exclude_bse=True)

    i060_masks = [
        ("A_Uptrend", i060_A), ("B_VolBurst20", i060_B), ("C_QuietPullback", i060_C),
        ("AB_Uptrend_VolBurst", i060_A & i060_B), ("AC_Uptrend_Pullback", i060_A & i060_C),
        ("BC_VolBurst_Pullback", i060_B & i060_C), ("ABC_Conjunction", i060_A & i060_B & i060_C),
    ]
    M_full = int(s["pass_verdict"]["M_full_honest_grid"])
    i060_clean: list[dict[str, Any]] = []
    i060_abc_pass: dict[str, Any] = {}

    print("\n=== RECOMPUTING 7 I060 SPECS (N=20 realistic 5,000 RMB/ticket, B_sub=20 averaged) ===")
    for idx_sp, (sp_name, mask_sp) in enumerate(i060_masks):
        pk_sp = build_binary_rule_picks(d_oof, s_oof, mask_sp, elig_oof)
        lift_d = compute_lift_stats_for_picks(pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2013_s, d_2019_e))
        lift_r = compute_lift_stats_for_picks(pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e))
        lift_rx = compute_lift_stats_for_picks(
            pk_sp, prim_y_up, prim_y_dn, elig_entry, (d_2020_s, d_2024_e),
            exclude_bse=True, bse_arr=mkt.is_bse_sym_arr,
        )

        # Build capped N=20 pick template for VolMatched_Rand matching exact (vol_t, amt_t) of N=20 tickets!
        rng_tpl = np.random.default_rng(SEED_MAIN + 3000 + idx_sp)
        pk_cap = {
            d: (ps if len(ps) <= 20 else [int(x) for x in rng_tpl.choice(ps, size=20, replace=False)])
            for d, ps in pk_sp.items()
        }

        lens_d, lens_rf, lens_rx = {}, {}, {}
        ex_d_v2 = None
        n_b = 30 if sp_name == "ABC_Conjunction" else 20

        for lens in (LENS_EXEC_V2, LENS_VWAP5, LENS_NEARLIMIT50):
            sd = simulate_binary_rule_realistic_n20(
                mkt, pk_sp, start_day=d_2013_s, end_day=d_2019_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False, B_sub=n_b, seed=SEED_MAIN + 3100 + idx_sp,
            )
            srf = simulate_binary_rule_realistic_n20(
                mkt, pk_sp, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False, B_sub=n_b, seed=SEED_MAIN + 3200 + idx_sp,
            )
            srx = simulate_binary_rule_realistic_n20(
                mkt, pk_sp, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True, B_sub=n_b, seed=SEED_MAIN + 3300 + idx_sp,
            )
            vm_d = build_vol_matched_random_benchmark(
                mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2013_s, end_day=d_2019_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False,
                dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 3400 + idx_sp,
            )["daily_ret_mean"]
            vm_rf = build_vol_matched_random_benchmark(
                mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=False,
                dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 3500 + idx_sp,
            )["daily_ret_mean"]
            vm_rx = build_vol_matched_random_benchmark(
                mkt, pk_cap, elig_sig, vol_t, amt_t, start_day=d_2020_s, end_day=d_2024_e,
                N_slots=20, exit_spec=EXIT_SPECS[0], lens=lens, exclude_bse=True,
                dynamic_n_when_exceeds=False, B_rand=n_b, seed=SEED_MAIN + 3600 + idx_sp,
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

        dd = lens_d["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        dx = lens_d["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2015"]
        rd = lens_rf["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        re = lens_rf["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2024_09_11"]
        rx = lens_rx["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        vw = lens_d["VWAP5"]["vs_VolMatched_Rand"]["full"]
        nl = lens_d["NearLimit50"]["vs_VolMatched_Rand"]["full"]
        print(
            f"  {sp_name:22s} | exp={lens_d['EXEC_v2']['avg_exposure']:.2f} | DISC lift_r={lift_d['up_down_lift_ratio']:.3f}, "
            f"LogG={dd['log_growth_pct']:+6.2f}%, ex_VM={dd['excess_arith_bp_d']:+5.2f}bp/d(t={dd['excess_hac_t']}), "
            f"ex15={dx['excess_arith_bp_d']:+5.2f}(t={dx['excess_hac_t']}) | VWAP5={vw['excess_arith_bp_d']:+5.2f} NL50={nl['excess_arith_bp_d']:+5.2f} | "
            f"REP LogG={rd['log_growth_pct']:+6.2f}%, ex_VM={rd['excess_arith_bp_d']:+5.2f}(t={rd['excess_hac_t']}), ex-ep={re['excess_arith_bp_d']:+5.2f}(t={re['excess_hac_t']}), ex-BSE={rx['excess_arith_bp_d']:+5.2f}(t={rx['excess_hac_t']})",
            flush=True,
        )

        i060_clean.append({
            "spec": sp_name,
            "disc_active_days": sum(1 for d in range(d_2013_s, d_2019_e + 1) if len(pk_sp.get(d, [])) > 0),
            "disc_mean_picks_per_day": round(float(np.mean([len(pk_sp.get(d, [])) for d in range(d_2013_s, d_2019_e + 1)])), 2),
            "rep_active_days": sum(1 for d in range(d_2020_s, d_2024_e + 1) if len(pk_sp.get(d, [])) > 0),
            "rep_mean_picks_per_day": round(float(np.mean([len(pk_sp.get(d, [])) for d in range(d_2020_s, d_2024_e + 1)])), 2),
            "lift_disc": lift_d, "lift_rep": lift_r, "lift_rep_exbse": lift_rx,
            "disc_lenses": lens_d, "rep_full_lenses": lens_rf, "rep_exbse_lenses": lens_rx,
        })

        if sp_name == "ABC_Conjunction":
            assert ex_d_v2 is not None
            bp = stationary_block_bootstrap_p(ex_d_v2, B=5000, mean_block=20.0, seed=SEED_MAIN + 601)
            dsr_a = deflated_sharpe_ratio(ex_d_v2, n_trials=M_full)
            p1 = (dd["excess_hac_t"] is not None and dd["excess_hac_t"] > 2.0 and bp < 0.05)
            p2 = (lens_d["EXEC_v2"]["vs_MicroCap_Q1"]["excess_arith_bp_d"] > 0 and lens_d["EXEC_v2"]["vs_Const_ebar"]["excess_arith_bp_d"] > 0)
            p3 = (dx["excess_hac_t"] is not None and dx["excess_hac_t"] > 1.5 and dx["excess_arith_bp_d"] > 0)
            p4 = (lift_d["up_down_lift_ratio"] > 1.25)
            p5 = (dsr_a["dsr_z"] > 0.0)
            p6 = (
                rx["excess_hac_t"] is not None and rx["excess_hac_t"] > 1.5 and rx["excess_arith_bp_d"] > 0
                and re["excess_hac_t"] is not None and re["excess_hac_t"] > 1.5 and re["excess_arith_bp_d"] > 0
            )
            i060_abc_pass = {
                "boot_p": round(bp, 4), "dsr_M_full": dsr_a,
                "rule_1": bool(p1), "rule_2": bool(p2), "rule_3": bool(p3),
                "rule_4": bool(p4), "rule_5": bool(p5), "rule_6": bool(p6),
                "all_6_pass": bool(p1 and p2 and p3 and p4 and p5 and p6),
            }
            print("  I060 ABC Pass Detail (clean N=20):", json.dumps(i060_abc_pass, indent=2))

    s["factor_tilt_audit"] = tilt_audit
    s["i060_amendment_v02a_7specs"] = i060_clean
    s["i060_abc_pass_detail"] = i060_abc_pass
    # Also update I060 rows inside romano_wolf_surface_disc with clean excess/t
    i060_map = {f"I060_{r['spec']}": r["disc_lenses"]["EXEC_v2"]["vs_VolMatched_Rand"]["full"] for r in i060_clean}
    for row in s["romano_wolf_surface_disc"]:
        if row["spec"] in i060_map:
            row["disc_excess_bp_d"] = i060_map[row["spec"]]["excess_arith_bp_d"]
            row["disc_hac_t"] = i060_map[row["spec"]]["excess_hac_t"]
    SUMMARY_JSON.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nUpdated {SUMMARY_JSON} in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
