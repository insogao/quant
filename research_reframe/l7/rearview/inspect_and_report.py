"""Patch CSI index benchmarks & print full diagnostic summary of L7 REARVIEW (`E053`)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_reframe.common.data import load_index_daily
from research_reframe.decision_v3 import compute_fees
from research_reframe.l7.rearview.stats_utils import summarize_by_lenses

RESULTS_DIR = Path(r"D:\quant\research_reframe\l7\rearview\results")
SUM_PATH = RESULTS_DIR / "rearview_summary.json"
STAGE_A_PATH = RESULTS_DIR / "stageA_meta.json"


def main() -> None:
    print("=== 1. FEE SCALE AUDIT (1M RMB book, H=10, N=20 -> 5,000 RMB/slot vs 50,000 RMB/slot) ===")
    for val in (5000.0, 50000.0):
        fb = compute_fees(val, 0.03, 5e7, False, pd.Timestamp("2018-06-01"), 10.0, "tick")
        fs = compute_fees(val, 0.03, 5e7, True, pd.Timestamp("2018-06-01"), 10.0, "tick")
        print(f"  val={val:,.0f}: buy={sum(fb.values()):.2f} ({sum(fb.values())/val*1e4:.1f}bp {fb}), sell={sum(fs.values()):.2f} ({sum(fs.values())/val*1e4:.1f}bp {fs})")

    s = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    ma = json.loads(STAGE_A_PATH.read_text(encoding="utf-8"))
    all_dates = [dt.date.fromisoformat(x) for x in ma["dates"]]
    disc_dates = [d for d in all_dates if dt.date(2013, 1, 1) <= d <= dt.date(2019, 12, 31)]
    rep_dates = [d for d in all_dates if dt.date(2020, 1, 1) <= d <= dt.date(2024, 12, 31)]

    print("\n=== 2. PATCHING CSI300/500/1000 BENCHMARKS ===")
    for nm, sym in (("CSI300", "sh000300"), ("CSI500", "sh000905"), ("CSI1000", "sh000852")):
        idf = load_index_daily(sym)
        idf["date"] = pd.to_datetime(idf["date"]).dt.date
        dmin, dmax = idf["date"].min(), idf["date"].max()
        print(f"  {nm} ({sym}): {dmin}..{dmax} ({len(idf)}d)")
        rmap = dict(zip(idf["date"], idf["ret_c2c"].fillna(0.0)))
        d_cov = [d for d in disc_dates if d in rmap]
        r_cov = [d for d in rep_dates if d in rmap]
        s["benchmarks"]["discovery_2013_2019"][nm] = (
            summarize_by_lenses(d_cov, np.array([rmap[d] for d in d_cov]), span="discovery")
            if len(d_cov) >= 20 else {"note": "unavailable"}
        )
        s["benchmarks"]["discovery_2013_2019"][nm]["date_range"] = f"{d_cov[0]}..{d_cov[-1]}" if d_cov else "N/A"
        s["benchmarks"]["replication_2020_2024"][nm] = (
            summarize_by_lenses(r_cov, np.array([rmap[d] for d in r_cov]), span="replication")
            if len(r_cov) >= 20 else {"note": "unavailable"}
        )
        s["benchmarks"]["replication_2020_2024"][nm]["date_range"] = f"{r_cov[0]}..{r_cov[-1]}" if r_cov else "N/A"

    SUM_PATH.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 3. PRIMARY PORTFOLIO (N=20, TimeStop H=10) ACROSS ALL 3 LENSES ===")
    for lens in ("EXEC_v2", "VWAP5", "NearLimit50"):
        d_obj = s["primary_portfolio"]["discovery_2013_2019"][lens]
        rf_obj = s["primary_portfolio"]["replication_2020_2024"][lens]["full_and_ex_ep"]
        rx_obj = s["primary_portfolio"]["replication_2020_2024"][lens]["ex_bse"]
        print(f"  [{lens}] DISC 13-19: exp={d_obj['avg_exposure']:.3f}, fill={d_obj['fill_rate']:.3f}, trade_net={d_obj['mean_trade_net_ret_bp']}bp | "
              f"LogG={d_obj['vs_VolMatched_Rand']['full']['log_growth_pct']}%, MDD={d_obj['vs_VolMatched_Rand']['full']['mdd_pct']}%, Cal={d_obj['vs_VolMatched_Rand']['full']['calmar']} | "
              f"ex_VM={d_obj['vs_VolMatched_Rand']['full']['excess_arith_bp_d']}bp/d (t={d_obj['vs_VolMatched_Rand']['full']['excess_hac_t']}, IR={d_obj['vs_VolMatched_Rand']['full']['excess_ir']}) | "
              f"ex2015_VM={d_obj['vs_VolMatched_Rand']['ex_2015']['excess_arith_bp_d']}bp/d (t={d_obj['vs_VolMatched_Rand']['ex_2015']['excess_hac_t']}) | "
              f"ex_Const={d_obj['vs_Const_ebar']['full']['excess_arith_bp_d']}bp/d | ex_MC={d_obj['vs_MicroCap_Q1']['full']['excess_arith_bp_d']}bp/d")
        print(f"  [{lens}] REP  20-24: Full LogG={rf_obj['vs_VolMatched_Rand']['full']['log_growth_pct']}%, ex_VM={rf_obj['vs_VolMatched_Rand']['full']['excess_arith_bp_d']}bp/d (t={rf_obj['vs_VolMatched_Rand']['full']['excess_hac_t']}) | "
              f"ex-ep ex_VM={rf_obj['vs_VolMatched_Rand']['ex_2024_09_11']['excess_arith_bp_d']}bp/d (t={rf_obj['vs_VolMatched_Rand']['ex_2024_09_11']['excess_hac_t']}) | "
              f"ex-BSE LogG={rx_obj['vs_VolMatched_Rand']['full']['log_growth_pct']}%, ex_VM={rx_obj['vs_VolMatched_Rand']['full']['excess_arith_bp_d']}bp/d (t={rx_obj['vs_VolMatched_Rand']['full']['excess_hac_t']})")

    print("\n=== 4. PRIMARY PER-YEAR (EXEC_v2 vs VolMatched_Rand) ===")
    for yr, v in s["primary_portfolio"]["discovery_2013_2019"]["EXEC_v2"]["vs_VolMatched_Rand"]["per_year"].items():
        print(f"  {yr}: LogG={v['log_growth_pct']:+6.2f}%, MDD={v['mdd_pct']:+6.2f}%, ex_VM={v['excess_arith_bp_d']:+6.2f}bp/d (t={v['excess_hac_t']})")
    for yr, v in s["primary_portfolio"]["replication_2020_2024"]["EXEC_v2"]["full_and_ex_ep"]["vs_VolMatched_Rand"]["per_year"].items():
        print(f"  {yr}: LogG={v['log_growth_pct']:+6.2f}%, MDD={v['mdd_pct']:+6.2f}%, ex_VM={v['excess_arith_bp_d']:+6.2f}bp/d (t={v['excess_hac_t']})")

    print("\n=== 5. PRIMARY LIFTS & PASS VERDICT ===")
    print("  Lift DISC:", s["primary_lift_disc"])
    print("  Lift REP :", s["primary_lift_rep"])
    print("  Lift EX-BSE:", s["primary_lift_rep_exbse"])
    print("  Pass Verdict:", json.dumps(s["pass_verdict"], indent=2))
    print("  Stale Sensitivity:", s["stale_haircut_sensitivity"])

    print("\n=== 6. BENCHMARKS STANDALONE ===")
    for sp in ("discovery_2013_2019", "replication_2020_2024"):
        print(f"  [{sp}]")
        for bk, bv in s["benchmarks"][sp].items():
            f = bv.get("full", {})
            print(f"    {bk:24s}: LogG={f.get('log_growth_pct')}, MDD={f.get('mdd_pct')}, Cal={f.get('calmar')}, span={bv.get('date_range','full')}")

    print("\n=== 7. N x EXIT SURFACE (18 cells, EXEC_v2 vs VolMatched_Rand) ===")
    for r in s["surface_N_exit_18"]:
        ds, rs = r["disc_summary"], r["rep_summary"]
        print(f"  {r['spec']:22s} | DISC: exp={r['disc_avg_exp']:.2f}, LogG={ds['log_growth_pct']:+6.2f}%, ex_VM={ds['excess_arith_bp_d']:+6.2f}bp/d (t={ds['excess_hac_t']}) | REP: LogG={rs['log_growth_pct']:+6.2f}%, ex_VM={rs['excess_arith_bp_d']:+6.2f}bp/d (t={rs['excess_hac_t']})")

    print("\n=== 8. ARCHETYPE SLEEVES (K=8) ===")
    for r in s["archetype_sleeves"]:
        ld, lr, ds, rs = r["lift_disc"], r["lift_rep"], r["disc_vs_vm"], r["rep_vs_vm"]
        print(f"  {r['archetype']} ({r['dtw_label']:28s}) | DISC lift_r={ld['up_down_lift_ratio']:.3f} (up={ld['up_lift']:.2f}, dn={ld['dn_lift']:.2f}), ex_VM={ds['excess_arith_bp_d']:+6.2f}bp/d (t={ds['excess_hac_t']}) | REP lift_r={lr['up_down_lift_ratio']:.3f}, ex_VM={rs['excess_arith_bp_d']:+6.2f}bp/d (t={rs['excess_hac_t']})")

    print("\n=== 9. SECONDARY EVENT CELLS ===")
    for r in s["secondary_events_eval"]:
        ld, lr, ds, rs = r["lift_disc"], r["lift_rep"], r["disc_vs_vm"], r["rep_vs_vm"]
        print(f"  {r['cell']:16s} | DISC lift_r={ld['up_down_lift_ratio']:.3f}, ex_VM={ds['excess_arith_bp_d']:+6.2f}bp/d (t={ds['excess_hac_t']}) | REP lift_r={lr['up_down_lift_ratio']:.3f}, ex_VM={rs['excess_arith_bp_d']:+6.2f}bp/d (t={rs['excess_hac_t']})")

    print("\n=== 10. AMENDMENT v0.2a (I060) 7 SPECS ===")
    for r in s["i060_amendment_v02a_7specs"]:
        ld, lr = r["lift_disc"], r["lift_rep"]
        dd = r["disc_lenses"]["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        dx = r["disc_lenses"]["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2015"]
        rd = r["rep_full_lenses"]["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        re = r["rep_full_lenses"]["EXEC_v2"]["vs_VolMatched_Rand"]["ex_2024_09_11"]
        rx = r["rep_exbse_lenses"]["EXEC_v2"]["vs_VolMatched_Rand"]["full"]
        vw = r["disc_lenses"]["VWAP5"]["vs_VolMatched_Rand"]["full"]
        nl = r["disc_lenses"]["NearLimit50"]["vs_VolMatched_Rand"]["full"]
        print(f"  {r['spec']:22s} | d_picks/d={r['disc_mean_picks_per_day']:6.1f} | DISC lift_r={ld['up_down_lift_ratio']:.3f} (up={ld['up_lift']:.2f},dn={ld['dn_lift']:.2f}), LogG={dd['log_growth_pct']:+6.2f}%, ex_VM={dd['excess_arith_bp_d']:+6.2f}bp/d(t={dd['excess_hac_t']}), ex15={dx['excess_arith_bp_d']:+5.2f}(t={dx['excess_hac_t']}) | VWAP5={vw['excess_arith_bp_d']:+5.2f} NL50={nl['excess_arith_bp_d']:+5.2f} | REP lift_r={lr['up_down_lift_ratio']:.3f}, ex_VM={rd['excess_arith_bp_d']:+5.2f}(t={rd['excess_hac_t']}), ex-ep={re['excess_arith_bp_d']:+5.2f}(t={re['excess_hac_t']}), ex-BSE={rx['excess_arith_bp_d']:+5.2f}(t={rx['excess_hac_t']})")
    print("  I060 ABC Pass Detail:", json.dumps(s["i060_abc_pass_detail"], indent=2))

    print("\n=== 11. ROMANO-WOLF TOP 10 (lowest rw_p_adj) ===")
    rw_sorted = sorted(s["romano_wolf_surface_disc"], key=lambda x: (x["rw_p_adj"], -x["disc_hac_t"]))
    for r in rw_sorted[:10]:
        print(f"  {r['spec']:30s}: ex={r['disc_excess_bp_d']:+6.2f}bp/d, t={r['disc_hac_t']:+6.3f}, rw_p={r['rw_p_adj']:.4f}")

    print("\n=== 12. CONTROLS 1-3 & L1 INCREMENTAL ===")
    print("  Ctrl 1 (Time Shuffle):", s["controls"]["control_1_time_shuffle"])
    print("  Ctrl 2 (Random Entry 6 Exits):")
    for r in s["controls"]["control_2_random_entry_6exits"]:
        print(f"    {r['exit']:10s}: exp={r['avg_exposure']:.3f}, LogG={r['vs_Random_TimeStop']['log_growth_pct']:+6.2f}%, ex_vs_RandTS={r['vs_Random_TimeStop']['excess_arith_bp_d']:+6.2f}bp/d (t={r['vs_Random_TimeStop']['excess_hac_t']})")
    print("  Ctrl 3 (Only Winners Strawman):", s["controls"]["control_3_only_winners_strawman"])
    print("  L1 Incremental 2022-2024:", json.dumps(s["l1_incremental_2022_2024"], indent=2))
    print("\n=== 13. CASE-CONTROL TOP 10 FEATURES ===")
    for r in s["case_control_5to1_disc"]["top_features_by_auc"][:10]:
        print(f"  {r['feature']:22s}: case={r['case_mean']:+.4f}, ctrl={r['ctrl_mean']:+.4f}, z_diff={r['std_diff']:+.3f}, AUC={r['auc']:.4f}")


if __name__ == "__main__":
    main()
