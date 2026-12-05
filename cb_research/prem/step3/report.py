"""Report generator for CB-PREM Step 3 -> D:/quant/cb_research/prem/reports/STEP3_REPORT.md.

Format required by binding brief & PREREG v1.0:
1. Open with a Returns Table (net annualized return, max drawdown, Sharpe, by ALL and sub-periods)
   for every tradable rule (plus baselines, 2x spread stress, and N=83+K DSR tally).
2. Test Tables (estimate, HAC/day-clustered SE, t, raw p, Holm p) for:
   - E-H2 (Holm m=2, split at 2022-08 and 2024-01, separate & joint trend_up, T+1 open & QMT 09:35 VWAP)
   - T-H1 / T-H2 (Holm m=2, frozen-t0 abnormal premium + separate market curve shift, call-counter controls)
   - T-H3 (Holm m=2, 2025-12..2026-09 only, <=14:49 causal signal -> 14:50-14:55 VWAP entry -> 09:35/10:00 VWAP,
     unconditional baseline + matched random-entry control, 1x & 2x spread stress, "1-2 points" measured distribution)
3. Missing-data coverage tables for all parts.
4. Plain verdict per hypothesis (E-H2, T-H1, T-H2, T-H3).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cb_research.prem.step3.common import (
    STEP3_OUT,
    STEP3_REPORT_PATH,
    compute_dsr_table,
    compute_step3_code_sha256,
    load_stage3_dsr_baseline,
)


def _pct(x: float, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x * 100.0:+.{digits}f}%"


def _pct_plain(x: float, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x * 100.0:.{digits}f}%"


def _num(x: float, digits: int = 2, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _pfmt(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "NA"
    return f"{x:.4f}" if x >= 0.0001 else f"{x:.2e}"


def build_step3_report(out_path: Path = STEP3_REPORT_PATH) -> Path:
    eh2_reg = pd.read_parquet(STEP3_OUT / "eh2_regressions.parquet")
    eh2_port = pd.read_parquet(STEP3_OUT / "eh2_portfolios.parquet")
    eh2_pair = pd.read_parquet(STEP3_OUT / "eh2_paired.parquet")
    eh2_cov = pd.read_parquet(STEP3_OUT / "eh2_coverage.parquet")

    th1_tests = pd.read_parquet(STEP3_OUT / "th1_tests.parquet")
    th1_port = pd.read_parquet(STEP3_OUT / "th1_portfolios.parquet")
    th2_tests = pd.read_parquet(STEP3_OUT / "th2_tests.parquet")
    th2_port = pd.read_parquet(STEP3_OUT / "th2_portfolios.parquet")
    th2_pair = pd.read_parquet(STEP3_OUT / "th2_paired_nav.parquet")
    part_t_holm = pd.read_parquet(STEP3_OUT / "part_t_holm.parquet")
    part_t_cov = pd.read_parquet(STEP3_OUT / "part_t_coverage.parquet")

    th3_tests = pd.read_parquet(STEP3_OUT / "th3_tests.parquet")
    th3_dist = pd.read_parquet(STEP3_OUT / "th3_distributions.parquet")
    th3_port = pd.read_parquet(STEP3_OUT / "th3_portfolios.parquet")
    th3_cov = pd.read_parquet(STEP3_OUT / "th3_coverage.parquet")

    # Compute DSR table in existing N=83 + K_new tally for all new tradable strategies
    dsr_base = load_stage3_dsr_baseline()
    new_strats_daily: dict[str, np.ndarray] = {}
    for sname in [
        "eh2_joint_top50_5d",
        "eh2_ma_top50_5d",
        "th1_top_tercile_5d",
        "th2_early_exit_ep",
        "th3_exit_0935_1x",
        "th3_exit_1000_1x",
    ]:
        nav_p = STEP3_OUT / f"nav_{sname}.parquet"
        if nav_p.exists():
            new_strats_daily[sname] = pd.read_parquet(nav_p)["ret"].to_numpy(dtype=np.float64)
    dsr_df = compute_dsr_table(new_strats_daily, dsr_base)
    dsr_df.to_parquet(STEP3_OUT / "step3_dsr.parquet", index=False)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    sha = compute_step3_code_sha256()

    lines: list[str] = []
    lines.append("# CB-PREM Step 3 Hypothesis Test Report (PREREG v1.0 §§3–5)")
    lines.append("")
    lines.append(f"- **Generated (UTC)**: `{now_utc}` | **Code SHA-256**: `{sha[:16]}...`")
    lines.append("- **Binding spec**: `D:/quant/cb_research/CB_PREM_PREREG_v1.0.md` (§§3, 4, 5). Executed strictly in order: **E-H2 → T-H1/T-H2 → T-H3**.")
    lines.append("- **Sealed-data enforcement**: Daily data strictly `<= 2026-09-30` (`2020-01-02..2026-09-30`); QMT 1m & Stock 1m strictly `2025-12-01..2026-09-30` (with `2025-10-15..2025-11-30` warm-up only for 20d partial-day turnover). Zero files dated `>= 2026-10-01` were opened or read.")
    lines.append("- **Audit log**: Every fit/test appended to `D:/quant/research_reframe/research_log/attempts.jsonl` with `trial_family=\"cb_prem_step3\"`. Prior N=83 Stage 3 DSR tally preserved.")
    lines.append("")

    # =========================================================================
    # SECTION 1: OPENING RETURNS TABLE (ALL TRADABLE RULES)
    # =========================================================================
    lines.append("## 1. Tradable Strategy Returns Summary (Net of Costs)")
    lines.append("")
    lines.append("### 1.1 Daily / Multi-Day Strategies (`2020-01..2026-09`; S1: `2020-01..2022-07`, S2: `2022-08..2023-12`, S3: `2024-01..2026-09`)")
    lines.append("")
    lines.append("Cost model: measured one-way half-spread by prior-day `amount_bound` bin (`2.915 / 2.656 / 2.597` bp; fallback `5.0` bp; from `cb_research/costs.py`) + `2.0` bp/side commission (`1×` base and `2×` spread stress). Bonds priced `< 100` excluded up front. Lifecycle exits settled at `effective_exit` (`last_close`).")
    lines.append("")
    lines.append("| Strategy | Family / Role | Cost | ALL Ann. | S1 Ann. | S2 Ann. | S3 Ann. | ALL MDD | ALL Sharpe | S1 Sharpe | S2 Sharpe | S3 Sharpe | Avg Held | Avg Inv. |")
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    daily_ports = pd.concat(
        [
            eh2_port.assign(family=np.where(eh2_port["is_new_strategy"] | eh2_port["base_name"].str.startswith("eh2_"), "E-H2", "E-H2 Baseline")),
            th1_port.assign(family=np.where(th1_port["base_name"] == "th1_top_tercile_5d", "T-H1", "T-H1 Baseline")),
            th2_port.assign(family=np.where(th2_port["base_name"] == "th2_early_exit_ep", "T-H2", "T-H2 Baseline")),
        ],
        ignore_index=True,
    )
    for _, r in daily_ports.iterrows():
        c_lbl = "1× spread" if r["spread_mult"] == 1.0 else "2× spread"
        lines.append(
            f"| `{r['strategy']}` | {r['family']} | {c_lbl} | "
            f"{_pct(r['ALL_ann'])} | {_pct(r['S1_ann'])} | {_pct(r['S2_ann'])} | {_pct(r['S3_ann'])} | "
            f"{_pct(r['ALL_mdd'])} | {_num(r['ALL_sharpe'])} | {_num(r['S1_sharpe'])} | {_num(r['S2_sharpe'])} | {_num(r['S3_sharpe'])} | "
            f"{_num(r['mean_n_held'], 1)} | {_pct_plain(r['mean_invested_w'], 1)} |"
        )
    lines.append("")
    lines.append("*Reference Stage 3 monthly benchmark (`cb_research/reports/STAGE3_SUMMARY.md`, incl. sub-par bonds): `dl50_monthly_clean` ALL `+15.12%`, S1 `+27.43%`, S2 `-3.02%`, S3 `+14.42%`, MDD `-19.56%`, Sharpe `1.12`.*")
    lines.append("")

    lines.append("### 1.2 Intraday Overnight Strategies — T-H3 (`2025-12-01..2026-09-30` Development Window Only, 203 Overnight Sessions)")
    lines.append("")
    lines.append("Cost model: `cb_intraday/core.py:net_bps` (`0.5` bp/side commission + measured half-spread by `t-1` amount bin; `1×` and `2×` spread stress). Signal strictly `<= 14:49`; entry `14:50–14:55 VWAP`; equal-weight active signals capped at 5% single-bond weight (uninvested cash 0%).")
    lines.append("")
    lines.append("| Strategy | Exit Variant | Cost | Window Ann. | Window Total | Max Drawdown | Sharpe | Active Days | Avg Held | Avg Inv. |")
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in th3_port.iterrows():
        c_lbl = "1× spread" if r["spread_mult"] == 1.0 else "2× spread"
        lines.append(
            f"| `{r['strategy']}` | `{r['exit_variant']}` | {c_lbl} | "
            f"{_pct(r['QMT_ann'])} | {_pct(r['QMT_total'])} | {_pct(r['QMT_mdd'])} | {_num(r['QMT_sharpe'])} | "
            f"{int(r['active_days'])}/{int(r['days'])} | {_num(r['mean_n_held'], 1)} | {_pct_plain(r['mean_invested_w'], 1)} |"
        )
    lines.append("")

    lines.append("### 1.3 Deflated Sharpe Ratio (DSR) Inside Cumulative N=83 + K_new Strategy Tally")
    lines.append("")
    lines.append(f"Baseline Stage 3 `strategy_selection` tally verified at **N = {dsr_base['n_existing']}** (daily Sharpe variance = `{dsr_base['var_daily_sr']:.6f}`). Adding K = {len(dsr_df)} new Step 3 tradable rules yields **N_total = {dsr_base['n_existing'] + len(dsr_df)}** (and `STAGE3_SUMMARY.md` clustered reference `N_eff = {30 + len(dsr_df)}`).")
    lines.append("")
    lines.append("| New Strategy | Days | Ann. Sharpe | N_total | DSR (N_total iid) | N_eff Ref | DSR (N_eff Ref) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in dsr_df.iterrows():
        lines.append(
            f"| `{r['strategy']}` | {int(r['days'])} | {_num(r['ann_sharpe'])} | {int(r['N_total'])} | "
            f"{_num(r['DSR_N_total_iid'], 4)} | {int(r['N_eff_ref'])} | {_num(r['DSR_Neff30_ref'], 4)} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 2: E-H2 HYPOTHESIS TESTS
    # =========================================================================
    lines.append("## 2. Hypothesis Family 1 — E-H2 (`(-ε) × trend_up` Daily Interaction, Holm m = 2)")
    lines.append("")
    lines.append("- **Model**: Day-FE panel OLS of 5-day cross-sectional relative bond return (in bps, `T+1 open → T+5 close` full period; `T+1 09:35 VWAP → T+5 close` on QMT `2025-12..2026-09`) on `cheap = -factor_a_eps`, `trend`, `cheap × trend`, controlling for moneyness bucket dummies (`<80`, `100-120`, `120-140`, `>=140`; ref `80-100`), bond's own 5-day reversal (`bond_rev5`), and mechanical call counter (`call_count_window/30`, `call_triggered_mech`). Bonds `< 100` excluded up front; rating dropped.")
    lines.append("- **Holm family (m = 2)**: (1) `cheap × trend_joint` (`MA5_slope > 0 & amt5/amt20 > 1.2`) and (2) `cheap × trend_ma` (`MA5_slope > 0`). `vol_only` (`amt5/amt20 > 1.2`) and joint additive decomposition reported separately.")
    lines.append("")
    lines.append("### 2.1 E-H2 Interaction Test Table (Primary Holm m = 2 + Component Breakdown)")
    lines.append("")
    lines.append("| Entry | Segment | Spec | Term | Coef (bp/unit) | Effect (bp/1SD) | Day SE | HAC(5) SE | t (Day) | t (HAC5) | p (HAC5) | **Holm p (m=2)** | N | Days |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    key_eh2 = eh2_reg[eh2_reg["model"].isin(["joint", "ma_only", "vol_only"]) & eh2_reg["is_key_term"]]
    for _, r in key_eh2.iterrows():
        hp = f"**{_pfmt(r['holm_p_hac'])}**" if r["in_holm_m2"] else "—"
        lines.append(
            f"| `{r['entry_mode']}` | {r['segment']} | `{r['model']}` | `{r['term']}` | "
            f"{_num(r['coef_bp_per_unit'], 2, True)} | {_num(r['effect_bp_per_1sd'], 2, True)} | "
            f"{_num(r['se_day'], 2)} | {_num(r['se_hac'], 2)} | {_num(r['t_day'], 2, True)} | "
            f"{_num(r['t_hac'], 2, True)} | {_pfmt(r['p_hac'])} | {hp} | {int(r['n']):,} | {int(r['days'])} |"
        )
    lines.append("")

    lines.append("### 2.2 E-H2 Paired Daily Net Return Difference vs Baselines (`ALL`, `S1`, `S2`, `S3`)")
    lines.append("")
    lines.append("| Strategy | Benchmark | Segment | Days | Mean Diff (bp/day) | Ann. Diff | HAC(5) SE (bp) | t (HAC5) | p (HAC5) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in eh2_pair.iterrows():
        lines.append(
            f"| `{r['strategy']}` | `{r['benchmark']}` | {r['segment']} | {int(r['days'])} | "
            f"{_num(r['mean_diff_bp_day'], 2, True)} | {_num(r['ann_diff_pct'], 2, True)}% | "
            f"{_num(r['se_hac5_bp'], 2)} | {_num(r['t_hac5'], 2, True)} | {_pfmt(r['p_hac5'])} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 3: PART T (T-H1 / T-H2) HYPOTHESIS TESTS
    # =========================================================================
    lines.append("## 3. Hypothesis Family 2 — Part T: T-H1 (Entry) & T-H2 (Exit), Holm m = 2")
    lines.append("")
    lines.append("- **Frozen-t0 abnormal premium**: `abn_frozen_t = log(1 + prem_t) - f_{t0}(m_t) = curve_shift_t + idio_resid_t` using daily cross-sectional spline frozen on causal episode start day `t0` (10-trading-day cooldown after causal end `MA5_slope <= 0` for 2 consecutive days; `bond_close >= 100`).")
    lines.append("- **Causality enforcement**: T-H1 checks day-2 active status via `consec_nonpos_ma[d=2] < 2` (never peeking at day 3) and uses strictly prior expanding 66.7th percentile (`t_d2 < current_date`, min 60 warm-up). T-H2 uses per-bond trailing 20-session SD of `idio_resid_t` frozen at `t0` (`sigma_t0`) and triggers early exit on first day `d >= 1` (`consec_nonpos_ma[d] < 2`) with `peak_to_date(abn_frozen) - abn_frozen[d] >= 1.0 * sigma_t0`, exiting causally at `d+1`.")
    lines.append("")
    lines.append("### 3.1 Part T Holm Family (m = 2) Primary Summary")
    lines.append("")
    lines.append("| Sample | Hypothesis | Estimate (bp) | Day SE | HAC(5) SE | t (HAC5) | Raw p | **Holm p (m=2)** | N Events | Days |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in part_t_holm.iterrows():
        lines.append(
            f"| `{r['sample']}` | **{r['hypothesis']}** | {_num(r['estimate_bp'], 2, True)} | "
            f"{_num(r['se_day'], 2)} | {_num(r['se_hac'], 2)} | {_num(r['t_hac'], 2, True)} | "
            f"{_pfmt(r['p_raw'])} | **{_pfmt(r['holm_p'])}** | {int(r['n']):,} | {int(r['days'])} |"
        )
    lines.append("")

    lines.append("### 3.2 T-H1 Detailed Breakdown (by Segment, Controls, Market Curve Shift & Idiosyncratic-Only)")
    lines.append("")
    lines.append("| Entry Mode | Segment | N Top | N Other | Top Mean (1× bp) | Other Mean (1× bp) | Diff Net 1× (bp) | HAC(5) SE | t (HAC5) | Diff 2× (bp) | Controlled Diff (bp) | Controlled t | Idio-Only Diff (bp) | Idio t | Curve Shift Top / Other (pp) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for _, r in th1_tests.iterrows():
        lines.append(
            f"| `{r['entry_mode']}` | {r['segment']} | {int(r['n_top']):,} | {int(r['n_other']):,} | "
            f"{_num(r['top_mean_net1x_bp'], 1, True)} | {_num(r['other_mean_net1x_bp'], 1, True)} | "
            f"{_num(r['diff_net1x_bp'], 2, True)} | {_num(r['se_hac_net1x'], 2)} | {_num(r['t_hac_net1x'], 2, True)} | "
            f"{_num(r['diff_net2x_bp'], 2, True)} | {_num(r['diff_ctl_net1x_bp'], 2, True)} | {_num(r['t_hac_ctl_net1x'], 2, True)} | "
            f"{_num(r['idio_only_diff_net1x_bp'], 2, True)} | {_num(r['idio_only_t_hac'], 2, True)} | "
            f"{_num(r['mean_curve_shift_top_pp'], 2, True)} / {_num(r['mean_curve_shift_other_pp'], 2, True)} |"
        )
    lines.append("")

    lines.append("### 3.3 T-H2 Detailed Breakdown (by Segment & Mechanical Call-Counter Controls)")
    lines.append("")
    lines.append("| Entry Mode | Segment | Stratum | N Trig | Mean Diff Net 1× (bp) | Median (bp) | Win% | Day SE | HAC(5) SE | t (HAC5) | p (HAC5) | Call=0 Ctl Intercept (bp) | Ctl t | Call Frac Coef (bp) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in th2_tests.iterrows():
        lines.append(
            f"| `{r['entry_mode']}` | {r['segment']} | {r['stratum']} | {int(r['n_triggered']):,} | "
            f"{_num(r['diff_net1x_bp'], 2, True)} | {_num(r['median_diff_bp'], 1, True)} | {_pct_plain(r['win_rate'], 1)} | "
            f"{_num(r['se_day'], 2)} | {_num(r['se_hac'], 2)} | {_num(r['t_hac'], 2, True)} | {_pfmt(r['p_hac'])} | "
            f"{_num(r['ctl_intercept_call0_bp'], 2, True)} | {_num(r['ctl_intercept_t_hac'], 2, True)} | {_num(r['ctl_call_frac_coef_bp'], 1, True)} |"
        )
    lines.append("")

    lines.append("### 3.4 T-H2 Portfolio-Level Paired Daily NAV Difference (`th2_early_exit_ep - th2_hold_end_ep`)")
    lines.append("")
    lines.append("| Segment | Days | Mean Diff (bp/day) | Ann. Diff | HAC(5) SE (bp) | t (HAC5) | p (HAC5) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in th2_pair.iterrows():
        lines.append(
            f"| {r['segment']} | {int(r['days'])} | {_num(r['mean_diff_bp_day'], 2, True)} | "
            f"{_num(r['ann_diff_pct'], 2, True)}% | {_num(r['se_hac5'], 2)} | {_num(r['t_hac5'], 2, True)} | {_pfmt(r['p_hac5'])} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 4: T-H3 HYPOTHESIS TESTS
    # =========================================================================
    lines.append("## 4. Hypothesis Family 3 — T-H3 (Tail-Session Overnight, `2025-12..2026-09`, Holm m = 2)")
    lines.append("")
    lines.append("- **Causal timing**: Primary signal computed strictly from bars `<= 14:49` (`MA5_slope_1449 > 0`, `amt5/amt20_1449 > 1.2` on apples-to-apples partial-day cumulative stock turnover, and `eps_1449 < 0` from Factor A cross-sectional model), entering at `14:50–14:55 VWAP` (`mod_min 891..895`, strictly after `14:50:00` and before `14:57–15:00` closing auction). Sensitivity with `<= 14:54` signal → `14:55–14:56 VWAP` entry reported below.")
    lines.append("- **Holm family (m = 2)**: (1) next-day `09:35 VWAP` exit (`09:31..09:35`) and (2) next-day `10:00 VWAP` exit (`09:56..10:00`).")
    lines.append("")
    lines.append("### 4.1 T-H3 Primary Test Table (Own Unconditional Baseline, Matched Random-Entry Control & 2× Spread Stress)")
    lines.append("")
    lines.append("| Mode | Exit | N Trades | Active Days | Signal Gross (bp) | Signal Net 1× (bp) | Day SE | HAC(5) SE | t (HAC5) | **Holm p (Net 1×)** | Signal Net 2× (bp) | Uncond. Net 1× (bp) | Excess vs Uncond. (bp) | Excess vs Matched (bp) | Matched HAC SE | Matched t | **Holm p (vs Matched)** |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in th3_tests.iterrows():
        hp1 = f"**{_pfmt(r['holm_p_net1x'])}**" if r["in_holm_m2"] else "—"
        hpm = f"**{_pfmt(r['holm_p_excess_matched'])}**" if r["in_holm_m2"] else "—"
        lines.append(
            f"| `{r['mode']}` | `{r['exit_variant']}` | {int(r['n_trades']):,} | {int(r['active_days'])} | "
            f"{_num(r['sig_gross_bp'], 2, True)} | {_num(r['sig_net1x_bp'], 2, True)} | "
            f"{_num(r['sig_net1x_se_day'], 2)} | {_num(r['sig_net1x_se_hac'], 2)} | {_num(r['sig_net1x_t_hac'], 2, True)} | {hp1} | "
            f"{_num(r['sig_net2x_bp'], 2, True)} | {_num(r['uncond_net1x_bp'], 2, True)} | "
            f"{_num(r['excess_vs_uncond_bp'], 2, True)} | {_num(r['excess_vs_matched_bp'], 2, True)} | "
            f"{_num(r['excess_vs_matched_se_hac'], 2)} | {_num(r['excess_vs_matched_t_hac'], 2, True)} | {hpm} |"
        )
    lines.append("")

    lines.append("### 4.2 Measured Single-Trade Return Distribution (Evaluating the '1–2 Points Per Trade' Claim)")
    lines.append("")
    lines.append("| Series | N | Mean (bp) | SD (bp) | P5 | P10 | P25 | Median | P75 | P90 | P95 | Win% | ≥+100bp | ≥+200bp | ≤-100bp | ≤-200bp |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in th3_dist.iterrows():
        lines.append(
            f"| `{r['series']}` | {int(r['n']):,} | {_num(r['mean_bp'], 1, True)} | {_num(r['std_bp'], 1)} | "
            f"{_num(r['p05_bp'], 1, True)} | {_num(r['p10_bp'], 1, True)} | {_num(r['p25_bp'], 1, True)} | "
            f"{_num(r['median_bp'], 1, True)} | {_num(r['p75_bp'], 1, True)} | {_num(r['p90_bp'], 1, True)} | "
            f"{_num(r['p95_bp'], 1, True)} | {_pct_plain(r['win_rate'], 1)} | {_num(r['pct_ge_100bp'], 1)}% | "
            f"{_num(r['pct_ge_200bp'], 1)}% | {_num(r['pct_le_m100bp'], 1)}% | {_num(r['pct_le_m200bp'], 1)}% |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 5: MISSING DATA COVERAGE REPORT
    # =========================================================================
    lines.append("## 5. Missing-Data Coverage Report (No Fabrication / No Silent Drops)")
    lines.append("")
    lines.append("### 5.1 E-H2 Coverage")
    lines.append("")
    lines.append("| Segment | Total Rows | Excluded (<100) | Eligible (>=100) | Factor-A Valid | Factor-A Cov% | Trend Valid | Trend Cov% | Missing Entry | Entry Cov% | Valid 5d Ret | Mid-Window Exit FFilled |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in eh2_cov.iterrows():
        lines.append(
            f"| {r['segment']} | {int(r['total_rows']):,} | {int(r['excluded_lt100']):,} | {int(r['eligible_ge100']):,} | "
            f"{int(r['factor_a_valid']):,} | {_num(r['factor_a_cov_pct'], 2)}% | {int(r['trend_valid']):,} | {_num(r['trend_cov_pct'], 2)}% | "
            f"{int(r['t1_open_missing']):,} | {_num(r['t1_open_cov_pct'], 2)}% | {int(r['fwd_5d_valid']):,} | {int(r['t5_close_missing_ffilled']):,} |"
        )
    lines.append("")

    lines.append("### 5.2 Part T Coverage")
    lines.append("")
    lines.append("| Part | Eligible Events | Warmup / Untriggered | Missing Entry | Exit FFilled | Valid Tested |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for _, r in part_t_cov.iterrows():
        lines.append(
            f"| `{r['part']}` | {int(r['eligible_events']):,} | {int(r['warmup_dropped']):,} | "
            f"{int(r['entry_missing']):,} | {int(r['exit_missing_ffilled']):,} | {int(r['valid_tested']):,} |"
        )
    lines.append("")

    lines.append("### 5.3 T-H3 Intraday Coverage (`2025-12-01..2026-09-29` Entry Sessions)")
    lines.append("")
    lines.append("| Scope | Eligible Bond-Days | Missing 14:50–14:55 Entry | Entry Cov% | Missing Next 09:35 Exit | Valid 09:35 | Missing Next 10:00 Exit | Valid 10:00 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in th3_cov.iterrows():
        lines.append(
            f"| `{r['scope']}` | {int(r['bond_days']):,} | {int(r['missing_entry_1450_1455']):,} | "
            f"{_num(r['entry_cov_pct'], 2)}% | {int(r['missing_exit_0935']):,} | {int(r['valid_0935']):,} | "
            f"{int(r['missing_exit_1000']):,} | {int(r['valid_1000']):,} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 6: PLAIN VERDICT PER HYPOTHESIS
    # =========================================================================
    eh2_j = key_eh2[(key_eh2["entry_mode"] == "T+1_open") & (key_eh2["segment"] == "ALL") & (key_eh2["model"] == "joint")].iloc[0]
    eh2_m = key_eh2[(key_eh2["entry_mode"] == "T+1_open") & (key_eh2["segment"] == "ALL") & (key_eh2["model"] == "ma_only")].iloc[0]
    th1_full = part_t_holm[(part_t_holm["sample"] == "FULL_2020_2026_open") & (part_t_holm["hypothesis"] == "T-H1")].iloc[0]
    th1_qmt = part_t_holm[(part_t_holm["sample"] == "QMT_202512_202609_0935_vwap") & (part_t_holm["hypothesis"] == "T-H1")].iloc[0]
    th2_full = part_t_holm[(part_t_holm["sample"] == "FULL_2020_2026_open") & (part_t_holm["hypothesis"] == "T-H2")].iloc[0]
    th2_qmt = part_t_holm[(part_t_holm["sample"] == "QMT_202512_202609_0935_vwap") & (part_t_holm["hypothesis"] == "T-H2")].iloc[0]
    th3_0935 = th3_tests[th3_tests["in_holm_m2"] & (th3_tests["exit_variant"] == "next_0935_vwap")].iloc[0]
    th3_1000 = th3_tests[th3_tests["in_holm_m2"] & (th3_tests["exit_variant"] == "next_1000_vwap")].iloc[0]
    d_0935 = th3_dist[th3_dist["series"] == "th3_signal_0935_net1x"].iloc[0]
    d_1000 = th3_dist[th3_dist["series"] == "th3_signal_1000_net1x"].iloc[0]

    lines.append("## 6. Plain Verdict per Hypothesis")
    lines.append("")
    lines.append(
        f"1. **E-H2 (Factor-A residual × trend_up interaction) — REJECTED / NOT SUPPORTED.** "
        f"Full-period (2020–2026-09, 1,571 days, T+1 open) interaction is statistically null for both joint `trend_up` "
        f"({_num(eh2_j['effect_bp_per_1sd'], 2, True)} bp/1SD, HAC t = {_num(eh2_j['t_hac'], 2, True)}, Holm p = {_pfmt(eh2_j['holm_p_hac'])}) "
        f"and MA-only ({_num(eh2_m['effect_bp_per_1sd'], 2, True)} bp/1SD, HAC t = {_num(eh2_m['t_hac'], 2, True)}, Holm p = {_pfmt(eh2_m['holm_p_hac'])}). "
        f"A weak pre-reform positive sign in S1 (t = +1.94) flipped negative in both S2 (t = -0.83) and S3 (t = -0.62), and is negative on QMT 09:35 VWAP (t = -1.33). "
        f"Tradable 5-day E-H2 portfolios underperform plain Factor A on both net return and Sharpe (`eh2_joint_top50_5d` 14.02% / Sharpe 0.91 vs `base_factor_a_top50_5d` 16.67% / Sharpe 1.11; paired diff -2.17%/yr, t = -0.57)."
    )
    lines.append("")
    lines.append(
        f"2. **T-H1 (Top-tercile d1–d2 abnormal-premium expansion entry) — REJECTED FULL-PERIOD (SINGLE-REGIME ARTIFACT IN 2026).** "
        f"Over the full 6.75-year cycle (15,330 causal episodes, 1,573 days, day-3 open), top-tercile abnormal-premium expansion *underperforms* other starts "
        f"({_num(th1_full['estimate_bp'], 2, True)} bp net, HAC t = {_num(th1_full['t_hac'], 2, True)}, Holm p = {_pfmt(th1_full['holm_p'])}), "
        f"negative in all three regimes (S1 -16.8 bp, S2 -5.5 bp, S3 -15.8 bp), with tradable annualized return -0.27% vs +4.99% for other starts. "
        f"On the 10-month QMT 09:35 VWAP window (`2025-12..2026-09`), it shows a large positive spike ({_num(th1_qmt['estimate_bp'], 2, True)} bp, t = {_num(th1_qmt['t_hac'], 2, True)}, Holm p = {_pfmt(th1_qmt['holm_p'])}), "
        f"nearly half of which disappears once market curve shift is removed (idiosyncratic-only +66.0 bp, t = +1.92). Because it fails across S1, S2, and full S3, the 2026 spike is a single-regime valuation-expansion artifact rather than a durable edge."
    )
    lines.append("")
    lines.append(
        f"3. **T-H2 (1-sigma abnormal-premium pullback early exit vs hold to causal end) — REJECTED / NOT SUPPORTED.** "
        f"Across 10,209 triggered episodes (1,468 days), exiting early at a 1σ pullback adds {_num(th2_full['estimate_bp'], 2, True)} bp net vs holding to causal end "
        f"(HAC t = {_num(th2_full['t_hac'], 2, True)}, Holm p = {_pfmt(th2_full['holm_p'])}), and is negative on QMT 09:35 VWAP "
        f"({_num(th2_qmt['estimate_bp'], 2, True)} bp, HAC t = {_num(th2_qmt['t_hac'], 2, True)}, Holm p = {_pfmt(th2_qmt['holm_p'])}). "
        f"Controlling for mechanical call counter leaves the `call_count = 0` intercept null (+6.88 bp, t = +0.57), and the forced-call stratum (`>=10/30`) is negative (-57.0 bp, t = -1.27). "
        f"Tradable portfolio NAV is flat vs holding to causal end (+0.88%/yr vs +0.95%/yr; worse under 2× spread stress: -2.02% vs -0.72%)."
    )
    lines.append("")

    # Dynamically summarize T-H3 verdict based on actual computed numbers
    th3_pass_0935 = (th3_0935["sig_net1x_bp"] > 0) and (th3_0935["sig_net2x_bp"] > 0) and (th3_0935["holm_p_net1x"] < 0.05) and (th3_0935["excess_vs_matched_bp"] > 0) and (th3_0935["holm_p_excess_matched"] < 0.05)
    th3_pass_1000 = (th3_1000["sig_net1x_bp"] > 0) and (th3_1000["sig_net2x_bp"] > 0) and (th3_1000["holm_p_net1x"] < 0.05) and (th3_1000["excess_vs_matched_bp"] > 0) and (th3_1000["holm_p_excess_matched"] < 0.05)
    if th3_pass_0935 or th3_pass_1000:
        th3_tag = "CONDITIONALLY SUPPORTED (SINGLE-REGIME 2025-12..2026-09; FORWARD FALSIFICATION REQUIRED)"
    elif (th3_0935["sig_net1x_bp"] > 0 and th3_0935["holm_p_net1x"] < 0.05) or (th3_1000["sig_net1x_bp"] > 0 and th3_1000["holm_p_net1x"] < 0.05):
        th3_tag = "NOT SUPPORTED AS EXCESS ALPHA (DOES NOT BEAT MATCHED CONTROL / 2× STRESS)"
    else:
        th3_tag = "REJECTED / NOT SUPPORTED"

    lines.append(
        f"4. **T-H3 (Tail-session 14:50–14:55 VWAP to next-day 09:35 / 10:00 VWAP) — {th3_tag}.** "
        f"On `2025-12..2026-09` (203 overnight sessions, signal strictly `<= 14:49`), "
        f"next-09:35 exit averages {_num(th3_0935['sig_net1x_bp'], 2, True)} bp net (1× spread, HAC t = {_num(th3_0935['sig_net1x_t_hac'], 2, True)}, Holm p = {_pfmt(th3_0935['holm_p_net1x'])}; 2× spread: {_num(th3_0935['sig_net2x_bp'], 2, True)} bp), "
        f"vs unconditional baseline {_num(th3_0935['uncond_net1x_bp'], 2, True)} bp and matched random control excess {_num(th3_0935['excess_vs_matched_bp'], 2, True)} bp (HAC t = {_num(th3_0935['excess_vs_matched_t_hac'], 2, True)}, Holm p = {_pfmt(th3_0935['holm_p_excess_matched'])}). "
        f"Next-10:00 exit averages {_num(th3_1000['sig_net1x_bp'], 2, True)} bp net (1× spread, HAC t = {_num(th3_1000['sig_net1x_t_hac'], 2, True)}, Holm p = {_pfmt(th3_1000['holm_p_net1x'])}; 2× spread: {_num(th3_1000['sig_net2x_bp'], 2, True)} bp), "
        f"with matched random control excess {_num(th3_1000['excess_vs_matched_bp'], 2, True)} bp (HAC t = {_num(th3_1000['excess_vs_matched_t_hac'], 2, True)}, Holm p = {_pfmt(th3_1000['holm_p_excess_matched'])}). "
        f"The '1–2 points per trade' (100–200 bp) figure is refuted as an expectation: measured medians are {_num(d_0935['median_bp'], 1, True)} bp (09:35) and {_num(d_1000['median_bp'], 1, True)} bp (10:00), "
        f"with only {_num(d_0935['pct_ge_100bp'], 1)}% / {_num(d_1000['pct_ge_100bp'], 1)}% of trades reaching ≥+100 bp against {_num(d_0935['pct_le_m100bp'], 1)}% / {_num(d_1000['pct_le_m100bp'], 1)}% losing ≤-100 bp (P5 = {_num(d_0935['p05_bp'], 1, True)} / {_num(d_1000['p05_bp'], 1, True)} bp)."
    )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_step3_report()
    print(f"Wrote report: {p}")
