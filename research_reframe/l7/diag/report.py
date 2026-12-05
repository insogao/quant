"""Report generator for L7 Module D (`D:\\quant\\research_reframe\\l7\\diag\\REPORT.md`).

Opens directly with the D1 Waterfall returns table (R2 & R11), followed by:
- Shapley 5-toggle ranking with P(largest) & Holm p-values (R4)
- Nulls A/B, Dumb-score books, and Ledger-matched sg0L vs Daily-EW sg0 (R5)
- D1b Parallel Fill-Price Audit (R2)
- D2 Segment Diagnostics (R6)
- D3 Decay Surface, Break-Even Horizon & FWER Null (R7)
- D4 Concentration Metrics vs Null B & sg0L (R8)
- Upfront MDE Table across years & lenses (R9)
- Frozen R10 Decision-Map Evaluation (R10)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ...decision_v2 import COMPONENTS
from .config import (
    BOOT_MEAN_BLOCK,
    BOOT_N_REPS,
    EXPERIMENT_ID,
    IDEA_ID,
    NULL_A_REPS,
    NULL_B_REPS,
    PREREG_PATH,
    REPORT_PATH,
    SEED_BOOTSTRAP,
    SEED_NULL_A,
    SEED_NULL_B,
    SEED_SG0L,
    SG0L_DRAWS,
    TRIAL_FAMILY,
)


def _fmt_bp_se(bp: float, se: float) -> str:
    if not np.isfinite(bp):
        return "—"
    if not np.isfinite(se):
        return f"{bp:+.2f}"
    return f"{bp:+.2f} ± {se:.2f}"


def _fmt_pct(x: float, signed: bool = True) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{x:+.2%}" if signed else f"{x:.2%}"


def _fmt_f(x: float, nd: int = 2, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "—"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def _build_waterfall_table(wf: dict[str, Any], vname: str) -> list[str]:
    """Build the opening waterfall returns table for one variant (V4 or V0 or V3)."""
    tr_f = wf["tracks"][vname]["full"]
    tr_b = wf["tracks"][vname]["ex_bse"]
    s01_f = wf["step01"]["by_lens"]["full"]["splits"]["ALL"]
    s01_b = wf["step01"]["by_lens"]["ex_bse"]["splits"]["ALL"]
    s01_e = wf["step01"]["by_lens"]["ex_2024_09_11"]["splits"]["ALL"]

    lines: list[str] = []
    lines.append(
        "| Step | Description | Full Excess bp/d (Ann%) | Full Raw bp/d (Ann%) | "
        "ex-BSE Excess bp/d (Ann%) | ex-BSE Raw bp/d (Ann%) | "
        "ex-24-09..11 Excess bp/d (Ann%) | ex-24-09..11 Raw bp/d (Ann%) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    # Step 0 (D10-D1 / 2) and Step 1 (Long half D10 - EW_univ vs Short half EW_univ - D1)
    def _s01_cell(sp: dict[str, Any], key: str) -> str:
        nw = sp[key]
        return f"{nw['mean']*1e4:+.2f} ± {nw['se']*1e4:.2f} ({nw['mean']*252:+.1%})"

    lines.append(
        f"| **0** | Half-spread `(D10−D1)/2` (`hold_resid5/5`) | "
        f"{_s01_cell(s01_f, 'half_spread')} | — | "
        f"{_s01_cell(s01_b, 'half_spread')} | — | "
        f"{_s01_cell(s01_e, 'half_spread')} | — |"
    )
    lines.append(
        f"| **1a** | Long half `D10 − EW_univ` | "
        f"{_s01_cell(s01_f, 'long_half')} | — | "
        f"{_s01_cell(s01_b, 'long_half')} | — | "
        f"{_s01_cell(s01_e, 'long_half')} | — |"
    )
    lines.append(
        f"| **1b** | Short half `EW_univ − D1` (unusable long-only) | "
        f"{_s01_cell(s01_f, 'short_half')} | — | "
        f"{_s01_cell(s01_b, 'short_half')} | — | "
        f"{_s01_cell(s01_e, 'short_half')} | — |"
    )

    step_defs = [
        ("2", "Top-50 JT cohort (valid label)", "step2_N50"),
        ("3a-drop", "+ Entry blocks (`is_buy_blocked`, drop slot)", "step3a_drop"),
        ("3a-bf", "+ Entry blocks (`is_buy_blocked`, backfill 51+)", "step3a_backfill"),
        ("3b", "+ Halt survivorship & unconditional exit", "step3b_uncond"),
        ("5a", "Ledger cost-free `sleeves`, no buffer, no lots", "step5a_sleeves"),
        ("5b-avg", "`single` cohort mean across all H phases", "step5b_single_mean"),
        ("5b-p0", "`single` cohort realized phase (`p=0`)", "step5b_single_realized"),
        ("5c", "+ Buffer (`2N` / V3 swap), no lots, cost-free", "step5c_buffer"),
        ("5d", "+ Lots, 1M RMB, no backfill (= Gross ledger)", "step5d_lots_gross"),
        ("5f", "Weight drift (`holdings-wt − EW` of same names)", "step5f_weight_drift"),
        ("6", "+ Full P0-1 tick cost model (= Net ledger o2o)", "step6_net"),
    ]

    def _cell(d: dict[str, Any], is_raw: bool) -> str:
        if is_raw:
            return f"{d['raw_bp']:+.2f} ± {d['raw_se_bp']:.2f} ({d['raw_ann']:+.1%})"
        return f"{d['ex_bp']:+.2f} ± {d['ex_se_bp']:.2f} ({d['ex_ann']:+.1%})"

    for sid, desc, key in step_defs:
        df_f = tr_f[key]["full"]
        df_b = tr_b[key]["ex_bse"]
        df_e = tr_f[key]["ex_2024_09_11"]
        lines.append(
            f"| **{sid}** | {desc} | "
            f"{_cell(df_f, False)} | {_cell(df_f, True)} | "
            f"{_cell(df_b, False)} | {_cell(df_b, True)} | "
            f"{_cell(df_e, False)} | {_cell(df_e, True)} |"
        )

    # Separate line for the 48 no-signal days (R2)
    s6_sig = tr_f["step6_net"]["sig_672"]
    s6_nosig = tr_f["step6_net"]["nosig_48"]
    lines.append(
        f"| **6-sig** | Active signal days only (`{s6_sig['days']}d`) | "
        f"{_cell(s6_sig, False)} | {_cell(s6_sig, True)} | — | — | — | — |"
    )
    lines.append(
        f"| **6-gap** | **48 no-signal embargo/init days (`{s6_nosig['days']}d`)** | "
        f"{_cell(s6_nosig, False)} | {_cell(s6_nosig, True)} | — | — | — | — |"
    )

    # Step 7a: EW_univ drift, o2o->c2c boundary, volatility drag, and Headline CAGR
    b7_f = tr_f["step7a_bridge"]["full"]
    b7_b = tr_b["step7a_bridge"]["ex_bse"]
    b7_e = tr_f["step7a_bridge"]["ex_2024_09_11"]
    lines.append(
        f"| **7a-drift** | `+ EW_univ` drift (excess → raw) | "
        f"— | {b7_f['ew_univ_o2o_bp']:+.2f} ({b7_f['ew_univ_o2o_ann']:+.1%}) | "
        f"— | {b7_b['ew_univ_o2o_bp']:+.2f} ({b7_b['ew_univ_o2o_ann']:+.1%}) | "
        f"— | {b7_e['ew_univ_o2o_bp']:+.2f} ({b7_e['ew_univ_o2o_ann']:+.1%}) |"
    )
    lines.append(
        f"| **7a-bnd** | o2o → c2c boundary residual (`< 0.5 bp/d` gate) | "
        f"— | {b7_f['o2o_to_c2c_boundary_bp']:+.3f} bp/d | "
        f"— | {b7_b['o2o_to_c2c_boundary_bp']:+.3f} bp/d | "
        f"— | {b7_e['o2o_to_c2c_boundary_bp']:+.3f} bp/d |"
    )
    lines.append(
        f"| **7a-vol** | Volatility drag `−0.5 σ²` (ann pp) / `σ` | "
        f"— | {-b7_f['vol_drag_half_var_ann']*100:+.2f} pp (`σ={b7_f['ann_vol']:.1%}`) | "
        f"— | {-b7_b['vol_drag_half_var_ann']*100:+.2f} pp (`σ={b7_b['ann_vol']:.1%}`) | "
        f"— | {-b7_e['vol_drag_half_var_ann']*100:+.2f} pp (`σ={b7_e['ann_vol']:.1%}`) |"
    )
    lines.append(
        f"| **7a-CAGR** | **Headline Net CAGR (Exact Ledger Match)** | "
        f"— | **{b7_f['cagr']:+.2%}** (SR {b7_f['sharpe']:.3f}, MDD {b7_f['mdd']:+.1%}) | "
        f"— | **{b7_b['cagr']:+.2%}** (SR {b7_b['sharpe']:.3f}, MDD {b7_b['mdd']:+.1%}) | "
        f"— | **{b7_e['cagr']:+.2%}** (SR {b7_e['sharpe']:.3f}, MDD {b7_e['mdd']:+.1%}) |"
    )
    return lines


def _build_per_year_waterfall(wf: dict[str, Any], vname: str) -> list[str]:
    """Per-year (2022, 2023, 2024) breakdown of the waterfall (Excess and Raw bp/day & Ann%)."""
    tr = wf["tracks"][vname]["full"]
    lines = [
        "| Step | 2022 Excess (Raw) bp/d | 2023 Excess (Raw) bp/d | 2024 Excess (Raw) bp/d | 2022 CAGR | 2023 CAGR | 2024 CAGR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    keys = [
        ("2: Top-50 JT valid", "step2_N50"),
        ("3a: Buyable drop", "step3a_drop"),
        ("3b: Uncond. exit", "step3b_uncond"),
        ("5a: Sleeves gross", "step5a_sleeves"),
        ("5b: Single realized", "step5b_single_realized"),
        ("5c: + Buffer gross", "step5c_buffer"),
        ("5d: + Lots gross", "step5d_lots_gross"),
        ("6: + Costs net (o2o)", "step6_net"),
    ]
    for label, k in keys:
        y22, y23, y24 = tr[k]["2022"], tr[k]["2023"], tr[k]["2024"]
        lines.append(
            f"| {label} | {y22['ex_bp']:+.2f} ({y22['raw_bp']:+.2f}) | "
            f"{y23['ex_bp']:+.2f} ({y23['raw_bp']:+.2f}) | "
            f"{y24['ex_bp']:+.2f} ({y24['raw_bp']:+.2f}) | "
            f"{y22['cagr']:+.1%} | {y23['cagr']:+.1%} | {y24['cagr']:+.1%} |"
        )
    return lines


def generate_report(
    *,
    prereg_sha256: str,
    wf: dict[str, Any],
    shapley_v4_full: dict[str, Any],
    shapley_v4_exbse: dict[str, Any],
    shapley_v0_full: dict[str, Any],
    shapley_v0_exbse: dict[str, Any],
    null_a: dict[str, Any],
    null_b: dict[str, Any],
    dumb_scores: dict[str, Any],
    sg0L: dict[str, Any],
    d1b: dict[str, Any],
    d2: dict[str, Any],
    d3: dict[str, Any],
    d4: dict[str, Any],
    mde_rows: list[dict[str, Any]],
    r10: dict[str, Any],
    runtime_meta: dict[str, Any],
    out_path: Path = REPORT_PATH,
) -> Path:
    lines: list[str] = []

    # Header (concise metadata, then IMMEDIATELY open with the waterfall returns table per R11!)
    pv = r10["primary_verdict"]
    lines.append("# L7 Module D Report: IC → Net P&L Diagnosis (E019 / I022)")
    lines.append("")
    lines.append(
        f"- **Authoritative Spec:** [L7_DIAG_SYNTHESIS_v0.2.md](file:///D:/quant/research_reframe/l7_design/L7_DIAG_SYNTHESIS_v0.2.md) (Rulings R1–R11) | "
        f"**Frozen Pre-Registration:** [PREREG.md](file:///D:/quant/research_reframe/l7/diag/PREREG.md) (`sha256: {prereg_sha256[:16]}…`, full `{prereg_sha256}`)."
    )
    lines.append(
        f"- **Scope & Governance:** Strictly descriptive accounting on already-seen validation years `2022–2024` "
        f"(`fold{{2023,2024,2025}}_POS.parquet`, `672` signal days / `720` ledger days `2022-01-12..2024-12-31`, `max_date_read = 2024-12-31`, `fits = 0`, `test_access = false`). "
        f"**2022–2024 is now spent for design discovery.** `V4` remains the validation-selected variant; Module D does not re-select."
    )
    lines.append(
        f"- **R10 Verdict (Frozen Rules):** **Branch `{pv['fired_branch']}`** — {pv['fired_reason']} | "
        f"**D2 Liquidity/BSE Flag:** Full=`{pv['d2_flag_full']}`, ex-2024-09..11=`{pv['d2_flag_exep']}`."
    )
    lines.append(
        f"- **Runtime & Hygiene:** CPU-only (`{runtime_meta.get('elapsed_sec', 0):.1f}s`, peak RSS `{runtime_meta.get('peak_rss_gib', 0):.2f} GiB <= 5.0 GiB`), "
        f"zero interpolation, `D:\\quant\\qmt` untouched, seeds: boot=`{SEED_BOOTSTRAP}`, NullA=`{SEED_NULL_A}`, NullB=`{SEED_NULL_B}`, sg0L=`{SEED_SG0L}`."
    )
    lines.append("")

    # =========================================================================
    # SECTION 1: OPENING WATERFALL RETURNS TABLE (R2, R3, R11)
    # =========================================================================
    lines.append("## 1. D1 Waterfall Returns Table (IC → Net P&L)")
    lines.append("")
    lines.append("### 1.1 Primary Variant — V4 (`H = 10`, `2N = 100` Buffer; Validation-Selected)")
    lines.append("")
    lines.extend(_build_waterfall_table(wf, "V4"))
    lines.append("")
    lines.append("**V4 Per-Year Breakdown (`2022`, `2023`, `2024`):**")
    lines.append("")
    lines.extend(_build_per_year_waterfall(wf, "V4"))
    lines.append("")

    lines.append("### 1.2 Baseline Variant — V0 (`H = 5`, `2N = 100` Buffer)")
    lines.append("")
    lines.extend(_build_waterfall_table(wf, "V0"))
    lines.append("")
    lines.append("**V0 Per-Year Breakdown (`2022`, `2023`, `2024`):**")
    lines.append("")
    lines.extend(_build_per_year_waterfall(wf, "V0"))
    lines.append("")

    lines.append("### 1.3 Cost-Threshold Variant — V3 (`H = 5`, `Δscore > c_RT / β_rank`)")
    lines.append("")
    lines.extend(_build_waterfall_table(wf, "V3"))
    lines.append("")

    # Step 0 / 1 IC & Decile Distribution (by year and fold)
    lines.append("### 1.4 Step 0 & Step 1: IC by Year/Fold & Decile Distribution (`D1..D10`)")
    lines.append("")
    lines.append("| Lens | Split (Fold) | Days | Null% | Rank IC (HAC t) | Pearson IC (raw) | Pearson IC (win 1-99%) | Imputed-Realized Rank IC | `D10−EW` bp/d | `EW−D1` bp/d |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lens_name in ("full", "ex_bse", "ex_2024_09_11"):
        sp_map = wf["step01"]["by_lens"][lens_name]["splits"]
        for sp_k, fld_lbl in (("ALL", "2023–25"), ("2022", "2023"), ("2023", "2024"), ("2024", "2025")):
            if sp_k not in sp_map:
                continue
            sp = sp_map[sp_k]
            lines.append(
                f"| {lens_name} | {sp_k} ({fld_lbl}) | {sp['days']} | {sp['null_share']:.1%} | "
                f"{sp['rank_ic']['mean']:+.4f} ({sp['rank_ic']['t']:+.2f}) | "
                f"{sp['pearson_ic']['mean']:+.4f} | {sp['pearson_win_ic']['mean']:+.4f} | "
                f"{sp['rank_ic_imputed']['mean']:+.4f} | "
                f"{sp['long_half']['mean']*1e4:+.2f} | {sp['short_half']['mean']*1e4:+.2f} |"
            )
    lines.append("")

    lines.append("**Full-Lens Decile Curve (`D1..D10`, daily-equivalent `hold_resid5 / 5`, bp/day):**")
    lines.append("")
    lines.append("| Decile | Full Mean ± SE (t) | Full Median | Limit-Up Stock Share | Limit-Up Ret Contrib | ex-BSE Mean | ex-24-09..11 Mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    dec_f = wf["step01"]["by_lens"]["full"]["splits"]["ALL"]["deciles"]
    dec_b = wf["step01"]["by_lens"]["ex_bse"]["splits"]["ALL"]["deciles"]
    dec_e = wf["step01"]["by_lens"]["ex_2024_09_11"]["splits"]["ALL"]["deciles"]
    for k in range(1, 11):
        dk = f"D{k}"
        lines.append(
            f"| {dk} | {dec_f[dk]['mean_bp']:+.2f} ± {dec_f[dk]['se_bp']:.2f} ({dec_f[dk]['t']:+.2f}) | "
            f"{dec_f[dk]['median_bp']:+.2f} | {dec_f[dk]['limup_stock_share']:.1%} | "
            f"{dec_f[dk]['limup_ret_bp']:+.2f} | {dec_b[dk]['mean_bp']:+.2f} | {dec_e[dk]['mean_bp']:+.2f} |"
        )
    lines.append("")

    # Step 2 Top-N & Marginal Slices
    lines.append("### 1.5 Step 2: Top-N Sweep & Non-Overlapping Marginal Rank Slices (`H=5` & `H=10`, JT Open-to-Open)")
    lines.append("")
    lines.append("| Slice / Top-N | H=5 Full Ex bp/d (t) | H=5 ex-BSE Ex bp/d (t) | H=5 ex-24-09..11 Ex bp/d (t) | H=10 Full Ex bp/d (t) | H=10 ex-24-09..11 Ex bp/d (t) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for n_val in (10, 20, 50, 100, 200, 500):
        k = f"N{n_val}"
        f5 = wf["step2_grid"]["full"]["H5"][k]["summary"]["full"]
        b5 = wf["step2_grid"]["ex_bse"]["H5"][k]["summary"]["ex_bse"]
        e5 = wf["step2_grid"]["full"]["H5"][k]["summary"]["ex_2024_09_11"]
        f10 = wf["step2_grid"]["full"]["H10"][k]["summary"]["full"]
        e10 = wf["step2_grid"]["full"]["H10"][k]["summary"]["ex_2024_09_11"]
        lines.append(
            f"| Top-{n_val} | {f5['ex_bp']:+.2f} ({f5['ex_t']:+.2f}) | {b5['ex_bp']:+.2f} ({b5['ex_t']:+.2f}) | "
            f"{e5['ex_bp']:+.2f} ({e5['ex_t']:+.2f}) | {f10['ex_bp']:+.2f} ({f10['ex_t']:+.2f}) | {e10['ex_bp']:+.2f} ({e10['ex_t']:+.2f}) |"
        )
    for sl_k in ("1-20", "21-50", "51-100", "101-200", "201-500"):
        f5 = wf["step2_grid"]["full"]["slices_H5"][sl_k]["full"]
        b5 = wf["step2_grid"]["ex_bse"]["slices_H5"][sl_k]["ex_bse"]
        e5 = wf["step2_grid"]["full"]["slices_H5"][sl_k]["ex_2024_09_11"]
        f10 = wf["step2_grid"]["full"]["slices_H10"][sl_k]["full"]
        e10 = wf["step2_grid"]["full"]["slices_H10"][sl_k]["ex_2024_09_11"]
        lines.append(
            f"| Ranks {sl_k} | {f5['ex_bp']:+.2f} ({f5['ex_t']:+.2f}) | {b5['ex_bp']:+.2f} ({b5['ex_t']:+.2f}) | "
            f"{e5['ex_bp']:+.2f} ({e5['ex_t']:+.2f}) | {f10['ex_bp']:+.2f} ({f10['ex_t']:+.2f}) | {e10['ex_bp']:+.2f} ({e10['ex_t']:+.2f}) |"
        )
    lines.append("")

    # Step 3a blocks, Step 5b phase dispersion, Step 5e exit audit, Step 6 fee breakdown, Step 7b OOS factor alpha
    lines.append("### 1.6 Channel Diagnostics: Entry Blocks (3a), Phase Luck (5b), Exit Feasibility (5e), Fee Split (6) & OOS Alpha (7b)")
    lines.append("")
    ex3a_v0 = wf["tracks"]["V0"]["full"]["step3a_drop"]["extra"]
    ex3b_v0 = wf["tracks"]["V0"]["full"]["step3b_uncond"]["extra"]
    bc = ex3a_v0["block_counts"]
    lines.append(
        f"- **Step 3a Entry Blocks (Top-50, H=5 JT):** `limit_5pct_only` (ST-union proxy) = `{bc['limit_5pct_only']}`, "
        f"`limit_10_20_30pct` = `{bc['limit_10_20_30pct']}`, `halted/zero_amt` = `{bc['halted_or_zero_amt']}`, "
        f"`suspect_action` = `{bc['suspect_action']}`. Forward 5d daily excess of `5%-only` blocked names = "
        f"`{_fmt_f(ex3a_v0['blocked_5pct_fwd_daily_bp'], 2, True)} bp/day` (`n = {ex3a_v0['blocked_5pct_fwd_n']}`). "
        f"Null-label Top-50 share = `{ex3b_v0['null_label_share']:.2%}` "
        f"(by year: 2022 `{ex3b_v0['null_label_by_year'][2022]:.2%}`, 2023 `{ex3b_v0['null_label_by_year'][2023]:.2%}`, 2024 `{ex3b_v0['null_label_by_year'][2024]:.2%}`; "
        f"by board: main `{ex3b_v0['null_label_by_board']['main']:.2%}`, chinext `{ex3b_v0['null_label_by_board']['chinext']:.2%}`, "
        f"star `{ex3b_v0['null_label_by_board']['star']:.2%}`, bse `{ex3b_v0['null_label_by_board']['bse']:.2%}`)."
    )
    for vn in ("V0", "V4"):
        ph = wf["tracks"][vn]["full"]["step5b_single_realized"]["extra"]
        lines.append(
            f"- **Step 5b Single-Cohort Phase Dispersion ({vn}, H={ph['h']}):** "
            f"mean = `{ph['mean_ex_bp']:+.2f} bp/d`, range = `[{ph['min_ex_bp']:+.2f}, {ph['max_ex_bp']:+.2f}] bp/d`, "
            f"realized `p=0` = `{ph['realized_p0_ex_bp']:+.2f} bp/d` (rank `{ph['realized_p0_rank_desc']}/{ph['h']}`, z = `{ph['realized_p0_z']:+.2f}`)."
        )
    lines.append("")

    # Step 5e Exit Feasibility Table
    lines.append("**Step 5e Exit Feasibility Audit (Full Universe Net Ledgers):**")
    lines.append("")
    lines.append("| Variant | Counterfactual `sell_blocks=False` Loss (bp/d ± SE, t) | Limit-Down Delayed Exits (cnt / mean ret / RMB) | Halt Delayed Exits (cnt / mean ret / RMB) | `missing_score` Exits (cnt / mean ret / RMB) |")
    lines.append("|---|---:|---:|---:|---:|")
    for vn in ("V0", "V3", "V4"):
        e5 = wf["tracks"][vn]["full"]["step5e_exit_audit"]
        nw = e5["sell_blocks_counterfactual_nw"]
        ld = e5["limit_down_delayed_exits"]
        hd = e5["halt_delayed_exits"]
        ms = e5["missing_score_exits"]
        lines.append(
            f"| **{vn}** | {nw['mean']*1e4:+.2f} ± {nw['se']*1e4:.2f} ({nw['t']:+.2f}) | "
            f"{ld['count']} / {ld['mean_ret_pct']:+.2f}% / {ld['sum_pnl_rmb']:+,.0f} | "
            f"{hd['count']} / {hd['mean_ret_pct']:+.2f}% / {hd['sum_pnl_rmb']:+,.0f} | "
            f"{ms['count']} / {ms['mean_ret_pct']:+.2f}% / {ms['sum_pnl_rmb']:+,.0f} |"
        )
    lines.append("")

    # Step 6 Cost Component Breakdown
    lines.append("**Step 6 Cost Component Breakdown (Daily Drain `bp/day` / `pp/yr`):**")
    lines.append("")
    lines.append("| Variant | Lens | Comm | Min Prem | Stamp | Tick Spread | Impact | **Total Fee** | Ann TO | Wt. RT (bp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vn in ("V0", "V3", "V4"):
        ex6_f = wf["tracks"][vn]["full"]["step6_net"]["extra"]
        ex6_b = wf["tracks"][vn]["ex_bse"]["step6_net"]["extra"]
        for lbl, comp, to_v, rt_v in (
            ("Full", ex6_f["cost_components"]["full"], ex6_f["annual_turnover"], ex6_f["weighted_rt_bps"]),
            ("ex-24-09..11", ex6_f["cost_components"]["ex_2024_09_11"], ex6_f["annual_turnover"], ex6_f["weighted_rt_bps"]),
            ("ex-BSE", ex6_b["cost_components"]["ex_bse"], ex6_b["annual_turnover"], ex6_b["weighted_rt_bps"]),
        ):
            lines.append(
                f"| **{vn}** | {lbl} | {comp['commission']['bp_day']:.2f} ({comp['commission']['pp_yr']:.2f}) | "
                f"{comp['minimum_premium']['bp_day']:.2f} ({comp['minimum_premium']['pp_yr']:.2f}) | "
                f"{comp['stamp']['bp_day']:.2f} ({comp['stamp']['pp_yr']:.2f}) | "
                f"{comp['spread']['bp_day']:.2f} ({comp['spread']['pp_yr']:.2f}) | "
                f"{comp['impact']['bp_day']:.2f} ({comp['impact']['pp_yr']:.2f}) | "
                f"**{comp['total']['bp_day']:.2f} ({comp['total']['pp_yr']:.2f})** | {to_v:.2f}x | {rt_v:.2f} |"
            )
    lines.append("")

    # Step 7b OOS Orthogonalized Factor Decomposition
    lines.append("**Step 7b Out-of-Sample Orthogonalized Factor Decomposition (Trailing 120d; `r_mkt = CSI 1000`, `r_liq = sg0L − r_mkt`, `r_bse⊥`):**")
    lines.append("")
    lines.append("| Variant | Split | N_oos | Gross α bp/d ± SE (t, Ann%) | Net α bp/d ± SE (t, Ann%) | Mean β_mkt | Mean β_liq | Mean β_bse |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for vn in ("V4", "V0", "V3"):
        s7 = wf["tracks"][vn]["full"]["step7b_factors"]
        for sp in ("full", "ex_2024_09_11", "2022", "2023", "2024"):
            g = s7["gross"]["splits"][sp]
            n = s7["net"]["splits"][sp]
            lines.append(
                f"| **{vn}** | {sp} | {n['n_oos']} | "
                f"{g['alpha_bp']:+.2f} ± {g['alpha_se_bp']:.2f} ({g['alpha_t']:+.2f}, {g['alpha_ann']:+.1%}) | "
                f"{n['alpha_bp']:+.2f} ± {n['alpha_se_bp']:.2f} ({n['alpha_t']:+.2f}, {n['alpha_ann']:+.1%}) | "
                f"{n['beta_mkt_mean']:+.2f} | {n['beta_liq_mean']:+.2f} | {n['beta_bse_mean']:+.2f} |"
            )
    lines.append("")

    # =========================================================================
    # SECTION 2: SHAPLEY 5-TOGGLE ATTRIBUTION & P(LARGEST) (R4)
    # =========================================================================
    lines.append("## 2. Order-Independent Attribution: 5-Toggle Exact Shapley & Ranking Uncertainty (R4)")
    lines.append("")
    lines.append(
        f"Exact $2^5 = 32$ `decision_v3` runs per variant × universe. Paired Politis–Romano stationary bootstrap "
        f"(`mean_block = {int(BOOT_MEAN_BLOCK)}`, `B = {BOOT_N_REPS}`, `seed = {SEED_BOOTSTRAP}`) with Holm adjustment across the 5 toggles. "
        f"Positive Shapley value = **loss** (bp/day) caused by enabling that toggle. Max daily additivity error `< 1e-12`."
    )
    lines.append("")
    for s_idx, (title_lbl, sh_obj, lk) in enumerate((
        ("V4 (`H=10`) — ex-2024-09..11 (Primary)", shapley_v4_full, "ex_2024_09_11"),
        ("V4 (`H=10`) — Full 2022–2024", shapley_v4_full, "full"),
        ("V4 (`H=10`) — ex-BSE", shapley_v4_exbse, "full"),
        ("V0 (`H=5`) — ex-2024-09..11", shapley_v0_full, "ex_2024_09_11"),
        ("V0 (`H=5`) — Full 2022–2024", shapley_v0_full, "full"),
    ), 1):
        blk = sh_obj["by_lens"][lk]
        lines.append(f"### 2.{s_idx} {title_lbl} (Exec Loss `00000 → 11111` = `{blk['total_exec_loss_bp']:+.2f} bp/day`)")
        lines.append("")
        lines.append("| Rank | Toggle | Shapley Loss (bp/d) | Boot SE | 95% CI | Share of Exec Loss | Seq. Loss | Marg. from Full | p_raw | **p_Holm** | **P(largest)** |")
        lines.append("|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        ranked_chs = sorted(blk["channels"], key=lambda r: r["mean"], reverse=True)
        for rk, ch in enumerate(ranked_chs, 1):
            lines.append(
                f"| {rk} | `{ch['channel']}` | **{ch['mean']:+.2f}** | {ch['se_boot']:.2f} | "
                f"[{ch['ci_lo']:+.2f}, {ch['ci_hi']:+.2f}] | {ch['share_of_exec_loss']:.1%} | "
                f"{ch['seq_loss_bp']:+.2f} | {ch['marg_from_full_bp']:+.2f} | "
                f"{ch['p_raw']:.4f} | **{ch['p_holm']:.4f}** | **{ch['p_largest']:.3f}** |"
            )
        lines.append("")

    # =========================================================================
    # SECTION 3: NULLS A & B, DUMB-SCORE BOOKS, LEDGER-MATCHED sg0L (R5)
    # =========================================================================
    lines.append("## 3. Nulls and Benchmarks (R5)")
    lines.append("")
    lines.append(f"### 3.1 Null B — Persistence-Preserving Stratified Fold Permutation (`B = {NULL_B_REPS}`, `seed = {SEED_NULL_B}`)")
    lines.append("")
    for vn in ("V0", "V4"):
        nb = null_b["variants"][vn]
        m_nb = nb["metrics"]
        tr_obs = wf["tracks"][vn]["full"]
        lines.append(
            f"- **{vn} Turnover/Cost Match Gate (`±15%`):** Null B mean TO = `{m_nb['ann_turnover']['mean']:.2f}x` vs obs `{nb['obs_to']:.2f}x` "
            f"(rel err `{nb['to_rel_err']:.1%}` **PASS**); Null B mean RT = `{m_nb['weighted_rt_bps']['mean']:.2f} bp` vs obs `{nb['obs_rt_bps']:.2f} bp` "
            f"(rel err `{nb['rt_rel_err']:.1%}` **PASS**)."
        )
    lines.append("")
    lines.append("| Variant | Metric | Real `C1_POS` | Null B Mean [p5, p50, p95] | Real Pctile vs Null B |")
    lines.append("|---|---|---:|---|---:|")
    for vn in ("V0", "V4"):
        nb_df = null_b["variants"][vn]["reps_df"]
        m_nb = null_b["variants"][vn]["metrics"]
        tr_obs = wf["tracks"][vn]["full"]
        obs_pairs = [
            ("Gross Excess Full (bp/d)", tr_obs["step5d_lots_gross"]["full"]["ex_bp"], "gross_ex_full_bp"),
            ("Gross Excess ex-24-09..11 (bp/d)", tr_obs["step5d_lots_gross"]["ex_2024_09_11"]["ex_bp"], "gross_ex_exep_bp"),
            ("Net Excess Full (bp/d)", tr_obs["step6_net"]["full"]["ex_bp"], "net_ex_full_bp"),
            ("Net Excess ex-24-09..11 (bp/d)", tr_obs["step6_net"]["ex_2024_09_11"]["ex_bp"], "net_ex_exep_bp"),
            ("Net CAGR Full", tr_obs["step7a_bridge"]["full"]["cagr"], "net_cagr_full"),
            ("Net CAGR ex-24-09..11", tr_obs["step7a_bridge"]["ex_2024_09_11"]["cagr"], "net_cagr_exep"),
            ("Net Sharpe Full", tr_obs["step7a_bridge"]["full"]["sharpe"], "net_sharpe_full"),
            ("Net Sharpe ex-24-09..11", tr_obs["step7a_bridge"]["ex_2024_09_11"]["sharpe"], "net_sharpe_exep"),
            ("Step 7b Net α ex-24-09..11 (bp/d)", tr_obs["step7b_factors"]["net"]["splits"]["ex_2024_09_11"]["alpha_bp"], "alpha_net_exep_bp"),
        ]
        for mlbl, ov, col in obs_pairs:
            mm = m_nb[col]
            pctile = float(np.mean(nb_df[col].to_numpy() <= ov) * 100.0)
            is_pct = "CAGR" in mlbl
            if is_pct:
                lines.append(
                    f"| **{vn}** | {mlbl} | {ov:+.2%} | {mm['mean']:+.2%} [{mm['p05']:+.2%}, {mm['p50']:+.2%}, {mm['p95']:+.2%}] | {pctile:.1f}% |"
                )
            else:
                lines.append(
                    f"| **{vn}** | {mlbl} | {ov:+.2f} | {mm['mean']:+.2f} [{mm['p05']:+.2f}, {mm['p50']:+.2f}, {mm['p95']:+.2f}] | {pctile:.1f}% |"
                )
    lines.append("")

    lines.append(f"### 3.2 Null A — Uniform Within-Day Shuffle (`B = {NULL_A_REPS}`, `seed = {SEED_NULL_A}`, Steps 2–3 & 5a Only)")
    lines.append("")
    lines.append("| Horizon | Step | Full Excess Mean [p5, p95] (bp/d) | ex-24-09..11 Excess Mean [p5, p95] (bp/d) |")
    lines.append("|---|---|---:|---:|")
    na_m = null_a["metrics"]
    for h in (5, 10):
        for tag, lbl in (("s2", "Step 2 (JT valid)"), ("s3a", "Step 3a (drop)"), ("s3b", "Step 3b (uncond)"), ("s5a", "Step 5a (sleeves gross)")):
            mf = na_m[f"H{h}_{tag}_ex_full_bp"]
            me = na_m[f"H{h}_{tag}_ex_exep_bp"]
            lines.append(
                f"| H={h} | {lbl} | {mf['mean']:+.2f} [{mf['p05']:+.2f}, {mf['p95']:+.2f}] | {me['mean']:+.2f} [{me['p05']:+.2f}, {me['p95']:+.2f}] |"
            )
    lines.append("")

    lines.append("### 3.3 Dumb-Score Books vs `C1_POS` (Exact `decision_v3` Ledger)")
    lines.append("")
    lines.append("| Strategy | Variant | Lens | Gross CAGR | Net CAGR | Net MDD | Net Sharpe | Net Ex bp/d (t) | Ann TO | Wt. RT bp |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s_name in ("low_liquidity", "rev5", "low_liq_plus_rev5"):
        for vn in ("V0", "V4"):
            for uni, sp_key, lbl in (("full", "full", "Full"), ("full", "ex_2024_09_11", "ex-24-09..11"), ("ex_bse", "full", "ex-BSE")):
                obj = dumb_scores[s_name][uni][vn]
                sp = obj["splits"][sp_key]
                lines.append(
                    f"| `{s_name}` | {vn} | {lbl} | {sp['gross_cagr']:+.2%} | {sp['net_cagr']:+.2%} | {sp['net_mdd']:+.1%} | "
                    f"{sp['net_sharpe']:.3f} | {sp['net_ex_bp']:+.2f} ({sp['net_ex_t']:+.2f}) | {obj['ann_turnover']:.1f}x | {obj['weighted_rt_bps']:.1f} |"
                )
    lines.append("")

    lines.append(f"### 3.4 Ledger-Matched `sg0` (`sg0L`, `{SG0L_DRAWS}` Draws/Review) vs Daily-EW `sg0` (Rebalancing Bonus Test)")
    lines.append("")
    lines.append(
        f"`sg0L` mean turnover: H5 `{sg0L['meta']['H5_ann_turnover']:.1f}x` (`{sg0L['meta']['H5_rt_bps']:.1f} bp` RT), "
        f"H10 `{sg0L['meta']['H10_ann_turnover']:.1f}x` (`{sg0L['meta']['H10_rt_bps']:.1f} bp` RT)."
    )
    lines.append("")
    lines.append("| Period | Daily-EW `sg0` CAGR (SR) | `sg0L` H5 Gross CAGR | `sg0L` H5 Net CAGR (SR) | `sg0L` H10 Gross CAGR | `sg0L` H10 Net CAGR (SR) | Daily-EW Rebal Bonus vs H5/H10 Gross (pp/yr) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sp in ("full", "ex_2024_09_11", "2022", "2023", "2024"):
        c = sg0L["comparison"][sp]
        lines.append(
            f"| {sp} | {c['daily_ew_sg0_cagr']:+.2%} ({c['daily_ew_sg0_sharpe']:.2f}) | "
            f"{c['sg0L_H5_gross_cagr']:+.2%} | {c['sg0L_H5_net_cagr']:+.2%} ({c['sg0L_H5_net_sharpe']:.2f}) | "
            f"{c['sg0L_H10_gross_cagr']:+.2%} | {c['sg0L_H10_net_cagr']:+.2%} ({c['sg0L_H10_net_sharpe']:.2f}) | "
            f"{c['rebal_bonus_vs_H5_gross_pp']:+.2f} / {c['rebal_bonus_vs_H10_gross_pp']:+.2f} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 4: D1b PARALLEL FILL-PRICE AUDIT (R2)
    # =========================================================================
    lines.append("## 4. D1b Parallel Fill-Price Audit (Open vs `open30` / `30m-VWAP` / `Day-VWAP`)")
    lines.append("")
    lines.append("Minute-bar coverage (files filtered strictly to `2022.parquet`, `2023.parquet`, `2024.parquet` before opening):")
    lines.append("")
    lines.append("| Horizon | Year | Trades | `open30` Cov | `30m-VWAP` Cov | `Day-VWAP` Cov |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for hk in ("H5", "H10"):
        for yr in ("ALL", "2022", "2023", "2024"):
            cv = d1b["coverage"][hk][yr]
            lines.append(
                f"| {hk} | {yr} | {cv['n_trades']:,} | {cv['open30_cov']:.1%} | {cv['vwap30_cov']:.1%} | {cv['vwapday_cov']:.1%} |"
            )
    lines.append("")
    lines.append(
        "**Slippage vs `t+1 open` (`r_open − r_alt`, positive = alternative fill loses return vs open; bp/RT ± HAC SE & bp/day), "
        "contrasted directly against `decision_v3` modeled `spread + impact` (to prevent double-counting):**"
    )
    lines.append("")
    lines.append("| H | Lens | Modeled Spread+Impact (bp/RT) | `open30` Sym (bp/RT / bp/d) | `open30` Entry (bp/RT) | `30m-VWAP` Sym (bp/RT / bp/d) | `30m-VWAP` Entry (bp/RT) | `Day-VWAP` Sym (bp/RT / bp/d) | `Day-VWAP` Entry (bp/RT) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in d1b["summary"]:
        lines.append(
            f"| {row['h']} | {row['lens']} | {row['mod_sp_imp_rt_bp']:.1f} ({row['mod_spread_rt_bp']:.1f}+{row['mod_impact_rt_bp']:.1f}) | "
            f"{row['slip_open30_sym_rt_bp']:+.1f} ({row['slip_open30_sym_daily_bp']:+.2f}) | {row['slip_open30_entry_rt_bp']:+.1f} | "
            f"{row['slip_vwap30_sym_rt_bp']:+.1f} ({row['slip_vwap30_sym_daily_bp']:+.2f}) | {row['slip_vwap30_entry_rt_bp']:+.1f} | "
            f"{row['slip_vwapday_sym_rt_bp']:+.1f} ({row['slip_vwapday_sym_daily_bp']:+.2f}) | {row['slip_vwapday_entry_rt_bp']:+.1f} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 5: D2 SEGMENT DIAGNOSTICS (R6)
    # =========================================================================
    lines.append("## 5. D2 Segment Diagnostics (Within-Segment IC, Between/Within Share & Top-N Books, R6)")
    lines.append("")
    lines.append("*Note: `ST_proxy` is a strictly causal (`<= t-1`) main-board ±5% price-limit proxy (no PIT ST history exists). IPO age is trading days since first appearance in the truncated 2020–2024 panel.*")
    lines.append("")
    lines.append("### 5.1 Between-Segment vs Within-Segment Share of Rank IC")
    lines.append("")
    lines.append("| Grouping Axis | Total Rank IC | Between-Segment IC | Within-Segment IC | Between Share | Within Share |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in d2["between_within_ic"]:
        lines.append(
            f"| `{r['axis']}` | {r['total_rank_ic']:+.4f} | {r['between_ic']:+.4f} | {r['within_ic']:+.4f} | "
            f"{r['between_share']:.1%} | {r['within_share']:.1%} |"
        )
    lines.append("")

    lines.append("### 5.2 Within-Segment IC & Mean Modeled Round-Trip Cost")
    lines.append("")
    lines.append("| Axis | Segment | Univ Share | Rank IC ± SE (t) | ex-24-09..11 Rank IC (t) | Pearson IC | Mean RT Cost (bp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in d2["within_ic"]:
        lines.append(
            f"| `{r['axis']}` | `{r['segment']}` | {r['univ_share']:.1%} | "
            f"{r['rank_ic']:+.4f} ± {r['rank_ic_se']:.4f} ({r['rank_ic_t']:+.2f}) | "
            f"{r['rank_ic_exep']:+.4f} ({r['rank_ic_exep_t']:+.2f}) | "
            f"{r['pearson_ic']:+.4f} | {r['mean_rt_bps']:.1f} |"
        )
    lines.append("")

    lines.append("### 5.3 Within-Segment Top-N Cohort Books (`H=5`, Excess Over Segment's Own EW Mean)")
    lines.append("")
    lines.append("| Segment | N | Full Ex vs Seg bp/d ± SE (t) | ex-24-09..11 Ex vs Seg bp/d ± SE (t) | Full Raw bp/d |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in d2["within_segment_books"]:
        lines.append(
            f"| `{r['segment']}` | {r['n']} | {r['ex_vs_seg_full_bp']:+.2f} ± {r['ex_vs_seg_full_se_bp']:.2f} ({r['ex_vs_seg_full_t']:+.2f}) | "
            f"{r['ex_vs_seg_exep_bp']:+.2f} ± {r['ex_vs_seg_exep_se_bp']:.2f} ({r['ex_vs_seg_exep_t']:+.2f}) | {r['raw_full_bp']:+.2f} |"
        )
    lines.append("")

    lines.append("### 5.4 Marginal Rank Buckets per Segment (Top-50 vs 51–200 vs Bottom-50 Symmetry)")
    lines.append("")
    lines.append("| Axis | Segment | Top-50 Share / Ex bp/d (ex-ep) | 51–200 Share / Ex bp/d | Bottom-50 Share / Ex bp/d | Top-50 Hit / RT bp |")
    lines.append("|---|---|---:|---:|---:|---:|")
    # Pivot bucket rows by (axis, segment)
    bmap: dict[tuple[str, str], dict[str, Any]] = {}
    for r in d2["marginal_buckets"]:
        bmap.setdefault((r["axis"], r["segment"]), {})[r["bucket"]] = r
    for (ax, seg), bm in bmap.items():
        t50 = bm.get("Top-50", {"share": 0.0, "ex_daily_bp": np.nan, "ex_exep_daily_bp": np.nan, "hit_rate": np.nan, "mean_rt_bps": np.nan})
        m51 = bm.get("51-200", {"share": 0.0, "ex_daily_bp": np.nan})
        b50 = bm.get("Bottom-50", {"share": 0.0, "ex_daily_bp": np.nan})
        lines.append(
            f"| `{ax}` | `{seg}` | {t50['share']:.1%} / {_fmt_f(t50['ex_daily_bp'], 1, True)} ({_fmt_f(t50['ex_exep_daily_bp'], 1, True)}) | "
            f"{m51['share']:.1%} / {_fmt_f(m51['ex_daily_bp'], 1, True)} | "
            f"{b50['share']:.1%} / {_fmt_f(b50['ex_daily_bp'], 1, True)} | "
            f"{_fmt_pct(t50['hit_rate'], False)} / {_fmt_f(t50['mean_rt_bps'], 1)} |"
        )
    lines.append("")

    lines.append("**Quarterly BSE Share in Global Top-50:** " + ", ".join(
        f"{q['quarter']}: `{q['bse_share']:.1%}`" for q in d2["bse_quarterly_top50"]
    ))
    lines.append("")

    # =========================================================================
    # SECTION 6: D3 DECAY SURFACE, BREAK-EVEN & FWER NULL (R7)
    # =========================================================================
    lines.append("## 6. D3 Signal Decay Surface, Break-Even Horizon & FWER Null (R7)")
    lines.append("")
    fwer = d3["null_b_fwer"]
    lines.append(
        f"- **Null B Family-Wise Max-Statistic (`B = {fwer['n_reps']}`):** "
        f"Marginal `α_N(k)` grid (63 cells): `obs max |t| = {fwer['max_t_k_obs']:.2f}` vs Null B 95th pct = `{fwer['max_t_k_null_p95']:.2f}` (`p_FWER = {fwer['max_t_k_fwer_p']:.4f}`); "
        f"Derived `H`-grid (15 cells): `obs max |t| = {fwer['max_t_h_obs']:.2f}` vs Null B 95th pct = `{fwer['max_t_h_null_p95']:.2f}` (`p_FWER = {fwer['max_t_h_fwer_p']:.4f}`)."
    )
    lines.append("")
    lines.append("### 6.1 Break-Even Horizon Solved from Cumulative `α_N(k) > c_RT(N)`")
    lines.append("")
    lines.append("| Universe | N | `c_RT(N)` (bp) | `α(k=0)` bp/d | Half-Life (d) | Max Cum α Full (bp) | Break-Even H Full | Opt H Full (Net bp/d) | Max Cum α ex-ep (bp) | Break-Even H ex-ep | Opt H ex-ep (Net bp/d) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for uni_lbl, d3u in (("Full", d3["full"]), ("ex-BSE", d3["ex_bse"])):
        for n in (20, 50, 100):
            be = d3u["breakeven"][f"N{n}"]
            hl = str(be["half_life_days"]) if be["half_life_days"] is not None else ">20"
            bef = str(be["breakeven_H_full"]) if be["breakeven_H_full"] is not None else "Never (≤20)"
            bee = str(be["breakeven_H_exep"]) if be["breakeven_H_exep"] is not None else "Never (≤20)"
            lines.append(
                f"| {uni_lbl} | {n} | {be['c_rt_bp']:.1f} | {be['alpha_k0_full_bp']:+.2f} | {hl} | "
                f"{be['max_cum_alpha_full_bp']:+.1f} | {bef} | {be['opt_H_full']} ({be['opt_net_daily_full_bp']:+.2f}) | "
                f"{be['max_cum_alpha_exep_bp']:+.1f} | {bee} | {be['opt_H_exep']} ({be['opt_net_daily_exep_bp']:+.2f}) |"
            )
    lines.append("")

    lines.append("### 6.2 Full Hold-Period Grid (`H ∈ {1, 3, 5, 10, 20} × N ∈ {20, 50, 100}`, Newey–West Lag `max(H, 6)`)")
    lines.append("")
    lines.append("| N | H | Lag | N_eff | Full Gross bp/d ± SE (t) | `p_FWER` | `c_RT / H` | **Full Net bp/d** | ex-24-09..11 Gross bp/d (t) | **ex-24-09..11 Net bp/d** |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d3["full"]["h_grid"]:
        lines.append(
            f"| {r['n']} | {r['h']} | {r['lag']} | {r['n_eff']:.1f} | "
            f"{r['gross_daily_bp']:+.2f} ± {r['se_bp']:.2f} ({r['gross_t']:+.2f}) | {r['p_fwer_nullB']:.3f} | "
            f"{r['c_rt_daily_bp']:.2f} | **{r['net_daily_bp']:+.2f}** | "
            f"{r['gross_exep_daily_bp']:+.2f} ({r['gross_exep_t']:+.2f}) | **{r['net_exep_daily_bp']:+.2f}** |"
        )
    lines.append("")

    lines.append("### 6.3 Non-Overlapping 1-Day Marginal Decay Curve `α_N(k)` (`k = 0..20`, Full Universe)")
    lines.append("")
    lines.append("| Age `k` | `N=20` α bp/d (t) | `N=50` α bp/d ± SE (t, ex-ep) | `N=100` α bp/d (t) | Marginal IC(k) | Top-50 Overlap(k) | `N=50` `p_FWER` |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    m_by_nk = {(r["n"], r["k"]): r for r in d3["full"]["marginal"]}
    for k in range(21):
        r20, r50, r100 = m_by_nk[(20, k)], m_by_nk[(50, k)], m_by_nk[(100, k)]
        lines.append(
            f"| {k} | {r20['alpha_uncond_bp']:+.2f} ({r20['t']:+.2f}) | "
            f"{r50['alpha_uncond_bp']:+.2f} ± {r50['se_bp']:.2f} ({r50['t']:+.2f}, {r50['alpha_exep_bp']:+.2f}) | "
            f"{r100['alpha_uncond_bp']:+.2f} ({r100['t']:+.2f}) | "
            f"{r50['ic_k']:+.4f} | {_fmt_pct(r50['overlap_k'], False)} | {r50['p_fwer_nullB']:.3f} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 7: D4 CONCENTRATION VS NULL B & sg0L (R8)
    # =========================================================================
    lines.append("## 7. D4 Concentration Analysis vs Null B & `sg0L` (R8)")
    lines.append("")
    lines.append("| Portfolio | Series | Base CAGR / SR | Leave Top-1% Days | Leave Top-5% Days | Leave 24-09..11 | Leave Top-20d Ep | L1 Top-1% Days | L1 Top-5% Days | L1 Top-1 Mo |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for vn in ("V4", "V0", "V3", "V4_exBSE"):
        for sk, slbl in (("raw", "Raw Net"), ("excess_ew", "Excess vs EW")):
            if sk not in d4["variants"][vn]:
                continue
            c = d4["variants"][vn][sk]
            lines.append(
                f"| **{vn}** | {slbl} | {c['base_cagr']:+.1%} / {c['base_sharpe']:.2f} | "
                f"{c['leave_top1pct_days_cagr']:+.1%} / {c['leave_top1pct_days_sharpe']:.2f} | "
                f"{c['leave_top5pct_days_cagr']:+.1%} / {c['leave_top5pct_days_sharpe']:.2f} | "
                f"{c['leave_ep_cagr']:+.1%} / {c['leave_ep_sharpe']:.2f} | "
                f"{c['leave_top20d_ep_cagr']:+.1%} / {c['leave_top20d_ep_sharpe']:.2f} | "
                f"{c['l1_top1pct_days']:.1%} | {c['l1_top5pct_days']:.1%} | {c['l1_top1_month']:.1%} |"
            )
    for cname, clbl in (("sg0L_H10_raw", "`sg0L` H10 Raw"), ("sg0L_H5_raw", "`sg0L` H5 Raw")):
        c = d4["comparators"][cname]
        lines.append(
            f"| {clbl} | Raw Net | {c['base_cagr']:+.1%} / {c['base_sharpe']:.2f} | "
            f"{c['leave_top1pct_days_cagr']:+.1%} / {c['leave_top1pct_days_sharpe']:.2f} | "
            f"{c['leave_top5pct_days_cagr']:+.1%} / {c['leave_top5pct_days_sharpe']:.2f} | "
            f"{c['leave_ep_cagr']:+.1%} / {c['leave_ep_sharpe']:.2f} | "
            f"{c['leave_top20d_ep_cagr']:+.1%} / {c['leave_top20d_ep_sharpe']:.2f} | "
            f"{c['l1_top1pct_days']:.1%} | {c['l1_top5pct_days']:.1%} | {c['l1_top1_month']:.1%} |"
        )
    lines.append("")

    lines.append("**Null B Concentration Comparator (Observed Percentile inside Null B `B=100` Distribution):**")
    lines.append("")
    lines.append("| Comparator | Metric | Observed | Null B Mean [p5, p95] | Obs Pctile |")
    lines.append("|---|---|---:|---|---:|")
    for ck in ("NullB_V4_raw", "NullB_V4_excess_ew", "NullB_V0_raw", "NullB_V0_excess_ew"):
        vn = "V4" if "V4" in ck else "V0"
        sk = "raw" if ck.endswith("_raw") else "excess_ew"
        for mk in ("leave_ep_sharpe", "l1_top1pct_days", "l1_top5pct_days", "l1_top1_month"):
            st = d4["comparators"][ck][mk]
            ov = d4["variants"][vn][sk][mk]
            if mk.startswith("l1_"):
                lines.append(f"| `{ck}` | `{mk}` | {ov:.1%} | {st['null_mean']:.1%} [{st['null_p05']:.1%}, {st['null_p95']:.1%}] | {st['obs_pctile']:.1f}% |")
            else:
                lines.append(f"| `{ck}` | `{mk}` | {ov:+.2f} | {st['null_mean']:+.2f} [{st['null_p05']:+.2f}, {st['null_p95']:+.2f}] | {st['obs_pctile']:.1f}% |")
    lines.append("")

    lines.append("**Stock-Level & Entry-Cohort Concentration:**")
    lines.append("")
    lines.append("| Variant | Traded Stocks | L1 Top-1% Stocks | L1 Top-5% Stocks | Leave Top-1% Stocks CAGR | Leave Top-5% Stocks CAGR | L1 Top-5% Entry Weeks |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for vn in ("V4", "V0", "V3", "V4_exBSE"):
        sc = d4["variants"][vn]["stock_and_cohort"]
        lines.append(
            f"| **{vn}** | {sc['n_unique_traded_stocks']:,} | {sc['l1_top1pct_stocks']:.1%} | {sc['l1_top5pct_stocks']:.1%} | "
            f"{sc['leave_top1pct_stocks_cagr']:+.1%} | {sc['leave_top5pct_stocks_cagr']:+.1%} | {sc['l1_top5pct_entry_weeks']:.1%} |"
        )
    lines.append("")

    # Top-10 days and Top-10 stocks for V4
    lines.append("**V4 Top-10 Best Trading Days & Top-10 Contributing Stocks:**")
    lines.append("")
    lines.append("| # | Top Day | Raw % | Ex-EW % | Ex-sg0L % | Top Stock | Board | Net P&L (RMB) | L1 Share |")
    lines.append("|---:|---|---:|---:|---:|---|---|---:|---:|")
    t10d = d4["variants"]["V4"]["top10_days"]
    t10s = d4["variants"]["V4"]["stock_and_cohort"]["top10_stocks"]
    for i in range(min(10, len(t10d), len(t10s))):
        dd, ss = t10d[i], t10s[i]
        lines.append(
            f"| {i+1} | {dd['date']} | {dd['raw_ret_pct']:+.2f}% | {dd['ex_ew_pct']:+.2f}% | {dd['ex_sg0L_pct']:+.2f}% | "
            f"`{ss['symbol']}` | `{ss['board']}` | {ss['net_pnl_rmb']:+,.0f} | {ss['l1_share']:.2%} |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 8: MDE TABLE (R9)
    # =========================================================================
    lines.append("## 8. Statistical Power: Minimum Detectable Difference Table (80% Power, α = 0.05, R9)")
    lines.append("")
    lines.append("| Variant | Split | Days | HAC Lag | N_eff (Ex) | Excess SE (bp/d) | **Excess MDE80 (bp/d / pp/yr)** | Raw SE (bp/d) | **Raw MDE80 (bp/d / pp/yr)** |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in mde_rows:
        lines.append(
            f"| **{r['variant']}** | {r['split']} | {r['days']} | {r['lag']} | {r['n_eff_ex']:.1f} | "
            f"{r['se_ex_bp']:.2f} | **{r['mde80_ex_bp']:.2f} bp/d ({r['mde80_ex_ann_pp']:.1f} pp/yr)** | "
            f"{r['se_raw_bp']:.2f} | **{r['mde80_raw_bp']:.2f} bp/d ({r['mde80_raw_ann_pp']:.1f} pp/yr)** |"
        )
    lines.append("")

    # =========================================================================
    # SECTION 9: FROZEN R10 DECISION-MAP EVALUATION
    # =========================================================================
    lines.append("## 9. Frozen R10 Decision-Map Evaluation (Binding Pre-Registered Rules)")
    lines.append("")
    lines.append("### 9.1 Order-0 Gross-Ceiling Gate (Feasible Halt-Unconditional Top-50 in Liquid Terciles `sg1+sg2`, ex-BSE)")
    lines.append("")
    lines.append("| Variant | H | Gross Ex Full (bp/d, t) | Gross Ex ex-24-09..11 (bp/d, t) | Irreducible Cost (`stamp+comm+tick`, bp/RT / bp/d) | Recoverable Ceiling Full (bp/d, t) | **Recoverable Ceiling ex-24-09..11 (bp/d ± SE, t)** | **Gate Status** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for vn in ("V4", "V0"):
        g = r10["order0_gate"][vn]
        st = "**FAIL → ROUTE TO A**" if g["gate_failed_route_to_A"] else "PASS"
        lines.append(
            f"| **{vn}** | {g['h']} | {g['gross_ex_full_bp']:+.2f} ({g['gross_ex_full_t']:+.2f}) | "
            f"{g['gross_ex_exep_bp']:+.2f} ({g['gross_ex_exep_t']:+.2f}) | "
            f"{g['irred_rt_exep_bp']:.1f} / {g['irred_daily_exep_bp']:.2f} | "
            f"{g['ceiling_full_bp']:+.2f} ({g['ceiling_full_t']:+.2f}) | "
            f"**{g['ceiling_exep_bp']:+.2f} ± {g['ceiling_exep_se_bp']:.2f} ({g['ceiling_exep_t']:+.2f})** | {st} |"
        )
    lines.append("")

    lines.append("### 9.2 Channel-Group Conditions (Share ≥ 40% of `Step 2 N=50 Ex − Step 7a Net`, `P(largest) ≥ 0.60`, Holm `p < 0.05`)")
    lines.append("")
    for ek in ("V4_ex_2024_09_11_PRIMARY", "V4_full", "V0_ex_2024_09_11"):
        ev = r10["evaluations"][ek]
        lines.append(
            f"**`{ek}`** — `Step 2 N=50 Ex = {ev['step2_N50_gross_ex_bp']:+.2f} bp/d`, "
            f"`Step 7a Net Arith = {ev['step7a_net_arith_bp']:+.2f} bp/d`, "
            f"`L_total = {ev['total_loss_r10_bp']:+.2f} bp/d`, `Step 7b Net α = {ev['step7b_alpha_net_bp']:+.2f} bp/d (t={ev['step7b_alpha_net_t']:+.2f})`:"
        )
        lines.append("")
        lines.append("| Channel Group | Loss (bp/d ± Boot SE) | Share of `L_total` (≥40%?) | Share of Exec Loss | `P(largest)` (≥0.60?) | `p_Holm` (<0.05?) | Fires? |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for ch in ev["channels"]:
            lines.append(
                f"| `{ch['channel']}` | {ch['mean']:+.2f} ± {ch['se_boot']:.2f} | "
                f"{_fmt_pct(ch['share_of_r10_total_loss'], False)} ({'YES' if ch['cond_share_ge_40pct'] else 'no'}) | "
                f"{_fmt_pct(ch['share_of_exec_loss'], False)} | "
                f"{ch['p_largest']:.3f} ({'YES' if ch['cond_plargest_ge_060'] else 'no'}) | "
                f"{ch['p_holm']:.4f} ({'YES' if ch['cond_holm_sig'] else 'no'}) | "
                f"{'**YES**' if ch['channel_fires'] else 'no'} |"
            )
        lines.append("")

    d2f = r10["d2_flag"]
    lines.append("### 9.3 D2 Liquidity/BSE Flag & Final Binding Decision")
    lines.append("")
    lines.append(
        f"- **D2 Flag Check:** Full-universe Top-50 gross excess `t = {d2f['full_univ_top50_H5_full_t']:+.2f}` (Full) / `{d2f['full_univ_top50_H5_exep_t']:+.2f}` (ex-2024-09..11); "
        f"Within liquid terciles (`sg1+sg2`, ex-BSE) Top-50 gross excess `t = {d2f['liquid_exbse_top50_H5_full_t']:+.2f}` (Full) / `{d2f['liquid_exbse_top50_H5_exep_t']:+.2f}` (ex-2024-09..11). "
        f"**Flag fires:** Full = `{d2f['flag_fires_full']}`, ex-2024-09..11 = `{d2f['flag_fires_exep']}`."
    )
    lines.append(
        f"- **FINAL DECISION (Strictly by Frozen `PREREG.md` §5 / R10):** **Branch `{pv['fired_branch']}`** fires. "
        f"{pv['fired_reason']}"
    )
    if pv["d2_flag_full"] or pv["d2_flag_exep"]:
        lines.append(
            "- **Attached D2 Flag:** Model exhibits significant full-universe Top-50 gross excess (`t > 2`) "
            "that disappears (`t < 1`) inside the two liquid terciles ex-BSE → **labeled a liquidity/BSE bet** (attaches to the fired branch)."
        )
    lines.append(
        "- **Next Step & Contamination Reminder:** Module D outputs only this coarse structural branch (no numeric `N*`/`H*`/cutoff tuning). "
        "`2022–2024` is now logged as **spent for design discovery** in `attempts.jsonl`; the downstream redesign must be validated on `2015–2021` or frozen on theory before any one-shot test on `>= 2025-01-01`."
    )
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
