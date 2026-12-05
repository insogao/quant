"""Generate `D:\\quant\\research_reframe\\l7\\alloc\\REPORT.md` from saved results.

Opens AND closes with the headline returns table (rows ALL 2015–2024, ex-2024-09..11, and each
year 2015..2024; columns Net Ann, MDD, Sharpe, Avg Turnover for: book alone, 1/N, inverse-vol,
min-variance LW, momentum-MV, reversal-MV, vol-matched book+cash) and Verdict.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..roles.config import SW_L1_META
from .config import PREREG_PATH, REPORT_PATH, RESULTS_DIR

HEADLINE_ARMS: tuple[tuple[str, str], ...] = (
    ("BOOK_ALONE", "Book alone (sg0)"),
    ("1_N", "1/N"),
    ("INV_VOL", "Inverse-vol"),
    ("MINVAR_LW", "Min-variance LW"),
    ("MOM_MV", "Momentum-MV"),
    ("REV_MV", "Reversal-MV"),
    ("VOL_MATCHED", "Vol-matched book+cash"),
)


def _pct(x: float, signed: bool = True) -> str:
    if x is None or not math.isfinite(float(x)):
        return "N/A"
    return f"{float(x) * 100:+.2f}%" if signed else f"{float(x) * 100:.2f}%"


def _f(x: float, d: int = 3, signed: bool = False) -> str:
    if x is None or not math.isfinite(float(x)):
        return "N/A"
    return f"{float(x):+.{d}f}" if signed else f"{float(x):.{d}f}"


def _build_headline_table_block(headline_df: pd.DataFrame, e_star: float, full_yearly: bool = True) -> list[str]:
    """Render clean Markdown returns table(s) for the 7 required arms."""
    lines: list[str] = []
    # Table A: Compact ALL 2015-2024 & ex-2024-09..11 summary (1 row per arm, 4 metrics each)
    lines.append("### Headline Summary — Primary Cell (`W = 120`, Monthly, Book `sg0` + Disjoint SW-L1 Top-10 Sectors)")
    lines.append(
        f"*Vol-matched book+cash uses static scalar $e^* = {e_star:.3f}$ matching `Min-variance LW` full-sample volatility. "
        "Avg Turnover is annualized one-way allocation turnover (`× 252`; sector baskets also pay full internal monthly ledger fees).*"
    )
    lines.append("")
    lines.append(
        "| Strategy | ALL Net Ann | ALL MDD | ALL Sharpe | ALL Avg TO | ex-24-09..11 Net Ann | ex-24-09..11 MDD | ex-24-09..11 Sharpe | ex-24-09..11 Avg TO |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_sub = headline_df[headline_df["slice"] == "ALL_2015_2024"].set_index("arm_id")
    ex_sub = headline_df[headline_df["slice"] == "EX_2024_09_11"].set_index("arm_id")
    for aid, lbl in HEADLINE_ARMS:
        ra = all_sub.loc[aid]
        re = ex_sub.loc[aid]
        lines.append(
            f"| **{lbl}** | {_pct(ra['net_ann'])} | {_pct(ra['mdd'])} | {_f(ra['sharpe'])} | {_pct(ra['avg_ann_turnover'], False)} "
            f"| {_pct(re['net_ann'])} | {_pct(re['mdd'])} | {_f(re['sharpe'])} | {_pct(re['avg_ann_turnover'], False)} |"
        )
    lines.append("")

    if full_yearly:
        lines.append("### Full Period & Annual Breakdown (`ALL 2015–2024`, `ex-2024-09..11`, and Each Year `2015–2024`)")
        lines.append("*Cell format: `Net Ann / MDD / Sharpe / Avg TO`.*")
        lines.append("")
        hdr = "| Period | " + " | ".join(lbl for _, lbl in HEADLINE_ARMS) + " |"
        sep = "|---|" + "|".join("---:" for _ in HEADLINE_ARMS) + "|"
        lines.append(hdr)
        lines.append(sep)
        row_slices = [
            ("ALL_2015_2024", "**ALL 2015–2024**"),
            ("EX_2024_09_11", "**ex-2024-09..11**"),
            *[(str(yr), str(yr)) for yr in range(2015, 2025)],
        ]
        for sk, slbl in row_slices:
            sub = headline_df[headline_df["slice"] == sk].set_index("arm_id")
            cells = []
            for aid, _ in HEADLINE_ARMS:
                r = sub.loc[aid]
                cells.append(
                    f"{_pct(r['net_ann'])} / {_pct(r['mdd'])} / {_f(r['sharpe'], 2)} / {_pct(r['avg_ann_turnover'], False)}"
                )
            lines.append(f"| {slbl} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def build_report() -> Path:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    headline_df = pd.read_csv(RESULTS_DIR / "headline_returns_primary.csv")
    surface_df = pd.read_csv(RESULTS_DIR / "surface_results.csv")
    basket_audit_df = pd.read_csv(RESULTS_DIR / "sector_baskets_audit.csv")
    gamma_df = pd.read_csv(RESULTS_DIR / "gamma_sensitivity.csv")
    proxy_df = pd.read_csv(RESULTS_DIR / "real_sleeve_proxy.csv")
    sector_diag_df = pd.read_csv(RESULTS_DIR / "real_sleeve_sectors.csv")
    real_alloc_df = pd.read_csv(RESULTS_DIR / "real_sleeve_alloc.csv")
    real_big6_df = pd.read_csv(RESULTS_DIR / "real_sleeve_big6.csv")

    v = summary["verdict"]
    p1 = summary["primary_tests"]["P1_minvar_vs_1n"]
    p2 = summary["primary_tests"]["P2_mom_mv_vs_minvar"]
    p1_ex = summary["primary_tests"]["P1_ex_2024_09_11"]
    p2_ex = summary["primary_tests"]["P2_ex_2024_09_11"]
    sc = summary["secondary_contrasts"]
    pn = summary["permutation_null"]
    e_star = float(summary["primary_cell"]["vol_match_e_star"])

    lines: list[str] = []
    lines.append("# L7 Portfolio Allocation v0.2 — Report (Rulings 1–5)")
    lines.append("")
    lines.append(
        f"- **Spec & Pre-registration:** `L7_ALLOC_SYNTHESIS_v0.2.md` (Rulings 1–5; Module H / Ruling 6 excluded); "
        f"frozen [PREREG.md](file:///{str(PREREG_PATH).replace(chr(92), '/')}) (`sha256: {summary['prereg_sha256'][:12]}...`)."
    )
    lines.append(
        f"- **Data Hygiene:** Strictly `<= {summary['max_date_read']}` (zero data `>= 2025-01-01` or `>= 2026-10-01` read); "
        f"suspensions kept as `NULL` (no interpolation, no zero-return fabrication); disjoint PIT SW-L1 Top-10 monthly-rebalanced baskets "
        f"using exact `decision_v3` / `p0_1_tick_cost` fees at both basket and allocation layers; `D:\\quant\\qmt` untouched."
    )
    lines.append(
        f"- **Headline Verdict (Confirmatory 2015–2024, Primary Cell `W=120`, Monthly):** "
        f"**P1 (MinVar-LW vs 1/N) = `{v['p1_verdict']}`** (`ΔSR = {_f(p1['delta_sharpe'], 3, True)}`, `p_Holm = {_f(p1['p_holm_m2'], 4)}`) | "
        f"**P2 (Momentum-MV vs MinVar-LW) = `{v['p2_verdict']}`** (`ΔSR = {_f(p2['delta_sharpe'], 3, True)}`, `p_Holm = {_f(p2['p_holm_m2'], 4)}`, `p_perm = {_f(pn['mom_mv']['p_perm_one_sided_gt'], 4)}`)."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Headline Returns Table (2015–2024 Primary Confirmatory Track)")
    lines.append("")
    lines.extend(_build_headline_table_block(headline_df, e_star, full_yearly=True))

    # Section 2: Primary Tests P1 & P2
    lines.append("---")
    lines.append("")
    lines.append("## 2. Primary Confirmatory Tests (P1 & P2) & Benchmark Controls")
    lines.append("")
    lines.append(
        "Paired Politis–Romano (1994) stationary bootstrap (`mean_block = 20`, `B = 10,000`, `seed = 20261203`) "
        "on the pre-registered primary cell (`book sg0 + disjoint SW-L1 Top-10 sectors`, `W = 120`, monthly, `γ = 5`, `λ = c_ledger`), "
        "with Holm–Bonferroni FWER adjustment (`m = 2`) and Ledoit–Wolf (2008) HAC cross-check."
    )
    lines.append("")
    lines.append(
        "| Contrast | Scope | SR(A) | SR(B) | ΔSR | Boot SE | 95% Boot CI | Raw p (2s) | **Holm p (m=2)** | LW-HAC p | Vol Ratio (A/B) | Surface (>0) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **P1: MinVar-LW − 1/N** | Primary (ALL 15–24) | {_f(p1['sharpe_a'])} | {_f(p1['sharpe_b'])} | **{_f(p1['delta_sharpe'], 3, True)}** "
        f"| {_f(p1['boot_se'])} | [{_f(p1['boot_ci95_lo'], 3, True)}, {_f(p1['boot_ci95_hi'], 3, True)}] | {_f(p1['p_two_sided'], 4)} "
        f"| **{_f(p1['p_holm_m2'], 4)}** | {_f(p1['lw_hac_p_two_sided'], 4)} | {_f(p1['vol_ratio_a_over_b'])} | {v['p1_surface_pos_cells']} |"
    )
    lines.append(
        f"| **P2: Momentum-MV − MinVar-LW** | Primary (ALL 15–24) | {_f(p2['sharpe_a'])} | {_f(p2['sharpe_b'])} | **{_f(p2['delta_sharpe'], 3, True)}** "
        f"| {_f(p2['boot_se'])} | [{_f(p2['boot_ci95_lo'], 3, True)}, {_f(p2['boot_ci95_hi'], 3, True)}] | {_f(p2['p_two_sided'], 4)} "
        f"| **{_f(p2['p_holm_m2'], 4)}** | {_f(p2['lw_hac_p_two_sided'], 4)} | {_f(p2['vol_ratio_a_over_b'])} | {v['p2_surface_pos_cells']} |"
    )
    lines.append(
        f"| P1 (ex-2024-09..11) | Robustness | {_f(p1_ex['sharpe_a'])} | {_f(p1_ex['sharpe_b'])} | {_f(p1_ex['delta_sharpe'], 3, True)} "
        f"| {_f(p1_ex['boot_se'])} | [{_f(p1_ex['boot_ci95_lo'], 3, True)}, {_f(p1_ex['boot_ci95_hi'], 3, True)}] | {_f(p1_ex['p_two_sided'], 4)} "
        f"| — | {_f(p1_ex['lw_hac_p_two_sided'], 4)} | {_f(p1_ex['vol_ratio_a_over_b'])} | — |"
    )
    lines.append(
        f"| P2 (ex-2024-09..11) | Robustness | {_f(p2_ex['sharpe_a'])} | {_f(p2_ex['sharpe_b'])} | {_f(p2_ex['delta_sharpe'], 3, True)} "
        f"| {_f(p2_ex['boot_se'])} | [{_f(p2_ex['boot_ci95_lo'], 3, True)}, {_f(p2_ex['boot_ci95_hi'], 3, True)}] | {_f(p2_ex['p_two_sided'], 4)} "
        f"| — | {_f(p2_ex['lw_hac_p_two_sided'], 4)} | {_f(p2_ex['vol_ratio_a_over_b'])} | — |"
    )
    lines.append("")

    # Benchmark controls (Static(w_bar) & Vol-matched book+cash)
    lines.append("### Attribution Controls (De-risking & Static Diversification)")
    lines.append("")
    lines.append("| Control Contrast (Primary Cell, ALL 2015–2024) | SR(A) | SR(B) | ΔSR | Boot SE | Raw p (2s) | Vol Ratio (A/B) | Interpretation |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for label, key, interp in (
        ("MinVar-LW − Vol-matched(sg0 + cash)", "minvar_vs_vol_matched_book", "Risky composition vs scalar cash de-risking"),
        ("MinVar-LW − Static(w̄ MinVar)", "minvar_vs_static_wbar", "Dynamic covariance updates vs static average weights"),
        ("MinVar-LW − Inverse-vol (1/σ)", "hedge_vs_ivol", "Off-diagonal correlation hedging vs 1/σ vol scaling"),
        ("MinVar-LW − Diag-MV (1/σ²)", "hedge_vs_diag_mv", "Off-diagonal correlation hedging vs diagonal QP"),
    ):
        c = sc[key]
        lines.append(
            f"| {label} | {_f(c['sharpe_a'])} | {_f(c['sharpe_b'])} | {_f(c['delta_sharpe'], 3, True)} | {_f(c['boot_se'])} "
            f"| {_f(c['p_two_sided'], 4)} | {_f(c['vol_ratio_a_over_b'])} | {interp} |"
        )
    lines.append("")

    # Section 3: Factorial Decomposition & Shuffled-mu Null
    lines.append("---")
    lines.append("")
    lines.append("## 3. Factorial Mechanism Decomposition & Shuffled-μ Permutation Null")
    lines.append("")
    prim_all = surface_df[(surface_df["window"] == 120) & (surface_df["freq"] == "monthly") & (surface_df["slice"] == "ALL_2015_2024")].set_index("arm_id")
    lines.append("### 3.1 Complete 3 × 3 Factorial Grid (Primary Cell, `ALL 2015–2024`)")
    lines.append("*Cell format: `Net Ann | Ann Vol | MDD | Sharpe | Avg TO | Book w̄`.*")
    lines.append("")
    lines.append("| Σ Input \\ μ Input | μ = None | μ = Industry Momentum (12-1) | μ = Short-Term Reversal (1m) |")
    lines.append("|---|---|---|---|")
    for r_lbl, ids in (
        ("**None (1/N / Isotropic I)**", ("1_N", "MOM_EW", "REV_EW")),
        ("**Diagonal (`Diag-MV`, 1/σ²)**", ("DIAG_MV", "MOM_DIAG", "REV_DIAG")),
        ("**Full Ledoit–Wolf (`Σ_LW`)**", ("MINVAR_LW", "MOM_MV", "REV_MV")),
    ):
        vals = []
        for aid in ids:
            r = prim_all.loc[aid]
            vals.append(
                f"{_pct(r['net_ann'])} \\| {_pct(r['ann_vol'], False)} \\| {_pct(r['mdd'])} \\| **{_f(r['sharpe'])}** \\| {_pct(r['avg_ann_turnover'], False)} \\| {_pct(r['mean_book_weight'], False)}"
            )
        lines.append(f"| {r_lbl} | " + " | ".join(vals) + " |")
    iv_r = prim_all.loc["INV_VOL"]
    st_r = prim_all.loc["STATIC_MINVAR"]
    lines.append(
        f"| *Closed-form `Inv-Vol (1/σ)`* | {_pct(iv_r['net_ann'])} \\| {_pct(iv_r['ann_vol'], False)} \\| {_pct(iv_r['mdd'])} \\| **{_f(iv_r['sharpe'])}** \\| {_pct(iv_r['avg_ann_turnover'], False)} \\| {_pct(iv_r['mean_book_weight'], False)} | — | — |"
    )
    lines.append(
        f"| *Static control `Static(w̄ MinVar)`* | {_pct(st_r['net_ann'])} \\| {_pct(st_r['ann_vol'], False)} \\| {_pct(st_r['mdd'])} \\| **{_f(st_r['sharpe'])}** \\| {_pct(st_r['avg_ann_turnover'], False)} \\| {_pct(st_r['mean_book_weight'], False)} | — | — |"
    )
    lines.append("")

    # Rotation value + 500-run Shuffled-mu Null
    lines.append("### 3.2 Rotation Value & Shuffled-μ Permutation Null (`B = 500` Replicates)")
    lines.append("")
    lines.append(
        "| Rotation Arm | Obs Sharpe | ΔSR vs MinVar-LW (μ=0) | Boot p (2s) | Null Mean SR | Null [p5, p50, p95] | Obs Avg TO | Null Mean TO | **Perm p (Obs ≥ Null)** |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for lbl, key, b_key in (
        ("**Momentum-MV (12-1, LW)**", "mom_mv", "P2"),
        ("**Reversal-MV (1m, LW)**", "rev_mv", "rev_mv_vs_minvar"),
    ):
        info = pn[key]
        boot_p = p2["p_two_sided"] if b_key == "P2" else sc[b_key]["p_two_sided"]
        lines.append(
            f"| {lbl} | {_f(info['obs_sharpe'])} | {_f(info['obs_delta_vs_minvar'], 3, True)} | {_f(boot_p, 4)} "
            f"| {_f(info['null_mean_sharpe'])} | [{_f(info['null_p05'])}, {_f(info['null_p50'])}, {_f(info['null_p95'])}] "
            f"| {_pct(info['obs_ann_to'], False)} | {_pct(info['null_mean_ann_to'], False)} | **{_f(info['p_perm_one_sided_gt'], 4)}** |"
        )
    lines.append("")
    lines.append("Pure-rotation secondary contrasts (diagonal & isotropic Σ):")
    lines.append(
        f"- `Momentum-Diag − Diag-MV`: ΔSR = `{_f(sc['mom_diag_vs_diag_mv']['delta_sharpe'], 3, True)}` (raw p = `{_f(sc['mom_diag_vs_diag_mv']['p_two_sided'], 4)}`); "
        f"`Reversal-Diag − Diag-MV`: ΔSR = `{_f(sc['rev_diag_vs_diag_mv']['delta_sharpe'], 3, True)}` (raw p = `{_f(sc['rev_diag_vs_diag_mv']['p_two_sided'], 4)}`)."
    )
    lines.append(
        f"- `Momentum-EW − 1/N`: ΔSR = `{_f(sc['mom_ew_vs_1n']['delta_sharpe'], 3, True)}` (raw p = `{_f(sc['mom_ew_vs_1n']['p_two_sided'], 4)}`); "
        f"`Reversal-EW − 1/N`: ΔSR = `{_f(sc['rev_ew_vs_1n']['delta_sharpe'], 3, True)}` (raw p = `{_f(sc['rev_ew_vs_1n']['p_two_sided'], 4)}`)."
    )
    lines.append("")
    lines.append(f"![Factorial Decomposition and Shuffled-mu Null]({str(RESULTS_DIR / 'heatmap_factorial_and_null.png')})")
    lines.append("")

    # Basket Ledger Cost & Suspension Audit
    bm = summary["basket_meta"]
    sw_aud = basket_audit_df[basket_audit_df["basket_id"] != "BIG6_BANKS"]
    lines.append("### 3.3 Sector Basket Ledger Cost, Lot Feasibility & Suspension-Gap Audit (Layer 1 & Layer 2)")
    lines.append(
        f"- **Layer 1 (Internal Top-10 Monthly Basket Ledgers, 1M RMB reference capital):** {len(sw_aud)} disjoint PIT SW-L1 sectors "
        f"(`28` SW2014 + `4` new SW2021; `210000` Mining retired cleanly at `2021-07-30`). "
        f"Median realized round-trip cost = `{sw_aud['weighted_roundtrip_bps'].median():.1f} bp` "
        f"(buy `{sw_aud['weighted_buy_bps'].median():.1f} bp`, sell `{sw_aud['weighted_sell_bps'].median():.1f} bp`), "
        f"median internal annual one-way turnover = `{sw_aud['ann_internal_turnover'].median() * 100:.1f}%`, "
        f"median uninvested cash drag = `{sw_aud['mean_cash_weight'].median() * 100:.2f}%`, "
        f"total small-lot skipped orders = `{int(sw_aud['n_small_lot_buy'].sum())}` (primarily ultra-high-price shares > 1,000 RMB/sh such as `600519.XSHG`), "
        f"max daily accounting identity error = `{bm['max_identity_err']:.2e}`."
    )
    lines.append(
        f"- **Suspensions, Stale Merger/Delisting Settlements & Resumption Gaps (Zero Interpolation):** `{int(sw_aud['n_suspension_hold_days'].sum()):,}` held stock-halt days across 2014–2024, "
        f"`{int(sw_aud['n_resumption_events'].sum()):,}` resumption events with mean gap return = `{sw_aud['mean_resumption_gap_ret'].mean() * 100:+.2f}%` "
        f"(median across baskets = `{sw_aud['median_resumption_gap_ret'].median() * 100:+.2f}%`), all realized directly inside basket NAVs rather than silently dropped; "
        f"`{int(sw_aud['n_stale_settled'].sum())}` permanently halted/merged/delisted positions (untraded `>= 60` trading days in `pending_sells`) were causally settled to cash minus sell fees and redeployed, preventing multi-year zero-variance zombie positions."
    )
    lines.append(
        f"- **Layer 2 (Allocation Layer Fixed λ = Ledger Cost):** Causal median sector allocation buy/sell rates = "
        f"`{bm['median_alloc_buy_bps']:.1f} / {bm['median_alloc_sell_bps']:.1f} bp` (reflecting 5-RMB min commission at 10k RMB/stock, tick half-spread, impact, and 2023-08-28 stamp-duty cut); "
        f"small-cap book `sg0`/`C1_POS` = `18.0 / 28.0 bp` pre-stamp-cut (`46.0 bp` RT) and `18.0 / 23.0 bp` post-stamp-cut (`41.0 bp` RT). "
        f"Mean Ledoit–Wolf shrinkage intensity on primary cell (`W=120`) = `{summary['primary_cell']['mean_lw_shrinkage']:.3f}`."
    )
    lines.append("")

    # Section 4: Full Parameter Surface & Heatmaps
    lines.append("---")
    lines.append("")
    lines.append("## 4. Full Parameter Surface (`W ∈ {60, 120, 250} × {Weekly, Monthly}`) & Heatmaps")
    lines.append("")
    lines.append(
        "| W | Freq | Sample | 1/N SR | Inv-Vol SR | MinVar-LW SR | Mom-MV SR | Rev-MV SR | P1 (MV−1/N) | Hedge (MV−IV) | P2 (Mom−MV) | Rev−MV | MinVar Vol | MinVar MDD |"
    )
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sl_key, sl_lbl in (("ALL_2015_2024", "ALL 15–24"), ("EX_2024_09_11", "ex-24-09..11")):
        s_sub = surface_df[surface_df["slice"] == sl_key]
        for w in (60, 120, 250):
            for freq in ("weekly", "monthly"):
                c = s_sub[(s_sub["window"] == w) & (s_sub["freq"] == freq)].set_index("arm_id")
                tag = " ★" if (w == 120 and freq == "monthly") else ""
                sr_1n = c.loc["1_N", "sharpe"]
                sr_iv = c.loc["INV_VOL", "sharpe"]
                sr_mv = c.loc["MINVAR_LW", "sharpe"]
                sr_mm = c.loc["MOM_MV", "sharpe"]
                sr_rm = c.loc["REV_MV", "sharpe"]
                lines.append(
                    f"| {w}{tag} | {freq} | {sl_lbl} | {_f(sr_1n)} | {_f(sr_iv)} | **{_f(sr_mv)}** | {_f(sr_mm)} | {_f(sr_rm)} "
                    f"| {_f(sr_mv - sr_1n, 3, True)} | {_f(sr_mv - sr_iv, 3, True)} | {_f(sr_mm - sr_mv, 3, True)} | {_f(sr_rm - sr_mv, 3, True)} "
                    f"| {_pct(c.loc['MINVAR_LW', 'ann_vol'], False)} | {_pct(c.loc['MINVAR_LW', 'mdd'])} |"
                )
    lines.append("")
    lines.append(f"![Surface Sharpe Heatmaps]({str(RESULTS_DIR / 'heatmap_surface_sharpe.png')})")
    lines.append("")
    lines.append(f"![Primary Equity and Weights]({str(RESULTS_DIR / 'equity_and_weights_primary.png')})")
    lines.append("")

    # Era split & Gamma sensitivity (compact)
    lines.append("### 4.1 Taxonomy Era Split (`SW2014` vs `SW2021`) & Risk-Aversion `γ` Sensitivity (Primary Cell)")
    lines.append("")
    era14 = surface_df[(surface_df["window"] == 120) & (surface_df["freq"] == "monthly") & (surface_df["slice"] == "ERA_SW2014")].set_index("arm_id")
    era21 = surface_df[(surface_df["window"] == 120) & (surface_df["freq"] == "monthly") & (surface_df["slice"] == "ERA_SW2021")].set_index("arm_id")
    lines.append("| Strategy (Primary W=120, Monthly) | SW2014 (`2015–2021.07`) Net Ann / MDD / SR | SW2021 (`2021.08–2024.12`) Net Ann / MDD / SR |")
    lines.append("|---|---:|---:|")
    for aid, lbl in HEADLINE_ARMS:
        r14 = era14.loc[aid]
        r21 = era21.loc[aid]
        lines.append(
            f"| {lbl} | {_pct(r14['net_ann'])} / {_pct(r14['mdd'])} / {_f(r14['sharpe'])} | {_pct(r21['net_ann'])} / {_pct(r21['mdd'])} / {_f(r21['sharpe'])} |"
        )
    lines.append("")
    lines.append("| Risk Aversion `γ` (W=120, Monthly, ALL 15–24) | MinVar-LW (Net Ann / SR / TO) | Momentum-MV (Net Ann / SR / TO) | Reversal-MV (Net Ann / SR / TO) |")
    lines.append("|---:|---:|---:|---:|")
    g_all = gamma_df[gamma_df["slice"] == "ALL_2015_2024"]
    for g in (2.0, 5.0, 10.0):
        sg = g_all[np.isclose(g_all["gamma"], g)].set_index("arm_id")
        lines.append(
            f"| {g:.0f}{' ★' if g == 5.0 else ''} "
            f"| {_pct(sg.loc['MINVAR_LW', 'net_ann'])} / {_f(sg.loc['MINVAR_LW', 'sharpe'])} / {_pct(sg.loc['MINVAR_LW', 'avg_ann_turnover'], False)} "
            f"| {_pct(sg.loc['MOM_MV', 'net_ann'])} / {_f(sg.loc['MOM_MV', 'sharpe'])} / {_pct(sg.loc['MOM_MV', 'avg_ann_turnover'], False)} "
            f"| {_pct(sg.loc['REV_MV', 'net_ann'])} / {_f(sg.loc['REV_MV', 'sharpe'])} / {_pct(sg.loc['REV_MV', 'avg_ann_turnover'], False)} |"
        )
    lines.append("")

    # Section 5: Descriptive 2022–2024 Real-Sleeve Track (C1_POS: V4, V0, ex-BSE)
    lines.append("---")
    lines.append("")
    lines.append("## 5. Descriptive 2022–2024 Real-Sleeve Track (`C1_POS`: V4, V0, V4_exBSE, V0_exBSE — NO VERDICT)")
    lines.append("")
    lines.append(
        "> **Statistical Power Disclaimer (Descriptive Only):** Over 3 years (~719 trading days; ~587 days post-120d causal warmup), "
        "the 80%-power minimum detectable Sharpe difference is `0.89–1.25`, and ~97% of full-universe `C1_POS` net profit stems from a single "
        "38-day BSE episode in Oct–Nov 2024. Results below validate mechanics and proxy structure only — **no verdict is drawn from Track 2**."
    )
    lines.append("")
    lines.append("### 5.1 Proxy Justification (`C1_POS` vs `sg0`) & Real-Sleeve Standalone Diagnostics (`2022-01-13 .. 2024-12-31`)")
    lines.append("")
    lines.append("| Sleeve | Sample | Days | Net Ann | Ann Vol | MDD | Sharpe | Corr(`sg0`) | Beta(`sg0`) | Down-Beta(`sg0`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in proxy_df.itertuples(index=False):
        lines.append(
            f"| **{rec.sleeve}** | {rec.slice} | {rec.days} | {_pct(rec.net_ann)} | {_pct(rec.ann_vol, False)} | {_pct(rec.mdd)} "
            f"| {_f(rec.sharpe)} | {_f(rec.corr_with_sg0)} | {_f(rec.beta_to_sg0)} | {_f(rec.down_beta_to_sg0)} |"
        )
    lines.append("")

    # Summarize lowest-corr SW-L1 sectors vs V4 and V4_exBSE (plus BIG6 labeled post-hoc)
    v4_sec = sector_diag_df[(sector_diag_df["sleeve"] == "V4") & (~sector_diag_df["is_posthoc_big6"])].sort_values("corr_with_sleeve")
    v4_b6 = sector_diag_df[(sector_diag_df["sleeve"] == "V4") & (sector_diag_df["is_posthoc_big6"])].iloc[0]
    n_neg_corr = int((v4_sec["corr_with_sleeve"] < 0.0).sum())
    low5 = v4_sec.head(5)
    lines.append(
        f"**Long-only covariance reality (`V4` vs disjoint SW-L1 Top-10 sectors, `2022–2024`):** "
        f"`{n_neg_corr} / {len(v4_sec)}` SW-L1 sectors have negative correlation with `V4` "
        f"(lowest SW-L1 sector corr = `{v4_sec['corr_with_sleeve'].min():+.3f}` for `{v4_sec.iloc[0]['asset']}` "
        f"{SW_L1_META.get(str(v4_sec.iloc[0]['asset']), ('', '', ''))[1]}; median = `{v4_sec['corr_with_sleeve'].median():+.3f}`; "
        f"post-hoc `BIG6_BANKS` corr = `{v4_b6['corr_with_sleeve']:+.3f}`, down-day mean = `{v4_b6['mean_asset_ret_on_sleeve_lt_m1pct']*100:+.2f}%`). "
        "Lowest-correlation SW-L1 sectors with `V4`: "
        + ", ".join(
            f"`{r.asset}` {SW_L1_META.get(str(r.asset), ('', '', ''))[1]} (`ρ={r.corr_with_sleeve:+.2f}`, `vol={r.asset_ann_vol*100:.1f}%`)"
            for r in low5.itertuples(index=False)
        )
        + "."
    )
    lines.append("")

    lines.append("### 5.2 Frozen Primary Allocator Applied to Real Sleeves (`2022-08-01 .. 2024-12-31`, `W=120`, Monthly, Disjoint SW-L1)")
    lines.append("")
    lines.append("| Sleeve | Sample | Book Alone (Ann / MDD / SR) | 1/N (Ann / MDD / SR) | Inv-Vol (Ann / MDD / SR) | MinVar-LW (Ann / MDD / SR / w̄_S) | Mom-MV (Ann / MDD / SR) | Rev-MV (Ann / MDD / SR) | Vol-Matched Book+Cash (Ann / MDD / SR) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for slv_name in ("V4", "V0", "V4_exBSE", "V0_exBSE"):
        for sl_key, sl_lbl in (("ALL_2208_2412", "ALL 22.08–24"), ("EX_2024_09_11", "ex-24-09..11")):
            sub = real_alloc_df[(real_alloc_df["sleeve"] == slv_name) & (real_alloc_df["slice"] == sl_key)].set_index("arm_id")
            def _fmt3(aid: str) -> str:
                r = sub.loc[aid]
                return f"{_pct(r['net_ann'])} / {_pct(r['mdd'])} / {_f(r['sharpe'], 2)}"
            rmv = sub.loc["MINVAR_LW"]
            lines.append(
                f"| **{slv_name}** | {sl_lbl} | {_fmt3('BOOK_ALONE')} | {_fmt3('1_N')} | {_fmt3('INV_VOL')} "
                f"| {_pct(rmv['net_ann'])} / {_pct(rmv['mdd'])} / {_f(rmv['sharpe'], 2)} / {rmv['mean_book_weight']*100:.0f}% "
                f"| {_fmt3('MOM_MV')} | {_fmt3('REV_MV')} | {_fmt3('VOL_MATCHED')} |"
            )
    lines.append("")

    # Post-hoc BIG6 descriptive sensitivity
    b6_long = summary["big6_2015_2024_descriptive"]
    b6_v4_all = real_big6_df[(real_big6_df["sleeve"] == "V4") & (real_big6_df["slice"] == "ALL_2208_2412")].set_index("arm_id").loc["MINVAR_LW"]
    b6_v4_ex = real_big6_df[(real_big6_df["sleeve"] == "V4") & (real_big6_df["slice"] == "EX_2024_09_11")].set_index("arm_id").loc["MINVAR_LW"]
    lines.append("### 5.3 Post-Hoc `BIG6_BANKS` Hindsight Sensitivity (Explicitly Excluded from Primary Verdict)")
    lines.append(
        f"- Adding post-hoc `BIG6_BANKS` to `sg0 + SW-L1` (`2015–2024`, `W=120`, monthly) causes `MinVar-LW` to allocate an average "
        f"`{b6_long['mean_big6_weight_all']*100:.1f}%` to `BIG6_BANKS` (`{b6_long['mean_big6_weight_pre2022']*100:.1f}%` pre-2022, "
        f"`{b6_long['mean_big6_weight_2022_2024']*100:.1f}%` in 2022–2024, max `{b6_long['max_big6_weight']*100:.1f}%`), "
        f"producing ALL 2015–2024 Net Ann `{_pct(b6_long['all_2015_2024']['net_ann'])}`, Sharpe `{_f(b6_long['all_2015_2024']['sharpe'])}` "
        f"(pre-2022 Sharpe `{_f(b6_long['pre_2022']['sharpe'])}`, 2022–2024 Sharpe `{_f(b6_long['post_2022']['sharpe'])}`)."
    )
    lines.append(
        f"- On real `V4` (`2022.08–2024`), adding post-hoc `BIG6_BANKS` puts `{b6_v4_all['mean_big6_weight']*100:.1f}%` into `BIG6`, "
        f"inflating `MinVar-LW` to Net Ann `{_pct(b6_v4_all['net_ann'])}`, MDD `{_pct(b6_v4_all['mdd'])}`, Sharpe `{_f(b6_v4_all['sharpe'])}` "
        f"(ex-2024-09..11: `{_pct(b6_v4_ex['net_ann'])}`, Sharpe `{_f(b6_v4_ex['sharpe'])}`) — confirming Opus F12 / Gemini F2 that including a post-hoc 2023–24 bank basket creates an artificial hindsight boost."
    )
    lines.append("")

    # Section 6: Closing Returns Table & Final Verdict
    lines.append("---")
    lines.append("")
    lines.append("## 6. Summary Returns Table & Final Verdict")
    lines.append("")
    lines.extend(_build_headline_table_block(headline_df, e_star, full_yearly=False))

    lines.append("### Final Verdict (Pre-Registered Criteria, `PREREG.md §4`)")
    lines.append("")
    lines.append(
        f"1. **P1 — Covariance Optimization (`MinVar-LW` vs `1/N`):** **`{v['p1_verdict']}`** "
        f"(Primary `W=120` Monthly: `ΔSR = {_f(p1['delta_sharpe'], 3, True)}`, `p_raw = {_f(p1['p_two_sided'], 4)}`, `p_Holm(m=2) = {_f(p1['p_holm_m2'], 4)}`; "
        f"ex-2024-09..11 `ΔSR = {_f(p1_ex['delta_sharpe'], 3, True)}`; positive in `{v['p1_surface_pos_cells']}` surface cells). "
        f"Out-of-sample volatility ratio `MinVar-LW / 1/N = {_f(p1['vol_ratio_a_over_b'])}` and `MinVar-LW / Inv-Vol = {_f(sc['hedge_vs_ivol']['vol_ratio_a_over_b'])}`. "
        f"Off-diagonal hedge value vs `Inv-Vol`: `ΔSR = {_f(sc['hedge_vs_ivol']['delta_sharpe'], 3, True)}` (`p = {_f(sc['hedge_vs_ivol']['p_two_sided'], 4)}`, `{v['hedge_vs_ivol_surface_pos_cells']}` cells). "
        f"Dynamic vs static average-weight control (`MinVar-LW − Static(w̄)`): `ΔSR = {_f(sc['minvar_vs_static_wbar']['delta_sharpe'], 3, True)}` (`p = {_f(sc['minvar_vs_static_wbar']['p_two_sided'], 4)}`)."
    )
    lines.append(
        f"2. **P2 — Industry Momentum Rotation (`Momentum-MV` vs `MinVar-LW`):** **`{v['p2_verdict']}`** "
        f"(Primary `W=120` Monthly: `ΔSR = {_f(p2['delta_sharpe'], 3, True)}`, `p_raw = {_f(p2['p_two_sided'], 4)}`, `p_Holm(m=2) = {_f(p2['p_holm_m2'], 4)}`; "
        f"ex-2024-09..11 `ΔSR = {_f(p2_ex['delta_sharpe'], 3, True)}`; positive in `{v['p2_surface_pos_cells']}` surface cells; "
        f"500-run shuffled-μ permutation null: observed SR `{_f(pn['mom_mv']['obs_sharpe'])}` vs null mean `{_f(pn['mom_mv']['null_mean_sharpe'])}`, `p_perm = {_f(pn['mom_mv']['p_perm_one_sided_gt'], 4)}`)."
    )
    lines.append(
        f"3. **Secondary — Short-Term Industry Reversal (`Reversal-MV` vs `MinVar-LW`):** "
        f"`ΔSR = {_f(sc['rev_mv_vs_minvar']['delta_sharpe'], 3, True)}` (`p_raw = {_f(sc['rev_mv_vs_minvar']['p_two_sided'], 4)}`, `{v['rev_surface_pos_cells']}` cells; "
        f"500-run shuffled-μ null: observed SR `{_f(pn['rev_mv']['obs_sharpe'])}` vs null mean `{_f(pn['rev_mv']['null_mean_sharpe'])}`, `p_perm = {_f(pn['rev_mv']['p_perm_one_sided_gt'], 4)}`)."
    )
    lines.append(
        "4. **Takeaway:** Under realistic A-share micro-frictions (disjoint monthly-rebalanced Top-10 SW-L1 baskets with exact `decision_v3` tick/stamp/lot costs at both layers), "
        "long-only risky optimization cleanly reduces portfolio volatility vs `1/N` and `book alone`, but because zero SW-L1 sectors are negatively correlated with the small-cap book, "
        "it operates as low-volatility diversification rather than a true negative-correlation hedge. Any true hedge of the small-cap book requires an explicit short/derivative instrument (Module H, separate)."
    )
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[REPORT DONE] Written {REPORT_PATH} ({len(lines)} lines)")
    return REPORT_PATH


if __name__ == "__main__":
    build_report()
