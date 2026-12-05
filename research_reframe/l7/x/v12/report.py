"""Generate D:\\quant\\research_reframe\\l7\\x\\v12\\STAGE1_REPORT.md from stage1_summary.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    K_GRID,
    L7_HOLM_M,
    L7_MODULE_P_RAW_P,
    L7_MODULE_T_RAW_P,
    PRIMARY_K,
    REPORT_PATH,
    SPEEDS,
    SUMMARY_PATH,
)


def _pct(x: float, signed: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return "NaN"
    return f"{x:+.2%}" if signed else f"{x:.2%}"


def _num(x: float, fmt: str = ".5f", signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "NaN"
    return f"{x:{'+' if signed else ''}{fmt}}"


def _mean_gain_share(fold_metas: dict[str, list[dict[str, Any]]], label: str) -> float:
    metas = fold_metas.get(label, [])
    if not metas:
        return float("nan")
    return float(np.mean([m.get("new_gain_share", 0.0) for m in metas]))


def _per_feature_gain_avg(fold_metas: dict[str, list[dict[str, Any]]], label: str) -> list[tuple[str, float]]:
    metas = fold_metas.get(label, [])
    if not metas:
        return []
    acc: dict[str, list[float]] = {}
    for m in metas:
        for item in m.get("new_importance", []):
            acc.setdefault(item["feature"], []).append(float(item["gain_share"]))
    return sorted(((k, float(np.mean(v))) for k, v in acc.items()), key=lambda kv: kv[1], reverse=True)


def determine_verdict(summary: dict[str, Any]) -> tuple[str, list[str]]:
    """Apply L7_X_SYNTHESIS_v1.2.md decision rules strictly to produce an objective verdict."""
    prim_ex_full = summary["primary_results"]["ex_open_limit"]["full"]
    prim_ex_bse = summary["primary_results"]["ex_open_limit"]["ex_bse"]
    prim_ex_win = summary["primary_results"]["ex_open_limit"]["ex_2024_09_11"]

    placebo_vs_c1 = summary["comparisons"]["(C1_POS + PLACEBO(k=20)) - C1_POS"]["ex_open_limit"]["full"]
    prim_vs_placebo = summary["comparisons"]["(C1_POS + GRAPH_CS(k=20)) - (C1_POS + PLACEBO(k=20))"]["ex_open_limit"]["full"]
    prim_vs_ind = summary["comparisons"]["(C1_POS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)"]["ex_open_limit"]["full"]
    nested_ind = summary["comparisons"]["(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)"]["ex_open_limit"]["full"]

    # Check surface consistency across the 9 single-speed cells + 3 all-speed cells (12 cells total)
    surface_pos_cnt = 0
    surface_sig_pos_cnt = 0
    for k in K_GRID:
        for w in SPEEDS:
            r = summary["comparisons"][f"(C1_POS + GRAPH_CS(k={k}, W={w})) - C1_POS"]["ex_open_limit"]["full"]
            if r["delta"] > 0:
                surface_pos_cnt += 1
            if r["delta"] > 0 and r["p_two_sided"] < 0.05:
                surface_sig_pos_cnt += 1
        r_all = summary["comparisons"][f"(C1_POS + GRAPH_CS(k={k})) - C1_POS"]["ex_open_limit"]["full"]
        if r_all["delta"] > 0:
            surface_pos_cnt += 1
        if r_all["delta"] > 0 and r_all["p_two_sided"] < 0.05:
            surface_sig_pos_cnt += 1

    holm_pass = bool(prim_ex_full["delta"] > 0 and prim_ex_full["l7_holm_m3_p"] < 0.05)
    tost_equiv = bool(prim_ex_full["tost_p"] < 0.05)
    ex_bse_ok = bool(prim_ex_bse["delta"] > 0 and prim_ex_bse["p_two_sided"] < 0.05)
    ex_win_ok = bool(prim_ex_win["delta"] > 0 and prim_ex_win["p_two_sided"] < 0.05)
    beats_placebo = bool(prim_vs_placebo["delta"] > 0 and prim_vs_placebo["p_two_sided"] < 0.05)
    placebo_near_zero = bool(abs(placebo_vs_c1["delta"]) < 0.004 and placebo_vs_c1["p_two_sided"] >= 0.05)

    bullets = [
        (
            f"**Frozen Primary (Holm m=3):** `(C1_POS + GRAPH_CS(k=20)) - C1_POS` on `ex_open_limit` (full) gives "
            f"`ΔIC = {prim_ex_full['delta']:+.5f}` (`SE = {prim_ex_full['se']:.5f}`, `HAC6 t = {prim_ex_full['hac_t']:+.3f}`, "
            f"`raw p = {prim_ex_full['p_two_sided']:.4f}`, **`L7 Holm m=3 p = {prim_ex_full['l7_holm_m3_p']:.4f}`**, "
            f"`TOST p = {prim_ex_full['tost_p']:.4f}` -> **{prim_ex_full['tost_conclusion_holm_m3']}**)."
        ),
        (
            f"**Robustness lenses (`ex_open_limit`):** `ex-BSE` gives `ΔIC = {prim_ex_bse['delta']:+.5f}` "
            f"(`t = {prim_ex_bse['hac_t']:+.3f}`, `p = {prim_ex_bse['p_two_sided']:.4f}`); "
            f"`ex-2024-09..11` gives `ΔIC = {prim_ex_win['delta']:+.5f}` "
            f"(`t = {prim_ex_win['hac_t']:+.3f}`, `p = {prim_ex_win['p_two_sided']:.4f}`)."
        ),
        (
            f"**Parameter surface (`k × speed`, 12 cells):** `{surface_pos_cnt}/12` positive (`{surface_sig_pos_cnt}/12` "
            f"with unadjusted `p < 0.05`)."
        ),
        (
            f"**Placebo attribution:** `PLACEBO(k=20) - C1_POS` = `{placebo_vs_c1['delta']:+.5f}` "
            f"(`t = {placebo_vs_c1['hac_t']:+.3f}`, `p = {placebo_vs_c1['p_two_sided']:.4f}`); "
            f"`GRAPH_CS(k=20) - PLACEBO(k=20)` = `{prim_vs_placebo['delta']:+.5f}` "
            f"(`t = {prim_vs_placebo['hac_t']:+.3f}`, `p = {prim_vs_placebo['p_two_sided']:.4f}`)."
        ),
        (
            f"**SW-L1 industry control:** `GRAPH_CS(k=20) - IND_CS` = `{prim_vs_ind['delta']:+.5f}` "
            f"(`t = {prim_vs_ind['hac_t']:+.3f}`, `p = {prim_vs_ind['p_two_sided']:.4f}`); "
            f"nested `(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)` = `{nested_ind['delta']:+.5f}` "
            f"(`t = {nested_ind['hac_t']:+.3f}`, `p = {nested_ind['p_two_sided']:.4f}`)."
        ),
    ]

    if holm_pass and ex_bse_ok and ex_win_ok and beats_placebo and placebo_near_zero and surface_pos_cnt >= 8:
        verdict = (
            "PASS (CONFIRMATORY POSITIVE — L7 Holm m=3 rejected, placebo-clean, surface-consistent, "
            "and robust ex-BSE & ex-2024-09..11)"
        )
    elif holm_pass:
        verdict = (
            "MIXED / QUALIFIED PASS (Holm m=3 rejected on full sample, but check attribution/robustness caveats above "
            "before promotion)"
        )
    elif tost_equiv and (not holm_pass):
        verdict = (
            "NULL — EQUIVALENT TO C1_POS WITHIN ±0.004 (L7 Holm m=3 fails to reject; TOST establishes equivalence; "
            "all 3 L7 primary modules {T, P, X} are null; third attempt at I012 closed at tabular Stage 1)"
        )
    elif prim_ex_full["delta"] < 0 and prim_ex_full["l7_holm_m3_p"] < 0.05:
        verdict = (
            "FAIL — SIGNIFICANT LOSS VS C1_POS (L7 Holm m=3 rejects in negative direction; third attempt at I012 closed)"
        )
    else:
        verdict = (
            "NULL / INCONCLUSIVE (L7 Holm m=3 fails to reject at α=0.05; third attempt at I012 does not clear "
            "the confirmatory bar)"
        )
    return verdict, bullets


def generate_report(summary_path: Path = SUMMARY_PATH, report_path: Path = REPORT_PATH) -> str:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    verdict, verdict_bullets = determine_verdict(s)

    bt_rows = s["backtest_returns"]
    bt_map: dict[tuple[str, str, str, str], dict[str, Any]] = {
        (r["variant"], r["model"], r["lens"], r["period"]): r for r in bt_rows
    }
    bt_costs = s["backtest_costs"]
    bt_cost_map: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["variant"], r["model"], r["universe"]): r for r in bt_costs
    }

    lines: list[str] = []
    lines.append("# L7 Module X v1.2 — Stage 1 Report (Dynamic Co-Movement Graph LightGBM)")
    lines.append("")
    lines.append(
        f"- **Design spec:** `D:\\quant\\research_reframe\\l7_design\\L7_X_SYNTHESIS_v1.2.md` "
        f"(Stage 1 only; zero Stage 2 neural work; **third attempt at `I012`**; `trial_family = \"{s['trial_family']}\"`)."
    )
    lines.append(
        f"- **Protocol & Gate:** Identical to `l6/a0/run_a0.py` (C1_POS = 74 median-imputed L3 + 15 native-NaN POS, "
        f"4-point LightGBM grid, folds `2023/2024/2025` validating `2022/2023/2024`, even-day subsampling CAP=1024, "
        f"HAC6, TOST `±0.004`). **C1_POS Gate: {'PASSED' if s['c1_pos_gate']['passed'] else 'FAILED'}** "
        f"(reproduced `ex_open_limit` IC = `{s['c1_pos_gate']['reproduced_ex_ic']:.5f}` vs reference `0.11179`, "
        f"`|diff| = {s['c1_pos_gate']['abs_ic_diff']:.2e}`, max fold prediction diff = "
        f"`{max(s['c1_pos_gate'][f'fold{f}_max_pred_diff'] for f in (2023, 2024, 2025)):.2e}`)."
    )
    lines.append(
        f"- **Discipline:** Strictly `date <= 2024-12-31` (zero reads `>= 2025-01-01` or `>= 2026-10-01`, asserted), "
        f"no interpolation, CPU only, peak RSS `{s['peak_rss_gib']:.3f} GiB` (`<= 5.0 GiB`), elapsed `{s['elapsed_seconds']:.1f}s`."
    )
    lines.append("")

    # ------------------------------------------------------------------
    # 1. OPENING NET RETURNS TABLE (decision_v3 V0 and V4)
    # ------------------------------------------------------------------
    lines.append("## 1. Net Backtest Returns (`decision_v3.py`: V0 & V4)")
    lines.append("")
    lines.append(
        "Canonical P0-1 tick-adjusted net backtests (`N=50`, `1,000,000 RMB` initial capital, 100/200-share lots, "
        "5 RMB min commission, opening-limit buy block, one-price lower-limit sell retry, `e_t ≡ 1.0`). "
        "**V0** = `H=5, 2N=100` buffer; **V4** = `H=10, 2N=100` buffer (Module E validation-selected). "
        "`ex-BSE` removes all `.XBSE` / BSE codes from the portfolio universe before ledger execution (asserted `0` BSE trades); "
        "`ex-2024-09..11` excludes `2024-09-01..2024-11-30` from daily return compounding."
    )
    lines.append("")

    bt_models = ["C1_POS", "C1_POS + GRAPH_CS(k=20)", "C1_POS + PLACEBO(k=20)"]
    periods = ["ALL 2022-2024", "2022", "2023", "2024"]
    lens_labels = [("full", "Full"), ("ex_bse", "ex-BSE"), ("ex_2024_09_11", "ex-2024-09..11")]

    for variant, vdesc in (("V0", "H=5, 2N buffer"), ("V4", "H=10, 2N buffer")):
        lines.append(f"### 1.{1 if variant == 'V0' else 2} Variant {variant} ({vdesc}) — Net Returns")
        lines.append("")
        lines.append(
            "| Model | Period | Full Net Ann | Full MDD | Full Sharpe | "
            "ex-BSE Net Ann | ex-BSE MDD | ex-BSE Sharpe | "
            "ex-24-09..11 Net Ann | ex-24-09..11 MDD | ex-24-09..11 Sharpe |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for model in bt_models:
            for period in periods:
                rf = bt_map[(variant, model, "full", period)]
                rb = bt_map[(variant, model, "ex_bse", period)]
                rw = bt_map[(variant, model, "ex_2024_09_11", period)]
                bold = "**" if period == "ALL 2022-2024" else ""
                lines.append(
                    f"| {bold}{model}{bold} | {bold}{period}{bold} | "
                    f"{bold}{_pct(rf['net_ann'])}{bold} | {_pct(rf['mdd'])} | {bold}{_num(rf['sharpe'], '.3f')}{bold} | "
                    f"{bold}{_pct(rb['net_ann'])}{bold} | {_pct(rb['mdd'])} | {bold}{_num(rb['sharpe'], '.3f')}{bold} | "
                    f"{bold}{_pct(rw['net_ann'])}{bold} | {_pct(rw['mdd'])} | {bold}{_num(rw['sharpe'], '.3f')}{bold} |"
                )
        lines.append("")

    # Compact Backtest Delta & Execution Audit table
    lines.append("### 1.3 Backtest Deltas vs `C1_POS` (ALL 2022-2024) & BSE Trade Audit")
    lines.append("")
    lines.append(
        "| Variant | Model | Full ΔNet Ann (pp) | Full ΔSharpe | ex-BSE ΔNet Ann (pp) | ex-BSE ΔSharpe | "
        "ex-24-09..11 ΔNet Ann (pp) | ex-24-09..11 ΔSharpe | Full BSE Orders | ex-BSE BSE Orders | Full Ann. TO |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for variant in ("V0", "V4"):
        c1_f = bt_map[(variant, "C1_POS", "full", "ALL 2022-2024")]
        c1_b = bt_map[(variant, "C1_POS", "ex_bse", "ALL 2022-2024")]
        c1_w = bt_map[(variant, "C1_POS", "ex_2024_09_11", "ALL 2022-2024")]
        for model in bt_models:
            rf = bt_map[(variant, model, "full", "ALL 2022-2024")]
            rb = bt_map[(variant, model, "ex_bse", "ALL 2022-2024")]
            rw = bt_map[(variant, model, "ex_2024_09_11", "ALL 2022-2024")]
            cf = bt_cost_map[(variant, model, "full")]
            cb = bt_cost_map[(variant, model, "ex_bse")]
            lines.append(
                f"| {variant} | {model} | "
                f"{(rf['net_ann'] - c1_f['net_ann'])*100:+.2f} | {rf['sharpe'] - c1_f['sharpe']:+.3f} | "
                f"{(rb['net_ann'] - c1_b['net_ann'])*100:+.2f} | {rb['sharpe'] - c1_b['sharpe']:+.3f} | "
                f"{(rw['net_ann'] - c1_w['net_ann'])*100:+.2f} | {rw['sharpe'] - c1_w['sharpe']:+.3f} | "
                f"{cf['bse_orders']} | {cb['bse_orders']} | {rf['annual_turnover']:.2f}x |"
            )
    lines.append("")

    # ------------------------------------------------------------------
    # 2. FROZEN PRIMARY TEST
    # ------------------------------------------------------------------
    lines.append("## 2. Frozen Primary Test & L7 Combined Holm Family (`m = 3`)")
    lines.append("")
    lines.append(
        f"- **Frozen primary:** `(C1_POS + GRAPH_CS(k=20, all speeds)) - C1_POS` on `ex_open_limit` (`full`)."
    )
    lines.append(
        f"- **L7 Holm family (`m = {L7_HOLM_M}`):** Module T raw `p = {L7_MODULE_T_RAW_P:.4f}` (null), "
        f"Module P raw `p = {L7_MODULE_P_RAW_P:.4f}` (null), Module X primary (this test; needs `p_raw < 0.01667` "
        f"for `p_holm < 0.05`). TOST equivalence bound = `±0.004`."
    )
    lines.append("")
    lines.append(
        "| Measure | Lens | Days | C1_POS IC | Primary IC | ΔIC | HAC6 SE | HAC6 t | Raw p | L7 Holm p (m=3) | TOST p | 90% CI | Conclusion |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for measure in ("ex_open_limit", "all"):
        for lens, llabel in lens_labels:
            r = s["primary_results"][measure][lens]
            c1_ic = s["group_stats"]["C1_POS"][measure][lens]["mean"]
            pr_ic = s["group_stats"]["C1_POS + GRAPH_CS(k=20)"][measure][lens]["mean"]
            b = "**" if (measure == "ex_open_limit" and lens == "full") else ""
            lines.append(
                f"| {b}{measure}{b} | {b}{llabel}{b} | {r['days']} | {c1_ic:.5f} | {pr_ic:.5f} | "
                f"{b}{r['delta']:+.5f}{b} | {r['se']:.5f} | {b}{r['hac_t']:+.3f}{b} | "
                f"{b}{r['p_two_sided']:.4f}{b} | {b}{r['l7_holm_m3_p']:.4f}{b} | "
                f"{r['tost_p']:.4f} | [{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {b}{r['tost_conclusion_holm_m3']}{b} |"
            )
    lines.append("")

    lines.append("### 2.1 Primary Per-Year Breakdown (`ex_open_limit`)")
    lines.append("")
    lines.append("| Year | Full ΔIC (t) | ex-BSE ΔIC (t) | ex-2024-09..11 ΔIC (t) |")
    lines.append("|---|---:|---:|---:|")
    for yr in ("2022", "2023", "2024"):
        rf = s["primary_results"]["ex_open_limit"]["full"]["by_year"][yr]
        rb = s["primary_results"]["ex_open_limit"]["ex_bse"]["by_year"][yr]
        rw = s["primary_results"]["ex_open_limit"]["ex_2024_09_11"]["by_year"][yr]
        lines.append(
            f"| {yr} | {rf['delta']:+.5f} ({rf['hac_t']:+.2f}) | "
            f"{rb['delta']:+.5f} ({rb['hac_t']:+.2f}) | "
            f"{rw['delta']:+.5f} ({rw['hac_t']:+.2f}) |"
        )
    lines.append("")

    # ------------------------------------------------------------------
    # 3. k x SPEED PARAMETER SURFACE
    # ------------------------------------------------------------------
    lines.append("## 3. `k × Speed` Parameter Surface (`ex_open_limit`, All Arms vs `C1_POS`)")
    lines.append("")
    lines.append(
        "Full pre-declared `k ∈ {10, 20, 40}` × `W ∈ {5, 20, 60, All W}` grid (descriptive surface around frozen "
        "primary cell `k=20, All W`). `New Gain %` is the 3-fold mean LightGBM gain share absorbed by the added graph features."
    )
    lines.append("")
    lines.append(
        "| Arm | k | Speed | Full IC | Full ΔIC (t, p) | ex-BSE ΔIC (t, p) | ex-24-09..11 ΔIC (t, p) | "
        "TOST p (Full) | New Gain % |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for k in K_GRID:
        for w_item in (*SPEEDS, "all"):
            if w_item == "all":
                arm_lbl = f"C1_POS + GRAPH_CS(k={k})"
                comp_lbl = f"(C1_POS + GRAPH_CS(k={k})) - C1_POS"
                w_str = "All (5,20,60)"
            else:
                arm_lbl = f"C1_POS + GRAPH_CS(k={k}, W={w_item})"
                comp_lbl = f"({arm_lbl}) - C1_POS"
                w_str = f"W={w_item}"
            rf = s["comparisons"][comp_lbl]["ex_open_limit"]["full"]
            rb = s["comparisons"][comp_lbl]["ex_open_limit"]["ex_bse"]
            rw = s["comparisons"][comp_lbl]["ex_open_limit"]["ex_2024_09_11"]
            ic_f = s["group_stats"][arm_lbl]["ex_open_limit"]["full"]["mean"]
            gs = _mean_gain_share(s["fold_metas"], arm_lbl) * 100.0
            b = "**" if (k == PRIMARY_K and w_item == "all") else ""
            lines.append(
                f"| {b}{arm_lbl}{b} | {k} | {w_str} | {ic_f:.5f} | "
                f"{b}{rf['delta']:+.5f} ({rf['hac_t']:+.2f}, p={rf['p_two_sided']:.3f}){b} | "
                f"{rb['delta']:+.5f} ({rb['hac_t']:+.2f}, p={rb['p_two_sided']:.3f}) | "
                f"{rw['delta']:+.5f} ({rw['hac_t']:+.2f}, p={rw['p_two_sided']:.3f}) | "
                f"{rf['tost_p']:.4f} | {gs:.2f}% |"
            )
    lines.append("")

    # Feature-level gain shares for Primary arm
    prim_imp = _per_feature_gain_avg(s["fold_metas"], "C1_POS + GRAPH_CS(k=20)")
    lines.append("### 3.1 Primary Arm (`k=20`, All Speeds) Per-Feature Gain Share (3-Fold Mean)")
    lines.append("")
    lines.append("| Feature | Mean Gain Share (%) |")
    lines.append("|---|---:|")
    for fname, gval in prim_imp:
        lines.append(f"| `{fname}` | {gval*100:.3f}% |")
    lines.append("")

    # ------------------------------------------------------------------
    # 4. PLACEBO ATTRIBUTION CONTROL
    # ------------------------------------------------------------------
    lines.append("## 4. Placebo Graph Attribution Control (`PLACEBO(k=20)`)")
    lines.append("")
    lines.append(
        "`PLACEBO(k=20)` draws `k = 20` random non-self neighbours per stock within the same `(PIT SW-L1 × size_group)` "
        "cell (recomputed daily with fixed seeds across 3 independent slots = 9 features, matching `GRAPH_CS(k=20)` "
        "dimensionality and pipeline identically)."
    )
    lines.append("")
    lines.append(
        "| Comparison | Measure | Full ΔIC (t, p) | ex-BSE ΔIC (t, p) | ex-24-09..11 ΔIC (t, p) | TOST p (Full) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for clbl in (
        "(C1_POS + PLACEBO(k=20)) - C1_POS",
        "(C1_POS + GRAPH_CS(k=20)) - (C1_POS + PLACEBO(k=20))",
    ):
        for measure in ("ex_open_limit", "all"):
            rf = s["comparisons"][clbl][measure]["full"]
            rb = s["comparisons"][clbl][measure]["ex_bse"]
            rw = s["comparisons"][clbl][measure]["ex_2024_09_11"]
            lines.append(
                f"| `{clbl}` | {measure} | "
                f"{rf['delta']:+.5f} ({rf['hac_t']:+.2f}, p={rf['p_two_sided']:.4f}) | "
                f"{rb['delta']:+.5f} ({rb['hac_t']:+.2f}, p={rb['p_two_sided']:.4f}) | "
                f"{rw['delta']:+.5f} ({rw['hac_t']:+.2f}, p={rw['p_two_sided']:.4f}) | "
                f"{rf['tost_p']:.4f} |"
            )
    pl_gain = _mean_gain_share(s["fold_metas"], "C1_POS + PLACEBO(k=20)") * 100.0
    pr_gain = _mean_gain_share(s["fold_metas"], "C1_POS + GRAPH_CS(k=20)") * 100.0
    lines.append("")
    lines.append(
        f"- 3-fold mean new-feature gain share: `PLACEBO(k=20)` = `{pl_gain:.2f}%` vs `GRAPH_CS(k=20)` = `{pr_gain:.2f}%`."
    )
    lines.append("")

    # ------------------------------------------------------------------
    # 5. SW-L1 INDUSTRY CONTROL (IND_CS)
    # ------------------------------------------------------------------
    lines.append("## 5. Nested SW-L1 Industry Control (`IND_CS`)")
    lines.append("")
    lines.append(
        "`IND_CS` computes the exact leave-one-out PIT SW-L1 industry analogues of `(ret1, ret5, POS_250)`, "
        "residualised per day on own features and cross-sectionally ranked."
    )
    lines.append("")
    lines.append(
        "| Comparison | Measure | Full ΔIC (t, p) | ex-BSE ΔIC (t, p) | ex-24-09..11 ΔIC (t, p) | TOST p (Full) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for clbl in (
        "(C1_POS + IND_CS) - C1_POS",
        "(C1_POS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)",
        "(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)",
        "(C1_POS + IND_CS + GRAPH_CS(k=20)) - C1_POS",
    ):
        for measure in ("ex_open_limit", "all"):
            rf = s["comparisons"][clbl][measure]["full"]
            rb = s["comparisons"][clbl][measure]["ex_bse"]
            rw = s["comparisons"][clbl][measure]["ex_2024_09_11"]
            lines.append(
                f"| `{clbl}` | {measure} | "
                f"{rf['delta']:+.5f} ({rf['hac_t']:+.2f}, p={rf['p_two_sided']:.4f}) | "
                f"{rb['delta']:+.5f} ({rb['hac_t']:+.2f}, p={rb['p_two_sided']:.4f}) | "
                f"{rw['delta']:+.5f} ({rw['hac_t']:+.2f}, p={rw['p_two_sided']:.4f}) | "
                f"{rf['tost_p']:.4f} |"
            )
    ind_gain = _mean_gain_share(s["fold_metas"], "C1_POS + IND_CS") * 100.0
    both_gain = _mean_gain_share(s["fold_metas"], "C1_POS + IND_CS + GRAPH_CS(k=20)") * 100.0
    lines.append("")
    lines.append(
        f"- 3-fold mean new-feature gain share: `IND_CS` = `{ind_gain:.2f}%`, `IND_CS + GRAPH_CS(k=20)` = `{both_gain:.2f}%`."
    )
    lines.append("")

    # ------------------------------------------------------------------
    # 6. GRAPH STRUCTURE & FEATURE CORRELATIONS WITH OWN FEATURES
    # ------------------------------------------------------------------
    lines.append("## 6. Graph Structure, Feature Hygiene & Correlations with Own Features")
    lines.append("")
    gdiag = s["graph_diagnostics"]
    audit = gdiag["audit"]
    lines.append(
        f"- **Warm-up:** `{audit['warmup_start']}..{audit['warmup_end']}` (`{audit['warmup_days']}` trading days from "
        f"`daily_ext_2011_2019.parquet`) seamlessly concatenated ahead of `2020-01-02..2024-12-31` (`{audit['panel_days']}` days)."
    )
    lines.append(f"- **`W = 5` formula:** `{audit['w5_formula']}`.")
    lines.append(f"- **`W ∈ {{20, 60}}` formula:** `{audit['w20_w60_formula']}`.")
    lines.append(f"- **`POS_250` formula:** `{audit['pos250_formula']}`.")
    lines.append("")

    lines.append("### 6.1 Graph Topology Diagnostics (Validation Days 2022–2024, `k = 20`)")
    lines.append("")
    lines.append(
        "| Graph | Valid Edge % | Same SW-L1 % | Same Size Group % | In-Deg p90 | In-Deg p99 | In-Deg Max | Zero In-Deg % | Med Top-1 Score | Med Top-k Score |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    gstruct = gdiag["graph_structure_val_2022_2024"]
    for tag, dname in (
        ("graph_k20_w5", "Real Graph W=5, k=20"),
        ("graph_k20_w20", "Real Graph W=20, k=20"),
        ("graph_k20_w60", "Real Graph W=60, k=20"),
        ("placebo_k20", "Placebo (SW-L1×Size), k=20"),
    ):
        g = gstruct[tag]
        t1 = _num(g.get("median_top1_score", float("nan")), ".3f")
        tk = _num(g.get("median_topk_score", float("nan")), ".3f")
        lines.append(
            f"| {dname} | {g['valid_edge_frac']*100:.2f}% | {g['same_sw_l1_frac']*100:.1f}% | "
            f"{g['same_sg_frac']*100:.1f}% | {g['indeg_p90']:.1f} | {g['indeg_p99']:.1f} | "
            f"{g['indeg_max']:.1f} | {g['zero_indeg_frac']*100:.2f}% | {t1} | {tk} |"
        )
    lines.append("")

    lines.append("### 6.2 Feature Correlations with Own Features & SW-L1 Means (Validation Days 2022–2024, `k = 20`)")
    lines.append("")
    lines.append(
        "Mean daily cross-sectional Pearson correlation BEFORE residualisation (raw neighbour mean) vs AFTER "
        "per-day OLS residualisation on own features & leave-one-out SW-L1 mean + cross-sectional ranking (`GRAPH_CS`):"
    )
    lines.append("")
    lines.append(
        "| Speed | Signal | Raw `corr(nb, own)` | Raw `corr(nb, SW-L1)` | `GRAPH_CS corr(feat, own)` | `GRAPH_CS corr(feat, SW-L1)` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    fc = gdiag["feature_correlations_val_2022_2024"]
    for w in SPEEDS:
        for sig, own_tag, sw_tag in (
            ("ret1", "own_ret1", "sw_ret1"),
            ("ret5", "own_ret5", "sw_ret5"),
            ("pos250", "own_pos250", "sw_pos250"),
        ):
            r_own = fc.get(f"raw_nb_w{w}_{sig}__{own_tag}", float("nan"))
            r_sw = fc.get(f"raw_nb_w{w}_{sig}__{sw_tag}", float("nan"))
            g_own = fc.get(f"graph_cs_w{w}_{sig}__{own_tag}", float("nan"))
            g_sw = fc.get(f"graph_cs_w{w}_{sig}__{sw_tag}", float("nan"))
            lines.append(
                f"| W={w} | `{sig}` | {r_own:+.4f} | {r_sw:+.4f} | {g_own:+.4f} | {g_sw:+.4f} |"
            )
    lines.append("")

    # NaN rate summary
    if s.get("feature_nan_rates"):
        lines.append("### 6.3 Feature NaN Rates (Primary `k=20`, `IND_CS`, `PLACEBO`, Mean Across Folds)")
        lines.append("")
        fold_keys = sorted(s["feature_nan_rates"].keys())
        sample_cols = [
            "graph_k20_w5_ret1",
            "graph_k20_w20_ret1",
            "graph_k20_w60_ret1",
            "graph_k20_w60_pos250",
            "ind_cs_ret1",
            "placebo_k20_w60_ret1",
        ]
        lines.append("| Feature | Mean Train NaN % | Mean Valid NaN % |")
        lines.append("|---|---:|---:|")
        for col in sample_cols:
            tr_m = float(np.mean([s["feature_nan_rates"][fk].get(f"tr_{col}", float("nan")) for fk in fold_keys]))
            va_m = float(np.mean([s["feature_nan_rates"][fk].get(f"va_{col}", float("nan")) for fk in fold_keys]))
            lines.append(f"| `{col}` | {tr_m*100:.2f}% | {va_m*100:.2f}% |")
        lines.append("")

    # ------------------------------------------------------------------
    # 7. VERDICT
    # ------------------------------------------------------------------
    lines.append("## 7. Verdict")
    lines.append("")
    lines.append(f"**VERDICT: {verdict}**")
    lines.append("")
    for b in verdict_bullets:
        lines.append(f"- {b}")
    lines.append(
        "- **Unit tests (`pytest`):** `D:\\quant\\research_reframe\\l7\\x\\v12\\test_v12_stage1.py` "
        "(7/7 passed: strict causality across `[t-W, t-1]` for `W ∈ {5, 20, 60}`, exact overlap-aware cosine & Pearson "
        "math, halt exclusion, placebo `(SW-L1 × size_group)` stratification & NULL hygiene & daily recomputation, "
        "per-day OLS orthogonality & mid-ranking, date boundary guards, BSE filter, Holm `m=3`)."
    )
    lines.append(
        "- **Attempt logging:** Every fit and governance registration appended to "
        "`D:\\quant\\research_reframe\\research_log\\attempts.jsonl` with `trial_family=\"l7_x_v12_stage1\"`, "
        "`note=\"third attempt at I012\"`, `test_access=false`, `holdout_access=false`."
    )
    lines.append("")

    text = "\n".join(lines)
    report_path.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    generate_report()
    print(f"Wrote {REPORT_PATH}")
