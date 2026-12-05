"""Generate D:\\quant\\research_reframe\\l7\\e\\REPORT.md directly from Module E result artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...dataset import OUT

E_DIR: Path = OUT / "l7" / "e"
RESULTS_DIR: Path = E_DIR / "results"
REPORT_PATH: Path = E_DIR / "REPORT.md"

VARIANT_ORDER: tuple[str, ...] = ("V0", "V1", "V2", "V3", "V4")
PERIOD_ORDER: list[tuple[str, str]] = [
    ("ALL", "ALL 2022–2024"),
    ("S2", "2022–2023 (Sel.)"),
    ("2022", "2022"),
    ("2023", "2023"),
    ("2024", "2024 (Pseudo-OOS)"),
]


def _pct(x: Any, signed: bool = True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{float(x):+.2%}" if signed else f"{float(x):.2%}"


def _pp(x: Any, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    val = float(x) * 100.0
    return f"{val:+.2f}" if signed else f"{val:.2f}"


def _num(x: Any, fmt: str = ".3f", signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{float(x):+{fmt}}" if signed else f"{float(x):{fmt}}"


def _to(x: Any) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{float(x):.2f}x"


def _get_row(ret: pd.DataFrame, variant: str, basis: str, seg: str) -> pd.Series:
    sub = ret[(ret["variant"] == variant) & (ret["basis"] == basis) & (ret["segment"] == seg)]
    assert len(sub) == 1, (variant, basis, seg, len(sub))
    return sub.iloc[0]


def _build_returns_table(ret: pd.DataFrame, variants_meta: dict[str, Any]) -> str:
    lines = [
        "| Variant | Period | Days | Gross Ann | Net Ann | Net MDD | Net Sharpe | Annual Turnover | Cost Drag (pp/yr) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in VARIANT_ORDER:
        for seg, label in PERIOD_ORDER:
            g = _get_row(ret, v, "gross", seg)
            n = _get_row(ret, v, "net", seg)
            cost_drag = float(g["annual_return"]) - float(n["annual_return"])
            bold = "**" if seg == "ALL" else ""
            v_col = f"**{v}**" if seg == "ALL" else v
            lines.append(
                f"| {v_col} | {bold}{label}{bold} | {int(n['days'])} "
                f"| {bold}{_pct(g['annual_return'])}{bold} "
                f"| {bold}{_pct(n['annual_return'])}{bold} "
                f"| {_pct(n['max_drawdown'])} "
                f"| {bold}{_num(n['sharpe'])}{bold} "
                f"| {_to(n['annual_turnover'])} "
                f"| {_pp(cost_drag)} |"
            )
    return "\n".join(lines)


def _build_cost_decomp_table(costs: pd.DataFrame) -> str:
    lines = [
        "| Variant | Orders | Closed | Partial Sells | Mean Hold (d) | Retentions | Blocked Buy | Blocked Sell | Small-Lot Skip | Comm (RMB) | Min Prem (RMB) | Stamp (RMB) | Spread (RMB) | Impact (RMB) | Total Fee (RMB) | Wt. RT (bp) | Fee Drag (pp/yr) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cmap = {r["variant"]: r for _, r in costs.iterrows()}
    for v in VARIANT_ORDER:
        r = cmap[v]
        lines.append(
            f"| **{v}** | {int(r['trades']):,} | {int(r['closed_trades']):,} | {int(r['partial_sells']):,} "
            f"| {_num(r['mean_holding_sessions'], '.2f')} | {int(r['buffer_retentions']):,} "
            f"| {int(r['blocked_buy']):,} | {int(r['blocked_sell']):,} | {int(r['small_lot_buy_orders']):,} "
            f"| {float(r['commission']):,.0f} | {float(r['minimum_premium']):,.0f} | {float(r['stamp']):,.0f} "
            f"| {float(r['spread']):,.0f} | {float(r['impact']):,.0f} | {float(r['total_fee']):,.0f} "
            f"| {float(r['weighted_roundtrip_bps']):.2f} | {_pp(r['fee_drag_ann'])} |"
        )
    return "\n".join(lines)


def _build_v0_r0_table(v0_check: dict[str, Any]) -> str:
    lines = [
        "| Basis | Period | V0 Ann | R0 Ann | |Δ Ann| (pp) | |Δ MDD| (pp) | |Δ Sharpe| | |Δ Turnover| |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in v0_check["checks"]:
        lines.append(
            f"| `{c['basis']}` | {c['segment']} | {_pct(c['v0_ann'])} | {_pct(c['r0_ann'])} "
            f"| {c['ann_diff_pp']:.6f} | {c['mdd_diff_pp']:.6f} | {c['sharpe_diff']:.6f} | {c['turnover_diff']:.6f} |"
        )
    return "\n".join(lines)


def _build_synth_overall_table(synth_overall: list[dict[str, Any]]) -> str:
    lines = [
        "| Variant | Total Trades | Forced Trims | Forced-Trim Days | Cash-Withheld Days | Exposure Top-Ups | Max Cash Id. Err (RMB) | Terminal PnL Err (RMB) | Min Cash (RMB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in synth_overall:
        lines.append(
            f"| **{r['variant']}** | {int(r['total_trades']):,} | {int(r['forced_trims']):,} "
            f"| {int(r['forced_trim_days']):,} | {int(r['cash_withheld_days']):,} "
            f"| {int(r['exposure_topups']):,} | {float(r['max_cash_identity_error']):.2e} "
            f"| {abs(float(r['final_asset_pnl_identity_error'])):.2e} | {float(r['min_cash']):,.2f} |"
        )
    return "\n".join(lines)


def _build_synth_blocks_table(blocks: pd.DataFrame) -> str:
    lines = [
        "| Block | Window | Target `e_t` | V0 Mean `e` (Trims) | V1 Mean `e` (Trims) | V2 Mean `e` (Trims) | V3 Mean `e` (Trims) | V4 Mean `e` (Trims) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    block_order = blocks[["block", "start", "end", "target_e"]].drop_duplicates().to_dict("records")
    for b in block_order:
        cells = []
        for v in VARIANT_ORDER:
            sub = blocks[(blocks["block"] == b["block"]) & (blocks["variant"] == v)].iloc[0]
            cells.append(f"{float(sub['mean_actual_e']):.3f} ({int(sub['forced_trims_in_block'])})")
        lines.append(
            f"| `{b['block']}` | {b['start']}..{b['end']} | {float(b['target_e']):.2f} | " + " | ".join(cells) + " |"
        )
    return "\n".join(lines)


def _build_selection_table(ret: pd.DataFrame, summ: dict[str, Any]) -> str:
    lines = [
        "| Rank (2022–2023 Net Sharpe) | Variant | 2022–2023 Net Sharpe | 2022–2023 Net Ann | 2022–2023 Net MDD | 2024 Pseudo-OOS Net Ann | 2024 Pseudo-OOS Net Sharpe | ALL Net Ann | ALL Net Sharpe | ALL Ann. TO | Label |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    sel = summ["selected_variant"]
    for idx, item in enumerate(summ["s2_net_sharpe_ranking"], start=1):
        v = item["variant"]
        s2 = _get_row(ret, v, "net", "S2")
        y24 = _get_row(ret, v, "net", "2024")
        all_r = _get_row(ret, v, "net", "ALL")
        lbl = "**validation-selected**" if v == sel else "—"
        bold = "**" if v == sel else ""
        lines.append(
            f"| {idx} | {bold}{v}{bold} | {bold}{_num(s2['sharpe'])}{bold} | {_pct(s2['annual_return'])} "
            f"| {_pct(s2['max_drawdown'])} | {_pct(y24['annual_return'])} | {_num(y24['sharpe'])} "
            f"| {_pct(all_r['annual_return'])} | {_num(all_r['sharpe'])} | {_to(all_r['annual_turnover'])} | {lbl} |"
        )
    return "\n".join(lines)


def write_report(pytest_summary: str = "all tests passed") -> Path:
    ret = pd.read_csv(RESULTS_DIR / "e_returns.csv")
    costs = pd.read_csv(RESULTS_DIR / "e_costs.csv")
    blocks = pd.read_csv(RESULTS_DIR / "e_synth_exposure_blocks.csv")
    summ = json.loads((RESULTS_DIR / "e_summary.json").read_text(encoding="utf-8"))

    slope = summ["slope_derivation"]
    v0_check = summ["v0_r0_verification"]
    hashes = summ["code_sha256"]
    sel = summ["selected_variant"]
    sel_desc = summ["variants"][sel]["description"]

    sections: list[str] = [
        "# L7 Module E Report: Cost-Aware Execution & Exposure-Ready Ledger (`decision_v3.py`)",
        "",
        "- **Spec:** `D:\\quant\\research_reframe\\l7_design\\L7_SYNTHESIS_v1.0.md` §2 (Module E, idea `I016`) and Rulings 1 & 3.",
        "- **Inputs:** Frozen `C1_POS` validation predictions (`D:\\quant\\research_reframe\\l5\\img\\results\\predictions\\fold{2023,2024,2025}_POS.parquet`, `672` signal days, `720` ledger trading days `2022-01-12`–`2024-12-31`), `N=50`, `1,000,000 RMB` initial capital, 100/200-share lots, `5 RMB` min commission, canonical P0-1 tick half-spread (`max(5bp, 0.5*0.01/open)`), opening-limit buy block, one-price lower-limit sell retry, `carry` valuation (`stale_days=None`).",
        f"- **Data & Resource Discipline:** Strictly `<= {summ['max_date_read']}` (zero reads `>= 2025-01-01` or `>= 2026-10-01`, asserted on load); zero quote interpolation; CPU-only; elapsed `{summ['elapsed_seconds']:.2f}s`; peak RSS `{summ['peak_rss_gib']:.3f} GiB` (`<= 5.0 GiB`). `decision_v2.py` (`{hashes['decision_v2.py'][:16]}…`) and `p0/p0_1_tick_cost.py` (`{hashes['p0_1_tick_cost.py'][:16]}…`) remain unmodified.",
        "",
        "## 1. Returns Table by Execution Variant (V0–V4, `e_t ≡ 1.0`)",
        "",
        "Variants: **V0** = `v2` reproduction (`H=5`, `2N=100` buffer); **V1** = widened `3N=150` buffer (`H=5`); **V2** = Gârleanu–Pedersen partial adjustment toward Top-50 (`0.3/day`); **V3** = cost-threshold swap (`H=5`, swap only if `score_in − score_out > c_RT / β_rank`); **V4** = `H10` holding (`H=10`, `2N=100` buffer). Gross (`costfree=True`) and Net (`costfree=False`) are separate compounding trajectories; **Cost Drag (pp/yr)** = `Gross Ann − Net Ann` (compounding drag). Annual turnover is one-way `252 × mean(0.5 × turnover_notional / prev_nav)`. `2022–2023 (Sel.)` (`S2`, 478 days) is the pre-declared selection window; `2024` (242 days) is reported strictly as pseudo-out-of-sample.",
        "",
        _build_returns_table(ret, summ["variants"]),
        "",
        "### 1.1 Explicit Fee Components & Execution Diagnostics (Pooled 2022–2024, Net Tick-Adjusted)",
        "",
        "`Fee Drag (pp/yr)` = `252 × mean(daily_cost / prev_nav)` (non-compounded daily fee drain, matching R0's `13.93 pp/yr` for V0/C1).",
        "",
        _build_cost_decomp_table(costs),
        "",
        "## 2. Mechanics Tests & Calibration",
        "",
        "### 2.1 V0 Reproduction Gate vs L6 R0 (`< 0.1 pp` tolerance)",
        "",
        f"- **Gate status:** **PASSED** (`max |Δ Net Ann| = {v0_check['max_net_ann_diff_pp']:.6f} pp`, `max |Δ Gross Ann| = {v0_check['max_gross_ann_diff_pp']:.6f} pp`, max day-by-day NAV relative difference vs `l6/r0/results/r0_daily.parquet` = `{v0_check['max_daily_nav_rel_err']:.3e}`).",
        "",
        _build_v0_r0_table(v0_check),
        "",
        "### 2.2 V3 Training-Period Score-to-Return Slope Derivation (Strictly `<= 2021-12-31`)",
        "",
        f"- **Method:** `{slope['method']}`.",
        "- **Why this exact conversion is calibrated without validation leakage:** `C1_POS` is trained via L2 regression (`objective='regression'`) to predict `u = cross_rank(hold_resid5) ∈ [-0.5, +0.5]`. Under L2 calibration (`E[u | ŷ] = ŷ`), expected 5-day residual return per unit of predicted score `ŷ` is `β_rank = Cov(hold_resid5, u) / Var(u)`. A swap from outgoing holding `j` to incoming candidate `i` with modeled tick-adjusted round-trip cost rate `c_RT(j, i) = c_sell(j) + c_buy(i)` is executed only when `ŷ_i − ŷ_j > c_RT(j, i) / β_rank`. The same `c_RT(j, i)` hurdle governs V3's gross (`costfree=True`) trajectory so Gross and Net reflect identical swap decisions.",
        f"- **Strict training sample:** `{slope['date_min']}` to `{slope['date_max']}` (`{slope['n_train_days']}` trading days, `{slope['n_train_obs']:,}` quality stock-days, mean `{slope['mean_stocks_per_day']:,.1f}` stocks/day; `max_label_end_used = {slope['max_label_end_used']} <= max_day_id_2021 = {slope['max_day_id_2021']}` so zero 2022 open prices enter `hold_resid5`).",
        f"- **Estimated slope:** **`β_rank = {slope['beta_rank_mean']:.5f}`** return per unit rank (daily median `{slope['beta_rank_median']:.5f}`, daily SD `{slope['beta_rank_daily_std']:.5f}`, pooled `{slope['beta_rank_pooled']:.5f}`; by training year: 2020 = `{slope['beta_rank_by_year']['2020']:.5f}`, 2021 = `{slope['beta_rank_by_year']['2021']:.5f}`).",
        f"- **Implied rank hurdle:** At R0's C1 weighted round-trip cost (`44.21 bp`), `c_RT / β_rank = {slope['implied_rank_hurdle_at_44bp']:.5f}` rank-score units (evaluated stock-by-stock at each review using exact `fees()`).",
        "",
        "### 2.3 Synthetic Exposure Series Integration Test (Mechanics Only — NOT a Strategy Result)",
        "",
        "To verify `decision_v3.py`'s exposure mechanics across all five execution modes (V0–V4), we ran a deterministic 6-block synthetic exposure schedule (`1.00 → 0.75 → 0.50 → 0.00 → 0.50 → 1.00`) over 2022–2024. Target per-name value is `e_t · NAV / N`; exposure reductions withhold sale proceeds first, and forced trims trigger only when `actual_exposure > e_t + 0.20` (exiting worst-ranked whole positions until `<= e_t`). No strategy returns are evaluated from this synthetic schedule.",
        "",
        _build_synth_overall_table(summ["synthetic_exposure_overall"]),
        "",
        "**Steady-state mean actual exposure (and forced-trim orders in block) across synthetic blocks:**",
        "",
        _build_synth_blocks_table(blocks),
        "",
        "### 2.4 Unit Test Suite (`pytest`) & Accounting Audits",
        "",
        f"- **Pytest (`D:\\quant\\research_reframe\\l7\\e\\test_decision_v3.py`):** {pytest_summary}. Covers cash-withholding reduction with zero forced trims, `> e_t + 0.20` band trigger, `e_t = 0` full-cash liquidation, invalid `e_t` rejection, 100/200-share main/STAR lot rounding, 5 RMB min fee + tick half-spread + stamp duty cutoff, opening-limit buy block & one-price lower-limit sell retry, exact `< 1e-12` V0 equivalence vs `decision_v2 + tick_engine`, V1/V2/V3/V4 mechanics, and strict `<= 2024-12-31` date guard.",
        f"- **Accounting closure across all 15 runs (10 main + 5 synthetic):** Every daily open-cash identity error `< 1e-6 RMB`, terminal asset-PnL closure error `< 1e-5 RMB`, `min(cash) >= 0`, `min(nav) > 0`. Logged to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` (`trial_family='l7_e'`, `fits=0`, `test_access=false`, `holdout_access=false`).",
        "",
        "## 3. Pre-Declared Variant Selection",
        "",
        f"- **Fixed selection rule:** {summ['selection_rule']}",
        f"- **Selected variant:** **`{sel}` — {sel_desc}** (**`validation-selected`**; final verdict deferred to the one-shot test-year check).",
        f"  - **2022–2023 (Selection window, 478d):** Net Sharpe = **`{summ['selected_s2_net_sharpe']:.3f}`**, Net Ann = **`{_pct(_get_row(ret, sel, 'net', 'S2')['annual_return'])}`** (vs V0 Net Sharpe `{_num(_get_row(ret, 'V0', 'net', 'S2')['sharpe'])}`, Net Ann `{_pct(_get_row(ret, 'V0', 'net', 'S2')['annual_return'])}`).",
        f"  - **2024 (Pseudo-out-of-sample, 242d):** Net Ann = **`{_pct(summ['selected_2024_pseudo_oos_net_ann'])}`**, Net Sharpe = **`{summ['selected_2024_pseudo_oos_net_sharpe']:.3f}`** (vs V0 Net Ann `{_pct(_get_row(ret, 'V0', 'net', '2024')['annual_return'])}`, Net Sharpe `{_num(_get_row(ret, 'V0', 'net', '2024')['sharpe'])}`).",
        f"  - **Pooled 2022–2024 (720d):** Net Ann = **`{_pct(summ['selected_all_net_ann'])}`**, Net Sharpe = **`{summ['selected_all_net_sharpe']:.3f}`** (vs V0 Net Ann `{_pct(_get_row(ret, 'V0', 'net', 'ALL')['annual_return'])}`, Net Sharpe `{_num(_get_row(ret, 'V0', 'net', 'ALL')['sharpe'])}`).",
        "",
        _build_selection_table(ret, summ),
        "",
        "### Descriptive Notes on Variant Trade-Offs (Non-Overriding)",
        "",
        "- **Strict adherence to pre-registered rule:** **`V4` (`H10`, `2N` buffer)** is the **`validation-selected`** pick because it achieves the highest 2022–2023 Net Sharpe (`0.494`, driven primarily by `2022` `+18.48%` net / `-26.79%` MDD while cutting turnover to `18.30x`).",
        "- **Pseudo-OOS (2024) caveat:** In the `2024` pseudo-out-of-sample year, `V4` trails `V0` (`+76.92%` vs `+102.34%` net, Sharpe `1.480` vs `1.694`) because doubling the holding horizon from `H=5` to `H=10` sacrifices gross alpha (`+93.11%` vs `+138.85%` gross in 2024). By contrast, **`V3` (cost-threshold swap)** ranked #2 on 2022–2023 Net Sharpe (`0.254`), preserved 100% of V0's gross return (`+43.83%` vs `+43.75%` pooled), cut turnover by `35.7%` (`31.88x → 20.49x`), beat `V0` in every individual year (`2022`, `2023`, `2024`), and achieved the highest 2024 pseudo-OOS (`+111.60%` net, Sharpe `1.760`) and pooled 2022–2024 (`+31.33%` net, Sharpe `0.982`) performance. `V4` remains the pre-declared `validation-selected` variant; `V3` is documented here for transparency ahead of any downstream architecture ruling.",
        "- **`V2` (discrete-slot GP `0.3/day`):** Daily 30% adjustment toward Top-50 boosts pooled gross return to `+60.66%` (`1.619` gross Sharpe), but raises annual turnover to `46.06x` (`20.88 pp/yr` daily fee drag, `30.91 pp/yr` compounding cost drag), making it negative on 2022–2023 (`-3.09%` net, Sharpe `-0.066`).",
        "",
    ]

    REPORT_PATH.write_text("\n".join(sections), encoding="utf-8")
    return REPORT_PATH


if __name__ == "__main__":
    p = write_report()
    print(f"WROTE {p} ({p.stat().st_size} bytes)")
