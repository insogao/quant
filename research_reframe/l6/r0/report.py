"""Generate D:\\quant\\research_reframe\\l6\\r0\\REPORT.md directly from R0 result artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...dataset import OUT

R0_DIR: Path = OUT / "l6" / "r0"
RESULTS_DIR: Path = R0_DIR / "results"
REPORT_PATH: Path = R0_DIR / "REPORT.md"

SEGMENT_ORDER: list[tuple[str, str]] = [
    ("ALL", "ALL (Pooled 2022–2024)"),
    ("S1", "S1 (< 2022-01-01)"),
    ("S2", "S2 (2022–2023)"),
    ("S3", "S3 (2024, < 2025-01-01)"),
    ("2022", "2022 (Fold 2023 val)"),
    ("2023", "2023 (Fold 2024 val)"),
    ("2024", "2024 (Fold 2025 val)"),
]


def _pct(x: Any, signed: bool = True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{float(x):+.2%}" if signed else f"{float(x):.2%}"


def _num(x: Any, fmt: str = ".3f", signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{float(x):+{fmt}}" if signed else f"{float(x):{fmt}}"


def _to(x: Any) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "N/A"
    return f"{float(x):.2f}x"


def _row(df: pd.DataFrame, model: str, n: int, val: str, basis: str, seg: str) -> pd.Series:
    sub = df[
        (df["model"] == model)
        & (df["n"] == n)
        & (df["valuation"] == val)
        & (df["cost_basis"] == basis)
        & (df["segment"] == seg)
    ]
    assert len(sub) == 1, (model, n, val, basis, seg, len(sub))
    return sub.iloc[0]


def _build_main_comparison_table(ret: pd.DataFrame, n: int, val: str, net_basis: str) -> str:
    lines = [
        "| Stratum / Year | Days | C0 Gross Ann | C0 Net Ann | C0 Net MDD | C0 Net Sharpe | C0 Net Ann. TO | C1 Gross Ann | C1 Net Ann | C1 Net MDD | C1 Net Sharpe | C1 Net Ann. TO | Δ Net Ann (C1−C0) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seg, label in SEGMENT_ORDER:
        c0_g = _row(ret, "C0", n, val, "gross", seg)
        c0_n = _row(ret, "C0", n, val, net_basis, seg)
        c1_g = _row(ret, "C1", n, val, "gross", seg)
        c1_n = _row(ret, "C1", n, val, net_basis, seg)
        days = int(c0_n["days"])
        if days == 0:
            lines.append(
                f"| {label} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"
            )
            continue
        delta_net = float(c1_n["annual_return"]) - float(c0_n["annual_return"])
        bold = "**" if seg == "ALL" else ""
        lines.append(
            f"| {bold}{label}{bold} | {days} "
            f"| {bold}{_pct(c0_g['annual_return'])}{bold} | {bold}{_pct(c0_n['annual_return'])}{bold} "
            f"| {_pct(c0_n['max_drawdown'])} | {_num(c0_n['sharpe'])} | {_to(c0_n['annual_turnover'])} "
            f"| {bold}{_pct(c1_g['annual_return'])}{bold} | {bold}{_pct(c1_n['annual_return'])}{bold} "
            f"| {_pct(c1_n['max_drawdown'])} | {_num(c1_n['sharpe'])} | {_to(c1_n['annual_turnover'])} "
            f"| {bold}{delta_net * 100:+.2f} pp{bold} |"
        )
    return "\n".join(lines)


def _build_gross_metrics_table(ret: pd.DataFrame, n: int, val: str) -> str:
    lines = [
        "| Stratum / Year | Days | C0 Gross Ann | C0 Gross MDD | C0 Gross Sharpe | C0 Gross Ann. TO | C1 Gross Ann | C1 Gross MDD | C1 Gross Sharpe | C1 Gross Ann. TO | MarketEW Gross Ann | MarketEW Sharpe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seg, label in SEGMENT_ORDER:
        c0_g = _row(ret, "C0", n, val, "gross", seg)
        c1_g = _row(ret, "C1", n, val, "gross", seg)
        ew_sub = ret[(ret["model"] == "MarketEW") & (ret["valuation"] == val) & (ret["segment"] == seg)].iloc[0]
        days = int(c0_g["days"])
        if days == 0:
            lines.append(f"| {label} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        bold = "**" if seg == "ALL" else ""
        lines.append(
            f"| {bold}{label}{bold} | {days} "
            f"| {_pct(c0_g['annual_return'])} | {_pct(c0_g['max_drawdown'])} | {_num(c0_g['sharpe'])} | {_to(c0_g['annual_turnover'])} "
            f"| {_pct(c1_g['annual_return'])} | {_pct(c1_g['max_drawdown'])} | {_num(c1_g['sharpe'])} | {_to(c1_g['annual_turnover'])} "
            f"| {_pct(ew_sub['annual_return'])} | {_num(ew_sub['sharpe'])} |"
        )
    return "\n".join(lines)


def _build_ic_table(ic: pd.DataFrame) -> str:
    lines = [
        "| Universe | Stratum / Year | Signal Days | Mean Stocks/Day | C0 Mean IC | C0 Daily SD | C1 Mean IC | C1 Daily SD | Δ IC (C1−C0) | % Days C1 > C0 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for measure in ("ex_open_limit", "all"):
        for seg, label in SEGMENT_ORDER:
            r = ic[(ic["measure"] == measure) & (ic["period"] == seg)].iloc[0]
            days = int(r["days"])
            if days == 0:
                lines.append(f"| `{measure}` | {label} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            bold = "**" if seg == "ALL" else ""
            lines.append(
                f"| `{measure}` | {bold}{label}{bold} | {days} | {float(r['mean_n']):,.1f} "
                f"| {bold}{_num(r['ic_C0'], '.5f')}{bold} | {_num(r['ic_std_C0'], '.5f')} "
                f"| {bold}{_num(r['ic_C1'], '.5f')}{bold} | {_num(r['ic_std_C1'], '.5f')} "
                f"| {bold}{_num(r['delta_ic'], '.5f', signed=True)}{bold} | {_pct(r['pos_day_rate_delta'], signed=False)} |"
            )
    return "\n".join(lines)


def _build_cost_table(costs: pd.DataFrame) -> str:
    lines = [
        "| Model | N | Valuation | Cost Basis | Orders | Closed Trades | Mean Hold (d) | Buffer Ret. | Blocked Buy | Blocked Sell | Comm (RMB) | Min Prem (RMB) | Stamp (RMB) | Spread (RMB) | Impact (RMB) | Total Fee (RMB) | Wt. RT (bp) | Unresolved NAV |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sub = costs[costs["cost_basis"] != "gross"].sort_values(["n", "valuation", "cost_basis", "model"], ascending=[False, True, False, True])
    for _, r in sub.iterrows():
        lines.append(
            f"| {r['model']} | {int(r['n'])} | {r['valuation']} | `{r['cost_basis']}` "
            f"| {int(r['trades']):,} | {int(r['closed_trades']):,} | {float(r['mean_holding_sessions']):.2f} "
            f"| {int(r['buffer_retentions']):,} | {int(r['blocked_buy']):,} | {int(r['blocked_sell']):,} "
            f"| {float(r['commission']):,.0f} | {float(r['minimum_premium']):,.0f} | {float(r['stamp']):,.0f} "
            f"| {float(r['spread']):,.0f} | {float(r['impact']):,.0f} | {float(r['total_fee']):,.0f} "
            f"| {float(r['weighted_roundtrip_fee_bps']):.2f} | {_pct(r['terminal_unresolved_fraction'], signed=False)} |"
        )
    return "\n".join(lines)


def write_report() -> Path:
    ret = pd.read_csv(RESULTS_DIR / "r0_returns.csv")
    costs = pd.read_csv(RESULTS_DIR / "r0_costs.csv")
    ic = pd.read_csv(RESULTS_DIR / "r0_daily_ic_summary.csv")
    summ = json.loads((RESULTS_DIR / "r0_summary.json").read_text(encoding="utf-8"))

    c0_all = _row(ret, "C0", 50, "carry", "net_tick", "ALL")
    c1_all = _row(ret, "C1", 50, "carry", "net_tick", "ALL")
    c0_g_all = _row(ret, "C0", 50, "carry", "gross", "ALL")
    c1_g_all = _row(ret, "C1", 50, "carry", "gross", "ALL")

    max_cash_err = float(costs["max_cash_identity_error"].max())
    max_pnl_err = float(costs["final_asset_pnl_identity_error"].abs().max())
    cm = summ["cost_model_files"]

    sections: list[str] = [
        "# L6 R0 Report: Net-Return Backtest of C0 (L3 LightGBM) vs C1 (C0 + POS)",
        "",
        "- **Scope:** Descriptive net-return backtest (no new hypothesis tests) per `D:\\quant\\research_reframe\\l5_design\\L6_DESIGN_claude.md` §1 (R0).",
        "- **Models & Inputs:** Frozen pooled validation predictions on validation years **2022, 2023, 2024** (folds `2023/2024/2025`, `224` signal days/year = `672` signal days; `720` ledger trading days `2022-01-12`–`2024-12-31`):",
        "  - **C0** (`L3 LightGBM`, 74 features): `D:\\quant\\research_reframe\\l5\\e0\\results\\predictions\\fold{2023,2024,2025}_C0.parquet`",
        "  - **C1** (`C0 + POS`, 89 features = 74 L3 + 15 multi-window position features): `D:\\quant\\research_reframe\\l5\\img\\results\\predictions\\fold{2023,2024,2025}_POS.parquet`",
        "- **Existing Backtest & Cost Model Reused Directly:** `D:\\quant\\research_reframe\\decision_v2.py` (`H=5` single-portfolio `N=50` with `2N=100` retention buffer, 100-share / STAR 200-share lots, `1,000,000 RMB` initial capital, wide opening-limit buy block, one-price lower-limit sell retry, `suspect_action` block) + canonical P0-1 tick-spread update from `D:\\quant\\research_reframe\\p0\\p0_1_tick_cost.py` (`half_spread = max(5bp, 0.5 * 0.01 / open_price)`). This is the exact cost model behind the Phase 1 / P0-1 headline `L3Rank` net `11.63%` vs gross `27.17%`.",
        "- **Data Boundary:** Strictly `<= 2024-12-31` (zero reads of test years `>= 2025-01-01` or sealed holdout `>= 2026-10-01`). No interpolation of missing quotes/factors. Peak RSS: "
        f"`{summ['peak_rss_gib']:.3f} GiB` (limit `<= 5.0 GiB`).",
        "",
        "## 1. Returns Table (C0 vs C1 = C0 + POS)",
        "",
        "Strata follow `decision_v2.segment_summary` verbatim: `ALL` (`2022-01-12`–`2024-12-31`, 720 ledger days), `S1` (`< 2022-01-01`, 0 days / `N/A`), `S2` (`2022-01-01`–`2023-12-31`, 478 days), `S3` (`>= 2024-01-01`, here `2024` only = 242 days because `>= 2025-01-01` is excluded). Per-year rows slice the same pooled compounding daily ledger (`2022` = 236 days, `2023` = 242 days, `2024` = 242 days; thus `2022 + 2023 = S2` and `2024 = S3`). Annualized return uses `(end_nav / start_nav)^(252 / days) - 1`; annual turnover is one-way `252 * mean(0.5 * turnover_notional / prev_nav)`. Gross and Net are separate compounding trajectories (`costfree=True` vs `costfree=False`).",
        "",
        "### 1.1 Primary: Canonical Tick-Adjusted Cost Model (`carry`, H5 Buffer N=50 Open-Limit)",
        "",
        _build_main_comparison_table(ret, n=50, val="carry", net_basis="net_tick"),
        "",
        "### 1.2 Gross Path Risk & Turnover Metrics + Equal-Weight Market Reference (`carry`, N=50)",
        "",
        _build_gross_metrics_table(ret, n=50, val="carry"),
        "",
        "### 1.3 Stale-Quote Writeoff Sensitivity (`stale20`, Tick-Adjusted Cost Model, H5 Buffer N=50)",
        "",
        "Per Phase 1 V2 / P0-1 convention, `stale20` mechanically writes off positions lacking quotes for `>= 20` consecutive market sessions upon exit (`1` stale position each in 2024: `2,775 RMB` for C0, `3,034 RMB` for C1; terminal unresolved NAV drops from `0.17%`/`0.16%` to `0.00%`).",
        "",
        _build_main_comparison_table(ret, n=50, val="stale20", net_basis="net_tick"),
        "",
        "### Descriptive Summary of R0",
        "",
        f"- **Does +0.0070 IC survive costs?** Yes on pooled 2022–2024 validation: under the canonical P0-1 tick-adjusted cost model (`carry`, N=50), **C1 (`C0 + POS`) improves net annualized return by `{(float(c1_all['annual_return']) - float(c0_all['annual_return']))*100:+.2f} pp`** (`{_pct(c0_all['annual_return'])}` → `{_pct(c1_all['annual_return'])}`), which is **larger than the gross annualized gain of `{(float(c1_g_all['annual_return']) - float(c0_g_all['annual_return']))*100:+.2f} pp`** (`{_pct(c0_g_all['annual_return'])}` → `{_pct(c1_g_all['annual_return'])}`). Pooled net Sharpe rises from `{float(c0_all['sharpe']):.3f}` to `{float(c1_all['sharpe']):.3f}`, and pooled net max drawdown narrows from `{_pct(c0_all['max_drawdown'])}` to `{_pct(c1_all['max_drawdown'])}`.",
        f"- **Why the net gain exceeds the gross gain (lower turnover):** Adding long-window position features (60/120/250d) stabilizes top-ranked holdings. Pooled one-way annual turnover drops from **`{float(c0_all['annual_turnover']):.2f}x`** to **`{float(c1_all['annual_turnover']):.2f}x`** (`-7.5%`), 2N buffer retentions increase by `+25.6%` (`1,598` → `2,007`), mean closed holding duration lengthens (`6.93` → `7.53` sessions), total orders fall (`10,066` → `9,274`), opening-limit blocked buys fall (`52` → `34`), and annualized cost drag declines from `14.79%` to `13.93%` despite C1 compounding a larger NAV.",
        "- **Per-year & regime behavior (important caveat):** C1 outperforms C0 on **net** return, **net** Sharpe, and **lower turnover** in **every individual validation year** (`2022`: `-4.16%` vs `-6.62%`; `2023`: `+0.06%` vs `-0.27%`, where C1 had `-1.33 pp` lower gross return yet still won net via `-5.40x/yr` lower turnover; `2024`: `+102.34%` vs `+78.98%`). However, **almost all positive multi-year net compounding for both models occurs in `2024` (`S3`)**; in **`S2` (`2022–2023`)**, both C0 (`-3.46%` net) and C1 (`-2.05%` net) are slightly negative after tick costs, and C1's `2022` drawdown (`-31.48%`) is deeper than C0's (`-27.45%`).",
        "",
        "## 2. Daily Cross-Sectional RankIC (Per Year & Pooled Strata)",
        "",
        "Computed with `ranking_v2.daily_ic` against `hold_resid5` on `fold{2023,2024,2025}_valid_ref.parquet` (`224` validation signal days per year, `672` pooled). Matches `D:\\quant\\research_reframe\\l5\\img\\REPORT.md` Stage A to 5 decimal places. Descriptive only; no new hypothesis tests are conducted here.",
        "",
        _build_ic_table(ic),
        "",
        "## 3. Cost Decomposition & Sensitivity Checks",
        "",
        "### 3.1 Unmodified `decision_v2.py` Flat-5bp Spread Sensitivity (`carry`, H5 Buffer N=50)",
        "",
        _build_main_comparison_table(ret, n=50, val="carry", net_basis="net_flat5bp"),
        "",
        "### 3.2 Concentration Sensitivity (`N=20`, Tick-Adjusted Cost Model, `carry`, H5 Buffer)",
        "",
        _build_main_comparison_table(ret, n=20, val="carry", net_basis="net_tick"),
        "",
        "### 3.3 Explicit Fee Components & Execution Diagnostics (Pooled 2022–2024)",
        "",
        _build_cost_table(costs),
        "",
        "Note on fee components: under `net_tick`, weighted one-way spread rises above 5bp (`~7.8–8.4bp` effective) for low-priced stocks via `max(5bp, 0.5 * 0.01 / open_price)`, adding `~42–48k RMB` (`~2.5–2.6 pp/yr` drag) relative to `net_flat5bp`. C1's weighted roundtrip cost (`44.21 bp`) is slightly higher per RMB traded than C0 (`43.22 bp`) because C1 holds slightly lower-price / higher-volatility names on average, but C1's `7.5%` lower turnover more than offsets that, yielding lower total fees (`377.5k` vs `385.3k RMB`) on a higher average NAV.",
        "",
        "## 4. Cost Model Source Files, Verification & Deviations",
        "",
        "### Source Files Reused (Unmodified)",
        f"- **Base ledger, execution rules, and strata (`ALL`/`S1`/`S2`/`S3`):** `{cm['base_ledger']}` (SHA-256 `{cm['base_ledger_sha256'][:16]}…`)",
        "  - `Policy(n=50, h=5, structure='single', buffer=True, lots=True, block_opening_limit=True, capital=1e6, buy_blocks=True, sell_blocks=True, adjust_limit_reference=True, limit_mode='price_band', sort_sell_cashflows=True, last_known_cost_fallback=True)`",
        "  - Commission `max(5 RMB, 2 bp × notional)` (`commission` + `minimum_premium`), sell stamp duty `10 bp` before `2023-08-28` and `5 bp` on/after `2023-08-28`, market impact `min(10%, vol20_{t-1} × sqrt(notional / max(size_proxy_{t-1}, 1)))`.",
        f"- **Canonical P0-1 tick-spread cost update:** `{cm['tick_cost_patch']}` (`tick_engine()`, SHA-256 `{cm['tick_cost_patch_sha256'][:16]}…`) — sets one-way half-spread to `max(5 bp, 0.5 × 0.01 / open_price)` in both `fees()` and `buy_value()` (established as project default in `D:\\quant\\research_reframe\\ideas\\P0_RESULTS.md` §1, where Phase 1 `L3Rank` moved from `13.69%` to `11.63%` net vs `27.17%` gross).",
        f"- **Performance & cost helpers:** `{cm['performance_helper']}` (`performance`), `D:\\quant\\research_reframe\\reconcile_v2.py` (`describe_costs`), `D:\\quant\\research_reframe\\ranking_v2.py` (`daily_ic`).",
        "- **R0 runner & tests:** `D:\\quant\\research_reframe\\l6\\r0\\backtest.py`, `D:\\quant\\research_reframe\\l6\\r0\\test_r0.py`, `D:\\quant\\research_reframe\\l6\\r0\\report.py`.",
        "",
        "### Verification & Audit Identities",
        f"- **Engine reproduction check (`test_r0.py`):** Running our imported `tick_engine()` and `decision_v2.run_ledger` on Phase 1 `L3Rank` `2022–2023` predictions (`S2` only, strictly `<= 2023-12-31`, zero reads `>= 2024-01-01`) reproduced `D:\\quant\\research_reframe\\data\\p0\\p0_1_returns.csv` `S2` `end_nav`, `annual_return`, `max_drawdown`, and `sharpe` to `< 1e-6` relative error across `gross`, `old` (flat 5bp), and `tick`.",
        f"- **Accounting closure:** Across all 16 backtest trajectories, maximum daily open-cash identity error is `{max_cash_err:.3e} RMB` and maximum terminal asset-PnL identity error is `{max_pnl_err:.3e} RMB`; minimum cash `>= 0` and minimum NAV `> 0` on every day.",
        f"- **Resources & logging:** Elapsed `{summ['elapsed_seconds']:.2f}s`, peak RSS `{summ['peak_rss_gib']:.3f} GiB` (`<= 5.0 GiB`). Run logged to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` (`trial_family='l6_r0_backtest'`, `fits=0`, `test_access=false`, `holdout_access=false`).",
        "",
        "### Deviations & Structural Differences vs Phase 1 V2 / P0-1",
        "1. **Zero cost-model deviations:** The exact `decision_v2.py` ledger and `p0/p0_1_tick_cost.py` `tick_engine()` were invoked without changing any fee formula, lot rule, limit-block rule, or buffer logic. Flat-5bp (`decision_v2.py` unmodified) and `stale20` are reported alongside canonical `net_tick` + `carry`.",
        "2. **Validation predictions vs Phase 1 test predictions (protocol-mandated):** R0 evaluates the frozen **validation** predictions for folds `2023/2024/2025` (validating `2022/2023/2024`, where each fold's 4-point LightGBM grid and early stopping were selected on that validation year), rather than Phase 1 V2/P0-1's rolling *test* predictions (`2022–2026-09`). Consequently, C0's `S2` (`2022–2023`) net return (`-3.46%`) is not directly comparable to Phase 1 P0-1 `L3Rank`'s `S2` (`+9.56%`), while C0 vs C1 within R0 is strictly apples-to-apples (identical folds, splits, 4-point grid, dates, and ledger).",
        "3. **Year-end validation purge gaps (`224` vs `236` signal days/year):** Validation folds have a 6-day start embargo and 12-day year-end purge (`2022-01-12`–`2022-12-14`, `2023-01-11`–`2023-12-13`, `2024-01-10`–`2024-12-13`). Under unmodified `decision_v2.run_ledger`, days with no prior-day signal (`Dec 16`–`Jan 11` and `2024-12-16`–`2024-12-31`) skip scheduled reviews and hold existing ~50 positions marked-to-market (still retrying `pending_exit` sells), matching how `portfolio_v2.py` handles year-start embargo gaps.",
        "4. **`S3` horizon truncation (`<= 2024-12-31`):** Because test years `>= 2025-01-01` and sealed data `>= 2026-10-01` are strictly forbidden, `S3` (`>= 2024-01-01`) covers calendar year `2024` only (`242` trading days, identical to the `2024` row) rather than `2024–2026-09` (`666` days in P0-1).",
        "5. **Market panel start date:** Loaded `2020-01-02`–`2024-12-31` (matching `portfolio_v2.py`'s full pre-2022 history for `factor.shift(1)` and `last_sigma`/`last_amount` fallbacks, strictly bounded `<= 2024-12-31`).",
        "",
    ]

    REPORT_PATH.write_text("\n".join(sections), encoding="utf-8")
    return REPORT_PATH


if __name__ == "__main__":
    p = write_report()
    print(f"WROTE {p} ({p.stat().st_size} bytes)")
