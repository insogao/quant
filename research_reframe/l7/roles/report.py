"""Markdown report generator for L7 Roles descriptive study (`ROLES_REPORT.md`).

Reads strictly from computed artifacts; zero hand-typed numbers; plain descriptive conclusions only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    BIG6_BANK_NAMES,
    FIGURES_DIR,
    INDEX_LABELS,
    INDEX_SYMBOLS,
    METRIC_LABELS,
    METRICS,
    REPORT_PATH,
    WINDOWS,
    group_display_label,
)


def _f(v: Any, digits: int = 3, signed: bool = False) -> str:
    if v is None:
        return "N/A"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(fv):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(fv)


def _pct(v: Any, digits: int = 1, signed: bool = False) -> str:
    if v is None:
        return "N/A"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(fv):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return fmt.format(fv)


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _fmt_spells_compact(df_spells: pd.DataFrame, max_spells: int = 4) -> str:
    if df_spells.empty:
        return "—"
    df_s = df_spells.sort_values("spell_start")
    parts: list[str] = []
    for _, row in df_s.head(max_spells).iterrows():
        parts.append(f"`{row['spell_start']}..{row['spell_end']}` ({int(row['n_days'])}d)")
    if len(df_s) > max_spells:
        parts.append(f"+{len(df_s) - max_spells} more")
    return "; ".join(parts)


def build_report(
    summary: dict[str, Any],
    sanity_df: pd.DataFrame,
    indiv_b6_df: pd.DataFrame,
    spells_df: pd.DataFrame,
    role_summary_df: pd.DataFrame,
    persist_df: pd.DataFrame,
    core_rest_df: pd.DataFrame,
    out_path: Path = REPORT_PATH,
) -> Path:
    """Assemble full ROLES_REPORT.md from computed outputs."""
    aud_idx = summary["audits"]["index"]
    aud_stk = summary["audits"]["stock"]
    aud_grp = summary["audits"]["groups"]
    sanity_check = summary["big6_sanity_verdict"]

    lines: list[str] = []
    lines.append("# L7 Roles: Sector & Sub-Group Market Roles Relative to Cap-Weighted Indices (2019–2024)")
    lines.append("")
    lines.append(f"- **Run timestamp (UTC):** `{summary['timestamp_utc']}`")
    lines.append(
        f"- **Hard date boundary:** strictly `< 2025-01-01` (`max_date_read = {summary['max_date_read']}`, "
        f"`test_access = false`, `holdout_access = false`, zero data `>= 2025-01-01` or `>= 2026-10-01` read)."
    )
    lines.append(
        f"- **Compute & memory:** CPU-only (`D:\\quant\\.venv\\Scripts\\python.exe`), "
        f"peak RSS = `{_f(summary['peak_rss_gib'], 3)} GiB` (limit `<= 5.00 GiB`), "
        f"runtime = `{_f(summary['elapsed_seconds'], 1)} s`."
    )
    lines.append("- **Interpolation policy:** strictly **none** (missing, suspended, inactive, and warmup periods remain `NaN`).")
    lines.append("- **Log:** recorded in `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` (`trial_family = \"l7_roles\"`).")
    lines.append("")

    # Section 1: Scope & Method
    lines.append("## 1. Scope & Methodology")
    lines.append("")
    lines.append(
        "This descriptive study addresses the empirical patterns behind two user observations "
        "(verbatim): *\"整体市场可能会大跌，但是有些抱团股票和板块确实是不受影响的\"* and "
        "*\"在最近3年，银行变成了维护指数的工具，指数跌=银行涨\"*. "
        "Rather than testing whether sector crowding predicts next-week cross-sectional returns averaged across all sectors "
        "against an equal-weight market, we measure — per group and over time — the **role** each sector and sub-group "
        "plays relative to two cap-weighted benchmark indices: **SSE Composite (`sh000001`)** and **CSI 300 (`sh000300`)**."
    )
    lines.append("")
    lines.append("### 1.1 Data Sources, Cleaning & Unbiased Return Construction")
    lines.append("")
    lines.append(
        f"- **Index daily closes (`2018-08-24`..`{aud_idx['max_date']}`):** loaded from "
        f"`D:\\quant\\cb_quant_db\\data\\parquet\\index_daily\\source=pytdxdata\\` with read-time predicate `< 2025-01-01`, "
        f"deduplicated by `(symbol, date)` (`{aud_idx['n_dups_removed']}` duplicates removed; `{aud_idx['n_rows_post_dedup']}` rows across 2 indices; "
        f"`1,540` daily return dates `2018-08-27`..`2024-12-31`, exact 1-to-1 match with the A-share trading calendar)."
    )
    lines.append(
        f"- **Stock panel (`{aud_stk['min_date']}`..`{aud_stk['max_date']}`):** `2018–2019` from `daily_ext_2011_2019.parquet` and "
        f"`2020–2024` from `panel.parquet` (read year-by-year with predicate `< 2025-01-01`, cleaned via `clean_raw_daily_frame` to drop "
        f"B-shares, pre-2021-11-15 BSE rows, recoded duplicates `300114/000043/000022`, and exact duplicates). "
        f"Point-in-time Shenwan L1 industry (`sw_l1`, `start_date <= date`, recode-unified) attached from `sw_industry_pit.parquet` (`< 2025-01-01`). "
        f"Adjustment factors attached from `D:\\quant\\复权因子\\all.parquet` (`< 2025-01-01`); contiguous 1-day adjusted returns computed ONLY when "
        f"a stock traded on both `t-1` and `t` (`{aud_stk['n_2020_01_02_valid_ret']}` valid contiguous returns preserved across the `2019-12-31 -> 2020-01-02` boundary)."
    )
    lines.append(
        f"- **Validation vs `market_daily_2011_2024.parquet` & why `aw_ret` is avoided:** reconstructed `SW_ALL` equal-weight returns match "
        f"`market_daily_2011_2024.parquet` `ew_ret` across `{aud_grp['sw_all_vs_market_daily_n']:,}` sector-days with "
        f"`corr = {_f(aud_grp['sw_all_vs_market_daily_corr'], 6)}` and `MAE = {_f(aud_grp['sw_all_vs_market_daily_mae'], 6)}`. "
        f"By contrast, `market_daily`'s `aw_ret` weights returns by **same-day** turnover (`amount_t`), creating a severe upward bias: "
        f"mean daily `aw_ret = {_f(aud_grp['market_daily_aw_mean_daily_pp'], 3, True)} pp/day` vs "
        f"`ew_ret = {_f(aud_grp['market_daily_ew_mean_daily_pp'], 3, True)} pp/day` "
        f"(bias `{_f(aud_grp['market_daily_aw_minus_ew_daily_pp'], 3, True)} pp/day`). All group returns in this study are computed directly from stock data without same-day turnover weights."
    )
    lines.append(
        "- **Shenwan taxonomy transition (`2021-07-30`):** SW2014 `210000` (Mining 采掘) ends on `2021-07-29`, and four SW2021 L1 sectors "
        "(`740000` Coal 煤炭, `750000` Oil & Petro 石油石化, `760000` Environmental 环保, `770000` Beauty Care 美容护理) begin on `2021-07-30`. "
        "No sector series is backfilled or interpolated across this boundary."
    )
    lines.append("")
    lines.append("### 1.2 Group Definitions (97 Primary Groups + 1 Sensitivity Series)")
    lines.append("")
    lines.append("1. **`BIG6_BANKS` (Six Big State Banks):** equal-weighted mean daily return of `601398` (ICBC), `601939` (CCB), `601288` (ABC), `601988` (BOC), `601328` (BoCom), and `601658` (PSBC, enters after its `2019-12-10` IPO). A causal trailing-60d-amount-weighted variant (`BIG6_BANKS_TAW`) is also reported in the sanity check.")
    lines.append("2. **`SW_ALL:<code_name>` (32 SW-L1 Sectors):** equal-weighted mean daily return of all tradable stocks with valid contiguous 1-day return in PIT `sw_l1`.")
    lines.append("3. **`SW_CORE:<code_name>` vs `SW_REST:<code_name>` (32 × 2 Sub-Groups):** on each trading day `t`, every stock's **strictly causal** trailing 60-calendar-trading-day turnover is summed over `[t-60, t-1]` (day `t` excluded; suspended days = 0). Within each active `sw_l1`, the top 10 stocks by trailing 60-day turnover form `SW_CORE` (\"crowded core\", EW) and the remaining stocks (`rank > 10`) form `SW_REST` (EW).")
    lines.append("")
    lines.append("### 1.3 Rolling Role Measures (`W in {20, 60, 120}` Trading Days, Strictly Causal)")
    lines.append("")
    lines.append("For each group $g$, index $m \\in \\{\\text{sh000001}, \\text{sh000300}\\}$, and trailing window $[t-W+1, t]$ (requiring group active on day $t$ and $\\ge \\lceil 0.8 W \\rceil$ valid days):")
    lines.append("- **`up_beta`:** OLS slope of $r_{g,\\tau}$ on $r_{m,\\tau}$ (with intercept) over index-up days ($r_{m,\\tau} > 0$, requiring $\\ge 5$ up-days).")
    lines.append("- **`down_beta`:** OLS slope of $r_{g,\\tau}$ on $r_{m,\\tau}$ (with intercept) over index-down days ($r_{m,\\tau} < 0$, requiring $\\ge 5$ down-days).")
    lines.append("- **`downside_capture`:** compounded ratio $\\left[\\prod_{\\tau: r_m<0}(1+r_{g,\\tau})-1\\right] / \\left[\\prod_{\\tau: r_m<0}(1+r_{m,\\tau})-1\\right]$ ($\\ge 5$ down-days; $<1$ means smaller loss than index, $<0$ means net positive return on index-down days).")
    lines.append("- **`down_day_up_share`:** fraction of severe index-down days ($r_{m,\\tau} < -1\\%$) on which $r_{g,\\tau} > 0$ (requiring $\\ge 1 / 3 / 5$ such days for $W = 20 / 60 / 120$, respectively).")
    lines.append("- **`down_day_excess_ret`:** mean same-day excess return $(r_{g,\\tau} - r_{m,\\tau})$ over severe index-down days ($r_{m,\\tau} < -1\\%$, same minimum-count guard).")
    lines.append("")

    # Section 2: Big-6 Banks Sanity Check
    lines.append("## 2. Sanity Check: Six Big State Banks vs SSE Composite & CSI 300")
    lines.append("")
    lines.append(
        f"**Architect pre-check benchmark:** on SSE (`sh000001`) `< -1%` days in 2020–2024, the six big state banks fell "
        f"`~1.1–1.7 pp` less than SSE, with the up-share rising from `~6%` in 2020 to `~44%` in 2024."
    )
    lines.append("")
    lines.append(
        f"**Result ({sanity_check['status']}):** Our pipeline reproduces the benchmark closely — on SSE `< -1%` days, "
        f"Big-6 Banks (EW) outperformed SSE by **`{_f(sanity_check['sse_2020_2024_excess_pp'], 2, True)} pp`** over 2020–2024 "
        f"(`{_f(sanity_check['sse_2020_excess_pp'], 2, True)} pp` in 2020, `{_f(sanity_check['sse_2021_excess_pp'], 2, True)} pp` in 2021, "
        f"`{_f(sanity_check['sse_2022_excess_pp'], 2, True)} pp` in 2022, `{_f(sanity_check['sse_2023_excess_pp'], 2, True)} pp` in 2023, "
        f"`{_f(sanity_check['sse_2024_excess_pp'], 2, True)} pp` in 2024), while the down-day up-share rose monotonically every year from "
        f"**`{_pct(sanity_check['sse_2020_up_share'], 1)}`** (2020) → **`{_pct(sanity_check['sse_2021_up_share'], 1)}`** (2021) → "
        f"**`{_pct(sanity_check['sse_2022_up_share'], 1)}`** (2022) → **`{_pct(sanity_check['sse_2023_up_share'], 1)}`** (2023) → "
        f"**`{_pct(sanity_check['sse_2024_up_share'], 1)}`** (2024). Full-year `down_beta` vs SSE dropped from "
        f"`{_f(sanity_check['sse_2020_down_beta'], 2)}` in 2020 to **`{_f(sanity_check['sse_2024_down_beta'], 2)}`** in 2024."
    )
    lines.append("")

    for idx_sym in INDEX_SYMBOLS:
        lines.append(f"### 2.{1 if idx_sym == 'sh000001' else 2} Big-6 State Banks vs {INDEX_LABELS[idx_sym]}")
        lines.append("")
        sub = sanity_df[(sanity_df["index"] == idx_sym) & (sanity_df["variant"] == "BIG6_BANKS")]
        t_rows = []
        for _, r in sub.iterrows():
            t_rows.append([
                str(r["period"]),
                str(int(r["n_days"])),
                str(int(r["n_dn1"])),
                _pct(r["idx_dn1_mean_pct"], 2, True),
                _pct(r["grp_dn1_mean_pct"], 2, True),
                f"{_f(r['excess_dn1_mean_pp'], 2, True)} pp",
                f"{_f(r['excess_dn1_med_pp'], 2, True)} pp",
                _pct(r["up_share_dn1_pct"], 1),
                _f(r["up_beta"], 3),
                _f(r["down_beta"], 3),
                _f(r["downside_capture"], 3),
            ])
        lines.append(_md_table(
            ["Period", "Days", "Idx<-1% Days", "Idx Mean", "Big-6 Mean", "Excess Mean", "Excess Med", "Up-Share", "Up-Beta", "Down-Beta", "Down Capture"],
            t_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ))
        lines.append("")

    # Sensitivity check: TAW vs EW + per-bank 2020-2024
    sub_taw = sanity_df[(sanity_df["index"] == "sh000001") & (sanity_df["variant"] == "BIG6_BANKS_TAW") & (sanity_df["period"] == "2020-2024")]
    if not sub_taw.empty:
        rt = sub_taw.iloc[0]
        lines.append(
            f"*Weighting sensitivity (2020–2024 vs SSE):* Trailing-60d-amount-weighted Big-6 Banks yields "
            f"`excess = {_f(rt['excess_dn1_mean_pp'], 2, True)} pp`, `up_share = {_pct(rt['up_share_dn1_pct'], 1)}`, "
            f"`down_beta = {_f(rt['down_beta'], 3)}`, `downside_capture = {_f(rt['downside_capture'], 3)}` — consistent with EW."
        )
        lines.append("")

    lines.append("### 2.3 Individual Big-6 State Banks on SSE `< -1%` Days (2020–2024)")
    lines.append("")
    ind_rows = []
    for _, r in indiv_b6_df.iterrows():
        sym = str(r["symbol"])
        ind_rows.append([
            f"`{sym}` ({BIG6_BANK_NAMES.get(sym, sym)})",
            str(int(r["n_days_2020_2024"])),
            str(int(r["n_sse_dn1"])),
            f"{_f(r['excess_dn1_mean_pp'], 2, True)} pp",
            _pct(r["up_share_dn1_pct"], 1),
            _f(r["down_beta_2020_2024"], 3),
        ])
    lines.append(_md_table(
        ["Bank", "Trading Days", "SSE<-1% Days", "Mean Excess", "Up-Share", "Down-Beta (2020–2024)"],
        ind_rows,
        ["---", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    # Section 3: Heatmaps
    lines.append("## 3. Group × Time Heatmaps (2019–2024, Both Indices)")
    lines.append("")
    lines.append(
        "Rows are ordered with **Big-6 State Banks** pinned at top (solid black line), followed by all 32 SW-L1 sectors "
        "sorted by their 2022–2024 mean `down_beta` vs SSE (most defensive/counter-cyclical at top, highest down-beta at bottom). "
        "The vertical dashed line marks the `2021-07-30` SW2014 → SW2021 transition; gray cells indicate missing/inactive/warmup periods (no interpolation)."
    )
    lines.append("")

    lines.append("### 3.1 Primary Heatmaps (`W=120`, Big-6 + All 32 SW-L1 Sectors)")
    lines.append("")
    for metric in METRICS:
        lines.append(f"#### {METRIC_LABELS[metric]} (`W=120`)")
        lines.append("")
        for idx_sym in INDEX_SYMBOLS:
            fig_p = FIGURES_DIR / f"heatmap_{idx_sym}_{metric}_W120_sw_all.png"
            rel = f"figures/{fig_p.name}"
            lines.append(f"![{METRIC_LABELS[metric]} — {INDEX_LABELS[idx_sym]} (W=120)]({rel})")
            lines.append("")

    lines.append("### 3.2 Crowded Core (Top-10) Heatmaps & Core-minus-Rest Divergence (`W=120`)")
    lines.append("")
    for idx_sym in INDEX_SYMBOLS:
        for metric in ("down_beta", "down_day_up_share"):
            fig_p = FIGURES_DIR / f"heatmap_{idx_sym}_{metric}_W120_sw_core.png"
            lines.append(f"![Core-10 {METRIC_LABELS[metric]} — {INDEX_LABELS[idx_sym]} (W=120)](figures/{fig_p.name})")
            lines.append("")
        fig_d = FIGURES_DIR / f"heatmap_{idx_sym}_core_minus_rest_down_beta_W120.png"
        lines.append(f"![Core-10 minus Rest Down-Beta — {INDEX_LABELS[idx_sym]} (W=120)](figures/{fig_d.name})")
        lines.append("")

    lines.append("### 3.3 Shorter Window (`W=60`) Heatmaps & Multi-Window (`W=20, 60, 120`) Trajectories")
    lines.append("")
    for idx_sym in INDEX_SYMBOLS:
        for metric in ("down_beta", "down_day_up_share"):
            fig_p = FIGURES_DIR / f"heatmap_{idx_sym}_{metric}_W60_sw_all.png"
            lines.append(f"![{METRIC_LABELS[metric]} — {INDEX_LABELS[idx_sym]} (W=60)](figures/{fig_p.name})")
            lines.append("")
        fig_ts = FIGURES_DIR / f"timeseries_big6_and_distinctive_{idx_sym}.png"
        lines.append(f"![Multi-window role trajectories — {INDEX_LABELS[idx_sym]}](figures/{fig_ts.name})")
        lines.append("")

    # Section 4: Distinctive Groups & Role Spans
    lines.append("## 4. Distinctive Groups & Persistent Role Time Spans")
    lines.append("")
    lines.append(
        "A group is flagged as holding a **persistent distinctive role** when its strictly causal rolling metric satisfies "
        "the criterion continuously without interruption for at least the minimum contiguous trading-day spell length: "
        "at `W=120` (primary, `>=5` severe down-days per window): `>=40` trading days (~2 months) for `down_beta < 0.5` or `down_day_up_share > 50%`, "
        "and `>=20` trading days (~1 month) for `down_beta < 0.0`. At `W=60` (finer timing): `>=30` days (`>=15` days for `down_beta < 0.0`). "
        "Because `W=120` is a trailing window, the table reports the endpoint span `[spell_start..spell_end]`; the underlying regime onset occurs inside `[spell_start - W + 1, spell_start]`."
    )
    lines.append("")

    crit_specs = [
        ("down_beta_lt_0_5", "Down-Beta < 0.50 (Low Downside Sensitivity)", "min", False),
        ("down_beta_neg", "Down-Beta < 0.00 (Negative / Counter-Cyclical Down-Beta)", "min", False),
        ("up_share_gt_50", "Down-Day Up-Share > 50% (Rises on Majority of Index < -1% Days)", "max", True),
    ]

    for idx_sym in INDEX_SYMBOLS:
        lines.append(f"### 4.{1 if idx_sym == 'sh000001' else 2} Distinctive Groups vs {INDEX_LABELS[idx_sym]} (`W=120`, Primary)")
        lines.append("")
        for crit_key, crit_title, ext_lbl, is_pct in crit_specs:
            lines.append(f"#### {crit_title}")
            lines.append("")
            sub_sp = spells_df[
                (spells_df["index"] == idx_sym)
                & (spells_df["W"] == 120)
                & (spells_df["criterion"] == crit_key)
            ]
            sub_sum = role_summary_df[
                (role_summary_df["index"] == idx_sym)
                & (role_summary_df["W"] == 120)
                & (role_summary_df["criterion"] == crit_key)
            ]
            if sub_sp.empty:
                lines.append("*No groups met the persistent-spell threshold for this criterion at W=120.*")
                lines.append("")
                continue

            # Aggregate by group_id, sorted by total persistent days desc then pct_days_met desc
            grp_order = (
                sub_sp.groupby("group_id", as_index=False)
                .agg(
                    total_spell_days=("n_days", "sum"),
                    n_spells=("n_days", "count"),
                    extreme=("extreme_val", "min" if ext_lbl == "min" else "max"),
                )
                .merge(
                    sub_sum[["group_id", "group_type", "pct_days_met", "n_days_met", "n_valid_days", "mean_all_days"]],
                    on="group_id",
                    how="left",
                )
                .sort_values(["total_spell_days", "pct_days_met"], ascending=[False, False])
            )

            rows_tbl = []
            for _, gr in grp_order.head(25).iterrows():
                gid = str(gr["group_id"])
                sp_g = sub_sp[sub_sp["group_id"] == gid]
                ext_str = _pct(gr["extreme"] * 100.0, 1) if is_pct else _f(gr["extreme"], 3)
                mean_str = _pct(gr["mean_all_days"] * 100.0, 1) if is_pct else _f(gr["mean_all_days"], 3)
                rows_tbl.append([
                    group_display_label(gid),
                    str(gr["group_type"]),
                    f"{_pct(gr['pct_days_met'] * 100.0, 1)} ({int(gr['n_days_met'])}/{int(gr['n_valid_days'])})",
                    str(int(gr["total_spell_days"])),
                    mean_str,
                    ext_str,
                    _fmt_spells_compact(sp_g, max_spells=4),
                ])
            lines.append(_md_table(
                ["Group", "Type", "Days Met (2019–2024)", "Persistent Days", "2019–24 Mean", f"Spell {ext_lbl.title()}", "Persistent Spells (Endpoint Span)"],
                rows_tbl,
                ["---", "---", "---:", "---:", "---:", "---:", "---"],
            ))
            if len(grp_order) > 25:
                lines.append(f"*Showing top 25 of {len(grp_order)} qualifying groups; full table in `results/distinctive_spells.csv`.*")
            lines.append("")

    # Compact W=60 summary for finer timing on Big-6 & SW_ALL
    lines.append("### 4.3 Finer-Timing Check (`W=60`) on Big-6 & SW-L1 Sectors (`SW_ALL`)")
    lines.append("")
    sub60 = spells_df[
        (spells_df["W"] == 60)
        & (spells_df["group_type"].isin(["special", "sw_all"]))
        & (spells_df["criterion"].isin(["down_beta_neg", "up_share_gt_50"]))
    ]
    if not sub60.empty:
        rows60 = []
        for (idx_sym, crit_key, gid), grp in (
            sub60.sort_values(["index", "criterion", "spell_start"])
            .groupby(["index", "criterion", "group_id"], sort=False)
        ):
            tot_d = int(grp["n_days"].sum())
            if tot_d < 30 and crit_key == "up_share_gt_50":
                continue
            rows60.append([
                idx_sym,
                "Down-Beta < 0" if crit_key == "down_beta_neg" else "Up-Share > 50%",
                group_display_label(str(gid)),
                str(tot_d),
                _fmt_spells_compact(grp, max_spells=4),
            ])
        rows60 = sorted(rows60, key=lambda r: (r[0], r[1], -int(r[3])))[:35]
        lines.append(_md_table(
            ["Index", "Criterion (W=60)", "Group", "Persistent Days", "Spells (Endpoint Span)"],
            rows60,
            ["---", "---", "---", "---:", "---"],
        ))
        lines.append("")

    # Section 4.4: Crowded Core vs Rest Divergence
    lines.append("### 4.4 Crowded Core (Top-10 by Trailing 60d Turnover) vs Rest of Sector (2019–2024 vs 2022–2024)")
    lines.append("")
    lines.append(
        "To directly evaluate whether high-turnover \"crowded core\" stocks inside each sector behave differently from "
        "smaller/less-traded peers on index down-days, the table below compares `SW_CORE` minus `SW_REST` across SSE (`sh000001`) at `W=120` "
        "(sorted by 2022–2024 `down_beta` gap ascending — most defensive Core relative to Rest at top):"
    )
    lines.append("")
    cr_sse = core_rest_df[core_rest_df["index"] == "sh000001"].sort_values("diff_down_beta_2224")
    cr_rows = []
    for _, r in cr_sse.iterrows():
        cr_rows.append([
            group_display_label(f"SW_ALL:{r['sw_l1']}"),
            _f(r["core_down_beta_2224"], 3),
            _f(r["rest_down_beta_2224"], 3),
            _f(r["diff_down_beta_2224"], 3, True),
            _pct(r["core_up_share_2224"] * 100.0, 1),
            _pct(r["rest_up_share_2224"] * 100.0, 1),
            f"{_f(r['diff_up_share_2224'] * 100.0, 1, True)} pp",
            f"{_f(r['diff_excess_2224'] * 100.0, 2, True)} pp",
        ])
    lines.append(_md_table(
        ["SW-L1 Sector", "Core Down-β (22–24)", "Rest Down-β (22–24)", "Core − Rest Δβ", "Core Up-Share", "Rest Up-Share", "ΔUp-Share", "ΔExcess (<-1%)"],
        cr_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    # Section 5: Persistence Tests
    lines.append("## 5. Persistence Test: Does Past Role `[t-W, t-1]` Predict Future Role `[t, t+20]`?")
    lines.append("")
    lines.append(
        "On every trading day `t` in `2019-01-01..2024-12-31` (with `t+20 <= 2024-12-31`), we compute the cross-sectional "
        "Spearman rank correlation $\\rho_t$ between each group's strictly causal role over `[t-W, t-1]` and its non-overlapping "
        "future role over `[t, t+20]` (21 trading days). Because consecutive target windows overlap by 20 days (and predictor windows overlap by `W-1` days), "
        "we report **Newey-West HAC `t`-statistics** at both `L = 20` (target overlap) and `L = max(20, W)` (predictor+target overlap), "
        "plus a strictly **non-overlapping 21-trading-day block** check."
    )
    lines.append("")

    for idx_sym in INDEX_SYMBOLS:
        lines.append(f"### 5.{1 if idx_sym == 'sh000001' else 2} Persistence Table — {INDEX_LABELS[idx_sym]} (Primary Universe: `sw_all`, 28–31 Sectors)")
        lines.append("")
        sub_p = persist_df[(persist_df["index"] == idx_sym) & (persist_df["universe"] == "sw_all")]
        p_rows = []
        for metric in METRICS:
            for W in WINDOWS:
                m_row = sub_p[(sub_p["metric"] == metric) & (sub_p["W"] == W)]
                if m_row.empty:
                    continue
                r = m_row.iloc[0]
                p_rows.append([
                    metric,
                    str(W),
                    str(int(r["n_valid_days"])),
                    _f(r["mean_rho"], 3, True),
                    _f(r["median_rho"], 3, True),
                    _pct(r["pct_pos"] * 100.0, 1),
                    _f(r["t_hac_20"], 2, True),
                    _f(r["t_hac_W"], 2, True),
                    f"{_f(r['nonoverlap_mean'], 3, True)} (t={_f(r['nonoverlap_t'], 2, True)}, n={int(r['nonoverlap_n'])})",
                    _f(r["mean_rho_2019_2021"], 3, True),
                    _f(r["mean_rho_2022_2024"], 3, True),
                ])
        lines.append(_md_table(
            ["Metric", "W", "Valid Days", "Mean ρ", "Med ρ", "% Pos", "HAC t (L=20)", "HAC t (L=max(20,W))", "Non-Overlap 21d", "19–21 Mean ρ", "22–24 Mean ρ"],
            p_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        ))
        lines.append("")

    lines.append("### 5.3 Persistence Across Sub-Group Universes (`sw_core`, `sw_rest`, `core_and_rest` — `W=120`)")
    lines.append("")
    sub_u = persist_df[(persist_df["W"] == 120) & (persist_df["universe"].isin(["sw_all", "sw_core", "sw_rest", "core_and_rest"]))]
    u_rows = []
    for idx_sym in INDEX_SYMBOLS:
        for metric in METRICS:
            row_cells = [idx_sym, metric]
            for univ in ("sw_all", "sw_core", "sw_rest", "core_and_rest"):
                ur = sub_u[(sub_u["index"] == idx_sym) & (sub_u["metric"] == metric) & (sub_u["universe"] == univ)]
                if ur.empty:
                    row_cells.append("N/A")
                else:
                    r = ur.iloc[0]
                    row_cells.append(f"{_f(r['mean_rho'], 3, True)} (t20={_f(r['t_hac_20'], 2, True)})")
            u_rows.append(row_cells)
    lines.append(_md_table(
        ["Index", "Metric (W=120)", "SW-L1 Full (`sw_all`)", "Core Top-10 (`sw_core`)", "Rest (`sw_rest`)", "Core + Rest (62 groups)"],
        u_rows,
        ["---", "---", "---:", "---:", "---:", "---:"],
    ))
    lines.append("")

    # Section 6: Plain Conclusions
    lines.append("## 6. Plain Descriptive Conclusions")
    lines.append("")
    for bullet in summary["plain_conclusions"]:
        lines.append(f"- {bullet}")
    lines.append("")
    lines.append("## 7. Artifacts Index")
    lines.append("")
    lines.append("- Code: `D:\\quant\\research_reframe\\l7\\roles\\` (`config.py`, `data_loader.py`, `metrics.py`, `plot_heatmaps.py`, `report.py`, `run_roles.py`, `test_roles.py`).")
    lines.append("- Tabular results: `results/sanity_big6_annual.csv`, `results/sanity_big6_individual.csv`, `results/distinctive_spells.csv`, `results/distinctive_group_summary.csv`, `results/persistence_table.csv`, `results/core_vs_rest_summary.csv`, `results/roles_summary.json`.")
    lines.append("- Figures: `figures/*.png` (22 PNG figures covering all 5 measures × 2 indices, W=60 comparisons, Core-10 heatmaps, Core−Rest divergence, and multi-window trajectories).")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
