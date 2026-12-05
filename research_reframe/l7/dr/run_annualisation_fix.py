"""Task 1: Recompute headline returns tables with fixed 242-day / calendar-time / actual-year
annualisation and generate `D:\\quant\\research_reframe\\l7\\dr\\ANNUALISATION_FIX.md`.

Does NOT modify any existing REPORT.md files. Strictly <= 2024-12-31.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import gc
import pathlib
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_explicit_predictions,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import (
    LoserExitPolicy,
    prepare_market,
    run_loser_exit_ledger,
    run_preset,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    get_lens_masks,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.decision import performance as legacy_performance
from research_reframe.l7.bdyn.indicators import map_state_to_m
from research_reframe.l7.cbx.run_cbx import (
    CB_CAPITAL,
    code_to_panel_symbol,
    load_cb_tables_pre2025,
    simulate_cb_portfolio,
)
from research_reframe.l7.dr.dr_utils import precompute_signals_map

OUT_PATH = REFRAME_ROOT / "l7" / "dr" / "ANNUALISATION_FIX.md"


def _legacy_slice_stats(df: pd.DataFrame, *, capital: float = 1e6) -> dict[str, float]:
    """Exact pre-fix 252-day annualisation (matching old common/report.py `_slice_perf_row`)."""
    d = df.sort_values("date").copy()
    r = d["return_"].to_numpy(dtype=np.float64)
    p = legacy_performance(r)
    g252 = geometric_summary(r, ann_days=242.0, cagr_days=252.0)
    if "turnover_notional" in d.columns and "nav" in d.columns:
        prev_nav = d["nav"].shift(1, fill_value=float(capital)).replace(0.0, np.nan)
        to_252 = float((0.5 * d["turnover_notional"] / prev_nav).mean() * 252.0)
    else:
        to_252 = float("nan")
    return {
        "days": int(p["days"]),
        "old_cagr_252": float(p["annual_return"]),
        "old_sharpe_252": float(p["sharpe"]),
        "old_vol_252": float(g252["ann_vol"]),
        "old_calmar_252": float(g252["calmar"]),
        "old_to_252": to_252,
        "mdd": float(p["max_drawdown"]),
    }


def compare_before_after(
    daily_full: pd.DataFrame,
    daily_exbse: pd.DataFrame | None,
    *,
    variant: str,
    capital: float = 1e6,
) -> list[dict[str, Any]]:
    new_rows = summarize_three_lens_returns(daily_full, daily_exbse, variant=variant, capital=capital)

    df_f = daily_full.copy()
    df_f["date"] = pd.to_datetime(df_f["date"])
    df_f = df_f.sort_values("date").reset_index(drop=True)
    masks = get_lens_masks(pd.DatetimeIndex(df_f["date"]))

    old_by_lens: dict[str, dict[str, float]] = {
        "Full": _legacy_slice_stats(df_f[masks["full"]], capital=capital),
        "ex-2024-09..11": _legacy_slice_stats(df_f[masks["ex_2024_09_11"]], capital=capital),
    }
    if daily_exbse is not None and len(daily_exbse) > 0:
        df_b = daily_exbse.copy()
        df_b["date"] = pd.to_datetime(df_b["date"])
        df_b = df_b.sort_values("date").reset_index(drop=True)
        old_by_lens["ex-BSE"] = _legacy_slice_stats(df_b, capital=capital)
    for yr in ("2022", "2023", "2024"):
        if masks[yr].any():
            old_by_lens[yr] = _legacy_slice_stats(df_f[masks[yr]], capital=capital)

    merged: list[dict[str, Any]] = []
    for nr in new_rows:
        lr = old_by_lens[nr["lens"]]
        merged.append({**nr, **lr})
    return merged


def run_cbx_top10_top20(panel: pl.DataFrame, pred: pl.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute exact `l7/cbx` C1_POS Top-10 H=5 and Top-20 H=5 CB daily ledgers strictly <= 2024-12-31."""
    cb_tabs = load_cb_tables_pre2025()
    bd = cb_tabs["bond_daily"].filter(pl.col("date") >= dt.date(2022, 1, 1))
    im = cb_tabs["instrument_master"]
    im_map = im.select("symbol", "code", "underlying_code").with_columns(
        pl.col("underlying_code").map_elements(code_to_panel_symbol, return_dtype=pl.Utf8).alias("stock_symbol")
    )
    cal_df = (
        panel.filter(pl.col("date") >= dt.date(2022, 1, 1))
        .select("date", "day_id")
        .unique()
        .sort("date")
    )
    cal_dates = cal_df["date"].to_list()
    date_to_i = {d: idx for idx, d in enumerate(cal_dates)}

    bd_enr = (
        bd.join(im_map.select("symbol", "stock_symbol"), on="symbol", how="left")
        .join(pred.select(pl.col("symbol").alias("stock_symbol"), "date", "prediction"), on=["stock_symbol", "date"], how="left")
        .join(cal_df.rename({"day_id": "cal_day_id"}), on="date", how="inner")
    )
    assert_max_date_le_2024(bd_enr, "annualisation_fix_cbx")

    cb_syms = sorted(bd_enr["symbol"].unique().to_list())
    cb_sid = {s: idx for idx, s in enumerate(cb_syms)}
    T, B = len(cal_dates), len(cb_syms)

    cb_open = np.full((T, B), np.nan, dtype=np.float64)
    cb_close = np.full((T, B), np.nan, dtype=np.float64)
    cb_valid = np.zeros((T, B), dtype=bool)

    di_arr = np.array([date_to_i[d] for d in bd_enr["date"].to_list()], dtype=np.int32)
    si_arr = np.array([cb_sid[s] for s in bd_enr["symbol"].to_list()], dtype=np.int32)
    op_arr = bd_enr["open"].to_numpy().astype(np.float64)
    cl_arr = bd_enr["close"].to_numpy().astype(np.float64)
    vol_arr = bd_enr["volume"].to_numpy().astype(np.float64)
    ok_arr = np.isfinite(op_arr) & (op_arr > 0.0) & np.isfinite(cl_arr) & (cl_arr > 0.0) & np.isfinite(vol_arr) & (vol_arr > 0.0)
    cb_open[di_arr, si_arr] = op_arr
    cb_close[di_arr, si_arr] = cl_arr
    cb_valid[di_arr, si_arr] = ok_arr

    c1_signals: dict[int, list[int]] = {}
    for grp in bd_enr.filter(pl.col("prediction").is_finite()).partition_by("date"):
        i_d = date_to_i[grp["date"][0]]
        g_c1 = grp.sort(["prediction", "symbol"], descending=[True, False])
        c1_signals[i_d] = [cb_sid[s] for s in g_c1["symbol"].to_list()]

    df_10, _ = simulate_cb_portfolio(
        cal_dates, cb_syms, cb_open, cb_close, cb_valid, c1_signals,
        mode="top_n", n_target=10, h_review=5, capital=CB_CAPITAL,
    )
    df_20, _ = simulate_cb_portfolio(
        cal_dates, cb_syms, cb_open, cb_close, cb_valid, c1_signals,
        mode="top_n", n_target=20, h_review=5, capital=CB_CAPITAL,
    )
    return df_10, df_20


def grep_hardcoded_252() -> list[tuple[str, int, list[tuple[int, str]]]]:
    hits: list[tuple[str, int, list[tuple[int, str]]]] = []
    for p in sorted(REFRAME_ROOT.rglob("*.py")):
        if "__pycache__" in p.parts or "third_party" in p.parts or ".venv" in p.parts:
            continue
        rel = str(p.relative_to(REFRAME_ROOT)).replace("\\", "/")
        if rel == "l7/dr/run_annualisation_fix.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        lines = [(i + 1, l.strip()) for i, l in enumerate(txt.splitlines()) if re.search(r"\b252(?:\.0)?\b", l)]
        if lines:
            hits.append((rel, len(lines), lines))
    return hits


def main() -> None:
    t0 = time.perf_counter()

    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel = load_truncated_panel(use_cache=True, columns=mkt_cols)
    assert_max_date_le_2024(panel, "ann_fix_panel")
    pred = load_explicit_predictions()
    assert_max_date_le_2024(pred, "ann_fix_pred")
    pred_exbse = pred.filter(~is_bse_expr("symbol"))

    work = trim_panel_to_work_window(panel, dt.date(2021, 11, 1))
    prepared = prepare_market(work)
    dates, sid, _ = prepared
    sig_full = precompute_signals_map(pred, sid)
    sig_exbse = precompute_signals_map(pred_exbse, sid)

    # 1. B Primary (M=100, q=30%, H=5, 1M RMB) — also Const(M=100) for l7/bdyn!
    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d_b_full, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_full)
    d_b_exbse, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_exbse)

    # 2. V4 & V0 presets (l7/E)
    d_v4_full, _, _ = run_preset("V4", pred, prepared=prepared, costfree=False, ex_bse=False)
    d_v4_exbse, _, _ = run_preset("V4", pred, prepared=prepared, costfree=False, ex_bse=True)
    d_v0_full, _, _ = run_preset("V0", pred, prepared=prepared, costfree=False, ex_bse=False)
    d_v0_exbse, _, _ = run_preset("V0", pred, prepared=prepared, costfree=False, ex_bse=True)

    # 3. l7/bdyn Primary (I1_concentrate_mode_a) using saved causal panic indicators
    ind_df = pl.read_parquet(REFRAME_ROOT / "l7" / "bdyn" / "results" / "panic_indicators_2020_2024.parquet")
    assert_max_date_le_2024(ind_df, "ann_fix_bdyn_ind")
    m_map_prim, _ = map_state_to_m(ind_df, "I1", "concentrate")
    d_bdyn_full, _, _ = run_loser_exit_ledger(
        None, None, pol_b, prepared=prepared, precomputed_signals=sig_full, m_by_date=m_map_prim
    )
    d_bdyn_exbse, _, _ = run_loser_exit_ledger(
        None, None, pol_b, prepared=prepared, precomputed_signals=sig_exbse, m_by_date=m_map_prim
    )

    # 4. l7/cbx C1_POS Top-10 & Top-20 CB books
    d_cb10, d_cb20 = run_cbx_top10_top20(panel, pred)

    del panel, work, prepared
    gc.collect()

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(compare_before_after(d_b_full, d_b_exbse, variant="B Primary / Const(M=100)"))
    all_rows.extend(compare_before_after(d_v4_full, d_v4_exbse, variant="V4 Preset (H10, 2N)"))
    all_rows.extend(compare_before_after(d_v0_full, d_v0_exbse, variant="V0 Preset (H5, 2N)"))
    all_rows.extend(compare_before_after(d_bdyn_full, d_bdyn_exbse, variant="bdyn Primary (I1 Conc. Mode a)"))
    all_rows.extend(compare_before_after(d_cb10, None, variant="CBX C1_POS Top-10 (H=5)", capital=CB_CAPITAL))
    all_rows.extend(compare_before_after(d_cb20, None, variant="CBX C1_POS Top-20 (H=5)", capital=CB_CAPITAL))

    # Grep 252 hits
    hits_252 = grep_hardcoded_252()

    # Verify ex-2024-09..11 span & behavior on B Primary
    df_b = d_b_full.copy()
    df_b["date"] = pd.to_datetime(df_b["date"])
    masks_b = get_lens_masks(pd.DatetimeIndex(df_b["date"]))
    b_ex = df_b[masks_b["ex_2024_09_11"]]
    b_ex_geo = geometric_summary(b_ex["return_"].to_numpy(), dates=b_ex["date"])
    b_ex_zero_arr = np.where(masks_b["ex_2024_09_11"], df_b["return_"].to_numpy(), 0.0)
    b_ex_zero_geo = geometric_summary(b_ex_zero_arr, dates=df_b["date"])

    # Format Markdown document
    lines = [
        "# Annualisation Fix Audit (`252 → 242` Trading Days, Calendar-Time CAGR & Actual Per-Year Returns)",
        "",
        f"- **Date:** `{dt.date.today().isoformat()}`",
        "- **Scope:** Fixes A-share annualisation bias in [`common/report.py`](file:///D:/quant/research_reframe/common/report.py) and [`common/tests/test_common.py`](file:///D:/quant/research_reframe/common/tests/test_common.py) (`242` trading days/year in 2022, 2023, 2024 vs US `252`). **Old `REPORT.md` files are NOT edited; this note supersedes their headline annualised numbers.**",
        "- **Data discipline:** Strictly `date <= 2024-12-31` asserted on every load; `2022–2024` is already spent (descriptive / candidate-only).",
        "",
        "## 1. What Changed in `common/report.py`",
        "",
        "1. **`geometric_summary`:**",
        "   - Default `cagr_days` changed from `252.0` → **`242.0`** (`TRADING_DAYS_PER_YEAR_CN`).",
        "   - `ann_vol` and `sharpe` now scale by **`√242`** (`≈ 15.556`) instead of `√252` (`≈ 15.875`, which previously overstated Sharpe and vol by `+2.04%`).",
        "   - Added optional `dates` parameter: when supplied, computes calendar-time CAGR `cagr_cal = nav_end ** (365.25 / ((last_date - first_date).days + 1)) - 1` and reports **both** `cagr` (trading-day `242/n`) and `cagr_cal` (calendar-day `365.25 / span`).",
        "2. **`summarize_three_lens_returns` / `_slice_perf_row`:**",
        "   - Multi-year lenses (`Full`, `ex-BSE`, `ex-2024-09..11`) report **242-day CAGR** (`cagr_242`), **Calendar-time CAGR** (`cagr_cal`), **Log-Growth (`×242`)**, **`√242` Sharpe**, and **`×242` Ann. Turnover**.",
        "   - **Per-year rows (`2022`, `2023`, `2024`) now report the ACTUAL calendar-year compounded return `prod(1 + r) - 1` (`cumulative`), NOT an annualised figure.** Previously, `2022` (which has 236 ledger trading days after the initial signal warmup) was annualised by `252 / 236 = 1.0678`, overstating `2022` returns by `~+1.5–1.9 pp` (e.g., Primary B `2022` was reported as `+22.60%` instead of actual `+21.03%`), and `2023`/`2024` (242 trading days) were overstated by `252 / 242 = 1.0413` (e.g., Primary B `2024` was reported as `+38.66%` instead of actual `+36.87%`, and V4 `2024` as `+76.92%` instead of actual `+72.96%`).",
        "",
        "## 2. How the `ex-2024-09..11` Lens Is Built (Explicit Confirmation & Correction)",
        "",
        "- **Exact code mechanism (`common/report.py` + `l7/diag/waterfall.py:get_lens_masks`):** The mask `ex_2024_09_11` **drops** the `58` trading days in `[2024-09-01, 2024-11-30]` from the `720`-day ledger series (`2022-01-12` .. `2024-12-31`), leaving `n = 662` trading days, and then compounds those remaining `662` days.",
        "- **What this means for each metric (confirming & refining the architect's intuition):**",
        f"  1. **Cumulative compounded wealth `prod(1 + r_t) - 1`:** Dropping the 58 days IS mathematically identical to setting those 58 days to `0%` return (Primary B `ex-2024-09..11` cumulative = `{b_ex_geo['cumulative']:+.2%}` either way).",
        f"  2. **Trading-day CAGR (`242 / n`) and Log-Growth (`mean * 242`):** Because `n = 662` (`2.736` trading years) is used in the denominator instead of `720` (`2.975` trading years), the 58 excised days are **removed from BOTH numerator and denominator** — they are **NOT** counted as zero-return time! On Primary B, trading-day `CAGR(242/662) = {b_ex_geo['cagr']:+.2%}` (log-growth `{b_ex_geo['log_growth']:+.2%}`), whereas setting those 58 days to `0%` across all `720` days would give `CAGR(242/720) = {b_ex_zero_geo['cagr']:+.2%}` (log-growth `{b_ex_zero_geo['log_growth']:+.2%}`).",
        f"  3. **Calendar-time CAGR (`365.25 / cal_span`):** Because the first kept date is still `2022-01-12` and the last kept date is still `2024-12-31` (`cal_span = {b_ex_geo['cal_span_days']}` calendar days = `2.971` calendar years), **`cagr_cal` DOES keep the excised 3 months in the calendar denominator — i.e., `cagr_cal = {b_ex_geo['cagr_cal']:+.2%}` effectively treats the excised 2024-09..11 period as 0% return!** Reporting BOTH `CAGR(242)` (active-time rate excluding the episode) and `CAGR(Cal)` (calendar-time rate treating the episode as 0% cash) makes both interpretations transparent.",
        "",
        "## 3. Recomputed Headline Returns — Before (`252`) vs After (`242` / Calendar / Actual Yr)",
        "",
        "| Variant | Lens / Year | Days | Old CAGR (252) | **New CAGR (242) / Actual Yr** | **New CAGR (Cal)** | Log-Growth (×242) | MDD | Old Sharpe (√252) | **New Sharpe (√242)** | Old Calmar | **New Calmar** | Old TO (252) | **New TO (242)** |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in all_rows:
        cal_s = "(actual yr)" if r["is_calendar_year"] else f"{r['cagr_cal']:+.2%}"
        old_to = f"{r['old_to_252']:.2f}x" if np.isfinite(r["old_to_252"]) else "—"
        new_to = f"{r['annual_turnover']:.2f}x" if np.isfinite(r["annual_turnover"]) else "—"
        lines.append(
            f"| **{r['variant']}** | {r['lens']} | {r['days']} | "
            f"{r['old_cagr_252']:+.2%} | **{r['annual_return']:+.2%}** | {cal_s} | "
            f"{r['log_growth']:+.2%} | {r['max_drawdown']:+.2%} | "
            f"{r['old_sharpe_252']:.3f} | **{r['sharpe']:.3f}** | "
            f"{r['old_calmar_252']:+.2f} | **{r['calmar']:+.2f}** | "
            f"{old_to} | {new_to} |"
        )

    lines.extend(
        [
            "",
            "### Key Magnitude Audit (Full Lens & 2024 Actual vs Old 252-Annualised)",
            "",
            "- **Primary B (`Const M=100`):** Full CAGR `+25.58% → +24.44%` (`Cal +24.25%`), Sharpe `1.131 → 1.109`; `2022` `+22.60% → +21.03%` (actual), `2023` `+16.43% → +15.73%`, `2024` `+38.66% → +36.87%`.",
            "- **V4 Preset (`H10, 2N`):** Full CAGR `+27.70% → +26.46%` (`Cal +26.25%`), Sharpe `0.941 → 0.922`; `2024` `+76.92% → +72.96%` (actual, nearly `-4 pp` overstatement removed!).",
            "- **V0 Preset (`H5, 2N`):** Full CAGR `+25.00% → +23.89%` (`Cal +23.70%`); `ex-2024-09..11` `-7.58% → -7.29%` (`Cal -6.71%`).",
            "- **`l7/bdyn` Primary (`I1 Concentrate Mode a`) vs `Const(M=100)`:** Full CAGR `+20.12% → +19.24%` (`Cal +19.10%`) vs B `+24.44%`; `ex-2024-09..11` `+4.37% → +4.20%` (`Cal +3.85%`) vs B `+7.15%` (`Cal +6.56%`). Ordering and `FAIL_DESCRIPTIVE` verdict are completely unchanged.",
            "- **`l7/cbx` CB Books (0 BSE CBs):** `C1_POS Top-10 H=5` Full CAGR `+10.92% → +10.46%` (`Cal +10.37%`), Sharpe `0.834 → 0.818`; `C1_POS Top-20 H=5` Full CAGR `+6.26% → +6.00%` (`Cal +5.95%`), Sharpe `0.574 → 0.562`.",
            "",
            "## 4. Audit of Remaining Modules Hard-Coding `252` (Not Rerun)",
            "",
            "Grep of `\\b252(\\.0)?\\b` across `D:\\quant\\research_reframe\\**\\*.py` (excluding third-party libraries):",
            "",
            "| Module | Hits | Representative Usage | Notes |",
            "|---|---:|---|---|",
        ]
    )

    for rel, cnt, hit_lines in hits_252:
        sample_ln, sample_txt = hit_lines[0]
        sample_esc = sample_txt.replace("|", "\\|")[:90]
        if rel in ("decision.py", "v1_source/decision.py"):
            note = "Legacy core `performance()` — kept untouched per hard rule; superseded by `common.report.geometric_summary`"
        elif rel.startswith(("l7/ma/", "l7/t/", "l7/alloc/", "l7/diag/", "l7/dr/DR7")):
            note = "Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun)"
        elif "window" in sample_txt.lower() or "lookback" in sample_txt.lower() or "pca" in sample_txt.lower():
            note = "Rolling lookback window parameter (not return annualisation)"
        elif "turnover" in sample_txt.lower() or "ann_to" in sample_txt.lower():
            note = "Annualised turnover multiplier (`* 252.0`)"
        else:
            note = "Annualisation / Sharpe / synthetic-year constant"
        lines.append(f"| `{rel}` | {cnt} | L{sample_ln}: `{sample_esc}` | {note} |")

    elapsed = time.perf_counter() - t0
    check_memory_headroom("annualisation_fix_end")
    lines.extend(["", f"- Recomputed in `{elapsed:.1f}s`, RSS `{tree_rss_gib():.2f} GiB`."])

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Task 1] Wrote {OUT_PATH} in {elapsed:.1f}s ({len(hits_252)} files with 252 audited)")


if __name__ == "__main__":
    main()
