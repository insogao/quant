# Annualisation Fix Audit (`252 → 242` Trading Days, Calendar-Time CAGR & Actual Per-Year Returns)

- **Date:** `2026-12-04`
- **Scope:** Fixes A-share annualisation bias in [`common/report.py`](file:///D:/quant/research_reframe/common/report.py) and [`common/tests/test_common.py`](file:///D:/quant/research_reframe/common/tests/test_common.py) (`242` trading days/year in 2022, 2023, 2024 vs US `252`). **Old `REPORT.md` files are NOT edited; this note supersedes their headline annualised numbers.**
- **Data discipline:** Strictly `date <= 2024-12-31` asserted on every load; `2022–2024` is already spent (descriptive / candidate-only).

## 1. What Changed in `common/report.py`

1. **`geometric_summary`:**
   - Default `cagr_days` changed from `252.0` → **`242.0`** (`TRADING_DAYS_PER_YEAR_CN`).
   - `ann_vol` and `sharpe` now scale by **`√242`** (`≈ 15.556`) instead of `√252` (`≈ 15.875`, which previously overstated Sharpe and vol by `+2.04%`).
   - Added optional `dates` parameter: when supplied, computes calendar-time CAGR `cagr_cal = nav_end ** (365.25 / ((last_date - first_date).days + 1)) - 1` and reports **both** `cagr` (trading-day `242/n`) and `cagr_cal` (calendar-day `365.25 / span`).
2. **`summarize_three_lens_returns` / `_slice_perf_row`:**
   - Multi-year lenses (`Full`, `ex-BSE`, `ex-2024-09..11`) report **242-day CAGR** (`cagr_242`), **Calendar-time CAGR** (`cagr_cal`), **Log-Growth (`×242`)**, **`√242` Sharpe**, and **`×242` Ann. Turnover**.
   - **Per-year rows (`2022`, `2023`, `2024`) now report the ACTUAL calendar-year compounded return `prod(1 + r) - 1` (`cumulative`), NOT an annualised figure.** Previously, `2022` (which has 236 ledger trading days after the initial signal warmup) was annualised by `252 / 236 = 1.0678`, overstating `2022` returns by `~+1.5–1.9 pp` (e.g., Primary B `2022` was reported as `+22.60%` instead of actual `+21.03%`), and `2023`/`2024` (242 trading days) were overstated by `252 / 242 = 1.0413` (e.g., Primary B `2024` was reported as `+38.66%` instead of actual `+36.87%`, and V4 `2024` as `+76.92%` instead of actual `+72.96%`).

## 2. How the `ex-2024-09..11` Lens Is Built (Explicit Confirmation & Correction)

- **Exact code mechanism (`common/report.py` + `l7/diag/waterfall.py:get_lens_masks`):** The mask `ex_2024_09_11` **drops** the `58` trading days in `[2024-09-01, 2024-11-30]` from the `720`-day ledger series (`2022-01-12` .. `2024-12-31`), leaving `n = 662` trading days, and then compounds those remaining `662` days.
- **What this means for each metric (confirming & refining the architect's intuition):**
  1. **Cumulative compounded wealth `prod(1 + r_t) - 1`:** Dropping the 58 days IS mathematically identical to setting those 58 days to `0%` return (Primary B `ex-2024-09..11` cumulative = `+20.76%` either way).
  2. **Trading-day CAGR (`242 / n`) and Log-Growth (`mean * 242`):** Because `n = 662` (`2.736` trading years) is used in the denominator instead of `720` (`2.975` trading years), the 58 excised days are **removed from BOTH numerator and denominator** — they are **NOT** counted as zero-return time! On Primary B, trading-day `CAGR(242/662) = +7.14%` (log-growth `+6.90%`), whereas setting those 58 days to `0%` across all `720` days would give `CAGR(242/720) = +6.55%` (log-growth `+6.34%`).
  3. **Calendar-time CAGR (`365.25 / cal_span`):** Because the first kept date is still `2022-01-12` and the last kept date is still `2024-12-31` (`cal_span = 1085` calendar days = `2.971` calendar years), **`cagr_cal` DOES keep the excised 3 months in the calendar denominator — i.e., `cagr_cal = +6.56%` effectively treats the excised 2024-09..11 period as 0% return!** Reporting BOTH `CAGR(242)` (active-time rate excluding the episode) and `CAGR(Cal)` (calendar-time rate treating the episode as 0% cash) makes both interpretations transparent.

## 3. Recomputed Headline Returns — Before (`252`) vs After (`242` / Calendar / Actual Yr)

| Variant | Lens / Year | Days | Old CAGR (252) | **New CAGR (242) / Actual Yr** | **New CAGR (Cal)** | Log-Growth (×242) | MDD | Old Sharpe (√252) | **New Sharpe (√242)** | Old Calmar | **New Calmar** | Old TO (252) | **New TO (242)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B Primary / Const(M=100)** | Full | 720 | +25.58% | **+24.45%** | +24.49% | +21.87% | -26.88% | 1.131 | **1.108** | +0.95 | **+0.91** | 3.63x | 3.48x |
| **B Primary / Const(M=100)** | ex-BSE | 720 | +20.36% | **+19.48%** | +19.51% | +17.79% | -27.66% | 0.960 | **0.941** | +0.74 | **+0.70** | 3.36x | 3.22x |
| **B Primary / Const(M=100)** | ex-2024-09..11 | 662 | +7.45% | **+7.14%** | +6.56% | +6.90% | -26.88% | 0.461 | **0.452** | +0.28 | **+0.27** | 3.48x | 3.34x |
| **B Primary / Const(M=100)** | 2022 | 236 | +22.60% | **+21.03%** | (actual yr) | +19.57% | -14.01% | 1.109 | **1.087** | +1.61 | **+1.50** | 4.45x | 4.27x |
| **B Primary / Const(M=100)** | 2023 | 242 | +16.43% | **+15.73%** | (actual yr) | +14.61% | -8.05% | 1.392 | **1.364** | +2.04 | **+1.95** | 2.71x | 2.60x |
| **B Primary / Const(M=100)** | 2024 | 242 | +38.66% | **+36.87%** | (actual yr) | +31.39% | -26.88% | 1.209 | **1.185** | +1.44 | **+1.37** | 3.74x | 3.59x |
| **V4 Preset (H10, 2N)** | Full | 720 | +27.70% | **+26.47%** | +26.51% | +23.48% | -39.02% | 0.941 | **0.922** | +0.71 | **+0.68** | 18.30x | 17.57x |
| **V4 Preset (H10, 2N)** | ex-BSE | 720 | +10.61% | **+10.17%** | +10.19% | +9.69% | -40.16% | 0.495 | **0.485** | +0.26 | **+0.25** | 17.91x | 17.19x |
| **V4 Preset (H10, 2N)** | ex-2024-09..11 | 662 | -1.45% | **-1.39%** | -1.28% | -1.40% | -39.02% | 0.080 | **0.078** | -0.04 | **-0.04** | 18.01x | 17.30x |
| **V4 Preset (H10, 2N)** | 2022 | 236 | +18.48% | **+17.21%** | (actual yr) | +16.29% | -26.79% | 0.798 | **0.782** | +0.69 | **+0.64** | 19.29x | 18.52x |
| **V4 Preset (H10, 2N)** | 2023 | 242 | -0.85% | **-0.81%** | (actual yr) | -0.82% | -15.82% | 0.006 | **0.005** | -0.05 | **-0.05** | 17.41x | 16.72x |
| **V4 Preset (H10, 2N)** | 2024 | 242 | +76.92% | **+72.96%** | (actual yr) | +54.79% | -36.94% | 1.480 | **1.450** | +2.08 | **+1.98** | 18.22x | 17.50x |
| **V0 Preset (H5, 2N)** | Full | 720 | +25.00% | **+23.90%** | +23.94% | +21.43% | -37.29% | 0.843 | **0.826** | +0.67 | **+0.64** | 31.88x | 30.61x |
| **V0 Preset (H5, 2N)** | ex-BSE | 720 | +7.23% | **+6.93%** | +6.95% | +6.70% | -36.83% | 0.387 | **0.380** | +0.20 | **+0.19** | 31.43x | 30.18x |
| **V0 Preset (H5, 2N)** | ex-2024-09..11 | 662 | -7.58% | **-7.29%** | -6.74% | -7.57% | -37.29% | -0.150 | **-0.147** | -0.20 | **-0.20** | 31.32x | 30.08x |
| **V0 Preset (H5, 2N)** | 2022 | 236 | -4.16% | **-3.90%** | (actual yr) | -4.08% | -31.48% | -0.031 | **-0.031** | -0.13 | **-0.12** | 32.74x | 31.44x |
| **V0 Preset (H5, 2N)** | 2023 | 242 | +0.06% | **+0.06%** | (actual yr) | +0.06% | -15.05% | 0.071 | **0.070** | +0.00 | **+0.00** | 29.57x | 28.39x |
| **V0 Preset (H5, 2N)** | 2024 | 242 | +102.34% | **+96.76%** | (actual yr) | +67.68% | -35.62% | 1.694 | **1.660** | +2.87 | **+2.72** | 33.35x | 32.03x |
| **bdyn Primary (I1 Conc. Mode a)** | Full | 720 | +20.12% | **+19.25%** | +19.28% | +17.60% | -37.57% | 0.809 | **0.793** | +0.54 | **+0.51** | 9.11x | 8.75x |
| **bdyn Primary (I1 Conc. Mode a)** | ex-BSE | 720 | +16.69% | **+15.98%** | +16.00% | +14.82% | -37.56% | 0.712 | **0.697** | +0.44 | **+0.43** | 8.93x | 8.57x |
| **bdyn Primary (I1 Conc. Mode a)** | ex-2024-09..11 | 662 | +4.37% | **+4.20%** | +3.86% | +4.11% | -37.57% | 0.297 | **0.291** | +0.12 | **+0.11** | 8.78x | 8.43x |
| **bdyn Primary (I1 Conc. Mode a)** | 2022 | 236 | +24.87% | **+23.12%** | (actual yr) | +21.33% | -14.96% | 1.099 | **1.077** | +1.66 | **+1.55** | 8.99x | 8.63x |
| **bdyn Primary (I1 Conc. Mode a)** | 2023 | 242 | +16.85% | **+16.13%** | (actual yr) | +14.96% | -8.56% | 1.252 | **1.227** | +1.97 | **+1.88** | 9.04x | 8.68x |
| **bdyn Primary (I1 Conc. Mode a)** | 2024 | 242 | +18.89% | **+18.07%** | (actual yr) | +16.61% | -37.57% | 0.637 | **0.624** | +0.50 | **+0.48** | 9.29x | 8.92x |
| **CBX C1_POS Top-10 (H=5)** | Full | 719 | +10.92% | **+10.47%** | +10.48% | +9.95% | -11.01% | 0.834 | **0.817** | +0.99 | **+0.95** | 35.09x | 33.69x |
| **CBX C1_POS Top-10 (H=5)** | ex-2024-09..11 | 661 | +6.31% | **+6.05%** | +5.56% | +5.87% | -11.01% | 0.540 | **0.529** | +0.57 | **+0.55** | 34.79x | 33.40x |
| **CBX C1_POS Top-10 (H=5)** | 2022 | 235 | +12.25% | **+11.38%** | (actual yr) | +11.10% | -10.59% | 0.866 | **0.849** | +1.16 | **+1.08** | 36.49x | 35.04x |
| **CBX C1_POS Top-10 (H=5)** | 2023 | 242 | +5.72% | **+5.49%** | (actual yr) | +5.35% | -6.55% | 0.747 | **0.732** | +0.87 | **+0.84** | 32.01x | 30.74x |
| **CBX C1_POS Top-10 (H=5)** | 2024 | 242 | +15.03% | **+14.40%** | (actual yr) | +13.45% | -10.60% | 0.924 | **0.906** | +1.42 | **+1.36** | 36.80x | 35.34x |
| **CBX C1_POS Top-20 (H=5)** | Full | 719 | +6.26% | **+6.01%** | +6.02% | +5.83% | -12.09% | 0.574 | **0.562** | +0.52 | **+0.50** | 31.29x | 30.04x |
| **CBX C1_POS Top-20 (H=5)** | ex-2024-09..11 | 661 | +3.18% | **+3.05%** | +2.81% | +3.01% | -12.09% | 0.335 | **0.328** | +0.26 | **+0.25** | 30.97x | 29.74x |
| **CBX C1_POS Top-20 (H=5)** | 2022 | 235 | +8.90% | **+8.27%** | (actual yr) | +8.18% | -10.45% | 0.727 | **0.713** | +0.85 | **+0.79** | 32.49x | 31.21x |
| **CBX C1_POS Top-20 (H=5)** | 2023 | 242 | +5.49% | **+5.27%** | (actual yr) | +5.13% | -6.56% | 0.761 | **0.746** | +0.84 | **+0.80** | 27.96x | 26.85x |
| **CBX C1_POS Top-20 (H=5)** | 2024 | 242 | +4.53% | **+4.35%** | (actual yr) | +4.25% | -10.45% | 0.384 | **0.376** | +0.43 | **+0.42** | 33.43x | 32.10x |

### Key Magnitude Audit (Full Lens & 2024 Actual vs Old 252-Annualised)

- **Primary B (`Const M=100`):** Full CAGR `+25.58% → +24.45%` (`Cal +24.49%`), Sharpe `1.131 → 1.108`; `ex-2024-09..11` `+7.45% → +7.14%` (`Cal +6.56%`); `2022` `+22.60% → +21.03%` (actual), `2023` `+16.43% → +15.73%`, `2024` `+38.66% → +36.87%`.
- **V4 Preset (`H10, 2N`):** Full CAGR `+27.70% → +26.47%` (`Cal +26.51%`), Sharpe `0.941 → 0.922`; `2024` `+76.92% → +72.96%` (actual, nearly `-4 pp` overstatement removed!).
- **V0 Preset (`H5, 2N`):** Full CAGR `+25.00% → +23.90%` (`Cal +23.94%`), Sharpe `0.843 → 0.826`; `ex-2024-09..11` `-7.58% → -7.29%` (`Cal -6.74%`); `2024` `+102.34% → +96.76%` (actual).
- **`l7/bdyn` Primary (`I1 Concentrate Mode a`) vs `Const(M=100)`:** Full CAGR `+20.12% → +19.25%` (`Cal +19.28%`) vs B `+24.45%`; `ex-2024-09..11` `+4.37% → +4.20%` (`Cal +3.86%`) vs B `+7.14%` (`Cal +6.56%`). Ordering and `FAIL_DESCRIPTIVE` verdict are completely unchanged.
- **`l7/cbx` CB Books (0 BSE CBs):** `C1_POS Top-10 H=5` Full CAGR `+10.92% → +10.47%` (`Cal +10.48%`), Sharpe `0.834 → 0.817`; `C1_POS Top-20 H=5` Full CAGR `+6.26% → +6.01%` (`Cal +6.02%`), Sharpe `0.574 → 0.562`.

## 4. Audit of Remaining Modules Hard-Coding `252` (Not Rerun)

Grep of `\b252(\.0)?\b` across `D:\quant\research_reframe\**\*.py` (excluding third-party libraries):

| Module | Hits | Representative Usage | Notes |
|---|---:|---|---|
| `addendum.py` | 6 | L118: `fit=ols_hac(z.loc[mask,'return_'],z.loc[mask,fs],lag);row=dict(model=model,valuation=val,p` | Annualisation / Sharpe / synthetic-year constant |
| `addendum_report.py` | 2 | L23: `f[['EW','micro','reversal','size_LS','CSI1000']].corr().to_csv(R/'factor_correlation_OOS.c` | Annualisation / Sharpe / synthetic-year constant |
| `common/ledger.py` | 2 | L190: `ann_to = float((0.5 * d["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean()` | Annualised turnover multiplier (`* 252.0`) |
| `common/stats.py` | 1 | L287: `sqrt_252 = math.sqrt(252.0)` | Annualisation / Sharpe / synthetic-year constant |
| `common/tests/test_common.py` | 5 | L119: `assert abs(rows_v0["Full"]["annual_return"] - ((1.0 + 0.250018) ** (242.0 / 252.0) - 1.0))` | Annualisation / Sharpe / synthetic-year constant |
| `decision.py` | 1 | L19: `return dict(days=n,annual_return=nav[-1]**(252/n)-1,max_drawdown=np.min(nav/peak-1),sharpe` | Legacy core `performance()` — kept untouched per hard rule; superseded by `common.report.geometric_summary` |
| `l5/e0/pca_ou.py` | 6 | L4: `- Correlation-matrix PCA estimated on trailing 252 trading days (`[t-251, t]`, expanding` | Rolling lookback window parameter (not return annualisation) |
| `l5/e0/runner.py` | 2 | L225: `pca_df = compute_pca_ou_panel(ret_df, ks=PCA_KS, pca_window=252, resid_window=60)` | Rolling lookback window parameter (not return annualisation) |
| `l6/ls_regime/run_study.py` | 9 | L463: `ann_approx_trad=d_means_trad[k - 1] * (252.0 / 5.0),` | Annualisation / Sharpe / synthetic-year constant |
| `l6/r0/backtest.py` | 3 | L287: `ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan` | Annualised turnover multiplier (`* 252.0`) |
| `l6/r0/report.py` | 1 | L178: `"Strata follow `decision_v2.segment_summary` verbatim: `ALL` (`2022-01-12`–`2024-12-31`, 7` | Annualised turnover multiplier (`* 252.0`) |
| `l7/alloc/backtest.py` | 10 | L526: `sqrt_252 = np.sqrt(252.0)` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/alloc/baskets.py` | 1 | L949: `s["ann_internal_turnover"] = float(sub["one_way_turnover"].mean() * 252.0) if n_days else ` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/alloc/config.py` | 1 | L81: `MOM_LOOKBACK: int = 252` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/alloc/optimizer.py` | 2 | L92: `# Window [-252 : -21] => 231 trading days skipping most recent 21 trading days` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/alloc/real_sleeve.py` | 2 | L334: `vol_book = float(np.std(book_r, ddof=1) * np.sqrt(252.0))` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/alloc/report.py` | 1 | L50: `"Avg Turnover is annualized one-way allocation turnover (`× 252`; sector baskets also pay ` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/alloc/run_alloc.py` | 3 | L179: `vol_book_full = float(np.std(book_r_eval, ddof=1) * np.sqrt(252.0))` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/cbx/run_cbx.py` | 1 | L344: `ann_to = float((0.5 * df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean` | Annualised turnover multiplier (`* 252.0`) |
| `l7/diag/report.py` | 1 | L78: `return f"{nw['mean']*1e4:+.2f} ± {nw['se']*1e4:.2f} ({nw['mean']*252:+.1%})"` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/diag/segments_decay_conc.py` | 3 | L704: `return float((end_nav / 1_000_000.0) ** (252.0 / n_days) - 1.0)` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/diag/shapley_nulls.py` | 3 | L475: `ann_to = float((0.5 * dn["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean(` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/diag/stats.py` | 9 | L242: `log(1 + CAGR) = 252 * mean(log(1 + r_t))` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/diag/waterfall.py` | 6 | L972: `"alpha_ann": nw_a["mean"] * 252.0,` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/dr/DR7/run_dr7.py` | 1 | L80: `cagr_factor = 252.0 / float(HORIZON)` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/dr/DR9/run_dr9.py` | 1 | L122: `"overlay_ann_turnover": float(total_to / max(n, 1) * 252.0),` | Annualised turnover multiplier (`* 252.0`) |
| `l7/dr/dr_ledger.py` | 1 | L803: `ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs` | Annualised turnover multiplier (`* 252.0`) |
| `l7/e/report.py` | 2 | L188: `"Variants: **V0** = `v2` reproduction (`H=5`, `2N=100` buffer); **V1** = widened `3N=150` ` | Rolling lookback window parameter (not return annualisation) |
| `l7/e/run_e.py` | 4 | L281: `ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan` | Annualised turnover multiplier (`* 252.0`) |
| `l7/i020/diagnostics.py` | 2 | L38: `ann_to = float(daily_to * 252.0) if math.isfinite(daily_to) else np.nan` | Annualised turnover multiplier (`* 252.0`) |
| `l7/ma/run_ma.py` | 9 | L258: `ann_ret = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0 else -1.0` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/nsurf/run_nsurf.py` | 1 | L125: `ann_to = float((0.5 * d["turnover_notional"].to_numpy(dtype=np.float64) / prev_nav).mean()` | Annualised turnover multiplier (`* 252.0`) |
| `l7/o/sim.py` | 2 | L528: `ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs` | Annualised turnover multiplier (`* 252.0`) |
| `l7/p/run_step2.py` | 4 | L413: `ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan` | Annualised turnover multiplier (`* 252.0`) |
| `l7/t/c1_pos_eval.py` | 2 | L109: `m["ann_turnover"] = float(sub["turnover"].mean() * 252.0)` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/t/features_and_models.py` | 5 | L8: `3. `sg0_vol_20d`:    20-trading-day realized volatility of sg0 daily returns (std, ddof=1,` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/t/run_t.py` | 1 | L631: `"- **Controls (same 2016–2024 window, `T+1`, 20 bp cost):** `B0` always `1.0`; `Const(ē)` ` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/t/stats_eval.py` | 9 | L50: `ann_ret = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0 else -1.0` | Explicitly flagged annualisation / Sharpe / vol / turnover hard-code (not rerun) |
| `l7/x/eval_stack.py` | 2 | L15: `using strictly causal trailing 60-day [t-60, t-1] window; plus 252-day sensitivity).` | Rolling lookback window parameter (not return annualisation) |
| `l7/x/v12/run_stage1.py` | 2 | L446: `ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan` | Annualised turnover multiplier (`* 252.0`) |
| `nullmarket/generator.py` | 2 | L12: `days: int = 252` | Annualisation / Sharpe / synthetic-year constant |
| `p0/p0_4_timing.py` | 1 | L108: `return float(np.mean(np.log1p(net)) * 252 / L)` | Annualisation / Sharpe / synthetic-year constant |
| `reporting.py` | 1 | L75: `## 1. 回报表（扣成本，年化 252 交易日）` | Annualisation / Sharpe / synthetic-year constant |
| `s4/s4o_overlay.py` | 1 | L121: `tests.append(dict(K=K, valuation=val, days=len(ex), mean_daily_excess=float(ex.mean()), an` | Annualisation / Sharpe / synthetic-year constant |
| `s6/s6_overlay.py` | 1 | L40: `tests.append(dict(valuation=val, days=len(ex), annualised_excess=float(ex.mean() * 252), h` | Annualisation / Sharpe / synthetic-year constant |
| `v1_source/decision.py` | 1 | L19: `return dict(days=n,annual_return=nav[-1]**(252/n)-1,max_drawdown=np.min(nav/peak-1),sharpe` | Legacy core `performance()` — kept untouched per hard rule; superseded by `common.report.geometric_summary` |
| `v1_source/reporting.py` | 1 | L75: `## 1. 回报表（扣成本，年化 252 交易日）` | Annualisation / Sharpe / synthetic-year constant |

- Recomputed in `15.7s`, RSS `2.46 GiB`.
