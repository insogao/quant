# DR7 Pre-Registration — Score → Log-Growth Curve (Therapeutic Window Test)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR7`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR7), `IDEAS_V2_O2.md` (P1 — Therapeutic Window)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / candidate-only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never interpolate or fill missing/halted returns. Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Data & Binning

- **Predictions:** Frozen `C1_POS` (`fold2023_POS`, `fold2024_POS`, `fold2025_POS`) via `common.data.load_explicit_predictions`.
- **Labels:** Recomputed strictly truncated `hold_exec5` (5-day open-to-open holding return `adj_open[t+6]/adj_open[t+1] - 1`, `NaN` if halted/suspect/exceeding 2024-12-31) and `hold_resid5` from `common.data.load_truncated_panel(use_cache=True)`.
- **50 Percentile Bins:** On every signal date `t` with at least 500 finite scored stocks, sort stocks ascending by `C1_POS` prediction and assign 50 equal-count percentile bins `b = 1..50` (`b=1` = `[0%, 2%)` worst scores; `b=50` = `[98%, 100%]` highest scores).

## 2. Frozen Primary Test & Curves

For each bin `b ∈ {1..50}` (evaluated across `Full`, `ex-BSE`, `ex-2024-09..11` with 5-day label-window purge via `common.report.purge_label_window_dates`, and per year `2022, 2023, 2024`):
1. **Bin-Portfolio H5 Curve (primary portfolio-level):**
   - On each signal date `t`, compute the equal-weight bin return `R_{b,t} = mean_{i in bin b} r_{i,t}` (~80–100 stocks per bin).
   - Average across all 5 non-overlapping H5 phase cohorts (`t mod 5 = 0..4`):
     - Annualized arithmetic return: `μ_port(b) = mean_t(R_{b,t}) * (242 / 5)`
     - Annualized log-growth: `g_port(b) = mean_t(log(1 + R_{b,t})) * (242 / 5)`
     - Annualized variance drag: `½ Var_t(R_{b,t}) * (242 / 5)`
     - Realized cohort-averaged CAGR, MDD, Calmar, Sharpe.
2. **Single-Stock H5 Curve (individual-name toxicity / lottery check):**
   - Mean single-stock arithmetic return `μ_indiv(b) = mean(r_{i,t}) * (242 / 5)`
   - Mean single-stock log-growth `g_indiv(b) = mean(log(1 + r_{i,t})) * (242 / 5)`
   - Cross-sectional H5 volatility `sd_indiv(b)`, variance drag `½ sd_indiv(b)^2 * (242 / 5)`, and left-tail rate `P(r_{i,t} < -15%)`.
3. **20%-Wide Sliding Window Check (`[p, p+20%]`, `p ∈ {0, 5, ..., 80}`, 17 windows, `M=100` & `M=10` random draws, `B=100`):** Directly tests O2 P1's finite-diversification therapeutic window.

### Frozen Primary Verdict Rule
- Locate `b*_g = argmax_b g(b)` and `b*_μ = argmax_b μ(b)` on both bin-portfolio and single-stock 50-bin curves.
- Compute Politis–Romano stationary block bootstrap (`mean_block = 20` trading days, `B = 2,000`) 95% CIs on `b*_g`, `b*_μ`, and the separation `Δb = b*_μ - b*_g`, plus paired bootstrap test of `g(b*_g) - g(50)` and `g(45..49) - g(50)`.
- **Control:** Within-day score permutation null (`B = 200`) verifying flat curves.
- **Verdict:**
  - `INTERIOR_PEAK`: Bootstrap 95% CI of `b*_g` excludes bin 50 (top 2%) while `b*_μ` sits at or above `b*_g` AND `g(b*_g) > g(50)` at `p < 0.05` (two-sided stationary bootstrap) on the `Full` or `ex-2024-09..11` portfolio curve.
  - `TOP_MONOTONIC` (or `SINGLE_STOCK_ONLY`): Portfolio log-growth peaks at the top tail (bin 50 inside 95% CI), reporting separately whether single-stock log-growth exhibits an interior peak due to lottery volatility.
