# DR6 Pre-Registration — Sibling Ranking (Within-Cell vs Between-Cell IC & Best-Sibling Book)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR6`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR6), `IDEAS_V2_O4.md` (G2 — Within-Sibling Design)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / candidate-only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never interpolate or fill missing data. Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Tight Sibling Cell Definitions (Strictly Causal / PIT)

Using `common.data.load_truncated_panel(use_cache=True)` and frozen `C1_POS` predictions (`2022–2024`, label `hold_resid5`, plus `hold_resid5_exbse` for `ex-BSE`):
- **Primary tight cells (`sw_l1 × size_tercile × liq_tercile`):**
  - `sw_l1`: strictly PIT Shenwan L1 industry.
  - `size_tercile`: `size_group` (cross-sectional tercile of trailing 20d mean RMB turnover `size_proxy`, canonical size proxy in `panel.parquet`).
  - `liq_tercile`: cross-sectional tercile of causal trailing 20d Amihud illiquidity `mean_20d(|ret1| / amount)` (within each date, strictly lagged/causal up to day `t`).
  - Require `>= 5` valid scored stocks per cell-day.
- **Secondary cell checks (all reported):**
  1. `sw_l1 × size_group` (industry × size/liquidity tercile),
  2. `sw_l1 × board × size_group` (exact same exchange board & limit rules),
  3. **Random-cell permutation control (`B = 200`):** Randomly assign stocks to cells matching exact daily cell-size counts (destroying style stratification; expected within-cell IC ≈ total IC).

## 2. Frozen Primary Metric & Decomposition

- On every signal day `t`:
  - **Total IC:** Cross-sectional Spearman RankIC `corr_rank(pred_i, y_i)` (and Pearson IC on rank-standardized variables) across all stocks belonging to valid tight cells (`n_cell >= 5`).
  - **Within-cell IC:** Demean both `rank_pct(pred)` and `rank_pct(y)` within each tight cell `c` on day `t`, then compute cross-sectional correlation `corr(pred_within, y_within)` (and mean cell-level Spearman IC weighted by `n_cell - 1`).
  - **Between-cell IC:** Cross-sectional correlation of cell means `(mean_c(pred), mean_c(y))` weighted by `n_cell`.
  - **Variance-weighted identity (Pearson on standardized ranks):** `IC_total = w_within * IC_within + w_between * IC_between` (reported explicitly!).
- **Frozen Primary Ratio:** **`Ratio = mean_t(IC_within) / mean_t(IC_total)`** with HAC6 (`common.stats.newey_west_mean(horizon=5)`) and Politis–Romano stationary bootstrap (`mean_block = 20, B = 2,000`) 95% CI, across `Full`, `ex-BSE`, `ex-2024-09..11` (label-window purged), and per year (`2022, 2023, 2024`).
- **Interpretation (O4 G2):**
  - `Ratio >= 0.80`: Direct stock-selection signal dominates (minimal population-stratification inflation).
  - `0.50 <= Ratio < 0.80`: Meaningful mix of within-cell selection and between-cell style stratification.
  - `Ratio < 0.50`: Majority of C1_POS IC comes from between-cell style stratification rather than within-sibling ranking.

## 3. Best-Sibling Long-Only Book (M = 100, H = 5, 1M RMB)

- Construct a style-balanced **Best-Sibling Ranking**: on each signal day `t`, rank stocks strictly **within** each valid tight cell (`within_rank = 1, 2, ...` best to worst), then interleave top-1 from each cell (ordered by cell size / tie-broken by score), then top-2, etc. (ensuring balanced cell representation without letting one hot style cell fill all 100 slots).
- Feed into `common.ledger.run_loser_exit_ledger` (`M = 100, q = 30%, H = 5, 1M RMB`) across `Full` and `ex-BSE`.
- **Controls:**
  1. Primary B (`M = 100, q = 30%, H = 5, 1M RMB`),
  2. **Cell-matched random sibling book (`B = 200`):** Same cell quotas, choosing siblings uniformly at random inside each cell!
- Report opening returns table (CAGR, log-growth ×242, MDD, Calmar, Sharpe, turnover) across `Full`, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`).
