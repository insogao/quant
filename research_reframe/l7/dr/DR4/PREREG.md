# DR4 Pre-Registration — Drawdown Decomposition of Module B (Common-Cause Failure Ceiling)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR4`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR4), `IDEAS_V2_O2.md` (R5 — Common-Cause Failure)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / diagnostic ceiling estimates only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Inputs & Portfolios

- **Primary B ledger:** `common.ledger.run_loser_exit_ledger` with frozen Primary B parameters (`M = 100, q = 30%, H = 5, 1M RMB`, equal-weight entry, backfill past M), run on both `Full` and `ex-BSE` universes (`2022–2024`).
- **Reference benchmarks:** No-Exit control (`M = 100, exit_mode='no_exit'`), V4 baseline (`common.ledger.run_preset("V4")`), and `EW_univ`.
- **Common-factor series (strictly `<= 2024-12-31`):**
  - `sg0`: causal weekly-frozen bottom-liquidity-tercile equal-weight daily return (`common.data.load_open_based_sg0_and_ew`), plus `sg0_exbse` computed identically excluding BSE.
  - `ew`: equal-weight all-market daily return (`common.data.load_open_based_sg0_and_ew`).
  - `csi1000`: CSI 1000 index (`sh000852`) via `common.data.load_index_daily`.

## 2. Frozen Primary Metric & Estimation

- **Primary (frozen):** Share of Primary B's drawdown explained by the `sg0` low-liquidity common factor (`CCF_share`), estimated via:
  1. **Peak-to-trough drawdown episodes** of Primary B (all distinct peak-to-trough episodes with depth `>= 5%`, plus the single worst MDD episode):
     - Daily regression `r_B(t) = α + β_sg0 * r_sg0(t) + ε_t` (using both **trailing causal 120-day `β_sg0`** estimated strictly prior to each episode and **full-sample OLS `β_sg0`** as cross-check).
     - For each episode `e`, `CCF_share_e = (Σ_{t in e} β_sg0 * log(1 + r_sg0(t))) / (Σ_{t in e} log(1 + r_B(t)))`.
     - Frozen headline: **MDD-episode `CCF_share`** and **depth-weighted mean `CCF_share`** across all `>= 5%` drawdown episodes, alongside drawdown-day regression `R^2_dd` (OLS `R^2` restricted to drawdown-descent days).
  2. **Implied exit-rule ceiling:** `max_idiosyncratic_MDD_reduction = (1 - CCF_share) * |MDD_B|`.
- **Inference & Controls:**
  - Politis–Romano stationary bootstrap (`mean_block = 20, B = 5,000`) 95% CI for `β_sg0`, `R^2_full`, `R^2_dd`, and `CCF_share`.
  - Date-shuffled factor placebo (`B = 1,000`) verifying null `CCF_share ≈ 0`.
  - Multi-factor comparison (`sg0` vs `ew` vs `csi1000` vs `sg0 + ew`).
  - Reported across `Full`, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`).
- **Diagnostic interpretation thresholds (from O2 R5):**
  - `CCF_share >= 0.70`: Drawdown is predominantly common-cause (`sg0`); single-name exit rules cannot materially fix MDD.
  - `0.40 <= CCF_share < 0.70`: Mixed common-cause and idiosyncratic drawdown.
  - `CCF_share < 0.40`: Predominantly idiosyncratic drawdown; exit-rule optimization has meaningful headroom.
