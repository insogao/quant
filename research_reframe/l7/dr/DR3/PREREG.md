# DR3 Pre-Registration — Cost-Aware, Age-Aware Exit (Marginal Value Theorem + Age Hazard)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR3`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR3), `IDEAS_V2_O2.md` (E1 — Marginal Value Theorem + R1 — Age Hazard / Frailty)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / candidate-only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Mechanism Check — Age Hazard & Frailty (O2 R1)

- Run Primary B (`M=100, q=30%, H=5, 1M RMB`) logging every held stock on every review day: `(holding_age_days, age_bucket ∈ {1–5, 6–10, 11–20, 21–40, 41+}, rank_pct, entry_rank, exited)`.
- Compute empirical discrete-time exit hazard rate per age bucket and fit logistic regression of exit indicator on `log(1 + age_days)` (a) unconditionally and (b) controlling for `entry_rank` (testing Vaupel frailty selection vs genuine age dependence).

## 2. Cost-Aware MVT & Age-Aware Exit Rules

- **Frozen Primary Rule (`MVT_PRIMARY`):**
  - Exit a held name on review day `t` when `rank_pct(held) < rank_pct(best_replacement) - hurdle(cost)`, where `rank_pct(best_replacement)` is the mean percentile rank of the top-10 unheld candidates on day `t`, and `hurdle(cost) = 0.60 + 0.15 * (stock_RT_cost_bps / 100.0)` (higher round-trip cost widens the retention hurdle).
- **Declared Sensitivity Grids (all cells reported, no cherry-picking):**
  - MVT grid (9 cells): `h_base ∈ {0.50, 0.60, 0.70}` × `c_scale ∈ {0.0, 0.15, 0.30}`.
  - Age-aware `q(age)` grid (12 cells): `age_cut ∈ {10, 20, 40}` × `(q_young, q_old) ∈ {(0.40, 0.20), (0.35, 0.20), (0.30, 0.15), (0.20, 0.35)}`.
- **Frozen Control — Age-Matched Random Exit (`B = 200`):**
  - On each review day `t`, draw exact same number of random exits inside each of the 5 holding-age buckets (`1–5, 6–10, 11–20, 21–40, 41+` trading days) as `MVT_PRIMARY` (and separately for Primary B).

## 3. Frozen Primary Test

- **Frozen Primary:**
  1. Paired `Δ log-growth = g(MVT_PRIMARY) - g(Primary B)` (mean daily log return diff × 242, stationary bootstrap `mean_block = 20, B = 5,000`), AND
  2. Empirical `p_perm = (1 + #{null_g >= obs_g}) / (200 + 1)` of `MVT_PRIMARY` vs **age-matched random exit (`B = 200`)**.
- Evaluated on `Full`, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`).
- **Verdict rule:**
  - `PASS_CANDIDATE`: `MVT_PRIMARY` beats Primary B (`Δg > 0, p < 0.05` on `ex-2024-09..11` or `Full`) AND beats age-matched random exit (`p_perm < 0.05`).
  - `BEATS_NULL_NOT_B`: Beats age-matched random exit (`p_perm < 0.05`) but does NOT beat Primary B significantly (`Δg <= 0` or `p >= 0.05`).
  - `FAIL`: Does not beat age-matched random exit.
