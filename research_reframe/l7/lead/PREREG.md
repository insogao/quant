# L7 S3 (E025 / I028) — Daily Cross-Stock Lead–Lag Features (`l7/lead`) Pre-Registration

- **Date frozen:** 2026-12-04 (written BEFORE computing any S3 model or real-label IC result)
- **IDs:** Idea `I028`, Experiment `E025`, `trial_family = "l7_lead"`.
- **Governance:** `2022–2024` validation window is spent (`C1_POS` was selected on these years). Any positive result is a candidate for future out-of-sample testing, not a standalone finding.

## 1. Data & Hard Boundary
- **Strict cutoff:** Strictly `<= 2024-12-31` (`assert_max_date_le_2024` on every daily & minute source). Minute files filtered strictly to `{2020, 2021, 2022, 2023, 2024}.parquet` BEFORE opening. Zero interpolation of missing bars or days.
- **Causal Group Definitions (all `<= t`, zero look-ahead):**
  - **Group (a) — Monthly causal correlation clusters (`k ∈ {30, 60}`):** Rebuilt at the close of the last trading day of each calendar month strictly using trailing 250-trading-day daily stock returns `<= month_end` (requiring `>= 120` valid days; row-standardized so Euclidean K-Means distance is identically `2*(1 - corr)`), then frozen for all trading days of the following calendar month. Stocks with `< 120` valid days receive `NaN`.
  - **Group (b) — PIT Shenwan Level-1 (`sw_l1`):** Point-in-time industry membership from `common.data.load_truncated_panel` (replaces static `cb_quant_db.industry_membership` per architect correction; zero look-ahead).
- **Leaders:** Within each active group on day `t`, leaders = top 10% of tradable stocks by trailing 20-day mean `amount` (`size_proxy`, strictly `<= t`; minimum 1 leader for groups with `>= 5` valid stocks).

## 2. Exact 20 Causal Lead–Lag Features (All `<= t` Close + Day `t` Minute Bars)
All 20 features leave missing values native (`NaN`) for LightGBM (never median-imputed):

| # | Feature | Group | Definition (Strictly `<= t`) |
|---:|---|---|---|
| 1 | `lead_sw_ret1` | PIT `sw_l1` | Equal-weight 1-day return (`ret1`) of `sw_l1` leaders on day `t` |
| 2 | `lead_sw_ret5` | PIT `sw_l1` | Equal-weight 5-day return (`ret5`) of `sw_l1` leaders on day `t` |
| 3 | `lead_sw_gap1` | PIT `sw_l1` | Own `ret1` minus `lead_sw_ret1` (1d catch-up gap) |
| 4 | `lead_sw_gap5` | PIT `sw_l1` | Own `ret5` minus `lead_sw_ret5` (5d catch-up gap) |
| 5 | `grp_sw_ret1` | PIT `sw_l1` | Equal-weight 1-day return of all tradable stocks in `sw_l1` |
| 6 | `grp_sw_ret5` | PIT `sw_l1` | Equal-weight 5-day return of all tradable stocks in `sw_l1` |
| 7 | `lead_sw_close30` | PIT `sw_l1` | Equal-weight last-30-minute return (`14:30→15:00` CST) of `sw_l1` leaders on day `t` |
| 8 | `beta_sw_lag1` | PIT `sw_l1` | Exact trailing-20-day OLS beta of own 5m return on 1-bar-lagged (`5m`) `sw_l1` leader 5m return (intra-day bars only, `>= 100` valid bars) |
| 9 | `beta_sw_lag2` | PIT `sw_l1` | Exact trailing-20-day OLS beta of own 5m return on 2-bar-lagged (`10m`) `sw_l1` leader 5m return |
| 10 | `beta_sw_lag3` | PIT `sw_l1` | Exact trailing-20-day OLS beta of own 5m return on 3-bar-lagged (`15m`) `sw_l1` leader 5m return |
| 11 | `lead_c30_ret1` | `clust30` | Equal-weight 1-day return of `clust30` leaders on day `t` |
| 12 | `lead_c30_ret5` | `clust30` | Equal-weight 5-day return of `clust30` leaders on day `t` |
| 13 | `lead_c30_gap1` | `clust30` | Own `ret1` minus `lead_c30_ret1` |
| 14 | `lead_c30_gap5` | `clust30` | Own `ret5` minus `lead_c30_ret5` |
| 15 | `grp_c30_ret1` | `clust30` | Equal-weight 1-day return of all tradable stocks in `clust30` |
| 16 | `lead_c30_close30` | `clust30` | Equal-weight last-30-minute return (`14:30→15:00` CST) of `clust30` leaders on day `t` |
| 17 | `beta_c30_lag1` | `clust30` | Exact trailing-20-day OLS beta of own 5m return on 1-bar-lagged (`5m`) `clust30` leader 5m return |
| 18 | `lead_c60_ret1` | `clust60` | Equal-weight 1-day return of `clust60` leaders on day `t` |
| 19 | `lead_c60_gap1` | `clust60` | Own `ret1` minus `lead_c60_ret1` |
| 20 | `lead_c60_gap5` | `clust60` | Own `ret5` minus `lead_c60_ret5` |

## 3. Positive Control (Must Pass First)
Before evaluating real labels, plant a synthetic leader-to-follower catch-up lag in fold 2023 labels (`y_syn = y_shuffled_within_day + 0.50 * (-lead_sw_gap1)`), train `C1_POS` (without LEAD) vs `C1_POS + LEAD` under the exact same pipeline, and confirm `C1_POS + LEAD` recovers the planted lag (`ΔIC > +0.05`, `HAC6 t > 5.0`) and assigns dominant gain importance to the `LEAD` features.

## 4. Model, Primary Test & Descriptive Outputs
- **Model:** Reuse Module A's reproduced `A0` (`C1_POS`) LightGBM pipeline (`BASE_74` median-imputed + 15 `POS` native NaN + 20 `LEAD` native NaN = 109 features; frozen `A0` hyperparameters per fold: `{2023: (15, 2000), 2024: (63, 200), 2025: (63, 200)}`; 5 deterministic seeds `42..46` averaged; folds `2023/2024/2025` validating on `2022/2023/2024`).
- **Primary Test (`l6/a0_vol` protocol):**
  - Paired daily RankIC `(C1_POS + LEAD) − C1_POS` across pooled `2022–2024` validation days (`HAC6`, `lags = 6`),
  - **Holm–Bonferroni `m = 2`** across `{ex_open_limit, all}` at two-sided `α = 0.05`,
  - **TOST equivalence test** with bound `±0.004`.
  - **Pass criterion:** Positive `ΔIC` with `p_Holm < 0.05` on `ex_open_limit` (or both measures); otherwise classify per TOST (`Equivalent within ±0.004` vs `Inconclusive` vs `Worse`).
- **Descriptive outputs:** V4 Net ledger three-lens + per-year returns table (with `geometric_summary`: CAGR, log-growth `×242`, arith bp/d, `σ²/2` vol drag, MDD, Calmar, Sharpe, turnover), `D10 − EW` vs `EW − D1` decile asymmetry split, and top `LEAD` feature gain shares.
