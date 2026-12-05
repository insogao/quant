# L7 CONF Pre-Registration (`I042` — C1 Uncertainty Head & C2 IC Predictability)

- **Date frozen:** 2026-12-04 (frozen BEFORE running any CONF code or inspecting any CONF outputs)
- **Source specification:** [`L7_CONF_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_CONF_SYNTHESIS_v0.2.md) (adopting all blocking fixes B1–B6 from Opus & Gemini reviews)
- **Idea ID:** `I042` (already registered in `ideas.csv`); **Experiment ID:** next free `E` ID assigned dynamically at log time (`trial_family = "l7_conf"`).
- **Selection Channel Disclosure (7th channel):** C2's market-state features (`ew_vol20`, `breadth`, `limit_down_share`, `disp_20d`, `amt_z`, `ew_ret`) were previously examined in `l7/t` and `l7/bdyn` on 2016–2024 (including 2022–2024). This is explicitly declared as Selection Channel #7.
- **Hard Rules:**
  - CPU only (`POLARS_MAX_THREADS = 6`, `LGBM_N_JOBS = 6`, max 6 workers; GPU left untouched for concurrent MF).
  - Strictly `date <= 2024-12-31` (`assert_max_date_le_2024`) on every table; never touch `D:\quant\qmt`.
  - Fixed **242-day / calendar-time / actual-year** annualisation (`common/report.py`).
  - Lenses: `Full`, `ex-BSE`, `ex-2024-09..11`, plus per calendar year (`2022, 2023, 2024`).
  - `2022–2024` is already spent -> all 2022–2024 results are strictly **descriptive / candidate-only**.

## 1. Family & Holm Correction (`m = 2`)
Holm-Bonferroni `m = 2` is applied across the two pre-registered primary tests:
1. **P1 (C1 Step-0 Primary):** Measure **(a) Vintage Disagreement** (`|rank(fold2024) − rank(fold2025)|` on `2024`), `T1` 5×3 double-sort `narrow − wide` cost-free H5-sleeve excess (two-sided stationary bootstrap `block=20` / HAC6, `ex-2024-09..11` primary lens; Full & ex-BSE also reported). Measures **(c)** and **(b)** are evaluated under the same protocol and reported transparently.
2. **P2 (C2 Stage-1 Primary):** Out-of-sample Clark–West (2007) test (`2014–2021` OOS, `label_end <= 2021-12-31`) of the full 9-feature purged Ridge model vs the own-lagged-IC-only baseline, using HAC(`>= 20` lags) and stationary block bootstrap (`mean_block = 20`).

## 2. C1 Uncertainty Head — Step 0 (Zero Quantile Training Until Gate Clears)
### 2.1 Three Step-0 Uncertainty Measures (Execution order: (a), then (c), then (b))
All use the exact Module A `A0` (`C1_POS`) feature set (`BASE_74 + 15 POS`), folds (`2023, 2024, 2025` -> val `2022, 2023, 2024`), frozen `A0` hyperparameters (`FROZEN_A0_HP`), and 5 deterministic seeds (`SEEDS`), verifying `|IC(A0) - IC(C1_POS)| <= 0.005` on every fold:
- **(a) Vintage Disagreement (Frozen C1 Primary):** `u_a(i, t) = |rank(pred_fold2024(i, t)) − rank(pred_fold2025(i, t))|` on `2024`, where BOTH `fold2024` (trained `<= 2022-12-31`) and `fold2025` (trained `<= 2023-12-31`) score `2024` out-of-sample. (Descriptive bonus: `|rank(fold2023) − rank(fold2024)|` on `2023` also logged.)
- **(c) Single `|residual|` Head (`2022–2024`):** LightGBM with frozen `A0` hyperparameters and identical folds predicting `log(|hold_resid5 − y_hat_ret_oof| + 1e-4)` on `C1_POS` features, where `y_hat_ret_oof` is the strictly in-fold purged OOF A0 prediction linearly calibrated onto `hold_resid5` units inside each training fold, with internal purged early stopping (`gap >= 6` days) strictly inside the training fold (5-seed average).
- **(b) Seed Disagreement (`2022–2024`):** Cross-seed standard deviation `std(pred_seed_0..4, ddof=1)` of the 5 A0 seeds.

### 2.2 Daily Cross-Sectional Residualisation (`w_hat`)
For each day `t` on the tradeable eligible set (`ex-BSE` fitted separately!), regress `rank(u_raw)` via OLS on intercept + centered `rank` and `rank²` of:
1. `score` (frozen `C1_POS` prediction),
2. `vol20` (20d realized vol),
3. `vol5` (5d realized vol of `ret1`),
4. `IVOL` (20d residual vol vs EW market, Ang et al. 2006),
5. `MAX5_21` (mean of top-5 daily returns in trailing 21d, Bali et al. 2011),
6. `price` (`close` level),
7. `amount20` (`size_proxy` — NOT both `size_proxy` and `amount20`; limitation stated: no true historical market cap exists locally),
8. `ipo_age` (`ipo_age_days`),
plus board/limit-band dummies (`is_chinext_20`, `is_star_20`, `is_bse_30` [omitted in `ex-BSE`], `st_proxy`). Residual `w_hat` is guaranteed orthogonal to all regressors on every day.

### 2.3 Pre-Test Power (`MDE80`), `T1` 5×3 Double Sort, Mechanism & Risk-Penalty Controls
- **Power first (`MDE80`):** Before inspecting measures, run `B = 200` random tercile placebo splits inside D10×5 score quintiles to estimate paired daily `SE` and `MDE80 = 2.802 * SE` (for both 2024 and 2022–2024). If `MDE80 > 4 bp/d`, flag T1 as **descriptive only**.
- **T1 test:** Inside top score decile (`D10`), 5×3 double sort (`5` score quintiles × `3` `w_hat` terciles). Compute daily paired `narrow − wide` cost-free H5-sleeve excess (bp/d, overlapping 5-day open-to-open cohorts) and log-growth (`×242`), averaged across the 5 score sub-bins.
- **Mechanism check:** Incremental Fama–MacBeth regression of future 5-day realized IVOL and future `-9%`/limit-down incidence on `w_hat` AFTER controlling for HAR-type risk (`vol5, vol20, IVOL, MAX5_21`) and board/ST dummies.
- **Main economic control (9 Risk-Penalty Books vs Width Books on Primary B rules):**
  - Run `z = rank(score) − λ · rank(R)` for `λ ∈ {0.5, 1.0, 2.0}` × `R ∈ {vol20, IVOL, MAX5_21}` on exact Primary B rules (`M=100, H=5, q=30%, 1M RMB, decision_v3` costs/lots/limits).
  - Run width books `z = rank(score) − λ · rank(w_hat)` (`λ ∈ {0.5, 1.0, 2.0}`, `λ=1.0` frozen primary) on the same B rules.
  - A width book must beat the **best of the 9 risk-penalty books** (not merely Primary B or random skip).
- **Gate for Quantile Models:** Train quantile models (`α ∈ {0.1, 0.5, 0.9}` with documented target change, rearrangement, per-α pinball early stopping, in-fold `min_child_samples` selection, and unwinsorised coverage by board × vol) **ONLY IF** some step-0 measure in (a)–(c) shows `T1 narrow − wide > 0` with `p < 0.10` **AND** its width book beats the best risk-penalty book. Otherwise STOP C1 at Step 0.

## 3. C2 IC Predictability
### 3.1 Stage 1 (`2011–2021` Construction, `2014–2021` OOS)
- **Proxy universe:** Bottom `amount20` tercile (`sg0`, causal weekly-frozen `amt20` bottom tercile, identical to `l7/t` / `common/data.py`), built from `daily_ext_2011_2019` + `panel` (`2020–2021`). Limitations explicitly noted: 2011–2019 lacks PIT ST and early years have no BSE.
- **Proxy signal & label:** `signal = -rank(ret5)`, target = daily cross-sectional Spearman `IC_t` against `hold_exec5(t) = adj_open[t+6]/adj_open[t+1] - 1`, enforcing **`label_end <= 2021-12-31`** strictly.
- **9 Pre-declared causal features (`<= t` close):** `ew_vol20`, `breadth_5d`, `disp_20d`, `amt_z_20_250`, `limit_down_5d`, `ew_ret_5d`, `ew_ret_20d`, `sml_20d`, and `lagged_ic_z` (20-day mean of signal's own IC ending `<= t - 6`, z-scored on a strictly causal trailing 250-day rolling window).
- **Model & Leakage Controls:** Expanding-window Ridge refit monthly (min 500 training days, strictly `label_end <= prev_month_end`, i.e., `s <= t - 6`). Ridge `α ∈ {0.1, 1, 10, 100, 1000, 10000}` selected inside each training window via 5-fold **purged time-series CV (`gap >= 6` days)** with `StandardScaler` fitted strictly within each fold.
- **Primary test (P2):** Campbell–Thompson `R²_OOS` and Clark–West (2007) test against an **own-lagged-IC-only** Ridge baseline (same purged expanding refit), with HAC(`lags >= 20`) + stationary block bootstrap (`mean_block = 20`, `B = 5000`) + exhaustive circular-shift null (`>= 60` days).

### 3.2 Stage 2 (`C1_POS`, `2022–2024` Descriptive — Frozen Model, No Refit) & Economics
- Apply the frozen Stage-1 model (fitted strictly on `label_end <= 2021-12-31`, ZERO refit) directly to `C1_POS` `2022–2024` features (with `C1_POS`'s own causal rolling z-scored lagged IC ending `<= t - 6`). Report OOS `R²`, Clark–West, Spearman correlation (`Full` & `ex-2024-09..11`), and correlation with `bdyn I1`.
- **Economics (descriptive, `t-1` close -> `t` open execution; CB lens dropped):**
  - Low-IC state: predicted IC at `t-1` in bottom tercile of causal trailing 250d window (`e_t = 0.6` if low-IC else `1.0`).
  - **(i) Active-part timing diagnostic:** `r = r_EW + e_t · (r_B − r_EW)` vs `Const(e_bar)` and exhaustive circular-shift null (`>= 60` days), explicitly separating the alpha-timing leg `e_t · (r_B − r_EW)` from the beta-timing leg `e_t · r_EW`.
  - **(ii) Long-only implementable version:** When predicted IC is in the bottom tercile, pause Primary B's scheduled exits and entries (hold). Compare against Primary B, exhaustive circular-shift null (`>= 60` days) on the pause sequence, and matched random-pause control (`B = 200`).
