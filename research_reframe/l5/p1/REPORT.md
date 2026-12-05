# L5-P1 Report: Strong Nonlinear Learner (LightGBM) Reading Frozen L4 Representations

- **Specification:** `D:\quant\research_reframe\l5_design\L5_P1_PREREG.md` (frozen pre-registration).
- **Scope & Boundary:** Fold `2025` validating on `2024` (**224** trading days; **zero** test-year `>= 2025-01-01` or holdout `>= 2026-10-01` access).
- **Inference:** Daily paired Newey-West HAC (lags=6), two-sided Holm-Bonferroni over the pre-registered **2 comparisons (`P1-B - P1-A`, `P1-B - P1-D`) × 2 measures = 4 tests**, TOST equivalence bound **|Δ| < 0.004**.
- **Power note (pre-registered):** Single validation year (~224 days, MDE ≈ 0.025). Non-significant comparisons where TOST does not pass are strictly *Inconclusive* (un-detected at this precision; cannot conclude no gain).

## 1. Results Table (All Groups, Both Measures)

| Group | Description | Measure | Mean Daily IC | SE (HAC6) | Comparison | Δ IC | Paired HAC6 t | Holm p (m=4) | TOST p (|Δ|<0.004) | 90% CI | TOST Conclusion |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| **P1-A** | C0: 74 L3 (reused E0′) | `ex_open_limit` | 0.10519 | 0.01882 | — (baseline) | — | — | — | — | — | Baseline |
| **P1-A** | C0: 74 L3 (reused E0′) | `all` | 0.10560 | 0.01873 | — (baseline) | — | — | — | — | — | Baseline |
| **P1-B** | 74 L3 + 128 `pre_100` (primary) | `ex_open_limit` | 0.10603 | 0.02115 | `P1-B - P1-A` *(primary)* | +0.00084 | +0.113 | **1.0000** | 0.3357 | [-0.01141, +0.01309] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-B** | 74 L3 + 128 `pre_100` (primary) | `all` | 0.10664 | 0.02106 | `P1-B - P1-A` *(primary)* | +0.00104 | +0.141 | **1.0000** | 0.3444 | [-0.01110, +0.01319] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-B** | 74 L3 + 128 `pre_100` (vs ctrl) | `ex_open_limit` | 0.10603 | 0.02115 | `P1-B - P1-D` *(secondary)* | -0.00216 | -0.599 | **1.0000** | 0.3041 | [-0.00807, +0.00376] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-B** | 74 L3 + 128 `pre_100` (vs ctrl) | `all` | 0.10664 | 0.02106 | `P1-B - P1-D` *(secondary)* | -0.00171 | -0.485 | **1.0000** | 0.2575 | [-0.00750, +0.00408] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-C** | 128 `pre_100` only (diagnostic) | `ex_open_limit` | 0.08816 | 0.02283 | `P1-C - P1-A` *(diag)* | -0.01702 | -1.055 | — *(raw p=0.2915)* | 0.7901 | [-0.04357, +0.00952] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-C** | 128 `pre_100` only (diagnostic) | `all` | 0.08815 | 0.02278 | `P1-C - P1-A` *(diag)* | -0.01744 | -1.084 | — *(raw p=0.2783)* | 0.7983 | [-0.04391, +0.00902] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-D** | 74 L3 + 128 `random_frozen` (ctrl) | `ex_open_limit` | 0.10818 | 0.02046 | `P1-D - P1-A` *(ctrl)* | +0.00299 | +0.565 | — *(raw p=0.5718)* | 0.4247 | [-0.00572, +0.01171] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |
| **P1-D** | 74 L3 + 128 `random_frozen` (ctrl) | `all` | 0.10835 | 0.02039 | `P1-D - P1-A` *(ctrl)* | +0.00275 | +0.520 | — *(raw p=0.6033)* | 0.4068 | [-0.00596, +0.01146] | Inconclusive (un-detected at MDE≈0.025; cannot conclude no gain) |

## 2. Top 20 Features by Importance in P1-B (Split-Gain at Selected Iteration)

- **L4 (`pre_100`) features in Top 20:** **3 / 20**.
- **Total L4 (`pre_100`) importance across all 128 dims:** **32.33%** of total split gain (**39.23%** of total splits); remaining **67.67%** from the 74 L3 features.
- *(Reference control P1-D `random_frozen`)*: **0 / 20** in top 20, **22.20%** total split gain across all 128 random dims.

| Rank | Feature | Source | Family | Split Gain | Gain Share | Splits | Split Share |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | `log_amount_ema2` | L3 | 流动性/规模类 | 1534.27 | 11.10% | 68 | 1.62% |
| 2 | `rv_ema4` | L3 | 短窗口/日内类 | 475.25 | 3.44% | 29 | 0.69% |
| 3 | `rv_ema16` | L3 | 短窗口/日内类 | 360.86 | 2.61% | 42 | 1.00% |
| 4 | `log_amount_ema32` | L3 | 流动性/规模类 | 333.55 | 2.41% | 55 | 1.31% |
| 5 | `rv_ema2` | L3 | 短窗口/日内类 | 305.41 | 2.21% | 33 | 0.79% |
| 6 | `vol20` | L3 | 长窗口位置/动量（≥20 日） | 304.96 | 2.21% | 48 | 1.15% |
| 7 | `log_amount_ema4` | L3 | 流动性/规模类 | 297.97 | 2.16% | 20 | 0.48% |
| 8 | `ret1_ema32` | L3 | 长窗口位置/动量（≥20 日） | 285.47 | 2.07% | 60 | 1.43% |
| 9 | `pre_100_d111` | L4 (`pre_100`) | L4_pre_100 | 279.48 | 2.02% | 67 | 1.60% |
| 10 | `rv_diff64` | L3 | 长窗口位置/动量（≥20 日） | 198.53 | 1.44% | 88 | 2.10% |
| 11 | `rv_diff16` | L3 | 短窗口/日内类 | 197.09 | 1.43% | 82 | 1.96% |
| 12 | `ret20` | L3 | 长窗口位置/动量（≥20 日） | 194.86 | 1.41% | 89 | 2.13% |
| 13 | `pre_100_d086` | L4 (`pre_100`) | L4_pre_100 | 193.91 | 1.40% | 27 | 0.65% |
| 14 | `rv_ema32` | L3 | 长窗口位置/动量（≥20 日） | 176.56 | 1.28% | 36 | 0.86% |
| 15 | `pre_100_d065` | L4 (`pre_100`) | L4_pre_100 | 173.58 | 1.26% | 30 | 0.72% |
| 16 | `rv_ema8` | L3 | 短窗口/日内类 | 171.43 | 1.24% | 23 | 0.55% |
| 17 | `afternoon` | L3 | 短窗口/日内类 | 165.29 | 1.20% | 58 | 1.39% |
| 18 | `rv_ema64` | L3 | 长窗口位置/动量（≥20 日） | 163.87 | 1.19% | 37 | 0.88% |
| 19 | `ret1_ema16` | L3 | 短窗口/日内类 | 163.65 | 1.18% | 43 | 1.03% |
| 20 | `close_location` | L3 | 极值类（max/min/高低点） | 160.81 | 1.16% | 62 | 1.48% |

## 3. Deviations from Specification

**None.** All pre-registered specifications in `L5_P1_PREREG.md` and task constraints were followed strictly:

- **Exact C0 reuse (P1-A):** Directly reused fold 2025 C0 predictions (`fold2025_C0.parquet`) and validation reference (`fold2025_valid_ref.parquet`) from `l5/e0/results/predictions/` after verifying bit-identical `(symbol, date)` alignment against `2025_H5_valid.parquet`.
- **Exact C0 hyperparameters:** Identical 4-point grid (`num_leaves ∈ {15, 63}`, `min_child_samples ∈ {200, 2000}`), `n_estimators=300`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=10.0`, `patience=30`, `n_jobs=6`, `deterministic=True`, `force_col_wise=True`, `random_state=20261128`, even-day training subsample capped at 1024 stocks/day. No post-hoc tuning.
- **Missing representation policy:** Alignment preserves every `(symbol, date)` row and leaves any missing representation as `NaN` for LightGBM (C0 median imputation applied strictly to the 74 L3 columns, never to the 128 L4 columns). On fold 2025, actual missing representation rows were **0** (train) / **0** (valid) for `pre_100` and **0** (train) / **0** (valid) for `random_frozen`.
- **Resource & data boundaries:** Zero test-year (`>= 2025-01-01`) or sealed holdout (`>= 2026-10-01`) reads; `POLARS_MAX_THREADS=3`; LightGBM threads = 6; peak process-tree RSS = **3.00 GiB** (≤ 5 GiB); `l5/p1` total output size = **16.6 MiB** (≤ 1 GiB).

## 4. Selected Hyperparameters & Training Summary (Fold 2025, Val 2024)

| Group | Features | Selected Params | Best Iter | Val IC (`ex_open_limit`) | Val IC (`all`) | Fit Time (s) |
|---|---:|---|---:|---:|---:|---:|
| **P1-A** | 74 | `leaves=63, min_child=200` | 177 | 0.10519 | 0.10560 | 41.3 |
| **P1-B** | 202 | `leaves=15, min_child=200` | 299 | 0.10603 | 0.10664 | 86.5 |
| **P1-C** | 128 | `leaves=15, min_child=2000` | 55 | 0.08816 | 0.08815 | 29.3 |
| **P1-D** | 202 | `leaves=63, min_child=200` | 107 | 0.10818 | 0.10835 | 83.3 |
