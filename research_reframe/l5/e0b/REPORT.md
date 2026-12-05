# L5 Stage E0″ Report (CPU-Only Follow-Up Against C0 Baseline)

- **Protocol:** `L5_ROUND1_SYNTHESIS.md` §6 (frozen pre-registration; CPU-only).
- **Folds & Validation:** folds `[2023, 2024, 2025]` validating on years `[2022, 2023, 2024]` (**672** pooled trading days; **zero** test-year or `>= 2026-10-01` holdout access).
- **Inference:** Daily paired Newey-West HAC (lags=6), two-sided Holm-Bonferroni across **3 comparisons × 2 measures = 6 tests**, TOST equivalence bound **|Δ| < 0.004**.

## 1. Main Results Table (Pooled 2022–2024 Validation vs C0)

| Group | Measure | Mean Daily IC | SE (HAC6) | Comparison | Δ vs C0 | Paired HAC6 t | Holm p | TOST p (|Δ|<0.004) | 90% CI | TOST Conclusion |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| **C0** | `ex_open_limit` | 0.10479 | 0.00929 | — (baseline) | — | — | — | — | — | Baseline |
| **C0** | `all` | 0.10522 | 0.00926 | — (baseline) | — | — | — | — | — | Baseline |
| **D1** | `ex_open_limit` | 0.10427 | 0.00928 | `D1 - C0` | -0.00052 | -0.651 | 1.0000 | 0.0000 | [-0.00183, +0.00079] | Equivalent / no gain (|Δ|<0.004) |
| **D1** | `all` | 0.10459 | 0.00925 | `D1 - C0` | -0.00062 | -0.783 | 1.0000 | 0.0000 | [-0.00193, +0.00068] | Equivalent / no gain (|Δ|<0.004) |
| **D2** | `ex_open_limit` | 0.10556 | 0.01029 | `D2 - C0` | +0.00077 | +0.288 | 1.0000 | 0.1130 | [-0.00362, +0.00516] | Inconclusive |
| **D2** | `all` | 0.10583 | 0.01026 | `D2 - C0` | +0.00062 | +0.232 | 1.0000 | 0.1015 | [-0.00375, +0.00499] | Inconclusive |
| **D3** | `ex_open_limit` | 0.10420 | 0.00953 | `D3 - C0` | -0.00059 | -0.333 | 1.0000 | 0.0262 | [-0.00348, +0.00231] | Equivalent / no gain (|Δ|<0.004) |
| **D3** | `all` | 0.10463 | 0.00951 | `D3 - C0` | -0.00058 | -0.333 | 1.0000 | 0.0256 | [-0.00347, +0.00230] | Equivalent / no gain (|Δ|<0.004) |

### Per-Fold Breakdown (Mean Daily IC)

| Group | Measure | Val 2022 (Fold 2023) | Val 2023 (Fold 2024) | Val 2024 (Fold 2025) | Pooled |
|---|---|---:|---:|---:|---:|
| C0 | `ex_open_limit` | 0.11055 | 0.09863 | 0.10519 | 0.10479 |
| C0 | `all` | 0.11111 | 0.09894 | 0.10560 | 0.10522 |
| D1 | `ex_open_limit` | 0.11109 | 0.09880 | 0.10291 | 0.10427 |
| D1 | `all` | 0.11144 | 0.09906 | 0.10329 | 0.10459 |
| D2 | `ex_open_limit` | 0.11320 | 0.10430 | 0.09916 | 0.10556 |
| D2 | `all` | 0.11360 | 0.10468 | 0.09922 | 0.10583 |
| D3 | `ex_open_limit` | 0.11246 | 0.10463 | 0.09552 | 0.10420 |
| D3 | `all` | 0.11297 | 0.10496 | 0.09597 | 0.10463 |
| NegCtrl | `ex_open_limit` | 0.00481 | 0.00637 | -0.00051 | 0.00356 |
| NegCtrl | `all` | 0.00472 | 0.00639 | -0.00156 | 0.00318 |

### D3 Quarterly Diagnostic Breakdown (`D3 - C0`, Pooled Across 2022–2024)

| Measure | Quarter | Days | Δ IC (`D3 - C0`) | Paired HAC6 t |
|---|---|---:|---:|---:|
| `ex_open_limit` | Q1 | 157 | +0.00000 | +0.000 |
| `ex_open_limit` | Q2 | 177 | -0.00100 | -0.290 |
| `ex_open_limit` | Q3 | 193 | +0.00084 | +0.240 |
| `ex_open_limit` | Q4 | 145 | -0.00262 | -0.508 |
| `all` | Q1 | 157 | +0.00000 | +0.000 |
| `all` | Q2 | 177 | -0.00103 | -0.298 |
| `all` | Q3 | 193 | +0.00080 | +0.228 |
| `all` | Q4 | 145 | -0.00251 | -0.492 |

---

## 2. Negative Control (Within-Day Shuffled Training Labels on C0)

Requirement (`L5_ROUND1_SYNTHESIS.md` §3 & §6): `|IC| < 2 * SE` on both measures.

| Measure | Mean Daily IC | SE (HAC6) | `|IC| / SE` | HAC6 t | Two-Sided p | Pass (`|IC| < 2SE`) |
|---|---:|---:|---:|---:|---:|---|
| `ex_open_limit` | +0.00356 | 0.00291 | 1.220 | +1.220 | 0.2223 | PASS |
| `all` | +0.00318 | 0.00291 | 1.095 | +1.095 | 0.2736 | PASS |

---

## 3. Deviations & Implementation Notes

1. **D3 early-stopping method (preferred protocol):** Per the E0″ specification, D3 quarterly fits use **no** `eval_set` and **no** early stopping on the validation quarter or any later data. Instead, both the tree hyperparameters and the boosting round count (`n_estimators`) are fixed to the values selected by C0 on the same fold (fold 2023: `{'num_leaves': 15, 'min_child_samples': 200}`, `n_estimators=137`, fold 2024: `{'num_leaves': 15, 'min_child_samples': 200}`, `n_estimators=116`, fold 2025: `{'num_leaves': 63, 'min_child_samples': 200}`, `n_estimators=177`). Note that C0's fold-level hyperparameter & tree-count choice itself comes from the standard fold validation selection (matching C0, D1, and D2), while D3 adds zero per-quarter tuning or per-quarter early stopping.
2. **D3 quarter boundary & embargo convention:** Validation rows within each validation year (`2022`, `2023`, `2024`) are partitioned by calendar quarter (`Q1`–`Q4`). Quarter `q`'s retrain cutoff uses `q_start_day = min(day_id)` across all trading days of calendar quarter `q` in that validation year, requiring strictly `label_end < q_start_day - 6` (6-day embargo, matching `benchmark.split_masks`). Because Q1's `q_start_day` equals the first trading day of the validation year (before the 6-day start-of-year validation embargo), Q1's training sample is bitwise identical to C0's (max |D3 − C0| prediction difference in Q1: fold 2023: `0.00e+00`, fold 2024: `0.00e+00`, fold 2025: `0.00e+00`). In Q2–Q4, all earlier validation-year days whose `label_end` resolves strictly before `q_start_day - 6` (including the first 6 trading days of Q1 that were excluded from Q1's validation set by the fold-start embargo) enter the even-day, 1024-stocks/day training pool; training medians are recomputed strictly on each quarter's own training rows.
3. **Negative control base feature set:** In E0′, the negative control shuffled training labels on `C1` (280 features, the E0′ reference group). Because E0″ takes `C0` (74 features) as the baseline for `D1`–`D3`, the E0″ negative control shuffles training labels strictly within each trading day on `C0` (`seed = SEED + fold_year * 100 + 99`).
4. **C0 baseline reuse & alignment verification:** `C0` predictions and fold metadata are reused verbatim from E0′ (`l5/e0/results/predictions/fold{2023,2024,2025}_C0.*`) after asserting exact row-by-row equality of validation keys (`symbol`, `date`, `day_id`), truth (`hold_resid5`), `ex_open_limit` mask, and training/validation row counts.
5. **D1 CB daily edge & D2 time-decay normalization:** `D1` reuses the exact 4 strictly causal CB daily edge features from E0′ `C3` (`cb_exists`, `cb_premium_pct`, `cb_excess_ret1`, `cb_excess_ret5`, strictly `<= 2024-12-31`). `D2` uses the exact mean-normalized exponential time-decay weighting from E0′ `C4` (`half_life_days=365.25`, `mean(w)=1.0`).
6. **Resource & boundary compliance:** Peak process RSS was `3.039 GiB` (limit ≤ 5 GiB); `POLARS_MAX_THREADS=3`, LightGBM `n_jobs=6`; zero rows dated `>= 2025-01-01` or `>= 2026-10-01` were read.

