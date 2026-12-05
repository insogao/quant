# L5 Stage E0′ Report (CPU-Only Strong Baselines & Cheap Hypotheses)

- **Protocol:** `L5_ROUND1_SYNTHESIS.md` §3 (frozen pre-registration; CPU-only).
- **Folds & Validation:** folds `[2023, 2024, 2025]` validating on years `[2022, 2023, 2024]` (**672** pooled trading days; **zero** test-year or `>= 2026-10-01` holdout access).
- **Inference:** Daily paired Newey-West HAC (lags=6), two-sided Holm-Bonferroni across **4 comparisons × 2 measures = 8 tests**, TOST equivalence bound **|Δ| < 0.004**.

## 1. Main Results Table (Pooled 2022–2024 Validation)

| Group | Measure | Mean Daily IC | SE (HAC6) | Comparison | Δ IC | Paired HAC6 t | Holm p | TOST p (|Δ|<0.004) | 90% CI | TOST Conclusion |
|---|---|---:|---:|---|---:|---:|---:|---:|---|---|
| **C0** | `ex_open_limit` | 0.10479 | 0.00929 | — (baseline) | — | — | — | — | — | Baseline |
| **C0** | `all` | 0.10522 | 0.00926 | — (baseline) | — | — | — | — | — | Baseline |
| **C1** | `ex_open_limit` | 0.09928 | 0.00899 | `C1 - C0` | -0.00551 | -1.394 | 1.0000 | 0.6487 | [-0.01201, +0.00099] | Inconclusive |
| **C1** | `all` | 0.09937 | 0.00895 | `C1 - C0` | -0.00584 | -1.492 | 1.0000 | 0.6811 | [-0.01228, +0.00060] | Inconclusive |
| **C2** | `ex_open_limit` | 0.09844 | 0.00874 | `C2 - C1` | -0.00084 | -0.505 | 1.0000 | 0.0287 | [-0.00358, +0.00190] | Equivalent / no gain (|Δ|<0.004) |
| **C2** | `all` | 0.09851 | 0.00872 | `C2 - C1` | -0.00086 | -0.520 | 1.0000 | 0.0293 | [-0.00359, +0.00187] | Equivalent / no gain (|Δ|<0.004) |
| **C3** | `ex_open_limit` | 0.10126 | 0.00906 | `C3 - C1` | +0.00198 | +0.959 | 1.0000 | 0.1651 | [-0.00142, +0.00539] | Inconclusive |
| **C3** | `all` | 0.10136 | 0.00903 | `C3 - C1` | +0.00198 | +0.961 | 1.0000 | 0.1643 | [-0.00141, +0.00538] | Inconclusive |
| **C4** | `ex_open_limit` | 0.10333 | 0.00976 | `C4 - C1` | +0.00405 | +1.222 | 1.0000 | 0.5061 | [-0.00140, +0.00950] | Inconclusive |
| **C4** | `all` | 0.10339 | 0.00973 | `C4 - C1` | +0.00402 | +1.219 | 1.0000 | 0.5021 | [-0.00140, +0.00944] | Inconclusive |

### Per-Fold Breakdown (Mean Daily IC & Paired Δ)

| Group | Measure | Val 2022 (Fold 2023) | Val 2023 (Fold 2024) | Val 2024 (Fold 2025) | Pooled |
|---|---|---:|---:|---:|---:|
| C0 | `ex_open_limit` | 0.11055 | 0.09863 | 0.10519 | 0.10479 |
| C0 | `all` | 0.11111 | 0.09894 | 0.10560 | 0.10522 |
| C1 | `ex_open_limit` | 0.10757 | 0.08547 | 0.10480 | 0.09928 |
| C1 | `all` | 0.10775 | 0.08570 | 0.10467 | 0.09937 |
| C2 | `ex_open_limit` | 0.10735 | 0.08629 | 0.10168 | 0.09844 |
| C2 | `all` | 0.10749 | 0.08655 | 0.10149 | 0.09851 |
| C3 | `ex_open_limit` | 0.11084 | 0.08784 | 0.10510 | 0.10126 |
| C3 | `all` | 0.11097 | 0.08806 | 0.10504 | 0.10136 |
| C4 | `ex_open_limit` | 0.10719 | 0.09903 | 0.10377 | 0.10333 |
| C4 | `all` | 0.10734 | 0.09924 | 0.10359 | 0.10339 |
| NegCtrl | `ex_open_limit` | 0.00488 | 0.01256 | -0.00359 | 0.00462 |
| NegCtrl | `all` | 0.00493 | 0.01249 | -0.00452 | 0.00430 |

**Baseline decision (`C1 vs C0`):** **C1 (`L3_CS`) does NOT significantly outperform C0 on both measures after Holm adjustment; C0 remains the baseline unless architect overrides.**

---

## 2. E0′-A Audit (Exploratory / Post-Hoc — Fold 2025 / 2024 Validation Only)

> **EXPLORATORY (POST-HOC):** This audit is strictly post-hoc and excluded from hypothesis testing. Only fold 2025 (2024 validation, 224 days) has archived 1M L4 predictions available. Purpose: explain why 1M L4 has orthogonal IC ≈ 0.052 yet 0.5/0.5 blend gain is only +0.0012 (t = 0.14).

### Measure: `ex_open_limit` (days=224, rows=1,191,236)

- **Single models:** L3 IC = `0.10519` (HAC6 t=5.59), 1M L4 ensemble IC = `0.09863` (HAC6 t=4.40).
- **Orthogonal IC (`L4 | L3`):** `0.05195` (HAC6 t=2.84); residual-std-weighted orthogonal IC `E[sqrt(1 - rho_t^2) * orth_IC_t]` = `0.03304`.
- **Daily correlation `rho_t = corr(rank(L4), rank(L3))`:** mean=`0.6711`, std=`0.1339`, min=`-0.0275`, q10=`0.5006`, q25=`0.6340`, median=`0.6963`, q75=`0.7556`, q90=`0.7930`, max=`0.8395`.
- **Residual variance share `1 - rho_t^2`:** mean=`0.5317`, median=`0.5151`, q10=`0.3712`, q90=`0.7494`.
- **Daily corr(`rho_t`, `orth_IC_t`):** `+0.3083`.
- **Pre-registered 50/50 blend (`w=0.50`):** blend IC = `0.10661`, Δ vs L3 = `+0.00142` (HAC6 t=`+0.162`).
- **Post-hoc optimal blend upper bound (`w*=0.30`):** blend IC = `0.10789`, Δ vs L3 = `+0.00271` (HAC6 t=`+0.592`, p=`0.5537`).

| `rho_t` Quartile | `rho_t` Range | Days | Mean `rho_t` | Mean `1-rho_t^2` | L3 IC | L4 IC | Orth IC | Orth HAC6 t | `sqrt(1-rho^2)*Orth` | 50/50 Blend Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | [-0.028, 0.634] | 56 | 0.492 | 0.737 | 0.07427 | 0.01929 | -0.00445 | -0.12 | -0.00590 | -0.02552 |
| Q2 | [0.634, 0.696] | 56 | 0.671 | 0.549 | 0.06429 | 0.06909 | 0.04176 | +1.97 | 0.03069 | +0.00501 |
| Q3 | [0.696, 0.756] | 56 | 0.730 | 0.466 | 0.09989 | 0.10041 | 0.05315 | +2.13 | 0.03635 | +0.00509 |
| Q4 | [0.756, 0.839] | 56 | 0.790 | 0.375 | 0.18230 | 0.20572 | 0.11735 | +6.30 | 0.07103 | +0.02110 |

Blend weight sweep (exploratory, post-hoc):

| `w` (L4 weight) | Blend IC | Δ vs L3 | HAC6 t |
|---:|---:|---:|---:|
| 0.00 | 0.10519 | +0.00000 | +0.00 |
| 0.10 | 0.10669 | +0.00150 | +1.12 |
| 0.20 | 0.10758 | +0.00239 | +0.84 |
| 0.25 | 0.10782 | +0.00263 | +0.71 |
| 0.30 | 0.10789 | +0.00271 | +0.59 |
| 0.40 | 0.10753 | +0.00234 | +0.36 |
| 0.50 | 0.10661 | +0.00142 | +0.16 |
| 0.70 | 0.10389 | -0.00130 | -0.10 |
| 1.00 | 0.09863 | -0.00656 | -0.38 |

### Measure: `all` (days=224, rows=1,196,923)

- **Single models:** L3 IC = `0.10560` (HAC6 t=5.64), 1M L4 ensemble IC = `0.09869` (HAC6 t=4.40).
- **Orthogonal IC (`L4 | L3`):** `0.05168` (HAC6 t=2.82); residual-std-weighted orthogonal IC `E[sqrt(1 - rho_t^2) * orth_IC_t]` = `0.03274`.
- **Daily correlation `rho_t = corr(rank(L4), rank(L3))`:** mean=`0.6719`, std=`0.1334`, min=`-0.0270`, q10=`0.5017`, q25=`0.6341`, median=`0.6971`, q75=`0.7560`, q90=`0.7945`, max=`0.8406`.
- **Residual variance share `1 - rho_t^2`:** mean=`0.5309`, median=`0.5140`, q10=`0.3688`, q90=`0.7483`.
- **Daily corr(`rho_t`, `orth_IC_t`):** `+0.3159`.
- **Pre-registered 50/50 blend (`w=0.50`):** blend IC = `0.10681`, Δ vs L3 = `+0.00122` (HAC6 t=`+0.139`).
- **Post-hoc optimal blend upper bound (`w*=0.29`):** blend IC = `0.10818`, Δ vs L3 = `+0.00258` (HAC6 t=`+0.589`, p=`0.5560`).

| `rho_t` Quartile | `rho_t` Range | Days | Mean `rho_t` | Mean `1-rho_t^2` | L3 IC | L4 IC | Orth IC | Orth HAC6 t | `sqrt(1-rho^2)*Orth` | 50/50 Blend Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | [-0.027, 0.634] | 56 | 0.494 | 0.736 | 0.07440 | 0.01820 | -0.00629 | -0.17 | -0.00756 | -0.02611 |
| Q2 | [0.634, 0.697] | 56 | 0.672 | 0.548 | 0.06462 | 0.06950 | 0.04234 | +2.01 | 0.03111 | +0.00490 |
| Q3 | [0.697, 0.756] | 56 | 0.731 | 0.466 | 0.11191 | 0.11399 | 0.06159 | +2.95 | 0.04187 | +0.00676 |
| Q4 | [0.756, 0.841] | 56 | 0.791 | 0.374 | 0.17146 | 0.19307 | 0.10910 | +4.63 | 0.06553 | +0.01932 |

Blend weight sweep (exploratory, post-hoc):

| `w` (L4 weight) | Blend IC | Δ vs L3 | HAC6 t |
|---:|---:|---:|---:|
| 0.00 | 0.10560 | +0.00000 | +0.00 |
| 0.10 | 0.10706 | +0.00146 | +1.09 |
| 0.20 | 0.10791 | +0.00231 | +0.81 |
| 0.25 | 0.10812 | +0.00252 | +0.69 |
| 0.30 | 0.10818 | +0.00258 | +0.56 |
| 0.40 | 0.10777 | +0.00218 | +0.33 |
| 0.50 | 0.10681 | +0.00122 | +0.14 |
| 0.70 | 0.10402 | -0.00158 | -0.12 |
| 1.00 | 0.09869 | -0.00691 | -0.40 |

**Mechanistic takeaway (exploratory):** The paradox between `orth_IC ≈ +0.052` and near-zero 50/50 blend gain (`+0.0012`, `t=+0.14`) is driven by strong positive co-movement between `rho_t` and `orth_IC_t` (`r = +0.31`). On the lowest-`rho_t` quartile (Q1, mean `rho_t=0.49`, residual variance share `0.74` — days where L4 diverges most from L3), L4 collapses (`IC = 0.019`), `orth_IC = -0.004`, and 50/50 blending loses **`-0.0255`**. Conversely, the high `orth_IC` (`+0.117`, `t=+6.30`) is concentrated in Q4 (`rho_t=0.79`, residual variance share `0.38`) where L3 is already strong (`0.182`). Because orthogonal IC re-normalizes residuals to unit daily variance, it over-weights small-residual Q4 days while masking the Q1 drag; even the post-hoc optimal blend upper bound (`w*=0.29–0.30`) adds only `+0.00258`–`+0.00271` (`t=+0.59`, `< 0.005`).

---

## 3. Negative Control (Within-Day Shuffled Training Labels on C1)

Requirement (`L5_ROUND1_SYNTHESIS.md` §3): `|IC| < 2 * SE`.

| Measure | Mean Daily IC | SE (HAC6) | `|IC| / SE` | HAC6 t | Two-Sided p | Pass (`|IC| < 2SE`) |
|---|---:|---:|---:|---:|---:|---|
| `ex_open_limit` | +0.00462 | 0.00396 | 1.164 | +1.164 | 0.2443 | PASS |
| `all` | +0.00430 | 0.00396 | 1.085 | +1.085 | 0.2779 | PASS |

---

## 4. Deviations & Implementation Notes

1. **C1 (`L3_CS`) group-mean/residual feature subset (memory & redundancy control):** C1 computes daily cross-sectional ranks for **all 74** L3 features (`74` raw + `74` cs_rank), and computes market mean/residual, size-group mean/residual, and Shenwan L1 PIT industry mean/residual for the **22 base daily channels** (`20 CLASSIC + log_amount + rv`, adding `22 × 6 = 132` features, total **280 features**). Expanding group means & residuals to all 54 derived EMA/diff/z-score filters (`592` features) would have exceeded the 5 GB process-tree RAM limit (~4.1 GB free RAM on host).
2. **C2 (`k ∈ {5, 15}`) combined into one group:** Both pre-registered values `k=5` and `k=15` (6 features each = 12 features) are included simultaneously in C2 (`292` features). This avoids post-hoc selection between `k=5` and `k=15` and matches the pre-registered Holm family of **4 comparisons × 2 measures = 8 tests** literally.
3. **C2 early-2020 PCA warm-up window:** On trading days `t < 251` (2020, used only in fold training), PCA uses an expanding strictly causal window `[0, t]` once `t + 1 >= 60`; from `t >= 251` onward (all of 2021–2024, including 100% of validation days in 2022–2024), PCA uses the exact trailing 252-day correlation matrix.
4. **Pure-Python BIFF8 `.xls` parser:** `xlrd` is not installed in `D:\quant\.venv`. A stdlib-only OLE2/BIFF8 parser in `sw_pit.py` parsed `StockClassifyUse_stock.xls` with 0/74 mismatches against `sw_industry30.csv` and exact row/code counts (12,940 intervals, 5,942 codes). Note from `DATA_GAP_RESOLUTION.md`: `SwClass2021` mapped pre-2021 intervals to 2021 codes; 11,063 stock-days (0.192%) with no interval `start_date <= date` are kept as NULL (never backfilled).
5. **C3 convertible-bond edge aggregation & premium source:** Where an underlying stock has >1 active CB on day `t`, `cb_premium_pct`, `cb_ret1`, and `cb_ret5` are equal-weighted means across active trading CBs (`close > 0` and `volume > 0`). Conversion premium comes from `cb_quant_db/data/valuation_audit.parquet` (filtered strictly `<= 2024-12-31`).
6. **C4 time-decay normalization:** Training weights `0.5 ** ((max_train_date - date) / 365.25)` are mean-normalized to `1.0` so that LightGBM's `reg_lambda=10.0` effective Hessian scale remains identical to unweighted C1.
7. **Test-year boundary isolation:** `split_masks_train_valid` wraps `benchmark.split_masks` with a synthetic 1-row next-year boundary key (`max_valid_day_id + 1`) so zero rows from any test year (`>= fold_year` or `>= 2025-01-01`) are ever read from disk.

