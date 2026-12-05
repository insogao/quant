# L7 Module X v1.2 — Stage 1 Report (Dynamic Co-Movement Graph LightGBM)

- **Design spec:** `D:\quant\research_reframe\l7_design\L7_X_SYNTHESIS_v1.2.md` (Stage 1 only; zero Stage 2 neural work; **third attempt at `I012`**; `trial_family = "l7_x_v12_stage1"`).
- **Protocol & Gate:** Identical to `l6/a0/run_a0.py` (C1_POS = 74 median-imputed L3 + 15 native-NaN POS, 4-point LightGBM grid, folds `2023/2024/2025` validating `2022/2023/2024`, even-day subsampling CAP=1024, HAC6, TOST `±0.004`). **C1_POS Gate: PASSED** (reproduced `ex_open_limit` IC = `0.11179` vs reference `0.11179`, `|diff| = 0.00e+00`, max fold prediction diff = `0.00e+00`).
- **Discipline:** Strictly `date <= 2024-12-31` (zero reads `>= 2025-01-01` or `>= 2026-10-01`, asserted), no interpolation, CPU only, peak RSS `3.979 GiB` (`<= 5.0 GiB`), elapsed `1276.1s`.

## 1. Net Backtest Returns (`decision_v3.py`: V0 & V4)

Canonical P0-1 tick-adjusted net backtests (`N=50`, `1,000,000 RMB` initial capital, 100/200-share lots, 5 RMB min commission, opening-limit buy block, one-price lower-limit sell retry, `e_t ≡ 1.0`). **V0** = `H=5, 2N=100` buffer; **V4** = `H=10, 2N=100` buffer (Module E validation-selected). `ex-BSE` removes all `.XBSE` / BSE codes from the portfolio universe before ledger execution (asserted `0` BSE trades); `ex-2024-09..11` excludes `2024-09-01..2024-11-30` from daily return compounding.

### 1.1 Variant V0 (H=5, 2N buffer) — Net Returns

| Model | Period | Full Net Ann | Full MDD | Full Sharpe | ex-BSE Net Ann | ex-BSE MDD | ex-BSE Sharpe | ex-24-09..11 Net Ann | ex-24-09..11 MDD | ex-24-09..11 Sharpe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1_POS** | **ALL 2022-2024** | **+25.00%** | -37.29% | **0.843** | **+7.23%** | -36.83% | **0.387** | **-7.58%** | -37.29% | **-0.150** |
| C1_POS | 2022 | -4.16% | -31.48% | -0.031 | -2.26% | -31.09% | 0.046 | -4.16% | -31.48% | -0.031 |
| C1_POS | 2023 | +0.06% | -15.05% | 0.071 | +1.17% | -14.50% | 0.153 | +0.06% | -15.05% | 0.071 |
| C1_POS | 2024 | +102.34% | -35.62% | 1.694 | +24.41% | -34.78% | 0.746 | -20.55% | -35.62% | -0.374 |
| **C1_POS + GRAPH_CS(k=20)** | **ALL 2022-2024** | **+18.77%** | -39.94% | **0.692** | **+4.33%** | -41.14% | **0.292** | **-9.12%** | -39.94% | **-0.197** |
| C1_POS + GRAPH_CS(k=20) | 2022 | -8.90% | -32.74% | -0.239 | -7.30% | -32.31% | -0.166 | -8.90% | -32.74% | -0.239 |
| C1_POS + GRAPH_CS(k=20) | 2023 | +3.95% | -14.68% | 0.354 | +2.99% | -14.27% | 0.285 | +3.95% | -14.68% | 0.354 |
| C1_POS + GRAPH_CS(k=20) | 2024 | +75.74% | -38.18% | 1.413 | +18.59% | -37.93% | 0.621 | -24.09% | -38.18% | -0.436 |
| **C1_POS + PLACEBO(k=20)** | **ALL 2022-2024** | **+14.16%** | -40.63% | **0.578** | **+0.17%** | -40.49% | **0.146** | **-13.14%** | -40.63% | **-0.392** |
| C1_POS + PLACEBO(k=20) | 2022 | -6.72% | -30.36% | -0.148 | -3.73% | -30.08% | -0.023 | -6.72% | -30.36% | -0.148 |
| C1_POS + PLACEBO(k=20) | 2023 | -5.24% | -20.11% | -0.330 | -5.39% | -19.85% | -0.338 | -5.24% | -20.11% | -0.330 |
| C1_POS + PLACEBO(k=20) | 2024 | +67.50% | -34.51% | 1.348 | +10.23% | -33.57% | 0.445 | -29.30% | -34.51% | -0.694 |

### 1.2 Variant V4 (H=10, 2N buffer) — Net Returns

| Model | Period | Full Net Ann | Full MDD | Full Sharpe | ex-BSE Net Ann | ex-BSE MDD | ex-BSE Sharpe | ex-24-09..11 Net Ann | ex-24-09..11 MDD | ex-24-09..11 Sharpe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1_POS** | **ALL 2022-2024** | **+27.70%** | -39.02% | **0.941** | **+10.61%** | -40.16% | **0.495** | **-1.45%** | -39.02% | **0.080** |
| C1_POS | 2022 | +18.48% | -26.79% | 0.798 | +20.56% | -26.70% | 0.861 | +18.48% | -26.79% | 0.798 |
| C1_POS | 2023 | -0.85% | -15.82% | 0.006 | -1.04% | -15.91% | -0.009 | -0.85% | -15.82% | 0.006 |
| C1_POS | 2024 | +76.92% | -36.94% | 1.480 | +13.68% | -37.55% | 0.519 | -22.80% | -36.94% | -0.474 |
| **C1_POS + GRAPH_CS(k=20)** | **ALL 2022-2024** | **+21.37%** | -39.78% | **0.767** | **+10.76%** | -38.96% | **0.496** | **-6.69%** | -39.78% | **-0.115** |
| C1_POS + GRAPH_CS(k=20) | 2022 | +9.54% | -26.23% | 0.497 | +15.81% | -26.46% | 0.719 | +9.54% | -26.23% | 0.497 |
| C1_POS + GRAPH_CS(k=20) | 2023 | +3.44% | -12.55% | 0.314 | +4.63% | -11.89% | 0.396 | +3.44% | -12.55% | 0.314 |
| C1_POS + GRAPH_CS(k=20) | 2024 | +57.37% | -38.09% | 1.191 | +12.27% | -37.78% | 0.485 | -33.66% | -38.09% | -0.793 |
| **C1_POS + PLACEBO(k=20)** | **ALL 2022-2024** | **+14.56%** | -40.76% | **0.601** | **+3.56%** | -40.45% | **0.265** | **-10.23%** | -40.76% | **-0.288** |
| C1_POS + PLACEBO(k=20) | 2022 | +12.08% | -24.89% | 0.595 | +12.76% | -26.30% | 0.617 | +12.08% | -24.89% | 0.595 |
| C1_POS + PLACEBO(k=20) | 2023 | -7.31% | -20.61% | -0.481 | -6.95% | -20.77% | -0.442 | -7.31% | -20.61% | -0.481 |
| C1_POS + PLACEBO(k=20) | 2024 | +44.65% | -34.46% | 1.054 | +6.07% | -34.04% | 0.346 | -35.26% | -34.46% | -0.971 |

### 1.3 Backtest Deltas vs `C1_POS` (ALL 2022-2024) & BSE Trade Audit

| Variant | Model | Full ΔNet Ann (pp) | Full ΔSharpe | ex-BSE ΔNet Ann (pp) | ex-BSE ΔSharpe | ex-24-09..11 ΔNet Ann (pp) | ex-24-09..11 ΔSharpe | Full BSE Orders | ex-BSE BSE Orders | Full Ann. TO |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | C1_POS | +0.00 | +0.000 | +0.00 | +0.000 | +0.00 | +0.000 | 750 | 0 | 31.88x |
| V0 | C1_POS + GRAPH_CS(k=20) | -6.23 | -0.151 | -2.90 | -0.096 | -1.54 | -0.048 | 870 | 0 | 33.25x |
| V0 | C1_POS + PLACEBO(k=20) | -10.84 | -0.265 | -7.06 | -0.241 | -5.56 | -0.242 | 892 | 0 | 31.32x |
| V4 | C1_POS | +0.00 | +0.000 | +0.00 | +0.000 | +0.00 | +0.000 | 416 | 0 | 18.30x |
| V4 | C1_POS + GRAPH_CS(k=20) | -6.33 | -0.174 | +0.15 | +0.001 | -5.24 | -0.195 | 507 | 0 | 18.74x |
| V4 | C1_POS + PLACEBO(k=20) | -13.14 | -0.340 | -7.06 | -0.230 | -8.79 | -0.368 | 489 | 0 | 17.95x |

## 2. Frozen Primary Test & L7 Combined Holm Family (`m = 3`)

- **Frozen primary:** `(C1_POS + GRAPH_CS(k=20, all speeds)) - C1_POS` on `ex_open_limit` (`full`).
- **L7 Holm family (`m = 3`):** Module T raw `p = 0.9863` (null), Module P raw `p = 0.6041` (null), Module X primary (this test; needs `p_raw < 0.01667` for `p_holm < 0.05`). TOST equivalence bound = `±0.004`.

| Measure | Lens | Days | C1_POS IC | Primary IC | ΔIC | HAC6 SE | HAC6 t | Raw p | L7 Holm p (m=3) | TOST p | 90% CI | Conclusion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **ex_open_limit** | **Full** | 672 | 0.11179 | 0.11141 | **-0.00038** | 0.00111 | **-0.343** | **0.7313** | **1.0000** | 0.0005 | [-0.00220, +0.00144] | **Equivalent / no gain (|Δ|<0.004)** |
| ex_open_limit | ex-BSE | 672 | 0.11055 | 0.11038 | -0.00016 | 0.00116 | -0.142 | 0.8872 | 1.0000 | 0.0005 | [-0.00207, +0.00174] | Equivalent / no gain (|Δ|<0.004) |
| ex_open_limit | ex-2024-09..11 | 614 | 0.11282 | 0.11176 | -0.00106 | 0.00112 | -0.947 | 0.3434 | 1.0000 | 0.0043 | [-0.00290, +0.00078] | Equivalent / no gain (|Δ|<0.004) |
| all | Full | 672 | 0.11217 | 0.11177 | -0.00040 | 0.00110 | -0.366 | 0.7140 | 1.0000 | 0.0005 | [-0.00221, +0.00140] | Equivalent / no gain (|Δ|<0.004) |
| all | ex-BSE | 672 | 0.11097 | 0.11079 | -0.00018 | 0.00114 | -0.160 | 0.8727 | 1.0000 | 0.0004 | [-0.00207, +0.00170] | Equivalent / no gain (|Δ|<0.004) |
| all | ex-2024-09..11 | 614 | 0.11326 | 0.11223 | -0.00102 | 0.00112 | -0.915 | 0.3603 | 1.0000 | 0.0039 | [-0.00287, +0.00082] | Equivalent / no gain (|Δ|<0.004) |

### 2.1 Primary Per-Year Breakdown (`ex_open_limit`)

| Year | Full ΔIC (t) | ex-BSE ΔIC (t) | ex-2024-09..11 ΔIC (t) |
|---|---:|---:|---:|
| 2022 | +0.00014 (+0.12) | -0.00005 (-0.04) | +0.00014 (+0.12) |
| 2023 | -0.00091 (-0.60) | -0.00068 (-0.45) | -0.00091 (-0.60) |
| 2024 | -0.00037 (-0.14) | +0.00024 (+0.08) | -0.00288 (-0.91) |

## 3. `k × Speed` Parameter Surface (`ex_open_limit`, All Arms vs `C1_POS`)

Full pre-declared `k ∈ {10, 20, 40}` × `W ∈ {5, 20, 60, All W}` grid (descriptive surface around frozen primary cell `k=20, All W`). `New Gain %` is the 3-fold mean LightGBM gain share absorbed by the added graph features.

| Arm | k | Speed | Full IC | Full ΔIC (t, p) | ex-BSE ΔIC (t, p) | ex-24-09..11 ΔIC (t, p) | TOST p (Full) | New Gain % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| C1_POS + GRAPH_CS(k=10, W=5) | 10 | W=5 | 0.11174 | -0.00005 (-0.07, p=0.943) | +0.00003 (+0.05, p=0.963) | -0.00017 (-0.25, p=0.803) | 0.0000 | 2.91% |
| C1_POS + GRAPH_CS(k=10, W=20) | 10 | W=20 | 0.11169 | -0.00009 (-0.10, p=0.920) | +0.00029 (+0.31, p=0.757) | -0.00009 (-0.10, p=0.921) | 0.0000 | 3.51% |
| C1_POS + GRAPH_CS(k=10, W=60) | 10 | W=60 | 0.11308 | +0.00129 (+1.55, p=0.121) | +0.00141 (+1.61, p=0.107) | +0.00140 (+1.72, p=0.086) | 0.0006 | 3.40% |
| C1_POS + GRAPH_CS(k=10) | 10 | All (5,20,60) | 0.11223 | +0.00045 (+0.43, p=0.669) | +0.00055 (+0.53, p=0.599) | +0.00065 (+0.64, p=0.525) | 0.0003 | 6.78% |
| C1_POS + GRAPH_CS(k=20, W=5) | 20 | W=5 | 0.11132 | -0.00047 (-0.57, p=0.568) | -0.00042 (-0.48, p=0.630) | -0.00055 (-0.64, p=0.521) | 0.0000 | 3.46% |
| C1_POS + GRAPH_CS(k=20, W=20) | 20 | W=20 | 0.11173 | -0.00006 (-0.06, p=0.952) | +0.00032 (+0.32, p=0.747) | +0.00005 (+0.05, p=0.959) | 0.0000 | 3.36% |
| C1_POS + GRAPH_CS(k=20, W=60) | 20 | W=60 | 0.11217 | +0.00038 (+0.44, p=0.659) | +0.00076 (+0.85, p=0.398) | +0.00064 (+0.78, p=0.435) | 0.0000 | 3.44% |
| **C1_POS + GRAPH_CS(k=20)** | 20 | All (5,20,60) | 0.11141 | **-0.00038 (-0.34, p=0.731)** | -0.00016 (-0.14, p=0.887) | -0.00106 (-0.95, p=0.343) | 0.0005 | 8.05% |
| C1_POS + GRAPH_CS(k=40, W=5) | 40 | W=5 | 0.11160 | -0.00019 (-0.20, p=0.843) | +0.00005 (+0.05, p=0.958) | +0.00001 (+0.01, p=0.993) | 0.0000 | 3.46% |
| C1_POS + GRAPH_CS(k=40, W=20) | 40 | W=20 | 0.11241 | +0.00062 (+0.56, p=0.575) | +0.00114 (+1.00, p=0.316) | +0.00037 (+0.32, p=0.746) | 0.0011 | 4.29% |
| C1_POS + GRAPH_CS(k=40, W=60) | 40 | W=60 | 0.11184 | +0.00005 (+0.06, p=0.949) | +0.00018 (+0.20, p=0.845) | +0.00013 (+0.15, p=0.877) | 0.0000 | 3.89% |
| C1_POS + GRAPH_CS(k=40) | 40 | All (5,20,60) | 0.11144 | -0.00034 (-0.28, p=0.779) | +0.00003 (+0.03, p=0.979) | -0.00064 (-0.49, p=0.625) | 0.0015 | 8.33% |

### 3.1 Primary Arm (`k=20`, All Speeds) Per-Feature Gain Share (3-Fold Mean)

| Feature | Mean Gain Share (%) |
|---|---:|
| `graph_k20_w60_ret5` | 1.425% |
| `graph_k20_w5_ret5` | 1.275% |
| `graph_k20_w20_pos250` | 1.169% |
| `graph_k20_w60_pos250` | 1.000% |
| `graph_k20_w20_ret5` | 0.883% |
| `graph_k20_w5_pos250` | 0.850% |
| `graph_k20_w60_ret1` | 0.626% |
| `graph_k20_w20_ret1` | 0.450% |
| `graph_k20_w5_ret1` | 0.370% |

## 4. Placebo Graph Attribution Control (`PLACEBO(k=20)`)

`PLACEBO(k=20)` draws `k = 20` random non-self neighbours per stock within the same `(PIT SW-L1 × size_group)` cell (recomputed daily with fixed seeds across 3 independent slots = 9 features, matching `GRAPH_CS(k=20)` dimensionality and pipeline identically).

| Comparison | Measure | Full ΔIC (t, p) | ex-BSE ΔIC (t, p) | ex-24-09..11 ΔIC (t, p) | TOST p (Full) |
|---|---|---:|---:|---:|---:|
| `(C1_POS + PLACEBO(k=20)) - C1_POS` | ex_open_limit | +0.00019 (+0.27, p=0.7873) | +0.00048 (+0.66, p=0.5089) | +0.00002 (+0.04, p=0.9687) | 0.0000 |
| `(C1_POS + PLACEBO(k=20)) - C1_POS` | all | +0.00017 (+0.25, p=0.7999) | +0.00044 (+0.65, p=0.5180) | +0.00007 (+0.11, p=0.9133) | 0.0000 |
| `(C1_POS + GRAPH_CS(k=20)) - (C1_POS + PLACEBO(k=20))` | ex_open_limit | -0.00057 (-0.48, p=0.6280) | -0.00064 (-0.53, p=0.5958) | -0.00108 (-0.88, p=0.3785) | 0.0017 |
| `(C1_POS + GRAPH_CS(k=20)) - (C1_POS + PLACEBO(k=20))` | all | -0.00057 (-0.49, p=0.6248) | -0.00063 (-0.52, p=0.6035) | -0.00109 (-0.89, p=0.3738) | 0.0016 |

- 3-fold mean new-feature gain share: `PLACEBO(k=20)` = `4.16%` vs `GRAPH_CS(k=20)` = `8.05%`.

## 5. Nested SW-L1 Industry Control (`IND_CS`)

`IND_CS` computes the exact leave-one-out PIT SW-L1 industry analogues of `(ret1, ret5, POS_250)`, residualised per day on own features and cross-sectionally ranked.

| Comparison | Measure | Full ΔIC (t, p) | ex-BSE ΔIC (t, p) | ex-24-09..11 ΔIC (t, p) | TOST p (Full) |
|---|---|---:|---:|---:|---:|
| `(C1_POS + IND_CS) - C1_POS` | ex_open_limit | -0.00179 (-1.18, p=0.2389) | -0.00174 (-1.12, p=0.2636) | -0.00206 (-1.27, p=0.2032) | 0.0731 |
| `(C1_POS + IND_CS) - C1_POS` | all | -0.00184 (-1.22, p=0.2221) | -0.00181 (-1.17, p=0.2435) | -0.00203 (-1.26, p=0.2072) | 0.0763 |
| `(C1_POS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)` | ex_open_limit | +0.00141 (+0.86, p=0.3912) | +0.00158 (+0.92, p=0.3593) | +0.00100 (+0.58, p=0.5620) | 0.0577 |
| `(C1_POS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)` | all | +0.00144 (+0.88, p=0.3810) | +0.00162 (+0.94, p=0.3470) | +0.00101 (+0.59, p=0.5580) | 0.0597 |
| `(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)` | ex_open_limit | -0.00065 (-0.63, p=0.5278) | -0.00064 (-0.61, p=0.5398) | -0.00039 (-0.35, p=0.7240) | 0.0006 |
| `(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)` | all | -0.00060 (-0.58, p=0.5635) | -0.00058 (-0.56, p=0.5765) | -0.00036 (-0.33, p=0.7448) | 0.0005 |
| `(C1_POS + IND_CS + GRAPH_CS(k=20)) - C1_POS` | ex_open_limit | -0.00244 (-1.36, p=0.1752) | -0.00238 (-1.29, p=0.1979) | -0.00245 (-1.28, p=0.1992) | 0.1942 |
| `(C1_POS + IND_CS + GRAPH_CS(k=20)) - C1_POS` | all | -0.00244 (-1.36, p=0.1729) | -0.00239 (-1.30, p=0.1930) | -0.00239 (-1.26, p=0.2086) | 0.1917 |

- 3-fold mean new-feature gain share: `IND_CS` = `5.80%`, `IND_CS + GRAPH_CS(k=20)` = `10.52%`.

## 6. Graph Structure, Feature Hygiene & Correlations with Own Features

- **Warm-up:** `2018-10-08..2019-12-31` (`304` trading days from `daily_ext_2011_2019.parquet`) seamlessly concatenated ahead of `2020-01-02..2024-12-31` (`1212` days).
- **`W = 5` formula:** `uncentered cosine co-move score: sum(r_i*r_j)/sqrt(sum(r_i^2)*sum(r_j^2)) over common valid days in [t-5,t-1], |O_ij|>=4`.
- **`W ∈ {20, 60}` formula:** `overlap-aware pairwise Pearson correlation over common valid days in [t-W,t-1], |O_ij|>=ceil(0.67*W)`.
- **`POS_250` formula:** `equal-weight mean of within-day mid-ranks of (pos_range_250, pos_high_250, pos_ma_250) warmed up from 2018-2019`.

### 6.1 Graph Topology Diagnostics (Validation Days 2022–2024, `k = 20`)

| Graph | Valid Edge % | Same SW-L1 % | Same Size Group % | In-Deg p90 | In-Deg p99 | In-Deg Max | Zero In-Deg % | Med Top-1 Score | Med Top-k Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Real Graph W=5, k=20 | 99.73% | 12.2% | 38.2% | 26.1 | 31.9 | 65.4 | 0.27% | 0.989 | 0.939 |
| Real Graph W=20, k=20 | 99.50% | 25.1% | 44.9% | 36.3 | 59.9 | 101.8 | 0.53% | 0.816 | 0.672 |
| Real Graph W=60, k=20 | 98.92% | 36.2% | 49.2% | 40.4 | 82.3 | 154.2 | 1.36% | 0.656 | 0.495 |
| Placebo (SW-L1×Size), k=20 | 100.00% | 100.0% | 98.1% | 25.0 | 29.5 | 36.0 | 0.07% | NaN | NaN |

### 6.2 Feature Correlations with Own Features & SW-L1 Means (Validation Days 2022–2024, `k = 20`)

Mean daily cross-sectional Pearson correlation BEFORE residualisation (raw neighbour mean) vs AFTER per-day OLS residualisation on own features & leave-one-out SW-L1 mean + cross-sectional ranking (`GRAPH_CS`):

| Speed | Signal | Raw `corr(nb, own)` | Raw `corr(nb, SW-L1)` | `GRAPH_CS corr(feat, own)` | `GRAPH_CS corr(feat, SW-L1)` |
|---|---|---:|---:|---:|---:|
| W=5 | `ret1` | +0.2285 | +0.2418 | +0.0006 | -0.0006 |
| W=5 | `ret5` | +0.7313 | +0.3465 | +0.1157 | -0.0037 |
| W=5 | `pos250` | +0.3698 | +0.2377 | +0.0129 | +0.0095 |
| W=20 | `ret1` | +0.3734 | +0.4207 | +0.0017 | +0.0007 |
| W=20 | `ret5` | +0.7226 | +0.3790 | +0.0252 | +0.0013 |
| W=20 | `pos250` | +0.5091 | +0.3608 | +0.0071 | +0.0113 |
| W=60 | `ret1` | +0.4467 | +0.5049 | +0.0049 | +0.0046 |
| W=60 | `ret5` | +0.7132 | +0.4491 | -0.0127 | +0.0007 |
| W=60 | `pos250` | +0.6029 | +0.4231 | +0.0075 | +0.0164 |

### 6.3 Feature NaN Rates (Primary `k=20`, `IND_CS`, `PLACEBO`, Mean Across Folds)

| Feature | Mean Train NaN % | Mean Valid NaN % |
|---|---:|---:|
| `graph_k20_w5_ret1` | 0.78% | 0.30% |
| `graph_k20_w20_ret1` | 1.23% | 0.55% |
| `graph_k20_w60_ret1` | 2.27% | 1.16% |
| `graph_k20_w60_pos250` | 8.29% | 5.66% |
| `ind_cs_ret1` | 0.69% | 0.25% |
| `placebo_k20_w60_ret1` | 0.69% | 0.25% |

## 7. Verdict

**VERDICT: NULL — EQUIVALENT TO C1_POS WITHIN ±0.004 (L7 Holm m=3 fails to reject; TOST establishes equivalence; all 3 L7 primary modules {T, P, X} are null; third attempt at I012 closed at tabular Stage 1)**

- **Frozen Primary (Holm m=3):** `(C1_POS + GRAPH_CS(k=20)) - C1_POS` on `ex_open_limit` (full) gives `ΔIC = -0.00038` (`SE = 0.00111`, `HAC6 t = -0.343`, `raw p = 0.7313`, **`L7 Holm m=3 p = 1.0000`**, `TOST p = 0.0005` -> **Equivalent / no gain (|Δ|<0.004)**).
- **Robustness lenses (`ex_open_limit`):** `ex-BSE` gives `ΔIC = -0.00016` (`t = -0.142`, `p = 0.8872`); `ex-2024-09..11` gives `ΔIC = -0.00106` (`t = -0.947`, `p = 0.3434`).
- **Parameter surface (`k × speed`, 12 cells):** `5/12` positive (`0/12` with unadjusted `p < 0.05`).
- **Placebo attribution:** `PLACEBO(k=20) - C1_POS` = `+0.00019` (`t = +0.270`, `p = 0.7873`); `GRAPH_CS(k=20) - PLACEBO(k=20)` = `-0.00057` (`t = -0.485`, `p = 0.6280`).
- **SW-L1 industry control:** `GRAPH_CS(k=20) - IND_CS` = `+0.00141` (`t = +0.857`, `p = 0.3912`); nested `(C1_POS + IND_CS + GRAPH_CS(k=20)) - (C1_POS + IND_CS)` = `-0.00065` (`t = -0.631`, `p = 0.5278`).
- **Unit tests (`pytest`):** `D:\quant\research_reframe\l7\x\v12\test_v12_stage1.py` (7/7 passed: strict causality across `[t-W, t-1]` for `W ∈ {5, 20, 60}`, exact overlap-aware cosine & Pearson math, halt exclusion, placebo `(SW-L1 × size_group)` stratification & NULL hygiene & daily recomputation, per-day OLS orthogonality & mid-ranking, date boundary guards, BSE filter, Holm `m=3`).
- **Attempt logging:** Every fit and governance registration appended to `D:\quant\research_reframe\research_log\attempts.jsonl` with `trial_family="l7_x_v12_stage1"`, `note="third attempt at I012"`, `test_access=false`, `holdout_access=false`.
