# L7 CONF Report (`I042` — C1 Uncertainty Head & C2 IC Predictability)

- **Combined Verdict:** **`C1_STEP0_FAIL_STOP_NO_QUANTILE__C2_C2_STAGE1_FAIL`**
  - **C1 Uncertainty Head (Step 0):** **`STEP0_FAIL_STOP_NO_QUANTILE`** (`0/3` step-0 measures pass T1 or beat the best risk-penalty control -> **quantile models NOT trained** per synthesis gate).
  - **C2 IC Predictability:** **`C2_STAGE1_FAIL`** (Stage-1 `2014–2021` OOS `R²_OOS = +0.0069`, Clark–West `HAC20 t = +1.64`, `p_one = 0.0510`, `p_Holm = 0.1019`; Stage-2 `C1_POS` frozen Spearman `ρ = +0.1330`, `corr(pred_IC, bdyn I1) = +0.363`).
- **Governance & Selection Channel Disclosure:**
  - **`2022–2024` is already spent -> all 2022–2024 results are strictly descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load; CPU-only (`6` threads/workers); fixed **242-day / calendar-time / actual-year** annualisation (`common/report.py`).
  - **7th Selection Channel declared:** C2's market-state features were previously examined in `l7/t` and `l7/bdyn` on 2016–2024 (including 2022–2024).
  - **Data limitations stated:** (1) `amount20` (`size_proxy`) is used in C1 residualisation because no true historical market cap exists locally (never duplicated with `size_proxy`); (2) C2 Stage-1 (`2011–2019`) `daily_ext` lacks PIT ST flags and early years lack BSE.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/conf/PREREG.md) (`sha256`: `f8218b84ae993cf54fc104664d8e6888eeb24586a32afb2e01423acc87054428`).

## 1. Opening Returns Table (Fixed 242-Day / Actual-Year, Three Lenses + Per Year)

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary B (100/0)** | Full | 720 | +24.45% | +24.49% | +21.87% | +10.04 | 0.99 | -26.88% | +0.91 | 1.108 | 3.48x |
| **Primary B (100/0)** | ex-BSE | 720 | +19.48% | +19.51% | +17.79% | +8.30 | 0.94 | -27.66% | +0.70 | 0.941 | 3.22x |
| **Primary B (100/0)** | ex-2024-09..11 | 662 | +7.14% | +6.56% | +6.90% | +3.64 | 0.78 | -26.88% | +0.27 | 0.452 | 3.34x |
| **Primary B (100/0)** | 2022 | 236 | +21.03% | (actual yr) | +19.57% | +8.90 | 0.81 | -14.01% | +1.50 | 1.087 | 4.27x |
| **Primary B (100/0)** | 2023 | 242 | +15.73% | (actual yr) | +14.61% | +6.30 | 0.26 | -8.05% | +1.95 | 1.364 | 2.60x |
| **Primary B (100/0)** | 2024 | 242 | +36.87% | (actual yr) | +31.39% | +14.88 | 1.91 | -26.88% | +1.37 | 1.185 | 3.59x |
| **C1 Best Risk-Penalty (RiskPen_vol20_lam0.5)** | Full | 720 | +13.39% | +13.42% | +12.57% | +5.67 | 0.48 | -14.21% | +0.94 | 0.903 | 1.29x |
| **C1 Best Risk-Penalty (RiskPen_vol20_lam0.5)** | ex-BSE | 720 | +13.57% | +13.59% | +12.72% | +5.75 | 0.49 | -14.13% | +0.96 | 0.906 | 1.25x |
| **C1 Best Risk-Penalty (RiskPen_vol20_lam0.5)** | ex-2024-09..11 | 662 | +7.68% | +7.06% | +7.40% | +3.46 | 0.40 | -14.21% | +0.54 | 0.604 | 1.32x |
| **C1 Best Risk-Penalty (RiskPen_vol20_lam0.5)** | 2022 | 236 | +4.23% | (actual yr) | +4.25% | +2.30 | 0.54 | -10.42% | +0.41 | 0.345 | 2.08x |
| **C1 Best Risk-Penalty (RiskPen_vol20_lam0.5)** | 2023 | 242 | +18.08% | (actual yr) | +16.62% | +7.04 | 0.17 | -6.49% | +2.79 | 1.858 | 0.94x |
| **C1 Best Risk-Penalty (RiskPen_vol20_lam0.5)** | 2024 | 242 | +18.09% | (actual yr) | +16.63% | +7.60 | 0.72 | -14.21% | +1.27 | 0.982 | 0.87x |
| **C1 Width (c) |Res| λ=1** | Full | 720 | +8.85% | +8.86% | +8.48% | +4.51 | 1.00 | -29.53% | +0.30 | 0.495 | 2.90x |
| **C1 Width (c) |Res| λ=1** | ex-BSE | 720 | +9.88% | +9.89% | +9.42% | +4.90 | 1.00 | -29.58% | +0.33 | 0.539 | 2.90x |
| **C1 Width (c) |Res| λ=1** | ex-2024-09..11 | 662 | -0.50% | -0.46% | -0.50% | +0.65 | 0.85 | -29.53% | -0.02 | 0.077 | 2.88x |
| **C1 Width (c) |Res| λ=1** | 2022 | 236 | +2.50% | (actual yr) | +2.53% | +1.86 | 0.81 | -17.45% | +0.14 | 0.227 | 3.44x |
| **C1 Width (c) |Res| λ=1** | 2023 | 242 | +20.28% | (actual yr) | +18.46% | +7.90 | 0.27 | -8.13% | +2.49 | 1.668 | 2.52x |
| **C1 Width (c) |Res| λ=1** | 2024 | 242 | +4.38% | (actual yr) | +4.29% | +3.70 | 1.93 | -29.26% | +0.15 | 0.293 | 2.76x |
| **C1 Width (b) SeedStd λ=1** | Full | 720 | +16.64% | +16.66% | +15.39% | +7.56 | 1.19 | -33.29% | +0.50 | 0.762 | 4.73x |
| **C1 Width (b) SeedStd λ=1** | ex-BSE | 720 | +15.05% | +15.08% | +14.02% | +7.01 | 1.21 | -33.03% | +0.46 | 0.702 | 4.68x |
| **C1 Width (b) SeedStd λ=1** | ex-2024-09..11 | 662 | +4.44% | +4.08% | +4.35% | +2.85 | 1.04 | -33.29% | +0.13 | 0.307 | 4.65x |
| **C1 Width (b) SeedStd λ=1** | 2022 | 236 | +10.49% | (actual yr) | +10.23% | +5.12 | 0.89 | -18.94% | +0.55 | 0.597 | 6.08x |
| **C1 Width (b) SeedStd λ=1** | 2023 | 242 | +27.21% | (actual yr) | +24.07% | +10.25 | 0.30 | -7.71% | +3.53 | 2.074 | 3.41x |
| **C1 Width (b) SeedStd λ=1** | 2024 | 242 | +12.46% | (actual yr) | +11.74% | +7.24 | 2.39 | -33.29% | +0.37 | 0.516 | 4.73x |
| **C1 Width (a) Vintage 2024 λ=1** | Full | 236 | +21.65% | +21.59% | +19.59% | +9.84 | 1.74 | -26.45% | +0.82 | 0.820 | 4.52x |
| **C1 Width (a) Vintage 2024 λ=1** | ex-BSE | 236 | +15.24% | +15.20% | +14.18% | +7.60 | 1.73 | -27.28% | +0.56 | 0.635 | 4.39x |
| **C1 Width (a) Vintage 2024 λ=1** | ex-2024-09..11 | 178 | -12.60% | -9.63% | -13.46% | -3.98 | 1.58 | -26.45% | -0.48 | -0.348 | 4.62x |
| **C1 Width (a) Vintage 2024 λ=1** | 2024 | 236 | +21.06% | (actual yr) | +19.59% | +9.84 | 1.74 | -26.45% | +0.80 | 0.820 | 4.52x |
| **C2 Econ(i) Active-Part Timed** | Full | 720 | +22.98% | +23.02% | +20.69% | +9.60 | 1.05 | -27.76% | +0.83 | 1.032 | — |
| **C2 Econ(i) Active-Part Timed** | ex-BSE | 720 | +18.47% | +18.50% | +16.95% | +8.01 | 1.00 | -28.40% | +0.65 | 0.880 | — |
| **C2 Econ(i) Active-Part Timed** | ex-2024-09..11 | 662 | +5.10% | +4.68% | +4.97% | +2.87 | 0.81 | -27.76% | +0.18 | 0.351 | — |
| **C2 Econ(i) Active-Part Timed** | 2022 | 236 | +17.44% | (actual yr) | +16.48% | +7.66 | 0.84 | -14.74% | +1.18 | 0.918 | — |
| **C2 Econ(i) Active-Part Timed** | 2023 | 242 | +18.06% | (actual yr) | +16.60% | +7.14 | 0.27 | -7.05% | +2.56 | 1.501 | — |
| **C2 Econ(i) Active-Part Timed** | 2024 | 242 | +33.48% | (actual yr) | +28.88% | +13.96 | 2.03 | -27.65% | +1.21 | 1.078 | — |
| **C2 Econ(i) Active-Part Const(ē)** | Full | 720 | +20.53% | +20.56% | +18.67% | +8.74 | 1.02 | -27.12% | +0.76 | 0.952 | — |
| **C2 Econ(i) Active-Part Const(ē)** | ex-BSE | 720 | +16.44% | +16.47% | +15.22% | +7.28 | 0.98 | -27.77% | +0.59 | 0.808 | — |
| **C2 Econ(i) Active-Part Const(ē)** | ex-2024-09..11 | 662 | +4.10% | +3.77% | +4.02% | +2.48 | 0.81 | -27.12% | +0.15 | 0.303 | — |
| **C2 Econ(i) Active-Part Const(ē)** | 2022 | 236 | +15.51% | (actual yr) | +14.79% | +6.96 | 0.84 | -15.41% | +1.01 | 0.834 | — |
| **C2 Econ(i) Active-Part Const(ē)** | 2023 | 242 | +14.83% | (actual yr) | +13.83% | +5.98 | 0.27 | -8.51% | +1.74 | 1.276 | — |
| **C2 Econ(i) Active-Part Const(ē)** | 2024 | 242 | +31.39% | (actual yr) | +27.30% | +13.23 | 1.95 | -27.12% | +1.16 | 1.041 | — |
| **C2 Econ(ii) Pause-on-Low-IC B** | Full | 720 | +20.78% | +20.82% | +18.88% | +8.67 | 0.87 | -26.81% | +0.78 | 1.025 | 2.55x |
| **C2 Econ(ii) Pause-on-Low-IC B** | ex-BSE | 720 | +18.13% | +18.16% | +16.66% | +7.76 | 0.87 | -26.42% | +0.69 | 0.915 | 2.27x |
| **C2 Econ(ii) Pause-on-Low-IC B** | ex-2024-09..11 | 662 | +6.61% | +6.08% | +6.40% | +3.38 | 0.73 | -26.81% | +0.25 | 0.435 | 2.51x |
| **C2 Econ(ii) Pause-on-Low-IC B** | 2022 | 236 | +18.09% | (actual yr) | +17.05% | +7.83 | 0.78 | -14.49% | +1.25 | 0.976 | 3.32x |
| **C2 Econ(ii) Pause-on-Low-IC B** | 2023 | 242 | +17.04% | (actual yr) | +15.73% | +6.75 | 0.25 | -7.91% | +2.15 | 1.480 | 1.79x |
| **C2 Econ(ii) Pause-on-Low-IC B** | 2024 | 242 | +26.89% | (actual yr) | +23.81% | +11.41 | 1.57 | -26.81% | +1.00 | 1.002 | 2.56x |

## 2. Family Holm Correction (`m = 2`)

| Primary Test | Hypothesis / Statistic | Raw `p` | Holm `p` (`m=2`) | Gate / Outcome |
|---|---|---:|---:|---|
| **P1 — C1 Step-0 Primary** | Measure (a) Vintage Disagreement `2024` `T1 narrow − wide` (`ex-2024-09..11`, boot `block=20`) | `0.8608` | `0.8608` | **FAIL** (`Δ = -0.65 bp/d`) |
| **P2 — C2 Stage-1 Primary** | Stage-1 `2014–2021` OOS Clark–West vs own-lagged-IC baseline (`HAC20` / `boot20`) | `0.0510` / `0.0556` | `0.1019` / `0.1112` | **FAIL** (`R²_OOS = +0.0069`, `t = +1.64`) |

## 3. C1 Uncertainty Head — Step 0 Results (Order: (a), (c), (b); Quantile Gate)

### 3.1 Residualisation `R²` & Pre-Test Power (`MDE80` from `B = 200` Random Tercile Splits Inside `D10 × 5`)

- **Mean daily cross-sectional residualisation `R²` (Full / `ex-BSE`):** `(a) Vintage 2024` = `0.233` / `0.228`; `(c) |Residual|` = `0.743` / `0.742`; `(b) 5-Seed Std` = `0.279` / `0.268`.
- **Pre-test `MDE80` (`Full` / `ex-BSE`):** `2022–2024 ex-ep` = **`1.18 bp/d`** / `1.18 bp/d`; `2024 ex-ep` = **`2.53 bp/d`** / `2.52 bp/d` (all `< 4.0 bp/d` -> T1 is well-powered).

### 3.2 T1 `5 × 3` Double Sort Inside D10 (Cost-Free H=5 Overlapping Sleeves) & Incremental Mechanism

| Step-0 Measure | Lens | Days | Narrow−Wide (bp/d) | HAC6 `t` / `boot p` | `ΔLogG (×242)` (`boot p`) | Narrow / Wide MDD | Mech `fut_ivol5` (`bp/sd`, `t`) | Mech `fut_crash9` (`pp/sd`, `t`) |
|---|---|---:|---:|---|---:|---|---|---|
| **Vintage Disagreement (2024, Frozen Primary)** | ex-2024-09..11 | 170 | -0.65 | `t=-0.12`, `p=0.8608` | +0.37% (`0.9670`) | -32.38% / -32.76% | +1.1 (`t=+2.6`) | -0.03 (`t=-0.8`) |
| **Vintage Disagreement (2024, Frozen Primary)** | Full | 228 | -8.21 | `t=-1.48`, `p=0.1578` | -17.31% (`0.2172`) | -32.38% / -32.76% | — | — |
| **Vintage Disagreement (2024, Frozen Primary)** | ex-BSE (Full) | 228 | -2.18 | `t=-0.51`, `p=0.5377` | -2.99% (`0.7235`) | -32.80% / -35.34% | — | — |
| **Vintage Disagreement (2023–2024 Bonus)** | ex-2024-09..11 | 398 | -0.25 | `t=-0.10`, `p=0.8766` | +0.22% (`0.9592`) | -33.06% / -33.57% | +1.5 (`t=+5.9`) | -0.05 (`t=-2.3`) |
| **Vintage Disagreement (2023–2024 Bonus)** | Full | 456 | -4.08 | `t=-1.42`, `p=0.1918` | -8.60% (`0.2372`) | -33.06% / -33.57% | — | — |
| **Vintage Disagreement (2023–2024 Bonus)** | ex-BSE (Full) | 456 | -1.32 | `t=-0.60`, `p=0.4655` | -2.06% (`0.6425`) | -33.45% / -36.00% | — | — |
| **Single |Residual| Head (2022–2024)** | ex-2024-09..11 | 626 | -0.69 | `t=-0.47`, `p=0.6053` | -1.19% (`0.7145`) | -33.40% / -34.06% | +24.6 (`t=+50.4`) | +0.76 (`t=+9.7`) |
| **Single |Residual| Head (2022–2024)** | Full | 684 | -3.57 | `t=-1.85`, `p=0.1430` | -8.02% (`0.1658`) | -33.40% / -34.06% | — | — |
| **Single |Residual| Head (2022–2024)** | ex-BSE (Full) | 684 | -1.94 | `t=-1.35`, `p=0.2088` | -4.22% (`0.2671`) | -34.24% / -34.99% | — | — |
| **5-Seed A0 Disagreement (2022–2024)** | ex-2024-09..11 | 626 | +0.58 | `t=+0.56`, `p=0.5851` | +1.48% (`0.5601`) | -34.41% / -33.26% | +5.5 (`t=+22.3`) | +0.26 (`t=+7.5`) |
| **5-Seed A0 Disagreement (2022–2024)** | Full | 684 | -0.62 | `t=-0.50`, `p=0.6411` | -1.25% (`0.6929`) | -34.41% / -33.26% | — | — |
| **5-Seed A0 Disagreement (2022–2024)** | ex-BSE (Full) | 684 | -0.53 | `t=-0.50`, `p=0.6707` | -1.05% (`0.7225`) | -35.68% / -33.67% | — | — |

### 3.3 Main Economic Control — 9 Risk-Penalty Books vs Width Books (Exact Primary B Rules)

#### A. Full 2022–2024 Window (`Primary B`, 9 Risk-Penalty Controls, Width `(c)` & `(b)`)

| Book (`z = rank(score) − λ·rank(X)`) | Full Log-G | Full MDD | Full Calmar | `ex-BSE` Log-G / MDD | `ex-ep` Log-G | `ex-ep` MDD | `ex-ep` Calmar | Ann. TO (242) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Primary_B** | +21.87% | -26.88% | +0.91 | +17.79% / -27.66% | +6.90% | -26.88% | +0.27 | 3.48x |
| **RiskPen_vol20_lam0.5 ★** | +12.57% | -14.21% | +0.94 | +12.72% / -14.13% | +7.40% | -14.21% | +0.54 | 1.29x |
| **RiskPen_vol20_lam1** | +11.07% | -13.10% | +0.89 | +12.12% / -12.74% | +6.63% | -13.10% | +0.52 | 0.97x |
| **RiskPen_vol20_lam2** | +10.96% | -11.79% | +0.98 | +12.02% / -11.02% | +7.01% | -11.79% | +0.62 | 0.88x |
| **RiskPen_ivol20_lam0.5** | +13.54% | -20.13% | +0.72 | +13.56% / -19.77% | +7.00% | -20.13% | +0.36 | 1.56x |
| **RiskPen_ivol20_lam1** | +10.82% | -18.77% | +0.61 | +11.28% / -17.93% | +3.82% | -18.77% | +0.21 | 1.27x |
| **RiskPen_ivol20_lam2** | +11.57% | -18.04% | +0.68 | +11.58% / -17.60% | +4.86% | -18.04% | +0.28 | 1.15x |
| **RiskPen_max5_21_lam0.5** | +14.64% | -17.41% | +0.91 | +14.17% / -15.70% | +7.39% | -17.41% | +0.44 | 1.73x |
| **RiskPen_max5_21_lam1** | +10.86% | -15.73% | +0.73 | +10.72% / -15.86% | +4.46% | -15.73% | +0.29 | 1.26x |
| **RiskPen_max5_21_lam2** | +10.29% | -15.94% | +0.68 | +10.08% / -17.22% | +4.05% | -15.94% | +0.26 | 1.22x |
| **Width_c_absres_lam0.5** | +10.17% | -30.45% | +0.35 | +11.58% / -30.93% | +1.08% | -30.45% | +0.04 | 2.89x |
| **Width_c_absres_lam1** | +8.48% | -29.53% | +0.30 | +9.42% / -29.58% | -0.50% | -29.53% | -0.02 | 2.90x |
| **Width_c_absres_lam2** | +3.59% | -30.63% | +0.12 | +6.37% / -30.14% | -5.58% | -30.63% | -0.18 | 3.29x |
| **Width_b_seedstd_lam0.5** | +13.42% | -33.31% | +0.43 | +13.30% / -33.26% | +2.77% | -33.31% | +0.08 | 3.81x |
| **Width_b_seedstd_lam1** | +15.39% | -33.29% | +0.50 | +14.02% / -33.03% | +4.35% | -33.29% | +0.13 | 4.73x |
| **Width_b_seedstd_lam2** | +13.15% | -31.81% | +0.44 | +12.23% / -32.50% | +1.55% | -31.81% | +0.05 | 6.67x |

#### B. 2024 Window (Measure `(a)` Vintage Disagreement vs `Primary B` & Best 2024 Risk-Penalty Controls)

| Book (2024 Start) | 2024 Full Log-G | 2024 MDD | 2024 Calmar | `2024 ex-ep` Log-G | `2024 ex-ep` MDD | `2024 ex-ep` Calmar |
|---|---:|---:|---:|---:|---:|---:|
| **Primary_B_2024** | +21.32% | -24.81% | +0.96 | -21.99% | -24.81% | -0.80 |
| **RiskPen_vol20_lam2_2024** | +13.73% | -14.38% | +1.02 | -2.21% | -14.38% | -0.15 |
| **RiskPen_max5_21_lam0.5_2024** | +16.45% | -20.99% | +0.85 | -6.65% | -20.99% | -0.31 |
| **Width_a_vintage_lam0.5_2024** | +13.18% | -30.19% | +0.47 | -22.63% | -30.19% | -0.67 |
| **Width_a_vintage_lam1_2024** | +19.59% | -26.45% | +0.82 | -13.46% | -26.45% | -0.48 |
| **Width_a_vintage_lam2_2024** | +17.39% | -25.18% | +0.75 | -17.49% | -25.18% | -0.64 |

**C1 Step-0 Gate Verdict:** **`STEP0_FAIL_STOP_NO_QUANTILE`** — 0/3 measures pass (`T1 narrow − wide > 0, p < 0.10` AND beat best risk-penalty control). Per `L7_CONF_SYNTHESIS_v0.2.md`, quantile models are **NOT** trained.

## 4. C2 IC Predictability — Stage 1 (`2014–2021`), Stage 2 (`2022–2024`), & Economics

### 4.1 Stage 1 (`2014–2021` OOS, Proxy `-rank(ret5)` on `sg0`, `label_end <= 2021-12-31`) & Stage 2 (`C1_POS`, Frozen Model, NO Refit)

| Stage / Lens | Days | `R²_OOS` vs Lagged-IC Base | Clark–West `HAC20 t` (`p_one`, `HAC25 t`, `boot20 p_one`) | Spearman `ρ` (`boot SE`, `boot t`) | Exhaustive Circ-Shift `p_one` (`N_sh`) |
|---|---:|---:|---|---|---:|
| **Stage 1 OOS (2014–2021) vs Lagged-IC Base [PRIMARY]** | 1944 | +0.0069 | `t=+1.64` (`p1=0.0510`, `t25=+1.76`, `boot p1=0.0556`) | +0.1622 (`±0.0401`, `t=+4.04`) | `0.0005` (`1825`) |
| **Stage 1 OOS (2014–2021) vs Expanding Mean** | 1944 | -0.0009 | `t=+1.25` (`p1=0.1053`, `t25=+1.38`, `boot p1=0.0808`) | +0.1622 (`±0.0401`, `t=+4.04`) | `0.0005` (`1825`) |
| **Stage 2 Frozen -> C1_POS (2022–2024 Full, Desc.)** | 672 | +0.0047 | `t=+0.86` (`p1=0.1947`, `t25=+0.82`, `boot p1=0.1904`) | +0.1330 (`±0.0634`, `t=+2.10`) | `0.1245` (`553`) |
| **Stage 2 Frozen -> C1_POS (ex-2024-09..11, Desc.)** | 614 | -0.0023 | `t=-0.25` (`p1=0.5998`, `t25=-0.25`, `boot p1=0.5729`) | +0.1062 (`±0.0627`, `t=+1.69`) | `0.1452` (`495`) |

- **Frozen Stage-1 Ridge (`α = 10000.0`, fitted strictly `label_end <= 2021-12-31`):** `ew_vol20=+0.0021`, `breadth_5d=-0.0014`, `disp_20d=+0.0014`, `amt_z_20_250=+0.0021`, `limit_down_5d=+0.0011`, `ew_ret_5d=-0.0026`, `ew_ret_20d=+0.0025`, `sml_20d=+0.0021`, `lagged_ic_z=+0.0007`.
- **Overlap with `bdyn I1` (20d EW vol):** `Pearson r = +0.363`, `Spearman ρ = +0.199` -> below 0.50 overlap threshold.

### 4.2 C2 Economics (i) — Active-Part Timing Diagnostic (`r = r_EW + e_t · (r_B − r_EW)`, `e_t ∈ {0.6, 1.0}`, CB Lens Dropped)

| Lens | Days | Mean `e_t` | Active Timed Log-G / MDD / Calmar | Active `Const(ē)` Log-G / MDD / Calmar | `ΔLogG` (`circ p`) | Alpha-Timing `(e_t−ē)(r_B−r_EW)` (`bp/d`, `t`, `circ p`) | Beta-Timing `(e_t−ē)r_EW` (`bp/d`, `t`) |
|---|---:|---:|---|---|---|---|---|
| **Full (2022–2024)** | 720 | 0.843 | +20.69% / -27.76% / +0.83 | +18.67% / -27.12% / +0.76 | +2.02% (`p=0.0714`) | +0.86 (`t=+1.59`, `p=0.0681`) | -1.02 (`t=-0.76`) |
| **ex-BSE (2022–2024)** | 720 | 0.843 | +16.95% / -28.40% / +0.65 | +15.22% / -27.77% / +0.59 | +1.73% (`p=0.0963`) | +0.73 (`t=+1.31`, `p=0.0880`) | -1.02 (`t=-0.76`) |
| **ex-2024-09..11** | 662 | 0.842 | +4.97% / -27.76% / +0.18 | +4.02% / -27.12% / +0.15 | +0.95% (`p=0.2040`) | +0.39 (`t=+0.76`, `p=0.2077`) | -0.69 (`t=-0.62`) |
| **2022** | 236 | 0.822 | +16.48% / -14.74% / +1.22 | +14.79% / -15.41% / +1.03 | +1.69% (`p=0.0593`) | +0.70 (`t=+1.01`, `p=0.0678`) | -0.15 (`t=-0.08`) |
| **2023** | 242 | 0.836 | +16.60% / -7.05% / +2.56 | +13.83% / -8.51% / +1.74 | +2.77% (`p=0.0726`) | +1.15 (`t=+1.63`, `p=0.0726`) | -1.53 (`t=-1.36`) |
| **2024** | 242 | 0.871 | +28.88% / -27.65% / +1.21 | +27.30% / -27.12% / +1.16 | +1.57% (`p=0.3468`) | +0.72 (`t=+0.57`, `p=0.3306`) | -1.37 (`t=-0.41`) |

### 4.3 C2 Economics (ii) — Long-Only Implementable `Pause-on-Low-IC B` vs Primary B & Nulls

- **Paused reviews:** `57 / 135` (`42.2%`), lowering annual turnover from `3.48x` (Primary B) to **`2.55x`**.
- **Exhaustive circular-shift null (`601` shifts `>= 60d`):** Full Log-G median `+17.28%` (`p = 0.2508`), Full Calmar median `+0.69` (`p = 0.2558`); `ex-ep` Log-G median `+4.67%` (`p = 0.1910`), `ex-ep` Calmar median `+0.18` (`p = 0.2010`).
- **Matched random-pause control (`B = 200`):** Full Log-G median `+17.84%` (`p = 0.2886`); `ex-ep` Log-G median `+5.15%` (`p = 0.2239`).

## 5. Artifacts

- [`c1_step0_summary.json`](file:///D:/quant/research_reframe/l7/conf/results/c1_step0_summary.json)
- [`c2_summary.json`](file:///D:/quant/research_reframe/l7/conf/results/c2_summary.json)
- [`c1_step0_preds.parquet`](file:///D:/quant/research_reframe/l7/conf/results/c1_step0_preds.parquet)
- [`c2_stage1_daily.parquet`](file:///D:/quant/research_reframe/l7/conf/results/c2_stage1_daily.parquet)
