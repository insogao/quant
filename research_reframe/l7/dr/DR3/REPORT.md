# DR3 — Cost-Aware, Age-Aware Exit Report (MVT + Age Hazard)

- **Verdict:** **`BEATS_NULL_NOT_B`** (`MVT_PRIMARY` vs Primary B: Full `Δg = +0.29%` [`p=0.8758`], `ex-2024-09..11 Δg = -1.41%` [`p=0.3027`]; vs Age-Matched Random Exit `B=200`: Full `p_perm = 0.0050`, `ex-2024-09..11 p_perm = 0.0050`).
- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR3/PREREG.md) (`sha256`: `3c02d1e4d96d753c99970ba047daa4060a8c6ea859903b03fa30bab38ac35653`).

## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)

| Variant | Lens / Year | Days | CAGR | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MVT Primary (h=0.60, c=0.15)** | Full | 720 | +25.96% | +22.16% | +10.19 | 1.03 | -27.33% | +0.95 | 1.128 | 3.90x |
| **MVT Primary (h=0.60, c=0.15)** | ex-BSE | 720 | +19.40% | +17.03% | +8.00 | 0.95 | -27.65% | +0.70 | 0.919 | 3.62x |
| **MVT Primary (h=0.60, c=0.15)** | ex-2024-09..11 | 662 | +5.88% | +5.49% | +3.07 | 0.80 | -27.33% | +0.22 | 0.385 | 3.68x |
| **MVT Primary (h=0.60, c=0.15)** | 2022 | 236 | +15.19% | +13.58% | +6.42 | 0.80 | -15.81% | +0.96 | 0.806 | 4.62x |
| **MVT Primary (h=0.60, c=0.15)** | 2023 | 242 | +20.17% | +17.64% | +7.56 | 0.27 | -7.41% | +2.72 | 1.645 | 2.90x |
| **MVT Primary (h=0.60, c=0.15)** | 2024 | 242 | +44.04% | +35.04% | +16.50 | 2.02 | -27.33% | +1.61 | 1.304 | 4.19x |
| **Primary B (M=100, q=30%)** | Full | 720 | +25.58% | +21.87% | +10.04 | 0.99 | -26.88% | +0.95 | 1.131 | 3.63x |
| **Primary B (M=100, q=30%)** | ex-BSE | 720 | +20.36% | +17.79% | +8.30 | 0.94 | -27.66% | +0.74 | 0.960 | 3.36x |
| **Primary B (M=100, q=30%)** | ex-2024-09..11 | 662 | +7.45% | +6.90% | +3.64 | 0.78 | -26.88% | +0.28 | 0.461 | 3.48x |
| **Primary B (M=100, q=30%)** | 2022 | 236 | +22.60% | +19.57% | +8.90 | 0.81 | -14.01% | +1.61 | 1.109 | 4.45x |
| **Primary B (M=100, q=30%)** | 2023 | 242 | +16.43% | +14.61% | +6.30 | 0.26 | -8.05% | +2.04 | 1.392 | 2.71x |
| **Primary B (M=100, q=30%)** | 2024 | 242 | +38.66% | +31.39% | +14.88 | 1.91 | -26.88% | +1.44 | 1.209 | 3.74x |
| **Age-Aware (cut=20d, q=35%/20%)** | Full | 720 | +22.04% | +19.13% | +8.79 | 0.88 | -25.23% | +0.87 | 1.051 | 2.83x |
| **Age-Aware (cut=20d, q=35%/20%)** | ex-2024-09..11 | 662 | +5.78% | +5.39% | +2.93 | 0.70 | -25.23% | +0.23 | 0.394 | 2.74x |
| **Age-Aware (cut=20d, q=35%/20%)** | 2022 | 236 | +14.86% | +13.31% | +6.25 | 0.75 | -13.75% | +1.08 | 0.812 | 3.68x |
| **Age-Aware (cut=20d, q=35%/20%)** | 2023 | 242 | +17.44% | +15.44% | +6.61 | 0.23 | -6.83% | +2.55 | 1.548 | 1.91x |
| **Age-Aware (cut=20d, q=35%/20%)** | 2024 | 242 | +34.54% | +28.49% | +13.45 | 1.67 | -25.23% | +1.37 | 1.167 | 2.92x |

## 2. Frozen Primary Test (`MVT_PRIMARY` vs Primary B & Age-Matched Random Exit)

| Comparison / Lens | MVT `g` | Benchmark `g` | `Δ Log-Growth (×242)` | SE / Null SD | `p` |
|---|---:|---:|---:|---:|---:|
| **MVT vs Primary B — Full** | +22.16% | +21.87% | **+0.29%** | 1.85% | 0.8758 |
| **MVT vs Primary B — ex-BSE** | +17.03% | +17.79% | **-0.76%** | 1.03% | 0.4445 |
| **MVT vs Primary B — ex-2024-09..11** | +5.49% | +6.90% | **-1.41%** | 1.39% | 0.3027 |
| **MVT vs Age-Matched Random (`B=200`) — Full** | +22.16% | +13.53% | **+8.63%** | 1.70% | **0.0050** |
| **MVT vs Age-Matched Random (`B=200`) — ex-ep** | +5.49% | -3.46% | **+8.95%** | 1.66% | **0.0050** |

## 3. Holding-Age Hazard & Vaupel Frailty Check (Primary B Holdings, O2 R1)

- **Unconditional logit slope on `log(1 + age_days)`:** `β = -0.2132 ± 0.0290` (`z = -7.36`).
- **Controlled for `log(1 + entry_rank)` (frailty proxy):** `β = -0.1970 ± 0.0294` (`z = -6.71`).

| Age Bucket | Review Obs | Exits | Exit Hazard Rate | Mean Score Pct |
|---|---:|---:|---:|---:|
| 1–5d | 1117 | 84 | 7.52% | 82.2% |
| 6–10d | 1013 | 103 | 10.17% | 76.5% |
| 11–20d | 1681 | 155 | 9.22% | 75.9% |
| 21–40d | 2425 | 260 | 10.72% | 72.2% |
| 41+d | 7054 | 434 | 6.15% | 77.0% |

## 4. Declared MVT (9 Cells) & Age-Aware `q(age)` (12 Cells) Grid

| Tag | Family | Full `g` | ex-ep `g` | MDD | Calmar | Ann TO | RT (bps) |
|---|---|---:|---:|---:|---:|---:|---:|
| mvt_h50_c0 | MVT | +24.39% | +6.65% | -30.03% | +0.96 | 5.86x | 46.4 |
| mvt_h50_c15 | MVT | +24.09% | +6.39% | -28.18% | +1.01 | 5.15x | 46.5 |
| mvt_h50_c30 | MVT | +22.77% | +5.87% | -27.54% | +0.97 | 4.33x | 46.5 |
| mvt_h60_c0 | MVT | +22.66% | +5.78% | -28.75% | +0.93 | 4.75x | 46.5 |
| mvt_h60_c15 | MVT | +22.16% | +5.49% | -27.33% | +0.95 | 3.90x | 47.3 |
| mvt_h60_c30 | MVT | +19.28% | +4.44% | -25.91% | +0.86 | 3.18x | 46.8 |
| mvt_h70_c0 | MVT | +21.29% | +6.47% | -27.13% | +0.91 | 3.62x | 47.3 |
| mvt_h70_c15 | MVT | +19.04% | +5.02% | -27.82% | +0.79 | 2.91x | 47.5 |
| mvt_h70_c30 | MVT | +16.01% | +2.86% | -24.78% | +0.73 | 2.20x | 46.9 |
| age_c10_y40_o20 | AGE | +18.10% | +4.45% | -24.83% | +0.84 | 2.82x | 48.0 |
| age_c10_y35_o20 | AGE | +19.02% | +4.35% | -24.96% | +0.88 | 2.79x | 48.3 |
| age_c10_y30_o15 | AGE | +17.70% | +5.15% | -23.39% | +0.87 | 2.22x | 48.1 |
| age_c10_y20_o35 | AGE | +22.00% | +7.06% | -27.40% | +0.94 | 3.89x | 47.2 |
| age_c20_y40_o20 | AGE | +19.52% | +6.02% | -24.07% | +0.94 | 2.89x | 47.6 |
| age_c20_y35_o20 | AGE | +19.13% | +5.39% | -25.23% | +0.87 | 2.83x | 48.1 |
| age_c20_y30_o15 | AGE | +18.07% | +5.56% | -23.55% | +0.88 | 2.31x | 48.1 |
| age_c20_y20_o35 | AGE | +20.91% | +5.73% | -27.15% | +0.90 | 3.76x | 47.4 |
| age_c40_y40_o20 | AGE | +19.39% | +5.22% | -25.42% | +0.88 | 3.31x | 47.9 |
| age_c40_y35_o20 | AGE | +19.38% | +5.39% | -25.55% | +0.88 | 3.10x | 48.1 |
| age_c40_y30_o15 | AGE | +18.17% | +5.57% | -24.07% | +0.86 | 2.50x | 48.0 |
| age_c40_y20_o35 | AGE | +20.32% | +5.62% | -25.95% | +0.91 | 3.45x | 47.4 |

## 5. Artifacts

- [`dr3_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_summary.json)
- [`dr3_grid.csv`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_grid.csv)
- [`dr3_age_hazard.csv`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_age_hazard.csv)
- [`dr3_age_matched_random_200.csv`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_age_matched_random_200.csv)
- Elapsed: `99.5s`, RSS: `2.73 GiB`.
