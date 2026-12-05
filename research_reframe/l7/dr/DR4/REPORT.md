# DR4 — Drawdown Decomposition of Module B (Common-Cause Failure Ceiling)

- **Verdict:** **`COMMON_FACTOR_DOMINATED`** (`sg0` explains **`102.6%`** of Primary B's worst MDD episode, causal-β **`88.5%`**, depth-weighted **`104.4%`**, drawdown-day `R² = 93.8%`, placebo `p = 0.0010`).
- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / diagnostic ceiling estimates only.** Strictly `date <= 2024-12-31` asserted on every load.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR4/PREREG.md) (`sha256`: `584c6c130c5ec3d29ee82d0e240380305e3fe8fdd9e446ec9a32d25a1783e51d`).

## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)

| Variant | Lens / Year | Days | CAGR | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary B (M=100, q=30%)** | Full | 720 | +25.58% | +21.87% | +10.04 | 0.99 | -26.88% | +0.95 | 1.131 | 3.63x |
| **Primary B (M=100, q=30%)** | ex-BSE | 720 | +20.36% | +17.79% | +8.30 | 0.94 | -27.66% | +0.74 | 0.960 | 3.36x |
| **Primary B (M=100, q=30%)** | ex-2024-09..11 | 662 | +7.45% | +6.90% | +3.64 | 0.78 | -26.88% | +0.28 | 0.461 | 3.48x |
| **Primary B (M=100, q=30%)** | 2022 | 236 | +22.60% | +19.57% | +8.90 | 0.81 | -14.01% | +1.61 | 1.109 | 4.45x |
| **Primary B (M=100, q=30%)** | 2023 | 242 | +16.43% | +14.61% | +6.30 | 0.26 | -8.05% | +2.04 | 1.392 | 2.71x |
| **Primary B (M=100, q=30%)** | 2024 | 242 | +38.66% | +31.39% | +14.88 | 1.91 | -26.88% | +1.44 | 1.209 | 3.74x |
| **No-Exit Control (M=100)** | Full | 720 | +6.70% | +6.23% | +3.45 | 0.87 | -24.05% | +0.28 | 0.415 | 0.17x |
| **No-Exit Control (M=100)** | ex-BSE | 720 | +6.60% | +6.14% | +3.42 | 0.87 | -24.27% | +0.27 | 0.410 | 0.17x |
| **No-Exit Control (M=100)** | ex-2024-09..11 | 662 | -1.07% | -1.04% | +0.35 | 0.78 | -24.05% | -0.04 | 0.045 | 0.18x |
| **No-Exit Control (M=100)** | 2022 | 236 | +8.96% | +8.24% | +4.24 | 0.83 | -13.07% | +0.69 | 0.521 | 0.51x |
| **No-Exit Control (M=100)** | 2023 | 242 | +7.36% | +6.82% | +3.17 | 0.35 | -9.47% | +0.78 | 0.601 | 0.00x |
| **No-Exit Control (M=100)** | 2024 | 242 | +3.90% | +3.67% | +2.95 | 1.43 | -23.51% | +0.17 | 0.277 | 0.00x |
| **V4 Baseline (H10, 2N)** | Full | 720 | +27.70% | +23.48% | +11.62 | 1.92 | -39.02% | +0.71 | 0.941 | 18.30x |
| **V4 Baseline (H10, 2N)** | ex-BSE | 720 | +10.61% | +9.69% | +5.64 | 1.63 | -40.16% | +0.26 | 0.495 | 17.91x |
| **V4 Baseline (H10, 2N)** | ex-2024-09..11 | 662 | -1.45% | -1.40% | +0.84 | 1.41 | -39.02% | -0.04 | 0.080 | 18.01x |
| **V4 Baseline (H10, 2N)** | 2022 | 236 | +18.48% | +16.29% | +8.01 | 1.27 | -26.79% | +0.69 | 0.798 | 19.29x |
| **V4 Baseline (H10, 2N)** | 2023 | 242 | -0.85% | -0.82% | +0.03 | 0.37 | -15.82% | -0.05 | 0.006 | 17.41x |
| **V4 Baseline (H10, 2N)** | 2024 | 242 | +76.92% | +54.79% | +26.74 | 4.11 | -36.94% | +2.08 | 1.480 | 18.22x |

## 2. Frozen Primary — `sg0` Common-Factor Drawdown Decomposition & Exit-Rule Ceiling

| Portfolio / Lens | Episodes ≥5% (Descent Days) | `β_sg0` [95% CI] | Full `R²` | Drawdown `R²_dd` [95% CI] | MDD `CCF_share` | Depth-Wt `CCF_share` | Actual `|MDD|` | Max Exit MDD Ceiling `(1-CCF)*|MDD|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Primary B — Full** | 10 (190d) | 0.767 [0.74, 0.79] | 88.8% | 93.8% [88.8%, 96.3%] | 102.6% (causal 88.5%) | 104.4% | 26.88% | 0.00 pp |
| **Primary B — ex-BSE** | 10 (178d) | 0.757 [0.72, 0.79] | 91.2% | 92.2% [85.3%, 95.1%] | 97.9% (causal 83.9%) | 97.0% | 27.66% | 0.57 pp |
| **Primary B — ex-2024-09..11** | 8 (178d) | 0.762 [0.73, 0.79] | 90.8% | 93.5% [88.2%, 96.0%] | 101.9% (causal 88.5%) | 102.3% | 26.88% | 0.00 pp |
| Primary B — 2022 | 5 (65d) | 0.816 [0.79, 0.84] | 92.0% | 94.4% [90.1%, 96.6%] | 115.3% (causal 116.8%) | 110.3% | 14.01% | 0.00 pp |
| Primary B — 2023 | 2 (89d) | 0.699 [0.63, 0.77] | 77.3% | 80.5% [73.0%, 88.3%] | 74.5% (causal 80.0%) | 92.4% | 8.05% | 2.05 pp |
| Primary B — 2024 | 3 (36d) | 0.759 [0.72, 0.78] | 89.4% | 96.1% [89.9%, 98.0%] | 101.5% (causal 101.5%) | 105.1% | 26.88% | 0.00 pp |
| No-Exit Control — Full | 9 (200d) | 0.682 [0.65, 0.74] | 80.2% | 84.7% [77.6%, 88.8%] | 95.8% (causal 102.7%) | 83.0% | 24.05% | 1.01 pp |
| V4 Baseline — Full | 8 (351d) | 1.011 [0.92, 1.08] | 79.5% | 83.8% [72.8%, 90.8%] | 56.3% (causal 51.9%) | 76.9% | 39.02% | 17.05 pp |

## 3. All Primary B Drawdown Episodes ≥ 5% (Full Lens)

| Peak Date | Trough Date | Descent Days | Depth | Port Cum Log Ret | `sg0` Cum Log Ret | `β_causal` | In-Ep `R²` | `CCF_share` (Full β) | `CCF_share` (Causal β) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2024-01-04 | 2024-02-07 | 24 | -26.88% | -31.31% | -41.87% | 0.662 | 96.9% | 102.6% | 88.5% |
| 2022-04-06 | 2022-04-26 | 14 | -14.01% | -15.09% | -21.33% | 0.826 | 94.2% | 108.4% | 116.8% |
| 2024-10-08 | 2024-10-11 | 3 | -9.54% | -10.02% | -14.35% | 0.744 | nan% | 109.8% | 106.4% |
| 2022-03-03 | 2022-03-15 | 8 | -9.01% | -9.44% | -13.06% | 0.767 | 98.6% | 106.1% | 106.1% |
| 2022-09-13 | 2022-10-10 | 14 | -8.18% | -8.54% | -11.06% | 0.807 | 95.5% | 99.4% | 104.7% |
| 2023-07-31 | 2023-10-23 | 54 | -8.05% | -8.40% | -8.94% | 0.751 | 77.5% | 81.7% | 80.0% |
| 2022-01-12 | 2022-01-27 | 11 | -7.30% | -7.58% | -10.68% | 0.767 | 93.4% | 108.1% | 108.1% |
| 2024-12-12 | 2024-12-25 | 9 | -6.57% | -6.80% | -10.29% | 0.750 | 92.0% | 116.1% | 113.6% |
| 2022-12-05 | 2022-12-29 | 18 | -6.12% | -6.32% | -7.36% | 0.815 | 87.9% | 89.4% | 94.9% |
| 2023-03-06 | 2023-04-25 | 35 | -5.38% | -5.53% | -9.42% | 0.803 | 87.2% | 130.6% | 136.8% |

## 4. Factor Comparison & Placebo Check (Primary B Full)

- **Factor `R²` (Full / Drawdown descent days):** `sg0` = `88.8%` / `93.8%`; `EW_market` = `83.4%` / `88.1%`; `CSI 1000` = `64.4%` / `63.3%`; `sg0 + EW` = `88.8%` / `94.0%`.
- **Date-shuffled placebo (`B=1,000`):** null MDD `CCF_share = +0.18% ± 0.89%`, empirical `p = 0.0010`.
- **Ceiling takeaway:** Primary B's worst MDD (`-26.88%`) is `102.6%` explained by the `sg0` low-liquidity factor alone (causal-β `88.5%`). Even a perfect single-name idiosyncratic exit rule has an upper-bound MDD improvement of roughly `0.00` percentage points on the worst episode (consistent with No-Exit MDD `-24.05%` vs Primary B `-26.88%`). Fixing MDD requires portfolio-level exposure control or uncorrelated assets (e.g., cash / CB floor), not tighter stock-level exit tuning.

## 5. Artifacts

- [`dr4_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR4/results/dr4_summary.json)
- [`dr4_episodes_full.csv`](file:///D:/quant/research_reframe/l7/dr/DR4/results/dr4_episodes_full.csv)
- Elapsed: `25.2s`, RSS: `2.74 GiB`.
