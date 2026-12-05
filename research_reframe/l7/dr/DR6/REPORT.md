# DR6 — Sibling Ranking Report (Within-Cell vs Between-Cell IC & Best-Sibling Book)

- **Verdict:** **`MIXED_WITHIN_AND_STRATIFICATION`** (Frozen primary tight cell `sw_l1 × size_group × amihud20`: **`Within-cell IC / Total IC = 0.793`** [95% CI `0.716..0.890`]; `ex-BSE = 0.780`; `ex-2024-09..11 = 0.799`; Best-Sibling Book vs cell-matched random sibling `B=200`: Full `p_perm = 0.0050`, `ex-ep p_perm = 0.0050`).
- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR6/PREREG.md) (`sha256`: `1480ecc4e82ce4b5472cf601b4adbdaf1aa0c45552a9a282f255c16314d3a28b`).

## 1. Opening Returns Table (Best-Sibling Book vs Primary B)

| Variant | Lens / Year | Days | CAGR | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best-Sibling Book (M=100, H=5)** | Full | 720 | +8.09% | +7.47% | +3.94 | 0.85 | -24.91% | +0.32 | 0.479 | 5.50x |
| **Best-Sibling Book (M=100, H=5)** | ex-BSE | 720 | +7.86% | +7.26% | +3.82 | 0.81 | -24.16% | +0.33 | 0.475 | 5.49x |
| **Best-Sibling Book (M=100, H=5)** | ex-2024-09..11 | 662 | -1.32% | -1.27% | +0.16 | 0.68 | -24.91% | -0.05 | 0.021 | 5.42x |
| **Best-Sibling Book (M=100, H=5)** | 2022 | 236 | -1.35% | -1.31% | +0.21 | 0.75 | -18.38% | -0.07 | 0.028 | 6.22x |
| **Best-Sibling Book (M=100, H=5)** | 2023 | 242 | +8.96% | +8.24% | +3.66 | 0.26 | -9.22% | +0.97 | 0.806 | 4.42x |
| **Best-Sibling Book (M=100, H=5)** | 2024 | 242 | +17.22% | +15.26% | +7.84 | 1.55 | -23.16% | +0.74 | 0.708 | 5.88x |
| **Primary B (M=100, q=30%)** | Full | 720 | +25.58% | +21.87% | +10.04 | 0.99 | -26.88% | +0.95 | 1.131 | 3.63x |
| **Primary B (M=100, q=30%)** | ex-BSE | 720 | +20.36% | +17.79% | +8.30 | 0.94 | -27.66% | +0.74 | 0.960 | 3.36x |
| **Primary B (M=100, q=30%)** | ex-2024-09..11 | 662 | +7.45% | +6.90% | +3.64 | 0.78 | -26.88% | +0.28 | 0.461 | 3.48x |
| **Primary B (M=100, q=30%)** | 2022 | 236 | +22.60% | +19.57% | +8.90 | 0.81 | -14.01% | +1.61 | 1.109 | 4.45x |
| **Primary B (M=100, q=30%)** | 2023 | 242 | +16.43% | +14.61% | +6.30 | 0.26 | -8.05% | +2.04 | 1.392 | 2.71x |
| **Primary B (M=100, q=30%)** | 2024 | 242 | +38.66% | +31.39% | +14.88 | 1.91 | -26.88% | +1.44 | 1.209 | 3.74x |

## 2. Frozen Primary — Within-Cell vs Between-Cell `C1_POS` RankIC Decomposition

| Cell Spec / Lens | Days | Mean Cells | Total IC (`HAC6 t`) | Within-Cell IC (`HAC6 t`) | Between-Cell IC (`HAC6 t`) | **Within / Total Ratio [95% CI]** | Exact Cov Share (Within / Between) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Tight (`sw_l1×size×liq`) — Full** | 672 | 162 | +0.1098 (`t=+11.5`) | +0.0871 (`t=+15.5`) | +0.1662 (`t=+7.6`) | **0.793** [0.716, 0.890] | 53.9% / 46.1% |
| **Tight (`sw_l1×size×liq`) — ex-BSE** | 672 | 162 | +0.1085 (`t=+10.8`) | +0.0847 (`t=+14.8`) | +0.1665 (`t=+7.6`) | **0.780** [0.696, 0.887] | 51.0% / 49.0% |
| **Tight (`sw_l1×size×liq`) — ex-2024-09..11** | 609 | 162 | +0.1118 (`t=+11.5`) | +0.0893 (`t=+16.1`) | +0.1665 (`t=+7.3`) | **0.799** [0.719, 0.902] | 54.2% / 45.8% |
| Tight — 2022 | 224 | 160 | +0.1160 (`t=+12.0`) | +0.0854 (`t=+15.0`) | +0.1908 (`t=+8.3`) | **0.737** [0.661, 0.822] | 50.8% / 49.2% |
| Tight — 2023 | 224 | 163 | +0.1030 (`t=+5.6`) | +0.0792 (`t=+8.6`) | +0.1540 (`t=+3.4`) | **0.769** [0.617, 1.042] | 50.6% / 49.4% |
| Tight — 2024 | 224 | 163 | +0.1104 (`t=+5.6`) | +0.0967 (`t=+7.6`) | +0.1539 (`t=+3.6`) | **0.876** [0.735, 1.113] | 60.3% / 39.7% |
| Coarse (`sw_l1×size`) — Full | 672 | 90 | +0.1121 (`t=+11.9`) | +0.0910 (`t=+14.8`) | +0.1714 (`t=+7.3`) | **0.812** [0.734, 0.909] | 57.7% / 42.3% |
| Board-Matched (`sw_l1×board×size`) — Full | 672 | 172 | +0.1114 (`t=+11.7`) | +0.0853 (`t=+14.5`) | +0.1688 (`t=+7.9`) | **0.766** [0.678, 0.881] | 50.0% / 50.0% |

- **Random-cell permutation control (`B=200`):** Mean Within/Total ratio under random cell assignment = `0.819` (vs observed `0.793`).

## 3. Best-Sibling Long-Only Book (`M = 100, H = 5, 1M RMB`) vs Controls

- **Best-Sibling vs Cell-Matched Random Sibling (`B=200`):** Full `g = +7.47%` vs Random `-2.30% ± 2.16%` (`p_perm = 0.0050`); `ex-2024-09..11 g = -1.27%` vs Random `-13.82% ± 2.07%` (`p_perm = 0.0050`).
- **Best-Sibling vs Primary B (paired stationary bootstrap):** Full `Δg = -14.41%` (`p = 0.0276`), `ex-2024-09..11 Δg = -8.17%` (`p = 0.1314`).

## 4. Artifacts

- [`dr6_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR6/results/dr6_summary.json)
- [`dr6_daily_ic_tight.csv`](file:///D:/quant/research_reframe/l7/dr/DR6/results/dr6_daily_ic_tight.csv)
- [`dr6_random_sibling_200.csv`](file:///D:/quant/research_reframe/l7/dr/DR6/results/dr6_random_sibling_200.csv)
- Elapsed: `110.4s`, RSS: `1.86 GiB`.
