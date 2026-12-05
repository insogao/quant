# L7 S6b (`E042` / `I045`, `l7/mft`) — Buy-at-Open / Intraday-Sell Hybrid Report

- **Verdict (Descriptive / Candidate-Only; 2022–2024 spent):** **`NULL_DESCRIPTIVE`**.
- **Pre-registration Addendum:** [`PREREG_S6b.md`](file:///D:/quant/research_reframe/l7/mft/PREREG_S6b.md) (`sha256`: `78a9dbf151fed29e3b8145165724c87ea117b37278b963375a2baa1c3ba8eb24`).
- **Accounting Note (Strictly Causal Intraday Cash Bridge):** `09:30` buys are sized strictly from `09:30` open marks + open-estimated sell proceeds (`max |Bridge R0 − R0 NAV| = 1.16e-09`), assuming an interest-free intraday bridge repaid by same-day `10:00–14:30` sell proceeds. For `H1`, mean intraday bridge on buy days = `0.82%` of NAV, max = `9.72%`, min EOD cash = `4.99%` (`0` negative EOD cash days out of `720`).
- **Three Primary Tests (`ex-2024-09..11`, Primary Lens):**
  1. **`H1 vs R0` (paired boot, `block=20, B=10,000`):** Log-Growth `+0.50%/yr` (`SE=0.51%`, **`p_two=0.3296`**, `p_one=0.1665`); Arith `+0.22 bp/d` (`p_two=0.3061`). *(Full: `+1.31%/yr`, `p2=0.1097`; ex-BSE: `-0.06%/yr`, `p2=0.8720`.)*
  2. **`H1 vs H1-rand` (`B = 500` sell-`τ` perms):** Book Log-Growth obs `+7.40%` vs rand `+7.25%` (`Δ=+0.15%/yr`, **`p_perm=0.1577`**); Sell PI obs `+17.69 bp` vs rand `+14.32 bp` (`Δ=+3.37 bp`, **`p_perm=0.2315`**).
  3. **`H1 vs H2` (`R-MF` vs `R-fix(10:00)`, paired boot):** Log-Growth `+0.24%/yr` (`SE=0.22%`, **`p_two=0.2651`**, `p_one=0.1378`); Sell PI `+6.70 bp` (`+17.69` vs `+10.99 bp`).

## 1. Opening Three-Lens & Per-Year Returns Table (Buy at `t+1` Open, Vary Sell Execution)

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R0: Buy Open / Sell Open** | Full | 720 | +24.45% | +24.49% | +21.87% | +10.04 | 0.99 | -26.88% | +0.91 | 1.108 | 3.48x |
| **R0: Buy Open / Sell Open** | ex-BSE | 720 | +19.48% | +19.51% | +17.79% | +8.30 | 0.94 | -27.66% | +0.70 | 0.941 | 3.22x |
| **R0: Buy Open / Sell Open** | ex-2024-09..11 | 662 | +7.14% | +6.56% | +6.90% | +3.64 | 0.78 | -26.88% | +0.27 | 0.452 | 3.34x |
| **R0: Buy Open / Sell Open** | 2022 | 236 | +21.03% | (actual yr) | +19.57% | +8.90 | 0.81 | -14.01% | +1.50 | 1.087 | 4.27x |
| **R0: Buy Open / Sell Open** | 2023 | 242 | +15.73% | (actual yr) | +14.61% | +6.30 | 0.26 | -8.05% | +1.95 | 1.364 | 2.60x |
| **R0: Buy Open / Sell Open** | 2024 | 242 | +36.87% | (actual yr) | +31.39% | +14.88 | 1.91 | -26.88% | +1.37 | 1.185 | 3.59x |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | Full | 720 | +26.10% | +26.14% | +23.19% | +10.60 | 1.01 | -26.90% | +0.97 | 1.160 | 3.49x |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | ex-BSE | 720 | +19.40% | +19.43% | +17.73% | +8.29 | 0.95 | -27.70% | +0.70 | 0.934 | 3.22x |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | ex-2024-09..11 | 662 | +7.68% | +7.05% | +7.40% | +3.86 | 0.80 | -26.90% | +0.29 | 0.476 | 3.35x |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | 2022 | 236 | +20.40% | (actual yr) | +19.03% | +8.71 | 0.83 | -14.34% | +1.42 | 1.049 | 4.27x |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | 2023 | 242 | +15.44% | (actual yr) | +14.36% | +6.19 | 0.26 | -8.07% | +1.91 | 1.339 | 2.60x |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | 2024 | 242 | +43.43% | (actual yr) | +36.07% | +16.84 | 1.94 | -26.90% | +1.61 | 1.332 | 3.60x |
| **H2: Buy Open / Sell R-fix(10:00)** | Full | 720 | +25.57% | +25.62% | +22.77% | +10.42 | 1.01 | -26.81% | +0.95 | 1.143 | 3.49x |
| **H2: Buy Open / Sell R-fix(10:00)** | ex-BSE | 720 | +19.19% | +19.22% | +17.55% | +8.21 | 0.95 | -27.53% | +0.70 | 0.928 | 3.22x |
| **H2: Buy Open / Sell R-fix(10:00)** | ex-2024-09..11 | 662 | +7.42% | +6.81% | +7.16% | +3.76 | 0.79 | -26.81% | +0.28 | 0.464 | 3.35x |
| **H2: Buy Open / Sell R-fix(10:00)** | 2022 | 236 | +20.56% | (actual yr) | +19.17% | +8.75 | 0.82 | -14.15% | +1.45 | 1.061 | 4.28x |
| **H2: Buy Open / Sell R-fix(10:00)** | 2023 | 242 | +15.32% | (actual yr) | +14.26% | +6.15 | 0.26 | -8.10% | +1.89 | 1.331 | 2.60x |
| **H2: Buy Open / Sell R-fix(10:00)** | 2024 | 242 | +41.63% | (actual yr) | +34.80% | +16.32 | 1.94 | -26.81% | +1.55 | 1.290 | 3.60x |
| **H3: Buy Open / Sell R-fix(14:30)** | Full | 720 | +26.12% | +26.17% | +23.21% | +10.61 | 1.01 | -27.09% | +0.96 | 1.160 | 3.49x |
| **H3: Buy Open / Sell R-fix(14:30)** | ex-BSE | 720 | +19.38% | +19.41% | +17.71% | +8.28 | 0.96 | -27.82% | +0.70 | 0.931 | 3.22x |
| **H3: Buy Open / Sell R-fix(14:30)** | ex-2024-09..11 | 662 | +7.53% | +6.91% | +7.26% | +3.81 | 0.80 | -27.09% | +0.28 | 0.468 | 3.34x |
| **H3: Buy Open / Sell R-fix(14:30)** | 2022 | 236 | +20.27% | (actual yr) | +18.92% | +8.66 | 0.84 | -13.91% | +1.46 | 1.042 | 4.27x |
| **H3: Buy Open / Sell R-fix(14:30)** | 2023 | 242 | +15.98% | (actual yr) | +14.83% | +6.39 | 0.26 | -8.00% | +2.00 | 1.380 | 2.60x |
| **H3: Buy Open / Sell R-fix(14:30)** | 2024 | 242 | +43.00% | (actual yr) | +35.77% | +16.72 | 1.94 | -27.09% | +1.59 | 1.321 | 3.61x |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | Full | 720 | +25.95% | +26.00% | +23.07% | +10.55 | 1.01 | -27.01% | +0.96 | 1.154 | 3.49x |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | ex-BSE | 720 | +19.52% | +19.55% | +17.83% | +8.33 | 0.95 | -27.74% | +0.70 | 0.938 | 3.22x |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | ex-2024-09..11 | 662 | +7.69% | +7.06% | +7.41% | +3.87 | 0.80 | -27.01% | +0.28 | 0.476 | 3.35x |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | 2022 | 236 | +20.67% | (actual yr) | +19.27% | +8.80 | 0.83 | -14.25% | +1.45 | 1.061 | 4.28x |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | 2023 | 242 | +15.47% | (actual yr) | +14.39% | +6.21 | 0.26 | -8.12% | +1.91 | 1.339 | 2.60x |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | 2024 | 242 | +42.57% | (actual yr) | +35.47% | +16.60 | 1.95 | -27.01% | +1.58 | 1.310 | 3.60x |

## 2. Three Primary Tests & Companion Benchmarks

| Comparison | Lens | Δ Log-Growth (×242) | SE (×242) | Δ Arith (bp/d) | `p_two` / `p_perm` | `p_one (>0)` | Δ Sell PI (bp) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Primary 1: `H1 vs R0`** | `ex-2024-09..11` | +0.50% | 0.51% | +0.22 | **0.3296** | 0.1665 | +17.69 |
| **Primary 2: `H1 vs H1-rand` (`B=500`)** | `ex-2024-09..11` | +0.15% | — | +0.06 | **0.1577** | — | +3.37 (`p=0.2315`) |
| **Primary 3: `H1 vs H2 (10:00)`** | `ex-2024-09..11` | +0.24% | 0.22% | +0.10 | **0.2651** | 0.1378 | +6.70 |
| Companion: `H1 vs R0` | `Full` | +1.31% | 0.83% | +0.56 | 0.1097 | 0.0686 | +37.44 |
| Companion: `H1 vs R0` | `ex-BSE` | -0.06% | 0.39% | -0.01 | 0.8720 | 0.5622 | +4.97 |
| Companion: `H1 vs H3 (14:30)` | `ex-2024-09..11` | +0.14% | 0.33% | +0.05 | 0.6576 | 0.3353 | +2.68 |
| Companion: `H2 (10:00) vs R0` | `ex-2024-09..11` | +0.26% | 0.41% | +0.12 | 0.5249 | 0.2613 | +10.99 |
| Companion: `H3 (14:30) vs R0` | `ex-2024-09..11` | +0.36% | 0.50% | +0.17 | 0.4611 | 0.2296 | +15.00 |

## 3. Per-Trade Sell Price Improvement & Intraday Cash-Bridge Diagnostics

| Variant | Mean Sell `τ` | Sell Open Fallbacks | Raw Sell PI `ex-ep` (bp) | Mkt-Adj Sell PI `ex-ep` (bp) | Raw Sell PI Full (bp) | Mean / Max Bridge (% NAV) | Min EOD Cash (% NAV) | Neg EOD Cash Days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R0: Buy Open / Sell Open** | open | 1035 | +0.00 | +0.00 | +0.00 | 0.85% / 10.19% | 5.12% | 0 |
| **H1: Buy Open / Sell R-MF (LGBM-owngroup, Primary)** | 1.85 | 58 | +17.69 | -4.16 | +37.44 | 0.82% / 9.72% | 4.99% | 0 |
| **H2: Buy Open / Sell R-fix(10:00)** | 0.07 | 41 | +10.99 | -9.79 | +24.85 | 0.85% / 10.08% | 4.97% | 0 |
| **H3: Buy Open / Sell R-fix(14:30)** | 5.00 | 102 | +15.00 | -7.56 | +37.60 | 0.82% / 9.90% | 5.05% | 0 |
| **H1-MF: Buy Open / Sell R-MF (MF-owngroup, Secondary)** | 1.77 | 51 | +18.87 | -1.46 | +35.42 | 0.82% / 9.66% | 4.96% | 0 |
| **`H1-rand` Mean (`B=500`)** | 1.85 | — | +14.32 | — | +31.64 | — | — | — |

## 4. Artifacts

- [`mft_s6b_summary.json`](file:///D:/quant/research_reframe/l7/mft/results/mft_s6b_summary.json)
- [`mft_s6b_table.csv`](file:///D:/quant/research_reframe/l7/mft/results/mft_s6b_table.csv)
- Elapsed: `41.9s`, RSS: `1.06 GiB`.