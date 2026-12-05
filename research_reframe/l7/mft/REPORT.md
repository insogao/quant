# L7 S6 (`E041` / `I044`, `l7/mft`) — MF-Guided Intraday Execution for Module B Report

- **Verdict (Descriptive / Candidate-Only; 2022–2024 spent):** **`CANDIDATE_MECHANISM_ONLY`**.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/mft/PREREG.md) (`sha256`: `59037fa90eda5a37c4e07a2cf5333af83718c3fc87ac5f09390d9c0f7dbf3236`).
- **OOS Signal Reproduction Check:** `LGBM-owngroup` 3yr daily mean RankIC = `0.06426` (primary); `MF-owngroup` = `0.05970` (secondary), matching `E039`.
- **Primary Test (`R-MF LGBM-owngroup` vs `R-rand`, `B = 500`, `ex-2024-09..11`):**
  - Book-level Log-Growth (`×242`): obs `+6.45%` vs `R-rand` `+6.06%` (**`p_perm = 0.0419`**); Arith obs `+3.43` vs `+3.27 bp/d` (**`p_perm = 0.0419`**).
  - Mechanism-level Per-Trade Price Improvement over `R-rand` (`ex-ep`): **Buys `+9.72 bp`** (`p_perm = 0.0040`), **Sells `+4.44 bp`** (`p_perm = 0.1856`), **Combined `+7.22 bp`** (`p_perm = 0.0140`).
- **Secondary Economic & Delay Tests (`R-MF LGBM-owngroup`, `ex-2024-09..11`, stationary boot `block=20, B=10,000`):**
  - vs `R0 (t+1 open)`: Arith `-0.21 bp/d` (`SE=0.24`, `p_two=0.3935`), Log-Growth `-0.44%/yr` (`p_two=0.4563`).
  - vs `R-fix(10:00)` (ex-ante lowest mean `τ`): Arith `+0.17 bp/d` (`SE=0.15`, `p_two=0.2663`), Log-Growth `+0.44%/yr` (`p_two=0.2343`).

## 1. Opening Three-Lens & Per-Year Returns Table (Module B Primary Orders, Exact Intraday Replay)

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R0: B Primary (t+1 Open)** | Full | 720 | +24.45% | +24.49% | +21.87% | +10.04 | 0.99 | -26.88% | +0.91 | 1.108 | 3.48x |
| **R0: B Primary (t+1 Open)** | ex-BSE | 720 | +19.48% | +19.51% | +17.79% | +8.30 | 0.94 | -27.66% | +0.70 | 0.941 | 3.22x |
| **R0: B Primary (t+1 Open)** | ex-2024-09..11 | 662 | +7.14% | +6.56% | +6.90% | +3.64 | 0.78 | -26.88% | +0.27 | 0.452 | 3.34x |
| **R0: B Primary (t+1 Open)** | 2022 | 236 | +21.03% | (actual yr) | +19.57% | +8.90 | 0.81 | -14.01% | +1.50 | 1.087 | 4.27x |
| **R0: B Primary (t+1 Open)** | 2023 | 242 | +15.73% | (actual yr) | +14.61% | +6.30 | 0.26 | -8.05% | +1.95 | 1.364 | 2.60x |
| **R0: B Primary (t+1 Open)** | 2024 | 242 | +36.87% | (actual yr) | +31.39% | +14.88 | 1.91 | -26.88% | +1.37 | 1.185 | 3.59x |
| **R-fix(10:00) Ex-Ante Best Delay** | Full | 720 | +24.07% | +24.11% | +21.56% | +9.89 | 0.98 | -26.66% | +0.90 | 1.100 | 3.48x |
| **R-fix(10:00) Ex-Ante Best Delay** | ex-BSE | 720 | +17.37% | +17.40% | +16.01% | +7.54 | 0.92 | -27.40% | +0.63 | 0.866 | 3.21x |
| **R-fix(10:00) Ex-Ante Best Delay** | ex-2024-09..11 | 662 | +6.20% | +5.70% | +6.02% | +3.26 | 0.77 | -26.66% | +0.23 | 0.409 | 3.34x |
| **R-fix(10:00) Ex-Ante Best Delay** | 2022 | 236 | +19.26% | (actual yr) | +18.06% | +8.27 | 0.80 | -13.55% | +1.42 | 1.017 | 4.26x |
| **R-fix(10:00) Ex-Ante Best Delay** | 2023 | 242 | +15.03% | (actual yr) | +14.00% | +6.04 | 0.25 | -8.09% | +1.86 | 1.318 | 2.60x |
| **R-fix(10:00) Ex-Ante Best Delay** | 2024 | 242 | +38.46% | (actual yr) | +32.54% | +15.33 | 1.88 | -26.66% | +1.44 | 1.229 | 3.61x |
| **R-MF: LGBM-owngroup (Primary)** | Full | 720 | +24.62% | +24.67% | +22.01% | +10.07 | 0.97 | -26.04% | +0.95 | 1.125 | 3.48x |
| **R-MF: LGBM-owngroup (Primary)** | ex-BSE | 720 | +17.65% | +17.68% | +16.25% | +7.64 | 0.92 | -27.22% | +0.65 | 0.878 | 3.20x |
| **R-MF: LGBM-owngroup (Primary)** | ex-2024-09..11 | 662 | +6.66% | +6.12% | +6.45% | +3.43 | 0.76 | -26.04% | +0.26 | 0.433 | 3.33x |
| **R-MF: LGBM-owngroup (Primary)** | 2022 | 236 | +20.13% | (actual yr) | +18.81% | +8.57 | 0.79 | -13.43% | +1.50 | 1.061 | 4.24x |
| **R-MF: LGBM-owngroup (Primary)** | 2023 | 242 | +14.83% | (actual yr) | +13.82% | +5.97 | 0.26 | -8.12% | +1.83 | 1.300 | 2.60x |
| **R-MF: LGBM-owngroup (Primary)** | 2024 | 242 | +39.56% | (actual yr) | +33.33% | +15.64 | 1.86 | -26.04% | +1.52 | 1.260 | 3.61x |
| **R-MF: MF-owngroup (Secondary)** | Full | 720 | +24.49% | +24.53% | +21.90% | +10.03 | 0.98 | -26.49% | +0.92 | 1.116 | 3.48x |
| **R-MF: MF-owngroup (Secondary)** | ex-BSE | 720 | +17.94% | +17.98% | +16.50% | +7.75 | 0.92 | -27.55% | +0.65 | 0.888 | 3.21x |
| **R-MF: MF-owngroup (Secondary)** | ex-2024-09..11 | 662 | +6.73% | +6.18% | +6.52% | +3.47 | 0.77 | -26.49% | +0.25 | 0.435 | 3.34x |
| **R-MF: MF-owngroup (Secondary)** | 2022 | 236 | +20.84% | (actual yr) | +19.41% | +8.82 | 0.79 | -13.24% | +1.57 | 1.091 | 4.25x |
| **R-MF: MF-owngroup (Secondary)** | 2023 | 242 | +14.93% | (actual yr) | +13.91% | +6.01 | 0.26 | -8.21% | +1.82 | 1.304 | 2.60x |
| **R-MF: MF-owngroup (Secondary)** | 2024 | 242 | +38.15% | (actual yr) | +32.32% | +15.24 | 1.89 | -26.49% | +1.44 | 1.221 | 3.61x |

## 2. Primary & Secondary `R-MF` vs `R-rand` (`B = 500`) & Paired Comparisons (`ex-2024-09..11`)

| Model | Book LogG vs `R-rand` (`p_perm`) | Book Arith vs `R-rand` (`p_perm`) | Buy PI vs `R-rand` (bp, `p`) | Sell PI vs `R-rand` (bp, `p`) | Combined PI vs `R-rand` (bp, `p`) | vs `R0` LogG (`p2`) | vs `R-fix(10:00)` LogG (`p2`) |
|---|---|---|---:|---:|---:|---:|---:|
| **`LGBM-owngroup` (Primary)** | +0.39% (**0.0419**) | +0.16bp/d (**0.0419**) | +9.72 (0.0040) | +4.44 (0.1856) | +7.22 (**0.0140**) | -0.44% (0.4563) | +0.44% (0.2343) |
| **`MF-owngroup` (Secondary)** | +0.45% (**0.0120**) | +0.19bp/d (**0.0120**) | +7.73 (0.0200) | +4.58 (0.1756) | +6.24 (**0.0200**) | -0.38% (0.4963) | +0.50% (0.1327) |

## 3. All Rules Comparison: Per-Trade Price Improvement (vs `t+1` Open) & Book Performance (`ex-2024-09..11`)

| Rule | Mean `τ` (B/S) | Open Fallbacks | Buy PI (bp) | Sell PI (bp) | Comb PI (bp) | Mkt-Adj Buy / Sell PI (bp) | `ex-ep` CAGR | `ex-ep` LogG (×242) | `ex-ep` MDD | `ex-ep` Calmar | Full CAGR | ex-BSE CAGR |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **R0 (t+1 Open)** | open | 2,170 | +0.00 | +0.00 | +0.00 | +0.00 / +0.00 | +7.14% | +6.90% | -26.9% | +0.27 | +24.45% | +19.48% |
| **R-fix(10:00)** | 0.02/0.07 | 59 | -31.28 | +11.42 | -11.04 | -13.88 / -9.53 | +6.20% | +6.02% | -26.7% | +0.23 | +24.07% | +17.37% |
| **R-fix(10:30)** | 1.03/1.08 | 72 | -36.19 | +17.57 | -10.70 | -16.46 / -6.09 | +6.16% | +5.98% | -26.5% | +0.23 | +24.45% | +17.12% |
| **R-fix(11:00)** | 2.04/2.06 | 80 | -43.13 | +23.33 | -11.63 | -17.79 / -6.01 | +5.90% | +5.73% | -26.4% | +0.22 | +24.03% | +16.88% |
| **R-fix(13:30)** | 3.02/3.05 | 99 | -37.36 | +17.58 | -11.32 | -20.44 / -7.99 | +5.85% | +5.69% | -26.2% | +0.22 | +24.20% | +17.14% |
| **R-fix(14:00)** | 4.01/4.04 | 119 | -27.42 | +15.90 | -6.89 | -14.94 / -9.14 | +6.50% | +6.30% | -26.0% | +0.25 | +24.71% | +17.57% |
| **R-fix(14:30)** | 5.00/5.00 | 165 | -25.77 | +15.57 | -6.17 | -18.17 / -6.98 | +6.43% | +6.23% | -26.1% | +0.25 | +24.24% | +17.62% |
| **R-MF (LGBM-owngroup, Primary)** | 2.08/1.86 | 98 | -21.14 | +18.91 | -2.16 | -9.32 / -3.06 | +6.66% | +6.45% | -26.0% | +0.26 | +24.62% | +17.65% |
| **R-MF (MF-owngroup, Secondary)** | 2.04/1.77 | 93 | -23.28 | +19.30 | -3.09 | -11.41 / -0.98 | +6.73% | +6.52% | -26.5% | +0.25 | +24.49% | +17.94% |

## 4. `R-MF (LGBM-owngroup)` Fill-Time (`τ`) Distribution

| Fill `τ` | Buy Share | Sell Share |
|---|---:|---:|
| `10:00` | 34.6% | 34.8% |
| `10:30` | 15.2% | 19.8% |
| `11:00` | 10.0% | 9.9% |
| `13:30` | 6.5% | 4.9% |
| `14:00` | 4.3% | 4.3% |
| `14:30` | 25.8% | 20.7% |
| `open_fallback` | 3.5% | 5.6% |

## 5. Artifacts

- [`mft_summary.json`](file:///D:/quant/research_reframe/l7/mft/results/mft_summary.json)
- [`mft_rules_table.csv`](file:///D:/quant/research_reframe/l7/mft/results/mft_rules_table.csv)
- [`oos_tau_ranks_b_orders.parquet`](file:///D:/quant/research_reframe/l7/mft/results/oos_tau_ranks_b_orders.parquet)
- [`fill_bars_b_orders.parquet`](file:///D:/quant/research_reframe/l7/mft/results/fill_bars_b_orders.parquet)
- Eval elapsed: `75.5s`, RSS: `1.07 GiB`.
