# L7 Module A (I025 / E020) — Top-Tail LambdaRank Target Report

- **Verdict:** **`FAIL`** (`2022–2024` is spent; any pass is a **candidate**, not a finding. Stock one-shot test order: Module A if A passes, else Module B if B passes, else none).
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/A/PREREG.md) (`sha256`: `615228e76d98d9cb7330f8a3c8af0d33a701df307d3a40d4a51eea8926b51cd2`).
- **Six acknowledged selection channels:** (1) `C1_POS` selected on 2022–2024; (2) `V4` selected on 2022–2024; (3) `E019` motivated A and B; (4) B's top-N context; (5) lens choices; (6) reviewer edits in synthesis v0.2.
- **Arms:** `A0` = 5-seed retrained `C1_POS` (L2 on cross-sectional rank); `A1` = 5-seed LambdaRank (5 tail-refined grades `[0-50, 50-80, 80-95, 95-99, 99-100]`, `label_gain=[0,1,2,4,8]`, intact whole-day subsampling, frozen `A0` HP cell per fold); `A1x` = buyable-only grades; `A2` = top-decile binary `xentropy`; `A3` = `hold_resid10` LambdaRank with 11-day purge (**marked as using validation-selected horizon `H=10`**).

## 1. Three-Lens & Per-Year Returns Summary

### 1.1 V4 Ledger Net Returns (`Full`, `ex-BSE`, `ex-2024-09..11`, Per Year)

| Variant | Lens / Year | Days | Net Ann | MDD | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|
| **A0 (V4 Net)** | Full | 720 | +22.88% | -35.89% | 0.829 | 17.96x |
| **A0 (V4 Net)** | ex-BSE | 720 | +8.20% | -37.39% | 0.420 | 17.57x |
| **A0 (V4 Net)** | ex-2024-09..11 | 662 | -5.09% | -35.89% | -0.067 | 17.67x |
| **A0 (V4 Net)** | 2022 | 236 | +15.37% | -27.38% | 0.697 | 19.20x |
| **A0 (V4 Net)** | 2023 | 242 | +2.14% | -13.93% | 0.226 | 16.90x |
| **A0 (V4 Net)** | 2024 | 242 | +57.22% | -35.74% | 1.240 | 17.80x |
| **A1 (V4 Net)** | Full | 720 | -38.53% | -80.47% | -1.812 | 11.07x |
| **A1 (V4 Net)** | ex-BSE | 720 | -44.38% | -82.63% | -2.480 | 10.46x |
| **A1 (V4 Net)** | ex-2024-09..11 | 662 | -47.32% | -81.67% | -2.546 | 11.25x |
| **A1 (V4 Net)** | 2022 | 236 | -62.77% | -61.26% | -3.596 | 14.60x |
| **A1 (V4 Net)** | 2023 | 242 | -20.21% | -27.92% | -0.940 | 11.33x |
| **A1 (V4 Net)** | 2024 | 242 | -22.79% | -39.21% | -0.832 | 7.36x |
| **A1x (V4 Net)** | Full | 720 | -36.47% | -83.01% | -1.157 | 14.45x |
| **A1x (V4 Net)** | ex-BSE | 720 | -44.42% | -84.36% | -1.756 | 14.30x |
| **A1x (V4 Net)** | ex-2024-09..11 | 662 | -49.72% | -83.84% | -2.090 | 14.37x |
| **A1x (V4 Net)** | 2022 | 236 | -50.13% | -50.24% | -2.209 | 15.59x |
| **A1x (V4 Net)** | 2023 | 242 | -23.99% | -33.82% | -0.820 | 14.74x |
| **A1x (V4 Net)** | 2024 | 242 | -32.77% | -57.56% | -0.720 | 13.05x |
| **A2 (V4 Net)** | Full | 720 | -33.96% | -75.58% | -1.885 | 7.08x |
| **A2 (V4 Net)** | ex-BSE | 720 | -37.08% | -75.64% | -2.447 | 6.63x |
| **A2 (V4 Net)** | ex-2024-09..11 | 662 | -42.63% | -77.02% | -2.655 | 7.45x |
| **A2 (V4 Net)** | 2022 | 236 | -60.22% | -58.13% | -3.576 | 11.92x |
| **A2 (V4 Net)** | 2023 | 242 | -24.10% | -26.89% | -1.496 | 6.72x |
| **A2 (V4 Net)** | 2024 | 242 | -5.79% | -25.00% | -0.213 | 2.71x |
| **A3 (V4 Net)** | Full | 720 | -35.23% | -76.59% | -1.645 | 13.21x |
| **A3 (V4 Net)** | ex-BSE | 720 | -38.60% | -78.97% | -1.988 | 12.72x |
| **A3 (V4 Net)** | ex-2024-09..11 | 662 | -43.50% | -77.78% | -2.317 | 13.08x |
| **A3 (V4 Net)** | 2022 | 236 | -55.54% | -54.27% | -2.977 | 14.24x |
| **A3 (V4 Net)** | 2023 | 242 | -23.51% | -30.25% | -1.306 | 13.04x |
| **A3 (V4 Net)** | 2024 | 242 | -20.83% | -35.86% | -0.708 | 12.36x |

### 1.2 H=5 Sleeves Top-50 Cost-Free Gross Returns (`Full`, `ex-BSE`, `ex-2024-09..11`, Per Year)

| Variant | Lens / Year | Days | Net Ann | MDD | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|
| **A0 (H5 Sleeves Gross)** | Full | 720 | +51.86% | -30.97% | 1.503 | 46.22x |
| **A0 (H5 Sleeves Gross)** | ex-BSE | 720 | +22.51% | -33.61% | 0.880 | 46.19x |
| **A0 (H5 Sleeves Gross)** | ex-2024-09..11 | 662 | +12.15% | -30.97% | 0.569 | 46.13x |
| **A0 (H5 Sleeves Gross)** | 2022 | 236 | +10.47% | -30.97% | 0.525 | 47.08x |
| **A0 (H5 Sleeves Gross)** | 2023 | 242 | +22.77% | -11.10% | 1.747 | 46.05x |
| **A0 (H5 Sleeves Gross)** | 2024 | 242 | +156.18% | -30.01% | 2.286 | 45.56x |
| **A1 (H5 Sleeves Gross)** | Full | 720 | -43.28% | -89.48% | -1.465 | 42.58x |
| **A1 (H5 Sleeves Gross)** | ex-BSE | 720 | -52.41% | -90.60% | -2.126 | 42.22x |
| **A1 (H5 Sleeves Gross)** | ex-2024-09..11 | 662 | -57.03% | -89.29% | -2.642 | 42.64x |
| **A1 (H5 Sleeves Gross)** | 2022 | 236 | -62.68% | -60.96% | -3.505 | 41.85x |
| **A1 (H5 Sleeves Gross)** | 2023 | 242 | -30.88% | -41.28% | -1.096 | 44.27x |
| **A1 (H5 Sleeves Gross)** | 2024 | 242 | -29.97% | -61.97% | -0.584 | 41.62x |
| **A1x (H5 Sleeves Gross)** | Full | 720 | -39.30% | -87.80% | -1.161 | 45.78x |
| **A1x (H5 Sleeves Gross)** | ex-BSE | 720 | -47.54% | -88.10% | -1.714 | 45.56x |
| **A1x (H5 Sleeves Gross)** | ex-2024-09..11 | 662 | -54.05% | -87.29% | -2.267 | 45.61x |
| **A1x (H5 Sleeves Gross)** | 2022 | 236 | -49.73% | -48.57% | -2.105 | 46.57x |
| **A1x (H5 Sleeves Gross)** | 2023 | 242 | -30.50% | -41.67% | -1.034 | 45.77x |
| **A1x (H5 Sleeves Gross)** | 2024 | 242 | -36.30% | -66.56% | -0.716 | 45.01x |
| **A2 (H5 Sleeves Gross)** | Full | 720 | -33.44% | -84.89% | -0.999 | 38.62x |
| **A2 (H5 Sleeves Gross)** | ex-BSE | 720 | -47.81% | -88.06% | -2.030 | 37.35x |
| **A2 (H5 Sleeves Gross)** | ex-2024-09..11 | 662 | -51.73% | -85.40% | -2.300 | 38.56x |
| **A2 (H5 Sleeves Gross)** | 2022 | 236 | -61.09% | -59.13% | -3.402 | 40.16x |
| **A2 (H5 Sleeves Gross)** | 2023 | 242 | -41.50% | -49.13% | -1.681 | 40.01x |
| **A2 (H5 Sleeves Gross)** | 2024 | 242 | +27.87% | -42.13% | 0.769 | 35.72x |
| **A3 (H5 Sleeves Gross)** | Full | 720 | -32.97% | -81.75% | -1.225 | 41.08x |
| **A3 (H5 Sleeves Gross)** | ex-BSE | 720 | -41.38% | -84.83% | -1.792 | 40.18x |
| **A3 (H5 Sleeves Gross)** | ex-2024-09..11 | 662 | -47.13% | -81.51% | -2.222 | 41.05x |
| **A3 (H5 Sleeves Gross)** | 2022 | 236 | -59.94% | -58.15% | -3.178 | 42.78x |
| **A3 (H5 Sleeves Gross)** | 2023 | 242 | -34.77% | -41.68% | -1.838 | 41.19x |
| **A3 (H5 Sleeves Gross)** | 2024 | 242 | +13.79% | -35.85% | 0.538 | 39.31x |

## 2. Reproduction Gate (A0 vs Frozen `C1_POS`, Hard Stop at `0.005`)

| Fold | Val Year | Frozen `C1_POS` IC | `A0` Seed 0 IC | `A0` 5-Seed IC | `|Diff|` (5-Seed) | Status |
|---:|---:|---:|---:|---:|---:|---|
| 2023 | 2022 | 0.11838 | nan | 0.11952 | 0.00114 | **PASS** |
| 2024 | 2023 | 0.10516 | nan | 0.10561 | 0.00045 | **PASS** |
| 2025 | 2024 | 0.11297 | nan | 0.11486 | 0.00189 | **PASS** |

## 3. Primary Tests (`Holm m=2`, `ex-2024-09..11`, Paired Stationary Bootstrap Block=20, B=10,000)

| Test | Portfolio | `A1` Excess (bp/d) | `A0` Excess (bp/d) | `A1 − A0` (bp/d) | Boot SE (bp/d) | Realized MDE80 | Paired `ρ` | Raw 2-sided `p` | Holm `p` | Full-Sample `Δ` (bp/d, `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **P-A1** | H=5 Sleeves Gross Top-50 | -31.16 | +8.70 | **-39.86** | 6.39 | 17.90 | -0.077 | 0.0001 | **0.0002** | -40.89 (`p=0.0002`) |
| **P-A2** | V4 Ledger Net | -21.63 | +3.18 | **-24.81** | 6.95 | 19.46 | -0.135 | 0.0003 | **0.0003** | -29.70 (`p=0.0002`) |

- **Gate Verdict:** Both positive = `False`; At least one `p_Holm < 0.05` = `True` -> **`FAIL`**.

## 4. Arm Comparison: IC, NDCG@50, Decile Asymmetry, `ex-BSE` & Entry-Block Rate

| Arm | Daily Rank IC | NDCG@50 | `ex-ep` `D10−EW` (bp/d) | `ex-ep` `EW−D1` (bp/d) | Top Share | H5 Slv `ex-ep` (Full / `ex-BSE`) | V4 Net `ex-ep` (Full / `ex-BSE`) | V4 Entry Block Rate | H5 Slv Entry Block Rate |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| **A0** | 0.11189 | 0.1233 | +9.51 | +22.22 | 30.0% | +8.70 / +7.16 | +3.18 / +3.25 | 0.53% (14) | 0.51% (172) |
| **A1** | -0.06144 | 0.1809 | -10.98 | +0.37 | n/a (D10<D1) | -31.16 / -31.65 | -21.63 / -22.19 | 9.96% (229) | 7.60% (2547) |
| **A1x** | -0.06442 | 0.1574 | -11.17 | +0.65 | n/a (D10<D1) | -28.05 / -26.82 | -22.18 / -22.18 | 1.68% (41) | 1.35% (453) |
| **A2** | -0.07582 | 0.1827 | -8.91 | -1.89 | n/a (D10<D1) | -26.33 / -28.06 | -19.18 / -18.50 | 13.80% (220) | 8.35% (2794) |
| **A3 (val-selected H10)** | -0.05869 | 0.1626 | -10.90 | +0.03 | n/a (D10<D1) | -22.87 / -24.76 | -18.16 / -18.56 | 6.69% (163) | 4.96% (1660) |

## 4.1 Mechanism Diagnosis: Right-Tail Convexity Selects Volatility (Lottery Effect)

Because `P(R > c) = 1 - Φ((c - μ) / σ)` is strictly increasing in volatility `σ` for any high right-tail threshold `c` (top 1%, top 5%, top 10%), and because `[0–50%)` assigns flat gain `0` regardless of left-tail depth, convex right-tail objectives (`A1/A1x/A3` LambdaRank with `label_gain=[0,1,2,4,8]` and `A2` top-decile `xentropy`) invert the China A-share low-volatility anomaly (`corr(A0, vol20) < 0` -> `corr(A1/A2, vol20) > 0`): they successfully boost D10 right-tail `q95(5d)` (and `NDCG@50` on right-tail grades), while absorbing severe left-tail `q05(5d)` and strongly negative mean returns.

| Arm | `corr(pred, vol20)` | D10 Mean `vol20` | D10 `q95(5d)` | D10 `q05(5d)` | D10 Mean `5d` (`hold_resid5`) |
|---|---:|---:|---:|---:|---:|
| **A0** | -0.569 | 2.06% | +8.35% | -5.54% | +0.527% |
| **A1** | +0.541 | 4.68% | +17.60% | -14.15% | -0.312% |
| **A1x** | +0.537 | 4.65% | +17.36% | -14.03% | -0.354% |
| **A2** | +0.716 | 4.74% | +17.50% | -13.87% | -0.205% |
| **A3** | +0.490 | 4.43% | +16.21% | -13.50% | -0.370% |

## 5. Descriptive Top-N Curve (Cost-Free H=5 Sleeves Excess over `EW_univ`, `ex-2024-09..11` [Full] bp/d)

| Top-N | `A0` (L2) | `A1` (LambdaRank) | `A1x` (Buyable) | `A2` (XEntropy) | `A3` (H10, val-sel) | `A1 − A0` (`ex-ep`) |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | +8.22 [+16.69] | -37.40 [-31.98] | -28.96 [-21.24] | -32.55 [-24.03] | -22.13 [-16.51] | -45.62 |
| 50 | +8.70 [+16.22] | -31.16 [-24.67] | -28.05 [-21.37] | -26.33 [-17.81] | -22.87 [-18.41] | -39.86 |
| 100 | +9.07 [+14.73] | -25.34 [-19.17] | -23.91 [-17.49] | -20.53 [-12.07] | -21.94 [-17.81] | -34.42 |
| 200 | +9.05 [+12.72] | -19.61 [-13.81] | -18.24 [-13.08] | -16.17 [-9.07] | -18.54 [-15.17] | -28.66 |
| 500 | +8.15 [+9.50] | -12.80 [-9.33] | -12.30 [-9.40] | -10.75 [-7.12] | -12.61 [-10.15] | -20.95 |

## 6. Five-Toggle Exact Shapley Attribution (`H=10`, `ex-2024-09..11`, Reused from `l7/diag`)

Total translation loss (Ideal Gross -> Net V4): `A0 = +6.62 bp/d` (`+9.46 -> +2.84`); `A1 = +1.50 bp/d` (`-19.07 -> -20.56`).

| Toggle Channel | `A0` Loss (bp/d ± SE) | `A0` Share | `A1` Loss (bp/d ± SE) | `A1` Share | `A1 − A0` Loss Δ |
|---|---:|---:|---:|---:|---:|
| `T1_feasibility` | +1.74 (±0.52) | 26.3% | -1.88 (±1.87) | -125.5% | -3.62 |
| `T2_review_sampling` | +0.72 (±2.98) | 10.8% | +6.54 (±2.79) | 436.1% | +5.82 |
| `T3_buffer` | -1.16 (±0.52) | -17.5% | -0.94 (±0.92) | -62.6% | +0.22 |
| `T4_lots_cash` | +0.33 (±1.76) | 5.0% | -11.15 (±2.86) | -743.6% | -11.48 |
| `T5_costs` | +4.99 (±0.22) | 75.4% | +8.93 (±1.23) | 595.5% | +3.94 |

## 7. Artifacts

- [`a_summary.json`](file:///D:/quant/research_reframe/l7/A/results/a_summary.json)
- Predictions directory: [`predictions/`](file:///D:/quant/research_reframe/l7/A/results/predictions)
- Elapsed: `264.7s`, RSS: `2.15 GiB`.
