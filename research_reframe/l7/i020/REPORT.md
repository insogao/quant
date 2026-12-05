# L7 Idea I020 Report: Volatility-Scaled Intraday Take-Profit Limit Sell

- **Pre-Registration:** [PREREG.md](file:///D:/quant/research_reframe/l7/i020/PREREG.md) (verified 100% aligned with study spec prior to execution; zero mismatches).
- **Fixed Primary Verdict:** **`NEGATIVE`** (`V0 / Parkinson-20 / sqrt / 5m`: max contiguous `>=3` adjacent `k` positive in all 3 years simultaneously = `0` under conservative fill `[]`, `0` under stress fill `[]`).
- **Scope & Data Boundary:** Validation `2022-01-12`–`2024-12-31` (`720` ledger days, `672` `C1_POS` signal days; daily lookback `2020-01-02`–`2024-12-31`; QDC 1m minute data `2021`–`2024.parquet`). **Zero reads `>= 2025-01-01` or `>= 2026-10-01`** (asserted on load); zero bar interpolation; CPU-only; elapsed `256.3s`; peak RSS `2.921 GiB` (`<= 5.0 GiB`). `decision_v3.py` unmodified (SHA-256 `5a99ee85ff597d76…`); `D:\quant\qmt` untouched.

## 1. Net Returns Table: Time-Exit vs Fixed Primary Rule (V0, Parkinson-20, `sqrt`, `5m`)

Baseline **V0 Time-Exit** (`decision_v3.py` `H=5`, `2N=100` buffer, canonical tick-adjusted costs; exact reproduction `max |Δ NAV| = 0.00e+00` vs unmodified `decision_v3.py`) compared against the pre-registered Primary rule (**Parkinson-20**, `sqrt(h)` scaling, **5-minute bars**) across all 6 multipliers `k ∈ {0.5, 0.75, 1.0, 1.5, 2.0, 3.0}` under both **Conservative** and **Stress** fill rules. Freed cash earns `0%` until the next scheduled `H=5` rebalance.

### 1.1 Primary — Conservative Fill (`high_5m >= L_raw + 0.01`, `vol_5m > 0`)

| Strategy / `k` | Period | Days | Net Ann | Δ Net Ann | Net MDD | Net Sharpe | Ann. Turnover | Mean Cash |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V0 Time-Exit** | **ALL** | 720 | **+25.00%** | — | -37.29% | **0.843** | 31.88x | 2.70% |
| V0 Time-Exit | 2022 | 236 | -4.16% | — | -31.48% | -0.031 | 32.74x | 3.74% |
| V0 Time-Exit | 2023 | 242 | +0.06% | — | -15.05% | 0.071 | 29.57x | 1.84% |
| V0 Time-Exit | 2024 | 242 | +102.34% | — | -35.62% | 1.694 | 33.35x | 2.55% |
| **TP `k=0.5`** | **ALL** | 720 | **-25.84%** | **-50.85 pp** | -62.62% | **-1.302** | 39.55x | 51.29% |
| TP `k=0.5` | 2022 | 236 | -26.60% | -22.44 pp | -30.63% | -1.531 | 40.27x | 52.72% |
| TP `k=0.5` | 2023 | 242 | -20.97% | -21.04 pp | -23.82% | -2.508 | 38.95x | 46.05% |
| TP `k=0.5` | 2024 | 242 | -29.72% | -132.06 pp | -37.73% | -1.021 | 39.46x | 55.12% |
| **TP `k=0.75`** | **ALL** | 720 | **-18.05%** | **-43.05 pp** | -54.08% | **-0.795** | 38.03x | 42.99% |
| TP `k=0.75` | 2022 | 236 | -20.02% | -15.85 pp | -29.36% | -1.027 | 38.77x | 44.24% |
| TP `k=0.75` | 2023 | 242 | -16.05% | -16.12 pp | -21.27% | -1.711 | 36.38x | 36.16% |
| TP `k=0.75` | 2024 | 242 | -18.08% | -120.42 pp | -33.65% | -0.489 | 38.94x | 48.59% |
| **TP `k=1`** | **ALL** | 720 | **-12.63%** | **-37.64 pp** | -48.87% | **-0.475** | 36.62x | 35.51% |
| TP `k=1` | 2022 | 236 | -15.47% | -11.31 pp | -29.25% | -0.697 | 37.67x | 36.60% |
| TP `k=1` | 2023 | 242 | -12.69% | -12.75 pp | -19.93% | -1.228 | 34.24x | 28.64% |
| TP `k=1` | 2024 | 242 | -9.71% | -112.05 pp | -32.83% | -0.160 | 37.96x | 41.33% |
| **TP `k=1.5`** | **ALL** | 720 | **-2.30%** | **-27.31 pp** | -42.60% | **0.032** | 34.70x | 24.01% |
| TP `k=1.5` | 2022 | 236 | -8.53% | -4.37 pp | -29.10% | -0.275 | 35.60x | 23.92% |
| TP `k=1.5` | 2023 | 242 | -7.57% | -7.63 pp | -18.27% | -0.631 | 31.90x | 18.10% |
| TP `k=1.5` | 2024 | 242 | +10.10% | -92.24 pp | -34.03% | 0.449 | 36.62x | 30.02% |
| **TP `k=2`** | **ALL** | 720 | **+5.53%** | **-19.47 pp** | -39.42% | **0.335** | 33.41x | 16.67% |
| TP `k=2` | 2022 | 236 | -6.08% | -1.91 pp | -29.75% | -0.139 | 34.19x | 16.34% |
| TP `k=2` | 2023 | 242 | -4.96% | -5.02 pp | -17.46% | -0.357 | 30.73x | 12.05% |
| TP `k=2` | 2024 | 242 | +31.28% | -71.06 pp | -34.20% | 0.916 | 35.33x | 21.62% |
| **TP `k=3`** | **ALL** | 720 | **+17.19%** | **-7.82 pp** | -37.10% | **0.695** | 32.39x | 9.53% |
| TP `k=3` | 2022 | 236 | -4.12% | +0.04 pp | -30.35% | -0.039 | 33.26x | 9.53% |
| TP `k=3` | 2023 | 242 | -0.43% | -0.50 pp | -15.71% | 0.028 | 29.85x | 7.17% |
| TP `k=3` | 2024 | 242 | +67.74% | -34.60 pp | -34.59% | 1.469 | 34.08x | 11.89% |

### 1.2 Primary Stress Confirmation — Stress Fill (plus next consecutive 5m bar `high_5m >= L_raw`, `vol_5m > 0`)

| Strategy / `k` | Period | Days | Net Ann | Δ Net Ann | Net MDD | Net Sharpe | Ann. Turnover | Mean Cash |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V0 Time-Exit** | **ALL** | 720 | **+25.00%** | — | -37.29% | **0.843** | 31.88x | 2.70% |
| V0 Time-Exit | 2022 | 236 | -4.16% | — | -31.48% | -0.031 | 32.74x | 3.74% |
| V0 Time-Exit | 2023 | 242 | +0.06% | — | -15.05% | 0.071 | 29.57x | 1.84% |
| V0 Time-Exit | 2024 | 242 | +102.34% | — | -35.62% | 1.694 | 33.35x | 2.55% |
| **TP `k=0.5`** | **ALL** | 720 | **-28.42%** | **-53.42 pp** | -66.16% | **-1.462** | 38.89x | 48.64% |
| TP `k=0.5` | 2022 | 236 | -29.58% | -25.42 pp | -31.36% | -1.739 | 39.53x | 49.69% |
| TP `k=0.5` | 2023 | 242 | -23.67% | -23.73 pp | -26.30% | -2.752 | 38.29x | 42.59% |
| TP `k=0.5` | 2024 | 242 | -31.78% | -134.12 pp | -39.53% | -1.122 | 38.87x | 53.68% |
| **TP `k=0.75`** | **ALL** | 720 | **-21.70%** | **-46.70 pp** | -59.01% | **-0.998** | 37.37x | 40.22% |
| TP `k=0.75` | 2022 | 236 | -23.38% | -19.22 pp | -30.06% | -1.229 | 38.30x | 41.51% |
| TP `k=0.75` | 2023 | 242 | -19.49% | -19.55 pp | -24.53% | -2.040 | 35.55x | 32.51% |
| TP `k=0.75` | 2024 | 242 | -22.21% | -124.55 pp | -36.09% | -0.660 | 38.28x | 46.66% |
| **TP `k=1`** | **ALL** | 720 | **-16.00%** | **-41.00 pp** | -53.12% | **-0.632** | 36.17x | 33.03% |
| TP `k=1` | 2022 | 236 | -18.78% | -14.62 pp | -30.36% | -0.872 | 37.20x | 33.84% |
| TP `k=1` | 2023 | 242 | -15.24% | -15.30 pp | -22.16% | -1.473 | 33.85x | 26.04% |
| TP `k=1` | 2024 | 242 | -13.98% | -116.32 pp | -34.28% | -0.301 | 37.48x | 39.22% |
| **TP `k=1.5`** | **ALL** | 720 | **-5.00%** | **-30.00 pp** | -45.31% | **-0.076** | 34.30x | 22.04% |
| TP `k=1.5` | 2022 | 236 | -11.57% | -7.40 pp | -29.63% | -0.416 | 35.13x | 21.67% |
| TP `k=1.5` | 2023 | 242 | -9.32% | -9.38 pp | -19.80% | -0.775 | 31.64x | 16.15% |
| TP `k=1.5` | 2024 | 242 | +6.73% | -95.61 pp | -34.03% | 0.360 | 36.14x | 28.28% |
| **TP `k=2`** | **ALL** | 720 | **+1.92%** | **-23.08 pp** | -42.59% | **0.205** | 33.19x | 15.42% |
| TP `k=2` | 2022 | 236 | -8.17% | -4.00 pp | -30.48% | -0.229 | 34.03x | 15.23% |
| TP `k=2` | 2023 | 242 | -7.28% | -7.34 pp | -19.16% | -0.553 | 30.53x | 10.80% |
| TP `k=2` | 2024 | 242 | +24.02% | -78.32 pp | -34.68% | 0.760 | 35.02x | 20.22% |
| **TP `k=3`** | **ALL** | 720 | **+14.92%** | **-10.08 pp** | -38.52% | **0.626** | 32.27x | 8.74% |
| TP `k=3` | 2022 | 236 | -5.45% | -1.29 pp | -30.52% | -0.093 | 33.19x | 8.72% |
| TP `k=3` | 2023 | 242 | -2.21% | -2.27 pp | -16.86% | -0.112 | 29.74x | 6.47% |
| TP `k=3` | 2024 | 242 | +63.37% | -38.98 pp | -35.02% | 1.398 | 33.91x | 11.03% |

### 1.3 Primary Curve Summary: Δ Net Annualized Return vs V0 Time-Exit (pp)

| Fill Rule | `k` | ALL (2022–2024) | 2022 | 2023 | 2024 | All 3 Yrs > 0? |
|---|---:|---:|---:|---:|---:|:---:|
| `conservative` | `0.5` | **-50.85 pp** | -22.44 pp | -21.04 pp | -132.06 pp | NO |
| `conservative` | `0.75` | **-43.05 pp** | -15.85 pp | -16.12 pp | -120.42 pp | NO |
| `conservative` | `1` | **-37.64 pp** | -11.31 pp | -12.75 pp | -112.05 pp | NO |
| `conservative` | `1.5` | **-27.31 pp** | -4.37 pp | -7.63 pp | -92.24 pp | NO |
| `conservative` | `2` | **-19.47 pp** | -1.91 pp | -5.02 pp | -71.06 pp | NO |
| `conservative` | `3` | **-7.82 pp** | +0.04 pp | -0.50 pp | -34.60 pp | NO |
| `stress` | `0.5` | **-53.42 pp** | -25.42 pp | -23.73 pp | -134.12 pp | NO |
| `stress` | `0.75` | **-46.70 pp** | -19.22 pp | -19.55 pp | -124.55 pp | NO |
| `stress` | `1` | **-41.00 pp** | -14.62 pp | -15.30 pp | -116.32 pp | NO |
| `stress` | `1.5` | **-30.00 pp** | -7.40 pp | -9.38 pp | -95.61 pp | NO |
| `stress` | `2` | **-23.08 pp** | -4.00 pp | -7.34 pp | -78.32 pp | NO |
| `stress` | `3` | **-10.08 pp** | -1.29 pp | -2.27 pp | -38.98 pp | NO |

![Primary Curve](D:/quant/research_reframe/l7/i020/results/primary_curve_v0_parkinson20_sqrt_5m.png)

## 2. Primary Trade-Level Diagnostics by Year (Fill Rate, Capture, Opportunity Cost)

Diagnostics are descriptive (not the verdict criterion). For each TP-filled trade, `P_sched` is the deterministic counterfactual adjusted open exit price under V0's `2N=100` rank-buffer retention rule (`P_H` is the initial `entry_idx + H` open). **Capture vs Sched** = `mean((P_TP − P_sched) / P0)`. **Higher at Sched** = fraction of TP-filled trades where `P_sched > P_TP` (diagnostic: "price higher at scheduled exit after a TP fill"), with **Cond. Missed Gain** = `mean((P_sched − P_TP) / P0 | P_sched > P_TP)`.

### 2.1 V0 Primary (`parkinson_20`, `sqrt`, `5m`, `conservative`)

| `k` | Period | Closed | TP Fills | Fill Rate | Mean TP Hold (d) | Mean TP Gross Ret | Capture vs Sched (`Δ/P0`) | Rel. Capture (`P_TP/P_sched−1`) | Capture vs `H` (`Δ/P0`) | Higher at Sched (Diag.) | Cond. Missed Gain |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5` | **ALL** | 5899 | 4297 | **72.84%** | 1.71 | +1.43% | **-2.22%** | -1.24% | -1.84% | 56.41% | 7.00% |
| `0.5` | 2022 | 1949 | 1480 | 75.94% | 1.65 | +1.36% | -1.16% | -0.71% | -0.99% | 57.50% | 4.84% |
| `0.5` | 2023 | 1937 | 1332 | 68.77% | 2.00 | +0.97% | -0.88% | -0.66% | -0.70% | 54.13% | 3.70% |
| `0.5` | 2024 | 2013 | 1485 | 73.77% | 1.52 | +1.93% | -4.47% | -2.30% | -3.73% | 57.37% | 11.94% |
| `0.75` | **ALL** | 5621 | 3620 | **64.40%** | 1.86 | +2.21% | **-2.20%** | -1.15% | -1.80% | 56.24% | 7.12% |
| `0.75` | 2022 | 1866 | 1249 | 66.93% | 1.80 | +2.07% | -0.85% | -0.43% | -0.81% | 55.72% | 4.56% |
| `0.75` | 2023 | 1798 | 1045 | 58.12% | 2.22 | +1.48% | -0.85% | -0.61% | -0.71% | 54.93% | 3.73% |
| `0.75` | 2024 | 1957 | 1326 | 67.76% | 1.63 | +2.93% | -4.52% | -2.25% | -3.60% | 57.77% | 11.98% |
| `1` | **ALL** | 5382 | 2974 | **55.26%** | 1.98 | +3.02% | **-2.29%** | -1.18% | -1.89% | 55.72% | 7.41% |
| `1` | 2022 | 1805 | 1013 | 56.12% | 1.84 | +2.76% | -0.71% | -0.32% | -0.68% | 55.18% | 4.46% |
| `1` | 2023 | 1685 | 815 | 48.37% | 2.46 | +2.02% | -0.84% | -0.58% | -0.77% | 54.36% | 3.87% |
| `1` | 2024 | 1892 | 1146 | 60.57% | 1.76 | +3.96% | -4.71% | -2.36% | -3.75% | 57.16% | 12.31% |
| `1.5` | **ALL** | 5039 | 1973 | **39.15%** | 2.17 | +4.79% | **-2.43%** | -1.33% | -1.97% | 53.88% | 8.26% |
| `1.5` | 2022 | 1694 | 632 | 37.31% | 2.11 | +4.32% | -0.34% | +0.10% | -0.47% | 50.00% | 4.80% |
| `1.5` | 2023 | 1566 | 508 | 32.44% | 2.76 | +3.16% | -0.79% | -0.47% | -0.78% | 50.39% | 4.45% |
| `1.5` | 2024 | 1779 | 833 | 46.82% | 1.85 | +6.15% | -5.01% | -2.92% | -3.83% | 58.94% | 12.47% |
| `2` | **ALL** | 4842 | 1316 | **27.18%** | 2.38 | +6.88% | **-2.80%** | -1.56% | -2.11% | 53.34% | 9.19% |
| `2` | 2022 | 1621 | 397 | 24.49% | 2.23 | +5.87% | -0.24% | +0.17% | -0.25% | 46.60% | 5.08% |
| `2` | 2023 | 1509 | 330 | 21.87% | 2.88 | +4.41% | -0.97% | -0.65% | -0.89% | 50.91% | 4.89% |
| `2` | 2024 | 1712 | 589 | 34.40% | 2.20 | +8.94% | -5.54% | -3.24% | -4.04% | 59.25% | 13.43% |
| `3` | **ALL** | 4685 | 617 | **13.17%** | 2.71 | +11.00% | **-2.51%** | -1.14% | -1.87% | 48.62% | 10.34% |
| `3` | 2022 | 1579 | 162 | 10.26% | 2.30 | +8.63% | +0.03% | +0.42% | -0.30% | 43.83% | 5.66% |
| `3` | 2023 | 1465 | 159 | 10.85% | 3.40 | +7.13% | -0.17% | +0.19% | -0.63% | 42.14% | 5.86% |
| `3` | 2024 | 1641 | 296 | 18.04% | 2.57 | +14.37% | -5.15% | -2.71% | -3.40% | 54.73% | 14.25% |

### 2.2 V0 Primary (`parkinson_20`, `sqrt`, `5m`, `stress`)

| `k` | Period | Closed | TP Fills | Fill Rate | Mean TP Hold (d) | Mean TP Gross Ret | Capture vs Sched (`Δ/P0`) | Rel. Capture (`P_TP/P_sched−1`) | Capture vs `H` (`Δ/P0`) | Higher at Sched (Diag.) | Cond. Missed Gain |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5` | **ALL** | 5816 | 4061 | **69.82%** | 1.78 | +1.46% | **-2.47%** | -1.48% | -2.11% | 58.46% | 7.01% |
| `0.5` | 2022 | 1915 | 1391 | 72.64% | 1.73 | +1.38% | -1.31% | -0.88% | -1.21% | 59.17% | 4.74% |
| `0.5` | 2023 | 1903 | 1230 | 64.63% | 2.10 | +0.99% | -1.08% | -0.86% | -0.91% | 57.07% | 3.72% |
| `0.5` | 2024 | 1998 | 1440 | 72.07% | 1.56 | +1.94% | -4.79% | -2.58% | -4.00% | 58.96% | 11.93% |
| `0.75` | **ALL** | 5538 | 3377 | **60.98%** | 1.90 | +2.25% | **-2.54%** | -1.46% | -2.14% | 58.90% | 7.14% |
| `0.75` | 2022 | 1842 | 1161 | 63.03% | 1.83 | +2.09% | -1.09% | -0.65% | -1.06% | 58.14% | 4.59% |
| `0.75` | 2023 | 1759 | 942 | 53.55% | 2.29 | +1.50% | -1.14% | -0.89% | -1.00% | 59.34% | 3.71% |
| `0.75` | 2024 | 1937 | 1274 | 65.77% | 1.69 | +2.96% | -4.89% | -2.62% | -3.97% | 59.26% | 11.95% |
| `1` | **ALL** | 5322 | 2759 | **51.84%** | 2.04 | +3.08% | **-2.65%** | -1.48% | -2.25% | 58.17% | 7.52% |
| `1` | 2022 | 1783 | 935 | 52.44% | 1.94 | +2.82% | -1.00% | -0.60% | -0.96% | 57.86% | 4.53% |
| `1` | 2023 | 1670 | 736 | 44.07% | 2.55 | +2.05% | -1.11% | -0.84% | -1.07% | 57.47% | 3.94% |
| `1` | 2024 | 1869 | 1088 | 58.21% | 1.77 | +4.00% | -5.11% | -2.66% | -4.15% | 58.92% | 12.41% |
| `1.5` | **ALL** | 4986 | 1808 | **36.26%** | 2.27 | +4.96% | **-2.86%** | -1.69% | -2.42% | 56.08% | 8.47% |
| `1.5` | 2022 | 1671 | 569 | 34.05% | 2.18 | +4.42% | -0.66% | -0.21% | -0.80% | 51.85% | 4.93% |
| `1.5` | 2023 | 1555 | 457 | 29.39% | 2.88 | +3.25% | -1.09% | -0.75% | -1.15% | 53.39% | 4.53% |
| `1.5` | 2024 | 1760 | 782 | 44.43% | 1.99 | +6.35% | -5.49% | -3.33% | -4.34% | 60.74% | 12.68% |
| `2` | **ALL** | 4815 | 1184 | **24.59%** | 2.37 | +6.97% | **-3.53%** | -2.18% | -2.77% | 56.93% | 9.44% |
| `2` | 2022 | 1616 | 357 | 22.09% | 2.29 | +6.02% | -0.59% | -0.15% | -0.63% | 49.58% | 5.23% |
| `2` | 2023 | 1500 | 284 | 18.93% | 2.95 | +4.45% | -1.50% | -1.13% | -1.47% | 55.63% | 5.00% |
| `2` | 2024 | 1699 | 543 | 31.96% | 2.12 | +8.91% | -6.53% | -4.06% | -4.86% | 62.43% | 13.71% |
| `3` | **ALL** | 4672 | 541 | **11.58%** | 2.80 | +11.37% | **-3.17%** | -1.71% | -2.65% | 52.50% | 10.24% |
| `3` | 2022 | 1575 | 142 | 9.02% | 2.40 | +8.70% | -0.50% | -0.06% | -0.83% | 47.89% | 5.56% |
| `3` | 2023 | 1461 | 135 | 9.24% | 3.59 | +7.36% | -0.90% | -0.47% | -1.42% | 45.93% | 6.30% |
| `3` | 2024 | 1636 | 264 | 16.14% | 2.61 | +14.85% | -5.77% | -3.24% | -4.25% | 58.33% | 13.90% |

## 3. Full Grid Heatmaps: Δ Net Annualized Return over `(Estimator × k)`

All `768` pre-registered grid cells (`384` V0 + `384` V4) were executed and saved to [grid_results.csv](file:///D:/quant/research_reframe/l7/i020/results/grid_results.csv). Note a structural property of the fill rules: under `conservative` fill (`high >= L_raw + 0.01`, `volume > 0`), `1m` and `5m` bars are mathematically identical because `high_5m = max(high_1m over vol_1m > 0)`, so `max_{5m} high_5m == max_{1m} high_1m`. Under `stress` fill (requiring the immediately consecutive same-day bar to also trade `>= L_raw`), `1m` and `5m` diverge cleanly (`5m` requires the spike to hold into the next 5-minute bucket rather than merely the next 1-minute bar).

### 3.1 V0 (`H=5`) — `sqrt(h)` Scaling, 5-Minute Bars (Conservative & Stress)

**V0 `sqrt` `5m` Conservative** ([heatmap_v0_sqrt_5m_conservative.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_5m_conservative.png)):

![V0 `sqrt` `5m` Conservative](D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_5m_conservative.png)

**V0 `sqrt` `5m` Stress** ([heatmap_v0_sqrt_5m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_5m_stress.png)):

![V0 `sqrt` `5m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_5m_stress.png)

### 3.2 V0 (`H=5`) — `sqrt(h)` Scaling, 1-Minute Bars (Conservative & Stress)

**V0 `sqrt` `1m` Conservative** ([heatmap_v0_sqrt_1m_conservative.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_1m_conservative.png)):

![V0 `sqrt` `1m` Conservative](D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_1m_conservative.png)

**V0 `sqrt` `1m` Stress** ([heatmap_v0_sqrt_1m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_1m_stress.png)):

![V0 `sqrt` `1m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v0_sqrt_1m_stress.png)

### 3.3 V0 (`H=5`) — `flat` Scaling (5-Minute & 1-Minute Bars)

**V0 `flat` `5m` Conservative** ([heatmap_v0_flat_5m_conservative.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_flat_5m_conservative.png)):

![V0 `flat` `5m` Conservative](D:/quant/research_reframe/l7/i020/results/heatmap_v0_flat_5m_conservative.png)

**V0 `flat` `5m` Stress** ([heatmap_v0_flat_5m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_flat_5m_stress.png)):

![V0 `flat` `5m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v0_flat_5m_stress.png)

**V0 `flat` `1m` Stress** ([heatmap_v0_flat_1m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v0_flat_1m_stress.png)):

![V0 `flat` `1m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v0_flat_1m_stress.png)

### 3.4 Secondary Variant V4 (`H=10`) — `sqrt(h)` & `flat` Scaling

**V4 `sqrt` `5m` Conservative** ([heatmap_v4_sqrt_5m_conservative.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v4_sqrt_5m_conservative.png)):

![V4 `sqrt` `5m` Conservative](D:/quant/research_reframe/l7/i020/results/heatmap_v4_sqrt_5m_conservative.png)

**V4 `sqrt` `5m` Stress** ([heatmap_v4_sqrt_5m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v4_sqrt_5m_stress.png)):

![V4 `sqrt` `5m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v4_sqrt_5m_stress.png)

**V4 `sqrt` `1m` Stress** ([heatmap_v4_sqrt_1m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v4_sqrt_1m_stress.png)):

![V4 `sqrt` `1m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v4_sqrt_1m_stress.png)

**V4 `flat` `5m` Conservative** ([heatmap_v4_flat_5m_conservative.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v4_flat_5m_conservative.png)):

![V4 `flat` `5m` Conservative](D:/quant/research_reframe/l7/i020/results/heatmap_v4_flat_5m_conservative.png)

**V4 `flat` `5m` Stress** ([heatmap_v4_flat_5m_stress.png](file:///D:/quant/research_reframe/l7/i020/results/heatmap_v4_flat_5m_stress.png)):

![V4 `flat` `5m` Stress](D:/quant/research_reframe/l7/i020/results/heatmap_v4_flat_5m_stress.png)

## 4. Complete Grid Overview (All 768 Cells; No Best-Cell Selection)

Distribution of `Δ Net Ann` across all cells in each slice (checking how often any specification beats time-exit in `ALL 2022–2024` and in all 3 individual years simultaneously):

| Variant | Scaling | Bar Res | Fill Rule | Cells | Median Δ ALL | Mean Δ ALL | Min Δ ALL | Max Δ ALL | Cells Δ ALL > 0 | Cells All 3 Yrs > 0 | Ests w/ ≥3 Adj `k` All 3 Yrs |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V0** | `sqrt` | `5m` | `conservative` | 48 | -32.58 pp | -31.51 pp | -51.67 pp | -3.73 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `sqrt` | `5m` | `stress` | 48 | -35.68 pp | -34.56 pp | -54.86 pp | -6.35 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `sqrt` | `1m` | `conservative` | 48 | -32.58 pp | -31.51 pp | -51.67 pp | -3.73 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `sqrt` | `1m` | `stress` | 48 | -33.83 pp | -32.76 pp | -53.19 pp | -5.07 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `flat` | `5m` | `conservative` | 48 | -35.19 pp | -35.14 pp | -52.76 pp | -13.25 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `flat` | `5m` | `stress` | 48 | -40.02 pp | -39.30 pp | -56.20 pp | -18.05 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `flat` | `1m` | `conservative` | 48 | -35.19 pp | -35.14 pp | -52.76 pp | -13.25 pp | 0/48 | 0/48 | 0/8 |
| **V0** | `flat` | `1m` | `stress` | 48 | -37.37 pp | -36.98 pp | -54.79 pp | -15.39 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `sqrt` | `5m` | `conservative` | 48 | -25.25 pp | -24.07 pp | -40.03 pp | -2.39 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `sqrt` | `5m` | `stress` | 48 | -28.34 pp | -27.10 pp | -42.48 pp | -5.09 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `sqrt` | `1m` | `conservative` | 48 | -25.25 pp | -24.07 pp | -40.03 pp | -2.39 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `sqrt` | `1m` | `stress` | 48 | -26.22 pp | -25.34 pp | -41.02 pp | -4.16 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `flat` | `5m` | `conservative` | 48 | -28.14 pp | -28.23 pp | -40.26 pp | -15.65 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `flat` | `5m` | `stress` | 48 | -31.92 pp | -31.94 pp | -43.30 pp | -19.95 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `flat` | `1m` | `conservative` | 48 | -28.14 pp | -28.23 pp | -40.26 pp | -15.65 pp | 0/48 | 0/48 | 0/8 |
| **V4** | `flat` | `1m` | `stress` | 48 | -29.91 pp | -29.90 pp | -41.85 pp | -17.12 pp | 0/48 | 0/48 | 0/8 |

### 4.1 Secondary Variant V4 (`H=10`) — Time-Exit vs Parkinson-20 (`sqrt`, `5m`, Conservative & Stress)

| Strategy / `k` | Period | Net Ann | Δ Net Ann | Net MDD | Net Sharpe | Ann. TO | Fill Rate | Capture vs Sched | Higher at Sched |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V4 Time-Exit** | **ALL** | **+27.70%** | — | -39.02% | 0.941 | 18.30x | — | — | — |
| V4 Time-Exit | 2022 | +18.48% | — | -26.79% | 0.798 | 19.29x | — | — | — |
| V4 Time-Exit | 2023 | -0.85% | — | -15.82% | 0.006 | 17.41x | — | — | — |
| V4 Time-Exit | 2024 | +76.92% | — | -36.94% | 1.480 | 18.22x | — | — | — |
| V4 `conservative` `k=0.5` | **ALL** | **-12.11%** | **-39.81 pp** | -42.67% | -0.682 | 21.43x | 79.53% | -2.62% | 53.68% |
| V4 `conservative` `k=0.75` | **ALL** | **-5.81%** | **-33.50 pp** | -38.53% | -0.253 | 21.16x | 72.69% | -2.45% | 52.30% |
| V4 `conservative` `k=1` | **ALL** | **-2.07%** | **-29.77 pp** | -38.58% | -0.019 | 20.68x | 64.33% | -2.60% | 51.69% |
| V4 `conservative` `k=1.5` | **ALL** | **+7.33%** | **-20.37 pp** | -36.26% | 0.446 | 19.80x | 48.61% | -2.51% | 50.43% |
| V4 `conservative` `k=2` | **ALL** | **+12.56%** | **-15.14 pp** | -36.65% | 0.629 | 19.25x | 35.33% | -2.80% | 48.02% |
| V4 `conservative` `k=3` | **ALL** | **+22.51%** | **-5.19 pp** | -35.50% | 0.924 | 18.68x | 18.19% | -2.22% | 43.99% |
| V4 `stress` `k=0.5` | **ALL** | **-14.15%** | **-41.84 pp** | -46.02% | -0.795 | 21.28x | 77.21% | -2.86% | 55.13% |
| V4 `stress` `k=0.75` | **ALL** | **-9.40%** | **-37.10 pp** | -41.99% | -0.460 | 20.93x | 69.30% | -2.92% | 54.61% |
| V4 `stress` `k=1` | **ALL** | **-5.16%** | **-32.86 pp** | -40.05% | -0.188 | 20.44x | 60.78% | -3.06% | 54.04% |
| V4 `stress` `k=1.5` | **ALL** | **+3.98%** | **-23.72 pp** | -38.26% | 0.290 | 19.56x | 44.87% | -3.07% | 52.63% |
| V4 `stress` `k=2` | **ALL** | **+8.51%** | **-19.19 pp** | -38.90% | 0.466 | 19.09x | 32.01% | -3.49% | 50.62% |
| V4 `stress` `k=3` | **ALL** | **+19.50%** | **-8.20 pp** | -38.35% | 0.819 | 18.59x | 16.24% | -3.25% | 46.68% |

## 5. Data Verification, Causality Suite & Accounting Audits

- **Adjustment factor verification (`D:\quant\复权因子\all.parquet` vs `panel.parquet`):** Checked `5,756,879` stock-days (`2020-01-02`–`2024-12-31`); max relative diff = `5.93e-08` (float32 storage rounding); `0` mismatches `> 1e-5`.
- **Minute-to-daily OHLC verification (`2021`–`2024.parquet` vs `panel.parquet`):** 2021: `1215` matched, max rel err `5.71e-08`; 2022: `1210` matched, max rel err `5.71e-08`; 2023: `1210` matched, max rel err `5.71e-08`; 2024: `1210` matched, max rel err `5.71e-08`.
- **Minute fill-stats cache:** `2,470,103` clean `(symbol, date)` records across `2022–2024` for all `C1_POS` Top-50 candidate symbols; zero out-of-hours bars, zero bar interpolation, strict parquet metadata check `max_ts <= 2024-12-31 15:00:00+08:00`.
- **Unmodified `decision_v3.py` equivalence (`k = ∞`):** V0 `max |Δ NAV| = 0.00e+00`, V4 `max |Δ NAV| = 0.00e+00` (`< 1e-12`).
- **Accounting closure across all `770` runs (2 baselines + 768 grid cells):** max daily open-cash identity error = `1.00e-09 RMB`, max daily NAV decomposition error = `1.00e-09 RMB`, max terminal asset-PnL closure error = `5.82e-09 RMB`.
- **Causality & mechanics `pytest` (`D:\quant\research_reframe\l7\i020\test_i020.py`):** 5/5 tests passed (strict causality / future-shock invariance on all 8 estimators, bar-by-bar vs sufficient-stat equivalence on 1m & 5m conservative/stress including zero-vol spikes, missing bars, and end-of-day bars, T+1 enforcement, statutory up-limit guard, 0% cash accrual until review, `k = ∞` exact reproduction of `decision_v3.py` V0 & V4, and `>= 2025-01-01` / `>= 2026-10-01` date-guard rejections).
- **Logging & resource discipline:** Logged to `D:\quant\research_reframe\research_log\attempts.jsonl` (`trial_family="l7_i020"`, `fits=0`, `test_access=false`, `holdout_access=false`); peak RSS `2.921 GiB` (`<= 5.0 GiB`).

## 6. Verdict

### **VERDICT: `NEGATIVE`**

Evaluation against the fixed pre-registered Primary decision rule (`V0`, `Parkinson-20`, `sqrt(h)`, `5m` bars):

1. **Conservative fill — ≥3 adjacent `k` with `Δ Net Ann > 0` in each of `2022`, `2023`, `2024` simultaneously:** `FAIL` (max contiguous all-3-year positive run = `0`, `k` span = `[]`; per-year max adjacent positive runs: 2022 = `1`, 2023 = `0`, 2024 = `0`).
2. **Stress fill survival on the same contiguous ≥3 `k` span:** `FAIL` (max contiguous all-3-year positive run under stress = `0`, joint conservative+stress run = `0`, `k` span = `[]`; per-year stress max adjacent runs: 2022 = `0`, 2023 = `0`, 2024 = `0`).

**Mechanism & Economic Takeaway (from Primary diagnostics):**
- Across the Primary `k` grid (`0.5` to `3.0`, conservative `5m`), pooled `ALL 2022–2024` `Δ Net Ann` ranges from `-50.85 pp` (at `k=0.5`, fill rate `72.84%`) to `-7.82 pp` (at `k=3`, fill rate `13.17%`).
- Cash drag & truncation of right-tail winners: exiting intraday before the scheduled `H=5` rebalance leaves freed cash earning `0%` until the next review (mean cash weight rises from `2.70%` under time-exit up to `51.29%` at `k=0.5`), while truncating the portfolio's strongest momentum/right-tail winners (especially visible in `2024` and when a winner would otherwise have been retained by the `2N=100` rank buffer).
- Across the full `768`-cell grid (both `V0` and `V4`, all 8 estimators, `sqrt`/`flat`, `1m`/`5m`, `conservative`/`stress`), results are reported in full above and in [grid_results.csv](file:///D:/quant/research_reframe/l7/i020/results/grid_results.csv) with no post-hoc best-cell selection.
