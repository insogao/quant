# L6 R0 Report: Net-Return Backtest of C0 (L3 LightGBM) vs C1 (C0 + POS)

- **Scope:** Descriptive net-return backtest (no new hypothesis tests) per `D:\quant\research_reframe\l5_design\L6_DESIGN_claude.md` §1 (R0).
- **Models & Inputs:** Frozen pooled validation predictions on validation years **2022, 2023, 2024** (folds `2023/2024/2025`, `224` signal days/year = `672` signal days; `720` ledger trading days `2022-01-12`–`2024-12-31`):
  - **C0** (`L3 LightGBM`, 74 features): `D:\quant\research_reframe\l5\e0\results\predictions\fold{2023,2024,2025}_C0.parquet`
  - **C1** (`C0 + POS`, 89 features = 74 L3 + 15 multi-window position features): `D:\quant\research_reframe\l5\img\results\predictions\fold{2023,2024,2025}_POS.parquet`
- **Existing Backtest & Cost Model Reused Directly:** `D:\quant\research_reframe\decision_v2.py` (`H=5` single-portfolio `N=50` with `2N=100` retention buffer, 100-share / STAR 200-share lots, `1,000,000 RMB` initial capital, wide opening-limit buy block, one-price lower-limit sell retry, `suspect_action` block) + canonical P0-1 tick-spread update from `D:\quant\research_reframe\p0\p0_1_tick_cost.py` (`half_spread = max(5bp, 0.5 * 0.01 / open_price)`). This is the exact cost model behind the Phase 1 / P0-1 headline `L3Rank` net `11.63%` vs gross `27.17%`.
- **Data Boundary:** Strictly `<= 2024-12-31` (zero reads of test years `>= 2025-01-01` or sealed holdout `>= 2026-10-01`). No interpolation of missing quotes/factors. Peak RSS: `2.113 GiB` (limit `<= 5.0 GiB`).

## 1. Returns Table (C0 vs C1 = C0 + POS)

Strata follow `decision_v2.segment_summary` verbatim: `ALL` (`2022-01-12`–`2024-12-31`, 720 ledger days), `S1` (`< 2022-01-01`, 0 days / `N/A`), `S2` (`2022-01-01`–`2023-12-31`, 478 days), `S3` (`>= 2024-01-01`, here `2024` only = 242 days because `>= 2025-01-01` is excluded). Per-year rows slice the same pooled compounding daily ledger (`2022` = 236 days, `2023` = 242 days, `2024` = 242 days; thus `2022 + 2023 = S2` and `2024 = S3`). Annualized return uses `(end_nav / start_nav)^(252 / days) - 1`; annual turnover is one-way `252 * mean(0.5 * turnover_notional / prev_nav)`. Gross and Net are separate compounding trajectories (`costfree=True` vs `costfree=False`).

### 1.1 Primary: Canonical Tick-Adjusted Cost Model (`carry`, H5 Buffer N=50 Open-Limit)

| Stratum / Year | Days | C0 Gross Ann | C0 Net Ann | C0 Net MDD | C0 Net Sharpe | C0 Net Ann. TO | C1 Gross Ann | C1 Net Ann | C1 Net MDD | C1 Net Sharpe | C1 Net Ann. TO | Δ Net Ann (C1−C0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (Pooled 2022–2024)** | 720 | **+38.15%** | **+18.80%** | -39.21% | 0.695 | 34.45x | **+43.75%** | **+25.00%** | -37.29% | 0.843 | 31.88x | **+6.20 pp** |
| S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| S2 (2022–2023) | 478 | +11.59% | -3.46% | -27.45% | -0.086 | 34.43x | +11.17% | -2.05% | -31.48% | 0.004 | 31.13x | +1.41 pp |
| S3 (2024, < 2025-01-01) | 242 | +110.62% | +78.98% | -36.49% | 1.442 | 34.51x | +138.85% | +102.34% | -35.62% | 1.694 | 33.35x | +23.36 pp |
| 2022 (Fold 2023 val) | 236 | +9.34% | -6.62% | -27.45% | -0.164 | 33.88x | +9.83% | -4.16% | -31.48% | -0.031 | 32.74x | +2.46 pp |
| 2023 (Fold 2024 val) | 242 | +13.82% | -0.27% | -15.76% | 0.044 | 34.96x | +12.50% | +0.06% | -15.05% | 0.071 | 29.57x | +0.33 pp |
| 2024 (Fold 2025 val) | 242 | +110.62% | +78.98% | -36.49% | 1.442 | 34.51x | +138.85% | +102.34% | -35.62% | 1.694 | 33.35x | +23.36 pp |

### 1.2 Gross Path Risk & Turnover Metrics + Equal-Weight Market Reference (`carry`, N=50)

| Stratum / Year | Days | C0 Gross Ann | C0 Gross MDD | C0 Gross Sharpe | C0 Gross Ann. TO | C1 Gross Ann | C1 Gross MDD | C1 Gross Sharpe | C1 Gross Ann. TO | MarketEW Gross Ann | MarketEW Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (Pooled 2022–2024)** | 720 | +38.15% | -36.15% | 1.156 | 34.72x | +43.75% | -35.07% | 1.263 | 32.05x | +0.50% | 0.150 |
| S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| S2 (2022–2023) | 478 | +11.59% | -24.12% | 0.669 | 34.64x | +11.17% | -29.53% | 0.619 | 31.25x | -1.95% | -0.002 |
| S3 (2024, < 2025-01-01) | 242 | +110.62% | -36.15% | 1.761 | 34.87x | +138.85% | -35.07% | 2.020 | 33.62x | +5.54% | 0.328 |
| 2022 (Fold 2023 val) | 236 | +9.34% | -24.12% | 0.494 | 34.08x | +9.83% | -29.53% | 0.491 | 32.82x | -12.92% | -0.462 |
| 2023 (Fold 2024 val) | 242 | +13.82% | -10.26% | 1.062 | 35.20x | +12.50% | -11.99% | 0.958 | 29.71x | +10.07% | 0.741 |
| 2024 (Fold 2025 val) | 242 | +110.62% | -36.15% | 1.761 | 34.87x | +138.85% | -35.07% | 2.020 | 33.62x | +5.54% | 0.328 |

### 1.3 Stale-Quote Writeoff Sensitivity (`stale20`, Tick-Adjusted Cost Model, H5 Buffer N=50)

Per Phase 1 V2 / P0-1 convention, `stale20` mechanically writes off positions lacking quotes for `>= 20` consecutive market sessions upon exit (`1` stale position each in 2024: `2,775 RMB` for C0, `3,034 RMB` for C1; terminal unresolved NAV drops from `0.17%`/`0.16%` to `0.00%`).

| Stratum / Year | Days | C0 Gross Ann | C0 Net Ann | C0 Net MDD | C0 Net Sharpe | C0 Net Ann. TO | C1 Gross Ann | C1 Net Ann | C1 Net MDD | C1 Net Sharpe | C1 Net Ann. TO | Δ Net Ann (C1−C0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (Pooled 2022–2024)** | 720 | **+37.80%** | **+18.63%** | -39.21% | 0.690 | 34.48x | **+43.51%** | **+24.87%** | -37.29% | 0.839 | 31.91x | **+6.24 pp** |
| S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| S2 (2022–2023) | 478 | +11.59% | -3.46% | -27.45% | -0.086 | 34.43x | +11.17% | -2.05% | -31.48% | 0.004 | 31.13x | +1.41 pp |
| S3 (2024, < 2025-01-01) | 242 | +109.07% | +78.21% | -36.49% | 1.432 | 34.59x | +137.64% | +101.70% | -35.62% | 1.686 | 33.43x | +23.49 pp |
| 2022 (Fold 2023 val) | 236 | +9.34% | -6.62% | -27.45% | -0.164 | 33.88x | +9.83% | -4.16% | -31.48% | -0.031 | 32.74x | +2.46 pp |
| 2023 (Fold 2024 val) | 242 | +13.82% | -0.27% | -15.76% | 0.044 | 34.96x | +12.50% | +0.06% | -15.05% | 0.071 | 29.57x | +0.33 pp |
| 2024 (Fold 2025 val) | 242 | +109.07% | +78.21% | -36.49% | 1.432 | 34.59x | +137.64% | +101.70% | -35.62% | 1.686 | 33.43x | +23.49 pp |

### Descriptive Summary of R0

- **Does +0.0070 IC survive costs?** Yes on pooled 2022–2024 validation: under the canonical P0-1 tick-adjusted cost model (`carry`, N=50), **C1 (`C0 + POS`) improves net annualized return by `+6.20 pp`** (`+18.80%` → `+25.00%`), which is **larger than the gross annualized gain of `+5.61 pp`** (`+38.15%` → `+43.75%`). Pooled net Sharpe rises from `0.695` to `0.843`, and pooled net max drawdown narrows from `-39.21%` to `-37.29%`.
- **Why the net gain exceeds the gross gain (lower turnover):** Adding long-window position features (60/120/250d) stabilizes top-ranked holdings. Pooled one-way annual turnover drops from **`34.45x`** to **`31.88x`** (`-7.5%`), 2N buffer retentions increase by `+25.6%` (`1,598` → `2,007`), mean closed holding duration lengthens (`6.93` → `7.53` sessions), total orders fall (`10,066` → `9,274`), opening-limit blocked buys fall (`52` → `34`), and annualized cost drag declines from `14.79%` to `13.93%` despite C1 compounding a larger NAV.
- **Per-year & regime behavior (important caveat):** C1 outperforms C0 on **net** return, **net** Sharpe, and **lower turnover** in **every individual validation year** (`2022`: `-4.16%` vs `-6.62%`; `2023`: `+0.06%` vs `-0.27%`, where C1 had `-1.33 pp` lower gross return yet still won net via `-5.40x/yr` lower turnover; `2024`: `+102.34%` vs `+78.98%`). However, **almost all positive multi-year net compounding for both models occurs in `2024` (`S3`)**; in **`S2` (`2022–2023`)**, both C0 (`-3.46%` net) and C1 (`-2.05%` net) are slightly negative after tick costs, and C1's `2022` drawdown (`-31.48%`) is deeper than C0's (`-27.45%`).

## 2. Daily Cross-Sectional RankIC (Per Year & Pooled Strata)

Computed with `ranking_v2.daily_ic` against `hold_resid5` on `fold{2023,2024,2025}_valid_ref.parquet` (`224` validation signal days per year, `672` pooled). Matches `D:\quant\research_reframe\l5\img\REPORT.md` Stage A to 5 decimal places. Descriptive only; no new hypothesis tests are conducted here.

| Universe | Stratum / Year | Signal Days | Mean Stocks/Day | C0 Mean IC | C0 Daily SD | C1 Mean IC | C1 Daily SD | Δ IC (C1−C0) | % Days C1 > C0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ex_open_limit` | **ALL (Pooled 2022–2024)** | 672 | 5,108.5 | **0.10479** | 0.12531 | **0.11179** | 0.12798 | **+0.00700** | 57.89% |
| `ex_open_limit` | S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| `ex_open_limit` | S2 (2022–2023) | 448 | 5,003.8 | 0.10459 | 0.11033 | 0.11138 | 0.10983 | +0.00679 | 58.48% |
| `ex_open_limit` | S3 (2024, < 2025-01-01) | 224 | 5,318.0 | 0.10519 | 0.15117 | 0.11261 | 0.15844 | +0.00742 | 56.70% |
| `ex_open_limit` | 2022 (Fold 2023 val) | 224 | 4,819.7 | 0.11055 | 0.08874 | 0.11798 | 0.08717 | +0.00743 | 58.93% |
| `ex_open_limit` | 2023 (Fold 2024 val) | 224 | 5,187.9 | 0.09863 | 0.12827 | 0.10477 | 0.12843 | +0.00614 | 58.04% |
| `ex_open_limit` | 2024 (Fold 2025 val) | 224 | 5,318.0 | 0.10519 | 0.15117 | 0.11261 | 0.15844 | +0.00742 | 56.70% |
| `all` | **ALL (Pooled 2022–2024)** | 672 | 5,123.9 | **0.10522** | 0.12481 | **0.11217** | 0.12742 | **+0.00695** | 57.44% |
| `all` | S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| `all` | S2 (2022–2023) | 448 | 5,014.2 | 0.10503 | 0.11013 | 0.11177 | 0.10955 | +0.00674 | 58.04% |
| `all` | S3 (2024, < 2025-01-01) | 224 | 5,343.4 | 0.10560 | 0.15020 | 0.11297 | 0.15747 | +0.00737 | 56.25% |
| `all` | 2022 (Fold 2023 val) | 224 | 4,832.6 | 0.11111 | 0.08871 | 0.11838 | 0.08704 | +0.00726 | 57.59% |
| `all` | 2023 (Fold 2024 val) | 224 | 5,195.8 | 0.09894 | 0.12793 | 0.10516 | 0.12804 | +0.00622 | 58.48% |
| `all` | 2024 (Fold 2025 val) | 224 | 5,343.4 | 0.10560 | 0.15020 | 0.11297 | 0.15747 | +0.00737 | 56.25% |

## 3. Cost Decomposition & Sensitivity Checks

### 3.1 Unmodified `decision_v2.py` Flat-5bp Spread Sensitivity (`carry`, H5 Buffer N=50)

| Stratum / Year | Days | C0 Gross Ann | C0 Net Ann | C0 Net MDD | C0 Net Sharpe | C0 Net Ann. TO | C1 Gross Ann | C1 Net Ann | C1 Net MDD | C1 Net Sharpe | C1 Net Ann. TO | Δ Net Ann (C1−C0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (Pooled 2022–2024)** | 720 | **+38.15%** | **+21.42%** | -38.34% | 0.762 | 34.50x | **+43.75%** | **+27.54%** | -36.30% | 0.903 | 31.90x | **+6.12 pp** |
| S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| S2 (2022–2023) | 478 | +11.59% | -1.41% | -26.96% | 0.023 | 34.46x | +11.17% | -0.38% | -31.01% | 0.086 | 31.16x | +1.03 pp |
| S3 (2024, < 2025-01-01) | 242 | +110.62% | +83.24% | -36.72% | 1.488 | 34.57x | +138.85% | +107.76% | -35.68% | 1.746 | 33.37x | +24.53 pp |
| 2022 (Fold 2023 val) | 236 | +9.34% | -4.55% | -26.96% | -0.073 | 33.91x | +9.83% | -2.72% | -31.01% | 0.026 | 32.77x | +1.82 pp |
| 2023 (Fold 2024 val) | 242 | +13.82% | +1.74% | -14.50% | 0.198 | 35.00x | +12.50% | +1.96% | -13.93% | 0.212 | 29.58x | +0.22 pp |
| 2024 (Fold 2025 val) | 242 | +110.62% | +83.24% | -36.72% | 1.488 | 34.57x | +138.85% | +107.76% | -35.68% | 1.746 | 33.37x | +24.53 pp |

### 3.2 Concentration Sensitivity (`N=20`, Tick-Adjusted Cost Model, `carry`, H5 Buffer)

| Stratum / Year | Days | C0 Gross Ann | C0 Net Ann | C0 Net MDD | C0 Net Sharpe | C0 Net Ann. TO | C1 Gross Ann | C1 Net Ann | C1 Net MDD | C1 Net Sharpe | C1 Net Ann. TO | Δ Net Ann (C1−C0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (Pooled 2022–2024)** | 720 | **+32.96%** | **+9.29%** | -43.51% | 0.428 | 38.15x | **+39.80%** | **+16.46%** | -44.94% | 0.600 | 35.42x | **+7.17 pp** |
| S1 (< 2022-01-01) | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| S2 (2022–2023) | 478 | +14.36% | -5.60% | -30.99% | -0.169 | 38.83x | +9.01% | -7.89% | -34.85% | -0.251 | 35.26x | -2.30 pp |
| S3 (2024, < 2025-01-01) | 242 | +79.03% | +45.96% | -38.28% | 0.977 | 36.82x | +128.51% | +85.11% | -36.87% | 1.411 | 35.75x | +39.16 pp |
| 2022 (Fold 2023 val) | 236 | +14.00% | -8.12% | -30.99% | -0.188 | 37.84x | +7.30% | -10.77% | -34.85% | -0.251 | 36.25x | -2.64 pp |
| 2023 (Fold 2024 val) | 242 | +14.72% | -3.07% | -16.90% | -0.158 | 39.79x | +10.70% | -5.00% | -20.80% | -0.292 | 34.29x | -1.94 pp |
| 2024 (Fold 2025 val) | 242 | +79.03% | +45.96% | -38.28% | 0.977 | 36.82x | +128.51% | +85.11% | -36.87% | 1.411 | 35.75x | +39.16 pp |

### 3.3 Explicit Fee Components & Execution Diagnostics (Pooled 2022–2024)

| Model | N | Valuation | Cost Basis | Orders | Closed Trades | Mean Hold (d) | Buffer Ret. | Blocked Buy | Blocked Sell | Comm (RMB) | Min Prem (RMB) | Stamp (RMB) | Spread (RMB) | Impact (RMB) | Total Fee (RMB) | Wt. RT (bp) | Unresolved NAV |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | 50 | carry | `net_tick` | 10,066 | 5,008 | 6.93 | 1,598 | 52 | 91 | 35,991 | 14,964 | 69,481 | 143,800 | 121,088 | 385,324 | 43.22 | 0.17% |
| C1 | 50 | carry | `net_tick` | 9,274 | 4,612 | 7.53 | 2,007 | 34 | 78 | 34,536 | 12,856 | 65,570 | 144,291 | 120,292 | 377,545 | 44.21 | 0.16% |
| C0 | 50 | carry | `net_flat5bp` | 10,066 | 5,008 | 6.93 | 1,598 | 52 | 91 | 37,179 | 13,950 | 71,430 | 92,948 | 127,611 | 343,118 | 37.25 | 0.17% |
| C1 | 50 | carry | `net_flat5bp` | 9,276 | 4,613 | 7.53 | 2,008 | 34 | 78 | 35,518 | 12,078 | 67,100 | 88,795 | 126,370 | 329,861 | 37.55 | 0.16% |
| C0 | 50 | stale20 | `net_tick` | 10,099 | 5,025 | 6.93 | 1,599 | 53 | 91 | 36,024 | 15,068 | 69,522 | 143,901 | 120,969 | 385,484 | 43.19 | 0.00% |
| C1 | 50 | stale20 | `net_tick` | 9,305 | 4,628 | 7.53 | 2,010 | 34 | 78 | 34,570 | 12,941 | 65,612 | 144,342 | 119,945 | 377,410 | 44.15 | 0.00% |
| C0 | 50 | stale20 | `net_flat5bp` | 10,099 | 5,025 | 6.93 | 1,599 | 53 | 91 | 37,193 | 14,052 | 71,446 | 92,981 | 127,276 | 342,948 | 37.21 | 0.00% |
| C1 | 50 | stale20 | `net_flat5bp` | 9,307 | 4,629 | 7.53 | 2,011 | 34 | 78 | 35,566 | 12,162 | 67,162 | 88,916 | 126,088 | 329,894 | 37.50 | 0.00% |
| C0 | 20 | carry | `net_tick` | 4,376 | 2,178 | 6.31 | 422 | 42 | 82 | 37,559 | 10 | 74,195 | 155,194 | 206,742 | 473,701 | 50.77 | 0.47% |
| C1 | 20 | carry | `net_tick` | 4,094 | 2,037 | 6.84 | 617 | 24 | 16 | 34,275 | 3 | 66,616 | 149,879 | 190,641 | 441,415 | 51.96 | 0.00% |

Note on fee components: under `net_tick`, weighted one-way spread rises above 5bp (`~7.8–8.4bp` effective) for low-priced stocks via `max(5bp, 0.5 * 0.01 / open_price)`, adding `~42–48k RMB` (`~2.5–2.6 pp/yr` drag) relative to `net_flat5bp`. C1's weighted roundtrip cost (`44.21 bp`) is slightly higher per RMB traded than C0 (`43.22 bp`) because C1 holds slightly lower-price / higher-volatility names on average, but C1's `7.5%` lower turnover more than offsets that, yielding lower total fees (`377.5k` vs `385.3k RMB`) on a higher average NAV.

## 4. Cost Model Source Files, Verification & Deviations

### Source Files Reused (Unmodified)
- **Base ledger, execution rules, and strata (`ALL`/`S1`/`S2`/`S3`):** `D:\quant\research_reframe\decision_v2.py` (SHA-256 `2619af29ebc5e5b3…`)
  - `Policy(n=50, h=5, structure='single', buffer=True, lots=True, block_opening_limit=True, capital=1e6, buy_blocks=True, sell_blocks=True, adjust_limit_reference=True, limit_mode='price_band', sort_sell_cashflows=True, last_known_cost_fallback=True)`
  - Commission `max(5 RMB, 2 bp × notional)` (`commission` + `minimum_premium`), sell stamp duty `10 bp` before `2023-08-28` and `5 bp` on/after `2023-08-28`, market impact `min(10%, vol20_{t-1} × sqrt(notional / max(size_proxy_{t-1}, 1)))`.
- **Canonical P0-1 tick-spread cost update:** `D:\quant\research_reframe\p0\p0_1_tick_cost.py` (`tick_engine()`, SHA-256 `322befed58ecc1f0…`) — sets one-way half-spread to `max(5 bp, 0.5 × 0.01 / open_price)` in both `fees()` and `buy_value()` (established as project default in `D:\quant\research_reframe\ideas\P0_RESULTS.md` §1, where Phase 1 `L3Rank` moved from `13.69%` to `11.63%` net vs `27.17%` gross).
- **Performance & cost helpers:** `D:\quant\research_reframe\decision.py` (`performance`), `D:\quant\research_reframe\reconcile_v2.py` (`describe_costs`), `D:\quant\research_reframe\ranking_v2.py` (`daily_ic`).
- **R0 runner & tests:** `D:\quant\research_reframe\l6\r0\backtest.py`, `D:\quant\research_reframe\l6\r0\test_r0.py`, `D:\quant\research_reframe\l6\r0\report.py`.

### Verification & Audit Identities
- **Engine reproduction check (`test_r0.py`):** Running our imported `tick_engine()` and `decision_v2.run_ledger` on Phase 1 `L3Rank` `2022–2023` predictions (`S2` only, strictly `<= 2023-12-31`, zero reads `>= 2024-01-01`) reproduced `D:\quant\research_reframe\data\p0\p0_1_returns.csv` `S2` `end_nav`, `annual_return`, `max_drawdown`, and `sharpe` to `< 1e-6` relative error across `gross`, `old` (flat 5bp), and `tick`.
- **Accounting closure:** Across all 16 backtest trajectories, maximum daily open-cash identity error is `7.412e-10 RMB` and maximum terminal asset-PnL identity error is `1.630e-09 RMB`; minimum cash `>= 0` and minimum NAV `> 0` on every day.
- **Resources & logging:** Elapsed `66.99s`, peak RSS `2.113 GiB` (`<= 5.0 GiB`). Run logged to `D:\quant\research_reframe\research_log\attempts.jsonl` (`trial_family='l6_r0_backtest'`, `fits=0`, `test_access=false`, `holdout_access=false`).

### Deviations & Structural Differences vs Phase 1 V2 / P0-1
1. **Zero cost-model deviations:** The exact `decision_v2.py` ledger and `p0/p0_1_tick_cost.py` `tick_engine()` were invoked without changing any fee formula, lot rule, limit-block rule, or buffer logic. Flat-5bp (`decision_v2.py` unmodified) and `stale20` are reported alongside canonical `net_tick` + `carry`.
2. **Validation predictions vs Phase 1 test predictions (protocol-mandated):** R0 evaluates the frozen **validation** predictions for folds `2023/2024/2025` (validating `2022/2023/2024`, where each fold's 4-point LightGBM grid and early stopping were selected on that validation year), rather than Phase 1 V2/P0-1's rolling *test* predictions (`2022–2026-09`). Consequently, C0's `S2` (`2022–2023`) net return (`-3.46%`) is not directly comparable to Phase 1 P0-1 `L3Rank`'s `S2` (`+9.56%`), while C0 vs C1 within R0 is strictly apples-to-apples (identical folds, splits, 4-point grid, dates, and ledger).
3. **Year-end validation purge gaps (`224` vs `236` signal days/year):** Validation folds have a 6-day start embargo and 12-day year-end purge (`2022-01-12`–`2022-12-14`, `2023-01-11`–`2023-12-13`, `2024-01-10`–`2024-12-13`). Under unmodified `decision_v2.run_ledger`, days with no prior-day signal (`Dec 16`–`Jan 11` and `2024-12-16`–`2024-12-31`) skip scheduled reviews and hold existing ~50 positions marked-to-market (still retrying `pending_exit` sells), matching how `portfolio_v2.py` handles year-start embargo gaps.
4. **`S3` horizon truncation (`<= 2024-12-31`):** Because test years `>= 2025-01-01` and sealed data `>= 2026-10-01` are strictly forbidden, `S3` (`>= 2024-01-01`) covers calendar year `2024` only (`242` trading days, identical to the `2024` row) rather than `2024–2026-09` (`666` days in P0-1).
5. **Market panel start date:** Loaded `2020-01-02`–`2024-12-31` (matching `portfolio_v2.py`'s full pre-2022 history for `factor.shift(1)` and `last_sigma`/`last_amount` fallbacks, strictly bounded `<= 2024-12-31`).
