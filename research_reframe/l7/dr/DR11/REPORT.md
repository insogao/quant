# DR11 — Long-Only Drawdown Reduction Report

- **Verdict:** **`LONG_ONLY_DD_REDUCTION_CANDIDATE`** (Qualified descriptive candidates: `['(a1) B Liq-Balanced (33/33/34)']`; Partial tradeoffs: `['(b-ii) WF B+CB MinCDaR95']`).
- **Governance & data discipline:** **`2022–2024` is already spent across stock (`C1_POS`, Module B) and CB (`l7/cbx`) work, so ALL results in DR11 are strictly descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load; zero interpolation; no futures/shorting; fixed **242-day / calendar-time / actual-year** annualisation (`common/report.py`).
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR11/PREREG.md) (`sha256`: `03ce4c493020e5d92e135581d0c192b3acd30fa76c0214264555014984a6c90e`).
- **Walk-forward OOS window:** Expanding window, monthly re-estimated from strictly `<= t-1` with minimum `120` prior trading days -> active OOS window starts **`2022-08-01`** (`588` trading days, `29` monthly re-estimations). Full 2022–2024 tables use `w_B = 1.0` during the initial 120-day warmup (`2022-01..2022-07`); exact pure-OOS comparisons are in §3.

## 1. Opening Returns Table (Full 2022–2024 Three Lenses + Per Year, Fixed 242-Day / Actual-Yr)

*(Walk-forward rows hold `w_B = 1.0` during the 120-day warmup in 2022 H1; see §3 for the pure post-warmup OOS comparison across all arms on identical dates.)*

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary B (100/0)** | Full | 720 | +24.45% | +24.49% | +21.87% | +10.04 | 0.99 | -26.88% | +0.91 | 1.108 | 3.48x |
| **Primary B (100/0)** | ex-BSE | 720 | +19.48% | +19.51% | +17.79% | +8.30 | 0.94 | -27.66% | +0.70 | 0.941 | 3.22x |
| **Primary B (100/0)** | ex-2024-09..11 | 662 | +7.14% | +6.56% | +6.90% | +3.64 | 0.78 | -26.88% | +0.27 | 0.452 | 3.34x |
| **Primary B (100/0)** | 2022 | 236 | +21.03% | (actual yr) | +19.57% | +8.90 | 0.81 | -14.01% | +1.50 | 1.087 | 4.27x |
| **Primary B (100/0)** | 2023 | 242 | +15.73% | (actual yr) | +14.61% | +6.30 | 0.26 | -8.05% | +1.95 | 1.364 | 2.60x |
| **Primary B (100/0)** | 2024 | 242 | +36.87% | (actual yr) | +31.39% | +14.88 | 1.91 | -26.88% | +1.37 | 1.185 | 3.59x |
| **(a1) B Liq-Balanced (33/33/34)** | Full | 720 | +18.91% | +18.94% | +17.32% | +7.82 | 0.66 | -18.13% | +1.04 | 1.056 | 3.15x |
| **(a1) B Liq-Balanced (33/33/34)** | ex-BSE | 720 | +17.40% | +17.43% | +16.04% | +7.30 | 0.67 | -18.07% | +0.96 | 0.982 | 3.11x |
| **(a1) B Liq-Balanced (33/33/34)** | ex-2024-09..11 | 662 | +9.72% | +8.92% | +9.28% | +4.35 | 0.51 | -18.13% | +0.54 | 0.667 | 3.07x |
| **(a1) B Liq-Balanced (33/33/34)** | 2022 | 236 | +14.33% | (actual yr) | +13.73% | +6.32 | 0.64 | -13.12% | +1.09 | 0.869 | 4.13x |
| **(a1) B Liq-Balanced (33/33/34)** | 2023 | 242 | +11.52% | (actual yr) | +10.91% | +4.70 | 0.19 | -8.08% | +1.43 | 1.179 | 2.10x |
| **(a1) B Liq-Balanced (33/33/34)** | 2024 | 242 | +31.30% | (actual yr) | +27.23% | +12.42 | 1.16 | -17.39% | +1.80 | 1.267 | 3.24x |
| **(a2) B sg0-Cap 50%** | Full | 720 | +21.97% | +22.01% | +19.86% | +9.02 | 0.81 | -22.92% | +0.96 | 1.102 | 3.39x |
| **(a2) B sg0-Cap 50%** | ex-BSE | 720 | +19.09% | +19.12% | +17.47% | +8.01 | 0.79 | -23.46% | +0.81 | 0.994 | 3.17x |
| **(a2) B sg0-Cap 50%** | ex-2024-09..11 | 662 | +8.26% | +7.58% | +7.94% | +3.93 | 0.65 | -22.92% | +0.36 | 0.538 | 3.31x |
| **(a2) B sg0-Cap 50%** | 2022 | 236 | +15.86% | (actual yr) | +15.10% | +6.98 | 0.73 | -14.48% | +1.10 | 0.897 | 4.21x |
| **(a2) B sg0-Cap 50%** | 2023 | 242 | +14.56% | (actual yr) | +13.59% | +5.85 | 0.23 | -7.95% | +1.83 | 1.339 | 2.49x |
| **(a2) B sg0-Cap 50%** | 2024 | 242 | +36.03% | (actual yr) | +30.77% | +14.19 | 1.47 | -22.92% | +1.57 | 1.286 | 3.48x |
| **CB Top-10 H=5 (4bp/side)** | Full | 719 | +9.70% | +9.71% | +9.25% | +4.19 | 0.36 | -11.53% | +0.84 | 0.765 | 33.69x |
| **CB Top-10 H=5 (4bp/side)** | ex-2024-09..11 | 661 | +5.31% | +4.88% | +5.18% | +2.47 | 0.33 | -11.53% | +0.46 | 0.474 | 33.40x |
| **CB Top-10 H=5 (4bp/side)** | 2022 | 235 | +10.58% | (actual yr) | +10.35% | +4.70 | 0.42 | -10.70% | +0.99 | 0.796 | 35.04x |
| **CB Top-10 H=5 (4bp/side)** | 2023 | 242 | +4.86% | (actual yr) | +4.75% | +2.08 | 0.12 | -6.71% | +0.72 | 0.655 | 30.74x |
| **CB Top-10 H=5 (4bp/side)** | 2024 | 242 | +13.53% | (actual yr) | +12.69% | +5.79 | 0.55 | -10.91% | +1.24 | 0.860 | 35.33x |
| **(b-i) WF B+CB MaxLogG** | Full | 719 | +22.68% | +22.71% | +20.44% | +9.43 | 0.97 | -26.88% | +0.84 | 1.050 | 0.96x |
| **(b-i) WF B+CB MaxLogG** | ex-BSE | 719 | +17.20% | +17.22% | +15.87% | +7.48 | 0.92 | -27.66% | +0.62 | 0.858 | 1.29x |
| **(b-i) WF B+CB MaxLogG** | ex-2024-09..11 | 661 | +5.46% | +5.01% | +5.32% | +2.97 | 0.76 | -26.88% | +0.20 | 0.373 | 1.04x |
| **(b-i) WF B+CB MaxLogG** | 2022 | 235 | +15.88% | (actual yr) | +15.18% | +7.03 | 0.76 | -14.01% | +1.13 | 0.890 | 2.93x |
| **(b-i) WF B+CB MaxLogG** | 2023 | 242 | +15.73% | (actual yr) | +14.61% | +6.30 | 0.26 | -8.05% | +1.95 | 1.364 | 0.00x |
| **(b-i) WF B+CB MaxLogG** | 2024 | 242 | +36.87% | (actual yr) | +31.39% | +14.88 | 1.91 | -26.88% | +1.37 | 1.185 | 0.00x |
| **(b-ii) WF B+CB MinCDaR95** | Full | 719 | +11.52% | +11.53% | +10.90% | +5.01 | 0.50 | -16.40% | +0.70 | 0.778 | 0.42x |
| **(b-ii) WF B+CB MinCDaR95** | ex-BSE | 719 | +10.97% | +10.98% | +10.41% | +4.81 | 0.51 | -16.34% | +0.67 | 0.744 | 0.41x |
| **(b-ii) WF B+CB MinCDaR95** | ex-2024-09..11 | 661 | +6.13% | +5.63% | +5.95% | +2.93 | 0.47 | -16.40% | +0.37 | 0.471 | 0.45x |
| **(b-ii) WF B+CB MinCDaR95** | 2022 | 235 | +13.09% | (actual yr) | +12.67% | +5.93 | 0.69 | -14.01% | +0.93 | 0.785 | 0.74x |
| **(b-ii) WF B+CB MinCDaR95** | 2023 | 242 | +9.05% | (actual yr) | +8.66% | +3.72 | 0.14 | -6.67% | +1.36 | 1.100 | 0.14x |
| **(b-ii) WF B+CB MinCDaR95** | 2024 | 242 | +12.10% | (actual yr) | +11.42% | +5.40 | 0.68 | -16.40% | +0.74 | 0.719 | 0.39x |
| **(b-ref) Fixed 50/50 B+CB** | Full | 719 | +17.30% | +17.32% | +15.96% | +7.13 | 0.53 | -18.38% | +0.94 | 1.074 | 0.11x |
| **(b-ref) Fixed 50/50 B+CB** | ex-BSE | 719 | +14.82% | +14.84% | +13.82% | +6.23 | 0.52 | -18.79% | +0.79 | 0.954 | 0.10x |
| **(b-ref) Fixed 50/50 B+CB** | ex-2024-09..11 | 661 | +6.48% | +5.95% | +6.28% | +3.03 | 0.43 | -18.38% | +0.35 | 0.508 | 0.11x |
| **(b-ref) Fixed 50/50 B+CB** | 2022 | 235 | +16.14% | (actual yr) | +15.41% | +6.85 | 0.48 | -10.54% | +1.53 | 1.089 | 0.13x |
| **(b-ref) Fixed 50/50 B+CB** | 2023 | 242 | +10.26% | (actual yr) | +9.77% | +4.18 | 0.15 | -6.77% | +1.52 | 1.201 | 0.07x |
| **(b-ref) Fixed 50/50 B+CB** | 2024 | 242 | +25.46% | (actual yr) | +22.68% | +10.35 | 0.98 | -18.38% | +1.38 | 1.151 | 0.15x |
| **(c) WF Const-Cash MaxLogG** | Full | 719 | +24.49% | +24.52% | +21.90% | +10.05 | 0.99 | -26.88% | +0.91 | 1.109 | 0.00x |
| **(c) WF Const-Cash MaxLogG** | ex-BSE | 719 | +19.50% | +19.53% | +17.82% | +8.31 | 0.94 | -27.66% | +0.71 | 0.942 | 0.00x |
| **(c) WF Const-Cash MaxLogG** | ex-2024-09..11 | 661 | +7.15% | +6.56% | +6.91% | +3.65 | 0.79 | -26.88% | +0.27 | 0.452 | 0.00x |
| **(c) WF Const-Cash MaxLogG** | 2022 | 235 | +21.03% | (actual yr) | +19.65% | +8.94 | 0.82 | -14.01% | +1.50 | 1.090 | 0.00x |
| **(c) WF Const-Cash MaxLogG** | 2023 | 242 | +15.73% | (actual yr) | +14.61% | +6.30 | 0.26 | -8.05% | +1.95 | 1.364 | 0.00x |
| **(c) WF Const-Cash MaxLogG** | 2024 | 242 | +36.87% | (actual yr) | +31.39% | +14.88 | 1.91 | -26.88% | +1.37 | 1.185 | 0.00x |

## 2. Part (a) — Liquidity-Balanced B (`M/3` per Tercile) & `sg0 <= 50%` Cap vs Primary B

Exact Primary B parity check vs `common.ledger.run_loser_exit_ledger`: max `|ΔNAV| = 4.66e-10` RMB.

| Variant | Mean `sg0`/`sg1`/`sg2` Wt | Full Log-G (`p` vs B) | Full MDD | Full Calmar | Full `sg0 β` | `ex-BSE` Log-G / MDD / `sg0 β` | `ex-ep` Log-G (`p` vs B) / MDD / Calmar | Ann. TO (242) | Static Cash @ Same Full MDD (`e*`, Log-G, Calmar) |
|---|---|---:|---:|---:|---:|---|---|---:|---|
| **Primary B (100/0)** | 75.9% / 15.0% / 8.9% | +21.87% (`ref`) | -26.88% | +0.91 | 0.767 | +17.79% / -27.66% / 0.757 | +6.90% (`ref`) / -26.88% / +0.27 | 3.48x | `e=1.00`, +21.87%, +0.91 |
| **(a1) B Liq-Balanced (33/33/34)** | 32.6% / 32.3% / 35.0% | +17.32% (`p=0.4687`) | -18.13% | +1.04 | 0.600 | +16.04% / -18.07% / 0.601 | +9.28% (`p=0.6169`) / -18.13% / +0.54 | 3.15x | `e=0.64`, +14.66%, +0.87 |
| **(a2) B sg0-Cap 50%** | 48.4% / 31.1% / 20.3% | +19.86% (`p=0.4943`) | -22.92% | +0.96 | 0.685 | +17.47% / -23.46% / 0.675 | +7.94% (`p=0.6713`) / -22.92% / +0.36 | 3.39x | `e=0.84`, +18.60%, +0.89 |

## 3. Part (b) & (c) — B + CB Sleeve (`4 bp/side`) Correlation, Walk-Forward Optimisers & Constant-Cash Benchmark

### 3.1 Daily Return Correlation: Primary B vs CB Top-10 H=5 (`4.0 bp/side`, RT = `8.00 bps`, Ann. TO = `33.69x`)

| Lens / Year | Days | Pearson (All) | Spearman (All) | B Worst-10% Days (`N`, Thresh) | Pearson (Worst 10%) | Spearman (Worst 10%) | Mean B on Worst 10% | Mean CB on Worst 10% | CB > 0% Share | Pearson (Worst 5%) | Mean CB on Worst 5% |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Full (2022–2024)** | 719 | +0.652 | +0.625 | 72 (`<=-1.25%`) | +0.680 | +0.521 | -2.49% | -0.89% | 13.9% | +0.717 | -1.26% |
| **ex-BSE (B_exbse vs CB)** | 719 | +0.658 | +0.647 | 72 (`<=-1.28%`) | +0.676 | +0.546 | -2.53% | -0.93% | 11.1% | +0.696 | -1.31% |
| **ex-2024-09..11** | 661 | +0.609 | +0.618 | 67 (`<=-1.24%`) | +0.596 | +0.515 | -2.42% | -0.86% | 13.4% | +0.631 | -1.16% |
| **2022** | 235 | +0.584 | +0.599 | 24 (`<=-1.47%`) | +0.581 | +0.544 | -2.47% | -0.78% | 25.0% | +0.497 | -1.21% |
| **2023** | 242 | +0.584 | +0.616 | 25 (`<=-0.79%`) | +0.476 | +0.373 | -1.17% | -0.35% | 20.0% | +0.481 | -0.54% |
| **2024** | 242 | +0.713 | +0.670 | 25 (`<=-1.89%`) | +0.818 | +0.755 | -3.41% | -1.23% | 4.0% | +0.798 | -1.74% |

### 3.2 Pure Post-Warmup OOS Comparison (`2022-08-01` – `2024-12-31`, `588` Trading Days)

All arms evaluated on the exact same post-warmup OOS dates (monthly sleeve rebalance costs: `10 bp` equity + `4 bp` CB one-way).

| Variant | Mean `w_B` (Min–Max) | OOS CAGR (242 / Cal) | OOS Log-G | OOS MDD | OOS CDaR95 | OOS Calmar | OOS Sharpe | OOS `sg0 β` | `ex-ep` OOS Log-G / MDD / Calmar | Static Cash @ Same OOS MDD (`e*`, Log-G, Calmar) |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| **Primary B (100/0 ref)** | 100% (stock) | +24.53% / +24.63% | +21.93% | -26.88% | -17.16% | +0.91 | 1.113 | 0.759 | +3.23% / -26.88% / +0.12 | `e=1.00`, +21.93%, +0.91 |
| **(a1) B Liq-Balanced (33/33/34)** | 100% (stock) | +20.51% / +20.59% | +18.65% | -18.13% | -9.97% | +1.13 | 1.156 | 0.582 | +8.76% / -18.13% / +0.50 | `e=0.64`, +14.70%, +0.87 |
| **(a2) B sg0-Cap 50%** | 100% (stock) | +23.19% / +23.29% | +20.86% | -22.92% | -13.41% | +1.01 | 1.169 | 0.669 | +6.07% / -22.92% / +0.27 | `e=0.84`, +18.65%, +0.89 |
| **CB Top-10 H=5 (4bp/side)** | 0% (CB) | +6.32% / +6.35% | +6.13% | -11.53% | -8.13% | +0.55 | 0.556 | 0.325 | +0.70% / -11.53% / +0.06 | `e=0.40`, +9.30%, +0.84 |
| **(b-i) WF B+CB MaxLogG** | 95.0% (8%–100%) | +22.32% / +22.41% | +20.15% | -26.88% | -17.16% | +0.83 | 1.041 | 0.744 | +1.25% / -26.88% / +0.05 | `e=1.00`, +21.93%, +0.91 |
| **(b-ii) WF B+CB MinCDaR95** | 29.3% (8%–46%) | +8.85% / +8.89% | +8.48% | -16.40% | -11.40% | +0.54 | 0.689 | 0.422 | +2.04% / -16.40% / +0.13 | `e=0.58`, +13.28%, +0.87 |
| **(b-ref) Fixed 50/50 B+CB** | 50.0% (50%–50%) | +15.44% / +15.51% | +14.36% | -18.38% | -11.99% | +0.84 | 0.986 | 0.541 | +2.12% / -18.38% / +0.12 | `e=0.65`, +14.91%, +0.87 |
| **(c) WF Const-Cash MaxLogG** | 100.0% (100%–100%) | +24.53% / +24.63% | +21.93% | -26.88% | -17.16% | +0.91 | 1.113 | 0.759 | +3.23% / -26.88% / +0.12 | `e=1.00`, +21.93%, +0.91 |

- **Monthly sleeve-rebalance friction check (0 bp vs 10bp/4bp):** `WF MaxLogG` friction-free OOS Log-G = `+20.31%` (vs `+20.15%` net); `WF MinCDaR95` friction-free OOS Log-G = `+8.55%` (vs `+8.48%` net).

### 3.3 Random CB Sleeve Controls (`B = 50` Replicates Each, Exact Same Walk-Forward Optimiser, Post-Warmup OOS)

| Control Pool (N=10, H=5, 4bp/side) | Solo CB Med Log-G / MDD | WF Obj | Obs Log-G vs Ctrl Med (`[q05, q95]`, `p_perm`) | Obs Calmar vs Ctrl Med (`p_perm`) | Obs CDaR95 vs Ctrl Med (`p_perm`) | `ex-ep` Obs Log-G vs Ctrl Med (`p_perm`) | Ctrl Med `w_B` |
|---|---|---|---|---|---|---|---|
| **RandCB_TopQ_Liq** | -15.63% / -44.04% | MaxLogG | +20.15% vs +21.93% (`[+21.93%, +21.93%]`, `p=1.0000`) | +0.83 vs +0.91 (`p=1.0000`) | -17.16% vs -17.16% (`p=1.0000`) | +1.25% vs +3.23% (`p=1.0000`) | 100.0% |
| **RandCB_TopQ_Liq** | -15.63% / -44.04% | MinCDaR95 | +8.48% vs +15.15% (`[+12.49%, +16.32%]`, `p=1.0000`) | +0.54 vs +0.65 (`p=0.9216`) | -11.40% vs -16.86% (`p=0.0196`) | +2.04% vs -1.94% (`p=0.0196`) | 84.6% |
| **RandCB_All** | -5.87% / -26.06% | MaxLogG | +20.15% vs +21.93% (`[+21.93%, +21.93%]`, `p=1.0000`) | +0.83 vs +0.91 (`p=1.0000`) | -17.16% vs -17.16% (`p=1.0000`) | +1.25% vs +3.23% (`p=1.0000`) | 100.0% |
| **RandCB_All** | -5.87% / -26.06% | MinCDaR95 | +8.48% vs +12.20% (`[+7.95%, +16.96%]`, `p=0.9020`) | +0.54 vs +0.57 (`p=0.6275`) | -11.40% vs -15.74% (`p=0.0196`) | +2.04% vs -0.79% (`p=0.1176`) | 72.3% |
| **RandCB_TopQ_C1** | +0.34% / -18.62% | MaxLogG | +20.15% vs +21.93% (`[+15.99%, +21.93%]`, `p=0.8039`) | +0.83 vs +0.91 (`p=0.8039`) | -17.16% vs -17.16% (`p=0.9412`) | +1.25% vs +3.23% (`p=0.8039`) | 100.0% |
| **RandCB_TopQ_C1** | +0.34% / -18.62% | MinCDaR95 | +8.48% vs +9.44% (`[+6.57%, +13.78%]`, `p=0.6471`) | +0.54 vs +0.48 (`p=0.3333`) | -11.40% vs -15.29% (`p=0.0784`) | +2.04% vs -1.52% (`p=0.1176`) | 43.2% |

### 3.4 Walk-Forward Weight Path Summary (Monthly Expanding-Window Estimates)

| Month | Hist Days | `WF B+CB MaxLogG` `w_B` | `WF B+CB MinCDaR95` `w_B` | `WF Const-Cash MaxLogG` `w_B` |
|---|---:|---:|---:|---:|
| 2022-08 | 131 | 8% | 31% | 100% |
| 2022-09 | 154 | 100% | 32% | 100% |
| 2022-10 | 175 | 49% | 32% | 100% |
| 2022-11 | 191 | 100% | 32% | 100% |
| 2022-12 | 213 | 100% | 35% | 100% |
| 2023-01 | 235 | 100% | 36% | 100% |
| 2023-02 | 251 | 100% | 37% | 100% |
| 2023-03 | 271 | 100% | 39% | 100% |
| 2023-04 | 294 | 100% | 40% | 100% |
| 2023-05 | 313 | 100% | 40% | 100% |
| 2023-06 | 333 | 100% | 40% | 100% |
| 2023-07 | 353 | 100% | 42% | 100% |
| 2023-08 | 374 | 100% | 45% | 100% |
| 2023-09 | 397 | 100% | 45% | 100% |
| 2023-10 | 417 | 100% | 46% | 100% |
| 2023-11 | 434 | 100% | 44% | 100% |
| 2023-12 | 456 | 100% | 45% | 100% |
| 2024-01 | 477 | 100% | 45% | 100% |
| 2024-02 | 499 | 100% | 34% | 100% |
| 2024-03 | 514 | 100% | 17% | 100% |
| 2024-04 | 535 | 100% | 15% | 100% |
| 2024-05 | 555 | 100% | 12% | 100% |
| 2024-06 | 575 | 100% | 13% | 100% |
| 2024-07 | 594 | 100% | 10% | 100% |
| 2024-08 | 617 | 100% | 8% | 100% |
| 2024-09 | 639 | 100% | 8% | 100% |
| 2024-10 | 658 | 100% | 8% | 100% |
| 2024-11 | 676 | 100% | 8% | 100% |
| 2024-12 | 697 | 100% | 9% | 100% |

## 4. Diagnostic Synthesis

1. **Part (a) `B Liq-Balanced (33/33/34)` is the clear long-only winner (descriptive / candidate-only):** Reducing realized `sg0` weight from `75.9%` to `32.6%` cuts `sg0 β` from `0.767` to `0.600`, slashes Full MDD by `32.6%` (`-26.88% → -18.13%`), `ex-BSE` MDD by `34.7%` (`-27.66% → -18.07%`), and OOS CDaR95 by `41.9%` (`-17.16% → -9.97%`), while *raising* Full Calmar (`+0.91 → +1.04`), OOS Calmar (`+0.91 → +1.13`), OOS Sharpe (`1.113 → 1.156`), and **`ex-2024-09..11` Log-Growth (`+6.90% → +9.28%`, Calmar `+0.27 → +0.54`)**, and lowering turnover (`3.48x → 3.15x`). Crucially, it beats static cash at the exact same MDD (`e=0.64`) by `+2.66%/yr` Full (`+17.32%` vs `+14.66%`) and `+3.95%/yr` OOS (`+18.65%` vs `+14.70%`). `B sg0-Cap 50%` sits monotonically between Primary B and `B Liq-Balanced` (`sg0 wt 48.4%`, `sg0 β = 0.685`, Full MDD `-22.92%`, Calmar `+0.96`).
2. **Part (b) B + CB (`4 bp/side`) fails to justify a CB sleeve over `B Liq-Balanced` or static cash:** Daily correlation between Primary B and CB Top-10 H5 is high overall (`+0.652`) and *rises* on B's worst 10% days (`+0.680`, reaching `+0.818` in 2024; CB is positive on only `13.9%` of B's worst 10% days). Walk-forward `MaxLogG` stays at `w_B = 100%` in 27/29 months (`OOS Log-G +20.15%`, MDD `-26.88%`, Calmar `+0.83`). Walk-forward `MinCDaR95` cuts OOS MDD to `-16.40%` (mean `w_B = 29.3%`, dropping to `8%` post-2024-Q1 crash), but collapses OOS Log-Growth to `+8.48%` and Calmar to `+0.54` — strictly underperforming static cash at the same OOS MDD (`e=0.58`: `+13.28%`, Calmar `+0.87`) and failing to beat random CB controls on Calmar (`p = 0.9216` vs `RandCB_TopQ_Liq`, `p = 0.6275` vs `RandCB_All`, `p = 0.3333` vs `RandCB_TopQ_C1`). Even reference `50/50 B+CB` (OOS MDD `-18.38%`, Log-G `+14.36%`, Calmar `+0.84`) is strictly dominated by `B Liq-Balanced` at the same MDD.
3. **Part (c) Walk-forward Constant-Cash (`MaxLogG`) collapses to `100%` equity:** Because expanding-window Kelly (`μ / σ²`) exceeds `1.0` in all `29/29` months (`w_B = 100%` every month), it produces zero cash allocation and zero drawdown reduction.
4. **Why `B Liq-Balanced` works without lookahead or regime timing:** Unlike backward-looking weight optimisers (which cut equity *after* a crash and miss the rebound), static `M/3` tercile slot caps structurally halve `sg0` crowding at entry while keeping `100%` capital invested in `C1_POS` top picks within `sg1` and `sg2`.

## 5. Artifacts

- [`dr11_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR11/results/dr11_summary.json)
- [`dr11_daily_returns.csv`](file:///D:/quant/research_reframe/l7/dr/DR11/results/dr11_daily_returns.csv)
- Elapsed: `55.1s`, RSS: `1.36 GiB`.
