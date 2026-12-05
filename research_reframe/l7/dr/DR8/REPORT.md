# DR8 — Minute Lead-Lag Census Report (Prerequisite for MF)

- **Verdict:** **`PASS_PAIRWISE_GATE`** (`Discovery 2020–2021`: `PASS`, `Replication 2022–2024`: `PASS`; Collective raw size/liquidity advection: `PERSISTS`).
- **Data discipline:** `2020–2021` is the fresh discovery window for minute lead-lag; **`2022–2024` is already spent, so all 2022–2024 replication results are descriptive / candidate-only**. Strictly `date <= 2024-12-31` asserted on every load; B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`), 09:30 auction, 14:56–15:00 closing auction, and lunch-break/overnight transitions excluded; zero interpolation.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR8/PREREG.md) (`sha256`: `36a7a8abea5e64e0521343e48feb266367097ecbf56f195a5181ddc2a06e2a5a`).

## 1. Opening Returns Context Table (DR8 Sample Universe Benchmarks)

DR8 is a minute-bar cross-stock lead-lag census (no trading ledger in the frozen primary; turnover is `—`). For standardized return context across lenses and calendar years:

| Variant | Lens / Year | Days | CAGR | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DR8 Top-800 Liquid EW** | Full (2020–2024) | 1211 | -6.30% | -6.25% | -1.27 | 1.31 | -58.14% | -0.11 | -0.124 | — |
| **DR8 Top-800 Liquid EW** | ex-BSE (2020–2024) | 1211 | -6.27% | -6.21% | -1.26 | 1.31 | -58.11% | -0.11 | -0.123 | — |
| **DR8 Top-800 Liquid EW** | ex-2024-09..11 | 1153 | -12.26% | -12.57% | -4.03 | 1.16 | -57.80% | -0.21 | -0.421 | — |
| **DR8 Top-800 Liquid EW** | 2020 (Discovery) | 242 | +15.68% | +13.99% | +7.51 | 1.72 | -19.54% | +0.80 | 0.643 | — |
| **DR8 Top-800 Liquid EW** | 2021 (Discovery) | 243 | +4.68% | +4.39% | +2.67 | 0.85 | -12.36% | +0.38 | 0.324 | — |
| **DR8 Top-800 Liquid EW** | 2022 (Replication) | 242 | -30.26% | -34.61% | -13.10 | 1.19 | -31.98% | -0.95 | -1.349 | — |
| **DR8 Top-800 Liquid EW** | 2023 (Replication) | 242 | -11.23% | -11.44% | -4.11 | 0.62 | -21.86% | -0.51 | -0.584 | — |
| **DR8 Top-800 Liquid EW** | 2024 (Replication) | 242 | -3.69% | -3.61% | +0.66 | 2.19 | -28.12% | -0.13 | 0.050 | — |
| **All A-Share Non-B EW** | Full (2020–2024) | 1211 | +8.53% | +7.86% | +4.42 | 1.17 | -32.42% | +0.26 | 0.459 | — |
| **All A-Share Non-B EW** | ex-BSE (2020–2024) | 1211 | +7.52% | +6.97% | +4.05 | 1.17 | -33.93% | +0.22 | 0.421 | — |
| **All A-Share Non-B EW** | ex-2024-09..11 | 1153 | +0.90% | +0.86% | +1.36 | 1.00 | -32.42% | +0.03 | 0.153 | — |
| **All A-Share Non-B EW** | 2020 (Discovery) | 242 | +16.58% | +14.73% | +7.33 | 1.23 | -13.54% | +1.22 | 0.742 | — |
| **All A-Share Non-B EW** | 2021 (Discovery) | 243 | +26.90% | +22.88% | +9.98 | 0.52 | -11.21% | +2.40 | 1.549 | — |
| **All A-Share Non-B EW** | 2022 (Replication) | 242 | -11.79% | -12.05% | -3.84 | 1.13 | -28.89% | -0.41 | -0.407 | — |
| **All A-Share Non-B EW** | 2023 (Replication) | 242 | +10.07% | +9.21% | +4.22 | 0.41 | -13.23% | +0.76 | 0.738 | — |
| **All A-Share Non-B EW** | 2024 (Replication) | 242 | +4.74% | +4.45% | +4.38 | 2.55 | -29.99% | +0.16 | 0.307 | — |

## 2. Frozen Primary — Month-to-Month Persistence of Top-1% Directed Pairs (5-Min Lag-1)

Primary specification: **C3 delay-residualized** 5-min returns (removing each stock's own lags `0..3` on market EW, leave-one-out PIT `sw_l1` industry group, and own `AR(2)`), Top-800 PIT liquid non-B-shares, `B = 100` circular-time-shift nulls per transition.

| Spec / Lens | Trans. | Top-1% Same-Sign Overlap | Null Overlap | Excess (Ratio) | `p_perm` (Ov) | Next-Mo Signed Corr (`p`) | Storey `π₁` (`p`) | Same `sw_l1` | Hi-Liq Leads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C3 Resid — Discovery (2020–2021)** | 23 | 1.775% | 0.504% | +1.271 pp (3.52×) | 0.0099 | +0.00616 (0.0099) | 0.138 (0.0099) | 12.184% | 51.346% |
| **C3 Resid — Replication (2022–2024)** | 35 | 1.922% | 0.512% | +1.410 pp (3.75×) | 0.0099 | +0.00880 (0.0099) | 0.171 (0.0099) | 13.508% | 51.448% |
| C3 Resid — Repl. ex-BSE | 35 | 1.922% | 0.514% | +1.408 pp (3.74×) | 0.0099 | +0.00880 (0.0099) | 0.172 (0.0099) | 13.500% | 51.444% |
| C3 Resid — Repl. ex-2024-09..11 | 31 | 1.930% | 0.510% | +1.420 pp (3.78×) | 0.0099 | +0.00886 (0.0099) | 0.166 (0.0099) | 13.448% | 51.426% |
| Raw Mkt-Dem — Discovery (2020–2021) | 23 | 2.629% | 0.504% | +2.126 pp (5.22×) | 0.0099 | +0.01962 (0.0099) | 0.378 (0.0099) | 15.194% | 53.658% |
| Raw Mkt-Dem — Replication (2022–2024) | 35 | 2.074% | 0.512% | +1.562 pp (4.05×) | 0.0099 | +0.01650 (0.0099) | 0.389 (0.0099) | 12.396% | 50.632% |
| Raw Mkt-Dem — Repl. ex-2024-09..11 | 31 | 2.242% | 0.515% | +1.727 pp (4.36×) | 0.0099 | +0.01822 (0.0099) | 0.390 (0.0099) | 12.838% | 50.855% |

### Per Calendar Year (C3 Delay-Residualized Top-1% Persistence)

| Year | Trans. | Top-1% Same-Sign Overlap | Null Overlap | Excess (Ratio) | `p_perm` (Ov) | Next-Mo Signed Corr (`p`) | Storey `π₁` (`p`) | Same `sw_l1` | Hi-Liq Leads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2020 | 11 | 1.655% | 0.506% | +1.150 pp (3.27×) | 0.0099 | +0.00538 (0.0099) | 0.120 (0.0099) | 12.941% | 51.452% |
| 2021 | 11 | 1.900% | 0.502% | +1.397 pp (3.78×) | 0.0099 | +0.00690 (0.0099) | 0.158 (0.0099) | 11.347% | 51.215% |
| 2022 | 11 | 1.664% | 0.514% | +1.150 pp (3.24×) | 0.0099 | +0.00739 (0.0099) | 0.157 (0.0099) | 12.672% | 51.147% |
| 2023 | 11 | 1.930% | 0.508% | +1.422 pp (3.80×) | 0.0099 | +0.00796 (0.0099) | 0.154 (0.0099) | 14.405% | 51.395% |
| 2024 | 11 | 2.178% | 0.518% | +1.660 pp (4.20×) | 0.0099 | +0.01071 (0.0099) | 0.198 (0.0099) | 13.368% | 51.600% |

## 3. Group → Stock Lagged Correlation Persistence (PIT `sw_l1`, Excluding Own Group)

Notes: `2021-07 -> 2021-08` transition excluded from `sw_l1` group-ID matching because Shenwan L1 codes changed on `2021-07-30`.

| Lens | Trans. | Top-1% Same-Sign Overlap | Null Overlap | Excess (Ratio) | `p_perm` (Ov) | Next-Mo Signed Corr (`p`) | Storey `π₁` (`p`) | Same `sw_l1` | Hi-Liq Leads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Group→Stock C3 — Discovery (2020–2021) | 22 | 6.618% | 0.517% | +6.101 pp (12.79×) | 0.0099 | +0.02565 (0.0099) | 0.301 (0.0099) | — | — |
| Group→Stock C3 — Replication (2022–2024) | 35 | 6.066% | 0.507% | +5.560 pp (11.97×) | 0.0099 | +0.03057 (0.0099) | 0.377 (0.0099) | — | — |
| Group→Stock C3 — Repl. ex-2024-09..11 | 31 | 6.422% | 0.506% | +5.916 pp (12.70×) | 0.0099 | +0.03219 (0.0099) | 0.392 (0.0099) | — | — |

## 4. Collective Lead-Lag Along Size / Liquidity Axis (O1 T2, 10 PIT Deciles)

`Adv(Δt) = mean_{k1 > k2}[corr(D_{k1}(t), D_{k2}(t+Δt)) - corr(D_{k2}(t), D_{k1}(t+Δt))]`, where `D10` = highest liquidity decile and `D1` = lowest liquidity decile (full non-B-share universe, 5-min bars strictly within half-day sessions).

| Slice | Series | Lag (5m) | `corr(D10→D1)` | `corr(D1→D10)` | `D10→D1 − D1→D10` | Mean Advection (`hi>lo`) | `p_shift` | `p_perm` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Discovery (2020–2021) | Raw 5m | +1 (5m) | +0.2211 | -0.0491 | +0.2702 | +0.11190 | 0.0050 | 0.0050 |
| Discovery (2020–2021) | Mkt-Demeaned | +1 (5m) | -0.0064 | +0.0886 | -0.0950 | +0.06235 | 0.0050 | 0.0050 |
| Discovery (2020–2021) | C3 Resid | +1 (5m) | +0.2626 | -0.0377 | +0.3003 | +0.11862 | 0.0050 | 0.0050 |
| Replication (2022–2024) | Raw 5m | +1 (5m) | +0.1906 | -0.0194 | +0.2100 | +0.07713 | 0.0050 | 0.0050 |
| Replication (2022–2024) | Mkt-Demeaned | +1 (5m) | -0.0840 | +0.0222 | -0.1062 | +0.05199 | 0.0050 | 0.0050 |
| Replication (2022–2024) | C3 Resid | +1 (5m) | +0.2154 | -0.0204 | +0.2358 | +0.08708 | 0.0050 | 0.0050 |
| Repl. ex-BSE | Raw 5m | +1 (5m) | +0.1473 | -0.0095 | +0.1568 | +0.06234 | 0.0050 | 0.0050 |
| Repl. ex-BSE | Mkt-Demeaned | +1 (5m) | -0.1328 | -0.0008 | -0.1320 | +0.05535 | 0.0050 | 0.0050 |
| Repl. ex-BSE | C3 Resid | +1 (5m) | +0.1729 | -0.0114 | +0.1843 | +0.07169 | 0.0050 | 0.0050 |
| Repl. ex-2024-09..11 | Raw 5m | +1 (5m) | +0.1923 | +0.0020 | +0.1903 | +0.07362 | 0.0050 | 0.0050 |
| Repl. ex-2024-09..11 | Mkt-Demeaned | +1 (5m) | -0.1157 | +0.0172 | -0.1328 | +0.06282 | 0.0050 | 0.0050 |
| Repl. ex-2024-09..11 | C3 Resid | +1 (5m) | +0.2121 | -0.0038 | +0.2159 | +0.08274 | 0.0050 | 0.0050 |

## 5. Interpretation & Implication for MF

- **Before vs After C3 own-lag removal:** Raw market-demeaned Top-1% overlap is `2.629%` (Discovery) / `2.074%` (Replication) with higher-liquidity leader share `53.658%` / `50.632%`. After removing each stock's own lag on market, PIT `sw_l1`, and own AR(2), Top-1% same-sign overlap is `1.775%` (null `0.504%`, `p=0.0099`) in Discovery and `1.922%` (null `0.512%`, `p=0.0099`) in Replication.
- **Collective advection (T2):** Raw 5-min high-to-low liquidity advection `Adv(+1)` is `+0.11190` (`p_shift=0.0050`) in Discovery and `+0.07713` (`p_shift=0.0050`) in Replication; after removing each decile's own lag on market & AR(2), `Adv(+1)` drops to `+0.11862` (Discovery) and `+0.08708` (Replication).
- **MF Gate Verdict:** `PASS_PAIRWISE_GATE`. Pairwise minute lead-lag persists above the circular-shift null after C3 delay removal.

## 6. Artifacts

- [`dr8_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR8/results/dr8_summary.json)
- [`dr8_monthly_transitions.csv`](file:///D:/quant/research_reframe/l7/dr/DR8/results/dr8_monthly_transitions.csv)
- [`dr8_advection.csv`](file:///D:/quant/research_reframe/l7/dr/DR8/results/dr8_advection.csv)
- Elapsed: `708.1s`, RSS: `1.33 GiB`.
