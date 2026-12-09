# L7 HISTX (I061 Z哥 Exit Overlay + I057 Universe Filters) — Report (`REPORT_HISTX.md`)

- **Pre-registration (`PREREG_HISTX.md`) `sha256`:** `318d8ef80c115849ec6b114d4c9b196566760993cb56b38ec8ec2e3ab0a0e2fc`
- **Discovery Span:** `2013-04-01..2021-12-31` (hard cap `<= 2021-12-31`); **Replication:** `2022-01-04..2024-12-31` (`<= 2024-12-31`).
- **Placebo Draws:** `B = 500`; **Secondary RW Surface Count:** `M_sec = 29`.
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

## 1. Opening Returns Table: Base Book (`StdB_Net`) & Benchmarks (`§5`)

### 1.1 Discovery Span (`2013-04-01..2021-12-31`, Hard Cap `<= 2021-12-31`)
> Benchmarks show `LogG (%/yr) / MDD (%)`. Local `cb_quant_db/index_daily` starts **`2018-08-24`** (no pre-`2018-08-24` rows; missing dates are NOT zero-filled). `*` marks partial-year `2018` (`2018-08-24..2018-12-31`, `86` days). Base-book parity vs archived Kaggle `stage1_discovery_returns.parquet`: `max|diff| = 0.0`.

| Lens / Year | Days | Base LogG (%) | Base MDD (%) | Base Calmar | Base Sharpe | Base TO | `EW_Universe_Net` | `EW_MicroCap_Q1_Net` | `CSI300` | `CSI500` | `CSI1000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full` | 2132 | +32.172 | -41.680 | 0.772 | 1.461 | 6.330 | +17.48% / -54.1% | +38.95% / -51.1% | N/A | N/A | N/A |
| `ex-2015` | 1888 | +24.679 | -31.054 | 0.795 | 1.269 | 6.096 | +9.72% / -45.6% | +24.53% / -43.6% | N/A | N/A | N/A |
| `Avail (2018-08..2021-12)` | 815 | +26.169 | -18.775 | 1.394 | 1.431 | 5.879 | +15.27% / -20.3% | +24.86% / -19.2% | +11.76% / -18.2% | +12.37% / -21.6% | +13.31% / -22.2% |
| `2013` | 182 | +36.598 | -13.011 | 2.813 | 1.845 | 7.328 | +21.85% / -16.7% | +42.47% / -15.3% | N/A | N/A | N/A |
| `2014` | 245 | +47.839 | -8.610 | 5.557 | 2.776 | 5.452 | +41.81% / -11.2% | +66.08% / -11.4% | N/A | N/A | N/A |
| `2015` | 244 | +90.148 | -41.680 | 2.163 | 2.504 | 8.144 | +77.52% / -53.6% | +150.52% / -51.1% | N/A | N/A | N/A |
| `2016` | 244 | +23.325 | -26.615 | 0.876 | 0.953 | 5.962 | -1.73% / -33.0% | +38.94% / -29.2% | N/A | N/A | N/A |
| `2017` | 244 | +17.315 | -18.230 | 0.950 | 1.047 | 6.404 | -6.16% / -17.8% | -6.71% / -19.5% | N/A | N/A | N/A |
| `2018` | 243 | -8.636 | -29.171 | -0.296 | -0.206 | 6.413 | -36.57% / -37.9% | -26.80% / -35.0% | -28.30% / -13.0%* | -43.28% / -19.2%* | -41.00% / -20.7%* |
| `2019` | 244 | +31.922 | -14.400 | 2.217 | 1.764 | 5.538 | +24.41% / -20.3% | +35.34% / -16.2% | +30.55% / -13.5% | +23.22% / -21.6% | +22.66% / -22.2% |
| `2020` | 243 | +16.792 | -13.151 | 1.277 | 0.931 | 6.082 | +15.67% / -13.6% | +18.74% / -15.5% | +23.97% / -16.1% | +18.88% / -15.2% | +17.65% / -15.7% |
| `2021` | 243 | +35.088 | -11.151 | 3.147 | 2.299 | 5.907 | +21.34% / -11.4% | +32.38% / -11.5% | -5.32% / -18.2% | +14.42% / -9.6% | +18.59% / -11.2% |

### 1.2 Replication Span (`2022-01-04..2024-12-31`, Hard Cap `<= 2024-12-31`)
> `ex-BSE` excludes BSE tickers (`8*/4*/92*`) from both Base and `EW_*` benchmarks; `CSI300/500/1000` are exchange indices unaffected by BSE.

| Lens | Days | Base LogG (%) | Base MDD (%) | Base Calmar | Base Sharpe | Base TO | `EW_Universe_Net` | `EW_MicroCap_Q1_Net` | `CSI300` | `CSI500` | `CSI1000` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Full` | 726 | +14.150 | -23.315 | 0.607 | 0.810 | 2.867 | -0.44% / -33.2% | +18.03% / -35.0% | -7.58% / -36.1% | -8.37% / -39.5% | -9.87% / -46.4% |
| `ex-BSE` | 726 | +12.896 | -24.119 | 0.535 | 0.756 | 2.650 | -1.63% / -34.5% | +14.62% / -37.7% | -7.58% / -36.1% | -8.37% / -39.5% | -9.87% / -46.4% |
| `ex-2024-09..11` | 668 | +6.398 | -23.315 | 0.274 | 0.435 | 2.910 | -13.15% / -33.2% | +2.83% / -35.0% | -14.21% / -35.6% | -17.51% / -39.4% | -21.25% / -46.4% |

## 2. Final `m = 4` Holm Scorecard (`§2`, All 6 Rules Required)
| Primary | Disc `ΔLogG` (pp/yr) | HAC `t` | Holm `p_adj` | Placebo `p` | `ex-2015 t` | `ΔMDD` (pp) | Rep No-Rev | VWAP5 / NL50 | Pass | Verdict |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| `P1a` | -1.881 | -0.635 | 1.0 | 0.2615 | -0.872 | -0.974 | True | -1.814 / -1.381 | 1/6 | **`FAIL_CLOSED`** |
| `P1b` | -0.002 | -0.001 | 1.0 | 0.006 | -0.557 | -5.241 | False | -0.727 / -0.115 | 1/6 | **`FAIL_CLOSED`** |
| `P2` | 0.345 | 0.998 | 0.636808 | 0.0419 | 1.056 | 0.068 | True | 0.356 / 0.264 | 4/6 | **`FAIL_CLOSED`** |
| `P3` | -7.079 | -4.807 | 1.0 | 1.0 | -4.165 | 0.827 | True | -7.242 / -4.524 | 1/6 | **`FAIL_CLOSED`** |

## 3. P1 Trade-Level Co-Primary (`§2`, Touched Trades Entered `>= 2013-04-01`)
| Primary | Touched Trades | Matched in Base | Entry-Week Clusters | Mean `Δ` Net Log Ret (bp/trade) | Cluster SE (bp) | Clustered `t` | 1-Sided `p` | Holm `p_adj` (`m=4`, Trade) | Effective Holm `p_adj` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1a` | 6888 | 2851 | 417 | -409.21 | 65.34 | -6.262 | 1.0 | 1.0 | 1.0 |
| `P1b` | 3822 | 2263 | 392 | -296.89 | 71.76 | -4.137 | 0.999978 | 1.0 | 1.0 |
> `P1a` (`-409.21 bp/trade`, `t = -6.262`, `p_Holm = 1.0`) and `P1b` (`-296.89 bp/trade`, `t = -4.137`, `p_Holm = 1.0`) both fail the trade-level co-primary. Regardless of the trade-level co-primary, `P1a` and `P1b` fail the geometric (`ΔLogG < 0`) and `ex-2015` (`HAC t = -0.872` / `-0.557 < 1.5`) pass rules.

## 4. Blinded MDE80 (`pp/yr` & IR, `> 2.5 pp/yr` => daily test descriptive-only)
| Primary | Median TE (%/yr) | MDE80 (`pp/yr`) | MDE80 (IR) | Daily Descriptive-Only |
|---|---:|---:|---:|:---:|
| `P1a` | 6.903 | 8.877 | 1.286 | True |
| `P1b` | 4.267 | 5.475 | 1.283 | True |
| `P2` | 0.814 | 0.86 | 1.057 | False |
| `P3` | 3.261 | 3.717 | 1.14 | True |

## 5. Size- & Vol-Adjusted Alpha, Turnover, & Cost (`§5`)
| Primary | `α` (`pp/yr`) | `α` HAC `t` | `β_MC-Univ` | `β_Vol` | Annual TO | Total Fee (RMB) |
|---|---:|---:|---:|---:|---:|---:|
| `P1a` | -0.252 | -0.071 | -0.0956 | 0.0467 | 12.926 | 5210388.98 |
| `P1b` | 0.035 | 0.02 | -0.0082 | 0.0164 | 10.02 | 4454032.03 |
| `P2` | 0.896 | 2.211 | -0.0262 | 0.0 | 6.355 | 2591416.04 |
| `P3` | -3.458 | -2.424 | -0.1805 | 0.0219 | 6.146 | 1283300.6 |

## 6. Secondary Surface (`M_sec = 29`, Descriptive Romano–Wolf)
| Book | Spec | `ΔLogG` (pp/yr) | HAC `t` | MDD (%) | TO | RW `p_adj` |
|---|---|---:|---:|---:|---:|---:|
| `StdB_Net` | `S01_P1ab` | -2.668 | -0.775 | -42.449 | 15.359 | 0.9937 |
| `StdB_Net` | `S02_P1a_Intraday` | -1.698 | -0.467 | -39.603 | 15.127 | 0.993 |
| `StdB_Net` | `S03_FixedStop3pct_Ctrl` | -3.706 | -1.109 | -44.257 | 13.326 | 0.9977 |
| `StdB_Net` | `S04_WikiEntryLow98` | -1.369 | -0.52 | -43.785 | 12.371 | 0.993 |
| `StdB_Net` | `S05_P1b_m2` | -1.837 | -1.128 | -40.952 | 9.78 | 0.9977 |
| `StdB_Net` | `S06_P1b_m4` | 1.042 | 0.59 | -29.511 | 9.963 | 0.8717 |
| `StdB_Net` | `S07_P1a_BE0` | -5.77 | -1.475 | -40.934 | 20.327 | 0.998 |
| `StdB_Net` | `S08_P1a_BE05R` | -2.798 | -0.808 | -39.382 | 17.367 | 0.9937 |
| `StdB_Net` | `S09_P1a_BE10R` | -2.107 | -0.624 | -40.287 | 15.606 | 0.9937 |
| `StdB_Net` | `S10_P1a_1455VWAP` | 1.203 | 0.419 | -39.688 | 12.794 | 0.911 |
| `StdB_Net` | `S11a_P1a_B1Only` | -0.024 | -0.093 | -42.064 | 6.438 | 0.9733 |
| `StdB_Net` | `S11b_P1a_NonB1` | -2.007 | -0.679 | -40.628 | 12.664 | 0.9937 |
| `StdB_Net` | `S11c_P1b_B1Only` | -0.133 | -0.616 | -42.137 | 6.399 | 0.9937 |
| `StdB_Net` | `S11d_P1b_NonB1` | -0.028 | -0.016 | -36.396 | 9.904 | 0.9693 |
| `StdB_Net` | `S12_F1_1p5RMB` | 0.213 | 1.176 | -41.68 | 6.381 | 0.8004 |
| `StdB_Net` | `S13_F1_3p0RMB` | 0.29 | 0.401 | -41.757 | 6.368 | 0.922 |
| `StdB_Net` | `S14_F2_Quintile` | -7.435 | -3.958 | -43.212 | 6.324 | 0.9997 |
| `StdB_Net` | `S15_F1_Plus_F2` | -6.66 | -4.299 | -42.526 | 6.177 | 1.0 |
| `StdB_Net` | `S16_F1_Plus_P1a` | -0.765 | -0.256 | -40.747 | 12.934 | 0.9793 |
| `StdB_PreCost` | `P1a` | 1.364 | 0.464 | -39.308 | 12.983 | 0.898 |
| `StdB_PreCost` | `P1b` | 1.939 | 1.125 | -35.433 | 10.043 | 0.6628 |
| `StdB_PreCost` | `P2` | 0.312 | 0.9 | -41.003 | 6.363 | 0.8404 |
| `StdB_PreCost` | `P3` | -7.755 | -5.212 | -42.29 | 6.159 | 1.0 |
| `StdB_PreCost` | `S15_F1_Plus_F2` | -7.352 | -4.69 | -42.287 | 6.19 | 1.0 |
| `DR11_LiqBal` | `P1a` | -0.608 | -0.205 | -42.609 | 13.917 | 0.9763 |
| `DR11_LiqBal` | `P1b` | 0.467 | 0.25 | -37.876 | 10.824 | 0.9354 |
| `DR11_LiqBal` | `P2` | 0.746 | 1.675 | -46.042 | 6.642 | 0.4455 |
| `DR11_LiqBal` | `P3` | -3.785 | -3.139 | -44.185 | 6.51 | 0.9993 |
| `DR11_LiqBal` | `S15_F1_Plus_F2` | -3.444 | -2.652 | -44.185 | 6.53 | 0.9983 |

## 7. Architect Review

All four fail. Z哥 exits (P1a structural stop, P1b no-rise m=3) are slightly positive before costs (+1.4 / +1.9 pp/yr) but negative net. The overlay roughly doubles turnover, and the cost eats the gain. The E053 per-trade lens did not transfer to Module B.

P2 (<2 RMB) is +0.35 pp/yr, t = 1.0 (size/vol-adjusted α +0.9 pp, t = 2.2; placebo p = 0.04). That is a small positive that misses Holm; it is not adopted, and noted as a possible risk-hygiene rule only.

P3 (bottom-decile liquidity exclusion) is strongly harmful on the fresh span: −7.1 pp/yr, t = −4.8. It reverses the E050 dev-span observation, which is a direct demonstration of why post-hoc dev-span findings must be re-tested on fresh data. The illiquid tail is where the ranker's 2013–2021 edge sits.
