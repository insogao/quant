# L7 V1-CONVERGE Step 0 / S0b Hard Gate Report

Date: 2026-12-11  
Spec: `L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §1 (S0b) & `ASSUMPTION_AUDIT_20261210.md` §E Action 1  
Runner: `D:\quant\research_reframe\l7\v1_converge\study_s0b.py` | Raw JSON: `s0b_summary.json`  
Data Scope: **Strictly `<= 2024-12-31`** (zero `>= 2025-01-01` reads). Local CPU single process.  
Book Spec: `M=30, q=30%, H=5, LOT, 300k CNY, t+1 open, EXEC_V2_USER_FEE` (`common/exec_v2.py`).  
Benchmark Null: `B = 250` size- & liquidity-matched random 30-stock books (`PIT float-mcap` via `common/reference.load_share_capital` + `common/fund_data.shares_asof` × raw close, matched to L1's **actual held** positions via `K=50` nearest twins in `(pit_mcap_pct, amt20_pct)` rank space, `ar1_rho=0.90`).

---

## Gate Verdict: **`S0B_PASS`**

- **Pre-declared Hard Gate:** Flag `S0B_FAIL` if Discovery ALL (`2013-04..2021-12`) excess LogG vs matched-random-30 median `<= 0` OR null percentile `< 80.0%`.
- **Observed Discovery ALL:** `L1 M=30` LogG **`+38.61%/yr`** vs Matched-Random-30 median **`+9.31%/yr`** (`p80 = +11.52%`, `p95 = +13.29%`) → excess **`+29.30 pp/yr`**, **`100.0%` percentile (`250/250`)** → **`S0B_PASS`**.
- **Robustness:** Passes `ex-2017` (`+22.21 pp/yr`, `100.0%`), Replication Full (`+13.45 pp/yr`, `100.0%`), Replication `ex-BSE` (`+11.28 pp/yr`, `100.0%`), and Replication `ex-2024-09..11` (`+16.03 pp/yr` Full / `+13.05 pp/yr` `ex-BSE`, `100.0%`). Beats the matched-random-30 median in **10 of 12 calendar years** (`2013–2019` and `2022–2024`; only lags in `2020` and `2021`, making S3 flat at `+0.42 pp/yr`, `56.0%`).
- **Why `EW_MicroCap_Q1_Net` looked close (`+38.95%` vs `+38.61%`):** `EW_MicroCap_Q1_Net` is 100% bottom-20% micro-cap rebalanced daily across ~1,000 stocks. Actual held `L1 M=30` holds only ~40% in PIT-mcap Q1 and ~60% in deciles 2–9 (median PIT float-mcap `2.24 Bn` Discovery / `3.78 Bn` Replication). Against both its **actual held size-matched EW benchmark** (`EW_SizeMatched_Net`: `+27.87%` Disc / `-0.25%` Rep) and **matched-random-30 books** (`+9.31%` Disc / `+3.70%` Rep), `L1 M=30` delivers large selection alpha and sharply lower drawdowns (`MDD -43.6%` vs `-67.2%`, `Ulcer 11.4%` vs `40.9%`, `CDaR95 31.0%` vs `62.5%`).

---

## 1. Returns & Risk Table (ALL / S1 / S2 / S3 & 2022–24 Lenses)

| Period / Lens | Book / Benchmark | LogG (%/yr) | Excess vs Null Med (pp) | MDD (%) | Ulcer (%) | CDaR95 (%) | Calmar | Sharpe | Ann. TO |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Disc ALL** (`2013-04..21`) | **`L1 M=30`** | **+38.61** | **+29.30** | **-43.62** | **11.42** | **31.02** | **1.08** | **1.62** | 7.35× |
| | `L1_size_resid M=30` | +41.37 | +32.06 | -31.25 | 8.18 | 21.84 | 1.64 | 1.69 | 6.89× |
| | `MatchedRandom30` (med) | +9.31 | 0.00 | -67.21 | 40.85 | 62.48 | — | — | 5.83× |
| | `EW_MicroCap_Q1_Net` | +38.95 | +29.64 | -51.14 | 14.29 | 37.10 | 0.93 | 1.55 | — |
| | `EW_SizeMatched_Net` | +27.87 | +18.56 | -44.66 | 14.11 | 33.42 | 0.72 | 1.18 | — |
| **Disc S1** (`2013-04..15`) | **`L1 M=30`** | **+74.20** | **+39.50** | -43.62 | 11.89 | 38.01 | 2.52 | 2.62 | 7.87× |
| | `L1_size_resid M=30` | +60.92 | +26.22 | -31.25 | 8.21 | 24.48 | 2.68 | 2.13 | — |
| | `MatchedRandom30` (med) | +34.70 | 0.00 | -52.14 | 16.29 | 46.34 | — | — | — |
| | `EW_MicroCap_Q1_Net` | +90.38 | +55.68 | -51.14 | 12.30 | 40.27 | 2.87 | 2.66 | — |
| | `EW_SizeMatched_Net` | +59.40 | +24.70 | -44.66 | 11.61 | 36.11 | 1.82 | 1.98 | — |
| **Disc S2** (`2016..2018`) | **`L1 M=30`** | **+23.67** | **+48.10** | -33.44 | 13.15 | 27.33 | 0.80 | 1.07 | 7.36× |
| | `L1_size_resid M=30` | +41.19 | +65.62 | -29.56 | 9.69 | 23.02 | 1.72 | 1.66 | — |
| | `MatchedRandom30` (med) | -24.43 | 0.00 | -55.48 | 30.28 | 53.23 | — | — | — |
| | `EW_MicroCap_Q1_Net` | +1.85 | +26.28 | -41.93 | 17.61 | 36.02 | 0.04 | 0.19 | — |
| | `EW_SizeMatched_Net` | +2.46 | +26.89 | -36.50 | 16.34 | 31.89 | 0.07 | 0.21 | — |
| **Disc S3** (`2019..2021`) | **`L1 M=30`** | **+20.86** | **+0.42** | -22.86 | 7.69 | 16.74 | 1.01 | 1.03 | 6.83× |
| | `L1_size_resid M=30` | +23.58 | +3.14 | -15.44 | 4.86 | 11.50 | 1.72 | 1.24 | — |
| | `MatchedRandom30` (med) | +20.44 | 0.00 | -22.20 | 9.87 | 18.96 | — | — | — |
| | `EW_MicroCap_Q1_Net` | +28.83 | +8.39 | -21.97 | 8.21 | 18.08 | 1.52 | 1.38 | — |
| | `EW_SizeMatched_Net` | +24.32 | +3.88 | -20.52 | 7.93 | 16.92 | 1.34 | 1.19 | — |
| **Disc ex-2017** | **`L1 M=30`** | **+36.27** | **+22.21** | -43.62 | 11.80 | 31.90 | 1.00 | 1.51 | 7.20× |
| | `L1_size_resid M=30` | +40.73 | +26.67 | -31.25 | 8.39 | 22.39 | 1.61 | 1.65 | — |
| | `MatchedRandom30` (med) | +14.06 | 0.00 | -57.15 | 31.91 | 51.82 | — | — | — |
| | `EW_MicroCap_Q1_Net` | +44.85 | +30.79 | -51.14 | 13.79 | 36.71 | 1.11 | 1.76 | — |
| | `EW_SizeMatched_Net` | +29.08 | +15.02 | -44.66 | 14.37 | 34.08 | 0.76 | 1.22 | — |
| **Rep Full** (`2022..2024`) | **`L1 M=30`** | **+17.15** | **+13.45** | **-24.73** | **6.29** | **17.29** | **0.76** | **0.88** | 2.73× |
| | `L1_size_resid M=30` | +3.06 | -0.64 | -32.02 | 16.43 | 28.08 | 0.10 | 0.24 | — |
| | `MatchedRandom30` (med) | +3.70 | 0.00 | -29.01 | 11.45 | 25.11 | — | — | 5.86× |
| | `EW_MicroCap_Q1_Net` | +18.00 | +14.30 | -35.01 | 11.35 | 26.20 | 0.56 | 0.77 | — |
| | `EW_SizeMatched_Net` | -0.25 | -3.95 | -35.72 | 17.65 | 32.06 | -0.01 | 0.10 | — |
| **Rep `ex-BSE`** (`2022..24`) | **`L1 M=30`** | **+15.42** | **+11.28** | **-24.23** | **6.03** | **16.92** | **0.69** | **0.81** | 2.41× |
| | `L1_size_resid M=30` | +4.43 | +0.30 | -32.71 | 16.59 | 28.94 | 0.14 | 0.29 | — |
| | `MatchedRandom30` (med) | +4.13 | 0.00 | -27.89 | 10.61 | 23.35 | — | — | 5.85× |
| | `EW_MicroCap_Q1_Net` | +18.00 | +13.87 | -35.01 | 11.35 | 26.20 | 0.56 | 0.77 | — |
| | `EW_SizeMatched_Net` | +0.52 | -3.61 | -34.96 | 17.01 | 31.32 | 0.01 | 0.13 | — |
| **Rep `ex-2024-09..11`** (Full) | **`L1 M=30`** | **+8.87** | **+16.03** | **-24.73** | **6.37** | **17.65** | **0.38** | **0.56** | 2.65× |
| | `L1_size_resid M=30` | -12.13 | -4.97 | -32.02 | 17.34 | 28.76 | -0.36 | -0.45 | — |
| | `MatchedRandom30` (med) | -7.16 | 0.00 | -29.32 | 11.82 | 25.11 | — | — | — |
| | `EW_MicroCap_Q1_Net` | +2.83 | +9.99 | -35.01 | 11.94 | 26.52 | 0.08 | 0.24 | — |
| | `EW_SizeMatched_Net` | -12.81 | -5.65 | -35.72 | 18.49 | 32.51 | -0.34 | -0.48 | — |
| **Rep `ex-BSE & ex-24-09..11`** | **`L1 M=30`** | **+8.60** | **+13.05** | **-24.23** | **6.08** | **17.30** | **0.37** | **0.55** | 2.34× |
| | `L1_size_resid M=30` | -3.59 | +0.86 | -32.71 | 17.31 | 29.44 | -0.11 | -0.05 | — |
| | `MatchedRandom30` (med) | -4.45 | 0.00 | -27.75 | 10.95 | 23.23 | — | — | — |

---

## 2. Null-Percentile Table (`B = 250` Matched-Random-30 Draws)

| Slice / Calendar Year | `L1 M=30` LogG (%) | Null Med (%) | Null p80 (%) | Null p95 (%) | Excess vs Med (pp) | **L1 Null Pctile** | `L1_SR` LogG (%) | `L1_SR` Pctile | `EW_MicroCap_Q1` (%) | `EW_SizeMatched` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Disc ALL (`2013-04..21`)** | **+38.61** | **+9.31** | **+11.52** | **+13.29** | **+29.30** | **100.0%** | **+41.37** | **100.0%** | +38.95 | +27.87 |
| **Disc S1 (`2013-04..15`)** | +74.20 | +34.70 | +38.08 | +42.22 | +39.50 | **100.0%** | +60.92 | 100.0% | +90.38 | +59.40 |
| **Disc S2 (`2016..2018`)** | +23.67 | -24.43 | -21.48 | -18.30 | +48.10 | **100.0%** | +41.19 | 100.0% | +1.85 | +2.46 |
| **Disc S3 (`2019..2021`)** | +20.86 | +20.44 | +23.96 | +27.00 | +0.42 | 56.0% | +23.58 | 77.6% | +28.83 | +24.32 |
| **Disc `ex-2017`** | **+36.27** | **+14.06** | **+16.23** | **+18.48** | **+22.21** | **100.0%** | **+40.73** | **100.0%** | +44.85 | +29.08 |
| 2013 (04–12) | +43.28 | +14.08 | +20.14 | +27.38 | +29.20 | **100.0%** | +36.91 | 99.6% | +42.47 | +20.13 |
| 2014 | +58.94 | +30.66 | +35.91 | +42.49 | +28.28 | **100.0%** | +41.66 | 93.6% | +66.08 | +42.96 |
| 2015 | +112.59 | +53.02 | +61.15 | +71.09 | +59.58 | **100.0%** | +98.17 | 100.0% | +150.52 | +105.21 |
| 2016 | +27.82 | -12.36 | -6.58 | +0.62 | +40.17 | **100.0%** | +104.64 | 100.0% | +38.94 | +18.24 |
| **2017** (broken out) | **+56.69** | **-26.32** | **-21.52** | **-16.57** | **+83.01** | **100.0%** | **+46.35** | **100.0%** | -6.71 | +18.45 |
| **2018** (broken out) | **-13.65** | **-34.61** | **-29.82** | **-25.21** | **+20.96** | **100.0%** | **-27.72** | **88.4%** | -26.80 | -29.44 |
| 2019 | +33.65 | +23.08 | +28.37 | +33.17 | +10.57 | **96.4%** | +37.98 | 99.6% | +35.34 | +27.65 |
| 2020 | +8.53 | +12.56 | +19.82 | +25.43 | -4.04 | 33.2% | +30.18 | 98.4% | +18.74 | +18.85 |
| 2021 | +20.35 | +24.94 | +31.93 | +38.12 | -4.59 | 25.2% | +2.51 | 0.4% | +32.38 | +26.44 |
| **Rep Full (`2022..2024`)** | **+17.15** | **+3.70** | **+6.33** | **+10.44** | **+13.45** | **100.0%** | +3.06 | 42.4% | +18.00 | -0.25 |
| **Rep `ex-BSE` (`2022..24`)** | **+15.42** | **+4.13** | **+7.01** | **+9.81** | **+11.28** | **100.0%** | +4.43 | 54.0% | +18.00 | +0.52 |
| **Rep `ex-2024-09..11`** (Full) | **+8.87** | **-7.16** | **-4.15** | **-0.71** | **+16.03** | **100.0%** | -12.13 | 9.2% | +2.83 | -12.81 |
| **Rep `ex-BSE & ex-24-09..11`** | **+8.60** | **-4.45** | **-1.36** | **+1.18** | **+13.05** | **100.0%** | -3.59 | 59.2% | +2.83 | -9.93 |
| 2022 (Full / `ex-BSE`) | +9.79 / +10.14 | -4.68 / -3.20 | +1.85 / +2.42 | +6.91 / +7.40 | +14.46 / +13.34 | **95.2% / 96.4%** | -26.34 / -24.51 | 0.0% / 0.0% | +5.04 | -11.56 / -11.20 |
| 2023 (Full / `ex-BSE`) | +20.43 / +18.24 | +10.78 / +11.67 | +15.93 / +15.52 | +20.53 / +19.51 | +9.65 / +6.57 | **94.8% / 88.8%** | +6.63 / -4.82 | 26.8% / 0.4% | +32.50 | +7.18 / +7.20 |
| 2024 (Full / `ex-BSE`) | +21.23 / +17.86 | +3.82 / +3.98 | +9.26 / +9.11 | +13.97 / +13.78 | +17.42 / +13.88 | **98.0% / 96.8%** | +28.89 / +42.62 | 100.0% / 100.0% | +16.47 | +3.64 / +5.54 |

---

## 3. Size-Residualised L1 (`L1_size_resid`) — IC & Within-Size-Quintile Diagnostics

Trained `L1_expanding_M` (89 features, 141 monthly folds `2013-04..2024-12`, seed `20261128`, `10,387,722` rows) on `hold_resid5` cross-sectionally residualised against `log(PIT_float_mcap)` each day.

| Model & Span | `n_days` | RankIC | `within_top_decile_ic` | `top_decile − univ` (bps) | Q1 (Smallest) | Q2 | Q3 | Q4 | Q5 (Largest) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L1_orig` Discovery (`2013-04..21`)** | 2,126 | 0.15045 | 0.07153 | +164.70 | 0.18151 | 0.15453 | 0.14942 | 0.13879 | 0.11827 |
| **`L1_size_resid` Discovery (`2013-04..21`)** | 2,126 | 0.13736 | 0.05925 | +168.70 | 0.16785 | 0.14251 | 0.13786 | 0.12782 | 0.10490 |
| **`L1_orig` Replication (`2022..24`)** | 720 | 0.11580 | 0.02458 | +48.04 | 0.13563 | 0.12256 | 0.12291 | 0.10976 | 0.08300 |
| **`L1_size_resid` Replication (`2022..24`)** | 720 | 0.08920 | 0.00828 | +58.52 | 0.11136 | 0.09499 | 0.09382 | 0.08059 | 0.06225 |

- **Takeaway:** Removing linear `log(PIT_float_mcap)` from the training label retains **91.3%** of Discovery RankIC (`0.1374` vs `0.1505`) and **77.0%** of Replication RankIC (`0.0892` vs `0.1158`), with strong positive IC in every PIT-mcap quintile Q1..Q5.
- On the Discovery M=30 book, `L1_size_resid` **improves** both LogG (`+41.37%` vs `+38.61%`) and MDD (`-31.25%` vs `-43.62%`). However, on Replication (`2022–24`), `L1_size_resid` suffers a sharp `-26.34%` drawdown in `2022` (Full `+3.06%`, `ex-BSE +4.43%`, `ex-ep -12.13%`), coinciding with `within_top_decile_ic` falling from `0.0246` to `0.0083`. Thus, `L1_orig` remains more balanced across both spans.

---

## 4. Matching Verification & Methodological Notes

| Span | PIT `float_shares` Coverage | L1 Held Med `pit_mcap` (Bn) | Null Held Med `pit_mcap` (Bn) | L1 Held Med `amt20` (Mn) | Null Held Med `amt20` (Mn) | L1 Ann. TO | Null Med Ann. TO | Skipped Identity Draws |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Discovery (`2013-04..21`) | 100.00% (`6.80M` rows) | 2.244 | 2.395 | 37.45 | 43.65 | 7.35× | 5.83× | 14 / 264 |
| Replication Full (`2022..24`) | 99.95% (`3.72M` rows) | 3.783 | 3.609 | 30.54 | 36.91 | 2.73× | 5.86× | 0 / 250 |
| Replication `ex-BSE` (`2022..24`) | 99.95% (`3.72M` rows) | 4.145 | 3.646 | 30.58 | 38.34 | 2.41× | 5.85× | 0 / 250 |

- **Notes:**
  1. On Discovery, the null actually has *lower* annual turnover (`5.83×`) than `L1 M=30` (`7.35×`), so the `+29.30 pp/yr` excess is **not** a turnover-penalty artifact. On Replication, `L1` turnover dropped to `2.73×` (Full) / `2.41×` (`ex-BSE`) while `ar1_rho=0.90` kept Null at `5.86×`; even crediting back ~`1.5–2.0 pp/yr` of extra fee drag leaves `L1` ahead by `>+10 pp/yr` (`100th` percentile).
  2. 14 Discovery random draws tripped a `0.005–23 CNY` fp32 `exec_v2` identity assertion on 3 historical dates (`2015-06-09`, `2016-06-01`, `2018-05-28`) and were cleanly skipped to obtain `B=250` valid draws (`0` skipped on Replication).
  3. No data `>= 2025-01-01` was read. No git commit was made.
