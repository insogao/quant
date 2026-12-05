# I014 Descriptive Robustness Study — Full Daily Parameter Surface Report

## Executive Verdict

**VERDICT: NO FAMILY-WISE SIGNIFICANT OR ERA-STABLE SIGNAL — DO NOT ADOPT I014.**

Evaluating all **2,880** down-event cells (`2 predictors × 4 down-windows D × 3 thresholds k × 5 lookbacks L × 6 horizons N × 4 era views`) alongside **240** unconditional non-overlapping baseline cells shows that the isolated `SW2021` weekly `|t| > 2` cells in [REPORT.md](file:///D:/quant/research_reframe/l7/t/REPORT.md) do **not** survive family-wise multiplicity control or cross-era stability checks:

- **Family-wise `max |t|` fails across every tested scope** under `2,000` within-era `20`-day block permutations of event dates (preserving cross-cell IC correlation, `(D, k)` event nesting, and event clustering):
  - **Pooled 720-cell surface (`ALL_POOLED`):** `90 / 720` (`12.5%`) cells with `|t| > 2` vs `32.8` normal (`4.55%`), `33.4` zero-signal permutation mean (`p = 0.030`), and `63.9` raw-IC permutation mean (`p = 0.175`); observed `max |t| = 3.48` vs zero-signal null 95th percentile `4.60` (**FWER `p = 0.399`**) and raw-IC conditioning null 95th percentile `5.07` (**FWER `p = 0.711`**).
  - **All 3 individual eras (`ALL_3_ERAS`, 2,140 valid / 2,160 total cells):** `404 / 2,140` (`18.9%`) cells with `|t| > 2` vs `97.4` normal, `160.2` zero-signal permutation mean (`p = 0.0005`), `260.4` raw-IC permutation mean (`p = 0.0485`); observed `max |t| = 6.98` (at `n = 9`) vs zero-signal 95th percentile `11.98` (**FWER `p = 0.403`**) and raw-IC 95th percentile `13.43` (**FWER `p = 0.516`**). Restricting to `n >= 10` (`1,980` cells): `max |t| = 6.67`, **FWER `p = 0.139`** (zero) / **`0.236`** (raw).
  - **Main `D = 5` pooled panel (`POOLED_D5`, 180 cells):** `24 / 180` (`13.3%`) with `|t| > 2` vs `8.2` normal / `8.8` zero-signal perm (`p = 0.057`) / `15.8` raw-IC perm (`p = 0.197`); observed `max |t| = 3.36` vs zero-signal 95th percentile `4.05` (**FWER `p = 0.190`**) and raw-IC 95th percentile `4.46` (**FWER `p = 0.394`**).
- **Industry Relative Strength (`rs`):** **Noise / era-reversing.** Sign reverses completely across eras (`SW2003`: `336 / 350` positive, median IC `+0.119`; `SW2014`: `207 / 360` positive, median IC `+0.009`; `SW2021`: `337 / 360` negative, median IC `-0.071`). Only `23 / 360` (`6.4%`) cells share the same sign across all 3 eras (well below the `25.0%` independent-chance benchmark). In `ALL_POOLED`, `rs` has `27 / 360` (`7.5%`) cells with `|t| > 2` (`18` positive, `9` negative; `perm_zero_gt2_p = 0.143`, `perm_raw_gt2_p = 0.573`), `max |t| = 2.92`, **FWER `p = 0.565`** (zero) / **`0.842`** (raw).
- **Industry Amount-Share Z-Score (`amt_share_z`):** **Weak negative skew that fails family-wise significance and shifts lookback scale across eras.** All `63 / 63` pooled `|t| > 2` cells are negative (`308 / 360` negative overall, median IC `-0.025`; `perm_zero_gt2_p = 0.0125`, `perm_raw_gt2_p = 0.0555`), and `10` cells pass the strict Tier-A (`>= 2/3` eras `|t| > 2` with same-sign 4-connected neighbours) check. However, `POOLED_AMT` fails family-wise `max |t|` control (`obs max |t| = 3.48` vs 95th pct `4.33`, **FWER `p = 0.254`** zero / **`0.396`** raw), its active negative lookback band shifts between eras (`L = 5..20` negative with `L = 60..120` *positive* in `SW2003`; diffuse weak negative in `SW2014`; `L = 60..120` negative with `L = 5..10` *positive* at `k >= 1.5` in `SW2021`), short-horizon (`N = 1..2`) negativity already exists unconditionally (`uncond t = -2.0` to `-4.0`), and long-horizon (`N = 10..20`) cells have small per-era event counts (`n = 6..20`) and disappear at `D = 5, k = 2.0` (`0 / 30` pooled cells with `|t| > 2`).

---

## 1. Pre-Declared Study Specification & Data Hygiene

### 1.1 Data Sources & Hard Boundaries
- **Inputs:**
  - SW-L1 industry daily returns (`ew_ret`) and turnover (`total_amount`) plus market aggregate (`scope == "market"`): [market_daily_2011_2024.parquet](file:///D:/quant/research_reframe/data/market_daily_2011_2024.parquet)
  - Causal weekly-rebalanced EW small-cap index (`sg0_ret`): [sg0_daily_2011_2024.parquet](file:///D:/quant/research_reframe/l7/t/results/sg0_daily_2011_2024.parquet)
- **Strict pre-2025 boundary:** Every read filters and asserts `date < 2025-01-01` (max date read `2024-12-31`; zero access to `>= 2025-01-01`).
- **No interpolation:** Missing returns or zero-variance windows remain `NaN` and invalidate any rolling lookback or forward horizon window containing them.
- **Scope hygiene:** `D:\quant\qmt` untouched; CPU-only execution (`243.54s`, peak RSS `0.256 GiB <= 5.0 GiB` cap); logged to [attempts.jsonl](file:///D:/quant/research_reframe/research_log/attempts.jsonl) under `trial_family="l7_i014_surface"`.
- **Implementation & tests:** [i014_surface.py](file:///D:/quant/research_reframe/l7/t/i014_surface.py), [plot_i014_surface.py](file:///D:/quant/research_reframe/l7/t/plot_i014_surface.py), [test_i014_surface.py](file:///D:/quant/research_reframe/l7/t/test_i014_surface.py) (`pytest`: **5/5 passed**, verifying exact Newey-West HAC match against `statsmodels`, exact Spearman IC spot-check against `scipy.stats.spearmanr`, strict non-overlapping de-clustering, zero cross-era rolling or forward-window leakage across `2014-02-21` and `2021-07-30`, and complete grid output).

### 1.2 Taxonomy Eras & Boundary Exclusion
Reuses the exact Shenwan L1 era handling from [i014_industry.py](file:///D:/quant/research_reframe/l7/t/i014_industry.py):
- **`SW2003`:** `2011-01-04 .. 2014-02-20` (`756` trading days, `23` L1 codes)
- **`SW2014`:** `2014-02-21 .. 2021-07-29` (`1,815` trading days, `28` L1 codes)
- **`SW2021`:** `2021-07-30 .. 2024-12-31` (`830` trading days, `31` L1 codes)
- **Strict within-era computation:** Both predictors (`L`-day rolling windows) and forward targets (`N`-day forward returns) are computed strictly inside each era. The first `L - 1` days and last `N` days of every era are `NaN`, guaranteeing zero cross-era rolling and zero forward windows straddling `2014-02-21` or `2021-07-30`.

### 1.3 Complete Pre-Declared Grid (All Cells Reported; Zero Best-Cell Selection)
- **Down event (strictly causal, daily):** Day `t` is a down-event candidate for `(D, k)` iff the `D`-day compounded `sg0` return over `[t - D + 1 .. t]` satisfies:
  $$R_{\text{sg0}, D}(t) < -k \cdot \sigma_{D,\text{causal}}(t), \quad D \in \{1, 3, 5, 10\}, \; k \in \{1.0, 1.5, 2.0\}$$
  where $\sigma_{D,\text{causal}}(t)$ is the trailing `250`-trading-day sample standard deviation (`min_periods = 125`, `ddof = 1`) of $R_{\text{sg0}, D}$ **lagged by `D` days** (computed strictly over windows ending `<= t - D`, so the volatility estimator never overlaps the event window `[t - D + 1 .. t]`).
- **De-clustering:** Within each `(era, predictor, D, k, L, N)` cell, valid candidate event days (with finite cross-sectional Spearman IC) are greedily filtered chronologically so that a new event is used only if it occurs **`>= N` trading days** after the previous used event. Forward `[t+1 .. t+N]` windows never overlap. Verified identical between per-era concatenation and global chronological de-clustering (`0` boundary mismatches across all `720` pooled cells).
- **Predictors (evaluated at event-day close `t`, lookback `L in {5, 10, 20, 60, 120}` trading days):**
  1. `amt_share_z`: rolling z-score of industry daily turnover share `total_amount_i / total_amount_mkt` over `[t - L + 1 .. t]` (`min_periods = L`, `ddof = 1`).
  2. `rs`: compounded industry `ew_ret` over `[t - L + 1 .. t]` minus compounded market `ew_ret` over `[t - L + 1 .. t]` (`min_periods = L`).
- **Forward target (close-to-close from event-day close `t`):** For horizon `N in {1, 2, 3, 5, 10, 20}` trading days, industry forward return $\prod_{j=1}^{N}(1 + r_{i, t+j}) - 1$ minus the cross-sectional equal-weight mean of SW-L1 `N`-day forward returns on day `t`.
- **Unconditional baseline:** Exact same `(predictor, L, N)` grid evaluated across all valid days within each era, stepped non-overlapping with spacing `>= N` (`240` cells across `4` era views).
- **Cell statistics:** Mean cross-sectional Spearman rank IC (`>= 10` valid industries required per day), Newey-West HAC `t`-statistic (`maxlags = min(max(1, floor(4 * (n/100)^(2/9))), n - 2)`, computed whenever `n >= 5`), and number of de-clustered events `n`.

### 1.4 Raw Down-Event Day Counts by Era (Before `>= N` De-Clustering)

| Era | Valid `σ` Days (`D=1/3/5/10`) | `D=1` (`k=1.0/1.5/2.0`) | `D=3` (`k=1.0/1.5/2.0`) | `D=5` (`k=1.0/1.5/2.0`) | `D=10` (`k=1.0/1.5/2.0`) |
|---|---:|---:|---:|---:|---:|
| `SW2003` | 617 / 613 / 609 / 599 | 86 / 45 / 21 | 90 / 39 / 17 | 80 / 38 / 18 | 78 / 35 / 17 |
| `SW2014` | 1815 / 1815 / 1815 / 1815 | 209 / 112 / 74 | 210 / 107 / 57 | 194 / 102 / 62 | 182 / 100 / 60 |
| `SW2021` | 830 / 830 / 830 / 830 | 107 / 62 / 35 | 89 / 52 / 33 | 87 / 49 / 30 | 98 / 52 / 37 |
| **Total** | **3262 / 3258 / 3254 / 3244** | **402 / 219 / 130** | **389 / 198 / 107** | **361 / 189 / 110** | **358 / 187 / 114** |

*(Note: 20 of 720 cells in `SW2003` have `n < 5` after `N = 10` or `20` de-clustering at `D = 10, k = 2.0`, leaving `700` valid cells in `SW2003`, `720` in `SW2014`, `720` in `SW2021`, and `720` in `ALL_POOLED`.)*

---

## 2. Multiplicity Audit & Block-Permutation Family-Wise Nulls

Two complementary within-era block-permutation nulls (`B = 2,000` replications each, block length `20` trading days with random circular shift inside each era's `σ`-eligible range; all `12` `(D, k)` event indicators permuted jointly while keeping the `60`-cell `(predictor, L, N)` daily IC tensor fixed in calendar order):

1. **Zero-signal permutation null (`demean_ic = True`):** Each `(era, predictor, L, N)` daily IC series is centered to exact zero mean within each era (`H0: E[IC | event] = 0`). Accounts for small-sample HAC `t` heavy tails, cross-cell correlation across `(L, N, D, k, predictor)`, and event clustering.
2. **Raw-IC conditioning permutation null (`demean_ic = False`):** Daily ICs are kept un-centered (`H0: down events behave no differently than random 20-day-clustered dates drawn from the same era`), isolating whether down-event conditioning adds anything beyond unconditional era drift.

| Scope | Valid / Total Cells | Obs `|t|>2` (`%`) | Exp `|t|>2` Normal (`4.55%`) | Exp `|t|>2` Zero-Perm (`p`) | Exp `|t|>2` Raw-Perm (`p`) | Obs `max |t|` | Zero-Null `max |t|` Med / 95% (`FWER p`) | Raw-Null `max |t|` Med / 95% (`FWER p`) | Max-`|t|` Cell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`ALL_POOLED`** | **720 / 720** | **90 (12.5%)** | **32.8** | **33.4 (0.0300)** | **63.9 (0.1749)** | **3.483** | **3.34 / 4.60 (0.3988)** | **3.79 / 5.07 (0.7111)** | `amt_share_z D=1 k=1.0 L=5 N=2 (n=339, t=-3.48)` |
| **`ALL_3_ERAS`** | **2140 / 2160** | **404 (18.9%)** | **97.4** | **160.2 (0.0005)** | **260.4 (0.0485)** | **6.978** | **6.43 / 11.98 (0.4028)** | **7.04 / 13.43 (0.5162)** | `SW2003 rs D=3 k=2.0 L=10 N=5 (n=9, t=+6.98)` |
| **`ALL_4_VIEWS`** | **2860 / 2880** | **494 (17.3%)** | **130.1** | **193.6 (0.0015)** | **324.3 (0.0565)** | **6.978** | **6.44 / 11.98 (0.4028)** | **7.04 / 13.43 (0.5167)** | `SW2003 rs D=3 k=2.0 L=10 N=5 (n=9, t=+6.98)` |
| `SW2003` | 700 / 720 | 192 (27.4%) | 31.9 | 61.5 (0.0030) | 84.5 (0.0265) | 6.978 | 5.80 / 11.53 (0.3078) | 6.06 / 12.97 (0.3548) | `SW2003 rs D=3 k=2.0 L=10 N=5 (n=9, t=+6.98)` |
| `SW2014` | 720 / 720 | 65 (9.0%) | 32.8 | 42.2 (0.1514) | 76.7 (0.5497) | 3.544 | 3.80 / 5.82 (0.6322) | 4.22 / 6.36 (0.8381) | `SW2014 amt_share_z D=1 k=1.5 L=5 N=5 (n=75, t=-3.54)` |
| `SW2021` | 720 / 720 | 147 (20.4%) | 32.8 | 56.4 (0.0180) | 99.2 (0.1609) | 6.225 | 4.89 / 8.78 (0.2054) | 5.55 / 9.63 (0.3563) | `SW2021 rs D=10 k=1.5 L=20 N=20 (n=9, t=-6.23)` |
| `POOLED_D5` | 180 / 180 | 24 (13.3%) | 8.2 | 8.8 (0.0570) | 15.8 (0.1974) | 3.362 | 2.77 / 4.05 (0.1899) | 3.18 / 4.46 (0.3938) | `amt_share_z D=5 k=1.0 L=10 N=2 (n=217, t=-3.36)` |
| `POOLED_AMT` | 360 / 360 | 63 (17.5%) | 16.4 | 17.7 (0.0125) | 26.4 (0.0555) | 3.483 | 3.08 / 4.33 (0.2539) | 3.30 / 4.69 (0.3963) | `amt_share_z D=1 k=1.0 L=5 N=2 (n=339, t=-3.48)` |
| `POOLED_RS` | 360 / 360 | 27 (7.5%) | 16.4 | 15.7 (0.1434) | 37.5 (0.5732) | 2.919 | 3.00 / 4.25 (0.5647) | 3.52 / 4.87 (0.8416) | `rs D=10 k=1.0 L=10 N=20 (n=53, t=-2.92)` |
| `SW2021_D5` | 180 / 180 | 42 (23.3%) | 8.2 | 15.4 (0.0240) | 25.1 (0.1539) | 3.554 | 3.85 / 6.80 (0.5977) | 4.38 / 7.72 (0.7656) | `SW2021 rs D=5 k=1.5 L=20 N=20 (n=14, t=-3.55)` |
| `ALL_POOLED_N10` | 720 / 720 | 90 (12.5%) | 32.8 | 33.4 (0.0300) | 63.9 (0.1749) | 3.483 | 3.34 / 4.60 (0.3988) | 3.79 / 5.07 (0.7111) | `amt_share_z D=1 k=1.0 L=5 N=2 (n=339, t=-3.48)` |
| `ALL_3_ERAS_N10` | 1980 / 1980 | 356 (18.0%) | 90.1 | 134.4 (0.0005) | 230.2 (0.0590) | 6.674 | 5.18 / 7.97 (0.1394) | 5.69 / 8.74 (0.2364) | `SW2003 rs D=3 k=2.0 L=10 N=1 (n=17, t=+6.67)` |
| `UNCOND_ALL_POOLED` | 60 / 60 | 21 (35.0%) | 2.7 | — | — | 4.340 | — | — | `rs L=10 N=1 (n=3370, t=+4.34)` |
| `UNCOND_ALL_3_ERAS` | 180 / 180 | 56 (31.1%) | 8.2 | — | — | 4.045 | — | — | `SW2014 rs L=10 N=1 (n=1805, t=+4.05)` |
| `UNCOND_SW2003` | 60 / 60 | 15 (25.0%) | 2.7 | — | — | 3.069 | — | — | `SW2003 amt_share_z L=5 N=20 (n=37, t=-3.07)` |
| `UNCOND_SW2014` | 60 / 60 | 20 (33.3%) | 2.7 | — | — | 4.045 | — | — | `SW2014 rs L=10 N=1 (n=1805, t=+4.05)` |
| `UNCOND_SW2021` | 60 / 60 | 21 (35.0%) | 2.7 | — | — | 3.868 | — | — | `SW2021 amt_share_z L=120 N=2 (n=355, t=-3.87)` |

![Family-Wise max |HAC t| Permutation Null Distributions](D:/quant/research_reframe/l7/t/results/i014_surface/multiplicity_max_abs_t_null.png)

Key methodological observation from the table above:
- Even under an **exact zero-signal null**, the expected `|t| > 2` count in individual eras (`61.5` in `SW2003`, `42.2` in `SW2014`, `56.4` in `SW2021`) is `1.3×–1.9×` higher than the naive normal `4.55%` expectation (`32.8`), and the 95th percentile of `max |t|` reaches `5.82–11.53` in single eras (`4.60` pooled) because finite-sample Newey-West HAC `t`-statistics with small `n` (`5..20`) have much heavier tails than $N(0,1)$.
- Furthermore, because unconditional baseline cells already exhibit `25%–35%` `|t| > 2` rates within eras (with opposite signs for `rs` in `SW2003` vs `SW2021`), the raw-IC permutation null yields `63.9` expected `|t| > 2` cells in `ALL_POOLED` and `260.4` in `ALL_3_ERAS`. Against this conditioning null, observed `|t| > 2` counts are not statistically unusual in `ALL_POOLED` (`90` vs `63.9`, `p = 0.175`), `SW2014` (`65` vs `76.7`, `p = 0.550`), `SW2021` (`147` vs `99.2`, `p = 0.161`), or `POOLED_D5` (`24` vs `15.8`, `p = 0.197`).

---

## 3. Main Panel (`D = 5` Trading Days): Heatmaps & Surface Structure

Each heatmap panel plots `(L × N)` across all `4` era rows (`SW2003`, `SW2014`, `SW2021`, `ALL_POOLED`) and `4` regime columns (`Unconditional`, `k = 1.0σ`, `k = 1.5σ`, `k = 2.0σ`), annotated with value and event count `n`. Cells with `|HAC t| > 2.0` are bolded and outlined.

### 3.1 Industry Amount-Share Z-Score (`amt_share_z`), `D = 5`

![D=5 amt_share_z Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D5_amt_share_z_ic.png)

![D=5 amt_share_z HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D5_amt_share_z_t.png)

**`ALL_POOLED` `D = 5` numeric summary for `amt_share_z` (`Mean IC (HAC t, n)`):**

| Lookback `L` | Regime | `N = 1` | `N = 2` | `N = 3` | `N = 5` | `N = 10` | `N = 20` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Uncond | **-0.018 (-4.0, 3386)** | -0.008 (-1.4, 1692) | +0.002 (+0.3, 1128) | **-0.020 (-2.3, 677)** | -0.002 (-0.2, 338) | -0.008 (-0.4, 168) |
| 5 | `k=1.0` | -0.030 (-1.9, 358) | **-0.055 (-3.1, 218)** | -0.018 (-1.1, 172) | -0.037 (-1.7, 125) | **-0.055 (-2.4, 103)** | **-0.082 (-3.3, 71)** |
| 5 | `k=1.5` | +0.005 (+0.2, 187) | -0.012 (-0.4, 114) | +0.006 (+0.2, 86) | -0.040 (-1.2, 65) | -0.062 (-1.7, 56) | -0.030 (-0.9, 46) |
| 5 | `k=2.0` | +0.031 (+1.0, 110) | +0.032 (+0.9, 69) | +0.026 (+0.7, 56) | -0.002 (-0.0, 39) | -0.007 (-0.1, 35) | +0.003 (+0.0, 29) |
| 10 | Uncond | **-0.018 (-3.9, 3371)** | -0.013 (-2.0, 1685) | -0.000 (-0.0, 1122) | -0.011 (-1.3, 674) | -0.002 (-0.2, 336) | -0.004 (-0.2, 168) |
| 10 | `k=1.0` | **-0.038 (-2.5, 357)** | **-0.052 (-3.4, 217)** | -0.022 (-1.4, 171) | **-0.045 (-2.0, 124)** | **-0.045 (-2.1, 102)** | **-0.064 (-2.5, 70)** |
| 10 | `k=1.5` | -0.015 (-0.7, 187) | -0.016 (-0.6, 114) | -0.008 (-0.3, 86) | -0.061 (-1.9, 65) | -0.060 (-1.6, 56) | -0.035 (-1.1, 46) |
| 10 | `k=2.0` | +0.007 (+0.2, 110) | +0.015 (+0.4, 69) | -0.003 (-0.1, 56) | -0.036 (-0.7, 39) | +0.003 (+0.0, 35) | +0.010 (+0.2, 29) |
| 20 | Uncond | **-0.017 (-3.4, 3341)** | **-0.015 (-2.2, 1670)** | +0.002 (+0.3, 1113) | -0.009 (-1.0, 668) | +0.000 (+0.0, 333) | +0.023 (+1.3, 165) |
| 20 | `k=1.0` | **-0.045 (-2.8, 357)** | **-0.053 (-3.1, 217)** | -0.027 (-1.5, 171) | **-0.045 (-2.1, 124)** | **-0.050 (-2.4, 102)** | **-0.089 (-2.9, 70)** |
| 20 | `k=1.5` | -0.029 (-1.2, 187) | -0.033 (-1.3, 114) | -0.029 (-1.0, 86) | **-0.069 (-2.2, 65)** | **-0.087 (-2.2, 56)** | **-0.103 (-3.2, 46)** |
| 20 | `k=2.0` | -0.003 (-0.1, 110) | -0.010 (-0.3, 69) | -0.017 (-0.4, 56) | -0.056 (-1.2, 39) | -0.033 (-0.6, 35) | -0.042 (-0.9, 29) |
| 60 | Uncond | **-0.015 (-3.0, 3221)** | **-0.015 (-2.2, 1610)** | -0.007 (-0.8, 1073) | -0.008 (-0.7, 644) | -0.012 (-0.7, 321) | +0.004 (+0.2, 159) |
| 60 | `k=1.0` | -0.026 (-1.4, 347) | **-0.047 (-2.4, 212)** | -0.025 (-1.1, 166) | -0.037 (-1.4, 121) | -0.052 (-1.6, 99) | **-0.084 (-2.1, 68)** |
| 60 | `k=1.5` | -0.017 (-0.6, 180) | -0.044 (-1.7, 110) | -0.040 (-1.2, 83) | -0.064 (-1.7, 62) | **-0.111 (-2.5, 53)** | **-0.140 (-3.2, 44)** |
| 60 | `k=2.0` | +0.010 (+0.3, 109) | -0.013 (-0.3, 68) | -0.033 (-0.7, 55) | -0.041 (-0.8, 38) | -0.055 (-1.0, 34) | -0.079 (-1.8, 28) |
| 120 | Uncond | **-0.014 (-2.5, 3041)** | **-0.016 (-2.1, 1520)** | -0.010 (-1.0, 1013) | -0.017 (-1.4, 608) | -0.025 (-1.4, 303) | -0.018 (-0.8, 150) |
| 120 | `k=1.0` | -0.016 (-0.8, 345) | -0.038 (-1.9, 211) | -0.016 (-0.6, 165) | -0.016 (-0.5, 120) | -0.027 (-0.8, 99) | -0.056 (-1.2, 68) |
| 120 | `k=1.5` | +0.002 (+0.1, 179) | -0.029 (-1.0, 109) | -0.015 (-0.4, 83) | -0.024 (-0.5, 62) | -0.084 (-1.7, 53) | **-0.110 (-2.2, 44)** |
| 120 | `k=2.0` | +0.027 (+0.7, 109) | +0.002 (+0.0, 68) | -0.005 (-0.1, 55) | -0.005 (-0.1, 38) | -0.021 (-0.3, 34) | -0.058 (-0.9, 28) |

### 3.2 Industry Relative Strength (`rs`), `D = 5`

![D=5 rs Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D5_rs_ic.png)

![D=5 rs HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D5_rs_t.png)

**`ALL_POOLED` `D = 5` numeric summary for `rs` (`Mean IC (HAC t, n)`):**

| Lookback `L` | Regime | `N = 1` | `N = 2` | `N = 3` | `N = 5` | `N = 10` | `N = 20` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | Uncond | **+0.023 (+3.8, 3385)** | **+0.030 (+3.6, 1692)** | **+0.026 (+2.5, 1128)** | **+0.034 (+2.8, 677)** | +0.029 (+1.7, 338) | +0.021 (+1.0, 168) |
| 5 | `k=1.0` | +0.009 (+0.4, 358) | -0.004 (-0.2, 218) | +0.015 (+0.5, 172) | -0.008 (-0.3, 125) | -0.021 (-0.7, 103) | -0.034 (-0.8, 71) |
| 5 | `k=1.5` | +0.045 (+1.7, 187) | +0.022 (+0.7, 114) | +0.025 (+0.6, 86) | -0.026 (-0.6, 65) | -0.051 (-1.1, 56) | **-0.103 (-2.0, 46)** |
| 5 | `k=2.0` | **+0.092 (+2.3, 110)** | +0.075 (+1.7, 69) | +0.010 (+0.2, 56) | +0.000 (+0.0, 39) | -0.034 (-0.6, 35) | -0.089 (-1.5, 29) |
| 10 | Uncond | **+0.026 (+4.3, 3370)** | **+0.021 (+2.5, 1684)** | **+0.036 (+3.5, 1122)** | **+0.031 (+2.5, 674)** | +0.026 (+1.5, 336) | -0.012 (-0.5, 168) |
| 10 | `k=1.0` | -0.010 (-0.5, 357) | -0.022 (-0.9, 217) | +0.021 (+0.8, 171) | -0.000 (-0.0, 124) | -0.006 (-0.2, 102) | -0.050 (-1.2, 70) |
| 10 | `k=1.5` | -0.003 (-0.1, 187) | -0.016 (-0.5, 114) | -0.012 (-0.3, 86) | -0.003 (-0.1, 65) | -0.048 (-1.0, 56) | -0.081 (-1.6, 46) |
| 10 | `k=2.0` | +0.047 (+1.1, 110) | +0.017 (+0.3, 69) | -0.007 (-0.2, 56) | -0.009 (-0.1, 39) | -0.014 (-0.3, 35) | -0.079 (-1.6, 29) |
| 20 | Uncond | **+0.019 (+3.0, 3340)** | **+0.018 (+2.1, 1669)** | +0.019 (+1.9, 1113) | **+0.027 (+2.2, 668)** | +0.020 (+1.2, 333) | +0.009 (+0.3, 165) |
| 20 | `k=1.0` | +0.014 (+0.6, 357) | -0.003 (-0.1, 217) | +0.031 (+1.1, 171) | +0.000 (+0.0, 124) | -0.013 (-0.3, 102) | -0.040 (-0.7, 70) |
| 20 | `k=1.5` | +0.029 (+1.0, 187) | +0.006 (+0.2, 114) | +0.015 (+0.3, 86) | +0.002 (+0.0, 65) | -0.026 (-0.5, 56) | **-0.133 (-2.1, 46)** |
| 20 | `k=2.0` | +0.053 (+1.1, 110) | +0.018 (+0.3, 69) | -0.005 (-0.1, 56) | +0.043 (+0.6, 39) | +0.023 (+0.3, 35) | -0.050 (-0.8, 29) |
| 60 | Uncond | +0.011 (+1.7, 3220) | +0.010 (+1.1, 1609) | +0.006 (+0.5, 1072) | +0.011 (+0.8, 644) | -0.001 (-0.0, 321) | -0.003 (-0.1, 159) |
| 60 | `k=1.0` | +0.013 (+0.6, 347) | -0.000 (-0.0, 212) | +0.023 (+0.8, 166) | +0.024 (+0.7, 121) | +0.019 (+0.4, 99) | +0.004 (+0.1, 68) |
| 60 | `k=1.5` | +0.009 (+0.3, 180) | -0.005 (-0.1, 110) | +0.007 (+0.1, 83) | +0.031 (+0.5, 62) | +0.005 (+0.1, 53) | -0.041 (-0.6, 44) |
| 60 | `k=2.0` | +0.021 (+0.4, 109) | +0.000 (+0.0, 68) | +0.016 (+0.2, 55) | +0.047 (+0.5, 38) | +0.056 (+0.7, 34) | +0.023 (+0.2, 28) |
| 120 | Uncond | +0.013 (+2.0, 3040) | +0.013 (+1.4, 1519) | +0.013 (+1.1, 1012) | +0.013 (+0.9, 608) | +0.004 (+0.2, 303) | -0.009 (-0.3, 150) |
| 120 | `k=1.0` | +0.007 (+0.4, 345) | +0.005 (+0.2, 211) | +0.034 (+1.2, 165) | +0.010 (+0.3, 120) | +0.033 (+0.9, 99) | +0.007 (+0.1, 68) |
| 120 | `k=1.5` | +0.001 (+0.0, 179) | -0.026 (-0.8, 109) | -0.002 (-0.0, 83) | +0.012 (+0.3, 62) | -0.026 (-0.5, 53) | -0.011 (-0.2, 44) |
| 120 | `k=2.0` | +0.032 (+0.8, 109) | +0.023 (+0.5, 68) | -0.009 (-0.2, 55) | +0.006 (+0.1, 38) | +0.013 (+0.3, 34) | +0.030 (+0.5, 28) |

---

## 4. Fixed Interpretation Rule Audit (Neighbours & Cross-Era Consistency)

Pre-declared interpretation rule: **a finding counts only if the sign is consistent across neighbouring cells (adjacent `L` and adjacent `N`) and in `>= 2` of `3` eras; isolated cells are noise.**

### 4.1 Sign Balance Across All `360` Cells per Predictor

| Era | Predictor | Valid Cells | Positive IC | Negative IC | `t > +2` | `t < -2` | Median IC | Uncond `t > +2` / `t < -2` (of 30) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SW2003` | `amt_share_z` | 350 | 143 | 207 | 10 | 47 | -0.0197 | 1 / 5 |
| `SW2014` | `amt_share_z` | 360 | 79 | 281 | 1 | 32 | -0.0304 | 0 / 3 |
| `SW2021` | `amt_share_z` | 360 | 106 | 254 | 6 | 81 | -0.0392 | 0 / 13 |
| **`ALL_POOLED`** | **`amt_share_z`** | **360** | **52** | **308** | **0** | **63** | **-0.0253** | **0 / 10** |
| `SW2003` | `rs` | 350 | 336 | 14 | 135 | 0 | +0.1190 | 9 / 0 |
| `SW2014` | `rs` | 360 | 207 | 153 | 19 | 13 | +0.0089 | 17 / 0 |
| `SW2021` | `rs` | 360 | 23 | 337 | 0 | 60 | -0.0709 | 0 / 8 |
| **`ALL_POOLED`** | **`rs`** | **360** | **227** | **133** | **18** | **9** | **+0.0109** | **11 / 0** |

**3-era simultaneous sign agreement across the `360` cells per predictor** (expected by independent chance: `25.0%` same sign, `12.5%` each for all-positive / all-negative):
- `amt_share_z`: `95 / 360` (`26.39%`) all 3 eras negative, `0 / 360` (`0.00%`) all 3 eras positive.
- `rs`: `14 / 360` (`3.89%`) all 3 eras positive, `9 / 360` (`2.50%`) all 3 eras negative (`23 / 360 = 6.39%` total same-sign).

### 4.2 Tiered Rule Compliance Audit (720 Pooled Cells)

- **Tier A (Strict):** `|t| > 2` in `>= 2` of `3` eras with the same sign, AND all valid 4-connected `(L, N)` neighbours share that sign in each supporting era: **`24` cells total** (`10` `amt_share_z` negative, `11` `rs` positive, `3` `rs` negative).
- **Tier B (Pooled + Cross-Era `|t| >= 1.5` + Neighbours):** `|t| > 2` in `ALL_POOLED`, all 4-connected `(L, N)` neighbours in `ALL_POOLED` share the same sign, `>= 2` of `3` eras have `|t| >= 1.5` with the same sign, and `0` eras have opposite `|t| > 2`: **`54` cells total** (`35` `amt_share_z` negative, `13` `rs` positive, `6` `rs` negative).
- **All `24` Tier-A cells listed in full (with unconditional baseline comparison):**

| Predictor | `D` | `k` | `L` | `N` | Sign | Supporting Eras (`|t|>2`) | Pooled IC (`t`, `n`) | Uncond IC (`t`) | `SW2003 t (n)` | `SW2014 t (n)` | `SW2021 t (n)` |
|---|---:|---:|---:|---:|:---:|---|---:|---:|---:|---:|---:|
| `amt_share_z` | 1 | 1.0 | 5 | 2 | `-` | `SW2003, SW2014` | -0.050 (-3.48, 339) | -0.008 (-1.37) | -3.06 (72) | -2.10 (176) | -1.50 (91) |
| `amt_share_z` | 5 | 1.0 | 5 | 20 | `-` | `SW2003, SW2014` | -0.082 (-3.26, 71) | -0.008 (-0.42) | -4.49 (16) | -2.77 (39) | +0.15 (16) |
| `amt_share_z` | 5 | 1.0 | 20 | 20 | `-` | `SW2003, SW2021` | -0.089 (-2.94, 70) | +0.023 (+1.34) | -2.22 (16) | -1.30 (38) | -2.77 (16) |
| `amt_share_z` | 5 | 1.5 | 60 | 20 | `-` | `SW2014, SW2021` | -0.140 (-3.20, 44) | +0.004 (+0.22) | -1.13 (11) | -2.24 (20) | -3.49 (13) |
| `amt_share_z` | 10 | 1.5 | 20 | 20 | `-` | `SW2003, SW2021` | -0.114 (-2.45, 30) | +0.023 (+1.34) | -2.31 (6) | -1.12 (15) | -2.98 (9) |
| `amt_share_z` | 10 | 1.5 | 60 | 20 | `-` | `SW2003, SW2021` | -0.200 (-3.21, 28) | +0.004 (+0.22) | -3.50 (6) | -1.65 (14) | -5.72 (8) |
| `amt_share_z` | 10 | 2.0 | 60 | 10 | `-` | `SW2014, SW2021` | -0.162 (-2.43, 22) | -0.012 (-0.73) | NaN (4, +0.17) | -2.77 (11) | -2.85 (7) |
| `amt_share_z` | 10 | 2.0 | 60 | 20 | `-` | `SW2014, SW2021` | -0.175 (-2.40, 19) | +0.004 (+0.22) | NaN (3, +0.12) | -2.47 (10) | -3.46 (6) |
| `amt_share_z` | 10 | 2.0 | 120 | 10 | `-` | `SW2014, SW2021` | -0.158 (-2.41, 22) | -0.025 (-1.41) | NaN (4, +0.23) | -3.49 (11) | -2.63 (7) |
| `amt_share_z` | 10 | 2.0 | 120 | 20 | `-` | `SW2014, SW2021` | -0.157 (-1.98, 19) | -0.018 (-0.78) | NaN (3, +0.19) | -2.66 (10) | -2.50 (6) |
| `rs` | 1 | 1.0 | 5 | 1 | `+` | `SW2003, SW2014` | +0.048 (+2.49, 401) | +0.023 (+3.82) | +4.06 (86) | +2.11 (208) | -0.54 (107) |
| `rs` | 1 | 1.5 | 5 | 1 | `+` | `SW2003, SW2014` | +0.074 (+2.62, 218) | +0.023 (+3.82) | +2.82 (45) | +2.28 (111) | -0.01 (62) |
| `rs` | 1 | 1.5 | 10 | 1 | `+` | `SW2003, SW2014` | +0.064 (+2.50, 218) | +0.026 (+4.34) | +3.23 (45) | +2.53 (111) | -0.62 (62) |
| `rs` | 1 | 1.5 | 20 | 1 | `+` | `SW2003, SW2014` | +0.053 (+2.17, 216) | +0.019 (+3.04) | +2.88 (45) | +2.66 (110) | -1.00 (61) |
| `rs` | 1 | 1.5 | 20 | 2 | `+` | `SW2003, SW2014` | +0.055 (+2.10, 187) | +0.018 (+2.12) | +2.30 (40) | +2.61 (95) | -0.79 (52) |
| `rs` | 1 | 2.0 | 5 | 1 | `+` | `SW2003, SW2014` | +0.096 (+2.53, 129) | +0.023 (+3.82) | +2.94 (21) | +2.69 (73) | -0.10 (35) |
| `rs` | 1 | 2.0 | 5 | 2 | `+` | `SW2003, SW2014` | +0.102 (+2.79, 112) | +0.030 (+3.56) | +3.16 (20) | +2.14 (63) | +0.47 (29) |
| `rs` | 1 | 2.0 | 10 | 1 | `+` | `SW2003, SW2014` | +0.062 (+1.68, 129) | +0.026 (+4.34) | +2.02 (21) | +2.61 (73) | -1.18 (35) |
| `rs` | 1 | 2.0 | 10 | 2 | `+` | `SW2003, SW2014` | +0.063 (+1.94, 112) | +0.021 (+2.47) | +2.33 (20) | +2.04 (63) | -0.58 (29) |
| `rs` | 1 | 2.0 | 20 | 1 | `+` | `SW2003, SW2014` | +0.064 (+1.88, 128) | +0.019 (+3.04) | +2.27 (21) | +2.69 (72) | -0.81 (35) |
| `rs` | 3 | 1.0 | 60 | 10 | `+` | `SW2003, SW2014` | +0.043 (+1.07, 123) | -0.001 (-0.03) | +2.07 (33) | +2.00 (60) | -2.49 (30) |
| `rs` | 10 | 1.0 | 10 | 20 | `-` | `SW2014, SW2021` | -0.088 (-2.92, 53) | -0.012 (-0.53) | +0.12 (11) | -2.86 (28) | -2.18 (14) |
| `rs` | 10 | 1.5 | 20 | 20 | `-` | `SW2014, SW2021` | -0.184 (-2.57, 30) | +0.009 (+0.35) | +0.15 (6) | -2.10 (15) | -6.23 (9) |
| `rs` | 10 | 2.0 | 20 | 20 | `-` | `SW2014, SW2021` | -0.184 (-2.29, 19) | +0.009 (+0.35) | NaN (3, +0.26) | -2.26 (10) | -2.28 (6) |

### 4.3 Plain Descriptive Assessment of Local Clusters
1. **All `10` short-horizon positive `rs` Tier-A cells (`D = 1, L = 5..20, N = 1..2`)** simply mirror the unconditional short-horizon positive `rs` baseline in `SW2003` and `SW2014` (`uncond t = +2.12` to `+4.34`), and turn negative/flat in `SW2021` (`t = -1.18` to `+0.47`). The `3` negative `rs` Tier-A cells (`D = 10, N = 20`) have opposite sign in `SW2003` and small pooled `n = 19..53`.
2. **The `10` negative `amt_share_z` Tier-A cells** concentrate at `N = 10..20` (`D = 5, 10`, `k = 1.0..2.0`, `L = 20..120`, pooled `n = 19..71`, `SW2003` positive at `D = 10, k = 2.0` where `n = 3..4`) plus one short-horizon cell (`D = 1, k = 1.0, L = 5, N = 2`, `n = 339`). Across the full `amt_share_z` surface, the negative sign is geographically unstable across eras (`L = 5..20` in `SW2003`, diffuse weak in `SW2014`, `L = 60..120` in `SW2021`), weakens to `0 / 30` pooled `|t| > 2` cells at `D = 5, k = 2.0`, and does not clear family-wise `max |t|` significance (`FWER p = 0.254` zero-signal, `0.396` raw-IC).

---

## 5. Appendix: Full Surface Heatmaps for `D = 1`, `D = 3`, and `D = 10`

### 5.1 Pooled Summary by `(Predictor, D)`

| Predictor | `D` | Pooled `|t|>2` (of 90) | `t > +2` / `t < -2` | Median IC | `k=1.0` `|t|>2` (of 30) | `k=1.5` `|t|>2` (of 30) | `k=2.0` `|t|>2` (of 30) | Max `|t|` Cell (`ALL_POOLED`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `amt_share_z` | 1 | 12 | 0 / 12 | -0.0191 | 5 | 4 | 3 | `k=1.0, L=5, N=2 (n=339, IC=-0.050, t=-3.48)` |
| `amt_share_z` | 3 | 6 | 0 / 6 | -0.0211 | 3 | 1 | 2 | `k=2.0, L=60, N=20 (n=36, IC=-0.095, t=-2.78)` |
| `amt_share_z` | 5 | 21 | 0 / 21 | -0.0314 | 15 | 6 | 0 | `k=1.0, L=10, N=2 (n=217, IC=-0.052, t=-3.36)` |
| `amt_share_z` | 10 | 24 | 0 / 24 | -0.0372 | 9 | 8 | 7 | `k=1.5, L=60, N=10 (n=35, IC=-0.159, t=-3.48)` |
| `rs` | 1 | 14 | 14 / 0 | +0.0221 | 6 | 6 | 2 | `k=2.0, L=5, N=2 (n=112, IC=+0.102, t=+2.79)` |
| `rs` | 3 | 3 | 3 / 0 | +0.0224 | 1 | 0 | 2 | `k=1.0, L=20, N=1 (n=382, IC=+0.041, t=+2.23)` |
| `rs` | 5 | 3 | 1 / 2 | +0.0042 | 0 | 2 | 1 | `k=2.0, L=5, N=1 (n=110, IC=+0.092, t=+2.28)` |
| `rs` | 10 | 7 | 0 / 7 | -0.0143 | 2 | 4 | 1 | `k=1.0, L=10, N=20 (n=53, IC=-0.088, t=-2.92)` |

### 5.2 Appendix Panel: `D = 1` Trading Day

![D=1 amt_share_z Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D1_amt_share_z_ic.png)

![D=1 amt_share_z HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D1_amt_share_z_t.png)

![D=1 rs Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D1_rs_ic.png)

![D=1 rs HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D1_rs_t.png)

### 5.3 Appendix Panel: `D = 3` Trading Days

![D=3 amt_share_z Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D3_amt_share_z_ic.png)

![D=3 amt_share_z HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D3_amt_share_z_t.png)

![D=3 rs Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D3_rs_ic.png)

![D=3 rs HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D3_rs_t.png)

### 5.4 Appendix Panel: `D = 10` Trading Days

![D=10 amt_share_z Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D10_amt_share_z_ic.png)

![D=10 amt_share_z HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D10_amt_share_z_t.png)

![D=10 rs Mean Rank IC](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D10_rs_ic.png)

![D=10 rs HAC t-statistic](D:/quant/research_reframe/l7/t/results/i014_surface/heatmap_D10_rs_t.png)

---

## 6. Saved Machine-Readable Artifacts & Final Verdict

- Full 2,880-cell down-event table: [surface_down_events.csv](file:///D:/quant/research_reframe/l7/t/results/i014_surface/surface_down_events.csv)
- Full 240-cell unconditional baseline table: [surface_unconditional.csv](file:///D:/quant/research_reframe/l7/t/results/i014_surface/surface_unconditional.csv)
- Multiplicity table & summary JSON: [multiplicity_table.csv](file:///D:/quant/research_reframe/l7/t/results/i014_surface/multiplicity_table.csv), [multiplicity_summary.json](file:///D:/quant/research_reframe/l7/t/results/i014_surface/multiplicity_summary.json)
- Raw 2,000-rep permutation null arrays: [perm_null_distributions.npz](file:///D:/quant/research_reframe/l7/t/results/i014_surface/perm_null_distributions.npz)
- Attempt log (`trial_family="l7_i014_surface"`): [attempts.jsonl](file:///D:/quant/research_reframe/research_log/attempts.jsonl)

### Plain Final Verdict

**FAIL / NO ROBUST FINDING.** Across the full pre-declared daily surface (`2,880` down-event cells + `240` unconditional cells), **no scope clears the family-wise `max |t|` permutation null** (`ALL_POOLED` `max |t| = 3.48`, `FWER p = 0.399` zero-signal / `0.711` raw-IC; `ALL_3_ERAS` `max |t| = 6.98`, `FWER p = 0.403` / `0.516`; `POOLED_AMT` `max |t| = 3.48`, `FWER p = 0.254` / `0.396`; `POOLED_RS` `max |t| = 2.92`, `FWER p = 0.565` / `0.842`; `POOLED_D5` `max |t| = 3.36`, `FWER p = 0.190` / `0.394`). Relative strength (`rs`) flips sign completely between `SW2003` (`+`) and `SW2021` (`-`), leaving `6.4%` 3-era sign agreement. Amount-share z-score (`amt_share_z`) leans consistently negative (`63 / 360` pooled cells with `t < -2`, `0` positive) with small localized `N = 10..20` negative pockets in `SW2014` and `SW2021`, but its active lookback scale shifts across eras (`L = 5..20` in `SW2003` vs `L = 60..120` in `SW2021`), it fails family-wise `max |t|` control under both nulls, and it does not clear the 5% raw-IC conditioning count null (`p = 0.0555`). I014 should remain classified as descriptive noise rather than an actionable cross-sectional industry signal.
