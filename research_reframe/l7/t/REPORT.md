# L7 Module T — Market Timing & Exposure Layer Report (I013 + I014)

- **Binding spec:** `L7_SYNTHESIS_v1.0.md` Rulings 2, 3, 7, 8 (explicit architect override re-opening `P0-4` at user request `I013`).
- **Data boundary:** strictly `<= 2024-12-31` (asserted on every read; zero access to `>= 2025-01-01` or `>= 2026-10-01`).
- **Target asset:** Causal weekly-rebalanced EW small-cap (`sg0`) index, `2016-01-04 .. 2024-12-31` (`2187` trading days), `20 bp` cost per unit `|Δe_t|`, cash rate `r_f = 0%`.
- **Primary test (member of combined L7 Holm family `m = 3`):** `ΔSharpe(Learned-T − Const(ē)) = -0.0018` (`ē = 0.7226`, stationary bootstrap mean block `20`, `B = 10,000`), **raw two-sided `p = 0.9863`** (one-sided `p = 0.5007`, 95% CI `[-0.2103, +0.1822]`).
- **Runtime & Memory:** `31.5s` CPU, peak RSS `1.41 GiB` (cap `<= 5.00 GiB`).

## Headline Returns Table (2016–2024 & Per Year — sg0 Target Asset, Net of 20 bp/|Δe|)

Columns: `Ann` = annualized return, `MDD` = max drawdown, `SR` = annualized Sharpe (`r_f = 0`), `Exp` = average exposure. `T` = Learned-T, `Const` = constant exposure `ē`, `B0` = always 100%, `B1` = Moreira–Muir vol-managed, `B2` = 200-day MA, `B3` = 12–1 TSMOM.

| Period | T Ann | T MDD | T SR | T Exp | Const Ann | Const MDD | Const SR | Const Exp | B0 Ann | B0 MDD | B0 SR | B0 Exp | B1 Ann | B1 MDD | B1 SR | B1 Exp | B2 Ann | B2 MDD | B2 SR | B2 Exp | B3 Ann | B3 MDD | B3 SR | B3 Exp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ALL 2016-2024** | +12.1% | -35.1% | 0.68 | 0.72 | +11.2% | -31.1% | 0.68 | 0.72 | +14.8% | -40.8% | 0.68 | 1.00 | +2.7% | -47.0% | 0.24 | 0.82 | +8.0% | -31.2% | 0.50 | 0.70 | +7.7% | -34.3% | 0.46 | 0.78 |
| 2016 | +16.4% | -27.6% | 0.67 | 0.89 | +15.9% | -23.0% | 0.74 | 0.72 | +20.7% | -30.7% | 0.74 | 1.00 | +17.3% | -11.0% | 1.01 | 0.69 | +3.5% | -31.2% | 0.27 | 0.90 | +10.7% | -30.7% | 0.48 | 0.91 |
| 2017 | -14.1% | -20.0% | -0.81 | 0.96 | -7.4% | -14.1% | -0.55 | 0.72 | -10.5% | -19.1% | -0.55 | 1.00 | -13.0% | -19.6% | -0.73 | 0.96 | -11.0% | -16.0% | -0.94 | 0.51 | -8.0% | -19.1% | -0.41 | 0.88 |
| 2018 | -11.7% | -23.3% | -0.61 | 0.75 | -14.6% | -23.3% | -0.79 | 0.72 | -20.3% | -31.2% | -0.79 | 1.00 | -34.6% | -36.6% | -1.89 | 0.78 | +0.0% | +0.0% | — | 0.00 | -1.5% | -2.5% | -0.63 | 0.02 |
| 2019 | +32.8% | -12.1% | 1.93 | 0.67 | +28.4% | -12.1% | 1.65 | 0.72 | +40.3% | -16.6% | 1.65 | 1.00 | +28.0% | -15.9% | 1.42 | 0.87 | +25.6% | -16.6% | 1.19 | 0.82 | -1.2% | -17.2% | 0.02 | 0.76 |
| 2020 | +17.3% | -12.2% | 1.17 | 0.54 | +15.8% | -11.1% | 1.01 | 0.72 | +21.6% | -15.2% | 1.01 | 1.00 | +7.3% | -14.2% | 0.48 | 0.84 | +9.3% | -16.1% | 0.53 | 0.96 | +21.3% | -15.2% | 1.01 | 0.93 |
| 2021 | +8.0% | -9.1% | 0.93 | 0.50 | +29.3% | -8.4% | 2.32 | 0.72 | +42.2% | -11.5% | 2.32 | 1.00 | +43.5% | -10.7% | 2.42 | 0.99 | +30.3% | -9.1% | 2.04 | 0.84 | +42.2% | -11.5% | 2.32 | 1.00 |
| 2022 | +10.9% | -17.4% | 0.72 | 0.71 | +5.4% | -19.2% | 0.40 | 0.72 | +6.8% | -25.8% | 0.40 | 1.00 | -10.1% | -23.8% | -0.49 | 0.77 | -6.3% | -19.3% | -0.24 | 0.86 | +4.7% | -25.8% | 0.31 | 1.00 |
| 2023 | +20.2% | -7.5% | 1.95 | 0.69 | +23.3% | -6.6% | 2.08 | 0.72 | +33.3% | -9.1% | 2.08 | 1.00 | +33.3% | -9.1% | 2.08 | 1.00 | +30.2% | -9.1% | 2.00 | 0.99 | +33.3% | -9.1% | 2.08 | 1.00 |
| 2024 | +41.5% | -25.0% | 1.19 | 0.79 | +13.2% | -26.0% | 0.58 | 0.72 | +16.3% | -34.3% | 0.58 | 1.00 | -19.4% | -31.4% | -1.05 | 0.51 | -0.3% | -24.7% | 0.11 | 0.37 | -18.3% | -34.3% | -0.56 | 0.53 |

---

## 1. Target Asset Construction (`sg0` Index vs EW Market, 2011–2024)

### Construction Specification (Strictly Causal)
- **Sources & cleaning:** `daily_ext_2011_2019.parquet` (2011–2019) concatenated seamlessly with `panel.parquet` (2020–2024, filtered `< 2025-01-01` and cleaned identically via `clean_raw_daily_frame`: drops B-shares `200/201/900`, drops pre-2021-11-15 BSE, drops recoded duplicates `300114/000043/000022`). Adjusted factor alignment across the `2019-12-31 -> 2020-01-02` seam is verified `100.0%` identical scale.
- **Suspension & corporate-action hygiene:** Suspensions are NULL rows and are **never** forward-filled or treated as zero return (`no interpolation`). Daily stock returns `ret_1d` require tradable positive close/volume/amount/factor on both `day_id = d` and `d - 1` and exclude `suspect_action` rows. Caveat: historical PIT `is_st` is unavailable (`NULL`).
- **Causal weekly rebalance:** At the close of the last trading day `t_reb` of each ISO week, eligible stocks (tradable on `t_reb`, non-suspect, finite trailing 20-tradable-day mean `amount` with `min_samples=10`, matching `dataset.py:82`) are ranked by `amt20`. The bottom tercile (`rank / N_elig <= 1/3`) defines the frozen `sg0` basket held for all trading days of the **next** ISO week (`t_reb < t <= t_reb_next`). Daily `sg0` return is the equal-weight mean of valid contiguous `ret_1d` across active basket members.
- **Exposure change cost:** `r_net(t) = e_t * r_sg0(t) - 0.0020 * |e_t - e_{t-1}|` (`20 bp` per unit `|Δe|`, `e_t` decided at close of `t - 1` and applied at `t`).

### Annual Returns: `sg0` Small-Cap Index vs Equal-Weight (`EW`) Market (2011–2024)

| Period | Days | sg0 Ann Ret | sg0 MDD | sg0 Sharpe | EW Ann Ret | EW MDD | EW Sharpe | sg0 − EW Ann | Corr | Mean sg0 Members | Mean Valid Ret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL 2011-2024 | 3387 | +26.64% | -53.79% | 0.99 | +11.38% | -53.46% | 0.52 | +15.26% | 0.9842 | 1134 | 1128 |
| OOS 2016-2024 | 2187 | +14.77% | -40.83% | 0.68 | +2.81% | -44.06% | 0.24 | +11.96% | 0.9778 | 1339 | 1335 |
| 2011 | 230 | -18.23% | -29.72% | -0.77 | -26.87% | -35.77% | -1.17 | +8.65% | 0.9917 | 694 | 677 |
| 2012 | 243 | +16.63% | -19.28% | 0.75 | +3.95% | -27.87% | 0.28 | +12.68% | 0.9931 | 771 | 760 |
| 2013 | 238 | +49.06% | -16.48% | 1.99 | +28.21% | -16.64% | 1.19 | +20.84% | 0.9868 | 790 | 785 |
| 2014 | 245 | +72.52% | -11.39% | 2.80 | +55.81% | -11.04% | 2.21 | +16.70% | 0.9744 | 774 | 765 |
| 2015 | 244 | +213.61% | -53.79% | 2.30 | +126.00% | -53.46% | 1.73 | +87.61% | 0.9945 | 774 | 759 |
| 2016 | 244 | +20.70% | -30.73% | 0.74 | -0.98% | -32.92% | 0.15 | +21.68% | 0.9966 | 872 | 864 |
| 2017 | 244 | -10.51% | -19.11% | -0.55 | -5.45% | -17.65% | -0.22 | -5.06% | 0.9839 | 1008 | 1002 |
| 2018 | 243 | -20.29% | -31.19% | -0.79 | -31.11% | -37.49% | -1.28 | +10.82% | 0.9882 | 1118 | 1114 |
| 2019 | 244 | +40.30% | -16.63% | 1.65 | +30.00% | -20.06% | 1.22 | +10.30% | 0.9898 | 1205 | 1203 |
| 2020 | 243 | +21.64% | -15.16% | 1.01 | +18.75% | -13.54% | 0.82 | +2.89% | 0.9671 | 1291 | 1288 |
| 2021 | 243 | +42.15% | -11.53% | 2.32 | +25.97% | -11.30% | 1.50 | +16.18% | 0.9176 | 1447 | 1445 |
| 2022 | 242 | +6.76% | -25.85% | 0.40 | -11.45% | -28.87% | -0.39 | +18.21% | 0.9782 | 1607 | 1604 |
| 2023 | 242 | +33.30% | -9.12% | 2.08 | +10.26% | -12.90% | 0.75 | +23.04% | 0.9323 | 1728 | 1726 |
| 2024 | 242 | +16.29% | -34.33% | 0.58 | +4.76% | -30.02% | 0.31 | +11.53% | 0.9819 | 1780 | 1778 |

---

## 2. Pre-Declared Market-State Features & Model Specification (Fixed BEFORE Fitting)

Exactly **8** strictly causal market-state features (computed at close of day `t` using only data `<= t`, standardized strictly inside each fold's purged expanding training window):

| # | Feature | Definition (Strictly Causal at Day `t` Close) |
|---:|---|---|
| 1 | `sg0_trend_20d` | 20-trading-day cumulative sg0 return (short-term small-cap trend) |
| 2 | `sg0_trend_250d` | 250-trading-day cumulative sg0 return (long-term small-cap trend) |
| 3 | `sg0_vol_20d` | 20-trading-day realized volatility of sg0 daily returns (annualized) |
| 4 | `breadth_20d` | 20-trading-day rolling mean of market net breadth (pct_up - pct_down) |
| 5 | `limit_net_20d` | 20-trading-day rolling mean of (n_limit_up - n_limit_down) / n_tradable |
| 6 | `nhnl_60d` | 5-trading-day rolling mean of (n_high_60d - n_low_60d) / n_eligible_60d |
| 7 | `amt_z_60d` | 60-trading-day rolling z-score of log(total_amount) |
| 8 | `disp_20d` | 20-trading-day rolling mean of cross-sectional return dispersion (ret_dispersion) |

### Model & Exposure Mapping (Literal Ruling 3)
- **Model:** `StandardScaler` + `LogisticRegression(penalty='l2', C=0.1, solver='lbfgs')` predicting `P(next-20-day sg0 cumulative return > 0)`. `C = 0.1` fixed in advance (reflecting ~`1/20` effective sample weight for daily overlapping 20-day labels; zero OOS hyperparameter search).
- **Walk-forward & purge:** Expanding window starting `2011` (training begins once 250-day warmup completes in early `2012`), re-fitted once per calendar year for `Y ∈ {2016..2024}`. Strictly enforces `label_end_idx <= cutoff_idx(Y-1)` (exact 20-trading-day purge before every year boundary).
- **Exposure map:** `raw_t = clip(2 * p_hat_t - 0.5, 0, 1)`, `target_t = round_to_quarter(raw_t) ∈ {0, 0.25, 0.50, 0.75, 1.0}`, update current exposure only if `|target_t - current| >= 0.25`, applied at `T+1`.
- **Controls (same 2016–2024 window, `T+1`, 20 bp cost):** `B0` always `1.0`; `Const(ē)` constant at Learned-T's mean exposure; `B1` Moreira–Muir vol-managed (`clip(median(RV_21_train)/RV_21, 0, 1)` with expanding causal median `RV_21`, quarter-step map); `B2` 200-day MA (`1[sg0_nav > MA200]`); `B3` 12–1 TSMOM (`1[sg0_nav(t-21)/sg0_nav(t-252) - 1 > 0]`).

### Walk-Forward Fold Audit & Fitted Coefficients

| Pred Year | Train Window | Max Label End | Cutoff Date | Purge (d) | Train N | Train Pos% | OOS Mean `p̂` | OOS Dir Acc | Intercept | `trend20` | `trend250` | `vol20` | `breadth` | `lim_net` | `nhnl60` | `amt_z60` | `disp20` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 2012-02-07..2015-12-03 | 2015-12-31 | 2015-12-31 | 20 | 931 | 70.8% | 0.697 | 77.3% | +0.91 | -0.15 | -0.03 | -0.33 | -0.08 | -0.27 | +0.03 | +0.25 | +0.26 |
| 2017 | 2012-02-07..2016-12-02 | 2016-12-30 | 2016-12-30 | 20 | 1175 | 70.9% | 0.736 | 44.9% | +0.91 | -0.05 | -0.04 | -0.19 | -0.06 | -0.29 | -0.03 | +0.22 | +0.04 |
| 2018 | 2012-02-07..2017-12-01 | 2017-12-29 | 2017-12-29 | 20 | 1419 | 66.3% | 0.626 | 39.7% | +0.70 | -0.03 | +0.01 | +0.11 | +0.08 | -0.32 | +0.15 | +0.15 | -0.18 |
| 2019 | 2012-02-07..2018-11-30 | 2018-12-28 | 2018-12-28 | 20 | 1662 | 62.8% | 0.585 | 57.8% | +0.56 | -0.35 | +0.27 | +0.29 | +0.20 | -0.16 | +0.09 | +0.26 | -0.36 |
| 2020 | 2012-02-07..2019-12-03 | 2019-12-31 | 2019-12-31 | 20 | 1906 | 62.1% | 0.518 | 47.8% | +0.52 | -0.28 | +0.23 | +0.35 | +0.16 | -0.13 | +0.05 | +0.29 | -0.39 |
| 2021 | 2012-02-07..2020-12-03 | 2020-12-31 | 2020-12-31 | 20 | 2149 | 62.1% | 0.502 | 46.0% | +0.52 | -0.17 | +0.12 | +0.30 | +0.01 | -0.12 | +0.08 | +0.30 | -0.27 |
| 2022 | 2012-02-07..2021-12-03 | 2021-12-31 | 2021-12-31 | 20 | 2392 | 63.2% | 0.605 | 51.6% | +0.56 | -0.14 | -0.04 | +0.10 | +0.12 | -0.20 | +0.07 | +0.19 | +0.03 |
| 2023 | 2012-02-07..2022-12-02 | 2022-12-30 | 2022-12-30 | 20 | 2634 | 62.6% | 0.593 | 60.5% | +0.53 | -0.05 | -0.09 | +0.15 | +0.10 | -0.21 | +0.04 | +0.22 | +0.01 |
| 2024 | 2012-02-07..2023-12-01 | 2023-12-29 | 2023-12-29 | 20 | 2876 | 62.4% | 0.650 | 55.6% | +0.52 | -0.06 | -0.08 | +0.12 | +0.12 | -0.17 | -0.02 | +0.19 | +0.04 |

---

## 3. Primary Test & Full 2016–2024 Diagnostics

### 3.1 Summary Metrics & Exposure Diagnostics (2016–2024)

| Strategy | Ann Ret | Cum Ret | Ann Vol | Sharpe | Max DD | Calmar | Avg Exp | # Changes | Σ|Δe| | Cost (bp/yr) | Down Cap (M) | Up Cap (M) | Down Cap (D) | Up Cap (D) | % at 0 / 0.25 / 0.5 / 0.75 / 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Learned-T | +12.12% | +169.8% | 19.63% | 0.681 | -35.13% | 0.34 | 0.723 | 414 | 104.00 | 239.7 | 0.76 | 0.68 | 0.73 | 0.74 | 0/5/26/44/25 |
| Const(e_bar) | +11.16% | +150.4% | 17.82% | 0.683 | -31.05% | 0.36 | 0.723 | 0 | 0.00 | 0.0 | 0.76 | 0.66 | 0.72 | 0.72 | const 0.723 |
| B0 (100%) | +14.77% | +230.6% | 24.67% | 0.683 | -40.83% | 0.36 | 1.000 | 0 | 0.00 | 0.0 | 1.00 | 1.00 | 1.00 | 1.00 | 0/0/0/0/100 |
| B1 (VolMgd) | +2.70% | +26.0% | 17.80% | 0.240 | -46.98% | 0.06 | 0.823 | 139 | 38.75 | 89.3 | 0.97 | 0.62 | 0.77 | 0.71 | 2/8/14/10/66 |
| B2 (MA200) | +8.03% | +95.5% | 19.12% | 0.500 | -31.21% | 0.26 | 0.696 | 54 | 54.00 | 124.4 | 0.83 | 0.63 | 0.65 | 0.64 | 30/0/0/0/70 |
| B3 (TSMOM) | +7.69% | +90.1% | 20.87% | 0.461 | -34.33% | 0.22 | 0.782 | 30 | 30.00 | 69.1 | 0.83 | 0.62 | 0.76 | 0.74 | 22/0/0/0/78 |
| *Sens: Learned-T (raw hyst ±0.25)* | +11.94% | +166.1% | 20.17% | 0.661 | -35.37% | 0.34 | 0.738 | 65 | 17.00 | 39.2 | 0.78 | 0.69 | 0.76 | 0.76 | 0/5/23/44/28 |

### 3.2 Primary & Pairwise Stationary Bootstrap Sharpe Tests (Mean Block = 20, `B = 10,000`, 2016–2024)

| Comparison | Role | SR(A) | SR(B) | ΔSharpe (A−B) | Corr(A,B) | Boot SE | 95% Boot CI | Raw Two-Sided `p` | Raw One-Sided `p` (A>B) | LW HAC `z` (`p`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **Learned-T vs Const(ē)** | **PRIMARY (Holm m=3)** | 0.681 | 0.683 | **-0.0018** | 0.967 | 0.0991 | [-0.210, +0.182] | **0.9863** | 0.5007 | -0.02 (0.9845) |
| Learned-T vs B0 (100%) | Descriptive | 0.681 | 0.683 | -0.0018 | 0.967 | 0.0991 | [-0.210, +0.182] | 0.9863 | 0.5007 | -0.02 (0.9845) |
| Learned-T vs B1 (VolMgd) | Descriptive | 0.681 | 0.240 | +0.4416 | 0.793 | 0.2361 | [-0.025, +0.896] | 0.0629 | 0.0292 | +1.88 (0.0603) |
| Learned-T vs B2 (MA200) | Descriptive | 0.681 | 0.500 | +0.1809 | 0.747 | 0.2346 | [-0.302, +0.629] | 0.4230 | 0.1995 | +0.77 (0.4387) |
| Learned-T vs B3 (TSMOM) | Descriptive | 0.681 | 0.461 | +0.2208 | 0.795 | 0.2438 | [-0.264, +0.686] | 0.3698 | 0.1675 | +0.90 (0.3660) |
| B1 (VolMgd) vs B0 (100%) | Descriptive | 0.240 | 0.683 | -0.4434 | 0.875 | 0.1733 | [-0.779, -0.095] | 0.0099 | 0.9949 | -2.48 (0.0131) |
| B2 (MA200) vs B0 (100%) | Descriptive | 0.500 | 0.683 | -0.1828 | 0.775 | 0.2139 | [-0.587, +0.253] | 0.3844 | 0.8147 | -0.82 (0.4103) |
| B3 (TSMOM) vs B0 (100%) | Descriptive | 0.461 | 0.683 | -0.2226 | 0.845 | 0.2058 | [-0.622, +0.191] | 0.2766 | 0.8709 | -1.06 (0.2911) |
| Learned-T(raw_hyst) vs Const | Descriptive | 0.661 | 0.683 | -0.0224 | 0.973 | 0.0817 | [-0.188, +0.132] | 0.7792 | 0.5958 | -0.28 (0.7795) |

### 3.3 Drawdowns & Average Exposure in Market-Down Periods (2016–2024)

Automatic peak-to-trough `sg0` drawdowns `<= -15%` in 2016–2024: `2016-01-04..2016-01-28` (`-30.7%`, recovery `2016-07-12`); `2017-03-21..2018-10-18` (`-40.8%`, recovery `2020-03-06`); `2020-09-08..2021-02-08` (`-19.7%`, recovery `2021-06-01`); `2022-01-17..2022-04-26` (`-25.8%`, recovery `2022-07-28`); `2024-01-02..2024-02-07` (`-34.3%`, recovery `2024-10-08`).

| Market-Down Episode | Dates | Days | B0 MDD (Cum) | Const(ē) MDD (Cum) | Learned-T MDD (Cum / Exp) | B1 MDD (Cum / Exp) | B2 MDD (Cum / Exp) | B3 MDD (Cum / Exp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2016-01 Circuit Breaker | 2016-01-04..2016-01-28 | 19 | -30.7% (-30.7%) | -23.0% (-23.0%) | -27.6% (-27.6% / 0.93) | -11.0% (-9.5% / 0.18) | -26.9% (-26.9% / 0.89) | -30.7% (-30.7% / 1.00) |
| 2016-11..2018-10 Small-Cap Bear | 2016-11-22..2018-10-18 | 465 | -40.8% (-39.0%) | -31.1% (-29.5%) | -35.1% (-34.3% / 0.87) | -47.0% (-45.4% / 0.91) | -16.0% (-13.5% / 0.33) | -19.1% (-12.0% / 0.54) |
| 2018 Calendar Bear | 2018-01-02..2018-10-18 | 192 | -31.2% (-29.9%) | -23.3% (-22.3%) | -23.3% (-21.4% / 0.73) | -36.6% (-35.5% / 0.82) | +0.0% (+0.0% / 0.00) | -2.5% (-1.5% / 0.03) |
| 2019-04..2019-08 Pullback | 2019-04-08..2019-08-06 | 83 | -16.1% (-14.5%) | -11.8% (-10.5%) | -11.8% (-11.0% / 0.54) | -15.4% (-13.9% / 0.75) | -16.1% (-14.5% / 1.00) | -16.7% (-15.1% / 0.99) |
| 2020-07..2021-02 Small-Cap Slump | 2020-07-13..2021-02-08 | 144 | -19.7% (-9.9%) | -14.5% (-7.1%) | -13.3% (-8.7% / 0.51) | -18.7% (-11.9% / 0.91) | -14.2% (-3.8% / 0.85) | -19.7% (-9.9% / 1.00) |
| 2022-01..2022-04 Selloff | 2022-01-04..2022-04-26 | 74 | -25.8% (-23.2%) | -19.2% (-17.1%) | -17.4% (-15.2% / 0.70) | -23.8% (-21.1% / 0.68) | -19.0% (-16.1% / 0.89) | -25.8% (-23.2% / 1.00) |
| 2023-02..2024-02 Micro-Cap Crash | 2023-02-13..2024-02-07 | 245 | -34.3% (-23.3%) | -26.0% (-17.1%) | -25.0% (-17.5% / 0.68) | -19.0% (-5.4% / 0.97) | -17.1% (-5.4% / 0.95) | -34.3% (-23.3% / 1.00) |
| 2024-01..2024-02 Liquidity Shock | 2024-01-02..2024-02-07 | 27 | -34.3% (-33.6%) | -26.0% (-25.4%) | -25.0% (-24.4% / 0.67) | -19.0% (-18.1% / 0.71) | -17.1% (-16.1% / 0.63) | -34.3% (-33.6% / 1.00) |

---

## 4. Descriptive 2022–2024 Application to `C1_POS` (`decision_v3.py` Exact Ledger)

- **Engine:** `decision_v3.run_ledger (V0 canonical R0 tick-cost ledger, tests passed)` (`pytest l7/e/test_decision_v3.py`: 8/8 passed). Policy = V0 canonical R0 tick-cost ledger (`N=50`, `H=5`, `2N` buffer, 100/200 lots, 5 RMB min fee, opening-limit buy block, one-price lower-limit sell retry, cash-withholding exposure reduction, forced-trim band `0.20`).
- **Descriptive only (Ruling 2):** `2022–2024` has only 3 years and is dominated by a single rally (`2024-09..2024-11`) and validation-tuned `C1_POS` predictions.

### 4.1 Full 2022–2024 vs Excluding `2024-09..2024-11` vs `2024-09..2024-11` Only

| Arm | Mode | ALL 22–24 Ann | ALL MDD | ALL SR | ALL ActExp | Ex 24-09..11 Ann | Ex MDD | Ex SR | 24-09..11 Cum | 2022 Ann | 2023 Ann | 2024 Ann | Forced Trims | Cash Withheld (d) | Ann Turn (1-sided) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | decision_v3_exact | +25.0% | -37.3% | 0.84 | 0.97 | -7.6% | -37.3% | -0.15 | +132.7% | -4.2% | +0.1% | +102.3% | 0 | 0 | 31.9x |
| Learned-T | decision_v3_exact | +31.2% | -27.3% | 1.15 | 0.68 | -0.3% | -27.3% | 0.08 | +119.2% | -0.7% | +0.8% | +124.1% | 167 | 0 | 22.9x |
| B1_VolMgd | decision_v3_exact | -7.6% | -36.9% | -0.40 | 0.71 | -15.3% | -36.3% | -0.97 | +23.7% | -15.2% | +0.3% | -7.3% | 150 | 8 | 23.1x |
| B2_MA200 | decision_v3_exact | +12.1% | -28.0% | 0.62 | 0.69 | -12.3% | -29.3% | -0.79 | +96.2% | -12.6% | -1.7% | +63.1% | 339 | 37 | 22.9x |
| B3_TSMOM12_1 | decision_v3_exact | -4.5% | -38.9% | -0.06 | 0.80 | -9.3% | -38.9% | -0.26 | +13.3% | -9.0% | +0.3% | -4.7% | 245 | 22 | 26.2x |
| Const_e_bar | exact_scaled_B0 (constant e=0.7226, 2016-2024 Learned-T mean) | +18.8% | -28.3% | 0.84 | 0.70 | -4.8% | -28.3% | -0.15 | +86.1% | -2.3% | +0.2% | +70.3% | — | — | 23.0x |
| Const_Q(0.75) | decision_v3_exact (constant quarter e=0.75) | +19.6% | -28.0% | 0.87 | 0.71 | -4.2% | -28.0% | -0.12 | +86.4% | -0.8% | -0.0% | +71.5% | 0 | 0 | 23.3x |

---

## 5. I014 Descriptive: Down-Week SW-L1 Industry Relative Strength & Amount-Share Z-Score

### 5.1 Taxonomy Audit & Ruling 8 Compliance
- **Era 1 (`SW2003`, `2011-01-04..2014-02-20`):** `23` L1 codes; `16 / 129` causal `>1σ` down-weeks (after 26-week causal `σ` warmup).
- **Era 2 (`SW2014`, `2014-02-21..2021-07-29`):** `28` L1 codes; `46 / 380` causal `>1σ` down-weeks.
- **Era 3 (`SW2021`, `2021-07-30..2024-12-31`):** `31` L1 codes; `22 / 173` causal `>1σ` down-weeks.
- **1-to-1 SW2021 mapping audit (Ruling 8):** `16` codes are 1-to-1 continuous across all 3 eras; `27` of 28 `SW2014` codes map 1-to-1 into `SW2021`. Flagged non-1-to-1 codes: retired `SW2003` (`210000, 250000, 260000, 310000, 320000, 440000, 470000`), retired `SW2014` (`210000` — Mining split into Coal `740000` + Petrochem `750000`), new `SW2021` (`740000, 750000, 760000, 770000`). All rolling windows are computed strictly **within** each era and transition week pairs are excluded.
- **Down-week definition (strictly causal):** ISO week `w` is flagged as `down_gt_1sigma` iff `R_sg0(w) < -1.0 * std(R_sg0[w-52 .. w-1])` (`min_periods=26`). Target is next-week (`w + 1`) cross-sectional SW-L1 relative return. Beta-controlled check residualizes each feature against trailing 60-day industry beta to `sg0` within each week (Opus Finding 14).

### 5.2 Down-Week (`sg0 < −1σ`) Next-Week SW-L1 Rank IC by Taxonomy Era

| Taxonomy Era | Predictor | Down Weeks | Mean Rank IC | HAC SE | HAC `t` | HAC `p` | Hit% (>0) | Beta-Ctrl IC | Beta-Ctrl HAC `t` (`p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| SW2003 | `rs_20d` | 16 | +0.2489 | 0.0837 | 2.97 | 0.0029 | 68.8% | +0.1864 | 3.08 (0.0021) |
| SW2003 | `rs_60d` | 16 | +0.2025 | 0.1052 | 1.92 | 0.0543 | 68.8% | +0.1376 | 1.65 (0.0993) |
| SW2003 | `amt_share_z_20d` | 16 | +0.0194 | 0.0620 | 0.31 | 0.7545 | 56.2% | +0.0366 | 0.82 (0.4140) |
| SW2003 | `amt_share_z_60d` | 16 | +0.0989 | 0.0566 | 1.75 | 0.0805 | 68.8% | +0.0797 | 1.43 (0.1540) |
| SW2014 | `rs_20d` | 46 | -0.0100 | 0.0388 | -0.26 | 0.7964 | 45.7% | +0.0271 | 0.98 (0.3271) |
| SW2014 | `rs_60d` | 45 | -0.0013 | 0.0400 | -0.03 | 0.9743 | 48.9% | +0.0391 | 1.38 (0.1685) |
| SW2014 | `amt_share_z_20d` | 46 | -0.0575 | 0.0331 | -1.74 | 0.0824 | 45.7% | -0.0546 | -1.91 (0.0556) |
| SW2014 | `amt_share_z_60d` | 45 | -0.0571 | 0.0401 | -1.42 | 0.1544 | 40.0% | -0.0387 | -1.24 (0.2144) |
| SW2021 | `rs_20d` | 22 | -0.0874 | 0.0891 | -0.98 | 0.3267 | 31.8% | -0.0928 | -1.27 (0.2025) |
| SW2021 | `rs_60d` | 20 | -0.1794 | 0.0660 | -2.72 | 0.0066 | 25.0% | -0.1063 | -2.07 (0.0380) |
| SW2021 | `amt_share_z_20d` | 22 | -0.0071 | 0.0411 | -0.17 | 0.8630 | 40.9% | -0.0523 | -1.53 (0.1253) |
| SW2021 | `amt_share_z_60d` | 20 | -0.1495 | 0.0533 | -2.81 | 0.0050 | 25.0% | -0.1397 | -4.26 (0.0000) |
| ALL_POOLED | `rs_20d` | 84 | +0.0190 | 0.0433 | 0.44 | 0.6602 | 46.4% | +0.0260 | 0.74 (0.4584) |
| ALL_POOLED | `rs_60d` | 81 | -0.0050 | 0.0444 | -0.11 | 0.9102 | 46.9% | +0.0227 | 0.71 (0.4796) |
| ALL_POOLED | `amt_share_z_20d` | 84 | -0.0297 | 0.0245 | -1.21 | 0.2255 | 46.4% | -0.0366 | -1.75 (0.0809) |
| ALL_POOLED | `amt_share_z_60d` | 81 | -0.0491 | 0.0320 | -1.53 | 0.1251 | 42.0% | -0.0402 | -1.52 (0.1289) |

### 5.3 Context: All Weeks (with Causal `σ`) Next-Week SW-L1 Rank IC by Taxonomy Era

| Taxonomy Era | Predictor | Weeks | Mean Rank IC | HAC `t` | HAC `p` | Beta-Ctrl IC | Beta-Ctrl HAC `t` |
|---|---|---:|---:|---:|---:|---:|---:|
| SW2003 | `rs_20d` | 129 | +0.0571 | 1.56 | 0.1180 | +0.0276 | 0.80 |
| SW2003 | `rs_60d` | 129 | +0.0625 | 1.55 | 0.1208 | +0.0557 | 1.61 |
| SW2003 | `amt_share_z_20d` | 129 | +0.0011 | 0.04 | 0.9643 | -0.0086 | -0.36 |
| SW2003 | `amt_share_z_60d` | 129 | +0.0129 | 0.49 | 0.6231 | +0.0036 | 0.16 |
| SW2014 | `rs_20d` | 373 | +0.0439 | 2.59 | 0.0096 | +0.0415 | 3.00 |
| SW2014 | `rs_60d` | 368 | +0.0267 | 1.62 | 0.1051 | +0.0397 | 3.13 |
| SW2014 | `amt_share_z_20d` | 373 | -0.0019 | -0.15 | 0.8769 | -0.0076 | -0.70 |
| SW2014 | `amt_share_z_60d` | 368 | +0.0008 | 0.06 | 0.9547 | -0.0075 | -0.64 |
| SW2021 | `rs_20d` | 165 | -0.0199 | -0.87 | 0.3834 | -0.0466 | -2.03 |
| SW2021 | `rs_60d` | 160 | -0.0574 | -1.94 | 0.0524 | -0.0412 | -1.66 |
| SW2021 | `amt_share_z_20d` | 165 | -0.0351 | -2.27 | 0.0231 | -0.0487 | -3.46 |
| SW2021 | `amt_share_z_60d` | 160 | -0.0546 | -2.63 | 0.0086 | -0.0571 | -3.16 |
| ALL_POOLED | `rs_20d` | 667 | +0.0307 | 2.32 | 0.0201 | +0.0170 | 1.41 |
| ALL_POOLED | `rs_60d` | 657 | +0.0132 | 0.90 | 0.3670 | +0.0231 | 1.91 |
| ALL_POOLED | `amt_share_z_20d` | 667 | -0.0095 | -1.05 | 0.2920 | -0.0180 | -2.13 |
| ALL_POOLED | `amt_share_z_60d` | 657 | -0.0103 | -0.98 | 0.3264 | -0.0174 | -1.89 |

---

## 6. Final Returns Table & Verdict

| Period | T Ann | T MDD | T SR | T Exp | Const Ann | Const MDD | Const SR | Const Exp | B0 Ann | B0 MDD | B0 SR | B0 Exp | B1 Ann | B1 MDD | B1 SR | B1 Exp | B2 Ann | B2 MDD | B2 SR | B2 Exp | B3 Ann | B3 MDD | B3 SR | B3 Exp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ALL 2016-2024** | +12.1% | -35.1% | 0.68 | 0.72 | +11.2% | -31.1% | 0.68 | 0.72 | +14.8% | -40.8% | 0.68 | 1.00 | +2.7% | -47.0% | 0.24 | 0.82 | +8.0% | -31.2% | 0.50 | 0.70 | +7.7% | -34.3% | 0.46 | 0.78 |
| 2016 | +16.4% | -27.6% | 0.67 | 0.89 | +15.9% | -23.0% | 0.74 | 0.72 | +20.7% | -30.7% | 0.74 | 1.00 | +17.3% | -11.0% | 1.01 | 0.69 | +3.5% | -31.2% | 0.27 | 0.90 | +10.7% | -30.7% | 0.48 | 0.91 |
| 2017 | -14.1% | -20.0% | -0.81 | 0.96 | -7.4% | -14.1% | -0.55 | 0.72 | -10.5% | -19.1% | -0.55 | 1.00 | -13.0% | -19.6% | -0.73 | 0.96 | -11.0% | -16.0% | -0.94 | 0.51 | -8.0% | -19.1% | -0.41 | 0.88 |
| 2018 | -11.7% | -23.3% | -0.61 | 0.75 | -14.6% | -23.3% | -0.79 | 0.72 | -20.3% | -31.2% | -0.79 | 1.00 | -34.6% | -36.6% | -1.89 | 0.78 | +0.0% | +0.0% | — | 0.00 | -1.5% | -2.5% | -0.63 | 0.02 |
| 2019 | +32.8% | -12.1% | 1.93 | 0.67 | +28.4% | -12.1% | 1.65 | 0.72 | +40.3% | -16.6% | 1.65 | 1.00 | +28.0% | -15.9% | 1.42 | 0.87 | +25.6% | -16.6% | 1.19 | 0.82 | -1.2% | -17.2% | 0.02 | 0.76 |
| 2020 | +17.3% | -12.2% | 1.17 | 0.54 | +15.8% | -11.1% | 1.01 | 0.72 | +21.6% | -15.2% | 1.01 | 1.00 | +7.3% | -14.2% | 0.48 | 0.84 | +9.3% | -16.1% | 0.53 | 0.96 | +21.3% | -15.2% | 1.01 | 0.93 |
| 2021 | +8.0% | -9.1% | 0.93 | 0.50 | +29.3% | -8.4% | 2.32 | 0.72 | +42.2% | -11.5% | 2.32 | 1.00 | +43.5% | -10.7% | 2.42 | 0.99 | +30.3% | -9.1% | 2.04 | 0.84 | +42.2% | -11.5% | 2.32 | 1.00 |
| 2022 | +10.9% | -17.4% | 0.72 | 0.71 | +5.4% | -19.2% | 0.40 | 0.72 | +6.8% | -25.8% | 0.40 | 1.00 | -10.1% | -23.8% | -0.49 | 0.77 | -6.3% | -19.3% | -0.24 | 0.86 | +4.7% | -25.8% | 0.31 | 1.00 |
| 2023 | +20.2% | -7.5% | 1.95 | 0.69 | +23.3% | -6.6% | 2.08 | 0.72 | +33.3% | -9.1% | 2.08 | 1.00 | +33.3% | -9.1% | 2.08 | 1.00 | +30.2% | -9.1% | 2.00 | 0.99 | +33.3% | -9.1% | 2.08 | 1.00 |
| 2024 | +41.5% | -25.0% | 1.19 | 0.79 | +13.2% | -26.0% | 0.58 | 0.72 | +16.3% | -34.3% | 0.58 | 1.00 | -19.4% | -31.4% | -1.05 | 0.51 | -0.3% | -24.7% | 0.11 | 0.37 | -18.3% | -34.3% | -0.56 | 0.53 |

### Verdict

**FAIL / DO NOT ADOPT LEARNED-T** — Learned-T does NOT significantly beat the constant-exposure control on 2016–2024 sg0 (ΔSharpe = -0.002, 95% CI [-0.210, +0.182], raw two-sided p = 0.9863, one-sided p = 0.5007).

- **Raw primary p-value for L7 combined Holm family (`m = 3`):** two-sided `p = 0.9863` (one-sided `p = 0.5007`), `ΔSharpe = -0.0018`, stationary bootstrap mean block 20 (`B = 10,000`).
- **Logged artifacts:** `D:\quant\research_reframe\l7\t\results\module_t_summary.json`, `sg0_daily_2011_2024.parquet`, `exposures_2016_2024.parquet`, `c1_pos_v3_daily.parquet`, `i014_weekly_ic.parquet`, `i014_summary.csv`, `market_down_episodes.csv`, and `research_log\attempts.jsonl` (`trial_family="l7_t"`).
