# L7 NNOPT — Step 0 Data & Causality Audit (`STEP0.md`)

- **Date:** 2026-12-05 | **Hard boundary:** strictly `<= 2024-12-31` | **RSS:** `2.63 GiB` | **Elapsed:** `22.9s`.
- **Adopted `FC_START`:** **`2020-04-10`** (with verified `2019→2020` hfq continuity for `POS{120,250}`; panel-only without 2019 warm-up = `2020-11-16`; `BASE_74` floor set by 64-day minute filters `rv_*64` = `2020-04-10`).
- **Selection Span (Frozen):** **`2021-07-01 .. 2021-12-31`** (`FC_START + 6 months` is strictly before `2021-07-01` under BOTH `2020-04-10` and `2020-11-16`!).
- **Test Span (Candidate-Only, 2022–2024 spent):** **`2022-01-01 .. 2024-12-31`**.

## Step 0a: Feature Warm-Up & `2019 → 2020` hfq Continuity

### 1. hfq Adjustment Factor Continuity (`daily_ext_2011_2019.parquet` vs `panel.parquet`)
- Overlapping active symbols (`2019-12` → `2020-01`): **`3,748`**.
- Ratio `panel.factor / ext.hfq_factor` within `1 ± 1e-4`: **`3,748 / 3,748` (`100.00%`)**; exact `|diff| < 1e-6`: `3,702`.
- Ratio median = `1.000000`, p01 = `1.000000`, p99 = `1.000000`.
- Mismatches (`|ratio - 1| > 1e-4`): `0` symbols (of which `0` had missing `panel.factor == 1.0`, and `0` had `|adj_gap| > 11.5%`).
- **Conclusion:** hfq adjustment is continuous across `2019 → 2020` (`100.00%` exact match; any symbol with `|ratio - 1| > 1e-4` across the boundary is flagged `suspect_action` at its first 2020 day so POS remains native NaN across any mismatch). Seeding `POS{5,20,60,120,250}` from `daily_ext_2011_2019` eliminates the 2020 warm-up gap for `POS{120,250}` (coverage `>= 90%` from `2020-01-02`!), leaving 64-day minute filters (`rv_*64`) as the binding `FC_START = 2020-04-10`.

### 2. Slowest Features to Reach >= 90% Non-NaN Coverage (Panel-Only vs With 2019 POS Warm-Up)

| Feature | Group | First `>=90%` (Panel-Only) | First `>=90%` (With 2019 POS) | Cov `2020-07-01` | Cov `2021-01-04` | Cov `2022-01-04` |
|---|---|---|---|---:|---:|---:|
| `pos_range_250` | daily_pos | 2020-11-16 | 2020-01-02 | 0.0% | 90.5% | 90.6% |
| `pos_high_250` | daily_pos | 2020-11-16 | 2020-01-02 | 0.0% | 90.5% | 90.6% |
| `pos_ma_250` | daily_pos | 2020-11-16 | 2020-01-02 | 0.0% | 90.5% | 90.6% |
| `pos_range_120` | daily_pos | 2020-05-28 | 2020-01-02 | 97.3% | 94.6% | 95.9% |
| `pos_high_120` | daily_pos | 2020-05-28 | 2020-01-02 | 97.3% | 94.6% | 95.9% |
| `pos_ma_120` | daily_pos | 2020-05-28 | 2020-01-02 | 97.3% | 94.6% | 95.9% |
| `ret1_ema64` | daily_l3 | 2020-04-10 | 2020-04-10 | 98.0% | 97.0% | 97.2% |
| `ret1_diff64` | daily_l3 | 2020-04-10 | 2020-04-10 | 98.0% | 97.0% | 97.2% |
| `ret1_z64` | daily_l3 | 2020-04-10 | 2020-04-10 | 98.0% | 97.0% | 97.2% |
| `log_amount_ema64` | daily_l3 | 2020-04-09 | 2020-04-09 | 98.0% | 97.2% | 97.3% |
| `log_amount_diff64` | daily_l3 | 2020-04-09 | 2020-04-09 | 98.0% | 97.2% | 97.3% |
| `log_amount_z64` | daily_l3 | 2020-04-09 | 2020-04-09 | 98.0% | 97.2% | 97.3% |
| `rv_ema64` | intraday_l3 | 2020-04-09 | 2020-04-09 | 98.0% | 97.2% | 97.3% |
| `rv_diff64` | intraday_l3 | 2020-04-09 | 2020-04-09 | 98.0% | 97.2% | 97.3% |
| `rv_z64` | intraday_l3 | 2020-04-09 | 2020-04-09 | 98.0% | 97.2% | 97.3% |

## Step 0b: Feature Classification (`daily_ext` Reproducibility for N4 / L4-pre)

All **89 `C1_POS` features** (`BASE_74 + POS_15`) partition cleanly into **62 daily-only** and **27 intraday (minute-bar)** features:

- **Daily-Only (62 features — 100% reproducible from `daily_ext_2011_2019.parquet` OHLCV + amount + `hfq_factor`):**
  - Daily Classic (11): `ret1, ret5, ret20, vol5, vol20, range, intraday, overnight, amount_ratio, volume_ratio, close_location`
  - Daily Multi-Scale Filters (36): `{ret1, log_amount}_{ema, diff, z}{2, 4, 8, 16, 32, 64}`
  - Relative Position `POS_15` (15): `{pos_range, pos_high, pos_ma}_{5, 20, 60, 120, 250}`
- **Intraday / Minute-Bar Only (27 features — masked as `NaN` + missing-indicator in `2011–2019` for N4 pretraining; omitted in L4-pre 2011–2019 phase):**
  - Intraday Classic (9): `open30, close30, morning, afternoon, min_skew, down_share, pv_corr, open_volume_share, close_volume_share`
  - Intraday Realised-Vol Multi-Scale Filters (18): `rv_{ema, diff, z}{2, 4, 8, 16, 32, 64}`

## Step 0c: Label Boundary Confirmation (`label_end_date < t_k`)

- **`hold_resid5`:** `adj_open[t+6] / adj_open[t+1] - 1` minus daily cross-sectional mean (requiring 6 contiguous trading days and zero `suspect_action` in `t+1..t+6`). Verified against `panel.parquet`: median `|diff| = 8.35e-10`, max `|diff| = 1.12e-03`.
- **`label_end` offset in `panel.parquet`:** `label_end - day_id` is identically `[6]` trading days (`t+1` open entry → `t+6` open exit). Exact `label_end_date(d) = trading_dates[day_id(d) + 6]`.
- **`hold_resid10` (for N1 multi-task head when active):** `adj_open[t+11] / adj_open[t+1] - 1` minus daily cross-sectional mean, with exact `label_end_date_h10(d) = trading_dates[day_id(d) + 11]`.
- **Strict Training Cutoff Enforced in Code (`common/walkforward.py`):** A row from signal date `d` may train a model scored on `[t_k, t_{k+1})` **if and only if `label_end_date(d) < t_k`** (strict inequality — at `t_k` open, `t_k`'s own exit price at `t_k` open is only realised AT `t_k` open, so requiring `label_end_date(d) < t_k` guarantees every training label finished strictly on or before `t_k - 1` open, BEFORE `t_k` signals/orders are generated!). Verified by the poisoned-future unit test in `common/tests/test_walkforward.py`.

## Step 0d: No Future-Dependent Universe at Prediction Time

- **Prediction-time eligibility mask (`<= t` only):** `eligible(s, t) = (bars >= 200) & (amount > 0)` on `2020–2024` (and `(amount > 0) & is_tradable` on `2011–2019`), NEVER conditioned on `isfinite(hold_resid5)` or any future column.
- **Audit of difference on `2020–2024`:** Out of `5,746,106` quality stock-days, `1,902` (`0.033%`, excluding the final 6-day tail) have `NaN` `hold_resid5` (subsequent halt / delisting / corporate action). Including these rows in prediction-time cross-sectional rank-gauss & attention masks (and masking ONLY the training loss where `~isfinite(y)`) eliminates survivorship/future-halt leakage.

## Step 1 & 2 Verification: L1 Annual Reproduction & All-Names LGBM Profile

### 1. L1 Annual-Fold Reproduction Check vs Frozen `L0 (C1_POS)` (`2022–2024`)

| Model | `IC (all)` | `HAC6 t` | `IC (ex_open_limit)` | `HAC6 t (ex)` | `ΔIC_all vs L0` | Rank Corr vs `L0` | Fold Secs |
|---|---:|---:|---:|---:|---:|---:|---|
| **`L0`: Frozen `C1_POS` (legacy ref)** | `0.11217` | `11.93` | `0.11179` | `11.84` | `+0.00000` | `1.0000` | — |
| **`L1_annual_c1pos_sub1024`** | `0.11051` | `12.79` | `0.11019` | `12.71` | `-0.00166` | `0.9084` | `[3.52, 4.04, 4.9]` |
| **`L1_annual_all_names`** | `0.11441` | `13.14` | `0.11405` | `13.05` | `+0.00224` | `0.8707` | `[12.88, 21.77, 31.37]` |

### 2. All-Names LightGBM Fit-Time Profile (`t_k = 2024-12-02`, worst-case size, `n_jobs = 10`, `200` trees, `leaves = 63`)

| Window `W` | Train Rows | Slice Load (s) | Fit 200 Trees (s) | Total (s) | RSS (GiB) |
|---|---:|---:|---:|---:|---:|
| `3m` | 277,968 | 0.02 | 2.34 | **2.36** | 3.99 |
| `6m` | 619,413 | 0.04 | 4.83 | **4.87** | 4.10 |
| `12m` | 1,249,518 | 0.07 | 10.30 | **10.36** | 4.35 |
| `expanding` | 5,352,628 | 0.35 | 52.67 | **53.02** | 5.76 |

- **Projected L1 Stage Wall Time:** Selection (`24 × 6` refits) ≈ `44.5 min`, Monthly 8-window surface (`8 × 36`) ≈ `94.7 min`, Weekly 3-window surface (`3 × 150`) ≈ `104.2 min` → **Total ≈ `4.06 hours`**.
- **§6 6-Hour Compute Cap Status:** `NONE (well within 6.0h cap)`.
