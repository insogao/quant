# L6 Step 2c — A0-ACC Pre-Registration: Second-Derivative / Acceleration Indicators (`ACC`)

- **Date:** 2026-12-03 (written strictly before any A0-ACC model fits or evaluation)
- **Extends:** `D:\quant\research_reframe\l6\a0\A0_PREREG.md`, `D:\quant\research_reframe\l6\a0\REPORT.md`, `D:\quant\research_reframe\l6\a0_vol\A0VOL_PREREG.md`, and `D:\quant\research_reframe\l6\a0_vol\REPORT.md`
- **Scope:** CPU-only LightGBM ablations. No GPU training, no R1/R2 work.
- **Data access boundary:** Folds `2023`, `2024`, `2025` validating on calendar years `2022`, `2023`, `2024` (672 pooled validation days). Hard cutoff `date <= 2024-12-31`. Test years (`>= 2025-01-01`) and sealed holdout (`>= 2026-10-01`) are never read. No interpolation. Process RSS `<= 5.0 GiB`. Every fit is logged to `D:\quant\research_reframe\research_log\attempts.jsonl`. Existing files are never modified except appending to `attempts.jsonl`.

---

## 1. Research Questions

1. **Primary (Confirmatory — Acceleration / Second-Derivative Signal over `C1_POS`):**
   A0 confirmed that long-window price relative-position features (`POS{120, 250}`) add `+0.00484` (`Holm p = 0.0092`) over `POS{5, 20, 60}` and `+0.00700` (`C1_POS − C0`), while neither canonical long-window literature features (`LIT_LONG`: `-0.00058`, TOST `p = 0.0198`) nor long-window price-volume features (`VOLPOS`: `-0.00012`, TOST `p = 0.0001`) improved on `C1_POS`. Do daily second-derivative / acceleration indicators (`ACC`: MACD DIF/DEA/HIST, ΔHIST, HIST sign-change age, DIF inflection flags, and MA slope / slope-change for adjusted price and log turnover) add statistically and practically meaningful RankIC on top of `C1_POS`?
2. **Descriptive (Speed Decomposition — Standard vs Slow):**
   Within `ACC`, do standard-speed indicators (`MACD(12, 26, 9)` + `MA5/MA20`, `17` features) vs slow-speed indicators (`MACD(60, 130, 45)` + `MA60`, `14` features) differ in incremental RankIC over `C1_POS`? (Directly tests whether A0's long-window edge extends to slow-horizon acceleration or whether fast MACD is already saturated by L3.)
3. **Descriptive (Modality Decomposition — Price vs Log-Amount):**
   Within `ACC`, do price-only acceleration features (`ACC_PRICE`, `20` features) vs log-amount-only acceleration features (`ACC_AMT`, `11` features) differ in incremental RankIC over `C1_POS`?
4. **Descriptive (Daily-Only Baseline `D1 + ACC`):**
   Does adding `ACC` to the fair daily-only tabular baseline `D1` (`47` daily L3 + `15` POS = `62` features) improve daily-only RankIC (`D1_ACC − D1`) or narrow the minute-microstructure gap (`D1_ACC − C1_POS`)?

---

## 2. Audit of Existing Derivative / Acceleration-Like Features in L3 (`C0`) & `POS` (`C1_POS`)

Audited directly from `D:\quant\research_reframe\dataset.py` (`aggregate_minutes` lines 19–39, `add_features` lines 64–87, `add_filters` lines 89–97), `D:\quant\research_reframe\l5\e0\features.py` (`BASE_74`, line 19), and `D:\quant\research_reframe\l5\img\stage_a_pos.py` (`compute_pos_features_dense`, lines 71–123).

### 2.1 Existing L3 (`C0`, `BASE_74`) Features Already Encoding Derivatives or Acceleration

| Existing L3 Group | Features & Count | Exact Formula (`dataset.py`) | Derivative Order & Overlap with `ACC` |
|---|---:|---|---|
| **Return EMA Differences** (`ret1_diff*`) | `ret1_diff{2,4,8,16,32,64}` (**6**) | `EMA(ret1, span=n/2) - EMA(ret1, span=n)` (`dataset.py:94-96`, `adjust=False`, `min_samples=n`) | **2nd derivative (acceleration) of log-price.** Because `ret1` is already the 1st derivative of log-price, taking a fast-minus-slow EMA difference of `ret1` acts as a causal bandpass / 2nd-derivative filter over scales `2d..64d` — structurally overlapping standard-speed price `MACD(12,26,9)` `HIST` and `MA5/MA20/MA60` slope-change. |
| **Return Z-Scores** (`ret1_z*`) | `ret1_z{2,4,8,16,32,64}` (**6**) | `(ret1 - SMA_n(ret1)) / (std_n(ret1) + 1e-8)` (`dataset.py:93,96`) | **Volatility-normalized 2nd derivative of log-price.** Compares instantaneous daily velocity `ret1` against trailing `n`-day mean velocity, scaled by trailing return volatility — directly overlapping volatility-normalized price acceleration (`dhist`, `ma_acc`) up to 64d. |
| **Smoothed Returns** (`ret1_ema*`) | `ret1_ema{2,4,8,16,32,64}` (**6**) | `EMA(ret1, span=n)` (`dataset.py:94,96`) | **1st derivative (smoothed velocity) of log-price** over `2d..64d` — directly overlapping `MA5/MA20/MA60` slope and price MACD `DIF/close`, `DEA/close` at standard speed. |
| **Multi-Horizon Returns** | `ret1`, `ret5`, `ret20` (**3**) | Daily & 5d/20d compounded returns (`dataset.py:77,81`) | **1st derivative of log-price** over 1d, 5d, 20d; overlaps `MA5/MA20` slopes and standard `DIF/close`. |
| **Intraday Price Velocity** *(minute-only)* | `overnight`, `intraday`, `open30`, `close30`, `morning`, `afternoon` (**6**) | Sub-day open/close & 30m/half-day returns (`dataset.py:28-31,77-78`) | **Sub-daily 1st derivatives** (`overnight`/`intraday` are daily-computable; other 4 excluded from `D1`). |
| **Log-Amount EMA Differences** (`log_amount_diff*`) | `log_amount_diff{2,4,8,16,32,64}` (**6**) | `EMA(log1p(amount), span=n/2) - EMA(log1p(amount), span=n)` (`dataset.py:79,94-96`) | **1st derivative / MACD-DIF-like bandpass of `log_amount`** over `2d..64d`. Directly captures fast-minus-slow turnover trend (`DIF` equivalent), though not the signal-line residual (`HIST = DIF - DEA`) or 2nd derivative (`MA` slope-change). |
| **Log-Amount Z-Scores & Ratios** | `log_amount_z{2..64}` (**6**), `amount_ratio` (**1**), `volume_ratio` (**1**) | `(log_amount - SMA_n) / (std_n + 1e-8)`; `amount / SMA_20(amount) - 1` (`dataset.py:82-83,93,96`) | **1st-order turnover deviation / velocity** relative to trailing `2d..64d` baseline. |
| **Realized-Vol EMA Differences & Z-Scores** *(minute-only)* | `rv_diff{2..64}` (**6**), `rv_z{2..64}` (**6**) | `EMA(rv, span=n/2) - EMA(rv, span=n)` and `(rv - SMA_n(rv)) / (std_n(rv) + 1e-8)` (`dataset.py:32,93-96`) | **1st-order bandpass / rate-of-change of intraday realized volatility** over `2d..64d` (excluded from `D1`; no volatility-acceleration features are added in `ACC`). |
| **POS MA Distance** *(in `C1_POS`)* | `pos_ma_{5,20,60,120,250}` (**5**) | `adj_close / MA_w - 1` (`stage_a_pos.py:117`) | **Level deviation from SMA** across 5d–250d (equivalent to a 1-day vs `w`-day moving-average spread, overlapping MACD `DIF/close` at both standard and slow horizons). |

### 2.2 Non-Overlapping Information Tested by Block `ACC`

Despite the substantial overlap at short-to-medium horizons (`<= 64d`) noted above, Block `ACC` introduces four concrete elements not present in `C0` or `C1_POS`:
1. **Slow-horizon acceleration (`MACD(60, 130, 45)`):** `C0`'s `ret1_diff*` and `log_amount_diff*` cap at `span = 64` (fast=32, slow=64). Slow MACD spans `130 + 45 = 175` trading days, probing the same multi-quarter horizon where `POS{120, 250}` delivered A0's gain.
2. **True signal-line residual (`HIST = DIF - DEA`), 3rd-order histogram changes (`ΔHIST` over 1d & 3d), and discrete regime/inflection features:** Neither `C0` nor `C1_POS` contains signal-line-smoothed EMA spreads (`DEA`, `HIST`), short-lag changes in `HIST` (`ΔHIST_1`, `ΔHIST_3`), regime-duration counters (`days_since_last_HIST_sign_change`), or discrete turning-point flags (`DIF slope sign-change`).
3. **Explicit multi-week SMA slope & curvature (`MA5/MA20/MA60`) free of single-day window-edge echo:** Step-matched differences (`h = 1, 5, 15` for `w = 5, 20, 60`) directly measure smooth 1st and 2nd derivatives of price MAs, and 2nd derivatives of `log(amount)` MAs (absent from `C0`'s 1st-order `log_amount_diff*`).
4. **Strict `DensePanel` validity hygiene:** `dataset.py`'s `add_filters` runs Polars `ewm_mean` over observed rows without enforcing calendar-day `< 80%` valid-day density or `suspect_action` window masking, whereas `ACC` enforces strict `< 80%` valid-day and zero-`suspect_action` masks with native `NaN` and zero interpolation.

---

## 3. `ACC` Feature Block Specification (31 Causal Daily Features)

All `ACC` features are computed strictly causally on `DensePanel` (`data <= t`, zero interpolation, native `NaN` when invalid) using backward-adjusted daily close `adj_close = raw_close * hfq_factor` and split-invariant RMB turnover `amount` (成交额). Raw share `volume` is never used.

### 3.1 Shared Causal Building Blocks & Validity Masks

Let `valid[s, u]` be `DensePanel.valid & isfinite(adj_close) & (adj_close > 0) & isfinite(amount) & (amount > 0)` and `suspect[s, u]` be `DensePanel.suspect`. Let `log_amt[s, u] = ln(amount[s, u])` on `valid` days.

1. **Causal Event-Time EMA (Zero Interpolation):**
   For any series `X` (either `adj_close` or `log_amt`) and span `m >= 1` (`alpha = 2 / (m + 1)`):
   - Initialized at the symbol's first valid day `u_0` with `EMA[s, u_0] = X[s, u_0]`.
   - On every subsequent valid day `u`: `EMA[s, u] = alpha * X[s, u] + (1 - alpha) * EMA_prev`.
   - On invalid/halted days (`~valid[s, u]`): no synthetic value is interpolated; the running state is carried without update, and any output at `u` is `NaN`.
   - For speed `(fast, slow, sig) ∈ {(12, 26, 9), (60, 130, 45)}`:
     - `DIF[s, u] = EMA_fast[s, u] - EMA_slow[s, u]` on valid days.
     - `DEA[s, u] = EMA_sig(DIF)[s, u]` (causal EMA of `DIF` over valid days, initialized at `DIF[s, u_0] = 0`).
     - `HIST[s, u] = DIF[s, u] - DEA[s, u]`.
   - **MACD validity mask `macd_ok(W_macd)`** with `W_macd = slow + sig` (`35` for standard `(12, 26, 9)`, `175` for slow `(60, 130, 45)`):
     `valid[s, t] == True`, count of `valid` days in `[t - W_macd + 1, t]` is `>= ceil(0.80 * W_macd)` (`28` for std, `140` for slow), and count of `suspect` days in `[t - W_macd + 1, t]` is `== 0`.
2. **Causal Trailing Volatility Normalizers (`sigma_20`, `sigma_60`, `sigma_amt_20`, `sigma_amt_60`):**
   - Between consecutive valid days `prev(u) < u`:
     - `r_u = adj_close[s, u] / adj_close[s, prev(u)] - 1`
     - `Δlog_amt_u = ln(amount[s, u]) - ln(amount[s, prev(u)])`
     - `ret_valid[s, u]` is `True` iff `valid[s, u]`, `prev(u) >= 0`, and both prices/amounts are positive finite.
   - For `v ∈ {20, 60}`, `sigma_{v}[s, t]` and `sigma_amt_{v}[s, t]` are the causal sample standard deviations (`ddof = 1`) of `r_u` and `Δlog_amt_u` over `ret_valid` days in `[t - v + 1, t]`, valid iff `valid[s, t]`, count of `ret_valid` days in `[t - v + 1, t]` is `>= ceil(0.80 * v)` (`16` for `v = 20`, `48` for `v = 60`), zero `suspect` days in `[t - v + 1, t]`, and `sigma > 1e-5` (guarding against `float32` quantization noise on constant-return / limit-locked streaks; else `NaN`).
   - Standard-speed / `{5, 20}` features normalize by `v = 20`; slow-speed / `{60}` features normalize by `v = 60`.
3. **Causal Simple Moving Averages (`MA_w` for `w ∈ {5, 20, 60}`):**
   - Mean of `adj_close` (or `log_amt`) over valid days in `[t - w + 1, t]`, valid iff `valid[s, t]`, count of `valid` days in `[t - w + 1, t]` is `>= ceil(0.80 * w)` (`4`, `16`, `48`), and zero `suspect` days in `[t - w + 1, t]`.
   - Step sizes matched to MA window to avoid single-day window-edge echo in 2nd derivatives: `(w, h, v) ∈ {(5, 1, 20), (20, 5, 20), (60, 15, 60)}`.
4. **Exact Trading-Day Lags (No Interpolation):**
   - Any lagged difference at lag `k` (`t - k`) requires the underlying quantity to be valid at both `t` and `t - k` (so days immediately following a halt/missing bar yield native `NaN` rather than interpolating across the gap) and zero `suspect` days across the combined lookback span.

### 3.2 Feature Table (31 Features = 20 Price + 11 Log-Amount = 17 Standard + 14 Slow)

#### A. Price MACD Features (7 × 2 speeds = 14 features; `std=(12,26,9), v=20, cap=60`; `slow=(60,130,45), v=60, cap=250`)

| # | Name (`s ∈ {std, slow}`) | Exact Causal Formula (at trading day `t`) | Valid-Day & Edge Rule (`-> NaN` if violated) | Partition |
|---:|---|---|---|---|
| 1–2 | `acc_p_macd_dif_{s}` | `DIF[t] / adj_close[t]` | `macd_ok(W_macd)` at `t` | Price, `{s}` |
| 3–4 | `acc_p_macd_dea_{s}` | `DEA[t] / adj_close[t]` | `macd_ok(W_macd)` at `t` | Price, `{s}` |
| 5–6 | `acc_p_macd_hist_{s}` | `hist_rel[t] = HIST[t] / adj_close[t]` | `macd_ok(W_macd)` at `t` | Price, `{s}` |
| 7–8 | `acc_p_macd_dhist1_{s}` | `(hist_rel[t] - hist_rel[t - 1]) / sigma_{v}[t]` | `macd_ok` at `t` and `t - 1`, `sigma_{v}[t]` valid, 0 suspect in `[t - W_macd, t]` | Price, `{s}` |
| 9–10 | `acc_p_macd_dhist3_{s}` | `(hist_rel[t] - hist_rel[t - 3]) / sigma_{v}[t]` | `macd_ok` at `t` and `t - 3`, `sigma_{v}[t]` valid, 0 suspect in `[t - W_macd - 2, t]` | Price, `{s}` |
| 11–12 | `acc_p_macd_hist_age_{s}` | `min(days_since_last_HIST_sign_change, cap) / cap`, where sign uses `hist_rel > +1e-12` (`+1`) vs `< -1e-12` (`-1`), resetting to `0` on sign flip and incrementing by 1 per trading day | `macd_ok(W_macd)` at `t` and at least one non-zero `hist_rel` observed `<= t` | Price, `{s}` |
| 13–14 | `acc_p_macd_dif_turn_{s}` | Let `ds[u] = (DIF[u] - DIF[u - 1]) / adj_close[u]`. `+1.0` if `ds[t] > 1e-12` & `ds[t - 1] <= 1e-12`; `-1.0` if `ds[t] < -1e-12` & `ds[t - 1] >= -1e-12`; else `0.0` | `macd_ok` at `t`, `t - 1`, `t - 2`; 0 suspect in `[t - W_macd - 1, t]` | Price, `{s}` |

#### B. Price MA Slope (1st Derivative) & Slope-Change (2nd Derivative) Features (6 features; `(w,h,v) ∈ {(5,1,20), (20,5,20), (60,15,60)}`)

| # | Name | Exact Causal Formula (at trading day `t`) | Valid-Day & Edge Rule (`-> NaN` if violated) | Partition |
|---:|---|---|---|---|
| 15–17 | `acc_p_ma_slope_{5,20,60}` | `((MA_w[t] / MA_w[t - h] - 1.0) / h) / sigma_{v}[t]` | `MA_w` valid at `t` and `t - h`, `sigma_{v}[t]` valid, 0 suspect in `[t - w - h + 1, t]` | Price, `std` (`5,20`) / `slow` (`60`) |
| 18–20 | `acc_p_ma_acc_{5,20,60}` | `(((MA_w[t] / MA_w[t - h] - 1.0) - (MA_w[t - h] / MA_w[t - 2h] - 1.0)) / h) / sigma_{v}[t]` | `MA_w` valid at `t`, `t - h`, `t - 2h`; `sigma_{v}[t]` valid; 0 suspect in `[t - w - 2h + 1, t]` | Price, `std` (`5,20`) / `slow` (`60`) |

*(Note: `(MA_w[t]/MA_w[t-h] - 1) - (MA_w[t-h]/MA_w[t-2h] - 1)` is exact zero on any constant-return exponential price path, strictly invariant to multiplicative price/factor rescaling, and free of denominator drift between `t - h` and `t`.)*

#### C. Log-Amount MACD HIST & MA Slope-Change Features (8 + 3 = 11 features)

| # | Name | Exact Causal Formula (at trading day `t`, on `log_amt = ln(amount)`) | Valid-Day & Edge Rule (`-> NaN` if violated) | Partition |
|---:|---|---|---|---|
| 21–22 | `acc_a_macd_hist_{std,slow}` | `HIST_a[t] = DIF_a[t] - DEA_a[t]` on `log_amt` | `macd_ok(W_macd)` at `t` | Amount, `{s}` |
| 23–24 | `acc_a_macd_dhist1_{std,slow}` | `(HIST_a[t] - HIST_a[t - 1]) / sigma_amt_{v}[t]` | `macd_ok` at `t` and `t - 1`, `sigma_amt_{v}[t]` valid, 0 suspect in `[t - W_macd, t]` | Amount, `{s}` |
| 25–26 | `acc_a_macd_dhist3_{std,slow}` | `(HIST_a[t] - HIST_a[t - 3]) / sigma_amt_{v}[t]` | `macd_ok` at `t` and `t - 3`, `sigma_amt_{v}[t]` valid, 0 suspect in `[t - W_macd - 2, t]` | Amount, `{s}` |
| 27–28 | `acc_a_macd_hist_age_{std,slow}` | `min(days_since_last_HIST_a_sign_change, cap) / cap` (`±1e-12` threshold; `cap=60` std, `250` slow) | `macd_ok(W_macd)` at `t` and at least one non-zero `HIST_a` observed `<= t` | Amount, `{s}` |
| 29–31 | `acc_a_ma_acc_{5,20,60}` | `((MA_w(log_amt)[t] - 2*MA_w(log_amt)[t - h] + MA_w(log_amt)[t - 2h]) / h) / sigma_amt_{v}[t]` | `MA_w(log_amt)` valid at `t`, `t - h`, `t - 2h`; `sigma_amt_{v}[t]` valid; 0 suspect in `[t - w - 2h + 1, t]` | Amount, `std` (`5,20`) / `slow` (`60`) |

All 31 features are strictly scale-invariant to multiplying `adj_close` by any constant `c_p > 0` and multiplying `amount` by any constant `c_a > 0`.

---

## 4. Frozen Training & Evaluation Protocol

Identical to `A0_PREREG.md` §2, `A0VOL_PREREG.md` §3, and `l5/img/stage_a_pos.py`:

- **Folds:** `2023` (train 2020–2021, val 2022), `2024` (train 2020–2022, val 2023), `2025` (train 2020–2023, val 2024). Total pooled validation days: `224 × 3 = 672`.
- **Training sample & purging:** Exact C0 split (`build_fold_split`: `day_id % 2 == 0`, deterministic hash cap `1024` stocks/day, `bars >= 200 & amount > 0 & isfinite(hold_resid5)`, purged + `6`-day embargo).
- **Target:** Cross-sectional rank `cross_rank(hold_resid5)` in `[-0.5, +0.5]` for LightGBM training (`objective="regression"`, `eval_metric="l2"`); daily Spearman RankIC evaluated against raw `hold_resid5`.
- **LightGBM hyperparameters (frozen, identical to C0, Stage A, A0, and A0-VOL):**
  - 4-point grid: `num_leaves ∈ {15, 63} × min_child_samples ∈ {200, 2000}`.
  - Fixed: `n_estimators=300`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=10.0`, `random_state=20261128`, `device_type="cpu"`, `deterministic=True`, `force_col_wise=True`, `n_jobs=6`.
  - Early stopping: `patience=30` on validation fold `l2`; grid point selected by `validation_rankic_all`.
- **Missing-value handling:**
  - Included L3 features receive C0's exact training-period median imputation (`ranking_v2.impute`).
  - All `POS` and `ACC` extra features leave `NaN` native to LightGBM (never median-imputed, never interpolated).
- **Statistical inference:**
  - Measures: `ex_open_limit` and `all` (aligned to `l5/e0/results/predictions/fold{f}_valid_ref.parquet`).
  - Paired test: daily paired Newey-West HAC (`lags=6`, Bartlett kernel, via `l5/e0/stats.py`).
  - Equivalence test: TOST with pre-registered bound `Δ_eq = 0.004` (`α = 0.05`, 90% CI inside `(-0.004, +0.004)`).
- **Reused frozen reference baselines (exact key alignment verified):**
  - `C0`: `l5/e0/results/predictions/fold{2023,2024,2025}_C0.parquet` (`P = 74`).
  - `C1_POS`: `l5/img/results/predictions/fold{2023,2024,2025}_POS.parquet` (`P = 89`).
  - `D0_DAILY_L3`: `l6/a0/results/predictions/fold{2023,2024,2025}_D0_DAILY_L3.parquet` (`P = 47`).
  - `D1`: `l6/a0/results/predictions/fold{2023,2024,2025}_D1.parquet` (`P = 62`).

---

## 5. Primary Confirmatory Family (Holm `m = 2`)

| Test # | Comparison | Measure | Inference |
|---:|---|---|---|
| 1 | `(C1_POS + ACC) − C1_POS` | `ex_open_limit` | Daily paired HAC6, Holm `m = 2`, TOST `±0.004` |
| 2 | `(C1_POS + ACC) − C1_POS` | `all` | Daily paired HAC6, Holm `m = 2`, TOST `±0.004` |

### Pre-Registered Decision Rule

- **Significant acceleration gain:** Holm-adjusted `p < 0.05` AND `Δ > 0` AND NOT TOST-equivalent (`tost_p >= 0.05`) on `ex_open_limit` (and consistent on `all`).
- **Equivalent / no practical gain:** TOST equivalence established (`tost_p < 0.05`, 90% CI inside `(-0.004, +0.004)`) OR point estimate `Δ <= 0`.
- **Inconclusive:** Neither Holm `p < 0.05` nor TOST `p < 0.05` with `Δ > 0` — report exact 90% CI, per-fold consistency, speed/modality decompositions, and feature gain shares.

Note: As documented in `A0_PREREG.md` §3 and `A0VOL_PREREG.md` §4, the 672 validation days (2022–2024) are a shared development panel across L5/L6 stages; Holm p-values here govern internal feature/architecture selection, not final out-of-sample significance.

---

## 6. Descriptive Arms (Outside Primary Holm Family)

All descriptive comparisons report unadjusted paired HAC6 `Δ`, `SE`, `t`, `p_two_sided`, TOST `p`, 90% CI, and per-fold values.

| Arm | Features | Count (`P`) | Role |
|---|---|---:|---|
| `C1_POS` (reused) | `BASE_74 + POS{5,20,60,120,250}` | 89 | Primary control |
| `C1_POS_ACC` | `C1_POS + ACC` (all 31 features) | 120 | Primary treatment |
| `C1_POS_ACC_STD` | `C1_POS + ACC_STD` (17 std-speed price + amt features) | 106 | Descriptive (standard-speed only) |
| `C1_POS_ACC_SLOW` | `C1_POS + ACC_SLOW` (14 slow-speed price + amt features) | 103 | Descriptive (slow-speed only) |
| `C1_POS_ACC_PRICE` | `C1_POS + ACC_PRICE` (20 price-only features) | 109 | Descriptive (price-only) |
| `C1_POS_ACC_AMT` | `C1_POS + ACC_AMT` (11 log-amount-only features) | 100 | Descriptive (amount-only) |
| `D1` (reused) | `DAILY_L3_47 + POS{5,20,60,120,250}` | 62 | Daily-only control |
| `D1_ACC` | `DAILY_L3_47 + POS{5..250} + ACC` (all 31 features) | 93 | Descriptive (daily-only + ACC) |

Descriptive pairwise comparisons reported:
- `C1_POS_ACC_STD − C1_POS`, `C1_POS_ACC_SLOW − C1_POS`, `C1_POS_ACC_SLOW − C1_POS_ACC_STD` (speed split)
- `C1_POS_ACC_PRICE − C1_POS`, `C1_POS_ACC_AMT − C1_POS`, `C1_POS_ACC_PRICE − C1_POS_ACC_AMT` (modality split)
- `C1_POS_ACC − C0` (total gain over C0)
- `D1_ACC − D1`, `D1_ACC − D0_DAILY_L3`, `D1_ACC − C0`, `D1_ACC − C1_POS`, `D1_ACC − C1_POS_ACC` (daily-only & minute gap)

---

## 7. Verified References

- Appel, G. (2005). *Technical Analysis: Power Tools for Active Investors* (MACD definition). FT Press.
- Brock, W., Lakonishok, J., & LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. *Journal of Finance*, 47(5), 1731–1764.
- Lo, A. W., Mamaysky, H., & Wang, J. (2000). Foundations of technical analysis: Computational algorithms, statistical inference, and empirical implementation. *Journal of Finance*, 55(4), 1705–1765.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.

---

## 8. Outputs & Logging

- Runner & unit tests: `D:\quant\research_reframe\l6\a0_acc\run_a0_acc.py`, `D:\quant\research_reframe\l6\a0_acc\test_a0_acc_features.py`
- Predictions & summary: `D:\quant\research_reframe\l6\a0_acc\results\`
- Attempt log: every LightGBM trial (`started`, `completed`, `selected`, `failed`) appended to `D:\quant\research_reframe\research_log\attempts.jsonl` with `trial_family="l6_a0_acc"`, `test_access=False`, `holdout_access=False`.
- Report: `D:\quant\research_reframe\l6\a0_acc\REPORT.md`.
