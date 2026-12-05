# L6 Step 2 — A0 Pre-Registration: POS Window Ablation, Literature Long-Window Features, and Daily Baseline D1

- **Date:** 2026-12-03 (written strictly before any A0 model fits or evaluation)
- **Binding specification:** `D:\quant\research_reframe\l5_design\L6_SYNTHESIS_v1.0.md` (§1 Rulings 1 & 11; §2 Execution Step 2)
- **Independent reviews incorporated:** `L6_REVIEW_opus.md` (§1.2, §6 item 8), `L6_REVIEW_gemini.md` (§1.2, §1.3)
- **Scope:** CPU-only LightGBM ablations. No GPU training, no R1/R2 work.
- **Data access boundary:** Folds `2023`, `2024`, `2025` validating on calendar years `2022`, `2023`, `2024` (672 pooled validation days). Hard cutoff `date <= 2024-12-31`. Test years (`>= 2025-01-01`) and sealed holdout (`>= 2026-10-01`) are never read. No interpolation. Process RSS `<= 5.0 GiB`. Every fit is logged to `D:\quant\research_reframe\research_log\attempts.jsonl`.

---

## 1. Research Questions

1. **Primary (Confirmatory — Long-Window Premise Check):** Does adding the long-window POS block `{120, 250}` (6 features) on top of `C0 + POS{5, 20, 60}` (83 features) produce a statistically and practically meaningful IC gain?
   - **Why this matters for L6:** If `{120, 250}` adds nothing over `{5, 20, 60}`, the 250-day input horizon for R1 is empirically unjustified and R1 shrinks to 60 days (`L6_SYNTHESIS_v1.0.md` §1 Ruling 11).
2. **Descriptive (Window Decomposition):** How do individual POS window blocks — `{5, 20}`, `{60}`, `{5, 20, 60}`, `{120, 250}`, `{5, 20, 60, 120, 250}` — each perform when added to `C0`?
3. **Descriptive (Literature Long-Window Features):** How do canonical daily long-window finance features (`LIT_LONG`: 12-1 / 6-1 momentum, 52-week high/low distance & recency, extreme daily returns MAX/MIN, long-window volatility, long-window Amihud illiquidity) perform when added to `C0` and when stacked on top of `C1_POS`?
4. **Descriptive (Fair Daily-Only Baseline `D1`):** What is the validation IC of `D1 = LightGBM(daily-computable L3 features + POS{5,20,60,120,250})`, which removes all minute-derived L3 features so future daily-only sequence models (R1) have an information-matched tabular baseline? Also report `D0 = LightGBM(daily-computable L3 features)` to quantify the exact minute-microstructure gap (`C0 - D0` and `C1_POS - D1`).

---

## 2. Frozen Training & Evaluation Protocol

All A0 models reuse the exact machinery of `D:\quant\research_reframe\l5\img\stage_a_pos.py`:

- **Folds:** `2023` (train 2020–2021, val 2022), `2024` (train 2020–2022, val 2023), `2025` (train 2020–2023, val 2024). Total pooled validation days: `224 × 3 = 672`.
- **Training sample & purging:** Exact C0 split (`build_fold_split`: `day_id % 2 == 0`, deterministic hash cap `1024` stocks/day, `bars >= 200 & amount > 0 & isfinite(hold_resid5)`, purged + `6`-day embargo).
- **Target:** Cross-sectional rank `cross_rank(hold_resid5)` in `[-0.5, +0.5]` for LightGBM training (`objective="regression"`, `eval_metric="l2"`); daily Spearman RankIC evaluated against raw `hold_resid5`.
- **LightGBM hyperparameters (frozen, identical to C0 & Stage A):**
  - 4-point grid: `num_leaves ∈ {15, 63} × min_child_samples ∈ {200, 2000}`.
  - Fixed: `n_estimators=300`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=10.0`, `random_state=20261128`, `device_type="cpu"`, `deterministic=True`, `force_col_wise=True`, `n_jobs=6`.
  - Early stopping: `patience=30` on validation fold `l2`; grid point selected by `validation_rankic_all`.
- **Missing-value handling:**
  - Included L3 features receive C0's exact training-period median imputation (`ranking_v2.impute`).
  - All POS and literature extra features leave `NaN` native to LightGBM (never median-imputed, never interpolated).
- **Statistical inference:**
  - Measures: `ex_open_limit` and `all` (aligned to `l5/e0/results/predictions/fold{f}_valid_ref.parquet`).
  - Paired test: daily paired Newey-West HAC (`lags=6`, Bartlett kernel, via `l5/e0/stats.py`).
  - Equivalence test: TOST with pre-registered bound `Δ_eq = 0.004` (`α = 0.05`, 90% CI inside `(-0.004, +0.004)`).
- **Reference baselines reused (exact key alignment verified):**
  - `C0`: `l5/e0/results/predictions/fold{2023,2024,2025}_C0.parquet` (74 L3 features).
  - `C1_POS` (`C0 + POS{5,20,60,120,250}`): `l5/img/results/predictions/fold{2023,2024,2025}_POS.parquet` (89 features).

---

## 3. Primary Confirmatory Family (Holm `m = 2`)

| Test # | Comparison | Measure | Inference |
|---:|---|---|---|
| 1 | `(C0 + POS{5,20,60,120,250}) − (C0 + POS{5,20,60})` | `ex_open_limit` | Daily paired HAC6, Holm `m = 2`, TOST `±0.004` |
| 2 | `(C0 + POS{5,20,60,120,250}) − (C0 + POS{5,20,60})` | `all` | Daily paired HAC6, Holm `m = 2`, TOST `±0.004` |

### Pre-Registered Decision Rule (for R1 Horizon Selection)

- **Support 250-day horizon:** Holm-adjusted `p < 0.05` AND `Δ > 0` AND NOT TOST-equivalent (`tost_p >= 0.05`) on the primary `ex_open_limit` measure (and consistent on `all`).
- **Shrink R1 to 60-day horizon:** TOST equivalence established (`tost_p < 0.05`, i.e., `|Δ| < 0.004` at 90% CI) OR point estimate `Δ <= 0` (no positive marginal contribution from `{120, 250}`).
- **Inconclusive:** Neither Holm `p < 0.05` nor TOST `p < 0.05` with `Δ > 0` — report exact 90% CI, per-fold sign consistency, and gain share of `{120, 250}` for architect review before committing GPU compute.

Note: As noted in both L6 reviews, 2022–2024 (672 days) has been reused across prior L5 stages; Holm p-values here govern internal design selection (250d vs 60d), not final out-of-sample significance.

---

## 4. Descriptive Arms (Outside Primary Holm Family)

All descriptive comparisons report unadjusted paired HAC6 `Δ`, `SE`, `t`, `p_two_sided`, TOST `p`, 90% CI, and per-fold values.

### 4.1 POS Window Ablation Arms
All POS features use `compute_pos_features_dense` (`stage_a_pos.py`): for each window `w`, `pos_range_w = (close - min_low_w) / (max_high_w - min_low_w)`, `pos_high_w = close / max_high_w - 1`, `pos_ma_w = close / MA_w - 1`, strictly causal (`<= t`), requiring `valid[t]`, `>= ceil(0.80 * w)` valid days in `[t - w + 1, t]`, and zero `suspect_action` in window.

| Arm | Features | Count (`P`) | Role |
|---|---|---:|---|
| `C0` | `BASE_74` (reused) | 74 | Reference baseline |
| `C0_POS_5_20` | `BASE_74 + POS{5, 20}` | 80 | Descriptive (short-window POS) |
| `C0_POS_60` | `BASE_74 + POS{60}` | 77 | Descriptive (medium-window POS only) |
| `C0_POS_5_20_60` | `BASE_74 + POS{5, 20, 60}` | 83 | Primary control & descriptive |
| `C0_POS_120_250` | `BASE_74 + POS{120, 250}` | 80 | Descriptive (long-window POS only) |
| `C1_POS` | `BASE_74 + POS{5, 20, 60, 120, 250}` (reused) | 89 | Primary treatment & reference |

### 4.2 Literature Long-Window Daily Features (`LIT_LONG`)

Computed strictly causally on `DensePanel` (`<= t`, backward-adjusted OHLC + split-invariant `amount`), requiring `valid[t]`, zero `suspect_action` over the full lookback span, and `>= 80%` valid days in the target sub-window (no interpolation; invalid rows left as native `NaN`):

| # | Feature | Exact Causal Formula (at trading day `t`) | Valid-Day Rule | Literature Basis |
|---:|---|---|---|---|
| 1 | `mom_12_1` | `adj_close[u_end] / adj_close[u_start] - 1`, where `u_start`, `u_end` are first & last valid days in `[t-251, t-21]` | `>= ceil(0.8*231)=185` valid days in `[t-251, t-21]`, 0 suspect in `[t-251, t]` | Jegadeesh & Titman (1993), *JF* 48(1) — 12-1m momentum skipping most recent month |
| 2 | `mom_6_1` | `adj_close[u_end] / adj_close[u_start] - 1` over `[t-125, t-21]` | `>= ceil(0.8*105)=84` valid days in `[t-125, t-21]`, 0 suspect in `[t-125, t]` | Jegadeesh & Titman (1993), *JF* 48(1) — 6-1m momentum |
| 3 | `dist_52w_high` | `adj_close[t] / max_{u ∈ [t-249, t]} adj_high[u] - 1` (identical to `pos_high_250`) | `>= 200` valid days in `[t-249, t]` | George & Hwang (2004), *JF* 59(5) — 52-week high distance |
| 4 | `dist_52w_low` | `adj_close[t] / min_{u ∈ [t-249, t]} adj_low[u] - 1` | `>= 200` valid days in `[t-249, t]` | 52-week low counterpart to George & Hwang (2004) |
| 5 | `days_since_52w_high` | `(t - argmax_{u ∈ [t-249, t]} adj_high[u]) / 250.0` (most recent tie-break) | `>= 200` valid days in `[t-249, t]` | Recency of 52-week high (descriptive structural feature) |
| 6 | `max1_21` | `max_{u ∈ [t-20, t]} r_u`, where `r_u = adj_close[u] / adj_close[u_prev_valid] - 1` | `>= ceil(0.8*21)=17` valid return days in `[t-20, t]` | Bali, Cakici & Whitelaw (2011), *JFE* 99(2) — MAX(1) |
| 7 | `max5_21` | Mean of top-5 daily returns `r_u` in `[t-20, t]` | `>= 17` valid return days in `[t-20, t]` | Bali, Cakici & Whitelaw (2011), *JFE* 99(2) — MAX(5) |
| 8 | `min1_21` | `min_{u ∈ [t-20, t]} r_u` in `[t-20, t]` | `>= 17` valid return days in `[t-20, t]` | Bali, Cakici & Whitelaw (2011), *JFE* 99(2) — negative MIN(1) |
| 9 | `vol_60` | Sample std of daily returns `r_u` in `[t-59, t]` | `>= 48` valid return days in `[t-59, t]` | Long-window daily return volatility (extends L3 `vol5`/`vol20`) |
| 10 | `vol_120` | Sample std of daily returns `r_u` in `[t-119, t]` | `>= 96` valid return days in `[t-119, t]` | Long-window daily return volatility |
| 11 | `vol_250` | Sample std of daily returns `r_u` in `[t-249, t]` | `>= 200` valid return days in `[t-249, t]` | Long-window daily return volatility |
| 12 | `amihud_60` | `log1p(mean_{u ∈ [t-59, t]}(|r_u| / (amount_u / 1e6)))` | `>= 48` valid return days with `amount > 0` | Amihud (2002), *JFM* 5(1) — illiquidity ratio (60d window) |
| 13 | `amihud_250` | `log1p(mean_{u ∈ [t-249, t]}(|r_u| / (amount_u / 1e6)))` | `>= 200` valid return days with `amount > 0` | Amihud (2002), *JFM* 5(1) — illiquidity ratio (250d window) |

Two descriptive literature arms are evaluated:
- `C0_LIT`: `BASE_74 + LIT_LONG` (74 + 13 = 87 features) — compares canonical long-window literature features directly against `C0` and `C1_POS`.
- `C1_POS_LIT`: `C1_POS + (LIT_LONG \ {dist_52w_high})` (89 + 12 = 101 features) — tests whether literature long-window features add incremental signal on top of `C1_POS` (removing `dist_52w_high` to avoid duplicating `pos_high_250`).

---

## 5. Daily-Computable L3 Feature Audit & Baseline `D1`

Audited directly from `D:\quant\research_reframe\dataset.py` (`aggregate_minutes` lines 19–39, `add_features` lines 64–87, `add_filters` lines 89–97) and `D:\quant\research_reframe\l5\e0\features.py` (`BASE_74 = CLASSIC + FILTERS`, 74 features total).

### 5.1 Daily-Computable L3 Features (47 of 74)

Computable purely from daily OHLCV, daily `amount`, and backward adjustment factors (`hfq_factor`) with zero minute bars:

- **`CLASSIC` daily-computable subset (11 features):**
  1. `ret1`: `close / prev_close * factor_ratio - 1` (`dataset.py:77`)
  2. `ret5`: 5-day rolling log-return compound of `ret1` (`dataset.py:81`)
  3. `ret20`: 20-day rolling log-return compound of `ret1` (`dataset.py:81`)
  4. `vol5`: 5-day rolling std of `ret1` (`dataset.py:81`)
  5. `vol20`: 20-day rolling std of `ret1` (`dataset.py:81`)
  6. `range`: `high / low - 1` (`dataset.py:78`)
  7. `intraday`: `close / open - 1` (`dataset.py:78`)
  8. `overnight`: `open / prev_close * factor_ratio - 1` (`dataset.py:77`)
  9. `amount_ratio`: `amount / rolling_mean_20(amount) - 1` (`dataset.py:82-83`)
  10. `volume_ratio`: `volume / rolling_mean_20(volume) - 1` (`dataset.py:82-83`; computable from daily OHLCV, though split-sensitive on unadjusted raw volume — retained here because it is part of L3's daily OHLCV/amount subset)
  11. `close_location`: `(close - low) / (high - low)` (`dataset.py:79`)
- **`FILTERS` daily-computable subset (36 features):**
  - `ret1_{ema,diff,z}{2,4,8,16,32,64}` (18 features; `dataset.py:91-97`)
  - `log_amount_{ema,diff,z}{2,4,8,16,32,64}` (18 features; `log_amount = log1p(amount)`, `dataset.py:79,91-97`)

### 5.2 Minute-Derived L3 Features Excluded from `D1` (27 of 74)

Require 1-minute intraday bars (`aggregate_minutes`, `dataset.py:19-39`) and cannot be computed from daily OHLCV/amount:

- **`CLASSIC` minute-derived subset (9 features):**
  `open30`, `close30`, `morning`, `afternoon`, `min_skew`, `down_share`, `pv_corr`, `open_volume_share`, `close_volume_share`.
- **`FILTERS` minute-derived subset (18 features):**
  `rv_{ema,diff,z}{2,4,8,16,32,64}` (`rv = sqrt(sum(mr^2))` where `mr` is 1-minute return, `dataset.py:25,32,91-97`).

### 5.3 Daily-Only Arms

| Arm | Features | Count (`P`) | Purpose |
|---|---|---:|---|
| `D0_DAILY_L3` | 47 daily-computable L3 features | 47 | Descriptive decomposition: `C0 − D0` isolates the 27 minute-derived features' IC contribution |
| `D1` | 47 daily-computable L3 features + 15 POS features (`{5,20,60,120,250}`) | 62 | Binding fair tabular baseline for future R1 comparison (`L6_SYNTHESIS_v1.0.md` Ruling 1) |

---

## 6. Verified References

- Amihud, Y. (2002). Illiquidity and stock returns: Cross-section and time-series effects. *Journal of Financial Markets*, 5(1), 31–56.
- Bali, T. G., Cakici, N., & Whitelaw, R. F. (2011). Maxing out: Stocks as lotteries and the cross-section of expected returns. *Journal of Financial Economics*, 99(2), 427–446.
- George, T. J., & Hwang, C.-Y. (2004). The 52-week high and momentum investing. *Journal of Finance*, 59(5), 2145–2176.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: Implications for stock market efficiency. *Journal of Finance*, 48(1), 65–91.

---

## 7. Outputs & Logging

- Runner module: `D:\quant\research_reframe\l6\a0\run_a0.py`
- Predictions & summary: `D:\quant\research_reframe\l6\a0\results\`
- Attempt log: every LightGBM trial (`started`, `completed`, `selected`, `failed`) appended to `D:\quant\research_reframe\research_log\attempts.jsonl` with `trial_family="l6_a0"`, `test_access=False`, `holdout_access=False`.
- Report: `D:\quant\research_reframe\l6\a0\REPORT.md`.
