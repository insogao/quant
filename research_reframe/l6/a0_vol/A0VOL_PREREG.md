# L6 Step 2b — A0-VOL Pre-Registration: Long-Window Price-Volume Features (`VOLPOS`)

- **Date:** 2026-12-03 (written strictly before any A0-VOL model fits or evaluation)
- **Extends:** `D:\quant\research_reframe\l6\a0\A0_PREREG.md` and `D:\quant\research_reframe\l6\a0\REPORT.md`
- **Scope:** CPU-only LightGBM ablations. No GPU training, no R1/R2 work.
- **Data access boundary:** Folds `2023`, `2024`, `2025` validating on calendar years `2022`, `2023`, `2024` (672 pooled validation days). Hard cutoff `date <= 2024-12-31`. Test years (`>= 2025-01-01`) and sealed holdout (`>= 2026-10-01`) are never read. No interpolation. Process RSS `<= 5.0 GiB`. Every fit is logged to `D:\quant\research_reframe\research_log\attempts.jsonl`. Existing files are never modified except appending to `attempts.jsonl`.

---

## 1. Research Questions

1. **Primary (Confirmatory — Long-Window Price-Volume Signal over `C1_POS`):**
   A0 established that long-window price-only relative position features (`POS{120, 250}`) drive `+0.00484` (`p_Holm = 0.0092`) over `{5, 20, 60}` and `+0.00700` (`C1_POS − C0`) overall. Because `POS` is strictly price-only, do long-window daily price-volume features (`VOLPOS` over `w ∈ {60, 120, 250}`) add statistically and practically meaningful RankIC on top of `C1_POS`?
   - **Why this matters for L6:** Determines whether R1 daily-sequence encoders should invest capacity in long-window volume/turnover channels (and whether tabular `C1_POS` should be upgraded or kept frozen).
2. **Descriptive (Per-Window Split):**
   Within `VOLPOS`, how do individual horizons — `w = 60`, `w = 120`, `w = 250`, and long-only `{120, 250}` — perform when stacked onto `C1_POS`?
3. **Descriptive (Daily-Only Baseline `D1 + VOLPOS`):**
   How does adding `VOLPOS` to the fair daily-only tabular baseline `D1` (47 daily L3 + 15 POS = 62 features) perform? Because `D1` excludes all 27 minute-derived L3 features (including intraday `pv_corr` and `open/close_volume_share`), `D1_VOLPOS − D1` and `D1_VOLPOS − C1_POS` quantify whether daily long-window price-volume features strengthen the daily-only benchmark or narrow the remaining minute-microstructure gap (`~0.0037`).

---

## 2. `VOLPOS` Feature Block Specification (18 Causal Daily Features)

All `VOLPOS` features are computed strictly causally on `DensePanel` (`data <= t`, zero interpolation, native `NaN` when invalid) using backward-adjusted daily closes `adj_close = raw_close * hfq_factor` and split-invariant RMB turnover `amount` (成交额). Raw share `volume` is **never used** to prevent bonus-share / stock-split step discontinuities.

### 2.1 Shared Validity & Building Blocks

Let `valid[s, u]` be `DensePanel.valid` (`factor_known == True`, `~suspect_action`, `bars >= 200`, `amount > 0`, positive finite OHLC and factor) and `suspect[s, u]` be `DensePanel.suspect`. For any window `w ∈ {60, 120, 250}`, let `min_days(w) = ceil(0.80 * w)` (`48`, `96`, `200`).

- **Base window validity `win_ok(w)` at `(s, t)`:** `valid[s, t] == True`, count of `valid` days in `[t - w + 1, t]` is `>= min_days(w)`, and count of `suspect` days in `[t - w + 1, t]` is `== 0`.
- **5-day causal average amount `amt_ma5[s, u]`:** Mean of `amount[s, v]` over valid days `v ∈ [max(0, u - 4), u]`, defined iff `valid[s, u] == True`, count of valid days in `[max(0, u - 4), u]` is `>= ceil(0.80 * 5) = 4`, and zero `suspect` days in `[max(0, u - 4), u]`. Let `log_amt_ma5[s, u] = ln(amt_ma5[s, u])`.
- **Causal daily return & log-amount change:** For each valid day `u` with most recent prior valid day `prev(u) < u`:
  - `r_u = adj_close[s, u] / adj_close[s, prev(u)] - 1`
  - `Δlog_amt_u = ln(amount[s, u]) - ln(amount[s, prev(u)])`
  - `ret_valid[s, u]` is `True` iff `valid[s, u]`, `prev(u) >= 0`, and both `adj_close` and `amount` are positive finite.
- **Split-invariant volume-weighted average price `VWAP_w(t)`:**
  Reconstruct split-adjusted shares traded on day `u` as `adj_shares_u = amount[s, u] / adj_close[s, u]` (`= raw_volume / hfq_factor`, free of raw-volume split jumps). Then over valid days `u ∈ [t - w + 1, t]`:
  $$\text{VWAP}_w(t) = \frac{\sum_{u} \text{amount}_u}{\sum_{u} (\text{amount}_u / \text{adj\_close}_u)}$$
  This is strictly scale-equivariant with `adj_close` (making `adj_close / VWAP_w - 1` fully split- and scale-invariant) and measures the exact turnover-weighted average cost basis per split-adjusted share over window `w` (directly contrasting with equal-time-weighted `pos_ma_w = adj_close / MA_w - 1`).

### 2.2 Feature Table (6 Feature Types × 3 Windows `{60, 120, 250}` = 18 Features)

| # | Name (`w ∈ {60, 120, 250}`) | Exact Causal Formula (at trading day `t`) | Valid-Day & Edge Rule (`-> NaN` if violated) | Motivation / Literature Basis |
|---:|---|---|---|---|
| 1 | `vol_pos_{w}` | `(log_amt_ma5[t] - min_w(log_amt_ma5)) / (max_w(log_amt_ma5) - min_w(log_amt_ma5))` | `log_amt_ma5[t]` valid, `>= min_days(w)` valid `log_amt_ma5` days in `[t-w+1, t]`, 0 suspect in `[t-w+1, t]`, `max_w - min_w > 1e-12` | Relative turnover regime level; Gervais, Kaniel & Mingelgrin (2001) high-volume return premium |
| 2 | `vol_ratio_{w}` | `amt_ma5[t] / amt_ma_w[t]`, where `amt_ma_w` is mean of valid `amount` in `[t-w+1, t]` | `amt_ma5[t]` valid, `win_ok(w)`, `amt_ma_w[t] > 0` | Recent vs long-window abnormal turnover surge; Gervais, Kaniel & Mingelgrin (2001) |
| 3 | `vol_up_share_{w}` | `sum(amount_u for ret_valid u in [t-w+1, t] with r_u > 0) / sum(amount_u for ret_valid u in [t-w+1, t])` | `valid[t]`, `>= min_days(w)` `ret_valid` days in `[t-w+1, t]`, 0 suspect in `[t-w+1, t]`, denom `> 0` | Up-day vs down-day turnover accumulation asymmetry |
| 4 | `vol_pv_corr_{w}` | Sample Pearson `corr(r_u, Δlog_amt_u)` over `ret_valid` days `u ∈ [t-w+1, t]` | `valid[t]`, `>= min_days(w)` `ret_valid` days in `[t-w+1, t]`, 0 suspect in `[t-w+1, t]`, both variances `> 1e-18` | Long-horizon price-volume co-movement / confirmation vs divergence |
| 5 | `vol_vwap_dist_{w}` | `adj_close[t] / VWAP_w[t] - 1` | `win_ok(w)`, `VWAP_w[t] > 0` and finite | Volume-weighted cost-basis / capital gains overhang proxy; Grinblatt & Han (2005) |
| 6 | `vol_pos_x_ratio_{w}` | `pos_range_{w}[t] * vol_ratio_{w}[t]` | Both `pos_range_{w}[t]` and `vol_ratio_{w}[t]` finite | Turnover-at-price-position interaction; Lee & Swaminathan (2000) price-volume momentum lifecycle |

---

## 3. Frozen Training & Evaluation Protocol

Identical to `A0_PREREG.md` §2 and `l5/img/stage_a_pos.py`:

- **Folds:** `2023` (train 2020–2021, val 2022), `2024` (train 2020–2022, val 2023), `2025` (train 2020–2023, val 2024). Total pooled validation days: `224 × 3 = 672`.
- **Training sample & purging:** Exact C0 split (`build_fold_split`: `day_id % 2 == 0`, deterministic hash cap `1024` stocks/day, `bars >= 200 & amount > 0 & isfinite(hold_resid5)`, purged + `6`-day embargo).
- **Target:** Cross-sectional rank `cross_rank(hold_resid5)` in `[-0.5, +0.5]` for LightGBM training (`objective="regression"`, `eval_metric="l2"`); daily Spearman RankIC evaluated against raw `hold_resid5`.
- **LightGBM hyperparameters (frozen, identical to C0, Stage A, and A0):**
  - 4-point grid: `num_leaves ∈ {15, 63} × min_child_samples ∈ {200, 2000}`.
  - Fixed: `n_estimators=300`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=10.0`, `random_state=20261128`, `device_type="cpu"`, `deterministic=True`, `force_col_wise=True`, `n_jobs=6`.
  - Early stopping: `patience=30` on validation fold `l2`; grid point selected by `validation_rankic_all`.
- **Missing-value handling:**
  - Included L3 features receive C0's exact training-period median imputation (`ranking_v2.impute`).
  - All `POS` and `VOLPOS` extra features leave `NaN` native to LightGBM (never median-imputed, never interpolated).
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

## 4. Primary Confirmatory Family (Holm `m = 2`)

| Test # | Comparison | Measure | Inference |
|---:|---|---|---|
| 1 | `(C1_POS + VOLPOS) − C1_POS` | `ex_open_limit` | Daily paired HAC6, Holm `m = 2`, TOST `±0.004` |
| 2 | `(C1_POS + VOLPOS) − C1_POS` | `all` | Daily paired HAC6, Holm `m = 2`, TOST `±0.004` |

### Pre-Registered Decision Rule

- **Significant volume-price gain:** Holm-adjusted `p < 0.05` AND `Δ > 0` AND NOT TOST-equivalent (`tost_p >= 0.05`) on `ex_open_limit` (and consistent on `all`).
- **Equivalent / no practical gain:** TOST equivalence established (`tost_p < 0.05`, 90% CI inside `(-0.004, +0.004)`) OR point estimate `Δ <= 0`.
- **Inconclusive:** Neither Holm `p < 0.05` nor TOST `p < 0.05` with `Δ > 0` — report exact 90% CI, per-fold consistency, per-window decomposition, and feature gain shares.

Note: As documented in `A0_PREREG.md` §3, the 672 validation days (2022–2024) are a shared development panel across L5/L6 stages; Holm p-values here govern internal feature/architecture selection, not final out-of-sample significance.

---

## 5. Descriptive Arms (Outside Primary Holm Family)

All descriptive comparisons report unadjusted paired HAC6 `Δ`, `SE`, `t`, `p_two_sided`, TOST `p`, 90% CI, and per-fold values.

| Arm | Features | Count (`P`) | Role |
|---|---|---:|---|
| `C1_POS` (reused) | `BASE_74 + POS{5,20,60,120,250}` | 89 | Primary control |
| `C1_POS_VOLPOS` | `C1_POS + VOLPOS{60,120,250}` | 107 | Primary treatment |
| `C1_POS_VOL_60` | `C1_POS + VOLPOS{60}` | 95 | Descriptive (60d window split) |
| `C1_POS_VOL_120` | `C1_POS + VOLPOS{120}` | 95 | Descriptive (120d window split) |
| `C1_POS_VOL_250` | `C1_POS + VOLPOS{250}` | 95 | Descriptive (250d window split) |
| `C1_POS_VOL_120_250` | `C1_POS + VOLPOS{120,250}` | 101 | Descriptive (long-window `{120,250}` split) |
| `D1` (reused) | `DAILY_L3_47 + POS{5,20,60,120,250}` | 62 | Daily-only control |
| `D1_VOLPOS` | `DAILY_L3_47 + POS{5..250} + VOLPOS{60,120,250}` | 80 | Descriptive (daily-only + VOLPOS) |

Descriptive pairwise comparisons reported:
- `C1_POS_VOL_60 − C1_POS`, `C1_POS_VOL_120 − C1_POS`, `C1_POS_VOL_250 − C1_POS`, `C1_POS_VOL_120_250 − C1_POS`
- `C1_POS_VOLPOS − C1_POS_VOL_60` (long-window `{120, 250}` VOLPOS increment over `{60}`)
- `C1_POS_VOLPOS − C0` (total gain over C0)
- `D1_VOLPOS − D1` (VOLPOS increment on daily-only baseline)
- `D1_VOLPOS − C1_POS` (whether daily `VOLPOS` closes the minute-microstructure gap)
- `D1_VOLPOS − C1_POS_VOLPOS` (minute-feature gap with both POS and VOLPOS)

---

## 6. Verified References

- George, T. J., & Hwang, C.-Y. (2004). The 52-week high and momentum investing. *Journal of Finance*, 59(5), 2145–2176.
- Gervais, S., Kaniel, R., & Mingelgrin, D. H. (2001). The high-volume return premium. *Journal of Finance*, 56(3), 877–919.
- Grinblatt, M., & Han, B. (2005). Prospect theory, mental accounting, and momentum. *Journal of Financial Economics*, 78(2), 311–339.
- Lee, C. M. C., & Swaminathan, B. (2000). Price momentum and trading volume. *Journal of Finance*, 55(5), 2017–2069.

---

## 7. Outputs & Logging

- Runner & tests: `D:\quant\research_reframe\l6\a0_vol\run_a0_vol.py`, `D:\quant\research_reframe\l6\a0_vol\test_a0_vol_features.py`
- Predictions & summary: `D:\quant\research_reframe\l6\a0_vol\results\`
- Attempt log: every LightGBM trial (`started`, `completed`, `selected`, `failed`) appended to `D:\quant\research_reframe\research_log\attempts.jsonl` with `trial_family="l6_a0_vol"`, `test_access=False`, `holdout_access=False`.
- Report: `D:\quant\research_reframe\l6\a0_vol\REPORT.md`.
