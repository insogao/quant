# L7 NOISE Pre-Registration (`PREREG_NOISE.md`) — `E059` (`I071`)

- **Frozen Date:** `2026-12-08` (frozen strictly AFTER Step 0 zero-label audit and BEFORE building any Block D features or running any model fit/IC).
- **Experiment ID:** **`E059`** (next free E-number after `E058` INTRAT).
- **Linked Idea:** **`I071`** (Market / Industry / Idiosyncratic Decomposition Features for L1).
- **Authoritative Spec:** [`L7_NOISE_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_NOISE_SYNTHESIS_v0.2.md) (supersedes v0.1; incorporates Opus & Gemini dual reviews).
- **Step 0 Audit Reference:** [`STEP0_AUDIT.md`](file:///D:/quant/research_reframe/l7/noise/STEP0_AUDIT.md) (zero labels read, hard cap `<= 2024-12-31`, passed Gate 1).
- **Prior Evidence & Expected Magnitude:** Closest prior `I028 / E025` found raw sector/leader level returns **degraded** `L1` (`ΔIC = −0.00517, HAC t = −2.36`) via cross-day tree overfitting. Therefore, day-constant market levels (`m_5`, `m_20`) are excluded from primary Block D (ablation-only), and expected plausible lift from genuine decomposition is `+0.002` to `+0.004` `ΔRankIC` against base IC `~0.155`.
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 0. Data Boundaries, Continuous `2011–2024` Build, & Audit Commitments

- **Hard Date Cap:** Strictly **`<= 2024-12-31`** asserted on every input, intermediate cache, fold, prediction, and evaluation table (`2025` one-shot test and `2026-10+` holdout untouched).
- **Continuous Combined Panel (`2011–2024`):**
  - Daily rows `2011-01-04..2021-12-31` from `research_reframe/data/hist_oos/panel_2011_2021.parquet` (`meta_2011_2021.parquet` + `x_raw_2011_2021.npy`, `8,178,698` rows), concatenated with `2022-01-04..2024-12-31` from `panel_trunc_2024-12-31_2f47f427f8ef.parquet` (`meta_2020_2024.parquet` + `x_raw_2020_2024.npy`, `3,744,462` rows).
  - Step 0 verified `max|close_diff| = 0.0`, `max|factor_diff| = 0.0`, and `0` `sw_l1` mismatches across the `2,012,116`-row `2020–2021` overlap, plus `3,750/3,750` exact `2019→2020` factor parity (`max rel err = 5.9e-8`). Building Block D continuously across `2011–2024` provides full `250 + 60` warm-up on every day from mid-2012 onward with zero `2020-01` or `2022-01` seam gap.
- **PIT Industry (`sw_l1`) Handling:**
  - Step 0 confirmed clean exact taxonomy switches on `2014-02-21` (`23 → 28`) and `2021-07-30` (`28 → 31`), `0` duplicate `(symbol, start_date)` keys, and `99.88%–100.00%` eligible coverage (`BSE` `94.76%–100.00%`).
  - Trailing industry peer returns over `[s-250, s]` use stock $j$'s **membership-as-of-day-$s$** applied across the trailing window (causal and break-free across both taxonomy switches).
  - `sw_l1 IS NULL` rows are **never** pooled into a fake industry; they fall back cleanly to the market-only factor (`β_i = 0`, industry excess `= 0`).
- **Minute Data (`2011–2024`, Explicit Allow-List Only — No Glob):**
  - Explicit files: `data_quark/minute/{2011..2020}.parquet` + root `{2021..2024}.parquet` (`14/14` verified identical schema; `ts` UTC epoch ms → CST via `+8h`).
  - Streamed month-by-month (`<= 12 GB` RAM, single process with threads).
  - Circuit-breaker days `2016-01-04` (vol halts `13:35`) and `2016-01-07` (vol halts `10:00`) handled explicitly: require `volume > 0` active bars, set `d_intra_res_tail_1430_1455 = NaN` on both days, and exclude post-halt flat vendor fills.

---

## 1. Frozen Block D Feature Specification (`18` Features, All Causal)

### 1.1 Causal Lagged Ridge Betas & Out-of-Sample Daily Residual
- **Valid return rows:** Contiguous tradable, eligible, non-`suspect_action` days (`amount_u > 0`, `amount_{u-1} > 0`, `~suspect_action_u`, `eligible_u`), `r_u = (close_u * factor_u) / (close_{u-1} * factor_{u-1}) - 1.0`.
- **Market factor $m_u$:** Equal-weighted mean of `r_u` across valid return rows on day $u$.
- **Industry excess factor $x_{\text{ind}, j, u}^{(s)} = \text{ind}_{-j, u}^{(s)} - m_u$:** Leave-one-out equal-weighted mean of `r_u` across valid peers $k \ne j$ in stock $j$'s day-$s$ PIT industry $I(j, s)$, minus $m_u$. If fewer than `3` valid peers exist on day $u$ (or $I(j, s)$ is `NULL`), set $x_{\text{ind}, j, u}^{(s)} = 0$.
- **Lagged Ridge Regression on `[s-250, s-21]`:**
  - Fit `r_u ~ α + β_m * m_u + β_i * x_ind_u` over valid days `u ∈ [s-250, s-21]`, requiring **`min_obs = 120`** valid observations (else `β_m = β_i = NaN`).
  - Scale-invariant Vasicek-style ridge shrinkage toward prior `(β_m, β_i) = (1.0, 1.0)` with prior strength `k_ridge = 5.0` pseudo-observations (`λ_m = 5 * Var(m)`, `λ_i = 5 * Var(x_ind)`; intercept `α` unpenalized). Clipped to `[-1.0, 3.0]`.
  - If $I(j, s)$ is `NULL` or fewer than `120` valid days have `>= 3` industry peers, fall back to 1-factor market-only ridge (`β_m` shrunk toward `1.0`, `β_i = 0.0`).
- **Out-of-sample daily residual on day $s$:**
  $$e_s = r_s - \hat{\beta}_{m,s} m_s - \hat{\beta}_{i,s} (\text{ind}_{-j, s} - m_s)$$
  (intercept **not** subtracted; `NaN` when `r_s` or `β_m` is invalid).

### 1.2 Exact `18` Frozen Columns (`D_18`)

| # | Name | Sub-block | Formula / Definition (all causal `<= s`) |
|---:|---|---|---|
| 1 | `d_res_mom_5` | D1 ResMom | `Σ_{u=s-4..s} e_u / (d_idio_vol_20 * sqrt(5) + 1e-6)` (`min_obs=3`) |
| 2 | `d_res_mom_20` | D1 ResMom | `Σ_{u=s-19..s} e_u / (d_idio_vol_20 * sqrt(20) + 1e-6)` (`min_obs=10`) |
| 3 | `d_res_mom_60` | D1 ResMom | `Σ_{u=s-59..s} e_u / (d_idio_vol_60 * sqrt(60) + 1e-6)` (`min_obs=30`) |
| 4 | `d_beta_mkt_5` | D2 RelMoves | `(β_m - 1) * Σ_{5d} m_u` |
| 5 | `d_beta_mkt_20` | D2 RelMoves | `(β_m - 1) * Σ_{20d} m_u` |
| 6 | `d_ind_rel_mkt_5` | D2 RelMoves | `Σ_{5d} (ind_{-j,u} - m_u)` (`0` if NULL industry) |
| 7 | `d_ind_rel_mkt_20` | D2 RelMoves | `Σ_{20d} (ind_{-j,u} - m_u)` (`0` if NULL industry) |
| 8 | `d_stk_rel_ind_5` | D2 RelMoves | `Σ_{5d} (r_u - ind_{-j,u})` (`r_5 - m_5` if NULL industry) |
| 9 | `d_stk_rel_ind_20` | D2 RelMoves | `Σ_{20d} (r_u - ind_{-j,u})` (`r_20 - m_20` if NULL industry) |
| 10 | `d_idio_vol_20` | D3 IdioVol | `std(e_{s-19..s}, ddof=1)` (`min_obs=10`) |
| 11 | `d_idio_vol_60` | D3 IdioVol | `std(e_{s-59..s}, ddof=1)` (`min_obs=30`) |
| 12 | `d_idio_vol_ratio_20` | D3 IdioVol | `d_idio_vol_20 / (std(r_{s-19..s}, ddof=1) + 1e-6)` (`min_obs=10`) |
| 13 | `d_beta_m` | D3 IdioVol | Lagged `β_m` from `[s-250, s-21]` (clipped `[-1, 3]`) |
| 14 | `d_beta_i` | D3 IdioVol | Lagged `β_i` from `[s-250, s-21]` (clipped `[-1, 3]`, `0` if market-only) |
| 15 | `d_own_share_5` | D4 OwnShare | `|e_5| / (|e_5| + |β_m * m_5| + |β_i * (ind_5 - m_5)| + 1e-6)` (bounded `[0, 1]`) |
| 16 | `d_sign_agree_5` | D4 OwnShare | Mean over `[s-4..s]` of `0.5*(sign(r_u)==sign(ind_{-j,u})) + 0.5*(sign(r_u)==sign(m_u))` (bounded `[0, 1]`) |
| 17 | `d_intra_res_rv` | D5 Intraday | `sqrt(Σ_b (r_{5m,b} - β_m * m_{5m,b})^2)` over active `volume > 0` 5-min bars in `09:35..14:55` (`min_bars=20`, dropping `09:30` & `14:56..15:00`) |
| 18 | `d_intra_res_tail_1430_1455` | D5 Intraday | `(P_{14:55}/P_{14:30} - 1) - β_m * m_{14:30..14:55}` (`NaN` on `2016-01-04`, `2016-01-07`, or when `< 100` active stocks / zero volume) |

- **Excluded from primary (ablation-only):** day-constant `m_5` and `m_20`.

---

## 2. Frozen Arms & Walk-Forward Schedule

- **Shared Folds & Frozen Hyperparameters:** Identical to `hist_l1.py` (`LGBMRegressor`: `n_estimators=100`, `num_leaves=63`, `min_child_samples=max(200, round(0.001*n_train))`, `learning_rate=0.05`, `colsample_bytree=0.7`, `reg_lambda=20.0`, `deterministic=True`, `force_col_wise=True`), target `y_rank5`, `fc_start=2011-03-01`, purge `label_end_h5 < t_k`, quarterly expanding refits:
  - **Discovery (`2013–2021`):** `36` quarterly folds (`fi = 0..35`, `2013-01-04..2021-12-31`).
  - **Replication (`2022–2024`):** `12` quarterly folds (`fi = 36..47`, `2022-01-04..2024-12-31`) extending the combined `2011–2024` expanding refits.

| Arm | Features | Seed | Folds | Role |
|---|---|---:|---:|---|
| `base` | `89` (`x_raw`) | `20261128` | `48` (36+12) | Control; **must match archived `L1_expanding_M_hist.parquet` bit-for-bit (`max|diff| < 1e-6`) on `fi=0..35`** |
| `test` | `89 + 18` (`x_raw + D_18`) | `20261128` | `48` (36+12) | Primary test arm (`m = 1`) |
| `seed_null` | `89` (`x_raw`) | `20261129` | `48` (36+12) | A/A seed-noise yardstick (`ΔIC` vs `base` across folds; blinded MDE80) |
| `shuffle` | `89 + 18` (`x_raw + D_shuf`) | `20261128` | `36` (disc) | Negative control: `D_18` permuted jointly within each day + circular date shift `shift = 90` trading days (`>= 60d`) |
| `context` | `89 + 6` (`x_raw + mkt_state`) | `20261128` | `36` (disc) | Secondary explanatory arm (`mkt_ew_vol20, mkt_cs_disp, mkt_breadth, mkt_amt_z, mkt_ew_ret5, mkt_ew_ret20`) |

---

## 3. Primary Statistical Test (`m = 1`), Inference, & Pass Rules

- **Primary Estimand (`m = 1`):** Paired daily `ΔRankIC = RankIC(test) − RankIC(base)` against `hold_resid5` on `ex_open_limit` eligible stocks over `2013–2021` (`all eligible` co-reported).
- **Primary Inference:** **Fold-block bootstrap** resampling whole quarterly folds (`36` blocks, `B = 5,000`, `seed = 20261208`). Daily HAC is NOT used as primary inference because fold-level seed effects persist across a quarter.
- **Blinded MDE80:** Estimated strictly from `base vs seed_null` fold-level `ΔIC` dispersion before unblinding `test` (`pp` of IC at `α_1s = 0.05`, power `80%`).
- **Conjunctive Pass Rules (ALL 6 MUST HOLD):**
  1. One-sided fold-block bootstrap `p < 0.05`.
  2. Mean `ΔIC(test − base)` strictly above the **95th percentile** of `seed_null − base` fold-level `ΔIC` distribution (and > 95th percentile of fold-block bootstrap of `seed_null − base`? Report both exact fold-level 95th pct of `ΔIC_fold(seed_null − base)` and mean bootstrap 95th pct; primary criterion per §3: `ΔIC > P95(seed_null ΔIC across folds)`).
  3. Shuffle control fails: `ΔIC(shuffle − base) < +0.001` with fold-clustered `t < 1.5`.
  4. Same positive sign `ex-2015`.
  5. `ΔIC > 0` in at least **`6` of the `9`** calendar years (`2013..2021`, with `2013` from its first OOS day `2013-01-04`).
  6. No reversal in `2022–2024` in **every** lens (`Full`, `ex-BSE`, `ex-2024-09..11`): `ΔIC >= 0` and fold-clustered `t > -1.0`.

---

## 4. Secondary Surface (Descriptive, Romano–Wolf)

Evaluated descriptively (with Romano–Wolf step-down over the declared secondary surface):
1. **Module B Portfolio Translation (`EXEC_v2` + User Fee Schedule):** `0.85‱` commission/side, no minimum, historical stamp duty (`0.1%` pre-`2023-08-28`, `0.05%` from `2023-08-28`), transfer fee (`0.001%`/side), `decision_v3` spread/impact; plus canonical `EXEC_v2` fee lens. Reports `Δlog-growth`, `ΔMDD`, `Calmar`, `Sharpe`, turnover, and **Excess vs `EW_MicroCap_Q1_Net`** on `2013–2021` (Full / ex-2015 / per-year) and `2022–2024` (Full / ex-BSE / ex-2024-09..11).
2. **Context-only arm** (`89 + 6 mkt_state`).
3. **Sub-block ablations** (optional shard `--arms ablations`, `6` add-one specs: `L1+D1`, `L1+D2`, `L1+D3`, `L1+D4`, `L1+D5`, `L1+D+m5_m20`).
4. **Exposure & Redundancy Audit:** Max `|ρ|` of each Block D feature with existing `89` features, LightGBM total gain share of Block D vs `89` base features, and size/vol factor regression of portfolio `Δr_t`.
