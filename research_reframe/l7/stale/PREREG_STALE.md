# Pre-Registration: L7 STALE (I068 / E057) — Model Staleness Curve (Descriptive Only)

- **Status:** FROZEN before any full study run (`2026-12-08`)
- **Experiment ID:** `E057` (Idea `I068`; descriptive study — **no pass/fail decision rule**)
- **Authoritative Spec:** `research_reframe/l7_design/L7_STALE_SYNTHESIS_v0.2.md` (supersedes `L7_STALE_DESIGN_v0.1.md`, incorporating both `reviews/L7_INTRAT_STALE_REVIEW_opus.md` and `reviews/L7_INTRAT_STALE_REVIEW_gemini.md`)
- **Code:** `research_reframe/l7/stale/study_stale.py`, `research_reframe/l7/stale/test_stale.py`

---

## 0. Scope & Hard Guards (Non-Negotiable)

1. **Descriptive only:** No statistical pass/fail gate, no strategy selection, no discovery-budget spending.
2. **NO portfolio returns:** No backtest, no `EXEC_v2` ledger, no PnL, no Sharpe/Calmar. Daily cross-sectional Spearman RankIC against `hold_resid5` only.
3. **No selection for other studies:** Results do not select hyperparameters, windows, or features for HISTX, INTRAT, or any 2013–2021 discovery study.
4. **Hard date cap `<= 2021-12-31`:** Asserted programmatically (`assert_date_cap`) on `meta_2011_2021.parquet`, `L1_expanding_M_hist.parquet`, every fold `t_k`, every prediction slice, and every daily IC date. No file `>= 2022-01-01`, `D:\quant\qmt`, `2025`, or `2026-10+` is ever opened.
5. **Contamination discipline (Opus S6):** Headline summary leads with paired `ΔIC(q)`; IC levels are shown only as aggregate context (`IC_frozen(q)`, `IC_fresh(q)`), and per-year `IC_frozen` tables are intentionally omitted from the headline summary.

---

## 1. Confirmed Reference Cadence (Synthesis v0.2 Item 6)

Audited directly in `research_reframe/data/hist_oos/hist_l1.py` and `research_reframe/data/hist_oos/preds/L1_folds.json`:
- Despite the `_M` suffix inherited from NNOPT's model name, **`L1_expanding_M_hist.parquet` is strictly a quarterly refit** (`step = "quarterly"`, `36` folds `fi = 0..35`, `t_k` from `2013-01-04` through `2021-10-08`, `6,797,951` prediction rows, `fc_start = 2011-03-01`, `CAP = 2021-12-31`).
- Exact frozen LightGBM configuration matched bit-for-bit:
  - `LGBMRegressor(n_estimators=100, num_leaves=63, min_child_samples=max(200, round(0.001 * n_train)), learning_rate=0.05, colsample_bytree=0.7, reg_lambda=20.0, random_state=20261128, deterministic=True, force_col_wise=True)`
  - Training target: `y_rank5` (`float32`), restricted to `eligible == True & isfinite(y_rank5) & isfinite(hold_resid5)` with strict purge `label_end_h5 < t_k`.
  - Evaluation target: daily cross-sectional Spearman RankIC against `hold_resid5` over `eligible == True & isfinite(hold_resid5)` (minimum `20` stocks/day).

---

## 2. Anchors, Horizon, and Three Arms

- **Anchors (`N = 28`):** Quarterly fold starts `fi = 0..27` (`2013-01-04` through `2019-10-08`).
- **Primary buckets (`q = 0..7`, 8 quarters = 24 months):**
  - For each anchor `a in 0..27`, bucket `q in 0..7` maps exactly to `folds[a + q] = [t_{a+q}, t_{a+q+1})`, representing `3q` months of staleness beyond the fresh quarterly refit (`0, 3, 6, 9, 12, 15, 18, 21` months).
  - Maximum evaluated fold is `27 + 7 = 34` (`2021-07-01 .. 2021-09-30`), strictly `<= 2021-12-31`. Every bucket `q = 0..7` is balanced across all `28` anchors.
- **Secondary monthly view (`k = 1..24`):** Calendar month offset `k = (d.year - t_a.year)*12 + (d.month - t_a.month) + 1`, reported descriptively only (explicitly noting 3-month seasonal aliasing and step-function age gap vs the quarterly reference).

### Three Arms (`98` total LightGBM fits; zero duplicate training)

| Arm | Role | Features | Window (`fc_start = 2011-03-01`) | Fresh Reference | Fits |
|---|---|---|---|---|---|
| `expanding` | Primary cadence answer (staleness + foregone data growth) | Raw `x_raw_2011_2021.npy` (89 float32, memmapped) | Expanding (`label_end_h5 < t_k`) | Existing `L1_expanding_M_hist.parquet` (`q=0` bit-equality asserted, `tol = 1e-6`) | `28` (`fi = 0..27`) |
| `roll24m` | **Control A:** Equal-data arm separating sample size from pure concept drift | Raw `x_raw_2011_2021.npy` (89 float32, memmapped) | Rolling `24` calendar months (`date >= max(2011-03-01, t_k - 24m)` & `label_end_h5 < t_k`) | Same `roll24m` quarterly refits at `fi = a + q` (`q = 0`) | `35` (`fi = 0..34`) |
| `rank_gauss` | **Control B:** Input-drift arm separating raw-scale drift from true alpha decay | Strictly within-day cross-sectional rank-gauss `Phi^{-1}((rank - 0.5) / n)` over `eligible & isfinite` rows (NaN-preserving, disk-backed memmap) | Expanding (`label_end_h5 < t_k`), exact same LightGBM config as `expanding` | Same `rank_gauss` quarterly refits at `fi = a + q` (`q = 0`) | `35` (`fi = 0..34`) |

---

## 3. Estimands, Anchor Bootstrap, and Decay Summaries

1. **Paired daily `ΔIC`:** On each trading day `d` in `folds[a + q]`, compute paired `ΔIC(a, q, d) = IC_frozen(a, q, d) - IC_fresh(a + q, d)` over the identical row set (`eligible & isfinite(hold_resid5)`). Each anchor `a` contributes one panel observation `ΔIC_{a,q} = mean_d ΔIC(a, q, d)`; the curve point `ΔIC(q)` is the mean over anchors `a`.
2. **Uncertainty (Anchor Bootstrap, `B = 2,000`, `seed = 20261208`):** Resample whole anchors with replacement (`N = 28` full; `N_group` for splits). Daily HAC across stitched gaps is **never** used.
3. **Training-row ratio covariate:** Report `N_fresh(a + q) / N_frozen(a)` per bucket `q`, and fit panel OLS `ΔIC_{a,q} = β_0 + β_q · q + β_N · log(N_fresh / N_frozen)` across `q = 1..7` with anchor-bootstrap 95% CIs on `β_q` and `β_N`.
4. **Decay summaries (each with anchor-bootstrap 95% CIs):**
   - Linear decay slope per quarter over `q = 1..7` (primary, excluding `q = 0 ≡ 0` by construction) and origin-anchored slope over `q = 0..7`.
   - Linearly interpolated crossing quarter `q` at `ΔIC <= -0.005` and `ΔIC <= -0.010` (reporting `> 7` if never crossed), plus bootstrap crossing rate (`%` of `2,000` draws reaching threshold).

---

## 4. Three Pre-Declared Anchor Splits

| Split | Group 1 | Group 2 | Exact Anchor Partition (`N = 28`) |
|---|---|---|---|
| **A. Regime 2016** | `pre_2016` (`t_a < 2016-01-01`) | `2016_plus` (`t_a >= 2016-01-01`) | `12` (`fi = 0..11`, `2013Q1..2015Q4`) vs `16` (`fi = 12..27`, `2016Q1..2019Q4`) |
| **B. Pipeline Break** | `no_break` (24m window strictly pre-`2018-08-20`) | `crosses_break` (`t_a < B < t_{a+8}` for `B in {2018-08-20 SH close, 2020-01-01 minute}`) | `15` (`fi = 0..14`, `2013Q1..2016Q3`) vs `13` (`fi = 15..27`, `2016Q4..2019Q4`) |
| **C. Contains 2015** | `contains_2015` (evaluation window contains >= 1 trading day in `2015`) | `ex_2015` (evaluation window contains `0` trading days in `2015`) | `11` (`fi = 1..11`, `2013Q2..2015Q4`) vs `17` (`fi = 0` + `12..27`, `2013Q1` & `2016Q1..2019Q4`) |

---

## 5. Portability & Checkpointing

- All inputs resolved strictly through `research_reframe/common/paths.py` (`QUANT_DATA_ROOT` env var or `--data-root`). Zero hardcoded drive paths.
- `x_raw_2011_2021.npy` is memory-mapped (`mmap_mode="r"`); `x_rankgauss_2011_2021.npy` is built day-by-day into a disk-backed float32 memmap under `--output-dir/_cache/`.
- Every fold checkpointed atomically to `--output-dir/ckpts/<arm>/fold_{fi:02d}.json` for transparent resume on cloud CPU (Kaggle CPU / spare CPU of L4).
- Final outputs written to `--output-dir/stale_summary.json` and `--output-dir/REPORT_STALE.md`.
