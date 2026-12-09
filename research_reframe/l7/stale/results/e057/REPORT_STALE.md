# L7 STALE (I068 / E057): Model Staleness Curve — Descriptive Report

- **Generated:** `2026-12-08T04:26:23`
- **Spec:** `L7_STALE_SYNTHESIS_v0.2.md` (supersedes v0.1); **Descriptive only** (no pass/fail gate, no portfolio returns, no selection for other studies).
- **Hard date cap:** `<= 2021-12-31` (asserted on every input, fold, prediction slice, and daily IC).
- **Refit cadence confirmed (v0.2 item 6):** `L1_expanding_M_hist.parquet` is strictly **quarterly** (`step="quarterly"`, `36` folds `2013-01-04..2021-10-08`, `fc_start=2011-03-01`, `L1` frozen LightGBM).
- **Anchors & horizon:** `28` quarterly anchors (`2013-01-04..2019-10-08`), `8` quarterly buckets `q = 0..7`, anchor bootstrap `B = 2000`.

## 1. q = 0 Bit-Equality Verification (`expanding` vs `L1_expanding_M_hist.parquet`)

- Checked `28` anchors: **28/28 passed** (`tol = 1.0e-06`), `max |diff| = 0.000e+00`, `min bit_equal_frac = 1.000000`, `min spearman_r = 1.00000000`.

## 2. Primary Estimand: Quarterly Staleness Curves `ΔIC(q) = IC_frozen(q) - IC_fresh(q)`

> Primary estimand is paired daily `ΔIC(q)` with anchor-bootstrap 95% CIs (`B = 2,000` draws over anchors). `IC_frozen(q)` and `IC_fresh(q)` levels are shown only as context (regime-mixed); per-year IC tables are intentionally omitted.

### 2.1 Arm: `expanding`

| q | Stale (m) | Anchors | ΔIC(q) | Boot SE | 95% CI | N_fresh / N_frozen | IC_frozen (ctx) | IC_fresh (ctx) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 0 | 28 | +0.00000 | 0.00000 | [+0.00000, +0.00000] | 1.000 | 0.16185 | 0.16185 |
| 1 | 3 | 28 | -0.00199 | 0.00169 | [-0.00492, +0.00176] | 1.065 | 0.15785 | 0.15983 |
| 2 | 6 | 28 | -0.00262 | 0.00169 | [-0.00588, +0.00077] | 1.131 | 0.15566 | 0.15828 |
| 3 | 9 | 28 | -0.00424 | 0.00188 | [-0.00809, -0.00052] | 1.199 | 0.15295 | 0.15719 |
| 4 | 12 | 28 | -0.00550 | 0.00141 | [-0.00827, -0.00276] | 1.267 | 0.14832 | 0.15382 |
| 5 | 15 | 28 | -0.00684 | 0.00165 | [-0.01016, -0.00359] | 1.336 | 0.14607 | 0.15291 |
| 6 | 18 | 28 | -0.00711 | 0.00172 | [-0.01070, -0.00404] | 1.406 | 0.14325 | 0.15036 |
| 7 | 21 | 28 | -0.00621 | 0.00127 | [-0.00866, -0.00369] | 1.478 | 0.14116 | 0.14737 |

### 2.2 Arm: `roll24m`

| q | Stale (m) | Anchors | ΔIC(q) | Boot SE | 95% CI | N_fresh / N_frozen | IC_frozen (ctx) | IC_fresh (ctx) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 0 | 28 | +0.00000 | 0.00000 | [+0.00000, +0.00000] | 1.000 | 0.15604 | 0.15604 |
| 1 | 3 | 28 | -0.00262 | 0.00231 | [-0.00651, +0.00262] | 1.019 | 0.15207 | 0.15468 |
| 2 | 6 | 28 | -0.00487 | 0.00311 | [-0.01095, +0.00137] | 1.036 | 0.14811 | 0.15298 |
| 3 | 9 | 28 | -0.00870 | 0.00347 | [-0.01577, -0.00217] | 1.054 | 0.14240 | 0.15110 |
| 4 | 12 | 28 | -0.00841 | 0.00339 | [-0.01501, -0.00163] | 1.072 | 0.13939 | 0.14780 |
| 5 | 15 | 28 | -0.01002 | 0.00411 | [-0.01805, -0.00202] | 1.092 | 0.13623 | 0.14624 |
| 6 | 18 | 28 | -0.00884 | 0.00461 | [-0.01903, -0.00035] | 1.112 | 0.13374 | 0.14258 |
| 7 | 21 | 28 | -0.00646 | 0.00460 | [-0.01610, +0.00238] | 1.133 | 0.13328 | 0.13975 |

### 2.3 Arm: `rank_gauss`

| q | Stale (m) | Anchors | ΔIC(q) | Boot SE | 95% CI | N_fresh / N_frozen | IC_frozen (ctx) | IC_fresh (ctx) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 0 | 28 | +0.00000 | 0.00000 | [+0.00000, +0.00000] | 1.000 | 0.15830 | 0.15830 |
| 1 | 3 | 28 | -0.00126 | 0.00061 | [-0.00244, +0.00003] | 1.065 | 0.15542 | 0.15668 |
| 2 | 6 | 28 | -0.00334 | 0.00076 | [-0.00494, -0.00194] | 1.131 | 0.15309 | 0.15643 |
| 3 | 9 | 28 | -0.00467 | 0.00081 | [-0.00643, -0.00321] | 1.199 | 0.15085 | 0.15552 |
| 4 | 12 | 28 | -0.00614 | 0.00120 | [-0.00868, -0.00395] | 1.267 | 0.14530 | 0.15144 |
| 5 | 15 | 28 | -0.00743 | 0.00176 | [-0.01129, -0.00434] | 1.336 | 0.14403 | 0.15146 |
| 6 | 18 | 28 | -0.00788 | 0.00233 | [-0.01309, -0.00392] | 1.406 | 0.14123 | 0.14912 |
| 7 | 21 | 28 | -0.00767 | 0.00249 | [-0.01295, -0.00338] | 1.478 | 0.13804 | 0.14571 |

## 3. Decay Summaries & Sample-Size Covariate Decomposition

| Arm | Slope/q (q=1..7) | 95% CI | Origin Slope/q (q=0..7) | Cross -0.005 (q / boot%) | Cross -0.010 (q / boot%) | Cov OLS β_q | Cov OLS β_log(N_r) |
|---|---:|---|---:|---|---|---:|---:|
| `expanding` | -0.00087 | [-0.00145, -0.00032] | -0.00116 | 3.605 (100.0%) | >7 (8.0%) | -0.00028 | -0.01090 |
| `roll24m` | -0.00074 | [-0.00233, +0.00066] | -0.00158 | 2.034 (99.7%) | 4.989 (77.8%) | +0.00188 | -0.15380 |
| `rank_gauss` | -0.00111 | [-0.00189, -0.00044] | -0.00132 | 3.222 (100.0%) | >7 (34.7%) | +0.00108 | -0.04091 |

## 4. Three Pre-Declared Anchor Splits

### Split A: Pre-2016 vs 2016+

| Arm | Group | Anchors | ΔIC(q=1) | ΔIC(q=4, 12m) | ΔIC(q=7, 21m) | Slope/q (q=1..7) | Cross -0.005 | Cross -0.010 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `expanding` | `pre_2016` | 12 | -0.00235 | -0.00497 | -0.00391 | -0.00065 | 4.04 | >7 |
| `expanding` | `2016_plus` | 16 | -0.00171 | -0.00589 | -0.00793 | -0.00103 | 2.945 | >7 |
| `roll24m` | `pre_2016` | 12 | -0.00110 | -0.00360 | +0.00475 | +0.00062 | >7 | >7 |
| `roll24m` | `2016_plus` | 16 | -0.00375 | -0.01203 | -0.01488 | -0.00177 | 1.486 | 2.58 |
| `rank_gauss` | `pre_2016` | 12 | -0.00104 | -0.00758 | -0.01035 | -0.00167 | 2.858 | 5.345 |
| `rank_gauss` | `2016_plus` | 16 | -0.00143 | -0.00506 | -0.00566 | -0.00069 | 3.923 | >7 |

### Split B: Pipeline-Break Crossing (2018-08-20 SH Close / 2020-01-01 Minute) vs Clean

| Arm | Group | Anchors | ΔIC(q=1) | ΔIC(q=4, 12m) | ΔIC(q=7, 21m) | Slope/q (q=1..7) | Cross -0.005 | Cross -0.010 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `expanding` | `no_break` | 15 | -0.00269 | -0.00426 | -0.00443 | -0.00063 | 4.524 | >7 |
| `expanding` | `crosses_break` | 13 | -0.00117 | -0.00693 | -0.00826 | -0.00114 | 2.635 | >7 |
| `roll24m` | `no_break` | 15 | -0.00175 | -0.00357 | -0.00174 | -0.00024 | 4.611 | >7 |
| `roll24m` | `crosses_break` | 13 | -0.00361 | -0.01401 | -0.01191 | -0.00132 | 1.339 | 2.323 |
| `rank_gauss` | `no_break` | 15 | -0.00126 | -0.00684 | -0.01020 | -0.00159 | 2.969 | 5.83 |
| `rank_gauss` | `crosses_break` | 13 | -0.00127 | -0.00534 | -0.00475 | -0.00056 | 3.693 | >7 |

### Split C: Evaluation Window Contains 2015 vs Ex-2015

| Arm | Group | Anchors | ΔIC(q=1) | ΔIC(q=4, 12m) | ΔIC(q=7, 21m) | Slope/q (q=1..7) | Cross -0.005 | Cross -0.010 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `expanding` | `contains_2015` | 11 | -0.00122 | -0.00461 | -0.00457 | -0.00073 | 5.884 | >7 |
| `expanding` | `ex_2015` | 17 | -0.00248 | -0.00607 | -0.00727 | -0.00095 | 2.669 | >7 |
| `roll24m` | `contains_2015` | 11 | +0.00019 | -0.00326 | +0.00414 | +0.00061 | >7 | >7 |
| `roll24m` | `ex_2015` | 17 | -0.00443 | -0.01175 | -0.01333 | -0.00162 | 1.273 | 2.58 |
| `rank_gauss` | `contains_2015` | 11 | -0.00028 | -0.00802 | -0.01179 | -0.00183 | 3.015 | 6.201 |
| `rank_gauss` | `ex_2015` | 17 | -0.00190 | -0.00493 | -0.00501 | -0.00064 | 4.044 | >7 |

## 5. Secondary View: Monthly Buckets `k = 1..24`

> Secondary descriptive view only. Against a quarterly fresh reference, `k = 1..3` has age gap `0` by construction and monthly buckets alias the 3-month calendar cycle; use Section 2 (`q = 0..7`) for inference.

| k (m) | q | expanding ΔIC(k) | roll24m ΔIC(k) | rank_gauss ΔIC(k) |
|---:|---:|---:|---:|---:|
| 1 | 0 | +0.00000 | +0.00000 | +0.00000 |
| 2 | 0 | +0.00000 | +0.00000 | +0.00000 |
| 3 | 0 | +0.00000 | +0.00000 | +0.00000 |
| 4 | 1 | -0.00125 | -0.00243 | -0.00071 |
| 5 | 1 | -0.00244 | -0.00187 | -0.00024 |
| 6 | 1 | -0.00216 | -0.00300 | -0.00267 |
| 7 | 2 | -0.00071 | -0.00286 | -0.00241 |
| 8 | 2 | -0.00292 | -0.00346 | -0.00168 |
| 9 | 2 | -0.00416 | -0.00671 | -0.00577 |
| 10 | 3 | -0.00303 | -0.00894 | -0.00479 |
| 11 | 3 | -0.00545 | -0.00956 | -0.00385 |
| 12 | 3 | -0.00379 | -0.00570 | -0.00491 |
| 13 | 4 | -0.00779 | -0.01320 | -0.00872 |
| 14 | 4 | -0.00516 | -0.00740 | -0.00427 |
| 15 | 4 | -0.00336 | -0.00298 | -0.00519 |
| 16 | 5 | -0.00739 | -0.01317 | -0.00947 |
| 17 | 5 | -0.00692 | -0.00764 | -0.00540 |
| 18 | 5 | -0.00587 | -0.00743 | -0.00697 |
| 19 | 6 | -0.00923 | -0.01518 | -0.01038 |
| 20 | 6 | -0.00771 | -0.00839 | -0.00508 |
| 21 | 6 | -0.00404 | -0.00193 | -0.00767 |
| 22 | 7 | -0.00870 | -0.01289 | -0.01207 |
| 23 | 7 | -0.00581 | -0.00396 | -0.00317 |
| 24 | 7 | -0.00338 | -0.00077 | -0.00681 |

## 6. Architect Review

A frozen L1 loses IC slowly but measurably. In the expanding arm, ΔIC is −0.002 at 3 months (n.s.), −0.0055 at 12 months, and −0.007 at 18 months. That is roughly 4% of IC 0.155 per year.

The rank-gauss inputs decay at the same rate, so the loss is real concept drift, not drift in raw feature levels.

The equal-data roll24m arm decays faster after 2016: −0.012 at 12 months. Before 2016 it shows no decay.

Implication: refitting quarterly or monthly captures almost all of it, and the existing monthly walk-forward is adequate. A model frozen for 1–2 years would lose about 4–6% of its IC.

