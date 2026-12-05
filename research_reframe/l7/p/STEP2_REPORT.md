# L7 Module P — Step 2 Pre-Fit Frozen Feature Specification (Written Prior to Fitting)

- **Status:** Pre-fit feature specification frozen before any Step-2 LightGBM fit.
- **Binding Spec:** `D:\quant\research_reframe\l7_design\L7_SYNTHESIS_v1.0.md` Rulings 6 & 7, with pre-step-2 architect amendment: primary comparison is NESTED `(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)` on `ex_open_limit` (one member of the combined L7 Holm `m=3` family `{T, X, P}`).

## Frozen MKT6 Feature List (6 Daily Market-State Features, Strictly Causal `<= t`)

Computed from `D:\quant\research_reframe\data\market_daily_2011_2024.parquet` (`scope == "market"`, strictly `date <= 2024-12-31`, identical value for all stocks on trading day `t`, zero interpolation):

1. `mkt_ew_ret_5d`: 5-trading-day compounded equal-weight market return over `[t-4..t]`.
2. `mkt_ew_ret_20d`: 20-trading-day compounded equal-weight market return over `[t-19..t]`.
3. `mkt_ew_vol_20d`: 20-trading-day realized volatility (sample std, `ddof=1`) of daily EW market return over `[t-19..t]`.
4. `mkt_pct_up`: Daily market breadth (`pct_up`, fraction of valid stocks with `ret_1d > 0` on day `t`).
5. `mkt_limit_net_share`: Daily limit-up minus limit-down share `(n_limit_up - n_limit_down) / n_tradable` on day `t`.
6. `mkt_ret_dispersion`: Daily cross-sectional standard deviation of stock returns (`ret_dispersion`) on day `t`.

## Frozen PATMOM Feature List (10 Pattern-Momentum Features, Strictly Causal `s in [t-25, t-6]`)

Reusing Step 1 frozen pattern definitions (`P1, P2, P3, P5, P6`; `P4` dropped), `ex_open_limit` trailing payoff universe, `hold_resid5` (`label_end = s+6 <= t`), and pre-2020 warm-up from `daily_ext_2011_2019.parquet`:

- Market-level (`5` features): `patmom_P1_mkt`, `patmom_P2_mkt`, `patmom_P3_mkt`, `patmom_P5_mkt`, `patmom_P6_mkt` (`trigger_k(i,t) * TP_k_market(t)`).
- Industry-level (`5` features): `patmom_P1_ind`, `patmom_P2_ind`, `patmom_P3_ind`, `patmom_P5_ind`, `patmom_P6_ind` (`trigger_k(i,t) * TP_k_industry(sw_l1(i,t), t)`).
- Handling: `0.0` when not triggered; industry cells with `< 10` trailing triggers, NULL `sw_l1`, or trailing windows crossing `2021-07-30` SW-L1 boundary -> native `NaN` (LightGBM handles NaN; never interpolate).

## Frozen Arms
1. `C1_POS` (89 features; gate: reproduce `0.11179` `ex_open_limit` IC)
2. `C1_POS+MKT6` (95 features)
3. `C1_POS+MKT6+PATMOM` (105 features — **Primary**, nested vs `C1_POS+MKT6`)
4. `C1_POS+PATMOM` (99 features — descriptive)
5. `C1_POS+MKT6+PATMOM_market_only` (100 features — descriptive)


---

# L7 Module P — Step 2 Results, Anomaly Audit, Parameter Surface & Verdict

- **Run Code SHA256:** `33f93a3fea93` (main Step 2) / `run_step2_surface.py` (descriptive 5-window surface)
- **Data Boundary:** Strictly `<= 2024-12-31` (`test_access = False`, `holdout_access = False`, zero interpolation, B-shares excluded, PIT SW-L1 with zero cross-2021-07-30 straddling).
- **Compute & Audit Trail:** CPU only (`CUDA_VISIBLE_DEVICES=""`), peak RSS `3.81 GiB` (Step 2) / `3.84 GiB` (surface) `<= 5.0 GiB` cap; all `168` LightGBM grid fits (`60` main + `108` surface), `42` fold selections, and `1` backtest suite logged to `D:\quant\research_reframe\research_log\attempts.jsonl` (`trial_family="l7_p2"`). Causality suite `test_step2_causality.py`: **7/7 passed**.
- **C1_POS Reproduction Gate:** **PASSED** — reproduced `ex_open_limit` pooled 672-day IC = `0.111787` vs reference `0.111787` (`|diff| = 0.0`, `max_pred_diff = 0.0` across all 3 folds vs frozen L5 `POS`).

---

## 1. Verified Net Backtest Returns (`decision_v3.py`, V0 & V4, 2022–2024)

Backtested over `720` trading days (`2022-01-12` to `2024-12-31`, `N=50`, `2N` rank buffer, tick-spread P0-1 costs, opening-limit buy blocks, lot rounding, single-sleeve `H=5` for **V0** and `H=10` for **V4**; all cash & PnL accounting identities `< 3.5e-9`). See Section 4 for the forensic audit of the Oct–Nov 2024 Top-50 BSE tail divergence.

### Net Returns Table (ALL 2022–2024, 2022, 2023, 2024)

| Arm | Var | ALL Ann | ALL MDD | ALL Sharpe | 2022 Ann | 2022 MDD | 2022 Sharpe | 2023 Ann | 2023 MDD | 2023 Sharpe | 2024 Ann | 2024 MDD | 2024 Sharpe | Ann TO | Fee Drag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1_POS** | V0 | **+25.00%** | -37.29% | 0.843 | -4.16% | -31.48% | -0.031 | +0.06% | -15.05% | 0.071 | **+102.34%** | -35.62% | 1.694 | 31.88x | 13.93% |
| **C1_POS+MKT6** | V0 | +1.33% | -42.32% | 0.184 | -3.15% | -29.63% | -0.011 | -13.10% | -23.85% | -1.067 | +23.50% | -31.52% | 0.742 | 34.84x | 13.72% |
| **C1_POS+MKT6+PATMOM** | V0 | +8.43% | -37.19% | 0.434 | **+3.38%** | -30.43% | 0.259 | **+1.99%** | -15.09% | 0.214 | +20.78% | -34.93% | 0.687 | 33.35x | 13.26% |
| **C1_POS+PATMOM** | V0 | +0.41% | -38.43% | 0.157 | -4.09% | -32.05% | -0.032 | -2.78% | -15.71% | -0.144 | +8.43% | -34.87% | 0.402 | 31.34x | 13.69% |
| **C1_POS+MKT6+PATMOM_mkt** | V0 | -2.09% | -41.02% | 0.058 | +1.82% | -28.13% | 0.196 | -5.50% | -21.07% | -0.344 | -2.37% | -34.85% | 0.126 | 34.11x | 13.21% |
| **C1_POS** | V4 | **+27.70%** | -39.02% | 0.941 | **+18.48%** | -26.79% | 0.798 | -0.85% | -15.82% | 0.006 | **+76.92%** | -36.94% | 1.480 | 18.30x | 7.95% |
| **C1_POS+MKT6** | V4 | +4.18% | -40.51% | 0.286 | -0.54% | -29.41% | 0.092 | -3.41% | -18.05% | -0.188 | +17.57% | -35.45% | 0.600 | 18.82x | 7.43% |
| **C1_POS+MKT6+PATMOM** | V4 | +8.68% | -38.78% | 0.438 | +7.41% | -27.45% | 0.421 | **+3.26%** | -15.09% | 0.298 | +15.70% | -37.51% | 0.565 | 18.23x | 7.21% |
| **C1_POS+PATMOM** | V4 | +6.10% | -35.46% | 0.354 | +13.87% | -27.01% | 0.656 | +1.29% | -14.00% | 0.162 | +3.74% | -34.92% | 0.288 | 17.78x | 7.85% |
| **C1_POS+MKT6+PATMOM_mkt** | V4 | +6.06% | -41.32% | 0.349 | +14.57% | -24.09% | 0.696 | -0.87% | -15.98% | 0.010 | +5.25% | -37.88% | 0.328 | 18.62x | 7.25% |

*Reference S2 (2022–2023, 478d) and Gross ALL (720d) net/gross summary:*
- **V0 Net S2 (2022–2023):** `C1_POS` `-2.05%` (`Sharpe 0.004`), `C1_POS+MKT6` `-8.32%` (`-0.358`), `C1_POS+MKT6+PATMOM` `+2.67%` (`0.233`), `C1_POS+PATMOM` `-3.43%` (`-0.068`), `C1_POS+MKT6+PATMOM_mkt` `-1.96%` (`-0.002`).
- **V4 Net S2 (2022–2023):** `C1_POS` `+8.27%` (`Sharpe 0.494`), `C1_POS+MKT6` `-2.00%` (`-0.013`), `C1_POS+MKT6+PATMOM` `+5.29%` (`0.363`), `C1_POS+PATMOM` `+7.31%` (`0.458`), `C1_POS+MKT6+PATMOM_mkt` `+6.47%` (`0.421`).
- **Gross ALL (720d):** V0: `C1_POS` `+43.75%`, `+MKT6` `+16.20%`, `+MKT6+PATMOM` `+23.74%`, `+PATMOM` `+15.16%`, `+MKT6+PATMOM_mkt` `+11.61%`; V4: `C1_POS` `+37.79%`, `+MKT6` `+12.22%`, `+MKT6+PATMOM` `+16.69%`, `+PATMOM` `+14.86%`, `+MKT6+PATMOM_mkt` `+14.36%`.

---

## 2. Primary Pre-Registered Test (`ex_open_limit`, 672 Pooled Days)

Nested primary per Rulings 6 & 7 + pre-step-2 architect amendment: `(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)` on `ex_open_limit` (1 of `m=3` members in the combined L7 Holm family `{T, X, P}`; HAC lags = `6`; TOST equivalence bound `±0.004`):

| Measure | Arm A Mean IC | Arm B Mean IC | ΔIC (A − B) | HAC6 SE | HAC6 t | Raw p (2s) | Holm m=3 Bound | TOST p | 90% CI | Fold 2023 (2022) ΔIC (t) | Fold 2024 (2023) ΔIC (t) | Fold 2025 (2024) ΔIC (t) | Conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`ex_open_limit` (Primary)** | 0.10226 | 0.10366 | **-0.00140** | 0.00270 | **-0.52** | 0.6041 | 1.0000 | 0.1677 | `[-0.00584, +0.00304]` | +0.00498 (+2.55) | +0.00174 (+1.49) | -0.01092 (-1.46) | **Null / Inconclusive (fail to reject H0)** |
| `all` (Secondary) | 0.10251 | 0.10392 | -0.00140 | 0.00268 | -0.52 | 0.6013 | — | 0.1667 | `[-0.00582, +0.00301]` | +0.00505 (+2.60) | +0.00175 (+1.51) | -0.01101 (-1.48) | Null / Inconclusive |

**Result:** The pre-registered primary test is **negative and statistically indistinguishable from zero** (`ΔIC = -0.00140`, `HAC6 t = -0.52`, `raw p = 0.6041`, worst-case `m=3` Holm bound `= 1.00`). Moreover, both arms in the nested comparison sit `-0.0081` to `-0.0095` IC **below** the plain `C1_POS` baseline (`0.11179`).

---

## 3. Descriptive Arm Levels, Paired Comparisons & Feature Gain Shares

### 3.1 Arm-Level Pooled & Per-Fold Rank IC (672 Pooled Days; 224 Days/Fold)

| Arm | Features | `ex_open_limit` Pooled (SE, t) | Fold 2023 (2022) | Fold 2024 (2023) | Fold 2025 (2024) | `all` Pooled |
|---|---:|---:|---:|---:|---:|---:|
| `C1_POS` | 89 | **0.11179** (0.00943, +11.85) | 0.11798 | 0.10477 | 0.11261 | 0.11217 |
| `C1_POS+PATMOM` | 99 | 0.11108 (0.00946, +11.74) | 0.11811 | 0.10499 | 0.11014 | 0.11138 |
| `C1_POS+MKT6` | 95 | 0.10366 (0.01002, +10.34) | 0.10426 | 0.08681 | 0.11991 | 0.10392 |
| `C1_POS+MKT6+PATMOM_market_only` | 100 | 0.10288 (0.01005, +10.23) | 0.10626 | 0.09137 | 0.11100 | 0.10306 |
| `C1_POS+MKT6+PATMOM` | 105 | 0.10226 (0.00948, +10.79) | 0.10923 | 0.08855 | 0.10899 | 0.10251 |

### 3.2 Descriptive Paired Comparisons (`ex_open_limit`, HAC6, TOST `±0.004`)

| Comparison | ΔIC | SE | HAC6 t | p (2s) | TOST p | Fold 2023 | Fold 2024 | Fold 2025 | TOST Conclusion (unadj.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `(C1_POS + MKT6) - C1_POS` | **-0.00813** | 0.00384 | **-2.12** | 0.0344 | 0.8587 | -0.01373 (-2.94) | -0.01796 (-3.79) | +0.00730 (+0.84) | **Significant loss** |
| `(C1_POS + PATMOM) - C1_POS` | -0.00071 | 0.00116 | -0.61 | 0.5409 | **0.0022** | +0.00013 (+0.06) | +0.00022 (+0.21) | -0.00247 (-0.95) | **Equivalent / no gain (`\|Δ\|<0.004`)** |
| `(C1_POS + PATMOM) - (C1_POS + MKT6)` [R6 un-nested] | +0.00742 | 0.00392 | +1.89 | 0.0584 | 0.8086 | +0.01386 (+2.78) | +0.01818 (+3.82) | -0.00977 (-1.13) | Inconclusive *(artifact of MKT6 loss)* |
| `(C1_POS + MKT6 + PATMOM_mkt) - (C1_POS + MKT6)` | -0.00078 | 0.00168 | -0.46 | 0.6431 | **0.0280** | +0.00201 (+0.90) | +0.00456 (+1.96) | -0.00891 (-2.58) | **Equivalent / no gain (`\|Δ\|<0.004`)** |
| `(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6 + PATMOM_mkt)` | -0.00062 | 0.00211 | -0.29 | 0.7692 | 0.0547 | +0.00297 (+1.50) | -0.00282 (-1.43) | -0.00201 (-0.36) | Inconclusive *(industry increment ≈ 0)* |
| `(C1_POS + MKT6 + PATMOM) - C1_POS` | **-0.00953** | 0.00275 | **-3.46** | 0.0005 | 0.9777 | -0.00875 (-1.74) | -0.01622 (-3.82) | -0.00362 (-0.77) | **Significant loss** |

*Note:* The un-nested Ruling 6 difference `(C1_POS + PATMOM) - (C1_POS + MKT6) = +0.00742 (t = +1.89)` is **100% an artifact of MKT6 hurting `C1_POS`** (`-0.00813, t = -2.12`) while PATMOM adds `-0.00071` (`TOST p = 0.0022` equivalent to zero). This confirms why the architect's pre-fit nested amendment was essential.

### 3.3 Mean 3-Fold Feature Block Gain Shares

| Arm | L3 (74) | POS (15) | MKT6 (6) | PATMOM_mkt (5) | PATMOM_ind (5) | Mean Best Iter |
|---|---:|---:|---:|---:|---:|---:|
| `C1_POS` | 76.63% | 23.37% | 0.00% | 0.00% | 0.00% | 122.0 |
| `C1_POS+MKT6` | 51.37% | 14.91% | **33.72%** | 0.00% | 0.00% | 96.7 |
| `C1_POS+MKT6+PATMOM` | 55.33% | 13.22% | **28.75%** | 1.96% | 0.74% | 101.7 |
| `C1_POS+PATMOM` | 73.37% | 22.22% | 0.00% | 3.23% | 1.18% | 145.0 |
| `C1_POS+MKT6+PATMOM_market_only` | 52.55% | 13.71% | **32.04%** | 1.71% | 0.00% | 77.0 |

`MKT6` is cross-sectionally constant on every day `t`, yet greedy MSE tree splits allocate **28.8%–33.7% of total split gain** to it (fitting training-period market-regime interactions that fail out-of-sample in 2022–2023), starving stock-specific L3+POS splits. `PATMOM` receives only `1.7%–4.4%` gain share.

---

## 4. Anomaly Audit: Root Cause of the Backtest Return Collapse (+25.0% vs +0.4% / +1.3%)

**Audit Question:** Why did V0 net annualized return collapse from `+25.00%` (`C1_POS`) to `+0.41%` (`C1_POS+PATMOM`) and `+1.33%` (`C1_POS+MKT6`), when `(C1_POS + PATMOM) - C1_POS` had a pooled ΔIC of only `-0.00071`?

### 4.1 Code, Key, Sign & Ledger Integrity Checks — ALL CLEAN (Zero Bugs)

| Check | Result | Evidence |
|---|---|---|
| Key alignment (`date`, `symbol`, `day_id`) | **PASS** | `same_keys=True` across all `5 arms × 3 folds` vs `fold{f}_valid_ref.parquet` (`1,082,508 / 1,163,853 / 1,196,923` rows). |
| Duplicates / dtype / NaNs / Infs | **PASS** | `0` duplicate `(date, symbol)` keys, `Float32`, `0` nulls, `0` NaNs, `0` Infs across all `15` parquets. |
| Sign / orientation & `C1_POS` identity | **PASS** | `C1_POS` matches frozen L5 `fold{f}_POS.parquet` bit-for-bit (`max_diff = 0.00e+00`); all 5 arms have strong positive IC (`0.102–0.112`). |
| Fold stitching & embargo gap days | **PASS** | Identical `672` prediction days (`224/yr`) and identical `48` year-end/year-start embargo gap days across all 5 arms; `720` backtest days (`2022-01-12..2024-12-31`). |
| Identical backtest code path | **PASS** | All 5 arms pass through the exact same `_load_arm_predictions()` -> `decision_v3.run_ledger()` loop; mean positions `49.6–49.8`, all cash/PnL identities `< 3.5e-9`. |
| PATMOM coverage on BSE stocks | **PASS** | `patmom_2020_2024.parquet` covers all `262` BSE symbols in 2024 with `0.00%` market-PATMOM null rate and `<= 0.04%` industry-PATMOM null rate. |

**Conclusion on bugs:** **No bug exists** in predictions, alignment, feature coverage, or `decision_v3.py`. No refit or backtest rerun is warranted; the numbers in `step2_backtest_returns.csv` are genuine.

### 4.2 Top-Tail Divergence Evidence (Overlap, Top-50 & Top-Decile Spreads)

Even with high full-cross-section Spearman correlation (`0.9358` between `C1_POS+PATMOM` and `C1_POS`), the **Top-50 tail diverges sharply**, and virtually the entire divergence occurs in **2024 Sep–Dec (specifically Oct–Nov 2024)**:

| Segment | Arm | Rank Corr vs `C1_POS` | Daily Top-50 Overlap | Daily Top-100 Overlap | Top-50 Mean `hold_resid5` (`ex`) | D10 Mean `hold_resid5` (`ex`) | D10−D1 Spread (`ex`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **ALL (672d)** | `C1_POS` | 1.0000 | 1.000 | 1.000 | **+0.9457%** | **+0.5226%** | **+1.5859%** |
| | `C1_POS+MKT6` | 0.8541 | 0.314 | 0.393 | +0.5505% | +0.3986% | +1.3945% |
| | `C1_POS+MKT6+PATMOM` | 0.8618 | 0.307 | 0.389 | +0.3013% | +0.2761% | +1.2616% |
| | `C1_POS+PATMOM` | 0.9358 | **0.520** | 0.586 | +0.4882% | +0.4004% | +1.4887% |
| | `C1_POS+MKT6+PATMOM_mkt` | 0.8500 | 0.299 | 0.378 | +0.3930% | +0.3333% | +1.3036% |
| **2022 (224d)** | `C1_POS` / `+PATMOM` | 0.9216 | 0.504 | 0.546 | +0.585% / **+0.591%** | +0.573% / +0.544% | +1.742% / +1.734% |
| **2023 (224d)** | `C1_POS` / `+PATMOM` | 0.9677 | 0.629 | 0.702 | +0.293% / **+0.296%** | +0.261% / **+0.280%** | +0.909% / **+0.975%** |
| **2024 Jan–Aug (156d)** | `C1_POS` | 1.0000 | 1.000 | 1.000 | +1.0014% | +0.6069% | +2.1600% |
| | `C1_POS+MKT6` | 0.7982 | 0.272 | 0.328 | +1.0056% | +0.7329% | +2.2814% |
| | `C1_POS+PATMOM` | 0.9159 | 0.435 | 0.501 | +0.5350% | +0.4713% | +2.0567% |
| **2024 Sep–Dec (68d)** | `C1_POS` | 1.0000 | 1.000 | 1.000 | **+4.1575%** | **+1.0257%** | **+1.9854%** |
| | `C1_POS+MKT6` | 0.8471 | 0.276 | 0.351 | +1.3131% | +0.4147% | +1.4677% |
| | `C1_POS+MKT6+PATMOM` | 0.8702 | 0.276 | 0.379 | -0.3302% | -0.2575% | +0.6072% |
| | `C1_POS+PATMOM` | 0.9236 | **0.413** | 0.526 | +0.6763% | +0.1598% | +1.0707% |
| | `C1_POS+MKT6+PATMOM_mkt` | 0.8522 | 0.241 | 0.327 | +0.1481% | +0.0025% | +0.9932% |

### 4.3 Root Cause: The Oct–Nov 2024 BSE (Beijing Stock Exchange) Tail Episode

Isolating **Oct–Nov 2024 (38 trading days out of 720)** accounts for virtually the entire gap:

| Arm | V0 Net ALL (720d) | V0 Net **ex-Oct–Nov 2024** (682d) | V0 Net **Oct–Nov 2024 Cum** (38d) | V4 Net ex-Oct–Nov 2024 | Oct–Nov 2024 Top-50 BSE Share | Oct–Nov 2024 BSE Realized Gross PnL (V0) | Oct–Nov 2024 Main-Board Gross PnL (V0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`C1_POS`** | **+25.00%** | **-1.00%** | **+94.42%** | +6.46% | **56.4%** | **+866,247 RMB** | +134,013 RMB |
| `C1_POS+MKT6` | +1.33% | -10.02% | +38.14% | -4.01% | 13.3% | +172,286 RMB | +196,784 RMB |
| `C1_POS+MKT6+PATMOM` | +8.43% | **+3.66%** | +14.35% | +2.44% | **0.2%** | +16,727 RMB | **+223,559 RMB** |
| `C1_POS+PATMOM` | +0.41% | -4.80% | +15.53% | +0.90% | **6.8%** | +25,676 RMB | +135,174 RMB |
| `C1_POS+MKT6+PATMOM_mkt` | -2.09% | -7.58% | +16.49% | -0.73% | 3.0% | — | — |

1. **Single-episode concentration:** During Oct–Nov 2024, BSE stocks (`~260` names, `<5%` of the universe, `±30%` daily price limits) averaged **`+6.66%` 5-day `hold_resid5`** vs **`-0.36%`** for non-BSE stocks. `C1_POS` surged `+45.02%` in Oct 2024 (`+14.75%` on 2024-10-21 alone) and `+34.07%` in Nov 2024 (`+94.42%` cumulative over 38 days), earning **`+866,247` RMB** gross PnL from BSE alone — **97% of its entire 3-year net profit (`+891,925` RMB)**! Outside those 38 days (`682` days, 95% of the sample), `C1_POS` V0 net annualized return is **`-1.00%`** (actually **trailed** by `+4.66 pp/yr` by `C1_POS+MKT6+PATMOM` at `+3.66%`!).
2. **Why the extra arms did not load onto BSE in Oct–Nov 2024 (two LightGBM mechanisms):**
   - **Fold 2025 grid-selection / leaf-granularity switch:** In Fold 2025, `C1_POS` selected `(num_leaves=63, min_child_samples=200)` (`max_pred = +0.2889`; Oct–Nov BSE p95 = `+0.1145` vs Non-BSE p95 = `+0.0337`), allowing small deep leaves to isolate extreme-return/volatility BSE stocks. Adding `PATMOM` shifted Fold 2025's winning grid cell by just `0.00146` IC (`0.11024` vs `0.10878`) to coarse `(num_leaves=15, min_child_samples=2000)` (`max_pred = +0.1383`, BSE p95 = `+0.0297` < Non-BSE `+0.0336`), and `C1_POS+MKT6+PATMOM` selected `(num_leaves=15, min_child_samples=200)` (`max_pred = +0.1443`, BSE p95 = `+0.0277` < Non-BSE `+0.0612`). Coarse/shallow leaves cannot carve out a `<5%` BSE niche, dropping BSE Top-50 weight from `56.4%` to `6.8%` / `0.2%` while leaving full-universe IC nearly unchanged (`-0.0007`).
   - **MKT6 out-of-distribution regime saturation & tree-capacity diversion:** Even for `C1_POS+MKT6` and `C1_POS+MKT6+PATMOM_mkt` (which both kept `(63, 200)`), MKT6 consumed **38.2%** and **36.7%** of Fold 2025 tree gain. During Oct–Nov 2024, `mkt_ew_ret_20d` exceeded its entire 2020–2023 training maximum (`+20.2%`, reaching `+38.4%`) on **53.8% of days**, and `mkt_ew_vol_20d` exceeded its training maximum (`2.82%`, reaching `4.38%`) on **53.8% of days**, routing >1/3 of splits into extreme-boundary regime leaves and compressing BSE p95 to `+0.0731` / `+0.0452`. Additionally, BSE stocks trigger `P2` (`19.8%` vs `10.0%`), `P5` (`7.5%` vs `4.1%`), and `P6` (`9.9%` vs `5.3%`) at nearly `2×` the market rate, shifting BSE mean scores further down (`-0.050` vs `-0.025`).

---

## 5. Descriptive Parameter Surface: Market-Level `PATMOM_mkt(window)`

Recomputed strictly causal market-level `PATMOM_mkt` (`5` features, `ex_open_limit` trailing payoff, zero interpolation, verified `0.0` diff at `[t-25..t-6]` against frozen `patmom_2020_2024.parquet`) across 5 trailing windows (`[t-15..t-6]`, `[t-25..t-6]` registered, `[t-45..t-6]`, `[t-65..t-6]`, `[t-125..t-6]`). Evaluated on `ex_open_limit` (672 pooled days; HAC6; TOST `±0.004`).

### 5.1 Family A: `C1_POS + PATMOM_mkt(window)` vs `C1_POS` (`0.11179`)

| Trailing Window | Arm IC (`ex`) | ΔIC | HAC6 SE | HAC6 t | p (2s) | TOST p | Fold 2023 (2022) ΔIC (t) | Fold 2024 (2023) ΔIC (t) | Fold 2025 (2024) ΔIC (t) | PAT_mkt Gain% | TOST (`±0.004`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `[t-15..t-6]` (10d) | 0.11170 | -0.00009 | 0.00077 | -0.11 | 0.9095 | 0.0000 | -0.00005 (-0.05) | +0.00026 (+0.23) | -0.00047 (-0.27) | 3.57% | Equivalent / no gain |
| **`[t-25..t-6]` (20d, reg.)** | 0.11085 | -0.00093 | 0.00086 | -1.08 | 0.2788 | 0.0002 | +0.00049 (+0.36) | -0.00042 (-0.33) | -0.00287 (-1.66) | 4.18% | Equivalent / no gain |
| `[t-45..t-6]` (40d) | 0.11282 | +0.00103 | 0.00078 | +1.31 | 0.1888 | 0.0001 | +0.00084 (+0.61) | -0.00086 (-0.67) | +0.00310 (+2.32) | 3.78% | Equivalent / no gain |
| `[t-65..t-6]` (60d) | 0.11089 | -0.00090 | 0.00122 | -0.74 | 0.4608 | 0.0054 | +0.00044 (+0.40) | -0.00103 (-0.54) | -0.00210 (-0.73) | 3.29% | Equivalent / no gain |
| `[t-125..t-6]` (120d) | 0.11026 | -0.00153 | 0.00111 | -1.37 | 0.1705 | 0.0132 | -0.00070 (-0.39) | -0.00206 (-1.47) | -0.00183 (-0.75) | 2.95% | Equivalent / no gain |

### 5.2 Family B: `C1_POS + MKT6 + PATMOM_mkt(window)` vs `C1_POS + MKT6` (`0.10366`)

| Trailing Window | Arm IC (`ex`) | ΔIC | HAC6 SE | HAC6 t | p (2s) | TOST p | Fold 2023 (2022) ΔIC (t) | Fold 2024 (2023) ΔIC (t) | Fold 2025 (2024) ΔIC (t) | PAT_mkt Gain% | TOST (`±0.004`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `[t-15..t-6]` (10d) | 0.10360 | -0.00006 | 0.00154 | -0.04 | 0.9693 | 0.0054 | +0.00090 (+0.51) | +0.00345 (+1.94) | -0.00453 (-1.21) | 0.97% | Equivalent / no gain |
| **`[t-25..t-6]` (20d, reg.)** | 0.10288 | -0.00078 | 0.00168 | -0.46 | 0.6431 | 0.0280 | +0.00201 (+0.90) | +0.00456 (+1.96) | -0.00891 (-2.58) | 1.71% | Equivalent / no gain |
| `[t-45..t-6]` (40d) | 0.10568 | +0.00202 | 0.00121 | +1.67 | 0.0949 | 0.0516 | +0.00230 (+1.41) | +0.00389 (+2.27) | -0.00012 (-0.04) | 1.69% | Inconclusive |
| `[t-65..t-6]` (60d) | 0.10526 | +0.00160 | 0.00171 | +0.94 | 0.3478 | 0.0803 | +0.00141 (+0.76) | +0.00730 (+2.89) | -0.00390 (-1.03) | 1.34% | Inconclusive |
| `[t-125..t-6]` (120d) | 0.10385 | +0.00019 | 0.00126 | +0.15 | 0.8805 | 0.0012 | +0.00032 (+0.21) | +0.00418 (+1.86) | -0.00394 (-1.64) | 1.74% | Equivalent / no gain |

*(Secondary `all` measure results are identical to 4 decimal places; all 5 windows in Family A remain TOST-equivalent to zero with `TOST p <= 0.0164`, and Family B's peak at `[t-45..t-6]` is `+0.00196, t=+1.63, TOST p=0.0442`.)*

### 5.3 Consistency Assessment Across Adjacent Windows

- **No consistent positive plateau exists.** Against `C1_POS`, **4 of 5 windows are negative** (mean ΔIC across the 5 windows = `-0.00048`), **all 5 windows pass TOST equivalence (`|Δ| < 0.004`, `TOST p <= 0.0132`)**, and the lone slightly positive window (`[t-45..t-6]`, `+0.00103, t=+1.31, p=0.189`) is flanked by negative adjacent windows (`-0.00093` at 20d and `-0.00090` at 60d) and negative in Fold 2024 (`-0.00086`).
- **Against `C1_POS+MKT6`,** `0 of 5` windows reach `|t| > 2` (peak `t = +1.67, p = 0.095` at `[t-45..t-6]`; mean ΔIC across 5 windows = `+0.00059`), **all 5 windows are negative in Fold 2025**, and **every `C1_POS+MKT6+PATMOM_mkt(W)` arm (`0.10288–0.10568`) remains `-0.0061` to `-0.0089` IC below plain `C1_POS` (`0.11179`)**. The modest positive values in Fold 2023–2024 merely partially dilute MKT6's split-gain overfitting.

---

## 6. Final Verdict

- **Verdict: REJECT / DO NOT PROMOTE Module P (`PATMOM` and `MKT6` inside LightGBM).**
  1. **Primary pre-registered test fails:** Nested `(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)` on `ex_open_limit` yields `ΔIC = -0.00140` (`HAC6 t = -0.52`, `raw p = 0.6041`, L7 Holm `m=3` bound `= 1.0000`).
  2. **Direct addition to `C1_POS` is statistically equivalent to zero:** `(C1_POS + PATMOM) - C1_POS` yields `ΔIC = -0.00071` (`t = -0.61`, `TOST p = 0.0022 < 0.05` -> equivalent within `±0.004`), confirmed across the entire 10d–120d market-level parameter surface (`5/5` windows TOST-equivalent to zero, `4/5` negative).
  3. **Adding broadcast daily market-state features (`MKT6`) to cross-sectional LightGBM actively degrades IC:** `(C1_POS + MKT6) - C1_POS = -0.00813` (`HAC6 t = -2.12`, `p = 0.0344`) because MSE trees divert `29%–34%` of split gain to regime interactions that fail out-of-sample (and saturate out-of-distribution in Oct–Nov 2024).
  4. **Economic / backtest evidence agrees (with the Oct–Nov 2024 BSE caveat):** Every Step-2 arm underperforms `C1_POS` on both V0 and V4 net annualized return and Sharpe over 2022–2024. The anomaly audit further shows that `C1_POS`'s headline `+25.00%` V0 net return is itself overwhelmingly driven by a 38-day Oct–Nov 2024 BSE surge (`-1.00%` V0 / `+6.46%` V4 outside Oct–Nov 2024), reinforcing L7's emphasis on cost-aware execution (Module E) and explicit exposure control (Module T) rather than adding market-regime or pattern-momentum features into LightGBM.
- **Action:** Close Module P on validation (`<= 2024-12-31`); do **not** advance any Module P arm to the 2025 test year. Retain `C1_POS` as the ranking baseline.
