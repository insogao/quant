# L7 IND1 Part D (`I050` / `E051`) — CB→Stock Lead Study (`2020–2024`)

> **Protocol (verbatim):** 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

- **Verdict:** **`PASS_CANDIDATE`** — Primary two-way t=+4.03 (PASS >3), 5/5 years same sign (PASS), ex-2021..22 t=+3.42 (PASS), ex-BSE t=+4.03 (PASS), ex-ep t=+3.53 (PASS).
- **Pre-registration:** [`PREREG_D.md`](file:///D:/quant/research_reframe/l7/ind1/PREREG_D.md) (frozen before run; primary 1 of `m = 4` IND1 Holm primaries; Romano–Wolf stepdown across all 7 declared specs).
- **Hard date cap:** `<= 2024-12-31` verified on ALL stock daily, minute (`2020–2024`), and CB loads (`cb_research.config.END = '2024-12-31'`). `D:\quant\qmt` untouched.
- **Execution baseline:** Canonical **`EXEC_v2`** ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)) + mandatory `VWAP5` (`09:31–09:35`) and `NearLimit50` lenses.
- **Sample (`2020–2024`):** `493,701` stock-days across `1,206` trading days, `790` CB-issuer stocks (`409.4`/day); BS implied vol solved cleanly at `t-1` on `88.9%` of obs (fallback causal `RV60(t-1)` on remaining `11.1%`).
- **Compute / Resources:** CPU-only (`POLARS_MAX_THREADS=10`), elapsed `45.1s`, peak RSS `1.76 GiB`.

## 1. Economic Translation under `EXEC_v2` (+ Mandatory `VWAP5` & `NearLimit50` Lenses, `2022–2024`)

> **A-Share T+1 Settlement Note:** Because China A-shares prohibit same-day (`T+0`) selling of stocks bought at `t+1 open`, a 1-day open-to-close signal can only be traded directly via T+1-legal holding periods (`h >= 1` open-to-next-open, e.g., `D_Lead_H1_M20` / `D_Lead_H5_M20`), or as an intraday timing overlay on existing inventory. Both the theoretical 1-day open-to-close quintiles (`2020–2024`) and T+1-legal `EXEC_v2` ledgers (`2022–2024`, 1M RMB, 242d annualisation) are reported below.

- **Signal orientation used in economic sleeves:** `+1 (long high CB residual)`.

### 1.1 T+1-Legal `EXEC_v2` CB-Issuer Equity Sleeves (`2022–2024`, `M=20`, 1M RMB)

| Sleeve | Exec Spec / Lens | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 | Ann.TO |
|---|---|---|---|---|---:|---:|---:|---:|
| `D_Lead_H1_M20` | `EXEC_v2` | -68.00% / -88.89% / -0.56 | -68.00% / -88.89% / -0.56 | -80.46% / -89.15% / -0.62 | -100.80% | -51.48% | -51.71% | 128.2x |
| `D_Lead_H1_M20` | `EXEC_v2_VWAP5` | -69.41% / -88.99% / -0.56 | -69.41% / -88.99% / -0.56 | -80.38% / -89.13% / -0.62 | -97.06% | -53.91% | -57.25% | 128.3x |
| `D_Lead_H1_M20` | `EXEC_v2_NearLimit50` | -66.88% / -88.41% / -0.55 | -66.88% / -88.41% / -0.55 | -78.96% / -88.69% / -0.62 | -98.97% | -50.31% | -51.36% | 128.1x |
| `D_Lead_H5_M20` | `EXEC_v2` | -21.96% / -59.68% / -0.33 | -21.96% / -59.68% / -0.33 | -31.92% / -58.75% / -0.47 | -27.80% | -17.99% | -20.08% | 18.1x |
| `D_Lead_H5_M20` | `EXEC_v2_VWAP5` | -20.59% / -57.87% / -0.32 | -20.59% / -57.87% / -0.32 | -29.88% / -57.01% / -0.45 | -24.09% | -18.20% | -19.49% | 18.2x |
| `D_Lead_H5_M20` | `EXEC_v2_NearLimit50` | -21.66% / -59.39% / -0.33 | -21.66% / -59.39% / -0.33 | -31.57% / -58.43% / -0.46 | -27.74% | -17.54% | -19.71% | 18.1x |
| `L1_CB_H5_M20` | `EXEC_v2` | +10.41% / -28.10% / +0.39 | +10.41% / -28.10% / +0.39 | +4.00% / -28.10% / +0.15 | -4.28% | +14.05% | +21.46% | 3.1x |
| `L1_CB_H5_M20` | `EXEC_v2_VWAP5` | +9.96% / -28.01% / +0.37 | +9.96% / -28.01% / +0.37 | +3.73% / -28.01% / +0.14 | -4.54% | +13.88% | +20.54% | 3.1x |
| `L1_CB_H5_M20` | `EXEC_v2_NearLimit50` | +10.41% / -28.10% / +0.39 | +10.41% / -28.10% / +0.39 | +4.00% / -28.10% / +0.15 | -4.28% | +14.05% | +21.46% | 3.1x |
| `L1_plus_D_H5_M20` | `EXEC_v2` | +4.77% / -34.14% / +0.14 | +4.77% / -34.14% / +0.14 | -1.70% / -34.14% / -0.05 | +5.91% | +10.35% | -1.94% | 4.9x |
| `L1_plus_D_H5_M20` | `EXEC_v2_VWAP5` | +4.36% / -34.36% / +0.13 | +4.36% / -34.36% / +0.13 | -1.92% / -34.36% / -0.06 | +4.47% | +9.97% | -1.36% | 4.9x |
| `L1_plus_D_H5_M20` | `EXEC_v2_NearLimit50` | +4.77% / -34.14% / +0.14 | +4.77% / -34.14% / +0.14 | -1.70% / -34.14% / -0.05 | +5.91% | +10.35% | -1.94% | 4.9x |

**Standing Benchmarks (`2022–2024`, 726d, from E048 `REPORT.md §8`):** `CSI300` Full `-7.58%` (`ex-ep -14.21%`, MDD `-36.1%`), `CSI500` Full `-8.37%` (`ex-ep -17.51%`, MDD `-39.5%`), `CSI1000` Full `-9.87%` (`ex-ep -21.25%`, MDD `-46.4%`), `EW_Universe_Net` Full `-0.39%` (`ex-ep -12.37%`, MDD `-32.7%`), `EW_MicroCap_Q1_Net` Full `+14.97%` (`ex-ep +1.26%`, MDD `-33.3%`).

### 1.2 Theoretical 1-Day Open-to-Close & `VWAP5`-to-Close Quintiles (`2020–2024`, Gross Before T+1/Costs)

| Portfolio (`2020–2024`) | Mean (bp/day) | Ann. Return (×242) | HAC6 t-stat | Days |
|---|---:|---:|---:|---:|
| Top Quintile (Q5) `open -> close` | +10.36 bp | +25.07% | +2.42 | 1,206 |
| Bottom Quintile (Q1) `open -> close` | +5.63 bp | +13.62% | +1.32 | 1,206 |
| CB-Issuer Equal-Weight `open -> close` | +6.79 bp | +16.44% | +1.71 | 1,206 |
| Long-Short (Q5 − Q1) `open -> close` | +4.73 bp | +11.45% | +2.89 | 1,206 |
| Top Quintile (Q5) `VWAP5 (09:31–35) -> close` | +9.17 bp | +22.20% | +2.31 | 1,206 |
| Long-Short (Q5 − Q1) `VWAP5 -> close` | +1.17 bp | +2.83% | +0.81 | 1,206 |

## 2. Primary Test & Pass-Rule Audit (`D_Primary`: T+1 Open-to-Close, Two-Way Clustered SEs)

| Check | Estimate (`β_D`) | Two-Way SE | Two-Way `t` | Day SE / Firm SE | `p` (2-sided) | `N` (Days / Firms) | Pass Criterion |
|---|---:|---:|---:|---|---:|---|---|
| **Primary (`2020–2024` Full)** | +0.02611 | 0.00648 | **+4.03** | 0.00625 / 0.00439 | 5.659e-05 | 493,054 (1206 / 790) | Requires `|t| > 3.0` |
| Lens: `ex-BSE` | +0.02611 | 0.00648 | **+4.03** | 0.00625 / 0.00439 | 5.659e-05 | 493,054 (1206 / 790) | Same sign, `|t| > 2.0` |
| Lens: `ex-2024-09..11` | +0.02264 | 0.00641 | **+3.53** | 0.00626 / 0.00436 | 0.0004155 | 462,975 (1148 / 790) | Same sign, `|t| > 2.0` |
| Exclusion: `ex-2021..2022` (`2020+23+24`) | +0.03131 | 0.00916 | **+3.42** | 0.00883 / 0.00563 | 0.0006326 | 308,142 (721 / 779) | Same sign, `|t| > 2.0` |
| Null Control: within-day shuffled `r_res(t)` | +0.00128 | 0.00315 | **+0.41** | 0.00311 / 0.00300 | 0.6849 | 493,054 (1206 / 790) | Must be null (`|t| < 2.0`) |

**Per-Year Consistency (`2020–2024`, Requires Same Sign in `>= 4/5` Years):**

| Year | `β_D` (Primary) | Two-Way SE | Two-Way `t` | `p` | `N` (Days / Firms) | Control: `ret(t)` | Control: `overnight_gap(t+1)` |
|---:|---:|---:|---:|---:|---|---:|---:|
| 2020 | +0.00576 | 0.00865 | +0.67 | 0.5054 | 62,559 (238 / 393) | +0.0027 | -0.2694 |
| 2021 | +0.02260 | 0.01362 | +1.66 | 0.09716 | 86,237 (243 / 441) | -0.0013 | -0.2286 |
| 2022 | +0.01546 | 0.01061 | +1.46 | 0.145 | 98,675 (242 / 512) | -0.0126 | -0.3049 |
| 2023 | +0.03198 | 0.01193 | +2.68 | 0.007323 | 120,087 (242 / 588) | +0.0142 | -0.2434 |
| 2024 | +0.07348 | 0.01944 | +3.78 | 0.0001568 | 125,496 (241 / 576) | +0.0256 | -0.2479 |

## 3. Full Romano–Wolf Stepdown Family (Total Declared Specs = `7`) & Microstructure Decomposition

| # | Spec | Description | `β_D` | Two-Way SE | Two-Way `t` | Raw `p` | **RW Adj `p`** | `N` |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `D_Primary` | Primary: lagged BS `Δ_{t-1}`, T+1 open-to-close, winsorized | +0.02611 | 0.00648 | +4.03 | 5.659e-05 | **0.0010** | 493,054 |
| 2 | `D_Alt_RollBeta60` | Alt hedge: 60d rolling OLS `Δ_{t-1}`, T+1 open-to-close | +0.01560 | 0.00594 | +2.62 | 0.008687 | **0.0170** | 469,066 |
| 3 | `D_Alt_BS_SolvedOnly` | Restricted to clean BS-solved eligible CBs (`parity [85,125]`, `call<0.5`) | +0.01406 | 0.00789 | +1.78 | 0.07489 | **0.0689** | 179,530 |
| 4 | `D_Alt_RawUnwinsorized` | Unwinsorized raw `r_res(t)`, T+1 open-to-close | +0.01288 | 0.00490 | +2.63 | 0.008639 | **0.0170** | 493,054 |
| 5 | `D_Alt_RankSignal` | Cross-sectional rank `r_res(t) ∈ [-0.5, +0.5]`, T+1 open-to-close | +0.00120 | 0.00021 | +5.59 | 2.265e-08 | **0.0010** | 493,054 |
| 6 | `D_Alt_Hold5` | 5-day horizon: outcome = `hold_resid5(t)` (`t+1 open -> t+6 open`) | +0.04570 | 0.01397 | +3.27 | 0.001068 | **0.0040** | 490,544 |
| 7 | `D_Secondary_CloseToClose` | **CONTAMINATED (close-noise lead):** outcome = T+1 `close -> close` | +0.07026 | 0.00866 | +8.11 | 4.89e-16 | **0.0010** | 493,054 |

### 3.1 Close-to-Close Contamination Audit (`Close→Close = Overnight Gap + Open→Close`)

- **Close-to-Close (`D_Secondary_CloseToClose`, contaminated):** `β = +0.07026`, two-way `t = +8.11`
- **Overnight Gap (`t close -> t+1 open`, untradeable after `t` close without closing auction):** `β = +0.05952`, two-way `t = +12.28`
- **Open-to-Close (`D_Primary`, tradeable from `t+1 open`):** `β = +0.02611`, two-way `t = +4.03`

## 4. Orthogonality vs `L1_expanding_M` (`2022–2024` CB-Issuer Subset)

| Target (`2022–2024`) | Raw `r_res` RankIC (`t`) | `L1` RankIC (`t`) | **Orthogonal `r_res ⊥ L1` RankIC (`t`)** | Mean `corr(r_res, L1)` |
|---|---:|---:|---:|---:|
| T+1 `open -> close` | +0.0088 (+3.17) | +0.0422 (+6.86) | **+0.0077 (+2.93)** | +0.009 |
| `hold_resid5` (`5d`) | +0.0125 (+4.26) | +0.1048 (+9.97) | **+0.0107 (+3.97)** | +0.009 |

## 5. Verdict & Practical Takeaway

- **Statistical verdict (`PREREG_D.md` pass rule):** **`PASS_CANDIDATE`** (1 of `m = 4` IND1 Holm primaries; raw two-way `p = 5.66e-5`, RW stepdown `p = 0.0010` across all 7 declared specs). The CB→stock residual lead survives all controls (`ret(t)`, `ret5(t)`, `overnight_gap(t+1)`, industry-day FE), has the same positive sign in **5/5 years** (`2020–2024`), strengthens outside `2021–2022` (`t = +3.42`), passes `ex-BSE` (`t = +4.03`) and `ex-2024-09..11` (`t = +3.53`), passes the shuffled null (`t = +0.41`), and is genuinely orthogonal to `L1_expanding_M` (`corr = +0.009`, `orth_IC(hold_resid5 | L1) = +0.0107, t = +3.97`).
- **Economic verdict (`EXEC_v2` + `VWAP5`):** **NOT standalone-tradeable (feature/tie-breaker only).**
  1. Approximately `~62%` of the close-to-close lead (`β = +0.0703, t = +8.11`) is untradeable overnight gap (`β = +0.0595, t = +12.28`).
  2. Of the remaining open-to-close spread (`Q5 − Q1 = +4.73 bp/day, t = +2.89`), **75% decays within the first 5 minutes** (`VWAP5 -> close` drops to `+1.17 bp/day, t = +0.81`).
  3. Under A-share T+1 settlement & `EXEC_v2` costs, standalone sleeves (`D_Lead_H1_M20: -68.0%`, `D_Lead_H5_M20: -22.0%`) and naive 50/50 rank blending with `L1` (`+4.77%` vs `L1_CB +10.41%`) fail on turnover/signal-strength mismatch (`D` 5d IC `+0.0125` vs `L1` `+0.1048`).
  4. **Recommended disposition:** Register `D_Primary` as a **statistical `PASS_CANDIDATE` (low-weight auxiliary feature only)** for eventual one-shot `2025-01..2026-09` testing alongside `L1`/NN features — do **NOT** allocate a standalone book or equal-weight blend to it.

## 6. Architect review

> **Architect review (2026-12-07, verbatim):**
>
> E051 reviewed: I accept the disposition, FEATURE_ONLY.
>
> 1. **The statistical result stands.** The primary has t = 4.03 and passes Holm at the m=4 bar, but this must be confirmed by the final Holm across all four primaries once B and C are done. Keep the label PASS_CANDIDATE until then.
> 2. **Economics.** About 75% of the edge sits in the 09:30 auction, where retail-size orders on the main board and ChiNext are realistically fillable. On BSE they are not. Even so, the standalone sleeves lose to turnover, and the naive blend hurts. So: no standalone book and no blend.
> 3. **Next use.** Log a follow-up idea (`I063`, linked to `I050`). Add `cb_resid_lead` (rank, issuer-only, NaN otherwise, plus an `is_cb_issuer` indicator) as ONE extra feature in a future pre-registered L1 feature-set amendment. It is tested by paired ΔRankIC and EXEC_v2 Module B against L1 on the same folds, on 2022–2024 as dev, and is decided at the 2025 one-shot test. Don't run it now.
> 4. **Reuse.** `cb_pricer.py` and the PIT panel are the base for Part B.
>
> **Final `m = 4` Holm confirmation (2026-12-08, post-`E055`):** With Parts B (`I048`) and C (`I049`) both `FAIL_CLOSED`, Part D (`I050`) is the sole statistical pass in the IND1 `m = 4` Holm family (`p_adj = 0.000226`). Label promoted from `PASS_CANDIDATE` to **`PASS` (statistical)**; economic disposition remains **`FEATURE_ONLY` via `I063`**. See [`IND1_FINAL.md`](file:///D:/quant/research_reframe/l7/ind1/IND1_FINAL.md).

---
*Generated by [`study_d.py`](file:///D:/quant/research_reframe/l7/ind1/study_d.py); machine-readable summary at [`study_d_summary.json`](file:///D:/quant/research_reframe/l7/ind1/results/study_d_summary.json).*
