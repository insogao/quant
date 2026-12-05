# L7 Module E Report: Cost-Aware Execution & Exposure-Ready Ledger (`decision_v3.py`)

- **Spec:** `D:\quant\research_reframe\l7_design\L7_SYNTHESIS_v1.0.md` §2 (Module E, idea `I016`) and Rulings 1 & 3.
- **Inputs:** Frozen `C1_POS` validation predictions (`D:\quant\research_reframe\l5\img\results\predictions\fold{2023,2024,2025}_POS.parquet`, `672` signal days, `720` ledger trading days `2022-01-12`–`2024-12-31`), `N=50`, `1,000,000 RMB` initial capital, 100/200-share lots, `5 RMB` min commission, canonical P0-1 tick half-spread (`max(5bp, 0.5*0.01/open)`), opening-limit buy block, one-price lower-limit sell retry, `carry` valuation (`stale_days=None`).
- **Data & Resource Discipline:** Strictly `<= 2024-12-31` (zero reads `>= 2025-01-01` or `>= 2026-10-01`, asserted on load); zero quote interpolation; CPU-only; elapsed `32.07s`; peak RSS `1.466 GiB` (`<= 5.0 GiB`). `decision_v2.py` (`2619af29ebc5e5b3…`) and `p0/p0_1_tick_cost.py` (`322befed58ecc1f0…`) remain unmodified.

## 1. Returns Table by Execution Variant (V0–V4, `e_t ≡ 1.0`)

Variants: **V0** = `v2` reproduction (`H=5`, `2N=100` buffer); **V1** = widened `3N=150` buffer (`H=5`); **V2** = Gârleanu–Pedersen partial adjustment toward Top-50 (`0.3/day`); **V3** = cost-threshold swap (`H=5`, swap only if `score_in − score_out > c_RT / β_rank`); **V4** = `H10` holding (`H=10`, `2N=100` buffer). Gross (`costfree=True`) and Net (`costfree=False`) are separate compounding trajectories; **Cost Drag (pp/yr)** = `Gross Ann − Net Ann` (compounding drag). Annual turnover is one-way `252 × mean(0.5 × turnover_notional / prev_nav)`. `2022–2023 (Sel.)` (`S2`, 478 days) is the pre-declared selection window; `2024` (242 days) is reported strictly as pseudo-out-of-sample.

| Variant | Period | Days | Gross Ann | Net Ann | Net MDD | Net Sharpe | Annual Turnover | Cost Drag (pp/yr) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V0** | **ALL 2022–2024** | 720 | **+43.75%** | **+25.00%** | -37.29% | **0.843** | 31.88x | 18.75 |
| V0 | 2022–2023 (Sel.) | 478 | +11.17% | -2.05% | -31.48% | 0.004 | 31.13x | 13.22 |
| V0 | 2022 | 236 | +9.83% | -4.16% | -31.48% | -0.031 | 32.74x | 13.99 |
| V0 | 2023 | 242 | +12.50% | +0.06% | -15.05% | 0.071 | 29.57x | 12.44 |
| V0 | 2024 (Pseudo-OOS) | 242 | +138.85% | +102.34% | -35.62% | 1.694 | 33.35x | 36.50 |
| **V1** | **ALL 2022–2024** | 720 | **+44.72%** | **+27.43%** | -35.49% | **0.897** | 28.76x | 17.29 |
| V1 | 2022–2023 (Sel.) | 478 | +12.93% | +0.90% | -30.59% | 0.148 | 27.67x | 12.03 |
| V1 | 2022 | 236 | +11.57% | -1.49% | -30.59% | 0.077 | 29.53x | 13.05 |
| V1 | 2023 | 242 | +14.27% | +3.27% | -13.67% | 0.308 | 25.86x | 11.00 |
| V1 | 2024 (Pseudo-OOS) | 242 | +136.21% | +102.08% | -35.40% | 1.682 | 30.91x | 34.14 |
| **V2** | **ALL 2022–2024** | 720 | **+60.66%** | **+29.75%** | -36.85% | **0.968** | 46.06x | 30.92 |
| V2 | 2022–2023 (Sel.) | 478 | +18.36% | -3.09% | -31.95% | -0.066 | 45.91x | 21.45 |
| V2 | 2022 | 236 | +14.82% | -7.93% | -31.95% | -0.217 | 48.54x | 22.75 |
| V2 | 2023 | 242 | +21.93% | +1.87% | -15.48% | 0.210 | 43.35x | 20.06 |
| V2 | 2024 (Pseudo-OOS) | 242 | +193.78% | +130.89% | -33.49% | 1.969 | 46.34x | 62.89 |
| **V3** | **ALL 2022–2024** | 720 | **+43.83%** | **+31.33%** | -36.02% | **0.982** | 20.49x | 12.50 |
| V3 | 2022–2023 (Sel.) | 478 | +10.90% | +3.15% | -31.33% | 0.254 | 18.12x | 7.75 |
| V3 | 2022 | 236 | +9.20% | +0.60% | -31.33% | 0.156 | 20.45x | 8.60 |
| V3 | 2023 | 242 | +12.58% | +5.70% | -14.52% | 0.488 | 15.85x | 6.88 |
| V3 | 2024 (Pseudo-OOS) | 242 | +140.36% | +111.60% | -35.66% | 1.760 | 25.17x | 28.77 |
| **V4** | **ALL 2022–2024** | 720 | **+37.79%** | **+27.70%** | -39.02% | **0.941** | 18.30x | 10.09 |
| V4 | 2022–2023 (Sel.) | 478 | +16.15% | +8.27% | -26.79% | 0.494 | 18.34x | 7.88 |
| V4 | 2022 | 236 | +28.33% | +18.48% | -26.79% | 0.798 | 19.29x | 9.85 |
| V4 | 2023 | 242 | +5.38% | -0.85% | -15.82% | 0.006 | 17.41x | 6.23 |
| V4 | 2024 (Pseudo-OOS) | 242 | +93.11% | +76.92% | -36.94% | 1.480 | 18.22x | 16.18 |

### 1.1 Explicit Fee Components & Execution Diagnostics (Pooled 2022–2024, Net Tick-Adjusted)

`Fee Drag (pp/yr)` = `252 × mean(daily_cost / prev_nav)` (non-compounded daily fee drain, matching R0's `13.93 pp/yr` for V0/C1).

| Variant | Orders | Closed | Partial Sells | Mean Hold (d) | Retentions | Blocked Buy | Blocked Sell | Small-Lot Skip | Comm (RMB) | Min Prem (RMB) | Stamp (RMB) | Spread (RMB) | Impact (RMB) | Total Fee (RMB) | Wt. RT (bp) | Fee Drag (pp/yr) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V0** | 9,274 | 4,612 | 0 | 7.53 | 2,007 | 34 | 78 | 40 | 34,536 | 12,856 | 65,570 | 144,291 | 120,292 | 377,545 | 43.73 | 13.93 |
| **V1** | 8,340 | 4,145 | 0 | 8.37 | 2,485 | 33 | 78 | 33 | 32,338 | 10,445 | 60,870 | 135,933 | 117,700 | 357,286 | 44.19 | 12.69 |
| **V2** | 13,086 | 6,518 | 0 | 5.22 | 0 | 93 | 130 | 101 | 50,705 | 16,695 | 96,794 | 219,694 | 193,337 | 577,225 | 45.54 | 20.88 |
| **V3** | 5,926 | 2,938 | 0 | 11.85 | 3,724 | 27 | 34 | 27 | 24,328 | 6,486 | 44,280 | 100,936 | 101,309 | 277,338 | 45.60 | 9.29 |
| **V4** | 5,348 | 2,649 | 0 | 13.00 | 619 | 16 | 40 | 16 | 22,929 | 4,463 | 44,011 | 94,355 | 82,704 | 248,462 | 43.34 | 7.95 |

## 2. Mechanics Tests & Calibration

### 2.1 V0 Reproduction Gate vs L6 R0 (`< 0.1 pp` tolerance)

- **Gate status:** **PASSED** (`max |Δ Net Ann| = 0.000000 pp`, `max |Δ Gross Ann| = 0.000000 pp`, max day-by-day NAV relative difference vs `l6/r0/results/r0_daily.parquet` = `0.000e+00`).

| Basis | Period | V0 Ann | R0 Ann | |Δ Ann| (pp) | |Δ MDD| (pp) | |Δ Sharpe| | |Δ Turnover| |
|---|---|---:|---:|---:|---:|---:|---:|
| `net` | ALL | +25.00% | +25.00% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `net` | S2 | -2.05% | -2.05% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `net` | 2022 | -4.16% | -4.16% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `net` | 2023 | +0.06% | +0.06% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `net` | 2024 | +102.34% | +102.34% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `gross` | ALL | +43.75% | +43.75% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `gross` | S2 | +11.17% | +11.17% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `gross` | 2022 | +9.83% | +9.83% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `gross` | 2023 | +12.50% | +12.50% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `gross` | 2024 | +138.85% | +138.85% | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

### 2.2 V3 Training-Period Score-to-Return Slope Derivation (Strictly `<= 2021-12-31`)

- **Method:** `daily_ols_mean(hold_resid5 ~ cross_rank(hold_resid5)) on training 2020-2021 with label_end <= max_day_id(2021)`.
- **Why this exact conversion is calibrated without validation leakage:** `C1_POS` is trained via L2 regression (`objective='regression'`) to predict `u = cross_rank(hold_resid5) ∈ [-0.5, +0.5]`. Under L2 calibration (`E[u | ŷ] = ŷ`), expected 5-day residual return per unit of predicted score `ŷ` is `β_rank = Cov(hold_resid5, u) / Var(u)`. A swap from outgoing holding `j` to incoming candidate `i` with modeled tick-adjusted round-trip cost rate `c_RT(j, i) = c_sell(j) + c_buy(i)` is executed only when `ŷ_i − ŷ_j > c_RT(j, i) / β_rank`. The same `c_RT(j, i)` hurdle governs V3's gross (`costfree=True`) trajectory so Gross and Net reflect identical swap decisions.
- **Strict training sample:** `2020-01-02` to `2021-12-23` (`480` trading days, `1,993,752` quality stock-days, mean `4,153.6` stocks/day; `max_label_end_used = 485 <= max_day_id_2021 = 485` so zero 2022 open prices enter `hold_resid5`).
- **Estimated slope:** **`β_rank = 0.19904`** return per unit rank (daily median `0.19585`, daily SD `0.02714`, pooled `0.19928`; by training year: 2020 = `0.19352`, 2021 = `0.20471`).
- **Implied rank hurdle:** At R0's C1 weighted round-trip cost (`44.21 bp`), `c_RT / β_rank = 0.02221` rank-score units (evaluated stock-by-stock at each review using exact `fees()`).

### 2.3 Synthetic Exposure Series Integration Test (Mechanics Only — NOT a Strategy Result)

To verify `decision_v3.py`'s exposure mechanics across all five execution modes (V0–V4), we ran a deterministic 6-block synthetic exposure schedule (`1.00 → 0.75 → 0.50 → 0.00 → 0.50 → 1.00`) over 2022–2024. Target per-name value is `e_t · NAV / N`; exposure reductions withhold sale proceeds first, and forced trims trigger only when `actual_exposure > e_t + 0.20` (exiting worst-ranked whole positions until `<= e_t`). No strategy returns are evaluated from this synthetic schedule.

| Variant | Total Trades | Forced Trims | Forced-Trim Days | Cash-Withheld Days | Exposure Top-Ups | Max Cash Id. Err (RMB) | Terminal PnL Err (RMB) | Min Cash (RMB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V0** | 8,758 | 50 | 1 | 8 | 0 | 9.15e-10 | 6.98e-10 | 10,813.10 |
| **V1** | 7,868 | 50 | 1 | 8 | 0 | 6.67e-10 | 1.40e-09 | 13,429.19 |
| **V2** | 12,432 | 41 | 1 | 41 | 40 | 4.77e-10 | 4.66e-10 | 1,904.29 |
| **V3** | 5,528 | 50 | 1 | 8 | 20 | 5.37e-10 | 4.19e-09 | 6,422.45 |
| **V4** | 5,007 | 50 | 1 | 4 | 1 | 7.91e-10 | 1.40e-09 | 21,510.98 |

**Steady-state mean actual exposure (and forced-trim orders in block) across synthetic blocks:**

| Block | Window | Target `e_t` | V0 Mean `e` (Trims) | V1 Mean `e` (Trims) | V2 Mean `e` (Trims) | V3 Mean `e` (Trims) | V4 Mean `e` (Trims) |
|---|---|---:|---:|---:|---:|---:|---:|
| `B1_full_1.00` | 2022-01-01..2022-06-30 | 1.00 | 0.962 (0) | 0.968 (0) | 0.972 (0) | 0.974 (0) | 0.959 (0) |
| `B2_step_0.75` | 2022-07-01..2022-09-30 | 0.75 | 0.706 (0) | 0.709 (0) | 0.719 (0) | 0.704 (0) | 0.711 (0) |
| `B3_half_0.50` | 2022-10-01..2023-03-31 | 0.50 | 0.474 (0) | 0.476 (0) | 0.481 (0) | 0.458 (0) | 0.480 (0) |
| `B4_cash_0.00` | 2023-04-01..2023-05-31 | 0.00 | 0.000 (50) | 0.000 (50) | 0.015 (41) | 0.000 (50) | 0.000 (50) |
| `B5_ramp_0.50` | 2023-06-01..2023-09-30 | 0.50 | 0.473 (0) | 0.475 (0) | 0.473 (0) | 0.475 (0) | 0.452 (0) |
| `B6_full_1.00` | 2023-10-01..2024-12-31 | 1.00 | 0.947 (0) | 0.948 (0) | 0.948 (0) | 0.958 (0) | 0.954 (0) |

### 2.4 Unit Test Suite (`pytest`) & Accounting Audits

- **Pytest (`D:\quant\research_reframe\l7\e\test_decision_v3.py`):** 9/9 passed. Covers cash-withholding reduction with zero forced trims, `> e_t + 0.20` band trigger, `e_t = 0` full-cash liquidation, invalid `e_t` rejection, 100/200-share main/STAR lot rounding, 5 RMB min fee + tick half-spread + stamp duty cutoff, opening-limit buy block & one-price lower-limit sell retry, exact `< 1e-12` V0 equivalence vs `decision_v2 + tick_engine`, V1/V2/V3/V4 mechanics, and strict `<= 2024-12-31` date guard.
- **Accounting closure across all 15 runs (10 main + 5 synthetic):** Every daily open-cash identity error `< 1e-6 RMB`, terminal asset-PnL closure error `< 1e-5 RMB`, `min(cash) >= 0`, `min(nav) > 0`. Logged to `D:\quant\research_reframe\research_log\attempts.jsonl` (`trial_family='l7_e'`, `fits=0`, `test_access=false`, `holdout_access=false`).

## 3. Pre-Declared Variant Selection

- **Fixed selection rule:** Highest net Sharpe on 2022-2023 (S2, 478 trading days); 2024 reported as pseudo-out-of-sample.
- **Selected variant:** **`V4` — H10 holding (H=10, 2N=100 buffer)** (**`validation-selected`**; final verdict deferred to the one-shot test-year check).
  - **2022–2023 (Selection window, 478d):** Net Sharpe = **`0.494`**, Net Ann = **`+8.27%`** (vs V0 Net Sharpe `0.004`, Net Ann `-2.05%`).
  - **2024 (Pseudo-out-of-sample, 242d):** Net Ann = **`+76.92%`**, Net Sharpe = **`1.480`** (vs V0 Net Ann `+102.34%`, Net Sharpe `1.694`).
  - **Pooled 2022–2024 (720d):** Net Ann = **`+27.70%`**, Net Sharpe = **`0.941`** (vs V0 Net Ann `+25.00%`, Net Sharpe `0.843`).

| Rank (2022–2023 Net Sharpe) | Variant | 2022–2023 Net Sharpe | 2022–2023 Net Ann | 2022–2023 Net MDD | 2024 Pseudo-OOS Net Ann | 2024 Pseudo-OOS Net Sharpe | ALL Net Ann | ALL Net Sharpe | ALL Ann. TO | Label |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | **V4** | **0.494** | +8.27% | -26.79% | +76.92% | 1.480 | +27.70% | 0.941 | 18.30x | **validation-selected** |
| 2 | V3 | 0.254 | +3.15% | -31.33% | +111.60% | 1.760 | +31.33% | 0.982 | 20.49x | — |
| 3 | V1 | 0.148 | +0.90% | -30.59% | +102.08% | 1.682 | +27.43% | 0.897 | 28.76x | — |
| 4 | V0 | 0.004 | -2.05% | -31.48% | +102.34% | 1.694 | +25.00% | 0.843 | 31.88x | — |
| 5 | V2 | -0.066 | -3.09% | -31.95% | +130.89% | 1.969 | +29.75% | 0.968 | 46.06x | — |

### Descriptive Notes on Variant Trade-Offs (Non-Overriding)

- **Strict adherence to pre-registered rule:** **`V4` (`H10`, `2N` buffer)** is the **`validation-selected`** pick because it achieves the highest 2022–2023 Net Sharpe (`0.494`, driven primarily by `2022` `+18.48%` net / `-26.79%` MDD while cutting turnover to `18.30x`).
- **Pseudo-OOS (2024) caveat:** In the `2024` pseudo-out-of-sample year, `V4` trails `V0` (`+76.92%` vs `+102.34%` net, Sharpe `1.480` vs `1.694`) because doubling the holding horizon from `H=5` to `H=10` sacrifices gross alpha (`+93.11%` vs `+138.85%` gross in 2024). By contrast, **`V3` (cost-threshold swap)** ranked #2 on 2022–2023 Net Sharpe (`0.254`), preserved 100% of V0's gross return (`+43.83%` vs `+43.75%` pooled), cut turnover by `35.7%` (`31.88x → 20.49x`), beat `V0` in every individual year (`2022`, `2023`, `2024`), and achieved the highest 2024 pseudo-OOS (`+111.60%` net, Sharpe `1.760`) and pooled 2022–2024 (`+31.33%` net, Sharpe `0.982`) performance. `V4` remains the pre-declared `validation-selected` variant; `V3` is documented here for transparency ahead of any downstream architecture ruling.
- **`V2` (discrete-slot GP `0.3/day`):** Daily 30% adjustment toward Top-50 boosts pooled gross return to `+60.66%` (`1.619` gross Sharpe), but raises annual turnover to `46.06x` (`20.88 pp/yr` daily fee drag, `30.91 pp/yr` compounding cost drag), making it negative on 2022–2023 (`-3.09%` net, Sharpe `-0.066`).
