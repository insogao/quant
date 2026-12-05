# CB-PREM Step 3 Hypothesis Test Report (PREREG v1.0 §§3–5)

- **Generated (UTC)**: `2026-12-03 06:38:08Z` | **Code SHA-256**: `41fcd5f4a099e658...`
- **Binding spec**: `D:/quant/cb_research/CB_PREM_PREREG_v1.0.md` (§§3, 4, 5). Executed strictly in order: **E-H2 → T-H1/T-H2 → T-H3**.
- **Sealed-data enforcement**: Daily data strictly `<= 2026-09-30` (`2020-01-02..2026-09-30`); QMT 1m & Stock 1m strictly `2025-12-01..2026-09-30` (with `2025-10-15..2025-11-30` warm-up only for 20d partial-day turnover). Zero files dated `>= 2026-10-01` were opened or read.
- **Audit log**: Every fit/test appended to `D:/quant/research_reframe/research_log/attempts.jsonl` with `trial_family="cb_prem_step3"`. Prior N=83 Stage 3 DSR tally preserved.

## 1. Tradable Strategy Returns Summary (Net of Costs)

### 1.1 Daily / Multi-Day Strategies (`2020-01..2026-09`; S1: `2020-01..2022-07`, S2: `2022-08..2023-12`, S3: `2024-01..2026-09`)

Cost model: measured one-way half-spread by prior-day `amount_bound` bin (`2.915 / 2.656 / 2.597` bp; fallback `5.0` bp; from `cb_research/costs.py`) + `2.0` bp/side commission (`1×` base and `2×` spread stress). Bonds priced `< 100` excluded up front. Lifecycle exits settled at `effective_exit` (`last_close`).

| Strategy | Family / Role | Cost | ALL Ann. | S1 Ann. | S2 Ann. | S3 Ann. | ALL MDD | ALL Sharpe | S1 Sharpe | S2 Sharpe | S3 Sharpe | Avg Held | Avg Inv. |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eh2_joint_top50_5d` | E-H2 | 1× spread | +14.02% | +37.22% | -5.25% | +7.34% | -17.64% | 0.91 | 1.83 | -0.48 | 0.53 | 32.8 | 93.6% |
| `eh2_joint_top50_5d_2x` | E-H2 | 2× spread | +11.82% | +34.59% | -7.17% | +5.31% | -19.98% | 0.79 | 1.73 | -0.68 | 0.41 | 32.8 | 93.6% |
| `eh2_ma_top50_5d` | E-H2 | 1× spread | +15.84% | +36.61% | -5.86% | +12.24% | -21.03% | 1.06 | 1.90 | -0.56 | 0.85 | 47.6 | 98.4% |
| `eh2_ma_top50_5d_2x` | E-H2 | 2× spread | +13.81% | +34.15% | -7.52% | +10.32% | -23.87% | 0.94 | 1.80 | -0.73 | 0.74 | 47.6 | 98.5% |
| `base_factor_a_top50_5d` | E-H2 Baseline | 1× spread | +16.67% | +40.16% | -6.24% | +11.92% | -21.71% | 1.11 | 2.02 | -0.56 | 0.86 | 50.9 | 97.8% |
| `base_factor_a_top50_5d_2x` | E-H2 Baseline | 2× spread | +15.99% | +39.25% | -6.69% | +11.27% | -22.26% | 1.07 | 1.98 | -0.60 | 0.82 | 50.9 | 97.8% |
| `base_dl50_5d` | E-H2 Baseline | 1× spread | +13.49% | +30.88% | -3.29% | +9.33% | -14.91% | 1.09 | 2.12 | -0.37 | 0.74 | 50.5 | 98.5% |
| `base_dl50_5d_2x` | E-H2 Baseline | 2× spread | +12.94% | +30.08% | -3.64% | +8.85% | -15.59% | 1.05 | 2.07 | -0.41 | 0.71 | 50.5 | 98.5% |
| `base_eq_5d` | E-H2 Baseline | 1× spread | +8.22% | +19.17% | -7.10% | +7.98% | -22.57% | 0.67 | 1.33 | -0.73 | 0.62 | 399.4 | 99.6% |
| `base_eq_5d_2x` | E-H2 Baseline | 2× spread | +8.14% | +19.03% | -7.14% | +7.91% | -22.67% | 0.66 | 1.32 | -0.73 | 0.61 | 399.4 | 99.6% |
| `th1_top_tercile_5d` | T-H1 | 1× spread | -0.27% | +3.90% | -7.62% | +0.03% | -30.03% | 0.04 | 0.33 | -0.90 | 0.06 | 15.3 | 53.2% |
| `th1_top_tercile_5d_2x` | T-H1 | 2× spread | -1.68% | +2.43% | -8.98% | -1.35% | -33.36% | -0.08 | 0.23 | -1.08 | -0.07 | 15.3 | 53.2% |
| `th1_other_starts_5d` | T-H1 Baseline | 1× spread | +4.99% | +14.68% | -7.20% | +3.42% | -21.15% | 0.47 | 1.10 | -0.76 | 0.34 | 32.3 | 80.8% |
| `th1_other_starts_5d_2x` | T-H1 Baseline | 2× spread | +2.73% | +12.28% | -9.32% | +1.21% | -24.63% | 0.29 | 0.94 | -1.01 | 0.16 | 32.3 | 80.8% |
| `th2_early_exit_ep` | T-H2 | 1× spread | +0.88% | +9.53% | -11.55% | +0.25% | -35.20% | 0.13 | 0.62 | -1.21 | 0.09 | 43.2 | 89.9% |
| `th2_early_exit_ep_2x` | T-H2 | 2× spread | -2.02% | +6.59% | -14.31% | -2.67% | -40.33% | -0.07 | 0.46 | -1.53 | -0.12 | 43.2 | 89.9% |
| `th2_hold_end_ep` | T-H2 Baseline | 1× spread | +0.95% | +7.46% | -10.23% | +1.40% | -38.55% | 0.14 | 0.46 | -0.97 | 0.17 | 77.4 | 95.9% |
| `th2_hold_end_ep_2x` | T-H2 Baseline | 2× spread | -0.72% | +5.71% | -11.81% | -0.25% | -41.46% | 0.04 | 0.38 | -1.14 | 0.07 | 77.4 | 95.9% |

*Reference Stage 3 monthly benchmark (`cb_research/reports/STAGE3_SUMMARY.md`, incl. sub-par bonds): `dl50_monthly_clean` ALL `+15.12%`, S1 `+27.43%`, S2 `-3.02%`, S3 `+14.42%`, MDD `-19.56%`, Sharpe `1.12`.*

### 1.2 Intraday Overnight Strategies — T-H3 (`2025-12-01..2026-09-30` Development Window Only, 203 Overnight Sessions)

Cost model: `cb_intraday/core.py:net_bps` (`0.5` bp/side commission + measured half-spread by `t-1` amount bin; `1×` and `2×` spread stress). Signal strictly `<= 14:49`; entry `14:50–14:55 VWAP`; equal-weight active signals capped at 5% single-bond weight (uninvested cash 0%).

| Strategy | Exit Variant | Cost | Window Ann. | Window Total | Max Drawdown | Sharpe | Active Days | Avg Held | Avg Inv. |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `th3_exit_0935_1x` | `next_0935_vwap` | 1× spread | +16.19% | +12.85% | -4.77% | 2.28 | 203/203 | 27.6 | 89.6% |
| `th3_exit_0935_2x` | `next_0935_vwap` | 2× spread | +3.28% | +2.63% | -7.03% | 0.52 | 203/203 | 27.6 | 89.6% |
| `uncond_tail_0935_1x` | `next_0935_vwap` | 1× spread | +9.58% | +7.65% | -3.88% | 1.46 | 203/203 | 334.6 | 100.0% |
| `uncond_tail_0935_2x` | `next_0935_vwap` | 2× spread | -4.01% | -3.24% | -7.12% | -0.61 | 203/203 | 334.6 | 100.0% |
| `th3_exit_1000_1x` | `next_1000_vwap` | 1× spread | +2.18% | +1.76% | -10.06% | 0.26 | 203/203 | 27.6 | 89.6% |
| `th3_exit_1000_2x` | `next_1000_vwap` | 2× spread | -9.18% | -7.46% | -12.69% | -0.89 | 203/203 | 27.6 | 89.6% |
| `uncond_tail_1000_1x` | `next_1000_vwap` | 1× spread | +0.27% | +0.22% | -6.96% | 0.08 | 203/203 | 334.6 | 100.0% |
| `uncond_tail_1000_2x` | `next_1000_vwap` | 2× spread | -12.17% | -9.92% | -13.14% | -1.30 | 203/203 | 334.6 | 100.0% |

### 1.3 Deflated Sharpe Ratio (DSR) Inside Cumulative N=83 + K_new Strategy Tally

Baseline Stage 3 `strategy_selection` tally verified at **N = 83** (daily Sharpe variance = `0.001283`). Adding K = 6 new Step 3 tradable rules yields **N_total = 89** (and `STAGE3_SUMMARY.md` clustered reference `N_eff = 36`).

| New Strategy | Days | Ann. Sharpe | N_total | DSR (N_total iid) | N_eff Ref | DSR (N_eff Ref) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eh2_joint_top50_5d` | 1575 | 0.91 | 89 | 0.0871 | 36 | 0.0759 |
| `eh2_ma_top50_5d` | 1575 | 1.06 | 89 | 0.1634 | 36 | 0.1458 |
| `th1_top_tercile_5d` | 1610 | 0.04 | 89 | 0.0002 | 36 | 0.0001 |
| `th2_early_exit_ep` | 1615 | 0.13 | 89 | 0.0004 | 36 | 0.0003 |
| `th3_exit_0935_1x` | 203 | 2.28 | 89 | 0.7680 | 36 | 0.7599 |
| `th3_exit_1000_1x` | 203 | 0.26 | 89 | 0.1427 | 36 | 0.1368 |

## 2. Hypothesis Family 1 — E-H2 (`(-ε) × trend_up` Daily Interaction, Holm m = 2)

- **Model**: Day-FE panel OLS of 5-day cross-sectional relative bond return (in bps, `T+1 open → T+5 close` full period; `T+1 09:35 VWAP → T+5 close` on QMT `2025-12..2026-09`) on `cheap = -factor_a_eps`, `trend`, `cheap × trend`, controlling for moneyness bucket dummies (`<80`, `100-120`, `120-140`, `>=140`; ref `80-100`), bond's own 5-day reversal (`bond_rev5`), and mechanical call counter (`call_count_window/30`, `call_triggered_mech`). Bonds `< 100` excluded up front; rating dropped.
- **Holm family (m = 2)**: (1) `cheap × trend_joint` (`MA5_slope > 0 & amt5/amt20 > 1.2`) and (2) `cheap × trend_ma` (`MA5_slope > 0`). `vol_only` (`amt5/amt20 > 1.2`) and joint additive decomposition reported separately.

### 2.1 E-H2 Interaction Test Table (Primary Holm m = 2 + Component Breakdown)

| Entry | Segment | Spec | Term | Coef (bp/unit) | Effect (bp/1SD) | Day SE | HAC(5) SE | t (Day) | t (HAC5) | p (HAC5) | **Holm p (m=2)** | N | Days |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T+1_open` | ALL | `joint` | `cheap_x_trend_joint` | +47.94 | +4.62 | 29.96 | 47.44 | +1.60 | +1.01 | 0.3123 | **0.6247** | 592,977 | 1571 |
| `T+1_open` | ALL | `ma_only` | `cheap_x_trend_ma` | -24.90 | -2.40 | 26.65 | 41.80 | -0.93 | -0.60 | 0.5514 | **0.6247** | 592,977 | 1571 |
| `T+1_open` | ALL | `vol_only` | `cheap_x_trend_vol` | +31.43 | +3.03 | 26.69 | 45.07 | +1.18 | +0.70 | 0.4858 | — | 592,977 | 1571 |
| `T+1_open` | S1 | `joint` | `cheap_x_trend_joint` | +152.63 | +18.59 | 49.08 | 78.60 | +3.11 | +1.94 | 0.0526 | **0.1053** | 165,587 | 564 |
| `T+1_open` | S1 | `ma_only` | `cheap_x_trend_ma` | -99.73 | -12.15 | 47.01 | 76.91 | -2.12 | -1.30 | 0.1952 | **0.1952** | 165,587 | 564 |
| `T+1_open` | S1 | `vol_only` | `cheap_x_trend_vol` | +111.86 | +13.62 | 45.70 | 79.49 | +2.45 | +1.41 | 0.1599 | — | 165,587 | 564 |
| `T+1_open` | S2 | `joint` | `cheap_x_trend_joint` | -58.23 | -5.73 | 46.99 | 69.89 | -1.24 | -0.83 | 0.4053 | **0.5412** | 155,140 | 346 |
| `T+1_open` | S2 | `ma_only` | `cheap_x_trend_ma` | +58.56 | +5.77 | 39.89 | 53.06 | +1.47 | +1.10 | 0.2706 | **0.5412** | 155,140 | 346 |
| `T+1_open` | S2 | `vol_only` | `cheap_x_trend_vol` | -70.06 | -6.90 | 40.99 | 64.50 | -1.71 | -1.09 | 0.2781 | — | 155,140 | 346 |
| `T+1_open` | S3 | `joint` | `cheap_x_trend_joint` | -48.87 | -3.69 | 52.24 | 78.42 | -0.94 | -0.62 | 0.5334 | **1.0000** | 272,250 | 661 |
| `T+1_open` | S3 | `ma_only` | `cheap_x_trend_ma` | +7.11 | +0.54 | 43.37 | 65.30 | +0.16 | +0.11 | 0.9133 | **1.0000** | 272,250 | 661 |
| `T+1_open` | S3 | `vol_only` | `cheap_x_trend_vol` | -15.96 | -1.20 | 43.91 | 68.89 | -0.36 | -0.23 | 0.8169 | — | 272,250 | 661 |
| `T+1_0935_VWAP` | QMT_202512_202609 | `joint` | `cheap_x_trend_joint` | -248.22 | -18.00 | 126.29 | 186.46 | -1.97 | -1.33 | 0.1846 | **0.3693** | 63,553 | 199 |
| `T+1_0935_VWAP` | QMT_202512_202609 | `ma_only` | `cheap_x_trend_ma` | -156.02 | -11.32 | 89.94 | 134.05 | -1.73 | -1.16 | 0.2459 | **0.3693** | 63,553 | 199 |
| `T+1_0935_VWAP` | QMT_202512_202609 | `vol_only` | `cheap_x_trend_vol` | -268.84 | -19.50 | 110.04 | 171.11 | -2.44 | -1.57 | 0.1177 | — | 63,553 | 199 |

### 2.2 E-H2 Paired Daily Net Return Difference vs Baselines (`ALL`, `S1`, `S2`, `S3`)

| Strategy | Benchmark | Segment | Days | Mean Diff (bp/day) | Ann. Diff | HAC(5) SE (bp) | t (HAC5) | p (HAC5) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eh2_joint_top50_5d` | `base_factor_a_top50_5d` | ALL | 1575 | -0.86 | -2.17% | 1.52 | -0.57 | 0.5698 |
| `eh2_joint_top50_5d` | `base_factor_a_top50_5d` | S1 | 563 | -0.79 | -2.00% | 3.23 | -0.25 | 0.8058 |
| `eh2_joint_top50_5d` | `base_factor_a_top50_5d` | S2 | 346 | +0.40 | +1.00% | 1.96 | +0.20 | 0.8386 |
| `eh2_joint_top50_5d` | `base_factor_a_top50_5d` | S3 | 666 | -1.57 | -3.97% | 2.09 | -0.75 | 0.4522 |
| `eh2_joint_top50_5d` | `base_dl50_5d` | ALL | 1575 | +0.37 | +0.93% | 1.55 | +0.24 | 0.8108 |
| `eh2_joint_top50_5d` | `base_dl50_5d` | S1 | 563 | +2.19 | +5.51% | 3.33 | +0.66 | 0.5114 |
| `eh2_joint_top50_5d` | `base_dl50_5d` | S2 | 346 | -0.74 | -1.87% | 2.19 | -0.34 | 0.7346 |
| `eh2_joint_top50_5d` | `base_dl50_5d` | S3 | 666 | -0.59 | -1.47% | 2.04 | -0.29 | 0.7749 |
| `eh2_ma_top50_5d` | `base_factor_a_top50_5d` | ALL | 1575 | -0.28 | -0.70% | 1.13 | -0.25 | 0.8050 |
| `eh2_ma_top50_5d` | `base_factor_a_top50_5d` | S1 | 563 | -1.04 | -2.62% | 2.29 | -0.45 | 0.6500 |
| `eh2_ma_top50_5d` | `base_factor_a_top50_5d` | S2 | 346 | +0.14 | +0.35% | 1.54 | +0.09 | 0.9291 |
| `eh2_ma_top50_5d` | `base_factor_a_top50_5d` | S3 | 666 | +0.14 | +0.36% | 1.67 | +0.09 | 0.9310 |
| `eh2_ma_top50_5d` | `base_dl50_5d` | ALL | 1575 | +0.95 | +2.40% | 1.27 | +0.75 | 0.4530 |
| `eh2_ma_top50_5d` | `base_dl50_5d` | S1 | 563 | +1.94 | +4.89% | 2.53 | +0.77 | 0.4440 |
| `eh2_ma_top50_5d` | `base_dl50_5d` | S2 | 346 | -1.00 | -2.53% | 1.91 | -0.52 | 0.6002 |
| `eh2_ma_top50_5d` | `base_dl50_5d` | S3 | 666 | +1.13 | +2.86% | 1.86 | +0.61 | 0.5416 |

## 3. Hypothesis Family 2 — Part T: T-H1 (Entry) & T-H2 (Exit), Holm m = 2

- **Frozen-t0 abnormal premium**: `abn_frozen_t = log(1 + prem_t) - f_{t0}(m_t) = curve_shift_t + idio_resid_t` using daily cross-sectional spline frozen on causal episode start day `t0` (10-trading-day cooldown after causal end `MA5_slope <= 0` for 2 consecutive days; `bond_close >= 100`).
- **Causality enforcement**: T-H1 checks day-2 active status via `consec_nonpos_ma[d=2] < 2` (never peeking at day 3) and uses strictly prior expanding 66.7th percentile (`t_d2 < current_date`, min 60 warm-up). T-H2 uses per-bond trailing 20-session SD of `idio_resid_t` frozen at `t0` (`sigma_t0`) and triggers early exit on first day `d >= 1` (`consec_nonpos_ma[d] < 2`) with `peak_to_date(abn_frozen) - abn_frozen[d] >= 1.0 * sigma_t0`, exiting causally at `d+1`.

### 3.1 Part T Holm Family (m = 2) Primary Summary

| Sample | Hypothesis | Estimate (bp) | Day SE | HAC(5) SE | t (HAC5) | Raw p | **Holm p (m=2)** | N Events | Days |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FULL_2020_2026_open` | **T-H1** | -12.51 | 11.53 | 12.69 | -0.99 | 0.3244 | **0.6488** | 15,330 | 1573 |
| `FULL_2020_2026_open` | **T-H2** | +2.63 | 10.55 | 13.98 | +0.19 | 0.8507 | **0.8507** | 10,209 | 1468 |
| `QMT_202512_202609_0935_vwap` | **T-H1** | +125.17 | 38.01 | 41.94 | +2.98 | 0.0032 | **0.0064** | 1,495 | 196 |
| `QMT_202512_202609_0935_vwap` | **T-H2** | -21.84 | 31.08 | 43.30 | -0.50 | 0.6147 | **0.6147** | 996 | 177 |

### 3.2 T-H1 Detailed Breakdown (by Segment, Controls, Market Curve Shift & Idiosyncratic-Only)

| Entry Mode | Segment | N Top | N Other | Top Mean (1× bp) | Other Mean (1× bp) | Diff Net 1× (bp) | HAC(5) SE | t (HAC5) | Diff 2× (bp) | Controlled Diff (bp) | Controlled t | Idio-Only Diff (bp) | Idio t | Curve Shift Top / Other (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `day3_open_full` | ALL | 4,937 | 10,393 | -7.3 | +5.2 | -12.51 | 12.69 | -0.99 | -12.47 | -20.69 | -1.42 | -15.85 | -1.20 | +0.35 / -0.14 |
| `day3_open_full` | S1 | 1,569 | 3,129 | +22.0 | +38.8 | -16.83 | 25.59 | -0.66 | -16.79 | -13.17 | -0.52 | +12.05 | +0.51 | +0.41 / -0.07 |
| `day3_open_full` | S2 | 1,068 | 2,585 | -29.4 | -23.8 | -5.53 | 16.04 | -0.34 | -5.48 | -23.23 | -1.59 | -35.00 | -2.25 | +0.18 / -0.17 |
| `day3_open_full` | S3 | 2,300 | 4,679 | -17.1 | -1.3 | -15.81 | 19.12 | -0.83 | -15.78 | -37.28 | -1.46 | -27.18 | -1.23 | +0.39 / -0.17 |
| `day3_0935_vwap_qmt` | QMT_202512_202609 | 514 | 981 | +127.9 | +2.7 | +125.17 | 41.94 | +2.98 | +125.21 | +97.08 | +2.86 | +66.02 | +1.92 | +0.52 / -0.18 |

### 3.3 T-H2 Detailed Breakdown (by Segment & Mechanical Call-Counter Controls)

| Entry Mode | Segment | Stratum | N Trig | Mean Diff Net 1× (bp) | Median (bp) | Win% | Day SE | HAC(5) SE | t (HAC5) | p (HAC5) | Call=0 Ctl Intercept (bp) | Ctl t | Call Frac Coef (bp) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `day_open_full` | ALL | ALL_TRIGGERED | 10,209 | +2.63 | +48.7 | 60.9% | 10.55 | 13.98 | +0.19 | 0.8507 | +6.88 | +0.57 | +213.5 |
| `day_open_full` | ALL | call_count == 0 | 8,546 | +2.69 | +40.7 | 60.3% | 9.41 | 11.69 | +0.23 | 0.8183 | NA | NA | NA |
| `day_open_full` | ALL | call_count 1-9 | 634 | +98.75 | +193.0 | 71.1% | 45.87 | 52.74 | +1.87 | 0.0618 | NA | NA | NA |
| `day_open_full` | ALL | call_count >= 10 (forced-call zone) | 1,029 | -57.02 | +118.3 | 59.8% | 36.24 | 45.07 | -1.27 | 0.2063 | NA | NA | NA |
| `day_open_full` | S1 | ALL_TRIGGERED | 2,885 | -21.25 | +53.5 | 58.5% | 18.21 | 26.77 | -0.79 | 0.4277 | -17.76 | -0.76 | +541.3 |
| `day_open_full` | S2 | ALL_TRIGGERED | 2,514 | +37.02 | +51.9 | 63.4% | 12.54 | 18.47 | +2.00 | 0.0458 | +24.71 | +1.46 | +248.0 |
| `day_open_full` | S3 | ALL_TRIGGERED | 4,810 | -1.02 | +45.2 | 61.0% | 18.38 | 22.89 | -0.04 | 0.9646 | +9.74 | +0.52 | -48.7 |
| `0935_vwap_qmt` | QMT_202512_202609 | ALL_TRIGGERED | 996 | -21.84 | +56.2 | 61.7% | 31.08 | 43.30 | -0.50 | 0.6147 | -7.70 | -0.24 | +245.7 |
| `0935_vwap_qmt` | QMT_202512_202609 | call_count == 0 | 730 | -14.65 | +36.9 | 60.8% | 24.26 | 32.09 | -0.46 | 0.6486 | NA | NA | NA |
| `0935_vwap_qmt` | QMT_202512_202609 | call_count 1-9 | 93 | +43.25 | +297.9 | 80.6% | 160.09 | 185.54 | +0.23 | 0.8164 | NA | NA | NA |
| `0935_vwap_qmt` | QMT_202512_202609 | call_count >= 10 (forced-call zone) | 173 | -87.15 | +90.5 | 55.5% | 98.73 | 121.72 | -0.72 | 0.4756 | NA | NA | NA |

### 3.4 T-H2 Portfolio-Level Paired Daily NAV Difference (`th2_early_exit_ep - th2_hold_end_ep`)

| Segment | Days | Mean Diff (bp/day) | Ann. Diff | HAC(5) SE (bp) | t (HAC5) | p (HAC5) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL | 1615 | -0.18 | -0.44% | 1.18 | -0.15 | 0.8818 |
| S1 | 603 | +0.51 | +1.29% | 2.46 | +0.21 | 0.8356 |
| S2 | 346 | -0.62 | -1.56% | 1.61 | -0.38 | 0.7012 |
| S3 | 666 | -0.57 | -1.43% | 1.61 | -0.35 | 0.7233 |

## 4. Hypothesis Family 3 — T-H3 (Tail-Session Overnight, `2025-12..2026-09`, Holm m = 2)

- **Causal timing**: Primary signal computed strictly from bars `<= 14:49` (`MA5_slope_1449 > 0`, `amt5/amt20_1449 > 1.2` on apples-to-apples partial-day cumulative stock turnover, and `eps_1449 < 0` from Factor A cross-sectional model), entering at `14:50–14:55 VWAP` (`mod_min 891..895`, strictly after `14:50:00` and before `14:57–15:00` closing auction). Sensitivity with `<= 14:54` signal → `14:55–14:56 VWAP` entry reported below.
- **Holm family (m = 2)**: (1) next-day `09:35 VWAP` exit (`09:31..09:35`) and (2) next-day `10:00 VWAP` exit (`09:56..10:00`).

### 4.1 T-H3 Primary Test Table (Own Unconditional Baseline, Matched Random-Entry Control & 2× Spread Stress)

| Mode | Exit | N Trades | Active Days | Signal Gross (bp) | Signal Net 1× (bp) | Day SE | HAC(5) SE | t (HAC5) | **Holm p (Net 1×)** | Signal Net 2× (bp) | Uncond. Net 1× (bp) | Excess vs Uncond. (bp) | Excess vs Matched (bp) | Matched HAC SE | Matched t | **Holm p (vs Matched)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `primary_1449_entry1450_1455` | `next_0935_vwap` | 5,608 | 203 | +15.41 | +9.19 | 3.13 | 3.61 | +2.55 | **0.0233** | +3.98 | +3.96 | +4.01 | +1.39 | 2.21 | +0.63 | **0.8638** |
| `primary_1449_entry1450_1455` | `next_1000_vwap` | 5,608 | 203 | +8.25 | +2.03 | 5.27 | 6.17 | +0.33 | **0.7420** | -3.18 | +0.52 | +2.64 | +2.85 | 3.62 | +0.79 | **0.8638** |
| `diag_trend_only_1449` | `next_0935_vwap` | 11,445 | 203 | +18.73 | +12.50 | 3.18 | 4.05 | +3.08 | — | +7.27 | +3.96 | +6.57 | +5.56 | 1.89 | +2.94 | — |
| `diag_trend_only_1449` | `next_1000_vwap` | 11,445 | 203 | +13.00 | +6.78 | 5.34 | 7.13 | +0.95 | — | +1.55 | +0.52 | +5.46 | +5.50 | 3.06 | +1.80 | — |
| `diag_trend_rich_1449` | `next_0935_vwap` | 5,418 | 203 | +20.23 | +14.00 | 3.71 | 4.96 | +2.82 | — | +8.76 | +3.96 | +6.06 | +6.75 | 2.57 | +2.62 | — |
| `diag_trend_rich_1449` | `next_1000_vwap` | 5,418 | 203 | +15.11 | +8.88 | 6.19 | 8.84 | +1.00 | — | +3.64 | +0.52 | +3.30 | +3.37 | 4.03 | +0.84 | — |
| `sens_1454_entry1455_1456` | `next_0935_vwap` | 5,571 | 203 | +16.64 | +10.43 | 3.08 | 3.53 | +2.96 | — | +5.21 | +4.30 | +5.41 | +2.65 | 2.30 | +1.15 | — |
| `sens_1454_entry1455_1456` | `next_1000_vwap` | 5,571 | 203 | +9.75 | +3.54 | 5.26 | 6.13 | +0.58 | — | -1.68 | +0.86 | +4.01 | +4.04 | 3.75 | +1.08 | — |

### 4.2 Measured Single-Trade Return Distribution (Evaluating the '1–2 Points Per Trade' Claim)

| Series | N | Mean (bp) | SD (bp) | P5 | P10 | P25 | Median | P75 | P90 | P95 | Win% | ≥+100bp | ≥+200bp | ≤-100bp | ≤-200bp |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `th3_signal_0935_gross` | 5,608 | +15.4 | 150.1 | -163.7 | -92.0 | -30.3 | +2.9 | +39.5 | +123.0 | +239.6 | 53.2% | 12.6% | 6.0% | 9.2% | 3.7% |
| `th3_signal_0935_net1x` | 5,608 | +9.2 | 150.1 | -169.9 | -98.2 | -36.5 | -3.4 | +33.3 | +116.7 | +233.4 | 47.1% | 11.9% | 5.8% | 9.8% | 3.9% |
| `th3_signal_0935_net2x` | 5,608 | +4.0 | 150.1 | -175.1 | -103.4 | -41.7 | -8.6 | +28.0 | +111.5 | +228.2 | 42.3% | 11.1% | 5.7% | 10.3% | 4.0% |
| `uncond_all_0935_net1x` | 67,930 | +4.0 | 111.1 | -117.9 | -72.7 | -31.2 | -5.4 | +25.1 | +84.1 | +149.9 | 43.9% | 8.3% | 3.3% | 6.4% | 1.8% |
| `th3_signal_1000_gross` | 5,608 | +8.3 | 217.1 | -278.9 | -165.4 | -61.8 | +0.9 | +57.6 | +180.1 | +324.9 | 50.6% | 17.0% | 9.1% | 17.1% | 7.8% |
| `th3_signal_1000_net1x` | 5,608 | +2.0 | 217.1 | -285.1 | -171.6 | -68.0 | -5.4 | +51.3 | +173.9 | +318.7 | 46.6% | 16.1% | 8.8% | 18.3% | 8.2% |
| `th3_signal_1000_net2x` | 5,608 | -3.2 | 217.1 | -290.3 | -176.8 | -73.2 | -10.7 | +46.0 | +168.7 | +313.5 | 43.5% | 15.5% | 8.5% | 19.1% | 8.6% |
| `uncond_all_1000_net1x` | 67,928 | +0.5 | 159.8 | -202.9 | -126.5 | -52.2 | -6.0 | +43.4 | +123.2 | +218.0 | 45.5% | 12.5% | 5.6% | 13.5% | 5.1% |

## 5. Missing-Data Coverage Report (No Fabrication / No Silent Drops)

### 5.1 E-H2 Coverage

| Segment | Total Rows | Excluded (<100) | Eligible (>=100) | Factor-A Valid | Factor-A Cov% | Trend Valid | Trend Cov% | Missing Entry | Entry Cov% | Valid 5d Ret | Mid-Window Exit FFilled |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL | 696,561 | 30,712 | 639,748 | 595,097 | 93.02% | 633,837 | 99.08% | 1,056 | 99.83% | 637,462 | 2,891 |
| S1 | 215,925 | 12,159 | 192,839 | 165,778 | 85.97% | 188,281 | 97.64% | 216 | 99.89% | 192,623 | 827 |
| S2 | 173,435 | 2,929 | 164,173 | 155,244 | 94.56% | 163,840 | 99.80% | 105 | 99.94% | 164,068 | 403 |
| S3 | 307,201 | 15,624 | 282,736 | 274,075 | 96.94% | 281,716 | 99.64% | 735 | 99.74% | 280,771 | 1,661 |
| QMT_0935_VWAP | 71,956 | 394 | 68,407 | 65,125 | 95.20% | 68,092 | 99.54% | 476 | 99.30% | 66,701 | 648 |

### 5.2 Part T Coverage

| Part | Eligible Events | Warmup / Untriggered | Missing Entry | Exit FFilled | Valid Tested |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `T-H1_full_open` | 15,467 | 70 | 67 | 87 | 15,330 |
| `T-H1_qmt_0935_vwap` | 1,498 | 0 | 3 | 17 | 1,495 |
| `T-H2_full_open` | 17,016 | 6,786 | 21 | 58 | 10,209 |
| `T-H2_qmt_0935_vwap` | 1,723 | 710 | 21 | 0 | 992 |

### 5.3 T-H3 Intraday Coverage (`2025-12-01..2026-09-29` Entry Sessions)

| Scope | Eligible Bond-Days | Missing 14:50–14:55 Entry | Entry Cov% | Missing Next 09:35 Exit | Valid 09:35 | Missing Next 10:00 Exit | Valid 10:00 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_intraday_eligible_ge100` | 68,098 | 0 | 100.00% | 168 | 67,930 | 170 | 67,928 |
| `signal_th3_1449` | 5,642 | 0 | 100.00% | 34 | 5,608 | 34 | 5,608 |

## 6. Plain Verdict per Hypothesis

1. **E-H2 (Factor-A residual × trend_up interaction) — REJECTED / NOT SUPPORTED.** Full-period (2020–2026-09, 1,571 days, T+1 open) interaction is statistically null for both joint `trend_up` (+4.62 bp/1SD, HAC t = +1.01, Holm p = 0.6247) and MA-only (-2.40 bp/1SD, HAC t = -0.60, Holm p = 0.6247). A weak pre-reform positive sign in S1 (t = +1.94) flipped negative in both S2 (t = -0.83) and S3 (t = -0.62), and is negative on QMT 09:35 VWAP (t = -1.33). Tradable 5-day E-H2 portfolios underperform plain Factor A on both net return and Sharpe (`eh2_joint_top50_5d` 14.02% / Sharpe 0.91 vs `base_factor_a_top50_5d` 16.67% / Sharpe 1.11; paired diff -2.17%/yr, t = -0.57).

2. **T-H1 (Top-tercile d1–d2 abnormal-premium expansion entry) — REJECTED FULL-PERIOD (SINGLE-REGIME ARTIFACT IN 2026).** Over the full 6.75-year cycle (15,330 causal episodes, 1,573 days, day-3 open), top-tercile abnormal-premium expansion *underperforms* other starts (-12.51 bp net, HAC t = -0.99, Holm p = 0.6488), negative in all three regimes (S1 -16.8 bp, S2 -5.5 bp, S3 -15.8 bp), with tradable annualized return -0.27% vs +4.99% for other starts. On the 10-month QMT 09:35 VWAP window (`2025-12..2026-09`), it shows a large positive spike (+125.17 bp, t = +2.98, Holm p = 0.0064), nearly half of which disappears once market curve shift is removed (idiosyncratic-only +66.0 bp, t = +1.92). Because it fails across S1, S2, and full S3, the 2026 spike is a single-regime valuation-expansion artifact rather than a durable edge.

3. **T-H2 (1-sigma abnormal-premium pullback early exit vs hold to causal end) — REJECTED / NOT SUPPORTED.** Across 10,209 triggered episodes (1,468 days), exiting early at a 1σ pullback adds +2.63 bp net vs holding to causal end (HAC t = +0.19, Holm p = 0.8507), and is negative on QMT 09:35 VWAP (-21.84 bp, HAC t = -0.50, Holm p = 0.6147). Controlling for mechanical call counter leaves the `call_count = 0` intercept null (+6.88 bp, t = +0.57), and the forced-call stratum (`>=10/30`) is negative (-57.0 bp, t = -1.27). Tradable portfolio NAV is flat vs holding to causal end (+0.88%/yr vs +0.95%/yr; worse under 2× spread stress: -2.02% vs -0.72%).

4. **T-H3 (Tail-session 14:50–14:55 VWAP to next-day 09:35 / 10:00 VWAP) — NOT SUPPORTED AS EXCESS ALPHA (DOES NOT BEAT MATCHED CONTROL / 2× STRESS).** On `2025-12..2026-09` (203 overnight sessions, signal strictly `<= 14:49`), next-09:35 exit averages +9.19 bp net (1× spread, HAC t = +2.55, Holm p = 0.0233; 2× spread: +3.98 bp), vs unconditional baseline +3.96 bp and matched random control excess +1.39 bp (HAC t = +0.63, Holm p = 0.8638). Next-10:00 exit averages +2.03 bp net (1× spread, HAC t = +0.33, Holm p = 0.7420; 2× spread: -3.18 bp), with matched random control excess +2.85 bp (HAC t = +0.79, Holm p = 0.8638). The '1–2 points per trade' (100–200 bp) figure is refuted as an expectation: measured medians are -3.4 bp (09:35) and -5.4 bp (10:00), with only 11.9% / 16.1% of trades reaching ≥+100 bp against 9.8% / 18.3% losing ≤-100 bp (P5 = -169.9 / -285.1 bp).
