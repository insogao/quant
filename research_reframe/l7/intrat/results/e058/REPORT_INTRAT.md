# L7 INTRAT (I069 / E058): Intraday T on Held Module B Positions — Report

- **Generated:** `2026-12-08T19:10:50`
- **Spec:** `L7_INTRAT_SYNTHESIS_v0.2.md` (primary cost basis: `0.85‱` per side, no minimum fee `免五`, `0.1%→0.05%` stamp, `0.001%` transfer, `decision_v3` tick spread & impact).
- **Spans:** Discovery `2013–2021` (`<= 2021-12-31`), Replication `2022–2024` (`<= 2024-12-31`, IND1 §0 contamination applies).
- **Primary test unit:** Daily coupled book log-return increment `Δg_d`; `p_joint = max(HAC(10), StationaryBoot(block=20, B=5000))`; Holm `m = 2`.

## 1. Model M Predictability Diagnostics (All Eligible vs Held-Only)

| Span | Slice | Daily RankIC | HAC t | Uncond E[y] bp | Calib E[y-ŷ] bp | High-Before-Low AUC (-ŷ) | HBL AUC (R) |
|---|---|---:|---:|---:|---:|---:|---:|
| `discovery` | `all_eligible` | 0.07225 | 27.646 | 0.568 | -3.138 | 0.5418 | 0.5306 |
| `discovery` | `held_only` | 0.06396 | 18.38 | 3.664 | -3.267 | 0.5398 | 0.5275 |
| `replication` | `all_eligible` | 0.03606 | 9.217 | -3.328 | -2.644 | 0.5304 | 0.5156 |
| `replication` | `held_only` | 0.03336 | 5.975 | -1.428 | -3.569 | 0.5362 | 0.5176 |

## 2. Primary Results: Yearly Δlog-growth Increment to Module B (pp/yr)

| Signal | Disc Full (pp/yr) | HAC t | Holm p_joint | ex-2015 | 2019–2021 | ΔMDD (pp) | Placebo p | MDE80 (pp/yr) | Rep Full | Rep ex-BSE | Rep ex-ep | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R_fade` | -2.1643 | -1.6377 | 1.0 | -2.4178 (t=-1.7555) | 1.5427 (t=0.6043) | 3.6795 | 1.0 | 0.2002 | -6.2668 | -6.0617 | -7.6685 | **FAIL_CLOSED** |
| `M_primary` | -0.8171 | -0.4479 | 1.0 | -0.5266 (t=-0.3199) | 2.8911 (t=2.093) | 4.2152 | 0.7046 | 0.1055 | 2.503 | 2.6055 | 3.32 | **FAIL_CLOSED** |
| `Always_T` | -186.1497 | -0.9254 | n/a | -44.3006 (t=-0.2723) | -27.9394 (t=-2.5193) | 58.3199 | n/a | n/a | -475.978 | n/a | -508.4222 | **BASELINE** |

## 3. Trade Activity, Costs, Restore Failures, & Lot Skips (Discovery)

| Signal | Trades/day | Hit Rate | Mean Gross (bp) | Mean Net (bp) | RT Cost (bp) | Cost Share | Restore Fails | Fail Net (RMB) | Lot Skip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R_fade` | 4.60 | 45.0% | -15.75 | -54.97 | 43.53 | 290.5% | 895 (8.90%) | -3,265,611 | 0.00% |
| `M_primary` | 5.72 | 43.9% | -1.08 | -35.79 | 38.66 | 513.9% | 337 (2.70%) | -964,147 | 0.00% |
| `Always_T` | 36.26 | 40.3% | -15.50 | -53.00 | 41.02 | 354.1% | 2119 (2.67%) | -7,812,287 | 0.00% |

## 4. Era & Exchange Breakdown (SZ-only, SH pre/post 2018-08-20)

| Signal | SZ-only (pp/yr) | SH pre-2018-08-20 (pp/yr) | SH post-2018-08-20 (pp/yr) |
|---|---:|---:|---:|
| `R_fade` | -1.1765 (t=-1.4283) | -1.3918 (t=-3.033) | -0.0368 (t=-0.0407) |
| `M_primary` | -0.4771 (t=-0.4145) | -0.8749 (t=-0.9312) | 0.5916 (t=1.201) |

## 5. Secondary Arms (Romano–Wolf Stepdown, K = 22, Descriptive)

| Secondary Arm | Disc Full (pp/yr) | HAC t | RW p-value | Trades/day | Mean Net (bp) | ΔMDD (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `R_fan_t` | -2.8531 | -4.9372 | 1.0 | 3.09 | -21.77 | 0.8484 |
| `M_fan_t` | -2.6691 | -4.2832 | 1.0 | 4.08 | -7.15 | 2.2426 |
| `R_t0945` | -3.0615 | -1.7242 | 0.998001 | 4.93 | -66.10 | 5.8833 |
| `M_t0945` | -1.1556 | -0.4503 | 0.982009 | 5.31 | -52.88 | 6.7741 |
| `R_t1030` | -1.5697 | -1.4613 | 0.997001 | 3.84 | -53.81 | 2.394 |
| `M_t1030` | -0.7271 | -0.5458 | 0.984508 | 5.20 | -26.83 | -0.9644 |
| `R_f05` | -1.2587 | -2.0553 | 1.0 | 5.85 | -48.77 | 1.5619 |
| `M_f05` | -0.4883 | -0.5147 | 0.984508 | 7.54 | -32.22 | 1.6198 |
| `R_lim_0p5` | -2.2104 | -1.5399 | 0.997001 | 4.60 | -54.11 | 4.2884 |
| `M_lim_0p5` | -1.2372 | -0.6977 | 0.984508 | 5.72 | -43.86 | 7.0924 |
| `R_lim_1p0` | -2.1913 | -1.6004 | 0.998001 | 4.60 | -53.16 | 3.878 |
| `M_lim_1p0` | -1.0506 | -0.6573 | 0.984508 | 5.72 | -40.09 | 5.3383 |
| `R_cost_min5_2p5bp` | -2.3044 | -1.5967 | 0.998001 | 4.60 | -58.94 | 4.0548 |
| `M_cost_min5_2p5bp` | -0.7944 | -0.4429 | 0.982009 | 5.20 | -38.60 | 3.6734 |
| `R_cost_stamp_5bp` | -1.9619 | -1.6863 | 0.998001 | 4.60 | -49.97 | 3.2127 |
| `M_cost_stamp_5bp` | -0.788 | -0.4338 | 0.982009 | 6.38 | -31.00 | 4.9189 |
| `R_arrival_px` | -2.477 | -1.6775 | 0.998001 | 4.60 | -59.94 | 3.9782 |
| `M_arrival_px` | -0.8466 | -0.4528 | 0.982009 | 5.72 | -35.05 | 3.9527 |
| `R_nearlimit50` | -2.1463 | -1.6533 | 0.998001 | 4.60 | -54.40 | 3.5084 |
| `M_nearlimit50` | -0.7929 | -0.4388 | 0.982009 | 5.71 | -35.19 | 4.1165 |
| `R_mom` | -1.4977 | -1.2782 | 0.996002 | 3.94 | -58.13 | 3.7177 |
| `M_rank10` | -1.0517 | -2.1987 | 1.0 | 3.21 | -30.41 | 0.59 |
