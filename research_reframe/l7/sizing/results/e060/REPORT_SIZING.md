# L7 SIZING v0.2 (`I070` / `E060`): Discrete `p/b` Kelly Tilt & Exposure Leg — Report (`REPORT_SIZING.md`)

- **Pre-registration (`PREREG_SIZING.md`) `sha256`:** `f0953fa990ff9dc678bc5a1c7b533301d6ae936cd84231150df28363ff01c577`
- **Discovery:** `2014-01-02..2021-12-31 (2013 calibration-only)`; **Replication:** `2022-01-04..2024-12-31` (hard cap `<= 2024-12-31`).
- **Verdicts (`m = 3`, `B1`/`B2` spent as `FAILED_STAGE0`):** **`A1`: `FAIL_CLOSED`** (`2/4`), **`B1`: `FAIL_CLOSED (FAILED_STAGE0)`**, **`B2`: `FAIL_CLOSED (FAILED_STAGE0)`**.
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

## 1. Opening Returns Table (`2014–2021`, `EXEC_V2_USER_FEE` Primary)
| Book / Benchmark | LogG (%) | MDD (%) | Calmar | Sharpe | Ulcer (%) | TO | Mean Exp | Min Exp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `V0_EW` | 31.289 | -39.807 | 0.923 | 1.456 | 9.692 | 12.061 | 0.9135 | 0.7294 |
| `InvVar` | 27.798 | -31.049 | 1.032 | 1.522 | 7.278 | 9.447 | 0.7899 | 0.3266 |
| `A1` | 31.945 | -31.179 | 1.207 | 1.554 | 7.51 | 17.763 | 0.8743 | 0.3269 |
| `A1_canonical` | 31.843 | -31.16 | 1.203 | 1.549 | 7.555 | 17.756 | 0.8743 | 0.3264 |
| `A1_vwap5` | 31.23 | -31.927 | 1.148 | 1.521 | 7.721 | 17.638 | 0.8743 | 0.3336 |
| `A1_nearlimit50` | 29.477 | -29.893 | 1.147 | 1.452 | 7.479 | 17.267 | 0.8708 | 0.2788 |
| `B_dyn` | 22.64 | -28.278 | 0.899 | 1.541 | 4.908 | 20.218 | 0.5538 | 0.266 |
| `EW_Universe_Net` | 17.077 | -54.095 | 0.344 | 0.726 | 29.012 | None | 1.0 | 1.0 |
| `EW_MicroCap_Q1_Net` | 38.621 | -51.135 | 0.922 | 1.512 | 14.863 | None | 1.0 | 1.0 |
| `Const(e_bar)` | 18.309 | -18.017 | 1.115 | 1.554 | 4.155 | None | 0.5538 | 0.5538 |

## 2. Primary `A1` Scorecard (`Holm m = 3`, `B1`/`B2` Spent)
| Check | Estimate | Statistic | Threshold | Pass |
|---|---:|---|---|:---:|
| `A1 − V0_EW` (`ΔLogG`, Holm `m=3`) | `+0.656 pp/yr` | `t=0.297`, `p_joint=0.38392`, **`p_Holm=1.0`** | `p_Holm < 0.05` | False |
| `A1 − InvVar` (control) | `+4.147 pp/yr` | `t=2.184`, `p_joint=0.0162` | `> 0 & p < 0.05` | True |
| `ex-2015` (`A1 − V0_EW`) | `+1.189 pp/yr` | `t=0.658` | `> 0` | True |
| Calmar non-degradation | `1.207` vs `0.923` | — | `A1 >= V0` | True |
| `2022–2024` no-reversal (all 3 lenses) | — | — | `ΔLogG >= 0 & t > -1` | False |

- **Blinded `MDE80` (`A1 − V0_EW`):** `5.489 pp/yr`.

### 2.1 Replication `2022–2024` Lenses (`A1 − V0_EW`)
| Lens | Days | `ΔLogG` (pp/yr) | HAC `t` | `p_joint` | Pass |
|---|---:|---:|---:|---:|:---:|
| `Full` | 726 | `-1.229` | `-0.540` | 0.73285 | False |
| `ex-BSE` | 726 | `+0.175` | `+0.081` | 0.46911 | True |
| `ex-2024-09..11` | 668 | `-0.810` | `-0.344` | 0.65747 | False |

### 2.2 Fee & Execution Lenses (`2014–2021`, `A1 − V0_EW`)
| Lens | `ΔLogG` (pp/yr) | HAC `t` | `p_joint` |
|---|---:|---:|---:|
| `user_fee (primary)` | `+0.656` | `+0.297` | 0.38322 |
| `canonical_exec_v2` | `+0.752` | `+0.342` | 0.3662 |
| `vwap5_user_fee` | `+0.214` | `+0.096` | 0.46427 |
| `nearlimit50_crn_user_fee` | `+0.766` | `+0.324` | 0.37289 |

## 3. Per-Year Discovery (`2014–2021`) & Drawdown Windows
| Year | V0 LogG (%) | InvVar LogG (%) | A1 LogG (%) | `A1 − V0` (pp) | V0 MDD (%) | A1 MDD (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 2014 | 45.542 | 42.143 | 42.694 | `-2.848` | -8.124 | -7.742 |
| 2015 | 88.721 | 88.304 | 85.647 | `-3.074` | -39.807 | -31.179 |
| 2016 | 22.108 | 23.61 | 29.33 | `+7.222` | -21.97 | -18.82 |
| 2017 | 18.33 | 13.408 | 21.607 | `+3.277` | -17.796 | -16.118 |
| 2018 | -8.435 | -8.895 | 2.953 | `+11.388` | -28.722 | -25.398 |
| 2019 | 32.07 | 25.418 | 24.92 | `-7.150` | -14.281 | -16.197 |
| 2020 | 17.059 | 11.452 | 16.959 | `-0.100` | -13.027 | -12.127 |
| 2021 | 34.652 | 26.664 | 31.22 | `-3.432` | -10.711 | -11.658 |

### 3.1 Drawdown Windows (`2015-06..09`, `2016-01`, `2018`)
- **2015-06..09:** `V0_EW`: cum=-22.35% / MDD=-39.807% / Ulcer=25.243%, `InvVar`: cum=-16.07% / MDD=-31.049% / Ulcer=17.558%, `A1`: cum=-16.31% / MDD=-31.179% / Ulcer=17.491%, `B_dyn`: cum=-14.06% / MDD=-28.278% / Ulcer=15.528%
- **2016-01:** `V0_EW`: cum=-23.41% / MDD=-21.97% / Ulcer=13.639%, `InvVar`: cum=-18.62% / MDD=-18.035% / Ulcer=10.401%, `A1`: cum=-18.8% / MDD=-18.82% / Ulcer=10.411%, `B_dyn`: cum=-12.27% / MDD=-12.168% / Ulcer=6.856%
- **2018:** `V0_EW`: cum=-8.12% / MDD=-28.722% / Ulcer=13.417%, `InvVar`: cum=-8.54% / MDD=-22.091% / Ulcer=10.733%, `A1`: cum=3.01% / MDD=-25.398% / Ulcer=11.168%, `B_dyn`: cum=1.11% / MDD=-13.707% / Ulcer=5.113%

## 4. Descriptive Leg B (`FAILED_STAGE0` — Not Primary)
- Mean exposure `ē = 0.5538`, min exposure `= 0.266`.
- `B1 (B_dyn − Const(ē))`: `+4.331 pp/yr` (`t=1.978`, `p_joint=0.04079`).
- `B2 (ΔUlcer improvement vs Const(ē))`: `-0.753%` (`p_boot=0.95861`).
- `ExpShuffle (B=500)`: `p_logg=0.002`, `p_ulcer=0.9082`.

## 5. Secondary Surface (`M_sec = 14`, Descriptive Romano–Wolf)
| Variant | Ref | LogG (%) | MDD (%) | Calmar | TO | `ΔLogG` (pp) | `t` | `p_joint` | RW `p_adj` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S01_k20` | `V0_EW` | 30.229 | -30.697 | 1.15 | 24.734 | `-1.060` | `-0.412` | 0.67316 | 0.95852 |
| `S02_k100` | `V0_EW` | 32.425 | -31.174 | 1.229 | 11.844 | `+1.136` | `+0.629` | 0.26457 | 0.64168 |
| `S03_cap2` | `V0_EW` | 31.7 | -31.181 | 1.196 | 17.757 | `+0.411` | `+0.188` | 0.42729 | 0.83558 |
| `S04_cap5` | `V0_EW` | 31.969 | -31.179 | 1.208 | 17.755 | `+0.680` | `+0.308` | 0.38531 | 0.7961 |
| `S05_sunk_exit` | `V0_EW` | 10.824 | -64.369 | 0.178 | 5.915 | `-20.466` | `-5.472` | 1.0 | 1.0 |
| `S06_addon_dip` | `V0_EW` | 29.428 | -33.683 | 1.016 | 29.146 | `-1.861` | `-0.824` | 0.8026 | 0.98101 |
| `S07_addon_dip_noband` | `V0_EW` | 29.567 | -34.715 | 0.991 | 30.496 | `-1.722` | `-0.766` | 0.7901 | 0.97651 |
| `S08_n2_only` | `V0_EW` | 35.123 | -36.281 | 1.16 | 11.697 | `+3.834` | `+1.394` | 0.08169 | 0.33783 |
| `S09_l1_n2_avg` | `V0_EW` | 33.255 | -31.056 | 1.27 | 11.254 | `+1.966` | `+0.892` | 0.2004 | 0.56272 |
| `S10_floor0` | `Const(0.55)` | 22.64 | -28.278 | 0.899 | 20.218 | `+4.331` | `+1.978` | 0.04298 | 0.14293 |
| `S11_floor50` | `Const(0.55)` | 22.639 | -28.278 | 0.898 | 20.218 | `+4.328` | `+1.978` | 0.04298 | 0.14293 |
| `S12_literal_c` | `V0_EW` | 31.703 | -31.385 | 1.189 | 14.562 | `+0.414` | `+0.207` | 0.41829 | 0.83558 |
| `S13_half_kelly_ew` | `V0_EW` | 32.38 | -31.741 | 1.205 | 11.84 | `+1.091` | `+0.619` | 0.26807 | 0.64818 |
| `S14_cap300k` | `V0_EW` | 31.878 | -25.185 | 1.491 | 16.451 | `+0.589` | `+0.186` | 0.42679 | 0.83558 |

## 6. Explicit Add-on-Dip Diagnostic (`S06_addon_dip − A1`)
- `ΔLogG(S06 − A1)`: `-2.517 pp/yr` (`t=-2.181`, `p_joint=0.9924`); TO `29.146x` vs `17.763x`.
- Topped-up losers diagnostic: `{'n_events': 2031, 'mean_fwd5_pct': 1.17, 'mean_fwd20_pct': 3.059, 'win_rate_5d': 0.5733, 'win_rate_20d': 0.5662}`.

## Architect review

> **A1 (p/b Kelly tilt): primary fails.** ΔLogG is +0.66 pp/yr (t = 0.30; MDE80 is 5.5 pp, so the test is underpowered), and replication Full is −1.2.
>
> **A1 descriptive (not a claim).** At the same growth, drawdown is smaller: MDD −31.2% vs −39.8%, Ulcer 7.5 vs 9.7, Calmar 1.21 vs 0.92. Part of this comes from lower mean exposure (0.87 vs 0.91). A1 beats InvVar by +4.1 pp (t = 2.2).
>
> **Leg B failed Stage 0 and is descriptive only.** B_dyn beats Const(ē) by +4.3 pp/yr (t = 2.0; exposure-shuffle p = 0.002), and the gain comes in 2016-01 and 2018. That is inconsistent with Stage 0's lack of 5-day predictability. It is a lead only, and the 2025 one-shot is the only clean place to test it.
>
> **Secondary.** The sunk-cost model exit (S05) is disastrous: −20.5 pp/yr, t = −5.5. The rank-buffer exit stays. Add-on-dip (S06) hurts: −1.9 pp, higher turnover, and a deeper MDD (−33.7%). Do not top up losers.
