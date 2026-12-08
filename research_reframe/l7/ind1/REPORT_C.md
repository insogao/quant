# L7 IND1 Part C (`I049` / `E052`) — Theme Contagion Epidemic Model (`2011–2019` Discovery, `2020–2024` Replication)

> **Protocol (verbatim):** 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

- **Verdict:** **`FAIL_CLOSED`** — Discovery 2011–2019 β=+0.00062, two-way t=+2.08 (FAIL >3); 2011–15 t=+0.72 & 2016–19 t=+2.09 (PASS same sign); Replication 2020–24 β=+0.00076, t=+1.49 (FAIL), ex-BSE t=+1.50 (FAIL), ex-ep t=+1.23 (FAIL).
- **Extension budget:** None (per `L7_IND1_SYNTHESIS_v0.2.md` §C: *"There is no extension budget if it fails."*).
- **Pre-registration:** [`PREREG_C.md`](file:///D:/quant/research_reframe/l7/ind1/PREREG_C.md) (frozen before run; primary 1 of `m = 4` IND1 Holm primaries; Romano–Wolf stepdown across all 7 declared specs).
- **Hard date cap:** `<= 2024-12-31` verified on all loads (`assert_le_2024`). `D:\quant\qmt` untouched.
- **Execution baseline:** Canonical **`EXEC_v2`** ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)) + mandatory `VWAP5` (`09:31–09:35`) and `NearLimit50` lenses.
- **Samples:** Discovery `2011–2019` (`5,381,428` uninfected stock-days, `2,185` days, `119` PIT `sw_l2` themes); Replication `2020–2024` (`5,437,042` uninfected stock-days, `1,208` days, `150` PIT `sw_l2` themes).
- **Compute / Resources:** CPU-only (`POLARS_MAX_THREADS=10`), elapsed `132.8s`, peak RSS `2.08 GiB`.

## 1. Economic Translation: Event P&L (`0.2%` RT Cost) & `EXEC_v2` Replication Sleeves

### 1.1 Event P&L (`R_t > 1` & Rising, Uninfected Members, 3-Day Hold, `0.2%` Round-Trip Cost)

| Span | Active Days (%) | Avg Names/Day | Mean 3d Res Net (bp, HAC6 t) | Net 0.2% LogG / MDD / Cal | Gross LogG | Market EW LogG |
|---|---:|---:|---:|---|---:|---:|
| Discovery (`2011–2019`) | 2,174 (99.5%) | 575 | -15.6 bp (-10.50) | -4.60% / -71.69% / -0.06 | +11.45% | +8.21% |
| Sub-period (`2011–2015`) | 1,203 (99.1%) | 472 | -18.6 bp (-7.54) | +4.22% / -54.08% / +0.08 | +20.20% | +18.07% |
| Sub-period (`2016–2019`) | 971 (100.0%) | 701 | -12.0 bp (-9.35) | -15.62% / -59.36% / -0.24 | +0.52% | -4.12% |
| Replication (`2020–2024`) | 1,206 (99.8%) | 1057 | -18.2 bp (-9.91) | -4.83% / -52.92% / -0.09 | +11.28% | +12.19% |

### 1.2 Standalone `EXEC_v2` (+ Mandatory `VWAP5` & `NearLimit50` Lenses) Module B Books (`2022–2024`, `M=100`, 1M RMB)

| Sleeve | Exec Spec / Lens | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 | Ann.TO |
|---|---|---|---|---|---:|---:|---:|---:|
| `C_Rt_H3_M100` | `EXEC_v2` | -14.54% / -48.11% / -0.28 | -14.58% / -48.28% / -0.28 | -23.07% / -47.10% / -0.44 | -15.43% | -15.03% | -13.17% | 28.8x |
| `C_Rt_H3_M100` | `EXEC_v2_VWAP5` | -14.08% / -48.07% / -0.27 | -13.94% / -47.79% / -0.27 | -23.11% / -47.16% / -0.44 | -16.37% | -15.62% | -10.25% | 28.8x |
| `C_Rt_H3_M100` | `EXEC_v2_NearLimit50` | -14.49% / -48.20% / -0.28 | -14.44% / -48.14% / -0.28 | -23.17% / -47.25% / -0.44 | -15.46% | -14.99% | -13.02% | 28.8x |
| `C_Rt_H5_M100` | `EXEC_v2` | -4.47% / -36.68% / -0.12 | -3.83% / -35.68% / -0.11 | -14.73% / -36.68% / -0.37 | -7.69% | -10.85% | +5.13% | 15.3x |
| `C_Rt_H5_M100` | `EXEC_v2_VWAP5` | -3.48% / -35.93% / -0.10 | -2.66% / -35.15% / -0.07 | -13.55% / -35.93% / -0.35 | -6.48% | -10.65% | +6.70% | 15.3x |
| `C_Rt_H5_M100` | `EXEC_v2_NearLimit50` | -4.49% / -36.75% / -0.12 | -3.97% / -35.94% / -0.11 | -14.75% / -36.75% / -0.37 | -7.71% | -10.91% | +5.15% | 15.3x |

**Standing Benchmarks (`2022–2024`, 726d, from E048 `REPORT.md §8`):** `CSI300` `-7.58%` (`ex-ep -14.21%`), `CSI500` `-8.37%` (`ex-ep -17.51%`), `CSI1000` `-9.87%` (`ex-ep -21.25%`), `EW_Universe_Net` `-0.39%` (`ex-ep -12.37%`), `EW_MicroCap_Q1_Net` `+14.97%` (`ex-ep +1.26%`).

## 2. Primary Incremental Test & Pass-Rule Audit (`C_Primary`: Cori `R_t` on `sw_l2`, Two-Way Clustered Day × Theme)

| Span / Check | `β_C` (`R_t` Incremental) | Two-Way SE | Two-Way `t` | Day SE / Theme SE | `p` (2-sided) | `N` (Days / Themes) | Control: `theme_ret3` | Control: `inf_share` | Pass Rule |
|---|---:|---:|---:|---|---:|---|---:|---:|---|
| **Discovery (`2011–2019` Primary)** | +0.00062 | 0.00030 | **+2.08** | 0.00024 / 0.00020 | 0.03757 | 5,355,435 (2175 / 119) | +0.0418 | -0.0058 | Requires `|t| > 3.0` |
| Discovery Sub-period: `2011–2015` | +0.00034 | 0.00047 | **+0.72** | 0.00036 / 0.00031 | 0.4702 | 2,473,729 (1204 / 114) | +0.0391 | -0.0044 | Same sign as discovery |
| Discovery Sub-period: `2016–2019` | +0.00085 | 0.00041 | **+2.09** | 0.00030 / 0.00029 | 0.03637 | 2,881,706 (971 / 93) | +0.0449 | -0.0075 | Same sign as discovery |
| **Replication (`2020–2024` Full)** | +0.00076 | 0.00051 | **+1.49** | 0.00039 / 0.00033 | 0.135 | 5,385,736 (1198 / 150) | +0.0208 | -0.0148 | Same sign, `|t| > 2.0` |
| Replication Lens: `ex-BSE` | +0.00076 | 0.00051 | **+1.50** | 0.00039 / 0.00033 | 0.1347 | 5,259,135 (1198 / 150) | +0.0189 | -0.0142 | Same sign, `|t| > 2.0` |
| Replication Lens: `ex-2024-09..11` | +0.00062 | 0.00051 | **+1.23** | 0.00039 / 0.00033 | 0.2185 | 5,097,780 (1140 / 150) | +0.0267 | -0.0119 | Same sign, `|t| > 2.0` |
| Null Control: within-day shuffled `R_t` (`2011–2019`) | -0.00012 | 0.00012 | **-1.01** | 0.00010 / 0.00009 | 0.3145 | 5,355,435 (2175 / 119) | +0.0435 | -0.0034 | Must be null (`|t| < 2.0`) |

## 3. Full Romano–Wolf Stepdown Family (Total Declared Specs = `7`)

| # | Spec | Description | Disc `2011–2019` `β` (`t`) | **Disc RW `p`** | Rep `2020–2024` `β` (`t`) | **Rep RW `p`** |
|---:|---|---|---:|---:|---:|---:|
| 1 | `C_Primary` | `sw_l2` PIT themes, Cori `R_t`, all uninfected (`n >= 8`) | +0.00062 (+2.08) | **0.1528** | +0.00076 (+1.49) | **0.4256** |
| 2 | `C_ActiveEpidemic` | `sw_l2` PIT themes, Cori `R_t`, active epidemic (`sum_I_7d >= 2`) | +0.00052 (+1.57) | **0.2907** | +0.00062 (+1.16) | **0.6494** |
| 3 | `C_DeltaRt` | `sw_l2` PIT themes, rising `ΔR_t = R_t − R_{t-3}` | -0.00018 (-0.99) | **0.3167** | -0.00008 (-0.27) | **0.7912** |
| 4 | `C_RtRisingFlag` | `sw_l2` PIT themes, indicator `I(R_t > 1 & R_t > R_{t-1})` | +0.00027 (+1.45) | **0.2907** | +0.00034 (+1.00) | **0.6494** |
| 5 | `C_Hawkes` | `sw_l2` PIT themes, Hawkes self-exciting ratio `R_hawkes` | +0.00068 (+2.38) | **0.0819** | +0.00075 (+1.51) | **0.4256** |
| 6 | `C_CorrCluster_Cori` | Monthly 60d corr clusters (`>= 8`), Cori `R_t` | +0.00039 (+1.86) | **0.2338** | +0.00032 (+1.15) | **0.6494** |
| 7 | `C_CorrCluster_Hawkes` | Monthly 60d corr clusters (`>= 8`), Hawkes `R_hawkes` | +0.00044 (+2.13) | **0.1409** | +0.00034 (+1.24) | **0.5944** |

## 4. Orthogonality vs `L1_expanding_M` (`2022–2024` Uninfected Members, 3-Day Target)

| Target (`2022–2024`) | Raw `R_t` RankIC (`t`) | `L1` RankIC (`t`) | **Orthogonal `R_t ⊥ L1` RankIC (`t`)** | Mean `corr(R_t, L1)` |
|---|---:|---:|---:|---:|
| `y_3d_res` (`t+1 open -> t+4 open`) | +0.0001 (+0.03) | +0.1016 (+13.16) | **-0.0007 (-0.15)** | +0.002 |

## 5. Verdict & Implications

- **Statistical verdict (`PREREG_C.md` pass rule):** **`FAIL_CLOSED`** (1 of `m = 4` IND1 Holm primaries; zero extension budget).
  1. On untouched **`2011–2019` discovery** (`5.36M` uninfected stock-days, `2,175` days, `119` PIT `sw_l2` themes), Cori `R_t`'s incremental effect over `theme_ret3`, `inf_count`, `inf_share`, `own_ret5`, and causal size/liq terciles is `β_C = +0.00062`, two-way **`t = +2.08`** (`RW adj p = 0.1528`), failing the `t > 3.0` bar (`2011–2015` is null at `t = +0.72`).
  2. On **`2020–2024` replication** (`5.39M` uninfected stock-days), `C_Primary` falls to `t = +1.49` (`ex-BSE t = +1.50`, `ex-ep t = +1.23`, `RW adj p = 0.4256`), failing the `t > 2.0` bar across every lens.
  3. All 7 declared specs (including `ActiveEpidemic`, `DeltaRt`, `RtRisingFlag`, `Hawkes`, and monthly 60-day `CorrCluster` themes) fail Romano–Wolf significance on both discovery (`RW p >= 0.0819`) and replication (`RW p >= 0.4256`).
  4. On `2022–2024`, `R_t` has zero raw RankIC (`+0.0001, t = +0.03`) and zero orthogonal RankIC vs `L1_expanding_M` (`-0.0007, t = -0.15`).
- **Economic verdict (`0.2%` RT cost & `EXEC_v2`):** Strictly negative across every span and lens (`2011–2019` event 3d net `-15.6 bp, t = -10.50`; `2020–2024` `-18.2 bp, t = -9.91`; standalone `EXEC_v2` `C_Rt_H3_M100 -14.54%`, `C_Rt_H5_M100 -4.47%` underperforming `EW_Universe_Net -0.39%`).
- **Downstream note for `I055`:** Consistent with prior cross-stock spillover failures (`I028`, `I040`, `I043`), epidemic theme contagion (`I049`) is closed with no extension budget. `I055` should not rely on `I049` `R_t` as a sector-ignition likelihood component.

## 6. Architect review

> **Architect review (2026-12-07, verbatim):**
>
> Closed for the SW-L2 industry definition of "theme". The user's 板块 usually means concept boards (概念), which were not tested because we have no PIT concept-membership data. That gap is noted as a data limitation, not as a reason to re-open the study. I055 loses its validated ignition component. It stays parked and is re-assessed only after REARVIEW.

---
*Generated by [`study_c.py`](file:///D:/quant/research_reframe/l7/ind1/study_c.py); machine-readable summary at [`study_c_summary.json`](file:///D:/quant/research_reframe/l7/ind1/results/study_c_summary.json).*
