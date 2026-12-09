# L7 SIZING v0.2 (I070 / E060) — Gate 2: Pre-Unblinding Degeneracy & Stage 0 Report

- **Zero Evaluation Portfolio Returns:** Strictly calibration data, V0 base-book ledger (`EXEC_V2_USER_FEE`), and causal `O_t` ONLY. No Leg A or Leg B portfolio returns were computed.
- **Hard Date Cap:** `<= 2024-12-31` asserted on every frame.

## 1. V0 Trade Ledger & Cross-Span Raw Score Scale Continuity (`EXEC_V2_USER_FEE`)
| Span | Closed Trades | Mean Hold (d) | Median Hold (d) | Gross Win Rate | Raw L1 Mean | Raw L1 Std | Raw L1 Q10 / Q50 / Q90 | V0 TO | V0 User Fees (RMB) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Discovery `2013–2021` | 5,859 | 36.19 | 25.0 | 62.89% | 0.08938 | 0.04629 | `[0.05799, 0.07937, 0.12646]` | 6.369x | 2,567,473.11 |
| Replication `2022–2024` | 859 | 68.05 | 40.0 | 54.71% | 0.08273 | 0.02648 | `[0.0586, 0.07548, 0.11974]` | 2.87x | 39,044.67 |

## 2. Unit Consistency Note on Applying Stock Cost `c_i` Outside Calibration
- `f*_cell = p - (1 - p) / b = (p*w - (1-p)*l) / w = E[r_gross] / w` is dimensionless in units of winning-trade magnitude (`w ≈ 6%–10%`).
- **`exact_net_payoff` (unit-consistent):** `b_net = (w - c_i) / (l + c_i)`, `f*_net = p - (1 - p) / b_net`. Crosses zero iff `E[r_gross] == c_i`.
- **`literal_minus_c` (shorthand in §2):** `f*_cell - c_i = (E[r_gross] - w * c_i) / w`, which scales `c_i` down by `w` (`~12–16x`).
- Both are reported below so the architect can lock the exact formula in `PREREG_SIZING.md`.

## 3. Pre-Unblinding Degeneracy Report (Leg A Calibration Weights Only, `cap=3%`, `floor=0.25%`)
| Metric | Discovery (`exact_net_payoff`) | Discovery (`literal_minus_c`) | Replication (`exact_net_payoff`) |
|---|---:|---:|---:|
| Days evaluated | 1950 | 1950 | 726 |
| Mean weight at 3% cap (%) | **4.59%** (P50=0.0%, P90=18.0%) | **2.93%** | 0.48% |
| Mean names at 0 (`f*_net <= 0`, %) | **14.86%** | **7.43%** | 6.92% |
| Mean active names / base book | 85.14 / 100.0 | 92.57 / 100.0 | 93.08 / 100.0 |
| Days with 0 active names | 0 | 0 | 0 |
| Mean weight HHI (Eff. N) | 0.01545 (64.7) | 0.01459 (68.5) | 0.01358 (73.6) |
| Mean gross `f*_cell` / applied cost | 0.29426 / 33.62 bp | 0.29426 / 33.62 bp | 0.21961 / 21.56 bp |
| `O_t` mean / std / [P10, P90] | 0.38234 / 0.11345 / [0.2544, 0.56152] | 0.38396 / 0.11372 / [0.25994, 0.56645] | 0.28347 / 0.02435 / [0.25464, 0.31337] |
| `e_t` mean / std / min / %<1.0 | 0.8591 / 0.1196 / 0.4588 / 87.47% | 0.8615 / 0.1178 / 0.4685 / 87.21% | 0.9145 / 0.066 / 0.7298 / 84.16% |
| **Pre-declared >50% Trigger** | `Pure Kelly A1 (non-degenerate)` | `Pure Kelly A1 (non-degenerate)` | `Pure Kelly A1 (non-degenerate)` |

### 3.1 Per-Year Discovery Degeneracy (`exact_net_payoff`)
| Year | Days | Wt at Cap (%) | Names at 0 (%) | Active N | HHI | Mean `O_t` | Std `O_t` | Mean `e_t` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2014 | 245 | 0.0% | 0.0% | 100.0 | 0.01008 | 0.54359 | 0.03209 | 0.923 |
| 2015 | 244 | 0.0% | 0.02% | 100.0 | 0.01033 | 0.53702 | 0.06553 | 0.9151 |
| 2016 | 244 | 4.19% | 13.51% | 86.5 | 0.01509 | 0.39689 | 0.07503 | 0.7265 |
| 2017 | 244 | 4.68% | 20.92% | 79.1 | 0.01671 | 0.38643 | 0.05859 | 0.8397 |
| 2018 | 243 | 12.32% | 26.33% | 73.7 | 0.01904 | 0.36175 | 0.04423 | 0.8718 |
| 2019 | 244 | 7.61% | 23.78% | 76.2 | 0.01764 | 0.30306 | 0.0322 | 0.8186 |
| 2020 | 243 | 4.69% | 17.24% | 82.8 | 0.01738 | 0.26847 | 0.0229 | 0.8442 |
| 2021 | 243 | 3.27% | 17.24% | 82.8 | 0.01736 | 0.25983 | 0.0142 | 0.9387 |

## 4. Stage 0 Predictive Gate (`2014–2021`, Next Non-Overlapping 5-Day V0 Return)
Required (ALL 4): `CT OOS R² >= 0.005`, `Clark–West HAC t >= 1.96`, `ex-2015` same sign, `>= 5/8` positive years.

| Predictor | OOS N | IS r | CT OOS `R²` | CW HAC `t` | CW `p_1s` | `ex-2015 R²` (`t`) | Pos Yrs (`R²` / `CW`) | **Stage 0 Gate** |
|---|---:|---:|---:|---:|---:|---|---|:---:|
| **`O_t_exact_net_payoff`** | 369 | +0.0842 | `-0.014991` | `+0.454` | 0.3248 | -0.01413 (+0.18) | 3/8 / 5/8 | **FAIL** |
| **`O_t_ew_exact_net_payoff`** | 369 | +0.1049 | `-0.011370` | `+0.842` | 0.1999 | -0.00894 (+0.52) | 3/8 / 6/8 | **FAIL** |
| **`O_t_literal_minus_c`** | 369 | +0.0900 | `-0.013960` | `+0.591` | 0.2774 | -0.01324 (+0.24) | 3/8 / 5/8 | **FAIL** |
| **`O_t_ew_literal_minus_c`** | 369 | +0.1054 | `-0.011216` | `+0.893` | 0.1860 | -0.00932 (+0.46) | 3/8 / 6/8 | **FAIL** |

### 4.1 Stage 0 Phase Sensitivity (`O_t_exact_net_payoff`, offsets `0..4`)
| Phase | OOS N | CT OOS `R²` | CW HAC `t` | Gate |
|---|---:|---:|---:|:---:|
| `phase_0` | 369 | `-0.014991` | `+0.454` | FAIL |
| `phase_1` | 369 | `-0.012517` | `+0.492` | FAIL |
| `phase_2` | 369 | `-0.016027` | `+0.127` | FAIL |
| `phase_3` | 369 | `-0.016317` | `+0.285` | FAIL |
| `phase_4` | 369 | `-0.023856` | `+0.388` | FAIL |

### 4.2 Per-Year Stage 0 Breakdown (`O_t_exact_net_payoff`)
| Year | N (5d periods) | CT OOS `R²` | CW mean (`×1e-4`) |
|---:|---:|---:|---:|
| 2014 | 29 | -0.01690 | +0.0991 |
| 2015 | 49 | -0.01645 | +0.7403 |
| 2016 | 49 | -0.07538 | -1.2487 |
| 2017 | 49 | +0.04296 | +0.5428 |
| 2018 | 48 | +0.02611 | +0.7304 |
| 2019 | 49 | -0.04926 | -0.1067 |
| 2020 | 49 | +0.00975 | +0.3369 |
| 2021 | 47 | -0.04089 | -0.0589 |

## 5. Non-Gating Stage 0 Diagnostic Table (`L1` Dispersion, `mkt_state`, `N2`)
| Predictor | OOS N | IS r | CT OOS `R²` | CW HAC `t` | `ex-2015 R²` (`t`) | Pos Yrs (`R²` / `CW`) |
|---|---:|---:|---:|---:|---|---:|
| `l1:l1_top100_mean` | 369 | -0.0457 | -0.018200 | +0.024 | -0.02399 (-0.45) | 0/8 / 3/8 |
| `l1:l1_cs_std` | 369 | +0.0004 | -0.020558 | -0.118 | -0.01932 (-0.55) | 1/8 / 4/8 |
| `l1:l1_d10_minus_d1` | 369 | +0.0735 | -0.013198 | +0.132 | -0.00546 (-0.15) | 5/8 / 6/8 |
| `mkt:mkt_ew_vol20` | 369 | +0.0499 | -0.069179 | -1.059 | -0.00139 (+0.31) | 2/8 / 2/8 |
| `mkt:mkt_cs_disp` | 369 | +0.0276 | -0.023295 | -0.474 | -0.00498 (-0.46) | 2/8 / 4/8 |
| `mkt:mkt_breadth` | 369 | +0.0649 | -0.010830 | -0.029 | -0.01354 (-0.40) | 3/8 / 5/8 |
| `mkt:mkt_amt_z` | 369 | +0.0673 | -0.006328 | -0.281 | +0.00138 (+0.92) | 2/8 / 4/8 |
| `mkt:mkt_ew_ret5` | 369 | +0.1222 | -0.010519 | +1.142 | -0.04037 (-0.48) | 2/8 / 3/8 |
| `mkt:mkt_ew_ret20` | 369 | +0.0767 | -0.027223 | +0.328 | -0.00438 (+0.34) | 3/8 / 4/8 |
| `n2:n2_top100_mean` | 369 | +0.0420 | -0.031147 | -0.428 | -0.02071 (-1.77) | 2/8 / 3/8 |
| `n2:n2_cs_std` | 369 | +0.0559 | -0.018892 | -1.160 | -0.00098 (+0.28) | 3/8 / 3/8 |
| `n2:n2_d10_minus_d1` | 369 | +0.0586 | -0.017858 | -0.781 | -0.00306 (-0.03) | 3/8 / 3/8 |
