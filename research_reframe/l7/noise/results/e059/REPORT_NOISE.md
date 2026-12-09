# L7 NOISE (I071 / E059): Decomposition Features — Report (`REPORT_NOISE.md`)

- **Pre-registration (`PREREG_NOISE.md`) `sha256`:** `746adc7902b8d2dcf7bf919620b5a73114481b99700ea8a847cc708321d42470`
- **Discovery:** `2013-01-04..2021-12-31`; **Replication:** `2022-01-04..2024-12-31` (hard cap `<= 2024-12-31`).
- **Verdict (`m = 1`, All 6 Rules Required):** **`PASS_CANDIDATE`** (`6/6` rules passed).
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

## 1. Base Arm Bit-Parity & Blinded MDE80
- **Base vs archived `L1_expanding_M_hist.parquet`:** `passed=True`, `n_matched=6797951`, `max|diff|=0.0`, `bit_equal_frac=1.0`.
- **Blinded MDE80 (from `seed_null - base` fold dispersion):** `SE_fold = 0.000323`, **`MDE80 = 0.000803`**, `Seed-null 95th pct across folds = 0.001961`.

## 2. Primary `m = 1` Scorecard (`Test − Base`, Fold-Block Bootstrap `B = 5000`)
| Check | Value | Threshold | Pass |
|---|---:|---:|:---:|
| `ΔRankIC` (`ex_open_limit`) / `p_boot_fold` | `+0.005083` (`p=0.0002`, `t=3.9817`) | `p < 0.05` | True |
| Beat `Seed-null` 95th pct | `+0.005083` vs `+0.001961` | `ΔIC > P95` | True |
| `Shuffle` control fails | `-0.000465` (`t=-1.601`) | `< +0.001 & t < 1.5` | True |
| `ex-2015` same sign | `+0.004397` (`t=3.9946`) | `> 0` | True |
| Positive calendar years | `9/9` | `>= 6/9` | True |
| `2022–2024` no-reversal (all 3 lenses) | `True` | `ΔIC >= 0 & t > -1` | True |

### 2.1 Per-Year Discovery `ΔRankIC` (`2013–2021`)
| Year | Days | Base IC | Test IC | `ΔRankIC` |
|---:|---:|---:|---:|---:|
| 2013 | 238 | 0.17177 | 0.17513 | +0.003361 |
| 2014 | 245 | 0.15468 | 0.16097 | +0.006289 |
| 2015 | 244 | 0.15174 | 0.16266 | +0.010925 |
| 2016 | 244 | 0.18718 | 0.18880 | +0.001621 |
| 2017 | 244 | 0.13526 | 0.13764 | +0.002377 |
| 2018 | 243 | 0.17307 | 0.17696 | +0.003892 |
| 2019 | 244 | 0.12103 | 0.12881 | +0.007774 |
| 2020 | 243 | 0.11420 | 0.12233 | +0.008129 |
| 2021 | 237 | 0.10779 | 0.10967 | +0.001881 |

### 2.2 Replication `2022–2024` Lenses
| Lens | Days | Base IC | Test IC | `ΔRankIC` | Fold `t` | Pass |
|---|---:|---:|---:|---:|---:|:---:|
| `Full` | 720 | 0.11479 | 0.11702 | 0.002283 | 1.0412 | True |
| `ex-BSE` | 720 | 0.11589 | 0.11781 | 0.002017 | 0.7861 | True |
| `ex-2024-09..11` | 662 | 0.11717 | 0.11865 | 0.001064 | 0.4196 | True |

## 3. Secondary IC Arms (Context & Ablations, Descriptive Romano–Wolf)
| Arm | Mean IC | `ΔRankIC` vs Base | Fold `t` | `p_boot_1s` | RW `p_adj` |
|---|---:|---:|---:|---:|---:|
| `context` | 0.14771 | 0.001309 | 0.739 | 0.230354 | 0.233753 |

## 4. Secondary Module B Portfolio Translation (`EXEC_v2` User Fee & Canonical Lens)

### discovery_2013_2021
| Arm | Fee Lens | LogG (%) | MDD (%) | Calmar | TO | `ΔLogG` vs Base (pp) | `t` | Excess vs `EW_MicroCap` (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | `user_fee` | 32.314 | -41.645 | 0.776 | 6.369 | None | None | -6.636 |
| `base` | `canonical_exec_v2` | 32.172 | -41.68 | 0.772 | 6.37 | None | None | None |
| `test` | `user_fee` | 35.307 | -45.375 | 0.778 | 6.411 | 2.993 | 1.701 | -3.643 |
| `test` | `canonical_exec_v2` | 35.143 | -45.302 | 0.776 | 6.41 | None | None | None |
| `seed_null` | `user_fee` | 31.738 | -41.624 | 0.763 | 6.368 | -0.575 | -0.528 | -7.211 |
| `seed_null` | `canonical_exec_v2` | 31.575 | -41.671 | 0.758 | 6.367 | None | None | None |
| `context` | `user_fee` | 30.675 | -44.834 | 0.684 | 6.426 | -1.638 | -0.755 | -8.274 |
| `context` | `canonical_exec_v2` | 30.508 | -44.856 | 0.68 | 6.425 | None | None | None |

### replication_2022_2024
| Arm | Fee Lens | LogG (%) | MDD (%) | Calmar | TO | `ΔLogG` vs Base (pp) | `t` | Excess vs `EW_MicroCap` (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | `user_fee` | 12.969 | -26.062 | 0.498 | 4.15 | None | None | -5.034 |
| `base` | `canonical_exec_v2` | 12.726 | -25.874 | 0.492 | 4.148 | None | None | None |
| `test` | `user_fee` | 11.643 | -33.06 | 0.352 | 4.16 | -1.327 | -0.316 | -6.361 |
| `test` | `canonical_exec_v2` | 11.31 | -33.205 | 0.341 | 4.161 | None | None | None |
| `seed_null` | `user_fee` | 12.122 | -24.077 | 0.503 | 4.193 | -0.847 | -0.478 | -5.881 |
| `seed_null` | `canonical_exec_v2` | 11.706 | -24.242 | 0.483 | 4.193 | None | None | None |

## 5. Block D Gain Share & Redundancy Audit
- Mean LightGBM total gain share of Block D (`18` cols) across discovery folds: **`0.26269`**.

## 6. Addendum (descriptive, post-primary)

> Purely descriptive pre-registered secondaries added post-primary; zero change to the `PASS_CANDIDATE` (`6/6`) primary IC verdict and zero new tuning.
> **Characteristic proxy note:** Local panels contain no shares-outstanding column, so `log(size_proxy)` (`log(amt20)`, 20-day mean RMB turnover) serves as the canonical repo proxy for both `log mcap` and `turnover20` level, complemented by `amt_ratio = amount / amt20 - 1` (relative turnover intensity), `vol20`, and trailing 5-day return `ret5`.

### 6.1 Exposure Audit: Daily Score Correlations & Held-Book Characteristics
- **Volatility-tilt answer:** **No — Block D tilts *away* from high-volatility names (toward lower `vol20` and deeper short-term `ret5` reversal).** Daily score Spearman correlation with `vol20` shifts more negative from `-0.3243` (`base`) to `-0.3615` (`test`, `Δ = -0.0372`, `t = -12.75`) on Discovery and from `-0.4747` to `-0.4871` (`Δ = -0.0124`, `t = -2.92`) on Replication, while `ret5` correlation shifts from `-0.2417` to `-0.3126` (`Δ = -0.0710`, `t = -19.40`) on Discovery and from `-0.1191` to `-0.1609` (`Δ = -0.0418`, `t = -8.91`) on Replication. In the held Module B (`M=100`) book, mean daily `vol20` *decreases* from `2.532%` (pctile `45.4%`, top-vol tercile `26.8%`) to `2.428%` (pctile `42.0%`, top-vol tercile `22.7%`) on Discovery, and from `2.382%` (pctile `39.0%`, top-vol tercile `22.6%`) to `2.267%` (pctile `36.8%`, top-vol tercile `16.7%`) on Replication (same direction across `M=30` and `M=20`). The deeper `M=100` MDD of `test` (`-45.4%` vs `-41.6%` Discovery; `-33.1%` vs `-26.1%` Replication) is therefore not driven by a high-`vol20` tilt, but instead aligns with stronger short-term reversal exposure (`ret5`), slightly smaller `M=100` liquidity/size percentile (`29.0%` vs `30.3%` Disc; `23.1%` vs `25.7%` Rep), and higher relative volume (`amt_ratio` `+0.110` vs `+0.074`).

#### Daily Cross-Sectional Spearman Correlations (`score` vs characteristic)
| Span | Characteristic | `base` Mean ρ | `test` Mean ρ | `Δ (test − base)` | HAC `t` |
|---|---|---:|---:|---:|---:|
| Discovery `2013–2021` | `log_size_proxy` | -0.3755 | -0.3772 | `-0.0017` | `-0.60` |
| Discovery `2013–2021` | `vol20` | -0.3243 | -0.3615 | `-0.0372` | `-12.75` |
| Discovery `2013–2021` | `amt_ratio` | -0.1433 | -0.1573 | `-0.0140` | `-4.78` |
| Discovery `2013–2021` | `ret5` | -0.2417 | -0.3126 | `-0.0710` | `-19.40` |
| Replication `2022–2024` | `log_size_proxy` | -0.4666 | -0.4506 | `+0.0161` | `+4.72` |
| Replication `2022–2024` | `vol20` | -0.4747 | -0.4871 | `-0.0124` | `-2.92` |
| Replication `2022–2024` | `amt_ratio` | -0.1020 | -0.0866 | `+0.0153` | `+4.05` |
| Replication `2022–2024` | `ret5` | -0.1191 | -0.1609 | `-0.0418` | `-8.91` |

#### Mean Held-Book Characteristics (`Module B M=100`, `M=30 LOT`, `M=20 LOT`)
| Span | Book | Arm | `log(size_proxy)` (Size Pctile) | `vol20` %/d (Vol Pctile / Top-Terc %) | `amt_ratio` | `ret5` (%) |
|---|---|---|---:|---:|---:|---:|
| Discovery | `M100_StdB_1M` | `base` | 17.557 (30.3%) | 2.532% (45.4% / 26.8%) | +0.0743 | +0.640% |
| Discovery | `M100_StdB_1M` | `test` | 17.542 (29.0%) | 2.428% (42.0% / 22.7%) | +0.1096 | +0.706% |
| Discovery | `M100_StdB_1M` | `seed_null` | 17.558 (30.3%) | 2.540% (45.6% / 27.2%) | +0.0743 | +0.638% |
| Discovery | `M30_q30_LOT_300k` | `base` | 17.545 (30.9%) | 2.666% (49.5% / 32.2%) | +0.1325 | +1.215% |
| Discovery | `M30_q30_LOT_300k` | `test` | 17.535 (29.5%) | 2.526% (44.9% / 25.9%) | +0.1703 | +1.275% |
| Discovery | `M30_q30_LOT_300k` | `seed_null` | 17.533 (30.5%) | 2.662% (49.2% / 32.0%) | +0.1282 | +1.157% |
| Discovery | `M20_q30_LOT_300k` | `base` | 17.556 (31.4%) | 2.733% (51.5% / 34.2%) | +0.1674 | +1.595% |
| Discovery | `M20_q30_LOT_300k` | `test` | 17.518 (29.4%) | 2.573% (46.2% / 26.7%) | +0.2064 | +1.616% |
| Discovery | `M20_q30_LOT_300k` | `seed_null` | 17.511 (30.4%) | 2.695% (50.2% / 32.9%) | +0.1624 | +1.491% |
| Replication | `M100_StdB_1M` | `base` | 17.234 (25.7%) | 2.382% (39.0% / 22.6%) | +0.0704 | +0.166% |
| Replication | `M100_StdB_1M` | `test` | 17.198 (23.1%) | 2.267% (36.8% / 16.7%) | +0.1045 | +0.151% |
| Replication | `M100_StdB_1M` | `seed_null` | 17.245 (26.7%) | 2.327% (37.5% / 21.6%) | +0.0679 | +0.161% |
| Replication | `M30_q30_LOT_300k` | `base` | 16.986 (20.7%) | 2.578% (43.5% / 28.5%) | +0.0593 | +0.183% |
| Replication | `M30_q30_LOT_300k` | `test` | 17.150 (21.8%) | 2.374% (39.4% / 20.2%) | +0.1193 | +0.162% |
| Replication | `M30_q30_LOT_300k` | `seed_null` | 16.960 (21.0%) | 2.610% (43.6% / 28.6%) | +0.0598 | +0.150% |
| Replication | `M20_q30_LOT_300k` | `base` | 16.947 (20.1%) | 2.661% (45.7% / 31.1%) | +0.0601 | +0.212% |
| Replication | `M20_q30_LOT_300k` | `test` | 17.105 (20.5%) | 2.415% (40.2% / 22.1%) | +0.1110 | +0.052% |
| Replication | `M20_q30_LOT_300k` | `seed_null` | 16.873 (19.4%) | 2.672% (44.9% / 31.1%) | +0.0500 | +0.066% |

### 6.2 Sub-Block Ablation IC (Descriptive, Romano–Wolf across 5 Sub-Blocks)
- **Method (permutation-importance proxy, not leave-one-subblock-out refits):** Full 5-arm leave-one-subblock-out refitting (`180` LightGBM fits) exceeds the local single-run budget (`~100 min` vs `~20 min` for 1 refit pass). We therefore refit the exact deterministic 36 discovery `test`-arm models (verified bit-identical to E059 archived Kaggle `test` predictions: `max|diff| = 0.00e+00`) and jointly permute each sub-block within day (`P = 3` deterministic draws/fold), paired with fold-block bootstrap (`B = 5000`) and 5-arm Romano–Wolf step-down.
- **Interpretation caveat:** Permutation importance measures reliance of the trained `test` model and can overstate unique incremental IC when a Block D feature substitutes for a correlated base feature (notably `D3_IdioVolBeta` where `d_idio_vol_20` correlates `r = 0.83` with base `vol20`, so permuting `D3` pushes `test` below `base` by `-0.00720`). Jointly reading permutation drop alongside archived LightGBM gain share points cleanly to `D2_RelMoves` (`12.50%` gain, `t = +11.91`) and `D3_IdioVolBeta` (`7.90%` gain, `t = +8.96`) as the primary drivers, `D4_OwnShareSign` (`2.02%` gain, `t = +8.77`) and `D1_ResMom` (`3.06%` gain, `t = +4.49`) as moderate contributors, and `D5_Intraday` (`0.80%` gain, `ΔIC_drop = +0.00038`) as negligible.

| Dropped Sub-Block | Cols | Archived Gain Share | Permuted IC | `ΔIC_drop (Test − Perm)` | Fold `t` | `p_boot_1s` | RW `p_5` | Remaining `ΔIC` vs Base (`t`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1_ResMom` (Residual momentum: `d_res_mom_5/20/60`) | 3 | 3.06% | 0.14913 | `+0.002032` | `+4.49` | 0.0002 | 0.0004 | `+0.00305` (`+2.33`) |
| `D2_RelMoves` (Relative moves: `beta_mkt/ind_rel/stk_rel`) | 6 | 12.50% | 0.14297 | `+0.008188` | `+11.91` | 0.0002 | 0.0002 | `-0.00311` (`-2.27`) |
| `D3_IdioVolBeta` (Idio vol & betas: `idio_vol/ratio/beta_m/i`) | 5 | 7.90% | 0.13888 | `+0.012285` | `+8.96` | 0.0002 | 0.0002 | `-0.00720` (`-5.18`) |
| `D4_OwnShareSign` (Own-share & agreement: `own_share/sign_agree`) | 2 | 2.02% | 0.14839 | `+0.002776` | `+8.77` | 0.0002 | 0.0002 | `+0.00231` (`+1.75`) |
| `D5_Intraday` (Intraday 5-min residuals: `intra_rv/tail`) | 2 | 0.80% | 0.15078 | `+0.000383` | `+4.62` | 0.0002 | 0.0002 | `+0.00470` (`+3.70`) |

### 6.3 Portfolio Translation Under E061 Candidate Books (`M=30` & `M=20`, `q=30%`, `LOT` `300k CNY`, `EXEC_V2_USER_FEE`) & Excess vs `EW_MicroCap`
- **Metric notes:** Uses the exact E061 `l7/concn` ledger (`make_cell_policy_and_cfg` + `common/exec_v2.run_exec_v2_ledger`, `300,000 CNY`, `100`-share / STAR `200+1` lots, `1.5×` oversize skip, `EXEC_V2_USER_FEE`). Calmar here follows E061's `summarize_concn_slice` (`CAGR / |MDD|`, whereas §4 used `LogG / |MDD|`); `M100_StdB_1M` LogG, MDD, and `Excess vs EW_MicroCap` match §4 identically, and Discovery `M30`/`M20` `base` matches E061 identically. On Replication (`2022–2024`), all arms use E059's quarterly-refit signals (`12` folds) rather than E061's monthly `L1_expanding_M` signals, which accounts for the lower `base` Replication level relative to `REPORT_CONCN.md` (and note large 3-year seed variance at `M=30`/`M=20`, where `seed_null` trails `base` by `-5.13` / `-6.87 pp`).

#### Discovery (`2013-04-01..2021-12-31`, `Full` & `ex-2015`)
| Book | Arm | LogG (%) | `ΔLogG` vs Base (`t` / `p_joint`) | MDD (%) | Calmar | Ulcer (%) | TO | Cash Drag | Excess vs `EW_MicroCap` | `ex-2015` LogG (`Δ` / `t`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `M100_StdB_1M` | `base` | 32.314 | `ref` | -41.645 | 0.916 | 9.722 | 6.329 | 6.42% | `-6.636 pp` | 24.816% |
| `M100_StdB_1M` | `test` | 35.307 | `+2.993 (+1.70 / 0.0445)` | -45.375 | 0.933 | 10.128 | 6.384 | 6.77% | `-3.643 pp` | 28.355% (`+3.54` / `+1.96`) |
| `M100_StdB_1M` | `seed_null` | 31.738 | `-0.575 (-0.53 / 0.7073)` | -41.624 | 0.897 | 9.717 | 6.321 | 6.30% | `-7.211 pp` | 23.583% (`-1.23` / `-1.27`) |
| `M30_q30_LOT_300k` | `base` | 38.612 | `ref` | -43.625 | 1.080 | 11.418 | 7.353 | 6.49% | `-0.338 pp` | 29.051% |
| `M30_q30_LOT_300k` | `test` | 43.056 | `+4.444 (+1.32 / 0.0928)` | -43.104 | 1.248 | 10.873 | 7.467 | 7.33% | `+4.106 pp` | 32.480% (`+3.43` / `+0.96`) |
| `M30_q30_LOT_300k` | `seed_null` | 37.031 | `-1.581 (-0.69 / 0.7541)` | -45.374 | 0.988 | 12.240 | 7.201 | 6.65% | `-1.919 pp` | 28.086% (`-0.96` / `-0.42`) |
| `M20_q30_LOT_300k` | `base` | 41.335 | `ref` | -45.745 | 1.119 | 13.407 | 7.851 | 6.03% | `+2.386 pp` | 31.269% |
| `M20_q30_LOT_300k` | `test` | 46.470 | `+5.135 (+1.15 / 0.1258)` | -46.813 | 1.264 | 12.772 | 8.041 | 7.28% | `+7.521 pp` | 34.792% (`+3.52` / `+0.73`) |
| `M20_q30_LOT_300k` | `seed_null` | 41.714 | `+0.378 (+0.12 / 0.4535)` | -48.024 | 1.078 | 16.093 | 7.581 | 6.19% | `+2.764 pp` | 31.562% (`+0.29` / `+0.09`) |

#### Replication (`2022-01-04..2024-12-31`, `Full`, `ex-BSE`, `ex-2024-09..11`)
| Book | Arm | Full LogG / MDD / Calmar / Ulcer | Full `Δ` vs Base (`t`) | Full Excess vs `EW_MicroCap` | `ex-BSE` LogG / MDD (`Δ` / `t`) | `ex-2024-09..11` LogG / MDD (`Δ` / `t`) |
|---|---|---|---|---:|---|---|
| `M100_StdB_1M` | `base` | 12.969% / -26.062% / 0.531 / 6.620% | `ref` | `-5.034 pp` | 12.590% / -25.665% | 4.451% / -26.062% |
| `M100_StdB_1M` | `test` | 11.643% / -33.060% / 0.373 / 9.763% | `-1.33 (-0.32)` | `-6.361 pp` | 14.097% / -33.061% (`+1.51` / `+0.36`) | 3.107% / -33.060% (`-1.34` / `-0.30`) |
| `M100_StdB_1M` | `seed_null` | 12.122% / -24.077% / 0.535 / 6.914% | `-0.85 (-0.48)` | `-5.881 pp` | 11.111% / -23.948% (`-1.48` / `-0.81`) | 2.569% / -24.077% (`-1.88` / `-1.16`) |
| `M30_q30_LOT_300k` | `base` | 11.266% / -27.862% / 0.428 / 10.757% | `ref` | `-6.737 pp` | 10.664% / -28.881% | 0.433% / -27.862% |
| `M30_q30_LOT_300k` | `test` | 14.669% / -31.556% / 0.501 / 9.302% | `+3.40 (+0.43)` | `-3.334 pp` | 11.675% / -34.831% (`+1.01` / `+0.13`) | 5.390% / -31.556% (`+4.96` / `+0.60`) |
| `M30_q30_LOT_300k` | `seed_null` | 6.132% / -33.116% / 0.191 / 12.377% | `-5.13 (-1.14)` | `-11.871 pp` | 5.949% / -34.061% (`-4.71` / `-0.99`) | -4.383% / -33.116% (`-4.82` / `-1.03`) |
| `M20_q30_LOT_300k` | `base` | 9.824% / -33.855% / 0.305 / 13.215% | `ref` | `-8.179 pp` | 10.784% / -28.195% | -2.254% / -33.855% |
| `M20_q30_LOT_300k` | `test` | 7.835% / -34.357% / 0.237 / 11.983% | `-1.99 (-0.21)` | `-10.169 pp` | 10.846% / -36.379% (`+0.06` / `+0.01`) | -0.863% / -34.357% (`+1.39` / `+0.15`) |
| `M20_q30_LOT_300k` | `seed_null` | 2.957% / -38.076% / 0.079 / 17.086% | `-6.87 (-1.21)` | `-15.047 pp` | 3.379% / -39.027% (`-7.40` / `-1.16`) | -8.268% / -38.076% (`-6.01` / `-1.01`) |

- **Runner provenance:** `research_reframe/l7/noise/addendum_noise.py` (single process, 16 threads, elapsed `1326.2s`, steady RSS `2.6–9.2 GiB` / fold-36 peak `10.44 GiB`, exact bit-parity `max|diff| = 0.00e+00` across 36 refitted test folds); full JSON archived at `research_reframe/l7/noise/results/e059/noise_addendum_summary.json`.
