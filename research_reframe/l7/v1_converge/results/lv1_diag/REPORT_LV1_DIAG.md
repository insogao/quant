# L_V1 Replication Collapse Diagnostic (`REPORT_LV1_DIAG.md`)

**Date:** 2026-12-11  
**Scope:** Strictly `<= 2024-12-31`, local CPU only, zero outcome metrics on `N_V1` or `>= 2025-01-01`.  
**Artifacts:** [diag_lv1.py](file:///D:/quant/research_reframe/l7/v1_converge/diag_lv1.py), [lv1_diag_summary.json](file:///D:/quant/research_reframe/l7/v1_converge/results/lv1_diag/lv1_diag_summary.json).

---

## 1. Executive Root Cause Verdict

**Root cause (100% isolated, single-line bug):** [`load_2011_2024_107_matrix()`](file:///D:/quant/research_reframe/l7/v1_converge/n_v1.py#L241-L290) loaded raw unbounded **`hold_resid5`** (`min = -0.697`, `max = +3.267`, `+53σ` right-tail skew, `14,151` eligible rows `> +50%`, `234` rows `> +100%`) as the training label instead of **`y_rank5`** (daily cross-sectional percentile rank bounded in `[-0.5, +0.5]`, `std = 0.2888`), which was used by **every** prior L1/N1/N2/N4 model (`l1_surface_and_report_w.py:238`, `study_noise.py:453`, `n1_select.py:202`, `n_rungs.py:389,404`).

- **Pure 1-factor label swap (`S3` → `S3b`, holding window, 107 features, `float16`, `subsample=0.8`, cadence, and seed identical):**
  - 2022–24 RankIC collapses by **`-0.02517`** (`0.11673 → 0.09156`), uniformly across all 3 years (`2022: -0.0231`, `2023: -0.0277`, `2024: -0.0247`).
  - 2022–24 M=30 book 5-phase LogG collapses by **`-19.86 pp/yr`** (`+16.28 ± 3.82% → -3.58 ± 2.87%`), with p0 MDD worsening from `-34.09%` to `-39.14%` (`-42.82%` monthly, `-45.82%` 5-seed).
  - `2024-06-03` Top-30 ST count explodes from **`6/30` (`3/30` delisted ever)** to **`21/30` (`10/30` delisted ever)** (`23/30` ST, `11/30` delisted ever on monthly `L_V1_s20261128`).
- **Mechanism:** Under L2/MSE loss on unbounded raw returns, extreme positive-skew rebounds (`+50%` to `+327%`) on distressed/ST/ChiNext micro-caps dominate squared-error gradients, pulling tree leaves for high-volatility ST stocks to the top of the cross-section while halving prediction scale (`max = 0.071` vs `0.159`).
- **Not a universe/filter or `exec_v2` bug:** Prediction universes match on **`726 / 726` days**; stripping ST at book time only recovers `L_V1_s28` from `-2.48%` to `+6.02%` (still `-11.1 pp/yr` below `L1_orig`); `exec_v2` `ST_10PCT_DATE = 2026-07-06` has zero effect on `<= 2024-12-31`.
- **CRITICAL — `N_V1` / `N_V1_zMSE` (J002 cloud jobs) ARE AFFECTED:** Both `run_l_v1()` and `run_n_v1()` share `load_2011_2024_107_matrix()`. Neither `pearson_ic` nor `z_mse` is rank-invariant to `+53σ` raw-return outliers. **Training rows for `N_V1` and `N_V1_zMSE` are contaminated by the wrong target and cannot be salvaged by a book-time filter.** (See §5.)

---

## 2. Controlled One-Factor-at-a-Time Decomposition (`L1_orig` → `L_V1`, 2022–24)

All models evaluated on the exact same `2022-01..2024-12` Replication span (`726` days, `EXEC_V2_USER_FEE` LOT M=30, `H=5`, `q=30%`).

| Step | Arm / Configuration | Single Factor Changed | 2022–24 RankIC (22 / 23 / 24) | Book p0 LogG (22 / 23 / 24) | 5-Phase Mean ± SD | p0 MDD | `2024-06-03` Top-30 ST (`st_hist` / `stock_st`) | Delisted Ever |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **S0** | `L1_orig` (`2020`, 89f, f32, M, sub=1.0, **`y_rank5`**) | Baseline (`nnopt` archived) | `0.11580` (`0.1216` / `0.1120` / `0.1137`) | `+17.15%` (`+9.79` / `+20.43` / `+21.23`) | `+18.45 ± 3.55%` | `-24.73%` | `14/30` (`14/30`) | `5/30` |
| **S1** | `E059 base` (`2011`, 89f, f32, Q, sub=1.0, **`y_rank5`**) | `fc_start: 2020→2011` + `M→Q` | `0.11526` (`0.1208` / `0.1053` / `0.1198`) | `+11.27%` (`+0.76` / `+15.25` / `+17.79`) | `+11.56 ± 0.99%` | `-27.86%` | `18/30` (`18/30`) | `10/30` |
| **S2** | `E059 test` (`2011`, **107f**, f32, Q, sub=1.0, **`y_rank5`**) | **+Block D (`89→107` feat)** | `0.11733` (`0.1263` / `0.1065` / `0.1193`) | `+14.67%` (`+3.00` / `+18.54` / `+22.47`) | `+16.02 ± 1.71%` | `-31.56%` | **`7/30`** (`7/30`) | **`2/30`** |
| **S3** | `2011`, 107f, **f16, sub=0.8**, Q, **`y_rank5`** | **+`f16` matrix + `subsample=0.8`** | `0.11673` (`0.1258` / `0.1063` / `0.1181`) | **`+15.27%`** (`+7.47` / `+18.14` / `+20.20`) | **`+16.28 ± 3.82%`** | `-34.09%` | **`6/30`** (`6/30`) | **`3/30`** |
| **S3b** | `2011`, 107f, f16, sub=0.8, Q, **`hold_resid5`** | **LABEL: `y_rank5 → hold_resid5`** | **`0.09156`** (`0.1027` / `0.0786` / `0.0934`) | **`+0.31%`** (`-12.16` / `+16.92` / `-3.84`) | **`-3.58 ± 2.87%`** | **`-39.14%`** | **`21/30`** (`21/30`) | **`10/30`** |
| **S4** | `L_V1_s28` (`2011`, 107f, f16, sub=0.8, **M**, `hold_resid5`) | `Q→M` cadence (on `hold_resid5`) | `0.09156` (`0.1018` / `0.0792` / `0.0938`) | `-2.48%` (`-17.91` / `+15.74` / `-5.27`) | `-3.46 ± 5.70%` | `-42.82%` | `23/30` (`23/30`) | `11/30` |
| **S5** | `L_V1` 5-seed (`2011`, 107f, f16, sub=0.8, M, `hold_resid5`) | `1→5` seed daily rank-avg | `0.09192` (`0.1024` / `0.0798` / `0.0936`) | `-2.15%` (`-21.11` / `+18.23` / `-3.56`) | `+0.56 ± 5.05%` | `-45.82%` | `22/30` (`22/30`) | `11/30` |

**Key decomposition takeaways:**
1. **Label (`S3 → S3b`) explains 100% of the collapse:** `-0.02517` RankIC, `-19.86 pp/yr` 5-phase LogG, and `+15` ST stocks in Top-30 (`6/30 → 21/30`).
2. **Block D (`S1 → S2`) is strongly positive:** `+0.00207` RankIC, `+4.46 pp/yr` 5-phase LogG, and cuts Top-30 ST count from `18/30` down to `7/30`.
3. **`float16` + `subsample=0.8` (`S2 → S3`) is benign:** `0` rows across `x_raw_11_21`, `x_raw_20_24`, and `x_block_d` overflow `float16` (`|x| > 65504`), `0` seam anomalies across `2021Q4 → 2022Q1`, and 5-phase LogG is `+16.28%` vs `+16.02%`.
4. **Discovery (`2013-04..2021-12`) context (`y_rank5` vs `hold_resid5`):** `E059 test` (`107f, y_rank5, expanding 2011`) achieves **`+43.06%/yr` phase 0 (`+47.29 ± 3.24%/yr` 5-phase mean, mean MDD `-38.23%`)**, beating `L_V1` (`hold_resid5`, `+37.21 ± 4.83%/yr`) by **`+10.08 pp/yr`** on Discovery as well.

---

## 3. Universe, Filter, and Engine Audit

- **Per-day prediction universe parity (`2022-01..2024-12`):** `L1_orig`, `L_V1_s20261128`, `L_V1` 5-seed, and `meta["eligible"]` have **identical row counts on `726 / 726` days** (`min = 4,667`, `median = 5,206.5`, `max = 5,372`).
- **Eligibility definition:** Both `L1_orig` and `L_V1` use `meta["eligible"] = (bars >= 200) & (amount > 0)` ([data_prep.py:314](file:///D:/quant/research_reframe/l7/nnopt/data_prep.py#L314)). Neither filters ST/`*ST` at training or book time (`exec_v2` uses `st_proxy` for limit detection, not exclusion).
- **Book-time ST filter test (`st_history` stripped from book signals on 2022–24, phase 0):**
  - `L1_orig`: `+17.15%` (MDD `-24.73%`) → `L1_orig_noST`: `+15.22%` (MDD `-22.31%`).
  - `L_V1_s28`: `-2.48%` (MDD `-42.82%`) → `L_V1_s28_noST`: `+6.02%` (MDD `-39.51%`; `2022: -9.40%`, `2023: +25.52%`, `2024: +1.94%`).
  - Conclusion: Book-time ST filtering only recovers ~half the gap because the model's entire cross-sectional ranking was degraded (`RankIC -0.025`).
- **`exec_v2` 2026-07 ST-limit patch check:** `ST_10PCT_DATE = 2026-07-06` ([exec_v2.py:47](file:///D:/quant/research_reframe/common/exec_v2.py#L47)) is strictly after `2024-12-31`. It does not alter book eligibility or fills anywhere on `<= 2024-12-31` (E061 parity already verified to `0.0000` diff in E065 Step 1).

---

## 4. `2024-06-03` Top-30 Comparison (`L1_orig` vs `L_V1_s20261128`)

`st_history` (`datahub/reference/st_history.parquet`) and Tushare raw `stock_st` (`datahub/_raw/tushare/stock_st/2024.parquet`) agree **100% (`30/30`)** on both lists.

| Rank | `L1_orig` Symbol | Pred | Board | ST (`st_hist`/`stock_st`) | Delist Date | `L_V1_s28` Symbol | Pred | Board | ST (`st_hist`/`stock_st`) | Delist Date |
|---:|---|---:|---|---|---|---|---:|---|---|---|
| 1 | `300020.XSHE` | `0.15933` | ChiNext | Y / ST | | `300300.XSHE` | `0.07132` | ChiNext | Y / ST | |
| 2 | `300338.XSHE` | `0.15553` | ChiNext | Y / ST | | `300368.XSHE` | `0.05128` | ChiNext | Y / ST | |
| 3 | `300300.XSHE` | `0.14859` | ChiNext | Y / ST | | `300125.XSHE` | `0.05067` | ChiNext | Y / ST | |
| 4 | `300506.XSHE` | `0.12701` | ChiNext | Y / ST | | `300208.XSHE` | `0.04582` | ChiNext | Y / ST | `2025-07-21` |
| 5 | `300368.XSHE` | `0.11804` | ChiNext | Y / ST | | `300262.XSHE` | `0.04524` | ChiNext | Y / ST | `2024-08-19` |
| 6 | `002586.XSHE` | `0.11353` | Main | Y / ST | | `300117.XSHE` | `0.04297` | ChiNext | Y / ST | `2025-04-30` |
| 7 | `300125.XSHE` | `0.11244` | ChiNext | Y / ST | | `300338.XSHE` | `0.04293` | ChiNext | Y / ST | |
| 8 | `002713.XSHE` | `0.11122` | Main | N / — | | `300020.XSHE` | `0.04111` | ChiNext | Y / ST | |
| 9 | `002717.XSHE` | `0.10366` | Main | N / — | | `002717.XSHE` | `0.03651` | Main | N / — | |
| 10 | `300163.XSHE` | `0.10106` | ChiNext | Y / ST | | `002713.XSHE` | `0.03133` | Main | N / — | |
| 11 | `300208.XSHE` | `0.10057` | ChiNext | Y / ST | `2025-07-21` | `688287.XSHG` | `0.03015` | STAR | N / — | `2026-06-10` |
| 12 | `300280.XSHE` | `0.09713` | ChiNext | N / — | `2025-10-14` | `000851.XSHE` | `0.02795` | Main | Y / ST | `2025-11-11` |
| 13 | `603608.XSHG` | `0.09456` | Main | Y / ST | | `000982.XSHE` | `0.02659` | Main | N / — | `2024-08-12` |
| 14 | `300152.XSHE` | `0.08746` | ChiNext | N / — | | `000793.XSHE` | `0.02608` | Main | N / — | |
| 15 | `000851.XSHE` | `0.08655` | Main | Y / ST | `2025-11-11` | `002586.XSHE` | `0.02525` | Main | Y / ST | |
| 16 | `300536.XSHE` | `0.08341` | ChiNext | Y / ST | | `300163.XSHE` | `0.02523` | ChiNext | Y / ST | |
| 17 | `688287.XSHG` | `0.08243` | STAR | N / — | `2026-06-10` | `000622.XSHE` | `0.02273` | Main | Y / ST | `2025-07-16` |
| 18 | `600234.XSHG` | `0.08145` | Main | Y / ST | | `000070.XSHE` | `0.02257` | Main | Y / ST | |
| 19 | `603863.XSHG` | `0.07361` | Main | N / — | | `002485.XSHE` | `0.02227` | Main | Y / ST | |
| 20 | `601328.XSHG` | `0.07049` | Main | N / — | | `300506.XSHE` | `0.02219` | ChiNext | Y / ST | |
| 21 | `300246.XSHE` | `0.06984` | ChiNext | N / — | | `600083.XSHG` | `0.01996` | Main | Y / ST | `2025-03-05` |
| 22 | `000504.XSHE` | `0.06802` | Main | N / — | | `600360.XSHG` | `0.01982` | Main | Y / ST | |
| 23 | `600674.XSHG` | `0.06801` | Main | N / — | | `300536.XSHE` | `0.01942` | ChiNext | Y / ST | |
| 24 | `600900.XSHG` | `0.06580` | Main | N / — | | `300167.XSHE` | `0.01888` | ChiNext | Y / ST | |
| 25 | `601166.XSHG` | `0.06439` | Main | N / — | | `002424.XSHE` | `0.01795` | Main | Y / ST | |
| 26 | `601939.XSHG` | `0.06273` | Main | N / — | | `600234.XSHG` | `0.01775` | Main | Y / ST | |
| 27 | `601187.XSHG` | `0.06135` | Main | N / — | | `600306.XSHG` | `0.01707` | Main | N / — | `2024-06-26` |
| 28 | `600925.XSHG` | `0.06069` | Main | N / — | | `603388.XSHG` | `0.01547` | Main | Y / ST | `2025-12-05` |
| 29 | `600462.XSHG` | `0.06023` | Main | Y / ST | `2025-07-21` | `002141.XSHE` | `0.01507` | Main | Y / ST | |
| 30 | `300287.XSHE` | `0.05952` | ChiNext | N / — | | `300280.XSHE` | `0.01468` | ChiNext | N / — | `2025-10-14` |

- Summary on `2024-06-03`: **`L1_orig` = `14/30` ST (`5/30` delisted ever)** vs **`L_V1_s28` = `23/30` ST (`11/30` delisted ever**, including `300262`, `000982`, `600306` delisted within 3–11 weeks!). By contrast, `S3` (`107f, y_rank5`) drops ST concentration all the way to **`6/30` (`3/30` delisted ever)**.

---

## 5. Impact on `N_V1` & `N_V1_zMSE` Cloud Jobs (`J002`)

**Verdict: `N_V1` AND `N_V1_zMSE` ARE CONTAMINATED AT TRAINING TIME — CLOUD PREDS ARE NOT USABLE AS-IS.**

1. **Shared loader:** `run_n_v1()` ([run_preds.py:230](file:///D:/quant/research_reframe/l7/v1_converge/run_preds.py#L230)) calls the exact same `load_2011_2024_107_matrix()` ([n_v1.py:288](file:///D:/quant/research_reframe/l7/v1_converge/n_v1.py#L288)) and passes raw `hold_resid5` into `GPUDayPackedDataset` ([n_v1.py:160](file:///D:/quant/research_reframe/l7/v1_converge/n_v1.py#L160)).
2. **Mismatch vs `nnopt`:** Every `N1`/`N2`/`N4` model in `l7/nnopt` ([n1_select.py:202](file:///D:/quant/research_reframe/l7/nnopt/n1_select.py#L202), [n_rungs.py:389,404](file:///D:/quant/research_reframe/l7/nnopt/n_rungs.py#L389-L404)) trained on `y_rank5` (`[-0.5, +0.5]`), NOT raw `hold_resid5`.
3. **Mathematical non-invariance (zero outcome metrics touched on `N_V1`):**
   - `pearson_ic` ([tabular_nn.py:324-335](file:///D:/quant/research_reframe/common/tabular_nn.py#L324-L335)) maximizes **linear Pearson correlation** `corr(p, y)` per day. Against `y_rank5`, `y` is uniform on `[-0.5, +0.5]` (bounded, outlier-proof). Against raw `hold_resid5`, extreme right-tail rebounds (`+50%..+327%`, up to `+53σ`) dominate the daily covariance `Σ (p_i - p̄)(y_i - ȳ)` and denominator, biasing the network toward the exact same high-vol ST tail as `L_V1`.
   - `z_mse` ([tabular_nn.py:336-346](file:///D:/quant/research_reframe/common/tabular_nn.py#L336-L346)) z-scores `y` per day and takes squared error — `+30σ..+50σ` outliers in raw `hold_resid5` produce `~1000–2500×` larger squared gradients than typical stocks, whereas `z_score(y_rank5)` is bounded in `[-1.73, +1.73]`.
4. **Recommendation for Ops / J002:** Pause/cancel the remaining `J002` cloud jobs immediately (to avoid wasting further Colab CU on contaminated `hold_resid5` fits), apply the 3-line fix below, add a unit test, and then re-run `L_V1` (local CPU) and `N_V1` / `N_V1_zMSE` (cloud) on `y_rank5`.

---

## 6. Proposed Fix

1. **`research_reframe/l7/v1_converge/n_v1.py` (`load_2011_2024_107_matrix`):**
   - Include `"y_rank5"` in `cols_common` and return `y_rank5` (`meta["y_rank5"].to_numpy().astype(np.float32)`) as the training target (matching `l1_surface_and_report_w.py`, `study_noise.py`, and `n_rungs.py`), with `y_ok = np.isfinite(y_rank5) & np.isfinite(hold_resid5)`.
2. **Unit test (`test_s0c.py`):**
   - Assert `load_2011_2024_107_matrix()` returns a training target strictly bounded in `[-0.5, +0.5]` (`max(|y|) <= 0.5001`) so raw `hold_resid5` can never silently slip back into `L_V1` or `N_V1`.
3. **No big retraining done in this diagnostic.** Ready for architect sign-off to patch `n_v1.py` and re-queue `L_V1` + `N_V1` on `y_rank5`.
