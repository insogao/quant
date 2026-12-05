# L5-IMG Experiment Report (Pre-Registration v1.1)

- **Protocol:** `D:\quant\research_reframe\l5_design\L5_IMG_PREREG_v1.1.md` (frozen before any IMG training).
- **Folds & Validation:** folds `[2023, 2024, 2025]` validating on `[2022, 2023, 2024]` (**672** pooled trading days; **zero** test-year `>= 2025-01-01` or sealed holdout `>= 2026-10-01` access).
- **Architecture Provenance:** Exact match to Jiang, Kelly & Xiu (2023, *Journal of Finance* 78(6), Section II.B / Table 1, DOI `10.1111/jofi.13268`, SSRN `3756587`):
  - `I5` (`32×15`): 2 conv blocks (`64 → 128`), `5×3` kernels, L1 `stride=(1,1), dilation=(1,1), padding=(2,1)`, BN + LeakyReLU(0.01) + `2×1` MaxPool → FC `15,360 → 2` (Dropout 0.5), Xavier uniform init.
  - `I20` (`64×60`): 3 conv blocks (`64 → 128 → 256`), `5×3` kernels, L1 `stride=(3,1), dilation=(2,1), padding=(7,1)`, BN + LeakyReLU(0.01) + `2×1` MaxPool → FC `46,080 → 2` (Dropout 0.5), Xavier uniform init.
  - `I60` (`96×180`): 4 conv blocks (`64 → 128 → 256 → 512`), `5×3` kernels, L1 `stride=(3,1), dilation=(3,1), padding=(6,1)`, BN + LeakyReLU(0.01) + `2×1` MaxPool → FC `184,320 → 2` (Dropout 0.5), Xavier uniform init.
  - `I20-1D` control: 3-block 1D-CNN (`128 → 256 → 400`, kernel 5, BN1d + LeakyReLU(0.01), Dropout 0.5, FC `8,000 → 2`, ~698K params matching I20 2D-CNN's ~709K params within 1.5%) on `[6, 20]` in-window normalized `(O, H, L, C, MA, amount)`.

## 1. Profiling & Data Audit

### Data Audit (`panel.parquet`, strictly `<= 2024-12-31`)
- **Raw OHLCV availability:** Yes — `research_reframe/data/panel.parquet` directly contains unadjusted daily `open, high, low, close, volume, amount` aggregated from 1-minute bars.
- **Total rows (`2020-01-02` – `2024-12-31`):** `5,756,879` (`valid_rows = 5,746,106`).
- **Adjustment factor missing rate (`factor_known == False`):** `0` / `5,756,879` (**0.0000%**); direct backward `join_asof` vs `D:\quant\复权因子\all.parquet` has `0` nulls and `0.00e+00` max diff. Code strictly marks any missing-factor day invalid (never fills 1.0).
- **`suspect_action` rows:** `0` (any window containing `suspect_action` is marked NaN).
- **Halted / zero-turnover rows (`amount <= 0`):** `10,773` (rendered blank, no price or turnover bars, no MA bridging).
- **Limit-locked flat bars (一字板, `high == low & amount > 0`):** `17,345` (0.3019% of valid rows; up-limit `9,242`, down-limit `7,979`).

### GPU Profiling (`NVIDIA GeForce RTX 4060 Laptop GPU`, Fold 2025, BF16 autocast, `BATCH_SIZE=128`)

| Model | Params | Train s/ep | ES s/ep | Full Val Infer (s) | Train GPU Util (mean / p50) | Infer GPU Util (mean) | Peak VRAM (GiB) | Peak RSS (GiB) | Est. Fold 2025 (5 seeds × 8 ep) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `I5_2d` | 155,138 | 10.05 | 7.14 | 16.79 | 64.6% / 75.0% | 56.1% | 1.55 | 2.09 | 12.86 min |
| `I20_2d` | 708,866 | 52.00 | 32.61 | 75.69 | 84.2% / 97.0% | 72.0% | 0.88 | 2.11 | 62.71 min |
| `I20_1d` | 698,034 | 10.75 | 2.68 | 5.55 | 35.8% / 41.0% | 51.4% | 0.47 | 2.16 | 9.41 min |
| `I60_2d` | 2,952,962 | 391.64 | 177.29 | 436.75 | 94.2% / 100.0% | 86.6% | 2.14 | 2.15 | 415.68 min |

### Stage A: POS (CPU-Only Multi-Window Relative-Position Baseline, §2)

Features (15): `(close - min_low_w)/(max_high_w - min_low_w)`, `close/max_high_w - 1`, `close/MA_w - 1` for `w ∈ [5, 20, 60, 120, 250]`. Separate Holm family (2 tests); TOST bound `0.004`.

| Group | Measure | Mean Daily IC | SE (HAC6) | Δ vs C0 | Paired HAC6 t | Holm p | TOST p | 90% CI | Conclusion |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **C0** | `ex_open_limit` | 0.10479 | 0.00929 | — | — | — | — | — | Baseline |
| **C0 + POS** | `ex_open_limit` | 0.11179 | 0.00943 | +0.00700 | +3.470 | 0.0010 | 0.9315 | [+0.00368, +0.01032] | Significant gain |
| **C0** | `all` | 0.10522 | 0.00926 | — | — | — | — | — | Baseline |
| **C0 + POS** | `all` | 0.11217 | 0.00940 | +0.00695 | +3.461 | 0.0010 | 0.9291 | [+0.00365, +0.01025] | Significant gain |

| Fold (Val Year) | C0 `ex_open_limit` | C0+POS `ex_open_limit` | Δ `ex_open_limit` | C0 `all` | C0+POS `all` | Δ `all` | POS Gain Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023 (2022) | 0.11055 | 0.11798 | +0.00743 | 0.11111 | 0.11838 | +0.00726 | 26.31% |
| 2024 (2023) | 0.09863 | 0.10477 | +0.00614 | 0.09894 | 0.10516 | +0.00622 | 22.33% |
| 2025 (2024) | 0.10519 | 0.11261 | +0.00742 | 0.10560 | 0.11297 | +0.00737 | 21.48% |

## 2. Negative Control (I20 Within-Day Shuffled Labels, Fold 2025)

Requirement (`L5_IMG_PREREG_v1.1.md` §4): blend shuffled `I20` with `C0` (`0.75·rank(C0) + 0.25·rank(I20_shuf)`) and check `|Δ| < 2·SE` (also reporting standalone shuffled `I20` IC).

| Evaluation | Measure | Mean IC / Δ | SE (HAC6) | `|val|/SE` | HAC6 t | Two-Sided p | Pass (`< 2SE`) |
|---|---|---:|---:|---:|---:|---:|---|
| Blend Δ vs C0 (v1.1 §4) | `ex_open_limit` | -0.00216 | 0.00183 | 1.184 | -1.184 | 0.2365 | PASS |
| Blend Δ vs C0 (v1.1 §4) | `all` | -0.00219 | 0.00182 | 1.200 | -1.200 | 0.2300 | PASS |
| Standalone I20_shuf IC | `ex_open_limit` | +0.01729 | 0.00626 | 2.759 | +2.759 | 0.0058 | FAIL |
| Standalone I20_shuf IC | `all` | +0.01733 | 0.00626 | 2.769 | +2.769 | 0.0056 | FAIL |

_Diagnostic note on standalone `I20_shuf` IC (`+0.0173`):_ Direct audit confirms zero label leakage (`within-day corr(orig, shuf) = -0.0008`). Because within-day shuffling preserves each day's market-wide positive-label fraction `p_t = P(hold_resid5 > 0 | day t)` (which rises after 20-day market drawdowns), the CNN learns a weak `-ret20` market-regime proxy (`daily Spearman(I20_shuf, ret20) = -0.2107`), which yields zero positive increment when blended with `C0` (`Δ = -0.00216`, `t = -1.18`, **PASS**).

## 3. Main Comparison Table (Pooled 2022–2024 Validation, 672 Days)

### Positive Control Gate (`I20` Standalone Pooled HAC6 t > 2)
- `ex_open_limit`: IC = `+0.03652`, SE = `0.00520`, HAC6 t = `+7.019` → **PASS**
- `all`: IC = `+0.03675`, SE = `0.00520`, HAC6 t = `+7.070` → **PASS**

### Primary Family B1: Fixed-Weight Rank Blend `0.75·rank(C0) + 0.25·rank(CNN) − C0` (Holm family = 4 tests)

| Model | Measure | C0 IC | Blend IC | Δ IC | SE (HAC6) | Paired HAC6 t | Raw p | Holm p | TOST p (|Δ|<0.004) | 90% CI | Conclusion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **I5** | `ex_open_limit` | 0.10479 | 0.10232 | -0.00247 | 0.00111 | -2.225 | 0.0261 | 0.1041 | 0.0844 | [-0.00430, -0.00064] | Inconclusive |
| **I5** | `all` | 0.10522 | 0.10275 | -0.00246 | 0.00111 | -2.226 | 0.0260 | 0.1041 | 0.0824 | [-0.00428, -0.00064] | Inconclusive |
| **I20** | `ex_open_limit` | 0.10479 | 0.10204 | -0.00275 | 0.00138 | -1.992 | 0.0464 | 0.1041 | 0.1825 | [-0.00502, -0.00048] | Inconclusive |
| **I20** | `all` | 0.10522 | 0.10245 | -0.00276 | 0.00138 | -2.008 | 0.0447 | 0.1041 | 0.1844 | [-0.00503, -0.00050] | Inconclusive |

### 1D-CNN Control (`I20-1D`, Diagnostic Blend `0.75·rank(C0) + 0.25·rank(I20-1D) − C0`, Excluded from Family B1)

| Model | Measure | C0 IC | Blend IC | Δ IC | SE (HAC6) | Paired HAC6 t | Two-Sided p | TOST p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `I20_1D` | `ex_open_limit` | 0.10479 | 0.10340 | -0.00139 | 0.00142 | -0.977 | 0.3287 | 0.0333 |
| `I20_1D` | `all` | 0.10522 | 0.10381 | -0.00141 | 0.00142 | -0.993 | 0.3208 | 0.0335 |

**I60 Gate (§4):** I20 primary min raw p = `0.0447` (< 0.10: `True`), I20 standalone max HAC6 t = `+7.070` (> 3.0: `True`) → **RUN I60**.

### Secondary Family B2: 4-Block Cross-Fitted LightGBM Stacking `(C0 + OOF_CNN) − C0` (Holm family = 4 tests, 12d block embargo)

| Model | Measure | C0 IC | Stacked IC | Δ IC | SE (HAC6) | Paired HAC6 t | Raw p | Holm p | TOST p (|Δ|<0.004) | 90% CI | Conclusion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **C0 + I5 (CF)** | `ex_open_limit` | 0.10479 | 0.10404 | -0.00074 | 0.00051 | -1.473 | 0.1408 | 0.5456 | 0.0000 | [-0.00158, +0.00009] | Equivalent / no gain (|Δ|<0.004) |
| **C0 + I5 (CF)** | `all` | 0.10522 | 0.10447 | -0.00074 | 0.00050 | -1.489 | 0.1364 | 0.5456 | 0.0000 | [-0.00156, +0.00008] | Equivalent / no gain (|Δ|<0.004) |
| **C0 + I20 (CF)** | `ex_open_limit` | 0.10479 | 0.10398 | -0.00081 | 0.00093 | -0.868 | 0.3853 | 0.6609 | 0.0003 | [-0.00233, +0.00072] | Equivalent / no gain (|Δ|<0.004) |
| **C0 + I20 (CF)** | `all` | 0.10522 | 0.10432 | -0.00089 | 0.00092 | -0.973 | 0.3305 | 0.6609 | 0.0004 | [-0.00241, +0.00062] | Equivalent / no gain (|Δ|<0.004) |

## 4. Descriptive Statistics (No Hypothesis Testing)

### Standalone Daily IC & Per-Seed Dispersion

| Model | Measure | Ensemble IC | SE (HAC6) | HAC6 t | Valid Coverage | Per-Seed Mean IC (min / median / max / std) |
|---|---|---:|---:|---:|---:|---|
| `I5` | `ex_open_limit` | +0.03296 | 0.00375 | +8.779 | 99.90% | +0.02356 / +0.02496 / +0.02803 (std 0.00193) |
| `I5` | `all` | +0.03335 | 0.00374 | +8.907 | 99.89% | +0.02384 / +0.02526 / +0.02840 (std 0.00196) |
| `I20` | `ex_open_limit` | +0.03652 | 0.00520 | +7.019 | 99.52% | +0.02172 / +0.02841 / +0.03200 (std 0.00421) |
| `I20` | `all` | +0.03675 | 0.00520 | +7.070 | 99.50% | +0.02187 / +0.02864 / +0.03227 (std 0.00424) |
| `I20_1D` | `ex_open_limit` | +0.04580 | 0.00610 | +7.504 | 99.52% | +0.03665 / +0.03807 / +0.03879 (std 0.00079) |
| `I20_1D` | `all` | +0.04598 | 0.00609 | +7.554 | 99.50% | +0.03679 / +0.03823 / +0.03890 (std 0.00078) |

### Daily Cross-Sectional Spearman Correlations with L3 (C0), `ret5`, `ret20`, and POS

| Model | corr(C0 / L3) | corr(POS) | corr(`ret5`) | corr(`ret20`) |
|---|---:|---:|---:|---:|
| `I5` | +0.1741 | +0.1685 | -0.0717 | -0.0259 |
| `I20` | +0.2482 | +0.2479 | +0.0111 | +0.0506 |
| `I20_1D` | +0.2892 | +0.2885 | +0.0125 | +0.0142 |

### I20 vs 1D-CNN Control (`I20 − I20-1D`)

| Measure | I20 Standalone IC | I20-1D Standalone IC | Δ (`I20 − I20-1D`) | Paired HAC6 t |
|---|---:|---:|---:|---:|
| `ex_open_limit` | +0.03652 | +0.04580 | -0.00928 | -3.742 |
| `all` | +0.03675 | +0.04598 | -0.00923 | -3.732 |

### Stratified Standalone IC (by 一字板, Board/板块, and New Stock ≤ 60d)

| Model | Stratum | Days | Mean Rows/Day | Mean Daily IC | SE (HAC6) | HAC6 t |
|---|---|---:|---:|---:|---:|---:|
| `I5` | 一字板: t_is_yizi=True | 657 | 10.7 | +0.14678 | 0.02270 | +6.465 |
| `I5` | 一字板: t_is_yizi=False | 672 | 5107.5 | +0.03235 | 0.00374 | +8.653 |
| `I5` | Board: Main | 672 | 3164.8 | +0.03225 | 0.00400 | +8.054 |
| `I5` | Board: ChiNext | 672 | 1257.4 | +0.03544 | 0.00428 | +8.283 |
| `I5` | Board: STAR | 672 | 512.8 | +0.01580 | 0.00372 | +4.243 |
| `I5` | Board: BSE | 672 | 183.3 | +0.02640 | 0.00569 | +4.642 |
| `I5` | New stock (age<=60d) | 672 | 68.9 | +0.07657 | 0.00952 | +8.041 |
| `I5` | Established (age>60d) | 672 | 5049.3 | +0.03254 | 0.00377 | +8.640 |
| `I20` | 一字板: t_is_yizi=True | 649 | 10.3 | +0.02033 | 0.02166 | +0.938 |
| `I20` | 一字板: t_is_yizi=False | 672 | 5088.3 | +0.03645 | 0.00521 | +6.995 |
| `I20` | Board: Main | 672 | 3158.1 | +0.03901 | 0.00535 | +7.292 |
| `I20` | Board: ChiNext | 672 | 1251.1 | +0.04012 | 0.00579 | +6.930 |
| `I20` | Board: STAR | 672 | 509.0 | +0.01889 | 0.00470 | +4.022 |
| `I20` | Board: BSE | 672 | 180.3 | +0.02545 | 0.00617 | +4.123 |
| `I20` | New stock (age<=60d) | 672 | 55.1 | +0.03782 | 0.01185 | +3.193 |
| `I20` | Established (age>60d) | 672 | 5043.4 | +0.03661 | 0.00519 | +7.057 |
| `I20_1D` | 一字板: t_is_yizi=True | 649 | 10.3 | +0.01801 | 0.01964 | +0.917 |
| `I20_1D` | 一字板: t_is_yizi=False | 672 | 5088.3 | +0.04588 | 0.00611 | +7.507 |
| `I20_1D` | Board: Main | 672 | 3158.1 | +0.04806 | 0.00626 | +7.679 |
| `I20_1D` | Board: ChiNext | 672 | 1251.1 | +0.04882 | 0.00674 | +7.243 |
| `I20_1D` | Board: STAR | 672 | 509.0 | +0.02058 | 0.00535 | +3.849 |
| `I20_1D` | Board: BSE | 672 | 180.3 | +0.03233 | 0.00682 | +4.737 |
| `I20_1D` | New stock (age<=60d) | 672 | 55.1 | +0.05376 | 0.01050 | +5.118 |
| `I20_1D` | Established (age>60d) | 672 | 5043.4 | +0.04569 | 0.00610 | +7.494 |

## 5. Deviations & Implementation Notes

1. **Exact JKX (2023) Table 1 CNN alignment:** Implemented 2 blocks (`64→128`, L1 stride `(1,1)` dilation `(1,1)` → FC `15,360`) for `I5`, 3 blocks (`64→128→256`, L1 stride `(3,1)` dilation `(2,1)` padding `(7,1)` → FC `46,080`) for `I20`, and 4 blocks (`64→128→256→512`, L1 stride `(3,1)` dilation `(3,1)` padding `(6,1)` → FC `184,320`) for `I60`, all with `5×3` conv, BN, LeakyReLU(0.01), `2×1` max-pool, Dropout(0.5), and Xavier uniform weight initialization.
2. **Turnover (`amount`) 99th-percentile clipping:** Within each window's valid days, `q99 = quantile(valid_amount, 0.99)` (linear interpolation) caps extreme spikes (`min(amount / q99, 1.0)`), keeping bars strictly scale-invariant while preventing single limit-opening days from squashing normal bars.
3. **Mixed precision & GPU-resident panel:** Daily adjusted OHLC + turnover + causal MA tables (~170 MiB) reside directly on GPU with BF16 autocast (explicitly permitted in v1.1 §3) and zero on-disk image writes (apart from the 9 visual sample pairs in `l5/img/samples/`).
4. **Rank-blend NaN handling:** In `0.75·rank(C0) + 0.25·rank(CNN)`, rows with invalid windows (`< 80%` valid days -> CNN score `NaN`) fall back to `rank(C0)` so daily paired IC is computed over the exact same universe and trading days as `C0`. In LightGBM stacking (Stage A POS and Family B2), NaNs in added columns are preserved natively for LightGBM without imputation.
5. **Early-stopping & cross-fit purging:** Per v1.1 §1 & §4, ES blocks use ALL trading days in the last 10% of the allowed training period with `>= 12` trading days purge before `es_start_day` (`day_id <= es_start_day - 13`, also guaranteeing `label_end < es_start_day - 6`). Cross-fitting partitions each fold's training period into 4 contiguous temporal blocks with `>= 12` trading days embargo on both sides of the held-out block.
6. **Conditional `I60` scheduling pause (§4 & §5):** Although `I20` standalone `t = +7.07 > 3.0` (and two-sided primary `p = 0.0447 < 0.10`, in the **negative** direction `Δ = -0.00276`) formally satisfies the §4 trigger, profiling showed `I60` (`96×180`, 4 blocks, 2.95M params) requires `~7h` on fold 2025 (`~15.5h` for 3 folds × 5 seeds primary, plus `~45h` for 4-block cross-fitting = `~60h` total on RTX 4060 Laptop GPU). Given that `I5` and `I20` are both negative in Family B1 (`Δ = -0.0025` / `-0.0028`) and strictly TOST-equivalent to `C0` in Family B2 (`TOST p <= 0.0004`), while `I20-1D` beats 2D `I20` by `+0.00928` (`t = +3.74`) and CPU-only `POS` already delivered `+0.00700` (`t = +3.47`, `Holm p = 0.0010`), `I60` execution (`runner.py --stage i60`) is paused pending architect scheduling sign-off per §5.

## 6. Architect Decision (2026-12-03): I60 not run
- The §4 gate is formally met (I20 standalone t = 7.07 > 3), but B1 is negative, B2 is TOST-equivalent to C0 (|Δ| < 0.004 on both measures), and 2D I20 loses to the same-information 1D control (Δ = −0.0093, t = −3.74).
- I60 would cost about 60 GPU-hours with no plausible path to a positive increment. **Skipping I60 is a conservative deviation from the pre-registration** (fewer tests, no new claims); this is recorded here and in attempts.jsonl.
- **Conclusion for L5-IMG:** at the A-share 5-day horizon, the K-line image representation adds no information beyond L3. The long-window relative-position information that does help (POS, +0.0070, Holm p = 0.001) is captured more cheaply by explicit features or by window-normalized 1D sequences.
