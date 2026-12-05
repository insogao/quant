# L6 Step 2 — A0 Experiment Report: POS Window Ablation, Literature Long-Window Features, and Daily Baseline `D1`

- **Date:** 2026-12-03
- **Pre-registration (written strictly prior to execution):** `D:\quant\research_reframe\l6\a0\A0_PREREG.md`
- **Binding specification:** `D:\quant\research_reframe\l5_design\L6_SYNTHESIS_v1.0.md` (§1 Rulings 1 & 11; §2 Step 2)
- **Runner & unit tests:** `D:\quant\research_reframe\l6\a0\run_a0.py`, `D:\quant\research_reframe\l6\a0\test_a0_features.py` (**3 / 3 pytest passed**)
- **Machine-readable results:** `D:\quant\research_reframe\l6\a0\results\a0_summary.json` and `D:\quant\research_reframe\l6\a0\results\predictions\fold{2023,2024,2025}_*.parquet`
- **Attempt log:** `216` records (`96` started, `96` completed, `24` selected, `0` failed, `test_access=False`, `holdout_access=False`) logged to `D:\quant\research_reframe\research_log\attempts.jsonl` under `trial_family="l6_a0"`.
- **Compute & boundaries:** CPU-only; elapsed `622.5s`; peak process RSS `3.512 GiB` (`<= 5.0 GiB`); folds `2023 / 2024 / 2025` validating on `2022 / 2023 / 2024` (`672` pooled days); strict cutoff `date <= 2024-12-31`; zero interpolation.

---

## Executive Verdict

1. **Primary Confirmatory Test (Holm `m = 2`) — LONG-WINDOW PREMISE CONFIRMED:**
   Adding `{120, 250}` POS features on top of `C0 + POS{5, 20, 60}` yields **Δ = +0.00484** (`SE = 0.00171`, `HAC6 t = +2.833`, **Holm `p = 0.0092`**, TOST `p = 0.6886`, 90% CI `[+0.00203, +0.00765]`) on `ex_open_limit` and **Δ = +0.00480** (`SE = 0.00170`, `HAC6 t = +2.820`, **Holm `p = 0.0092`**, TOST `p = 0.6813`, 90% CI `[+0.00200, +0.00760]`) on `all` — positive in all three validation years (`2022: +0.00323`, `2023: +0.00862`, `2024: +0.00267`).
   - **Implication for L6 R1:** Per `A0_PREREG.md` §3 and `L6_SYNTHESIS_v1.0.md` §1 Ruling 11, **the 250-day input horizon is empirically justified** (do NOT shrink R1 to 60 days).
2. **POS Window Decomposition (Descriptive):**
   - **Short-window POS `{5, 20}` adds zero gain over `C0`:** `Δ = -0.00111` (`t = -0.94`, TOST `p = 0.0071` → equivalent to zero within `±0.004`).
   - **Medium-window POS `{60}` adds `+0.00215`** (`t = +1.33`, Inconclusive); combining `{5, 20, 60}` gives `+0.00216` (identical to `{60}` alone).
   - **Long-window POS `{120, 250}` alone (`C0 + POS{120, 250}`, `P = 80`) achieves `0.11213` (`ex_open_limit`) / `0.11253` (`all`) — `Δ = +0.00734` over `C0` (`t = +3.44`, unadjusted `p = 0.0006`, positive in all 3 folds)**, matching or slightly edging out full `C1_POS` (`0.11179`) without any `{5, 20}` short-window noise!
3. **Literature Long-Window Features (`LIT_LONG`, Descriptive):**
   - `C0 + LIT_LONG` (`0.10841`) adds `+0.00363` over `C0` (`t = +1.26`, Inconclusive) and trails `C1_POS` by `-0.00337`.
   - Stacking `LIT_LONG` on top of `C1_POS` (`C1_POS + LIT_LONG = 0.11121`) yields **Δ = -0.00058** (`t = -0.35`, TOST `p = 0.0198` → **Equivalent / no gain** within `±0.004`), despite absorbing `42.05%` of LightGBM training split gain (`max5_21` alone takes `9.22%`). `C1_POS` remains the clean, un-beaten tabular baseline (no need to upgrade `C1_POS` with `LIT_LONG`).
4. **Fair Daily-Only Baseline `D1` & Minute-Microstructure Decomposition (Descriptive):**
   - Removing the 27 minute-derived L3 features drops `C0` (`0.10479`) to `D0_DAILY_L3` (`0.09867`, `Δ = -0.00612`, `t = -2.86`, negative in all 3 folds).
   - Adding the 15 daily POS features to the 47 daily L3 features yields **`D1 = 0.10806` (`ex_open_limit`) / `0.10828` (`all`)** — a `+0.00938` (`t = +4.11`) jump over `D0_DAILY_L3`, surpassing minute-enhanced `C0` (`0.10479`) by `+0.00327` and narrowing the remaining minute-feature gap (`C1_POS − D1`) to `+0.00373` (`t = +1.97`). `D1 = 0.10806` is frozen as the fair daily-only tabular benchmark for R1.

---

## 1. Primary Confirmatory Result (Holm Family `m = 2`)

Comparison: **`C1_POS − C0_POS_5_20_60`** = `(C0 + POS{5,20,60,120,250}) − (C0 + POS{5,20,60})` (pooled 672 validation days, daily paired HAC6, TOST bound `±0.004`):

| Measure | `C0 + POS{5,20,60}` | `C1_POS` (`{5..250}`) | Paired `Δ` | HAC6 `SE` | HAC6 `t` | Two-Sided `p` | **Holm `p` (`m=2`)** | TOST `p` (`±0.004`) | 90% CI | Fold 2023 (Val 2022) | Fold 2024 (Val 2023) | Fold 2025 (Val 2024) | Conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`ex_open_limit`** | 0.10695 | 0.11179 | **+0.00484** | 0.00171 | **+2.833** | 0.0046 | **0.0092** | 0.6886 | `[+0.00203, +0.00765]` | `+0.00323` (`t=+1.32`) | `+0.00862` (`t=+2.82`) | `+0.00267` (`t=+0.83`) | **Significant gain** |
| **`all`** | 0.10736 | 0.11217 | **+0.00480** | 0.00170 | **+2.820** | 0.0048 | **0.0092** | 0.6813 | `[+0.00200, +0.00760]` | `+0.00308` (`t=+1.26`) | `+0.00863` (`t=+2.83`) | `+0.00270` (`t=+0.85`) | **Significant gain** |

- Both measures reject the null under Holm `m = 2` (`p_Holm = 0.0092 < 0.05`) and reject equivalence within `±0.004` (`tost_p = 0.689`), with consistent positive sign across all 3 validation years.
- **Note on repeated validation reuse:** As documented in `A0_PREREG.md` §3, these 672 days serve as the shared development panel; this result governs internal architecture selection (retaining the 250-day horizon for R1 rather than shrinking to 60 days).

---

## 2. All Arms Summary (Pooled 672 Validation Days & Per-Fold)

| Arm | Features (`P`) | `ex_open_limit` Mean (`SE`, `t`) | `all` Mean | Val 2022 (`ex`) | Val 2023 (`ex`) | Val 2024 (`ex`) | 3-Fold Mean Extra Gain Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0` (reused) | 74 (Full L3) | `0.10479` (`0.00929`, `+11.29`) | `0.10522` | `0.11055` | `0.09863` | `0.10519` | — |
| `C0_POS_5_20` | 80 (L3 + POS{5,20}) | `0.10368` (`0.00922`, `+11.24`) | `0.10413` | `0.11296` | `0.09447` | `0.10362` | 8.23% |
| `C0_POS_60` | 77 (L3 + POS{60}) | `0.10694` (`0.00917`, `+11.66`) | `0.10732` | `0.11392` | `0.09908` | `0.10782` | 8.79% |
| `C0_POS_5_20_60` | 83 (L3 + POS{5,20,60}) | `0.10695` (`0.00925`, `+11.57`) | `0.10736` | `0.11476` | `0.09614` | `0.10994` | 15.03% |
| **`C0_POS_120_250`** | **80 (L3 + POS{120,250})** | **`0.11213` (`0.00929`, `+12.07`)** | **`0.11253`** | **`0.11682`** | **`0.10814`** | **`0.11144`** | **11.23%** |
| `C1_POS` (reused) | 89 (L3 + POS{5..250}) | `0.11179` (`0.00943`, `+11.85`) | `0.11217` | `0.11798` | `0.10477` | `0.11261` | 23.37% |
| `C0_LIT` | 87 (L3 + 13 LIT_LONG) | `0.10841` (`0.00989`, `+10.96`) | `0.10873` | `0.11190` | `0.10821` | `0.10514` | 32.80% |
| `C1_POS_LIT` | 101 (C1_POS + 12 LIT_LONG) | `0.11121` (`0.00981`, `+11.33`) | `0.11157` | `0.11621` | `0.10685` | `0.11057` | 42.05% |
| `D0_DAILY_L3` | 47 (Daily L3 only) | `0.09867` (`0.00931`, `+10.60`) | `0.09904` | `0.10234` | `0.09265` | `0.10103` | — |
| **`D1`** | **62 (Daily L3 + 15 POS)** | **`0.10806` (`0.00984`, `+10.98`)** | **`0.10828`** | **`0.11132`** | **`0.09914`** | **`0.11371`** | **28.63%** |

---

## 3. Descriptive Pairwise Comparisons (Unadjusted HAC6, `ex_open_limit` & `all`)

*(Outside the primary Holm family; unadjusted two-sided `p` and TOST `p` at `±0.004`.)*

| Comparison | `ex_open_limit` `Δ` (`SE`) | `ex` `t` (`p`) | `ex` TOST `p` | `all` `Δ` (`t`) | Per-Fold `ex` `Δ` (2022 / 2023 / 2024) | Unadjusted Interpretation |
|---|---:|---:|---:|---:|---|---|
| `(C0 + POS{5,20}) − C0` | `-0.00111` (`0.00118`) | `-0.94` (`0.3480`) | **0.0071** | `-0.00108` (`-0.92`) | `+0.00241` / `-0.00416` / `-0.00157` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C0 + POS{60}) − C0` | `+0.00215` (`0.00161`) | `+1.33` (`0.1828`) | 0.1260 | `+0.00210` (`+1.30`) | `+0.00336` / `+0.00046` / `+0.00263` | Inconclusive |
| `(C0 + POS{5,20,60}) − C0` | `+0.00216` (`0.00159`) | `+1.36` (`0.1750`) | 0.1235 | `+0.00215` (`+1.36`) | `+0.00420` / `-0.00248` / `+0.00475` | Inconclusive |
| **`(C0 + POS{120,250}) − C0`** | **`+0.00734` (`0.00213`)** | **`+3.44` (`0.0006`)** | 0.9414 | `+0.00732` (`+3.44`) | `+0.00627` / `+0.00951` / `+0.00625` | Significant gain (all 3 folds positive) |
| `C1_POS − C0` (reference) | `+0.00700` (`0.00202`) | `+3.47` (`0.0005`) | 0.9315 | `+0.00695` (`+3.46`) | `+0.00743` / `+0.00614` / `+0.00742` | Significant gain |
| `(C0 + POS{5,20,60}) − (C0 + POS{5,20})` | `+0.00327` (`0.00160`) | `+2.04` (`0.0414`) | 0.3232 | `+0.00323` (`+2.03`) | `+0.00179` / `+0.00168` / `+0.00633` | Significant gain (from `w=60`) |
| `(C0 + LIT_LONG) − C0` | `+0.00363` (`0.00287`) | `+1.26` (`0.2066`) | 0.4482 | `+0.00352` (`+1.23`) | `+0.00135` / `+0.00958` / `-0.00005` | Inconclusive |
| `(C0 + LIT_LONG) − C1_POS` | `-0.00337` (`0.00216`) | `-1.56` (`0.1186`) | 0.3857 | `-0.00343` (`-1.59`) | `-0.00608` / `+0.00344` / `-0.00747` | Inconclusive (`C1_POS` ahead) |
| **`(C1_POS + LIT_LONG) − C1_POS`** | **`-0.00058` (`0.00166`)** | **`-0.35` (`0.7283`)** | **0.0198** | `-0.00060` (`-0.36`) | `-0.00177` / `+0.00208` / `-0.00204` | **Equivalent / no gain (`\|Δ\|<0.004`)** |
| `D0_DAILY_L3 − C0` (minute gap, no POS) | `-0.00612` (`0.00213`) | `-2.86` (`0.0042`) | 0.8391 | `-0.00618` (`-2.91`) | `-0.00821` / `-0.00597` / `-0.00416` | Significant loss without minute L3 |
| **`D1 − D0_DAILY_L3`** (POS gain on daily L3) | **`+0.00938` (`0.00228`)** | **`+4.11` (`<0.0001`)** | 0.9908 | `+0.00924` (`+4.10`) | `+0.00898` / `+0.00649` / `+0.01268` | Significant gain (all 3 folds strong) |
| `D1 − C0` | `+0.00327` (`0.00291`) | `+1.12` (`0.2614`) | 0.4006 | `+0.00306` (`+1.07`) | `+0.00077` / `+0.00051` / `+0.00852` | Inconclusive (`D1` beats `C0` in all 3 folds) |
| `D1 − C1_POS` (minute gap with POS) | `-0.00373` (`0.00189`) | `-1.97` (`0.0485`) | 0.4435 | `-0.00389` (`-2.13`) | `-0.00666` / `-0.00563` / `+0.00110` | Significant loss (minute edge ~0.0037) |

---

## 4. Feature Importance & Mechanism Diagnostics

1. **Why `{120, 250}` dominates `{5, 20, 60}`:**
   - In `C0_POS_5_20`, short-window POS features absorbed `8.23%` of LightGBM gain (`pos_range_20`: `2.94%`, `pos_ma_20`: `2.06%`) yet **reduced** validation IC by `-0.00111` (TOST equivalent to zero) — because L3 already contains `ret5`, `ret20`, `ret1_ema{2..64}`, `close_location`, and intraday returns at the `<= 20d` scale.
   - In `C0_POS_120_250`, the 6 long-window features absorbed `11.23%` of gain evenly across `pos_ma_250` (`2.37%`), `pos_ma_120` (`2.34%`), `pos_range_250` (`2.32%`), `pos_range_120` (`1.58%`), `pos_high_120` (`1.42%`), and `pos_high_250` (`1.20%`), delivering **+0.00734** validation IC — slightly more than all 15 POS features combined (`+0.00700`).
   - *Practical takeaway:* For both R0 net-return turnover analysis and future tabular baselines, `POS{120, 250}` delivers the full signal without short-window `{5, 20}` noise.
2. **Why `LIT_LONG` fails to improve on `C1_POS`:**
   - In `C1_POS_LIT`, `max5_21` (Bali, Cakici & Whitelaw 2011) grabbed `9.22%` of total LightGBM split gain — nearly 4× any single POS feature — yet validation IC fell `-0.00058` (`t = -0.35`, TOST equivalent to zero). In `C0_LIT`, `LIT_LONG` (`max5_21`: `10.05%`, `vol_60`: `2.91%`, `max1_21`: `2.39%`, `days_since_52w_high`: `2.36%`, `mom_6_1`: `2.31%`) boosted 2023 validation (`+0.00958`) but added nothing in 2024 (`-0.00005`). Relative-position anchors (`pos_range`, `pos_ma`, `pos_high` at `120/250d`) are far more stable across regimes than raw momentum / MAX / Amihud additions.
3. **Daily vs Minute Information Decomposition (`D0_DAILY_L3` & `D1`):**
   - Full list of 47 daily-computable L3 features vs 27 minute-derived L3 features is frozen in `A0_PREREG.md` §5 and `a0_summary.json`.
   - Without POS, minute microstructure (`open30`, `close30`, `morning`, `afternoon`, `min_skew`, `down_share`, `pv_corr`, `open/close_volume_share`, `rv_{ema,diff,z}{2..64}`) contributes `+0.00612` IC (`C0` vs `D0_DAILY_L3`).
   - With POS, `D1` jumps `+0.00938` (`0.09867 -> 0.10806`), cutting the minute-feature gap nearly in half to `+0.00373` (`C1_POS = 0.11179` vs `D1 = 0.10806`). This confirms both reviews' Ruling 1: asking a daily-only neural network R1 to beat `C1_POS` standalone is structurally confounded by the `~0.0037` minute-bar gap, whereas comparing standalone R1 against **`D1 = 0.10806`** is exact and information-matched.
4. **Long-window NaN rates (`250d` truncation confirms Step 3 priority):**
   - On Fold 2023 (train 2020–2021), `tr_dist_52w_high` / `tr_pos_range_250` is NaN on **47.98%** of training rows (`49.27%` for `mom_12_1`), dropping to `34.37%` (Fold 2024) and `27.30%` (Fold 2025), vs `2.6%–7.5%` on validation years. Because A0 confirms the `{120, 250}` horizon is where the real signal lives, handling 2020 left-truncation (either downloading 2018–2019 daily bars per `l6/data_audit/REPORT.md` §1.3 or applying Ruling 3's random left-crop + new-listing channel) is directly relevant before R1 GPU training.
