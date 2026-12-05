# L6 Step 2c — A0-ACC Experiment Report: Second-Derivative / Acceleration Indicators (`ACC`)

- **Date:** 2026-12-03
- **Pre-registration (written strictly prior to execution):** `D:\quant\research_reframe\l6\a0_acc\A0ACC_PREREG.md`
- **Extends:** `D:\quant\research_reframe\l6\a0\A0_PREREG.md`, `D:\quant\research_reframe\l6\a0\REPORT.md`, `D:\quant\research_reframe\l6\a0_vol\A0VOL_PREREG.md`, `D:\quant\research_reframe\l6\a0_vol\REPORT.md`
- **Runner & unit tests:** `D:\quant\research_reframe\l6\a0_acc\run_a0_acc.py`, `D:\quant\research_reframe\l6\a0_acc\test_a0_acc_features.py` (**3 / 3 pytest passed** — strict causality, exact formulas + `<80%` / `suspect_action` / halt / zero-vol masks, price & amount scale invariance)
- **Machine-readable results:** `D:\quant\research_reframe\l6\a0_acc\results\a0_acc_summary.json` and `D:\quant\research_reframe\l6\a0_acc\results\predictions\fold{2023,2024,2025}_*.parquet`
- **Attempt log:** `162` records (`72` started, `72` completed, `18` selected, `0` failed, `test_access=False`, `holdout_access=False`) appended to `D:\quant\research_reframe\research_log\attempts.jsonl` under `trial_family="l6_a0_acc"`.
- **Compute & boundaries:** CPU-only; elapsed `651.6s`; peak process RSS `4.979 GiB` (`<= 5.0 GiB`, max logged per-fit RSS `4.712 GiB`); folds `2023 / 2024 / 2025` validating on `2022 / 2023 / 2024` (`672` pooled days); strict cutoff `date <= 2024-12-31` (`panel.max_date = 2024-12-31`); zero interpolation; zero modifications to existing files outside `attempts.jsonl`.

---

## Executive Verdict

1. **Primary Confirmatory Test (Holm `m = 2`) — SIGNIFICANT LOSS (NO INCREMENTAL ALPHA; ACTIVELY DEGRADES `C1_POS`):**
   Adding the 31 causal second-derivative / acceleration features (`ACC`: standard & slow MACD DIF/DEA/HIST/ΔHIST/age/DIF-turn + MA5/MA20/MA60 slope & slope-change for adjusted price, plus log-amount MACD HIST & MA slope-change) on top of `C1_POS` yields **Δ = -0.00430** (`SE = 0.00144`, `HAC6 t = -2.991`, two-sided `p = 0.0028`, **Holm `p = 0.0054`**, TOST `p = 0.5822`, 90% CI `[-0.00666, -0.00193]`) on `ex_open_limit` and **Δ = -0.00430** (`SE = 0.00143`, `HAC6 t = -3.002`, two-sided `p = 0.0027`, **Holm `p = 0.0054`**, TOST `p = 0.5830`, 90% CI `[-0.00666, -0.00194]`) on `all`.
   - Performance drops in **all three validation years** (`2022: -0.00134`, `2023: -0.00291`, `2024: -0.00865` on `ex_open_limit`), erasing more than 60% of `POS`'s `+0.00700` gain over `C0` (`0.11179 → 0.10749`).
   - Per `A0ACC_PREREG.md` §5, `ACC` is decisively rejected (`Δ < 0`, Holm `p = 0.0054`).
2. **Speed Split (Descriptive: Standard vs Slow) — BOTH SPEEDS SIGNIFICANTLY DEGRADE `C1_POS`:**
   - `C1_POS + ACC_STD` (`MACD(12,26,9)` + `MA5/MA20`, 17 features): **Δ = -0.00254** (`SE = 0.00111`, `t = -2.29`, unadjusted `p = 0.0218`, 90% CI `[-0.00436, -0.00072]`) — **Significant loss**.
   - `C1_POS + ACC_SLOW` (`MACD(60,130,45)` + `MA60`, 14 features): **Δ = -0.00304** (`SE = 0.00144`, `t = -2.11`, unadjusted `p = 0.0350`, 90% CI `[-0.00541, -0.00067]`) — **Significant loss**.
   - `ACC_SLOW − ACC_STD`: `Δ = -0.00050` (`t = -0.32`, **TOST `p = 0.0114`** → equivalent within `±0.004`). Slow-horizon MACD/MA60 acceleration does **not** inherit A0's long-window `POS{120,250}` edge.
3. **Modality Split (Descriptive: Price vs Log-Amount) — PRICE ACCELERATION DRIVES THE LOSS; AMOUNT ACCELERATION IS EQUIVALENT TO ZERO:**
   - `C1_POS + ACC_PRICE` (20 price MACD/MA features): **Δ = -0.00287** (`SE = 0.00134`, `t = -2.14`, unadjusted `p = 0.0326`, 90% CI `[-0.00507, -0.00066]`) — **Significant loss**.
   - `C1_POS + ACC_AMT` (11 log-amount MACD HIST & MA slope-change features): **Δ = -0.00075** (`SE = 0.00096`, `t = -0.78`, unadjusted `p = 0.4368`, **TOST `p = 0.0004`**, 90% CI `[-0.00233, +0.00083]`) — **Equivalent / no gain (`|Δ| < 0.004`)**.
4. **Daily-Only Baseline `D1 + ACC` (Descriptive) — SIGNIFICANT LOSS ON `D1` TOO:**
   - Adding `ACC` to `D1` drops `0.10806 → 0.10474` (`ex_open_limit`) and `0.10828 → 0.10501` (`all`): **Δ = -0.00331** (`SE = 0.00143`, `t = -2.31`, unadjusted `p = 0.0209`, 90% CI `[-0.00567, -0.00095]`) — **Significant loss**, pulling `D1_ACC` all the way down to `C0` (`0.10479`, `Δ = -0.00004`) and widening the deficit against `C1_POS` to `-0.00704` (`t = -3.41`).
5. **Takeaway for L6:**
   - **Keep `C1_POS` (`0.11179`) and `D1` (`0.10806`) strictly frozen.** Across all three L6 A0 tabular extensions (`LIT_LONG`: `-0.00058`, `VOLPOS`: `-0.00012`, `ACC`: `-0.00430`), none improves on `C1_POS`, and `ACC` actively harms generalization.
   - **Answer to user's question:** Second-derivative / acceleration indicators (MACD DIF/DEA/HIST, ΔHIST, HIST sign-change duration, DIF turning-point flags, MA slope & curvature) do **not** add out-of-sample 5-day cross-sectional information beyond `C1_POS`. L3 (`C0`) already contains 1st- and 2nd-order return/turnover/volatility EMA differences (`ret1_{ema,diff,z}{2..64}`, `log_amount_{ema,diff,z}{2..64}`, `rv_{ema,diff,z}{2..64}`), and adding further explicit price derivatives causes greedy split-gain substitution (`19.65%` gain share) and premature early stopping (`137 → 64` trees in Fold 2025 for `C1_POS_ACC`; `242 → 42` trees for `D1_ACC`).

---

## 1. Primary Confirmatory Result (Holm Family `m = 2`)

Comparison: **`(C1_POS + ACC) − C1_POS`** (pooled 672 validation days, daily paired HAC6, TOST bound `±0.004`):

| Measure | `C1_POS` (`P=89`) | `C1_POS + ACC` (`P=120`) | Paired `Δ` | HAC6 `SE` | HAC6 `t` | Two-Sided `p` | **Holm `p` (`m=2`)** | TOST `p` (`±0.004`) | 90% CI | Fold 2023 (Val 2022) | Fold 2024 (Val 2023) | Fold 2025 (Val 2024) | Conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`ex_open_limit`** | 0.11179 | 0.10749 | **-0.00430** | 0.00144 | **-2.991** | 0.0028 | **0.0054** | 0.5822 | `[-0.00666, -0.00193]` | `-0.00134` (`t=-0.76`) | `-0.00291` (`t=-2.08`) | `-0.00865` (`t=-2.44`) | **Significant loss** |
| **`all`** | 0.11217 | 0.10787 | **-0.00430** | 0.00143 | **-3.002** | 0.0027 | **0.0054** | 0.5830 | `[-0.00666, -0.00194]` | `-0.00113` (`t=-0.64`) | `-0.00291` (`t=-2.07`) | `-0.00886` (`t=-2.53`) | **Significant loss** |

---

## 2. All Arms Summary (Pooled 672 Validation Days & Per-Fold)

| Arm | Features (`P`) | `ex_open_limit` Mean (`SE`, `t`) | `all` Mean | Val 2022 (`ex`) | Val 2023 (`ex`) | Val 2024 (`ex`) | 3-Fold Mean `POS` Gain | 3-Fold Mean `ACC` Gain | Trees (`2023/2024/2025`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C0` (reused) | 74 (Full L3) | `0.10479` (`0.00929`, `+11.29`) | `0.10522` | `0.11055` | `0.09863` | `0.10519` | — | — | — |
| `C1_POS` (reused) | 89 (L3 + 15 POS) | `0.11179` (`0.00943`, `+11.85`) | `0.11217` | `0.11798` | `0.10477` | `0.11261` | 23.37% | — | `176 / 53 / 137` |
| **`C1_POS_ACC`** | **120 (C1_POS + 31 ACC)** | **`0.10749` (`0.00956`, `+11.24`)** | **`0.10787`** | `0.11664` | `0.10186` | `0.10397` | 15.04% | 19.65% | `176 / 57 / 64` |
| `C1_POS_ACC_STD` | 106 (C1_POS + 17 STD) | `0.10925` (`0.00960`, `+11.39`) | `0.10957` | `0.11878` | `0.10047` | `0.10849` | 19.94% | 11.34% | `162 / 50 / 110` |
| `C1_POS_ACC_SLOW` | 103 (C1_POS + 14 SLOW) | `0.10875` (`0.00946`, `+11.49`) | `0.10907` | `0.11554` | `0.10541` | `0.10530` | 17.91% | 11.47% | `139 / 79 / 66` |
| `C1_POS_ACC_PRICE` | 109 (C1_POS + 20 PRICE) | `0.10892` (`0.00958`, `+11.37`) | `0.10923` | `0.11841` | `0.10243` | `0.10592` | 16.67% | 15.42% | `159 / 43 / 58` |
| `C1_POS_ACC_AMT` | 100 (C1_POS + 11 AMT) | `0.11104` (`0.00951`, `+11.68`) | `0.11140` | `0.11681` | `0.10503` | `0.11128` | 19.69% | 9.88% | `85 / 53 / 124` |
| `D0_DAILY_L3` (reused) | 47 (Daily L3 only) | `0.09867` (`0.00931`, `+10.60`) | `0.09904` | `0.10234` | `0.09265` | `0.10103` | — | — | — |
| `D1` (reused) | 62 (Daily L3 + 15 POS) | `0.10806` (`0.00984`, `+10.98`) | `0.10828` | `0.11132` | `0.09914` | `0.11371` | 28.63% | — | `127 / 103 / 242` |
| **`D1_ACC`** | **93 (D1 + 31 ACC)** | **`0.10474` (`0.00990`, `+10.58`)** | **`0.10501`** | `0.11218` | `0.09693` | `0.10513` | 19.46% | 20.43% | `153 / 65 / 42` |

---

## 3. Descriptive Pairwise Comparisons (Unadjusted HAC6, `ex_open_limit` & `all`)

*(Outside the primary Holm family; unadjusted two-sided `p` and TOST `p` at `±0.004`.)*

| Comparison | `ex_open_limit` `Δ` (`SE`) | `ex` `t` (`p`) | `ex` TOST `p` | `all` `Δ` (`t`) | Per-Fold `ex` `Δ` (2022 / 2023 / 2024) | Unadjusted Interpretation |
|---|---:|---:|---:|---:|---|---|
| `(C1_POS + ACC_STD) − C1_POS` | `-0.00254` (`0.00111`) | `-2.29` (`0.0218`) | 0.0938 | `-0.00260` (`-2.38`) | `+0.00079` / `-0.00430` / `-0.00412` | Significant loss |
| `(C1_POS + ACC_SLOW) − C1_POS` | `-0.00304` (`0.00144`) | `-2.11` (`0.0350`) | 0.2520 | `-0.00309` (`-2.16`) | `-0.00244` / `+0.00065` / `-0.00731` | Significant loss |
| `(C1_POS + ACC_SLOW) − (C1_POS + ACC_STD)` | `-0.00050` (`0.00154`) | `-0.32` (`0.7468`) | **0.0114** | `-0.00050` (`-0.32`) | `-0.00324` / `+0.00494` / `-0.00320` | Equivalent (`\|Δ\|<0.004`) |
| `(C1_POS + ACC_PRICE) − C1_POS` | `-0.00287` (`0.00134`) | `-2.14` (`0.0326`) | 0.1990 | `-0.00294` (`-2.20`) | `+0.00043` / `-0.00233` / `-0.00669` | Significant loss |
| `(C1_POS + ACC_AMT) − C1_POS` | `-0.00075` (`0.00096`) | `-0.78` (`0.4368`) | **0.0004** | `-0.00076` (`-0.80`) | `-0.00117` / `+0.00026` / `-0.00133` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C1_POS + ACC_PRICE) − (C1_POS + ACC_AMT)` | `-0.00212` (`0.00161`) | `-1.32` (`0.1882`) | 0.1214 | `-0.00217` (`-1.35`) | `+0.00160` / `-0.00259` / `-0.00537` | Inconclusive (`ACC_PRICE` worse) |
| `(C1_POS + ACC) − C0` | `+0.00270` (`0.00240`) | `+1.12` (`0.2606`) | 0.2940 | `+0.00265` (`+1.11`) | `+0.00609` / `+0.00323` / `-0.00122` | Inconclusive (vs `+0.00700` for `C1_POS`) |
| **`(D1 + ACC) − D1`** | **`-0.00331` (`0.00143`)** | **`-2.31` (`0.0209`)** | 0.3154 | `-0.00327` (`-2.29`) | `+0.00086` / `-0.00221` / `-0.00858` | **Significant loss** |
| `(D1 + ACC) − D0_DAILY_L3` | `+0.00607` (`0.00231`) | `+2.62` (`0.0087`) | 0.8148 | `+0.00597` (`+2.59`) | `+0.00984` / `+0.00428` / `+0.00410` | Significant gain (from POS only) |
| `(D1 + ACC) − C0` | `-0.00004` (`0.00293`) | `-0.01` (`0.9881`) | 0.0882 | `-0.00021` (`-0.07`) | `+0.00163` / `-0.00170` / `-0.00006` | Inconclusive (erases `D1` edge over `C0`) |
| `(D1 + ACC) − C1_POS` | `-0.00704` (`0.00206`) | `-3.41` (`0.0006`) | 0.9299 | `-0.00716` (`-3.54`) | `-0.00580` / `-0.00784` / `-0.00748` | Significant loss |
| `(D1 + ACC) − (C1_POS + ACC)` (minute gap) | `-0.00274` (`0.00164`) | `-1.67` (`0.0945`) | 0.2219 | `-0.00286` (`-1.77`) | `-0.00446` / `-0.00493` / `+0.00116` | Inconclusive |

---

## 4. Feature Importance & Mechanism Diagnostics

### 4.1 Gain Share Decomposition (`C1_POS_ACC` & `D1_ACC`, 3-Fold Mean)

| `ACC` Sub-Family | Features | `C1_POS_ACC` Gain Share | `D1_ACC` Gain Share | Top Feature (`C1_POS_ACC` / `D1_ACC`) |
|---|---:|---:|---:|---|
| Price MACD Standard `(12, 26, 9)` | 7 | 4.75% | 5.11% | `acc_p_macd_dhist1_std` (`1.51%` / `1.45%`) |
| Price MACD Slow `(60, 130, 45)` | 7 | 4.93% | 5.19% | `acc_p_macd_dea_slow` (`1.08%` / `1.10%`) |
| Price MA Slope (`MA5/20/60`) | 3 | 2.53% | 2.42% | `acc_p_ma_slope_60` (`1.15%` / `1.20%`) |
| Price MA Slope-Change (`MA5/20/60`) | 3 | 2.06% | 1.65% | `acc_p_ma_acc_20` (`0.79%` / `0.59%`) |
| Log-Amount MACD Standard `(12, 26, 9)` | 4 | 1.79% | 2.12% | `acc_a_macd_hist_std` (`0.64%` / `0.95%`) |
| Log-Amount MACD Slow `(60, 130, 45)` | 4 | 2.25% | 2.50% | `acc_a_macd_hist_age_slow` (`0.99%` / `0.90%`) |
| Log-Amount MA Slope-Change (`MA5/20/60`) | 3 | 1.35% | 1.45% | `acc_a_ma_acc_60` (`0.79%` / `0.77%`) |
| **Total `ACC`** | **31** | **19.65%** | **20.43%** | **Price: `14.27%` / `14.37%`; Amount: `5.39%` / `6.07%`** |

### 4.2 Why `ACC` Actively Degrades Out-of-Sample IC (`-0.00430`, Holm `p = 0.0054`)

1. **Greedy Split-Gain Displacement & Premature Early Stopping on Noisy Price Derivatives:**
   - In `C1_POS_ACC`, `ACC` absorbs `19.65%` of total LightGBM split gain — displacing `POS` from `23.37% → 15.04%` (`-8.33 pp`) and `L3` from `76.63% → 65.31%` (`-11.32 pp`). In `D1_ACC`, `ACC` absorbs `20.43%`, displacing `POS` from `28.63% → 19.46%` (`-9.17 pp`).
   - Because high-order price derivatives (`acc_p_macd_dhist1_std`, `acc_p_ma_slope_60`, `acc_p_macd_dea_slow`, `acc_p_macd_dhist3_slow`) greedily fit in-sample trend/curvature noise, validation L2 loss deteriorates much earlier — triggering premature early stopping in 2024 validation (Fold 2025): `C1_POS` trains `137` trees (`IC_ex = 0.11261`), whereas `C1_POS_ACC` stops at **`64` trees** (`0.10397`, `-0.00865`), `C1_POS_ACC_PRICE` stops at **`58` trees** (`0.10592`, `-0.00669`), `C1_POS_ACC_SLOW` stops at **`66` trees** (`0.10530`, `-0.00731`), and `D1_ACC` collapses from `242` trees (`D1`: `0.11371`) to **`42` trees** (`0.10513`, `-0.00858`).
   - Conversely, `C1_POS_ACC_AMT` (11 log-amount features, `9.88%` gain share) does **not** collapse Fold 2025 tree depth (`124` vs `137` trees) and stays strictly TOST-equivalent to `C1_POS` (`Δ = -0.00075`, TOST `p = 0.0004`).
2. **Existing L3 Overlap & High-Pass Noise Amplification:**
   - As audited in `A0ACC_PREREG.md` §2, L3 (`BASE_74`) already contains 1st- and 2nd-order causal filters of daily returns (`ret1_{ema,diff,z}{2..64}`), 1st-order causal filters of turnover (`log_amount_{ema,diff,z}{2..64}`), and 1st-order causal filters of intraday realized volatility (`rv_{ema,diff,z}{2..64}`), while `POS` already contains `pos_ma_{5,20,60,120,250}`.
   - Numerical differentiation acts as a high-pass filter: stacking 31 explicit 1st/2nd/3rd-order derivatives (`HIST`, `ΔHIST`, `MA` curvature, discrete inflection flags) amplifies high-frequency noise and regime-specific trend overfitting rather than uncovering orthogonal cross-sectional signal.
3. **NaN Profile Confirms Clean Left-Truncation & Zero Interpolation:**
   - Standard-speed `ACC` training NaN rates are `4.42%–8.15%` (Fold 2023), `3.23%–5.91%` (Fold 2024), `2.57%–4.69%` (Fold 2025), and `0.26%–1.47%` on validation years.
   - Slow-speed `ACC` (`W_macd = 175`) training NaN rates are `15.95%–35.18%` (Fold 2023), `11.42%–25.14%` (Fold 2024), `9.03%–19.96%` (Fold 2025), and `0.63%–5.36%` on validation years — consistent with strict `<80%` valid-day and zero-`suspect_action` masking without interpolation.
4. **Complete L6 A0 Series Summary (`A0` + `A0-VOL` + `A0-ACC`):**
   - `POS{120, 250}` over `C0 + POS{5, 20, 60}`: **`+0.00484`** (`Holm p = 0.0092`, **Confirmed gain**).
   - `LIT_LONG` over `C1_POS`: **`-0.00058`** (`TOST p = 0.0198`, **Equivalent / no gain**).
   - `VOLPOS` over `C1_POS`: **`-0.00012`** (`TOST p = 0.0001`, **Equivalent / no gain**).
   - `ACC` over `C1_POS`: **`-0.00430`** (`Holm p = 0.0054`, **Significant loss**).
   - `ACC` over `D1`: **`-0.00331`** (`unadj p = 0.0209`, **Significant loss**).

   Across all three CPU tabular ablations, long-window cross-sectional alpha above L3 resides specifically in **price-level relative-position geometry (`POS{120, 250}`)** — not in canonical momentum/volatility/illiquidity (`LIT_LONG`), long-window price-volume (`VOLPOS`), or second-derivative/acceleration indicators (`ACC`). Both `C1_POS` (`0.11179`) and `D1` (`0.10806`) remain strictly frozen.
