# L6 Step 2b — A0-VOL Experiment Report: Long-Window Price-Volume Features (`VOLPOS`)

- **Date:** 2026-12-03
- **Pre-registration (written strictly prior to execution):** `D:\quant\research_reframe\l6\a0_vol\A0VOL_PREREG.md`
- **Extends:** `D:\quant\research_reframe\l6\a0\A0_PREREG.md`, `D:\quant\research_reframe\l6\a0\REPORT.md`
- **Runner & unit tests:** `D:\quant\research_reframe\l6\a0_vol\run_a0_vol.py`, `D:\quant\research_reframe\l6\a0_vol\test_a0_vol_features.py` (**3 / 3 pytest passed** — strict causality, exact formulas + `<80%` / `suspect_action` masks, price & amount scale invariance)
- **Machine-readable results:** `D:\quant\research_reframe\l6\a0_vol\results\a0_vol_summary.json` and `D:\quant\research_reframe\l6\a0_vol\results\predictions\fold{2023,2024,2025}_*.parquet`
- **Attempt log:** `162` records (`72` started, `72` completed, `18` selected, `0` failed, `test_access=False`, `holdout_access=False`) appended to `D:\quant\research_reframe\research_log\attempts.jsonl` under `trial_family="l6_a0_vol"`.
- **Compute & boundaries:** CPU-only; elapsed `661.5s`; peak process RSS `3.347 GiB` (`<= 5.0 GiB`); folds `2023 / 2024 / 2025` validating on `2022 / 2023 / 2024` (`672` pooled days); strict cutoff `date <= 2024-12-31` (`panel.max_date = 2024-12-31`); zero interpolation; zero modifications to existing files outside `attempts.jsonl`.

---

## Executive Verdict

1. **Primary Confirmatory Test (Holm `m = 2`) — STRICT EQUIVALENCE / ZERO MARGINAL GAIN:**
   Adding the 18 causal long-window price-volume features (`VOLPOS{60, 120, 250}`) on top of `C1_POS` yields **Δ = -0.00012** (`SE = 0.00104`, `HAC6 t = -0.111`, **Holm `p = 1.0000`**, **TOST `p = 0.0001`**, 90% CI `[-0.00182, +0.00159]`) on `ex_open_limit` and **Δ = -0.00017** (`SE = 0.00103`, `HAC6 t = -0.167`, **Holm `p = 1.0000`**, **TOST `p = 0.0001`**, 90% CI `[-0.00186, +0.00152]`) on `all`.
   - Per `A0VOL_PREREG.md` §4, **statistical equivalence to zero within `±0.004` is decisively established** (`TOST p = 0.0001`, ruling out even a `+0.0016` gain at 95% one-sided confidence). Every individual validation year is near zero (`2022: +0.00020`, `2023: -0.00060`, `2024: +0.00005`).
2. **Per-Window Split (Descriptive) — ALL HORIZONS EQUIVALENT TO ZERO:**
   - `C1_POS + VOLPOS{60}`: `Δ = -0.00031` (`t = -0.31`, TOST `p = 0.0001`).
   - `C1_POS + VOLPOS{120}`: `Δ = -0.00057` (`t = -0.78`, TOST `p < 0.0001`).
   - `C1_POS + VOLPOS{250}`: `Δ = +0.00085` (`SE = 0.00060`, `t = +1.42`, unadjusted `p = 0.1555`, **TOST `p < 0.0001`**, 90% CI `[-0.00013, +0.00183]`) — tiny, non-significant positive tick concentrated solely in 2024 (`+0.00265`, negative in 2022 `-0.00076`) and strictly equivalent to zero within `±0.004`.
   - `C1_POS + VOLPOS{120, 250}`: `Δ = +0.00006` (`t = +0.07`, TOST `p < 0.0001`).
3. **Daily-Only Baseline `D1 + VOLPOS` (Descriptive) — ALSO EQUIVALENT TO `D1`:**
   - Adding `VOLPOS` to `D1` (`0.10806` → `0.10875` `ex_open_limit`; `0.10828` → `0.10900` `all`) produces **Δ = +0.00070** (`SE = 0.00096`, `t = +0.73`, `p = 0.4646`, **TOST `p = 0.0003`**, 90% CI `[-0.00087, +0.00227]`) — **Equivalent / no gain (`|Δ| < 0.004`)**.
   - Even when minute-derived features (including intraday `pv_corr` and `open/close_volume_share`) are absent, daily long-window price-volume features do not meaningfully close the minute-microstructure gap (`D1_VOLPOS − C1_POS = -0.00303`, `D1_VOLPOS − C1_POS_VOLPOS = -0.00292`).
4. **Takeaway for L6:**
   - **Keep `C1_POS` (`0.11179`) and `D1` (`0.10806`) frozen** — neither `LIT_LONG` (`-0.00058`, TOST `p = 0.0198`) nor `VOLPOS` (`-0.00012`, TOST `p = 0.0001`) adds signal over `C1_POS`.
   - **Answer to user's question:** Long-window price-volume relationships (`vol_pos`, `vol_ratio`, `vol_up_share`, `vol_pv_corr`, `vol_vwap_dist`, `vol_pos_x_ratio` at 60/120/250d) do **not** add incremental 5-day cross-sectional information beyond `L3 + POS`. The long-window edge uncovered in A0 (`+0.00734` for `POS{120, 250}`) is specifically a **price-anchor / price-path geometry** effect, whereas turnover information is already saturated by L3's multi-scale `log_amount_{ema,diff,z}{2..64}` filters and `amount_ratio`.

---

## 1. Primary Confirmatory Result (Holm Family `m = 2`)

Comparison: **`(C1_POS + VOLPOS) − C1_POS`** (pooled 672 validation days, daily paired HAC6, TOST bound `±0.004`):

| Measure | `C1_POS` (`P=89`) | `C1_POS + VOLPOS` (`P=107`) | Paired `Δ` | HAC6 `SE` | HAC6 `t` | Two-Sided `p` | **Holm `p` (`m=2`)** | **TOST `p` (`±0.004`)** | 90% CI | Fold 2023 (Val 2022) | Fold 2024 (Val 2023) | Fold 2025 (Val 2024) | Conclusion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`ex_open_limit`** | 0.11179 | 0.11167 | **-0.00012** | 0.00104 | **-0.111** | 0.9114 | **1.0000** | **0.0001** | `[-0.00182, +0.00159]` | `+0.00020` (`t=+0.12`) | `-0.00060` (`t=-0.43`) | `+0.00005` (`t=+0.02`) | **Equivalent / no gain** |
| **`all`** | 0.11217 | 0.11200 | **-0.00017** | 0.00103 | **-0.167** | 0.8677 | **1.0000** | **0.0001** | `[-0.00186, +0.00152]` | `+0.00022` (`t=+0.14`) | `-0.00064` (`t=-0.46`) | `-0.00009` (`t=-0.04`) | **Equivalent / no gain** |

---

## 2. All Arms Summary (Pooled 672 Validation Days & Per-Fold)

| Arm | Features (`P`) | `ex_open_limit` Mean (`SE`, `t`) | `all` Mean | Val 2022 (`ex`) | Val 2023 (`ex`) | Val 2024 (`ex`) | 3-Fold Mean `POS` Gain | 3-Fold Mean `VOLPOS` Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` (reused) | 74 (Full L3) | `0.10479` (`0.00929`, `+11.29`) | `0.10522` | `0.11055` | `0.09863` | `0.10519` | — | — |
| `C1_POS` (reused) | 89 (L3 + 15 POS) | `0.11179` (`0.00943`, `+11.85`) | `0.11217` | `0.11798` | `0.10477` | `0.11261` | 23.37% | — |
| **`C1_POS_VOLPOS`** | **107 (C1_POS + 18 VOLPOS)** | **`0.11167` (`0.00961`, `+11.61`)** | **`0.11200`** | `0.11819` | `0.10417` | `0.11266` | 17.36% | 12.95% |
| `C1_POS_VOL_60` | 95 (C1_POS + 6 VOLPOS{60}) | `0.11148` (`0.00944`, `+11.81`) | `0.11179` | `0.11846` | `0.10436` | `0.11162` | 21.31% | 6.55% |
| `C1_POS_VOL_120` | 95 (C1_POS + 6 VOLPOS{120}) | `0.11122` (`0.00942`, `+11.81`) | `0.11162` | `0.11797` | `0.10388` | `0.11180` | 21.71% | 5.16% |
| `C1_POS_VOL_250` | 95 (C1_POS + 6 VOLPOS{250}) | `0.11264` (`0.00944`, `+11.93`) | `0.11300` | `0.11722` | `0.10542` | `0.11526` | 21.25% | 4.81% |
| `C1_POS_VOL_120_250` | 101 (C1_POS + 12 VOLPOS{120,250}) | `0.11184` (`0.00950`, `+11.78`) | `0.11224` | `0.11870` | `0.10362` | `0.11321` | 18.73% | 8.89% |
| `D0_DAILY_L3` (reused) | 47 (Daily L3 only) | `0.09867` (`0.00931`, `+10.60`) | `0.09904` | `0.10234` | `0.09265` | `0.10103` | — | — |
| `D1` (reused) | 62 (Daily L3 + 15 POS) | `0.10806` (`0.00984`, `+10.98`) | `0.10828` | `0.11132` | `0.09914` | `0.11371` | 28.63% | — |
| **`D1_VOLPOS`** | **80 (D1 + 18 VOLPOS)** | **`0.10875` (`0.00998`, `+10.89`)** | **`0.10900`** | `0.11283` | `0.10020` | `0.11323` | 21.40% | 15.57% |

---

## 3. Descriptive Pairwise Comparisons (Unadjusted HAC6, `ex_open_limit` & `all`)

*(Outside the primary Holm family; unadjusted two-sided `p` and TOST `p` at `±0.004`.)*

| Comparison | `ex_open_limit` `Δ` (`SE`) | `ex` `t` (`p`) | `ex` TOST `p` | `all` `Δ` (`t`) | Per-Fold `ex` `Δ` (2022 / 2023 / 2024) | Unadjusted Interpretation |
|---|---:|---:|---:|---:|---|---|
| `(C1_POS + VOLPOS{60}) − C1_POS` | `-0.00031` (`0.00098`) | `-0.31` (`0.7530`) | **0.0001** | `-0.00037` (`-0.38`) | `+0.00048` / `-0.00041` / `-0.00099` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C1_POS + VOLPOS{120}) − C1_POS` | `-0.00057` (`0.00073`) | `-0.78` (`0.4379`) | **<0.0001** | `-0.00055` (`-0.76`) | `-0.00001` / `-0.00088` / `-0.00081` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C1_POS + VOLPOS{250}) − C1_POS` | `+0.00085` (`0.00060`) | `+1.42` (`0.1555`) | **<0.0001** | `+0.00083` (`+1.40`) | `-0.00076` / `+0.00066` / `+0.00265` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C1_POS + VOLPOS{120,250}) − C1_POS` | `+0.00006` (`0.00079`) | `+0.07` (`0.9415`) | **<0.0001** | `+0.00007` (`+0.09`) | `+0.00072` / `-0.00115` / `+0.00060` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C1_POS + VOLPOS) − (C1_POS + VOLPOS{60})` | `+0.00019` (`0.00087`) | `+0.22` (`0.8247`) | **<0.0001** | `+0.00020` (`+0.23`) | `-0.00028` / `-0.00019` / `+0.00104` | Equivalent / no gain (`\|Δ\|<0.004`) |
| `(C1_POS + VOLPOS) − C0` | `+0.00688` (`0.00236`) | `+2.91` (`0.0036`) | 0.8886 | `+0.00678` (`+2.89`) | `+0.00763` / `+0.00554` / `+0.00748` | Significant gain (from POS) |
| **`(D1 + VOLPOS) − D1`** | **`+0.00070` (`0.00096`)** | **`+0.73` (`0.4646`)** | **0.0003** | `+0.00073` (`+0.77`) | `+0.00151` / `+0.00106` / `-0.00047` | **Equivalent / no gain (`\|Δ\|<0.004`)** |
| `(D1 + VOLPOS) − D0_DAILY_L3` | `+0.01008` (`0.00253`) | `+3.98` (`0.0001`) | 0.9918 | `+0.00997` (`+3.96`) | `+0.01049` / `+0.00755` / `+0.01220` | Significant gain (from POS) |
| `(D1 + VOLPOS) − C0` | `+0.00397` (`0.00306`) | `+1.30` (`0.1952`) | 0.4956 | `+0.00379` (`+1.25`) | `+0.00228` / `+0.00157` / `+0.00805` | Inconclusive |
| `(D1 + VOLPOS) − C1_POS` | `-0.00303` (`0.00203`) | `-1.49` (`0.1353`) | 0.3169 | `-0.00316` (`-1.59`) | `-0.00515` / `-0.00457` / `+0.00062` | Inconclusive (`C1_POS` ahead) |
| `(D1 + VOLPOS) − (C1_POS + VOLPOS)` | `-0.00292` (`0.00179`) | `-1.63` (`0.1037`) | 0.2729 | `-0.00299` (`-1.69`) | `-0.00535` / `-0.00397` / `+0.00057` | Inconclusive (minute gap `~0.0029`) |

---

## 4. Feature Importance & Mechanism Diagnostics

### 4.1 Gain Share Decomposition (`C1_POS_VOLPOS` & `D1_VOLPOS`, 3-Fold Mean)

| Feature Family (sum across `w ∈ {60, 120, 250}`) | `C1_POS_VOLPOS` Gain Share | `D1_VOLPOS` Gain Share | Top Feature (`C1_POS_VOLPOS` / `D1_VOLPOS`) |
|---|---:|---:|---|
| `vol_pv_corr` | 3.35% | 4.10% | `vol_pv_corr_60` (`2.12%` / `2.80%`) |
| `vol_vwap_dist` | 3.21% | 3.27% | `vol_vwap_dist_60` (`1.48%` / `1.72%`) |
| `vol_pos_x_ratio` | 2.06% | 2.82% | `vol_pos_x_ratio_120` (`1.00%` / `1.61%`) |
| `vol_up_share` | 1.58% | 1.71% | `vol_up_share_250` (`0.55%` / `0.83%`) |
| `vol_pos` | 1.40% | 1.49% | `vol_pos_250` (`0.62%` / `0.48%`) |
| `vol_ratio` | 1.35% | 2.17% | `vol_ratio_60` (`0.49%`) / `vol_ratio_250` (`0.92%`) |
| **Total `VOLPOS` (18 features)** | **12.95%** | **15.57%** | By window: `60d: 5.53%`, `120d: 3.49%`, `250d: 3.93%` (`C1_POS_VOLPOS`) |

### 4.2 Why `VOLPOS` Adds Zero Out-of-Sample IC

1. **Pure Split-Gain Substitution (No Orthogonal Signal):**
   In `C1_POS_VOLPOS`, `VOLPOS` captures `12.95%` of total LightGBM split gain, displacing `POS` gain share from `23.37%` → `17.36%` (`-6.01 pp`) and `L3` gain share from `76.63%` → `69.69%` (`-6.94 pp`) while leaving validation IC completely unchanged (`-0.00012`, `t = -0.11`). The same substitution pattern holds in `D1_VOLPOS` (`VOLPOS` takes `15.57%`, `POS` drops `28.63%` → `21.40%`, net `Δ = +0.00070`, TOST equivalent to zero).
2. **Redundancy with Existing L3 Multi-Scale Turnover Filters and Price-Only `POS`:**
   - L3 (`DAILY_L3_47`) already includes `amount_ratio` (20d) and 18 causal `log_amount_{ema,diff,z}{2,4,8,16,32,64}` filters spanning short- to medium-long turnover horizons.
   - `vol_vwap_dist_{w} = adj_close / VWAP_w - 1` (`3.21%` gain share) is heavily collinear with `pos_ma_{w} = adj_close / MA_w - 1` already present in `POS`; replacing time-weighting with turnover-weighting does not improve out-of-sample ranking.
   - `vol_pv_corr_{60}` (`2.12%` in `C1_POS_VOLPOS`, `2.80%` in `D1_VOLPOS`) attracts the single largest `VOLPOS` gain share, yet the `VOLPOS{60}` arm actually drops `-0.00031` relative to `C1_POS` — indicating classic in-sample split overfitting rather than persistent cross-sectional alpha.
3. **NaN Rates Match A0's Left-Truncation Profile:**
   Training-set NaN rates on 250-day `VOLPOS` features mirror `POS_250` (`47.98%–48.53%` in Fold 2023, `34.37%–34.80%` in Fold 2024, `27.30%–27.65%` in Fold 2025; validation years `2.63%–7.73%`), confirming consistent `<80%` valid-day masking with zero interpolation.
4. **Comparison Across L6 A0 / A0-VOL Tabular Extensions:**
   - `POS{120, 250}` over `C0 + POS{5, 20, 60}`: **`+0.00484`** (`Holm p = 0.0092`, confirmed).
   - `LIT_LONG` over `C1_POS`: **`-0.00058`** (`TOST p = 0.0198`, equivalent to zero).
   - `VOLPOS` over `C1_POS`: **`-0.00012`** (`TOST p = 0.0001`, equivalent to zero).
   - `VOLPOS` over `D1`: **`+0.00070`** (`TOST p = 0.0003`, equivalent to zero).

   Together, A0 and A0-VOL show that long-window tabular alpha above L3 resides specifically in **price-level relative position (`POS{120, 250}`)**, not in additional canonical long-window momentum/volatility/illiquidity features (`LIT_LONG`) nor in long-window price-volume relationships (`VOLPOS`).
