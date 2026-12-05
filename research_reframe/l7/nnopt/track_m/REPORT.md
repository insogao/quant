# L7 NNOPT Track M (E044 / I046) — Un-Shackling Minute `MF-owngroup` Report

> **Candidate-Only & Selection-Channel Disclosure:**
> **8th selection channel declared** per [`L7_NNOPT_DESIGN_v0.1.md`](file:///D:/quant/research_reframe/l7_design/L7_NNOPT_DESIGN_v0.1.md). Validation years `2022–2024` are already spent across L5–L7 iterations; all Track M findings are strictly **descriptive / candidate-only** pending a single untouched `2025+` test. Strict `date <= 2024-12-31` enforced on every load; 242-day fixed annualisation used for all return metrics.

- **Verdict (Candidate-Only):** **`NN_NO_GAIN_OVER_ORIG`**
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/track_m/PREREG.md) (`sha256`: `d82e2ca8a685e3f1583f4acb31519238d8ec9e69e16906b55da4c220fdc3e86b`)
- **Fold-2025 Controls Gate (9-cell grid, strict exclusion, zero fix-and-retry):** **`4 / 9` passed** (`Passing`: `['250k_10x', '250k_3x', '250k_1x', '1M_3x']`; `Excluded`: `['58k_10x', '58k_3x', '58k_1x', '1M_10x', '1M_1x']`).
- **Fold-2023-Only Winner (`val=2022`):** **`250k_10x`** (`2022 IC = +0.06181`), promoted to **5-seed ensemble** `(42..46)`.
- **Primary Test (`MF-owngroup(250k_10x, 5-seed) − LGBM-owngroup`, HAC6, TOST `±0.003`):**
  - **2022–2024 Pooled (Full):** `IC = +0.06002` vs `LGBM = +0.06426` → **`ΔIC = -0.00424`** (`SE = 0.00070`, `HAC6 t = -6.05`, `p = 0.0000`, `TOST p = 0.9617`, `90% CI = [-0.00539, -0.00309]` → **`Significant loss`**).
  - **2023–2024 Post-Selection Folds Only:** `IC = +0.05912` vs `LGBM = +0.06319` → **`ΔIC = -0.00407`** (`SE = 0.00089`, `HAC6 t = -4.57`, `p = 0.0000`, `TOST p = 0.8855` → **`Significant loss`**).
  - **Liquid `Q3–Q5`:** `best_5seed = +0.06289` vs `LGBM = +0.06765` (`Δ = -0.00475`, `t = -6.39`, `TOST p = 0.9908`).
- **vs Original `MF-owngroup` (`58k_1x`, 3-seed, exact `l7/mf` equivalent):** `best_5seed = +0.06002` vs `orig = +0.06010` → **`ΔIC = -0.00008`** (`SE = 0.00027`, `HAC6 t = -0.30`, `p = 0.7637`, `TOST p = 0.0000` → **`Equivalent / no gain (|Δ|<0.003)`**).

## 1. Opening Three-Lens & Per-Year Returns Table (Descriptive Daily Translation `0.75·rank(C1_POS) + 0.25·rank(MF)`, V4 Net Ledger, 242-Day Annualisation)

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1_POS Baseline (V4 Net)** | Full | 720 | +26.47% | +26.51% | +23.48% | +11.62 | 1.92 | -39.02% | +0.68 | 0.922 | 17.57x |
| **C1_POS Baseline (V4 Net)** | ex-BSE | 720 | +10.17% | +10.19% | +9.69% | +5.64 | 1.63 | -40.16% | +0.25 | 0.485 | 17.19x |
| **C1_POS Baseline (V4 Net)** | ex-2024-09..11 | 662 | -1.39% | -1.28% | -1.40% | +0.84 | 1.41 | -39.02% | -0.04 | 0.078 | 17.30x |
| **C1_POS Baseline (V4 Net)** | 2022 | 236 | +17.21% | (actual yr) | +16.29% | +8.01 | 1.27 | -26.79% | +0.64 | 0.782 | 18.52x |
| **C1_POS Baseline (V4 Net)** | 2023 | 242 | -0.81% | (actual yr) | -0.82% | +0.03 | 0.37 | -15.82% | -0.05 | 0.005 | 16.72x |
| **C1_POS Baseline (V4 Net)** | 2024 | 242 | +72.96% | (actual yr) | +54.79% | +26.74 | 4.11 | -36.94% | +1.98 | 1.450 | 17.50x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed 14:30 (V4 Net)** | Full | 720 | +4.87% | +4.88% | +4.76% | +3.04 | 1.07 | -34.69% | +0.14 | 0.323 | 17.93x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed 14:30 (V4 Net)** | ex-BSE | 720 | +4.37% | +4.38% | +4.28% | +2.86 | 1.09 | -35.24% | +0.12 | 0.302 | 17.85x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed 14:30 (V4 Net)** | ex-2024-09..11 | 662 | -4.18% | -3.85% | -4.27% | -0.78 | 0.98 | -34.69% | -0.12 | -0.086 | 17.63x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed 14:30 (V4 Net)** | 2022 | 236 | +1.34% | (actual yr) | +1.37% | +1.43 | 0.86 | -22.33% | +0.06 | 0.170 | 18.55x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed 14:30 (V4 Net)** | 2023 | 242 | +9.80% | (actual yr) | +9.35% | +4.21 | 0.34 | -11.72% | +0.84 | 0.788 | 17.48x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed 14:30 (V4 Net)** | 2024 | 242 | +3.53% | (actual yr) | +3.47% | +3.45 | 2.01 | -34.69% | +0.10 | 0.267 | 17.79x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed DayMean (V4 Net)** | Full | 720 | +8.13% | +8.14% | +7.82% | +4.35 | 1.11 | -31.44% | +0.26 | 0.453 | 17.70x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed DayMean (V4 Net)** | ex-BSE | 720 | +7.72% | +7.73% | +7.43% | +4.19 | 1.11 | -32.37% | +0.24 | 0.437 | 17.64x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed DayMean (V4 Net)** | ex-2024-09..11 | 662 | -0.59% | -0.54% | -0.59% | +0.77 | 1.01 | -31.44% | -0.02 | 0.084 | 17.47x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed DayMean (V4 Net)** | 2022 | 236 | +18.78% | (actual yr) | +17.64% | +8.25 | 0.95 | -18.12% | +1.04 | 0.930 | 18.57x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed DayMean (V4 Net)** | 2023 | 242 | +7.46% | (actual yr) | +7.20% | +3.30 | 0.33 | -14.60% | +0.51 | 0.632 | 17.47x |
| **0.75 C1_POS + 0.25 TrackM 250k_10x 5-Seed DayMean (V4 Net)** | 2024 | 242 | -1.14% | (actual yr) | -1.14% | +1.59 | 2.06 | -31.28% | -0.04 | 0.122 | 17.07x |
| **0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)** | Full | 720 | +7.64% | +7.65% | +7.36% | +4.17 | 1.13 | -31.26% | +0.24 | 0.432 | 17.84x |
| **0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)** | ex-BSE | 720 | +7.28% | +7.29% | +7.02% | +4.03 | 1.13 | -31.55% | +0.23 | 0.418 | 17.78x |
| **0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)** | ex-2024-09..11 | 662 | -1.10% | -1.01% | -1.10% | +0.57 | 1.02 | -31.26% | -0.04 | 0.062 | 17.63x |
| **0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)** | 2022 | 236 | +15.50% | (actual yr) | +14.78% | +7.08 | 0.97 | -20.38% | +0.76 | 0.790 | 18.84x |
| **0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)** | 2023 | 242 | +8.60% | (actual yr) | +8.25% | +3.71 | 0.30 | -13.71% | +0.63 | 0.741 | 17.53x |
| **0.75 C1_POS + 0.25 Orig MF-owngroup 58k_1x DayMean (V4 Net)** | 2024 | 242 | -0.76% | (actual yr) | -0.77% | +1.79 | 2.11 | -31.26% | -0.02 | 0.136 | 17.17x |
| **0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)** | Full | 720 | +6.00% | +6.01% | +5.83% | +3.56 | 1.15 | -33.76% | +0.18 | 0.366 | 17.69x |
| **0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)** | ex-BSE | 720 | +5.68% | +5.69% | +5.53% | +3.44 | 1.15 | -34.46% | +0.16 | 0.353 | 17.65x |
| **0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)** | ex-2024-09..11 | 662 | -2.30% | -2.12% | -2.32% | +0.09 | 1.04 | -33.76% | -0.07 | 0.010 | 17.47x |
| **0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)** | 2022 | 236 | +15.76% | (actual yr) | +15.01% | +7.13 | 0.92 | -18.81% | +0.84 | 0.816 | 18.48x |
| **0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)** | 2023 | 242 | +6.40% | (actual yr) | +6.21% | +2.89 | 0.33 | -15.54% | +0.41 | 0.556 | 17.16x |
| **0.75 C1_POS + 0.25 LGBM-owngroup DayMean (V4 Net)** | 2024 | 242 | -3.45% | (actual yr) | -3.51% | +0.75 | 2.19 | -31.95% | -0.11 | 0.056 | 17.45x |

## 2. Fold-2025 GPU Profiling Gate & 3×3 Pre-Fold Controls Matrix (STRICT EXCLUSION, ZERO FIX-AND-RETRY)

- **GPU Profiling & Precision Gate (`NVIDIA GeForce RTX 4060 Laptop GPU`):** **PASS** — `Monitor` steady-state GPU utilization **`98.8%`** (`>= 70%`, `22` samples), throughput `1M = 954,461` rows/s (`250k = 2,712,550`, `58k = 2,973,726`), `bf16` vs `fp32` `|ΔIC| = 0.000005` (`< 1e-3`), peak VRAM **`1.35 GiB`** (`<= 3.0 GiB`), RSS `3.62 GiB`.

| Cell (`cap_wd`) | Params (`cross_in`) | PC-1 `s=0.30 / 0.50` `t` | NegCtrl-shuf `abs / vs_own / vs_lat` `t` | NegCtrl-swap `ΔIC` (`t`) | `||W_cross||` (swap) | Status |
|---|---:|---:|---|---:|---:|---|
| **`58k_10x`** | 58,997 (6,272) | +61.8 / +70.6 | +0.11 / -0.67 / +0.55 | -0.00208 (-3.30) | 5.24 | **EXCLUDED** (NegCtrl-swap) |
| **`58k_3x`** | 58,997 (6,272) | +61.9 / +70.6 | +0.12 / -0.67 / +0.55 | -0.00209 (-3.32) | 5.29 | **EXCLUDED** (NegCtrl-swap) |
| **`58k_1x`** | 58,997 (6,272) | +61.9 / +70.6 | +0.10 / -0.68 / +0.54 | -0.00209 (-3.32) | 5.30 | **EXCLUDED** (NegCtrl-swap) |
| **`250k_10x`** | 247,745 (14,336) | +61.8 / +68.6 | -0.52 / -1.58 / -0.50 | +0.00080 (+0.98) | 7.68 | **PASS** |
| **`250k_3x`** | 247,745 (14,336) | +61.8 / +68.6 | -0.51 / -1.57 / -0.49 | +0.00079 (+0.96) | 7.74 | **PASS** |
| **`250k_1x`** | 247,745 (14,336) | +61.8 / +68.6 | -0.50 / -1.56 / -0.48 | +0.00080 (+0.99) | 7.75 | **PASS** |
| **`1M_10x`** | 1,006,265 (30,464) | +61.5 / +68.2 | -0.93 / -2.09 / -2.16 | -0.00156 (-2.38) | 10.76 | **EXCLUDED** (NegCtrl-shuffle, NegCtrl-swap) |
| **`1M_3x`** | 1,006,265 (30,464) | +61.5 / +68.2 | -0.70 / -1.83 / -1.96 | -0.00141 (-1.98) | 11.07 | **PASS** |
| **`1M_1x`** | 1,006,265 (30,464) | +61.5 / +68.3 | -0.97 / -2.10 / -2.14 | -0.00013 (-0.18) | 11.26 | **EXCLUDED** (NegCtrl-shuffle) |

*Note on original `l7/mf` baseline:* In `l7/mf/models.py`, original `MF-owngroup` (`58,997` params) used uniform `wd = 1e-3` (equivalent to `58k_1x`), while `10x` (`1e-2`) was the cross-branch multiplier on `MF-full`. In Track M, `cross_in` (`32 × w` weights on `(g_own_sw, f_cl)`) receives `base_wd * {10x, 3x, 1x}`.

## 3. Real Folds (`2022–2024`) Surface & Fold-2023-Only Best-Cell Selection

### 3.1 Absolute Daily Mean per-`τ` RankIC (All Passing Cells, 5-Seed Winner, Original Baseline & `LGBM-owngroup`)

| Model / Cell | Controls | Fold 2023 (`2022`, sel) | `2023` | `2024` | `2023–2024` Post-Sel | Full `2022–2024` (SE, `t`) | `ex-BSE` | `ex-2024-09..11` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`LGBM-owngroup`** | GBDT baseline | +0.06639 | +0.05603 | +0.07035 | +0.06319 | +0.06426 (0.00189, +34.05) | +0.06121 | +0.06409 |
| **`250k_10x (5-seed)` ★** | 5-seed (`250k_10x`) | +0.06181 | +0.05254 | +0.06570 | +0.05912 | +0.06002 (0.00172, +34.91) | +0.05704 | +0.05992 |
| **`250k_10x` (3-seed)** | PASS (Fold-23 winner) | +0.06181 | +0.05161 | +0.06561 | +0.05861 | +0.05968 (0.00175, +34.20) | +0.05672 | +0.05944 |
| `250k_3x` (3-seed) | PASS | +0.06175 | +0.05162 | +0.06563 | +0.05863 | +0.05967 (0.00174, +34.21) | +0.05671 | +0.05943 |
| `250k_1x` (3-seed) | PASS | +0.06180 | +0.05162 | +0.06562 | +0.05862 | +0.05968 (0.00174, +34.20) | +0.05672 | +0.05945 |
| `1M_3x` (3-seed) | PASS | +0.06131 | +0.05265 | +0.06678 | +0.05971 | +0.06024 (0.00170, +35.42) | +0.05728 | +0.05991 |
| *`58k_1x` (orig ref)* | EXCLUDED (ref only) | +0.06113 | +0.05223 | +0.06693 | +0.05958 | +0.06010 (0.00170, +35.37) | +0.05711 | +0.05995 |

### 3.2 Primary & Key Paired RankIC Comparisons (HAC6, TOST `±0.003`)

| Comparison | Span / Lens | `ΔIC` | HAC6 SE | HAC6 `t` | Two-Sided `p` | TOST `p` | `90% CI` | Conclusion | `2022 / 2023 / 2024` `ΔIC` |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **`250k_10x (5-seed) − LGBM-owngroup` ★** | Full (`22–24`) | -0.00424 | 0.00070 | -6.05 | 0.0000 | 0.9617 | `[-0.0054, -0.0031]` | Significant loss | `-0.0046/-0.0035/-0.0046` |
| `250k_10x (5-seed) − LGBM-owngroup` ★ | ex-BSE (`22–24`) | -0.00416 | 0.00068 | -6.13 | 0.0000 | 0.9568 | `[-0.0053, -0.0030]` | Significant loss | — |
| `250k_10x (5-seed) − LGBM-owngroup` ★ | ex-2024-09..11 | -0.00418 | 0.00068 | -6.13 | 0.0000 | 0.9578 | `[-0.0053, -0.0031]` | Significant loss | — |
| `250k_10x (5-seed) − LGBM-owngroup` ★ | Post-Sel `2023–2024` | -0.00407 | 0.00089 | -4.57 | 0.0000 | 0.8855 | `[-0.0055, -0.0026]` | Significant loss | — |
| **`250k_10x (5-seed) − orig 58k_1x`** | Full (`22–24`) | -0.00008 | 0.00027 | -0.30 | 0.7637 | 0.0000 | `[-0.0005, +0.0004]` | Equivalent / no gain (|Δ|<0.003) | `+0.0007/+0.0003/-0.0012` |
| `250k_10x (5-seed) − orig 58k_1x` | ex-BSE (`22–24`) | -0.00006 | 0.00027 | -0.24 | 0.8140 | 0.0000 | `[-0.0005, +0.0004]` | Equivalent / no gain (|Δ|<0.003) | — |
| `250k_10x (5-seed) − orig 58k_1x` | ex-2024-09..11 | -0.00003 | 0.00028 | -0.09 | 0.9254 | 0.0000 | `[-0.0005, +0.0004]` | Equivalent / no gain (|Δ|<0.003) | — |
| `250k_10x (5-seed) − orig 58k_1x` | Post-Sel `2023–2024` | -0.00046 | 0.00034 | -1.37 | 0.1718 | 0.0000 | `[-0.0010, +0.0001]` | Equivalent / no gain (|Δ|<0.003) | — |
| **`250k_10x (3-seed) − LGBM-owngroup`** | Full (`22–24`) | -0.00458 | 0.00073 | -6.26 | 0.0000 | 0.9846 | `[-0.0058, -0.0034]` | Significant loss | `-0.0046/-0.0044/-0.0047` |
| **`250k_10x (5-seed) − 250k_10x (3-seed)`** | Full (`22–24`) | +0.00034 | 0.00016 | +2.19 | 0.0284 | 0.0000 | `[+0.0001, +0.0006]` | Significant but trivial (|Δ|<0.003) | `+0.0000/+0.0009/+0.0001` |

### 3.3 Full Passing-Cell Surface vs `LGBM-owngroup` & Original `MF-owngroup` (`2022–2024` Pooled)

| Cell | `ΔIC vs LGBM-owngroup` (`t`, TOST `p`) | `ΔIC vs orig 58k_1x` (`t`) |
|---|---:|---:|
| **`250k_10x`** | -0.00458 (`t=-6.26`, `p_TOST=0.9846`) | -0.00042 (`t=-1.23`) |
| **`250k_3x`** | -0.00459 (`t=-6.27`, `p_TOST=0.9850`) | -0.00043 (`t=-1.26`) |
| **`250k_1x`** | -0.00458 (`t=-6.26`, `p_TOST=0.9845`) | -0.00042 (`t=-1.23`) |
| **`1M_3x`** | -0.00401 (`t=-5.18`, `p_TOST=0.9044`) | +0.00015 (`t=+0.48`) |

## 4. Required Breakdowns (`best_5seed` vs `LGBM-owngroup` & `orig 58k_1x`)

### 4.1 By Liquidity Quintile & `Q3–Q5` (Liquid)

| Bucket | `orig 58k_1x` | `best_5seed` | `LGBM-owngroup` | `best_5seed − LGBM` (`t`, TOST `p`) | `best_5seed − orig` (`t`) |
|---|---:|---:|---:|---:|---:|
| **Q1** | +0.05006 | +0.05008 | +0.05079 | -0.00071 (`t=-0.81`, `p_TOST=0.0045`) | +0.00002 (`t=+0.10`) |
| **Q2** | +0.05267 | +0.05229 | +0.05407 | -0.00177 (`t=-2.59`, `p_TOST=0.0362`) | -0.00037 (`t=-1.44`) |
| **Q3** | +0.05644 | +0.05616 | +0.05867 | -0.00251 (`t=-3.60`, `p_TOST=0.2412`) | -0.00027 (`t=-0.92`) |
| **Q4** | +0.06068 | +0.06044 | +0.06386 | -0.00342 (`t=-4.14`, `p_TOST=0.6931`) | -0.00024 (`t=-0.68`) |
| **Q5** | +0.07081 | +0.07060 | +0.07619 | -0.00558 (`t=-6.05`, `p_TOST=0.9974`) | -0.00021 (`t=-0.45`) |
| **Q3-Q5 (liquid)** | +0.06321 | +0.06289 | +0.06765 | -0.00475 (`t=-6.39`, `p_TOST=0.9908`) | -0.00032 (`t=-0.94`) |

### 4.2 By Decision Time `τ`

| `τ` | `orig 58k_1x` | `best_5seed` | `LGBM-owngroup` | `best_5seed − LGBM` (`t`) | `best_5seed − orig` (`t`) |
|---|---:|---:|---:|---:|---:|
| **10:00** | +0.03927 | +0.03771 | +0.04587 | -0.00816 (-4.38) | -0.00155 (-1.66) |
| **10:30** | +0.04855 | +0.04719 | +0.05535 | -0.00816 (-4.30) | -0.00136 (-2.10) |
| **11:00** | +0.06030 | +0.06117 | +0.06223 | -0.00106 (-0.78) | +0.00087 (+1.72) |
| **13:30** | +0.05822 | +0.05823 | +0.06257 | -0.00434 (-3.11) | +0.00000 (+0.01) |
| **14:00** | +0.06971 | +0.07048 | +0.07218 | -0.00170 (-1.30) | +0.00077 (+2.05) |
| **14:30** | +0.08453 | +0.08532 | +0.08735 | -0.00203 (-2.38) | +0.00079 (+2.26) |

### 4.3 By Leader Direction (Leader-Down vs Leader-Up)

| Regime | `orig 58k_1x` | `best_5seed` | `LGBM-owngroup` | `best_5seed − LGBM` (`t`) | `best_5seed − orig` (`t`) |
|---|---:|---:|---:|---:|---:|
| **ldr_down** | +0.05909 | +0.05922 | +0.06285 | -0.00363 (-3.44) | +0.00013 (+0.38) |
| **ldr_up** | +0.05943 | +0.05889 | +0.06395 | -0.00506 (-5.22) | -0.00054 (-1.51) |

## 5. Artifacts & Runtime

- [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/track_m/PREREG.md)
- [`models.py`](file:///D:/quant/research_reframe/l7/nnopt/track_m/models.py)
- [`run_track_m.py`](file:///D:/quant/research_reframe/l7/nnopt/track_m/run_track_m.py)
- [`test_track_m.py`](file:///D:/quant/research_reframe/l7/nnopt/track_m/test_track_m.py)
- [`controls_summary.json`](file:///D:/quant/research_reframe/l7/nnopt/track_m/results/controls_summary.json)
- [`real_folds_summary.json`](file:///D:/quant/research_reframe/l7/nnopt/track_m/results/real_folds_summary.json)
- [`track_m_summary.json`](file:///D:/quant/research_reframe/l7/nnopt/track_m/results/track_m_summary.json)
- Controls elapsed: `3498.3s` | Real folds elapsed: `1279.5s` | Eval elapsed: `24.5s` | Peak eval RSS: `1.88 GiB`.
