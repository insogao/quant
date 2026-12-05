# L7 S5 Module MF (E039 / I029; queued as E028) — Minute Own-Group Feedforward Network (`l7/mf`) Report

> **PREREG v3 Scope Amendment & `MF-full` / `Placebo` Closure (pre-registered before any real fold):**
> Under `PREREG_v2` Option A controls on Fold 2025, `NegCtrl-swap` passed (`Δ = -0.00020`, `t = -0.47`), GPU gate passed, PC-1 passed (`t = +32.9..+70.8`), and all absolute/own-group `NegCtrl-shuffle` checks passed (`MF-owngroup − MF-own`: `t = +0.40`), **but `NegCtrl-shuffle` failed on `MF-full − MF-lat` (`Δ = +0.00040`, `t = +2.01 > 2.0`)**. Per [`PREREG_v3.md`](file:///D:/quant/research_reframe/l7/mf/PREREG_v3.md), **`MF-full` and `Placebo` were permanently CLOSED before real folds** (not run on real folds, not claimed as findings). Real folds run only the control-passing ladder **`MF-own` / `MF-lat` / `MF-owngroup`** (3 seeds each) plus **`LGBM-own` / `LGBM-owngroup`**, with Holm `m = 2` primary tests **`MF-owngroup − MF-own`** and **`MF-owngroup − MF-lat`**.

- **Verdict (Descriptive / Candidate-Only on 2022–2024):** **`CANDIDATE_PASS`**.
- **Pre-registration (`PREREG_v3.md`):** [`PREREG_v3.md`](file:///D:/quant/research_reframe/l7/mf/PREREG_v3.md) (`sha256`: `c27cd6de6f30ab1014f97ff0ffb7c3440ac8bf9c1965db96c77c1de5a7b2f56c`; supersedes [`PREREG_v2.md`](file:///D:/quant/research_reframe/l7/mf/PREREG_v2.md) and [`PREREG.md`](file:///D:/quant/research_reframe/l7/mf/PREREG.md)).
- **Primary Paired Daily Mean per-`τ` RankIC Tests (HAC6, Holm `m = 2`, recalibrated `TOST ±0.00551`):**
  1. **`MF-owngroup − MF-own`:** `ΔIC = +0.00457` (`SE = 0.00096`, `HAC6 t = +4.76`, `p_Holm = 0.0000`, `TOST p = 0.1618` → `Significant gain`; `ex-ep ΔIC = +0.00444`, `ex-BSE ΔIC = +0.00439`).
  2. **`MF-owngroup − MF-lat`:** `ΔIC = +0.00346` (`SE = 0.00075`, `HAC6 t = +4.62`, `p_Holm = 0.0000`, `TOST p = 0.0030` → `Significant but trivial (|Δ|<0.006)`; `ex-ep ΔIC = +0.00336`, `ex-BSE ΔIC = +0.00342`).

## 1. Opening Three-Lens & Per-Year Returns Table (Descriptive Daily Translation `0.75·rank(C1_POS) + 0.25·rank(MF)`, V4 Net Ledger)

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1_POS Baseline (V4 Net)** | Full | 720 | +26.47% | +26.51% | +23.48% | +11.62 | 1.92 | -39.02% | +0.68 | 0.922 | 17.57x |
| **C1_POS Baseline (V4 Net)** | ex-BSE | 720 | +10.17% | +10.19% | +9.69% | +5.64 | 1.63 | -40.16% | +0.25 | 0.485 | 17.19x |
| **C1_POS Baseline (V4 Net)** | ex-2024-09..11 | 662 | -1.39% | -1.28% | -1.40% | +0.84 | 1.41 | -39.02% | -0.04 | 0.078 | 17.30x |
| **C1_POS Baseline (V4 Net)** | 2022 | 236 | +17.21% | (actual yr) | +16.29% | +8.01 | 1.27 | -26.79% | +0.64 | 0.782 | 18.52x |
| **C1_POS Baseline (V4 Net)** | 2023 | 242 | -0.81% | (actual yr) | -0.82% | +0.03 | 0.37 | -15.82% | -0.05 | 0.005 | 16.72x |
| **C1_POS Baseline (V4 Net)** | 2024 | 242 | +72.96% | (actual yr) | +54.79% | +26.74 | 4.11 | -36.94% | +1.98 | 1.450 | 17.50x |
| **0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)** | Full | 720 | +5.71% | +5.72% | +5.55% | +3.37 | 1.07 | -33.00% | +0.17 | 0.358 | 17.97x |
| **0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)** | ex-BSE | 720 | +5.00% | +5.01% | +4.88% | +3.10 | 1.08 | -33.36% | +0.15 | 0.328 | 17.83x |
| **0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)** | ex-2024-09..11 | 662 | -3.48% | -3.21% | -3.55% | -0.48 | 0.98 | -33.00% | -0.11 | -0.053 | 17.70x |
| **0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)** | 2022 | 236 | +2.43% | (actual yr) | +2.46% | +1.89 | 0.87 | -21.22% | +0.11 | 0.223 | 18.46x |
| **0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)** | 2023 | 242 | +9.22% | (actual yr) | +8.82% | +3.99 | 0.34 | -11.82% | +0.78 | 0.751 | 17.76x |
| **0.75 C1_POS + 0.25 MF-owngroup 14:30 (V4 Net)** | 2024 | 242 | +5.43% | (actual yr) | +5.29% | +4.20 | 2.01 | -33.00% | +0.16 | 0.326 | 17.72x |
| **0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)** | Full | 720 | +8.22% | +8.24% | +7.90% | +4.41 | 1.14 | -31.34% | +0.26 | 0.455 | 17.87x |
| **0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)** | ex-BSE | 720 | +7.76% | +7.78% | +7.48% | +4.24 | 1.15 | -32.01% | +0.24 | 0.436 | 17.83x |
| **0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)** | ex-2024-09..11 | 662 | -0.45% | -0.42% | -0.46% | +0.85 | 1.03 | -31.34% | -0.01 | 0.092 | 17.64x |
| **0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)** | 2022 | 236 | +18.50% | (actual yr) | +17.41% | +8.20 | 1.00 | -19.89% | +0.93 | 0.902 | 18.90x |
| **0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)** | 2023 | 242 | +7.82% | (actual yr) | +7.53% | +3.44 | 0.33 | -13.73% | +0.57 | 0.663 | 17.52x |
| **0.75 C1_POS + 0.25 MF-owngroup DayMean (V4 Net)** | 2024 | 242 | -0.99% | (actual yr) | -1.00% | +1.68 | 2.09 | -31.34% | -0.03 | 0.128 | 17.21x |
| **0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)** | Full | 720 | +1.77% | +1.77% | +1.76% | +1.79 | 1.06 | -32.21% | +0.06 | 0.191 | 17.89x |
| **0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)** | ex-BSE | 720 | +1.46% | +1.46% | +1.45% | +1.65 | 1.05 | -34.29% | +0.04 | 0.177 | 17.81x |
| **0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)** | ex-2024-09..11 | 662 | -7.40% | -6.84% | -7.69% | -2.23 | 0.94 | -32.21% | -0.23 | -0.254 | 17.62x |
| **0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)** | 2022 | 236 | -5.20% | (actual yr) | -5.48% | -1.42 | 0.83 | -19.73% | -0.26 | -0.171 | 18.75x |
| **0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)** | 2023 | 242 | +5.97% | (actual yr) | +5.80% | +2.75 | 0.35 | -15.22% | +0.39 | 0.509 | 17.08x |
| **0.75 C1_POS + 0.25 MF-own 14:30 (V4 Net)** | 2024 | 242 | +4.89% | (actual yr) | +4.77% | +3.96 | 1.99 | -31.81% | +0.15 | 0.309 | 17.87x |

## 2. Pre-Fold Controls Summary (Fold 2025 `controls_summary.json` → `PREREG_v3` Scope)

- **GPU Profile & Precision Gate (`NVIDIA GeForce RTX 4060 Laptop GPU`):** **PASS** — `500,095` rows/s, `bf16` vs `fp32` `|ΔIC| = 0.000002` (`< 1e-3`), peak VRAM `0.12 GiB`, RSS `3.69 GiB`.
- **PC-1 (4-strength MDE curve, orthogonalised to `F_own` & market):** **PASS** — `s=0.05: Δ=+0.01737 (t=+32.85)`, `s=0.15: Δ=+0.05092 (t=+53.63)`, `s=0.30: Δ=+0.09693 (t=+62.78)`, `s=0.50: Δ=+0.14951 (t=+70.85)`.
- **PC-2 (Descriptive single-leader pair, v1 Fold 2023):** `ΔIC = +0.02617` (`t = +19.14`).
- **NegCtrl-shuffle (Fold 2025):** Absolute IC **PASS** for all active rungs (`MF-own t=-0.57`, `MF-lat t=-1.31`, `MF-owngroup t=-0.11`); `MF-owngroup − MF-own` **PASS** (`Δ=+0.00009`, `t=+0.40`); `MF-full − MF-lat` **FAIL** (`Δ=+0.00040`, `t=+2.01`) → **`MF-full` & `Placebo` CLOSED**.
- **NegCtrl-swap (Option A):** **PASS** (`Δ=-0.00020`, `t=-0.47`; fixed v1 `-5.25` failure).

## 3. Control Ladder & Primary Paired RankIC Results (`2022–2024` Pooled Validation)

### 3.1 Absolute Daily Mean per-`τ` RankIC & Parameter Counts

| Model / Rung | Total Params | Full Daily Mean RankIC (HAC6 SE, `t`) | ex-BSE RankIC | `ex-2024-09..11` RankIC |
|---|---:|---:|---:|---:|
| **`MF-own`** | 57,877 | +0.05514 (0.00188, +29.26) | +0.05233 | +0.05521 |
| **`MF-lat`** | 58,449 | +0.05624 (0.00181, +31.02) | +0.05330 | +0.05629 |
| **`MF-owngroup`** | 58,997 | +0.05970 (0.00171, +35.01) | +0.05672 | +0.05965 |
| **`LGBM-own`** | GBDT | +0.05469 (0.00200, +27.39) | +0.05221 | +0.05447 |
| **`LGBM-owngroup`** | GBDT | +0.06426 (0.00189, +34.05) | +0.06121 | +0.06409 |
| *`MF-full` / `Placebo`* | *58,121 (2,570 CS)* | *CLOSED pre-fold per `PREREG_v3.md`* | — | — |

### 3.2 Primary Holm `m = 2` & Secondary Ladder Comparisons

| Comparison | `ΔIC` | HAC6 SE | HAC6 `t` | Raw `p` | Holm `p` | TOST `p` | Conclusion | `2022 / 2023 / 2024` `ΔIC` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`MF-owngroup - MF-own` ★** | +0.00457 | 0.00096 | +4.76 | 0.0000 | **0.0000** | 0.1618 | Significant gain | `+0.0048/+0.0047/+0.0042` |
| **`MF-owngroup - MF-lat` ★** | +0.00346 | 0.00075 | +4.62 | 0.0000 | **0.0000** | 0.0030 | Significant but trivial (|Δ|<0.006) | `+0.0031/+0.0044/+0.0029` |
| `MF-lat - MF-own` | +0.00111 | 0.00044 | +2.52 | 0.0116 | — | 0.0000 | Significant but trivial (|Δ|<0.006) | — |
| `LGBM-owngroup - LGBM-own` | +0.00957 | 0.00111 | +8.64 | 0.0000 | — | 0.9999 | Significant gain | — |
| `MF-owngroup - LGBM-owngroup` | -0.00455 | 0.00070 | -6.55 | 0.0000 | — | 0.0838 | Significant loss | — |
| `MF-own - LGBM-own` | +0.00045 | 0.00067 | +0.67 | 0.5005 | — | 0.0000 | Equivalent / no gain (|Δ|<0.006) | — |

## 4. Required Breakdowns

### 4.1 By Liquidity Quintile (Stale-Price Check Requires Positive Increment in `Q3–Q5`)

| Bucket | `MF-own` | `MF-lat` | `MF-owngroup` | `MF-owngroup − MF-own` (`t`) | `MF-owngroup − MF-lat` (`t`) |
|---|---:|---:|---:|---:|---:|
| **Q1** | +0.04333 | +0.04549 | +0.04996 | +0.00662 (+8.36) | +0.00447 (+7.04) |
| **Q2** | +0.04521 | +0.04747 | +0.05219 | +0.00698 (+6.82) | +0.00471 (+5.84) |
| **Q3** | +0.05075 | +0.05233 | +0.05574 | +0.00499 (+4.46) | +0.00341 (+3.83) |
| **Q4** | +0.05694 | +0.05814 | +0.06011 | +0.00318 (+2.60) | +0.00197 (+2.14) |
| **Q5** | +0.06969 | +0.06952 | +0.07039 | +0.00070 (+0.55) | +0.00087 (+0.86) |
| **Q3-Q5 (liquid)** | +0.05970 | +0.06050 | +0.06260 | +0.00291 (+2.59) | +0.00211 (+2.44) |

### 4.2 By Decision Time `τ`

| `τ` | `MF-own` | `MF-lat` | `MF-owngroup` | `MF-owngroup − MF-own` (`t`) | `MF-owngroup − MF-lat` (`t`) |
|---|---:|---:|---:|---:|---:|
| **10:00** | +0.03803 | +0.03824 | +0.03936 | +0.00133 (+0.45) | +0.00112 (+0.46) |
| **10:30** | +0.04304 | +0.04474 | +0.04620 | +0.00316 (+1.08) | +0.00146 (+0.64) |
| **11:00** | +0.05384 | +0.05585 | +0.06024 | +0.00640 (+2.40) | +0.00439 (+2.16) |
| **13:30** | +0.05362 | +0.05394 | +0.05750 | +0.00387 (+1.94) | +0.00355 (+2.23) |
| **14:00** | +0.06179 | +0.06291 | +0.06981 | +0.00802 (+5.15) | +0.00690 (+5.34) |
| **14:30** | +0.08049 | +0.08179 | +0.08511 | +0.00461 (+4.91) | +0.00332 (+4.42) |

### 4.3 By Leader Direction (Leader-Down vs Leader-Up)

| Regime | `MF-own` | `MF-lat` | `MF-owngroup` | `MF-owngroup − MF-own` (`t`) | `MF-owngroup − MF-lat` (`t`) |
|---|---:|---:|---:|---:|---:|
| **ldr_down** | +0.05349 | +0.05474 | +0.05872 | +0.00523 (+4.89) | +0.00397 (+4.06) |
| **ldr_up** | +0.05675 | +0.05695 | +0.05862 | +0.00187 (+1.55) | +0.00167 (+1.66) |

## 5. Tradeability Mask Audit (Entry Bar `τ+1` Zero-Vol / Limit-Locked Excluded & Counted)

| Year | Total Rows | Tradeable Rows | Masked Untradeable | Masked Share |
|---|---:|---:|---:|---:|
| 2020 | 5,447,922 | 5,328,955 | 118,967 | 2.18% |
| 2021 | 6,382,320 | 6,260,213 | 122,107 | 1.91% |
| 2022 | 7,014,906 | 6,853,942 | 160,964 | 2.29% |
| 2023 | 7,541,970 | 7,379,577 | 162,393 | 2.15% |
| 2024 | 7,766,616 | 7,606,134 | 160,482 | 2.07% |

## 6. Artifacts

- [`mf_summary.json`](file:///D:/quant/research_reframe/l7/mf/results/mf_summary.json)
- [`gpu_gate.json`](file:///D:/quant/research_reframe/l7/mf/results/gpu_gate.json)
- [`controls_summary.json`](file:///D:/quant/research_reframe/l7/mf/results/controls_summary.json)
- [`mf_daily_preds_2022_2024.parquet`](file:///D:/quant/research_reframe/l7/mf/results/predictions/mf_daily_preds_2022_2024.parquet)
- Train elapsed: `753.8s`, Eval elapsed: `16.2s`, RSS: `1.55 GiB`.
