# L7 Portfolio Allocation v0.2 — Report (Rulings 1–5)

- **Spec & Pre-registration:** `L7_ALLOC_SYNTHESIS_v0.2.md` (Rulings 1–5; Module H / Ruling 6 excluded); frozen [PREREG.md](file:///D:/quant/research_reframe/l7/alloc/PREREG.md) (`sha256: e02fd8aa563e...`).
- **Data Hygiene:** Strictly `<= 2024-12-31` (zero data `>= 2025-01-01` or `>= 2026-10-01` read); suspensions kept as `NULL` (no interpolation, no zero-return fabrication); disjoint PIT SW-L1 Top-10 monthly-rebalanced baskets using exact `decision_v3` / `p0_1_tick_cost` fees at both basket and allocation layers; `D:\quant\qmt` untouched.
- **Headline Verdict (Confirmatory 2015–2024, Primary Cell `W=120`, Monthly):** **P1 (MinVar-LW vs 1/N) = `PASS`** (`ΔSR = +0.586`, `p_Holm = 0.0014`) | **P2 (Momentum-MV vs MinVar-LW) = `FAIL (NULL)`** (`ΔSR = +0.034`, `p_Holm = 0.7472`, `p_perm = 0.0020`).

---

## 1. Headline Returns Table (2015–2024 Primary Confirmatory Track)

### Headline Summary — Primary Cell (`W = 120`, Monthly, Book `sg0` + Disjoint SW-L1 Top-10 Sectors)
*Vol-matched book+cash uses static scalar $e^* = 0.664$ matching `Min-variance LW` full-sample volatility. Avg Turnover is annualized one-way allocation turnover (`× 252`; sector baskets also pay full internal monthly ledger fees).*

| Strategy | ALL Net Ann | ALL MDD | ALL Sharpe | ALL Avg TO | ex-24-09..11 Net Ann | ex-24-09..11 MDD | ex-24-09..11 Sharpe | ex-24-09..11 Avg TO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Book alone (sg0)** | +26.95% | -53.79% | 0.956 | 0.00% | +22.12% | -53.79% | 0.835 | 0.00% |
| **1/N** | -6.44% | -79.04% | -0.121 | 28.78% | -9.10% | -78.72% | -0.239 | 28.63% |
| **Inverse-vol** | -5.63% | -77.51% | -0.098 | 38.69% | -8.16% | -76.96% | -0.211 | 38.10% |
| **Min-variance LW** | +7.46% | -42.01% | 0.465 | 57.35% | +6.44% | -42.01% | 0.419 | 55.92% |
| **Momentum-MV** | +9.10% | -48.53% | 0.498 | 108.64% | +7.96% | -48.53% | 0.453 | 107.45% |
| **Reversal-MV** | +1.89% | -49.72% | 0.195 | 433.89% | +0.46% | -49.72% | 0.128 | 433.67% |
| **Vol-matched book+cash** | +18.35% | -39.64% | 0.956 | 0.00% | +15.29% | -39.64% | 0.835 | 0.00% |

### Full Period & Annual Breakdown (`ALL 2015–2024`, `ex-2024-09..11`, and Each Year `2015–2024`)
*Cell format: `Net Ann / MDD / Sharpe / Avg TO`.*

| Period | Book alone (sg0) | 1/N | Inverse-vol | Min-variance LW | Momentum-MV | Reversal-MV | Vol-matched book+cash |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL 2015–2024** | +26.95% / -53.79% / 0.96 / 0.00% | -6.44% / -79.04% / -0.12 / 28.78% | -5.63% / -77.51% / -0.10 / 38.69% | +7.46% / -42.01% / 0.46 / 57.35% | +9.10% / -48.53% / 0.50 / 108.64% | +1.89% / -49.72% / 0.20 / 433.89% | +18.35% / -39.64% / 0.96 / 0.00% |
| **ex-2024-09..11** | +22.12% / -53.79% / 0.84 / 0.00% | -9.10% / -78.72% / -0.24 / 28.63% | -8.16% / -76.96% / -0.21 / 38.10% | +6.44% / -42.01% / 0.42 / 55.92% | +7.96% / -48.53% / 0.45 / 107.45% | +0.46% / -49.72% / 0.13 / 433.67% | +15.29% / -39.64% / 0.84 / 0.00% |
| 2015 | +213.61% / -53.79% / 2.30 / 0.00% | +33.05% / -46.22% / 0.88 / 29.26% | +35.03% / -46.01% / 0.92 / 33.26% | +33.82% / -40.34% / 1.02 / 130.53% | +34.66% / -46.32% / 0.92 / 233.84% | +35.67% / -41.35% / 1.02 / 376.79% | +121.80% / -39.64% / 2.30 / 0.00% |
| 2016 | +20.70% / -30.73% / 0.74 / 0.00% | -25.87% / -30.07% / -0.79 / 18.51% | -24.88% / -29.89% / -0.77 / 30.70% | -12.31% / -24.85% / -0.54 / 73.86% | -4.00% / -25.36% / -0.08 / 109.59% | -9.77% / -24.28% / -0.35 / 368.17% | +14.76% / -21.25% / 0.74 / 0.00% |
| 2017 | -10.51% / -19.11% / -0.55 / 0.00% | -13.89% / -19.26% / -0.85 / 22.18% | -12.60% / -18.45% / -0.78 / 37.11% | +11.69% / -9.40% / 0.97 / 38.81% | +1.34% / -12.42% / 0.17 / 69.42% | -5.29% / -15.65% / -0.36 / 441.75% | -6.79% / -13.06% / -0.55 / 0.00% |
| 2018 | -20.29% / -31.19% / -0.79 / 0.00% | -36.59% / -39.23% / -1.64 / 26.83% | -36.03% / -39.02% / -1.65 / 36.60% | -16.20% / -26.01% / -0.80 / 63.75% | -21.15% / -28.97% / -0.99 / 115.95% | -20.30% / -28.84% / -0.90 / 526.99% | -13.38% / -21.56% / -0.79 / 0.00% |
| 2019 | +40.30% / -16.63% / 1.65 / 0.00% | +21.59% / -23.36% / 0.93 / 24.86% | +21.77% / -22.94% / 0.95 / 33.38% | +35.77% / -11.05% / 1.76 / 45.45% | +40.43% / -12.49% / 1.73 / 87.47% | +34.23% / -15.54% / 1.65 / 389.62% | +25.91% / -11.17% / 1.65 / 0.00% |
| 2020 | +21.64% / -15.16% / 1.01 / 0.00% | +8.53% / -16.32% / 0.44 / 27.71% | +6.61% / -16.14% / 0.38 / 35.37% | +9.76% / -18.68% / 0.56 / 39.76% | +37.81% / -15.76% / 1.48 / 99.68% | -3.98% / -18.81% / -0.07 / 401.33% | +14.51% / -10.24% / 1.01 / 0.00% |
| 2021 | +42.15% / -11.53% / 2.32 / 0.00% | +11.45% / -9.96% / 0.69 / 40.50% | +11.94% / -8.75% / 0.74 / 48.13% | +16.90% / -6.96% / 1.19 / 37.55% | +10.39% / -12.35% / 0.65 / 73.77% | +10.42% / -10.34% / 0.72 / 404.54% | +26.67% / -7.76% / 2.32 / 0.00% |
| 2022 | +6.76% / -25.85% / 0.40 / 0.00% | -24.96% / -28.74% / -1.17 / 41.83% | -24.41% / -28.58% / -1.16 / 48.06% | -10.35% / -19.97% / -0.52 / 46.46% | -10.63% / -19.94% / -0.49 / 102.10% | -10.98% / -20.62% / -0.47 / 512.35% | +5.10% / -17.78% / 0.40 / 0.00% |
| 2023 | +33.30% / -9.12% / 2.08 / 0.00% | -13.39% / -21.62% / -0.92 / 26.88% | -11.61% / -19.92% / -0.83 / 41.68% | +6.98% / -8.32% / 0.68 / 26.98% | +9.43% / -10.80% / 0.75 / 70.09% | -11.78% / -19.34% / -0.91 / 448.82% | +21.31% / -6.11% / 2.08 / 0.00% |
| 2024 | +16.29% / -34.33% / 0.58 / 0.00% | -0.37% / -24.00% / 0.13 / 29.37% | +1.47% / -22.34% / 0.19 / 42.75% | +11.67% / -13.33% / 0.69 / 69.95% | +10.47% / -16.91% / 0.58 / 124.11% | +16.51% / -14.09% / 0.86 / 469.75% | +12.40% / -24.14% / 0.58 / 0.00% |

---

## 2. Primary Confirmatory Tests (P1 & P2) & Benchmark Controls

Paired Politis–Romano (1994) stationary bootstrap (`mean_block = 20`, `B = 10,000`, `seed = 20261203`) on the pre-registered primary cell (`book sg0 + disjoint SW-L1 Top-10 sectors`, `W = 120`, monthly, `γ = 5`, `λ = c_ledger`), with Holm–Bonferroni FWER adjustment (`m = 2`) and Ledoit–Wolf (2008) HAC cross-check.

| Contrast | Scope | SR(A) | SR(B) | ΔSR | Boot SE | 95% Boot CI | Raw p (2s) | **Holm p (m=2)** | LW-HAC p | Vol Ratio (A/B) | Surface (>0) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **P1: MinVar-LW − 1/N** | Primary (ALL 15–24) | 0.465 | -0.121 | **+0.586** | 0.170 | [+0.270, +0.940] | 0.0007 | **0.0014** | 0.0007 | 0.749 | 6/6 |
| **P2: Momentum-MV − MinVar-LW** | Primary (ALL 15–24) | 0.498 | 0.465 | **+0.034** | 0.106 | [-0.171, +0.245] | 0.7472 | **0.7472** | 0.7671 | 1.153 | 3/6 |
| P1 (ex-2024-09..11) | Robustness | 0.419 | -0.239 | +0.658 | 0.169 | [+0.347, +1.008] | 0.0003 | — | 0.0001 | 0.752 | — |
| P2 (ex-2024-09..11) | Robustness | 0.453 | 0.419 | +0.034 | 0.110 | [-0.177, +0.255] | 0.7568 | — | 0.7694 | 1.161 | — |

### Attribution Controls (De-risking & Static Diversification)

| Control Contrast (Primary Cell, ALL 2015–2024) | SR(A) | SR(B) | ΔSR | Boot SE | Raw p (2s) | Vol Ratio (A/B) | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| MinVar-LW − Vol-matched(sg0 + cash) | 0.465 | 0.956 | -0.491 | 0.234 | 0.0364 | 1.000 | Risky composition vs scalar cash de-risking |
| MinVar-LW − Static(w̄ MinVar) | 0.465 | 0.313 | +0.152 | 0.109 | 0.1669 | 0.979 | Dynamic covariance updates vs static average weights |
| MinVar-LW − Inverse-vol (1/σ) | 0.465 | -0.098 | +0.563 | 0.163 | 0.0012 | 0.770 | Off-diagonal correlation hedging vs 1/σ vol scaling |
| MinVar-LW − Diag-MV (1/σ²) | 0.465 | -0.003 | +0.468 | 0.147 | 0.0018 | 0.780 | Off-diagonal correlation hedging vs diagonal QP |

---

## 3. Factorial Mechanism Decomposition & Shuffled-μ Permutation Null

### 3.1 Complete 3 × 3 Factorial Grid (Primary Cell, `ALL 2015–2024`)
*Cell format: `Net Ann | Ann Vol | MDD | Sharpe | Avg TO | Book w̄`.*

| Σ Input \ μ Input | μ = None | μ = Industry Momentum (12-1) | μ = Short-Term Reversal (1m) |
|---|---|---|---|
| **None (1/N / Isotropic I)** | -6.44% \| 26.25% \| -79.04% \| **-0.121** \| 28.78% \| 3.40% | -1.40% \| 30.22% \| -64.56% \| **0.105** \| 142.82% \| 11.12% | -6.56% \| 28.70% \| -78.04% \| **-0.092** \| 608.54% \| 0.35% |
| **Diagonal (`Diag-MV`, 1/σ²)** | -3.23% \| 25.22% \| -72.17% \| **-0.003** \| 4.59% \| 8.05% | +2.66% \| 26.49% \| -62.33% \| **0.232** \| 112.41% \| 19.13% | -7.44% \| 27.35% \| -80.48% \| **-0.145** \| 557.02% \| 0.51% |
| **Full Ledoit–Wolf (`Σ_LW`)** | +7.46% \| 19.67% \| -42.01% \| **0.465** \| 57.35% \| 14.40% | +9.10% \| 22.68% \| -48.53% \| **0.498** \| 108.64% \| 25.55% | +1.89% \| 21.39% \| -49.72% \| **0.195** \| 433.89% \| 2.33% |
| *Closed-form `Inv-Vol (1/σ)`* | -5.63% \| 25.55% \| -77.51% \| **-0.098** \| 38.69% \| 4.45% | — | — |
| *Static control `Static(w̄ MinVar)`* | +4.35% \| 20.09% \| -41.15% \| **0.313** \| 23.79% \| 14.40% | — | — |

### 3.2 Rotation Value & Shuffled-μ Permutation Null (`B = 500` Replicates)

| Rotation Arm | Obs Sharpe | ΔSR vs MinVar-LW (μ=0) | Boot p (2s) | Null Mean SR | Null [p5, p50, p95] | Obs Avg TO | Null Mean TO | **Perm p (Obs ≥ Null)** |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **Momentum-MV (12-1, LW)** | 0.498 | +0.034 | 0.7472 | -0.051 | [-0.252, -0.054, 0.153] | 108.64% | 783.72% | **0.0020** |
| **Reversal-MV (1m, LW)** | 0.195 | -0.270 | 0.0353 | 0.047 | [-0.139, 0.049, 0.227] | 433.89% | 629.67% | **0.0918** |

Pure-rotation secondary contrasts (diagonal & isotropic Σ):
- `Momentum-Diag − Diag-MV`: ΔSR = `+0.236` (raw p = `0.0215`); `Reversal-Diag − Diag-MV`: ΔSR = `-0.142` (raw p = `0.1343`).
- `Momentum-EW − 1/N`: ΔSR = `+0.227` (raw p = `0.1037`); `Reversal-EW − 1/N`: ΔSR = `+0.029` (raw p = `0.7622`).

![Factorial Decomposition and Shuffled-mu Null](D:\quant\research_reframe\l7\alloc\results\heatmap_factorial_and_null.png)

### 3.3 Sector Basket Ledger Cost, Lot Feasibility & Suspension-Gap Audit (Layer 1 & Layer 2)
- **Layer 1 (Internal Top-10 Monthly Basket Ledgers, 1M RMB reference capital):** 32 disjoint PIT SW-L1 sectors (`28` SW2014 + `4` new SW2021; `210000` Mining retired cleanly at `2021-07-30`). Median realized round-trip cost = `36.7 bp` (buy `13.5 bp`, sell `23.1 bp`), median internal annual one-way turnover = `230.7%`, median uninvested cash drag = `1.29%`, total small-lot skipped orders = `850` (primarily ultra-high-price shares > 1,000 RMB/sh such as `600519.XSHG`), max daily accounting identity error = `9.31e-10`.
- **Suspensions, Stale Merger/Delisting Settlements & Resumption Gaps (Zero Interpolation):** `17,965` held stock-halt days across 2014–2024, `991` resumption events with mean gap return = `+1.00%` (median across baskets = `+1.54%`), all realized directly inside basket NAVs rather than silently dropped; `159` permanently halted/merged/delisted positions (untraded `>= 60` trading days in `pending_sells`) were causally settled to cash minus sell fees and redeployed, preventing multi-year zero-variance zombie positions.
- **Layer 2 (Allocation Layer Fixed λ = Ledger Cost):** Causal median sector allocation buy/sell rates = `12.3 / 22.0 bp` (reflecting 5-RMB min commission at 10k RMB/stock, tick half-spread, impact, and 2023-08-28 stamp-duty cut); small-cap book `sg0`/`C1_POS` = `18.0 / 28.0 bp` pre-stamp-cut (`46.0 bp` RT) and `18.0 / 23.0 bp` post-stamp-cut (`41.0 bp` RT). Mean Ledoit–Wolf shrinkage intensity on primary cell (`W=120`) = `0.059`.

---

## 4. Full Parameter Surface (`W ∈ {60, 120, 250} × {Weekly, Monthly}`) & Heatmaps

| W | Freq | Sample | 1/N SR | Inv-Vol SR | MinVar-LW SR | Mom-MV SR | Rev-MV SR | P1 (MV−1/N) | Hedge (MV−IV) | P2 (Mom−MV) | Rev−MV | MinVar Vol | MinVar MDD |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | weekly | ALL 15–24 | -0.124 | -0.102 | **0.350** | 0.335 | 0.171 | +0.474 | +0.452 | -0.015 | -0.179 | 19.76% | -37.85% |
| 60 | monthly | ALL 15–24 | -0.120 | -0.096 | **0.383** | 0.476 | 0.080 | +0.502 | +0.478 | +0.094 | -0.303 | 19.20% | -39.10% |
| 120 | weekly | ALL 15–24 | -0.125 | -0.102 | **0.315** | 0.207 | 0.172 | +0.440 | +0.416 | -0.108 | -0.143 | 20.77% | -43.76% |
| 120 ★ | monthly | ALL 15–24 | -0.121 | -0.098 | **0.465** | 0.498 | 0.195 | +0.586 | +0.563 | +0.034 | -0.270 | 19.67% | -42.01% |
| 250 | weekly | ALL 15–24 | -0.081 | -0.060 | **0.444** | 0.675 | 0.322 | +0.526 | +0.504 | +0.231 | -0.122 | 22.56% | -59.70% |
| 250 | monthly | ALL 15–24 | -0.063 | -0.040 | **0.628** | 0.551 | 0.284 | +0.692 | +0.669 | -0.077 | -0.344 | 20.76% | -45.00% |
| 60 | weekly | ex-24-09..11 | -0.240 | -0.215 | **0.286** | 0.269 | 0.102 | +0.527 | +0.501 | -0.017 | -0.184 | 19.54% | -37.85% |
| 60 | monthly | ex-24-09..11 | -0.237 | -0.211 | **0.326** | 0.434 | 0.013 | +0.563 | +0.537 | +0.107 | -0.313 | 18.95% | -39.10% |
| 120 | weekly | ex-24-09..11 | -0.242 | -0.214 | **0.266** | 0.140 | 0.115 | +0.507 | +0.480 | -0.125 | -0.151 | 20.60% | -43.76% |
| 120 ★ | monthly | ex-24-09..11 | -0.239 | -0.211 | **0.419** | 0.453 | 0.128 | +0.658 | +0.630 | +0.034 | -0.290 | 19.43% | -42.01% |
| 250 | weekly | ex-24-09..11 | -0.196 | -0.167 | **0.403** | 0.604 | 0.265 | +0.600 | +0.571 | +0.200 | -0.138 | 22.45% | -59.70% |
| 250 | monthly | ex-24-09..11 | -0.179 | -0.148 | **0.589** | 0.506 | 0.232 | +0.768 | +0.738 | -0.084 | -0.357 | 20.57% | -45.00% |

![Surface Sharpe Heatmaps](D:\quant\research_reframe\l7\alloc\results\heatmap_surface_sharpe.png)

![Primary Equity and Weights](D:\quant\research_reframe\l7\alloc\results\equity_and_weights_primary.png)

### 4.1 Taxonomy Era Split (`SW2014` vs `SW2021`) & Risk-Aversion `γ` Sensitivity (Primary Cell)

| Strategy (Primary W=120, Monthly) | SW2014 (`2015–2021.07`) Net Ann / MDD / SR | SW2021 (`2021.08–2024.12`) Net Ann / MDD / SR |
|---|---:|---:|
| Book alone (sg0) | +28.30% / -53.79% / 0.956 | +24.39% / -34.33% / 0.964 |
| 1/N | -4.46% / -71.76% / -0.018 | -10.14% / -51.52% / -0.386 |
| Inverse-vol | -4.01% / -70.76% / -0.007 | -8.69% / -48.62% / -0.337 |
| Min-variance LW | +8.46% / -42.01% / 0.487 | +5.54% / -19.97% / 0.422 |
| Momentum-MV | +11.46% / -48.53% / 0.562 | +4.68% / -21.23% / 0.347 |
| Reversal-MV | +2.39% / -49.68% / 0.219 | +0.92% / -32.49% / 0.140 |
| Vol-matched book+cash | +19.33% / -39.64% / 0.956 | +16.50% / -24.14% / 0.964 |

| Risk Aversion `γ` (W=120, Monthly, ALL 15–24) | MinVar-LW (Net Ann / SR / TO) | Momentum-MV (Net Ann / SR / TO) | Reversal-MV (Net Ann / SR / TO) |
|---:|---:|---:|---:|
| 2 | +5.59% / 0.370 / 24.95% | +5.26% / 0.324 / 165.23% | -0.70% / 0.106 / 750.07% |
| 5 ★ | +7.46% / 0.465 / 57.35% | +9.10% / 0.498 / 108.64% | +1.89% / 0.195 / 433.89% |
| 10 | +6.95% / 0.445 / 80.53% | +9.60% / 0.548 / 95.77% | +3.48% / 0.271 / 284.43% |

---

## 5. Descriptive 2022–2024 Real-Sleeve Track (`C1_POS`: V4, V0, V4_exBSE, V0_exBSE — NO VERDICT)

> **Statistical Power Disclaimer (Descriptive Only):** Over 3 years (~719 trading days; ~587 days post-120d causal warmup), the 80%-power minimum detectable Sharpe difference is `0.89–1.25`, and ~97% of full-universe `C1_POS` net profit stems from a single 38-day BSE episode in Oct–Nov 2024. Results below validate mechanics and proxy structure only — **no verdict is drawn from Track 2**.

### 5.1 Proxy Justification (`C1_POS` vs `sg0`) & Real-Sleeve Standalone Diagnostics (`2022-01-13 .. 2024-12-31`)

| Sleeve | Sample | Days | Net Ann | Ann Vol | MDD | Sharpe | Corr(`sg0`) | Beta(`sg0`) | Down-Beta(`sg0`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V4** | ALL_2022_2024 | 719 | +27.74% | 31.16% | -39.02% | 0.941 | 0.892 | 1.011 | 1.013 |
| **V4** | EX_2024_09_11 | 661 | -1.45% | 26.70% | -39.02% | 0.080 | 0.926 | 0.994 | 1.029 |
| **V0** | ALL_2022_2024 | 719 | +25.04% | 32.85% | -37.29% | 0.844 | 0.837 | 1.000 | 1.001 |
| **V0** | EX_2024_09_11 | 661 | -7.59% | 27.44% | -37.29% | -0.150 | 0.915 | 1.010 | 1.026 |
| **V4_exBSE** | ALL_2022_2024 | 719 | +10.63% | 28.72% | -40.16% | 0.496 | 0.935 | 0.977 | 1.010 |
| **V4_exBSE** | EX_2024_09_11 | 661 | -2.71% | 26.80% | -40.16% | 0.032 | 0.926 | 0.998 | 1.036 |
| **V0_exBSE** | ALL_2022_2024 | 719 | +7.24% | 28.71% | -36.83% | 0.388 | 0.923 | 0.964 | 0.999 |
| **V0_exBSE** | EX_2024_09_11 | 661 | -5.95% | 27.59% | -36.83% | -0.083 | 0.918 | 1.018 | 1.030 |

**Long-only covariance reality (`V4` vs disjoint SW-L1 Top-10 sectors, `2022–2024`):** `0 / 31` SW-L1 sectors have negative correlation with `V4` (lowest SW-L1 sector corr = `+0.164` for `480000` Banks; median = `+0.536`; post-hoc `BIG6_BANKS` corr = `+0.022`, down-day mean = `+0.12%`). Lowest-correlation SW-L1 sectors with `V4`: `480000` Banks (`ρ=+0.16`, `vol=18.9%`), `740000` Coal (SW21) (`ρ=+0.26`, `vol=32.7%`), `410000` Utilities (`ρ=+0.33`, `vol=23.1%`), `340000` Food & Bev (`ρ=+0.41`, `vol=29.6%`), `430000` Real Estate (`ρ=+0.44`, `vol=38.6%`).

### 5.2 Frozen Primary Allocator Applied to Real Sleeves (`2022-08-01 .. 2024-12-31`, `W=120`, Monthly, Disjoint SW-L1)

| Sleeve | Sample | Book Alone (Ann / MDD / SR) | 1/N (Ann / MDD / SR) | Inv-Vol (Ann / MDD / SR) | MinVar-LW (Ann / MDD / SR / w̄_S) | Mom-MV (Ann / MDD / SR) | Rev-MV (Ann / MDD / SR) | Vol-Matched Book+Cash (Ann / MDD / SR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **V4** | ALL 22.08–24 | +34.54% / -39.02% / 1.09 | -9.41% / -41.09% / -0.34 | -8.14% / -38.71% / -0.31 | -2.27% / -22.81% / -0.08 / 0% | -3.43% / -28.59% / -0.12 | +0.57% / -28.19% / 0.12 | +16.55% / -20.40% / 1.09 |
| **V4** | ex-24-09..11 | -2.10% / -39.02% / 0.05 | -21.10% / -40.16% / -1.16 | -19.28% / -37.15% / -1.13 | -7.00% / -22.81% / -0.50 / 0% | -8.52% / -28.59% / -0.50 | -5.72% / -28.19% / -0.31 | -0.14% / -20.40% / 0.05 |
| **V0** | ALL 22.08–24 | +40.24% / -37.29% / 1.17 | -9.25% / -41.07% / -0.34 | -8.01% / -38.68% / -0.30 | -2.17% / -22.83% / -0.07 / 1% | -2.87% / -29.33% / -0.08 | +0.83% / -28.21% / 0.13 | +18.02% / -18.41% / 1.17 |
| **V0** | ex-24-09..11 | -2.61% / -37.29% / 0.04 | -21.11% / -40.16% / -1.16 | -19.29% / -37.14% / -1.13 | -6.95% / -22.83% / -0.49 / 1% | -9.08% / -29.33% / -0.53 | -5.63% / -28.21% / -0.30 | -0.29% / -18.41% / 0.04 |
| **V4_exBSE** | ALL 22.08–24 | +12.07% / -40.16% / 0.54 | -10.00% / -41.19% / -0.37 | -8.66% / -38.82% / -0.34 | -2.29% / -22.86% / -0.08 / 1% | -3.46% / -28.77% / -0.12 | +0.37% / -28.16% / 0.11 | +7.25% / -23.07% / 0.54 |
| **V4_exBSE** | ex-24-09..11 | -4.39% / -40.16% / -0.04 | -21.16% / -40.25% / -1.17 | -19.34% / -37.25% / -1.13 | -7.01% / -22.86% / -0.50 / 1% | -8.55% / -28.77% / -0.50 | -5.91% / -28.16% / -0.32 | -1.47% / -23.07% / -0.04 |
| **V0_exBSE** | ALL 22.08–24 | +15.83% / -36.83% / 0.66 | -9.90% / -41.00% / -0.37 | -8.54% / -38.61% / -0.33 | -2.27% / -22.82% / -0.08 / 0% | -3.40% / -29.79% / -0.12 | +0.43% / -28.19% / 0.11 | +9.17% / -21.10% / 0.66 |
| **V0_exBSE** | ex-24-09..11 | -0.82% / -36.83% / 0.11 | -21.07% / -40.09% / -1.16 | -19.24% / -37.07% / -1.12 | -6.98% / -22.82% / -0.50 / 0% | -8.62% / -29.79% / -0.49 | -5.80% / -28.19% / -0.31 | +0.49% / -21.10% / 0.11 |

### 5.3 Post-Hoc `BIG6_BANKS` Hindsight Sensitivity (Explicitly Excluded from Primary Verdict)
- Adding post-hoc `BIG6_BANKS` to `sg0 + SW-L1` (`2015–2024`, `W=120`, monthly) causes `MinVar-LW` to allocate an average `48.1%` to `BIG6_BANKS` (`47.9%` pre-2022, `48.5%` in 2022–2024, max `70.4%`), producing ALL 2015–2024 Net Ann `+6.98%`, Sharpe `0.464` (pre-2022 Sharpe `0.423`, 2022–2024 Sharpe `0.612`).
- On real `V4` (`2022.08–2024`), adding post-hoc `BIG6_BANKS` puts `47.4%` into `BIG6`, inflating `MinVar-LW` to Net Ann `+7.19%`, MDD `-19.77%`, Sharpe `0.548` (ex-2024-09..11: `+2.25%`, Sharpe `0.241`) — confirming Opus F12 / Gemini F2 that including a post-hoc 2023–24 bank basket creates an artificial hindsight boost.

---

## 6. Summary Returns Table & Final Verdict

### Headline Summary — Primary Cell (`W = 120`, Monthly, Book `sg0` + Disjoint SW-L1 Top-10 Sectors)
*Vol-matched book+cash uses static scalar $e^* = 0.664$ matching `Min-variance LW` full-sample volatility. Avg Turnover is annualized one-way allocation turnover (`× 252`; sector baskets also pay full internal monthly ledger fees).*

| Strategy | ALL Net Ann | ALL MDD | ALL Sharpe | ALL Avg TO | ex-24-09..11 Net Ann | ex-24-09..11 MDD | ex-24-09..11 Sharpe | ex-24-09..11 Avg TO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Book alone (sg0)** | +26.95% | -53.79% | 0.956 | 0.00% | +22.12% | -53.79% | 0.835 | 0.00% |
| **1/N** | -6.44% | -79.04% | -0.121 | 28.78% | -9.10% | -78.72% | -0.239 | 28.63% |
| **Inverse-vol** | -5.63% | -77.51% | -0.098 | 38.69% | -8.16% | -76.96% | -0.211 | 38.10% |
| **Min-variance LW** | +7.46% | -42.01% | 0.465 | 57.35% | +6.44% | -42.01% | 0.419 | 55.92% |
| **Momentum-MV** | +9.10% | -48.53% | 0.498 | 108.64% | +7.96% | -48.53% | 0.453 | 107.45% |
| **Reversal-MV** | +1.89% | -49.72% | 0.195 | 433.89% | +0.46% | -49.72% | 0.128 | 433.67% |
| **Vol-matched book+cash** | +18.35% | -39.64% | 0.956 | 0.00% | +15.29% | -39.64% | 0.835 | 0.00% |

### Final Verdict (Pre-Registered Criteria, `PREREG.md §4`)

1. **P1 — Covariance Optimization (`MinVar-LW` vs `1/N`):** **`PASS`** (Primary `W=120` Monthly: `ΔSR = +0.586`, `p_raw = 0.0007`, `p_Holm(m=2) = 0.0014`; ex-2024-09..11 `ΔSR = +0.658`; positive in `6/6` surface cells). Out-of-sample volatility ratio `MinVar-LW / 1/N = 0.749` and `MinVar-LW / Inv-Vol = 0.770`. Off-diagonal hedge value vs `Inv-Vol`: `ΔSR = +0.563` (`p = 0.0012`, `6/6` cells). Dynamic vs static average-weight control (`MinVar-LW − Static(w̄)`): `ΔSR = +0.152` (`p = 0.1669`).
2. **P2 — Industry Momentum Rotation (`Momentum-MV` vs `MinVar-LW`):** **`FAIL (NULL)`** (Primary `W=120` Monthly: `ΔSR = +0.034`, `p_raw = 0.7472`, `p_Holm(m=2) = 0.7472`; ex-2024-09..11 `ΔSR = +0.034`; positive in `3/6` surface cells; 500-run shuffled-μ permutation null: observed SR `0.498` vs null mean `-0.051`, `p_perm = 0.0020`).
3. **Secondary — Short-Term Industry Reversal (`Reversal-MV` vs `MinVar-LW`):** `ΔSR = -0.270` (`p_raw = 0.0353`, `0/6` cells; 500-run shuffled-μ null: observed SR `0.195` vs null mean `0.047`, `p_perm = 0.0918`).
4. **Takeaway:** Under realistic A-share micro-frictions (disjoint monthly-rebalanced Top-10 SW-L1 baskets with exact `decision_v3` tick/stamp/lot costs at both layers), long-only risky optimization cleanly reduces portfolio volatility vs `1/N` and `book alone`, but because zero SW-L1 sectors are negatively correlated with the small-cap book, it operates as low-volatility diversification rather than a true negative-correlation hedge. Any true hedge of the small-cap book requires an explicit short/derivative instrument (Module H, separate).
