# L7 Module MA (I024 / E022) — Moving-Average Exposure Rules Report

- **Verdict:** **`FAIL`** (`PASS_CANDIDATE` requires all 5 pre-registered gate checks; MA is an exploratory family `l7_ma` separate from the closed L7 Holm family; any candidate proceeds to its own pre-registered one-shot index test on `2025-01..2026-09`).
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/ma/PREREG.md) (`sha256`: `c249c8597580d7151771a3f3c0562ef133bd80033ea71996661b603723176115`).
- **Sample & Calendar:** `2012-01-04..2024-12-31` (3157 trading days, 2011 warm-up, strictly `<= 2024-12-31`, identical across all 112 unique cells).
- **Primary cell (frozen):** `R1, S=5, L=20, e_low=0.5, signal=sg0, t+1 open execution, 20 bp/|Δe|`.
- **Mathematical equivalence note:** Because simple moving average slope satisfies `MA_k(t) - MA_k(t-1) = (NAV_t - NAV_{t-k}) / k`, rule family **R1** (`MA_S` slope `< 0` AND `MA_L` slope `< 0`) is mathematically identical to a **dual time-series momentum (TSMOM)** rule: `P_t < P_{t-5}` AND `P_t < P_{t-20}`.

## 1. Returns Summary: Primary vs `Const(ē)` vs Always-In

### 1.1 Across Lenses (`Full`, `ex-2015`, `ex-2024-09..11`, `2016–2024`)

| Lens | Arm | Days | Avg Exp `ē` | CAGR | Ann Vol | Sharpe | `ΔSharpe` vs `Const(ē)` | 1-sided `p` | Max DD | CDaR(95%) | Ulcer | Sw/yr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full (2012-2024) | **Primary MA** | 3157 | 0.884 | +29.19% | 23.63% | 1.204 | +0.106 | 0.1228 | -40.49% | 29.66% | 11.92% | 26.3 |
| Full (2012-2024) | **Const(e_bar)** | 3157 | 0.884 | +27.26% | 24.81% | 1.097 | — | — | -49.28% | 32.53% | 11.98% | 0.0 |
| Full (2012-2024) | **Always-In** | 3157 | 1.000 | +30.74% | 28.07% | 1.097 | — | — | -53.79% | 36.39% | 13.60% | 0.0 |
| ex-2015 | **Primary MA** | 2913 | 0.881 | +18.81% | 20.57% | 0.942 | +0.011 | 0.4370 | -36.35% | 29.07% | 12.02% | 27.3 |
| ex-2015 | **Const(e_bar)** | 2913 | 0.881 | +19.08% | 21.19% | 0.931 | — | — | -36.77% | 28.37% | 10.95% | 0.0 |
| ex-2015 | **Always-In** | 2913 | 1.000 | +21.50% | 24.05% | 0.931 | — | — | -40.83% | 31.80% | 12.42% | 0.0 |
| ex-2024-09..11 | **Primary MA** | 3099 | 0.883 | +25.49% | 22.95% | 1.106 | +0.100 | 0.1431 | -40.49% | 29.74% | 12.01% | 26.7 |
| ex-2024-09..11 | **Const(e_bar)** | 3099 | 0.883 | +23.98% | 24.35% | 1.006 | — | — | -49.25% | 32.61% | 12.07% | 0.0 |
| ex-2024-09..11 | **Always-In** | 3099 | 1.000 | +26.97% | 27.56% | 1.006 | — | — | -53.79% | 36.50% | 13.72% | 0.0 |
| 2016-2024 | **Primary MA** | 2187 | 0.873 | +13.42% | 20.86% | 0.709 | +0.026 | 0.3803 | -34.18% | 28.06% | 12.39% | 28.2 |
| 2016-2024 | **Const(e_bar)** | 2187 | 0.873 | +13.17% | 21.54% | 0.683 | — | — | -36.50% | 28.21% | 11.61% | 0.0 |
| 2016-2024 | **Always-In** | 2187 | 1.000 | +14.77% | 24.67% | 0.683 | — | — | -40.83% | 31.88% | 13.28% | 0.0 |

### 1.2 Per Calendar Year (`2012–2024`) & `sg0` Lag-1 Autocorrelation

Full-sample `sg0` lag-1 daily return autocorrelation: `+0.1267`.

| Year | Days | `ē` | Switches | Primary Ret | `Const(ē)` Ret | Always-In Ret | Primary SR | `Const(ē)` SR | `ΔSR` | Primary MDD | Always-In MDD | `sg0` AC(1) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2012 | 243 | 0.848 | 37 | +10.35% | +13.83% | +15.99% | 0.60 | 0.75 | -0.15 | -18.70% | -19.28% | +0.097 |
| 2013 | 238 | 0.918 | 22 | +35.24% | +41.59% | +45.79% | 1.77 | 1.99 | -0.22 | -13.56% | -16.48% | +0.034 |
| 2014 | 245 | 0.947 | 12 | +64.73% | +65.38% | +69.92% | 2.76 | 2.80 | -0.04 | -11.68% | -11.39% | +0.111 |
| 2015 | 244 | 0.922 | 14 | +237.46% | +180.73% | +202.44% | 2.96 | 2.30 | +0.66 | -40.49% | -53.79% | +0.269 |
| 2016 | 244 | 0.920 | 27 | +11.32% | +18.73% | +19.98% | 0.53 | 0.74 | -0.21 | -28.67% | -30.73% | -0.084 |
| 2017 | 244 | 0.836 | 30 | -13.63% | -8.41% | -10.19% | -0.97 | -0.55 | -0.42 | -18.04% | -19.11% | +0.077 |
| 2018 | 243 | 0.823 | 34 | -10.44% | -16.10% | -19.65% | -0.51 | -0.79 | +0.28 | -23.05% | -31.19% | +0.012 |
| 2019 | 244 | 0.885 | 35 | +28.28% | +34.00% | +38.80% | 1.43 | 1.65 | -0.21 | -16.93% | -16.63% | -0.012 |
| 2020 | 243 | 0.883 | 25 | +7.78% | +18.43% | +20.79% | 0.49 | 1.01 | -0.52 | -17.19% | -15.16% | +0.102 |
| 2021 | 243 | 0.909 | 15 | +39.06% | +36.27% | +40.38% | 2.62 | 2.32 | +0.29 | -8.79% | -11.53% | +0.185 |
| 2022 | 242 | 0.872 | 21 | +13.78% | +5.95% | +6.48% | 0.82 | 0.40 | +0.42 | -22.71% | -25.85% | +0.059 |
| 2023 | 242 | 0.886 | 29 | +27.04% | +27.84% | +31.79% | 2.19 | 2.08 | +0.11 | -7.63% | -9.12% | +0.089 |
| 2024 | 242 | 0.843 | 29 | +24.64% | +14.07% | +15.60% | 0.87 | 0.58 | +0.28 | -22.41% | -34.33% | +0.092 |

## 2. Candidate Gate Evaluation (All 5 Required)

| Check | Criterion | Observed | Status |
|---|---|---|---|
| **G1** | `t+1 open` one-sided `p < 0.05` (`ΔSR > 0`, block=20, B=10,000) | `ΔSR = +0.1065`, `p = 0.1228` (block=40 `p = 0.1192`, LW-HAC SE = `0.0977`) | **FAIL** |
| **G2** | `t+2 open` lag `ΔSR > 0` | `ΔSR = +0.0333` (`p = 0.3229`) | **PASS** |
| **G3** | `ex-2015` lens `ΔSR > 0` | `ΔSR = +0.0107` (`p = 0.4370`) | **PASS** |
| **G4** | `2016–2024` lens `ΔSR > 0` (comparable with Module T) | `ΔSR = +0.0259` (`p = 0.3803`) | **PASS** |
| **G5** | All 4 neighbors (`S±1`, `L±1`) `ΔSR > 0` | `(3,20)`: `+0.016`, `(10,20)`: `+0.055`, `(5,15)`: `+0.134`, `(5,30)`: `-0.076` | **FAIL** |
| **Gate** | **ALL 5** | **`FAIL`** | **FAIL** |

## 3. Secondary Metrics, Robustness & Random-Timing Null

- **Tail drawdown & risk (Primary vs `Const(ē)`):** `ΔCDaR(95%) = -2.86 pp` (`29.66%` vs `32.53%`); Ulcer Index `11.92%` vs `11.98%`.
- **Capture asymmetry (vs Always-In `sg0`):** Upside capture `0.855`, Downside capture `0.839`, Asymmetry (`Up − Down`) = `+0.016`; Bottom-10% down-day capture `0.806`.
- **Activity & cost:** `26.3` switches/yr, annualized cost `263.4` bp/yr at 20 bp/|Δe|.
- **40 bp cost sensitivity:** CAGR `+25.83%`, `ΔSharpe = -0.0060` (one-sided `p = 0.4888`).
- **Open-split consistency check:** Mean `|r_id_ew - r_id_port| = 0.412` bp/d; linear additive open-split with stock-level `r_id_ew` yields `ΔSharpe = +0.1096` (vs compounded `+0.1065`).
- **Random-timing null (`B = 2000` circular shifts `>= 60` days):** Null `ΔSharpe` mean `-0.1322` (SD `0.0814`, 5th/50th/95th = `-0.2623` / `-0.1339` / `+0.0067`). Observed `ΔSharpe = +0.1065` lies at the **99.55th percentile** (empirical one-sided `p = 0.0050`).

## 4. Full 112-Cell Surface & Studentized Romano–Wolf Stepdown

- **Surface counts (`K = 112` unique cells):** Raw 1-sided `p < 0.05` (block 20): **7/112**; Studentized RW `p < 0.05`: **0/112** (block 20) / **1/112** (block 40); Studentized RW `p < 0.10`: **1/112** (block 20) / **2/112** (block 40).
- **Primary cell studentized RW p-value:** `rw_p (block=20) = 0.6434`, `rw_p (block=40) = 0.5961`.
- **Top studentized cell across 112 cells:** `R3_S3_L15_e05_sg0` (`ΔSR = +0.2732`, `t_HAC = +2.72`, `rw_p(20) = 0.0545`, `rw_p(40) = 0.0310`).

### 4.1 Surface Heatmaps (`ΔSharpe` and `rw_p` at block=20)

#### Signal = `sg0`, `e_low = 0.0` (`ΔSharpe [rw_p]`)

| Family / S | L = 15 | L = 20 | L = 30 | L = 60 |
|---|---:|---:|---:|---:|
| R1 (S=3) | +0.050 [0.926] | -0.095 [0.982] | -0.330 [0.999] | -0.288 [0.999] |
| R1 (S=5) | +0.148 [0.819] | +0.090 [0.887] | -0.279 [0.998] | -0.218 [0.998] |
| R1 (S=10) | +0.027 [0.942] | -0.030 [0.969] | -0.324 [0.999] | -0.314 [0.999] |
| R2 (price<MA_L) | +0.156 [0.825] | +0.313 [0.520] | +0.108 [0.876] | -0.252 [0.997] |
| R3 (S=3) | +0.405 [0.353] | +0.223 [0.714] | -0.014 [0.964] | -0.308 [0.998] |
| R3 (S=5) | +0.217 [0.742] | +0.164 [0.821] | -0.132 [0.985] | -0.322 [0.998] |
| R3 (S=10) | +0.066 [0.916] | +0.001 [0.957] | -0.099 [0.982] | -0.422 [0.999] |

#### Signal = `sg0`, `e_low = 0.5` (`ΔSharpe [rw_p]`)

| Family / S | L = 15 | L = 20 | L = 30 | L = 60 |
|---|---:|---:|---:|---:|
| R1 (S=3) | +0.085 [0.788] | +0.016 [0.933] | -0.104 [0.997] | -0.096 [0.997] |
| R1 (S=5) | +0.134 [0.549] | **+0.106 [0.643]** | -0.076 [0.992] | -0.060 [0.986] |
| R1 (S=10) | +0.087 [0.763] | +0.055 [0.848] | -0.090 [0.995] | -0.107 [0.998] |
| R2 (price<MA_L) | +0.164 [0.406] | +0.233 [0.112] | +0.142 [0.476] | -0.018 [0.970] |
| R3 (S=3) | +0.273 [0.054] | +0.186 [0.326] | +0.085 [0.760] | -0.047 [0.982] |
| R3 (S=5) | +0.185 [0.353] | +0.158 [0.478] | +0.027 [0.919] | -0.058 [0.982] |
| R3 (S=10) | +0.112 [0.642] | +0.081 [0.762] | +0.030 [0.910] | -0.113 [0.994] |

#### Signal = `EW`, `e_low = 0.0` (`ΔSharpe [rw_p]`)

| Family / S | L = 15 | L = 20 | L = 30 | L = 60 |
|---|---:|---:|---:|---:|
| R1 (S=3) | -0.032 [0.969] | +0.059 [0.916] | -0.227 [0.998] | -0.366 [0.999] |
| R1 (S=5) | -0.020 [0.964] | +0.101 [0.877] | -0.228 [0.998] | -0.319 [0.999] |
| R1 (S=10) | -0.072 [0.980] | -0.034 [0.969] | -0.256 [0.998] | -0.354 [0.999] |
| R2 (price<MA_L) | +0.299 [0.630] | +0.102 [0.891] | -0.040 [0.970] | -0.183 [0.990] |
| R3 (S=3) | +0.061 [0.922] | +0.065 [0.919] | -0.077 [0.980] | +0.019 [0.947] |
| R3 (S=5) | -0.077 [0.980] | -0.081 [0.980] | +0.026 [0.942] | -0.179 [0.989] |
| R3 (S=10) | -0.015 [0.964] | -0.015 [0.964] | -0.068 [0.980] | -0.294 [0.997] |

#### Signal = `EW`, `e_low = 0.5` (`ΔSharpe [rw_p]`)

| Family / S | L = 15 | L = 20 | L = 30 | L = 60 |
|---|---:|---:|---:|---:|
| R1 (S=3) | +0.053 [0.866] | +0.095 [0.683] | -0.046 [0.982] | -0.118 [0.998] |
| R1 (S=5) | +0.062 [0.836] | +0.118 [0.596] | -0.043 [0.982] | -0.093 [0.995] |
| R1 (S=10) | +0.048 [0.882] | +0.060 [0.841] | -0.049 [0.982] | -0.111 [0.998] |
| R2 (price<MA_L) | +0.236 [0.155] | +0.146 [0.503] | +0.083 [0.767] | +0.025 [0.922] |
| R3 (S=3) | +0.124 [0.615] | +0.122 [0.618] | +0.063 [0.840] | +0.112 [0.671] |
| R3 (S=5) | +0.059 [0.858] | +0.056 [0.874] | +0.108 [0.666] | +0.018 [0.934] |
| R3 (S=10) | +0.082 [0.801] | +0.081 [0.782] | +0.055 [0.846] | -0.036 [0.979] |

## 5. Descriptive Signal Indices (`2019–2024`, Outside 112-Cell Family)

| Signal Index | Window | Days | `ē` | CAGR | `Const(ē)` CAGR | Sharpe | `ΔSharpe` | 1-sided `p` | MDD | Sw/yr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sh000001` (SSE Composite) | `2019-01-02..2024-12-31` | 1456 | 0.848 | +19.46% | +22.17% | 0.974 | -0.114 | 0.7445 | -25.71% | 37.9 |
| `sh000852` (CSI 1000) | `2019-01-02..2024-12-31` | 1456 | 0.838 | +23.44% | +21.93% | 1.143 | +0.056 | 0.3459 | -23.52% | 35.1 |

## 6. Descriptive V4 Overlay via Unmodified `decision_v3` (`2022–2024`, Spent)

Note: `2022–2024` is spent; no verdict is drawn from this section. Primary MA schedule (`ē = 0.866` over 2022–2024) was passed directly to `decision_v3.run_ledger(..., exposure=e_t)` (NOT a NAV multiplier).

| Arm (`decision_v3`, Net) | Full CAGR | Full Sharpe | Full MDD | Full CDaR95 | ex-2024-09..11 CAGR | ex-2024-09..11 Sharpe | Target Exp | Realized Exp | Forced Trims (Days) | Cash-Withheld Days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V4 Always-In (e=1.0)** | +27.70% | 0.941 | -39.02% | 24.95% | -1.45% | 0.080 | 1.000 | 0.970 | 0 (0) | 0 |
| **V4 + Primary MA (decision_v3)** | +26.84% | 1.173 | -21.53% | 14.98% | +2.21% | 0.212 | 0.866 | 0.741 | 418 (18) | 0 |
| **V4 + Const(0.75) (decision_v3)** | +20.98% | 0.946 | -29.83% | 18.52% | -0.59% | 0.066 | 0.750 | 0.713 | 0 (0) | 0 |

## 7. Literature Context

- **Faber (2007):** *A Quantitative Approach to Tactical Asset Allocation* (Journal of Wealth Management) — foundational price-vs-moving-average timing rule (`R2`) showing drawdown reduction and risk-adjusted improvement across asset classes.
- **Moskowitz, Ooi & Pedersen (2012):** *Time Series Momentum* (Journal of Financial Economics) — documents positive autocorrelation / trend persistence across horizons; our primary `R1` slope-and rule is mathematically identical to dual-horizon time-series momentum (`P_t < P_{t-5}` and `P_t < P_{t-20}`).
- **Han, Yang & Zhou (2013):** *A New Anomaly: The Cross-Sectional Profitability of Technical Analysis* (Journal of Financial and Quantitative Analysis) — demonstrates moving-average timing gains are concentrated in high-volatility / low-liquidity / small-cap equities, directly matching our `sg0` small-cap tercile focus.
- **Zakamulin (2017):** *Market Timing with Moving Averages: The Anatomy and Performance of Trading Rules* (Palgrave Macmillan) — formalizes the equivalence between MA slope rules and momentum filters and emphasizes out-of-sample / data-snooping controls (studentized Romano–Wolf) when evaluating multi-parameter MA surfaces.

## 8. Artifacts

- [`ma_summary.json`](file:///D:/quant/research_reframe/l7/ma/results/ma_summary.json)
- [`ma_surface_112.csv`](file:///D:/quant/research_reframe/l7/ma/results/ma_surface_112.csv)
- [`ma_primary_daily.parquet`](file:///D:/quant/research_reframe/l7/ma/results/ma_primary_daily.parquet)
- Elapsed: `82.8s`, RSS: `0.82 GiB`.
