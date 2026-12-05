# L7 Module MA (I024 / E022) — Pre-Registration

- **Date frozen:** 2026-12-04 (written BEFORE running any Module MA calculation)
- **Authoritative spec:** `D:\quant\research_reframe\l7_design\L7_AB_MA_SYNTHESIS_v0.2.md`
- **IDs:** Idea `I024`, Experiment `E022`, `trial_family = "l7_ma"` (exploratory family separate from the closed L7 Holm family).
- **One-shot test path:** If Module MA passes its Candidate Gate below, it becomes a candidate for its own pre-registered one-shot test on index data from `2025-01` to `2026-09`.

## 1. Data & Hard Boundary
- **Strict cutoff:** All data strictly `<= 2024-12-31` (`assert_max_date_le_2024` enforced on every load). Zero access to `>= 2025-01-01` or `>= 2026-10-01`. Zero interpolation of suspended/missing quotes.
- **Traded asset:** Open-based causal `sg0` (weekly ISO-week rebuilt equal-weight bottom liquidity tercile by trailing 20-tradable-day mean `amount`, built from `daily_ext_2011_2019.parquet` and `panel.parquet` strictly `<= 2024-12-31`, cached via `common.data.load_open_based_sg0_and_ew()`).
- **Signal indices (112-cell family):** `sg0` NAV and `EW` all-market NAV (2011 warm-up; identical evaluation calendar `2012-01-01 .. 2024-12-31` asserted across all 112 cells).
- **Descriptive signal indices (outside the 112-cell family):** SSE Composite (`sh000001`) and CSI 1000 (`sh000852`), available locally from `2018-08` only.

## 2. Execution (No Look-Ahead)
- Signal at day `t` uses index NAV closes `<= t` only.
- Exposure change from `e_t` to `e_{t+1}` executes at **`t+1 open`**.
- **Day `t+1` return split:**
  - On non-switch days (`e_{t+1} == e_t`), no trade occurs at open: `r_{t+1} = e_t * r_c2c(t+1)`.
  - On switch days (`e_{t+1} != e_t`), overnight return (`close[t] -> open[t+1]`) earns old exposure `e_t`, trade occurs at `open[t+1]` paying `cost * |e_{t+1} - e_t|`, and intraday return (`open[t+1] -> close[t+1]`, portfolio-consistent `r_id_port = (1 + r_c2c) / (1 + r_on) - 1`, verified against equal-weight stock-level `r_id`) earns new exposure `e_{t+1}`:
    `r_{t+1} = (1 + e_t * r_on(t+1)) * (1 + e_{t+1} * r_id_port(t+1)) - 1 - cost * |e_{t+1} - e_t|`.
  - Default cost: `20 bp` (`0.0020`) per unit `|Δe|`. Sensitivity: `40 bp` (`0.0040`) per unit `|Δe|`.
- **Lag robustness (`t+2` execution):** Signal computed at close `t` applied at `t+2 open` (1 extra trading day delay).

## 3. Rule Families & 112-Cell Grid
Moving averages are simple moving averages (`SMA`) of the signal index NAV: `MA_k(t) = (1/k) sum_{j=0}^{k-1} NAV_{t-j}`.
- **R1 (slope-and):** `MA_S(t) - MA_S(t-1) < 0` AND `MA_L(t) - MA_L(t-1) < 0` -> `e = e_low`, else `1.0`.
  - Mathematical note: because `MA_k(t) - MA_k(t-1) = (NAV_t - NAV_{t-k}) / k`, R1 is identically a dual time-series momentum (TSMOM) rule: `P_t < P_{t-S}` AND `P_t < P_{t-L}`.
- **R2 (price-vs-MA):** `NAV_t < MA_L(t)` -> `e = e_low`, else `1.0` (independent of `S`).
- **R3 (MA cross):** `MA_S(t) < MA_L(t)` -> `e = e_low`, else `1.0`.

Grid parameters:
- `L ∈ {15, 20, 30, 60}`
- `S ∈ {3, 5, 10}` with `S < L` (12 `(S, L)` pairs)
- `e_low ∈ {0.0, 0.5}`
- `signal_index ∈ {sg0, EW}`
- Exact unique cell count (asserted in code and pytest): `48 (R1) + 16 (R2) + 48 (R3) = 112` cells.

## 4. Primary Cell & Candidate Gate (Frozen)
- **Primary cell:** `R1, S = 5, L = 20, e_low = 0.5, signal = sg0, t+1 open execution, 20 bp/|Δe|`.
- **Benchmark:** Constant exposure `Const(ē)` at the rule's own realized mean exposure `ē` over the evaluation window (`r_bench = ē * sg0_ret_c2c`).
- **Primary test:** `ΔSharpe = SR(rule) - SR(Const(ē))`, one-sided (`H1: ΔSharpe > 0`) paired stationary bootstrap (Politis & Romano 1994, `mean_block = 20`, `B = 10,000`) at `α = 0.05`.
- **Candidate Gate (ALL 5 required):**
  1. One-sided `p < 0.05` (with `ΔSharpe > 0`) under `t+1 open` execution;
  2. `ΔSharpe > 0` under `t+2` lag execution;
  3. `ΔSharpe > 0` on the `ex-2015` lens (excluding calendar year 2015);
  4. `ΔSharpe > 0` on the `2016–2024` lens (comparable with Module T);
  5. Matching signs (`ΔSharpe > 0`) in all 4 neighboring cells (`R1, e_low = 0.5, signal = sg0` at `(S=3, L=20)`, `(S=10, L=20)`, `(S=5, L=15)`, `(S=5, L=30)`).
- **Surface-wide claims:** Studentized Romano–Wolf (2005) stepdown across all 112 cells using Ledoit–Wolf (2008) HAC Sharpe-difference SEs, at `mean_block = 20` AND `mean_block = 40` sensitivity.

## 5. Secondary Metrics, Controls & Descriptive Overlay
- **Lenses:** Full (`2012–2024`), `ex-2015`, `ex-2024-09..11`, `2016–2024`, and per calendar year (`2012..2024`).
- **Secondary descriptive metrics:** `ΔCDaR(95%)`, Ulcer index, capture asymmetry (`UpCap − DownCap`, daily and bottom-10% `sg0` down days), switches/year, `40 bp` cost sensitivity, and lag-1 autocorrelation of `sg0` by year.
- **Random-timing null:** Circularly shift the primary rule's exposure-state sequence by a random offset `>= 60` trading days (`B = 2,000` replicates, preserving exact switch count and mean exposure); report percentile of observed `ΔSharpe` and empirical `p = (1 + count) / (B + 1)`.
- **V4 overlay (descriptive, 2022–2024, spent):** Feed primary rule's `e_t` schedule into unmodified `decision_v3.run_ledger(..., exposure=e_t)` (NOT a NAV multiplier); report returns, realized exposure, forced trims, and cash-withheld days.
- **Literature citations:** Faber (2007); Moskowitz, Ooi & Pedersen (2012); Han, Yang & Zhou (2013); Zakamulin (2017).
