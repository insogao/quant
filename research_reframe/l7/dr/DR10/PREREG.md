# DR10 Pre-Registration — Hot-Leader Census (人气高位票 Sector Lead-Lag Test)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR10`
- **Source:** User hypothesis (follow-up to DR8 minute lead-lag census)
- **Status / Data Discipline:**
  - **2020–2021:** Discovery window (fresh for hot-leader intraday census).
  - **2022–2024:** Replication window (**2022–2024 is already spent; all 2022–2024 results are descriptive / candidate-only**).
  - **Hard boundary:** Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024` and `filter_minute_files_le_2024`).
  - Never interpolate or fill missing/halted bars (`NaN` retained). Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Universe, 5-Min Bars & Own-Lag Removal (Reusing DR8 Machinery)

- **Minute files:** `D:\quant\2020.parquet` .. `2024.parquet` (241 right-labelled bars/day, UTC-ms → `Asia/Shanghai`).
- **Cleaning:** Reuses `DR8.run_dr8.aggregate_1m_to_5m_returns`: excludes B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`), excludes `09:30` auction and `14:56–15:00` closing/partial bars, isolates morning (`09:31–11:30`, bars `0..23`) and afternoon (`13:01–14:55`, bars `24..46`) across the lunch break.
- **PIT sector grouping:** Daily PIT `sw_l1` from `common.data.load_truncated_panel(use_cache=True)` (handles 2021-07-30 SW code change seamlessly day-by-day). Require `>= 10` valid stocks per sector-day.
- **Follower own-lag removal (within each month, strictly within half-day sessions):**
  - For every stock `i` in month `m`, fit ridge regression (`λ = 1e-4` on standardized predictors) removing contemporaneous market EW `m(b)`, lagged market `m(b-1..b-3)`, and own AR lags `r_i(b-1..b-3)`:
    $$r_i(b) = \alpha_i + \sum_{\ell=0}^{3} a_{i,\ell} m(b-\ell) + \sum_{\ell=1}^{3} c_{i,\ell} r_i(b-\ell) + \varepsilon_i(b)$$
  - Leader 5-min returns are market-demeaned `L_{k,g}(b) = mean_{j \in \text{leaders}(k,g,t)} (r_j(b) - m(b))`.
  - **Common non-leader follower pool:** On each sector-day `(g, t)`, all five sector leader sets `(a)–(e)` are evaluated on the exact same follower set `F_{g,t} = sector(g,t) \ (HOT3 ∪ LIMIT3 ∪ LIQ ∪ Placebo)` so no leader predicts itself and comparisons are 100% apples-to-apples.

## 2. Leader Definitions (Strictly Causal: Information `<= t - 1` Close Only)

Per PIT `sw_l1` sector `g` on day `t`:
- **(a) `HOT-3`:** Top 3 stocks by composite within-sector percentile rank of trailing 20-day return `ret20[t-1]` and amount surge `mean_5d(amount)[t-1] / mean_60d(amount)[t-1]`.
- **(b) `LIMIT-3`:** Top 3 stocks with active consecutive limit-up streak `streak[t-1] >= 1` (computed causally via `decision_v2.at_limit(symbol, date, close, reference_close, upper=True, mode="price_band")`), tie-broken by `amount[t-1]` descending. (Sector-days with 0 limit-up stocks have `LIMIT-3` inactive; active coverage is reported explicitly.)
- **(c) `LIQ`:** Top 10% (minimum 3 stocks) by trailing 20-day mean amount (`size_proxy[t-1]`), matching DR8.
- **(d) `EW`:** Whole-sector equal-weight 5-min market-demeaned return (excluding the follower set? No: whole-group average excluding the evaluated follower stock `i`, i.e., leave-one-out EW of sector `g`, and also evaluated on `F_{g,t}`).
- **(e) `Placebo`:** 3 random non-`HOT-3` sector members matched to `HOT-3` on `size_proxy[t-1]` (drawn uniformly from nearest 6 liquidity peers per `HOT-3` leader).
- **Market-wide Space Board (`SPACE-BOARD`, 空间板):** Single stock `s*` across the entire non-B-share market with the longest consecutive limit-up streak `streak[t-1] >= 1` (tie-broken by `amount[t-1]` descending); evaluated separately on (1) non-`s*` stocks in `s*`'s PIT `sw_l1` sector and (2) all non-`s*` stocks market-wide.

## 3. Statistics, Null & Required Splits

- **Daily predictive metrics (lags `ℓ = 1, 2, 3`, strictly within half-day sessions):**
  1. **Lag-1 5-min correlation** `corr_k(t) = corr(L_{k,g}(b-1), ε_i(b))` pooled across all follower-bars on day `t`.
  2. **3-lag adjusted `R²_k(t)`** from regressing `ε_i(b)` on `[L_{k,g}(b-1), L_{k,g}(b-2), L_{k,g}(b-3)]` per day `t` (in `bps` of `R²`, i.e., `× 10^4`, and incremental `ΔR²_over_EW(t) = R²([EW_{1..3}, L_{k,1..3}]) - R²(EW_{1..3})`).
- **Circular-time-shift null (`B = 100` shifts per month):** Independently circularly shift each sector's leader series along the month's valid bar sequence to compute null `corr` and null `R²`, giving empirical `p_perm`.
- **Required splits (Discovery `2020–2021` & Replication `2022–2024`):**
  1. **Leader-down vs Leader-up bars** (`L_{k,g}(b-1) < 0` vs `> 0`): lag-1 regression slope `β_down` vs `β_up` and correlation `corr_down` vs `corr_up` (crash asymmetry test).
  2. **Follower liquidity quintiles (`Q1` least liquid .. `Q5` most liquid by PIT `size_proxy[t-1]`):** checks whether lead-lag persists in liquid `Q4–Q5` followers or is confined to stale `Q1` prices.
  3. **Intraday session split:** First 30 minutes (`09:31–10:00`, bars `0..5`) vs rest of day (`10:01–14:55`, bars `6..46`).

## 4. Frozen Primary Hypothesis & Verdict Rule

- **Frozen Primary:** **`HOT-3` vs `LIQ`**, paired over trading days `t` on the **Replication period (`2022–2024`)**:
  - Primary endpoint 1: Paired daily `ΔR²(t) = R²_{HOT-3}(t) - R²_{LIQ}(t)` (lags 1–3, HAC6 & stationary bootstrap `mean_block=20, B=5,000`).
  - Primary endpoint 2: Paired daily `Δcorr(t) = corr_{HOT-3}(t) - corr_{LIQ}(t)` (lag 1, HAC6 & stationary bootstrap).
  - Also report Discovery (`2020–2021`), `ex-BSE`, `ex-2024-09..11`, and per year (`2020–2024`).
- **Verdict rule:**
  - `HOT3_BEATS_LIQ`: In Replication (`2022–2024`), `HOT-3` beats `LIQ` on BOTH `ΔR² > 0` AND `Δcorr > 0` with two-sided HAC6 `p < 0.05` (and exceeds circular-shift null & `Placebo`).
  - `LIQ_BEATS_HOT3`: In Replication (`2022–2024`), `LIQ` significantly beats `HOT-3` (`ΔR² < 0`, `p < 0.05`).
  - `NO_DIFFERENCE_OR_MIXED`: Neither clears two-sided `p < 0.05` on both endpoints.
