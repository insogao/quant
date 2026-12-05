# DR8 Pre-Registration — Minute Lead-Lag Census (Prerequisite for MF)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR8`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR8), `IDEAS_V2_O4.md` (C1, C3), `IDEAS_V2_O1.md` (T2)
- **Status / Data Discipline:**
  - **2020–2021:** Discovery window (fresh for minute lead-lag census).
  - **2022–2024:** Replication window (**2022–2024 is already spent; all 2022–2024 results are descriptive / candidate-only**).
  - **Hard boundary:** Strictly `date <= 2024-12-31`. Never read any file or row dated `>= 2025-01-01`. Enforced on every load via `common.config.assert_max_date_le_2024` and `filter_minute_files_le_2024`.
  - Never interpolate or fill missing/halted bars (`NaN` retained; pairwise deletion only).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Universe, Minute Bars & Cleaning

- **Minute files:** `D:\quant\2020.parquet` .. `D:\quant\2024.parquet` (241 right-labelled 1-min bars per trading day, UTC-ms converted to `Asia/Shanghai`).
- **Exclusions:**
  - Exclude B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`) via `common.data.is_b_share_expr`.
  - Exclude opening auction bar `09:30` (`minute == 570`) and closing auction bars `14:57–15:00` (`minute in 897..900`), plus leftover minute `14:56` (`minute == 896`) so all 5-min bars have exact 5-minute width.
  - Respect the lunch break (`11:30` to `13:01`):
    - Morning session: `09:31–11:30` → 24 five-minute bars (`b = 0..23`).
    - Afternoon session: `13:01–14:55` → 23 five-minute bars (`b = 24..46`).
    - No return and no lagged pair ever crosses overnight or the lunch break.
- **5-min log return definition:**
  - Only 1-min rows with `volume > 0`, `amount > 0`, `open > 0`, `close > 0` contribute to a 5-min bar. Bars with no valid trades remain `NaN` (never filled).
  - For session-start bars (`b = 0` = 09:31–09:35; `b = 24` = 13:01–13:05): `r[b] = log(close_5m[b] / open_5m[b])`.
  - For interior continuous bars (`b = 1..23` and `b = 25..46`): `r[b] = log(close_5m[b] / close_5m[b-1])` ONLY when both bar `b` and bar `b-1` have valid trades (`vol > 0`), else `NaN`.
- **PIT monthly universe & metadata (from `common.data.load_truncated_panel`):**
  - Strictly PIT as of the last trading day prior to month `m` (for Jan 2020, first trading day's prior/day-1 liquidity): top `N = 800` non-B-share stocks by trailing 20-day mean `amount` (`size_proxy`) for pairwise and group→stock tests.
  - PIT `sw_l1` (Shenwan L1, noting the 2021-07-30 classification code change handled PIT per month by `load_truncated_panel`).
  - Full non-B-share universe split into `K = 10` PIT deciles by `size_proxy` for collective size/liquidity advection (T2).

## 2. Own-Lag Removal (C3 Residualization)

For each month `m` and each stock `i` in the Top-800 universe, construct within-session distributed-lag covariates strictly within the same half-day (`ℓ = 0..3` for market EW return `m(t)` and leave-one-out PIT `sw_l1` group return `g_i(t)`; `ℓ = 1..2` for stock `i`'s own lagged return `r_i(t-ℓ)`):

$$r_i(t) = \alpha_i + \sum_{\ell=0}^{3} a_{i,\ell} m(t-\ell) + \sum_{\ell=0}^{3} b_{i,\ell} g_i(t-\ell) + \sum_{\ell=1}^{2} c_{i,\ell} r_i(t-\ell) + \varepsilon_i(t)$$

Estimated by ridge regression (`λ = 1e-4` on standardized predictors) per stock-month.
We report BOTH:
1. **Market-demeaned raw 5-min residuals** `r_i(t) - m(t)` (benchmark before C3 lag removal), and
2. **C3 delay-residualized returns** `ε_i(t)` (primary, after removing own lag on market, `sw_l1` group, and own AR(2)).

## 3. Primary & Secondary Hypotheses (Frozen)

### Frozen Primary Test
- **Target:** Month-to-month persistence of the **top 1%** directed off-diagonal pairs `(i -> j)` (`i != j`) ranked by `|r_{ij}(m)|` (lag-1 = 5-min correlation `corr(ε_i(t), ε_j(t+1))`, strictly within half-day sessions, minimum `cnt >= 150` valid pairs in both month `m` and month `m+1`), evaluated in month `m+1` against a **circular-time-shift null** (`B = 100` shifts per month, independently shifting each stock's residual series circularly within each half-day session so own autocorrelation and intraday variance profile are preserved while cross-stock lead-lag is destroyed).
- **Frozen primary statistics:**
  1. **Same-sign Top-1% overlap rate** in month `m+1` (obs vs null mean, SD, empirical `p_perm = (1 + #{null >= obs}) / (B + 1)`),
  2. **Sign-preserved next-month correlation** `mean(sign(r_{ij}(m)) * r_{ij}(m+1))` on month-`m` top-1% pairs (obs vs circular-shift null),
  3. **Storey's π₁** (estimated true replication fraction in month `m+1` among month-`m` top-1% pairs).
- **Evaluated separately on:**
  - Discovery `2020–2021` (23 month transitions),
  - Replication `2022–2024` (35 month transitions; plus `ex-BSE`, `ex-2024-09..11`, and per year).
- **Decision rule (gating MF GPU runs):**
  - `PASS_PAIRWISE_GATE`: In BOTH Discovery (`2020–2021`) AND Replication (`2022–2024`), C3-residualized top-1% same-sign overlap exceeds circular-shift null at `p_perm < 0.05` AND `excess overlap >= +0.20 percentage points` (i.e., `>= 1.4x` null) AND sign-preserved next-month correlation > 0 at `p_perm < 0.05`.
  - Otherwise `FAIL_PAIRWISE_GATE` (meaning pairwise minute lead-lag does not persist after removing own lag on market and `sw_l1` group).

### Secondary Tests (Reported in Full)
1. **Group → stock lagged correlation:** Persistence of top-1% `(sw_l1 group G -> stock i)` pairs at lag 1 (`5 min`) after C3 residualization vs circular-shift null.
2. **Collective lead-lag along size / liquidity axis (O1 T2):**
   - `10 × 10` decile cross-correlation `C(d_lead, d_lag; Δt)` for `Δt ∈ {-3, -2, -1, 0, +1, +2, +3}` (5-min bars) on raw market-demeaned and C3-residualized returns.
   - Asymmetry `A(Δt) = corr(r_D10(t), r_D1(t+Δt)) - corr(r_D1(t), r_D10(t+Δt))` (high-liquidity D10 leading low-liquidity D1) and ridge slope vs circular-shift null (`B = 100`) and decile-coordinate permutation null (`B = 200`), comparing Discovery `2020–2021` vs Replication `2022–2024`.
3. **Diagnostic breakdown of top-1% pairs:** Share within same `sw_l1`, share where leader has higher liquidity (`size_proxy_i > size_proxy_j`), and comparison before vs after C3 own-lag removal.
4. **Opening Returns Table:** Daily Top-800 EW benchmark + simple descriptive C3-advection signal check (and Primary B reference) across Full, `ex-BSE`, `ex-2024-09..11`, and per year (`2020–2024`), with CAGR, log-growth (`×242`), MDD, Calmar, Sharpe, and turnover.
