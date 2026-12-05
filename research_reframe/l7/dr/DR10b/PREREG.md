# DR10b — 1-Minute Leader Event Study Pre-Registration (E1 Seal / E2 Break / E3 Sharp Move)

- **Date frozen:** 2026-12-04 (frozen BEFORE running DR10b code or inspecting any DR10b outputs)
- **Trial family:** `l7_dr` (next free Idea / Experiment IDs assigned dynamically at log time)
- **Governance & Data Hygiene:**
  - **Discovery:** `2020–2021` (fresh). **Replication:** `2022–2024` (**already spent** across prior stock research -> all 2022–2024 results are **descriptive / candidate-only**).
  - **Hard cutoff:** Strictly `date <= 2024-12-31` (`assert_max_date_le_2024`, `filter_minute_files_le_2024`). Zero interpolation of missing/halted bars.
  - **Cleaning:** Exclude B-shares, `09:30` open auction (`minute == 570`), and `14:56–15:00` closing auction/tail (`minute >= 896`). Strict half-day session boundaries: morning `09:31–11:30` (`m = 0..119`, 120 bars) and afternoon `13:01–14:55` (`m = 120..234`, 115 bars); post-event response windows never cross lunch (`11:30 → 13:01`) or overnight.
  - **Fixed annualisation (`common/report.py`):** Opening returns context table uses 242 trading days / calendar-time CAGR / actual calendar-year returns.

## 1. Motivation
DR10 showed that on continuous 5-minute bar returns, `HOT-3` and `LIMIT-3` leaders underperform `LIQ` and `EW` (and even liquidity-matched random 3-stock `PLACEBO`). However, limit-up leaders frequently sit locked at the upper limit (`涨停封板`), where their continuous bar returns are `0%`, potentially masking discrete event-driven spillover when a leader seals (`封板`), breaks seal (`炸板`), or makes a sudden `±3%` surge/drop within 5 minutes. DR10b re-tests the hypothesis as a 1-minute event study.

## 2. Causal Leader Definitions & Matched Random Controls (Strictly `<= t - 1` Close)
Reuses DR10's exact daily PIT `sw_l1` leader definitions (`MIN_SECTOR_SIZE >= 10`, non-B A-shares, strictly `<= t - 1` close):
- **`HOT-3`:** Top 3 per sector by composite rank of trailing 20d return and amount surge (`5d / 60d` mean amount).
- **`LIMIT-3`:** Top 3 per sector with consecutive limit-up streak `>= 1` (causal `decision_v2.at_limit`), tie-broken by amount.
- **`HOT3_OR_LIMIT3` (Primary Union):** Unique members of `HOT-3 ∪ LIMIT-3` in each sector-day.
- **`SPACE-BOARD`:** Single market-wide stock with the longest consecutive limit-up streak (`>= 2`), tie-broken by amount.
- **`MATCHED_RAND` (Control 1):** For each unique member of `HOT-3 ∪ LIMIT-3` in sector `g`, draw a 1-to-1 liquidity-matched random non-leader peer from the same sector (randomly chosen among the 6 closest non-leader peers by `size_proxy`, excluding `HOT-3 ∪ LIMIT-3 ∪ SPACE-BOARD`, deterministic seed `SEED_DR10B`). Track sub-matches `MATCHED_RAND_HOT3` and `MATCHED_RAND_LIMIT3`.
- **Common Non-Leader Follower Pool `F_{g,t}`:** All remaining stocks in sector `g` on day `t` excluding `HOT-3 ∪ LIMIT-3 ∪ MATCHED_RAND ∪ SPACE-BOARD` (requiring `>= 3` followers), so leader and matched-random events are evaluated on the **exact same follower pool**.

## 3. Event Definitions on 1-Minute Bars (Strictly Causal at Minute `m`)
Board limit-up price `P_lim(sym, d) = floor(reference_close * (1 + r_lim) * 100 + 0.500000001) / 100` (exact `decision_v2.at_limit` formula), where `r_lim = 0.30` (BSE), `0.20` (STAR / post-2020-08-24 ChiNext), and on Main Board / pre-2020-08-24 ChiNext `0.05` if causal prior-day `st_proxy == True` else `0.10`. Tolerance `eps = 0.0051`. Event bars strictly require `volume > 0 & amount > 0 & open > 0 & close > 0`.
- **Sealed state tracking:** Initialized at `m = 0` (`09:31`): if `open[0] >= P_lim - eps` and `close[0] >= P_lim - eps` and `high[0] <= P_lim + eps`, stock opens already sealed (`一字板`, `sealed = True`, no spurious `E1` fired). Sealed state carries cleanly across zero-volume locked bars and across lunch.
- **`E1` (Seal / 封板):** `sealed == False` and `abs(close[m] - P_lim) < eps` and `high[m] <= P_lim + eps` -> fires `E1`, sets `sealed = True` (5-min cooldown per stock).
- **`E2` (Break / 炸板):** `sealed == True` and (`low[m] < P_lim - eps` or `close[m] < P_lim - eps`) -> fires `E2` (5-min cooldown per stock); sets `sealed = False` if `close[m] < P_lim - eps`.
- **`E3` (Sharp Move ±3% in 5 min):** Within the same half-day session (`m >= 5` morning, `m >= 125` afternoon), `ret5m = log(close[m] / close[m - 5])` with both bars valid:
  - **`E3_UP`:** `ret5m >= log(1.03)` (`+3%`, 5-min cooldown).
  - **`E3_DN`:** `ret5m <= log(0.97)` (`-3%`, 5-min cooldown).

## 4. Follower Residual Response (`+1, +3, +5, +15, +30` Minutes) & Own-Lag Removal
- Compute 1-minute equal-weighted follower return `r_{F,g}(t)` across valid (`volume > 0`) stocks in `F_{g,t}` (and separately for `ex-BSE`, each follower liquidity quintile `Q1..Q5`, and equal-weighted market `r_mkt(t)`).
- **Own-lag removal (within each month, strictly within half-day sessions, ridge `1e-4`):**
  - For each sector-follower series `r_{F,g}(t)` (and `Q1..Q5` / `ex-BSE`), regress on `[1, r_mkt(t), r_mkt(t-1..t-5), r_{F,g}(t-1..t-5)]` to obtain residual `e_{F,g}(t)`. This strips both contemporaneous/lagged market moves AND sector own-lag momentum up through event minute `m`.
  - For market-wide `SPACE-BOARD` spillover, regress `r_mkt(t)` on `[1, r_mkt(t-1..t-5)]` (own market AR(1..5) removal without subtracting `r_mkt(t)` from itself) to obtain `e_mkt(t)`.
- **Cumulative post-event response (`CAR` in bps):** For horizon `h ∈ {1, 3, 5, 15, 30}` strictly within the same half-day session (`m + h <= 119` morning, `m + h <= 234` afternoon), `CAR(m, h) = 10^4 * sum_{k=1..h} e_F(m + k)` (NaN if any bar in `1..h` is missing). Also record pre-event `[-5, 0]` CAR as a diagnostic.

## 5. Three Controls & Inference
1. **Matched-Random-Member Control (`MATCHED_RAND`):** Same event types (`E1`, `E2`, `E3_UP`, `E3_DN`) on liquidity-matched non-leader peers evaluated on the exact same `F_{g,t}`.
2. **Time-of-Day Matching (`TOD_CTRL`):** For every event `(g, d, m, e)`, subtract the mean `CAR(g, d', m, h)` at the exact same sector `g` and exact same clock minute `m` across all non-event days `d'` in the same month (days with no leader event `e` in sector `g` within `±30` min of `m`).
3. **Circular-Shift Null (`CIRC_NULL`, `B = 200` replicates per month):** Randomly circularly shift each sector's monthly residual series `e_{F,g}` by `sh ∈ [235, T_m - 235]` (`>= 1` day) and re-evaluate mean `CAR` at observed event timestamps; pool across Discovery and Replication to compute `p_perm = (1 + count(|null| >= |obs|)) / (B + 1)` and directional `p_dir`.
- **Standard errors:** Day-clustered SEs (clustering all events on the same calendar day `d` into daily cluster totals/means, plus HAC6 on daily differences) so simultaneous sector events never inflate `t`-statistics.

## 6. Required Splits & Frozen Primary Decision Rule
- **Splits:**
  1. Follower liquidity quintiles `Q1` (least liquid) .. `Q5` (most liquid).
  2. First 30 minutes (`09:31–10:00`, `m ∈ 0..29`) vs Rest of Day (`10:01–14:55`, `m ∈ 30..234`).
  3. `SPACE-BOARD` events: Same-sector spillover (`e_{F,g}`) vs Market-wide spillover (`e_mkt`).
- **Frozen Primary Test:**
  - Response at **`+5 minutes`** (`CAR_+5m`, bps) to **`E2` (break)** of **`HOT-3 ∪ LIMIT-3`** leaders (and separately `HOT-3` and `LIMIT-3`) minus **`MATCHED_RAND`** `E2` response, on **Replication (`2022–2024`)**.
  - **Verdict classification (descriptive / candidate-only):**
    - `LEADER_E2_BREAK_EFFECT`: Replication `ΔCAR_+5m (Leader − MatchedRand)` is negative (stronger selloff on leader break) with day-clustered `|t| >= 2.0` (`p < 0.05`) AND Leader `E2` beats BOTH `TOD_CTRL` (`|t| >= 2.0`) and `CIRC_NULL` (`p_dir < 0.05`), with consistent sign in Discovery (`2020–2021`).
    - `NULL_OR_INDISTINGUISHABLE`: Leader `E2` does not significantly beat `MATCHED_RAND` at `+5m` (`|t| < 2.0` or wrong sign).
    - `REVERSE_OR_UNREPLICATED`: Significant in wrong direction or fails to match sign between Discovery and Replication.
