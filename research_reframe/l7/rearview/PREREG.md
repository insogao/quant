# L7 REARVIEW (I051 + Amendment v0.2a I060; E053) — Pre-Registration (`PREREG.md`)

- **Frozen date:** 2026-12-07 (before running any REARVIEW code or inspecting any REARVIEW data results).
- **Authoritative Spec:** [`L7_REARVIEW_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_REARVIEW_SYNTHESIS_v0.2.md) (incorporating [`L7_REARVIEW_REVIEW_opus.md`](file:///D:/quant/research_reframe/l7_design/reviews/L7_REARVIEW_REVIEW_opus.md) and [`L7_REARVIEW_REVIEW_gemini.md`](file:///D:/quant/research_reframe/l7_design/reviews/L7_REARVIEW_REVIEW_gemini.md)).
- **Execution Baseline:** Canonical **`EXEC_v2`** ([`research_reframe/common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)), adopted via Architect Gate Decision 2026-12-07 ([`AUDIT.md §0.4`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md)).
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## Amendment v0.2a (I060) — Recorded Verbatim Before Touching Any Data

> **REARVIEW amendment v0.2a (I060), pre-registered before any REARVIEW result.**
> Source: `D:\quant\research_reframe\zge\ZGE_INSIGHTS_v0.1.md`, section on I060.
>
> Add ONE pre-declared conjunction test. The condition is the AND of three parts:
> - **Uptrend:** EMA(EMA(C,10),10) > (MA14 + MA28 + MA57 + MA114) / 4.
> - **Volume burst in the prior 20 days:** the max daily volume over t−20..t−1 ≥ 2 × the median daily volume over the prior 60 days.
> - **The current day is a quiet pullback**, where all of the following hold:
>   - vol < previous vol;
>   - |C − O| / O < 2%;
>   - low ≤ the white line;
>   - close ≥ the yellow line.
>
> How to test it:
> - Compare the conjunction with each single condition and with each pair of conditions (7 specs in total).
> - Use the same up/down lift-ratio and net-excess metrics as the archetypes, under EXEC_v2.
> - Use the frozen thresholds above. No tuning.
> - Add all 7 specs to the honest trial count.
> - The conjunction-vs-singles comparison is descriptive unless the conjunction itself passes the §6 rules.

---

## Amendment v0.2b (I060b) — Recorded Timestamp 2026-12-07 ~20:30 (Issued Before Architect Saw Any REARVIEW Result)

> **Timeline note:** Original `PREREG.md` (v0.2 + Amendment v0.2a) was frozen prior to data work with `sha256: e22c2ec01b0223b2a3984303149cc1ee90a6253d505500706ece4004a13facad`. Amendment v0.2b below was issued by the coordinator at `2026-12-07 ~20:30` while the main REARVIEW run was still in progress and **before the architect had seen any REARVIEW result**. It was dequeued immediately after the main run ended and is appended verbatim without altering any prior section.
>
> **REARVIEW amendment v0.2b (I060b), 2026-12-07 ~20:30.**
> Source: `D:\quant\research_reframe\zge\ZGE_INSIGHTS_v0.2_addendum.md` (§4, section on I060).
>
> - **Why:** the full wiki read (`D:\quant\research_reframe\zge\ZGE_INSIGHTS_v0.2_addendum.md`) shows that v0.2a's I060 differs from Z哥's actual definitions.
> - **Frozen thresholds (exact, zero tuning):**
>   - **Uptrend (`A_b`):** `white_line > yellow_line` (`EMA(EMA(C,10),10) > (MA14 + MA28 + MA57 + MA114) / 4`) **AND** the yellow line is flat or rising (`yellow_line(t) - yellow_line(t-5) >= 0`).
>   - **Volume burst (`B_b`, prior 20 days `t-20..t-1`):** at least one *up-day* "倍量" (`adj_vol(u) >= 2 × adj_vol(u-1)` AND `adj_close(u) > adj_close(u-1)` AND `adj_vol(u) < 4 × med_vol60(u-1)`), while **excluding** any day in `t-20..t-1` with 天量 (`adj_vol(u) >= 4 × med_vol60(u-1)`) or high-volume down day (`adj_vol(u) >= 2 × adj_vol(u-1)` AND `adj_close(u) < adj_close(u-1)`).
>   - **Quiet pullback (`C_b`):** `KDJ J(t) < 13` (standard 9-day `RSV`, 3-day `SMA` `K`/`D`, `J = 3K - 2D`), volume shrunk relative to the burst day (`adj_vol(t) <= 0.5 × burst_vol(t)` where `burst_vol(t)` is the most recent valid up-day 倍量 volume in `t-20..t-1`, fallback `max(adj_vol[t-20..t-1])` when `B_b` is off), `|C - O| / O < 2%`, `low <= white_line`, and `close >= yellow_line`.
>   - **Signal-day exclusions (applied across the `I060b` family):**
>     1. No gap-up on signal day (`adj_open(t) <= adj_high(t-1)`);
>     2. No long upper shadow (`(adj_high(t) - max(adj_open(t), adj_close(t))) / adj_close(t) < 3%`);
>     3. Not over-extended (`adj_close(t) / min(adj_low[t-119..t]) - 1 < 75%`).
> - **How to test:** Run `I060b` as 1 conjunction (`ABC_b`) plus the same 3 singles (`A_b`, `B_b`, `C_b`) and 3 pairs (`AB_b`, `AC_b`, `BC_b`) = **7 specs**, on the exact same metrics, frozen thresholds, and `EXEC_v2` (+ `VWAP5` / `NearLimit50`) pipeline. Add all 7 specs to the honest trial count (`M_full = 3,409 + 7 = 3,416`; `M_evaluated = 37 + 7 = 44`). Report v0.2a and v0.2b side by side (neither selected post hoc), with Romano–Wolf adjustment over the combined 44-spec family.

---

## 0. Hard Boundaries, Data Span, & Reporting Lenses

1. **Hard Date Cap:** Strictly `date <= 2024-12-31` on ALL loads, enforced by `assert_max_date_le_2024` and unit test `test_date_cap_assertion`. Never access `D:\quant\qmt`, `>= 2025-01-01`, or `>= 2026-10-01`.
2. **Compute Budget:** CPU-only (`POLARS_MAX_THREADS=10`, `POOL=8`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
3. **Sample Split:**
   - **Discovery (`2011–2019`):** `daily_ext_2011_2019.parquet`. Because 250-day pre-window features are null in 2011, expanding training starts in `2012`, and out-of-sample discovery covers **`2013–2019`** (7 annual expanding walk-forward folds; embargo = `25` trading sessions = `H_max + 5`).
   - **Replication (`2020–2024`, candidate-level):** `common.data.load_truncated_panel` (schema `v2_no_prebse`, pre-launch NEEQ `.XBSE` dropped), concatenated seamlessly onto `2011–2019` so 250-day features and listing age carry across `2019-12-31 -> 2020-01-02`. Same frozen pipeline with annual expanding refits (`2020`, `2021`, `2022`, `2023`, `2024`) and 25-session embargo.
4. **Mandatory Reporting Lenses (every economic returns table):**
   - **Period lenses:** `Full`, `ex-BSE`, `ex-2024-09..11`, **`ex-2015`** (mandatory discovery lens), and per-year (`2013..2019`, `2020..2024`).
   - **Execution lenses:** `EXEC_v2` (baseline), **`VWAP5`** (`09:31–09:35` VWAP fill on entry & exit where available, fallback open/close), and **`NearLimit50`** (50% fill probability when open is within 1% of statutory limit).
   - **Annualisation:** `242` trading days/year (`TRADING_DAYS_PER_YEAR_CN`).
5. **Benchmarks:**
   - Price indices: `CSI300`, `CSI500`, `CSI1000` (`common.data.load_index_daily`, no dividends);
   - `EW_Universe_Net`: equal-weight daily-rebalanced eligible tradeable universe under `EXEC_v2`;
   - `Const(e_bar)`: constant-exposure EW universe matching the strategy's average exposure `e_bar` (idle cash at 0%);
   - `MicroCap_Q1_Net`: equal-weight bottom quintile by `amount20` under `EXEC_v2`;
   - **`VolMatched_Rand`**: volatility-and-liquidity-matched random portfolio — on each day `t`, draws eligible candidates matching the exact `(vol20 tercile, amount20 tercile)` cell and slot count of the strategy's picks, executed under the identical `EXEC_v2` slot/cash/exit engine (averaged over `B_rand = 50` seeded draws to eliminate Monte Carlo benchmark noise).

---

## 1. Data Fixes (Strictly Causal, Reusing `common/exec_v2.py`)

1. **Causal ST Status (`st_as_of_t`):**
   - No historical ST name-prefix table exists on disk (confirmed in IND1-A `AUDIT.md` / `P1-19`).
   - On `2011–2019`, a Main-board stock is flagged `st_proxy(t) = True` iff over the prior `60` traded sessions `[t-60, t-1]` (excluding uncapped IPO days and corporate-action split days `actual_action=True`), `>= 3` closes sit at a `±5%` statutory limit move (`|close - round(prev_close * 1.05, 2)| <= 0.01` or `|close - round(prev_close * 0.95, 2)| <= 0.01`, with `|ret_1d| >= 0.045`) AND `max(|ret_1d|) <= 0.055` over those prior 60 sessions.
   - Validate precision, recall, and F1 of `st_proxy` against the real `is_st` flag on `2020–2024` (Main board).
   - Recompute `limit_up_px` and `limit_down_px` via `common.exec_v2.statutory_limit_price` using `st_proxy` on `2011–2019` and real `is_st` on `2020–2024` (with `st_proxy` sensitivity reported on `2020–2024`).
2. **Delisting-Arrangement Days (causal exclusion):**
   - Exclude as entry days any stock already flagged ST (`st_as_of_t`) OR any seasoned stock (`obs_day_num >= 60`) that exhibited a non-split uncapped crash (`ret_1d < -0.25` on Main/pre-2020 ChiNext, `< -0.35` on STAR/ChiNext-20/BSE, `actual_action=False`) in the prior 30 traded sessions (causal delisting-arrangement detector, zero lookahead).
3. **Listing Age (`>= 60` sessions):**
   - Require `obs_day_num >= 60` for stocks with `first_obs_date > 2011-01-04` (`is_present_on_start_date == False`). Seasoned stocks trading on `2011-01-04` are not falsely excluded in Q1 2011.
4. **No Market Cap Available:**
   - Explicitly stated: `daily_ext_2011_2019` contains no market cap or share count. The size proxy throughout is `amount20` (20-day mean daily RMB turnover) plus raw `log(close)`.
5. **Halts & Stale Haircut:**
   - `EXEC_v2` default: `stale_days = 60` trading days with `-50%` haircut (`compute_stale_exit_cashflow` from `common/exec_v2.py`), plus sensitivity at `0%` and `-90%` haircut. Never interpolate halted prices.

---

## 2. Events, Eligibility, & Mirror Events

1. **Entry Eligibility (strictly causal):**
   - Signal computed at close of day `t`; entry at `E = open(t+1)` (back-adjusted `hfq` prices for multi-day returns; unadjusted prices for statutory tick/limit checks).
   - Ineligible if:
     - `open(t+1) >= limit_up_px(t+1) - 0.01` (uses only `t+1` open; EXEC_v2 `is_buy_blocked_exec_v2`);
     - `st_as_of_t == True`;
     - `< 60` sessions since listing;
     - causal delisting-arrangement flag active as of `t`;
     - suspended on `t` or suspended on `t+1`.
   - **No Top-N backfill:** an ineligible pick's slot remains in cash earning 0% until the slot frees.
2. **First-Passage Up-Event `U(H, U, D)`:**
   - `tau_U` = first traded session `s in [t+1, t+H]` (market trading days) where `adj_high(s) >= E * (1 + U)`.
   - `tau_D` = first traded session `s in [t+1, t+H]` where `adj_low(s) <= E * (1 - D)`.
   - Event occurs iff `tau_U < tau_D` strictly. Same-day tie (`tau_U == tau_D`) is strictly a **non-event** (tie share reported).
   - Grid (18 cells): `H in {5, 10, 20} x U in {10%, 15%, 25%} x D in {5%, 8%}`.
   - **Primary Cell:** **`H = 10, U = 15%, D = 5%`**.
3. **Secondary Shape Family (3 cells):**
   - `k in {3, 4, 5}` consecutive up closes starting on `t+1` (`adj_close(t+j) > adj_close(t+j-1)` for `j=1..k`) with cumulative gain `adj_close(t+k) / adj_open(t+1) - 1 >= 10%`.
4. **Mirror Down-Event `D_mirror(H, U, D)`:**
   - Symmetrically: drop of `D' = U` (`adj_low(s) <= E * (1 - U)`) strictly before rise of `U' = D` (`adj_high(s) >= E * (1 + D)`). Same-day tie = non-event.
   - Mirror shape family: `k` consecutive down closes with cumulative return `<= -10%`.
5. **Deduplication (onset-only):**
   - One event onset per stock per `H` trading sessions (first day of the run). In classifier training, cooldown continuation days `[onset+1 .. onset+H-1]` are excluded from positive labels (training only; test evaluation covers all eligible stock-days causally).

---

## 3. Statistics, Case–Control, & Archetypes

1. **Primary Statistic:** Mean net forward return of Top-N picks (`N = 20`) at the **Time-stop exit (`H = 10`, T+1-legal)** across ALL entered picks including losers, measured vs `VolMatched_Rand`, `Const(e_bar)`, `MicroCap_Q1_Net`, and `EW_Universe_Net`.
2. **Secondary Statistics:**
   - Up-lift, down-lift, and **up/down lift ratio** (`> 1.25` required for directionality);
   - Descriptive **5:1 Case–Control contrast** matched on `(day, amount20 tercile, vol20 tercile, price tercile, PIT sw_l1)` (univariate feature lifts & AUC; descriptive only);
   - **"Only winners" strawman:** archetype centroid distance fitted on events only (`p(x|Y=1)` without `p(x|Y=0)`), reporting precision vs the main multinomial model.
3. **Multinomial Classifier & Archetypes (strictly causal expanding refits):**
   - **Pre-window features (as of close `t`):** 20-, 60-, 120-, and 250-day K-line features (return paths, volatility compression, volume shrink/expand, shadows, limit counts, MA shape, white/yellow lines & KDJ-J, relative strength vs market & PIT `sw_l1`, `log(amount20)`, `log(close)`).
   - **GMM Archetypes:** Fit diagonal-covariance GMM on cross-sectionally rank-Gauss standardized pre-window features of in-fold onset events. **Freeze `K` ONCE on the first discovery training fold (`2012`) by BIC within `K in {3..8}`.** Refit GMM on each subsequent expanding fold with fixed `K`, aligning cluster IDs to the prior fold via **Hungarian matching** on Euclidean centroid distance. Report cross-fold stability: **Adjusted Rand Index (ARI)** on overlapping events and centroid L2 drift.
   - **Multinomial LGBM:** Trained on all eligible stock-days in each expanding training fold (embargo 25 sessions before test year start) over `{0 = no-event, 1..K = archetype k}`, producing calibrated `P(event ∧ archetype k | x)` (so `p(x|Y=0)` is included by construction). Score = `P(any archetype event) = 1 - P(no-event)` plus per-archetype scores `P(archetype k | x)`.
   - **Descriptive DTW Naming:** 20-point PAA + Sakoe–Chiba DTW clustering on a random sample of up to `20,000` onset events (descriptive only, for human archetype naming; never used in scoring).

---

## 4. Portfolio, Exits, Costs, & Unit Tests

1. **Portfolio Structure (overlapping `H` daily cohorts):**
   - On each signal day `t`, allocate `1/H` of capital to the `t+1` cohort, split equally across `N` slots (`1/(H*N)` per slot; `N in {10, 20, 30}`, **Primary `N = 20`**).
   - Ineligible slots stay in cash earning `0%` (no backfill, no reinvestment until slot frees). Report average exposure `e_bar` and compare vs `Const(e_bar)`.
   - For Amendment v0.2a (`I060`) binary rules, if `k <= N` stocks trigger on day `t`, each takes `1/N` of the daily cohort (`(N-k)/N` stays cash); if `k > N`, the daily cohort is divided equally across all `k` triggered stocks (zero arbitrary tie-breaking).
2. **Exit Surface (T+1-legal: NO exit on `t+1`):**
   - **Time-stop at `t+H` close (Primary):** sell at close of `t+H` (if limit-down or suspended, carry forward until first sellable day; stale haircut at `60` halted sessions).
   - **Stop-loss `SL in {-6%, -10%}` (Secondary):** checked from `t+2`; fixed at `E*(1+SL)`; if `low <= stop`, fill at `min(stop, open)` (gap-through); if open/close locked at limit-down (`is_sell_blocked_exec_v2`), hold until first sellable day.
   - **Trailing stop `6%` (Secondary):** checked from `t+2` using strictly prior-day running high `max_{s in [t+1, d-1]} adj_high(s)` (zero intraday lookahead); fill at `min(trail, open)` with limit-down lock carry.
   - **Take-profit `TP in {+12%, +20%}` (Comparison only, I020 prior):** checked from `t+2`; fill at `max(tp, open)` if `high >= tp` (blocked if one-price limit-down; note selling into limit-up is always fillable in A-shares).
3. **Costs (`common.ledger` / `EXEC_v2`):**
   - Exact `decision_v3.compute_fees` (`tick` model): 2 bp commission (min 5 RMB per leg at 1M RMB book scale), stamp duty `0.1%` before `2023-08-28` and `0.05%` from `2023-08-28`, tick spread + market impact.
4. **Unit Tests (`test_rearview.py`):**
   - Synthetic-path verification of: (1) T+1 no day-1 exit, (2) gap-through SL fill at `open`, (3) limit-down lock carry across consecutive limit-down days, (4) suspension hold & `stale_days=60` `-50%` haircut, (5) same-day `tau_U == tau_D` non-event ordering, and (6) hard date-cap assertion `> 2024-12-31` raises `ValueError`.

---

## 5. Honest Trial Count, Pre-Declared MDE80, Pass Rules, & Controls

1. **Honest Trial Count (`M`):**
   - Full Cartesian grid (`§6 item 5`):
     `M_full = 21 events × 3 N × 6 exits × (1 + K_frozen) entry_variants + 7 I060 specs`
     (where `21 = 18 first-passage + 3 shape-family`, `3 = {10, 20, 30}`, `6 = {Time-stop, SL-6, SL-10, Trail-6, TP+12, TP+20}`, `K_frozen in {3..8}` frozen on 2012 BIC prior to any OOS evaluation, plus `7` I060 specs from Amendment v0.2a).
   - Report Deflated Sharpe Ratio (Bailey & López de Prado 2014) under **both** `M_full` (binding for Pass Rule #5) and `M_evaluated` (exact number of simulated portfolio curves).
   - Report the secondary grid as a **Romano–Wolf** family-wise error adjusted surface (`B = 5,000`, stationary block `L = 20`).
2. **Pre-Declared MDE80:**
   - Computed on the `2013–2019` daily excess volatility (and HAC LRV inflation) of the benchmark-matched null portfolio BEFORE evaluating any OOS strategy returns.
   - If `MDE80_IR > 1.0`, the study is strictly labelled **descriptive-only** per §6.
3. **Six-Part Pass Rule (Primary Cell `H=10, U=15%, D=5%`, `N=20`, Time-stop exit):**
   ALL SIX must hold:
   1. Daily net excess vs `VolMatched_Rand` over `2013–2019` has HAC `t > 2.0` **and** stationary block-bootstrap `p < 0.05`.
   2. Daily net excess over `2013–2019` is also `> 0` vs `MicroCap_Q1_Net` AND vs `Const(e_bar)`.
   3. `ex-2015` lens has the same sign (`> 0`) with HAC `t > 1.5`.
   4. Up/down lift ratio `> 1.25`.
   5. Deflated Sharpe `> 0` under honest full trial count `M_full`.
   6. `2020–2024` replication has the same sign (`> 0`) with HAC `t > 1.5` in BOTH `ex-BSE` and `ex-2024-09..11` lenses.
4. **Incremental Signal Check (`2022–2024`):**
   - Report `ΔRankIC` and **orthogonal RankIC** of REARVIEW score controlling for `L1_expanding_M` (from `l7/nnopt/results/preds/L1_expanding_M.parquet`) on `2022–2024`.
5. **Three Mandatory Controls:**
   - **Within-stock time shuffle of event labels:** retrain/evaluate with per-stock temporally permuted event labels (`lift -> ~1`, `excess -> ~0`).
   - **Random entry with identical exits:** run all 6 exits on `VolMatched_Rand` entries (`excess vs random -> ~0`).
   - **"Only winners" strawman:** score by negative Mahalanobis/Euclidean distance to event-only GMM centroids (`p(x|Y=1)` only), comparing precision & net excess against the multinomial model.
