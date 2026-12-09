# Independent Quant-Methods Review: `L7_INTRAT_DESIGN_v0.1.md` (I069) & `L7_STALE_DESIGN_v0.1.md` (I068)

- **Reviewed documents:**
  - `D:\quant\research_reframe\l7_design\L7_INTRAT_DESIGN_v0.1.md` (I069 — main review)
  - `D:\quant\research_reframe\l7_design\L7_STALE_DESIGN_v0.1.md` (I068 — brief descriptive review)
- **Context audited:** `data/hist_oos/README.md`, `data/hist_oos/build_hist.py`, `data/hist_oos/checks.py`, `data/hist_oos/CHECKS.json`, `l7/nnopt/REPORT_W.md`, `l7/nnopt/PREREG.md`, `common/exec_v2.py`, `common/walkforward.py`, `common/paths.py`, `decision_v3.py`, `decision_v2.py`, `p0/p0_1_tick_cost.py`, `dataset.py`, `l7_design/L7_HISTX_SYNTHESIS_v0.2.md`.
- **Reviewer stance:** Independent, skeptical quant-methods reviewer for a small-capital A-share research project. Zero compute executed; no files modified other than this review.

---

## Executive Verdicts

| Document | Idea | Verdict | Summary |
|---|---|---|---|
| `L7_INTRAT_DESIGN_v0.1.md` | I069 | **BLOCKING** | Do not launch discovery compute under v0.1. Six blocking defects in cost arithmetic (3×–4× understated under `EXEC_v2`), timestamp/feature look-ahead, T+1/lot-size/limit-up accounting, stacked stock-day HAC pseudo-replication, over-matched placebo for Rule R, and cloud cache/schema gaps would invalidate inference or produce unusable outputs. |
| `L7_STALE_DESIGN_v0.1.md` | I068 | **MAJOR** | Descriptive-only and causally purged (`label_end_h5 < a`), so not structurally broken, but its headline `ΔIC(k)` severely confounds pure concept drift with expanding training-set growth (already proven dominant in `REPORT_W.md`), aliases calendar seasons with a quarterly sawtooth, and applies naive HAC across 2-month calendar gaps. Needs a fixed-window control and clean quarterly/monthly alignment before running. |

---

# Part I: `L7_INTRAT_DESIGN_v0.1.md` (I069) — Verdict: **BLOCKING**

## Numbered Review Items (INTRAT)

### Blocking Issues (must fix before discovery run)

#### 1. [BLOCKING] Round-trip cost is understated by 3×–4× under canonical `EXEC_v2` / `decision_v3`, breaking both the economic premise and Model M's trade threshold
- **Evidence:**
  - §0 line 16 states *"The cost hurdle per round trip is about 0.10–0.15%: stamp duty on the sell (0.1%, cut to 0.05% from 2023-08-28), commission ×2, and slippage."*
  - At a 10,000 RMB slot (`1M RMB / 100 names`) and primary fraction `f = 0.5`, each leg is **`value = 5,000 RMB`**. Under `common/exec_v2.py` -> `decision_v3.compute_fees` -> `decision_v2.fees` (lines 60–62) + `p0/p0_1_tick_cost.py` (line 35):
    1. **Commission + 5 RMB minimum ticket fee (`minimum_premium`):** `5,000 × 0.0002 = 1 RMB` + `4 RMB` minimum premium = **`5 RMB/leg` = `10.0 bp/leg` = `20.0 bp` round-trip** (at `f = 0.25`, `2,500 RMB`, it is **`40.0 bp` round-trip**; at `f = 1.0`, `10,000 RMB`, it is **`10.0 bp` round-trip**).
    2. **Stamp duty (`stamp`):** **`10.0 bp`** across 100% of 2013–2021 Discovery and 2022–2023-08-27 of Replication; `5.0 bp` only from `2023-08-28` onward (`decision_v2.py` line 61).
    3. **Tick half-spread (`spread`):** `max(5 bp, 0.5 × 0.01 / price)` = **`10.0 bp` round-trip** at `price >= 10 RMB`, rising to **`20.0 bp` round-trip** on a `5 RMB` small-cap (common in Module B).
    4. **Market impact (`impact`):** `sigma × sqrt(value / amount)` adds **`~4–10 bp` round-trip** even when using *daily* `amount`, and is **4.5×–7× understated** for a 5-minute window that carries only ~2–5% of daily turnover (see Item 7).
  - **Actual `EXEC_v2` round-trip cost at `f = 0.5` in 2013–2021 is `~44–60 bp` (0.44%–0.60%)**, not `0.10–0.15%`. Even without the 5-RMB minimum fee (`免五`), true cost is `~28–44 bp` (2.5×–3.5× the doc's claim).
  - In §2 line 70, Model M triggers when `ŷ < −(round-trip cost + 5 bp)` without pinning *which* cost formula is used. Using true `EXEC_v2` stock-specific `compute_fees` (`~45–60 bp`) will likely starve Model M of trades; using a hardcoded `12–15 bp` will bleed ~35 bp/trade.
- **Concrete fix:**
  1. Replace the `0.10–0.15%` text in §0 with the exact `EXEC_v2` component breakdown (`~44–60 bp` at `f = 0.5`, 2013–2021).
  2. Pin the primary cost engine to canonical `decision_v3.compute_fees(..., spread_mode="tick")` at exact leg notional `Q_T × P_fill` (using causal `vol20(d-1)` and `size_proxy(d-1)` — or better, `window_amount` for impact, see Item 7), preserving the `2023-08-28` stamp-duty step.
  3. Pin Model M's §2 trigger threshold explicitly to the exact causal stock-day `c_rt_est(d, s)` computed by `compute_fees` on `f × slot_value` at `P_09:59` (both legs) + `5 bp`, **not** a constant.
  4. Add two explicit §3 secondary cost-regime diagnostics: (a) **no-min-fee (`免五`) / 100k-slot** (to separate 5-RMB ticket-floor failure from true lack of intraday alpha), and (b) **constant 0.05% stamp duty** on 2013–2021 (to show live post-2023-08-28 viability without relaxing the primary pass gate).

#### 2. [BLOCKING] Multiple look-ahead and timestamp-alignment hazards in the 10:00 decision, VWAP windows, and Model M's features/training span
- **Evidence:**
  1. **Bar-end timestamp look-ahead (`10:00` bar):** `dataset.py` line 20 documents that 1-minute bar timestamps are **interval ends in Shanghai time** (e.g., `exec_v2.py` line 22 uses `09:31–09:35` for the first 5 minutes, and `dataset.py` line 28 uses `minute <= 600` for `open30`). Under interval-end labeling, bar `10:00` is the `[09:59:00, 10:00:00]` bar. Including `10:00` in the `10:00–10:04` sell VWAP (§1 line 35) either fills on the minute *before* a 10:00 decision (1-minute look-ahead) or implies the decision was actually made at `09:59:00` (using only 29 minutes). Worse, `data_quark/minute/{2011..2020}` and root `2021..2024.parquet` must be verified to share identical timestamp conventions (`09:31..15:00` vs `09:30..14:59`).
  2. **Volume-share denominator leak (§2 line 62):** *"the 30 one-minute returns and volume shares"* does not specify the denominator. If computed as `vol(m) / day_total_volume`, it leaks full-day volume through 15:00.
  3. **Full-day `eligible` leak (§2 lines 66 & 69):** In `hist_oos/build_hist.py` line 135, `eligible = (bars >= 200) & (amount > 0)` uses full-day bar count and turnover of day `d`. Filtering day-`d` market breadth/EW return or day-`d` training/evaluation rows on day-`d` `eligible` leaks mid-day halts and circuit-breaker days (e.g., 2016-01-04/07).
  4. **Unlagged prior-day features & L1 score (§2 lines 65 & 67):** *"the stock's L1 score rank"* and *"prior-day minute features (the 18 intraday filters)"* do not explicitly state `d − 1`. Day-`d` L1 scores depend on day-`d` `15:00` close features. (Also note: `dataset.py` / `nnopt/PREREG.md` line 9 has **27** intraday features = 9 classic intraday + 18 `rv_*` multi-scale filters; name the exact columns.)
  5. **Missing 2011–2012 training years & missing yearly purge (§0 line 20, §2 line 59):** §0 loads minute data only for `2013–2021` while Discovery starts in `2013-01`. Model M ("retrained yearly with an expanding window") has **zero training data for 2013** unless `2011–2012` (`data_quark/minute/{2011,2012}.parquet`) is included! Additionally, no `label_end_date < t_k` purge is specified: if a stock locks limit-up on the last trading day of year `Y`, its buyback-failure outcome uses `open(Y+1, day 1)`, leaking across the yearly refit boundary unless purged.
  6. **Closing-auction discontinuity in `14:55–15:00` VWAP (§1 line 36):** On SZ (all years) and SH (from `2018-08-20`), `14:57–15:00` is a non-continuous closing call auction (no continuous trades in `14:58–14:59`; single huge `15:00` auction print). Before `2018-08-20` on SH, `14:55–15:00` was 5 continuous minutes. Mixing 2 continuous minutes (`14:55–14:57`) with the `15:00` auction print creates an exchange/regime discontinuity and is not a continuous VWAP.
- **Concrete fix:**
  1. Audit bar timestamp bounds (`min(minute)`, `max(minute)`) on `2011..2020` and `2021..2024` during cache build (row-count/timestamp check only, zero returns). Under interval-end timestamps (`09:31..15:00`), make the decision at **`10:00:00`** using bars `<= 10:00` (all 30 bars `09:31..10:00`, plus official `09:25` open), and execute the sell at **`10:01–10:05` VWAP** (strictly after decision time).
  2. Move the primary forced-restore window to **`14:51–14:55` VWAP** (5 full continuous-trading minutes on both SH and SZ across all years 2011–2024, cleanly before the `14:57` closing-auction lock, completely eliminating the `2018-08-20` SH close regime break).
  3. Define every Model M feature denominator and lag explicitly: minute volume share = `vol(m) / sum(vol[09:31..10:00])` (plus total `vol[09:31..10:00] / vol20(d-1)` as a scalar); all daily/L1/filter/ST/board inputs strictly from `d − 1`; day-`d` market EW return/breadth computed over stocks with `eligible(d-1) == True` and `vol[09:31..10:00] > 0`.
  4. Include `2011–2012` in the minute cache so Model M trains on `2011–2012` before scoring `2013`, enforce strict `label_end_date < t_k` purge on yearly refits (dropping the final trading day of year `Y-1` or any unresolved multi-day buyback), and run a `verify_poisoned_future_invariance` check (`common/walkforward.py`) on one yearly fold.

#### 3. [BLOCKING] T+1, base-position, lot-size, corporate-action, and limit-lock accounting errors
- **Evidence:**
  1. **Module B `open(d)` exits are not excluded (§1 line 30):** *"where s is held at the open of d"* includes positions carried from `d-1` that Module B **sells at `open(d)`** (`exec_v2.py` lines 1009–1040). Those shares are already gone by `10:00`.
  2. **Illegal fractional lots & cash shortfall at 10k RMB slot (§1 line 35):** A-share buys require 100-share lots (`decision_v3._lot_round_buy`), and STAR board (`688/689`) requires **≥ 200 shares** on buys. At a 10,000 RMB slot: any stock priced `> 50 RMB` holds 100 shares (`f = 0.5` = 50 shares -> **0 tradeable lots**); a 30 RMB stock holds 300 shares (`f = 0.5` = 150 shares -> illegal); STAR stocks priced `> 25 RMB` cannot buy back `< 200` shares. Furthermore, on any **losing 正T trade** (`P_buy > P_sell`), proceeds from selling `Q_T` shares (`Q_T × P_sell − fee_sell`) do not cover the buyback (`Q_T × P_buy + fee_buy`), requiring an explicit cash buffer or reduced buyback share count when Module B is ~99% invested.
  3. **Undefined `P_ref` and ex-dividend split bug on failed buybacks (§1 lines 40 & 42):** `Gross gain = f × (P_sell − P_buy) / P_ref` never defines `P_ref` (and never adjusts `P_buy(d+1)` by `factor(d+1) / factor(d)` when a failed limit-up buyback carries across an ex-dividend/split date, which would manufacture fake +10% to +50% gains!).
  4. **Limit-up lock window & consecutive limit-up (`连板`) underestimation (§1 line 40):**
     - Checking *"locked at limit-up from 14:50"* misses stocks that seal limit-up during `14:51–14:57` (peak late-day `尾盘封板` window) and falsely penalizes stocks that unseal before restore.
     - Assuming failed buybacks **always** fill at `open(d+1)` ignores that afternoon limit-up stocks frequently open **limit-up again on `d+1`** (`一字板`), where `EXEC_v2` blocks buys! Carrying an unhedged short across 2–4 consecutive limit-ups is the main tail-risk blowup of A-share 正T.
  5. **Sell-side limit-down & zero-volume gaps (§1 line 39):** Checking only `10:00` for limit-down ignores hitting limit-down during `10:01–10:05`, omits `exec_v2.statutory_limit_price` (board/ST/IPO-age rates and adjusted `reference_close`), ignores zero-volume windows (`sum(vol) == 0` -> `VWAP = NaN`, must block trade, never forward-fill), and ignores QDC-suspended rows in `2013–2019` (`build_hist.py` line 81 notes 3,982 rows absent in QDC with phantom minute volume).
  6. **Log-growth conversion (§1 line 49):** Converting arithmetic mean bp/stock-day linearly into annual log-growth ignores variance drag `−Δ(σ²/2)` and cash-buffer / position-weight variation.
- **Concrete fix:**
  1. Define the eligible base set at `10:00` as positions with `entry_i < i` that **remain held after `open(d)` Module B exits** and are QDC-tradable (`amount(d) > 0`, `suspect_action(d) == 0`).
  2. Enforce exact integer A-share lot rounding: `Q_T = floor((f × Q_base) / 100) × 100` (with `Q_T >= 200` on STAR `688/689`; skip if `Q_T == 0`, and log `% skipped due to lot size`). Hold an explicit small T-settlement cash buffer (e.g., 2% of NAV, or deduct from sleeve cash / allow fractional buyback shortfall) and compute `Δlog-growth` directly from the **coupled daily book NAV series** (`log(1 + r_{base+T,d}) − log(1 + r_{base,d})`) with exact cash/NAV identity assertions as in `exec_v2.py`.
  3. Apply `exec_v2.statutory_limit_price` (using adjusted `reference_close(d)`):
     - **Sell block (`10:01–10:05`):** block if `sum(vol) == 0`, OR `at_limit_down(bar_low)` / `at_limit_down(bar_close)` on the window (or `10:00` close at limit-down), OR `suspect_action`.
     - **Buyback block (`14:51–14:55`):** block if `sum(vol) == 0`, OR `at_limit_up(window_low)` / `at_limit_up(14:55_close)` (conservative `EXEC_v2` queue rule).
     - **Failed buyback carry:** retry on consecutive opens `d+1, d+2, ...` through `is_buy_blocked_exec_v2` until filled (or cancelled causally if Module B schedules an exit for that open after `15:00` close of the prior day), adjusting `P_buy(d+k)` by `factor(d+k) / factor(d)`.
  4. Apply the symmetric limit-down sell-block & next-open carry rule to the §3 secondary `反T` variant.

#### 4. [BLOCKING] Cross-sectional clustering / pseudo-replication in the primary test, missing placebo threshold, and incomplete pass-rule specification
- **Evidence:**
  1. **Stacked stock-day HAC/bootstrap is statistically invalid (§3 lines 74–75):** Testing *"the mean net bp per held stock-day"* with 10-lag HAC and 20-day block bootstrap directly on the ~220,000 stacked `(d, s)` rows ignores strong contemporaneous cross-sectional correlation (`ρ ≈ 0.3–0.6`) across the ~100 held names on day `d` (especially when a morning market surge triggers 30+ simultaneous 正T sells). This inflates t-stats by ~5×–10×.
  2. **Unspecified placebo pass threshold (§3 line 81):** *"It beats a random-T placebo: 500 draws"* specifies no quantile / p-value cutoff (`> mean`? `p < 0.10`? `p < 0.05`?).
  3. **Missing MDE80 pre-test gate & geometric/MDD gate:** Unlike `L7_HISTX_SYNTHESIS_v0.2.md` §2, INTRAT has no treatment-blind MDE80 check (critical if 50-bp costs make Model M trade rarely), no `ΔMDD <= +1 pp` guard (critical given limit-up buyback-failure tail risk), and no fill-window robustness gate.
  4. **Ambiguous sub-period lens (§3 line 79):** *"post-2019 subset of discovery"* could mean `2019–2021` (3 yrs) or `2020–2021` (2 yrs). Also `ex-2015` must reset HAC/bootstrap blocks across the `2014-12 / 2016-01` seam.
- **Concrete fix:**
  1. Aggregate each trading day `d` into a **single daily portfolio scalar** — primary: paired daily book log-return increment `Δg_d = log(1 + r_{base+T,d}) − log(1 + r_{base,d})` (and co-report daily equal-weighted mean net bp across `H_d`) — giving `N ≈ 2,188` daily observations, and run Newey–West HAC (10 lags) + stationary block bootstrap (mean block 20 days, `B = 5,000`) on that **daily** series.
  2. Pin the placebo pass rule to match `HISTX v0.2` §2 Rule 2: one-sided empirical `p < 0.10` (or `< 0.05`) against the 500-draw placebo distribution on Discovery.
  3. Add a treatment-blind **MDE80** pre-test estimate (in pp/yr of book log-growth from placebo dispersion; label descriptive-only if `MDE80 > 2.5 pp/yr`), add **`ΔMDD <= +1 pp`** (`|MDD_treat| − |MDD_base| <= 0.01`), pin `post-2019` to **`2019-01-01..2021-12-31`** (post SH closing auction break), and reset HAC/bootstrap across the `ex-2015` seam.

#### 5. [BLOCKING] Fatal over-matching in the `ret_30m`-tercile placebo (destroys Rule R's test), plus broken Rule R formula and misattributed literature
- **Evidence:**
  1. **Over-matching Rule R's own signal (§3 line 81):** Rule R triggers *only* when `ret_30m > +1.0%` and `px > VWAP + 0.5%`, so nearly 100% of Rule R trades fall in the top `ret_30m` tercile. Matching the random-T placebo **per day on count AND on `ret_30m` tercile** turns the placebo itself into a **30-minute-return reversal + market-timing strategy**! That matches away both the cross-sectional `ret_30m` signal and the market-level timing component, ensuring Rule R cannot pass even if 30-minute reversal has genuine net edge.
  2. **Broken formula & internal contradiction in Rule R (§2 lines 54–55):** Line 54 defines `Signal = −ret_30m × sign(price − VWAP)` — which is **never used** in line 55, and has a **sign bug** on morning crashes (`ret_30m < 0` and `price < VWAP` gives `−(neg) × (−1) < 0`, the exact same negative sign as a morning rally!). Line 55 then refers to *"predicted rest-of-day return below the cost threshold"* even though Rule R outputs no return prediction.
  3. **Misattributed literature (§0 lines 10–12, §2 line 56):** Gao, Han, Li & Zhou (2018, JFE) documents intraday **momentum** (opposite sign!) on US SPY (first 30m predicting last 30m), not A-share reversal; Nagel (2012, QJE) studies multi-day close-to-close reversal, not `+1.0% / +0.5%` intraday thresholds.
- **Concrete fix:**
  1. Fix the **primary placebo** (Pass Rule 4) for both R and M to match **per-day attempted trade count × `vol20(d-1)` tercile** across all held stocks (running through the exact same sell-block & limit-up buyback engine). This cleanly controls for daily market intraday direction, turnover/fees, and volatility tilt without conditioning on the signal itself.
  2. Add two **diagnostic placebos** (reported in §4, not blocking Rule R): (a) `ret_30m`-tercile matched (specifically tests whether **Model M** adds skill *beyond* 30-min reversal), and (b) across-day shuffled counts (isolates market-timing vs cross-sectional selection).
  3. Delete line 54's broken formula; state Rule R cleanly as a **pre-registered heuristic overshoot-fade baseline** (honestly not literature-derived): `ret_30m > +1.0%` AND `(P_10:00 / VWAP_09:31..10:00 − 1) > +0.5%` (noting explicitly that Gao et al. 2018 is the *counter-hypothesis* of intraday continuation).

#### 6. [BLOCKING] Cloud minute-cache build is infeasible as specified, uses a wrong path for 2021, omits 2011–2012, and drops bars required by 3 of 4 secondary analyses
- **Evidence:**
  1. **Wrong path & missing training years (§0 line 20):** Per `hist_oos/build_hist.py` lines 34–35 & 58–59, `data_quark/minute/` only contains **`2011..2020.parquet`**; **`2021.parquet`** lives in the project root alongside `2022..2024.parquet`. And Model M needs `2011–2012` to train before scoring 2013.
  2. **Cloud storage/I/O infeasibility (§5 lines 103–105):** 14 years (`2011–2024`) of raw 1-minute parquets total **`~25–32 GB`**. Mirroring and streaming ~30 GB through Google Drive FUSE (`common/paths.py` `MyDrive/quant_colab/_mirror/tree`) or Kaggle `/kaggle/working` (20 GB cap) is slow, fragile, and unnecessary.
  3. **Cache schema misses 3 of 4 §3 secondaries (§5 line 103 vs §3 lines 86–89):** Caching only `09:30–10:05 + 14:50–15:00` cannot compute: (a) the **`10:30` decision** (needs bars through `10:35`), (b) the **limit-buyback variant** (needs post-sell `10:06–14:50` intraday low), or (c) the **post-10:00 high-before-low AUC** (needs `argmax(high)` and `argmin(low)` over `10:01–15:00`).
- **Concrete fix:**
  1. Build the compact per-year intraday cache **once locally** (fast SSD streaming over `data_quark/minute/{2011..2020}` + root `{2021..2024}`, zero strategy/label returns inspected, separate `<= 2021-12-31` and `2022–2024` files with hard date asserts), producing `~0.5–1.5 GB` total, and mirror **only that compact cache** to `QUANT_DATA_ROOT` for cloud LGBM training and backtesting.
  2. In that single streaming pass, extract per `(date, symbol)`:
     - `09:31..10:35` minute OHLCV/VWAP summary (covering `09:45`, `10:00`, `10:30` decisions + their 5-min and 1-min VWAP execution windows & window volumes/limit flags);
     - `14:50..15:00` minute OHLCV/VWAP summary (covering `14:51–14:55` continuous VWAP, `14:56–15:00` auction diagnostic, window volume & limit-up/down flags);
     - Post-sell continuous-session scalars (`min_low_1006_1450`, `argmax_high_after_1000`, `argmin_low_after_1000`, and strict fill-through flags for `θ ∈ {0.5%, 1.0%}`).

---

### Major Issues (should fix for credible inference)

#### 7. [MAJOR] Minute VWAP fill realism at a 10k RMB slot & intraday liquidity/impact understatement
- **Evidence:**
  1. **Single-lot indivisibility:** At `5,000 RMB/leg`, most trades are **1–5 lots** (`100–500` shares). A small-capital trader cannot slice 1–2 lots smoothly across 5 minutes to achieve a 5-minute VWAP (and splitting into 5 child orders would incur `5 × 5 RMB = 25 RMB = 50 bp` of min fees per leg!). A single order sent at `10:00:00` fills in the **first 1 minute (`10:01` bar)**, not evenly across `10:01–10:05`.
  2. **Window-volume participation on Module B small caps:** Module B holds **~26.6%** weight in bottom `amt20` decile `D1` (daily turnover often `5M–15M RMB`). A 5-minute window has only `~2–5%` of daily turnover (`100k–300k RMB`), so `5,000 RMB` is `1.5–5%` of window volume. `compute_fees`'s `sigma × sqrt(value / daily_amount)` understates intraday window impact by `sqrt(20..50) ≈ 4.5×–7×`.
- **Concrete fix:**
  1. Keep `10:01–10:05` and `14:51–14:55` 5-min VWAP as the clean anti-cherry-picking primary fill proxy, **plus** require a mandatory execution-sensitivity check at **1-min VWAP (`10:01` and `14:51`)** to catch immediate post-signal decay.
  2. In the cost engine, check window participation `value / window_amount`: block/flag trades where `window_amount < 50,000 RMB` (or `value / window_amount > 0.10`), and add a secondary **intraday-scaled impact stress** using `window_amount` (or `0.03 × daily_amount`) in `compute_fees`.

#### 8. [MAJOR] Train-on-all vs evaluate-on-held selection effect & alpha-shorting miscalibration in Model M
- **Evidence:**
  - §2 line 69 trains Model M uniformly on all ~3,500 eligible stocks but evaluates only on the ~100 held Module B names.
  - Held names are selected by `L1_expanding_M` (positive expected return `+6..+10 bp/day` + heavy micro-cap/D1 tilt + rank-buffer survivorship). If part of Module B's alpha accrues intraday (`E[y | held] > E[y | all]`), a model calibrated to the all-stock mean will systematically **under-predict `y` on held stocks**, over-triggering 正T and shorting away Module B's own alpha.
- **Concrete fix:**
  1. Report in §4: (a) unconditional mean rest-of-day return `E[y]` on **all stocks vs held stocks** (by year), and (b) Model M's **calibration error `E[y − ŷ]` and RankIC** on all stocks vs held stocks.
  2. Ensure `L1_score_rank(d-1)`, `log_amount20(d-1)`, `vol20(d-1)`, and `close_raw(d-1)` are included in Model M's features (so the tree can condition on the held-book covariates), and add a secondary sensitivity where Model M is trained on **top-30% L1-ranked stocks** (matching Module B's retention universe while keeping ~1,000 rows/day).

#### 9. [MAJOR] Secondary limit-buyback OHLC touch optimism and unenumerated Romano–Wolf family size
- **Evidence:**
  1. §3 line 88 (*"buy back at `P_sell × (1 − θ)` if touched intraday"*) allows phantom fills if `low == P_sell × (1 − θ)` (zero queue-priority penalty), and does not guard against `low` occurring *during* the `10:01–10:05` sell window before the sell finishes.
  2. §3 declares Romano–Wolf for secondaries but omits the exact hypothesis count `K` (cf. `HISTX_SYNTHESIS_v0.2.md` §3). Also `反T` (§3 line 85) holds a permanent 20% cash sleeve, which drags Module B by `~0.20 × 15% = ~300 bp/yr`—this should be explicitly decomposed into *standalone 反T PnL* vs *20% cash-sleeve opportunity cost*.
- **Concrete fix:**
  1. Require strict fill-through (`bar_low < P_sell × (1 − θ)`, strictly on bars `>= 10:06` and `<= 14:50`, not limit-up locked) for the limit-buyback variant.
  2. Enumerate every secondary arm explicitly and state total `K` before freezing `PREREG`. For `反T`, report both standalone incremental return and net-of-cash-drag book log-growth.

#### 10. [MAJOR] Pre-2019 microstructure breaks (`open` auction print, SH close, QDC suspensions) lack mandatory diagnostic splits
- **Evidence:**
  - `hist_oos/README.md` documents three pre-2020 transitions: (a) `2018-08-20` SH closing call auction introduction, (b) pre-2019 minute open (first continuous trade) vs official `09:25` auction open, and (c) `2020-01-01` switch from QDC official daily prices to minute-derived daily prices.
- **Concrete fix:**
  1. Add mandatory §4 diagnostic splits: **SH vs SZ**, **pre-2018-08-20 vs post-2018-08-20**, and **2013–2019 vs 2020–2021**.
  2. Compute the opening-gap feature causally as `log(official_open(d) / reference_close(d))` (split/dividend adjusted via `factor(d)/factor(d-1)` — NEVER raw `open(d)/close(d-1)`!).

---

### Minor Issues (INTRAT)

#### 11. [MINOR] Rule R overlooks the overnight gap
- **Evidence:** A stock gapping down `-5%` at open and bouncing `+1.1%` by 10:00 triggers Rule R as an "overshoot to fade" despite still being `-4%` on the day; conversely, a stock already at limit-up at 10:00 triggers Rule R and carries high buyback-failure risk.
- **Concrete fix:** Log the fraction of Rule R triggers that occur (a) below `reference_close(d)` and (b) within 1% of limit-up at 10:00, and optionally add a descriptive check excluding stocks already at limit-up at 10:00.

#### 12. [MINOR] Base-book warm-up alignment
- **Evidence:** `HISTX_SYNTHESIS_v0.2.md` §0.3 starts the Module B book on `2012-10-01` (~60 trading days warm-up) so `2013-01-04` has a steady-state portfolio. INTRAT doesn't mention warm-up.
- **Concrete fix:** Reuse the exact `HISTX` warmed-up Module B base book (`2012-10-01` start, scoring from `2013-01-04`) and load `panel_2011_2021` from `2011-01-04` so `st_proxy` and `ipo_age_days` are warmed up identically.

---

## Direct Answers to INTRAT §6 Questions

1. **Is the forced restore at `14:55–15:00` the right primary, versus a limit buyback?**
   - **Yes, forced time-based restore is the right primary**: it has zero tuning parameter `θ`, no bar-touch queue-fill optimism, and matches Model M's continuous regression target. **However**, change the window from `14:55–15:00` to **`14:51–14:55`** (continuous trading before the `14:57` closing call auction) so it is executable continuously on both SH and SZ across all years without straddling the `2018-08-20` SH auction break. Keep limit buyback in secondary with strict fill-through (`low < target` after `10:05`).
2. **Is the rule R's threshold choice defensible as literature-fixed?**
   - **No.** Gao et al. (2018, JFE) finds intraday *momentum* (opposite sign) on US SPY, and Nagel (2012, QJE) studies multi-day reversal—neither derives `+1.0%` 30-min return or `+0.5%` VWAP deviation thresholds. Label Rule R honestly as a **pre-registered heuristic baseline** (still free of data-snooping if frozen ex-ante), delete the broken line 54 formula, and state clearly that Gao et al. is the opposing continuation hypothesis.
3. **How should a held stock that Module B sells at the open of `d+1` be treated?**
   - **Restore it on day `d` as normal and charge the restore cost.** At `14:51–14:55` on day `d`, Module B's `open(d+1)` exit decision is **not yet known** because L1 features require day `d`'s `15:00` close and full-day intraday stats; skipping the restore would be **look-ahead bias**. The only causal exception is when day `d`'s buyback **fails due to limit-up lock** and after `15:00` close Module B schedules an `open(d+1)` exit—then at `open(d+1)` you simply sell the remaining `(1 − f)` shares instead of buying `f` and selling `1.0`. (Separately, positions Module B sells at `open(d)` are *already gone* by `10:00` and MUST be excluded from day `d`'s eligible 正T set.)
4. **Is pre-2019 minute data adequate, and should the opening auction gap use the official open?**
   - **Adequate for continuous bars (`09:31–14:55`), with three mandatory guards:** (a) **Yes**, use the official QDC daily `open(d)` (09:25 auction print) for `opening_gap = log(official_open(d) / reference_close(d))` (split/dividend adjusted!) across 2013–2019, and verify minute-open consistency on 2020–2024; (b) filter out QDC-suspended rows in 2013–2019 (`amount == 0` in `panel_2011_2021`) so phantom minute volume on suspended days never trades; and (c) report **SH vs SZ** and **2013–2018 vs 2019–2021** diagnostic splits.

---

# Part II: `L7_STALE_DESIGN_v0.1.md` (I068) — Verdict: **MAJOR**

Because STALE is descriptive-only (no pass/fail rule, no portfolio returns, no discovery spending) and uses the canonical `label_end_h5 < a` purge, its core scaffolding is sound. However, **three major methodological flaws** would distort the staleness curve and half-life interpretation if run as written.

## Numbered Review Items (STALE)

### Major Issues

#### 1. [MAJOR] `ΔIC(k) = IC_frozen(k) − IC_fresh` confounds pure model staleness with expanding training sample-size growth (and data-regime breaks)
- **Evidence:**
  - `ΔIC(k)` IS better than raw `IC_frozen(k)` for cancelling **additive market-regime level shifts** (and the 2-year calendar-window drift between `k = 1` covering `2013–2019` and `k = 24` covering `2015–2021`).
  - **HOWEVER**, because both `frozen` and `fresh` use an **expanding** window from `2011-03`, at `k = 24` months after early anchors (e.g., `a = 2013-01`, only 22 months of history), `IC_frozen` has **22 months** of training data (`~1.1M` rows) while `IC_fresh` has **46 months** (`~2.4M` rows — more than double!).
  - `l7/nnopt/REPORT_W.md` (§3, lines 134–135) already proved that sample size dominates recency for `L1`: `3m − stale_3m_12m` (equal rows, 12m stale) was **`−0.00545` (`t = −0.73`, insignificant)**, whereas `stale_3m_12m − expanding` (sample size) was **`−0.04153` (`t = −6.03`)**!
  - Thus `ΔIC_expanding(k)` will appear to "decay rapidly" on early anchors (`2013–2015`) simply because the expanding reference is climbing the learning curve—not because the frozen model went stale!
  - Separately, anchors spanning the **`2018-08-20` SH closing-auction break** or **`2020-01-01` QDC-to-minute open switch** (`hist_oos/README.md`) experience a *data-pipeline shift* that inflates `|ΔIC|` on `2017–2019` anchors independently of true alpha decay.
- **Concrete fix:**
  1. Add a **fixed-24-month rolling control (`L1_24m`)** alongside `L1_expanding`: at each anchor `a` (`2013-01..2019-10`), freeze a 24-month rolling model and compare it against a fresh quarterly 24-month rolling reference on the same days (equal training span `~24m` at every `k`). Then **`ΔIC_expanding`** measures the *practical total cost of stopping refits* (staleness + foregone data growth), while **`ΔIC_24m`** isolates **pure concept drift / staleness**! (Note: 28 rolling-24m fits add `< 20 min` CPU.)
  2. In §2 item 3 (Regime check), report splits not only `< 2016` vs `>= 2016` (and note 2013–2015 is also the steep sample-size ramp!), but also **pre-break anchors (`2013–2016`) vs break-crossing anchors (`2017–2019`, crossing `2018-08-20` / `2020-01-01`)**.

#### 2. [MAJOR] Quarterly anchors bucketed into monthly `k = 1..24` create 3-month seasonal aliasing, a step-function age gap against the quarterly reference, and broken HAC contiguity
- **Evidence:**
  1. **Seasonal aliasing & sawtooth age gap:** With 28 **quarterly** anchors (`Jan, Apr, Jul, Oct`), monthly bucket `k = 1, 4, 7, ...` ONLY ever observes `Jan/Apr/Jul/Oct`; `k = 2, 5, 8, ...` ONLY observes `Feb/May/Aug/Nov` (CNY / earnings); `k = 3, 6, 9, ...` ONLY observes `Mar/Jun/Sep/Dec` (quarter-end). Worse, against a **quarterly-refit** fresh reference (`§1 line 25`), the true staleness gap `age(frozen) − age(fresh)` is a **step function**: `0` for `k = 1..3` (so `ΔIC(1..3) ≡ 0`, HAC `t = 0/0` undefined!), `3m` for `k = 4..6`, `6m` for `k = 7..9`, ..., `21m` for `k = 22..24`.
  2. **Broken HAC on discontinuous days:** Within any single monthly bucket `k`, the daily `ΔIC` series consists of isolated 1-month islands separated by **2-month gaps** (`Jan 31` directly followed by `Apr 1`). Standard HAC across that stitched series misaligns lag covariances across 2-month jumps; meanwhile, fitting a decay curve across `k = 1..24` ignores that every calendar day appears in **8 different `k` buckets** simultaneously.
- **Concrete fix:**
  1. Make **quarterly buckets `q = 0, 1, ..., 7`** (quarters since freeze, `3q` months stale) the **primary** staleness curve and HAC-`t` unit: every `q` covers all 12 calendar months with zero seasonal aliasing, exact constant age gap `3q` months against the quarterly reference, and **contiguous calendar days** (so Newey–West HAC with `lags = 10` is valid!). Use `q = 0` as the exact-equality sanity check (`max |ΔIC(0)| == 0`).
  2. Compute the decay-slope CI (across `q = 1..7`) using a **calendar-day stationary block bootstrap** (resampling trading-day blocks across all `q` simultaneously) so overlapping-day correlations across `q` are preserved. (Keep monthly `k = 1..24` only as a descriptive plot, or refit a monthly reference if monthly resolution is truly needed.)

#### 3. [MAJOR] Reference-cadence naming mismatch (`L1_expanding_M_hist.parquet` vs "quarterly-refit") and unpinned anchor/training parity details
- **Evidence:**
  - §1 line 25 cites `preds/L1_expanding_M_hist.parquet` (the `_M` suffix denotes *monthly* in `REPORT_W.md`) yet describes it as *"quarterly-refit hist predictions"*. If `L1_expanding_M_hist.parquet` is actually monthly-refit, the §1 line 32 equality assertion (*"first-quarter models are identical to the hist_oos quarterly refits"*) will **fail in months 2 and 3**!
  - §1 line 21–22 specifies `2013-01`..`2019-10` and `fc_start = 2011-03` without pinning exact trading-day anchors (`build_refit_schedule(..., step="quarterly")`), exact `fc_start` date (`2011-03-01`?), training target (`y_rank5`, not raw `hold_resid5`), `n_estimators = 100`, or `min_child_samples = max(200, round(0.001 * rows))`.
- **Concrete fix:**
  1. Inspect the actual refit cadence and metadata of `preds/L1_expanding_M_hist.parquet` before coding; match its exact `build_refit_schedule`, `fc_start`, target (`y_rank5`), and `L1` hyperparameters, and assert bit-equality (`max |pred_diff| < 1e-6`) on `q = 0` for **at least two anchors** (one early, one late) before scoring `q = 1..7`.
  2. Ensure paired `IC_frozen` and `IC_fresh` on each day `d` are evaluated on the exact same row intersection (`eligible == True & isfinite(hold_resid5)`), noting the last 6 trading days of 2021 have `NaN` labels under the `2021-12-31` hard cap.

---

### Minor Issues (STALE)

#### 4. [MINOR] Exponential half-life fit is fragile when true decay is near zero
- **Evidence:** `REPORT_W.md` §4.1 showed a tiny age-decay slope (`−0.000219 IC/week ≈ −0.011/yr`). Fitting an exponential decay curve to small, noisy `ΔIC` values often fails to converge or yields absurd/negative half-lives.
- **Concrete fix:** Lead with a **linear decay rate** (`ΔIC` per quarter and per year, with calendar-day block-bootstrap 95% CI) and empirical crossing quarters for `−0.01` / `−0.02` (reporting `> 21m` if never crossed); fit an exponential only if `ΔIC` is monotonically negative with `t < −2`.

#### 5. [MINOR] Optional SHAP drift (§2 item 4) confounds covariate shift with model drift
- **Evidence:** Comparing SHAP of a *frozen* model at `a` vs `a + 12m` only measures input feature distribution shift (`X_a` vs `X_{a+12m}`), because the tree weights haven't changed!
- **Concrete fix:** Compute SHAP importance of the **frozen anchor model `f_a`** vs the **fresh model `f_{a+12m}`** evaluated on the **same covariate slice `X_{a+12m}`** to measure true learned-weight drift.
