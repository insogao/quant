# Independent Review: L7 REARVIEW Design v0.1 (`I051`)

- **Reviewed file:** `D:\quant\research_reframe\l7_design\L7_REARVIEW_DESIGN_v0.1.md`
- **Context audited:** `README.md`, `research_reframe/common/README.md`, `research_reframe/common/data.py`, `research_reframe/common/config.py`, `research_reframe/data/ext_build/cleaning.py`, `research_reframe/data/DAILY_EXT_REPORT.md`, `research_reframe/data/daily_ext_2011_2019.parquet`, `research_reframe/data/panel.parquet`, `ideas/ideas.csv` (`I020`, `I025`, `I051`), `L7_IND1_SYNTHESIS_v0.2.md`.
- **Reviewer:** Gemini (independent quant reviewer)
- **Date:** 2026-12-07

## Verdict: **Blocking**

The core research instinct (replacing "winners-only" pattern mining with a case–control contrast and out-of-sample walk-forward validation on untouched 2011–2019 data) is sound. However, v0.1 contains **8 blocking defects** across A-share T+1/limit-fill look-ahead, nonexistent or 100%-NULL columns in `daily_ext_2011_2019.parquet`, severe volatility confounding, an internal contradiction where Section 3 reverts to "winners-only" scoring, unidentifiable cross-fold archetypes, unspecified portfolio/cash accounting, miscalibrated pass gates, and an OOM/multi-week DTW workload on the 16-core / 31 GB laptop. Do not execute until all blocking items are resolved in v0.2.

---

## Blocking Items

### B1. A-Share T+1 Violations, Intraday Limit-Up Look-Ahead, and Ill-Defined Barrier/Fill Mechanics
1. **T+1 violation on day `t+1`:** Under A-share T+1 rules, a position bought at `open(t+1)` **cannot be sold on day `t+1`**. Evaluating TP, SL, or trailing stops on `t+1` (Section 4) — or counting a `t+1` intraday spike to `+U` as an achievable profit event (Section 1) — is impossible live and systematically truncates day-1 adverse gaps while crediting uncapturable intraday spikes.
2. **Intraday look-ahead in `one-price limit-up` exclusion (Section 1):** Knowing that `t+1` is a *one-price* limit-up (`O = H = L = C = limit_up`) requires the **entire day `t+1` close**. In `daily_ext_2011_2019.parquet`, there are `22,215` opens at limit-up vs `18,569` one-price limit-ups (`3,646` broken limit-up opens / 炸板). Dropping only one-price limit-ups uses future `t+1` close to exclude winners while keeping broken limit-up opens (mostly losers) — or, in backtest selection, silently backfills Top-N using `t+1` auction outcomes.
3. **Path ambiguity, non-first-passage event label, and unadjusted OHLC:**
   - *"Max high over `[t+1, t+H]`, low before that maximum > `E(1-D)`"* is **not** first-passage (`tau_U < tau_D`): a stock that hits `+16%` on `t+2`, dips `-6%` on `t+5`, and hits `+20%` on `t+8` is wrongly labeled a non-event. Moreover, when `high(s) >= E(1+U)` and `low(s) <= E(1-D)` occur on the **same day `s`**, daily OHLC cannot order them.
   - Section 1/4 references raw `open`/`high`/`low` without specifying adjusted OHLC (`* adj_factor` / `* factor`). `daily_ext_2011_2019` has `18,514` contiguous corporate actions (`4,660` with `>=15%` price drops) that would falsely trigger SL or destroy events if unadjusted.
   - Section 4 specifies neither **gap-through SL fills** (`open(s) < E(1-SL)` must fill at `open(s)`, not `E(1-SL)`), nor **intraday limit-down lockups**, nor **suspensions crossing `[t+1, t+H]`** (2015 averaged 14.3% daily suspensions, peaking at 51.9% on 2015-07-09).

**Concrete Fix:**
- Compute all barriers and exits on **split/dividend-adjusted OHLC** (`adj_open`, `adj_high`, `adj_low`, `adj_close`).
- Define the event via **strict first-passage with T+1**: entry `E = adj_open(t+1)`; `tau_U = min{s in [t+2..t+H]: adj_high(s) >= E*(1+U)}` (or explicitly separate `t+1` close-only vs `[t+2..t+H]` tradable exit) and `tau_D = min{s in [t+1..t+H]: adj_low(s) <= E*(1-D)}`. Require `tau_U` finite and strictly `tau_U < tau_D` (same-day `tau_U == tau_D` conservatively counts as SL-first / non-event).
- Replace the `one-price limit-up` exclusion with the **causal open-auction rule**: block buys whenever `open(t+1) >= limit_up_px(t+1) - tol` (or suspended on `t+1`). In the portfolio ledger, rank strictly on day `t` information; unfillable Top-N orders at `t+1` open **do not backfill** from rank `N+1` (they stay cash or are explicitly audited against a backfill variant).
- Enforce **T+1 on all exits**: TP/SL/trailing stops are active only for `s >= t+2`. On any exit day `s >= t+2`: (a) if suspended or `open(s) <= limit_down_px(s) + tol` with `open(s) == high(s)` (one-price limit-down), hold; (b) if `open(s)` gaps through SL/trailing, fill at `adj_open(s)` (not the trigger price); (c) if intraday `adj_low(s)` breaches SL and closes locked at limit-down (`is_limit_down`), either defer exit to next tradable open or run a sensitivity check; (d) audit daily-OHLC TP/SL fills against **1-minute bars** in the 2020–2024 replication.

---

### B2. Missing / 100%-NULL Columns, 2011 Warm-Up Censoring, and Unaudited Survivorship in `daily_ext_2011_2019`
Direct inspection of `daily_ext_2011_2019.parquet` (`6,230,563` rows, `3,799` symbols) and `panel.parquet` reveals four schema/data breaks against v0.1:
1. **`is_st` is 100% NULL** (`6,230,563 / 6,230,563` rows; confirmed in `DAILY_EXT_REPORT.md` §6.1). Thus Section 1's ST exclusion does nothing on 2011–2019, and Main-board ST ±5% limits are unflagged (`1,174` +5% and `2,093` -5% one-tick lock-ups missed).
2. **No market-cap (`size`) or `turnover` columns exist** in either `daily_ext_2011_2019.parquet` or `panel.parquet`. In `panel.parquet`, `size_proxy` **is** 20-day mean RMB `amount`, and `size_group` **is** `amount20` tercile. Therefore Section 2's *"same size tercile, same amount20 tercile"* matches on the same variable twice, and *"turnover percentile"* cannot be computed.
3. **2011 IPO-age & 250-day feature censoring:** Applying `obs_day_num < 60` drops `115,921` stock-days in Q1 2011 (`26.2%` of 2011) for seasoned pre-2011 stocks (`is_present_on_start_date == True`). Meanwhile, 250-day high/low distance is 100% NULL for all of 2011 (`DAILY_EXT_REPORT.md` §6.3), leaving Fold 1 (predicting 2013) with effectively **1 year** (2012) of complete features.
4. **Survivorship & IND1-A gate:** While `daily_ext_2011_2019` includes `39` pre-2020 delistings (`1.03%`) and `217` pre-2025 delistings (`5.71%`), `DAILY_EXT_REPORT.md` §6.2 notes there is **no external listing/delisting master table** verifying completeness of 2011–2019 delistings (especially pre-2015 delistings/mergers) and `stale_days=None` freezes delisted holdings at 0% loss. `ideas.csv` row `I051` explicitly schedules REARVIEW **after `IND1-A` (`I047`)**, which v0.1 omits.

**Concrete Fix:**
- **Gate REARVIEW execution on IND1-A (`I047`) completion** and inherit its delisting roster audit and `stale_days=60` haircut (`{0%, -50%, -90%}`) sensitivity in the trading ledger.
- Compute the causal `st_proxy` from `l7/diag/data_loader.py` (lines 140–170, strictly `<= t-1`) on `daily_ext_2011_2019` to exclude proxy-ST names and recompute 5% ST limit flags; disclose residual day-1 ST lag.
- Remove nonexistent market-cap `size tercile` and share `turnover percentile` from v0.2 (or source a verified PIT float-cap table first). Replace `turnover percentile` with causal self-normalized `amount / median(amount, 60d)` and cross-sectional `amount20` rank.
- Apply the `<60 trading days` IPO filter **only** when `is_present_on_start_date == False` (`first_obs_date > 2011-01-04`). Either drop 250d features (keep max lookback 60d/120d so 2011 H2 is usable) or designate 2011 strictly as warm-up and start expanding training in 2012 (OOS 2014–2019, 6 years).

---

### B3. Volatility Confounding, Overlapping Events, Forward Control Leakage, and Stratum Sparsity
1. **Volatility (`vol20`) dominates fixed-barrier events:** With fixed `U = 15%, D = 5%`, even a zero-drift random walk with `vol20 = 5%/day` hits `+15%` before `-5%` ~100×–1000× more often than a `vol20 = 1%/day` stock, while suffering negative log-growth drag (`-0.5 * sigma^2`). Matching on `(day, sw_l1, amount20)` does **not** control for `vol20`. Given `I025`/`E019`/`DR7` (A-share alpha is 2/3 loser-avoidance; right-tail lottery chasing fails), an un-controlled fixed-barrier classifier will trivially rediscover high-volatility / recent-limit-up lottery stocks — achieving huge event-rate lift (`>1.5×`) with **negative** excess log-growth.
2. **Overlapping multi-day events:** A single 10-day rally triggers the event label on 5–8 consecutive days. Without onset deduplication, most "event" rows are already mid-rally (contaminating "pre-move accumulation" archetypes with momentum/chasing) and severely inflating apparent sample size and AUC/logit t-stats.
3. **Ambiguous/leaking control exclusion:** *"no event in the same cell window"* is ambiguous. If interpreted as excluding controls that initiate an event during `[t+1, t+H]`, it leaks future outcomes `[t+1, t+2H]` into control selection and artificially inflates `P(event | x)`.
4. **Stratum sparsity in 5:1 exact matching:** Even on `(date, sw_l1, amount20_tercile)` alone (without a separate `size` tercile), `5.1%` of strata in `daily_ext_2011_2019` have `<6` stocks total (10th percentile = `9`), before removing events and exclusions. On rally days, many events will fail to find 5 controls, silently dropping small industries and high-breadth days.

**Concrete Fix:**
- Match controls on **`(date, sw_l1, amount20_tercile, vol20_tercile)`** using **nearest-neighbor / propensity / caliper matching within `(date, sw_l1)`** (falling back to `(date, amount20_tercile, vol20_tercile)` if `<5` controls exist, and logging exact match rate and fallback share), rather than dropping unmatched events. Alternatively/additionally, test a **volatility-scaled barrier** (`U = k_U * vol20 * sqrt(H)`, `D = k_D * vol20 * sqrt(H)`) as a secondary family, and add a **`rank by vol20` baseline** as a mandatory comparator.
- Define controls strictly as `Y_{i,t} = 0` (non-event at `t`, same causal `<= t` eligibility; never filter controls on future `s > t` events).
- **Deduplicate event onsets** for archetype discovery and case–control estimation: mark an event at `t` as an *onset* only if stock `i` had no event in `[t-H, t-1]` (or report both raw and onset-deduplicated sets; cluster primarily on onsets). Cluster all inference (logit/GBDT/precision) by `date` (and stock/block HAC).

---

### B4. Section 3 Centroid-Distance Scoring Reintroduces the "Only Winners" Base-Rate Trap
Section 3 clusters **only events** (`p(x | Y=1)`), then scores every stock-day by distance to each event centroid. Distance to an event cluster centroid ranks by `p(x | Y=1)`, **ignoring the background density `p(x | Y=0)`**. A centroid sitting in a dense region of non-events can have tiny distance for thousands of non-events and lift `<= 1.0`. Worse, Section 5 proposes an *"Only winners" strawman: archetypes fit on events without controls* — yet Section 3's primary centroid-distance indicator **already is** an events-only model!

**Concrete Fix:**
- Fit a matched background density `p(x | Y=0)` (e.g., GMM with the same covariance structure on matched controls or non-events inside each training fold) alongside the event mixture `sum_k pi_k p(x | k, Y=1)`.
- Define each archetype's forward score as the **Bayes log-likelihood ratio (contrastive score)**:
  `s_k(x) = log p(x | cluster k, Y=1) - log p(x | Y=0)`
  (or posterior `P(Y=1, Z=k | x)` calibrated strictly inside the training fold).
- Keep raw Euclidean distance to event centroids strictly as the Section 5 **"Only winners" strawman** to demonstrate the exact precision gain from contrastive scoring.

---

### B5. Unstable Cross-Fold Archetypes (`k` Drift, Label Switching) and Unspecified Trading Signal
Section 3 chooses `k in {3..8}` by BIC **separately inside every expanding training fold**, labels archetypes descriptively, and Section 4 says *"buy the top-N by archetype score"*.
1. If Fold 1 selects `k=3`, Fold 2 `k=5`, and Fold 3 `k=7`, archetypes have **no stable identity across years**. Neither *"stable in >= 5/7 years"* (Section 5) nor descriptive labels are well-defined without post-hoc human matching (which introduces look-ahead).
2. Section 4 never specifies **which** of the `k` archetypes is traded (or how the `k` scores are combined into a single Top-N ranking). Selecting the best-performing archetype across 2013–2019 is `k`-fold post-hoc selection bias.
3. No feature scaling/winsorization is specified for k-means/GMM; raw ratios (volume expand ratio, post-halt returns) will cause k-means/GMM to collapse onto extreme outliers.

**Concrete Fix:**
- Preprocess all clustering features causally per day `t` via **cross-sectional rank-Gauss (or winsorized z-score at ±3σ)** so scale and regime drift (2015 vs 2017) do not dominate Euclidean/GMM geometry.
- **Freeze `k`** (e.g., choose `k` once on the initial training window, or fix `k = 4` aligned to the 4 user-hypothesized tactics, reporting `k ∈ {3..6}` as sensitivity only). Across subsequent expanding folds, initialize GMM/k-means from the prior fold's centroids and align cluster IDs via **Hungarian minimum-distance matching**; report cross-fold Adjusted Rand Index (ARI) and centroid cosine similarity (require `ARI >= 0.5` as an archetype-stability diagnostic).
- Define **one pre-declared scalar archetype trading score** inside each training fold: either (a) `max_k s_k(x)` weighted by training-fold precision lift, or (b) the mixture log-odds `log(sum_k pi_k p(x | k, Y=1)) - log p(x | Y=0)`, or (c) selecting the top-1 archetype strictly inside the training fold (nested OOS). Declare **one** as the primary archetype entry variant.

---

### B6. Unspecified Portfolio Accounting, Exit-Surface Overfitting, and Ignored `I020`/`E014` Prior
1. **Portfolio mechanics are missing (Section 4):** Buying equal-weight Top-N (`N ∈ {10,20,30}`) at `t+1` open while holding positions for variable `5–20` days with early TP/SL exits is **under-specified**. Does the book run `H` overlapping daily sleeves (`1/H` capital each), or a single slot-capped book? When TP/SL exits early on day `t+3`, does freed cash **sit idle** (lowering average exposure `e_bar` and artificially shrinking MDD in bear years like 2018!) or **reinvest at `t+4` open**? Can the same stock be bought on consecutive days?
2. **Primary entry variant is NOT declared:** Section 5 evaluates *"Pass (primary cell, primary entry variant)"*, yet Section 4 declares neither which signal (archetype vs case–control classifier) nor which `N ∈ {10, 20, 30}` is primary.
3. **Undefined neighborhood penalty & ignored `I020`/`E014` prior:**
   - *"Median of its neighbours"* is undefined on a 4D surface with non-metric `none` levels (`TP ∈ {8%, 12%, 20%, none}`, `SL ∈ {-4%, -6%, -10%, none}`, `Trailing ∈ {none, 6%}`).
   - `ideas.csv` row `I020` (`E014`) already proved across 768 parameter sets that intraday TP limit-orders on A-share selection models underperformed holding to maturity by **-3.7 to -56 pp/yr** (monotonically better as `TP -> none`). Searching 96 exit cells × 6+ entry variants (`>=576` cells, or `12,096` if crossed with the 21 event cells) without isolating the **pure time-stop baseline (`TP=none, SL=none, Trailing=none`)** risks overfitting noise on 2011–2012 training folds.

**Concrete Fix:**
- Pre-declare **one primary entry variant** now (e.g., case–control calibrated classifier probability, `N = 20`, with archetype density-ratio score as co-primary in a `Holm m = 2` family).
- Specify exact portfolio accounting: e.g., **`H` equal-capital rolling sleeves** (matching `decision_v3` `structure="sleeves"`, one sleeve launched per day, each holding `N` equal-weight names; early TP/SL proceeds stay in cash until the sleeve's `H`-day maturity — **OR** a single `M = N`-slot cash-reinvesting book with max 1× position per symbol and explicit tie-breaking). Report **average cash exposure `e_bar`**, and benchmark every TP/SL cell against a **constant-exposure matched benchmark `Const(e_bar)`** (per `I013`/`DR9`).
- Make **`TP=none, SL=none, Trailing=none` (pure time-stop at `H`)** the explicit **exit baseline**; evaluate whether TP/SL adds net log-growth / Calmar over pure time-stop.
- Order the grid explicitly (`TP: 8% < 12% < 20% < ∞`, `SL: -4% > -6% > -10% > -∞`) and define neighborhood as `L1 distance <= 1` on `(TP_idx, SL_idx, H_idx)` within the same `Trailing` slice (dropping `Trailing` to sensitivity or treating it as `L1 <= 1` boolean neighbor). Run `common.stats.fwer_max_stat_pvalues` (Romano–Wolf stationary bootstrap) over **all** `M` evaluated `(entry × exit)` cells (stating exact `M`).

---

### B7. Underpowered and Confounded Pass Rules (No Significance Gate, Small-Cap Tilt Blind Spot)
1. **Pass thresholds are below statistical significance:**
   - Discovery OOS is `2013–2019` (`7` years; or `6` years if 2011 is warm-up). Annualized `IR > 0.5` over 7 years corresponds to `t ≈ 0.5 * sqrt(7) ≈ 1.32` (`p ≈ 0.19` two-sided — even lower with HAC lags for `H=10`!).
   - Replication `IR > 0.3` on `2020–2024` (`4.75` years ex-`2024-09..11`) corresponds to `t ≈ 0.65` (indistinguishable from zero).
2. **2013–2016 microcap & 2015 volatility regime dominance:** Beating the `EW-universe` benchmark on `2013–2019` with Top-10/20/30 is easily achieved purely via small/microcap (`sg0`) or high-beta tilt during the 2013–2016 small-cap boom (and 2015 alone accounts for >3× normal limit-up activity).
3. **Missing expected-return check on lift:** Passing *"Archetype lift > 1.5× base rate"* does **not** guarantee positive expected return or log-growth (a 1.5× lift on a volatile tail can still have negative mean return after costs).

**Concrete Fix:**
- Upgrade Discovery Pass rules (on the single pre-declared primary cell & primary entry variant, `2013–2019` or `2014–2019`):
  1. Excess log-growth `> 0` vs **both** `EW-universe` (same eligibility, `t+1` open, same costs, exposure-matched `Const(e_bar)`) **and** the `sg0` microcap proxy (and `rank by vol20` baseline), with **HAC `t > 2.0`** (lag `max(H, 6)`) and **stationary-bootstrap `p < 0.05`** (and Romano–Wolf `p_RW < 0.05` across the declared grid if claiming exit-surface alpha).
  2. **Sub-period & yearly stability:** positive excess log-growth in **both** `2013–2016` and `2017–2019`, and in `>= 5/7` years (or `>= 4/6` if starting 2014).
  3. **Precision lift with economic value:** vol-matched lift `> 1.3×` (or raw lift `> 1.5×` **above** the `vol20`-only baseline) **and** positive mean excess forward return vs matched controls in `>= 5/7` years.
- Upgrade Replication Pass (`2020–2024`, descriptive/candidate-only): same sign of excess log-growth vs `EW` and `sg0`, with **HAC `t > 2.0`** (not just `IR > 0.3`) in **both** `ex-BSE` and `ex-2024-09..11` lenses, plus positive orthogonal IC (`t > 2.0`) vs `L1_expanding_M` on `2022–2024` (where `L1` predictions exist).

---

### B8. DTW Clustering & Full-Panel Scoring Is Computationally Infeasible on a 16-Core / 31 GB Laptop
At a plausible 3–8% event rate on `5.87M` tradable rows (`2011–2019`), there are **`175k–470k` event rows** (and `~11.6M` total stock-days across `2011–2024`).
- A pairwise DTW matrix on `200k` 60-day bivariate series requires `~2×10^10` DTW evaluations and **~320 GB RAM** (instant OOM on 31 GB RAM / 12 GiB `MAX_TREE_RSS_GIB` cap).
- Even DBA k-means (`k ∈ {3..8}` × 12 expanding folds) plus DTW distance scoring of all `11.6M` stock-days against `k` centroids requires `~2.5×10^11` dynamic-programming cell updates — blowing past the "About 1 day" budget by an order of magnitude.

**Concrete Fix:**
- **Drop DTW from full-panel walk-forward scoring.** Use standardized fixed-length multi-scale shape vectors (e.g., 5/10/20/60d returns, normalized OHLC/volume profile bins, PCA components) in Euclidean/GMM space for full-panel clustering and scoring.
- If DTW is retained as a descriptive "second view", restrict it strictly to a **diagnostic on `<= 3,000` stratified deduplicated event onsets** in the primary cell using **Sakoe–Chiba banded DTW (`window <= 5`)** via Numba/C, never full-panel scoring.
- Pre-compile the portfolio/exit simulator in vectorized NumPy/Numba with `common.config.apply_cpu_env_defaults()` (`POLARS_MAX_THREADS=12`, `LGBM_N_JOBS=12`, `POOL_WORKERS=8` via `recommended_pool_workers()`, `OPENBLAS_NUM_THREADS=1`) and enforce `common.resources.enforce_tree_limit()` (12 GiB) and `check_memory_headroom()` (`>= 6 GiB` free).

---

## Non-Blocking Items

### NB1. Controls Strengthening (Section 5)
- **Control 1 (Time-shuffled events within stock)** breaks market-wide rally clustering (e.g., 2015) and can falsely pass a market-timing/vol-regime signal. **Fix:** Add a **within-day cross-sectional permutation** (shuffle signal within `(date, sw_l1, amount20_tercile)` — reusing `common.ledger`'s Null B logic) to test true stock-selection lift.
- **Control 3 (Random-entry same-exit)** must be matched on **`(date, amount20_tercile, vol20_tercile)`** and matched average exposure `e_bar`, otherwise random stocks have much lower vol and different TP/SL trigger rates.
- **Add Control 4 (`Same-entry, pure time-stop TP=none/SL=none`)** and **Control 5 (`Top-N by vol20` with identical exits)**.

### NB2. Pre-Window Suspension / Resumption Contamination (2014–2018)
Suspension shares were `8.0%` (2014), `14.3%` (2015), `8.9%` (2016), `7.0%` (2017), and `4.6%` (2018). A stock halted for 3 months for M&A restructuring that resumes with 5 consecutive limit-ups is not a "pre-move K-line accumulation pattern".
**Fix:** Require `<= 2` suspended days in the prior 20 calendar trading days (and `not is_resumption_day` on day `t`, `not suspect_action_v2`), and specify clearly that 20/60d rolling K-line windows operate on **last K tradable bars** (never forward-filled across halts).

### NB3. Shenwan L1 Taxonomy Breaks (`2014-02-21` and `2021-07-30`)
Per `DAILY_EXT_REPORT.md` §4, `sw_l1` changes from `23 -> 28` codes on `2014-02-21` and `28 -> 31` on `2021-07-30`.
**Fix:** Never pass raw `sw_l1` category IDs into a cross-year model (GBDT/logit/GMM); use `sw_l1` strictly for **within-day** case–control matching and **within-day** industry-relative return features.

### NB4. 2019 → 2020 Data Seam & `research_reframe.common` Reuse
While `adj_factor` (`daily_ext_2011_2019`) and `factor` (`panel.parquet`) match to `1e-6` across `2019-12-31 -> 2020-01-02`, the two files have different schemas (`Float64` vs `Float32`, explicit suspended rows vs zero-volume placeholders, `suspect_action_v2` vs `suspect_action`, and raw `panel.parquet` includes pre-launch BSE rows before `2021-11-15`).
**Fix:** Unify 2011–2019 and 2020–2024 through `common/data.py` + `clean_raw_daily_frame` + `expand_suspensions` with a 250-day carry buffer across `2019-12-31 -> 2020-01-02`, assert `assert_max_date_le_2024` on every loaded frame, and import `stats`, `report`, `logging`, `resources`, and `config` from `research_reframe.common` (Rule #1: import, don't rewrite). Note also that stamp-duty cut date must be locked to **`2023-08-28`** (0.10% sell before, 0.05% sell on/after).

### NB5. Secondary Shape Family ("k Consecutive Up Days") & Purge Window
- *"k consecutive up days with cumulative gain >= 10%"*: clarify whether "up day" means `adj_close(s) > adj_close(s-1)` (close-to-close) or `close(s) > open(s)` (positive candle), and whether the `k` days start at `t+1` (entry `open(t+1)` -> `close(t+k)`), with the same T+1 and no-suspension rules.
- Purge/embargo `H + 5` is adequate for `H <= 20` on the primary family, **except** if any held position extends past `H` due to a limit-down lock or suspension, in which case purge must cover `max_realized_hold + 5` (or hard-cap training label horizon at `H`).

### NB6. Protocol Verbatim Disclosures & Lens Boundaries
- Include the exact mandatory 2022–2024 visibility sentence from `README.md` verbatim in v0.2 and every report:
  > *"2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions."*
- Explicitly note that `ex-BSE` applies only from `2021-11-15` onward (2011–2019 has zero BSE rows), `ex-2024-09..11` applies to 2020–2024 replication (using `report.purge_label_window_dates`), and `L1_expanding_M` orthogonal IC applies only to `2022–2024`.

---

## Direct Answers to the 5 Reviewer Questions

1. **"Low before the max" & entry look-ahead:** Not well-specified and contains look-ahead. Replace with T+1-compliant first-passage (`tau_U < tau_D` on adjusted OHLC, same-day conservatively SL-first), and replace `one-price limit-up` with causal `open(t+1) >= limit_up_px(t+1)` without Top-N backfilling (B1).
2. **5:1 matching vs propensity matching:** Exact 5:1 on `day × size × amount20 × sw_l1` is broken (no `size` column exists; even 3-way cells are sparse on rally days) and **misses `vol20`**, which dominates fixed-barrier hit rates. Use within-`(date, sw_l1)` caliper/nearest-neighbor matching on `(amount20, vol20)` with logged fallback to `(date, amount20, vol20)` (B2, B3).
3. **k-means/GMM + DTW & cluster instability:** Event-only centroid distance is the "only winners" trap (upgrade to log-likelihood ratio vs background `p(x|Y=0)`), full-panel DTW is computationally infeasible (drop from scoring), and variable `k` per fold causes label-switching (freeze `k`, use rank-Gauss features + warm-start Hungarian alignment + ARI check, and pre-declare one scalar trading score) (B4, B5, B8).
4. **In-fold exit selection against overfitting:** Insufficient as written. Neighborhood median is undefined on `none`/boolean axes, portfolio cash reinvestment vs idle exposure is unspecified, `I020/E014` warns TP destroys alpha, and `IR > 0.5` is not statistically significant over 7 years. Add a mandatory pure time-stop baseline, exposure-matched benchmark, `fwer_max_stat_pvalues` over all `M` cells, and HAC `t > 2` + bootstrap `p < 0.05` gates (B6, B7).
5. **What could look good in backtest but fail live:** (a) T+1 impossibility of day-1 SL/TP; (b) `one-price` vs `open-at-limit-up` look-ahead on "limit-up relay" stocks; (c) gap-through SL and intraday limit-down lockups; (d) daily-OHLC optimistic TP fills vs 1-minute bars (`I020/E014`); (e) un-excluded ST stocks (`is_st` 100% NULL) and post-halt resumption jumps; (f) `stale_days=None` delisting freeze (`I047`).
