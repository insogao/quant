# L7 REARVIEW v0.2 synthesis (I051). Supersedes v0.1

- **Author:** architect, 2026-12-07. Written before any result.
- **Reviews:**
  - `reviews/L7_REARVIEW_REVIEW_opus.md`: Major, 7 blocking items;
  - `reviews/L7_REARVIEW_REVIEW_gemini.md`: Blocking, 8 items.
- **Both reviewers agree on (all adopted):**
  - the event is volatility-confounded;
  - T+1 / limit / same-day ordering are unspecified, and the one-price limit-up exclusion leaks t+1;
  - `is_st` is 100% null and there is no market cap in `daily_ext_2011_2019`;
  - archetype-centroid scoring equals the "only winners" strawman, i.e. p(x|Y=1) without p(x|Y=0);
  - archetype identity is unstable across folds, and DTW blows up on memory and time;
  - the time-stop must be the primary exit (I020: take-profit lagged holding);
  - IR > 0.5 over 7 years is t ≈ 1.3, which is noise;
  - multiplicity is undercounted.
- **Gate:** starts only after the IND1-A data audit (I047) has passed my review. Reuse its ST, limit and `stale_days` fixes.

## 0. Protocol

- Discovery uses 2011–2019 daily data. Replication uses 2020–2024 and is candidate-level.
- Quote the 2022–2024 visibility sentence verbatim.
- Hard cap ≤ 2024-12-31. Never touch qmt. CPU only (polars 10, POOL 8).
- **Lenses:**
  - full / ex-BSE / ex-2024-09..11, plus per year;
  - **ex-2015** (new; the 2015 boom and bust dominates the discovery events).
- **Benchmarks:**
  - indices;
  - EW tradeable universe;
  - microcap proxy;
  - **volatility-matched random portfolio**: same count, drawn from the same vol20 and amount20 terciles as the picks each day.

## 1. Data fixes (before anything else)

- **ST status as of t**, built causally:
  - preferred: name history ("ST"/"*ST" prefix by date), if it exists anywhere on disk;
  - otherwise: a name is ST on day t if, over the prior 60 sessions, ≥ 3 daily closes sit at a ±5% limit-sized move and no move exceeds 5.5%.

  Recompute the limit prices with ST at 5%. Report the proxy's precision on 2020–2024, where the real flag exists.
- **Delisting-arrangement days:** drop them as entry days.
- **Halts:** `stale_days=60` haircut sensitivity, as in IND1-A.
- **No market cap is available.** The size proxy is amount20 plus the price level. State this.
- **250-day features are null in 2011.** Discovery folds start training in 2012, and the first out-of-sample year is 2013.

## 2. Event and eligibility (causal)

**Entry**
- Entry E = open(t+1), back-adjusted (hfq) prices.
- Ineligible if:
  - open(t+1) ≥ limit_up_px(t+1) − 1 tick (this uses only the open);
  - ST as of t;
  - fewer than 60 sessions since listing;
  - suspended on t+1.
- No Top-N backfill: an ineligible pick's slot stays in cash.

**Up-event U(H, U, D)**
- τ_U = the first day in [t+1, t+H] whose high ≥ E·(1+U).
- τ_D = the first day whose low ≤ E·(1−D).
- The event is τ_U < τ_D, strictly. If both are hit on the same day, it is a non-event.
- Grid: H ∈ {5, 10, 20}, U ∈ {10, 15, 25}%, D ∈ {5, 8}%.
- **Primary cell: H = 10, U = 15%, D = 5%.**
- Shape family (secondary): k ∈ {3, 4, 5} consecutive up closes with ≥ 10% cumulative gain.

**Mirror down-event** (needed against the volatility confound)
- A drop of D′ = U before a rise of U′ = D, defined symmetrically.

**Deduplication**
- One event onset per stock per H sessions: the first day of the run.

## 3. Statistics (whole population; the case–control is descriptive only)

**Primary statistic**
- For stock-days in the top bucket of the score: the **mean net forward return at the time-stop exit** (H days, T+1-legal), across all of them, including the losers.
- Measured vs the vol-matched random portfolio and the EW universe.

**Secondary statistics**
- Up-lift, down-lift and their ratio. A pattern counts as directional only if up-lift / down-lift > 1.25.
- The 5:1 case–control contrast, matched on day, amount20 tercile, **vol20 tercile**, price tercile and PIT sw_l1. Descriptive only: univariate feature lifts and AUC.
- **"Only winners" strawman:** archetype centroid distance from events only. Report its precision vs the main model, to show the base-rate effect to the user.

## 4. Archetypes without the strawman

**Model**
- A multinomial classifier over classes {no-event, archetype 1..K}, trained on all eligible stock-days in the fold (about 6M rows, LGBM).
- Scores are calibrated P(event ∧ archetype k | x), so p(x|Y=0) is included by construction.

**Archetype labels**
- Fit a GMM on the in-fold events' standardised pre-window features (20- and 60-day windows: return path, volatility compression, volume shrink/expand, shadows, limit counts, MA shape, relative strength).
- **K is frozen once on the first discovery training fold (2012), by BIC within K ∈ {3..8}.**
- Later folds refit the GMM with the same K, then align labels to the previous fold with Hungarian matching on centroid distance.
- Report a cross-fold stability measure: adjusted Rand on overlapping events, and centroid drift.

**DTW**
- DTW shape clustering on a random sample of 20k events, descriptive only, used to name the archetypes for the user.
- Never use it in scoring.

## 5. Portfolio and exits

**Entry**
- At t+1 open, buy the top-N by P(any archetype event), N ∈ {10, 20, 30}, equal weight.
- **Primary: N = 20.**
- A per-archetype sleeve (top-N within each archetype) is secondary.

**Cash and slots**
- Idle cash earns 0, and there is no reinvestment until the slot frees.
- Report the average exposure, and compare against `Const(e_bar)`, a constant-exposure EW universe.

**Exits**

| Exit | Rules | Role |
|---|---|---|
| Time-stop at H | Exit at the close of day t+H | **Primary** |
| Stop-loss SL ∈ {−6, −10}% | Checked from day t+2. The stop level is fixed at entry. If the low touches it, fill at min(stop, open) when the open gaps through. If locked at limit-down, hold until the first fill-able day | Secondary |
| Trailing 6% | The trail level uses only highs up to the previous day | Secondary |
| Take-profit {12, 20}% | — | Comparison only (I020 prior) |

- No exit on t+1 (T+1 rule).
- A suspended position is held, with the haircut sensitivity applied.
- **Costs:** commission; stamp duty 0.1% before 2023-08-28 and 0.05% after; slippage as in `common.ledger`.
- **Unit tests:** T+1, gap-through, limit-down lock, suspension and same-day τ ordering, using synthetic paths.

## 6. Validation and pass rules

**Discovery**
- Annual walk-forward refit with expanding training: the classifier, the GMM (frozen K) and any exit choice are all refit.
- Out-of-sample years: 2013–2019.
- **Embargo:** 25 sessions (H_max + 5).

**Replication**
- 2020–2024 with the same frozen pipeline and yearly refits.
- Plus ΔIC and orthogonal IC vs L1_expanding_M on 2022–2024.

**Pre-declared MDE**
- Compute MDE80 for the primary daily excess-return series before seeing any out-of-sample result.
- If the minimum detectable IR exceeds 1.0, label the result descriptive-only.

**Pass** (primary cell, N = 20, time-stop)

All of the following must hold:
1. Daily net excess vs the **vol-matched random portfolio** has HAC t > 2 over 2013–2019, **and** stationary block-bootstrap p < 0.05.
2. The excess is also positive vs the microcap proxy and vs `Const(e_bar)`.
3. The ex-2015 lens has the same sign, with t > 1.5.
4. Up/down lift ratio > 1.25.
5. Deflated Sharpe > 0, with the honest trial count. That count is the full grid: events × N × exits × entry variants. State it.
6. **Replication 2020–2024:** the same sign, t > 1.5, in the ex-BSE and ex-2024-09..11 lenses.

The other cells are reported as a Romano–Wolf surface.

**Controls**
- **Within-stock time shuffle of event labels:** lift must fall to ≈ 1, and the excess to ≈ 0.
- **Random entry with the same exits:** the excess vs random must be ≈ 0, showing the exits alone don't create the result.
- **The "only winners" strawman** (section 3).

## 7. Order

1. Data fixes and unit tests.
2. Events, base rates and the mirror events.
3. The descriptive case–control.
4. The multinomial classifier and archetypes.
5. The portfolio and the exit surface.
6. Replication.

About 1–1.5 days of CPU. Log I051 and the next E-number.
