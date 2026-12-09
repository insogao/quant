# Review: L7 REARVIEW v0.1 (I051)

- **Reviewer:** Opus 5.5 (independent), 2026-12-07
- **Read:** `L7_REARVIEW_DESIGN_v0.1.md`, rows I020/I025/I051 of `ideas.csv`, and `data/DAILY_EXT_REPORT.md`.
- **Data checks I ran myself** (read-only, on `daily_ext_2011_2019.parquet`, 6.23M rows, 3,799 symbols):
  - `is_st` is **null on every row**.
  - `price_limit_pct` takes only the values {0.10, 0.20}, so ST stocks with a 5% limit are not modelled.
  - There is **no market-cap or share-count column**.
  - 39 symbols are flagged delisted before 2020, so delisted names are included.
  - The limit-up close rate was 5.5% of stock-days in 2015, against 0.5–1.6% in every other year.

## Verdict: **Major**

- The core idea is sound, and the case-control framing is the right reflex.
- But the design has three problems:
  - The event label is mostly a **volatility label**, so the lift gate can be passed by volatility alone.
  - Several T+1 and limit-fill rules are unspecified.
  - Two design inputs (ST and size) do not exist in the discovery data.
- None of this needs a redesign. All of it must be fixed in v0.2 before any code runs.

---

## Blocking items

### B1. The event is a volatility event, so "lift > 1.5×" can be passed without any directional skill
- "Max high ≥ +U before low ≤ −D" has a much higher base rate in high-volatility, small, low-price, recently volatile stocks.
- Volatility clusters. Vol compression followed by expansion, recent limit-ups and high turnover all predict P(event) *and* P(mirror down-event).
- Matching on size and liquidity does not remove volatility.
- Any archetype will show lift > 1.5 in ≥ 5/7 years simply by selecting high-vol names. The pass rule therefore does not test the hypothesis.
- **Fix:**
  - (a) Define the **mirror event**: min low ≤ −U before max high ≥ +D, with the same grid.
  - (b) Replace the lift gate with a **directional lift**: lift_up / lift_down > 1.25 for the archetype, stable in ≥ 5/7 years. Report both components.
  - (c) Add `vol20` tercile, plus board / price-limit regime, to the matching keys (see B5).
  - (d) Make **mean forward net return at the declared exit** the primary archetype statistic, not lift.

### B2. The path condition and the T+1 rules are unspecified on daily bars
- "Low before that maximum" is ambiguous when the max-high day is also the day the low is set. Daily OHLC cannot order them.
- t+1 itself has the same problem: E = open, the low can come after the high, and the stock cannot be sold that day.
- **Fix:**
  - Define τ = the **first** day with high ≥ E(1+U), not the argmax.
  - The event requires min(low over [t+1, τ]) > E(1−D), *with τ included*. If both thresholds are touched on τ, the day is **not** an event (conservative). Report the share of ties.
  - Trading rule: **no exit of any kind on t+1** (T+1 rule). TP, SL and trailing stops are evaluated from t+2.
  - The trailing stop uses the high-water mark through the *previous* close or high only. A same-day high must never set a stop that is hit by the same day's low.

### B3. Limit fills: the eligibility rule uses t+1 close information, and the SL and gap fills are undefined
- "One-price limit-up on t+1" (O=H=L=C) is only knowable at the end of t+1.
- **Fix, entry:**
  - Exclude, as untradeable, any name whose t+1 **open ≥ limit-up price − 1 tick**. That is knowable at 09:25.
  - Report a sensitivity case in which a name that opens at the limit is filled at the limit only if it later trades below the limit (low < limit), at limit price, with a 50% fill haircut.
  - Suspended names on t+1 are skipped and their slot stays **in cash**. Never back-fill the slot with the (N+1)-th name, which would be a look-ahead re-ranking.
- **Fix, exits:**
  - Gap through SL: fill at the open, not at the SL price.
  - Sealed limit-down day (high = low = limit-down): no fill; carry the position to the next day.
  - Limit-down open that later trades above the limit: fill at max(limit-down price, SL) as the conservative case.
  - TP gapped through at the open: fill at the open.
  - Write these as a unit-tested `fill_exit()` in `common/` and reuse it in the random-entry control.

### B4. The discovery data has no ST flag and no size, so §1 and §2 cannot be implemented as written
- `is_st` is all null.
- ST and *ST stocks trade at a ±5% limit, so `is_limit_up` and `is_limit_down` are **wrong for them**. Their limit-up opens are not flagged, and U = 10–15% means something else for them.
- The 2011–2019 data also includes delisting-period names ("退市整理期"), which have extreme bounce paths.
- **Fix:**
  - Build a PIT ST interval table from the stock-name history (the ST / *ST / 退 prefixes). Fallback: infer it from the empirical limit, flagging ≥ 3 closes at ±5% ±1 tick in 20 days.
  - Recompute the limit flags with a 5% limit for ST stocks.
  - Exclude delisting-period days.
  - For size, either source the PIT total and float share counts, or **drop size** and match on amount20 quintile × vol20 tercile × close-price tercile. State which one is used.
  - Until then, ST exclusion in 2011–2019 is fictional and must not be claimed.

### B5. The case-control classifier is applied out of design, and lift is not identifiable from a 5:1 sample
- **Lift is not identifiable from the matched sample.**
  - Conditional logistic regression on matched sets estimates within-stratum odds ratios.
  - It cannot give P(event | pattern) or lift, because the sampling fraction differs by stratum.
- **The classifier is applied out of design.**
  - The GBM trained on 1:5 matched data learns within-stratum differences only, because size, liquidity and industry are held fixed.
  - It is then used to rank the *unmatched* full cross-section for top-N.
  - That ranking is miscalibrated: it is dominated by whatever correlates with the matching variables, outside the support it was trained on.
- **Fix:**
  - Keep the case-control CLR as the *descriptive* contrast. Matching on day + amount20 + vol20 + board + `sw_l1` is adequate; propensity matching adds nothing here.
  - Compute every precision, lift and trading quantity on the **full cohort** of all eligible stock-days. That is 6.2M rows, which is cheap.
  - The forward GBM trains on the full cohort with the stratum variables as features, *or* ranks within strata. Pre-declare which.

### B6. Events overlap and are auto-correlated, so the effective sample is far smaller than the event count
- A single rally produces events on many consecutive values of t for the same stock.
- 2014H2–2015H1 will dominate the event set: limit-up closes were 3–10× more frequent than in other years.
- **Fix:**
  - **De-cluster to episodes:** keep the first event per stock, then skip H days.
  - Use date-clustered and stock-clustered standard errors, or a date-block bootstrap.
  - Weight years equally in clustering and classifier fits.
  - Add a mandatory **ex-2015 lens** (2014-11..2016-02) beside ex-BSE and ex-2024-09..11.
  - 2015 halts (51% of the market on 2015-07-09) mean held positions are frozen. Mark them to the resumption price and count locked capital.

### B7. The pass rule is below detectability and the multiplicity is under-counted
- **The IR gate is below detectability.**
  - The out-of-sample window has 7 annual folds.
  - An excess IR of 0.5 over 7 years gives t ≈ 0.5·√7 ≈ 1.3, which is not significant. The gate passes noise roughly 10% of the time even before multiplicity.
- **The trial count is under-counted.**
  - The configuration space is 18 cells + 3 shape cells, × 2 entry variants × 3 N × 96 exit cells, giving ~12k configurations. That is before counting the k / BIC choices and the DTW view.
- **Fix:**
  - State a **minimum detectable effect** up front. With 7 years at α = 0.05 and 80% power, that is an excess IR of about 1.0.
  - Gate on: excess log-growth > 0 **and** a date-block-bootstrap p < 0.05 on excess log-growth **and** Deflated Sharpe > 0.95 at the stated trial count.
  - The excess must be measured against the **microcap proxy and a vol-matched random portfolio**, not only the EW universe.
  - Add MDD and Calmar non-inferiority vs the microcap proxy, per the geometric-growth rule.
  - Replication must pass as written, *plus* the same sign in ≥ 3/5 years.

---

## Non-blocking items

### N1. Exits: prior evidence says take-profit hurts, so de-emphasise the surface
- I020/E014 found that all 768 TP configurations underperformed hold-to-maturity, and that wider was better.
- **Fix:**
  - Pre-declare the **primary exit as a time stop only, at H days**.
  - The TP/SL/trail surface becomes secondary and is reported in full.
  - The in-fold "neighbour-median" selection is acceptable, but define the neighbourhood (±1 grid step on each axis) and give "none" its own axis endpoint.
  - Report the exit chosen in each fold. If it flips more than twice in 7 folds, report "no stable exit".

### N2. The embargo is too short
- The purge is H + 5, but in-fold exit selection uses trades whose time stop reaches 20 days.
- **Fix:** embargo ≥ max(H, max time stop) + 5 = 25 trading days before each test year, for labels *and* for exit-selection trades.

### N3. Archetypes fitted on events alone are clusters of the general high-vol population
- Distance to an event centroid ignores how dense the controls are near that same centroid.
- **Fix:**
  - Cluster the events, but score each archetype by a **density ratio**: either a per-cluster classifier (events in cluster k vs all controls), or a GMM fitted to both groups, with score = log p_event,k − log p_control.
  - Before clustering, apply a **within-day cross-sectional rank transform** to the features. Otherwise the clusters become regimes or years.

### N4. Cluster stability is not measured
- **Fix:**
  - Fix the grid k ∈ {3, 4, 5, 6} and report every value. BIC on a large n will just pick the maximum k.
  - Align clusters across folds with Hungarian matching on the centroids.
  - Report the bootstrap Jaccard per cluster (Hennig clusterboot). An archetype with Jaccard < 0.6 is "unstable" and is not traded.
  - Descriptive labels are assigned *after* the out-of-sample run, from the centroids, never used to choose anything.

### N5. DTW does not fit on the laptop
- The primary cell produces roughly 10⁵ episodes even after de-clustering.
- Pairwise DTW is O(n²), so it is infeasible on 31 GB.
- **Fix:**
  - Subsample 20k episodes per fold.
  - Compress to a 60 → 20-point PAA of z-scored log price and log volume.
  - Use tslearn DBA k-means or k-Shape with a Sakoe–Chiba band of 10%.
  - Treat DTW as descriptive only, outside the pass rule.

### N6. The full pipeline does not need to run on all 18 cells
- **Fix:**
  - Run the full pipeline (clusters, GBM, exits) **only on the primary cell and the mirror cell**.
  - The other 17 cells get only base rates, a CLR directional lift and a single-config forward return, reported as a stability surface.
  - This keeps the budget near one to two days on 16 cores: polars 10 threads, LGBM 12 threads, one fold at a time.

### N7. The replication is not the frozen pipeline
- Adding minute features in 2020+ changes the model.
- The board limits also change (ChiNext 20% from 2020-08-24, BSE 30%), and that alters what U = 15% means.
- **Fix:**
  - Replication uses **daily features only**. Minute features are a separate, labelled extension.
  - Stratify base rates and results by price-limit regime (10 / 20 / 30%), or scale U and D by the board limit as a pre-declared secondary.

### N8. The controls are weak
- Time-shuffling labels within a stock is only a sanity check.
- **Fix:**
  - Draw the random-entry control from the **same day × amount20 × vol20 stratum** as the picks, with 1,000 draws, and report the strategy's percentile.
  - Add a **pure factor null**: top-N by (−ret5, low amount20, high vol20) with the same exits. The archetype must beat it.
  - On 2011–2019, also report the orthogonal contribution vs a simple daily baseline, because L1_expanding_M is not available there.

### N9. Costs
- **Fix:**
  - Use stamp duty 0.1% before 2023-08-28 and 0.05% after. The current wording of 0.05%/0.1% is ambiguous.
  - Use a minimum commission of 5 CNY, which matters for small tickets.
  - Use open-auction slippage that rises with the t+1 gap, e.g. 10 bp + 0.1 × |gap|, because entries are momentum-adjacent.

### N10. Survivorship looks acceptable but should be verified
- Delisted names are included: 39 before 2020.
- **Fix:**
  - Cross-check against the exchange delisting list for 2011–2019, including absorbed or merged codes.
  - Confirm that the delisting-period bars are present, then exclude them per B4. Do not let them vanish silently.
  - `obs_day_num` is clipped at 2011-01-04. Apply the 60-day listing rule from the true IPO date, or exclude 2011 as warm-up, which the 250-day features already require.

### N11. Logging
- **Fix:** log I051 with an E-number, as the design says. Write the full trial count into PREREG before the first run.
