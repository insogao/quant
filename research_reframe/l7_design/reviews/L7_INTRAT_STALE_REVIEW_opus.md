# Review: L7 INTRAT v0.1 (I069) and L7 STALE v0.1 (I068)

**Reviewer:** Opus 5.5, independent. **Date:** 2026-12-08. **Scope:** design only. No performance was computed. The only data touched was a read-only spot-check of the minute-file schema and a few bars, for timestamp conventions.

**Verdicts**
- **INTRAT v0.1: Blocking.** It has 6 blocking items, 9 major and 6 minor.
- **STALE v0.1: Minor.** It has 2 major-flavoured interpretation items, but none of them changes what gets run. There are also 5 minor items.

### Facts verified while reviewing (they ground several items below)

**Minute files** (`data_quark/minute/*.parquet`, plus root `2021..2026-09.parquet`)
- Schema: `ts` int64 **UTC epoch-ms**, plus `symbol, open, high, low, close, volume, amount, source`.
- Bars are **end-labeled**:
  - the `09:30` bar is a single opening-auction print (open == close, large volume);
  - the bar labeled `10:00` covers 09:59:00–10:00:00;
  - after `11:30` the next bar is `13:01`;
  - on SZ (2017) and post-2018 SH (2019), `14:58` and `14:59` have zero volume and `15:00` is the closing-auction print.
  - Days have at most 241 bars, and bars are **sparse**: minutes with no trades are missing. That held in 2022 and on illiquid names.
- Suspended names still get flat, zero-volume bars, e.g. 000010 on 2013-01-04.
- The same root directory holds the 2025 and 2026 files, which are test and sealed data.

**Fees** (`decision_v2.fees`, used via `decision_v3` and `exec_v2`)
- Commission is 2 bp **with a 5 RMB minimum per order**.
- Stamp duty is 0.1% on the sell, falling to 0.05% from 2023-08-28. That schedule is correct: 0.1% sell-only has applied since 2008-09-19.
- Spread is the tick model, max(5 bp, ½ tick / price).
- Impact is σ·√(value/ADV).

---

## INTRAT v0.1: Blocking

### Blocking

**B1. The cost hurdle is understated about 3×.** At the stated slot the 5 RMB minimum dominates.
- A 10k RMB position with f = 0.5 gives a **5k RMB ticket per leg**. 2 bp of that is 1 RMB, so each leg pays 5 RMB, which is **10 bp per leg**.
- Round trip on the traded notional, pre-2023-08-28:
  - commission 20 bp;
  - stamp 10 bp;
  - tick spread 2 × ≥5 bp (≥10 bp on a 5-RMB stock, and the book is low-price-tilted);
  - giving **≈ 40–50 bp**, not "0.10–0.15%".
- This decides feasibility. It also sets the M threshold (`cost + 5 bp`).
- **Fix:**
  - Compute every cost per ticket by calling `decision_v2.fees` / `decision_v3.compute_fees` on the actual lot-rounded notional (see B2). Never use a flat bp hurdle.
  - The primary is the canonical model, minimum fee included.
  - Add one pre-declared **cost lens**: no minimum fee (免五), 1 bp commission, and a counterfactual 5 bp stamp across the whole discovery span, because the deployment regime is post-2023.
  - Report the cost share per lens.
  - Raise the f = 1.0 secondary in prominence: it halves the share the minimum fee takes.

**B2. Lot-size and T+1 share mechanics are not specified.**
- A sell must be a multiple of 100 shares (STAR: at least 200) unless it disposes of the whole odd-lot remainder. A buyback must be whole lots.
- A 10k position in a stock priced above about 50 RMB holds 100–200 shares, so f = 0.5 is either impossible or becomes 0 or 1.
- **Fix:**
  - Use realized f = floor(f · qty / lot) · lot / qty, on the ledger's actual `qty`. Skip the trade when it rounds to 0. Use the STAR rules from the trade date.
  - Report the distribution of realized f and the share of held stock-days that cannot be traded, broken down by price bucket. Otherwise the result is silently a low-price-stock study.

**B3. The decision and fill timing do not match the bar convention. This is latent look-ahead and zero latency.**
- Bars are end-labeled. "Information through the 09:59 bar" means through 09:59:00, while the `10:00–10:04` bars cover **09:59:00–10:04:00**. The fill window therefore opens at the information timestamp, before the nominal 10:00 decision.
- The same applies to `14:55–15:00`: that window starts at 14:54:00.
- The timestamps are UTC, so a missing +8 h shift would silently make every window empty.
- **Fix:**
  - Fix the convention in the prereg: features from bars labeled ≤ `10:00` (data to 10:00:00), and the sell VWAP over bars `10:02–10:06`, which leaves one bar of latency.
  - Buyback VWAP over bars `14:55–14:57` plus `15:00`. State that on SZ, and on SH from 2018-08-20, this is mostly the closing auction.
  - Cache-build asserts:
    - first bar label = 09:30 CST;
    - at most 241 bars;
    - no bars in 11:31–13:00;
    - `ts` converted from UTC.
  - Add a unit test with one hand-checked stock-day per era (2013, 2017, 2019, 2022).

**B4. The test unit ignores the within-day cross-sectional correlation.**
- "Mean net bp per held stock-day" with HAC/bootstrap is ill-defined. If it pools stock-days, the 10:00→close market move is common to every trade that day. The effective N is roughly the number of days (about 2,180), not the number of stock-days (about 200k).
- R fires mostly on broad morning-rally days, so trades are even more clustered.
- **Fix:** follow the HISTX convention.
  - The primary series is the **daily book-level net log-return increment**: Δr_d = Σ_s w_{s,d−1} · net_{s,d}, with NAV weights and with untraded names contributing 0.
  - HAC(10) and a stationary bootstrap (block 20, B = 5,000) on that series. p_joint = max.
  - Report the stock-day mean descriptively, clustered by date.

**B5. R is not literature-fixed, and the cited literature points the other way.** This also answers §6 Q2.
- Gao, Han, Li & Zhou (2018) document **intraday momentum** in the market index: a positive first half-hour predicts a *positive* last half-hour. That argues **against** fading a strong first 30 minutes with a sell-then-buy-at-close.
- Nagel (2012) is daily/weekly reversal as liquidity provision. It contains no intraday VWAP-deviation rule and no 1.0% or 0.5% thresholds.
- The "signal" formula in §2 (−r · sign(P − VWAP)) is never used by the rule. The rule is just two ad-hoc absolute cutoffs.
- An absolute 1% means different things under 5% (ST), 10% and 20% (ChiNext and STAR after 2020-08-24) limits, and in 2015 versus 2017 volatility.
- **Fix:**
  - Relabel R as an *architect-fixed* baseline, not a literature-fixed one.
  - Make it scale-free and pre-declared:
    - 正T when the stock's 09:30→10:00 return is in the **top decile of the day's eligible cross-section**,
    - **and** (P₁₀:₀₀ / VWAP₀₉:₃₀–₁₀:₀₀ − 1) is in the top tercile,
    - **or** a volatility-scaled version: r / σ₃₀,₂₀d > 1.5 and deviation > 0.5 σ.
  - Choose one of these before unblinding and freeze it.
  - Delete the unused signal formula.
  - Add the **mirror (momentum) arm** as a descriptive control. It is the Gao-consistent direction and shows whether any R effect is the reversal hypothesis or noise.

**B6. The M trade rule is likely degenerate.**
- The L1 LightGBM config was tuned for a 5-day cross-sectional rank target. Applied to a same-day log-return regression, it will produce heavily shrunk ŷ.
- `ŷ < −(cost + 5 bp)`, with a true cost of about 45 bp (B1), may fire almost never, or only on a few extreme days. The trade count is then an uncontrolled by-product of calibration.
- **Fix:**
  - Pre-declare a **rank rule** as primary: each day, 正T on the held names in the bottom q = 10% of ŷ within the held set, and only if ŷ < 0.
  - Keep the cost-threshold rule as a secondary, with isotonic calibration of ŷ fitted on the training years only.
  - Freeze the 5 bp margin and q.
  - Also report the IC of ŷ on held names before any trading result (it is already in the diagnostics; make it the first table).

### Major

**M1. Limit handling is too narrow on the buyback and missing on the sell.**
- The buyback is blocked only if the stock is "locked at limit-up from 14:50". Names that seal at 14:56, or whose closing auction prints at limit-up, are treated as fillable. A buy at the limit-up price in a sealed auction is not reliably filled.
- On the sell side, R and M can fire precisely on stocks at or near limit-up at 10:00. The sale fills easily, but the buyback usually fails, and A-share limit-up continuation into the next open is strong. That makes this the dominant tail-loss mode.
- **Fix:**
  - The buyback is unfillable if **any** bar in the buyback window has close equal to the limit-up price, or the 15:00 auction prints at limit-up. Apply NearLimit50 with common random numbers (`near_limit_crn_u`, side = "buy_T") when within 1%.
  - The carry rule: buy at the next open through the EXEC_v2 buy block; if the open is a one-price limit-up, carry again; mark the position each day. Use adjusted prices if the carry crosses an ex-date.
  - Pre-declare whether names that touched limit-up before 10:00 are excluded from the primary. I recommend excluding them and reporting that slice separately.
  - On the sell: block when the 10:01–10:06 window is at limit-down. Do the same for any sell-window minute at limit-down, by dropping those minutes from the fillable VWAP.

**M2. Market-halt and intraday-halt days have no 14:55 bar.**
- On 2016-01-04 trading halted at 13:34. On 2016-01-07 it halted at about 09:59, for the whole day.
- Single-stock temporary halts and mid-day suspensions also exist.
- **Fix:**
  - Rule: if the buyback window has no traded volume, restore at the next tradable open (same carry rule as M1).
  - Hard-code the 2016 circuit-breaker dates as a unit test.
  - If the sell window has zero amount, there is no trade. Bars are sparse and suspended names get flat zero-volume bars, so VWAP must be amount/volume over non-zero bars only.

**M3. Participation and fill realism at a 5–10k ticket.**
- Impact is negligible for the median name. A 5k ticket against a 5-minute morning amount of about 2 MRMB is roughly 0.25% participation.
- But Module B tilts toward small, illiquid names. Sparse bars mean some 5-minute windows trade only a few thousand RMB. A VWAP fill there is fiction.
- VWAP also hides the arrival-price effect. On an overshoot that is reverting, the VWAP is the right (worse) price, but the result should be shown not to depend on the VWAP choice.
- **Fix:**
  - Fill only if window amount ≥ 20 × ticket (≤ 5% participation). Otherwise there is no trade, and that counts as a "blocked" outcome.
  - Add an **arrival-price lens**: fill at the open of the first bar after the decision, ± the tick half-spread.
  - The sign must survive it. This is HISTX pass rule 6 applied here.

**M4. The placebo is over-matched for R, and the "always-T" baseline is missing.**
- Matching on the 30-minute-return tercile partly matches on R's own signal. The placebo then shares much of R's conditioning, which makes it a near-impossible bar and makes the test uninterpretable.
- With no unconditional baseline there is no way to separate prediction from the **unconditional 10:00→close drift of held names**. That drift is non-zero and shifts with T+1-related intraday patterns. Held names are also top-ranked, with positive expected drift.
- **Fix:**
  - Gate placebo: per day, match on count and on board (limit band), and on price bucket, because the minimum fee and the tick cost depend on price. Use the same lot, limit and cost machinery. Run 500 draws with common random numbers. Pass at one-sided p < 0.10, the HISTX convention, and state that threshold.
  - Tercile-matched placebo: keep it, but **descriptive**. It measures incremental value over the morning return, which is meaningful for M and nearly tautological for R.
  - Always-T baseline: 正T on every tradable held stock-day. Report it first. It is the null drift plus costs.

**M5. The held-only evaluation has a selection structure that must be reported, not just accepted.**
- Held names are the top ~30% of L1 rank, small-cap- and low-price-tilted, with ages of 1 to about 5+ days since entry. They are a different population from the training rows (all stocks).
- The estimand, "T on our book", is deployment-correct. But a pass could come from (a) forfeiting the book's alpha on low-alpha days or (b) a size or price tilt, rather than from intraday prediction.
- **Fix:**
  - Report the results by holding age (day 1 / 2–3 / ≥4), by L1 rank tercile within the held set, and by price bucket.
  - Add the same rule evaluated on **matched non-held names**: same day, board and size decile, untradeable in practice, diagnostic only. This shows whether the effect is about held names or about the rule.
  - Regress the daily increment on the size and vol spreads, the HISTX §5 alpha.

**M6. Q3: the "Module B sells at d+1 open" case is a look-ahead trap.**
- Whether Module B exits at d+1 depends on the d-close score (the rank buffer), which is unknown at 10:00 or 14:55 on d. Conditioning anything on actual d+1 exits is look-ahead.
- **Fix:**
  - The primary **always restores**, with costs charged. The base book stays bit-identical apart from the T increment.
  - Never filter or reweight evaluation days by realized d+1 exits.
  - Secondary, descriptive: skip the restore when, by d−1 information only, the name is due under h = 5 *and* its d−1 rank is outside the buffer. Report its misclassification rate against the realized exits.
  - If the restore fails because of limit-up and Module B then sells at d+1 open, the outcome is f · (P_sell − P_open,d+1) and no buyback is made. Specify this as a ledger rule.

**M7. Q4: the opening print and the pre-2019 inconsistencies.**
- The README says that pre-2019 the minute open is the first continuous trade rather than the 09:25 auction. The 2017 SZ and 2019 SH samples, however, show a `09:30` auction-print bar.
- So the convention is vendor- and era-dependent. It contaminates the "09:30 open", the auction gap and the volume-share features.
- SH also had no closing auction before 2018-08-20, so the buyback window changes microstructure in mid-sample.
- **Fix:**
  - The gap is official open / prev close. Use QDC daily for 2011–2019 and the panel for 2020+.
  - The 30-minute return is anchored on the **official open**.
  - The `09:30` bar is excluded from all volume-share and VWAP features, uniformly in every year.
  - Add a per-year check, as in hist_oos CHECKS 5: the share of stock-days where the `09:30` bar open equals the official open, and the KS of the key features between 2017H2 and 2019H1, by exchange.
  - Add **SZ-only** and **SH pre/post 2018-08-20** lenses for the buyback leg.

**M8. Power and MDE are not declared.**
- There is no MDE, so a null cannot be interpreted. Pass rule 2's "t > 1.5 in post-2019" covers only 3 years.
- **Fix:**
  - Before unblinding, compute the MDE80 in pp/yr of log-growth from the **placebo spread**, which is treatment-blind.
  - If MDE80 > 1 pp/yr, a stretch already near the realistic upside, declare the daily test descriptive, as in HISTX.
  - Report the expected trade count per day from feature distributions only.

**M9. Hidden degrees of freedom in M, and secondaries.**
- These choices are unstated: the target window, the 5 bp margin, the feature list, the first training span (2011–2012 must be used for 2013), the L1-score date alignment, and the yearly refit date.
- The secondary count is not stated, but Romano–Wolf needs it.
- **Fix:**
  - Freeze each of these in the prereg (sha256).
  - The L1 score feature must be the **d−1 signal** row from hist_oos. Assert the alignment.
  - State the secondary count. My count, per arm (R, M): 反T 1 + decision time 2 + f 2 + limit buyback 2 + momentum mirror 1 + cost lens 1 + arrival-price lens 1 = **10 × 2 = 20**. The diagnostics stay outside the Romano–Wolf family.

### Minor

**m1. `P_ref` is undefined.** Define the gain in NAV terms as f_real · qty · (P_sell − P_buy) − fees, divided by NAV at d−1 close.

**m2. 反T uses a 20% cash sleeve.** That changes the base book. Run it as its own base book, with the cash drag from day 1, not as an increment.

**m3. The cache needs more columns than "09:30–10:05 + 14:50–15:00".**
- The 09:45 and 10:30 secondaries need bars up to 10:36.
- The limit-buyback variant and the high-before-low AUC need post-decision path stats: high, low and their times after 10:05; the first time at limit-up; minutes at limit.
- Fix: put these summaries in the cache now, or the 2.4 GB/yr files get re-read.

**m4. The limit-buyback secondary must use a strict-through fill.** Fill only if the low < limit price − 1 tick; a touch is not a fill.

**m5. Cache feasibility.**
- The raw data is about 21 GB for 2011–2021 (1.5–3.2 GB/yr, 140–210M rows/yr, about 1,100–1,700 row groups). It is local on D:.
- **Build the compact cache locally.** Stream year by year with polars, filtering row groups by `ts`. It is I/O-bound, so cloud CPUs buy nothing. Upload only the compact cache, under ~1 GB/yr if summaries are kept, to the Drive mirror for the LightGBM fits.
- Avoid Kaggle for the raw files: the input upload size and the `%TEMP%`-on-C: issue.
- The 2–4 h estimate is plausible locally.

**m6. The sealed and test files share a directory.** Root `2025.parquet` and `2026-*.parquet` sit next to `2021..2024`. Fix: use an explicit file allow-list rather than a glob, and assert `max(ts) ≤ 2024-12-31` (discovery cache ≤ 2021-12-31).

### Answers to §6

1. **Is the forced restore at 14:55–15:00 the right primary?** Yes. It is the only variant whose fill does not rest on queue-position assumptions, and on most of the sample the window is the closing auction, which a retail limit order can join. Use the B3 bar mapping and the M1 limit rule. The limit buyback stays secondary, with a strict-through fill (m4).
2. **Is R's threshold defensible as literature-fixed?** No (B5). Relabel it as architect-fixed, make it cross-sectional-quantile or volatility-scaled, and add the momentum mirror control.
3. **How should names Module B sells at d+1 be treated?** Always restore in the primary. Never condition on realized d+1 exits, which is look-ahead. A causal skip-restore proxy is secondary (M6).
4. **Is pre-2019 minute data adequate?** Yes, with conditions. Use the official open for the gap and the 30-minute anchor, drop the `09:30` auction bar from features everywhere, verify per year, and add the SZ-only and SH-break lenses (M7).

---

## STALE v0.1: Minor

**Answer to the core question.** Yes: **ΔIC(k), paired by day against the fresh reference, is the right primary estimand. IC_frozen(k) is not.**
- Each k-bucket has a different calendar composition. k = 1 draws months from 2013-01..2019-10, while k = 24 draws from 2014-12..2021-09. IC levels therefore mix model age with regime.
- Day-level pairing removes the common cross-sectional and label-noise component.
- **Fix:** put ΔIC first. Treat IC_frozen(k) as context only.

**The anchors and purge are causal.**
- Anchors at quarter starts, fit with `label_end_h5 < a`, use labels fully realized before a.
- All 28 anchors reach k = 24 (2019-10 + 24 months = 2021-10, which is before the cap), so the buckets are balanced. Good.

### Items

**S1 (major-flavoured, interpretive). ΔIC conflates "decay" with "missed new data".**
- The fresh model is expanding. At the 2013 anchors the frozen model has about 22 months of training data, while the fresh model at k = 24 has about twice that.
- REPORT_W shows sample size is the dominant lever: stale_3m_12m vs expanding gives ΔIC = −0.042.
- So early-anchor ΔIC is mostly a data-volume effect. The pre-2016 vs ≥2016 regime split is therefore confounded with the data-growth ratio.
- For the cadence decision, ΔIC against an expanding fresh model is still the deployment-relevant number.
- **Fix:**
  - Report N_fresh/N_frozen per anchor and k, and regress ΔIC on k and log(N_fresh/N_frozen) together.
  - Optionally, on one anchor per year, add an **equal-N fresh control**: refit at a + k on a rolling window with the frozen model's row count. Do not call the half-life "decay" unless the k slope survives this control.

**S2 (major-flavoured, interpretive). Raw-feature drift may masquerade as alpha decay.**
- The frozen L1 config uses `input=raw`. Level-trending raw features (amount, price-level-type features) push a frozen tree's splits out of range over time.
- That staleness is real for deployment, but it is fixable by ranking the inputs, not by refitting.
- **Fix:** on the same anchors, add a descriptive arm with cross-sectionally rank-gauss inputs (frozen and fresh). If its ΔIC curve is flat while the raw curve decays, the remedy is input normalization, not cadence.

**S3. k = 1..3 is identically zero by construction.** The frozen first-quarter model *is* the fresh model, so the information starts at k = 4. Fresh models are themselves 0–2 months old. Fix: state that the curve measures staleness *beyond quarterly refits*, and drop k ≤ 3 from the half-life fit, or use them only as the equality check.

**S4. Inference.**
- Within a k-bucket, days are disjoint across anchors, which is good. But adjacent k-points share days across anchors, so the curve points are correlated, and the half-life fit needs joint inference.
- The labels overlap by 5 days.
- **Fix:**
  - Per-k CIs from HAC with lag ≥ 5, or better, a bootstrap that resamples **anchors** (28 clusters) with a calendar-month block inside each.
  - Use the same bootstrap for the half-life and threshold-crossing k.

**S5. The equality assertion may fail spuriously.** LightGBM multithreaded histogram building is not bit-deterministic. Fix: set `deterministic=True`, `force_row_wise`, with the same seeds and thread count as the hist_oos build, or assert prediction Spearman > 0.9999 and max |Δpred| < 1e-6 instead of bit equality.

**S6. A minor contamination note.** IC levels by year over 2013–2021 are new information about the discovery span used by HISTX and INTRAT. Fix: freeze STALE as a prereg first, publish ΔIC first, and keep the per-year IC_frozen table out of the summary that architects read before freezing other discovery-span preregs.

**S7. Optional SHAP drift.** It is fine as described. Fix: use TreeSHAP on a fixed random 50k-row sample per date, so that drift is not sample noise.

---

## Top items

**INTRAT top 5:** B1 (the cost hurdle is about 45 bp, not 10–15), B3 (bar timing is end-labeled UTC, so the fill window starts at the information time), B4 (the test unit must be the daily book increment), B5 (R is not literature-fixed, and Gao et al. imply momentum), M1 + M4 (limit-up buyback and sell rules; the placebo is over-matched and has no always-T baseline).

**STALE top 2:** S1 (data-growth confound in ΔIC), S2 (raw-input drift versus true decay).
