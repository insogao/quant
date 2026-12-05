# Review: L7_AB_DESIGN_v0.1 and L7_MA_DESIGN_v0.1 (independent, Opus)

- **Reviewer:** Opus 5.5, 2026-12-04. I did not read other reviews.
- **Read:** both design docs; `l7/diag/REPORT.md` (E019); `l7/t/REPORT.md`; `l7/e/REPORT.md` (header and returns table); `common/README.md`; `decision_v3.py` (policy, lot rounding, buffer exits, entry sizing); `common/ledger.py` and `l7/diag/shapley_nulls.py` (Null B construction). I read no data and ran no computation.

## Verdicts

| Doc / module | Rating | Main reason |
|---|---|---|
| **AB, Module A** | **Minor revision** | The structure is sound. The primary contrast is underpowered, the label's top tail is full of names that cannot be bought, the gain is too steep, and seed and grid selection are uncontrolled. |
| **AB, Module B** | **Major revision** | The primary control (Null B-wide) cannot fail, so it cannot answer the decision question. "Equal target weight" and "percentile exit" are not what `decision_v3` does. The lot and min-fee frictions at 5k RMB per name are not quantified. |
| **MA** | **Major revision** | Applying the t+1 close-to-close return on an illiquid equal-weight basket harvests stale-price autocorrelation. The inference rule is incoherent. The grid count is wrong. A pass has no route to a test. |

---

## Part 1: L7_AB_DESIGN_v0.1

### Answers to the reviewer questions

**Q1. Is the frozen A1 cell defensible a priori?** The query, truncation and grading choices are defensible. The gain is not.

- **Gain.** `label_gain = 2^g − 1` is LightGBM's default only because that default was built for web-search relevance with 0–4 grades. With 20 grades:
  - grade 19 gets about 2× the gain of grade 18, and about 1000× the gain of the median grade;
  - so the objective becomes "find the top 5% of `hold_resid5`", which is close to binary classification of the noisiest tail.
- **Fix:** keep the 20 within-day quantile grades but use **linear gain** (`label_gain = [0, 1, …, 19]`). The ordering is kept, and truncation 100 already supplies the focus on the top of the list.
  - An equally standard alternative is 5 quintile grades with the default exponential gain.
  - Before citing Poh et al. (2021) as the source of 20 grades with exponential gain, check which label scheme they actually used. I believe they used quantile-binned returns, but I am not certain of the bin count or the gain.
- **Truncation 100.** This is fine. It matches the 2N = 100 buffer of V0 and V4.

**Q2. Is Null B-wide the right control for B?** No. Null B-wide is a necessary sanity check, not the primary control (Finding B1).

- Add the EW-minus-bottom-q index the question asks about, as a frictionless upper bound.
- More importantly, add a **random-exit control**. It isolates the loser-exit mechanism, which is the hypothesis being tested.

**Q3. Is there leakage or selection risk on the spent 2022–2024 window?** Yes, in six places. None is fatal if a pass is treated only as admission to the one-shot test (Finding S1).

1. C1_POS predictions are themselves validation-shaped on 2022–2024: the 4-point grid was selected there, and so was V4.
2. B was motivated by E019's finding on the same days. B's in-sample result is therefore biased upward by construction.
3. M = 200 was chosen after seeing the E019 §1.5 top-N sweep (ranks 101–200 still at +11.8 bp/d).
4. A3 uses H10, which was chosen in Module E. The doc already flags this.
5. A1's hyperparameter grid would be selected on the same years it is scored on (Finding A5).
6. The B surface (M × q × capital) invites post-hoc reading. Commit the PREREG hash before writing any code.

### Module A findings

**A1. The primary contrast is very likely underpowered. State the MDE before running.**

- From E019, the V4 net excess on the ex-2024-09..11 lens is +4.37 ± 3.26 bp/d (NW SE).
- The paired A1 − A0 difference has a smaller SE only to the extent that the two books overlap. Top-50 books from two different objectives may overlap by about 30–60% of names. A rough paired SE is therefore 2–3 bp/d.
- One-sided MDE at 80% power ≈ 2.5 × SE ≈ **5–8 bp/d**, which is more than V4's entire ex-lens net excess. In plain terms, the test can only detect A1 roughly doubling V4's edge.
- **Fix:**
  - Pre-compute the MDE from the A0 retrain against the existing C1_POS predictions. A seed-only difference gives the noise floor.
  - Report the MDE in PREREG.
  - Either accept that a null is uninformative, or add a pre-declared, higher-power co-primary: the Top-50 JT cohort excess (E019 step 2, cost-free, paired). Use Holm with m = 2.

**A2. The label's top tail is dominated by names you cannot buy.**

- E019 step 3a shows names blocked only by the 5% limit have a forward excess of **+148 bp/d**.
- D1 has a 14.5% limit-up share, so limit dynamics are at both tails.
- A tail-focused objective (exponential gain on top-5% grades) will spend model capacity on ranking names that `is_buy_blocked` will refuse at t+1 open. Regression on a cross-sectional rank (A0) dilutes this; lambdarank concentrates it.
- **Fix:**
  - Pre-declare a descriptive cell **A1x**: grades computed within the day's names that are *buyable at t+1 open* (blocked rows dropped from the training queries, or graded using the executable label `hold_exec5`).
  - Keep A1 as the primary, so the contrast differs from A0 only in the objective.
  - Report how much of A1's top-50 is entry-blocked, compared with A0's.

**A3. Seed and training randomness are invisible to the bootstrap.**

- The stationary bootstrap resamples days and treats both prediction sets as fixed. One retrain each of A0 and A1 confounds the objective with subsample, bagging and feature-fraction randomness.
- **Fix:** train k = 5 seeds per arm and average the predictions within each arm (this is cheap on CPU at `n_jobs = 12`). Also report the seed-to-seed SD of the ledger contrast. The pass also requires the contrast to exceed 2 × the seed SD.

**A4. Training subsample and query integrity.**

- If the C1_POS training subsample draws rows rather than days, the queries shrink. Truncation 100 then means a different percentile, and NDCG becomes incomparable across days.
- **Fix:**
  - Subsample whole days.
  - Assert at least 1 query per day and record the size distribution.
  - Set `eval_at = [50, 100]`.
  - Pre-declare the early-stopping metric (NDCG@100 on the internal purged split). A0 keeps L2.
  - Before the full run, profile one fold. With about 5k documents per query and truncation 100, each query has about 500k pairs per iteration. Confirm the wall-time estimate and check that the installed LightGBM version imposes no per-query row limit.

**A5. The hyperparameter grid is a hidden selection step.**

- "Same 4-point grid" does not say how the cell is selected. If selection uses validation-year performance, A1 gets an objective-specific in-sample pick on the years it is then scored on.
- **Fix:** freeze A1's hyperparameters per fold to A0's selected cell, or select only on the internal purged split. Report the other three cells descriptively.

**A6. The ΔIC_top definition is ambiguous.** Each model's top 10% is a different set of names.

- **Fix:** define it as Spearman IC within each model's own top decile, and also report IC on the union of the two top deciles. Add precision@50, the share of a model's top 50 that lands in the realised top decile.
- Using a sign-only ">0" condition next to the p-value is fine as a guard, but say explicitly that it is a guard.

**A7. Horizon and ledger mismatch (minor).**

- A1 is trained on a 5-day target but scored on the V4 ledger (H = 10, chosen in validation). That is decision-relevant, because V4 is the incumbent, but it disadvantages a sharper 5-day ranker.
- **Fix:** keep V4 as the primary ledger and report V0 alongside it, descriptively.

### Module B findings

**B1. The primary control cannot fail, so it cannot answer the decision question.**

- E019 already showed that C1_POS beats Null B in 100% of runs. Null B-wide permutes symbol identities within (board × liquidity × price < 5) strata, once per fold-year, which destroys the signal.
- Any B that is not actively harmful will beat it. Beating it tells you "the scores matter in a wide book". It does not tell you that the **loser exit adds value** (the stated hypothesis), nor that B beats V4 (the actual decision).
- **Fix:** re-specify the contrasts:
  1. **Primary: B − V4**, paired net excess on the ex-2024-09..11 lens, one-sided stationary bootstrap. This is the decision.
  2. **Mechanism control: B − B-random-exit.** Same entry rule. At each review, exit the same *number* of held names that B exits, but choose them uniformly at random among holdings, with turnover matched. This isolates the value of *which* names leave.
  3. **Sanity check:** B vs Null B-wide (keep it; it must pass).
  4. **Bound:** the EW-ex-bottom-q index, 5-day rebalanced, cost-free and net. At 1M this cannot be built, because ~3,500 names at ~285 RMB each falls below one lot. Treat it as the ceiling that B approximates. This answers Q2: yes, add it.
  5. Also add **B with no exit** (q = 0; replace names only when a score goes missing or the stock delists) as the "buy and hold the initial top-M, slow decay" anchor.

**B2. The mechanism gap: E019's short-side skill is a whole-universe number.**

- EW − D1 = +21.9 bp/d is computed over all names, including lottery and limit-up names (14.5% of D1) that a top-entry book never holds.
- B only captures the short side **conditional on being held**. Its edge is the excess of held names that fall into the bottom q, relative to held names that do not.
- **Fix:** add two cheap descriptive tables to the report. They require no ledger run. Do not use them to retune q, because that would be further spending of the window.
  - An exit-event study: forward 5-day and 10-day excess of held names that cross into the bottom q, compared with those that stay.
  - A score-percentile transition matrix for top-M entrants at 5, 20 and 60 days.

**B3. Prior expectation for the steady state (put it in PREREG).**

- With entry from the top 4% and exit only from the bottom 30%, holdings drift toward middle ranks.
- E019's decile curve gives D4–D7 ≈ −0.2 to +3.5 bp/d gross. The steady-state book's gross excess is therefore plausibly in the low single digits, comparable to or below V4's net +4.4 on the ex lens.
- Writing this down now prevents a weak result from being re-read as a surprise.

**B4. What `decision_v3` actually does (implementation).**

- **(a) The exit threshold is a rank count, not a percentile.** Buffer mode keeps a name if `rank ≤ round(buffer_mult × n)`. The universe size changes over 2022–2024 (roughly 4.6k to 5.1k names), so "bottom 30%" is not a constant `buffer_mult`.
  - **Fix:** either freeze a fixed rank cut (for example, keep if rank ≤ 0.70 × the median 2022–2024 universe size, documented), or implement a percentile exit as a **new wrapper or execution mode outside `decision_v3`**, which must stay unmodified.
  - Add an equivalence test: with M = 50 and the cut set to 100 ranks, the new mode must reproduce V0 bit for bit.
- **(b) There is no equal-weight rebalancing.** Entry sizing is `ticket = cash / empty_slots`. A replacement inherits the exiting name's proceeds plus leftover rounding cash, and winners are never trimmed. With long holding periods, weights will drift a long way from 1/M.
  - **Fix:** declare "no rebalancing, drift allowed" and report effective N (1/Σw²), the maximum weight and the cash share over time. The alternative, a periodic rebalance to 1/M with a minimum trade size, is costly at 5k per name; if you choose it, pre-declare it.
- **(c) Candidates are `ranking[:M]` only.** If the top M are held or blocked, slots stay empty. Report the empty-slot days.
- **(d) Exits from the bottom q face sell blocks.** Low-ranked names include limit-down names. Report sell-block delays, using E019's step 5e table format.

**B5. Lots and the minimum fee at M = 200 and 1M RMB (≈5k RMB per name).**

| Friction | Effect at about 5k per name |
|---|---|
| **Unbuyable names** | Any name priced above 50 RMB cannot fill one 100-share lot. STAR names need 200 shares, so a STAR name priced above 25 RMB is unbuyable; that covers most of STAR. The effective universe is therefore biased against STAR and high-priced names. |
| **Rounding drag** | The expected unfilled amount is about half a lot. At 10 RMB that is about 500 / 5,000 = 10% per entry. Leftover cash pools into later tickets, so expect a persistent idle-cash share of about 5–10%. |
| **Minimum fee** | The 5 RMB minimum binds on essentially every ticket (5 / 5,000 = 10 bp per side). V0, at about 20k per name, paid only 0.20 bp/d of min-fee premium. Expect several times that per unit of turnover. |
| **Surface cell M = 400 at 1M** | About 2.5k per name, so most names priced above 25 RMB are unbuyable. This cell is mostly a friction test, not a strategy. Label it that way. |

- Null B-wide shares these frictions, but V4 does not. The B − V4 contrast therefore needs a **friction decomposition**:
  - B gross with no lots vs B gross with lots vs B net;
  - average cash share;
  - lot skips by board and price bucket;
  - min-fee share of total cost.
- Keep 1M as the primary capital (the user has small capital). The 3M cells show how much of any shortfall is caused by frictions.

**B6. Burn-in and the initial fill.**

- The initial fill buys 200 names at once, and the steady-state composition takes months to form. 2022 results will mostly reflect the initial top-200 cohort.
- **Fix:** report the lenses again excluding the first 60 trading days after each fold start (or after the single start date, if the ledger runs continuously), and state which applies.

**B7. Null B-wide details.**

- Use p = (1 + #{null ≥ observed}) / (1 + B).
- Use B = 200. It is cheap: E019's benchmark of the null-replicate ledger runs (`common/README.md`) gives about 2.9 V4 runs/s, but wide books with 200 names run slower, so profile first.
- Report the turnover and round-trip cost match gate (±15%), as E019 §3.1 did.

### Shared findings (A and B)

**S1. The admission rule for the one-shot test is ambiguous.**

- "Only one design per module (A primary, B fallback)" can be read two ways:
  - (i) per module: the primary cell or nothing;
  - (ii) across modules: A first, then B only if A fails.
- **Fix:** write a gatekeeping order (A → B, with MA separate) and the alpha spending in the test. For example: strict hierarchy at α = 0.05 each, tested only if the earlier one passes; or Holm over the designs admitted.
- Also name the test window and the single metric now, before any run.

**S2. Ex-2024-09..11 lens mechanics.** Use `report.purge_label_window_dates` so that label windows overlapping the excluded months are purged as well as ledger days. State which applies for the ledger lens and which for the IC lens.

**S3. Logging.** Each module counts as one primary in `attempts.jsonl`. Also log A1x, B-random-exit and B-no-exit as declared descriptive cells, so they are not later counted as free looks.

---

## Part 2: L7_MA_DESIGN_v0.1

### Answers to the reviewer questions

**Q1. Is constant exposure at the rule's own mean exposure the right control? Should downside capture be co-primary?**

- **On Sharpe, yes.** Const(ē) is the correct control for timing skill. Note that Sharpe is scale-invariant, so ΔSharpe vs Const(ē) is essentially ΔSharpe vs always-in. The control earns its keep on return, MDD and the drawdown metrics.
- **The user's goal is protection in declines, so add a co-primary drawdown metric, but not daily bottom-10% downside capture.**
  - A rule that acts at t+1 and is driven by a 5–20-day trend cannot react to a one-day crash. Daily capture on the worst days will sit near e_{t−1} and mostly measure noise.
  - **Fix:** make **ΔCDaR(95%) or ΔUlcer index vs Const(ē)** the co-primary, with Holm m = 2 alongside ΔSharpe. Report monthly downside capture (months with sg0 < 0) and the episode table (Module T §3.3 format) descriptively.

**Q2. Is Romano–Wolf over 72 correlated cells adequate?**

- Romano–Wolf is the right tool for statements about the surface. It exploits correlation between cells, provided it uses **studentized** statistics on shared bootstrap indices.
- But it should not gate the pre-registered primary (Finding M3).
- Also, the cell count is wrong (Finding M2).

### Findings

**M1. Execution timing harvests stale-price autocorrelation, which is the critical flaw.**

- The signal uses close t, and exposure earns the close-to-close return of t+1. That means trading at close t, the same instant the signal is computed.
- On an equal-weight basket of the *least liquid* third of the market, the index return is positively autocorrelated because of nonsynchronous trading (stale closes; Lo & MacKinlay, 1990). That autocorrelation cannot be captured by trading.
  - Short-window rules (S = 3 and S = 5, the user's rule) are the most exposed.
  - In the literature, MA timing gains on small and illiquid portfolios (Han, Yang & Zhou, 2013) have been partly attributed to this effect.
- Module T used the same convention. Its null result is unaffected, but a *positive* MA result would be suspect.
- **Fix (primary): trade at the t+1 open.**
  - Return = e_{t−1} × overnight(t → t+1 open) + e_t × intraday(t+1 open → close).
  - This needs sg0 open prices; the panel has `open`, so build them with the same causal weekly basket.
  - If opens are unavailable before 2020, make **apply-from-t+2 close-to-close** the primary instead.
- **Mandatory sensitivity:** one extra day of lag. A finding must survive it.
- **Also report** the lag-1 autocorrelation of sg0 by year, as context.

**M2. The grid count is wrong, and the primary sits on the grid edge.**

- R1 and R3 each have 3 S × 3 L × 2 e_low × 2 index = 36 cells. R2 has 12. That is **84 unique cells**, not 72.
- L = 20 is the smallest L, so the "L ± 1 step" neighbour check is one-sided.
- **Fix:**
  - Use S ∈ {3, 5, 10}, L ∈ {10, 20, 40, 60} with S < L, so the primary has neighbours on both sides.
  - Recount the cells.
  - State whether R2 cells are counted once or once per S in Romano–Wolf. Count them once.

**M3. The inference rule is incoherent.**

- The doc requires raw p < 0.05 **and** a Romano–Wolf-adjusted p < 0.10 for the *pre-declared* primary.
  - A Romano–Wolf adjustment over about 84 cells makes the primary's bar roughly a raw p of 0.002. That is not what pre-declaring a primary is for.
  - It also mixes two-sided testing with a directional hypothesis.
- **Fix:**
  - The primary is a single pre-registered hypothesis: test it **one-sided** (the rule beats Const(ē)) at α = 0.05, with Holm m = 2 across its two co-primaries (M4 / Q1).
  - Use Romano–Wolf (studentized, B = 10,000, shared indices) only for surface claims such as "some cell beats the control".
  - Keep the neighbour-sign and ex-2015 conditions as robustness guards.

**M4. Block length.** The exposure states persist for weeks to months, so a mean block of 20 may understate the variance of ΔSharpe.

- **Fix:** add a sensitivity with mean block 60 (or a Politis–White automatic choice), and report the larger p.

**M5. Nothing in the sample is unseen, and a pass has no route to a test.**

- 2012–2024 is fully observed. Module T already published sg0's annual path and showed that MA200 and 12–1 TSMOM lose to constant exposure (ΔSharpe vs always-in of −0.18 and −0.22).
- "Exploratory family" is the right label. But then the "finding" wording is wrong: a pass on 2012–2024 is a candidate, not a finding.
- **Fix:**
  - Pre-register now a one-shot test of the frozen primary on sg0 in the stock test window (2025-01-01 .. 2026-09-30, per the data-split rules, sealed from 2026-10).
  - The rule is a pure index rule, so the test is cheap and clean.
  - Replace "finding" with "admitted to test".

**M6. Lenses.** Keep full and ex-2015. Add:

- **2016–2024**, so the results are directly comparable with Module T;
- **ex-2024-09..11**;
- **per-year sign consistency** (the number of years in which the rule beats Const(ē)).

2015 alone (sg0 +214%, with a −54% drawdown) can decide any trend rule.

**M7. Costs.**

- 20 bp per unit |Δe| is borderline for selling a slice of a low-liquidity basket: V0's weighted round trip is about 43 bp, so one way is about 22 bp, and pre-2023-08 stamp duty was higher.
- **Fix:** add a sensitivity at 40 bp, and report the cost drag in bp/yr per cell.
- In the V4 overlay, the `decision_v3` exposure band (0.20, forced trim only above e_t + 0.20) means e_low = 0.5 is only partly executed. Report the realised exposure, not the target.

**M8. A random-timing null is missing.**

- Add a stationary-block-shuffled version of the primary rule's own state sequence. It keeps the switch count, the regime-length distribution and the mean exposure, but places the states at random times.
- This answers "is this better than randomly cutting exposure on 25% of days, at the same churn?" It is cheap and descriptive.

**M9. Literature grounding.** Per the literature-first rule, cite the basis and the known failure modes:

- Brock, Lakonishok & LeBaron (1992), MA rules;
- Han, Yang & Zhou (2013), MA timing on volatility-sorted portfolios, strongest in small and illiquid ones, which is exactly where M1 bites;
- Moskowitz, Ooi & Pedersen (2012), TSMOM;
- Zakamulin's work on MA-rule backtest biases.

Note that the sign of an SMA's slope equals the sign of the S-day return. R1 is therefore a dual 5-day and 20-day TSMOM rule, so present it that way.

**M10. Minor points.**

- sg0 drops halted names' resumption returns (because both d and d−1 must be tradable), which smooths the index. It affects the rule and the control alike. Note it.
- State whether R3 also has an S ≥ L exclusion.
- State whether the descriptive SSE and CSI 1000 signals use the 2018-08+ window only.

---

## Highest-priority fixes

1. **MA, M1:** move execution to the t+1 open, or to t+2 close-to-close. Without this, any positive MA result is uninterpretable.
2. **B, B1:** make B − V4 the primary contrast and add the B-random-exit control. Demote Null B-wide to a sanity check.
3. **B, B4 and B5:** specify the percentile exit implementation (outside `decision_v3`, with a V0 equivalence test), the weight-drift policy and the lot/min-fee friction decomposition at 5k per name.
4. **A, A1 to A3:** state the MDE, use linear gain, add the buyable-only A1x and average 5 seeds per arm.
5. **MA, M2 and M3:** fix the cell count and the grid edge, and test the primary one-sided at α = 0.05 with a drawdown co-primary (Holm m = 2). Use Romano–Wolf only for surface claims.
6. **Both docs, S1 and M5:** pre-register the test admission order, the test window and the alpha now.
