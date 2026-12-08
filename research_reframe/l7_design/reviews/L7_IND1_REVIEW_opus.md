# L7 IND1 v0.1 review (Opus, independent, 2026-12-07)

Reviewed: `l7_design/L7_IND1_DESIGN_v0.1.md`. Also checked `README.md`, `common/README.md`, `cb_research/panel/build.py` and `enrich.py`, `l7/cbx/REPORT.md`, `l7/lead/REPORT.md`, `l7/nnopt/REPORT*.md`, and `ideas.csv` rows I028, I030, I040 and I043.

## Verdict: **Major revision**

- **A** (audit) can start once items 5 and 6 are fixed.
- **D** can start once item 4 is fixed.
- **B is blocked** until items 1–3 are fixed. As written, its central input (strike as of t, including resets, plus call status) does not exist point-in-time in our data.
- **C** needs item 7 before it counts as a new test rather than a re-run of I028/I040/I043.

## Blocking items

### 1. There is no point-in-time conversion price with resets, so the B1 strike leaks or is wrong.

**Evidence.**
- `l7/cbx/REPORT.md` says `bond_conversion_price_history` holds only the initial conversion prices, with no downward-reset (下修) events.
- `enrich.py` explicitly forbids using an implied conversion price.
- The only other candidate is `SWAPPRICE` from `eastmoney_valuation`. That vendor table is post-computed, and nobody has checked whether it is point-in-time.

**Why it matters.**
- Downward resets happen exactly after the stock has fallen.
- With a stale strike, parity, premium and σ_imp are wrong on the days that matter most for a crash filter.
- If instead a backfilled vendor strike is used, it leaks the reset before its announcement.

**Fix.**
- (a) Build a reset-event table from cninfo announcements: board proposal date, shareholder-meeting date and effective date. Join it as-of the announcement date. Also add a `reset_proposed` state flag, because the CB reprices at the proposal, not at the effective date.
- (b) If (a) is not feasible, validate `SWAPPRICE` against 30 or more hand-checked resets. Its change date must equal the effective date, never an earlier one. Use it only if it passes.
- (c) Otherwise, restrict B to bond-days with no reset in the trailing or next 60 days, and state that this cut uses future information. In that case B is descriptive only and cannot be a trading test.

### 2. The B1 exclusions cannot be implemented point-in-time.

**Evidence.** In `build.py`, `redemption_announced_asof`, `redemption_progress`, `reset_progress` and `rating_asof` are all NaN by design. `remaining_balance` is filled only from `balance_history.parquet`, if that file exists. `SYFE` is only an unverified candidate.

**Fix.**
- Replace "call-announced status" with a causal trigger counter computed from stock closes and the point-in-time strike: the number of days in the last 30 with close ≥ 130% × strike. Exclude bond-days where the count is ≥ 10. Do the same for the put trigger (70%) in the last two years of life.
- Use only the verified `remaining_balance`. Where it is missing, keep the name and flag it; do not use `SYFE`.
- Use issue-date rating only if it comes from the prospectus. The `rating` field in `bond_terms` is a snapshot.

### 3. B needs a defined estimand, and as specified B3(c) cannot be run over 2018–2024.

**Evidence.**
- `L1_expanding_M` predictions exist only for 2022–2024 (36 months; see `nnopt/REPORT.md`).
- So the Module B ledger (B3c), the orthogonal IC (B3a), and the A2 "before/after 2020-08-24" split for ChiNext names all lack data before 2022.
- "Purged time-block CV, 5 blocks over 2018–2024" is therefore undefined for (a)-orth and (c).

**Fix.** Pre-declare the following:
- (a)-raw IC and (b) run over 2018–2024.
- (a)-orth and (c) run over 2022–2024 only, with 3 annual blocks.
- The A2 ChiNext split uses raw labels and the equal-weight benchmark, not L1_expanding_M.
- Add a power pre-check for (c), before any outcome is seen: the share of Module B position-days that sit in CB issuers, and the expected number of positions changed per day at exclusion levels 5/10/20%. If fewer than about 0.5 positions per day change, (c) is underpowered and is dropped, not run.

## Non-blocking items

### 4. D has a mechanical bid–ask / closing-noise bias.

If the stock close carries transient noise ε, then r_res = r_CB − Δ·r_stock contains −Δ·ε. The stock's T+1 close-to-close return contains −ε. This creates a spurious positive "lead" even when no information flows.

**Fix.**
- Make the **T+1 open-to-close** (or T+1 VWAP-to-close) return the primary outcome. Keep close-to-close as secondary.
- Add the stock's own r_t, and r_t × |r_t|, as controls.
- Run a placebo that measures stock returns ending at 14:30 on day t.
- Double-cluster by day and stock.
- Measure Δ with a 60-day regression lagged one day, so it is not fitted on day t.
- Exclude bonds inside the call-trigger window from item 2.

### 5. A1–A3 are incomplete for small-cap inflation.

Add the following:

**ST and delisting rules**
- A point-in-time ST/*ST flag. `st_proxy` is a proxy, and the 5% limit regime depends on the true flag.
- Delisting-arrangement period rules: a 10% limit, and no limit on the first day.

**Suspensions**
- Entries blocked on halted names.
- Positions frozen and valued at stale prices; report the P&L of positions stuck through a halt.

**Code and name changes**
- BSE code migrations to 920xxx and pre-2021 NEEQ codes, checked for duplicates and gaps.
- Name/code changes treated in A1 as survivorship.

**Small-capital costs**
- Minimum commission of 5 RMB per order.
- The transfer-fee change on 2022-04-29.
- Lot size of 100 shares (200 for STAR) and the resulting rounding.
- These matter more for this user than capacity does.

**Limits and IPOs**
- Limit-price tick rounding, and open-auction spread costs on BSE and microcaps (ask-side slippage of at least half the spread).
- IPO regimes: the main-board first-day 44% cap before 2023-04, and the 5-day no-limit window for ChiNext/STAR.

**A1 worst case**
- Pre-declare X ∈ {50%, 90%} in the A1 worst-case bound.

### 6. The A3 direction is wrong and too lenient.

**Problems.**
- A "one-price limit-up" test misses opens at the limit that are not one-price, where a queued buy usually does not fill.
- The sensitivity runs in the wrong direction. The risk is overfilling, not underfilling.

**Fix.**
- Block a buy if the open is ≥ limit − 1 tick, and block a sell if the open is ≤ limit-down + 1 tick.
- For the sensitivity, fill orders whose open is within 1% of the limit with 50% probability, and report the Δlog-growth.

### 7. C is too close to I028/I040/I043, and the protocol sentence does not cover it cleanly.

**The problem.** The limit-up infection plus the sector-follower prediction is the family already tested on 2022–2024: daily lead features hurt in I028, and limit-up leaders were null in I040/I043. Under the 2026-12-07 rule, C does not clearly count as "never tested on 2022–2024".

**Fix.** Make the new element (the epidemic state) the only thing tested:
- Use a nested test. The primary measure is ΔIC of R_t **beyond** two baselines:
  - theme 1- and 3-day residual return;
  - today's infected count and share.
- Use C only if R_t adds something beyond plain theme momentum.
- Count I028/I030/I040/I043 in the reported family. State that C's 2022–2024 evidence is partly non-blind.
- Residualise only on market and size. Residualising on the SW industry removes the theme signal when theme = SW industry.
- Also record a construct-validity caveat: SW L2/L3 is a poor proxy for the concept boards that drive A-share contagion, so a null on SW does not falsify contagion.

### 8. R_t is unstable on themes with 8 members.

I_t is a small integer and the denominator is often 0.

**Fix.**
- Use the Cori et al. gamma-posterior estimator with a pre-declared prior and a 5-day window.
- Require Σ w·I ≥ 3.
- Report themes with ≥ 15 members as the primary set.
- For the Hawkes variant, pre-declare the kernel and the fitting window ≤ t.

### 9. The BS implied vol has meaning only after cross-sectional adjustment.

Under BS with a European call and T ≤ 6, σ_imp mixes several things:
- the soft-call cap, which pushes σ_imp down for in-the-money names;
- the reset option, which pushes it up for out-of-the-money names;
- put clauses;
- credit risk in distressed names (the 2023–2024 defaults, which a flat 4%/6% floor misprices);
- the market-wide retail premium (I017: 18% → 39%).

**Fix.**
- Each day, regress σ_imp cross-sectionally on parity, remaining years, premium, log(balance) and a credit proxy such as price < 100 or floor gap. Use the residual.
- Restrict to parity 80–130, remaining years > 1.5 and price < 130.
- Add a mandatory comparator: a premium-residual signal with no option model. If σ_imp-resid does not beat it, the pricer adds nothing.
- Use T = remaining years, not min(·, 6).
- Treat the option as non-exercisable before `conversion_start`.

### 10. Multiple testing is understated.

**The problem.** m = 4 hides the inner forks:
- B: 3 signals × 2 floors × 3 exclusion levels × (a or c);
- C: 2 maps × 2 estimators;
- D: 2 Δ methods × 2 outcomes.

The "(a) or (c)" pass rule adds even more.

**Fix.**
- Name one primary per family:
  - B: S1-resid, own 4% floor;
  - C: SW-L2, renewal estimator;
  - D: rolling Δ, open-to-close outcome.
- Run Romano–Wolf across the inner grid as a secondary analysis.
- Apply Holm across families with m = 5, counting B-a, B-b, B-c, C and D.

### 11. The pass thresholds are uneven.

**B(c).**
- MDD comes from a single path, and 2 points is within noise for a 2022–2024 ledger.
- Require the null percentile for **both** ΔMDD and Δlog-growth (a joint rank).
- Require the pass at ≥ 2 of the 3 exclusion levels, not at any one.

**B(a).** t > 3 in 4 of 5 blocks is fine. Correct for overlapping labels with HAC lag ≥ 5.

**All tests.**
- Require the sign to hold in the **ex-2024-09..11 and ex-BSE lenses**, given the baseline-fragility record.
- Raise C's cost sensitivity to 0.3% and 0.5% round-trip, because hot names carry wider spreads.

### 12. The controls need tightening.

- The "t+5 lag placebo" is confusingly specified. Replace it with two checks:
  - (i) the signal lagged by 1 day should give about the same result (stale robustness);
  - (ii) a strike-perturbation leak test: recompute σ_imp using the conversion price known 20 days later. If results improve materially, the pipeline is sensitive to strike timing and item 1 is unresolved.
- Keep the within-day issuer shuffle.

### 13. B0's coverage rule will flip partway through the sample.

There are fewer than about 200 issuers per day in 2018–2019 and about 400–500 in 2022–2024. Pre-declare that B is a crash filter for the whole sample if the 2018–2024 average is below 300. Do not switch by year.

### 14. Minor points.

- Embargo: use ≥ 10 days for 5-day labels and ≥ 8 days for C's 3-day labels. Spell this out per test.
- Pre-declare r as the 1y CGB with an as-of join.
- Add the dividend yield q, taken as the trailing 12-month dividend divided by price, point-in-time.
- Survivorship for B: CB issuers that later defaulted or delisted (for example 搜特 and 蓝盾) must be present through their last trading day. Tie this to A1.
