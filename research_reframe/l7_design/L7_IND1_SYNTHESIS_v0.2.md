# L7 IND1 v0.2 synthesis (I047–I050). Supersedes v0.1

- **Author:** architect, 2026-12-07. Written before any result.
- **Reviews:**
  - `reviews/L7_IND1_REVIEW_opus.md`: Major, 14 items;
  - `reviews/L7_IND1_REVIEW_gemini.md`: Blocking.
- **Where they converge (all adopted):**
  - the CB terms are not point-in-time (PIT) as specified;
  - BS implied vol needs cross-sectional neutralisation and must beat simple baselines;
  - D has a mechanical close-noise lead;
  - C overlaps I028/I040/I043 on 2022–2024;
  - audit A is incomplete;
  - m = 4 undercounts the tests and the pass rules are miscalibrated;
  - the data spans don't match what exists (CB PIT data starts in 2020; L1 predictions only cover 2022–2024).

## 0. Protocol (verbatim in every report)

- The amended data rule applies.
- Required sentence: "2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions."
- **Hard date cap.**
  - Every stock and CB query pushes down `<= 2024-12-31`.
  - `cb_research/config.py` defaults `END='2026-09-30'`, so override it, and also cap `all_last` in `panel/build.py`-style code.
  - Add an assertion test that fails if any loaded frame has a date > 2024-12-31.
  - Never touch `D:\quant\qmt`.
- **Users stay in universe.** BSE and STAR are tradeable (the user has the permissions). ex-BSE is a lens only.
- **Benchmarks (standing):** CSI300, CSI500, CSI1000, equal-weight tradeable universe (same eligibility, t+1 open, same costs) and an equal-weight amount20-bottom-quintile proxy. Report excess log-growth, IR, beta and excess-curve MDD.
- **Multiplicity.** Each study freezes **one primary spec**. Holm runs over the primaries (A is an audit, not a test).
  - Primaries: B-a, B-c, C, D, so m = 4.
  - All other declared specs are reported in a Romano–Wolf family per study, and the total spec count is stated.
  - Pass rules must also hold in the ex-BSE and ex-2024-09..11 lenses: same sign, t > 2.

## A. Data-integrity audit (blocking for B–D, and possibly re-baselining E045/E046)

**A1. Survivorship**

- **Delisting roster.**
  - Build it from sources that do not depend on the panel itself:
    - the local CB/stock terms databases' `delisting_date` fields, where present;
    - any exchange delisting list already on disk.
  - If none exists, log a data request in `cb_research/DATA_REQUESTS.md` (no account registration; no 403 bypass) and fall back to a last-trade-date roster, labelled circular.
- **Coverage.** Report the count of 2016–2024 delistings found in the daily and minute panels, and whether their final days, including the delisting-arrangement period, are present.
- **Stale positions.** The ledger runs with `stale_days=None`, which freezes a halted or delisted name at its last price, so the loss is 0%.
  - Run Module B for L1_expanding_M and B1_50_50 (StdB and LiqBal) with `stale_days=60`, applying haircuts of {0, −50%, −90%} at forced exit.
  - Report Δ log-growth / MDD.

**A2. Rule regimes**

Verify that the labels, the ledger and `at_limit` handle each of these by date:
- ChiNext 20% from 2020-08-24;
- STAR 20%;
- BSE 30%, and NEEQ-select before 2021-11-15;
- ST 5% on the main board;
- new-listing no-limit days;
- 302* codes;
- registration-system main-board IPOs (2023-04+);
- stamp duty cut to 0.05% from 2023-08-28.

Run the split analysis only where predictions exist (2022–2024): the stamp-duty break, plus per-board results. The ChiNext 2020 break is reported as a data check only.

**A3. Limit fills**

- Block buys at a one-price limit-up open. Block sells only at a **one-price limit-down open**. A limit-down close with intraday liquidity is allowed but flagged.
- Report blocked counts per year, and the P&L sensitivity of filling the blocked orders at the limit.

**A4. Auction, ST and penny stocks**

- Report the open-auction amount relative to the order size at 1M RMB.
- Attribute P&L to ST names, sub-2-RMB names and the bottom amount decile.

**Re-baseline rule.** If any item changes Module B log-growth by more than 1 point a year, publish a re-baseline note on E045/E046 before B–D.

Output: `l7/ind1/AUDIT.md`.

## B. CB-implied volatility (I048). Data span 2020-01..2024-12 only

**B1 PIT terms (mandatory)**
- **Conversion price** from `cb_research/prem/pit_conversion.py` (causal; validated against JSL resets).
- **Call-progress** from `prem/call_counter.py`, the mechanical counter computed from stock closes.
- **Bond floor (primary):** own causal calculation. Discount the prospectus coupons, using `issue`-time terms only, at a flat {4%, 6%}, pre-declared. The primary is 5%. The eastmoney `PUREBONDVALUE` floor is a sensitivity only.
- **Balance:** use only PIT `issue_scale`. Remaining balance is not used.
- **Rating:** prospectus rating only.

**Eligible CBs**
- Parity in [85, 125].
- Call-progress < 0.5.
- No call announcement detectable causally. If it can't be detected, rely on the call-progress filter.
- Price ≤ 200.
- Remaining T ≥ 0.5 years.

Report the non-solve rate, by year and by the stock's subsequent 5-day return decile, to detect censoring bias.

**B2 Signal (one primary)**
- Primary: **σ_imp_neut**, the cross-sectional residual of log σ_imp on log parity, remaining years, log issue_scale and the stock's RV20, regressed each day.
- Secondary, in the Romano–Wolf family: the 5-day change, and a model-free "abnormal premium" (the premium residual on parity and T).

**B3 Tests**
- **Baselines B-a must beat:** −RV20 and the abnormal-premium residual. In-sample means the CB-issuer subset.
- **B-a (alpha):**
  - Primary statistic: the pooled daily orthogonal rank-IC of σ_imp_neut vs `hold_resid5`, net of −RV20, the abnormal premium and the L1_expanding_M score (that score exists only in 2022–2024; for 2020–2021 use no-L1 orthogonalisation and report it separately).
  - Use a purged CV over 5 time blocks with embargo h + 5 for any fitted step.
  - **Pass:** pooled HAC t > 3, and the same sign in ≥ 4/5 blocks.
- **B-c (crash filter / economics):**
  - Run on a **CB-issuer sleeve**: an equal-weight top-q sleeve of the L1-ranked CB-issuer stocks, M = 20, 2022–2024. Using the full 100-stock book would be underpowered.
  - First report how many Module B positions are CB issuers.
  - Exclude the top 20% by σ_imp_neut.
  - Compare against random same-count exclusion, B = 1000.
  - **Pass:** the ΔCalmar percentile is > 95%, and Δlog-growth ≥ −0.5 points.
- **Controls:**
  - shuffle σ_imp_neut across issuers within each day; the result must be null;
  - assert that no feature uses data after t.

## C. Theme contagion (I049). Reclassified: discovery 2011–2019, replication 2020–2024

C asks the same family of question as I028/I040/I043 on 2022–2024. So the **primary test runs on 2011–2019 daily data (`daily_ext`)**, which no one has looked at for this question. 2020–2024 is replication, descriptive only.

**Design**
- Themes: PIT `sw_l2`, plus correlation clusters built from 60-day *daily* residual returns, re-estimated monthly from data ≤ t only.
  - Daily, not minute, because minute data does not exist before 2020.
  - Do not residualise on the industry that defines the theme.
- **Infection on day d:** limit-up close, or a residual return > 2σ60 with amount > 2 × its 20-day median.
- **R_t:**
  - primary: the Bayesian renewal estimator (Cori et al. 2013) with a gamma prior and a 7-day window, serial interval geometric with mean 2;
  - Hawkes is secondary.
- Themes need ≥ 8 members.

**Primary contrast (incremental only)**
- Target: next-3-day residual return (T+1 open entry) of uninfected members.
- Regress on R_t, controlling for:
  - theme ret3 momentum;
  - today's infected count and share;
  - the stock's own ret5;
  - size and liquidity terciles.
- The primary coefficient is R_t's incremental effect.
- Exclude names at a one-price limit-up open. Use a 0.2% round-trip cost in the event P&L.
- Cluster by day and theme.

**Pass**
- R_t's incremental t > 3 on 2011–2019.
- Same sign in both 2011–2015 and 2016–2019.
- Same sign on 2020–2024 replication, with t > 2.

There is no extension budget if it fails.

## D. CB→stock lead (I050). 2020–2024

- **Lagged hedge ratio:** Δ from the B1 pricer at t−1. Alternative: a 60-day rolling regression ending at t−1.
- r_res(t) = CB ret(t) − Δ_{t−1} · stock ret(t).
- **Outcome:** the primary is the stock's **T+1 open-to-close** residual return. Close-to-close is secondary, and labelled as contaminated by microstructure noise.
- **Controls:** the stock's own ret(t), ret5, and overnight gap(t+1), plus industry-day fixed effects.
- Two-way clustering by day and stock.
- **Pass:** t > 3; the same sign in ≥ 4/5 years; and the result survives excluding 2021–2022.

## E. Order and budget

1. **A**, then a gate review: the architect reads AUDIT.md before B–D.
2. D.
3. B1 pricer, with unit tests:
   - BS recovers a known σ on synthetic CBs;
   - the floor is monotone in the rate;
   - the date-cap assertion fails on dates past 2024.
4. B2/B3.
5. C.

- CPU only, polars 10 / POOL 8.
- Log I047–I050, the E-numbers and every fit to `attempts.jsonl`.
- Everything is candidate-level. A pass becomes a pre-registered entry for the eventual 2025-01..2026-09 test.
