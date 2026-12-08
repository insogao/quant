# L7 IND1 v0.1: data audit, CB-implied volatility, theme contagion, CB→stock lead (I047–I050)

- **Author:** architect, 2026-12-07. Written before any result.
- **Source.** An independent Claude planning agent that saw no code, logs or results (2026-12-07). Its proposals were mapped against `ideas.csv`.
  - Already covered: minute microstructure features, limit-up leaders (I028/I040/I043), timing (I013/I038), window ensembles (NNOPT).
  - New: items B, C and D below.
  - Traps: item A.
- **User confirmation (2026-12-07):** the user has BSE and STAR permissions, so both stay in the tradeable universe. ex-BSE remains a robustness lens.

## Data protocol (amended 2026-12-07; quote verbatim in every report)

- These are new decisions, never tested on 2022–2024. They may use **2020–2024 (or the longer daily history) as development data**, with purged, embargoed time-block CV for any choice. Use embargo ≥ label horizon + 5 trading days.
- Required sentence in every report: "2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions."
- Data ≤ 2024-12-31 for stocks. 2025-01..2026-09 is the untouched stock test set. Sealed ≥ 2026-10.
- CB daily data may use 2007..2024 under the same cap.
- Never touch `D:\quant\qmt`. Use `common/` and `cb_research/panel` loaders.
- Metrics: log-growth, MDD, Calmar, 242-day annualisation. Lenses: full / ex-BSE / ex-2024-09..11, plus per year.
- **Benchmarks (new standing rule):**
  - CSI300, CSI500 and CSI1000;
  - an equal-weight portfolio of the tradeable universe, with the same eligibility, t+1 open entry and the same costs;
  - a bottom-quintile-by-amount "microcap" proxy.
  - Report excess log-growth, IR, beta and excess-curve MDD.

## A. Data-integrity audit (I047, blocking for B–D; CPU)

**A1. Survivorship.**
- Count delisted A-shares 2016–2024 that are present in the daily and minute panels, and check that their final trading days (including the delisting-arrangement period) are in the data.
- Compare against an independent list of delisted codes, built from the symbol universe's first and last dates.
- If delisted names are missing, quantify the effect: re-run the L1_expanding_M Module B ledger with and without the names, if possible. Otherwise bound the bias with an analytic worst case: assign each missing name its last observed price drawn down by −X% at its known delisting date.

**A2. Rule-regime breaks.** Verify that the ledger and labels apply the correct rules by date:
- ChiNext 20% limits from 2020-08-24;
- STAR 20%;
- BSE 30% (and NEEQ-select before 2021-11-15);
- ST 5% limits on main board (changed for ChiNext/STAR);
- new-listing no-limit days;
- stamp duty 0.1% → 0.05% from 2023-08-28;
- registration-system main-board listings from 2023-04.

Then report the L1_expanding_M IC and Module B results split by regime: before/after 2020-08-24 for ChiNext names, and before/after 2023-08-28 for costs.

**A3. Limit fill realism.** Confirm that the ledger refuses buys at a one-price limit-up open and sells at a limit-down. Report the count of blocked orders per year and the P&L sensitivity if blocked buys were instead filled.

- Output: `l7/ind1/AUDIT.md`.
- Any FAIL that changes Module B log-growth by > 1 point per year triggers a re-baseline note on E045/E046 before B–D proceed.

## B. CB-implied volatility as a stock signal or crash filter (I048; CPU)

**B0. Coverage.**
- How many stocks have ≥ 1 live CB per day, 2018–2024? Report the coverage of the tradeable universe and the size/liquidity profile.
- If coverage < 300 names per day on average, B runs as a crash filter only.

**B1. Pricer.**
- CB value = bond floor + conversion call. Use Black–Scholes on the conversion option, with:
  - spot = stock close;
  - strike = conversion price (as of t);
  - T = min(remaining years, 6);
  - r = 1y CGB or a constant 2.5%, pre-declared.
- Solve for implied volatility σ_imp from the CB close minus the floor.
- The bond floor source (`eastmoney PUREBONDVALUE`) is post-computed and unverified. Run a sensitivity check with an own floor: discount coupons at a rating-agnostic flat 4% and 6%.
- Exclude:
  - names in redemption or call-announced status;
  - conversion premium < 5% or > 100%;
  - price > 200;
  - remaining balance below a floor;
  - names where σ_imp fails to solve.
- Point-in-time hygiene:
  - conversion price as of t, including resets;
  - redemption and reset status as of t;
  - no snapshot rating.

**B2. Signals.**
- S1 = σ_imp − realised vol20 of the stock;
- ΔS1 over 5 days;
- σ_imp z-score vs its own 60-day history.

**B3. Tests on the CB-issuing stock subset**

| Test | Measures |
|---|---|
| (a) Alpha | Daily rank-IC vs `hold_resid5`; orthogonal IC vs the L1_expanding_M score |
| (b) Crash filter | P(stock in the bottom 5% of 5-day residual returns) by signal decile. Logistic with HAC-clustered SE |
| (c) Economic | Module B ledger with a pre-registered exclusion grid: exclude the top {5, 10, 20}% of the filter score among CB-issuers only. Report Δlog-growth / ΔMDD / ΔCalmar against the same-count random-exclusion null (B = 200) |

- Use purged time-block CV, 5 blocks over 2018–2024.
- **Pass:**
  - (a) orth IC t > 3 in ≥ 4/5 blocks with the same sign; or
  - (c) ΔMDD improves by ≥ 2 points with Δlog-growth ≥ −0.5 point and exceeds the 95th percentile of the random-exclusion null.
- **Controls:**
  - shuffle σ_imp across issuers within the day → must be null;
  - a lag-placebo using σ_imp from t+5 (the leak detector) must not be used in the trading test.

## C. Theme contagion R_t (I049; CPU)

**C0. Theme map.**
- Only PIT `sw_l2`/`sw_l3` industries are available; no concept-board history exists.
- Also build data-driven clusters from 60-day residual minute-return correlation, re-estimated monthly with only data ≤ t (DR8 machinery).
- Two maps; report both.

**C1. Infection event.** A name is infected on day d if it closes limit-up, or if its residual return is > 2σ(60-day) with amount > 2 × its 20-day median.

**C2. R_t.**
- Renewal-equation estimate per theme with a fixed serial-interval kernel (geometric, mean 2 days, pre-declared): R_t = I_t / Σ_s w_s I_{t−s}, smoothed over 3 days.
- Compare with a Hawkes branching-ratio variant.
- Themes need ≥ 8 members.

**C3. Signal.** For uninfected members of themes with R_t > 1 and rising (ΔR_3 > 0): predict T+1..T+3 residual returns. Exit signal: R_t crosses below 1.

**C4. Tests.**
- Event-level mean T+1..T+3 residual return vs a matched random-uninfected-same-day control. Match on size and liquidity tercile and on ret5.
- Monotonicity across R_t quintiles in **both** 2020–2022 and 2023–2024.
- Then, as an add-on feature, ΔIC vs L1_expanding_M via purged CV.
- **Fills:** entry at t+1 open, excluding names at a one-price limit-up open.
- **Pass:** a monotone quintile pattern in both halves, the matched-control Δ t > 3 net of 0.2% round-trip, and the feature ΔIC > 0 with t > 2 in ≥ 4/5 blocks.
- **Prior:** low, because of the I028/I040/I043 failures. This is a cheap falsification; there is no extension budget if it fails.

## D. CB→stock lead (I050; CPU; cheap)

- Residual r_res = CB return − Δ·stock return, with Δ from the B1 pricer or a rolling 60-day regression (both pre-declared).
- Daily panel regression of the stock's T+1 residual return (open-to-close and close-to-close separately) on r_res(t). Clustered by day, 2018–2024.
- Report by year and outside 2021–2022 (the double-low mania period).
- **Pass:** t > 3, with the same sign in ≥ 5/7 years, and survives exclusion of 2021–2022.

## E. Order and budget (~1 day CPU)

1. A (audit).
2. D, the cheapest.
3. B0/B1 pricer with unit tests (a put–call sanity check; the implied volatility recovers a known σ on synthetic CBs).
4. B2/B3.
5. C.

- Holm across the four primary pass decisions (B-a, B-c, C, D): m = 4.
- Everything is candidate-level. Anything passing would become a pre-registered entry for the 2025-01..2026-09 test, together with the NNOPT blend.
- Log I047–I050 and E048+ to the CSVs and `attempts.jsonl`.

## Questions for reviewers

1. Is the BS-on-conversion-option implied volatility meaningful enough for A-share CBs, given call/reset clauses and the forced-conversion dynamics?
2. Are the infection definition and serial-interval kernel reasonable? What is missing to make C a fair test rather than a re-run of I040?
3. Are the audit items A1–A3 complete? Is anything else likely to inflate small-cap backtests?
4. Are the controls sufficient against leakage, especially for PIT CB terms?
