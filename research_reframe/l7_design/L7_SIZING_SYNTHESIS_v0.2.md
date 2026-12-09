# L7 SIZING v0.2 synthesis (I070). Supersedes v0.1

**Author:** architect, 2026-12-08. Written before any result.

**Reviews**, both adopted:
- `reviews/L7_SIZING_NOISE_REVIEW_opus.md`: Blocking.
- `reviews/L7_SIZING_NOISE_REVIEW_gemini.md`: Blocking.

**Where the reviews converge:**
- A percentile-isotonic μ is constant within a year, so it cannot time anything.
- Diagonal Kelly saturates the caps.
- The MDD pass branch is untestable and a forking path.
- The Stage 0 gate is misaligned and too permissive.
- Costs and horizon are mismatched.
- v0.1 dropped the user's 2026-12-08 correction. **Restored:** discrete Kelly on win rate p and payoff ratio b under the actual exit rule.

## 0. Structure

The study now has two independent legs.

**Leg A (sizing, fully invested).** Same names, same exits as the base book; only the weights change. This isolates sizing.

**Leg B (exposure / cash).** Only the total invested fraction changes. Leg B runs as a primary only if Stage 0 passes. If Stage 0 fails, Leg B counts as **failed** (m stays fixed) and is reported descriptively.

**Execution:** EXEC_v2 fills.

**Fees, primary:** the user schedule
- commission 0.85‱ per side, no minimum;
- historical stamp duty (0.1% until 2023-08-27, 0.05% from then on);
- transfer fee;
- `decision_v3` spread and impact.

**V0 is re-run on the identical fee schedule.** The canonical EXEC_v2 fees are a lens.

**Cash yield:** 0.

**Spans and data**
- Discovery 2014–2021, using hist L1 predictions. 2013 is calibration-only.
- Replication 2022–2024, as a no-reversal check, with calibration history from 2013–2021 out-of-sample predictions.

## 1. Kelly inputs: user's p/b under the real exit

**Trade definition.** A trade is one base-book (V0) holding: entry at the t+1 open, exit by the Module B rule (the model's rank buffer). Price stops are not used; E056 falsified them.

**Buckets.** Calibration cells are formed from:
- **score decile within the top-100 by raw L1 score**, using the raw score value rather than the percentile, so the magnitude can vary from day to day;
- × the **vol20 tercile**;
- 10 × 3 = 30 cells.

**Statistics per cell**, using **gross** realized trade returns (winsorised at 1/99%):
- p = the share of trades with return > 0;
- b = the mean winning return / the mean |losing return|;
- with shrinkage toward the all-cell pool, k = 50 trades.

**Fit rule.** Refit quarterly, walk-forward. Only trades whose exit date is before the refit date are used (strict purge).

**Kelly fraction.** f\*_cell = p − (1 − p) / b.

**Costs.** Costs are applied outside the calibration, with stock-specific causal costs:
- the entry hurdle is the full round trip;
- for positions already held, only the sell cost counts, since the entry cost is sunk.

## 2. Leg A primary (A1): Kelly-shaped tilt, fully invested

**Weights**
- Each held name gets w_i ∝ max(0, f\*_cell(i) − c_i), then normalised so that Σw = 1.
- The cap is 3% and the floor 0.25%. Excess above the cap is redistributed pro rata.
- A name with f\* − c ≤ 0 gets a weight of **0**, and the freed weight is reallocated. That is the pass line within the book.

**Pre-unblinding degeneracy report.** This uses no returns: the share of weights at the cap, the share at 0, the weight HHI, and the mean number of names.
- If more than 50% of the weight sits at the cap or at 0 on average, switch to a 1/2 tilt toward equal weight (w = 0.5·EW + 0.5·Kelly). This rule is pre-declared.

**Controls**, reported, and A1 must beat both:
- V0 EW, which holds the same names;
- inverse-variance weighting on the same names.

## 3. Leg B: exposure

**Single pre-declared driver**
- O_t = the weighted mean of (f\*_cell − c) across the base book's names on day t.
- It is time-varying through the raw-score magnitudes and the quarterly refits.
- Exposure e_t = clip(O_t / O_ref, 0.3, 1.0), where O_ref is the trailing 250-day 80th percentile of O, causal.

**Stage 0 (descriptive gate, no portfolio returns)**
- O_t must predict the next non-overlapping 5-day V0 return on 2014–2021.
- Required, all of:
  - Campbell–Thompson out-of-sample R² ≥ 0.005, from an expanding origin;
  - Clark–West HAC t ≥ 1.96;
  - same sign ex-2015;
  - ≥ 5 of 8 years positive.
- Other predictors (mkt_state, dispersion, N2) form a non-gating diagnostic table.

**B1 (if the gate passes):** the Δlog-growth of the A1 weights × e_t vs `Const(ē)` (the A1 weights at constant mean exposure).

**B2 (if the gate passes):** the ΔUlcer index (the RMS of drawdown depth), again vs `Const(ē)`, using a block bootstrap with a one-sided p-value.

## 4. Tests

**Primaries:** A1 (Δlog-growth vs V0), B1 and B2. Holm with **m = 3**.

**Statistic:** one-sided p_joint = max(p_HAC, p_boot).
- HAC uses 10 lags.
- The stationary bootstrap uses block length 20 and B = 5000.

**Pass rules: all must hold**
1. Holm p < 0.05.
2. Same sign ex-2015.
3. Calmar does not get worse.
4. For B1/B2: beat the **exposure-shuffled control**, i.e. the e_t series block-permuted and applied, with one-sided p < 0.10.
5. No reversal in 2022–2024, in all three lenses (Full, ex-BSE, ex-2024-09..11): estimate ≥ 0 and t > −1.

**Secondary surface (Romano–Wolf, descriptive)**
- Shrinkage k ∈ {20, 100}.
- Cap ∈ {2%, 5%}.
- The model exit at gross μ < −sell-cost (sunk-cost-aware) versus the base rank-buffer exit.
- **Add-on-dip:** rebalancing to target (tops up names that fell but still have f\* > c) versus drift.
- N2 and L1+N2 average scores.
- The exposure clip floor ∈ {0, 0.5}.

## 5. Reporting

- Returns table: log-growth, MDD, Calmar, Sharpe, Ulcer, turnover, mean/min exposure.
- Per year, and for the drawdown windows 2015-06..09, 2016-01 and 2018.
- Compare against V0, EW_Universe and EW_MicroCap.

## 6. Order

1. Build the trade ledger for V0, both spans, with the user fee schedule.
2. Fit the walk-forward p/b cells.
3. Degeneracy report and the Stage 0 table. Then freeze PREREG_SIZING (sha256). The degeneracy and Stage 0 outputs are computed from calibration data and O_t only, never from the evaluation portfolio returns.
4. Full run on cloud CPU, sharded by leg or variant.
