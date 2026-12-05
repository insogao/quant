# L7 CONF v0.1: confidence heads, minimal tests (I042)

- **Author:** architect, 2026-12-04. Written before any result.
- **Source:** the user's layered multi-head proposal (macro, stock, short-term and causal-check heads, with a probabilistic soft loss and confidence-based sizing).
- **Scope:** this round tests only the two pieces that existing evidence has not already refuted. Using the macro head as a direction filter is timing, and timing has failed five times: T, MA, bdyn, DR9 and the DR11 cash test.
- **Rules:** use `common/` (read the README first); data ≤ 2024-12-31; never touch `D:\quant\qmt`.
- **Metrics:** log-growth, MDD and Calmar are primary. Annualise with 242 days; per-year figures are actual calendar-year returns.
- **Lenses:** three lenses plus per year. 2022–2024 is spent, so results are descriptive or candidate-only.

## C1: an uncertainty head ("is a narrower predicted interval worth more than the score alone?")
**Model**
- LightGBM quantile regression at α ∈ {0.1, 0.5, 0.9} on winsorised `hold_resid5` (1/99% per day).
- Reuse the Module A A0 pipeline: the C1_POS features, folds 2023/2024/2025 → validation 2022–2024, and the frozen A0 hyperparameters. Change only the objective. 3 seeds.
- The point score stays the frozen C1_POS prediction.

**Width**
- w = q90 − q10.
- Residual width ŵ: for each day, the cross-sectional OLS residual of rank(w) on rank(vol20), rank(size proxy) and rank(amount20). Without this, the width just re-labels the low-vol effect.

**Checks and tests**
- **Calibration:** empirical coverage of [q10, q90] on the validation years, overall and by vol tercile. Target ≈ 80%; descriptive.
- **T1 (primary, cross-sectional).**
  - Take names in the top score decile and split them by ŵ tercile.
  - Statistic: daily paired (narrow − wide) cost-free H5-sleeve excess over EW_univ, plus the log-growth difference.
  - Inference: HAC6 / stationary bootstrap, ex-2024-09..11 lens, two-sided α = 0.05. State MDE80.
- **T2 (book, secondary).** B primary rules with the entry/backfill ranking changed to z = rank(score) − λ·rank(ŵ).
  - λ = 1 is frozen; λ ∈ {0.5, 2} are descriptive.
  - Compare with B primary.
  - Control: a random-skip book that removes the same number of top candidates at random (≥ 200 replicates).
- **Mechanism:** the correlation of ŵ with future realised idiosyncratic volatility, and with the probability of a limit-down or a −9% day.

## C2: IC predictability ("does ex-ante market state predict how well the ranking works?")
**Target**
- The daily cross-sectional RankIC of a signal against `hold_resid5`.
- **Leakage guard:** IC_t is known only after t+6. A forecast made at t may only train on ICs whose label window ended at or before t (a purge of at least 6 days).

**Two-stage, so the spent years are not the discovery set**
1. **Discovery on fresh data (2012–2021).** Use a pre-declared proxy signal, the 5-day reversal −rank(ret5) within the low-liquidity-weighted universe, built from `daily_ext_2011_2019` plus the panel. Its daily IC is the target.
2. **Confirmation (2022–2024).** Apply the frozen stage-1 model, with no refit of the feature set, to the C1_POS daily IC.

**Features** (≤ t close, pre-declared)
- EW-market 20-day realised vol (Nagel 2012);
- 5-day breadth;
- cross-sectional dispersion of 20-day returns;
- market amount z-score (20 / 250 days);
- 5-day limit-down share;
- EW 5-day and 20-day returns;
- small-minus-large 20-day return;
- the signal's own lagged realised IC, the 20-day mean ending ≥ 6 days before t.

**Model.** Walk-forward expanding ridge, refit monthly, with α chosen inside the training window. Minimum of 500 training days in stage 1.

**Primary test**
- Out-of-sample Spearman correlation between predicted and realised daily IC, with HAC SE.
- Gate: t > 2 in stage 1 (2014–2021 OOS) **and** a positive correlation in stage 2.

**Economic translation (descriptive; must beat the matched control)**
- Exposure e_t ∈ {0.6, 1.0}: 0.6 when the predicted IC is in the bottom tercile of its trailing 250 days.
- Apply it to B primary and to the CB top-10 book (CB transfer lens).
- Compare with a constant exposure at the rule's own mean ē. Null: a circular shift of the state sequence (≥ 60 days, ≥ 1,000 replicates).

## Explicitly not in this round
- A full four-head network. Build it only if C1 or C2 passes; it would face the same effective-sample limits as MF.
- A rule-based "causal check head". Hand-written vetoes are either timing (refuted) or another fitted layer.
- Macro, northbound-flow, fundamental and Dragon-Tiger data. None of it exists locally as history.

## Questions for reviewers
1. Is the residual-width construction enough to separate "uncertainty" from the known low-vol / low-liquidity effects?
2. Is the C2 purge correct for overlapping 5-day labels? Is the proxy-signal discovery a valid way to avoid reusing 2022–2024?
3. Is the economic translation in C2 fair, given that long-only books mix market beta with the IC?
