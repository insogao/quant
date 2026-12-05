# L7 v1.0 Synthesis (architect, 2026-12-03; supersedes L7_DESIGN_v0.1; written before any L7 results)

Reviews: `reviews/L7_REVIEW_opus.md` and `reviews/L7_REVIEW_gemini.md`. Both rate v0.1 "Major revision". The rulings below adopt every finding both reviews agree on.

## 0. Facts accepted from the reviews (≤2024 data)
- C1_POS has beta 1.01 to the EW market, and 86% of its holdings are in the bottom liquidity tercile (sg0). Timing it = timing small caps.
- The −37% MDD is a single episode (2023-02-13..2024-02-07). Most of 2024's return falls in Sep–Nov 2024 (~45 days).
- The cost drag (~13.9–19 pp/yr, 32x turnover) explains 2022–23 more than the absence of timing does.
- `decision_v2.py` always invests all cash (`:140`). There is a 5 RMB minimum fee, and lots are 100/200 shares, so daily exposure trims are expensive.
- SW-L1 PIT has 38 codes and taxonomy breaks on 2014-02-21 and 2021-07-30. The QDC daily data contains B-shares.

## 1. Rulings
| # | Ruling |
|---|---|
| 1 | **New order: cost-aware execution first** (Module E, idea I016). It shares a ledger rewrite with exposure control. |
| 2 | **Module T primary moves to 2016–2024 walk-forward** on an **EW small-cap (sg0) index**, trained on 2011+ market data only. The 2022–2024 C1_POS × e result is **descriptive**, shown with and without 2024-09..11. |
| 3 | **T model:** a logistic / ridge model with ≤8 pre-declared market-state inputs; no GBM. Exposure map (user ruling 2026-12-03: holding is allowed to drop all the way to cash in down markets; no daily rebalancing of all 50 names): e = round_to_quarter(clip(2·p̂ − 0.5, 0, 1)) ∈ {0, 0.25, 0.5, 0.75, 1} (p̂ = probability that the next-20-day sg0 return exceeds 0). The target changes only when it moves ≥0.25. Exposure is reduced by not reinvesting sale proceeds; forced trims only when actual exposure exceeds the target by more than 0.2. Evaluation also reports downside capture and MDD in market-down periods. Controls: B0 always-in; **constant-exposure e ≡ ē**; B1 vol-managed; B2 MA200; B3 TSMOM. Primary metric: Sharpe difference vs the e ≡ ē control (stationary bootstrap, mean block 20). MDD is descriptive. This re-opens the downgraded P0-4 idea under an explicit architect override (the user requested timing, I013). |
| 4 | **Module X primary restored to G2 − G1** (the frozen L5 primary). Additions: a G1b control (learned soft-group pooling); a second planted effect that only pairwise attention can detect (pair-specific lead–lag), alongside the existing industry-mean effect; internal purged 10% early stopping (never on validation); per-day rank-MSE loss; training rows matched to C1_POS. Stacking vs C1_POS is secondary. This overrides L6 Ruling 10 (R3 after R2) at the user's request (I012). |
| 5 | **Module P step 1** tests exactly the lag the feature uses: the payoff of triggers in t−25..t−6 predicting the payoff of triggers at t. Data 2011–2021 only. **Stop rule:** continue only if at least 2 patterns show a pooled rank correlation >0 with HAC t > 2. P4 (limit-up) is dropped, because S4 saw test-year data. Plain SW-L1 industry momentum is added as a baseline. |
| 6 | **Module P step 2:** compact features, ≤10 in total (the trailing payoff of each pattern the stock triggered today, market + industry). Comparison arm: C1_POS + 6 market-state features. Primary: (C1_POS + PATMOM) − (C1_POS + MKT6). |
| 7 | **One combined Holm family m = 3** across the module primaries (T, X, P), on `ex_open_limit`. `all` is secondary. Module E is descriptive with a pre-declared selection rule (below). |
| 8 | **Data:** exclude B-shares; map SW-L1 to the 2021 taxonomy where a one-to-one mapping exists, otherwise flag it; report the industry statistics separately for each taxonomy era. |

## 2. Module E — cost-aware execution + exposure-ready ledger (I016; CPU; first)
- New ledger `decision_v3.py` (do not modify v2). Target holding value = e·NAV/N. Exposure is reduced first by **not reinvesting** sale proceeds; positions are force-trimmed only beyond a band of 0.2·e. Lot and minimum-fee aware.
- Pre-declared execution variants (C1_POS predictions, validation 2022–2024):
  - V0 = v2 reproduction (must match R0 to <0.1 pp);
  - V1 = rank buffer widened to 3N;
  - V2 = Gârleanu–Pedersen partial adjustment toward the target (trade rate 0.3/day);
  - V3 = trade only if the incoming score beats the outgoing one by more than the round-trip cost converted to rank units;
  - V4 = H10 holding.
- Selection rule fixed now: the highest net Sharpe on 2022–2023 (not 2024). 2024 is reported as a pseudo-out-of-sample year. The selected variant is noted as validation-selected; the final verdict comes from the one-shot test-year check.

## 3. Execution
- Now: E (CPU), X (GPU, profiling gate first).
- After the daily data build: P step 1, T, and the I014 descriptive.
- Every fit goes to attempts.jsonl and the ideas/experiments CSVs.
