# L7 Allocation Design v0.1 (architect, 2026-12-03; replaces the cancelled "ballast" task; written before any result)

## The user's correction (2026-12-03)
- A preset split ("70–80% stocks, 20–30% ballast") is arbitrary and not quantitative.
- Allocation weights must be the **output of an optimisation**.
- Hedging (holding something because of its covariance with the book) and rotation (holding something because its expected return is higher now) are different mechanisms and must not be mixed.

## Problem
- **Assets available at each rebalance:**
  - S = the C1_POS stock sleeve (V0/V4 ledger NAV);
  - G_1..G_n = group baskets from `l7/roles` (31 SW-L1 sectors, their core-10 and rest, BIG6);
  - cash.
- **Long-only, sum to 1.** No leverage; shorting is not available in practice.
- **Weights:** w_t = argmax over the feasible set of an objective that uses **only data ≤ t**, re-solved monthly (and weekly as a surface dimension). Turnover cost is inside the objective (λ·|Δw|).

## Separate the two mechanisms (separate arms)
| Arm | Expected-return input | Covariance input | Mechanism tested |
|---|---|---|---|
| A1 min-variance | none | shrinkage covariance (Ledoit–Wolf) over window W | **hedge only** |
| A2 risk parity | none | same | hedge only (robust) |
| A3 mean-variance | μ̂ from role persistence (trailing W-day group excess return, shrunk toward 0) | same | **rotation + hedge** |
| A4 mean-variance, μ̂ = 0 for groups, S's μ̂ from its own trailing IC | — | same | how much to trust the stock sleeve |
| Benchmarks | 1/N over the same assets; S alone; S + cash at the **optimiser's realised average exposure** | — | DeMiguel–Garlappi–Uppal (2009): optimisers often lose to 1/N out of sample |

## Parameter surface (no hand-picked numbers)
- Estimation window W ∈ {60, 120, 250}; rebalance frequency ∈ {weekly, monthly}; risk aversion γ ∈ {1, 2, 5, 10} for A3/A4 (reported as a curve, not picked); shrinkage intensity is Ledoit–Wolf automatic.
- **Verdict:** an arm counts only if it beats both 1/N and "S + cash at equal exposure" on Sharpe **and** MDD across adjacent cells, in the full sample and ex-2024-09..11, and ex-BSE for S.

## Data and period
- Groups: 2019–2024 (from the index data at 2018-08 plus a 250-day warm-up → the effective start is ~2019-09 for W = 250).
- S exists only for 2022–2024 (the validation years), which is short. So:
  - (i) run A1–A3 on **groups only** for 2019–2024 to study hedging and rotation on their own;
  - (ii) include S for 2022–2024.

  State the power limits honestly.
- Never read ≥2025-01-01. Log to attempts.jsonl.

## Module H — proper hedging (added 2026-12-03 after the user's note: hedging means solving for the optimal hedge, not fixing a proportion)
- **Hedge instruments, judged by how well they fit the small-cap book:**
  - CSI 1000 futures (IM; since 2022-07);
  - CSI 500 futures (IC);
  - CSI 300 futures (IF);
  - CSI 1000 / CSI 500 index options (MO, since 2022-07) as a protective put;
  - the long-only defensive basket (BIG6 / role groups). This is only **diversification**, not a hedge, unless its correlation is negative. It is reported separately under that label.
- **Hedge ratio = output of estimation, using data ≤ t:**
  - minimum-variance hedge ratio h* = Cov(S, F)/Var(F) (Johnson 1960; Ederington 1979), static and rolling over W ∈ {20, 60, 120};
  - EWMA;
  - DCC-GARCH (Engle 2002);
  - Kalman-filter time-varying beta;
  - **Benchmarks:** naive h = 1 and no hedge.
- **Costs inside the evaluation:** futures basis / roll carry (IC and IM traded at large discounts in 2022–23, a material cost for a long-stock / short-futures position), margin cash drag, contract granularity (IM ≈ 200 × index ≈ 1M+ RMB notional per contract; report the minimum account size at which the hedge is implementable), and option premia.
- **Metrics:**
  - hedging effectiveness = 1 − Var(hedged)/Var(unhedged) (Ederington);
  - net return, MDD, Sharpe, downside capture;
  - all reported ex-BSE and ex-2024-09..11.
- **Data needed:** CFFEX futures daily (main and continuous contracts, with roll dates) and index option prices, ≤ 2024. Check local availability first; otherwise this is a data request.

## Questions for reviewers
1. Is μ̂ from role persistence a sound return input, or should A3 use a literature estimator (e.g. industry momentum, Moskowitz–Grinblatt)?
2. Is the comparison against 1/N and equal-exposure cash sufficient to separate a real optimisation gain from a mere de-risking effect?
3. With only 3 years of S, what can be concluded?
