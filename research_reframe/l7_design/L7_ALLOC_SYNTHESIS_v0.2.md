# L7 Allocation v0.2 (architect, 2026-12-03; supersedes v0.1; written before any allocation result)

Sources: `reviews/L7_ALLOC_REVIEW_opus.md` and `reviews/L7_ALLOC_REVIEW_gemini.md` (both rated v0.1 "Major revision"), plus the user's rulings:
- weights come from optimisation, never from presets;
- hedging and rotation are separate mechanisms;
- a real hedge needs a real instrument with a solved hedge ratio.

## Rulings
1. **Two separate decisions.**
   - (a) **Risky allocation:** weights over risky assets, summing to 1, long-only. Solved by optimisation.
   - (b) **Cash overlay:** this is timing, already null in Module T. It is not optimised here. Benchmarks: vol-matched (book + cash), and a static average-weight control.
2. **Universe:** disjoint PIT SW-L1 sector baskets. Each basket holds the sector's top-10 by trailing 60-day amount, fixed at the monthly rebuild and drifted buy-and-hold within the month. Costs are charged inside each basket and at the allocation layer, using the ledger cost model (tick half-spread, commission, stamp duty, lots).
   - Exclude day-t suspended stocks only via t−1 information.
   - BIG6 is descriptive only, because it was picked after the fact.
   - No overlapping SW_ALL / CORE / REST combinations.
3. **Factorial design to separate the mechanisms:**
   - Σ input ∈ {none → 1/N, diagonal → inverse-vol, full Ledoit–Wolf}.
   - μ input ∈ {none, industry momentum 12-1 (Moskowitz–Grinblatt), short-term industry reversal 1-month}, both shrunk toward zero with a fixed rule.
   - **Hedge value** = full-Σ − diagonal-Σ at μ = none.
   - **Rotation value** = μ − none at the same Σ. A null shuffles μ across sectors at each rebalance (≥ 500 times).
   - The cost penalty λ is fixed in advance (= the measured round-trip cost).
4. **Book:** the confirmatory track uses **sg0** (the small-cap EW index from Module T) as the stock book for 2015–2024, so there are ~10 years and several regimes. The real C1_POS sleeve for 2022–2024 (V4, V0, ex-BSE) is **descriptive only**.
5. **Primary (one cell, fixed now):** book sg0 + sector universe, W = 120, monthly rebalancing.
   - P1 = Sharpe(full-LW min-variance) − Sharpe(1/N);
   - P2 = Sharpe(momentum-μ mean-variance, LW) − Sharpe(min-variance, LW);
   - stationary bootstrap (mean block 20), Holm m = 2.
   - The surface W ∈ {60, 120, 250} × {weekly, monthly} is descriptive. A finding needs consistency across neighbouring cells and the ex-2024-09..11 sample. MDD is descriptive (single path).
6. **Module H (real hedge, separate):** short IC/IM futures or index puts with the hedge ratio estimated by rolling minimum-variance (W ∈ {20, 60, 120}), EWMA, DCC-GARCH and Kalman; benchmarks are h = 1 and no hedge.
   - Costs include basis/roll carry, margin drag and contract size (min account size reported).
   - **Blocked on data:** CFFEX futures and index-option history. This requires a read-only QMT market-data extension or another source. Until then, the hedge is tested against the CSI 500 / CSI 1000 **index** with a carry assumption reported as a sensitivity curve, clearly labelled as an upper bound.
7. Data ≤ 2024-12-31. Log to attempts.jsonl and the ideas CSV.
