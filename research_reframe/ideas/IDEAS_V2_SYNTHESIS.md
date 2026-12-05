# Dream v2 synthesis (architect, 2026-12-04)

**Sources:** `IDEAS_V2_O1.md` (statistical physics, turbulence, jamming), `O2` (ecology, PK/PD, survival analysis), `O3` (growth, optimal stopping, operations research), `O4` (connectomics, genetics, epidemiology), `N1` (adversarial methods, rhythm, side channels). That is 59 ideas in total.

## Cross-report convergence (the strongest signal)
1. **B's levers are the exit and rebalancing, not entry.** This view came from O2, O3 and O1.
   - Average holding is about 67 days (Little's law, from 3.63x turnover).
   - Exited names lose most of their value in the first 10 days, so a 5-day review may be too late.
   - B lets weights drift. That gives up a rebalancing premium (O3: at most about 3 bp/d).
   - The 5 RMB minimum fee is a fixed cost, which calls for (s,S)-style rebalancing.
2. **Drawdown is mainly a common-factor problem** (O2 R5, O3 1.2).
   - B's MDD of −27% is close to the no-exit MDD of −24%, so per-name exit rules cannot fix it.
   - The ceiling has to be measured first.
3. **Cross-stock effects: measure before modelling** (O4 C1/C3, O1 T2/S3, N1 2.3).
   - First run a minute-level lead-lag census: does pair persistence carry over to the next month after removing each name's own lag?
   - Then test collective lead-lag along the size and liquidity axes.
   - Only then fit MF.
4. **Gate metrics** (O3, O1, O2): log-growth, MDD and Calmar should be primary; arithmetic bp/d against EW rewards EW's own daily rebalancing. This was adopted already.
5. **Conditional opening entry must be measured against a ceiling** (O4, O2 R4, O3 2.1). Add an early-failure hazard by minute, already partly covered by the v0.2a ceiling.

## Batch DR (dream-derived tests): all CPU, reuse `common/` and the B ledger; descriptive / candidate
| ID | Test | Source | Primary (frozen) |
|---|---|---|---|
| DR1 | Cost-multiplier band test: B with cost × {0, 0.5, 1, 2, 4} × q ∈ {10, 20, 30, 40, 50, 70}% × M ∈ {50, 100, 200}. Find the log-growth-optimal q* for each cost level. | O3 3.2 | Slope of log(width*) on log(cost); 1/3 means cost-driven, ≈0 means signal-driven. Report the zero-cost optimum. |
| DR2 | Rebalanced B: (s,S) rebalancing to equal weight when \|w−1/M\| > band, band ∈ {0, 25, 50, 100}% of 1/M, minimum-fee aware, capital ∈ {0.3M, 1M, 3M} | O3 1.1+3.1 | Δ log-growth vs drift-B at 1M, band = 50%. |
| DR3 | Cost-aware, age-aware exit (marginal value theorem): exit a held name when rank(held) < rank(best replacement) − hurdle(cost), plus an age-hazard check. Control: random exit matched on age and count. | O2 E1+R1 | Δ log-growth vs B primary; p vs the age-matched random exit. |
| DR4 | Drawdown decomposition of B: share of B's drawdown explained by the sg0 / low-liquidity common factor (regression on factor returns over drawdown episodes). | O2 R5 | Share explained. A ceiling for any exit rule. |
| DR5 | Review interval: B exit review every H ∈ {1, 2, 3, 5, 10} days. Entry/backfill unchanged. | O2 R3 | Δ log-growth for H=1 vs H=5. |
| DR6 | Sibling ranking: C1_POS IC within tight cells (`sw_l1` × size tercile × liquidity tercile) vs between cells; best-sibling long-only book. | O4 G2 | Within-cell IC / total IC. |
| DR7 | Score → log-growth curve: realised log-growth and arithmetic return by score percentile (50 bins), H5. | O2 P1 | Where the log-growth peak sits vs the arithmetic peak. |
| DR8 | Minute lead-lag census (prerequisite for MF): for 2020–2021 discovery, 2022–2024 replication, 5-min bars. Pairwise and group→stock lagged correlation after removing the name's own lag on the market and its group. Persistence of significant pairs month to month; collective lead-lag along the size / liquidity axis. Null: circular time shift. | O4 C1/C3, O1 T2 | Month-to-month persistence of the top 1% of pairs vs null. |
| DR9 | Grossman–Zhou drawdown floor on B: exposure = max(0, (W − αM_t)/W). Compare with a constant exposure pre-set to hit the same MDD. Shuffled-returns control. | O3 1.2 | Δ log-growth at matched MDD. |

**Later (needs design):**
- N1 3.1: TVLA leakage around CB conversion-price cuts and forced redemptions, using cninfo announcements.
- O1 G1: peer-divergence snap-back with versus without an announcement.
- N1 2.3: tail-end underlying move → next-day CB.
- O3 3.4: intraday trading around B's holdings.

## Order
- **DR8 runs first,** because it gates whether the MF real folds are worth GPU time.
- **Then** DR4, DR7, DR1, DR2, DR3, DR5, DR9, DR6.
