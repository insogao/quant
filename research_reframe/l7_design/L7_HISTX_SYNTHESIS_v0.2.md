# L7 HISTX v0.2 synthesis (I061 + I057). Supersedes v0.1

**Author:** architect, 2026-12-08. Written before any 2013–2021 performance has been computed or viewed.

**Reviews**, all items adopted unless noted:
- `reviews/L7_HISTX_REVIEW_opus.md`: Major, 17 items.
- `reviews/L7_HISTX_REVIEW_gemini.md`: Blocking, 11 items.

**Where the reviews converge**
- The v0.1 Rule 1 collapses to a fixed 2–3% stop.
- The ledger's `due` gate silently blocks overlay exits.
- The MDE gate is self-defeating.
- The placebos don't isolate the mechanism. The i.i.d. P2/P3 placebo even creates forced turnover.
- The replication rule omitted the Full lens.
- NearLimit50 needs common random numbers.
- Prices must be adjusted.

## 0. Protocol

Unchanged from v0.1 §0 (spans, EXEC_v2, portability, benchmarks, cloud CPU execution), plus the following.

**Prerequisite engineering.** The implementer does this before any run, with unit tests, and must keep legacy bit-parity.

1. **`common/exec_v2.py` overlay hook.** Add a flag-gated `overlay_exit(sym, i)` path that bypasses `pos["due"]`. The exit fills at the next open through the normal EXEC_v2 sell blocks.
   - No partial sells: the half-exit variants from v0.1 are dropped.
   - Tests:
     - an exit on day t+3;
     - a limit-down carry;
     - suspension;
     - no exit on t+1;
     - with the overlay off, the output is bit-identical to the legacy run.
2. **Fix the suspension tracking.** Don't advance `seen[sym]` on zero-volume suspended rows. Apply the 60-day stale write-off consistently whether the rows are omitted or zero-filled. Test this on a synthetic 2015-style mass suspension.
3. **Warm-up.** Load from 2011-01-04 and start both books at 2012-10-01. Scoring starts 2013-01-04, which gives a burn-in of about 60 trading days with no cold-start cash shock.
4. **NearLimit50 common random numbers.** Draw u = hash(date, symbol, side, seed). It must be identical across every book, overlay and placebo.
5. **Prices for P1.** All P1 price comparisons use split/dividend-adjusted prices (raw × factor), on a consistent basis within each position's life. Fills stay at raw prices.

## 1. Primaries

Holm runs over **m = 4**. All tests are one-sided in the pre-declared direction (improvement).

### P1a (I061): structural stop overlay
- **Stop.** S = min(5-day low up to t, white line EMA(EMA(C,10),10) at t), on adjusted prices.
  - This is the E053 definition: no clamp, and it uses only information up to t.
- **Trigger.** Close-confirmed: if adjusted close(d) < S for d ≥ t+1, sell at the open of d+1.
- **Lifetime.** The stop is active for the life of the position.

### P1b (I061): no-rise exit, B1 with m = 3
- The entry day counts as day 1.
- If the adjusted close(t+3) ≤ the adjusted entry price, sell at the open of t+4.
- If t+3 is suspended, use the first traded day after it.

### Shared P1 mechanics
- **Overlay scope.** It applies only to entries made after the start, and to positions the rank buffer keeps; the stop persists.
- **Re-entry cooldown.** A name stopped out cannot be re-bought until 5 trading days have passed, i.e. one Module B cycle.
- **Freed slots.** They are refilled at the next Module B rebalance.

### P2 (I057-F1): price floor
- Exclude a stock from *new entries* at t if its raw close(t) < 2.00 RMB.
- Existing holdings are not force-sold: their ranks stay intact, which avoids the `rv is None` liquidation path.
- **Effective span note:** 2015–2017 has very few names below 2 RMB, so this is mostly a 2013–2014 and 2018–2021 test. The number of affected stock-days per year is reported.

### P3 (I057-F2): liquidity floor
- Entry-only exclusion of the bottom decile of the causal amount20 within the day's eligible universe.

## 2. Tests and pass rules

### Statistics
- **Daily book test.** The paired daily net log-return difference (treatment − base) on 2013-01-04..2021-12-31.
  - p_joint = max(p_HAC, p_boot), one-sided.
  - HAC: Newey–West with 10 lags.
  - Bootstrap: stationary, mean block 20, B = 5,000.
- **P1 co-primary (higher power).** A trade-level test: for every position the overlay touches, the realized net log return with the overlay versus the counterfactual hold to the Module B exit.
  - Clustered by entry week.
  - A P1 component passes its statistical rule if **either** the daily book test **or** the trade-level test passes after Holm. Both are reported.

### Pass rules: all must hold
1. **Statistics.** Holm-adjusted p_joint < 0.05, on the daily book test (or, for P1, on either the book or the trade-level test).
2. **Placebo beat.** The treatment beats its placebo distribution (§4) at a one-sided p < 0.10.
3. **ex-2015 lens.** Same sign, t > 1.5.
4. **Geometric.** Δlog-growth > 0 and ΔMDD ≤ +1 pp.
5. **Replication 2022–2024 (a no-reversal gate, since this span is contaminated).** In each of the **Full, ex-BSE and ex-2024-09..11** lenses, the estimate is ≥ 0 and t > −1.
6. **Robustness.** The sign survives VWAP5 (both spans; minute data exists for 2011+) and NearLimit50 with common random numbers.

### MDE
- Before unblinding, estimate the MDE80 in **pp/yr of log-growth** from treatment-blind dispersion over the full 9-year span.
  - For P2/P3, use the realised masks, applied to the base book's return dispersion only, with no means.
  - For P1, use the placebo spread.
- Report the MDE as both pp/yr and IR.
- If MDE80 > 2.5 pp/yr for the daily book test, that test is descriptive-only. For P1 the trade-level test then decides.

## 3. Secondary surface (Romano–Wolf, descriptive; total count stated)

**P1 variants**
- P1a + P1b combined.
- P1a with an intraday trigger: from t+2, fill at min(S, open) on a gap-through.
- A fixed −3% stop, kept as a **control**, not a candidate.
- The wiki entry-candle stop, low(t+1) × 0.98, without a clamp.
- m ∈ {2, 4} for P1b.
- Breakeven at a ∈ {0⁺, 0.5R, 1R}, full exit only.
- A 14:55 check filled at the 14:55–15:00 VWAP, from minute data.

**B1-like split.** P1 applied separately to ranker picks that do and do not satisfy the frozen REARVIEW `C_b_QuietPullbackJ13` condition. This uses no new parameters.

**P2/P3 variants**
- F1 at {1.5, 3} RMB.
- F2 at the bottom quintile.
- F1+F2.
- F1 + P1a.
- Everything also **pre-cost**, which separates a cost saving from a delisting or alpha effect.
- Everything also on the DR11-LiqBal book.

## 4. Placebos (required for pass rule 2)

**P1 placebo**, 500 draws. Per day, force-exit the same number of positions as the overlay did. Match them on days-since-entry and vol20 tercile, with the same cooldown and refill.
- Second variant: draw only among positions currently at a loss.
- This isolates the effect from turnover, cash drag, reversal and a low-vol tilt.

**P2/P3 placebo**, 500 draws.
- Use an entry-only exclusion of a persistent random stock set with day-to-day persistence matched to the real mask, for example a Markov chain fitted to the mask's monthly turnover.
- Draw it among stocks in the top 30% of rank, matched on market-cap decile × vol20 tercile.

**Time-shuffle control (P1a).** Shuffle the *relative* stop distance (entry − S)/entry within each stock, across its entries.

## 5. Reporting

- Report everything listed in v0.1 §5.
- Add **size- and vol-adjusted alpha**: regress the daily difference on the EW microcap-minus-universe spread and on a vol-tercile spread.
- Report the turnover and the cost paid for each variant.

## 6. Order

1. Prerequisite engineering (§0, items 1–5), with tests.
2. A one-full-span profile run of the base book only (no treatment). Report the run time and memory.
3. Freeze `PREREG_HISTX.md` (sha256).
4. A full run on Colab or Kaggle CPU from the Drive mirror.
5. Report.

Never load the full 8.2M × 89 feature matrix: only the predictions, the panel and the labels are needed.
