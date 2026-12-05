# L7 Module D v0.2: IC → net P&L diagnosis

- **Author:** architect, 2026-12-04.
- **Supersedes:** v0.1. Written before any Module D result.
- **Reviews:**
  - `reviews/L7_DIAG_REVIEW_opus.md`: Minor revision with blocking items.
  - `reviews/L7_DIAG_REVIEW_gemini.md`: Major revision.
- **Approach:** every blocking finding from both reviews is adopted, and the step list merges both reviews' schemas.

## 0. Facts accepted from the reviews
- **`sg0` measures liquidity, not size.** It is the bottom tercile by 20-day mean RMB amount, not by market cap. It is named "low-liquidity tercile" throughout.
- **2023 contradicts a pure small-cap-beta story:**
  - sg0 returned +33.3%;
  - V0 gross was +12.5% and V4 gross was +5.4%.
  - The book's gross return trailed sg0 by 21–28 pp, before any costs.
  - Part of sg0's return may be an uncosted daily equal-weight rebalancing bonus (1-day reversal).
  - Module D must test this. It must not assume it.
- **Volatility drag is about 3.6–5.4 pp/yr.** That is the size of the whole ex-BSE result. For example, V4 ex-2024-09..11 has a positive arithmetic mean but a negative CAGR.
- **The ledger samples sparsely.** `structure="single"` reviews only every H days, and the 2N buffer holds names on stale scores.
- **Exit losses are missing from v0.1.** These are limit-down sell blocks, stale halted holdings and forced exits.

## 1. Rulings

### R1. Contamination guards (blocking)
- **Truncate before deriving anything.** Cut every source to `date ≤ 2024-12-31` **before** computing any label or forward window. Assert the cut on every source:
  - the panel;
  - the factor table;
  - minute and tick data;
  - all metadata.
- **Recompute forward returns from the truncated panel.** Do not use the precomputed `hold_resid5`. A forward window that crosses the end date becomes NULL.
- **Name prediction files explicitly.** Load `fold2023_POS`, `fold2024_POS` and `fold2025_POS` by name, with no glob, and assert `max(date) ≤ 2024-12-31`.
- **Point-in-time (PIT) status fields:**
  - *ST status:* there is no PIT ST history. Use a causal price-limit-band proxy (observed ±5% limit behaviour up to t−1), labelled as a proxy. Never read a static or current ST list.
  - *IPO date:* use the first date the stock appears in the truncated panel.
- **Read tick and minute data by date.** Filter the file list by date before opening any file.

### R2. One tradable object throughout (blocking)
- **Every step from step 2 onward is the same object:** a daily open-to-open return series of a tradable portfolio.
  - Steps 2–3 use a Jegadeesh–Titman overlapping-cohort book: 1/H of capital in each of the last H daily top-N cohorts.
  - Steps 5+ use the `decision_v3` ledger.
- **Two columns at every step:**
  - *excess* over EW_univ, the equal-weighted mean over the label-valid universe under that step's filter (recomputed ex-BSE for the ex-BSE lens);
  - *raw*.
- **Purge by label window.** The ex-2024-09..11 lens drops every signal date whose label window touches those months.
- **The waterfall must close two ways:**
  - the arithmetic reconciliation residual against the actual V0/V4 ledger net must be < 0.5 bp/day;
  - the compounding bridge must reproduce the headline CAGRs within 0.1 pp: V0 +25.0% / −7.6%, V4 +27.7% / −1.5%.
- **The 48 days without signals** are a separate line.
- **Fill timing moves to a parallel audit, D1b,** so the main chain never switches fill price. D1b compares fill prices against the modelled spread + impact, to avoid double-counting. The fill-price legs are open vs open30 / 30-minute VWAP / full-day VWAP, both symmetric (entry and exit) and entry-only.

### R3. Step list (merged)

| Step | Content |
|---|---|
| 0 | Rank and Pearson IC; D1..D10 mean and median curve, by year and fold |
| 1 | Long half (D10 − EW_univ) vs short half (EW_univ − D1) |
| 2 | Top-N cohort book, N ∈ {10, 20, 50, 100, 200, 500}, plus marginal rank slices 1–20 / 21–50 / 51–100 / 101–200 / 201–500 |
| 3a | Entry feasibility using `decision_v3.is_buy_blocked`, with 5% blocks (ST proxy) and 10%/20%/30% blocks split out; report both drop-the-slot and backfill-from-rank-51+ |
| 3b | Halt survivorship: replace valid-only labels with the unconditional first-tradable-exit open return, honouring limit-down sell blocks |
| 5a | Ledger, zero cost, `structure="sleeves"`, no buffer, no lots, H ∈ {5, 10} |
| 5b | `structure="single"` across all H start phases: mean, [min, max], and the realised phase |
| 5c | + 2N buffer (and the V3 swap rule) |
| 5d | + lots, 1M RMB, skipping names above 200 RMB, idle cash from no backfill. Must equal cost-free V0/V3/V4 exactly |
| 5e | Exit feasibility: limit-down retries, stale halts, `missing_score` exits (count, mean loss per event, share per year) |
| 5f | Holdings-weighted vs equal-weighted excess of the same holdings (weight drift) |
| 6 | + full cost model, split into commission / minimum-fee premium / stamp duty / tick spread / impact |
| 7a | + EW_univ drift → raw arithmetic return → −σ²/2 bridge → headline CAGR |
| 7b | Orthogonalised decomposition `r = α + β_mkt·r_mkt + β_liq·(r_sg0L − r_mkt) + β_bse·r_bse⊥ + ε`; betas on a trailing 120-day window, out of sample; α gross and net, per year |

`r_mkt` is the CSI 1000 (from local index data). `r_sg0L` is the ledger-matched sg0 (R5).

### R4. Order-independent attribution
- **Shapley value across five ledger toggles,** giving 2⁵ = 32 runs. Channels are ranked by Shapley value. The sequential losses are also shown. The five toggles:
  1. feasibility (3a + 3b + 5e);
  2. review sampling (5b);
  3. buffer (5c);
  4. lots and cash (5d);
  5. costs (6).
- **Ranking uncertainty.** A paired stationary bootstrap (mean block 20, ≥ 2000 replicates) gives P(channel is largest).
- **Significance.** Holm correction across the channels.

### R5. Nulls and benchmarks (blocking)
- **Null A (uniform within-day shuffle, B ≥ 200).** Used only for steps 2–3 and 5a.
- **Null B (persistence-preserving, stratified, B ≥ 100 full ledger runs).** Permute symbol identities once per fold within board × liquidity tercile × price<5 strata.
  - This keeps score autocorrelation, buffer retention, turnover and segment mix.
  - Assert that the null's turnover and mean round-trip cost are within ±15% of C1_POS.
- **Dumb-score books.** Run the same ledger on simple ranks:
  - (a) low liquidity / small size;
  - (b) 5-day reversal;
  - (c) (a) + (b).
- **Ledger-matched sg0 (`sg0L`).** Run sg0 through the same V0/V4 ledger (≥ 50 random 50-name draws from sg0 each review). The daily-EW sg0 is shown next to it, to size the rebalancing bonus.

### R6. D2, segments
- **Within-segment analysis.** Compute within-segment IC and within-segment top-N cohort books for:
  - board;
  - liquidity tercile;
  - price < 5 and price above the 95th percentile;
  - ST proxy;
  - IPO age.
- **Marginal rank buckets** per segment, with the short tail shown for symmetry.
- **Segment shares.** Report the between-segment vs within-segment share of IC.

### R7. D3, decay
- **Primary object:** the non-overlapping 1-day marginal forward excess α(k) of the top-N by score age k = 0..20, for N ∈ {20, 50, 100}.
- **Hold-period returns:** the H ∈ {1, 3, 5, 10, 20} curve is derived from α(k).
- **Break-even horizon:** solved from the cumulative α(k) against round-trip cost. It is not cost ÷ excess.
- **HAC errors:** Newey–West with lag ≥ max(H, 6), with effective N shown.
- **Family-wise null:** a max-statistic across cells from Null B.

### R8. D4, concentration
- **Measures that work when P&L is near zero:**
  - leave-top-k-out Sharpe and CAGR, for k = 1%, 5% of days and of names, and for 2024-09..11;
  - L1-normalised contribution shares, on both raw and excess returns.
- **Comparator:** Null B. Never a bootstrap of the observed series.

### R9. Statistics
- **Minimum detectable differences.** For every year and lens split, state up front the minimum detectable difference in bp/day at 80% power.
- **Full grids only.** Grids are reported in full; a single best cell is never reported.

### R10. Governance (blocking)

**Decision map.** PREREG.md freezes this map with a sha256 hash before any computation. Each branch fires only if its channel group meets all three conditions:
1. a Shapley share ≥ 40% of total loss (= the step-2 N=50 gross excess minus the step-7a net);
2. P(largest) ≥ 0.6;
3. a Holm-significant loss.

| Order | Condition | Next design |
|---|---|---|
| 0 | **Gross-ceiling gate.** Recoverable ceiling = (feasible, halt-unconditional top-50 excess within the two liquid terciles, ex-BSE) − (stamp duty + commission + tick half-spread). If this is ≤ 0 on ex-2024-09..11 (HAC t < 1) | Route to A, whatever else holds |
| A | Signal shape (steps 1–2) dominates, or the gate fails | Top-tail target: top-k classification or a top-weighted rank loss |
| B | Feasibility and survivorship (3a, 3b, 5e) dominates | Entry and exit rule design |
| C | Ledger sampling and mechanics (5b–5d, 5f) dominates | Staggered sleeves structure |
| D | Costs (6) dominates | Cost-aware trading or a longer horizon |
| E | Beta (7b) dominates and α_net > 0 (HAC t > 2) | Module H hedging with futures |
| D2 flag | Full-universe top-50 gross excess has t > 2 but within the liquid terciles (ex-BSE) t < 1 | Label the model a liquidity/BSE bet; this attaches to any branch |
| — | No branch fires | Report "no dominant channel"; the architect brings it to the user |

**Constraints on what Module D may decide:**
- Module D picks a **coarse branch only.** It never picks tuned numbers such as N*, H*, a price cutoff or a segment exclusion.
- Excluding BSE is allowed only on grounds that existed before the data was seen (investor eligibility). It is never allowed because of the Oct–Nov 2024 episode.
- At most 1 primary design + 1 fallback go to the one-shot test.
- V4 stays the selected execution variant. Module D does not re-select.

**Recording the window as spent.**
- attempts.jsonl records that 2022–2024 is now spent for design discovery.
- The downstream redesign must be validated on 2015–2021 history where the pipeline allows, or frozen on theory alone.

### R11. Hygiene
- Run on CPU. Use `D:\quant\.venv\Scripts\python.exe`. Write output to `D:\quant\research_reframe\l7\diag\`, writing PREREG.md before any computation.
- Log E019 as `fits=0`, with `selection_dof` listing what follow-ups may consume.
- Add idea I022, "the IC → net P&L gap".
- The report opens with the waterfall returns table, broken out three ways: full / ex-BSE / ex-2024-09..11.
- Do not touch `D:\quant\qmt`.
