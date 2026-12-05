# Review of L7_DIAG_DESIGN_v0.1 (Module D: IC → net P&L diagnosis)

Reviewer: Opus 5.5 (independent sub-agent), 2026-12-03.
Read: the design doc, `dataset.py:add_labels` (and `suspect_action` construction), `decision_v3.py` (PolicyV3, `run_ledger` signal/review/exit logic), `decision_v2.py:at_limit/fees`, `l7/e/REPORT.md`, `l7/alloc/REPORT.md`, `l7/x/v12/STAGE1_REPORT.md`. I read no data and ran nothing.

## Rating: **Minor revision**, with blocking items

Module D asks the right question: where the IC goes between the label and net P&L. It is cheap, and it is honestly labelled as diagnosis on years already seen. Fix six things before running it: findings **F1–F4, F7 and F12**.
- As written, steps 0–4 are on a label/cohort basis and steps 5–7 are on a NAV basis, so the waterfall will not add up.
- The shuffled null is mis-specified for a model with a structural size/BSE tilt and persistent scores.
- The step that turns the diagnosis into a decision is not pre-registered. That step is the main contamination risk.

---

## Answers to the reviewer questions

**Q1. Is the ordering right, and is any channel missing?**
The ordering is broadly right, from the label towards execution. But it is a sequential attribution, so each step's "loss" depends on the order (F3). Eight channels are missing or only implicit:
- halt and label-validity survivorship (F5);
- false entry blocks from the 5%/10% union rule (F6);
- exit feasibility, meaning limit-down and halt exits (F7);
- review-day sampling and buffer staleness (F4);
- cash and lot drag (F8);
- variance drag from arithmetic to compound returns (F9);
- the mismatch between the label's equal weighting and the book's holdings (F10);
- the universe-mean drift itself, i.e. what the EW small-cap universe earned (F11).

**Q2. Is the shuffled-score null enough?**
No. A daily i.i.d. within-day permutation has two problems:
- **It destroys score persistence.** The null book turns over far more than the real book, so its cost line is not comparable.
- **It destroys the model's structural tilt** (board, size, price, liquidity), so it does not represent "mechanical P&L given what the model systematically holds."

Replace it with two nulls:
- a persistence-preserving null;
- a characteristic-matched null.

Add a third, a factor-only "dumb score" benchmark (F12).

**Q3. Contamination risk for the one-shot test?**
Yes, moderate and avoidable. The risk is not Module D itself. It is the next design choosing its label, horizon, segment filter or entry rule from a 2022–2024 surface that V4 selection has already used.

To contain it:
- Pre-register the decision map with numeric thresholds.
- Cap the number of candidate designs carried forward.
- Count every parameter read off D2/D3 as validation-tuned.
- Hard-gate the date filters at the file-listing level, including tick/minute files (F13, F14).

---

## Findings

### Blocking

**F1. The waterfall mixes units and bases, so the steps are not comparable.**
- Steps 0–4 are cross-sectional label statistics: overlapping 5-day `hold_resid5` per signal date.
- Steps 5–7 are daily NAV returns from a ledger that reviews only every H days.

Dividing a 5-day label by 5 does not give a daily P&L series, and overlapping labels are not a tradable portfolio.

*Fix:* Build every step from step 2 onward as a **daily return series of a tradable portfolio**. Use the Jegadeesh–Titman overlapping-cohort construction: 1/H of capital in each of the last H daily top-N cohorts, entered at t+1 open and exited at t+1+H open, marked to market daily from adjusted opens.
- Steps 2–4 are then the same object as steps 5–7, minus mechanics and costs.
- Report a **reconciliation residual**: the sum of step losses vs the actual ledger net. It must be within a stated tolerance, e.g. under 0.5 bp/day. If it is not, there is an unmodelled channel.

**F2. Define the excess benchmark exactly and consistently at every step.**
"Universe mean" differs by step:
- in the label: EW over label-valid names, including names that open at the limit and BSE;
- in steps 3+: EW over buyable names;
- in the ex-BSE variant: the universe with or without BSE?

*Fix:*
- Fix one benchmark for the excess column: the EW mean over the **label-valid universe on the same filter as the step**, with ex-BSE recomputed on an ex-BSE universe.
- Carry a second **raw** column at every step, not only at step 7. The book's raw P&L is (universe drift) + (excess); see F11.
- For the ex-2024-09..11 variant, purge by `label_end`: drop signal dates whose label window touches the excluded months, not just the calendar days.

**F3. Sequential attribution depends on the order.**
Feasibility, fills, horizon and costs interact:
- costs scale with turnover, which depends on H and the buffer;
- fill timing changes which names are blocked.

*Fix:*
- Report each channel as (a) its sequential loss in the stated order and (b) its marginal loss when toggled alone from the full model. Or use a Shapley average over the five ledger-side toggles: feasibility, fills, mechanics, costs, H. That is only 2⁵ = 32 cheap ledger runs.
- Rank channels by the Shapley value, not by the sequential step.

**F4. A missing channel sits between steps 2 and 5: review-day sampling and buffer staleness.**
`run_ledger` with `structure="single"` reviews only on `(i−first−1) % h == 0`. So 4 of every 5 signal days (9 of 10 for V4) are never used. The 2N buffer keeps names ranked 51–100 on scores that can be up to H days old. The label-level top-N excess (step 2) uses every day's fresh top-N.

*Fix:* Insert a step between 4 and 5:
- (5a) the same cohort portfolio, but rebalanced only on review days;
- (5b) plus buffer retention.

This separates "the signal decays" from "the ledger samples it sparsely." It also tells you directly whether `structure="sleeves"` (staggered cohorts, already implemented) recovers value. D3's score-age axis is the right complement.

**F7. Exit feasibility is not in the waterfall.**
`ex_open_limit` is entry-only. Losses from exits are absent:
- the ledger's one-price lower-limit sell retries (78 blocked sells for V0);
- halted holdings carried at stale prices (`stale_days=None`);
- `missing_score` forced exits.

These are typically the worst names, with left-tail, consecutive limit-downs. That matters in 2024, around the April 2024 delisting reform and the January–February 2024 micro-cap crash.

*Fix:* Add an explicit step "exit at the scheduled open vs the realised exit" and attribute P&L from blocked or delayed exits separately. Report:
- the count;
- the mean loss per event;
- the share of the step-7 residual it explains, per year.

**F12. Redesign the null (expands Q2).**
Use three controls, each run through the full waterfall, raw and excess:
1. **Persistence-preserving null.** Apply one random permutation of symbols to the score vector and hold it fixed for a block of days (e.g. 20), or circularly shift scores across symbols within a stratum. Score autocorrelation, and so turnover, then match the real book. Use ≥ 200 replicates, matching turnover within ±10%.
2. **Characteristic-matched null.** Permute within strata of board × size quintile × liquidity tercile × price<5, so the null book has the same structural tilt as the real top-50. Real minus this null isolates selection skill within tilt from "being a micro-cap book." That is the D2 question, asked at the portfolio level.
3. **Dumb-score benchmarks.** Run the same ledger on ranks from (a) small size alone, (b) 5-day reversal alone, (c) size + reversal. If these take most of the gross excess, the IC is largely known-factor exposure, and the cost-matched sg0 comparison under-states this.

Also run the null through step 7 (beta), not only 2–6. Report the real book's percentile, and the null distribution of *each step's loss*, not only of the final P&L.

### Important

**F5. Halt and label-validity survivorship.**
`hold_resid5` is null whenever the 6-session window has a gap (a halt; `day_id` is the global market index) or a `suspect_action`. The IC and steps 0–2 therefore drop exactly the names that halt after selection. The ledger still holds them.

*Fix:*
- For every top-N signal-day pick, record whether the label is valid.
- Report the share of top-50 picks with a null label, by year and board.
- Report their realised ledger outcome: resumption gap, stale carry, eventual exit.
- Report the IC recomputed with the realised exec return imputed for null-label picks. Use ledger-consistent resumption prices; do not interpolate.

**F6. False entry blocks from the ST-unknown limit rule.**
`at_limit` uses the union `[5%, 10%]` for main-board names because historical ST status is unknown. Any non-ST main-board name that opens at exactly +5% is blocked. Strongly ranked names are likely to gap up, so this is a non-random, possibly material loss.

*Fix:* In step 3, report how many top-N entry blocks hit at the 5% level vs the 10% level, and the forward excess of the 5%-only blocked names. This also means:
- **D2's "ST status" segment has no point-in-time data.** Either drop it, or proxy it with a declared rule, e.g. a 5% limit band observed in the past. State that it is a proxy.
- It is a known data gap to log.

**F8. Cash and lot drag is merged into "mechanics."**
The synthetic test shows mean actual exposure of about 0.95–0.97 at e_t = 1. On a book with ~30% volatility in a strongly up period, 3–5% idle cash is a visible channel. It comes from:
- 100/200-share lots;
- the 5 RMB minimum commission;
- small-lot skips (40 for V0);
- cash held back while sells are pending.

*Fix:* Split step 5 into lots and cash, buffer, and H, each reported on its own.

**F9. Variance drag is unaccounted.**
The waterfall is in arithmetic bp/day, but the headline numbers (+25%, −7.6%) are compound annualised. At σ ≈ 27–33%, σ²/2 ≈ 3.6–5.4 pp/yr. That is the same order as the whole ex-BSE result.

*Fix:* Add a final line converting the arithmetic net mean to compound return, so the waterfall ends at the reported headline numbers.

**F10. Label equal weighting vs book holdings.**
- The label weights every name in the top-N equally, every day.
- The book enters equal-weight but then drifts with prices; the buffer keeps winners and the H-day hold leaves losers in.
- Lot rounding makes weights non-uniform for high-price names.

*Fix:* At step 5, compute the holdings-weighted excess using actual ledger weights (`qty × open / NAV`) against the same names' labels. Compare this with the EW excess of the same holdings, so the weighting effect is its own line.

**F11. Decompose step 7 with fixed, pre-declared factors and exposures.**
A "β·sg0 + β·market" regression estimated per year in-sample can hide noise in the residual.

*Fix:*
- Pre-declare the factors: market (CSI All-Share or the EW universe) and size, using sg0 as the size proxy and a cost-matched sg0.
- Estimate betas on a rolling, out-of-window basis (e.g. trailing 120 days), so the residual is not fitted in-sample.
- Report the universe EW raw return per year next to it.

The existing reports already show beta(sg0) ≈ 1.0 and correlation 0.84–0.93 for V0/V4. The prior is that "raw ≈ small-cap beta + small residual." Module D should state that prior and test against it, not rediscover it.

**F13. Statistical inference for overlapping horizons and multiple cells.**
- **HAC lags.** With overlapping H-day returns, HAC lags must be ≥ H, plus a cushion. For H = 20 on about 720 days there are only about 36 effective observations.
  - *Fix:* Use Newey–West with lag = max(H, 6); or Hansen–Hodrick; or non-overlapping sub-sampling as a cross-check.
  - Report effective N next to every t-stat in D3.
- **Ranking the losses.** The output ranks channels by point estimate. Two channels within about 1 SE of each other should not be declared ordered.
  - *Fix:* Bootstrap the ranking itself with a stationary block bootstrap (mean block of 20, ≥ 2000 replicates, paired across steps). Report P(channel k is the largest).
  - The decision map (§"What decision this feeds") should fire only if P(largest) ≥ 0.6 and the loss is significant after Holm across the roughly 8 channels. Otherwise report "no dominant channel."
- **Too many cells.** D2 and D3 produce many cells: 5 × 5 × 3 in D3, and segments × N in D2. Per the parameter-surface rule, show the full grid with a family-wise null (max-statistic across cells from the F12 nulls), never a single best cell.
- **Year-level noise.** Splitting by year (236–242 days) with the ex-BSE/ex-2024 variants leaves very wide SEs, and the 2024 numbers are dominated by one regime. State the minimum detectable difference in bp/day for each split up front, as the alloc report did.

**F14. Contamination controls (expands Q3).**
1. **Pre-register the decision map before running**, with numeric triggers. For example: "if the Shapley share of top-tail loss (steps 1–2) is ≥ 40% with P(largest) ≥ 0.6, the next design is a top-k classification label; else …" Freeze it with a sha256 hash, as with alloc's PREREG.md.
2. **Cap the follow-up candidates.** At most one primary next design, plus one fallback, goes to the one-shot test. Log E019 as `fits=0` but with `selection_dof` recording which D2/D3 parameters (H, N, segment filter, entry time) the follow-up may consume.
3. **Treat anything read off D3 (best H, half-life) or D2 (segment exclusion) as validation-tuned.** In particular, excluding BSE because of the Oct–Nov 2024 episode is hindsight. Allow segment exclusion only on ex-ante grounds:
   - liquidity or capacity;
   - investor-eligibility rules (BSE and STAR need 500k RMB of assets plus experience for retail access, a real feasibility constraint for a small account worth stating as such);
   - or literature.
   Record which ground applies.
4. **Data guards.**
   - Assert `pred.date.max() ≤ 2024-12-31` on each `fold*_POS.parquet`. `fold2025` validates 2024; confirm it has no 2025 rows.
   - For step 4's tick and minute data, filter **file paths by date before opening**, not after loading.
   - Do not compute anything (e.g. universe statistics or normalisation) on data loaded from a full-range panel without a pre-filter.
5. **Don't let Module D re-select V0/V4.** Report both, as designed, but state that V4 stays the selected variant. Module D's output must not trigger a re-selection on the same window.

### Minor

**F15. Step 4 fills: avoid double-counting costs.**
If step 4 uses VWAP or first-30-minute VWAP fills, the step-6 cost model must drop or adjust its open-auction half-spread and impact terms. VWAP already embeds part of the spread and impact.

Moving entry off the open also changes which names are blocked: a name can open at the limit and break open later. So step 3 and step 4 interact; this is covered by the Shapley toggle in F3.

State the minute-data coverage per year. If it is below about 90% of top-N entries, report step 4 on the covered subset only, alongside the open-fill result on the same subset.

**F16. D4 comparator.**
A block-bootstrap of a "constant-Sharpe" series is too weak a benchmark, because equity returns are fat-tailed. Compare concentration against:
- (a) sg0 itself, cost-matched, over the same days;
- (b) the F12 null books.

Also report **contribution by entry cohort**, not only by day and stock: does one week's picks drive a month's P&L?

**F17. Step 0 and 1: report the distribution, not only the means.**
Rank IC on `cross_rank` can come from the body of the distribution while top-tail dollar payoff is flat. Add, per decile:
- mean and median `hold_resid5`;
- the Pearson IC on winsorised raw `hold_resid5`;
- the share of each decile's excess coming from limit-up days.

If D10's mean > 0 but its median ≤ 0, the top tail is lottery-like, which bears directly on the "top-weighted loss" branch.

**F18. Report IC by year and fold next to the pooled 0.11.**
If IC is flat across 2022–2024 while P&L swings from −4% to +102%, that already points to the raw/beta channel before any waterfall.

**F19. Hygiene.**
- Add a `trial_family="l7_d"` entry to attempts.jsonl with `test_access=false`.
- Record the seeds for nulls and bootstraps.
- Keep the report's lead returns table (ALL/S1/S2/S3 by return, drawdown, Sharpe) for V0, V4, the nulls and the dumb scores, per project convention.

---

## Minimal revised step list

| Step | Content |
|---|---|
| 0 | IC (rank and Pearson), with decile mean and median, by year |
| 1 | Long-half vs short-half of the spread |
| 2 | Top-N **overlapping-cohort daily portfolio**, excess and raw, plus label-validity audit (F5) |
| 3 | Entry feasibility, splitting 5% and 10% blocks (F6) |
| 4 | Fill timing (F15) |
| 5a | Review-day sampling |
| 5b | Buffer |
| 5c | Lots and cash drag |
| 5d | H5 vs H10 |
| 5e | Exit feasibility and halts (F7) |
| 6 | Costs |
| 7 | Raw decomposition with out-of-window betas (F11) |
| 8 | Variance drag to the compound headline (F9) |

Rank the channels by Shapley value, with a bootstrap of P(largest) and a reconciliation residual. Use the nulls from F12. Pre-register the decision map before running (F14).
