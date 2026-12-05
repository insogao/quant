# L7 Module D: diagnosing why good ranking does not become profit (v0.1)

Architect, 2026-12-03. Written before any Module D result. X Stage 2 (neural) is paused by an architect decision (the user delegated it, 2026-12-03).

## Why
- **Ranking is good.** C1_POS validation IC is about 0.11 on `cross_rank(hold_resid5)`.
- **Net profit is not.** The top-50 long-only book (V0/V4, 2022–2024) earns about 0 or less once the single BSE Oct–Nov 2024 episode is removed:
  - V0: full +25.0%, ex-BSE +7.2%, ex-2024-09..11 −7.6%;
  - V4: +27.7%, +10.6%, −1.5%.
- **No overlay rescued it.** Timing (T), patterns (P), graph features (X Stage 1) and allocation (E018) all failed.
- **Conclusion so far.** Every module so far added inputs. None asked where the IC goes on the way to net P&L.
- **What Module D is.** Descriptive accounting on the already-seen validation years 2022–2024 (folds 2023/2024/2025), using the frozen C1_POS predictions (`l5/img/results/predictions/fold*_POS.parquet`). No refit, no tuning, no new data. The output is a ranked list of where value is lost; the next design is chosen from that list.

## Label facts (from `dataset.py:add_labels`)
- `hold_exec5 = adj_open[t+6] / adj_open[t+1] − 1`, valid only over contiguous, non-suspect sessions.
- `hold_resid5` = `hold_exec5` minus its same-day equal-weighted cross-sectional mean, taken over valid names.
- So the label is (a) market-neutral, (b) equal-weighted over all valid names including the BSE/micro-cap tail, (c) open-to-open, and (d) conditional on no halt.

## D1. Waterfall: IC → net P&L
Each step is reported per year, in three ways (full / ex-BSE / ex-2024-09..11), and as daily-mean bp with HAC t-stats.

| Step | Quantity | What is lost at this step |
|---|---|---|
| 0 | Rank IC; decile spread D10 − D1 of `hold_resid5` | — |
| 1 | D10 − universe mean (long-only half of the spread) vs universe mean − D1 | how much of the IC comes from the short side, which a long-only book cannot use |
| 2 | Top-N excess over universe mean, N ∈ {10, 20, 50, 100, 200, 500}, using the label with no feasibility filter | top-tail precision: is the monotone ranking flat or inverted at the very top? |
| 3 | Step 2 after removing names not buyable at t+1 open (open at limit-up, suspended, and so on, as in the `ex_open_limit` rule) | entry feasibility |
| 4 | Step 3 with realistic fills: t+1 open vs t+1 VWAP vs t+1 first-30-minute VWAP (tick data where available; otherwise state the minute-data coverage) | fill timing and slippage |
| 5 | Step 4 with ledger mechanics (lots, rank buffer, H5 vs H10) but **zero cost** | ledger mechanics |
| 6 | Step 5 with the full `decision_v3` cost model (V0 and V4) | cost drag |
| 7 | Step 6 **raw**, then decomposed into β·sg0 + β·market + residual | why "positive excess" can still mean "negative P&L": the book's beta to small caps |

## D2. Where does the top tail live?
- **Score bucket × segment.** For the top-50 and top-200 names, cross the score bucket with:
  - board (Main / ChiNext / STAR / BSE);
  - liquidity tercile;
  - price < 5 RMB;
  - ST status;
  - days since IPO.
- **Per segment, report:**
  - share of holdings;
  - excess return;
  - hit rate;
  - mean cost per round trip.
- **Within-segment IC.** Is the IC there **within** the large/liquid segments, or is it all between-segment (micro-cap vs the rest)?

## D3. Horizon and decay surface
- Excess return of the top-N by score age k = 0..20 days and holding period H ∈ {1, 3, 5, 10, 20}, with N ∈ {20, 50, 100}.
- Report the full surface.
- Look for a score half-life and a cost break-even horizon (cost per round trip ÷ excess per day).
- This tells us whether V4 (H10) works because it matches the signal's decay, or only because it trades less.

## D4. Concentration of P&L
- Lorenz curve of net P&L by (a) trading day, (b) stock, and (c) month.
- Report the share of P&L from the top 1% of days and the top 1% of names, and from 2024-09..11.
- Compare against a block-bootstrap of a constant-Sharpe series, to judge whether this concentration is unusual for an equity book.

## Controls and nulls
- **Shuffled-score null.** Permute scores within each day (≥ 200 permutations) and re-run D1 steps 2–6. This gives the purely mechanical P&L, which is the universe drift plus costs.
- **Every comparison to sg0 uses a cost-matched sg0.** E018 noted that sg0 pays no costs. The cost-matched version charges sg0 its own turnover × the same cost model.
- **Output:** one ranked table, "loss at each step (bp/day) ± HAC SE", plus surface plots. No pass/fail test. All of this is diagnosis on already-seen years and is labelled as such.

## What decision this feeds
| If the biggest loss is… | The next design targets… |
|---|---|
| step 1 or 2 (signal is in the short side or the bottom) | a label or loss that rewards the top tail (top-weighted rank loss, or a classification of top-k membership) |
| step 3 or 4 (entry feasibility or fills) | entry rules (open auction vs intraday entry) |
| step 6 (costs) | further cost-aware trading, or a longer horizon |
| step 7 (beta) | Module H hedging (needs futures data), or a beta-neutral long book |
| D2 (all IC is between segments) | the model is a size/BSE bet; retrain or evaluate within segments |

## Hygiene
- Read nothing ≥ 2025-01-01. Log to attempts.jsonl and to the ideas/experiments CSVs as E019 (ideas I012/I016, plus a new I022 "IC-to-P&L gap").
- Run on CPU. Use `D:\quant\.venv\Scripts\python.exe`. Output to `D:\quant\research_reframe\l7\diag\`.
- The report opens with the returns waterfall table.

## Questions for reviewers
1. Is the waterfall ordering right, and is any loss channel missing (for example, the label's equal weighting vs the book's holding weights, or halt-conditioning survivorship in the label)?
2. Is the shuffled-score null sufficient to separate mechanical P&L from signal?
3. Does anything here risk tuning on the validation years in a way that contaminates the later one-shot test?
