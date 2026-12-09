# L7 INTRAT v0.1: intraday T on held positions (I069), feasibility study

**Author:** architect, 2026-12-08. Written before any result. Pending dual review.

## 0. Why and what

**Setup.** A-shares settle T+1, so you can only do T (日内做T) with shares you already hold. Our Module B book holds about 100 names, carried over from earlier days. The question: can a minute-bar plus volume model, used to sell part of a held position intraday and buy it back before the close (正T), add net return after all costs?

**Literature**
- Intraday momentum: Gao, Han, Li & Zhou 2018 (JFE), where the first half-hour predicts the last half-hour.
- VWAP-deviation reversal and liquidity-provision returns: Nagel 2012.
- Chinese T+1 microstructure studies.

**Honest limits**
- Institutional T0 relies on L2 order-book data and low latency. We have 1-minute OHLCV, available from 2011.
- The cost hurdle per round trip is about 0.10–0.15%: stamp duty on the sell (0.1%, cut to 0.05% from 2023-08-28), commission ×2, and slippage.
- The opportunity can only be the slower, larger intraday moves.

**Data**
- 1-minute bars: `data_quark/minute/{2013..2021}`; for 2022–2024, the existing minute source.
- Base book: Module B StdB on L1 scores under EXEC_v2. For 2013–2021 that means the hist_oos predictions; for 2022–2024, the existing preds.

**Spans**
- Discovery: 2013–2021.
- Replication: 2022–2024. The IND1 §0 contamination sentence applies.
- 2025 one-shot test: not part of this study.

## 1. Trade unit

A **held stock-day** is any (d, s) where s is held at the open of d. It must have been bought before d (T+1). Positions entered on d itself are excluded.

**Decision.** At 10:00, using information through the 09:59 bar.

**Action 正T (sell first).**
1. Sell a fraction f = 0.5 of the position at the 10:00–10:04 VWAP.
2. Buy it back at the 14:55–15:00 VWAP (the forced restore). No intraday limit-price buyback in the primary.

**Blocked cases**
- If s is at limit-down at 10:00 (no bid-side liquidity), the sell is blocked.
- If s is locked at limit-up from 14:50, the buyback is impossible. Buy back at the next day's open instead, and charge the overnight move as the outcome. This is the realistic penalty.

**Gross gain** = f × (P_sell − P_buy) / P_ref.

**Costs (EXEC_v2 / decision_v3)**
- Stamp duty on the sell.
- Commission on both legs.
- Slippage: tick plus impact at the 10k-RMB slot size.

**Outcome.** Net bp per held stock-day relative to not trading. Over the book this converts into a yearly increment to log-growth.

## 2. Signals (frozen)

**R (rule, literature baseline).**
- Signal = −(own return from the 09:30 open to 09:59) × sign(own price − own 09:30–09:59 VWAP).
- Do 正T when the predicted rest-of-day return is below the cost threshold: own 30-minute return > +1.0% **and** price > VWAP by > 0.5%. This is an overshoot to fade.
- The thresholds are fixed from the reversal literature. No tuning.

**M (ML).**
- **Model.** LightGBM using the frozen L1 hyper-configuration (a conservative default). Retrained yearly with an expanding window.
- **Target.** y = log(VWAP_14:55–15:00 / VWAP_10:00–10:04), the rest-of-day return.
- **Features**, all known by 09:59:
  - the 30 one-minute returns and volume shares;
  - the 30-minute return, range and VWAP deviation;
  - the opening auction gap;
  - the prior-day minute features (the 18 intraday filters, already built);
  - the market's 30-minute EW return and breadth;
  - the stock's L1 score rank;
  - board and ST flags.
- **Training rows.** All eligible stock-days, not only held ones, to get enough rows. **Evaluation** is on held stock-days only.
- **Rule.** Do 正T when ŷ < −(round-trip cost + 5 bp).

## 3. Tests

**Two primaries.** R and M, with Holm m = 2. Each is tested one-sided on the mean net bp per held stock-day (traded days count their result, untraded days count 0), over the discovery span.
- p_joint = max(HAC p, block-bootstrap p), with HAC at 10 lags and the bootstrap using a 20-day mean block and B = 5000.

**Pass rules (all must hold)**
1. Holm-adjusted p_joint < 0.05.
2. Same sign with t > 1.5 in the ex-2015 lens and in the post-2019 subset of discovery.
3. The no-reversal gate on 2022–2024 holds in the Full, ex-BSE and ex-2024-09..11 lenses (estimate ≥ 0, t > −1).
4. It beats a **random-T placebo**: 500 draws of 正T on randomly chosen held stock-days, matched per day on count and on the 30-minute-return tercile.
5. The pre-cost and post-cost results are both reported. A pass needs the post-cost result.

**Secondary (descriptive, Romano–Wolf)**
- 反T (buy first, then sell the old shares), with a 20% cash sleeve. The sleeve's cash drag is charged.
- Decision time ∈ {09:45, 10:30}.
- f ∈ {0.25, 1.0}.
- A limit-buyback variant: buy back at P_sell × (1 − θ) if touched intraday, with θ ∈ {0.5%, 1%}, else at the 14:55 VWAP.
- Predictability diagnostics: the AUC of "the day's high comes before the day's low after 10:00", and the IC of ŷ against y, on all stocks and on held stocks.

## 4. Reporting

- Lead with the yearly increment to the Module B book's log-growth (Full / ex-2015 / ex-BSE / ex-ep / per year).
- Also report:
  - the trade count per day and the hit rate;
  - the mean gain on trades;
  - the cost share;
  - the failure modes: limit-up buyback misses and their cost.
- Every return figure from the 1-minute data is computed from VWAP over a window. No single-bar close fills.

## 5. Compute

- The minute data is 1.5–2.4 GB per year. Build one compact 09:30–10:05 + 14:50–15:00 feature/price cache per year, streamed year by year.
- LightGBM fits, yearly.
- Kaggle or Colab CPU, 4–8 threads. The estimate is 2–4 h, mostly the cache build.
- Portable via `common/paths.py`.

## 6. Questions for reviewers

1. Is the forced restore at 14:55–15:00 the right primary, versus a limit buyback?
2. Is the rule R's threshold choice defensible as literature-fixed?
3. How should a held stock that Module B sells at the open of d+1 be treated? Today's T on it changes nothing, but the restore happens anyway.
4. Is pre-2019 minute data adequate (the opening auction print differs; see `hist_oos` README)? Should the opening auction gap use the official open?
