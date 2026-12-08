# L7 REARVIEW v0.1: outcome-conditioned event study and pattern archetypes (I051)

- **Author:** architect, 2026-12-07. Written before any result.
- **User idea (2026-12-07):**
  - Instead of forecasting the noisy next-5-day return for every stock, look backwards from genuine up-moves: "A+T rose".
  - Study the pre-move K-line statistics, which may come in several archetypes matching different accumulation tactics.
  - Turn each into an indicator, attach take-profit / stop-loss rules, and backtest on all data.
- **Protocol:**
  - This is a new decision, never tested.
  - **Discovery on 2011–2019 daily data** (`daily_ext_2011_2019`); no one has used it for this question.
  - **Replication on 2020–2024**: candidate-level. Quote the 2022–2024 visibility sentence.
  - Hard cap ≤ 2024-12-31. Never touch qmt.
  - Metrics: log-growth / MDD / Calmar (242 days), plus the benchmarks: index, EW universe, microcap proxy.
  - Lenses: full / ex-BSE / ex-2024-09..11, plus per year.

## 1. Event definition (pre-declared grid; never pick one cell by eye)

An event at day t is defined on the future path from the t+1 open, entry E = open(t+1). An event occurs when:
- max high over [t+1, t+H] / E − 1 ≥ U;
- the low before that maximum is above E·(1 − D).

| Parameter | Grid |
|---|---|
| H | {5, 10, 20} |
| U | {10%, 15%, 25%} |
| D | {5%, 8%} |

- That is 18 cells. **Primary cell: H = 10, U = 15%, D = 5%** (declared now).
- **Secondary shape family**, at the user's request: "k consecutive up days" with k ∈ {3, 4, 5} and a cumulative gain of at least 10%.
- **Exclusions:**
  - t+1 opens at a one-price limit-up (untradeable);
  - ST stocks;
  - fewer than 60 trading days since listing;
  - suspended on t+1.

## 2. Case–control contrast (fixes the base-rate trap)

- For each event, draw **5 controls**: same day t, same size tercile, same amount20 tercile, same PIT `sw_l1`, and no event in the same cell window.
- Base rate: report the event rate per day, per year and per board.

**Pre-window features** (computed from data ≤ t only, over 20/60-day lookbacks)
- Return path: ret5/20/60, max drawdown, distance to the 60/120/250-day high and low.
- Volatility compression: vol5/vol20, ATR ratio, Bollinger width percentile.
- Volume: volume or amount trend, shrink-then-expand ratio, up-day vs down-day volume, turnover percentile.
- Shape: upper and lower shadow statistics, count of limit-up days, gap counts, moving-average alignment and slope.
- Relative strength vs industry and vs market.
- Minute-derived features only in replication (2020+). Discovery uses daily features only.

**Contrast**
- A conditional logistic regression (event vs its matched controls), plus a gradient-boosted classifier trained on the case–control design.
- Report per feature: lift and AUC.
- **The quantity that matters is P(event | pattern) vs the base rate**, not the frequency of a pattern among events.

## 3. Archetypes (the user's "different tactics")

- Cluster the **events' pre-window feature vectors** with k-means / GMM, k ∈ {3..8} chosen by BIC, plus a DTW clustering of the normalised 60-day price/volume shape as a second view.
- **Fit only inside each training fold.**
- Label each archetype descriptively, for example:
  - low-level volume-shrink accumulation;
  - platform breakout;
  - oversold rebound;
  - limit-up relay.

**Turning an archetype into a forward indicator**
- For every stock-day, compute the distance to each archetype centroid (training-fold centroids only). That gives the "membership" score.
- **Precision table:** among all stock-days whose membership is in the top x% for an archetype, the share that become events, its lift over the base rate, and the mean forward return (including the losers).

## 4. Trading rule and exits

**Entry**
- At t+1 open, buy the top-N by archetype score, or by the case–control classifier probability. Both variants are pre-declared.
- Equal weight, N ∈ {10, 20, 30}.

**Exits** (a parameter surface)

| Parameter | Grid |
|---|---|
| Take-profit TP | {8%, 12%, 20%, none} |
| Stop-loss SL | {−4%, −6%, −10%, none} |
| Time stop | {5, 10, 20} days |
| Trailing stop | {none, 6%} |

**Fills**
- Exits evaluated on daily OHLC with conservative ordering: if both TP and SL trigger on the same day, assume SL hits first.
- A limit-down open with no fill means the stock is held.
- Costs: commission, 0.05% / 0.1% stamp duty by date, plus slippage.

**Multiplicity**
- Report the full surface.
- Selection: pick the exit cell inside the training fold by log-growth with a stability penalty (median of its neighbours).
- Family-wise: a Romano–Wolf / Deflated Sharpe across all cells, with the cell count stated.

## 5. Validation design

**Discovery: walk-forward on 2011–2019**
- Annual refit with expanding training (cluster, classifier and exit selection all refit), then predict the next year.
- Purge and embargo at least H + 5 days.

**Replication: 2020–2024**
- The same frozen pipeline (yearly refit with all data before each year), descriptive.
- Also compute ΔIC and the orthogonal contribution vs the L1_expanding_M score on 2022–2024.

**Pass** (primary cell, primary entry variant)
- Out-of-sample 2013–2019 log-growth > the EW-universe benchmark, with excess IR > 0.5.
- Archetype lift > 1.5× the base rate, stable in ≥ 5/7 years.
- Replication 2020–2024 has excess log-growth of the same sign, with IR > 0.3, in the ex-BSE and ex-2024-09..11 lenses.

**Controls**
- **Time-shuffled event labels:** permute events across days within a stock. Lift must collapse to about 1.
- **"Only winners" strawman:** archetypes fit on events without controls. Report the precision gap to show the base-rate effect.
- **Random-entry same-exit control:** the same TP/SL on random stocks. The exits alone must not create the result.

## 6. Order and budget

1. Event labels and base rates.
2. Case–control features and contrasts.
3. Archetypes.
4. Exit surface.
5. Replication.

CPU only (polars 10, POOL 8). About 1 day. Log I051 and an E-number.

## Questions for reviewers

1. Is the "low before the max" path condition well-specified, and free of look-ahead in entry eligibility?
2. Is 5:1 matching on day / size / liquidity / industry adequate, or should propensity matching be used?
3. Is k-means/GMM + DTW sensible for "tactics", and how should cluster instability across folds be handled?
4. Is the exit-surface selection inside the fold sufficient against overfitting TP/SL?
5. Is anything missing that could make this look good in backtest but fail live (for example limit-up chasing fills, or the T+1 constraint on stop-losses)?
