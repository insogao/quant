# CB-PREM: Convertible Bond Premium and Stock Trend — Design v0.1 (architect, 2026-12-03, written before any results; user idea)

## 0. Existing evidence (must not be duplicated)
- `cb_research` Stage 1–3 (2020-01..2026-09): premium-based factors such as double-low (dl50) are modestly effective, with ALL annualised ~15% and Sharpe ~1.1. Note: **all of 2020-01..2026-09 has already been viewed** by those studies.
- `cb_intraday` STEP0/STEP1: minute-level CB-stock co-movement is mostly contemporaneous (cross-correlation peaks at lag 0), with no stable "stock leads, bond follows". STEP1 tracked 1,659 stock-signal → bond-execution rules: **0 passed the gate**.
- So "the stock rises → buy the bond" is already rejected. The new information in this study: (a) a **model of the fair premium** with the residual as the signal; (b) **the basis between realized and theoretical elasticity** (CB return − δ̂·stock return), testing mean reversion rather than momentum; (c) conditioning on the user's trend state (MA5 up + volume expansion).

## 1. Data split (user-approved 2026-12-03, with an honest correction)
- CB minute bars from QMT: 2025-12-01..2026-11-30, 473 bonds, only bonds alive at download time (**survivorship bias**: missing early-redeemed and delisted bonds).
- Because 2020..2026-09 has already been viewed by the prior CB research, a "2026-07..09 one-shot test" would not be clean. **Proposal:** development 2025-12..2026-09 (walk-forward by month); the **clean test is forward data from 2026-12 onward** (accumulated via the daily capture; evaluated once ≥60 trading days exist). Sealed ≥2026-10-01..2026-11-30 stays sealed.

## 2. Part E — expected premium (daily; 2020-01..2026-09 development)
- Daily cross-section: `log(1+premium)` regressed on a smooth function of moneyness `log(conv_value/100)`, remaining term, rating, outstanding balance, the stock's 60-day volatility, a **call-trigger state** (days counted toward 15/30 and the distance to 130%), and a **put / down-revision proximity state**. All inputs point-in-time (conversion price as of the effective date).
- Residual `ε = actual − fitted` = cheap (−) or expensive (+).
- **H-E1:** −ε predicts the CB's relative return over 1/5 days (cross-sectional IC, HAC, walk-forward fits).
- **H-E2 (user's idea):** does ε's predictive power become stronger when `trend_up` = (stock MA5 slope > 0 and amount_5 / amount_20 > 1.2)? Tested as an interaction.
- Benchmark: double-low (dl50). Must show an increment over double-low in a stacked comparison.

## 3. Part I — intraday elasticity basis (1m; 2025-12..2026-09)
- Theoretical δ: estimated each day at t−1 from the trailing 20-day **realized elasticity regression** of CB returns on stock returns (5-minute bars), per bond. Also report a moneyness-bucketed BS-style δ as a robustness check.
- Basis `b_t = Σ_{last k bars} (r_cb − δ̂·r_stock)`, with k ∈ {3, 6, 12} × 5-minute bars, standardized by its trailing volatility.
- **H-I1:** extreme negative basis (bond lagged) → positive CB return over the next 15/30/60 minutes; extreme positive → negative. Bond-only execution (T+0); no stock short.
- **H-I2:** stronger under `trend_up`.
- Costs: reuse `cb_intraday` (0.5bp commission per side plus the measured half-spread); entry at the next bar.
- Statistics: day-clustered t, Holm per family, small pre-declared grid (k × horizon × threshold = 3 × 3 × 2) counted entirely in the family. Random-entry control matched on time of day.

## 4. Descriptive only
- Negative-premium conversion arbitrage: frequency, size and cost-feasibility (convert at T, sell shares at T+1).
- The distribution of the "stock +1% → bond +x%" ratio by premium bucket (answers the user's direct question).

## 5. Open questions for reviewers
1. Is a point-in-time conversion-price history available and complete (`bond_conversion_price_history` has only 1,050 rows for 1,068 bonds)?
2. Is the realized-δ basis just a re-expression of the zero-lag co-movement already found in STEP0?
3. Is the survivorship bias in the minute sample fatal for Part I?
4. Is the forward-test proposal sound, and what is the minimum length?

## 6. Addendum A (2026-12-03, user's clarification, written before any results): Part T — premium dynamics through a trend cycle
User's hypothesis: when the stock starts a rally, the bond shows extra elasticity and its premium expands (e.g. 20% → 50%). The level and turning point of that expansion could serve both as **trend-start detection** and as an **exit (climax) signal**. A tail-session buy with next-day sell would capture about 1–2 points of premium per trade.

- **Key correction:** the raw premium falls mechanically as the stock rises, because moneyness ↑ → δ→1 → premium ↓. So "premium expansion" must be measured as the **abnormal premium**: the Part E residual ε, or equivalently the cumulative basis (CB return − δ̂·stock return). Raw premium is reported only descriptively.
- **Episodes:** causal trend start = stock MA5 slope > 0 and amount_5/amount_20 > 1.2 (first day); causal end = MA5 slope ≤ 0 for 2 consecutive days. Ex-post (peak-to-trough) episodes are used **only for descriptive charts** of the premium path (median path of ε and raw premium by days since start, grouped by starting premium tier 0–20 / 20–40 / 40%+).
- **H-T1 (entry):** among trend starts, those where Δε over the first 1–2 days is in the top tercile → higher bond return over the next 5 days than the other trend starts.
- **H-T2 (exit):** while holding within an episode, the first day ε reaches its episode-to-date max and then falls by ≥ x (x ∈ {0.5σ, 1σ}) → exit beats holding until the causal trend end (paired, net of costs).
- **H-T3 (overnight):** buy at 14:55 (last 5-minute VWAP), sell at the next day's 09:35 VWAP or 10:00 VWAP, conditional on trend_up and the ε state. Compare with unconditional overnight holds (prior STEP1: overnight −2.9bp, not significant). Report the realized "premium gain per trade" distribution net of costs.
- Same statistics as §3: day-clustered t, Holm within family, a random-entry control matched on time and premium tier.
