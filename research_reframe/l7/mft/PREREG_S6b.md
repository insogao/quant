# Pre-Registration Addendum — L7 S6b (`l7/mft`): Buy-at-Open / Intraday-Sell Hybrids

- **Parent Pre-Registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/mft/PREREG.md) (`sha256: 59037fa90eda5a37c4e07a2cf5333af83718c3fc87ac5f09390d9c0f7dbf3236`).
- **Status / Scope:** Descriptive / candidate-only follow-up on the spent `2022–2024` (`<= 2024-12-31`) validation period. Zero access to `>= 2025-01-01` or `>= 2026-10-01`.
- **Motivation (from S6 `E041`):** S6 showed that delaying buys from `09:30` to `10:00+` forfeits the `09:30–10:00` open-alpha burst (`R-fix(10:00)` raw/market-adjusted buy PI = `-31.28 / -13.88 bp`), whereas delaying sells had positive raw PI (`+11.42` to `+23.33 bp`) and `R-MF` beat `R-rand` (`p_perm = 0.0419` LGBM / `0.0120` MF). S6b isolates the sell leg by keeping all buys at `t+1` open (`R0`).

## 1. Frozen Order Schedule, Signal, and Cash-Bridge Accounting
- **Order schedule:** Exact daily `(buy, sell)` order list frozen from Module B primary `R0` (`M=100, q=30%, h=5d, 1M RMB`, `r0_trades_full.parquet` & `r0_trades_exbse.parquet`), reusing the exact cached 5-min fill bars (`fill_bars_b_orders.parquet`) and OOS per-`τ` percentile ranks (`oos_tau_ranks_b_orders.parquet`, `LGBM-owngroup` IC=`0.06426`).
- **Causal buy-before-sell intraday cash bridge:** Because buys execute at `t+1` open (`09:30`) while sells execute at `τ ∈ {10:00..14:30}`, `09:30` buy sizing uses strictly causal `09:30` open marks (`nav_open_0930 / M`, with buy budget capped by `cash + est_open_sell_proceeds_net_fee`), assuming an interest-free intraday cash bridge repaid by same-day sell proceeds at `τ`. Zero look-ahead from `10:00..14:30` sell fills into `09:30` buy share quantities. We explicitly report mean/max intraday bridge notional (% of NAV) and minimum EOD cash fraction.

## 2. Frozen Variants
1. **`R0`**: Buys at `t+1` open; sells at `t+1` open (exact baseline).
2. **`H1` (Primary Hybrid)**: Buys at `t+1` open (`R0`); sells by frozen `R-MF` on `LGBM-owngroup` (first `τ ∈ {10:00..14:30}` with cross-sectional `pct <= 0.30`, else `14:30`; unfillable bar -> next fillable `τ`, else `t+1` open).
3. **`H2` (Early-Delay Control)**: Buys at `t+1` open; sells at `R-fix(10:00)` (with identical unfillable fallback).
4. **`H3` (Late-Delay Control)**: Buys at `t+1` open; sells at `R-fix(14:30)` (with identical unfillable fallback).
5. **`H1-rand` (Timing-Null Control)**: Buys at `t+1` open; sell `τ` randomly permuted across sell orders from `H1`'s exact empirical sell `τ` distribution (`B = 500` replicates, seed `2026120462`), with identical unfillable fallback.
- *(Secondary robustness check, non-primary)*: **`H1-MF`** (buys at `t+1` open; sells by `R-MF` on `MF-owngroup`).

## 3. Three Primary Tests (Evaluated on `ex-2024-09..11`, Primary Lens; Full & ex-BSE Also Reported)
1. **`H1 vs R0`**: Paired stationary bootstrap (`mean_block = 20`, `B = 10,000`, seed `2026120471`) on daily log-growth (`×242`) (two-sided `p_two`, plus one-sided `p_one` for `H1 > R0` and arithmetic bp/d).
2. **`H1 vs H1-rand`**: Exact permutation `p_perm = (1 + #{rep >= obs}) / (B + 1)` (`B = 500`) on book log-growth (`×242`), arithmetic bp/d, and per-trade Sell PI.
3. **`H1 vs H2`**: Paired stationary bootstrap (`mean_block = 20`, `B = 10,000`, seed `2026120472`) on daily log-growth (`×242`) (plus arithmetic bp/d and Sell PI diff) to test whether MF sell timing adds value beyond "just sell later at 10:00".

## 4. Reporting & Interpretation (Descriptive Only)
- Opening three-lens (`Full`, `ex-BSE`, `ex-2024-09..11`) and per-year (`2022, 2023, 2024`) table with CAGR (242 & Cal), Log-Growth (`×242`), Arith (`bp/d`), `σ²/2` Drag, MDD, Calmar, Sharpe, and Ann. Turnover.
- Per-trade Sell Price Improvement (`bp`, raw & market-adjusted vs `t+1` open) across `R0`, `H1`, `H2`, `H3`, `H1-rand`, and `H1-MF`.
- Descriptive verdict labels:
  - `CANDIDATE_HYBRID_PASS`: `H1 > R0` on `ex-2024-09..11` log-growth (`p_two < 0.05` or positive across both `ex-ep` and `ex-BSE`), AND `H1 > H1-rand` (`p_perm < 0.05`), AND `H1 > H2` (`Δ > 0`).
  - `CANDIDATE_DELAY_ONLY`: `H1 > R0` mainly via selling later (shared with `H2`/`H3`), without beating `H1-rand` or `H2`.
  - `CANDIDATE_MECHANISM_ONLY`: `H1` beats `H1-rand` and/or `H2`, but fails to beat `R0` net on `ex-2024-09..11`.
  - `NULL_DESCRIPTIVE`: None of the three primary tests show meaningful positive gain.
