# L7 S2 (E024 / I026) — CB Transfer Screen (`l7/cbx`) Pre-Registration

- **Date frozen:** 2026-12-04 (written BEFORE computing any CB IC or return)
- **IDs:** Idea `I026`, Experiment `E024`, `trial_family = "l7_cbx"`.
- **Governance:** **Screening only.** CB 2022–2024 data was previously used by `cb_research`, and `C1_POS` predictions were selected on 2022–2024 stock data. No production claim or one-shot finding is made from this screen.

## 1. Data & Hard Boundary
- **Strict cutoff:** Strictly `<= 2024-12-31` (`assert_max_date_le_2024` enforced on every table). Zero access to `>= 2025-01-01` or `>= 2026-10-01`. Missing days are treated as missing (zero interpolation).
- **CB Database (`D:\quant\cb_quant_db\data\parquet\`):**
  - `bond_daily` (non-skeleton, `year <= 2024`, combining disjoint `pytdxdata` + `sina` sources),
  - `instrument_master` (bond -> `underlying_code` mapping; converted to `<code>.XSHG` / `<code>.XSHE` matching `panel.parquet`),
  - `bond_terms` and `bond_conversion_price_history`.
  - **Conversion-price data note (recorded from schema audit):** `bond_conversion_price_history` stores only the initial conversion price per bond (`change_reason = 初始转股价`, no post-issue downward reset `下修` rows). To preserve causal split/dividend consistency without look-ahead, effective conversion price at date `t` adjusts the initial conversion price by the stock's strictly causal as-of HFQ factor ratio from issue/first-observed date to `t`: `conv_price_eff(t) = init_conv_price * (factor(t0) / factor(t))` (unadjusted fallback if `t0` unavailable), and conversion premium is `premium(t) = cb_close(t) / (100 * stock_close(t) / conv_price_eff(t)) - 1`. This limitation (unobserved downward resets) is explicitly documented in the report.
- **Signals:** Frozen `C1_POS` explicit stock predictions (`2022–2024`), mapped directly to each CB's underlying stock on signal day `t` without retraining.

## 2. Audit & Two-Stage Screen + Stop Rule
1. **Coverage Audit per Year (`2022, 2023, 2024`):** Mean/min/max listed CBs per day, share mapped to an underlying stock in `instrument_master` and in `C1_POS`, and missing quote days.
2. **Stock-Side IC inside CB-Underlying Subset:** Daily RankIC of `C1_POS` vs `hold_resid5` within CB-underlying stocks vs full universe (HAC6 SE), plus liquidity-tercile (`sg0 / sg1 / sg2`) composition of the CB-underlying subset.
3. **CB-Side IC:** Daily RankIC of underlying `C1_POS` score at day `t` vs CB forward 5-day open-to-open return (`cb_open[t+6] / cb_open[t+1] - 1` minus same-day EW of all CBs), overall and by quintile of conversion premium (`Q1` lowest premium / highest equity delta .. `Q5` highest premium) and by quintile of CB close price, with HAC6 SE (`lag = 6`).
4. **Pre-Registered Stop Rule:**
   - If the **low-premium quintile (`Q1`) CB-side IC is `<= 0.02` OR its HAC `t < 2.0`** (evaluated on the primary 2022–2024 screen window), **STOP at the screen**: report the audit + stock-side & CB-side IC tables and do NOT promote to CB trading books.
   - If `Q1` CB-side IC `> 0.02` AND `t >= 2.0`, proceed to the descriptive CB books below.

## 3. Descriptive CB Books (Conditional on Clearing Stop Rule)
- **CB cost model (`1M RMB` capital, no stamp duty):**
  - Commission: `1 bp` (`0.0001`) per side (no 5 RMB minimum / or standard CB 1 bp, zero stamp duty),
  - Half-spread: `max(0.5 * tick / price, 2 bp)` (`tick = 0.001 RMB` on SH/SZ CBs -> `2 bp` floor),
  - Minimum lot: `10 bonds` (1手 = 10张, notional `10 * price`).
  - Trade at `t+1 open` using signal `<= t`; halted/missing CBs cannot trade (pending exit retried daily).
- **Books:**
  - **Top-N CB rotation:** `N ∈ {10, 20, 30} × H ∈ {5, 10}` (6 cells, ranked by underlying `C1_POS` score).
  - **B-style wide hold:** `M ∈ {50, 100}` low-premium CBs (bottom 50% conversion premium on day `t`), `H = 5` review, exiting when underlying `C1_POS` score falls into the bottom `30%` of the scored CB universe, with backfill.
- **Benchmarks:** CB EW index (`cb_open[t+1]/cb_open[t] - 1` / c2c) and **Double-Low Top-N** (`cb_close + 100 * premium`, lowest `N ∈ {10, 20, 30} × H ∈ {5, 10}`).
- **Control:** **Random exit** (`B = 200` replicates on the B-style wide hold matching exact exit count per review, `p_perm = (1 + count) / (B + 1)`).
- **Standing metrics (`common.report.geometric_summary`):** CAGR, Log-Growth (`×242`), Arith (bp/d), `σ²/2` Drag (bp/d), MDD, Calmar, Sharpe, Annual Turnover across `Full`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`; note 0 BSE CBs).
