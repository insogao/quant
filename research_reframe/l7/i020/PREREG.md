# Pre-Registration: L7 Idea I020 — Volatility-Scaled Intraday Take-Profit Limit Sell

- **Idea ID:** `I020` (`trial_family = "l7_i020"`)
- **Status:** Pre-registered strictly **before** computing any study results or inspecting any fill/return outcome.
- **Data Boundary (Hard Rule):** Validation period `2022-01`–`2024-12` (daily market history loaded from `2020-01-02`–`2024-12-31` for 20d/60d lookback; minute data strictly from `D:\quant\2021.parquet`–`2024.parquet`). **Zero reads `>= 2025-01-01` or `>= 2026-10-01`** (asserted at load). Zero interpolation of missing bars or quotes.
- **Resource & Code Discipline:** CPU-only; process tree RSS `<= 5.0 GiB`; `D:\quant\research_reframe\decision_v3.py` remains unmodified (wrapped/extended in `D:\quant\research_reframe\l7\i020\`); `D:\quant\qmt` untouched; all runs logged to `D:\quant\research_reframe\research_log\attempts.jsonl` with `trial_family="l7_i020"`.

---

## 1. Research Question

Our stock portfolio (`C1_POS`) currently exits positions at a fixed scheduled time (the open of day `t+6` for V0 `H=5`, or `t+11` for V4 `H=10`, subject to `2N=100` rank-buffer retention). Daily bars often exhibit upper shadows — intraday upward spikes that, on 1-minute / 5-minute bars, were potentially sellable at a better price.

**Question:** Can a resting take-profit limit sell order anchored to each position's entry price and scaled by a causal range-based volatility forecast capture these intraday spikes and beat the scheduled time exit, **net of costs**?

---

## 2. Portfolio, Universe, and Data Inputs

1. **Base Portfolios (Frozen Predictions):**
   - Predictions: Frozen `C1_POS` validation predictions (`D:\quant\research_reframe\l5\img\results\predictions\fold{2023,2024,2025}_POS.parquet`, 672 signal days, 720 ledger trading days `2022-01-12`–`2024-12-31`).
   - **Primary Variant — V0:** `decision_v3.py` `PolicyV3(n=50, h=5, structure='single', buffer=True, buffer_mult=2.0, execution_mode='buffer', lots=True, capital=1e6, buy_blocks=True, sell_blocks=True, block_opening_limit=True, adjust_limit_reference=True, limit_mode='price_band', sort_sell_cashflows=True, last_known_cost_fallback=True, spread_mode='tick', stale_days=None)`, constant exposure `e_t ≡ 1.0`.
   - **Secondary Variant — V4:** Identical to V0 except `h=10` (`H=10`, `2N=100` buffer).
2. **Daily & Adjustment Data:**
   - Daily OHLCV & factors from `D:\quant\research_reframe\data\panel.parquet` filtered strictly to `2020-01-02 <= date <= 2024-12-31`.
   - Adjustment factor alignment verified against `D:\quant\复权因子\all.parquet` (`hfq_factor`) and minute-to-daily OHLC agreement verified against `D:\quant\2021.parquet`–`2024.parquet`.
3. **Minute Data (Fill Verification):**
   - `D:\quant\2022.parquet`, `D:\quant\2023.parquet`, `D:\quant\2024.parquet` (plus `2021.parquet` for daily OHLC verification).
   - QDC 1-minute bars (`ts` Unix ms converted to `Asia/Shanghai`, minutes `[570, 690] ∪ [781, 900]`, up to 241 bars/day; raw unadjusted exchange prices).
   - **No interpolation:** Missing 1-minute bars are never interpolated or forward-filled.
   - **5-minute bar aggregation:** Constructed strictly from observed 1-minute bars into the 48 canonical A-share 5-minute buckets (`0`: minutes `570..575`; `1..23`: `576..690` in 5-min steps; `24..47`: `781..900` in 5-min steps). Empty buckets are omitted (never interpolated). For each observed 5-minute bucket, `volume_5m = sum(volume_1m)` and traded `high_5m = max(high_1m over volume_1m > 0)` when `volume_5m > 0` (ensuring every eligible 5-minute high reflects actual executed volume).

---

## 3. Take-Profit Limit Sell Rule & Execution Mechanics

1. **Entry & Causal Volatility Forecast ($\hat{\sigma}$):**
   - When a position is entered at the open of day `entry_idx` at raw price $P_{0,\text{raw}} = \text{open}[\text{entry\_idx}]$ with adjustment factor $f_0 = \text{factor}[\text{entry\_idx}]$, its total-return-adjusted entry price is $P_{0,\text{adj}} = P_{0,\text{raw}} \cdot f_0$.
   - $\hat{\sigma}$ is computed **strictly causally** at entry using daily OHLCV data up to and including `entry_idx` (`t <= entry_idx`; zero future data `t > entry_idx` ever enters $\hat{\sigma}$).
   - Because A-share T+1 prohibits selling shares on `entry_idx`, the earliest eligible limit-sell day is `entry_idx + 1`, so all daily OHLC data through `entry_idx` is strictly known before the limit order is placed for `entry_idx + 1`.
   - Days with `suspect_action == 1`, non-positive OHLC, `high < low`, or `amount <= 0` are masked as NaN before rolling estimation. Each rolling window $W \in \{20, 60\}$ requires at least `min_samples = max(10, W // 2)` valid observations; if $\hat{\sigma}$ is unavailable or $\le 0$, no take-profit order is placed (falls back to scheduled exit).
2. **Limit Price Formula (Corporate-Action Consistent):**
   - On each subsequent holding day `i > entry_idx` (after open scheduled exits/retentions are resolved):
     - **T+1 constraint:** Positions bought on day `i` (`i == entry_idx`) are strictly excluded from intraday selling on day `i`.
     - **Horizon scaling $h$:**
       - `sqrt` variant: $h = i - \text{entry\_idx} \ge 1$ (trading sessions held so far), factor $\sqrt{h}$.
       - `flat` variant: $h = 1$ (constant threshold), factor $1$.
     - Adjusted target price:
       $$L_{\text{adj}}(i) = P_{0,\text{adj}} \cdot \left(1 + k \cdot \hat{\sigma} \cdot \sqrt{h}\right)$$
     - Converted to day-`i` raw exchange price on the `0.01 RMB` tick grid (rounded up conservatively):
       $$L_{\text{raw}}(i) = \frac{\lceil 100 \cdot (L_{\text{adj}}(i) / f_i) - 10^{-12} \rceil}{100}$$
     - Positions on days with `suspect_action[i] == 1`, missing `factor[i]`, or zero daily turnover (`amount[i] <= 0`) are skipped (no intraday fill).
3. **Up-Limit Constraint (Conservative):**
   - Statutory daily up-limit price $U_i$ is computed from `reference_close` using A-share board limits (`+30%` BSE `XBSE`, `+20%` STAR `688/689` and ChiNext `300/301`, `+10%` Main board), rounded to `0.01 RMB`.
   - An order with $L_{\text{raw}}(i) \ge U_i$ is **blocked from filling** (`L_raw < U_i - 1e-9` required). Moreover, because the fill rule requires `bar_high >= L_raw + 0.01` with `bar_volume > 0`, no trade can ever clear above the true exchange up-limit (including 5% ST caps), ensuring no fill occurs at or above the up-limit without volume trading strictly above the limit.
4. **Fill Rules (No Look-Ahead Within Bars):**
   - Evaluated chronologically across observed bars $b = 0, \dots, B-1$ of day `i` at the chosen bar resolution (`1m` or `5m`):
   - **Conservative fill (`conservative`):** Fills if and only if there exists a bar $b$ on day `i` with:
     $$\text{high}[b] \ge L_{\text{raw}}(i) + 0.01 - 10^{-9} \quad \text{AND} \quad \text{volume}[b] > 0$$
     (and $L_{\text{raw}}(i) < U_i - 10^{-9}$). Fill price is **fixed at $L_{\text{raw}}(i)$** (giving up any gap-above-limit price improvement).
   - **Stress fill (`stress`):** Fills if and only if there exists a bar $b$ on day `i` satisfying the conservative condition **AND** the immediately consecutive clock bar $b+1$ within the **same trading day** (no skipped missing bars, no cross-day look-ahead; hence the final bar of the day cannot trigger a stress fill) also exists and satisfies:
     $$\text{volume}[b+1] > 0 \quad \text{AND} \quad \text{high}[b+1] \ge L_{\text{raw}}(i) - 10^{-9}$$
     Fill price is **fixed at $L_{\text{raw}}(i)$**.
5. **Costs & Cash Reinvestment:**
   - **Costs:** Identical to the `decision_v3.py` canonical P0-1 tick-adjusted ledger (`compute_fees(exit_value, sigma, amount, sell=True, date=date, price=L_raw, spread_mode="tick")`):
     - Commission `max(5 RMB, 2 bp × notional)` (`commission` + `minimum_premium`),
     - Sell stamp duty `10 bp` before `2023-08-28`, `5 bp` on/after `2023-08-28`,
     - Tick half-spread `max(5 bp, 0.5 × 0.01 / L_raw)`,
     - Market impact `min(10%, vol20_{t-1} × sqrt(notional / max(size_proxy_{t-1}, 1)))`.
     - Charging full half-spread and impact on a resting limit sell is conservative and matches the baseline ledger exactly.
   - **Reinvestment of freed cash:** When a position exits early via intraday take-profit on day `i`, net proceeds (`exit_value - fee`) are credited to `sleeve["cash"]` at day `i` close and earn **0% interest** until the next scheduled rebalance (`review` day, every `H=5` sessions for V0 or `H=10` sessions for V4). On the next review day open, `decision_v3.py`'s normal buy logic allocates `sleeve["cash"]` across all open slots (`N - len(pos)`) into Top-N candidates (respecting 100/200-share lots, opening-limit buy blocks, and affordability).
   - **Accounting Closure:** Exact daily open-cash identity, daily NAV decomposition (`overnight + intraday_gross - total_fee - writeoff`), and terminal asset-PnL closure are asserted on every run.

---

## 4. Full Pre-Registered Grid (All Cells Reported; No Best-Cell Selection)

| Dimension | Values | Count |
|---|---|---:|
| **Sigma estimator** | Close-to-Close (`cc`), Parkinson (`parkinson`), Garman-Klass (`gk`), Rogers-Satchell (`rs`) | 4 |
| **Estimation window ($W$)** | `20`, `60` trading days | 2 |
| **Multiplier ($k$)** | `0.5`, `0.75`, `1.0`, `1.5`, `2.0`, `3.0` | 6 |
| **Horizon scaling ($h$)** | `sqrt` ($h = \text{days held so far}$), `flat` ($h = 1$) | 2 |
| **Bar resolution** | `1m` (1-minute), `5m` (5-minute) | 2 |
| **Fill rule** | `conservative`, `stress` | 2 |
| **Portfolio variant** | `V0` (Primary, H=5, 2N buffer), `V4` (Secondary, H=10, 2N buffer) | 2 |

- **Total grid cells:** `4 × 2 × 6 × 2 × 2 × 2 = 384` cells for **V0** (Primary) + `384` cells for **V4** (Secondary) = **768** full ledger backtests, plus `2` time-exit baselines (`V0`, `V4`).
- **Estimator definitions (strictly causal on `t <= entry_idx`, corporate-action adjusted):**
  - `cc`: $\sqrt{\frac{1}{n-1} \sum (r_t - \bar{r})^2}$, where $r_t = \ln\!\left(\frac{C_t f_t}{C_{t-1} f_{t-1}}\right)$.
  - `parkinson`: $\sqrt{\frac{1}{4 \ln 2} \cdot \frac{1}{n} \sum [\ln(H_t / L_t)]^2}$.
  - `gk`: $\sqrt{\max\!\left(0, \frac{1}{n} \sum \left[\frac{1}{2}(\ln(H_t/L_t))^2 - (2\ln 2 - 1)(\ln(C_t/O_t))^2\right]\right)}$.
  - `rs`: $\sqrt{\max\!\left(0, \frac{1}{n} \sum \left[\ln(H_t/C_t)\ln(H_t/O_t) + \ln(L_t/C_t)\ln(L_t/O_t)\right]\right)}$.

---

## 5. Primary Test & Interpretation Rule (Fixed)

- **Primary Specification (Fixed):**
  - Portfolio: **V0** (`C1_POS`, `H=5`, `2N=100` buffer)
  - Sigma estimator: **Parkinson-20** (`parkinson`, $W=20$)
  - Scaling: **`sqrt`** ($h = \text{days held so far}$)
  - Bar resolution: **`5m`** (5-minute bars)
  - Fill rule: **`conservative`** (with **`stress`** required for survival confirmation)
  - Metric: **Net annualized return difference vs V0 time-exit** ($\Delta\text{Net Ann} = \text{Net Ann}_{\text{TP}}(k) - \text{Net Ann}_{\text{time-exit}}$) evaluated across all 6 values $k \in \{0.5, 0.75, 1.0, 1.5, 2.0, 3.0\}$.
- **Pre-Registered Pass / Fail (Interpretation Rule):**
  - The study counts as **POSITIVE** if and only if **BOTH** of the following hold on the fixed Primary specification (V0, `parkinson_20`, `sqrt`, `5m`):
    1. There exists a **contiguous range of at least 3 adjacent $k$ values** (from ordered grid `[0.5, 0.75, 1.0, 1.5, 2.0, 3.0]`) for which $\Delta\text{Net Ann} > 0$ under **`conservative`** fill in **ALL THREE individual validation years (`2022`, `2023`, and `2024`) simultaneously** (same contiguous 3+ $k$ range positive in every year); **AND**
    2. That same contiguous 3+ $k$ range **survives the `stress` fill** ($\Delta\text{Net Ann} > 0$ in all three years `2022`, `2023`, and `2024` under `stress` fill).
  - Otherwise, the study counts as **NEGATIVE** (isolated positive cells, single-year gains, or improvements that vanish under `stress` fill are classified as **noise** — no best-cell selection).

---

## 6. Required Reporting & Diagnostics

1. **Opening Net Returns Table** (`ALL 2022–2024`, `2022`, `2023`, `2024`): Net Ann, Net MDD, Net Sharpe, Annual Turnover, and $\Delta$Net Ann vs time-exit for V0 time-exit vs Primary (`parkinson_20`, `sqrt`, `5m`, `conservative` and `stress`) at every $k \in \{0.5, 0.75, 1.0, 1.5, 2.0, 3.0\}$.
2. **Trade-Level Diagnostics by Year (`ALL`, `2022`, `2023`, `2024`) for Primary across all $k$:**
   - **Fill rate:** fraction of closed trades exited by intraday take-profit limit sell (assigned by exit year).
   - **Average capture vs scheduled exit:** among TP-filled trades, mean return difference $(P_{\text{TP,adj}} - P_{\text{sched,adj}}) / P_{0,\text{adj}}$ (and relative price capture $P_{\text{TP,adj}} / P_{\text{sched,adj}} - 1$), where $P_{\text{sched,adj}}$ is the deterministic counterfactual open exit price under the V0/V4 buffer-retention rule (plus initial-horizon `entry_idx + H` open comparison).
   - **Opportunity cost rate:** among TP-filled trades, fraction of trades where $P_{\text{sched,adj}} > P_{\text{TP,adj}}$ (price ends strictly higher at the scheduled exit), plus mean conditional missed gain.
3. **Heatmaps (PNG under `D:\quant\research_reframe\l7\i020\results\`):**
   - $\Delta$Net Ann over `(8 estimators × 6 k values)` per bar resolution (`1m`, `5m`) and year (`ALL`, `2022`, `2023`, `2024`) for V0 (and summary heatmaps for `flat`, `stress`, and secondary `V4`).
4. **Secondary Variant (`V4`, `H=10`):** Complete grid computed and reported alongside V0 using identical definitions.
5. **Causality & Mechanics `pytest` Suite (`test_i020.py`):**
   - $\hat{\sigma}$ uses strictly data `<= entry_day` (future shock invariance test).
   - A-share T+1 enforcement (same-day huge spike never triggers fill).
   - No look-ahead within bars (bar-by-bar vs fast threshold equivalence; stress fill requires consecutive same-day bar and cannot trigger on final bar of day).
   - Up-limit guard blocks fills at/above statutory up-limit.
   - $k = \infty$ (disabled TP) reproduces unmodified `decision_v3.py` V0 and V4 bit-for-bit (`< 1e-12`).
   - Strict date guard (`<= 2024-12-31`, rejects `>= 2025-01-01`).
