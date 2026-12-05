# Pre-Registration: L7 Defensive Ballast Portfolio Experiment (I014 / I021)

- **Trial family:** `l7_ballast` (logged to `D:\quant\research_reframe\research_log\attempts.jsonl`)
- **Related ideas:** `I014` (defensive sector/group roles), `I021` (ballast allocation for unused exposure)
- **Status:** Pre-registered **before** computing any ballast return, portfolio combination, heatmap, or ex-BSE ledger result.
- **Data boundary (hard rule):** Strictly `< 2025-01-01` (`max_date_read <= 2024-12-31`). Zero reads `>= 2025-01-01` or `>= 2026-10-01` (pushed down to Parquet readers AND asserted on every loaded frame). Zero interpolation of missing, suspended, inactive, or warmup values.
- **Compute & code discipline:** Windows CPU-only (`D:\quant\.venv\Scripts\python.exe`), process tree RSS `<= 5.0 GiB` (monitored and asserted). `D:\quant\qmt` untouched. `D:\quant\research_reframe\decision_v3.py` and `l7/roles/*` remain unmodified.

---

## 1. Research Question & Motivation

Prior L7 studies established three empirical facts on `< 2025-01-01` data:
1. `l7/roles/ROLES_REPORT.md`: Sector and sub-group market roles relative to cap-weighted indices persist (trailing role predicts next-20-day role with HAC `t = 4–10`); the six big state banks (`BIG6_BANKS`) were the strongest defensive group in 2020–2024; and in 25/31 SW-L1 sectors the top-10 most-traded stocks (`SW_CORE`) had lower down-beta than the rest (`SW_REST`).
2. `l7/e/REPORT.md`: The stock strategy `C1_POS` (`decision_v3.py`, V0 `H=5` and V4 `H=10` net tick-cost ledgers) is ~100% small caps with full-sample drawdowns of `-37.3%` (V0) and `-39.0%` (V4) over 2022–2024.
3. `l7/t/REPORT.md`: A fixed ~72% exposure cut drawdown as well as any learned timing model.

**Question:** Instead of holding the unused `(1 - w)` fraction of capital in 0%-return cash, does holding a causal defensive **ballast** improve the combined portfolio?

---

## 2. Data Inputs & Cleaning Rules (Zero Look-Ahead, Zero Interpolation)

1. **Strategy NAVs (`C1_POS`, 2022-01-12 .. 2024-12-31, 720 trading days):**
   - **Full-universe `V0` and `V4` net ledgers:** Loaded from `D:\quant\research_reframe\l7\e\results\e_daily.parquet` (`variant in ('V0', 'V4')`, `basis == 'net'`), and cross-verified against `decision_v3.run_ledger` (`< 1e-12` tolerance).
   - **Mandatory robustness lens — `V0_exBSE` and `V4_exBSE` net ledgers:** Re-computed via unmodified `decision_v3.run_ledger` with identical `PolicyV3` parameters (`V0`: `H=5, 2N=100` buffer; `V4`: `H=10, 2N=100` buffer; `N=50`, `1,000,000 RMB`, tick costs, 100/200 lots, opening-limit buy blocks, one-price lower-limit sell retries, `carry` valuation, `e_t ≡ 1.0`), excluding all Beijing Stock Exchange symbols (`~symbol.str.contains("XBSE")`) from `fold{2023,2024,2025}_POS.parquet` predictions before ranking and execution.
2. **Stock Panel (`2018-01-02 .. 2024-12-31`):**
   - Exact canonical pipeline from `l7/roles/data_loader.py`: `2018–2019` from `D:\quant\research_reframe\data\daily_ext_2011_2019.parquet` and `2020–2024` from `D:\quant\research_reframe\data\panel.parquet` (read year-by-year with `< 2025-01-01` filter, cleaned via `clean_raw_daily_frame`), point-in-time Shenwan L1 industry (`start_date <= date`, recode-unified) from `D:\quant\research_reframe\data\sw_industry_pit.parquet`, and backward point-in-time adjustment factors (`fac_date <= date`) from `D:\quant\复权因子\all.parquet` (verified identical to `panel.parquet` `factor` to Float32 precision).
   - Adjusted price `adj_close = close * adj_factor` retained for exact buy-and-hold within-month mark-to-market (`carry` valuation on suspended days; zero price interpolation). Contiguous 1-day adjusted returns (`day_id - prev_day_id == 1`) used for the `l7/roles` daily group return matrix.
3. **Cap-Weighted Indices (`2018-08-24 .. 2024-12-31`):**
   - Loaded from `D:\quant\cb_quant_db\data\parquet\index_daily\source=pytdxdata\` with predicate `< 2025-01-01` (skipping `year>=2025` partitions), deduplicated by `(symbol, date)` keeping latest `collected_at`.
   - `sh000001` (SSE Composite) is used for trailing down-beta selection and `SSE < -1%` stress-day evaluation; `sh000300` (CSI 300) is used for `B-index`.

---

## 3. Pre-Registered Ballast Definitions (All Strictly Causal, Monthly Re-Selection)

Let $t_{\text{reb}}$ denote the **last trading day of each calendar month** (known from the trading calendar). Every ballast's holdings for the following calendar month ($t_{\text{reb}} < t \le t_{\text{reb,next}}$) are selected strictly from data dated $\le t_{\text{reb}}$:

| Ballast ID | Definition (Strictly Causal, Data $\le t_{\text{reb}}$) |
|---|---|
| **`B-cash`** | 0% daily return (cash control). |
| **`B-big6`** | Equal weight of the six big state banks (`601398.XSHG`, `601939.XSHG`, `601288.XSHG`, `601988.XSHG`, `601328.XSHG`, `601658.XSHG`) that are tradable on $t_{\text{reb}}$ (5 banks in 2019 prior to `601658.XSHG` IPO on `2019-12-10`; all 6 banks from 2020-01 through 2024-12). |
| **`B-role(60)`** | From the `l7/roles` 97-group primary universe (`BIG6_BANKS` + active `SW_ALL:*`, `SW_CORE:*`, `SW_REST:*`; excluding sensitivity series `BIG6_BANKS_TAW`), compute each group's trailing 60-trading-day `down_beta` vs SSE (`sh000001`) over $[t_{\text{reb}}-59, t_{\text{reb}}]$ using the exact `l7/roles/metrics.py` rule (OLS slope with intercept on SSE `< 0` days, requiring group active on $t_{\text{reb}}$, $\ge \lceil 0.8 \cdot 60 \rceil = 48$ valid days, $\ge 5$ down-days, $\text{Var}(r_{\text{SSE}}) > 10^{-10}$). Select the **3 groups with the lowest `down_beta`** (deterministic tie-break: `group_id` ascending). Allocate weight `1/3` to each of the 3 groups, equal-weighting the constituent stocks inside each group as of $t_{\text{reb}}$ (`1/(3|g|)` per stock; weights summed for any stock appearing in multiple selected groups). |
| **`B-role(120)`** | Identical to `B-role(60)` with trailing window $W = 120$ trading days ($[t_{\text{reb}}-119, t_{\text{reb}}]$, requiring $\ge \lceil 0.8 \cdot 120 \rceil = 96$ valid days). During early-2019 warmup months before 120 index return days exist (`2019-01..2019-02`, no valid `down_beta`), holds 0%-return cash with no backfilling/interpolation. Fully active every month of `2019-03..2024-12` (including 100% of `2022–2024`). |
| **`B-core`** | On $t_{\text{reb}}$, take all tradable stocks with valid point-in-time `sw_l1` (as of $t_{\text{reb}}$), rank within each active `sw_l1` sector by trailing 60-trading-day turnover `sum(amount over [t_reb-59, t_reb])` descending (tie-break: `symbol` ascending), select the top-10 stocks per sector (`SW_CORE`), and equal-weight all selected stocks (`1 / N_core`). |
| **`B-index`** | CSI 300 (`sh000300`) daily index returns (plain cap-weighted equity reference; 0% internal constituent turnover). |

*Note on group constituents at $t_{\text{reb}}$ for `B-role(W)`:* `BIG6_BANKS` = active Big-6 stocks on $t_{\text{reb}}$; `SW_ALL:c` = all tradable stocks on $t_{\text{reb}}$ with PIT `sw_l1 == c`; `SW_CORE:c` = top-10 of `sw_l1 == c` by `[t_reb-59, t_reb]` turnover; `SW_REST:c` = remaining (`rank > 10`) tradable stocks in `sw_l1 == c`. Inside the `l7/roles` group-return matrix used to compute trailing `down_beta`, daily `SW_CORE` / `SW_REST` returns follow `l7/roles/data_loader.py` verbatim (ranking day $\tau$ by `[τ-60, τ-1]`, strictly excluding day $\tau$).

---

## 4. Combined Portfolio Mechanics, Monthly Rebalancing & Cost Model

- **Weight Grid (6 levels, ordered):** $w \in \{1.0, 0.9, 0.8, 0.7, 0.6, 0.5\}$ in `C1_POS` strategy NAV, and $(1 - w)$ in the ballast.
- **Total Grid Size:** `6 ballasts × 6 weights = 36` cells per strategy ledger (`V0`, `V4`, `V0_exBSE`, `V4_exBSE`) = `144` portfolio trajectories (plus `6` standalone ballast-only trajectories over `2019–2024`).
- **Initialization:**
  - Combined portfolio (`2022-01-12 .. 2024-12-31`, 720 days): initialized at `2022-01-12` close (matching `e_daily.parquet` day 0 where `nav = 1.0`, `return_ = 0.0`, and first C1_POS trades execute on `2022-01-13`) with target weights $w$ in strategy and $(1-w)$ in the ballast basket selected as of the prior month-end `2021-12-31`. Active returns run `2022-01-13 .. 2024-12-31`.
  - Ballast-only (`2019-01-02 .. 2024-12-31`, 1,456 days): initialized at `2018-12-28` close (first return day `2019-01-02`) with basket selected as of `2018-12-28`.
- **Within-Month Drift (No Daily Rebalancing):**
  - Strategy sleeve compounds daily by $1 + r_{S,t}$ (already net of tick-adjusted execution fees inside `decision_v3`).
  - Ballast sleeve compounds buy-and-hold per constituent stock via adjusted close `adj_close = close * adj_factor` (`carry` mark on suspended days without interpolation; full return realized upon resumption; delisted/permanently halted stocks carried at last mark until removed at month-end).
  - Pre-rebalance portfolio NAV on day $t$: $V_t^{\text{pre}} = V_{S,t} + V_{B,t}$, with drifted portfolio weights $w_{S,t}^{\text{pre}} = V_{S,t}/V_t^{\text{pre}}$ and $\omega_{i,t}^{\text{pre}} = v_{i,t}/V_t^{\text{pre}}$.
- **Monthly Rebalance & Cost (20 bp per unit one-way turnover):**
  - Triggered at the close of every calendar month-end trading day $t_{\text{reb}}$ that is followed by at least one subsequent trading day in the evaluation window (no terminal rebalance on `2024-12-31`).
  - Target post-rebalance portfolio weights: $w$ in strategy and $\omega_{i,t}^{\text{target}} = (1 - w)\tilde{\omega}_{i,t}$ across ballast constituents (for `B-cash`, a single cash slot with target weight $1 - w$; for `B-index`, a single index slot with target weight $1 - w$).
  - Unified one-way portfolio turnover (capturing both rebalancing flow between sleeves AND ballast constituent turnover without double counting):
    $$\text{TO}_{1\text{-way}, t} = \frac{1}{2}\left(\left|w - w_{S,t}^{\text{pre}}\right| + \sum_{i \in \text{ballast}} \left|\omega_{i,t}^{\text{target}} - \omega_{i,t}^{\text{pre}}\right|\right)$$
    - Check special cases:
      - At $w = 1.0$: $\text{TO}_{1\text{-way}, t} = 0$, cost $= 0$ (reproduces `C1_POS` net ledger bit-for-bit).
      - For `B-cash` at $w < 1.0$: $\text{TO}_{1\text{-way}, t} = |w - w_{S,t}^{\text{pre}}|$ (matches `l7/t` `20 bp * |Δe|`).
      - For ballast-only ($w = 0.0$): $\text{TO}_{1\text{-way}, t} = \frac{1}{2}\sum_i |\tilde{\omega}_{i,t}^{\text{target}} - \tilde{\omega}_{i,t}^{\text{pre}}|$.
  - Rebalancing cost deducted at close of $t_{\text{reb}}$:
    $$c_t = 0.0020 \cdot \text{TO}_{1\text{-way}, t}, \qquad V_t^{\text{post}} = V_t^{\text{pre}}(1 - c_t)$$
  - Sleeves are reset to exact target weights on $V_t^{\text{post}}$ for the next month. Daily net return is $r_t = V_t^{\text{post}} / V_{t-1}^{\text{post}} - 1$.
  - *(Diagnostic transparency check: we also log a 2× cost stress check charging 20 bp per leg on every risky trade, without altering the pre-registered primary rule.)*

---

## 5. Evaluation Samples & Reported Metrics

1. **Combined Portfolio Evaluation (`2022-01..2024-12`):**
   - Slices: `ALL 2022-2024`, `2022`, `2023`, `2024`, and mandatory robustness slice **`ex-2024-09..11`** (excluding `2024-09-01 <= date <= 2024-11-30`, matching `l7/t/c1_pos_eval.py`).
   - Evaluated across all 4 strategy ledgers: **`V0`**, **`V4`**, **`V0_exBSE`**, **`V4_exBSE`**.
2. **Ballast-Only Evaluation (`2019-2024`):**
   - Standalone ballasts (`w = 0.0`, net of 20 bp/unit monthly turnover) over `ALL 2019-2024`, per year `2019..2024`, `ALL 2022-2024`, and `ex-2024-09..11`.
3. **Metrics Reported for Every `(ballast, w)` Cell:**
   - `net_ann`: annualized net return $( \prod (1+r_t) )^{252/n} - 1$
   - `max_drawdown` (`MDD`): $\min_t (\text{NAV}_t / \max_{0 \le s \le t} \text{NAV}_s - 1)$
   - `sharpe`: annualized Sharpe ratio $\bar{r} / s_r \cdot \sqrt{252}$ (`ddof=1`, $r_f = 0$)
   - `calmar`: `net_ann / |MDD|`
   - `corr_with_strategy`: Pearson correlation between standalone monthly-rebalanced ballast daily net return and `C1_POS` strategy daily net return on the evaluation slice
   - `ret_sse_lt_m1`: mean daily net portfolio return on trading days where SSE (`sh000001`) `< -1%`
   - Plus annual one-way turnover and annual cost drag (bp/yr).

---

## 6. Fixed Verdict Criteria (No Best-Cell Selection)

For a given strategy ledger and a given ballast $B \in \{\text{B-big6}, \text{B-role(60)}, \text{B-role(120)}, \text{B-core}, \text{B-index}\}$:
- At each weight $w$ in the ordered grid `[1.0, 0.9, 0.8, 0.7, 0.6, 0.5]`, cell `(B, w)` **passes** vs `B-cash` at the **same** $w$ iff:
  1. $\text{Sharpe}(B, w) > \text{Sharpe}(\text{B-cash}, w)$ (strictly improves Sharpe), **AND**
  2. $\text{MDD}(B, w) \ge \text{MDD}(\text{B-cash}, w)$ (does **not** worsen max drawdown; equivalently $|\text{MDD}(B, w)| \le |\text{MDD}(\text{B-cash}, w)|$).
  *(Note: at $w = 1.0$, $\Delta\text{Sharpe} = 0$, so $w = 1.0$ never passes; any 3-adjacent-$w$ run must occur inside $\{0.9, 0.8, 0.7, 0.6, 0.5\}$.)*
- **Verdict = `HELPS`** iff:
  - In the **full sample (`ALL 2022–2024`)**, cell `(B, w)` passes for **at least 3 adjacent $w$ values**, **AND**
  - In the **`ex-2024-09..11` sample**, cell `(B, w)` passes for **at least 3 adjacent $w$ values**.
- **Verdict = `DOES NOT HELP`** otherwise.
- We also verify and report whether the verdict holds on `V0`, `V4`, `V0_exBSE`, and `V4_exBSE`, and whether the *same* 3+ adjacent $w$ block passes across both samples. **No best cell is picked**; the entire `(ballast × w)` surface is shown in tables and PNG heatmaps under `D:\quant\research_reframe\l7\ballast\results\`.

---

## 7. Required Artifacts & Verification Tests

1. **Pre-registration:** `D:\quant\research_reframe\l7\ballast\PREREG.md` (this file, written prior to any computation).
2. **Code & Results:** `D:\quant\research_reframe\l7\ballast\` (`config.py`, `data.py`, `ballasts.py`, `portfolio.py`, `plots.py`, `report.py`, `run_ballast.py`, `test_ballast.py`), results and PNG heatmaps under `D:\quant\research_reframe\l7\ballast\results\`.
3. **`pytest` Causality & Mechanics Suite (`test_ballast.py`):**
   - Future-shock invariance test: perturbing stock returns, turnover, or SSE returns on days $> t_{\text{reb}}$ leaves monthly ballast selections (`B-big6`, `B-core`, `B-role(60)`, `B-role(120)`) on $t_{\text{reb}}$ **bit-for-bit identical**.
   - Rebalance lag enforcement: selections made at $t_{\text{reb}}$ take effect starting strictly on $t_{\text{reb}} + 1$ (never applied retroactively to $t_{\text{reb}}$).
   - Weight-sum, overlap-aggregation, and turnover/cost accounting closure tests (including $w = 1.0$ exact reproduction and `B-cash` flow cost identity).
   - Hard date boundary guard rejecting any data $\ge 2025\text{-}01\text{-}01$ or $\ge 2026\text{-}10\text{-}01$.
4. **Final Report:** `D:\quant\research_reframe\l7\ballast\REPORT.md`, opening with the returns table (`ALL 2022–2024`, `2022`, `2023`, `2024`; `w=1.0` cash baseline and `w=0.7` for each ballast; columns `Net Ann`, `MDD`, `Sharpe`), followed by the full surface, ballast-only 2019–2024 analysis, robustness lenses (`ex-2024-09..11`, `V4`, `ex-BSE`), PNG heatmaps, and closing with the returns table and verdict.
5. **Audit Log:** Logged to `D:\quant\research_reframe\research_log\attempts.jsonl` with `trial_family="l7_ballast"`, `test_access=false`, `holdout_access=false`, `max_date_read="2024-12-31"`.
