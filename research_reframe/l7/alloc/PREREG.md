# Pre-Registration: L7 Portfolio Allocation Experiment (v0.2 — Rulings 1–5)

- **Trial family:** `l7_alloc` (logged to `D:\quant\research_reframe\research_log\attempts.jsonl`)
- **Design spec:** `D:\quant\research_reframe\l7_design\L7_ALLOC_SYNTHESIS_v0.2.md` (Rulings 1–5 only; Ruling 6 / Module H is explicitly out of scope here).
- **Reviews addressed:** `L7_ALLOC_REVIEW_opus.md` and `L7_ALLOC_REVIEW_gemini.md` (eliminating cash-in-covariance degeneracy, collinear 95-asset universe, frictionless daily-rebalanced baskets, day-$t$ suspension look-ahead, post-hoc `BIG6` inclusion, and unpowered 3-year verdicts).
- **Status:** Frozen and written **before** computing any sector basket returns, optimization trajectories, bootstrap statistics, permutation nulls, or ex-BSE `C1_POS` ledgers.
- **Hard data boundaries:** Strictly `< 2025-01-01` (`max_date_read <= 2024-12-31`). Zero reads `>= 2025-01-01` or `>= 2026-10-01` (pushed down to every Parquet scan AND asserted on every loaded DataFrame). Zero interpolation of missing, suspended, inactive, or warmup values (suspensions remain `NULL` in price/return panels; never treated as 0% return).
- **Compute & code discipline:** Windows, CPU-only (`D:\quant\.venv\Scripts\python.exe`), process-tree RSS `<= 5.0 GiB` (monitored and asserted). `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, `p0_1_tick_cost.py`, and `l7/{roles,e,t}/*` remain unmodified.

---

## 1. Decision Separation (Ruling 1)

1. **Risky allocation (solved by convex optimization):** Weights $w \in \mathbb{R}^{N_t}$ over **risky assets only**, long-only and fully invested:
   $$w_i \ge 0 \quad \forall i, \qquad \sum_{i=1}^{N_t} w_i = 1.$$
   Cash is **never** placed inside the risky optimization simplex or covariance matrix.
2. **Cash overlay (not optimized here):** Scaling total risky exposure vs cash is a timing decision (already null in Module T, $p = 0.986$). To separate genuine allocation value from scalar de-risking and static diversification, we include two mandatory non-optimized benchmarks:
   - **Vol-matched book+cash:** $r_t = e^\star r_{\text{book}, t}$ where $e^\star = \min(1, \hat{\sigma}_{\text{arm}} / \hat{\sigma}_{\text{book}})$ matches the realized full-sample annualized volatility of `MinVar-LW` (and reported per-arm in the factorial diagnostics).
   - **Static average-weight control `Static(w̄)`:** Holds each arm's realized time-average weights $\bar{w}_i$ statically across the evaluation period (renormalized over active assets at era transitions, rebalanced only for drift at the cell's rebalance frequency, paying real ledger costs), isolating *dynamic* walk-forward optimization from *static* diversification.

---

## 2. Universe, Investable Sector Baskets & Cost Model (Ruling 2)

### 2.1 Confirmatory Universe (Track 1, 2015–2024)
- **Risky assets:** The small-cap book **`sg0`** (`D:\quant\research_reframe\l7\t\results\sg0_daily_2011_2024.parquet`, causal weekly EW bottom-tercile index from Module T) **plus** disjoint point-in-time **SW-L1 Top-10 monthly-rebalanced sector baskets**.
- **No collinear/overlapping combinations:** Never combine `SW_ALL`, `SW_CORE`, and `SW_REST`. Each SW-L1 sector appears exactly once as a single investable Top-10 basket.
- **`BIG6_BANKS` excluded from confirmatory universe:** `BIG6_BANKS` was selected post-hoc after observing 2022–2024; it is reported strictly as a labeled **descriptive sensitivity** only.
- **Taxonomy eras (zero cross-era fabrication):**
  - Clean A-share stock panel (`2013-09-01 .. 2024-12-31`, strictly `< 2025-01-01`): `2013-09..2019-12` from `daily_ext_2011_2019.parquet` and `2020-01..2024-12` from `panel.parquet` cleaned via `clean_raw_daily_frame` (no B-shares, no pre-2021-11-15 BSE, deduped recoded symbols), PIT `sw_l1` via `attach_sw_pit_unified(..., recode_map=SW_RECODE_MAP)`, backward PIT adjustment factors (`fac_date <= date`).
  - **SW2014 start (`2014-02-21`):** All 28 SW2014 sector baskets initialize cleanly on `2014-02-21` (first monthly rebuild at close of `2014-02-21` executing `2014-02-24`, then every month-end thereafter; zero SW2003→SW2014 chaining). By `2014-12-31`, all 28 SW2014 sectors have `213` valid daily returns — 100% warmed up for `W = 60` and primary `W = 120` on `2015-01-05`! For `W = 250`, sectors enter once they reach `250` valid trading days (`2015-03`), with `sg0` holding 100% during the initial ~2 months until sectors qualify.
  - **SW2014 → SW2021 transition (`2021-07-30`):**
    - The 27 audited 1-to-1 continuous codes (`SW14 ∩ SW21`) continue smoothly with PIT SW2021 constituents rebuilt at `2021-07-30`.
    - Retired `210000` (Mining) terminates cleanly on `2021-07-29`; any allocator holding in `210000` is liquidated at `2021-07-30` paying full sell cost.
    - The 4 new SW2021 codes (`740000`, `750000`, `760000`, `770000`) start baskets at `2021-07-30` (first return `2021-08-02`) and enter the optimizer's active set only at the first rebalance date where they have $\ge W$ contiguous valid daily returns (never pairwise-complete $\hat{\Sigma}$).

### 2.2 Monthly-Rebalanced Top-10 Sector Basket Ledger (Layer 1)
Each SW-L1 sector $s$ is simulated as an auditable buy-and-hold stock ledger (`capital = 1,000,000 RMB`, matching `decision_v3`):
- **Strictly causal selection (close of month-end $t_{\text{reb}}$, zero day-$t$ suspension peek):**
  - Eligible stocks for sector $s$: PIT `sw_l1 == s` on $t_{\text{reb}}$, tradable on $t_{\text{reb}}$ (finite positive OHLC, `volume > 0`, `amount > 0`, finite `adj_factor > 0`, not `suspect_action`), and positive trailing 60-trading-day amount over $[t_{\text{reb}}-59, t_{\text{reb}}]$.
  - Select Top-10 by trailing 60-day amount descending (deterministic tie-break: `symbol` ascending). Day $t_{\text{reb}}+1$ tradability is **never** inspected during selection.
- **Execution at open of $t_{\text{reb}}+1$ (exact `decision_v3` / `p0_1_tick_cost` mechanics):**
  - Target per-stock value = `open_nav_before / len(target_set)`.
  - Sells execute first (outgoing names + trims of continuing names above target by $\ge 1$ lot), then buys/top-ups to target lots (`100` shares; `200` shares minimum for STAR `688/689` via `decision_v3._lot_round_buy`).
  - **Execution blocks:** Suspended stocks or opening upper-limit stocks (`at_limit(..., up=True)`) cannot be bought (unspent cash remains in cash). Suspended stocks or one-price lower-limit stocks (`at_limit(..., up=False)` with `high == low`) cannot be sold and remain pending until the first tradable open.
  - **Exact ledger fees:** Every buy and sell calls `decision_v3.compute_fees(value, sigma, amount, sell, date, price=op, spread_mode='tick')`, charging:
    - Commission: `2 bp`, with `5 RMB` minimum per ticket (`minimum_premium = max(0, 5 - commission)`),
    - Stamp duty (sell only): `10 bp` before `2023-08-28`, `5 bp` from `2023-08-28` onward,
    - Tick half-spread: `max(5 bp, 0.5 * 0.01 / open)`,
    - Square-root impact: `min(0.10, sigma_prev * sqrt(value / amt20_prev))` using strictly $t-1$ `vol20` and `amt20`.
- **Suspensions & mark-to-market:**
  - In the underlying stock panel, suspended days have `NULL` prices and `NULL` returns (zero interpolation, zero 0%-return fabrication).
  - Inside the buy-and-hold basket ledger, held shares of a suspended stock are marked at last traded adjusted close (`carry` valuation, identical to `decision_v3`) and realize 100% of the suspension-gap return on the resumption day (no silently dropped gap losses).
  - **Causal stale-position settlement (`stale_settle_days = 60`, bug-fix addendum):** If an outgoing stock in `pending_sells` remains untraded for $\ge 60$ consecutive trading days (e.g., permanent share-swap mergers such as `601299.XSHG` CSR/CNR in 2015, `000024.XSHE`, `600005.XSHG`, `000562.XSHE`, or completed delistings), it is causally settled to cash at its last traded adjusted mark minus full sell fees and removed from `pos` so its proceeds redeploy at the next monthly rebuild rather than remaining as a multi-year zero-variance zombie position.
  - Inactive/pre-launch/retired sector dates have `NULL` basket returns.

### 2.3 Allocation Layer Cost & Fixed Penalty $\lambda$ (Layer 2)
At every allocation rebalance date $t_{\text{reb}}$ (decision at close $t_{\text{reb}}$, new weights take effect on trading day $t_{\text{reb}}+1$):
- **Causal ledger buy/sell cost rates $(c_{\text{buy}, i}(t), c_{\text{sell}, i}(t))$:**
  - For each active sector basket $s$: computed causally from its constituent stocks as of $t_{\text{reb}}$ (equal-weighted average of `decision_v3.compute_fees(ticket_val, sigma, amt20, sell=False/True, date=t_exec, price=close_t, spread_mode='tick') / ticket_val` at reference sleeve slice `100,000 RMB` = `10,000 RMB`/stock, automatically reflecting tick half-spread, 2bp commission + 5 RMB min, impact, and the `2023-08-28` stamp-duty cut).
  - For the small-cap book (`sg0` in Track 1; `C1_POS` in Track 2): fixed directly from the canonical `decision_v3` `C1_POS` tick ledger (`l7/e/results/e_costs.csv`, measured `43.3–43.7 bp` RT): `18.0 bp` buy, `28.0 bp` sell before `2023-08-28` (`46.0 bp` RT), and `18.0 bp` buy, `23.0 bp` sell from `2023-08-28` onward (`41.0 bp` RT; period average `~43.5 bp` RT).
- **Realized allocation turnover cost (deducted at rebalance transition):**
  $$\text{Cost}_t = \sum_{i} \left[ c_{\text{buy}, i}(t) (w_i^\star - w_{i, t^-})_+ + c_{\text{sell}, i}(t) (w_i^\star - w_{i, t^-})_- \right],$$
  where $w_{t^-}$ are the drifted pre-rebalance weights (with retiring assets forced to $w_i^\star = 0$ so full liquidation cost is paid). One-way allocation turnover is $\text{TO}_{1\text{-way}, t} = \frac{1}{2} \sum_i |w_i^\star - w_{i, t^-}|$.
- **Fixed optimizer turnover penalty $\lambda$ (Ruling 3, zero tuning):**
  $$\lambda_{\text{buy}, i}(t) = c_{\text{buy}, i}(t), \qquad \lambda_{\text{sell}, i}(t) = c_{\text{sell}, i}(t).$$
  Because shifting $1$ unit from asset $j$ to asset $i$ incurs $\lambda_{\text{sell}, j} + \lambda_{\text{buy}, i} = c_{\text{RT}}$, the penalty equals the exact measured round-trip cost per unit one-way turnover.

---

## 3. Factorial Design, Covariance, Expected Returns & Optimization (Ruling 3)

At every rebalance date $t_{\text{reb}}$ inside a `(W, freq)` cell, **every** arm optimizes over the **exact same active eligible asset set** $\mathcal{A}_t$ (assets active at $t_{\text{reb}}$ with $\ge W$ contiguous valid daily returns ending at $t_{\text{reb}}$):

### 3.1 Unified Convex Holding-Period Objective
Let $H = 21$ trading days for monthly rebalancing and $H = 5$ trading days for weekly rebalancing. All three terms have identical units (holding-period return):
$$w^\star = \arg\min_{w \ge 0, \, \mathbf{1}^T w = 1} \; \frac{\gamma}{2} w^T \hat{\Sigma}_{H, t} w - \hat{\mu}_{H, t}^T w + \sum_{i \in \mathcal{A}_t} \left[ \lambda_{\text{buy}, i}(t) (w_i - w_{i, t^-})_+ + \lambda_{\text{sell}, i}(t) (w_i - w_{i, t^-})_- \right],$$
with fixed primary risk aversion $\gamma = 5.0$ (standard literature default; $\gamma \in \{2, 5, 10\}$ reported as a descriptive sensitivity on the primary cell).

### 3.2 Covariance Input $\hat{\Sigma}_{H, t} = H \cdot \hat{\Sigma}_{\text{daily}, t}$ (strictly window $[t_{\text{reb}} - W + 1, t_{\text{reb}}]$)
1. **`none` ($\bar{\sigma}^2 I$):** At $\hat{\mu} = 0$, exact equal weight `1/N` ($w_i = 1 / |\mathcal{A}_t|$). When $\hat{\mu} \neq 0$, isotropic variance $\hat{\Sigma}_{\text{daily}} = \bar{\sigma}^2 I$ where $\bar{\sigma}^2 = \frac{1}{N} \sum_i \hat{\sigma}_i^2$ (pure rotation with zero vol-tilting and zero correlation hedging).
2. **`diagonal` ($\text{diag}(\hat{\sigma}_i^2)$):**
   - Closed-form **`Inv-Vol`** ($w_i \propto 1 / \hat{\sigma}_i$, diagonal ERC/risk parity) at $\hat{\mu} = 0$ (headline benchmark arm).
   - Cost-penalized **`Diag-MV`** solving the exact unified objective with $\hat{\Sigma}_{\text{daily}} = \text{diag}(\hat{\sigma}_i^2)$ (exact diagonal counterpart for ablation).
3. **`full` (Ledoit–Wolf $\hat{\Sigma}_{\text{LW}}$):** `sklearn.covariance.LedoitWolf(assume_centered=False)` on the exact $W \times |\mathcal{A}_t|$ trailing daily return matrix (strictly $\le t_{\text{reb}}$).

### 3.3 Expected Return Input $\hat{\mu}_{H, t}$ & Fixed Shrinkage Rule (strictly $\le t_{\text{reb}}$)
1. **`none`:** $\hat{\mu}_{H, t} \equiv \mathbf{0}$.
2. **`mom` (Moskowitz–Grinblatt 12-1 Industry Momentum):**
   - For each asset $i \in \mathcal{A}_t$ with $\ge 252$ valid trailing daily returns ending at $t_{\text{reb}}$: raw signal $s_i^{\text{mom}} = \prod_{\tau = t_{\text{reb}}-251}^{t_{\text{reb}}-21} (1 + r_{i,\tau}) - 1$ (formation 231 trading days, skipping the most recent 21 trading days).
   - Cross-sectionally standardized over assets with valid 12-1 history: $\tilde{s}_i = \text{clip}((s_i - \bar{s}) / \text{sd}(s), -3, +3)$ (winsorized at $\pm 3$, then re-demeaned so $\sum \tilde{s}_i = 0$). Eligible assets with $W \le n_i < 252$ receive neutral $\tilde{s}_i = 0.0$ (zero interpolation, identical active universe across arms).
3. **`rev` (Short-Term 1-Month Reversal):**
   - For each asset $i \in \mathcal{A}_t$ (always $\ge 21$ valid returns since $W \ge 60$): raw signal $s_i^{\text{rev}} = -\left(\prod_{\tau = t_{\text{reb}}-20}^{t_{\text{reb}}} (1 + r_{i,\tau}) - 1\right)$.
   - Same cross-sectional standardization and demeaning ($\tilde{s}_i$, $\sum \tilde{s}_i = 0$).
4. **Fixed shrinkage toward zero (Grinold–Kahn prior, zero free parameters):**
   $$\hat{\mu}_{\text{daily}, i} = \frac{\text{IC}_m}{\sqrt{21}} \hat{\sigma}_{\text{daily}, i} \tilde{s}_i, \qquad \hat{\mu}_{H, i} = H \cdot \hat{\mu}_{\text{daily}, i} - \overline{(H \cdot \hat{\mu}_{\text{daily}})},$$
   with fixed monthly predictive IC prior $\text{IC}_m = 0.05$ (shrinking raw cross-sectional return dispersion 95% toward zero and placing momentum and reversal on an identical, frequency-invariant expected-return scale with zero market-timing leakage).

### 3.4 Complete 3 × 3 Factorial Arms & Mechanism Contrasts
| $\hat{\Sigma}$ \ $\hat{\mu}$ | `none` ($\hat{\mu}=0$) | `mom` (12-1 Momentum) | `rev` (1-Month Reversal) |
|---|---|---|---|
| **`none`** | `1/N` | `Mom-EW` | `Rev-EW` |
| **`diagonal`** | `Inv-Vol` ($1/\sigma$) & `Diag-MV` ($1/\sigma^2$) | `Mom-Diag` | `Rev-Diag` |
| **`full` (Ledoit–Wolf)** | `MinVar-LW` | `Mom-MV` | `Rev-MV` |

- **Hedge value:** `MinVar-LW − Inv-Vol` (and `MinVar-LW − Diag-MV`) at $\hat{\mu} = 0$ (isolates off-diagonal correlation hedging from inverse-volatility tilting).
- **Rotation value:** `Mom-MV − MinVar-LW` (= P2) and `Rev-MV − MinVar-LW` at full LW $\hat{\Sigma}$ (plus diagonal and identity counterparts).
- **Shuffled-$\mu$ permutation null ($B_{\text{perm}} = 500$, fixed seed `20261203`):** At every rebalance date $t_{\text{reb}}$, randomly permute $\hat{\mu}_{H, t}$ across active assets $\mathcal{A}_t$ (keeping $\hat{\Sigma}_{\text{LW}}$, $w_{t^-}$, and $\lambda$ unchanged) and execute the full 2015–2024 walk-forward optimization 500 times for both `Mom-MV` and `Rev-MV`. Empirical permutation $p$-value: $p_{\text{perm}} = \frac{1 + \#\{\text{SR}_{\text{perm}} \ge \text{SR}_{\text{obs}}\}}{B_{\text{perm}} + 1}$.

---

## 4. Frozen Grid, Primary Tests (P1 / P2), Bootstrap & Holm (Rulings 4 & 5)

1. **Frozen Parameter Surface:**
   - Lookback window: $W \in \{60, 120, 250\}$ trading days.
   - Rebalancing frequency: $\text{freq} \in \{\text{weekly (ISO week-end)}, \text{monthly (calendar month-end)}\}$.
   - Evaluation samples: **`ALL 2015–2024`** (`2015-01-05 .. 2024-12-31`), **`ex-2024-09..11`** (excluding `2024-09-01 .. 2024-11-30`), each individual year **`2015 .. 2024`**, and taxonomy eras **`SW2014`** (`2015-01..2021-07`) vs **`SW2021`** (`2021-08..2024-12`).
2. **Primary Cell (fixed now):**
   - Universe: **`book sg0 + disjoint PIT SW-L1 Top-10 sector baskets`**
   - Parameters: **`W = 120`, `monthly` rebalancing, $\gamma = 5.0$, $\text{IC}_m = 0.05$, $\lambda = c_{\text{ledger}}$**
3. **Primary Confirmatory Family ($m = 2$, Holm–Bonferroni FWER control):**
   - **P1:** $\Delta\text{SR}_{P1} = \text{Sharpe}(\text{MinVar-LW}) - \text{Sharpe}(1/N)$
   - **P2:** $\Delta\text{SR}_{P2} = \text{Sharpe}(\text{Mom-MV}) - \text{Sharpe}(\text{MinVar-LW})$
4. **Statistical Test:**
   - Paired Politis–Romano (1994) **stationary bootstrap**, mean block length $= 20$ trading days, $B = 10,000$ replicates, fixed seed `20261203` (reusing `l7/t/stats_eval.py` methodology), plus Ledoit–Wolf (2008) HAC SE/z/p cross-check.
   - Holm step-down adjustment across $m = 2$ two-sided primary $p$-values ($p_{(1)}^{\text{Holm}} = \min(1, 2 p_{(1)})$, $p_{(2)}^{\text{Holm}} = \min(1, \max(p_{(1)}^{\text{Holm}}, p_{(2)}))$).
5. **Pre-Registered Verdict Criteria:**
   - **P1 PASS** iff primary cell $\Delta\text{SR}_{P1} > 0$, $p_{\text{Holm}, P1} < 0.05$, consistent across neighbouring cells ($\ge 4/6$ cells in $W \times \text{freq}$ have $\Delta\text{SR} > 0$), AND $\Delta\text{SR}_{P1} > 0$ on `ex-2024-09..11`. (We additionally check whether any gain comes from off-diagonal correlation hedging vs `Inv-Vol` and dynamic rebalancing vs `Static(w̄)`.)
   - **P2 PASS** iff primary cell $\Delta\text{SR}_{P2} > 0$, $p_{\text{Holm}, P2} < 0.05$, beats the 500-run shuffled-$\mu$ null ($p_{\text{perm}} < 0.05$), consistent across neighbouring cells ($\ge 4/6$ cells have $\Delta\text{SR} > 0$), AND $\Delta\text{SR}_{P2} > 0$ on `ex-2024-09..11`.
   - MDD is **descriptive only** (single-path statistic).

---

## 5. Descriptive 2022–2024 Real-Sleeve Track (Ruling 4 — No Verdict)

- Sleeves: `C1_POS` **`V4`** (H=10, 2N buffer), **`V0`** (H=5, 2N buffer) from `decision_v3` (`e_daily.parquet`), plus newly generated **`V4_exBSE`** and **`V0_exBSE`** via unmodified `decision_v3.run_ledger` excluding all BSE symbols (`is_bse_expr` from `cleaning.py`) strictly `<= 2024-12-31`.
- Reports:
  1. `C1_POS` proxy justification: correlation, beta, and down-beta to `sg0`, SW-L1 sector baskets, and post-hoc descriptive `BIG6_BANKS` (full `2022–2024` and `ex-2024-09..11`).
  2. Frozen primary configuration (`W = 120`, monthly, $\gamma = 5$, $\text{IC}_m = 0.05$, $\lambda = c_{\text{ledger}}$; evaluated once `C1_POS` completes its causal 120-day warmup, `2022-08..2024-12`, plus `W = 60` from `2022-05..2024-12`) across `V4`, `V0`, `V4_exBSE`, `V0_exBSE` (ALL and `ex-2024-09..11`).
  3. Post-hoc descriptive `BIG6_BANKS` sensitivity (explicitly flagged as hindsight-biased, never in primary verdict).
- Explicitly labeled **descriptive only** (no confirmatory verdict; 3-year Sharpe MDE = `0.89–1.25` and 97% BSE Oct–Nov 2024 profit concentration).

---

## 6. Planned Verification (`pytest`) & Deliverables

- Code under `D:\quant\research_reframe\l7\alloc\`: `config.py`, `baskets.py`, `optimizer.py`, `backtest.py`, `real_sleeve.py`, `plots.py`, `report.py`, `run_alloc.py`, `test_alloc.py`.
- `pytest` suite (`test_alloc.py`):
  1. Causality tests (future-shock invariance): perturbing stock prices/amounts/returns strictly after $t_{\text{reb}}$ leaves Top-10 sector selections, $\hat{\Sigma}_{\text{LW}}$ covariance matrices, $\hat{\mu}_{\text{mom}}$ / $\hat{\mu}_{\text{rev}}$ signals, and optimal weights $w^\star(t_{\text{reb}})$ **bit-for-bit identical**.
  2. Suspension & day-$t$ look-ahead tests: confirms suspended days are `NULL` (never 0% return or interpolated), day-$t$ suspension never alters $t-1$ Top-10 selection, and resumption-day gap returns are captured in the basket ledger.
  3. Optimizer & cost accounting tests: ADMM solver matches smooth split-variable SLSQP reference QP to `< 1e-6`, simplex & non-negativity closure, exact buy/sell asymmetric turnover cost accounting, zero-cost identity when $\Delta w = 0$, and full liquidation cost on sector retirement (`210000`).
  4. Hard date-boundary guards rejecting any date $\ge 2025\text{-}01\text{-}01$ or $\ge 2026\text{-}10\text{-}01$.
- Deliverables: `PREREG.md`, `REPORT.md`, PNG heatmaps and figures under `results/`, and audit records appended to `D:\quant\research_reframe\research_log\attempts.jsonl` (`trial_family="l7_alloc"`).
