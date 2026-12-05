# Pre-Registration: L7 Module D (IC → Net P&L Diagnosis, v0.2)

- **Author:** implementation sub-agent, 2026-12-04.
- **Authoritative Spec:** `D:\quant\research_reframe\l7_design\L7_DIAG_SYNTHESIS_v0.2.md` (Rulings R1–R11).
- **Experiment / Idea IDs:** `E019` / `I022` ("the IC → net P&L gap"; linked to `I012`, `I016`).
- **Trial family:** `l7_diag` (`fits = 0`, `test_access = false`, `holdout_access = false`).
- **Status:** Frozen and written **before** computing any diagnostic return, IC, Shapley value, null replicate, segment split, decay surface, or concentration metric. Its SHA-256 hash is recorded verbatim in `REPORT.md` and `attempts.jsonl`.
- **Governance disclosure:** This study is strictly **descriptive accounting** on the already-seen validation years `2022–2024` (folds `2023`, `2024`, `2025`) using frozen `C1_POS` predictions. Running Module D exhausts `2022–2024` for exploratory design discovery (`window_2022_2024_spent_for_design_discovery = true`). Downstream redesigns must be validated on `2015–2021` history where the pipeline permits or frozen on theory alone before any one-shot test on `>= 2025-01-01`. `V4` remains the validation-selected execution variant; Module D does not re-select.

---

## 1. Hard Data Boundaries & Contamination Guards (R1)

1. **Strict cutoff `date <= 2024-12-31` on EVERY data source**, enforced via predicate pushdown at read time AND explicit `assert max(date) <= dt.date(2024, 12, 31)` before any join, label derivation, or summary statistic:
   - **Market panel:** `D:\quant\research_reframe\data\panel.parquet` scanned with `(date >= 2020-01-02) & (date <= 2024-12-31)`.
   - **Frozen predictions (explicit filenames, NO glob):**
     - `D:\quant\research_reframe\l5\img\results\predictions\fold2023_POS.parquet` (assert years == `[2022]`)
     - `D:\quant\research_reframe\l5\img\results\predictions\fold2024_POS.parquet` (assert years == `[2023]`)
     - `D:\quant\research_reframe\l5\img\results\predictions\fold2025_POS.parquet` (assert years == `[2024]`)
   - **Index daily (CSI 1000 = `sh000852`):** `D:\quant\cb_quant_db\data\parquet\index_daily\source=pytdxdata\year=2018\month=08\part-0000.parquet` scanned with `trading_date <= 2024-12-31`, deduplicated by `(symbol, trading_date)`.
   - **PIT Shenwan L1 (for D2 within-industry IC only):** `D:\quant\research_reframe\data\sw_industry_pit.parquet` filtered `start_date < 2025-01-01`, joined strictly backward (`start_date <= date`).
   - **Minute bars (D1b parallel fill-price audit only):** Explicitly filtered file list `[D:\quant\2022.parquet, D:\quant\2023.parquet, D:\quant\2024.parquet]` (year `<= 2024` filtered BEFORE opening; `2025.parquet` and `2026-*.parquet` are never opened), Shanghai date asserted `<= 2024-12-31`.
2. **Recomputed forward returns from the truncated panel:**
   - Do NOT use precomputed `panel.hold_resid5` (whose final 6 trading days of Dec 2024 may reference Jan 2025 opens).
   - Recompute `adj_open = open * factor`, `hold_exec5 = adj_open[t+6] / adj_open[t+1] - 1` (requiring contiguous `day_id` over `t+1..t+6` and zero `suspect_action` over `t+1..t+6`), and `hold_resid5 = hold_exec5 - mean(hold_exec5 | date=t)`. Any forward window crossing `2024-12-31` becomes `NULL`.
   - Recompute `hold_resid5_exbse` on the ex-BSE valid universe for the ex-BSE lens.
   - Unit test asserts reconstructed `hold_resid5` matches `panel.hold_resid5` within `< 1e-5` on non-boundary valid rows (`label_end <= max_day_id(2024-12-31)`) and is strictly `NULL` on boundary rows (`day_id + 6 > max_day_id(2024-12-31)`).
3. **Zero interpolation & PIT-safe proxies:**
   - Halted/suspended days remain `NULL` in all price/return tables (no forward-fill, no zero-return fabrication). In tradable books, held halted shares carry at last traded mark and realize 100% of the gap return on resumption.
   - **ST proxy (explicitly labeled as proxy; no static/current ST list read):** Main-board stock (`board == 'main'`) with `>= 1` observed `±5%` limit-band close or one-price `±5%` bar during `[t-60, t-1]` AND `max |ret_1d| <= 0.055` during `[t-20, t-1]` (strictly causal `<= t-1`).
   - **IPO age:** Trading sessions since a stock's first appearance in the truncated `2020-01-02 .. 2024-12-31` panel (left-censored at `2020-01-02`; buckets `<60d`, `60–250d`, `250–500d`, `>500d / pre-2020`).
4. **Code & environment discipline:** CPU only (`D:\quant\.venv\Scripts\python.exe`), RSS monitored (`<= 5.0 GiB`), `D:\quant\qmt`, `decision_v3.py`, `decision_v2.py`, `dataset.py`, `l7/e/*`, and `l7/alloc/*` remain unmodified.

---

## 2. Lenses, Benchmark, Calendar Alignment & Reconciliation (R2)

1. **Three lenses (reported at every step alongside individual years `2022`, `2023`, `2024`):**
   - **Full:** All A-share symbols, `2022-01-12 .. 2024-12-31` (`720` ledger trading days = `672` active signal dates + `48` no-signal dates, consisting of day 0 `2022-01-12` and `47` inter-fold year-end embargo days).
   - **ex-BSE:** Exclude BSE symbols (`is_bse_expr("symbol")`) from BOTH candidate rankings AND the `EW_univ` benchmark.
   - **ex-2024-09..11:**
     - Steps 0–1 (5-day label): drop all signal dates whose 5-day label window `[t+1, t+6]` intersects `[2024-09-01, 2024-11-30]`.
     - Steps 2–7 (daily portfolio return series): exclude daily return dates in `[2024-09-01, 2024-11-30]` (`662` days retained out of `720`), plus report label-window-purged sensitivity on Step 2.
2. **One tradable object from Step 2 onward:**
   - Daily open-to-open return series of a tradable portfolio on the `720`-day ledger calendar:
     - Steps 2, 3a, 3b: Jegadeesh–Titman overlapping-cohort book (`1/H` of capital in each of the last `H` daily Top-`N` cohorts, `H=5` for V0/V3 track and `H=10` for V4 track, marked daily at `adj_open[i+1]/adj_open[i] - 1` with zero-interpolation halt carry and terminal close mark on `2024-12-31`).
     - Steps 5a–6: `decision_v3.run_ledger` daily returns (reporting both open-to-open `open_nav_before[i+1]/open_nav_before[i] - 1` with terminal close mark AND exact `decision_v3` close-to-close `return_`).
   - **Two columns at every step:**
     - `Excess`: portfolio daily return minus `EW_univ` (equal-weighted daily return over contiguous non-suspect label-valid stocks under that lens, recomputed ex-BSE for the ex-BSE lens).
     - `Raw`: portfolio daily return.
   - **48 no-signal days:** Reported as an explicit line separating the `672` signal-covered days from the `48` no-signal embargo/init days.
3. **Hard reconciliation gates (verified by `pytest`):**
   - Step 5d == cost-free `decision_v3` V0 / V3 / V4 exactly (residual `< 0.5 bp/day`; target `< 0.01 bp/day`).
   - Step 6 == actual net `decision_v3` V0 / V3 / V4 (arithmetic reconciliation residual `< 0.5 bp/day`).
   - Step 7a compounding bridge reproduces headline CAGRs within `< 0.1 pp`:
     - **V0:** Full `+25.00%`, ex-2024-09..11 `-7.58%` (and ex-BSE `+7.24%` / `-5.95%` from exact ex-BSE ledger).
     - **V4:** Full `+27.70%`, ex-2024-09..11 `-1.45%` (and ex-BSE `+10.63%` / `-2.71%`).
     - **V3:** Full `+31.33%`, ex-2024-09..11 `-2.71%`.
4. **D1b parallel fill-price audit (outside main chain):**
   - Compares `t+1 open` vs `t+1 open30` (10:00), `t+1 30m-VWAP` (09:31–10:00), and `t+1 full-day VWAP` (09:31–15:00), both **symmetric** (entry & exit at same fill) and **entry-only** (alt entry, open exit), on Top-50 buyable entries.
   - Explicitly compared against `decision_v3` modeled `tick half-spread + market impact` so costs are never double-counted. Minute-data coverage per year is explicitly reported; if `< 90%`, reported on covered subset alongside matched open-fill baseline.

---

## 3. Waterfall Steps (R3), Shapley Toggles (R4) & Nulls/Benchmarks (R5)

### 3.1 Merged Step List (R3)
| Step | Definition |
|---|---|
| **0** | Spearman Rank IC (`cross_rank`) & Pearson IC (raw & 1%/99% winsorized `hold_resid5`); `D1..D10` mean, median, and limit-up-day excess share, by year and fold |
| **1** | Long half (`D10 − EW_univ`) vs short half (`EW_univ − D1`) |
| **2** | Top-`N` JT cohort book (`N ∈ {10, 20, 50, 100, 200, 500}`), plus marginal slices `1–20 / 21–50 / 51–100 / 101–200 / 201–500`, and null-label survivorship share by year & board |
| **3a** | Entry feasibility via `decision_v3.is_buy_blocked`, splitting 5%-only (main-board ST-union) vs 10%/20%/30% blocks; both drop-slot (idle cash) and rank-51+ backfill |
| **3b** | Halt survivorship: unconditional first-tradable-exit open return (`>= t+1+H`), honoring one-price limit-down sell blocks and `suspect_action`, plus imputed-realized IC |
| **5a** | `decision_v3` ledger, `costfree=True`, `structure="sleeves"`, `buffer=False`, `lots=False`, `H ∈ {5, 10}` |
| **5b** | `structure="single"` across all `H` start phases `p = 0..H-1`: mean, `[min, max]`, realized phase `p=0`, phase z-score/percentile |
| **5c** | + `2N` rank buffer (`buffer=True, buffer_mult=2.0`) and V3 cost-threshold swap (`beta_rank = 0.19904352940112677` from 2020–2021) |
| **5d** | + `lots=True`, `capital=1e6`, >200 RMB (>100 STAR) skips, idle cash from no backfill (= exact cost-free V0 / V3 / V4) |
| **5e** | Exit feasibility audit: limit-down sell retries, stale halted carries, `missing_score` exits (count, mean loss/event, annual bp/day share; counterfactual `sell_blocks=False` vs `True`) |
| **5f** | Holdings-weighted vs equal-weighted daily excess of the same held stocks (weight drift) |
| **6** | + full `decision_v3` P0-1 tick cost model, decomposed into `commission`, `minimum_premium`, `stamp`, `spread`, `impact` |
| **7a** | `+ EW_univ` drift → Raw arithmetic return → open/close boundary → `−0.5 σ²` / exact log-compounding bridge → Headline CAGR |
| **7b** | Out-of-sample trailing-120-day orthogonalized regression: `r = α + β_mkt·r_mkt + β_liq·(r_sg0L − r_mkt) + β_bse·r_bse⊥ + ε`, with `r_mkt = CSI 1000 (sh000852)` and `r_sg0L = ledger-matched sg0`; `α` gross and net per year |

### 3.2 Five-Toggle Shapley Attribution (R4)
Exact $2^5 = 32$ `decision_v3` ledger runs per variant (`V0` `H=5`, `V4` `H=10`) on Full (sliced to `ex-2024-09..11`) and ex-BSE:
1. **`T1` — Feasibility (`3a + 3b + 5e`):** `0` = label-valid signal filter + `buy_blocks=False, sell_blocks=False`; `1` = unfiltered signals + `buy_blocks=True, sell_blocks=True`.
2. **`T2` — Review sampling (`5b`):** `0` = `structure="sleeves"`; `1` = `structure="single"`.
3. **`T3` — Buffer (`5c`):** `0` = `buffer=False`; `1` = `buffer=True, buffer_mult=2.0`.
4. **`T4` — Lots & cash (`5d`):** `0` = `lots=False`; `1` = `lots=True, capital=1e6`.
5. **`T5` — Costs (`6`):** `0` = `costfree=True`; `1` = `costfree=False` (full P0-1 tick cost model).

- Shapley value for toggle $k$: $\phi_k = \sum_{S \subseteq \{1..5\} \setminus \{k\}} \frac{|S|!(5-|S|-1)!}{5!} \left[ \bar{r}_{\text{ex}}(S) - \bar{r}_{\text{ex}}(S \cup \{k\}) \right]$, with exact identity $\sum_{k=1}^5 \phi_k = \bar{r}_{\text{ex}}(\emptyset) - \bar{r}_{\text{ex}}(\{1..5\})$.
- Paired Politis–Romano (1994) **stationary bootstrap** (`mean_block = 20`, `B = 2,500`, fixed seed `20261204`) on the daily return matrix yields SE, 95% CI, raw & **Holm-adjusted p-values** across channels, and **`P(channel is largest)`**.

### 3.3 Nulls & Benchmarks (R5)
- **Null A (uniform within-day shuffle, `B = 200`, seed `2026120401`):** Applied ONLY to Steps 2, 3a, 3b, and 5a.
- **Null B (persistence-preserving, stratified, `B = 100` full ledger runs, seed `2026120402`):** Permute symbol identities **once per fold** within `(board × modal_size_group × modal_price_lt_5)` strata (merging strata with `< 5` symbols to `board × modal_size_group`). Run through full V0 & V4 ledgers (`gross` and `net`, `record=False`), Step 7b, D3 max-statistic, and D4 concentration. **Hard assertion:** Null B mean annual turnover and mean weighted RT cost (bps) must be within `±15%` of actual `C1_POS`.
- **Dumb-score books:** Exact `decision_v3` V0 & V4 ledgers on strictly causal ranks on the same `672` signal dates: (a) low liquidity (`-size_proxy`), (b) 5-day reversal (`-ret5`), (c) equal-weight rank sum `(a) + (b)`.
- **Ledger-matched `sg0` (`sg0L`, seed `2026120403`):** Average of `50` random 50-name draws from `sg0` (`size_group == 0`) at each review through exact `decision_v3` V0 (`H=5`) and V4 (`H=10`) ledgers (with warmup from `2021-06-01` for trailing-120d Step 7b betas), shown alongside daily-EW `sg0` (`sg0_daily_2011_2024.parquet`) to size the daily rebalancing bonus.

---

## 4. D2 Segments (R6), D3 Decay (R7), D4 Concentration (R8) & MDE (R9)

- **D2 (R6):** Within-segment IC, within-segment Top-20/Top-50 cohort books, between- vs within-segment IC share (by board, liquidity tercile, price `<5` / `>95th pct` / full price grid, ST proxy, IPO age, plus joint `board × size_group` and `board × size_group × SW-L1`), marginal rank buckets per segment with symmetric Bottom-50/D1 short tail, and quarterly BSE share.
- **D3 (R7):** Non-overlapping 1-day marginal forward excess `α_N(k)` for `k = 0..20`, `N ∈ {20, 50, 100}` (unconditional halt-carried and valid-only); derived `H ∈ {1, 3, 5, 10, 20}` gross & net daily return grid; break-even horizon solved directly from `sum_{k=0}^{H-1} α_N(k) > c_RT(N)`; Newey–West HAC with lag `L = max(H, 6)` and effective N reported; family-wise max-statistic null from Null B (`B = 100`).
- **D4 (R8):** On both raw net and excess returns: leave-top-k-out Sharpe and CAGR (`k = 1%, 5%` of days and stocks, plus `ex-2024-09..11` and top contiguous 20d episode); sign-safe L1-normalized contribution shares (`sum_{top k} r_i / sum |r_i|`) for days, stocks, months, and entry cohorts; comparator = Null B (`B = 100`) and `sg0L` (never a bootstrap of the observed series).
- **MDE (R9):** Upfront 80%-power, two-sided `α = 0.05` minimum detectable difference (`2.802 × SE_HAC`, in bp/day and annualized %) for every year (`2022`, `2023`, `2024`) and lens (`Full`, `ex-BSE`, `ex-2024-09..11`). Full grids reported everywhere.

---

## 5. Frozen R10 Decision Map & Trigger Thresholds (Binding)

Evaluated strictly on the validation-selected primary variant **`V4` (`H=10`, `2N` buffer)** on **`ex-2024-09..11`** (with `Full`, `ex-BSE`, and `V0` reported alongside for transparency).

### 5.1 Three Mandatory Trigger Conditions (for Branches A–E, except Order-0 Gate)
A channel group fires **only if ALL THREE** conditions hold simultaneously:
1. **Shapley share ≥ 40%** of total loss `L_total = (Step 2 N=50 gross excess) − (Step 7a net arithmetic return)` (with excess-only denominator `Step 2 N=50 gross excess − Step 6 net excess` and CAGR-equivalent denominator also tabulated for audit; primary binding denominator is the R10 literal `Step 2 N=50 gross excess − Step 7a net`, with `L_total > 0` required);
2. **`P(largest) ≥ 0.60`** from the paired stationary bootstrap (`mean_block = 20`, `B = 2,500`, seed `20261204`) comparing the competing loss channel groups;
3. **Holm-significant loss** (`p_Holm < 0.05`, two-sided stationary-bootstrap p-value Holm-adjusted across the competing channel groups).

### 5.2 Ordered Evaluation Table (First Firing Branch Wins)
| Order | Branch | Frozen Condition | Next Design |
|---|---|---|---|
| **0** | **Gross-ceiling gate → A** | `Recoverable ceiling = (feasible, halt-unconditional Top-50 excess within liquid terciles size_group ∈ {1, 2}, ex-BSE) − (stamp duty + commission + tick half-spread)` is `≤ 0` OR has `HAC t < 1.0` (`lag = max(H, 6)`) on `ex-2024-09..11` | **Route to A** (whatever else holds) |
| **1** | **A — Signal shape** | Signal shape (`0.5*(D10−D1) − Step 2 N=50 gross excess`, steps 1–2) meets all 3 conditions, OR Order-0 gate failed | Top-tail target: top-k classification or top-weighted rank loss |
| **2** | **B — Feasibility & survivorship** | Feasibility toggle `T1` (`3a, 3b, 5e`) meets all 3 conditions | Entry and exit rule design |
| **3** | **C — Ledger sampling & mechanics** | Combined mechanics toggles `T2 + T3 + T4` (`5b–5d`, plus `5f`) meets all 3 conditions | Staggered sleeves structure |
| **4** | **D — Costs** | Cost toggle `T5` (`6`) meets all 3 conditions | Cost-aware trading or a longer horizon |
| **5** | **E — Beta** | Benchmark/beta drag (`−EW_univ` / `7b` factor drag) meets all 3 conditions **AND** `α_net > 0` with `HAC t > 2.0` (`lag = max(H, 6)`) | Module H hedging with futures |
| **Flag** | **D2 flag (attaches to any branch)** | Full-universe Top-50 gross excess has `HAC t > 2.0` **AND** within-liquid-terciles (`size_group ∈ {1, 2}`, ex-BSE) Top-50 gross excess has `HAC t < 1.0` (evaluated on `Full` and `ex-2024-09..11`) | Label the model a liquidity/BSE bet; attaches to whichever branch fires |
| **—** | **None** | Neither Order-0 gate nor any of Branches A–E fires | Report **"no dominant channel"**; architect brings it to the user |

### 5.3 Governance Constraints (R10 & R11)
- Module D selects a **coarse structural branch only** (`{A, B, C, D, E, none}`); it NEVER picks tuned numbers (`N*`, `H*`, price cutoff, or segment exclusion).
- Excluding BSE is permitted ONLY on ex-ante grounds (retail investor eligibility: 500k RMB assets + experience), never due to the Oct–Nov 2024 episode.
- At most 1 primary design + 1 fallback advance to the one-shot test.
- `selection_dof` logged in `attempts.jsonl`: `["coarse_branch_from_{A,B,C,D,E,none}", "d2_liquidity_bse_flag"]` (0 numeric parameters tuned).
