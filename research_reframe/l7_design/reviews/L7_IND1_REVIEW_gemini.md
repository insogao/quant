# Independent Review of `L7_IND1_DESIGN_v0.1.md` (I047–I050)

- **Reviewed document:** [`L7_IND1_DESIGN_v0.1.md`](file:///D:/quant/research_reframe/l7_design/L7_IND1_DESIGN_v0.1.md)
- **Reviewer:** Independent Gemini reviewer
- **Date:** 2026-12-07
- **Overall Verdict:** **Blocking**

`L7_IND1_DESIGN_v0.1.md` asks four worthwhile questions (audit, CB-implied vol, theme contagion, CB→stock lead), and the instinct to put Data Audit A first as a gate is right. However, the design cannot be executed as written: it contains a live leakage hazard into the untouched `2025-01..2026-09` stock test set via `cb_research` defaults, relies on PIT CB fields that do not exist in `cb_research/panel`, specifies a structurally misspecified BS pricer whose signal `S1 = σ_imp − RV20` is confounded by `-RV20` in a way that defeats its own shuffle control, leaves major small-cap backtest inflation channels unaudited in A, and undercounts multiplicity (`m = 4` across ~20–40 implicit specifications) with internally inconsistent or structurally unreachable pass thresholds.

---

## Blocking Items

### 1. Live Untouched-Test-Set Leakage Hazard & Date-Range Mismatch (`cb_research` Loaders and `L1_expanding_M`)
- **Problem:**
  1. The design directs implementers to *"Use `common/` and `cb_research/panel` loaders"* under the cap `<= 2024-12-31`. However, [`cb_research/config.py:6`](file:///D:/quant/cb_research/config.py#L6) sets `START, END = '2020-01-02', '2026-09-30'` and [`cb_research/prem/config.py:38-39`](file:///D:/quant/cb_research/prem/config.py#L38-L39) sets `DAILY_START = '2020-01-01', DAILY_END = '2026-09-30'`. Calling `cb_research.panel.build` or reading its prebuilt `panel.parquet` / `valuation_audit.parquet` pulls `2025-01..2026-09` stock and CB closes—contaminating the untouched `2025-01..2026-09` stock test set. Worse, [`cb_research/panel/build.py:53-59`](file:///D:/quant/cb_research/panel/build.py#L53-L59) computes `all_last = max(trading_date)` across the entire `bond_daily` table with **no upper date cap**, leaking post-2024 survival and `exit_date_conflict` back into `2020–2024` `effective_exit`.
  2. Date ranges across A, B, and D do not match actual repo assets:
     - `cb_research/panel` and `cb_research/prem` start on **`2020-01-02`**, not `2018` or `2007` (contradicting B0/B3 *"2018–2024"* and D *"2018–2024" / "≥ 5/7 years"*).
     - `L1_expanding_M` predictions from `E045` ([`l7/nnopt/REPORT.md:30`](file:///D:/quant/research_reframe/l7/nnopt/REPORT.md#L30)) only exist for **`2022–2024`** (`726` days). A2 asks to split `L1_expanding_M` before/after `2020-08-24`, and B3 asks for `orth IC vs L1_expanding_M` and `Module B` across 5 blocks over `2018–2024`.
- **Concrete Fix:**
  1. Write a strict wrapper around CB ingestion that enforces `assert_max_date_le_2024` at predicate-pushdown time on **every** table (`bond_daily`, `valuation_audit`, `eastmoney_valuation`, `bond_terms`, `stock_adjustment_factors`, `conversion_resets_jsl`), recomputing `all_last` and `effective_exit` strictly with `trading_date <= 2024-12-31`. Never read `cb_research/output/panel.parquet` directly.
  2. Audit actual pre-2020 coverage of `valuation_audit.parquet` and `bond_daily` first; if PIT conversion prices only exist from `2020-01-02`, lock B and D to **`2020-01-02..2024-12-31`** (5 years, adjusting D's pass rule from `≥ 5/7` to `≥ 4/5` years).
  3. Explicitly align the `L1_expanding_M` evaluation span: either generate causal expanding-window `L1_expanding_M` predictions for `2018–2021` (using strictly pre-`t` training windows, logged as new fits) OR restrict all `L1_expanding_M` / `Module B` comparisons in A2, B3, and C4 to `2022–2024` (with the pre-2020 ChiNext audit in A2 run on an explicitly pre-registered 2018–2021 walk-forward refit or raw label/feature diagnostics).

---

### 2. Unavailable or Non-PIT CB Term Fields in `B1` (Resets, Call Status, Balance Floor, and Post-Computed Bond Floor)
- **Problem:** `B1` requires four PIT inputs that do not exist cleanly in `cb_research/panel`:
  1. **Conversion price resets:** [`cb_research/panel/build.py`](file:///D:/quant/cb_research/panel/build.py) does not build a PIT conversion price; [`cb_research/panel/enrich.py:50`](file:///D:/quant/cb_research/panel/enrich.py#L50) loads Eastmoney `SWAPPRICE` only as an unverified `source_conversion_price`; and [`cb_research/prem/pit_conversion.py:4`](file:///D:/quant/cb_research/prem/pit_conversion.py#L4) documents that `bond_conversion_price_history` captures **0/526 resets**.
  2. **Redemption / call-announced / reset status as of `t`:** [`cb_research/panel/build.py:88-89`](file:///D:/quant/cb_research/panel/build.py#L88-L89) hard-codes `redemption_announced_asof`, `redemption_progress`, `reset_progress`, `sellback_progress`, `remaining_balance`, and `rating_asof` to **`np.nan`**. [`cb_research/DATA_REQUESTS.md`](file:///D:/quant/cb_research/DATA_REQUESTS.md#L102-L110) (P1-04, P1-12) and [`cb_research/prem/call_counter.py:4-5`](file:///D:/quant/cb_research/prem/call_counter.py#L4-L5) confirm `bond_events.announce_time` is all null (only 9 bonds have verified notice dates). Conditioning exclusions on `delisting_date`, `effective_exit`, or `exit_method` would be severe future-information leakage.
  3. **Remaining balance floor:** `bond_balance_history` is empty (`DATA_REQUESTS.md` P1-02); Eastmoney `SYFE` (`remaining_balance_candidate`) has unverified publication `known_by_date` (cannot be treated as strict PIT).
  4. **Bond floor (`eastmoney PUREBONDVALUE`):** Making `PUREBONDVALUE` the primary floor is backwards. `DATA_REQUESTS.md` (P1-08, P1-17) warns it is **post-computed, unverified, and may retroactively overwrite history with later credit ratings/curves** while still valuing defaulted bonds on normal cashflows. Meanwhile, `cb_research/panel/build.py:40-42` does not even load coupon schedules or maturity-redemption terms, and `DATA_REQUESTS.md` P1-12 warns `coupon_rate_desc` is unparsed free text.
- **Concrete Fix:**
  1. **Conversion price:** Mandate the already-verified causal reconstructor [`cb_research/prem/pit_conversion.py`](file:///D:/quant/cb_research/prem/pit_conversion.py) (`build_pit_conversion_price`, validated 462/462 lag-0 against Jisilu resets, removing 1,044 stale/non-cent glitches), strictly capped at `<= 2024-12-31`.
  2. **Call/redemption exclusion:** Replace the unbuildable "call-announced status" filter with the causal price-based **mechanical call counter** in [`cb_research/prem/call_counter.py`](file:///D:/quant/cb_research/prem/call_counter.py) (e.g. exclude `call_count_window >= 10` or `call_triggered_mech`, plus require `in_conversion_period == True` or stratify by conversion-period status). Explicitly forbid filtering on `delisting_date`/`effective_exit`/`exit_method`.
  3. **Balance floor:** Use strictly PIT `issue_scale` (known at listing) for primary filtering; treat `SYFE` lagged by `>= 20` trading days only as a non-PIT sensitivity lens.
  4. **Bond floor hierarchy:** Invert primary and secondary. Parse prospectus coupon and maturity-redemption terms from `bond_terms` (with an audit of parse coverage and a fallback `106`–`110` sensitivity) to build a **strictly causal own bond floor** using a fixed flat rate (e.g., `5%` primary, `4%` and `6%` sensitivity, or causal CGB yield + fixed spread). Demote `PUREBONDVALUE` to a diagnostic cross-check only.

---

### 3. Black–Scholes Implied Vol Is Structurally Misspecified for A-Share CBs & `S1` Is Confounded by `-RV20`
- **Problem:**
  1. **Plain vanilla BS (`CB = Floor + European Call`) omits the defining clauses of A-share CBs:**
     - **Short forced-call barrier (强赎, 130% 15/30d):** Capped upside crushes CB prices above ~125 parity (`DESCRIPTIVE.md:12` already measured `-0.58pp` to `-1.19pp` abnormal premium collapse when `max_call >= 10`). Plain BS misreads call-proximity as *collapsing implied vol* or fails to solve.
     - **Long downward-reset (下修) & putback (回售) options:** Below ~85 parity, A-share CBs trade at high premiums due to reset optionality, not equity volatility. Plain BS attributes the entire reset option to `σ_imp`, inflating `σ_imp` on beaten-down/distressed names and creating a severe **moneyness/parity distortion**.
     - **Credit-spread & censoring bias in the crash tail:** Using a flat 4%/6% floor ignores credit spreads. Distressed names (e.g., 搜特/蓝盾/鸿达/广汇 in 2023–2024) trade well below a risk-free bond floor (`CB < Floor`), causing `σ_imp` to **fail to solve precisely on the worst crash names**—creating severe non-random censoring right inside **Test B3(b) Crash Filter**.
     - **Effective maturity & T+0 retail premium:** `T = min(remaining_years, 6)` is a near no-op (most A-share CBs are 6-year issues) while actual expected life is ~2–3 years; market-wide CB valuation regime also drifted from 18% to 39% premium at parity=100 (`I017`).
  2. **Un-ablated `-RV20` confound (which defeats the B3 shuffle control):**
     - `S1 = σ_imp − RV20`. From `E046` (`l7/nnopt/REPORT_v02b.md`), we already know `L1_expanding_M` carries a `-0.53` low-vol loading that protects Module B drawdowns. If `σ_imp` were pure noise, `S1` would still equal `-RV20 + noise` and could appear to predict crashes or improve MDD!
     - Critically, the proposed B3 control (*"shuffle `σ_imp` across issuers within the day → must be null"*) **will NOT be null for `S1`** if `RV20` is left unshuffled—or if it is meant to test `S1 - shuffled_S1`, the design doesn't say so.
- **Concrete Fix:**
  1. Restrict the BS solver domain to a clean parity band where call/reset/credit distortions are bounded: `parity ∈ [85, 125]` (not just `premium ∈ [5%, 100%]`), `cb_close >= 100`, `call_progress < 0.5`, `remaining_years >= 0.5`. Log and report the **non-solve / exclusion rate by realized 5-day stock return decile** (explicitly quantifying crash-tail censoring for B3(b)).
  2. Cross-sectionally neutralize `σ_imp` each day against spline/bins of `log(parity)`, `remaining_years`, and `call_progress` (removing market-wide CB regime drift and the BS moneyness smile).
  3. **Mandatory ablations in B3:** Require `S1` to beat three simpler baselines on the exact same CB-issuer subset: (i) `-RV20` alone, (ii) raw conversion premium alone, and (iii) model-free abnormal conversion premium `prem_t − f_t(parity_t)` (from `cb_research/prem`). Fix the shuffle control to verify that **`S1(σ_imp, RV20)` beats `S1(shuffled σ_imp, unshuffled RV20)`**, isolating the incremental value of `σ_imp` over `RV20`.

---

### 4. Audit A Is Incomplete and Will Miss Major Sources of Small-Cap Backtest Inflation
- **Problem:** Audit A1–A3 misses five concrete inflation mechanisms visible directly in the codebase:
  1. **Circular survivorship check (A1):** *"Compare against an independent list of delisted codes, built from the symbol universe's first and last dates."* A list built from the panel's own symbols cannot detect delisted names that were already excluded from the vendor export!
  2. **Silent delisting-freeze bug in Module B (`stale_days=None`):** In [`common/ledger.py:281`](file:///D:/quant/research_reframe/common/ledger.py#L281) and [`decision_v2.py:25,172`](file:///D:/quant/research_reframe/decision_v2.py#L25), `LoserExitPolicy.stale_days` defaults to `None`. Any held stock that halts permanently or delists is frozen at `last[symbol]` until `2024-12-31` with **0% loss** instead of a writeoff!
  3. **Concrete bugs in `at_limit` (A2) and asymmetric limit-down sells (A3):**
     - [`decision_v2.py:50-54`](file:///D:/quant/research_reframe/decision_v2.py#L50-L54) omits `302*` ChiNext codes (present in [`cleaning.py:28,101`](file:///D:/quant/research_reframe/data/ext_build/cleaning.py#L28)), only checks `'XBSE' in symbol` (not `.BJ`/`920*`), uses `rates=[.05, .10]` union on main board (falsely blocking non-ST `±5%` opens), and ignores uncapped IPO days (`obs_day_num <= 5`).
     - [`common/ledger.py:422`](file:///D:/quant/research_reframe/common/ledger.py#L422) blocks buys on any limit-up open (`block_opening_limit=True`), but [`common/ledger.py:473`](file:///D:/quant/research_reframe/common/ledger.py#L473) **only blocks sells on `oneprice` limit-down**—allowing 100% fill at the open auction on stocks that open limit-down and briefly unseal later in the day.
  4. **No open-auction liquidity, participation, or microcap slippage audit:** Module B fills 100% of orders at `open` with impact parameterized by full-day `amount` (`size_proxy`), ignoring that BSE and `sg0` microcaps often have tiny or zero call-auction volume (first trade after 09:30) and high open-to-09:35 slippage (`E041` already saw `-31.3bp` raw buy slippage by 10:00).
  5. **No ST / `< 2 RMB` face-value-delisting attribution or adjustment-factor audit:** Small-cap alpha often concentrates in ST/shell stocks (`st_proxy == True`) and penny stocks (`open < 2 RMB`, where 1 tick = 50–100 bps) or corporate-action `factor` artifacts.
- **Concrete Fix:** Expand Audit A before B–D run:
  - **A1:** Cross-check against a genuinely **external** SSE/SZSE/BSE delisting roster for 2016–2024 (expected ~150–200 names), AND audit `stale_value`, `terminal_unpriced_value`, and Module B P&L under `stale_days=60` with `{50%, 80%, 100%}` writeoff haircuts on permanently vanished holdings.
  - **A2:** Directly unit-test `decision_v2.at_limit` against `cleaning.add_regime_and_limit_flags` (catching `302*`, BSE prefixes, uncapped IPO days, and main-board 5% false blocks), plus audit `factor`/`reference_close` alignment and `suspect_action == 1` P&L share.
  - **A3:** Add **limit-down open sell blocking** sensitivity (`block_opening_limit` applied to sells as well as buys) alongside blocked-buy fill sensitivity.
  - **Add A4 (Microcap Execution Realism):** Report (i) P&L share from `st_proxy == True` and `price < 2 RMB` stocks, (ii) fraction of Module B orders exceeding `{5%, 10%, 25%}` of first-5m minute volume (`09:31–09:35`), (iii) open vs `09:31–09:35` VWAP fill sensitivity, and (iv) capacity / cost-multiplier stress (`capital ∈ {1M, 3M, 10M}`, `impact × {1, 2, 3}`).

---

### 5. Multiple-Testing Undercount (`m = 4`), Structurally Unreachable / Miscalibrated Pass Thresholds, and Panel SE Errors
- **Problem:**
  1. **Severe multiplicity undercount:** Section E declares Holm `m = 4` (`B-a`, `B-c`, `C`, `D`), yet none of the four has a single pre-registered specification:
     - `B`: 3 signals (`S1`, `ΔS1_5d`, `z60`) × 2–3 floor specs × 3 exclusion cutoffs (`{5, 10, 20}%`) = **18–27 variants**;
     - `C`: 2–3 theme maps (`sw_l2`, `sw_l3`, `DR8` clusters) × 2 `R_t` methods (renewal vs Hawkes) = **4–6 variants**;
     - `D`: 2 delta methods (`B1` vs `OLS60`) × 2 horizons (`O2C`, `C2C`) = **4 variants**.
     Selecting the best specification inside each bucket and applying Holm `m = 4` does not control FWER.
  2. **`B-c` pass rule is both structurally unreachable AND incompatible with Holm `m = 4`:**
     - CB-issuers are only ~10% of the tradeable A-share universe (~400–500 names). Excluding the top `{5, 10, 20}%` of *CB-issuers only* removes **~0.5% to 2% of the universe**, i.e., **~0.5 to 2 slots out of `M = 100`** in Module B! Moving 1–2 positions out of 100 cannot plausibly cut portfolio MDD by **`≥ 2 percentage points`** (especially given `DR4/E027`, where `sg0` common factor explained `102.6%` of Module B MDD with a `~0.00pp` stock-exit ceiling).
     - Furthermore, `B = 200` random exclusions (`p_min = 0.005`, 95th percentile = `p = 0.05`) is inconsistent with Holm `m = 4` (strictest cutoff `α/4 = 0.0125`) and too coarse for tail p-values.
  3. **`B-a` pass rule (`orth IC t > 3 in ≥ 4/5 blocks`) is miscalibrated:** Over 5 purged blocks of ~230 days each (with 5-day overlapping `hold_resid5` → `n_eff ≈ 100–130` under `HAC(6)`), requiring `t > 3` *inside each block* demands an annualized IC-IR of `~4.0+` on a small ~400-stock subset—nearly impossible without leakage (whereas forgetting HAC inflates `t` by ~2×).
  4. **Broken SE specifications in `B3(b)`, `C4`, and `D`:**
     - `B3(b)`: "Logistic with HAC-clustered SE" is undefined for a stock-day panel with 5-day overlap; same-day cross-sectional correlation + 5-day serial correlation requires **two-way (day + symbol) / Driscoll–Kraay SEs** or daily cross-sectional crash-rate differences with `newey_west_mean(horizon=5)`.
     - `C4`: Event-level `t`-stats on overlapping `T+1..T+3` returns across correlated same-theme/same-day stocks will be inflated 5–10× unless aggregated to a **daily equal-weight matched-spread portfolio series** evaluated with `common.stats.newey_west_mean(horizon=3)` (lag `≥ 6`).
     - `D`: Needs an economic effect-size floor (not just `t > 3` on ~480k panel rows) and Fama–MacBeth daily slope + `HAC(6)` so every day has equal weight rather than letting high-CB-count 2023–2024 days dominate 2020.
- **Concrete Fix:**
  1. Freeze **exactly ONE primary specification** per Holm test (`m = 4`): e.g., `B-a` = `S1_neut` (own 5% floor, `orth IC` vs `L1_expanding_M`); `B-c` = `S1_neut` at `10%` exclusion; `C` = `sw_l2` with regularized renewal `R_t`; `D` = `open-to-close` with `B1` delta. Demote all other signals/cutoffs/maps/variants to secondary diagnostics, OR use `common.stats.fwer_max_stat_pvalues` / studentized Romano–Wolf across the full grid.
  2. Fix `B-c`: evaluate economic crash-filtering **inside a CB-issuer-only Module B sleeve** (where excluding 10% of CB-issuers actually changes 10% of the book and `ΔMDD` is measurable), increase `B = 1000`, and gate on Holm-adjusted `p_perm < 0.05` (with `Δlog-growth ≥ -0.5pp`) across both `Full` and `ex-2024-09..11`.
  3. Fix `B-a`: require pooled `HAC(6)` `orth IC t > 3.0` (Holm-adjusted `p < 0.05`), minimum `|orth IC| >= 0.010`, and same sign in `>= 4/5` purged blocks (with per-block `t > 1.0`).
  4. Standardize all panel inference onto daily aggregated series with `common.stats.newey_west_mean` (lag `max(horizon, 6)`), and add a pre-test `MDE80` table (`common.stats.mde_80`) before running B, C, or D.

---

### 6. Protocol-Rule Compliance, Purged-CV Gaps, and `sw_l2`/`sw_l3` PIT Loader Gap
- **Problem:**
  1. **Protocol overclaim on "never tested on 2022–2024":** The 2026-12-07 amendment ([`README.md:23-26`](file:///D:/quant/README.md#L23-L26)) permits `2020–2024` dev with purged CV *only for brand-new decisions never tested on 2022–2024*. Yet:
     - **Test C (`I049`)** sits directly inside the already-tested daily/intraday sector contagion family (`I019/E015`, `I028/E025`, `I040/E037`, `I043/E040`) and even uses `DR8` (`E026`) clusters.
     - **Tests B and D** use CB daily data on `2020–2024` that was already analyzed in `cb_research` (`E006`, `E009`, `E024`, `E038`), and `B-a`/`B-c`/`C4` benchmark against `L1_expanding_M` + `Module B`, which were extensively shaped on `2022–2024` (`E001–E046`, now 46 experiments, not 44).
  2. **Purged CV is declared in the header but omitted in execution:**
     - **B3(c)** scans `{5, 10, 20}%` on a single full-period Module B backtest with no out-of-fold selection.
     - **C4** splits `2020–2022` vs `2023–2024` with **zero embargo** between halves and does not define the 5 purged blocks or how `L1_expanding_M + C` is refit inside each block without leaking `L1_expanding_M`'s expanding history.
     - **D** uses no purged CV at all.
  3. **`sw_l2`/`sw_l3` PIT loader trap:** C0 assumes PIT `sw_l2`/`sw_l3` are ready to load, but [`common/data.py`](file:///D:/quant/research_reframe/common/data.py) / [`cleaning.py:600`](file:///D:/quant/research_reframe/data/ext_build/cleaning.py#L600) (`attach_sw_pit_unified`) only selects `sw_l1`, while `cb_quant_db`'s `industry_membership` is a **2026-11-25 snapshot** (`DATA_REQUESTS.md` P1-14—illegal lookahead!).
- **Concrete Fix:**
  1. Explicitly classify **C** (and any `L1_expanding_M` / `Module B` integration) as **candidate/exploratory falsification on spent `2022–2024` data**, retaining the verbatim amendment disclaimer and noting `E045–E046` as well. Never use `2020–2024` CV to upgrade `L1_expanding_M` or `Module B` conclusions.
  2. Specify exact purged, embargoed 5-block boundaries (e.g., 5 equal-length calendar/trading-day blocks over `2020-01..2024-12`, embargo = `max(label_horizon, 5) + 5 = 10` trading days on both sides of each validation block) for every choice—including out-of-fold cutoff selection in `B3(c)` and a clean refit protocol for `C4` `ΔIC`.
  3. Extend `attach_sw_pit_unified` on `SW_PIT_PATH` (verifying `sw_l2`/`sw_l3` columns exist with `start_date <= date` zero-lookahead assertion and `SW_RECODE_MAP` unification); explicitly forbid touching `cb_quant_db/parquet/industry_membership`.

---

## Non-Blocking Items

### 1. Test C (`R_t`) Mathematical Instability, Missing Baselines, and Unrealistic 20 bps Cost
- **Problem:**
  1. On themes with `>= 8` members, `I_t` is zero on most days, causing `R_t = I_t / Σ w_s I_{t-s}` to blow up (`1 / 0 = ∞` or `0 / 0 = NaN`). The Hawkes branching-ratio variant is completely unspecified (per-theme MLE on sparse binary counts overfits wildly without pooling/regularization).
  2. Mixing "closes limit-up" across 5% ST, 10% main board, 20% ChiNext/STAR, and 30% BSE biases `I_t` toward main-board industries.
  3. Test C has **no ablation** against simple 3-day theme return (`ret3_theme`) or raw infection rate (`I_t / N_theme`), so a pass would not prove epidemiological contagion (`R_t`) beats naive sector momentum (which already failed in `I019`/`I028`).
  4. C4's *"net of 0.2% round-trip"* severely understates real A-share small-cap round-trip costs (~40–60+ bps in `decision_v3`), and the matched control omits `board` and `vol20`.
- **Concrete Fix:** Use Cori/EpiEstim Bayesian-regularized `R_t = (a + Σ_{0..2} I_{t-k}) / (b + Σ_{0..2} Λ_{t-k})` with pre-declared Gamma prior (`a = 1, b = 1`) and minimum incidence gate (`Σ_{0..2} I >= 2`); drop Hawkes unless given a frozen pooled causal estimator. Harmonize infection via standardized `> 2σ(60d)` + volume surge (tracking limit-up separately by board), match controls on `board × liquidity tercile × vol20 tercile × ret5 tercile`, require `R_t` to beat `ret3_theme` and `I_t / N_theme`, and apply `decision_v3` realistic costs rather than flat 20 bps.

### 2. Executable Return Timing in C and D & Untested Exit Rule in C3
- **Problem:** C3 defines an exit rule (`R_t` crosses below 1) that C4 never tests, and *"T+1..T+3 residual returns"* is ambiguous (`close(t) -> close(t+3)` leaks the unbuyable overnight gap). Similarly, D's `close-to-close` regression includes the overnight gap and is not executable at `t+1` open.
- **Concrete Fix:** Lock executable returns to `open(t+1) -> open(t+4)` in C4 (with residualization strictly causal) and make **`open(t+1) -> close(t+1)`** (plus `open(t+1) -> open(t+2)`) the primary horizon in D, keeping `close-to-close` strictly diagnostic to measure overnight information absorption. Either drop C3's `R_t < 1` exit rule or add an explicit variable-horizon event-ledger test for it.

### 3. Missing Three-Lens Gating (`Full / ex-BSE / ex-2024-09..11`) on Pass Rules
- **Problem:** The protocol header mandates reporting Full, ex-BSE, ex-2024-09..11, and per-year metrics, but none of the pass rules in B, C, or D specify which lenses must pass. Prior studies (`E015`, `E019`) proved `2024-09..11` BSE can single-handedly flip a strategy from negative to strongly positive.
- **Concrete Fix:** Require primary pass criteria in B, C, and D to hold on **both `Full` and `ex-2024-09..11`** (and report `ex-BSE` as a mandatory robustness gate).

### 4. Benchmark Alignment & Leak-Detector Specification
- **Problem:** The new standing benchmark rule specifies a *"bottom-quintile-by-amount microcap proxy"* and costed `t+1` open EW portfolio, whereas [`common/data.py:500`](file:///D:/quant/research_reframe/common/data.py#L500) provides cost-free bottom-tercile `sg0` and `ew`. Also, B3's leak detector (*"a lag-placebo using `σ_imp` from `t+5` must not be used in the trading test"*) is phrased ambiguously.
- **Concrete Fix:** Add a reusable `common/` helper for the exact costed `t+1` open EW and bottom-quintile benchmarks (matching Module B eligibility and `decision_v3` costs) so A–D use one canonical implementation. Replace the vague `t+5` note in B3 with two explicit unit tests: (a) **prefix-invariance test** (truncating input data at `t` produces bit-identical `σ_imp(t)` and `S1(t)`), and (b) **positive leak-detector test** confirming `σ_imp(t+5)` produces strong spurious IC against `hold_resid5(t)` in the test harness.

---

## Direct Answers to the Design's Four Reviewer Questions

1. **BS implied vol for A-share CBs?** Not meaningful in raw European form due to forced-call capping (130%), downward-reset inflation (<85 parity), and credit-tail solver censoring (`CB < Floor`). Only defensible after parity/call restriction (`[85, 125]`, `call_progress < 0.5`), cross-sectional moneyness/regime neutralization, causal own-floor construction, and strict ablation against `-RV20` and model-free abnormal premium (Blocking #2, #3).
2. **Test C fairness vs I040?** Conceptually distinct from intraday leader lead-lag (`I040/I043`)—closer to multi-day breadth/industry momentum (`I019/I028`)—but currently unfair/ill-posed without Bayesian `R_t` regularization, board-harmonized infection, `vol20`/`board` control matching, realistic `decision_v3` costs, and ablations against simple `ret3_theme` and `I_t / N_theme` (Blocking #6, Non-Blocking #1).
3. **Audit A completeness for small-cap inflation?** Incomplete. Must fix circular survivorship check, test `stale_days=60` delisting writeoffs (currently frozen at 0% loss when `stale_days=None`), fix `at_limit` bugs (`302*`, uncapped IPOs, main-board 5% union) + non-one-price limit-down open sells, and add ST/`<2 RMB` attribution, open-auction volume participation, `09:31–09:35` VWAP slippage, and capacity stress (Blocking #4).
4. **Leakage controls & PIT CB terms?** Insufficient. `cb_research` loaders default to `2026-09-30` (untouched stock test set!) and leak post-2024 `all_last`; `redemption_announced_asof` and `remaining_balance` are null; `PUREBONDVALUE` is post-computed; `sw_l2`/`sw_l3` need a verified PIT loader on `SW_PIT_PATH`. Must fix all four before execution (Blocking #1, #2, #6).
