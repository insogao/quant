# DR11 — Long-Only Drawdown Reduction Pre-Registration

- **Date frozen:** 2026-12-04 (frozen BEFORE running DR11 code or inspecting any DR11 outputs)
- **Trial family:** `l7_dr` (next free Idea / Experiment IDs assigned dynamically at log time)
- **Governance & Data Hygiene:**
  - **Descriptive / candidate-only:** `2022–2024` is already spent across stock (`C1_POS`, Module B) and CB (`l7/cbx`) work. No production promotion claim is made from 2022–2024 results.
  - **Hard cutoff:** Strictly `date <= 2024-12-31` (`assert_max_date_le_2024`) on every table (`panel`, `pred`, `sg0`, `bond_daily`). Zero interpolation of missing/halted quotes.
  - **No futures / no shorting:** Strictly long-only allocations (`w ∈ [0, 1]`).
  - **Fixed annualisation (`common/report.py`):** 242 trading days/year for CAGR, vol, Sharpe, turnover; calendar-time `CAGR (Cal)` reported alongside; per-year rows (`2022, 2023, 2024`) show actual calendar-year compounded returns `prod(1+r) - 1`.
  - **Reporting lenses:** Full (`2022–2024`), `ex-BSE`, `ex-2024-09..11`, plus per calendar year (`2022, 2023, 2024`), and exact common post-warmup OOS window for all walk-forward optimisers.

## 1. Motivation
DR4 established that Primary B's drawdown is overwhelmingly driven by the `sg0` (low-liquidity bottom tercile) common factor (`sg0 β = 1.07`, MDD CCF share `93.0%`). Because the user has no futures permission, hedging is unavailable. DR11 evaluates three strictly long-only drawdown-reduction families against Primary B (`M = 100`, `q = 30%`, `H = 5`, `1M RMB`, `decision_v3` costs/lots/limits).

## 2. Three Long-Only Alternatives

### (a) Liquidity-Balanced B
Reuses Primary B's exact rules (`M = 100`, `H = 5` review, `exit_mode = "percentile"`, `exit_q = 0.30` on full `C1_POS` cross-section, `1M RMB`, exact `decision_v3` cost/lot/limit/block rules) using each stock's strictly causal liquidity tercile `size_group ∈ {0 (sg0), 1 (sg1), 2 (sg2)}` observed on signal date `t - 1` (with `size_proxy` tercile fallback if null):
1. **`B_LiqBal` (M/3 per tercile):** Target slot caps `(sg0: 33, sg1: 33, sg2: 34)` summing to `M = 100`. On review backfill, scan `C1_POS` ranking and fill open slots strictly within each under-cap tercile (no forced selling of held stocks that migrate terciles; exits follow standard B `q = 30%` rule).
2. **`B_Cap50` (sg0 ≤ 50% cap):** Same B rules, capping `sg0` slots at `50` (`sg1 + sg2` fill the remaining slots up to `M = 100`) on review backfill.
- **Comparison metrics vs Primary B:** Log-growth (`×242`), CAGR (`242` & `Cal`), MDD, Calmar, Sharpe (`√242`), annual turnover (`242`), realized mean `sg0` weight share, and `sg0` beta (OLS vs causal open-based `sg0_ret` from `common/data.py`, identical to DR4), plus paired stationary bootstrap (`B = 5000`, block `20d`) diffs vs Primary B.

### (b) B + CB Sleeve (Walk-Forward Optimiser)
- **CB Sleeve:** Exact `l7/cbx` `C1_POS` CB Top-10 `H = 5` book (`1M RMB`, 10-bond lots, open execution at `t` from signal `<= t - 1`, zero interpolation) with explicit **4.0 bp per side** (`8.0 bp` round-trip) transaction cost rate. (0 BSE CBs exist; under `ex-BSE`, `B_exbse` is paired with the CB sleeve.)
- **Correlation diagnostics:** Daily return correlation (Pearson & Spearman) between Primary B and CB Top-10 (4 bp/side) overall (Full, `ex-BSE`, `ex-2024-09..11`, per year) and conditional on **B's worst 10% days** (and worst 5% days), plus mean CB return on B's worst 10% days.
- **Walk-forward optimiser (no preset weights):**
  - Strictly causal **expanding window** using common historical daily returns `<= t - 1`, re-estimated on the first trading day of each calendar month, requiring a **minimum of 120 trading days** of prior history before activation.
  - Optimised over the 101-point grid `w_B ∈ {0.00, 0.01, ..., 1.00}` (`w_CB = 1 - w_B`, long-only).
  - Portfolio weights drift daily with sleeve returns and rebalance monthly at the new `(w_B^*, w_CB^*)`, deducting realistic monthly sleeve-rebalance friction (`10 bp` one-way on `|Δw_B|` + `4 bp` one-way on `|Δw_CB|`; friction-free sensitivity also logged).
  - **Two objectives:**
    - **(i) `WF_B_CB_MaxLogG`:** maximise expanding-window mean daily log-return `(1/T) Σ log(1 + w r_B + (1-w) r_CB)`.
    - **(ii) `WF_B_CB_MinCDaR95`:** minimise expanding-window discrete `CDaR95` (`min_{ζ>=0} [ ζ + (1/(0.05 T)) Σ max(D_s - ζ, 0) ]`, where `D_s = 1 - V_s / max_{u<=s} V_u`).
  - **Evaluation windows:** Primary comparison on the exact **post-warmup OOS window** (all trading days from first month-start with `>= 120` prior days through `2024-12-31`, ~`597` days). Full `2022–2024` three-lens + per-year tables also reported (using `w_B = 1.0` during the initial 120-day warmup, explicitly flagged).
  - **Reference points only (unoptimised):** `100/0` (Primary B) and `50/50` (monthly rebalanced 50% B / 50% CB).
  - **Controls (exact same walk-forward optimiser run on random CB sleeves, `B = 50` replicates each, `H = 5, N = 10, 4 bp/side`):**
    - **Primary control (`RandCB_TopQ_Liq`):** Random 10 CBs drawn from the top 20% most liquid CBs (by trailing 20d CB amount, zero `C1_POS` signal).
    - **Secondary controls:** `RandCB_All` (random 10 CBs from all eligible CBs, zero `C1_POS` signal) and `RandCB_TopQ_C1` (random 10 CBs drawn from the top 20% of `C1_POS`, testing Top-10 concentration vs top-quintile selection).

### (c) Constant Cash Fraction Chosen Walk-Forward (Benchmark)
- Exact same expanding-window monthly walk-forward optimiser (`>= 120` prior trading days, strictly `<= t - 1`), choosing equity fraction `w_B ∈ [0, 1]` (cash fraction `1 - w_B` earning `0%`) to **maximise log-growth** (`WF_ConstCash_MaxLogG`), with `10 bp` one-way equity rebalance friction on monthly `|Δw_B|`.
- Plus diagnostic static matched-MDD constant-cash reference (`ConstCash_MatchMDD`) for each candidate to verify whether drawdown reduction beats simple static de-leveraging.

## 3. Summary Classification (Descriptive Only)
- Classify the best long-only candidate on the post-warmup OOS window (`Full` and `ex-2024-09..11`) by whether it simultaneously cuts MDD by `>= 20%` relative to Primary B AND improves Calmar over both Primary B and `WF_ConstCash_MaxLogG` (and, for B+CB, outperforms the random CB control median with `p_perm < 0.05`):
  - `LONG_ONLY_DD_REDUCTION_CANDIDATE` if at least one candidate meets these descriptive criteria;
  - `PARTIAL_TRADEOFF` if MDD is reduced cleanly but Calmar/log-growth lags or fails to beat the random CB / constant-cash control;
  - `NO_IMPROVEMENT` otherwise.
