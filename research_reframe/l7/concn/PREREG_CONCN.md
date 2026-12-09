# Pre-Registration: L7 CONCN (`I072` / `E061`) — Holding-Count Surface for a 300k CNY Account

- **Frozen at:** `2026-12-08` (strictly BEFORE computing any portfolio returns).
- **Study Type:** Descriptive ledger-only study (no model training, no formal adoption claim unless robust across both discovery & replication and neighbouring cells).
- **Motivation:** Evaluate whether the base book's `M = 100` names is necessary for a real `300,000 CNY` account under the user fee schedule (`EXEC_V2_USER_FEE`), or whether a more concentrated book (e.g. `M ∈ {5, 10, 20, 30, 50}`) delivers superior net risk-adjusted growth after realistic A-share lot constraints.
- **Hard Data Policy:** `date <= 2024-12-31` asserted on every input and output. `>= 2025-01-01` data is never read.
- **2022–2024 Protocol Notice (verbatim, mandatory in `REPORT_CONCN.md`):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 1. Predictions, Spans & Base Book Mechanics

- **Predictions:**
  - Discovery (`2013-04-01 .. 2021-12-31`, `2013-01-04 .. 2013-03-31` warm-up): `research_reframe/data/hist_oos/preds/L1_expanding_M_hist.parquet` + `research_reframe/data/hist_oos/panel_2011_2021.parquet` (`max(date) <= 2021-12-31`).
  - Replication lens (`2022-01-04 .. 2024-12-31`, `2021-11-01 .. 2021-12-31` warm-up): `research_reframe/l7/nnopt/results/preds/L1_expanding_M.parquet` + `research_reframe/data/cache/panel_trunc_2024-12-31_*.parquet` (`max(date) <= 2024-12-31`).
- **Ledger Engine (imported unchanged, NOT re-implemented):**
  - `research_reframe.common.exec_v2.run_exec_v2_ledger` with Module B `StdB` rules (`tercile_caps = None`, `h = 5` rebalance, `exit_mode = "percentile"`, rank buffer `rank > (1 - q) * N_scored`, `backfill_past_m = True`, `sizing_mode = "equal_weight"`, `EXEC_v2` fills, board/ST-specific `at_limit_exec_v2`, 60-day stale suspension write-off `-50%`).
- **Fee Schedule (`EXEC_V2_USER_FEE`):**
  - Commission `0.85‱` per side (no minimum), transfer fee `0.1‱` per side, historical stamp duty (`0.1%` pre-`2023-08-28`, `0.05%` from `2023-08-28`), `decision_v3` tick half-spread `max(5bp, 0.5 * 0.01 / price)` and square-root impact.
  - Cash yield: `0.0%`.

---

## 2. Experimental Grid & Capital Modes

- **Grid (`18` cells):**
  - Holding count: `M ∈ {5, 10, 20, 30, 50, 100}`
  - Rank-buffer exit percentile: `q ∈ {10%, 30%, 50%}` (sell on `h = 5` review when rank falls into bottom `q` of scored names, i.e., `rank > (1 - q) * N_scored`)
  - **Primary reading row:** `q = 30%`; full `6 × 3` surface reported.
- **Two Capital Modes per Cell (`36` Discovery runs; `36 × 2` Replication runs for `Full` and `ex-BSE`):**
  1. **`LOT` (300,000 CNY realistic account):**
     - Starting NAV `= 300,000 CNY`, target `NAV_open / M` (`1/M` weight) per name.
     - Board-specific buy lot rules (implemented as optional config flags on `ExecV2Config`, strictly default-OFF for backward compatibility):
       - Main / ChiNext / BSE: `100`-share lot multiples (`floor`).
       - STAR (`688*` / `689*`): minimum `200` shares, then `1`-share increments (`floor` when `>= 200` shares).
     - **Oversize-lot skip rule (`max_one_lot_target_mult = 1.5`):**
       - Let `one_lot_val = min_lot * fill_px` (`min_lot = 200` for STAR, `100` otherwise) and `target_budget = NAV_open / M`.
       - If `one_lot_val > 1.5 * target_budget`: **skip** the stock (`lot_oversize_skips += 1`) and take the next-ranked candidate.
       - If `target_budget < one_lot_val <= 1.5 * target_budget` (and `one_lot_val + fee <= cash`): buy `1` minimum lot (`min_lot` shares).
       - If `net_val(min(target_budget, cash)) >= one_lot_val`: floor to valid lot shares (`100`s, or `200 + 1` increments for STAR).
     - Report `lot_oversize_skips`, `small_lot_buy_orders`, and mean cash drag (`mean(cash / NAV)`).
  2. **`FRAC` (fractional shares, `lots = False`, 300,000 CNY starting NAV):**
     - Identical rules and fee schedule with no lot rounding or oversize-lot skipping, separating the lot constraint effect from pure concentration.

---

## 3. Random-Concentration Null (`M ∈ {5, 10, 20, 30}`, `q = 30%`, `LOT` Mode)

- For each `M ∈ {5, 10, 20, 30}` on the Discovery span (`2013-04-01 .. 2021-12-31`) in primary `LOT` mode (`q = 30%`, `300,000 CNY`, `EXEC_V2_USER_FEE`):
  - Draw `B = 200` deterministic paths (`SeedSequence(202612081)`).
  - For each path `b` and each trading day `t`, randomly permute ONLY the top-100 ranked names (`ranking[:100]`) while leaving ranks `101..N_scored` untouched, and feed the permuted signals directly into `run_exec_v2_ledger(..., m=M, exit_q=0.30)`.
  - This preserves the exact `q = 30%` exit buffer while selecting `M` random names from that day's top-100 instead of the very top `M`.
  - Report the null distribution (`mean`, `sd`, `P05`, `P50`, `P95`) of LogG and Calmar, plus the empirical percentile of the actual top-`M` book in the `B = 200` null distribution.

---

## 4. Metrics & Descriptive Inference

- **Opening Returns Table & Full Surface Metrics:**
  - `log-growth (%/yr)`, `MDD (%)`, `Calmar`, `Sharpe`, `Ulcer (%)`, `annual turnover`, `mean held names`, `mean cash drag (%)`, `lot oversize skips`.
  - Discovery (`2013-04-01 .. 2021-12-31`): `Full`, `ex-2015` (seam-reset across `2014-12 / 2016-01`), per-year `2013..2021`, drawdown windows (`2015-06..09`, `2016-01`, `2018`), and benchmarks (`EW_Universe_Net`, `EW_MicroCap_Q1_Net`).
  - Replication (`2022-01-04 .. 2024-12-31`): `Full`, `ex-BSE`, and `ex-2024-09..11`.
- **Descriptive Inference (vs `M = 100, q = 30%, LOT` baseline):**
  - Paired `Δlog-growth (pp/yr)` for each of the other `17` `LOT` cells (and all `18` `FRAC` cells vs `M=100, q=30%, LOT` & vs `M=100, q=30%, FRAC`).
  - One-sided & two-sided `p_joint = max(p_HAC(L=10), p_boot(b=20, B=5000))` (Politis–Romano stationary bootstrap, fixed seed `202612082`).
  - Romano–Wolf step-down adjustment across the `17` comparisons against `M = 100, q = 30%, LOT` (`B_rw = 2,000`, `b = 20`).
  - **Strict interpretation rule:** No single "best `M`" claim unless it holds on BOTH Discovery and Replication (`Full`, `ex-BSE`, `ex-2024-09..11`) and neighbouring `M` / `q` cells agree.

---

## 5. Parity & Resource Contract

- **E056 Base Book Parity:** Unit test verifies exact bit-parity (`max|diff| <= 1e-12`) of our imported `run_exec_v2_ledger` pipeline (`m=100, q=30%, capital=1e6, lots=True, EXEC_V2_DEFAULT`) vs archived `l7/histx/results/e056/stage1_discovery_returns.parquet`, and documents the exact fee/lot bridge to `M=100, q=30%, FRAC (300k, EXEC_V2_USER_FEE)`.
- **Compute Budget:** Single process, internal threads `<= 12` (`<= 20` cap), estimated peak RSS `~2.5 GiB` (`<= 10 GiB` `P0_RSS_LIMIT_GIB`, `<= 12 GiB` cap).
