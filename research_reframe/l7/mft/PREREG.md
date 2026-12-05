# L7 S6 (`l7/mft`) Pre-Registration — MF-Guided Intraday Execution for Module B

- **Date:** 2026-12-04
- **Trial Family:** `l7_mft` · **Registry IDs:** Logged to next collision-free `E###` / `I###` upon completion.
- **Status:** **Descriptive / Candidate-Only** (2022–2024 is exhausted by earlier studies).
- **Hard Data Cutoff:** Strictly `<= 2024-12-31` on every load (asserted; never reads `>= 2025-01-01` or `>= 2026-10-01`).

## 1. Inputs & Exact Frozen Order Selection
- **Base Ledger:** Module B primary (`common.ledger.run_loser_exit_ledger`; `M = 100`, `q = 30%`, `h = 5`-day review, `capital = 1,000,000 RMB`, P0-1 tick-spread fees, 100-share A-share lots, frozen `C1_POS` explicit predictions `2022–2024`).
- **Exact Name Selection Invariance:** Only the **execution time** of orders B already decides at close `t` is changed. The exact daily buy and sell order lists (`(date, symbol, side)`) are frozen from `R0` (`run_loser_exit_ledger`) — zero change to stock selection.
- **OOS Minute Predictions (`2022–2024`):**
  - **Primary model:** `LGBM-owngroup` (`E039` OOS per-`τ` predictions, 3 seeds × 3 expanding folds, `τ ∈ {10:00, 10:30, 11:00, 13:30, 14:00, 14:30}`).
  - **Secondary model:** `MF-owngroup` (`E039` OOS per-`τ` predictions, 3 seeds × 3 expanding folds).
  - Cross-sectional percentile ranks (`pct ∈ [0, 1]`) are computed at each `(day, τ)` across the **full** tradeable cross-section.
- **Fill Price & Unfillable Handling (identical to Module O / MF):**
  - At decision time `τ` (5-min bucket `b_τ ∈ {5, 11, 17, 29, 35, 41}`), fill price is the **VWAP of the 5-minute bar immediately after `τ`** (`b_τ + 1`: `10:01..10:05`, `10:31..10:35`, `11:01..11:05`, `13:01..13:05`, `14:01..14:05`, `14:31..14:35`) — identical to the MF target start.
  - A bar is **unfillable** if `volume == 0`, `vwap` is missing, `suspect_action == 1`, or the bar is limit-locked (`high == low` at upper/lower board price limit).
  - If the selected `τ` bar is unfillable, try the next `τ` sequentially; if every `τ` fails, fall back to the `t+1` open price of the base ledger.

## 2. Execution Rules
- **`R0` (Economic Baseline):** Base Module B ledger filling all orders at `t+1` open.
- **`R-fix(τ)` (Delay Controls, 6 rules):** Fill every order at fixed `τ ∈ {10:00, 10:30, 11:00, 13:30, 14:00, 14:30}` (with unfillable next-`τ` / open fallback).
  - **Ex-ante best `R-fix(τ)`:** Frozen ex ante as the `R-fix` with the **lowest mean `τ`**, i.e. **`R-fix(10:00)`** (`τ_idx = 0`).
- **`R-MF` (Primary, Frozen — run for both `LGBM-owngroup` primary and `MF-owngroup` secondary):**
  - **Buy:** Fill at the first fillable `τ` where the stock's cross-sectional predicted 30m residual percentile is **`>= 70th` percentile** (`>= 0.70`); otherwise at `14:30` (or fallback to `t+1` open if unfillable).
  - **Sell:** Fill at the first fillable `τ` where the stock's cross-sectional predicted 30m residual percentile is **`<= 30th` percentile** (`<= 0.30`); otherwise at `14:30` (or fallback to `t+1` open if unfillable).
- **`R-rand` (Random-Timing Null, `B = 500 >= 200` replicates):**
  - Preserves the exact empirical distribution of fill `τ` of `R-MF` (separately for buys and sells), assigning each order's target `τ` uniformly at random via permutation (with identical unfillable next-`τ` / open fallback).

## 3. Pre-Registered Tests & Reporting
- **Primary Test (`ex-2024-09..11` lens):** `R-MF (LGBM-owngroup)` vs `R-rand` (`B = 500` permutation `p_perm = (1 + count(null >= obs)) / (B + 1)`), evaluated on both **book-level daily log-growth (`×242`) & arithmetic `bp/d`** AND **mechanism-level per-trade price improvement (buys, sells, combined)**.
- **Secondary Paired Tests (`ex-2024-09..11`, Politis–Romano stationary bootstrap `mean_block = 20, B = 10,000`):**
  - `R-MF` vs `R0` (`t+1` open baseline)
  - `R-MF` vs `R-fix(10:00)` (ex-ante lowest-mean-`τ` delay control)
- **Mechanism Metric (Primary Economic Diagnostic, since B turnover is ~3.5x):**
  - Per-trade price improvement vs `t+1` open in bp:
    - Buys: `(open / P_fill - 1) × 10^4` (positive = bought cheaper than open)
    - Sells: `(P_fill / open - 1) × 10^4` (positive = sold higher than open)
  - Also report market-adjusted price improvement (removing intraday EW-market drift) and `R-MF − R-rand` price improvement!
- **Standing Opening Returns Table:** Three lenses (`Full`, `ex-BSE`, `ex-2024-09..11`) plus per year (`2022, 2023, 2024`) with CAGR, Log-Growth (`×242`), Arith (`bp/d`), `σ²/2` Drag (`bp/d`), MDD, Calmar, Sharpe, and Ann. Turnover.
