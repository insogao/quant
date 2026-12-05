# L7 S4 (E026 / I030) Pre-Registration — Dynamic Holding-Count Module B (`l7/bdyn`)

- **Date:** 2026-12-04
- **Experiment ID:** `E026` · **Idea ID:** `I030` · **Trial Family:** `l7_bdyn`
- **Status:** **Descriptive / Candidate-Only** (2022–2024 is exhausted by earlier studies; no claim of confirmatory discovery on 2022–2024).
- **Hard Data Cutoff:** Strictly `<= 2024-12-31` on every load (never reads `>= 2025-01-01` or `>= 2026-10-01`).

## 1. Base Ledger & Execution Mechanics
- Reuses `common.ledger.run_loser_exit_ledger` (unmodified `decision_v3` P0-1 tick-spread costs, 100-share A-share lots, buy/sell limit & `suspect_action` blocks, exact daily & terminal accounting closure).
- **B Primary Settings (fixed across all cells):** `q = 30%`, `h = 5`-day review cadence, `capital = 1,000,000 RMB`, `backfill_past_m = True`, frozen `C1_POS` explicit predictions (`fold2023/2024/2025_POS.parquet`).
- **Only Change:** Time-varying target holding count `M_t ∈ {50, 100, 200}`, observed strictly causally at signal-day close (`prior = t-1`) and executed at day `t` open on review days.
  - When `M_t` **shrinks** (`len(pos) > M_t` after normal loser exits), sell the lowest-scored held names first (unranked first, then highest rank number) through normal sell-block rules and fees.
  - When `M_t` **grows** (`len(pos) < M_t`), backfill the best-scored unheld names through normal buy-block rules, 100-share lots, and fees.

## 2. Two Sizing Modes
- **Mode (a) — `mode_a` (fully invested, equal weight over `M_t`):**
  - Target weight per held name = `NAV_open / M_t`.
  - When `M_t` grows (`M_t > M_{t-1}`), overweight surviving held names are partially trimmed toward `NAV_open / M_t` (whole 100-share lots, normal sell blocks & costs) to fund backfill up to `M_t`.
  - When `M_t` shrinks (`M_t < M_{t-1}`), after selling excess lowest-scored names, underweight surviving held names are topped up toward `NAV_open / M_t` (best-scored first, 100-share lots, normal buy blocks & costs) so the portfolio stays fully invested.
  - When `M_t` is constant (`M_t = M_0`), zero rebalancing of surviving names occurs, reproducing constant-`M` Module B bit-for-bit.
- **Mode (b) — `mode_b` (cash-scaled):**
  - Target weight per held name = `NAV_open / 200` (`sizing_denom = 200`), with the remainder held in cash (`0%` yield). Thus `M_t ∈ {50, 100, 200}` corresponds to target equity exposure `∈ {25%, 50%, 100%}`.

## 3. Causal Market-Panic Indicators (`<= t` Close, `2020-01-02 .. 2024-12-31`)
Computed daily on tradable A-shares (`amount > 0`, `close > 0`, `prev_close > 0`, `factor > 0`, `suspect_action != 1`) strictly using data `<= t`:
- **I1 (`rv20_pct`):** 20-day realised volatility `std(ew_ret_{t-19..t}, ddof=1)` of the equal-weight market daily return, ranked as a causal percentile within the trailing 250 trading days. Higher = more panic.
- **I2 (`limdown5`):** 5-day rolling mean share of tradable stocks closing at lower board price limit (`-10%` main board, `-20%` STAR/ChiNext post `2020-08-24`, `-30%` BSE). Higher = more panic.
- **I3 (`neg_breadth5`):** Negative 5-day rolling mean advance/decline breadth `-mean((N_adv - N_dec) / N_valid)` so that lower breadth (more decliners) = higher panic score.
- **I4 (`dd60`):** Drawdown depth of the equal-weight market wealth index from its trailing 60-day peak (`1 - ew_idx_t / max(ew_idx_{t-59..t}) >= 0`). Higher = more panic.

### Causal Tercile Mapping (No Full-Sample Cutoffs)
On each trading day `t`, compute each indicator's causal mid-rank percentile `p_t ∈ [0, 1]` within its own trailing 250 trading days `{t-249, ..., t}` (min 120 valid days; 2020–2021 provides ~485 warm-up days so 2022–2024 has 0 NaNs):
- `high panic`: `p_t > 2/3`
- `mid`: `1/3 <= p_t <= 2/3`
- `low panic`: `p_t < 1/3`

Pre-declared directions:
- **`concentrate` ("panic → concentrate"):** `high → 50`, `mid → 100`, `low → 200`.
- **`diversify` ("panic → diversify"):** `high → 200`, `mid → 100`, `low → 50`.

## 4. Frozen Primary Cell & Full Surface
- **Primary cell (frozen; Nagel 2012 RFS — reversal profits rise with market volatility):**
  - `I1 × concentrate × mode_a` (20d EW realised vol, panic → concentrate, fully invested).
- **Full surface:** `4 indicators (I1..I4) × 2 directions (concentrate, diversify) × 2 modes (mode_a, mode_b) = 16 cells`.

## 5. Pre-Registered Tests & Evaluation Metrics
1. **Primary lens:** `ex-2024-09..11` (`662` trading days). Also report **Full** (`720` days), **ex-BSE** (`720` days), and **per-year (`2022, 2023, 2024`)**.
2. **Standing return metrics (every returns table):** CAGR, Log-Growth (`×242`), Arithmetic (`bp/d`), Volatility Drag `σ²/2` (`bp/d`), MDD, Calmar (`CAGR/|MDD|`), Sharpe, and Annualized Turnover.
3. **Paired stationary bootstrap (`mean_block = 20`, `B = 10,000`)** on `ex-2024-09..11` for both **arithmetic `bp/d`** and **daily log-growth (`bp/d` & `×242`)**:
   - vs **Constant `M = 100`** (B primary)
   - vs **Constant `M = round(mean(M_t))`** (matched to each rule's own realised mean `M_t`)
   - For **Mode (b)** cells, additionally vs **Constant exposure `Const(e_bar)`** (`e_bar_k * r_{B(M=200)}` matching each cell's realised mean invested exposure `e_bar_k` — arithmetic, log-growth, and Sharpe diff).
4. **Random-state circular-shift null (`shift >= 60` trading days, `B = 1,000` replicates + exact 601-shift enumeration on `T = 720`):**
   - Circularly shifts the `M_t` sequence by `s ∈ [60, T-60]`, preserving exact switch count and mean `M_t`. Evaluated on the primary cell (`I1 × concentrate × mode_a`) and matched Mode (b) counterpart (`I1 × concentrate × mode_b`) on `ex-2024-09..11` (both arithmetic `bp/d` and daily log-growth).
5. **Family-wise multiple testing across all 16 cells:**
   - **Studentized Romano–Wolf** (`B = 10,000`, `mean_block = 20`, shared stationary bootstrap indices across all 16 cells) on `ex-2024-09..11` for:
     - Arithmetic `bp/d` vs `Const(M=100)` (Newey–West HAC studentized)
     - Daily log-growth vs `Const(M=100)` (Newey–West HAC studentized)
     - Sharpe diff vs `Const(M=100)` and vs matched benchmark (`Const(M=M_bar)` for Mode (a), `Const(e_bar)` for Mode (b)) (Ledoit–Wolf HAC studentized).
