# L7 S1 (E023) — Holding-Count Surface (`l7/nsurf`) Pre-Registration

- **Date frozen:** 2026-12-04 (written BEFORE running any S1 calculation)
- **IDs:** Experiment `E023`, `trial_family = "l7_nsurf"` (descriptive-only study; `2022–2024` is spent, so **no "best N" is selected**).

## 1. Data & Hard Boundary
- **Strict cutoff:** Strictly `<= 2024-12-31` (`assert_max_date_le_2024`). Zero access to `>= 2025-01-01` or `>= 2026-10-01`. Zero interpolation.
- **Signals:** Frozen `C1_POS` explicit predictions (`fold{2023,2024,2025}_POS.parquet`, `2022–2024`).
- **Ledger:** Unmodified `decision_v3.run_ledger` via `common.ledger.run_preset` (`V0`: `H=5, 2N buffer`; `V4`: `H=10, 2N buffer`). Each preset's `2N` buffer automatically scales with `N`.

## 2. Grid & Cost-Free Column
- **Net ledger grid (28 cells):** `Preset ∈ {V0, V4} × N ∈ {20, 30, 50, 75, 100, 150, 200} × Capital ∈ {1M, 3M}` (each evaluated across `Full`, `ex-BSE`, `ex-2024-09..11`, and per calendar year `2022, 2023, 2024`).
- **Cost-free top-N reference column (7 cells):** `H=5 sleeves`, `buffer=False`, `lots=False`, `costfree=True` for `N ∈ {20, 30, 50, 75, 100, 150, 200}`, aligned with Module A's top-N curve.

## 3. Standing Metrics & Plateau Flatness Assessment
- **Standing geometric & friction metrics (via `common.report.geometric_summary`):** Net CAGR, Log-Growth (`mean daily log return × 242`), Arith (bp/d), `σ²/2` Vol Drag (bp/d), MDD, Calmar (`CAGR / |MDD|`), Sharpe, Annual Turnover, Cost Drag (ann cost % and bp/d; weighted RT bps), Lot Skips (`small_lot_buy_orders`), and Min-Fee Share (`minimum_premium / total_cost` and fraction of orders hitting the 5 RMB minimum fee).
- **Plateau flatness check:** For each `(Preset, Capital)` curve across `N ∈ {20, 30, 50, 75, 100, 150, 200}`, compute adjacent-`N` paired differences (`N_{k+1} − N_k`) in daily log-return (`×242` log-growth), arithmetic return (bp/d), and Sharpe ratio, with Politis–Romano stationary bootstrap SE (`mean_block=20, B=5,000`) on BOTH `ex-2024-09..11` and `Full` lenses. State explicitly whether the plateau is statistically flat (`|Δ| < 1.96 × SE`) without picking a "best N".
