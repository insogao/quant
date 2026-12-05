# DR1 Pre-Registration — Cost-Multiplier Band Test (Dixit Cube-Root Law vs Signal Shape)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR1`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR1), `IDEAS_V2_O3.md` (3.2 — Dixit Hysteresis Band Cube-Root Law)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / diagnostic candidate estimates only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Experimental Grid (Frozen)

- **Ledger:** `dr_ledger.run_extended_b_ledger` (verified bit-for-bit identical to `common.ledger.run_loser_exit_ledger` at `cost_mult=1.0` and to `costfree=True` at `cost_mult=0.0`).
- **Grid (90 cells, 1M RMB, H = 5):**
  - Cost multiplier: `cost_mult ∈ {0.0, 0.5, 1.0, 2.0, 4.0}`
  - Exit tail percentile: `q ∈ {0.10, 0.20, 0.30, 0.40, 0.50, 0.70}` (retention band width `w = 1 - q ∈ {0.90, 0.80, 0.70, 0.60, 0.50, 0.30}`)
  - Basket size: `M ∈ {50, 100, 200}`
- **ex-BSE lens:** Run full `cost_mult × q` slice (`30` cells) for primary `M = 100` on `ex-BSE`.

## 2. Frozen Primary Statistic & Hypothesis

- **Retention band width:** `w(q) = 1 - q` (wider `w` = smaller `q` = wider no-trade hysteresis zone).
- For each `(M, cost_mult)`, compute realized log-growth `g(q) = mean(log(1 + r_t)) × 242` and locate:
  1. Smooth quadratic-fit optimum `w*_smooth(c)` over `w ∈ [0.30, 0.90]` (primary, avoids discrete grid jumps per O3 3.2),
  2. Discrete grid argmax `w*_grid(c) = 1 - q*_grid(c)` (sensitivity).
- **Frozen Primary:** OLS slope `β_w = d log(w*) / d log(cost_mult)` across positive cost levels `cost_mult ∈ {0.5, 1.0, 2.0, 4.0}` for primary `M = 100` (and pooled across `M ∈ {50, 100, 200}`), plus turnover scaling slope `β_TO = d log(TO*) / d log(cost_mult)` and **zero-cost (`cost_mult = 0`) optimum `q*(0)` / `w*(0)`**.
- **Diagnostic interpretation (O3 3.2):**
  - `β_w ≈ +1/3` (`[0.18, 0.50]`) AND `β_TO < -0.30`: **Cost-driven** hysteresis band (Dixit–Janeček–Shreve scaling).
  - `|β_w| < 0.15` AND zero-cost optimum `q*(0) <= 0.50` (`w*(0) >= 0.50`): **Signal-shape-driven** (exit band reflects the bad-stock tail asymmetry rather than transaction costs).
  - Otherwise report exact empirical scaling regime honestly (`INTERMEDIATE` / `FLAT_BOUNDARY`).
- **Reporting:** Full, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`), opening with standardized returns table.
