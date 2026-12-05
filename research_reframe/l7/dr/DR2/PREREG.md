# DR2 Pre-Registration — (s,S) Rebalanced Module B (Fernholz Excess Growth + Min-Fee Awareness)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR2`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR2), `IDEAS_V2_O3.md` (1.1 + 3.1 — Fernholz Excess Growth & (s,S) Inventory Control)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / candidate-only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Experimental Grid & Controls (Frozen)

- **Base strategy:** Primary B (`M = 100, q = 30%, H = 5`).
- **(s,S) Rebalancing rule:** On every 5-day review day, for every retained position with current open weight `w_i = val_i / NAV_open` and target `w* = 1 / M`, if `|w_i - w*| / w* > band`, rebalance back to `w*` (trims executed before buys/adds, subject to 100/200-share A-share lots, limit blocks, and `min_fee_aware = True` skipping micro-rebalance trades whose 5 RMB minimum commission penalty exceeds 25 bp of trade notional).
- **Grid (15 core cells + diagnostics):**
  - Relative band: `band ∈ {0%, 25%, 50%, 100%, ∞}` of `1/M` (where `band = ∞` reproduces drift-B bit-for-bit; verified by pytest).
  - Capital: `C ∈ {0.3M, 1M, 3M}` RMB.
- **Additional diagnostics at 1M RMB:**
  - `min_fee_aware = False` comparison across `band ∈ {0%, 25%, 50%, 100%}`.
  - Daily rebalance check (`rebal_freq = 1`) at `band = 50%`.
  - Sign control: reverse rebalancing (`rebal_reverse = True`, adding to winners and trimming losers) at `1M, band = 50%`.
  - Theoretical Fernholz excess growth rate `γ* = ½(mean_i(σ_i²) - σ_p²)` estimated on B's universe.
  - `ex-BSE` runs for primary (`1M, band = 50%`) and `drift-B (1M, band = ∞)`.

## 2. Frozen Primary Test

- **Frozen Primary:** Paired `Δ log-growth = g(rebal B, 1M, band=50%) - g(drift-B, 1M)` (mean daily log return difference × 242) with Politis–Romano stationary bootstrap (`mean_block = 20, B = 5,000`, two-sided `p`), evaluated on `Full`, `ex-BSE`, and `ex-2024-09..11`.
- **Verdict rule:**
  - `POSITIVE_REBAL_GAIN`: `Δ log-growth > 0` with `p < 0.05` on BOTH `Full` and `ex-2024-09..11`.
  - `POSITIVE_NS`: `Δ log-growth > 0` on `Full` or `ex-2024-09..11` but `p >= 0.05`.
  - `NEGATIVE_OR_COST_EATEN`: `Δ log-growth <= 0` on both `Full` and `ex-2024-09..11`.
