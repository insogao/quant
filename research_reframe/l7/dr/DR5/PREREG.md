# DR5 Pre-Registration — Review Interval Sweep (P–F Interval Test, O2 R3)

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR5`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR5), `IDEAS_V2_O2.md` (R3 — P–F Inspection Interval)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / candidate-only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Experimental Grid (Frozen)

- **Base strategy:** Primary B (`M = 100, q = 30%, 1M RMB`), entry ranking & equal-weight backfill rules unchanged.
- **Unified review interval sweep (primary):** `H ∈ {1, 2, 3, 5, 10}` trading days (`H = 5` reproduces Primary B bit-for-bit; verified by pytest), run on BOTH `Full` and `ex-BSE`.
- **Decoupled sensitivity arm:** Exit review every `H ∈ {1, 2, 3, 5, 10}` days with entry/backfill cadence held fixed at `entry_h = 5` days (measures pure early-exit value when cash waits for the 5-day backfill schedule).
- **Mechanism diagnostic (O2 R3 P–F interval):** For held positions in Primary B, measure empirical trading days from first crossing warning threshold `P` (score falls below 50th percentile) to action threshold `F` (score falls into bottom 30%), yielding the reliability-engineering prior `H* = round(median(P–F) / 2)`.

## 2. Frozen Primary Test

- **Frozen Primary:** Paired `Δ log-growth = g(H=1) - g(H=5)` (mean daily log return diff × 242) with Politis–Romano stationary bootstrap (`mean_block = 20, B = 5,000`, two-sided `p`), evaluated on `Full`, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`).
- **Verdict rule:**
  - `H1_BEATS_H5`: `Δ log-growth (H=1 − H=5) > 0` with `p < 0.05` on BOTH `Full` and `ex-2024-09..11`.
  - `H1_WORSE_OR_FLAT`: `H=1` does not significantly beat `H=5` (report exact optimal `H` on the 5-point surface descriptively).
