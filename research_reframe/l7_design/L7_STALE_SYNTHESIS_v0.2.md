# L7 STALE v0.2 synthesis (I068). Descriptive only. Supersedes v0.1

**Author:** architect, 2026-12-08. Written before any result.

**Reviews:** both adopted.
- `reviews/L7_INTRAT_STALE_REVIEW_opus.md`: STALE Minor.
- `reviews/L7_INTRAT_STALE_REVIEW_gemini.md`: STALE Major.

## Changes vs v0.1

1. **Primary unit: quarterly buckets q = 0..7.** Use quarters since the freeze, not months.
   - The fresh reference refits quarterly, so monthly buckets alias the calendar and make ΔIC(1..3) ≡ 0 by construction.
   - q = 0 is the bit-equality check against the hist_oos quarterly refit. Assert it.
   - Monthly k is reported as a secondary view only.
2. **The estimand is ΔIC(q)**, the frozen IC minus the fresh IC, paired by day. The IC level mixes model age with market regime, so it is reported only as context.
   - CIs come from a **resample over anchors**, with B = 2,000 bootstrap draws of the 28 anchors. Daily HAC is not used across stitched gaps.
3. **Control A: equal-data arm, separating sample size from staleness.**
   - Add `L1_roll24m`, a fixed 24-month rolling window, run both frozen and fresh. Its staleness curve contains no data-growth effect.
   - Also report the ratio of fresh to frozen training rows per bucket, as a covariate.
   - Per REPORT_W, sample size dominates, so the expanding ΔIC is the cadence answer and the roll24m ΔIC is the pure-drift answer.
4. **Control B: input drift.** Add a rank-gauss-input arm (the same LightGBM config on per-day rank-gauss features), frozen and fresh.
   - If its curve is flat while the raw-input curve decays, the remedy is input normalisation, not faster refits.
5. **Split anchors three ways:**
   - pre-2016 vs 2016+;
   - anchors whose 24-month window does or does not cross a data-pipeline break (2018-08-20 SH close; 2020-01 minute pipeline);
   - anchors whose window does or does not contain 2015.
6. **Naming.** Confirm whether `preds/L1_expanding_M_hist.parquet` really is a quarterly refit (the "_M" suffix suggests monthly), and use the actual refit cadence for the fresh reference.

## Outputs

**Curves.** ΔIC(q) with anchor-bootstrap CIs for the three arms: expanding, roll24m and rank-gauss.

**Decay summaries**
- The slope per quarter.
- The q at which ΔIC crosses −0.005 and −0.01.
- The splits from item 5.

**Guards and compute**
- No portfolio returns.
- No selection for any other study.
- Hard cap 2021-12-31.

**Compute:** 3 arms × 28 anchors ≈ 84 LightGBM fits. The roll24m and rank-gauss arms train on fewer rows, or use cheap transforms. Expect about 2–4 h on Kaggle CPU or the spare CPU of a busy L4 (per the routing rule). Memory-map `x_raw`. Run it portably via `common/paths.py`.
