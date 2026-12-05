# L7 MIN v0.2: synthesis (MF, I029, and O, I027)

- **Author:** architect, 2026-12-04, written before any result.
- **Supersedes:** `L7_MIN_DESIGN_v0.1.md`.
- **Reviews:** `reviews/L7_MIN_REVIEW_opus.md` (Major, 8 blocking items) and `reviews/L7_MIN_REVIEW_gemini.md` (Major, 6 blocking items). Every point the two reviews agree on is adopted; where they differ, a ruling is given below.
- **Ground rules:** use `common/` (read the README first). Data must be ≤ 2024-12-31, asserted on load. No interpolation. Do not touch `D:\quant\qmt`.

## Shared minute-data rules (both reviews, blocking)
- **Bars:** 241 one-minute bars per day, right-labelled (stamped with the bar's end time), unadjusted.
  - Five-minute aggregation groups bars by end time: (09:31–09:35], and so on. A unit test must show that no bar falls into two buckets.
  - The 09:30 bar is auction-dominated, and on SZSE it is partly continuous trading. Use it **only** as an input (the open-gap feature), never inside a target.
- **Lunch:** there are no bars between 11:30 and 13:00. All horizons count **trading minutes**.
- **Adjustment:** cross-day quantities (multi-day lookbacks, open gap, MA levels) are factor-adjusted with the PIT backward factor. Within-day returns need no adjustment.
- **Universe:**
  - Exclude B-shares (`2xxxxx.XSHE`, `9xxxxx.XSHG`).
  - Keep BSE, and report ex-BSE alongside.
  - Leaders are ranked by 20-day amount using data ≤ d−1.
- **Limit and tradeability:** use only states known at decision time.
  - Never drop rows because of their status at τ+h; that would truncate the future.
  - Limit-up leaders stay **in** the input vectors.
  - A target whose entry bar (τ+1) is limit-locked (high == low at the limit) or has zero volume is tradeability-masked: it is excluded from the primary IC and counted.

## Module MF (I029)
**Decision times.** τ ∈ {10:00, 10:30, 11:00, 13:30, 14:00, 14:30}, six per day. 11:30 is dropped because h = 30 would cross lunch.

**Target**
- VWAP of bars (τ+1 … τ+6) over the next 30 trading minutes, relative to the VWAP of bar τ+1. This **skips one bar**, which controls for stale prices (Opus B4).
- The result is residualised by the same-τ EW and rank-gaussianised across the cross-section at each τ.
- Loss: MSE.

**Inputs** (cross-sectionally standardised per τ, with missing-value masks)
- **Own features:**
  - the last 12 five-minute returns;
  - volume z-scores against the name's own same-time-of-day mean;
  - open gap;
  - return since the open;
  - **minutes since the last trade**;
  - an illiquidity flag.
- **Groups.** One rule replaces cluster one-hot encodings: monthly rebuilds permute cluster labels (both reviews), so a stock's **own** cluster enters as features, not as an index.
  - PIT `sw_l1`, which has stable labels and is used as a one-hot index into the group table.
  - The stock's own correlation-cluster features: its cluster's leader and rest returns at lags {1, 3, 6, 12}.
    - Clusters use a trailing 250-day window, warm-started from `daily_ext_2011_2019`.
  - Liquidity quintiles and the market.
  - Leader and rest are **separate** inputs, and each has **positive and negative parts** (crash ≠ rally; Opus suggestion).
- **Storage is factorised** (both reviews):
  - the group table g_(day,τ) is stored once and kept resident on the GPU;
  - per-row storage holds only own features, descriptors and indices;
  - deterministic stratified subsampling (by day × liquidity quintile) gives ≤ 8M training rows per fold.

**Control ladder** (parameter counts matched within ±10% by width)

| Rung | Inputs |
|---|---|
| MF-own | own features plus market |
| MF-owngroup | adds its own `sw_l1` and own-cluster leader/rest vectors |
| MF-full | adds all `sw_l1` group vectors, plus the bilinear term `d_iᵀ W g_τ` |
| Placebo | MF-full with "leaders" replaced by random group members, matched on liquidity |

- **LightGBM** runs at the MF-own and MF-owngroup rungs only, on the same subsampled rows (about 60 features). A full-table GBDT does not fit in RAM.
- **Training:** 3 seeds. Epochs are chosen on an inner validation set (the last training year, 1-day purge).

**Controls before any real fold**
- **PC-1:**
  - Plant the signal in **labels only**, orthogonalised to own features and to the market.
  - The signal is group-leader returns at lag 1–3 bars, applied to a descriptor-defined follower subset.
  - Four strengths give an MDE curve.
  - Pass rule: MF-owngroup − MF-own reaches t > 3 at the two strongest levels.
- **PC-2:** single-leader pair lead-lag. This is now **descriptive only**; it marks the architecture's limit, because a single leader is diluted by 1/K (both reviews).
- **NegCtrl:** an independent within-τ label shuffle per seed. Required: |Δ| < 2·SE, **and** absolute IC < 2·SE for every model.
- If PC-1 or NegCtrl fails, stop.

**Primary test**
- Paired daily mean of the per-τ RankIC on tradeable rows.
- **(MF-owngroup − MF-own)** and **(MF-full − MF-owngroup)**, Holm m = 2, HAC6.
- **Equivalence bound:** max(0.002, 0.1 × IC_own), recalibrated because the 30-minute IC baseline is low.

**Required breakdowns**
- by liquidity quintile; a pass must also show a positive increment in quintiles 3–5, to rule out stale prices;
- by τ;
- by leader-down vs leader-up;
- the placebo;
- the three lenses and per year.

**Daily translation (descriptive)**
- Build the 14:30 prediction (to-close and next-open horizons) plus the day-mean prediction.
- Combine as a fixed-weight rank blend: 0.75·rank(C1_POS) + 0.25·rank(MF_daily), as in L5-IMG.
- Cross-fitted stacking is deferred, because 2020–2021 has no out-of-fold MF predictions (Opus).

## Module O (I027)
**Basics**
- Candidates: the top K = 100 by C1_POS at close t. On t+1, up to N = 50 are bought.
- Windows: w ∈ {0 (= t+1 open), 1, 3, 5, 15, 30} minutes.
- Fill: the VWAP of the first bar after w.

**Unfillable handling, identical for every rule.** A name is unfillable if its fill bar is limit-locked or has volume = 0. Its slot passes to that rule's next-ranked eligible candidate; if none is left, the slot stays in cash. Report unfillable counts by rule.

**Benchmark.** EW_univ measured from the same entry minute's VWAP to the t+6 open, so timing is matched (Opus B7).

**Combination formula (frozen)**
- z = rank(score) + λ·rank(signal), with λ = 1.
- λ ∈ {0.5, 2} is descriptive.
- The signal is one of:
  - own return since the open;
  - `sw_l1` EW return since the open;
  - own minus sector.
- Each is taken in both directions (±).

**R-dip (the user's pull-back idea)**
- Level L ∈ {yesterday's MA5, MA10, VWAP}, adjusted for dividends and splits.
- A fill counts only on a **trade-through**: low ≤ L − 1 tick within 09:31–10:30.
- If the open is already ≤ L, the name is tagged **gap-below** and bought at the open. This group is reported separately; it is the trap where a reversal model's limit order turns into a market order.
- Unfilled names go to (i) cash, or (ii) a buy at 10:30.
- **Required decomposition:**
  - price improvement on filled names;
  - missed return on unfilled names;
  - the same names bought unconditionally at the same time (matched control);
  - the drift in cash exposure.

**Gates**
- Every rule must beat **both** R0(w), the delay control, **and** R0(0), the t+1 open, which is the economic gate.
- It must also beat random selection of 50 from K at the same w (at least 200 replicates).

**Primary (revised; Gao et al. 2018 is market-level motivation only, and the cell is labelled theory-weak)**
- R-rel+ and R-rel− at w = 30, each paired against R0(0).
- Holm m = 2, stationary bootstrap, ex-2024-09..11 lens.
- MDE80 is stated in PREREG.

**Reporting**
- Full surface with studentized Romano–Wolf.
- Log-growth, MDD and Calmar.
- Three lenses and per year.

## Order
1. O (CPU, fast).
2. MF data build, with the unit tests for buckets, lunch and stale prices.
3. MF profile and GPU gate, following the `engineering_v2` conventions. The 4D-token entry is not directly reusable; reuse `engine.train`, the memmap layout and the gates.
4. PC-1 and NegCtrl.
5. Real folds.

**IDs:** O = E027, MF = E028.

## Amendment v0.2a (2026-12-04, adopted from IDEAS_V2_O4 review points before any MF/O run)
1. **Effective sample size:** group vectors are shared across stocks at a given τ, so the effective N for cross-stock parameters is ≈ number of (day, τ) ≈ 1,450 per year, not rows. Therefore:
   - compress the all-group input to ≤ 20 dims (PCA fitted on training folds only);
   - make the bilinear W **low-rank (rank ≤ 4)**;
   - report the parameter count of the cross-stock pathway.
2. **MF-lat control rung (between MF-own and MF-owngroup):** own features plus the stock's *own* lagged response to the market and to its own group, with no other-group inputs.
   - The cross-stock increment is MF-full − MF-lat, and it replaces MF-full − MF-owngroup as the second Holm test.
3. **`sw_l1` code change on 2021-07-30 (28 → 31 codes):** map both code sets to a stable crosswalk, or use only the post-change codes with a PIT mapping. Assert in a test.
4. **Extra negative control (NegCtrl-swap):** replace g_τ with the group vector from a random *other day* at the same τ.
   - The cross-stock increment must vanish (|Δ| < 2·SE).
   - This is in addition to the per-seed label shuffle.
5. **14:57–15:00 closing-auction bars** are treated like the 09:30 bar: input only, never inside a target.
6. **Module O ceiling (run first, minutes):** report the share of the t+1-open→t+6-open candidate excess already realised by each w.
   - If ≥ 80% is realised before w = 30, state that O's maximum possible gain is bounded.
   - Run O anyway, as pre-registered.
7. **R-dip:** every variant ends its holding period at the same t+6 open.
