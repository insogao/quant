# L7 NOISE v0.2 synthesis (I071). Supersedes v0.1

**Author:** architect, 2026-12-08. Written before any result.

**Reviews:** Opus rated it Major and Gemini Blocking. Both are adopted.

## 0. Step 0 audit (zero labels, blocking)

1. **Industry coverage.** Per-year PIT SW-L1 coverage for 2011–2024, including BSE. Taxonomy switches fall on 2014-02-21 and 2021-07-30.
   - Check for back-dated revisions: the current code keeps the latest `update_time` per interval.
   - A NULL industry falls back to the market-only factor.
2. **Minute data.** Per-year minute-file availability and a schema-parity check for 2011–2024.
3. **Warm-up.** Seed the 2020–2024 build from the 2019 daily data (`daily_ext`, from 2019-06-01), as `nnopt/data_prep.py` does.

## 1. Block D: features, all cross-sectionally informative and causal

### Betas
For each stock j and day s:
- Estimate β_m and β_i by ridge on **[s−250, s−21]**, needing at least 120 observations. Shrink toward (1, 1), with an intercept.
- The market factor m is the EW market return.
- The industry factor is the **leave-one-out EW** return of j's PIT industry peers *as of day s*, minus m.
  - If there are fewer than 3 peers, fall back to market-only.
  - Use only eligible rows that are not suspect actions.

### Residual
- e_s = r_s − β_m·m_s − β_i·(ind_{−j,s} − m_s), using the lagged betas, so the residual is out-of-sample every day.
- The intercept is not subtracted.

### Features (≈ 18)
- **Residual momentum:** Σe over {5, 20, 60} days, each divided by the residual vol.
- **Relative moves**, over w ∈ {5, 20}:
  - (β_m − 1)·m_w;
  - ind_{−j,w} − m_w;
  - r_w − ind_{−j,w}.
- **Idiosyncratic vol:** residual vol over {20, 60} days, and the ratio of idio to total vol.
- **Own-move share:** |e_5| / |r_5|, and the 5-day sign agreement between stock, industry and market.
- **Excluded from the primary:** day-constant market levels (m_5, m_20). They are kept for ablation only, given the E015 and E025 cross-day overfitting history.

### Intraday features
- Build from **5-minute bars, 09:35–14:55**: drop the 09:30 auction bar and end before the closing auction.
- Use the lagged daily β_m.
- Features: the intraday residual realized vol, and the residual 14:30–14:55 move.
- Handle the 2016-01 circuit-breaker days explicitly.
- Stream month by month, keeping memory at 12 GB or less in a single process.

## 2. Arms

All arms share the same folds: quarterly expanding refits from 2011, 2013–2021 evaluation, and the purge rule.

| Arm | Description |
|---|---|
| **Base** | L1 on the 89 features. Must have bit-parity with the archived hist preds. |
| **Test** | L1 on the 89 features plus Block D. |
| **Seed-null** | Base with a different LightGBM seed (bagging/feature-fraction seed). Its ΔIC versus Base is the noise yardstick. |
| **Shuffle control** | Block D permuted jointly within each day (one permutation per day for all D columns), plus a ≥ 60-day circular date shift. |
| **Context-only** (secondary) | L1 on the 89 features plus the 6 mkt_state variables. |

**Replication**
- Extend the quarterly refits through 2024 for the Base, Test and Seed-null arms, using the combined 2011–2024 panel with the warm-up seeding.
- Lenses: Full, ex-BSE, ex-2024-09..11.

## 3. Test

**Primary (m = 1).** The paired daily ΔRankIC, Test − Base, over 2013–2021.

**Inference**
- Use a **fold-block bootstrap**: resample whole quarterly folds, B = 5000. Daily HAC is not used because the seed effect persists across a fold.
- **Pass** requires all of:
  - one-sided p < 0.05;
  - ΔIC above the 95th percentile of the Seed-null ΔIC across its folds;
  - the shuffle control fails, i.e. its ΔIC is below +0.001 with t below 1.5;
  - the same sign ex-2015;
  - ΔIC > 0 in at least 6 of the 9 years;
  - no reversal in 2022–2024 in every lens (estimate ≥ 0, t > −1).
- **MDE:** estimate the MDE80 blind, from the Base-vs-Seed-null dispersion, before unblinding.

**Secondary (descriptive, Romano–Wolf)**
- Module B Δlog-growth and ΔMDD under EXEC_v2 with the user fee schedule.
- Sub-block ablations.
- The context-only arm.
- Excess vs EW_MicroCap.
- An exposure audit.

## 4. Compute

- Features: build locally on CPU in a single process with threads, ≤ 12 GB.
- Fits: run on Kaggle CPU, sharded by arm, then aggregate.
- No GPU. A neural-network follow-up happens only if L1 passes.
