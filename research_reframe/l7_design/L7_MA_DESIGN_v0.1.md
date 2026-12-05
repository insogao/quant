# L7 Module MA v0.1: moving-average exposure rules, full surface (I024)

- **Author:** architect, 2026-12-04. Written before any result.
- **The user's idea:** cut exposure when the market is weak, for example when both the 20-day and the 5-day moving averages point down.
- **What Module T covered:**
  - a learned 8-feature model, 200-day MA, 12–1 TSMOM and vol-managed exposure;
  - none beat constant exposure at the same mean exposure: ΔSharpe p = 0.99;
  - short MA-slope rules were **not** tested.
- **Framing:** this is an exploratory family, `l7_ma`, separate from the closed L7 Holm family.

## Data
- **Traded asset:** sg0, the causal weekly-rebuilt EW low-liquidity tercile, built as in Module T.
- **Signal indices:** sg0 and the EW all-market index (both 2011–2024, built from `daily_ext_2011_2019` + panel).
- **Descriptive signal indices:** SSE Composite (sh000001) and CSI 1000 (sh000852), only from 2018-08 in local data.
- **No look-ahead:**
  - The signal uses closes ≤ t.
  - Exposure applies from t+1 (close-to-close return of t+1).
  - Cost is 20 bp per unit |Δe|.
- **Sample:** 2012–2024 after warm-up.
- **Lenses:** full, ex-2015, ex-2024-09..11, and per year.
- **Shared code:** use `research_reframe/common/` (read `common/README.md` first). Data is ≤ 2024-12-31.

## Rule families (all pre-declared)
| Family | Rule | Exposure |
|---|---|---|
| R1 slope-and | MA_S slope < 0 **and** MA_L slope < 0 (slope = MA_t − MA_{t−1}) → reduce | e ∈ {e_low, 1} |
| R2 price-vs-MA | close < MA_L → reduce | e ∈ {e_low, 1} |
| R3 cross | MA_S < MA_L → reduce | e ∈ {e_low, 1} |

- **Grid:** S ∈ {3, 5, 10}, L ∈ {20, 30, 60}, e_low ∈ {0, 0.5}, signal index ∈ {sg0, EW}. That gives 72 cells (R2 ignores S, so it has 12 unique cells).
- **Primary cell, frozen (the user's literal rule):** R1, S = 5, L = 20, e_low = 0.5, signal = sg0.
- **Whipsaw control:** a rule changes exposure only on a change in its state, and the 20 bp cost is charged on every change.

## Evaluation
- **Comparison per cell:** the rule vs **constant exposure at the rule's own realised mean exposure**. This separates timing skill from simply holding less.
- **Metrics:**
  - ΔSharpe;
  - Δ annual return;
  - MDD;
  - downside capture (on days the sg0 return is in its bottom 10%);
  - number of switches per year.
- **Inference:**
  - The primary cell gets a paired stationary bootstrap (mean block 20, B = 10,000), two-sided.
  - The family uses a Romano–Wolf stepdown, which is a max-statistic test on the same bootstrap, across all cells.
  - A finding requires all of the following:
    - the primary cell's p < 0.05;
    - a Romano–Wolf-adjusted p < 0.10 for the primary cell;
    - consistent signs in the neighbouring cells (S ± 1 step, L ± 1 step);
    - survival on the ex-2015 lens.
- **Descriptive overlay:** the primary cell applied to the V4 strategy NAV, 2022–2024. That window is spent, so no verdict comes from it.

## Outputs
- **Location:** `research_reframe/l7/ma/`, with PREREG.md first.
- **Report:** opens with the returns table: primary cell vs constant exposure vs always-in, for full / ex-2015 / ex-2024-09..11, and per year. Then the surface heatmaps of ΔSharpe.
- **Logging:** E022 and I024 in attempts.jsonl and the ideas CSVs.

## Questions for reviewers
1. Is constant exposure at the rule's own mean exposure the right control, given the user's goal of protecting in declines? Should downside capture be a co-primary metric?
2. Is Romano–Wolf over 72 correlated cells adequate?
