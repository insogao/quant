# L7 MIN v0.1: minute-level cross-stock feedforward network (MF, I029) and opening-confirmation entry (O, I027)

- **Author:** architect, 2026-12-04. Written before any result.
- **Families:** `l7_mf` and `l7_o`. Both are exploratory and separate from the closed L7 Holm family.
- **Data:** 2022–2024 is spent, so a pass makes a design a **candidate** only, not a finding.
- **Shared code:** read `research_reframe/common/README.md` first and import from it. GPU training must reuse the `l4/engineering_v2` conventions: `engine.train`, memmap/PackedDataset, spawn workers, BF16, the per-stage GPU% gate and the RSS guards.
- **Hard rules:** data ≤ 2024-12-31, asserted on load. No interpolation. Do not touch `D:\quant\qmt`.

## Why
1. **MF.** The user's view is that stocks constantly react to one another, and that this should show up at least at minute resolution. L7-X's set-attention (2×ISAB) **could not learn a planted pair-specific lead-lag** (an optimisation failure), so it never ran on real data. The cross-stock hypothesis is therefore untested.
   - MF sidesteps the learnability problem. Group-level return vectors go in as **explicit inputs**, and a shared feedforward net learns how each stock responds to them.
   - In L7-X, the group-level control PC-(a) passed with t = 18. So group-level inputs are learnable.
2. **O.** In D1b, delaying entry unconditionally to 10:00 costs 4–10 bp per round trip. Conditional entry, buying only when the opening minutes confirm the move (or after a pull-back to yesterday's average), has never been tested.

## Module MF (I029)
**Data and sampling**
- QDC 1-minute bars, `D:\quant\2020.parquet` … `2024.parquet`, aggregated to 5-minute bars (48 per day).
- Decision times τ: every 30 minutes, 10:00 … 14:30 (10 per day). The 09:30 bar includes the call auction and is kept as a separate input.
- Folds as before: train ≤ 2021 → validate 2022; ≤ 2022 → 2023; ≤ 2023 → 2024 (expanding, with a 1-day purge).
- Universe: non-suspect names with valid bars. Halted, zero-volume and limit-locked bars are marked invalid and never filled.

**Target.** Forward residual return of stock i from τ to τ+h, minus the same-time EW across all valid stocks.
- Primary h = 30 minutes.
- Descriptive: h ∈ {5, 60, to-close, next-open}.

**Inputs at τ, all using data ≤ τ**
1. **Own:** the last 12 five-minute returns; volume z-scores against the stock's own 20-day same-time-of-day mean; open-gap; return since the open.
2. **Group vectors (explicit cross-stock information).** Groups G are:
   - the PIT `sw_l1` (~31 groups);
   - 30 trailing-250-day correlation clusters, rebuilt monthly;
   - 5 liquidity quintiles;
   - the market.

   For each group, compute the **leader** (top-10% by 20-day amount) EW return and the rest-of-group EW return over the last 1, 3, 6 and 12 bars. That gives ≈ 67 groups × 2 × 4 ≈ 536 numbers, shared by all stocks at τ.
3. **Stock descriptor** (so that responses can differ by stock, without IDs): its `sw_l1` one-hot, its cluster one-hot, liquidity, 20-day volatility, size proxy, and its beta to its own group leader over the trailing 20 days.

**Models (parameters within ±10% between the MLP variants)**
- **MF-full:** a 3-layer MLP (width 256, GELU, dropout 0.2, AdamW) on [own, group vectors, descriptor], plus a **bilinear term** `d_iᵀ W g_τ`. Here d_i is the descriptor embedding and g_τ the group vector, so "which kind of stock follows which group" is directly representable.
- **MF-own (control):** the same model, but the group vectors are replaced by market-only inputs. The **cross-stock increment is MF-full − MF-own.**
- **Trees:** LightGBM-full and LightGBM-own on the same inputs. This answers whether a network beats trees at minute resolution.
- **Seeds:** 3 per model. Fixed epochs chosen inside the training folds; no validation early stopping.

**Controls before any real fold (lessons from X)**
- **PC-1 (group lead-lag):** plant group-g leader returns at lag 1–3 bars into the returns of a descriptor-defined follower subset. MF-full must beat MF-own at t > 3, at realistic noise.
- **PC-2 (pair-specific):** the same, but with a single leader stock driving a descriptor-defined subset.
- **NegCtrl:** labels shuffled within τ. The incremental IC must satisfy |Δ| < 2 SE.

If any control fails, stop and report. Do not run real folds.

**Primary test**
- Statistic: the daily mean of per-τ RankIC; paired difference (MF-full − MF-own) at h = 30 minutes.
- Inference: HAC6; Holm m = 2, together with LGBM-full − LGBM-own; TOST ±0.004.

**Translation (descriptive)**
- (a) **Daily feature:** the 14:30 prediction for to-close and next-open, plus the day's mean prediction, added to C1_POS. Paired daily IC test, as in `l6/a0_vol`.
- (b) **Input to Module O:** the 10:00 prediction is offered as an extra entry rule.
- Stocks are T+1, so MF is **not** an intraday stock strategy. Intraday use is for CBs (T+0) later, once CB minute data and protocol allow.

**Compute**
- Rows: ≈ 5,000 × 10 × 242 × 2 years ≈ 24M per fold, stored as float16 memmap (≈ 25 GB across folds on D:).
- Run the 10-step profile and GPU gate first. Estimated at a few hours on the 4060.

## Module O (I027): opening-confirmation entry
**Candidates.** At close t, the top K = 100 by C1_POS (frozen predictions). On t+1, up to N = 50 are bought.

**Observation window.** w ∈ {1, 3, 5, 15, 30} minutes after 09:30. The fill is the next minute's VWAP; if that bar is locked at the limit, the trade is unfillable. Auction gap = open / prev close − 1, recorded.

**Rules, each choosing ≤ 50 of K at time w** (both directions are pre-declared, because the model is reversal-leaning)
- **R0:** unconditional top-50 by score at time w. This is the **delay control**.
- **R-own±:** combine the score rank with own return since the open (strong-first and weak-first).
- **R-sec±:** the same with the `sw_l1` EW return since the open.
- **R-rel±:** the same with own minus sector.
- **R-MF:** the MF 10:00 prediction, only if MF passes.
- **R-dip (the user's pull-back idea):** a limit buy at the level L ∈ {yesterday's MA5, MA10, yesterday's VWAP}, valid 09:30–10:30.
  - (i) If the limit doesn't fill, skip the name.
  - (ii) If it doesn't fill, buy at 10:30.
  - **Required:** report the forward returns of filled and unfilled names separately (fill-selection bias). Also report a matched control: the same names at the same time without the condition.

**Metric**
- Entry price → t+6 open, as excess over EW_univ, in an H5 sleeves cohort book. Cost-free and with modelled costs.
- The `decision_v3` ledger is descriptive, where entry-price overrides are supported.

**Primary cell (frozen on theory before results)**
- R-rel+ (strong relative to sector) at w = 15. The literature basis is Gao, Han, Li & Zhou (2018, JFE) on first-half-hour intraday momentum, with 15 minutes as an early decision point.
- Contrast: paired against R0 at w = 15, stationary bootstrap, two-sided α = 0.05.
- Also required: beating random selection of 50 from K at w = 15 (≥ 200 replicates, p_perm < 0.05).

**Surface.** All cells are reported, with studentized Romano–Wolf across them. Three lenses plus per year. Log-growth, MDD and Calmar sit next to bp/d.

## Outputs and order
- **Folders:** `l7/mf/` and `l7/o/`, each with PREREG.md and a sha256 written first. Log to attempts.jsonl and the ideas/experiments CSVs.
- **Order:** O first (CPU, minutes; it needs only the 1-minute bars and the frozen predictions). Then the MF controls, then the MF folds.

## Questions for reviewers
1. Is the explicit group-vector + bilinear design enough to represent the cross-stock effects the user means? For example, "a crash in the leader of an AI-chain group hits its followers harder than others."
2. In MF, is MF-own the right control? Does the target's subtraction of the same-time EW hide anything important?
3. In O, is the R-dip fill-bias handling sufficient? Is the frozen primary cell defensible?
4. Any look-ahead risk in the minute aggregation, the cluster rebuild, or the 09:30 auction bar?
