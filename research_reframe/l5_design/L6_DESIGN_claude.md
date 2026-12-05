# L6 Design v0.1 (architect, 2026-12-03, written before any L6 results; pending dual review)

## 0. Lessons so far (facts, not conjecture)
| Experiment | Result | Implication |
|---|---|---|
| E0′/E0″ (L4 minute Transformer vs C0) | No arm beats C0 | Architecture alone is not enough |
| P0 probe | The L4 representation can recover most L3 features (MLP R² 0.80) | The network *can* compute operators |
| P1 | L4 embedding + L3 ≈ L3; a random embedding does as well | L4's input has no information beyond L3 |
| **POS (Stage A)** | **C0 + 15 long-window position features: +0.0070, Holm p 0.001, positive in all 3 years** | **The missing information is long-window relative position.** L4 anchored each day to the previous close, which erased exactly this |
| L5-IMG | Images: B1 negative, B2 TOST-equivalent; 1D same-information sequence (IC 0.046) > 2D image (0.037) | The representation form (image) does not matter. Information plus window normalization is what counts |

**Core hypothesis H-L6:** a sequence network that receives the **raw** daily bars of the past 250 trading days, normalized within each window (so that "position" is directly visible), can grow on its own the operators that POS and L3 approximate by hand. The bar: with **no hand-crafted features**, approach the new baseline **C1 = C0 + POS**; or, used as a supplement, add an increment beyond C1.

## 1. Baseline upgrade (R0, CPU, must come first)
- **C1 = C0 + POS**, the LightGBM from Stage A. It becomes the reference for every later comparison.
- **Net-return backtest** of C0 vs C1: ALL/S1/S2/S3 total return, drawdown, Sharpe, turnover, gross and net. This checks whether +0.007 IC survives costs. Descriptive only, no new Holm family.

## 2. Ladder (each rung has a gate; stop when one fails)
| Rung | Content | Gate to the next rung |
|---|---|---|
| R1 seq-only | 1D temporal CNN / small Transformer (d≈128, ≤2M params) on raw daily OHLCV+amount for 250 days; multi-scale normalized channels (see §3); label `hold_resid5`; **listwise / IC-style loss** (not binary) | Standalone IC t > 3 and corr with C1 < 0.6 |
| R2 increment | Cross-fitted stacking of R1 score into C1 (same protocol as B2), plus a fixed-weight rank blend | Pre-registered Holm family, TOST 0.004 |
| R3 cross-section | Add per-day stock-set attention (stocks see each other on the same day) | ΔIC vs R1 standalone > 0 with t > 2 |
| R4 world-model pretraining | JEPA-style: predict the latent of the next k days from history, all stocks 2020–train end; then fine-tune R1/R3 | Gain vs no-pretraining at the same compute |
| R5 minute branch | Add a 20-day minute-patch branch (L4 encoder, but with **window normalization instead of previous-close anchoring**) | Increment over R3 |

## 3. Input representation (R1)
- **Daily bars:** backward-adjusted with as-of factor; `factor_known==False` → invalid; `suspect_action` window → NaN; < 80% valid days → NaN; halted days masked (mask token), never interpolated.
- **Per-time-step channels** (no hand-crafted aggregates):
  - For each scale w ∈ {20, 60, 250}: OHLC normalized as `(p − min_low_w)/(max_high_w − min_low_w)` within that scale's trailing window. This lets the network see position.
  - Log return vs previous close.
  - `log(amount)` z-scored within the window.
  - A mask channel.
  - A limit-lock flag.
- **Not provided:** MAs, RSI, any L3 or POS feature. If R1 succeeds, it has learned them itself.
- Data starts in 2020. Rows with less than 250 days of history get a shorter left-padded window plus the mask; LightGBM-side NaN rules are unchanged.

## 4. Protocol (unchanged)
- Folds 2023/2024/2025 validating 2022/2023/2024 (672 pooled days); even-day subsample, 1024 stocks per day for training; ES on the last 10% of training with a ≥12-day purge; 5 seeds averaged.
- HAC6, two-sided, Holm per family, TOST 0.004, `ex_open_limit` and `all`; every fit logged to attempts.jsonl.
- **Never read test years or sealed data (≥ 2026-10-01).**
- Profile first (GPU util gate on train and val); process RSS ≤ 5GB, VRAM ≤ 7GB.

## 5. Controls
- **Negative:** within-day label shuffle on R1 (blend |Δ| < 2SE); also report the standalone IC (L5-IMG showed a shuffled net still has IC 0.017 — a random-filter effect). Use **random-init frozen R1 + LGBM** as the proper "no learning" baseline.
- **Ablations (descriptive):** drop the 250 scale (only 20/60) → does long-window matter inside the net? Previous-close anchoring instead of window normalization → direct test of the L4 failure explanation.
- **Probe:** can the R1 latent recover the POS features (R²)? Does R1 still add over C1 after that?

## 6. Open questions for reviewers
1. Is a listwise / IC loss safer than BCE for the 5-day cross-sectional target at this sample size?
2. Is R1 at ≤2M params on ~2.5M train rows per fold sized right, or should R1 start even smaller?
3. Is 2020-start data (≈ 1,000 days before the first validation year) enough for R4 pretraining to matter?
4. What is the most likely leakage path in multi-scale window normalization (e.g. adjusted prices, ex-rights days)?
5. Should the main R2 test be against C1 (strict) or C0 (comparable to earlier results)?
