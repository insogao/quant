# L7 Design v0.1: Timing, Cross-Sectional Co-movement, Pattern Regime (architect, 2026-12-03, written before any results)

Ideas log: `D:\quant\ideas\ideas.csv`, items I012, I013, I014, I019 (all user ideas).

## Why
- R0: C1_POS makes +25% net per year over 2022–2024, but 2022 is −4.2% and 2023 is +0.1%. Max drawdown is −37%, and the strategy is always 100% invested.
- Every feature-only extension failed (VOLPOS, ACC, LIT_LONG, images).
- The user's diagnosis: what's missing is (a) market timing, (b) the model sensing how stocks move together, and (c) knowing **which patterns are working right now**.

## Module T — Exposure / timing layer (I013, I014; CPU)
- **Data:** `research_reframe/data/market_daily_2011_2024.parquet` (being built). It has market and SW-L1 industry daily series: EW/amount-weighted return, breadth, limit-up/down counts, new highs/lows, amount, dispersion.
- **Target:** exposure e_t ∈ [0,1] applied to the C1_POS portfolio, entered at the T+1 open.
- **Model:** forecast the next-5-day market return μ̂ and volatility σ̂. Set e_t = clip(μ̂ / (γ·σ̂²), 0, 1). γ is fixed in advance so that average exposure is about 0.7 in training.
- **Pre-declared literature baselines:**
  - (B0) always 100%;
  - (B1) volatility-managed (Moreira & Muir 2017);
  - (B2) 200-day MA trend rule (Faber 2007);
  - (B3) time-series momentum 12-1 (Moskowitz, Ooi & Pedersen 2012).
- **Learned model:** regularised linear + small GBM (depth ≤3), trained walk-forward by year on 2011+ market data only.
  - Independent samples are few (~one per week), so capacity stays tiny.
  - Every variant counts toward the trial tally.
- **Evaluation:** walk-forward on 2016–2024 for the market-only version (index-level P&L). The headline is the full system on 2022–2024: C1_POS × e_t, net of costs incl. the exposure-change cost.
  - Metrics: net return, max drawdown, Sharpe, average exposure.
  - Primary test: Sharpe and MDD of learned-T vs the B1 baseline (paired block bootstrap, block = 20 days).
- **I014 (crash-resistant crowded sectors), descriptive first:** in weeks where the market is down more than 1σ, does trailing industry relative strength (20/60-day) or a crowding proxy (industry amount share z-score) predict the industry's relative return over the next week?
  - If yes, T gets an industry-level variant: cut exposure per industry, not uniformly.
- **Selection-model inputs:** C1_POS prediction dispersion and trailing realised IC exist only for 2022–2024 out-of-sample, so they are a separate **descriptive** arm.

## Module X — Cross-sectional joint model (I012; GPU)
- Revive the never-run L5 design `l5_design/L5_ROUND1_SYNTHESIS.md`:
  - G0: per-stock MLP;
  - G1: + DeepSets context (market / size group / industry);
  - G2: + ISAB attention (m=128), in which stocks of the same day see each other.
- Inputs are the C1_POS 89 features, cross-sectionally standardised, plus a PIT industry embedding.
- Keep that design's positive control: a planted interaction effect must be detected by G2−G0, otherwise the pipeline fails.
- **Primary (Holm m=2):** cross-fitted stack(G2, C1_POS) − C1_POS, on `ex_open_limit` and `all`, HAC6, TOST 0.004. G2−G1 is reported as the "real interaction vs pooled context" check.
- **I014 check (descriptive):** ΔIC on market-down days (EW return < −1σ).
- Profile first (GPU utilisation gate); 5 seeds.

## Module P — Pattern regime / "which patterns work now" (I019; CPU)
- The user's example: sector up 2–3 days → shrinking-volume down day → next-day engulfing reversal; buy the expectation, sell on the reality.
- **Pattern set** (fixed in advance, ≤6, each causal on stock daily data):
  - P1 run-up then shrink-volume pullback (up ≥2 of the last 3 days, today down, amount below its 5-day mean);
  - P2 short-term reversal (5-day loser);
  - P3 breakout to a 60-day high;
  - P4 limit-up previous day;
  - P5 gap-down open recovered by the close;
  - P6 industry leader (top-5% 5-day return within its industry).
- **Pattern momentum feature:** for pattern k at day t, the mean forward residual return of stocks that triggered k, at the market level and the SW-L1 industry level, over trailing windows of 20 and 60 days. **Only outcomes fully realised before t (i.e. triggers at ≤ t−6 for the H5 label) are used.**
- Literature: factor momentum (Ehsani & Linnainmaa 2022; Gupta & Kelly 2019); industry momentum (Moskowitz & Grinblatt 1999).
- **Step 1 (descriptive):** autocorrelation of each pattern's realised payoff across non-overlapping weeks, 2011–2024 (daily data). If payoffs are not persistent, stop.
- **Step 2 (test):** the feature set PATMOM = trigger flags × trailing pattern payoff (market and industry). Primary C1_POS + PATMOM − C1_POS, Holm m=2, same protocol as A0.
- **Model support today:** LightGBM can learn a pattern's **average** payoff from its inputs. It cannot know which patterns are paying **now**, because it is trained on pooled history with static weights. PATMOM supplies exactly that conditioning.

## Order & resources
1. Data build (running).
2. P step 1 + I014 descriptive, CPU.
3. T, CPU.
4. X, GPU, after profiling, in parallel with 3.
5. Cost-aware trading (I016) after T.

## Constraints
- Stock test years 2025-01..2026-09 untouched (one pre-registered final check only).
- Sealed ≥2026-10-01.
- All fits are logged to attempts.jsonl, and the ideas/experiments CSVs are updated.

## Questions for reviewers
1. Is the T evaluation statistically meaningful given ~9 years of market history? What is the minimum sound design?
2. Is the PATMOM label-overlap embargo correct (H5 label; trigger at ≤ t−6)?
3. Is G2 vs G1 still confounded by the cross-sectional normalisation issue raised in L5_REVIEW_gemini F3?
4. Is anything here a re-run of an already rejected idea?
