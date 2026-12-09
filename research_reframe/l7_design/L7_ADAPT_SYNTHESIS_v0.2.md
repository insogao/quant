# L7 ADAPT v0.2 synthesis (I042 + I073 + I076). Supersedes v0.1

**Author:** architect, 2026-12-08. Written before any result.

**Reviews:** both Blocking, and both adopted. They converge on five points:
- the success OR-rule is a loophole;
- P2 is ill-posed;
- concrete leakage paths;
- post-selection of the "best rung";
- the compute is infeasible.

Review files: `reviews/L7_ADAPT_REVIEW_opus.md` and `reviews/L7_ADAPT_REVIEW_gemini.md`.

**What changes.** The study becomes **staged with kill gates**. Synthetic-gate results and Stage A are reported to the architect before anything larger runs.

**Span freshness (Opus #17).** The NNOPT NN configurations were chosen on 2022–2024. The only prior NN evaluation on 2013–2021 is N2 hist predictions, used as a fixed comparator. No NN architecture choice has been made on 2013–2021, so it remains fresh for this study.

## 0. Success criteria

**Synthetic gate (§4):** go/no-go precondition only. Never a success route.

**Two confirmatory primaries on 2013–2021, Holm m = 2.** Each is one statistic for one **pre-declared** configuration.

**P1: average skill**
- Statistic: daily ΔRankIC (ADAPT primary minus LGBM 89+D), each side a 5-seed ensemble, on the **identical (date, symbol) intersection**. Coverage is reported.
- Inference: fold-block bootstrap with B = 5000.
- Seed-null: two **disjoint** 5-seed ADAPT ensembles. Their ΔIC 95th percentile is the noise bar.
- Pass rules, as in E059: p < 0.05; beat the seed-null P95; ex-2015 same sign; ≥ 6/9 years positive; 2022–2024 no-reversal in three lenses.

**P2: adaptivity, redesigned (§5)**
- Statistic: the fixed-horizon post-event IC sum, ADAPT minus the **LGBM monthly-refit** comparator (same cadence and purge). This means adaptivity is not just refit frequency.
- 2022–2024 no-reversal is required as well.

**Primary ADAPT configuration, frozen now**
- Rung M; router off (R = 1).
- Cold quarterly refit plus a purged monthly fine-tune.
- ListNet loss; fixed hyperparameters (§3).

**Everything else is descriptive (Romano–Wolf):** the other rungs, warm-start, TRA, DoubleAdapt and the variance head.

## 1. Data contract: Step 0 audit, zero labels, blocking → `STEP0_AUDIT.md`

1. **Publication-lag table** for every G1 input:
   - ETF shares: T+1;
   - float shares;
   - SW-L1 PIT, inheriting NOISE Step 0 (taxonomy 2014-02-21 / 2021-07-30; industry tokens = the set present at t, with a learned industry-code embedding; no fixed "31").
2. **Causal normalisation.**
   - Every z-score and rank uses statistics dated ≤ t.
   - Test: appending future rows leaves past inputs bit-identical.
3. **Context set vs loss set.**
   - The compressor and the breadth/dispersion inputs use only **t-known** eligibility: listed, not suspended at t, valid close at t.
   - The label set never feeds an input.
   - Test: perturbing post-t suspension/limit/delist flags and labels leaves m_t and c_t bit-identical.
   - ex-BSE is a separate re-run, not a mask.
4. **Minute bars.**
   - 09:35–14:55 = **47** five-minute bars: 24 in the morning, 23 in the afternoon.
   - Adjust prices across days with the adj factor.
   - Mask the 2016-01-04/07 circuit-breaker days.
   - Zero-volume flat fills are flagged, not treated as real bars.
5. **Short history.** Names with fewer than 250 days of history use a learned mask token for missing positions and stay in the intersection.
6. **Price convention.** Inputs are adjusted log returns and ranks only. "Price relative to 250-day range" is a rank in [0, 1], not a level. This resolves the v0.1 contradiction.

## 2. Architecture (v0.2)

- **G2:** a patch-Transformer over 250 days (weekly patches, 50 tokens) → s_long.
- **G3:** a **hierarchical** encoder. 47 bars → 4 session patches/day (open, mid-morning, afternoon, close) → 5-day sequence (20 tokens) → s_short.
- **G1 market compressor:**
  - K query slots cross-attend over the t-known context set's s_long, using **mean-pooled attention normalisation** so the softmax doesn't drift as N grows from 2.3k to 5.4k.
  - Plus macro tokens → m_t.
- **G1 memory:**
  - A Transformer over m_{t−59..t}, where **past m's are cached and stop-gradient** (computed by the same frozen-per-epoch compressor). Only day t backpropagates. This removes the BPTT blowup.
  - Regularised: day-level c_t dropout (0.2), d_c ≤ 32, a slot-diversity penalty, and an effective-rank report.
- **G4 fusion:**
  - FiLM gating of [s_long, s_short] by c_t → μ (ranking head).
  - A variance head on a **stop-gradient** trunk with its own NLL, so it cannot fight the ranking loss.
- **Starvation control**, following Opus #14 / Gemini:
  1. Staged uni-modal pretraining: G2-only, then G3-only, then fusion.
  2. Group masking with a learned mask token; p = 0.25. At least one stock-varying group is always kept.
  3. A report of each group's stand-alone and incremental IC. **Drop G3 if its incremental IC is below the seed band.**
- **Removed:** the per-group auxiliary loss on G1. It is day-constant, so a cross-sectional loss gives it zero signal.
- **Router (descriptive arm only):**
  - Inputs are c_t plus TRA error memory **lagged ≥ 6 trading days**.
  - A window-level (60-day) entropy regulariser instead of per-batch balancing.

## 3. Training protocol

- **Hyperparameters:** tuned **once** on 2011–2012 plus the synthetic worlds, then frozen. No per-fold HPO.
- **Each fold** trains on 100% of the purged window, with a fixed epoch count chosen in the tuning stage, cosine LR and EMA weights. This removes the 12-month validation staleness.
- **Monthly fine-tune** (part of the primary):
  - a fixed small number of steps on the most recent purged months;
  - optimiser state reset;
  - label-window purge applied: label_end < t_m.
- **Warm-start arm (descriptive):**
  - shrink-and-perturb at each fold start;
  - replay ratio declared at 50% recent / 50% uniform;
  - a yearly cold restart.
  - Equivalence to cold is assessed on 9 pre-declared folds with a margin of ±0.002 IC.
- **Seeds:** 5 per ensemble, plus a second disjoint 5-seed ensemble for the seed-null.

## 4. Synthetic gate (Stage 0)

**Generator.** Extend `nullmarket` with:
- synthetic 5-minute bars consistent with the daily bars;
- an industry structure;
- macro/ETF-like series;
- suspensions, limits and a board entry.

The generator code is frozen with sha256 before any arm runs. Planted signal strength is **SNR-calibrated so that the oracle IC is in [0.08, 0.15]**. Each world uses **5 independently generated panels**.

| World | Planted structure | Rule |
|---|---|---|
| W0 Null | None | Every arm has \|IC\| < 2·SE, and the P2 machinery yields no significant effect. **Failing it stops the project.** |
| W1 Momentum | 20-day continuation | IC ≥ 70% of oracle |
| W2 Reversal | 5-day reversal (Nagel check) | IC ≥ 70% of oracle; no momentum-signed predictions |
| W3 Regime switch | Markov momentum↔reversal | Post-switch IC sum within 1.5× the Bayes-filter oracle's lag. **Failing it stops the project.** |
| W4 Noise series | An extra G1 noise series | ΔIC within the seed band. Judged by ablation, not attention mass. |
| W5 Switch-on series | A series that becomes predictive mid-panel | Latency ≤ 2× the Bayes-filter oracle |
| W6 Varying strength | Sinusoidal coupling | Reliance–truth correlation > 0.5 |
| W7 Leakage canary | A feature that equals the future label only via the label/eligibility set | IC ≈ 0. **Failing it stops the project.** |
| W8 Lead-lag | Industry leaders predict laggards | IC ≥ 50% of oracle (tests the compressor) |
| W9 Intraday-only | Signal only in G3 | IC ≥ 50% of oracle (tests G3 against starvation) |
| W10 Predictable drift | Seasonal/periodic regime | Reported (the DoubleAdapt limitation) |
| W11 Shock | A 40% suspension wave plus a new ±30% board mid-panel | No leakage; IC on unaffected names is held |

**Pass rule:** ≥ 4/5 panels **and** the median.

**Comparators**, per Gemini's fairness point:
- LGBM on 89+D computed on synthetic data;
- an **LGBM-plus arm** fed hand-built rolling features of the extra G1 series. W4–W6 then compare like with like.

**→ Architect review stop.**

## 5. P2 definition, pre-declared

**Event series** (causal, computed on 2011–2024):
- the 60-day SMB return;
- the 5-day reversal-factor return;
- the 20-day **change** in industry dispersion. This replaces raw dispersion, which never changes sign.

**Event rule**
- An event fires when a series's 20-day mean crosses zero with hysteresis of ±0.5 sd, where sd is from its 2011–2012 distribution.
- Events within 20 days of each other are clustered.
- **Confirmatory only if there are ≥ 12 clusters in 2013–2021.** Otherwise P2 is reported descriptively and Holm drops to m = 1.

**Statistic**
- For each cluster: the sum of daily IC over days [+1, +20] after the event, ADAPT minus LGBM-monthly.
- Mean over clusters, with a cluster bootstrap; one-sided p.
- H = 60 is descriptive.

**Control**
- The same statistic on matched non-event windows: same months-of-year, random starts, B = 1000.
- The event effect must exceed the non-event effect at p < 0.10.

**Tail metric (descriptive):** the mean IC of the worst decile of months.

## 6. Stages and kill gates (compute)

| Stage | What runs | Kill rule (pre-declared) |
|---|---|---|
| 0 | Synthetic gate, rungs S and M, 3 seeds, plus comparators | W0, W3 or W7 fails → stop |
| A | **G2-only**, rung M, 3 seeds, 9 strided folds (one per year 2013–2021) vs LGBM 89+D on the same folds | ΔIC < −0.010, or below −2× the seed band → stop and report. NN ≈ trees on raw daily data ends the line. |
| B | Add G3 (staged), then G1 plus memory, on the same 9 folds | Keep a group only if incremental IC > seed band |
| C | Primary config on all 36 folds plus 2022–2024, 2 × 5 seeds, LGBM monthly-refit comparator | Holm on P1/P2 |
| D | Descriptive arms (S/L rungs, warm-start, TRA, DoubleAdapt, variance head, **LGBM + ADAPT-embedding**) | Romano–Wolf |

**Additional rules**
- The XL rung is dropped. L runs only if M > S by more than the seed band in Stage C.
- **Budget table:** measured GPU-hours per fold and VRAM peak from the profile gate go into PREREG_ADAPT before the freeze. A hard cap, with the thinning order: arms → seeds → folds.

**Real-data negative controls**, as in NOISE/NNOPT, in Stage C:
- **wrong-day swap:** inputs from t−20 paired with labels at t;
- **within-day shuffle of G1:** permute G1 tokens across days. The expected ΔIC is about 0.

## 7. Secondary

- The E061 book (M = 30, q = 30%, 300k LOT, user fee): ADAPT, LGBM, and their average. Turnover and cost drag are reported.
- Size-tier and ex-BSE breakdown of P1.
- **Variance head:** first a calibration check (a PIT histogram per fold). Only if it is calibrated, the top-decile split by variance.
- Interpretability through subspace R²/CCA of the m_t slots against known series, per fold and seed. Not slot-by-slot.

## 8. Infrastructure

- **Mirror:** add opt-in `_mirror_recent` (2025-01..2026-09) and `_mirror_sealed` (≥ 2026-10) trees, under the user decision of 2026-12-08 that all data may go on Drive. Access requires an explicit flag plus the gatekeeper. The default tree stays ≤ 2024. Not needed until the final exam.
- **Caches:** raw-input caches as memmap. G3 is pre-patched to session level, which avoids storing the 47-bar tensors in training.

## 9. Order

1. Step 0 audit.
2. Caches and the generator, with tests: causality, append-invariance, eligibility perturbation, independent panels.
3. Shared encoder codebase plus comparators; profile gate.
4. **Stage 0 → architect review.**
5. Stage A → architect review.
6. Freeze PREREG_ADAPT (sha256) with the budget table.
7. Stage B → C → D, on Colab GPU via the executor.
