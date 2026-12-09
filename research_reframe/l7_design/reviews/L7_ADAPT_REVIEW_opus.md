# Review: L7_ADAPT_DESIGN_v0.1 (Opus, independent)

**Reviewer:** Opus 5.5, 2026-12-08.
**Read:** `L7_ADAPT_DESIGN_v0.1.md`, `LIT_ADAPT_NN_v0.1.md`, `L7_NOISE_SYNTHESIS_v0.2.md`. I also spot-checked `common/bench_cpu.py` (the `hold_resid5` construction), `common/report.py` (the label-window purge) and `l7/histx/PREREG_HISTX.md` (EXEC_v2 entry timing: t+1 VWAP5 at 09:31–09:35).
**Scope:** no training run; no other file modified.
**Line references** (`Lnn`) point to `L7_ADAPT_DESIGN_v0.1.md`.

---

## 1. Overall verdict: **Blocking**

The design is not yet a testable pre-registration. Five problems each block it on their own:

1. **The success rule has three OR-ed routes, and one of them is rigged** (L21–24).
   - Route (C) lets a synthetic result count as "success". LightGBM on a fixed 89+D feature set cannot, by construction, see a new G1 series (W4, W5). It is therefore guaranteed to "fail at least one world".
   - (A) ∨ (B) ∨ (C) is a three-way multiplicity, but §5 declares Holm m = 2.
2. **The P2 recovery metric is ill-posed** (L116). It is a first-passage time of a noisy, autocorrelated daily IC to a model-specific baseline.
   - It rewards a model that was bad before the switch.
   - It rewards a model with noisier IC.
   - It is confounded by refit cadence, because ADAPT gets a monthly adapter and LGBM does not.
3. **Several lookahead paths are unaddressed.** These are the label-conditioned universe in the K-slot compressor, the TRA error memory, normalisation stats, and the purge inside the monthly adapter. Details in §2.
4. **"Best ADAPT rung" (L113) is a post-hoc maximum** over at least 4 rungs × R∈{1,4} × warm/cold × {ListNet, IC} loss. It is compared against a seed-null that does not include that selection.
5. **The compute plan is roughly an order of magnitude beyond the available GPU budget** (§6). There is no staged kill criterion, even though the prior evidence is negative: raw-minute Transformer 0.098 vs 0.106, and NNOPT tied the trees.

---

## 2. Leakage and lookahead risks

### R1. K-slot compressor universe (L46)
"All stocks' s_long" must mean **every stock alive and known at t under t-dated eligibility**. It must not mean "every row with a non-null `hold_resid5`".

- The label is `hold_exec5` demeaned per date (`common/bench_cpu.py:113`). It is null or filtered when the stock is suspended, delisted, or entry-blocked by a limit in t+1..t+6.
- If the training dataloader builds the per-day cross-section from labelled rows (the default in every per-day ListNet pipeline), the slot set on day t encodes *which stocks will be tradable over the next 6 days*.
  - That is future information, and it is cross-sectionally informative: suspensions cluster ahead of news, and limit-locks cluster in momentum names.
  - The compressor can learn it through slot statistics such as the count and composition of attended names.
- **Required:**
  - Separate the *context set* (all t-eligible stocks, using t-known `trade_status`, ST and listing age) from the *loss set* (the labelled rows).
  - Add a unit test: shuffle or alter the t+1..t+6 suspension flags and assert m_t is bit-identical.

### R2. Train/infer mismatch in the compressor
If training subsamples stocks per day for memory reasons but inference attends over the full cross-section, m_t is out of distribution at inference.

- Either always use the full context set, with the context encoder in no-grad mode or cached; or subsample identically at inference and average.
- Declare which.

### R3. TRA router "recent prediction errors" (L50; LIT L10)
TRA's router input is a memory of each predictor's realised loss. For a 5-day label entered at t+1 open, the error of a prediction made on day s is known only after the t+6 open.

- The error memory must therefore be lagged by **≥ 6 trading days**. In the walk-forward test period it must use only labels realised by t.
- The Qlib TRA reference implementation carries a `hist_loss` that is filled during training from the same batch's labels. Porting it naively is direct label leakage.
- **Required:** an explicit lag, plus a test that perturbs labels after t and asserts the router weights at t are unchanged.

### R4. Monthly incremental adapter (L82)
Each monthly update between quarterly refits must apply the same label-window purge (`common/report.py:115`). The last ~6 trading days before the update date have unrealised labels.

- DoubleAdapt's public code assumes a 1-day label (`Ref($close,-2)/Ref($close,-1)`) and does not purge for a 5-day label.
- The meta-learned initialisation must also be meta-trained only on tasks whose query sets end before the fold start, minus the purge.

### R5. Causal z-scores (L37)
"Per-series causal z-scores" must be computed with **expanding or rolling statistics dated ≤ t**, not with global or full-panel moments.

- Any `StandardScaler` fitted on the 2011–2024 cache is leakage. It also changes when data ≥ 2025 is appended, which breaks reproducibility.
- Cross-sectional ranks are safe.
- **Required:** a test that the normalised value at t is invariant to appending data after t.

### R6. G1 inputs with publication lags (L32)
- **ETF shares.** Exchange share counts for many ETFs are published T+1 or later, and vendor files are often stamped with the reference date rather than the publication date. Lag by 1 day unless publication timestamps are verified.
- **Cap-weighted index and turnover.** These need PIT float shares. Share-change announcements are back-filled in most vendor tables.
- **SW-L1 PIT industry returns** inherit the NOISE Step 0 audit: back-dated `update_time` revisions, and the 2014-02-21 and 2021-07-30 taxonomy switches (`L7_NOISE_SYNTHESIS_v0.2.md` §0.1). The audit must be a precondition here too.

### R7. G2 "price relative to 250-day range" and "liquidity" (L33)
These contradict "No level features" (L37). They are also where adjusted-price errors bite.

- qfq ratios are internally consistent only if the adjustment factors are PIT, meaning ex-date applied and not announcement-date back-propagated.
- State the adjustment convention and test it.

### R8. Intersection universe
ADAPT needs 250 days of daily history and 5 days of minute history; LGBM does not. P1 is a paired ΔRankIC, so it must be computed on the **exact intersection of (date, symbol)** pairs that both models score. Coverage must be reported.

- Otherwise ADAPT silently drops IPO names with fewer than 250 days of history. That is a segment with distinctive A-share predictability.
- The IC difference would then partly be a universe difference.
- Also declare how G2 handles names with < 250 days: padding plus a mask, or exclusion.

### R9. Minute coverage by year
The NOISE Step 0 minute audit applies. Where minute files are missing, G3 must be masked with the dropout mask token, never zero-filled.

- The coverage rate per year must be reported, otherwise the G3 contribution audit is confounded with data availability.

### R10. Warm-start chain plus validation
L87 uses "the last 12 months of the train window" for validation.

- If that validation is also used for early stopping in fold k, and fold k+1 warm-starts from fold k, the chain is causal; this is fine.
- But if any hyperparameter is chosen once (on fold 1, or on a pooled "pilot") and then frozen, say *which data* the pilot used. L54 says "pre-declared at the pilot", and the pilot data span is unspecified.
- **Required:** the pilot uses only folds whose test period is ≤ 2012, or synthetic data. Nothing from the 2013–2021 test folds.

### R11. Contamination of the "fresh" span
NNOPT (E045, E046, E049) and the raw-minute Transformer were already evaluated on spans the architect has seen. If any of them scored 2013–2021 out-of-sample, then 2013–2021 is no longer fresh *for NN architecture choices*.

- State explicitly which spans the prior NN runs touched.

---

## 3. Statistical validity of P1/P2

### P1 (L113)

**"Best ADAPT rung"** is a max over rungs. On top of that, the design adds R∈{1,4}, warm/cold, the loss choice, and possibly the four arms.

- **Required:** a pre-declared primary configuration (e.g. rung M, R = 1, warm-start, IC loss), *or* per-fold nested selection on the in-window validation only, so that the test-period prediction is one selection-free series.
- The rest of the ladder is descriptive.

**Seed-null.** E059's pass rule used the LGBM seed-null. For an NN, the relevant noise is the NN's own: E049 portfolio LogG sd is 2–3 pp/yr, and IC seed sd is about 0.0007 for a single seed.

- The P95 yardstick must be built from **two disjoint 5-seed ADAPT ensembles**: ADAPT(seeds 1–5) − ADAPT(seeds 6–10), fold-block bootstrapped.
- This doubles the seed count for the primary configuration only. Budget for it (§6).

**LGBM parity.** "LightGBM 89+D, 5-seed" (L22) does not match E059, which ran one seed.

- **Required:** a 5-seed LGBM ensemble, built from bagging/feature-fraction seeds, on the identical fold schedule and the identical (date, symbol) intersection.

**ListNet vs IC loss.** This must be fixed before the real-data run, not "at the pilot", unless the pilot data is declared as in R10.

**MDE.** L135 says it will be estimated from seed dispersion. Fine, but also report the expected gain under prior evidence.

- The prior is negative (−0.008 IC for raw-minute; a tie for NNOPT).
- If MDE80 is greater than about 0.004, P1 is a near-certain non-detection and should not be the headline.

### P2 switch events (L115)

1. **Detection lag dominates.** A sign change of a 60-day trailing factor return occurs on average about 20–40 trading days after the underlying regime change.
   - If recovery is clocked from the *detection* date, both models have usually adapted already (or failed already). The statistic then mostly measures noise.
   - **Fix:** report recovery from the detection date (causal, the primary), *and* from a hindsight-dated change-point as a labelled descriptive. Also use a shorter detector, e.g. a 20-day window with hysteresis, as a sensitivity check.
2. **Hysteresis calibrated on 2011–2012 is underdetermined.** Two years give a handful of 60-day sign changes. A threshold "calibrated" on 3–5 events is arbitrary.
   - **Fix:** fix the threshold a priori in units of the factor's own trailing sd, e.g. |60d cum return| > 0.5 sd of 60-day sums estimated on 2011–2012. Report the event count by year before unblinding any model IC.
3. **Event count and dependence.** Three factors (SMB, UMD-reversal, industry dispersion) with 60-day windows over 9 years give perhaps 10–30 events. Many overlap: SMB and reversal flips co-occur in A-share crashes.
   - A paired bootstrap over events treats them as independent.
   - **Fix:** merge events within 20 trading days into clusters, and bootstrap clusters. Pre-declare the minimum cluster count (e.g. ≥ 12) needed for P2 to be confirmatory; otherwise demote P2 to descriptive.
   - Also define "UMD-reversal" precisely: the formation window, the skip, and EW vs VW.
4. **Refit-cadence confound.** ADAPT gets the monthly adapter plus daily c_t conditioning. LGBM refits quarterly.
   - A recovery advantage is then partly just "updates more often".
   - **Required:** the LGBM comparator in P2 must include **LGBM with a monthly refit**, using the same purge. Without that arm, P2 cannot attribute adaptivity to the architecture.

### P2 recovery metric

**"Days to recover 80% of the pre-switch trailing IC"** is broken in four ways:

- **Model-specific baseline.** A model with a low pre-switch IC has a low bar.
- **Sign and denominator.** If the pre-switch trailing IC is ≤ 0 or near 0, the target is undefined or trivially met. With daily RankIC sd around 0.1 and a mean around 0.1 or below, this happens frequently over 60-day windows in the IC tails.
- **First passage on noise.** Daily RankIC of a 5-day overlapping label is autocorrelated, roughly MA(4). The first-passage time of a noisy series to a threshold is biased toward *shorter* for noisier models.
- **Censoring.** "Never recovers before the next event" is not handled.

**Replace it with fixed-horizon, absolute-level statistics:**

- **Primary:** the post-event IC deficit area, Σ_{h=1..H} IC_{e+h}, with H ∈ {20, 60} pre-declared, computed as ADAPT − LGBM paired per event cluster.
  - This is a mean-IC difference restricted to post-event windows. It is well-defined, has no denominator, has no first passage, and needs no censoring rule.
- **Supporting:** the same statistic in matched *non-event* windows, to show the gain is specific to switches (difference-in-differences). Otherwise "better after switches" may just be "better everywhere", which is already P1.
- **If a time-to-recover is kept:** apply it to a pre-declared smoothed IC (e.g. a 10-day EMA), require 5 consecutive days above threshold, and use Kaplan–Meier with censoring. Keep it descriptive.

### Worst-month IC
Worst-month IC is an extreme order statistic. Over 108 months its sampling sd is large, and a paired bootstrap over months does not preserve its meaning.

- Use the **mean of the worst 10% of months (CVaR-style)**, or the 5th percentile of monthly IC, paired by month and fold-block bootstrapped.

### Holm m = 2
Holm with m = 2 is fine *only once* routes (A), (B) and (C) are collapsed into P1 and P2 and (C) is removed as a success criterion.

---

## 4. Synthetic worlds W1–W6

### General defects

**SNR calibration is missing.** "IC ≥ 70% of the oracle" means nothing unless the planted signal-to-noise matches reality.

- If the oracle IC is 0.5, every arm passes W1 and W2.
- **Required:** calibrate each world so the oracle daily RankIC is in [0.08, 0.15], matching the real top-model scale. Run each world at two SNR levels: real scale and half scale.

**Oracle definitions are missing.**

- For W1 and W2 the oracle is the planted conditional mean. Fine.
- For W3 and W5 the comparison must be to the **Bayes filter oracle**: an HMM or change-point filter that knows the generative family but not the state path. The latency floor set by the SNR is then known.
  - Absolute thresholds ("≤ 20 days", "< 60 days") must be stated *relative to the filter oracle's latency* (e.g. ≤ 2× oracle latency). Otherwise they may be infeasible or trivial.

**Generator scope is unspecified.** The net consumes daily OHLCV, 5-minute bars, 31 industry series, ETF prices and shares, breadth and limit counts.

- LightGBM consumes 89+D features. Some of them may depend on inputs the generator does not produce (fundamentals, CB, flows?).
- **Required:** a declared list of the generated fields. Features that cannot be computed are dropped from the LGBM arm, and that is stated.
- Generating all of this consistently is a sizeable project; see §6.

**Route (C) is rigged** (L24), as noted in §1. LGBM cannot pass W4 or W5 meaningfully because it never sees the series.

- The gate should test ADAPT *against the oracle*, not "beat LGBM".
- The LGBM arm is useful only as a sanity calibration on W1–W3 and W6.

**"No momentum-signed predictions" (W2) is undefined.**

- Operationalise it: the cross-sectional slope of the score on the past 20-day return is negative, with a fold-block t < −2, in every seed.
- Also report that slope in the *null* world; see W0 below.

**W4 "attention mass" is not a faithful attribution.**

- Attention weights are not importance, and the series token can carry information through value vectors with low mass.
- **Use:** the masked-series ΔIC via the dropout mask token, plus an integrated-gradients share. Attention mass is descriptive at most.

**W6 "reliance" is undefined.**

- Define it as the day-level sensitivity: the cross-sectional correlation between the score and the planted signal, per day, correlated over time with the true coupling strength.

**The gate is "pass W1–W4, report W5–W6".** W3 is the only world that tests the design's core claim. Make that explicit: **failing W3 stops the project**.

### Missing worlds (in priority order)

- **W0 Null world** (zero alpha, real-like volatility, cross-correlation and calendar). Required.
  - It calibrates the false-positive rate of the IC pipeline *and of the P2 event/recovery machinery*. Run P2 on W0 with the real-data event detector: the ADAPT − LGBM difference must be ≈ 0.
  - It also catches leakage. Any IC significantly above 0 on W0 means a pipeline leak.
- **W7 Leakage canary.**
  - The null world, with labels censored (suspension/limit) in a way that correlates with t+1..t+6 returns.
  - Pass: IC ≈ 0. This directly tests R1.
- **W8 Cross-stock lead-lag.**
  - A planted industry leader whose day-t residual predicts the followers' t+1..t+5 returns. A size-tier lead-lag is a second variant.
  - This is the only world that exercises the inter-stock pathway through the K-slot compressor. Without it, the compressor's value is untested.
- **W9 Cross-modality interaction.**
  - A minute-bar pattern (e.g. a late-session VWAP deviation) that predicts only when a G1 state is on.
  - This tests fusion and starvation directly. A model that starves G3 or ignores c_t fails it.
  - Also add a minute-only signal world, to check that G3 is not starved when G2 carries nothing.
- **W10 Predictable drift.**
  - The regime is a deterministic function of an observable G1 series, e.g. a lagged breadth threshold.
  - This tests the claimed fix over DoubleAdapt (L83). A latest-data adapter should lag here, and a c_t-conditioned model should not.
- **W11 Universe nonstationarity.**
  - The number of names grows from ~2,300 to ~4,800, plus a BSE-like block appearing mid-sample.
  - This checks that m_t is invariant to the cross-section size and that slot statistics do not become a time proxy.
- **Fat tails and limit truncation.** The planted returns should pass through ±10%/±20% limit clipping. Otherwise the generator is easier than A-shares.

### Replication
"5 panels × 5 seeds" (L96): the pass rules must state *how many* of the 25 runs must pass, e.g. the median over panels passes and ≥ 4/5 panels pass. Otherwise a single lucky panel decides.

---

## 5. Architecture risks

### Modality starvation
Group dropout (p = 0.15) plus 0.1-weighted per-group auxiliary losses is weak.

- The auxiliary heads ensure each *encoder* learns something. They do not prevent G4 from ignoring an encoder.
- G2 (daily) will dominate: it is lower-noise and closest to what LGBM exploits.
- The masked-ΔIC audit with zero inputs is out of distribution unless masking uses a learned mask token that was also seen in training dropout.

**Cheap, better options:**
- **Staged training (uni-modal pretrain, then fuse).** Train each encoder alone on `hold_resid5`. Then train G4 with the encoders at 0.1× learning rate for the first epochs. This is the most reliable remedy in the multimodal literature (the uni-modal feature learning results after OGM-GE), and it costs about one extra short run per encoder.
  - It also gives the per-group stand-alone ICs for free.
- **OGM-GE-style gradient modulation** by per-group contribution ratio. It costs little but adds a hyperparameter.
- **Residual stacking:** G4 predicts the residual of the G2-only head. This guarantees G1 and G3 are only credited for incremental IC.

**Required regardless:**
- Report the stand-alone IC of each group, and the *incremental* IC of G3 and G1 over G2.
- If G3's incremental IC is below the seed band, the minute pipeline is dropped from the ladder. This is the biggest compute item.

### Router collapse (TRA, R = 4)
- **Wrong timescale for balancing.** A per-batch load-balance penalty (one batch = one day) forces within-day mixing. That fights exactly the regime specialisation intended, where the correct behaviour is one expert for weeks.
  - Balance over a long horizon (e.g. a 250-day rolling marginal), or use TRA's own OT assignment without an additional balance loss.
- **Day-level routing, not stock-level.** Routing on c_t (day-constant) gives about 2,500 training days to learn R experts.
  - This is effectively 2,500 samples. Overfit risk is extreme, the E015/E025 cross-day overfitting history applies, and the NOISE synthesis excluded day-constant levels for exactly this reason.
  - **Required:** report routing entropy *and* the fraction of days routed per expert per year. A collapse test: if one expert gets > 80% of days in more than half the folds, R = 4 is declared equivalent to R = 1.
- **The R3 leakage** above applies to the router inputs.

### K-slot compressor
- **Effective sample size.** m_t and c_t are day-level. Over 2011–2021 there are about 2,700 days.
  - A K = 64, d = 512 slot bank plus a 4-layer memory Transformer over 60 days (XL) has millions of parameters conditioned on 2,700 effective samples.
  - c_t enters only through FiLM interactions, because the loss is cross-sectional. That is correct, but FiLM gains can still memorise per-period interactions.
  - **Required:** day-level dropout on c_t (drop the entire c_t for a day, replaced by a learned null); a cap K·d ≤ 1024 for the memory path regardless of rung; and the descriptive §6 slot-interpretability audit made *mandatory* before any P1 claim.
- **Slot collapse.** The slots tend to converge to a few redundant directions (e.g. market mean, breadth).
  - Add slot diversity, either an orthogonality penalty or slot-attention competition (softmax over slots, not over inputs), and report the effective rank of m_t.
- **Compute coupling.** c_t needs m_{t−59..t}, and each m needs s_long for all ~4,800 stocks.
  - End-to-end, that is 60× the stock encoder per training day.
  - Realistically, m is computed with a stop-gradient from a cached, lagged-epoch encoder, so it is stale. Declare this. It changes what is being learned, and it means the compressor is not trained jointly with G2 as the diagram implies.
- **Leakage** per R1 and R2.

### Warm-start drift
- **Loss of plasticity** under long fine-tuning chains is documented (Dohare et al., Nature 2024). After 36 sequential folds, a warm-started net may be unable to fit new regimes, which is the opposite of the goal.
  - **Mitigations:** shrink-and-perturb at each fold start (Ash & Adams 2020); a pre-declared replay ratio; and a cold restart every 4 folds (yearly).
- **Path dependence.** Seeds become 5 *chains*, not 5 independent per-fold draws. The fold-block bootstrap still works, but the seed-null must also be chains.
- **"Warm vs cold on a subset of folds" (L79).** A chain cannot be evaluated on a subset without running the full chain. Pre-declare the subset as the cold arm only, e.g. one fold per year (9 folds) cold versus the same 9 folds from the warm chain.
  - Pre-declare the equivalence margin, e.g. |ΔIC| < seed band. Otherwise "equivalent or better" is unfalsifiable.
- **Normalisation drift.** Causal z-score stats and embedding tables (the learned series embedding for new sources) shift between folds. A new I076 series added mid-chain has an untrained embedding. Specify its initialisation and its warm-up learning rate.

### Validation design
L87 holds out the last 12 months of each expanding window for validation.

- If the final model is not refit on those 12 months, every prediction is at least 12 months stale. That alone costs the ~4%/yr decay measured in E057, and it defeats the adaptivity goal.
- **Required:** pick the epoch count on the validation set, then refit on the full window with the purge, or shorten validation to 3 months.
- LGBM in E059: confirm the same convention, so the comparison is parity.

---

## 6. Compute realism and what to cut first

### Rough cost
Assume rung M, a full cross-section of ~4,000 names, and about 2,500 training days per late fold. These are inference estimates, not measurements.

- **G3 dominates:** 5 × 48 = 240 tokens per stock per day, so about 1M tokens per day and about 2.4B tokens per epoch, before any memory path.
- On a T4 or L4 class GPU that is about 1–3 GPU-h per epoch. With 8–15 epochs, one cold fit is about 10–40 GPU-h.
- **The plan:**

| Item | Count |
|---|---|
| Ladder | 36 folds × 4 rungs × 5 seeds = 720 fits |
| Arms | 4 × 36 × 5 = 720 fits |
| Seed-null | +180 |
| LGBM monthly-refit arm | — |
| Synthetic gate | 25 panel-seeds × ~6 arms × 6+ worlds |
| DoubleAdapt bi-level meta-training | on top |

- That is **10⁴–10⁵ GPU-h**. Two Colab Pro accounts plus Kaggle deliver maybe 10²–10³ GPU-h per month.
- **Required:** a profile gate that emits measured GPU-h per fold for each rung *before* the prereg freeze, and a budget table in PREREG_ADAPT.

### Cut order (first cut = biggest saving with the least scientific loss)

1. **Staged kill gates before any ladder.**
   - **Stage A:** G2-only (Alpha360-style raw daily), rung S, 9 folds (one per year), 3 seeds.
   - If the G2-only IC is < LGBM − 0.010, stop. That would be consistent with the prior raw-Transformer loss.
   - Stage A costs about 1% of the plan.
2. **Compress G3.** Pre-aggregate to 15- or 30-minute bars (16 or 8 per day), or pretrain the G3 encoder once and cache its per-stock-day embeddings, refreshed yearly.
   - Enter G3 into the ladder only if its incremental IC over G2 in Stage A+ exceeds the seed band.
3. **Drop XL outright, and run L only if M − S > the seed band.**
   - The ladder becomes S and M at 9 folds; only the primary configuration runs all 36 folds.
4. **Collapse the four published arms into ablations of one codebase:**
   - MASTER = c_t FiLM on, R = 1;
   - TRA = R = 4;
   - CMLF = G2 + G3 gate without G1.
   - Drop DoubleAdapt bi-level meta-learning. Replace it with "LGBM and ADAPT with a plain monthly warm fine-tune", which is the fair cadence control from §3 anyway.
   - DoubleAdapt can return later, only if the plain monthly fine-tune shows a P2 gain.
5. **Seeds:**
   - 3 seeds for descriptive rungs and arms;
   - 10 seeds (two disjoint ensembles of 5) only for the single primary configuration.
6. **Refit cadence:** yearly refit for descriptive arms. E057's ~4%/yr frozen decay implies quarterly vs yearly costs about 2% of IC on average, below most arms' resolution. Quarterly refit only for the primary configuration and LGBM.
7. **Synthetic gate:**
   - Implement worlds as *feature-space* generators for the daily path first (W0–W3, W8, W10).
   - Generate 5-minute bars only for W9.
   - Run S only, not S and M, plus LGBM on W0–W3.

---

## 7. Required changes

1. Replace the (A)/(B)/(C) OR rule with exactly two confirmatory primaries, P1 and P2 (Holm m = 2). Delete route (C) as a success criterion; the synthetic gate is a go/no-go precondition only.
2. Pre-declare a single primary ADAPT configuration (rung, R, warm or cold, loss, epoch rule), or per-fold nested selection on in-window validation. The ladder and arms are descriptive.
3. Seed-null from two disjoint 5-seed ADAPT ensembles (chains, if warm-start), fold-block bootstrapped. LGBM is a 5-seed ensemble on the identical (date, symbol) intersection, with coverage reported.
4. Separate the context set from the loss set for the K-slot compressor and G1 breadth/dispersion inputs, using t-known eligibility only. Add a test: perturbing post-t suspension/limit/delist flags leaves m_t and c_t bit-identical (R1, R2).
5. Lag the TRA error memory by ≥ 6 trading days, with a label-perturbation test (R3). Apply the label-window purge to every monthly adapter update and to the meta-training tasks (R4).
6. Causal normalisation with t-dated statistics, plus an append-invariance test (R5). Lag ETF shares, float shares and industry PIT data per a written publication-lag table, and inherit NOISE Step 0 (R6).
7. Rewrite P2:
   - events from a pre-declared rule with an sd-scaled hysteresis, clustered within 20 days;
   - a minimum cluster count for confirmatory status;
   - the metric is the fixed-horizon post-event IC sum (H = 20, 60), ADAPT − comparator, bootstrapped over clusters;
   - a non-event matched-window control;
   - worst-month replaced by worst-decile-month mean.
8. Add an **LGBM monthly-refit** comparator (same purge) for P2, so adaptivity is not just cadence.
9. Synthetic gate:
   - SNR-calibrated oracle IC in [0.08, 0.15];
   - Bayes-filter oracle latency for W3 and W5, with relative thresholds;
   - add W0 null (including P2 machinery on null), W7 leakage canary, W8 lead-lag, W9 cross-modality interaction, W10 predictable drift;
   - a pass rule across panels (≥ 4/5 panels and the median);
   - **failing W0, W3 or W7 stops the project.**
10. Staged kill criterion (G2-only Stage A on 9 folds) before any full ladder. Pre-declare the stop threshold.
11. Validation: refit on the full window after choosing the epoch count, or a 3-month validation; parity with the LGBM convention.
12. Warm-start: shrink-and-perturb, a declared replay ratio, a yearly cold restart, a pre-declared warm-vs-cold equivalence margin and fold subset.
13. c_t regularisation: day-level c_t dropout, a cap on memory-path capacity, a slot diversity term, and an effective-rank report. The router collapse rule is as in §5.
14. Starvation: staged uni-modal pretraining, then fusion; masking by a learned mask token; per-group stand-alone and incremental IC reported; drop G3 if its incremental IC is below the seed band.
15. A budget table with measured GPU-h per fold for each rung, from the profile gate, in PREREG_ADAPT. The ladder is cut per §6 *before* the freeze.
16. Resolve the "no level features" contradiction (L33 vs L37) and state the price-adjustment convention. Declare the handling of names with fewer than 250 days of history.
17. State which spans earlier NN studies (NNOPT, raw-minute Transformer) evaluated, and whether 2013–2021 is still fresh for NN architecture choices.

### Optional suggestions
- Add a **LGBM + ADAPT-embedding** arm: LGBM on 89+D plus a PCA of s_long or s_short.
  - Given the prior "NN ≈ trees", the most plausible deployable value is as a feature generator. It is cheap once embeddings are cached.
- Report the P1 ΔIC by size tier and by ex-BSE. The Leippold–Wang–Zhou microcap effect suggests any raw-input gain concentrates in small names.
- For the variance head, test calibration first (a PIT histogram of standardised residuals per fold) before the §6 portfolio split. E043 failed at exactly this step for quantile widths.
- Consider a pure in-context alternative to weight adaptation: c_t memory with *no* monthly weight updates. If c_t works, the adapter is redundant, and that comparison is cheap within the ablation set.
- Use CB data as the transfer lens for robustness of any surviving design, rather than as an extra input group, per project practice.
- Freeze the synthetic generator code (sha256) before running any arm on it, the same as the prereg.

---

## 8. Answers to the reviewer questions

### Q1. Is isolation + group dropout + auxiliary losses enough against starvation?
No.

- The auxiliary losses train the encoders but do not force G4 to use them.
- Dropout at p = 0.15 is mild.
- Zero-mask audits are out of distribution.

The cheapest stronger fix is **staged uni-modal pretraining, then fusion** with a reduced encoder learning rate, optionally with residual stacking on top of the G2-only head. Also add W9 (cross-modality interaction) and a minute-only-signal world as direct starvation tests, and the drop-G3 rule.

### Q2. Is the switch-event definition sound and free of hindsight? Is the recovery metric well-posed?
The event dates are causal if the rule and threshold are frozen first. But:

- the 60-day sign-change detector lags true changes by weeks;
- the 2011–2012 calibration rests on too few events;
- events from the three factors overlap and need clustering.

The recovery metric is **not** well-posed. It has a model-specific baseline, an undefined or negative denominator, first-passage bias toward noisier models, and no censoring rule. Replace it with the fixed-horizon post-event IC sum, paired by cluster, with a non-event control, and add the LGBM monthly-refit comparator.

### Q3. Are W1–W6 sufficient, and are the thresholds sensible? What is missing?
Not sufficient.

- The thresholds are uncalibrated: there is no SNR target, and the W3 and W5 latencies have no Bayes-filter reference.
- Route (C) is rigged.

Missing, in priority order:
- W0 null world, including the P2 machinery;
- W7 label-censoring leakage canary;
- W8 cross-stock lead-lag (yes, needed: it is the only test of the compressor's inter-stock path);
- W9 cross-modality interaction plus a minute-only world;
- W10 predictable drift;
- W11 universe-size nonstationarity;
- limit-clipped fat tails in all worlds.

Add a pass rule across panels.

### Q4. Is quarterly refit plus a monthly incremental adapter the right cadence, given E057?
At ~4%/yr frozen decay, the *average* gain of monthly over quarterly is about 0.7% of IC, around 0.0007 at IC 0.1. That is below any plausible MDE.

- The monthly adapter can only matter around switches, which is a P2 question.
- So: quarterly refit for the primary; a **plain monthly warm fine-tune** (not bi-level DoubleAdapt) as an arm, matched by an LGBM monthly-refit arm.
- Keep the meta-learned adapter only if the plain monthly arm shows a P2 gain.
- Also test the zero-weight-update alternative, where c_t alone does in-context adaptation. That is the cleaner embodiment of the "video mode" idea.

### Q5. Compute: where would you cut first?
See §6. In order:

1. a G2-only Stage A kill gate on 9 folds;
2. compress or cache G3;
3. drop XL, and run L conditionally;
4. collapse the four arms into ablations of one codebase, and drop bi-level DoubleAdapt;
5. 3 seeds for descriptive runs, 10 for the primary only;
6. yearly refit for descriptive arms;
7. a feature-space synthetic generator, with the S rung only.

Require a measured GPU-h budget table before the freeze.

### Q6. Leakage risk in the K-slot compressor (suspended/limit names, the BSE)?
Yes, and it is the most serious leakage risk in the design.

- **Label-conditioned universe.** If the per-day context set is "rows with a label", it encodes future suspension, limit-lock and delisting (R1).
- **Train/infer set mismatch** under subsampling (R2).
- **Suspended names.** Their forward-filled OHLCV enters as zero-return tokens and distorts slot statistics. Mask them using the t-known trade status.
- **Limit-up at the t close** is known at t and is fine as an input. But it must not be excluded from the context set on the basis of t+1 entry-blocking.
- **BSE.** BSE and its NEEQ-select predecessor names are almost absent before 2021-11. They then add a distinct block with ±30% limits.
  - Cross-section size and composition become a time proxy inside m_t; W11 tests this.
  - Run a sensitivity with BSE excluded from the *context* set (not just the evaluation lens).
  - Report slot statistics before and after 2021-11 in the 2022–2024 check.

Tests required: the flag-perturbation invariance (change 7.4) and the W7 canary.
