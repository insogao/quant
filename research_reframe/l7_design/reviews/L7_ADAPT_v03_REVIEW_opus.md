# Review: L7 ADAPT v0.3 (Opus 5.5, independent), 2026-12-09

**Verdict: Approve with changes.** The diagnosis-to-change mapping is sound, but three of the four changes, as written, have a mechanical defect that would make them fail or pass for the wrong reason. Items 1–3 must be fixed before any code is written. The rest can be fixed while implementing.

Files read: v0.3, `REPORT_STAGE0_DIAG.md`, v0.2 synthesis, `adapt/model.py`, `diag/diag_train.py`, `gate_v2.py` and `nullmarket/adapt_worlds.py`. Relevant facts from the code: N = 96, 12 industries, 185 training days, W3 dwell time of 35–65 days, so about 3–4 regime episodes per training window. `g1_ind` is the EW return over the context set. Labels run from the open at t+1 to the open at t+6.

## Does each change address its failure?

- **C1 → F1: yes, but not for the reason stated.** FiLM could already flip the sign: a γ of −2 inverts a feature. The real obstacles were:
  - c_t dropout (0.2 replaced by `c_null`);
  - near-zero init of the FiLM output (std 0.02) feeding a LayerNorm/GELU trunk;
  - only about 3 regime episodes per fit.

  C1 removes the first two. It is still a product model initialised small, so it starts at the saddle at the origin, where the gradient on a is proportional to b and vice versa (Saxe, McClelland & Ganguli 2014). With 6 epochs and weight decay, "ignore c̃" is still an attractor. See required change 3.
- **C4 → F2: yes.** D1 shows label-driven refreshes cannot get below the purge plus half the window (about 15 days). C1 does not fix F2 on its own; only making the in-context route primary does.
- **C2 → F3: right idea, broken as specified.** Rank-gauss is piecewise constant, so ∂rank/∂(filter output) = 0 almost everywhere, and **the learned filters receive no gradient**. They would stay at their box/EMA initialisation. That may still help, since the initialisation is already the right basis, but then "nothing is hand-specified" is false. Also, the declared kernel lengths of 5 and 20 match the planted windows in W1/W2, which is mild design-to-generator.
- **C3 → F4: not testable as designed.** The raw-context skip puts the per-industry EW returns into c̃, so W8 can be solved without the compressor and U3 does not isolate C3. More importantly, **R = 8 < 12 industries.** The lead-lag map "my industry's day-t return → me" is a 12×12 diagonal, which has rank 12. A rank-8 bilinear head cannot represent it. On real data there are 31 SW-L1 industries.

## Required changes

1. **Make the C2 normalisation differentiable.** Options:
   - a cross-sectional robust z-score (median/MAD, clipped at ±4, then tanh) — the simplest;
   - soft-rank (Blondel et al. 2020, *Fast Differentiable Sorting and Ranking*).

   Keep the hard rank-gauss only as an ablation, and add a unit test that the filter weights get non-zero gradients. Parameterise the long kernels with few parameters (learned-decay EMA mixtures, as in S4/LRU-style diagonal recurrences, Gu et al. 2022), not 250 free taps each, given 185 × 96 training samples.
2. **Add a gather path for group context, and raise R or decouple it from groups.**
   - Give each stock its own industry's raw skip token, ctx_ind[ind(i), t−4..t], projected into h_i,t or into a per-stock term.
   - This is the economically standard form of lead-lag: Hou 2007 *RFS*; Moskowitz & Grinblatt 1999 *JF*; Cohen & Frazzini 2008 *JF*. The bilinear head is then left with market-wide factors, where R = 8 is ample.
   - If you refuse the gather path, R must be ≥ the number of active industries, which is 31+ on real data and too many.
3. **Escape the bilinear saddle.**
   - Initialise b_r orthogonally at unit scale, keep a_r small, and pass c̃ through LayerNorm so the scale of b_rᵀc̃ is O(1).
   - Bound the factor, for example f_r,t = tanh(b_rᵀc̃_t), so the head cannot use a trending c̃ direction (log turnover, n_tradable, memory drift) as a **time-index lookup** that memorises per-period exposures in training and extrapolates them in test. This is the real degenerate solution: an a_r on a near-constant h only adds a day-constant shift that ListNet ignores and weight decay removes, so it is benign.
   - L2 on both factors is an implicit nuclear-norm penalty on W = Σ a_r b_rᵀ (Srebro, Rennie & Jaakkola 2005). Say so, and set λ knowing it shrinks the rank.
4. **Add an oracle-context unit check, U2-oracle.**
   - Feed the true regime, then the Bayes posterior 2p−1, as c̃ on W3.
   - The head plus encoder must reach ≥ 0.6 of oracle IC with the Bayes input.
   - This separates "the head can't use context" from "the context is poor". Without it, a U2 failure is uninterpretable after one of the two cycles.
5. **Make U3 isolate C3.**
   - Run U3 with ctx_skip off (compressor route) and with the compressor off (skip/gather route), as two rows.
   - Replace the entropy target: with K = 8 slots and slot-wise softmax, **any** static partition, even by size rank alone, gives per-slot entropy over stocks of about 1 − ln K / ln N ≈ 0.55 at N = 96. So < 0.9 is trivially met. Use the leader-R² probe from c_t (not from c̃): ≥ 0.5 × the raw R² of 0.24.
6. **Declare the primary configuration for Stage C now.**
   - v0.2 §0 froze rung M with a monthly fine-tune; v0.3 silently changes both.
   - State: primary = rung S, quarterly cold refit, no fine-tune.
   - **The P2 comparator must become LGBM with a quarterly refit**, to keep v0.2's "same cadence and purge" logic. LGBM monthly stays descriptive. Otherwise "P1/P2 definitions stand" contradicts C4.
7. **Leakage tests for the new inputs (extending v0.2 §1.3):**
   - the skip, the gather path and the filter-bank normalisation set use only `g2_context_mask` / t-known eligibility, never `loss_mask`;
   - perturbing post-t suspension, limit and delisting flags and the labels leaves c̃ and the filter outputs bit-identical;
   - appending future days leaves past c̃ bit-identical.

   These belong in §5 step 1, not only U4. The W7 v2 canary leaks precisely through industry survival share. An industry EW return computed on the wrong set re-creates that leak.
8. **Bound the forking paths inside a cycle.**
   - At most 4 configurations per cycle, all logged with their config hash in `results/v03_unit/`.
   - Selection by a pre-declared rule: pass count first, then the median IC/oracle on U1–U3.
   - The gate uses **fresh seeds**, not the tuning seeds.
   - The tuning thresholds must also include the absolute gate floor (W1/W2 ≥ 0.70 of oracle). Otherwise U1 can pass at 0.9 × 0.72 = 0.65 when the gate is sure to fail.
9. **Pre-declare the W8 and W9 outcomes at the gate.**
   - W8 fail with C3 on → Stage B uses skip/gather only, with no re-gate.
   - W9 must be reported. A strong daily filter bank can starve G3, which is the modality-competition problem (Wang, Tran & Feiszli 2020, *What makes training multi-modal classification networks hard?*). Add W9 as a sentinel in the final cycle only.
10. **Specify the filter bank's time support.** A 250-tap causal filter evaluated at every position of the 250-day G2 window needs 499 days of history, and synthetic warmup is 250. Either feed only the day-t filter outputs to the MLP and short-kernel outputs (≤ 60) to the Transformer residual, or use normalised convolution (Knutsson & Westin 1993): divide by the sum of valid weights, add a coverage channel, and use a learned value where coverage is below 50%.

## Optional suggestions

- **Linear reference in U1:** ridge on the filter-bank features (ROCKET-style, Dempster, Petitjean & Webb 2020). If ridge already reaches LGBM, the remaining gap is the MLP/Transformer. On W4, the extra noise series is exactly where trees beat NNs through robustness to uninformative features (Grinsztajn, Oyallon & Varoquaux 2022). Expect a gap there and do not tune to close it. Piecewise-linear numeric encodings (Gorishniy, Rubachev & Babenko 2022) are a cheap fallback.
- **Off-grid sanity check:** run W1 with the planted window changed to 13 days, as a single descriptive tuning-panel run, to check that C2 is not just matching the declared lengths.
- **Lean diagnostics with the skip on and memory off:** on W3 the 5-day raw clue (g1 slot 0) is nearly sufficient (probe accuracy 0.85–0.88), so U2 may pass through the skip alone. That is fine, but then don't claim the memory does the adapting.
- **Fix the §5 head unit test.** As written, it is garbled. It should say: (a) score(c̃) − score(c̃′) is constant across stocks when R = 0; (b) no term depends on c̃ alone. Test (b) directly.

## Compute

Fits per cycle are under-counted:
- core U1–U4 is about 105 fits (U1 45 + U2 15 + U3 15 + U4 30);
- the ablation table plus the in-engine v0.2 baseline add about 180 more;
- U2-oracle and the U3 split add about 45;
- in total about 330 fits, or **about 5–10 hours per cycle** at 53–120 s per fit with 3 workers.

Run the full ablations only on the frozen config; cycles 1–2 run the core checks only.

8 GB VRAM is not a constraint. v0.2 used ≤ 4.2 GiB with 3 workers, and C1–C3 add almost nothing. The gate estimate of 3–5 hours is realistic. Expect PC lag from the display sharing the GPU, which is accepted.

## Answers to §7

1. **No.** C1 removes the obstacles (dropout and the FiLM-through-trunk path) and makes c̃'s only use multiplicative. It does not force c̃ to be used: b = 0 remains a stable point, the small initialisation sits at that saddle, and weight decay favours it. The dangerous degenerate solution is not an a_r on a constant h direction (benign: ListNet ignores day constants and decay removes them). It is a b_r on a trending, non-stationary c̃ direction that encodes calendar time. Fixes: changes 3 and 4.
2. **Causal, yes, if the normalisation set is the t-known context set and the inputs are ≤ t. Stable, no, and not trainable.** Hard ranks block the gradient (change 1). Short history and suspensions need normalised convolution with a coverage channel and ranking among valid names only (change 10). Suspended-day zero returns and log(0) turnover must be masked before filtering, not filled. The current masking spec (v0.2 §1.5 mask token) covers G2 patches, not filter outputs, so it is not enough.
3. **Yes.** With industry and size in the keys, slot-wise competition will very likely converge to a static industry/size partition. In W8 that is even sufficient, so passing W8 says nothing about time variation. To tell them apart:
   - the R² of the daily assignment matrix A_t on industry × size fixed effects (static if > 0.9);
   - the day-to-day change in assignment, net of composition changes;
   - the leader-R² from c_t with the skip off.

   With the gather path (change 2), slots are freed for structure that is not tied to industry. Consider dropping industry from the keys and keeping it in the values.
4. **No fine-tune is the right primary.** It is the only schedule that tests the hypothesis (in-context adaptation, I076). E057's frozen decay of about 4%/yr implies about 1% within a quarter, well below the seed noise. Fine-tunes can also distort features (Kumar et al. 2022, ICLR). Keep the monthly fine-tune as a descriptive arm, and change the P2 comparator to match the cadence (change 6). Pre-declare that **W5 is expected to fail under no fine-tune**. A series that becomes predictive after the training window cannot get a non-zero b loading in context; only a refit gives it one. Expect W5 latency ≥ the next quarterly refit. It is not a kill world, so say so now to prevent post-hoc schedule switching.
5. **Mostly, yes.** Two cycles plus frozen fresh-block gating is a good guard against forking paths (Gelman & Loken 2013). Missing pieces:
   - a cap on configs per cycle and fresh gate seeds (change 8);
   - the absolute gate floor in U1 (change 8);
   - U2-oracle (change 4);
   - W9 as a final-cycle sentinel (change 9).

   Do **not** add W5 to the tuning loop: it would push toward fine-tune schedules. W5 stays gate-only and is reported.
6. **No synthetic leak**, provided the skip is built from `g2_context_mask`. Label = open t+1 → open t+6. G1 at t uses the close at t, so there is no overlap, and the W3 clue at t is planted legitimately. Real-data risks:
   - **(a)** ETF shares and margin/financing data are published on T+1, so the v0.2 lag table must apply to the skip token by token;
   - **(b)** the project's `exec_v2` and the histx 14:55-VWAP path: if any later stage moves entry to the 14:55 VWAP of day t, close-t tokens become future information. Add a runtime assert tying the skip's latest timestamp to the label's entry time;
   - **(c)** industry EW returns must use the context set, not survivors (change 7).
