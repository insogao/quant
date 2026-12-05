# Review of L7_X_AMENDMENT_v1.1 (Module X): Opus 5.5, independent, 2026-12-03

**Rating: MAJOR REVISION.** The amendment is legitimate in principle, but it is not runnable as written.

The amendment came before any real-fold result, and its candidate selection uses only synthetic labels. That is the right shape for a fix, not a forking path. As written, though, it still leaves four problems:
- the redesigned synthetic gate cannot be passed by one candidate and is passed by the other just because the graph is given to it as input;
- the primary changes depending on which gate branch is taken;
- the graph is confounded with industry, size, beta and the stock's own return, and no placebo separates these;
- the amendment is not registered in `attempts.jsonl`.

All of these can be fixed before any run. My main recommendation is to make the cheap, literature-grounded graph-feature LightGBM test the single X primary, and to demote the neural graph model to a gated secondary.

Scope: I read only design docs, reports, code and the attempt log. I read no data at all, so nothing dated ≥ 2025-01-01.

---

## 1. Verification: was any real fold run before the amendment?

- `research_log/attempts.jsonl` has 55 `trial_family="l7_x"` records (lines 5611–5792):
  - 1 `governance_override` at `:5611`;
  - 54 control records: `control_pc_a`, `control_pc_b` and `control_negctrl`, each with `started`/`completed`.
  - Every fit record has `fold=2025, validation_year=2024, test_access=false, holdout_access=false`.
- There are **0 real-fold records.** The last l7_x record is at 07:18 UTC. The amendment file's mtime is 15:50:38 +0800, i.e. 07:50 UTC. **Confirmed: no real X fold was run.**
- Caveat on amendment line 6 ("nothing on the validation years has been seen"). This is slightly overstated:
  - The PC labels were synthesized from 2024 validation-year features.
  - The NegCtrl was scored against **real 2024 labels** (`l7/x/positive_controls.py:346-355`; REPORT `:77-79`).
  - The diagnosis then quotes a real 2024 IC for `ret1_ema32` (−0.0766, REPORT `:96`).

  This exposure is small and concerns an L3 feature that was already known, not the graph hypothesis. It should still be stated, and it should not be repeated (see F8).
- Context for the combined family: by the time the amendment was written, **Module T's primary was already known** (raw p = 0.9863, `l7/t/REPORT.md:6`, file 15:04). Module P step 2 fits were also running (07:13–07:51 UTC). Replacing X's primary after another family member is unblinded is acceptable only if X still contributes exactly one pre-fixed p-value (F5).

## 2. Findings

| # | Sev | Finding | Evidence | Required change |
|---|---|---|---|---|
| F1 | **Critical** | **The redesigned PC-(b) is unidentifiable for G2-full and circular for G2-graph.** "Leaders assigned at random, independent of all features" (amendment `:17`) means that if the *pairing* is also feature-independent, no permutation-equivariant model without identity or graph input can learn it. G2-full fails by construction. G2-graph passes only if the planted pairs lie on its own graph, in which case the gate tests plumbing, not learnability. A further confound: graph neighbours are chosen *because* their returns correlate with i's, so any planted neighbour-return signal `s_j` leaks into i's own features (the same failure as REPORT `:86`). | amendment `:14-17`; `positive_controls.py:152-160` (old leader/signal construction); REPORT `:86-91` | Plant two pre-declared rules. **(R-feat)** Feature-addressed pairs (query/key projections of features, as in the old PC-(b)), with the leader signal residualized per day on its own key and on all follower features, so G0 ≈ 0 by construction (verify that \|G0 IC\| < 2SE). **(R-graph)** Signal routed along the **real** causal co-movement graph, with `s_j` a random latent that is independent of every input except as an extra channel of j. Add a **placebo arm**: the same rule on a random degree-matched graph that G2-graph does not see; G2-graph must fail it. Each candidate is gated on the rule matching its hypothesis. |
| F2 | **Critical** | **The primary depends on the gate branch.** It is undefined if G2-graph fails and G2-full passes. The LightGBM baseline is "descriptive" when a candidate passes but becomes "the last test of I012" when none passes (`:21-22`). Its family status and its α are never stated. This is a genuine fork: the analysis path is chosen by outcome. | amendment `:19-22` | Fix **one** X primary now, independent of the branch (recommendation in §3: graph-feature LightGBM). Neural results become secondary or descriptive. If the primary cannot run, set p_X = 1 and keep m = 3. |
| F3 | **High** | **Graph confounding is not controlled.** Top-k neighbours by trailing raw-return correlation mostly pick the same industry, size bucket and beta cluster. Given C1_POS's sg0/beta≈1 tilt (`L7_SYNTHESIS_v1.0.md:6`), raw correlation largely re-encodes size and industry. Neighbour-mean returns are also strongly correlated with the stock's **own** 1/5/20-day returns and POS by construction, so any gain may be denoised own momentum or reversal, or industry momentum. G1 pools only industry and size means, and E001 (L3_CS group means/residuals) already measured that channel at C1−C0 = −0.0055 (`l5/e0/REPORT.md:13`). | amendment `:16,21`; ideas.csv `:13`; `L7_SYNTHESIS:6` | (a) Compute correlations on **EW-market-residual** daily returns, pairwise-complete with ≥ 40/60 overlap, suspended days NULL, a PIT universe with B-shares excluded, and a window ending at t−1. (b) Add a **random-graph placebo**: the same degree k, with neighbours drawn uniformly within the same SW-L1 × size tercile, under the same feature construction. A gain counts as *co-movement-specific* only if NBR_corr beats NBR_placebo. (c) Report diagnostics: edge overlap with the industry share, the corr(nbr_mean_ret_h, own_ret_h) per horizon, and how much of the edge-correlation bias is explained by size and beta. |
| F4 | **High** | **The graph-feature LightGBM should be the primary, not a fallback.** It answers the user's real question: does co-movement information add to the deployable C1_POS? It reuses the exact C1_POS pipeline and rows, runs in minutes on CPU, and has no learnability risk. It also has literature behind it: connected-firm momentum (Cohen & Frazzini 2008), industry lead–lag and momentum (Hou 2007; Moskowitz & Grinblatt 1999), and correlation-pair divergence (Gatev, Goetzmann & Rouwenhorst 2006; Chen, Chen, Chen & Li 2019, *Management Science*, pairs defined by top-50 trailing return correlation). The neural G2-graph − G1 tests an architecture contrast within a ladder whose G0 is not the deployed model. | amendment `:20-21`; memory rule "literature-first" | Primary X: `(C1_POS + NBR) − C1_POS`, LightGBM, on `ex_open_limit`, with the same folds, rows, params and HAC as P step 2. NBR is defined in §3. A mandatory attribution secondary: `(C1_POS + NBR) − (C1_POS + NBR_placebo)`. |
| F5 | **High** | **Multiple-testing accounting is under-specified.** Ruling 7 fixes Holm m = 3 over {T, X, P} (`L7_SYNTHESIS:21`; `config.py:51`). The amendment adds G2-graph, G2-full, the LGBM baseline and implicit (k, window) choices without saying which one feeds Holm. T's p was already observed when the amendment was written. I012 has also already been tested twice: E001 (null) and v1.0 (control failure). | `L7_SYNTHESIS:21`; `l7/t/REPORT.md:6`; ideas.csv `:13`; experiments.csv `:2` | State that X contributes exactly one p (the F4 primary). Everything else is labelled secondary or descriptive with **no** Holm credit. Record in ideas.csv that I012 is on its 3rd attempt and report it alongside any positive result. Never change m. |
| F6 | **High** | **k = 20 and window = 60 are single arbitrary values.** This conflicts with the standing "parameter surface" rule: report the full pre-declared grid, its stability, and a family-wise null. | amendment `:16,21` | Fix the primary cell at (k = 20, W = 60). Pre-declare the grid k ∈ {10, 20, 50} × W ∈ {20, 60, 120}, reported as a descriptive surface. Its family-wise null is the max-ΔIC over the grid under ≥ 20 independent placebo graphs. A "robust" claim needs ≥ 6/9 cells with the same sign. |
| F7 | **Medium** | **The gate threshold val_corr ≥ 0.5 on noiseless data is a sensible floor but uninformative about power.** The noiseless oracle is 1.0, so 0.5 shows that learning can happen. Real pair effects are around IC 0.01–0.03. The old failure was partly early stopping at epochs 5–9 driven by trunk overfitting (REPORT `:87,91`), and that only shows up at realistic SNR. A noiseless pass on one seed could also be luck. | amendment `:14`; REPORT `:87-91` | Two tiers, all ≥ 3 seeds, on real 2024 feature geometry (fold 2025). **T1:** noiseless, val_corr ≥ 0.5 for every seed, and G0 \|IC\| < 2SE. **T2:** σ chosen so that the oracle IC = 0.10; require (candidate − G1) paired HAC t > 3, (candidate − G1b) t > 3, and recovery of ≥ 30% of the oracle IC. **Placebo:** the off-graph rule shows t < 2. Fail on any tier → closed. |
| F8 | **Medium** | **NegCtrl has no pass rule, and it is scored on real labels.** "5 shuffles; report the distribution" (`:18`) does not say what failing looks like. A model trained on shuffled labels learns a random direction in feature space. Its IC on *real* labels is then driven by that direction, not by day sampling, so a HAC-SE test on real labels is the wrong null. It also re-reads real 2024 labels. | amendment `:18`; REPORT `:93-96`; `positive_controls.py:355` | Use 5 independent permutations (seed per shuffle) and score on the **within-day-shuffled validation labels** (or on internal ES days). Pass = \|mean IC\| < 2·SD across permutations, and each \|IC\| < 3 HAC-SE. Real-label IC is descriptive only. |
| F9 | **Medium** | **G2-full adds little and makes the comparison unfair.** Full feature attention is permutation-equivariant and has no stock identity, so it cannot represent persistent "j leads i" pairs, which is I012's content. It is the same hypothesis class that already failed. Running one day per batch (`:15`) instead of 4 (`config.py:61`) changes the effective batch, noise and early-stopping dynamics compared with G0/G1. | amendment `:15`; `config.py:61`; `models.py:262-268` | Drop G2-full. If it is kept, it is descriptive only, matches the effective batch of 8 days per step through accumulation, and passes the profiling gate. |
| F10 | **Medium** | **The G2-graph spec is incomplete.** It does not say how industry edges are chosen (all ~120 same-industry members? a sample?), what form the learned correlation bias takes, how suspended neighbours are handled, or whether the graph is rebuilt daily. G1 already pools industry means, so industry edges partly duplicate G1. | amendment `:16` | Pre-declare: industry edges = k_ind = 20 most-liquid same-SW-L1 members at t−1; a bias of MLP(ρ_ij, relation-type) with 2 → 16 → H dims; neighbours untradable at t are masked (never zero-filled); the graph is rebuilt daily from returns ≤ t−1; parameters within ±10% of G1. Add pytest cases for causality (perturb returns at ≥ t and expect identical edges), for permutation equivariance, and for "no neighbour at the pad". |
| F11 | **Low** | **Stacking status is dropped.** Ruling 4 kept stacking vs C1_POS as a secondary, and the amendment doesn't mention it. | `L7_SYNTHESIS:18`; amendment `:19-21` | State it: cross-fitted `stack(G2-graph, C1_POS)` is secondary, and runs only if G2-graph passes the gates. |
| F12 | **Low** | **The amendment is not registered.** There is no `governance_amendment` record for v1.1 in the attempt log. | attempts.jsonl `:5611` (the only governance record) | Before any graph computation, append `{stage:"governance_amendment", amendment_of:"L7_SYNTHESIS_v1.0 Ruling 4", doc_sha256, frozen_primary, grid}`. |

**Feasibility of full attention at N ≈ 4,500 on 8 GB (F9 context).** Compute is trivial: about 10 GFLOP per day per forward pass for 2 layers, d = 64, 4 heads. Memory depends on which SDPA path PyTorch takes. With PyTorch 2.11 + cu128, a `[B,1,1,N]` key-padding bool mask can use the memory-efficient kernel, which is O(N), so this is feasible. If it falls back to the math path, the dense fp32 attention matrix (≈ 20.25M × 4 heads × 4 B ≈ 324 MB per day per layer, plus saved softmax and dropout) still fits at one day per batch but is borderline at 4 days per batch. A **dense learned bias** (the G2-graph idea applied to full attention) forces a `[B,H,N,N]` float mask and the math path. **G2-graph should therefore be implemented as gather-based sparse attention over `[B, N, k + k_ind]` neighbour indices**, which is negligible memory. Verdict: feasible, but profile G2-full under the existing gate (VRAM ≤ 7 GiB, GPU util). G2-graph has no feasibility concern.

## 3. Minimal revised plan (v1.2)

0. **Register** the v1.2 amendment in attempts.jsonl (F12). Record I012 attempt #3 in ideas.csv.
1. **Graph build** (CPU/GPU, data ≤ 2024-12-31):
   - Daily EW-market-residual returns.
   - Trailing W = 60 days ending t−1, pairwise-complete with ≥ 40 overlap.
   - Top-k = 20 neighbours per stock.
   - Placebo graphs: ≥ 20 seeds, degree-matched within SW-L1 × size tercile.
   - Write the confound diagnostics from F3c.
   - Pytest checks for causality and B-share exclusion.
2. **X PRIMARY** (in the Holm m = 3 family; the only X p-value). LightGBM:
   - Comparison: `(C1_POS + NBR) − C1_POS`, on `ex_open_limit`, folds 2023/2024/2025 → val 2022–2024, with exact C1_POS rows and params.
   - NBR has 5 features: the mean of the neighbours' {1, 5, 20-day residual return, POS-composite} and the pair gap `nbr_ret20 − own_ret20` (Chen et al. 2019).
   - Mandatory attribution secondary: vs `C1_POS + NBR_placebo`, with the gain distribution across placebo seeds.
   - Descriptive: the 3×3 (k, W) surface with its max-stat placebo null (F6), and raw-return graph vs residual-return graph.
   - Report the ALL/S1/S2/S3 returns table via `decision_v3` V0/V4.
3. **Neural secondary (no Holm credit)**, sequenced after step 2 and running regardless of its outcome:
   - G2-graph (sparse attention, F10 spec) against G0/G1/G1b.
   - Gates: T1/T2/placebo (F7) plus NegCtrl (F8).
   - Real folds only if every gate passes. Report G2-graph − G1 and stacking vs C1_POS as secondary.
   - G2-full is dropped.
4. **Closure rule:** no v1.3. A null primary means I012 is closed at "co-movement information adds nothing detectable to C1_POS at 2022–2024 validation". A neural gate failure means "not learnable at this data size" and does not affect the primary verdict.

---

## Rating: **MAJOR REVISION**. Legitimate in principle (pre-results, label-free selection); fixable in one pass.

## Top 5 findings
1. **F1 (Critical):** The redesigned PC-(b) with random, feature-independent leaders is unidentifiable for G2-full. For G2-graph it passes because the graph is given as input, and neighbour signals leak into own features. Plant feature-addressed and real-graph rules with per-day residualized signals, plus an off-graph placebo.
2. **F2 (Critical):** The primary is chosen by gate outcome: LightGBM is "descriptive" or "last test" depending on the branch. Freeze one X primary now; if it can't run, p_X = 1 and m stays 3.
3. **F4 (High):** Make the graph-feature LightGBM `(C1_POS + NBR) − C1_POS` the X primary. It is literature-grounded (Cohen–Frazzini, Gatev et al., Chen et al. 2019), cheap, deployable and has no learnability risk. Neural G2-graph becomes a gated secondary.
4. **F3 (High):** The co-movement graph is confounded with industry, size, beta and own momentum (E001 group means were already null). Use market-residual correlations and a degree-matched within-industry×size random-graph placebo as the attribution test.
5. **F5/F6 (High):** Holm accounting and the parameter surface. Exactly one X p-value in m = 3 (T is already unblinded at p = 0.986). k = 20 / W = 60 is the frozen cell inside a pre-declared 3×3 grid with a max-stat placebo null. Count this as I012's 3rd attempt.
